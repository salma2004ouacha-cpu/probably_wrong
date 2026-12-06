"""Pluggable energy meters for jury criterion 9 (measured energy consumption).

The organizers will provide their own measurement tools; until we know what
they are, every run goes through this interface so the backend can be swapped
without touching experiment code. Add a backend by subclassing ``EnergyMeter``
and registering it in ``BACKENDS``.

Every reading states *how* the number was obtained (``method``) and whether it
is a hardware measurement or a model-based estimate (``measured``). Never
present an estimate as a measurement.
"""

from __future__ import annotations

import logging
import os
import platform
import warnings
from dataclasses import asdict, dataclass, field


@dataclass
class EnergyReading:
    method: str
    measured: bool | None  # True = hardware counters, False = estimate, None = unknown
    energy_kwh: float | None = None
    co2_kg: float | None = None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class EnergyMeter:
    """Interface. Phases (train / infer / ...) are metered one at a time, never nested.

    If a run uses phases, only time inside phases is metered and the run total is
    the sum of its phases. Without phases, the whole run is metered.
    """

    name = "base"

    def start(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def start_phase(self, name: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def stop_phase(self) -> EnergyReading:  # pragma: no cover - interface
        raise NotImplementedError

    def stop(self) -> EnergyReading:  # pragma: no cover - interface
        raise NotImplementedError


class NullMeter(EnergyMeter):
    """Records nothing. Runtime, CPU time and memory are still logged by the tracker."""

    name = "none"

    def start(self) -> None:
        pass

    def start_phase(self, name: str) -> None:
        pass

    def stop_phase(self) -> EnergyReading:
        return EnergyReading(method="none", measured=None)

    def stop(self) -> EnergyReading:
        return EnergyReading(method="none", measured=None)


class CodeCarbonMeter(EnergyMeter):
    """CodeCarbon (MIT) offline tracker, French grid by default.

    On machines without readable power counters (macOS without sudo, most
    Docker VMs, ARM Linux without RAPL) CodeCarbon falls back to a TDP/constant
    model, so the result is an estimate. We record CodeCarbon's own description
    of the CPU tracking method so the report can say which case applied.
    """

    name = "codecarbon"

    def __init__(self, country_iso_code: str = "FRA", measure_power_secs: float = 1.0):
        self.country_iso_code = country_iso_code
        self.measure_power_secs = measure_power_secs
        self._tracker = None

    def start(self) -> None:
        from codecarbon import OfflineEmissionsTracker

        logging.getLogger("codecarbon").setLevel(logging.ERROR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # save_to_file deprecation
            self._tracker = OfflineEmissionsTracker(
                country_iso_code=self.country_iso_code,
                measure_power_secs=self.measure_power_secs,
                save_to_file=False,
                log_level="error",
                allow_multiple_runs=True,
            )
        self._tracker.start()

    def start_phase(self, name: str) -> None:
        assert self._tracker is not None, "start() not called"
        self._tracker.start_task(name)

    def stop_phase(self) -> EnergyReading:
        assert self._tracker is not None, "start() not called"
        return self._reading(self._tracker.stop_task())

    def stop(self) -> EnergyReading:
        assert self._tracker is not None, "start() not called"
        self._tracker.stop()
        return self._reading(getattr(self._tracker, "final_emissions_data", None))

    def _reading(self, data) -> EnergyReading:
        details: dict = {"country_iso_code": self.country_iso_code}
        if data is not None:
            for key in (
                "cpu_energy",
                "ram_energy",
                "gpu_energy",
                "cpu_power",
                "ram_power",
                "cpu_model",
                "cpu_count",
                "tracking_mode",
                "codecarbon_version",
                "duration",
            ):
                if hasattr(data, key):
                    details[key] = getattr(data, key)
        details.update(_codecarbon_cpu_info(self._tracker))
        mode = str(details.get("cpu_mode", "")).lower()
        measured = (
            None if not mode else any(k in mode for k in ("rapl", "powermetrics", "power_gadget"))
        )
        return EnergyReading(
            method="codecarbon",
            measured=measured,
            energy_kwh=getattr(data, "energy_consumed", None),
            co2_kg=getattr(data, "emissions", None),
            details=details,
        )


def _codecarbon_cpu_info(tracker) -> dict:
    """Which CPU power source CodeCarbon used (private attributes; may change).

    Observed on Apple M5 / macOS without sudo, CodeCarbon 3.3.3:
    mode 'cpu_load' with a generic 85 W TDP -> a load-scaled estimate, not a measurement.
    """
    for hw in getattr(tracker, "_hardware", []) or []:
        if type(hw).__name__ == "CPU":
            return {
                "cpu_mode": getattr(hw, "_mode", None),
                "cpu_tdp_w": getattr(hw, "_tdp", None),
                "cpu_tdp_is_generic": getattr(hw, "_is_generic_tdp", None),
            }
    return {}


BACKENDS = {"none": NullMeter, "codecarbon": CodeCarbonMeter}


def make_meter(name: str | None = None) -> EnergyMeter:
    """Build a meter. ``auto`` (default, or env PW_ENERGY) picks CodeCarbon if installed."""
    name = name or os.environ.get("PW_ENERGY", "auto")
    if name == "auto":
        try:
            import codecarbon  # noqa: F401
        except ImportError:
            return NullMeter()
        return CodeCarbonMeter()
    if name not in BACKENDS:
        raise ValueError(f"unknown energy backend {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name]()


def host_description() -> dict:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "in_docker": os.path.exists("/.dockerenv"),
        "cpu_count": os.cpu_count(),
    }
