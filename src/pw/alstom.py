"""Alstom subject: read the metro DataLogger CSVs and profile them.

    uv run python -m pw.alstom data/raw/vendredi/csv/*.csv          # logged inventory run
    uv run python -m pw.alstom --no-log data/raw/vendredi/csv/*.csv # print only

File layout (as delivered on 2026-12-03): ``;``-separated, one row per accelerometer sample
(200 Hz). GPS, speed and slow sensors are repeated over the 20 rows that share a
``sync_point`` (hex counter, one tick per 100 ms GPS fix). The file name encodes the date,
the train and the instrumented position, e.g. ``Metro de Pau 2026-08-25 2 M1-B2-TM1``; the
date can be a wrong ``1970-01-01`` while the ``time`` column (Unix seconds) is valid.

``profile`` returns aggregates only, never raw rows: its output may be committed.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ACC = ["accx1", "accy1", "accz1"]
FS_ACC = 200.0  # Hz, accelerometer rate per the brief; checked by ``profile``
FS_GPS = 10.0  # Hz, one sync_point tick per GPS fix
THERMO_SENTINEL = -0.0078  # constant value seen when the external thermocouples are absent

_NAME = re.compile(
    r"Metro de Pau (?P<date>\d{4}-\d{2}-\d{2}) (?P<train>\d+) "
    r"(?P<car>[A-Z]+\d)-(?P<bogie>B\d)-(?P<motor>TM\d)"
)


@dataclass(frozen=True)
class Source:
    """What a DataLogger file name says about its recording."""

    file_date: str
    train: int
    car: str
    bogie: str
    motor: str

    @property
    def position(self) -> str:
        return f"{self.car}-{self.bogie}-{self.motor}"

    @property
    def key(self) -> str:
        return f"T{self.train}-{self.position}"


def parse_name(path: str | Path) -> Source:
    m = _NAME.search(Path(path).stem)
    if not m:
        raise ValueError(f"not a DataLogger file name: {Path(path).name}")
    return Source(m["date"], int(m["train"]), m["car"], m["bogie"], m["motor"])


def read_logger(path: str | Path) -> pd.DataFrame:
    """Read one DataLogger CSV, keeping file order. ``sync_point`` becomes an integer."""
    df = pd.read_csv(path, sep=";", dtype={"sync_point": "string"})
    df["sync_point"] = df["sync_point"].map(lambda s: int(s, 16)).astype("int64")
    return df


def recording_segments(t: np.ndarray, max_gap_s: float = 1.0) -> np.ndarray:
    """``(start, end)`` row indices (inclusive) of stretches with no gap above ``max_gap_s``."""
    cut = np.flatnonzero(np.diff(t) > max_gap_s)
    return np.column_stack([np.r_[0, cut + 1], np.r_[cut, len(t) - 1]])


def _haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (
        np.sin((p2 - p1) / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 6_371_000.0 * np.arcsin(np.sqrt(a))


def _highpass_rms(df: pd.DataFrame, mask: np.ndarray, cutoff_hz: float) -> dict:
    """RMS of the high-passed acceleration (g) over ``mask``, filtered per recording segment."""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, cutoff_hz, btype="highpass", fs=FS_ACC, output="sos")
    hp = np.zeros((len(df), 3))
    acc = df[ACC].to_numpy(dtype=float)
    mask = mask.copy()
    for s, e in recording_segments(df["time"].to_numpy()):
        if e - s + 1 > 3 * 4 * 8:  # sosfiltfilt needs enough samples for its padding
            hp[s : e + 1] = sosfiltfilt(sos, acc[s : e + 1], axis=0)
        else:
            mask[s : e + 1] = False
    if not mask.any():
        return {}
    sq = hp[mask] ** 2
    out = {f"rms_{ax}_g": float(np.sqrt(sq[:, i].mean())) for i, ax in enumerate("xyz")}
    out["rms_vec_g"] = float(np.sqrt(sq.sum(axis=1).mean()))
    return out


def profile(df: pd.DataFrame, cutoff_hz: float = 1.0) -> dict:
    """Aggregate checks for one file: timing, GPS cadence, gaps, ranges, vibration level."""
    t = df["time"].to_numpy()
    dt = np.diff(t)
    seg = recording_segments(t)
    seg_speed_start = df["speed"].to_numpy()[seg[:, 0]]
    gaps = dt[dt > 1.0]
    recorded_s = float(len(df) / FS_ACC)
    per_tick = df.groupby("sync_point", sort=False).size()
    fixes = df.groupby("sync_point", sort=False)[["time", "latitude", "longitude"]].first()
    d = _haversine_m(
        fixes.latitude.to_numpy()[:-1],
        fixes.longitude.to_numpy()[:-1],
        fixes.latitude.to_numpy()[1:],
        fixes.longitude.to_numpy()[1:],
    )
    tick_dt = np.diff(fixes.time.to_numpy())
    near = (tick_dt > 0) & (tick_dt < 1.0)
    levels = np.unique(df[ACC].to_numpy())
    lsb = np.min(np.diff(levels)) if len(levels) > 1 else np.nan  # smallest step = resolution
    still = (df["speed"] < 0.5).to_numpy()
    moving = (df["speed"] > 20).to_numpy()
    paris = [
        pd.Timestamp(x, unit="s", tz="UTC").tz_convert("Europe/Paris").isoformat(timespec="seconds")
        for x in (t.min(), t.max())
    ]
    out = {
        "rows": len(df),
        "start_paris": paris[0],
        "end_paris": paris[1],
        "span_min": round(float(t.max() - t.min()) / 60, 2),
        "recorded_min": round(recorded_s / 60, 2),
        "median_dt_ms": round(float(np.median(dt)) * 1000, 3),
        "backward_steps": int((dt < 0).sum()),
        "duplicate_time_rows": int(df.duplicated(subset=["time"]).sum()),
        "rows_per_sync_point_median": int(per_tick.median()),
        "rows_per_sync_point_min": int(per_tick.min()),
        "gps_fix_updates_per_s": round(
            float((np.diff(fixes.latitude.to_numpy()) != 0).sum()) / recorded_s, 2
        ),
        "gyro_updates_per_s": round(
            float((np.diff(df["gyrx1"].to_numpy()) != 0).sum()) / recorded_s, 1
        ),
        "segments_gap_gt1s": len(seg),
        "gap_total_s": round(float(gaps.sum()), 1),
        "gap_max_s": round(float(gaps.max()), 1) if len(gaps) else 0.0,
        "segment_start_speed_min_kmh": round(float(seg_speed_start.min()), 1),
        "speed_min_kmh": round(float(df["speed"].min()), 2),
        "speed_p999_kmh": round(float(df["speed"].quantile(0.999)), 1),
        "speed_max_kmh": round(float(df["speed"].max()), 1),
        "speed_gt120_rows": int((df["speed"] > 120).sum()),
        "standstill_share": round(float(still.mean()), 3),
        "distance_km": round(float(d[near].sum()) / 1000, 2),
        "position_jumps_gt50m_lt1s": int(((d > 50) & near).sum()),
        "lat_min": round(float(df.latitude.min()), 5),
        "lat_max": round(float(df.latitude.max()), 5),
        "lon_min": round(float(df.longitude.min()), 5),
        "lon_max": round(float(df.longitude.max()), 5),
        "altitude_nan_rows": int(df["altitude"].isna().sum()),
        "altitude_min_m": round(float(df["altitude"].min()), 1),
        "altitude_max_m": round(float(df["altitude"].max()), 1),
        "acc_lsb_g": round(float(lsb), 6),
        "acc_abs_max_g": round(float(df[ACC].abs().to_numpy().max()), 3),
        "acc_mean_norm_g": round(float(np.linalg.norm(df[ACC].mean())), 3),
        "error_nonzero_rows": int((df["error"] != 0).sum()),
        "thermo_absent": bool(
            np.allclose(df[["T_thermo1", "T_thermo2", "T_thermo3"]], THERMO_SENTINEL, atol=1e-4)
        ),
    }
    for ax in ACC:
        out[f"{ax}_mean_g"] = round(float(df[ax].mean()), 3)
    if still.sum() > FS_ACC * 60:
        out["standstill_acc_mean_norm_g"] = round(
            float(np.linalg.norm(df.loc[still, ACC].mean())), 3
        )
        out |= {
            f"hp_standstill_{k}": round(v, 4)
            for k, v in _highpass_rms(df, still, cutoff_hz).items()
        }
    out |= {f"hp_moving_{k}": round(v, 4) for k, v in _highpass_rms(df, moving, cutoff_hz).items()}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pw.alstom", description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--cutoff-hz", type=float, default=1.0, help="high-pass cut-off for RMS")
    ap.add_argument("--no-log", action="store_true", help="print only, no tracked run")
    args = ap.parse_args(argv)

    def body(log) -> None:
        for p in sorted(args.paths):
            src = parse_name(p)
            prof = profile(read_logger(p), cutoff_hz=args.cutoff_hz)
            prof = {"file_date": src.file_date} | prof
            log({f"{src.key}.{k}": v for k, v in prof.items()})
            print(f"\n== {src.key}")
            for k, v in prof.items():
                print(f"  {k}: {v}")

    if args.no_log:
        body(lambda m: None)
        return 0
    from pw.tracking import run

    with run(
        "alstom-inventory",
        hypothesis="Data inventory, not a model: the delivered CSVs match the brief (200 Hz "
        "accelerometer, 10 Hz GPS, usable timestamps) and reveal traps to handle before modelling.",
        config={
            "cutoff_hz": args.cutoff_hz,
            "highpass": "butter4 sosfiltfilt per segment",
            "moving": "speed > 20 km/h",
            "standstill": "speed < 0.5 km/h",
            "files": [Path(p).name for p in sorted(args.paths)],
        },
        data_paths=sorted(args.paths),
    ) as r:
        body(r.log_metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
