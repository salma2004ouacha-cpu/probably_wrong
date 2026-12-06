"""Run tracking: one call per experiment, evidence for every number we report.

    from pw.tracking import run

    with run("lgbm-baseline", hypothesis="GBM on summary stats beats linear by >10% RMSE",
             config={"seed": 0, "split": "group-kfold by battery"},
             data_paths=["data/raw"]) as r:
        with r.phase("train"):
            model.fit(X, y)
        with r.phase("infer"):
            pred = model.predict(X_test)
        r.log_metrics({"rmse": rmse, "n_test": len(y_test)})

Writes ``experiments/runs/<run_id>/run.json`` (committed: aggregates only, never
raw data) and appends an entry to ``experiments/LOG.md``. Model files,
predictions and plots go in ``r.artifacts`` (git-ignored).

Recorded for every run and phase: wall time, process CPU time, peak RSS, and
energy from the configured meter (``pw.energy``; set ``PW_ENERGY=none`` to skip).
Provenance: git commit + dirty flag, uv.lock hash, config hash, data fingerprint,
Python/platform, key package versions.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import random
import re
import resource
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from importlib import metadata
from pathlib import Path

from pw.energy import EnergyMeter, EnergyReading, host_description, make_meter

KEY_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "torch",
    "codecarbon",
)

LOG_HEADER = """# Experiment log

One entry per run, appended automatically by `pw.tracking.run` (machine-readable
copy in `experiments/runs/<run_id>/run.json`). Add interpretation under
**Notes**; never edit the measured lines. Every number quoted in slides or
reports must trace to an entry here.

"""


# ------------------------------------------------------------------ helpers


def project_root() -> Path:
    """PW_ROOT, else the nearest parent holding pyproject.toml, else cwd."""
    if env := os.environ.get("PW_ROOT"):
        return Path(env).resolve()
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").exists():
            return p
    return here


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kibibytes
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def _cpu_seconds() -> float:
    own = time.process_time()
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own + kids.ru_utime + kids.ru_stime


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def canonical_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def data_fingerprint(paths: Iterable[str | Path], root: Path) -> dict:
    """Content hash of the data a run used.

    Hashes are cached by (size, mtime) in data/.fingerprint-cache.json.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        return {"paths": [], "n_files": 0, "total_bytes": 0, "sha256": None}
    cache_file = root / "data" / ".fingerprint-cache.json"
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    entries = []
    for p in paths:
        p = p if p.is_absolute() else root / p
        files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
        for f in files:
            if f.name.startswith(".") or not f.exists():
                continue
            st = f.stat()
            key = str(f.resolve())
            stamp = f"{st.st_size}:{st.st_mtime_ns}"
            if cache.get(key, {}).get("stamp") != stamp:
                cache[key] = {"stamp": stamp, "sha256": _sha256_file(f)}
            try:
                rel = f.resolve().relative_to(root)
            except ValueError:
                rel = f.resolve()
            entries.append((str(rel), st.st_size, cache[key]["sha256"]))
    if cache_file.parent.exists():
        with suppress(OSError):
            cache_file.write_text(json.dumps(cache))
    digest = hashlib.sha256("".join(f"{r}\0{h}\n" for r, _, h in entries).encode()).hexdigest()
    return {
        "paths": [str(p) for p in paths],
        "n_files": len(entries),
        "total_bytes": sum(s for _, s, _ in entries),
        "sha256": digest,
    }


def environment(root: Path) -> dict:
    versions = {}
    for pkg in KEY_PACKAGES:
        with suppress(metadata.PackageNotFoundError):
            versions[pkg] = metadata.version(pkg)
    lock = root / "uv.lock"
    commit = _git(root, "rev-parse", "--short=12", "HEAD")
    status = _git(root, "status", "--porcelain")
    return {
        "python": platform.python_version(),
        "host": host_description(),
        "packages": versions,
        "uv_lock_sha256": _sha256_file(lock) if lock.exists() else None,
        "git_commit": commit,
        "git_dirty": bool(status) if status is not None else None,
    }


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch. Record the seed in the run config."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "run"


# ---------------------------------------------------------------- run object


class Run:
    def __init__(self, name: str, hypothesis: str, config: dict, root: Path, meter: EnergyMeter):
        self.name = name
        self.hypothesis = hypothesis
        self.config = config
        self.root = root
        self.meter = meter
        stamp = dt.datetime.now().astimezone()
        self.started_at = stamp.isoformat(timespec="seconds")
        self.id = f"{stamp:%Y%m%d-%H%M%S}-{_slug(name)}"
        self.dir = root / "experiments" / "runs" / self.id
        self.artifacts = self.dir / "artifacts"
        self.metrics: dict = {}
        self.notes: list[str] = []
        self.phases: list[dict] = []
        self._in_phase = False

    def log_metric(self, key: str, value) -> None:
        self.metrics[key] = value

    def log_metrics(self, values: dict) -> None:
        self.metrics.update(values)

    def note(self, text: str) -> None:
        self.notes.append(text)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Meter one stage (e.g. 'train', 'infer'). Phases are sequential, not nested."""
        if self._in_phase:
            raise RuntimeError("phases cannot be nested")
        self._in_phase = True
        w0, c0 = time.perf_counter(), _cpu_seconds()
        self.meter.start_phase(name)
        try:
            yield
        finally:
            reading = self.meter.stop_phase()
            self.phases.append(
                {
                    "name": name,
                    "wall_s": round(time.perf_counter() - w0, 4),
                    "cpu_s": round(_cpu_seconds() - c0, 4),
                    "peak_rss_mb_so_far": round(_peak_rss_mb(), 1),
                    "energy": reading.to_dict(),
                }
            )
            self._in_phase = False

    def repeat_phase(self, name: str, fn, *, n: int = 5, warmup: int = 1):
        """Measurement protocol for criterion 9: ``warmup`` discarded runs, then ``n`` metered ones.

        Each repeat is its own phase (``name#1`` ... ``name#n``; warm-ups are ``name#warmup``).
        Logs median / min / max of wall time and energy as metrics ``<name>_wall_s_*`` and
        ``<name>_energy_wh_*``. Returns the last result of ``fn()``.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        result = None
        for _ in range(warmup):
            with self.phase(f"{name}#warmup"):
                result = fn()
        start = len(self.phases)
        for i in range(1, n + 1):
            with self.phase(f"{name}#{i}"):
                result = fn()
        reps = self.phases[start:]
        walls = [p["wall_s"] for p in reps]
        self.log_metrics(_spread(f"{name}_wall_s", walls))
        energies = [p["energy"].get("energy_kwh") for p in reps]
        if all(e is not None for e in energies):
            self.log_metrics(_spread(f"{name}_energy_wh", [e * 1000 for e in energies]))
        self.log_metric(f"{name}_repeats", n)
        return result


def _spread(prefix: str, values: list[float]) -> dict:
    return {
        f"{prefix}_median": statistics.median(values),
        f"{prefix}_min": min(values),
        f"{prefix}_max": max(values),
    }


@contextmanager
def run(
    name: str,
    hypothesis: str,
    *,
    config: dict | None = None,
    data_paths: Iterable[str | Path] = (),
    energy: str | None = None,
    root: str | Path | None = None,
) -> Iterator[Run]:
    """Track one experiment. See module docstring."""
    if not hypothesis.strip():
        raise ValueError("state the hypothesis this run tests")
    root_path = Path(root).resolve() if root else project_root()
    config = dict(config or {})
    r = Run(name, hypothesis, config, root_path, make_meter(energy))
    r.artifacts.mkdir(parents=True, exist_ok=True)
    data_fp = data_fingerprint(data_paths, root_path)
    env = environment(root_path)

    w0, c0 = time.perf_counter(), _cpu_seconds()
    r.meter.start()
    status, error = "ok", None
    try:
        yield r
    except BaseException as exc:
        status = "failed"
        error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        raise
    finally:
        total = r.meter.stop()
        if r.phases:
            total = _sum_phases(r.phases, total)
        record = {
            "run_id": r.id,
            "name": name,
            "hypothesis": hypothesis,
            "status": status,
            "error": error,
            "started_at": r.started_at,
            "config": config,
            "config_sha256": canonical_hash(config),
            "data": data_fp,
            "environment": env,
            "resources": {
                "wall_s": round(time.perf_counter() - w0, 4),
                "cpu_s": round(_cpu_seconds() - c0, 4),
                "peak_rss_mb": round(_peak_rss_mb(), 1),
                "energy": total.to_dict(),
                "phases": r.phases,
            },
            "metrics": r.metrics,
            "notes": r.notes,
        }
        (r.dir / "run.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
        _append_log(root_path / "experiments" / "LOG.md", record)


def _sum_phases(phases: list[dict], fallback: EnergyReading) -> EnergyReading:
    vals = [p["energy"].get("energy_kwh") for p in phases]
    co2 = [p["energy"].get("co2_kg") for p in phases]
    if any(v is None for v in vals):
        return fallback
    first = phases[0]["energy"]
    return EnergyReading(
        method=first["method"],
        measured=first["measured"],
        energy_kwh=sum(vals),
        co2_kg=sum(c for c in co2 if c is not None),
        details={
            "aggregation": "sum of phases; time outside phases not metered",
            **{
                k: v
                for k, v in first.get("details", {}).items()
                if k in ("cpu_model", "cpu_count", "cpu_mode", "cpu_tdp_w", "cpu_tdp_is_generic")
            },
        },
    )


# ------------------------------------------------------------------ LOG.md


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _fmt_energy(e: dict) -> str:
    if e.get("energy_kwh") is None:
        return f"not metered ({e.get('method')})"
    kind = {True: "measured", False: "ESTIMATE", None: "unknown method"}[e.get("measured")]
    wh = e["energy_kwh"] * 1000
    return f"{wh:.4g} Wh ({e.get('method')}, {kind})"


def _append_log(path: Path, rec: dict) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(LOG_HEADER)
    res, env, data = rec["resources"], rec["environment"], rec["data"]
    scalars = {k: v for k, v in rec["metrics"].items() if isinstance(v, int | float | str)}
    metrics = ", ".join(f"{k}={_fmt(v)}" for k, v in scalars.items()) or "—"
    phases = "; ".join(
        f"{p['name']} {p['wall_s']:.3g} s / {_fmt_energy(p['energy'])}" for p in res["phases"]
    )
    commit = env["git_commit"] or "no-commit"
    if env["git_dirty"]:
        commit += "-dirty"
    lock = (env["uv_lock_sha256"] or "none")[:8]
    data_line = (
        f"{data['n_files']} files, {data['total_bytes']} B, sha256 {data['sha256'][:12]}"
        if data["sha256"]
        else "none recorded"
    )
    split = rec["config"].get("split", "—")
    lines = [
        f"### {rec['started_at'][:16].replace('T', ' ')} · `{rec['run_id']}`",
        "",
        f"- **Hypothesis:** {rec['hypothesis']}",
        f"- **Status:** {rec['status']}" + (f" — `{rec['error']}`" if rec["error"] else ""),
        f"- **Data:** {data_line} · split: {split}",
        f"- **Metrics:** {metrics}",
        f"- **Runtime:** wall {res['wall_s']:.4g} s · CPU {res['cpu_s']:.4g} s · "
        f"peak RSS {res['peak_rss_mb']:.0f} MB",
        f"- **Energy:** {_fmt_energy(res['energy'])}" + (f" · phases: {phases}" if phases else ""),
        f"- **Code:** {commit} · uv.lock {lock} · config {rec['config_sha256'][:8]} · "
        f"Python {env['python']} on {env['host']['system']}/{env['host']['machine']}"
        + (" (Docker)" if env["host"]["in_docker"] else ""),
        "- **Notes:** " + (" ".join(rec["notes"]) if rec["notes"] else ""),
        "",
    ]
    with path.open("a") as fh:
        fh.write("\n".join(lines) + "\n")
