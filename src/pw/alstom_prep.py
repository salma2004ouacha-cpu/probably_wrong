"""Alstom subject: the single preprocessing step. Raw DataLogger CSVs -> one table of cells.

    uv run python -m pw.alstom_prep data/raw/vendredi/csv "data/Data Samedi Matin"

Each positional argument is one dataset directory (dataset 1, 2, ... in that order). The
command rebuilds everything from scratch, deterministically, and writes to ``data/processed``:

- ``cells.csv``         one row per dataset x sensor x pass x 20 m segment (target, indicators,
                        allowed twin inputs, quality flags). Everything downstream reads this.
- ``segments.csv``      geometry per 20 m segment (abscissa, local metres, curvature, stops).
- ``segments_map.csv``  latitude/longitude of segment centres: for the map, never a model input.
- ``passes.csv``, ``stops.csv``, ``prep_meta.json``.

From a notebook or the Docker image (data mounted read-only, output elsewhere)::

    from pw.alstom_prep import prepare, load_cells
    out = prepare(["data/raw/vendredi/csv", "data/Data Samedi Matin"], out_dir="out")
    cells = load_cells("out/cells.csv")

Rules built into the code:

- Only ``USECOLS`` are read. The gyroscope and the thermocouples are banned as model inputs by
  Alstom; the gyroscope is loaded only by ``--gyro-check`` (exploration, writes no table).
- No input column is derived from the accelerometer. ``speed_kmh``, ``accel_train_ms2``,
  ``curvature_per_km``, ``dist_to_stop_m`` and ``direction`` come from GPS and line geometry.
- A filter never runs across a recording hole and a cell that spans one is invalid.
- The abscissa origin is the west end of the first dataset's reference line, so the segments of
  dataset 1 keep their identifiers when later datasets extend the line (negative PK to the west).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, savgol_filter, sosfiltfilt

from pw.alstom import ACC, FS_ACC, Source, parse_name
from pw.alstom_overview import LAT0, LON0, reference_line, to_local, zigzag_passes

ROWS_PER_TICK = 20
TICK_S = 0.1  # one sync_point step
ROW_S = 1.0 / FS_ACC
USECOLS = ["sync_point", "time", "latitude", "longitude", "altitude", "speed", "temperature", *ACC]
GYRO = ["gyrx1", "gyry1", "gyrz1"]  # exploration only (Alstom rule): never a model input
# tick-level GPS defect bits
F_SPEED, F_JUMP, F_ALT, F_NOFIX, F_ACCEL = 1, 2, 4, 8, 16
GPS_REASONS = {
    F_SPEED: "speed",
    F_JUMP: "jump",
    F_ALT: "altitude",
    F_NOFIX: "nofix",
    F_ACCEL: "speed_step",  # smoothed speed changing faster than a train can
}

CELL_COLUMNS = [
    # keys
    "dataset",
    "train",
    "car",
    "sensor",
    "line_id",
    "pass_id",
    "direction",
    "segment_id",
    "pk_m",
    "block_id",
    # quality
    "n_points",
    "dt_s",
    "n_expected",
    "edge_s",
    "valid",
    "invalid_reason",
    # target and indicators (accelerometer, high-passed)
    "vrms_g",
    "rms_x_g",
    "rms_y_g",
    "rms_z_g",
    "apeak_g",
    "crest_factor",
    "kurtosis",
    "vrms_g_hp05",
    "vrms_g_hp2",
    # allowed twin inputs (with ``direction`` above)
    "speed_kmh",
    "accel_train_ms2",
    "curvature_per_km",
    "dist_to_stop_m",
    # control only, never a model input
    "temperature_c",
    "t_start",
]
TWIN_INPUTS = ["speed_kmh", "accel_train_ms2", "curvature_per_km", "dist_to_stop_m", "direction"]


@dataclass(frozen=True)
class Config:
    seg_m: float = 20.0
    block_m: float = 1000.0
    cutoff_hz: float = 1.0
    alt_cutoffs_hz: tuple[float, ...] = (0.5, 2.0)
    min_speed_kmh: float = 20.0  # two loggers of part 1 record nothing below
    min_points: int = 60
    min_fill: float = 0.8  # share of the expected points (14 400 / speed)
    max_fill: float = 1.25  # more points than this: speed and abscissa disagree, not one crossing
    max_accel_ms2: float = 2.5  # beyond this the smoothed GPS speed is a defect, not the train
    max_speed_kmh: float = 120.0
    jump_m: float = 50.0  # a displacement above this within jump_window_s is a GPS jump
    jump_window_s: float = 1.0
    max_lateral_m: float = 40.0  # farther from the line (after logger offset) = off the line
    max_fill_ticks: int = 50  # abscissa is interpolated over GPS defects up to 5 s (cell flagged)
    min_filter_rows: int = 200  # a continuous run shorter than 1 s is not filtered
    reversal_m: float = 300.0
    min_pass_m: float = 1000.0
    main_line_share: float = (
        0.25  # main line = crossed by more than this share of a dataset's passes
    )
    terminal_tail_m: float = 200.0  # a tail of the line shorter than this is still main line
    stop_kmh: float = 0.5
    stop_min_s: float = 3.0
    stop_gap_m: float = 100.0
    taper_m: float = 200.0
    abscissa: str = "orthogonal"  # "x" = abscissa from the east coordinate only (first overview)
    gaps: str = "sync"  # "time1s" = split recordings only at time gaps above 1 s (first overview)


@dataclass
class Logger:
    dataset: int
    src: Source
    path: Path
    n_rows: int
    tk: pd.DataFrame  # one row per GPS tick
    acc: np.ndarray | None  # (n_rows, 3) float32, raw, in g
    stats: dict = field(default_factory=dict)
    gyro_tick: np.ndarray | None = None  # exploration only
    hp: np.ndarray | None = None  # (n_rows, 3) float32, high-passed at cutoff_hz
    e2_alt: np.ndarray | None = None  # (n_rows, n_alt) float32, squared norm at other cut-offs
    pass_dir: np.ndarray | None = None  # direction (+1 = increasing PK) of each pass of the dataset

    @property
    def key(self) -> str:
        return f"D{self.dataset}.{self.src.key}"

    @property
    def sensor(self) -> str:
        return f"{self.src.bogie}-{self.src.motor}"


# ------------------------------------------------------------------ load


def read_logger(path: str | Path, dataset: int, *, gyro: bool = False) -> Logger:
    """Read one CSV once: allowed columns only, float32 except time and coordinates."""
    path = Path(path)
    dtypes = {c: "float32" for c in USECOLS + GYRO}
    dtypes |= {"sync_point": "category", "time": "float64"}
    dtypes |= {"latitude": "float64", "longitude": "float64"}
    df = pd.read_csv(path, sep=";", usecols=USECOLS + (GYRO if gyro else []), dtype=dtypes)
    n = len(df)
    if n == 0 or n % ROWS_PER_TICK:
        raise ValueError(f"{path.name}: {n} rows is not a whole number of 20-row ticks")
    cats = np.array([int(str(c), 16) for c in df["sync_point"].cat.categories], dtype=np.int64)
    sync = cats[df["sync_point"].cat.codes.to_numpy()].reshape(-1, ROWS_PER_TICK)
    if not (sync == sync[:, :1]).all():
        raise ValueError(f"{path.name}: a sync_point does not span exactly 20 rows")
    t = df["time"].to_numpy().reshape(-1, ROWS_PER_TICK)
    tk = df.iloc[::ROWS_PER_TICK][
        ["time", "latitude", "longitude", "altitude", "speed", "temperature"]
    ].reset_index(drop=True)
    tk.insert(0, "sync", sync[:, 0])
    lg = Logger(dataset, parse_name(path), path, n, tk, df[ACC].to_numpy(dtype=np.float32))
    lg.stats["rows"] = n
    lg.stats["rows_time_step_not_5ms"] = int((np.abs(np.diff(t, axis=1) - ROW_S) > 5e-4).sum())
    if gyro:
        gyro_rows = df[GYRO].to_numpy(dtype=np.float32).reshape(-1, ROWS_PER_TICK, 3)
        lg.stats["gyro_nan_rows"] = int(np.isnan(gyro_rows).any(axis=2).sum())
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lg.gyro_tick = np.nanmean(gyro_rows, axis=1)
    return lg


def dataset_files(directory: str | Path) -> list[Path]:
    files = sorted(Path(directory).glob("Metro de Pau *.csv"))
    if not files:
        raise FileNotFoundError(f"no DataLogger CSV in {directory}")
    return files


# ------------------------------------------------------------------ clock


def rebuild_clock(
    sync: np.ndarray, t_first: np.ndarray, *, gaps: str = "sync", max_dt_s: float = 1.0
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Monotonic tick time from the sync counter (100 ms per step) and row order.

    A continuous run is a stretch where the counter advances by exactly one. Inside a run the
    time is ``anchor + 0.1 * steps``; the anchor is the run's median offset to the ``time``
    column, so the absolute time stays GPS time. Returns (time per tick, run index per tick,
    statistics comparing with the ``time`` column).
    """
    ds, dt = np.diff(sync), np.diff(t_first)
    hole = ds != 1
    time_jump = np.abs(dt - TICK_S) > max_dt_s
    brk = time_jump if gaps == "time1s" else hole | time_jump
    run = np.r_[0, np.cumsum(brk)].astype(np.int32)
    steps = (sync - sync[0]) * TICK_S
    if gaps == "time1s":  # counter holes inside a run: fall back on row order
        steps = np.arange(len(sync)) * TICK_S
    off = t_first - steps
    anchor = pd.Series(off).groupby(run).transform("median").to_numpy()
    t = anchor + steps
    starts = np.flatnonzero(np.r_[False, brk])
    shifted = 0
    for i in starts:  # keep the clock increasing across runs, whatever the anchors say
        if t[i] <= t[i - 1]:
            t[i:] += t[i - 1] + TICK_S - t[i]
            shifted += 1
    resid = t_first - t
    lost = (ds[hole & (ds > 1)] - 1) * TICK_S
    stats = {
        "ticks": int(len(sync)),
        "runs": int(run[-1] + 1),
        "holes": int(hole.sum()),
        "holes_le_1s": int((lost <= 1.0).sum()),
        "hole_total_s": round(float(lost.sum()), 1),
        "hole_max_s": round(float(lost.max()), 1) if len(lost) else 0.0,
        "counter_not_increasing": int((ds < 1).sum()),
        "time_backward_ticks": int((dt < 0).sum()),
        "time_repeated_ticks": int((dt == 0).sum()),
        "time_jump_without_hole": int((time_jump & ~hole).sum()),
        "time_steps_disagreeing_with_counter": int((np.abs(dt - ds * TICK_S) > 1e-3).sum()),
        "ticks_time_off_ge_100ms": int((np.abs(resid) >= 0.0999).sum()),
        "time_off_max_ms": round(float(np.abs(resid).max()) * 1000, 1),
        "runs_shifted_to_stay_monotonic": shifted,
    }
    return t, run, stats


def run_bounds(run: np.ndarray) -> np.ndarray:
    """(first tick, last tick) of every continuous run."""
    cut = np.flatnonzero(np.diff(run) != 0)
    return np.column_stack([np.r_[0, cut + 1], np.r_[cut, len(run) - 1]])


# ------------------------------------------------------------------ GPS


def clean_gps(tk: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Defect bits per tick: impossible speed, position jump, missing altitude, no fix."""
    x, y, t = tk["x"].to_numpy(), tk["y"].to_numpy(), tk["t"].to_numpy()
    speed = tk["speed"].to_numpy()
    n = len(tk)
    flag = np.zeros(n, np.uint8)
    lat, lon = tk["latitude"].to_numpy(), tk["longitude"].to_numpy()
    flag[~np.isfinite(x) | ~np.isfinite(y) | ((lat == 0) & (lon == 0))] |= F_NOFIX
    flag[~np.isfinite(speed) | (speed > cfg.max_speed_kmh)] |= F_SPEED
    flag[np.isnan(tk["altitude"].to_numpy())] |= F_ALT
    jump = np.zeros(n, bool)
    pad = 5  # ticks: we cannot tell which side of a jump is wrong
    for lag in (1, 2, 5, 10):
        if n <= lag:
            break
        far = np.hypot(x[lag:] - x[:-lag], y[lag:] - y[:-lag]) > cfg.jump_m
        soon = (t[lag:] - t[:-lag]) <= cfg.jump_window_s + 1e-6
        for i in np.flatnonzero(far & soon):
            jump[max(0, i - pad) : i + lag + pad + 1] = True
    flag[jump] |= F_JUMP
    return flag


def smooth_speed(
    tk: pd.DataFrame, bounds: np.ndarray, cfg: Config
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed speed (m/s) and its derivative (m/s²), per continuous run. Smooth, then derive."""
    v = tk["speed"].to_numpy(dtype=float) / 3.6
    bad = (tk["flag"].to_numpy() & F_SPEED) > 0
    vs, acc = np.full(len(v), np.nan), np.full(len(v), np.nan)
    for a, b in bounds:
        part, ok = v[a : b + 1].copy(), ~bad[a : b + 1]
        m = len(part)
        if ok.sum() < 5:
            continue
        idx = np.arange(m)
        part[~ok] = np.interp(idx[~ok], idx[ok], part[ok])
        win = min(21, m if m % 2 else m - 1)  # 2.1 s
        sm = savgol_filter(part, win, 2)
        vs[a : b + 1] = sm
        acc[a : b + 1] = np.gradient(sm, TICK_S)
    return vs, acc


# ------------------------------------------------------------------ line


def _extend(x: np.ndarray, y: np.ndarray, xe: np.ndarray, ye: np.ndarray, taper_m: float):
    """Extend a frozen line (x, y) with the parts of (xe, ye) beyond its two ends.

    The extension is shifted to meet the frozen line at the joint, the shift fading out over
    ``taper_m`` (GPS bias differs between datasets by a few metres).
    """
    if xe[0] < x[0] <= xe[-1]:
        w = xe < x[0] - 1e-6
        shift = y[0] - np.interp(x[0], xe, ye)
        fade = np.clip(1 - (x[0] - xe[w]) / taper_m, 0, 1)
        x, y = np.r_[xe[w], x], np.r_[ye[w] + shift * fade, y]
    if xe[0] <= x[-1] < xe[-1]:
        e = xe > x[-1] + 1e-6
        shift = y[-1] - np.interp(x[-1], xe, ye)
        fade = np.clip(1 - (xe[e] - x[-1]) / taper_m, 0, 1)
        x, y = np.r_[x, xe[e]], np.r_[y, ye[e] + shift * fade]
    return x, y


def build_reference(tick_sets: list[list[pd.DataFrame]], cfg: Config) -> dict:
    """One reference line for all datasets, as y(x) with an abscissa s(x).

    The abscissa of the first dataset's line is frozen (same method as the first overview,
    ``s`` = 0 at its west end), so its segments keep their identifiers; later datasets extend
    it by arc length on both sides. The shape of the line (y, slope, curvature) comes from
    all datasets pooled, which is smoother than the first one alone.
    """
    core = reference_line(tick_sets[0])
    cx, cs = core["x"], core["s"]
    x, y = cx, core["y"]
    if len(tick_sets) > 1:
        geom = reference_line([t for ts in tick_sets for t in ts])
        if geom["x"][0] <= cx[0] and geom["x"][-1] >= cx[-1]:
            x, y = geom["x"], geom["y"]
        else:  # the pooled line does not cover the frozen one: keep it and extend its ends
            x, y = _extend(x, y, geom["x"], geom["y"], cfg.taper_m)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    a0, a1 = np.interp([cx[0], cx[-1]], x, arc)
    s = np.where(x < cx[0], arc - a0, np.where(x > cx[-1], cs[-1] + arc - a1, np.interp(x, cx, cs)))
    return {"x": x, "y": y, "s": s, "dydx": np.gradient(y, x), "core_s": (0.0, float(cs[-1]))}


def project(x: np.ndarray, y: np.ndarray, ref: dict, mode: str = "orthogonal"):
    """Abscissa ``s`` and signed lateral offset ``d`` (m) of fixes; NaN outside the line's x span.

    ``orthogonal`` adds the along-track part of the offset to the line, so a constant lateral
    GPS offset no longer moves the abscissa (first order, |d| far below the curve radius).
    """
    inside = np.isfinite(x) & np.isfinite(y) & (x >= ref["x"][0]) & (x <= ref["x"][-1])
    xi = np.where(inside, x, ref["x"][0])
    slope = np.interp(xi, ref["x"], ref["dydx"])
    cos = 1.0 / np.sqrt(1 + slope**2)
    dy = y - np.interp(xi, ref["x"], ref["y"])
    s = np.interp(xi, ref["x"], ref["s"])
    if mode == "orthogonal":
        s = s + dy * slope * cos
    return np.where(inside, s, np.nan), np.where(inside, dy * cos, np.nan)


def fill_and_smooth(s: np.ndarray, usable: np.ndarray, bounds: np.ndarray, cfg: Config):
    """Abscissa per tick: interpolate over short defects inside a run, then smooth (1.1 s)."""
    out = np.where(usable, s, np.nan)
    for a, b in bounds:
        part = out[a : b + 1]
        ok = np.isfinite(part)
        if ok.sum() < 2:
            continue
        if not ok.all():
            idx = np.arange(len(part))
            good = idx[ok]
            nxt = np.searchsorted(good, idx)
            inner = ~ok & (nxt > 0) & (nxt < len(good))
            gap = good[np.clip(nxt, 0, len(good) - 1)] - good[np.clip(nxt - 1, 0, len(good) - 1)]
            fill = inner & (gap - 1 <= cfg.max_fill_ticks)
            part[fill] = np.interp(idx[fill], good, part[ok])
            ok = np.isfinite(part)
        edges = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(np.int8)))
        for i0, i1 in zip(edges[::2], edges[1::2], strict=True):
            if i1 - i0 > 25:
                part[i0:i1] = savgol_filter(part[i0:i1], 11, 2)
    return out


def find_passes(loggers: list[Logger], cfg: Config) -> list[dict]:
    """Passes of one dataset (all its sensors ride the same car): reversals of the pooled
    1 s abscissa. A pass is at least ``min_pass_m`` long."""
    parts = []
    for lg in loggers:
        ok = lg.tk["usable"].to_numpy()
        parts.append(pd.DataFrame({"t": np.floor(lg.tk["t"][ok]), "s": lg.tk["s_raw"][ok]}))
    pooled = pd.concat(parts).groupby("t").s.median()
    passes = zigzag_passes(pooled.index.to_numpy(), pooled.to_numpy(), cfg.reversal_m)
    return [p for p in passes if abs(p["s1"] - p["s0"]) >= cfg.min_pass_m]


def find_stops(loggers_by_dataset: dict[int, list[Logger]], passes: dict, cfg: Config):
    """Places where trains stand still on the line: standstill episodes of the pooled 1 s
    speed, plus the reversal points, clustered along the abscissa."""
    events = []
    for ds, loggers in loggers_by_dataset.items():
        parts = []
        for lg in loggers:
            ok = lg.tk["usable"].to_numpy()
            parts.append(
                pd.DataFrame(
                    {
                        "t": np.floor(lg.tk["t"][ok]),
                        "s": lg.tk["s_raw"][ok],
                        "v": lg.tk["speed"][ok],
                    }
                )
            )
        sec = pd.concat(parts).groupby("t").agg(s=("s", "median"), v=("v", "median"))
        still = sec[sec.v < cfg.stop_kmh]
        if len(still):
            ep = np.r_[0, np.cumsum(np.diff(still.index.to_numpy()) > 3)]
            for _, g in still.groupby(ep):
                if len(g) >= cfg.stop_min_s:
                    events.append((float(g.s.median()), float(len(g)), ds, "standstill"))
        for p in passes[ds]:
            events.append((p["s0"], 0.0, ds, "reversal"))
            events.append((p["s1"], 0.0, ds, "reversal"))
    cols = ["pk_m", "n_events", "n_standstill", "n_reversal", "dwell_s", "datasets"]
    if not events:
        return pd.DataFrame(columns=["stop_id", *cols])
    ev = pd.DataFrame(events, columns=["s", "dwell", "ds", "kind"]).sort_values("s")
    cluster = np.r_[0, np.cumsum(np.diff(ev.s.to_numpy()) > cfg.stop_gap_m)]
    rows = []
    for _, g in ev.groupby(cluster):
        dwell = float(g.dwell.sum())
        if len(g) < 2 and dwell < 30:  # a single short halt is not a stop of the line
            continue
        w = g[g.kind == "standstill"] if (g.kind == "standstill").any() else g
        rows.append(
            {
                "pk_m": round(float(w.s.median()), 1),
                "n_events": len(g),
                "n_standstill": int((g.kind == "standstill").sum()),
                "n_reversal": int((g.kind == "reversal").sum()),
                "dwell_s": round(dwell),
                "datasets": "+".join(str(d) for d in sorted(g.ds.unique())),
            }
        )
    stops = pd.DataFrame(rows, columns=cols)
    stops.insert(0, "stop_id", np.arange(len(stops)))
    return stops


def segment_table(ref: dict, passes: dict, stops: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Geometry per 20 m segment. ``pk_m`` is the start of the segment [pk_m, pk_m + 20)."""
    k0 = int(np.floor(round(float(ref["s"][0]), 6) / cfg.seg_m))
    k1 = int(np.ceil(round(float(ref["s"][-1]), 6) / cfg.seg_m))
    ids = np.arange(k0, k1)
    mid = (ids + 0.5) * cfg.seg_m
    xs = np.interp(mid, ref["s"], ref["x"])
    ys = np.interp(mid, ref["s"], ref["y"])
    heading = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs)))
    curv = np.gradient(savgol_filter(heading, 7, 2), cfg.seg_m)  # rad/m, along increasing PK
    seg = pd.DataFrame(
        {
            "segment_id": ids,
            "pk_m": ids * cfg.seg_m,
            "block_id": np.floor(ids * cfg.seg_m / cfg.block_m).astype(int),
            "x_m": np.round(xs - np.interp(0.0, ref["s"], ref["x"]), 1),
            "y_m": np.round(ys - np.interp(0.0, ref["s"], ref["y"]), 1),
            "heading_deg": np.round(np.degrees(heading), 2),
            "curvature_per_km": np.round(curv * 1000, 4),
        }
    )
    main = np.zeros(len(ids), bool)
    for ds, plist in passes.items():
        lo = np.array([min(p["s0"], p["s1"]) for p in plist])
        hi = np.array([max(p["s0"], p["s1"]) for p in plist])
        n = ((lo[None, :] <= mid[:, None]) & (mid[:, None] <= hi[None, :])).sum(axis=1)
        seg[f"n_passes_d{ds}"] = n
        if len(plist):
            main |= n > cfg.main_line_share * len(plist)
    if main.any():
        i = np.flatnonzero(main)
        main[i[0] : i[-1] + 1] = True
        # trains turn back a little short of the end of the line: a short tail is still the line
        tail = int(cfg.terminal_tail_m / cfg.seg_m)
        if i[0] <= tail:
            main[: i[0]] = True
        if len(main) - 1 - i[-1] <= tail:
            main[i[-1] :] = True
    seg["line_id"] = np.where(main, "L1", "depot_link")
    if len(stops):
        dist = np.abs(mid[:, None] - stops.pk_m.to_numpy()[None, :]).min(axis=1)
        seg["dist_to_stop_m"] = np.round(dist, 1)
    else:
        seg["dist_to_stop_m"] = np.nan
    seg["_lat"] = LAT0 + ys / 110_574.0
    seg["_lon"] = LON0 + xs / (np.cos(np.radians(LAT0)) * 111_320.0)
    return seg


# ------------------------------------------------------------------ filter


def highpass_runs(acc: np.ndarray, bounds: np.ndarray, cutoff_hz: float, min_rows: int):
    """Zero-phase 4th-order Butterworth high-pass, one continuous run at a time (float32 out).

    Runs shorter than ``min_rows`` stay NaN. Yields nothing across a recording hole.
    """
    sos = butter(4, cutoff_hz, btype="highpass", fs=FS_ACC, output="sos")
    hp = np.full(acc.shape, np.nan, np.float32)
    for a, b in bounds:
        r0, r1 = a * ROWS_PER_TICK, (b + 1) * ROWS_PER_TICK
        if r1 - r0 > min_rows:
            hp[r0:r1] = sosfiltfilt(sos, acc[r0:r1].astype(np.float64), axis=0)
    return hp


# ------------------------------------------------------------------ aggregate


def rows_from_ticks(s: np.ndarray, run: np.ndarray) -> np.ndarray:
    """Abscissa at row rate: linear between ticks, extrapolated (never interpolated towards
    the next recording) on the last tick of a run."""
    n_t = len(s)
    ends = np.flatnonzero(np.r_[run[1:] != run[:-1], True])
    prev = np.maximum(ends - 1, 0)
    same = (run[prev] == run[ends]) & (prev != ends)
    s_end = s[ends] + np.where(same, s[ends] - s[prev], 0.0) * (1 - 0.5 / ROWS_PER_TICK)
    kr = np.r_[np.arange(n_t) * float(ROWS_PER_TICK), (ends + 1) * ROWS_PER_TICK - 0.5]
    ks = np.r_[s, s_end]
    order = np.argsort(kr, kind="stable")
    out = np.interp(np.arange(n_t * ROWS_PER_TICK), kr[order], ks[order])
    out[np.repeat(~np.isfinite(s), ROWS_PER_TICK)] = np.nan
    return out


def aggregate_logger(lg: Logger, seg: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Cells of one sensor: one row per (pass, segment) that has filtered samples."""
    tk = lg.tk
    n = lg.n_rows
    rep = ROWS_PER_TICK
    run_t = tk["run"].to_numpy()
    s_row = rows_from_ticks(tk["s"].to_numpy(), run_t)
    pass_row = np.repeat(tk["pass_id"].to_numpy(), rep)
    filtered = np.isfinite(lg.hp[:, 0])
    on_line = np.isfinite(s_row)
    use = on_line & (pass_row >= 0) & filtered
    acct = {
        "rows": n,
        "rows_off_line": int((~on_line).sum()),
        "rows_no_pass": int((on_line & (pass_row < 0)).sum()),
        "rows_unfiltered_short_run": int((on_line & (pass_row >= 0) & ~filtered).sum()),
    }
    for bit, name in GPS_REASONS.items():
        acct[f"rows_gps_{name}"] = int(((tk["flag"].to_numpy() & bit) > 0).sum()) * rep
    rows = np.flatnonzero(use)
    k0 = int(seg.segment_id.iloc[0])
    n_seg = len(seg)
    seg_i = np.floor(s_row[rows] / cfg.seg_m).astype(np.int64) - k0
    inside = (seg_i >= 0) & (seg_i < n_seg)
    rows, seg_i = rows[inside], seg_i[inside]
    code = pass_row[rows].astype(np.int64) * n_seg + seg_i
    cells, inv = np.unique(code, return_inverse=True)
    m = len(cells)
    tick = rows // rep

    def total(w) -> np.ndarray:
        return np.bincount(inv, weights=w, minlength=m)

    cnt = np.bincount(inv, minlength=m).astype(float)
    hp = lg.hp[rows].astype(np.float64)
    sq = hp**2
    e2 = sq.sum(axis=1)
    mean2 = np.stack([total(sq[:, i]) for i in range(3)]) / cnt
    vrms = np.sqrt(total(e2) / cnt)
    by = pd.Series(e2).groupby(inv)
    apeak = np.sqrt(by.max().to_numpy())
    # kurtosis per axis (central moments, Gaussian = 3), averaged with the axis energies
    kurt_num, kurt_den = np.zeros(m), np.zeros(m)
    for i in range(3):
        a = hp[:, i]
        mu = total(a) / cnt
        m2 = mean2[i] - mu**2
        m3r, m4r = total(a**3) / cnt, total(sq[:, i] ** 2) / cnt
        m4 = m4r - 4 * mu * m3r + 6 * mu**2 * mean2[i] - 3 * mu**4
        with np.errstate(invalid="ignore", divide="ignore"):
            kurt_num += np.where(m2 > 0, m4 / m2, 0.0)  # = m2 * (m4 / m2²)
        kurt_den += m2
    del hp, sq
    alt = [np.sqrt(total(lg.e2_alt[rows, j].astype(np.float64)) / cnt) for j in range(2)]

    speed_t = tk["speed"].to_numpy(dtype=float)
    speed_ok = (tk["flag"].to_numpy() & F_SPEED) == 0
    w_ok = speed_ok[tick].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        speed = total(np.where(speed_ok[tick], speed_t[tick], 0.0)) / total(w_ok)
        kurt = kurt_num / kurt_den
        crest = apeak / vrms
        n_exp = FS_ACC * cfg.seg_m * 3.6 / speed
    accel = total(np.nan_to_num(tk["accel"].to_numpy()[tick])) / cnt
    temp = total(tk["temperature"].to_numpy(dtype=float)[tick]) / cnt
    first = pd.Series(rows).groupby(inv).min().to_numpy()
    t_start = tk["t"].to_numpy()[first // rep] + (first % rep) * ROW_S
    run_r = pd.Series(run_t[tick]).groupby(inv)
    gap = run_r.min().to_numpy() != run_r.max().to_numpy()
    gps = total((tk["flag"].to_numpy()[tick] > 0).astype(float)) > 0
    edge = pd.Series(tk["edge_s"].to_numpy()[tick]).groupby(inv).min().to_numpy()

    reasons = [
        ("gps_fault", gps),
        ("recording_gap", gap),
        ("low_speed", ~(speed >= cfg.min_speed_kmh)),
        ("few_points", cnt < cfg.min_points),
        ("incomplete", ~(cnt >= cfg.min_fill * n_exp)),
        ("overfilled", cnt > cfg.max_fill * n_exp),
    ]
    reason = np.full(m, "", dtype=object)
    for name, mask in reasons:
        reason[mask] = np.where(reason[mask] == "", name, reason[mask] + "|" + name)
    valid = reason == ""

    p = (cells // n_seg).astype(int)
    k = (cells % n_seg).astype(int)
    direction = lg.pass_dir[p]
    out = pd.DataFrame(
        {
            "dataset": lg.dataset,
            "train": lg.src.train,
            "car": lg.src.car,
            "sensor": lg.sensor,
            "line_id": seg.line_id.to_numpy()[k],
            "pass_id": p,
            "direction": direction,
            "segment_id": seg.segment_id.to_numpy()[k],
            "pk_m": seg.pk_m.to_numpy()[k],
            "block_id": seg.block_id.to_numpy()[k],
            "n_points": cnt.astype(int),
            "dt_s": cnt / FS_ACC,
            "n_expected": np.round(n_exp, 1),
            "edge_s": np.round(edge, 1),
            "valid": valid,
            "invalid_reason": reason,
            "vrms_g": vrms,
            "rms_x_g": np.sqrt(mean2[0]),
            "rms_y_g": np.sqrt(mean2[1]),
            "rms_z_g": np.sqrt(mean2[2]),
            "apeak_g": apeak,
            "crest_factor": crest,
            "kurtosis": kurt,
            "vrms_g_hp05": alt[0],
            "vrms_g_hp2": alt[1],
            "speed_kmh": speed,
            "accel_train_ms2": accel,
            # signed in the direction of travel: positive = the train turns left
            "curvature_per_km": seg.curvature_per_km.to_numpy()[k] * direction,
            "dist_to_stop_m": seg.dist_to_stop_m.to_numpy()[k],
            "temperature_c": temp,
            "t_start": t_start,
        }
    )[CELL_COLUMNS]
    acct["rows_in_valid_cells"] = int(cnt[valid].sum())
    acct["rows_in_invalid_cells"] = int(cnt[~valid].sum())
    acct["rows_beyond_segments"] = int((~inside).sum())
    acct["cells"] = int(m)
    acct["cells_valid"] = int(valid.sum())
    for name, _ in reasons:
        acct[f"cells_invalid_{name}"] = int(pd.Series(reason).str.contains(name).sum())
    return out, acct


# ------------------------------------------------------------------ pipeline


def _prepare_ticks(lg: Logger, cfg: Config) -> None:
    tk = lg.tk
    t, run, stats = rebuild_clock(tk["sync"].to_numpy(), tk["time"].to_numpy(), gaps=cfg.gaps)
    tk["t"], tk["run"] = t, run
    tk["x"], tk["y"] = to_local(tk["latitude"].to_numpy(), tk["longitude"].to_numpy())
    tk["flag"] = clean_gps(tk, cfg)
    bounds = run_bounds(run)
    tk["v_ms"], tk["accel"] = smooth_speed(tk, bounds, cfg)
    tk.loc[tk["accel"].abs() > cfg.max_accel_ms2, "flag"] |= F_ACCEL
    pos = np.arange(len(tk))
    tk["edge_s"] = np.minimum(pos - bounds[run, 0], bounds[run, 1] - pos) * TICK_S
    lg.stats |= {f"clock.{k}": v for k, v in stats.items()}
    flag = tk["flag"].to_numpy()
    lg.stats |= {
        f"gps.ticks_{name}": int(((flag & bit) > 0).sum()) for bit, name in GPS_REASONS.items()
    }
    lg.stats["gps.ticks_any_defect"] = int((flag > 0).sum())
    span = pd.to_datetime([t[0], t[-1]], unit="s", utc=True).tz_convert("Europe/Paris")
    lg.stats["start_paris"] = span[0].isoformat(timespec="seconds")
    lg.stats["end_paris"] = span[1].isoformat(timespec="seconds")
    lg.stats["recorded_min"] = round(lg.n_rows / FS_ACC / 60, 1)


def _segment(loggers: list[Logger], cfg: Config) -> dict:
    datasets = sorted({lg.dataset for lg in loggers})
    by_ds = {d: [lg for lg in loggers if lg.dataset == d] for d in datasets}
    # all fixes go in, as in the first overview: the line is a median per 10 m bin, robust to
    # the few GPS defects, and its two ends depend on which bins pass the quality test
    ref = build_reference([[lg.tk for lg in by_ds[d]] for d in datasets], cfg)
    for lg in loggers:
        tk = lg.tk
        s, d = project(tk["x"].to_numpy(), tk["y"].to_numpy(), ref, cfg.abscissa)
        s_x, _ = project(tk["x"].to_numpy(), tk["y"].to_numpy(), ref, "x")
        flag = tk["flag"].to_numpy()
        moving = (flag == 0) & np.isfinite(d) & (tk["speed"].to_numpy() > cfg.min_speed_kmh)
        d_med = float(np.median(d[moving])) if moving.any() else 0.0
        on = np.isfinite(d) & (np.abs(d - d_med) <= cfg.max_lateral_m)
        on &= (s >= ref["s"][0]) & (s <= ref["s"][-1])
        tk["s_raw"], tk["d"], tk["on_line"] = s, d - d_med, on
        tk["usable"] = on & (flag == 0)
        q = np.percentile(d[moving], [25, 75]) if moving.any() else [np.nan, np.nan]
        lg.stats |= {
            "gps.lateral_offset_median_m": round(d_med, 2),
            "gps.lateral_iqr_m": round(float(q[1] - q[0]), 2),
            "gps.ticks_off_line": int((~on).sum()),
            "gps.abscissa_shift_from_lateral_median_m": round(
                float(np.median(np.abs(s - s_x)[moving])), 2
            )
            if moving.any()
            else None,
            "gps.abscissa_shift_from_lateral_p95_m": round(
                float(np.percentile(np.abs(s - s_x)[moving], 95)), 2
            )
            if moving.any()
            else None,
        }
    passes = {d: find_passes(by_ds[d], cfg) for d in datasets}
    for lg in loggers:
        tk = lg.tk
        t = tk["t"].to_numpy()
        pid = np.full(len(tk), -1, np.int32)
        for i, p in enumerate(passes[lg.dataset]):
            pid[(t >= p["t0"]) & (t <= p["t1"])] = i
        tk["pass_id"] = pid
        lg.pass_dir = np.array([p["dir"] for p in passes[lg.dataset]], dtype=int)
        tk["s"] = fill_and_smooth(
            tk["s_raw"].to_numpy(), tk["usable"].to_numpy(), run_bounds(tk["run"].to_numpy()), cfg
        )
        # lateral offset by direction of travel: a gap of a few metres = two tracks
        for sign, name in ((1, "east"), (-1, "west")):
            m = tk["usable"].to_numpy() & (tk["speed"].to_numpy() > cfg.min_speed_kmh) & (pid >= 0)
            if len(passes[lg.dataset]):
                m &= lg.pass_dir[np.clip(pid, 0, None)] == sign
            lg.stats[f"gps.lateral_median_{name}bound_m"] = (
                round(float(np.median(tk["d"].to_numpy()[m])), 2) if m.any() else None
            )
    stops = find_stops(by_ds, passes, cfg)
    seg = segment_table(ref, passes, stops, cfg)
    return {"ref": ref, "passes": passes, "stops": stops, "segments": seg, "by_ds": by_ds}


def _reversal_offsets(by_ds: dict, passes: dict) -> dict:
    """Along-track disagreement between the loggers of one car, read where the train turns
    back: extreme abscissa per pass, relative to the median of the sensors. Diagnostic only."""
    out = {}
    for ds, loggers in by_ds.items():
        ext = {}
        for lg in loggers:
            tk = lg.tk[lg.tk["usable"] & (lg.tk["pass_id"] >= 0)]
            g = tk.groupby("pass_id").s_raw
            ext[lg.sensor] = pd.concat([g.min().rename("lo"), g.max().rename("hi")], axis=1)
        for end in ("lo", "hi"):
            tab = pd.DataFrame({k: v[end] for k, v in ext.items()}).dropna()
            # only passes that end at a terminal seen by every sensor (within 60 m of each other)
            tab = tab[(tab.max(axis=1) - tab.min(axis=1)) < 60]
            if len(tab) >= 3:
                rel = tab.sub(tab.median(axis=1), axis=0).median()
                for k, v in rel.items():
                    out[f"D{ds}.{k}.along_track_at_{'west' if end == 'lo' else 'east'}_turn_m"] = (
                        round(float(v), 1)
                    )
    return out


def prepare(
    dataset_dirs: list[str | Path],
    out_dir: str | Path | None = "data/processed",
    cfg: Config | None = None,
    *,
    phase=None,
    gyro: bool = False,
) -> dict:
    """Run the whole preprocessing. Returns the tables and flat metrics; writes CSVs to
    ``out_dir`` unless it is None. ``phase`` is ``Run.phase`` when the run is tracked."""
    cfg = cfg or Config()
    phase = phase or (lambda name: nullcontext())
    metrics: dict = {}
    clock: dict = {}

    def timed(name: str):
        class _T:
            def __enter__(self):
                self.cm = phase(name)
                self.cm.__enter__()
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                clock[name] = time.perf_counter() - self.t0
                return self.cm.__exit__(*exc)

        return _T()

    with timed("load"):
        loggers = [
            read_logger(f, i + 1, gyro=gyro)
            for i, d in enumerate(dataset_dirs)
            for f in dataset_files(d)
        ]
    with timed("clean"):
        for lg in loggers:
            _prepare_ticks(lg, cfg)
    with timed("segment"):
        geo = _segment(loggers, cfg)
    seg, passes, stops, by_ds = geo["segments"], geo["passes"], geo["stops"], geo["by_ds"]
    if gyro:
        return {"loggers": loggers, **geo, "metrics": _gyro_metrics(loggers, seg, cfg)}
    with timed("filter"):
        for lg in loggers:
            bounds = run_bounds(lg.tk["run"].to_numpy())
            lg.hp = highpass_runs(lg.acc, bounds, cfg.cutoff_hz, cfg.min_filter_rows)
            lg.e2_alt = np.empty((lg.n_rows, len(cfg.alt_cutoffs_hz)), np.float32)
            for j, fc in enumerate(cfg.alt_cutoffs_hz):
                alt = highpass_runs(lg.acc, bounds, fc, cfg.min_filter_rows)
                lg.e2_alt[:, j] = (alt.astype(np.float64) ** 2).sum(axis=1)
            lg.acc = None
    with timed("aggregate"):
        tables = []
        for lg in loggers:
            cells, acct = aggregate_logger(lg, seg, cfg)
            lg.hp = lg.e2_alt = None
            tables.append(cells)
            metrics |= {f"{lg.key}.{k}": v for k, v in (lg.stats | acct).items()}
        cells = pd.concat(tables, ignore_index=True)
        cells = cells.sort_values(
            ["dataset", "sensor", "pass_id", "segment_id"], kind="stable"
        ).reset_index(drop=True)
        valid = cells[cells.valid]
        seg = seg.merge(
            valid.groupby("segment_id").size().rename("n_valid_cells"), on="segment_id", how="left"
        )
        seg["n_valid_cells"] = seg["n_valid_cells"].fillna(0).astype(int)
        for d in by_ds:
            n = valid[valid.dataset == d].groupby("segment_id").size()
            seg[f"n_valid_cells_d{d}"] = seg.segment_id.map(n).fillna(0).astype(int)
        metrics |= _summary(cells, seg, passes, stops, loggers, cfg, geo["ref"]["core_s"][1])
        metrics |= _reversal_offsets(by_ds, passes)
        pass_rows = [
            {
                "dataset": d,
                "pass_id": i,
                "direction": p["dir"],
                "t_start": round(p["t0"], 1),
                "t_end": round(p["t1"], 1),
                "pk_from_m": round(p["s0"], 1),
                "pk_to_m": round(p["s1"], 1),
            }
            for d, plist in passes.items()
            for i, p in enumerate(plist)
        ]
        pass_table = pd.DataFrame(pass_rows)
        if out_dir is not None:
            write_tables(out_dir, cells, seg, pass_table, stops, cfg)
    rows = sum(lg.n_rows for lg in loggers)
    for name, sec in clock.items():
        metrics[f"time.{name}_s_per_million_rows"] = round(sec / rows * 1e6, 3)
    metrics["time.total_s_per_million_rows"] = round(sum(clock.values()) / rows * 1e6, 3)
    metrics["rows_total"] = rows
    return {
        "cells": cells,
        "segments": seg.drop(columns=["_lat", "_lon"]),
        "segments_map": seg[["segment_id", "line_id", "_lat", "_lon"]].rename(
            columns={"_lat": "latitude", "_lon": "longitude"}
        ),
        "passes": pass_table,
        "stops": stops,
        "metrics": metrics,
    }


def _summary(cells, seg, passes, stops, loggers, cfg: Config, core_m: float) -> dict:
    out: dict = {}
    main = seg[seg.line_id == "L1"]
    out["line.reference_m"] = round(float(len(seg) * cfg.seg_m), 1)
    out["line.first_dataset_frozen_m"] = round(core_m, 1)
    out["line.first_dataset_frozen_segments"] = int(np.ceil(core_m / cfg.seg_m))
    out["line.segments"] = int(len(seg))
    out["line.main_segments"] = int(len(main))
    out["line.main_pk_from_m"] = float(main.pk_m.min()) if len(main) else None
    out["line.main_pk_to_m"] = float(main.pk_m.max() + cfg.seg_m) if len(main) else None
    out["line.depot_link_segments"] = int((seg.line_id == "depot_link").sum())
    out["line.stops"] = int(len(stops))
    valid = cells[cells.valid]
    for d, plist in passes.items():
        out[f"D{d}.passes"] = len(plist)
        c = valid[(valid.dataset == d) & (valid.line_id == "L1")]
        ids = c.segment_id.unique()
        out[f"D{d}.main_segments_with_valid_cells"] = int(len(ids))
        if len(ids):
            out[f"D{d}.main_pk_from_m"] = float(ids.min() * cfg.seg_m)
            out[f"D{d}.main_pk_to_m"] = float((ids.max() + 1) * cfg.seg_m)
        out[f"D{d}.cells"] = int((cells.dataset == d).sum())
        out[f"D{d}.cells_valid"] = int((valid.dataset == d).sum())
        out[f"D{d}.cells_valid_main"] = int(len(c))
        # abscissa and GPS speed agree when a cell holds the points its speed predicts
        fill = (c.n_points / c.n_expected).quantile([0.05, 0.5, 0.95])
        out[f"D{d}.fill_ratio_p05_p50_p95"] = [round(float(q), 3) for q in fill]
    sets = {d: set(valid[(valid.dataset == d)].segment_id.unique()) for d in passes}
    ds = sorted(sets)
    for i, a in enumerate(ds):
        for b in ds[i + 1 :]:
            both = sets[a] & sets[b]
            out[f"overlap.D{a}_D{b}.common_m"] = len(both) * cfg.seg_m
            out[f"overlap.D{a}_D{b}.only_D{a}_m"] = len(sets[a] - sets[b]) * cfg.seg_m
            out[f"overlap.D{a}_D{b}.only_D{b}_m"] = len(sets[b] - sets[a]) * cfg.seg_m
            new_main = (sets[b] - sets[a]) & set(seg[seg.line_id == "L1"].segment_id)
            out[f"overlap.D{a}_D{b}.only_D{b}_main_line_m"] = len(new_main) * cfg.seg_m
            share = len(both) / len(sets[a]) if sets[a] else float("nan")
            out[f"overlap.D{a}_D{b}.share_of_D{a}_seen_again"] = round(share, 3)
    for lg in loggers:
        c = cells[(cells.dataset == lg.dataset) & (cells.sensor == lg.sensor)]
        v = c[c.valid]
        out[f"{lg.key}.vrms_median_g"] = round(float(v.vrms_g.median()), 4) if len(v) else None
        out[f"{lg.key}.apeak_max_g"] = round(float(v.apeak_g.max()), 3) if len(v) else None
    out["cells"] = int(len(cells))
    out["cells_valid"] = int(len(valid))
    return out


def write_tables(out_dir, cells, seg, pass_table, stops, cfg: Config) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "cells.csv", index=False, float_format="%.6g")
    seg.drop(columns=["_lat", "_lon"]).to_csv(out / "segments.csv", index=False)
    # latitude/longitude live in their own file: for the map, never joined into model inputs
    seg[["segment_id", "line_id", "_lat", "_lon"]].rename(
        columns={"_lat": "latitude", "_lon": "longitude"}
    ).to_csv(out / "segments_map.csv", index=False, float_format="%.7f")
    pass_table.to_csv(out / "passes.csv", index=False)
    stops.to_csv(out / "stops.csv", index=False)
    (out / "prep_meta.json").write_text(json.dumps({"config": asdict(cfg)}, indent=1) + "\n")


def load_cells(path: str | Path = "data/processed/cells.csv") -> pd.DataFrame:
    """Read the table of cells with stable dtypes (``invalid_reason`` is '' when valid)."""
    return pd.read_csv(
        path,
        dtype={"sensor": "string", "car": "string", "line_id": "string"},
        keep_default_na=False,
        na_values={c: [""] for c in CELL_COLUMNS if c != "invalid_reason"},
    )


def compare_with_overview(cells: pd.DataFrame, overview_json: str | Path, segment: int) -> dict:
    """Non-regression against the first overview run (its ``artifacts/overview.json``): same
    cells of dataset 1, and the reference hot spot. Returns flat metrics, prefix ``ref.``."""
    ref = json.loads(Path(overview_json).read_text())
    d1 = cells[(cells.dataset == 1) & cells.valid]
    out: dict = {
        "ref.run_id": ref.get("run_id"),
        "ref.line_length_m": ref["line_length_m"],
        "ref.n_segments": ref["n_segments"],
        "ref.n_passes": len(ref["passes"]),
    }
    hot_ref, hot_speed = [], []
    for key, mats in ref["matrices_mg_kmh"].items():
        vr = np.array([[np.nan if q is None else q for q in r] for r in mats["vrms_mg"]]) / 1000
        sp = np.array([[np.nan if q is None else q for q in r] for r in mats["speed_kmh"]], float)
        hot_ref.append(vr[:, segment])
        hot_speed.append(sp[:, segment])
        c = d1[d1.sensor == key.split("-", 1)[1]]
        c = c[(c.segment_id >= 0) & (c.segment_id < vr.shape[1]) & (c.pass_id < vr.shape[0])]
        old = vr[c.pass_id.to_numpy(), c.segment_id.to_numpy()]
        both = np.isfinite(old)
        rel = (c.vrms_g.to_numpy()[both] - old[both]) / old[both] * 100
        out[f"ref.{key}.cells_ref"] = int(np.isfinite(vr).sum())
        out[f"ref.{key}.cells_valid_now"] = int(len(c))
        out[f"ref.{key}.cells_both"] = int(both.sum())
        q = np.percentile(rel, [5, 50, 95]) if both.any() else [np.nan] * 3
        out[f"ref.{key}.vrms_rel_diff_pct_p05_p50_p95"] = [round(float(v), 2) for v in q]
        out[f"ref.{key}.cells_diff_gt_5pct_share"] = round(float(np.mean(np.abs(rel) > 5)), 4)
    hot_ref, hot_speed = np.concatenate(hot_ref), np.concatenate(hot_speed)
    tag = f"ref.segment_{segment}"
    out[f"{tag}.ref_vrms_median_g"] = round(float(np.nanmedian(hot_ref)), 4)
    out[f"{tag}.ref_speed_median_kmh"] = round(float(np.nanmedian(hot_speed)), 1)
    out[f"{tag}.ref_n"] = int(np.isfinite(hot_ref).sum())
    valid = cells[cells.valid & (cells.segment_id == segment)]
    for d, g in valid.groupby("dataset"):
        out[f"{tag}.D{d}.vrms_median_g"] = round(float(g.vrms_g.median()), 4)
        out[f"{tag}.D{d}.speed_median_kmh"] = round(float(g.speed_kmh.median()), 1)
        out[f"{tag}.D{d}.n"] = int(len(g))
    return out


# ------------------------------------------------------------------ gyroscope (exploration)


def _gyro_metrics(loggers: list[Logger], seg: pd.DataFrame, cfg: Config) -> dict:
    """Does the curvature from GPS follow the gyroscope? Correlation between the yaw rate a
    train should feel (speed x curvature, in its direction of travel) and each gyro axis,
    per tick and per (pass, segment). Exploration only: nothing here reaches a table."""
    out: dict = {}
    mid = (seg.segment_id.to_numpy() + 0.5) * cfg.seg_m
    curv = seg.curvature_per_km.to_numpy() / 1000.0
    for lg in loggers:
        tk = lg.tk
        pid = tk["pass_id"].to_numpy()
        s = tk["s"].to_numpy()
        m = (pid >= 0) & np.isfinite(s) & (tk["flag"].to_numpy() == 0)
        m &= tk["speed"].to_numpy() > cfg.min_speed_kmh
        m &= np.isfinite(lg.gyro_tick).all(axis=1) & np.isfinite(tk["v_ms"].to_numpy())
        out[f"{lg.key}.gyro_nan_rows"] = lg.stats.get("gyro_nan_rows")
        if m.sum() < 100:
            continue
        direction = lg.pass_dir[pid[m]]
        expected = tk["v_ms"].to_numpy()[m] * np.interp(s[m], mid, curv) * direction
        cell = pid[m].astype(np.int64) * 1_000_000 + np.floor(s[m] / cfg.seg_m).astype(np.int64)
        best = (0.0, "")
        for i, ax in enumerate(GYRO):
            g = lg.gyro_tick[m, i].astype(float)
            r_tick = float(np.corrcoef(expected, g)[0, 1])
            agg = pd.DataFrame({"c": cell, "e": expected, "g": g}).groupby("c").mean()
            r_cell = float(np.corrcoef(agg.e, agg.g)[0, 1])
            out[f"{lg.key}.{ax}.r_tick"] = round(r_tick, 3)
            out[f"{lg.key}.{ax}.r_cell"] = round(r_cell, 3)
            if abs(r_cell) > abs(best[0]):
                best = (r_cell, ax)
                out[f"{lg.key}.best_slope_gyro_per_rad_s"] = round(
                    float(np.polyfit(agg.e, agg.g, 1)[0]), 2
                )
        out[f"{lg.key}.best_axis"] = best[1]
        out[f"{lg.key}.best_r_cell"] = round(best[0], 3)
        out[f"{lg.key}.n_ticks"] = int(m.sum())
    return out


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pw.alstom_prep", description=__doc__.split("\n")[0]
    )
    ap.add_argument("datasets", nargs="+", help="one directory of CSVs per dataset, in order")
    ap.add_argument("--out", default="data/processed", help="where the tables are written")
    ap.add_argument("--abscissa", choices=["orthogonal", "x"], default="orthogonal")
    ap.add_argument("--gaps", choices=["sync", "time1s"], default="sync")
    ap.add_argument("--gyro-check", action="store_true", help="exploration: GPS curvature vs gyro")
    ap.add_argument("--no-log", action="store_true", help="no tracked run (tests, Docker)")
    ap.add_argument("--reference", help="overview.json of the first overview run, to compare with")
    ap.add_argument("--reference-segment", type=int, default=271, help="its hot spot (PK 5.42)")
    args = ap.parse_args(argv)
    cfg = Config(abscissa=args.abscissa, gaps=args.gaps)
    files = [f for d in args.datasets for f in dataset_files(d)]
    if args.no_log:
        res = prepare(
            args.datasets, None if args.gyro_check else args.out, cfg, gyro=args.gyro_check
        )
        print(json.dumps(res["metrics"], indent=1, default=str))
        return 0
    from pw.tracking import run

    name = "alstom-gyro-check" if args.gyro_check else "alstom-prep"
    hypothesis = (
        "Exploration, not a model: the curvature derived from the GPS reference line follows "
        "the gyroscope's yaw rate, so the gyroscope is not needed as an input."
        if args.gyro_check
        else "Preprocessing, not a model: every dataset reduces to cells (sensor x pass x 20 m "
        "segment) on one common line, and part 1 reproduces run 20261205-002736-alstom-overview."
    )
    config = asdict(cfg) | {
        "datasets": {str(i + 1): str(d) for i, d in enumerate(args.datasets)},
        "files": [f.name for f in files],
        "usecols": USECOLS + (GYRO if args.gyro_check else []),
        "highpass": "butter4 sosfiltfilt per continuous run",
        "out": None if args.gyro_check else args.out,
    }
    with run(name, hypothesis=hypothesis, config=config, data_paths=files) as r:
        res = prepare(
            args.datasets,
            None if args.gyro_check else args.out,
            cfg,
            phase=r.phase,
            gyro=args.gyro_check,
        )
        if args.reference and not args.gyro_check:
            res["metrics"] |= compare_with_overview(
                res["cells"], args.reference, args.reference_segment
            )
        r.log_metrics(res["metrics"])
        print(json.dumps(res["metrics"], indent=1, default=str))
        if not args.gyro_check:
            print("tables:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
