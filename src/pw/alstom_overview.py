"""Alstom subject: first end-to-end description of part 1 (line, passes, 20 m segments).

    uv run python -m pw.alstom_overview data/raw/vendredi/csv/*.csv

Builds a reference line, cuts it into 20 m segments, splits the night into passes and
computes ``Vrms`` / ``apeak`` per (sensor, pass, segment), plus spectra, regimes and
leave-one-pass-out baselines. Everything written is an aggregate: the payload goes to the
run's ``artifacts/overview.json`` (git-ignored) and the headline numbers to ``run.json``.

Positions are published in local metres from the west end of the line, never as
latitude/longitude.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, savgol_filter, sosfiltfilt

from pw.alstom import ACC, FS_ACC, parse_name, read_logger

SEG_M = 20.0  # segment length required by the brief
ROWS_PER_TICK = 20
MOVING_KMH = 20.0  # two of the three loggers only record above ~20 km/h
LAT0, LON0 = 43.29, -0.33  # projection origin only; never written to the payload
NFFT = 512
REF_MIN_KMH = 8.0  # fixes slower than this are too noisy to draw the reference line


def to_local(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = (lon - LON0) * np.cos(np.radians(LAT0)) * 111_320.0
    y = (lat - LAT0) * 110_574.0
    return x, y


def tick_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per GPS tick (the first of its 20 accelerometer rows)."""
    if len(df) % ROWS_PER_TICK:
        raise ValueError("file is not a whole number of 20-row ticks")
    tk = df.iloc[::ROWS_PER_TICK][
        ["sync_point", "time", "latitude", "longitude", "altitude", "speed", "temperature"]
    ].reset_index(drop=True)
    tk["x"], tk["y"] = to_local(tk.latitude.to_numpy(), tk.longitude.to_numpy())
    return tk


def tick_segments(tk: pd.DataFrame) -> np.ndarray:
    """Recording segments as (first tick, last tick), split at gaps above 1 s."""
    t = tk.time.to_numpy()
    cut = np.flatnonzero(np.abs(np.diff(t)) > 1.0)
    return np.column_stack([np.r_[0, cut + 1], np.r_[cut, len(t) - 1]])


def _iqr(v: pd.Series) -> float:
    return float(v.quantile(0.75) - v.quantile(0.25))


def reference_line(
    ticks: list[pd.DataFrame], bin_m: float = 10.0, min_n: int = 12, max_iqr_m: float = 25.0
) -> dict:
    """Centreline as y(x): median of all moving fixes per x-bin, smoothed, with arc length.

    Valid because the main line is single-valued in x (checked: lateral spread per bin).
    """
    allx = np.concatenate([t.x[(t.speed > REF_MIN_KMH) & (t.speed < 120)] for t in ticks])
    ally = np.concatenate([t.y[(t.speed > REF_MIN_KMH) & (t.speed < 120)] for t in ticks])
    b = np.floor(allx / bin_m).astype(int)
    g = pd.DataFrame({"b": b, "y": ally}).groupby("b").y.agg(["median", "size", _iqr])
    # a bin belongs to the line if it has enough fixes and they agree laterally; depot
    # tracks (several tracks or a north-south heading in one x-bin) fail the second test
    g = g[(g["size"] >= min_n) & (g["_iqr"] < max_iqr_m)]
    # keep the longest run of bins with no hole above 100 m
    idx = g.index.to_numpy()
    breaks = np.flatnonzero(np.diff(idx) > 10)
    starts, ends = np.r_[0, breaks + 1], np.r_[breaks, len(idx) - 1]
    k = int(np.argmax(idx[ends] - idx[starts]))
    g = g.iloc[starts[k] : ends[k] + 1]
    xs = np.arange(g.index[0], g.index[-1] + 1) * bin_m + bin_m / 2
    ys = np.interp(xs, g.index.to_numpy() * bin_m + bin_m / 2, g["median"].to_numpy())
    ys = savgol_filter(ys, 15, 2)  # 150 m window
    s = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    return {"x": xs, "y": ys, "s": s}


def project(tk: pd.DataFrame, ref: dict, max_lateral_m: float = 40.0) -> pd.DataFrame:
    """Abscissa ``s`` (m from the west end) and signed lateral offset ``d`` per tick."""
    x, y = tk.x.to_numpy(), tk.y.to_numpy()
    s = np.interp(x, ref["x"], ref["s"])
    yref = np.interp(x, ref["x"], ref["y"])
    slope = np.interp(x, ref["x"], np.gradient(ref["y"], ref["x"]))
    d = (y - yref) / np.sqrt(1 + slope**2)
    ok = (
        (x >= ref["x"][0])
        & (x <= ref["x"][-1])
        & (np.abs(d) <= max_lateral_m)
        & (tk.speed.to_numpy() < 120)
        & np.isfinite(x)
    )
    out = tk.copy()
    out["s"] = np.where(ok, s, np.nan)
    out["d"] = np.where(ok, d, np.nan)
    return out


def zigzag_passes(t: np.ndarray, s: np.ndarray, reversal_m: float = 300.0) -> list[dict]:
    """Split a position series into passes: a new pass starts once the train has come back
    ``reversal_m`` from its running extreme. Returns start/end time, direction, extent."""
    passes: list[dict] = []
    if len(s) == 0:
        return passes
    start, ext, direction = 0, 0, 0
    for i in range(1, len(s)):
        if direction == 0:
            if abs(s[i] - s[start]) >= reversal_m:
                direction = 1 if s[i] > s[start] else -1
                ext = i
            continue
        if (s[i] - s[ext]) * direction > 0:
            ext = i
        elif (s[ext] - s[i]) * direction >= reversal_m:
            passes.append({"i0": start, "i1": ext, "dir": direction})
            start, ext, direction = ext, i, -direction
    if direction:
        passes.append({"i0": start, "i1": ext, "dir": direction})
    return [
        {
            "t0": float(t[p["i0"]]),
            "t1": float(t[p["i1"]]),
            "dir": int(p["dir"]),
            "s0": float(s[p["i0"]]),
            "s1": float(s[p["i1"]]),
        }
        for p in passes
    ]


def highpass(acc: np.ndarray, row_segments: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Zero-phase 4th-order Butterworth high-pass per recording segment; NaN where too short."""
    sos = butter(4, cutoff_hz, btype="highpass", fs=FS_ACC, output="sos")
    hp = np.full(acc.shape, np.nan)
    for a, b in row_segments:
        if b - a + 1 > 200:
            hp[a : b + 1] = sosfiltfilt(sos, acc[a : b + 1], axis=0)
    return hp


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(pred)
    if m.sum() < 10:
        return float("nan")
    return float(1 - np.sum((y[m] - pred[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))


def lopo_baselines(v: np.ndarray, speed: np.ndarray) -> dict:
    """Leave-one-pass-out R² on log Vrms for three reference predictors.

    ``v`` and ``speed`` are (pass, segment) matrices. speed: mean of the other passes per
    5 km/h bin; place: mean of the other passes on that segment; both: speed curve plus the
    segment's mean residual. No model is fitted; these are the numbers a model has to beat.
    """
    lv = np.log(v)
    n_pass = v.shape[0]
    sbin = np.clip((speed // 5).astype("float"), 0, 30)
    pred = {k: np.full(v.shape, np.nan) for k in ("speed", "place", "both")}
    for p in range(n_pass):
        tr = np.arange(n_pass) != p
        curve = np.full(31, np.nan)
        for b in range(31):
            vals = lv[tr][(sbin[tr] == b) & np.isfinite(lv[tr])]
            if len(vals) >= 5:
                curve[b] = vals.mean()
        ok = np.isfinite(sbin)
        f_tr = np.full(v.shape, np.nan)
        f_tr[ok] = curve[sbin[ok].astype(int)]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            place = np.nanmean(lv[tr], axis=0)
            resid = np.nanmean((lv - f_tr)[tr], axis=0)
        pred["speed"][p] = f_tr[p]
        pred["place"][p] = place
        pred["both"][p] = f_tr[p] + resid
    return {f"r2_lopo_{k}": round(r2(lv.ravel(), q.ravel()), 3) for k, q in pred.items()}


def analyse(paths: list[str], cutoff_hz: float = 1.0) -> tuple[dict, dict]:
    """Returns (payload for the overview page, flat metrics for the run log)."""
    files = []
    for p in sorted(paths):
        df = read_logger(p)
        files.append({"src": parse_name(p), "df": df, "tk": tick_table(df)})

    ref = reference_line([f["tk"] for f in files])
    length = float(ref["s"][-1])
    n_seg = int(np.ceil(length / SEG_M))
    for f in files:
        f["tk"] = project(f["tk"], ref)

    # --- passes: common to all sensors (same car), from the pooled 1 s position series
    pooled = pd.concat([f["tk"][["time", "s"]] for f in files]).dropna()
    pooled = pooled.groupby(np.floor(pooled.time)).s.median()
    t0 = float(min(f["tk"].time.min() for f in files))
    passes = [
        p
        for p in zigzag_passes(pooled.index.to_numpy(), pooled.to_numpy())
        if abs(p["s1"] - p["s0"]) >= 1000
    ]
    n_pass = len(passes)

    metrics: dict = {"line_length_m": round(length, 1), "n_segments": n_seg, "n_passes": n_pass}
    sensors = []
    mats = {}
    for f in files:
        src, df, tk = f["src"], f["df"], f["tk"]
        key = src.position
        segs = tick_segments(tk)
        row_segs = np.column_stack(
            [segs[:, 0] * ROWS_PER_TICK, (segs[:, 1] + 1) * ROWS_PER_TICK - 1]
        )
        acc = df[ACC].to_numpy(dtype=float)
        hp = highpass(acc, row_segs, cutoff_hz)
        e2 = (hp**2).sum(axis=1)

        # smooth the abscissa inside each recording segment, then bring it to row rate
        s_tick = tk.s.to_numpy().copy()
        for a, b in segs:
            part = s_tick[a : b + 1]
            good = np.isfinite(part)
            if good.sum() > 25 and good.all():
                s_tick[a : b + 1] = savgol_filter(part, 11, 2)
        rows = np.arange(len(df))
        s_row = np.interp(rows, np.arange(len(tk)) * ROWS_PER_TICK, s_tick)
        s_row[np.repeat(~np.isfinite(s_tick), ROWS_PER_TICK)] = np.nan
        v_row = np.repeat(tk.speed.to_numpy(), ROWS_PER_TICK)
        t_row = np.repeat(tk.time.to_numpy(), ROWS_PER_TICK)

        pass_row = np.full(len(df), -1)
        for i, p in enumerate(passes):
            pass_row[(t_row >= p["t0"]) & (t_row <= p["t1"])] = i
        seg_row = np.floor(s_row / SEG_M)
        use = ((pass_row >= 0) & np.isfinite(seg_row) & np.isfinite(e2) & (v_row > MOVING_KMH)) & (
            v_row < 120
        )
        g = pd.DataFrame(
            {
                "p": pass_row[use],
                "k": seg_row[use].astype(int),
                "e2": e2[use],
                "x2": hp[use, 0] ** 2,
                "y2": hp[use, 1] ** 2,
                "z2": hp[use, 2] ** 2,
                "v": v_row[use],
            }
        ).groupby(["p", "k"])
        agg = g.agg(
            n=("e2", "size"),
            ms=("e2", "mean"),
            pk=("e2", "max"),
            x2=("x2", "mean"),
            y2=("y2", "mean"),
            z2=("z2", "mean"),
            v=("v", "mean"),
        ).reset_index()
        agg = agg[(agg.n >= 60) & (agg.k < n_seg)]  # at least 0.3 s of signal in the segment
        vr = np.full((n_pass, n_seg), np.nan)
        ap = np.full((n_pass, n_seg), np.nan)
        sp = np.full((n_pass, n_seg), np.nan)
        vr[agg.p, agg.k] = np.sqrt(agg.ms)
        ap[agg.p, agg.k] = np.sqrt(agg.pk)
        sp[agg.p, agg.k] = agg.v
        mats[key] = {"vrms": vr, "apeak": ap, "speed": sp}

        # --- spectra: 2.56 s Hann windows of the high-passed signal, tagged by speed
        win = np.hanning(NFFT)
        scale = 1.0 / (FS_ACC * (win**2).sum())
        psd_sum = np.zeros((3, NFFT // 2 + 1))
        n_win = 0
        sv_sum = np.zeros((24, NFFT // 2 + 1))  # speed bins of 5 km/h, Y axis
        sv_n = np.zeros(24)
        for a, b in row_segs:
            for w0 in range(a, b + 1 - NFFT, NFFT):
                chunk = hp[w0 : w0 + NFFT]
                vm = v_row[w0 : w0 + NFFT].mean()
                if not np.isfinite(chunk).all() or vm >= 120:
                    continue
                pw_ = np.abs(np.fft.rfft(chunk * win[:, None], axis=0)) ** 2 * scale * 2
                if vm > MOVING_KMH:
                    psd_sum += pw_.T
                    n_win += 1
                vb = int(vm // 5)
                if vb < 24:
                    sv_sum[vb] += pw_[:, 1]
                    sv_n[vb] += 1
        psd = psd_sum / max(n_win, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sv = sv_sum / sv_n[:, None]
        sv4 = sv[:, 1:].reshape(24, -1, 4).mean(axis=2)  # 1.56 Hz bands
        sv4[sv_n < 8] = np.nan

        # --- regimes (rule-based, exploratory thresholds) on ticks
        v_ms = tk.speed.to_numpy() / 3.6
        a_long = np.zeros(len(tk))
        for a, b in segs:
            if b - a > 30:
                sm = savgol_filter(np.clip(v_ms[a : b + 1], 0, 40), 21, 2)
                a_long[a : b + 1] = np.gradient(sm, 0.1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            e2_tick = np.nanmean(e2.reshape(-1, ROWS_PER_TICK), axis=1)
        valid = (tk.speed.to_numpy() < 120) & np.isfinite(e2_tick)
        reg = np.select(
            [tk.speed.to_numpy() < 0.5, a_long > 0.15, a_long < -0.15],
            ["arret", "traction", "freinage"],
            "croisiere",
        )
        regimes = {}
        for name in ("arret", "traction", "croisiere", "freinage"):
            m = valid & (reg == name)
            regimes[name] = {
                "share": round(float(m.sum() / valid.sum()), 4),
                "vrms": round(float(np.sqrt(e2_tick[m].mean())), 4) if m.sum() > 50 else None,
            }

        # --- 10 s timeline
        tb = np.floor((tk.time.to_numpy() - t0) / 10).astype(int)
        tl = (
            pd.DataFrame(
                {
                    "b": tb,
                    "v": np.where(tk.speed < 120, tk.speed, np.nan),
                    "s": tk.s,
                    "e2": e2_tick,
                    "temp": tk.temperature,
                }
            )
            .groupby("b")
            .agg(v=("v", "mean"), s=("s", "median"), e2=("e2", "mean"), temp=("temp", "mean"))
        )

        still = tk.speed.to_numpy() < 0.5
        moving = (tk.speed.to_numpy() > MOVING_KMH) & (tk.speed.to_numpy() < 120)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hp_tick_ax = np.nanmean((hp**2).reshape(-1, ROWS_PER_TICK, 3), axis=1)
        speed_hist = np.histogram(
            tk.speed.to_numpy()[tk.speed.to_numpy() < 120], bins=np.arange(0, 100, 5)
        )[0]
        info = {
            "key": key,
            "file_date": src.file_date,
            "rows": len(df),
            "recorded_min": round(len(df) / FS_ACC / 60, 1),
            "t_start_s": round(float(tk.time.min() - t0), 1),
            "t_end_s": round(float(tk.time.max() - t0), 1),
            "n_rec_segments": len(segs),
            "rec_segments_s": [
                [round(float(tk.time[a] - t0), 1), round(float(tk.time[b] - t0), 1)]
                for a, b in segs
            ],
            "gps_lateral_median_m": round(float(np.nanmedian(tk.d[moving])), 2),
            "gps_lateral_iqr_m": round(
                float(np.nanpercentile(tk.d[moving], 75) - np.nanpercentile(tk.d[moving], 25)), 2
            ),
            "altitude_median_m": round(float(tk.altitude.median()), 1),
            "altitude_p05_p95_m": [
                round(float(tk.altitude.quantile(0.05)), 1),
                round(float(tk.altitude.quantile(0.95)), 1),
            ],
            "offline_tick_share": round(float(tk.s.isna().mean()), 4),
            "temp_min_max_c": [float(tk.temperature.min()), float(tk.temperature.max())],
            "rms_axes_moving_g": [
                round(float(np.sqrt(np.nanmean(hp_tick_ax[moving, i]))), 4) for i in range(3)
            ],
            "gravity_mean_g": [
                round(float(df[c].to_numpy()[np.repeat(still, ROWS_PER_TICK)].mean()), 3)
                if still.sum() > 600
                else round(float(df[c].mean()), 3)
                for c in ACC
            ],
            "gravity_from": "arret" if still.sum() > 600 else "tout le fichier",
            "regimes": regimes,
            "speed_hist_5kmh": [int(c) for c in speed_hist],
            "timeline_10s": {
                "b": [int(i) for i in tl.index],
                "v": [None if not np.isfinite(q) else round(float(q), 1) for q in tl.v],
                "s": [None if not np.isfinite(q) else round(float(q)) for q in tl.s],
                "rms": [None if not np.isfinite(q) else round(float(np.sqrt(q)), 4) for q in tl.e2],
                "temp": [round(float(q), 1) for q in tl.temp],
            },
            "psd_freq_hz": [round(float(q), 2) for q in np.fft.rfftfreq(NFFT, 1 / FS_ACC)],
            "psd_axes_g2hz": [[float(f"{q:.3g}") for q in row] for row in psd],
            "psd_windows": n_win,
            "speed_freq_y_g2hz": [
                [None if not np.isfinite(q) else float(f"{q:.3g}") for q in row] for row in sv4
            ],
        }
        sensors.append(info)

        both = np.isfinite(vr) & (sp > MOVING_KMH)
        slope, icpt = np.polyfit(np.log(sp[both]), np.log(vr[both]), 1)
        info["speed_exponent"] = round(float(slope), 2)
        info["speed_fit_intercept"] = round(float(icpt), 3)
        info |= lopo_baselines(vr, sp)
        info["n_cells"] = int(both.sum())
        info["vrms_median_g"] = round(float(np.nanmedian(vr)), 4)
        info["apeak_max_g"] = round(float(np.nanmax(ap)), 3)
        for k in (
            "recorded_min",
            "gps_lateral_median_m",
            "altitude_median_m",
            "speed_exponent",
            "r2_lopo_speed",
            "r2_lopo_place",
            "r2_lopo_both",
            "n_cells",
            "vrms_median_g",
            "apeak_max_g",
        ):
            metrics[f"{key}.{k}"] = info[k]
        f["hp_e2_tick"], f["reg"] = e2_tick, reg

    # --- one continuous pass seen in detail (0.2 s aggregates), from the continuous logger
    cont = max(files, key=lambda f: len(f["df"]))
    tkc = cont["tk"]
    full = [p for p in passes if abs(p["s1"] - p["s0"]) > 0.7 * length]
    detail = None
    if full:
        p = full[len(full) // 2]
        m = ((tkc.time >= p["t0"] - 20) & (tkc.time <= p["t1"] + 20)).to_numpy()
        e2t = cont["hp_e2_tick"][m]
        hp_c = None  # peak per tick needs the row-level signal again
        idx = np.flatnonzero(m)
        n2 = len(idx) // 2 * 2
        detail = {
            "sensor": cont["src"].position,
            "pass": passes.index(p),
            "dt_s": 0.2,
            "t": [round(float(q), 1) for q in (tkc.time.to_numpy()[idx[:n2:2]] - p["t0"])],
            "v": [
                round(float(q), 1) for q in tkc.speed.to_numpy()[idx[:n2]].reshape(-1, 2).mean(1)
            ],
            "s": [
                None if not np.isfinite(q) else round(float(q))
                for q in tkc.s.to_numpy()[idx[:n2:2]]
            ],
            "rms": [
                None if not np.isfinite(q) else round(float(np.sqrt(q)), 4)
                for q in e2t[:n2].reshape(-1, 2).mean(1)
            ],
        }
        del hp_c

    # --- per segment summary across sensors and passes
    keys = [f["src"].position for f in files]
    vr_all = np.stack([mats[k]["vrms"] for k in keys])
    ap_all = np.stack([mats[k]["apeak"] for k in keys])
    sp_all = np.stack([mats[k]["speed"] for k in keys])
    resid_all = np.full(vr_all.shape, np.nan)
    for i, info in enumerate(sensors):
        with np.errstate(invalid="ignore", divide="ignore"):
            resid_all[i] = np.log(vr_all[i]) - (
                info["speed_fit_intercept"] + info["speed_exponent"] * np.log(sp_all[i])
            )
    xs = np.interp((np.arange(n_seg) + 0.5) * SEG_M, ref["s"], ref["x"])
    ys = np.interp((np.arange(n_seg) + 0.5) * SEG_M, ref["s"], ref["y"])
    heading = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs)))
    curv = np.gradient(savgol_filter(heading, 7, 2), SEG_M)  # rad/m

    def nanmed(a, axis):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(a, axis=axis)

    def nanmax(a, axis):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmax(a, axis=axis)

    def lst(a, nd=4):
        return [None if not np.isfinite(q) else round(float(q), nd) for q in a]

    seg = {
        "x": lst(xs - xs[0], 1),
        "y": lst(ys - ys[0], 1),
        "curv_per_km": lst(curv * 1000, 3),
        "vrms_med": lst(nanmed(vr_all, (0, 1))),
        "apeak_max": lst(nanmax(ap_all, (0, 1)), 3),
        "apeak_med": lst(nanmed(ap_all, (0, 1)), 3),
        "speed_med": lst(nanmed(sp_all, (0, 1)), 1),
        "resid_med": lst(nanmed(resid_all, (0, 1)), 3),
        "n_obs": [int(q) for q in np.isfinite(vr_all).sum(axis=(0, 1))],
        "n_pass": [int(q) for q in np.isfinite(vr_all).any(axis=0).sum(axis=0)],
    }

    # stops: where the continuous logger stands still on the line
    st = tkc[(tkc.speed < 0.5) & tkc.s.notna()]
    stops = []
    if len(st):
        sb = (st.s // 100).astype(int)
        for _b, grp in st.groupby(sb):
            if len(grp) >= 50:  # at least 5 s in total
                stops.append({"s": round(float(grp.s.median())), "dwell_s": round(len(grp) / 10)})

    # cross-sensor agreement on the same (pass, segment) cells
    pairs = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = np.log(vr_all[i]).ravel(), np.log(vr_all[j]).ravel()
            m = np.isfinite(a) & np.isfinite(b)
            pairs[f"{keys[i]}|{keys[j]}"] = {
                "n": int(m.sum()),
                "r_log": round(float(np.corrcoef(a[m], b[m])[0, 1]), 3),
                "ratio_median": round(float(np.exp(np.median(a[m] - b[m]))), 3),
            }
            metrics[f"pair.{keys[i]}|{keys[j]}.r_log"] = pairs[f"{keys[i]}|{keys[j]}"]["r_log"]

    def mat(a, scale, nd=0):
        return [
            [
                None
                if not np.isfinite(q)
                else (int(round(q * scale)) if nd == 0 else round(q * scale, nd))
                for q in row
            ]
            for row in a
        ]

    payload = {
        "seg_m": SEG_M,
        "cutoff_hz": cutoff_hz,
        "moving_kmh": MOVING_KMH,
        "line_length_m": round(length, 1),
        "n_segments": n_seg,
        "passes": [
            {
                "t0_s": round(p["t0"] - t0, 1),
                "t1_s": round(p["t1"] - t0, 1),
                "dir": p["dir"],
                "s0": round(p["s0"]),
                "s1": round(p["s1"]),
            }
            for p in passes
        ],
        "night_start_paris": pd.Timestamp(t0, unit="s", tz="UTC")
        .tz_convert("Europe/Paris")
        .isoformat(timespec="seconds"),
        "sensors": sensors,
        "segments": seg,
        "stops": stops,
        "pairs": pairs,
        "detail_pass": detail,
        "matrices_mg_kmh": {
            k: {
                "vrms_mg": mat(mats[k]["vrms"], 1000),
                "apeak_mg": mat(mats[k]["apeak"], 1000),
                "speed_kmh": mat(mats[k]["speed"], 1),
            }
            for k in keys
        },
    }
    metrics["stops"] = len(stops)
    metrics["vrms_seg_median_g"] = round(float(np.nanmedian(nanmed(vr_all, (0, 1)))), 4)
    metrics["vrms_seg_p95_g"] = round(float(np.nanpercentile(nanmed(vr_all, (0, 1)), 95)), 4)
    return payload, metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pw.alstom_overview")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--cutoff-hz", type=float, default=1.0)
    args = ap.parse_args(argv)
    from pw.tracking import run

    with run(
        "alstom-overview",
        hypothesis="Description, not a model: part 1 can be reduced to passes over 20 m "
        "segments of one reference line, and speed alone explains a large share of Vrms.",
        config={
            "cutoff_hz": args.cutoff_hz,
            "highpass": "butter4 sosfiltfilt per recording segment",
            "segment_m": SEG_M,
            "moving_kmh": MOVING_KMH,
            "min_samples_per_cell": 60,
            "reference_line": "median y per 10 m x-bin of fixes > 8 km/h, "
            "bins with IQR < 25 m, savgol 150 m",
            "passes": "zigzag on pooled 1 s abscissa, reversal 300 m, extent >= 1 km",
            "files": [Path(p).name for p in sorted(args.paths)],
        },
        data_paths=sorted(args.paths),
    ) as r:
        with r.phase("analyse"):
            payload, metrics = analyse(args.paths, args.cutoff_hz)
        payload["run_id"] = r.id
        out = r.artifacts / "overview.json"
        out.write_text(json.dumps(payload, separators=(",", ":")))
        r.log_metrics(metrics)
        print(json.dumps(metrics, indent=1))
        print("payload:", out, f"{out.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
