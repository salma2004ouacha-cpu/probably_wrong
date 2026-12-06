"""Method A, the statistical study: which 20 m segments stress the traction motor most, how sure
we are, and why.

    uv run python -m pw.alstom_stats data/processed/cells.csv

Input is the table of cells written by ``pw.alstom_prep`` (one row per dataset x sensor x pass x
segment). Nothing here reads a raw CSV.

Idea. Raw ``Vrms`` mostly ranks the fast segments, so the study ranks the **deviation from what
is expected at that speed**:

1. a *unit* is one physical motor, (dataset, sensor); levels are never mixed between units;
2. per unit, the expected level is a function of speed alone, fitted **without the 1 km block**
   of the cell it judges (``expected_log``). Two models: the power law ``alpha * v^beta`` and a
   speed curve (median per equal-count speed bin), which can follow a resonance;
3. cell deviation ``r = ln(vrms) - ln(expected)``; a segment's ``r_med`` is the median over its
   cells, its ``z`` a robust score against the main line, with a pass bootstrap for the interval;
4. a segment is flagged when ``z > z*``, enough observations, enough units agree and the lower
   bound of the interval is above ``z*``.

Every threshold lives in ``Config`` and is varied in ``threshold_sensitivity``.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from pw.alstom_prep import load_cells

MAD_TO_SIGMA = 1.4826
MAIN_LINE = "L1"
REGIMES = ["traction", "cruise", "braking"]
TYPES = ["recurrent_shock", "sustained_vibration", "isolated_shock", "normal"]
NOT_RANKED = "not_ranked"  # fewer than n_min observations: no type, no rank


@dataclass(frozen=True)
class Config:
    """Every choice of the study. Defaults are the defended values (see the research note)."""

    expected: str = "curve"  # "curve" (median per speed bin) or "power" (alpha * v^beta)
    target: str = "vrms_g"  # 1 Hz high-pass; vrms_g_hp05 / vrms_g_hp2 for the robustness check
    cells_per_bin: int = 150  # speed curve: cells per equal-count bin ...
    min_bins: int = 6  # ... between these two numbers of bins
    max_bins: int = 40
    min_edge_s: float = 2.0  # drop cells closer than this to a recording edge (filter transient)
    z_star: float = 3.0
    # the deviation spreads about three times more below 40 km/h than in cruise, so a segment is
    # also scored against the segments of its own speed class (bounds in km/h)
    speed_classes: tuple[float, ...] = (40.0, 55.0, 70.0)
    n_min: int = 12
    tau: float = math.log(2.0)  # a unit agrees when its median r exceeds tau
    lam: float = 2.0  # a cell is "in excess" when E = exp(r) > lam
    m_star: int = 2  # units that must agree
    min_unit_obs: int = 3  # a unit counts at a segment from this many cells
    crest_q: float = 0.99  # shock: crest factor above this quantile of the unit, out of block
    crest_q_extreme: float = 0.999  # isolated shock: one cell above this quantile
    shock_recurrent: float = 0.25  # recurrent shock: share of passes with a shock
    r_sustained: float = 0.5  # sustained vibration: share of cells in excess
    accel_thr: float = 0.15  # m/s2, traction / braking rule
    n_boot: int = 2000
    seed: int = 20261205
    gmm_k: int = 4
    top_k: int = 10


# ----------------------------------------------------------------- cells


def select_cells(cells: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Valid cells away from recording edges, with ``unit`` (one physical motor) and
    ``pass_key`` (one traversal of the line by one train)."""
    c = cells[cells["valid"] & (cells["edge_s"] >= cfg.min_edge_s)].copy()
    c["unit"] = "D" + c["dataset"].astype(str) + "-" + c["sensor"].astype(str)
    c["pass_key"] = c["dataset"].astype(int) * 1000 + c["pass_id"].astype(int)
    return c.reset_index(drop=True)


def cross_fit(c: pd.DataFrame, fit: Callable, predict: Callable) -> np.ndarray:
    """Out-of-block values: for every unit and every 1 km block, ``fit`` sees the unit's
    main-line cells **outside** the block and ``predict`` is applied to the cells inside it.
    This is the only place where a parameter is learned, so nothing learned at a place is ever
    used to judge that place."""
    unit = c["unit"].to_numpy()
    block = c["block_id"].to_numpy()
    main = (c["line_id"] == MAIN_LINE).to_numpy()
    out = np.full(len(c), np.nan)
    for u in pd.unique(unit):
        iu = np.flatnonzero(unit == u)
        train_all = iu[main[iu]]
        for b in np.unique(block[iu]):
            train = train_all[block[train_all] != b]
            if len(train) == 0:
                continue
            test = iu[block[iu] == b]
            out[test] = predict(fit(train), test)
    return out


def fit_speed_law(lx: np.ndarray, ly: np.ndarray, model: str, cfg: Config) -> dict:
    """Expected ln(Vrms) from ln(speed). ``power``: least squares on the logs. ``curve``:
    median of both logs in equal-count speed bins, joined by straight lines."""
    if model == "power":
        if len(lx) < 2 or np.ptp(lx) == 0:
            return {"model": "power", "ln_alpha": float(np.mean(ly)), "beta": 0.0}
        beta, ln_alpha = np.polyfit(lx, ly, 1)
        return {"model": "power", "ln_alpha": float(ln_alpha), "beta": float(beta)}
    if model != "curve":
        raise ValueError(f"unknown expected model {model!r}")
    k = int(np.clip(len(lx) // cfg.cells_per_bin, cfg.min_bins, cfg.max_bins))
    k = max(1, min(k, len(lx) // 5))
    parts = np.array_split(np.argsort(lx, kind="stable"), k)
    x = np.array([np.median(lx[p]) for p in parts])
    y = np.array([np.median(ly[p]) for p in parts])
    x, first = np.unique(x, return_index=True)
    return {"model": "curve", "x": x.tolist(), "y": y[first].tolist()}


def predict_speed_law(fit: dict, lx: np.ndarray) -> np.ndarray:
    if fit["model"] == "power":
        return fit["ln_alpha"] + fit["beta"] * lx
    return np.interp(lx, fit["x"], fit["y"])  # flat outside the fitted speeds


def expected_log(c: pd.DataFrame, cfg: Config, target: str | None = None, model: str | None = None):
    """Out-of-block expected ln(Vrms) per cell."""
    model = model or cfg.expected
    lx = np.log(c["speed_kmh"].to_numpy())
    ly = np.log(c[target or cfg.target].to_numpy())
    return cross_fit(
        c,
        lambda tr: fit_speed_law(lx[tr], ly[tr], model, cfg),
        lambda f, te: predict_speed_law(f, lx[te]),
    )


def unit_fits(c: pd.DataFrame, cfg: Config, model: str, target: str | None = None) -> dict:
    """The speed law of each unit on all its main-line cells: for reporting and figures only,
    never used to compute a deviation."""
    main = c[c["line_id"] == MAIN_LINE]
    out = {}
    for u, q in main.groupby("unit", sort=True):
        lx, ly = np.log(q["speed_kmh"].to_numpy()), np.log(q[target or cfg.target].to_numpy())
        out[u] = fit_speed_law(lx, ly, model, cfg)
    return out


def cell_quantities(
    cells: pd.DataFrame, cfg: Config, target: str | None = None, model: str | None = None
) -> pd.DataFrame:
    """Selected cells plus every per-cell quantity; all references are out of block."""
    c = select_cells(cells, cfg)
    target = target or cfg.target
    y = c[target].to_numpy()
    ly = np.log(y)
    ly_hat = expected_log(c, cfg, target, model)
    c["y_hat_g"] = np.exp(ly_hat)
    c["r"] = ly - ly_hat
    c["excess"] = np.exp(c["r"])

    def constant(values: np.ndarray, stat: Callable) -> np.ndarray:
        return cross_fit(c, lambda tr: stat(values[tr]), lambda v, te: np.full(len(te), v))

    # raw level relative to the unit's own median: comparable between motors, not speed-corrected
    c["level"] = ly - constant(ly, np.median)
    c["dose_g2s"] = y**2 * c["dt_s"].to_numpy()
    plus = np.clip(y**2 - c["y_hat_g"].to_numpy() ** 2, 0.0, None) * c["dt_s"].to_numpy()
    c["dose_plus_g2s"] = plus
    ref_dose = constant(c["dose_g2s"].to_numpy(), np.median)
    c["dose_idx"] = c["dose_g2s"] / ref_dose
    c["dose_plus_idx"] = plus / ref_dose
    # the largest of n Gaussian samples grows like sqrt(2 ln n): remove that from the crest factor
    crest = c["crest_factor"].to_numpy() / np.sqrt(2.0 * np.log(c["n_points"].to_numpy()))
    c["crest_adj"] = crest
    c["shock"] = crest > constant(crest, lambda v: np.quantile(v, cfg.crest_q))
    c["shock_extreme"] = crest > constant(crest, lambda v: np.quantile(v, cfg.crest_q_extreme))
    a = c["accel_train_ms2"].to_numpy()
    c["regime"] = np.select(
        [a > cfg.accel_thr, a < -cfg.accel_thr], ["traction", "braking"], "cruise"
    )
    return c[np.isfinite(c["r"])].reset_index(drop=True)


# -------------------------------------------------------------- segments


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def robust_z(values: pd.Series, ref: pd.Series) -> pd.Series:
    """(value - median of the reference) / (1.4826 * MAD of the reference)."""
    v = values[ref].to_numpy()
    scale = MAD_TO_SIGMA * _mad(v) if len(v) else np.nan
    return (values - np.median(v)) / scale if scale and scale > 0 else values * np.nan


def reference_mask(s: pd.DataFrame, cfg: Config) -> pd.Series:
    """Segments that are ranked: main line, at least ``n_min`` observations."""
    return (s["line_id"] == MAIN_LINE) & (s["n_obs"] >= cfg.n_min)


def segment_stats(c: pd.DataFrame, cfg: Config, by: tuple[str, ...] = ("segment_id",)):
    """One row per segment (or per ``by`` group): level, deviation, agreement, repeatability,
    dose, type inputs, robust scores and ranks."""
    by = list(by)
    g = c.groupby(by, sort=True)
    s = g.agg(
        line_id=("line_id", "first"),
        pk_m=("pk_m", "first"),
        block_id=("block_id", "first"),
        n_obs=("r", "size"),
        n_passes=("pass_key", "nunique"),
        r_med=("r", "median"),
        mad=("r", _mad),
        level_med=("level", "median"),
        vrms_med_g=(cfg.target, "median"),
        y_hat_med_g=("y_hat_g", "median"),
        speed_med_kmh=("speed_kmh", "median"),
        apeak_med_g=("apeak_g", "median"),
        apeak_max_g=("apeak_g", "max"),
        crest_med=("crest_factor", "median"),
        crest_max=("crest_factor", "max"),
        kurtosis_med=("kurtosis", "median"),
        dose_g2s=("dose_g2s", "mean"),
        dose_plus_g2s=("dose_plus_g2s", "mean"),
        dose_idx=("dose_idx", "mean"),
        dose_plus_idx=("dose_plus_idx", "mean"),
        shock_rate=("shock", "mean"),
        n_shock=("shock", "sum"),
        n_shock_extreme=("shock_extreme", "sum"),
        dist_to_stop_m=("dist_to_stop_m", "median"),
        curvature_abs_per_km=("curvature_per_km", lambda x: float(np.median(np.abs(x)))),
    )
    s["excess_med"] = np.exp(s["r_med"])
    s["R"] = (c["excess"] > cfg.lam).groupby([c[k] for k in by]).mean()
    per_pass = c.groupby([*by, "pass_key"])["shock"].any()
    s["R_shock"] = per_pass.groupby(level=by).mean()
    per_unit = c.groupby([*by, "unit"])["r"].agg(["median", "size"])
    seen = per_unit["size"] >= cfg.min_unit_obs
    s["n_units"] = seen.groupby(level=by).sum()
    s["A"] = ((per_unit["median"] > cfg.tau) & seen).groupby(level=by).sum()
    s["A_neg"] = ((per_unit["median"] < -cfg.tau) & seen).groupby(level=by).sum()
    for name in ("dose_g2s", "dose_plus_g2s", "dose_idx", "dose_plus_idx"):
        out = {"dose_g2s": "drel_g2s", "dose_plus_g2s": "dplus_g2s"}.get(name)
        out = out or {"dose_idx": "drel_idx", "dose_plus_idx": "dplus_idx"}[name]
        s[out] = s["R"] * s[name]
    share = pd.crosstab([c[k] for k in by], c["regime"], normalize="index")
    share = share.reindex(columns=REGIMES, fill_value=0.0)
    for name in REGIMES:
        s[f"share_{name}"] = share[name]
    s["regime_main"] = share.idxmax(axis=1)
    return add_scores(s, cfg)


def add_scores(s: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Robust scores against the main line and ranks (1 = most critical), corrected and raw."""
    ref = reference_mask(s, cfg)
    for col, z, rank in (("r_med", "z", "rank"), ("level_med", "z_raw", "rank_raw")):
        s[z] = robust_z(s[col], ref)
        s[rank] = s.loc[ref, z].rank(ascending=False, method="min")
    s["speed_class"] = np.digitize(s["speed_med_kmh"], cfg.speed_classes)
    s["z_speed"] = np.nan
    for _, idx in s[ref].groupby("speed_class").groups.items():
        inside = pd.Series(s.index.isin(idx), index=s.index)
        s.loc[idx, "z_speed"] = robust_z(s["r_med"], inside)[idx]
    return s


def classify(s: pd.DataFrame, cfg: Config) -> pd.Series:
    """Segment type. Recurrent shock: a shock (crest factor above the unit's out-of-block
    quantile) in at least ``shock_recurrent`` of the passes. Sustained vibration: at least
    ``r_sustained`` of the cells above ``lam`` times the expected level, without that.
    Isolated shock: at least one extreme crest factor that does not repeat."""
    recurrent = s["R_shock"] >= cfg.shock_recurrent
    sustained = s["R"] >= cfg.r_sustained
    isolated = s["n_shock_extreme"] >= 1
    kind = np.select([recurrent, sustained, isolated], TYPES[:3], "normal")
    return pd.Series(kind, index=s.index).where(s["n_obs"] >= cfg.n_min, NOT_RANKED)


def flag(
    s: pd.DataFrame, cfg: Config, *, mirror: bool = False, speed_check: bool = True
) -> pd.Series:
    """Flagged: z above z*, enough observations, enough units agree, the lower bound of the
    bootstrap interval above z*, and z above z* inside the segment's own speed class. Main line
    only. ``mirror`` applies the same rule to the negative side (a defect cannot make a segment
    quieter than expected, so that count estimates the false alarms of the whole rule)."""
    sign = -1.0 if mirror else 1.0
    out = (
        reference_mask(s, cfg)
        & (sign * s["z"] > cfg.z_star)
        & (s["A_neg" if mirror else "A"] >= cfg.m_star)
        & (sign * s["z_hi" if mirror else "z_lo"] > cfg.z_star)
    )
    return out & (sign * s["z_speed"] > cfg.z_star) if speed_check else out


def flag_funnel(s: pd.DataFrame, cfg: Config) -> list[dict]:
    """How many ranked segments are left after each condition of the flag rule, in order."""
    keep = reference_mask(s, cfg)
    steps = [("ranked", keep)]
    for name, cond in (
        ("z", s["z"] > cfg.z_star),
        ("agree", s["A"] >= cfg.m_star),
        ("z_lo", s["z_lo"] > cfg.z_star),
        ("z_speed", s["z_speed"] > cfg.z_star),
    ):
        keep = keep & cond
        steps.append((name, keep))
    return [{"step": name, "n": int(k.sum())} for name, k in steps]


def zones(s: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Runs of adjacent ranked segments with z above z*: one defect often straddles two or three
    segments (20 m cells, GPS offset of up to 12 m between loggers). One row per zone."""
    ranked = s[reference_mask(s, cfg) & (s["z"] > cfg.z_star)]
    ids = ranked.index.to_numpy()
    if len(ids) == 0:
        return pd.DataFrame(columns=["pk_from_m", "pk_to_m", "n_segments", "z_max", "n_flagged"])
    zone = np.cumsum(np.r_[1, np.diff(ids) > 1])
    g = ranked.groupby(zone)
    out = g.agg(
        pk_from_m=("pk_m", "min"),
        pk_to_m=("pk_m", lambda x: x.max() + 20),
        n_segments=("z", "size"),
        z_max=("z", "max"),
        excess_max=("excess_med", "max"),
        n_flagged=("flagged", "sum"),
        speed_med_kmh=("speed_med_kmh", "median"),
        dist_to_stop_m=("dist_to_stop_m", "min"),
    )
    out["peak_segment_id"] = g["z"].idxmax()
    out["type"] = [s.loc[i, "type"] for i in out["peak_segment_id"]]
    out.index.name = "zone_id"
    return out.sort_values("z_max", ascending=False)


# ------------------------------------------------------------- bootstrap


def bootstrap(c: pd.DataFrame, s: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Pass bootstrap of ``r_med``, ``z`` and the rank (95 % interval).

    Whole passes are redrawn with replacement inside each dataset, because the motors of one
    car cross a segment together and their cells are not independent. The speed laws are kept
    fixed, and so are the centre and scale of the line. Deterministic for a given ``cfg.seed``.
    """
    seg = pd.Index(s.index)
    pos = seg.get_indexer(c["segment_id"])
    r = c["r"].to_numpy()
    passes, pidx = np.unique(c["pass_key"].to_numpy(), return_inverse=True)
    order = np.lexsort((r, pos))
    counts = np.bincount(pos, minlength=len(seg))
    width = int(counts.max())
    col = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
    vals = np.full((len(seg), width), np.nan)
    pmat = np.full((len(seg), width), len(passes))  # padding points at a weight of zero
    vals[pos[order], col] = r[order]
    pmat[pos[order], col] = pidx[order]
    groups = [np.flatnonzero(passes // 1000 == d) for d in np.unique(passes // 1000)]
    ref = reference_mask(s, cfg).to_numpy()
    rows = np.arange(len(seg))
    rng = np.random.default_rng(cfg.seed)
    med = np.full((cfg.n_boot, len(seg)), np.nan)
    weights = np.zeros(len(passes) + 1)
    for b in range(cfg.n_boot):
        for idx in groups:
            weights[idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)))
        cum = weights[pmat].cumsum(axis=1)
        total = cum[:, -1]
        half = total[:, None] / 2.0
        lo = np.minimum((cum < half - 1e-9).sum(axis=1), width - 1)
        hi = np.minimum((cum <= half + 1e-9).sum(axis=1), width - 1)
        m = 0.5 * (vals[rows, lo] + vals[rows, hi])
        m[total == 0] = np.nan
        med[b] = m
    # the line's centre and scale stay at their point estimates: re-estimating them in each draw
    # adds the resampling noise of every segment to the scale and pulls every z towards zero
    point = s.loc[ref, "r_med"].to_numpy()
    z = (med - np.median(point)) / (MAD_TO_SIGMA * _mad(point)) if len(point) else med * np.nan
    zr = np.where(np.isnan(z[:, ref]), -np.inf, z[:, ref])
    rank = np.full(z.shape, np.nan)
    rank[:, ref] = (-zr).argsort(axis=1).argsort(axis=1) + 1.0
    out = pd.DataFrame(index=s.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # segments no draw has seen stay NaN
        out["r_lo"], out["r_hi"] = np.nanpercentile(med, [2.5, 97.5], axis=0)
        out["z_lo"], out["z_hi"] = np.nanpercentile(z, [2.5, 97.5], axis=0)
        out["rank_lo"], out["rank_hi"] = np.nanpercentile(rank, [2.5, 97.5], axis=0)
        out["p_top"] = np.where(ref, np.nanmean(rank <= cfg.top_k, axis=0), np.nan)
        out["p_above"] = np.nanmean(z > cfg.z_star, axis=0)
    out["excess_lo"], out["excess_hi"] = np.exp(out["r_lo"]), np.exp(out["r_hi"])
    return out


def bootstrap_beta(c: pd.DataFrame, cfg: Config, n_boot: int = 1000) -> dict:
    """Exponent of the power law per unit with a pass-bootstrap 95 % interval."""
    main = c[c["line_id"] == MAIN_LINE]
    rng = np.random.default_rng(cfg.seed + 1)
    out = {}
    for u, q in main.groupby("unit", sort=True):
        lx, ly = np.log(q["speed_kmh"].to_numpy()), np.log(q["vrms_g"].to_numpy())
        _, pidx = np.unique(q["pass_key"].to_numpy(), return_inverse=True)
        n_pass = pidx.max() + 1
        sums = np.stack(
            [
                np.bincount(pidx, weights=w, minlength=n_pass)
                for w in (lx * 0 + 1, lx, ly, lx * lx, lx * ly)
            ]
        )
        w = rng.multinomial(n_pass, np.full(n_pass, 1.0 / n_pass), size=n_boot)
        n, sx, sy, sxx, sxy = (w @ sums.T).T
        beta = (n * sxy - sx * sy) / (n * sxx - sx**2)
        fit = fit_speed_law(lx, ly, "power", cfg)
        resid = ly - predict_speed_law(fit, lx)
        out[u] = {
            "beta": round(fit["beta"], 3),
            "beta_lo": round(float(np.percentile(beta, 2.5)), 3),
            "beta_hi": round(float(np.percentile(beta, 97.5)), 3),
            "alpha_g": float(f"{math.exp(fit['ln_alpha']):.4g}"),
            "r2_in_sample": round(1 - float(np.sum(resid**2) / np.sum((ly - ly.mean()) ** 2)), 3),
            "n_cells": int(len(q)),
        }
    return out


def zone_heat(c: pd.DataFrame, zone_table: pd.DataFrame, margin: int = 4) -> list[dict]:
    """Pass by pass view of each flagged zone (figure data): median excess over the motors for
    every pass and every segment within ``margin`` segments of the zone's peak."""
    out = []
    for zid, z in zone_table[zone_table["n_flagged"] > 0].iterrows():
        peak = int(z["peak_segment_id"])
        q = c[c["segment_id"].between(peak - margin, peak + margin)]
        m = q.groupby(["pass_key", "segment_id"])["excess"].median().unstack()
        direction = q.groupby("pass_key")["direction"].first()
        out.append(
            {
                "zone_id": int(zid),
                "segment_id": [int(i) for i in m.columns],
                "pk_m": [int(i) * 20 for i in m.columns],
                "pass_key": [int(i) for i in m.index],
                "direction": [int(direction[i]) for i in m.index],
                "excess": [
                    [None if pd.isna(v) else round(float(v), 2) for v in row]
                    for row in m.to_numpy()
                ],
            }
        )
    return out


# -------------------------------------------------------------- analyses


def model_quality(cells: pd.DataFrame, cfg: Config) -> dict:
    """Out-of-block R2 and mean absolute log error of each expected model, per unit, and the
    rank correlation between speed and the target (how strongly the level follows speed)."""
    c = select_cells(cells, cfg)
    c = c[c["line_id"] == MAIN_LINE].reset_index(drop=True)
    ly = np.log(c[cfg.target].to_numpy())
    base = cross_fit(c, lambda tr: float(np.mean(ly[tr])), lambda v, te: np.full(len(te), v))
    out: dict = {}
    for model in ("power", "curve"):
        res = ly - expected_log(c, cfg, model=model)
        for u, idx in c.groupby("unit", sort=True).indices.items():
            sse, sst = np.sum(res[idx] ** 2), np.sum((ly[idx] - base[idx]) ** 2)
            out.setdefault(u, {})[f"r2_{model}"] = round(1 - float(sse / sst), 3)
            out[u][f"mae_log_{model}"] = round(float(np.mean(np.abs(res[idx]))), 3)
    for u, g in c.groupby("unit", sort=True):
        rho = g["speed_kmh"].corr(g[cfg.target], method="spearman")
        out[u]["spearman_speed"] = round(float(rho), 3)
    return out


def quick_scores(
    cells: pd.DataFrame, cfg: Config, target: str | None = None, model: str | None = None
) -> pd.DataFrame:
    """Deviation, observations, score and rank per segment only: the light path used by the
    robustness loops (same definitions as ``segment_stats``)."""
    c = select_cells(cells, cfg)
    r = np.log(c[target or cfg.target].to_numpy()) - expected_log(c, cfg, target, model)
    c = c.assign(r=r)[np.isfinite(r)]
    s = c.groupby("segment_id").agg(
        line_id=("line_id", "first"), n_obs=("r", "size"), r_med=("r", "median")
    )
    ref = reference_mask(s, cfg)
    s["z"] = robust_z(s["r_med"], ref)
    s["rank"] = s.loc[ref, "z"].rank(ascending=False, method="min")
    return s


def top(s: pd.DataFrame, k: int, rank: str = "rank") -> list[int]:
    return [int(i) for i in s[rank].dropna().sort_values(kind="stable").index[:k]]


def overlap(a: list, b: list) -> int:
    return len(set(a) & set(b))


def rank_agreement(s: pd.DataFrame, a: str, b: str, ks=(10, 20)) -> dict:
    both = s[[a, b]].dropna()
    out = {
        "n": int(len(both)),
        "spearman": round(float(both[a].corr(both[b], method="spearman")), 3),
    }
    for k in ks:
        out[f"top{k}_common"] = overlap(top(s, k, a), top(s, k, b))
    return out


def regime_table(c: pd.DataFrame) -> list[dict]:
    """Level of Vrms, apeak and deviation per rule-based regime. ``level_x`` is the median Vrms
    as a multiple of the motor's own median, so the seven motors can be pooled."""
    main = c[c["line_id"] == MAIN_LINE]
    rows = []
    for regime in REGIMES:
        q = main[main["regime"] == regime]
        if q.empty:
            continue
        per_unit = q.groupby("unit")[["vrms_g", "apeak_g"]].median()
        rows.append(
            {
                "regime": regime,
                "n_cells": int(len(q)),
                "share": round(len(q) / len(main), 4),
                "speed_med_kmh": round(float(q["speed_kmh"].median()), 1),
                "level_x": round(float(np.exp(q["level"].median())), 3),
                "excess_med": round(float(np.exp(q["r"].median())), 3),
                "crest_med": round(float(q["crest_factor"].median()), 2),
                "shock_rate": round(float(q["shock"].mean()), 4),
                "vrms_med_g_min_unit": round(float(per_unit["vrms_g"].min()), 3),
                "vrms_med_g_max_unit": round(float(per_unit["vrms_g"].max()), 3),
                "apeak_med_g_min_unit": round(float(per_unit["apeak_g"].min()), 3),
                "apeak_med_g_max_unit": round(float(per_unit["apeak_g"].max()), 3),
            }
        )
    return rows


def cluster_cells(c: pd.DataFrame, cfg: Config) -> tuple[np.ndarray, dict]:
    """Gaussian mixture on three cell features, each centred per motor: raw level, crest factor
    (corrected for the number of points) and kurtosis, all in logs. Clusters are named by rule:
    ``rare`` is the lightest one, ``strong_vibration`` the highest level among the others,
    ``usual_shocks`` the highest crest factor among the rest, ``ordinary`` what remains."""
    from sklearn.mixture import GaussianMixture

    feats = np.column_stack(
        [c["level"].to_numpy(), np.log(c["crest_adj"].to_numpy()), np.log(c["kurtosis"].to_numpy())]
    )
    centred = (
        feats - pd.DataFrame(feats).groupby(c["unit"].to_numpy()).transform("median").to_numpy()
    )
    x = centred / (MAD_TO_SIGMA * np.median(np.abs(centred - np.median(centred, 0)), axis=0))
    bic = {}
    for k in range(1, 7):
        gm = GaussianMixture(k, covariance_type="full", random_state=cfg.seed).fit(x)
        bic[k] = round(float(gm.bic(x)), 0)
        if k == cfg.gmm_k:
            labels = gm.predict(x)
    stats = pd.DataFrame(centred, columns=["level", "ln_crest", "ln_kurt"]).groupby(labels).mean()
    weight = pd.Series(labels).value_counts(normalize=True).sort_index()
    names: dict[int, str] = {int(weight.idxmin()): "rare"}
    left = [k for k in stats.index if k not in names]
    names[int(stats.loc[left, "level"].idxmax())] = "strong_vibration"
    left = [k for k in stats.index if k not in names]
    if left:
        names[int(stats.loc[left, "ln_crest"].idxmax())] = "usual_shocks"
    for k in stats.index:
        names.setdefault(int(k), "ordinary")
    named = np.array([names[int(k)] for k in labels])
    table = []
    main_regime = pd.crosstab(named, c["regime"].to_numpy(), normalize="index")
    for k in stats.index:
        q = c[labels == k]
        row = {
            "cluster": names[int(k)],
            "share": round(float(weight[k]), 4),
            "level_x": round(float(np.exp(stats.loc[k, "level"])), 2),
            "crest_x": round(float(np.exp(stats.loc[k, "ln_crest"])), 2),
            "kurtosis_x": round(float(np.exp(stats.loc[k, "ln_kurt"])), 2),
            "excess_med": round(float(np.exp(q["r"].median())), 2),
            "speed_med_kmh": round(float(q["speed_kmh"].median()), 1),
            "n_segments_half": int(
                (pd.Series(labels == k).groupby(c["segment_id"].to_numpy()).mean() > 0.5).sum()
            ),
        }
        for regime in REGIMES:
            share = main_regime.get(regime)
            row[f"share_{regime}"] = (
                round(float(share[names[int(k)]]), 3) if share is not None else 0.0
            )
        table.append(row)
    return named, {"bic": bic, "k": cfg.gmm_k, "clusters": sorted(table, key=lambda d: -d["share"])}


def z_normality(s: pd.DataFrame, cfg: Config) -> dict:
    """Is ``z`` Gaussian? Compares the tails with the normal law and counts the negative tail,
    which a defect cannot produce and so estimates the false-alarm rate from the data."""
    z = s.loc[reference_mask(s, cfg), "z"].dropna().to_numpy()
    r = s.loc[reference_mask(s, cfg), "r_med"].dropna().to_numpy()
    out = {
        "n_segments": int(len(z)),
        "skew": round(float(sps.skew(z)), 2),
        "excess_kurtosis": round(float(sps.kurtosis(z)), 2),
        "normaltest_p": float(f"{sps.normaltest(z).pvalue:.3g}"),
        "lag1_autocorr_r_med": round(float(np.corrcoef(r[:-1], r[1:])[0, 1]), 3),
        "line_median_r": round(float(np.median(r)), 4),
        "line_sigma_r": round(MAD_TO_SIGMA * _mad(r), 4),
    }
    zs = s.loc[reference_mask(s, cfg), "z_speed"].dropna().to_numpy()
    for t in (2.0, 3.0, 4.0, 5.0):
        key = f"{t:g}"
        out[f"n_above_{key}"] = int((z > t).sum())
        out[f"n_below_minus_{key}"] = int((z < -t).sum())
        out[f"expected_normal_{key}"] = round(float(len(z) * sps.norm.sf(t)), 3)
        out[f"speed_class.n_above_{key}"] = int((zs > t).sum())
        out[f"speed_class.n_below_minus_{key}"] = int((zs < -t).sum())
    ranked = s[reference_mask(s, cfg)]
    bounds = [0.0, *cfg.speed_classes, float("inf")]
    for k, q in ranked.groupby("speed_class"):
        name = f"{bounds[k]:g}-{bounds[k + 1]:g}"
        out[f"speed_class.{name}.n"] = int(len(q))
        out[f"speed_class.{name}.sigma_r"] = round(MAD_TO_SIGMA * _mad(q["r_med"].to_numpy()), 4)
    return out


def threshold_sensitivity(c: pd.DataFrame, s: pd.DataFrame, cfg: Config) -> dict:
    """One threshold moved at a time. For each value: segments still flagged, and how many of
    the base list's first ``top_k`` flagged segments are still among the flagged."""
    base = s.index[s["flagged"]]
    base_top = list(s.loc[base].sort_values("z", ascending=False).index[: cfg.top_k])
    per_unit = c.groupby(["segment_id", "unit"])["r"].agg(["median", "size"])
    seen = per_unit["size"] >= cfg.min_unit_obs

    def row(value, flagged: pd.Series, **extra) -> dict:
        ids = flagged.index[flagged]
        first = list(s.loc[ids].sort_values("z", ascending=False).index[: cfg.top_k])
        out = {
            "value": value,
            "n_flagged": int(len(ids)),
            "base_top_kept": overlap(base_top, list(ids)),
        }
        return (
            out
            | {"same_first": first == base_top[: len(first)] and len(first) == len(base_top)}
            | extra
        )

    out: dict = {"base_n_flagged": int(len(base)), "base_top": [int(i) for i in base_top]}
    n_ref = int(reference_mask(s, cfg).sum())
    out["z_star"] = [
        row(
            v,
            flag(s, replace(cfg, z_star=v)),
            expected_false_alarms=round(n_ref * float(sps.norm.sf(v)), 3),
            n_z_above=int((s.loc[reference_mask(s, cfg), "z"] > v).sum()),
            n_z_below_minus=int((s.loc[reference_mask(s, cfg), "z"] < -v).sum()),
            n_flagged_without_speed_class=int(
                flag(s, replace(cfg, z_star=v), speed_check=False).sum()
            ),
            n_mirror_flagged=int(flag(s, replace(cfg, z_star=v), mirror=True).sum()),
            n_mirror_without_speed_class=int(
                flag(s, replace(cfg, z_star=v), mirror=True, speed_check=False).sum()
            ),
        )
        for v in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
    ]
    out["m_star"] = [row(v, flag(s, replace(cfg, m_star=v))) for v in (1, 2, 3, 4, 5)]
    out["tau"] = []
    for mult in (1.25, 1.5, 2.0, 2.5, 3.0):
        agree = ((per_unit["median"] > math.log(mult)) & seen).groupby(level="segment_id").sum()
        out["tau"].append(row(mult, flag(s.assign(A=agree.reindex(s.index)), cfg)))
    out["n_min"] = []
    for v in (4, 8, 12, 20, 40, 80):
        cfg_v = replace(cfg, n_min=v, n_boot=min(cfg.n_boot, 500))
        s_v = add_scores(s.drop(columns=["z_lo", "z_hi"]).copy(), cfg_v)
        s_v = s_v.join(bootstrap(c, s_v, cfg_v)[["z_lo", "z_hi"]])
        out["n_min"].append(
            row(v, flag(s_v, cfg_v), n_ranked=int(reference_mask(s_v, cfg_v).sum()))
        )
    out["lam"] = []
    for v in (1.5, 2.0, 2.5, 3.0):
        rate = (c["excess"] > v).groupby(c["segment_id"]).mean().reindex(s.index)
        kinds = classify(s.assign(R=rate), cfg)[reference_mask(s, cfg)].value_counts()
        dplus = (rate * s["dose_plus_idx"])[reference_mask(s, cfg)]
        out["lam"].append(
            {
                "value": v,
                "n_sustained": int(kinds.get("sustained_vibration", 0)),
                "n_R_positive": int((rate[reference_mask(s, cfg)] > 0).sum()),
                "dplus_top_common": overlap(
                    list(dplus.sort_values(ascending=False).index[: cfg.top_k]),
                    list(
                        s.loc[reference_mask(s, cfg), "dplus_idx"]
                        .sort_values(ascending=False)
                        .index[: cfg.top_k]
                    ),
                ),
            }
        )
    return out


def crest_sensitivity(cells: pd.DataFrame, cfg: Config) -> list[dict]:
    """Segment types when the crest-factor quantile moves."""
    rows = []
    for q in (0.95, 0.98, 0.99, 0.995):
        cfg_q = replace(cfg, crest_q=q)
        c = cell_quantities(cells, cfg_q)
        s = segment_stats(c, cfg_q)
        kinds = classify(s, cfg_q)[reference_mask(s, cfg_q)].value_counts()
        null = 1 - q ** c.groupby(["segment_id", "pass_key"])["unit"].size().mean()
        rows.append(
            {
                "crest_q": q,
                "threshold_crest_adj_median": round(float(c.loc[c["shock"], "crest_adj"].min()), 3),
                "shock_cells": int(c["shock"].sum()),
                "pass_rate_expected_by_chance": round(float(null), 4),
                **{f"n_{k}": int(kinds.get(k, 0)) for k in TYPES},
            }
        )
    return rows


def robustness(cells: pd.DataFrame, s: pd.DataFrame, cfg: Config) -> dict:
    """Does the top of the corrected ranking survive another filter cut-off, the other expected
    model, the loss of one motor, of one pass, of one direction?"""
    base_top = top(s, cfg.top_k)
    valid = cells[cells["valid"]]

    def compare(q: pd.DataFrame) -> dict:
        both = pd.concat([s["z"], q["z"]], axis=1, keys=["a", "b"]).dropna()
        return {
            "top_common": overlap(base_top, top(q, cfg.top_k)),
            "spearman_z": round(float(both["a"].corr(both["b"], method="spearman")), 3),
            "kept": [i in set(top(q, cfg.top_k)) for i in base_top],
        }

    out: dict = {"base_top": base_top}
    out["filter"] = {
        name: compare(quick_scores(cells, cfg, target=col))
        for name, col in (("0.5 Hz", "vrms_g_hp05"), ("1 Hz", "vrms_g"), ("2 Hz", "vrms_g_hp2"))
    }
    out["model"] = {m: compare(quick_scores(cells, cfg, model=m)) for m in ("power", "curve")}
    units = valid[["dataset", "sensor"]].drop_duplicates().sort_values(["dataset", "sensor"])
    out["drop_unit"] = {
        f"D{d}-{k}": compare(
            quick_scores(cells[~((cells["dataset"] == d) & (cells["sensor"] == k))], cfg)
        )
        for d, k in units.itertuples(index=False)
    }
    passes = valid[["dataset", "pass_id"]].drop_duplicates().sort_values(["dataset", "pass_id"])
    out["drop_pass"] = {
        f"D{d}-P{p}": compare(
            quick_scores(cells[~((cells["dataset"] == d) & (cells["pass_id"] == p))], cfg)
        )
        for d, p in passes.itertuples(index=False)
    }
    out["direction"] = {
        name: compare(quick_scores(cells[cells["direction"] == d], cfg))
        for name, d in (("eastbound", 1), ("westbound", -1))
    }
    summary = {}
    for name in ("filter", "model", "drop_unit", "drop_pass", "direction"):
        common = [v["top_common"] for v in out[name].values()]
        summary[name] = {
            "n_variants": len(common),
            "top_common_min": int(min(common)),
            "top_common_median": float(np.median(common)),
            "spearman_min": min(v["spearman_z"] for v in out[name].values()),
        }
    kept = np.array(
        [v["kept"] for n in ("filter", "drop_unit", "drop_pass") for v in out[n].values()]
    )
    out["summary"] = summary
    out["stability"] = {
        int(i): round(float(p), 3) for i, p in zip(base_top, kept.mean(axis=0), strict=True)
    }
    return out


def compare_parts(cells: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Part 1 against part 2 on the segments both saw (other train, car and month), and the two
    directions of travel against each other."""
    cols = {}
    for name, mask in (
        ("d1", cells["dataset"] == 1),
        ("d2", cells["dataset"] == 2),
        ("east", cells["direction"] == 1),
        ("west", cells["direction"] == -1),
    ):
        if not (mask & cells["valid"]).any():
            continue
        q = quick_scores(cells[mask], cfg)
        cols |= {
            f"n_obs_{name}": q["n_obs"],
            f"r_med_{name}": q["r_med"],
            f"z_{name}": q["z"],
            f"rank_{name}": q["rank"],
        }
    table = pd.DataFrame(cols)
    out = {}
    for a, b in (("d1", "d2"), ("east", "west")):
        if f"z_{a}" not in table or f"z_{b}" not in table:
            continue
        both = table.dropna(subset=[f"rank_{a}", f"rank_{b}"])
        res = {"n_common": int(len(both))}
        if len(both) > 2:
            res["spearman_r_med"] = round(
                float(both[f"r_med_{a}"].corr(both[f"r_med_{b}"], method="spearman")), 3
            )
            res["pearson_r_med"] = round(float(both[f"r_med_{a}"].corr(both[f"r_med_{b}"])), 3)
            for k in (10, 20):
                ta = list(both[f"z_{a}"].sort_values(ascending=False).index[:k])
                tb = list(both[f"z_{b}"].sort_values(ascending=False).index[:k])
                res[f"top{k}_common"] = overlap(ta, tb)
            hot = (both[f"z_{a}"] > cfg.z_star) | (both[f"z_{b}"] > cfg.z_star)
            res[f"n_z_above_{cfg.z_star:g}_{a}"] = int((both[f"z_{a}"] > cfg.z_star).sum())
            res[f"n_z_above_{cfg.z_star:g}_{b}"] = int((both[f"z_{b}"] > cfg.z_star).sum())
            res[f"n_z_above_{cfg.z_star:g}_both"] = int(
                ((both[f"z_{a}"] > cfg.z_star) & (both[f"z_{b}"] > cfg.z_star)).sum()
            )
            res["n_z_above_either"] = int(hot.sum())
        out[f"{a}_vs_{b}"] = res
    return table, out


def sensor_agreement(c: pd.DataFrame) -> dict:
    """Correlation of the deviation between motors on the same (pass, segment) cells."""
    out = {}
    for d, q in c[c["line_id"] == MAIN_LINE].groupby("dataset"):
        wide = q.pivot_table(index=["pass_id", "segment_id"], columns="sensor", values="r")
        corr = wide.corr()
        same, cross = [], []
        for i, a in enumerate(corr.columns):
            for b in corr.columns[i + 1 :]:
                (same if a.split("-")[0] == b.split("-")[0] else cross).append(
                    float(corr.loc[a, b])
                )
                out[f"D{d}.{a}~{b}"] = round(float(corr.loc[a, b]), 3)
        if same:
            out[f"D{d}.same_bogie_mean"] = round(float(np.mean(same)), 3)
        if cross:
            out[f"D{d}.cross_bogie_mean"] = round(float(np.mean(cross)), 3)
    return out


def temperature_control(c: pd.DataFrame) -> dict:
    """Control only: does the deviation drift with the logger temperature or with time? Both are
    taken within a segment (cell minus the unit's median at that segment), so the place cancels."""
    out = {}
    for u, q in c[c["line_id"] == MAIN_LINE].groupby("unit", sort=True):
        g = q.groupby("segment_id")
        dr = q["r"] - g["r"].transform("median")
        dtemp = q["temperature_c"] - g["temperature_c"].transform("median")
        dtime = (q["t_start"] - g["t_start"].transform("median")) / 3600.0
        out[u] = {
            "spearman_r_temperature": round(float(dr.corr(dtemp, method="spearman")), 3),
            "spearman_r_time": round(float(dr.corr(dtime, method="spearman")), 3),
            "slope_pct_per_degC": round(100 * float(np.polyfit(dtemp, dr, 1)[0]), 2),
            "temperature_range_degC": round(
                float(q["temperature_c"].max() - q["temperature_c"].min()), 1
            ),
        }
    return out


def speed_profile(c: pd.DataFrame, step: float = 2.0) -> dict:
    """Median Vrms per speed bin and unit (figure data), and the strongest narrow bump: the
    bin median divided by the median of the two bins ``2 * step`` away on either side."""
    main = c[c["line_id"] == MAIN_LINE]
    out = {}
    for u, q in main.groupby("unit", sort=True):
        g = q.groupby((q["speed_kmh"] // step) * step)["vrms_g"].agg(["median", "size"])
        g = g[g["size"] >= 20]
        ratio = {}
        for v in g.index:
            side = [g["median"].get(v - 2 * step), g["median"].get(v + 2 * step)]
            if all(x is not None for x in side):
                ratio[v] = g.loc[v, "median"] / float(np.mean(side))
        best = max(ratio, key=ratio.get) if ratio else None
        out[u] = {
            "speed_kmh": [float(v) for v in g.index],
            "vrms_med_g": [round(float(v), 4) for v in g["median"]],
            "n": [int(v) for v in g["size"]],
            "bump_speed_kmh": None if best is None else float(best),
            "bump_ratio": None if best is None else round(float(ratio[best]), 2),
        }
    return out


def expected_example(c: pd.DataFrame, s: pd.DataFrame, cfg: Config) -> dict:
    """Figure data that shows how the expected level is read, on the segment with the highest z:
    for each unit, the speed curve fitted without that segment's 1 km block (the one that judges
    it) and the segment's own cells (speed, measured Vrms, expected Vrms)."""
    ranked = s[reference_mask(s, cfg)]
    if ranked.empty:
        return {}
    seg = int(ranked["z"].idxmax())
    here = c[c["segment_id"] == seg]
    block = int(here["block_id"].iloc[0])
    out: dict = {"segment_id": seg, "pk_m": float(s.loc[seg, "pk_m"]), "units": {}}
    for u, q in here.groupby("unit", sort=True):
        train = c[(c["unit"] == u) & (c["line_id"] == MAIN_LINE) & (c["block_id"] != block)]
        fit = fit_speed_law(
            np.log(train["speed_kmh"].to_numpy()),
            np.log(train[cfg.target].to_numpy()),
            cfg.expected,
            cfg,
        )
        curve = (
            {
                "speed_kmh": np.exp(fit["x"]).round(2).tolist(),
                "vrms_g": np.exp(fit["y"]).round(4).tolist(),
            }
            if fit["model"] == "curve"
            else {}
        )
        out["units"][u] = {
            "curve": curve,
            "n_train": int(len(train)),
            "speed_kmh": q["speed_kmh"].round(2).tolist(),
            "vrms_g": q[cfg.target].round(4).tolist(),
            "y_hat_g": q["y_hat_g"].round(4).tolist(),
            "excess_med": round(float(np.exp(q["r"].median())), 3),
        }
    return out


def coverage(c: pd.DataFrame, s: pd.DataFrame, cfg: Config) -> dict:
    """Which 20 m segments each train covers, from every segment with a measurement down to the
    ranked ones: the two trains do not run over the same stretch of line."""
    main = s["line_id"] == MAIN_LINE
    n = c.groupby(["segment_id", "dataset"]).size().unstack(fill_value=0).reindex(s.index)
    n = n.fillna(0)
    out: dict = {
        "n_segments": int(len(s)),
        "n_main": int(main.sum()),
        "n_ranked": int(reference_mask(s, cfg).sum()),
        "trains": {},
    }
    for d in sorted(n.columns):
        seen = main & (n[d] > 0)
        out["trains"][str(int(d))] = {
            "n_cells": int(n.loc[main, d].sum()),
            "n_passes": int(c.loc[c["dataset"] == d, "pass_key"].nunique()),
            "n_segments": int(seen.sum()),
            "n_segments_min": int((main & (n[d] >= cfg.n_min)).sum()),
            "pk_from_m": float(s.loc[seen, "pk_m"].min()),
            "pk_to_m": float(s.loc[seen, "pk_m"].max()),
        }
    if len(n.columns) == 2:
        a, b = n.columns
        out["n_main_both"] = int((main & (n[a] > 0) & (n[b] > 0)).sum())
        out["n_main_both_min"] = int((main & (n[a] >= cfg.n_min) & (n[b] >= cfg.n_min)).sum())
        out["n_main_one_only"] = int(main.sum()) - out["n_main_both"]
    return out


def drel_heat(units: pd.DataFrame, s: pd.DataFrame, cfg: Config) -> dict:
    """Relative damage index D_rel per motor and main-line segment, for a motor x position heat
    map, plus its distribution over the ranked segments. A motor with fewer than
    ``min_unit_obs`` cells at a segment gets no value there."""
    main = s.index[s["line_id"] == MAIN_LINE]
    main = s.loc[main].sort_values("pk_m").index
    seen = units[units["n_obs"] >= cfg.min_unit_obs]
    u = seen["drel_idx"].unstack("unit").reindex(main)
    g = seen["drel_g2s"].unstack("unit").reindex(main)
    ref = s.loc[reference_mask(s, cfg), "drel_idx"].dropna()
    q = lambda p: round(float(np.quantile(ref, p)), 4)  # noqa: E731
    return {
        "segment_id": [int(i) for i in main],
        "pk_m": [float(s.at[i, "pk_m"]) for i in main],
        "units": [str(c) for c in u.columns],
        "drel_idx": [
            [None if pd.isna(v) else float(f"{float(v):.4g}") for v in u[c]] for c in u.columns
        ],
        # the same in the unit of the subject's formula, g2.s per measurement
        "drel_g2s": [
            [None if pd.isna(v) else float(f"{float(v):.4g}") for v in g[c]] for c in u.columns
        ],
        "segments_g2s": {
            "p99": round(float(np.quantile(s.loc[ref.index, "drel_g2s"].dropna(), 0.99)), 4),
            "max": round(float(s.loc[ref.index, "drel_g2s"].max()), 4),
        },
        "segments": {
            "n": int(len(ref)),
            "median": q(0.5),
            "p90": q(0.9),
            "p99": q(0.99),
            "max": round(float(ref.max()), 4),
            "share_zero": round(float((ref == 0).mean()), 4),
        },
    }


# ------------------------------------------------------------------ main


TOP_COLUMNS = [
    "pk_m",
    "rank",
    "rank_raw",
    "z",
    "z_lo",
    "z_hi",
    "z_speed",
    "rank_lo",
    "rank_hi",
    "excess_med",
    "excess_lo",
    "excess_hi",
    "r_med",
    "mad",
    "y_hat_med_g",
    "n_obs",
    "n_passes",
    "A",
    "n_units",
    "R",
    "R_shock",
    "shock_rate",
    "vrms_med_g",
    "speed_med_kmh",
    "apeak_med_g",
    "apeak_max_g",
    "crest_med",
    "drel_idx",
    "dplus_idx",
    "drel_g2s",
    "dplus_g2s",
    "type",
    "flagged",
    "regime_main",
    "dist_to_stop_m",
    "p_top",
    "z_d1",
    "z_d2",
    "z_east",
    "z_west",
    "r_med_d1",
    "r_med_d2",
    "r_med_east",
    "r_med_west",
    "n_obs_d1",
    "n_obs_d2",
    "n_obs_east",
    "n_obs_west",
    "kurtosis_med",
    "zone_id",
]


def _records(frame: pd.DataFrame, columns: list[str], key: str = "segment_id") -> list[dict]:
    rows = []
    for seg, row in frame[[c for c in columns if c in frame]].iterrows():
        rec: dict = {key: int(seg)}
        for k, v in row.items():
            if isinstance(v, bool | np.bool_):
                rec[k] = bool(v)
            elif isinstance(v, str):
                rec[k] = v
            elif pd.isna(v):
                rec[k] = None
            else:
                rec[k] = float(f"{float(v):.4g}")
        rows.append(rec)
    return rows


def analyse(cells: pd.DataFrame, cfg: Config, phase=None) -> dict:
    """The whole study. Returns the tables (``cells``, ``segments``, ``units``, ``directions``),
    flat ``metrics`` for the run log and the nested ``report`` behind every figure."""
    from contextlib import nullcontext

    phase = phase or (lambda _name: nullcontext())
    report: dict = {"config": asdict(cfg)}
    with phase("expected"):
        c = cell_quantities(cells, cfg)
        n_valid = int(cells["valid"].sum())
        reasons = cells.loc[~cells["valid"], "invalid_reason"].fillna("").astype(str)
        report["cells"] = {
            "n_cells": int(len(cells)),
            # a cell may carry several reasons, so these counts overlap
            "invalid_by_reason": {
                k: int(v) for k, v in reasons.str.split("|").explode().value_counts().items() if k
            },
            "n_valid": n_valid,
            "n_dropped_edge": n_valid - len(select_cells(cells, cfg)),
            "n_used": int(len(c)),
            "n_units": int(c["unit"].nunique()),
            "n_passes": int(c["pass_key"].nunique()),
            "crest_vs_points_spearman_raw": round(
                float(c["crest_factor"].corr(np.log(c["n_points"]), method="spearman")), 3
            ),
            "crest_vs_points_spearman_adjusted": round(
                float(c["crest_adj"].corr(np.log(c["n_points"]), method="spearman")), 3
            ),
        }
        report["model_quality"] = model_quality(cells, cfg)
        report["power_law"] = bootstrap_beta(c, cfg)
        report["speed_curves"] = unit_fits(c, cfg, "curve")
        report["speed_profile"] = speed_profile(c)
    with phase("segments"):
        s = segment_stats(c, cfg)
        s["type"] = classify(s, cfg)
        units = c.groupby(["segment_id", "unit"]).agg(
            n_obs=("r", "size"),
            r_med=("r", "median"),
            vrms_med_g=("vrms_g", "median"),
            speed_med_kmh=("speed_kmh", "median"),
            R=("excess", lambda e: float((e > cfg.lam).mean())),
            shock_rate=("shock", "mean"),
            drel_g2s=("dose_g2s", "mean"),
            drel_idx=("dose_idx", "mean"),
        )
        units["drel_g2s"] *= units["R"]
        units["drel_idx"] *= units["R"]
        directions = segment_stats(c, cfg, by=("segment_id", "direction"))
    with phase("bootstrap"):
        s = s.join(bootstrap(c, s, cfg))
        s["flagged"] = flag(s, cfg)
        report["expected_example"] = expected_example(c, s, cfg)
    with phase("regimes"):
        report["regimes"] = regime_table(c)
        c["cluster"], report["clusters"] = cluster_cells(c, cfg)
        in_flagged = c["segment_id"].isin(s.index[s["flagged"]])
        shares = c.loc[in_flagged, "cluster"].value_counts(normalize=True)
        for row in report["clusters"]["clusters"]:
            row["share_in_flagged_segments"] = round(float(shares.get(row["cluster"], 0.0)), 3)
        report["accel_threshold"] = [
            {
                "accel_thr": thr,
                **{
                    name: round(float(share), 4)
                    for name, share in zip(
                        REGIMES,
                        [
                            (c["accel_train_ms2"] > thr).mean(),
                            (c["accel_train_ms2"].abs() <= thr).mean(),
                            (c["accel_train_ms2"] < -thr).mean(),
                        ],
                        strict=True,
                    )
                },
            }
            for thr in (0.1, 0.15, 0.3)
        ]
    with phase("thresholds"):
        report["normality"] = z_normality(s, cfg)
        report["thresholds"] = threshold_sensitivity(c, s, cfg)
        report["crest"] = crest_sensitivity(cells, cfg)
    with phase("robustness"):
        report["robustness"] = robustness(cells, s, cfg)
        parts, report["parts"] = compare_parts(cells, cfg)
        s = s.join(parts)
        power = quick_scores(cells, cfg, model="power")
        s["r_med_power"], s["z_power"], s["rank_power"] = power["r_med"], power["z"], power["rank"]
        report["coverage"] = coverage(c, s, cfg)
        report["drel_heat"] = drel_heat(units, s, cfg)
        report["sensor_agreement"] = sensor_agreement(c)
        report["temperature"] = temperature_control(c)
    zone_table = zones(s, cfg)
    s["zone_id"] = np.nan
    for zid, z in zone_table.iterrows():
        inside = (s["pk_m"] >= z["pk_from_m"]) & (s["pk_m"] < z["pk_to_m"]) & s["rank"].notna()
        s.loc[inside & (s["z"] > cfg.z_star), "zone_id"] = zid
    report["zones"] = _records(zone_table, list(zone_table.columns), key="zone_id")
    report["heat"] = zone_heat(c, zone_table)
    ref = reference_mask(s, cfg)
    report["ranking"] = {
        "n_ranked": int(ref.sum()),
        "n_flagged": int(s["flagged"].sum()),
        "raw_vs_corrected": rank_agreement(s, "rank_raw", "rank"),
        "power_vs_curve": rank_agreement(s, "rank_power", "rank"),
        "types_ranked": {k: int(v) for k, v in s.loc[ref, "type"].value_counts().items()},
        "types_flagged": {k: int(v) for k, v in s.loc[s["flagged"], "type"].value_counts().items()},
        "top20_corrected": _records(s.loc[top(s, 20)], TOP_COLUMNS),
        "top20_raw": _records(s.loc[top(s, 20, "rank_raw")], TOP_COLUMNS),
        "flagged": _records(s[s["flagged"]].sort_values("z", ascending=False), TOP_COLUMNS),
    }
    report["ranking"]["divergent"] = divergent_cases(s)
    report["flag_funnel"] = flag_funnel(s, cfg)
    report["profile"] = {
        "segment_id": [int(i) for i in s.index],
        **{
            k: [None if pd.isna(v) else float(f"{float(v):.4g}") for v in s[k]]
            for k in (
                "pk_m",
                "z",
                "z_lo",
                "z_hi",
                "z_raw",
                "z_power",
                "z_speed",
                "z_d1",
                "z_d2",
                "z_east",
                "z_west",
                "excess_med",
                "level_med",
                "vrms_med_g",
                "speed_med_kmh",
                "n_obs",
                "dist_to_stop_m",
                "drel_idx",
                "dplus_idx",
                "drel_g2s",
                "apeak_med_g",
                "apeak_max_g",
                "crest_med",
                "R_shock",
                "R",
                "A",
                "n_units",
                "zone_id",
            )
            if k in s
        },
        "flagged": [bool(v) for v in s["flagged"]],
        "line_id": list(s["line_id"]),
        "type": list(s["type"]),
    }
    return {
        "cells": c,
        "segments": s,
        "units": units,
        "directions": directions,
        "report": report,
        "metrics": flat_metrics(report),
    }


def divergent_cases(s: pd.DataFrame) -> dict:
    """Where the two rankings disagree most: high raw level but ordinary for its speed, and the
    reverse."""
    ranked = s.dropna(subset=["rank", "rank_raw"])
    fast = ranked[ranked["rank_raw"] <= 20].sort_values("rank", ascending=False).head(3)
    slow = ranked[ranked["rank"] <= 20].sort_values("rank_raw", ascending=False).head(3)
    return {
        "raw_top20_ordinary_for_speed": _records(fast, TOP_COLUMNS),
        "corrected_top20_low_raw_level": _records(slow, TOP_COLUMNS),
    }


def flat_metrics(report: dict) -> dict:
    """Numbers quoted in the notes, as flat keys for ``run.json`` / ``LOG.md``; the nested
    tables go in the same record under ``tables.*``."""
    m: dict = {}
    for k, v in report["cells"].items():
        m[f"cells.{k}"] = v
    for u, q in report["model_quality"].items():
        for k, v in q.items():
            m[f"{u}.{k}"] = v
    for u, q in report["power_law"].items():
        for k in ("beta", "beta_lo", "beta_hi"):
            m[f"{u}.{k}"] = q[k]
        prof = report["speed_profile"][u]
        m[f"{u}.bump_speed_kmh"], m[f"{u}.bump_ratio"] = prof["bump_speed_kmh"], prof["bump_ratio"]
    rk = report["ranking"]
    m["rank.n_ranked"], m["rank.n_flagged"] = rk["n_ranked"], rk["n_flagged"]
    for name in ("raw_vs_corrected", "power_vs_curve"):
        for k, v in rk[name].items():
            m[f"rank.{name}.{k}"] = v
    for k, v in rk["types_ranked"].items():
        m[f"types.ranked.{k}"] = v
    for k, v in rk["types_flagged"].items():
        m[f"types.flagged.{k}"] = v
    for k, v in report["normality"].items():
        m[f"z.{k}"] = v
    for name, q in report["robustness"]["summary"].items():
        for k, v in q.items():
            m[f"robust.{name}.{k}"] = v
    for name, q in report["parts"].items():
        for k, v in q.items():
            m[f"{name}.{k}"] = v
    for k, v in report["sensor_agreement"].items():
        if k.endswith("_mean"):
            m[f"agreement.{k}"] = v
    for u, q in report["temperature"].items():
        m[f"{u}.slope_pct_per_degC"] = q["slope_pct_per_degC"]
    m["tables.top20_corrected"] = rk["top20_corrected"]
    m["tables.top20_raw"] = rk["top20_raw"]
    m["tables.flagged"] = rk["flagged"]
    m["tables.zones"] = report["zones"]
    m["rank.n_zones"] = len(report["zones"])
    m["rank.n_zones_flagged"] = sum(1 for z in report["zones"] if z["n_flagged"])
    m["tables.divergent"] = rk["divergent"]
    for name in (
        "regimes",
        "clusters",
        "accel_threshold",
        "thresholds",
        "crest",
        "power_law",
        "temperature",
        "sensor_agreement",
    ):
        m[f"tables.{name}"] = report[name]
    rb = report["robustness"]
    m["tables.robustness"] = {
        k: rb[k] for k in ("base_top", "filter", "model", "direction", "stability")
    }
    return m


def write_tables(out_dir: str | Path, res: dict) -> None:
    """``segments_stats.csv`` (one row per segment, what the map and the twin comparison read),
    ``segments_units_stats.csv``, ``segments_dir_stats.csv`` and ``cells_stats.csv``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fmt = {"float_format": "%.6g"}
    res["segments"].to_csv(out / "segments_stats.csv", **fmt)
    res["units"].to_csv(out / "segments_units_stats.csv", **fmt)
    res["directions"].to_csv(out / "segments_dir_stats.csv", **fmt)
    keys = [
        "dataset",
        "sensor",
        "unit",
        "line_id",
        "pass_id",
        "direction",
        "segment_id",
        "pk_m",
        "block_id",
    ]
    values = [
        "vrms_g",
        "y_hat_g",
        "r",
        "excess",
        "level",
        "dose_g2s",
        "dose_plus_g2s",
        "crest_adj",
        "shock",
        "regime",
        "cluster",
    ]
    res["cells"][keys + values].to_csv(out / "cells_stats.csv", index=False, **fmt)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pw.alstom_stats", description=__doc__.split("\n")[0]
    )
    ap.add_argument("cells", nargs="?", default="data/processed/cells.csv")
    ap.add_argument("--out", default="data/processed", help="where the tables are written")
    ap.add_argument("--expected", choices=["curve", "power"], default=Config.expected)
    ap.add_argument("--n-boot", type=int, default=Config.n_boot)
    ap.add_argument("--no-log", action="store_true", help="no tracked run (tests, Docker)")
    args = ap.parse_args(argv)
    cfg = Config(expected=args.expected, n_boot=args.n_boot)

    def work(phase=None, artifacts: Path | None = None) -> dict:
        from contextlib import nullcontext

        with phase("load") if phase else nullcontext():
            cells = load_cells(args.cells)
        res = analyse(cells, cfg, phase)
        with phase("write") if phase else nullcontext():
            write_tables(args.out, res)
            stops = Path(args.cells).with_name("stops.csv")
            if stops.exists():
                res["report"]["stops_pk_m"] = [float(v) for v in pd.read_csv(stops)["pk_m"]]
            if artifacts is not None:
                (artifacts / "stats.json").write_text(
                    json.dumps(res["report"], indent=1, default=str)
                )
        return res

    if args.no_log:
        res = work()
        print(
            json.dumps(
                {k: v for k, v in res["metrics"].items() if not k.startswith("tables.")}, indent=1
            )
        )
        return 0
    from pw.tracking import run

    hypothesis = (
        "Method A: ranking the 20 m segments by the deviation of Vrms from the level expected at "
        "that speed (out-of-block fit per motor) gives a short, stable list of critical segments "
        "that raw Vrms does not give."
    )
    config = asdict(cfg) | {"split": "leave-one-1km-block-out per motor", "out": args.out}
    with run("alstom-stats", hypothesis=hypothesis, config=config, data_paths=[args.cells]) as r:
        res = work(r.phase, r.artifacts)
        r.log_metrics(res["metrics"])
        scalars = {k: v for k, v in res["metrics"].items() if not k.startswith("tables.")}
        print(json.dumps(scalars, indent=1))
        print("tables:", args.out, "| figure data:", r.artifacts / "stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
