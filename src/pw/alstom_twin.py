"""Method B: a digital twin of normal running, and the anomalies it leaves.

    uv run python -m pw.alstom_twin data/processed/cells.csv [--out data/processed]

The twin predicts ln(Vrms) of one cell (motor x pass x 20 m segment) from running conditions only:
speed, train acceleration, curvature, distance to the nearest stop, direction, and which motor
(sensors are not mounted alike). No position, no segment id, no gyroscope, no thermocouple.

Three splits, never a random split of rows:

* **final test**: two 1 km blocks of track (``TwinConfig.test_blocks``) that no model sees during
  development; metrics reported apart;
* **validation**: leave-one-block-out over the remaining blocks, used to choose the model;
* **anomaly map**: leave-one-block-out over every block, so the expected level of a place never
  comes from a model trained on that place. The deviation measured - expected then goes through
  exactly the segment scoring of method A (``pw.alstom_stats``), so both methods are compared on
  the same 20 m segments.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from pw.alstom_prep import TWIN_INPUTS, load_cells
from pw.alstom_stats import (
    MAIN_LINE,
    Config,
    bootstrap,
    cell_quantities,
    classify,
    fit_speed_law,
    flag,
    predict_speed_law,
    reference_mask,
    segment_stats,
    top,
    zones,
)

CONDITIONS = ["speed_kmh", "accel_train_ms2", "direction", "unit_code"]
FEATURE_NAMES = {
    "speed_kmh": "Vitesse",
    "accel_train_ms2": "Accélération du train",
    "curvature_per_km": "Courbure",
    "dist_to_stop_m": "Distance à l'arrêt",
    "direction": "Sens de marche",
    "unit_code": "Moteur",
}


@dataclass(frozen=True)
class TwinConfig:
    test_blocks: tuple[int, ...] = (-2, 2)  # one block per part of the line, chosen before fitting
    # chosen on the validation split only (4 settings tried)
    max_iter: int = 200
    learning_rate: float = 0.05
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 200
    l2_regularization: float = 1.0
    seed: int = 20261205
    perm_repeats: int = 5
    perm_sample: int = 20000
    hist_bins: int = 36


# ------------------------------------------------------------------ models


def features(c: pd.DataFrame, names: list[str]) -> np.ndarray:
    return c[names].to_numpy(dtype=float)


class SpeedCurve:
    """Method A's expected level (binned median curve of ln Vrms on ln speed, one per motor),
    wrapped as a model so it goes through the same splits as the twin."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def fit(self, c: pd.DataFrame):
        self.fits = {
            u: fit_speed_law(
                np.log(q["speed_kmh"].to_numpy()), np.log(q["vrms_g"].to_numpy()), "curve", self.cfg
            )
            for u, q in c.groupby("unit")
        }
        return self

    def predict(self, c: pd.DataFrame) -> np.ndarray:
        out = np.full(len(c), np.nan)
        lx = np.log(c["speed_kmh"].to_numpy())
        for u, fit in self.fits.items():
            m = (c["unit"] == u).to_numpy()
            out[m] = predict_speed_law(fit, lx[m])
        return out


class Twin:
    """Gradient-boosted trees on running conditions (scikit-learn, BSD-3-Clause)."""

    def __init__(self, tc: TwinConfig, names: list[str]):
        self.names = names
        cat = [names.index("unit_code")] if "unit_code" in names else None
        self.model = HistGradientBoostingRegressor(
            max_iter=tc.max_iter,
            learning_rate=tc.learning_rate,
            max_leaf_nodes=tc.max_leaf_nodes,
            min_samples_leaf=tc.min_samples_leaf,
            l2_regularization=tc.l2_regularization,
            categorical_features=cat,
            early_stopping=False,
            random_state=tc.seed,
        )

    def fit(self, c: pd.DataFrame):
        self.model.fit(features(c, self.names), np.log(c["vrms_g"].to_numpy()))
        return self

    def predict(self, c: pd.DataFrame) -> np.ndarray:
        return self.model.predict(features(c, self.names))


def candidates(cfg: Config, tc: TwinConfig) -> dict:
    """Method A's speed curve and three twins that differ only by their inputs. Place
    descriptors (curvature, distance to stop) let trees recognise a place, which a model of
    normal running must not do: they are tried, and kept only if validation says so."""
    return {
        "speed_curve": lambda: SpeedCurve(cfg),
        "twin_speed_only": lambda: Twin(tc, ["speed_kmh", "unit_code"]),
        "twin_all_inputs": lambda: Twin(tc, [*TWIN_INPUTS, "unit_code"]),
        "twin_conditions": lambda: Twin(tc, CONDITIONS),
    }


def block_cv(c: pd.DataFrame, train: np.ndarray, judged: np.ndarray, make) -> np.ndarray:
    """ln-Vrms predictions for the ``judged`` cells, each by a model fitted on ``train`` cells
    outside its 1 km block."""
    out = np.full(len(c), np.nan)
    block = c["block_id"].to_numpy()
    for b in np.unique(block[judged]):
        fit_rows = train & (block != b)
        rows = judged & (block == b)
        out[rows] = make().fit(c[fit_rows]).predict(c[rows])
    return out


# ----------------------------------------------------------------- metrics


def metrics(y_log: np.ndarray, p_log: np.ndarray) -> dict:
    """MAE, RMSE, R² in g (the target's unit) and R² on the log."""
    y, p = np.exp(y_log), np.exp(p_log)
    e = y - p
    ss = float(((y - y.mean()) ** 2).sum())
    ss_log = float(((y_log - y_log.mean()) ** 2).sum())
    return {
        "n": int(len(y)),
        "mae_g": round(float(np.abs(e).mean()), 5),
        "rmse_g": round(float(np.sqrt((e**2).mean())), 5),
        "r2": round(1 - float((e**2).sum()) / ss, 4),
        "r2_log": round(1 - float(((y_log - p_log) ** 2).sum()) / ss_log, 4),
        "mape_pct": round(float(np.median(np.abs(e) / y) * 100), 2),
    }


def hist2d(y_log: np.ndarray, p_log: np.ndarray, bins: int) -> dict:
    """Real vs predicted as counts on a log grid: the figure without the rows."""
    lo, hi = np.quantile(np.r_[y_log, p_log], [0.002, 0.998])
    edges = np.linspace(lo, hi, bins + 1)
    h, _, _ = np.histogram2d(np.clip(p_log, lo, hi), np.clip(y_log, lo, hi), bins=[edges, edges])
    return {"edges_g": np.exp(edges).round(4).tolist(), "counts": h.astype(int).T.tolist()}


def error_hist(y_log: np.ndarray, p_log: np.ndarray) -> dict:
    """Distribution of measured / predicted, in percent (log-spaced bins)."""
    edges = np.log(
        np.array([0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.11, 1.25, 1.43, 1.67, 2, 2.5, 4])
    )
    r = np.clip(y_log - p_log, edges[0], edges[-1] - 1e-9)
    h, _ = np.histogram(r, bins=edges)
    return {"ratio_edges": np.exp(edges).round(3).tolist(), "share": (h / len(r)).round(4).tolist()}


def by_situation(c: pd.DataFrame, rows: np.ndarray, preds: dict[str, np.ndarray]) -> list[dict]:
    """Median absolute log error of each model, per running situation: where does the twin add
    something the speed curve does not have?"""
    q = c[rows]
    a = q["accel_train_ms2"].to_numpy()
    groups = {
        "near_stop": (q["dist_to_stop_m"] < 150).to_numpy(),
        "far_from_stop": (q["dist_to_stop_m"] >= 150).to_numpy(),
        "braking": a < -0.15,
        "traction": a > 0.15,
        "cruise": np.abs(a) <= 0.15,
        "below_40": (q["speed_kmh"] < 40).to_numpy(),
        "above_70": (q["speed_kmh"] > 70).to_numpy(),
    }
    y = np.log(q["vrms_g"].to_numpy())
    out = []
    for name, m in groups.items():
        row = {"situation": name, "n": int(m.sum())}
        for k, p in preds.items():
            row[k] = round(float(np.median(np.abs(y[m] - p[rows][m]))), 4)
        out.append(row)
    return out


# ------------------------------------------------------------------- study


def score_segments(c: pd.DataFrame, ln_hat: np.ndarray, cfg: Config) -> pd.DataFrame:
    """Method A's segment scoring, with the expected level replaced by ``ln_hat``."""
    c = c.copy()
    y = c["vrms_g"].to_numpy()
    c["y_hat_g"] = np.exp(ln_hat)
    c["r"] = np.log(y) - ln_hat
    c["excess"] = np.exp(c["r"])
    plus = np.clip(y**2 - c["y_hat_g"].to_numpy() ** 2, 0.0, None) * c["dt_s"].to_numpy()
    scale = np.where(c["dose_plus_g2s"] > 0, c["dose_plus_idx"] / c["dose_plus_g2s"], np.nan)
    ref = pd.Series(scale).groupby(c["unit"].to_numpy()).transform("median").to_numpy()
    c["dose_plus_g2s"], c["dose_plus_idx"] = plus, plus * ref
    s = segment_stats(c, cfg)
    s["type"] = classify(s, cfg)
    s = s.join(bootstrap(c, s, cfg))
    s["flagged"] = flag(s, cfg)
    return s


def compare(a: pd.DataFrame, b: pd.DataFrame, cfg: Config) -> dict:
    both = reference_mask(a, cfg) & reference_mask(b, cfg)
    za, zb = a.loc[both, "z"], b.loc[both, "z"]
    fa, fb = set(a.index[a["flagged"]]), set(b.index[b["flagged"]])
    return {
        "n": int(both.sum()),
        "spearman_z": round(float(spearmanr(za, zb).statistic), 3),
        "top10_common": len(set(top(a, 10)) & set(top(b, 10))),
        "top20_common": len(set(top(a, 20)) & set(top(b, 20))),
        "flagged_stats": sorted(int(i) for i in fa),
        "flagged_twin": sorted(int(i) for i in fb),
        "flagged_both": sorted(int(i) for i in fa & fb),
    }


def seg_records(s: pd.DataFrame, ids, cols) -> list[dict]:
    out = []
    for i in ids:
        row = {"segment_id": int(i)}
        for k in cols:
            v = s.loc[i, k] if k in s else None
            row[k] = None if v is None or pd.isna(v) else (v if isinstance(v, str) else float(v))
        out.append(row)
    return out


def study(cells: pd.DataFrame, cfg: Config, tc: TwinConfig, phase=None) -> dict:
    from contextlib import nullcontext

    phase = phase or (lambda _name: nullcontext())
    with phase("prepare"):
        c = cell_quantities(cells, cfg)
        c = c[c["line_id"] == MAIN_LINE].reset_index(drop=True)
        units = sorted(c["unit"].unique())
        c["unit_code"] = c["unit"].map({u: i for i, u in enumerate(units)}).astype(float)
        test = c["block_id"].isin(tc.test_blocks).to_numpy()
        dev = ~test
        y = np.log(c["vrms_g"].to_numpy())
        make = candidates(cfg, tc)
    report: dict = {
        "config": asdict(tc),
        "units": units,
        "features": [*TWIN_INPUTS, "unit_code"],
        "split": {
            "n_cells": int(len(c)),
            "n_dev": int(dev.sum()),
            "n_test": int(test.sum()),
            "test_blocks": list(tc.test_blocks),
            "test_pk_m": [[b * 1000, b * 1000 + 1000] for b in tc.test_blocks],
            "dev_blocks": sorted(int(b) for b in np.unique(c.loc[dev, "block_id"])),
        },
    }
    with phase("validation"):
        val = {k: block_cv(c, dev, dev, m) for k, m in make.items()}
        report["validation"] = {k: metrics(y[dev], p[dev]) for k, p in val.items()}
        report["situations"] = by_situation(c, dev, val)
        twins = [k for k in val if k.startswith("twin")]
        best = min(twins, key=lambda k: report["validation"][k]["mae_g"])
        report["selected"] = best
        report["selected_features"] = make[best]().names
    with phase("final_test"):
        fitted, fit_s = {}, {}
        for k, m in make.items():
            t0 = time.perf_counter()
            fitted[k] = m().fit(c[dev])
            fit_s[k] = time.perf_counter() - t0
        tst = {k: f.predict(c[test]) for k, f in fitted.items()}
        report["test"] = {k: metrics(y[test], p) for k, p in tst.items()}
        twin = fitted[best]
        t0 = time.perf_counter()
        twin.predict(c[test])
        pred_s = time.perf_counter() - t0
        report["cost"] = {
            "fit_s": {k: round(v, 3) for k, v in fit_s.items()},
            "predict_us_per_cell": round(pred_s / test.sum() * 1e6, 2),
            "model_bytes": len(pickle.dumps(twin.model)),
            "n_trees": int(twin.model.n_iter_),
        }
        report["real_vs_pred"] = {
            "validation": hist2d(y[dev], val[best][dev], tc.hist_bins),
            "test": hist2d(y[test], tst[best], tc.hist_bins),
        }
        report["errors"] = {
            "validation": error_hist(y[dev], val[best][dev]),
            "test": error_hist(y[test], tst[best]),
        }
    with phase("explain"):
        rng = np.random.default_rng(tc.seed)
        idx = np.flatnonzero(test)
        idx = rng.choice(idx, min(tc.perm_sample, len(idx)), replace=False)
        pi = permutation_importance(
            twin.model,
            features(c.iloc[idx], twin.names),
            y[idx],
            scoring="neg_mean_absolute_error",
            n_repeats=tc.perm_repeats,
            random_state=tc.seed,
        )
        report["importance"] = sorted(
            (
                {
                    "feature": n,
                    "label": FEATURE_NAMES[n],
                    "mae_log_increase": round(float(m), 4),
                    "std": round(float(sd), 4),
                }
                for n, m, sd in zip(
                    twin.names, pi.importances_mean, pi.importances_std, strict=True
                )
            ),
            key=lambda r: -r["mae_log_increase"],
        )
    with phase("anomalies"):
        every = np.ones(len(c), bool)
        ln_twin = block_cv(c, every, every, make[best])
        ln_curve = block_cv(c, every, every, make["speed_curve"])
        s_twin = score_segments(c, ln_twin, cfg)
        s_stat = score_segments(c, ln_curve, cfg)
        report["anomaly_map_fit"] = {
            "twin": metrics(y, ln_twin),
            "speed_curve": metrics(y, ln_curve),
        }
        report["comparison"] = compare(s_stat, s_twin, cfg)
        zt = zones(s_twin, cfg)
        report["zones_twin"] = [
            {
                "zone_id": int(i),
                **{k: (None if pd.isna(v) else float(v)) for k, v in r.items() if k != "type"},
                "type": r.get("type"),
            }
            for i, r in zt.iterrows()
        ]
        cols = [
            "pk_m",
            "z",
            "z_lo",
            "z_hi",
            "excess_med",
            "excess_lo",
            "excess_hi",
            "A",
            "n_units",
            "R_shock",
            "speed_med_kmh",
            "dist_to_stop_m",
            "type",
            "flagged",
            "rank",
        ]
        report["flagged_twin"] = seg_records(
            s_twin, s_twin.index[s_twin["flagged"]].sort_values(), cols
        )
        diff = s_twin[["pk_m", "z", "rank", "flagged", "dist_to_stop_m", "speed_med_kmh"]].join(
            s_stat[["z", "rank", "flagged"]].add_suffix("_stat")
        )
        diff["dz"] = diff["z"] - diff["z_stat"]
        ref = reference_mask(s_twin, cfg) & reference_mask(s_stat, cfg)
        d = diff[ref]
        report["disagreements"] = {
            "twin_higher": seg_records(
                d,
                d["dz"].nlargest(5).index,
                ["pk_m", "z", "z_stat", "dz", "dist_to_stop_m", "speed_med_kmh"],
            ),
            "stat_higher": seg_records(
                d,
                d["dz"].nsmallest(5).index,
                ["pk_m", "z", "z_stat", "dz", "dist_to_stop_m", "speed_med_kmh"],
            ),
        }
        report["profile"] = {
            "segment_id": [int(i) for i in s_twin.index],
            "pk_m": [float(v) for v in s_twin["pk_m"]],
            "z": [None if pd.isna(v) else round(float(v), 3) for v in s_twin["z"]],
            "z_stat": [None if pd.isna(v) else round(float(v), 3) for v in s_stat["z"]],
            "excess_med": [
                None if pd.isna(v) else round(float(v), 4) for v in s_twin["excess_med"]
            ],
            "n_obs": [int(v) for v in s_twin["n_obs"]],
            "flagged": [bool(v) for v in s_twin["flagged"]],
            "flagged_stat": [bool(v) for v in s_stat["flagged"]],
        }
    seg = diff.rename(columns={"z": "z_twin", "rank": "rank_twin", "flagged": "flagged_twin"})
    return {"report": report, "segments": seg, "model": twin.model}


def flat_metrics(report: dict) -> dict:
    out = {}
    for part in ("validation", "test"):
        for k, m in report[part].items():
            for name in ("mae_g", "rmse_g", "r2", "r2_log"):
                out[f"{part}.{k}.{name}"] = m[name]
    cmp = report["comparison"]
    out.update(
        {
            "compare.spearman_z": cmp["spearman_z"],
            "compare.top10_common": cmp["top10_common"],
            "compare.n_flagged_twin": len(cmp["flagged_twin"]),
            "compare.n_flagged_both": len(cmp["flagged_both"]),
            "cost.model_bytes": report["cost"]["model_bytes"],
            "cost.predict_us_per_cell": report["cost"]["predict_us_per_cell"],
        }
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pw.alstom_twin", description=__doc__.split("\n")[0]
    )
    ap.add_argument("cells", help="data/processed/cells.csv")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--no-log", action="store_true", help="do not write a tracked run")
    args = ap.parse_args(argv)
    cfg, tc = Config(), TwinConfig()
    cells = load_cells(args.cells)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hypothesis = (
        "Method B: a gradient-boosted twin of normal running (speed, acceleration, curvature, "
        "distance to stop, direction, motor) predicts Vrms on unseen track better than the speed "
        "curve alone, and its residuals flag the same critical 20 m segments as method A."
    )
    if args.no_log:
        res = study(cells, cfg, tc)
        run_dir = None
    else:
        from pw import tracking

        config = {
            **asdict(tc),
            "stats_config": asdict(cfg),
            "split": "final test = blocks "
            + str(list(tc.test_blocks))
            + "; validation and anomaly map = leave-one-1km-block-out",
        }
        with tracking.run(
            "alstom-twin", hypothesis=hypothesis, config=config, data_paths=[args.cells]
        ) as r:
            res = study(cells, cfg, tc, phase=r.phase)
            r.log_metrics(flat_metrics(res["report"]))
            run_dir = Path(r.dir)
            art = run_dir / "artifacts"
            art.mkdir(parents=True, exist_ok=True)
            (art / "twin.json").write_text(json.dumps(res["report"], indent=1, default=str))
            (art / "twin_model.pkl").write_bytes(pickle.dumps(res["model"]))
    res["segments"].to_csv(out / "segments_twin.csv", float_format="%.6g")
    print(json.dumps(flat_metrics(res["report"]), indent=1))
    print("tables:", out, "| run:", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
