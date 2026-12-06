"""« Rejouer la nuit » : the live demo shown to the jury, one self-contained HTML page.

    uv run python -m pw.alstom_demo \
        --stats experiments/runs/<stats_run> --twin experiments/runs/<twin_run> \
        [--cells data/processed/cells.csv] --out presentation/demo.html

One pass replays along the line: measured Vrms, the Vrms the digital twin expects, and the excess
E = measured / expected, next to the four zones of the statistical study. Clicking a zone opens its
evidence card. The twin's expected levels are recomputed exactly as in the twin run (same model,
same settings, leave-one-1km-block-out), so a place is never judged by a model fitted on it; the
fit metrics are checked against the run before anything is written.

Aggregates only: one value per 20 m cell x pass x motor, positions as PK, time relative to the
start of the pass. No raw rows, no coordinates, no absolute dates. Every number shown comes from
the runs or from the cells they used. No network, no dependency, nothing uploaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pw.alstom_prep import load_cells
from pw.alstom_stats import MAD_TO_SIGMA, MAIN_LINE, Config, _mad, cell_quantities, reference_mask
from pw.alstom_stats_report import MARK, run_summary
from pw.alstom_stats_report import TEMPLATE as STATS_TEMPLATE
from pw.alstom_twin import TwinConfig, block_cv, candidates, metrics

TEMPLATE = Path(__file__).with_name("alstom_demo.html")
PARITY_TOL = 1e-3  # relative gap allowed between the recomputed and the logged fit metrics


def _between(text: str, start: str, end: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"statistical template must hold {start} and {end} once")
    return text[text.index(start) + len(start) : text.index(end)]


def twin_expected(cells: pd.DataFrame, twin: dict, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """The cells the twin judged, each with the twin's out-of-block expected ln Vrms, the
    threshold on E that the twin's segment scoring implies, and the parity with the run."""
    tc = TwinConfig(**{k: v for k, v in twin.get("config", {}).items() if k != "test_blocks"})
    c = cell_quantities(cells, cfg)
    c = c[c["line_id"] == MAIN_LINE].reset_index(drop=True)
    units = sorted(c["unit"].unique())
    c["unit_code"] = c["unit"].map({u: i for i, u in enumerate(units)}).astype(float)
    every = np.ones(len(c), bool)
    ln_hat = block_cv(c, every, every, candidates(cfg, tc)[twin["selected"]])
    c["ln_twin"] = ln_hat
    y = np.log(c["vrms_g"].to_numpy())
    got = metrics(y, ln_hat)
    want = (twin.get("anomaly_map_fit") or {}).get("twin") or {}
    gaps = {
        k: abs(got[k] - want[k]) / max(abs(want[k]), 1e-12)
        for k in ("mae_g", "rmse_g", "r2")
        if k in want and k in got
    }
    # the twin's segment score, light path: z = (median r - line median) / (1.4826 MAD)
    r = y - ln_hat
    s = (
        c.assign(r=r)[np.isfinite(r)]
        .groupby("segment_id")
        .agg(line_id=("line_id", "first"), n_obs=("r", "size"), r_med=("r", "median"))
    )
    ref = s.loc[reference_mask(s, cfg), "r_med"].to_numpy()
    med, sig = float(np.median(ref)), float(MAD_TO_SIGMA * _mad(ref))
    thr = {
        "z_star": cfg.z_star,
        "line_median_r": med,
        "line_sigma_r": sig,
        "e_star": float(np.exp(med + cfg.z_star * sig)),
    }
    parity = {
        "recomputed": got,
        "logged": want,
        "max_rel_gap": max(gaps.values()) if gaps else None,
        "ok": bool(gaps) and max(gaps.values()) <= PARITY_TOL,
    }
    return c, {"threshold": thr, "parity": parity, "units": units}


KEY = ["dataset", "pass_id", "sensor", "segment_id"]


def pass_clock(cells: pd.DataFrame) -> pd.DataFrame:
    """Seconds since the start of the pass at the middle of each main-line cell: the time spent in
    each cell (``dt_s``, kept for invalid cells too) summed in the direction of travel. The stored
    ``t_start`` is too coarse for this (six significant digits)."""
    m = cells[cells["line_id"] == MAIN_LINE]
    m = m.assign(order=m["pk_m"] * m["direction"]).sort_values([*KEY[:3], "order"])
    dt = m["dt_s"].fillna(0.0)
    end = dt.groupby([m[k] for k in KEY[:3]]).cumsum()
    return m[KEY].assign(t_rel=(end - dt / 2).to_numpy())


def traces(c: pd.DataFrame, cells: pd.DataFrame) -> list[dict]:
    """One trace per pass x motor, columnar and rounded: PK (m), time since the start of the pass
    (s), speed (km/h x 10), measured and expected Vrms (1e-4 g)."""
    c = c.merge(pass_clock(cells), on=KEY, how="left", validate="one_to_one")
    c = c[np.isfinite(c["t_rel"])].assign(t_rel=lambda q: q["t_rel"].round().astype(int))
    out = []
    for (d, p, u), q in c.groupby(["dataset", "pass_id", "unit"], sort=True):
        q = q[np.isfinite(q["ln_twin"])].sort_values("t_rel")
        if len(q) < 2:
            continue
        out.append(
            {
                "d": int(d),
                "p": int(p),
                "u": str(u),
                "dir": int(q["direction"].iloc[0]),
                "pk": q["pk_m"].round().astype(int).tolist(),
                "t": q["t_rel"].tolist(),
                "v": (q["speed_kmh"] * 10).round().astype(int).tolist(),
                "y": (q["vrms_g"] * 1e4).round().astype(int).tolist(),
                "h": (np.exp(q["ln_twin"]) * 1e4).round().astype(int).tolist(),
            }
        )
    return out


def render(payload: dict) -> str:
    base = STATS_TEMPLATE.read_text(encoding="utf-8")
    page = TEMPLATE.read_text(encoding="utf-8")
    for mark in ("/*__STYLE__*/", "//__SHARED__", MARK):
        if page.count(mark) != 1:
            raise ValueError(f"{TEMPLATE.name} must hold {mark} once")
    page = page.replace(
        "/*__STYLE__*/", _between(base, "/*__STYLE_BEGIN__*/", "/*__STYLE_END__*/")
    ).replace("//__SHARED__", _between(base, "//__SHARED_BEGIN__", "//__SHARED_END__"))
    data = json.dumps(payload, separators=(",", ":"), default=str).replace("</", "<\\/")
    return page.replace(MARK, data)


def build(
    stats: dict,
    stats_run: dict,
    twin: dict,
    twin_run: dict,
    cells: pd.DataFrame,
    cfg: Config | None = None,
) -> dict:
    c, extra = twin_expected(cells, twin, cfg or Config())
    return {
        "report": stats,
        "run": stats_run,
        "twin_run": twin_run,
        "twin": {
            k: twin.get(k)
            for k in ("selected", "selected_features", "flagged_twin", "comparison", "cost", "test")
        },
        "demo": {**extra, "traces": traces(c, cells)},
    }


def write_demo(
    stats_dir: str | Path, twin_dir: str | Path, cells_csv: str | Path, out: str | Path
) -> tuple[Path, dict]:
    stats_dir, twin_dir, out = Path(stats_dir), Path(twin_dir), Path(out)
    payload = build(
        json.loads((stats_dir / "artifacts" / "stats.json").read_text()),
        run_summary(json.loads((stats_dir / "run.json").read_text())),
        json.loads((twin_dir / "artifacts" / "twin.json").read_text()),
        run_summary(json.loads((twin_dir / "run.json").read_text())),
        load_cells(cells_csv),
    )
    if not payload["demo"]["parity"]["ok"]:
        raise RuntimeError(f"twin parity failed: {payload['demo']['parity']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(payload), encoding="utf-8")
    return out, payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pw.alstom_demo", description=__doc__.split("\n")[0]
    )
    ap.add_argument("--stats", required=True, help="experiments/runs/<id> of a pw.alstom_stats run")
    ap.add_argument("--twin", required=True, help="experiments/runs/<id> of a pw.alstom_twin run")
    ap.add_argument("--cells", default="data/processed/cells.csv", help="cells used by both runs")
    ap.add_argument("--out", default="presentation/demo.html")
    args = ap.parse_args(argv)
    out, payload = write_demo(args.stats, args.twin, args.cells, args.out)
    d = payload["demo"]
    print("written:", out, f"({out.stat().st_size / 1e6:.2f} MB)")
    print("traces:", len(d["traces"]), "| parity max rel gap:", d["parity"]["max_rel_gap"])
    print("E threshold:", round(d["threshold"]["e_star"], 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
