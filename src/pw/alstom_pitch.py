"""The 10-minute jury deck: statistical method (A) and digital twin (B), one self-contained page.

    uv run python -m pw.alstom_pitch \
        --stats experiments/runs/<stats_run> --twin experiments/runs/<twin_run> \
        --out presentation/soutenance.html

``--deck twin --out presentation/analyse-ia.html`` writes the detailed AI study instead
(``alstom_twin_report.html``). Style and chart code come from the statistical deck
(``alstom_stats_report.html``) and the jury deck, so all decks draw the same figures the
same way. Every number is read from the two runs' artifacts. Press N for speaker notes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pw.alstom_stats_report import MARK, run_summary
from pw.alstom_stats_report import TEMPLATE as STATS_TEMPLATE

TEMPLATE = Path(__file__).with_name("alstom_pitch.html")
TWIN_TEMPLATE = Path(__file__).with_name("alstom_twin_report.html")


def _between(text: str, start: str, end: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"statistical template must hold {start} and {end} once")
    return text[text.index(start) + len(start) : text.index(end)]


def prep_summary(run: dict) -> dict:
    """What the data pages need from a ``pw.alstom_prep`` run: one line per raw file (rows,
    clock holes, GPS defects) and the totals. Every value is a metric of that run."""
    m = run.get("metrics", {})
    keys = sorted({k.rsplit(".rows", 1)[0] for k in m if k.endswith(".rows")})
    files = [
        {
            "key": k,
            "dataset": int(k[1]),
            "rows": m.get(f"{k}.rows"),
            "recorded_min": m.get(f"{k}.recorded_min"),
            "clock_holes": m.get(f"{k}.clock.holes"),
            "gps_defect_ticks": m.get(f"{k}.gps.ticks_any_defect"),
            "gps_ticks": m.get(f"{k}.clock.ticks"),
        }
        for k in keys
    ]
    cfg = run.get("config", {})
    return {
        "run_id": run.get("run_id"),
        "wall_s": (run.get("resources") or {}).get("wall_s"),
        "energy_kwh": ((run.get("resources") or {}).get("energy") or {}).get("energy_kwh"),
        "rows_total": m.get("rows_total"),
        "cells": m.get("cells"),
        "cells_valid": m.get("cells_valid"),
        "files": files,
        "datasets": {
            d: {
                "passes": m.get(f"D{d}.passes"),
                "cells_valid": m.get(f"D{d}.cells_valid"),
                "pk_from_m": m.get(f"D{d}.main_pk_from_m"),
                "pk_to_m": m.get(f"D{d}.main_pk_to_m"),
            }
            for d in ("1", "2")
            if f"D{d}.passes" in m
        },
        "config": {
            k: cfg.get(k) for k in ("seg_m", "cutoff_hz", "alt_cutoffs_hz", "min_speed_kmh")
        },
    }


def render(
    stats: dict,
    stats_run: dict,
    twin: dict,
    twin_run: dict,
    template: Path = TEMPLATE,
    prep: dict | None = None,
) -> str:
    """Fill ``template`` with both runs. Any template may also pull the jury deck's own style and
    charts through ``/*__PITCH_STYLE__*/`` and ``//__PITCH__``."""
    base = STATS_TEMPLATE.read_text(encoding="utf-8")
    pitch = TEMPLATE.read_text(encoding="utf-8")
    page = template.read_text(encoding="utf-8")
    for mark in ("/*__STYLE__*/", "//__SHARED__", MARK):
        if page.count(mark) != 1:
            raise ValueError(f"{template.name} must hold {mark} once")
    parts = {
        "/*__STYLE__*/": _between(base, "/*__STYLE_BEGIN__*/", "/*__STYLE_END__*/"),
        "//__SHARED__": _between(base, "//__SHARED_BEGIN__", "//__SHARED_END__"),
        "/*__PITCH_STYLE__*/": _between(
            pitch, "/*__PITCH_STYLE_BEGIN__*/", "/*__PITCH_STYLE_END__*/"
        ),
        "//__PITCH__": _between(pitch, "//__PITCH_BEGIN__", "//__PITCH_END__"),
    }
    for mark, text in parts.items():
        if page.count(mark) > 1:
            raise ValueError(f"{template.name} holds {mark} more than once")
        page = page.replace(mark, text)
    payload = {
        "report": stats,
        "run": stats_run,
        "twin": twin,
        "twin_run": twin_run,
        "prep": prep or {},
    }
    data = json.dumps(payload, separators=(",", ":"), default=str).replace("</", "<\\/")
    return page.replace(MARK, data)


def write_pitch(
    stats_dir: str | Path,
    twin_dir: str | Path,
    out: str | Path,
    template: Path = TEMPLATE,
    prep_dir: str | Path | None = None,
) -> Path:
    stats_dir, twin_dir, out = Path(stats_dir), Path(twin_dir), Path(out)
    prep = None
    if prep_dir:
        prep = prep_summary(json.loads((Path(prep_dir) / "run.json").read_text()))
    html = render(
        json.loads((stats_dir / "artifacts" / "stats.json").read_text()),
        run_summary(json.loads((stats_dir / "run.json").read_text())),
        json.loads((twin_dir / "artifacts" / "twin.json").read_text()),
        run_summary(json.loads((twin_dir / "run.json").read_text())),
        template,
        prep,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pw.alstom_pitch", description=__doc__.split("\n")[0]
    )
    ap.add_argument("--stats", required=True, help="experiments/runs/<id> of a pw.alstom_stats run")
    ap.add_argument("--twin", required=True, help="experiments/runs/<id> of a pw.alstom_twin run")
    ap.add_argument("--prep", help="experiments/runs/<id> of a pw.alstom_prep run (data pages)")
    ap.add_argument("--out", default="presentation/soutenance.html")
    ap.add_argument(
        "--deck",
        choices=("pitch", "twin"),
        default="pitch",
        help="pitch: the 10-minute jury deck; twin: the detailed AI study deck",
    )
    args = ap.parse_args(argv)
    template = TWIN_TEMPLATE if args.deck == "twin" else TEMPLATE
    print("written:", write_pitch(args.stats, args.twin, args.out, template, args.prep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
