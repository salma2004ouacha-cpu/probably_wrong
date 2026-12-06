"""Business presentation of the statistical study, as one self-contained HTML file.

    uv run python -m pw.alstom_stats_report experiments/runs/<run_id> \
        --out presentation/analyse-statistique.html

The page is a template (``alstom_stats_report.html``) plus the run's own ``stats.json`` and the
resources of ``run.json``. Every number shown is read from that payload in the browser, so the
page cannot drift from the tracked run. No network, no dependency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("alstom_stats_report.html")
MARK = "/*__DATA__*/null"


def run_summary(run_json: dict) -> dict:
    """What the page needs from ``run.json``: identity and cost."""
    res = run_json.get("resources", {})
    energy = res.get("energy", {})
    return {
        "run_id": run_json.get("run_id", "unlogged"),
        "started_at": run_json.get("started_at"),
        "wall_s": res.get("wall_s"),
        "cpu_s": res.get("cpu_s"),
        "peak_rss_mb": res.get("peak_rss_mb"),
        "energy_kwh": energy.get("energy_kwh"),
        "energy_method": energy.get("method"),
        "energy_measured": energy.get("measured"),
    }


def render(report: dict, run: dict) -> str:
    """The HTML page for one study. ``report`` is ``analyse(...)["report"]``."""
    payload = json.dumps({"report": report, "run": run}, separators=(",", ":"), default=str)
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(MARK) != 1:
        raise ValueError("template must hold exactly one data marker")
    return template.replace(MARK, payload.replace("</", "<\\/"))


def write_report(run_dir: str | Path, out: str | Path) -> Path:
    """Build the page from a tracked run directory (``run.json`` + ``artifacts/stats.json``)."""
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "artifacts" / "stats.json").read_text())
    run = run_summary(json.loads((run_dir / "run.json").read_text()))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(report, run), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pw.alstom_stats_report", description=__doc__.split("\n")[0]
    )
    ap.add_argument("run_dir", help="experiments/runs/<run_id> of a pw.alstom_stats run")
    ap.add_argument("--out", default="presentation/analyse-statistique.html")
    args = ap.parse_args(argv)
    print("written:", write_report(args.run_dir, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
