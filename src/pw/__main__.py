"""Command-line entry point: ``python -m pw <command>`` (or ``pw <command>``).

Commands
    smoke      end-to-end harness check on synthetic data (tracker, phases, energy)
    idle       meter idle power as the baseline for energy reporting (criterion 9)
    licenses   OSI licence audit of dependencies (rule R7)
    env        print the environment fingerprint recorded with every run
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from pw import licenses as lic
from pw.energy import make_meter
from pw.tracking import environment, project_root, run, seed_everything


def cmd_smoke(args: argparse.Namespace) -> int:
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error

    root = project_root() if args.log else Path(tempfile.mkdtemp(prefix="pw-smoke-"))
    seed_everything(0)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20_000, 20))
    y = X @ rng.normal(size=20) + rng.normal(scale=0.1, size=20_000)
    with run(
        "harness-smoke",
        hypothesis="Harness check on synthetic data: tracker, phases and energy meter work "
        "end to end. Not a model result.",
        config={"seed": 0, "n": 20_000, "d": 20, "model": "Ridge", "split": "first 80% / last 20%"},
        energy=args.energy,
        root=root,
    ) as r:
        cut = 16_000
        with r.phase("train"):
            model = Ridge(alpha=1.0).fit(X[:cut], y[:cut])
        with r.phase("infer"):
            pred = model.predict(X[cut:])
        r.log_metric("rmse", float(mean_squared_error(y[cut:], pred) ** 0.5))
    rec = json.loads((r.dir / "run.json").read_text())
    res = rec["resources"]
    print(f"run {rec['run_id']}: status {rec['status']}, rmse {rec['metrics']['rmse']:.4f}")
    print(f"wall {res['wall_s']} s, cpu {res['cpu_s']} s, peak RSS {res['peak_rss_mb']} MB")
    print(f"energy: {json.dumps(res['energy'], default=str)}")
    print(f"written: {r.dir / 'run.json'}")
    return 0 if rec["status"] == "ok" else 1


def cmd_idle(args: argparse.Namespace) -> int:
    """Meter an idle period so later runs can report energy above the idle baseline."""
    import time

    root = project_root() if args.log else Path(tempfile.mkdtemp(prefix="pw-idle-"))
    with (
        run(
            "idle-baseline",
            hypothesis=f"Idle power of this machine over {args.seconds} s, used as the baseline "
            "subtracted from experiment energy (criterion 9).",
            config={"seconds": args.seconds, "split": "n/a"},
            energy=args.energy,
            root=root,
        ) as r,
        r.phase("idle"),
    ):
        time.sleep(args.seconds)
    rec = json.loads((r.dir / "run.json").read_text())
    e = rec["resources"]["energy"]
    if e.get("energy_kwh") is not None:
        watts = e["energy_kwh"] * 3.6e6 / args.seconds
        kind = "measured" if e.get("measured") else "ESTIMATED"
        print(
            f"idle: {e['energy_kwh'] * 1000:.4g} Wh over {args.seconds} s = {watts:.3g} W ({kind})"
        )
    else:
        print(f"idle: energy not metered ({e.get('method')})")
    print(f"written: {r.dir / 'run.json'}")
    return 0


def cmd_licenses(args: argparse.Namespace) -> int:
    root = project_root()
    only = None
    scope = "all installed distributions"
    if args.scope == "runtime":
        only = lic.runtime_closure(root, args.extra)
        if only is None:
            print("uv export failed; falling back to all installed distributions", file=sys.stderr)
            scope = "all installed distributions (runtime closure unavailable)"
        else:
            scope = "runtime closure from uv.lock" + (
                f" with extras {', '.join(args.extra)}" if args.extra else ""
            )
    findings = lic.audit(only, root / "licenses" / "reviewed.toml")
    report = lic.render_report(findings, scope)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report)
        print(f"wrote {out}")
    blocking = [f for f in findings if f.status in (lic.REVIEW, lic.REJECTED)]
    for f in blocking:
        print(f"  {f.status:8} {f.name} {f.version}: {f.declared} ({f.detail or f.evidence})")
    print(f"{len(findings)} distributions, {len(blocking)} need a decision")
    return 1 if (args.strict and blocking) else 0


def cmd_env(args: argparse.Namespace) -> int:
    info = environment(project_root())
    info["energy_backend"] = make_meter(args.energy).name
    print(json.dumps(info, indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pw", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("smoke", help="end-to-end harness check on synthetic data")
    s.add_argument("--energy", default=None, help="none | codecarbon | auto (default: PW_ENERGY)")
    s.add_argument("--log", action="store_true", help="write to experiments/ instead of a temp dir")
    s.set_defaults(func=cmd_smoke)

    ip = sub.add_parser("idle", help="meter idle power (baseline for criterion 9)")
    ip.add_argument("--seconds", type=int, default=30)
    ip.add_argument("--energy", default=None)
    ip.add_argument(
        "--log", action="store_true", help="write to experiments/ instead of a temp dir"
    )
    ip.set_defaults(func=cmd_idle)

    lp = sub.add_parser("licenses", help="OSI licence audit (rule R7)")
    lp.add_argument("--scope", choices=["runtime", "all"], default="runtime")
    lp.add_argument("--extra", action="append", default=[], help="include an optional extra")
    lp.add_argument("--out", default=None, help="write a Markdown report here")
    lp.add_argument("--strict", action="store_true", help="exit 1 if anything needs a decision")
    lp.set_defaults(func=cmd_licenses)

    e = sub.add_parser("env", help="print the environment fingerprint")
    e.add_argument("--energy", default=None)
    e.set_defaults(func=cmd_env)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
