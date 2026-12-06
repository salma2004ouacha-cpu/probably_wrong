"""OSI licence audit for installed Python distributions (rule R7).

A project is not prize-eligible if its code depends on a licence that is not
OSI-approved. This module checks every installed distribution (or only the
runtime closure from uv.lock) against the SPDX list of OSI-approved IDs
shipped in ``osi_approved.txt``.

Evidence order per distribution:
1. ``License-Expression`` (PEP 639, SPDX) - evaluated exactly (AND / OR / WITH).
2. ``License :: OSI Approved :: ...`` trove classifiers - the author's own claim.
3. ``License`` free-text field - accepted only if it is exactly an OSI SPDX ID.
Anything else needs a human decision recorded in ``licenses/reviewed.toml``.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from fnmatch import fnmatch
from importlib import metadata, resources
from pathlib import Path

OK = "ok"
ACCEPTED = "accepted"  # human-reviewed exception
REVIEW = "review"  # cannot prove OSI approval; needs a decision
REJECTED = "rejected"  # human-reviewed: must be removed


def load_osi_ids() -> dict[str, str]:
    """Lower-cased SPDX id -> canonical id, for OSI-approved licences."""
    text = resources.files("pw").joinpath("osi_approved.txt").read_text()
    ids = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    return {i.lower(): i for i in ids}


# ---------------------------------------------------------------- SPDX parsing

_TOKEN = re.compile(r"\s*(\(|\)|[A-Za-z0-9.\-+:]+)")


def _tokenize(expr: str) -> list[str]:
    pos, out = 0, []
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m:
            raise ValueError(f"cannot parse SPDX expression near {expr[pos:]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


def evaluate_spdx(expr: str, osi: dict[str, str]) -> tuple[bool, list[str]]:
    """Return (all requirements met, licence ids that are not OSI-approved).

    ``A OR B`` passes if either side passes; ``A AND B`` needs both; for
    ``A WITH exception`` only ``A`` is checked (exceptions only add permissions).
    """
    tokens = _tokenize(expr)
    i = 0

    def peek() -> str | None:
        return tokens[i] if i < len(tokens) else None

    def take() -> str:
        nonlocal i
        if i >= len(tokens):
            raise ValueError(f"unexpected end of SPDX expression {expr!r}")
        tok = tokens[i]
        i += 1
        return tok

    def factor() -> tuple[bool, list[str]]:
        tok = take()
        if tok == "(":
            res = disjunction()
            if take() != ")":
                raise ValueError(f"unbalanced parentheses in {expr!r}")
            return res
        if (peek() or "").upper() == "WITH":
            take()
            take()  # exception id
        ok = tok.lower() in osi
        return ok, [] if ok else [tok]

    def conjunction() -> tuple[bool, list[str]]:
        ok, bad = factor()
        while (peek() or "").upper() == "AND":
            take()
            ok2, bad2 = factor()
            ok, bad = ok and ok2, bad + bad2
        return ok, bad

    def disjunction() -> tuple[bool, list[str]]:
        ok, bad = conjunction()
        while (peek() or "").upper() == "OR":
            take()
            ok2, bad2 = conjunction()
            ok = ok or ok2
            bad = [] if ok else bad + bad2
        return ok, bad

    result = disjunction()
    if i != len(tokens):
        raise ValueError(f"trailing tokens in SPDX expression {expr!r}")
    return result


# -------------------------------------------------------------------- auditing


@dataclass
class Finding:
    name: str
    version: str
    declared: str
    evidence: str  # license-expression | classifier | license-field | none
    status: str
    detail: str = ""
    review: dict = field(default_factory=dict)


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def load_reviews(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return tomllib.loads(path.read_text()).get("package", [])


def _match_review(name: str, version: str, reviews: list[dict]) -> dict | None:
    for r in reviews:
        if _norm(r["name"]) == _norm(name) and fnmatch(version, str(r.get("version", "*"))):
            return r
    return None


def classify(dist: metadata.Distribution, osi: dict[str, str]) -> Finding:
    md = dist.metadata
    name, version = md["Name"], dist.version
    expr = md.get("License-Expression")
    if expr:
        try:
            ok, bad = evaluate_spdx(expr, osi)
        except ValueError as exc:
            return Finding(name, version, expr, "license-expression", REVIEW, str(exc))
        detail = "" if ok else "not OSI-approved: " + ", ".join(sorted(set(bad)))
        return Finding(name, version, expr, "license-expression", OK if ok else REVIEW, detail)

    classifiers = [c for c in (md.get_all("Classifier") or []) if c.startswith("License ::")]
    osi_cls = [c for c in classifiers if c.startswith("License :: OSI Approved")]
    if osi_cls:
        declared = "; ".join(c.split(" :: ", 2)[-1] for c in osi_cls)
        return Finding(name, version, declared, "classifier", OK)

    lic = (md.get("License") or "").strip()
    if lic and "\n" not in lic and lic.lower() in osi:
        return Finding(name, version, lic, "license-field", OK)
    declared = lic.splitlines()[0][:80] if lic else "; ".join(classifiers) or "(none)"
    return Finding(name, version, declared, "none", REVIEW, "no machine-checkable OSI licence")


def runtime_closure(project_root: Path, extras: list[str]) -> set[str] | None:
    """Normalised names of runtime (non-dev) packages according to uv.lock."""
    cmd = ["uv", "export", "--frozen", "--no-dev", "--no-hashes", "--no-emit-project"]
    for extra in extras:
        cmd += ["--extra", extra]
    try:
        out = subprocess.run(
            cmd, cwd=project_root, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    names = set()
    for line in out.splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "-")):
            names.add(_norm(re.split(r"[=<>;\[ ]", line, maxsplit=1)[0]))
    return names


def audit(only: set[str] | None, reviews_path: Path) -> list[Finding]:
    osi = load_osi_ids()
    reviews = load_reviews(reviews_path)
    seen: dict[str, Finding] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name or (only is not None and _norm(name) not in only):
            continue
        if _norm(name) == "probably-wrong":
            continue
        f = classify(dist, osi)
        if f.status == REVIEW and (r := _match_review(f.name, f.version, reviews)):
            f.review = r
            f.status = REJECTED if r.get("decision") == "reject" else ACCEPTED
        seen[_norm(name)] = f
    return sorted(seen.values(), key=lambda f: _norm(f.name))


def render_report(findings: list[Finding], scope: str) -> str:
    counts = {s: sum(f.status == s for f in findings) for s in (OK, ACCEPTED, REVIEW, REJECTED)}
    lines = [
        "# Dependency licence report (rule R7)",
        "",
        f"Generated by `pw licenses` - scope: **{scope}** - {len(findings)} distributions.",
        "Do not edit by hand; regenerate with `make licenses`.",
        "",
        f"ok {counts[OK]} · accepted after review {counts[ACCEPTED]} · "
        f"**needs review {counts[REVIEW]}** · rejected {counts[REJECTED]}",
        "",
        "Statuses: *ok* = metadata proves an OSI-approved licence; *accepted* = human decision "
        "in `licenses/reviewed.toml`; *review* = undecided, blocks `--strict`.",
        "",
        "Limits: Python packages only. The Docker base image (Debian packages, CPython) and "
        "any model weights or non-Python tools must be checked separately.",
        "",
        "| Package | Version | Declared licence | Evidence | Status | Note |",
        "|---|---|---|---|---|---|",
    ]
    for f in findings:
        note = f.detail
        if f.review:
            note = f"{f.review.get('decision')}: {f.review.get('rationale', '')}".strip()
        declared = f.declared.replace("|", "\\|")
        lines.append(
            f"| {f.name} | {f.version} | {declared} | {f.evidence} | {f.status} | {note} |"
        )
    return "\n".join(lines) + "\n"
