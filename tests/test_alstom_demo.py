"""« Rejouer la nuit » on synthetic cells: the twin's expected levels are recomputed exactly as in
the twin run, the page carries aggregates only, and it needs no network."""

import json

import numpy as np
import pytest

from pw.alstom_demo import build, render
from pw.alstom_stats import analyse
from pw.alstom_twin import TwinConfig, study
from test_alstom_stats import CFG, synthetic_cells

TC = TwinConfig(test_blocks=(2,), perm_sample=2000, perm_repeats=2, max_iter=60)


@pytest.fixture(scope="module")
def payload():
    cells = synthetic_cells()
    twin = study(cells, CFG, TC)["report"]
    stats = analyse(cells, CFG)["report"]
    return build(stats, {"run_id": "s1"}, twin, {"run_id": "t1"}, cells, CFG)


def test_twin_expected_matches_the_logged_run(payload):
    par = payload["demo"]["parity"]
    assert par["ok"], par
    assert par["max_rel_gap"] < 1e-9


def test_threshold_is_the_twin_segment_rule(payload):
    thr = payload["demo"]["threshold"]
    assert thr["z_star"] == CFG.z_star
    assert thr["e_star"] == pytest.approx(
        np.exp(thr["line_median_r"] + CFG.z_star * thr["line_sigma_r"])
    )


def test_traces_hold_aggregates_only(payload):
    tr = payload["demo"]["traces"]
    assert tr
    for t in tr:
        assert set(t) == {"d", "p", "u", "dir", "pk", "t", "v", "y", "h"}
        n = len(t["pk"])
        assert n == len(t["t"]) == len(t["v"]) == len(t["y"]) == len(t["h"]) >= 2
        assert all(b >= a for a, b in zip(t["t"], t["t"][1:], strict=False))
        assert min(t["y"]) > 0 and min(t["h"]) > 0
    text = json.dumps(payload["demo"]).lower()
    for word in ("lat", "lon", "gps"):
        assert f'"{word}' not in text


def test_page_is_self_contained(payload):
    html = render(payload)
    for mark in ("/*__DATA__*/", "//__SHARED__", "/*__STYLE__*/"):
        assert mark not in html
    assert "<script src" not in html and "<link" not in html
    assert "https://" not in html
