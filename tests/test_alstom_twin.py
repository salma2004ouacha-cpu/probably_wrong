"""Digital twin (method B) on synthetic cells: it must not learn the place it judges, it must find
the planted defect, and its splits must keep the final-test track out of model choice."""

import numpy as np
import pytest

from pw.alstom_stats import cell_quantities
from pw.alstom_twin import CONDITIONS, Twin, TwinConfig, block_cv, metrics, study
from test_alstom_stats import CFG, DEFECT, synthetic_cells

TC = TwinConfig(test_blocks=(2,), perm_sample=2000, perm_repeats=2, max_iter=60)


@pytest.fixture(scope="module")
def twin_study():
    return study(synthetic_cells(), CFG, TC)


def test_twin_finds_the_planted_defect(twin_study):
    rep = twin_study["report"]
    assert rep["comparison"]["flagged_twin"] == [DEFECT]
    assert DEFECT in rep["comparison"]["flagged_stats"]


def test_final_test_track_stays_out_of_model_choice(twin_study):
    rep = twin_study["report"]
    assert rep["split"]["dev_blocks"] == [0, 1]
    assert rep["validation"][rep["selected"]]["n"] == rep["split"]["n_dev"]
    assert rep["test"][rep["selected"]]["n"] == rep["split"]["n_test"]
    assert rep["selected"].startswith("twin")


def test_twin_never_learns_the_block_it_judges():
    """Making a whole block five times louder must leave its out-of-block predictions unchanged."""
    out = []
    for gain in (1.0, 5.0):
        c = cell_quantities(synthetic_cells(block_gain=(1, gain)), CFG)
        c["unit_code"] = c["unit"].astype("category").cat.codes.astype(float)
        every = np.ones(len(c), bool)
        out.append(block_cv(c, every, every, lambda: Twin(TC, CONDITIONS)))
    inside = (c["block_id"] == 1).to_numpy()
    np.testing.assert_allclose(out[0][inside], out[1][inside])


def test_metrics_are_in_the_unit_of_the_target():
    y = np.log(np.array([0.1, 0.2, 0.4]))
    m = metrics(y, y + np.log(1.1))
    assert m["mae_g"] == pytest.approx(np.mean([0.01, 0.02, 0.04]), rel=1e-3)
    assert m["r2"] < 1


def test_pitch_page_embeds_both_runs_and_shared_charts(twin_study):
    from pw.alstom_pitch import render
    from pw.alstom_stats import analyse
    from test_alstom_stats import synthetic_cells as cells

    stats = analyse(cells(), CFG)["report"]
    html = render(stats, {"run_id": "s1"}, twin_study["report"], {"run_id": "t1"})
    for mark in ("/*__DATA__*/", "//__SHARED__", "/*__STYLE__*/"):
        assert mark not in html
    assert "function profile(" in html and "function expChart(" in html
    for chart in ("rowBars", "spark", "speedCurves", "zScatter", "drelMap"):
        assert f"function {chart}(" in html
    assert '"run_id":"s1"' in html and '"run_id":"t1"' in html and '"prep":{}' in html
    assert "https://" not in html


def test_prep_summary_keeps_one_line_per_raw_file_and_the_totals():
    from pw.alstom_pitch import prep_summary

    run = {
        "run_id": "p1",
        "resources": {"wall_s": 2.0},
        "config": {"seg_m": 20.0, "cutoff_hz": 1.0, "min_speed_kmh": 20.0, "jump_m": 50.0},
        "metrics": {
            "rows_total": 30,
            "cells": 12,
            "cells_valid": 10,
            "D1.passes": 2,
            "D1.T2-M1-B1-TM2.rows": 10,
            "D1.T2-M1-B1-TM2.clock.holes": 3,
            "D1.T2-M1-B1-TM2.clock.ticks": 100,
            "D1.T2-M1-B1-TM2.gps.ticks_any_defect": 4,
            "D2.T1-DM2-B1-TM1.rows": 20,
        },
    }
    s = prep_summary(run)
    assert [q["key"] for q in s["files"]] == ["D1.T2-M1-B1-TM2", "D2.T1-DM2-B1-TM1"]
    assert s["files"][0]["dataset"] == 1 and s["files"][0]["clock_holes"] == 3
    assert s["rows_total"] == 30 and s["cells_valid"] == 10
    assert s["datasets"] == {
        "1": {"passes": 2, "cells_valid": None, "pk_from_m": None, "pk_to_m": None}
    }
    assert s["config"] == {
        "seg_m": 20.0,
        "cutoff_hz": 1.0,
        "alt_cutoffs_hz": None,
        "min_speed_kmh": 20.0,
    }


def test_ai_study_deck_embeds_both_runs_and_every_chart(twin_study):
    from pw.alstom_pitch import TWIN_TEMPLATE, render
    from pw.alstom_stats import analyse
    from test_alstom_stats import synthetic_cells as cells

    stats = analyse(cells(), CFG)["report"]
    html = render(stats, {"run_id": "s1"}, twin_study["report"], {"run_id": "t1"}, TWIN_TEMPLATE)
    marks = ("/*__DATA__*/", "//__SHARED__", "/*__STYLE__*/", "//__PITCH__", "__PITCH_STYLE__")
    for mark in marks:
        assert mark not in html
    charts = ("profile", "splitStrip", "heat2d", "dotPlot")
    for fn in (f"function {name}(" for name in charts):
        assert fn in html
    assert '"run_id":"t1"' in html and "https://" not in html
