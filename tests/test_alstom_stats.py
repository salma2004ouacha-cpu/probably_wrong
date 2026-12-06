"""Statistical study on a synthetic table of cells: a planted defect must come out first, a
segment that is only fast must not be flagged, nothing learned in a block may judge that block,
and the bootstrap is reproducible. No challenge data is needed."""

import numpy as np
import pandas as pd
import pytest

from pw.alstom_prep import CELL_COLUMNS
from pw.alstom_stats import (
    Config,
    analyse,
    cell_quantities,
    main,
    top,
)

SENSORS = {"B1-TM1": 0.10, "B1-TM2": 0.12, "B2-TM1": 0.25, "B2-TM2": 0.20}  # level at 60 km/h, g
DEFECT, SHOCK = 100, 20  # segments with a planted sustained excess / a planted recurrent shock
FAST = [*range(40, 60), *range(120, 135)]  # 85 km/h, two stretches in different 1 km blocks
CFG = Config(n_boot=200, cells_per_bin=60)


def synthetic_cells(seed=0, n_seg=150, n_pass=10, defect=3.0, bump=None, block_gain=None):
    """One train shuttling on a 3 km line (three 1 km blocks). Vrms follows speed^1.1 with 10 %
    noise; each motor has its own level. ``bump`` multiplies one motor above 80 km/h (a
    resonance), ``block_gain`` multiplies every motor inside one block."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pass):
        for s in range(n_seg):
            base = 30.0 if s < 8 or s >= n_seg - 8 else 85.0 if s in FAST else 60.0
            v = base * (1 + 0.03 * rng.standard_normal())
            n_points = int(20 / (v / 3.6) * 200)
            for sensor, level in SENSORS.items():
                vrms = level * (v / 60.0) ** 1.1 * np.exp(0.1 * rng.standard_normal())
                crest = 2.4 * np.exp(0.08 * rng.standard_normal())
                if s == DEFECT:
                    vrms *= defect
                if s == SHOCK:
                    crest *= 2.5
                if bump and sensor == bump[0] and v > 80:
                    vrms *= bump[1]
                if block_gain and s // 50 == block_gain[0]:
                    vrms *= block_gain[1]
                rows.append(
                    {
                        "dataset": 1,
                        "train": 1,
                        "car": "DM2",
                        "sensor": sensor,
                        "line_id": "L1",
                        "pass_id": p,
                        "direction": 1 if p % 2 else -1,
                        "segment_id": s,
                        "pk_m": 20 * s,
                        "block_id": s // 50,
                        "n_points": n_points,
                        "dt_s": n_points / 200,
                        "n_expected": float(n_points),
                        "edge_s": 100.0,
                        "valid": True,
                        "invalid_reason": "",
                        "vrms_g": vrms,
                        "rms_x_g": vrms / 3**0.5,
                        "rms_y_g": vrms / 3**0.5,
                        "rms_z_g": vrms / 3**0.5,
                        "apeak_g": vrms * crest,
                        "crest_factor": crest,
                        "kurtosis": 2.8 * np.exp(0.1 * rng.standard_normal()),
                        "vrms_g_hp05": vrms * 1.01,
                        "vrms_g_hp2": vrms * 0.98,
                        "speed_kmh": v,
                        "accel_train_ms2": 0.2 * rng.standard_normal(),
                        "curvature_per_km": 0.0,
                        "dist_to_stop_m": 20.0 * min(s, n_seg - s),
                        "temperature_c": 40.0 + p,
                        "t_start": 600.0 * p + s,
                    }
                )
    return pd.DataFrame(rows)[CELL_COLUMNS]


@pytest.fixture(scope="module")
def study():
    return analyse(synthetic_cells(), CFG)


def test_planted_defect_ranks_first_and_is_the_only_one_flagged(study):
    s = study["segments"]
    assert top(s, 1) == [DEFECT]
    assert list(s.index[s["flagged"]]) == [DEFECT]
    row = s.loc[DEFECT]
    assert row["excess_med"] == pytest.approx(3.0, rel=0.15)
    assert row["excess_lo"] <= row["excess_med"] <= row["excess_hi"]
    assert row["z_lo"] <= row["z"] <= row["z_hi"]
    assert row["A"] == len(SENSORS)  # every motor sees it, although their levels differ 2.5x
    assert row["R"] > 0.9
    assert row["type"] == "sustained_vibration"
    assert row["dplus_idx"] == s["dplus_idx"].max()
    assert study["report"]["zones"][0]["peak_segment_id"] == DEFECT


def test_a_segment_that_is_only_fast_tops_the_raw_ranking_but_is_not_flagged(study):
    s = study["segments"]
    raw_top = top(s, 10, "rank_raw")
    assert raw_top[0] == DEFECT or raw_top[0] in FAST
    assert len(set(raw_top) & set(FAST)) >= 8
    assert not s.loc[FAST, "flagged"].any()
    assert s.loc[FAST, "z"].abs().max() < CFG.z_star


def test_recurrent_shock_is_typed_and_is_not_an_excess_of_vibration(study):
    s = study["segments"]
    assert s.loc[SHOCK, "type"] == "recurrent_shock"
    assert s.loc[SHOCK, "R_shock"] == 1.0
    assert not s.loc[SHOCK, "flagged"]
    assert (s["type"] == "recurrent_shock").sum() == 1


def test_bootstrap_is_reproducible_and_seeded():
    cells = synthetic_cells(n_seg=110, n_pass=6)
    cols = ["z_lo", "z_hi", "rank_lo", "rank_hi"]
    a = analyse(cells, CFG)["segments"][cols]
    b = analyse(cells, CFG)["segments"][cols]
    other = analyse(cells, Config(n_boot=200, cells_per_bin=60, seed=1))["segments"][cols]
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["z_lo"], other["z_lo"], equal_nan=True)


def test_expected_level_never_uses_the_block_it_judges():
    """Spatial leak check: making a whole block five times louder must not move the level
    expected inside that block, and must show there as a deviation of ln 5."""
    plain = cell_quantities(synthetic_cells(), CFG)
    loud = cell_quantities(synthetic_cells(block_gain=(1, 5.0)), CFG)
    inside = (plain["block_id"] == 1).to_numpy()
    np.testing.assert_allclose(loud.loc[inside, "y_hat_g"], plain.loc[inside, "y_hat_g"])
    np.testing.assert_allclose(loud.loc[inside, "level"], plain.loc[inside, "level"] + np.log(5.0))
    shift = (loud.loc[inside, "r"] - plain.loc[inside, "r"]).to_numpy()
    np.testing.assert_allclose(shift, np.log(5.0))
    assert not np.allclose(loud.loc[~inside, "y_hat_g"], plain.loc[~inside, "y_hat_g"])


def test_speed_curve_follows_a_resonance_the_power_law_cannot():
    cells = synthetic_cells(bump=("B2-TM1", 2.5))
    fast = lambda c: c[(c["sensor"] == "B2-TM1") & (c["speed_kmh"] > 80)]["r"]  # noqa: E731
    curve = fast(cell_quantities(cells, CFG, model="curve"))
    power = fast(cell_quantities(cells, CFG, model="power"))
    assert abs(curve.median()) < 0.1
    assert power.median() > 0.3
    s = analyse(cells, CFG)["segments"]
    assert list(s.index[s["flagged"]]) == [DEFECT]


def test_cells_at_a_recording_edge_or_invalid_are_left_out():
    cells = synthetic_cells(n_seg=110, n_pass=4)
    cells.loc[cells["segment_id"] == 30, "edge_s"] = 0.5
    cells.loc[cells["segment_id"] == 31, "valid"] = False
    used = cell_quantities(cells, CFG)
    assert not used["segment_id"].isin([30, 31]).any()
    assert used["unit"].nunique() == len(SENSORS)


def test_cli_writes_the_tables_and_is_deterministic(tmp_path):
    src = tmp_path / "cells.csv"
    synthetic_cells(n_seg=110, n_pass=6).to_csv(src, index=False)
    outs = []
    for name in ("a", "b"):
        out = tmp_path / name
        assert main([str(src), "--out", str(out), "--no-log", "--n-boot", "100"]) == 0
        outs.append((out / "segments_stats.csv").read_bytes())
        for table in ("segments_units_stats.csv", "segments_dir_stats.csv", "cells_stats.csv"):
            assert (out / table).exists()
    assert outs[0] == outs[1]
    seg = pd.read_csv(tmp_path / "a" / "segments_stats.csv", index_col="segment_id")
    for col in ("pk_m", "r_med", "mad", "n_obs", "A", "R", "z", "z_lo", "z_hi", "rank", "rank_raw"):
        assert col in seg
    for col in ("rank_lo", "rank_hi", "drel_idx", "dplus_idx", "type", "flagged", "z_speed"):
        assert col in seg
    assert seg["flagged"].sum() == 1 and bool(seg.loc[DEFECT, "flagged"])


def test_report_page_embeds_the_run_and_nothing_else(study):
    """The business page is the template plus one JSON payload: no network, numbers from the run."""
    from pw.alstom_stats_report import MARK, render, run_summary

    run = run_summary({"run_id": "r1", "resources": {"wall_s": 1.5, "energy": {"measured": False}}})
    html = render(study["report"], run)
    assert MARK not in html
    assert '"run_id":"r1"' in html and '"energy_measured":false' in html
    assert f'"peak_segment_id":{float(DEFECT)}' in html or f'"peak_segment_id":{DEFECT}' in html
    assert "http://" not in html.replace("http://www.w3.org", "") and "https://" not in html


def test_coverage_counts_the_segments_each_train_saw():
    """Two trains that do not run over the same stretch: train 2 covers the east half only."""
    a = synthetic_cells(n_pass=6)
    b = a[a["segment_id"] >= 75].assign(dataset=2, train=2)
    cov = analyse(pd.concat([a, b], ignore_index=True), CFG)["report"]["coverage"]
    assert cov["trains"]["1"]["n_segments"] == 150
    assert cov["trains"]["2"]["n_segments"] == 75
    assert cov["trains"]["2"]["pk_from_m"] == 1500
    assert cov["n_main_both"] == 75 and cov["n_main_one_only"] == 75


def test_drel_heat_puts_every_motor_hottest_on_the_planted_defect(study):
    """D_rel per motor x segment: each motor's largest value sits on the defect, and the
    per-segment summary sees it as the maximum."""
    h = study["report"]["drel_heat"]
    assert h["units"] and len(h["drel_idx"]) == len(h["units"])
    assert h["pk_m"] == sorted(h["pk_m"])
    for row in h["drel_idx"]:
        vals = [-1.0 if v is None else v for v in row]
        assert h["segment_id"][int(np.argmax(vals))] == DEFECT
    assert h["segments"]["max"] == pytest.approx(study["segments"]["drel_idx"].max(), rel=1e-3)
    assert h["segments"]["median"] < h["segments"]["max"]


def test_flag_funnel_narrows_down_to_the_flagged_segments(study):
    steps = study["report"]["flag_funnel"]
    n = [r["n"] for r in steps]
    assert [r["step"] for r in steps] == ["ranked", "z", "agree", "z_lo", "z_speed"]
    assert n == sorted(n, reverse=True)
    assert n[-1] == int(study["segments"]["flagged"].sum()) == 1


def test_model_quality_reports_how_strongly_the_level_follows_speed():
    from pw.alstom_stats import model_quality

    quality = model_quality(synthetic_cells(), CFG)
    assert quality and all(0.5 < q["spearman_speed"] <= 1 for q in quality.values())
