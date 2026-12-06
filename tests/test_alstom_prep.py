"""Preprocessing on synthetic DataLogger files: clock, holes, Vrms of a known sine, direction,
validity. No challenge data is needed."""

import numpy as np
import pandas as pd
import pytest

from pw.alstom_overview import LAT0, LON0
from pw.alstom_prep import (
    CELL_COLUMNS,
    GYRO,
    TWIN_INPUTS,
    USECOLS,
    load_cells,
    prepare,
    rebuild_clock,
    rows_from_ticks,
)

AMP_G, F_HZ = 0.2, 20.0
ALL_COLUMNS = [
    "sync_point",
    "time",
    "latitude",
    "longitude",
    "altitude",
    "speed",
    "vcell",
    "temperature",
    "accx1",
    "accy1",
    "accz1",
    "gyrx1",
    "gyry1",
    "gyrz1",
    "accx2",
    "accy2",
    "accz2",
    "T_thermo1",
    "T_thermo2",
    "T_thermo3",
    "error",
]


def _write_logger(path, drop_ticks=()):
    """A train shuttling on a straight 3 km east-west line: east at 36 km/h, then back west
    with a 200 m stretch at 10.8 km/h. X axis carries a 0.2 g cosine at 20 Hz, Y and Z a
    constant -1 g (gravity, as in the real files). ``drop_ticks`` removes recording ticks."""
    v_east = np.full(3000, 10.0)  # m/s per 100 ms tick
    x_east = np.cumsum(v_east) * 0.1
    v_west, x, pos = [], 3000.0, []
    while x > 0:
        v = 3.0 if 1800 < x <= 2000 else 10.0
        x -= v * 0.1
        v_west.append(v)
        pos.append(x)
    x_tick = np.r_[x_east, pos]
    v_tick = np.r_[v_east, v_west]
    keep = np.ones(len(x_tick), bool)
    for a, b in drop_ticks:
        keep[a:b] = False
    ticks = np.flatnonzero(keep)
    rows = (ticks[:, None] * 20 + np.arange(20)[None, :]).ravel()  # row index on a perfect clock
    t = rows * 0.005
    rep = np.repeat(ticks, 20)
    df = pd.DataFrame(0.0, index=np.arange(len(rows)), columns=ALL_COLUMNS)
    df["sync_point"] = [format(1000 + i, "x") for i in rep]
    df["time"] = 1_790_000_000.0 + t
    df["latitude"] = LAT0
    df["longitude"] = LON0 + x_tick[rep] / (np.cos(np.radians(LAT0)) * 111_320.0)
    df["altitude"] = 170.0
    df["speed"] = v_tick[rep] * 3.6
    df["temperature"] = 40.0
    df["accx1"] = AMP_G * np.cos(2 * np.pi * F_HZ * t)
    df["accy1"] = -1.0
    df["accz1"] = -1.0
    for c in GYRO + ["T_thermo1", "T_thermo2", "T_thermo3"]:
        df[c] = 1e6  # a forbidden column that leaked into the table would be obvious
    df.to_csv(path, sep=";", index=False)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("alstom")
    data = root / "part1"
    data.mkdir()
    # a 4 s hole around x = 990-1030 m and a 0.2 s hole at x = 2000-2002 m, both eastbound
    _write_logger(
        data / "Metro de Pau 2026-01-01 1 M1-B1-TM1.csv", drop_ticks=[(990, 1030), (2000, 2002)]
    )
    _write_logger(data / "Metro de Pau 2026-01-01 1 M1-B1-TM2.csv")
    res = prepare([data], out_dir=root / "out")
    res["out"] = root / "out"
    return res


def test_only_allowed_columns_are_read():
    banned = set(GYRO) | {"T_thermo1", "T_thermo2", "T_thermo3"}
    out_of_scope = {"accx2", "accy2", "accz2", "vcell", "error"}
    assert not (set(USECOLS) & (banned | out_of_scope))
    assert set(TWIN_INPUTS) <= set(CELL_COLUMNS)
    assert not {"latitude", "longitude"} & set(CELL_COLUMNS)


def test_rebuild_clock_is_monotonic_and_splits_at_holes():
    sync = np.r_[np.arange(100, 150), np.arange(180, 230)]  # 30 missing ticks = 3.0 s lost
    t_col = 5000.0 + (sync - 100) * 0.1
    t_col[10] = t_col[9]  # a repeated timestamp
    t_col[20] -= 0.15  # a backward step
    t, run, stats = rebuild_clock(sync, t_col)
    assert run.tolist() == [0] * 50 + [1] * 50
    assert (np.diff(t) > 0).all()
    assert np.allclose(np.diff(t)[run[1:] == run[:-1]], 0.1)
    assert np.isclose(t[50] - t[49], 3.1)
    assert stats["holes"] == 1 and stats["hole_total_s"] == 3.0
    assert stats["time_repeated_ticks"] == 1 and stats["time_backward_ticks"] >= 1
    assert stats["time_off_max_ms"] == 150.0


def test_rows_never_interpolate_towards_the_next_recording():
    s = np.array([0.0, 1.0, 2.0, 500.0, 501.0])
    run = np.array([0, 0, 0, 1, 1])
    rows = rows_from_ticks(s, run)
    assert rows[:60].max() < 3.0  # the last tick before the hole stays near its own position
    assert np.isclose(rows[59], 2.95) and np.isclose(rows[60], 500.0)


def test_passes_and_direction(prepared):
    passes = prepared["passes"]
    assert passes.direction.tolist() == [1, -1]
    cells = prepared["cells"]
    assert set(cells.direction[cells.pass_id == 0]) == {1}
    assert set(cells.direction[cells.pass_id == 1]) == {-1}
    assert set(cells.sensor) == {"B1-TM1", "B1-TM2"} and set(cells.car) == {"M1"}
    assert list(cells.columns) == CELL_COLUMNS


def test_vrms_of_a_known_sine(prepared):
    c = prepared["cells"]
    c = c[c.valid & (c.edge_s > 5) & c.pk_m.between(100, 2880)]  # away from the turn-backs
    assert len(c) > 400
    assert np.allclose(c.vrms_g, AMP_G / np.sqrt(2), rtol=0.01)
    assert np.allclose(c.rms_x_g, AMP_G / np.sqrt(2), rtol=0.01)
    assert c.rms_y_g.abs().max() < 1e-3 and c.rms_z_g.abs().max() < 1e-3  # gravity removed
    assert np.allclose(c.apeak_g, AMP_G, rtol=0.01)
    assert np.allclose(c.crest_factor, np.sqrt(2), rtol=0.01)
    assert np.allclose(c["kurtosis"], 1.5, atol=0.05)  # a sine, far from the Gaussian 3
    assert np.allclose(c.vrms_g_hp05, c.vrms_g, rtol=0.01)
    assert np.allclose(c.vrms_g_hp2, c.vrms_g, rtol=0.01)
    assert np.allclose(c.speed_kmh, 36.0, atol=0.5)
    assert np.allclose(c.n_points, c.n_expected, rtol=0.1)
    assert c.accel_train_ms2.abs().max() < 0.2
    assert c.curvature_per_km.abs().max() < 0.01  # a straight line


def test_slow_cells_are_kept_but_invalid(prepared):
    c = prepared["cells"]
    slow = c[(c.pass_id == 1) & (c.pk_m >= 1840) & (c.pk_m < 1960)]
    assert len(slow) == 12 and not slow.valid.any()
    assert slow.invalid_reason.str.contains("low_speed").all()
    assert np.allclose(slow.speed_kmh, 10.8, atol=0.5)
    fast = c[(c.pass_id == 1) & (c.pk_m >= 500) & (c.pk_m < 1500)]
    assert fast.valid.all()


def test_cells_cut_by_a_hole_are_invalid(prepared):
    c = prepared["cells"]
    one = c[(c.sensor == "B1-TM1") & (c.pass_id == 0)].set_index("pk_m")
    other = c[(c.sensor == "B1-TM2") & (c.pass_id == 0)].set_index("pk_m")
    # the line starts at x = 5 m (first 10 m bin), so segment [pk, pk+20) covers x = pk+5 .. pk+25
    assert 1000 not in one.index and other.loc[1000, "valid"]  # entirely inside the 4 s hole
    for pk in (980, 1020):  # truncated by the hole: under 80 % of the points are left
        assert not one.loc[pk, "valid"] and "incomplete" in one.loc[pk, "invalid_reason"]
        assert other.loc[pk, "valid"]
    # the 0.2 s hole leaves 90 % of the points, yet the cell spans two recordings
    assert one.loc[1980, "invalid_reason"] == "recording_gap"
    assert one.loc[1980, "n_points"] == 360
    assert one.loc[1960, "valid"] and one.loc[2000, "valid"]


def test_tables_are_written_and_reload(prepared):
    out = prepared["out"]
    cells = load_cells(out / "cells.csv")
    assert len(cells) == len(prepared["cells"])
    assert (cells.invalid_reason[cells.valid] == "").all()
    seg = pd.read_csv(out / "segments.csv")
    assert {"segment_id", "pk_m", "x_m", "y_m", "curvature_per_km", "dist_to_stop_m"} <= set(seg)
    assert not {"latitude", "longitude"} & set(seg.columns)
    assert (seg.line_id == "L1").all() and len(seg) == 150  # 2990 m of line in 20 m segments
    geo = pd.read_csv(out / "segments_map.csv")
    assert np.allclose(geo.latitude, LAT0, atol=1e-5)
    stops = pd.read_csv(out / "stops.csv")
    assert len(stops) == 2  # the two ends, where the train turns back
