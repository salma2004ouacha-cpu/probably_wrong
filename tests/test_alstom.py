import numpy as np
import pandas as pd
import pytest

from pw.alstom import parse_name, profile, read_logger, recording_segments

COLUMNS = [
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


def test_parse_name_keeps_wrong_date_and_position():
    s = parse_name("data/raw/Metro de Pau 1970-01-01 2 M1-B1-TM2.csv")
    assert (s.file_date, s.train, s.car, s.bogie, s.motor) == ("1970-01-01", 2, "M1", "B1", "TM2")
    assert s.key == "T2-M1-B1-TM2"


def test_parse_name_rejects_other_files():
    with pytest.raises(ValueError):
        parse_name("notes.csv")


def test_recording_segments_splits_on_gaps():
    t = np.r_[np.arange(0, 2, 0.005), np.arange(10, 11, 0.005)]
    seg = recording_segments(t, max_gap_s=1.0)
    assert seg.tolist() == [[0, 399], [400, 599]]


def _synthetic_csv(path, amp_g=0.1, f_hz=10.0):
    """Two 60 s stretches at 200 Hz, 20 rows per GPS tick, moving east at 36 km/h."""
    t = np.r_[np.arange(0, 60, 0.005), np.arange(100, 160, 0.005)]
    n = len(t)
    tick = np.arange(n) // 20
    tick_t = t[tick * 20]
    x_m = 10.0 * tick_t  # 10 m/s
    lon = -0.3 + x_m / (111_320 * np.cos(np.radians(43.29)))
    df = pd.DataFrame(0.0, index=range(n), columns=COLUMNS)
    df["sync_point"] = [f"0x{0x100 + k:08X}" for k in tick]
    df["time"] = t
    df["latitude"] = 43.29
    df["longitude"] = lon
    df["altitude"] = 170.0
    df["speed"] = 36.0
    df["accy1"] = -1.0 + amp_g * np.sin(2 * np.pi * f_hz * t)
    df["accz1"] = -1.0
    df[["T_thermo1", "T_thermo2", "T_thermo3"]] = -0.0078
    df["error"] = 0
    df.to_csv(path, sep=";", index=False)


def test_profile_on_synthetic_file(tmp_path):
    p = tmp_path / "Metro de Pau 2026-08-25 2 M1-B2-TM1.csv"
    _synthetic_csv(p)
    prof = profile(read_logger(p))
    assert prof["rows_per_sync_point_median"] == 20
    assert prof["segments_gap_gt1s"] == 2
    assert prof["gap_total_s"] == pytest.approx(40.0, abs=0.01)
    assert prof["recorded_min"] == pytest.approx(2.0)
    assert prof["thermo_absent"] is True
    assert prof["acc_mean_norm_g"] == pytest.approx(np.sqrt(2), abs=1e-3)
    # 10 Hz sine of amplitude 0.1 g survives a 1 Hz high-pass: RMS = 0.1 / sqrt(2)
    assert prof["hp_moving_rms_y_g"] == pytest.approx(0.1 / np.sqrt(2), rel=0.02)
    assert prof["hp_moving_rms_x_g"] == pytest.approx(0.0, abs=1e-6)
    # 36 km/h for 2 x 60 s, gap excluded
    assert prof["distance_km"] == pytest.approx(1.2, rel=0.01)
