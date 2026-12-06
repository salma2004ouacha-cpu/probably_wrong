import numpy as np

from pw.alstom_overview import zigzag_passes


def test_zigzag_passes_splits_round_trips():
    t = np.arange(400.0)
    s = np.r_[
        np.linspace(0, 1000, 100),
        np.linspace(1000, 0, 100),
        np.linspace(0, 1000, 100),
        np.full(100, 1000.0),
    ]
    passes = zigzag_passes(t, s, reversal_m=300.0)
    assert [p["dir"] for p in passes] == [1, -1, 1]
    assert [round(p["s1"]) for p in passes] == [1000, 0, 1000]


def test_zigzag_passes_ignores_small_wobble():
    t = np.arange(200.0)
    s = np.linspace(0, 2000, 200) + 50 * np.sin(t)
    assert len(zigzag_passes(t, s, reversal_m=300.0)) == 1
