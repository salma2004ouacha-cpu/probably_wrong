import pytest

from pw.licenses import evaluate_spdx, load_osi_ids

OSI = load_osi_ids()


def test_osi_list_loaded():
    assert {"mit", "apache-2.0", "bsd-3-clause"} <= OSI.keys()
    assert "cc0-1.0" not in OSI  # public-domain dedication, not OSI-approved


@pytest.mark.parametrize(
    ("expr", "ok", "bad"),
    [
        ("MIT", True, []),
        ("mit", True, []),
        ("Apache-2.0 OR MIT", True, []),
        ("CC0-1.0 OR MIT", True, []),
        ("BSD-3-Clause AND CC0-1.0", False, ["CC0-1.0"]),
        ("(MIT OR CC0-1.0) AND Apache-2.0", True, []),
        ("GPL-2.0-or-later WITH Classpath-exception-2.0", True, []),
        ("LicenseRef-Proprietary", False, ["LicenseRef-Proprietary"]),
        ("CC0-1.0 OR LicenseRef-X", False, ["CC0-1.0", "LicenseRef-X"]),
    ],
)
def test_evaluate_spdx(expr, ok, bad):
    assert evaluate_spdx(expr, OSI) == (ok, bad)


def test_unbalanced_expression_raises():
    with pytest.raises(ValueError):
        evaluate_spdx("(MIT OR Apache-2.0", OSI)
