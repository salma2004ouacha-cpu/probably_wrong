import json

import pytest

from pw.tracking import data_fingerprint, run


def _make_root(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "a.csv").write_text("x,y\n1,2\n")
    return tmp_path


def test_run_writes_record_and_log(tmp_path):
    root = _make_root(tmp_path)
    with run(
        "unit test",
        hypothesis="tracker records phases",
        config={"seed": 1, "split": "none"},
        data_paths=["data/raw"],
        energy="none",
        root=root,
    ) as r:
        with r.phase("train"):
            sum(range(1000))
        with r.phase("infer"):
            pass
        r.log_metrics({"rmse": 0.5, "n": 3})
        r.note("hello")

    rec = json.loads((r.dir / "run.json").read_text())
    assert rec["status"] == "ok"
    assert rec["metrics"] == {"rmse": 0.5, "n": 3}
    assert [p["name"] for p in rec["resources"]["phases"]] == ["train", "infer"]
    assert rec["data"]["n_files"] == 1 and rec["data"]["sha256"]
    assert rec["resources"]["energy"]["method"] == "none"
    assert r.artifacts.is_dir()
    log = (root / "experiments" / "LOG.md").read_text()
    assert r.id in log and "tracker records phases" in log and "rmse=0.5" in log


def test_failed_run_is_recorded(tmp_path):
    root = _make_root(tmp_path)
    with (
        pytest.raises(ZeroDivisionError),
        run("boom", hypothesis="failure path", energy="none", root=root) as r,
    ):
        raise ZeroDivisionError("planned")
    rec = json.loads((r.dir / "run.json").read_text())
    assert rec["status"] == "failed" and "ZeroDivisionError" in rec["error"]


def test_hypothesis_required(tmp_path):
    with pytest.raises(ValueError), run("x", hypothesis=" ", energy="none", root=tmp_path):
        pass


def test_nested_phases_rejected(tmp_path):
    root = _make_root(tmp_path)
    with (
        pytest.raises(RuntimeError),
        run("n", hypothesis="no nesting", energy="none", root=root) as r,
        r.phase("a"),
        r.phase("b"),
    ):
        pass


def test_repeat_phase_logs_spread(tmp_path):
    root = _make_root(tmp_path)
    calls = []
    with run("rep", hypothesis="repeat protocol", energy="none", root=root) as r:
        out = r.repeat_phase("infer", lambda: calls.append(1) or len(calls), n=3, warmup=1)
    assert out == 4 and len(calls) == 4
    names = [p["name"] for p in r.phases]
    assert names == ["infer#warmup", "infer#1", "infer#2", "infer#3"]
    assert r.metrics["infer_repeats"] == 3
    assert r.metrics["infer_wall_s_min"] <= r.metrics["infer_wall_s_median"]
    assert "infer_energy_wh_median" not in r.metrics  # null meter: no energy


def test_fingerprint_changes_with_content(tmp_path):
    root = _make_root(tmp_path)
    fp1 = data_fingerprint(["data/raw"], root)
    (root / "data" / "raw" / "a.csv").write_text("x,y\n1,3\n")
    fp2 = data_fingerprint(["data/raw"], root)
    assert fp1["sha256"] != fp2["sha256"]
