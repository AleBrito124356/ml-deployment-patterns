"""Batch scoring cannot silently lose rows, mix versions, or die on one bad cell."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.batch_predict as bp
from src.schema_utils import RangePolicy
from src.train_demo import FEATURE_SPEC, generate_features


def _write_input(path: Path, rows: int = 47, seed: int = 21) -> pd.DataFrame:
    features, _ = generate_features(rows, seed)
    frame = pd.DataFrame({"applicant_id": [f"A{i:04d}" for i in range(rows)]})
    for name, dtype in FEATURE_SPEC:
        values = features[name]
        frame[name] = values if dtype.startswith("int") else np.round(values, 4)
    frame.to_csv(path, index=False)
    return frame


def _read(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, keep_default_na=False)


class _InterruptOnChunk:
    """Wrap score_chunk and raise KeyboardInterrupt when chunk ``n`` starts."""

    def __init__(self, n: int, chunksize: int) -> None:
        self.target_offset = n * chunksize
        self.real = bp.score_chunk

    def __call__(self, chunk, handle, record, backend, policy, row_offset):
        if row_offset == self.target_offset:
            raise KeyboardInterrupt
        return self.real(chunk, handle, record, backend, policy, row_offset)


@pytest.fixture
def input_csv(tmp_path) -> Path:
    path = tmp_path / "applicants.csv"
    _write_input(path)
    return path


def test_full_run_scores_every_row_and_writes_a_summary(trained_registry, input_csv, tmp_path):
    out = tmp_path / "out" / "scored.csv"
    summary = bp.run_batch(input_csv, out, root=trained_registry, chunksize=10, quiet=True)
    scored = _read(out)
    assert len(scored) == 47
    assert list(scored.columns[-4:]) == ["prediction", "probability", "model_version", "out_of_range"]
    assert scored["applicant_id"].tolist() == [f"A{i:04d}" for i in range(47)]
    assert set(scored["model_version"]) == {"v1"}
    assert scored["probability"].between(0, 1).all()
    assert summary["rows_scored"] == 47 and summary["rows_rejected"] == 0 and summary["chunks"] == 5
    on_disk = json.loads(bp.summary_path(out).read_text(encoding="utf-8"))
    assert on_disk["model"]["sha256"] == summary["model"]["sha256"]
    assert not bp.parts_dir(out).exists() and not bp.state_path(out).exists()
    assert not bp.rejects_path(out).exists()


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_interrupted_then_resumed_equals_uninterrupted(trained_registry, input_csv, tmp_path, monkeypatch, suffix):
    reference = tmp_path / f"reference{suffix}"
    bp.run_batch(input_csv, reference, root=trained_registry, chunksize=10, quiet=True)

    out = tmp_path / f"resumed{suffix}"
    monkeypatch.setattr(bp, "score_chunk", _InterruptOnChunk(2, 10))
    with pytest.raises(KeyboardInterrupt):
        bp.run_batch(input_csv, out, root=trained_registry, chunksize=10, quiet=True)
    state = json.loads(bp.state_path(out).read_text(encoding="utf-8"))
    assert state["completed"] == [0, 1]
    assert not out.exists()

    monkeypatch.undo()
    summary = bp.run_batch(input_csv, out, root=trained_registry, chunksize=10, resume=True, quiet=True)
    assert summary["chunks_resumed"] == 2
    pd.testing.assert_frame_equal(_read(out), _read(reference))


def test_resume_with_different_chunksize_refuses_and_keeps_parts(trained_registry, input_csv, tmp_path, monkeypatch, capsys):
    out = tmp_path / "scored.csv"
    monkeypatch.setattr(bp, "score_chunk", _InterruptOnChunk(2, 4))
    with pytest.raises(KeyboardInterrupt):
        bp.run_batch(input_csv, out, root=trained_registry, chunksize=4, quiet=True)
    monkeypatch.undo()

    code = bp.main(["--input", str(input_csv), "--output", str(out), "--root", str(trained_registry), "--resume"])
    assert code == 2
    err = capsys.readouterr().err
    assert "refusing to resume" in err and "chunksize: saved=4 now=50000" in err
    assert sorted(p.name for p in bp.parts_dir(out).glob("chunk_*")) == ["chunk_000000.csv", "chunk_000001.csv"]
    assert not out.exists()

    # With the original settings it completes and nothing is lost.
    assert bp.main(
        ["--input", str(input_csv), "--output", str(out), "--root", str(trained_registry),
         "--chunksize", "4", "--resume"]
    ) == 0
    assert len(_read(out)) == 47


def test_resume_refuses_a_modified_input(trained_registry, input_csv, tmp_path, monkeypatch):
    out = tmp_path / "scored.csv"
    monkeypatch.setattr(bp, "score_chunk", _InterruptOnChunk(1, 10))
    with pytest.raises(KeyboardInterrupt):
        bp.run_batch(input_csv, out, root=trained_registry, chunksize=10, quiet=True)
    monkeypatch.undo()
    with open(input_csv, "a", encoding="utf-8") as fh:
        fh.write("A9999,40,50000,0.2,0.3,5,0,10,1,10000,60\n")
    with pytest.raises(bp.StateMismatchError, match="input sha256"):
        bp.run_batch(input_csv, out, root=trained_registry, chunksize=10, resume=True, quiet=True)


def test_resume_pins_the_version_when_latest_moves(two_version_copy, input_csv, tmp_path, monkeypatch):
    # Hide v2 so 'latest' is v1 while the run starts.
    hidden = two_version_copy.parent / "hidden_v2"
    (two_version_copy / "credit_v2").rename(hidden)
    out = tmp_path / "scored.parquet"
    monkeypatch.setattr(bp, "score_chunk", _InterruptOnChunk(2, 10))
    with pytest.raises(KeyboardInterrupt):
        bp.run_batch(input_csv, out, root=two_version_copy, chunksize=10, quiet=True)
    monkeypatch.undo()

    hidden.rename(two_version_copy / "credit_v2")  # a new model lands mid-run
    with pytest.raises(bp.StateMismatchError, match="model version"):
        bp.run_batch(input_csv, out, root=two_version_copy, version="v2", chunksize=10, resume=True, quiet=True)
    summary = bp.run_batch(input_csv, out, root=two_version_copy, chunksize=10, resume=True, quiet=True)
    assert summary["model"]["version"] == "v1"
    assert set(_read(out)["model_version"]) == {"v1"}  # never mixed with v2


def test_resume_refuses_a_retrained_artifact(registry_copy, input_csv, tmp_path, monkeypatch):
    from src.train_demo import train_model

    out = tmp_path / "scored.csv"
    monkeypatch.setattr(bp, "score_chunk", _InterruptOnChunk(1, 10))
    with pytest.raises(KeyboardInterrupt):
        bp.run_batch(input_csv, out, root=registry_copy, chunksize=10, quiet=True)
    monkeypatch.undo()
    train_model(out=registry_copy, version="v1", rows=1500, n_estimators=10, quiet=True)
    with pytest.raises(bp.StateMismatchError, match="model artifact sha256"):
        bp.run_batch(input_csv, out, root=registry_copy, chunksize=10, resume=True, quiet=True)


def test_bad_cells_go_to_rejects_with_row_numbers(trained_registry, tmp_path):
    path = tmp_path / "dirty.csv"
    frame = _write_input(path, rows=12)
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    rows = [line.split(",") for line in lines[1:]]
    rows[2][header.index("annual_income")] = ""  # data row 3: blank
    rows[5][header.index("age")] = "abc"  # data row 6: not a number
    rows[7][header.index("loan_amount")] = "inf"  # data row 8: non-finite
    rows[9][header.index("num_open_accounts")] = "2.5"  # data row 10: not an integer
    path.write_text("\n".join([lines[0]] + [",".join(r) for r in rows]) + "\n", encoding="utf-8")

    out = tmp_path / "scored.csv"
    summary = bp.run_batch(path, out, root=trained_registry, chunksize=5, quiet=True)
    assert (summary["rows_scored"], summary["rows_rejected"]) == (8, 4)
    scored = _read(out)
    assert scored["applicant_id"].tolist() == [frame["applicant_id"][i] for i in (0, 1, 3, 4, 6, 8, 10, 11)]
    rejects = pd.read_csv(bp.rejects_path(out), dtype=str, keep_default_na=False)
    assert rejects["row_number"].tolist() == ["3", "6", "8", "10"]
    assert rejects["reason"].tolist() == [
        "annual_income: missing value",
        "age: not a number ('abc')",
        "loan_amount: non-finite value",
        "num_open_accounts: not an integer (2.5)",
    ]
    assert rejects["applicant_id"].tolist() == ["A0002", "A0005", "A0007", "A0009"]
    assert summary["rejects_file"] == str(bp.rejects_path(out))


def test_range_policy_warn_flags_and_reject_moves_rows(trained_registry, tmp_path):
    path = tmp_path / "ranges.csv"
    frame = _write_input(path, rows=6)
    frame.loc[1, "age"] = -500
    frame.loc[4, "months_employed"] = 5000
    frame.to_csv(path, index=False)

    warn_out = tmp_path / "warn.csv"
    summary = bp.run_batch(path, warn_out, root=trained_registry, quiet=True)
    scored = _read(warn_out)
    assert summary["rows_scored"] == 6 and summary["rows_out_of_range_scored"] == 2
    assert scored["out_of_range"].tolist() == ["", "age", "", "", "months_employed", ""]

    reject_out = tmp_path / "reject.csv"
    summary = bp.run_batch(path, reject_out, root=trained_registry, range_policy=RangePolicy("reject"), quiet=True)
    assert (summary["rows_scored"], summary["rows_rejected"]) == (4, 2)
    rejects = pd.read_csv(bp.rejects_path(reject_out), dtype=str)
    assert rejects["row_number"].tolist() == ["2", "5"]
    assert "outside training range" in rejects["reason"][0]


def test_onnx_backend_matches_sklearn(trained_registry, input_csv, tmp_path):
    sk = bp.run_batch(input_csv, tmp_path / "sk.parquet", root=trained_registry, chunksize=20, quiet=True)
    ox = bp.run_batch(
        input_csv, tmp_path / "ox.parquet", root=trained_registry, chunksize=20, backend="onnx", quiet=True
    )
    assert ox["backend"] == "onnxruntime" and ox["model"]["artifact"] == "onnx"
    a, b = _read(tmp_path / "sk.parquet"), _read(tmp_path / "ox.parquet")
    assert np.max(np.abs(a["probability"].to_numpy() - b["probability"].to_numpy())) < 1e-5
    assert (a["prediction"] == b["prediction"]).all()
    assert sk["model"]["sha256"] != ox["model"]["sha256"]  # different artifacts, both recorded


def test_max_reject_rate_exits_3_after_writing(trained_registry, tmp_path, capsys):
    path = tmp_path / "dirty.csv"
    frame = _write_input(path, rows=10)
    frame["age"] = frame["age"].astype(object)
    frame.loc[[0, 1, 2], "age"] = "?"
    frame.to_csv(path, index=False)
    out = tmp_path / "scored.csv"
    args = ["--input", str(path), "--output", str(out), "--root", str(trained_registry), "--max-reject-rate", "0.2"]
    assert bp.main(args) == 3
    assert "reject rate 30.00%" in capsys.readouterr().err
    assert len(_read(out)) == 7 and bp.rejects_path(out).exists()


def test_missing_column_and_unknown_model_exit_2(trained_registry, tmp_path, capsys):
    path = tmp_path / "partial.csv"
    pd.DataFrame({"age": [30.0]}).to_csv(path, index=False)
    out = tmp_path / "scored.csv"
    assert bp.main(["--input", str(path), "--output", str(out), "--root", str(trained_registry)]) == 2
    assert "missing required feature columns" in capsys.readouterr().err
    good = tmp_path / "good.csv"
    _write_input(good, rows=3)
    assert bp.main(["--input", str(good), "--output", str(out), "--root", str(trained_registry), "--model", "fraud"]) == 2


def test_ctrl_c_exit_code_and_message(trained_registry, input_csv, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bp, "score_chunk", _InterruptOnChunk(1, 10))
    out = tmp_path / "scored.csv"
    code = bp.main(["--input", str(input_csv), "--output", str(out), "--root", str(trained_registry), "--chunksize", "10"])
    assert code == 130
    assert "--resume" in capsys.readouterr().err
