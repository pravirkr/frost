import csv
import sys
import types

import h5py
import numpy as np
import pytest
import scipy.signal as s
from conftest import write_per_candidate, write_shard

from frost_tools import cli_plot, fetch_adapter
from frost_tools.catalog import Scores
from frost_tools.schema import CutoutFile, CutoutStore


def fetch_input(ft, dt):
    """What FETCH's data_sequence.py computes, written out independently."""
    ft = s.detrend(np.nan_to_num(np.array(ft, dtype=np.float32).T))
    ft = ft / np.std(ft)
    ft = ft - np.median(ft)
    dt = np.nan_to_num(np.array(dt, dtype=np.float32))
    dt = dt / np.std(dt)
    dt = dt - np.median(dt)
    return np.nan_to_num(ft), np.nan_to_num(dt)


@pytest.mark.core
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_sequence_matches_fetch(tmp_path, cands, dtype):
    cands[1]["ft"][3, 4] = np.nan
    path = write_shard(tmp_path / "a.h5", cands, dtype=dtype)
    sequence = fetch_adapter.ConsolidatedFetchSequence(path, batch_size=3)
    assert len(sequence) == 2
    batches = list(sequence)
    assert [len(b["data_dm_time"]) for b in batches] == [3, 1]
    ft = np.concatenate([b["data_freq_time"] for b in batches])
    dt = np.concatenate([b["data_dm_time"] for b in batches])
    assert ft.shape == dt.shape == (4, 256, 256, 1)
    assert ft.dtype == np.float32
    with h5py.File(path, locking=False) as f:
        for i in range(4):
            one, two = fetch_input(
                f["data_freq_time"][i], f["data_dm_time"][i]
            )
            np.testing.assert_allclose(ft[i, ..., 0], one, atol=1e-6)
            np.testing.assert_allclose(dt[i, ..., 0], two, atol=1e-6)
    sequence.close()


def test_empty_planes_give_zeros():
    blank = np.zeros((256, 256), np.float32)
    ft, dt = fetch_adapter.preprocess(blank, blank)
    assert not ft.any()
    assert not dt.any()


def test_batches_cross_files(run, cands):
    sequence = fetch_adapter.ConsolidatedFetchSequence(run, batch_size=4)
    (batch,) = sequence
    for i, cand in enumerate(cands):
        _, dt = fetch_input(cand["ft"], cand["dmt"])
        np.testing.assert_allclose(
            batch["data_dm_time"][i, ..., 0], dt, atol=1e-6
        )
    sequence.close()


class Model:
    """Votes for pulses with a bright DM-time plane; counts its calls."""

    def __init__(self, bias):
        self.bias, self.seen = bias, 0

    def predict(self, inputs, batch_size, verbose):
        peak = inputs["data_dm_time"].max(axis=(1, 2, 3))
        self.seen += len(peak)
        p = 0.5 + (0.5 * np.tanh(peak - self.bias))
        return np.stack([1.0 - p, p], axis=1)


def predict(tmp_path, monkeypatch, source, *args, models=None):
    models = models or {"a": Model(0.0), "b": Model(0.0), "c": Model(1e3)}
    monkeypatch.setattr(
        fetch_adapter,
        "load_models",
        lambda names, gpu: {n: models[n] for n in names},
    )
    out = tmp_path / "out"
    code = fetch_adapter.main(
        ["predict", str(source), "--out-dir", str(out), *args]
    )
    return code, out, models


@pytest.mark.core
def test_predict(tmp_path, monkeypatch, run):
    code, out, models = predict(
        tmp_path, monkeypatch, run, "--chunk-size", "3", "--export-accepted"
    )
    assert code == 0
    assert [m.seen for m in models.values()] == [4, 4, 4]
    with (out / "results_a.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["", "candidate", "probability", "label"]
    assert [r["label"] for r in rows] == ["1.0"] * 4
    with (out / "fetch_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["votes"] for r in rows] == ["2"] * 4
    snr = [float(r["snr_best"]) for r in rows]
    assert snr == sorted(snr, reverse=True)
    # The summary is a catalogue, with its scores.
    with CutoutStore(out / "fetch_summary.csv") as store:
        assert len(store) == 4
        assert store.scores[0]["votes"] == "2"
    assert len(list((out / "accepted_h5").glob("*.h5"))) == 4
    scores = Scores()
    scores.read(out / "results_a.csv")
    scores.read(out / "results_c.csv")
    assert scores.of(rows[0]["cand_id"])["votes"] == 1


def test_votes_needed(tmp_path, monkeypatch, run, capsys):
    code, *_ = predict(tmp_path, monkeypatch, run, "--models", "a")
    assert code == 0
    assert "4 have 1 or more votes" in capsys.readouterr().out
    code, *_ = predict(
        tmp_path, monkeypatch, run, "--models", "a", "--min-votes", "2"
    )
    assert code == 2


def test_gpus_are_left_alone(monkeypatch):
    grown = []
    config = types.SimpleNamespace(
        list_physical_devices=lambda kind: [kind],
        experimental=types.SimpleNamespace(
            set_memory_growth=lambda gpu, on: grown.append((gpu, on))
        ),
    )
    tensorflow = types.ModuleType("tensorflow")
    tensorflow.config = config
    utils = types.ModuleType("fetch.utils")
    utils.get_model = lambda name: f"model {name}"
    monkeypatch.setitem(sys.modules, "tensorflow", tensorflow)
    monkeypatch.setitem(sys.modules, "fetch", types.ModuleType("fetch"))
    monkeypatch.setitem(sys.modules, "fetch.utils", utils)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-7")
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "2")
    assert fetch_adapter.load_models(["b"]) == {"b": "model b"}
    assert grown == [("GPU", True)]
    assert fetch_adapter.os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-7"
    fetch_adapter.load_models(["b"], "-1")
    assert fetch_adapter.os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_without_fetch(monkeypatch, tmp_path, run, capsys):
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    code = fetch_adapter.main(
        ["predict", str(run), "--out-dir", str(tmp_path / "o")]
    )
    assert code == 2
    assert "does not run in this Python" in capsys.readouterr().err


@pytest.mark.core
def test_unpack_reads_back_the_same(tmp_path, run, cands):
    out = tmp_path / "per"
    code = fetch_adapter.main(
        ["unpack", str(run), "--out-dir", str(out), "--top", "3"]
    )
    assert code == 0
    with CutoutStore(run) as store, CutoutStore(out) as per:
        assert per.cand_ids == sorted(store.cand_ids[:3])
        for name in per.cand_ids:
            a = store.read(store.cand_ids.index(name))
            b = per.read(per.cand_ids.index(name))
            np.testing.assert_array_equal(a.ft, b.ft)
            np.testing.assert_array_equal(a.dmt, b.dmt)
            np.testing.assert_array_equal(a.full, b.full)
            assert a.band == pytest.approx(b.band)
            assert a.dm_axis == b.dm_axis
            assert a.dm_pivot_mhz == b.dm_pivot_mhz
            assert (a.tfactor_ft, a.width) == (b.tfactor_ft, b.width)
            for key in ("snr", "dm", "members", "f_low", "mjd_top"):
                assert a.meta[key] == b.meta[key]


def test_unpack_attributes(tmp_path, shard):
    out = tmp_path / "per"
    fetch_adapter.main(["unpack", str(shard), "--out-dir", str(out)])
    with CutoutFile(shard) as file:
        name = file.columns()["cand_id"][1]
    with h5py.File(out / f"{name}.h5", locking=False) as f:
        # Full band: 512 channels falling from 1600 MHz.
        assert f.attrs["nchans"] == 512
        assert f.attrs["fch1"] == pytest.approx(1600.0 - (0.5 * 400 / 512))
        assert f.attrs["foff"] == pytest.approx(-400 / 512)
        assert f.attrs["tcand"] == 2.0
        assert (f.attrs["ibeam"], f.attrs["dm_opt"]) == (2, -1.0)
        assert f.attrs["layout"] == "per-candidate"
        assert f["data_dm_time"].dims[0].label == "dm"


def test_unpack_conditions(tmp_path, run):
    with CutoutStore(run) as store:
        ids = store.cand_ids
    labels = tmp_path / "labels.csv"
    labels.write_text(f"cand_id,label\n{ids[2]},real\n{ids[3]},rfi\n")
    for i, (args, expected) in enumerate(
        [
            (["--snr-min", "48.5"], ids[:2]),
            (["--labels-csv", str(labels)], ids[2:3]),
        ]
    ):
        out = tmp_path / str(i)
        fetch_adapter.main(["unpack", str(run), "--out-dir", str(out), *args])
        assert sorted(p.stem for p in out.iterdir()) == expected


def test_unpack_needs_consolidated_files(tmp_path, cands, capsys):
    path = write_per_candidate(tmp_path / "x.h5", cands[0])
    code = fetch_adapter.main(
        ["unpack", str(path), "--out-dir", str(tmp_path / "o")]
    )
    assert code == 2
    assert "already" in capsys.readouterr().err


@pytest.mark.core
def test_summary_keeps_the_sub_bands(tmp_path, monkeypatch, run):
    _, out, _ = predict(tmp_path, monkeypatch, run)
    plots = tmp_path / "plots"
    code = cli_plot.main(
        ["batch", str(out / "fetch_summary.csv"), "--subband-only"]
        + ["--out-dir", str(plots), "--dpi", "20", "--workers", "1"]
    )
    assert code == 0
    assert len(list(plots.glob("*.png"))) == 2


def test_export_is_refused_before_scoring(
    tmp_path, monkeypatch, cands, capsys
):
    path = write_per_candidate(tmp_path / "x.h5", cands[0])
    code, _, models = predict(
        tmp_path, monkeypatch, path, "--export-accepted"
    )
    assert code == 2
    assert "already" in capsys.readouterr().err
    assert not any(m.seen for m in models.values())


def test_unpack_refuses_unknown_labels(tmp_path, run, capsys):
    code = fetch_adapter.main(
        ["unpack", str(run), "--out-dir", str(tmp_path / "o")]
        + ["--labels", "real,pulsar"]
    )
    assert code == 2
    assert "pulsar" in capsys.readouterr().err


def test_failed_write_leaves_nothing(tmp_path, shard):
    with CutoutStore(shard) as store:
        cut, channels = store.read(0), store.channels(0)
    del channels["static"]
    with pytest.raises(KeyError):
        fetch_adapter.write_candidate(cut, tmp_path / "o.h5", channels)
    assert not list(tmp_path.glob("o.h5*"))
