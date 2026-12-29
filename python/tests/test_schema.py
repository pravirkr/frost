import csv

import h5py
import numpy as np
import pytest
from conftest import (
    F_HIGH,
    F_LOW,
    K,
    NCHANS,
    STATIC,
    TSAMP,
    make_candidate,
    write_per_candidate,
    write_shard,
)

from frost_tools.schema import (
    CutoutFile,
    CutoutStore,
    cand_key,
    read_manifest,
    rebin_fraction,
)


@pytest.mark.core
def test_consolidated_row(shard, cands):
    with CutoutStore(shard) as store:
        assert len(store) == 4
        cut = store.read(2)
        np.testing.assert_array_equal(cut.ft, cands[2]["ft"])
        np.testing.assert_array_equal(cut.dmt, cands[2]["dmt"])
        np.testing.assert_array_equal(cut.full, cands[2]["full"])
        assert cut.zerodm is None
        assert "\x00" not in cut.cand_id
        assert cut.cand_id.endswith("_b01_0000002")
        assert cut.band == pytest.approx((1400.0, F_HIGH))
        assert cut.full_band == pytest.approx((F_LOW, F_HIGH))
        assert not cut.is_full_band
        assert store.read(1).is_full_band
        assert store.read(1).beam["source_name"] == "FRB"
        assert cut.beam["source_name"] == "J0000+0000"
        assert cut.dms()[cut.dm_row] == pytest.approx(cut.dm)
        assert store.columns["width_ms"][3] == pytest.approx(64 * TSAMP * 1e3)


def test_half_precision_reads_as_float32(tmp_path, cands):
    path = write_shard(tmp_path / "h.h5", cands, dtype=np.float16)
    cut = CutoutFile(path).read(0)
    assert cut.ft.dtype == cut.dmt.dtype == cut.full.dtype == np.float32
    np.testing.assert_allclose(cut.ft, cands[0]["ft"], rtol=1e-3, atol=1e-6)


def test_two_planes_and_zero_dm(tmp_path, cands):
    path = write_shard(
        tmp_path / "z.h5", cands, full=False, zerodm=True, mode="full"
    )
    cut = CutoutFile(path).read(0)
    assert cut.full is None
    np.testing.assert_array_equal(cut.zerodm, cands[0]["zerodm"])
    # Every plane shows the whole band, whatever band was strongest.
    assert cut.band == pytest.approx((F_LOW, F_HIGH))


@pytest.mark.parametrize("ascending", [False, True])
def test_masks_fall_in_frequency(tmp_path, cands, ascending):
    path = write_shard(tmp_path / "m.h5", cands, ascending=ascending)
    with CutoutFile(path) as file:
        one, two = file.read(0), file.read(1)
    # Beam 1 spans epochs 0 and 1; the top 12 channels are masked in one of
    # them, epoch 2 is not part of it. Two channels make a row.
    expected = np.zeros(NCHANS)
    expected[500:512] = 0.5
    expected[list(STATIC)] = 1.0
    rows = expected[::-1].reshape(256, 2).mean(axis=1)
    np.testing.assert_allclose(one.mask_full, rows, atol=1e-6)
    assert one.mask[0] == 0.5  # the band's top edge
    # Beam 2 lost the lower half of the band in both.
    assert two.mask_full[128:].min() == 1.0
    assert two.mask_full[:126].max() == 0.0
    # The sub-band's plane has one channel per row.
    assert len(one.mask) == 256
    np.testing.assert_allclose(one.mask, expected[256:][::-1], atol=1e-6)


def test_rebin_conserves_the_masked_share():
    rng = np.random.default_rng(3)
    for n in (100, 256, 1000):
        share = (rng.random(n) < 0.3).astype(float)
        rows = rebin_fraction(share, 256)
        assert rows.mean() == pytest.approx(share.mean(), abs=1e-6)
    # Fewer channels than rows: each fills the rows it covers.
    np.testing.assert_allclose(
        rebin_fraction(np.array([1.0, 0.0]), 4), [1, 1, 0, 0]
    )


@pytest.mark.core
def test_per_candidate(tmp_path, cands):
    path = write_per_candidate(tmp_path / "x_1.h5", cands[0], beam=2)
    with CutoutStore(tmp_path) as store:
        cut = store.read(0)
        assert store.beams() == [2]
        assert store.columns["snr_best"][0] == 33.0
    assert cut.path == path
    assert cut.cand_id == "x_1"
    assert (cut.width, cut.tfactor_ft) == (12, cands[0]["tfactor_ft"])
    assert cut.band == pytest.approx((1400.0, F_HIGH))
    assert cut.full_band == pytest.approx((F_LOW, F_HIGH))
    assert cut.assumed == ()


def test_file_with_fetch_attributes_only(tmp_path, rng):
    cand = make_candidate(rng, dm=100.0, width=8, level=0, span="fetch")
    path = write_per_candidate(tmp_path / "y.h5", cand, bare=True)
    cut = CutoutFile(path).read()
    assert "DM axis" in cut.assumed
    assert cut.dm_axis[0] == 0.0
    assert cut.dms()[128] == pytest.approx(100.0)
    assert cut.dm_pivot_mhz == pytest.approx(F_HIGH)
    assert cut.tsamp_ft == pytest.approx(4 * TSAMP)  # half the width
    assert cut.full_band is None


def test_catalogue_supplies_the_band_edges(tmp_path, cands):
    path = write_per_candidate(tmp_path / "w.h5", cands[0], bare=True)
    assert CutoutFile(path).read().full_band is None
    table = tmp_path / "t.csv"
    table.write_text(
        "candidate,dm_best,snr_best,width_best,full_f_low,full_f_high\n"
        f"w.h5,300,9,12,{F_LOW},{F_HIGH}\n"
    )
    with CutoutStore(table) as store:
        cut = store.read(0)
    assert cut.full_band == (F_LOW, F_HIGH)
    assert not cut.is_full_band


def test_manifest_has_the_last_word(run):
    assert [n for _, n in read_manifest(run / "c_cutouts.manifest")] == [3, 1]
    for source in (run, run / "c_cutouts.manifest"):
        with CutoutStore(source) as store:
            assert len(store) == 4
            assert store.locate(3) == (run / "c_cutouts_0001.h5", 0)
            assert store.columns["cand_uid"].tolist() == [0, 1, 2, 3]


def test_directories_in_depth(tmp_path, run, cands):
    deep = run / "a" / "b"
    deep.mkdir(parents=True)
    write_per_candidate(deep / "p.h5", cands[0])
    with CutoutStore(tmp_path, recursive=True) as store:
        assert len(store) == 5
    with pytest.raises(FileNotFoundError, match="--recursive"):
        CutoutStore(tmp_path)


def test_same_file_twice_counts_once(shard):
    with CutoutStore([shard, shard.parent]) as store:
        assert len(store) == 4


@pytest.mark.core
def test_catalogue_of_paths_and_rows(tmp_path, run, cands):
    write_per_candidate(tmp_path / "one.h5", cands[0])
    path = tmp_path / "all.csv"
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "candidate",
                "shard",
                "shard_idx",
                "dm_best",
                "snr_best",
                "width_best",
                "votes",
                "prob_a",
                "h5_path",
            ]
        )
        out.writerow(
            ["one.h5", "gone.h5", 5, 300, 9, 12, 1, 0.75, tmp_path / "one.h5"]
        )
        out.writerow(["", "run/c_cutouts_0000.h5", 2, "", "", "", 0, 0.1, ""])
    with CutoutStore(path) as store:
        assert len(store) == 2
        assert store.read(0).cand_id == "one"
        assert store.columns["snr_best"].tolist() == [9.0, 48.0]
        np.testing.assert_array_equal(store.read(1).ft, cands[2]["ft"])
        assert [s["prob_a"] for s in store.scores] == ["0.75", "0.1"]
    path.write_text("shard,shard_idx\ngone.h5,1\n")
    with pytest.raises(FileNotFoundError, match=r"all\.csv:2"):
        CutoutStore(path)


def test_only_finished_rows(tmp_path, cands):
    path = write_shard(tmp_path / "n.h5", cands)
    with h5py.File(path, "a") as f:
        f.attrs["n_valid"] = 2
    with CutoutStore(path) as store:
        assert len(store) == 2
        with pytest.raises(IndexError):
            store.read(2)


def test_refuses_other_files(tmp_path):
    with h5py.File(tmp_path / "o.h5", "w") as f:
        f["x"] = 1
    with pytest.raises(ValueError, match="not a cutout file"):
        CutoutStore(tmp_path / "o.h5")
    with pytest.raises(FileNotFoundError):
        CutoutStore(tmp_path / "none.h5")


def test_cand_key():
    assert cand_key("/a/b/cand_dm_1.25_b01.h5") == "cand_dm_1.25_b01"
    assert cand_key("cand_dm_1.25") == "cand_dm_1.25"


def test_names_hold_no_directories(shard):
    with h5py.File(shard, "a") as f:
        f["candidates/cand_id"][0] = b"../../evil"
        f["candidates/cand_id"][1] = b"/etc/evil"
    with CutoutStore(shard) as store:
        assert store.cand_ids[:2] == ["evil", "evil"]
        assert store.read(0).cand_id == "evil"


@pytest.mark.core
def test_lower_sub_band_is_timed_at_the_top_of_the_whole(tmp_path, rng):
    cand = make_candidate(
        rng, dm=300.0, width=12, level=1, span="zoomed", band=(1200.0, 1400.0)
    )
    path = write_per_candidate(tmp_path / "low.h5", cand)
    # `tcand` is at 1400 MHz, where the pulse is later than at 1600.
    expected = 1.0 - (K * 300.0 * (1400.0**-2 - F_HIGH**-2))
    with CutoutStore(path) as store:
        assert store.columns["tcand_s"][0] == pytest.approx(expected)
        assert store.read(0).meta["tcand_s"] == pytest.approx(expected)
    # An export has the time at the top of the whole band already.
    with h5py.File(path, "a") as f:
        del f.attrs["schema_version"], f.attrs["tsamp_ft_out_s"]
    with CutoutStore(path) as store:
        assert store.columns["tcand_s"][0] == 1.0


def test_run_that_stopped_before_its_first_column(tmp_path, cands):
    path = write_shard(tmp_path / "c.h5", cands)
    with h5py.File(path, "a") as f:
        f.attrs["n_valid"] = 0
        del f["candidates"]
        f.create_group("candidates")
    whole = write_shard(tmp_path / "d.h5", cands)
    with CutoutStore([path, whole]) as store:
        assert len(store) == 4
        np.testing.assert_array_equal(store.read(0).ft, cands[0]["ft"])
    table = tmp_path / "t.csv"
    table.write_text("shard,shard_idx\nc.h5,0\n")
    with pytest.raises(ValueError, match="no candidates"):
        CutoutStore(table)


@pytest.mark.parametrize("name", ["data_dm_time", "beams"])
def test_refuses_incomplete_files(shard, name):
    with h5py.File(shard, "a") as f:
        del f[name]
    with pytest.raises(ValueError, match="cutout file"):
        CutoutStore(shard)


def test_refuses_columns_of_different_lengths(shard):
    with h5py.File(shard, "a") as f:
        del f["candidates/members"]
        f["candidates/members"] = np.zeros(2, np.uint32)
    with pytest.raises(ValueError, match="different lengths"):
        CutoutStore(shard)


@pytest.mark.parametrize("row", [-1, 4])
@pytest.mark.parametrize("known", [False, True])
def test_catalogue_row_outside_the_file(tmp_path, shard, row, known):
    table = tmp_path / "t.csv"
    values = "x,1,2,3" if known else ",,,"
    table.write_text(
        "shard,shard_idx,cand_id,dm_best,snr_best,width_best\n"
        f"{shard.name},{row},{values}\n"
    )
    with pytest.raises(ValueError, match="no candidate"):
        CutoutStore(table)


def test_file_adds_what_a_catalogue_of_it_left_out(tmp_path, shard):
    table = tmp_path / "t.csv"
    table.write_text(f"shard,shard_idx\n{shard.name},2\n")
    with CutoutStore([table, shard]) as store:
        assert store.row_of.tolist() == [2, 0, 1, 3]
        assert store.columns["cand_uid"].tolist() == [2, 0, 1, 3]


def test_manifest_names_may_have_spaces(tmp_path):
    path = tmp_path / "x.manifest"
    path.write_text("# file\tcandidates\nmy run_0000.h5\t3\n")
    assert read_manifest(path) == [(tmp_path / "my run_0000.h5", 3)]


def test_closed_store_stays_closed(shard):
    store = CutoutStore(shard)
    store.close()
    with pytest.raises(ValueError, match="closed"):
        store.read(0)


def test_refuses_a_file_without_sampling_time(tmp_path, cands):
    path = write_per_candidate(tmp_path / "x.h5", cands[0])
    with h5py.File(path, "a") as f:
        f.attrs["tsamp"] = np.nan
    with pytest.raises(ValueError, match="tsamp"):
        CutoutStore(path)
