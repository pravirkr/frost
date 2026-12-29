import json
import re

import numpy as np
import pytest
from conftest import F_HIGH, make_candidate, write_per_candidate, write_shard

from frost_tools import cli_plot
from frost_tools.analytics import diagnose
from frost_tools.catalog import LabelStore
from frost_tools.plotter import (
    Style,
    _Plot,
    gallery_item,
    render,
    save_plot,
)
from frost_tools.schema import CutoutFile

PNG = b"\x89PNG"


def drawn(cut, **style):
    """The plot's panels by what they show."""
    plot = _Plot(cut, diagnose(cut), Style(dpi=40, **style), None, "")
    plot.banner()
    plot.table()
    plot.context()
    ft = plot.pulse()
    plot.dm_time(ft)
    return plot, ft


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("full", [True, False])
@pytest.mark.parametrize("dark", [True, False])
def test_every_kind_of_file(tmp_path, cands, dtype, full, dark):
    path = write_shard(
        tmp_path / "a.h5", cands, dtype=dtype, full=full, zerodm=full
    )
    with CutoutFile(path) as file:
        for row in range(len(file)):
            out = tmp_path / f"{row}.png"
            thumb = save_plot(
                file.read(row), out, Style(dpi=40, dark=dark), thumbnail=True
            )
            assert out.read_bytes().startswith(PNG)
            assert thumb.startswith(b"\xff\xd8")


def test_per_candidate_and_bare(tmp_path, cands):
    for bare in (False, True):
        path = write_per_candidate(
            tmp_path / f"{bare}.h5", cands[0], bare=bare
        )
        fig = render(CutoutFile(path).read(), Style(dpi=40))
        words = " ".join(t.get_text() for t in fig.texts)
        assert ("Assumed" in words) == bare


def test_axes_point_the_right_way(shard, cands):
    cut = CutoutFile(shard).read(0)
    plot, ft = drawn(cut)
    images = {
        ax.get_ylabel(): ax.images[0] for ax in plot.fig.axes if ax.images
    }
    image = ft.images[0]
    assert image.origin == "upper"
    assert image.get_extent()[2:] == pytest.approx([1400.0, F_HIGH])
    np.testing.assert_array_equal(image.get_array(), cands[0]["ft"].T)
    dmt = images["DM (pc/cc)"]
    assert dmt.origin == "lower"
    low, high = dmt.get_extent()[2:]
    assert low < cut.dm_axis[0] < cut.dm < cut.dm_axis[1] < high
    # The candidate's bin is centred on 0.
    left, right = image.get_extent()[:2]
    assert left + (128.5 * (right - left) / 256) == pytest.approx(0.0)


@pytest.mark.core
@pytest.mark.parametrize("row", [0, 1])  # a sub-band, the whole band
def test_full_band_marks_the_band_shown(shard, row):
    cut = CutoutFile(shard).read(row)
    plot, _ = drawn(cut)
    ax = next(
        a for a in plot.fig.axes if a.get_title("left").startswith("Full")
    )
    assert ax.get_ylabel() == "Frequency (MHz)"
    assert ax.get_ylim() == pytest.approx(cut.full_band)
    (bar,) = ax.patches
    assert (bar.get_y(), bar.get_y() + bar.get_height()) == cut.band


def test_time_axes_are_shared_only_at_equal_bins(tmp_path, rng):
    for dm, coarse in ((5.0, False), (2000.0, True)):
        cand = make_candidate(rng, dm=dm, width=2, level=0, span="fetch")
        path = write_shard(tmp_path / f"{coarse}.h5", [cand], span="fetch")
        cut = CutoutFile(path).read(0)
        assert cut.coarse_dmt == coarse
        plot, ft = drawn(cut)
        dmt = next(
            ax for ax in plot.fig.axes if ax.get_ylabel() == "DM (pc/cc)"
        )
        shared = ft.get_shared_x_axes().joined(ft, dmt)
        assert shared != coarse
        assert ("coarse dt" in dmt.get_xlabel()) == coarse


def test_candidate_at_dm_zero(tmp_path, rng):
    cand = make_candidate(rng, dm=0.0, width=4, level=0, span="fetch")
    path = write_shard(tmp_path / "0.h5", [cand], span="fetch")
    save_plot(CutoutFile(path).read(0), tmp_path / "0.png", Style(dpi=40))


def test_empty_planes(tmp_path, cands):
    blank = {k: np.zeros_like(cands[0][k]) for k in ("ft", "dmt", "full")}
    path = write_shard(tmp_path / "e.h5", [{**cands[0], **blank}])
    save_plot(CutoutFile(path).read(0), tmp_path / "e.png", Style(dpi=40))


# -- frost-plot -------------------------------------------------------------


def names(folder):
    """Numbers of the candidates plotted in a folder."""
    return sorted(int(p.stem[-7:]) for p in folder.glob("*.png"))


def batch(tmp_path, *args, out="plots"):
    code = cli_plot.main(
        ["batch", "--out-dir", str(tmp_path / out), "--dpi", "20"]
        + ["--workers", "1", *map(str, args)]
    )
    return code, tmp_path / out


@pytest.mark.core
def test_show(tmp_path, run, capsys):
    out = tmp_path / "one.png"
    code = cli_plot.main(
        ["show", str(run), "--index", "3", "--save", str(out), "--dpi", "20"]
    )
    assert code == 0
    assert out.read_bytes().startswith(PNG)
    assert cli_plot.main(["show", str(run), "--index", "4"]) == 2
    assert "there are 4 candidates" in capsys.readouterr().err


def test_batch_conditions(tmp_path, run):
    # S/N 50, 49, 48, 47; DM 300, 300, 50, 56.8; beams 1 2 1 1.
    for i, (args, expected) in enumerate(
        [
            ([], [0, 1, 2, 3]),
            (["--snr-min", 49], [0, 1]),
            (["--dm-min", 55, "--dm-max", 60], [3]),
            (["--beam", 2], [1]),
            (["--subband-only"], [0, 2]),
            (["--top", 2], [0, 1]),
            (["--repeat-dm", 54, "--dm-tol", 0.08], [2, 3]),
        ]
    ):
        code, out = batch(tmp_path, run, *args, out=str(i))
        assert code == 0
        assert names(out) == expected, args


def test_batch_scores_and_labels(tmp_path, run):
    with CutoutFile(run / "c_cutouts_0000.h5") as file:
        ids = list(file.columns()["cand_id"])
    for model, probs in (("a", (0.9, 0.2, 0.7)), ("b", (0.8, 0.1, 0.2))):
        lines = [
            f"{i},{name}.h5,{p},{float(p >= 0.5)}"
            for i, (name, p) in enumerate(zip(ids, probs, strict=True))
        ]
        (tmp_path / f"results_{model}.csv").write_text(
            "\n".join([",candidate,probability,label", *lines])
        )
    csvs = [
        "--fetch-csv",
        tmp_path / "results_a.csv",
        tmp_path / "results_b.csv",
    ]
    _, out = batch(tmp_path, run, *csvs, "--min-votes", 1, out="votes")
    assert names(out) == [0, 2]
    _, out = batch(tmp_path, run, *csvs, "--prob-min", 0.6, out="prob")
    assert names(out) == [0]
    code, _ = batch(tmp_path, run, "--prob-min", 0.6, out="none")
    assert code == 2

    labels = LabelStore(tmp_path / "l.sqlite")
    labels.set(ids[1], "real")
    labels.set(ids[2], "rfi")
    db = ["--labels-db", tmp_path / "l.sqlite"]
    _, out = batch(tmp_path, run, *db, "--labels", "real", out="real")
    assert names(out) == [1]
    _, out = batch(tmp_path, run, *db, "--labels", "unlabeled", out="todo")
    assert names(out) == [0, 3]
    labels.close()


@pytest.mark.core
def test_batch_in_processes_with_gallery(tmp_path, run):
    code = cli_plot.main(
        [
            "batch",
            str(run),
            "--out-dir",
            str(tmp_path / "g"),
            "--dpi",
            "20",
            "--workers",
            "2",
            "--html-gallery",
        ]
    )
    assert code == 0
    page = (tmp_path / "g" / "gallery.html").read_text()
    items = json.loads(re.search(r"const items=(\[.*?\]);\n", page)[1])
    assert len(items) == 4
    assert {i["href"] for i in items} == {
        p.name for p in (tmp_path / "g").glob("*.png")
    }


def test_one_bad_candidate_does_not_stop_a_batch(
    tmp_path, run, monkeypatch, capsys
):
    real = cli_plot.save_plot

    def save(cut, *args):
        if cut.cand_id.endswith("_0000001"):
            raise RuntimeError("broken")
        return real(cut, *args)

    monkeypatch.setattr(cli_plot, "save_plot", save)
    code, out = batch(tmp_path, run)
    assert code == 1
    assert names(out) == [0, 2, 3]
    assert "broken" in capsys.readouterr().err


def test_gallery_links_are_encoded(shard):
    with CutoutFile(shard) as file:
        cut = file.read(0)
    item = gallery_item(cut, "javascript:a#b?c%d.png", b"", {})
    assert item["href"] == "javascript%3Aa%23b%3Fc%25d.png"
