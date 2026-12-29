import base64
import csv
import http.client
import io
import json
import socket
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest
from conftest import make_candidate, write_shard

from frost_tools.catalog import LabelStore, read_labels
from frost_tools.schema import CutoutStore
from frost_tools.viewer import (
    NO_DATA,
    CutoutSource,
    PngSource,
    Server,
    Viewer,
    encode_plane,
)


class Client:
    def __init__(self, port):
        self.http = http.client.HTTPConnection("127.0.0.1", port, timeout=20)

    def raw(self, method, path, body=None, **headers):
        self.http.request(method, path, body, headers)
        answer = self.http.getresponse()
        return answer.status, answer.headers, answer.read()

    def get(self, path, status=200):
        code, _, body = self.raw("GET", path)
        assert code == status, body
        return json.loads(body)

    def post(self, path, values, status=200):
        code, _, body = self.raw(
            "POST",
            path,
            json.dumps(values),
            **{"Content-Type": "application/json"},
        )
        assert code == status, body
        return json.loads(body)


@pytest.fixture
def serve(tmp_path):
    servers = []

    def start(source):
        labels = LabelStore(tmp_path / "labels.sqlite")
        viewer = Viewer(source, labels, tmp_path / "png")
        server = Server(viewer, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = Client(server.port)
        servers.append((server, viewer, client))
        return client

    yield start
    for server, viewer, client in servers:
        client.http.close()
        server.shutdown()
        server.server_close()
        viewer.close()


@pytest.fixture
def scored(tmp_path, run):
    with CutoutStore(run) as store:
        ids = store.cand_ids
    path = tmp_path / "fetch_summary.csv"
    path.write_text(
        "cand_id,prob_a,prob_b,votes\n"
        + "".join(
            f"{name},{a},{b},{v}\n"
            for name, a, b, v in zip(
                ids, (0.9, 0.1, 0.6), (0.7, 0.2, 0.1), (2, 0, 1), strict=False
            )
        )
    )
    return CutoutSource([run], [path])


@pytest.mark.core
def test_page_and_summary(serve, scored):
    client = serve(scored)
    code, headers, body = client.raw("GET", "/")
    assert code == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"frost-view" in body
    assert b"https://" not in body  # nothing from elsewhere
    summary = client.get("/api/summary")
    assert summary["total"] == 4
    assert summary["files"] == 2
    assert summary["beams"] == [1, 2]
    assert summary["models"] == ["a", "b"]
    assert summary["counts"] == {
        "real": 0,
        "rfi": 0,
        "ambiguous": 0,
        "unlabeled": 4,
    }


def test_list(serve, scored):
    client = serve(scored)

    def indices(query):
        rows = client.get(f"/api/list?{query}")["candidates"]
        return [row["idx"] for row in rows]

    assert indices("") == [0, 1, 2, 3]
    assert indices("order=asc") == [3, 2, 1, 0]
    assert indices("sort=dm_best&order=asc") == [2, 3, 0, 1]
    assert indices("snr_min=48.5") == [0, 1]
    assert indices("dm_min=55&dm_max=60") == [3]
    assert indices("beam=2") == [1]
    assert indices("votes_min=1") == [0, 2]
    assert indices("fetch_min=0.5") == [0]
    # Without a score: last, in either order.
    assert indices("sort=fetch_prob") == [0, 2, 1, 3]
    assert indices("sort=fetch_prob&order=asc") == [1, 2, 0, 3]
    row = client.get("/api/list")["candidates"][0]
    assert row["fetch_prob"] == 0.8
    assert row["votes"] == 2
    client.get("/api/list?sort=nothing", 400)
    client.get("/api/list?snr_min=x", 400)


def decode(plane):
    codes = np.frombuffer(base64.b64decode(plane["data"]), "<i2")
    values = plane["offset"] + (plane["scale"] * codes.astype(float))
    values[codes == NO_DATA] = np.nan
    return values.reshape(plane["shape"])


@pytest.mark.core
def test_candidate(serve, run, cands):
    client = serve(CutoutSource([run]))
    answer = client.get("/api/candidate/0")
    ft = decode(answer["planes"]["ft"])
    step = answer["planes"]["ft"]["scale"]
    np.testing.assert_allclose(ft, cands[0]["ft"].T, atol=step)
    np.testing.assert_allclose(
        decode(answer["planes"]["dmt"]), cands[0]["dmt"], atol=1e-3
    )
    assert "full" in answer["planes"]
    # The strongest band is the whole one: no second copy of it.
    assert "full" not in client.get("/api/candidate/1")["planes"]
    assert answer["curves"]["zerodm"] is None
    curve = np.frombuffer(
        base64.b64decode(answer["curves"]["dm_curve"]), "<f4"
    )
    assert curve.shape == (256,)
    assert dict(answer["facts"])["Source"] == "J0000+0000"
    client.get("/api/candidate/4", 404)
    client.get("/api/candidate/x", 404)
    client.get("/elsewhere", 404)


def test_plane_codes():
    plane = np.random.default_rng(0).standard_normal((8, 9)).astype("f4")
    plane[2, 3] = 0.0
    back = decode(json.loads(json.dumps(encode_plane(plane))))
    assert np.isnan(back[2, 3])
    keep = plane != 0
    np.testing.assert_allclose(back[keep], plane[keep], atol=1e-4)
    assert np.isnan(decode(encode_plane(np.zeros((2, 2), "f4")))).all()


@pytest.mark.core
def test_labels_survive(serve, tmp_path, scored, run):
    client = serve(scored)
    answer = client.post("/api/label", {"idx": 2, "label": "real"})
    assert answer["counts"]["real"] == 1
    client.post("/api/label", {"idx": 2, "label": "real", "note": 'a "b", c'})
    # A new label keeps the note.
    client.post("/api/label", {"idx": 2, "label": "ambiguous"})
    client.post("/api/label", {"idx": 0, "label": "rfi"})
    client.post("/api/label", {"idx": 0, "label": ""})
    assert client.get("/api/candidate/2")["note"] == 'a "b", c'
    rows = client.get("/api/list?label=ambiguous")["candidates"]
    assert [r["idx"] for r in rows] == [2]
    rows = client.get("/api/list?label=unlabeled")["candidates"]
    assert [r["idx"] for r in rows] == [0, 1, 3]

    # The database is complete as soon as the answer is there.
    with sqlite3.connect(tmp_path / "labels.sqlite") as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.execute("SELECT label, row_idx FROM labels").fetchall() == [
            ("ambiguous", 2)
        ]
    db.close()

    code, headers, body = client.raw("GET", "/api/export.csv")
    assert code == 200
    assert "attachment" in headers["Content-Disposition"]
    (row,) = csv.DictReader(io.StringIO(body.decode()))
    assert row["label"] == "ambiguous"
    assert row["note"] == 'a "b", c'
    assert row["fetch_prob"] == "0.35"
    assert row["cand_uid"] == "2"
    # The export is a catalogue and a label file.
    out = tmp_path / "export.csv"
    out.write_bytes(body)
    with CutoutStore(out) as store:
        assert store.cand_ids == [row["cand_id"]]
        assert store.locate(0)[1] == 2
    assert read_labels(out) == {row["cand_id"]: "ambiguous"}
    assert read_labels(tmp_path / "labels.sqlite") == read_labels(out)

    # A new session finds them.
    again = serve(CutoutSource([run]))
    assert again.get("/api/summary")["counts"]["ambiguous"] == 1


def test_same_candidate_in_two_files(serve, tmp_path, cands):
    paths = [write_shard(tmp_path / f"{x}.h5", cands) for x in "ab"]
    client = serve(CutoutSource(paths))
    answer = client.post("/api/label", {"idx": 1, "label": "real"})
    assert answer["counts"]["real"] == 2
    rows = client.get("/api/list?label=real")["candidates"]
    assert [r["idx"] for r in rows] == [1, 5]


def test_bad_requests(serve, run):
    client = serve(CutoutSource([run]))
    client.post("/api/label", {"idx": 0, "label": "pulsar"}, 400)
    client.post("/api/label", {"idx": "0", "label": "real"}, 400)
    client.post("/api/label", {"idx": 9, "label": "real"}, 404)
    client.post("/api/label", [1], 400)
    client.post("/api/nothing", {}, 404)
    code, _, _ = client.raw(
        "POST", "/api/label", '{"idx": 0, "label": "real"}'
    )
    assert code == 400  # not declared as JSON
    assert client.get("/api/summary")["counts"]["unlabeled"] == 4
    # A page elsewhere that points its own name at this machine.
    code, _, _ = client.raw("GET", "/api/summary", Host="example.org")
    assert code == 403


def test_listens_here_only(tmp_path, run):
    viewer = Viewer(CutoutSource([run]), LabelStore(tmp_path / "x.sqlite"))
    server = Server(viewer, 0)
    assert server.server_address[0] == "127.0.0.1"
    server.server_close()
    viewer.close()


@pytest.mark.core
def test_save_png(serve, tmp_path, run):
    client = serve(CutoutSource([run]))
    path = client.post("/api/save_png/3", {})["path"]
    assert path.startswith(str(tmp_path / "png"))
    plain = Path(path).read_bytes()
    assert plain.startswith(b"\x89PNG")
    client.post("/api/save_png/3", {"cmap": "inferno_r"})
    assert Path(path).read_bytes() != plain
    client.post("/api/save_png/3", {"cmap": "none"}, 400)
    client.post("/api/save_png/3", {"cmap": ["inferno"]}, 400)


def test_many_readers_at_once(serve, tmp_path, rng):
    cands = [
        make_candidate(rng, dm=100.0 + i, width=4, level=0, span="zoomed")
        for i in range(12)
    ]
    path = write_shard(tmp_path / "many.h5", cands)
    first = serve(CutoutSource([path]))
    port, wrong = first.http.port, []

    def read(offset):
        client = Client(port)
        for i in range(24):
            index = (i + offset) % 12
            answer = client.get(f"/api/candidate/{index}")
            if answer["axes"]["dm"] != 100.0 + index:
                wrong.append(index)
            client.post("/api/label", {"idx": index, "label": "rfi"})
        client.http.close()

    threads = [threading.Thread(target=read, args=(k,)) for k in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong
    assert first.get("/api/summary")["counts"]["rfi"] == 12


def test_png_directory(serve, tmp_path):
    folder = tmp_path / "plots"
    folder.mkdir()
    names = ["cand_tcand_1.5_dm_100.250_snr_9.500_b02_0000000", "other"]
    for name in names:
        (folder / f"{name}.png").write_bytes(b"\x89PNG" + name.encode())
    scores = tmp_path / "results_a.csv"
    scores.write_text(f",candidate,probability,label\n0,{names[0]}.h5,0.9,1\n")
    client = serve(PngSource(folder, [scores]))
    assert client.get("/api/summary")["kind"] == "png"
    rows = client.get("/api/list")["candidates"]
    assert [r["cand_id"] for r in rows] == names
    assert (rows[0]["snr_best"], rows[0]["dm_best"]) == (9.5, 100.25)
    assert (rows[0]["beam_id"], rows[0]["votes"]) == (2, 1)
    assert rows[1]["snr_best"] is None
    link = client.get("/api/candidate/1")["png"]
    code, headers, body = client.raw("GET", link)
    assert (code, headers["Content-Type"]) == (200, "image/png")
    assert body == b"\x89PNGother"
    client.post("/api/label", {"idx": 1, "label": "ambiguous"})
    assert client.get("/api/summary")["counts"]["ambiguous"] == 1
    client.post("/api/save_png/0", {}, 400)


def test_plane_codes_of_extreme_ranges():
    # A narrow range far from 0, a tiny one, a flat plane, the widest.
    rng = np.random.default_rng(1)
    draw = rng.random((8, 9), dtype="f4")
    largest = np.finfo("f4").max
    for plane in (
        1.0e6 + draw,
        1.0e-36 * (1.0 + draw),
        np.full((2, 2), 7.5, "f4"),
        np.array([[-largest, largest]], "f4"),
    ):
        plane = plane.astype("f4")
        code = encode_plane(plane)
        np.testing.assert_allclose(
            decode(code), plane, rtol=1e-6, atol=code["scale"]
        )


@pytest.mark.core
def test_scores_that_are_no_numbers(serve, tmp_path, run):
    with CutoutStore(run) as store:
        ids = store.cand_ids
    path = tmp_path / "fetch_summary.csv"
    path.write_text(
        "cand_id,prob_a,prob_b\n"
        f"{ids[0]},nan,0.9\n{ids[1]},inf,\n{ids[2]},x\n"
    )
    client = serve(CutoutSource([run], [path]))
    assert client.get("/api/candidate/0")["probs"] == {"b": 0.9}
    assert client.get("/api/candidate/1")["probs"] == {}
    assert client.get("/api/candidate/2")["probs"] == {}


def test_requests_the_server_cannot_delimit(serve, run):
    client = serve(CutoutSource([run]))
    body = '{"idx": 0, "label": "real"}'
    for header in (
        "Content-Length: x",
        "Content-Length: -1",
        "Content-Length: 999999",
        "Transfer-Encoding: chunked",
    ):
        with socket.create_connection(
            ("127.0.0.1", client.http.port), timeout=20
        ) as link:
            link.sendall(
                "POST /api/label HTTP/1.1\r\nHost: localhost\r\n"
                f"Content-Type: application/json\r\n{header}\r\n"
                f"\r\n{body}".encode()
            )
            # One answer, and the end: the body is not the next request.
            with link.makefile("rb") as stream:
                answer = stream.read()
        assert answer.startswith(b"HTTP/1.1 400 "), header
        assert answer.count(b"HTTP/1.1") == 1, header
    assert client.get("/api/summary")["counts"]["unlabeled"] == 4


def test_names_and_origins(serve, run):
    client = serve(CutoutSource([run]))
    port = client.http.port
    code, _, _ = client.raw("GET", "/api/summary", Host=f"LOCALHOST:{port}")
    assert code == 200
    for origin in ("https://example.org", "null"):
        code, _, _ = client.raw("GET", "/api/summary", Origin=origin)
        assert code == 403, origin
    code, _, _ = client.raw(
        "POST",
        "/api/label",
        '{"idx": 0, "label": "real"}',
        Origin=f"http://localhost:{port}",
        **{"Content-Type": "Application/JSON; charset=utf-8"},
    )
    assert code == 200


def test_browsers_keep_a_png_until_it_changes(serve, tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"\x89PNG")
    client = serve(PngSource(tmp_path))
    link = client.get("/api/candidate/0")["png"]
    _, headers, _ = client.raw("GET", link)
    assert headers["Cache-Control"].startswith("private")
    path.write_bytes(b"\x89PNG again")
    assert client.get("/api/candidate/0")["png"] != link


def test_label_files_that_are_none(tmp_path):
    for name, content in (
        ("a.sqlite", "text"),
        ("b.csv", "name,label\nx,real\n"),
    ):
        (tmp_path / name).write_text(content * 100)
        with pytest.raises(ValueError, match=name):
            read_labels(tmp_path / name)
