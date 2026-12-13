"""The drawings database: Cosmos-shaped documents, local store, consensus, zones and diagrams."""

import json

import cv2
import numpy as np
import pytest

from drawing_identifier.agents.orchestrator import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.db import CosmosStore, DrawingDB, NoEngineAvailable, SQLiteStore, export_jsonl, import_jsonl
from drawing_identifier.db.consensus import canonical_egif, diagram_consensus, text_consensus
from drawing_identifier.db.documents import Interpretation, PageRef, Reading
from drawing_identifier.db.repository import page_to_original
from drawing_identifier.db.store import PreconditionFailed
from drawing_identifier.transcription import CallableTranscriber
from drawing_identifier.vlm.backends import MockBackend
from drawing_identifier.config import VLMProfile


@pytest.fixture
def cfg(tmp_path):
    return load_config(overrides={"default_vlm": "none", "database": {"url": f"sqlite:{tmp_path}/db.sqlite", "blobs": str(tmp_path / "blobs")}})


def _page() -> np.ndarray:
    """Two nested ovals (a scroll) with a word in each, and a line of prose below."""
    img = np.full((600, 800, 3), 250, np.uint8)
    cv2.ellipse(img, (400, 230), (300, 170), 0, 0, 360, (20, 20, 20), 3)
    cv2.ellipse(img, (450, 250), (140, 80), 0, 0, 360, (20, 20, 20), 3)
    cv2.putText(img, "man", (170, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.putText(img, "mortal", (390, 262), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.putText(img, "All men are mortal", (150, 520), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    return img


def _scroll_answer(prompt, images):
    """A VLM that reads the scroll (coordinates 0-1000 of whatever image it is shown)."""
    if prompt.startswith("Analyse the hand drawing"):
        return {
            "is_drawing": True,
            "shapes": [
                {"id": "S1", "type": "ellipse", "bbox": [125, 100, 875, 670], "parent": None},
                {"id": "S2", "type": "ellipse", "bbox": [387, 283, 737, 550], "parent": "S1"},
            ],
            "texts": [
                {"id": "T1", "text": "man", "bbox": [212, 360, 300, 410], "inside": "S1"},
                {"id": "T2", "text": "mortal", "bbox": [487, 400, 650, 450], "inside": "S2"},
            ],
            "connections": [],
        }
    return {}


# --------------------------------------------------------------------------- store
def test_sqlite_store_behaves_like_a_cosmos_container(tmp_path):
    s = SQLiteStore(tmp_path / "x.sqlite")
    a = s.upsert({"id": "a", "fileId": "f1", "type": "textZone", "kind": "label", "createdAt": "1"})
    s.upsert({"id": "b", "fileId": "f1", "type": "diagram", "createdAt": "2"})
    s.upsert({"id": "c", "fileId": "f2", "type": "textZone", "kind": "text", "createdAt": "3"})
    assert a["_etag"] and a["_ts"]
    assert s.read("a", "f1")["kind"] == "label" and s.read("a", "f2") is None  # point read needs the partition
    assert [i["id"] for i in s.query(pk="f1")] == ["a", "b"]
    assert [i["id"] for i in s.query(type="textZone", where={"kind": "text"})] == ["c"]
    with pytest.raises(PreconditionFailed):  # optimistic concurrency, like Cosmos' If-Match
        s.upsert({"id": "a", "fileId": "f1", "type": "textZone"}, if_match="stale")
    s.upsert({"id": "a", "fileId": "f1", "type": "textZone", "kind": "x"}, if_match=s.read("a", "f1")["_etag"])
    with pytest.raises(ValueError):
        s.query(where={"kind') OR 1=1 --": 1})  # field names cannot inject SQL
    n = export_jsonl(s, tmp_path / "out.jsonl")
    lines = [json.loads(x) for x in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert n == 3 and not any(k.startswith("_") for line in lines for k in line)  # no system fields in the export
    assert s.delete_partition("f1") == 2 and len(s.query()) == 1
    t = SQLiteStore(tmp_path / "y.sqlite")
    assert import_jsonl(t, tmp_path / "out.jsonl") == 3 and len(t.query()) == 3


def test_cosmos_store_uses_the_sdk_calls_with_parameters():
    class FakeContainer:
        def __init__(self):
            self.items, self.queries = {}, []

        def upsert_item(self, body):
            self.items[(body["fileId"], body["id"])] = body
            return body

        def read_item(self, item, partition_key):
            if (partition_key, item) not in self.items:
                e = Exception("not found")
                e.status_code = 404
                raise e
            return self.items[(partition_key, item)]

        def delete_item(self, item, partition_key):
            self.items.pop((partition_key, item))

        def query_items(self, query, parameters, **kw):
            self.queries.append((query, parameters, kw))
            return [v for (pk, _), v in self.items.items() if kw.get("partition_key") in (None, pk)]

    c = FakeContainer()
    s = CosmosStore(container_client=c)
    s.upsert({"id": "a", "fileId": "f1", "type": "file", "_etag": "x"})
    assert "_etag" not in c.items[("f1", "a")]  # the server sets system fields itself
    assert s.read("a", "f1")["id"] == "a" and s.read("zz", "f1") is None
    s.query(pk="f1", type="diagram", where={"kind": "label"})
    q, params, kw = c.queries[-1]
    assert "c.type = @type" in q and "c.kind = @p0" in q and kw == {"partition_key": "f1"}
    assert {"name": "@type", "value": "diagram"} in params
    s.query(type="file")
    assert c.queries[-1][2] == {"enable_cross_partition_query": True}
    assert s.delete("a", "f1") is True


# --------------------------------------------------------------------------- consensus
def test_canonical_egif_ignores_variable_names_and_order():
    a = '[*x] [*y] (loves x y) (man x) ~[ (mortal x) ]'
    b = '[*u] [*w] (man u) (loves u w) ~[ (mortal u) ]'
    assert canonical_egif(a) == canonical_egif(b)
    assert canonical_egif('("?T12" x)') == canonical_egif('("?T7" x)')  # unread words compare equal
    assert canonical_egif("[*x] (man x)") != canonical_egif("[*x] (woman x)")


def test_text_consensus_votes_and_a_person_wins():
    r = [Reading(tool="tesseract:psm7", text="loves"), Reading(tool="vlm:qwen", text="loves", tier=1), Reading(tool="trocr:base", text="lover")]
    c = text_consensus(r)
    assert c.value == "loves" and c.status == "consensus" and "vlm:qwen" in c.supporters
    assert text_consensus(r[:1]).status == "single"
    c = text_consensus(r + [Reading(tool="human", text="loved", origin="human")])
    assert (c.value, c.status) == ("loved", "confirmed")


def test_diagram_consensus_between_tools():
    a = Interpretation(tool="pipeline", egif="[*x] (man x) ~[ (mortal x) ]")
    b = Interpretation(tool="vlm:qwen", egif="[*y] ~[ (mortal y) ] (man y)")
    c = Interpretation(tool="vlm:claude", egif="[*x] (woman x)")
    res = diagram_consensus([a, b, c])
    assert res.status == "consensus" and set(res.supporters) == {"pipeline", "vlm:qwen"}
    assert diagram_consensus([a, c]).status == "disputed"
    # the same model on the page and on the crop is one opinion, not two
    same = diagram_consensus([b, Interpretation(tool="vlm-crop:qwen", egif=b.egif)])
    assert same.status == "single"
    human = Interpretation(tool="human", origin="human", egif="[*x] (woman x)", weight=3.0)
    assert diagram_consensus([a, b, human]).status == "confirmed"


def test_page_boxes_map_back_onto_the_original_scan():
    page = PageRef(blob="x", width=400, height=300, rotation=90, crop=[10, 20, 600, 800], scale=0.5)
    # page 400x300 rotated 90 cw from 300x400 before rotation; top-left page corner = bottom-left before rotation
    x0, y0, x1, y1 = page_to_original([0, 0, 10, 10], page)
    assert x0 == pytest.approx(10, abs=0.5) and y1 == pytest.approx(20 + 399 / 0.5, abs=1)


# --------------------------------------------------------------------------- analysis -> documents
def test_save_analysis_files_diagrams_text_zones_and_interpretations(cfg, tmp_path):
    img = _page()
    path = tmp_path / "scroll.png"
    cv2.imwrite(str(path), img)
    vlm = MockBackend(VLMProfile(provider="mock", model="m"), name="mockvlm", responder=_scroll_answer)
    res = Orchestrator(cfg, vlm=vlm).analyze(str(path))
    db = DrawingDB.open(cfg)
    f = db.save_analysis(res, path)
    assert f.name == "scroll.png" and f.status == "analysed" and f.analysis["diagrams"] >= 1
    assert db.blobs.exists(f.original.blob) and db.blobs.exists(f.page.blob)
    ds = db.diagrams(f.id)
    assert ds, "the scroll is a diagram"
    d = ds[0]
    tools = {i.tool for i in d.interpretations}
    assert {"pipeline", "vlm:mockvlm"} <= tools
    vlm_it = next(i for i in d.interpretations if i.tool == "vlm:mockvlm")
    assert "(man" in vlm_it.egif and "~[" in vlm_it.egif and "mortal" in vlm_it.egif
    zones = db.zones(f.id)
    assert zones and any(z.diagramId == d.id for z in zones) and any(z.kind == "text" for z in zones)
    assert set(d.textZoneIds) == {z.id for z in zones if z.diagramId == d.id}

    # a second VLM reads the crop: it agrees with the first one -> consensus
    other = MockBackend(VLMProfile(provider="mock", model="m2"), name="othervlm", responder=_scroll_answer)
    d = db.interpret_diagram_with_vlm(f.id, d.id, other)
    assert d.consensus.status == "consensus" and {"vlm:mockvlm", "vlm-crop:othervlm"} <= set(d.consensus.supporters)

    # a person's work survives a new analysis of the same file
    user_zone = db.add_text_zone(f.id, [150, 490, 470, 535])
    db.correct_text(f.id, user_zone.id, "All men are mortal")
    db.add_human_interpretation(f.id, d.id, "[*x] (man x) ~[ (mortal x) ]")
    f2 = db.save_analysis(res, path)
    assert f2.id == f.id and len(db.list_files()) == 1
    kept = db.get_zone(f.id, user_zone.id)
    assert kept.consensus.status == "confirmed" and kept.consensus.value == "All men are mortal"
    d2 = db.get_diagram(f.id, d.id)
    assert d2.consensus.status == "confirmed" and any(i.tool == "vlm-crop:othervlm" for i in d2.interpretations)
    json.dumps(db.file_overview(f.id))  # everything is plain JSON, ready for Cosmos


def test_selecting_a_text_zone_reads_it_and_links_it_to_its_diagram(cfg, tmp_path):
    res = Orchestrator(cfg).analyze(_page())
    db = DrawingDB.open(cfg)
    f = db.save_analysis(res, name="page.png")
    d = db.diagrams(f.id)[0]
    engines = [
        CallableTranscriber("alpha", lambda im: ("mortal", 0.9), kind="ocr", weight=1.0),
        CallableTranscriber("beta", lambda im: ("mortal", 0.8), kind="ocr", weight=1.0),
        CallableTranscriber("gamma", lambda im: ("mortai", 0.6), weight=1.0),
    ]
    zone = db.select_text_zone(f.id, [380, 230, 500, 275], engines=engines, read_all=True)
    assert zone.consensus.value == "mortal" and zone.consensus.status == "consensus"
    assert {r.tool for r in zone.readings} == {"alpha", "beta", "gamma"}
    assert zone.diagramId == d.id and zone.id in db.get_diagram(f.id, d.id).textZoneIds
    assert db.blobs.exists(zone.crop.blob) and zone.bboxOriginal
    # reading again replaces each engine's old reading instead of adding a second vote
    zone = db.process_text_zone(f.id, zone.id, engines=engines[:1])
    assert sum(r.tool == "alpha" for r in zone.readings) == 1
    with pytest.raises(ValueError):
        db.add_text_zone(f.id, [10, 10, 10, 10])


def test_no_engine_is_reported_and_the_zone_is_kept(cfg, monkeypatch):
    db = DrawingDB.open(cfg)
    f = db.add_file(_page(), "blank.png")
    from drawing_identifier.transcription import engines as eng

    monkeypatch.setattr(eng, "select_engines", lambda *a, **k: eng.EngineSelection())
    monkeypatch.setattr("drawing_identifier.transcription.select_engines", lambda *a, **k: eng.EngineSelection())
    with pytest.raises(NoEngineAvailable):
        db.select_text_zone(f.id, [100, 100, 300, 200])
    assert len(db.zones(f.id)) == 1 and db.zones(f.id)[0].consensus.status == "no_answer"


def test_db_command_line(cfg, tmp_path, capsys):
    from drawing_identifier.cli import main

    yml = tmp_path / "c.yaml"
    yml.write_text(f"default_vlm: none\ndatabase:\n  url: sqlite:{tmp_path}/cli.sqlite\n  blobs: {tmp_path}/b\n")
    img = tmp_path / "p.png"
    cv2.imwrite(str(img), _page())
    assert main(["db", "add", str(img), "--analyse", "--config", str(yml)]) == 0
    out = capsys.readouterr().out
    fid = out.split()[0]
    assert fid.startswith("f-") and "diagram" in out
    assert main(["db", "list", "--config", str(yml)]) == 0
    assert main(["db", "export", str(tmp_path / "e.jsonl"), "--config", str(yml)]) == 0
    types = {json.loads(x)["type"] for x in (tmp_path / "e.jsonl").read_text().splitlines()}
    assert types == {"file", "diagram", "textZone"}


def test_push_reads_cosmos_settings_from_dotenv(tmp_path, monkeypatch):
    """`drawid db push` finds COSMOS_ENDPOINT / COSMOS_KEY in .env; variables already set win."""
    from drawing_identifier.cli.database import load_dotenv

    (tmp_path / ".env").write_text('# keys\nCOSMOS_ENDPOINT="https://acc.documents.azure.com:443/"\nexport COSMOS_KEY=abc==\nOTHER=from-file\n', encoding="utf-8")
    monkeypatch.delenv("COSMOS_ENDPOINT", raising=False)
    monkeypatch.delenv("COSMOS_KEY", raising=False)
    monkeypatch.setenv("OTHER", "already-set")
    names = load_dotenv(tmp_path / ".env")
    import os

    assert sorted(names) == ["COSMOS_ENDPOINT", "COSMOS_KEY"]
    assert os.environ["COSMOS_ENDPOINT"] == "https://acc.documents.azure.com:443/"
    assert os.environ["COSMOS_KEY"] == "abc=="
    assert os.environ["OTHER"] == "already-set"
    assert load_dotenv(tmp_path / "missing.env") == []


def test_sqlite_store_opened_from_many_threads_at_once(tmp_path):
    """The Database tab opens the store from several threads at once when it loads: none may fail."""
    import threading

    from drawing_identifier.db.store import SQLiteStore

    path = tmp_path / "fresh" / "drawings.sqlite"
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            store = SQLiteStore(path)
            store.upsert({"id": f"x{i}", "fileId": "f", "type": "file"})
            store.query(pk="f")
        except BaseException as e:  # noqa: BLE001 - collected for the assertion
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(SQLiteStore(path).query(pk="f")) == 16
