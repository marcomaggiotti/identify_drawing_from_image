"""The diagram search: records from the database, embeddings, reranking, filters and the CLI."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from drawing_identifier.config import SearchConfig, load_config
from drawing_identifier.db.consensus import diagram_consensus, interpretation_key
from drawing_identifier.db.documents import Consensus, DiagramDoc, FileDoc, ImageRef, Interpretation, PageRef, TextZoneDoc
from drawing_identifier.index import HashNgramEmbedder
from drawing_identifier.search import DiagramSearch, HeuristicReranker, Query, SearchFilter, records_from_db
from drawing_identifier.search.embedders import make_embedder
from drawing_identifier.search.rerank import logic_match, word_overlap

SCROLL = "~[ [*x] (man x) ~[ (mortal x) ] ]"
CAT = "[*y] (cat y) ~[ (sleeps y) ]"


def _interp(tool: str, egif: str, origin: str = "vlm", note: str = "", fol: str = "") -> Interpretation:
    it = Interpretation(tool=tool, origin=origin, egif=egif, note=note, fol=fol, counts={"cuts": egif.count("~[")})
    it.key = interpretation_key(it)
    return it


def _image() -> ImageRef:
    return ImageRef(blob="x.png", width=10, height=10)


class FakeDB:
    """The three read methods search uses, over real document models (no SQLite, no images)."""

    def __init__(self):
        self.files, self.diagram_docs, self.zone_docs = [], {}, {}

    def add(self, name: str, words: list[str], interps: list[Interpretation]) -> DiagramDoc:
        f = FileDoc(id=f"f-{name}", fileId=f"f-{name}", name=name, sha256=name, original=_image(), page=PageRef(blob="p.png", width=10, height=10))
        zones = [TextZoneDoc(id=f"tz-{name}-{i}", fileId=f.id, bbox=[0, 0, 1, 1], consensus=Consensus(value=w, status="single")) for i, w in enumerate(words)]
        d = DiagramDoc(id=f"dg-{name}", fileId=f.id, label="D1", bbox=[0, 0, 1, 1], textZoneIds=[z.id for z in zones], interpretations=interps)
        d.consensus = diagram_consensus(interps)
        self.files.append(f)
        self.diagram_docs[f.id] = [d]
        self.zone_docs[f.id] = zones
        return d

    def list_files(self):
        return self.files

    def diagrams(self, file_id):
        return self.diagram_docs[file_id]

    def zones(self, file_id):
        return self.zone_docs[file_id]


@pytest.fixture
def db():
    """Three pages: the scroll every tool agrees on, a cat graph only one VLM read, and a flowchart."""
    fake = FakeDB()
    fake.add(
        "scroll",
        ["man", "mortal"],
        [
            _interp("pipeline", SCROLL, origin="analysis", fol="∀x (man(x) → mortal(x))"),
            _interp("vlm-check:qwen", "~[ [*z] (man z) ~[ (mortal z) ] ]", note="verdict: correct; kind: existential graph; meaning: Every man is mortal."),
            _interp("vlm-crop:smol", SCROLL),
        ],
    )
    fake.add("cat", ["cat", "sleeps"], [_interp("vlm:qwen", CAT, note="verdict: partly; meaning: Some cat does not sleep.")])
    fake.add("flow", ["start", "stop"], [_interp("vlm:qwen", "", note="verdict: none; kind: flowchart")])
    return fake


@pytest.fixture
def search(tmp_path):
    settings = SearchConfig(folder=str(tmp_path / "search"), embedder="hash", reranker="heuristic")
    return DiagramSearch.open(settings)


def test_records_carry_words_agreed_reading_meaning_and_trust(db):
    records = {r.file_name: r for r in records_from_db(db)}
    scroll = records["scroll"]
    assert scroll.words == ["man", "mortal"]
    assert scroll.status == "consensus" and scroll.egif and scroll.fol.startswith("∀x")
    assert scroll.meanings == ["Every man is mortal."] and scroll.kinds == ["existential graph"]
    assert scroll.counts["cuts"] == 2
    assert "meaning: Every man is mortal." in scroll.text() and "words: man, mortal" in scroll.text()
    assert records["cat"].status == "single" and records["flow"].kinds == ["flowchart"]


def test_refresh_embeds_only_what_changed_and_drops_deleted_diagrams(db, search):
    first = search.refresh(db)
    assert (first.added, first.updated, first.removed, first.total) == (3, 0, 0, 3)
    again = search.refresh(db)
    assert (again.added, again.updated, again.removed) == (0, 0, 0)
    db.diagram_docs["f-cat"][0].updatedAt = "2099-01-01T00:00:00+00:00"  # a new interpretation, say
    db.files = [f for f in db.files if f.id != "f-flow"]
    changed = search.refresh(db)
    assert (changed.updated, changed.removed, changed.total) == (1, 1, 2)
    reopened = DiagramSearch.open(SearchConfig(folder=str(search.store.dir.parent), embedder="hash", reranker="heuristic"))
    assert len(reopened.store.points) == 2, "the index is saved on disk"


def test_words_and_meaning_find_the_right_diagram(db, search):
    search.refresh(db)
    assert search.search("mortal man")[0].record.file_name == "scroll"
    assert search.search("cats sleeping")[0].record.file_name == "cat"
    assert search.search("Every man is mortal")[0].record.file_name == "scroll"


def test_a_graph_query_matches_the_same_graph_with_other_variables(db, search):
    search.refresh(db)
    hits = search.search("~[ [*a] (man a) ~[ (mortal a) ] ]")
    assert hits[0].record.file_name == "scroll" and hits[0].signals["logic"] == 1.0


def test_filters_restrict_the_results_and_an_empty_query_browses(db, search):
    search.refresh(db)
    agreed = SearchFilter(statuses=["consensus", "confirmed"])
    assert [h.record.file_name for h in search.search("", agreed)] == ["scroll"]
    assert search.search("cat sleeps", agreed) == [], "the cat graph is not agreed on, the scroll does not match"
    assert [h.record.file_name for h in search.search("", SearchFilter(kind="flow"))] == ["flow"]
    assert [h.record.file_name for h in search.search("", SearchFilter(min_cuts=2))] == ["scroll"]
    browse = search.search("")
    assert browse[0].record.file_name == "scroll", "the most trusted first"


def test_reranker_signals():
    record = SimpleNamespace(text=lambda: "words: man, mortal\nmeaning: Every man is mortal.")
    assert word_overlap(["mortals", "man"], record) == 1.0, "small spelling differences count"
    assert word_overlap(["can"], record) == 0.0, "short words must match exactly"
    q = Query.parse("the man is mortal")
    assert q.words == ["man", "mortal"] and q.canonical == ""
    assert Query.parse(SCROLL).canonical
    assert logic_match("a", "a") == 1.0 and logic_match("", "a") == 0.0 and 0 < logic_match("abcd", "abce") < 1


def test_trust_breaks_ties_between_equal_matches(db):
    reranker = HeuristicReranker()
    records = {r.file_name: r for r in records_from_db(db)}
    sure = reranker.score(Query.parse("x"), records["scroll"], 0.5)
    unsure = reranker.score(Query.parse("x"), records["cat"], 0.5)
    assert sure.score > unsure.score


def test_auto_embedder_falls_back_to_hashed_ngrams_without_the_model(monkeypatch):
    import drawing_identifier.search.embedders as embedders

    def missing(model_id):
        raise ImportError("no sentence-transformers")

    monkeypatch.setattr(embedders, "SentenceEmbedder", missing)
    assert isinstance(make_embedder(SearchConfig(embedder="auto")), HashNgramEmbedder)
    with pytest.raises(ImportError):
        make_embedder(SearchConfig(embedder="some/model"))


def test_search_a_real_database_from_the_command_line(tmp_path, capsys):
    from drawing_identifier.agents.orchestrator import Orchestrator
    from drawing_identifier.cli import main
    from drawing_identifier.db import DrawingDB

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        f"default_vlm: none\ndatabase:\n  url: sqlite:{tmp_path}/db.sqlite\n  blobs: {tmp_path}/blobs\n"
        f"search:\n  folder: {tmp_path}/search\n  embedder: hash\n  reranker: heuristic\n",
        encoding="utf-8",
    )
    cfg = load_config(str(cfg_file))
    img = np.full((500, 700, 3), 250, np.uint8)
    cv2.ellipse(img, (350, 250), (250, 150), 0, 0, 360, (20, 20, 20), 3)
    cv2.putText(img, "mortal", (280, 262), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), img)
    db = DrawingDB.open(cfg)
    f = db.save_analysis(Orchestrator(cfg).analyze(str(path)), path)
    d = db.diagrams(f.id)[0]
    db.add_human_interpretation(f.id, d.id, "~[ (mortal) ]")

    assert main(["db", "search", "mortal", "--config", str(cfg_file)]) == 0
    out = capsys.readouterr().out
    assert "1 diagrams indexed" in out and "page.png" in out and "confirmed" in out


def test_search_tab_renders_hits():
    from drawing_identifier.search import Hit
    from drawing_identifier.search.records import DiagramRecord
    from drawing_identifier.ui_search import results_markdown

    r = DiagramRecord(id="dg-1", file_id="f-1", file_name="page.png", label="D1", words=["man"], egif=SCROLL, meanings=["Every man is mortal."], status="consensus", agreement=1.0)
    md = results_markdown([Hit(record=r, score=0.9, signals={"words": 1.0})], ranked=True)
    assert "page.png · D1" in md and "meaning: Every man is mortal." in md and "words 1.00" in md
    assert "No diagram matches" in results_markdown([], ranked=True)
