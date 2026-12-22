"""``drawid db ...``: the drawings database from the command line.

    drawid db add page.jpg --analyse          # store a page (and its analysis: diagrams, text zones)
    drawid db list                             # files in the database
    drawid db show f-1a2b...                   # a file with its diagrams and text zones (JSON)
    drawid db zone f-1a2b... 120 80 460 130    # select a text zone (page pixels) and read it
    drawid db correct f-1a2b... tz-... "loves" # a person's reading of a zone
    drawid db export backup.jsonl              # every document, ready for Cosmos DB import
    drawid db push                             # copy the local database to Azure Cosmos DB
    drawid db index                            # bring the diagram search index up to date
    drawid db search "every man is mortal"     # find diagrams by words, meaning or graph
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .common import add_common, config_from


def _db(args):
    """Open the database named in the config (``database.url``, default the local SQLite file)."""
    from ..db import DrawingDB

    return DrawingDB.open(config_from(args))


def cmd_add(args) -> int:
    """Add files; with ``--analyse`` run the analysis first and store its diagrams and text zones."""
    db = _db(args)
    for path in args.images:
        print(_add_analysed(db, path) if args.analyse else _add_file(db, path))
    return 0


def _add_analysed(db, path: str) -> str:
    """Analyse a page, store it with its diagrams and text zones; returns the line to print."""
    from ..agents import Orchestrator

    res = Orchestrator(db.config).analyze(path)
    f = db.save_analysis(res, path)
    return f"{f.id}  {f.name}: analysed, {len(db.diagrams(f.id))} diagram(s), {len(db.zones(f.id))} text zone(s)"


def _add_file(db, path: str) -> str:
    """Store a page as it is; returns the line to print."""
    f = db.add_file(path)
    return f"{f.id}  {f.name}: added"


def cmd_list(args) -> int:
    """One line per file: id, name, status, diagrams and text zones."""
    db = _db(args)
    for f in db.list_files():
        print(f"{f.id}  {f.status:<8} {len(db.diagrams(f.id)):>3} diagram(s) {len(db.zones(f.id)):>4} zone(s)  {f.name}")
    print(json.dumps(db.stats()))
    return 0


def cmd_show(args) -> int:
    """Print a file's documents (the file, its diagrams, its text zones) as JSON."""
    print(json.dumps(_db(args).file_overview(args.file_id), indent=2, ensure_ascii=False))
    return 0


def cmd_zone(args) -> int:
    """Select a zone by its corners on the page image and read it with the engines (``--engines``)."""
    from ..db import NoEngineAvailable

    db = _db(args)
    zone = db.add_text_zone(args.file_id, args.box)
    engines = args.engines.split(",") if args.engines else None
    try:
        zone = db.process_text_zone(args.file_id, zone.id, selection=engines, read_all=args.all)
    except NoEngineAvailable as e:
        print(f"zone {zone.id} stored, not read: {e}")
        return 1
    print(json.dumps(zone.to_item(), indent=2, ensure_ascii=False))
    return 0


def cmd_correct(args) -> int:
    """Store a person's reading of a zone; the zone's consensus becomes ``confirmed``."""
    z = _db(args).correct_text(args.file_id, args.zone_id, args.text)
    print(f"{z.id}: {z.consensus.status} {z.consensus.value!r}")
    return 0


def cmd_export(args) -> int:
    """Write every document to a JSONL file (one per line, no system fields)."""
    from ..db import export_jsonl

    n = export_jsonl(_db(args).store, args.out)
    print(f"wrote {n} document(s) to {args.out}")
    return 0


def load_dotenv(path: str | Path = ".env") -> list[str]:
    """Read ``KEY=VALUE`` lines from a ``.env`` file into the environment.

    The launchers already do this; it is repeated here so ``drawid db push`` run from a plain
    terminal also finds ``COSMOS_ENDPOINT`` and ``COSMOS_KEY``. Variables already set win over the
    file, comments and blank lines are skipped, and surrounding quotes are removed. Returns the
    names that were set (never the values).
    """
    p = Path(path)
    if not p.is_file():
        return []
    names = []
    for key, value in filter(None, map(_env_entry, p.read_text(encoding="utf-8").splitlines())):
        if key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names


def _env_entry(line: str) -> tuple[str, str] | None:
    """``(key, value)`` of one ``.env`` line (``export`` prefix and quotes removed); None for comments and blanks."""
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, value = line.split("=", 1)
    key = key.strip().removeprefix("export ").strip()
    value = value.strip().strip('"').strip("'")
    return (key, value) if key and value else None


def cmd_push(args) -> int:
    """Copy every local document to Azure Cosmos DB (COSMOS_ENDPOINT / COSMOS_KEY from the environment).

    Upserts are idempotent: pushing twice updates instead of duplicating. Images stay in the local
    blob folder; upload it to Blob Storage with the same keys (e.g. ``azcopy copy data/db/blobs ...``).
    """
    from ..db import CosmosStore
    from ..db.store import copy_items

    load_dotenv()
    db = _db(args)
    d = db.config.database
    dst = CosmosStore(database=d.cosmos_database, container=d.cosmos_container)
    n = copy_items(db.store, dst)
    print(f"copied {n} document(s) to Cosmos DB {d.cosmos_database}/{d.cosmos_container}")
    return 0


def cmd_delete(args) -> int:
    """Delete a file and all its documents."""
    n = _db(args).delete_file(args.file_id)
    print(f"deleted {n} document(s)")
    return 0


def _search(args):
    """The database and its diagram search (``search`` settings of the config), index refreshed."""
    from ..search import DiagramSearch

    cfg = config_from(args)
    db = _db(args)
    search = DiagramSearch.open(cfg.search)
    print(f"{search.refresh(db).summary()} [{search.describe()}]")
    return search


def cmd_index(args) -> int:
    """Embed the diagrams that are new or changed since the last time, drop deleted ones."""
    _search(args)
    return 0


def cmd_search(args) -> int:
    """Print the best diagrams for the query: score, page, label, status, words and agreed reading."""
    from ..search import SearchFilter

    search = _search(args)
    filters = SearchFilter(statuses=args.status or [], file_id=args.file, kind=args.kind, min_cuts=args.min_cuts)
    hits = search.search(args.query, filters, args.limit)
    if not hits:
        print("no diagram matches")
    for hit in hits:
        r = hit.record
        print(f"{hit.score:.3f}  {r.file_name} {r.label}  [{r.status}]  words: {', '.join(r.words) or '-'}")
        print(f"       {r.egif or '(no agreed graph)'}" + (f"  — {r.meanings[0]}" if r.meanings else ""))
        print(f"       file {r.file_id}  diagram {r.id}  signals {hit.signals}")
    return 0


def register(sub) -> None:
    """Add ``drawid db <action>`` and its actions to the command line."""
    p = sub.add_parser("db", help="the drawings database (files, diagrams, text zones, consensus)")
    actions = p.add_subparsers(dest="db_cmd", required=True)
    for add in (_add_add, _add_list, _add_export, _add_push, _add_show, _add_zone, _add_correct, _add_delete, _add_index, _add_search):
        add(actions)


def _add_add(actions) -> None:
    """``drawid db add IMAGES... [--analyse]``."""
    a = actions.add_parser("add", help="add page images (optionally analysed)")
    a.add_argument("images", nargs="+")
    a.add_argument("--analyse", action="store_true", help="run the analysis and store diagrams and text zones")
    add_common(a)
    a.set_defaults(func=cmd_add)


def _add_list(actions) -> None:
    """``drawid db list``."""
    q = actions.add_parser("list", help="list the files")
    q.add_argument("--config")
    q.set_defaults(func=cmd_list)


def _add_export(actions) -> None:
    """``drawid db export OUT``."""
    q = actions.add_parser("export", help="export every document as JSONL")
    q.add_argument("--config")
    q.add_argument("out")
    q.set_defaults(func=cmd_export)


def _add_push(actions) -> None:
    """``drawid db push``."""
    q = actions.add_parser("push", help="copy the database to Azure Cosmos DB")
    q.add_argument("--config")
    q.set_defaults(func=cmd_push)


def _add_show(actions) -> None:
    """``drawid db show FILE_ID``."""
    s = actions.add_parser("show", help="a file with its diagrams and text zones")
    s.add_argument("file_id")
    s.add_argument("--config")
    s.set_defaults(func=cmd_show)


def _add_zone(actions) -> None:
    """``drawid db zone FILE_ID X0 Y0 X1 Y1``."""
    z = actions.add_parser("zone", help="select a text zone (page pixels x0 y0 x1 y1) and read it")
    z.add_argument("file_id")
    z.add_argument("box", nargs=4, type=float)
    z.add_argument("--engines", help="comma-separated engine ids (default: consensus.engines)")
    z.add_argument("--all", action="store_true", help="ask every engine instead of stopping at consensus")
    z.add_argument("--config")
    z.set_defaults(func=cmd_zone)


def _add_correct(actions) -> None:
    """``drawid db correct FILE_ID ZONE_ID TEXT``."""
    c = actions.add_parser("correct", help="a person's reading of a text zone")
    c.add_argument("file_id")
    c.add_argument("zone_id")
    c.add_argument("text")
    c.add_argument("--config")
    c.set_defaults(func=cmd_correct)


def _add_delete(actions) -> None:
    """``drawid db delete FILE_ID``."""
    d = actions.add_parser("delete", help="delete a file and its documents")
    d.add_argument("file_id")
    d.add_argument("--config")
    d.set_defaults(func=cmd_delete)


def _add_index(actions) -> None:
    """``drawid db index``."""
    q = actions.add_parser("index", help="bring the diagram search index up to date")
    q.add_argument("--config")
    q.set_defaults(func=cmd_index)


def _add_search(actions) -> None:
    """``drawid db search QUERY [--status S] [--file ID] [--kind K] [--min-cuts N] [--limit N]``."""
    q = actions.add_parser("search", help="find diagrams by their words, meaning or graph (EGIF)")
    q.add_argument("query", help='words ("mortal man"), a sentence, or a graph ("~[ (man x) ~[ (mortal x) ] ]"); "" lists')
    q.add_argument("--status", action="append", help="keep only this consensus status (repeatable)")
    q.add_argument("--file", help="only this file id")
    q.add_argument("--kind", help='only diagrams of this kind ("existential", "flowchart")')
    q.add_argument("--min-cuts", type=int, help="at least this many cuts in the agreed reading")
    q.add_argument("--limit", type=int, default=10)
    q.add_argument("--config")
    q.set_defaults(func=cmd_search)
