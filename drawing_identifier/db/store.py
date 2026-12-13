"""Where the documents are kept: a local SQLite file now, Azure Cosmos DB later, same interface.

Both stores behave like one Cosmos container: items are JSON objects identified by ``id`` within
a partition (``fileId``); an upsert replaces the whole item; every item gets the system fields
``_ts`` (seconds since 1970) and ``_etag`` (changes on every write, for optimistic concurrency).
The rest of the code only uses :class:`DocumentStore`, so moving to Azure is a matter of opening
``cosmos`` instead of ``sqlite:...`` (``drawid db push`` copies the local items there).

    store = open_store("sqlite:data/db/drawings.sqlite")   # local, no extra package
    store = open_store("cosmos")                           # COSMOS_ENDPOINT + COSMOS_KEY from the environment
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from .documents import PARTITION_KEY_PATH

_FIELD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# One SQLite file is prepared once per process (table, index, WAL mode) and shares one write lock
# between every store opened on it: the web UI opens the database from several threads at once
# when the Database tab loads, and switching a file to WAL while another connection uses it fails
# with "database is locked" (seen on Windows).
_PREPARE_LOCK = threading.Lock()
_PREPARED: set[str] = set()
_WRITE_LOCKS: dict[str, threading.Lock] = {}
BUSY_TIMEOUT_S = 30  # how long a connection waits for another one's write before giving up
PREPARE_ATTEMPTS = 5  # tries to create the table / switch to WAL while another process holds the file


class PreconditionFailed(Exception):
    """The item changed since it was read (its ``_etag`` no longer matches): read it again, then retry."""


def _check_field(name: str) -> str:
    """Only plain field names may be used in a filter: they end up inside the query text."""
    if not _FIELD.match(name):
        raise ValueError(f"not a valid field name: {name!r}")
    return name


def strip_system(item: dict[str, Any]) -> dict[str, Any]:
    """The item without Cosmos system fields (``_ts``, ``_etag``, ``_rid``...), which the server sets itself."""
    return {k: v for k, v in item.items() if not k.startswith("_")}


class DocumentStore(ABC):
    """A Cosmos-container-like store of JSON items, partitioned by ``fileId``."""

    partition_key_path = PARTITION_KEY_PATH

    @property
    def pk_field(self) -> str:
        """The partition key's field name (``fileId``), from its path (``/fileId``)."""
        return self.partition_key_path.strip("/")

    @abstractmethod
    def upsert(self, item: dict[str, Any], if_match: str | None = None) -> dict[str, Any]:
        """Insert or replace ``item``; with ``if_match`` only when its ``_etag`` is still that value."""

    @abstractmethod
    def read(self, item_id: str, pk: str) -> dict[str, Any] | None:
        """The item with this id in this partition, or None."""

    @abstractmethod
    def delete(self, item_id: str, pk: str) -> bool:
        """Delete one item; True when it existed."""

    @abstractmethod
    def query(self, pk: str | None = None, type: str | None = None, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Items of one partition (or all), of one ``type``, whose top-level fields equal ``where``."""

    def all(self) -> Iterator[dict[str, Any]]:
        """Every item in the store (used to export or copy the whole database)."""
        yield from self.query()

    def delete_partition(self, pk: str) -> int:
        """Delete every item of one file (one partition); returns how many were deleted."""
        items = self.query(pk=pk)
        for it in items:
            self.delete(it["id"], pk)
        return len(items)


# --------------------------------------------------------------------------- local SQLite
class SQLiteStore(DocumentStore):
    """The local database: one SQLite file, one table of JSON items (Python's built-in sqlite3).

    Why SQLite: no server and no install; one file to copy or back up; JSON functions to filter on
    fields; transactions so a crash never leaves half a write. The table mirrors a Cosmos
    container: the key is (partition, id) and the item is stored whole as JSON.
    """

    def __init__(self, path: str | Path, container: str = "items"):
        """Open (and create if needed) the database file; ``container`` names the logical container."""
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = container
        key = str(self.path)
        with _PREPARE_LOCK:
            self._lock = _WRITE_LOCKS.setdefault(key, threading.Lock())  # SQLite writes one at a time
            if key not in _PREPARED or not self.path.exists():  # deleted while running: prepare again
                self._prepare()
                _PREPARED.add(key)

    def _prepare(self) -> None:
        """Create the table and switch the file to WAL (readers then never wait for a writer).

        Done once per file and process; retried for a moment when another process holds the file.
        """
        for attempt in range(PREPARE_ATTEMPTS):
            try:
                with self._connect() as con:
                    con.execute(
                        "CREATE TABLE IF NOT EXISTS items ("
                        " container TEXT NOT NULL, pk TEXT NOT NULL, id TEXT NOT NULL, type TEXT,"
                        " body TEXT NOT NULL, ts INTEGER NOT NULL, etag TEXT NOT NULL,"
                        " PRIMARY KEY (container, pk, id))"
                    )
                    con.execute("CREATE INDEX IF NOT EXISTS items_type ON items (container, type)")
                con = sqlite3.connect(self.path, timeout=BUSY_TIMEOUT_S)
                try:
                    con.execute("PRAGMA journal_mode=WAL")  # stored in the file: once is enough
                finally:
                    con.close()
                return
            except sqlite3.OperationalError:
                if attempt == PREPARE_ATTEMPTS - 1:
                    raise
                time.sleep(0.2 * (attempt + 1))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A fresh connection per operation, committed (or rolled back on error) and closed after it.

        One connection per call is safe across the UI's threads and leaves no file handle open
        (Windows cannot move or back up a file that is still open).
        """
        con = sqlite3.connect(self.path, timeout=BUSY_TIMEOUT_S)
        try:
            with con:  # one transaction
                yield con
        finally:
            con.close()

    def upsert(self, item: dict[str, Any], if_match: str | None = None) -> dict[str, Any]:
        """Write the item whole, with new ``_ts`` / ``_etag``; checks ``if_match`` inside the same transaction."""
        pk = item.get(self.pk_field)
        if not item.get("id") or not pk:
            raise ValueError(f"an item needs 'id' and '{self.pk_field}'")
        body = strip_system(item)
        ts, etag = int(time.time()), uuid.uuid4().hex
        with self._lock, self._connect() as con:
            if if_match is not None:
                row = con.execute("SELECT etag FROM items WHERE container=? AND pk=? AND id=?", (self.container, pk, item["id"])).fetchone()
                if row is None or row[0] != if_match:
                    raise PreconditionFailed(f"{item['id']} changed since it was read")
            con.execute(
                "INSERT OR REPLACE INTO items (container, pk, id, type, body, ts, etag) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (self.container, pk, item["id"], body.get("type"), json.dumps(body, ensure_ascii=False), ts, etag),
            )
        return {**body, "_ts": ts, "_etag": etag}

    @staticmethod
    def _row(body: str, ts: int, etag: str) -> dict[str, Any]:
        """A stored row back to an item, with its system fields added like Cosmos does."""
        return {**json.loads(body), "_ts": ts, "_etag": etag}

    def read(self, item_id: str, pk: str) -> dict[str, Any] | None:
        """Point read by (partition, id), the cheapest read in Cosmos too."""
        with self._connect() as con:
            row = con.execute("SELECT body, ts, etag FROM items WHERE container=? AND pk=? AND id=?", (self.container, pk, item_id)).fetchone()
        return self._row(*row) if row else None

    def delete(self, item_id: str, pk: str) -> bool:
        """Delete one item; True when it was there."""
        with self._lock, self._connect() as con:
            cur = con.execute("DELETE FROM items WHERE container=? AND pk=? AND id=?", (self.container, pk, item_id))
        return cur.rowcount > 0

    def query(self, pk: str | None = None, type: str | None = None, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Filter by partition, type and equal top-level fields (``json_extract``); oldest first.

        Values are passed as parameters, field names are checked: nothing typed by a user can change
        the SQL.
        """
        sql = "SELECT body, ts, etag FROM items WHERE container=?"
        args: list[Any] = [self.container]
        if pk is not None:
            sql += " AND pk=?"
            args.append(pk)
        if type is not None:
            sql += " AND type=?"
            args.append(type)
        for k, v in (where or {}).items():
            if v is None:
                sql += f" AND json_extract(body, '$.{_check_field(k)}') IS NULL"
            else:
                sql += f" AND json_extract(body, '$.{_check_field(k)}') = ?"
                args.append(int(v) if isinstance(v, bool) else v)  # JSON true/false read back as 1/0
        sql += " ORDER BY json_extract(body, '$.createdAt'), id"
        with self._connect() as con:
            rows = con.execute(sql, args).fetchall()
        return [self._row(*r) for r in rows]


# --------------------------------------------------------------------------- Azure Cosmos DB
class CosmosStore(DocumentStore):
    """The same interface on an Azure Cosmos DB (NoSQL API) container, through the ``azure-cosmos`` SDK.

    The endpoint and key come from the environment (``COSMOS_ENDPOINT``, ``COSMOS_KEY``), never
    from a file in the project. The database and the container are created if missing, with the
    partition key ``/fileId``. ``container_client`` lets tests (or another SDK client) be passed in.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        key: str | None = None,
        database: str = "drawings",
        container: str = "items",
        container_client: Any = None,
    ):
        """Connect to Cosmos and open (creating if needed) the database and the container."""
        if container_client is not None:
            self._c = container_client
            return
        try:
            from azure.cosmos import CosmosClient, PartitionKey
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("Azure Cosmos DB needs the SDK: pip install azure-cosmos") from e
        endpoint = endpoint or os.environ.get("COSMOS_ENDPOINT")
        key = key or os.environ.get("COSMOS_KEY")
        if not endpoint or not key:
            raise RuntimeError("set COSMOS_ENDPOINT and COSMOS_KEY (e.g. in .env) to use Azure Cosmos DB")
        client = CosmosClient(endpoint, credential=key)
        db = client.create_database_if_not_exists(id=database)
        self._c = db.create_container_if_not_exists(id=container, partition_key=PartitionKey(path=self.partition_key_path))

    def upsert(self, item: dict[str, Any], if_match: str | None = None) -> dict[str, Any]:
        """``upsert_item``; with ``if_match`` the server refuses the write if the item changed meanwhile."""
        body = strip_system(item)
        if if_match is None:
            return self._c.upsert_item(body)
        try:
            from azure.core import MatchConditions

            return self._c.replace_item(item=body["id"], body=body, etag=if_match, match_condition=MatchConditions.IfNotModified)
        except Exception as e:  # azure.core.exceptions.ResourceModifiedError (HTTP 412)
            if getattr(e, "status_code", None) == 412:
                raise PreconditionFailed(f"{body['id']} changed since it was read") from e
            raise

    def read(self, item_id: str, pk: str) -> dict[str, Any] | None:
        """``read_item`` (a point read); None when the item does not exist (HTTP 404)."""
        try:
            return self._c.read_item(item=item_id, partition_key=pk)
        except Exception as e:  # azure.cosmos.exceptions.CosmosResourceNotFoundError
            if getattr(e, "status_code", None) == 404:
                return None
            raise

    def delete(self, item_id: str, pk: str) -> bool:
        """``delete_item``; False when it was already gone."""
        try:
            self._c.delete_item(item=item_id, partition_key=pk)
            return True
        except Exception as e:
            if getattr(e, "status_code", None) == 404:
                return False
            raise

    def query(self, pk: str | None = None, type: str | None = None, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """A parameterised Cosmos SQL query; single-partition when ``pk`` is given (cheaper)."""
        clauses, params = [], []
        if type is not None:
            clauses.append("c.type = @type")
            params.append({"name": "@type", "value": type})
        for i, (k, v) in enumerate((where or {}).items()):
            name = _check_field(k)
            if v is None:
                clauses.append(f"(NOT IS_DEFINED(c.{name}) OR IS_NULL(c.{name}))")
            else:
                clauses.append(f"c.{name} = @p{i}")
                params.append({"name": f"@p{i}", "value": v})
        q = "SELECT * FROM c" + (" WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY c.createdAt"
        kw: dict[str, Any] = {"partition_key": pk} if pk is not None else {"enable_cross_partition_query": True}
        return list(self._c.query_items(query=q, parameters=params, **kw))


# --------------------------------------------------------------------------- opening, export, copy
def open_store(url: str = "sqlite:data/db/drawings.sqlite", database: str = "drawings", container: str = "items") -> DocumentStore:
    """Open a store from a short url: ``sqlite:<file>`` (local) or ``cosmos`` (Azure, from the environment)."""
    if url.startswith("sqlite:"):
        return SQLiteStore(url[len("sqlite:"):], container)
    if url in ("cosmos", "azure", "cosmosdb"):
        return CosmosStore(database=database, container=container)
    raise ValueError(f"unknown database url {url!r}: use sqlite:<file> or cosmos")


def export_jsonl(store: DocumentStore, path: str | Path) -> int:
    """Write every item, one JSON object per line, without system fields.

    This is the format the Azure Cosmos DB data migration tools import directly, and a plain
    backup of the local database. Returns the number of items written.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as fh:
        for item in store.all():
            fh.write(json.dumps(strip_system(item), ensure_ascii=False) + "\n")
            n += 1
    return n


def import_jsonl(store: DocumentStore, path: str | Path) -> int:
    """Upsert every line of a JSONL export into ``store`` (restore a backup, or load into Cosmos)."""
    n = 0
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                store.upsert(json.loads(line))
                n += 1
    return n


def copy_items(src: DocumentStore, dst: DocumentStore, items: Iterable[dict[str, Any]] | None = None) -> int:
    """Copy items (all by default) from one store to another, e.g. the local database to Cosmos."""
    n = 0
    for item in items if items is not None else src.all():
        dst.upsert(item)
        n += 1
    return n
