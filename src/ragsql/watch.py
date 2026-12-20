"""Keep a collection in step with a folder by polling it (`ragsql mcp --watch`, #82).

Polling needs no dependency and behaves the same on every OS. Each tick takes a snapshot
(path -> modification time and size) of the files `IgnoreRules` keeps; a change is applied
once the snapshot has been the same for two ticks in a row, so a burst of saves is ingested
once. Changed files are re-ingested one `INGEST` at a time (so one bad file cannot stop the
rest, and #79 re-embeds only changed chunks); deleted ones are removed with `DELETE`.
"""

from __future__ import annotations

import glob
import re
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TextIO

from ragsql.chunker import CODE_SUFFIXES
from ragsql.engine import Engine
from ragsql.ignore import IgnoreRules
from ragsql.office import OFFICE_SUFFIXES
from ragsql.parser import quote_sql_string

_COLLECTION_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Text formats the loaders read; anything else (images, archives, binaries) is skipped.
WATCH_SUFFIXES = frozenset(
    {".md", ".markdown", ".txt", ".rst", ".html", ".htm", ".jsonl", ".pdf"}
    | OFFICE_SUFFIXES
    | CODE_SUFFIXES
)

Snapshot = dict[str, tuple[int, int]]  # posix path relative to root -> (mtime_ns, size)


def _quote(text: str) -> str:
    return quote_sql_string(text)


class FolderWatcher:
    """Mirrors the indexable files under `root` into `collection` of `engine`.

    `engine.base_dir` must be `root`, so stored sources are paths relative to it.
    """

    def __init__(
        self,
        engine: Engine,
        root: str | Path,
        collection: str,
        *,
        lock: AbstractContextManager[object] | None = None,
        interval: float = 1.0,
        log: TextIO | None = None,
        suffixes: frozenset[str] = WATCH_SUFFIXES,
    ) -> None:
        if interval <= 0:
            raise ValueError(f"interval must be > 0, got {interval}")
        if not _COLLECTION_RE.fullmatch(collection):
            raise ValueError(f"Invalid collection name: {collection!r}")
        self.engine = engine
        self.root = Path(root).resolve()
        self.collection = collection
        self.rules = IgnoreRules(self.root)
        self.interval = interval
        self.suffixes = suffixes
        self._lock = lock if lock is not None else threading.RLock()
        self._log = log
        self._applied: Snapshot | None = None  # what the collection reflects
        self._pending: Snapshot | None = None  # last differing snapshot, waiting to settle
        self._failed: dict[str, tuple[int, int]] = {}  # path -> stamp that failed to ingest
        self._retry: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _say(self, message: str) -> None:
        if self._log is not None:
            self._log.write(f"[ragsql watch] {message}\n")
            self._log.flush()

    def snapshot(self) -> Snapshot:
        self.rules.reload()  # a .gitignore may have changed since the last tick
        snap: Snapshot = {}
        for rel in self.rules.walk():
            if Path(rel).suffix.lower() not in self.suffixes:
                continue
            try:
                st = (self.root / rel).stat()
            except OSError:  # deleted between the walk and the stat
                continue
            snap[rel] = (st.st_mtime_ns, st.st_size)
        return snap

    def _execute(self, sql: str) -> None:
        with self._lock:
            self.engine.execute(sql)

    def _stored_sources(self) -> set[str]:
        with self._lock:
            listing: Callable[[str], list[tuple[str, str]]] | None = getattr(
                self.engine.backend, "list_documents", None
            )
            return {source for _, source in listing(self.collection)} if listing else set()

    def apply(self, snap: Snapshot, previous: Snapshot | None) -> tuple[int, int, int]:
        """Make the collection reflect `snap`; returns (ingested, removed, failed)."""
        from ragsql.cli import EXPECTED_ERRORS

        if previous is None:  # first sync: compare only watched suffixes against the collection
            watched_stored = {
                s for s in self._stored_sources() if Path(s).suffix.lower() in self.suffixes
            }
            stale = watched_stored - set(snap)
            changed = sorted(snap)
        else:
            stale = set(previous) - set(snap)
            changed = sorted(rel for rel, stamp in snap.items() if previous.get(rel) != stamp)
        self._retry.clear()
        ingested = failed = 0
        for i, rel in enumerate(changed, 1):
            if self._stop.is_set():
                return ingested, 0, failed
            if self._failed.get(rel) == snap[rel]:
                continue  # already reported; retried once the file changes again
            try:
                self._execute(f"INGEST FROM {_quote(glob.escape(rel))} INTO {self.collection}")
            except EXPECTED_ERRORS as exc:
                # Transient I/O or provider errors (e.g. HTTP 429/503, booting Ollama) retry on
                # the next tick instead of permanently blacklisting the file.
                if isinstance(exc, (OSError, RuntimeError)):
                    self._retry.add(rel)
                else:
                    self._failed[rel] = snap[rel]
                failed += 1
                self._say(f"skipped {rel}: {exc}")
                continue
            self._failed.pop(rel, None)
            ingested += 1
            if previous is None and i % 100 == 0:
                self._say(f"indexed {i}/{len(changed)} files")
        removed = 0
        for rel in sorted(stale):
            if self._stop.is_set():
                return ingested, removed, failed
            self._failed.pop(rel, None)
            try:
                self._execute(f"DELETE FROM {self.collection} WHERE source = {_quote(rel)}")
                removed += 1
            except KeyError:  # the collection does not exist yet: nothing to remove
                pass
        if ingested or removed or failed:
            self._say(
                f"{self.collection}: {ingested} file(s) indexed, {removed} removed"
                + (f", {failed} failed" if failed else "")
            )
        return ingested, removed, failed

    def tick(self) -> bool:
        """One polling step; returns True when it changed the collection."""
        snap = self.snapshot()
        if self._applied is None:
            self.apply(snap, None)
            if not self._stop.is_set():
                self._record_applied(snap)
            return True
        if snap == self._applied:
            self._pending = None
            return False
        if snap != self._pending:  # still changing: wait one more tick for it to settle
            self._pending = snap
            return False
        self.apply(snap, self._applied)
        if not self._stop.is_set():
            self._record_applied(snap)
        return True

    def _record_applied(self, snap: Snapshot) -> None:
        applied = snap.copy()
        for rel in self._retry:
            if self._applied is not None and rel in self._applied:
                applied[rel] = self._applied[rel]
            else:
                del applied[rel]
        self._applied = applied
        self._pending = snap if self._retry else None

    def _run(self) -> None:
        from ragsql.cli import EXPECTED_ERRORS

        while not self._stop.is_set():
            try:
                self.tick()
            except EXPECTED_ERRORS as exc:  # keep watching; the next tick retries
                self._say(f"error: {exc}")
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="ragsql-watch", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
