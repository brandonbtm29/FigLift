"""Run automatic extraction off the GUI thread.

PyMuPDF documents are not thread-safe, so a job never touches the app's open :class:`PdfDocument`:
the worker opens its *own* copy of the PDF from its path, runs the job's function on it and closes it.
Jobs run one after another on a single daemon thread (so closing the window never waits for one), and
each result comes back to the GUI thread through a queued signal.

A job carries an ``owner`` token chosen by the caller (e.g. figure id + page + a sequence number). The
caller compares it with what's on screen when the result arrives and drops stale results; it can also
:meth:`Job.cancel` a job that hasn't started yet.
"""

from __future__ import annotations

import importlib
import itertools
import logging
import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, Signal

log = logging.getLogger(__name__)


def load_extractor(name: str):
    """``figlift.extract.<name>``, imported on first use (raises ImportError if it isn't there).

    Imported lazily so the app starts without the extractors and tests can put a stand-in module in
    ``sys.modules`` first."""
    return importlib.import_module(f"figlift.extract.{name}")


@dataclass
class Job:
    kind: str                                  # "axes", "series", "trace", "colors"
    fn: Callable[[Any], Any]                   # fn(doc) -> result, runs on the worker thread
    path: str
    owner: Any = None                          # caller's token to recognise stale results
    info: dict = field(default_factory=dict)   # anything the caller wants back with the result
    id: int = 0
    result: Any = None
    error: BaseException | None = None
    traceback: str = ""
    seconds: float = 0.0
    cancelled: bool = False
    thread_name: str = ""

    def cancel(self) -> None:
        self.cancelled = True


class _Bridge(QObject):
    done = Signal(object)


class ExtractionRunner(QObject):
    """A one-thread queue of extraction jobs. `finished(job)` arrives on the GUI thread."""

    finished = Signal(object)

    def __init__(self, parent=None, open_document: Callable[[str], Any] | None = None):
        super().__init__(parent)
        self._open = open_document or _open_pdf
        self._queue: queue.Queue[Job | None] = queue.Queue()
        self._ids = itertools.count(1)
        self._pending: set[int] = set()
        self._thread: threading.Thread | None = None
        self._bridge = _Bridge()
        self._bridge.done.connect(self._deliver)

    @property
    def busy(self) -> bool:
        return bool(self._pending)

    def submit(self, kind: str, path: str | Path, fn: Callable[[Any], Any], owner=None, **info) -> Job:
        job = Job(kind=kind, fn=fn, path=str(path), owner=owner, info=info, id=next(self._ids))
        self._pending.add(job.id)
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="figlift-extract", daemon=True)
            self._thread.start()
        self._queue.put(job)
        return job

    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            if not job.cancelled:
                self._run(job)
            try:
                self._bridge.done.emit(job)   # queued to the GUI thread
            except RuntimeError:              # the window was closed meanwhile
                return

    def _run(self, job: Job) -> None:
        job.thread_name = threading.current_thread().name
        t0 = time.perf_counter()
        try:
            doc = self._open(job.path)
            try:
                job.result = job.fn(doc)
            finally:
                close = getattr(doc, "close", None)
                if close is not None:
                    close()
        except Exception as exc:  # handed to the GUI thread and shown in plain words
            job.error = exc
            job.traceback = traceback.format_exc()
        job.seconds = time.perf_counter() - t0

    def _deliver(self, job: Job) -> None:
        self._pending.discard(job.id)
        if not job.cancelled:
            self.finished.emit(job)

    def wait(self, timeout: float = 10.0) -> bool:
        """Process events until every submitted job has been delivered (tests, scripts). False on timeout."""
        deadline = time.monotonic() + timeout
        while self._pending and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.002)
        QCoreApplication.processEvents()
        return not self._pending

    def stop(self) -> None:
        """Let the worker thread end after the current job (it's a daemon thread, so never waited for)."""
        self._queue.put(None)
        self._thread = None
        try:
            self._bridge.done.disconnect(self._deliver)
        except (RuntimeError, TypeError):
            pass
        self._pending.clear()


def _open_pdf(path: str):
    from ..pdf.document import PdfDocument

    return PdfDocument(path)
