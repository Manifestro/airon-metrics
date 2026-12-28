"""Results stored with `airon.output()`: kept on disk until Airon has them.

`output()` copies the result into the outbox, a folder on this machine, and threads upload the
copies. A copy leaves the outbox only once it is stored, so whatever the process did (it ended
early, was killed, lost the network), what is still there was not delivered. The job's agent looks
into the outbox after the command: it uploads what is left, and fails the stage when something
cannot be delivered, so a job never ends well with results missing. Standard library only.

    <outbox>/waiting/<id>/<file>   copied, not stored yet; ids sort by time
    <outbox>/stored.jsonl          one line per stored result: {id, name, bytes}
    <outbox>/lost.jsonl            one line per result that could not even be copied: {id, name, why}
"""

from __future__ import annotations

import atexit
import itertools
import json
import os
import shutil
import tarfile
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from . import _checkpoints, _config, _log
from ._transport import Client

WORKERS = 8
# How long uploads may go without storing anything before the process, then the agent, gives up.
STALL = 10 * 60.0
AGENT_STALL = 30 * 60.0

_counter = itertools.count()


def _lines(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    found = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue  # cut short by a kill
        if isinstance(row, dict):
            found.append(row)
    return found


class Outbox:
    """The folder. Several processes may add to it and upload from it at once."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.waiting = root / "waiting"
        self.waiting.mkdir(parents=True, exist_ok=True)

    def _note(self, file: str, row: dict[str, Any]) -> None:
        # One short write in append mode: lines of several processes do not mix.
        raw = (json.dumps(row, ensure_ascii=False) + "\n").encode()
        fd = os.open(self.root / file, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, raw)
        finally:
            os.close(fd)

    def add(self, source: Path) -> str:
        """Copy a file, or pack a folder. Raises OSError when the disk will not take it."""
        name = source.name + (_checkpoints.TAR_SUFFIX if source.is_dir() else "")
        ident = f"{time.time_ns():020d}-{os.getpid()}-{next(_counter)}"
        making = self.root / "copying" / ident
        try:
            making.mkdir(parents=True)
            if source.is_dir():
                with tarfile.open(making / name, "w") as tar:
                    tar.add(source, arcname=source.name)
            else:
                shutil.copy2(source, making / name)
            making.rename(self.waiting / ident)  # whole, or not there
        except OSError as exc:
            shutil.rmtree(making, ignore_errors=True)
            try:
                self._note("lost.jsonl", {"id": ident, "name": name, "why": str(exc)})
            except OSError:
                pass
            raise
        return ident

    def file(self, ident: str) -> Path | None:
        """The waiting result; None when another process has stored it."""
        try:
            return next((self.waiting / ident).iterdir(), None)
        except OSError:
            return None

    def done(self, ident: str, name: str, size: int) -> None:
        self._note("stored.jsonl", {"id": ident, "name": name, "bytes": size})
        self.drop(ident)

    def drop(self, ident: str) -> None:
        shutil.rmtree(self.waiting / ident, ignore_errors=True)

    def left(self) -> list[str]:
        """What waits, oldest first."""
        try:
            return sorted(p.name for p in self.waiting.iterdir())
        except OSError:
            return []

    def stored(self) -> dict[str, dict[str, Any]]:
        """The stored results by name; a name stored twice counts once, as its newest."""
        found: dict[str, dict[str, Any]] = {}
        for row in _lines(self.root / "stored.jsonl"):
            name = str(row.get("name"))
            if name not in found or str(row.get("id")) > str(found[name].get("id")):
                found[name] = row
        return found

    def lost(self) -> dict[str, str]:
        """Results that could not be copied and were not stored later either: {name: why}."""
        stored = self.stored()
        return {
            str(row.get("name")): str(row.get("why"))
            for row in _lines(self.root / "lost.jsonl")
            if str(row.get("id")) > str(stored.get(str(row.get("name")), {}).get("id", ""))
        }


class Sender:
    """Uploads an outbox, several files at a time. Results of one name go in the order they were
    given, and one replaced by a newer before its turn is skipped: they share an address."""

    def __init__(self, client: Client, outbox: Outbox, workers: int = WORKERS) -> None:
        self.outbox = outbox
        self.failed: dict[str, str] = {}  # name -> why; these stay in the outbox
        self.moved = time.monotonic()
        self._client = client
        self._limit = workers
        self._change = threading.Condition()
        self._queue: deque[str] = deque()
        self._newest: dict[str, str] = {}  # name -> the newest id given
        self._busy: set[str] = set()  # names being uploaded
        self._working = 0
        self._threads = 0
        self._idle = 0

    def submit(self, ident: str) -> None:
        file = self.outbox.file(ident)
        if file is None:
            return
        with self._change:
            if self._newest.get(file.name, "") < ident:
                self._newest[file.name] = ident
            if not self._queue and not self._working:
                self.moved = time.monotonic()  # nothing was waiting: the clock starts now
            self._queue.append(ident)
            if self._idle < len(self._queue) and self._threads < self._limit:
                self._threads += 1
                threading.Thread(target=self._loop, name="airon-outputs", daemon=True).start()
            self._change.notify_all()

    def _loop(self) -> None:
        while True:
            with self._change:
                self._idle += 1
                while not self._queue:
                    self._change.wait()
                self._idle -= 1
                ident = self._queue.popleft()
                self._working += 1
            try:
                self._one(ident)
            except Exception as exc:  # never let one result stop the next
                _log.warn_once("output-upload", f"a result was not stored in Airon: {exc}")
            finally:
                with self._change:
                    self._working -= 1
                    self._change.notify_all()

    def _one(self, ident: str) -> None:
        file = self.outbox.file(ident)
        if file is None:
            return
        name = file.name
        with self._change:
            while name in self._busy:
                self._change.wait()
            if self._newest.get(name, "") > ident:
                self.outbox.drop(ident)
                return
            self._busy.add(name)
        try:
            size = file.stat().st_size
            _checkpoints.store(self._client, file, name, kind="output", moved=self._tick)
            self.outbox.done(ident, name, size)
            self.failed.pop(name, None)
            self._tick()
        except Exception as exc:
            if self.outbox.file(ident) is None:
                return  # another process stored it meanwhile
            self.failed[name] = str(exc)
            _log.warn_once("output-upload", f"a result was not stored in Airon: {exc}")
        finally:
            with self._change:
                self._busy.discard(name)
                self._change.notify_all()

    def _tick(self) -> None:
        self.moved = time.monotonic()

    def drain(
        self,
        stall: float,
        limit: float | None = None,
        stopping: Callable[[], bool] = lambda: False,
    ) -> bool:
        """Block until everything was tried. False when nothing moved for `stall` seconds, `limit`
        seconds passed, or `stopping` says so. Starts no thread: a process that ends calls it."""
        began = time.monotonic()
        with self._change:
            while self._queue or self._working:
                now = time.monotonic()
                if stopping() or now - self.moved > stall:
                    return False
                if limit is not None and now - began > limit:
                    return False
                self._change.wait(0.5)
        return True


# --- in the job's process -----------------------------------------------------------------------

_sender: Sender | None = None
_pid: int | None = None
_lock = threading.Lock()
_sources: dict[str, str] = {}


def output(path: str) -> bool:
    """Store a result file or folder of this job in Airon's store, under the job's outputs, where
    the merge stage and anyone with a key can read it; never deleted with old checkpoints. The
    file is copied at once and uploaded in the background, several at a time; the process waits
    for the uploads before it ends, and the job fails if one cannot be stored. Results are kept by
    file name: a second one of the same name replaces the first. Outside a job it does nothing and
    says so."""
    global _sender, _pid
    client = _checkpoints.job_client()
    if client is None:
        _log.warn_once("output-no-job", "airon.output() stores results only inside a job; ignored")
        return False
    source = Path(path)
    if not source.exists():
        _log.warn_once(f"output-missing-{path}", f"result {path} does not exist; not stored")
        return False
    with _lock:
        if _sender is None or _pid != os.getpid():  # threads do not survive a fork
            _sender = Sender(client, Outbox(_folder()))
            _pid = os.getpid()
            atexit.register(wait)
        sender = _sender
    where = str(source.resolve().parent)
    if _sources.setdefault(source.name, where) != where:
        _log.warn_once(
            f"output-name-{source.name}",
            f"two results are named {source.name}: the last one replaces the others in Airon",
        )
    try:
        ident = sender.outbox.add(source)
    except OSError as exc:
        _log.warn_once("output-copy", f"could not copy the result {path} for upload: {exc}")
        return False
    sender.submit(ident)
    return True


def _folder() -> Path:
    """The agent's outbox for this stage, which it checks after the command; else our own."""
    given = _config.env("AIRON_OUTBOX")
    return (
        Path(given)
        if given
        else Path(tempfile.mkdtemp(prefix="outbox-", dir=_checkpoints._staging_dir()))
    )


def wait() -> None:
    """Until this process's results are stored, or nothing moves any more."""
    if _sender is None or _pid != os.getpid():
        return
    given = _config.env("AIRON_CHECKPOINT_WAIT")
    done = _sender.drain(STALL, float(given) if given else None)
    left = len(_sender.outbox.left())
    if (left or not done) and not _config.env("AIRON_OUTBOX"):
        _log.warn_once("output-left", f"{left} result file(s) were not stored in Airon")


# --- in the job's agent ---------------------------------------------------------------------------


def deliver(
    client: Client,
    outbox: Outbox,
    say: Callable[[str], None],
    stopping: Callable[[], bool] = lambda: False,
) -> str | None:
    """After the command: upload what it left. Returns why results are missing, or None."""
    left = outbox.left()
    why: dict[str, str] = {}
    if left:
        say(f"airon: {len(left)} result file(s) are not uploaded yet; uploading them")
        stored = outbox.stored()
        sender = Sender(client, outbox)
        for ident in left:
            file = outbox.file(ident)
            if file is None:
                continue
            if str(stored.get(file.name, {}).get("id", "")) > ident:
                outbox.drop(ident)  # a newer one of this name is stored already
                continue
            sender.submit(ident)
        sender.drain(AGENT_STALL, stopping=stopping)
        for ident in outbox.left():
            if (file := outbox.file(ident)) is not None:
                why[file.name] = sender.failed.get(file.name, "the uploads stopped moving")
    for name, reason in outbox.lost().items():
        why.setdefault(name, f"could not be copied for upload: {reason}")
    if not why:
        return None
    names = sorted(why)
    shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    total = len(names) + len(set(outbox.stored()) - set(names))
    return (
        f"{len(names)} of {total} result files (airon.output) did not reach Airon: {shown} "
        f"({why[names[0]]})"
    )
