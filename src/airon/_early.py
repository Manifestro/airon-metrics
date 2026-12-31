"""Files of `$AIRON_OUTPUT` uploaded while the command still works.

Waiting for the end means that nobody can look at the first results of a long job, and that a stop
or a crash loses all of them. So the agent looks at the folder now and then and uploads what is
finished: a file that has not changed for a while. A file of lines that keeps growing (a jsonl, a
log) is uploaded as it is every few minutes. Nothing here can fail the job: what did not go early
goes after the command, where an error counts.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import _log
from ._checkpoints import NoStorage, NotStored, store
from ._transport import Client

SCAN = 20.0  # seconds between two looks at the folder
QUIET = 45.0  # a file that has not changed for this long is finished
AGAIN = 5 * 60.0  # a file that goes on changing is uploaded again at most this often
WORKERS = 4
# Files people read while they grow; half of any other file is of no use to anyone.
LINES = {".jsonl", ".ndjson", ".csv", ".tsv", ".txt", ".log", ".md"}
UNFINISHED = (".tmp", ".temp", ".part", ".partial", ".incomplete", ".lock")

# What a file looks like from outside: the same signature, the same content.
Signature = tuple[int, int, int, int]


def signature(file: Path) -> Signature:
    stat = file.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


def files_in(folder: Path) -> list[Path]:
    """Every result file under the folder, in order."""
    return sorted(p for p in folder.rglob("*") if p.is_file() and not p.is_symlink())


def _working(relative: Path) -> bool:
    """A name that says the file is not a result yet: hidden, or named as unfinished."""
    return any(part.startswith(".") for part in relative.parts) or relative.name.lower().endswith(
        UNFINISHED
    )


class Saver:
    """Uploads the folder's finished files on background threads until it is closed. `sent` says
    what is stored: path inside the folder -> what the file looked like."""

    def __init__(self, client: Client, folder: Path) -> None:
        self._client = client
        self._folder = folder
        self._ended = threading.Event()
        self._lock = threading.Lock()
        self._seen: dict[str, tuple[Signature, float]] = {}  # the look of a file, since when
        self._next: dict[str, float] = {}  # not again before
        self._busy: set[str] = set()
        self._pool = ThreadPoolExecutor(WORKERS, thread_name_prefix="airon-early")
        self._thread = threading.Thread(target=self._loop, name="airon-early", daemon=True)
        self.sent: dict[str, Signature] = {}

    def start(self) -> None:
        self._thread.start()

    def close(self, timeout: float | None = None) -> None:
        """No more new uploads; waits for those under way, so none of them can replace a newer
        file afterwards."""
        self._ended.set()
        until = None if timeout is None else time.monotonic() + timeout
        self._thread.join(timeout)
        while True:
            with self._lock:
                if not self._busy:
                    break
            if until is not None and time.monotonic() >= until:
                break
            time.sleep(0.05)
        self._pool.shutdown(wait=False)

    def _loop(self) -> None:
        pause = SCAN
        while not self._ended.wait(pause):
            began = time.monotonic()
            try:
                self._look()
            except Exception as exc:  # a folder changing under our feet; the next look is soon
                _log.warn_once("early-look", f"could not look at the results: {exc}")
            # Hundreds of thousands of files take a while to look at: do it more rarely then.
            pause = max(SCAN, 20 * (time.monotonic() - began))

    def _look(self) -> None:
        now = time.monotonic()
        for file in files_in(self._folder):
            relative = file.relative_to(self._folder)
            name = relative.as_posix()
            if _working(relative):
                continue
            try:
                looks = signature(file)
            except OSError:
                continue  # gone meanwhile
            before = self._seen.get(name)
            if before is None or before[0] != looks:
                self._seen[name] = (looks, now)
            quiet = now - self._seen[name][1] >= QUIET
            grows = before is not None and file.suffix.lower() in LINES
            with self._lock:
                if (
                    not (quiet or grows)
                    or self.sent.get(name) == looks
                    or name in self._busy
                    or now < self._next.get(name, 0.0)
                ):
                    continue
                self._busy.add(name)
            self._pool.submit(self._one, file, name)

    def _one(self, file: Path, name: str) -> None:
        began = time.monotonic()
        try:
            if self._ended.is_set():
                return
            looks = signature(file)
            store(
                self._client,
                file,
                name,
                kind="output",
                step=0,
                early=True,
                halt=self._ended.is_set,  # closed: the upload after the command tries again
            )
            if signature(file) == looks:  # else it changed on the way: what is stored is mixed
                with self._lock:
                    self.sent[name] = looks
        except FileNotFoundError:
            pass  # the script deleted it: not a result
        except NoStorage:
            self._ended.set()
        except (NotStored, OSError) as exc:
            _log.warn_once("early", f"a result could not be uploaded early ({exc}); it goes later")
        except Exception as exc:
            _log.warn_once("early", f"a result could not be uploaded early: {exc}")
        finally:
            took = time.monotonic() - began
            with self._lock:
                self._next[name] = time.monotonic() + max(AGAIN, 20 * took)
                self._busy.discard(name)
