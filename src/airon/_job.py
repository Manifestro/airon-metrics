"""Running an airon.yaml: the stages one after another, each reported to Airon.

`airon run` uses this on any machine (a laptop, an own server); the machine agent on a rented
machine will use the same code. The server parses and validates the file; this side executes it.
See the server's docs/jobs.md for the contract.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, Any, Callable

from . import _io, _log
from ._checkpoints import PATIENCE
from ._early import Saver
from ._outbox import Outbox, deliver
from ._system import GpuReader, HostReader
from ._transport import RETRY, Client, Result, patient

# `run` is the work of a job that does not train (airon.yaml `type: run`): download, process,
# transcribe, compare models. A job has `train` or `run`, never both.
STAGES = (
    "clone",
    "setup",
    "data",
    "check",
    "test",
    "dry",
    "train",
    "run",
    "eval",
    "merge",
    "finish",
)
HEARTBEAT = 30.0
LOG_FLUSH = 2.0
LOG_BATCH = 500
# A progress bar redrawn in place goes to Airon at most this often.
REDRAW_EVERY = 5.0
STOP_GRACE = 30.0
# Console lines in one request: under the megabyte a request may have. Airon keeps this much of
# one line.
LOG_BYTES = 500_000
LOG_LINE = 20_000
# How long results may still be uploaded after a stop from Airon (it switches the machine off five
# minutes later), after a signal on this machine, and after a failure.
SAVE_STOPPED = 10 * 60.0
SAVE_INTERRUPTED = 60.0
SAVE_FAILED = 30 * 60.0

Say = Callable[[str], None]


def _say(text: str) -> None:
    # Flushed at once: the stage commands write straight to the terminal, and our lines must
    # appear in order with theirs.
    print(text, flush=True)


class JobFailed(Exception):
    """Something before the stages could not be done (no server, a refused file...)."""


def _plain(result: Result) -> str:
    data = result.data or {}
    return str(data.get("error") or result.message or result.outcome)


# --- git ------------------------------------------------------------------------------------------


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def repository(start: Path) -> dict[str, Any]:
    """Where the code is: the root of the git checkout (or the folder), commit, dirty, remote."""
    top = _git(start, "rev-parse", "--show-toplevel")
    root = Path(top) if top else start
    info: dict[str, Any] = {"root": root}
    if top:
        info["commit"] = _git(root, "rev-parse", "HEAD")
        info["dirty"] = bool(_git(root, "status", "--porcelain"))
        remote = _git(root, "remote", "get-url", "origin")
        if remote:
            # Credentials in a remote URL never leave the machine.
            info["remote"] = (
                remote.split("@", 1)[-1] if "://" in remote and "@" in remote else remote
            )
    return info


def fingerprint(command: str, root: Path, files: list[str]) -> str:
    """The stage's command and the content of its input files: same fingerprint, same result."""
    digest = hashlib.sha256(command.encode())
    for name in sorted(files):
        path = root / name
        digest.update(f"\0{name}\0".encode())
        try:
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        except OSError:
            digest.update(b"missing")
    return digest.hexdigest()[:32]


# --- shipping console lines -----------------------------------------------------------------------


class LogShipper:
    """Collects output lines and sends them to the job's run in batches, off the hot path."""

    def __init__(self, client: Client):
        self._client = client
        self._lines: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._sending = threading.Lock()  # one flush at a time, so lines keep their order
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="airon-job-logs", daemon=True)
        self.last_output = time.time()
        # The last line a command wrote to stderr: usually the line that says why it failed.
        self.last_error = ""
        # The stage the lines belong to, so Airon files a progress bar under the right one.
        self.stage: str | None = None
        self._redrawn: dict[str, float] = {}

    def start(self) -> None:
        self._thread.start()

    def add(self, stream: str, text: str, redraw: bool = False) -> None:
        self.last_output = time.time()
        if stream == "stderr" and text.strip() and not redraw and not text.startswith("::airon "):
            self.last_error = text.strip()[:500]
        line: dict[str, Any] = {"t": self.last_output, "stream": stream, "text": text[:LOG_LINE]}
        if self.stage:
            line["stage"] = self.stage
        if redraw:
            line["redraw"] = True
        with self._lock:
            self._lines.append(line)
            if len(self._lines) > 20_000:  # the server keeps the tail anyway
                del self._lines[:5_000]
            if len(self._lines) >= LOG_BATCH:
                self._wake.set()

    def redraw(self, stream: str, text: str) -> None:
        """A progress bar drawn again in place (a carriage return, no new line): Airon reads it
        for progress but does not keep it as a line. At most one every few seconds per stream."""
        now = time.time()
        self.last_output = now
        if not text.strip() or now - self._redrawn.get(stream, 0.0) < REDRAW_EVERY:
            return
        self._redrawn[stream] = now
        self.add(stream, text, redraw=True)

    def _batch(self) -> list[dict[str, Any]]:
        """The next lines to send: LOG_BATCH of them and LOG_BYTES at most."""
        with self._lock:
            size = count = 0
            for line in self._lines[:LOG_BATCH]:
                size += len(json.dumps(line["text"])) + 100
                if count and size > LOG_BYTES:
                    break
                count += 1
            batch, self._lines = self._lines[:count], self._lines[count:]
            return batch

    def flush(self) -> None:
        with self._sending:
            self._flush()

    def _flush(self) -> None:
        while True:
            batch = self._batch()
            if not batch:
                return
            result = self._client.request("POST", "/v1/job/logs", {"lines": batch}, timeout=15)
            if result.outcome == RETRY:  # Airon restarts or the network is away: keep them
                with self._lock:
                    self._lines = batch + self._lines
            if not result.ok:
                _log.warn_once("job-logs", f"could not send console lines: {_plain(result)}")
                return

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=5)
        self.flush()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(LOG_FLUSH)
            self._wake.clear()
            try:
                self.flush()
            except Exception:
                pass


def _pump(source: IO[bytes], sink: IO[bytes], stream: str, ship: LogShipper) -> None:
    """Copies a child's output to our own terminal as it comes (progress bars keep working) and
    hands complete lines, with carriage-return redraws collapsed, to the shipper."""
    pending = b""
    while True:
        chunk = source.read1(65536) if hasattr(source, "read1") else source.read(65536)
        if not chunk:
            break
        try:
            sink.write(chunk)
            sink.flush()
        except (OSError, ValueError):
            pass
        pending += chunk
        *lines, pending = pending.split(b"\n")
        for line in lines:
            ship.add(stream, line.rsplit(b"\r", 1)[-1].decode("utf-8", "replace").rstrip())
        if b"\r" in pending:
            # A bar redrawn in place: send its latest state now, not when the line ends, and
            # keep only that, however long the bar runs.
            drawn = [part for part in pending.split(b"\r") if part.strip()]
            if drawn:
                ship.redraw(stream, drawn[-1].decode("utf-8", "replace").rstrip())
            pending = pending.rsplit(b"\r", 1)[-1]
    if pending.strip():
        ship.add(stream, pending.rsplit(b"\r", 1)[-1].decode("utf-8", "replace").rstrip())


# --- the runner -----------------------------------------------------------------------------------


class Runner:
    """Executes one job on this machine. `run()` returns the process exit code."""

    def __init__(
        self,
        client: Client,
        job: dict[str, Any],
        root: Path,
        server_url: str,
        say: Say = _say,
        heartbeat: float = HEARTBEAT,
        source: dict[str, str] | None = None,
    ):
        self.client = client
        # On a machine Airon rented, where to clone the code from: {"url", "commit"}.
        self.source = source
        self.job = job
        self.spec: dict[str, Any] = job["spec"]
        self.root = root
        self.url = server_url
        self.say = say
        self.heartbeat_interval = heartbeat
        self.ship = LogShipper(client)
        self.child: subprocess.Popen[bytes] | None = None
        self.stopping = threading.Event()
        self.stop_why = ""
        self.save_until = 0.0  # after a stop: when to give up on uploads
        # The server takes results before the command is over, and gives a stopped job's machine
        # time to send them.
        self.early = job.get("early_outputs") is True and self.kind == "run"
        self.stage: str | None = None
        self._beat = threading.Thread(target=self._heartbeat, name="airon-job-beat", daemon=True)
        self._done = threading.Event()
        self._gpus = GpuReader()
        self._host = HostReader(str(root))
        # Next to the checkout, so a retry on the same machine keeps them.
        self.inputs_dir = root.parent / f"{root.name}-inputs"
        self.output_dir = root.parent / f"{root.name}-output"
        # The dry run's own $AIRON_OUTPUT: uploaded to the job's dry/ folder after each pass, so
        # what it printed or wrote can be read even when it failed.
        self.dry_dir = root.parent / f"{root.name}-dry-output"
        # Results a command stores with airon.output() wait here until Airon has them; what is
        # left after the command is uploaded by this agent (see _outbox.py).
        self.outbox_dir = root.parent / f"{root.name}-outbox"
        self.undelivered: str | None = None

    @property
    def kind(self) -> str:
        """train or run (airon.yaml `type`); a file without one trains."""
        return "run" if self.spec.get("type") == "run" else "train"

    def _emit(self, line: str) -> None:
        """A line for this machine's log and for Airon (progress lines become bars)."""
        self.say(line)
        self.ship.add("stdout", line)

    # -- talking to Airon --

    def _late(self) -> bool:
        """The job was stopped and its time to save results is over."""
        return self.stopping.is_set() and time.monotonic() >= self.save_until

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        result = patient(self.client, path, body, 30, PATIENCE, self.stopping.is_set)
        if not result.ok:
            raise JobFailed(f"Airon refused {path}: {_plain(result)}")
        return result.data or {}

    def report(self, stage: str, state: str, **extra: Any) -> None:
        self.ship.flush()  # the lines that explain a failure arrive before the failure
        body = {"stage": stage, "state": state, **{k: v for k, v in extra.items() if v is not None}}
        # A report lost to a restart of Airon would leave the job running for ever.
        result = patient(self.client, "/v1/job/stage", body, 30, PATIENCE, self._late)
        if not result.ok and result.status not in (401, 409):
            _log.warn_once(f"stage-{stage}", f"could not report {stage} {state}: {_plain(result)}")

    def machine(self) -> dict[str, Any]:
        gpus = [
            {
                "index": g.get("index"),
                "name": g.get("name"),
                "util_pct": g.get("util"),
                "mem_used_mb": g.get("mem_used"),
                "mem_total_mb": g.get("mem_total"),
            }
            for g in self._gpus.read()
        ]
        host = self._host.read()
        usage = shutil.disk_usage(self.root if self.root.exists() else self.root.parent)
        return {
            "host": platform.node(),
            "stage": self.stage,
            "gpus": gpus,
            "cpu_util_pct": host.get("cpu/util_pct"),
            "ram_used_mb": host.get("ram/used_mb"),
            "ram_total_mb": host.get("ram/total_mb"),
            "disk_free_gb": round(usage.free / 1e9, 1),
            "last_output_s": round(time.time() - self.ship.last_output, 1),
            "child_pid": self.child.pid if self.child else None,
        }

    def _heartbeat(self) -> None:
        while not self._done.wait(self.heartbeat_interval):
            try:
                result = self.client.request(
                    "POST", "/v1/job/heartbeat", self.machine(), timeout=15
                )
            except Exception:
                continue
            if result.status == 401 and not self._done.is_set():
                # The key was revoked: the job was ended elsewhere.
                self.stop("the job was ended in Airon", save=0)  # nothing can be sent any more
                continue
            for command in (result.data or {}).get("commands") or []:
                if command.get("action") == "stop":
                    self.stop("stopped from Airon")

    # -- processes --

    def stop(self, why: str, save: float = SAVE_STOPPED) -> None:
        """End the job. `save`: how many seconds its results may still be uploaded for."""
        if self.stopping.is_set():
            if save == 0:
                self.save_until = 0.0
            return
        self.stop_why = why
        self.save_until = time.monotonic() + save if save else 0.0
        self.stopping.set()
        self.say(f"airon: stopping ({why})")
        child = self.child
        if child is None or child.poll() is not None:
            return
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return

        def kill_later() -> None:
            try:
                child.wait(STOP_GRACE)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

        threading.Thread(target=kill_later, daemon=True).start()

    def environment(self, stage: str, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.spec.get("env") or {})
        env.update(
            {
                "AIRON_URL": self.url,
                "AIRON_API_KEY": self.job["token"],
                "AIRON_RUN_ID": self.job["run_id"],
                "AIRON_PROJECT": self.job["project"],
                "AIRON_EXPERIMENT": self.job["experiment"],
                "AIRON_JOB": self.job["job"],
                "AIRON_STAGE": stage,
                "AIRON_MODE": "online",
            }
        )
        env.pop("AIRON_RESUME", None)
        sources = self.spec.get("sources") or {}
        if sources.get("data"):
            env["AIRON_DATA"] = str(self.inputs_dir / "data")
        if sources.get("models"):
            env["AIRON_MODELS"] = str(self.inputs_dir / "models")
        if stage == "dry":
            env["AIRON_OUTPUT"] = str(self.dry_dir)
        elif self.kind == "run":
            env["AIRON_OUTPUT"] = str(self.output_dir)
        if stage not in ("clone", "setup"):
            env["AIRON_OUTBOX"] = str(self.outbox_dir)
            # An SDK from before the outbox gave up on its uploads after an hour and said nothing:
            # let it wait as long as the machine may live.
            env.setdefault("AIRON_CHECKPOINT_WAIT", str(48 * 3600))
        # The checkout's environment, when Airon set it up from the lock file.
        if stage not in ("clone", "setup") and self.source:
            env.update(_io.venv_env(self.root))
        # The runner announces every stage; the SDK's own "tracking run" lines would repeat it.
        # Its warnings still show.
        env.setdefault("AIRON_QUIET", "1")
        # Python's prints reach the log (and progress lines reach Airon) as they happen.
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.update(extra or {})
        return env

    def execute(
        self,
        stage: str,
        command: str,
        extra: dict[str, str] | None = None,
        cwd: Path | None = None,
        shown: str | None = None,
    ) -> int:
        """Runs one shell command of a stage and returns its exit code (negative: a signal)."""
        self.say(f"airon: {stage}: {shown or command}")
        self.undelivered = None
        shutil.rmtree(self.outbox_dir, ignore_errors=True)
        outbox = None if stage in ("clone", "setup") else Outbox(self.outbox_dir)
        child = subprocess.Popen(
            ["bash", "-eo", "pipefail", "-c", command],
            cwd=cwd or self.root,
            env=self.environment(stage, extra),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,  # its own process group, so a stop reaches every child
        )
        self.child = child
        self.ship.last_error = ""
        self.ship.stage = stage
        assert child.stdout is not None and child.stderr is not None
        pumps = [
            threading.Thread(
                target=_pump,
                args=(child.stdout, sys.stdout.buffer, "stdout", self.ship),
                daemon=True,
            ),
            threading.Thread(
                target=_pump,
                args=(child.stderr, sys.stderr.buffer, "stderr", self.ship),
                daemon=True,
            ),
        ]
        for pump in pumps:
            pump.start()
        ended = threading.Event()
        watch = threading.Thread(target=self._watch_outbox, args=(outbox, ended), daemon=True)
        if outbox is not None:
            watch.start()
        try:
            code = child.wait()
            for pump in pumps:
                pump.join(timeout=5)
            self.child = None
            if outbox is not None and not self._late():
                missing = deliver(self.client, outbox, self._emit, self._late)
                if missing:
                    self._emit(f"airon: {missing}")
                    if (
                        code == 0 and not self.stopping.is_set()
                    ):  # a command that failed by itself keeps its own reason
                        self.undelivered, code = missing, 1
        finally:
            ended.set()
            if outbox is not None:
                watch.join(timeout=5)  # its last line belongs to this stage
        if stage == "dry":
            self._keep_dry()
        return code

    def _watch_outbox(
        self, outbox: Outbox | None, ended: threading.Event, every: float = 10.0
    ) -> None:
        """How many results are stored of those given so far, as a bar of the stage."""
        said = (0, 0)
        while outbox is not None:
            last = ended.wait(every)
            done = len(outbox.stored())
            now = (done, done + len(outbox.left()))
            if now != said:
                said = now
                self._emit(f"::airon progress name=results done={now[0]} total={now[1]} unit=files")
            if last:
                return

    def _keep_dry(self) -> None:
        """Upload what the dry run left in its $AIRON_OUTPUT to the job's dry/ folder, before its
        result is reported. A failed upload is said, never fails the stage."""
        if not self.dry_dir.is_dir() or self.stopping.is_set():
            return
        try:
            sent = _io.upload_outputs(self.client, self.dry_dir, self._emit, prefix="dry/")
        except _io.TransferFailed as exc:
            self.say(f"airon: dry: its files could not be uploaded: {exc}")
            return
        if sent["files"]:
            self.say(f"airon: dry: {sent['files']} file(s) uploaded to the job's dry/ folder")

    # -- stages --

    def run(self, from_stage: str | None = None) -> int:
        self.ship.start()
        self._beat.start()
        previous = {
            sig: signal.signal(
                sig,
                # Asked a second time: end now, without waiting for the uploads.
                lambda signum, _: self.stop(
                    f"interrupted on this machine ({signal.Signals(signum).name})",
                    save=0 if self.stopping.is_set() else SAVE_INTERRUPTED,
                ),
            )
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            return self._stages(from_stage)
        finally:
            self._done.set()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            self.ship.close()

    def _stages(self, from_stage: str | None) -> int:
        start = STAGES.index(from_stage) if from_stage else 0
        commands: dict[str, str] = self.spec.get("stages") or {}
        # A retry on a new machine has nothing yet: the code, its environment and the inputs are
        # prepared again whatever stage it starts from; only the work itself is skipped.
        fresh = bool(self.source) and not (self.root / ".git").exists()
        for index, stage in enumerate(STAGES):
            self.stage = stage
            if self.stopping.is_set():
                self.report(stage, "killed", reason="stopped before this stage")
                return 130
            # On a retry the code must be the new commit even when an earlier stage is the start.
            update = stage == "clone" and self.source and (self.root / ".git").exists()
            prepare = fresh and stage in ("clone", "setup", "data")
            if index < start and not update and not prepare:
                if stage in commands or stage in ("clone", "check"):
                    self.report(stage, "skipped", reason=f"started from {from_stage}")
                continue
            began = time.monotonic()
            ok = self._stage(stage, commands)
            if ok is None:
                continue
            if not ok:
                return 130 if self.stopping.is_set() else 1
            if stage != "finish":
                self.say(f"airon: {stage} passed in {_span(time.monotonic() - began)}")
        self.say(f"airon: {self.job['job']} done")
        return 0

    def _stage(self, stage: str, commands: dict[str, str]) -> bool | None:
        """True passed, False failed or stopped, None skipped."""
        if (stage == "run") != (self.kind == "run") and stage in ("train", "run"):
            return None  # a job trains or runs; the other stage is not its own, not skipped
        if stage == "clone":
            if self.source:
                return self._clone(self.source)
            self.report(
                stage, "skipped", reason="airon run uses this checkout as it is", detail=self._git()
            )
            return None
        if stage == "check":
            return self._check()
        if stage == "finish":
            self.report(stage, "passed")
            return True
        command = commands.get(stage)
        if stage == "setup" and command is None and self.source:
            # No setup in airon.yaml: install the dependencies from the lock file, if there is one.
            command = _io.setup_command(self.root)
            if command is not None:
                self.report(stage, "running", detail={"automatic": True})
                return self._ended(stage, self.execute(stage, command))
        if stage == "data" and (self.spec.get("sources") or {}):
            if not self._fetched():
                return False
            if command is None:
                return True  # downloading the inputs was the whole stage
        if command is None:
            self.report(stage, "skipped", reason="not in airon.yaml")
            return None
        if stage in (self.spec.get("skip") or []):
            # A shard after the first: shard 0 already proved this; or the merge machine, which
            # only sets up and merges.
            if stage == "merge":
                why = "merge runs once, after every shard"
            elif "AIRON_SHARD" not in (self.spec.get("env") or {}):
                why = "the merge machine only sets up and merges"
            else:
                why = "shard 0 proved it"
            self.report(stage, "skipped", reason=why)
            return None
        inputs = (self.spec.get("inputs") or {}).get(stage) or []
        self.report(stage, "running", fingerprint=fingerprint(command, self.root, inputs))
        if stage == "dry":
            shutil.rmtree(self.dry_dir, ignore_errors=True)  # a retry starts it empty
            self.dry_dir.mkdir(parents=True, exist_ok=True)
            if self.kind == "run":  # a short pass of the work; no checkpoint, no resume
                return self._ended(stage, self.execute(stage, command))
            return self._dry(command)
        if stage == "run":
            return self._run(command)
        code = self.execute(stage, command, self._resume() if stage == "train" else None)
        return self._ended(stage, code)

    def _fetched(self) -> bool:
        """The inputs (`inputs: data, models`), downloaded before the data stage. False: failed."""
        if self.spec.get("stages", {}).get("data") is None:
            self.report("data", "running", detail={"inputs": True})
        try:
            got = _io.fetch_inputs(self.client, self.inputs_dir, self._emit)
        except _io.TransferFailed as exc:
            self.say(f"airon: data: {exc}")
            self.report("data", "failed", reason=str(exc))
            return False
        if self.spec.get("stages", {}).get("data") is None:
            self.report("data", "passed", detail={"inputs": got})
        return True

    def _run(self, command: str) -> bool:
        """The work of a `type: run` job, its results uploaded from $AIRON_OUTPUT: finished files
        while the command works, the rest after it. When it fails or is stopped, what it had
        written is kept too."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        saver = Saver(self.client, self.output_dir) if self.early else None
        if saver is not None:
            saver.start()
        try:
            code = self.execute("run", command)
        finally:
            if saver is not None:
                left = self.save_until - time.monotonic() if self.stopping.is_set() else None
                saver.close(max(0.0, left) if left is not None else None)
        stored = dict(saver.sent) if saver is not None else {}
        if code != 0 or self.stopping.is_set():
            return self._ended("run", code, detail=self._saved(stored))
        # A dataset gets the whole result now, and none of it before.
        whole = bool((self.spec.get("result") or {}).get("dataset"))
        try:
            sent = _io.upload_outputs(
                self.client,
                self.output_dir,
                self._emit,
                sent=None if whole else stored,
                halt=self.stopping.is_set,
            )
        except _io.TransferFailed as exc:
            why = f"the results could not be uploaded: {exc}"
            return self._ended("run", 1, why, detail=self._saved(stored))
        if self.stopping.is_set():
            return self._ended("run", 0, detail=self._saved(stored))
        # The results are both: what was left in the folder and what airon.output() stored.
        for name, row in Outbox(self.outbox_dir).stored().items():
            if not (self.output_dir / name).is_file():
                sent["files"] += 1
                sent["bytes"] += int(row.get("bytes") or 0)
        early = {"early": len(stored)} if stored else {}
        self.report("run", "passed", exit_code=0, detail={"outputs": sent, **early})
        return True

    def _saved(self, stored: dict[str, Any]) -> dict[str, Any] | None:
        """After a stop or a failure: upload what the command had written and is not stored yet,
        as far as time allows. Returns what the stage's report says about it."""
        if not self.early or self._late():
            return {"outputs": {"files": len(stored)}} if stored else None
        until = time.monotonic() + SAVE_FAILED
        try:
            sent = _io.upload_outputs(
                self.client,
                self.output_dir,
                self._emit,
                sent=stored,
                early=True,
                halt=lambda: self._late() or time.monotonic() >= until,
            )
        except Exception as exc:  # the job's own end matters more
            self.say(f"airon: the results could not be saved: {exc}")
            return None
        if sent.get("missing"):
            self._emit(f"airon: {sent['missing']} result file(s) were not saved")
        return {"outputs": sent} if sent["files"] or sent.get("missing") else None

    def _ended(
        self,
        stage: str,
        code: int,
        reason: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> bool:
        if self.stopping.is_set():
            # Why it stopped, so a stop nobody asked for in Airon can be traced.
            why = self.stop_why or "stopped"
            self.report(stage, "killed", exit_code=code, reason=why, detail=detail)
            return False
        if code != 0:
            why = self.undelivered or reason or _exit_reason(code)
            if not self.undelivered and self.ship.last_error and self.ship.last_error not in why:
                why = f"{why}; {self.ship.last_error}"
            self.say(f"airon: {stage} failed: {why}")
            self.report(stage, "failed", exit_code=code, reason=why, detail=detail)
            return False
        self.report(stage, "passed", exit_code=0)
        return True

    def _clone(self, source: dict[str, str]) -> bool:
        """Clone the repository at the job's commit into the work folder. A GitHub token from the
        pod's secret (GH_TOKEN) is passed to git through its environment, so it is neither shown
        nor written into the checkout."""
        url, commit = source.get("url") or "", source.get("commit") or ""
        self.report("clone", "running", detail={"url": url, "commit": commit})
        if not url or not commit:
            self.report("clone", "failed", reason="the job names no repository or commit")
            return False
        url, extra = git_access(url, github_token())
        self.root.parent.mkdir(parents=True, exist_ok=True)
        here = _q(str(self.root))
        if (self.root / ".git").exists():
            # A retry on the same machine: bring the checkout to the new commit and keep what the
            # earlier attempt left (virtualenv, downloaded data), so nothing is set up again.
            command = (
                f"git -C {here} fetch --quiet {_q(url)} '+refs/heads/*:refs/remotes/origin/*' && "
                f"git -C {here} checkout --quiet --detach {_q(commit)}"
            )
            shown = f"git fetch {url} @ {commit}"
        else:
            if self.root.exists():
                shutil.rmtree(self.root)
            command = (
                f"git clone --quiet --no-checkout {_q(url)} {here} && "
                f"git -C {here} checkout --quiet --detach {_q(commit)}"
            )
            shown = f"git clone {url} @ {commit}"
        code = self.execute("clone", command, extra, cwd=self.root.parent, shown=shown)
        if code != 0:
            hint = (
                "; is the commit pushed, and may GH_TOKEN in the pod secret read the repository?"
                if code == 128
                else ""
            )
            return self._ended("clone", code, _exit_reason(code) + hint)
        return self._ended("clone", 0)

    def _git(self) -> dict[str, Any]:
        info = repository(self.root)
        return {k: v for k, v in info.items() if k in ("commit", "dirty", "remote")}

    def _check(self) -> bool:
        self.report("check", "running")
        facts = self.machine()
        try:
            answer = self._post("/v1/job/check", facts)
        except JobFailed as exc:
            self.report("check", "failed", reason=str(exc))
            return False
        for warning in answer.get("warnings") or []:
            self.say(f"airon: check: {warning}")
        if not answer.get("ok"):
            problems = answer.get("problems") or []
            for problem in problems:
                self.say(f"airon: check: {problem}")
            self.report("check", "failed", reason=" ".join(problems), detail={"machine": facts})
            return False
        self.report("check", "passed", detail={"gpus": [g.get("name") for g in facts["gpus"]]})
        return True

    def _resume(self) -> dict[str, str] | None:
        """AIRON_RESUME for train (and the dry run's first pass) when Airon names a checkpoint to
        start from: the job's own last one on a retry, or `checkpoint.from`."""
        found = self.job.get("resume") or {}
        if found.get("uri"):
            self.say(f"airon: continuing from {found['uri']} (step {found.get('step')})")
            return {"AIRON_RESUME": str(found["uri"])}
        return None

    def _dry(self, command: str) -> bool:
        code = self.execute("dry", command, self._resume())
        if code != 0 or self.stopping.is_set():
            return self._ended("dry", code)
        first = self._post("/v1/job/dry", {"phase": "first"})
        for warning in first.get("warnings") or []:
            self.say(f"airon: dry: {warning}")
        if not first.get("ok"):
            return self._dry_failed(first.get("problems") or [])
        detail = {k: first.get(k) for k in ("steps_per_sec", "eta_seconds", "checkpoint")}
        checkpoint = first.get("checkpoint")
        if checkpoint and checkpoint.get("uri"):
            self.say(f"airon: dry: continuing from the checkpoint {checkpoint['uri']}")
            since = time.time()
            code = self.execute("dry", command, {"AIRON_RESUME": str(checkpoint["uri"])})
            if code != 0 or self.stopping.is_set():
                return self._ended("dry", code, "the run from the checkpoint " + _exit_reason(code))
            step = checkpoint.get("step")
            again = self._post(
                "/v1/job/dry",
                {"phase": "resume", "since": since, "from_step": step if step is not None else -1},
            )
            if not again.get("ok"):
                return self._dry_failed(again.get("problems") or [])
            detail["resumed_at_step"] = again.get("first_step")
        eta = first.get("eta_seconds")
        if eta:
            self.say(f"airon: dry: the full train should take about {_span(eta)}")
        self.report("dry", "passed", exit_code=0, detail=detail)
        return True

    def _dry_failed(self, problems: list[str]) -> bool:
        for problem in problems:
            self.say(f"airon: dry: {problem}")
        self.report("dry", "failed", reason=" ".join(problems) or "the dry run's checks failed")
        return False


def _q(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


# The names a GitHub token goes by in pod secrets, in the order they are tried.
GITHUB_TOKEN_NAMES = ("GH_TOKEN", "GITHUB_TOKEN")


def github_token() -> str | None:
    return next((os.environ[n] for n in GITHUB_TOKEN_NAMES if os.environ.get(n)), None)


def git_access(url: str, token: str | None) -> tuple[str, dict[str, str]]:
    """The URL to clone and the environment that lets git read a private GitHub repository: an
    SSH address becomes HTTPS (a fresh machine has no SSH key for GitHub), and the token goes in
    an extra header through git's environment-only configuration."""
    found = re.match(r"^(?:ssh://)?git@github\.com[:/](.+?)(?:\.git)?/?$", url)
    if found:
        url = f"https://github.com/{found.group(1)}.git"
    if not token or not url.startswith("https://github.com/"):
        return url, {}
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return url, {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
        "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}",
        "GIT_TERMINAL_PROMPT": "0",
    }


# How long a fresh machine keeps asking for its job before it gives up.
START_WAIT = 10 * 60


def agent(say: Say = _say, poll: float = 15.0, beat: float = HEARTBEAT) -> int:
    """`airon agent`: on a machine Airon rented, fetch this machine's job and run it. The job key
    and the server's address come from the environment the launch set up."""
    from . import _config

    connection = _config.resolve_connection()
    if not connection.complete:
        say("airon agent: AIRON_URL and AIRON_API_KEY (the job key) are needed")
        return 2
    assert connection.url and connection.api_key
    client = Client(connection.url, connection.api_key, timeout=30.0)
    result = Result("retry")
    # Keep asking for a while, whatever the answer: the network may come up a little after the
    # service, and a machine can boot before Airon has finished recording its job, so even "this
    # key is unknown" may change in a minute. Giving up at once leaves a paid machine idle.
    deadline = time.monotonic() + START_WAIT
    attempt = 0
    while True:
        result = client.request("GET", "/v1/job", timeout=30)
        if result.ok or time.monotonic() >= deadline:
            break
        if attempt == 3:
            say(f"airon agent: no job yet ({_plain(result)}); asking again until it comes")
        time.sleep(min(30, 2**attempt))
        attempt += 1
    if not result.ok:
        say(f"airon agent: cannot fetch the job: {_plain(result)}")
        return 1
    job = dict(result.data or {})
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", str(job.get("job") or "job"))
    root = Path.home() / "work" / label
    while True:
        job["token"] = connection.api_key
        say(f"airon agent: running {job.get('job')} attempt {job.get('attempt')} in {root}")
        source = {
            "url": str(job.get("repository_url") or ""),
            "commit": str(job.get("commit") or ""),
        }
        runner = Runner(client, job, root, connection.url, say=say, source=source, heartbeat=beat)
        code = runner.run(job.get("from_stage"))
        if code == 0 or runner.stopping.is_set():
            return code
        say(
            "airon agent: the job failed; this machine waits here for a retry until it is "
            "switched off"
        )
        retried = _wait_for_retry(client, job.get("attempt"), poll, say)
        if retried is None:
            return code
        job = retried


def _wait_for_retry(client: Client, attempt: Any, poll: float, say: Say) -> dict[str, Any] | None:
    """While the job is held after a failure, ask Airon now and then whether someone retried it.
    Returns the new attempt's job, or None once the job is over or the key is gone (the machine is
    being switched off)."""
    while True:
        time.sleep(poll)
        result = client.request("GET", "/v1/job", timeout=30)
        if result.status in (401, 403):
            return None
        if not result.ok:
            continue
        job = dict(result.data or {})
        if job.get("status") in ("done", "failed", "killed"):
            return None
        if job.get("attempt") != attempt and job.get("status") in ("starting", "running"):
            say(f"airon agent: retried as attempt {job.get('attempt')}")
            return job


def _exit_reason(code: int) -> str:
    if code in (137, -9):
        return f"exit code {code}: killed, most likely for lack of memory"
    if code < 0:
        try:
            return f"ended by signal {signal.Signals(-code).name}"
        except ValueError:
            return f"ended by signal {-code}"
    if code == 127:
        return "exit code 127: command not found"
    return f"exit code {code}"


def _span(seconds: float) -> str:
    s = max(0, round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    return f"{s // 3600}h {s % 3600 // 60}m"
