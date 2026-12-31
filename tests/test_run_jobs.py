"""Jobs that do not train (`type: run`): inputs downloaded before the work, results uploaded from
$AIRON_OUTPUT after it, dependencies installed from the lock file, and a retry on a fresh machine
that prepares everything again."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from airon import _early, _io, _job
from airon._transport import Client


class Airon:
    """Job endpoints, input links and the store behind presigned URLs, in one fake."""

    def __init__(self) -> None:
        self.stages: list[tuple[str, str, dict[str, Any]]] = []
        self.lines: list[dict[str, Any]] = []
        self.inputs: dict[str, bytes] = {}  # path under the inputs folder -> content
        self.page_size = 2
        self.stored: dict[str, bytes] = {}  # uploaded outputs, by relative path
        self.parts: dict[str, dict[int, bytes]] = {}
        self.downloads = 0
        self.refused: set[str] = set()  # names Airon says no to
        self.stumbles = 0  # this many uploads answer 502 first, as behind a restart
        self.slow = 0.0  # seconds one upload takes
        self.early: list[str] = []  # names stored before the job ended well
        self.uploads: list[str] = []  # every name stored, each time
        self.command = ""  # what the heartbeat answers
        self.lose: dict[str, int] = {}  # path -> how many answers are lost after it was done
        self.at_once = self.most_at_once = 0
        self.lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, raw: bytes, headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802  (an input's presigned link)
                fake.downloads += 1
                self._send(200, fake.inputs[self.path.removeprefix("/get/")])

            def do_PUT(self) -> None:  # noqa: N802  (an output's presigned part)
                with fake.lock:
                    fake.at_once += 1
                    fake.most_at_once = max(fake.most_at_once, fake.at_once)
                time.sleep(fake.slow)
                with fake.lock:
                    fake.at_once -= 1
                body = self.rfile.read(int(self.headers["Content-Length"]))
                key, _, number = self.path.removeprefix("/put/").partition("?part=")
                fake.parts.setdefault(key, {})[int(number)] = body
                self._send(200, b"", {"ETag": f'"e{number}"'})

            def do_POST(self) -> None:  # noqa: N802
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                assert len(raw) < 1024 * 1024
                if self.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                body = json.loads(raw or b"{}")
                answer: dict[str, Any] = {}
                if self.path == "/v1/job/stage":
                    fake.stages.append((body["stage"], body["state"], body))
                elif self.path == "/v1/job/logs":
                    fake.lines.extend(body["lines"])
                elif self.path == "/v1/job/inputs":
                    paths = sorted(fake.inputs)
                    start = int(body.get("cursor") or 0)
                    page = paths[start : start + fake.page_size]
                    answer = {
                        "files": [
                            {"path": p, "url": f"{fake.url}/get/{p}", "size": len(fake.inputs[p])}
                            for p in page
                        ],
                        "next": str(start + fake.page_size)
                        if start + fake.page_size < len(paths)
                        else None,
                    }
                elif self.path == "/v1/job/checkpoint/start":
                    key = body["filename"]
                    with fake.lock:
                        stumble = fake.stumbles > 0
                        fake.stumbles -= stumble
                    if stumble or key in fake.refused:
                        self._send(502 if stumble else 422, b'{"error": "refused by the test"}')
                        return
                    answer = {
                        "key": key,
                        "part_size": 1024,
                        "parts": [
                            {"number": n, "url": f"{fake.url}/put/{key}?part={n}"}
                            for n in range(1, max(1, -(-body["size"] // 1024)) + 1)
                        ],
                    }
                elif self.path == "/v1/job/checkpoint/finish":
                    parts = fake.parts.pop(body["key"], {})
                    fake.stored[body["key"]] = b"".join(parts[n] for n in sorted(parts))
                    fake.uploads.append(body["key"])
                    if body.get("early"):
                        fake.early.append(body["key"])
                    answer = {"uri": f"s3://store/{body['key']}"}
                elif self.path == "/v1/job/check":
                    answer = {"ok": True, "problems": [], "warnings": []}
                elif self.path == "/v1/job/heartbeat" and fake.command:
                    answer = {"commands": [{"action": fake.command}]}
                if fake.lose.get(self.path, 0) > 0:
                    fake.lose[self.path] -= 1
                    self._send(502, b"restarting")
                    return
                self._send(200, json.dumps(answer).encode(), {"Content-Type": "application/json"})

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def states(self) -> list[tuple[str, str]]:
        return [(stage, state) for stage, state, _ in self.stages]


@pytest.fixture
def airon() -> Any:
    fake = Airon()
    yield fake
    fake.http.shutdown()


def make(fake: Airon, root: Path, stages: dict[str, str], **spec: Any) -> _job.Runner:
    job = {
        "job": "XP-01/1",
        "token": "job-key",
        "run_id": "00000000-0000-0000-0000-000000000001",
        "project": "lab",
        "experiment": "XP-01",
        "spec": {"stages": stages, **spec},
    }
    said: list[str] = []
    made = _job.Runner(
        Client(fake.url, "job-key"), job, root, fake.url, say=said.append, heartbeat=0.1
    )
    made.said = said  # type: ignore[attr-defined]
    return made


def test_a_run_job_gets_its_inputs_and_its_results_are_uploaded(
    airon: Airon, tmp_path: Path
) -> None:
    airon.inputs = {
        "data/a.wav": b"aaaa",
        "data/sub/b.wav": b"b" * 3000,  # three parts on the way back
        "models/DY-40/best.pt": b"weights",
    }
    root = tmp_path / "work" / "XP-01-1"
    root.mkdir(parents=True)
    script = (
        'test -f "$AIRON_DATA/a.wav" && test -f "$AIRON_MODELS/DY-40/best.pt" && '
        'mkdir -p "$AIRON_OUTPUT/text" && '
        'cat "$AIRON_DATA/sub/b.wav" > "$AIRON_OUTPUT/text/b.txt" && '
        'echo hi > "$AIRON_OUTPUT/top.txt"'
    )
    made = make(
        airon,
        root,
        {"dry": 'echo checked > "$AIRON_OUTPUT/silence.txt"', "run": script},
        type="run",
        sources={"data": "set", "models": ["DY-40"]},
    )
    assert made.run() == 0
    assert airon.states() == [
        ("clone", "skipped"),
        ("setup", "skipped"),
        ("data", "running"),
        ("data", "passed"),
        ("check", "running"),
        ("check", "passed"),
        ("test", "skipped"),
        ("dry", "running"),
        ("dry", "passed"),  # no checkpoint, no resume: a run job's dry is one short pass
        ("run", "running"),
        ("run", "passed"),
        ("eval", "skipped"),
        ("merge", "skipped"),
        ("finish", "passed"),
    ]
    # The dry run's files go to its own dry/ folder, never among the results.
    assert airon.stored == {
        "dry/silence.txt": b"checked\n",
        "text/b.txt": b"b" * 3000,
        "top.txt": b"hi\n",
    }
    ran = next(body for stage, state, body in airon.stages if (stage, state) == ("run", "passed"))
    assert ran["detail"]["outputs"] == {"files": 2, "bytes": 3003}
    bars = [line["text"] for line in airon.lines if line["text"].startswith("::airon progress")]
    assert any("name=inputs" in b for b in bars) and any("name=outputs" in b for b in bars)


def test_inputs_already_on_the_disk_are_not_downloaded_again(airon: Airon, tmp_path: Path) -> None:
    airon.inputs = {"data/a.wav": b"aaaa"}
    folder = tmp_path / "inputs"
    client = Client(airon.url, "job-key")
    _io.fetch_inputs(client, folder, lambda _: None)
    _io.fetch_inputs(client, folder, lambda _: None)
    assert airon.downloads == 1 and (folder / "data" / "a.wav").read_bytes() == b"aaaa"


def test_an_input_path_cannot_leave_its_folder(airon: Airon, tmp_path: Path) -> None:
    airon.inputs = {"../escape.txt": b"x"}
    with pytest.raises(_io.TransferFailed, match="outside the folder"):
        _io.fetch_inputs(Client(airon.url, "job-key"), tmp_path / "inputs", lambda _: None)


def test_a_server_that_cannot_keep_early_results_gets_none_after_a_failure(
    airon: Airon, tmp_path: Path
) -> None:
    root = tmp_path / "work"
    root.mkdir()
    made = make(airon, root, {"run": 'echo x > "$AIRON_OUTPUT/x"; exit 3'}, type="run")
    assert made.run() == 1
    assert ("run", "failed") in airon.states() and airon.stored == {}


def test_a_training_job_has_no_run_stage_and_no_output_folder(airon: Airon, tmp_path: Path) -> None:
    root = tmp_path / "work"
    root.mkdir()
    made = make(airon, root, {"train": 'test -z "$AIRON_OUTPUT"'})
    assert made.run() == 0
    assert "run" not in [stage for stage, _ in airon.states()]


def git_repo(path: Path, files: dict[str, str]) -> str:
    path.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    for name, text in files.items():
        (path / name).write_text(text)
    run("add", "-A")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "first")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_setup_comes_from_the_lock_file_and_later_stages_use_it(
    airon: Airon, tmp_path: Path
) -> None:
    commit = git_repo(tmp_path / "origin", {"requirements.txt": "# nothing to install\n"})
    root = tmp_path / "work" / "XP-01-1"
    made = make(airon, root, {"train": 'test "$VIRTUAL_ENV" = "$PWD/.venv" && which python'})
    made.source = {"url": str(tmp_path / "origin"), "commit": commit}
    assert made.run() == 0
    setup = next(
        body for stage, state, body in airon.stages if (stage, state) == ("setup", "running")
    )
    assert setup["detail"] == {"automatic": True} and ("setup", "passed") in airon.states()
    assert (root / ".venv" / "bin" / "python").exists()


def test_the_setup_command_follows_the_lock_file(tmp_path: Path) -> None:
    assert _io.setup_command(tmp_path) is None
    (tmp_path / "pyproject.toml").write_text("")
    assert "pip install --quiet -e ." in (_io.setup_command(tmp_path) or "")
    (tmp_path / "requirements.txt").write_text("")
    assert "-r requirements.txt" in (_io.setup_command(tmp_path) or "")
    (tmp_path / "uv.lock").write_text("")
    assert 'uv" sync --frozen' in (_io.setup_command(tmp_path) or "")


def test_a_retry_on_a_fresh_machine_prepares_the_code_again(airon: Airon, tmp_path: Path) -> None:
    commit = git_repo(tmp_path / "origin", {"marker.txt": "x"})
    root = tmp_path / "work" / "XP-01-1"
    made = make(airon, root, {"test": "exit 1", "train": "cat marker.txt"})
    made.source = {"url": str(tmp_path / "origin"), "commit": commit}
    assert made.run("train") == 0  # retried from train on a machine that has nothing
    states = airon.states()
    assert ("clone", "passed") in states and ("train", "passed") in states
    assert ("test", "skipped") in states  # the work before the start is still skipped


def test_init_writes_a_run_template(tmp_path: Path) -> None:
    from airon import _template

    (tmp_path / "uv.lock").write_text("")
    (tmp_path / "job.py").write_text("")
    text = _template.render(tmp_path, "DY-44", "run")
    assert "type: run" in text and "experiment: DY-44" in text
    assert "run: uv run python job.py" in text and "$AIRON_OUTPUT" in text
    assert "metrics:" not in text  # a run job is not judged by a metric


def test_a_failed_dry_run_still_leaves_its_files(airon: Airon, tmp_path: Path) -> None:
    root = tmp_path / "work"
    root.mkdir()
    made = make(airon, root, {"dry": 'echo "utmos: off" > "$AIRON_OUTPUT/why.txt"; exit 2'})
    assert made.run() == 1
    assert ("dry", "failed") in airon.states()
    assert airon.stored == {"dry/why.txt": b"utmos: off\n"}


# --- airon.output() -------------------------------------------------------------------------------


def work(root: Path, body: str) -> str:
    """The job's own script, run by the Python that has this SDK."""
    script = "import os\nfrom pathlib import Path\nimport airon\n" + body
    (root / "work.py").write_text(script)
    return f"{sys.executable} work.py"


MANY = """
for i in range(40):
    Path(f"part-{i:02d}.txt").write_text(str(i))
    assert airon.output(f"part-{i:02d}.txt")
"""


def outcome(fake: Airon, stage: str = "run") -> dict[str, Any]:
    return [body for name, _, body in fake.stages if name == stage][-1]


def test_results_go_several_at_once_and_are_counted(airon: Airon, tmp_path: Path) -> None:
    airon.slow = 0.05
    root = tmp_path / "repo"
    root.mkdir()
    command = work(root, MANY + 'Path(os.environ["AIRON_OUTPUT"], "log.txt").write_text("four")')
    assert make(airon, root, {"run": command}, type="run").run() == 0
    assert airon.stored["part-39.txt"] == b"39" and len(airon.stored) == 41
    assert airon.most_at_once > 1
    assert outcome(airon)["detail"]["outputs"] == {"files": 41, "bytes": 70 + 4}
    bars = [x["text"] for x in airon.lines if "name=results" in x["text"]]
    assert bars and "done=40 total=40" in bars[-1]


@pytest.mark.parametrize("end", ["os._exit(0)", "os.environ['AIRON_CHECKPOINT_WAIT']='0.01'"])
def test_what_the_process_left_is_uploaded_by_the_agent(
    airon: Airon, tmp_path: Path, end: str
) -> None:
    """The process gave up on its uploads and ended well: a job was done with a quarter missing."""
    airon.slow = 0.05
    root = tmp_path / "repo"
    root.mkdir()
    assert make(airon, root, {"run": work(root, MANY + end)}, type="run").run() == 0
    assert len(airon.stored) == 40
    assert outcome(airon)["detail"]["outputs"]["files"] == 40


def test_a_result_that_cannot_be_stored_fails_the_job(airon: Airon, tmp_path: Path) -> None:
    airon.refused = {"part-07.txt"}
    root = tmp_path / "repo"
    root.mkdir()
    assert make(airon, root, {"run": work(root, MANY)}, type="run").run() == 1
    last = outcome(airon)
    assert last["state"] == "failed" and ("finish", "passed") not in airon.states()
    assert last["reason"].startswith("1 of 40 result files (airon.output) did not reach Airon")
    assert "part-07.txt" in last["reason"] and "refused by the test" in last["reason"]
    assert len(airon.stored) == 39  # the others are there


def test_a_command_that_fails_keeps_its_reason_and_its_results(
    airon: Airon, tmp_path: Path
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    command = work(root, MANY + "os._exit(3)")
    assert make(airon, root, {"run": command}, type="run").run() == 1
    assert outcome(airon)["exit_code"] == 3 and "result files" not in outcome(airon)["reason"]
    assert len(airon.stored) == 40


def test_a_restart_of_airon_loses_no_result(airon: Airon, tmp_path: Path) -> None:
    airon.stumbles = 6
    root = tmp_path / "repo"
    root.mkdir()
    assert make(airon, root, {"run": work(root, MANY)}, type="run").run() == 0
    assert len(airon.stored) == 40


def test_the_last_result_of_a_name_wins(airon: Airon, tmp_path: Path) -> None:
    airon.slow = 0.02
    root = tmp_path / "repo"
    root.mkdir()
    body = """
for i in range(30):
    Path("table.csv").write_text(f"version {i}")
    airon.output("table.csv")
"""
    assert make(airon, root, {"run": work(root, body)}, type="run").run() == 0
    assert airon.stored == {"table.csv": b"version 29"}
    assert outcome(airon)["detail"]["outputs"]["files"] == 1


def test_results_of_forked_workers_arrive(airon: Airon, tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    body = """
Path("parent.txt").write_text("p")
airon.output("parent.txt")
for i in range(3):
    if os.fork() == 0:
        Path(f"child-{i}.txt").write_text("c")
        airon.output(f"child-{i}.txt")
        os._exit(0)
for i in range(3):
    os.wait()
"""
    assert make(airon, root, {"run": work(root, body)}, type="run").run() == 0
    assert sorted(airon.stored) == ["child-0.txt", "child-1.txt", "child-2.txt", "parent.txt"]


def test_a_result_the_disk_would_not_take_fails_the_job(airon: Airon, tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    body = """
import shutil
def full(*a, **k):
    raise OSError(28, "No space left on device")
shutil.copy2 = full
Path("a.txt").write_text("a")
assert airon.output("a.txt") is False
"""
    assert make(airon, root, {"run": work(root, body)}, type="run").run() == 1
    assert "a.txt" in outcome(airon)["reason"] and "No space left" in outcome(airon)["reason"]


def test_a_stalled_upload_ends_the_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from airon import _checkpoints, _outbox

    hold = threading.Event()
    monkeypatch.setattr(_checkpoints, "store", lambda *a, **k: hold.wait(20))
    box = _outbox.Outbox(tmp_path / "box")
    (tmp_path / "a").write_text("a")
    sender = _outbox.Sender(Client("http://127.0.0.1:9", "k"), box)
    sender.submit(box.add(tmp_path / "a"))
    began = time.monotonic()
    assert sender.drain(stall=0.3) is False and time.monotonic() - began < 5
    assert len(box.left()) == 1  # still there for the agent
    hold.set()


def test_an_sdk_from_before_the_outbox_is_given_time(airon: Airon, tmp_path: Path) -> None:
    made = make(airon, tmp_path, {}, type="run")
    assert float(made.environment("run")["AIRON_CHECKPOINT_WAIT"]) >= 48 * 3600
    made = make(airon, tmp_path, {}, type="run", env={"AIRON_CHECKPOINT_WAIT": "60"})
    assert made.environment("run")["AIRON_CHECKPOINT_WAIT"] == "60"  # their choice stays


# --- results while the command works, and after a stop or a failure -------------------------------


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_early, "SCAN", 0.05)
    monkeypatch.setattr(_early, "QUIET", 0.15)
    monkeypatch.setattr(_early, "AGAIN", 0.2)


def early_job(fake: Airon, root: Path, body: str, **spec: Any) -> _job.Runner:
    root.mkdir(exist_ok=True)
    script = f"import os, sys, time\nfrom pathlib import Path\nout = Path(os.environ['AIRON_OUTPUT'])\n{body}"
    (root / "work.py").write_text(script)
    made = make(fake, root, {"run": f"{sys.executable} work.py"}, type="run", **spec)
    made.early = True
    return made


def wait_for(what: Any, seconds: float = 10.0) -> None:
    until = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < until, "it never happened"
        time.sleep(0.02)


def test_the_server_says_whether_it_takes_early_results(airon: Airon, tmp_path: Path) -> None:
    job = {"job": "X-1/1", "token": "k", "spec": {"type": "run", "stages": {}}}
    client = Client(airon.url, "k")
    assert _job.Runner(client, job, tmp_path, airon.url).early is False
    job["early_outputs"] = True
    assert _job.Runner(client, job, tmp_path, airon.url).early is True


def test_a_finished_file_is_stored_while_the_command_works(
    airon: Airon, tmp_path: Path, quick: None
) -> None:
    body = """
(out / "a").mkdir()
(out / "a" / "one.wav").write_bytes(b"1" * 3000)
(out / "half.tmp").write_text("x")
while not Path("go").exists():
    time.sleep(0.02)
(out / "half.tmp").rename(out / "two.bin")
"""
    root = tmp_path / "repo"
    made = early_job(airon, root, body)
    codes: list[int] = []
    # The signal handlers need the main thread; the stages do not.
    made.ship.start()
    work = threading.Thread(target=lambda: codes.append(made._stages(None)))
    work.start()
    wait_for(lambda: "a/one.wav" in airon.stored)
    assert "run" in [s for s, _ in airon.states()] and ("run", "passed") not in airon.states()
    time.sleep(0.4)
    assert list(airon.stored) == ["a/one.wav"]  # a name that says unfinished waits
    (root / "go").write_text("")
    work.join(20)
    assert codes == [0]
    assert airon.stored == {"a/one.wav": b"1" * 3000, "two.bin": b"x"}
    assert airon.uploads.count("a/one.wav") == 1  # not sent again at the end
    detail = outcome(airon)["detail"]
    assert detail == {"outputs": {"files": 2, "bytes": 3001}, "early": 1}


def test_what_changes_after_it_was_stored_ends_as_the_last_version(
    airon: Airon, tmp_path: Path, quick: None
) -> None:
    body = """
(out / "best.bin").write_text("first")
with (out / "rows.jsonl").open("w") as rows:
    for n in range(40):
        print(n, file=rows, flush=True)
        time.sleep(0.03)
(out / "best.bin").write_text("later")
"""
    assert early_job(airon, tmp_path / "repo", body).run() == 0
    assert airon.stored["best.bin"] == b"later"
    assert airon.stored["rows.jsonl"].split() == [str(n).encode() for n in range(40)]
    # Lines are readable while they are written, but not sent at every look.
    assert 1 <= airon.early.count("rows.jsonl") <= 10


def test_a_dataset_gets_the_whole_result_at_the_end_only(
    airon: Airon, tmp_path: Path, quick: None
) -> None:
    body = """
(out / "chunk.bin").write_text("c")
(out / "kept.bin").write_text("k")
time.sleep(0.8)
(out / "chunk.bin").unlink()
"""
    made = early_job(airon, tmp_path / "repo", body, result={"dataset": "new-set"})
    assert made.run() == 0
    assert sorted(airon.early) == ["chunk.bin", "kept.bin"]  # kept apart by Airon
    final = airon.uploads[len(airon.early) :]
    assert final == ["kept.bin"]  # sent again for the dataset; what the script deleted is not
    assert outcome(airon)["detail"] == {"outputs": {"files": 1, "bytes": 1}, "early": 2}


def test_a_failed_command_keeps_what_it_wrote(airon: Airon, tmp_path: Path) -> None:
    airon.refused = {"no.bin"}
    body = """
(out / "a.json").write_text("{}")
(out / "no.bin").write_text("n")
sys.exit(3)
"""
    assert early_job(airon, tmp_path / "repo", body).run() == 1
    last = outcome(airon)
    assert last["state"] == "failed" and last["exit_code"] == 3
    assert "exit code 3" in last["reason"]  # its own reason, not the upload's
    assert last["detail"]["outputs"] == {"files": 1, "bytes": 2, "missing": 1}
    assert airon.stored == {"a.json": b"{}"} and airon.early == ["a.json"]


def test_a_stop_saves_what_is_there_then_says_so(airon: Airon, tmp_path: Path) -> None:
    airon.slow = 0.05
    body = """
import airon
Path("given.txt").write_text("g")
airon.output("given.txt")
for n in range(30):
    (out / f"{n}.txt").write_text(str(n))
Path("ready").write_text("")
time.sleep(60)
"""
    root = tmp_path / "repo"
    made = early_job(airon, root, body)

    def ask() -> None:
        wait_for(lambda: (root / "ready").exists())
        airon.command = "stop"

    threading.Thread(target=ask).start()
    began = time.monotonic()
    assert made.run() == 130 and time.monotonic() - began < 20
    assert len(airon.stored) == 31 and airon.stored["given.txt"] == b"g"
    last = airon.stages[-1][2]
    assert last["state"] == "killed" and last["reason"] == "stopped from Airon"
    assert last["detail"]["outputs"]["files"] == 30


def test_a_stop_does_not_wait_longer_than_the_machine_lives(
    airon: Airon, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_job, "SAVE_STOPPED", 0.6)
    airon.slow = 0.2
    root = tmp_path / "repo"
    made = early_job(
        airon,
        root,
        "for n in range(200):\n    (out / f'{n}.bin').write_text('x')\n"
        "Path('ready').write_text('')\ntime.sleep(60)",
    )

    def ask() -> None:
        wait_for(lambda: (root / "ready").exists())
        made.stop("stopped from Airon", save=_job.SAVE_STOPPED)

    threading.Thread(target=ask).start()
    began = time.monotonic()
    assert made.run() == 130 and time.monotonic() - began < 10
    sent = airon.stages[-1][2]["detail"]["outputs"]
    assert 0 < sent["files"] < 200 and sent["files"] + sent["missing"] == 200
    assert any("were not saved" in line for line in made.said)  # type: ignore[attr-defined]


def test_no_report_or_line_is_lost_to_a_restart(airon: Airon, tmp_path: Path) -> None:
    """Airon did what it was asked, or did not, and the answer was lost."""
    airon.lose = {"/v1/job/stage": 2, "/v1/job/check": 1, "/v1/job/inputs": 1, "/v1/job/logs": 1}
    airon.inputs = {"data/a.wav": b"aaaa"}
    root = tmp_path / "repo"
    root.mkdir()
    made = make(airon, root, {"run": "echo hello"}, type="run", sources={"data": "set"})
    assert made.run() == 0
    assert airon.states()[-1] == ("finish", "passed") and ("run", "passed") in airon.states()
    assert "hello" in [line["text"] for line in airon.lines]


def test_long_lines_go_in_requests_the_server_takes(airon: Airon) -> None:
    ship = _job.LogShipper(Client(airon.url, "k"))
    for n in range(200):
        ship.add("stdout", f"{n} " + "ы" * 30_000)
    ship.flush()
    assert [int(line["text"].split()[0]) for line in airon.lines] == list(range(200))
    assert all(len(line["text"]) == _job.LOG_LINE for line in airon.lines)
