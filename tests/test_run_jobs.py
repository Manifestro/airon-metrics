"""Jobs that do not train (`type: run`): inputs downloaded before the work, results uploaded from
$AIRON_OUTPUT after it, dependencies installed from the lock file, and a retry on a fresh machine
that prepares everything again."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from airon import _io, _job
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
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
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
                    answer = {"uri": f"s3://store/{body['key']}"}
                elif self.path == "/v1/job/check":
                    answer = {"ok": True, "problems": [], "warnings": []}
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


def test_a_failed_run_uploads_nothing(airon: Airon, tmp_path: Path) -> None:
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
