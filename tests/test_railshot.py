"""Exercise RailShot's durable ordering and real CPU decision replay."""

import json
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from apps.railshot.magiceightball import DEFAULT_ARTIFACT, MagicEightBall
from apps.railshot.runtime import RailShot, Request, StreamError


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("sentencepiece")
    return MagicEightBall(DEFAULT_ARTIFACT)


def run_cli(db, rows):
    lines = [json.dumps(row) if isinstance(row, dict) else row for row in rows]
    response = subprocess.run(
        [sys.executable, "-m", "apps.railshot", "--db", str(db)],
        input=("\n".join(lines) + "\n").encode("utf-8"),
        capture_output=True,
        cwd=REPO,
        check=True,
    )
    return [json.loads(line) for line in response.stdout.splitlines()]


def request(stream_id, seq, fragment):
    return {"stream_id": stream_id, "seq": seq, "append": fragment}


def proposed(response):
    return response["decision"]["result"]["action"]


def test_cli_retry_restart_and_independent_streams(adapter, tmp_path):
    db = tmp_path / "journal.sqlite3"
    prefix = request("billing", 1, "Duplicate cha")
    authorization = request("billing", 2, "rge. Review authorized.")
    other = request("other", 1, "Package missing. Review authorized.")
    first, gap, second, independent, retry, conflict, malformed = run_cli(
        db,
        [prefix, request("billing", 3, " skip"), authorization, other, authorization,
         request("billing", 2, "different"), "{bad json}"],
    )

    assert first["ok"] and proposed(first) is None
    assert gap["error"]["code"] == "out_of_order"
    assert gap["error"]["expected_seq"] == 2
    assert proposed(second) == "review_billing"
    assert independent["decision"]["result"]["category"] == "delivery"
    assert retry == second
    assert conflict["error"]["code"] == "conflicting_retry"
    assert malformed["error"]["code"] == "invalid_json"

    veto, old_retry, reset, reused, other_retry = run_cli(
        db,
        [request("billing", 3, " Do not route."), authorization,
         {"stream_id": "billing", "seq": 4, "reset": True},
         request("billing", 5, "Duplicate charge. Review authorized."), other],
    )
    assert veto["decision"]["result"] == {
        "answers": {"may_route": False}, "category": "billing", "action": None
    }
    assert old_retry == second and other_retry == independent
    assert reset["decision"]["needle_tokens"] == 0
    assert proposed(reused) == "review_billing"


def test_overflow_can_be_retried_with_same_sequence(adapter, tmp_path):
    db = tmp_path / "overflow.sqlite3"
    with closing(RailShot(db, adapter)) as stream:
        full = stream.process(Request("limit", 1, " a" * 131072, False))
        assert full["decision"]["needle_tokens"] == 131072
        with pytest.raises(StreamError, match="131073") as failed:
            stream.process(Request("limit", 2, " a", False))
        assert failed.value.code == "invalid_append"
        assert failed.value.expected_seq == 2

    with closing(RailShot(db, adapter)) as reopened:
        retry = reopened.process(Request("limit", 2, "", True))
        assert retry["decision"]["needle_tokens"] == 0


def test_inference_followed_by_write_failure_leaves_stream_committed(adapter, tmp_path):
    db = tmp_path / "write-failure.sqlite3"
    with closing(RailShot(db, adapter)) as stream:
        signal = "Duplicate charge. Review authorized."
        assert proposed(stream.process(Request("billing", 1, signal, False))) == "review_billing"
        stream.connection.execute(
            """CREATE TRIGGER reject_insert BEFORE INSERT ON railshot_entries
            BEGIN SELECT RAISE(ABORT, 'forced write failure'); END"""
        )
        with pytest.raises(sqlite3.IntegrityError, match="forced write failure"):
            stream.process(Request("billing", 2, " Do not route.", False))
        stream.connection.execute("DROP TRIGGER reject_insert")

        recovered = stream.process(Request("billing", 2, " Add a note.", False))
        assert proposed(recovered) == "review_billing"


def test_interleaved_connections_replay_only_committed_history(adapter, tmp_path):
    db = tmp_path / "two-connections.sqlite3"
    with closing(RailShot(db, adapter)) as first, closing(RailShot(db, adapter)) as second:
        first.process(Request("billing", 1, "Duplicate charge.", False))
        original = second.process(Request("billing", 2, " Review authorized.", False))
        assert proposed(original) == "review_billing"
        assert first.process(Request("billing", 2, " Review authorized.", False)) == original
        cancelled = first.process(Request("billing", 3, " Do not route.", False))
        assert proposed(cancelled) is None
        assert second.process(Request("billing", 3, " Do not route.", False)) == cancelled
