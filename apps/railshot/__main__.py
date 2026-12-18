"""Run the RailShot append protocol over newline-delimited UTF-8 JSON."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys

from .magiceightball import DEFAULT_ARTIFACT, NCS1_ARTIFACT, MagicEightBall
from .runtime import RESULT_SCHEMA, RailShot, Request, StreamError, encode


def serve(railshot, source, output):
    for line in source:
        request = None
        try:
            try:
                document = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise StreamError("invalid_json", "Expected one UTF-8 JSON object per line") from exc
            request = Request.parse(document)
            response = railshot.process(request)
        except (StreamError, sqlite3.Error) as exc:
            error = {"code": "journal_error", "message": str(exc)}
            response = {"schema": RESULT_SCHEMA, "ok": False, "error": error}
            if isinstance(exc, StreamError):
                error["code"] = exc.code
                if exc.expected_seq is not None:
                    error["expected_seq"] = exc.expected_seq
            if request is not None:
                response.update(stream_id=request.stream_id, seq=request.seq)
        print(encode(response), file=output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path, help="SQLite journal path")
    parser.add_argument("--backend", choices=("cpu", "ncs1"), default="cpu",
                        help="Inference backend (CPU by default)")
    parser.add_argument("--artifact", type=Path,
                        help="MagicEightBall model file (defaults to the backend's release artifact)")
    parser.add_argument("--toolchain", type=Path,
                        help="OpenVINO 2020.3.2 toolchain root for the NCS1 backend")
    parser.add_argument("--bank", help="Named policy bank in the selected artifact")
    args = parser.parse_args()
    if args.toolchain is not None and args.backend != "ncs1":
        parser.error("--toolchain requires --backend ncs1")
    artifact = args.artifact or (NCS1_ARTIFACT if args.backend == "ncs1" else DEFAULT_ARTIFACT)
    output = sys.stdout
    if args.backend == "ncs1":
        # Keep the reply channel before loading OpenVINO. MYRIAD can write
        # native diagnostics to stdout, including during interpreter teardown.
        output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        journal = RailShot(args.db, MagicEightBall(artifact, args.backend, args.toolchain, args.bank))
    except (ImportError, ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"RailShot: {exc}\n")
    with closing(journal):
        serve(journal, sys.stdin.buffer, output)


if __name__ == "__main__":
    main()
