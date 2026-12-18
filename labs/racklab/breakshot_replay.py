"""Replay the local BreakShot endpoint against dated audio and interval annotations."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import wave

import numpy as np

from breakshot import RATE, open_stream
from local_graphs import digest


def replay_file(path, stream):
    stream.reset()
    calls = []
    ends = []
    wakes = []

    def track(events, start, measure=True):
        elapsed = (perf_counter_ns() - start) / 1e6
        for event in events:
            if event["type"] == "wake":
                wakes.append({"start": event["start"],
                              "emitted_ms": event["available_samples"] * 1000 / RATE + elapsed})
            else:
                ends.append((event["start"], event["end"]))
        if measure:
            calls.append(elapsed)

    with wave.open(str(path), "rb") as file:
        if (file.getnchannels(), file.getsampwidth(), file.getframerate()) != (1, 2, RATE):
            raise ValueError("Each recording must be 16 kHz mono PCM16")
        for data in iter(lambda: file.readframes(stream.block), b""):
            if len(data) < 2 * stream.block:
                stream.push(np.frombuffer(data, dtype="<i2"))
            else:
                start = perf_counter_ns()
                track(stream.push(np.frombuffer(data, dtype="<i2")), start)
    start = perf_counter_ns()
    final_partial = bool(len(stream.pending))
    track(stream.flush(), start, measure=final_partial)
    return ends, wakes, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--backend", choices=("cpu", "ncs1"))
    stage.add_argument("--score-input", type=Path)
    parser.add_argument("--frames", type=int, choices=(8, 16), default=16)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--cached-artifact", type=Path)
    args = parser.parse_args()
    plan = args.dataset / "manifest.jsonl"
    checksum = digest(plan)
    marker = json.loads((args.dataset / "freeze.json").read_text(encoding="utf-8"))
    if checksum != marker["manifest_sha256"]:
        raise ValueError("Dataset manifest digest mismatch")
    rows = list(map(json.loads, plan.read_bytes().splitlines()))
    if args.score_input is None:
        if args.cached_artifact:
            from breakshot_cached import open_cached
            stream, identity = open_cached(args.root / "silero-mini/acoustic-state",
                                           args.cached_artifact, args.backend)
        else:
            stream, identity = open_stream(args.root, args.backend, frames=args.frames, variants=args.variants)
        records = []
        posteriors = []
        if args.cached_artifact:
            predictor = stream.posterior

            def trace(*fields):
                prediction = predictor(*fields)
                posteriors.extend(prediction.tolist())
                return prediction

            stream.posterior = trace
        for i, row in enumerate(rows, 1):
            path = args.dataset / "audio" / row["file"]
            if digest(path) != row["wav_sha256"]:
                raise ValueError("Audio digest mismatch for " + row["id"])
            offset = len(posteriors)
            cuts, wakes, calls = replay_file(path, stream)
            if row["samples"] != stream.samples:
                raise ValueError("Replay sample count differs from the annotation")
            diagnostic = {"id": row["id"], "cuts": cuts, "wakes": wakes, "block_ms": calls}
            if args.cached_artifact:
                trace_values = posteriors[offset:]
                if len(trace_values) != (row["samples"]+511)//512:
                    raise ValueError("Timeline frame count changed")
                diagnostic["posterior"] = trace_values
            records.append(diagnostic)
            if i % 100 == 0:
                print(i, "recordings", flush=True)
        data = {**identity, "scope": "regression replay", "block_frames": stream.block//512, "manifest_sha256": checksum, "records": records}
        save(args.output, data)
        return

    sys.path.insert(0, str(args.root / "voxconverse-test-v1"))
    from score_vox import MINIMUM, COLLAR, merge, one, overlap

    data = json.loads(args.score_input.read_text(encoding="utf-8"))
    if checksum != data["manifest_sha256"] or [r["id"] for r in rows] != [r["id"] for r in data["records"]]:
        raise ValueError("Replay manifest changed")
    records = []
    for row, replay in zip(rows, data["records"]):
        cuts, wakes = replay["cuts"], replay["wakes"]
        stats = one(row, cuts)
        times = {w["start"]: w["emitted_ms"] for w in wakes}
        onsets = []
        for begin, end in merge(row["segments"], gap=COLLAR):
            if end - begin < MINIMUM:
                continue
            for a, b in cuts:
                if 2 * overlap([(a, b)], [b], begin, end) >= end - begin:
                    onsets.append(max(0, times[a] - begin * 1000 / RATE))
                    break
        records.append({**replay, **stats, "onset_ms": onsets})
    counts = {k: sum(r[k] for r in records)
              for k in ("samples", "truth", "covered", "expected_events", "missed_events", "false_wakes")}
    p95 = {}
    for name in ("onset_ms", "block_ms"):
        times = [x for r in records for x in r[name]]
        p95[name] = float(np.percentile(times, 95)) if times else None
    data.update(summary={**counts, **p95}, records=records)
    save(args.output, data)
    print(json.dumps(data["summary"], indent=2))


def save(output, data):
    with output.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
