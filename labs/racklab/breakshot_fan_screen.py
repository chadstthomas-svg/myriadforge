"""Count wakes on the pinned fan recordings as a machine-noise diagnostic."""
import argparse
import json
from pathlib import Path

from breakshot_cached import open_cached
from breakshot_replay import replay_file
from local_graphs import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("artifact", type=Path)
    cli.add_argument("fans", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--backend", required=True, choices=("cpu", "ncs1"))
    a = cli.parse_args()
    manifest = a.fans / "manifest.jsonl"
    rows = list(map(json.loads, manifest.read_bytes().splitlines()))
    selection = json.loads((a.fans / "selection.json").read_text(encoding="utf-8"))
    if len(rows) != selection["clip_count"] or [r["name"] for r in rows] != [x["name"] for x in selection["clips"]]:
        raise ValueError("Fan selection changed")
    stream, identity = open_cached(a.root, a.artifact, a.backend)
    recordings, total = [], 0
    for index, row in enumerate(rows, 1):
        audio = a.fans / "audio" / row["file"]
        if digest(audio) != row["sha256"]:
            raise ValueError("Pinned audio changed")
        cuts, wakes, _ = replay_file(audio, stream)
        if stream.samples != row["samples"]:
            raise ValueError("Audio length changed")
        total += len(wakes)
        if wakes:
            recordings.append({"id": row["name"], "wakes": wakes, "intervals": cuts})
        if index % 240 == 0:
            print(index, "fan recordings", flush=True)
    hours = sum(r["samples"] for r in rows) / (16000*3600)
    report = {**identity, "scope": "machine-noise diagnostic, speech unverified",
              "manifest_sha256": digest(manifest), "clips": len(rows), "recording_hours": hours,
              "wake_candidates": total, "wakes_per_recording_hour": total/hours, "records": recordings}
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print({k: v for k, v in report.items() if k!="records"}, flush=True)


if __name__ == "__main__":
    main()
