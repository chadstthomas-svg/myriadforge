"""Replay the pinned Rack Lab industry simulations on the cached BreakShot graph."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from breakshot_cached import open_cached
from breakshot_replay import replay_file
from local_graphs import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("artifact", type=Path)
    cli.add_argument("fixtures", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--backend", required=True, choices=("cpu", "ncs1"))
    a = cli.parse_args()
    stream, identity = open_cached(a.root, a.artifact, a.backend)
    index = a.fixtures / "manifest.jsonl"
    groups = defaultdict(Counter)
    records = []
    rows = list(map(json.loads, index.read_bytes().splitlines()))
    if len(rows) != 96 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The pinned industry simulation suite changed")
    for row in rows:
        path = a.fixtures / row["wav"]
        if digest(path) != row["sha256"]:
            raise ValueError("Fixture audio changed")
        cuts, wakes, _ = replay_file(path, stream)
        condition, domain = row["condition"], row["domain"]
        if row["label"] not in ("speech", "noise"):
            raise ValueError("The fixture has no supported label")
        expected = row["label"] == "speech"
        fired = bool(wakes)
        group = groups[domain]
        group["correct"] += int(fired == expected)
        group["cases"] += 1
        bucket = "speech" if expected else "ambient"
        group[bucket + "_cases"] += 1
        group[bucket + "_fires"] += int(fired)
        records.append({"id": row["id"], "condition": condition, "domain": domain,
                        "expected_speech": expected, "wakes": wakes, "intervals": cuts})
    result = {**identity, "scope": "synthetic speech with source audio overlays",
              "manifest_sha256": digest(index), "groups": groups, "cases": records}
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    main()
