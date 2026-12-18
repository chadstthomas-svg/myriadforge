"""Create the immutable input inventory for a joint launch evidence directory."""
import argparse
import json
from pathlib import Path

from acceptance import SPEC, SPEC_PATH, read, roles_for
from local_graphs import digest

def create(directory, design):
    model = design["model"]
    if model not in SPEC["models"]:
        raise ValueError("Invalid release model")
    root = directory.resolve()
    roles = design["roles"]
    missing = roles_for(model) - roles.keys()
    if missing or any(not isinstance(paths, list) or not paths for paths in roles.values()):
        raise ValueError("Missing or empty freeze roles: {}".format(", ".join(sorted(missing))))
    if model == "breakshot":
        if design.get("state_design") not in ("carried", "stateless_overlap"):
            raise ValueError("Choose the carried or stateless overlap graph before freezing")
        primary = design.get("primary_improvement", {})
        if set(primary) != set(SPEC["verticals"]) or any(
                value not in ("event_recall", "mixed_wakes") for value in primary.values()):
            raise ValueError("Choose the primary speech improvement for each vertical")
    files = {}
    for name in sorted({path for members in roles.values() for path in members}):
        candidate = (root / name).resolve()
        if root not in candidate.parents or not candidate.is_file() or Path(name).is_absolute():
            raise ValueError("Every frozen asset must be a local file inside the evidence directory")
        if candidate in (root / "freeze.json", root / "results.json"):
            raise ValueError("Outputs cannot be frozen inputs")
        files[name] = digest(candidate)
    payload = {**design, "launch_spec_sha256": digest(SPEC_PATH), "files": files}
    with (root / "freeze.json").open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("design", type=Path)
    args = parser.parse_args()
    packet = create(args.directory, read(args.design))
    print("Frozen", len(packet["files"]), "assets for", packet["model"])


if __name__ == "__main__":
    main()
