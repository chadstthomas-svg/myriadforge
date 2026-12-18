"""Audit BankShot source intake and select development-only abstention thresholds."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from urllib.parse import urlsplit

from acceptance import SPEC
from bankshot import DOMAINS, normalize, open_search
from bankshot_rank import source_id
from bankshot_trials import get_case_rows, read_rows, write_json
from local_graphs import digest

SOURCE_INTAKE = {
    "dealership": "dealer/screened-positives.jsonl",
    "manufacturing": "osha-letter-positive-screen.jsonl",
    "store_security": "frigate-verified-positive-intake.jsonl",
}
NEGATIVE_LABELS = {"no_match", "ambiguous"}


def has_source(url):
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None


def audit_intake(root, screening, output, store_intake=None):
    catalog = defaultdict(set)
    for row in read_rows(root / "corpus.jsonl"):
        catalog[row["domain"]].add(source_id(row))
    bar = SPEC["models"]["bankshot"]
    records = {}
    for domain, relative in SOURCE_INTAKE.items():
        file = screening / relative
        eligible = []
        rejected = Counter()
        seen = set()
        inputs = [file]
        if domain == "store_security" and store_intake is not None:
            inputs.append(store_intake)
        for row in (row for source in inputs for row in read_rows(source)):
            text = normalize(row["text"])
            if not text or text in seen:
                rejected["duplicate_text"] += 1
            elif row["domain"] != domain or row["label"] != "answerable" or row["source_kind"] != "real":
                rejected["not_a_screened_positive"] += 1
            elif not row["targets"] or not set(row["targets"]) <= catalog[domain]:
                rejected["target_outside_catalog"] += 1
            elif not has_source(row["source"]):
                rejected["source_url_missing"] += 1
            else:
                seen.add(text)
                eligible.append(row)
        records[domain] = {
            "screened_real_positives": len(eligible),
            "distinct_source_groups": len({row["group"] for row in eligible}),
            "minimum_real_gap": max(0, bar["real_answerable_min"] - len(eligible)),
            "rejected": dict(rejected),
            "source_sha256s": {source.name: digest(source) for source in inputs},
        }
    write_json(output, {"scope": "source intake only", "catalog_sha256": digest(root / "corpus.jsonl"),
                        "counts": records})
    print(json.dumps(records, indent=2), flush=True)


def validate_holdout(cases, development, catalog):
    """Require valid membership and disjoint normalized cases before replay."""
    known = defaultdict(set)
    for entry in catalog:
        known[entry["domain"]].add(source_id(entry))
    development_keys = {(row["domain"], normalize(row["text"])) for row in development}
    development_groups = {(row["domain"], row["group"]) for row in development}
    indexed = defaultdict(list)
    previous = []

    def shingles(text):
        words = text.split()
        return set(zip(words, words[1:], words[2:])) if len(words) >= 10 else set()

    def remember(domain, grams):
        index = len(previous)
        previous.append(grams)
        for gram in grams:
            indexed[(domain, gram)].append(index)

    for domain, text in sorted(development_keys):
        remember(domain, shingles(text))
    ids, fingerprints = set(), set()
    if not cases:
        raise ValueError("No holdout cases")
    for row in cases:
        domain, label = row["domain"], row["label"]
        key = (domain, normalize(row["text"]))
        if domain not in DOMAINS or not key[1] or not row["group"]:
            raise ValueError(f"Malformed holdout case {row['id']}")
        if row["id"] in ids or key in fingerprints or key in development_keys:
            raise ValueError(f"Duplicate or seen holdout case {row['id']}")
        if row["source_kind"] not in ("real", "authored"):
            raise ValueError(f"Unrecognized holdout source type for {row['id']}")
        if (domain, row["group"]) in development_groups:
            raise ValueError(f"Holdout source group was used for development: {row['id']}")
        current = shingles(key[1])
        candidates = Counter(index for gram in current for index in indexed.get((domain, gram), ()))
        if any(intersection / (len(current) + len(previous[index]) - intersection) >= 0.90
               for index, intersection in candidates.items()):
            raise ValueError(f"Near-duplicate holdout case {row['id']}")
        if label == "answerable":
            if not row["targets"] or not set(row["targets"]) <= known[domain]:
                raise ValueError(f"Unknown answerable target in {row['id']}")
            if row["source_kind"] == "real" and not has_source(row.get("source", "")):
                raise ValueError(f"Real source evidence is missing for {row['id']}")
        elif label not in NEGATIVE_LABELS or row["targets"]:
            raise ValueError(f"Malformed negative case {row['id']}")
        fingerprints.add(key)
        ids.add(row["id"])
        remember(domain, current)
    bar = SPEC["models"]["bankshot"]
    for domain in DOMAINS:
        positive = [row for row in cases if row["domain"] == domain and row["label"] == "answerable"]
        negatives = [row for row in cases if row["domain"] == domain and row["label"] in NEGATIVE_LABELS]
        if (len(positive) < bar["answerable_min"]
                or sum(row["source_kind"] == "real" for row in positive) < bar["real_answerable_min"]
                or len(negatives) < bar["negative_min"]
                or len({row["group"] for row in positive}) < 2):
            raise ValueError(f"Incomplete independent cohort for {domain}")


def choose_thresholds(positives, negatives):
    """Choose from observed feature breakpoints using development evidence."""
    def cutoffs(index, all_rows):
        return [0.0] + sorted({min(1.0, features[index] + 1e-7)
                               for _, features in all_rows if features is not None})

    inputs = positives + negatives
    best = None
    for min_overlap, min_gap in product(cutoffs(0, inputs), cutoffs(1, inputs)):
        def classify(features):
            if features is None:
                return None
            overlap, gap = features
            if overlap < min_overlap:
                return "no_match"
            if gap < min_gap:
                return "ambiguous"
            return "found"

        recall = sum(label == "found" and (features is None or classify(features) == "found")
                     for label, features in positives) / len(positives)
        correct = sum(classify(features) == label for label, features in negatives) / len(negatives)
        eligible = recall >= 0.90 and correct >= 0.95
        key = (eligible, min(recall / 0.90, correct / 0.95), correct, recall, -min_overlap, -min_gap)
        if best is None or key > best[0]:
            best = (key, {"min_overlap": min_overlap, "min_gap": min_gap},
                    {"hit10": recall, "negative_correct": correct, "eligible": eligible})
    return best[1], best[2]


def calibrate(root, development, negatives_file, output, backend, vehicle_ranker, residuals):
    negatives = read_rows(negatives_file)
    positives = get_case_rows(development, ["calibrate"], None)
    workflow = open_search(root, backend, dealership_ranker=vehicle_ranker, ranking="scoped", residuals=residuals)
    thresholds, measurements = {}, {}
    for domain in DOMAINS:
        rows = [row for row in positives + negatives if row["domain"] == domain]
        positive_inputs, negative_inputs = [], []
        for row in rows:
            trace = {}
            result = workflow.search(row["text"], domain, row.get("vehicle"), trace=trace)
            features = trace.get("policy_features")
            if row["label"] in NEGATIVE_LABELS:
                if features is None:
                    raise ValueError("Calibration negatives must exercise the prose pipeline")
                negative_inputs.append((row["label"], features))
            else:
                hit = any(item["id"] in row["targets"] for item in result["hits"])
                positive_inputs.append(("found" if hit else "miss", features))
        if set(label for label, _ in negative_inputs) != NEGATIVE_LABELS or not positive_inputs:
            raise ValueError(f"Incomplete calibration examples for {domain}")
        thresholds[domain], measurements[domain] = choose_thresholds(positive_inputs, negative_inputs)
    report = {"scope": "development only", "catalog_sha256": workflow.catalog.revision, "ranking": "scoped",
              "backend": backend, "thresholds": thresholds, "measurements": measurements,
              "eligible": all(row["eligible"] for row in measurements.values()),
              "profile_sha256": workflow.profile_sha256,
              "development_sha256": digest(development), "negative_sha256": digest(negatives_file)}
    write_json(output, report)
    print(json.dumps(report["measurements"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("intake", "calibrate"):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "intake":
            command.add_argument("screening", type=Path)
            command.add_argument("--store-intake", type=Path)
        else:
            command.add_argument("development", type=Path)
            command.add_argument("negatives", type=Path)
            command.add_argument("--backend", required=True, choices=("cpu", "ncs1"))
            command.add_argument("--dealership-ranker", type=Path)
            command.add_argument("--residuals", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "intake":
        audit_intake(args.root, args.screening, args.output, args.store_intake)
    else:
        calibrate(args.root, args.development, args.negatives, args.output, args.backend,
                  args.dealership_ranker, args.residuals)
