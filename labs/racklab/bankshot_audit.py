"""Locate BankShot candidate or scoring misses on the established regression cohorts."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from bankshot import open_search
from local_graphs import digest


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def load_cases(root):
    owner = rows(root / "owner-reports-v1/queries.jsonl")
    osha = rows(root / "osha-letters-v1/queries.jsonl")
    support = rows(root / "community-v1/queries.jsonl")
    return [
        (name, case, case["guide"] if name == "support" else case["standards"][0])
        for name, cases in (("owner", owner), ("osha", osha), ("support", support))
        for case in cases
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--backend", required=True, choices=("ncs1", "cpu"))
    cli.add_argument("--cohort", choices=("owner", "osha", "support"))
    cli.add_argument("--glossary", action="store_true")
    cli.add_argument("--guide-spread", action="store_true")
    args = cli.parse_args()
    workflow = open_search(args.root, args.backend, glossary=args.glossary, spread=args.guide_spread)
    catalog = workflow.catalog
    cases = load_cases(args.root)
    if args.cohort:
        cases = [row for row in cases if row[0] == args.cohort]
    for _, case, _ in cases[:16]:
        workflow.search(case["text"], case["domain"])
    counts = defaultdict(Counter)
    times = defaultdict(list)
    outcomes = []
    def identities(indices):
        return [catalog.rows[i].get("page", catalog.rows[i]["id"]) for i in indices]

    for cohort, case, target in cases:
        domain = case["domain"]
        allowed = catalog.domains[domain]
        trace = {}
        start = perf_counter_ns()
        path, ordered = workflow.rank(case["text"], domain, allowed, False, trace)
        result = catalog.result("found" if len(ordered) else "no_match", path, ordered)
        elapsed = (perf_counter_ns() - start) / 1e6
        top = [v["id"] for v in result["hits"]]
        allowed_ids = set(identities(trace.get("lexical", []) + trace.get("semantic", [])))
        full = identities(ordered)
        selected = full.index(target) + 1 if target in full else None
        rank = top.index(target) + 1 if target in top else None
        if rank is not None:
            outcome = "hit10"
        elif target not in allowed_ids:
            outcome = "absent_from_candidates"
        elif selected is not None and selected > 10:
            outcome = "below_top10_at_guide_level" if domain == "store_security" else "below_top10"
        else:
            outcome = "lost_after_candidate_selection"
        counts[cohort].update([outcome])
        if rank == 1:
            counts[cohort].update(["hit1"])
        lexical = list(dict.fromkeys(identities(trace.get("lexical", []))))[:10]
        if target in lexical:
            counts[cohort].update(["lexical_hit10"])
        times[cohort].append(elapsed)
        outcomes.append({"id": case["id"], "cohort": cohort, "target": target, "rank": rank,
                         "outcome": outcome, "section_rank": selected, "top10": top})
    summary = {k: {**v, "cases": len(times[k]), "p95_ms": float(np.percentile(times[k], 95))}
               for k, v in counts.items()}
    destination = {"scope": "development and regressions", "catalog_revision": catalog.revision,
                   "glossary": args.glossary, "guide_spread": args.guide_spread,
                   "sources": {name: digest(args.root / name / "queries.jsonl") for name in
                               ("owner-reports-v1", "osha-letters-v1", "community-v1")},
                   **workflow.rank.graphs.identity, "groups": summary, "rows": outcomes}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(destination, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

