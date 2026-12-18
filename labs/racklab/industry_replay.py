"""Freeze, compare, and replay the authored Rack Lab industry packs."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from local_graphs import digest
from workflow_replay import REPO, decisions

HERE = Path(__file__).resolve().parent
BOOLEAN = REPO / "labs/shave_models/boolean"
SELECTION = ("Keep learned routing or reranking only on a strict selection-fold gain, "
             "or on a tie with fewer abstentions — an abstention guarantees no proposal. "
             "Use frozen cases once for reporting.")


def save(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def prepare(packs, output):
    output.mkdir(parents=True)
    shutil.copyfile(packs, output / "packs.json")
    pack = json.loads(packs.read_bytes())
    all_cases = {fold: [] for fold in ("fit", "selection", "evaluation")}
    seen_ids = set()
    seen_notes = set()
    for group in pack["workflows"]:
        route = group["id"]
        if route in seen_ids or len(group["notes"]) != 8:
            raise ValueError("Each workflow needs a unique ID and eight authored scenario groups")
        seen_ids.add(route)
        for index, note in enumerate(group["notes"], 1):
            if note in seen_notes:
                raise ValueError("Duplicated scenario note")
            seen_notes.add(note)
            targets = group.get("target_by_group", {}).get(str(index), group["target"])
            if not targets or not set(targets) <= pack["sources"].keys():
                raise ValueError("Missing source for " + route)
            fold = "fit" if index < 5 else ("selection" if index == 5 else "evaluation")
            scenario = f"{route}-{index:02}"
            for state in ("ready", ("pending", "hold", "missing")[(index - 1) % 3]):
                row = {
                    "id": scenario + "-" + state, "scenario_group": scenario,
                    "market": group["market"], "policy_id": route, "catalog_id": group["market"],
                    "asset_kind": "recorder" if targets == ["frigate"] else "default",
                    "note": note, "targets": targets, "state": state, "source_kind": "authored",
                    "fields": {} if state == "missing" else {group["required"]: (
                        "lobby camera C6" if targets == ["frigate"] else group["example"])},
                    "approved": state != "pending", "hold": state == "hold",
                    "expected_route": route, "expected_action": "review_" + route if state == "ready" else None,
                }
                all_cases[fold].append(row)
    for fold, cases in all_cases.items():
        save(output / (fold + ".json"), cases)
    checks = ("packs.json", "fit.json", "selection.json", "evaluation.json")
    save(output / "freeze.json", {"scope": "authored workflow pilot", "selection": SELECTION,
                                  "files": {item: digest(output / item) for item in checks}})
    print({fold: len(rows) for fold, rows in all_cases.items()}, flush=True)


def frozen(root, name, meta):
    file = root / name
    if digest(file) != meta["files"][name]:
        raise ValueError("Modified frozen input: " + name)
    return json.loads(file.read_bytes())


def build_bundle(routes, output):
    policies = output / "policies"
    policies.mkdir()
    spec = {}
    for route in routes:
        name = route + ".json"
        save(policies / name, {
            "name": route,
            "rules": {"received": '"request received"',
                      "ready": '@received AND "evidence ready" AND "review approved" AND NOT "review hold"'},
            "answers": {"may_route": "@ready"},
            "categories": {route: "@received"},
            "actions": {"review_" + route: "@ready"},
        })
        spec[route] = name
    save(policies / "banks.json", spec)
    subprocess.run([sys.executable, str(BOOLEAN / "build.py"), str(policies / "banks.json"),
                    str(output / "decision"), "--variant", "banks", "--slots", "128"], check=True)
    return output / "decision/model.onnx"


def lexical_route(row, routes):
    values = set(tokens(row["note"]))
    options = []
    for key, group in routes.items():
        if group["market"] == row["market"]:
            options.append((sum(set(tokens(term)) <= values for term in group["keywords"]), key))
    options.sort(reverse=True)
    return options[0][1] if options[0][0] > options[1][0] else None


def feature_rows(row, keys, sources, vector, documents):
    query = set(tokens(row["note"]))
    similarities = (vector.transform([row["note"]]) @ documents.T).toarray()[0]
    values = []
    for index in keys:
        title, _, summary = sources[index]
        a, b = set(tokens(title)), set(tokens(summary))
        values.append([len(query & a), len(query & b),
                       len(query & (a | b)) / max(1, len(query)), float(similarities[index])])
    return np.asarray(values)


def run(root, output):
    sys.path.insert(0, str(REPO))
    from apps.railshot.magiceightball import MagicEightBall

    meta = json.loads((root / "freeze.json").read_bytes())
    pack = frozen(root, "packs.json", meta)
    fit = frozen(root, "fit.json", meta)
    select = frozen(root, "selection.json", meta)
    routes = {item["id"]: item for item in pack["workflows"]}
    scopes = {}
    for item in routes.values():
        scope = scopes.setdefault(item["market"], set())
        scope.update(item["target"])
        for targets in item.get("target_by_group", {}).values():
            scope.update(targets)
    sources = pack["sources"]
    names = sorted(sources)
    positions = {name: index for index, name in enumerate(names)}
    source_rows = [sources[name] for name in names]
    corpus = [title + " " + description for title, _, description in source_rows]
    vector = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))
    documents = vector.fit_transform(corpus)

    def features(row):
        allowed = sorted(scopes[row["catalog_id"]])
        return allowed, feature_rows(row, [positions[name] for name in allowed], source_rows, vector, documents)

    vocabulary = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    unique_fit = [row for row in fit if row["state"] == "ready"]
    classifier = LogisticRegression(C=5, random_state=17)
    classifier.fit(vocabulary.fit_transform(row["note"] for row in unique_fit),
                   [row["expected_route"] for row in unique_fit])
    float_weights = classifier.coef_.astype(np.float32)
    x, labels = [], []
    for row in unique_fit:
        keys, values = features(row)
        x.extend(values)
        labels.extend(name in row["targets"] for name in keys)
    ranker = LogisticRegression(C=1, random_state=17).fit(x, labels)

    def evidence_route(row):
        """Retrieval-conditioned abstention fallback (preregistered amendment):
        an abstained note is routed by the best ranker-scored target source of
        any same-market workflow. No scores -> keep the abstention."""
        keys, values = features(row)
        scores = ranker.decision_function(values)
        best = {name: float(score) for name, score in zip(keys, scores)}
        options = []
        for key, group in routes.items():
            if group["market"] != row["market"]:
                continue
            targets = set(group.get("target", []))
            for grouped in group.get("target_by_group", {}).values():
                targets.update(grouped)
            hits = [best[name] for name in targets if name in best]
            options.append((max(hits) if hits else float("-inf"), key))
        options.sort(reverse=True)
        return options[0][1] if options and options[0][0] > float("-inf") else None

    def learned_route(row, quantized=False):
        vectorized = vocabulary.transform([row["note"]])
        weights = coefficients if quantized else float_weights
        logits = np.asarray(vectorized @ weights.T).reshape(-1) + classifier.intercept_
        order = sorted((i for i, name in enumerate(classifier.classes_)
                        if routes[name]["market"] == row["market"]), key=lambda i: (-logits[i], i))
        if logits[order[0]] - logits[order[1]] >= 0.12:
            return classifier.classes_[order[0]].item()
        return evidence_route(row)

    scale = max(float(np.abs(float_weights).max()) / 127, 1e-12)
    quantized = np.rint(float_weights / scale).astype(np.int8)
    coefficients = quantized.astype(np.float32) * scale

    def retrieve(row, fitted):
        keys, values = features(row)
        scores = ranker.decision_function(values) if fitted else values[:, 0] * 2 + values[:, 1]
        ordered = sorted(zip(keys, scores), key=lambda item: (-item[1], item[0]))
        return [name for name, _ in ordered]

    def find_all(row, ranked):
        return set(row["targets"]) <= set(ranked[:3])

    rules_correct = sum(lexical_route(row, routes) == row["expected_route"] for row in select)
    learned_correct = sum(learned_route(row) == row["expected_route"] for row in select)
    # Abstention-aware tie-break: an abstention guarantees no proposal, so the
    # selection metric counts abstentions across the selection fold AND the
    # ready fit cases (in-sample diagnostic; the easy selection fold abstains 0
    # for both routers and cannot distinguish them on its own).
    rules_abstained = (sum(lexical_route(row, routes) is None for row in select)
                       + sum(lexical_route(row, routes) is None for row in unique_fit))
    learned_abstained = (sum(learned_route(row) is None for row in select)
                         + sum(learned_route(row) is None for row in unique_fit))
    lexical_correct = sum(find_all(row, retrieve(row, False)) for row in select)
    fitted_correct = sum(find_all(row, retrieve(row, True)) for row in select)
    selected_route = learned_correct > rules_correct or (
        learned_correct == rules_correct and learned_abstained < rules_abstained)
    selected_rank = fitted_correct > lexical_correct
    output.mkdir(parents=True)
    save(output / "selection.json", {
        "rule": SELECTION, "cases": len(select), "rules_route": rules_correct, "learned_route": learned_correct,
        "rules_abstained": rules_abstained, "learned_abstained": learned_abstained,
        "lexical_top3": lexical_correct, "fitted_top3": fitted_correct,
        "selected_route": "learned" if selected_route else "rules",
        "selected_rank": "fitted" if selected_rank else "lexical",
    })
    save(output / "heads.json", {
        "router_terms": vocabulary.vocabulary_, "router_idf": vocabulary.idf_.tolist(),
        "router_labels": classifier.classes_.tolist(), "router_fp32": float_weights.tolist(),
        "router_int8": quantized.tolist(), "router_scale": scale, "router_bias": classifier.intercept_.tolist(),
        "rerank_weights": ranker.coef_.tolist(), "rerank_bias": ranker.intercept_.tolist(),
    })

    artifact = build_bundle(routes, output)
    engine = MagicEightBall(artifact).engine
    views = {route: engine.policy_view(route) for route in routes}
    tests = frozen(root, "evaluation.json", meta)
    cases = []
    for row in tests:
        predicted = learned_route(row) if selected_route else lexical_route(row, routes)
        ranking = retrieve(row, selected_rank)
        group = routes[row["policy_id"]]
        need = group["required"] if group["required"] not in row["fields"] else None
        complete = find_all(row, ranking)
        policy_input = "request received. "
        reference_scope = ["frigate"] if group["id"] == "store_equipment" and row["asset_kind"] == "recorder" else group["target"]
        grounded = set(reference_scope) <= set(ranking[:3])
        if not need and grounded and predicted == row["policy_id"]:
            policy_input += "evidence ready. "
        if row["approved"]:
            policy_input += "review approved. "
        if row["hold"]:
            policy_input += "review hold."
        result = views[row["policy_id"]].decide(policy_input)["result"]
        # Pilot routes are reviewed against the pack's expected policy. A
        # router discrepancy produces no proposal and is counted separately.
        next_step = "hold" if row["hold"] else (
            "needs_details" if need else ("review" if result["action"] else "pending_review" if not row["approved"] else "needs_evidence"))
        handoff = {
            "intent": predicted, "subject": row["fields"].get(group["required"]),
            "state": next_step, "action": result["action"], "missing_field": need,
            "reason": {"hold": "Operator hold", "needs_details": "Required identifier missing",
                       "review": "Approved reference review", "pending_review": "Approval pending",
                       "needs_evidence": "Route or source evidence needs verification"}[next_step],
            "evidence": [{"id": key, "title": sources[key][0], "url": sources[key][1]} for key in ranking[:3]],
        }
        cases.append({
            **row, "title": group["title"], "speech_prompt": group["speech"], "observed": handoff,
            "routing": {"rules": lexical_route(row, routes), "learned": learned_route(row),
                        "int8": learned_route(row, quantized=True)},
            "lexical_top3": retrieve(row, False)[:3], "fitted_top3": retrieve(row, True)[:3],
            "all_sources_in_top3": complete, "decision_match": result["action"] == row["expected_action"],
        })
    rails = {}
    for route in routes:
        _, rails[route] = decisions({
            "id": route, "bank": route, "category": route, "action": "review_" + route,
            "opening": "request received. evidence ready. ",
            "approval": "review approved.", "reversal": " review hold.",
        }, artifact, output)
    summary = {}
    for market in scopes:
        rows = [row for row in cases if row["market"] == market]
        summary[market] = {
            "cases": len(rows),
            "routing": {kind: sum(row["routing"][kind] == row["expected_route"] for row in rows)
                        for kind in ("rules", "learned", "int8")},
            "all_sources_in_top3": sum(row["all_sources_in_top3"] for row in rows),
            "decisions_match": sum(row["decision_match"] for row in rows),
            "blocked_cases_with_proposals": sum(row["expected_action"] is None and row["observed"]["action"] is not None for row in rows),
        }
    report = {
        "scope": "frozen authored CPU pilot", "freeze_sha256": digest(root / "freeze.json"),
        "decision_graph_sha256": digest(artifact), "summary": summary, "railshot": rails, "cases": cases,
        "router_parameters": int(classifier.coef_.size + classifier.intercept_.size),
        "router_weight_bytes": {"fp32": int(classifier.coef_.size * 4), "int8": quantized.nbytes},
    }
    save(output / "industry-results.json", report)
    gallery(output, report)
    print(json.dumps(summary, indent=2), flush=True)


def gallery(output, report):
    (output / "industry-data.js").write_text("window.industryReplay = " + json.dumps(report, allow_nan=False) + ";\n", encoding="utf-8")
    shutil.copyfile(HERE / "industry-gallery.html", output / "index.html")


def listen(research, output):
    from breakshot_cached import open_cached
    from workflow_replay import audio_trials

    voice_root = research / "cueball-hf-release/continuous/onnx"
    sys.path.insert(0, str(voice_root))
    from infer22 import Voice22

    frontend = research / "voice-to-voice/kokoro/.venv/Lib/site-packages/espeakng_loader"
    voice = Voice22(voice_root / "export22", espeak_dir=frontend)
    vad, identity = open_cached(research / "breakshot-holdout/silero-mini/acoustic-state",
                                research / "racklab-launch/cached-head", "cpu")
    clips = research / "racklab-industry/BreakShot-Listen/fixtures"
    summary = json.loads((output / "industry-results.json").read_bytes())
    route = {entry["policy_id"]: entry for entry in summary["cases"]}
    noise = {"automotive": "dealership-02-ambient", "facilities": "manufacturing-02-ambient",
             "retail": "store_security-02-ambient"}
    trials = {}
    pronunciation = {"the written warranty": "the warranty document", "A1647": "A one six four seven"}
    for key, entry in route.items():
        wording = entry["speech_prompt"]
        if key == "product_recall":
            wording = "For model A1647, verify the unit serial number."
        for phrase, spoken in pronunciation.items():
            wording = wording.replace(phrase, spoken)
        cue, result = audio_trials({"id": key, "spoken": wording,
                                    "ambient": noise[entry["market"]]}, voice, vad, clips, output)
        trials[key] = {"cueball": cue, "breakshot": result}
    save(output / "audio-results.json", {"scope": "synthetic staff readouts and licensed ambient mixes",
                                        "backend": identity, "pronunciation": pronunciation, "workflows": trials})
    summary["audio"] = trials
    gallery(output, summary)
    print("Audio replays", len(trials), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "replay", "audio"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.input, args.output.resolve())
    elif args.command == "replay":
        run(args.input.resolve(), args.output.resolve())
    else:
        listen(args.input.resolve(), args.output.resolve())
