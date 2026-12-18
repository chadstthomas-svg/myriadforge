"""Deterministic candidate retrieval and evidence features for BankShot."""
from collections import Counter, defaultdict
import json
import re

import numpy as np


RRF_K = 40
LANE_LIMIT = 100
PAIR_LIMIT = 200
EXTRA_PAIR_FEATURES = 4
TOKEN = re.compile(r"[a-z0-9]+")


def glossary_pattern(definitions):
    names = sorted(definitions, key=lambda spelling: (-len(spelling), spelling))
    if not names:
        return None
    return re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b", re.I)


def source_id(row):
    return row.get("page", row["id"])


def fuse(lanes, limit, *, sources=None, per_source=None):
    scores = defaultdict(float)
    for items, weight in lanes:
        for rank, index in enumerate(dict.fromkeys(items), 1):
            scores[int(index)] += weight / (RRF_K + rank)
    ranked = sorted(scores, key=lambda index: (-scores[index], index))
    if per_source is None:
        return ranked[:limit]
    counts = Counter()
    selected = []
    for index in ranked:
        source = sources[index]
        if counts[source] >= per_source:
            continue
        counts[source] += 1
        selected.append(index)
        if len(selected) == limit:
            break
    return selected


def scoped_lexical(index, text, scope, *, expansions=None):
    from lexical_index import WORDS, ngrams

    text = text.lower()
    positions = np.searchsorted(index.docs, scope)
    tokens = Counter(WORDS.findall(text))
    grams = Counter(ngrams(text))
    lanes = []
    for name, counts, weight in (("body", tokens, 1.0), ("heading", tokens, 0.8), ("grams", grams, 0.55)):
        terms, factors = index.query(name, counts)
        if not len(terms):
            continue
        values = (index.postings[name][terms].T @ factors)[positions]
        order = np.argsort(-values, kind="stable")[:LANE_LIMIT]
        lanes.append((scope[order[values[order] > 0]], weight))
    if expansions is not None:
        votes = expansions.rank(tokens, scope)
        lanes.append((votes, 0.35))
    return fuse(lanes, LANE_LIMIT)


class ExpansionIndex:
    def __init__(self, file, catalog):
        data = json.loads(file.read_text(encoding="utf-8"))
        if data.get("catalog_sha256") != catalog.revision:
            raise ValueError("Expansion catalog digest mismatch")
        positions = {row["id"]: index for index, row in enumerate(catalog.rows)}
        self.postings = defaultdict(list)
        for identifier, terms in sorted(data["terms"].items()):
            if identifier not in positions or len(terms) > 8 or len(terms) != len(set(terms)):
                raise ValueError("Invalid document expansions")
            for term in terms:
                if not TOKEN.fullmatch(term):
                    raise ValueError("Invalid expansion term")
                self.postings[term].append(positions[identifier])

    def rank(self, tokens, scope):
        in_scope = set(scope)
        values = Counter(index for term in tokens for index in self.postings.get(term, ()) if index in in_scope)
        return sorted(values, key=lambda index: (-values[index], index))[:LANE_LIMIT]


def policy_features(matrix, candidate_ids, ranked, scores, sources):
    if not len(ranked):
        return 0.0, 0.0
    positions = {int(index): rank for rank, index in enumerate(candidate_ids) if index >= 0}
    first = int(ranked[0])
    top = positions[first]
    overlap = max(matrix[top, 8], matrix[top, 12], matrix[top, 16], matrix[top, 20])
    second = next((positions[int(index)] for index in ranked[1:] if sources[index] != sources[first]), None)
    score = float(scores[top])
    gap = 1.0 if second is None else (score - scores[second]) / max(1.0, abs(score), abs(scores[second]))
    return float(overlap), float(gap)


def section_features(engine, text, values, candidates):
    query = set(engine.matches(text))
    weights = engine.features.weights
    total = max(1.0, sum(weights.get(term, engine.features.rare) for term in sorted(query)))
    extra = np.zeros((len(candidates), EXTRA_PAIR_FEATURES), dtype=np.float32)
    for index, item in enumerate(candidates):
        if item < 0:
            break
        heading, title, body, lead = engine.features.catalog[item]
        terms = query & body.tokens
        if not terms:
            continue
        # A short span can be stronger evidence than the same terms spread
        # across a guide. Look at the first 128 tokens to bound host work.
        hits = [(pos, token) for pos, token in enumerate(body.text[:128]) if token in terms]
        left = 0
        seen = Counter()
        value = best = 0.0
        for spot, (pos, token) in enumerate(hits):
            if not seen[token]:
                value += weights.get(token, engine.features.rare)
            seen[token] += 1
            while pos - hits[left][0] >= 12:
                old = hits[left][1]
                seen[old] -= 1
                if not seen[old]:
                    value -= weights.get(old, engine.features.rare)
                left += 1
            best = max(value, best)
        strong = terms & (heading.tokens | title.tokens)
        heading_overlap = sum(weights.get(term, engine.features.rare) for term in sorted(strong))
        lead_overlap = len(terms & lead.tokens) / len(terms)
        extra[index] = (min(1.0, best / total), heading_overlap / total, lead_overlap,
                        len(terms) / max(1, len(query)))
    return np.concatenate((values, extra), axis=1)


class ProsePolicy:
    def __init__(self, path, catalog_sha, ranking, backend, profile_sha):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["catalog_sha256"], data["ranking"], data["backend"]) != (catalog_sha, ranking, backend):
            raise ValueError("Abstention policy does not match catalog, ranking and backend")
        if not data.get("eligible") or data.get("profile_sha256") != profile_sha:
            raise ValueError("Abstention policy has not qualified for this ranking profile")
        self.thresholds = data["thresholds"]
        expected = {"dealership", "manufacturing", "store_security"}
        if self.thresholds.keys() != expected:
            raise ValueError("Abstention policy requires thresholds for each vertical")
        for rules in self.thresholds.values():
            for key in ("min_overlap", "min_gap"):
                if type(rules[key]) not in (int, float) or not 0 <= rules[key] <= 1:
                    raise ValueError("Abstention thresholds must be in [0, 1]")

    def __call__(self, domain, overlap, gap):
        thresholds = self.thresholds[domain]
        if overlap < thresholds["min_overlap"]:
            return "no_match"
        if gap < thresholds["min_gap"]:
            return "ambiguous"
        return "found"
