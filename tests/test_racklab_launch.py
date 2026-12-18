"""Fixed launch workflows and checks that experimental evidence cannot publish."""
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs" / "racklab"))
from acceptance import check_model, launch_status, roles_for
from bankshot import Catalog, Search
from bankshot_cohort import choose_thresholds, validate_holdout
from bankshot_rank import fuse, glossary_pattern, scoped_lexical
from bankshot_vehicle import ordered, top_semantic
from breakshot import BLOCK, FRAME, Stream
from breakshot_cached import CachedStream, FeatureCache
from freeze import create
from local_graphs import digest
from metrics import bank, paired_lower


@pytest.fixture
def search():
    rows = [
        dict(id="nhtsa/20V123000", title="Recall", domain="dealership",
             source="https://example.com/recall", affected_vehicles=[("Ford", "F-150", 2020)]),
        dict(id="cfr/1910.147", title="Lockout", domain="manufacturing", source="https://example.com/osha"),
        dict(id="frigate/troubleshooting/recordings/0000", title="Recordings", domain="store_security",
             source="https://example.com/item", page="troubleshooting/recordings"),
        dict(id="frigate/troubleshooting/recordings/0001", title="Recorder section", domain="store_security",
             source="https://example.com/second", page="troubleshooting/recordings"),
    ]
    return Search(Catalog(rows, "frozen"), lambda _, __, allowed, ___: ("test", allowed))


def test_exact_ids_and_ambiguity(search):
    assert search.search("20V123000", "dealership")["hits"][0]["id"] == "nhtsa/20V123000"
    assert search.search("29 CFR 1910.147", "manufacturing")["hits"][0]["id"] == "cfr/1910.147"
    assert search.search("20V123000 or 20V543000?", "dealership")["status"] == "ambiguous"
    assert search.search("20V543000", "dealership")["status"] == "no_match"


def test_typed_vehicle_and_source_scope(search):
    assert search.search("", "dealership", (2020, "FORD", "F-150"))["path"] == "vehicle"
    assert search.search("", "dealership", (2021, "FORD", "F-150"))["status"] == "no_match"
    assert search.search("", "dealership", ("new", "FORD", "F-150"))["status"] == "needs_details"
    assert search.search("", "dealership")["status"] == "needs_details"
    result = search.search("no recordings", "store_security")
    assert result["catalog_revision"] == "frozen"
    assert [r["url"] for r in result["hits"]] == ["https://docs.frigate.video/troubleshooting/recordings/"]
    assert search.search("records", "other")["status"] == "unsupported"


def test_canonical_guide_lookup_and_explicit_standard_name(search):
    answer = search.search("https://docs.frigate.video/troubleshooting/recordings/#faq", "store_security")
    assert answer["path"] == "guide_reference"
    assert answer["hits"][0]["id"] == "troubleshooting/recordings"
    assert search.search("troubleshooting/unknown", "store_security")["status"] == "no_match"
    assert search.search("https://example.com/troubleshooting/recordings/", "store_security")["path"] == "test"
    search.standard_codes = {"loto": "1910.147"}
    assert search.search("LOTO", "manufacturing")["hits"][0]["id"] == "cfr/1910.147"


def test_glossary_expansion_respects_word_boundaries():
    pattern = glossary_pattern({"hazcom": "Hazard Communication standard", "psm": "Process Safety Management"})
    assert pattern.findall("Compare (HAZCOM) and PSM with hazcompliance.") == ["HAZCOM", "PSM"]
    assert glossary_pattern({}) is None


def test_fusion_cap_keeps_distinct_guides_after_rank_fusion():
    sources = ["guide-a", "guide-a", "guide-b", "guide-c"]
    lists = (([0, 1, 2], 1.0), ([1, 0, 3], 0.8))
    assert fuse(lists, 3, sources=sources, per_source=1) == [0, 2, 3]


def test_lexical_limit_applies_after_document_scope(monkeypatch):
    pytest.importorskip("scipy")
    from scipy.sparse import csr_matrix

    monkeypatch.setitem(sys.modules, "lexical_index",
                        SimpleNamespace(WORDS=re.compile(r"\w+"), ngrams=lambda text: ()))
    # Rows 0–100 outrank 101 globally and would push it out of a global
    # top 100. Row 102 has no evidence and should remain unranked.
    weights = csr_matrix([[3.0] * 101 + [1.0, 0.0]])
    index = SimpleNamespace(
        docs=np.arange(103),
        postings={"body": weights, "heading": weights},
        query=lambda lane, counts: (np.array([0]), np.array([1.0])) if counts else ([], []),
    )
    assert scoped_lexical(index, "guarding", np.array([101, 102])) == [101]


def test_abstention_operating_point_preserves_ranked_positives():
    thresholds, evidence = choose_thresholds(
        [("found", (0.8, 0.5)), ("found", None)],
        [("no_match", (0.05, 0.5)), ("ambiguous", (0.6, 0.01))],
    )
    assert evidence == {"hit10": 1.0, "negative_correct": 1.0, "eligible": True}
    assert thresholds["min_overlap"] > 0.05
    assert thresholds["min_gap"] > 0.01


def test_holdout_rejects_seen_normalized_queries_and_source_groups():
    item = {"id": "new-case", "domain": "manufacturing", "text": "Lathe guard?", "group": "letter-family-1",
            "label": "answerable", "source_kind": "authored", "targets": ["cfr/1910.212"]}
    with pytest.raises(ValueError, match="Duplicate or seen"):
        validate_holdout([item], [{**item, "text": "LATHE GUARD"}], [])
    with pytest.raises(ValueError, match="source group"):
        validate_holdout([item], [{**item, "text": "Different question"}], [])


def posterior(pcm, previous, context):
    return np.asarray([float((pcm[i:i + FRAME] > 0).any()) for i in range(0, len(pcm), FRAME)])


def collect(stream, data, length):
    events = []
    for at in range(0, len(data), length):
        events.extend(stream.push(data[at:at + length]))
    return events + stream.flush()


def test_stream_chunk_boundaries_and_flush():
    spoken = np.ones(BLOCK + 637, dtype=np.int16)
    silence = np.zeros(9000, dtype=np.int16)
    audio = np.concatenate((silence, spoken, silence, spoken))
    reference = collect(Stream(posterior), audio, BLOCK)
    assert reference == collect(Stream(posterior), audio, 311)
    assert [r["type"] for r in reference] == ["wake", "interval", "wake", "interval"]
    assert reference[-1]["end"] == len(audio)


def test_short_blocks_carry_one_bounded_history():
    half = BLOCK // 2
    samples = np.arange(4 * half, dtype=np.int16)
    context = []

    def observe(pcm, history, prior):
        context.append((len(history), prior.copy()))
        return np.zeros(len(pcm) // FRAME)

    assert collect(Stream(observe, block=half), samples, 719) == []
    assert [count for count, _ in context] == [0, half, BLOCK, BLOCK]
    assert not context[2][1].any()
    np.testing.assert_allclose(context[3][1], samples[half - 64:half] / 32768)


def test_stream_reset_and_invalid_input():
    stream = Stream(posterior)
    with pytest.raises(ValueError, match="PCM16"):
        stream.push(np.zeros((BLOCK, 2), dtype=np.int16))
    assert stream.push(np.ones(1024, dtype=np.int16)) == []
    stream.reset()
    assert collect(stream, np.zeros(BLOCK + 1, dtype=np.int16), 13) == []
    assert stream.flush() == []
    with pytest.raises(RuntimeError, match="Reset"):
        stream.push(np.zeros(16, dtype=np.int16))


def test_finite_feature_cache_is_cleared_between_recordings():
    step = BLOCK // 2
    packets = []

    def frame(pcm):
        return np.zeros((8, 576), np.float32), (len(pcm)+FRAME-1)//FRAME

    def transform(_):
        return np.full((1, 32, 8, 1), 0.5, np.float32)

    def scan(packet):
        packets.append(packet["packet"].copy())
        return np.zeros(136, np.float32)

    stream = CachedStream(FeatureCache((frame, lambda x: x), transform, scan, 128))
    for _ in range(2):
        stream.push(np.zeros(step, np.int16))
    stream.reset()
    stream.push(np.zeros(step, np.int16))
    assert not packets[0][:, :16, :128].any()
    assert packets[1][:, :16, 120:128].min() == 0.5
    np.testing.assert_array_equal(packets[0], packets[2])


def test_absent_holdouts_fail_closed(tmp_path):
    ready = launch_status(tmp_path)
    assert ready["ready"] is False
    assert ready["models"]["bankshot"]["missing"] == ["freeze.json", "results.json"]


def test_freeze_refuses_overwrite_and_mutated_artifacts(tmp_path):
    file = tmp_path / "fixture.json"
    file.write_text("{}")
    design = {"model": "bankshot", "roles": {role: [file.name] for role in roles_for("bankshot")}}
    create(tmp_path, design)
    with pytest.raises(FileExistsError):
        create(tmp_path, design)
    (tmp_path / "results.json").write_text(json.dumps({"freeze_sha256": digest(tmp_path / "freeze.json")}))
    assert check_model("bankshot", tmp_path)["shared"]["frozen_inputs"] is True
    file.write_text("{\"changed\": true}")
    result = check_model("bankshot", tmp_path)
    assert result["shared"]["frozen_inputs"] is False
    assert result["ready"] is False


def test_vehicle_candidate_cut_uses_document_id_for_score_ties():
    scores = np.asarray([7., 2., 5., 2., 5., 5., 1., 5.])
    scoped_ids = np.asarray([1, 2, 3, 4, 5, 6, 7])
    for cap in (1, 3, 7, 9):
        assert np.array_equal(top_semantic(scores, scoped_ids, cap), ordered(scores, scoped_ids)[:cap])


def test_grouped_scoring_and_missing_baseline_rows():
    names = ("dealership", "manufacturing", "store_security")
    labels = ("answerable", "answerable", "no_match")
    cases = [dict(id=f"{d}:{n}", domain=d, group=f"source-{n}", label=label,
                  targets=["intended"], source_kind="real", vehicle=n == 0)
             for d in names for n, label in enumerate(labels)]
    control = {r["id"]: dict(top10=["other"], status="found", ms=10) for r in cases}
    candidate = {r["id"]: dict(top10=["intended"], status="found", ms=20)
                 if r["label"] == "answerable" else dict(top10=[], status="no_match", ms=1)
                 for r in cases}
    lanes = dict(candidate=candidate, incumbent=control, cpu=control)
    stats = bank(cases, lanes)
    assert stats["manufacturing"]["hit10"] == 1
    assert stats["manufacturing"]["negative_correct"] == 1
    assert stats["manufacturing"]["mrr_gain_cpu_lower95"] == 1
    assert stats["dealership"]["vehicle_hit1_gain_vs_cpu"] == 1
    assert paired_lower(["cluster1", "cluster2"], [0, 0], [1, 1]) == 0
    del candidate[cases[0]["id"]]
    with pytest.raises(ValueError, match="frozen case IDs"):
        bank(cases, lanes)
