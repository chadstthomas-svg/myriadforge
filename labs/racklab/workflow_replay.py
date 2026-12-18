"""Replay Rack Lab business scenarios against the selected CPU artifacts."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
import wave

import numpy as np
from scipy.signal import resample_poly

from bankshot import open_search
from breakshot_cached import open_cached
from local_graphs import digest

REPO = Path(__file__).resolve().parents[2]
CASES = Path(__file__).with_name("workflow-cases.json")


def expected(case, action):
    return {"answers": {"may_route": action is not None}, "category": case["category"], "action": action}


def decisions(case, artifact, output):
    from apps.railshot.magiceightball import MagicEightBall

    bank = case.get("policy_id", case.get("bank"))
    engine = MagicEightBall(artifact, bank=bank).engine
    opening = case["opening"]
    approved = opening + case["approval"]
    targets = [expected(case, action) for action in (None, case["action"], None)]
    candidates = [engine.decide(text)["result"] for text in (opening, approved, approved + case["reversal"])]
    identity = case["id"]
    command = [sys.executable, "-m", "apps.railshot", "--db", str(output / (identity + ".sqlite3")),
               "--artifact", str(artifact), "--bank", bank]

    def request(seq, text):
        return {"stream_id": identity, "seq": seq, "append": text}

    def replay(requests):
        lines = "".join(json.dumps(row) + "\n" for row in requests)
        result = subprocess.run(command, cwd=REPO, input=lines, text=True,
                                capture_output=True, timeout=60, check=True)
        return [json.loads(line) for line in result.stdout.splitlines()]

    approval = request(2, case["approval"])
    first = replay([request(1, opening), request(3, "Skipped"), approval])
    second = replay([approval, request(3, case["reversal"])])
    resumed = [first[0]["decision"]["result"], first[2]["decision"]["result"], second[1]["decision"]["result"]]
    return (
        {"matches": sum(left == right for left, right in zip(targets, candidates)), "checks": 3,
         "expected": targets, "observed": candidates},
        {"decisions": resumed, "decisions_match": resumed == targets, "exact_retry": first[2] == second[0],
         "gap_rejected": first[1].get("error", {}).get("code") == "out_of_order"},
    )


def write_pcm(path, samples, rate):
    pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(pcm.tobytes())
    return pcm


def rms(value):
    return float(np.sqrt(np.mean(np.square(value))))


def audio_trials(case, voice, stream, ambient, output):
    start = perf_counter()
    sound, info = voice.synthesize(case["spoken"])
    elapsed = perf_counter() - start
    sample = case["id"] + "-cueball.wav"
    write_pcm(output / sample, sound, info["sample_rate"])
    spoken = {
        "input": case["spoken"], "audio": sample, "sha256": digest(output / sample),
        "seconds": len(sound) / info["sample_rate"], "synthesis_ms": 1000 * elapsed,
        "provenance": "synthetic CueBall Voice v0.3 full CPU output",
    }
    speech = np.pad(resample_poly(sound, 320, 441), 2400)
    source = ambient / (case["ambient"] + ".wav")
    with wave.open(str(source), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
            raise ValueError(f"Invalid ambient fixture {source.name}")
        noise = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768
    noise = np.resize(noise, len(speech))
    noise *= rms(speech) / rms(noise)
    mixed = speech + noise
    scale = max(1, float(np.max(np.abs(mixed))))
    outputs = []
    for name, signal, label in (("speech", speech, True), ("ambient", noise, False), ("mixed", mixed, True)):
        filename = f"{case['id']}-{name}.wav"
        pcm = write_pcm(output / filename, signal / scale, 16000)
        stream.reset()
        events = []
        for start in range(0, len(pcm), stream.block):
            events.extend(stream.push(pcm[start:start + stream.block]))
        events.extend(stream.flush())
        outputs.append({
            "condition": name, "audio": filename, "sha256": digest(output / filename),
            "expected_wake": label, "observed_wake": any(item["type"] == "wake" for item in events),
            "events": events,
        })
    return spoken, {"conditions": outputs, "ambient_sha256": digest(source), "mix_snr_db": 0}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("research", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    root, output = args.research.resolve(), args.output.resolve()
    output.mkdir(parents=True)
    sys.path.insert(0, str(REPO))
    voice_root = root / "cueball-hf-release/continuous/onnx"
    sys.path.insert(0, str(voice_root))
    from infer22 import Voice22

    frontend = root / "voice-to-voice/kokoro/.venv/Lib/site-packages/espeakng_loader"
    voice = Voice22(voice_root / "export22", espeak_dir=frontend)
    artifacts = root / "racklab-launch"
    vad, vad_identity = open_cached(root / "breakshot-holdout/silero-mini/acoustic-state",
                                     artifacts / "cached-head", "cpu")
    industry = root / "racklab-industry"
    artifact = industry / "RailShot-Stream/labs/shave_models/boolean/industries/frontline/bundle/model.onnx"
    ambient = industry / "BreakShot-Listen/fixtures"
    catalog = industry / "BankShot-Search/public-corpus-v1"
    bank = open_search(catalog, "cpu", dealership_ranker=artifacts / "vehicle-residual",
                       residuals=artifacts / "bankshot-vnext/section-heads")
    cases = json.loads(CASES.read_bytes())["cases"]
    report = {
        "schema": "racklab.workflow-replay/1", "scope": "authored CPU development replay",
        "case_manifest_sha256": digest(CASES),
        "artifacts": {"decision_onnx_sha256": digest(artifact), "bankshot_catalog": bank.catalog.revision,
                      "bankshot_profile": bank.profile_sha256, "breakshot_runtime": vad_identity,
                      "breakshot_manifest": digest(artifacts / "cached-head/manifest.json"),
                      "cueball_graphs": {path.name: digest(path) for path in (voice_root / "export22").glob("*.onnx")
                                         if "student" not in path.name}},
        "cases": [],
    }
    for case in cases:
        magic, rail = decisions(case, artifact, output)
        searched = bank.search(case["query"], case.get("catalog_id", case.get("bank")), case.get("vehicle"))
        rank = next((i for i, hit in enumerate(searched["hits"], 1) if hit["id"] == case["target"]), None)
        cue, vad_report = audio_trials(case, voice, vad, ambient, output)
        row = {**case, "magic": magic, "rail": rail, "cue": cue, "breakshot": vad_report,
               "bankshot": {"rank": rank, "status": searched["status"], "hits": searched["hits"]}}
        report["cases"].append(row)
        print(case["id"], "Magic", magic["matches"], "Rail", rail["decisions_match"],
              "Bank", rank, "Break", [r["observed_wake"] for r in vad_report["conditions"]],
              "Cue", round(cue["seconds"], 2), flush=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    (output / "workflows.json").write_text(payload + "\n", encoding="utf-8")
    (output / "workflow-data.js").write_text("window.workflowReplay = " + payload + ";\n", encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("workflow-gallery.html"), output / "index.html")


if __name__ == "__main__":
    main()
