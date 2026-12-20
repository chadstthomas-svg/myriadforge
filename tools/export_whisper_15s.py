"""Export the whisper-tiny encoder for a 15-second window — the verified shape.

The 30-second export ([1,80,3000]) drifts on the NCS2 (FP16 accumulation span)
and wedges the NCS1 infer queue; the 15-second window passes on both sticks.
The encoder refuses a shorter mel outright, so the window is cut in two places:
the length check (max_source_positions) and the positional table, which keeps
its first 750 rows. The artifact is 7.9M parameters / 31.7 MB FP32 (15.8 MB as
FP16 IR).

Runs in a host venv with torch + transformers:

    python tools/export_whisper_15s.py out/whisper-15s.onnx

Then lower LayerNormalization (the 2022.3 frontend segfaults on the torch-2.15
LN export) and verify:

    python tools/lower_layernorm.py out/whisper-15s.onnx out/whisper-15s-lowered.onnx --opset 11 --axes_attr
    tools\\ncs2\\.venv\\Scripts\\python.exe tools\\ncs2\\verify_2026.py out/whisper-15s-lowered.onnx --name whisper-tiny-encoder-15s --compare cosine
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

OPSET = 17  # torch emits LayerNormalization only from here; lower_layernorm.py rewrites it


def export(dest: Path, samples: int = 1500) -> dict:
    import torch
    import torch.nn as nn

    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny", torch_dtype=torch.float32).eval()
    encoder = model.model.encoder
    frames = samples // 2  # conv2 strides by 2: one output frame per two mel columns
    encoder.config.max_source_positions = frames
    table = encoder.embed_positions
    encoder.embed_positions = nn.Embedding(frames, table.embedding_dim)
    encoder.embed_positions.weight.data.copy_(table.weight.data[:frames])

    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    torch.onnx.export(
        encoder, (torch.randn(1, 80, samples),), str(dest), opset_version=OPSET,
        input_names=["mel"], output_names=["hidden"], dynamic_axes=None, do_constant_folding=True)
    return {"onnx": str(dest), "export_s": round(time.perf_counter() - t0, 1), "opset": OPSET,
            "input": f"[1,80,{samples}]", "output": f"[1,{frames},384]"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--samples", type=int, default=1500, help="mel frames along the time axis (1500 = 15 s)")
    a = ap.parse_args()
    print(json.dumps(export(a.dest, a.samples)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
