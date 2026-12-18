# BreakShot Listen ambient candidate

This experimental speech activity model accepts one normalized spectrogram with shape 1 × 1 × 40 × 200. It returns three logits in speech, noise, silence order. The host frames mono 16 kHz PCM. The gate uses the frozen 0.9 speech threshold.

| Result | Original v1 NCS1 | Band-aware candidate NCS1 |
| --- | ---: | ---: |
| Speech fires on 320 ambient windows | 204 | 12 |
| Clean speech window recall | 200/200 | 197/200 |
| Speech recall at +10 dB | 188/199 | 168/199 |
| Speech recall at 0 dB | 179/199 | 104/199 |
| Paired warm inference p95 | 4.08 ms | 3.12 ms |
| FP16 BIN weights | 2,614 bytes | 3,574 bytes |

Ambient false fires fell 94.1%. Recall at 0 dB is the main remaining quality gap. The ambient screen covers 10.75 minutes of discontinuous clips with weak labels. A sustained false-alert rate requires independent continuous recordings. The paired timings cover graph inference on 200 precomputed windows, five trials per window in one physical NCS1 session.

Train the two experimental architectures with [the ambient trainer](../../train_breakshot_ambient.py). Replay the fixed PCM fixtures with [the holdout evaluator](../../eval_vad_holdout.py). The [measurement record](external-holdout.json) identifies the ONNX and IR artifacts and both physical runs.

Training and validation use distinct speakers from LibriSpeech train-clean-100 and distinct uploaders from the CC0 subset of FSD50K dev. The external screen uses LibriSpeech dev-clean and the FSD50K eval subset. The corpus creators released LibriSpeech under CC BY 4.0 and FSD50K with clip-level Creative Commons licenses. [LibriSpeech source](https://www.openslr.org/12) · [FSD50K release and dataset attribution](https://zenodo.org/records/4060432)
