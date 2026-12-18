# BreakShot Listen duration-augmented candidate

The band-aware model uses the same fixed 1 × 1 × 40 × 200 log-mel input and the same 0.9 speech gate as the ambient candidate. The additional 2,346 windows use independently authored short eSpeak phrases, shortened LibriSpeech training audio at randomized offsets, ambient mixtures, and digital silence. The two architectures used the same new data and selected checkpoints on a separate validation split.

| NCS1 result | Ambient v2 | Duration v3 | Duration v3 max pool |
| --- | ---: | ---: | ---: |
| Clean frontline staff phrases | 1/24 | 24/24 | 24/24 |
| Frontline speech at +10 dB | 20/24 | 24/24 | 24/24 |
| Frontline speech at 0 dB | 17/24 | 23/24 | 24/24 |
| Frontline ambient-only fires | 2/24 | 2/24 | 3/24 |
| External clean speech | 197/200 | 200/200 | 196/200 |
| External speech at +10 dB | 168/199 | 198/199 | 189/199 |
| External speech at 0 dB | 104/199 | 149/199 | 150/199 |
| External ambient-only fires | 12/320 | 18/320 | 23/320 |

This folder contains the duration-augmented mean-pool candidate. It recovers short phrase detection and retains all clean external speech. Ambient fires and missed low-SNR speech remain release gaps. The max-pool model is retained in the experimental measurements for comparison. Both cohorts served as development diagnostics after the ambient-v2 evaluation.

[Training entry point](../../train_breakshot_duration.py) · [Holdout evaluator](../../eval_vad_holdout.py) · [CPU and NCS1 runtime contract](../vad-ambient-v2/README.md) · [NCS1 measurements](diagnostic.json)
