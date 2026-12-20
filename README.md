# MyriadForge

**Reviving the Intel Neural Compute Stick (Movidius Myriad 2) — discontinued silicon, modern edge-AI.**

MyriadForge brings the original **Intel NCS1 / Myriad 2 (MA2450)** back to life as a
useful 2026 edge accelerator: a dual-backend OpenVINO **shim**, **async-pipelined
throughput**, and five real application pilots — all running on the actual stick,
not a simulator.

> The NCS1 was discontinued and dropped from OpenVINO after 2020.3. This project
> pins the last supporting runtime, wraps it behind a modern surface, and squeezes
> measurable speed out of it — honestly, with the hardware's real limits documented.

---

## Highlights (measured on real Myriad 2 silicon)

| Workload | Result |
|---|---|
| **MobileNetV2 gate** — sync baseline | 15.7 inf/s (p50 ~64 ms) |
| **MobileNetV2 gate** — async pipeline (2 requests) | **23.2 inf/s → +48%** |
| **kNN-as-MatMul** (10k×256 FP16 table, batch 32) | **~285 queries/sec** |
| **Footage triage** (video → gate → index) | 20 frames gated on-stick |
| **CPU smoke vs onnxruntime** | max diff **2.7e-06** |

The +48% comes from **overlapping USB transfer with on-stick compute** via multiple
in-flight async requests — not faster math (the firmware bounds single-inference
latency). Model batching does *not* help on Myriad 2; async pipelining does. See
[docs/NCS1_ROADMAP.md](docs/NCS1_ROADMAP.md) for the full evidence.

## Rack Lab industry workflows

Use [Rack Lab Fine-Tuning](docs/RACKLAB_FINE_TUNING.md) to fit a compact CPU
router or source reranker from labeled business notes. The
[industry expansion plan](docs/RACKLAB_INDUSTRY_PLAN.md) covers the primary
model builds, the older-hardware variants, and the public workflow demos.

## Why this exists

The Myriad 2 is a 12-SHAVE VLIW vector DSP USB accelerator that Intel abandoned.
It can't run LLMs or ASR — but it's a genuinely capable, ~1 W always-on **decision
engine** for static-shape FP16 workloads: CNN gates, MLPs, kNN-as-GEMM, DSP filters.
The 2026 application shape: a cheap always-on gate on the stick flags interesting
ranges, and an expensive host model (the "brain") only wakes up when needed.

## The shim architecture

```
modern apps / libs   → async orchestration, batching, modern preprocessing
THE SHIM             → apps/common/ov.py (dual-backend) + ncs1/ncs2 bridges
legacy device access → IECore 2020.3 (NCS1) / openvino.runtime 2022.3 (NCS2), isolated venvs
fixed hardware       → WinUSB + Myriad firmware + XLink USB protocol
```

One compat layer (`apps/common/ov.py`) detects whichever OpenVINO imports in the
active venv and exposes a single surface — so the **same five apps run unchanged**
on either the NCS1 (Myriad 2) or an NCS2 (Myriad X).

## The five application pilots (`apps/`)

| App | What it does |
|---|---|
| `apps/gate` | Decision-model gate: classifier + threshold → `myriadforge.event/1` trigger |
| `apps/footage` | Video → sampled frames → gate → timestamp/label/confidence index |
| `apps/podcast` | WAV → windows → gate → speech-event index |
| `apps/knn_engine` | kNN-as-MatMul vector search (table as constant GEMM weights) + capacity calculator |
| `apps/cascade` | Always-on gate fires → host Mirage describes the frame (latency chain) |

## Quickstart

[Rack Lab automotive CPU preview](docs/RACKLAB_AUTOMOTIVE.md) runs the cited recall and bulletin intake demo, with durable approval, retry, and hold events.

Four custom FP16 models now have physical NCS1 evaluation records covering speech commands, text intent routing, desktop control localization and browser target ranking. The model lab also includes a locally fine-tuned Cactus Needle UI adapter. [Model bundles, measurements and reproduction instructions](labs/shave_models/README.md)

Unsloth Studio can call evaluated NCS1/NCS2 workloads through a local MCP bridge. [Setup, supported tools and placement limits](docs/UNSLOTH_MYRIAD_MCP.md)
An image and caption encoder prototype runs both learned towers on NCS1 or NCS2, with a larger model for Myriad X. [Design and reproduction](docs/MYRIAD_DUAL_ENCODER.md)

[MagicEightBall](labs/shave_models/boolean/README.md) is a 131,072-token Boolean decision model that returns a yes/no answer, a category and a tool proposal in one pass. Its **480-byte** compact native build passed replay on the physical NCS1. [Physical size comparison](labs/shave_models/boolean/measurements/compact-gather-physical-ncs1.json) · [Release and CPU comparisons](labs/shave_models/boolean/RELEASE-NCS1.md) · [Industry starter packs](labs/shave_models/boolean/industries/frontline/README.md)

Native Windows only (the MYRIAD driver story is Windows-native — not WSL2).

```powershell
# 1. Set up the isolated OpenVINO 2020.3.2 venv for the NCS1 (idempotent):
powershell -ExecutionPolicy Bypass -File tools\ncs1\setup_env.ps1

# 2. Install the WinUSB driver for the stick (one elevated run; approve UAC):
powershell -ExecutionPolicy Bypass -File tools\ncs2\install_driver.ps1

# 3. Functional smoke test (ONNX -> FP16 IR -> CPU plugin vs onnxruntime):
tools\ncs1\.venv\Scripts\python.exe tools\ncs1\smoke_cpu.py

# 4. Discover lanes + run a real benchmark on the stick:
uv sync
uv run myriadforge devices
uv run myriadforge bench onnx-models/mobilenetv2-7 --device ncs1-myriad

# 5. Run every pilot on the stick, one summary report:
tools\ncs2\.venv\Scripts\python.exe tools\ncs2\demo_mvp.py --lane ncs1 --device myriad --full
```

Individual apps (run inside the NCS1 venv, from the repo root):

```powershell
tools\ncs1\.venv\Scripts\python.exe -m apps.footage.triage clip.mp4 --device myriad `
    --model models/ncs1/mobilenetv2-7.onnx --fps 2 --threshold 0.1 --pipeline 2
tools\ncs1\.venv\Scripts\python.exe -m apps.knn_engine.engine --n 10000 --device myriad
```

> Model artifacts and sample media are downloaded locally (git-ignored). The
> registry (`models/registry.json`) records their sources; `myriadforge ingest`
> and `tools/ncs*/setup_env.ps1` fetch what's needed.

## Device lanes

| id | device | runtime | status |
|---|---|---|---|
| `ncs1-myriad` | Intel NCS1 / Myriad 2 (MA2450) | OpenVINO 2020.3.2 (IECore, Py3.7) | the acquired unit |
| `ncs1-hetero` | NCS1 + CPU fallback | `HETERO:MYRIAD,CPU` | capability shim — unsupported ops run on CPU |
| `ncs2-myriad` | Intel NCS2 / Myriad X (MA2485) | OpenVINO 2022.3.1 (runtime, Py3.10) | ready for a unit |
| `myriad2-sim` | Myriad 2 behavioral sim | calibrated on real ma2450 data | always available |
| `myriad-sim` | Myriad X behavioral sim | synthetic constants | always available |

Simulated records are stamped `backend.simulated: true` — real and modeled data
never blend silently.

**Two shims, two gains.** The *throughput* shim (async pipelining) makes supported
models faster (+48%). The *capability* shim (`--device hetero`) makes more models
runnable: ops the Myriad 2 can't compile (e.g. the MobileNetV3-style `HardSigmoid`)
fall back to the host CPU automatically — a graph pure MYRIAD rejects runs on
`HETERO:MYRIAD,CPU`. See `tools/ncs1/capability_demo.py`.

## Documentation

- [docs/shave/](docs/shave/README.md) — **the SHAVE-side research program**: what we figured out
  training small task models for the Myriad vector DSPs, the complete [failure catalog](docs/shave/FAILURES.md)
  (what failed, root-caused, with numbers), and the [device & compiler quirks](docs/shave/DEVICE_QUIRKS.md)
  workarounds catalog (serializer floors, gather-width cliffs, wedge-prone ops, recurring miscompiles).
- [docs/research/](docs/research/) — the research plans and inventories that steered the program:
  the [NCS1 research plan](docs/research/NCS1-RESEARCH-PLAN.md), the pinned [Cactus model inventory](docs/research/CACTUS-MODEL-INVENTORY.md),
  the [unified NCS1/NCS2 plan](docs/research/MYRIADFORGE-UNIFIED-PLAN.md), the [Moon-Beam-2 NCS2 triage](docs/research/MOON-BEAM-2-NCS2-TRIAGE.md),
  and the [Unsloth shim design](docs/research/UNSLOTH-MYRIAD-SHIM.md).
- [labs/SUITES.md](labs/SUITES.md) — **the suite system**: 13 model suites under one contract
  (frozen spec → digest-verified fixtures → trainer → bundle → device evaluation), per-suite
  portability lane matrices (NCS1 / CPU / ORT / LiteRT / NCS2), and the build order.
- [docs/RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE.md](docs/RESEARCH_MYRIAD2_LIMITS_AND_MIRAGE.md) — the deep
  research: the measured cost decomposition (**72 % compute / 26 % transfer / 2.6 % dispatch**, compute at
  ~14 GFLOPS ≈ 10–18 % of peak), what public benchmarks actually show, and what Cactus Compute's **Mirage**
  is missing that an always-on gate fills.
- [docs/NCS1_ROADMAP.md](docs/NCS1_ROADMAP.md) — the Myriad 2 revival: hardware reality,
  bring-up gotchas, measured envelope, throughput shim, what fits/doesn't.
- [docs/NCS2_ROADMAP.md](docs/NCS2_ROADMAP.md) — the Myriad X lane (workstreams WS0–WS6).
- [Use-case guide](https://chadstthomas-svg.github.io/myriadforge/) — the site home: measured use cases,
  one page each with the exact setup, the exact commands, the measured numbers and the honest limits.
  Generated into `docs/index.html` and `docs/use-cases/` from `tools/usecase_guide/cases.py`; every number
  traces to a linked verdict file or campaign note.
- [Rack Lab Break Room](https://chadstthomas-svg.github.io/myriadforge/break-room/) — the model lineup, live demos, and industry examples.
- [MyriadForge hardware site](https://chadstthomas-svg.github.io/myriadforge/hardware/) — architecture, benchmarks, and stick setup.

## Development

```powershell
uv sync
uv run pytest        # hardware-free contract + sim + shim tests
python tools/usecase_pages.py   # regenerate the use-case guide (exit 1 on an unstyled class, a dangling tab, a broken link)
```

Hardware-dependent paths are exercised by the pilots themselves inside the isolated
venvs (`tools/ncs2/demo_mvp.py`), not by the unit suite.

## License

MIT — see [LICENSE](LICENSE).
