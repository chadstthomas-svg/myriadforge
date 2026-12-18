# Myriad image–text dual encoder

This lab trains an image encoder and a caption encoder into one retrieval space.
It targets tasks such as matching a picture to a catalog label or searching a
collection with a short description. Both learned towers run as static FP16
graphs on one device. The host decodes and crops images, packs UTF-8 bytes,
normalizes vectors, and computes cosine scores. A catalog can precompute its
vectors and keep only the query encoder on the latency path.

| Design | Device | Image input | Caption input | Vector | Learned parameters |
| --- | --- | --- | --- | --- | --- |
| Portable | NCS1 or NCS2 | RGB, 96 × 96 | Up to 64 UTF-8 bytes | 64 | 458,552 |
| Myriad X | NCS2 | RGB, 192 × 192 | Up to 128 UTF-8 bytes | 192 | 11,317,400 |

The image tower downsamples with stride-two 3×3 convolution, widens through
residual stages, and uses fixed average pooling and a 1×1 projection. The
larger variant adds channels and residual blocks at progressively smaller
resolutions. The caption tower uses 1×5 convolution across the byte sequence.
Each byte is packed as a pair of one-hot nibbles on the host. Its learned
features, pooling, and projection stay on the VPU. A fixed input layout and
ordinary convolutions avoid dynamic sequence shapes and a learned host
embedding lookup.

The two portable deployments use identical weights and vector space. The
larger variant keeps the portable 64-value descriptor and adds a separate
128-value detail descriptor in each graph. The device downsamples the image
for the portable branch and takes the first 64 caption bytes for its text
branch. The host normalizes the two parts independently and combines their
cosine scores with weights of 90% portable and 10% detail. Keep the larger
checkpoint in its own index. An index key should include the variant, both
model digests, and the preprocessing version.

## Train and export

The starting fixture contains 12 color and shape combinations. The trainer
generates randomized placements, scales, brightness, and backgrounds. It
uses multiple positive captions per class, symmetric contrastive loss, and
training-only classification heads. The final evaluation uses 36 held-out
images and a separate caption template. Both variants see the same 192px
renders at evaluation, area-downsampled for the portable tier. The larger
detail branch learns from the portable checkpoint's image and caption vectors
alongside the original training tasks. The exporter embeds both branches in
the larger variant.

Use Python 3.11 or newer with PyTorch 2.15, NumPy, and ONNX in the training
environment. Run from the repository root.

~~~powershell
python labs/myriad_dual_encoder/train.py portable models/dual-encoder/portable
python labs/myriad_dual_encoder/train.py myriad-x models/dual-encoder/myriad-x --teacher models/dual-encoder/portable/checkpoint.pt --epochs 34
~~~

Each directory contains two batch-one ONNX graphs, a manifest, CPU reference
embeddings and prepared replay inputs, and a PyTorch weights checkpoint.
The larger PyTorch checkpoint holds the detail branch. To re-export its
deployment, pass both its `--checkpoint` and the portable `--teacher` checkpoint.
Training artifacts stay in the local models directory.

## Replay and rank captions

Use the [NCS1](NCS1_ROADMAP.md) and [NCS2](NCS2_ROADMAP.md) setup scripts for the
separate OpenVINO 2020.3.2 and 2022.3.1 environments.

~~~powershell
$ncs1 = "tools/ncs1/.venv/Scripts/python.exe"
$ncs2 = "tools/ncs2/.venv/Scripts/python.exe"
$runner = "labs/myriad_dual_encoder/device.py"
$portable = "models/dual-encoder/portable"
$large = "models/dual-encoder/myriad-x"
& $ncs1 $runner $portable --lane ncs1 --out results/dual-encoder/portable-ncs1.json
& $ncs2 $runner $portable --lane ncs2 --out results/dual-encoder/portable-ncs2.json
& $ncs2 $runner $large --lane ncs2 --out results/dual-encoder/large-shave.json
& $ncs2 $runner $large --lane ncs2 --shaves 8 --cmx 8 --streams 2 --out results/dual-encoder/large-two-streams.json
& $ncs2 $runner $large --lane ncs2 --acceleration text-nce --out results/dual-encoder/large-text-nce.json
& $ncs2 $runner $large --lane ncs2 --acceleration nce --out results/dual-encoder/large-nce.json
~~~

The replay checks device identity, keeps both graphs loaded, and compares
device output to the CPU reference. A candidate fails replay if any raw tower
output falls below 0.995 cosine against its CPU counterpart or if any top choice differs. Report p95 latency
for a single warm request and throughput with two requests in flight on
NCS2. Compile and preprocessing time are separate from those figures.

When Pillow is installed in the selected device environment, pass a local
image and two or more captions to run the same towers and score new inputs.
The host corrects EXIF orientation and center-crops the image to the model's
square input.

~~~powershell
& $ncs1 $runner $portable --lane ncs1 --image sample.png --caption "red square" --caption "blue circle" --out results/dual-encoder/ranking.json
~~~

## Physical replay

Both models scored 34/36 on the final paired synthetic fixture. The portable
bundle shared one set of ONNX weights across both sticks. The larger bundle
loaded both FP16 graphs concurrently on the NCS2. It retained the portable
model's accuracy on these shapes. The fixture provides no evidence of a
retrieval improvement for real images.

| Device profile | Image p95 | Caption p95 | Images/s with two in flight | CPU top-choice agreement |
| --- | ---: | ---: | ---: | ---: |
| Portable NCS1 | 6.54 ms | 2.75 ms | — | 36/36 |
| Portable NCS2, 16 SHAVEs, one stream | 6.66 ms | 2.66 ms | 235.0 | 36/36 |
| Large, SHAVEs only, one stream | 38.29 ms | 5.82 ms | 28.6 | 36/36 |
| Large, SHAVEs only, two streams | 49.69 ms | 6.47 ms | 35.6 | 36/36 |
| Large, caption hardware convolution, one stream | 38.43 ms | 2.33 ms | 28.7 | 36/36 |
| Large, caption hardware convolution, two streams | 50.11 ms | 2.03 ms | 35.5 | 36/36 |
| Large, hardware convolution on both towers, one stream | 11.81 ms | 2.01 ms | 112.2 | 36/36 |

For this checkpoint, use one stream with caption hardware convolution for
lower image request latency. The two-stream version keeps the same replay correctness
and raises image throughput to about 35.5 images/s. Hardware convolution on
both towers reached 112 images/s but failed the raw image vector gate (minimum
cosine 0.898), so it remains experimental. The image-file demo ranked
“red circle” first on both tiers.

Timings come from one run per setting with 36 image inputs and 12 captions.
They are per-tower device request measurements. The two-in-flight run repeats
the prepared inputs three times. End-to-end application latency and energy
consumption need separate measurement.
[Replay records, graph digests, and larger image demo](../labs/myriad_dual_encoder/measurements.json)

## From prototype to a useful retrieval model

The synthetic fixture establishes data flow, device parity, and limited
retrieval behavior. For a production checkpoint, select licensed image and
caption pairs from the first target domain. Split by source collection and
near-duplicate cluster, mine negatives that share the same object or color,
and teach both sizes to match a stronger image–text model's similarity scores.
Keep the portable checkpoint as a quality floor for the larger model. See
[MobileCLIP](https://openaccess.thecvf.com/content/CVPR2024/html/Vasu_MobileCLIP_Fast_Image-Text_Models_through_Multi-Modal_Reinforced_Training_CVPR_2024_paper.html)
for a related distillation approach.

Choose the Myriad X operating point by recall at 1, 5, and 10, p95 at one
in-flight request, throughput at two requests, and measured joules per
completed query. Compare 16 SHAVEs and 16 CMX slices in one stream with two
streams sharing the same resource budget. Report cold graph load and host
preprocessing separately. Scale the image tower past this prototype only
when the larger model improves held-out recall or throughput at the same
quality. Parameter count alone does not establish hardware utilization.
Use the repo's [observed residency limits](NCS2_SHAVE_TUNING.md) when
scaling weights or activations.

The deployment interface for Unsloth would expose image-to-caption ranking on
the existing local MCP bridge. Include the variant, graph digests and device
placement in the tool response. Keep model acquisition, training, and index
construction outside the tool request.
