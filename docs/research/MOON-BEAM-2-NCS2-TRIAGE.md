# Moon-Beam-2 on NCS2: first-pass triage

November 29, 2026

## Result

The NCS2 is present and healthy, but the published Moon-Beam-2 quant cannot be loaded directly through its installed runtime. The smallest listed GGUF is `Moon-Beam-2-8B-A1B-RP-LB2-IQ1_M.gguf` at 2,367,677,440 bytes. It is a GGUF file; the installed OpenVINO 2022.3 runtime exposes `ir`, `onnx`, `paddle` and `tf` frontends, with no GGUF frontend. Its weights alone are about 4.4 times the NCS2's 512 MiB device memory, before runtime state or activations.

The GGUF release also runs the merged trunk as a single pass. The model card says the full `L12–19 ×2` loop requires the separate `loopmb.py` and `loop_gates.pt` execution path.

The quant itself was not downloaded or loaded: the installed NCS2 runtime has no GGUF frontend, and the smallest file cannot fit in device memory even as weights alone.

## NCS2 lane check

- Windows enumerated USB `03E7:2485` as **Movidius MyriadX**.
- The isolated OpenVINO 2022.3.1 environment reports `CPU`, `GPU`, and `MYRIAD`. The MYRIAD plugin identifies the device as `1.1-ma2480` / Intel Movidius Myriad X VPU.
- A static MobileNetV2-12 canary compiled for the explicit `MYRIAD.1.1-ma2480` device with 8 SHAVEs and 8 CMX slices, then completed inference. Compile: **2,026 ms**. Ten warm inferences: **23.72 ms p50**, **23.88 ms mean**.
- The completed canary printed XLink semaphore cleanup errors at process shutdown; inference had already returned successfully.
- The shared bridge currently supplies the SHAVE count without the CMX-slice count. OpenVINO rejected that config, so the canary used a one-off invocation and left the bridge unchanged.

## What to tune next

Treat this as a model-port/student experiment, not a GGUF deployment. Export a small Moon-Beam-derived, fixed-shape ONNX slice and establish CPU parity before compiling it for MYRIAD. Start with one attention path plus one selected MoE expert; sweep batch 1 context lengths 1, 16 and 32, then add layers only while the complete graph, weights and activations remain within device memory. Compare one pass with the looped pass separately. Record the first unsupported operation, compile time, first-inference time, steady-state latency, and any host-to-stick transfer for every shape.

The practical target is a much smaller student or resident shard. The `IQ1_M` GGUF quant is still too large and is not a format this runtime can execute directly. The source preview supplies a LoRA adapter and loop code on top of the separate base model, so the looped path will need an explicit export before it can enter the NCS2 lane.

## References

- [Moon-Beam-2 GGUF model card](https://huggingface.co/tablinum/Moon-Beam-2-8B-A1B-GGUF-Research-Preview)
- [Moon-Beam-2 source preview](https://huggingface.co/tablinum/Moon-Beam-2-8B-A1B-Research-Preview)
- [Intel NCS2 product brief](https://www.intel.com/content/dam/support/us/en/documents/boardsandkits/neural-compute-sticks/MyriadXVPU-ProductBrief.pdf) (MA2485 has 4 Gbit / 512 MiB LPDDR4)
- [OpenVINO supported devices](https://docs.openvino.ai/2023.3/openvino_docs_OV_UG_supported_plugins_Supported_Devices.html) (NCS2 support is on the 2022.3 LTS line)
- [llama.cpp OpenVINO backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENVINO.md) (current backend documentation validates AI-PC CPU/GPU/NPU devices; it does not describe a MYRIAD target)
