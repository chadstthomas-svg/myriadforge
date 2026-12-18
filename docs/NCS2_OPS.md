# Myriad X op-support matrix (empirical)

Generated 2026-12-18 by `tools/ncs2/op_matrix.py` on real ma2480 silicon —
OpenVINO 2022.3.1, ONNX opset 11, FP16 IR, explicit 8 SHAVE / 8 CMX config, one minimal
graph per op (the same builders as [NCS1_OPS](NCS1_OPS.md)), subprocess-per-op with a
75s hang timeout. `MO_FAIL` = Model Optimizer could not convert the graph itself;
`REJECT` = converted fine but the MYRIAD plugin refused to compile/infer it; `HANG` = never returned;
`DEVICE_WEDGE` = the host USB path wedged before a verdict could be taken (transient, re-probe later).

**Summary:** {"OK": 60, "CHECK_FAIL": 1, "REJECT": 4, "MO_FAIL": 3} of 68 ops.

| Op | Family | Status | Detail |
|---|---|---|---|
| `Conv` | conv/pool | OK |  |
| `Relu` | activation | OK |  |
| `Sigmoid` | activation | OK |  |
| `Tanh` | activation | OK |  |
| `LeakyRelu` | activation | OK |  |
| `Prelu` | activation | CHECK_FAIL | No Op registered for Prelu with domain_version of 11

==> Context: Bad node spec |
| `Elu` | activation | OK |  |
| `Selu` | activation | REJECT | [ GENERAL_ERROR ] 
C:\Jenkins\workspace\private-ci\ie\build-windows-vs2019\b\rep |
| `HardSigmoid` | activation | REJECT | [ GENERAL_ERROR ] 
C:\Jenkins\workspace\private-ci\ie\build-windows-vs2019\b\rep |
| `Softplus` | activation | OK |  |
| `Softsign` | activation | OK |  |
| `Softmax` | activation | OK |  |
| `LogSoftmax` | activation | OK |  |
| `Erf` | activation | OK |  |
| `Sign` | activation | REJECT | [ GENERAL_ERROR ] 
C:\Jenkins\workspace\private-ci\ie\build-windows-vs2019\b\rep |
| `Add` | math | OK |  |
| `Mul` | math | OK |  |
| `Sub` | math | OK |  |
| `Div` | math | OK |  |
| `Pow` | math | OK |  |
| `Exp` | math | OK |  |
| `Log` | math | OK |  |
| `Sqrt` | math | OK |  |
| `Abs` | math | OK |  |
| `Neg` | math | OK |  |
| `Floor` | math | OK |  |
| `Round` | math | OK |  |
| `MatMul` | math | OK |  |
| `Gemm` | math | OK |  |
| `Transpose` | tensor | OK |  |
| `Reshape` | tensor | OK |  |
| `Flatten` | tensor | OK |  |
| `Squeeze` | tensor | OK |  |
| `Unsqueeze` | tensor | OK |  |
| `Concat` | tensor | OK |  |
| `Slice11` | tensor | OK |  |
| `Cast` | tensor | OK |  |
| `Gather` | tensor | OK |  |
| `Tile11` | tensor | OK |  |
| `Expand8` | tensor | MO_FAIL | While validating ONNX node '<Node(Expand): output>':
Check 'DimType::broadcast_m |
| `Shape` | tensor | OK |  |
| `Pad11` | tensor | OK |  |
| `Transpose4d` | tensor | OK |  |
| `MaxPool` | conv/pool | OK |  |
| `AveragePool` | conv/pool | OK |  |
| `GlobalAveragePool` | conv/pool | OK |  |
| `GlobalMaxPool` | conv/pool | OK |  |
| `ConvTranspose` | conv/pool | OK |  |
| `DepthToSpace` | conv/pool | OK |  |
| `SpaceToDepth` | conv/pool | OK |  |
| `LpNormalization` | conv/pool | OK |  |
| `LRN` | conv/pool | OK |  |
| `BatchNormalization` | conv/pool | OK |  |
| `Resize11` | conv/pool | OK |  |
| `ReduceMean` | reduction | OK |  |
| `ReduceSum` | reduction | OK |  |
| `ReduceMax` | reduction | OK |  |
| `ArgMax` | reduction | OK |  |
| `ArgMin` | reduction | OK |  |
| `TopK10` | data-dependent | OK |  |
| `CumSum` | data-dependent | REJECT | [ GENERAL_ERROR ] 
C:\Jenkins\workspace\private-ci\ie\build-windows-vs2019\b\rep |
| `NonZero` | data-dependent | OK |  |
| `Where` | data-dependent | OK |  |
| `ScatterND` | data-dependent | MO_FAIL | While validating ONNX node '<Node(ScatterND): output>':
Check 'updates_shape.siz |
| `Clip_afterConv` | data-dependent | OK |  |
| `Expand_afterConv` | tensor | MO_FAIL | While validating ONNX node '<Node(Reshape): r>':
Check 'backward_compatible_chec |
| `Shape_afterConv` | tensor | OK |  |
| `Clip11` | data-dependent | OK |  |

Unknown ops in a graph should be assumed HETERO-fallback until probed.

_This table is generated - do not edit by hand._
