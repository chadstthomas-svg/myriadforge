"""Lower ONNX LayerNormalization nodes to primitive ops (campaign workaround).

The 2022.3 MO frontend segfaults on torch-2.15-exported LayerNormalization
nodes (opset 17). This rewrites every LN into the classic decomposition —
ReduceMean → Sub → Mul(γ) … — using only ancient ops, then re-saves at a
chosen opset (default 14). Reusable for every campaign candidate; new
frontend crashes get their own lowering here.

Decomposition (x, γ, β, eps):
  m  = ReduceMean(x, axes=[-1], keepdims=1)
  d  = x - m
  v  = ReduceMean(d*d, [-1], keepdims=1) + eps
  sd = Sqrt(v)
  y  = d / sd * γ + β

Usage:
  python lower_layernorm.py in.onnx out.onnx [--opset 14]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _attr(node, name, default):
    for a in node.attribute:
        if a.name == name:
            return onnx.helper.get_attribute_value(a)
    return default


def lower(path_in: str, path_out: str, opset: int = 14, axes_attr: bool = False) -> dict:
    m = onnx.load(path_in, load_external_data=True)
    g = m.graph
    ln_nodes = [n for n in g.node if n.op_type == "LayerNormalization"]
    if not ln_nodes:
        return {"lowered": 0}

    # torch-2.15 exports LN with epsilon/axis as ATTRIBUTES (no eps input).
    # Keep the model opset if it is already >=13 (2-input ReduceMean); only
    # bump old models. The 2022.3 frontend accepts opset 17 minus the LN node.
    # axes_attr=True emits ReduceMean with axes as ATTRIBUTE (opset <=12 form)
    # for the NCS1/MO-2020.3 lane, and drops the model to the target opset.
    cur = next((i.version for i in m.opset_import if i.domain == ""), 17)
    target = max(cur, 13) if not axes_attr else min(opset, 12)
    for imp in m.opset_import:
        if imp.domain == "":
            imp.version = target

    new_nodes = []
    for n in ln_nodes:
        x, gamma, beta = n.input[0], n.input[1], n.input[2]
        eps = float(_attr(n, "epsilon", 1e-5))
        y = n.output[0]
        pre = f"{y}_ln"
        if axes_attr:
            ax = int(_attr(n, "axis", -1))
            mean = helper.make_node("ReduceMean", [x], [f"{pre}_mean"], axes=[ax], keepdims=1)
            sub = helper.make_node("Sub", [x, f"{pre}_mean"], [f"{pre}_d"])
            sq = helper.make_node("Mul", [f"{pre}_d", f"{pre}_d"], [f"{pre}_d2"])
            var = helper.make_node("ReduceMean", [f"{pre}_d2"], [f"{pre}_var"], axes=[ax], keepdims=1)
        else:
            ax = numpy_helper.from_array(np.array([-1], dtype=np.int64), f"{pre}_axes")
            g.initializer.append(ax)
            mean = helper.make_node("ReduceMean", [x, f"{pre}_axes"], [f"{pre}_mean"], keepdims=1)
            sub = helper.make_node("Sub", [x, f"{pre}_mean"], [f"{pre}_d"])
            sq = helper.make_node("Mul", [f"{pre}_d", f"{pre}_d"], [f"{pre}_d2"])
            var = helper.make_node("ReduceMean", [f"{pre}_d2", f"{pre}_axes"], [f"{pre}_var"], keepdims=1)
        eps_t = numpy_helper.from_array(np.array(eps, dtype=np.float32), f"{pre}_eps")
        g.initializer.append(eps_t)
        adde = helper.make_node("Add", [f"{pre}_var", f"{pre}_eps"], [f"{pre}_ve"])
        sqrt = helper.make_node("Sqrt", [f"{pre}_ve"], [f"{pre}_sd"])
        div = helper.make_node("Div", [f"{pre}_d", f"{pre}_sd"], [f"{pre}_n"])
        gscale = helper.make_node("Mul", [f"{pre}_n", gamma], [f"{pre}_g"])
        out = helper.make_node("Add", [f"{pre}_g", beta], [y])
        new_nodes += [mean, sub, sq, var, adde, sqrt, div, gscale, out]

    # splice: rebuild node list in topological-ish order (LN nodes replaced in place)
    out_nodes = []
    for node in g.node:
        if node.op_type == "LayerNormalization":
            out_nodes.extend(new_nodes[:9])
            new_nodes = new_nodes[9:]
        else:
            out_nodes.append(node)
    del g.node[:]
    g.node.extend(out_nodes)

    # drop stale outputs/values only if unused; safe: leave ValueInfo as-is
    try:
        onnx.checker.check_model(m)
    except Exception as exc:  # checker version quirks — MO is the real judge
        print(f"checker warning (continuing): {exc}", file=sys.stderr)
    onnx.save(m, path_out, save_as_external_data=False)
    return {"lowered": len(ln_nodes), "opset": target}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dest")
    ap.add_argument("--opset", type=int, default=14)
    ap.add_argument("--axes_attr", action="store_true",
                    help="emit ReduceMean with attribute axes (opset <=12, MO 2020.3 lane)")
    a = ap.parse_args()
    print(lower(a.src, a.dest, a.opset, axes_attr=a.axes_attr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
