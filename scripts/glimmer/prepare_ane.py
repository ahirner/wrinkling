"""Extend Luoke's pinned Core AI export to 128K on M5 without requantizing the weights."""

import json
import subprocess
import sys
from functools import reduce
from pathlib import Path
from tempfile import TemporaryDirectory

from coreai._compiler import ir
from coreai._compiler.dialects import coreai as ai
from coreai.authoring.asset import AIProgram
from ane_runtime import FORGE, require_ane

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "models/luokelabs__Muse-Glimmer-1.5-30B-CoreAI-ANE"
BUILD = ROOT / "build/glimmer-ane"
MODEL = BUILD / "model-128k"
CONTEXT = 131072
sys.path.append(str(FORGE / "swift_bridge"))
import coreai_bridge


def constant(value):
    shape = f"{len(value)}x" if isinstance(value, list) else ""
    return ai.ConstantOp(ir.Attribute.parse(f"dense<{value}> : tensor<{shape}si32>")).result


def section(tensor, axis, start, size):
    lo, hi = [0, 0, 0], list(tensor.type.shape)
    lo[axis], hi[axis] = start, start + size
    return ai.SliceOp(tensor, constant(lo), constant(hi), constant([1, 1, 1])).result


def add(x, y):
    return ai.BroadcastingAdd(x, y).result


def matmul(x, y):
    return ai.BroadcastingBatchMatmul(x, y).result


def attention(query, keys, values, mask, scores, new_values):
    context = keys.type.shape[-1]
    if context == 4096:
        axis = constant(2)
        history = add(matmul(query, keys), mask)
        probs = ai.SoftmaxOp(ai.ConcatOp(axis, [history, scores]).result, axis).result
        past = section(probs, 2, 0, context)
        current = section(probs, 2, context, scores.type.shape[-1])
        return add(matmul(past, values), matmul(current, new_values))

    # M5 rejects the original running softmax and a single wide softmax.
    # Each block's share of the denominator is exp(local_max - global_max) / max(softmax(block)).
    blocks = [(scores, new_values)]
    for start in range(0, context, 8192):
        history = matmul(query, section(keys, 2, start, 8192))
        blocks.append((add(history, section(mask, 2, start, 8192)), section(values, 1, start, 8192)))
    axes = constant([2])
    peaks = [ai.ReduceMaxOp(s, axes).result for s, _ in blocks]
    peak = reduce(lambda x, y: ai.BroadcastingMaximum(x, y).result, peaks)
    weights, weighted_values = [], []
    for (s, v), local in zip(blocks, peaks):
        probs = ai.SoftmaxOp(s, constant(2)).result
        scale = ai.ExpOp(ai.BroadcastingSub(local, peak).result).result
        weight = ai.BroadcastingDivide(scale, ai.ReduceMaxOp(probs, axes).result).result
        if context == CONTEXT:
            # At 128K even uniform scores overflow the FP16 denominator. Scale both sums by 1/128.
            factor = ai.ConstantOp(ir.Attribute.parse("dense<0.0078125> : tensor<f16>")).result
            weight = ai.BroadcastingMul(weight, factor).result
        weights.append(weight)
        weighted_values.append(ai.BroadcastingMul(weight, matmul(probs, v)).result)
    return ai.BroadcastingDivide(reduce(add, weighted_values), reduce(add, weights)).result


def extend_history(graph):
    mask = graph.arguments[4]
    keys, values = graph.arguments[-2:]
    if graph.arg_attrs[4]["coreai.name"].value != "mask_g":
        raise ValueError(f"Unexpected global mask in {graph.sym_name.value}")
    for arg, shape in ((mask, [1, 1, CONTEXT]), (keys, [2, 128, CONTEXT]), (values, [2, CONTEXT, 128])):
        arg.set_type(ir.RankedTensorType.get(shape, arg.type.element_type))
    inputs = [arg.type for arg in graph.arguments]
    graph.function_type = ir.TypeAttr.get(ir.FunctionType.get(inputs, graph.function_type.value.results))


def replace_global_attention(graph, *, extend=False):
    ops = list(graph.entry_block.operations)
    # Only the fourth layer in each chunk uses streaming global attention.
    start = next(i for i, op in enumerate(ops) if isinstance(op, ai.ReduceMaxOp)
                 and op.result.type.rank == 3 and op.result.type.shape[0] == 2)
    end = next(i for i in range(start, len(ops)) if isinstance(ops[i], ai.BroadcastingDivide))
    keys, values = graph.arguments[-2:]
    scores = ops[start].operands[0]
    query = next(op.operands[0] for op in reversed(ops[:start]) if isinstance(op, ai.BroadcastingBatchMatmul))
    new_values = next(op.operands[1] for op in ops[start:] if isinstance(op, ai.BroadcastingBatchMatmul))
    mask = ops[start - 2].result
    if mask.type.shape != [1, 1, keys.type.shape[-1]] or keys.type.shape[-1] not in (4096, 32768):
        raise ValueError(f"Unexpected global attention layout in {graph.sym_name.value}")
    if extend:
        extend_history(graph)
        mask = graph.arguments[4]
    with ir.InsertionPoint(ops[end]):
        output = attention(query, keys, values, mask, scores, new_values)
    ops[end].result.replace_all_uses_with(output)
    for op in reversed(ops[:end + 1]):
        if not any(list(value.uses) for value in op.results):
            op.erase()


def convert(source, dest):
    program = AIProgram._load_bytecode(source / "main.mlirb")
    module = program._mlir_module
    with module.context, ir.Location.unknown():
        for graph in list(module.body.operations):
            if graph.sym_name.value == "v1":
                graph.erase()
            elif graph.sym_name.value in ("v16", "v32"):
                mid = graph.operation.clone(ip=ir.InsertionPoint(graph)).opview
                mid.sym_name = ir.StringAttr.get(graph.sym_name.value + "c32768")
                replace_global_attention(mid)
                replace_global_attention(graph, extend=True)
            else:
                replace_global_attention(graph)
        module.operation.verify()
    with TemporaryDirectory(dir=dest.parent) as tmp:
        asset = Path(tmp) / dest.name
        program.save_asset(asset)
        asset.rename(dest)


def prepare():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    manifest["tiers"].append(manifest["ctx"])
    manifest["ctx"] = CONTEXT
    manifest["Ts"] = [16, 32, 64]
    MODEL.mkdir(exist_ok=True)
    for name in ("head.aimodel", "final_norm.npy"):
        if not (MODEL / name).exists():
            (MODEL / name).symlink_to(SOURCE / name)
    for name in [c["path"] for c in manifest["chunks"]] + ["head.aimodel"]:
        if subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True).strip() != "1":
            raise SystemExit("Memory pressure detected. Rerun scripts/glimmer/build-ane.sh glimmer-ane to resume.")
        path = MODEL / name
        if not path.exists():
            convert(SOURCE / name, path)
        model = coreai_bridge.Model(path, compute="ane")
        for entry in model.function_names:
            fn = model.function(entry)
            if name != "head.aimodel":
                size = int(entry.split("c")[1]) if "c" in entry else CONTEXT
                if fn.spec("input", "mask_g")["shape"][-1] != size:
                    raise ValueError(f"{name} {entry} has the wrong context size")
            del fn
        require_ane([model])
        del model
        print(f"{name} fully_ane", flush=True)
    (MODEL / "manifest.json").write_text(json.dumps(manifest) + "\n")


if __name__ == "__main__":
    prepare()
