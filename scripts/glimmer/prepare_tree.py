"""Export DFlash2 context projection for one 16-row verification tree."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
from coreai._compiler import ir
from coreai._compiler.dialects import coreai as ai
from coreai._compiler.dialects.coreai.constant import constant
from coreai.authoring import AIProgram, Module

from ane_runtime import FORGE, require_ane


ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "models/Avifenesh__Muse-Glimmer-1.5-30B-INT4-assistant-MLX"
DEST = ROOT / "build/glimmer-ane/draft-projection.aimodel"


def project(x, weight):
    kernel = constant(np.array(weight, order="C")[:, :, None, None])
    unit = constant(np.array([1, 1], np.uint32))
    return ai.Conv2dOp(x, kernel, unit, unit, constant(np.array(1, np.uint32))).result


def normalize(x, weight, epsilon):
    # Scale before squaring to avoid overflow in the ANE's FP16 reduction.
    axis = constant(np.array([1], np.int32))
    peak = ai.ReduceMaxOp(ai.AbsOp(x).result, axis).result
    scale = ai.BroadcastingMaximum(peak, constant(np.array(0.001, np.float16))).result
    scaled = ai.BroadcastingDivide(x, scale).result
    variance = ai.ReduceMeanOp(ai.BroadcastingMul(scaled, scaled).result, axis).result
    eps = ai.BroadcastingDivide(constant(np.array(epsilon, np.float16)), ai.BroadcastingMul(scale, scale).result).result
    rms = ai.RsqrtOp(ai.BroadcastingAdd(variance, eps).result).result
    gain = constant(np.array(weight.astype(mx.float16)).reshape(1, -1, 1, 1))
    return ai.BroadcastingMul(ai.BroadcastingMul(scaled, rms).result, gain).result


def export(path):
    config = json.loads((DRAFT / "config.json").read_text())
    weights = mx.load(str(DRAFT / "model-00001-of-00001.safetensors"))
    width = config["hidden_size"]
    draft = config["dflash_config"]
    names = [f"x{i}" for i in range(len(draft["target_layer_ids"]))]

    def matrix(name):
        w, s, b = (weights[f"{name}.{key}"] for key in ("weight", "scales", "biases"))
        return mx.dequantize(w, s, b, group_size=64, bits=4, dtype=mx.float16)

    kv = mx.concatenate([
        matrix(f"layers.{i}.self_attn.{kind}_proj")
        for i in range(config["num_hidden_layers"]) for kind in ("k", "v")
    ], axis=0)
    blocks = mx.split(matrix("fc"), len(names), axis=1)
    module = Module.create()
    with module:
        def spec(channels):
            return ir.RankedTensorType.get([1, channels, 1, draft["block_size"]], ir.F16Type.get())

        early = ai.GraphOp("early", [spec(width)] * (len(names) - 1), [spec(width)], names[:-1], ["partial"])
        with early.block:
            rows = [project(x, w) for x, w in zip(early.arguments, blocks[:-1], strict=True)]
            partial = rows[0]
            for row in rows[1:]:
                partial = ai.BroadcastingAdd(partial, row).result
            ai.OutputOp([partial])

        finish = ai.GraphOp("finish", [spec(width)] * 2, [spec(kv.shape[0])], ["partial", "last"], ["kv"])
        with finish.block:
            partial, last = finish.arguments
            hidden = ai.BroadcastingAdd(partial, project(last, blocks[-1])).result
            context = normalize(hidden, weights["hidden_norm.weight"], config["rms_norm_eps"])
            ai.OutputOp([project(context, kv)])
    program = AIProgram(module)
    program.optimize()
    program.save_asset(path)


if __name__ == "__main__":
    sys.path.append(str(FORGE / "swift_bridge"))
    import coreai_bridge

    if not DEST.exists():
        with TemporaryDirectory(dir=DEST.parent) as tmp:
            package = Path(tmp) / DEST.name
            export(package)
            package.rename(DEST)
    model = coreai_bridge.Model(DEST, compute="ane")
    model.function("early")
    model.function("finish")
    require_ane([model])
    print(f"Verified ANE placement for {DEST.name}.")
