"""ONNX export for neural and LightGBM models with one shared contract.

input  x: batch x context x features, raw engine features (float32)
output q: batch x targets x 3, basis points (float32)
Metadata carries the feature list and schema version that the native engine checks before running.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 18


def strip_debug(model: onnx.ModelProto) -> None:
    """Removes the exporter's notes on each node. They hold stack traces with folder names of this machine and do not affect results."""
    for n in model.graph.node:
        del n.metadata_props[:]
        n.doc_string = ""


def _finish(model: onnx.ModelProto, path: Path, meta: dict[str, Any]) -> None:
    del model.metadata_props[:]
    helper.set_model_props(model, {k: str(v) for k, v in meta.items()})
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    strip_debug(model)
    onnx.save(model, str(path))


def metadata(version: str, features: list[str], targets: list[str], context: int, horizon: int, schema: int) -> dict[str, Any]:
    return {"model_version": version, "features": ",".join(features), "feature_schema_version": schema, "context": context,
            "targets": len(targets), "target_names": ",".join(targets), "quantiles": 3, "horizon": horizon}


def export_torch(model: Any, path: Path, meta: dict[str, Any]) -> None:
    import torch

    model = model.cpu().eval()
    x = torch.randn(2, int(meta["context"]), len(meta["features"].split(",")))
    batch = torch.export.Dim("batch", min=1)
    prog = torch.onnx.export(model, (x,), dynamo=True, input_names=["x"], output_names=["q"], opset_version=OPSET,
                             dynamic_shapes=({0: batch},), verbose=False)
    _finish(prog.model_proto, path, meta)


def _tree_ensemble(boosters: list[Any]) -> onnx.NodeProto:
    """Flattens boosters into one multi-output TreeEnsembleRegressor. Missing values follow LightGBM's default child."""
    a: dict[str, list] = {k: [] for k in ("treeids", "nodeids", "featureids", "values", "modes", "true", "false", "missing",
                                          "t_tree", "t_node", "t_id", "t_w")}
    tid = 0
    for out, b in enumerate(boosters):
        dump = b.dump_model(num_iteration=b.best_iteration if b.best_iteration > 0 else None)
        for tree in dump["tree_info"]:
            nid = 0
            stack = [(tree["tree_structure"], None, None)]
            local: list[dict[str, Any]] = []
            while stack:
                node, parent, branch = stack.pop()
                me = nid
                nid += 1
                if parent is not None:
                    local[parent][branch] = me
                if "leaf_value" in node and "split_feature" not in node:
                    local.append({"mode": "LEAF", "feature": 0, "value": 0.0, "true": 0, "false": 0, "missing": 0})
                    a["t_tree"].append(tid); a["t_node"].append(me); a["t_id"].append(out); a["t_w"].append(float(node["leaf_value"]))
                else:
                    if node["decision_type"] != "<=":
                        raise ValueError("only numerical splits are supported")
                    if node["missing_type"] not in ("None", "NaN"):
                        raise ValueError(f"unsupported missing type {node['missing_type']}")
                    # LightGBM compares doubles; floor the threshold to float32 so x <= t is unchanged for float32 x.
                    t = np.float32(node["threshold"])
                    if float(t) > node["threshold"]:
                        t = np.nextafter(t, np.float32(-np.inf))
                    # missing_type None converts NaN to 0.0 before comparing.
                    left = node["default_left"] if node["missing_type"] == "NaN" else 0.0 <= node["threshold"]
                    local.append({"mode": "BRANCH_LEQ", "feature": node["split_feature"], "value": float(t), "true": 0, "false": 0, "missing": int(left)})
                    stack += [(node["right_child"], me, "false"), (node["left_child"], me, "true")]
            for i, n in enumerate(local):
                a["treeids"].append(tid); a["nodeids"].append(i); a["featureids"].append(n["feature"]); a["values"].append(n["value"])
                a["modes"].append(n["mode"]); a["true"].append(n["true"]); a["false"].append(n["false"]); a["missing"].append(n["missing"])
            tid += 1
    return helper.make_node(
        "TreeEnsembleRegressor", ["tab"], ["z_flat"], domain="ai.onnx.ml", n_targets=len(boosters), aggregate_function="SUM",
        post_transform="NONE", nodes_treeids=a["treeids"], nodes_nodeids=a["nodeids"], nodes_featureids=a["featureids"],
        nodes_values=a["values"], nodes_modes=a["modes"], nodes_truenodeids=a["true"], nodes_falsenodeids=a["false"],
        nodes_missing_value_tracks_true=a["missing"], target_treeids=a["t_tree"], target_nodeids=a["t_node"], target_ids=a["t_id"],
        target_weights=a["t_w"])


def export_lightgbm(model: Any, path: Path, meta: dict[str, Any]) -> None:
    """Rebuilds the tabular summary (last, NaN-aware mean, half-window change) inside the graph."""
    names, targets, L = meta["features"].split(","), meta["target_names"].split(","), int(meta["context"])
    nf, nt = len(names), len(targets)
    if model.drop:
        raise ValueError("ablated models are not deployable")
    from marketshift.evaluation.metrics import QUANTILES

    boosters = [model.boosters[(j, tau)] for j in range(nt) for tau in QUANTILES]
    c = lambda n, v, t=np.int64: numpy_helper.from_array(np.asarray(v, t), n)
    init = [c("i_last", L - 1), c("i_half", L - 1 - L // 2), c("ax1", [1]), c("zero", 0.0, np.float32), c("one", 1.0, np.float32),
            c("anchor_idx", [names.index(f"log_cost60_{t}") for t in targets]), c("fallback", model.fallback, np.float32),
            c("shape", [-1, nt, 3]), c("ax2", [2]), c("three", [3])]
    N = helper.make_node
    nodes = [
        N("Gather", ["x", "i_last"], ["last"], axis=1), N("Gather", ["x", "i_half"], ["half"], axis=1), N("Sub", ["last", "half"], ["chg"]),
        N("IsNaN", ["x"], ["nan"]), N("Where", ["nan", "zero", "x"], ["x0f"]), N("Cast", ["x0f"], ["x0"], to=TensorProto.DOUBLE), N("Where", ["nan", "zero", "one"], ["cnt1f"]), N("Cast", ["cnt1f"], ["cnt1"], to=TensorProto.DOUBLE),
        N("ReduceSum", ["x0", "ax1"], ["sum"], keepdims=0), N("ReduceSum", ["cnt1", "ax1"], ["cnt"], keepdims=0), N("Div", ["sum", "cnt"], ["mean64"]), N("Cast", ["mean64"], ["mean"], to=TensorProto.FLOAT),
        N("Concat", ["last", "mean", "chg"], ["tab"], axis=1), _tree_ensemble(boosters), N("Reshape", ["z_flat", "shape"], ["z_raw"]),
        N("TopK", ["z_raw", "three"], ["z", "z_i"], axis=2, largest=0, sorted=1),
        N("Gather", ["last", "anchor_idx"], ["a_raw"], axis=1), N("IsNaN", ["a_raw"], ["a_nan"]), N("Where", ["a_nan", "fallback", "a_raw"], ["a"]),
        N("Unsqueeze", ["a", "ax2"], ["a3"]), N("Add", ["z", "a3"], ["lq"]), N("Exp", ["lq"], ["q"]),
    ]
    g = helper.make_graph(nodes, "marketshift_lightgbm", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", L, nf])],
                          [helper.make_tensor_value_info("q", TensorProto.FLOAT, ["batch", nt, 3])], init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", OPSET), helper.make_opsetid("ai.onnx.ml", 3)])
    m.ir_version = 9
    _finish(m, path, meta)
