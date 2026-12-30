"""Export models for the browser and store their weights in 8 bits."""

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

SMALLEST_WEIGHT = 10_000


class ClassifierForExport(nn.Module):
    """Reads the review once and answers both questions."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        summary = self.model.summarise(input_ids, attention_mask)
        return self.model.heads["sentiment"](summary), self.model.heads["helpfulness"](summary)


class SearchForExport(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        words = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        summed = (words * attention_mask.unsqueeze(-1)).sum(dim=1)
        return summed / summed.norm(dim=-1, keepdim=True)


def export(module, path, outputs):
    ids = torch.ones(2, 16, dtype=torch.long)
    batch, words = torch.export.Dim("batch"), torch.export.Dim("words", max=512)
    shape = {0: batch, 1: words}
    torch.onnx.export(
        module.eval().cpu(), (ids, torch.ones_like(ids)), path, dynamo=True,
        input_names=["input_ids", "attention_mask"], output_names=outputs,
        dynamic_shapes={"input_ids": shape, "attention_mask": shape},
        external_data=False, verbose=False,
    )
    store_weights_in_8_bits(path)


def store_weights_in_8_bits(path):
    """Keep one scale per column, or per word in an embedding table. The calculation stays the same.

    The Python tools for this need onnxruntime, which has no release for Python 3.15 yet.
    """
    model = onnx.load(path)
    graph = model.graph
    users = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node.op_type)
    small, added = [], []
    for weight in graph.initializer:
        size = int(np.prod(weight.dims))
        kinds = set(users.get(weight.name, []))
        usable = len(weight.dims) == 2 and size >= SMALLEST_WEIGHT and kinds <= {"MatMul", "Gather", "Gemm"}
        if weight.data_type != TensorProto.FLOAT or not usable:
            small.append(weight)
            continue
        values = numpy_helper.to_array(weight)
        axis = 0 if "Gather" in kinds else 1
        scale = np.maximum(np.abs(values).max(axis=1 - axis), 1e-8).astype(np.float32) / 127
        rounded = np.round(values / np.expand_dims(scale, 1 - axis)).astype(np.int8)
        small += [numpy_helper.from_array(rounded, weight.name + "_int8"),
                  numpy_helper.from_array(scale, weight.name + "_scale")]
        added.append(helper.make_node("DequantizeLinear", [weight.name + "_int8", weight.name + "_scale"],
                                      [weight.name], axis=axis))
    nodes = added + list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(small)
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, path)
