#!/usr/bin/env python3

import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed


def main():
    src, dst = sys.argv[1:]
    model = onnx.load(src)
    make_dim_param_fixed(model.graph, "N", 1)

    # Stale intermediate shapes can make ORT fold the downsample reshape
    # incorrectly after fixing N. Let it infer them again (#4443).
    model.graph.ClearField("value_info")
    onnx.save(model, dst)

    # The broken encoder loads successfully but fails on the first chunk.
    session = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    inputs = {
        x.name: np.zeros(
            x.shape, dtype=np.int64 if x.type == "tensor(int64)" else np.float32
        )
        for x in session.get_inputs()
    }
    session.run(None, inputs)


if __name__ == "__main__":
    main()
