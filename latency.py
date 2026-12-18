import argparse
import time

import numpy as np
import onnxruntime as ort
import torch

from models import build_v2, build_v3

parser = argparse.ArgumentParser()
parser.add_argument("version", choices=["v2", "v3"])
parser.add_argument("size", choices=["small", "medium", "large"])
parser.add_argument("--runs", type=int, default=200)
parser.add_argument("--warmup", type=int, default=50)
args = parser.parse_args()

# Build the model and fold the training branches
build = build_v2 if args.version == "v2" else build_v3
model = build(args.size).reparameterize()

#Export to ONNX with a fixed input matching that of domian from SCF
x = torch.randn(1, 3, 364, 272)
path = f"{args.version}_{args.size}.onnx"
torch.onnx.export(model, x, path, input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)

# ONNX Runtime session on one thread, all graph optimisations on, should fuze branches
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

# Warm up, then time each run on its own and report the median.
inputs = {"input": x.numpy().astype(np.float32)}
for _ in range(args.warmup):
    session.run(None, inputs)

times = []
for _ in range(args.runs):
    start = time.perf_counter()
    session.run(None, inputs)
    times.append((time.perf_counter() - start) * 1000)

print(f"{args.version} {args.size}: median {np.median(times):.2f} ms  "
      f"(p10 {np.percentile(times, 10):.2f}, p90 {np.percentile(times, 90):.2f}, {args.runs} runs)")
