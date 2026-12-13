"""Export Photo-Layer-3's TileRefiner to ONNX for the browser and check it against PyTorch.

tile.onnx  features [1,16,512,512] -> alpha [1,1,512,512] (sigmoid applied), fill [1,3,512,512]

Run inside a Photo-Layer-3-TileRefine checkout (it imports refine.py), with torch, onnxruntime and onnxscript:
  python export_tile.py model.safetensors photo-layer-3-tile.onnx
"""
import sys

import numpy as np
import onnxruntime as ort
import torch
from safetensors.torch import load_file
from torch import nn

from refine import TileRefiner


class Tile(nn.Module):
    def __init__(self, tile):
        super().__init__()
        self.tile = tile

    def forward(self, features):
        logits, fill = self.tile(features)
        return logits.sigmoid(), fill


weights, out = sys.argv[1], sys.argv[2]
tile = TileRefiner().eval()
state = {k[5:]: v for k, v in load_file(weights).items() if k.startswith("tile.")}
tile.load_state_dict(state)
model = Tile(tile).eval()
torch.manual_seed(0)
samples = [torch.rand(1, 16, 512, 512) * 2 - 0.5 for _ in range(3)]
with torch.no_grad():
    torch.onnx.export(model, (samples[0],), out, input_names=["features"], output_names=["alpha", "fill"],
                      opset_version=18, dynamo=True, external_data=False)
    session = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    worst = max(float(np.abs(a - b.numpy()).max())
                for x in samples for a, b in zip(session.run(None, {"features": x.numpy()}), model(x)))
print(f"tile.onnx max abs diff {worst:.2e}")
assert worst < 1e-4
