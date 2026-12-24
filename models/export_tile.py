"""Export Photo-Layer-3's two small networks to ONNX for the browser and check them against PyTorch.

guide.onnx  features [1,18,256,256] -> shift [1,1,256,256], tint [1,3,256,256]
tile.onnx   features [1,18,512,512] -> alpha [1,1,512,512] (sigmoid applied), fill [1,3,512,512]

Run inside a Photo-Layer-3-TileRefine checkout (it imports refine.py), with torch, onnxruntime and onnxscript:
  python export_tile.py model.safetensors photo-layer-3-guide.onnx photo-layer-3-tile.onnx
"""
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
from safetensors.torch import load_file
from torch import nn

sys.path.insert(0, os.getcwd())
from refine import CHANNELS, GuideNet, TileRefiner


class Tile(nn.Module):
    def __init__(self):
        super().__init__()
        self.tile = TileRefiner()

    def forward(self, features):
        logits, fill = self.tile(features)
        return logits.sigmoid(), fill


class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.guide = GuideNet()

    def forward(self, features):
        return self.guide(features)


weights, *outs = sys.argv[1:]
state = load_file(weights)
torch.manual_seed(0)
for out, model, side, names in zip(outs, (Guide(), Tile()), (256, 512), (["shift", "tint"], ["alpha", "fill"]), strict=True):
    model.load_state_dict({k: v for k, v in state.items() if k.startswith(("guide.", "tile.")) and k in model.state_dict()})
    model.eval()
    samples = [torch.rand(1, CHANNELS, side, side) * 2 - 0.5 for _ in range(3)]
    with torch.no_grad():
        torch.onnx.export(model, (samples[0],), out, input_names=["features"], output_names=names,
                          opset_version=18, dynamo=True, external_data=False)
        session = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
        worst = max(float(np.abs(a - b.numpy()).max())
                    for x in samples for a, b in zip(session.run(None, {"features": x.numpy()}), model(x)))
    print(f"{out} {os.path.getsize(out)} bytes, max abs diff {worst:.2e}")
    assert worst < 1e-4
