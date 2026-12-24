"""Runs the pictures of `reference.rs` through Intel's own model in PyTorch, with the published weights.

    python reference.py <oidn> <rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza> inputs.bin reference.bin

<oidn> is a checkout of https://github.com/RenderKit/oidn, branch oidn3.
"""

import sys
import types

import numpy as np

sys.modules["OpenImageIO"] = types.ModuleType("OpenImageIO")  # Only for files, which we don't need.
sys.path.insert(0, sys.argv[1] + "/training")
import torch
import tza
from color import HDR_Y_MAX, pu_norm_forward
from model import KPUNet

archive = tza.Reader(sys.argv[2])
index = archive.get_indices()


def take(name):
    return archive[index.pop(name)][0]


def convolution(layer, name, step_in, step_out):
    """The file has the scale from whole numbers to whole numbers. The model wants the step of its
    weights, and gets it for any choice of steps for what goes in and out."""
    step = take(name + ".scale") * step_out / step_in
    layer.weight_quantizer.step_size.copy_(step.reshape(-1, 1, 1, 1))
    layer.weight.copy_(take(name + ".weight").float() * step.reshape(-1, 1, 1, 1))
    layer.bias.copy_(take(name + ".bias") * step_out)


def load():
    aovs = {"col", "dalb", "salb", "nrm", "rgh", "z", "mvzb"}
    model = KPUNet(aovs, pu_norm_forward, num_timesteps=32, quantize=8, inference_only=True)
    model.set_norm_weight(0.0)
    net = model.feature_extract

    def step(quantizer, size=1.0):
        quantizer.step_size.copy_(torch.full_like(quantizer.step_size, size))

    step(net.embed.out_quantizer)
    for name in ["conv_a", "conv_b"]:
        layer = getattr(net.embed, name)
        layer.weight.copy_(take(f"embed.{name}.weight").float())
        layer.bias.copy_(take(f"embed.{name}.bias"))
    for name in ["enc0", "enc1", "enc2", "enc3", "enc4a", "enc4b", "dec3", "dec2", "dec1", "dec0"]:
        block = getattr(net, name)
        step(block.out_quantizer)
        first = 1.0
        if block.proj_conv is not None:
            first = take(name + ".proj_conv.residual_scale").item()
            step(block.expd_quant)
            convolution(block.proj_conv, name + ".proj_conv", 1.0, 1.0)
        if block.expd_conv is not None:
            step(block.spat_quant, first)
            convolution(block.expd_conv, name + ".expd_conv", first, 1.0)
        convolution(block.spat_conv, name + ".spat_conv", 1.0, first)
        if block.fe_conv is not None:
            convolution(block.fe_conv, name + ".fe_conv", 1.0, 1.0 / 32.0)
    assert model.accum_scale == take("accum_scale").item()
    return model.eval()


@torch.no_grad()
def main():
    model = load()
    data = open(sys.argv[3], "rb").read()
    [iw, ih, ow, oh, frames, _] = np.frombuffer(data, "<u4", 6).tolist()
    numbers = torch.from_numpy(np.frombuffer(data, "<f4", offset=24).copy()).reshape(frames, -1)
    history = None
    found = []
    for frame in numbers:
        [x, y, exposure] = frame[:3].tolist()
        pixels = frame[3:].reshape(ih, iw, 5, 4).permute(2, 3, 0, 1)
        [light, diffuse, specular, normal, motion] = pixels
        inputs = {
            "col": light[:3].clamp(0.0, HDR_Y_MAX)[None],
            "dalb": diffuse[:3][None],
            "salb": specular[:3][None],
            "nrm": normal[:3][None],
            "rgh": normal[3:][None],
            "z": motion[2:3][None],
            "mvzb": motion[[0, 1, 3]][None],
            "jitter_offset": torch.tensor([x, y]).reshape(1, 2, 1, 1),
        }
        size = (oh, ow)
        if history is None:
            history = model.get_initial_history(inputs, size)
        out, history = model(
            inputs,
            history,
            output_size=size,
            padded_output_size=model.get_padded_size(size),
            exposure=exposure,
        )
        # As in the version for graphics cards, the memory is kept in bytes.
        history["hidden"] = torch.round(history["hidden"] * 255.0) / 255.0
        found.append(out["col"][0].permute(1, 2, 0))
    np.asarray(torch.stack(found)).astype("<f2").tofile(sys.argv[4])


main()
