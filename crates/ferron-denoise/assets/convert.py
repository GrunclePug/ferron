"""Makes `weights.bin` from Intel's published weights for Open Image Denoise 3.

    python convert.py <oidn> <rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza> weights.bin

<oidn> is a checkout of https://github.com/RenderKit/oidn, branch oidn3. The numbers stay the same.
Only the container changes: names, shapes and compression are gone, and each layer follows the last
in the order in which the network runs them. A layer is its weights as signed bytes, all taps of the
first input for the first output first, then for each output a scale and a bias as f32. The two layers
of the embedding have f32 weights and no scale. Layers with a residual end with its scale.
"""

import struct
import sys

sys.path.insert(0, sys.argv[1] + "/training")
import torch
import tza

archive = tza.Reader(sys.argv[2])
index = archive.get_indices()
out = bytearray()


def take(name):
    return archive[index.pop(name)][0].contiguous()


def floats(tensor):
    out.extend(tensor.float().numpy().astype("<f4").tobytes())


for name in ["embed.conv_a", "embed.conv_b"]:
    floats(take(name + ".weight"))
    floats(take(name + ".bias"))
layers = []
for block in ["enc0", "enc1", "enc2", "enc3"]:
    layers += [block + part for part in [".spat_conv", ".expd_conv", ".proj_conv"]]
layers += ["enc4a.spat_conv", "enc4b.spat_conv", "enc4b.fe_conv"]
for block in ["dec3", "dec2", "dec1"]:
    layers += [block + part for part in [".spat_conv", ".expd_conv", ".proj_conv", ".fe_conv"]]
layers += ["dec0.spat_conv", "dec0.expd_conv", "dec0.fe_conv"]
for name in layers:
    weight = take(name + ".weight")
    assert weight.dtype == torch.int8
    out.extend(weight.numpy().tobytes())
    floats(torch.stack((take(name + ".scale"), take(name + ".bias")), dim=1))
    if name.endswith(".proj_conv"):
        floats(take(name + ".residual_scale"))
for i in range(4):
    assert take(f"dec_add{i}.up_scale").item() == 1.0
    assert take(f"dec_add{i}.skip_scale").item() == 1.0
floats(take("accum_scale"))
floats(take("disocclusion_threshold"))
assert not index, index
open(sys.argv[3], "wb").write(out)
print(len(out), "bytes")
