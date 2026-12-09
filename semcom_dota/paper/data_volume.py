"""Data volume per 96x96 object image and transmitter complexity, for the comparison table.

Colour (RGB) test object images are cut from the test scenes with exactly the same geometry as
the grayscale ones (build_chips.chip on every colour plane). Rows:
  original RGB image (8 bit per sample), JPEG of the RGB image (quality 75, 4:2:0, entropy-coded
  data only, as for the digital baseline), D-JSCC [8] on RGB (bottleneck B = 8), a U-Net-style
  JSCC on RGB (contracting path of U-Net with 64/128/256 feature maps, same latent size), and
  the proposed G-D-JSCC on grayscale (B = 4). Deep JSCC latents are quantized to 2 bit per real
  component (16-QAM), i.e. 4 bit per complex latent symbol.

    python paper/data_volume.py   ->  paper/data_volume.json
"""
import os, sys, io, json
import numpy as np
import torch, torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'deep_jscc'))
import build_chips, build_patches, channels
from gray_model import DeepJSCC_Gray
from jscc_model import DeepJSCC
Image.MAX_IMAGE_PIXELS = None
BITS = 2

# ── colour test object images ──────────────────────────────────────────────────
cache = os.path.join(build_chips.OUT_DIR, 'test_rgb.npy')
if os.path.exists(cache):
    rgb = np.load(cache)
else:
    scenes = json.load(open(os.path.join(build_patches.OUT_DIR, 'manifest.json')))['splits']['test']['scenes']
    out = []
    for name in scenes:
        objs = [o for o in build_chips.objects(name) if max(o[1] - o[0]) >= build_chips.MIN_OBJ]
        if not objs:
            continue
        im = np.array(Image.open(os.path.join(build_chips.IMG_DIR, name + '.png')).convert('RGB'))
        for lo, hi, _ in objs:
            out.append(np.stack([build_chips.chip(im[..., k], lo, hi) for k in range(3)], -1))
    rgb = np.stack(out); np.save(cache, rgb)
gray, _, _ = build_chips.load('test')
assert len(rgb) == len(gray), (len(rgb), len(gray))
print('colour test images', rgb.shape)


def jpeg_payload(img, q=75):
    b = io.BytesIO(); Image.fromarray(img).save(b, 'JPEG', quality=q); return channels.jpeg_payload_bits(b.getvalue()) / 8 - 1


jpeg_rgb = float(np.mean([jpeg_payload(im) for im in rgb]))
jpeg_gray = float(np.mean([jpeg_payload(np.array(im)) for im in gray]))


# ── encoders ───────────────────────────────────────────────────────────────────
class UNetEncoder(nn.Module):
    """Contracting path of U-Net (two 3x3 conv + ReLU per level, 2x2 max-pool), 64/128/256
    feature maps, down to 24x24, then a 1x1 convolution to 2B latent planes."""
    def __init__(self, B=8):
        super().__init__()
        def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())
        self.net = nn.Sequential(block(3, 64), nn.MaxPool2d(2), block(64, 128), nn.MaxPool2d(2), block(128, 256),
                                 nn.Conv2d(256, 2 * B, 1))
    def forward(self, x): return self.net(x)


def stats(enc, x):
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            z = enc(x)
    return (sum(p.numel() for p in enc.parameters()) if hasattr(enc, 'parameters') else 0), fc.get_total_flops() / 2 / len(x), z


ours = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0).eval()
djscc = DeepJSCC(c=8, channel_type='AWGN', snr=19.0).eval()
unet = UNetEncoder(8).eval()
x1, x3 = torch.rand(2, 1, 96, 96), torch.rand(2, 3, 96, 96)
p_o, m_o, z_o = stats(lambda t: ours.jscc.encoder(ours.adapter(t)), x1)
p_o = sum(p.numel() for p in ours.adapter.parameters()) + sum(p.numel() for p in ours.jscc.encoder.parameters())
p_d, m_d, z_d = stats(djscc.encoder, x3); p_d = sum(p.numel() for p in djscc.encoder.parameters())
p_u, m_u, z_u = stats(unet, x3)
L_o, L_d, L_u = (z[0].numel() // 2 for z in (z_o, z_d, z_u))

orig = 96 * 96 * 3
rows = [
    {'scheme': 'Original image', 'input': 'RGB', 'params': None, 'macs': None, 'bytes': orig},
    {'scheme': 'JPEG (quality 75)', 'input': 'RGB', 'params': None, 'macs': None, 'bytes': jpeg_rgb},
    {'scheme': 'D-JSCC [8]', 'input': 'RGB', 'params': p_d, 'macs': m_d, 'bytes': L_d * 2 * BITS / 8, 'symbols': L_d},
    {'scheme': 'U-Net JSCC', 'input': 'RGB', 'params': p_u, 'macs': m_u, 'bytes': L_u * 2 * BITS / 8, 'symbols': L_u},
    {'scheme': 'G-D-JSCC (proposed)', 'input': 'Gray', 'params': p_o, 'macs': m_o, 'bytes': L_o * 2 * BITS / 8, 'symbols': L_o},
]
for r in rows:
    r['saving'] = 100 * (1 - r['bytes'] / orig)
json.dump({'rows': rows, 'bits': BITS, 'jpeg_gray_bytes': jpeg_gray, 'n_images': len(rgb)},
          open(os.path.join(HERE, 'data_volume.json'), 'w'), indent=1)
for r in rows:
    print(f"{r['scheme']:22s} {r['input']:5s} params {r['params'] or '-':>9}  MMACs {r['macs'] / 1e6 if r['macs'] else 0:8.1f}  "
          f"bytes {r['bytes']:8.0f}  saving {r['saving']:5.1f}%")
print('JPEG gray (Q75) bytes', round(jpeg_gray))
