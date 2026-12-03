"""Build colorize/test_colorize_v2.ipynb (DDColor) and execute it.

Same structure as test_colorize.ipynb (v1), but uses DDColor (v2) for colour
recovery, and adds a v1-vs-v2 side-by-side comparison.
"""
import nbformat as nbf, os
HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
cells = []

cells.append(M(r"""# Colour Recovery Test - v2 (DDColor)

Same pipeline as the v1 notebook, but the final colour-recovery step uses **DDColor**
(Kang et al., 2023, via ModelScope) instead of Zhang siggraph17 (v1). DDColor is a
transformer-based colorizer that usually produces more vivid, natural colours.

`colour image -> grayscale -> JSCC encode -> bits -> channel -> JSCC decode -> grayscale -> DDColor -> colour`

As with v1, the colours are **predicted** from grayscale, so the result looks natural but
does not match the true original colours exactly (display colorization, not recovery)."""))

cells.append(M("## 1. Setup"))
cells.append(C(r"""import os, sys, math
import numpy as np
import matplotlib.pyplot as plt

HERE = os.getcwd()
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)     # sdr_demo
sys.path.insert(0, HERE)       # colorize_util, colorize_util_v2

from sdr_demo import encode_to_bits, decode_from_bits, get_model, _rgb_to_gray
from colorize_util import colorize_gray            # v1: siggraph17
from colorize_util_v2 import colorize_gray_v2      # v2: DDColor
from torchvision import datasets

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if mse < 1e-9 else 10 * math.log10(255.0**2 / mse)
print('ready')"""))

cells.append(M("## 2. Load colour test images"))
cells.append(C(r"""test = datasets.STL10(os.path.join(os.path.dirname(PARENT), 'data'),
                     split='test', download=False)
idxs = [1, 5, 13, 27]
colour_imgs = [test.data[i].transpose(1, 2, 0) for i in idxs]
print('loaded', len(colour_imgs), 'images')"""))

cells.append(M("## 3. Full round trip with DDColor recovery (c = 4, SNR 19 dB)"))
cells.append(C(r"""model = get_model('gray', c=4)
rows = []
for img in colour_imgs:
    gray_in = _rgb_to_gray(img)
    bits = encode_to_bits(img, model=model)
    recon_gray = decode_from_bits(bits, snr_db=19.0, model=model)
    recon_colour = colorize_gray_v2(recon_gray)          # DDColor
    rows.append((img, gray_in, recon_gray, recon_colour))
    print(f'gray PSNR: {psnr(gray_in, recon_gray):.2f} dB   '
          f'colour PSNR (DDColor vs original): {psnr(img, recon_colour):.2f} dB')"""))

cells.append(M("## 4. Visual result (DDColor)"))
cells.append(C(r"""titles = ['original colour', 'grayscale sent', 'received gray', 'recovered (DDColor)']
fig, axes = plt.subplots(len(rows), 4, figsize=(9, 2.3*len(rows)))
for r, (orig, g, rg, rc) in enumerate(rows):
    for cidx, im in enumerate([orig, g, rg, rc]):
        ax = axes[r, cidx]
        ax.imshow(im, cmap='gray', vmin=0, vmax=255) if im.ndim == 2 else ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(titles[cidx], fontsize=10)
fig.suptitle('Grayscale Deep JSCC + DDColor colour recovery (c=4, SNR 19 dB)', y=1.01)
plt.tight_layout(); plt.show()"""))

cells.append(M("## 5. v1 (siggraph17) vs v2 (DDColor) side by side"))
cells.append(C(r"""fig, axes = plt.subplots(len(rows), 4, figsize=(9, 2.3*len(rows)))
cols = ['original', 'received gray', 'v1 siggraph17', 'v2 DDColor']
for r, (orig, g, rg, _) in enumerate(rows):
    v1 = colorize_gray(rg); v2 = colorize_gray_v2(rg)
    for cidx, im in enumerate([orig, rg, v1, v2]):
        ax = axes[r, cidx]
        ax.imshow(im, cmap='gray', vmin=0, vmax=255) if im.ndim == 2 else ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(cols[cidx], fontsize=10)
    print(f'colour PSNR  v1: {psnr(orig, v1):.2f} dB   v2: {psnr(orig, v2):.2f} dB')
fig.suptitle('Colour recovery: v1 (siggraph17) vs v2 (DDColor)', y=1.01)
plt.tight_layout(); plt.show()"""))

cells.append(M(r"""## 6. Notes

- DDColor (v2) generally gives more vivid, natural colours than siggraph17 (v1).
- Both are limited by the same ceiling: colour is predicted from grayscale, so neither
  recovers the true original colours exactly. Report this as *display colorization*.
- v2 needs a heavier dependency (modelscope + opencv) and is a little slower than v1."""))

nb['cells'] = cells
path = os.path.join(HERE, 'test_colorize_v2.ipynb')
with open(path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print('Built', path)

from nbclient import NotebookClient
nb = nbf.read(path, as_version=4)
NotebookClient(nb, timeout=1800, kernel_name='python3',
               resources={'metadata': {'path': HERE}}).execute()
nbf.write(nb, path)
print('Executed', path)
