"""Build colorize/test_colorize.ipynb and execute it."""
import nbformat as nbf, os
HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
cells = []

cells.append(M(r"""# Colour Recovery Test (final pipeline step)

The grayscale Deep-JSCC pipeline transmits a **grayscale** image to save bandwidth.
This notebook tests the **last step**: turning the received grayscale image back into a
**colour** image with a pretrained colorizer (Zhang et al., *Colorful Image
Colorization*, ECCV 2016).

Pipeline tested here:

`colour image -> grayscale -> JSCC encode -> bits -> channel -> JSCC decode -> grayscale -> colorize -> colour`

**Important:** the colorizer *predicts* plausible colours from the grayscale; it does not
recover the true original colours. So the result looks like a natural photo, but the
colour PSNR against the original is limited by the guess, not by the channel."""))

cells.append(M("## 1. Setup"))
cells.append(C(r"""import os, sys, math
import numpy as np
import matplotlib.pyplot as plt

HERE = os.getcwd()
PARENT = os.path.dirname(HERE)              # deep_jscc/
sys.path.insert(0, PARENT)                  # for sdr_demo
sys.path.insert(0, HERE)                    # for colorize_util

from sdr_demo import encode_to_bits, decode_from_bits, get_model, _rgb_to_gray
from colorize_util import colorize_gray
from torchvision import datasets

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if mse < 1e-9 else 10 * math.log10(255.0**2 / mse)
print('ready')"""))

cells.append(M("## 2. Load a few colour test images"))
cells.append(C(r"""test = datasets.STL10(os.path.join(os.path.dirname(PARENT), 'data'),
                     split='test', download=False)
idxs = [1, 5, 13, 27]
colour_imgs = [test.data[i].transpose(1, 2, 0) for i in idxs]   # HWC RGB uint8
print('loaded', len(colour_imgs), 'colour images')"""))

cells.append(M("## 3. Full round trip with colour recovery\n"
               "For each image: convert to grayscale, transmit through Deep JSCC "
               "(c = 4, SNR 19 dB), then colorize the reconstruction."))
cells.append(C(r"""model = get_model('gray', c=4)
C_BOTTLE, SNR = 4, 19.0

rows = []
for img in colour_imgs:
    gray_in = _rgb_to_gray(img)                             # (96,96)
    bits = encode_to_bits(img, model=model)                # transmit grayscale
    recon_gray = decode_from_bits(bits, snr_db=SNR, model=model)   # (96,96)
    recon_colour = colorize_gray(recon_gray)               # (96,96,3)
    rows.append((img, gray_in, recon_gray, recon_colour))
    print(f'gray PSNR (recon vs sent gray): {psnr(gray_in, recon_gray):.2f} dB   '
          f'colour PSNR (colorized vs original): {psnr(img, recon_colour):.2f} dB')"""))

cells.append(M("## 4. Visual comparison\n"
               "Columns: original colour, grayscale sent, reconstructed grayscale, "
               "recovered colour."))
cells.append(C(r"""titles = ['original colour', 'grayscale sent', 'received gray', 'recovered colour']
fig, axes = plt.subplots(len(rows), 4, figsize=(9, 2.3*len(rows)))
for r, (orig, g, rg, rc) in enumerate(rows):
    ims = [orig, g, rg, rc]
    for cidx in range(4):
        ax = axes[r, cidx]
        if ims[cidx].ndim == 2:
            ax.imshow(ims[cidx], cmap='gray', vmin=0, vmax=255)
        else:
            ax.imshow(ims[cidx])
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(titles[cidx], fontsize=10)
fig.suptitle('Grayscale Deep JSCC + colour recovery (c=4, SNR 19 dB)', y=1.01)
plt.tight_layout(); plt.show()"""))

cells.append(M(r"""## 5. Notes

- The recovered colour images look like natural photos, which is what we want for display.
- Colour PSNR is lower than grayscale PSNR because the colorizer guesses colours it never
  received. This is expected and should be described in the paper as *display colorization*,
  not colour recovery.
- The colorizer used here is the pretrained ECCV-2016 model from
  `github.com/richzhang/colorization`; no retraining was done."""))

nb['cells'] = cells
path = os.path.join(HERE, 'test_colorize.ipynb')
with open(path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print('Built', path)

from nbclient import NotebookClient
nb = nbf.read(path, as_version=4)
NotebookClient(nb, timeout=1200, kernel_name='python3',
               resources={'metadata': {'path': HERE}}).execute()
nbf.write(nb, path)
print('Executed', path)
