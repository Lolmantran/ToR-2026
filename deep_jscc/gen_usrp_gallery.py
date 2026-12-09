"""Build one clean Original/JSCC/JPEG comparison image per test image, at TX gain
20 dB (the run where the contrast is clearest), into sdr/usrp_results_gallery/ --
a small, presentable set to show alongside the paper.
"""
import os
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results', 'usrp_runs')
OUT = os.path.join(HERE, 'sdr', 'usrp_results_gallery')
os.makedirs(OUT, exist_ok=True)

# (output name, image label, jscc run dir, jpeg run dir, jscc psnr, jpeg outcome)
CASES = [
    ('1_plane.png', 'plane',
     '20260904_142515_hardware_jscc', '20260904_142515_hardware_jpeg',
     '31.29 dB, 0 bit errors', 'image lost (BER 0.014%)'),
    ('2_plane_b.png', 'plane_b',
     '20260904_143751_hardware_jscc', '20260904_143752_hardware_jpeg',
     '36.52 dB, 0 bit errors', 'image lost (BER 0.037%)'),
    ('3_boat.png', 'boat',
     '20260904_143759_hardware_jscc', '20260904_143800_hardware_jpeg',
     '32.20 dB, 0 bit errors', '12.40 dB, corrupted (BER 0.006%)'),
    ('4_cat.png', 'cat',
     '20260904_143808_hardware_jscc', '20260904_143808_hardware_jpeg',
     '28.86 dB, 0 bit errors', 'image lost (BER 0.028%)'),
]

for fname, label, jscc_dir, jpeg_dir, jscc_txt, jpeg_txt in CASES:
    orig = np.array(Image.open(os.path.join(RES, jscc_dir, 'tx_original.png')))
    jscc_img = np.array(Image.open(os.path.join(RES, jscc_dir, 'rx_decoded.png')))
    jpeg_path = os.path.join(RES, jpeg_dir, 'rx_decoded.png')
    jpeg_img = np.array(Image.open(jpeg_path)) if os.path.exists(jpeg_path) else None

    fig, ax = plt.subplots(1, 3, figsize=(9.0, 3.4))
    ax[0].imshow(orig, cmap='gray'); ax[0].set_title('Original', fontsize=10)
    ax[1].imshow(jscc_img, cmap='gray'); ax[1].set_title(f'Deep JSCC\n{jscc_txt}', fontsize=10)
    if jpeg_img is not None:
        ax[2].imshow(jpeg_img, cmap='gray')
    else:
        ax[2].text(0.5, 0.5, 'no image\n(decoder failed)', ha='center', va='center', fontsize=10)
        ax[2].set_facecolor('#222')
    ax[2].set_title(f'JPEG + BPSK\n{jpeg_txt}', fontsize=10)
    for a in ax: a.axis('off')
    fig.suptitle(f'Real USRP B210, TX gain 20 dB -- test image: {label}', fontsize=11)
    fig.tight_layout()
    out_path = os.path.join(OUT, fname)
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print('wrote', out_path)
