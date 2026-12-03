"""Convert the downloaded DOTA scenes to grayscale (BT.601 luminance, the same
formula as the STL-10 grayscale work) into data/dota_v1/gray/.

Usage:
    python prepare_gray.py                  # every scene in data/dota_v1/train/images
    python prepare_gray.py P0093 P1144      # only these scenes
"""
import os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'data', 'dota_v1', 'train', 'images')
DST = os.path.join(HERE, 'data', 'dota_v1', 'gray')

# DOTA scenes can exceed PIL's default decompression-bomb limit (~89 MP)
Image.MAX_IMAGE_PIXELS = None


def to_gray(rgb_u8):
    rgb = rgb_u8.astype(np.float32)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def main(names):
    os.makedirs(DST, exist_ok=True)
    for name in names:
        rgb = np.array(Image.open(os.path.join(SRC, name + '.png')).convert('RGB'))
        Image.fromarray(to_gray(rgb), 'L').save(os.path.join(DST, name + '.png'))
        print(f'{name}: {rgb.shape[1]}x{rgb.shape[0]} -> gray')


if __name__ == '__main__':
    names = sys.argv[1:] or sorted(f[:-4] for f in os.listdir(SRC) if f.endswith('.png'))
    main(names)
