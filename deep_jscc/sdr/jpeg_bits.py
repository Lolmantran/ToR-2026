"""JPEG image <-> raw bitstream (the '01010...' form).

This is the digital baseline: the image is compressed to a JPEG file in memory,
and that file's bytes are unpacked into individual bits. Those bits are what the
radio actually sends. On the way back the bits are re-packed into bytes and
handed to the JPEG decoder.

The important property for the paper: JPEG is a variable-length entropy code, so
a handful of flipped bits does not degrade the image gracefully -- it desyncs the
decoder and the whole image is lost. That is the "cliff effect" that Deep-JSCC
avoids.

Run it on its own to produce and inspect the bitstream (no USRP needed):
    python3 sdr/jpeg_bits.py
    python3 sdr/jpeg_bits.py --image myphoto.png --quality 73 --save results/jpeg_bits.txt
"""
import os, sys, io, math, argparse
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)

QUALITY = 73        # same JPEG quality used for the baseline curves in the paper
# STL-10 test image 3, the same picture the simulation results use. Kept as a PNG
# so nothing here needs torch/torchvision -- this runs in WSL next to UHD.
DEFAULT_IMAGE = os.path.join(HERE, 'test_image.png')


def image_to_bits(gray, quality=QUALITY):
    """grayscale uint8 image -> (bits uint8 array of 0/1, info dict)."""
    buf = io.BytesIO()
    Image.fromarray(gray, 'L').save(buf, 'JPEG', quality=quality)
    data = buf.getvalue()
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    info = {'quality': int(quality), 'num_bytes': len(data), 'num_bits': int(len(bits)),
            'shape': tuple(int(v) for v in gray.shape)}
    return bits.astype(np.uint8), info


def bits_to_image(bits, shape=None):
    """bits -> grayscale image, or None if the JPEG stream is too corrupted to decode."""
    try:
        img = np.array(Image.open(io.BytesIO(np.packbits(np.asarray(bits, np.uint8))
                                             .tobytes())).convert('L'))
    except Exception:
        return None
    if shape is not None and img.shape != tuple(shape):
        return None
    return img


def bits_to_string(bits):
    """bits -> '0101...' text, for showing the bitstream itself."""
    return ''.join('1' if b else '0' for b in np.asarray(bits, np.uint8))


def psnr(a, b):
    if b is None:
        return 0.0
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if mse < 1e-10 else 10 * math.log10(255.0 ** 2 / mse)


def load_gray(path=None):
    """Load the image to send and convert it to BT.601 luminance, like the paper does."""
    rgb = np.array(Image.open(path or DEFAULT_IMAGE).convert('RGB'), dtype=np.float32)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', default=None, help='image file; default = sdr/test_image.png')
    p.add_argument('--quality', type=int, default=QUALITY)
    p.add_argument('--save', default=None,
                   help="write the bitstream here; .npy saves a uint8 0/1 array, "
                        "anything else (e.g. .txt) saves the '0101...' text")
    p.add_argument('--show', type=int, default=128, help='how many bits to print')
    args = p.parse_args()

    gray = load_gray(args.image)
    bits, info = image_to_bits(gray, args.quality)
    print(f'image {info["shape"][1]}x{info["shape"][0]} grayscale, JPEG quality {args.quality}')
    print(f'JPEG file: {info["num_bytes"]:,} bytes  ->  {info["num_bits"]:,} bits')
    print(f'first {args.show} bits: {bits_to_string(bits[:args.show])}')

    back = bits_to_image(bits, gray.shape)
    print(f'round trip with no bit errors: PSNR = {psnr(gray, back):.2f} dB '
          f'(this is the JPEG compression loss only)')

    # what a single flipped bit does, for the paper's cliff-effect argument
    flipped = bits.copy()
    flipped[len(bits) // 2] ^= 1
    bad = bits_to_image(flipped, gray.shape)
    print('one flipped bit in the middle: '
          + ('decoder failed, image lost' if bad is None else f'PSNR = {psnr(gray, bad):.2f} dB'))

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        if args.save.lower().endswith('.npy'):
            np.save(args.save, bits)
        else:
            with open(args.save, 'w') as f:
                f.write(bits_to_string(bits))
        print(f'saved bitstream to {args.save}')


if __name__ == '__main__':
    main()
