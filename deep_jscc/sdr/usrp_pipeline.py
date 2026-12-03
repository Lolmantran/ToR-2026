"""End-to-end Deep-JSCC + BPSK pulse-shaping pipeline, ready for a USRP.

Chain:
  image -> encode_to_bits -> bits -> pulse_shaping -> waveform
        -> [ radio / channel ] ->
  waveform -> pulse_decode -> bits -> decode_from_bits -> grayscale image

The two ends are:
  image_to_waveform(image)          # transmitter: gives the samples to send
  waveform_to_image(wf, meta)       # receiver: rebuilds the image from samples

`simulate()` runs the whole chain in software (adds AWGN to the waveform) so you
can test everything WITHOUT a USRP. The real-hardware version lives in
usrp_loopback.py and calls exactly these two functions.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)          # sdr_demo
sys.path.insert(0, HERE)            # pulseshape

from sdr_demo import encode_to_bits, decode_from_bits, get_model, _rgb_to_gray
from pulseshape import pulse_shaping, pulse_decode

# radio / pulse-shaping settings (match the supervisor's defaults)
SPS, ROLLOFF, SPAN = 8, 0.25, 6


# ── transmitter ─────────────────────────────────────────────────────────────────
def image_to_waveform(image, c=4, sps=SPS, rolloff=ROLLOFF, span=SPAN):
    """image -> (waveform, meta). `waveform` is the real baseband signal to send.
    `meta` carries what the receiver needs (bit count, model, settings)."""
    model = get_model('gray', int(c))
    bits = encode_to_bits(image, model=model)                 # numpy 0/1
    wf = pulse_shaping(bits, sps=sps, rolloff=rolloff, span=span)
    meta = {'num_bits': int(len(bits)), 'c': int(c), 'sps': sps, 'span': span,
            'bits_tx': bits, 'model': model}
    return wf, meta


# ── receiver ────────────────────────────────────────────────────────────────────
def waveform_to_image(wf, meta, colorize=False):
    """(waveform, meta) -> (image, bits_rx). No extra channel noise is added here;
    whatever corrupted the waveform (real air or simulate()) is already in `wf`."""
    bits_rx = pulse_decode(wf, meta['num_bits'], sps=meta['sps'], span=meta['span'])
    bits_rx = np.asarray(bits_rx, dtype=np.uint8)
    # the JSCC channel is 'clean' here: the noise already happened at the waveform level
    img = decode_from_bits(bits_rx, snr_db='clean', model=meta['model'])
    if colorize:
        sys.path.insert(0, os.path.join(PARENT, 'colorize'))
        from colorize_util import colorize_gray
        img = colorize_gray(img)
    return img, bits_rx


# ── software simulation (no hardware) ────────────────────────────────────────────
def _awgn(wf, snr_db):
    sig_pwr = np.mean(wf ** 2)
    noise_pwr = sig_pwr / (10 ** (snr_db / 10.0))
    return wf + np.random.randn(len(wf)) * np.sqrt(noise_pwr)


def simulate(image, c=4, wf_snr_db=20.0, colorize=False):
    """Full software round trip with AWGN on the waveform. Returns a dict with the
    reconstructed image, the bit error rate, and the waveform length."""
    wf, meta = image_to_waveform(image, c=c)
    rx = wf if wf_snr_db is None else _awgn(wf, wf_snr_db)
    img, bits_rx = waveform_to_image(rx, meta, colorize=colorize)
    ber = float(np.mean(bits_rx != meta['bits_tx']))
    return {'image': img, 'ber': ber, 'num_bits': meta['num_bits'],
            'waveform_len': int(len(wf)), 'bits_rx': bits_rx}


if __name__ == '__main__':
    import math
    from torchvision import datasets

    def psnr(a, b):
        m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
        return 100.0 if m < 1e-9 else 10 * math.log10(255.0 ** 2 / m)

    test = datasets.STL10(os.path.join(os.path.dirname(PARENT), 'data'),
                          split='test', download=False)
    img = test.data[3].transpose(1, 2, 0)
    gray = _rgb_to_gray(img)

    print('=== JSCC + BPSK pulse-shaping simulation (c=4) ===')
    for snr in (30, 20, 12, 8, 4):
        r = simulate(img, c=4, wf_snr_db=snr)
        print(f'waveform SNR {snr:>3} dB | BER = {r["ber"]:.4f} | '
              f'PSNR = {psnr(gray, r["image"]):.2f} dB | '
              f'waveform {r["waveform_len"]:,} samples for {r["num_bits"]:,} bits')
