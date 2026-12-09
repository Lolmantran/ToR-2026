"""Deep-JSCC over a USRP: send an image as a pulse-shaped BPSK waveform, receive
it, and rebuild the image.

Two modes (choose with --mode):
  sim       : software loopback (unknown delay + noise + phase) -- NO hardware
              needed. Proves the receiver DSP (frame sync + phase + decode) works.
  hardware  : real USRP TX/RX via the UHD Python API.

Run:
  python usrp_loopback.py --mode sim
  python usrp_loopback.py --mode hardware --freq 915e6 --rate 1e6 --txgain 30 --rxgain 30

The transmit/receive DSP is shared by both modes; only the middle (channel) differs.
Frame = [ known preamble | image bits ], pulse-shaped together. The receiver
cross-correlates against the known preamble to find the frame start, corrects a
constant phase, then decodes. (Fine frequency-offset tracking and timing recovery
are left as refinements for long over-the-air runs.)
"""
import os, sys, argparse, math, time
import numpy as np
from scipy.signal import correlate

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT); sys.path.insert(0, HERE)

from sdr_demo import _rgb_to_gray, decode_from_bits, get_model
from pulseshape import pulse_shaping, pulse_decode
from usrp_pipeline import SPS, ROLLOFF, SPAN, image_to_waveform

# a fixed, known preamble for frame synchronization (64 BPSK bits)
PREAMBLE = np.random.RandomState(0).randint(0, 2, 64)


# ── build the transmit frame ────────────────────────────────────────────────────
def build_frame(image, c=4):
    """image -> (tx_waveform_real, meta). Prepends the known preamble bits."""
    model = get_model('gray', int(c))
    from sdr_demo import encode_to_bits
    data_bits = encode_to_bits(image, model=model)
    all_bits = np.concatenate([PREAMBLE, data_bits]).astype(int)
    tx_wf = pulse_shaping(all_bits, sps=SPS, rolloff=ROLLOFF, span=SPAN)
    ref = pulse_shaping(PREAMBLE, sps=SPS, rolloff=ROLLOFF, span=SPAN)   # sync template
    meta = {'model': model, 'num_data_bits': int(len(data_bits)),
            'num_all_bits': int(len(all_bits)), 'data_bits': data_bits,
            'tx_len': int(len(tx_wf)), 'ref': ref}
    return tx_wf, meta


# ── receiver DSP (shared by sim and hardware) ───────────────────────────────────
def recover_image(rx, meta, colorize=False):
    """rx : complex received samples containing the frame at an unknown offset."""
    ref = meta['ref']
    # 1. frame sync: cross-correlate |rx| against the known preamble template
    corr = correlate(rx, ref.astype(complex), mode='valid')
    start = int(np.argmax(np.abs(corr)))               # frame start = preamble start
    # 2. constant phase correction from the correlation peak
    phase = np.angle(corr[start])
    aligned = rx[start:start + meta['tx_len']] * np.exp(-1j * phase)
    real_wf = np.real(aligned)
    # 3. decode all bits, drop the preamble, keep the image bits
    all_bits = pulse_decode(real_wf, meta['num_all_bits'], sps=SPS, span=SPAN)
    data_bits = np.asarray(all_bits[len(PREAMBLE):], dtype=np.uint8)
    ber = float(np.mean(data_bits != meta['data_bits']))
    img = decode_from_bits(data_bits, snr_db='clean', model=meta['model'])
    if colorize:
        sys.path.insert(0, os.path.join(PARENT, 'colorize'))
        from colorize_util import colorize_gray
        img = colorize_gray(img)
    return img, ber, start


# ── channel: simulation ─────────────────────────────────────────────────────────
def channel_sim(tx_wf, snr_db=20.0, delay=1234, phase_deg=37.0):
    """Emulate a radio link: unknown delay, constant phase rotation, AWGN."""
    x = tx_wf.astype(complex) * np.exp(1j * np.deg2rad(phase_deg))
    x = np.concatenate([np.zeros(delay, complex), x, np.zeros(500, complex)])
    sig = np.mean(np.abs(x) ** 2)
    n = np.sqrt(sig / (10 ** (snr_db / 10.0)) / 2) * (np.random.randn(len(x))
                                                      + 1j * np.random.randn(len(x)))
    return x + n


# ── channel: real USRP hardware (UHD) ───────────────────────────────────────────
def channel_hardware(tx_wf, args):
    """Send tx_wf over a USRP and capture the received samples. Requires `uhd`."""
    import uhd, threading
    usrp = uhd.usrp.MultiUSRP(args.args)
    tx = tx_wf.astype(np.complex64)
    tx = 0.7 * tx / np.max(np.abs(tx) + 1e-9)               # scale to avoid clipping
    n_rx = len(tx) + int(0.05 * args.rate) + 2000           # capture a bit extra
    hold = {}

    def rx_worker():
        hold['rx'] = usrp.recv_num_samps(n_rx, args.freq, args.rate, [0], args.rxgain)

    t = threading.Thread(target=rx_worker); t.start()
    time.sleep(0.02)                                        # let RX start first
    usrp.send_waveform(tx, len(tx) / args.rate, args.freq, args.rate, [0], args.txgain)
    t.join()
    return hold['rx'][0].astype(complex)


# ── main ────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['sim', 'hardware'], default='sim')
    p.add_argument('--c', type=int, default=4)
    p.add_argument('--snr', type=float, default=20.0, help='sim waveform SNR (dB)')
    p.add_argument('--colorize', action='store_true')
    # USRP hardware settings
    p.add_argument('--args', default='', help="UHD device args, e.g. 'type=b200'")
    p.add_argument('--freq', type=float, default=915e6)
    p.add_argument('--rate', type=float, default=1e6)
    p.add_argument('--txgain', type=float, default=30.0)
    p.add_argument('--rxgain', type=float, default=30.0)
    args = p.parse_args()

    from torchvision import datasets
    test = datasets.STL10(os.path.join(os.path.dirname(PARENT), 'data'),
                          split='test', download=False)
    img = test.data[3].transpose(1, 2, 0)
    gray = _rgb_to_gray(img)

    tx_wf, meta = build_frame(img, c=args.c)
    print(f'frame: {meta["num_all_bits"]:,} bits '
          f'({len(PREAMBLE)} preamble + {meta["num_data_bits"]:,} image), '
          f'{meta["tx_len"]:,} samples')

    if args.mode == 'sim':
        rx = channel_sim(tx_wf, snr_db=args.snr)
    else:
        rx = channel_hardware(tx_wf, args)

    out, ber, start = recover_image(rx, meta, colorize=args.colorize)

    def psnr(a, b):
        m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
        return 100.0 if m < 1e-9 else 10 * math.log10(255.0 ** 2 / m)
    print(f'frame found at sample {start} | BER = {ber:.4f} | '
          f'PSNR = {psnr(gray, out if out.ndim == 2 else _rgb_to_gray(out)):.2f} dB')

    try:
        from PIL import Image
        os.makedirs(os.path.join(PARENT, 'results'), exist_ok=True)
        Image.fromarray(out).save(os.path.join(PARENT, 'results',
                                                f'usrp_{args.mode}_out.png'))
        print('saved results/usrp_%s_out.png' % args.mode)
    except Exception as e:
        print('save skipped:', e)


if __name__ == '__main__':
    main()
