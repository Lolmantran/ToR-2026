"""Recover the transmitted image from a captured USRP waveform.

Pipeline (all offline -- no `uhd` needed, works on a saved capture):
    rx_buffer -> [fine timing search] -> [genie phase/CFO correction]
              -> [RRC matched filter] -> [symbol-timing search] -> QAM-4 demod
              -> bits -> [compare to tx_bits: BER] -> JPEG decode -> image (PSNR)

"Genie" phase/CFO correction: because this is a wired bench validation (we already
know tx_waveform exactly, the same array test_txrx_image.py transmitted), the
channel's constant phase and residual carrier frequency offset are estimated
directly from rx/tx rather than blindly -- the standard first step before building
a real (blind) carrier-recovery loop. Matched filtering (RRC again at RX, matching
the RRC already applied at TX) turns the combined response into a raised cosine,
which has zero inter-symbol interference at the correct symbol-spaced instants.

Usage:
    python3 sdr/test_txrx_image.py ...        # writes sdr/last_capture.npz
    python3 sdr/decode_image.py                # decodes it, saves the image
"""
import argparse, sys
from pathlib import Path
import numpy as np
import commpy.modulation as mod

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jpeg_bits import bits_to_image, load_gray, psnr

RRC_FILTER = np.loadtxt(HERE / 'RRC_coefficients.txt', dtype=np.float64)


def decode(rx_buffer, tx_waveform, tx_bits, peak_idx, sps, rate, search=200):
    n = len(tx_waveform)

    # 1. fine timing search: the detection correlation only gives an integer-sample
    # estimate; refine it by checking a small window of candidate frame starts and
    # keeping the one most strongly aligned with the known TX waveform. Score on a
    # SHORT reference window, not the full frame -- any residual CFO decorrelates a
    # long coherent sum (over ~0.37 s, even a few Hz is enough to flip the winner to
    # the wrong candidate), but a short window stays coherent regardless.
    ref_len = min(n, 5000)
    ref = tx_waveform[:ref_len]
    lo = max(0, peak_idx - search)
    hi = min(len(rx_buffer) - n, peak_idx + search)
    best_start, best_score = peak_idx, -1.0
    for s in range(lo, hi + 1):
        score = abs(np.vdot(ref, rx_buffer[s:s + ref_len]))
        if score > best_score:
            best_score, best_start = score, s
    rx_aligned = rx_buffer[best_start:best_start + n].astype(complex)

    # 2. genie channel estimate: constant phase + residual CFO, via block correlation
    # rather than a pointwise rx/tx division. Dividing amplifies noise wherever tx is
    # near zero (noise/tx blows up there); a per-block matched-filter correlation
    # sum(conj(tx_block)*rx_block) instead naturally weights by each block's signal
    # energy, so quiet samples just contribute little instead of corrupting things.
    n_blocks = 200
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    block_phase, block_center = [], []
    for k in range(n_blocks):
        lo_b, hi_b = edges[k], edges[k + 1]
        if hi_b <= lo_b:
            continue
        c = np.vdot(tx_waveform[lo_b:hi_b], rx_aligned[lo_b:hi_b])
        block_phase.append(np.angle(c))
        block_center.append((lo_b + hi_b) / 2)
    block_center = np.asarray(block_center)
    a, b = np.polyfit(block_center, np.unwrap(block_phase), 1)   # phase = a*sample + b
    cfo_hz = a * rate / (2 * np.pi)
    rx_corrected = rx_aligned * np.exp(-1j * (a * np.arange(n) + b))

    # 3. matched filter (RRC again, matching TX's RRC -> combined raised-cosine).
    mf = np.convolve(rx_corrected, RRC_FILTER, mode='same')
    mf_tx_ref = np.convolve(tx_waveform, RRC_FILTER, mode='same')

    # 4. symbol timing: pick the sampling offset (of `sps`) with the strongest eye
    # opening on the known-clean TX reference, run through the same filter.
    energies = [np.mean(np.abs(mf_tx_ref[off::sps]) ** 2) for off in range(sps)]
    best_off = int(np.argmax(energies))

    n_syms = len(tx_bits) // 2                          # QAM-4: 2 bits/symbol
    rx_symbols = mf[best_off::sps][:n_syms]
    tx_symbols_ref = mf_tx_ref[best_off::sps][:n_syms]

    # scale RX symbols onto the same constellation scale QAMModem expects, using
    # the known TX symbols as the reference (again, valid because this is a
    # genie/validation receiver, not a blind one).
    scale = np.vdot(rx_symbols, tx_symbols_ref) / np.vdot(rx_symbols, rx_symbols)
    rx_symbols = rx_symbols * scale

    qam = mod.QAMModem(4)
    rx_bits = qam.demodulate(rx_symbols, demod_type='hard').astype(np.uint8)[:len(tx_bits)]

    return {
        'rx_bits': rx_bits, 'frame_start': best_start, 'sample_offset': best_off,
        'cfo_hz': float(cfo_hz), 'const_phase_deg': float(np.rad2deg(b) % 360),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture', default=str(HERE / 'last_capture.npz'))
    p.add_argument('--image', default=None,
                   help='original image for PSNR (default: sdr/test_image.png)')
    p.add_argument('--out', default=str(HERE / 'decoded_image.png'))
    p.add_argument('--search', type=int, default=200,
                   help='+/- samples to search around peak_idx for the true frame start')
    args = p.parse_args()

    d = np.load(args.capture, allow_pickle=True)
    rx_buffer, tx_waveform, tx_bits = d['rx_buffer'], d['tx_waveform'], d['tx_bits']
    peak_idx, sps, rate = int(d['peak_idx']), int(d['sps']), float(d['rate'])
    print(f'Loaded {args.capture}: {len(rx_buffer):,} RX samples, '
          f'frame {len(tx_waveform):,} samples, {len(tx_bits):,} bits')

    r = decode(rx_buffer, tx_waveform, tx_bits, peak_idx, sps, rate, args.search)
    print(f'Frame start {r["frame_start"]:,} (detection said {peak_idx:,}), '
          f'sample offset {r["sample_offset"]}/{sps}')
    print(f'Estimated residual CFO: {r["cfo_hz"]:+.2f} Hz, '
          f'constant phase: {r["const_phase_deg"]:.1f} deg')

    rx_bits = r['rx_bits']
    ber = float(np.mean(rx_bits != tx_bits))
    print(f'BER = {ber:.6f} ({int(round(ber * len(tx_bits)))} of {len(tx_bits):,} bits wrong)')

    gray = load_gray(args.image)
    out_img = bits_to_image(rx_bits, gray.shape)
    if out_img is None:
        print('JPEG decode FAILED -- too many bit errors, image lost (this is the '
              'cliff effect: a handful of flipped bits desyncs the whole JPEG stream).')
    else:
        from PIL import Image
        Image.fromarray(out_img).save(args.out)
        print(f'Decoded OK | PSNR = {psnr(gray, out_img):.2f} dB | saved {args.out}')


if __name__ == '__main__':
    main()
