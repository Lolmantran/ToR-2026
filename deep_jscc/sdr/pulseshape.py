"""Raised-cosine BPSK pulse shaping (from supervisor's pulseshape.py).

pulse_shaping(bits)  -> real baseband waveform (ready for the radio)
pulse_decode(wf, n)  -> bits (matched sampling + BPSK hard decision)

Kept as provided, with only cosmetic tidying. A single raised-cosine filter is
used at the transmitter; the decoder samples at the symbol instants (the filter
delay is span*sps//2), so there is no inter-symbol interference at those points.
"""
import numpy as np


def pulse_shaping(bits, sps=8, rolloff=0.25, span=6):
    """Raised-cosine pulse shaping.

    bits    : array-like of 0/1
    sps     : samples per symbol
    rolloff : RC roll-off factor, 0 <= rolloff <= 1
    span    : filter length in symbols
    returns : real-valued pulse-shaped waveform (ndarray)
    """
    bits = np.asarray(bits).astype(int)
    symbols = 2 * bits - 1                       # 0 -> -1, 1 -> +1  (BPSK)

    # Raised-cosine filter
    N = span * sps
    t = np.arange(-N / 2, N / 2 + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0
        elif rolloff > 0 and abs(abs(2 * rolloff * ti) - 1) < 1e-12:
            h[i] = np.pi / 4 * np.sinc(1 / (2 * rolloff))
        else:
            h[i] = (np.sinc(ti) * np.cos(np.pi * rolloff * ti)
                    / (1 - (2 * rolloff * ti) ** 2))

    upsampled = np.zeros(len(symbols) * sps)     # insert sps-1 zeros between symbols
    upsampled[::sps] = symbols
    waveform = np.convolve(upsampled, h, mode="full")
    return waveform


def pulse_decode(waveform, num_bits, sps=8, span=6):
    """Raised-cosine waveform -> BPSK hard decision -> 0/1 bits."""
    delay = sps * span // 2                       # RC filter group delay
    samples = waveform[delay: delay + num_bits * sps: sps]
    bits = (samples >= 0).astype(int)
    return bits


if __name__ == '__main__':
    bits = np.array([0, 1, 1, 0, 1])
    wf = pulse_shaping(bits, sps=8, rolloff=0.25, span=6)
    dec = pulse_decode(wf, len(bits))
    print("Original:", bits)
    print("Decoded :", dec)
    print("match   :", bool(np.all(bits == dec)))
