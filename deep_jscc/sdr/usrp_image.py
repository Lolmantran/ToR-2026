"""Send an image over the USRP B210 as either Deep-JSCC or JPEG, and compare.

    image -> [ Deep-JSCC encoder | JPEG ] -> bits -> [preamble | bits]
          -> BPSK raised-cosine -> USRP TX --cable--> USRP RX
          -> frame sync -> bits -> [ Deep-JSCC decoder | JPEG ] -> image

Only the codec differs between the two schemes: the frame format, pulse shaping,
radio settings, synchronisation and measurement are all identical, so
`--scheme both` gives a fair head-to-head over the same physical link. That is
the comparison the paper needs, and it is something the original Deep-JSCC paper
never ran -- their channel was simulated.

The radio part uses the two-thread TX/RX pattern verified in
sdr/test_txrx_loopback.py (a USRP cannot be shared across processes). The frame
is sent repeatedly while RX captures, so the receiver always sees a whole copy.

WIRING (cabled loopback -- set this up first, no antennas):
    Channel 0 "TX/RX" --[attenuator, 20-30 dB]--> Channel 1 "RX2"

CAUTION: --mode hardware actively transmits RF. Always use a cable and an
attenuator, never antennas.

Usage:
    python3 sdr/usrp_image.py --mode sim --scheme both          # no radio needed
    python3 sdr/usrp_image.py --mode hardware --scheme both \
        --freq 2.4e9 --rate 1e6 --tx_gain 20 --rx_gain 30

--scheme jpeg needs only numpy/scipy/Pillow. --scheme jscc also needs torch and
the trained checkpoint (see sdr/README_hardware.md if torch is missing in WSL).

Every run writes results/usrp_runs/<timestamp>_<scheme>/ (settings + images +
metrics) and appends a row to results/usrp_trials.csv, ready for a paper table.
"""
import os, sys, json, csv, time, argparse, threading
from datetime import datetime
import numpy as np
from scipy.signal import correlate
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT); sys.path.insert(0, HERE)

from pulseshape import pulse_shaping, pulse_decode
from jpeg_bits import image_to_bits, bits_to_image, load_gray, psnr, QUALITY

SPS, ROLLOFF, SPAN = 8, 0.25, 6
PREAMBLE = np.random.RandomState(0).randint(0, 2, 64)   # same preamble as usrp_loopback.py
GUARD = 20000            # zero samples between repeats of the frame
INIT_DELAY = 0.1         # seconds; lets RX arm before TX starts (as in UHD's own examples)


# ── the two codecs: the ONLY difference between the schemes ─────────────────────
class PatternCodec:
    """A plain periodic 0101... sequence: BER only, no image.

    Run this first. It separates "is the radio link good?" from "is the image
    codec good?" -- if the pattern BER is already high, nothing about an image
    result means anything yet.
    """
    name = 'pattern'
    produces_image = False

    def __init__(self, num_bits):
        self.num_bits = num_bits

    @property
    def label(self):
        return f'0101 pattern ({self.num_bits:,} bits)'

    def encode(self, gray):
        bits = np.tile([0, 1], self.num_bits // 2).astype(np.uint8)
        return bits, {'payload_bytes': int(len(bits) // 8)}

    def decode(self, bits):
        return None


class JpegCodec:
    """Digital baseline: JPEG file bytes unpacked into bits."""
    name = 'jpeg'
    produces_image = True

    def __init__(self, quality=QUALITY):
        self.quality = quality
        self.shape = None

    @property
    def label(self):
        return f'JPEG Q{self.quality} + BPSK'

    def encode(self, gray):
        self.shape = gray.shape
        bits, info = image_to_bits(gray, self.quality)
        return bits, {'jpeg_quality': self.quality, 'payload_bytes': info['num_bytes']}

    def decode(self, bits):
        return bits_to_image(bits, self.shape)      # None if the JPEG stream desyncs


class JsccCodec:
    """Deep-JSCC: neural encoder symbols, scalar-quantized to 7 bits each."""
    name = 'jscc'
    produces_image = True

    def __init__(self, c=4):
        self.c = c
        from sdr_demo import get_model                # torch only needed for this scheme
        self.model = get_model('gray', int(c))

    @property
    def label(self):
        return f'Deep-JSCC c={self.c} + BPSK'

    def encode(self, gray):
        from sdr_demo import encode_to_bits
        bits = np.asarray(encode_to_bits(gray, model=self.model), dtype=np.uint8)
        return bits, {'c': self.c, 'payload_bytes': int(len(bits) // 8)}

    def decode(self, bits):
        from sdr_demo import decode_from_bits
        # 'clean' because the impairment already happened on the real waveform;
        # adding the training-time AWGN again here would double-count the noise.
        return decode_from_bits(bits, snr_db='clean', model=self.model)


def make_codec(scheme, args):
    if scheme == 'pattern':
        return PatternCodec(args.pattern_bits)
    return JpegCodec(args.quality) if scheme == 'jpeg' else JsccCodec(args.c)


# ── framing and receiver DSP (shared by both schemes) ───────────────────────────
def build_frame(data_bits):
    """payload bits -> (real waveform, meta)."""
    all_bits = np.concatenate([PREAMBLE, data_bits]).astype(int)
    wf = pulse_shaping(all_bits, sps=SPS, rolloff=ROLLOFF, span=SPAN)
    ref = pulse_shaping(PREAMBLE, sps=SPS, rolloff=ROLLOFF, span=SPAN)   # sync template
    meta = {'data_bits': np.asarray(data_bits, np.uint8),
            'num_all_bits': int(len(all_bits)), 'tx_len': int(len(wf)), 'ref': ref}
    return wf, meta


def recover_bits(rx, meta):
    """rx : complex samples containing at least one whole frame at an unknown offset."""
    corr = correlate(rx, meta['ref'].astype(complex), mode='valid')
    # Only consider start positions that leave room for a full frame -- otherwise
    # the strongest preamble match can sit too close to the end of the capture,
    # rx[start:start+tx_len] silently truncates, and every array downstream ends
    # up the wrong length.
    max_start = len(rx) - meta['tx_len']
    if max_start < 0:
        raise ValueError(f'Captured only {len(rx):,} samples but a frame needs '
                         f'{meta["tx_len"]:,} -- capture more samples per run.')
    start = int(np.argmax(np.abs(corr[:max_start + 1])))
    # The transmitted waveform is real BPSK, so correcting the constant phase from
    # the correlation peak also absorbs an I/Q sign inversion in the RX chain.
    aligned = rx[start:start + meta['tx_len']] * np.exp(-1j * np.angle(corr[start]))
    real_wf = np.real(aligned)
    all_bits = pulse_decode(real_wf, meta['num_all_bits'], sps=SPS, span=SPAN)
    data_bits = np.asarray(all_bits[len(PREAMBLE):], dtype=np.uint8)
    ber = float(np.mean(data_bits != meta['data_bits']))
    # the same instants pulse_decode() samples at, kept for the SNR measurement
    delay = SPS * SPAN // 2
    syms = real_wf[delay: delay + meta['num_all_bits'] * SPS: SPS]
    return data_bits, ber, start, syms


def measure_snr_db(syms):
    """SNR of the real link, measured from the received symbols themselves.

    BPSK samples are +/-A plus noise, so the mean magnitude estimates A and the
    spread about it estimates the noise. This is the SNR the channel actually
    delivered -- it already contains the cable loss, the attenuator, the amplifier
    noise figure and the quantization of the ADC, none of which a simulated SNR
    setting knows about. (It flattens out at very low SNR, where |s| folds the
    noise back on itself, so treat readings below ~2 dB as a floor.)
    """
    a = float(np.mean(np.abs(syms)))
    noise_pwr = float(np.mean((np.abs(syms) - a) ** 2))
    if noise_pwr <= 0:
        return None
    return 10.0 * np.log10(a ** 2 / noise_pwr)


def theoretical_ber(snr_db):
    """Uncoded BPSK error rate at that SNR: 0.5*erfc(sqrt(SNR/2)).

    Printed next to the measured BER as a sanity check -- if the two agree, the
    receiver is doing as well as BPSK can, and any image loss is the codec's
    doing rather than a bug in the sync or the sampling.
    """
    from scipy.special import erfc
    return float(0.5 * erfc(np.sqrt(10 ** (snr_db / 10.0) / 2.0)))


# ── channels ───────────────────────────────────────────────────────────────────
def channel_sim(tx_wf, snr_db, delay=1234, phase_deg=37.0):
    x = tx_wf.astype(complex) * np.exp(1j * np.deg2rad(phase_deg))
    x = np.concatenate([np.zeros(delay, complex), x, np.zeros(GUARD, complex)])
    noise_pwr = np.mean(np.abs(x) ** 2) / (10 ** (snr_db / 10.0)) / 2
    return x + np.sqrt(noise_pwr) * (np.random.randn(len(x)) + 1j * np.random.randn(len(x)))


def channel_hardware(tx_wf, args, usrp=None):
    """Send the frame repeatedly over the USRP and capture enough to hold one copy."""
    import uhd
    if usrp is None:
        usrp = open_usrp(args)

    cycle = np.concatenate([tx_wf, np.zeros(GUARD)]).astype(np.complex64)
    cycle = 0.7 * cycle / np.max(np.abs(cycle) + 1e-9)      # scale to avoid clipping
    # +len(tx_wf) margin: guarantees room for a FULL frame after the last complete
    # cycle, so recover_bits() never has to truncate a frame near the buffer's end.
    n_needed = 3 * len(cycle) + len(tx_wf)
    print(f'  frame {len(tx_wf):,} samples ({len(tx_wf)/args.rate*1e3:.1f} ms); '
          f'capturing {n_needed:,} samples ({n_needed/args.rate:.2f} s)')

    quit_event = threading.Event()
    rx_chunks = []

    def tx_worker():
        st = uhd.usrp.StreamArgs('fc32', 'sc16'); st.channels = [args.tx_chan]
        streamer = usrp.get_tx_stream(st)
        max_n = streamer.get_max_num_samps()
        md = uhd.types.TXMetadata()
        md.time_spec = uhd.types.TimeSpec(usrp.get_time_now().get_real_secs() + INIT_DELAY)
        md.has_time_spec = True
        # one long buffer so repeats are contiguous and the send index can just wrap
        reps = int(np.ceil((n_needed + 2 * max_n) / len(cycle))) + 1
        buf = np.tile(cycle, reps)
        i, n_sent = 0, 0
        while not quit_event.is_set():
            try:
                if streamer.send(buf[i:i + max_n].reshape(1, -1), md) == 0:
                    print('T', end='', flush=True)          # TX timeout
            except RuntimeError as ex:
                print(f'\n  TX ERROR after {n_sent} sends: {ex}')
                return
            n_sent += 1
            md.has_time_spec = False
            i = (i + max_n) % (len(buf) - max_n)
        print(f'\n  TX thread sent {n_sent} packets ({n_sent * max_n:,} samples).')
        md.end_of_burst = True
        streamer.send(np.zeros((1, 0), dtype=np.complex64), md)

    def rx_worker():
        st = uhd.usrp.StreamArgs('fc32', 'sc16'); st.channels = [args.rx_chan]
        streamer = usrp.get_rx_stream(st)
        recv_buf = np.empty((1, streamer.get_max_num_samps()), dtype=np.complex64)
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        cmd.stream_now = True
        streamer.issue_stream_cmd(cmd)
        md = uhd.types.RXMetadata()
        got = 0
        while got < n_needed and not quit_event.is_set():
            n = streamer.recv(recv_buf, md)
            if md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                print('O', end='', flush=True)
            elif md.error_code != uhd.types.RXMetadataErrorCode.none:
                print('\n  RX error:', md.strerror())
            if n:
                rx_chunks.append(recv_buf[0, :n].copy()); got += n
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))

    rx_thread = threading.Thread(target=rx_worker)
    tx_thread = threading.Thread(target=tx_worker)
    rx_thread.start()
    time.sleep(0.1)                       # make sure RX is armed before TX starts
    tx_thread.start()
    rx_thread.join()
    quit_event.set()
    tx_thread.join()

    rx = np.concatenate(rx_chunks) if rx_chunks else np.zeros(0, np.complex64)
    print(f'  captured {len(rx):,} RX samples.')
    if len(rx) < len(tx_wf):
        raise SystemExit('Not enough RX samples captured - check wiring and permissions.')
    return rx.astype(complex)


def open_usrp(args):
    """Tune the radio once, so several schemes can be run over the same link."""
    import uhd
    usrp = uhd.usrp.MultiUSRP()
    usrp.set_tx_rate(args.rate, args.tx_chan)
    usrp.set_rx_rate(args.rate, args.rx_chan)
    usrp.set_tx_freq(uhd.types.TuneRequest(args.freq), args.tx_chan)
    usrp.set_rx_freq(uhd.types.TuneRequest(args.freq), args.rx_chan)
    usrp.set_tx_gain(args.tx_gain, args.tx_chan)
    usrp.set_rx_gain(args.rx_gain, args.rx_chan)
    usrp.set_tx_antenna('TX/RX', args.tx_chan)
    usrp.set_rx_antenna('RX2', args.rx_chan)
    usrp.set_time_now(uhd.types.TimeSpec(0.0))
    time.sleep(0.5)                       # let the LOs settle after tuning
    print(f'TX ch{args.tx_chan} "TX/RX" -> RX ch{args.rx_chan} "RX2" | '
          f'{args.freq/1e9:.3f} GHz, {args.rate/1e6:.2f} MS/s, '
          f'TX gain {args.tx_gain} dB, RX gain {args.rx_gain} dB')
    print('Make sure the cable + attenuator are connected -- starting in 1 second...')
    time.sleep(1.0)
    return usrp


# ── one run of one scheme ──────────────────────────────────────────────────────
def run_scheme(scheme, gray, args, usrp=None):
    codec = make_codec(scheme, args)
    data_bits, extra = codec.encode(gray)
    tx_wf, meta = build_frame(data_bits)
    print(f'[{codec.label}] {len(data_bits):,} payload bits '
          f'({extra["payload_bytes"]:,} bytes), frame {meta["tx_len"]:,} samples')

    rx = (channel_sim(tx_wf, args.snr) if args.mode == 'sim'
          else channel_hardware(tx_wf, args, usrp))
    rx_bits, ber, start, syms = recover_bits(rx, meta)
    out_img = codec.decode(rx_bits)

    snr_meas = measure_snr_db(syms)
    quality = psnr(gray, out_img) if codec.produces_image else None

    print(f'  frame at sample {start:,} | BER = {ber:.6f} '
          f'({int(round(ber * len(data_bits)))} of {len(data_bits):,} bits)')
    if snr_meas is not None:
        print(f'  measured link SNR = {snr_meas:.1f} dB '
              f'(uncoded BPSK would give BER {theoretical_ber(snr_meas):.6f})')
    if codec.produces_image:
        if out_img is None:
            print('  decoder failed: too many bit errors, image lost (cliff effect)')
        else:
            print(f'  decoded OK | PSNR = {quality:.2f} dB')

    record = {
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'), 'mode': args.mode,
        'scheme': codec.name, 'label': codec.label,
        'freq_hz': args.freq, 'sample_rate_hz': args.rate,
        'tx_gain_db': args.tx_gain, 'rx_gain_db': args.rx_gain,
        'tx_chan': args.tx_chan, 'rx_chan': args.rx_chan,
        'sps': SPS, 'rolloff': ROLLOFF, 'span': SPAN,
        'sim_snr_db': args.snr if args.mode == 'sim' else '',
        'c': extra.get('c', ''), 'jpeg_quality': extra.get('jpeg_quality', ''),
        'payload_bytes': extra['payload_bytes'], 'num_data_bits': int(len(data_bits)),
        'frame_samples': meta['tx_len'], 'ber': round(ber, 6),
        'measured_snr_db': round(snr_meas, 2) if snr_meas is not None else '',
        'ber_theory_bpsk': (round(theoretical_ber(snr_meas), 6)
                            if snr_meas is not None else ''),
        'decoded_ok': out_img is not None if codec.produces_image else '',
        'psnr_db': round(quality, 2) if codec.produces_image else '',
    }
    save_run(record, gray if codec.produces_image else None, out_img)
    return record


def save_run(record, gray, out_img):
    """One folder per run + one row in the summary CSV, ready for the paper table."""
    res = os.path.join(PARENT, 'results')
    run = os.path.join(res, 'usrp_runs',
                       f'{record["timestamp"]}_{record["mode"]}_{record["scheme"]}')
    os.makedirs(run, exist_ok=True)
    if gray is not None:
        Image.fromarray(gray, 'L').save(os.path.join(run, 'tx_original.png'))
    if out_img is not None:
        Image.fromarray(out_img).save(os.path.join(run, 'rx_decoded.png'))
    with open(os.path.join(run, 'run.json'), 'w') as f:
        json.dump(record, f, indent=2)

    summary = os.path.join(res, 'usrp_trials.csv')
    new = not os.path.exists(summary)
    with open(summary, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(record))
        if new:
            w.writeheader()
        w.writerow(record)
    print(f'  saved {os.path.relpath(run, PARENT)}/')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['sim', 'hardware'], default='sim')
    p.add_argument('--scheme', choices=['pattern', 'jscc', 'jpeg', 'both', 'all'],
                   default='all', help="'all' = 0101 pattern first, then both codecs")
    p.add_argument('--image', default=None,
                   help='image file; default = sdr/test_image.png. A comma-separated '
                        'list runs each image through the same settings in one call, '
                        'e.g. --image test_image.png,test_image_b.png,test_image_c.png')
    p.add_argument('--c', default='4',
                   help='Deep-JSCC bottleneck width; a comma-separated list sweeps it '
                        'for the jscc scheme, e.g. --c 8,7,6,5,4')
    p.add_argument('--quality', type=int, default=QUALITY, help='JPEG quality')
    p.add_argument('--pattern_bits', type=int, default=16384,
                   help='length of the 0101 test sequence')
    p.add_argument('--snr', type=float, default=20.0, help='sim waveform SNR (dB)')
    p.add_argument('--freq', type=float, default=2.4e9)
    p.add_argument('--rate', type=float, default=1e6)
    p.add_argument('--tx_gain', default='20',
                   help='TX gain in dB; a comma-separated list sweeps it, '
                        'e.g. --tx_gain 0,5,10,15,20 (each value is a different link SNR)')
    p.add_argument('--rx_gain', type=float, default=30.0)
    p.add_argument('--tx_chan', type=int, default=0)
    p.add_argument('--rx_chan', type=int, default=0)
    args = p.parse_args()

    gains = [float(g) for g in str(args.tx_gain).split(',')]
    c_values = [int(c) for c in str(args.c).split(',')]
    images = [s.strip() for s in str(args.image).split(',')] if args.image else [None]
    base_schemes = {'both': ['jscc', 'jpeg'],
                    'all': ['pattern', 'jscc', 'jpeg']}.get(args.scheme, [args.scheme])

    # tune once and reuse, so every image/scheme/gain/c sees the same link
    args.tx_gain, args.c = gains[0], c_values[0]
    usrp = open_usrp(args) if args.mode == 'hardware' else None

    records = []
    for image in images:
        gray = load_gray(image)
        schemes = list(base_schemes)
        if 'jscc' in schemes and gray.shape != (96, 96):
            print(f'skipping jscc for {image or "default image"}: needs 96x96, '
                 f'got {gray.shape}')
            schemes = [s for s in schemes if s != 'jscc']
        if not schemes:
            continue
        if len(images) > 1:
            print(f'\n### image: {image or "default"} ###')

        for gain in gains:
            args.tx_gain = gain
            if usrp is not None and len(gains) > 1:
                usrp.set_tx_gain(gain, args.tx_chan)
                time.sleep(0.2)
                print(f'\n=== TX gain {gain} dB ===')
            for s in schemes:
                if s == 'jscc' and len(c_values) > 1:
                    for c in c_values:
                        args.c = c
                        print(f'  -- c={c} --')
                        records.append(run_scheme(s, gray, args, usrp))
                else:
                    args.c = c_values[0]
                    records.append(run_scheme(s, gray, args, usrp))

    if len(records) > 1:
        print('\n--- same link, same frame format, only the codec differs ---')
        print(f'  {"scheme":<26}{"TX gain":>8}{"SNR":>8}{"BER":>11}   result')
        for r in records:
            got = ('-' if r['decoded_ok'] == '' else
                   f'{r["psnr_db"]:.2f} dB' if r['decoded_ok'] else 'image lost')
            snr = f'{r["measured_snr_db"]:.1f}' if r['measured_snr_db'] != '' else '-'
            print(f'  {r["label"]:<26}{r["tx_gain_db"]:>8.0f}{snr:>8}'
                  f'{r["ber"]:>11.6f}   {got}')


if __name__ == '__main__':
    main()
