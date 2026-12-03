
import argparse, threading, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')          # no display in WSL - save to file instead
import matplotlib.pyplot as plt
from scipy.signal import correlate
import commpy.modulation as mod
import uhd

HERE = Path(__file__).resolve().parent
INIT_DELAY = 0.1   # seconds; lets RX arm before TX starts (matches UHD's own examples)
GUARD = 20000      # zero samples between repeats of the waveform

# ---- build the waveform: JPEG bits -> QAM-4 -> RRC pulse shaping ----------------
# Identical to sdr/txrx_usrp.py's pulse_shaping(), just moved above the args so it
# can be reused to build the TX loop buffer below.
RRC_FILTER = np.loadtxt(HERE / 'RRC_coefficients.txt', dtype=np.float64)
SPS = 50

def pulse_shaping(symbol_sequence):
    sym_seq_zero_inserted = np.zeros(symbol_sequence.size * SPS, dtype=np.complex128)
    sym_seq_zero_inserted[::SPS] = symbol_sequence
    pulse_shaped = np.convolve(sym_seq_zero_inserted, RRC_FILTER, mode='same')
    return pulse_shaped.astype(np.complex64)


p = argparse.ArgumentParser()
p.add_argument('--bits', default=str(HERE.parent / 'results' / 'jpeg_bits.txt'),
               help='path to a 0/1 bitstream text file (see sdr/jpeg_bits.py)')
p.add_argument('--freq', type=float, default=2.4e9, help='centre frequency, Hz')
p.add_argument('--rate', type=float, default=1e6, help='sample rate, Hz')
p.add_argument('--duration', type=float, default=3.0, help='seconds to run TX+RX')
p.add_argument('--tx_gain', type=float, default=20.0, help='TX gain, dB (start low)')
p.add_argument('--rx_gain', type=float, default=30.0, help='RX gain, dB')
p.add_argument('--tx_chan', type=int, default=0)
p.add_argument('--rx_chan', type=int, default=0)
p.add_argument('--out', default=str(HERE / 'txrx_image.png'))
args = p.parse_args()

bit_text = Path(args.bits).read_text(encoding='ascii').strip()
if not bit_text or set(bit_text) - {'0', '1'}:
    raise ValueError(f'{args.bits} must contain one continuous 0/1 bitstream')
tx_bits = np.frombuffer(bit_text.encode('ascii'), dtype=np.uint8) - ord('0')

qam = mod.QAMModem(4)
tx_symbols = qam.modulate(tx_bits) / 2 ** (1 / 2)
tx_waveform = pulse_shaping(tx_symbols).astype(np.complex64)
print(f'{args.bits}: {len(tx_bits):,} bits -> {len(tx_symbols):,} QAM-4 symbols '
      f'-> {len(tx_waveform):,} pulse-shaped samples')

usrp = uhd.usrp.MultiUSRP()

# ---- one-time setup on the shared usrp object, done BEFORE starting any threads ----
usrp.set_tx_rate(args.rate, args.tx_chan)
usrp.set_rx_rate(args.rate, args.rx_chan)
usrp.set_tx_freq(uhd.types.TuneRequest(args.freq), args.tx_chan)
usrp.set_rx_freq(uhd.types.TuneRequest(args.freq), args.rx_chan)
usrp.set_tx_gain(args.tx_gain, args.tx_chan)
usrp.set_rx_gain(args.rx_gain, args.rx_chan)
usrp.set_tx_antenna('TX/RX', args.tx_chan)
usrp.set_rx_antenna('RX2', args.rx_chan)
usrp.set_time_now(uhd.types.TimeSpec(0.0))
time.sleep(0.5)  # let the LOs settle after tuning

print(f'TX ch{args.tx_chan} "TX/RX"  ->  RX ch{args.rx_chan} "RX2"')
print(f'{args.freq/1e9:.3f} GHz centre, {args.rate/1e6:.1f} MS/s, {args.duration:.1f} s')
print('Make sure the cable + attenuator are connected -- starting in 1 second...')
time.sleep(1.0)

quit_event = threading.Event()
rx_chunks = []


def tx_worker():
    st_args = uhd.usrp.StreamArgs('fc32', 'sc16')
    st_args.channels = [args.tx_chan]
    tx_streamer = usrp.get_tx_stream(st_args)
    max_n = tx_streamer.get_max_num_samps()

    # Repeat [waveform + silence] back to back for the whole run, so RX has many
    # chances to catch a full copy no matter when it starts capturing.
    cycle = np.concatenate([tx_waveform, np.zeros(GUARD, dtype=np.complex64)])
    reps = int(np.ceil(args.rate * (args.duration + 1.0) / len(cycle))) + 1
    buf = np.tile(cycle, reps)

    metadata = uhd.types.TXMetadata()
    metadata.time_spec = uhd.types.TimeSpec(usrp.get_time_now().get_real_secs() + INIT_DELAY)
    metadata.has_time_spec = True
    i = 0
    n_sent = 0
    while not quit_event.is_set():
        chunk = buf[i:i + max_n].reshape(1, -1)
        try:
            sent = tx_streamer.send(chunk, metadata)
        except RuntimeError as ex:
            print(f'\nTX ERROR after {n_sent} sends: {ex}')
            return
        if sent == 0:
            print('T', end='', flush=True)   # TX timeout - buffer not accepted
        n_sent += 1
        metadata.has_time_spec = False
        i = (i + max_n) % (len(buf) - max_n)
    print(f'\nTX thread sent {n_sent} packets ({n_sent * max_n} samples) before stopping.')
    metadata.end_of_burst = True
    tx_streamer.send(np.zeros((1, 0), dtype=np.complex64), metadata)


def rx_worker():
    # Same convenience call that lit the RX LED for you, parameterized by args
    # instead of hardcoded. It blocks until it has captured n_samps, so it
    # doesn't need quit_event -- it naturally finishes around when TX does.
    n_samps = int(args.rate * (args.duration + 1.0))
    result = usrp.recv_num_samps(n_samps * 2, args.freq, args.rate, [args.rx_chan], args.rx_gain)
    rx_chunks.append(result[0])


rx_thread = threading.Thread(target=rx_worker)
tx_thread = threading.Thread(target=tx_worker)
rx_thread.start()
time.sleep(0.1)          # make sure RX is armed before TX starts
tx_thread.start()

time.sleep(args.duration)
quit_event.set()
tx_thread.join()
rx_thread.join()
print('\nBoth threads finished.')

rx_buffer = np.concatenate(rx_chunks) if rx_chunks else np.zeros(0, dtype=np.complex64)
print(f'Captured {len(rx_buffer)} RX samples total.')
if len(rx_buffer) == 0:
    raise SystemExit('No RX samples captured - check wiring/permissions and try again.')

# ---- look for the known waveform in the capture (cross-correlation, not a tone) ----
corr_mag = np.abs(correlate(rx_buffer, tx_waveform.astype(complex), mode='valid'))
peak_idx = int(np.argmax(corr_mag))
peak = corr_mag[peak_idx]
floor = float(np.median(corr_mag))
ratio = peak / floor if floor > 0 else 0.0
print(f'Correlation peak at t={peak_idx/args.rate*1e3:.1f} ms, '
      f'{ratio:.1f}x the typical (noise-floor) level.')
print('Waveform detected in the received signal.' if ratio > 5
      else 'No clear peak -- waveform not confidently detected.')

# ---- save the raw capture so decode_image.py can work on it without new hardware runs ----
capture_out = str(HERE / 'last_capture.npz')
np.savez(capture_out, rx_buffer=rx_buffer, tx_waveform=tx_waveform, tx_bits=tx_bits,
        peak_idx=peak_idx, sps=SPS, rate=args.rate, bits_file=args.bits)
print('Saved raw capture to', capture_out)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
t_ms = np.arange(len(rx_buffer)) / args.rate * 1e3
ax[0].plot(t_ms, np.abs(rx_buffer), lw=0.4)
ax[0].set_xlabel('time (ms)'); ax[0].set_ylabel('|amplitude|')
ax[0].set_title('Received magnitude (whole capture)')

t_corr_ms = np.arange(len(corr_mag)) / args.rate * 1e3
ax[1].plot(t_corr_ms, corr_mag, lw=0.6)
ax[1].axvline(peak_idx / args.rate * 1e3, color='r', ls='--',
             label=f'peak at {peak_idx/args.rate*1e3:.1f} ms')
ax[1].set_xlabel('time (ms)'); ax[1].set_ylabel('|correlation|')
ax[1].set_title('Cross-correlation against the known waveform'); ax[1].legend(fontsize=8)

fig.suptitle(f'TX/RX image test: {args.freq/1e9:.3f} GHz centre, '
            f'{len(tx_bits):,} bits (correlation peak {ratio:.1f}x noise floor)')
fig.tight_layout()
fig.savefig(args.out, dpi=130)
print('Saved plot to', args.out)
# ---- I/Q view of the received waveform itself, zoomed to where it actually is ----
# Plotting all of rx_buffer would be millions of points (unreadable, slow); show a
# window around the correlation peak instead, where the real signal sits.
half = 4000
lo = max(0, peak_idx - half)
hi = min(len(rx_buffer), peak_idx + half)
seg = rx_buffer[lo:hi]

_, ax = plt.subplots(nrows=2, ncols=1, figsize=(16, 6))
plt.suptitle(f"received signal on passband (samples {lo:,}-{hi:,}, around the detected peak)")
ax[0].plot(seg.real, ".-", ms=2)
ax[0].set_ylabel('I'); ax[0].grid()
ax[1].plot(seg.imag, ".-", ms=2)
ax[1].set_ylabel('Q'); ax[1].set_xlabel('sample (relative to window start)'); ax[1].grid()
iq_out = str(HERE / 'txrx_image_iq.png')
plt.savefig(iq_out, dpi=130)
print('Saved I/Q plot to', iq_out)

# ---- interactive TX-vs-RX overlay, freely zoomable in a browser (no WSL display needed) ----
# rx_buffer[peak_idx : peak_idx+len(tx_waveform)] is where the correlation says the
# frame is, so overlaying it on tx_waveform directly answers "does RX look like TX?"
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rx_aligned = rx_buffer[peak_idx: peak_idx + len(tx_waveform)]
    n = min(len(rx_aligned), len(tx_waveform))
    x = np.arange(n)

    fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         subplot_titles=('I (real)', 'Q (imag)'))
    fig2.add_trace(go.Scattergl(x=x, y=tx_waveform[:n].real, name='TX', line=dict(width=1)),
                  row=1, col=1)
    fig2.add_trace(go.Scattergl(x=x, y=rx_aligned[:n].real * 10, name='RX (aligned)',
                                line=dict(width=1)), row=1, col=1)
    fig2.add_trace(go.Scattergl(x=x, y=tx_waveform[:n].imag, name='TX', line=dict(width=1),
                                showlegend=False), row=2, col=1)
    fig2.add_trace(go.Scattergl(x=x, y=rx_aligned[:n].imag, name='RX (aligned)',
                                line=dict(width=1), showlegend=False), row=2, col=1)
    fig2.update_xaxes(title_text='sample (within the detected frame)', row=2, col=1)
    fig2.update_xaxes(rangeslider=dict(visible=True), row=2, col=1)
    fig2.update_layout(title='TX vs RX (aligned at the correlation peak) -- '
                             'drag to zoom, double-click to reset', height=700)
    html_out = str(HERE / 'txrx_image_interactive.html')
    fig2.write_html(html_out)
    print(f'Saved interactive plot to {html_out} -- open it in your Windows browser '
          f'(same path under D:\\...\\sdr\\).')
except ImportError:
    print('plotly not installed -- run: pip3 install --break-system-packages plotly')
print('Saved I/Q plot to', iq_out)