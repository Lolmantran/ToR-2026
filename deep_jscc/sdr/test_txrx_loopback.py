        """Simultaneous transmit + receive test on a single USRP B210 (cabled loopback).

Runs the transmitter and receiver in two threads of the SAME process, the way
UHD requires it (a USRP device cannot be shared across processes) -- this
follows the exact pattern used in Ettus' own
host/examples/python/benchmark_rate.py (the API calls here were copied from
that file, not from memory, so they match this UHD build).

TX sends one continuous, phase-continuous tone; RX captures samples at the
same time. Afterwards we FFT the received signal and look for that tone --
if the loopback cable is connected, you should see a clean spike at
+tone_hz from the centre frequency.

WIRING (cabled loopback -- set this up before running, no antennas):
    Channel 0 "TX/RX" port --[attenuator, 20-30 dB]--> Channel 1 "RX2" port
Using two channels (TX on 0, RX on 1) avoids any ambiguity about sharing one
physical port between TX and RX modes at the same time; the B210's two RF
chains are otherwise independent.

CAUTION: this actively transmits RF. Always use a cable + attenuator for
this test, never antennas, and never run it without the attenuator in place.

Usage:
    python3 sdr/test_txrx_loopback.py --freq 2.4e9 --rate 1e6 --duration 3 \
        --tx_gain 20 --rx_gain 30
"""
import argparse, threading, time
import numpy as np
import matplotlib
matplotlib.use('Agg')          # no display in WSL - save to file instead
import matplotlib.pyplot as plt
import uhd

INIT_DELAY = 0.1  # seconds; lets RX arm before TX starts (matches UHD's own examples)

p = argparse.ArgumentParser()
p.add_argument('--freq', type=float, default=2.4e9, help='centre frequency, Hz')
p.add_argument('--rate', type=float, default=1e6, help='sample rate, Hz')
p.add_argument('--duration', type=float, default=3.0, help='seconds to run TX+RX')
p.add_argument('--tone_hz', type=float, default=300e3, help='TX tone offset from centre freq')
p.add_argument('--tx_gain', type=float, default=20.0, help='TX gain, dB (start low)')
p.add_argument('--rx_gain', type=float, default=30.0, help='RX gain, dB')
p.add_argument('--tx_chan', type=int, default=0)
p.add_argument('--rx_chan', type=int, default=1)
p.add_argument('--out', default='sdr/txrx_loopback.png')
args = p.parse_args()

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
print(f'{args.freq/1e9:.3f} GHz centre, {args.rate/1e6:.1f} MS/s, '
      f'{args.duration:.1f} s, tone at +{args.tone_hz/1e3:.0f} kHz')
print('Make sure the cable + attenuator are connected -- starting in 1 second...')
time.sleep(1.0)

quit_event = threading.Event()
rx_chunks = []


def tx_worker():
    st_args = uhd.usrp.StreamArgs('fc32', 'sc16')
    st_args.channels = [args.tx_chan]
    tx_streamer = usrp.get_tx_stream(st_args)
    max_n = tx_streamer.get_max_num_samps()

    # One phase-continuous tone covering the whole run, precomputed so there
    # are no discontinuities (and hence no spectral leakage) between sends.
    n_total = int(args.rate * (args.duration + 1.0)) + max_n
    tone = 0.5 * np.exp(1j * 2 * np.pi * args.tone_hz * np.arange(n_total) / args.rate)
    tone = tone.astype(np.complex64)

    metadata = uhd.types.TXMetadata()
    metadata.time_spec = uhd.types.TimeSpec(usrp.get_time_now().get_real_secs() + INIT_DELAY)
    metadata.has_time_spec = True
    i = 0
    n_sent = 0
    while not quit_event.is_set():
        chunk = tone[i:i + max_n].reshape(1, -1)
        try:
            sent = tx_streamer.send(chunk, metadata)
        except RuntimeError as ex:
            print(f'\nTX ERROR after {n_sent} sends: {ex}')
            return
        if sent == 0:
            print('T', end='', flush=True)   # TX timeout - buffer not accepted
        n_sent += 1
        metadata.has_time_spec = False
        i = (i + max_n) % (n_total - max_n)
    print(f'\nTX thread sent {n_sent} packets ({n_sent * max_n} samples) before stopping.')
    metadata.end_of_burst = True
    tx_streamer.send(np.zeros((1, 0), dtype=np.complex64), metadata)


def rx_worker():
    st_args = uhd.usrp.StreamArgs('fc32', 'sc16')
    st_args.channels = [args.rx_chan]
    rx_streamer = usrp.get_rx_stream(st_args)
    max_n = rx_streamer.get_max_num_samps()
    recv_buffer = np.empty((1, max_n), dtype=np.complex64)

    stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    stream_cmd.stream_now = True
    rx_streamer.issue_stream_cmd(stream_cmd)

    metadata = uhd.types.RXMetadata()
    while not quit_event.is_set():
        n = rx_streamer.recv(recv_buffer, metadata)
        if metadata.error_code == uhd.types.RXMetadataErrorCode.overflow:
            print('O', end='', flush=True)
        elif metadata.error_code not in (uhd.types.RXMetadataErrorCode.none,
                                         uhd.types.RXMetadataErrorCode.overflow):
            print('\nRX error:', metadata.strerror())
        if n:
            rx_chunks.append(recv_buffer[0, :n].copy())
    rx_streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))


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

# ---- look for the tone in the received spectrum ----
# Analyse TWO windows: the tail (steady-state, well after TX started) and a
# window centred on the single loudest moment in the whole capture. If the
# received power isn't actually steady, the tail alone can miss everything.
loud_idx = int(np.argmax(np.abs(rx_buffer)))
half = 25000  # 25 ms either side at 1 MS/s
lo, hi = max(0, loud_idx - half), min(len(rx_buffer), loud_idx + half)
print(f'Loudest single sample at t={loud_idx/args.rate*1e3:.1f} ms '
      f'(|amp|={np.abs(rx_buffer[loud_idx]):.4f}); analysing +/-{half/args.rate*1e3:.0f} ms '
      f'around it as well as the tail.')

def analyse(seg, label):
    spectrum = np.fft.fftshift(np.fft.fft(seg))
    freqs = np.fft.fftshift(np.fft.fftfreq(len(seg), d=1 / args.rate))
    mag_db = 20 * np.log10(np.abs(spectrum) + 1e-12)
    dc_guard_hz = 10e3
    mask = np.abs(freqs) > dc_guard_hz
    ac_idx = np.where(mask)[0][np.argmax(mag_db[mask])]
    print(f'  [{label}] peak excl. DC: {freqs[ac_idx]/1e3:+.1f} kHz, {mag_db[ac_idx]:.1f} dB')
    return freqs, mag_db

analyse(rx_buffer[lo:hi], 'around loudest moment')

n_fft = min(len(rx_buffer), 1 << 20)
seg = rx_buffer[-n_fft:]                      # tail of the capture, well after TX started
freqs, mag_db = analyse(seg, 'tail')

dc_guard_hz = 10e3
mask = np.abs(freqs) > dc_guard_hz
ac_idx = np.where(mask)[0][np.argmax(mag_db[mask])]
peak_freq = freqs[ac_idx]  # used in the plot title below (tail-window peak, DC excluded)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
t_ms = np.arange(len(rx_buffer)) / args.rate * 1e3
ax[0].plot(t_ms, np.abs(rx_buffer), lw=0.4)
ax[0].set_xlabel('time (ms)'); ax[0].set_ylabel('|amplitude|')
ax[0].set_title('Received magnitude (whole capture)\n'
                '(should jump up once TX starts)')

ax[1].plot(freqs / 1e3, mag_db, lw=0.8)
ax[1].axvline(args.tone_hz / 1e3, color='r', ls='--', lw=1,
             label=f'expected tone (+{args.tone_hz/1e3:.0f} kHz)')
ax[1].set_xlabel('frequency offset from centre (kHz)'); ax[1].set_ylabel('magnitude (dB)')
ax[1].set_title('Received spectrum (tail of capture)'); ax[1].legend(fontsize=8)

fig.suptitle(f'TX/RX loopback: {args.freq/1e9:.3f} GHz centre, tone at '
            f'+{args.tone_hz/1e3:.0f} kHz  (peak excl. DC at '
            f'{peak_freq/1e3:+.1f} kHz)')
fig.tight_layout()
fig.savefig(args.out, dpi=130)
print('Saved plot to', args.out)
