# import uhd
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


RRC_FILE = Path(__file__).resolve().parent / 'RRC_coefficients.txt'
RRC_FILTER = np.loadtxt(RRC_FILE, dtype=np.float64)


def pulse_shaping(symbol_sequence):
    sps = 50
    sym_seq_zero_inserted = np.zeros(
        symbol_sequence.size * sps, dtype=np.complex128
    )
    sym_seq_zero_inserted[::sps] = symbol_sequence
    pulse_shaped = np.convolve(sym_seq_zero_inserted, RRC_FILTER, mode="same")
    return pulse_shaped.astype(np.complex64)

BIT_FILE = Path(__file__).resolve().parent / 'results' / 'jpeg_bits.txt'
bit_text = BIT_FILE.read_text(encoding='ascii').strip()
if not bit_text or set(bit_text) - {'0', '1'}:
    raise ValueError(f'{BIT_FILE} must contain one continuous 0/1 bitstream')

tx_signal = np.frombuffer(bit_text.encode('ascii'), dtype=np.uint8) - ord('0')

import commpy.modulation as mod
qam = mod.QAMModem(4)
modulated_symbols = qam.modulate(tx_signal) / 2 ** (1 / 2)
tx_waveform = pulse_shaping(modulated_symbols)
tx_waveform = tx_waveform.astype(dtype=np.complex64)
print(tx_waveform.dtype)
tx_waveform_real = tx_waveform.real
tx_waveform_imag = tx_waveform.imag
_, ax = plt.subplots(nrows=2, ncols=1, figsize=(16, 6))
plt.suptitle("received signal on passband")
ax[0].plot(tx_waveform_real, ".-")
ax[0].grid()
ax[1].plot(tx_waveform_imag, ".-")
ax[1].grid()
plt.show()
#     # ------------------------------------------------------------
#     # Start TX first
#     # ------------------------------------------------------------
# tx_thread = threading.Thread(
#     target=usrp_transmitter,
#     args=(
#         usrp,
#         sig,
#         stop_event,
#         tx_start_time,
#     ),
#     daemon=True,
# )

# tx_thread.start()

# # ------------------------------------------------------------
# # Start RX continuous reception
# # ------------------------------------------------------------
# rx_thread = threading.Thread(
#     target=usrp_receiver,
#     args=(
#         usrp,
#         stop_event,
#         first_sample_ready_event,
#         rx_status,
#         rx_status_lock,
#         str(RX_SAMPLES_FILE),
#     ),
#     daemon=True,
# )

# rx_thread.start()
# tx_thread.join()
# rx_thread.join()
# # saved data to hard disk in npy format
# # load npy file to an variable to plot it
