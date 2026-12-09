import uhd
import numpy as np
usrp = uhd.usrp.MultiUSRP()
samples = 0.5 * np.exp(1j * 2 * np.pi * 300000 * np.arange(10000) / 1e6) # 300 kHz tone
duration = 10 # seconds
center_freq = 2.4e9
sample_rate = 1e6
gain = 5 # [dB] start low then work your way up
print(f'Transmitting 300 kHz tone at {center_freq/1e9:.3f} GHz for {duration}s '
      f'(watch for U = underflow while it runs)...')
usrp.send_waveform(samples, duration, center_freq, sample_rate, [0], gain)
print('Done transmitting.')