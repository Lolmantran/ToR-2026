import uhd
import numpy as np
usrp = uhd.usrp.MultiUSRP()
num_samps = 10000
center_freq = 2.4e9
sample_rate = 1e6
gain = 50 # [dB] start low then work your way up
print(f'Receiving {num_samps} samples at {center_freq/1e9:.3f} GHz...')
samples = usrp.recv_num_samps(num_samps, center_freq, sample_rate, [0], gain)
print('Done receiving.')
print('First 10 samples:', samples[0][:10])
print('Mean power:', np.mean(np.abs(samples[0]) ** 2))
