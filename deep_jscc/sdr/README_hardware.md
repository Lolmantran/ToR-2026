# Running the image link on the USRP B210

## Wiring (do this before any `--mode hardware` run)

```
Channel 0 "TX/RX"  --[ attenuator, 20-30 dB ]-->  Channel 1 "RX2"
```

Cable and attenuator only, never antennas. `--mode hardware` actively transmits.

## Order to run things

| Step | Command | What it proves |
|---|---|---|
| 1 | `python3 sdr/test_receive.py` | the USRP streams samples at all |
| 2 | `python3 sdr/test_txrx_loopback.py` | TX and RX work at the same time, cable is good |
| 3 | `python3 sdr/usrp_image.py --mode sim --scheme all` | the DSP and both codecs work, no radio needed |
| 4 | `python3 sdr/usrp_image.py --mode hardware --scheme pattern` | BER on a plain 0101 sequence: the link itself |
| 5 | `python3 sdr/usrp_image.py --mode hardware --scheme all --tx_gain 0,5,10,15,20` | the real result for the paper |

Step 4 comes before step 5 on purpose: if the BER of a simple periodic sequence
is already bad, no image result means anything yet. `--scheme all` runs the
pattern first and then both codecs, so step 5 repeats step 4 at every gain.

## The image link

`sdr/usrp_image.py` sends bits over the radio: a plain 0101 test pattern, an
image through the Deep-JSCC encoder, or the same image through JPEG. Everything
except the codec — frame format, pulse shaping, radio settings, synchronisation,
measurement — is shared, so the comparison is over one identical link.

```bash
python3 sdr/usrp_image.py --mode hardware --scheme all \
    --freq 2.4e9 --rate 1e6 --tx_gain 0,5,10,15,20 --rx_gain 30
```

A comma-separated `--tx_gain` sweeps the transmit power, which is how you get
BER and PSNR as a function of the SNR the real link actually delivered, rather
than a single operating point. Each gain becomes one row per scheme in the CSV.

Useful flags: `--c 4` (Deep-JSCC bottleneck width), `--quality 73` (JPEG quality),
`--pattern_bits 16384` (length of the 0101 sequence), `--image path.png` (any
image for JPEG; Deep-JSCC needs 96x96), `--snr` (sim only).

## How the SNR is measured

The link SNR is not a setting, it is measured from the received symbols. BPSK
samples are +/-A plus noise, so the mean magnitude estimates the signal and the
spread about it estimates the noise. That number already contains the cable
loss, the attenuator, the amplifier noise figure and the ADC quantization, none
of which a simulated SNR setting knows about.

Each run also prints the BER an ideal uncoded BPSK receiver would achieve at the
measured SNR. If the two agree, the receiver is performing at the theoretical
limit and any image loss is the codec's doing, not a sync or sampling bug. In
simulation the two track closely (measured 0.001160 against a predicted 0.000982
at 9.8 dB), so a large gap on hardware is a real finding worth chasing.

`sdr/jpeg_bits.py` on its own prints and saves the raw `01010...` bitstream:

```bash
python3 sdr/jpeg_bits.py --save results/jpeg_bits.txt
```

## torch in WSL

UHD lives in WSL but torch is installed on Windows, so `--scheme jscc` and
`--scheme both` will fail in WSL until torch is installed there too (CPU only is
enough — the encoder runs in milliseconds):

```bash
pip3 install torch --index-url https://download.pytorch.org/whl/cpu
```

`--scheme jpeg` needs only numpy, scipy and Pillow, so it runs in WSL as is.

## Where the results go

Each run writes `results/usrp_runs/<timestamp>_<mode>_<scheme>/` containing
`tx_original.png`, `rx_decoded.png` and `run.json`, and appends one row to
`results/usrp_trials.csv` with the settings (frequency, sample rate, TX/RX gain,
channels, SPS/rolloff/span, bottleneck width or JPEG quality) alongside the
measurements (payload bytes, BER, whether the image decoded, PSNR, estimated
received SNR). That CSV is what the paper table is built from.
