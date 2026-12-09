"""Export the numbers behind every paper figure/table as CSV files in
results/csv/, so the charts can be re-plotted later in the supervisor's style.
"""
import os, json, csv

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
CSV = os.path.join(RES, 'csv')
os.makedirs(CSV, exist_ok=True)

GR = json.load(open(os.path.join(RES, 'gray_results.json')))       # sweep + jpeg
QT = json.load(open(os.path.join(RES, 'gray_quant.json')))         # quantization
SNRS = GR['snrs']
CS = [8, 7, 6, 5, 4]
K = {c: c * 576 for c in CS}


def write(name, header, rows):
    p = os.path.join(CSV, name)
    with open(p, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print('wrote', os.path.relpath(p, HERE))


# Fig 2 / Fig 4 : PSNR vs SNR for the five widths (+ JPEG+BPSK baseline)
rows = []
for i, s in enumerate(SNRS):
    rows.append([s] + [round(GR['jscc_sweep'][str(c)][i], 3) for c in CS]
                + [round(GR['jpeg_bpsk_curve'][i], 3)])
write('fig_psnr_vs_snr.csv',
      ['snr_db', 'c8_psnr', 'c7_psnr', 'c6_psnr', 'c5_psnr', 'c4_psnr', 'jpeg_bpsk_psnr'],
      rows)

# Table I : bottleneck sweep (data size + PSNR at SNR 19)
i19 = SNRS.index(19)
rows = []
for c in CS:
    saved = round(100 * (1 - K[c] / K[8]), 1)
    rows.append([c, K[c], round(c / 48, 5), saved,
                 round(GR['jscc_sweep'][str(c)][i19], 2)])
write('table_bottleneck_sweep.csv',
      ['c', 'k_symbols', 'k_over_n_rgb', 'data_saved_pct', 'psnr_at_snr19'], rows)

# Data size (symbols + bytes at 7-bit)
rows = []
for c in CS:
    rows.append([c, K[c], int(K[c] * 7 / 8), round(c / 48, 5),
                 round(100 * (1 - K[c] / K[8]), 1)])
write('data_size.csv',
      ['c', 'k_symbols', 'bytes_7bit', 'k_over_n_rgb', 'data_saved_vs_c8_pct'], rows)

# Fig 3 / Table II : quantization bit-depth sweep for c=4
base = next(d['psnr_base'] for d in QT['per_c'] if d['c'] == 4)
rows = []
for d in QT['bitsweep_c4']:
    rows.append([d['bits'], int(d['bytes']), round(d['psnr'], 2),
                 round(base - d['psnr'], 2)])
write('table_quantization_c4.csv',
      ['bits_per_symbol', 'bytes_per_image', 'psnr_db', 'loss_vs_unquantized_db'], rows)

# Per-c quantization summary (base vs 7-bit)
rows = []
for d in QT['per_c']:
    rows.append([d['c'], int(d['k']), int(d['bytes7']),
                 round(d['psnr_base'], 2), round(d['psnr_q7'], 2)])
write('quantization_per_c.csv',
      ['c', 'k_symbols', 'bytes_7bit', 'psnr_no_quant', 'psnr_7bit'], rows)

# Fig 1 : training curves (val PSNR per epoch, one column per width)
hist = {}
maxlen = 0
for c in CS:
    h = json.load(open(os.path.join(HERE, f'train_v2gray_c{c}_demo_history.json')))
    hist[c] = h['val_psnr']
    maxlen = max(maxlen, len(hist[c]))
rows = []
for e in range(maxlen):
    row = [e + 1]
    for c in CS:
        row.append(round(hist[c][e], 3) if e < len(hist[c]) else '')
    rows.append(row)
write('fig_training_curves.csv',
      ['epoch', 'c8_val_psnr', 'c7_val_psnr', 'c6_val_psnr', 'c5_val_psnr', 'c4_val_psnr'],
      rows)

# Comparison with the original paper
rows = [
    ['Dataset', 'CIFAR-10, 32x32 RGB', 'STL-10, 96x96 grayscale'],
    ['Source size (values/image)', '3072', '9216'],
    ['Architecture', '5 conv enc / 5 deconv dec, PReLU', 'same + 1->3 grayscale adapter'],
    ['Channel', 'AWGN and Rayleigh', 'AWGN'],
    ['Bandwidth ratios k/n', '1/6, 1/12', '1/6 (c=8) to 1/12 (c=4)'],
    ['SNR_train (dB)', '1,4,7,13,19', '19'],
    ['Optimizer', 'Adam lr 1e-3->1e-4@500k, batch 64', 'Adam lr 1e-3+warmup, no wd, batch 64'],
    ['PSNR @ k/n=1/6, SNR19 (dB)', '~33 (CIFAR colour)', '32.32 (gray) / 30.25 (colour)'],
    ['PSNR @ k/n=1/12, SNR19 (dB)', '~30 (CIFAR colour)', '30.16 (gray, c=4)'],
    ['New in this work', '-', 'grayscale variant; bottleneck data-size study; SDR + colour recovery'],
]
write('comparison_with_original.csv', ['aspect', 'original_2019', 'this_work'], rows)

# Real USRP B210 hardware sweep: JSCC vs JPEG at the same TX gain (same physical
# link, same frame format -- only the codec differs). Pivoted from the long-format
# results/usrp_trials.csv (one row per scheme+gain) into one row per gain so the
# comparison reads directly as a table.
trials_path = os.path.join(RES, 'usrp_trials.csv')
if os.path.exists(trials_path):
    with open(trials_path, newline='') as f:
        trials = [r for r in csv.DictReader(f) if r['mode'] == 'hardware']
    by_gain = {}
    for r in trials:
        by_gain.setdefault(float(r['tx_gain_db']), {})[r['scheme']] = r
    rows = []
    for gain in sorted(by_gain):
        d = by_gain[gain]
        j, p = d.get('jscc'), d.get('jpeg')
        jscc_psnr = round(float(j['psnr_db']), 2) if j and j['psnr_db'] else ''
        jpeg_out = (round(float(p['psnr_db']), 2) if p and p['decoded_ok'] == 'True'
                   else 'image lost' if p else '')
        rows.append([
            gain,
            round(float(j['measured_snr_db']), 1) if j and j['measured_snr_db'] else '',
            f"{float(j['ber']):.6f}" if j else '', jscc_psnr,
            round(float(p['measured_snr_db']), 1) if p and p['measured_snr_db'] else '',
            f"{float(p['ber']):.6f}" if p else '', jpeg_out,
        ])
    write('table_usrp_hardware.csv',
          ['tx_gain_db', 'jscc_snr_db', 'jscc_ber', 'jscc_psnr_db',
           'jpeg_snr_db', 'jpeg_ber', 'jpeg_result'], rows)

    # Aggregate gain sweep across all 10 test images (one image per STL-10 class),
    # gains 10-30 dB: mean/std PSNR and a unified 'usable image' success count
    # (PSNR >= 25 dB) for each codec at each gain. This supersedes the single-
    # image sweep above with a real n=10 statistic per point.
    USABLE_PSNR = 25.0
    sweep10 = [r for r in trials if r['c'] in ('4', '') and r['scheme'] in ('jscc', 'jpeg')
              and r['timestamp'] > '20260904_150740']
    gains10 = sorted({float(r['tx_gain_db']) for r in sweep10})
    if sweep10:
        import statistics
        rows = []
        for g in gains10:
            j = [r for r in sweep10 if r['scheme'] == 'jscc' and float(r['tx_gain_db']) == g]
            p = [r for r in sweep10 if r['scheme'] == 'jpeg' and float(r['tx_gain_db']) == g]
            j_psnr = [float(r['psnr_db']) for r in j if r['decoded_ok'] == 'True']
            j_ok = sum(1 for v in j_psnr if v >= USABLE_PSNR)
            p_psnr_ok = [float(r['psnr_db']) for r in p if r['decoded_ok'] == 'True'
                        and float(r['psnr_db']) >= USABLE_PSNR]
            rows.append([
                int(g), len(j), round(statistics.mean(j_psnr), 2),
                round(statistics.pstdev(j_psnr), 2), j_ok,
                len(p), round(statistics.mean(p_psnr_ok), 2) if p_psnr_ok else '',
                len(p_psnr_ok),
            ])
        write('table_usrp_hardware_aggregate.csv',
              ['tx_gain_db', 'jscc_n', 'jscc_mean_psnr_db', 'jscc_std_psnr_db',
               'jscc_usable_count', 'jpeg_n', 'jpeg_mean_psnr_db_when_usable',
               'jpeg_usable_count'], rows)

    # Bottleneck-width (c) sweep on real hardware, vs. the matching simulation
    # number at SNR=19 (same source table_bottleneck_sweep.csv already uses) --
    # keyed by c, not gain, since several c values share one gain in this sweep.
    by_c = {}
    for r in trials:
        if r['scheme'] == 'jscc' and r['c']:
            by_c.setdefault(int(float(r['c'])), []).append(r)
    # Same-image simulation PSNR at SNR=19 (sdr/usrp_image.py --mode sim uses the
    # same default test image the hardware runs used), for a fair like-for-like
    # comparison -- GR['jscc_sweep'] is a dataset-wide average over many images,
    # not this specific one, so it isn't quite apples-to-apples with a single
    # real-hardware image. From `usrp_image.py --mode sim --scheme jscc --c
    # 8,7,6,5,4 --snr 19` (deterministic: at this SNR uncoded BPSK BER rounds to
    # 0, so the JSCC decode quality doesn't depend on the random noise draw).
    same_image_sim_psnr = {8: 33.27, 7: 32.72, 6: 31.83, 5: 31.88, 4: 31.29}
    if by_c:
        rows = []
        for c in sorted(by_c, reverse=True):
            r = by_c[c][-1]                       # most recent run at this c
            sim_psnr = round(GR['jscc_sweep'][str(c)][i19], 2) if str(c) in GR['jscc_sweep'] else ''
            rows.append([c, round(float(r['tx_gain_db']), 0),
                        round(float(r['measured_snr_db']), 1) if r['measured_snr_db'] else '',
                        f"{float(r['ber']):.6f}", round(float(r['psnr_db']), 2),
                        same_image_sim_psnr.get(c, ''), sim_psnr])
        write('table_bottleneck_hardware.csv',
              ['c', 'tx_gain_db', 'measured_snr_db', 'ber', 'hw_psnr_db',
               'same_image_sim_psnr', 'dataset_avg_sim_psnr_at_snr19'],
              rows)

    # Multi-image hardware comparison at gain 20 (near/below the JPEG threshold)
    # and gain 25 (above it): 4 different real images, JSCC vs JPEG, same link.
    # Shows the JPEG failure isn't one unlucky image, that even its one
    # "successful" gain-20 decode was badly corrupted, and that the same images
    # cross over to a clean JPEG decode once gain is high enough. usrp_trials.csv
    # doesn't record which --image a run used, so runs are paired by time
    # proximity (jscc immediately followed by jpeg = the same --image call) and
    # labeled from this session's known run order.
    image_by_timestamp = {'20260904_142515': ('plane', 20), '20260904_142517': ('plane', 25),
                          '20260904_143751': ('plane_b', 20),
                          '20260904_143759': ('boat', 20), '20260904_144228': ('boat', 25),
                          '20260904_143808': ('cat', 20), '20260904_144237': ('cat', 25)}
    both_gains = [r for r in trials if r['tx_gain_db'] in ('20.0', '25.0') and r['c'] in ('4', '')]
    pairs, pending_jscc = [], None
    for r in sorted(both_gains, key=lambda r: r['timestamp']):
        if r['scheme'] == 'jscc':
            pending_jscc = r
        elif r['scheme'] == 'jpeg' and pending_jscc is not None:
            pairs.append((pending_jscc, r))
            pending_jscc = None
    by_image = {}
    for j, p in pairs:
        name, gain = image_by_timestamp.get(j['timestamp'], (j['timestamp'], int(float(j['tx_gain_db']))))
        jpeg_out = round(float(p['psnr_db']), 2) if p['decoded_ok'] == 'True' else 'image lost'
        by_image.setdefault(name, {})[gain] = (round(float(j['psnr_db']), 2), jpeg_out)
    if by_image:
        rows = []
        for name in ['plane', 'plane_b', 'boat', 'cat']:
            if name not in by_image:
                continue
            g20 = by_image[name].get(20, ('', ''))
            g25 = by_image[name].get(25, ('', 'not tested'))
            rows.append([name, g20[0], g20[1], g25[1]])
        write('table_multi_image_hardware.csv',
              ['image', 'jscc_psnr_db', 'jpeg_result_gain20', 'jpeg_result_gain25'], rows)
else:
    print('skipped table_usrp_hardware.csv: no results/usrp_trials.csv yet')

print('\\nAll CSVs written to', os.path.relpath(CSV, HERE))
