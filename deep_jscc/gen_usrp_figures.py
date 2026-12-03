"""Generate the real-USRP-hardware figures for the paper, from results/usrp_trials.csv
and the saved run images in results/usrp_runs/. Matches the chart style used by
gen_paper_results.py (colors, markers, dpi=150, spines removed).

Writes:
  results/usrp_gain_sweep.png        PSNR vs TX gain, JSCC vs JPEG (real hardware)
  results/usrp_bottleneck_hardware.png  PSNR vs c, real hardware vs simulation
  results/usrp_qualitative.png       original / JSCC / JPEG example (the boat run)
"""
import os, csv, json
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
COL_JSCC, COL_JPEG = '#2C3E50', '#B03A2E'

with open(os.path.join(RES, 'usrp_trials.csv'), newline='') as f:
    trials = list(csv.DictReader(f))
hw = [r for r in trials if r['mode'] == 'hardware']

# ── Fig: gain sweep aggregated over 10 test images (one per STL-10 class) ───────
USABLE_PSNR = 25.0
sweep10 = [r for r in hw if r['c'] in ('4', '') and r['scheme'] in ('jscc', 'jpeg')
          and r['timestamp'] > '20260904_150740']
gains = sorted({float(r['tx_gain_db']) for r in sweep10})

jscc_mean, jscc_std, jscc_ok, jpeg_mean, jpeg_n = [], [], [], [], []
jpeg_ok = []
for g in gains:
    j = [r for r in sweep10 if r['scheme'] == 'jscc' and float(r['tx_gain_db']) == g]
    p = [r for r in sweep10 if r['scheme'] == 'jpeg' and float(r['tx_gain_db']) == g]
    j_psnr = [float(r['psnr_db']) for r in j if r['decoded_ok'] == 'True']
    jscc_mean.append(np.mean(j_psnr)); jscc_std.append(np.std(j_psnr))
    jscc_ok.append(sum(1 for v in j_psnr if v >= USABLE_PSNR))
    p_psnr_ok = [float(r['psnr_db']) for r in p if r['decoded_ok'] == 'True'
                and float(r['psnr_db']) >= USABLE_PSNR]
    jpeg_mean.append(np.mean(p_psnr_ok) if p_psnr_ok else np.nan)
    jpeg_ok.append(len(p_psnr_ok)); jpeg_n.append(len(p))

# Single panel, same aspect as the paper's other figures (a two-row stacked
# version was tried first but made this figure far taller than any other in the
# paper, throwing off the two-column layout). Success-rate counts are already in
# Table IV as text, so they're kept here only as n/10 annotations on the curve.
fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.errorbar(gains, jscc_mean, yerr=jscc_std, color=COL_JSCC, marker='o', ms=6, lw=1.8,
           capsize=3, label='Deep JSCC c=4 (mean +/- std, n=10)')
ax.plot(gains, jpeg_mean, color=COL_JPEG, marker='x', ms=7, lw=1.8, ls='--',
       label='JPEG Q73 + BPSK (mean of usable decodes)')
for g, m, n in zip(gains, jpeg_mean, jpeg_ok):
    if not np.isnan(m):
        ax.annotate(f'{n}/10 usable', (g, m), textcoords='offset points', xytext=(0, 8),
                   fontsize=8, color=COL_JPEG, ha='center')
for g, jok in zip(gains, jscc_ok):
    ax.annotate(f'{jok}/10 usable', (g, jscc_mean[gains.index(g)]),
               textcoords='offset points', xytext=(0, -16), fontsize=8,
               color=COL_JSCC, ha='center')
ax.set_xlabel('TX gain (dB)'); ax.set_ylabel('PSNR (dB), usable decodes only')
ax.set_title('Real USRP B210, 10 images (one per STL-10 class): Deep JSCC vs JPEG+BPSK')
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=8, loc='lower right')
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(RES, 'usrp_gain_sweep.png'), dpi=150); plt.close(fig)
print('wrote usrp_gain_sweep.png')

# ── Fig: bottleneck sweep, real hardware vs simulation ──────────────────────────
c_rows = {int(float(r['c'])): r for r in hw if r['scheme'] == 'jscc' and r['c']
         and float(r['tx_gain_db']) == 20.0}
CS = sorted(c_rows, reverse=True)
same_image_sim = {8: 33.27, 7: 32.72, 6: 31.83, 5: 31.88, 4: 31.29}   # see gen_paper_csv.py
hw_psnr = [float(c_rows[c]['psnr_db']) for c in CS]
sim_psnr = [same_image_sim[c] for c in CS]

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(CS, sim_psnr, color='#7F8C8D', marker='s', ms=6, lw=1.6, ls=':', label='Simulation (same image)')
ax.plot(CS, hw_psnr, color=COL_JSCC, marker='o', ms=7, lw=1.8, label='Real USRP hardware')
ax.set_xlabel('bottleneck width c'); ax.set_ylabel('PSNR (dB)')
ax.set_title('Deep JSCC bottleneck sweep: real hardware vs simulation')
ax.invert_xaxis()
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=9)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(RES, 'usrp_bottleneck_hardware.png'), dpi=150); plt.close(fig)
print('wrote usrp_bottleneck_hardware.png')

# ── Fig: qualitative example (boat: original / JSCC / JPEG at gain 20) ──────────
jscc_dir = os.path.join(RES, 'usrp_runs', '20260904_143759_hardware_jscc')
jpeg_dir = os.path.join(RES, 'usrp_runs', '20260904_143800_hardware_jpeg')
orig = np.array(Image.open(os.path.join(jscc_dir, 'tx_original.png')))
jscc_img = np.array(Image.open(os.path.join(jscc_dir, 'rx_decoded.png')))
jpeg_img = np.array(Image.open(os.path.join(jpeg_dir, 'rx_decoded.png')))

fig, ax = plt.subplots(1, 3, figsize=(9.0, 3.2))
for a, im, title in zip(ax, [orig, jscc_img, jpeg_img],
                        ['Original', 'Deep JSCC (0 bit errors,\n32.20 dB)',
                         'JPEG (1 bit error /16,600,\n12.40 dB)']):
    a.imshow(im, cmap='gray'); a.set_title(title, fontsize=9); a.axis('off')
fig.suptitle('Real USRP B210 reception at TX gain 20 dB, same link', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(RES, 'usrp_qualitative.png'), dpi=150); plt.close(fig)
print('wrote usrp_qualitative.png')
