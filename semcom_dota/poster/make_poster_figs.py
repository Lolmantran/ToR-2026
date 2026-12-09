"""Poster-sized figures (drawn at their printed size, so the fonts are readable on an A1 poster).

    python poster/make_poster_figs.py   ->  poster/figs/*.png
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results_paper')
OUT = os.path.join(HERE, 'figs')
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(RES, 'experiments.json')))
SNRS = R['snr']
plt.rcParams.update({'font.family': 'Arial', 'font.size': 20, 'axes.labelsize': 22, 'axes.titlesize': 22,
                     'legend.fontsize': 17, 'xtick.labelsize': 19, 'ytick.labelsize': 19, 'axes.linewidth': 1.2,
                     'lines.linewidth': 3.0, 'lines.markersize': 9, 'mathtext.fontset': 'dejavusans'})
ST = {'gdjscc_q2+': ('G-D-JSCC (proposed)', '#0E7C66', '-', 'o'),
      'djscc_awgn': ('Stage-1 model (AWGN only)', '#2471A3', '--', 's'),
      'jpeg_ideal': ('JPEG + genie-aided ideal code', '#7F8C8D', '-.', 'd'),
      'jpeg_ldpc': ('JPEG + LDPC + 16-QAM', '#C0392B', '-', '^')}


def series(ch, key, metric):
    if key.endswith('+'):
        return np.array(R[ch][key[:-1]][metric.replace('clean', 'jscc')])
    return np.array(R[ch][key][metric])


def tidy(ax):
    ax.grid(alpha=0.3, lw=0.8)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)


def panels(metric, ylabel, name, scale=1.0, clean=None, size=(13.6, 6.4)):
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True)
    for ax, ch, tag in zip(axes, ('rician', 'awgn'), ('(a) Rician fading, K = 0.1', '(b) AWGN (line of sight)')):
        for k, (lab, col, ls, mk) in ST.items():
            ax.plot(SNRS, scale * series(ch, k, metric), color=col, ls=ls, marker=mk, label=lab,
                    markerfacecolor='white' if ls == '--' else col, markeredgewidth=2)
        if clean is not None:
            ax.axhline(clean, color='k', lw=1.6, ls=':', label='No channel')
        ax.set_title(tag, pad=8); ax.set_xlabel('SNR (dB)'); ax.set_xticks(range(-12, 25, 6)); tidy(ax)
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3 if clean is not None else 2, frameon=False, bbox_to_anchor=(0.5, -0.01),
               columnspacing=1.2, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.5)
    fig.savefig(os.path.join(OUT, name), dpi=300)
    plt.close(fig)


panels('acc_clean', 'Recognition accuracy (%)', 'accuracy.png', 100, clean=100 * R['clean']['clean']['acc'])
panels('psnr', 'PSNR (dB)', 'psnr.png', size=(13.6, 5.8))

# example test images over the fading channel
ex = np.load(os.path.join(RES, 'examples.npz'))
rows = [0, 3, 4]
cols = [('Original\n', ex['clean'])] + [(f'Ours\n{s} dB', ex[f'rician|gdjscc_q2|{s}']) for s in (-6, 0, 6)] + \
       [(f'JPEG\n{s} dB', ex[f'rician|jpeg_ldpc|{s}']) for s in (6, 12)]
fig, axes = plt.subplots(len(rows), len(cols), figsize=(8.2, 4.7))
for c, (title, imgs) in enumerate(cols):
    for r, i in enumerate(rows):
        a = axes[r, c]; a.imshow(imgs[i], cmap='gray', vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([])
        if r == 0: a.set_title(title, fontsize=24, pad=4, linespacing=1.05)
fig.subplots_adjust(wspace=0.05, hspace=0.06, left=0.01, right=0.99, top=0.80, bottom=0.01)
fig.savefig(os.path.join(OUT, 'examples.png'), dpi=300)
# data per object image (bytes), horizontal bars
dv = json.load(open(os.path.join(ROOT, 'paper', 'data_volume.json')))['rows']
bars = [(r['scheme'].replace(' (proposed)', ' (ours)').replace(' [8]', '').replace(' (quality 75)', ''), r['bytes'],
         r['input']) for r in dv if not r['scheme'].startswith('Original')]
bars = sorted(bars, key=lambda b: b[1])
fig, ax = plt.subplots(figsize=(7.6, 4.4))
cols = ['#0E7C66' if 'ours' in n else '#AAB2BD' for n, _, _ in bars]
ax.barh([f'{n}\n({"grayscale" if i == "Gray" else "colour"})' for n, _, i in bars], [b for _, b, _ in bars], color=cols,
        height=0.62)
for k, (n, b, _) in enumerate(bars):
    ax.text(b + 40, k, f'{b:,.0f} B', va='center', fontsize=18, fontweight='bold' if 'ours' in n else 'normal')
ax.set_xlim(0, 3000); ax.invert_yaxis()
ax.set_xlabel('Bytes per 96 × 96 object image', fontsize=17)
ax.tick_params(axis='y', labelsize=16, length=0); ax.tick_params(axis='x', labelsize=15)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.grid(axis='x', alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'data_volume.png'), dpi=300)
print('poster figures written to', OUT)
