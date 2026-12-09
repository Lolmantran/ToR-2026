"""Single-column (3.5 in) IEEE figures for the paper, from results_paper/.

    python paper/make_ieee_figures.py      ->  paper/figs/fig*.png (600 dpi)
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results_paper')
OUT = os.path.join(HERE, 'figs')
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(RES, 'experiments.json')))
SNRS = R['snr']
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8, 'axes.labelsize': 8,
                     'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'lines.markersize': 3.5,
                     'mathtext.fontset': 'stix'})
W = 3.5
ST = {  # key: (label, colour, line style, marker)
    'gdjscc_q2+': ('G-D-JSCC (proposed, 16-QAM latent)', '#0E7C66', '-', 'o'),
    'djscc_rician+': ('G-D-JSCC with unquantized latent', '#16A085', '--', 'o'),
    'gdjscc_q2': ('G-D-JSCC (proposed, 16-QAM latent)', '#0E7C66', '-', 'o'),
    'djscc_rician': ('G-D-JSCC with unquantized latent', '#16A085', '--', 'o'),
    'djscc_awgn': ('Stage-1 model (AWGN only), no adaptation', '#2471A3', '--', 's'),
    'jpeg_ideal': ('JPEG + genie-aided ideal code', '#7F8C8D', '-.', 'd'),
    'jpeg_ldpc': ('JPEG + LDPC (1/2) + 16-QAM', '#C0392B', '-', '^'),
}


def series(ch, key, metric):
    if key.endswith('+'):
        return np.array(R[ch][key[:-1]][metric.replace('clean', 'jscc')])
    return np.array(R[ch][key][metric])


def tidy(ax):
    ax.grid(alpha=0.3, lw=0.4)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.tick_params(width=0.6, length=2.5)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


PSNR_LABEL = {'djscc_awgn': ('Stage-1 model (AWGN only)', '--', 's')}


def two_panel(metric, ylabel, name, keys, scale=1.0, clean=None, relabel=None):
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.25), sharex=True)
    for ax, ch, tag in zip(axes, ('rician', 'awgn'), ('(a) Rician fading, $K$ = 0.1', '(b) AWGN (line-of-sight limit)')):
        for k in keys:
            lab, col, ls, mk = ST[k]
            if relabel and k in relabel:
                lab, ls, mk = relabel[k]
            ax.plot(SNRS, scale * series(ch, k, metric), color=col, ls=ls, marker=mk, label=lab,
                    markerfacecolor='white' if ls == '--' else col, markeredgewidth=0.8)
        if clean is not None:
            ax.axhline(clean, color='k', lw=0.7, ls=':', label='No channel (clean images)')
        tidy(ax)
        ax.text(0.98, 0.05, tag, transform=ax.transAxes, va='bottom', ha='right', fontsize=7.5)
    axes[1].set_xlabel('SNR (dB)'); fig.supylabel(ylabel, fontsize=8, x=0.01)
    axes[1].set_xticks(range(-12, 25, 6))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=1, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.035 + 0.03 * len(l), 1, 1), h_pad=0.6)
    save(fig, name)


two_panel('acc_clean', 'Recognition accuracy (%)', 'fig_accuracy.png',
          ['gdjscc_q2+', 'djscc_rician+', 'djscc_awgn', 'jpeg_ideal', 'jpeg_ldpc'], 100,
          clean=100 * R['clean']['clean']['acc'])
two_panel('psnr', 'PSNR (dB)', 'fig_psnr.png', ['gdjscc_q2', 'djscc_rician', 'djscc_awgn', 'jpeg_ideal', 'jpeg_ldpc'],
          relabel=PSNR_LABEL)

def wide_two_panel(metric, ylabel, name, keys, scale=1.0, clean=None, relabel=None):
    """Two-column (7 in) version: panels (a) and (b) side by side, legend underneath."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, ch, tag in zip(axes, ('rician', 'awgn'), ('(a) Rician fading, $K$ = 0.1', '(b) AWGN (line-of-sight limit)')):
        for k in keys:
            lab, col, ls, mk = ST[k]
            if relabel and k in relabel:
                lab, ls, mk = relabel[k]
            ax.plot(SNRS, scale * series(ch, k, metric), color=col, ls=ls, marker=mk, label=lab,
                    markerfacecolor='white' if ls == '--' else col, markeredgewidth=0.8)
        if clean is not None:
            ax.axhline(clean, color='k', lw=0.7, ls=':', label='No channel (clean images)')
        tidy(ax); ax.set_xlabel('SNR (dB)'); ax.set_xticks(range(-12, 25, 6))
        ax.set_title(tag, fontsize=8, pad=3)
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=7)
    fig.tight_layout(rect=(0, 0.15 if len(l) > 3 else 0.1, 1, 1), w_pad=1.0)
    save(fig, name)


wide_two_panel('acc_clean', 'Recognition accuracy (%)', 'fig_accuracy_wide.png',
               ['gdjscc_q2+', 'djscc_rician+', 'djscc_awgn', 'jpeg_ideal', 'jpeg_ldpc'], 100,
               clean=100 * R['clean']['clean']['acc'])
wide_two_panel('psnr', 'PSNR (dB)', 'fig_psnr_wide.png', ['gdjscc_q2', 'djscc_rician', 'djscc_awgn', 'jpeg_ideal', 'jpeg_ldpc'],
               relabel=PSNR_LABEL)

# (Fig. 1, the system overview, is drawn by make_fig1.py)
# (Fig. 2, the Deep JSCC architecture, is drawn by make_arch3d.py)

# ── Example chips ───────────────────────────────────────────────────────────────
ex = np.load(os.path.join(RES, 'examples.npz'))
rows = [0, 3, 4]
cols = [('Original', ex['clean'])] + \
       [(f'G-D-JSCC\n{s} dB', ex[f'rician|gdjscc_q2|{s}']) for s in (-6, 0, 6)] + \
       [(f'JPEG+LDPC\n{s} dB', ex[f'rician|jpeg_ldpc|{s}']) for s in (6, 12)]
fig, axes = plt.subplots(len(rows), len(cols), figsize=(W, 1.95))
for c, (title, imgs) in enumerate(cols):
    for r, i in enumerate(rows):
        a = axes[r, c]; a.imshow(imgs[i], cmap='gray', vmin=0, vmax=255)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_linewidth(0.4)
        if r == 0: a.set_title(title, fontsize=6.3, pad=2, linespacing=1.1)
fig.subplots_adjust(wspace=0.05, hspace=0.06, left=0.01, right=0.99, top=0.84, bottom=0.01)
save(fig, 'fig_examples.png')

# ── DOTA labels to object images ────────────────────────────────────────────────
import sys, collections
sys.path.insert(0, ROOT)
from PIL import Image
from matplotlib.patches import Polygon
import show_labels, build_chips
Image.MAX_IMAGE_PIXELS = None
name, size = 'P0022', 1200
rgb = np.array(Image.open(os.path.join(show_labels.IMG_DIR, name + '.png')).convert('L'))
objs = show_labels.read_labels(name)
x0, y0 = show_labels.busiest_window(objs, rgb.shape[1], rgb.shape[0], size)
fig = plt.figure(figsize=(W, 2.75))
ax = fig.add_axes([0.0, 0.36, 0.58, 0.64])
ax.imshow(rgb[y0:y0 + size, x0:x0 + size], cmap='gray', vmin=0, vmax=255)
COLS = {'small-vehicle': '#F1C40F', 'large-vehicle': '#E74C3C', 'plane': '#3498DB'}
seen = collections.Counter()
for q, c, _ in objs:
    if q[:, 0].max() > x0 and q[:, 0].min() < x0 + size and q[:, 1].max() > y0 and q[:, 1].min() < y0 + size:
        ax.add_patch(Polygon(q - (x0, y0), closed=True, fill=False, ec=COLS.get(c, '#2ECC71'), lw=0.7))
        seen[c] += 1
ax.set_xlim(0, size); ax.set_ylim(size, 0); ax.set_xticks([]); ax.set_yticks([])
ax.set_title('(a) Labelled scene (part of a test scene)', fontsize=7, pad=2)
lax = fig.add_axes([0.6, 0.36, 0.4, 0.64]); lax.axis('off')
lax.text(0.0, 0.93, 'Each object has its own label:', fontsize=6.5, va='top')
lax.text(0.0, 0.83, 'x1 y1 ... x4 y4  class  difficult', fontsize=5.1, va='top', family='monospace')
for j, (c, n) in enumerate(seen.most_common()):
    lax.plot([0.02, 0.14], [0.66 - 0.1 * j] * 2, color=COLS.get(c, '#2ECC71'), lw=1.6)
    lax.text(0.18, 0.66 - 0.1 * j, f'{c.replace("-", " ")} ({n})', fontsize=6.3, va='center')
lax.text(0.0, 0.3, f'This window: {sum(seen.values())} objects;\nwhole scene: {len(objs)} objects.',
         fontsize=6.3, va='top', linespacing=1.3)
lax.set_xlim(0, 1); lax.set_ylim(0, 1)
chips, labels, _ = build_chips.load('test')
pick = [int(np.flatnonzero(labels == build_chips.CLASSES.index(c))[3]) for c in
        ('plane', 'ship', 'storage-tank', 'harbor', 'large-vehicle', 'small-vehicle', 'tennis-court', 'roundabout')]
for j, i in enumerate(pick):
    a = fig.add_axes([0.005 + j * 0.124, 0.02, 0.118, 0.27])
    a.imshow(chips[i], cmap='gray', vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_linewidth(0.4)
    a.set_title(build_chips.CLASSES[labels[i]].replace('-', ' ').replace('storage tank', 'storage\ntank')
                .replace('large vehicle', 'large\nvehicle').replace('small vehicle', 'small\nvehicle')
                .replace('tennis court', 'tennis\ncourt'), fontsize=5.5, pad=1.5, linespacing=1.0)
fig.text(0.5, 0.325, '(b) Object images (96 $\\times$ 96, grayscale), one per labelled object', ha='center', fontsize=7)
save(fig, 'fig_dataset.png')
print('figures written to', OUT)
