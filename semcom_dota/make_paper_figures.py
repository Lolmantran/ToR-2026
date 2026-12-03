"""Paper figures and CSV files from results_paper/experiments.json.

    python make_paper_figures.py   ->  results_paper/fig_*.png (+ .pdf), results_paper/csv/*.csv
"""
import os, csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('RES') or os.path.join(HERE, 'results_paper')
CSV = os.path.join(RES, 'csv')
os.makedirs(CSV, exist_ok=True)
R = json.load(open(os.path.join(RES, 'experiments.json')))
SNRS = R['snr']
CH_NAME = {'awgn': 'AWGN', 'rician': f'Rician fading, K = {R["rician_k"]}'}
STYLE = {  # label, colour, line style, marker
    'djscc_rician': ('Deep-JSCC (Rician-trained)', '#16A085', '-', 'o'),
    'djscc_awgn': ('Deep-JSCC (AWGN-trained)', '#2980B9', '-', 's'),
    'jpeg_ideal': ('JPEG + ideal code (bound)', '#7F8C8D', '--', 'd'),
    'jpeg_ldpc': ('JPEG + LDPC 1/2 + 16-QAM', '#C0392B', '--', '^'),
    'jpeg_qpsk': ('JPEG Q73 + uncoded QPSK (2.3x symbols)', '#E67E22', ':', 'x'),
}
SCHEMES = [s for s in STYLE if s in R['awgn']]


def tidy(ax):
    ax.grid(alpha=0.25, lw=0.5)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(RES, f'{name}.{ext}'), dpi=200 if ext == 'png' else None)
    plt.close(fig)


def curves(metric, ylabel, name, clean_line=None, adapted=False):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, ch in zip(axes, ('awgn', 'rician')):
        for s in SCHEMES:
            lab, col, ls, mk = STYLE[s]
            ax.plot(SNRS, np.array(R[ch][s][metric]) * (100 if 'acc' in metric else 1),
                    color=col, ls=ls, marker=mk, ms=4.5, lw=1.8, label=lab)
            if adapted and s.startswith('djscc') and metric.replace('clean', 'jscc') in R[ch][s]:
                ax.plot(SNRS, np.array(R[ch][s][metric.replace('clean', 'jscc')]) * 100, color=col,
                        ls='-.', lw=1.3, alpha=0.9, label=lab.replace(')', ') + adapted classifier'))
        if clean_line is not None:
            ax.axhline(clean_line, color='k', lw=1, ls=(0, (1, 2)), label='no channel (clean chips)')
        ax.set_title(CH_NAME[ch], fontsize=11); ax.set_xlabel('SNR (dB)'); tidy(ax)
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3 if len(l) <= 6 else 4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.1 if len(l) <= 6 else 0.12, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(RES, f'{name}.{ext}'), dpi=200 if ext == 'png' else None)
    plt.close(fig)


curves('psnr', 'PSNR (dB)', 'fig_psnr')
curves('ssim', 'SSIM', 'fig_ssim')
if 'acc_clean' in R['awgn'][SCHEMES[0]]:
    curves('acc_clean', 'classification accuracy (%)', 'fig_accuracy',
           clean_line=100 * R['clean']['clean']['acc'], adapted=True)
    curves('bacc_clean', 'class-balanced accuracy (%)', 'fig_balanced_accuracy',
           clean_line=100 * R['clean']['clean']['balanced_acc'], adapted=True)

    # per-class accuracy at one low SNR on the Rician channel
    snr_pc = 0
    j = SNRS.index(snr_pc)
    cls = R['classes']
    order = np.argsort(R['clean']['clean']['per_class'])[::-1]
    fig, ax = plt.subplots(figsize=(11, 4))
    bars = [('no channel', np.array(R['clean']['clean']['per_class']), '#34495E')]
    for s in ('djscc_rician', 'jpeg_ideal', 'jpeg_ldpc'):
        if s in R['rician']:
            bars.append((STYLE[s][0], np.array(R['rician'][s]['perclass_clean'][j]), STYLE[s][1]))
    w = 0.8 / len(bars)
    for b, (lab, v, col) in enumerate(bars):
        ax.bar(np.arange(len(cls)) + (b - (len(bars) - 1) / 2) * w, 100 * v[order], w, color=col, label=lab)
    ax.set_xticks(range(len(cls))); ax.set_xticklabels([cls[i] for i in order], rotation=35, ha='right', fontsize=8.5)
    ax.set_ylabel('accuracy (%)'); ax.set_title(f'Per-class accuracy, Rician K = {R["rician_k"]}, SNR = {snr_pc} dB', fontsize=11, pad=24)
    ax.legend(fontsize=8, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False); tidy(ax)
    save(fig, 'fig_per_class')

# example chips
ex_path = os.path.join(RES, 'examples.npz')
if os.path.exists(ex_path):
    ex = np.load(ex_path)
    ex_snrs = sorted({int(k.split('|')[2]) for k in ex.files if k.count('|') == 2})
    rows = [('original', ex['clean'])]
    short = {'djscc_rician': 'Deep-JSCC', 'djscc_awgn': 'Deep-JSCC', 'jpeg_ldpc': 'JPEG+LDPC',
             'jpeg_ideal': 'JPEG+ideal'}
    dj = 'djscc_rician' if any(k.startswith('rician|djscc_rician') for k in ex.files) else 'djscc_awgn'
    for s in (dj, 'jpeg_ldpc', 'jpeg_ideal'):
        for snr in ex_snrs:
            if f'rician|{s}|{snr}' in ex.files:
                rows.append((f'{short[s]}\n{snr} dB', ex[f'rician|{s}|{snr}']))
    n = len(ex['clean'])
    fig, axes = plt.subplots(n, len(rows), figsize=(1.25 * len(rows), 1.3 * n + 0.6))
    for c, (title, imgs) in enumerate(rows):
        for r in range(n):
            a = axes[r, c]; a.imshow(imgs[r], cmap='gray', vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([])
            if r == 0: a.set_title(title, fontsize=6.5)
            if c == 0: a.set_ylabel(R['classes'][int(ex['labels'][r])], fontsize=7)
    fig.suptitle(f'Test chips over the Rician channel (K = {R["rician_k"]})', fontsize=10)
    save(fig, 'fig_examples')

# CSV files, one row per SNR
for ch in ('awgn', 'rician'):
    keys = [k for k in R[ch][SCHEMES[0]] if not k.startswith('perclass')]
    with open(os.path.join(CSV, f'{ch}.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['snr_db'] + [f'{s}_{k}' for s in SCHEMES for k in keys])
        for j, snr in enumerate(SNRS):
            wr.writerow([snr] + [round(R[ch][s][k][j], 5) for s in SCHEMES for k in keys])
if R['clean']:
    with open(os.path.join(CSV, 'clean_classifier_per_class.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['class'] + list(R['clean']))
        for i, c in enumerate(R['classes']):
            wr.writerow([c] + [round(R['clean'][v]['per_class'][i], 5) for v in R['clean']])
print('figures and CSVs written to', RES)
