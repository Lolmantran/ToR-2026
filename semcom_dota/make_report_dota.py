"""Generate 'pdf result/DOTA_vs_STL10_Report.pdf'.

Grayscale Deep-JSCC (c = 4) trained on aerial imagery (DOTA-v1.0), compared directly
with the same model on STL-10. Same layout as deep_jscc/make_report_gray.py.

Reads (no training or GPU needed):
  results_full/psnr_vs_snr_dota_gray_c4_snr19_AWGN.json   DOTA test set, both models + JPEG
  results_full/cross_domain.json                           STL-10 test set, both models
  results_full/history_dota_gray_c4_snr19_AWGN.json        DOTA training history
  ../deep_jscc/results/gray_results.json                   STL-10 c=4 sweep + JPEG curve
  ../deep_jscc/train_v2gray_c4_demo_history.json           STL-10 c=4 training history
  data/dota_v1/patches/                                    for the DOTA JPEG file sizes
Writes: results_full/report_*.png and 'pdf result/DOTA_vs_STL10_Report.pdf'
"""
import os, io, json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import build_patches

HERE = os.path.dirname(os.path.abspath(__file__))
JSCC = os.path.join(os.path.dirname(HERE), 'deep_jscc')
RES = os.path.join(HERE, 'results_full')
OUT_DIR = os.path.join(HERE, 'pdf result')
os.makedirs(OUT_DIR, exist_ok=True)
load = lambda *p: json.load(open(os.path.join(*p)))

# ── Numbers ─────────────────────────────────────────────────────────────────────
dota = load(RES, 'psnr_vs_snr_dota_gray_c4_snr19_AWGN.json')
cross = load(RES, 'cross_domain.json')
stl = load(JSCC, 'results', 'gray_results.json')
manifest = load(build_patches.OUT_DIR, 'manifest.json')
SNRS = dota['snr']
assert SNRS == stl['snrs'] == cross['snr']
i = {s: SNRS.index(s) for s in SNRS}

CURVE = {('stl10', 'stl10'): stl['jscc_sweep']['4'], ('stl10', 'dota'): dota['stl10'],
         ('dota', 'stl10'): cross['dota_model_on_stl10'], ('dota', 'dota'): dota['dota']}
JPEG = {'stl10': stl['jpeg_bpsk_curve'], 'dota': dota['jpeg']}

# DOTA JPEG sizes on the same 500 test patches the notebook used (same seed and draw)
test_p = build_patches.load('test')
rng = np.random.default_rng(42)
sub = np.array(test_p[np.sort(rng.choice(len(test_p), 500, replace=False))])
def jpeg_len(img):
    b = io.BytesIO(); Image.fromarray(img, 'L').save(b, 'JPEG', quality=73); return len(b.getvalue())
JPEG_BYTES = {'stl10': stl['jpeg_mean_bytes'], 'dota': float(np.mean([jpeg_len(p) for p in sub]))}
K = 4 * 24 * 24                      # complex symbols per 96x96 image/patch
JSCC_USES = 2 * K                    # real channel uses
USES = {d: 8 * JPEG_BYTES[d] for d in JPEG_BYTES}   # uncoded BPSK: one use per bit

def crossover(d):
    """SNR where JPEG overtakes JSCC, linearly interpolated on the SNR grid."""
    j, p = CURVE[(d, d)], JPEG[d]
    for a in range(len(SNRS) - 1):
        d0, d1 = j[a] - p[a], j[a + 1] - p[a + 1]
        if d0 > 0 >= d1:
            return SNRS[a] + (SNRS[a + 1] - SNRS[a]) * d0 / (d0 - d1)
    return None
XO = {d: crossover(d) for d in ('stl10', 'dota')}
splits = manifest['splits']

# How much detail each test set holds: per-image contrast and mean neighbour difference
def detail_stats(batches):
    std, grad = [], []
    for x in batches:
        x = np.asarray(x, np.float32)
        std.append(x.reshape(len(x), -1).std(1))
        grad.append((np.abs(np.diff(x, axis=1)).mean((1, 2)) + np.abs(np.diff(x, axis=2)).mean((1, 2))) / 2)
    return float(np.concatenate(std).mean()), float(np.concatenate(grad).mean())
from torchvision import datasets
stl_rgb = datasets.STL10(os.path.join(os.path.dirname(HERE), 'data'), split='test', download=False).data
stl_gray = np.clip(np.round(0.299 * stl_rgb[:, 0] + 0.587 * stl_rgb[:, 1] + 0.114 * stl_rgb[:, 2]), 0, 255)
DETAIL = {'stl10': detail_stats([stl_gray]),
          'dota': detail_stats(test_p[a:a + 8000] for a in range(0, len(test_p), 8000))}

# ── Figures ─────────────────────────────────────────────────────────────────────
COL = {'stl10': '#2980B9', 'dota': '#16A085'}
NAME = {'stl10': 'STL-10', 'dota': 'DOTA'}
def tidy(ax):
    ax.grid(alpha=0.25, lw=0.5)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)

fig, ax = plt.subplots(figsize=(8.5, 4.6))
for d in ('stl10', 'dota'):
    ax.plot(SNRS, CURVE[(d, d)], color=COL[d], marker='o', ms=5, lw=2,
            label=f'Deep-JSCC c=4, {NAME[d]}')
    ax.plot(SNRS, JPEG[d], color=COL[d], marker='x', ms=6, lw=1.6, ls='--',
            label=f'JPEG Q73 + BPSK, {NAME[d]}')
ax.axvline(19, color='#999', ls=':', lw=1)
ax.set_xlabel('channel SNR (dB)'); ax.set_ylabel('PSNR (dB)')
ax.set_title('Each model on its own test set (grayscale, AWGN)', fontsize=11)
ax.legend(fontsize=8.5, loc='lower right'); tidy(ax); fig.tight_layout()
FIG_MAIN = os.path.join(RES, 'report_in_domain.png'); fig.savefig(FIG_MAIN, dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 4.4))
STYLE = {'stl10': '-', 'dota': '--'}
for tr in ('stl10', 'dota'):
    for te in ('stl10', 'dota'):
        ax.plot(SNRS, CURVE[(tr, te)], color=COL[tr], ls=STYLE[te], lw=2,
                marker='o' if te == 'stl10' else 's', ms=4.5,
                label=f'trained on {NAME[tr]}, tested on {NAME[te]}')
ax.axvline(19, color='#999', ls=':', lw=1)
ax.set_xlabel('channel SNR (dB)'); ax.set_ylabel('PSNR (dB)')
ax.set_title('Both models on both test sets', fontsize=11)
ax.legend(fontsize=8.5, loc='lower right'); tidy(ax); fig.tight_layout()
FIG_CROSS = os.path.join(RES, 'report_cross_domain.png'); fig.savefig(FIG_CROSS, dpi=150); plt.close(fig)

# ── PDF (same look as the STL-10 grayscale report) ───────────────────────────────
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image as RLImage, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

C_DARK = colors.HexColor('#2C3E50'); C_TEAL = colors.HexColor('#16A085')
C_LIGHT = colors.HexColor('#ECF0F1'); C_WHITE = colors.white
styles = getSampleStyleSheet()
def st(name, base='Normal', **kw): return ParagraphStyle(name, parent=styles[base], **kw)
S_TITLE = st('T', 'Title', fontSize=20, textColor=C_DARK, spaceAfter=4, alignment=TA_CENTER)
S_SUB = st('S', 'Normal', fontSize=12, textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=4, leading=15)
S_META = st('M', 'Normal', fontSize=9.5, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=3)
S_BODY = st('B', 'Normal', fontSize=10, textColor=colors.HexColor('#2C2C2C'),
            leading=15, spaceAfter=6, alignment=TA_JUSTIFY)
S_BUL = st('BL', 'Normal', fontSize=10, textColor=colors.HexColor('#2C2C2C'),
           leading=15, leftIndent=15, spaceAfter=3)
S_CAP = st('CAP', 'Normal', fontSize=8.5, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=9)
S_NOTE = st('N', 'Normal', fontSize=9.5, textColor=colors.HexColor('#0B5345'),
            leading=14, spaceAfter=6, alignment=TA_JUSTIFY,
            backColor=colors.HexColor('#E8F6F1'), borderPad=8, leftIndent=4, rightIndent=4)
S_CELL = st('C', 'Normal', fontSize=9.5, leading=12, textColor=colors.HexColor('#2C2C2C'))

def body(t): return Paragraph(t, S_BODY)
def bullet(t): return Paragraph(f'&#8226;&nbsp; {t}', S_BUL)
def cap(t): return Paragraph(f'<i>{t}</i>', S_CAP)
def note(t): return Paragraph(t, S_NOTE)
def sp(n=6): return Spacer(1, n)
def box(title, color=C_TEAL):
    tbl = Table([[Paragraph(f'<b>{title}</b>', st('BX', 'Normal', fontSize=11, textColor=C_WHITE))]],
                colWidths=[17 * cm])
    tbl.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), color),
        ('LEFTPADDING', (0, 0), (-1, -1), 10), ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    return tbl
def dtable(header, rows, widths):
    data = [[Paragraph(f'<b>{h}</b>', st('H', 'Normal', fontSize=9.5, leading=12, textColor=C_WHITE))
             for h in header]]
    data += [[Paragraph(str(v), S_CELL) for v in r] for r in rows]
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), C_TEAL),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [C_LIGHT, C_WHITE]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CCCCCC')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]))
    return t
def fig_img(path, width=16.5 * cm):
    w, h = Image.open(path).size
    return RLImage(path, width=width, height=width * h / w)
f2 = lambda v: f'{v:.2f}'
jp = lambda v: 'fails (0)' if v < 0.5 else f'{v:.2f}'

story = [
    Paragraph('ToR Project — Progress Report', S_TITLE),
    Paragraph('Grayscale Deep-JSCC on Aerial Imagery (DOTA): Direct Comparison with STL-10, '
              'c = 4', S_SUB),
    sp(4),
    Paragraph('Deep Joint Source-Channel Coding (JSCC) for wireless image transmission '
              '— DOTA-v1.0 and STL-10, AWGN, SNR<sub>train</sub> = 19 dB', S_META),
    Paragraph('Prepared for: Supervisor&nbsp;&nbsp;|&nbsp;&nbsp;Author: Nam Khanh Tran'
              '&nbsp;&nbsp;|&nbsp;&nbsp;October 2026', S_META),
    sp(4), HRFlowable(width='100%', thickness=1.5, color=C_TEAL), sp(8),
    body('The new paper\'s scenario is satellite and aerial imagery sent over a degraded '
         'wireless link, for example for disaster response. This report trains the same '
         'grayscale Deep-JSCC model used on STL-10 (bottleneck <b>c = 4</b>, the model that '
         'halves the transmitted data and was used in the USRP tests) on the aerial dataset '
         '<b>DOTA-v1.0</b>, with the same training recipe, and compares the two '
         'directly.'),
]

# Section 1 — datasets
n_tr, n_va, n_te = (splits[s]['n_patches'] for s in ('train', 'val', 'test'))
s_tr, s_va, s_te = (len(splits[s]['scenes']) for s in ('train', 'val', 'test'))
story += [box('1.  The two datasets'), sp(8),
    body('STL-10 images are already 96&#215;96, so each image is one input. DOTA scenes are '
         'large aerial photographs (from 387&#215;278 up to 12,029&#215;8,115 pixels), so each '
         'scene is cut into 96&#215;96 patches and each patch is one input. Both are converted '
         'to grayscale with the same BT.601 formula.'), sp(4),
    dtable(['', 'STL-10', 'DOTA-v1.0 (training split)'],
        [['Content', 'Object photos (animals, vehicles)', 'Aerial views (planes, ships, harbours, roads)'],
         ['Input size', '96&#215;96 images', '96&#215;96 patches cut from large scenes'],
         ['Training inputs', '105,000 images', f'{n_tr:,} patches from {s_tr:,} scenes'],
         ['Validation inputs', '8,000 (test images)', f'{n_va:,} patches from {s_va} scenes'],
         ['Test inputs', '8,000 images', f'<b>{n_te:,} patches from {s_te} scenes</b>'],
         ['Test kept separate by', 'image', '<b>scene</b>: no test patch comes from a training scene']],
        [3.6 * cm, 5.4 * cm, 8.0 * cm]),
    sp(4),
    note('<b>Near-uniform patches are left out of DOTA.</b> About 13% of DOTA tiles are almost '
         'flat (mostly open sea). They are trivially easy to transmit and would inflate the '
         'PSNR, so tiles with a pixel standard deviation below 3 (on the 0-255 scale) are '
         'dropped. STL-10 has no such tiles.')]

# Section 2 — same model, same recipe
story += [box('2.  Same model, same training recipe'), sp(8),
    body('Both models are the grayscale Deep-JSCC with bottleneck c = 4: each 96&#215;96 '
         f'input is sent as <b>k = {K:,} complex symbols</b> ({JSCC_USES:,} real channel uses). '
         'Both are trained from scratch with the recipe from the STL-10 work:'), sp(2),
    dtable(['Setting', 'Value (both datasets)'],
        [['Channel', 'AWGN, SNR<sub>train</sub> = 19 dB'],
         ['Optimiser', 'Adam, learning rate 10<super>-3</super> with 5-epoch warm-up, weight decay 0'],
         ['Other', 'batch 64, gradient clipping 0.5, MSE loss, reduce-on-plateau schedule'],
         ['Epoch size', '105,000 inputs (all STL-10 images; a fresh random draw of DOTA patches)']],
        [3.6 * cm, 13.4 * cm]), sp(6)]

# Section 3 — results
rows = [[f'{s} dB', f2(CURVE[("stl10", "stl10")][i[s]]), jp(JPEG['stl10'][i[s]]),
         f'<b>{f2(CURVE[("dota", "dota")][i[s]])}</b>', jp(JPEG['dota'][i[s]])]
        for s in (0, 4, 7, 10, 13, 19, 25)]
story += [box('3.  Results'), sp(8),
    Paragraph('<b>3.1&nbsp; Each model on its own test set</b>', S_BODY),
    body('PSNR on held-out test data, against the same digital baseline as the STL-10 '
         'paper: JPEG (quality 73) sent as uncoded BPSK. A JPEG file that no longer decodes '
         'counts as 0 dB.'), sp(2),
    dtable(['Channel SNR', 'STL-10: Deep-JSCC', 'STL-10: JPEG+BPSK', 'DOTA: Deep-JSCC',
            'DOTA: JPEG+BPSK'], rows, [2.8 * cm, 3.5 * cm, 3.5 * cm, 3.6 * cm, 3.6 * cm]),
    cap('PSNR in dB. STL-10: 8,000 test images; DOTA: Deep-JSCC on all 96,592 test patches, '
        'JPEG on 500 of them.'),
    fig_img(FIG_MAIN, width=15.5 * cm),
    cap('Solid: Deep-JSCC. Dashed: JPEG + BPSK. The same pattern holds on both datasets: '
        'Deep-JSCC degrades gracefully, JPEG falls off a cliff.'), sp(2),
    dtable(['', 'STL-10', 'DOTA'],
        [['JPEG file size (mean)', f'{JPEG_BYTES["stl10"]:,.0f} bytes', f'{JPEG_BYTES["dota"]:,.0f} bytes'],
         ['Channel uses: JPEG+BPSK vs Deep-JSCC', f'{USES["stl10"]:,.0f} vs {JSCC_USES:,} '
          f'(<b>{USES["stl10"] / JSCC_USES:.1f}&#215;</b>)',
          f'{USES["dota"]:,.0f} vs {JSCC_USES:,} (<b>{USES["dota"] / JSCC_USES:.1f}&#215;</b>)'],
         ['JPEG overtakes Deep-JSCC above', f'about {XO["stl10"]:.1f} dB', f'about {XO["dota"]:.1f} dB'],
         ['JPEG lead at 19 dB', f'{JPEG["stl10"][i[19]] - CURVE[("stl10", "stl10")][i[19]]:.2f} dB',
          f'{JPEG["dota"][i[19]] - CURVE[("dota", "dota")][i[19]]:.2f} dB'],
         ['Deep-JSCC at 7 dB (JPEG fails)', f'{f2(CURVE[("stl10", "stl10")][i[7]])} dB',
          f'<b>{f2(CURVE[("dota", "dota")][i[7]])} dB</b>']],
        [6.2 * cm, 5.4 * cm, 5.4 * cm]),
    cap('Uncoded BPSK uses one real channel use per bit. The crossover SNR is interpolated '
        'between the 10 and 13 dB measurement points.'),
    body(f'The comparison with JPEG has the same shape on both datasets: below roughly '
         f'12.5 dB JPEG stops decoding entirely while Deep-JSCC keeps working; above it JPEG '
         f'reaches a slightly higher PSNR, but only by spending more channel uses. On DOTA '
         f'that high-SNR gap is smaller ({JPEG["dota"][i[19]] - CURVE[("dota", "dota")][i[19]]:.1f} dB '
         f'vs {JPEG["stl10"][i[19]] - CURVE[("stl10", "stl10")][i[19]]:.1f} dB) and JPEG needs '
         f'{USES["dota"] / JSCC_USES:.1f}&#215; the channel uses of Deep-JSCC.')]

c19 = {k: v[i[19]] for k, v in CURVE.items()}
c7 = {k: v[i[7]] for k, v in CURVE.items()}
story += [sp(4), Paragraph('<b>3.2&nbsp; Both models on both test sets</b>', S_BODY),
    body('DOTA gives much higher PSNR than STL-10. To see how much of that comes from the '
         'images themselves, both models are run on both test sets:'), sp(2),
    dtable(['PSNR @ 19 dB (@ 7 dB)', 'Tested on STL-10', 'Tested on DOTA'],
        [['Trained on STL-10', f'{f2(c19[("stl10", "stl10")])} ({f2(c7[("stl10", "stl10")])})',
          f'{f2(c19[("stl10", "dota")])} ({f2(c7[("stl10", "dota")])})'],
         ['Trained on DOTA', f'<b>{f2(c19[("dota", "stl10")])}</b> ({f2(c7[("dota", "stl10")])})',
          f'<b>{f2(c19[("dota", "dota")])}</b> ({f2(c7[("dota", "dota")])})']],
        [5.4 * cm, 5.8 * cm, 5.8 * cm]), sp(4),
    bullet(f'<b>Aerial patches are easier to transmit.</b> The same STL-10 model scores '
           f'{c19[("stl10", "dota")] - c19[("stl10", "stl10")]:+.2f} dB higher on DOTA than on '
           f'its own test set: aerial patches have large smooth areas (roofs, tarmac, water).'),
    bullet(f'<b>The DOTA model is the stronger model on both test sets.</b> It beats the STL-10 '
           f'model on DOTA by {c19[("dota", "dota")] - c19[("stl10", "dota")]:+.2f} dB, and on '
           f'STL-10\'s own test images by {c19[("dota", "stl10")] - c19[("stl10", "stl10")]:+.2f} dB, '
           f'so the aerial model does not lose anything on ordinary photos.'),
    fig_img(FIG_CROSS, width=15.5 * cm),
    cap('Colour = training set, line style = test set. Both patterns hold at every SNR.')]

c0 = {k: v[i[0]] for k, v in CURVE.items()}
gain = lambda c, m: c[(m, 'dota')] - c[(m, 'stl10')]
story += [sp(4), Paragraph('<b>3.3&nbsp; Why DOTA gives higher PSNR</b>', S_BODY),
    body(f'It is not the resolution in the sense of pixel count: both inputs are 96&#215;96 and '
         f'both are sent as the same {K:,} symbols. What differs is how much information one '
         f'96&#215;96 input holds:'), sp(2),
    dtable(['Measured on the test sets', 'STL-10', 'DOTA'],
        [['Contrast (mean per-image pixel std, 0-255)', f'{DETAIL["stl10"][0]:.1f}', f'{DETAIL["dota"][0]:.1f}'],
         ['Mean change between neighbouring pixels', f'{DETAIL["stl10"][1]:.1f}', f'{DETAIL["dota"][1]:.1f}'],
         ['JPEG file size at the same quality (Q73)', f'{JPEG_BYTES["stl10"]:,.0f} bytes',
          f'{JPEG_BYTES["dota"]:,.0f} bytes']],
        [8.0 * cm, 4.5 * cm, 4.5 * cm]),
    cap(f'STL-10: all 8,000 test images; DOTA: all {n_te:,} test patches (JPEG: 500 of them).'),
    body(f'DOTA patches have about {DETAIL["dota"][0] / DETAIL["stl10"][0] * 100:.0f}% of the '
         f'contrast of STL-10 images and are about {DETAIL["stl10"][1] / DETAIL["dota"][1]:.0f}&#215; '
         f'smoother; JPEG independently needs '
         f'{(1 - JPEG_BYTES["dota"] / JPEG_BYTES["stl10"]) * 100:.0f}% fewer bytes for them. Three '
         f'reasons:'),
    bullet('<b>STL-10 images are densely packed.</b> Each is a whole photo of an object (a dog, '
           'a ship, a truck) shrunk to 96&#215;96, so fur, edges, background and lighting all '
           'crowd into few pixels.'),
    bullet('<b>DOTA patches are a small piece of a large scene at its original resolution.</b> '
           'A 96&#215;96 crop of a scene thousands of pixels wide is mostly one roof, a stretch of '
           'road, a field or water; neighbouring pixels are nearly equal, and aerial images are '
           'often low in contrast because of haze.'),
    bullet('<b>PSNR rewards this directly.</b> PSNR is measured against the fixed peak of 255, '
           'not against how much the image varies. A low-contrast image that is reproduced roughly '
           'right has small pixel errors and therefore a high PSNR, and when channel noise blurs '
           'the output, a smooth patch loses almost nothing while a photo loses its edges and '
           'texture.'), sp(4),
    body('The gain from DOTA\'s easier images depends on the channel SNR and on which model '
         'decodes them:'), sp(2),
    dtable(['PSNR (dB)', 'Tested on STL-10', 'Tested on DOTA', 'Gain on DOTA'],
        [['STL-10 model, 19 dB', f2(c19[('stl10', 'stl10')]), f2(c19[('stl10', 'dota')]),
          f'{gain(c19, "stl10"):+.1f}'],
         ['STL-10 model, 0 dB', f2(c0[('stl10', 'stl10')]), f2(c0[('stl10', 'dota')]),
          f'{gain(c0, "stl10"):+.1f}'],
         ['DOTA model, 0 dB', f2(c0[('dota', 'stl10')]), f2(c0[('dota', 'dota')]),
          f'<b>{gain(c0, "dota"):+.1f}</b>']],
        [5.0 * cm, 4.0 * cm, 4.0 * cm, 4.0 * cm]), sp(4),
    bullet(f'<b>At 19 dB</b> the received signal is clean, so any model gains about '
           f'{gain(c19, "stl10"):.0f} dB on DOTA purely because the images are easier.'),
    bullet(f'<b>At 0 dB</b> the received signal is mostly noise, and the decoder relies on what '
           f'it has learned images look like. The STL-10 model expects busy, textured photos and '
           f'gains only {gain(c0, "stl10"):.1f} dB on DOTA. The DOTA model has learned that patches '
           f'are smooth and low in contrast, so it pulls a noisy reception towards a plausible '
           f'smooth patch and gains {gain(c0, "dota"):.1f} dB. The high DOTA curve at low SNR is '
           f'therefore the easy images <i>plus</i> a decoder whose learned image statistics match '
           f'them.'),
    bullet(f'<b>Part of the difference is the model itself.</b> The DOTA model also beats the '
           f'STL-10 model on STL-10 images ({c0[("dota", "stl10")] - c0[("stl10", "stl10")]:+.1f} dB '
           f'at 0 dB, {c19[("dota", "stl10")] - c19[("stl10", "stl10")]:+.1f} dB at 19 dB). It was '
           f'trained on far more distinct inputs ({n_tr:,} patches against 105,000 images), which '
           f'has nothing to do with the images being aerial.'), sp(2),
    note('<b>Implication.</b> The higher PSNR on DOTA should not be read as Deep-JSCC working '
         'better on satellite images: these patches are easier for any codec, JPEG included. '
         'The fair comparisons are within one dataset (Deep-JSCC against JPEG on DOTA) and the '
         'table in 3.2. This is also why a task metric such as classification accuracy is the '
         'next step: PSNR on smooth aerial patches flatters every method.')]

# Section 4 — qualitative
story += [box('4.  What the receiver sees (DOTA test scenes)'), sp(8),
    fig_img(os.path.join(RES, 'scene_demo.png'), width=17 * cm),
    cap('A 768&#215;768 region of a held-out airport scene, sent as 64 separate 96&#215;96 '
        'patches at 8 dB SNR. Deep-JSCC keeps the aircraft and vehicles clear; with JPEG + '
        'BPSK only 2 of the 64 patches still decode (failed patches shown black).'),
    fig_img(os.path.join(RES, 'example_patches.png'), width=14 * cm),
    cap('Four test patches of increasing detail: the STL-10 model at 19 dB, the DOTA model '
        'at 19 dB, and the DOTA model at 4 dB.')]

# Section 5 — conclusion
story += [box('5.  Conclusion', C_DARK), sp(8),
    bullet(f'The grayscale Deep-JSCC model and training recipe from STL-10 carry over to aerial '
           f'imagery unchanged. Trained on DOTA, c = 4 reaches <b>{f2(c19[("dota", "dota")])} dB</b> '
           f'at 19 dB SNR and <b>{f2(c7[("dota", "dota")])} dB</b> at 7 dB on '
           f'{s_te} held-out scenes, against {f2(c19[("stl10", "stl10")])} dB and '
           f'{f2(c7[("stl10", "stl10")])} dB on STL-10.'),
    bullet('The behaviour against the JPEG + BPSK baseline is the same on both datasets: '
           'graceful degradation for Deep-JSCC, a cliff for JPEG at about 12.5 dB.'),
    bullet(f'On DOTA the trade-off is more favourable: above the cliff JPEG is ahead by only '
           f'{JPEG["dota"][i[19]] - CURVE[("dota", "dota")][i[19]]:.1f} dB while using '
           f'{USES["dota"] / JSCC_USES:.1f}&#215; the channel uses.'),
    bullet(f'Much of the higher DOTA PSNR comes from the images themselves: the same model scores '
           f'about {c19[("stl10", "dota")] - c19[("stl10", "stl10")]:.0f} dB higher on aerial patches '
           f'than on STL-10 images, because aerial scenes contain large smooth areas.'),
    sp(4), Paragraph('<b>Next steps</b>', S_BODY),
    bullet('Measure downstream task performance (object classification on DOTA chips), the '
           'metric used by the reference satellite-to-ground paper (Entropy, 2025).'),
    bullet('Add a Rician fading channel and train at lower SNRs, matching that paper\'s '
           '-12 to 15 dB range.'),
    bullet('Replace uncoded BPSK in the JPEG baseline with LDPC-coded modulation.')]

doc = SimpleDocTemplate(os.path.join(OUT_DIR, 'DOTA_vs_STL10_Report.pdf'), pagesize=A4,
                        topMargin=1.6 * cm, bottomMargin=1.6 * cm, leftMargin=2.0 * cm,
                        rightMargin=2.0 * cm, title='DOTA vs STL-10 Deep-JSCC Report',
                        author='Nam Khanh Tran')
doc.build(story)
print('Wrote', os.path.join(OUT_DIR, 'DOTA_vs_STL10_Report.pdf'))
print(f'JPEG mean bytes: STL-10 {JPEG_BYTES["stl10"]:.0f}, DOTA {JPEG_BYTES["dota"]:.0f}; '
      f'crossover STL-10 {XO["stl10"]:.2f} dB, DOTA {XO["dota"]:.2f} dB')
