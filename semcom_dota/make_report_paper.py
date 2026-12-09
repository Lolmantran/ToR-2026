"""'pdf result/DOTA_Paper_Simulation_Results.pdf': every simulation result for the paper.

Reads results_paper/experiments.json (run_experiments.py), the training histories and
the figures from make_paper_figures.py (run first). Same look as make_report_dota.py.
"""
import os, json
import numpy as np
from PIL import Image
import build_chips

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results_paper')
OUT_DIR = os.path.join(HERE, 'pdf result')
R = json.load(open(os.path.join(RES, 'experiments.json')))
H_CLS = json.load(open(os.path.join(RES, 'history_cls_deit_s_clean.json')))
H_RIC = json.load(open(os.path.join(RES, 'history_jscc_rician.json')))
CM = json.load(open(os.path.join(build_chips.OUT_DIR, 'manifest.json')))
SNRS = R['snr']; j = {s: SNRS.index(s) for s in SNRS}
CLS = R['classes']
NAME = {'djscc_rician': 'Deep-JSCC (Rician-trained)', 'djscc_awgn': 'Deep-JSCC (AWGN-trained)',
        'jpeg_ldpc': 'JPEG + LDPC 1/2 + 16-QAM', 'jpeg_ideal': 'JPEG + ideal code (bound)',
        'jpeg_qpsk': 'JPEG Q73 + uncoded QPSK'}
SCH = [s for s in NAME if s in R['awgn']]
HAS_ADAPT = 'acc_jscc' in R['awgn'][SCH[0]]
acc = lambda ch, s, snr, v='clean': 100 * R[ch][s][f'acc_{v}'][j[snr]]
bacc = lambda ch, s, snr, v='clean': 100 * R[ch][s][f'bacc_{v}'][j[snr]]
psnr = lambda ch, s, snr: R[ch][s]['psnr'][j[snr]]
ssim = lambda ch, s, snr: R[ch][s]['ssim'][j[snr]]
DIG = ['jpeg_ldpc', 'jpeg_ideal', 'jpeg_qpsk']
best_dig = lambda ch, snr, f: max(f(ch, s, snr) for s in DIG)
clean = R['clean']['clean']; clean_tta = R['clean']['clean_tta']

# ── PDF ─────────────────────────────────────────────────────────────────────────
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image as RLImage, HRFlowable, PageBreak, KeepTogether)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

C_DARK = colors.HexColor('#2C3E50'); C_TEAL = colors.HexColor('#16A085')
C_LIGHT = colors.HexColor('#ECF0F1'); C_WHITE = colors.white
styles = getSampleStyleSheet()
def st(name, base='Normal', **kw): return ParagraphStyle(name, parent=styles[base], **kw)
S_TITLE = st('T', 'Title', fontSize=20, textColor=C_DARK, spaceAfter=4, alignment=TA_CENTER)
S_SUB = st('S', 'Normal', fontSize=12, textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=4, leading=15)
S_META = st('M', 'Normal', fontSize=9.5, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=3)
S_BODY = st('B', 'Normal', fontSize=10, textColor=colors.HexColor('#2C2C2C'), leading=15,
            spaceAfter=6, alignment=TA_JUSTIFY)
S_BUL = st('BL', 'Normal', fontSize=10, textColor=colors.HexColor('#2C2C2C'), leading=15,
           leftIndent=15, spaceAfter=3)
S_CAP = st('CAP', 'Normal', fontSize=8.5, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=9)
S_NOTE = st('N', 'Normal', fontSize=9.5, textColor=colors.HexColor('#0B5345'), leading=14,
            spaceAfter=6, alignment=TA_JUSTIFY, backColor=colors.HexColor('#E8F6F1'),
            borderPad=8, leftIndent=4, rightIndent=4)
S_WARN = st('W', 'Normal', fontSize=9.5, textColor=colors.HexColor('#7B241C'), leading=14,
            spaceAfter=6, alignment=TA_JUSTIFY, backColor=colors.HexColor('#FDEDEC'),
            borderPad=8, leftIndent=4, rightIndent=4)
S_CELL = st('C', 'Normal', fontSize=9, leading=11.5, textColor=colors.HexColor('#2C2C2C'))

def body(t): return Paragraph(t, S_BODY)
def bullet(t): return Paragraph(f'&#8226;&nbsp; {t}', S_BUL)
def cap(t): return Paragraph(f'<i>{t}</i>', S_CAP)
def note(t, s=S_NOTE): return Paragraph(t, s)
def sp(n=6):
    s = Spacer(1, n); s.keepWithNext = True
    return s
S_SUBH = ParagraphStyle('SH', parent=S_BODY, keepWithNext=1)
def sub(t): return Paragraph(f'<b>{t}</b>', S_SUBH)
def box(title, color=C_TEAL):
    tbl = Table([[Paragraph(f'<b>{title}</b>', st('BX', 'Normal', fontSize=11, textColor=C_WHITE))]],
                colWidths=[17 * cm])
    tbl.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), color),
        ('LEFTPADDING', (0, 0), (-1, -1), 10), ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    tbl.keepWithNext = True
    return tbl
def dtable(header, rows, widths):
    data = [[Paragraph(f'<b>{h}</b>', st('H', 'Normal', fontSize=9, leading=11, textColor=C_WHITE))
             for h in header]]
    data += [[Paragraph(str(v), S_CELL) for v in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), C_TEAL),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [C_LIGHT, C_WHITE]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CCCCCC')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)]))
    return t
def fig(name, width=16.5 * cm):
    p = os.path.join(RES, name)
    w, h = Image.open(p).size
    return RLImage(p, width=width, height=width * h / w)
def bold_max(vals, fmt):
    m = max(vals)
    return [f'<b>{fmt(v)}</b>' if v == m else fmt(v) for v in vals]

TAB_SNRS = [s for s in (-12, -6, 0, 6, 12, 18, 24) if s in SNRS]

def scheme_table(ch, f, fmt, title_unit):
    rows = []
    for snr in TAB_SNRS:
        rows.append([f'{snr} dB'] + bold_max([f(ch, s, snr) for s in SCH], fmt))
    w = (17 - 2.0) / len(SCH)
    return dtable([f'SNR ({title_unit})'] + [NAME[s].replace(' (', '<br/>(') for s in SCH], rows,
                  [2.0 * cm] + [w * cm] * len(SCH))

n_tr, n_va, n_te = (CM['splits'][s]['n'] for s in ('train', 'val', 'test'))
story = [
    Paragraph('ToR Project — Paper Simulation Results', S_TITLE),
    Paragraph('Deep-JSCC for Satellite Image Transmission and Object Recognition (DOTA-v1.0)', S_SUB),
    sp(4),
    Paragraph('Grayscale Deep-JSCC, c = 4 &nbsp;|&nbsp; AWGN and Rician fading (K = 0.1) &nbsp;|&nbsp; '
              'DeiT-Small object classifier, 15 classes', S_META),
    Paragraph('Prepared for: Supervisor&nbsp;&nbsp;|&nbsp;&nbsp;Author: Nam Khanh Tran'
              '&nbsp;&nbsp;|&nbsp;&nbsp;October 2026', S_META),
    sp(4), HRFlowable(width='100%', thickness=1.5, color=C_TEAL), sp(8),
    body('This report collects every simulation result for the paper\'s simulation sections, '
         'following the setting of the reference satellite-to-ground paper (Entropy, 2025): '
         'DOTA-v1.0 imagery, its 15 object classes, Rician fading with K = 0.1, SNRs from -12 dB, '
         'and a JPEG + LDPC + 16-QAM baseline. Two tasks are measured on held-out scenes: how well '
         'the image is reconstructed (PSNR, SSIM) and whether the object in it can still be '
         'recognised by a classifier at the receiver (accuracy).'),
]

# 1. Setup
story += [box('1.  Simulation setup'), sp(8),
    dtable(['Item', 'Setting'], [
        ['Dataset', f'DOTA-v1.0 training split (1,411 scenes), split by scene 80/10/10; '
                    f'grayscale (BT.601)'],
        ['Image task', f'96&#215;96 patches tiled from the scenes; results on {R["n_patch"]:,} random '
                       f'test patches'],
        ['Recognition task', f'one 96&#215;96 chip per labelled object (box + 15% margin): '
                             f'{n_tr:,} train / {n_va:,} val / {n_te:,} test chips, 15 classes'],
        ['Bandwidth', f'k = {R["k_symbols"]:,} complex symbols per image for every scheme '
                      f'(bandwidth ratio k/n = {R["k_symbols"] / 9216:.3f} complex symbols per pixel), '
                      f'except the uncoded JPEG reference'],
        ['Channels', f'AWGN; Rician block fading with K = {R["rician_k"]} (one gain per image, '
                     f'perfect CSI at the receiver only, MMSE equalisation)'],
        ['SNR', f'E<sub>s</sub>/N<sub>0</sub> per complex symbol, the same definition for every '
                f'scheme; {SNRS[0]} to {SNRS[-1]} dB in 3 dB steps'],
        ['Deep-JSCC', 'grayscale Deep-JSCC, bottleneck c = 4; AWGN model trained at 22 dB; Rician '
                      f'model fine-tuned from it for {len(H_RIC)} epochs, SNR drawn per image from '
                      '-10 to 16 dB'],
        ['Classifier', f'DeiT-Small (ImageNet-pretrained) fine-tuned on clean chips, {len(H_CLS)} '
                       f'epochs; a second copy additionally fine-tuned on Deep-JSCC outputs'
                       f'{"" if HAS_ADAPT else " (not available)"}'],
        ['Lost images', f'a digital image that is lost or does not decode is replaced by a flat '
                        f'image at the mean grey level ({R["fill_grey"]})'],
    ], [3.2 * cm, 13.8 * cm]), sp(6),
    sub('Baselines'),
    bullet(f'<b>{NAME["jpeg_ldpc"]}</b>: the reference paper\'s pipeline. JPEG at the best quality '
           f'that fits 2 information bits per symbol in k symbols (mean quality '
           f'{R["uses"]["jpeg_ldpc_q_chip"]:.0f} for chips, {R["uses"]["jpeg_ldpc_q_patch"]:.0f} for '
           f'patches). Simulated at bit level: four codewords of the IEEE 802.16e rate-1/2 LDPC code '
           f'(n = 2,304) per image, interleaved, Gray 16-QAM, exact LLRs and sum-product belief '
           f'propagation (50 iterations); the JPEG file is rebuilt from the decoded bits and decoded.'),
    bullet(f'<b>{NAME["jpeg_ideal"]}</b>: JPEG sent with a hypothetical capacity-achieving code in '
           f'k symbols, an upper bound for any JPEG-based digital link. Only the entropy-coded '
           f'data is counted (the receiver is assumed to know the JPEG tables). With fading, the '
           f'transmitter does not know h, so it picks one rate; the rate back-off is chosen per SNR '
           f'with hindsight on the test images, which favours this baseline.'),
    bullet(f'<b>{NAME["jpeg_qpsk"]}</b>: the baseline used in the earlier reports. It needs '
           f'{R["uses"]["jpeg_qpsk_chip"]:,.0f} symbols per chip and {R["uses"]["jpeg_qpsk_patch"]:,.0f} '
           f'per patch, i.e. {R["uses"]["jpeg_qpsk_chip"] / R["k_symbols"]:.1f}&#215; and '
           f'{R["uses"]["jpeg_qpsk_patch"] / R["k_symbols"]:.1f}&#215; the bandwidth of the other '
           f'schemes.'),
    sp(4),
    note('<b>SNR definition corrected.</b> The Deep-JSCC channel inherited from the reference code '
         'adds noise for an SNR 3.01 dB higher than its label, while the JPEG baseline did not. In the '
         'earlier STL-10 and DOTA reports, Deep-JSCC therefore had a 3 dB advantage in every comparison '
         'with JPEG ("19 dB" there is 22 dB here). All results in this report use one definition '
         '(E<sub>s</sub>/N<sub>0</sub> per complex symbol) for every scheme. The USRP hardware results '
         'are unaffected.', S_WARN)]

# 2. Classifier
order = np.argsort([-CM['splits']['train']['per_class'][c] for c in CLS])
story += [box('2.  The classifier on clean chips'), sp(8),
    body(f'Before any channel, the fine-tuned DeiT-Small recognises the held-out test chips with '
         f'<b>{100 * clean["acc"]:.2f}%</b> overall accuracy and <b>{100 * clean["balanced_acc"]:.2f}%</b> '
         f'class-balanced accuracy (mean of the 15 per-class accuracies). Averaging its predictions '
         f'over the 8 rotations and flips of each chip gives {100 * clean_tta["acc"]:.2f}% / '
         f'{100 * clean_tta["balanced_acc"]:.2f}%. For comparison, the reference paper reports '
         f'74.18% overall accuracy for its system at -12 dB (no clean-image figure is given).'),
    dtable(['Class', 'Train chips', 'Test chips', 'Accuracy', 'Accuracy (8-view)'],
        [[CLS[i], f'{CM["splits"]["train"]["per_class"][CLS[i]]:,}', f'{CM["splits"]["test"]["per_class"][CLS[i]]:,}',
          f'{100 * clean["per_class"][i]:.1f}%', f'{100 * clean_tta["per_class"][i]:.1f}%'] for i in order] +
        [['<b>All</b>', f'<b>{n_tr:,}</b>', f'<b>{n_te:,}</b>', f'<b>{100 * clean["acc"]:.2f}%</b>',
          f'<b>{100 * clean_tta["acc"]:.2f}%</b>']],
        [4.4 * cm, 3.0 * cm, 3.0 * cm, 3.2 * cm, 3.4 * cm]),
    cap('Classes sorted by training count. The rarest classes have under 20 test chips, so their '
        'accuracies move in steps of about 6%.')]

# 3. Reconstruction
story += [PageBreak(), box('3.  Image reconstruction over the channel'), sp(8),
    fig('fig_psnr.png'), cap(f'Mean PSNR of {R["n_patch"]:,} test patches. Equal bandwidth '
                             f'({R["k_symbols"]:,} symbols) except the dotted uncoded-JPEG curve.'),
    fig('fig_ssim.png'), cap('Mean SSIM of the same patches.'),
    sub('PSNR (dB), Rician fading K = 0.1'), scheme_table('rician', psnr, lambda v: f'{v:.2f}', 'Rician'), sp(6),
    sub('PSNR (dB), AWGN'), scheme_table('awgn', psnr, lambda v: f'{v:.2f}', 'AWGN'), sp(6),
    sub('SSIM, Rician fading K = 0.1'), scheme_table('rician', ssim, lambda v: f'{v:.3f}', 'Rician'),
    cap('Best value in each row in bold.')]

# 4. Recognition
story += [sp(10), box('4.  Object recognition over the channel'), sp(8),
    body('Each test chip is sent over the channel and the received image is classified by the '
         'DeiT-Small trained on clean chips (solid and dashed lines). For Deep-JSCC, the dash-dot '
         'lines use the classifier that was also fine-tuned on Deep-JSCC outputs.' if HAS_ADAPT else
         'Each test chip is sent over the channel and the received image is classified by the '
         'DeiT-Small trained on clean chips.'),
    fig('fig_accuracy.png'), cap(f'Overall accuracy on all {R["n_chip"]:,} test chips. Dotted black: '
                                 'accuracy on clean chips (no channel).'),
    sub('Overall accuracy (%), Rician fading K = 0.1'), scheme_table('rician', acc, lambda v: f'{v:.1f}', 'Rician'), sp(6),
    sub('Overall accuracy (%), AWGN'), scheme_table('awgn', acc, lambda v: f'{v:.1f}', 'AWGN'), sp(4)]
if HAS_ADAPT:
    rows = [[f'{snr} dB'] + [f'{acc(ch, s, snr):.1f} &#8594; <b>{acc(ch, s, snr, "jscc"):.1f}</b>'
                             for ch in ('rician', 'awgn') for s in ('djscc_rician', 'djscc_awgn') if s in R[ch]]
            for snr in TAB_SNRS]
    story += [sub('Effect of adapting the classifier to Deep-JSCC outputs (accuracy %, clean-trained &#8594; adapted)'),
              dtable(['SNR', 'Rician:<br/>Rician-trained JSCC', 'Rician:<br/>AWGN-trained JSCC',
                      'AWGN:<br/>Rician-trained JSCC', 'AWGN:<br/>AWGN-trained JSCC'], rows,
                     [2.0 * cm] + [3.75 * cm] * 4), sp(4)]
story += [fig('fig_balanced_accuracy.png'), cap('Class-balanced accuracy (mean of per-class accuracies).'),
          fig('fig_per_class.png', 16 * cm),
          cap('Per-class accuracy at 0 dB on the Rician channel, against the clean-chip accuracy. The '
              'digital schemes score highly on "plane" only because a lost image (flat grey) is always '
              'labelled "plane".')]

# 5. Examples
story += [box('5.  What the receiver sees'), sp(8), fig('fig_examples.png', 17 * cm),
          cap('Test chips over the Rician channel. Lost digital images appear as flat grey.')]

# 6. Findings
V = 'jscc' if HAS_ADAPT else 'clean'          # Deep-JSCC is read with the adapted classifier,
dacc = lambda ch, d, x: max(acc(ch, d, x), acc(ch, d, x, V))   # digital with the better of the two
KEY = [x for x in (-12, -6, 0, 6, 12) if x in SNRS]
dj_r = {x: acc('rician', 'djscc_rician', x, V) for x in SNRS}
ahead_all = all(dj_r[x] > max(dacc('rician', d, x) for d in DIG) for x in SNRS)
psnr_ahead = [x for x in SNRS if psnr('rician', 'djscc_rician', x) > max(psnr('rician', d, x) for d in DIG)]
dj_a = {x: max(acc('awgn', m, x, V) for m in ('djscc_awgn', 'djscc_rician')) for x in SNRS}
a_only = [x for x in SNRS if dj_a[x] > max(dacc('awgn', d, x) for d in DIG) + 1]
ldpc_on = min(x for x in SNRS if acc('awgn', 'jpeg_ldpc', x) > 50)
adapt_gain = {x: acc('rician', 'djscc_rician', x, 'jscc') - acc('rician', 'djscc_rician', x) for x in SNRS} if HAS_ADAPT else {}
fl = 100 * R['rician']['jpeg_ldpc']['acc_clean'][0]
story += [box('6.  Key findings', C_DARK), sp(8),
    bullet('<b>Fading channel (the reference paper\'s setting).</b> Over Rician K = 0.1, Deep-JSCC '
           'recognises ' + ', '.join(f'<b>{dj_r[x]:.1f}%</b>' for x in KEY) + ' of objects at '
           + ', '.join(f'{x}' for x in KEY) + ' dB; the reference JPEG + LDPC + 16-QAM pipeline reaches '
           + ', '.join(f'{dacc("rician", "jpeg_ldpc", x):.1f}%' for x in KEY) + '. '
           + ('Deep-JSCC is ahead of every digital scheme, including the ideal-code bound, at every SNR '
              f'from {SNRS[0]} to {SNRS[-1]} dB.' if ahead_all else '')),
    bullet('<b>Why fading hurts the digital links.</b> A digital image is either decoded or lost: in a '
           'deep fade the whole JPEG is gone, even with an ideal code, because the transmitter does not '
           'know the fade. Deep-JSCC degrades instead of failing, so it also has the higher PSNR at '
           + (f'{psnr_ahead[0]} to {psnr_ahead[-1]} dB' if psnr_ahead else 'no SNR') + ' on the fading channel.'),
    bullet(f'<b>AWGN.</b> With no fading, a good channel code works well once the SNR is high enough: '
           f'JPEG + LDPC decodes from {ldpc_on} dB and then matches Deep-JSCC\'s accuracy (about 97%), '
           f'with higher PSNR. Deep-JSCC is clearly ahead of every digital scheme only at '
           + ', '.join(f'{x}' for x in a_only) + f' dB, e.g. {dj_a[0]:.1f}% against '
           f'{dacc("awgn", "jpeg_ideal", 0):.1f}% for the ideal-code bound at 0 dB and {dj_a[-6]:.1f}% '
           f'against {max(dacc("awgn", d, -6) for d in DIG):.1f}% at -6 dB, where every digital link fails.'),
    bullet(f'<b>Pixel quality is not task quality.</b> At 0 dB on AWGN the ideal-code bound reconstructs '
           f'the patches {psnr("awgn", "jpeg_ideal", 0) - psnr("awgn", "djscc_rician", 0):.1f} dB better '
           f'than Deep-JSCC, yet recognises fewer objects ({dacc("awgn", "jpeg_ideal", 0):.1f}% vs '
           f'{acc("awgn", "djscc_rician", 0, V):.1f}%, Rician-trained Deep-JSCC). This is the case for '
           f'evaluating a semantic system by its task.'),
    bullet(f'<b>Lost images.</b> Failed digital links sit at {fl:.1f}%: the receiver\'s flat grey '
           f'image is always labelled "plane", and planes are {fl:.1f}% of the test chips.'),
    bullet(f'<b>Robust vs specialised Deep-JSCC.</b> The Rician-trained model (trained over -10 to 16 dB) '
           f'is far better at low SNR but saturates at {psnr("awgn", "djscc_rician", SNRS[-1]):.1f} dB PSNR, '
           f'while the AWGN model trained at 22 dB reaches {psnr("awgn", "djscc_awgn", SNRS[-1]):.1f} dB; '
           f'both reach about 97% accuracy at high SNR.'),
    bullet(f'<b>Classifier.</b> {100 * clean["acc"]:.2f}% overall and {100 * clean["balanced_acc"]:.2f}% '
           f'class-balanced accuracy on clean test chips, 15 classes.')]
if HAS_ADAPT:
    g = max(adapt_gain, key=adapt_gain.get)
    story += [bullet(f'<b>Adapting only the receiver.</b> Fine-tuning the classifier on Deep-JSCC outputs '
                     f'(transmitter unchanged) raises Rician accuracy by up to {adapt_gain[g]:.1f} points '
                     f'(at {g} dB: {acc("rician", "djscc_rician", g):.1f}% &#8594; '
                     f'{acc("rician", "djscc_rician", g, "jscc"):.1f}%), while accuracy on clean chips barely '
                     f'changes ({100 * clean["acc"]:.2f}% &#8594; {100 * R["clean"]["jscc"]["acc"]:.2f}%).')]
story += [sp(2), cap('Deep-JSCC accuracies in this section use the receiver-adapted classifier; digital '
                     'schemes use whichever of the two classifiers scores higher.' if HAS_ADAPT else '')]

# 7. Assets + limitations
story += [sp(6), box('7.  Files for the paper and caveats'), sp(8),
    bullet('Figures as vector PDF and PNG: <font face="Courier">results_paper/fig_*.pdf</font>; every '
           'curve as CSV: <font face="Courier">results_paper/csv/</font> (one row per SNR).'),
    bullet('Raw numbers: <font face="Courier">results_paper/experiments.json</font>; code: '
           '<font face="Courier">run_paper_pipeline.py</font> reproduces everything (checkpointed).'),
    sp(4),
    note('<b>Caveats to state in the paper.</b> (1) The LDPC baseline uses one code rate and '
         'modulation (no adaptive coding). (2) The ideal-code bound counts only the JPEG entropy-coded data and '
         'uses a back-off chosen with hindsight; no real digital system reaches it. (3) Results are '
         'from one training run each; the rarest classes have fewer than 20 test chips. (4) The '
         'reference paper uses 1024&#215;1024 RGB images and oriented boxes; this work uses '
         'grayscale 96&#215;96 chips of the horizontal boxes, so absolute accuracies are not directly '
         'comparable.')]

os.makedirs(OUT_DIR, exist_ok=True)
doc = SimpleDocTemplate(os.path.join(OUT_DIR, 'DOTA_Paper_Simulation_Results.pdf'), pagesize=A4,
                        topMargin=1.6 * cm, bottomMargin=1.6 * cm, leftMargin=2.0 * cm,
                        rightMargin=2.0 * cm, title='DOTA Paper Simulation Results', author='Nam Khanh Tran')
doc.build(story)
print('Wrote', os.path.join(OUT_DIR, 'DOTA_Paper_Simulation_Results.pdf'))
