"""'pdf result/DOTA_Classifier_Report.pdf': the DOTA object classifier on its own.

How the labels become object chips, how DeiT-Small was fine-tuned, and how well it
recognises the held-out test chips (no channel, no transmission).

    python make_report_classifier.py      (needs checkpoints/cls_deit_s_clean_best.pth)
Writes results_classifier/{analysis.json, *.png} and the PDF.
"""
import os, json
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import build_chips
from train_classifier import make_model, predict, ARCH, CKPT_DIR, DEV

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results_classifier')
OUT_DIR = os.path.join(HERE, 'pdf result')
os.makedirs(RES, exist_ok=True)
CLS = build_chips.CLASSES
NC = len(CLS)
CM_INFO = json.load(open(os.path.join(build_chips.OUT_DIR, 'manifest.json')))
HIST = json.load(open(os.path.join(HERE, 'results_paper', 'history_cls_deit_s_clean.json')))
SIZE_BINS = [(10, 24), (24, 48), (48, 96), (96, 192), (192, 1e9)]

# ── Test-set analysis (cached) ──────────────────────────────────────────────────
A_PATH = os.path.join(RES, 'analysis.json')
x_te, y_te, s_te = build_chips.load('test'); x_te = np.array(x_te)
if os.path.exists(A_PATH):
    A = json.load(open(A_PATH))
else:
    m = make_model(pretrained=False).to(DEV)
    ck = torch.load(os.path.join(CKPT_DIR, 'cls_deit_s_clean_best.pth'), map_location=DEV, weights_only=False)
    m.load_state_dict(ck['state_dict'])
    p1, p8 = predict(m, x_te).numpy(), predict(m, x_te, tta=True).numpy()
    A = {'epoch': ck['epoch'], 'pred': p1.argmax(1).tolist(), 'pred_tta': p8.argmax(1).tolist(),
         'conf': p1.max(1).tolist(), 'n_params': sum(p.numel() for p in m.parameters())}
    json.dump(A, open(A_PATH, 'w'))
pred, pred8, conf = np.array(A['pred']), np.array(A['pred_tta']), np.array(A['conf'])


def metrics(p, y):
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (y, p), 1)
    rec = cm.diagonal() / cm.sum(1).clip(1)
    prec = cm.diagonal() / cm.sum(0).clip(1)
    f1 = 2 * prec * rec / (prec + rec).clip(1e-9)
    return {'cm': cm, 'acc': (p == y).mean(), 'bacc': rec.mean(), 'f1': f1.mean(),
            'rec': rec, 'prec': prec, 'f1c': f1}


M1, M8 = metrics(pred, y_te), metrics(pred8, y_te)
counts = {s: [CM_INFO['splits'][s]['per_class'][c] for c in CLS] for s in ('train', 'val', 'test')}
order = np.argsort(counts['train'])[::-1]

# ── Figures ─────────────────────────────────────────────────────────────────────
def tidy(ax):
    ax.grid(alpha=0.25, lw=0.5)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)

TEAL, BLUE, GREY, DARK = '#16A085', '#2980B9', '#95A5A6', '#2C3E50'

fig, ax = plt.subplots(figsize=(10, 3.6))
w = 0.27
for k, (s, col) in enumerate([('train', DARK), ('val', BLUE), ('test', TEAL)]):
    ax.bar(np.arange(NC) + (k - 1) * w, np.array(counts[s])[order], w, color=col, label=s)
ax.set_yscale('log'); ax.set_ylabel('chips (log scale)')
ax.set_xticks(range(NC)); ax.set_xticklabels([CLS[i] for i in order], rotation=35, ha='right', fontsize=8.5)
ax.legend(fontsize=8.5, ncol=3, frameon=False); tidy(ax); fig.tight_layout()
FIG_COUNTS = os.path.join(RES, 'class_counts.png'); fig.savefig(FIG_COUNTS, dpi=170); plt.close(fig)

ep = [h['epoch'] for h in HIST]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(ep, [100 * h['train_acc'] for h in HIST], 'o-', color=DARK, lw=1.8, ms=4, label='training chips (augmented)')
ax.plot(ep, [100 * h['val_acc'] for h in HIST], 's-', color=TEAL, lw=1.8, ms=4, label='validation: overall accuracy')
ax.plot(ep, [100 * h['val_balanced_acc'] for h in HIST], '^--', color=BLUE, lw=1.6, ms=4, label='validation: class-balanced accuracy')
ax.set_xlabel('epoch'); ax.set_ylabel('accuracy (%)'); ax.set_xticks(ep)
ax.legend(fontsize=8.5, loc='lower right'); tidy(ax); fig.tight_layout()
FIG_TRAIN = os.path.join(RES, 'training.png'); fig.savefig(FIG_TRAIN, dpi=170); plt.close(fig)

cmn = M1['cm'][np.ix_(order, order)] / M1['cm'][order].sum(1, keepdims=True).clip(1)
fig, ax = plt.subplots(figsize=(8.2, 7.2))
im = ax.imshow(100 * cmn, cmap='Greens', vmin=0, vmax=100)
for r in range(NC):
    for c in range(NC):
        v = 100 * cmn[r, c]
        if v >= 0.5:
            ax.text(c, r, f'{v:.0f}', ha='center', va='center', fontsize=7,
                    color='white' if v > 60 else 'black')
lab = [CLS[i] for i in order]
ax.set_xticks(range(NC)); ax.set_xticklabels(lab, rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(NC)); ax.set_yticklabels(lab, fontsize=8)
ax.set_xlabel('predicted class'); ax.set_ylabel('true class')
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label='% of the true class')
fig.tight_layout()
FIG_CM = os.path.join(RES, 'confusion.png'); fig.savefig(FIG_CM, dpi=170); plt.close(fig)

size_rows = []
for lo, hi in SIZE_BINS:
    sel = (s_te >= lo) & (s_te < hi)
    size_rows.append((lo, hi, int(sel.sum()), float((pred[sel] == y_te[sel]).mean()) if sel.any() else float('nan')))
fig, ax = plt.subplots(figsize=(7, 3.2))
labels = [f'{lo}-{int(hi)} px' if hi < 1e8 else f'{lo}+ px' for lo, hi, _, _ in size_rows]
ax.bar(labels, [100 * a for *_, a in size_rows], color=TEAL, width=0.6)
for k, (_, _, n, a) in enumerate(size_rows):
    ax.text(k, 100 * a + 0.3, f'{100 * a:.1f}%\n(n={n:,})', ha='center', va='bottom', fontsize=8)
ax.set_ylim(min(100 * a for *_, a in size_rows) - 8, 102); ax.set_ylabel('accuracy (%)')
ax.set_xlabel('object size (longest side of the box, in scene pixels)'); tidy(ax); fig.tight_layout()
FIG_SIZE = os.path.join(RES, 'accuracy_by_size.png'); fig.savefig(FIG_SIZE, dpi=170); plt.close(fig)

wrong = np.flatnonzero(pred != y_te)
rng = np.random.default_rng(0)
pick = rng.choice(wrong, min(16, len(wrong)), replace=False)
fig, axes = plt.subplots(2, 8, figsize=(13, 4.2))
for a, i in zip(axes.flat, pick):
    a.imshow(x_te[i], cmap='gray', vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([])
    a.set_title(f'true: {CLS[y_te[i]]}\npred: {CLS[pred[i]]}', fontsize=7)
fig.tight_layout()
FIG_WRONG = os.path.join(RES, 'mistakes.png'); fig.savefig(FIG_WRONG, dpi=170); plt.close(fig)

# top confusions (off-diagonal)
off = [(M1['cm'][r, c], CLS[r], CLS[c]) for r in range(NC) for c in range(NC) if r != c and M1['cm'][r, c] > 0]
off.sort(reverse=True)
iv, il = CLS.index('small-vehicle'), CLS.index('large-vehicle')
veh = int(M1['cm'][iv, il] + M1['cm'][il, iv])

# ── PDF ─────────────────────────────────────────────────────────────────────────
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image as RLImage, HRFlowable, KeepTogether)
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
S_SUBH = ParagraphStyle('SH', parent=S_BODY, keepWithNext=1)
S_BUL = st('BL', 'Normal', fontSize=10, textColor=colors.HexColor('#2C2C2C'), leading=15,
           leftIndent=15, spaceAfter=3)
S_CAP = st('CAP', 'Normal', fontSize=8.5, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=9)
S_NOTE = st('N', 'Normal', fontSize=9.5, textColor=colors.HexColor('#0B5345'), leading=14,
            spaceAfter=6, alignment=TA_JUSTIFY, backColor=colors.HexColor('#E8F6F1'),
            borderPad=8, leftIndent=4, rightIndent=4)
S_CELL = st('C', 'Normal', fontSize=9, leading=11.5, textColor=colors.HexColor('#2C2C2C'))

def body(t): return Paragraph(t, S_BODY)
def sub(t): return Paragraph(f'<b>{t}</b>', S_SUBH)
def bullet(t): return Paragraph(f'&#8226;&nbsp; {t}', S_BUL)
def cap(t): return Paragraph(f'<i>{t}</i>', S_CAP)
def note(t): return Paragraph(t, S_NOTE)
def sp(n=6):
    s = Spacer(1, n); s.keepWithNext = True
    return s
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
def fig(path, width=16.5 * cm):
    w, h = Image.open(path).size
    return RLImage(path, width=width, height=width * h / w)
pc = lambda v: f'{100 * v:.1f}%'

n_tr, n_va, n_te = (CM_INFO['splits'][s]['n'] for s in ('train', 'val', 'test'))
best = max(HIST, key=lambda h: h['val_acc'])
story = [
    Paragraph('ToR Project — Progress Report', S_TITLE),
    Paragraph('Object Classifier for DOTA Satellite Imagery (15 classes)', S_SUB), sp(4),
    Paragraph('DeiT-Small fine-tuned on grayscale 96&#215;96 object chips &nbsp;|&nbsp; DOTA-v1.0', S_META),
    Paragraph('Prepared for: Supervisor&nbsp;&nbsp;|&nbsp;&nbsp;Author: Nam Khanh Tran'
              '&nbsp;&nbsp;|&nbsp;&nbsp;October 2026', S_META),
    sp(4), HRFlowable(width='100%', thickness=1.5, color=C_TEAL), sp(8),
    body('The reference satellite-to-ground paper (Entropy, 2025) measures whether the objects in a '
         'received satellite image can still be recognised. This report covers the first part of that: '
         'a classifier that recognises the 15 DOTA object classes from a small grayscale image of each '
         'object. It is trained and tested on clean images; nothing is transmitted yet.'),
    note(f'<b>Result.</b> On {n_te:,} test objects from {len(json.load(open(os.path.join(HERE, "data", "dota_v1", "patches", "manifest.json")))["splits"]["test"]["scenes"])} '
         f'scenes the classifier never saw, it is correct for <b>{pc(M1["acc"])}</b> of objects '
         f'(<b>{pc(M1["bacc"])}</b> averaged over the 15 classes, so rare classes count equally). '
         f'Every class is recognised at least {pc(M1["rec"].min())} of the time.'),
]

# 1. Labels -> chips
story += [box('1.  From DOTA labels to one image per object'), sp(8),
    body('A DOTA scene does not have one label. Every object in it has its own box and class, one line '
         'per object in the scene\'s label file:'),
    Paragraph('<font face="Courier" size="8.5">x1 y1 x2 y2 x3 y3 x4 y4 &nbsp;class &nbsp;difficult</font>'
              '<br/><font face="Courier" size="8.5">1574 3031 1613 3031 1613 3078 1574 3078 '
              '&nbsp;small-vehicle &nbsp;0</font>', st('code', 'Normal', leftIndent=20, spaceAfter=6, leading=12)),
    body('The eight numbers are the corners of the box in scene pixels; "difficult" marks objects that '
         'are tiny, blocked or ambiguous. The 1,411 training-split scenes hold 98,990 labelled objects '
         '(median 23 per scene, up to 1,939).'),
    fig(os.path.join(HERE, 'results_full', 'labels_scene.png'), 16.5 * cm),
    cap('One airport scene with all 203 boxes; the right panel zooms into the red window.'),
    body(f'Each object is cut out as its own image ("chip"): the box is enlarged by 15% on each side, '
         f'made square, converted to grayscale (the same formula as the Deep-JSCC work) and resized to '
         f'96&#215;96, the Deep-JSCC input size. Objects marked difficult or smaller than 10 pixels are '
         f'left out. Scenes are split 80/10/10 into train/validation/test <i>before</i> cutting, so no '
         f'test object comes from a scene used in training.'),
    fig(os.path.join(HERE, 'results_full', 'labels_chips.png'), 17 * cm),
    cap('Four example chips of every class.'),
    dtable(['', 'Train', 'Validation', 'Test'],
           [['Scenes', '1,129', '141', '141'], ['Object chips', f'{n_tr:,}', f'{n_va:,}', f'{n_te:,}']],
           [4 * cm, 4.33 * cm, 4.33 * cm, 4.34 * cm]), sp(6),
    fig(FIG_COUNTS, 16 * cm),
    cap(f'Chips per class (log scale). Ships ({counts["train"][CLS.index("ship")]:,} training chips) '
        f'outnumber soccer-ball fields ({counts["train"][CLS.index("soccer-ball-field")]:,}) about '
        f'{counts["train"][CLS.index("ship")] / counts["train"][CLS.index("soccer-ball-field")]:.0f} to 1.')]

# 2. Model and training
story += [box('2.  Model and training'), sp(8),
    body(f'The classifier is <b>DeiT-Small</b> (Data-efficient Image Transformer, Touvron et al., 2021; '
         f'{A["n_params"] / 1e6:.1f} M parameters), pretrained on ImageNet and fine-tuned on the training '
         f'chips. Starting from a pretrained model is what makes high accuracy possible with a few epochs.'),
    dtable(['Setting', 'Value'], [
        ['Model', f'DeiT-Small, patch 16, ImageNet-1k weights (<font face="Courier">{ARCH}</font>), '
                  f'new 15-class output layer'],
        ['Input', '96&#215;96 grayscale chip, copied to 3 channels and enlarged to 224&#215;224'],
        ['Augmentation', 'random 90&#176; rotation and mirror (aerial objects have no "up"), small '
                         'brightness and contrast changes'],
        ['Class imbalance', 'loss weighted by 1/&#8730;(class count), so rare classes are not ignored'],
        ['Loss', 'cross-entropy with label smoothing 0.1'],
        ['Optimiser', 'AdamW, learning rate 3&#215;10<super>-4</super>, weight decay 0.05, batch 128, '
                      '1-epoch warm-up then cosine decay, gradient clipping 1.0'],
        ['Training', f'{len(HIST)} epochs ({len(HIST) * n_tr:,} chip views); the checkpoint with the best '
                     f'validation accuracy is kept (epoch {A["epoch"]})'],
        ['Hardware', 'RTX 4060 laptop GPU, about 11 minutes per epoch'],
    ], [3.3 * cm, 13.7 * cm]), sp(6),
    fig(FIG_TRAIN, 14 * cm),
    cap(f'Accuracy after each epoch. Validation accuracy rises from {pc(HIST[0]["val_acc"])} after the '
        f'first epoch to {pc(best["val_acc"])}; the class-balanced accuracy from '
        f'{pc(HIST[0]["val_balanced_acc"])} to {pc(HIST[-1]["val_balanced_acc"])}.'),
    body(f'Training and validation accuracy stay close ({pc(HIST[-1]["train_acc"])} vs '
         f'{pc(HIST[-1]["val_acc"])} in the last epoch; the training figure is measured on augmented '
         f'chips), so the model is not over-fitting. The curve is still rising slowly at the end, so more '
         f'epochs could add a little more accuracy.')]

# 3. Results
rows = [[CLS[i], f'{counts["train"][i]:,}', f'{counts["test"][i]:,}', pc(M1['prec'][i]), pc(M1['rec'][i]),
         pc(M1['f1c'][i])] for i in order]
rows.append(['<b>Mean over classes</b>', f'<b>{n_tr:,}</b>', f'<b>{n_te:,}</b>', f'<b>{pc(M1["prec"].mean())}</b>',
             f'<b>{pc(M1["bacc"])}</b>', f'<b>{pc(M1["f1"])}</b>'])
story += [box('3.  Results on the held-out test scenes'), sp(8),
    dtable(['Measure', 'Single view', '8 views (rotations + mirrors averaged)'], [
        ['Overall accuracy', f'<b>{pc(M1["acc"])}</b>', pc(M8['acc'])],
        ['Class-balanced accuracy (mean recall)', f'<b>{pc(M1["bacc"])}</b>', pc(M8['bacc'])],
        ['Macro F1 score', pc(M1['f1']), pc(M8['f1'])],
        ['Validation accuracy (for reference)', pc(best['val_acc']), '-'],
    ], [7 * cm, 4.5 * cm, 5.5 * cm]),
    cap('Averaging the predictions over the 8 rotated and mirrored versions of each chip adds a little '
        'accuracy at 8 times the computing cost.'),
    KeepTogether([sub('Per class'),
    dtable(['Class', 'Train chips', 'Test chips', 'Precision', 'Recall (accuracy)', 'F1'], rows,
           [4.4 * cm, 2.4 * cm, 2.3 * cm, 2.5 * cm, 3.0 * cm, 2.4 * cm]),
    cap('Precision: of the chips predicted as this class, the share that really are. Recall: of the chips '
        'of this class, the share recognised. Roundabout and soccer-ball field have only 17 test chips each, '
        'so one mistake moves their score by about 6%.')]), sp(4),
    fig(FIG_CM, 13.5 * cm),
    cap('Confusion matrix: each row is a true class, each column the predicted class; numbers are % of the '
        'row. The diagonal is the accuracy of each class.'),
    sub('Where the classifier goes wrong'),
    body('The most frequent confusions are between classes that look alike from above: '
         + '; '.join(f'{t} predicted as {p} ({n}&#215;)' for n, t, p in off[:5]) + '. '
         f'Small and large vehicles mixed up with each other account for {veh} of the {len(wrong)} '
         f'mistakes ({pc(veh / len(wrong))}): from above, a van and a large car differ mainly in length, '
         f'and the chip is resized to a fixed size, which removes the absolute scale.'),
    fig(FIG_SIZE, 12 * cm),
    cap('Accuracy against the size of the object in the original scene (every chip is resized to '
        f'96&#215;96). Size matters little: even objects under 24 pixels are recognised '
        f'{pc(size_rows[0][3])} of the time; the weakest band, {size_rows[2][0]}-{int(size_rows[2][1])} px, '
        f'is where most vehicles are.'),
    fig(FIG_WRONG, 16.5 * cm),
    cap(f'Sixteen random test mistakes out of {len(wrong)} ({pc(len(wrong) / n_te)} of the test chips).')]

# 4. Summary
story += [box('4.  Summary and next step', C_DARK), sp(8),
    bullet(f'A pretrained DeiT-Small, fine-tuned for {len(HIST)} epochs on {n_tr:,} grayscale object chips, '
           f'recognises the 15 DOTA classes with <b>{pc(M1["acc"])}</b> accuracy on unseen scenes '
           f'(<b>{pc(M1["bacc"])}</b> class-balanced, {pc(M8["acc"])} with 8-view averaging).'),
    bullet(f'All 15 classes are above {pc(M1["rec"].min())}. {pc(veh / len(wrong))} of the remaining '
           f'mistakes are small vs large vehicles; giving the classifier the object&#8217;s real size (lost '
           f'when the chip is resized) is a simple way to reduce them.'),
    bullet('The chips are the same 96&#215;96 grayscale format as the Deep-JSCC input, so this classifier '
           'can be placed directly at the receiver to measure how well objects survive transmission, the '
           'task metric used by the reference paper. That is the next step.')]

doc = SimpleDocTemplate(os.path.join(OUT_DIR, 'DOTA_Classifier_Report.pdf'), pagesize=A4,
                        topMargin=1.6 * cm, bottomMargin=1.6 * cm, leftMargin=2.0 * cm,
                        rightMargin=2.0 * cm, title='DOTA Classifier Report', author='Nam Khanh Tran')
doc.build(story)
print('Wrote', os.path.join(OUT_DIR, 'DOTA_Classifier_Report.pdf'))
print(f'acc {M1["acc"]:.4f} bacc {M1["bacc"]:.4f} f1 {M1["f1"]:.4f} | tta {M8["acc"]:.4f} {M8["bacc"]:.4f}')
print('min recall', CLS[int(M1['rec'].argmin())], M1['rec'].min(), '| top confusions', off[:5])
print('size', size_rows)
