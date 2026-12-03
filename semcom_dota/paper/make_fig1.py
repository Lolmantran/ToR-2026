"""Illustrated system overview (Fig. 1 of the paper), built from real data.

One plane in the held-out test scene P0022 is cut out as a 96x96 object image, encoded by
the fading-trained Deep JSCC, sent over a Rician channel (K = 0.1, 6 dB), decoded, and
classified by the receiver-adapted DeiT-Small; the figure shows the real scene, object image,
transmitted symbols, reconstruction and the classifier's top-3 probabilities.

    python paper/make_fig1.py   ->  paper/figs/fig_system.png
"""
import os, sys, math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch, Rectangle, Ellipse
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'deep_jscc'))
import build_chips, channels, train_classifier
from prepare_gray import to_gray

plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix'})
W, SNR_DEMO, SCENE = 3.5, 6, 'P0022'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
train_classifier.DEV = DEV
Image.MAX_IMAGE_PIXELS = None

# ── real data ───────────────────────────────────────────────────────────────────
gray = to_gray(np.array(Image.open(os.path.join(build_chips.IMG_DIR, SCENE + '.png')).convert('RGB')))
planes = [o for o in build_chips.objects(SCENE) if build_chips.CLASSES[o[2]] == 'plane']
planes = sorted(planes, key=lambda o: max(o[1] - o[0]))
lo, hi, _ = [o for o in planes if 55 <= max(o[1] - o[0]) <= 110][-1]   # a mid-sized plane
chip = build_chips.chip(gray, lo, hi)
cx, cy = (lo + hi) / 2
s_box = max(hi - lo) * (1 + 2 * build_chips.MARGIN)
half = int(2.4 * s_box)
padded = np.pad(gray, half)                                    # objects near the scene border
crop = padded[int(cy):int(cy) + 2 * half, int(cx):int(cx) + 2 * half]

from gray_model import DeepJSCC_Gray
m = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0).to(DEV).eval()
m.load_state_dict(torch.load(os.path.join(train_classifier.CKPT_DIR, 'dota_gray_c4_rician_q2_best.pth'), map_location=DEV,
                             weights_only=False)['state_dict'])
clf = train_classifier.make_model(pretrained=False).to(DEV)
clf.load_state_dict(torch.load(os.path.join(train_classifier.CKPT_DIR, 'cls_deit_s_jscc_best.pth'),
                               map_location=DEV, weights_only=False)['state_dict'])
x = torch.from_numpy(np.stack([chip, chip])).float().div(255).unsqueeze(1).to(DEV)
torch.manual_seed(5)
with torch.no_grad():
    z = channels.quantize_latent(m.jscc.encoder(m.adapter(x)), 2)
    h = channels.rician_gain(2, 0.1, np.random.default_rng(4), DEV)
    zr, _ = channels.jscc_channel(z, SNR_DEMO, 'rician', 0.1, h)
    xr = m.jscc.decoder(zr).mean(1, keepdim=True).clamp(0, 1)
prob = train_classifier.predict(clf, xr[:1])[0].numpy()
top = np.argsort(prob)[::-1][:3]
c = z.shape[1] // 2
tx = torch.complex(z[0, :c], z[0, c:]).flatten().cpu().numpy(); tx /= np.sqrt(np.mean(np.abs(tx) ** 2))
print('classifier top-3:', [(build_chips.CLASSES[i], round(float(prob[i]), 3)) for i in top], '|h|^2 =',
      round(float(h[0].abs() ** 2), 3))

# ── canvas ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(W, 2.26))
ax.set_xlim(0, 100); ax.set_ylim(0, 64.5); ax.set_aspect('equal'); ax.axis('off')
INK = '#2C3E50'


def img(a, x0, y0, s, cmap='gray', edge=INK):
    ax.imshow(a, cmap=cmap, vmin=0, vmax=255 if a.dtype == np.uint8 else 1, extent=(x0, x0 + s, y0, y0 + s), zorder=2)
    ax.add_patch(Rectangle((x0, y0), s, s, fc='none', ec=edge, lw=0.5, zorder=3))


def arrow(p0, p1, color=INK, lw=0.6, ms=5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=color, zorder=4))


def trapezoid(x0, y, w, h_in, h_out, fc, label):
    pts = [(x0, y - h_in / 2), (x0 + w, y - h_out / 2), (x0 + w, y + h_out / 2), (x0, y + h_in / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=INK, lw=0.6, joinstyle='round', zorder=3))
    ax.text(x0 + w / 2, y, label, ha='center', va='center', fontsize=5.0, linespacing=1.1, zorder=4)


def label(xc, y, t, va='bottom', size=5.6, color=INK, **kw):
    ax.text(xc, y, t, ha='center', va=va, fontsize=size, color=color, linespacing=1.05, zorder=5, **kw)


def satellite(xc, yc, s=1.0):
    body = Rectangle((xc - 3 * s, yc - 3 * s), 6 * s, 6 * s, fc='#F5B041', ec=INK, lw=0.5, zorder=3)
    ax.add_patch(body)
    for side in (-1, 1):
        x0 = xc + side * 3.6 * s - (8.5 * s if side < 0 else 0)
        ax.add_patch(Rectangle((x0, yc - 2.2 * s), 8.5 * s, 4.4 * s, fc='#2E86C1', ec=INK, lw=0.5, zorder=3))
        for k in range(1, 4):
            xx = x0 + k * 8.5 * s / 4
            ax.plot([xx, xx], [yc - 2.2 * s, yc + 2.2 * s], color='#AED6F1', lw=0.35, zorder=4)
        ax.plot([x0, x0 + 8.5 * s], [yc, yc], color='#AED6F1', lw=0.35, zorder=4)
        ax.plot([xc + side * 3 * s, xc + side * 3.6 * s], [yc, yc], color=INK, lw=0.6, zorder=3)
    ax.add_patch(Polygon([(xc - 1.6 * s, yc - 3 * s), (xc + 1.6 * s, yc - 3 * s), (xc, yc - 5 * s)],
                         closed=True, fc='#D5D8DC', ec=INK, lw=0.5, zorder=3))


def dish(xc, yb, s=1.0):
    ax.add_patch(Polygon([(xc - 3 * s, yb), (xc + 3 * s, yb), (xc, yb + 6.6 * s)], closed=True, fc='#D5D8DC',
                         ec=INK, lw=0.5, zorder=3))
    t = np.linspace(-1, 1, 40)
    px, py = xc + 6 * s * t, yb + 6.5 * s + 3.2 * s * t ** 2
    ax.add_patch(Polygon(list(zip(px, py)) + [(xc, yb + 6.5 * s + 3.2 * s)][:0], closed=True, fc='#ECF0F1', ec=INK,
                         lw=0.6, zorder=3))
    ax.plot([xc, xc], [yb + 6.5 * s, yb + 11.5 * s], color=INK, lw=0.5, zorder=4)
    ax.add_patch(Ellipse((xc, yb + 11.8 * s), 1.2 * s, 1.2 * s, fc=INK, zorder=4))


# region frames
for y0, hgt, name in ((32.5, 31.5, 'Satellite (transmitter)'), (0.5, 29.5, 'Ground station (receiver)')):
    ax.add_patch(FancyBboxPatch((0.5, y0), 99, hgt, boxstyle='round,pad=0,rounding_size=1.5', fc='#FBFCFC',
                                ec='#AAB7B8', lw=0.5, ls=(0, (3, 2)), zorder=0))
    left = y0 < 10
    ax.text(1.6 if left else 98.6, y0 + hgt - 1.0, name, fontsize=6.0, style='italic', va='top',
            ha='left' if left else 'right', color='#566573')

# ── transmitter row ────────────────────────────────────────────────────────────
yT = 44
img(crop, 2.0, yT - 9.5, 19)
bx = 2.0 + 19 * (0.5 - s_box / 2 / (2 * half)); by = yT - 9.5 + 19 * (0.5 - s_box / 2 / (2 * half))
ax.add_patch(Rectangle((bx, by), 19 * s_box / (2 * half), 19 * s_box / (2 * half), fc='none', ec='#E74C3C',
                       lw=0.7, zorder=4))
label(11.5, yT + 10.3, 'Observed scene')
arrow((21.6, yT), (25.2, yT))
img(chip, 25.6, yT - 6, 12)
label(31.6, yT + 6.8, 'Object image\n96$\\times$96')
arrow((38.2, yT), (41.0, yT))
trapezoid(40.8, yT, 15.2, 15, 9, '#D6EAF8', 'G-D-JSCC\nencoder $f_\\theta$')
arrow((56.3, yT), (58.4, yT))
ia = ax.inset_axes([58.8, yT - 6, 12, 12], transform=ax.transData)
ia.scatter(tx.real, tx.imag, s=6, c='#E67E22', lw=0, rasterized=True)
ia.set_xlim(-3, 3); ia.set_ylim(-3, 3); ia.set_xticks([]); ia.set_yticks([])
ia.axhline(0, color='#AAB7B8', lw=0.3); ia.axvline(0, color='#AAB7B8', lw=0.3)
for sp_ in ia.spines.values(): sp_.set_linewidth(0.5); sp_.set_color(INK)
label(64.8, yT + 6.8, 'Quantized\nlatent (QAM)')
arrow((71.4, yT), (75.5, yT))
satellite(87.5, yT + 1.5, 0.95)

# ── downlink ───────────────────────────────────────────────────────────────────
ys = np.linspace(yT - 4.5, 15.5, 60)
xs = 87.5 + 1.1 * np.sin((ys - ys[0]) * 1.1)
ax.plot(xs, ys, color='#C0392B', lw=0.7, zorder=3)
arrow((xs[-2], ys[-2]), (87.5, 14.2), color='#C0392B', lw=0.7)
ax.text(85.4, 24.0, 'Wireless\nchannel\n(fading\n+ noise)', ha='right', va='center', fontsize=5.3, color='#C0392B',
        linespacing=1.05, zorder=5)

# ── receiver row (right to left) ───────────────────────────────────────────────
yR = 14
dish(87.5, 2.0, 0.95)
arrow((80.5, yR), (77.3, yR))
ax.add_patch(FancyBboxPatch((67.6, yR - 4), 10, 8, boxstyle='round,pad=0.2,rounding_size=1', fc='#E8F6F3',
                            ec=INK, lw=0.6, zorder=3))
label(72.6, yR, 'MMSE\nequaliser', va='center', size=4.9)
arrow((67.2, yR), (65.4, yR))
trapezoid(50.0, yR, 15, 15, 9, '#D5F5E3', 'G-D-JSCC\ndecoder $g_\\phi$')
ax.patches[-1].set_xy([(50.0, yR - 7.5), (65.0, yR - 4.5), (65.0, yR + 4.5), (50.0, yR + 7.5)])
arrow((49.6, yR), (47.4, yR))
img(xr[0, 0].cpu().numpy(), 35.0, yR - 6, 12)
label(41.0, yR + 6.8, 'Output $\\hat{\\mathbf{x}}$')
arrow((34.6, yR), (33.6, yR))
ax.add_patch(FancyBboxPatch((22.6, yR - 5.5), 10.6, 11, boxstyle='round,pad=0.2,rounding_size=1', fc='#FDEBD0',
                            ec=INK, lw=0.6, zorder=3))
label(27.9, yR, 'DeiT-S\nclassifier\n$c_\\psi$', va='center', size=4.9)
arrow((22.2, yR), (21.0, yR))
for j, ci in enumerate(top):
    yy = yR + 4.6 - j * 4.6
    w = 6.0 * prob[ci]
    ax.add_patch(Rectangle((11.6, yy - 1.3), max(w, 0.25), 2.6, fc='#1E8449' if j == 0 else '#ABB2B9', ec='none',
                           zorder=3))
    nm = build_chips.CLASSES[ci].replace('-', ' ').replace('ground track field', 'track field').replace('soccer ball field', 'soccer field')
    ax.text(11.1, yy, nm, ha='right', va='center', fontsize=4.7, zorder=5)
    ax.text(12.0 + max(w, 0.25), yy, f'{100 * prob[ci]:.0f}%', ha='left', va='center', fontsize=4.7, zorder=5)
label(11.0, yR + 7.0, 'Predicted class')

out = os.path.join(HERE, 'figs', 'fig_system.png')
fig.savefig(out, dpi=600, bbox_inches='tight', pad_inches=0.02)
print('wrote', out)
