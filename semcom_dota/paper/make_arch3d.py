"""3D-style architecture figure of the grayscale Deep JSCC (Fig. 2 of the paper).

Every layer is drawn as a stack of feature-map sheets. Each sheet is a REAL activation map of
that layer for one DOTA test image (the most active channels), shown in perspective; deeper
stacks mean more channels and smaller sheets mean lower resolution. The input, the transmitted
and received symbols (fading-trained model, Rician K = 0.1 at 6 dB) and the output are real too.

    python paper/make_arch3d.py   ->  paper/figs/fig_architecture.png
"""
import os, sys, math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib.transforms import Affine2D
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'deep_jscc'))
import build_chips, channels
import train_classifier

plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix'})
W = 3.5
SNR_DEMO = 6

# ── real data: one test image through the fading-trained model, with activations ─
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
train_classifier.DEV = DEV
from gray_model import DeepJSCC_Gray
m = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0).to(DEV).eval()
m.load_state_dict(torch.load(os.path.join(train_classifier.CKPT_DIR, 'dota_gray_c4_rician_q2_best.pth'), map_location=DEV,
                             weights_only=False)['state_dict'])
for name_, mod_ in [('conv5', m.jscc.encoder.conv5)]: pass
chips, labels, _ = build_chips.load('test')
idx = int(np.flatnonzero(labels == build_chips.CLASSES.index('plane'))[3])
x = torch.from_numpy(np.array(chips[idx:idx + 2])).float().div(255).unsqueeze(1).to(DEV)
acts = {}
mods = {'adapter': m.adapter, **{f'conv{i}': getattr(m.jscc.encoder, f'conv{i}') for i in range(1, 6)},
        **{f'tconv{i}': getattr(m.jscc.decoder, f'tconv{i}') for i in range(1, 6)}}
for name, mod in mods.items():
    mod.register_forward_hook(lambda mod, i, o, name=name: acts.__setitem__(name, o[0].detach().cpu().numpy()))
torch.manual_seed(3)
with torch.no_grad():
    z = channels.quantize_latent(m.jscc.encoder(m.adapter(x)), 2)
    h = channels.rician_gain(2, 0.1, np.random.default_rng(11), DEV)
    zr, _ = channels.jscc_channel(z, SNR_DEMO, 'rician', 0.1, h)
    xr = m.jscc.decoder(zr).mean(1)
c = z.shape[1] // 2
tx = torch.complex(z[0, :c], z[0, c:]).flatten().cpu().numpy()
rx = torch.complex(zr[0, :c], zr[0, c:]).flatten().cpu().numpy()
scale = np.sqrt(np.mean(np.abs(tx) ** 2)); tx, rx = tx / scale, rx / scale
img_in = x[0, 0].cpu().numpy(); img_out = xr[0].cpu().numpy()


def top_maps(name, n):
    """The n most active channels of a layer, each normalised to [0, 1]."""
    a = acts[name]
    order = np.argsort(a.reshape(len(a), -1).std(1))[::-1][:n]
    out = []
    for ch in sorted(order):
        f = a[ch]; lo, hi = np.percentile(f, 1), np.percentile(f, 99)
        out.append(np.clip((f - lo) / (hi - lo + 1e-9), 0, 1) ** 0.7)   # mild gamma: sparse maps stay visible
    return out


# ── drawing helpers ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(W, 2.75))
ax.set_xlim(0, 100); ax.set_ylim(0, 78); ax.set_aspect('equal'); ax.axis('off')
ANG = math.radians(38)
DEPTH = 0.42                                   # receding-axis shortening
CM_ENC = LinearSegmentedColormap.from_list('enc', ['#0B2545', '#1F618D', '#AED6F1', '#F4F9FD'])
CM_DEC = LinearSegmentedColormap.from_list('dec', ['#0B3D2E', '#1E8449', '#ABEBC6', '#F3FCF6'])
SIZE = {96: 17.0, 48: 11.0, 24: 7.0}
N_SHEETS = {1: 1, 3: 3, 8: 4, 16: 5, 32: 6}


def sheet(img, x0, y0, s, cmap, edge='#1B2631', lw=0.3, z=2):
    """One feature map drawn on a receding parallelogram with lower-left corner (x0, y0)."""
    dx, dy = DEPTH * s * math.cos(ANG), DEPTH * s * math.sin(ANG)
    A = Affine2D(np.array([[dx, 0, x0], [dy, s, y0], [0, 0, 1]]))
    ax.imshow(img, cmap=cmap, vmin=0, vmax=1, extent=(0, 1, 0, 1), origin='upper',
              transform=A + ax.transData, interpolation='bilinear', zorder=z)
    ax.add_patch(Polygon([(x0, y0), (x0 + dx, y0 + dy), (x0 + dx, y0 + s + dy), (x0, y0 + s)], closed=True,
                         fc='none', ec=edge, lw=lw, zorder=z + 0.5))
    return dx, dy


def stack(maps, x0, yc, sp, cmap, top_lab, bot_lab):
    """A stack of feature-map sheets; the front sheet is on the left."""
    s = SIZE[sp]
    dx, dy = DEPTH * s * math.cos(ANG), DEPTH * s * math.sin(ANG)
    y0 = yc - (s + dy) / 2
    step = 0.95 if sp == 24 else 1.25
    n = len(maps)
    for j in reversed(range(n)):                # back sheets first
        sheet(maps[j], x0 + j * step, y0, s, cmap, z=2 + (n - j) * 0.01)
    right = x0 + (n - 1) * step + dx
    xc = (x0 + right) / 2
    ax.text(xc, y0 + s + dy + 0.8, top_lab, ha='center', va='bottom', fontsize=5.5, linespacing=1.0)
    ax.text(xc, y0 - 0.8, bot_lab, ha='center', va='top', fontsize=5.0, color='#34495E', linespacing=1.0)
    return right


def constellation(pts, x0, y0, size, title, color):
    ia = ax.inset_axes([x0, y0, size, size], transform=ax.transData)
    ia.scatter(pts.real, pts.imag, s=(5 if len(np.unique(np.round(pts, 4))) < 50 else 0.25), c=color, alpha=0.55, lw=0,
               rasterized=True)
    lim = 3.2
    ia.set_xlim(-lim, lim); ia.set_ylim(-lim, lim); ia.set_aspect('equal')
    ia.axhline(0, color='#AAB7B8', lw=0.3); ia.axvline(0, color='#AAB7B8', lw=0.3)
    ia.set_xticks([]); ia.set_yticks([])
    for sp_ in ia.spines.values(): sp_.set_linewidth(0.4); sp_.set_color('#2C3E50')
    ax.text(x0 + size / 2, y0 + size + 0.8, title, ha='center', va='bottom', fontsize=5.5, linespacing=1.0)


def arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=4.5, lw=0.5, color='#2C3E50'))


GAP, TIGHT = 2.6, 1.9
# ── encoder row ────────────────────────────────────────────────────────────────
yE = 54
ax.text(0.5, 77.5, 'Encoder $f_\\theta$ (satellite)', fontsize=6.8, style='italic', va='top')
xc = stack([img_in], 0.8, yE, 96, 'gray', 'Input $\\mathbf{x}$', '96$\\times$96$\\times$1')
enc = [('adapter', 3, 96, 'Adapter\n1$\\times$1', '96$^2\\times$3', GAP),
       ('conv1', 16, 48, 'Conv 5$\\times$5\n/2', '48$^2\\times$16', GAP),
       ('conv2', 32, 24, 'Conv\n/2', '24$^2\\times$32', GAP),
       ('conv3', 32, 24, 'Conv', '24$^2\\times$32', TIGHT),
       ('conv4', 32, 24, 'Conv', '24$^2\\times$32', TIGHT),
       ('conv5', 8, 24, 'Conv\n2$B$', '24$^2\\times$8', TIGHT)]
for name, ch, sp, lab, sub, gap in enc:
    arrow(xc + 0.4, xc + gap, yE)
    xc = stack(top_maps(name, N_SHEETS[ch]), xc + gap + 0.3, yE, sp, CM_ENC, lab, sub)
arrow(xc + 0.4, xc + GAP + 1.0, yE); xc += GAP + 1.4
constellation(tx, xc, yE - 7.5, 15, 'Quantizer\n(16-QAM)', '#E67E22')
xcon = xc + 7.5

# ── channel ────────────────────────────────────────────────────────────────────
ax.add_patch(FancyArrowPatch((xcon, yE - 10.5), (xcon, 30.5), arrowstyle='-|>', mutation_scale=5, lw=0.6,
                             color='#C0392B'))
ax.plot([0.5, 99.5], [39.6, 39.6], color='#BDC3C7', lw=0.4, ls=(0, (3, 2)), zorder=0)
ax.text(xcon + 1.8, 39.6, 'Wireless channel\n(fading + noise)', ha='left', va='center', fontsize=5.5,
        color='#C0392B', linespacing=1.05, bbox=dict(fc='white', ec='none', pad=0.6))

# ── decoder row (data flows right to left) ─────────────────────────────────────
yD = 15
ax.text(0.5, 38.6, 'Decoder $g_\\phi$ (ground station)', fontsize=6.8, style='italic', va='top')
constellation(rx, xcon - 7.5, yD - 7.5, 15, 'Received $\\hat{\\mathbf{z}}$\n(MMSE)', '#C0392B')
dec = [('tconv5', 3, 96, 'TConv $\\times$2\nsigmoid', '96$^2\\times$3'), ('tconv4', 16, 48, 'TConv\n$\\times$2', '48$^2\\times$16'),
       ('tconv3', 32, 24, 'TConv', '24$^2\\times$32'), ('tconv2', 32, 24, 'TConv', '24$^2\\times$32'),
       ('tconv1', 32, 24, 'TConv', '24$^2\\times$32')]
xc = stack([img_out], 0.8, yD, 96, 'gray', '', 'Output $\\hat{\\mathbf{x}}$')
for k_, (name, ch, sp, lab, sub) in enumerate(dec):
    gap = GAP if k_ < 2 else TIGHT
    arrow(xc + gap, xc + 0.4, yD)
    xc = stack(top_maps(name, N_SHEETS[ch]), xc + gap + 0.3, yD, sp, CM_DEC, lab, sub)
arrow(xcon - 7.8, xc + 0.4, yD)

out = os.path.join(HERE, 'figs', 'fig_architecture.png')
fig.savefig(out, dpi=600, bbox_inches='tight', pad_inches=0.02)
print('wrote', out, '| decoder row ends at x =', round(xc, 1), '| constellation at', round(xcon, 1))
