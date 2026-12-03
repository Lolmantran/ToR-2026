"""Show how DOTA labels work: every object in a scene has its own box and class name.

    python show_labels.py      ->  results_full/labels_scene.png, results_full/labels_chips.png

Label file format (one line per object, pixel coordinates in the full scene):
    x1 y1 x2 y2 x3 y3 x4 y4 class difficult
"""
import os, collections
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from prepare_gray import to_gray

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, 'data', 'dota_v1', 'train', 'images')
LBL_DIR = os.path.join(HERE, 'data', 'dota_v1', 'train', 'labelTxt')
RES = os.path.join(HERE, 'results_full')
Image.MAX_IMAGE_PIXELS = None
CLASSES = ['plane', 'ship', 'storage-tank', 'baseball-diamond', 'tennis-court',
           'basketball-court', 'ground-track-field', 'harbor', 'bridge', 'large-vehicle',
           'small-vehicle', 'helicopter', 'roundabout', 'soccer-ball-field', 'swimming-pool']
CMAP = dict(zip(CLASSES, plt.cm.tab20(np.linspace(0, 1, 20))[:15]))


def read_labels(name):
    objs = []
    for line in open(os.path.join(LBL_DIR, name + '.txt')):
        p = line.split()
        if len(p) >= 9:
            objs.append((np.array(p[:8], float).reshape(4, 2), p[8], len(p) > 9 and p[9] == '1'))
    return objs


def busiest_window(objs, w, h, size):
    """Top-left corner of the size x size window containing the most object classes."""
    best, best_xy = -1, (0, 0)
    centres = [(q.mean(0), c) for q, c, _ in objs]
    for y in range(0, max(1, h - size + 1), size // 4):
        for x in range(0, max(1, w - size + 1), size // 4):
            inside = [c for (cx, cy), c in centres if x <= cx < x + size and y <= cy < y + size]
            score = len(set(inside)) * 1000 + len(inside)
            if score > best:
                best, best_xy = score, (x, y)
    return best_xy


def scene_figure(name='P0022', size=1200):
    rgb = np.array(Image.open(os.path.join(IMG_DIR, name + '.png')).convert('RGB'))
    objs = read_labels(name)
    x0, y0 = busiest_window(objs, rgb.shape[1], rgb.shape[0], size)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.4), gridspec_kw={'width_ratios': [1, 1]})
    axes[0].imshow(rgb, cmap='gray')
    axes[0].add_patch(plt.Rectangle((x0, y0), size, size, fill=False, ec='red', lw=2))
    axes[0].set_title(f'Scene {name}: {rgb.shape[1]:,} x {rgb.shape[0]:,} px, '
                      f'{len(objs)} labelled objects', fontsize=11)
    crop = rgb[y0:y0 + size, x0:x0 + size]
    axes[1].imshow(crop)
    seen = collections.Counter()
    for q, c, _ in objs:
        if (q[:, 0].max() > x0 and q[:, 0].min() < x0 + size and
                q[:, 1].max() > y0 and q[:, 1].min() < y0 + size):
            axes[1].add_patch(Polygon(q - (x0, y0), closed=True, fill=False, ec=CMAP[c], lw=1.6))
            seen[c] += 1
    for x in range(0, size + 1, 96):               # the 96x96 grid Deep-JSCC works on
        axes[1].axvline(x - 0.5, color='white', lw=0.3, alpha=0.5)
        axes[1].axhline(x - 0.5, color='white', lw=0.3, alpha=0.5)
    axes[1].set_xlim(0, size); axes[1].set_ylim(size, 0)
    axes[1].set_title(f'Red window, every box drawn (white grid = 96x96 patches)', fontsize=11)
    handles = [plt.Line2D([], [], color=CMAP[c], lw=3, label=f'{c} ({k})') for c, k in seen.most_common()]
    axes[1].legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9, frameon=False)
    for a in axes: a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    out = os.path.join(RES, 'labels_scene.png'); fig.savefig(out, dpi=130); plt.close(fig)
    return out


def chips_figure(per_class=4, margin=0.15, seed=0):
    """Example object chips (box + margin, made square, grayscale, resized to 96x96)."""
    rng = np.random.default_rng(seed)
    pool = collections.defaultdict(list)
    for f in sorted(os.listdir(LBL_DIR)):
        for q, c, difficult in read_labels(f[:-4]):
            if not difficult:
                pool[c].append((f[:-4], q))
    picks = {c: [pool[c][j] for j in rng.choice(len(pool[c]), per_class, replace=False)] for c in CLASSES}
    cache = {}
    fig, axes = plt.subplots(per_class, 15, figsize=(18, per_class * 1.45))
    for col, c in enumerate(CLASSES):
        for row, (name, q) in enumerate(picks[c]):
            if name not in cache:
                cache = {name: np.array(Image.open(os.path.join(IMG_DIR, name + '.png')).convert('RGB'))}
            img = cache[name]
            (x1, y1), (x2, y2) = q.min(0), q.max(0)
            s = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            box = [int(max(0, cx - s / 2)), int(max(0, cy - s / 2)),
                   int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))]
            chip = to_gray(img[box[1]:box[3], box[0]:box[2]])
            chip = np.array(Image.fromarray(chip).resize((96, 96), Image.BICUBIC))
            ax = axes[row, col]; ax.imshow(chip, cmap='gray', vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(c.replace('-', '-\n', 1) if len(c) > 12 else c, fontsize=8)
    fig.suptitle('One chip per labelled object: the box (plus a margin) cut out, grayscale, '
                 'resized to 96x96, labelled with its class', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(RES, 'labels_chips.png'); fig.savefig(out, dpi=130); plt.close(fig)
    return out


if __name__ == '__main__':
    print(scene_figure())
    print(chips_figure())
