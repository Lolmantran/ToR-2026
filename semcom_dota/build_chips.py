"""Cut one 96x96 grayscale chip per labelled DOTA object, for the classification task.

Each object's box is enlarged by a 15% margin on every side, made square around its
centre (zero padding where it runs past the scene edge), converted to grayscale
(BT.601) and resized to 96x96, the Deep-JSCC input size. Objects flagged "difficult"
and objects smaller than 10 px are left out. Chips follow the same scene split as the
patches (build_patches.py), so no test chip comes from a training scene.

    python build_chips.py          ->  data/dota_v1/chips/{train,val,test}.u8, .npz, manifest.json
"""
import os, json, time
import numpy as np
from PIL import Image
import build_patches
from prepare_gray import to_gray

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = build_patches.IMG_DIR
LBL_DIR = os.path.join(HERE, 'data', 'dota_v1', 'train', 'labelTxt')
OUT_DIR = os.path.join(HERE, 'data', 'dota_v1', 'chips')
CLASSES = ['plane', 'ship', 'storage-tank', 'baseball-diamond', 'tennis-court',
           'basketball-court', 'ground-track-field', 'harbor', 'bridge', 'large-vehicle',
           'small-vehicle', 'helicopter', 'roundabout', 'soccer-ball-field', 'swimming-pool']
SIZE, MARGIN, MIN_OBJ = 96, 0.15, 10
Image.MAX_IMAGE_PIXELS = None


def objects(name):
    out = []
    for line in open(os.path.join(LBL_DIR, name + '.txt')):
        p = line.split()
        if len(p) < 9 or (len(p) > 9 and p[9] == '1'):
            continue
        q = np.array(p[:8], float).reshape(4, 2)
        out.append((q.min(0), q.max(0), CLASSES.index(p[8])))
    return out


def chip(gray, lo, hi):
    s = max(hi - lo) * (1 + 2 * MARGIN)
    cx, cy = (lo + hi) / 2
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    n = max(1, int(round(s)))
    canvas = np.zeros((n, n), np.uint8)
    h, w = gray.shape
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + n), min(h, y0 + n)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]
    return np.array(Image.fromarray(canvas).resize((SIZE, SIZE), Image.BICUBIC))


def build(force=False):
    path = os.path.join(OUT_DIR, 'manifest.json')
    if os.path.exists(path) and not force:
        print('chips already built'); return json.load(open(path))
    os.makedirs(OUT_DIR, exist_ok=True)
    splits = json.load(open(os.path.join(build_patches.OUT_DIR, 'manifest.json')))['splits']
    manifest, t0, done = {'classes': CLASSES, 'size': SIZE, 'margin': MARGIN,
                          'min_obj': MIN_OBJ, 'splits': {}}, time.time(), 0
    for split in ('train', 'val', 'test'):
        labels, sizes, scenes = [], [], []
        with open(os.path.join(OUT_DIR, f'{split}.u8'), 'wb') as f:
            for name in splits[split]['scenes']:
                objs = [o for o in objects(name) if max(o[1] - o[0]) >= MIN_OBJ]
                done += 1
                if not objs:
                    continue
                gray = to_gray(np.array(Image.open(os.path.join(IMG_DIR, name + '.png')).convert('RGB')))
                for lo, hi, c in objs:
                    f.write(chip(gray, lo, hi).tobytes())
                    labels.append(c); sizes.append(float(max(hi - lo))); scenes.append(name)
                if done % 100 == 0:
                    print(f'  {done} scenes ({(time.time() - t0) / 60:.1f} min)', flush=True)
        np.savez(os.path.join(OUT_DIR, f'{split}.npz'), label=np.array(labels, np.int64),
                 size=np.array(sizes, np.float32), scene=np.array(scenes))
        counts = np.bincount(labels, minlength=len(CLASSES)).tolist()
        manifest['splits'][split] = {'n': len(labels), 'per_class': dict(zip(CLASSES, counts))}
        print(f'{split}: {len(labels):,} chips', flush=True)
    json.dump(manifest, open(path, 'w'), indent=1)
    print(f'done in {(time.time() - t0) / 60:.1f} min')
    return manifest


def load(split):
    m = json.load(open(os.path.join(OUT_DIR, 'manifest.json')))
    n = m['splits'][split]['n']
    x = np.memmap(os.path.join(OUT_DIR, f'{split}.u8'), dtype=np.uint8, mode='r', shape=(n, SIZE, SIZE))
    meta = np.load(os.path.join(OUT_DIR, f'{split}.npz'))
    return x, meta['label'], meta['size']


if __name__ == '__main__':
    m = build()
    for c in CLASSES:
        print(f'{c:20s}' + ''.join(f'{m["splits"][s]["per_class"][c]:8d}' for s in ('train', 'val', 'test')))
