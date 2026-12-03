"""Cut the DOTA training split into grayscale 96x96 patches, split by scene.

Scenes (not patches) are shuffled into train / val / test, so no test patch comes
from a scene seen in training. Each scene is converted to grayscale (BT.601, the
same formula as the STL-10 work), tiled without overlap, and near-uniform tiles
(mostly open sea) are dropped. Patches are appended to one raw uint8 file per split
and read back with np.memmap, so the ~6 GB of patches never has to fit in RAM.

    python build_patches.py              # full training split (skips if already built)

Output: data/dota_v1/patches/{train,val,test}.u8 and manifest.json
"""
import os, json, time
import numpy as np
from PIL import Image
from prepare_gray import to_gray

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, 'data', 'dota_v1', 'train', 'images')
OUT_DIR = os.path.join(HERE, 'data', 'dota_v1', 'patches')
PATCH, MIN_STD, SEED = 96, 3.0, 42
FRACTIONS = {'train': 0.8, 'val': 0.1, 'test': 0.1}

Image.MAX_IMAGE_PIXELS = None       # DOTA scenes go up to ~12k x 8k pixels


def split_scenes(names, seed=SEED):
    names = sorted(names)
    np.random.default_rng(seed).shuffle(names)
    n_val = max(1, round(FRACTIONS['val'] * len(names)))
    n_test = max(1, round(FRACTIONS['test'] * len(names)))
    return {'test': sorted(names[:n_test]), 'val': sorted(names[n_test:n_test + n_val]),
            'train': sorted(names[n_test + n_val:])}


def scene_patches(path):
    """Grayscale, non-overlapping 96x96 tiles of one scene, near-uniform ones dropped."""
    rgb = np.array(Image.open(path).convert('RGB'))
    h, w = rgb.shape[:2]
    nx, kept, total = w // PATCH, [], 0
    for y in range(0, h - PATCH + 1, PATCH):           # one strip at a time keeps RAM low
        strip = to_gray(rgb[y:y + PATCH, :nx * PATCH])
        tiles = strip.reshape(PATCH, nx, PATCH).transpose(1, 0, 2)
        total += nx
        kept.append(tiles[tiles.reshape(nx, -1).std(axis=1) >= MIN_STD])
    kept = np.concatenate(kept) if kept else np.empty((0, PATCH, PATCH), np.uint8)
    return kept, total


def build(out_dir=OUT_DIR, scenes=None, force=False):
    """Build the patch files unless a complete build with the same settings exists.
    Returns the manifest (split -> scenes and patch counts)."""
    manifest_path = os.path.join(out_dir, 'manifest.json')
    names = scenes or sorted(f[:-4] for f in os.listdir(IMG_DIR) if f.endswith('.png'))
    settings = {'patch': PATCH, 'min_std': MIN_STD, 'seed': SEED, 'n_scenes': len(names)}
    if not force and os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        if manifest.get('settings') == settings:
            print(f'patches already built in {out_dir}')
            return manifest

    os.makedirs(out_dir, exist_ok=True)
    splits = split_scenes(names)
    manifest = {'settings': settings, 'splits': {}}
    t0, done = time.time(), 0
    for split, split_names in splits.items():
        n_kept = n_total = 0
        with open(os.path.join(out_dir, f'{split}.u8'), 'wb') as out:
            for name in split_names:
                kept, total = scene_patches(os.path.join(IMG_DIR, name + '.png'))
                out.write(kept.tobytes())
                n_kept += len(kept); n_total += total; done += 1
                if done % 100 == 0:
                    print(f'  {done}/{len(names)} scenes ({(time.time() - t0) / 60:.1f} min)',
                          flush=True)
        manifest['splits'][split] = {'scenes': split_names, 'n_patches': n_kept,
                                     'n_tiles_before_filter': n_total}
        print(f'{split:5s}: {len(split_names):4d} scenes -> {n_kept:,} patches '
              f'({n_total - n_kept:,} near-uniform tiles dropped)', flush=True)
    with open(manifest_path, 'w') as f:        # written last: marks the build complete
        json.dump(manifest, f, indent=1)
    print(f'done in {(time.time() - t0) / 60:.1f} min')
    return manifest


def load(split, out_dir=OUT_DIR):
    """Memory-mapped (N, 96, 96) uint8 array of one split's patches."""
    with open(os.path.join(out_dir, 'manifest.json')) as f:
        n = json.load(f)['splits'][split]['n_patches']
    return np.memmap(os.path.join(out_dir, f'{split}.u8'), dtype=np.uint8, mode='r',
                     shape=(n, PATCH, PATCH))


if __name__ == '__main__':
    build()
