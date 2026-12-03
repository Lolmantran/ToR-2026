"""Build deepjscc_dota_full.ipynb: train grayscale Deep-JSCC on the full DOTA
training split with the STL-10 recipe.

    python make_notebook_full.py                  # write the notebook (does not run it)
    python make_notebook_full.py --eval-only      # TRAIN=False: evaluate the saved checkpoint
    python make_notebook_full.py --smoke OUT      # SMOKE=True copy at OUT, for testing
"""
import sys
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Deep-JSCC on the full DOTA training split (grayscale)

Same setup as the STL-10 grayscale models (`train_c.py --gray --batch 64 --lr 1e-3
--wd 0 --clip 0.5 --warmup 5 --sched plateau --epochs 200`), trained from scratch on
aerial imagery instead.

* **Data:** all 1,411 DOTA-v1.0 training scenes, grayscale, cut into 96x96 patches.
  Scenes (not patches) are split 80 / 10 / 10 into train / val / test, so test patches
  come from scenes the model never saw. Near-uniform patches (mostly open sea) are
  dropped. The first run builds the patch files (a one-off CPU job over ~10 GB of
  PNGs); later runs reuse them.
* **Epochs:** each epoch draws 105,000 random training patches, the size of the STL-10
  training set, so an epoch costs about the same as on STL-10 and the full patch pool
  is covered across epochs.
* **Stopping:** early stop after 50 epochs without a 0.02 dB validation gain, or 200
  epochs. There is no PSNR target auto-stop: the STL-10 target (about 30 dB) means
  nothing on this data.
* **Interruptions:** the last epoch is checkpointed; re-run the notebook and training
  continues from there (`RESUME = True`). Set `TRAIN = False` to skip training and
  only evaluate the saved best checkpoint.

**Run it with the project `.venv` kernel** (CUDA PyTorch on the RTX 4060). The system
Python has a CPU-only PyTorch and would be far too slow.
""")

code(r"""
import os, sys, io, math, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path.cwd()                                  # semcom_dota/
JSCC_DIR = ROOT.parent / 'deep_jscc'
sys.path.insert(0, str(JSCC_DIR)); sys.path.insert(0, str(ROOT))
from gray_model import DeepJSCC_Gray
import build_patches
from prepare_gray import to_gray

SMOKE = False           # True: tiny end-to-end test (a dozen small scenes, 2 short epochs)
TRAIN = True            # False: skip training and only evaluate the saved best checkpoint

# model and channel
C = 4                   # bottleneck width: k = 24*24*C complex symbols per 96x96 patch
SNR_TRAIN = 19.0
CHANNEL = 'AWGN'
FROM_SCRATCH = True     # as on STL-10; False starts from the STL-10 grayscale model

# training recipe, identical to the STL-10 runs
N_PER_EPOCH = 105_000   # random training patches per epoch (the STL-10 training-set size)
N_VAL = 8_000           # fixed validation subset, as on STL-10
BATCH = 64
LR, WARMUP = 1e-3, 5    # linear warm-up from LR/10 over the first 5 epochs
WD = 0.0                # weight decay > 0 caps PSNR near 23 dB with this [0,1]-scale loss
CLIP = 0.5
PLATEAU = dict(factor=0.5, patience=15, min_lr=1e-5)     # on validation MSE
EPOCHS = 200
PATIENCE, MIN_DELTA = 50, 0.02
RESUME = True
SEED = 42

PATCH_DIR = build_patches.OUT_DIR
TAG = f'dota_gray_c{C}_snr{int(SNR_TRAIN)}_{CHANNEL}'
if SMOKE:
    PATCH_DIR = str(ROOT / 'data' / 'dota_v1' / 'patches_smoke')
    N_PER_EPOCH, N_VAL, EPOCHS, TAG = 512, 128, 2, TAG + '_smoke'
CKPT_DIR = ROOT / 'checkpoints'
RES_DIR = ROOT / ('results_full_smoke' if SMOKE else 'results_full')
CKPT_DIR.mkdir(exist_ok=True); RES_DIR.mkdir(exist_ok=True)
CKPT_BEST, CKPT_LAST = CKPT_DIR / f'{TAG}_best.pth', CKPT_DIR / f'{TAG}_last.pth'
LOG_PATH = RES_DIR / f'train_{TAG}.log'

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(SEED); np.random.seed(SEED)
print('device:', torch.cuda.get_device_name(0) if DEVICE == 'cuda'
      else 'CPU (select the .venv kernel for the GPU)')
""")

md("## 1. Patches (built once, then reused)")

code(r"""
if SMOKE:
    img_dir = build_patches.IMG_DIR
    small = sorted(os.listdir(img_dir), key=lambda f: os.path.getsize(os.path.join(img_dir, f)))
    manifest = build_patches.build(PATCH_DIR, scenes=[f[:-4] for f in small[:12]])
else:
    manifest = build_patches.build(PATCH_DIR)
train_p, val_all, test_p = (build_patches.load(s, PATCH_DIR) for s in ('train', 'val', 'test'))
for s in ('train', 'val', 'test'):
    m = manifest['splits'][s]
    print(f'{s:5s}: {len(m["scenes"]):4d} scenes, {m["n_patches"]:,} patches')
print(f'one epoch = {min(N_PER_EPOCH, len(train_p)):,} random training patches '
      f'({100 * min(N_PER_EPOCH, len(train_p)) / len(train_p):.0f}% of the pool)')
""")

code(r"""
class Patches(Dataset):
    # (1, 96, 96) uint8 patches read on demand from the memory-mapped patch file
    def __init__(self, arr, idx=None):
        self.arr, self.idx = arr, np.arange(len(arr)) if idx is None else idx
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.arr[self.idx[i]]))[None]

val_idx = np.sort(np.random.default_rng(SEED).choice(len(val_all), min(N_VAL, len(val_all)),
                                                     replace=False))
train_set = Patches(train_p)
train_loader = DataLoader(train_set, batch_size=BATCH, sampler=RandomSampler(
    train_set, num_samples=min(N_PER_EPOCH, len(train_set))))
val_loader = DataLoader(Patches(val_all, val_idx), batch_size=256)
test_loader = DataLoader(Patches(test_p), batch_size=256)
""")

md("## 2. Model")

code(r"""
def load_stl10_gray(c=C):
    m = DeepJSCC_Gray(c=c, channel_type=CHANNEL, snr=SNR_TRAIN).to(DEVICE)
    ck = torch.load(JSCC_DIR / 'checkpoints' / f'stl10_v2gray_c{c}_demo_snr19_AWGN_best.pth',
                    map_location=DEVICE, weights_only=False)
    m.load_state_dict(ck['state_dict'])
    return m

model = (DeepJSCC_Gray(c=C, channel_type=CHANNEL, snr=SNR_TRAIN).to(DEVICE) if FROM_SCRATCH
         else load_stl10_gray())
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', **PLATEAU)
hist = {'epoch': [], 'train_psnr': [], 'val_psnr': [], 'lr': []}
start_epoch, best, since = 1, 0.0, 0
if RESUME and CKPT_LAST.exists():
    ck = torch.load(CKPT_LAST, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['optimizer'])
    sched.load_state_dict(ck['scheduler'])
    hist, best, since, start_epoch = ck['history'], ck['best_psnr'], ck['since'], ck['epoch'] + 1
    print(f'resuming after epoch {ck["epoch"]} (best val {best:.2f} dB)')
JSCC_USES = 2 * 24 * 24 * C      # real channel uses per patch (k complex = 2k real symbols)
print(f'c={C}: k = {24 * 24 * C:,} complex symbols = {JSCC_USES:,} real channel uses per patch '
      f'| {sum(p.numel() for p in model.parameters()):,} parameters')
""")

md("## 3. Training")

code(r"""
def psnr(mse):
    return 10 * math.log10(1.0 / mse)       # images on the [0, 1] scale

@torch.no_grad()
def evaluate(m, loader, snr):
    m.eval(); m.change_channel(CHANNEL, snr)
    tot, n = 0.0, 0
    for b in loader:
        x = b.float().to(DEVICE) / 255.0
        tot += F.mse_loss(m(x), x.repeat(1, 3, 1, 1), reduction='sum').item()
        n += x.numel() * 3
    m.change_channel(CHANNEL, SNR_TRAIN)
    return psnr(tot / n)

def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, 'a') as f:
        f.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}\n')

def save(path, epoch):
    torch.save({'state_dict': model.state_dict(), 'optimizer': opt.state_dict(),
                'scheduler': sched.state_dict(), 'c': C, 'snr_train': SNR_TRAIN,
                'channel': CHANNEL, 'epoch': epoch, 'best_psnr': best, 'since': since,
                'history': hist}, path)

if TRAIN:
    t0, stop = time.time(), 'max epochs'
    for ep in range(start_epoch, EPOCHS + 1):
        if ep <= WARMUP:
            for g in opt.param_groups:
                g['lr'] = LR * (0.1 + 0.9 * ep / WARMUP)
        model.train(); tot, n = 0.0, 0
        for b in train_loader:
            x = b.float().to(DEVICE) / 255.0
            loss = F.mse_loss(model(x), x.repeat(1, 3, 1, 1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            tot += loss.item() * len(x); n += len(x)
        vp = evaluate(model, val_loader, SNR_TRAIN)
        lr = opt.param_groups[0]['lr']
        hist['epoch'].append(ep); hist['train_psnr'].append(psnr(tot / n))
        hist['val_psnr'].append(vp); hist['lr'].append(lr)
        since = 0 if vp > best + MIN_DELTA else since + 1
        is_best = vp > best
        if is_best:
            best = vp; save(CKPT_BEST, ep)
        if ep > WARMUP:
            sched.step(10 ** (-vp / 10))        # validation MSE, as on STL-10
        save(CKPT_LAST, ep)
        log(f'epoch {ep:3d} {"*" if is_best else " "} train {hist["train_psnr"][-1]:.2f} dB  '
            f'val {vp:.2f} dB  best {best:.2f}  no_gain {since:2d}  lr {lr:.1e}  '
            f'({(time.time() - t0) / 60:.1f} min)')
        if since >= PATIENCE:
            stop = f'no {MIN_DELTA} dB gain in {PATIENCE} epochs'; break
    log(f'stopped: {stop}; best val {best:.2f} dB; checkpoint {CKPT_BEST.name}')
else:
    print(f'TRAIN = False: no training; evaluating {CKPT_BEST.name} '
          f'(best val {best:.2f} dB, {len(hist["epoch"])} epochs trained so far)')

json.dump(hist, open(RES_DIR / f'history_{TAG}.json', 'w'), indent=2)
model.load_state_dict(torch.load(CKPT_BEST, map_location=DEVICE, weights_only=False)['state_dict'])
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(hist['epoch'], hist['train_psnr'], label='train (with channel noise)')
ax.plot(hist['epoch'], hist['val_psnr'], label='validation')
ax.set_xlabel('epoch'); ax.set_ylabel(f'PSNR (dB) at {SNR_TRAIN:.0f} dB SNR')
ax.set_title(f'Deep-JSCC c={C} on DOTA (grayscale)'); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig(RES_DIR / 'training_curve.png', dpi=150); plt.show()
""")

md(r"""
## 4. PSNR vs channel SNR (held-out test scenes)

Compared against the STL-10 grayscale model used as-is and JPEG (quality 73) sent as
uncoded BPSK. A JPEG patch that no longer decodes counts as 0 dB, the same convention
as the STL-10 paper; the decode rate is printed alongside.
""")

code(r"""
SNRS = [0, 2, 4, 7, 10, 13, 16, 19, 22, 25]
JPEG_Q, N_JPEG = 73, (40 if SMOKE else 500)

def jpeg_bytes(img):
    buf = io.BytesIO(); Image.fromarray(img, 'L').save(buf, 'JPEG', quality=JPEG_Q)
    return buf.getvalue()

def jpeg_bpsk(img, snr, rng):
    bits = np.unpackbits(np.frombuffer(jpeg_bytes(img), np.uint8))
    noisy = 2.0 * bits - 1 + rng.standard_normal(bits.size) * math.sqrt(10 ** (-snr / 10))
    try:
        out = np.array(Image.open(io.BytesIO(np.packbits(noisy > 0).tobytes())).convert('L'))
        return out if out.shape == img.shape else None
    except Exception:
        return None

def psnr_u8(a, b):
    return 10 * math.log10(255 ** 2 / np.mean((a.astype(np.float64) - b) ** 2))

baseline = load_stl10_gray().eval()
rng = np.random.default_rng(SEED)
jpeg_sub = np.array(test_p[np.sort(rng.choice(len(test_p), min(N_JPEG, len(test_p)), replace=False))])
jpeg_uses = 8 * np.mean([len(jpeg_bytes(p)) for p in jpeg_sub])     # BPSK: one use per bit

curves = {'snr': SNRS, 'dota': [], 'stl10': [], 'jpeg': [], 'jpeg_ok': []}
print(f'{"SNR":>4} {"DOTA-trained":>13} {"STL-10 only":>12} {"JPEG+BPSK":>10} {"JPEG decodes":>13}')
for s in SNRS:
    curves['dota'].append(evaluate(model, test_loader, s))
    curves['stl10'].append(evaluate(baseline, test_loader, s))
    rec = [jpeg_bpsk(p, s, rng) for p in jpeg_sub]
    curves['jpeg'].append(float(np.mean([psnr_u8(p, r) if r is not None else 0.0
                                         for p, r in zip(jpeg_sub, rec)])))
    curves['jpeg_ok'].append(sum(r is not None for r in rec) / len(jpeg_sub))
    print(f'{s:4d} {curves["dota"][-1]:11.2f} dB {curves["stl10"][-1]:10.2f} dB '
          f'{curves["jpeg"][-1]:8.2f} dB {100 * curves["jpeg_ok"][-1]:11.0f} %')
json.dump(curves, open(RES_DIR / f'psnr_vs_snr_{TAG}.json', 'w'), indent=2)
print(f'\nchannel uses per patch: Deep-JSCC {JSCC_USES:,} | JPEG+BPSK {jpeg_uses:,.0f} '
      f'on average ({jpeg_uses / JSCC_USES:.1f}x)')

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(SNRS, curves['dota'], 'o-', label=f'Deep-JSCC c={C}, trained on DOTA')
ax.plot(SNRS, curves['stl10'], 's--', label=f'Deep-JSCC c={C}, STL-10 only')
ax.plot(SNRS, curves['jpeg'], 'x--', color='#B03A2E', label=f'JPEG Q{JPEG_Q} + BPSK')
ax.axvline(SNR_TRAIN, color='gray', ls=':', lw=1)
ax.set_xlabel('channel SNR (dB)'); ax.set_ylabel('PSNR (dB)')
ax.set_title(f'DOTA test scenes (grayscale, {CHANNEL})')
ax.grid(alpha=0.3); ax.legend(loc='lower right')
plt.tight_layout(); plt.savefig(RES_DIR / 'psnr_vs_snr.png', dpi=150); plt.show()
""")

md("## 5. What the receiver sees")

code(r"""
@torch.no_grad()
def transmit(m, patches_u8, snr):
    m.eval(); m.change_channel(CHANNEL, snr)
    x = torch.from_numpy(np.asarray(patches_u8)[:, None]).float().to(DEVICE) / 255.0
    y = m(x).mean(dim=1).clamp(0, 1).cpu().numpy()      # average the 3 output channels
    m.change_channel(CHANNEL, SNR_TRAIN)
    return np.round(y * 255).astype(np.uint8)

sample = np.array(test_p[np.sort(np.random.default_rng(SEED).choice(
    len(test_p), min(2000, len(test_p)), replace=False))])
order = np.argsort([p.std() for p in sample])
examples = sample[order[[int(q * (len(order) - 1)) for q in (0.25, 0.5, 0.75, 0.9)]]]
LOW_SNR = 4
cols = [('original', examples),
        (f'STL-10 only @ {SNR_TRAIN:.0f} dB', transmit(baseline, examples, SNR_TRAIN)),
        (f'DOTA-trained @ {SNR_TRAIN:.0f} dB', transmit(model, examples, SNR_TRAIN)),
        (f'DOTA-trained @ {LOW_SNR} dB', transmit(model, examples, LOW_SNR))]
fig, axes = plt.subplots(len(examples), len(cols), figsize=(12, 12))
for j, (title, imgs) in enumerate(cols):
    for i in range(len(examples)):
        ax = axes[i, j]; ax.imshow(imgs[i], cmap='gray', vmin=0, vmax=255); ax.axis('off')
        ax.set_title(title if j == 0 else f'{title}\n{psnr_u8(examples[i], imgs[i]):.1f} dB',
                     fontsize=9)
plt.tight_layout(); plt.savefig(RES_DIR / 'example_patches.png', dpi=150); plt.show()
""")

code(r"""
# A region of a held-out test scene (one containing a plane if possible), sent as
# separate 96x96 patches at a low SNR. Failed JPEG patches are shown black.
SNR_DEMO = 8
label_dir = Path(build_patches.IMG_DIR).parent / 'labelTxt'
def objects(name):
    rows = [l.split() for l in (label_dir / f'{name}.txt').read_text().splitlines()]
    return [r for r in rows if len(r) >= 10]
test_scenes = manifest['splits']['test']['scenes']
scene_name = next((s for s in test_scenes if any(r[8] == 'plane' for r in objects(s))), test_scenes[0])
img = to_gray(np.array(Image.open(Path(build_patches.IMG_DIR) / f'{scene_name}.png').convert('RGB')))
REGION = min(768, min(img.shape) // 96 * 96)
objs = objects(scene_name)
target = next((r for r in objs if r[8] == 'plane'), objs[0] if objs else None)
if target is not None:
    cx = int(np.mean([float(v) for v in target[0:8:2]]))
    cy = int(np.mean([float(v) for v in target[1:8:2]]))
else:
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
x0 = min(max(cx - REGION // 2, 0), img.shape[1] - REGION)
y0 = min(max(cy - REGION // 2, 0), img.shape[0] - REGION)
region = img[y0:y0 + REGION, x0:x0 + REGION]

n = REGION // 96
grid = region.reshape(n, 96, n, 96).transpose(0, 2, 1, 3).reshape(-1, 96, 96)
stitch = lambda t: t.reshape(n, n, 96, 96).transpose(0, 2, 1, 3).reshape(REGION, REGION)
jscc_region = stitch(transmit(model, grid, SNR_DEMO))
demo_rng = np.random.default_rng(SEED)
jpeg_tiles = [jpeg_bpsk(t, SNR_DEMO, demo_rng) for t in grid]
jpeg_region = stitch(np.stack([r if r is not None else np.zeros_like(t)
                               for t, r in zip(grid, jpeg_tiles)]))
jpeg_ok = sum(r is not None for r in jpeg_tiles)

fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
for ax, im, title in zip(axes, [region, jscc_region, jpeg_region],
                         ['original', f'Deep-JSCC (DOTA-trained) @ {SNR_DEMO} dB',
                          f'JPEG + BPSK @ {SNR_DEMO} dB ({jpeg_ok}/{len(grid)} patches decoded)']):
    ax.imshow(im, cmap='gray', vmin=0, vmax=255); ax.axis('off')
    ax.set_title(title if im is region else f'{title}\n{psnr_u8(region, im):.1f} dB')
plt.suptitle(f'{scene_name} (held-out test scene), {REGION}x{REGION} region sent as '
             f'{len(grid)} patches')
plt.tight_layout(rect=[0, 0, 1, 0.93]); plt.savefig(RES_DIR / 'scene_demo.png', dpi=150); plt.show()
""")

md("## 6. Summary")

code(r"""
i19, i7 = SNRS.index(19), SNRS.index(7)
n_ep = hist['epoch'][-1] if hist['epoch'] else 0
print(f'data: {len(train_p):,} train / {len(val_all):,} val / {len(test_p):,} test patches '
      f'from {sum(len(manifest["splits"][s]["scenes"]) for s in manifest["splits"])} scenes')
print(f'training: {n_ep} epochs of {min(N_PER_EPOCH, len(train_p)):,} patches, '
      f'best val {best:.2f} dB at {SNR_TRAIN:.0f} dB SNR')
print(f'test PSNR @ 19 dB: DOTA-trained {curves["dota"][i19]:.2f} dB | STL-10 only '
      f'{curves["stl10"][i19]:.2f} dB | JPEG+BPSK {curves["jpeg"][i19]:.2f} dB')
print(f'test PSNR @  7 dB: DOTA-trained {curves["dota"][i7]:.2f} dB | JPEG+BPSK '
      f'{curves["jpeg"][i7]:.2f} dB ({100 * curves["jpeg_ok"][i7]:.0f}% of JPEG patches decode)')
print(f'channel uses per patch: Deep-JSCC {JSCC_USES:,} vs JPEG+BPSK {jpeg_uses:,.0f}')
print(f'outputs: {RES_DIR.relative_to(ROOT)}/, checkpoint {CKPT_BEST.relative_to(ROOT)}')
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3 (.venv)',
                                 'language': 'python'},
                  'language_info': {'name': 'python'}}

if '--smoke' in sys.argv:
    out = Path(sys.argv[sys.argv.index('--smoke') + 1])
    nb['cells'][1]['source'] = nb['cells'][1]['source'].replace('SMOKE = False', 'SMOKE = True')
else:
    out = HERE / 'deepjscc_dota_full.ipynb'
if '--eval-only' in sys.argv:
    nb['cells'][1]['source'] = nb['cells'][1]['source'].replace('TRAIN = True', 'TRAIN = False')
nbf.write(nb, out)
print('wrote', out)
