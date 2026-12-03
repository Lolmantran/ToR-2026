"""Build deepjscc_dota_gray.ipynb: fine-tune grayscale Deep-JSCC on 10 DOTA scenes.

    python make_notebook.py            # write the notebook
    python make_notebook.py --smoke    # 1-epoch copy in the scratch path given, for testing
"""
import sys
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Deep-JSCC on DOTA aerial images (grayscale, 10 scenes)

First look at Deep-JSCC on satellite/aerial imagery, the scenario for the new paper
(disaster-response imagery sent over a degraded link). Small on purpose: 10 DOTA-v1.0
scenes, converted to grayscale and cut into 96x96 patches.

* **Split by scene:** 8 scenes for training (10% of their patches held out for
  validation), 2 scenes never seen in training for testing.
* **Model:** the STL-10 grayscale Deep-JSCC with bottleneck `c = 4` (the same model
  used in the USRP tests), fine-tuned on DOTA patches. Set `FROM_SCRATCH = True` to
  train from random weights instead.
* **Recipe:** Adam, weight decay 0, gradient clipping 0.5, MSE on the [0, 1] scale,
  AWGN channel at 19 dB during training.
* **Compared against:** the STL-10 model used as-is (zero-shot), and JPEG (quality 73)
  sent as uncoded BPSK.

Runs on CPU in roughly 10 minutes.
""")

code(r"""
import os, sys, io, math, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path.cwd()                                  # semcom_dota/
JSCC_DIR = ROOT.parent / 'deep_jscc'
sys.path.insert(0, str(JSCC_DIR))
from gray_model import DeepJSCC_Gray

GRAY_DIR = ROOT / 'data' / 'dota_v1' / 'gray'
LABEL_DIR = ROOT / 'data' / 'dota_v1' / 'train' / 'labelTxt'
CKPT_DIR, RES_DIR = ROOT / 'checkpoints', ROOT / 'results'
CKPT_DIR.mkdir(exist_ok=True); RES_DIR.mkdir(exist_ok=True)

TRAIN_SCENES = ['P0093', 'P1205', 'P1207', 'P1558', 'P2180', 'P2373', 'P1526', 'P2258']
TEST_SCENES = ['P1144', 'P2418']      # held out: no patch from these is used in training
PATCH = 96
MIN_STD = 3.0          # drop near-uniform patches (mostly open sea in the harbour scenes):
                       # trivially easy to transmit, they would inflate PSNR
C = 4                  # bottleneck width: k = 24*24*C complex symbols per patch
SNR_TRAIN = 19.0
FROM_SCRATCH = False   # False: fine-tune the STL-10 grayscale model; True: random init
EPOCHS = 20
BATCH = 64
LR = 1e-3 if FROM_SCRATCH else 2e-4
WARMUP = 5 if FROM_SCRATCH else 0
WD, CLIP = 0.0, 0.5    # weight decay > 0 caps PSNR near 23 dB with this [0,1]-scale loss
SEED = 42

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(SEED); np.random.seed(SEED)
print('device:', DEVICE)
""")

md("## 1. Data: 10 grayscale DOTA scenes")

code(r"""
Image.MAX_IMAGE_PIXELS = None          # some DOTA scenes exceed PIL's default size limit
scenes = {n: np.array(Image.open(GRAY_DIR / f'{n}.png')) for n in TRAIN_SCENES + TEST_SCENES}

def classes_in(name):
    lines = (LABEL_DIR / f'{name}.txt').read_text().splitlines()
    return sorted({l.split()[8] for l in lines if len(l.split()) >= 10})

fig, axes = plt.subplots(2, 5, figsize=(16, 7))
for ax, n in zip(axes.flat, TRAIN_SCENES + TEST_SCENES):
    img = scenes[n]
    ax.imshow(img, cmap='gray'); ax.axis('off')
    role = 'TEST' if n in TEST_SCENES else 'train'
    ax.set_title(f'{n} ({role})  {img.shape[1]}x{img.shape[0]}\n{", ".join(classes_in(n))}',
                 fontsize=8)
plt.tight_layout(); plt.savefig(RES_DIR / 'scenes.png', dpi=120); plt.show()
""")

code(r"""
def tiles(img, size=PATCH, min_std=MIN_STD):
    h, w = img.shape
    out = [img[y:y + size, x:x + size]
           for y in range(0, h - size + 1, size) for x in range(0, w - size + 1, size)]
    kept = [t for t in out if t.std() >= min_std]
    return np.stack(kept), len(out) - len(kept)

def patches_from(names):
    arrs, dropped = [], 0
    for n in names:
        p, d = tiles(scenes[n]); arrs.append(p); dropped += d
    return np.concatenate(arrs), dropped

train_all, drop_tr = patches_from(TRAIN_SCENES)
test_p, drop_te = patches_from(TEST_SCENES)
perm = np.random.permutation(len(train_all))
n_val = len(train_all) // 10
val_p, train_p = train_all[perm[:n_val]], train_all[perm[n_val:]]
print(f'patches: train {len(train_p):,} | val {len(val_p):,} (same 8 scenes) | '
      f'test {len(test_p):,} (2 held-out scenes)')
print(f'near-uniform patches dropped (mostly open sea): {drop_tr} from train scenes, '
      f'{drop_te} from test scenes')

as_tensor = lambda a: torch.from_numpy(a[:, None])      # (N, 1, 96, 96) uint8
train_loader = DataLoader(TensorDataset(as_tensor(train_p)), batch_size=BATCH, shuffle=True)
val_loader = DataLoader(TensorDataset(as_tensor(val_p)), batch_size=256)
test_loader = DataLoader(TensorDataset(as_tensor(test_p)), batch_size=256)
""")

md("## 2. Model")

code(r"""
def load_stl10_gray(c=C):
    m = DeepJSCC_Gray(c=c, channel_type='AWGN', snr=SNR_TRAIN).to(DEVICE)
    ck = torch.load(JSCC_DIR / 'checkpoints' / f'stl10_v2gray_c{c}_demo_snr19_AWGN_best.pth',
                    map_location=DEVICE, weights_only=False)
    m.load_state_dict(ck['state_dict'])
    return m

baseline = load_stl10_gray().eval()     # STL-10 model used as-is (zero-shot on aerial images)
model = (DeepJSCC_Gray(c=C, channel_type='AWGN', snr=SNR_TRAIN).to(DEVICE) if FROM_SCRATCH
         else load_stl10_gray())
JSCC_USES = 2 * 24 * 24 * C      # real channel uses per patch (k complex = 2k real symbols)
print(f'k = {24 * 24 * C:,} complex symbols = {JSCC_USES:,} real channel uses per '
      f'{PATCH}x{PATCH} patch | {sum(p.numel() for p in model.parameters()):,} parameters')

def psnr(mse):
    return 10 * math.log10(1.0 / mse)       # images on the [0, 1] scale

@torch.no_grad()
def evaluate(m, loader, snr):
    m.eval(); m.change_channel('AWGN', snr)
    tot, n = 0.0, 0
    for (b,) in loader:
        x = b.float().to(DEVICE) / 255.0
        tot += F.mse_loss(m(x), x.repeat(1, 3, 1, 1), reduction='sum').item()
        n += x.numel() * 3
    m.change_channel('AWGN', SNR_TRAIN)
    return psnr(tot / n)

zero_shot_test = evaluate(baseline, test_loader, SNR_TRAIN)
zero_shot_val = evaluate(baseline, val_loader, SNR_TRAIN)
print(f'zero-shot STL-10 model @ {SNR_TRAIN:.0f} dB: val {zero_shot_val:.2f} dB, '
      f'test {zero_shot_test:.2f} dB')
""")

md("## 3. Fine-tune on DOTA patches")

code(r"""
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=3)
ckpt = CKPT_DIR / f'dota_gray_c{C}_snr{int(SNR_TRAIN)}_best.pth'
hist = {'epoch': [], 'train_psnr': [], 'val_psnr': []}
best, t0 = -1.0, time.time()

for ep in range(1, EPOCHS + 1):
    if ep <= WARMUP:
        for g in opt.param_groups:
            g['lr'] = LR * (0.1 + 0.9 * ep / WARMUP)
    model.train(); tot, n = 0.0, 0
    for (b,) in train_loader:
        x = b.float().to(DEVICE) / 255.0
        loss = F.mse_loss(model(x), x.repeat(1, 3, 1, 1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        tot += loss.item() * len(x); n += len(x)
    vp = evaluate(model, val_loader, SNR_TRAIN)
    if ep > WARMUP:
        sched.step(vp)
    hist['epoch'].append(ep); hist['train_psnr'].append(psnr(tot / n)); hist['val_psnr'].append(vp)
    improved = vp > best
    if improved:
        best = vp
        torch.save({'state_dict': model.state_dict(), 'c': C, 'snr_train': SNR_TRAIN,
                    'epoch': ep, 'val_psnr': vp}, ckpt)
    print(f'epoch {ep:2d}  train {hist["train_psnr"][-1]:.2f} dB  val {vp:.2f} dB '
          f'{"*" if improved else " "} lr {opt.param_groups[0]["lr"]:.1e}  '
          f'({(time.time() - t0) / 60:.1f} min)')

train_minutes = (time.time() - t0) / 60
model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False)['state_dict'])
json.dump(hist, open(RES_DIR / 'train_history.json', 'w'), indent=2)
print(f'best val {best:.2f} dB, checkpoint: {ckpt.relative_to(ROOT)}')
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(hist['epoch'], hist['train_psnr'], label='train (with channel noise)')
ax.plot(hist['epoch'], hist['val_psnr'], label='validation')
ax.axhline(zero_shot_val, color='gray', ls='--', label='STL-10 model before fine-tuning (val)')
ax.set_xlabel('epoch'); ax.set_ylabel(f'PSNR (dB) at {SNR_TRAIN:.0f} dB SNR')
ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig(RES_DIR / 'training_curve.png', dpi=150); plt.show()
""")

md(r"""
## 4. PSNR vs channel SNR (held-out test scenes)

JPEG is decoded patch by patch; a patch whose JPEG stream no longer decodes counts as
0 dB, the same convention as the STL-10 paper. The decode success rate is printed
alongside.
""")

code(r"""
SNRS = [0, 2, 4, 7, 10, 13, 16, 19, 22, 25]
JPEG_Q, N_JPEG = 73, 200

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

rng = np.random.default_rng(SEED)
jpeg_sub = test_p[rng.choice(len(test_p), N_JPEG, replace=False)]
mean_jpeg_bytes = np.mean([len(jpeg_bytes(p)) for p in jpeg_sub])

curves = {'snr': SNRS, 'finetuned': [], 'zero_shot': [], 'jpeg': [], 'jpeg_ok': []}
print(f'{"SNR":>4} {"fine-tuned":>11} {"STL-10 only":>12} {"JPEG+BPSK":>10} {"JPEG decodes":>13}')
for s in SNRS:
    curves['finetuned'].append(evaluate(model, test_loader, s))
    curves['zero_shot'].append(evaluate(baseline, test_loader, s))
    rec = [jpeg_bpsk(p, s, rng) for p in jpeg_sub]
    curves['jpeg'].append(float(np.mean([psnr_u8(p, r) if r is not None else 0.0
                                         for p, r in zip(jpeg_sub, rec)])))
    curves['jpeg_ok'].append(sum(r is not None for r in rec) / N_JPEG)
    print(f'{s:4d} {curves["finetuned"][-1]:9.2f} dB {curves["zero_shot"][-1]:10.2f} dB '
          f'{curves["jpeg"][-1]:8.2f} dB {100 * curves["jpeg_ok"][-1]:11.0f} %')
json.dump(curves, open(RES_DIR / 'psnr_vs_snr.json', 'w'), indent=2)
jpeg_uses = 8 * mean_jpeg_bytes    # uncoded BPSK: one real channel use per bit
print(f'\nchannel uses per patch: Deep-JSCC {JSCC_USES:,} | JPEG Q{JPEG_Q} + BPSK '
      f'{jpeg_uses:,.0f} on average ({mean_jpeg_bytes:,.0f} bytes), '
      f'{jpeg_uses / JSCC_USES:.1f}x more bandwidth')

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(SNRS, curves['finetuned'], 'o-', label=f'Deep-JSCC c={C}, fine-tuned on DOTA')
ax.plot(SNRS, curves['zero_shot'], 's--', label=f'Deep-JSCC c={C}, STL-10 only')
ax.plot(SNRS, curves['jpeg'], 'x--', color='#B03A2E', label=f'JPEG Q{JPEG_Q} + BPSK')
ax.axvline(SNR_TRAIN, color='gray', ls=':', lw=1)
ax.set_xlabel('channel SNR (dB)'); ax.set_ylabel('PSNR (dB)')
ax.set_title('DOTA test scenes (grayscale, AWGN)')
ax.grid(alpha=0.3); ax.legend(loc='lower right')
plt.tight_layout(); plt.savefig(RES_DIR / 'psnr_vs_snr.png', dpi=150); plt.show()
""")

md("## 5. What the receiver sees")

code(r"""
@torch.no_grad()
def transmit(m, patches_u8, snr):
    m.eval(); m.change_channel('AWGN', snr)
    x = torch.from_numpy(patches_u8[:, None]).float().to(DEVICE) / 255.0
    y = m(x).mean(dim=1).clamp(0, 1).cpu().numpy()      # average the 3 output channels
    m.change_channel('AWGN', SNR_TRAIN)
    return np.round(y * 255).astype(np.uint8)

order = np.argsort([p.std() for p in test_p])
examples = test_p[order[[int(q * (len(order) - 1)) for q in (0.25, 0.5, 0.75, 0.9)]]]  # detail quantiles
LOW_SNR = 4
cols = [('original', examples),
        (f'STL-10 only @ {SNR_TRAIN:.0f} dB', transmit(baseline, examples, SNR_TRAIN)),
        (f'fine-tuned @ {SNR_TRAIN:.0f} dB', transmit(model, examples, SNR_TRAIN)),
        (f'fine-tuned @ {LOW_SNR} dB', transmit(model, examples, LOW_SNR))]
fig, axes = plt.subplots(len(examples), len(cols), figsize=(12, 12))
for j, (title, imgs) in enumerate(cols):
    for i in range(len(examples)):
        ax = axes[i, j]; ax.imshow(imgs[i], cmap='gray', vmin=0, vmax=255); ax.axis('off')
        ax.set_title(title if j == 0 else f'{title}\n{psnr_u8(examples[i], imgs[i]):.1f} dB',
                     fontsize=9)
plt.tight_layout(); plt.savefig(RES_DIR / 'example_patches.png', dpi=150); plt.show()
""")

md(r"""
A whole 768x768 region of a held-out test scene, sent as 64 separate 96x96 patches at
a low SNR. Failed JPEG patches are shown black.
""")

code(r"""
SNR_DEMO, REGION = 8, 768
scene_name = 'P1144'
img = scenes[scene_name]
plane = next(l.split() for l in (LABEL_DIR / f'{scene_name}.txt').read_text().splitlines()
             if len(l.split()) >= 10 and l.split()[8] == 'plane')
cx = int(np.mean([float(v) for v in plane[0:8:2]])); cy = int(np.mean([float(v) for v in plane[1:8:2]]))
x0 = min(max(cx - REGION // 2, 0), img.shape[1] - REGION)
y0 = min(max(cy - REGION // 2, 0), img.shape[0] - REGION)
region = img[y0:y0 + REGION, x0:x0 + REGION]

n = REGION // PATCH
grid = region.reshape(n, PATCH, n, PATCH).transpose(0, 2, 1, 3).reshape(-1, PATCH, PATCH)
stitch = lambda t: t.reshape(n, n, PATCH, PATCH).transpose(0, 2, 1, 3).reshape(REGION, REGION)

jscc_region = stitch(transmit(model, grid, SNR_DEMO))
demo_rng = np.random.default_rng(SEED)
jpeg_tiles = [jpeg_bpsk(t, SNR_DEMO, demo_rng) for t in grid]
jpeg_region = stitch(np.stack([r if r is not None else np.zeros_like(t)
                               for t, r in zip(grid, jpeg_tiles)]))
jpeg_ok = sum(r is not None for r in jpeg_tiles)

fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
for ax, im, title in zip(axes, [region, jscc_region, jpeg_region],
                         ['original', f'Deep-JSCC (fine-tuned) @ {SNR_DEMO} dB',
                          f'JPEG + BPSK @ {SNR_DEMO} dB ({jpeg_ok}/{len(grid)} patches decoded)']):
    ax.imshow(im, cmap='gray', vmin=0, vmax=255); ax.axis('off')
    ax.set_title(title if im is region else f'{title}\n{psnr_u8(region, im):.1f} dB')
plt.suptitle(f'{scene_name} (held-out test scene), {REGION}x{REGION} region sent as '
             f'{len(grid)} patches')
plt.tight_layout(rect=[0, 0, 1, 0.93]); plt.savefig(RES_DIR / 'scene_demo.png', dpi=150); plt.show()
""")

md("## 6. Numbers for the meeting")

code(r"""
i19, ilow = SNRS.index(19), SNRS.index(7)
print(f'data: 10 DOTA scenes (grayscale) -> {len(train_p):,} train / {len(val_p):,} val / '
      f'{len(test_p):,} test patches of {PATCH}x{PATCH}')
print(f'fine-tuning: {EPOCHS} epochs, {train_minutes:.1f} min on {DEVICE}')
print(f'test PSNR @ 19 dB: STL-10 model {curves["zero_shot"][i19]:.2f} dB -> '
      f'fine-tuned {curves["finetuned"][i19]:.2f} dB '
      f'({curves["finetuned"][i19] - curves["zero_shot"][i19]:+.2f} dB)')
print(f'test PSNR @  7 dB: fine-tuned Deep-JSCC {curves["finetuned"][ilow]:.2f} dB vs '
      f'JPEG+BPSK {curves["jpeg"][ilow]:.2f} dB ({100 * curves["jpeg_ok"][ilow]:.0f}% of JPEG patches decode)')
print(f'channel uses per patch: Deep-JSCC {JSCC_USES:,} vs JPEG+BPSK {jpeg_uses:,.0f} '
      f'({jpeg_uses / JSCC_USES:.1f}x)')
print(f'figures saved in {RES_DIR.relative_to(ROOT)}/')
""")

md(r"""
**Next steps**
* More scenes (the full training split is 1,411 scenes).
* Train at lower SNRs, and add a Rician fading channel (the Entropy 2025 paper uses
  Rician fading over -12 to 15 dB).
* Crop object chips using the DOTA labels and measure classification accuracy on the
  received images (the downstream "semantic" metric).
* Replace uncoded BPSK with an LDPC-coded JPEG baseline.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}}

if '--smoke' in sys.argv:
    out = Path(sys.argv[sys.argv.index('--smoke') + 1])
    src = nb['cells'][1]['source'].replace('EPOCHS = 20', 'EPOCHS = 1')
    nb['cells'][1]['source'] = src
else:
    out = HERE / 'deepjscc_dota_gray.ipynb'
nbf.write(nb, out)
print('wrote', out)
