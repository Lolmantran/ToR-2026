"""Fine-tune an ImageNet-pretrained DeiT-Small to classify DOTA object chips (15 classes).

Chips are 96x96 grayscale (build_chips.py); the classifier sees them repeated to 3
channels and upsampled to 224x224. Aerial objects have no "up", so training uses random
90-degree rotations and flips, plus small brightness/contrast jitter. The loss is
label-smoothed cross-entropy with class weights 1/sqrt(class count), because ships
outnumber soccer fields about 90:1.

Variants (--variant):
  clean   trained on clean chips only (the receiver-agnostic classifier)
  jscc    fine-tuned from `clean` on chips sent through the c = 4 Deep-JSCC at a random
          SNR (AWGN and Rician), half of each batch; the task-adapted receiver

Checkpoints every epoch (best + last); re-running resumes from last.

    python train_classifier.py --variant clean
    python train_classifier.py --variant jscc
"""
import os, sys, json, math, time, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import timm
import build_chips, channels, gpu_guard

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'deep_jscc'))
from gray_model import DeepJSCC_Gray

CKPT_DIR = os.path.join(HERE, 'checkpoints')
RES_DIR = os.path.join(HERE, 'results_paper')
ARCH = 'deit_small_patch16_224.fb_in1k'
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
JSCC_CKPTS = {'awgn': os.path.join(CKPT_DIR, 'dota_gray_c4_snr19_AWGN_best.pth'),
              'rician': os.path.join(CKPT_DIR, 'dota_gray_c4_rician_best.pth')}
DEV = 'cuda'


def make_model(pretrained=True):
    return timm.create_model(ARCH, pretrained=pretrained, num_classes=len(build_chips.CLASSES),
                             drop_path_rate=0.1)


def prep(x):
    """(B,1,96,96) in [0,1] -> normalised (B,3,224,224)."""
    x = F.interpolate(x, size=224, mode='bilinear', align_corners=False).repeat(1, 3, 1, 1)
    return (x - MEAN.to(x.device).view(1, 3, 1, 1)) / STD.to(x.device).view(1, 3, 1, 1)


def augment(x):
    k = int(torch.randint(4, (1,)))
    x = torch.rot90(x, k, dims=(2, 3))
    if torch.rand(1) < 0.5: x = x.flip(3)
    b = x.shape[0]
    gain = 1 + 0.2 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
    bias = 0.1 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
    m = x.mean(dim=(2, 3), keepdim=True)
    return ((x - m) * gain + m + bias).clamp(0, 1)


@torch.no_grad()
def predict(model, x_u8, batch=256, tta=False):
    """Logits for uint8 chips (N,96,96) or float tensors (N,1,96,96) in [0,1]."""
    model.eval(); out = []
    for a in range(0, len(x_u8), batch):
        xb = x_u8[a:a + batch]
        xb = (torch.from_numpy(np.asarray(xb)).float().div(255).unsqueeze(1) if not torch.is_tensor(xb) else xb).to(DEV)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if tta:
                lg = sum(model(prep(torch.rot90(v, k, dims=(2, 3)))).float().softmax(1)
                         for v in (xb, xb.flip(3)) for k in range(4)) / 8
            else:
                lg = model(prep(xb)).float().softmax(1)
        out.append(lg.cpu())
    return torch.cat(out)


def scores(prob, y):
    pred = prob.argmax(1).numpy()
    y = np.asarray(y)
    per = [float((pred[y == c] == c).mean()) if (y == c).any() else float('nan')
           for c in range(len(build_chips.CLASSES))]
    return {'acc': float((pred == y).mean()), 'balanced_acc': float(np.nanmean(per)), 'per_class': per}


def load_jscc(channel):
    m = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0).to(DEV).eval()
    m.load_state_dict(torch.load(JSCC_CKPTS[channel], map_location=DEV, weights_only=False)['state_dict'])
    for p in m.parameters(): p.requires_grad_(False)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='clean', choices=['clean', 'jscc'])
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch', type=int, default=128)
    args = ap.parse_args()
    clean = args.variant == 'clean'
    EPOCHS = args.epochs or (8 if clean else 4)
    LR, WD, WARM = (3e-4 if clean else 5e-5), 0.05, (1 if clean else 0)
    tag = f'cls_deit_s_{args.variant}'
    best_p, last_p = (os.path.join(CKPT_DIR, f'{tag}_{s}.pth') for s in ('best', 'last'))
    os.makedirs(RES_DIR, exist_ok=True)
    logf = open(os.path.join(RES_DIR, f'train_{tag}.log'), 'a')
    def log(msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True); logf.write(line + '\n'); logf.flush()

    xtr, ytr, _ = build_chips.load('train'); xva, yva, _ = build_chips.load('val')
    xtr = torch.from_numpy(np.array(xtr)); ytr_t = torch.from_numpy(ytr)
    xva = np.array(xva)
    counts = np.bincount(ytr, minlength=len(build_chips.CLASSES))
    w = torch.tensor(counts, dtype=torch.float32).rsqrt(); w = (w / (w * torch.tensor(counts) / counts.sum()).sum()).to(DEV)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)

    model = make_model(pretrained=clean).to(DEV)
    if not clean:
        model.load_state_dict(torch.load(os.path.join(CKPT_DIR, 'cls_deit_s_clean_best.pth'),
                                         map_location=DEV, weights_only=False)['state_dict'])
        jscc = {ch: load_jscc(ch) for ch in ('awgn', 'rician') if os.path.exists(JSCC_CKPTS[ch])}
        log(f'Deep-JSCC models for noisy chips: {list(jscc)}')
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps_per_epoch = len(xtr) // args.batch
    total = EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, WARM * steps_per_epoch))
                                              * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    start, best, hist = 1, -1.0, []
    if os.path.exists(last_p):
        ck = torch.load(last_p, map_location=DEV, weights_only=False)
        model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        start, best, hist = ck['epoch'] + 1, ck['best'], ck['hist']
        log(f'resumed after epoch {ck["epoch"]} (best val acc {best:.4f})')
    log(f'{tag}: {len(xtr):,} train / {len(xva):,} val chips, epochs {EPOCHS}, lr {LR}, batch {args.batch}')

    for ep in range(start, EPOCHS + 1):
        model.train(); t0 = time.time(); perm = torch.randperm(len(xtr)); tl = tc = n = 0
        for it in range(steps_per_epoch):
            idx = perm[it * args.batch:(it + 1) * args.batch]
            xb = xtr[idx].to(DEV, non_blocking=True).float().div(255).unsqueeze(1)
            yb = ytr_t[idx].to(DEV)
            if not clean:                      # half the batch through Deep-JSCC
                h = len(xb) // 2
                ch = list(jscc)[it % len(jscc)]
                snr = torch.empty(h, device=DEV).uniform_(-6, 22) if ch == 'rician' else \
                      torch.empty(h, device=DEV).uniform_(0, 22)
                with torch.no_grad():
                    xb[:h] = channels.jscc_transmit(jscc[ch], xb[:h], snr, ch).clamp(0, 1)
            xb = augment(xb)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(prep(xb)); loss = crit(out.float(), yb)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item() * len(yb); tc += (out.argmax(1) == yb).sum().item(); n += len(yb)
            if it % 100 == 0:
                gpu_guard.cool_down(log)
        sv = scores(predict(model, xva), yva)
        hist.append({'epoch': ep, 'train_loss': tl / n, 'train_acc': tc / n, 'val_acc': sv['acc'],
                     'val_balanced_acc': sv['balanced_acc'], 'lr': opt.param_groups[0]['lr']})
        is_best = sv['acc'] > best
        best = max(best, sv['acc'])
        state = {'state_dict': model.state_dict(), 'epoch': ep, 'arch': ARCH, 'val': sv}
        if is_best: torch.save(state, best_p)
        torch.save({**state, 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'best': best, 'hist': hist}, last_p)
        log(f'epoch {ep:2d}  loss {tl / n:.3f}  train {tc / n:.4f}  val acc {sv["acc"]:.4f}  '
            f'balanced {sv["balanced_acc"]:.4f}  {"*" if is_best else " "}  ({time.time() - t0:.0f} s, '
            f'GPU {gpu_guard.temperature()} C)')
    json.dump(hist, open(os.path.join(RES_DIR, f'history_{tag}.json'), 'w'), indent=1)
    log('done')


if __name__ == '__main__':
    main()
