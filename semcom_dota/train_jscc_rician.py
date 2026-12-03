"""Fine-tune the DOTA c = 4 Deep-JSCC model for a Rician block-fading channel.

Channel as in the reference satellite-to-ground paper (Entropy, 2025): Rician fading with
K = 0.1 (severe multipath), one gain per image, MMSE equalisation with perfect CSI
(channels.py). Every image in a batch gets its own SNR, drawn uniformly from
[SNR_LO, SNR_HI] dB (true Es/N0), so one model covers the whole low-SNR range.
Starts from the AWGN-trained DOTA model; checkpoints every epoch, resumes on re-run.

    python train_jscc_rician.py              # unquantized latent
    python train_jscc_rician.py 2            # quantization-aware fine-tuning, 2 bits per real component (16-QAM)
"""
import os, sys, math, time, json
import numpy as np
import torch, torch.nn.functional as F
import build_patches, channels, gpu_guard

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'deep_jscc'))
from gray_model import DeepJSCC_Gray

DEV = 'cuda'
BITS = int(sys.argv[1]) if len(sys.argv) > 1 else 0
K_RICE, SNR_LO, SNR_HI = 0.1, -10.0, 16.0
EPOCHS, N_PER_EPOCH, N_VAL, BATCH = (12 if BITS else 25), 105_000, 8_000, 64
LR, LR_MIN, CLIP = (1e-4 if BITS else 2e-4), 1e-5, 0.5
VAL_SNRS = [-6, 0, 6, 12]
CKPT_DIR = os.path.join(HERE, 'checkpoints')
TAG = f'dota_gray_c4_rician_q{BITS}' if BITS else 'dota_gray_c4_rician'
INIT = os.path.join(CKPT_DIR, 'dota_gray_c4_rician_best.pth' if BITS else 'dota_gray_c4_snr19_AWGN_best.pth')
BEST, LAST = (os.path.join(CKPT_DIR, f'{TAG}_{s}.pth') for s in ('best', 'last'))
RES_DIR = os.path.join(HERE, 'results_paper')


def forward(m, x, snr, h=None):
    z = channels.quantize_latent(m.jscc.encoder(m.adapter(x)), BITS)
    z, _ = channels.jscc_channel(z, snr, 'rician', K_RICE, h)
    return m.jscc.decoder(z)


@torch.no_grad()
def validate(m, xval):
    m.eval(); g = torch.Generator().manual_seed(0); out = {}
    for s in VAL_SNRS:
        tot = 0.0
        for a in range(0, len(xval), 500):
            xb = xval[a:a + 500]
            torch.manual_seed(a)                               # same noise every epoch
            h = channels.rician_gain(len(xb), K_RICE, np.random.default_rng(a), DEV)
            tot += F.mse_loss(forward(m, xb, s, h), xb.repeat(1, 3, 1, 1), reduction='sum').item()
        out[s] = 10 * math.log10(1 / (tot / (xval.numel() * 3)))
    return out


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    logf = open(os.path.join(RES_DIR, f'train_{TAG}.log'), 'a')
    def log(msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True); logf.write(line + '\n'); logf.flush()

    train = build_patches.load('train')
    val = build_patches.load('val')
    vidx = np.sort(np.random.default_rng(42).choice(len(val), N_VAL, replace=False))
    xval = torch.from_numpy(np.array(val[vidx])).float().div(255).unsqueeze(1).to(DEV)

    m = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0).to(DEV)
    m.load_state_dict(torch.load(INIT, map_location=DEV, weights_only=False)['state_dict'])
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    steps = N_PER_EPOCH // BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps, eta_min=LR_MIN)
    start, best, hist = 1, -1e9, []
    if os.path.exists(LAST):
        ck = torch.load(LAST, map_location=DEV, weights_only=False)
        m.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        start, best, hist = ck['epoch'] + 1, ck['best'], ck['hist']
        log(f'resumed after epoch {ck["epoch"]}')
    else:
        v = validate(m, xval)
        log(f'start ({INIT}, bits={BITS}): ' + '  '.join(f'{s} dB {p:.2f}' for s, p in v.items()))
    log(f'Rician K={K_RICE}, train SNR U[{SNR_LO}, {SNR_HI}] dB, {EPOCHS} epochs x {N_PER_EPOCH:,}')

    for ep in range(start, EPOCHS + 1):
        m.train(); t0 = time.time(); tot = 0.0
        idx = np.random.default_rng().choice(len(train), steps * BATCH, replace=False)
        for it in range(steps):
            b = np.sort(idx[it * BATCH:(it + 1) * BATCH])
            xb = torch.from_numpy(np.array(train[b])).to(DEV).float().div(255).unsqueeze(1)
            snr = torch.empty(len(xb), device=DEV).uniform_(SNR_LO, SNR_HI)
            loss = F.mse_loss(forward(m, xb, snr), xb.repeat(1, 3, 1, 1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP); opt.step(); sched.step()
            tot += loss.item()
            if it % 200 == 0:
                gpu_guard.cool_down(log)
        v = validate(m, xval); score = float(np.mean(list(v.values())))
        hist.append({'epoch': ep, 'train_psnr': 10 * math.log10(1 / (tot / steps)),
                     'val': v, 'val_mean': score, 'lr': opt.param_groups[0]['lr']})
        is_best = score > best; best = max(best, score)
        state = {'state_dict': m.state_dict(), 'epoch': ep, 'K': K_RICE, 'snr_range': [SNR_LO, SNR_HI], 'bits': BITS}
        if is_best: torch.save(state, BEST)
        torch.save({**state, 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'best': best, 'hist': hist}, LAST)
        log(f'epoch {ep:2d}  train {hist[-1]["train_psnr"]:.2f} dB  val ' +
            '  '.join(f'{s}:{p:.2f}' for s, p in v.items()) +
            f'  mean {score:.2f} {"*" if is_best else " "} ({time.time() - t0:.0f} s, GPU {gpu_guard.temperature()} C)')
    json.dump(hist, open(os.path.join(RES_DIR, f'history_{TAG}.json'), 'w'), indent=1)
    log('done')


if __name__ == '__main__':
    main()
