"""All simulation results for the DOTA paper, under one consistent protocol.

SNR is Es/N0 per complex symbol for every scheme (channels.py). Channels: AWGN and Rician
block fading with K = 0.1 (as in the reference paper, Entropy 2025); in the Rician case
every image draws one gain h, and the SAME gains are used for every scheme at a given SNR.

Schemes (k = 2,304 complex symbols per 96x96 image unless noted):
  djscc_awgn    Deep-JSCC c=4 trained on DOTA, AWGN at 22 dB
  djscc_rician  the same model fine-tuned for Rician K=0.1 over -10..16 dB
  jpeg_ldpc     JPEG at the best quality that fits k symbols of rate-1/2 LDPC + 16-QAM
                (2 info bits per symbol), threshold model: the block decodes when the
                effective SNR |h|^2 SNR >= LDPC_THR_DB, otherwise it is lost
  jpeg_ideal    JPEG at the best quality that fits an ideal capacity-achieving code in
                k symbols (upper bound for any JPEG-based digital link). With fading the
                transmitter does not know h (like Deep-JSCC): it sends at one rate, designed
                for SNR minus a back-off, and a block whose k log2(1 + |h|^2 SNR) falls below
                the bits sent is lost (outage). The back-off is chosen per SNR to maximise the
                mean PSNR on the test images themselves (an oracle choice, favouring JPEG)
  jpeg_qpsk     JPEG Q73 sent uncoded over QPSK (needs ~2.3x the symbols; legacy baseline)
A digital image that is lost or does not decode is replaced by a flat image at the
training-set mean grey level (the receiver must still output something).

Metrics: mean per-image PSNR and SSIM on N_PATCH random 96x96 test patches; overall and
class-balanced accuracy of the DeiT-S classifiers on all test object chips.

    python run_experiments.py          ->  results_paper/experiments.json (+ examples.npz)
"""
import os, sys, json, math, time
import numpy as np
import torch, torch.nn.functional as F
import build_patches, build_chips, channels, gpu_guard
from train_classifier import make_model, predict, scores, load_jscc, JSCC_CKPTS, CKPT_DIR, RES_DIR, DEV

SNRS = list(range(-12, 25, 3))
CHANNELS = ['awgn', 'rician']
K_RICE, K_SYM, LDPC_THR_DB, JPEG_Q = 0.1, 2304, 6.0, 73
N_PATCH, SEED = 3000, 42
BACKOFFS_DB = [0, 2, 4, 6, 8, 10, 12, 15, 18, 22, 26]   # rate back-off search for jpeg_ideal (fading)
EX_IDX, EX_SNRS = 6, [-6, 0, 6, 12, 18]
SMOKE = os.environ.get('SMOKE')            # SMOKE=<dir>: tiny run written to <dir>, for testing
if SMOKE:
    SNRS, N_PATCH, EX_SNRS = [-6, 0, 12], 60, [0, 12]
OUT_DIR = SMOKE or RES_DIR


def ssim(a, b):
    """Mean SSIM per image, Gaussian window 11 / sigma 1.5, images (N,1,H,W) in [0,1]."""
    g = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).view(1, 1, 11, 11)
    f = lambda x: F.conv2d(x, w)
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return s.mean(dim=(1, 2, 3))


def img_metrics(ref_u8, rec_u8):
    a = torch.from_numpy(ref_u8).float().div(255).unsqueeze(1).to(DEV)
    b = torch.from_numpy(rec_u8).float().div(255).unsqueeze(1).to(DEV)
    mse = (a - b).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    out_ssim = torch.cat([ssim(a[i:i + 500], b[i:i + 500]) for i in range(0, len(a), 500)])
    return float((10 * torch.log10(1 / mse)).mean()), float(out_ssim.mean())


class Digital:
    """Per-image JPEG bit counts at every quality, computed once."""
    def __init__(self, imgs):
        self.imgs = imgs
        self.bits = np.array([[channels.jpeg_payload_bits(channels.jpeg_bytes(im, q))
                               for q in channels.Q_GRID] for im in imgs])
        self.full_bits_q73 = np.array([8 * len(channels.jpeg_bytes(im, JPEG_Q)) for im in imgs])

    def best_q(self, budget):
        """Index into Q_GRID of the highest quality that fits each image's budget (-1: none)."""
        fits = self.bits <= np.asarray(budget).reshape(-1, 1)
        return np.where(fits.any(1), fits.shape[1] - 1 - np.argmax(fits[:, ::-1], axis=1), -1)

    def decode_q(self, qi, ok, fill):
        out = np.full(self.imgs.shape, fill, np.uint8)
        for n in np.flatnonzero(ok & (qi >= 0)):
            d = channels.decode_jpeg(channels.jpeg_bytes(self.imgs[n], channels.Q_GRID[qi[n]]), self.imgs[n].shape)
            if d is not None: out[n] = d
        return out


def run_jscc(model, imgs_u8, snr, ch, h, seed):
    torch.manual_seed(seed); out = []
    with torch.no_grad():
        for a in range(0, len(imgs_u8), 500):
            x = torch.from_numpy(imgs_u8[a:a + 500]).float().div(255).unsqueeze(1).to(DEV)
            hh = None if h is None else h[a:a + 500]
            out.append(channels.jscc_transmit(model, x, snr, ch, K_RICE, hh).clamp(0, 1).mul(255).round().byte().cpu())
    return torch.cat(out).squeeze(1).numpy()


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tp = build_patches.load('test')
    patches = np.array(tp[np.sort(rng.choice(len(tp), N_PATCH, replace=False))])
    chips, labels, sizes = build_chips.load('test'); chips = np.array(chips)
    if SMOKE: chips, labels = chips[::40], labels[::40]
    fill = int(round(float(np.array(build_chips.load('train')[0][:20000]).mean())))
    print(f'{len(patches)} patches, {len(chips)} chips, fill grey {fill}', flush=True)

    jscc = {f'djscc_{c}': load_jscc(c) for c in CHANNELS if os.path.exists(JSCC_CKPTS[c])}
    clf = {}
    for v in ('clean', 'jscc'):
        p = os.path.join(CKPT_DIR, f'cls_deit_s_{v}_best.pth')
        if os.path.exists(p):
            m = make_model(pretrained=False).to(DEV)
            m.load_state_dict(torch.load(p, map_location=DEV, weights_only=False)['state_dict']); clf[v] = m
    print('Deep-JSCC:', list(jscc), '| classifiers:', list(clf), flush=True)

    dig = {'patch': Digital(patches), 'chip': Digital(chips)}
    print(f'JPEG tables done ({time.time() - t0:.0f} s)', flush=True)
    data = {'patch': patches, 'chip': chips}
    ldpc_q = {k: d.best_q(np.full(len(d.imgs), 2 * K_SYM)) for k, d in dig.items()}

    res = {'snr': SNRS, 'k_symbols': K_SYM, 'ldpc_thr_db': LDPC_THR_DB, 'rician_k': K_RICE,
           'n_patch': len(patches), 'n_chip': len(chips), 'classes': build_chips.CLASSES,
           'fill_grey': fill, 'clean': {}, 'uses': {}}
    for v, m in clf.items():
        res['clean'][v] = scores(predict(m, chips), labels)
        res['clean'][v + '_tta'] = scores(predict(m, chips, tta=True), labels)
    res['uses'] = {'djscc': K_SYM, 'jpeg_ldpc': K_SYM, 'jpeg_ideal': K_SYM,
                   'jpeg_qpsk_patch': float(dig['patch'].full_bits_q73.mean() / 2),
                   'jpeg_qpsk_chip': float(dig['chip'].full_bits_q73.mean() / 2),
                   'jpeg_ldpc_q_patch': float(np.mean([channels.Q_GRID[q] for q in ldpc_q['patch'] if q >= 0])),
                   'jpeg_ldpc_q_chip': float(np.mean([channels.Q_GRID[q] for q in ldpc_q['chip'] if q >= 0]))}
    schemes = list(jscc) + ['jpeg_ldpc', 'jpeg_ideal', 'jpeg_qpsk']
    examples = {}

    for ci, ch in enumerate(CHANNELS):
        res[ch] = {s: {'psnr': [], 'ssim': [], 'ok_patch': [], **{f'acc_{v}': [] for v in clf},
                       **{f'bacc_{v}': [] for v in clf}, **{f'perclass_{v}': [] for v in clf}} for s in schemes}
        for si, snr in enumerate(SNRS):
            gpu_guard.cool_down()
            seed = 1000 * ci + si
            g2, hs = {}, {}
            for kind, imgs in data.items():
                if ch == 'rician':
                    hs[kind] = channels.rician_gain(len(imgs), K_RICE, np.random.default_rng(seed + (0 if kind == 'patch' else 500)), DEV)
                    g2[kind] = hs[kind].abs().square().cpu().numpy()
                else:
                    hs[kind], g2[kind] = None, np.ones(len(imgs))
            dr = np.random.default_rng(seed)
            for s in schemes:
                rec = {}
                for kind, imgs in data.items():
                    d = dig[kind]
                    if s in jscc:
                        rec[kind], ok = run_jscc(jscc[s], imgs, snr, ch, hs[kind], seed), np.ones(len(imgs), bool)
                    elif s == 'jpeg_ldpc':
                        ok = 10 * np.log10(g2[kind] * 10 ** (snr / 10)) >= LDPC_THR_DB
                        rec[kind] = d.decode_q(ldpc_q[kind], ok, fill)
                    elif s == 'jpeg_ideal':     # no CSI at the transmitter: one rate for all
                        cap = K_SYM * np.log2(1 + g2[kind] * 10 ** (snr / 10))
                        best = None             # images, designed for SNR - back-off; the back-off
                        for b in (BACKOFFS_DB if ch == 'rician' else [0]):   # with the best
                            qi = d.best_q(np.full(len(imgs), K_SYM * math.log2(1 + 10 ** ((snr - b) / 10))))
                            sent = np.where(qi >= 0, d.bits[np.arange(len(imgs)), np.maximum(qi, 0)], np.inf)
                            ok_b = sent <= cap                                   # else outage
                            rec_b = d.decode_q(qi, ok_b, fill)
                            p = img_metrics(imgs, rec_b)[0]                      # mean PSNR is chosen
                            if best is None or p > best[0]:
                                best = (p, ok_b, rec_b, b)
                        _, ok, rec[kind], b_used = best
                        res[ch][s].setdefault(f'backoff_{kind}', []).append(b_used)
                    else:
                        out = [channels.jpeg_qpsk(im, snr, dr, JPEG_Q, g)[0] for im, g in zip(imgs, g2[kind])]
                        ok = np.array([o is not None for o in out])
                        rec[kind] = np.stack([o if o is not None else np.full(im.shape, fill, np.uint8)
                                              for o, im in zip(out, imgs)])
                    if kind == 'patch':
                        r = res[ch][s]; p, q = img_metrics(imgs, rec[kind])
                        r['psnr'].append(p); r['ssim'].append(q); r['ok_patch'].append(float(ok.mean()))
                for v, m in clf.items():
                    sc = scores(predict(m, rec['chip']), labels)
                    res[ch][s][f'acc_{v}'].append(sc['acc']); res[ch][s][f'bacc_{v}'].append(sc['balanced_acc'])
                    res[ch][s][f'perclass_{v}'].append(sc['per_class'])
                if snr in EX_SNRS:
                    examples[f'{ch}|{s}|{snr}'] = rec['chip'][:EX_IDX * 50:50]
            line = f'[{time.time() - t0:5.0f} s] {ch:6s} {snr:4d} dB ' + ' '.join(
                f'{s}: {res[ch][s]["psnr"][-1]:5.2f}/' + '/'.join(f'{res[ch][s][f"acc_{v}"][-1]:.3f}' for v in clf)
                for s in schemes)
            print(line, flush=True)
        json.dump(res, open(os.path.join(OUT_DIR, 'experiments.json'), 'w'), indent=1)
    examples['clean'] = chips[:EX_IDX * 50:50]
    np.savez_compressed(os.path.join(OUT_DIR, 'examples.npz'), labels=labels[:EX_IDX * 50:50], **examples)
    json.dump(res, open(os.path.join(OUT_DIR, 'experiments.json'), 'w'), indent=1)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
