"""Revision experiments, added to results_paper/experiments.json:

  * the proposed G-D-JSCC with a quantized latent (2 bit per real component = 16-QAM,
    quantization-aware fine-tuned model) on Rician K = 0.1, Rician K = 10 and AWGN;
  * every scheme on a line-of-sight-dominated Rician channel with K = 10 (10 dB), typical of
    a LEO downlink with a clear view of the satellite: Deep JSCC (fading- and AWGN-trained),
    JPEG + ideal code (back-off chosen with hindsight) and JPEG + LDPC + 16-QAM (bit level).

Same test data, metrics and seeding convention as run_experiments.py.

    python run_experiments_v2.py
"""
import os, json, math, time
import numpy as np
import torch
import build_patches, build_chips, channels, gpu_guard
from run_experiments import Digital, img_metrics, SNRS, K_SYM, N_PATCH, SEED, EX_IDX, EX_SNRS, BACKOFFS_DB
from run_ldpc import Link, streams, STREAM_BYTES
from train_classifier import make_model, predict, scores, CKPT_DIR, RES_DIR, DEV
from gray_model import DeepJSCC_Gray

BITS = 2
AWGN_MODEL = None
ALL = {'rician': ('rician', 0.1, 0), 'rician10': ('rician', 10.0, 2), 'awgn': ('awgn', None, 1)}
import sys
CONFIGS = {k: ALL[k] for k in (sys.argv[1:] or ALL)}


def load(path):
    m = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0).to(DEV).eval()
    m.load_state_dict(torch.load(path, map_location=DEV, weights_only=False)['state_dict'])
    return m


def run_jscc(m, imgs, snr, ch, K, h, seed, bits):
    # fading-trained decoders expect MMSE-equalised symbols; on AWGN this is the same MMSE with h = 1
    ch_rx = 'awgn_mmse' if ch == 'awgn' and m is not AWGN_MODEL else ch
    torch.manual_seed(seed); out = []
    with torch.no_grad():
        for a in range(0, len(imgs), 500):
            x = torch.from_numpy(imgs[a:a + 500]).float().div(255).unsqueeze(1).to(DEV)
            out.append(channels.jscc_transmit(m, x, snr, ch_rx, K or 0.1, None if h is None else h[a:a + 500], bits)
                       .clamp(0, 1).mul(255).round().byte().cpu())
    return torch.cat(out).squeeze(1).numpy()


def main():
    t0 = time.time()
    path = os.path.join(RES_DIR, 'experiments.json')
    R = json.load(open(path))
    rng = np.random.default_rng(SEED)
    tp = build_patches.load('test')
    patches = np.array(tp[np.sort(rng.choice(len(tp), N_PATCH, replace=False))])
    chips, labels, _ = build_chips.load('test'); chips = np.array(chips)
    data = {'patch': patches, 'chip': chips}
    fill = R['fill_grey']
    global AWGN_MODEL
    models = {'gdjscc_q2': (load(os.path.join(CKPT_DIR, f'dota_gray_c4_rician_q{BITS}_best.pth')), BITS),
              'djscc_rician': (load(os.path.join(CKPT_DIR, 'dota_gray_c4_rician_best.pth')), 0),
              'djscc_awgn': (load(os.path.join(CKPT_DIR, 'dota_gray_c4_snr19_AWGN_best.pth')), 0)}
    AWGN_MODEL = models['djscc_awgn'][0]
    clf = {}
    for v in ('clean', 'jscc'):
        m = make_model(pretrained=False).to(DEV)
        m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f'cls_deit_s_{v}_best.pth'), map_location=DEV,
                                     weights_only=False)['state_dict']); clf[v] = m
    dig = {k: Digital(v) for k, v in data.items()}
    link = Link()
    qidx = {k: dig[k].best_q(np.full(len(v), 8 * STREAM_BYTES)) for k, v in data.items()}
    tx = {k: streams(data[k], qidx[k]) for k in data}
    ex = dict(np.load(os.path.join(RES_DIR, 'examples.npz')))
    print(f'ready ({time.time() - t0:.0f} s)', flush=True)

    for cfg, (ch, K, ci) in CONFIGS.items():
        schemes = ['gdjscc_q2'] + (['djscc_rician', 'djscc_awgn', 'jpeg_ideal', 'jpeg_ldpc'] if cfg == 'rician10' else
                                   ['djscc_rician'] if cfg == 'awgn' else [])
        R.setdefault(cfg, {})
        for s in schemes:
            R[cfg][s] = {'psnr': [], 'ssim': [], 'ok_patch': [], **{f'{a}_{v}': [] for a in ('acc', 'bacc', 'perclass') for v in clf}}
        for si, snr in enumerate(SNRS):
            gpu_guard.cool_down()
            seed = 1000 * ci + si
            hs, g2 = {}, {}
            for kind, imgs in data.items():
                if ch == 'rician':
                    hs[kind] = channels.rician_gain(len(imgs), K, np.random.default_rng(seed + (0 if kind == 'patch' else 500)), DEV)
                    g2[kind] = hs[kind].abs().square().cpu().numpy()
                else:
                    hs[kind], g2[kind] = None, np.ones(len(imgs))
            for s in schemes:
                rec = {}
                for kind, imgs in data.items():
                    d = dig[kind]
                    if s in models:
                        m, bits = models[s]
                        rec[kind] = run_jscc(m, imgs, snr, ch, K, hs[kind], seed, bits); ok = np.ones(len(imgs), bool)
                    elif s == 'jpeg_ideal':
                        cap = K_SYM * np.log2(1 + g2[kind] * 10 ** (snr / 10)); best = None
                        for b in BACKOFFS_DB:
                            qi = d.best_q(np.full(len(imgs), K_SYM * math.log2(1 + 10 ** ((snr - b) / 10))))
                            sent = np.where(qi >= 0, d.bits[np.arange(len(imgs)), np.maximum(qi, 0)], np.inf)
                            ok_b = sent <= cap; rec_b = d.decode_q(qi, ok_b, fill); p = img_metrics(imgs, rec_b)[0]
                            if best is None or p > best[0]:
                                best = (p, ok_b, rec_b)
                        _, ok, rec[kind] = best
                    else:                                                   # bit-level LDPC
                        amp = np.sqrt(g2[kind]).astype(np.float32)
                        rx, ok = link.send(tx[kind], amp, snr, seed + 7 + (0 if kind == 'patch' else 500))
                        rec[kind], _ = link.rebuild(rx, imgs.shape[1:], fill, qidx[kind])
                    if kind == 'patch':
                        p, q = img_metrics(imgs, rec[kind]); r = R[cfg][s]
                        r['psnr'].append(p); r['ssim'].append(q); r['ok_patch'].append(float(np.mean(ok)))
                for v, m in clf.items():
                    sc = scores(predict(m, rec['chip']), labels)
                    R[cfg][s][f'acc_{v}'].append(sc['acc']); R[cfg][s][f'bacc_{v}'].append(sc['balanced_acc'])
                    R[cfg][s][f'perclass_{v}'].append(sc['per_class'])
                if snr in EX_SNRS:
                    ex[f'{cfg}|{s}|{snr}'] = rec['chip'][:EX_IDX * 50:50]
            print(f'[{time.time() - t0:5.0f} s] {cfg:8s} {snr:4d} dB ' + ' '.join(
                f'{s}: {R[cfg][s]["psnr"][-1]:5.2f}/{100 * R[cfg][s]["acc_jscc"][-1]:4.1f}' for s in schemes), flush=True)
        R['rician10_k'] = 10.0
        R['quant_bits'] = BITS
        json.dump(R, open(path, 'w'), indent=1)
    np.savez_compressed(os.path.join(RES_DIR, 'examples.npz'), **ex)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
