"""Bit-level simulation of the JPEG + LDPC (rate 1/2) + 16-QAM baseline, replacing the
decoding-threshold model in results_paper/experiments.json.

Per image: JPEG at the highest quality whose transmitted stream fits the 2k = 4,608
information bits of 4 LDPC codewords (one byte for the quality index, then the
entropy-coded scan data up to the end-of-image marker, zero padding). The receiver knows
the JPEG header for each quality (fixed size, standard tables), so only the stream is sent.
The 4 x 2304 coded bits are interleaved (fixed random permutation) and Gray-mapped to
2,304 16-QAM symbols, the same bandwidth as Deep JSCC. The channel uses the SAME fading
draws as run_experiments.py. The receiver computes exact LLRs, runs sum-product BP
(ldpc.py), rebuilds the JPEG file from the decoded bits and decodes it; a file that does
not decode becomes the flat mean-grey image, a corrupted one is kept as decoded.

    python run_ldpc.py      (backs up experiments.json as experiments_threshold.json first)
"""
import os, json, math, time, shutil
import numpy as np
import torch
import build_patches, build_chips, channels, gpu_guard
from ldpc import LDPC, K as KINFO, N as NCODE, qam16_mod, qam16_llr
from run_experiments import (Digital, img_metrics, SNRS, CHANNELS, K_RICE, K_SYM, N_PATCH, SEED,
                             EX_IDX, EX_SNRS)
from train_classifier import make_model, predict, scores, CKPT_DIR, RES_DIR, DEV

CW_PER_IMG = 4                                   # 4 x 1152 = 4608 info bits = 2k
STREAM_BYTES = CW_PER_IMG * KINFO // 8           # 576
assert CW_PER_IMG * NCODE // 4 == K_SYM          # 9216 coded bits -> 2304 16-QAM symbols
BATCH_CW = 4096


def headers():
    """JPEG header (everything before the scan data) for each quality; identical for all
    96x96 grayscale images at that quality (fixed size, standard tables)."""
    rng = np.random.default_rng(0)
    out = []
    for q in channels.Q_GRID:
        hs = set()
        for _ in range(3):
            d = channels.jpeg_bytes(rng.integers(0, 256, (96, 96), dtype=np.uint8), q)
            sos = d.find(b'\xff\xda')
            hs.add(d[:sos + 2 + int.from_bytes(d[sos + 2:sos + 4], 'big')])
        assert len(hs) == 1, f'header differs between images at Q={q}'
        out.append(hs.pop())
    return out


def streams(imgs, qidx):
    """(N, 576) uint8 transmitted streams; rows of images that fit no quality are zeros."""
    out = np.zeros((len(imgs), STREAM_BYTES), np.uint8)
    for n, (im, qi) in enumerate(zip(imgs, qidx)):
        if qi < 0:
            continue
        d = channels.jpeg_bytes(im, channels.Q_GRID[qi])
        sos = d.find(b'\xff\xda')
        scan = d[sos + 2 + int.from_bytes(d[sos + 2:sos + 4], 'big'):]
        s = bytes([qi]) + scan
        assert len(s) <= STREAM_BYTES
        out[n, :len(s)] = np.frombuffer(s, np.uint8)
    return out


class Link:
    def __init__(self):
        self.code = LDPC(DEV)
        g = torch.Generator().manual_seed(7)
        self.perm = torch.randperm(CW_PER_IMG * NCODE, generator=g).to(DEV)
        self.inv = torch.argsort(self.perm)
        self.hdr = headers()

    @torch.no_grad()
    def send(self, stream_u8, amp, snr_db, seed):
        """stream_u8: (N, 576) uint8; amp: (N,) |h|. Returns received streams (N, 576) and
        per-image 'all codewords decoded' flags."""
        torch.manual_seed(seed)
        n0 = 10 ** (-snr_db / 10)
        bits = torch.from_numpy(np.unpackbits(stream_u8, axis=1)).to(DEV)          # (N, 4608)
        out_bits, ok_img = [], []
        per = BATCH_CW // CW_PER_IMG
        for a in range(0, len(bits), per):
            b = bits[a:a + per]
            nb = len(b)
            cw = self.code.encode(b.reshape(nb * CW_PER_IMG, KINFO)).reshape(nb, -1)[:, self.perm]
            sym = qam16_mod(cw)                                                      # (nb, 2304)
            A = torch.as_tensor(amp[a:a + per], dtype=torch.float32, device=DEV).view(-1, 1)
            noise = torch.complex(torch.randn_like(sym.real), torch.randn_like(sym.real)) * math.sqrt(n0 / 2)
            r = A * sym + noise                                   # after coherent phase removal
            llr = qam16_llr(r, A, torch.full_like(A, n0))[:, self.inv]
            hard, ok = self.code.decode(llr.reshape(nb * CW_PER_IMG, NCODE))
            out_bits.append(hard[:, :KINFO].reshape(nb, -1))
            ok_img.append(ok.view(nb, CW_PER_IMG).all(1))
        rx = np.packbits(torch.cat(out_bits).cpu().numpy(), axis=1)
        return rx, torch.cat(ok_img).cpu().numpy()

    def rebuild(self, rx, shape, fill, sent_q):
        """Decode JPEG files from received streams; images with no quality that fits stay flat."""
        out = np.full((len(rx),) + shape, fill, np.uint8)
        decoded = np.zeros(len(rx), bool)
        for n, s in enumerate(rx):
            if sent_q[n] < 0:
                continue
            qi = int(s[0])
            if qi >= len(self.hdr):
                continue
            im = channels.decode_jpeg(self.hdr[qi] + s[1:].tobytes(), shape)
            if im is not None:
                out[n] = im; decoded[n] = True
        return out, decoded


def main():
    t0 = time.time()
    exp_path = os.path.join(RES_DIR, 'experiments.json')
    backup = os.path.join(RES_DIR, 'experiments_threshold.json')
    if not os.path.exists(backup):
        shutil.copy(exp_path, backup)
    R = json.load(open(exp_path))
    rng = np.random.default_rng(SEED)
    tp = build_patches.load('test')
    patches = np.array(tp[np.sort(rng.choice(len(tp), N_PATCH, replace=False))])
    chips, labels, _ = build_chips.load('test'); chips = np.array(chips)
    fill = R['fill_grey']
    data = {'patch': patches, 'chip': chips}
    clf = {}
    for v in ('clean', 'jscc'):
        m = make_model(pretrained=False).to(DEV)
        m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f'cls_deit_s_{v}_best.pth'), map_location=DEV,
                                     weights_only=False)['state_dict'])
        clf[v] = m
    link = Link()
    qidx = {k: Digital(v).best_q(np.full(len(v), 8 * STREAM_BYTES)) for k, v in data.items()}
    tx = {k: streams(data[k], qidx[k]) for k in data}
    print(f'streams ready ({time.time() - t0:.0f} s); mean JPEG quality chips '
          f'{np.mean([channels.Q_GRID[q] for q in qidx["chip"] if q >= 0]):.1f}, '
          f'images with no fitting quality: {sum((q < 0).sum() for q in qidx.values())}', flush=True)

    ex = dict(np.load(os.path.join(RES_DIR, 'examples.npz')))
    R['ldpc'] = {'model': 'bit-level: IEEE 802.16e rate-1/2 LDPC (n=2304), 4 codewords/image, '
                          'Gray 16-QAM BICM, exact LLR, sum-product BP (50 iterations)',
                 'mean_q_chip': float(np.mean([channels.Q_GRID[q] for q in qidx['chip'] if q >= 0])),
                 'mean_q_patch': float(np.mean([channels.Q_GRID[q] for q in qidx['patch'] if q >= 0]))}
    for ci, ch in enumerate(CHANNELS):
        res = {'psnr': [], 'ssim': [], 'ok_patch': [], 'frame_ok_chip': [], 'jpeg_ok_chip': []}
        for v in clf:
            res[f'acc_{v}'], res[f'bacc_{v}'], res[f'perclass_{v}'] = [], [], []
        for si, snr in enumerate(SNRS):
            gpu_guard.cool_down()
            seed = 1000 * ci + si
            rec = {}
            for kind, imgs in data.items():
                if ch == 'rician':
                    h = channels.rician_gain(len(imgs), K_RICE, np.random.default_rng(seed + (0 if kind == 'patch' else 500)), 'cpu')
                    amp = h.abs().numpy()
                else:
                    amp = np.ones(len(imgs), np.float32)
                rx, frame_ok = link.send(tx[kind], amp, snr, seed + 7 + (0 if kind == 'patch' else 500))
                rec[kind], decoded = link.rebuild(rx, imgs.shape[1:], fill, qidx[kind])
                if kind == 'patch':
                    p, q = img_metrics(imgs, rec[kind])
                    res['psnr'].append(p); res['ssim'].append(q); res['ok_patch'].append(float(frame_ok.mean()))
                else:
                    res['frame_ok_chip'].append(float(frame_ok.mean())); res['jpeg_ok_chip'].append(float(decoded.mean()))
            for v, m in clf.items():
                sc = scores(predict(m, rec['chip']), labels)
                res[f'acc_{v}'].append(sc['acc']); res[f'bacc_{v}'].append(sc['balanced_acc'])
                res[f'perclass_{v}'].append(sc['per_class'])
            if snr in EX_SNRS:
                ex[f'{ch}|jpeg_ldpc|{snr}'] = rec['chip'][:EX_IDX * 50:50]
            print(f'[{time.time() - t0:5.0f} s] {ch:6s} {snr:4d} dB  frames ok {100 * res["frame_ok_chip"][-1]:5.1f}%  '
                  f'PSNR {res["psnr"][-1]:5.2f}  acc {100 * res["acc_clean"][-1]:5.1f} / {100 * res["acc_jscc"][-1]:5.1f}  '
                  f'(threshold model {100 * R[ch]["jpeg_ldpc"]["acc_clean"][si]:5.1f})', flush=True)
        R[ch]['jpeg_ldpc'] = res
        json.dump(R, open(exp_path, 'w'), indent=1)
    np.savez_compressed(os.path.join(RES_DIR, 'examples.npz'), **ex)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
