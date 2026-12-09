"""Bit-level LDPC + 16-QAM link for the digital baseline (GPU, PyTorch).

Code: the rate-1/2 quasi-cyclic LDPC code of IEEE 802.16e (WiMAX), base matrix 12 x 24,
lifting z = 96, so n = 2304 coded bits and 1152 information bits per codeword.
Encoding: systematic, parity = P s (mod 2) with P = B^{-1} A from H = [A | B].
Modulation: Gray-mapped 16-QAM (unit average energy), bit-interleaved (BICM).
Receiver: coherent, exact per-bit LLRs (log-sum-exp over the 4 PAM levels per dimension),
sum-product belief propagation (flooding, tanh rule), up to MAX_ITER iterations with
early stopping when all parity checks are satisfied.

    python ldpc.py      # self-test: BPSK/AWGN frame error rate of the code
"""
import os, math
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
Z = 96
BASE = np.array([
    [-1, 94, 73, -1, -1, -1, -1, -1, 55, 83, -1, -1,  7,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [-1, 27, -1, -1, -1, 22, 79,  9, -1, -1, -1, 12, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [-1, -1, -1, 24, 22, 81, -1, 33, -1, -1, -1,  0, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1],
    [61, -1, 47, -1, -1, -1, -1, -1, 65, 25, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1],
    [-1, -1, 39, -1, -1, -1, 84, -1, -1, 41, 72, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1],
    [-1, -1, -1, -1, 46, 40, -1, 82, -1, -1, -1, 79,  0, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1],
    [-1, -1, 95, 53, -1, -1, -1, -1, -1, 14, 18, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1],
    [-1, 11, 73, -1, -1, -1,  2, -1, -1, 47, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1],
    [12, -1, -1, -1, 83, 24, -1, 43, -1, -1, -1, 51, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1],
    [-1, -1, -1, -1, -1, 94, -1, 59, -1, -1, 70, 72, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1],
    [-1, -1,  7, 65, -1, -1, -1, -1, 39, 49, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0],
    [43, -1, -1, -1, -1, 66, -1, 41, -1, -1, -1, 26,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0],
])
M_B, N_B = BASE.shape
N, M = N_B * Z, M_B * Z          # 2304 coded bits, 1152 parity checks
K = N - M                        # 1152 information bits
MAX_ITER = 50
CACHE = os.path.join(HERE, 'checkpoints', 'ldpc_80216e_r12_z96.npz')


def parity_check():
    """Dense H (M x N, uint8) from the base matrix."""
    H = np.zeros((M, N), np.uint8)
    eye = np.arange(Z)
    for r in range(M_B):
        for c in range(N_B):
            s = BASE[r, c]
            if s >= 0:
                H[r * Z + eye, c * Z + (eye + s) % Z] = 1
    return H


def gf2_inv(B):
    """Inverse of a square binary matrix over GF(2) (Gauss-Jordan)."""
    n = B.shape[0]
    A = np.concatenate([B.copy(), np.eye(n, dtype=np.uint8)], axis=1)
    for col in range(n):
        piv = col + np.flatnonzero(A[col:, col])
        if len(piv) == 0:
            raise ValueError('parity part is singular')
        p = piv[0]
        if p != col:
            A[[col, p]] = A[[p, col]]
        rows = np.flatnonzero(A[:, col]); rows = rows[rows != col]
        A[rows] ^= A[col]
    return A[:, n:]


class LDPC:
    def __init__(self, device='cuda'):
        self.dev = device
        H = parity_check()
        if os.path.exists(CACHE):
            P = np.load(CACHE)['P']
        else:
            A, B = H[:, :K], H[:, K:]
            P = (gf2_inv(B).astype(np.int64) @ A.astype(np.int64)) % 2      # parity = P s
            os.makedirs(os.path.dirname(CACHE), exist_ok=True)
            np.savez_compressed(CACHE, P=P.astype(np.uint8))
        self.P = torch.tensor(P, dtype=torch.float32, device=device)       # (M, K)
        chk, var = np.nonzero(H)
        self.chk = torch.tensor(chk, device=device)
        self.var = torch.tensor(var, device=device)
        self.E = len(chk)
        self.H = H

    def encode(self, s):
        """s: (B, K) {0,1} tensor -> codewords (B, N), systematic [s | p]."""
        p = torch.remainder(s.float() @ self.P.T, 2)
        return torch.cat([s.float(), p], dim=1)

    @torch.no_grad()
    def decode(self, llr, max_iter=MAX_ITER):
        """Sum-product BP. llr: (B, N), positive means bit 0. Returns hard bits (B, N), ok (B,)."""
        Bsz = llr.shape[0]
        c2v = torch.zeros(Bsz, self.E, device=self.dev)
        total = llr.clone()
        ok = torch.zeros(Bsz, dtype=torch.bool, device=self.dev)
        for _ in range(max_iter):
            v2c = total[:, self.var] - c2v
            t = torch.tanh(v2c.clamp(-30, 30) / 2)
            mag = torch.log(t.abs().clamp_min(1e-12))
            neg = (t < 0).float()
            sum_mag = torch.zeros(Bsz, M, device=self.dev).index_add_(1, self.chk, mag)
            sum_neg = torch.zeros(Bsz, M, device=self.dev).index_add_(1, self.chk, neg)
            ext_mag = torch.exp(sum_mag[:, self.chk] - mag)
            ext_sign = 1 - 2 * torch.remainder(sum_neg[:, self.chk] - neg, 2)
            c2v = 2 * torch.atanh((ext_sign * ext_mag).clamp(-0.999999, 0.999999))
            total = llr + torch.zeros_like(llr).index_add_(1, self.var, c2v)
            hard = (total < 0).float()
            synd = torch.zeros(Bsz, M, device=self.dev).index_add_(1, self.chk, hard[:, self.var])
            ok = (torch.remainder(synd, 2) == 0).all(dim=1)
            if ok.all():
                break
        return (total < 0).to(torch.uint8), ok


# ── 16-QAM, Gray mapping, unit energy ───────────────────────────────────────────
PAM = torch.tensor([-3.0, -1.0, 1.0, 3.0]) / math.sqrt(10)
# Gray: bit pair (b0 b1) -> level: 00 -> -3, 01 -> -1, 11 -> +1, 10 -> +3
GRAY_BITS = torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=torch.float32)


def qam16_mod(bits):
    """bits (B, 4L) -> complex symbols (B, L). Bits b0 b1 on I, b2 b3 on Q."""
    b = bits.view(bits.shape[0], -1, 4).long()
    idx_i = torch.tensor([0, 1, 3, 2], device=bits.device)[2 * b[..., 0] + b[..., 1]]
    idx_q = torch.tensor([0, 1, 3, 2], device=bits.device)[2 * b[..., 2] + b[..., 3]]
    pam = PAM.to(bits.device)
    return torch.complex(pam[idx_i], pam[idx_q])


def qam16_llr(r, amp, n0):
    """Exact bit LLRs for r = amp * s + n, n ~ CN(0, n0) (amp real >= 0 after phase removal).
    r: (B, L) complex; amp, n0: (B, 1). Returns (B, 4L), positive means bit 0."""
    pam = PAM.to(r.device); gb = GRAY_BITS.to(r.device)
    out = []
    for comp in (r.real, r.imag):                               # per dimension, noise var n0/2
        d = -(comp.unsqueeze(-1) - amp.unsqueeze(-1) * pam) ** 2 / n0.unsqueeze(-1)    # (B, L, 4)
        for j in range(2):
            l0 = torch.logsumexp(d.masked_fill(gb[:, j].bool(), -1e30), dim=-1)
            l1 = torch.logsumexp(d.masked_fill(~gb[:, j].bool(), -1e30), dim=-1)
            out.append(l0 - l1)
    llr = torch.stack(out, dim=-1)                              # (B, L, 4): b0 b1 (I), b2 b3 (Q)
    return llr.reshape(r.shape[0], -1)


if __name__ == '__main__':
    code = LDPC()
    deg_c = code.H.sum(1); deg_v = code.H.sum(0)
    print(f'H: {M} x {N}, {code.E} edges, check degrees {sorted(set(deg_c))}, variable degrees {sorted(set(deg_v))}')
    s = torch.randint(0, 2, (64, K), device='cuda')
    cw = code.encode(s)
    synd = torch.remainder(cw @ torch.tensor(code.H.T, dtype=torch.float32, device='cuda'), 2)
    print('encoder valid (all syndromes zero):', bool((synd == 0).all()))
    torch.manual_seed(0)
    print('BPSK over AWGN, rate 1/2:')
    for ebn0 in (1.0, 1.25, 1.5, 1.75, 2.0):
        B, fe, be, n = 2000, 0, 0, 0
        s = torch.randint(0, 2, (B, K), device='cuda')
        x = 1 - 2 * code.encode(s)
        sigma2 = 1 / (2 * 0.5 * 10 ** (ebn0 / 10))
        y = x + math.sqrt(sigma2) * torch.randn_like(x)
        hard, ok = code.decode(2 * y / sigma2)
        err = (hard[:, :K] != s).any(1)
        print(f'  Eb/N0 {ebn0:.2f} dB: FER {err.float().mean().item():.4f}  BER '
              f'{(hard[:, :K] != s).float().mean().item():.2e}')
    print('16-QAM over AWGN (2 info bits per symbol):')
    for esn0 in (5.0, 5.5, 6.0, 6.5, 7.0):
        B = 2000
        s = torch.randint(0, 2, (B, K), device='cuda')
        sym = qam16_mod(code.encode(s))
        n0 = 10 ** (-esn0 / 10)
        noise = torch.complex(torch.randn_like(sym.real), torch.randn_like(sym.real)) * math.sqrt(n0 / 2)
        llr = qam16_llr(sym + noise, torch.ones(B, 1, device='cuda'), torch.full((B, 1), n0, device='cuda'))
        hard, ok = code.decode(llr)
        print(f'  Es/N0 {esn0:.1f} dB: FER {(hard[:, :K] != s).any(1).float().mean().item():.4f}')
