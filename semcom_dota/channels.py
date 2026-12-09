"""Channel models for the paper experiments, with ONE SNR definition for every scheme.

SNR = Es / N0 per complex channel symbol (Es: mean transmitted symbol energy, N0: complex
noise power). Deep-JSCC (c = 4) sends k = 2,304 complex symbols per 96x96 image; the
digital baselines send their bits as QPSK (2 bits per complex symbol).

Note on the older results: the reference Deep-JSCC channel (deep_jscc/jscc_channel.py)
adds noise of power sig/snr/2 per real dimension, which is Es/N0 = 2*snr, i.e. 3.01 dB
more than its label. Here a model is driven at its true Es/N0, so "SNR 19 dB" in the old
convention is 22.01 dB here. The old JPEG+BPSK curve (noise variance 1/snr per bit) is
exactly QPSK at Es/N0 = snr, so it is unchanged.

Channels (block fading: one gain per transmitted image, perfect CSI at the receiver):
  'awgn'    y = x + n
  'rician'  y = h x + n,  h = sqrt(K/(K+1)) e^{j phi} + sqrt(1/(K+1)) CN(0,1),  E|h|^2 = 1
            the receiver equalises with MMSE: x_hat = conj(h) y / (|h|^2 + 1/snr)
"""
import io, math
import numpy as np
import torch
from PIL import Image

OLD_OFFSET_DB = 10 * math.log10(2)      # 3.01 dB: reference-repo SNR label vs true Es/N0


def rician_gain(n, K, rng=None, device='cpu'):
    """n complex block-fading gains with Rician factor K and E|h|^2 = 1 (torch, complex64)."""
    g = torch.Generator(device='cpu')
    if rng is not None:
        g.manual_seed(int(rng.integers(2 ** 31)))
    los = math.sqrt(K / (K + 1)) * torch.exp(1j * 2 * math.pi * torch.rand(n, generator=g))
    nlos = math.sqrt(1 / (K + 1)) * (torch.randn(n, generator=g) + 1j * torch.randn(n, generator=g)) / math.sqrt(2)
    return (los + nlos).to(torch.complex64).to(device)


def jscc_channel(z, snr_db, channel='awgn', K=0.1, h=None):
    """Pass encoder output z (B, 2c, H, W; first c planes real, last c imaginary) through
    the channel at true Es/N0 = snr_db. snr_db may be a float or a (B,) tensor.
    Returns the equalised received symbols in the same layout, and the gains h."""
    B, C2 = z.shape[:2]
    c = C2 // 2
    x = torch.complex(z[:, :c].float(), z[:, c:].float())
    es = x.abs().square().mean(dim=(1, 2, 3), keepdim=True)            # per-image Es
    snr = 10 ** (torch.as_tensor(snr_db, dtype=torch.float32, device=z.device) / 10)
    snr = snr.reshape(-1, 1, 1, 1) if snr.dim() else snr
    n0 = es / snr
    noise = torch.complex(torch.randn_like(x.real), torch.randn_like(x.real)) * torch.sqrt(n0 / 2)
    if channel == 'awgn':
        y = x + noise
    elif channel == 'awgn_mmse':                     # AWGN = Rician with h = 1: same MMSE scaling as
        y = (x + noise) / (1 + n0 / es)              # the fading channel (for fading-trained decoders)
    elif channel == 'rician':
        if h is None:
            h = rician_gain(B, K, device=z.device)
        hh = h.reshape(B, 1, 1, 1)
        y = hh * x + noise
        y = hh.conj() * y / (hh.abs().square() + n0 / es)                # MMSE (Es-scaled)
    else:
        raise ValueError(channel)
    return torch.cat([y.real, y.imag], dim=1).to(z.dtype), h


def quantize_latent(z, bits):
    """Uniform scalar quantization of each real latent component to 2^bits levels, i.e. every
    complex latent symbol becomes a point of a square 2^(2 bits)-QAM constellation (bits = 2:
    16-QAM). The step is the MSE-optimal uniform step for a Gaussian with the latent's variance;
    the output is rescaled to unit average power, so it is exactly a standard unit-energy QAM.
    Straight-through estimator: the backward pass treats quantization as identity."""
    if not bits:
        return z
    L = 2 ** bits
    sigma = z.float().pow(2).mean(dim=tuple(range(1, z.dim())), keepdim=True).sqrt()   # per image
    step = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041}[bits] * sigma
    idx = torch.clamp(torch.floor(z / step) + L // 2, 0, L - 1)
    zq = (idx - L / 2 + 0.5) * step
    zq = zq / zq.pow(2).mean(dim=tuple(range(1, z.dim())), keepdim=True).sqrt() * sigma
    return z + (zq - z).detach() if z.requires_grad else zq


def jscc_transmit(model, x, snr_db, channel='awgn', K=0.1, h=None, bits=0):
    """Grayscale Deep-JSCC (DeepJSCC_Gray) end to end. x: (B,1,H,W) in [0,1].
    bits > 0 quantizes the latent (see quantize_latent) before the wireless channel.
    Returns the reconstruction as (B,1,H,W) (mean of the 3 output planes)."""
    z = quantize_latent(model.jscc.encoder(model.adapter(x)), bits)
    z, _ = jscc_channel(z, snr_db, channel, K, h)
    return model.jscc.decoder(z).mean(dim=1, keepdim=True)


# ── Digital baselines ───────────────────────────────────────────────────────────
def jpeg_bytes(img_u8, q):
    b = io.BytesIO(); Image.fromarray(img_u8, 'L').save(b, 'JPEG', quality=int(q)); return b.getvalue()


def jpeg_payload_bits(data):
    """Bits a receiver that already knows the codec tables needs: the entropy-coded scan
    data (from the start-of-scan marker to the end-of-image marker) plus one byte for Q."""
    sos = data.find(b'\xff\xda')
    hdr_len = int.from_bytes(data[sos + 2:sos + 4], 'big')
    return 8 * (len(data) - (sos + 2 + hdr_len) + 1)


def decode_jpeg(data, shape):
    try:
        im = Image.open(io.BytesIO(data))
        if im.size != (shape[1], shape[0]):    # corrupted header: check before decoding,
            return None                         # bit errors can claim a gigapixel image
        out = np.array(im.convert('L'))
        return out if out.shape == shape else None
    except Exception:
        return None


def jpeg_qpsk(img_u8, snr_db, rng, q=73, gain2=1.0):
    """JPEG (quality q) sent uncoded over QPSK with coherent detection: each bit sees
    BER = Q(sqrt(|h|^2 snr)). Returns (decoded image or None, complex channel uses)."""
    data = jpeg_bytes(img_u8, q)
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    ber = 0.5 * math.erfc(math.sqrt(gain2 * 10 ** (snr_db / 10) / 2))
    flips = rng.random(bits.size) < ber
    rx = np.packbits(bits ^ flips).tobytes()
    return decode_jpeg(rx, img_u8.shape), bits.size / 2


def capacity_bits(snr_db, k, gain2=1.0):
    """Bits an ideal capacity-achieving code delivers error-free in k complex uses."""
    return k * math.log2(1 + gain2 * 10 ** (snr_db / 10))


Q_GRID = list(range(1, 11)) + list(range(15, 100, 5))


def jpeg_ladder(img_u8):
    """(payload bits, decoded image) for each JPEG quality in Q_GRID, smallest first."""
    out = []
    for q in Q_GRID:
        d = jpeg_bytes(img_u8, q)
        out.append((jpeg_payload_bits(d), decode_jpeg(d, img_u8.shape)))
    return out


def jpeg_ideal(ladder, budget_bits):
    """Best JPEG that fits the bit budget of an ideal code; None if even Q=1 does not fit."""
    best = None
    for bits, img in ladder:
        if bits <= budget_bits:
            best = img
    return best
