"""Evaluate both c=4 grayscale models on the STL-10 test set (8,000 images), to pair
with the DOTA test-set results already in results_full/: together they form the
train-domain x test-domain comparison used in the DOTA report.

    python eval_cross_domain.py      ->  results_full/cross_domain.json
"""
import os, sys, math, json
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
JSCC_DIR = os.path.join(os.path.dirname(HERE), 'deep_jscc')
sys.path.insert(0, JSCC_DIR)
from gray_model import DeepJSCC_Gray

SNRS = [0, 2, 4, 7, 10, 13, 16, 19, 22, 25]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CKPTS = {'stl10': os.path.join(JSCC_DIR, 'checkpoints', 'stl10_v2gray_c4_demo_snr19_AWGN_best.pth'),
         'dota': os.path.join(HERE, 'checkpoints', 'dota_gray_c4_snr19_AWGN_best.pth')}


def gray(u8_nchw):
    a = u8_nchw.astype(np.float32)
    y = 0.299 * a[:, 0] + 0.587 * a[:, 1] + 0.114 * a[:, 2]
    return np.clip(np.round(y), 0, 255).astype(np.uint8)[:, None]


@torch.no_grad()
def psnr_at(model, loader, snr):
    model.eval(); model.change_channel('AWGN', snr)
    tot, n = 0.0, 0
    for (b,) in loader:
        x = b.float().to(DEVICE) / 255.0
        tot += F.mse_loss(model(x), x.repeat(1, 3, 1, 1), reduction='sum').item()
        n += x.numel() * 3
    return 10 * math.log10(1.0 / (tot / n))


def main():
    torch.manual_seed(42)
    test = datasets.STL10(os.path.join(os.path.dirname(HERE), 'data'), split='test', download=False)
    loader = DataLoader(TensorDataset(torch.from_numpy(gray(test.data))), batch_size=256)
    out = {'snr': SNRS, 'test_set': 'STL-10 test, 8,000 images, grayscale'}
    for name, path in CKPTS.items():
        m = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0).to(DEVICE)
        m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False)['state_dict'])
        out[f'{name}_model_on_stl10'] = [psnr_at(m, loader, s) for s in SNRS]
        print(name, 'model on STL-10:', [round(v, 2) for v in out[f'{name}_model_on_stl10']], flush=True)
    with open(os.path.join(HERE, 'results_full', 'cross_domain.json'), 'w') as f:
        json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()
