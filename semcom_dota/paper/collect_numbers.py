"""Every number the paper quotes, in one JSON file read by build_paper.js.

    python paper/collect_numbers.py   ->  paper/numbers.json
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'deep_jscc'))
import build_chips
from gray_model import DeepJSCC_Gray

R = json.load(open(os.path.join(ROOT, 'results_paper', 'experiments.json')))
A = json.load(open(os.path.join(ROOT, 'results_classifier', 'analysis.json')))
CM = json.load(open(os.path.join(build_chips.OUT_DIR, 'manifest.json')))
PM = json.load(open(os.path.join(ROOT, 'data', 'dota_v1', 'patches', 'manifest.json')))
CLS = build_chips.CLASSES
_, y, _ = build_chips.load('test')
pred = np.array(A['pred'])
cm = np.zeros((15, 15), int); np.add.at(cm, (y, pred), 1)
rec = cm.diagonal() / cm.sum(1); prec = cm.diagonal() / cm.sum(0).clip(1)
f1 = 2 * prec * rec / (prec + rec)
iv, il = CLS.index('small-vehicle'), CLS.index('large-vehicle')
jscc = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0)

S = R['snr']
def at(ch, s, key, snr): return R[ch][s][key][S.index(snr)]
CHS = [c for c in ('rician', 'rician10', 'awgn') if c in R]
acc = {}
for ch in CHS:
    acc[ch] = {}
    for s in R[ch]:
        acc[ch][s] = [100 * a for a in R[ch][s]['acc_clean']]
        acc[ch][s + '+'] = [100 * a for a in R[ch][s]['acc_jscc']]
        acc[ch][s + '*'] = [100 * max(a, b) for a, b in zip(R[ch][s]['acc_clean'], R[ch][s]['acc_jscc'])]

N = {
    'snr': S,
    'classes': CLS,
    'n_scenes': {k: len(PM['splits'][k]['scenes']) for k in ('train', 'val', 'test')},
    'n_patches_train': PM['splits']['train']['n_patches'],
    'n_chips': {k: CM['splits'][k]['n'] for k in ('train', 'val', 'test')},
    'test_per_class': [CM['splits']['test']['per_class'][c] for c in CLS],
    'train_per_class': [CM['splits']['train']['per_class'][c] for c in CLS],
    'clean': {'acc': 100 * float((pred == y).mean()), 'bacc': 100 * float(rec.mean()), 'f1': 100 * float(f1.mean()),
              'tta': 100 * R['clean']['clean_tta']['acc'], 'adapted': 100 * R['clean']['jscc']['acc'],
              'recall': (100 * rec).tolist(), 'n_wrong': int((pred != y).sum()),
              'veh_conf': int(cm[iv, il] + cm[il, iv])},
    'acc': acc,
    'bacc': {ch: {k: [100 * v for v in R[ch][k]['bacc_jscc' if k.startswith(('gdjscc', 'djscc')) else 'bacc_clean']] for k in R[ch]} for ch in CHS},
    'psnr': {ch: {s: R[ch][s]['psnr'] for s in R[ch]} for ch in CHS},
    'ssim': {ch: {s: R[ch][s]['ssim'] for s in R[ch]} for ch in CHS},
    'data_volume': json.load(open(os.path.join(HERE, 'data_volume.json'))),
    'quant_bits': R.get('quant_bits', 0), 'k_los': R.get('rician10_k'),
    'uses': R['uses'], 'k': R['k_symbols'], 'ldpc_thr_db': R['ldpc_thr_db'], 'fill_grey': R['fill_grey'],
    'n_patch_eval': R['n_patch'],
    'backoff': R['rician']['jpeg_ideal']['backoff_chip'],
    'ldpc': {**R.get('ldpc', {}),
             'frame_ok': {ch: [100 * v for v in R[ch]['jpeg_ldpc'].get('frame_ok_chip', [])] for ch in CHS if 'jpeg_ldpc' in R[ch]}},
    'jscc_params': sum(p.numel() for p in jscc.parameters()),
    'deit_params': A['n_params'],
}
json.dump(N, open(os.path.join(HERE, 'numbers.json'), 'w'), indent=1)
print('wrote numbers.json; JSCC params', N['jscc_params'], 'DeiT params', N['deit_params'])
for snr in (-12, -6, 0, 6, 12):
    print(snr, {k: round(v[S.index(snr)], 1) for k, v in acc['rician'].items() if k in ('djscc_rician+', 'jpeg_ldpc*', 'jpeg_ideal*')})
