"""Layer-by-layer statistics of the grayscale Deep JSCC (c = 4) and the DeiT-Small
classifier for the architecture table: output shape, parameters, multiply-accumulates.

    python paper/model_stats.py   ->  paper/arch_stats.json
"""
import os, sys, json, time
import torch
from torch.utils.flop_counter import FlopCounterMode

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'deep_jscc'))
from gray_model import DeepJSCC_Gray
from train_classifier import make_model

m = DeepJSCC_Gray(c=4, channel_type='AWGN', snr=19.0).eval()
x = torch.rand(2, 1, 96, 96)   # batch of 2: the encoder squeezes a batch of 1
layers, shapes = [], {}

def hook(name):
    def f(mod, inp, out):
        shapes[name] = (tuple(inp[0].shape[1:]), tuple(out.shape[1:]))
    return f

named = [('adapter.conv1', m.adapter.conv1), ('adapter.conv2', m.adapter.conv2)] + \
        [(f'enc.conv{i}', getattr(m.jscc.encoder, f'conv{i}').conv) for i in range(1, 6)] + \
        [(f'dec.tconv{i}', getattr(m.jscc.decoder, f'tconv{i}').transconv) for i in range(1, 6)]
for n, mod in named:
    mod.register_forward_hook(hook(n))
with torch.no_grad():
    z = m.jscc.encoder(m.adapter(x)); m.jscc.decoder(z)

for n, mod in named:
    (ci, hi, wi), (co, ho, wo) = shapes[n]
    kh, kw = mod.kernel_size
    macs = (ho * wo * co * ci * kh * kw) if isinstance(mod, torch.nn.Conv2d) else (hi * wi * ci * co * kh * kw)
    params = sum(p.numel() for p in mod.parameters())
    layers.append({'name': n, 'kernel': f'{kh}x{kw}', 'stride': mod.stride[0], 'in': [ci, hi, wi],
                   'out': [co, ho, wo], 'params': params, 'macs': macs})

prelu = sum(p.numel() for n_, p in m.named_parameters() if 'prelu' in n_.lower() or 'act' in n_ or 'activate' in n_)
enc_params = sum(p.numel() for p in m.adapter.parameters()) + sum(p.numel() for p in m.jscc.encoder.parameters())
dec_params = sum(p.numel() for p in m.jscc.decoder.parameters())

def flops(model, inp):
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(inp)
    return fc.get_total_flops()

enc_flops = flops(lambda t: m.jscc.encoder(m.adapter(t)), x) / 2
dec_flops = flops(m.jscc.decoder, z) / 2
deit = make_model(pretrained=False).eval()
deit_flops = flops(deit, torch.rand(1, 3, 224, 224))

torch.set_num_threads(1)
with torch.no_grad():
    x1 = x[:1]
    for _ in range(20): m.jscc.encoder(m.adapter(x1))
    t0 = time.perf_counter()
    for _ in range(200): m.jscc.encoder(m.adapter(x1))
    enc_ms = (time.perf_counter() - t0) / 200 * 1000

out = {'layers': layers, 'enc_params': enc_params, 'dec_params': dec_params, 'prelu_params': prelu,
       'enc_macs': enc_flops / 2, 'dec_macs': dec_flops / 2, 'deit_params': sum(p.numel() for p in deit.parameters()),
       'deit_macs': deit_flops / 2, 'enc_cpu_ms_1thread': enc_ms, 'latent': list(z.shape[1:])}
json.dump(out, open(os.path.join(HERE, 'arch_stats.json'), 'w'), indent=1)
for l in layers:
    print(f"{l['name']:14s} {l['kernel']} s{l['stride']}  {l['in']} -> {l['out']}  params {l['params']:6d}  MACs {l['macs'] / 1e6:6.2f}M")
print(f"encoder {enc_params} params, {enc_flops / 2 / 1e6:.1f}M MACs, CPU 1 thread {enc_ms:.2f} ms/image")
print(f"decoder {dec_params} params, {dec_flops / 2 / 1e6:.1f}M MACs; DeiT-S {out['deit_params']} params, {deit_flops / 2 / 1e9:.2f}G MACs")
