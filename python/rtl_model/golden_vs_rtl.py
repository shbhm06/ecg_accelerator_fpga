# -*- coding: utf-8 -*-
"""
golden_vs_rtl.py — How far is the notebook's hw_inference (Cell 5/8) from the real RTL?

hw_inference only uses quantize_tensor(w) = round(w*256)/256, which is exactly the
.coe word / 256, so it can be rebuilt from weights_final.coe without best_model.pth.
"""
import numpy as np, pywt, torch
import torch.nn.functional as F
from rtl_model import RTLModel, RTLConfig, load_hex_windows

CLASSES = ['normal', 'af', 'other', 'noise']

def notebook_hw_inference(m, x):
    """Cell 5 hw_inference, weights taken from the RTL model (word/256)."""
    q = lambda t: torch.clamp(torch.round(t * 256) / 256, -8.0, 7.99609375)
    t = lambda a: torch.tensor(np.asarray(a, np.float32) / 256)
    W = [t(w) for w in m.conv_W]; B = [t(b) for b in m.conv_b]
    x = q(x.unsqueeze(1))
    x = F.conv2d(x, W[0].reshape(10, 1, 2, 5), B[0])
    x = F.max_pool2d(q(F.relu(x) / 2.0), (1, 3), (1, 3))
    for i in (1, 2, 3):
        x = F.conv2d(x, W[i].unsqueeze(2), B[i])
        x = F.max_pool2d(F.relu(x), (1, 3), (1, 3))
    return F.linear(x.reshape(1, -1), t(m.dense_W), t(m.dense_b))[0]

def notebook_features(sig):
    """Cell 8 load_hex_as_signal: /2000, float pywt db2 level 4, mode='zero'."""
    c = pywt.wavedec(sig.astype(np.float32) / 2000.0, 'db2', level=4, mode='zero')
    n = min(len(c[0]), len(c[1]))
    return torch.tensor(np.stack([c[0][:n], c[1][:n]]), dtype=torch.float32).unsqueeze(0)

def evaluate(cfg=None, label='current RTL'):
    m = RTLModel.from_coe('weights_final.coe', cfg)
    agree = gold_ok = rtl_ok = 0; n = 0; rows = []
    for lbl, name in enumerate(CLASSES):
        for w, sig in enumerate(load_hex_windows(f'ecg_{name}.hex')):
            with torch.no_grad():
                g = int(notebook_hw_inference(m, notebook_features(sig)).argmax())
            r, _ = m.run(sig)
            n += 1; agree += g == r; gold_ok += g == lbl; rtl_ok += r == lbl
            rows.append(f'{name:6s} w{w}: golden={g} rtl={r}{"" if g == r else "   <-- differ"}')
    print(f'--- {label}')
    print('\n'.join(rows))
    print(f'golden correct {gold_ok}/{n} | RTL correct {rtl_ok}/{n} | agree {agree}/{n}\n')

if __name__ == '__main__':
    evaluate()
