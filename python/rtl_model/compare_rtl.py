# -*- coding: utf-8 -*-
"""
compare_rtl.py — Check rtl_model.py against Verilog simulation dumps, stage by stage.

Each dump (d_<class>_<win>.txt) is written by tb_dump.v and holds:
    A <A4> <D4>            per DWT output
    C1..C4 <ch> <y>        per conv_block output
    L <l0> <l1> <l2> <l3>  logits
    R <class>              final decision

Usage: python compare_rtl.py <dump_folder> [original|fixed]
"""
import sys
from pathlib import Path
import numpy as np
from rtl_model import RTLModel, PRESETS, load_hex_windows

CLASSES = ['normal', 'af', 'other', 'noise']
CONV_CH = [10, 24, 24, 24]

def parse_dump(path):
    rows = [l.split() for l in open(path) if not l.startswith(('RESULT_CYCLES', 'FEED_CYCLES', 'CYCLES'))]
    d = {'A4': np.array([int(r[1]) for r in rows if r[0] == 'A']),
         'D4': np.array([int(r[2]) for r in rows if r[0] == 'A'])}
    for i, ch in enumerate(CONV_CH, 1):
        r = [(int(x[1]), int(x[2])) for x in rows if x[0] == f'C{i}']
        chans = np.array([c for c, _ in r]); vals = np.array([v for _, v in r])
        n = len(vals) // ch
        assert (chans[:n * ch] == np.tile(np.arange(ch), n)).all(), f'C{i} channel order broken'
        d[f'C{i}'] = vals[:n * ch].reshape(n, ch)
    d['logits'] = np.array([int(v) for r in rows if r[0] == 'L' for v in r[1:]])
    d['class'] = [int(r[1]) for r in rows if r[0] == 'R']
    return d

def main(sim_dir='.', config='original', coe='weights_final.coe'):
    sim_dir = Path(sim_dir)
    model = RTLModel.from_coe(sim_dir / coe, PRESETS[config])
    print(f'Model config: {config}')
    stages = ['A4', 'D4', 'C1', 'C2', 'C3', 'C4', 'logits']
    all_ok, n_correct, n = True, 0, 0
    for lbl, name in enumerate(CLASSES):
        wins = load_hex_windows(sim_dir / f'ecg_{name}.hex')
        for w, sig in enumerate(wins):
            dump = sim_dir / f'd_{name}_{w}.txt'
            if not dump.exists():
                continue
            sim = parse_dump(dump)
            cls, tr = model.run(sig)
            res = []
            for s in stages:
                a, b = np.asarray(tr[s]), np.asarray(sim[s])
                ok = a.shape == b.shape and np.array_equal(a, b)
                all_ok &= ok
                res.append('ok' if ok else f'MISMATCH{a.shape}vs{b.shape}')
            cls_ok = sim['class'] == [cls]
            all_ok &= cls_ok
            n += 1; n_correct += (cls == lbl)
            print(f'{name:6s} w{w}: model={cls} sim={sim["class"]}  ' + ' '.join(f'{s}:{r}' for s, r in zip(stages, res)))
    print(f'\n{n} windows compared. Bit-exact: {"YES" if all_ok else "NO"}.  '
          f'Hardware accuracy on these windows: {n_correct}/{n}')
    return all_ok

if __name__ == '__main__':
    sys.exit(0 if main(*sys.argv[1:]) else 1)
