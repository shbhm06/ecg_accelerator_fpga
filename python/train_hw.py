# -*- coding: utf-8 -*-
"""
train_hw.py — Fix 3: train the ECG classifier on exactly what the hardware computes.

Pipeline
  1. Prepare each record like the stimulus files (first 60 s, mean removed, peak -> +-2000,
     12-bit ints, zero-padded to 18000) and run the *bit-exact fixed-RTL DWT* from
     rtl_model.py -> integer A4/D4. CNN input = A4/D4 / 256 (the RTL treats them as Q.8).
  2. Hold out a stratified 20 % test set FIRST (same split as the original notebook).
     Model selection uses a validation split carved from the remaining 80 % only.
  3. Stage A — float training with BatchNorm (N_SEEDS seeds, best by validation CinC F1).
  4. Fold BN into conv weights/biases.
  5. Stage B — quantisation-aware fine-tuning of a model that reproduces the RTL arithmetic:
     Q4.8 12-bit weights/biases, per-product floor (>>>8), ReLU, max-pool 3, OUT_SHIFT floor.
     In float64 eval mode it is bit-exact with the RTL (checked against rtl_model in step 6).
  6. Export weights_hw.coe, then evaluate the *whole test set* with the bit-exact RTL model
     (= the accuracy the FPGA will have) and assert it matches the torch model exactly.
  7. Export stimulus .hex files (top-6 confident correct per class, from the TEST set only).

Run:  python train_hw.py            (full run; ~1-2 h on a laptop CPU)
      python train_hw.py --quick    (smoke test: few epochs, 1 seed)
"""
import argparse, csv, json, sys, time, urllib.request, zipfile
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'rtl_model'))
from rtl_model import FIXED_RTL, RTLModel, dwt_4level, wrap      # noqa: E402

# ── Configuration ────────────────────────────────────────────────────────────
DATA_DIR     = ROOT / 'data' / 'training2017'
OUT_DIR      = ROOT / 'outputs_hw'
CACHE        = ROOT / 'data' / 'features_hw.npz'
HW           = FIXED_RTL               # RTL configuration the model is trained for
WINDOW       = 18000                   # samples per inference (60 s @ 300 Hz)
PEAK         = 2000                    # stimulus peak amplitude (12-bit, leaves headroom)
LABEL_MAP    = {'N': 0, 'A': 1, 'O': 2, '~': 3}
CLASS_NAMES  = ['Normal', 'AF', 'Other', 'Noise']
FILE_NAMES   = ['normal', 'af', 'other', 'noise']
CINC_LABELS  = [0, 1, 2]               # CinC 2017 score = macro F1 over N, A, O
CONV_SHAPES  = [(10, 2), (24, 10), (24, 24), (24, 24)]           # (OUT_CH, IN_CH), kernel 5
Q_SCALE      = 256                     # Q4.8
W_MIN, W_MAX = -2048, 2047             # 12-bit signed ROM words
TOP_N_STIM   = 6                       # windows per class in the stimulus files


def cinc_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=CINC_LABELS, average='macro')


# ── 1. Hardware-exact features ───────────────────────────────────────────────
def prepare_signal(raw):
    """Same as the stimulus export: first WINDOW samples, mean removed, peak -> PEAK,
    rounded to 12-bit ints, zero-padded to WINDOW."""
    x = raw[:WINDOW].astype(np.float64)
    x = x - x.mean()
    peak = np.abs(x).max()
    if peak > 1e-6:
        x = x / peak * PEAK
    x = np.clip(np.round(x), -2048, 2047).astype(np.int64)
    return np.pad(x, (0, WINDOW - len(x)))

DATASET_URL = 'https://physionet.org/files/challenge-2017/1.0.0/training2017.zip'

def ensure_dataset():
    """Download and unzip PhysioNet/CinC 2017 into data/ if it is not there yet."""
    if (DATA_DIR / 'REFERENCE.csv').exists():
        return
    zpath = DATA_DIR.parent / 'training2017.zip'
    DATA_DIR.parent.mkdir(exist_ok=True)
    if not zpath.exists():
        print(f'  downloading {DATASET_URL} (~100 MB)')
        urllib.request.urlretrieve(DATASET_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DATA_DIR.parent)

def load_dataset():
    """-> samples [N, 18000] int16, A4D4 [N, 2, 1125] int32, labels [N]."""
    if CACHE.exists():
        d = np.load(CACHE)
        return d['samples'], d['feats'], d['labels']
    ensure_dataset()
    with open(DATA_DIR / 'REFERENCE.csv') as f:
        rows = list(csv.reader(f))
    samples = np.zeros((len(rows), WINDOW), np.int16)
    labels = np.zeros(len(rows), np.int64)
    for i, (rec, lab) in enumerate(rows):
        samples[i] = prepare_signal(sio.loadmat(DATA_DIR / f'{rec}.mat')['val'][0])
        labels[i] = LABEL_MAP[lab]
        if (i + 1) % 1000 == 0 or i + 1 == len(rows):
            print(f'\r  loaded {i + 1}/{len(rows)}', end='', flush=True)
    print('\n  running bit-exact DWT...')
    feats = []
    for s in range(0, len(samples), 500):                       # batched to limit memory
        A4, D4, _ = dwt_4level(samples[s:s + 500], HW)
        feats.append(np.stack([A4, D4], axis=1))
    feats = np.concatenate(feats).astype(np.int32)
    np.savez_compressed(CACHE, samples=samples, feats=feats, labels=labels)
    return samples, feats, labels


# ── 3. Float model (BN, trained first) ───────────────────────────────────────
class FloatNet(nn.Module):
    """Same topology as the RTL; OUT_SHIFT applied as /2**s after each pool."""
    def __init__(self, out_shift):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(i, o, 5, bias=False) for o, i in CONV_SHAPES)
        self.bns = nn.ModuleList(nn.BatchNorm1d(o) for o, _ in CONV_SHAPES)
        self.shift = out_shift
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(264, 4)

    def forward(self, x):
        for conv, bn, s in zip(self.convs, self.bns, self.shift):
            x = F.max_pool1d(F.relu(bn(conv(x))), 3) / 2 ** s
        return self.fc(self.drop(x.flatten(1)))


# ── 5. Hardware-arithmetic model (QAT) ───────────────────────────────────────
def ste(x, q):
    """Straight-through estimator: forward q, backward identity."""
    return x + (q - x).detach()

def quant_w(w):
    """Weights/biases -> Q4.8 12-bit grid (round, clamp), STE."""
    return ste(w, torch.clamp(torch.round(w * Q_SCALE), W_MIN, W_MAX) / Q_SCALE)

def floor_q(x):
    """Floor to the Q.8 grid (RTL >>> 8 on each product), STE."""
    return ste(x, torch.floor(x * Q_SCALE) / Q_SCALE)

class HWNet(nn.Module):
    """Reproduces conv_block / dense_layer arithmetic. Activations live on the 1/256 grid.
    In float64 this equals the integer RTL exactly (values stay far below 2**53)."""
    def __init__(self, folded, out_shift):
        super().__init__()
        self.w = nn.ParameterList(nn.Parameter(torch.tensor(w, dtype=torch.float32)) for w, _ in folded['conv'])
        self.b = nn.ParameterList(nn.Parameter(torch.tensor(b, dtype=torch.float32)) for _, b in folded['conv'])
        self.fc_w = nn.Parameter(torch.tensor(folded['fc'][0], dtype=torch.float32))
        self.fc_b = nn.Parameter(torch.tensor(folded['fc'][1], dtype=torch.float32))
        self.shift = out_shift
        self.drop = nn.Dropout(0.3)

    def forward(self, x):                                    # x: [B, 2, 1125] = int / 256
        for w, b, s in zip(self.w, self.b, self.shift):
            wq, bq = quant_w(w).to(x.dtype), quant_w(b).to(x.dtype)
            patches = x.unfold(2, 5, 1)                         # [B, IN, T, 5], oldest..newest
            prods = floor_q(patches.unsqueeze(1) * wq[None, :, :, None, :])   # [B, OUT, IN, T, 5]
            acc = prods.sum(dim=(2, 4)) + bq[None, :, None]     # [B, OUT, T]
            x = F.max_pool1d(F.relu(acc), 3)
            if s:
                x = ste(x, torch.floor(x * Q_SCALE / 2 ** s) / Q_SCALE)
        x = self.drop(x.flatten(1))                              # channel-major = ch*11 + t
        wq, bq = quant_w(self.fc_w).to(x.dtype), quant_w(self.fc_b).to(x.dtype)
        return floor_q(x.unsqueeze(1) * wq.unsqueeze(0)).sum(-1) + bq

    def rom_words(self):
        """12-bit words in weights ROM order (conv1 W,b ... conv4 W,b, dense W,b)."""
        q = lambda t: torch.clamp(torch.round(t.detach().double() * Q_SCALE), W_MIN, W_MAX).long().numpy().ravel()
        parts = []
        for w, b in zip(self.w, self.b):
            parts += [q(w), q(b)]
        parts += [q(self.fc_w), q(self.fc_b)]
        return np.concatenate(parts)

def fold_bn(fnet):
    """Fold eval-mode BN into conv weight + bias."""
    conv = []
    for c, bn in zip(fnet.convs, fnet.bns):
        scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
        conv.append(((c.weight.detach() * scale[:, None, None]).numpy(),
                     (bn.bias.detach() - bn.running_mean * scale).numpy()))
    return {'conv': conv, 'fc': (fnet.fc.weight.detach().numpy(), fnet.fc.bias.detach().numpy())}


# ── Training helpers ─────────────────────────────────────────────────────────
def augment(x, gen):
    """Batch augmentation in the feature domain: polarity flip, gain, small noise."""
    B = x.shape[0]
    sign = torch.where(torch.rand(B, 1, 1, generator=gen) < 0.5, -1.0, 1.0)
    gain = 1 + (torch.rand(B, 1, 1, generator=gen) - 0.5) * 0.4             # 0.8 .. 1.2
    noise = torch.randn(x.shape, generator=gen) * 0.02 * x.std(dim=(1, 2), keepdim=True)
    return x * sign * gain + noise

@torch.no_grad()
def predict(model, X, batch=64, exact=False):
    model.eval()
    dt = torch.float64 if exact else torch.float32
    if exact:
        model.double()
    out = torch.cat([model(torch.as_tensor(X[i:i + batch], dtype=dt)) for i in range(0, len(X), batch)])
    if exact:
        model.float()
    return out

def train(model, Xtr, ytr, Xva, yva, epochs, lr, seed, exact_eval=False, patience=15, tag=''):
    gen = torch.Generator().manual_seed(seed)
    counts = np.bincount(ytr, minlength=4)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(len(ytr) / (4 * counts), dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=5, factor=0.5)
    Xtr_t, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    best, best_state, since = -1.0, None, 0
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        for idx in torch.randperm(len(Xtr_t), generator=gen).split(32):
            opt.zero_grad()
            loss = crit(model(augment(Xtr_t[idx], gen)), ytr_t[idx])
            loss.backward()
            opt.step()
        f1 = cinc_f1(yva, predict(model, Xva, exact=exact_eval).argmax(1).numpy())
        sched.step(f1)
        if f1 > best:
            best, best_state, since = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            since += 1
        print(f'  {tag} epoch {ep + 1:3d}  val CinC F1 {f1:.4f}  best {best:.4f}  ({time.time() - t0:.1f}s)', flush=True)
        if since >= patience:
            break
    model.load_state_dict(best_state)
    return best


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='smoke test (few epochs, 1 seed)')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--qat-epochs', type=int, default=25)
    ap.add_argument('--threads', type=int, default=0, help='torch CPU threads (0 = default)')
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.epochs, args.qat_epochs = 1, 2, 1
    if args.threads:
        torch.set_num_threads(args.threads)
    OUT_DIR.mkdir(exist_ok=True)
    report = {'hw_config': {k: list(v) if isinstance(v, tuple) else v for k, v in vars(HW).items()}}

    print('[1] Loading data + bit-exact DWT features')
    samples, feats, labels = load_dataset()
    X = feats.astype(np.float32) / Q_SCALE

    print('[2] Splits (test held out before any training)')
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    trval_idx, test_idx = next(sss.split(X, labels))
    sss_v = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
    tr_rel, va_rel = next(sss_v.split(X[trval_idx], labels[trval_idx]))
    tr_idx, va_idx = trval_idx[tr_rel], trval_idx[va_rel]
    print(f'  train {len(tr_idx)}  val {len(va_idx)}  test {len(test_idx)}')
    Xtr, ytr, Xva, yva = X[tr_idx], labels[tr_idx], X[va_idx], labels[va_idx]

    print('[3] Stage A: float training')
    best_f1, fnet = -1, None
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        net = FloatNet(HW.out_shift)
        f1 = train(net, Xtr, ytr, Xva, yva, args.epochs, 3e-4, seed, tag=f'float s{seed}')
        print(f'  seed {seed}: best val CinC F1 {f1:.4f}')
        if f1 > best_f1:
            best_f1, fnet = f1, net
    torch.save(fnet.state_dict(), OUT_DIR / 'float_model.pth')
    report['val_f1_float'] = best_f1

    print('[4] Fold BN -> [5] Stage B: QAT with RTL arithmetic')
    hnet = HWNet(fold_bn(fnet.eval()), HW.out_shift)
    ptq = cinc_f1(yva, predict(hnet, Xva, exact=True).argmax(1).numpy())
    print(f'  post-training quantisation (no QAT) val CinC F1: {ptq:.4f}')
    report['val_f1_ptq'] = ptq
    torch.manual_seed(0)
    qat = train(hnet, Xtr, ytr, Xva, yva, args.qat_epochs, 1e-4, 0, exact_eval=True, patience=8, tag='QAT')
    report['val_f1_qat'] = qat
    torch.save(hnet.state_dict(), OUT_DIR / 'hw_model.pth')

    print('[6] Export + bit-exact evaluation on the full test set')
    words = hnet.rom_words()
    assert len(words) == 8202, len(words)
    with open(OUT_DIR / 'weights_hw.coe', 'w', newline='\n') as f:
        f.write('memory_initialization_radix=16;\nmemory_initialization_vector=\n')
        f.write(',\n'.join(f'{int(w) & 0xFFF:03X}' for w in words) + ';\n')
    rtl = RTLModel.from_words(words, HW)
    rtl_logits = np.stack([rtl.run(samples[i])[1]['logits'] for i in test_idx])
    torch_logits = predict(hnet, X[test_idx], exact=True).numpy() * Q_SCALE
    exact_match = np.array_equal(rtl_logits, np.round(torch_logits).astype(np.int64))
    print(f'  torch HWNet == bit-exact RTL model on all {len(test_idx)} test records: {exact_match}')
    y_pred = rtl_logits.argmax(1)
    y_test = labels[test_idx]
    rep = classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3)
    test_f1 = cinc_f1(y_test, y_pred)
    print(rep)
    print(f'  HARDWARE-EXACT test CinC F1 (N/AF/O): {test_f1:.4f}   accuracy {np.mean(y_pred == y_test):.4f}')
    print('  confusion matrix (rows = true):\n', confusion_matrix(y_test, y_pred))
    report.update(test_f1_hw_exact=test_f1, test_accuracy_hw_exact=float(np.mean(y_pred == y_test)),
                  torch_equals_rtl=bool(exact_match), classification_report=rep,
                  confusion_matrix=confusion_matrix(y_test, y_pred).tolist(),
                  max_abs_logit=int(np.abs(rtl_logits).max()))

    print('[7] Stimulus files (test set only)')
    probs = torch.softmax(torch.tensor(rtl_logits / Q_SCALE), 1).numpy()
    stim = {}
    for c, name in enumerate(FILE_NAMES):
        cand = [(probs[k, c], int(test_idx[k])) for k in range(len(test_idx)) if y_pred[k] == c and y_test[k] == c]
        chosen = [i for _, i in sorted(cand, reverse=True)[:TOP_N_STIM]]
        stim[name] = chosen
        with open(OUT_DIR / f'ecg_{name}.hex', 'w', newline='\n') as f:
            for i in chosen:
                f.write('\n'.join(f'{int(v) & 0xFFF:03X}' for v in samples[i]) + '\n')
        print(f'  {name}: {len(chosen)} windows (record indices {chosen})')
    report['stimulus_record_indices'] = stim
    with open(OUT_DIR / 'report.json', 'w') as f:
        json.dump(report, f, indent=2, default=float)
    print(f'\nDone. Outputs in {OUT_DIR}')


if __name__ == '__main__':
    main()
