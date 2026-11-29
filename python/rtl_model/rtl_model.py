# -*- coding: utf-8 -*-
"""
rtl_model.py — Bit-exact integer model of the ECG accelerator RTL.

Mirrors, stage by stage:
    dwt_fir.v       dwt_fir_lp / dwt_fir_hp      (4-tap FIR, >>8 truncation, 16-bit result)
    dwt_4level.v    dwt_stage, sat_trunc20to12   (keep odd outputs; inter-stage 12-bit "saturation")
    top             A4/D4 interleave             (24-bit sign extension)
    cnn_layers.v    conv_block                   (per-product >>>8 floor, 32-bit accum, ReLU, pool 3, OUT_SHIFT)
    dense_layer.v   dense_layer + argmax4        (same MAC arithmetic, first-max tie-break)

Everything is plain integers, so outputs must match the Verilog simulation exactly.
The DWT taps, saturation, input shift and OUT_SHIFTs are parameters (RTLConfig) so that
RTL changes can be tried here first. Presets: ORIGINAL_RTL (deployed design, the default)
and FIXED_RTL (rtl_fixed/: corrected DWT taps, true saturation, input >>> 3).

Usage:
    from rtl_model import RTLModel
    m = RTLModel.from_coe('weights_final.coe', FIXED_RTL)
    cls, trace = m.run(samples_12bit)        # trace holds every intermediate stream
"""
from dataclasses import dataclass, field
import numpy as np

# ── Fixed-point helpers ──────────────────────────────────────────────────────

def wrap(x, bits):
    """Two's-complement wrap of an integer array to `bits` bits (Verilog truncation)."""
    x = np.asarray(x, dtype=np.int64)
    m = 1 << bits
    return ((x + (m >> 1)) % m) - (m >> 1)

def mac_q8(x, w):
    """One RTL multiply: 32-bit product, arithmetic shift right by 8 (floor)."""
    return wrap(np.asarray(x, np.int64) * np.asarray(w, np.int64), 32) >> 8


# ── Configuration (defaults = current RTL) ───────────────────────────────────

@dataclass
class RTLConfig:
    # Taps in RTL order: H0 multiplies the newest sample in the shift register.
    lp_taps: tuple = (124, 214, 57, -33)
    hp_taps: tuple = (33, -57, -214, 124)
    # 'rtl'  : sat_trunc20to12 as written (checks bits [19:12] -> wraps for 2048..4095)
    # 'true' : proper saturation to [-2048, 2047]
    sat_mode: str = 'rtl'
    input_shift: int = 0                      # ecg_safe = ecg_sample >>> input_shift
    out_shift: tuple = (1, 0, 0, 1)           # conv1..conv4 OUT_SHIFT
    # Weight ROM layout (word offsets in weights_final.coe)
    conv_shapes: tuple = ((10, 2), (24, 10), (24, 24), (24, 24))   # (OUT_CH, IN_CH), K=5
    dense_in: int = 264
    dense_out: int = 4


# Named configurations
ORIGINAL_RTL = RTLConfig()                                   # deployed RTL (DWT bugs included)
FIXED_RTL = RTLConfig(lp_taps=(-33, 57, 214, 124),           # = pywt db2 dec_lo
                      hp_taps=(-124, 214, -57, -33),         # = pywt db2 dec_hi
                      sat_mode='true', input_shift=3)        # rtl_fixed/ (fix 2)
PRESETS = {'original': ORIGINAL_RTL, 'fixed': FIXED_RTL}


# ── DWT ──────────────────────────────────────────────────────────────────────

def fir_rtl(x, taps):
    """dwt_fir_*: on each valid input, y_out <= (sum taps[k]*sr[k]) [23:8], computed from the
    shift register *before* it shifts, so y[n] = sum_k taps[k] * x[n-1-k].
    Works on [..., n] arrays (filters along the last axis), so whole batches run at once."""
    x = np.asarray(x, np.int64)
    n = x.shape[-1]
    xp = np.concatenate([np.zeros(x.shape[:-1] + (4,), np.int64), x], axis=-1)
    acc = np.zeros_like(x)
    for k, h in enumerate(taps):
        acc += h * xp[..., 3 - k: 3 - k + n]       # x[n-1-k]
    return wrap(acc >> 8, 16)                        # mac[23:8], sign-extended into 20 bits

def sat_trunc(x, mode):
    x = np.asarray(x, np.int64)
    if mode == 'true':
        return np.clip(x, -2048, 2047)
    # RTL: in_range = bits[19:12] all equal to the sign bit; otherwise saturate.
    # Bit 11 is not checked, so |x| in [2048, 4095] passes and wraps when cut to 12 bits.
    upper = (x >> 12) & 0xFF
    sign = x < 0
    in_range = (sign & (upper == 0xFF)) | (~sign & (upper == 0))
    return np.where(in_range, wrap(x, 12), np.where(sign, -2048, 2047))

def dwt_stage(x, cfg):
    """LP/HP filter, then keep every 2nd output starting at index 1 (toggle FF phase)."""
    return fir_rtl(x, cfg.lp_taps)[..., 1::2], fir_rtl(x, cfg.hp_taps)[..., 1::2]

def dwt_4level(samples, cfg):
    """samples: [..., 18000] -> A4, D4 of shape [..., 1125] (+ trace of A1..A4 before saturation)."""
    a = np.asarray(samples, np.int64) >> cfg.input_shift
    trace = {}
    for level in range(1, 5):
        A, D = dwt_stage(a, cfg)
        trace[f'A{level}_raw'] = A
        if level < 4:
            a = sat_trunc(A, cfg.sat_mode)
    return A, D, trace


# ── CNN ──────────────────────────────────────────────────────────────────────

def conv_block(x, W, b, out_shift):
    """x: [T, IN_CH] ints, W: [OUT_CH, IN_CH, 5], b: [OUT_CH] -> [T_pool, OUT_CH].
    Valid convolution (first output after 5 inputs), per-product floor, 32-bit accumulator,
    ReLU on accum sign then 24-bit truncation, max-pool 3 (stride 3), >>> OUT_SHIFT."""
    T = x.shape[0] - 4
    win = np.stack([x[k:k + T] for k in range(5)], axis=-1)          # [T, IN, 5], oldest..newest
    prods = mac_q8(win[:, None, :, :], W[None, :, :, :])              # [T, OUT, IN, 5]
    acc = wrap(prods.sum(axis=(2, 3)) + b[None, :], 32)               # [T, OUT]
    relu = np.where(acc < 0, 0, wrap(acc, 24))
    n_pool = T // 3
    pooled = relu[:n_pool * 3].reshape(n_pool, 3, -1).max(axis=1)
    return pooled >> out_shift

def dense(x, W, b):
    """x: [11, 24] (time, channel) as streamed; W: [4, 264] in PyTorch flatten order ch*11+t."""
    x_ct = x.T.reshape(-1)                                            # -> channel-major
    return wrap(mac_q8(x_ct[None, :], W).sum(axis=1) + b, 32)

def argmax4(logits):
    return int(np.argmax(logits))          # first max wins, same as the >= chain in argmax4


# ── Top level ────────────────────────────────────────────────────────────────

@dataclass
class RTLModel:
    conv_W: list
    conv_b: list
    dense_W: np.ndarray
    dense_b: np.ndarray
    cfg: RTLConfig = field(default_factory=RTLConfig)

    @classmethod
    def from_words(cls, words, cfg=None):
        """words: 8202 signed 12-bit ints in ROM order."""
        cfg = cfg or RTLConfig()
        w = np.asarray(words, np.int64)
        pos, conv_W, conv_b = 0, [], []
        for oc, ic in cfg.conv_shapes:
            n = oc * ic * 5
            conv_W.append(w[pos:pos + n].reshape(oc, ic, 5)); pos += n
            conv_b.append(w[pos:pos + oc]); pos += oc
        n = cfg.dense_out * cfg.dense_in
        dW = w[pos:pos + n].reshape(cfg.dense_out, cfg.dense_in); pos += n
        db = w[pos:pos + cfg.dense_out]
        return cls(conv_W, conv_b, dW, db, cfg)

    @classmethod
    def from_coe(cls, path, cfg=None):
        with open(path) as f:
            lines = f.read().split('=')[-1]
        words = [int(t, 16) for t in lines.replace(';', ',').replace('\n', '').split(',') if t.strip()]
        return cls.from_words(wrap(words, 12), cfg)

    def run(self, samples):
        """samples: 18000 signed 12-bit ECG samples -> (class, trace dict)."""
        A4, D4, trace = dwt_4level(samples, self.cfg)
        trace['A4'], trace['D4'] = A4, D4
        x = np.stack([A4, D4], axis=1)                                 # interleave: ch0=A4, ch1=D4
        for i in range(4):
            x = conv_block(x, self.conv_W[i], self.conv_b[i], self.cfg.out_shift[i])
            trace[f'C{i+1}'] = x
        logits = dense(x, self.dense_W, self.dense_b)
        trace['logits'] = logits
        return argmax4(logits), trace


def load_hex_windows(path, win=18000):
    """Read a 12-bit stimulus .hex file -> [n_windows, win] signed ints."""
    with open(path) as f:
        v = [int(l, 16) for l in f if l.strip()]
    v = wrap(v, 12)
    return v[:len(v) // win * win].reshape(-1, win)
