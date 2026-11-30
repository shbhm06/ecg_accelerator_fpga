# Fixes and verification log

This records how the design went from the first PYNQ build to the current, hardware-exact version, and how each step was verified.

## Fix 1: Bit-exact RTL model
`python/rtl_model/rtl_model.py` reproduces the RTL arithmetic in integers: DWT FIRs with `>>8` truncation, inter-stage saturation, the A4/D4 interleaver, `conv_block` (per-product `>>>8` floor, 32-bit accumulator, ReLU, max-pool 3, `OUT_SHIFT`), `dense_layer` and `argmax4`.
- **Verified:** Icarus Verilog simulation of all 24 stimulus windows. A4/D4, all four conv layers, the logits and the class match the model exactly.
- **Finding:** the old notebook's `hw_inference` (the original "golden model") disagreed with the actual RTL on 10 of 24 windows, so it could not predict hardware behaviour.

## Fix 2: DWT correctness (`src/dwt_fir.v`, `src/dwt_4level.v`, `src/ecg_accelerator_top.v`)
| Bug | Effect | Fix |
|---|---|---|
| LP taps in reversed order; HP taps reversed with one wrong sign (relative to `pywt` `db2` `dec_lo`/`dec_hi`) | Hardware D4 had about 0.1 correlation with the training D4; A4 had 0.67–0.92 | LP `[-33, 57, 214, 124]`, HP `[-124, 214, -57, -33]` (newest sample first). Now A4 > 0.99, D4 0.95–0.98 |
| `sat_trunc20to12` checked bits `[19:12]` | Values with magnitude 2048–4095 wrapped (e.g. +3000 became negative) instead of saturating | Check bits `[19:11]` |
| The input pre-scaling described in the comments was missing | A1–A3 overflowed 12 bits 30–400 times per window | `INPUT_SHIFT = 3` parameter, `ecg_safe = ecg_sample >>> INPUT_SHIFT`; max \|A4\| ≈ 985, no saturation |

- **Verified:** bit-exact model (`FIXED_RTL`) against Icarus simulation, 24/24 windows, every stage.

## Fix 3: Hardware-exact training (`python/train_hw.py`)
- **Features = hardware features.** Each record is prepared like the stimulus files (first 60 s, mean removed, peak → ±2000, 12-bit) and passed through the bit-exact fixed DWT.
- **No test leakage.** The 20 % test split is held out first. Model selection uses a validation split of the remaining 80 %. (The old pipeline ran 5-fold CV over all records, test set included.)
- **QAT with the RTL arithmetic:** Q4.8 12-bit weights, floor after every product, `OUT_SHIFT` = (1, 0, 0, 1). The torch model's logits equal the bit-exact RTL model's on all 1706 test records.
- **Stimulus files come from the test set only** (top-6 confident correct per class).

### Results: held-out test set (1706 records), bit-exact hardware
| Design | CinC F1 (N/AF/O) | Accuracy |
|---|---|---|
| First PYNQ build (old RTL + old weights) | 0.372 | 39.2 % |
| **Current (`src/` + `weights/weights_hw.coe`)** | **0.691** | **76.4 %** |

The old weights were trained with test leakage, so even 0.372 overstates them. The previously reported "75 %" came from 24 hand-picked training windows.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | 0.851 | 0.883 | 0.867 |
| AF | 0.575 | 0.595 | 0.585 |
| Other | 0.694 | 0.564 | 0.622 |
| Noise | 0.443 | 0.825 | 0.577 |

Confusion matrix (rows = true N, A, O, ~):
```
[[892  10  79  29]
 [ 10  88  41   9]
 [139  54 277  21]
 [  7   1   2  47]]
```
Training curve: validation CinC F1 0.692 (float) → 0.684 (post-training quantisation) → 0.702 (QAT).

- **Verified:** Icarus simulation of the fixed RTL with the new weights and stimulus files gives 24/24 correct and bit-exact at every stage. Vivado behavioural simulation (`tb_ecg_wrapper`, through the AXI wrapper) also gives 24/24.

## Known open items
- **Throughput:** ~~fixed 50-cycle wait, no back-pressure~~ fixed by the valid/ready handshake ([handshake.md](handshake.md)). Conv2 (≈1300 cycles per output step, one MAC per cycle) now limits throughput to 27 cycles/sample. Only 25 of 220 DSPs are used.
- **BRAM:** each of the five layers instantiates the full 8202-word weight ROM.
- ~~**AXI:** `m_axis` ignores `tready`~~ fixed by the handshake.
- **Implementation numbers** in the README are from the first build; rerun them after rebuilding with the fixed RTL.
