# Bit-exact RTL model

`rtl_model.py` is an integer-only Python copy of the Verilog datapath. Given the same 12-bit samples and `.coe` weights, it produces **exactly** the same A4/D4, conv1–4 outputs, logits and class as the RTL. This was checked against Icarus Verilog simulation, comparing every value at every stage, for both the original and the fixed RTL.

| File | Purpose | Needs |
|---|---|---|
| `rtl_model.py` | The bit-exact model (`RTLModel`, `RTLConfig`, presets `ORIGINAL_RTL` / `FIXED_RTL`) | numpy |
| `compare_rtl.py` | Compares the model against simulation dumps from `tb/tb_dump.v`, stage by stage | numpy |
| `golden_vs_rtl.py` | Compares the legacy notebook's `hw_inference` against the RTL model | numpy, torch, PyWavelets |

## Quick use

```python
from rtl_model import RTLModel, FIXED_RTL, load_hex_windows
m = RTLModel.from_coe('../../weights/weights_hw.coe', FIXED_RTL)
sig = load_hex_windows('../../data/ecg_af.hex')[0]
cls, trace = m.run(sig)          # trace['A4'], trace['C3'], trace['logits'], ...
```

- `FIXED_RTL` = the RTL in `src/` (current).
- `ORIGINAL_RTL` = the pre-fix design (reversed DWT taps, wrapping saturation, no input shift). Kept so the old weights can still be evaluated.

`RTLConfig` holds the DWT taps, saturation mode, input shift and per-layer `OUT_SHIFT`. You can test an RTL change here in seconds, before editing Verilog. `dwt_4level` accepts a whole batch of windows (`[N, 18000]`) at once.

## Re-checking after an RTL change

1. Generate one dump per stimulus window with `tb/tb_dump.v`. From the repo root, using Icarus:
   ```
   iverilog -g2012 -o tb.vvp tb/tb_dump.v src/ecg_accelerator_top.v src/dwt_4level.v src/dwt_fir.v src/cnn_layers.v src/dense_layer.v tb/sim_models/blk_mem_gen_0.v
   vvp -n tb.vvp +hex=ecg_af.hex +win=0 +out=d_af_0.txt
   ```
   The behavioural BRAM model reads `weights.mem`: the `.coe` values, one hex word per line. Run it in a folder that has `weights.mem`, the `ecg_*.hex` files and the `.coe`.
   In Vivado xsim, set `tb_dump` as the simulation top and pass `-testplusarg hex=... -testplusarg win=... -testplusarg out=...`.
2. Run `python compare_rtl.py <dump_folder> fixed`.

If you change the RTL, update `RTLConfig` (or the model) to match. A mismatch means the two have diverged.
