# ECG Arrhythmia Classifier: FPGA Hardware Accelerator (PYNQ-Z2 / Zynq XC7Z020)

A Verilog hardware accelerator for ECG arrhythmia classification, deployed on a PYNQ-Z2 board. It takes a stream of raw 12-bit ECG samples over AXI4-Stream, computes a 4-level db2 DWT, runs a 4-layer CNN and a dense classifier, and outputs one of four classes: **Normal, AF (atrial fibrillation), Other, Noise**. The architecture follows Loh et al., ASAP 2020 (Table I). Training uses the PhysioNet/CinC 2017 dataset.

The Python side includes a **bit-exact integer model of the RTL**. It is verified value-for-value against Verilog simulation and is used both to train the network on exactly what the hardware computes and to measure hardware accuracy on the full test set.

## Results

Held-out test set: 1706 records, never used for training or model selection. Accuracy is computed with the bit-exact RTL model, i.e. the classifications the FPGA produces.

| Metric | Value |
|---|---|
| **CinC 2017 F1** (macro over N, AF, Other) | **0.691** |
| Accuracy (4 classes) | 76.4 % |
| Per-class F1: Normal / AF / Other / Noise | 0.867 / 0.585 / 0.622 / 0.577 |
| Stimulus set (24 test-set windows), Vivado behavioural sim | 24 / 24 |

Paper reference: CinC F1 0.781 (floating point). See [docs/fixes_and_verification.md](docs/fixes_and_verification.md) for the full confusion matrix and how these numbers were obtained. The same file also covers what changed from the first build, which scored 0.372 on this test set.

## System overview

```
PS (ARM) --AXI4-Stream--> [ecg_axi_wrapper] --> [ecg_accelerator_top] --> class --> PS (ARM)
                                                        |
           >>>3 -> dwt_4level -> interleave(A4,D4) -> conv1 -> conv2 -> conv3 -> conv4 -> dense_layer -> argmax4
```

| Stage | Module | Function |
|---|---|---|
| 1 | `ecg_axi_wrapper` | AXI4-Stream I/O with valid/ready back-pressure (≈27 cycles/sample), TLAST per result |
| 2 | `ecg_accelerator_top` | Input pre-scale (`INPUT_SHIFT = 3`), A4/D4 interleaver, wiring |
| 3 | `dwt_4level` / `dwt_fir` | 4-level db2 DWT (taps = `pywt` `dec_lo`/`dec_hi` × 256), 12-bit saturation between stages |
| 4 | `conv_block` ×4 | Kernel 5, one MAC per cycle, per-product `>>>8`, ReLU, max-pool 3, `OUT_SHIFT`; valid/ready in and out |
| 5 | `dense_layer` + `argmax4` | 264 → 4 fully connected layer, then the final 2-bit class |

Arithmetic: Q4.8 12-bit weights in BRAM (`weights_hw.coe`, 8202 words), 24-bit activations, 32-bit accumulators.

## Repository layout

```
src/                         RTL
  ecg_axi_stream_wrapper.v     AXI4-Stream shell (module ecg_axi_wrapper)
  ecg_accelerator_top.v        Classifier core
  dwt_4level.v, dwt_fir.v      DWT
  cnn_layers.v                 conv_block
  dense_layer.v                dense_layer, argmax4
tb/
  tb_ecg_accelerator.v         Self-checking AXI testbench (tb_ecg_wrapper): 24 windows, prints accuracy
  tb_dump.v                    Dumps every pipeline stage, for comparison with the Python model
  sim_models/blk_mem_gen_0.v   Behavioural BRAM for non-Vivado simulators (Vivado uses the real IP)
weights/weights_hw.coe       Block Memory Generator init file (Q4.8, 12-bit)
data/ecg_*.hex               Stimulus: 6 windows x 18000 samples per class, from the test set
python/
  train_hw.py                  Hardware-exact training, export and evaluation (current pipeline)
  rtl_model/                   Bit-exact RTL model and comparison tools (see its README)
  models/                      Trained QAT/float models and report.json
  requirements.txt
  legacy/                      Original Colab notebook, its local port, and the first-build weights
docs/fixes_and_verification.md
```

## Reproduce

**Simulation (Vivado):**
1. Add `src/*.v` as design sources.
2. Add a Block Memory Generator IP named `blk_mem_gen_0`: single-port ROM, width 12, depth 8202, read latency 1, init file `weights/weights_hw.coe`.
3. Add `tb/tb_ecg_accelerator.v` and the four `data/ecg_*.hex` files as simulation sources.
4. Run behavioural simulation. Expect `Final Results: 24 / 24 correct`.

**Training and evaluation (Python 3.10+):**
```
cd python
python -m venv .venv && .venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
python train_hw.py              # downloads CinC 2017 (~100 MB) on first run; ~40 min on CPU
python train_hw.py --quick      # 3-minute smoke test
```
Outputs go to `python/outputs_hw/`: `weights_hw.coe`, stimulus `.hex` files, `report.json` with test-set metrics. Results vary slightly between runs.

**On the board:** the stimulus windows are prepared exactly like the training data (first 18000 samples, mean removed, peak scaled to ±2000, 12-bit). Any new input must be prepared the same way.

## Implementation (first build, Vivado, XC7Z020 @ 65 MHz)

| WNS | TNS | WHS | LUT | FF | BRAM | DSP |
|---|---|---|---|---|---|---|
| 1.820 ns | 0 | 0.010 ns | 15,693 | 26,789 | 23 | 25 |

These figures are from the first build. The DWT fixes change only constants and a shift, so they should barely move, but they will be updated after re-implementation.

## Roadmap
- ~~Valid/ready back-pressure instead of the fixed 50-cycle throttle~~ — done: 51 → 27 cycles/sample (1.89×), see [docs/handshake.md](docs/handshake.md).
- Throughput: parallel MACs (only 25/220 DSPs used).
- Per-layer weight ROMs instead of five copies of the full ROM.
- Refreshed implementation numbers, bitstream and PYNQ notebook for the fixed design.

## Supplementary material
- Full first-build project files: [Google Drive](https://drive.google.com/drive/folders/1dFimWZfFsip886fi_u340XvsGY96q8ri?usp=sharing)
- First-build hardware demo video: [Google Drive](https://drive.google.com/drive/folders/1e4fYbojsFO45i1OM_fsGQOWlWUhlaWBA?usp=sharing)

## References
- Loh, B.C.S. et al., *"Deep Learning for Cardiac Arrhythmia Detection,"* ASAP 2020: reference CNN architecture (Table I).
- Clifford, G.D. et al., *"AF Classification from a Short Single Lead ECG Recording,"* PhysioNet/CinC Challenge 2017.
