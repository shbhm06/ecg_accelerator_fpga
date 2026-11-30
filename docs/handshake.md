# Step 1: valid/ready flow control

## Why
| Problem (v1) | Consequence |
|---|---|
| `conv_block` shifted a new input vector into its window as soon as the last channel arrived, even mid-computation, and only noticed new vectors while idle | A vector arriving during a computation corrupted that computation and was itself never computed. The design worked only because the AXI wrapper held back every sample for a fixed 50 cycles. |
| `m_axis` ignored `tready` | A result was lost if the DMA wasn't ready to receive it. |
| The fixed 51-cycle input pacing | It had to be hand-tuned to the slowest layer and retuned after any change. |

## How
- **`conv_block`** gets `in_ready` / `out_ready`.
  - Input words are accepted when `valid_in && in_ready`. A complete vector is held in `x_buf` (`vec_pending`) while the previous one is still being computed.
  - The vector is shifted into the window only when the block is idle and every previous pooled output has been passed on, so pooling can't overwrite a result that hasn't been sent.
  - The output word is held until `out_ready`.
- **Top level:** a 4-entry FIFO for (A4, D4) pairs. The DWT can't be paused once a sample is inside it, so an input sample is accepted only while the FIFO has at least 2 free entries. At most one pair can be in flight at a time (one pair per 16 inputs, 4-cycle DWT latency), so the FIFO can never overflow; a simulation-only check flags it if it ever does. The interleaver sends A4 then D4 to conv1 with the handshake.
- **`dense_layer`:** `in_ready` while collecting; the logits are held until `out_ready`. **`argmax4`:** a register stage with valid/ready.
- **`ecg_axi_wrapper`:** the 50-cycle throttle is removed. `s_axis_tready` comes from the design, `m_axis_tvalid` is held until `tready`, and `TLAST` is sent with every result.
- **Cleanup:** the simulation-only `initial $display` in the top level is removed, the `*_r2` pipeline registers are now reset, and the logits `$display` prints once per result inside `translate_off`.

The arithmetic and the order of data are unchanged, so `python/rtl_model` (`FIXED_RTL`) is still the bit-exact reference.

## Verification
| Test | Result |
|---|---|
| `tb_dump`, full-rate input, 24 windows, every stage compared with `rtl_model` | Bit-exact, 24/24 |
| `tb_dump +stress=<seed>`: random input gaps and random result stalls, 24 windows | Bit-exact, 24/24, no lost or duplicated data |
| `tb_ecg_accelerator` (AXI): normal and `+stress=7` | 24/24 in both; ≈465k cycles from reset to result per window |

## Performance
| | v1 | v2 (handshake) |
|---|---|---|
| Cycles per input sample | 51 (fixed throttle) | **27.0** (set by conv2's compute time) |
| 60 s window (18000 samples) | ~918k cycles | **~486k cycles (1.89× faster)** |

The new limit is conv2: 24 output channels × (50 MACs + bias/pipeline) ≈ 1300 cycles per output step, with one step per 48 input samples. Step 3 (parallel MACs) targets exactly this.

## Vivado notes
- `conv_block`, `dense_layer`, `argmax4`, `ecg_accelerator_top` and `ecg_axi_wrapper` have new ports. After replacing the files, use **Refresh Changed Modules** on the block design.
- The `tb_ecg_wrapper` testbench now uses proper AXI handshakes. The old one could lose samples if `tready` was low when it presented a sample.
