# POMES

(PO)wer (MES)sungen: Power measurements in a system and using AI to predict
its state/behaviour or lifetime etc.

## Structure

- extern/onnx2c: app to convert onnx to c source code, to bind with rust
- extern/pompei: models training repo, only used to get models+onnx files
- firmware: cargo workspace with both feeder/DUT firmware

This repo contians git submodules, so always clone and init with `--recursive`
flag.

---

Deggendorf 2026.
