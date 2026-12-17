# TinyAI Reproducibility Report

- **Suite ID**: `suite_20261217_154831`
- **Generated At**: `2026-12-17T16:18:49Z`
- **Git Revision**: `8d83759ce4c33b5e28b8a3fa042f6da2dab459c1`
- **Seeds (10)**: `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`
- **Platform**: `Windows-11-10.0.26300-SP0`
- **CPU**: `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`

## Dataset Provenance Summary
- **credit_card_fraud**: source=`synthetic_benchmark`, is_synthetic=`True`, rows=`2500`, features=`30`, split=`chronological_70_15_15`
- **census_income**: source=`synthetic_benchmark`, is_synthetic=`True`, rows=`2500`, features=`10`, split=`stratified_70_15_15`
- **home_credit**: source=`synthetic_benchmark`, is_synthetic=`True`, rows=`2500`, features=`20`, split=`stratified_70_15_15`
- **bank_marketing**: source=`synthetic_benchmark`, is_synthetic=`True`, rows=`2500`, features=`16`, split=`chronological_70_15_15`

## Package Versions
```json
{
  "numpy": "2.4.4",
  "pandas": "3.0.6",
  "scipy": "1.18.1",
  "sklearn": "1.9.1",
  "torch": "2.15.0+cpu",
  "onnx": "1.23.2",
  "onnxruntime": "1.31.0",
  "lightgbm": "4.7.0",
  "xgboost": "3.4.1",
  "skl2onnx": "1.20.0",
  "psutil": "7.2.2"
}
```

## Reproduction Command
```bash
python scripts/generate_benchmarks.py --n-seeds 10 --n-samples 3000
```
