# TinyAI Reproducibility Report

- **Suite ID**: `suite_20261219_154934`
- **Generated At**: `2026-12-19T16:27:09Z`
- **Git Revision**: `unavailable`
- **Seeds (6)**: `[42, 101, 202, 303, 404, 505]`
- **Platform**: `Windows-11-10.0.26300-SP0`
- **CPU**: `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`

## Dataset Provenance Summary
- **credit_card_fraud**: source=`real_csv`, is_synthetic=`False`, rows=`100000`, features=`30`, split=`chronological_70_15_15`
- **census_income**: source=`real_csv`, is_synthetic=`False`, rows=`20000`, features=`14`, split=`stratified_70_15_15`
- **default_credit**: source=`real_csv`, is_synthetic=`False`, rows=`20000`, features=`23`, split=`stratified_70_15_15`
- **bank_marketing**: source=`real_csv`, is_synthetic=`False`, rows=`20000`, features=`15`, split=`stratified_70_15_15`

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
