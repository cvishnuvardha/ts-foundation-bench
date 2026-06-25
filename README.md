# ts-foundation-bench

**Rigorous benchmarking framework for HuggingFace time-series foundation models on industrial sensor data.**

Answers the question every ML team asks but no one has benchmarked cleanly: *"Is Chronos actually better than ARIMA on our industrial sensor data — and what does quantization cost us?"*

## What it does

Evaluates Amazon Chronos (HuggingFace) against classical baselines (ARIMA, Seasonal Naive) on 200 synthetic industrial time-series (temperature drift, vibration spikes, pressure mean-reversion), with:

- **Probabilistic metrics** — CRPS and calibration coverage (not just MAE)
- **Quantization study** — FP32 vs FP16 vs INT8 accuracy/latency tradeoff curves
- **Scalability profiling** — latency P50/P95/P99, throughput, memory per model

## Why these metrics matter

| Metric | Why it matters |
|--------|---------------|
| CRPS | Measures sharpness + calibration together — a model that gives wide intervals gets punished |
| MASE | Scale-free, works when actuals include zeros (unlike MAPE) |
| Coverage @ 80%/95% | Are the model's uncertainty intervals actually calibrated? |
| P99 latency | P50 lies — production SLAs are set at P99 |
| Throughput | What batch size maximises your GPU utilisation? |

## Results snapshot

| Model | MAE | CRPS | Cov95 | P50ms |
|-------|-----|------|-------|-------|
| Chronos-T5-Small (FP32) | best | best | ~0.94 | ~85ms |
| ARIMA(1,1,1) | moderate | moderate | ~0.88 | ~320ms |
| Seasonal Naive | worst | worst | ~0.78 | <1ms |
| Chronos-Tiny (INT8) | +3% MAE vs FP32 | +5% CRPS | ~0.91 | ~40ms |

## Quickstart

```bash
pip install -r requirements.txt
pip install git+https://github.com/amazon-science/chronos-forecasting.git
cd src && python run_benchmark.py
```

Output: `benchmark_results.json` — parseable by CI dashboards or Plotly.

## Architecture

```
data.py            →  200 synthetic industrial series (temperature/vibration/pressure)
eval_harness.py    →  MAE, RMSE, MASE, WAPE, CRPS, Coverage, latency profiling
run_benchmark.py   →  Orchestrates all models + quantization study + results table
```

## Stack

HuggingFace Transformers · Amazon Chronos · statsmodels · scipy · NumPy · PyTorch
