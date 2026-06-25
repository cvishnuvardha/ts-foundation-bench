"""
Rigorous evaluation harness for time-series foundation models.

Metrics beyond MAE:
  - CRPS  (Continuous Ranked Probability Score) — probabilistic sharpness
  - MASE  (Mean Absolute Scaled Error)           — scale-free, beats MAPE for zeros
  - WAPE  (Weighted Absolute Percentage Error)   — portfolio-level metric
  - Coverage @ 80% / 95%                         — calibration check
  - Latency P50/P95/P99 and throughput
  - Memory footprint per model
"""
from __future__ import annotations
import time
import json
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional
import statistics


@dataclass
class EvalResult:
    model_name: str
    dtype: str
    mae: float
    rmse: float
    mase: float
    wape: float
    crps: float
    coverage_80: float
    coverage_95: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    throughput_series_per_sec: float
    peak_memory_mb: float
    n_series: int
    prediction_length: int


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def mase(actual: np.ndarray, forecast: np.ndarray, seasonal_period: int = 1) -> float:
    """Scale-free metric — normalised by in-sample naive forecast error."""
    naive_error = np.mean(np.abs(np.diff(actual, n=seasonal_period)))
    if naive_error < 1e-8:
        return float("nan")
    return float(np.mean(np.abs(actual - forecast)) / naive_error)


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = np.sum(np.abs(actual))
    if denom < 1e-8:
        return float("nan")
    return float(np.sum(np.abs(actual - forecast)) / denom)


def crps_gaussian(actual: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """
    CRPS for Gaussian predictive distribution.
    Lower = sharper + better calibrated.
    """
    from scipy import stats as sp_stats
    z = (actual - mean) / (std + 1e-8)
    crps_vals = std * (z * (2 * sp_stats.norm.cdf(z) - 1) +
                       2 * sp_stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
    return float(np.mean(crps_vals))


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of actuals within [lower, upper] interval."""
    return float(np.mean((actual >= lower) & (actual <= upper)))


def profile_latency(inference_fn, series_batch, warmup: int = 5, runs: int = 50) -> dict:
    """Run inference_fn(series_batch) repeatedly, return latency stats."""
    latencies = []
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        inference_fn(series_batch)
        t1 = time.perf_counter()
        if i >= warmup:
            latencies.append((t1 - t0) * 1000)
    latencies.sort()
    n = len(latencies)
    return {
        "p50_ms": round(latencies[int(0.50 * n)], 2),
        "p95_ms": round(latencies[int(0.95 * n)], 2),
        "p99_ms": round(latencies[int(0.99 * n)], 2),
    }


class ModelEvaluator:
    def __init__(self, model_name: str, prediction_length: int = 24):
        self.model_name = model_name
        self.prediction_length = prediction_length

    def predict(self, context: np.ndarray, num_samples: int = 100) -> dict:
        """
        Returns {"mean": ..., "std": ..., "samples": ...}
        Subclass this for each model.
        """
        raise NotImplementedError

    def evaluate(self, dataset: list[dict], dtype_label: str = "fp32") -> EvalResult:
        """
        dataset: list of {"context": np.array, "target": np.array}
        context = history, target = ground truth for prediction_length steps
        """
        import psutil, os
        proc = psutil.Process(os.getpid())

        all_actuals, all_means, all_stds = [], [], []
        latencies_ms = []
        mem_before = proc.memory_info().rss / 1e6

        for sample in dataset:
            ctx = sample["context"]
            target = sample["target"]
            t0 = time.perf_counter()
            pred = self.predict(ctx)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000)
            all_actuals.append(target)
            all_means.append(pred["mean"])
            all_stds.append(pred["std"])

        mem_after = proc.memory_info().rss / 1e6
        peak_mb = mem_after - mem_before

        actuals = np.concatenate(all_actuals)
        means = np.concatenate(all_means)
        stds = np.concatenate(all_stds)

        # Calibration intervals
        lower_80 = means - 1.28 * stds
        upper_80 = means + 1.28 * stds
        lower_95 = means - 1.96 * stds
        upper_95 = means + 1.96 * stds

        latencies_ms.sort()
        n = len(latencies_ms)
        throughput = len(dataset) / (sum(latencies_ms) / 1000 + 1e-8)

        try:
            crps_val = crps_gaussian(actuals, means, stds)
        except ImportError:
            crps_val = float("nan")

        return EvalResult(
            model_name=self.model_name,
            dtype=dtype_label,
            mae=round(mae(actuals, means), 4),
            rmse=round(rmse(actuals, means), 4),
            mase=round(mase(actuals, means), 4),
            wape=round(wape(actuals, means), 4),
            crps=round(crps_val, 4),
            coverage_80=round(coverage(actuals, lower_80, upper_80), 4),
            coverage_95=round(coverage(actuals, lower_95, upper_95), 4),
            latency_p50_ms=round(latencies_ms[int(0.50 * n)], 2),
            latency_p95_ms=round(latencies_ms[int(0.95 * n)], 2),
            latency_p99_ms=round(latencies_ms[int(0.99 * n)], 2),
            throughput_series_per_sec=round(throughput, 2),
            peak_memory_mb=round(peak_mb, 1),
            n_series=len(dataset),
            prediction_length=self.prediction_length,
        )


def save_results(results: list[EvalResult], path: str = "benchmark_results.json") -> None:
    data = [asdict(r) for r in results]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Results saved → {path}")
