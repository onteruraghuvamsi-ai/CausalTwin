# CausalTwin — AI Performance Benchmark Report

**SNH’26 | AI Track | 01SNH-AI-01** (verify assigned project ID before submission)  
**Benchmark date:** 1 December 2026  
**Scope:** Local CPU-based evaluation with synthetic cloud infrastructure data.

## Executive summary

- All five measured AI execution stages completed successfully; their summed wall time was **53.902 seconds**.
- Highest observed sampled process-tree resident memory was **236.39 MiB** (causal discovery).
- All five API endpoint benchmark stages completed. The optimized intervention endpoint achieved **912.980 ms median** and **1,066.003 ms estimated P95** using precomputed candidate risk summaries.
- The training benchmark reported that original datasets and artifacts were preserved.
- Core inference does not use an external LLM, a vector database or dedicated GPU computation.

## Hardware and software

| Item | Reported configuration |
|---|---|
| Processor | Intel Core i7-1255U, 12th generation |
| Physical cores / logical processors | 10 / 12 |
| System-reported physical memory | 15.63 GiB |
| Graphics adapter | Intel UHD Graphics |
| Architecture | AMD64 |
| OS | Windows 11, build 26300 |
| Python | 3.13.9 |
| Node.js / npm | 24.4.1 / 11.4.2 |
| NumPy / Pandas / SciPy | 2.5.5 / 3.1.2 / 1.18.1 |
| Scikit-learn / Tigramite | 1.9.1 / 5.2.10.1 |
| Joblib / NetworkX / Matplotlib | 1.6.0 / 3.7 / 3.11.2 |
| FastAPI / Uvicorn / Pydantic | 0.165.0 / 0.55.0 / 2.14.4 |

GPU details were unavailable through `nvidia-smi`. Dedicated GPU memory and utilization were not measured. Library versions are reported by the local profiling script, not independently verified.

## AI configuration

| Item | Configuration |
|---|---|
| Data | Synthetic cloud infrastructure telemetry |
| Observational records | 20,000 |
| System events | 791 |
| Intervention records | 2,000 |
| Failure prediction | Random Forest |
| Causal discovery | PCMCI (Tigramite) |
| Structural model | Seven learned mechanisms |
| Experimental adaptation | Logistic Regression |
| Optimizer candidate search space | 178 configurations |
| Monte Carlo paths | 128 |
| Optimizer forecast horizon | 40 minutes |
| Runtime LLM tokens | Not applicable |
| Embeddings / vector DB / RAG | Not required by core runtime |

## AI stage execution and memory

| Stage | Status | Wall time (s) | Peak sampled process-tree RSS (MiB) |
|---|---|---:|---:|
| Failure prediction | Completed | 6.487 | 173.96 |
| Causal discovery | Completed | 16.524 | 236.39 |
| Causal refinement | Completed | 13.397 | 231.03 |
| Structural model | Completed | 4.606 | 160.89 |
| Model adaptation | Completed | 12.888 | 208.09 |
| Sum of stage times / highest sampled peak | | 53.902 | 236.39 |

Execution times include data loading, model fitting or discovery, evaluation and artifact generation as applicable. They are not isolated fitting times. The sum excludes overhead between stages. Memory is sampled process-tree RSS and may double-count shared pages; brief peaks may be missed. This is not a minimum hardware requirement. The stages were benchmarked using isolated workspaces; the integrity report returned `original_data_and_artifacts_preserved: true`.

## Local API latency

| Endpoint | Status | First measured request (ms) | Median repeated request (ms) | Estimated P95 (ms) |
|---|---|---:|---:|---:|
| `/api/health` | Completed | 3.715 | 5.070 | 12.593 |
| `/api/simulate` | Completed | 1452.234 | 880.190 | 1392.638 |
| `/api/optimize` | Completed | 943.771 | 912.980 | 1066.003 |
| `/api/validation/guard` | Completed | 892.222 | 1829.043 | 2796.011 |
| `/api/models/simulate` | Completed | 818.657 | 2762.784 | 3020.355 |

Benchmark protocol: one initial request followed by ten repeated requests per endpoint, using the local FastAPI service. P95 is an estimate based on a small sample. The first measured request is not necessarily a cold server start. Measurements cover local HTTP requests and responses, not browser rendering, public internet latency or concurrent load. The optimizer benchmark uses an already prepared risk cache; cache construction time and uncached first-search latency are not included. No measured before/after speedup ratio is available. Results are not a production SLA.

## Interpretation and limitations

CausalTwin demonstrates interactive causal intervention analysis on a laptop CPU. The optimizer preserves its configured simulation path count while reusing risk summaries for the fixed synthetic benchmark. The results do not establish accuracy or reliability for real production infrastructure, scalability under load, universal minimum-cost decisions, or production readiness of the adapted model. Model adaptation is experimental; human review remains required. Report the provenance and limitations of synthetic data and disclose substantial AI-assisted development in the submission.

## Reproduction evidence

Keep these original local reports with the project:

- `benchmarks/hardware_profile.json`
- `benchmarks/training_benchmark_verified.json`
- `benchmarks/api_latency_benchmark.json`
- `benchmarks/training_logs/` (review logs for private paths or credentials before publishing)

This consolidated document transcribes the terminal summaries supplied by the developer; raw reports and the full application were not independently rerun when preparing it.
