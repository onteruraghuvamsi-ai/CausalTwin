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


---

## SpectoV AI Track - Supplementary Technical Details

### Model and Provider

| AI Component | Model / Algorithm | Provider / Framework |
|---|---|---|
| Failure Prediction | Random Forest | Scikit-learn |
| Causal Discovery | PCMCI | Tigramite |
| Causal Refinement | Temporal Stability Analysis | Custom Python |
| Structural Causal Model | Learned Structural Mechanisms | Custom Python / ML |
| Intervention Simulation | Monte Carlo Simulation | Custom Python / NumPy |
| Intervention Optimization | Cost-Constrained Candidate Search | Custom Python |
| Model Adaptation | Logistic Regression | Scikit-learn |

All core models execute locally or on the deployed application
server without external LLM inference services.

### Fine-Tuning and Adaptive Intelligence

LLM fine-tuning is not applicable to CausalTwin.

Experimental model adaptation uses 5,500 post-drift
training observations.

Full-rollout synthetic validation:

| Metric | Original V0 | Adapted V1 |
|---|---:|---:|
| Mean Intervention-Effect Error | 12.487 pp | 0.596 pp |
| Mean Risk Prediction Error | 20.407 pp | 0.602 pp |
| False-Safe Predictions | 12 | 0 |

The adapted model achieved a 95.23% reduction in mean
intervention-effect error under controlled synthetic drift.

Production activation remains disabled pending additional
validation and reliability calibration.

### Representative Runtime Token Usage

| Scenario | Input Tokens | Output Tokens |
|---|---:|---:|
| What-if Intervention Simulation | 0 | 0 |
| Optimal Intervention Recommendation | 0 | 0 |
| Reliability Guard Evaluation | 0 | 0 |

LLM token accounting is not applicable because no external
LLM inference calls are made during application runtime.

### Docker HTTP API Latency

Measured locally through the Dockerized frontend reverse proxy.

| Operation | Median (ms) | Estimated P95 (ms) |
|---|---:|---:|
| Health Check | 14.143 | 19.024 |
| What-if Simulation | 1410.826 | 1546.607 |
| AI Optimizer | 1538.754 | 2198.192 |
| Reliability Guard | 1389.253 | 1489.872 |
| Model Simulation | 835.611 | 905.806 |

Successful benchmark requests: 55/55.
Docker integration tests passed: 12/12.

These measurements represent local HTTP API response latency,
not complete browser rendering or public cloud latency.

### Container Memory

| Container | Observed Idle Memory |
|---|---:|
| Backend | 202.10 MiB |
| Frontend | 12.12 MiB |
| Combined | 214.22 MiB |

These are sampled idle memory measurements, not peak memory
or minimum system requirements.

### Embedding, RAG, Agent and Multimodal Details

- Embedding models: Not applicable.
- Vector databases: Not applicable.
- RAG pipeline: Not applicable.
- LLM agent framework: Not applicable.
- Multimodal pipeline: Not applicable.
- External LLM inference API: Not required.

CausalTwin instead uses a custom causal intelligence pipeline:

Infrastructure Telemetry
-> Failure Prediction
-> Temporal Causal Discovery
-> Structural Causal Modelling
-> Monte Carlo Intervention Simulation
-> Cost-Constrained Optimization
-> Explainable Recommendations

Adaptive capabilities include historical replay, graph updates,
experimental mechanism drift detection, model version management
and rollback.

### Additional Benchmark Evidence

- benchmarks/docker_latency_benchmark.json
- benchmarks/hardware_profile.json
- benchmarks/training_benchmark_verified.json
- benchmarks/api_latency_benchmark.json

### Scientific Limitations and AI Disclosure

All reported intervention and adaptation results are based
on controlled synthetic infrastructure experiments.

Only 35 of 96 operational intervention evaluations in the
full-rollout adaptation experiment were within the assessed
training-range support.

Further real-world validation is required before production use.

ChatGPT assisted with development, debugging, documentation
and implementation guidance. The runtime AI uses statistical
machine learning and causal inference rather than an LLM.

