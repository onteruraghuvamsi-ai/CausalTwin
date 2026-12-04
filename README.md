# CausalTwin

**AI that discovers why a system is failing.**

A causal digital twin for cloud infrastructure failure analysis, counterfactual simulation and intervention decision support.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![React](https://img.shields.io/badge/UI-React-61DAFB)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)
![Data](https://img.shields.io/badge/Evaluation-Synthetic-orange)

**SpectoV National Hackathon SNH’26 · Artificial Intelligence Track · Problem 01SNH-AI-01**

[Cloud demo](https://causaltwin-gi8f.onrender.com) · [Performance report](benchmarks/CAUSALTWIN_PERFORMANCE_REPORT.md) · [Validation artifacts](artifacts/) · [Source repository](https://github.com/onteruraghuvamsi-ai/CausalTwin)

> **Demo access:** The hosted application uses HTTP Basic authentication. Username: `judge`. Request the password from the project team through the judging channel. Credentials are intentionally not included in this repository. The free hosting instance may have a cold-start delay. The local Docker Compose demo does not require authentication.
>
> **Research scope:** All experiments use synthetic infrastructure telemetry and controlled simulator reference outcomes. CausalTwin is a decision-support prototype, not an autonomous production remediation system.

## 1. Problem and proposed solution

Infrastructure monitoring can detect anomalies or forecast a failure without establishing which upstream factors contribute to the failure. Operators must then choose between actions such as reducing traffic, increasing capacity or investigating a database bottleneck, often without an estimate of downstream consequences.

CausalTwin combines temporal causal discovery, learned structural mechanisms and controlled intervention simulation to help an operator answer four questions:

- Which relationships may explain a failure, and how have they changed over time?
- What is the predicted failure risk if a specific upstream variable is changed?
- Which supported intervention meets a target risk at the lowest weighted cost encountered in the configured search?
- How reliable is that recommendation, and when should the system defer to human review?

The distinguishing feature is the integration of discovery, intervention forecasting, uncertainty-aware search, experimental adaptation and versioned validation in a single interactive workflow. Conventional predictive models remain useful baselines; association alone does not establish an intervention effect.

## 2. Quick demo

1. Open **Overview** to examine the saved incident and historical telemetry.
2. Open **Causal Network**, compare graph V0 with V4, and select a relationship using **Inspect**.
3. In **What-if Simulator**, apply **Traffic −25%** to the controlled incident.
4. In **AI Optimizer**, select a **40% risk target** and **10 percentage point safety margin**. Examine the suggested intervention, cost and simulated risk.
5. Use **Explainable AI** and **Scientific Analytics** to inspect the evidence and uncertainty.
6. Explore the reliability guard and drift results in **Adaptive Intelligence**. Use **Model Management** for experimental V0/V1 comparison and rollback to V0 afterward.

All interventions are virtual experiments; the application does not modify real cloud resources. Hosted replay and experimental model selection use shared in-memory state, so coordinate demonstrations with other users.

## 3. System architecture

```mermaid
flowchart TD
    D[Synthetic telemetry and events] --> P[Random Forest failure prediction]
    D --> C[PCMCI causal discovery and refinement]
    C --> G[Versioned temporal graphs]
    C --> S[Learned structural model V0]
    S --> I[Monte Carlo intervention simulator]
    I --> O[Cost-ordered intervention optimizer]
    I --> R[Scenario-calibrated reliability guard]
    O --> E[Evidence and explanation engine]
    G --> A[Historical replay and graph evolution]
    D --> M[Experimental mechanism drift study]
    M --> V[Candidate model V1 and validation gates]
    V --> B[Experimental model registry and rollback]
    P --> API[FastAPI]
    E --> API
    I --> API
    R --> API
    A --> API
    B --> API
    API --> UI[React dashboard]
```

The ordinary simulator and optimizer remain pinned to the original structural model V0. Graph evolution and experimental model adaptation are separate processes. A newly discovered graph version is not automatically activated as a trained structural model.

**Deployment:** local Docker Compose runs FastAPI and React/Nginx in separate containers. The cloud Dockerfile builds React and serves its static assets from the same FastAPI process, behind Render HTTPS.

## 4. Dashboard modules

| Module | Purpose |
|---|---|
| Overview | Saved incident risk, recommendation, resource telemetry and validation summary |
| Causal Network | Interactive directed temporal graph, filters, version selection and relationship evidence |
| What-if Simulator | Counterfactual-style model-based simulations for virtual interventions |
| AI Optimizer | Cost-ordered search for a feasible risk-reduction action |
| Explainable AI | Root-cause evidence, downstream effects and uncertainty information |
| Event Monitor | Historical infrastructure events and metrics |
| Adaptive Intelligence | Batch replay, reliability guard, drift experiment and baseline comparison |
| Model Management | Experimental model validation, version selection, simulation and rollback |
| Scientific Analytics | Predictive performance, graph recovery and intervention validation |

## 5. Data and AI approach

| Dataset | Contents |
|---|---|
| [`cloud_metrics.csv`](data/cloud_metrics.csv) | 20,000 synthetic time-series observations |
| [`system_events.csv`](data/system_events.csv) | 791 synthetic infrastructure events |
| [`intervention_trials.csv`](data/intervention_trials.csv) | 2,000 controlled intervention records |
| [`ground_truth.json`](data/ground_truth.json) | 13 reference causal edges for synthetic graph evaluation |

The simulator provides known reference mechanisms and controlled intervention outcomes for evaluating the learned models. No real customer telemetry is required for the prototype.

- **Failure prediction:** Random Forest classifier; evaluated on held-out synthetic observations.
- **Temporal causal discovery:** PCMCI using Tigramite, with graph refinement and stability evidence. Lagged conditional associations are not causal-effect estimates or causal probabilities.
- **Structural model:** seven learned mechanisms with lagged inputs, including gradient-boosted regression and logistic failure prediction. Four external inputs are request rate, CPU capacity, database capacity and network latency.
- **Intervention forecasting:** simulate changes to external inputs and propagate downstream effects through learned mechanisms using Monte Carlo paths. The standard benchmark uses 128 paths and a 40-minute forecast horizon.
- **Optimization:** enumerate a configured grid of 178 candidate configurations, filter unsupported input ranges, and evaluate candidates in weighted-cost order. Accept a candidate when its path-risk P90 plus the configured safety margin meets the target. This is not a guarantee of global optimality or a calibrated safety probability. The prepared risk cache reuses matching scenario simulations.
- **Reliability and adaptation:** scenario-specific empirical calibration and abstention; a separate injected mechanism-drift experiment and an experimental logistic-regression adaptation candidate, evaluated using independent synthetic seeds and gated model selection.

## 6. Measured results

### Predictive and causal discovery evaluation

| Metric | Result |
|---|---:|
| Random Forest held-out accuracy | 94.13% |
| Random Forest ROC-AUC | 0.9443 |
| Random Forest F1 | 0.8545 |
| Structural failure mechanism ROC-AUC | 0.9505 |
| Refined cross-variable graph precision | 50.00% |
| Refined cross-variable graph recall | 100.00% (13/13 reference edges) |
| Refined cross-variable graph F1 | 0.6667 |
| Historical graph evolution | 39 temporal links (V0) → 42 (V4) |

The 50% graph precision is important: recovering all reference edges did not eliminate false-positive links. Temporal-link totals include self-links; cross-variable precision and recall use a different evaluation count.

### Controlled incident intervention

| Quantity | Value |
|---|---:|
| Baseline predicted failure risk | 78.13% |
| Recommended action | Traffic −25% |
| Predicted risk after intervention | 27.24% |
| Predicted risk reduction | 50.89 percentage points |
| Path P90 risk | 28.91% |
| P90 + 10 pp heuristic safety margin | 38.91% |
| Configured risk target | 40.00% |
| Weighted intervention cost | 15 units |
| Mean intervention effect error (initial controlled benchmark) | 1.96 pp |

![Controlled intervention validation](artifacts/intervention_validation.png)

The recommendation is a model estimate for a fixed synthetic scenario, not a measured reduction in a real infrastructure incident. The separately calibrated reliability guard does not approve every action on the optimizer grid, including the uncalibrated −25% traffic action.

### Extended scientific validation

| Experiment | Reported result |
|---|---|
| Six incident types, three independent seeds | 108 scenario evaluations; mean intervention-effect error 2.78 pp, including controls |
| Operational actions vs. traditional ML forecast baseline | 3.48 pp vs. 14.25 pp mean effect error; approximately 75.6% lower in this synthetic comparison |
| Separate reliability-guard test | 72 action tests; false-safe acceptances 2 → 0; acceptance coverage 25% |
| Injected mechanism drift | Detected in 4/4 modified test runs; no alarms in 4 matched stable runs; mean detection delay 561.5 minutes |
| Adapted model full rollout under injected drift | 96 operational action evaluations per model; mean effect error 12.487 → 0.596 pp (95.23% lower) |
| Full-rollout false-safe mean predictions | 12 → 0 in the evaluated drift cases |

![Full rollout adaptation comparison](artifacts/full_rollout_comparison.png)

The adaptation test involved a specified injected mechanism change, not arbitrary real-world drift. Only 35/96 operational actions passed the training-range support check in the full-rollout experiment. V1 stable-regime performance and V1 reliability margins remain unvalidated. The compound traffic/database bottleneck was a weakness of the original model in extended validation. Zero observed false-safe cases in a small test set does not establish zero future risk.

Evidence: [prediction metrics](artifacts/model_metrics.json), [graph refinement](artifacts/refinement_metrics.json), [optimization results](artifacts/optimization_results.json), [extended validation](artifacts/advanced_validation_metrics.json), [baseline comparison](artifacts/baseline_comparison_metrics.json), [reliability](artifacts/reliability_metrics.json), [drift](artifacts/mechanism_drift_metrics.json), [full rollout](artifacts/full_rollout_metrics.json).

## 7. Performance and reproducibility

Benchmarked on an Intel Core i7-1255U laptop with 10 cores / 12 logical processors, 15.63 GiB system-reported RAM, Windows 11, Python 3.13.9 and Node.js 24.4.1. No dedicated GPU or external LLM is required for core runtime inference.

Five isolated AI execution stages totaled **53.902 seconds** of measured wall time (including applicable loading, fitting/discovery, evaluation and artifact generation). Highest sampled process-tree RSS was **236.39 MiB**; this is not a minimum memory requirement.

| Operation | Windows median | Local Docker median | Local Docker P95 |
|---|---:|---:|---:|
| Health | 5.07 ms | 14.14 ms | 19.02 ms |
| What-if | 880.19 ms | 1,410.83 ms | 1,546.61 ms |
| Optimizer | 912.98 ms | 1,538.75 ms | 2,198.19 ms |
| Reliability guard | 1,829.04 ms | 1,389.25 ms | 1,489.87 ms |
| Model simulation | 2,762.78 ms | 835.61 ms | 905.81 ms |

- Local Docker API integration tests: **12/12 passed**; repeated-request benchmark: **55/55 successful**.
- One cached Docker optimizer search: **41 cache hits, 0 new simulations, 173.56 ms search duration**. This is not end-to-end HTTP latency.
- Sampled local Compose memory: **202.1 MiB backend + 12.12 MiB frontend** (not peak usage).
- Original structural model SHA-256 matched between host and container: `1c9fa494466542ab295a776264090e243f29716615d44722361044934144ab58`.

Benchmarks used one initial request and ten repeated requests per endpoint; P95 is estimated from a small sample. Local HTTP results are not cloud latency or throughput guarantees. Public endpoint authentication and health were checked with local containers stopped; cloud AI operation latency, peak memory and concurrent load have not been comprehensively measured.

See the [benchmark report](benchmarks/CAUSALTWIN_PERFORMANCE_REPORT.md), [Windows results](benchmarks/api_latency_benchmark.json), [Docker results](benchmarks/docker_latency_benchmark.json) and [AI stage benchmark](benchmarks/training_benchmark_verified.json).

## 8. Technology stack

| Layer | Technologies |
|---|---|
| AI and statistics | Python, NumPy, Pandas, SciPy, scikit-learn, Tigramite, Joblib |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | React, Vite, Axios, React Flow, Recharts, Lucide |
| Visualization and analysis | Matplotlib, NetworkX |
| Packaging and hosting | Docker, Docker Compose, Nginx, Render |
| Version control | Git and GitHub |

## 9. Run locally

Clone the repository (GitHub access is required while it is private):

```bash
git clone https://github.com/onteruraghuvamsi-ai/CausalTwin.git
cd CausalTwin
```

### Recommended: Docker Compose

Install Docker with Compose support and run from the repository root:

```bash
docker compose up -d --build
docker compose ps
```

- Dashboard: <http://127.0.0.1:8081>
- Direct backend health: <http://127.0.0.1:8001/api/health>
- Proxied health: <http://127.0.0.1:8081/api/health>

To stop: `docker compose stop`. To remove containers and the Compose network: `docker compose down`.

### Alternative: Windows development environment

Backend terminal (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Frontend terminal (from the repository root):

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open <http://127.0.0.1:5173>. The default API URL is `http://127.0.0.1:8000`; override it with `VITE_API_BASE_URL` if necessary.

### Single-container cloud configuration

```powershell
docker build -f Dockerfile.cloud -t causaltwin-cloud:v1 .
$env:CAUSALTWIN_DEMO_PASSWORD = [guid]::NewGuid().ToString('N')
Set-Clipboard -Value $env:CAUSALTWIN_DEMO_PASSWORD
docker run -d --name causaltwin-cloud-test -p 127.0.0.1:8090:10000 -e PORT=10000 -e CAUSALTWIN_DEMO_PASSWORD causaltwin-cloud:v1
```

Open <http://127.0.0.1:8090> using username `judge` and the generated password. For hosted deployment, configure `CAUSALTWIN_DEMO_PASSWORD` as a secret environment variable and `/api/health` as the health check. Never publish the password, and use HTTPS for remote access.

The repository contains prepared synthetic data and trained artifacts. Retraining is not needed to launch the demo. Use only trusted model files; pickle/Joblib deserialization is unsafe for untrusted files.

## 10. API and tests

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Engine status |
| GET | `/api/dashboard` | Saved dashboard results |
| GET | `/api/telemetry?limit=120` | Historical telemetry |
| GET | `/api/graph/{version}` | Versioned temporal graph |
| POST | `/api/simulate` | Intervention simulation |
| POST | `/api/optimize` | Intervention search |
| POST | `/api/validation/guard` | Calibrated reliability guard |
| GET | `/api/replay/status` | Replay status |
| POST | `/api/replay/advance` | Advance historical replay |
| GET | `/api/models/status` | Experimental model registry |
| POST | `/api/models/simulate` | Selected-model experiment |
| POST | `/api/models/rollback` | Restore V0 selection |

Interactive OpenAPI documentation is available at `/docs` on the backend (authentication required for the hosted application).

With the corresponding local service running, execute **one** of these suites from the repository root:

```bash
# Development backend on port 8000
python -m unittest discover -s tests -p "test_api.py" -v

# Docker Compose frontend proxy on port 8081
python -m unittest discover -s tests -p "test_api_docker.py" -v
```

Tests exercise experimental shared state and may reset model selection; run against a local instance, not a judge's live session. The host-side test suite checks local artifacts, while the container SHA-256 check separately verifies the packaged original model.

## 11. Repository layout

```text
CausalTwin/
├── backend/              # AI engines, FastAPI routes, model registry
├── frontend/             # React UI, Nginx config and frontend Dockerfile
├── data/                 # Synthetic telemetry, events and reference edges
├── artifacts/            # Trained models, graphs, cache and validation evidence
├── benchmarks/           # Reproducible benchmark scripts and reports
├── tests/                # Local and Docker API integration suites
├── Dockerfile.cloud      # Combined frontend/backend image
├── Dockerfile.cloud.dockerignore
├── docker-compose.yml    # Local multi-container deployment
├── requirements.txt      # Pinned Python dependencies
└── README.md
```

## 12. Limitations and responsible AI

- Synthetic validation is not evidence of production reliability; external validity and real-world causal assumptions require further testing.
- Discovered causal links can be spurious or affected by unmeasured confounding. Conditional strength is not causal certainty.
- Model forecasts can be wrong outside the training domain; reliability calibration covers specific incident/action combinations and can abstain. The optimizer's heuristic margin is distinct from that guard.
- Graph discovery, experimental adaptation and operational model activation are deliberately separated. V1 is experimental, and rollback restores selection rather than guaranteeing safety.
- The optimizer searches a finite configured grid and uses scenario-specific cost units, not actual monetary prices or a universal optimum.
- The cloud demo uses shared-state Basic authentication, one worker, POST rate limiting and computational concurrency protection. Rate-limit and concurrency behavior under load remain to be validated. This is not production-grade multi-tenant security. Free-instance cold starts and resource limits apply.
- All recommendations are simulated; a human operator must review any real-world action.

Future work: validate against appropriately authorized real telemetry, improve compound-incident modeling and graph precision, recalibrate reliability after adaptation, and evaluate throughput, isolation and security under realistic loads.

## 13. AI assistance and third-party software

ChatGPT was used substantially during development for design discussion, code drafting and refinement, debugging, testing guidance, documentation and deployment guidance. The project team executed the reported experiments and deployment commands and is responsible for reviewing the resulting code and evidence.

Core runtime inference uses the trained statistical and machine-learning models described above; it does not call ChatGPT or another external LLM. Runtime LLM tokens, LLM fine-tuning, embeddings, vector search and RAG are not applicable. Experimental statistical-model adaptation is a separate process.

The implementation uses open-source third-party libraries listed in `requirements.txt` and `frontend/package.json`; their respective licenses apply. No blanket license for the project's own source is asserted here.

## 14. Project status

Hackathon research prototype — December 2026. Local Docker and password-protected Render deployment are operational at the tested endpoint level. Published scientific figures are from the recorded synthetic experiments. See the linked artifacts for detailed evidence and limitations.

## 15. Application Screenshots

### Platform Overview
![Overview](docs/screenshots/01-overview.png)

### Interactive Causal Network
![Causal Network](docs/screenshots/02-causal-network.png)

### What-if Intervention Simulator
![What-if Simulator](docs/screenshots/03-what-if-simulator.png)

### AI Intervention Optimizer
![AI Optimizer](docs/screenshots/04-ai-optimizer.png)

### Explainable AI
![Explainable AI](docs/screenshots/05-explainable-ai.png)

### Event Monitoring and Graph Evolution
![Event Monitor](docs/screenshots/06-event-monitor.png)

### Adaptive Intelligence
![Adaptive Intelligence](docs/screenshots/07-adaptive-intelligence.png)

### Model Management and Validation
![Model Management](docs/screenshots/08-model-management.png)

### Scientific Analytics
![Scientific Analytics](docs/screenshots/09-scientific-analytics.png)


## 16. Detailed System Architecture

For the complete system architecture, causal AI pipeline,
intervention optimization workflow and experimental model
adaptation lifecycle, see:

[System Architecture Documentation](docs/architecture/SYSTEM_ARCHITECTURE.md)


## 17. AI and Third-Party Technology Disclosure

CausalTwin was developed with OpenAI ChatGPT assistance
for architecture planning, implementation, debugging,
testing and documentation.

The deployed application uses statistical machine learning
and causal inference rather than runtime LLM APIs.

For complete information about AI assistance, model details,
synthetic datasets, training benchmarks, third-party
technologies and scientific limitations, refer to:

[AI and Technology Disclosure](docs/AI_DISCLOSURE.md)


---

## AI Track - Technical Specifications and Benchmarks

**Problem Statement:** 01SNH-AI-01

**Project:** CausalTwin - AI That Discovers Why a System Is Failing

### AI Models and Frameworks

| Component | Model / Method |
|---|---|
| Failure Prediction | Random Forest Classifier |
| Causal Discovery | PCMCI |
| Causal Refinement | Temporal Graph Stability Analysis |
| System Modelling | Structural Causal Model |
| Intervention Simulation | Monte Carlo Simulation |
| Intervention Optimization | Cost-Constrained Candidate Search |
| Model Adaptation | Logistic Regression |

Model Provider: Locally trained models using open-source Python
machine learning and causal inference libraries.

No external LLM API is required during runtime.

### Datasets

| Dataset | Records |
|---|---:|
| Synthetic Infrastructure Metrics | 20,000 |
| System Events | 791 |
| Controlled Intervention Records | 2,000 |
| Reference Causal Edges | 13 |
| Model Adaptation Observations | 5,500 |

All datasets are generated through controlled synthetic experiments.

### Training and Execution Time

| Training Stage | Execution Time |
|---|---:|
| Random Forest | 6.487 seconds |
| PCMCI Causal Discovery | 16.524 seconds |
| Causal Refinement | 13.397 seconds |
| Structural Causal Model | 4.606 seconds |
| Model Adaptation | 12.888 seconds |
| Total Benchmarked Stage Time | 53.902 seconds |

These measurements include data loading, training or discovery,
evaluation and artifact generation.

### Fine-Tuning and Model Adaptation

LLM fine-tuning: Not applicable.

CausalTwin implements experimental failure mechanism adaptation
using 5,500 post-drift training observations.

Under controlled synthetic drift conditions, the adapted model
reduced mean intervention-effect error from 12.49 percentage
points to 0.60 percentage points, an improvement of 95.23%.

Production activation remains disabled pending further validation.

### Token Usage

| Representative Scenario | Input Tokens | Output Tokens |
|---|---:|---:|
| What-if Simulation | 0 | 0 |
| Optimal Intervention Recommendation | 0 | 0 |
| Reliability Guard Evaluation | 0 | 0 |

No LLM token consumption or external inference API calls
are required during application runtime.

### End-to-End HTTP API Latency

Measured locally using Docker and the frontend reverse proxy.

| Operation | Median | P95 |
|---|---:|---:|
| Health Check | 14.143 ms | 19.024 ms |
| What-if Simulation | 1410.826 ms | 1546.607 ms |
| AI Optimizer | 1538.754 ms | 2198.192 ms |
| Reliability Guard | 1389.253 ms | 1489.872 ms |
| Model Simulation | 835.611 ms | 905.806 ms |

Total benchmark requests: 55
Successful requests: 55
Integration tests passed: 12/12

These are HTTP API latency measurements, not full browser
rendering latency or cloud deployment latency.

### Hardware and Memory

| Specification | Details |
|---|---|
| Processor | Intel Core i7-1255U |
| CPU Cores | 10 |
| Logical Processors | 12 |
| System RAM | 15.63 GiB |
| GPU | Integrated Intel Graphics |
| GPU Acceleration | Not Used |
| Dedicated VRAM Requirement | Not Applicable |
| Highest Sampled Training Memory | 236.39 MiB |
| Docker Idle Memory | 214.22 MiB |

CausalTwin uses CPU-based training and inference.

### Embeddings, Vector Databases and RAG

- Embedding Models: Not Applicable
- Vector Database: Not Applicable
- Retrieval-Augmented Generation: Not Applicable
- LLM Agent Framework: Not Applicable
- Multimodal Pipeline: Not Applicable

CausalTwin instead implements a custom causal intelligence
pipeline integrating failure prediction, temporal causal
discovery, structural modelling, intervention simulation,
optimization, explainability and model adaptation.

### AI Development Disclosure

ChatGPT was used to assist with software development,
debugging, documentation and implementation guidance.

The runtime intelligence is implemented using statistical
machine learning and causal inference algorithms.

### Benchmark Evidence

Detailed reproducible performance measurements are available
in the benchmarks directory.

See:
benchmarks/CAUSALTWIN_PERFORMANCE_REPORT.md

### Validation Limitations

All reported model performance and intervention results
are based on synthetic infrastructure experiments.
Further real-world validation is required before production use.
