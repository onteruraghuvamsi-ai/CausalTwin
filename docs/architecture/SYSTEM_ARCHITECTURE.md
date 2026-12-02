# CausalTwin — System Architecture

**SpectoV National Hackathon · AI Track · 01SNH-AI-01**

CausalTwin is a causal digital twin research prototype for understanding and mitigating synthetic cloud infrastructure failures. The architecture separates observational discovery, structural intervention prediction, reliability evaluation and experimental model selection. It does not execute changes on real infrastructure.

## 1. Application and deployment architecture

```mermaid
flowchart TB
    U[Authorized demo visitor] -->|HTTPS and Basic authentication| R[Render web service]
    subgraph Cloud[Single cloud Docker container]
        R --> A[FastAPI cloud entry point]
        A -->|Static HTML CSS JS| UI[React dashboard]
        UI -->|Same-origin API requests| A
        A --> G[Authentication and POST request safeguards]
        G --> API[FastAPI application routes]
        A -->|Public health check| H[Health endpoint]
        API --> D[Dashboard and telemetry]
        API --> C[Causal graph explorer]
        API --> S[Structural simulation]
        API --> O[Intervention optimizer]
        API --> E[Explanation engine]
        API --> M[Replay and experimental model registry]
        API --> V[Scientific validation and reliability guard]
        D --> DATA[(Synthetic data and saved evidence)]
        C --> DATA
        M --> DATA
        V --> DATA
        S --> B[(Original structural model V0)]
        O --> B
        O --> K[(Precomputed risk cache)]
        E --> B
        M --> P[(Experimental candidate V1)]
    end
```

The cloud image is built from `Dockerfile.cloud`, using Node to compile the frontend and Python to run FastAPI. The frontend is served by the same application origin. The cloud entry point is `backend/cloud_main.py`. Local Docker Compose instead runs Nginx and FastAPI as separate containers with an internal Docker network. The local frontend is published on port 8081 and the backend on port 8001.

Cloud demo: https://causaltwin-gi8f.onrender.com (credentials supplied privately). Repository: https://github.com/onteruraghuvamsi-ai/CausalTwin.

## 2. Causal intelligence and training pipeline

```mermaid
flowchart TD
    A[Synthetic infrastructure simulator] --> B[20,000 telemetry observations]
    A --> C[791 system events]
    A --> D[2,000 intervention trial records]
    A --> T[13 reference cross-variable edges]
    B --> F[Random Forest failure predictor]
    B --> P[PCMCI temporal discovery]
    P --> Q[Graph refinement and stability analysis]
    T -.->|Reference evaluation only| Q
    Q --> V[Original graph V0: 39 temporal links]
    V --> S[Learn seven structural mechanisms]
    B --> S
    S --> M[Saved structural model V0]
    C --> R[Historical event and telemetry replay]
    B --> R
    V --> R
    R --> W[Versioned graph updates V1 to V4]
    W --> X[Graph V4: 42 temporal links]
    X --> Y[Model alignment review]
    M --> I[What-if and optimization engine]
    D --> J[Controlled intervention evaluation]
    I --> J
    F --> K[Held-out failure prediction evaluation]
```

**Training and evaluation distinction:** The Random Forest predicts failure from observations. PCMCI estimates lagged conditional associations under causal discovery assumptions; it does not independently prove intervention effects. The structural model learns conditional mechanisms and supports simulated interventions. Reference edges and simulator outcomes provide synthetic evaluation evidence. Graph versions represent discovered relationships, not versions of trained prediction models.

Recorded synthetic evidence: held-out failure classification accuracy 94.13%; refined cross-variable graph precision 50%, recall 100% (13 of 13 reference edges recovered); original graph V0 has 39 temporal edges, latest saved graph V4 has 42. Ordinary simulations remain on the original structural model even when newer graphs require review.

## 3. What-if simulation and minimum-cost intervention workflow

```mermaid
flowchart TD
    U[User intervention or target risk] --> D[Load demo context and original model V0]
    D --> B[Estimate baseline failure risk]
    B --> W{Requested operation}
    W -->|What-if| I[Apply specified intervention to model inputs]
    W -->|Optimize| K[Generate configured candidate grid]
    K --> C[Order candidates by weighted cost]
    C --> T{Training-range support?}
    T -->|No| R[Reject unsupported candidate]
    R --> N{More candidates?}
    T -->|Yes| H{Valid cached risk summary?}
    H -->|Yes| S[Reuse matching risk summary]
    H -->|No| P[Run structural Monte Carlo forecast]
    I --> P
    P --> S
    S --> W2{Optimization request?}
    W2 -->|No| E[Report estimated intervention outcome]
    W2 -->|Yes| F{P90 risk plus margin within target?}
    F -->|No| N
    N -->|Yes| T
    N -->|No| X[No feasible recommendation found]
    F -->|Yes| A[Return lowest-cost feasible candidate encountered]
    A --> E
    E --> L[Downstream effects and evidence-based explanation]
    X --> J[Human review]
```

Default optimization configuration: 178 candidate combinations, at most two simultaneous actions, 5% increments, 128 Monte Carlo paths and a 40-minute forecast horizon. The configured weighted cost per 5% increment is 3 for traffic reduction, 1 for CPU capacity increase and 2 for database capacity increase. The default target is 40% risk with a 10 percentage-point safety margin. The optimizer accepts a supported candidate when its estimated path P90 plus the margin is at or below the target. The cache stores risk summaries for matching model/context configurations; it does not replace the learned structural model.

In the saved default benchmark, a 25% traffic reduction lowers estimated mean risk from 78.13% to 27.24% (50.89 percentage points). Its P90 is 28.91%, conservative estimate 38.91%, and weighted cost 15. This is a synthetic model estimate, not a guaranteed production improvement. The separate Reliability Guard evaluates calibrated actions and can reject unsupported or uncalibrated requests; its empirical margins must not be confused with the optimizer's chosen 10-point margin.

## 4. Experimental adaptation and model governance

```mermaid
flowchart TD
    A[Original structural model V0] --> D[Controlled mechanism-drift experiment]
    D --> E[Drift scores and calibrated detection threshold]
    E --> H[Injected database-related failure mechanism hypothesis]
    H --> T[Train experimental candidate V1]
    T --> V[Independent predictive validation and audit]
    V --> G{Validation gates pass?}
    G -->|No| R[Retain original model]
    G -->|Yes| S[Conditional shadow intervention evaluation]
    S --> F[Independent full-rollout evaluation]
    F --> P{Required gates and model fingerprints verified?}
    P -->|No| R
    P -->|Yes| M[Experimental model registry]
    M --> C[Authorized V0 or V1 selection]
    C --> X[Experimental simulation]
    C --> B[Rollback selection to V0]
    A --> O[Ordinary simulations and optimization remain V0]
```

The drift and adaptation experiments are controlled synthetic evaluations, not an autonomous production retraining loop. V1 was tested for an injected change in the failure mechanism. Independent full-rollout validation found a 95.23% relative decrease in mean intervention-effect error (12.487 to 0.596 percentage points) and 12 to 0 observed false-safe mean predictions in the tested action set. Only 35 of 96 operational action tests passed the training-range support check (36.46%). Stable-regime V1 performance and V1 reliability margins remain unvalidated. The registry allows experimental selection and rollback; production activation is disabled. Graph replay and drift experiments should not be presented as one fully automated live deployment pipeline.

## 5. Component map

| Layer | Components |
|---|---|
| Interface | React, Vite, Recharts, React Flow; nine dashboard modules |
| Service | FastAPI, Uvicorn, Python 3.13.9 |
| Discovery | `causal_discovery.py`, `causal_refinement.py`, `dynamic_causal_engine.py` |
| Prediction | `failure_predictor.py`, `structural_model.py` |
| Intervention | `intervention_engine.py`, `intervention_optimizer.py`, `explanation_engine.py` |
| Adaptation and evidence | `advanced_validation.py`, `baseline_comparison.py`, `reliability_engine.py`, `mechanism_drift.py`, `model_adaptation.py`, `shadow_validation.py`, `full_rollout_validation.py` |
| Runtime experimentation | `streaming_engine.py`, `validation_api.py`, `model_registry.py` |
| Data and model storage | Local CSV, JSON and joblib/pickle artifacts; no external database required for the demo |
| Deployment | Docker Compose locally; combined Docker image on Render |

## 6. Deployment and operational boundaries

- Password-protected demo access, except the public health endpoint; credentials are supplied via environment variables and must not be committed.
- Cloud middleware is configured for a single worker, one concurrent computational POST and a global limit of 20 API POST requests per minute. Authentication checks passed; targeted concurrency and rate-limit testing is still pending.
- Replay and experimental selection are shared instance state. Free-host instance shutdowns or restarts can reset nonpersistent state.
- Render free-instance resource constraints and cold starts can affect response times. Local Windows and Docker benchmarks are not public-cloud performance measurements.
- No production infrastructure control, real customer data, runtime LLM or production safety certification is claimed.

## 7. Reproducibility evidence

See the repository's `artifacts/`, `data/`, `benchmarks/` and `tests/` directories. The local Docker deployment passed 12 integration tests and 55 latency benchmark requests. The original structural model SHA-256 matched the validated host model in the Docker container. Detailed cloud load and safeguard testing remains a separate task.
