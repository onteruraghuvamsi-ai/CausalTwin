
import { useState } from "react";

import {
    Target,
    BrainCircuit,
    ShieldCheck,
    AlertTriangle,
    ArrowRight,
    CheckCircle2,
    Search,
    Activity,
} from "lucide-react";

import { optimizeIntervention } from "../api";

const format = (value, digits = 2) =>
    value == null ? "—" : Number(value).toFixed(digits);

function Stat({ label, value, color = "#2dd4bf" }) {
    return (
        <div className="graph-metric">
            <span>{label}</span>
            <strong style={{ color }}>{value}</strong>
        </div>
    );
}

function OptimizationResults({ result }) {
    const optimization = result.optimization;
    const recommendation = optimization.recommendation;
    const statistics = optimization.search_statistics;
    const explanation = result.explanation;

    const total = statistics.total_candidates;

    const searchSegments = [
        {
            label: "Simulated candidates",
            value: statistics.simulated_candidates,
            color: "#2dd4bf",
        },
        {
            label: "Unsupported candidates",
            value: statistics.unsupported_candidates,
            color: "#fbbf24",
        },
        {
            label: "Unexamined candidates",
            value: statistics.unexamined_candidates,
            color: "#64748b",
        },
    ];

    return (
        <>
            {recommendation ? (
                <section className="panel recommendation">
                    <div className="panel-heading">
                        <div>
                            <span className="eyebrow">
                                OPTIMAL SUPPORTED INTERVENTION
                            </span>

                            <h2 className="optimizer-recommendation">
                                {recommendation.intervention}
                            </h2>
                        </div>

                        <ShieldCheck size={32} color="#2dd4bf" />
                    </div>

                    <div className="simulation-risk">
                        <div>
                            <span>Baseline failure risk</span>

                            <h2 className="danger-text">
                                {format(
                                    optimization.baseline.mean_risk_pct
                                )}%
                            </h2>
                        </div>

                        <ArrowRight size={30} color="#64748b" />

                        <div>
                            <span>Optimized failure risk</span>

                            <h2 className="success-text">
                                {format(
                                    recommendation.mean_risk_pct
                                )}%
                            </h2>
                        </div>
                    </div>

                    <div className="graph-stats">
                        <Stat
                            label="Risk reduction"
                            value={`${format(
                                recommendation.risk_reduction_pp
                            )} pp`}
                        />

                        <Stat
                            label="Conservative risk"
                            value={`${format(
                                recommendation.conservative_risk_pct
                            )}%`}
                        />

                        <Stat
                            label="Intervention cost"
                            value={`${format(
                                recommendation.cost,
                                0
                            )} units`}
                        />

                        <Stat
                            label="Target risk"
                            value={`${format(
                                optimization.target_risk_pct,
                                0
                            )}%`}
                        />
                    </div>

                    <div className="success-message">
                        <CheckCircle2 size={19} />

                        Lowest-cost supported candidate satisfying
                        the configured conservative risk target.
                    </div>

                    <div className="optimizer-explanation">
                        <BrainCircuit
                            size={24}
                            color="#2dd4bf"
                        />

                        <div>
                            <h3>Why this intervention?</h3>

                            <p>{explanation.explanation}</p>
                        </div>
                    </div>
                </section>
            ) : (
                <section className="panel">
                    <div className="warning-message">
                        <AlertTriangle size={22} />

                        No supported intervention satisfies
                        the requested conservative risk target.
                        Human review is required.
                    </div>

                    {optimization.best_supported_candidate && (
                        <>
                            <h2>Best supported alternative</h2>

                            <p>
                                {
                                    optimization.best_supported_candidate
                                        .intervention
                                }
                            </p>

                            <div className="graph-stats">
                                <Stat
                                    label="Predicted risk"
                                    value={`${format(
                                        optimization.best_supported_candidate
                                            .mean_risk_pct
                                    )}%`}
                                />

                                <Stat
                                    label="Conservative risk"
                                    value={`${format(
                                        optimization.best_supported_candidate
                                            .conservative_risk_pct
                                    )}%`}
                                    color="#fbbf24"
                                />
                            </div>

                            <p className="muted">
                                This alternative did not satisfy
                                the requested risk target.
                            </p>
                        </>
                    )}
                </section>
            )}

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            COST-CONSTRAINED SEARCH
                        </span>

                        <h2>Optimization search analysis</h2>
                    </div>

                    <Search color="#60a5fa" size={24} />
                </div>

                <div className="graph-stats">
                    <Stat
                        label="Total combinations"
                        value={total}
                    />

                    <Stat
                        label="Simulated"
                        value={statistics.simulated_candidates}
                    />

                    <Stat
                        label="Unsupported"
                        value={statistics.unsupported_candidates}
                        color="#fbbf24"
                    />

                    <Stat
                        label="Unexamined"
                        value={statistics.unexamined_candidates}
                        color="#94a3b8"
                    />
                </div>

                <div className="optimizer-search-bar">
                    {searchSegments.map((segment) => (
                        <div
                            key={segment.label}
                            style={{
                                width: `${total
                                    ? segment.value / total * 100
                                    : 0}%`,
                                background: segment.color,
                            }}
                            title={`${segment.label}: ${segment.value}`}
                        />
                    ))}
                </div>

                <div className="graph-legend">
                    {searchSegments.map((segment) => (
                        <span key={segment.label}>
                            <i
                                style={{
                                    background: segment.color,
                                }}
                            />

                            {segment.label}: {segment.value}
                        </span>
                    ))}
                </div>

                <p className="muted">
                    Candidates are evaluated in ascending
                    weighted-cost order. The search stops
                    when a feasible intervention is found.
                </p>
            </section>

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            OPTIMIZATION AUDIT TRAIL
                        </span>

                        <h2>Evaluated interventions</h2>
                    </div>

                    <Activity color="#2dd4bf" />
                </div>

                <div className="table-wrapper graph-table">
                    <table>
                        <thead>
                            <tr>
                                <th>Intervention</th>
                                <th>Cost</th>
                                <th>Predicted risk</th>
                                <th>Conservative risk</th>
                                <th>Decision</th>
                            </tr>
                        </thead>

                        <tbody>
                            {result.evaluated_candidates.map(
                                (candidate, index) => (
                                    <tr
                                        key={index}
                                        className={
                                            candidate.status === "feasible"
                                                ? "feasible-row"
                                                : ""
                                        }
                                    >
                                        <td>{candidate.intervention}</td>

                                        <td>
                                            {format(candidate.cost, 0)}
                                        </td>

                                        <td>
                                            {candidate.mean_risk_pct == null
                                                ? "—"
                                                : `${format(
                                                    candidate.mean_risk_pct
                                                )}%`}
                                        </td>

                                        <td>
                                            {candidate.conservative_risk_pct == null
                                                ? "—"
                                                : `${format(
                                                    candidate.conservative_risk_pct
                                                )}%`}
                                        </td>

                                        <td>
                                            <span
                                                className={`decision-status ${candidate.status}`}
                                                title={candidate.warnings || ""}
                                            >
                                                {candidate.status.replaceAll(
                                                    "_",
                                                    " "
                                                )}
                                            </span>
                                        </td>
                                    </tr>
                                )
                            )}
                        </tbody>
                    </table>
                </div>
            </section>

            <section className="panel">
                <div className="panel-heading">
                    <h2>Decision safeguards</h2>

                    <ShieldCheck color="#2dd4bf" />
                </div>

                {recommendation && (
                    <>
                        <div className="safeguard-item">
                            <CheckCircle2 color="#2dd4bf" size={18} />
                            Minimum weighted-cost grid candidate
                        </div>

                        <div className="safeguard-item">
                            <CheckCircle2 color="#2dd4bf" size={18} />
                            Marginal training-range checks passed
                        </div>

                        <div className="safeguard-item">
                            <CheckCircle2 color="#2dd4bf" size={18} />
                            Conservative target satisfied
                        </div>
                    </>
                )}

                {result.latest_graph_requires_review && (
                    <div className="warning-message">
                        <AlertTriangle size={19} />

                        Latest dynamic graph requires model review.
                        Optimization remains pinned to the original
                        structural model V0.
                    </div>
                )}

                <p className="muted">
                    Recommendations are conditional on a
                    synthetic incident replay. Cost weights
                    are configurable engineering preferences.
                    The safety margin is not a calibrated
                    real-world guarantee.
                </p>
            </section>
        </>
    );
}

export default function AIOptimizer({ onResult }) {
    const [target, setTarget] = useState("40");
    const [margin, setMargin] = useState("10");

    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");

    async function runOptimization() {
        setError("");
        setResult(null);

        const targetValue = Number(target);
        const marginValue = Number(margin);

        if (
            target.trim() === "" ||
            margin.trim() === "" ||
            !Number.isFinite(targetValue) ||
            !Number.isFinite(marginValue) ||
            targetValue <= 0 ||
            targetValue > 100 ||
            marginValue < 0 ||
            marginValue >= targetValue
        ) {
            setError(
                "Enter a valid target risk and a safety margin smaller than the target."
            );

            return;
        }

        setLoading(true);

        try {
            const response = await optimizeIntervention({
                target_risk: targetValue,
                safety_margin: marginValue,
            });

            setResult(response.data);
            onResult?.(response.data);
        } catch (err) {
            const detail = err.response?.data?.detail;

            setError(
                typeof detail === "string"
                    ? detail
                    : detail
                        ? JSON.stringify(detail)
                        : err.message
            );
        } finally {
            setLoading(false);
        }
    }

    return (
        <>
            <div className="notice">
                <BrainCircuit size={19} />

                <span>
                    Intelligent minimum intervention search
                    using learned structural causal mechanisms.
                </span>
            </div>

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            AUTONOMOUS CAUSAL DECISION ENGINE
                        </span>

                        <h2>Configure optimization objective</h2>

                        <p className="muted">
                            Specify a target failure risk.
                            CausalTwin searches for the lowest-cost
                            supported intervention.
                        </p>
                    </div>

                    <Target color="#2dd4bf" size={28} />
                </div>

                <fieldset
                    className="simulation-fieldset"
                    disabled={loading}
                >
                    <div className="risk-settings">
                        <div className="setting-field">
                            <label htmlFor="optimizer-target">
                                Target failure risk (%)
                            </label>

                            <input
                                id="optimizer-target"
                                type="number"
                                min="1"
                                max="100"
                                value={target}
                                onChange={(event) => {
                                    setTarget(event.target.value);
                                    setResult(null);
                                    setError("");
                                }}
                            />
                        </div>

                        <div className="setting-field">
                            <label htmlFor="optimizer-margin">
                                Safety margin (percentage points)
                            </label>

                            <input
                                id="optimizer-margin"
                                type="number"
                                min="0"
                                max="99"
                                value={margin}
                                onChange={(event) => {
                                    setMargin(event.target.value);
                                    setResult(null);
                                    setError("");
                                }}
                            />
                        </div>
                    </div>

                    <div className="optimizer-config-grid">
                        <Stat
                            label="Search resolution"
                            value="5%"
                        />

                        <Stat
                            label="Maximum simultaneous actions"
                            value="2"
                        />

                        <Stat
                            label="Training-range policy"
                            value="Strict"
                        />

                        <Stat
                            label="Forecast horizon"
                            value="40 min"
                        />
                    </div>

                    <p className="muted">
                        Operational cost weights: traffic reduction
                        3, CPU scaling 1, database scaling 2,
                        per 5% intervention.
                    </p>

                    <div className="simulation-actions">
                        <button
                            className="primary-button"
                            onClick={runOptimization}
                        >
                            <BrainCircuit size={19} />

                            {loading
                                ? "Optimizing..."
                                : "Find Optimal Intervention"}
                        </button>

                        <button
                            className="refresh-button"
                            onClick={() => {
                                setTarget("40");
                                setMargin("10");
                                setResult(null);
                                setError("");
                            }}
                        >
                            Reset settings
                        </button>
                    </div>
                </fieldset>
            </section>

            {error && (
                <div className="warning-message">
                    <AlertTriangle size={20} />
                    {error}
                </div>
            )}

            {loading && (
                <section className="panel simulation-loading">
                    <BrainCircuit
                        size={42}
                        color="#2dd4bf"
                        className="spinning"
                    />

                    <h2>Searching for optimal intervention</h2>

                    <p className="muted">
                        Evaluating candidate actions, simulating
                        downstream effects and checking
                        operational constraints.
                    </p>

                    <div className="optimizer-loading-bar">
                        <div />
                    </div>

                    <p className="muted">
                        This request runs the actual causal
                        optimization engine.
                    </p>
                </section>
            )}

            {result && (
                <OptimizationResults result={result} />
            )}

            {!result && !loading && !error && (
                <section className="panel simulation-loading">
                    <Target size={40} color="#64748b" />

                    <h2>Ready for intelligent optimization</h2>

                    <p className="muted">
                        Configure your risk objective and select
                        Find Optimal Intervention.
                    </p>
                </section>
            )}
        </>
    );
}
