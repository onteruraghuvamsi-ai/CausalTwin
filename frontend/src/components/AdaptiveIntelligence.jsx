
import { useEffect, useRef, useState } from "react";

import {
    Activity,
    AlertTriangle,
    BrainCircuit,
    CheckCircle2,
    GitBranch,
    Play,
    Pause,
    SkipForward,
    RotateCcw,
    ShieldCheck,
    BarChart3,
    RefreshCw,
} from "lucide-react";

import {
    ResponsiveContainer,
    LineChart,
    Line,
    BarChart,
    Bar,
    CartesianGrid,
    XAxis,
    YAxis,
    Tooltip,
    Legend,
    ReferenceLine,
    Scatter,
    ComposedChart,
} from "recharts";

import {
    startReplay,
    getReplayStatus,
    advanceReplay,
    resetReplay,
    getValidationSummary,
    getValidationScenarios,
    getBaselineComparison,
    getMechanismDrift,
    evaluateReliabilityGuard,
} from "../api";

const format = (value, digits = 2) =>
    value == null || !Number.isFinite(Number(value))
        ? "—"
        : Number(value).toFixed(digits);

const nameOf = (value) =>
    String(value ?? "")
        .replaceAll("_", " ")
        .replace(/\b\w/g, (letter) =>
            letter.toUpperCase()
        );

const errorMessage = (error) => {
    const detail = error.response?.data?.detail;

    return typeof detail === "string"
        ? detail
        : detail
            ? JSON.stringify(detail)
            : error.message;
};

const tooltipStyle = {
    backgroundColor: "#111c2e",
    border: "1px solid #334155",
    borderRadius: "10px",
    color: "#e2e8f0",
};

function Stat({ label, value, color = "#2dd4bf" }) {
    return (
        <div className="graph-metric">
            <span>{label}</span>
            <strong style={{ color }}>{value}</strong>
        </div>
    );
}

function ReplayCenter() {
    const [replay, setReplay] = useState(null);
    const [busy, setBusy] = useState("loading");
    const [error, setError] = useState("");
    const [stopping, setStopping] = useState(false);

    const mounted = useRef(false);
    const stopRequested = useRef(false);

    useEffect(() => {
        let active = true;
        mounted.current = true;
        stopRequested.current = false;

        getReplayStatus()
            .then((response) => {
                if (active) setReplay(response.data);
            })
            .catch((err) => {
                if (active) setError(errorMessage(err));
            })
            .finally(() => {
                if (active) setBusy("");
            });

        return () => {
            active = false;
            mounted.current = false;
            stopRequested.current = true;
        };
    }, []);

    async function execute(action, operation) {
        setBusy(operation);
        setError("");

        try {
            const response = await action();

            if (mounted.current) {
                setReplay(response.data);
            }
        } catch (err) {
            if (mounted.current) {
                setError(errorMessage(err));
            }
        } finally {
            if (mounted.current) {
                setBusy("");
            }
        }
    }

    async function autoReplay() {
        setBusy("auto");
        setError("");
        setStopping(false);

        stopRequested.current = false;

        try {
            let current = replay;

            while (
                mounted.current &&
                !stopRequested.current &&
                current?.status === "ready"
            ) {
                const response = await advanceReplay();

                current = response.data;

                if (mounted.current) {
                    setReplay(current);
                }
            }
        } catch (err) {
            if (mounted.current) {
                setError(errorMessage(err));
            }
        } finally {
            if (mounted.current) {
                setBusy("");
                setStopping(false);
            }
        }
    }

    const ready = replay?.status === "ready";

    const initialized =
        ready || replay?.status === "completed";

    const progress = Math.min(
        100,
        Math.max(
            0,
            replay?.replay_progress_pct ?? 0
        )
    );

    const history = (
        replay?.graph_history || []
    ).map((item) => ({
        ...item,
        name: `V${item.version}`,
    }));

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        CONTINUOUS CAUSAL DIGITAL TWIN
                    </span>

                    <h2>Infrastructure stream replay</h2>

                    <p className="muted">
                        Each batch triggers fresh causal
                        discovery using historical observations.
                    </p>
                </div>

                <GitBranch color="#2dd4bf" size={28} />
            </div>

            <div className="simulation-actions">
                <button
                    className="primary-button"
                    disabled={Boolean(busy)}
                    onClick={() =>
                        execute(startReplay, "starting")
                    }
                >
                    <Play size={17} />
                    {initialized ? "Restart replay" : "Start replay"}
                </button>

                <button
                    className="refresh-button"
                    disabled={Boolean(busy) || !ready}
                    onClick={() =>
                        execute(advanceReplay, "advancing")
                    }
                >
                    <SkipForward size={17} />
                    Next batch
                </button>

                <button
                    className="refresh-button"
                    disabled={Boolean(busy) || !ready}
                    onClick={autoReplay}
                >
                    <RefreshCw size={17} />
                    Auto replay
                </button>

                <button
                    className="refresh-button"
                    disabled={busy !== "auto" || stopping}
                    onClick={() => {
                        stopRequested.current = true;
                        setStopping(true);
                    }}
                >
                    <Pause size={17} />
                    {stopping ? "Stopping..." : "Pause"}
                </button>

                <button
                    className="refresh-button"
                    disabled={Boolean(busy)}
                    onClick={() =>
                        execute(resetReplay, "resetting")
                    }
                >
                    <RotateCcw size={17} />
                    Reset
                </button>

                <button
                    className="refresh-button"
                    disabled={Boolean(busy)}
                    onClick={() =>
                        execute(getReplayStatus, "refreshing")
                    }
                >
                    Refresh status
                </button>
            </div>

            {busy && (
                <p className="muted">
                    Processing replay operation: {busy}.
                    Pausing stops after the current batch.
                </p>
            )}

            {error && (
                <div className="warning-message">
                    <AlertTriangle size={19} />
                    {error}
                </div>
            )}

            {!initialized ? (
                <p className="muted">
                    Initialize the replay to begin monitoring
                    the evolving causal graph.
                </p>
            ) : (
                <>
                    <div className="replay-progress">
                        <div className="panel-heading">
                            <strong>
                                {replay.processed_observations}
                                {" / "}
                                {replay.total_observations}
                                {" observations"}
                            </strong>

                            <strong className="success-text">
                                {format(progress, 0)}%
                            </strong>
                        </div>

                        <div className="replay-progress-track">
                            <div
                                style={{ width: `${progress}%` }}
                            />
                        </div>

                        <p className="muted">
                            Replay status: {nameOf(replay.status)}
                            {" · "}
                            {replay.current_timestamp}
                        </p>
                    </div>

                    <div className="graph-stats">
                        <Stat
                            label="Current graph"
                            value={`V${replay.graph_version}`}
                        />

                        <Stat
                            label="Active relationships"
                            value={replay.active_temporal_edges}
                        />

                        <Stat
                            label="Confirmed changes"
                            value={replay.total_confirmed_changes}
                        />

                        <Stat
                            label="Remaining observations"
                            value={replay.remaining_observations}
                        />
                    </div>

                    {replay.model_review_required ? (
                        <div className="warning-message">
                            <AlertTriangle size={20} />

                            Model review required. The causal
                            graph differs from the original
                            structural model. Automatic model
                            retraining has not been performed.
                        </div>
                    ) : (
                        <div className="success-message">
                            <CheckCircle2 size={19} />

                            Replay graph remains compatible
                            with the original graph signature.
                        </div>
                    )}

                    <div className="chart-container large-chart">
                        <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={history}>
                                <CartesianGrid
                                    stroke="#253247"
                                    strokeDasharray="3 3"
                                />

                                <XAxis
                                    dataKey="name"
                                    stroke="#64748b"
                                />

                                <YAxis
                                    stroke="#64748b"
                                    allowDecimals={false}
                                />

                                <Tooltip contentStyle={tooltipStyle} />
                                <Legend />

                                <Line
                                    dataKey="temporal_edges"
                                    name="Temporal relationships"
                                    stroke="#2dd4bf"
                                    strokeWidth={3}
                                />

                                <Line
                                    dataKey="cross_variable_edges"
                                    name="Cross-variable relationships"
                                    stroke="#60a5fa"
                                    strokeWidth={2}
                                />

                                <Line
                                    dataKey="pending_changes"
                                    name="Pending changes"
                                    stroke="#fbbf24"
                                    strokeDasharray="5 5"
                                    strokeWidth={2}
                                />
                            </LineChart>
                        </ResponsiveContainer>
                    </div>

                    <h3>Latest confirmed relationship changes</h3>

                    {(replay.latest_confirmed_changes || [])
                        .length === 0 ? (
                        <p className="muted">
                            No confirmed changes in this batch.
                        </p>
                    ) : (
                        <div className="table-wrapper">
                            <table>
                                <thead>
                                    <tr>
                                        <th>Change</th>
                                        <th>Source</th>
                                        <th>Target</th>
                                        <th>Lag</th>
                                    </tr>
                                </thead>

                                <tbody>
                                    {replay.latest_confirmed_changes.map(
                                        (change, index) => (
                                            <tr key={index}>
                                                <td>
                                                    <span
                                                        className={
                                                            `change-status ${change.change_type}`
                                                        }
                                                    >
                                                        {nameOf(change.change_type)}
                                                    </span>
                                                </td>

                                                <td>{nameOf(change.source)}</td>
                                                <td>{nameOf(change.target)}</td>
                                                <td>{change.lag} min</td>
                                            </tr>
                                        )
                                    )}
                                </tbody>
                            </table>
                        </div>
                    )}

                    <h3>Latest replay telemetry</h3>

                    <div className="graph-stats">
                        {Object.entries(
                            replay.latest_metrics || {}
                        ).map(([name, value]) => (
                            <Stat
                                key={name}
                                label={nameOf(name)}
                                value={format(value)}
                            />
                        ))}
                    </div>
                </>
            )}
        </section>
    );
}

function ReliabilityCenter({ summary, scenarios }) {
    const [scenario, setScenario] = useState(
        "traffic_database_bottleneck"
    );

    const [actionName, setActionName] = useState(
        "traffic_minus_30"
    );

    const [target, setTarget] = useState("40");

    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");

    const original = summary.original_policy;
    const guarded = summary.guarded_policy;

    const benchmarkData = [
        {
            policy: "Original",
            correct: original.correct_acceptances,
            falseSafe: original.false_safe_count,
            rejected: original.rejected_actions,
        },
        {
            policy: "Reliability-aware",
            correct: guarded.correct_acceptances,
            falseSafe: guarded.false_safe_count,
            rejected: guarded.rejected_actions,
        },
    ];

    function clearResult() {
        setResult(null);
        setError("");
    }

    async function runGuard() {
        clearResult();

        const selected = scenarios.operational_actions.find(
            (action) => action.name === actionName
        );

        const targetValue = Number(target);

        if (
            !selected ||
            !Number.isFinite(targetValue) ||
            targetValue <= 0 ||
            targetValue > 100
        ) {
            setError(
                "Select an intervention and enter a valid risk target."
            );

            return;
        }

        setLoading(true);

        try {
            const response = await evaluateReliabilityGuard({
                scenario,
                variable: selected.variable,
                percent: selected.percent,
                target_risk: targetValue,
            });

            setResult(response.data);
        } catch (err) {
            setError(errorMessage(err));
        } finally {
            setLoading(false);
        }
    }

    return (
        <>
            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            RELIABILITY-AWARE CAUSAL AI
                        </span>

                        <h2>Reliability guard benchmark</h2>
                    </div>

                    <ShieldCheck size={28} color="#2dd4bf" />
                </div>

                <div className="graph-stats">
                    <Stat
                        label="False-safe acceptances"
                        value={
                            `${original.false_safe_count} → ${guarded.false_safe_count}`
                        }
                    />

                    <Stat
                        label="Correct acceptances retained"
                        value={
                            `${guarded.correct_acceptances}/${original.correct_acceptances}`
                        }
                    />

                    <Stat
                        label="Independent test actions"
                        value={summary.independent_test_evaluations}
                    />

                    <Stat
                        label="Correct actions blocked"
                        value={summary.safe_actions_blocked_by_guard}
                        color="#fbbf24"
                    />
                </div>

                <div className="chart-container large-chart">
                    <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={benchmarkData}>
                            <CartesianGrid
                                stroke="#253247"
                                strokeDasharray="3 3"
                            />

                            <XAxis dataKey="policy" stroke="#64748b" />

                            <YAxis
                                stroke="#64748b"
                                allowDecimals={false}
                            />

                            <Tooltip contentStyle={tooltipStyle} />
                            <Legend />

                            <Bar
                                dataKey="correct"
                                name="Correct acceptances"
                                stackId="policy"
                                fill="#14b8a6"
                            />

                            <Bar
                                dataKey="falseSafe"
                                name="False-safe acceptances"
                                stackId="policy"
                                fill="#ef4444"
                            />

                            <Bar
                                dataKey="rejected"
                                name="Rejected or unsupported"
                                stackId="policy"
                                fill="#64748b"
                            />
                        </BarChart>
                    </ResponsiveContainer>
                </div>

                <p className="muted">
                    Independent synthetic validation results.
                    Zero observed false-safe acceptances does
                    not guarantee zero future errors.
                </p>
            </section>

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            INCIDENT-AWARE DECISION SAFEGUARDS
                        </span>

                        <h2>Evaluate intervention reliability</h2>
                    </div>

                    <BrainCircuit color="#2dd4bf" size={26} />
                </div>

                <fieldset
                    className="simulation-fieldset"
                    disabled={loading}
                >
                    <div className="risk-settings">
                        <div className="graph-control">
                            <label htmlFor="guard-scenario">
                                Incident scenario
                            </label>

                            <select
                                id="guard-scenario"
                                value={scenario}
                                onChange={(event) => {
                                    setScenario(event.target.value);
                                    clearResult();
                                }}
                            >
                                {scenarios.incident_types.map((item) => (
                                    <option
                                        key={item.scenario}
                                        value={item.scenario}
                                    >
                                        {nameOf(item.scenario)}
                                    </option>
                                ))}
                            </select>
                        </div>

                        <div className="graph-control">
                            <label htmlFor="guard-action">
                                Calibrated intervention
                            </label>

                            <select
                                id="guard-action"
                                value={actionName}
                                onChange={(event) => {
                                    setActionName(event.target.value);
                                    clearResult();
                                }}
                            >
                                {scenarios.operational_actions.map(
                                    (action) => (
                                        <option
                                            key={action.name}
                                            value={action.name}
                                        >
                                            {nameOf(action.variable)}
                                            {" "}
                                            {action.percent > 0 ? "+" : ""}
                                            {action.percent}%
                                        </option>
                                    )
                                )}
                            </select>
                        </div>

                        <div className="setting-field">
                            <label htmlFor="guard-target">
                                Target failure risk (%)
                            </label>

                            <input
                                id="guard-target"
                                type="number"
                                min="1"
                                max="100"
                                value={target}
                                onChange={(event) => {
                                    setTarget(event.target.value);
                                    clearResult();
                                }}
                            />
                        </div>
                    </div>

                    <button
                        className="primary-button"
                        onClick={runGuard}
                    >
                        <ShieldCheck size={18} />

                        {loading
                            ? "Evaluating reliability..."
                            : "Evaluate Reliability Guard"}
                    </button>
                </fieldset>

                {error && (
                    <div className="warning-message">
                        <AlertTriangle size={19} />
                        {error}
                    </div>
                )}

                {result && (
                    <div className="guard-results">
                        <div className="graph-stats">
                            <Stat
                                label="Baseline risk"
                                value={
                                    `${format(result.baseline_risk_pct)}%`
                                }
                            />

                            <Stat
                                label="Predicted risk"
                                value={
                                    `${format(result.predicted_risk_pct)}%`
                                }
                            />

                            <Stat
                                label="Adaptive margin"
                                value={
                                    result.adaptive_margin_pp == null
                                        ? "Unavailable"
                                        : `${format(
                                            result.adaptive_margin_pp
                                        )} pp`
                                }
                            />

                            <Stat
                                label="Guarded risk"
                                value={
                                    result.guarded_risk_pct == null
                                        ? "Unavailable"
                                        : `${format(
                                            result.guarded_risk_pct
                                        )}%`
                                }
                                color={
                                    result.accepted
                                        ? "#2dd4bf"
                                        : "#fbbf24"
                                }
                            />
                        </div>

                        <div className="graph-stats">
                            <Stat
                                label="Original conservative risk"
                                value={
                                    `${format(
                                        result.original_conservative_risk_pct
                                    )}%`
                                }
                            />

                            <Stat
                                label="Original decision"
                                value={
                                    result.original_accepted == null
                                        ? "Unavailable"
                                        : result.original_accepted
                                            ? "Accepted"
                                            : "Rejected"
                                }
                            />

                            <Stat
                                label="Guarded decision"
                                value={
                                    result.accepted
                                        ? "Accepted"
                                        : "Review"
                                }
                                color={
                                    result.accepted
                                        ? "#2dd4bf"
                                        : "#fbbf24"
                                }
                            />

                            <Stat
                                label="Training support"
                                value={
                                    result.training_support_passed == null
                                        ? "Not evaluated"
                                        : result.training_support_passed
                                            ? "Passed"
                                            : "Failed"
                                }
                            />
                        </div>

                        <div
                            className={
                                result.accepted
                                    ? "success-message"
                                    : "warning-message"
                            }
                        >
                            {result.accepted ? (
                                <CheckCircle2 size={20} />
                            ) : (
                                <AlertTriangle size={20} />
                            )}

                            {result.accepted
                                ? "Guarded risk target satisfied."
                                : `Human review required: ${nameOf(
                                    result.status
                                )}`}
                        </div>

                        {result.message && (
                            <p className="muted">{result.message}</p>
                        )}

                        {(result.limitations || []).map(
                            (limitation, index) => (
                                <p className="muted" key={index}>
                                    {limitation}
                                </p>
                            )
                        )}
                    </div>
                )}

                <p className="muted">
                    This is a separate reliability evaluation
                    using controlled synthetic scenarios.
                    No infrastructure changes are executed.
                </p>
            </section>
        </>
    );
}

function DriftMonitor({ summary }) {
    const [seed, setSeed] = useState(8101);
    const [data, setData] = useState(null);
    const [error, setError] = useState("");

    useEffect(() => {
        let active = true;

        getMechanismDrift(seed)
            .then((response) => {
                if (active) setData(response.data);
            })
            .catch((err) => {
                if (active) setError(errorMessage(err));
            });

        return () => {
            active = false;
        };
    }, [seed]);

    const stableScores = new Map(
        (data?.stable_stream || []).map((row) => [
            row.window_end,
            row.drift_score,
        ])
    );

    const chartData = (
        data?.drift_stream || []
    ).map((row) => ({
        observation: row.window_end,
        stable: stableScores.get(row.window_end),
        drift: row.drift_score,
        alert: row.drift_alert
            ? row.drift_score
            : null,
    }));

    const evaluation = data?.evaluation?.[0];

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        CAUSAL MECHANISM SHIFT INTELLIGENCE
                    </span>

                    <h2>Mechanism drift monitor</h2>
                </div>

                <Activity size={28} color="#60a5fa" />
            </div>

            <div className="graph-stats">
                <Stat
                    label="Drift detection rate"
                    value={
                        `${format(
                            summary.drift_detection_rate_pct,
                            0
                        )}%`
                    }
                />

                <Stat
                    label="Stable-stream false alarms"
                    value={
                        `${format(
                            summary.stable_false_alarm_rate_pct,
                            0
                        )}%`
                    }
                />

                <Stat
                    label="Detection threshold"
                    value={format(summary.threshold, 4)}
                />

                <Stat
                    label="Mean detection delay"
                    value={
                        `${format(
                            summary.mean_detection_delay_minutes,
                            1
                        )} min`
                    }
                />
            </div>

            <div className="graph-toolbar">
                <div className="graph-control">
                    <label htmlFor="drift-seed">
                        Independent test seed
                    </label>

                    <select
                        id="drift-seed"
                        value={seed}
                        onChange={(event) => {
                            setData(null);
                            setError("");
                            setSeed(Number(event.target.value));
                        }}
                    >
                        {(data?.available_seeds || [
                            8101, 8102, 8103, 8104,
                        ]).map((item) => (
                            <option key={item} value={item}>
                                Test seed {item}
                            </option>
                        ))}
                    </select>
                </div>
            </div>

            {error && (
                <div className="warning-message">
                    <AlertTriangle size={18} />
                    {error}
                </div>
            )}

            {!data && !error && (
                <p className="muted">
                    Loading drift evidence...
                </p>
            )}

            {data && (
                <>
                    <div className="chart-container large-chart">
                        <ResponsiveContainer width="100%" height="100%">
                            <ComposedChart data={chartData}>
                                <CartesianGrid
                                    stroke="#253247"
                                    strokeDasharray="3 3"
                                />

                                <XAxis
                                    type="number"
                                    dataKey="observation"
                                    domain={["dataMin", "dataMax"]}
                                    stroke="#64748b"
                                />

                                <YAxis
                                    stroke="#64748b"
                                    domain={[0, "auto"]}
                                />

                                <Tooltip contentStyle={tooltipStyle} />
                                <Legend />

                                <ReferenceLine
                                    y={summary.threshold}
                                    stroke="#fbbf24"
                                    strokeDasharray="5 5"
                                    label="Alert threshold"
                                />

                                <ReferenceLine
                                    x={summary.actual_drift_observation}
                                    stroke="#f87171"
                                    strokeDasharray="5 5"
                                    label="Injected drift"
                                />

                                <Line
                                    dataKey="stable"
                                    name="Stable control"
                                    stroke="#94a3b8"
                                    strokeWidth={2}
                                    dot={false}
                                />

                                <Line
                                    dataKey="drift"
                                    name="Changed mechanism"
                                    stroke="#2dd4bf"
                                    strokeWidth={3}
                                    dot={false}
                                />

                                <Scatter
                                    dataKey="alert"
                                    name="Confirmed alert"
                                    fill="#ef4444"
                                />
                            </ComposedChart>
                        </ResponsiveContainer>
                    </div>

                    {evaluation && (
                        <>
                            <div className="graph-stats">
                                <Stat
                                    label="Drift introduced"
                                    value={summary.actual_drift_observation}
                                />

                                <Stat
                                    label="Detection observation"
                                    value={
                                        evaluation.detection_observation
                                        ?? "Not detected"
                                    }
                                />

                                <Stat
                                    label="Detection delay"
                                    value={
                                        evaluation.detection_delay_minutes
                                            == null
                                            ? "—"
                                            : `${evaluation.detection_delay_minutes} min`
                                    }
                                />

                                <Stat
                                    label="Stable false alarm"
                                    value={
                                        evaluation.stable_false_alarm
                                            ? "Yes"
                                            : "No"
                                    }
                                />
                            </div>

                            {evaluation.model_review_required && (
                                <div className="warning-message">
                                    <AlertTriangle size={20} />

                                    Mechanism drift detected in this
                                    experimental stream. Structural
                                    model review is required.
                                </div>
                            )}
                        </>
                    )}
                </>
            )}

            <p className="muted">
                Saved experimental results from four
                independent paired synthetic tests.
                Drift detection is not yet connected to
                the active replay stream.
            </p>
        </section>
    );
}

function ComparativeAnalytics({ comparison }) {
    const rows = comparison.scenario_summary;

    const metrics =
        comparison.metrics.prediction_comparison || [];

    const causal = metrics.find(
        (item) =>
            item.scope === "all_candidates" &&
            item.model === "causal_twin"
    );

    const traditional = metrics.find(
        (item) =>
            item.scope === "all_candidates" &&
            item.model === "traditional_ml"
    );

    const improvement =
        causal && traditional &&
            traditional.mean_effect_error_pp > 0
            ? (
                1 -
                causal.mean_effect_error_pp /
                traditional.mean_effect_error_pp
            ) * 100
            : null;

    const chartData = rows.map((row) => ({
        ...row,
        label: nameOf(row.scenario),
    }));

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        COMPARATIVE SCIENTIFIC EVIDENCE
                    </span>

                    <h2>CausalTwin vs. traditional ML</h2>
                </div>

                <BarChart3 color="#2dd4bf" size={28} />
            </div>

            <div className="graph-stats">
                <Stat
                    label="CausalTwin effect error"
                    value={
                        `${format(causal?.mean_effect_error_pp)} pp`
                    }
                />

                <Stat
                    label="Traditional ML effect error"
                    value={
                        `${format(
                            traditional?.mean_effect_error_pp
                        )} pp`
                    }
                />

                <Stat
                    label="Relative error reduction"
                    value={
                        improvement == null
                            ? "—"
                            : `${format(improvement, 1)}%`
                    }
                />

                <Stat
                    label="Benchmark records"
                    value={comparison.metrics.benchmark_records}
                />
            </div>

            <div className="comparison-chart">
                <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                        data={chartData}
                        layout="vertical"
                        margin={{ left: 35, right: 25 }}
                    >
                        <CartesianGrid
                            stroke="#253247"
                            strokeDasharray="3 3"
                        />

                        <XAxis
                            type="number"
                            stroke="#64748b"
                            unit=" pp"
                        />

                        <YAxis
                            type="category"
                            dataKey="label"
                            width={155}
                            stroke="#94a3b8"
                            tick={{ fontSize: 11 }}
                        />

                        <Tooltip contentStyle={tooltipStyle} />
                        <Legend />

                        <Bar
                            dataKey="causal_twin"
                            name="CausalTwin"
                            fill="#14b8a6"
                        />

                        <Bar
                            dataKey="traditional_ml"
                            name="Traditional ML"
                            fill="#64748b"
                        />
                    </BarChart>
                </ResponsiveContainer>
            </div>

            <div className="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Incident</th>
                            <th>CausalTwin error</th>
                            <th>Traditional ML error</th>
                            <th>Better model</th>
                        </tr>
                    </thead>

                    <tbody>
                        {rows.map((row) => (
                            <tr key={row.scenario}>
                                <td>{nameOf(row.scenario)}</td>

                                <td>{format(row.causal_twin)} pp</td>

                                <td>
                                    {format(row.traditional_ml)} pp
                                </td>

                                <td
                                    className={
                                        row.causal_twin <
                                            row.traditional_ml
                                            ? "success-text"
                                            : ""
                                    }
                                >
                                    {row.causal_twin <
                                        row.traditional_ml
                                        ? "CausalTwin"
                                        : row.causal_twin >
                                            row.traditional_ml
                                            ? "Traditional ML"
                                            : "Tie"}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>

            <p className="muted">
                Lower intervention-effect error is better.
                The comparison excludes baseline and alert
                suppression from operational effect metrics.
                Results apply to the tested synthetic benchmark.
            </p>
        </section>
    );
}

export default function AdaptiveIntelligence() {
    const [data, setData] = useState(null);
    const [error, setError] = useState("");

    const [tab, setTab] = useState("replay");

    useEffect(() => {
        let active = true;

        Promise.all([
            getValidationSummary(),
            getValidationScenarios(),
            getBaselineComparison(),
        ])
            .then(([summary, scenarios, comparison]) => {
                if (active) {
                    setData({
                        summary: summary.data,
                        scenarios: scenarios.data,
                        comparison: comparison.data,
                    });
                }
            })
            .catch((err) => {
                if (active) setError(errorMessage(err));
            });

        return () => {
            active = false;
        };
    }, []);

    const tabs = [
        ["replay", "Continuous Replay"],
        ["reliability", "Reliability Guard"],
        ["drift", "Mechanism Drift"],
        ["comparison", "AI Comparison"],
    ];

    if (error) {
        return (
            <div className="warning-message">
                <AlertTriangle size={20} />
                {error}
            </div>
        );
    }

    if (!data) {
        return (
            <section className="panel simulation-loading">
                <BrainCircuit
                    size={42}
                    color="#2dd4bf"
                    className="spinning"
                />

                <h2>Loading adaptive intelligence</h2>
            </section>
        );
    }

    return (
        <>
            <div className="notice">
                <BrainCircuit size={20} />

                Adaptive causal intelligence, reliability
                evaluation and scientific validation.
                Controlled synthetic infrastructure.
            </div>

            <div className="adaptive-tabs">
                {tabs.map(([id, label]) => (
                    <button
                        key={id}
                        className={
                            tab === id
                                ? "adaptive-tab active"
                                : "adaptive-tab"
                        }
                        onClick={() => setTab(id)}
                    >
                        {label}
                    </button>
                ))}
            </div>

            {tab === "replay" && <ReplayCenter />}

            {tab === "reliability" && (
                <ReliabilityCenter
                    summary={data.summary.reliability}
                    scenarios={data.scenarios}
                />
            )}

            {tab === "drift" && (
                <DriftMonitor
                    summary={data.summary.mechanism_drift}
                />
            )}

            {tab === "comparison" && (
                <ComparativeAnalytics
                    comparison={data.comparison}
                />
            )}
        </>
    );
}
