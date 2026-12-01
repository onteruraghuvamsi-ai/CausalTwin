
import { useState } from "react";

import {
    Activity,
    AlertTriangle,
    ArrowRight,
    CheckCircle2,
    Cpu,
    Database,
    Gauge,
    Play,
    RotateCcw,
    ShieldCheck,
    Network,
    Bell,
} from "lucide-react";

import {
    ResponsiveContainer,
    LineChart,
    Line,
    CartesianGrid,
    XAxis,
    YAxis,
    Tooltip,
    Legend,
    ReferenceLine,
} from "recharts";

import { simulateIntervention } from "../api";

const CONTROLS = [
    {
        variable: "request_rate",
        label: "Reduce incoming traffic",
        description: "Traffic throttling and load management",
        max: 35,
        direction: -1,
        icon: Activity,
    },
    {
        variable: "cpu_capacity",
        label: "Increase CPU capacity",
        description: "Scale available computing resources",
        max: 50,
        direction: 1,
        icon: Cpu,
    },
    {
        variable: "db_capacity",
        label: "Increase database capacity",
        description: "Scale database resources",
        max: 25,
        direction: 1,
        icon: Database,
    },
    {
        variable: "network_latency",
        label: "Reduce network latency",
        description: "Improve network performance",
        max: 50,
        direction: -1,
        icon: Network,
    },
    {
        variable: "alert_score",
        label: "Suppress alert score",
        description: "Monitoring-only negative control",
        max: 90,
        direction: -1,
        icon: Bell,
    },
];

const INITIAL_VALUES = {
    request_rate: 25,
    cpu_capacity: 0,
    db_capacity: 0,
    network_latency: 0,
    alert_score: 0,
};

const format = (value, digits = 2) =>
    value == null ? "—" : Number(value).toFixed(digits);

const tooltipStyle = {
    backgroundColor: "#111c2e",
    border: "1px solid #334155",
    borderRadius: "10px",
    color: "#e2e8f0",
};

function ResultMetric({ label, value, color }) {
    return (
        <div className="graph-metric">
            <span>{label}</span>
            <strong style={{ color }}>{value}</strong>
        </div>
    );
}

function InterventionControl({
    control,
    value,
    onChange,
}) {
    const Icon = control.icon;

    return (
        <div className="intervention-control">
            <div className="control-heading">
                <div className="control-icon">
                    <Icon size={21} />
                </div>

                <div className="control-description">
                    <label htmlFor={control.variable}>
                        {control.label}
                    </label>

                    <p>{control.description}</p>
                </div>

                <strong className="control-value">
                    {value === 0
                        ? "0%"
                        : `${control.direction > 0 ? "+" : "-"}${value}%`}
                </strong>
            </div>

            <input
                id={control.variable}
                type="range"
                min={0}
                max={control.max}
                step={1}
                value={value}
                onChange={(event) =>
                    onChange(Number(event.target.value))
                }
            />

            <div className="slider-labels">
                <span>0%</span>
                <span>{control.max}%</span>
            </div>
        </div>
    );
}

function SimulationResults({ result }) {
    const uncertainty = result.uncertainty;

    const warnings = Object.entries(
        result.range_warnings || {}
    );

    const targetMet =
        uncertainty.conservative_target_met;

    const supported =
        result.marginal_training_support_passed;

    const acceptable = targetMet && supported;

    const chartData = result.baseline_trajectory.map(
        (row, index) => ({
            minute: row.forecast_step + 1,

            baseline:
                row.failure_probability * 100,

            intervention:
                result.intervention_trajectory[index]
                    .failure_probability * 100,
        })
    );

    return (
        <>
            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            CAUSAL INTERVENTION RESULTS
                        </span>
                        <h2>Predicted failure risk</h2>
                    </div>

                    <ShieldCheck
                        color="#2dd4bf"
                        size={25}
                    />
                </div>

                <div className="simulation-risk">
                    <div>
                        <span>Without intervention</span>

                        <h2 className="danger-text">
                            {format(
                                uncertainty.baseline_mean_risk_pct
                            )}%
                        </h2>
                    </div>

                    <ArrowRight
                        size={30}
                        color="#64748b"
                    />

                    <div>
                        <span>With intervention</span>

                        <h2
                            className={
                                uncertainty.mean_risk_reduction_pp >= 0
                                    ? "success-text"
                                    : "danger-text"
                            }
                        >
                            {format(
                                uncertainty.intervention_mean_risk_pct
                            )}%
                        </h2>
                    </div>
                </div>

                <div className="graph-stats">
                    <ResultMetric
                        label="Risk reduction"
                        value={`${format(
                            uncertainty.mean_risk_reduction_pp
                        )} pp`}
                    />

                    <ResultMetric
                        label="Conservative risk"
                        value={`${format(
                            uncertainty.conservative_risk_pct
                        )}%`}
                    />

                    <ResultMetric
                        label="Requested target"
                        value={`${format(
                            uncertainty.target_risk_pct,
                            0
                        )}%`}
                    />

                    <ResultMetric
                        label="Monte Carlo paths"
                        value={uncertainty.monte_carlo_paths}
                    />
                </div>

                <div
                    className={
                        acceptable
                            ? "success-message"
                            : "warning-message"
                    }
                >
                    {acceptable ? (
                        <CheckCircle2 size={19} />
                    ) : (
                        <AlertTriangle size={19} />
                    )}

                    {!supported
                        ? "Intervention exceeds observed training ranges."
                        : targetMet
                            ? "Model-estimated conservative risk target satisfied."
                            : "Conservative risk target not satisfied."}
                </div>

                <p className="muted">
                    Evaluation excludes the first 10 minutes
                    of the simulation as warmup.
                </p>
            </section>

            {warnings.length > 0 && (
                <section className="panel">
                    <div className="panel-heading">
                        <h2>Training support warnings</h2>

                        <AlertTriangle color="#fbbf24" />
                    </div>

                    <p className="muted">
                        Predictions outside observed training
                        ranges may be unreliable.
                    </p>

                    {warnings.map(([variable, warning]) => (
                        <div
                            className="warning-message"
                            key={variable}
                        >
                            {variable.replaceAll("_", " ")}:
                            {" "}
                            {format(
                                warning.outside_training_range_pct
                            )}% of simulated inputs are outside
                            the training range.
                        </div>
                    ))}
                </section>
            )}

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            TEMPORAL CAUSAL SIMULATION
                        </span>

                        <h2>Failure probability trajectory</h2>
                    </div>

                    <Activity color="#60a5fa" />
                </div>

                <div className="chart-container large-chart">
                    <ResponsiveContainer
                        width="100%"
                        height="100%"
                    >
                        <LineChart data={chartData}>
                            <CartesianGrid
                                stroke="#253247"
                                strokeDasharray="3 3"
                            />

                            <XAxis
                                dataKey="minute"
                                stroke="#64748b"
                                label={{
                                    value: "Forecast minute",
                                    position: "insideBottom",
                                    offset: -4,
                                }}
                            />

                            <YAxis
                                domain={[0, 100]}
                                unit="%"
                                stroke="#64748b"
                            />

                            <Tooltip
                                contentStyle={tooltipStyle}
                                formatter={(value) =>
                                    `${format(value)}%`
                                }
                            />

                            <Legend />

                            <ReferenceLine
                                y={uncertainty.target_risk_pct}
                                stroke="#fbbf24"
                                strokeDasharray="5 5"
                                label="Risk target"
                            />

                            <Line
                                type="linear"
                                dataKey="baseline"
                                name="Baseline"
                                stroke="#f87171"
                                strokeWidth={2.5}
                                dot={false}
                            />

                            <Line
                                type="linear"
                                dataKey="intervention"
                                name="After intervention"
                                stroke="#2dd4bf"
                                strokeWidth={2.5}
                                dot={false}
                            />
                        </LineChart>
                    </ResponsiveContainer>
                </div>
            </section>

            <section className="panel">
                <div className="panel-heading">
                    <h2>Uncertainty analysis</h2>
                    <Gauge color="#a78bfa" />
                </div>

                <div className="graph-stats">
                    <ResultMetric
                        label="Simulated risk P05"
                        value={`${format(
                            uncertainty.risk_p05_pct
                        )}%`}
                    />

                    <ResultMetric
                        label="Simulated risk P95"
                        value={`${format(
                            uncertainty.risk_p95_pct
                        )}%`}
                    />

                    <ResultMetric
                        label="Safety margin"
                        value={`${format(
                            uncertainty.safety_margin_pp
                        )} pp`}
                    />

                    <ResultMetric
                        label="Simulated target attainment"
                        value={`${format(
                            uncertainty.simulated_target_attainment_pct
                        )}%`}
                    />
                </div>

                <p className="muted">
                    These intervals represent simulated
                    variability conditional on the fitted
                    structural model, not guaranteed
                    real-world outcomes.
                </p>
            </section>

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            DOWNSTREAM CAUSAL EFFECTS
                        </span>
                        <h2>Infrastructure impact analysis</h2>
                    </div>

                    <Network color="#2dd4bf" />
                </div>

                <div className="table-wrapper">
                    <table>
                        <thead>
                            <tr>
                                <th>System metric</th>
                                <th>Baseline</th>
                                <th>After intervention</th>
                                <th>Absolute change</th>
                            </tr>
                        </thead>

                        <tbody>
                            {result.downstream_effects.map(
                                (effect) => (
                                    <tr key={effect.variable}>
                                        <td>{effect.label}</td>

                                        <td>
                                            {format(effect.baseline)}
                                            {" "}
                                            {effect.unit}
                                        </td>

                                        <td>
                                            {format(
                                                effect.after_intervention
                                            )}
                                            {" "}
                                            {effect.unit}
                                        </td>

                                        <td>
                                            <span
                                                className="effect-value"
                                            >
                                                {effect.absolute_change > 0
                                                    ? "+"
                                                    : ""}

                                                {format(
                                                    effect.absolute_change
                                                )}

                                                {" "}

                                                {effect.unit === "%"
                                                    ? "pp"
                                                    : effect.unit}
                                            </span>
                                        </td>
                                    </tr>
                                )
                            )}
                        </tbody>
                    </table>
                </div>
            </section>
        </>
    );
}

export default function WhatIfSimulator() {
    const [values, setValues] = useState({
        ...INITIAL_VALUES,
    });

    const [target, setTarget] = useState(40);
    const [margin, setMargin] = useState(10);

    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");

    function updateValue(variable, value) {
        setValues((previous) => ({
            ...previous,
            [variable]: value,
        }));

        setResult(null);
        setError("");
    }

    function resetControls() {
        setValues(
            Object.fromEntries(
                CONTROLS.map((control) => [
                    control.variable,
                    0,
                ])
            )
        );

        setTarget(40);
        setMargin(10);
        setResult(null);
        setError("");
    }

    function loadDemo() {
        setValues({ ...INITIAL_VALUES });
        setTarget(40);
        setMargin(10);
        setResult(null);
        setError("");
    }

    async function runSimulation() {
        setError("");
        setResult(null);

        if (
            !Number.isFinite(target) ||
            !Number.isFinite(margin) ||
            target <= 0 ||
            target > 100 ||
            margin < 0 ||
            margin >= target
        ) {
            setError(
                "Enter a valid risk target and a safety margin smaller than the target."
            );

            return;
        }

        const actions = CONTROLS.filter(
            (control) => values[control.variable] > 0
        ).map((control) => ({
            variable: control.variable,

            percent:
                values[control.variable] *
                control.direction,
        }));

        setLoading(true);

        try {
            const response =
                await simulateIntervention({
                    target_risk: target,
                    safety_margin: margin,
                    actions,
                });

            setResult(response.data);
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
                <Activity size={18} />

                <span>
                    Controlled synthetic incident replay.
                    Simulations use structural model V0
                    and a 40-minute forecast horizon.
                </span>
            </div>

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            INTERVENTION CONTROL CENTER
                        </span>

                        <h2>Configure what-if scenario</h2>

                        <p className="muted">
                            Modify system inputs and simulate
                            downstream failure risk.
                        </p>
                    </div>
                </div>

                <fieldset
                    className="simulation-fieldset"
                    disabled={loading}
                >
                    <div className="intervention-grid">
                        {CONTROLS.map((control) => (
                            <InterventionControl
                                key={control.variable}
                                control={control}
                                value={values[control.variable]}
                                onChange={(value) =>
                                    updateValue(
                                        control.variable,
                                        value
                                    )
                                }
                            />
                        ))}
                    </div>

                    <div className="risk-settings">
                        <div className="setting-field">
                            <label htmlFor="risk-target">
                                Target failure risk (%)
                            </label>

                            <input
                                id="risk-target"
                                type="number"
                                min={1}
                                max={100}
                                value={target}
                                onChange={(event) => {
                                    setTarget(
                                        event.target.valueAsNumber
                                    );
                                    setResult(null);
                                    setError("");
                                }}
                            />
                        </div>

                        <div className="setting-field">
                            <label htmlFor="safety-margin">
                                Safety margin (pp)
                            </label>

                            <input
                                id="safety-margin"
                                type="number"
                                min={0}
                                max={99}
                                value={margin}
                                onChange={(event) => {
                                    setMargin(
                                        event.target.valueAsNumber
                                    );
                                    setResult(null);
                                    setError("");
                                }}
                            />
                        </div>
                    </div>

                    <div className="simulation-actions">
                        <button
                            className="primary-button"
                            onClick={runSimulation}
                        >
                            <Play size={18} />

                            {loading
                                ? "Simulating..."
                                : "Run Causal Simulation"}
                        </button>

                        <button
                            className="refresh-button"
                            onClick={loadDemo}
                        >
                            Load Demo Scenario
                        </button>

                        <button
                            className="refresh-button"
                            onClick={resetControls}
                        >
                            <RotateCcw size={17} />
                            Reset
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
                    <Activity
                        size={36}
                        color="#2dd4bf"
                        className="spinning"
                    />

                    <h2>Executing causal simulation</h2>

                    <p className="muted">
                        Propagating interventions through
                        learned structural mechanisms...
                    </p>
                </section>
            )}

            {result && (
                <SimulationResults result={result} />
            )}

            {!result && !loading && !error && (
                <section className="panel simulation-loading">
                    <Activity
                        size={34}
                        color="#64748b"
                    />

                    <h2>Ready for causal simulation</h2>

                    <p className="muted">
                        Configure an intervention and click
                        Run Causal Simulation to generate
                        AI predictions.
                    </p>
                </section>
            )}
        </>
    );
}
