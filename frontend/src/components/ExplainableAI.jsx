
import { useState } from "react";

import {
    BrainCircuit,
    ShieldCheck,
    AlertTriangle,
    CheckCircle2,
    ArrowRight,
    Network,
    Activity,
    Info,
} from "lucide-react";

const format = (value, digits = 2) =>
    value == null ? "—" : Number(value).toFixed(digits);

const nameOf = (value) =>
    value.replaceAll("_", " ").replace(
        /\b\w/g,
        (letter) => letter.toUpperCase()
    );

function Stat({ label, value }) {
    return (
        <div className="graph-metric">
            <span>{label}</span>
            <strong>{value}</strong>
        </div>
    );
}

function CausalPaths({ report }) {
    const [selected, setSelected] = useState(0);

    const paths = (report.causal_paths || []).flatMap(
        (group) =>
            group.paths.map((path) => ({
                ...path,
                action: group.action,
            }))
    );

    const totalPaths = (report.causal_paths || []).reduce(
        (sum, group) => sum + group.path_count,
        0
    );

    const activeIndex =
        selected < paths.length ? selected : 0;

    const path = paths[activeIndex];

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        CAUSAL PROPAGATION INTELLIGENCE
                    </span>

                    <h2>Why does this intervention work?</h2>
                </div>

                <Network color="#2dd4bf" size={25} />
            </div>

            <p className="muted">
                Discovered candidate paths connecting the
                intervention to service failure.
            </p>

            <div className="graph-stats">
                <Stat
                    label="Candidate causal paths"
                    value={totalPaths}
                />

                <Stat
                    label="Displayed paths"
                    value={paths.length}
                />

                <Stat
                    label="Selected path lag"
                    value={
                        path
                            ? `${path.total_lag_minutes} min`
                            : "—"
                    }
                />

                <Stat
                    label="Minimum edge stability"
                    value={
                        path
                            ? `${format(
                                path.minimum_edge_stability * 100,
                                0
                            )}%`
                            : "—"
                    }
                />
            </div>

            {!path ? (
                <p className="muted">
                    No intervention propagation paths available.
                </p>
            ) : (
                <>
                    <select
                        className="version-select path-select"
                        aria-label="Select causal propagation path"
                        value={activeIndex}
                        onChange={(event) =>
                            setSelected(Number(event.target.value))
                        }
                    >
                        {paths.map((item, index) => (
                            <option key={index} value={index}>
                                Path {index + 1}: {item.path}
                            </option>
                        ))}
                    </select>

                    <div className="causal-path-flow">
                        {path.nodes.map((node, index) => (
                            <div
                                className="causal-path-step"
                                key={`${node}-${index}`}
                            >
                                <div
                                    className={
                                        node === "service_failure"
                                            ? "path-node failure-node"
                                            : index === 0
                                                ? "path-node input-node"
                                                : "path-node"
                                    }
                                >
                                    <Activity size={19} />

                                    <span>{nameOf(node)}</span>
                                </div>

                                {index < path.nodes.length - 1 && (
                                    <div className="path-arrow">
                                        <span>
                                            {path.edge_evidence[index].lag}m
                                        </span>

                                        <ArrowRight size={23} />
                                    </div>
                                )}
                            </div>
                        ))}
                    </div>

                    <div className="table-wrapper">
                        <table>
                            <thead>
                                <tr>
                                    <th>Source</th>
                                    <th>Target</th>
                                    <th>Lag</th>
                                    <th>Conditional strength</th>
                                    <th>Stability</th>
                                </tr>
                            </thead>

                            <tbody>
                                {path.edge_evidence.map(
                                    (edge, index) => (
                                        <tr key={index}>
                                            <td>{nameOf(edge.source)}</td>
                                            <td>{nameOf(edge.target)}</td>
                                            <td>{edge.lag} min</td>

                                            <td
                                                className={
                                                    edge.conditional_strength > 0
                                                        ? "success-text"
                                                        : "danger-text"
                                                }
                                            >
                                                {format(
                                                    edge.conditional_strength,
                                                    4
                                                )}
                                            </td>

                                            <td>
                                                {format(
                                                    edge.stability * 100,
                                                    0
                                                )}%
                                            </td>
                                        </tr>
                                    )
                                )}
                            </tbody>
                        </table>
                    </div>
                </>
            )}

            <p className="muted">
                Candidate paths represent graph-supported
                mechanisms, not independently proven
                path-specific causal effects.
            </p>
        </section>
    );
}

function UncertaintyPanel({ uncertainty }) {
    const risk = uncertainty.intervention_mean_risk_pct;
    const low = uncertainty.risk_p05_pct;
    const high = uncertainty.risk_p95_pct;
    const target = uncertainty.target_risk_pct;

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        CONFIDENCE AND UNCERTAINTY
                    </span>

                    <h2>Intervention risk distribution</h2>
                </div>

                <ShieldCheck color="#2dd4bf" size={25} />
            </div>

            <div className="graph-stats">
                <Stat
                    label="Mean predicted risk"
                    value={`${format(risk)}%`}
                />

                <Stat
                    label="Risk P05"
                    value={`${format(low)}%`}
                />

                <Stat
                    label="Risk P95"
                    value={`${format(high)}%`}
                />

                <Stat
                    label="Monte Carlo paths"
                    value={uncertainty.monte_carlo_paths}
                />
            </div>

            <div className="uncertainty-chart">
                <div className="uncertainty-axis">
                    <div
                        className="uncertainty-band"
                        style={{
                            left: `${low}%`,
                            width: `${Math.max(high - low, 0.2)}%`,
                        }}
                    />

                    <div
                        className="risk-marker"
                        style={{ left: `${risk}%` }}
                        title={`Mean risk: ${format(risk)}%`}
                    />

                    <div
                        className="target-marker"
                        style={{ left: `${target}%` }}
                        title={`Target risk: ${format(target)}%`}
                    />
                </div>

                <div className="uncertainty-ticks">
                    {[0, 25, 50, 75, 100].map((tick) => (
                        <span key={tick}>{tick}%</span>
                    ))}
                </div>

                <div className="graph-legend">
                    <span>
                        <i style={{ background: "#14b8a6" }} />
                        Simulated P05–P95 interval
                    </span>

                    <span>
                        <i style={{ background: "#ffffff" }} />
                        Mean risk
                    </span>

                    <span>
                        <i style={{ background: "#fbbf24" }} />
                        Risk target
                    </span>
                </div>
            </div>

            <div className="graph-stats">
                <Stat
                    label="Conservative risk"
                    value={`${format(
                        uncertainty.conservative_risk_pct
                    )}%`}
                />

                <Stat
                    label="Risk target"
                    value={`${format(target)}%`}
                />

                <Stat
                    label="Safety margin"
                    value={`${format(
                        uncertainty.safety_margin_pp
                    )} pp`}
                />

                <Stat
                    label="Simulated target attainment"
                    value={`${format(
                        uncertainty.simulated_target_attainment_pct,
                        0
                    )}%`}
                />
            </div>

            <p className="muted">
                Uncertainty intervals describe variability
                conditional on the fitted model. They are
                not calibrated guarantees of real-world
                intervention success.
            </p>
        </section>
    );
}

function DownstreamEffects({ effects }) {
    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        INTERVENTION IMPACT
                    </span>

                    <h2>Downstream system effects</h2>
                </div>

                <Activity color="#60a5fa" />
            </div>

            <div className="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>System metric</th>
                            <th>Baseline</th>
                            <th>After intervention</th>
                            <th>Change</th>
                        </tr>
                    </thead>

                    <tbody>
                        {effects.map((effect) => (
                            <tr key={effect.variable}>
                                <td>{effect.label}</td>

                                <td>
                                    {format(effect.baseline)}
                                    {" "}
                                    {effect.unit}
                                </td>

                                <td>
                                    {format(effect.after_intervention)}
                                    {" "}
                                    {effect.unit}
                                </td>

                                <td>
                                    {effect.absolute_change > 0
                                        ? "+"
                                        : ""}

                                    {format(effect.absolute_change)}
                                    {" "}

                                    {effect.unit === "%"
                                        ? "pp"
                                        : effect.unit}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </section>
    );
}

export default function ExplainableAI({
    report,
    isLatest = false,
}) {
    if (!report) {
        return (
            <section className="panel">
                <p>No explanation report available.</p>
            </section>
        );
    }

    const checks = Object.entries(report.checks || {});

    const passedChecks = checks.filter(
        ([, value]) => value === true
    ).length;

    return (
        <>
            <div className="notice">
                <Info size={19} />

                <span>
                    {isLatest
                        ? "Explanation of the latest optimizer execution."
                        : "Saved explanation from the default benchmark."}
                    {" "}
                    Synthetic incident replay using model V0.
                </span>
            </div>

            <section className="panel recommendation">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            EVIDENCE-BASED AI DECISION
                        </span>

                        <h2>
                            {report.recommendation ||
                                "No feasible intervention"}
                        </h2>
                    </div>

                    <BrainCircuit color="#2dd4bf" size={32} />
                </div>

                <div className="optimizer-explanation">
                    <BrainCircuit color="#2dd4bf" />

                    <div>
                        <h3>AI-generated explanation</h3>
                        <p>{report.explanation}</p>
                    </div>
                </div>
            </section>

            {report.uncertainty && (
                <>
                    <CausalPaths report={report} />

                    <UncertaintyPanel
                        uncertainty={report.uncertainty}
                    />

                    <DownstreamEffects
                        effects={report.downstream_effects || []}
                    />
                </>
            )}

            {checks.length > 0 && (
                <section className="panel">
                    <div className="panel-heading">
                        <h2>Decision verification</h2>

                        <ShieldCheck color="#2dd4bf" />
                    </div>

                    <div className="graph-stats">
                        <Stat
                            label="Verification checks passed"
                            value={`${passedChecks}/${checks.length}`}
                        />

                        <Stat
                            label="Intervention cost"
                            value={`${format(
                                report.intervention_cost,
                                0
                            )} units`}
                        />
                    </div>

                    {checks.map(([name, value]) => (
                        <div className="safeguard-item" key={name}>
                            {value ? (
                                <CheckCircle2
                                    size={19}
                                    color="#2dd4bf"
                                />
                            ) : (
                                <AlertTriangle
                                    size={19}
                                    color="#fbbf24"
                                />
                            )}

                            {nameOf(name)}

                            <span
                                className={
                                    value
                                        ? "verification-pass"
                                        : "verification-fail"
                                }
                            >
                                {value ? "PASSED" : "FAILED"}
                            </span>
                        </div>
                    ))}
                </section>
            )}

            {Object.entries(
                report.training_range_warnings || {}
            ).map(([variable, warning]) => (
                <div className="warning-message" key={variable}>
                    <AlertTriangle size={19} />

                    {nameOf(variable)}:
                    {" "}
                    {format(warning.outside_training_range_pct)}%
                    outside observed training ranges.
                </div>
            ))}

            {(report.limitations || []).length > 0 && (
                <section className="panel">
                    <div className="panel-heading">
                        <h2>Scientific transparency</h2>

                        <Info color="#60a5fa" />
                    </div>

                    {report.limitations.map((limitation, index) => (
                        <div className="limitation-item" key={index}>
                            <Info size={17} />
                            <span>{limitation}</span>
                        </div>
                    ))}
                </section>
            )}
        </>
    );
}
