
import { useEffect, useState } from "react";

import {
    Activity,
    AlertTriangle,
    GitBranch,
    Clock,
    Cpu,
    Database,
    Network,
    PlusCircle,
    MinusCircle,
    RefreshCw,
    Info,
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
} from "recharts";

import { getGraphVersion } from "../api";

const EVENT_TYPES = {
    traffic_surge: {
        label: "Traffic surge",
        icon: Activity,
        color: "#38bdf8",
    },
    cpu_shortage: {
        label: "CPU shortage",
        icon: Cpu,
        color: "#f87171",
    },
    db_bottleneck: {
        label: "Database bottleneck",
        icon: Database,
        color: "#a78bfa",
    },
    network_congestion: {
        label: "Network congestion",
        icon: Network,
        color: "#fbbf24",
    },
};

const formatName = (name) =>
    name.replaceAll("_", " ");

const format = (value, digits = 2) =>
    value == null ? "—" : Number(value).toFixed(digits);

const tooltipStyle = {
    backgroundColor: "#111c2e",
    border: "1px solid #334155",
    borderRadius: "10px",
    color: "#e2e8f0",
};

function Stat({ label, value }) {
    return (
        <div className="graph-metric">
            <span>{label}</span>
            <strong>{value}</strong>
        </div>
    );
}

function EvolutionCharts({ versions }) {
    const data = versions.map((version) => ({
        ...version,
        name: `V${version.version}`,
    }));

    return (
        <div className="dashboard-grid">
            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            DYNAMIC CAUSAL INTELLIGENCE
                        </span>
                        <h2>Graph evolution</h2>
                    </div>

                    <GitBranch color="#2dd4bf" />
                </div>

                <div className="chart-container large-chart">
                    <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={data}>
                            <CartesianGrid
                                stroke="#253247"
                                strokeDasharray="3 3"
                            />

                            <XAxis dataKey="name" stroke="#64748b" />

                            <YAxis
                                stroke="#64748b"
                                allowDecimals={false}
                                domain={[0, "auto"]}
                            />

                            <Tooltip contentStyle={tooltipStyle} />
                            <Legend />

                            <Line
                                type="linear"
                                dataKey="temporal_edges"
                                name="Temporal links"
                                stroke="#2dd4bf"
                                strokeWidth={3}
                                dot={{ r: 5 }}
                            />

                            <Line
                                type="linear"
                                dataKey="cross_variable_edges"
                                name="Cross-variable links"
                                stroke="#60a5fa"
                                strokeWidth={3}
                                dot={{ r: 5 }}
                            />

                            <Line
                                type="linear"
                                dataKey="pending_changes"
                                name="Pending changes"
                                stroke="#fbbf24"
                                strokeWidth={2}
                                strokeDasharray="5 5"
                            />
                        </LineChart>
                    </ResponsiveContainer>
                </div>
            </section>

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            RELATIONSHIP CHANGE DETECTION
                        </span>
                        <h2>Confirmed graph changes</h2>
                    </div>

                    <Activity color="#60a5fa" />
                </div>

                <div className="chart-container large-chart">
                    <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={data}>
                            <CartesianGrid
                                stroke="#253247"
                                strokeDasharray="3 3"
                            />

                            <XAxis dataKey="name" stroke="#64748b" />

                            <YAxis
                                stroke="#64748b"
                                allowDecimals={false}
                            />

                            <Tooltip contentStyle={tooltipStyle} />
                            <Legend />

                            <Bar
                                dataKey="edges_added"
                                name="Added"
                                fill="#2dd4bf"
                                radius={[5, 5, 0, 0]}
                            />

                            <Bar
                                dataKey="edges_removed"
                                name="Removed"
                                fill="#f87171"
                                radius={[5, 5, 0, 0]}
                            />

                            <Bar
                                dataKey="sign_changes"
                                name="Sign changed"
                                fill="#fbbf24"
                                radius={[5, 5, 0, 0]}
                            />
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            </section>
        </div>
    );
}

function IncidentContext({ snapshot }) {
    const context =
        snapshot.event_context?.incident_context || {};

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        INFRASTRUCTURE INCIDENT CONTEXT
                    </span>
                    <h2>Incident activity in selected window</h2>
                </div>

                <Activity color="#2dd4bf" />
            </div>

            <div className="incident-grid">
                {Object.entries(context).map(([type, item]) => {
                    const config = EVENT_TYPES[type] || {
                        label: formatName(type),
                        icon: Activity,
                        color: "#94a3b8",
                    };

                    const Icon = config.icon;

                    return (
                        <div className="incident-card" key={type}>
                            <div className="incident-heading">
                                <Icon
                                    size={23}
                                    color={config.color}
                                />

                                <span
                                    className={
                                        item.currently_active
                                            ? "incident-active"
                                            : "incident-inactive"
                                    }
                                >
                                    {item.currently_active
                                        ? "ACTIVE"
                                        : "INACTIVE"}
                                </span>
                            </div>

                            <h3>{config.label}</h3>

                            <strong style={{ color: config.color }}>
                                {format(item.active_fraction_pct, 1)}%
                            </strong>

                            <div className="incident-progress">
                                <div
                                    style={{
                                        width: `${item.active_fraction_pct}%`,
                                        background: config.color,
                                    }}
                                />
                            </div>

                            <p className="muted">
                                {item.active_minutes} active minutes
                                in this observation window.
                            </p>
                        </div>
                    );
                })}
            </div>

            <p className="muted">
                Active status refers to the end of the
                selected historical observation window,
                not current production infrastructure.
            </p>
        </section>
    );
}

function GraphChanges({ snapshot }) {
    const changes = snapshot.confirmed_changes || [];

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        CAUSAL CHANGE AUDIT TRAIL
                    </span>

                    <h2>
                        Confirmed changes in V{snapshot.version}
                    </h2>
                </div>

                <GitBranch color="#2dd4bf" />
            </div>

            {changes.length === 0 ? (
                <div className="notice">
                    <Info size={18} />
                    No confirmed graph changes in this version.
                </div>
            ) : (
                <div className="table-wrapper">
                    <table>
                        <thead>
                            <tr>
                                <th>Change</th>
                                <th>Source</th>
                                <th>Target</th>
                                <th>Lag</th>
                                <th>Previous strength</th>
                                <th>New strength</th>
                            </tr>
                        </thead>

                        <tbody>
                            {changes.map((change, index) => (
                                <tr key={index}>
                                    <td>
                                        <span
                                            className={`change-status ${change.change_type}`}
                                        >
                                            {change.change_type === "added" ? (
                                                <PlusCircle size={15} />
                                            ) : change.change_type === "removed" ? (
                                                <MinusCircle size={15} />
                                            ) : (
                                                <RefreshCw size={15} />
                                            )}

                                            {formatName(change.change_type)}
                                        </span>
                                    </td>

                                    <td>{formatName(change.source)}</td>
                                    <td>{formatName(change.target)}</td>
                                    <td>{change.lag} min</td>
                                    <td>{format(change.old_strength, 4)}</td>
                                    <td>{format(change.new_strength, 4)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            )}

            <p className="muted">
                Relationship changes must persist across
                consecutive discovery windows before being
                confirmed. They do not by themselves establish
                changes in true causal mechanisms.
            </p>
        </section>
    );
}

function EventTimeline({ snapshot }) {
    const [filter, setFilter] = useState("all");
    const [status, setStatus] = useState("all");
    const [limit, setLimit] = useState(20);

    const events =
        snapshot.event_context?.event_records || [];

    const filtered = events
        .filter(
            (event) =>
                (filter === "all" || event.event_type === filter) &&
                (status === "all" || event.status === status)
        )
        .sort(
            (a, b) => b.timestamp.localeCompare(a.timestamp)
        );

    const eventTypes = [
        ...new Set(events.map((event) => event.event_type)),
    ].sort();

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <span className="eyebrow">
                        HETEROGENEOUS EVENT INGESTION
                    </span>
                    <h2>Infrastructure event timeline</h2>
                </div>

                <Clock color="#60a5fa" />
            </div>

            <div className="graph-toolbar">
                <div className="graph-control">
                    <label htmlFor="event-type">Incident type</label>

                    <select
                        id="event-type"
                        value={filter}
                        onChange={(event) => {
                            setFilter(event.target.value);
                            setLimit(20);
                        }}
                    >
                        <option value="all">All incidents</option>

                        {eventTypes.map((type) => (
                            <option key={type} value={type}>
                                {EVENT_TYPES[type]?.label ||
                                    formatName(type)}
                            </option>
                        ))}
                    </select>
                </div>

                <div className="graph-control">
                    <label htmlFor="event-status">Event status</label>

                    <select
                        id="event-status"
                        value={status}
                        onChange={(event) => {
                            setStatus(event.target.value);
                            setLimit(20);
                        }}
                    >
                        <option value="all">All statuses</option>
                        <option value="START">Started</option>
                        <option value="END">Ended</option>
                    </select>
                </div>
            </div>

            <p className="muted">
                Showing {Math.min(limit, filtered.length)} of
                {" "}{filtered.length} matching events.
                New events recorded for graph V{snapshot.version}.
            </p>

            <div className="event-timeline">
                {filtered.slice(0, limit).map((event, index) => {
                    const config = EVENT_TYPES[event.event_type] || {
                        label: formatName(event.event_type),
                        icon: Activity,
                        color: "#94a3b8",
                    };

                    const Icon = config.icon;

                    return (
                        <div
                            className="timeline-event"
                            key={`${event.timestamp}-${event.event_type}-${index}`}
                        >
                            <div
                                className="timeline-icon"
                                style={{ color: config.color }}
                            >
                                <Icon size={20} />
                            </div>

                            <div className="timeline-description">
                                <strong>{config.label}</strong>

                                <span>
                                    {event.timestamp.replace("T", " ")}
                                </span>
                            </div>

                            <span
                                className={
                                    event.status === "START"
                                        ? "event-start"
                                        : "event-end"
                                }
                            >
                                {event.status === "START"
                                    ? "INCIDENT STARTED"
                                    : "INCIDENT ENDED"}
                            </span>
                        </div>
                    );
                })}

                {filtered.length === 0 && (
                    <p className="muted">
                        No matching events found.
                    </p>
                )}
            </div>

            {filtered.length > limit && (
                <button
                    className="refresh-button"
                    onClick={() => setLimit((previous) => previous + 20)}
                >
                    Load more events
                </button>
            )}
        </section>
    );
}

function VersionDetails({ version }) {
    const [snapshot, setSnapshot] = useState(null);
    const [error, setError] = useState("");

    useEffect(() => {
        let active = true;

        getGraphVersion(version)
            .then((response) => {
                if (active) setSnapshot(response.data);
            })
            .catch((err) => {
                if (active) {
                    setError(
                        String(err.response?.data?.detail || err.message)
                    );
                }
            });

        return () => {
            active = false;
        };
    }, [version]);

    if (error) {
        return (
            <div className="warning-message">
                <AlertTriangle size={20} />
                {error}
            </div>
        );
    }

    if (!snapshot) {
        return (
            <section className="panel">
                <p className="muted">
                    Loading graph V{version} and event context...
                </p>
            </section>
        );
    }

    return (
        <>
            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            HISTORICAL OBSERVATION WINDOW
                        </span>
                        <h2>Graph version V{snapshot.version}</h2>
                    </div>

                    <Clock color="#60a5fa" />
                </div>

                <p className="muted">
                    {snapshot.window_start}
                    {" — "}
                    {snapshot.window_end}
                </p>

                <div className="graph-stats">
                    <Stat
                        label="Window observations"
                        value={snapshot.window_observations}
                    />

                    <Stat
                        label="Temporal relationships"
                        value={snapshot.active_temporal_edges}
                    />

                    <Stat
                        label="Pending changes"
                        value={snapshot.pending_changes}
                    />

                    <Stat
                        label="New system events"
                        value={snapshot.event_context.new_events}
                    />
                </div>

                {snapshot.model_alignment
                    ?.structural_model_review_required ? (
                    <div className="warning-message">
                        <AlertTriangle size={20} />

                        Structural model review required.
                        The discovered graph differs from V0.
                        Intervention simulations remain pinned
                        to the original trained model.
                    </div>
                ) : (
                    <div className="success-message">
                        <GitBranch size={18} />
                        Graph signature matches the training graph.
                    </div>
                )}
            </section>

            <IncidentContext snapshot={snapshot} />

            <GraphChanges snapshot={snapshot} />

            <EventTimeline snapshot={snapshot} />
        </>
    );
}

export default function EventMonitor({ dashboard }) {
    const versions = dashboard.graph_evolution.versions;
    const latest = versions[versions.length - 1];

    const [version, setVersion] = useState(latest.version);

    const totalEvents = versions.reduce(
        (sum, item) => sum + item.new_events,
        0
    );

    const totalChanges = versions.reduce(
        (sum, item) =>
            sum +
            item.edges_added +
            item.edges_removed +
            item.sign_changes,
        0
    );

    return (
        <>
            <div className="notice">
                <Activity size={19} />

                Chronological synthetic stream replay.
                Historical events and versioned causal
                discovery results.
            </div>

            <div className="graph-stats">
                <Stat
                    label="Integrated system events"
                    value={totalEvents}
                />

                <Stat
                    label="Graph versions"
                    value={versions.length}
                />

                <Stat
                    label="Confirmed graph changes"
                    value={totalChanges}
                />

                <Stat
                    label="Latest pending changes"
                    value={latest.pending_changes}
                />
            </div>

            <EvolutionCharts versions={versions} />

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            CAUSAL GRAPH VERSION HISTORY
                        </span>

                        <h2>Historical graph snapshots</h2>
                    </div>

                    <GitBranch color="#2dd4bf" />
                </div>

                <div className="table-wrapper">
                    <table>
                        <thead>
                            <tr>
                                <th>Version</th>
                                <th>Temporal links</th>
                                <th>Added</th>
                                <th>Removed</th>
                                <th>Sign changes</th>
                                <th>Events</th>
                                <th>Explore</th>
                            </tr>
                        </thead>

                        <tbody>
                            {versions.map((item) => (
                                <tr
                                    key={item.version}
                                    className={
                                        version === item.version
                                            ? "selected-version"
                                            : ""
                                    }
                                >
                                    <td>V{item.version}</td>
                                    <td>{item.temporal_edges}</td>
                                    <td>{item.edges_added}</td>
                                    <td>{item.edges_removed}</td>
                                    <td>{item.sign_changes}</td>
                                    <td>{item.new_events}</td>

                                    <td>
                                        <button
                                            className="inspect-button"
                                            onClick={() => setVersion(item.version)}
                                        >
                                            Explore
                                        </button>
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </section>

            <section className="panel">
                <div className="panel-heading">
                    <h2>Select observation window</h2>

                    <select
                        className="version-select"
                        aria-label="Select observation window"
                        value={version}
                        onChange={(event) =>
                            setVersion(Number(event.target.value))
                        }
                    >
                        {versions.map((item) => (
                            <option key={item.version} value={item.version}>
                                Version {item.version}
                                {item.version === latest.version
                                    ? " — Latest"
                                    : ""}
                            </option>
                        ))}
                    </select>
                </div>
            </section>

            <VersionDetails
                key={version}
                version={version}
            />
        </>
    );
}
