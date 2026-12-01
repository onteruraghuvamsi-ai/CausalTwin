
import { useEffect, useRef, useState } from "react";

import {
    ReactFlow,
    Background,
    Controls,
    MiniMap,
    MarkerType,
    Position,
    BaseEdge,
    useNodesState,
} from "@xyflow/react";

import {
    Network,
    GitBranch,
    AlertTriangle,
    Info,
} from "lucide-react";

import { getGraphVersion } from "../api";

import "@xyflow/react/dist/style.css";

const positions = {
    request_rate: { x: 0, y: 0 },
    cpu_capacity: { x: 0, y: 150 },
    db_capacity: { x: 0, y: 300 },
    network_latency: { x: 0, y: 450 },

    cpu_usage: { x: 260, y: 0 },
    memory_usage: { x: 260, y: 220 },
    db_utilization: { x: 260, y: 440 },

    response_time: { x: 520, y: 100 },
    timeout_rate: { x: 520, y: 350 },

    service_failure: { x: 780, y: 220 },

    alert_score: { x: 1040, y: 220 },
};

const externalNodes = [
    "request_rate",
    "cpu_capacity",
    "db_capacity",
    "network_latency",
];

const formatName = (name) =>
    name.replaceAll("_", " ").replace(
        /\b\w/g,
        (letter) => letter.toUpperCase()
    );

const edgeId = (edge) =>
    `${edge.source}-${edge.target}-${edge.lag}`;

function nodeColor(name) {
    if (externalNodes.includes(name)) return "#2dd4bf";
    if (name === "service_failure") return "#f87171";
    if (name === "alert_score") return "#94a3b8";

    return "#60a5fa";
}

function createNodes(graph) {
    return graph.nodes.map((name, index) => ({
        id: name,

        position: positions[name] || {
            x: 250,
            y: index * 100,
        },

        data: {
            label: formatName(name),
        },

        sourcePosition: Position.Right,
        targetPosition: Position.Left,

        style: {
            background: "#142034",
            border: `1.5px solid ${nodeColor(name)}`,
            color: nodeColor(name),
            borderRadius: 12,
            width: 175,
            padding: 16,
            fontSize: 13,
            fontWeight: 600,
        },
    }));
}

function TemporalEdge({
    id,
    source,
    target,
    sourceX,
    sourceY,
    targetX,
    targetY,
    data,
    markerEnd,
    style,
}) {
    const lag = data?.lag || 1;
    const offset = (lag - 1) * 30;

    let path;

    if (source === target) {
        const height = 60 + lag * 25;

        path = `
      M ${sourceX} ${sourceY}
      C ${sourceX + 80} ${sourceY - height},
        ${targetX - 80} ${targetY - height},
        ${targetX} ${targetY}
    `;
    } else {
        const distance = Math.max(
            70,
            Math.abs(targetX - sourceX) * 0.45
        );

        path = `
      M ${sourceX} ${sourceY}
      C ${sourceX + distance} ${sourceY - offset},
        ${targetX - distance} ${targetY - offset},
        ${targetX} ${targetY}
    `;
    }

    return (
        <BaseEdge
            id={id}
            path={path}
            markerEnd={markerEnd}
            style={style}
            interactionWidth={22}
        />
    );
}

const edgeTypes = {
    temporal: TemporalEdge,
};

function createEdges(edges, selectedId) {
    return edges.map((edge) => {
        const color =
            edge.strength >= 0 ? "#2dd4bf" : "#f87171";

        const selected = edgeId(edge) === selectedId;

        return {
            id: edgeId(edge),
            source: edge.source,
            target: edge.target,

            type: "temporal",

            data: edge,

            markerEnd: {
                type: MarkerType.ArrowClosed,
                color,
                width: 18,
                height: 18,
            },

            style: {
                stroke: color,

                strokeWidth: selected
                    ? 4
                    : 1 + Math.abs(edge.strength) * 3,

                opacity: selected ? 1 : 0.75,

                strokeDasharray:
                    edge.observation_status === "change_pending"
                        ? "6 5"
                        : undefined,
            },
        };
    });
}

function GraphMetric({ label, value }) {
    return (
        <div className="graph-metric">
            <span>{label}</span>
            <strong>{value}</strong>
        </div>
    );
}

function GraphExplorer({ graph }) {
    const [minimumStrength, setMinimumStrength] =
        useState(0.1);

    const [showSelfLinks, setShowSelfLinks] =
        useState(false);

    const [direction, setDirection] =
        useState("all");

    const [selection, setSelection] =
        useState(null);

    const inspectorRef = useRef(null);

    function inspectRelationship(edge) {
        setSelection({
            type: "edge",
            id: edgeId(edge),
            revealInspector: true,
        });
    }

    useEffect(() => {
        if (!selection?.revealInspector) return;
        const panel = inspectorRef.current;
        if (!panel) return;

        const reduceMotion = window.matchMedia(
            "(prefers-reduced-motion: reduce)"
        ).matches;
        panel.focus({ preventScroll: true });
        panel.scrollIntoView({
            behavior: reduceMotion ? "instant" : "smooth",
            block: "start",
        });
    }, [selection]);

    const [nodes, , onNodesChange] =
        useNodesState(createNodes(graph));

    const visibleEdges = graph.edges.filter((edge) => {
        if (
            !showSelfLinks &&
            edge.source === edge.target
        ) {
            return false;
        }

        if (
            Math.abs(edge.strength) < minimumStrength
        ) {
            return false;
        }

        if (
            direction === "positive" &&
            edge.strength <= 0
        ) {
            return false;
        }

        if (
            direction === "negative" &&
            edge.strength >= 0
        ) {
            return false;
        }

        return true;
    });

    const selectedEdge =
        selection?.type === "edge"
            ? visibleEdges.find(
                (edge) => edgeId(edge) === selection.id
            )
            : null;

    const selectedNode =
        selection?.type === "node"
            ? selection.id
            : null;

    const edges = createEdges(
        visibleEdges,
        selectedEdge ? edgeId(selectedEdge) : null
    );

    const nodeRelationships = selectedNode
        ? visibleEdges.filter(
            (edge) =>
                edge.source === selectedNode ||
                edge.target === selectedNode
        )
        : [];

    return (
        <>
            <div className="graph-stats">
                <GraphMetric
                    label="Graph version"
                    value={`V${graph.version}`}
                />

                <GraphMetric
                    label="System variables"
                    value={graph.nodes.length}
                />

                <GraphMetric
                    label="Temporal relationships"
                    value={graph.active_temporal_edges}
                />

                <GraphMetric
                    label="Pending changes"
                    value={graph.pending_changes}
                />
            </div>

            {graph.model_alignment
                ?.structural_model_review_required && (
                    <div className="warning-message">
                        <AlertTriangle size={20} />

                        <span>
                            This graph differs from the structural
                            model's training graph. Simulation
                            results remain pinned to graph V0.
                        </span>
                    </div>
                )}

            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            DISCOVERED TEMPORAL RELATIONSHIPS
                        </span>

                        <h2>Interactive causal network</h2>
                    </div>

                    <Network color="#2dd4bf" size={24} />
                </div>

                <div className="graph-toolbar">
                    <div className="graph-control">
                        <label htmlFor="edge-strength">
                            Minimum conditional strength:
                            {" "}
                            {minimumStrength.toFixed(2)}
                        </label>

                        <input
                            id="edge-strength"
                            type="range"
                            min="0"
                            max="0.9"
                            step="0.05"
                            value={minimumStrength}
                            onChange={(event) => {
                                setMinimumStrength(
                                    Number(event.target.value)
                                );
                            }}
                        />
                    </div>

                    <div className="graph-control">
                        <label htmlFor="direction">
                            Relationship direction
                        </label>

                        <select
                            id="direction"
                            value={direction}
                            onChange={(event) =>
                                setDirection(event.target.value)
                            }
                        >
                            <option value="all">
                                All relationships
                            </option>

                            <option value="positive">
                                Positive only
                            </option>

                            <option value="negative">
                                Negative only
                            </option>
                        </select>
                    </div>

                    <label className="graph-checkbox">
                        <input
                            type="checkbox"
                            checked={showSelfLinks}
                            onChange={(event) =>
                                setShowSelfLinks(event.target.checked)
                            }
                        />

                        Show autoregressive links
                    </label>
                </div>

                <div className="graph-legend">
                    <span>
                        <i style={{ background: "#2dd4bf" }} />
                        External inputs
                    </span>

                    <span>
                        <i style={{ background: "#60a5fa" }} />
                        Internal metrics
                    </span>

                    <span>
                        <i style={{ background: "#f87171" }} />
                        Failure outcome
                    </span>

                    <span>
                        <i style={{ background: "#94a3b8" }} />
                        Monitoring output
                    </span>
                </div>

                <div className="graph-canvas">
                    <ReactFlow
                        nodes={nodes}
                        edges={edges}
                        edgeTypes={edgeTypes}
                        onNodesChange={onNodesChange}
                        onNodeClick={(_, node) => {
                            setSelection({
                                type: "node",
                                id: node.id,
                            });
                        }}
                        onEdgeClick={(_, edge) => {
                            setSelection({
                                type: "edge",
                                id: edge.id,
                            });
                        }}
                        onPaneClick={() => setSelection(null)}
                        nodesDraggable
                        nodesConnectable={false}
                        edgesReconnectable={false}
                        deleteKeyCode={null}
                        fitView
                        fitViewOptions={{ padding: 0.15 }}
                        minZoom={0.2}
                        maxZoom={2}
                        colorMode="dark"
                    >
                        <Background
                            color="#334155"
                            gap={24}
                            size={1}
                        />

                        <Controls showInteractive={false} />

                        <MiniMap
                            nodeColor={(node) => nodeColor(node.id)}
                            maskColor="rgba(8,14,27,0.65)"
                            pannable
                            zoomable
                        />
                    </ReactFlow>
                </div>

                <div className="graph-legend">
                    <span>
                        <i style={{ background: "#2dd4bf" }} />
                        Positive conditional association
                    </span>

                    <span>
                        <i style={{ background: "#f87171" }} />
                        Negative conditional association
                    </span>

                    <span>Dashed line: pending change</span>
                </div>

                <p className="muted">
                    Showing {visibleEdges.length} of
                    {" "}
                    {graph.edges.length} temporal relationships.
                    Click a node or arrow to inspect its evidence.
                </p>
            </section>

            <section
                className="panel"
                ref={inspectorRef}
                id="relationship-inspector"
                tabIndex={-1}
                aria-labelledby="relationship-inspector-heading"
                style={{ scrollMarginTop: "100px" }}
            >
                <div className="panel-heading">
                    <h2 id="relationship-inspector-heading">Relationship inspector</h2>
                    <Info size={21} color="#60a5fa" />
                </div>

                {selectedEdge ? (
                    <>
                        <h3 className="inspector-title">
                            {formatName(selectedEdge.source)}
                            {" → "}
                            {formatName(selectedEdge.target)}
                        </h3>

                        <div className="graph-stats">
                            <GraphMetric
                                label="Conditional strength"
                                value={selectedEdge.strength.toFixed(4)}
                            />

                            <GraphMetric
                                label="Temporal lag"
                                value={`${selectedEdge.lag} min`}
                            />

                            <GraphMetric
                                label="Direction"
                                value={
                                    selectedEdge.strength > 0
                                        ? "Positive"
                                        : "Negative"
                                }
                            />

                            <GraphMetric
                                label="Historical stability"
                                value={
                                    selectedEdge.stability != null
                                        ? `${(
                                            selectedEdge.stability * 100
                                        ).toFixed(0)}%`
                                        : "Not assessed"
                                }
                            />
                        </div>

                        <p className="muted">
                            Adjusted p-value:
                            {" "}
                            {selectedEdge.adjusted_p_value != null
                                ? Number(
                                    selectedEdge.adjusted_p_value
                                ).toExponential(3)
                                : "Unavailable"}
                        </p>

                        <p className="muted">
                            Lagged Pearson correlation:
                            {" "}
                            {selectedEdge.correlation != null
                                ? Number(
                                    selectedEdge.correlation
                                ).toFixed(4)
                                : "Unavailable"}
                        </p>

                        <p className="muted">
                            Status:
                            {" "}
                            {(selectedEdge.observation_status ||
                                "retained")
                                .replaceAll("_", " ")}
                        </p>

                        <div className="notice">
                            Conditional strength and stability are
                            not causal effect sizes or probabilities
                            that a relationship is causal.
                        </div>
                    </>
                ) : selectedNode ? (
                    <>
                        <h3 className="inspector-title">
                            {formatName(selectedNode)}
                        </h3>

                        <p className="muted">
                            {nodeRelationships.length} visible
                            connected temporal relationships.
                        </p>

                        {nodeRelationships.map((edge) => (
                            <button
                                key={edgeId(edge)}
                                type="button"
                                className="relationship-button"
                                aria-controls="relationship-inspector"
                                onClick={() => inspectRelationship(edge)}
                            >
                                {formatName(edge.source)}
                                {" → "}
                                {formatName(edge.target)}
                                {" · Lag "}
                                {edge.lag}
                            </button>
                        ))}
                    </>
                ) : (
                    <p className="muted">
                        Select a node or relationship in the
                        network to explore its causal evidence.
                    </p>
                )}
            </section>

            <section className="panel">
                <div className="panel-heading">
                    <h2>Discovered relationship evidence</h2>
                    <GitBranch size={21} color="#2dd4bf" />
                </div>

                <div className="table-wrapper graph-table">
                    <table>
                        <thead>
                            <tr>
                                <th>Source</th>
                                <th>Target</th>
                                <th>Lag</th>
                                <th>Strength</th>
                                <th>Direction</th>
                                <th>Inspect</th>
                            </tr>
                        </thead>

                        <tbody>
                            {[...visibleEdges]
                                .sort(
                                    (a, b) =>
                                        Math.abs(b.strength) -
                                        Math.abs(a.strength)
                                )
                                .map((edge) => (
                                    <tr key={edgeId(edge)}>
                                        <td>{formatName(edge.source)}</td>
                                        <td>{formatName(edge.target)}</td>
                                        <td>{edge.lag} min</td>

                                        <td>
                                            {edge.strength.toFixed(4)}
                                        </td>

                                        <td
                                            className={
                                                edge.strength > 0
                                                    ? "success-text"
                                                    : "danger-text"
                                            }
                                        >
                                            {edge.strength > 0
                                                ? "Positive"
                                                : "Negative"}
                                        </td>

                                        <td>
                                            <button
                                                type="button"
                                                className="inspect-button"
                                                aria-controls="relationship-inspector"
                                                aria-label={`Inspect ${formatName(edge.source)} to ${formatName(edge.target)}, lag ${edge.lag} min`}
                                                onClick={() => inspectRelationship(edge)}
                                            >
                                                {selectedEdge && edgeId(selectedEdge) === edgeId(edge)
                                                    ? "Inspect again"
                                                    : "Inspect"}
                                            </button>
                                        </td>
                                    </tr>
                                ))}
                        </tbody>
                    </table>
                </div>
            </section>
        </>
    );
}

function GraphVersion({ version }) {
    const [graph, setGraph] = useState(null);
    const [error, setError] = useState("");

    useEffect(() => {
        let active = true;

        getGraphVersion(version)
            .then((response) => {
                if (active) setGraph(response.data);
            })
            .catch((err) => {
                if (active) {
                    setError(
                        err.response?.data?.detail ||
                        err.message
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
                Unable to load graph: {String(error)}
            </div>
        );
    }

    if (!graph) {
        return (
            <section className="panel">
                <p className="muted">
                    Loading causal graph V{version}...
                </p>
            </section>
        );
    }

    return <GraphExplorer graph={graph} />;
}

export default function CausalNetwork({ dashboard }) {
    const versions = dashboard.graph_evolution.versions;

    const latestVersion =
        versions[versions.length - 1].version;

    const [version, setVersion] =
        useState(latestVersion);

    return (
        <>
            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <span className="eyebrow">
                            DYNAMIC CAUSAL DIGITAL TWIN
                        </span>

                        <h2>Causal graph version control</h2>

                        <p className="muted">
                            Explore learned temporal relationships
                            across historical replay windows.
                        </p>
                    </div>

                    <select
                        className="version-select"
                        aria-label="Select graph version"
                        value={version}
                        onChange={(event) =>
                            setVersion(Number(event.target.value))
                        }
                    >
                        {versions.map((item) => (
                            <option
                                key={item.version}
                                value={item.version}
                            >
                                Version {item.version}
                                {item.version === latestVersion
                                    ? " — Latest"
                                    : ""}
                            </option>
                        ))}
                    </select>
                </div>
            </section>

            <GraphVersion
                key={version}
                version={version}
            />
        </>
    );
}
