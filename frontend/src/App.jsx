import ModelManagement from "./components/ModelManagement.jsx";
import AdaptiveIntelligence from "./components/AdaptiveIntelligence.jsx";
import EventMonitor from "./components/EventMonitor.jsx";
import ExplainableAI from "./components/ExplainableAI.jsx";
import AIOptimizer from "./components/AIOptimizer.jsx";
import WhatIfSimulator from "./components/WhatIfSimulator.jsx";
import CausalNetwork from "./components/CausalNetwork.jsx";
import { useEffect, useState } from "react";

import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  BrainCircuit,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  GitBranch,
  LayoutDashboard,
  Network,
  RefreshCw,
  Server,
  ShieldCheck,
  SlidersHorizontal,
  Target,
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

import {
  getHealth,
  getDashboard,
  getTelemetry,
} from "./api";

import "./App.css";

const format = (value, digits = 2) =>
  Number.isFinite(Number(value)) && value != null
    ? Number(value).toFixed(digits)
    : "—";

const tooltipStyle = {
  backgroundColor: "#111c2e",
  border: "1px solid #334155",
  borderRadius: "10px",
  color: "#e2e8f0",
};

function MetricCard({
  title,
  value,
  subtitle,
  icon: Icon,
  color = "teal",
}) {
  return (
    <div className={`metric-card ${color}`}>
      <div className="metric-top">
        <div className="metric-icon">
          <Icon size={22} />
        </div>
      </div>

      <p className="metric-label">{title}</p>
      <h2>{value}</h2>
      <p className="metric-subtitle">{subtitle}</p>
    </div>
  );
}

function Sidebar({ page, setPage }) {
  const navigation = [
    {
      name: "Overview",
      icon: LayoutDashboard,
      available: true,
    },
    {
      name: "Causal Network",
      icon: Network,
      available: true,
    },
    {
      name: "What-if Simulator",
      icon: SlidersHorizontal,
      available: true,
    },
    {
      name: "AI Optimizer",
      icon: Target,
      available: true,
    },
    {
      name: "Explainable AI",
      icon: BrainCircuit,
      available: true,
    },
    {
      name: "Event Monitor",
      icon: Activity,
      available: true,
    },
    {
      name: "Adaptive Intelligence",
      icon: BrainCircuit,
      available: true,
    },
    {
      name: "Model Management",
      icon: BrainCircuit,
      available: true,
    },
    {
      name: "Scientific Analytics",
      icon: BarChart3,
      available: true,
    },
  ];

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-icon">
          <BrainCircuit size={29} />
        </div>

        <div>
          <h2>CausalTwin</h2>
          <p>INTELLIGENCE PLATFORM</p>
        </div>
      </div>

      <div className="workspace">
        <span>WORKSPACE</span>
        <p>Cloud Infrastructure</p>
      </div>

      <div className="nav-heading">PLATFORM</div>

      <nav>
        {navigation.map((item) => {
          const Icon = item.icon;

          return (
            <button
              key={item.name}
              disabled={!item.available}
              className={
                page === item.name
                  ? "nav-item active"
                  : "nav-item"
              }
              onClick={() => setPage(item.name)}
            >
              <Icon size={19} />
              <span>{item.name}</span>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div className="project-label">
          <GitBranch size={16} />
          SNH-AI-01
        </div>
        <p>SpectoV National Hackathon</p>
        <small>Artificial Intelligence Track</small>
      </div>
    </aside>
  );
}

function Recommendation({ optimization }) {
  const recommendation = optimization?.recommendation;

  if (!recommendation) {
    return (
      <section className="panel">
        <h2>No feasible intervention found</h2>
        <p>Human review is required.</p>
      </section>
    );
  }

  const before = optimization.baseline.mean_risk_pct;
  const after = recommendation.mean_risk_pct;

  return (
    <section className="panel recommendation">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">CAUSAL AI RECOMMENDATION</span>
          <h2>{recommendation.intervention}</h2>
        </div>
        <ShieldCheck size={28} color="#2dd4bf" />
      </div>

      <p className="muted">
        Minimum weighted-cost feasible action within
        the configured intervention search grid.
      </p>

      <div className="risk-comparison">
        <div>
          <span>Baseline risk</span>
          <h2 className="danger-text">
            {format(before)}%
          </h2>
        </div>

        <ArrowRight size={27} color="#64748b" />

        <div>
          <span>Predicted risk</span>
          <h2 className="success-text">
            {format(after)}%
          </h2>
        </div>
      </div>

      <div className="recommendation-stats">
        <div>
          <span>Risk reduction</span>
          <strong>
            {format(recommendation.risk_reduction_pp)} pp
          </strong>
        </div>
        <div>
          <span>Conservative risk</span>
          <strong>
            {format(recommendation.conservative_risk_pct)}%
          </strong>
        </div>
        <div>
          <span>Cost score</span>
          <strong>{format(recommendation.cost, 0)}</strong>
        </div>
      </div>

      <div className="success-message">
        <CheckCircle2 size={18} />
        {recommendation.target_satisfied
          ? "Model-estimated risk target satisfied"
          : "Risk target not satisfied"}
      </div>

      <p className="muted small">
        Saved controlled-scenario result. Not a guarantee
        of production infrastructure performance.
      </p>
    </section>
  );
}

function TelemetryPanel({ telemetry }) {
  const data = telemetry.metrics.map((row) => ({
    ...row,
    time: row.timestamp.slice(11, 16),
  }));

  return (
    <section className="panel">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">INFRASTRUCTURE TELEMETRY</span>
          <h2>Resource utilization</h2>
        </div>
        <Activity size={22} color="#2dd4bf" />
      </div>

      <p className="muted">
        Last {telemetry.record_count} historical observations
      </p>

      <div className="chart-container">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <CartesianGrid
              stroke="#253247"
              strokeDasharray="3 3"
            />
            <XAxis
              dataKey="time"
              stroke="#64748b"
              tick={{ fontSize: 11 }}
              minTickGap={28}
            />
            <YAxis
              domain={[0, 100]}
              stroke="#64748b"
              tick={{ fontSize: 11 }}
              unit="%"
            />
            <Tooltip contentStyle={tooltipStyle} />
            <Legend />

            <Line
              type="monotone"
              dataKey="cpu_usage"
              name="CPU"
              stroke="#38bdf8"
              strokeWidth={2}
              dot={false}
            />

            <Line
              type="monotone"
              dataKey="memory_usage"
              name="Memory"
              stroke="#2dd4bf"
              strokeWidth={2}
              dot={false}
            />

            <Line
              type="monotone"
              dataKey="db_utilization"
              name="Database"
              stroke="#a78bfa"
              strokeWidth={2}
              dot={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}

function ValidationChart({ evaluation }) {
  const data = evaluation.map((row) => ({
    scenario: row.scenario.replaceAll("_", " "),
    predicted: Number(row.predicted_risk_pct.toFixed(2)),
    reference: Number(row.oracle_risk_pct.toFixed(2)),
  }));

  return (
    <section className="panel">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">SCIENTIFIC VALIDATION</span>
          <h2>Intervention prediction accuracy</h2>
        </div>
        <BarChart3 color="#60a5fa" size={23} />
      </div>

      <p className="muted">
        Learned causal twin vs. synthetic simulator reference
      </p>

      <div className="chart-container large-chart">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data}>
            <CartesianGrid
              stroke="#253247"
              strokeDasharray="3 3"
            />

            <XAxis
              dataKey="scenario"
              stroke="#64748b"
              tick={{ fontSize: 11 }}
              interval={0}
            />

            <YAxis
              domain={[0, 100]}
              stroke="#64748b"
              unit="%"
            />

            <Tooltip contentStyle={tooltipStyle} />
            <Legend />

            <Bar
              dataKey="predicted"
              name="AI prediction"
              fill="#38bdf8"
              radius={[5, 5, 0, 0]}
            />

            <Bar
              dataKey="reference"
              name="Simulator reference"
              fill="#14b8a6"
              radius={[5, 5, 0, 0]}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}

function Overview({ dashboard, telemetry }) {
  const model = dashboard.failure_prediction;
  const validation = dashboard.intervention_validation;
  const optimization = dashboard.optimization;
  const versions = dashboard.graph_evolution.versions;
  const latestGraph = versions[versions.length - 1];

  return (
    <>
      <div className="notice">
        <Activity size={18} />
        <span>
          Synthetic infrastructure replay ·
          Saved incident benchmark and historical telemetry
        </span>
      </div>

      {latestGraph.model_review_required && (
        <div className="warning-message">
          <AlertTriangle size={20} />
          <span>
            Graph V{latestGraph.version} differs from the
            structural model's training graph. Simulations
            remain pinned to the original model.
          </span>
        </div>
      )}

      <div className="metrics-grid">
        <MetricCard
          title="Baseline failure risk"
          value={`${format(
            optimization.baseline.mean_risk_pct
          )}%`}
          subtitle="Controlled incident benchmark"
          icon={Activity}
          color="red"
        />

        <MetricCard
          title="Prediction accuracy"
          value={`${format(model.accuracy * 100)}%`}
          subtitle="Held-out synthetic test data"
          icon={BrainCircuit}
          color="teal"
        />

        <MetricCard
          title="Temporal causal links"
          value={latestGraph.temporal_edges}
          subtitle={`Dynamic graph V${latestGraph.version}`}
          icon={Network}
          color="blue"
        />

        <MetricCard
          title="Intervention effect error"
          value={`${format(
            validation.mean_intervention_effect_error_pp
          )} pp`}
          subtitle="Controlled validation benchmark"
          icon={Target}
          color="purple"
        />
      </div>

      <div className="dashboard-grid">
        <TelemetryPanel telemetry={telemetry} />
        <Recommendation optimization={optimization} />
      </div>

      <div className="section-heading">
        <h2>Latest historical infrastructure state</h2>
        <span>{telemetry.latest.timestamp}</span>
      </div>

      <div className="metrics-grid">
        <MetricCard
          title="CPU utilization"
          value={`${format(
            telemetry.latest.cpu_usage,
            1
          )}%`}
          subtitle="Processor utilization"
          icon={Cpu}
          color="blue"
        />

        <MetricCard
          title="Database utilization"
          value={`${format(
            telemetry.latest.db_utilization,
            1
          )}%`}
          subtitle="Database resource load"
          icon={Database}
          color="purple"
        />

        <MetricCard
          title="Response time"
          value={`${format(
            telemetry.latest.response_time,
            1
          )} ms`}
          subtitle="Application latency"
          icon={Clock}
          color="teal"
        />

        <MetricCard
          title="Request rate"
          value={format(
            telemetry.latest.request_rate,
            0
          )}
          subtitle="Requests per second"
          icon={Server}
          color="blue"
        />
      </div>

      <ValidationChart
        evaluation={dashboard.intervention_evaluation}
      />
    </>
  );
}

function Analytics({ dashboard }) {
  const model = dashboard.failure_prediction;
  const refined =
    dashboard.graph_refinement.refined_operational;

  const scm = dashboard.structural_model.metrics;

  return (
    <>
      <div className="metrics-grid">
        <MetricCard
          title="Random Forest ROC-AUC"
          value={format(model.roc_auc, 4)}
          subtitle="Failure discrimination"
          icon={Activity}
        />

        <MetricCard
          title="SCM ROC-AUC"
          value={format(
            scm.service_failure.roc_auc,
            4
          )}
          subtitle="Structural failure mechanism"
          icon={BrainCircuit}
        />

        <MetricCard
          title="Causal graph precision"
          value={`${format(
            refined.precision * 100
          )}%`}
          subtitle="Reference graph comparison"
          icon={Network}
          color="blue"
        />

        <MetricCard
          title="Causal graph recall"
          value={`${format(refined.recall * 100)}%`}
          subtitle="Reference edges recovered"
          icon={Target}
          color="purple"
        />
      </div>

      <ValidationChart
        evaluation={dashboard.intervention_evaluation}
      />

      <section className="panel">
        <div className="panel-heading">
          <h2>Learned structural mechanisms</h2>
          <BrainCircuit color="#2dd4bf" />
        </div>

        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Mechanism</th>
                <th>R²</th>
                <th>MAE</th>
                <th>ROC-AUC</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(scm).map(([name, values]) => (
                <tr key={name}>
                  <td>{name.replaceAll("_", " ")}</td>
                  <td>{format(values.r2_score, 4)}</td>
                  <td>{format(values.mae, 4)}</td>
                  <td>{format(values.roc_auc, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

export default function App() {
  const [page, setPage] = useState("Overview");
  const [dashboard, setDashboard] = useState(null);
  const [telemetry, setTelemetry] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);
  const [latestOptimization, setLatestOptimization] =
    useState(null);

  useEffect(() => {
    let active = true;

    async function loadData() {
      setLoading(true);
      setError("");

      try {
        const [healthResponse, dashboardResponse, telemetryResponse] =
          await Promise.all([
            getHealth(),
            getDashboard(),
            getTelemetry(120),
          ]);

        if (!active) return;

        setHealth(healthResponse.data);
        setDashboard(dashboardResponse.data);
        setTelemetry(telemetryResponse.data);
      } catch (err) {
        if (!active) return;

        setHealth(null);
        setError(
          `Unable to load backend data. ${err.response?.status
            ? `HTTP ${err.response.status}`
            : err.message
          }. Check whether FastAPI is running on port 8000.`
        );
      } finally {
        if (active) setLoading(false);
      }
    }

    loadData();

    return () => {
      active = false;
    };
  }, [refreshKey]);

  return (
    <div className="app-layout">
      <Sidebar page={page} setPage={setPage} />

      <main className="main-content">
        <header className="topbar">
          <div>
            <span className="eyebrow">
              CAUSAL INFRASTRUCTURE INTELLIGENCE
            </span>
            <h1>{page}</h1>
          </div>

          <div className="topbar-actions">
            <div
              className={
                health?.status === "healthy"
                  ? "online-status"
                  : "offline-status"
              }
            >
              <span className="status-dot" />
              {loading
                ? "Connecting"
                : health?.status === "healthy"
                  ? "AI Engine Online"
                  : "Connection Error"}
            </div>

            <button
              className="refresh-button"
              disabled={loading}
              onClick={() =>
                setRefreshKey((previous) => previous + 1)
              }
            >
              <RefreshCw
                size={17}
                className={loading ? "spinning" : ""}
              />
              Refresh
            </button>
          </div>
        </header>

        {loading ? (
          <div className="loading-screen">
            <BrainCircuit size={48} color="#2dd4bf" />
            <h2>Connecting to CausalTwin</h2>
            <p>Loading trained AI engine results...</p>
          </div>
        ) : error ? (
          <div className="error-screen">
            <AlertTriangle size={38} />
            <h2>Backend connection error</h2>
            <p>{error}</p>
            <button
              className="refresh-button"
              onClick={() =>
                setRefreshKey((previous) => previous + 1)
              }
            >
              Try again
            </button>
          </div>
        ) : dashboard && telemetry ? (
          page === "Scientific Analytics" ? (
            <Analytics dashboard={dashboard} />
          ) : page === "Causal Network" ? (
            <CausalNetwork
              key={refreshKey}
              dashboard={dashboard}
            />
          ) : page === "What-if Simulator" ? (
            <WhatIfSimulator />
          ) : page === "AI Optimizer" ? (
            <AIOptimizer
              onResult={setLatestOptimization}
            />
          ) : page === "Explainable AI" ? (
            <ExplainableAI
              report={
                latestOptimization
                  ? latestOptimization.explanation
                  : dashboard.explanation
              }
              isLatest={Boolean(latestOptimization)}
            />
          ) : page === "Event Monitor" ? (
            <EventMonitor
              key={refreshKey}
              dashboard={dashboard}
            />
          ) : page === "Adaptive Intelligence" ? (
            <AdaptiveIntelligence key={refreshKey} />
          ) : page === "Model Management" ? (
            <ModelManagement key={refreshKey} />
          ) : (
            <Overview
              dashboard={dashboard}
              telemetry={telemetry}
            />
          )
        ) : null}

        <footer className="main-footer">
          CausalTwin v1.0 · SNH-AI-01 ·
          Causal Digital Twin Research Prototype
        </footer>
      </main>
    </div>
  );
}
