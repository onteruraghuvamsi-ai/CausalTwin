import { useEffect, useState } from "react";
import { Activity, AlertTriangle, BrainCircuit, Database, GitBranch, Play, RefreshCw, RotateCcw, ShieldCheck } from "lucide-react";
import { BarChart, Bar, CartesianGrid, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { getModelStatus, selectModelVersion, rollbackModel, simulateSelectedModel, getModelEvidence, getValidationScenarios } from "../api";

const fmt = (value, digits = 2) => value == null || !Number.isFinite(Number(value)) ? "—" : Number(value).toFixed(digits);
const pretty = value => String(value ?? "").replaceAll("_", " ");
const errorText = err => { const detail = err.response?.data?.detail; return typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : err.message; };
const tooltipStyle = { backgroundColor: "#111c2e", border: "1px solid #334155", borderRadius: 10, color: "#e2e8f0" };

function Stat({ label, value, color = "#2dd4bf" }) {
  return <div className="graph-metric"><span>{label}</span><strong style={{ color }}>{value}</strong></div>;
}

export default function ModelManagement() {
  const [status, setStatus] = useState(null);
  const [evidence, setEvidence] = useState(null);
  const [options, setOptions] = useState(null);
  const [scenario, setScenario] = useState("traffic_database_bottleneck");
  const [intervention, setIntervention] = useState("traffic_minus_30");
  const [results, setResults] = useState({});
  const [busy, setBusy] = useState("loading");
  const [error, setError] = useState("");
  const [evidenceError, setEvidenceError] = useState("");

  async function refresh() {
    const [s, o] = await Promise.all([getModelStatus(), getValidationScenarios()]);
    setStatus(s.data);
    setOptions(o.data);
    try {
      const e = await getModelEvidence();
      setEvidence(e.data);
      setEvidenceError("");
    } catch (err) {
      setEvidence(null);
      setEvidenceError(errorText(err));
    }
  }

  useEffect(() => {
    let active = true;
    Promise.all([getModelStatus(), getValidationScenarios()])
      .then(([s, o]) => { if (active) { setStatus(s.data); setOptions(o.data); } })
      .catch(err => { if (active) setError(errorText(err)); })
      .finally(() => { if (active) setBusy(""); });
    getModelEvidence().then(r => { if (active) setEvidence(r.data); })
      .catch(err => { if (active) setEvidenceError(errorText(err)); });
    return () => { active = false; };
  }, []);

  async function execute(label, action) {
    setBusy(label); setError("");
    try { await action(); }
    catch (err) { setError(errorText(err)); }
    finally { setBusy(""); }
  }

  async function select(version) {
    const response = await selectModelVersion(version);
    setStatus(response.data);
  }

  async function rollback() {
    const response = await rollbackModel();
    setStatus(response.data);
  }

  async function run() {
    const response = await simulateSelectedModel({ scenario, intervention });
    const value = response.data;
    setResults(previous => ({ ...previous, [value.model_version]: value }));
    const s = await getModelStatus();
    setStatus(s.data);
  }

  const v0 = results.V0;
  const v1 = results.V1;
  const matched = v0 && v1 && v0.seed === v1.seed && v0.scenario === v1.scenario && v0.intervention === v1.intervention;
  const rollout = evidence?.full_rollout?.all_operational_actions;
  const auditGate = evidence?.adaptation?.audit_gate;
  const comparison = rollout ? [
    { metric: "Effect error", V0: rollout.original_effect_error_pp, V1: rollout.candidate_effect_error_pp },
    { metric: "Risk error", V0: rollout.original_risk_error_pp, V1: rollout.candidate_risk_error_pp },
  ] : [];
  const disabled = Boolean(busy);

  return <>
    <div className="notice"><BrainCircuit size={20} /> Experimental model registry. Ordinary simulation and optimization remain on V0.</div>
    {error && <div className="warning-message"><AlertTriangle size={19} />{error}</div>}
    <section className="panel">
      <div className="panel-heading"><div><span className="eyebrow">VERSIONED STRUCTURAL MECHANISMS</span><h2>Model selection and rollback</h2></div><GitBranch color="#2dd4bf" /></div>
      <div className="graph-stats">
        <Stat label="Selected experimental model" value={status?.selected_experimental_model ?? "—"} />
        <Stat label="Ordinary simulation model" value={status?.ordinary_simulation_model ?? "—"} />
        <Stat label="V1 fingerprint and gate" value={status == null ? "—" : status.v1_fingerprint_and_gate_verified ? "Verified" : "Unavailable"} color={status?.v1_fingerprint_and_gate_verified ? "#2dd4bf" : "#fbbf24"} />
        <Stat label="Production activation" value={status == null ? "—" : status.production_activation ? "Enabled" : "Disabled"} />
      </div>
      <div className="simulation-actions">
        <button className="refresh-button" disabled={disabled || !status} onClick={() => execute("Selecting V0", () => select("V0"))}><Database size={17} /> Select V0</button>
        <button className="primary-button" disabled={disabled || !status?.v1_fingerprint_and_gate_verified} onClick={() => execute("Selecting V1", () => select("V1"))}><BrainCircuit size={17} /> Select V1</button>
        <button className="refresh-button" disabled={disabled || !status} onClick={() => execute("Rolling back", rollback)}><RotateCcw size={17} /> Rollback to V0</button>
        <button className="refresh-button" disabled={disabled} onClick={() => execute("Refreshing", refresh)}><RefreshCw size={17} /> Refresh</button>
      </div>
      {busy && <p className="muted">{busy}…</p>}
      {status?.v1_unavailable_reason && <p className="muted">V1 unavailable: {status.v1_unavailable_reason}</p>}
      <div className="warning-message"><AlertTriangle size={20} /> V1 is validated only for the injected synthetic drift regime. Stable-regime performance and V1 reliability margins are not validated. Rollback restores selection, not a guarantee of safety.</div>
    </section>

    <section className="panel">
      <div className="panel-heading"><div><span className="eyebrow">VERIFIED SCIENTIFIC EVIDENCE</span><h2>Model adaptation and full rollout</h2></div><ShieldCheck color="#2dd4bf" /></div>
      {evidenceError && <div className="warning-message"><AlertTriangle size={18} />{evidenceError}</div>}
      {!evidence && !evidenceError && <p className="muted">Loading saved validation evidence…</p>}
      {rollout && <>
        <div className="graph-stats">
          <Stat label="Full rollout effect improvement" value={`${fmt(rollout.relative_effect_error_improvement_pct)}%`} />
          <Stat label="Independent Brier audit improvement" value={auditGate ? `${fmt(auditGate.relative_improvement_pct)}%` : "—"} />
          <Stat label="False-safe mean predictions" value={`${rollout.original_false_safe_count} → ${rollout.candidate_false_safe_count}`} />
          <Stat label="Training-range support" value={`${fmt(evidence.full_rollout.training_support_rate_pct)}%`} color="#fbbf24" />
        </div>
        <div style={{ height: 310, width: "100%" }}><ResponsiveContainer width="100%" height="100%"><BarChart data={comparison}><CartesianGrid stroke="#253247" strokeDasharray="3 3" /><XAxis dataKey="metric" stroke="#94a3b8" /><YAxis stroke="#94a3b8" unit=" pp" /><Tooltip contentStyle={tooltipStyle} /><Legend /><Bar dataKey="V0" name="Original V0" fill="#64748b" /><Bar dataKey="V1" name="Adapted V1" fill="#14b8a6" /></BarChart></ResponsiveContainer></div>
        <p className="muted">Saved full-rollout benchmark: {rollout.evaluations} operational intervention evaluations under injected synthetic drift. Lower error is better.</p>
      </>}
    </section>

    <section className="panel">
      <div className="panel-heading"><div><span className="eyebrow">EXPERIMENTAL WHAT-IF COMPARISON</span><h2>Compare V0 and V1 forecasts</h2></div><Activity color="#60a5fa" /></div>
      <fieldset className="simulation-fieldset" disabled={disabled || !options}>
        <div className="risk-settings">
          <div className="graph-control"><label htmlFor="model-scenario">Incident scenario</label><select id="model-scenario" value={scenario} onChange={e => { setScenario(e.target.value); setResults({}); }}>{(options?.incident_types || []).map(item => <option key={item.scenario} value={item.scenario}>{pretty(item.scenario)}</option>)}</select></div>
          <div className="graph-control"><label htmlFor="model-action">Intervention</label><select id="model-action" value={intervention} onChange={e => { setIntervention(e.target.value); setResults({}); }}><option value="baseline">No intervention</option>{(options?.operational_actions || []).map(item => <option key={item.name} value={item.name}>{pretty(item.variable)} {item.percent > 0 ? "+" : ""}{item.percent}%</option>)}</select></div>
        </div>
        <button className="primary-button" disabled={!status || (status.selected_experimental_model === "V1" && !status.v1_fingerprint_and_gate_verified)} onClick={() => execute("Running simulation", run)}><Play size={17} /> Simulate selected model ({status?.selected_experimental_model ?? "—"})</button>
      </fieldset>
      <p className="muted">Select V0 above and simulate, then select V1 and simulate again without changing the scenario or intervention. Both forecasts use the same synthetic seed. Roll back to V0 afterward.</p>
      {(v0 || v1) && <div className="table-wrapper"><table><thead><tr><th>Model</th><th>Baseline risk</th><th>Intervention risk</th><th>Reduction</th><th>Path P90</th><th>Range support</th></tr></thead><tbody>{[v0, v1].filter(Boolean).map(r => <tr key={r.model_version}><td>{r.model_version}</td><td>{fmt(r.baseline_risk_pct)}%</td><td>{fmt(r.predicted_risk_pct)}%</td><td>{fmt(r.risk_reduction_pp)} pp</td><td>{fmt(r.risk_p90_pct)}%</td><td>{r.training_support_passed ? "Passed" : "Unsupported"}</td></tr>)}</tbody></table></div>}
      {matched && <><div style={{ height: 300, width: "100%" }}><ResponsiveContainer width="100%" height="100%"><BarChart data={[{ version: "V0", baseline: v0.baseline_risk_pct, intervention: v0.predicted_risk_pct }, { version: "V1", baseline: v1.baseline_risk_pct, intervention: v1.predicted_risk_pct }]}><CartesianGrid stroke="#253247" strokeDasharray="3 3" /><XAxis dataKey="version" stroke="#94a3b8" /><YAxis domain={[0, 100]} unit="%" stroke="#94a3b8" /><Tooltip contentStyle={tooltipStyle} /><Legend /><Bar dataKey="baseline" name="Baseline risk" fill="#64748b" /><Bar dataKey="intervention" name="Intervention risk" fill="#14b8a6" /></BarChart></ResponsiveContainer></div><p className="muted">Matched seed: {v0.seed}. A lower predicted risk is not by itself evidence of a better model.</p></>}
      {v0 && v1 && !matched && <div className="warning-message"><AlertTriangle size={18} /> Forecasts do not share the same scenario, intervention and seed.</div>}
      {(v0 || v1) && <div className="warning-message"><AlertTriangle size={18} /> Human review required. These are model-estimated risks, not calibrated recommendations. No infrastructure changes are executed.</div>}
    </section>

    <section className="panel">
      <div className="panel-heading"><div><span className="eyebrow">MODEL VERSION AUDIT</span><h2>Selection history</h2></div><GitBranch color="#2dd4bf" /></div>
      {!status?.audit?.length ? <p className="muted">No selection changes recorded in this server session.</p> : <div className="table-wrapper"><table><thead><tr><th>Action</th><th>Previous</th><th>Current</th><th>Timestamp</th></tr></thead><tbody>{[...status.audit].reverse().map((r, i) => <tr key={`${r.timestamp}-${i}`}><td>{pretty(r.action)}</td><td>{r.previous}</td><td>{r.current}</td><td>{new Date(r.timestamp).toLocaleString()}</td></tr>)}</tbody></table></div>}
      <p className="muted">Model selection and audit history are shared by the local server session and reset on server restart.</p>
    </section>
  </>;
}
