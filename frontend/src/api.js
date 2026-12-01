
import axios from "axios";

const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL ||
    "http://127.0.0.1:8000";

const api = axios.create({
    baseURL: API_BASE_URL,
    timeout: 300000,
    headers: {
        "Content-Type": "application/json",
    },
});

export const getHealth = () => api.get("/api/health");

export const getDashboard = () => api.get("/api/dashboard");

export const getTelemetry = (limit = 120) =>
    api.get(`/api/telemetry?limit=${limit}`);

export const getGraph = () => api.get("/api/graph");

export const getGraphVersion = (version) =>
    api.get(`/api/graph/${version}`);

export const getGraphHistory = () =>
    api.get("/api/graph-history");

export const getDemo = () => api.get("/api/demo");

export const simulateIntervention = (data) =>
    api.post("/api/simulate", data);

export const optimizeIntervention = (data) =>
    api.post("/api/optimize", data, {
        timeout: 600000,
    });

export default api;

export const startReplay = () =>
    api.post("/api/replay/start");

export const getReplayStatus = () =>
    api.get("/api/replay/status");

export const advanceReplay = () =>
    api.post("/api/replay/advance");

export const resetReplay = () =>
    api.post("/api/replay/reset");

export const getValidationSummary = () =>
    api.get("/api/validation/summary");

export const getValidationScenarios = () =>
    api.get("/api/validation/scenarios");

export const getBaselineComparison = () =>
    api.get("/api/validation/comparison");

export const getReliabilityReport = () =>
    api.get("/api/validation/reliability");

export const getMechanismDrift = (seed = 8101) =>
    api.get(`/api/validation/drift?seed=${seed}`);

export const evaluateReliabilityGuard = (data) =>
    api.post("/api/validation/guard", data);
export const getModelStatus = () =>
    api.get("/api/models/status");

export const selectModelVersion = (version) =>
    api.post(`/api/models/select/${version}`);

export const rollbackModel = () =>
    api.post("/api/models/rollback");

export const simulateSelectedModel = (data) =>
    api.post("/api/models/simulate", data);

export const getModelEvidence = () =>
    api.get("/api/models/evidence");

