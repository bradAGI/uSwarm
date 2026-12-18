// The only code that asks the node for anything over plain HTTP, through the typed client generated
// from docs/openapi.yaml (src/shared/protocol/api-client.ts), at the page's own origin. Every
// function sends one request and resolves to the parsed JSON answer, or throws ApiError with the
// node's own message (and `errors`, the settings at fault in a refused change). No DOM. Streams
// (the state the node pushes, a starter download, a chat reply) are in events.ts.
import { ApiClient } from '../shared/protocol/api-client.ts';
import type {
  AddPeerBody, CancelModelDownloadBody, ClearShardCacheBody, CreateApiKeyBody, CreateGroupBody, DeleteLocalModelBody, DismissModelDownloadBody,
  DownloadModelBody, FindModelBody, InviteToGroupBody, JoinGroupBody,
  LeaveGroupBody, PairClusterMachineBody, PauseModelDownloadBody, PickPathBody, ResumeModelDownloadBody, RevealModelBody, PullFromHuggingFaceBody, RemoveFromGroupBody, RevokeApiKeyBody, ShareWithGroupBody,
  StartManagedEngineBody, StartPipelineBody, UpdateSettingsBody,
} from '../shared/protocol/api-client.ts';

let api = new ApiClient();
let activePeerId = '';

// Routes every HTTP API call either to this local node ('') or through `/api/remote/<peerId>` to a paired device.
export function setApiTarget(peerId: string) {
  activePeerId = String(peerId || '').trim();
  api = new ApiClient({ baseUrl: apiBaseUrl() });
}

export function apiBaseUrl() {
  return activePeerId ? `/api/remote/${encodeURIComponent(activePeerId)}` : '';
}

// --- The node, its settings and its engines ---
export const fetchState = () => api.getState();
export const refresh = () => api.refreshEngines();
export const toggleSharing = () => api.toggleSharing();
export const putSettings = (patch: UpdateSettingsBody) => api.updateSettings(patch);
// The node's recent log lines at `level` and worse, oldest first.
export const fetchLogs = (level: string) => api.getLogs({ level: level as 'error' | 'warn' | 'info' | 'debug' });
export const fetchDefaultSettings = () => api.getDefaultSettings() as Promise<Record<string, unknown>>;
export const fetchEngines = () => api.detectEngines();
export const installManagedEngine = () => api.installManagedEngine();
export const startManagedEngine = (body: StartManagedEngineBody) => api.startManagedEngine(body);
export const stopManagedEngine = () => api.stopManagedEngine();
export const cancelManagedEngine = () => api.cancelManagedEngineInstall();
export const uninstallManagedEngine = () => api.uninstallManagedEngine();
// `kind` as a picker button names it in its data; the node reads any but `file` as `directory`.
export const pickPath = (body: Omit<PickPathBody, 'kind'> & { kind?: string }) => api.pickPath(body as PickPathBody);
export const checkUpdates = () => api.checkForUpdates();
export const installUpdate = () => api.installUpdate();
export const deleteExternalLink = (id: string) => api.clearExternalLink({ id });

// --- A first model through Ollama (the pull itself streams: events.ts) ---
export const fetchStarter = () => api.getStarterStatus();
export const startStarter = () => api.startStarterEngine();
export const cancelStarter = () => api.cancelStarterPull();

// --- Models ---
export const deleteModel = (body: DeleteLocalModelBody) => api.deleteLocalModel(body);
export const findModels = (body: FindModelBody) => api.findModel(body);
export const discoverModels = (query: URLSearchParams) => api.discoverModels(Object.fromEntries(query));
export const fetchHfFiles = (repo: string, revision: string) => api.listHuggingFaceFiles({ repo, revision });
export const downloadModel = (body: DownloadModelBody) => api.downloadModel(body);
export const cancelModelDownload = (body: CancelModelDownloadBody) => api.cancelModelDownload(body);
export const dismissModelDownload = (body: DismissModelDownloadBody) => api.dismissModelDownload(body);
export const pauseModelDownload = (body: PauseModelDownloadBody) => api.pauseModelDownload(body);
export const resumeModelDownload = (body: ResumeModelDownloadBody) => api.resumeModelDownload(body);
export const revealModel = (body: RevealModelBody) => api.revealModel(body);
export const fetchModelCard = (modelId: string) => api.getModelCard({ model_id: modelId });
export const pullHf = (body: PullFromHuggingFaceBody) => api.pullFromHuggingFace(body);
export const fetchLocalModels = () => api.listLocalModelFiles();

// --- Private groups (swarms) ---
export const createGroup = (body: CreateGroupBody) => api.createGroup(body);
export const joinGroup = (body: JoinGroupBody) => api.joinGroup(body);
export const inviteToGroup = (body: InviteToGroupBody) => api.inviteToGroup(body);
export const removeGroupMember = (body: RemoveFromGroupBody) => api.removeFromGroup(body);
export const leaveGroup = (body: LeaveGroupBody) => api.leaveGroup(body);
export const putGroupModels = (body: ShareWithGroupBody) => api.shareWithGroup(body);

// --- Peers ---
export const addPeer = (body: AddPeerBody) => api.addPeer(body);

// --- API keys for the keyed listener ---
export const createApiKey = (body: CreateApiKeyBody) => api.createApiKey(body);
export const revokeApiKey = (body: RevokeApiKeyBody) => api.revokeApiKey(body);

// --- Activity ---
// Where the activity of the last `days` days is offered as a CSV file to keep; a link, not a request.
export const activityExportUrl = (days: number) => api.url('exportActivity', { days });
// This node's own requests of the last `days` days, newest first (at most 500).
export const fetchActivityRequests = (days: number) => api.listActivityRequests({ days: days as 7 | 30 | 90 });

// --- The pipeline across the owner's machines ---
export const startPipeline = (body: StartPipelineBody) => api.startPipeline(body);
export const stopPipeline = () => api.stopPipeline();
export const installPipelineEnv = () => api.installPipelineEnv();
export const uninstallPipelineEnv = () => api.uninstallPipelineEnv();
export const clearShardCache = (body: ClearShardCacheBody = {}) => api.clearShardCache(body);
export const pipelineLogUrl = () => api.url('exportPipelineLog', {});

// --- A cluster of the owner's own machines ---
export const startClusterPairing = () => api.openClusterPairing();
export const pairCluster = (body: PairClusterMachineBody) => api.pairClusterMachine(body);
export const startCluster = () => api.startClusterEngine();
export const stopCluster = () => api.stopClusterEngine();
