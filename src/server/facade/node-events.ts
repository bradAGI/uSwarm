// The events `NodeFacade` emits beside `changed`, each with what happened in a typed payload: a
// peer connected or gone, an engine that started or stopped answering, a download moving or
// finished, a request served. `changed` still says only that the state changed; these say what
// changed, for a client that follows one thing (`GET /api/events` passes them on by name) and for
// the counters of `GET /metrics`. Credit in them is in base units, as everywhere the node keeps it.

export interface PeerEvent {
  peer_id: string;
}

export interface EngineEvent {
  url: string;
  // Why the engine does not answer; null once it does.
  error: string | null;
}

export interface DownloadEvent {
  model_id: string;
  name: string | null;
  // `p2p`, `hf` or `pirateface` (BitTorrent), as the download's `source` in the state.
  source: string;
  status: string;
  downloaded_bytes: number;
  total_bytes: number;
  error: string | null;
}

export interface RequestServedEvent {
  // `local`: an engine here answered the owner (or an API key); `asked`: a peer answered this
  // node; `served`: this node answered a peer.
  role: 'local' | 'asked' | 'served';
  model_id: string;
  peer_id: string | null;
  // Tokens as both sides bill them (`billedRequest` in src/shared/economy/credits.ts).
  prompt_tokens: number;
  completion_tokens: number;
  // Base units of credit the request cost (0 for a local answer).
  credits: number;
}

export interface NodeEvents {
  changed: [];
  'peer.connected': [PeerEvent];
  'peer.disconnected': [PeerEvent];
  'engine.up': [EngineEvent];
  'engine.down': [EngineEvent];
  'download.progress': [DownloadEvent];
  'download.finished': [DownloadEvent];
  'request.served': [RequestServedEvent];
}

// Every typed event, in the order docs/06-api.md lists them.
export const NODE_EVENTS = ['peer.connected', 'peer.disconnected', 'engine.up', 'engine.down', 'download.progress', 'download.finished', 'request.served'] as const;
export type NodeEventName = typeof NODE_EVENTS[number];

const FINISHED = new Set(['completed', 'failed', 'canceled', 'cancelled', 'error']);
// A download's progress is told at most this often; its end, always.
export const DOWNLOAD_PROGRESS_MS = 500;

// Turns the downloads' lists, read at each change, into progress and finished events: progress
// when a download's bytes moved (at most every DOWNLOAD_PROGRESS_MS), finished once, when its
// status first reads as ended.
export function downloadWatcher(emit: (name: 'download.progress' | 'download.finished', event: DownloadEvent) => void, now = () => Date.now()) {
  const seen = new Map<string, { bytes: number; ended: boolean; toldAt: number }>();
  return (downloads: any[]) => {
    for (const download of downloads) {
      const key = `${download.source ?? 'p2p'} ${download.model_id}`;
      const event: DownloadEvent = {
        model_id: download.model_id,
        name: download.name ?? null,
        source: download.source ?? 'p2p',
        status: download.status,
        downloaded_bytes: download.downloaded_bytes ?? 0,
        total_bytes: download.total_bytes ?? 0,
        error: download.error ?? null,
      };
      const ended = FINISHED.has(download.status);
      const was = seen.get(key);
      if (ended) {
        if (!was?.ended) emit('download.finished', event);
        seen.set(key, { bytes: event.downloaded_bytes, ended: true, toldAt: was?.toldAt ?? 0 });
      } else if (!was || was.ended || (was.bytes !== event.downloaded_bytes && now() - was.toldAt >= DOWNLOAD_PROGRESS_MS)) {
        emit('download.progress', event);
        seen.set(key, { bytes: event.downloaded_bytes, ended: false, toldAt: now() });
      }
    }
    // A download dismissed from the list is forgotten.
    const listed = new Set(downloads.map(download => `${download.source ?? 'p2p'} ${download.model_id}`));
    for (const key of seen.keys()) if (!listed.has(key)) seen.delete(key);
  };
}
