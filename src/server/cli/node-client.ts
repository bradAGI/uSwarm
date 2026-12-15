// How the command line talks to a node that is already running: the same HTTP API the page and
// the SDKs use, nothing private, through the typed client generated from docs/openapi.yaml
// (src/shared/protocol/api-client.ts). A node on another machine needs its control token, given in
// USWARM_CONTROL_TOKEN (never as an option, which every user of the machine could read).
import { UswarmError } from '../core/uswarm-error.ts';
import { ApiClient, ApiError } from '../../shared/protocol/api-client.ts';
import type { CreateApiKeyAnswer, OpenAIModelList } from '../../shared/protocol/api-client.ts';
import type { NodeState } from '../../shared/protocol/node-state.ts';

export const DEFAULT_NODE_URL = 'http://127.0.0.1:8000';
export const CONTROL_TOKEN_VARIABLE = 'USWARM_CONTROL_TOKEN';

// A node that could not be reached, or that refused or failed what it was asked. `status` is the
// HTTP status of a refusal (null when nothing answered), and `errors` the settings at fault in a
// refused settings change (setting to message), as the node's 400 names them.
export class NodeClientError extends UswarmError<number | null> {
  static code = 'node_client_failed' as const;

  declare readonly errors: Record<string, string> | null;
  constructor(message: string, { status = null, errors = null }: { status?: number | null; errors?: Record<string, string> | null } = {}) {
    super(message);
    this.status = status;
    this.errors = errors;
  }
}

export interface ChatTurn {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

// Who answered a chat, from the `sidecar` field of the reply's last chunk.
export interface AnsweredBy {
  mode: 'local' | 'p2p' | string;
  peer: string | null;
  nickname: string | null;
  model_id: string | null;
  cost: number | null;
  tokens_per_second: number | null;
}

export class NodeClient {
  readonly baseUrl: string;
  #api: ApiClient;

  constructor(baseUrl: string = DEFAULT_NODE_URL, { token = null, fetchImpl = fetch }: { token?: string | null; fetchImpl?: typeof fetch } = {}) {
    if (!URL.canParse(baseUrl) || !/^https?:$/.test(new URL(baseUrl).protocol)) throw new NodeClientError(`Not an http(s) URL: ${baseUrl}`);
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.#api = new ApiClient({ baseUrl: this.baseUrl, headers: token ? { Authorization: `Bearer ${token}` } : {}, fetch: fetchImpl });
  }

  // Everything the node reports of itself (GET /api/state).
  state(): Promise<NodeState> {
    return this.#call(() => this.#api.getState());
  }

  // The models the node can answer with, its own and its peers' (GET /v1/models, OpenAI's list).
  async models(): Promise<OpenAIModelList['data']> {
    const list = await this.#call(() => this.#api.listModels());
    return ('data' in list ? list.data : null) ?? [];
  }

  // Changes the settings named, and answers with the node's whole state (PUT /api/settings).
  updateSettings(changes: Record<string, unknown>): Promise<NodeState> {
    return this.#call(() => this.#api.updateSettings(changes));
  }

  // Starts a download of a Hugging Face repository (POST /api/models/pull-hf): `{ source, model_id, state }`.
  pullFromHuggingFace({ repo, file, revision }: { repo: string; file?: string; revision?: string }): Promise<any> {
    return this.#call(() => this.#api.pullFromHuggingFace({ repo, ...(file && { file }), ...(revision && { revision }) }));
  }

  // Deletes a model's files from the models folder for good (POST /api/models/delete).
  deleteModel(modelId: string): Promise<any> {
    return this.#call(() => this.#api.deleteLocalModel({ model_id: modelId }));
  }

  // Creates an API key (POST /api/keys): `{ id, key }`, the key shown this once.
  createKey(name: string, limits: Record<string, unknown>): Promise<CreateApiKeyAnswer> {
    return this.#call(() => this.#api.createApiKey({ name, limits }));
  }

  // Revokes an API key for good (POST /api/keys/revoke), and answers with the node's whole state.
  revokeKey(id: string): Promise<NodeState> {
    return this.#call(() => this.#api.revokeApiKey({ id }));
  }

  // Asks for a chat reply and hands over its text as it arrives (POST /v1/chat/completions,
  // streamed). Resolves to who answered.
  async chat({ model, messages, maxTokens, onText }: { model?: string; messages: ChatTurn[]; maxTokens?: number; onText: (text: string) => void }): Promise<AnsweredBy | null> {
    const response = await this.#call(() => this.#api.send('createChatCompletion', { body: { ...(model && { model }), messages, stream: true, ...(maxTokens && { max_tokens: maxTokens }) } }));
    const decoder = new TextDecoder();
    let pending = '';
    let answeredBy = null;
    for await (const chunk of response.body) {
      pending += decoder.decode(chunk, { stream: true });
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
        const event = JSON.parse(line.slice(6));
        if (event.error) throw new NodeClientError(event.error.message ?? 'The reply failed');
        const text = event.choices?.[0]?.delta?.content;
        if (text) onText(text);
        if (event.sidecar) answeredBy = event.sidecar;
      }
    }
    return answeredBy;
  }

  // One call through the typed client, its failures said for the command line: no node at the
  // URL, a node that wants its control token, or the node's own message with the HTTP status.
  async #call<T>(call: () => Promise<T>): Promise<T> {
    try {
      return await call();
    } catch (e) {
      if (!(e instanceof ApiError)) throw new NodeClientError(`No node answers at ${this.baseUrl}. Start one with "uswarm start", or name another with --url`);
      const { status } = e;
      if (status === 401) throw new NodeClientError(`${this.baseUrl} asks for its control token: set ${CONTROL_TOKEN_VARIABLE}`, { status });
      throw new NodeClientError(e.detail ? `${e.detail} (HTTP ${status})` : `${this.baseUrl}${e.path} answered HTTP ${status}`, { status, errors: e.errors });
    }
  }
}
