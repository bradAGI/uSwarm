// How the command line talks to a node that is already running: the same HTTP API the page and
// the SDKs use, nothing private. A node on another machine needs its control token, given in
// USWARM_CONTROL_TOKEN (never as an option, which every user of the machine could read).

export const DEFAULT_NODE_URL = 'http://127.0.0.1:8000';
export const CONTROL_TOKEN_VARIABLE = 'USWARM_CONTROL_TOKEN';

// A node that could not be reached, or that refused or failed what it was asked.
export class NodeClientError extends Error {}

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
  #token: string | null;
  #fetch: typeof fetch;

  constructor(baseUrl: string = DEFAULT_NODE_URL, { token = null, fetchImpl = fetch }: { token?: string | null; fetchImpl?: typeof fetch } = {}) {
    if (!URL.canParse(baseUrl) || !/^https?:$/.test(new URL(baseUrl).protocol)) throw new NodeClientError(`Not an http(s) URL: ${baseUrl}`);
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.#token = token;
    this.#fetch = fetchImpl;
  }

  // Everything the node reports of itself (GET /api/state).
  state(): Promise<any> {
    return this.#json('GET', '/api/state');
  }

  // The models the node can answer with, its own and its peers' (GET /v1/models, OpenAI's list).
  async models(): Promise<any[]> {
    return (await this.#json('GET', '/v1/models')).data ?? [];
  }

  // Asks for a chat reply and hands over its text as it arrives (POST /v1/chat/completions,
  // streamed). Resolves to who answered.
  async chat({ model, messages, maxTokens, onText }: { model?: string; messages: ChatTurn[]; maxTokens?: number; onText: (text: string) => void }): Promise<AnsweredBy | null> {
    const response = await this.#send('POST', '/v1/chat/completions', { ...(model && { model }), messages, stream: true, ...(maxTokens && { max_tokens: maxTokens }) });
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

  async #json(method: string, path: string, body?: unknown) {
    return (await this.#send(method, path, body)).json();
  }

  async #send(method: string, path: string, body?: unknown): Promise<Response> {
    let response: Response;
    try {
      response = await this.#fetch(`${this.baseUrl}${path}`, {
        method,
        headers: { ...(body !== undefined && { 'Content-Type': 'application/json' }), ...(this.#token && { Authorization: `Bearer ${this.#token}` }) },
        ...(body !== undefined && { body: JSON.stringify(body) }),
      });
    } catch {
      throw new NodeClientError(`No node answers at ${this.baseUrl}. Start one with "uswarm start", or name another with --url`);
    }
    if (response.ok) return response;
    const message = await response.json().then(b => b?.error?.message, () => null);
    if (response.status === 401) throw new NodeClientError(`${this.baseUrl} asks for its control token: set ${CONTROL_TOKEN_VARIABLE}`);
    throw new NodeClientError(message ? `${message} (HTTP ${response.status})` : `${this.baseUrl}${path} answered HTTP ${response.status}`);
  }
}
