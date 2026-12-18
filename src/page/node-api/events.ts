// The streams the page reads from the node: the state it pushes (/api/events), a starter model's
// download (/api/starter/pull) and a chat reply (/v1/chat/completions). No DOM.
import { sseEvents } from '../shared/protocol/sse-events.ts';
import { apiBaseUrl } from './client.ts';

// Every state the node pushes goes to `onState`. The browser reconnects on its own; until then
// `onError` is called. Pass `peerId` to subscribe to a paired device's `/api/events` stream.
export function connectNodeEvents({ onState, onError, peerId = '' }: { onState: (state: any) => void; onError: () => void; peerId?: string }) {
  const base = peerId ? `/api/remote/${encodeURIComponent(peerId)}` : '';
  const events = new EventSource(`${base}/api/events`);
  events.onmessage = e => onState(JSON.parse(e.data));
  events.onerror = onError;
  return events;
}

// The progress events of a starter model's download, ending with `{ outcome }` or `{ error }`.
export async function* starterPullEvents(model, share) {
  const response = await fetch(`${apiBaseUrl()}/api/starter/pull`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, share }) });
  if (!response.ok) throw new Error((await response.json()).error.message);
  yield* sseEvents(response.body);
}

// --- Asking and answering ---
// Asks the node for a streamed reply, calls `onPiece({ content, reasoning_content })` with each
// piece of the answer and of the model's reasoning as it arrives, and resolves to the node's
// account of who answered, with how the reply ended. Aborting `signal` hangs up, which stops the
// reply all the way down to the engine writing it.
export async function streamChat(body, signal, onPiece) {
  const response = await fetch(`${apiBaseUrl()}/v1/chat/completions`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...body, stream: true, stream_options: { include_usage: true } }), signal,
  });
  if (!response.ok) {
    const { error } = await response.json();
    // Only a refusal for lack of credit says how long a reply the credit would hold, null when none.
    throw Object.assign(new Error(error.message), Object.hasOwn(error, 'retry_max_tokens') && { retryMaxTokens: error.retry_max_tokens });
  }
  let answer;
  let usage = null;
  let finish = null;
  let modelName = null;
  const tStart = performance.now();
  let firstAt = null;
  let estTokens = 0;
  for await (const chunk of sseEvents(response.body)) {
    const [choice] = chunk.choices ?? [];
    if (chunk.usage) usage = chunk.usage;
    const pieceText = `${choice?.delta?.content ?? ''}${choice?.delta?.reasoning_content ?? ''}`;
    if (pieceText) {
      const now = performance.now();
      if (firstAt === null) firstAt = now;
      estTokens += Math.max(1, Math.round(pieceText.length / 4));
      const decSec = Math.max(0.05, (now - firstAt) / 1000);
      const liveTps = estTokens >= 2 && (now - firstAt) >= 120 ? Number((estTokens / decSec).toFixed(1)) : null;
      onPiece({ ...choice.delta, live_tokens: estTokens, live_tps: liveTps });
    }
    finish = choice?.finish_reason ?? finish;
    answer = chunk.uswarm ?? answer;
    modelName = chunk.model ?? modelName;
  }
  if (!answer) throw new Error('The node closed the reply without saying who answered');
  const completionTokens = Number(usage?.completion_tokens ?? 0) || estTokens || null;
  const elapsedSec = firstAt !== null ? Math.max(0.05, (performance.now() - firstAt) / 1000) : Math.max(0.05, (performance.now() - tStart) / 1000);
  const measuredTps = completionTokens ? Number((completionTokens / elapsedSec).toFixed(1)) : null;
  return {
    ...answer,
    ...(completionTokens ? { completion_tokens: completionTokens } : {}),
    ...(usage ? { usage } : {}),
    ...(answer.tokens_per_second == null && measuredTps != null ? { tokens_per_second: measuredTps } : {}),
    ...(answer.first_token_ms == null && firstAt !== null ? { first_token_ms: Math.round(firstAt - tStart) } : {}),
    finish_reason: finish,
    model_name: modelName,
  };
}
