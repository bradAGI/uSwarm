// Answers an inference route through `infer` (`NodeFacade.infer`, or its keyed form): `translate`
// reads the body into the node's request and says how to write the reply, whole (`whole(result)`)
// or streamed (`chunks(send)`, then `delta` per piece and `end(result)`). Nothing is streamed
// before the first piece of the reply, so a request that fails before then is still answered with
// an ordinary error status. A client that hangs up cancels its request, down to the engine that is answering it.
import type { IncomingMessage, ServerResponse } from 'node:http';

import { readJson } from './read-json.ts';
import { EVENT_STREAM_HEADERS, sendJson } from './send-json.ts';

export type Infer = (asked: Record<string, any>) => Promise<any>;

// Anthropic's SDKs name the version of the API they speak on every request, and OpenAI's never do.
export const speaksAnthropic = (request: IncomingMessage, pathname: string) => pathname === '/v1/messages' || request.headers['anthropic-version'] !== undefined;

export async function answerInference(infer: Infer, request: IncomingMessage, response: ServerResponse, translate, anthropicEvents: boolean) {
  const { model, mode, route, stream, request: inference, whole, chunks } = translate(await readJson(request));
  const client = new AbortController();
  response.on('close', () => client.abort());
  const asked = { model, mode, route, request: inference, signal: client.signal };
  if (!stream) return sendJson(response, 200, whole(await infer(asked)));
  const writer = chunks((data, event) => {
    if (response.destroyed || response.writableEnded) return;
    if (!response.headersSent) response.writeHead(200, EVENT_STREAM_HEADERS);
    response.write(`${event ? `event: ${event}\n` : ''}data: ${JSON.stringify(data)}\n\n`);
  });
  const result = await infer({ ...asked, onDelta: writer.delta });
  if (response.destroyed) return;
  writer.end(result);
  // OpenAI's stream ends with a marker; Anthropic's with its message_stop event.
  response.end(anthropicEvents ? '' : 'data: [DONE]\n\n');
}
