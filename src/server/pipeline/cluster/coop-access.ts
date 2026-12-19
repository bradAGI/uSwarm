// Symmetric co-op access: every helper contributing layers to a pooled pipeline can chat with the
// pooled model. The helper exposes it on loopback and forwards each chat over an "SP02"
// (COOP_MAGIC) iroh QUIC stream; the head answers that stream through its own bridge.

import { randomUUID } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

import { COOP_MAGIC, OP_ERROR, OP_FORWARD, OP_OK, readIrohFrame, writeIrohChunked, writeIrohFrame } from '../pipeline-wire.ts';
import { MAX_HTTP_BODY_BYTES } from './openai-bridge.ts';

const LOCAL_HOST = /^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/i;

// Symmetric Co-op OpenAI bridge on a Helper node: whenever this peer contributes layers to a
// pooled pipeline, it automatically exposes the full pooled model locally on loopback and forwards
// chat completions over an authenticated "SP02" (COOP_MAGIC) iroh QUIC stream to the Head!
export function startCoopOpenAiBridge({ modelName, modelDir = '', headPeerId, network }) {
  const server = createServer(async (req, res) => {
    try {
      const host = String(req.headers.host ?? '');
      if (host && !LOCAL_HOST.test(host)) {
        res.writeHead(403, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Forbidden host' } }));
        return;
      }
      const origin = req.headers.origin;
      if (origin !== undefined) {
        const lowerOrigin = origin.toLowerCase();
        const lowerHost = host.toLowerCase();
        if (lowerOrigin !== `http://${lowerHost}` && lowerOrigin !== `https://${lowerHost}`) {
          res.writeHead(403, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ error: { message: 'Forbidden origin' } }));
          return;
        }
      }
      if (req.headers['sec-fetch-site'] === 'cross-site') {
        res.writeHead(403, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Cross-site request refused' } }));
        return;
      }
      const url = new URL(req.url, 'http://127.0.0.1');
      if (req.method === 'GET' && url.pathname === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          object: 'list',
          data: [{
            id: modelName,
            object: 'model',
            owned_by: 'uswarm-pipeline-coop',
            ...(modelDir ? { root: modelDir } : {}),
          }],
        }));
        return;
      }
      if (req.method === 'POST' && url.pathname === '/v1/chat/completions') {
        const chunks = [];
        let size = 0;
        for await (const chunk of req) {
          size += chunk.length;
          if (size > MAX_HTTP_BODY_BYTES) {
            res.writeHead(413, { 'content-type': 'application/json' });
            res.end(JSON.stringify({ error: { message: 'Request too large' } }));
            return;
          }
          chunks.push(chunk);
        }
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        const streamMode = Boolean(body.stream);
        const completionId = `chatcmpl-${randomUUID().slice(0, 12)}`;
        const created = Math.floor(Date.now() / 1000);

        const qStream = await network.openStreamTo(headPeerId);
        try {
          await writeIrohChunked(qStream.send, COOP_MAGIC);
          await writeIrohFrame(qStream.send, OP_FORWARD, {
            messages: Array.isArray(body.messages) ? body.messages : [],
            max_tokens: Math.max(1, Math.min(Number(body.max_tokens) || 256, 8192)),
            temperature: typeof body.temperature === 'number' ? body.temperature : 0,
            top_p: typeof body.top_p === 'number' ? body.top_p : 1,
            seed: Number.isInteger(body.seed) ? body.seed : null,
            thinking: body.chat_template_kwargs?.enable_thinking === false || body.reasoning_effort === 'none' ? false : null,
            stream: streamMode,
          });
          if (streamMode) {
            res.writeHead(200, {
              'content-type': 'text/event-stream',
              'cache-control': 'no-cache',
              connection: 'keep-alive',
            });
          }
          for (;;) {
            const frame = await readIrohFrame(qStream.recv);
            if (frame.op === OP_FORWARD && (frame.meta.delta || frame.meta.reasoning_delta) && streamMode && !res.writableEnded) {
              const deltaObj: { role: string; reasoning_content?: string; content?: string } = { role: 'assistant' };
              if (frame.meta.reasoning_delta) deltaObj.reasoning_content = frame.meta.reasoning_delta;
              if (frame.meta.delta) deltaObj.content = frame.meta.delta;
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelName,
                choices: [{ index: 0, delta: deltaObj, finish_reason: null }],
              })}\n\n`);
              continue;
            }
            if (frame.op === OP_OK) {
              if (streamMode) {
                if (!res.writableEnded) {
                  res.write(`data: ${JSON.stringify({
                    id: completionId,
                    object: 'chat.completion.chunk',
                    created,
                    model: modelName,
                    choices: [{ index: 0, delta: {}, finish_reason: frame.meta.finish_reason || 'stop' }],
                    usage: frame.meta.usage,
                  })}\n\n`);
                  res.write('data: [DONE]\n\n');
                  res.end();
                }
              } else {
                res.writeHead(200, { 'content-type': 'application/json' });
                res.end(JSON.stringify({
                  id: completionId,
                  object: 'chat.completion',
                  created,
                  model: modelName,
                  choices: [{ index: 0, message: { role: 'assistant', content: frame.meta.text || '', ...(frame.meta.reasoning ? { reasoning_content: frame.meta.reasoning } : {}) }, finish_reason: frame.meta.finish_reason || 'stop' }],
                  usage: frame.meta.usage,
                }));
              }
              break;
            }
            if (frame.op === OP_ERROR) {
              throw new Error(frame.meta.error || 'Co-op pipeline head error');
            }
          }
        } finally {
          await qStream.send.finish().catch(() => {});
        }
        return;
      }

      res.writeHead(404, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'Not found' } }));
    } catch (err) {
      if (!res.headersSent) {
        res.writeHead(502, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: err.message } }));
      } else if (!res.writableEnded) {
        res.end();
      }
    }
  });

  return new Promise((resolveSrv, rejectSrv) => {
    server.once('error', rejectSrv);
    server.listen(0, '127.0.0.1', () => {
      server.unref();
      const { port } = server.address() as AddressInfo;
      resolveSrv({
        url: `http://127.0.0.1:${port}/v1`,
        modelName,
        headPeerId,
        close: () => new Promise<void>(r => {
          server.closeAllConnections?.();
          server.close(() => r());
        }),
      });
    });
  });
}

// Most co-op chats one contributor may hold open on this head at once. Contributing layers earns a
// helper the pooled model, not all of it: past this, its further streams are refused.
export const MAX_COOP_STREAMS_PER_PEER = 2;
const coopStreamsOpen = new Map<string, number>();

// Head side: answers an "SP02" (COOP_MAGIC) chat stream from a helper contributing layers to our
// active pipeline so every contributor automatically gets full access to chat with the pooled model!
// `run` is the active run while the cluster is running, else null.
export async function answerCoopStream({ peerId, stream, run, ownMachines }) {
  const reject = async msg => {
    await writeIrohFrame(stream.send, OP_ERROR, { error: msg }).catch(() => {});
    await stream.send.finish().catch(() => {});
  };
  if (!run) {
    await reject('No active pipeline cluster on this machine');
    return;
  }
  if (!run.symmetricAccess) {
    await reject('Symmetric co-op access is disabled on this cluster');
    return;
  }
  const isContributor = run.helpers.includes(peerId) || ownMachines().includes(peerId);
  if (!isContributor) {
    await reject('Only peers contributing layers to this cluster may use co-op access');
    return;
  }
  const open = coopStreamsOpen.get(peerId) ?? 0;
  if (open >= MAX_COOP_STREAMS_PER_PEER) {
    await reject(`At most ${MAX_COOP_STREAMS_PER_PEER} co-op chats at once per contributor`);
    return;
  }
  coopStreamsOpen.set(peerId, open + 1);
  try {
    const frame = await readIrohFrame(stream.recv);
    if (frame.op !== OP_FORWARD) {
      await reject(`Unexpected co-op op ${frame.op}`);
      return;
    }
    const m = frame.meta || {};
    const streamTokens = Boolean(m.stream);
    const result = await run.bridge.generateWithFailover({
      messages: Array.isArray(m.messages) ? m.messages : [],
      maxTokens: Math.max(1, Math.min(Number(m.max_tokens) || 256, 8192)),
      temperature: typeof m.temperature === 'number' ? m.temperature : 0,
      topP: typeof m.top_p === 'number' ? m.top_p : 1,
      seed: Number.isInteger(m.seed) ? m.seed : null,
      thinking: m.thinking === false ? false : null,
      onToken: streamTokens
        ? delta => {
            writeIrohFrame(stream.send, OP_FORWARD, { delta }).catch(() => {});
          }
        : null,
      onReasoning: streamTokens
        ? reasoning_delta => {
            writeIrohFrame(stream.send, OP_FORWARD, { reasoning_delta }).catch(() => {});
          }
        : null,
    });
    await writeIrohFrame(stream.send, OP_OK, {
      text: result.text,
      ...(result.reasoning ? { reasoning: result.reasoning } : {}),
      finish_reason: result.finishReason,
      usage: result.usage,
    });
  } catch (err) {
    await writeIrohFrame(stream.send, OP_ERROR, { error: err.message }).catch(() => {});
  } finally {
    const left = (coopStreamsOpen.get(peerId) ?? 1) - 1;
    if (left > 0) coopStreamsOpen.set(peerId, left);
    else coopStreamsOpen.delete(peerId);
    await stream.send.finish().catch(() => {});
  }
}
