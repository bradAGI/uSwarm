// The head's loopback OpenAI-compatible HTTP server over its replicas, with replay failover.

import { randomUUID } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

export const MAX_HTTP_BODY_BYTES = 10 * 1024 * 1024;

// Minimal loopback OpenAI-compatible HTTP server wrapping one or more PipelineReplicas.
// When multiple replicas are present, routes each incoming request to the least-in-flight replica
// so aggregate throughput scales linearly as more GPUs are added.
// Supports transparent mid-stream replay failover if a helper peer disconnects mid-reply!
export function startOpenAiBridge({ modelInfo, getReplicas, awaitRecovery }) {
  async function generateWithFailover(params) {
    let progressIds = [];
    const maxAttempts = 2;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const replicas = getReplicas();
      if (!replicas?.length) throw new Error('Pipeline has no active replicas');
      const replica = replicas.reduce((best, r) => (r.inFlight < best.inFlight ? r : best), replicas[0]);
      try {
        return await replica.generate({
          ...params,
          ...(progressIds.length ? { replayPrefixIds: progressIds } : {}),
          onProgress: ids => {
            progressIds = ids;
          },
        });
      } catch (err) {
        if (params.signal?.aborted || attempt + 1 >= maxAttempts) throw err;
        const recovered = await awaitRecovery?.();
        if (!recovered) throw err;
      }
    }
    throw new Error('Pipeline failover exhausted');
  }

  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://127.0.0.1');
      if (req.method === 'GET' && url.pathname === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          object: 'list',
          data: [{
            id: modelInfo.modelName,
            object: 'model',
            owned_by: 'sidecar-pipeline',
            root: modelInfo.dir,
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
        const messages = Array.isArray(body.messages) ? body.messages : [];
        const maxTokens = Math.max(1, Math.min(Number(body.max_tokens) || 256, 8192));
        const temperature = typeof body.temperature === 'number' ? body.temperature : 0;
        const topP = typeof body.top_p === 'number' ? body.top_p : 1;
        const seed = Number.isInteger(body.seed) ? body.seed : null;
        const thinking = body.chat_template_kwargs?.enable_thinking === false || body.reasoning_effort === 'none' || body.thinking === false ? false : null;
        const stream = Boolean(body.stream);

        const controller = new AbortController();
        res.on('close', () => {
          if (!res.writableEnded) controller.abort();
        });

        const completionId = `chatcmpl-${randomUUID().slice(0, 12)}`;
        const created = Math.floor(Date.now() / 1000);

        if (stream) {
          const ensureSseHeaders = () => {
            if (res.headersSent) return;
            res.writeHead(200, {
              'content-type': 'text/event-stream',
              'cache-control': 'no-cache',
              connection: 'keep-alive',
            });
          };
          const result = await generateWithFailover({
            messages,
            maxTokens,
            temperature,
            topP,
            seed,
            thinking,
            signal: controller.signal,
            onToken: delta => {
              if (res.writableEnded || controller.signal.aborted) return;
              ensureSseHeaders();
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelInfo.modelName,
                choices: [{ index: 0, delta: { role: 'assistant', content: delta }, finish_reason: null }],
              })}\n\n`);
            },
            onReasoning: delta => {
              if (res.writableEnded || controller.signal.aborted) return;
              ensureSseHeaders();
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelInfo.modelName,
                choices: [{ index: 0, delta: { role: 'assistant', reasoning_content: delta }, finish_reason: null }],
              })}\n\n`);
            },
          });
          if (!res.writableEnded) {
            ensureSseHeaders();
            res.write(`data: ${JSON.stringify({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: modelInfo.modelName,
              choices: [{ index: 0, delta: {}, finish_reason: result.finishReason }],
              usage: result.usage,
            })}\n\n`);
            res.write('data: [DONE]\n\n');
            res.end();
          }
          return;
        }

        const result = await generateWithFailover({
          messages,
          maxTokens,
          temperature,
          topP,
          seed,
          thinking,
          signal: controller.signal,
        });
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          id: completionId,
          object: 'chat.completion',
          created,
          model: modelInfo.modelName,
          choices: [{ index: 0, message: { role: 'assistant', content: result.text, ...(result.reasoning ? { reasoning_content: result.reasoning } : {}) }, finish_reason: result.finishReason }],
          usage: result.usage,
        }));
        return;
      }

      res.writeHead(404, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'Not found' } }));
    } catch (err) {
      if (!res.headersSent) {
        res.writeHead(500, { 'content-type': 'application/json' });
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
        generateWithFailover,
        close: () => new Promise<void>(r => {
          server.closeAllConnections?.();
          server.close(() => r());
        }),
      });
    });
  });
}
