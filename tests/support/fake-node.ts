// A stand-in for a running node's HTTP API, for the command line's tests: a real HTTP server on
// loopback that answers each request with what `answer` returns, and records what it was sent.
// Also `runCommand`, which runs the command line against strings instead of the process's streams.
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

import { runCli } from '../../src/server/cli/cli-commands.ts';

export interface AskedRequest {
  method: string;
  url: string;
  auth: string | null;
  body: any;
}

// What a route answers: a status and a JSON body (200 when only a body is given), or undefined for 404.
export type FakeAnswer = { status?: number; body: unknown } | undefined;

export async function withFakeNode(answer: (request: AskedRequest, asked: AskedRequest[]) => FakeAnswer, run: (url: string, asked: AskedRequest[]) => Promise<void>): Promise<void> {
  const asked: AskedRequest[] = [];
  const server = createServer((req, res) => {
    let body = '';
    req.on('data', d => { body += d; });
    req.on('end', () => {
      const request = { method: req.method, url: req.url, auth: req.headers.authorization ?? null, body: body ? JSON.parse(body) : null };
      asked.push(request);
      const answered = answer(request, asked);
      if (!answered) return res.writeHead(404, { 'Content-Type': 'application/json' }).end('{"error":{"message":"Not found"}}');
      res.writeHead(answered.status ?? 200, { 'Content-Type': 'application/json' }).end(JSON.stringify(answered.body));
    });
  });
  await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
  try {
    await run(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, asked);
  } finally {
    await new Promise(r => server.close(r));
  }
}

// Runs `argv` as the command line would; `stdin` is what is piped in, and `stdinIsTTY` whether
// stdin is a terminal (then `stdin` is what the person types).
export async function runCommand(argv: string[], { env = {}, stdin = [] as string[], stdinIsTTY = false, isTTY = false } = {}) {
  const out = { text: '', isTTY, write(s: string) { this.text += s; } };
  const err = { text: '', isTTY, write(s: string) { this.text += s; } };
  const input = Object.assign((async function* () { yield* stdin; })(), { isTTY: stdinIsTTY });
  const code = await runCli(argv, { stdout: out, stderr: err, stdin: input, env });
  return { code, out: out.text, err: err.text };
}
