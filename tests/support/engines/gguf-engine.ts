// An OpenAI-compatible inference server that serves a GGUF file the way llama-server presents
// one, for the tests that need an engine serving the fixture and nothing particular to llama.cpp,
// on a machine without llama-server. It is not a mock of an engine: it is a real HTTP server in a
// process of its own, and a node talks to it over the network exactly as it talks to llama-server.
// What a node sees is what llama-server shows: the file at GET /props (`model_path`), which the
// node then reads and hashes for itself; the model listed under its path or alias, owned by
// `llamacpp`, at GET /v1/models; GET /health; and the prompt tokens it has read since it started
// at GET /metrics, under llama.cpp's own name (`llamacpp:prompt_tokens_total`).
// It does not run the model. Its replies are a fixed story, the same for every prompt, so two
// engines of the same file answer alike as llama-server does at temperature 0. A reply streams a
// word at a time: given `max_tokens`, that many words, the story told over again as often as it
// takes, ending with `length` as a small model's long story does; else the story once (`stop`).
// It ends with its usage when asked (`stream_options.include_usage`). A prompt is counted as a
// token per four characters of each message, and four more per message for its template. As
// llama-server does, it takes tools offered (and, like a story model, calls none); as one started
// without a projector does, it refuses images; with
// `--embedding` it answers only embeddings (one deterministic unit vector per input), and without
// it refuses them.
// Takes the model file's path, then the name to list it under (empty for its path), then
// llama-server's own options, of which it reads only `--embedding`.
// Listens on a free port, prints the port, then runs until killed.
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { setTimeout as pause } from 'node:timers/promises';

const [model, alias, ...options] = process.argv.slice(2);
const id = alias || model;
const embeddingOnly = options.includes('--embedding') || options.includes('--embeddings');
const STORY = 'Once upon a time , there was a little girl named Lily . She liked to play in the park with her friend , a big brown dog . One day , the sun was hot and they sat under a tree . Lily said , " Thank you for being my friend . " The dog was happy .'
  .split(' ').map((word, i) => (i === 0 || /^[.,]$/.test(word) ? word : ` ${word}`));
const TEMPLATE_TOKENS = 4;
const CHARS_PER_TOKEN = 4;
const EMBEDDING_SIZE = 64;
// A reply's first words come at once, as a small model writes a short reply; past them it writes
// a word a millisecond, so a long reply takes a moment, as a real one does, and can be stopped midway.
const WORDS_AT_ONCE = 16;
const MS_PER_WORD = 1;
let promptTokensTotal = 0;
let predictedTotal = 0;

const textOf = content => typeof content === 'string' ? content
  : Array.isArray(content) ? content.map(part => (part?.type === 'text' ? part.text : '')).join('') : '';
const tokensIn = text => Math.ceil(String(text).length / CHARS_PER_TOKEN);
const hasImage = messages => messages.some(message => Array.isArray(message?.content) && message.content.some(part => part?.type === 'image_url'));
const refusal = (status, message, type) => ({ status, body: { error: { code: status, message, type } } });

function vectorOf(text) {
  const bytes = createHash('sha512').update(text).digest();
  const raw = Array.from({ length: EMBEDDING_SIZE }, (_, i) => bytes[i % bytes.length] - 127.5);
  const norm = Math.hypot(...raw);
  return raw.map(value => value / norm);
}

// The words of a reply of at most `maxTokens`, and why it ended.
const replyOf = maxTokens => (maxTokens === undefined
  ? { words: STORY, finish_reason: 'stop' }
  : { words: Array.from({ length: maxTokens }, (_, i) => STORY[i % STORY.length]), finish_reason: 'length' });

async function streamReply(response, { chat, maxTokens, includeUsage, promptTokens }) {
  const { words, finish_reason } = replyOf(maxTokens);
  const object = chat ? 'chat.completion.chunk' : 'text_completion';
  const choice = (text, finish = null) => (chat ? { index: 0, delta: text === null ? {} : { content: text }, finish_reason: finish } : { index: 0, text: text ?? '', finish_reason: finish });
  const send = fields => response.write(`data: ${JSON.stringify({ id: 'chatcmpl-gguf-engine', object, created: Math.floor(Date.now() / 1000), model: id, ...fields })}\n\n`);
  response.writeHead(200, { 'Content-Type': 'text/event-stream' });
  if (chat) send({ choices: [{ index: 0, delta: { role: 'assistant', content: null }, finish_reason: null }] });
  const started = Date.now();
  for (const [i, word] of words.entries()) {
    const wait = started + (i - WORDS_AT_ONCE) * MS_PER_WORD - Date.now();
    if (wait > 0) await pause(wait);
    // Whoever asked has hung up: an engine stops generating then.
    if (response.destroyed) return;
    send({ choices: [choice(word)] });
    predictedTotal++;
  }
  send({ choices: [choice(null, finish_reason)] });
  if (includeUsage) send({ choices: [], usage: { prompt_tokens: promptTokens, completion_tokens: words.length, total_tokens: promptTokens + words.length } });
  response.end('data: [DONE]\n\n');
}

function wholeReply({ chat, maxTokens, promptTokens }) {
  const { words, finish_reason } = replyOf(maxTokens);
  predictedTotal += words.length;
  const text = words.join('');
  return {
    id: 'chatcmpl-gguf-engine',
    object: chat ? 'chat.completion' : 'text_completion',
    created: Math.floor(Date.now() / 1000),
    model: id,
    choices: [chat ? { index: 0, message: { role: 'assistant', content: text }, finish_reason } : { index: 0, text, finish_reason }],
    usage: { prompt_tokens: promptTokens, completion_tokens: words.length, total_tokens: promptTokens + words.length },
  };
}

// What a generation request is answered with: a refusal, or the reply to write.
function generation(path, body, response) {
  const chat = path === '/chat/completions';
  if (embeddingOnly) return refusal(501, 'This server does not support completions. Start it without `--embeddings`', 'not_supported_error');
  const messages = chat ? (Array.isArray(body.messages) ? body.messages : null) : null;
  if (chat && !messages) return refusal(400, '\'messages\' is required', 'invalid_request_error');
  if (chat && hasImage(messages)) return refusal(500, 'image input is not supported - hint: if this is unexpected, you may need to provide the mmproj', 'server_error');
  const promptTokens = chat
    ? messages.reduce((sum, message) => sum + TEMPLATE_TOKENS + tokensIn(textOf(message?.content)), 0)
    : tokensIn(Array.isArray(body.prompt) ? body.prompt.join('') : body.prompt ?? '');
  promptTokensTotal += promptTokens;
  const limit = body.max_tokens ?? body.max_completion_tokens ?? body.n_predict;
  const maxTokens = Number.isInteger(limit) && limit >= 0 ? limit : undefined;
  if (body.stream) {
    streamReply(response, { chat, maxTokens, includeUsage: body.stream_options?.include_usage === true, promptTokens });
    return null;
  }
  return { status: 200, body: wholeReply({ chat, maxTokens, promptTokens }) };
}

function embeddings(body) {
  if (!embeddingOnly) return refusal(501, 'This server does not support embeddings. Start it with `--embeddings`', 'not_supported_error');
  const inputs = Array.isArray(body.input) ? body.input : [body.input];
  if (!inputs.length || inputs.some(input => typeof input !== 'string')) return refusal(400, '\'input\' must be a string or a list of strings', 'invalid_request_error');
  const promptTokens = inputs.reduce((sum, input) => sum + Math.max(1, tokensIn(input)), 0);
  promptTokensTotal += promptTokens;
  return {
    status: 200,
    body: {
      object: 'list',
      model: id,
      data: inputs.map((input, index) => ({ object: 'embedding', index, embedding: vectorOf(input) })),
      usage: { prompt_tokens: promptTokens, total_tokens: promptTokens },
    },
  };
}

const server = createServer((request, response) => {
  const answer = ({ status, body }) => response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
  const path = (request.url ?? '/').split('?')[0].replace(/^\/v1(?=\/)/, '');
  if (request.method === 'GET') {
    if (path === '/health') return answer({ status: 200, body: { status: 'ok' } });
    if (path === '/props') return answer({ status: 200, body: { model_path: model, total_slots: 1, chat_template: '' } });
    if (path === '/models') return answer({ status: 200, body: { object: 'list', data: [{ id, object: 'model', created: 0, owned_by: 'llamacpp' }] } });
    if (path === '/metrics') {
      response.writeHead(200, { 'Content-Type': 'text/plain; version=0.0.4' });
      return response.end(`# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total ${promptTokensTotal}\n# TYPE llamacpp:tokens_predicted_total counter\nllamacpp:tokens_predicted_total ${predictedTotal}\n`);
    }
  }
  if (request.method === 'POST' && ['/chat/completions', '/completions', '/embeddings'].includes(path)) {
    let text = '';
    request.setEncoding('utf8');
    request.on('data', part => (text += part));
    request.on('end', () => {
      let body;
      try {
        body = JSON.parse(text);
      } catch {
        return answer(refusal(400, 'the request is not JSON', 'invalid_request_error'));
      }
      const answered = path === '/embeddings' ? embeddings(body) : generation(path, body, response);
      if (answered) answer(answered);
    });
    return;
  }
  return answer(refusal(404, 'File Not Found', 'not_found_error'));
});

server.listen(0, '127.0.0.1', () => console.log((server.address() as AddressInfo).port));
