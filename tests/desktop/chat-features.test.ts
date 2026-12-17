// Chat's own features in the real page, against a real node and a real engine: branching on an
// edit, a conversation's sampling options, searching and pinning, system prompt presets, the
// Markdown export, attaching images, and the Options a model honors.
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { crc32, deflateSync } from 'node:zlib';
import { chromium, type Page } from 'playwright';

import { CONVERSATIONS_KEY, SYSTEM_PRESETS_KEY } from '../../src/page/store/storage.ts';
import { MAX_CHAT_IMAGE_BYTES, MAX_CHAT_IMAGES, MAX_STORED_IMAGE_CHARS, conversationMarkdown, newConversation } from '../../src/shared/ui/conversations.ts';
import { acceptNotice, ALONE, ENGINES, llamaServerOrStandIn, MODEL, request, rewrittenGguf, ROOT, scratchDir, settled, startKeyedEngine, startNode, stateWhen } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

// The page leaves sampling to the engine, so the engine samples greedily: a prompt gets the same reply every time.
const GREEDY = ['--temp', '0'];
// Short replies keep each turn quick; the page sends this as `max_tokens`.
const MAX_TOKENS = 12;

// A node with `engine` and the chat open in Chromium, its model chosen and replies kept short.
async function openChat(t, engine) {
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.goto(node.url);
  await showChat(page);
  await page.locator('#chat-options-btn').click();
  await page.locator('#chat-max-tokens').fill(String(MAX_TOKENS));
  await page.locator('#chat-options-btn').click();
  const { body } = await request(node, 'GET', '/api/state');
  return { page, modelId: body.engines[0].models[0].model_id as string };
}

async function showChat(page: Page) {
  await acceptNotice(page);
  await page.locator('#nav [data-view="chat"]').click();
  await page.locator('#model-menu [data-model-id][aria-selected="true"]').waitFor({ state: 'attached' });
}

const saved = (page: Page) => page.evaluate(key => JSON.parse(localStorage.getItem(key)), CONVERSATIONS_KEY);
const openConversation = async (page: Page) => {
  const store = await saved(page);
  return store.conversations.find(c => c.id === store.current);
};

// Sends `text` from the composer and resolves to the request body once the reply to it is saved
// and the composer is idle again.
async function send(page: Page, text: string) {
  const sent = page.waitForRequest(req => req.url().endsWith('/v1/chat/completions'));
  await page.locator('#chat-prompt').fill(text);
  await page.locator('#chat-prompt').press('Enter');
  const req = await sent;
  await page.waitForFunction(({ key, text }) => {
    const store = JSON.parse(localStorage.getItem(key));
    const { messages } = store.conversations.find(c => c.id === store.current);
    const last = messages.at(-1);
    return messages.at(-2)?.content === text && last.role !== 'user' && !last.pending;
    // The reply is a real engine's: on a machine loaded by the whole suite it can take longer than
    // Playwright's default 30 s, which is no fault of the page.
  }, { key: CONVERSATIONS_KEY, text }, { timeout: 90_000 });
  await page.locator('#chat-send').waitFor();
  const { messages } = await openConversation(page);
  assert.equal(messages.at(-1).role, 'assistant', messages.at(-1).content);
  return req.postDataJSON();
}

const words = (text: string) => text.split(/\s+/).filter(Boolean).join(' ');
const shownReply = async (page: Page) => words(await page.locator('.chat-message.assistant .chat-bubble').innerText());
const shownPrompt = (page: Page) => page.locator('.chat-message.user .chat-bubble').innerText();

test('editing a message starts a branch, and the switcher shows each version with its own reply', { skip: await absent('chromium', 'llama-server') }, async t => {
  // A stand-in engine answers every prompt alike; llama-server's replies tell the versions apart.
  const engine = await ENGINES['llama-server'](t, MODEL, { options: GREEDY });
  const { page } = await openChat(t, engine);
  await send(page, 'Once upon a time');
  const [first, firstReply] = (await openConversation(page)).messages;

  await page.locator('.chat-message.user [data-act="edit"]').click();
  await page.locator('#chat-editing').waitFor();
  assert.equal(await page.locator('#chat-prompt').inputValue(), 'Once upon a time');
  const edited = await send(page, 'The little dog ran');
  // Only the version shown goes to the model.
  assert.deepEqual(edited.messages, [{ role: 'user', content: 'The little dog ran' }]);
  assert.equal(await page.locator('#chat-editing').isHidden(), true);

  const conversation = await openConversation(page);
  const secondReply = conversation.messages[1];
  assert.notEqual(secondReply.content, firstReply.content);
  assert.deepEqual(conversation.messages, [
    { role: 'user', content: 'The little dog ran', fork: { at: 1, tails: [[first, firstReply], null] } },
    secondReply,
  ]);
  const count = page.locator('.chat-branch__count');
  assert.equal(await count.innerText(), '2/2');
  assert.equal(await shownReply(page), words(secondReply.content));

  await page.locator('[data-act="branch-prev"]').click();
  await page.locator('.chat-branch__count', { hasText: '1/2' }).waitFor();
  assert.equal(await shownPrompt(page), 'Once upon a time');
  assert.equal(await shownReply(page), words(firstReply.content));
  assert.equal(await page.locator('[data-act="branch-prev"]').isDisabled(), true);
  await page.waitForFunction(key => {
    const store = JSON.parse(localStorage.getItem(key));
    return store.conversations[0].messages[0].fork?.at === 0;
  }, CONVERSATIONS_KEY);
  // Both versions are kept: the one shown in `messages`, the other in the fork.
  assert.deepEqual((await openConversation(page)).messages, [
    { ...first, fork: { at: 0, tails: [null, [{ role: 'user', content: 'The little dog ran' }, secondReply]] } },
    firstReply,
  ]);

  await page.locator('[data-act="branch-next"]').click();
  await page.locator('.chat-branch__count', { hasText: '2/2' }).waitFor();
  assert.equal(await shownPrompt(page), 'The little dog ran');
  assert.equal(await shownReply(page), words(secondReply.content));
});

test('the sampling options set for a conversation are sent with its request, and only those', { skip: await absent('chromium') }, async t => {
  const { page, modelId } = await openChat(t, await llamaServerOrStandIn(t, MODEL, { options: GREEDY }));
  await page.locator('#chat-options-btn').click();
  await page.locator('#chat-temperature').fill('0.7');
  await page.locator('#chat-top-p').fill('0.9');
  await page.locator('#chat-seed').fill('42');
  await page.locator('#chat-stop-sequences').fill('The end\nLily');
  await page.locator('#chat-options-btn').click();
  const body = await send(page, 'Once upon a time');
  assert.deepEqual(body, {
    model: modelId,
    messages: [{ role: 'user', content: 'Once upon a time' }],
    max_tokens: MAX_TOKENS,
    temperature: 0.7,
    top_p: 0.9,
    seed: 42,
    stop: ['The end', 'Lily'],
    mode: 'local',
    stream: true,
    stream_options: { include_usage: true },
  });
  assert.deepEqual((await openConversation(page)).sampling, { temperature: 0.7, top_p: 0.9, seed: 42, stop: ['The end', 'Lily'] });
});

test('searching finds a conversation by its text, and a pinned one stays on top after a reload', { skip: await absent('chromium') }, async t => {
  const { page } = await openChat(t, await llamaServerOrStandIn(t));
  const chat = (question: string, answer: string) => ({ ...newConversation(), messages: [{ role: 'user', content: question }, { role: 'assistant', content: answer }] });
  const conversations = [chat('Tell me about ships', 'They sail.'), chat('What is a lighthouse?', 'A tower with a lamp.'), chat('Name a bird', 'A robin.')];
  await page.evaluate(({ key, conversations }) => localStorage.setItem(key, JSON.stringify({ current: conversations[0].id, conversations })), { key: CONVERSATIONS_KEY, conversations });
  await page.reload();
  await showChat(page);
  const rows = () => page.locator('#conversations li[data-id]').evaluateAll(items => items.map(item => (item as HTMLElement).dataset.id));
  assert.deepEqual(await rows(), conversations.map(c => c.id));

  // A word of a reply finds its conversation, whatever its case.
  await page.locator('#chat-search').fill('TOWER lamp');
  await page.locator(`#conversations li[data-id="${conversations[1].id}"]:only-child`).waitFor();
  await page.locator('#chat-search').fill('nothing like this');
  await page.locator('#conversations .conversation--none').waitFor();
  await page.locator('#chat-search').fill('');
  await page.locator('#conversations li[data-id]').nth(2).waitFor();

  const last = conversations[2];
  await page.locator(`#conversations li[data-id="${last.id}"] [data-act="pin"]`).click();
  await page.locator(`#conversations li[data-id="${last.id}"][data-pinned]:first-child`).waitFor();
  await page.waitForFunction(({ key, id }) => JSON.parse(localStorage.getItem(key)).conversations.find(c => c.id === id).pinned === true, { key: CONVERSATIONS_KEY, id: last.id });
  assert.deepEqual(await rows(), [last.id, conversations[0].id, conversations[1].id]);
  // Pinning changes the flag alone: the stored order and every message stay as they were.
  const pinnedState = ({ id, messages, pinned }: { id: string, messages: unknown[], pinned?: boolean }) => ({ id, messages, pinned: pinned ?? false });
  assert.deepEqual((await saved(page)).conversations.map(pinnedState), [conversations[0], conversations[1], { ...last, pinned: true }].map(pinnedState));

  await page.reload();
  await showChat(page);
  assert.deepEqual(await rows(), [last.id, conversations[0].id, conversations[1].id]);
  assert.equal(await page.locator(`#conversations li[data-id="${last.id}"] [data-act="pin"]`).getAttribute('aria-pressed'), 'true');
});

test('a saved system prompt preset, applied to a new conversation, is sent as its system prompt', { skip: await absent('chromium') }, async t => {
  const { page } = await openChat(t, await llamaServerOrStandIn(t, MODEL, { options: GREEDY }));
  const prompt = 'Tell every story about a cat.';
  await page.locator('#chat-system-toggle').click();
  await page.locator('#chat-system').fill(prompt);
  await page.locator('#chat-preset-save').click();
  await page.locator('#modal #preset-name').fill('Cats');
  await page.locator('#modal button[type="submit"]').click();
  await page.locator('#modal #preset-name').waitFor({ state: 'detached' });
  assert.deepEqual(await page.evaluate(key => JSON.parse(localStorage.getItem(key)), SYSTEM_PRESETS_KEY), [{ name: 'Cats', text: prompt }]);
  await send(page, 'Once upon a time');

  await page.locator('#chat-new').click();
  await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).conversations.length === 2, CONVERSATIONS_KEY);
  assert.equal(await page.locator('#chat-system').inputValue(), '');
  await page.locator('#chat-preset').selectOption('Cats');
  await page.locator('#chat-preset-apply').click();
  assert.equal(await page.locator('#chat-system').inputValue(), prompt);
  const body = await send(page, 'Hello');
  assert.deepEqual(body.messages, [{ role: 'system', content: prompt }, { role: 'user', content: 'Hello' }]);
  const store = await saved(page);
  assert.deepEqual(store.conversations.map(c => c.system), [prompt, prompt]);
  assert.notEqual(store.conversations[0].id, store.conversations[1].id);
});

test('the Markdown export downloads the conversation with its messages', { skip: await absent('chromium') }, async t => {
  const { page } = await openChat(t, await llamaServerOrStandIn(t, MODEL, { options: GREEDY }));
  await page.locator('#chat-system-toggle').click();
  await page.locator('#chat-system').fill('Be brief.');
  await send(page, 'Once upon a time');
  await send(page, 'Then what happened?');
  const conversation = await openConversation(page);
  const [, firstReply, , secondReply] = conversation.messages;

  const download = page.waitForEvent('download');
  await page.locator('#chat-export').click();
  await page.locator('#chat-export-menu [data-export-as="markdown"]').click();
  const file = await download;
  assert.equal(file.suggestedFilename(), 'once-upon-a-time.md');
  const text = await readFile(await file.path(), 'utf8');
  assert.equal(text, conversationMarkdown(conversation));
  assert.ok(firstReply.content && secondReply.content);
  assert.equal(text, [
    '# Once upon a time',
    `Model: ${conversation.model_name}`,
    '**System prompt**\n\n> Be brief.',
    '## You\n\nOnce upon a time',
    `## Reply (${firstReply.model_name})\n\n${firstReply.content}`,
    '## You\n\nThen what happened?',
    `## Reply (${secondReply.model_name})\n\n${secondReply.content}`,
  ].join('\n\n') + '\n');
});

// A PNG file of `width` by `height` pixels, each given by `pixel(i)` as [r, g, b], written as the PNG specification lays one out.
function png(width: number, height: number, pixel: (i: number) => number[]) {
  const chunk = (type: string, data: Buffer) => {
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(Buffer.concat([Buffer.from(type), data])));
    return Buffer.concat([length, Buffer.from(type), data, crc]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 2, 0, 0, 0], 8);
  const rows = Buffer.alloc(height * (1 + 3 * width));
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) rows.set(pixel(y * width + x), y * (1 + 3 * width) + 1 + 3 * x);
  }
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', header), chunk('IDAT', deflateSync(rows)), chunk('IEND', Buffer.alloc(0))]);
}
// A one-pixel PNG of the gray `shade`, as the file picker hands it over, and the data URL the page keeps of it.
const pixelFile = (shade: number) => ({ name: `pixel-${shade}.png`, mimeType: 'image/png', buffer: png(1, 1, () => [shade, shade, shade]) });
const dataUrlOf = (file: { mimeType: string, buffer: Buffer }) => `data:${file.mimeType};base64,${file.buffer.toString('base64')}`;
// The images attached to the message being written, as the composer's thumbnails show them.
const thumbnails = (page: Page) => page.locator('#chat-attachments img').evaluateAll(images => images.map(image => (image as HTMLImageElement).src));

// A node with `engines` (each { url, model }) whose models are all shared, so that each is asked
// what it can do, with the chat open in Chromium. Resolves to the page, the node and each model's
// id by its name.
async function openChatWith(t, engines: { url: string, model: string }[], settings = {}) {
  const names = engines.map(engine => engine.model);
  const node = await startNode(t, { ...ALONE, engines: engines.map(engine => engine.url), shared_models: names, public_override: names, ...settings });
  await stateWhen(node, state => state.engines.flatMap(engine => engine.models).filter(model => model.capabilities).length === engines.length);
  const ids = Object.fromEntries(node.facade.state().engines.flatMap(engine => engine.models).map(model => [model.name, model.model_id]));
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.goto(node.url);
  await showChat(page);
  return { page, node, ids };
}

async function chooseModel(page: Page, modelId: string) {
  await page.locator('#chat-model').click();
  await page.locator(`#model-menu [data-model-id="${modelId}"]`).click();
  await page.locator(`#model-menu [data-model-id="${modelId}"][aria-selected="true"]`).waitFor({ state: 'attached' });
}

// Counts the requests the page sends for a reply from now on.
function countChats(page: Page) {
  const sent: unknown[] = [];
  page.on('request', req => {
    if (req.url().endsWith('/v1/chat/completions')) sent.push(req);
  });
  return sent;
}

test('an image attached for a model that takes images is sent as an image_url part of exactly that data URL, and a model that does not take them has no attach control and is sent none', { skip: await absent('chromium') }, async t => {
  // A real engine that answers any chat, pictures included, as a vision model's engine does; and
  // the fixture, served as llama-server serves a model started without a projector, which refuses them.
  const [vision, text] = await Promise.all([startKeyedEngine(t, '', 'sees-pictures'), llamaServerOrStandIn(t)]);
  const { page, node, ids } = await openChatWith(t, [vision, text]);
  const models = Object.fromEntries(node.facade.state().engines.flatMap(engine => engine.models).map(model => [model.name, model]));
  assert.deepEqual([models[vision.model].capabilities.images, models[text.model].capabilities.images], [true, false]);

  await chooseModel(page, ids[text.model]);
  assert.equal(await page.locator('#chat-attach').isHidden(), true);
  await chooseModel(page, ids[vision.model]);
  await page.locator('#chat-attach').waitFor({ state: 'visible' });
  const file = pixelFile(200);
  const chooser = page.waitForEvent('filechooser');
  await page.locator('#chat-attach').click();
  await (await chooser).setFiles(file);
  await page.locator('#chat-attachments img').waitFor();
  assert.deepEqual(await thumbnails(page), [dataUrlOf(file)]);
  const body = await send(page, 'What is in this picture?');
  assert.deepEqual(body.messages, [{ role: 'user', content: [{ type: 'text', text: 'What is in this picture?' }, { type: 'image_url', image_url: { url: dataUrlOf(file) } }] }]);
  assert.deepEqual((await openConversation(page)).messages[0], { role: 'user', content: 'What is in this picture?', images: [dataUrlOf(file)] });
  assert.equal(await page.locator('#chat-attachments').isHidden(), true, 'a sent image leaves the composer');

  // Attached for the vision model, then the model is changed: the control and the tray go, and the image is not sent.
  await page.locator('#chat-new').click();
  await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).conversations.length === 2, CONVERSATIONS_KEY);
  await chooseModel(page, ids[vision.model]);
  await page.locator('#chat-attach-input').setInputFiles(pixelFile(100));
  await page.locator('#chat-attachments img').waitFor();
  await chooseModel(page, ids[text.model]);
  assert.deepEqual([await page.locator('#chat-attach').isHidden(), await page.locator('#chat-attachments').isHidden()], [true, true]);
  const plain = await send(page, 'Once upon a time');
  assert.deepEqual(plain.messages, [{ role: 'user', content: 'Once upon a time' }]);
  assert.deepEqual((await openConversation(page)).messages[0], { role: 'user', content: 'Once upon a time' });
});

test('more images than a message carries are left out with the page\'s message, a picture over the size limit is scaled down to fit, a file that is no image is refused, and none of it sends anything', { skip: await absent('chromium') }, async t => {
  const vision = await startKeyedEngine(t, '', 'sees-pictures');
  const { page } = await openChatWith(t, [vision]);
  await page.locator('#chat-attach').waitFor({ state: 'visible' });
  const sent = countChats(page);
  const status = page.locator('#chat-attach-status');

  // Chosen in two goes, the second taking the message past the limit: the images over it are left out, and the page says why.
  const files = Array.from({ length: MAX_CHAT_IMAGES + 1 }, (_, i) => pixelFile(10 * i));
  await page.locator('#chat-attach-input').setInputFiles(files.slice(0, 5));
  await page.locator('#chat-attachments img').nth(4).waitFor();
  assert.equal(await status.isHidden(), true);
  await page.locator('#chat-attach-input').setInputFiles(files.slice(5));
  await status.filter({ hasText: 'A message carries at most' }).waitFor();
  assert.equal(await status.innerText(), `A message carries at most ${MAX_CHAT_IMAGES} images.`);
  assert.deepEqual(await thumbnails(page), files.slice(0, MAX_CHAT_IMAGES).map(dataUrlOf));
  assert.equal(sent.length, 0);
  await page.locator('#chat-attachments [data-unattach]').first().waitFor();
  for (let left = MAX_CHAT_IMAGES; left > 0; left--) await page.locator('#chat-attachments [data-unattach="0"]').click();
  assert.equal(await page.locator('#chat-attachments').isHidden(), true);

  // Noise does not compress: a picture of it is larger than one image a request may carry.
  let seed = 1;
  const noise = { name: 'noise.png', mimeType: 'image/png', buffer: png(1024, 1024, () => [0, 0, 0].map(() => (seed = (seed * 1664525 + 1013904223) >>> 0) >>> 24)) };
  assert.ok(noise.buffer.length > MAX_CHAT_IMAGE_BYTES);
  await page.locator('#chat-attach-input').setInputFiles(noise);
  await page.locator('#chat-attachments img').waitFor();
  const [scaled] = await thumbnails(page);
  assert.match(scaled, /^data:image\/webp;base64,[A-Za-z0-9+/]+={0,2}$/);
  assert.ok(scaled.length <= MAX_STORED_IMAGE_CHARS, `${scaled.length} characters`);
  assert.equal(await status.isHidden(), true);

  await page.locator('#chat-attach-input').setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('not a picture') });
  await status.filter({ hasText: 'not attached' }).waitFor();
  assert.equal(await status.innerText(), 'One file was not attached: only PNG, JPEG, GIF and WebP images that can be read.');
  assert.deepEqual(await thumbnails(page), [scaled]);
  assert.equal(sent.length, 0);

  // What was attached is what is sent.
  const body = await send(page, 'Describe it');
  assert.deepEqual(body.messages[0].content, [{ type: 'text', text: 'Describe it' }, { type: 'image_url', image_url: { url: scaled } }]);
  assert.equal(sent.length, 1);
});

// A Hugging Face cache snapshot of a small model the GPU Pool can run: its config and a minimal safetensors file.
async function poolSnapshot(cacheDir: string) {
  const dir = join(cacheDir, 'models--TestOrg--ChatPool-1B', 'snapshots', '0123456789abcdef');
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, 'config.json'), JSON.stringify({ model_type: 'qwen3', num_hidden_layers: 4, hidden_size: 32, vocab_size: 100, max_position_embeddings: 4096 }));
  const header = Buffer.from(JSON.stringify({ 'model.embed_tokens.weight': { dtype: 'BF16', shape: [4, 4], data_offsets: [0, 32] } }));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  await writeFile(join(dir, 'model.safetensors'), Buffer.concat([length, header, Buffer.alloc(32)]));
  return dir;
}

// A chat template that reads the switch a thinking model's template reads (`enable_thinking`), as
// Qwen3's does; llama-server shows it at /props, which is how the node learns the model reasons.
const THINKING_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}{% if enable_thinking is defined and not enable_thinking %}{% endif %}";
const SAMPLING_LABELS = ['temperature', 'top_p', 'frequency_penalty', 'presence_penalty', 'seed', 'stop'];

test('Options show only the sampling a model\'s engine honors, and the Thinking switch only for a model that reasons', { skip: await absent('chromium', 'llama-server'), timeout: 120_000 }, async t => {
  const thinkingFile = await rewrittenGguf(MODEL, join(await scratchDir(), 'thinking.gguf'), { 'tokenizer.chat_template': THINKING_TEMPLATE });
  const [plain, thinking] = await Promise.all([ENGINES['llama-server'](t), ENGINES['llama-server'](t, thinkingFile)]);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-chat-pool-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const node = await startNode(t, { ...ALONE, engines: [plain.url, thinking.url], pipeline_model_dir: await poolSnapshot(cacheDir) }, undefined, {
    pipelineWorkerCommand: [process.execPath, join(ROOT, 'tests/support/pipeline-mock-worker.mts')],
    hfCacheDir: cacheDir,
  });
  const started = await request(node, 'POST', '/api/pipeline/start', {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  // The pool's model is offered under its name while its files are read, and under its fingerprint from then on.
  const state = await stateWhen(node, s => s.engines.some(engine => engine.url === started.body.pipeline.url && engine.models.length > 0) && settled(s));
  const modelOf = url => state.engines.find(engine => engine.url === url).models[0];
  const [plainModel, thinkingModel, poolModel] = [plain.url, thinking.url, started.body.pipeline.url].map(modelOf);
  assert.deepEqual([plainModel, thinkingModel, poolModel].map(model => [model.sampling, model.thinking]), [
    [SAMPLING_LABELS, false], [SAMPLING_LABELS, true], [['temperature', 'top_p', 'seed'], null],
  ]);

  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.goto(node.url);
  await showChat(page);
  // What the Options popover shows for the model chosen: each sampling field by what it sets, and the Thinking switch.
  const options = async (modelId: string) => {
    await chooseModel(page, modelId);
    await page.locator('#chat-options-btn').click();
    await page.locator('#chat-options-pop').waitFor({ state: 'visible' });
    const fields = [];
    for (const field of SAMPLING_LABELS) if (await page.locator(`#chat-options-pop label[data-sampling="${field}"]`).isVisible()) fields.push(field);
    const shown = { fields, thinking: await page.locator('#chat-thinking').isVisible() };
    await page.locator('#chat-options-btn').click();
    await page.locator('#chat-options-pop').waitFor({ state: 'hidden' });
    return shown;
  };
  assert.deepEqual(await options(poolModel.model_id), { fields: ['temperature', 'top_p', 'seed'], thinking: false });
  assert.deepEqual(await options(plainModel.model_id), { fields: SAMPLING_LABELS, thinking: false });
  assert.deepEqual(await options(thinkingModel.model_id), { fields: SAMPLING_LABELS, thinking: true });
  assert.deepEqual(await options(poolModel.model_id), { fields: ['temperature', 'top_p', 'seed'], thinking: false });
});
