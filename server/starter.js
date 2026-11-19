// Gets a newcomer from no inference server to a first model, through Ollama: says what
// is installed and running, starts Ollama when it is installed and idle, and downloads a
// starter model through Ollama's own API. Nothing is ever installed from here.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { access, constants, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { delimiter, join } from 'node:path';
import { createInterface } from 'node:readline';

import { termsOf } from './license-terms.js';
import { OLLAMA, OTHER_ENGINES, PERMISSIVE_LICENSES, STARTER_MODELS } from './starter-data.js';

// A port with nothing behind it refuses at once; this bounds the wait on one that accepts and then says nothing.
const PROBE_TIMEOUT_MS = 2000;
// What `ollama serve` logs once it accepts requests.
const OLLAMA_READY_TEXT = 'Listening on';
// The status that closes a download that worked.
const OLLAMA_SUCCESS = 'success';
// How much of Ollama's own words is passed on when it fails.
const MAX_REASON_LENGTH = 300;
const OPENAI_PATH = /\/v1\/?$/;

// A request the starter cannot carry out, with the HTTP status that says why.
export class StarterError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// The starter models whose license, as recorded with each, lets anyone serve them.
export const offeredModels = (models = STARTER_MODELS) => models
  .map(model => ({ ...model, license: termsOf({ id: model.license }).license }))
  .filter(model => PERMISSIVE_LICENSES.includes(model.license));

const locate = (location, { env, homeDir }) => location
  .replace(/^~/, homeDir)
  .replace(/%(\w+)%/g, (_, name) => env[name] ?? '');

async function isProgram(path) {
  try {
    await access(path, constants.X_OK);
    return (await stat(path)).isFile();
  } catch (e) {
    if (['ENOENT', 'ENOTDIR', 'EACCES'].includes(e.code)) return false;
    throw e;
  }
}

// The path of an engine's program, or null: looked for on PATH first, then where the engine's
// own installers put it, since a service or a desktop app often runs with a short PATH.
export async function findBinary({ binary, locations }, { platform, env, homeDir }) {
  const file = platform === 'win32' ? `${binary}.exe` : binary;
  const directories = [
    ...(env.PATH ?? '').split(delimiter).filter(Boolean),
    ...(locations[platform] ?? []).map(location => locate(location, { env, homeDir })),
  ];
  for (const directory of directories) {
    const path = join(directory, file);
    if (await isProgram(path)) return path;
  }
  return null;
}

// Yields each JSON document of a body that holds one per line, as Ollama streams them.
async function* jsonLines(body) {
  const decoder = new TextDecoder();
  let unfinished = '';
  for await (const chunk of body) {
    const lines = (unfinished + decoder.decode(chunk, { stream: true })).split('\n');
    unfinished = lines.pop();
    for (const line of lines) if (line.trim()) yield JSON.parse(line);
  }
  if (unfinished.trim()) yield JSON.parse(unfinished);
}

export class Starter {
  #engineUrl;
  #apiUrl;
  #where;
  #child = null;
  #pull = null; // { progress: { model, status, completed, total }, cancel }
  #killChild = () => this.#child?.kill();

  // `engineUrl` is Ollama's OpenAI-compatible address, the one the node uses it by.
  constructor({ engineUrl, platform = process.platform, env = process.env, homeDir = homedir() }) {
    this.#engineUrl = engineUrl;
    this.#apiUrl = engineUrl.replace(OPENAI_PATH, '');
    this.#where = { platform, env, homeDir };
  }

  get engineUrl() {
    return this.#engineUrl;
  }

  // What Ollama answers at `path`, or null when nothing answers there.
  async #ask(path) {
    try {
      const response = await fetch(this.#apiUrl + path, { signal: AbortSignal.timeout(PROBE_TIMEOUT_MS) });
      return response.ok ? await response.json() : null;
    } catch (e) {
      // Nothing listening, no answer in time, or an answer that is not JSON: not Ollama.
      if (e instanceof TypeError || e instanceof SyntaxError || e.name === 'TimeoutError') return null;
      throw e;
    }
  }

  async #installCommand() {
    const { platform } = this.#where;
    const install = OLLAMA.install_command[platform];
    if (!install) return null;
    return await findBinary(install.needs, this.#where) && install.command;
  }

  async status() {
    const [version, path, installCommand, others] = await Promise.all([
      this.#ask('/api/version'),
      findBinary(OLLAMA, this.#where),
      this.#installCommand(),
      Promise.all(OTHER_ENGINES.map(async engine => ({
        name: engine.name, path: await findBinary(engine, this.#where), start_command: engine.start_command,
      }))),
    ]);
    const pulled = version ? (await this.#ask('/api/tags'))?.models?.map(model => model.name) ?? [] : [];
    return {
      ollama: {
        engine_url: this.#engineUrl,
        running: version !== null,
        version: version?.version ?? null,
        path,
        // True while the Ollama that answers is the one this node started and will stop.
        started_here: this.#child !== null,
        download_url: OLLAMA.download_url[this.#where.platform] ?? null,
        install_command: installCommand,
      },
      other_engines: others.filter(engine => engine.path),
      models: offeredModels().map(({ name, publisher, size_bytes, license }) => ({
        name, publisher, size_bytes, license, pulled: pulled.includes(name),
      })),
      pull: this.#pull && { ...this.#pull.progress },
    };
  }

  // Runs `ollama serve` as a child of this node and resolves once it accepts requests.
  // An Ollama that already answers is left alone, so there is never a second copy.
  async start() {
    if (this.#child) throw new StarterError(409, 'Ollama was already started here');
    if (await this.#ask('/api/version')) throw new StarterError(409, 'Ollama is already running');
    const path = await findBinary(OLLAMA, this.#where);
    if (!path) throw new StarterError(409, 'Ollama is not installed on this device');

    const child = spawn(path, ['serve'], {
      env: { ...this.#where.env, OLLAMA_HOST: new URL(this.#apiUrl).host },
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    this.#child = child;
    const gone = () => {
      this.#child = null;
      process.off('exit', this.#killChild);
    };
    // The last chance to stop it when the node ends without being closed.
    process.once('exit', this.#killChild);
    const log = createInterface({ input: child.stderr });
    let last = '';
    await new Promise((resolve, reject) => {
      // Reading goes on after it is ready, so Ollama never blocks on a full pipe.
      log.on('line', line => {
        if (line.includes(OLLAMA_READY_TEXT)) resolve();
        else last = line;
      });
      child.once('exit', () => {
        gone();
        reject(new StarterError(502, `Ollama stopped before it was ready: ${last.slice(0, MAX_REASON_LENGTH)}`));
      });
      child.on('error', e => {
        console.warn('[starter]', e);
        // A program that never started has no exit to wait for.
        if (child.pid === undefined) gone();
        reject(new StarterError(502, `Could not run ${path}: ${e.message}`));
      });
    });
  }

  // Downloads a starter model through Ollama, calling `onProgress` with { model, status,
  // completed, total } as bytes arrive. Resolves to 'ready', or to 'canceled' when `signal`
  // was aborted or cancel() was called; Ollama keeps the part it has and resumes from it.
  async pull(name, { onProgress, signal }) {
    if (!offeredModels().some(model => model.name === name)) throw new StarterError(400, 'model must be one of the starter models');
    if (this.#pull) throw new StarterError(409, `${this.#pull.progress.model} is still downloading`);
    const canceler = new AbortController();
    const stop = AbortSignal.any([canceler.signal, signal]);
    const progress = { model: name, status: 'starting', completed: 0, total: 0 };
    this.#pull = { progress, cancel: () => canceler.abort() };
    // Ollama reports each layer on its own; the download as a whole is their sum.
    const layers = new Map();
    const sum = key => [...layers.values()].reduce((total, layer) => total + layer[key], 0);
    try {
      const response = await fetch(`${this.#apiUrl}/api/pull`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: name }), signal: stop,
      });
      if (!response.ok) throw new StarterError(502, `Ollama answered ${response.status}: ${(await response.text()).slice(0, MAX_REASON_LENGTH)}`);
      for await (const event of jsonLines(response.body)) {
        if (event.error) throw new StarterError(502, `Ollama could not download ${name}: ${String(event.error).slice(0, MAX_REASON_LENGTH)}`);
        if (event.digest) layers.set(event.digest, { total: event.total ?? 0, completed: event.completed ?? 0 });
        // Ollama's last report on a layer can come before its last bytes; success means all of them arrived.
        if (event.status === OLLAMA_SUCCESS) for (const layer of layers.values()) layer.completed = layer.total;
        Object.assign(progress, { status: event.status, completed: sum('completed'), total: sum('total') });
        onProgress({ ...progress });
      }
      if (progress.status !== OLLAMA_SUCCESS) throw new StarterError(502, `Ollama ended the download of ${name} before it was complete`);
      return 'ready';
    } catch (e) {
      if (stop.aborted) return 'canceled';
      // fetch reports every network failure as a TypeError whose cause says what happened.
      if (e instanceof TypeError) throw new StarterError(502, `Could not reach Ollama at ${this.#apiUrl}: ${e.cause?.message ?? e.message}`);
      if (e instanceof SyntaxError) throw new StarterError(502, `Ollama at ${this.#apiUrl} did not answer with JSON`);
      throw e;
    } finally {
      this.#pull = null;
    }
  }

  cancel() {
    if (!this.#pull) throw new StarterError(409, 'No model is downloading');
    this.#pull.cancel();
  }

  // Ends any download and the Ollama this node started; one it did not start is left running.
  async stop() {
    this.#pull?.cancel();
    const child = this.#child;
    if (!child) return;
    child.kill();
    await once(child, 'exit');
  }
}
