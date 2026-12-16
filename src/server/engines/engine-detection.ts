// Finds inference servers already running on this machine, so the owner picks
// from a list instead of typing addresses.
import { execFile as execFileCb } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFileCb);

export const OLLAMA_URL = 'http://localhost:11434/v1';

// Where each engine listens when started with its defaults.
// Using 127.0.0.1 avoids Windows Node 22's ~2s IPv6 (::1) connect delay when an engine
// like llama-server binds IPv4 127.0.0.1 only.
export const KNOWN_ENGINES = [
  { name: 'Ollama', url: OLLAMA_URL },
  { name: 'LM Studio', url: 'http://127.0.0.1:1234/v1' },
  { name: 'llama-server', url: 'http://127.0.0.1:8080/v1' },
  { name: 'llama-server', url: 'http://127.0.0.1:9931/v1' },
  { name: 'llama-server', url: 'http://127.0.0.1:8081/v1' },
  { name: 'llama-server', url: 'http://127.0.0.1:8082/v1' },
  { name: 'vLLM', url: 'http://127.0.0.1:8000/v1' },
  { name: 'radiance', url: 'http://127.0.0.1:8001/v1' },
  { name: 'Jan', url: 'http://127.0.0.1:1337/v1' },
  { name: 'KoboldCpp', url: 'http://127.0.0.1:5001/v1' },
  { name: 'text-generation-webui or TabbyAPI', url: 'http://127.0.0.1:5000/v1' },
  { name: 'GPT4All', url: 'http://127.0.0.1:4891/v1' },
];

const ENGINE_PROCESS_NAMES = [
  { match: /llama[-_]?server|llama\.cpp|server\.exe/i, name: 'llama-server' },
  { match: /ollama/i, name: 'Ollama' },
  { match: /lm.?studio|lms/i, name: 'LM Studio' },
  { match: /vllm/i, name: 'vLLM' },
  { match: /mlx_lm/i, name: 'mlx_lm.server' },
  { match: /kobold/i, name: 'KoboldCpp' },
  { match: /radiance/i, name: 'radiance' },
];

// A port with nothing behind it refuses at once; this bounds the wait on one that accepts and then says nothing.
const PROBE_TIMEOUT_MS = 2000;

async function fetchListing(url) {
  let response;
  try {
    response = await fetch(`${url}/models`, { signal: AbortSignal.timeout(PROBE_TIMEOUT_MS), redirect: 'error' });
  } catch (e) {
    if (e instanceof TypeError || e.name === 'TimeoutError' || e.name === 'AbortError') return null;
    throw e;
  }
  if (!response.ok) {
    await response.body?.cancel();
    return null;
  }
  try {
    return await response.json();
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
}

// The models an engine at `url` lists, or null when nothing usable answers there.
async function probe(url) {
  let listing = null;
  // On Windows, `localhost` resolves to ::1 first and stalls ~2s against IPv4-only llama-server.
  // Try 127.0.0.1 first whenever a candidate specifies `localhost`.
  const ipv4Url = url.includes('://localhost:') ? url.replace('://localhost:', '://127.0.0.1:') : null;
  if (ipv4Url) listing = await fetchListing(ipv4Url);
  if (!listing) listing = await fetchListing(url);
  if (!listing) return null;

  const items = Array.isArray(listing?.data)
    ? listing.data
    : Array.isArray(listing?.models)
      ? listing.models
      : null;
  if (!items) return null;
  // Another µSwarm node answers the same API; using it as an engine would relay requests in a loop.
  // A node of a release before the rename marks its models `sidecar` (migration only: still refused).
  if (items.some(model => model?.uswarm || model?.sidecar)) return null;
  return items
    .map(model => (typeof model?.id === 'string' ? model.id : typeof model?.name === 'string' ? model.name : null))
    .filter(Boolean);
}

// Inspects local listening TCP ports of known inference engine processes (such as `llama-server.exe`
// started on any custom `--port`) so µSwarm detects running servers even off default ports.
export async function discoverRunningEngineCandidates({
  platform = process.platform,
  exec = execFileAsync,
  excludePorts = new Set(),
} = {}) {
  const results = [];
  const seenPorts = new Set(excludePorts);
  const addPort = (port, procName) => {
    const num = Number(port);
    if (!Number.isInteger(num) || num < 1024 || num > 65535 || seenPorts.has(num)) return;
    const matched = ENGINE_PROCESS_NAMES.find(p => p.match.test(procName));
    if (!matched) return;
    seenPorts.add(num);
    results.push({ name: matched.name, url: `http://127.0.0.1:${num}/v1` });
  };

  try {
    if (platform === 'win32') {
      const [{ stdout: taskOut }, { stdout: netOut }] = await Promise.all([
        exec('tasklist', ['/FO', 'CSV', '/NH'], { timeout: 2500 }),
        exec('netstat', ['-ano', '-p', 'TCP'], { timeout: 2500 }),
      ]);
      const pidToName = new Map();
      for (const line of String(taskOut || '').split(/\r?\n/)) {
        const m = line.match(/^"([^"]+)","(\d+)"/);
        if (m) pidToName.set(m[2], m[1]);
      }
      for (const line of String(netOut || '').split(/\r?\n/)) {
        if (!/\bLISTENING\b/i.test(line)) continue;
        const parts = line.trim().split(/\s+/);
        if (parts.length < 5) continue;
        const localAddr = parts[1];
        const pid = parts[parts.length - 1];
        const procName = pidToName.get(pid);
        if (!procName) continue;
        const portMatch = localAddr.match(/:(\d+)$/);
        if (portMatch) addPort(portMatch[1], procName);
      }
    } else {
      const { stdout } = await exec('lsof', ['-nP', '-iTCP', '-sTCP:LISTEN'], { timeout: 2500 });
      for (const line of String(stdout || '').split(/\r?\n/).slice(1)) {
        const parts = line.trim().split(/\s+/);
        if (parts.length < 9) continue;
        const procName = parts[0];
        const addrPart = parts[parts.length - 2] || parts[parts.length - 1];
        const portMatch = addrPart.match(/:(\d+)$/);
        if (portMatch) addPort(portMatch[1], procName);
      }
    }
  } catch {
    // Process inspection is strictly best-effort; default KNOWN_ENGINES probing still runs.
  }
  return results;
}

// Resolves to the candidates that answered, each with the model names it serves.
export async function detectEngines({
  candidates = KNOWN_ENGINES,
  ownPort = null,
  discoverProcesses = candidates === KNOWN_ENGINES,
  platform = process.platform,
  exec = execFileAsync,
} = {}) {
  const excludePorts = new Set();
  if (ownPort) excludePorts.add(Number(ownPort));
  for (const c of candidates) {
    try {
      const p = Number(new URL(c.url).port);
      if (p) excludePorts.add(p);
    } catch {}
  }
  const extra = discoverProcesses
    ? await discoverRunningEngineCandidates({ platform, exec, excludePorts })
    : [];
  const all = [...candidates, ...extra];
  const found = await Promise.all(all.map(async candidate => {
    const models = await probe(candidate.url);
    return models && { ...candidate, models };
  }));
  return found.filter(Boolean);
}
