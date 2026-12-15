// `uswarm models`: lists the models a running node can answer with, and changes its own: share
// and unshare (the `shared_models` setting), pull a Hugging Face repository and follow the
// download, and delete a model's files.
import { setTimeout as sleep } from 'node:timers/promises';

import { clientFor, confirmed, CliUsageError, NODE_OPTIONS, NODE_OPTIONS_USAGE, parseOptions, println, styleOf } from '../cli-command.ts';
import type { CliCommand, CliIo } from '../cli-command.ts';
import { NodeClientError } from '../node-client.ts';
import type { NodeClient } from '../node-client.ts';
import { columns } from '../terminal-style.ts';
import type { TerminalStyle } from '../terminal-style.ts';

// How often `models pull` asks the node how its download is going.
const PULL_POLL_MS = 1000;
// Polls in a row that may not find the download before it counts as gone.
const MISSING_POLLS = 3;
const FINISHED = new Set(['completed', 'done']);
const STOPPED = new Set(['failed', 'canceled', 'cancelled', 'error']);

const MODELS_USAGE = `Usage: uswarm models [--url <url>] [--json]
       uswarm models share <name>
       uswarm models unshare <name>
       uswarm models pull <org/repo> [--file <name>] [--revision <rev>]
       uswarm models delete <model_id> [--yes]

With no subcommand, lists the models a running node can answer with: those of its own engines,
and those its peers serve. The names are what a client puts in "model".

  share <name>      Offer a model of this node's engines to peers, named as its engine reports it
                    (as in "uswarm status --json", engines[].models[].name). It reaches peers once its
                    license and what it can do allow
  unshare <name>    Stop offering it
  pull <org/repo>   Download a Hugging Face repository into the models folder, from peers first, and
                    follow the download until it finishes or fails
    --file <name>     One file of the repository, needed when it holds several GGUF quantizations
    --revision <rev>  "main" (the default) or a full commit id
  delete <model_id> Delete a downloaded model's files for good. Asks first on a terminal; elsewhere
                    it needs --yes
    --yes, -y         Delete without asking

${NODE_OPTIONS_USAGE}`;

// The models a node can answer with (GET /v1/models), as a table.
export function renderModels(models: any[], style: TerminalStyle): string {
  if (!models.length) return style.warn('No models yet: give the node an engine (uswarm start --engine <url>), or wait for peers.');
  const rows = models.map(m => [m.id, m.owned_by === 'local' ? 'this machine' : 'peers', (m.sidecar?.capabilities ?? []).join(', ') || style.dim('not asked yet')]);
  return columns([[style.dim('MODEL'), style.dim('FROM'), style.dim('CAN DO')], ...rows]);
}

// A number of bytes as a person reads it: "812 MB", "4.7 GB".
export function formatBytes(bytes: number): string {
  const units = ['B', 'kB', 'MB', 'GB', 'TB'];
  let value = Math.max(0, Number(bytes) || 0);
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  return `${unit && value < 10 ? value.toFixed(1) : Math.round(value)} ${units[unit]}`;
}

// One download of `state.downloads` in one line: its name, how far it is, how fast and from how many peers.
export function renderDownload(download: any): string {
  const done = Number(download.downloaded_bytes) || 0;
  const total = Number(download.total_bytes) || 0;
  const parts = [download.name ?? download.model_id, download.status];
  if (total > 0) parts.push(`${Math.floor((done / total) * 100)}%`, `${formatBytes(done)} of ${formatBytes(total)}`);
  else if (done > 0) parts.push(formatBytes(done));
  if (download.bytes_per_second > 0 && !FINISHED.has(download.status)) parts.push(`${formatBytes(download.bytes_per_second)}/s`);
  if (Number.isFinite(download.peers) && download.peers > 0) parts.push(`${download.peers} peer${download.peers === 1 ? '' : 's'}`);
  return parts.join('  ');
}

// The names of the models this node's engines list.
const ownModels = (state: any): any[] => (state.engines ?? []).flatMap(e => e.models ?? []);

async function changeSharing(client: NodeClient, name: string, share: boolean, io: CliIo, json: boolean): Promise<number> {
  const state = await client.state();
  const shared: string[] = state.settings?.shared_models ?? [];
  const next = share ? [...new Set([...shared, name])] : shared.filter(n => n !== name);
  const after = next.length === shared.length && next.every((n, i) => n === shared[i]) ? state : await client.updateSettings({ shared_models: next });
  const model = ownModels(after).find(m => m.name === name);
  if (json) {
    println(io.stdout, JSON.stringify({ name, share_requested: share, shared: model?.shared ?? false, listed: Boolean(model) }, null, 2));
    return 0;
  }
  const style = styleOf(io.stdout, io);
  if (!share) println(io.stdout, `${name} is not shared.`);
  else if (model?.shared) println(io.stdout, style.good(`${name} is shared.`));
  else println(io.stdout, `${name} is asked to be shared; ${model ? 'peers see it once its license and what it can do allow' : 'no engine of this node lists it yet'}.`);
  return 0;
}

async function pull(client: NodeClient, repo: string, values: Record<string, any>, io: CliIo): Promise<number> {
  if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) throw new CliUsageError(`Name a Hugging Face repository as org/name, such as Qwen/Qwen3-0.6B, not "${repo}"`);
  const started = await client.pullFromHuggingFace({ repo, file: values.file, revision: values.revision });
  const json = values.json as boolean;
  const onTerminal = Boolean(io.stdout.isTTY) && !json;
  const style = styleOf(io.stdout, io);
  if (!json) println(io.stdout, `Pulling ${repo} from ${started.source === 'p2p' ? 'peers' : started.source === 'pirateface' ? 'BitTorrent' : 'Hugging Face'}…`);
  let last = '';
  let missing = 0;
  for (let first = true; ; first = false) {
    if (!first) await sleep(PULL_POLL_MS);
    const download = ((await client.state()).downloads ?? []).find(d => d.model_id === started.model_id);
    if (!download) {
      missing += 1;
      if (missing < MISSING_POLLS) continue;
      if (onTerminal && last) println(io.stdout);
      throw new NodeClientError(`The node no longer lists the download of ${repo}: see "uswarm status"`);
    }
    missing = 0;
    const line = json ? JSON.stringify(download) : renderDownload(download);
    if (line !== last) {
      if (onTerminal) io.stdout.write(`\r${line}\u001b[K`);
      else println(io.stdout, line);
      last = line;
    }
    if (FINISHED.has(download.status) || STOPPED.has(download.status)) {
      if (onTerminal) println(io.stdout);
      if (FINISHED.has(download.status)) {
        if (!json) println(io.stdout, style.good(`Done${download.path ? `: ${download.path}` : ''}`));
        return 0;
      }
      println(io.stderr, `The download ${download.status}${download.error ? `: ${download.error}` : ''}`);
      return 1;
    }
  }
}

async function remove(client: NodeClient, modelId: string, values: Record<string, any>, io: CliIo): Promise<number> {
  if (!values.yes) {
    if (!io.stdin.isTTY) throw new CliUsageError('Deleting a model cannot be undone: add --yes to delete it without being asked');
    if (!(await confirmed(io, `Delete the files of model ${modelId} for good?`))) {
      println(io.stderr, 'Nothing was deleted.');
      return 1;
    }
  }
  const answer = await client.deleteModel(modelId);
  if (values.json) println(io.stdout, JSON.stringify({ deleted: answer.deleted ?? true, path: answer.path ?? null }, null, 2));
  else println(io.stdout, `Deleted ${answer.path ?? modelId}.`);
  return 0;
}

export const modelsCommand: CliCommand = {
  summary: 'List the models a running node can answer with; share, unshare, pull or delete its own',
  usage: MODELS_USAGE,
  async run(args, io) {
    const { values, positionals } = parseOptions(args, { ...NODE_OPTIONS, file: { type: 'string' }, revision: { type: 'string' }, yes: { type: 'boolean', short: 'y', default: false } }, true);
    if (values.help) {
      println(io.stdout, MODELS_USAGE);
      return 0;
    }
    const [action, target, ...extra] = positionals as string[];
    const client = clientFor(values.url as string, io);
    if (action === undefined) {
      const models = await client.models();
      println(io.stdout, values.json ? JSON.stringify(models, null, 2) : renderModels(models, styleOf(io.stdout, io)));
      return 0;
    }
    if (!['share', 'unshare', 'pull', 'delete'].includes(action)) throw new CliUsageError(`There is no "models ${action}": use share, unshare, pull or delete`);
    if (!target) throw new CliUsageError(`"models ${action}" needs ${action === 'pull' ? 'a repository, as org/name' : action === 'delete' ? 'a model id' : 'a model name'}`);
    if (extra.length) throw new CliUsageError(`Unexpected argument: ${extra[0]}`);
    if (action === 'pull') return pull(client, target, values, io);
    if (values.file !== undefined || values.revision !== undefined) throw new CliUsageError('--file and --revision go with "models pull" only');
    if (action === 'delete') return remove(client, target, values, io);
    return changeSharing(client, target, action === 'share', io, values.json as boolean);
  },
};
