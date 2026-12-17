// Spot checks of the providers this node asks: probing them with short requests, and keeping
// what came of each in `spot-checks.json`.
import { randomInt } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { readFile, rename, writeFile } from 'node:fs/promises';

import { NO_PROBES, afterProbe, firstWord, probeMaxTokens, probeMessages, sameAnswer } from '../../shared/economy/spot-check.ts';
import { log } from '../core/logger.ts';

const MINUTE_MS = 60_000;
// Consecutive probe refusals before a refusal counts as a failed probe (defeating selective probe dodging).
const REFUSALS_PER_STRIKE = 3;

const keyOf = (peerId, modelId) => `${peerId} ${modelId}`;

// Spot checks of the peers this node asks for models (src/shared/economy/spot-check.ts), and what came of
// them, kept in memory and in `spot-checks.json` in the data directory. Emits `changed`
// whenever a probe was recorded.
//
// A probe is an ordinary request: a short prompt drawn afresh, to a provider of the model,
// billed like any other. Its first word is compared with another source of the same
// fingerprint. With a copy of its own this node's engine is that source, and it is the truth.
// Without one the source is another provider; when the two disagree, nothing says which is
// wrong, so a third breaks the tie and whoever stands alone is the one marked. With no third,
// a disagreement is recorded against nobody.
export class SpotChecks extends EventEmitter {
  #path;
  #settings;
  #records; // `peer id model id` -> { recent, failed, spent }: `spent` is what its probes cost, in credits
  #refusals = new Map(); // `peer id model id` -> consecutive probe refusals
  #started = []; // when each probe of the last minute started
  #saving = Promise.resolve();

  constructor(path, settings, records) {
    super();
    this.#path = path;
    this.#settings = settings;
    this.#records = records;
  }

  static async open(path, settings) {
    let stored: Record<string, any> = {};
    try {
      const parsed = JSON.parse(await readFile(path, 'utf8'));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) stored = parsed;
      else log.warn(`[spot check] ignoring malformed records in ${path}`);
    } catch (e) {
      if (e.code === 'ENOENT') stored = {};
      else if (e instanceof SyntaxError) log.warn(`[spot check] ignoring corrupt records in ${path}: ${e.message}`);
      else throw e;
    }
    // A record from before credit took its present size counts what its probes cost in `credits` of
    // an earlier size. What the probes found still holds; what they cost starts again.
    const earlier = Object.values(stored).filter(record => Object.hasOwn(record, 'credits')).length;
    if (earlier) log.warn(`[spot check] ${earlier} records in ${path} counted what probes cost in credits of an earlier size; that count starts again`);
    const records = Object.entries(stored).map(([key, { credits, ...record }]): [string, any] => [key, { spent: 0, ...record }]);
    return new SpotChecks(path, settings, new Map(records));
  }

  failed(peerId, modelId) {
    return this.#records.get(keyOf(peerId, modelId))?.failed === true;
  }

  // What the checks of one provider of one model found, or null before the first.
  of(peerId, modelId) {
    const record = this.#records.get(keyOf(peerId, modelId));
    return record ? { agreed: record.recent.filter(Boolean).length, probes: record.recent.length, failed: record.failed, spent: record.spent } : null;
  }

  // Every model one provider was checked for.
  ofPeer(peerId) {
    return [...this.#records.keys()].filter(key => key.startsWith(`${peerId} `))
      .map(key => ({ model_id: key.slice(peerId.length + 1), ...this.of(peerId, key.slice(peerId.length + 1)) }));
  }

  // Called once for each request this node makes to the network for a model. Now and then, as
  // the owner's settings allow, it probes one of `providers` ({ peerId, ask }), chosen at random,
  // failed ones included so that a provider can be cleared. `ask(messages, maxTokens)` resolves
  // to { text, credits } or to null when the provider did not answer; `own`, when this node
  // holds the model, resolves to its own engine's text. Nothing waits for the probe.
  consider(modelId, providers, own) {
    const every = this.#settings.get('spot_check_every');
    const now = performance.now();
    this.#started = this.#started.filter(at => now - at < MINUTE_MS);
    const sources = providers.length + (own ? 1 : 0);
    if (!every || sources < 2 || randomInt(every) !== 0 || this.#started.length >= this.#settings.get('spot_checks_per_minute')) return;
    this.#started.push(now);
    this.#probe(modelId, providers, own).catch(e => log.error('[spot check] a probe failed:', e));
  }

  async #probe(modelId, providers, own) {
    const target = providers[randomInt(providers.length)];
    const messages = probeMessages();
    const maxTokens = probeMaxTokens();
    const answer = await this.#asked(target, modelId, messages, maxTokens);
    if (answer === null || !firstWord(answer)) {
      // Track repeated selective refusals or punctuation-only/empty dodges so a dishonest peer
      // cannot evade spot checks for free.
      const key = keyOf(target.peerId, modelId);
      const count = (this.#refusals.get(key) ?? 0) + 1;
      if (count >= REFUSALS_PER_STRIKE) {
        this.#refusals.set(key, 0);
        await this.#record(target, modelId, false);
      } else {
        this.#refusals.set(key, count);
      }
      return;
    }
    this.#refusals.delete(keyOf(target.peerId, modelId));
    if (own) {
      const truth = await own(messages, maxTokens);
      if (!firstWord(truth)) return;
      await this.#record(target, modelId, sameAnswer(answer, truth));
      return;
    }
    // A provider that failed its checks is no yardstick for another.
    const others = providers.filter(provider => provider !== target && !this.failed(provider.peerId, modelId));
    const drawn = () => (others.length ? others.splice(randomInt(others.length), 1)[0] : null);
    const [reference, tieBreaker] = [drawn(), drawn()];
    const second = reference && await this.#asked(reference, modelId, messages, maxTokens);
    if (second === null || !firstWord(second)) return;
    if (sameAnswer(answer, second)) {
      await Promise.all([this.#record(target, modelId, true), this.#record(reference, modelId, true)]);
      return;
    }
    const third = tieBreaker && await this.#asked(tieBreaker, modelId, messages, maxTokens);
    if (third === null || !firstWord(third)) return;
    const [withTarget, withReference] = [sameAnswer(third, answer), sameAnswer(third, second)];
    // Three different answers say nothing about any one of them.
    if (withTarget === withReference) return;
    await Promise.all([this.#record(target, modelId, withTarget), this.#record(reference, modelId, withReference), this.#record(tieBreaker, modelId, true)]);
  }

  // The provider's answer, after its cost is counted against it; null when it gave none.
  async #asked(provider, modelId, messages, maxTokens) {
    const answer = await provider.ask(messages, maxTokens);
    if (!answer) return null;
    const record = this.#recordOf(provider.peerId, modelId);
    record.spent += answer.credits;
    return answer.text;
  }

  #recordOf(peerId, modelId) {
    const key = keyOf(peerId, modelId);
    if (!this.#records.has(key)) this.#records.set(key, { ...NO_PROBES, spent: 0 });
    return this.#records.get(key);
  }

  async #record({ peerId }, modelId, agreed) {
    const record = this.#recordOf(peerId, modelId);
    const judged = afterProbe(record, agreed);
    if (judged.failed !== record.failed) log.warn(`[spot check] ${peerId} ${judged.failed ? 'failed its checks' : 'passes its checks again'} for model ${modelId}`);
    this.#records.set(keyOf(peerId, modelId), { ...judged, spent: record.spent });
    // Through a rename, so a crash never leaves half a file, and chained, so writes land in order.
    const snapshot = JSON.stringify(Object.fromEntries(this.#records));
    this.#saving = this.#saving.catch(() => {}).then(async () => {
      await writeFile(`${this.#path}.tmp`, snapshot, { flush: true, mode: 0o600 });
      await rename(`${this.#path}.tmp`, this.#path);
    });
    await this.#saving;
    this.emit('changed');
  }

  close() {
    return this.#saving.catch(() => {});
  }
}
