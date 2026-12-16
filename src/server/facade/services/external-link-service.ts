// The `uswarm://model/...` link the operating system last handed the node, held
// until the page acts on it or dismisses it.
import { isRepoId } from '../../models/hf-snapshot.ts';
import { TransferError } from '../../transfer/model-transfers.ts';

export class ExternalLinkService {
  #state;
  #changed;
  #pendingLink = null;

  constructor({ state, changed }) {
    this.#state = state;
    this.#changed = changed;
  }

  // The link waiting for the page, or null.
  get pending() {
    return this.#pendingLink;
  }

  receive(rawUrl) {
    const clean = typeof rawUrl === 'string' ? rawUrl.trim() : '';
    if (!clean || clean.length > 8192) throw new TransferError(400, 'Invalid link');
    if (/^uswarm:\/\//i.test(clean)) {
      let parsed;
      try {
        parsed = new URL(clean);
      } catch {
        throw new TransferError(400, 'Invalid uswarm:// link');
      }
      const rawRepo = `${parsed.hostname}${parsed.pathname}`.replace(/^model\//i, '').replace(/^\/+|\/+$/g, '');
      if (isRepoId(rawRepo)) {
        this.#pendingLink = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          kind: 'model',
          uri: clean,
          repo: rawRepo,
          name: rawRepo,
          received_at: Date.now(),
        };
        this.#changed();
        return this.#pendingLink;
      }
    }
    throw new TransferError(400, 'Unsupported link — expected a uswarm://model/<org>/<repo> URI');
  }

  clear(id = null) {
    if (!this.#pendingLink) return this.#state();
    if (!id || this.#pendingLink.id === id) {
      this.#pendingLink = null;
      this.#changed();
    }
    return this.#state();
  }
}
