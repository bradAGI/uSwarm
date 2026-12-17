// The space left on the disk that holds the models folder, for the Library's footer. `statfs` is
// asked now and then (and after a download or a deletion), never while the state is put together,
// so `state()` answers at once with what was last read.
import { EventEmitter } from 'node:events';
import { statfs } from 'node:fs/promises';
import { dirname } from 'node:path';

import type { ModelsDiskState } from '../../shared/protocol/node-state.ts';

// How often the free space is read again while nothing else asks for it.
export const MODELS_DISK_CHECK_MS = 60_000;

// The free and total bytes of the disk the folder `path` is on, as `statfs` reports them. A folder
// not made yet (the default one before the first download) is on the disk of its nearest parent that
// exists. Null when none can be read.
export async function diskSpaceOf(path: string): Promise<ModelsDiskState | null> {
  for (let at = path; ; at = dirname(at)) {
    try {
      const stats = await statfs(at);
      return { path, free_bytes: Number(stats.bavail) * Number(stats.bsize), total_bytes: Number(stats.blocks) * Number(stats.bsize) };
    } catch {
      if (dirname(at) === at) return null;
    }
  }
}

// Emits `changed` when a reading differs from the last one.
export class ModelsDisk extends EventEmitter {
  #dir: () => string | null;
  #checkMs: number;
  #last: ModelsDiskState | null = null;
  #timer: NodeJS.Timeout | null = null;

  constructor({ dir, checkMs = MODELS_DISK_CHECK_MS }: { dir: () => string | null; checkMs?: number }) {
    super();
    this.#dir = dir;
    this.#checkMs = checkMs;
  }

  state(): ModelsDiskState | null {
    return this.#last;
  }

  async refresh(): Promise<ModelsDiskState | null> {
    const dir = this.#dir();
    const next = dir ? await diskSpaceOf(dir) : null;
    const same = next?.path === this.#last?.path && next?.free_bytes === this.#last?.free_bytes && next?.total_bytes === this.#last?.total_bytes;
    this.#last = next;
    if (!same) this.emit('changed');
    return next;
  }

  start() {
    if (this.#timer) return;
    this.#timer = setInterval(() => void this.refresh(), this.#checkMs);
    this.#timer.unref();
  }

  stop() {
    if (this.#timer) clearInterval(this.#timer);
    this.#timer = null;
  }
}
