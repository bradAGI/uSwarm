// Drawing the GPU Pool hardware monitor view: available GPUs, active split card, memory/cache,
// cluster tuning, and live cluster logger.
import { renderPairingBar } from '../cluster/pairing.ts';
import { renderPoolLogger } from './pool-logger.ts';
import { renderPoolMemory } from './pool-memory.ts';
import { renderLocalModelSelects } from './pool-models.ts';
import { poolSnapshot } from './pool-snapshot.ts';
import { renderPoolTable } from './pool-table.ts';
import { renderPoolTuning } from './pool-tuning.ts';

// TODO(framework): the panes read part of the DOM back as they draw (fields being edited are left
// alone); a framework would keep those in state.
export function renderGpuPool() {
  renderPairingBar();
  const view = poolSnapshot();
  renderPoolTable(view);
  renderPoolMemory(view);
  renderPoolTuning(view);
  renderPoolLogger(view);
  renderLocalModelSelects();
}
