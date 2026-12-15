// Drawing the GPU Pool view: one model across the owner's own machines. What every pane shares is
// worked out once (pool-snapshot.ts); each pane draws itself from it.
import { renderPairingBar } from '../cluster/pairing.ts';
import { renderPoolGeneral } from './pool-general.ts';
import { renderPoolGpus } from './pool-gpus.ts';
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
  renderPoolGeneral(view);
  renderPoolGpus(view);
  renderPoolMemory(view);
  renderPoolTuning(view);
  renderPoolLogger(view);
  renderLocalModelSelects();
}
