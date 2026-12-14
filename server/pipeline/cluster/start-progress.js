// What one attempt to build a pipeline shows in the cluster's `starting` state (phase, download
// progress, each helper's phase, the planned stages). An attempt only ever changes `starting`
// while it is still the current attempt, so a superseded one cannot overwrite a newer one.

export class StartProgress {
  #attemptId;
  #getStarting;
  #setStarting;
  #emitChanged;

  // `getStarting()` / `setStarting(next)` read and replace the cluster's `starting` (null when not starting).
  constructor({ attemptId, getStarting, setStarting, emitChanged }) {
    this.#attemptId = attemptId;
    this.#getStarting = getStarting;
    this.#setStarting = setStarting;
    this.#emitChanged = emitChanged;
  }

  // Makes this the current attempt, with no helper phases yet.
  begin() {
    const starting = this.#getStarting();
    if (starting) {
      this.#setStarting({ ...starting, attemptId: this.#attemptId, helperStates: {} });
    }
  }

  isCurrent() {
    const starting = this.#getStarting();
    return Boolean(starting && starting.attemptId === this.#attemptId);
  }

  // Merges `patch` (or what `patch(starting)` returns) into `starting` and emits a change.
  update(patch) {
    if (!this.isCurrent()) return;
    const starting = this.#getStarting();
    this.#setStarting({ ...starting, ...(typeof patch === 'function' ? patch(starting) : patch) });
    this.#emitChanged();
  }

  setHelperPhase(peerId, phaseText) {
    this.update(starting => ({ helperStates: { ...(starting.helperStates || {}), [peerId]: phaseText } }));
  }

  setPlannedStageStatus(predicate, nextStatus) {
    const starting = this.#getStarting();
    if (!this.isCurrent() || !Array.isArray(starting.planned_stages)) return;
    let changed = false;
    const updated = starting.planned_stages.map(s => {
      if (predicate(s) && s.status !== nextStatus) {
        changed = true;
        return { ...s, status: nextStatus };
      }
      return s;
    });
    if (changed) {
      this.#setStarting({ ...starting, planned_stages: updated });
      this.#emitChanged();
    }
  }
}
