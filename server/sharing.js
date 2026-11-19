import { EventEmitter } from 'node:events';

// The system offers the time since the last input only as a value to read, and Linux reports no
// change of power source, so while a rule is in force the status shown to the owner is brought
// up to date this often. Admission never waits for it: every peer request reads the host afresh.
export const STATUS_CHECK_MS = 15_000;
const SECONDS_PER_MINUTE = 60;

export const SHARING = { ACTIVE: 'active', PAUSED: 'paused', WAITING_FOR_IDLE: 'waiting_for_idle', WAITING_FOR_POWER: 'waiting_for_power' };

// Decides whether peers are served right now: the owner's word first, then the rules in the
// settings, which need a host that can tell how long the owner has been away and what powers
// the machine. A node without such a host always shares unless paused.
// `override` is null, or the status the owner has pinned: paused or active.
// Emits `changed` when the status or the override does.
export class SharingGate extends EventEmitter {
  #settings;
  #host;
  #override = null;
  #status;
  #timer = null;

  constructor(settings, host) {
    super();
    this.#settings = settings;
    this.#host = host;
    this.#status = this.#evaluate(null);
    this.#watch();
  }

  state() {
    return { status: this.#status, override: this.#override };
  }

  // Whether a peer request arriving now is served.
  admits() {
    this.refresh();
    return this.#status === SHARING.ACTIVE;
  }

  // The owner's one switch, which outranks the rules: back to the rules when they are
  // overridden, otherwise against whatever they say now.
  toggle() {
    this.#apply(this.#override ? null : this.#status === SHARING.ACTIVE ? SHARING.PAUSED : SHARING.ACTIVE);
  }

  // Call when a setting or something the host reports may have changed.
  refresh() {
    this.#apply(this.#override);
  }

  stop() {
    clearInterval(this.#timer);
    this.#timer = null;
  }

  #apply(wanted) {
    // Sharing regardless of the rules means nothing while there are none.
    const override = wanted === SHARING.ACTIVE && !this.#ruled() ? null : wanted;
    const status = this.#evaluate(override);
    const changed = status !== this.#status || override !== this.#override;
    this.#override = override;
    this.#status = status;
    this.#watch();
    if (changed) this.emit('changed');
  }

  #ruled() {
    return Boolean(this.#host) && (this.#settings.get('share_when_idle') || this.#settings.get('share_on_ac_only'));
  }

  #evaluate(override) {
    if (override === SHARING.PAUSED) return SHARING.PAUSED;
    if (override === SHARING.ACTIVE || !this.#ruled()) return SHARING.ACTIVE;
    if (this.#settings.get('share_on_ac_only') && this.#host.onBattery()) return SHARING.WAITING_FOR_POWER;
    const idleFor = this.#settings.get('idle_minutes') * SECONDS_PER_MINUTE;
    if (this.#settings.get('share_when_idle') && this.#host.idleSeconds() < idleFor) return SHARING.WAITING_FOR_IDLE;
    return SHARING.ACTIVE;
  }

  // The timer runs only while a rule decides the status.
  #watch() {
    const needed = this.#ruled() && !this.#override;
    if (needed && !this.#timer) this.#timer = setInterval(() => this.refresh(), STATUS_CHECK_MS).unref();
    if (!needed) this.stop();
  }
}
