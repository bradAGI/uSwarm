// Credits between this node and its peers: what each account holds, how far a peer may
// draw on this node, and what is booked when a request has been answered.
export class Accounting {
  #ledger;
  #settings;

  constructor({ ledger, settings }) {
    this.#ledger = ledger;
    this.#settings = settings;
  }

  account(peerId) {
    return this.#ledger.account(peerId);
  }

  balanceOf(peerId) {
    return this.#ledger.balanceOf(peerId);
  }

  totals() {
    return this.#ledger.totals();
  }

  // Sets `credits` aside for a request of the peer's before it is served. Returns the function
  // that frees them again, or null when the peer may not go that far into debt.
  reserve(peerId, credits) {
    return this.#ledger.reserve(peerId, credits, this.#settings.get('refuse_threshold'));
  }

  // Books a request this node answered for the peer. Resolves once it is saved.
  served(peerId, credits) {
    return this.#ledger.record(peerId, { served: credits });
  }

  // Books a request the peer answered for this node. Resolves once it is saved.
  used(peerId, credits) {
    return this.#ledger.record(peerId, { used: credits });
  }

  // What this node tells its peers it has received from whom, and what it claims to have served.
  report() {
    return {
      entries: this.#ledger.accounts().filter(account => account.used > 0)
        .map(account => ({ peer_id: account.peer_id, served_to_me: account.used })),
      my_total_served: this.#ledger.totals().served,
    };
  }
}
