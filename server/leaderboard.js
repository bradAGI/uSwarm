// Ranks peers by what other peers say they were served. A peer's own claim is
// shown beside it but never counted, since nothing backs it.
export class Leaderboard {
  #reports = new Map(); // reporter id -> { entries: [{ peer_id, served_to_me }], my_total_served }

  record(reporterId, report) {
    this.#reports.set(reporterId, report);
  }

  rows() {
    const vouched = new Map(); // peer id -> { total, vouchers }
    for (const [reporterId, { entries }] of this.#reports) {
      for (const { peer_id, served_to_me } of entries) {
        if (peer_id === reporterId) continue;
        if (!vouched.has(peer_id)) vouched.set(peer_id, { total: 0, vouchers: new Set() });
        const peer = vouched.get(peer_id);
        peer.total += served_to_me;
        peer.vouchers.add(reporterId);
      }
    }
    return [...new Set([...vouched.keys(), ...this.#reports.keys()])]
      .map(peerId => ({
        peer_id: peerId,
        vouched: vouched.get(peerId)?.total ?? 0,
        vouchers: vouched.get(peerId)?.vouchers.size ?? 0,
        self_reported: this.#reports.get(peerId)?.my_total_served ?? 0,
      }))
      .sort((a, b) => b.vouched - a.vouched || b.self_reported - a.self_reported);
  }
}
