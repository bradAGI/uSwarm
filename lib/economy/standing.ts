// One credit for the whole network, computed by each node for itself from receipts.
//
// The served graph has an edge provider -> consumer for the credits one peer has
// served another. A peer's standing with an evaluating node is the service it has
// given that leads back to the evaluator along real edges, less what it has
// already drawn on. Nothing here trusts a peer's own claim: receipts between
// identities that never served anyone the evaluator dealt with lead nowhere.
//
// Paths are at most `MAX_HOPS` edges: subject -> evaluator, or subject -> a peer
// that served the evaluator. Two is the bound Tribler's BarterCast used, for
// three reasons that hold here too. Maximum flow over longer bounded paths is
// NP-hard, while two hops is an exact flow on a small layered network. Each
// extra hop lets identities further behind a single real edge borrow against
// it. And a node holds complete receipts only for peers near it.
//
// Backing is the smaller of two maximum flows, each of which charges credit
// already drawn before granting more:
//  - Evaluator side: everything the evaluator has served anyone must be carried
//    back to it by the served graph. The subject is backed by what its service
//    adds to that flow. So all the peers behind one real edge together draw no
//    more from this evaluator than that edge carries.
//  - Subject side: the subject's service must first cover everything it has
//    been served elsewhere. It is backed here by what then still reaches the
//    evaluator. So one peer cannot spend the same service with many peers, once
//    their receipts are seen.
// Both are values of maximum flows, which do not depend on how a flow is found,
// so a standing is a function of the receipts and the evaluator alone.

export const MAX_HOPS = 2;

const SOURCE = 'source';
const SINK = 'sink';

const MAX_EDGE = BigInt(Number.MAX_SAFE_INTEGER);

function bump(index, exact, from, to, credits) {
  const exactRow = exact.get(from) ?? new Map();
  const next = (exactRow.get(to) ?? 0n) + BigInt(credits);
  const row = index.get(from) ?? new Map();
  if (next > 0n) {
    exactRow.set(to, next);
    row.set(to, Number(next > MAX_EDGE ? MAX_EDGE : next));
  } else {
    exactRow.delete(to);
    row.delete(to);
  }
  if (exactRow.size > 0) exact.set(from, exactRow);
  else exact.delete(from);
  if (row.size > 0) index.set(from, row);
  else index.delete(from);
}

const NO_EDGES = new Map<string, number>();
const sum = values => values.reduce((total, value) => total + value, 0);

// Who has served whom how many credits in total.
export class ServedGraph {
  #consumers = new Map<string, Map<string, number>>(); // provider -> consumer -> credits (Number, capped at MAX_SAFE_INTEGER)
  #providers = new Map<string, Map<string, number>>(); // consumer -> provider -> credits
  #consumersExact = new Map(); // provider -> consumer -> BigInt credits (exact add/subtract)
  #providersExact = new Map(); // consumer -> provider -> BigInt credits

  // `credits` may be negative to take back what a forgotten receipt added.
  add(provider, consumer, credits) {
    bump(this.#consumers, this.#consumersExact, provider, consumer, credits);
    bump(this.#providers, this.#providersExact, consumer, provider, credits);
  }

  served(provider, consumer) {
    return this.#consumers.get(provider)?.get(consumer) ?? 0;
  }

  // consumer -> credits for everyone `provider` has served. Not to be modified.
  servedBy(provider) {
    return this.#consumers.get(provider) ?? NO_EDGES;
  }

  // provider -> credits for everyone who has served `consumer`. Not to be modified.
  servedTo(consumer) {
    return this.#providers.get(consumer) ?? NO_EDGES;
  }

  nodes() {
    return new Set([...this.#consumers.keys(), ...this.#providers.keys()]);
  }
}

interface FlowArc {
  to: number;
  capacity: number;
  twin?: FlowArc;
}

// Maximum flow by shortest augmenting paths (Edmonds-Karp): O(nodes * arcs^2).
class FlowNetwork {
  #ids = new Map();
  #arcs = [];

  #node(key) {
    if (!this.#ids.has(key)) {
      this.#ids.set(key, this.#arcs.length);
      this.#arcs.push([]);
    }
    return this.#ids.get(key);
  }

  arc(from, to, capacity) {
    if (!(capacity > 0)) return;
    const forward = { to: this.#node(to), capacity };
    const backward: FlowArc = { to: this.#node(from), capacity: 0, twin: forward };
    (forward as FlowArc).twin = backward;
    this.#arcs[backward.to].push(forward);
    this.#arcs[forward.to].push(backward);
  }

  maxFlow() {
    const source = this.#node(SOURCE);
    const sink = this.#node(SINK);
    let total = 0;
    for (;;) {
      const reachedBy = new Array(this.#arcs.length).fill(null);
      const queue = [source];
      for (let head = 0; head < queue.length && !reachedBy[sink]; head++) {
        for (const arc of this.#arcs[queue[head]]) {
          if (arc.capacity > 0 && arc.to !== source && !reachedBy[arc.to]) {
            reachedBy[arc.to] = arc;
            queue.push(arc.to);
          }
        }
      }
      if (!reachedBy[sink]) return total;
      let pushed = Infinity;
      for (let arc = reachedBy[sink]; arc; arc = reachedBy[arc.twin.to]) pushed = Math.min(pushed, arc.capacity);
      for (let arc = reachedBy[sink]; arc; arc = reachedBy[arc.twin.to]) {
        arc.capacity -= pushed;
        arc.twin.capacity += pushed;
      }
      total += pushed;
    }
  }
}

// The graph as one evaluator sees it. Its own dealings come from `accounts` (rows of
// `{ peer_id, served, used }`, as its ledger lists them) when given, since a node needs
// no receipt for what it took part in and a consumer may have withheld one; otherwise
// from the receipts like every other edge.
function viewOf(graph: ServedGraph, evaluator: string, accounts) {
  const own = (field: string): Map<string, number> => new Map(accounts.filter(a => a[field] > 0 && a.peer_id !== evaluator).map(a => [a.peer_id, a[field]]));
  const served = accounts ? own('served') : graph.servedBy(evaluator);
  const used = accounts ? own('used') : graph.servedTo(evaluator);
  const edge = (from, to) => {
    if (from === evaluator) return served.get(to) ?? 0;
    if (to === evaluator) return used.get(from) ?? 0;
    return graph.served(from, to);
  };
  return { graph, evaluator, served, used, edge };
}

// Each flow network is the middle edges of the paths it weighs: a node is the tail of some and the head of others.
const tail = id => `tail ${id}`;
const head = id => `head ${id}`;

// How much of what the evaluator has served can be carried back to it, when each
// peer in `debtors` (peer -> credits it was served) must return that much. A unit
// returns through the debtor having served the evaluator, or having served
// someone who did.
function returned({ graph, used }, debtors) {
  const network = new FlowNetwork();
  for (const [creditor, credits] of used) network.arc(head(creditor), SINK, credits);
  for (const [debtor, credits] of debtors) {
    network.arc(SOURCE, tail(debtor), credits);
    if (used.has(debtor)) network.arc(tail(debtor), head(debtor), Infinity);
    const reaches = graph.servedBy(debtor);
    const [fewer, more] = reaches.size < used.size ? [reaches, used] : [used, reaches];
    for (const creditor of fewer.keys()) {
      if (more.has(creditor)) network.arc(tail(debtor), head(creditor), reaches.get(creditor));
    }
  }
  return network.maxFlow();
}

const withSubject = (served, subject, credits) => new Map([...served].filter(([peer]) => peer !== subject).concat([[subject, credits]]));

// What the subject's service adds to the flow back to the evaluator, on top of what every other debtor returns.
const evaluatorSide = (view, subject) =>
  returned(view, withSubject(view.served, subject, Infinity)) - returned(view, withSubject(view.served, subject, 0));

// How much of the subject's service reaches the peers in `targets` (peer -> the most
// that counts there), directly or through one peer in between.
function delivered({ graph, evaluator, edge }, subject, targets) {
  const network = new FlowNetwork();
  for (const [target, credits] of targets) network.arc(head(target), SINK, credits);
  for (const neighbor of new Set([...graph.servedBy(subject).keys(), evaluator])) {
    network.arc(SOURCE, tail(neighbor), edge(subject, neighbor));
    for (const target of targets.keys()) {
      network.arc(tail(neighbor), head(target), neighbor === target ? Infinity : edge(neighbor, target));
    }
  }
  return network.maxFlow();
}

// What still reaches the evaluator once the subject's service has covered all it was served elsewhere.
function subjectSide(view, subject) {
  const elsewhere = new Map([...view.graph.servedTo(subject)].filter(([provider]) => provider !== view.evaluator));
  return delivered(view, subject, new Map([...elsewhere, [view.evaluator, Infinity]])) - delivered(view, subject, elsewhere);
}

// A peer's standing with the evaluator, in credits:
//   direct:   the bilateral balance, what it served the evaluator less what the evaluator served it;
//   backing:  its service that leads back to the evaluator and is not already spoken for;
//   standing: backing less what the evaluator has served it. Negative when it owes more than is backed.
// With no third parties involved, standing equals direct.
export function standing(graph: ServedGraph, evaluator: string, subject, accounts?) {
  const view = viewOf(graph, evaluator, accounts);
  const served = view.served.get(subject) ?? 0;
  const fromEvaluatorSide = evaluatorSide(view, subject);
  const backing = fromEvaluatorSide > 0 ? Math.min(fromEvaluatorSide, subjectSide(view, subject)) : 0;
  return { direct: (view.used.get(subject) ?? 0) - served, backing, standing: backing - served };
}

// Credits the evaluator has served that nothing in the served graph returns to it: what it is owed on trust alone.
export function unbacked(graph: ServedGraph, evaluator: string, accounts?) {
  const view = viewOf(graph, evaluator, accounts);
  return sum([...view.served.values()]) - returned(view, view.served);
}

// How many more credits a peer may draw from the evaluator. `account` is the result
// of `standing` and `owedOnTrust` that of `unbacked`. The limits are the owner's:
//   unconfirmedCap:    the most credit given on the strength of receipts the evaluator
//                      took no part in. Those can be out of date, so this bounds what one
//                      peer can take by spending the same standing in several places at once.
//   newcomerAllowance: how far any one peer may go into debt with nothing behind it.
//   newcomerBudget:    the most the evaluator will be owed on trust by all peers together,
//                      so that a crowd of fresh identities gets one allowance, not one each.
export function creditLine({ standing: balance, direct }, owedOnTrust, { unconfirmedCap, newcomerAllowance, newcomerBudget }) {
  const backed = Math.max(0, Math.min(balance, Math.max(0, direct) + unconfirmedCap));
  const debt = Math.max(0, -balance);
  return backed + Math.min(newcomerAllowance - debt, Math.max(0, newcomerBudget - owedOnTrust));
}

// Every known peer, ranked by the service it has given that reaches the evaluator
// within `MAX_HOPS`: what it served the evaluator plus, through each peer that served
// the evaluator, the lesser of the two edges. `served` and `consumed` are what all
// receipts say, shown but never ranked on, since peers can sign them for each other
// at no cost. The evaluator's own row counts everything it has served. Rankings
// differ between evaluators by design: each sees only what connects to itself.
export function leaderboard(graph: ServedGraph, evaluator: string, accounts?) {
  const view = viewOf(graph, evaluator, accounts);
  const backed = new Map(view.used);
  for (const [creditor, credits] of view.used) {
    for (const [peer, reaching] of graph.servedTo(creditor)) {
      if (peer !== evaluator) backed.set(peer, (backed.get(peer) ?? 0) + Math.min(reaching, credits));
    }
  }
  backed.set(evaluator, sum([...view.served.values()]));
  return [...new Set([...graph.nodes(), ...view.served.keys(), ...backed.keys()])]
    .map(peer => ({
      peer_id: peer,
      backed: backed.get(peer) ?? 0,
      served: sum([...graph.servedBy(peer).values()]),
      consumed: sum([...graph.servedTo(peer).values()]),
    }))
    .sort((a, b) => b.backed - a.backed || (a.peer_id < b.peer_id ? -1 : 1));
}
