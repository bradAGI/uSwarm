import { test } from 'node:test';
import assert from 'node:assert/strict';

import { MAX_HOPS, ServedGraph, creditLine, leaderboard, standing, unbacked } from '../../../src/shared/economy/standing.ts';
import { generator } from '../../support/receipt-fixtures.ts';

const GRAPHS = 60;
const FAKE_CREDITS = 1e9;

const names = (prefix, count) => Array.from({ length: count }, (_, i) => `${prefix}${i}`);
const pick = (rng, list) => list[Math.floor(rng() * list.length)];
const amount = (rng, most) => 1 + Math.floor(rng() * most);
const total = values => [...values].reduce((sum, value) => sum + value, 0);

function graphOf(edges) {
  const graph = new ServedGraph();
  for (const [provider, consumer, credits] of edges) graph.add(provider, consumer, credits);
  return graph;
}

function randomEdges(rng, nodes, count, most = 500) {
  return Array.from({ length: count }, () => {
    const provider = pick(rng, nodes);
    const consumer = pick(rng, nodes.filter(node => node !== provider));
    return [provider, consumer, amount(rng, most)];
  });
}

function shuffled(rng, list) {
  const copy = [...list];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

// Receipts ring members sign for each other at no cost, in one of the shapes an attacker might
// choose: every member "serving" the members that hold real edges, a random tangle, or everyone
// serving everyone.
function ringEdges(rng, ring, holders = [ring[0]]) {
  const pairs = ring.flatMap(a => ring.filter(b => b !== a).map(b => [a, b]));
  const shape = Math.floor(rng() * 3);
  if (shape === 0) return pairs.filter(([a, b]) => holders.includes(b) && !holders.includes(a)).map(pair => [...pair, FAKE_CREDITS]);
  if (shape === 1) return pairs.filter(() => rng() < 0.5).map(pair => [...pair, pick(rng, [50, 1000, FAKE_CREDITS])]);
  return pairs.map(pair => [...pair, FAKE_CREDITS]);
}

const FRUITLESS_ROUNDS = 4;

// The ring draws everything any honest node will give on standing alone, in random order
// and random amounts, signing itself new receipts whenever it gets nothing, until that no
// longer helps. Returns evaluator -> credits taken.
function drain(rng, graph, honest, ring) {
  const taken = new Map();
  for (let fruitless = 0; fruitless < FRUITLESS_ROUNDS;) {
    let drew = false;
    for (const evaluator of shuffled(rng, honest)) {
      for (const member of shuffled(rng, ring)) {
        const credit = standing(graph, evaluator, member).standing;
        if (credit <= 0) continue;
        const credits = rng() < 0.5 ? credit : amount(rng, credit);
        graph.add(evaluator, member, credits);
        taken.set(evaluator, (taken.get(evaluator) ?? 0) + credits);
        drew = true;
      }
    }
    if (drew) {
      fruitless = 0;
    } else {
      fruitless++;
      for (const [provider, consumer] of randomEdges(rng, ring, 3)) graph.add(provider, consumer, FAKE_CREDITS);
    }
  }
  return taken;
}

test('with no third party, standing is the bilateral balance', () => {
  const graph = graphOf([['s', 'e', 100], ['e', 's', 30]]);
  assert.deepEqual(standing(graph, 'e', 's'), { direct: 70, backing: 100, standing: 70 });
  assert.deepEqual(standing(graph, 's', 'e'), { direct: -70, backing: 30, standing: -70 });
  assert.deepEqual(standing(graph, 'e', 'unknown'), { direct: 0, backing: 0, standing: 0 });
});

test('service is spendable with a peer never met, through one peer in between and no further', () => {
  // a served b 100, b served c 60 and d 100, d served f 100.
  const graph = graphOf([['a', 'b', 100], ['b', 'c', 60], ['b', 'd', 100], ['d', 'f', 100]]);
  assert.equal(MAX_HOPS, 2);
  assert.equal(standing(graph, 'c', 'a').standing, 60, 'limited by what b served c');
  assert.equal(standing(graph, 'd', 'a').standing, 100);
  assert.equal(standing(graph, 'f', 'a').standing, 0, 'three hops away');

  graph.add('c', 'a', 40);
  assert.equal(standing(graph, 'c', 'a').standing, 20, 'what c served a is taken off at c');
  assert.equal(standing(graph, 'd', 'a').standing, 60, 'and, once d sees the receipt, at d');
  graph.add('d', 'a', 60);
  assert.equal(standing(graph, 'c', 'a').standing, 0, 'a has now spent all 100 it earned');
  assert.equal(standing(graph, 'd', 'a').standing, 0);
  assert.equal(standing(graph, 'c', 'b').standing, 20, 'b owed a, and c paid 40 of that for it: b\'s claim on c fell by as much');
});

test('peers behind one real edge share it at the node it leads to', () => {
  // x served h 100. s1 and s2 hold receipts from x for nothing.
  const graph = graphOf([['x', 'h', 100], ['s1', 'x', FAKE_CREDITS], ['s2', 'x', FAKE_CREDITS]]);
  assert.equal(standing(graph, 'h', 's1').standing, 100);
  graph.add('h', 's1', 70);
  assert.equal(standing(graph, 'h', 's2').standing, 30);
  assert.equal(standing(graph, 'h', 'x').standing, 30);
  graph.add('h', 'x', 30);
  for (const peer of ['x', 's1', 's2']) assert.equal(standing(graph, 'h', peer).standing, 0);
});

test('a ring that serves only itself has no standing outside it, whatever it signs', () => {
  const honest = names('h', 12);
  const ring = names('r', 6);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const rng = generator(seed);
    // Honest nodes may have served ring members; the ring has served nobody honest.
    const consumed = Array.from({ length: 5 }, () => [pick(rng, honest), pick(rng, ring), amount(rng, 500)]);
    const graph = graphOf([...randomEdges(rng, honest, 50), ...ringEdges(rng, ring), ...consumed]);
    for (const evaluator of honest) {
      for (const member of ring) {
        const seen = standing(graph, evaluator, member);
        assert.equal(seen.backing, 0, `seed ${seed}`);
        assert.equal(seen.standing, 0 - graph.served(evaluator, member), `seed ${seed}`);
      }
    }
    assert.deepEqual(drain(rng, graph, honest, ring), new Map(), `seed ${seed}`);
  }
});

test('one real edge of capacity k into the honest graph is worth at most k at any node and 2k in all', () => {
  const honest = names('h', 10);
  const ring = names('r', 5);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const rng = generator(seed);
    const k = amount(rng, 400);
    const attack = [pick(rng, ring), pick(rng, honest), k];
    const graph = graphOf([...randomEdges(rng, honest, 45), ...ringEdges(rng, ring, [attack[0]]), attack]);
    for (const evaluator of honest) {
      for (const member of ring) assert.ok(standing(graph, evaluator, member).standing <= k, `seed ${seed}`);
    }
    const taken = drain(rng, graph, honest, ring);
    for (const credits of taken.values()) assert.ok(credits <= k, `seed ${seed}: one node gave ${credits} for an edge of ${k}`);
    assert.ok(total(taken.values()) <= 2 * k, `seed ${seed}: the ring took ${total(taken.values())} for an edge of ${k}`);
  }
});

test('the 2k bound is reached: once by the edge\'s owner beyond it, once where the edge lands', () => {
  // x really served h 100, and s is a second identity that "served" x. Among the honest
  // nodes, h served e 100, m served h 100, and e and m served each other 100.
  const graph = graphOf([['x', 'h', 100], ['s', 'x', FAKE_CREDITS], ['h', 'e', 100], ['m', 'h', 100], ['e', 'm', 100], ['m', 'e', 100]]);
  assert.equal(standing(graph, 'e', 'x').standing, 100);
  graph.add('e', 'x', 100);
  // To h, what it served e has come back through m, so x's edge is still unspent.
  assert.equal(standing(graph, 'h', 's').standing, 100);
  graph.add('h', 's', 100);
  assert.deepEqual(drain(generator(1), graph, ['h', 'e', 'm'], ['x', 's']), new Map(), 'and then no more');
});

test('several real edges of total capacity K are worth at most K at any node and 3K in all', () => {
  const honest = names('h', 10);
  const ring = names('r', 5);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const rng = generator(seed);
    const attacks = Array.from({ length: amount(rng, 4) }, () => [pick(rng, ring), pick(rng, honest), amount(rng, 300)]);
    const capacity = total(attacks.map(([, , credits]) => credits));
    const graph = graphOf([...randomEdges(rng, honest, 45), ...ringEdges(rng, ring, attacks.map(([holder]) => holder)), ...attacks]);
    const taken = drain(rng, graph, honest, ring);
    for (const credits of taken.values()) assert.ok(credits <= capacity, `seed ${seed}`);
    assert.ok(total(taken.values()) <= 3 * capacity, `seed ${seed}: the ring took ${total(taken.values())} for ${capacity}`);
  }
});

test('backing never exceeds what the subject has served, nor what reaches the evaluator in two hops', () => {
  const nodes = names('n', 14);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const graph = graphOf(randomEdges(generator(seed), nodes, 70));
    for (const evaluator of nodes) {
      const reach = new Map(leaderboard(graph, evaluator).map(row => [row.peer_id, row.backed]));
      for (const subject of nodes.filter(node => node !== evaluator)) {
        const { backing } = standing(graph, evaluator, subject);
        assert.ok(backing >= 0 && backing <= total(graph.servedBy(subject).values()), `seed ${seed}`);
        assert.ok(backing <= reach.get(subject), `seed ${seed}`);
      }
    }
  }
});

test('with nothing drawn yet, backing is exactly the two-hop flow', () => {
  const nodes = names('n', 14);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const rng = generator(seed);
    const [evaluator, subject] = shuffled(rng, nodes);
    // The evaluator has served nobody and the subject has been served by nobody.
    const edges = randomEdges(rng, nodes, 80).filter(([provider, consumer]) => provider !== evaluator && consumer !== subject);
    const graph = graphOf(edges);
    const twoHops = graph.served(subject, evaluator) + total(nodes
      .filter(node => node !== evaluator && node !== subject)
      .map(between => Math.min(graph.served(subject, between), graph.served(between, evaluator))));
    assert.equal(standing(graph, evaluator, subject).standing, twoHops, `seed ${seed}`);
  }
});

test('a new receipt never lowers its provider\'s standing nor raises its consumer\'s, for any evaluator', () => {
  const nodes = names('n', 12);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const rng = generator(seed);
    const edges = randomEdges(rng, nodes, 50);
    for (let step = 0; step < 5; step++) {
      const [[provider, consumer, credits]] = randomEdges(rng, nodes, 1);
      const before = graphOf(edges);
      edges.push([provider, consumer, credits]);
      const after = graphOf(edges);
      for (const evaluator of nodes) {
        if (evaluator !== provider) {
          assert.ok(standing(after, evaluator, provider).standing >= standing(before, evaluator, provider).standing,
            `seed ${seed}: ${provider} served ${consumer} ${credits} and fell with ${evaluator}`);
        }
        if (evaluator !== consumer) {
          assert.ok(standing(after, evaluator, consumer).standing <= standing(before, evaluator, consumer).standing,
            `seed ${seed}: ${consumer} was served ${credits} by ${provider} and rose with ${evaluator}`);
        }
      }
    }
  }
});

test('drawing on standing lowers it by exactly that much and leaves the evaluator owed nothing more on trust', () => {
  const nodes = names('n', 12);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const rng = generator(seed);
    const graph = graphOf(randomEdges(rng, nodes, 60));
    for (const evaluator of nodes) {
      for (const subject of nodes.filter(node => node !== evaluator)) {
        const before = standing(graph, evaluator, subject).standing;
        if (before <= 0) continue;
        const owedOnTrust = unbacked(graph, evaluator);
        const drawn = amount(rng, before);
        graph.add(evaluator, subject, drawn);
        assert.equal(standing(graph, evaluator, subject).standing, before - drawn, `seed ${seed}`);
        assert.equal(unbacked(graph, evaluator), owedOnTrust, `seed ${seed}`);
        graph.add(evaluator, subject, -drawn);
      }
    }
  }
});

test('standing depends on the receipts alone: not on their order, their grouping or the names of peers', () => {
  const nodes = names('n', 12);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const rng = generator(seed);
    const edges = randomEdges(rng, nodes, 60);
    const graph = graphOf(edges);
    // The same service as many small receipts arriving in another order.
    const pieces = edges.flatMap(([provider, consumer, credits]) => {
      const first = Math.floor(rng() * credits);
      return [[provider, consumer, first], [provider, consumer, credits - first]];
    });
    const reordered = graphOf(shuffled(rng, pieces));
    // The same graph with every peer renamed, so that ids sort and iterate differently.
    const renamed = new Map(shuffled(rng, nodes).map((node, i) => [node, `peer-${String(nodes.length - i).padStart(3, '0')}`]));
    const relabeled = graphOf(shuffled(rng, edges).map(([provider, consumer, credits]) => [renamed.get(provider), renamed.get(consumer), credits]));
    for (const evaluator of nodes) {
      for (const subject of nodes.filter(node => node !== evaluator)) {
        const expected = standing(graph, evaluator, subject);
        assert.deepEqual(standing(reordered, evaluator, subject), expected, `seed ${seed}`);
        assert.deepEqual(standing(relabeled, renamed.get(evaluator), renamed.get(subject)), expected, `seed ${seed}`);
      }
      assert.equal(unbacked(reordered, evaluator), unbacked(graph, evaluator));
    }
  }
});

test('taking a receipt back out of the graph undoes it exactly', () => {
  const nodes = names('n', 8);
  const rng = generator(3);
  const edges = randomEdges(rng, nodes, 30);
  const graph = graphOf(edges);
  const extra = randomEdges(rng, [...nodes, 'new'], 20);
  for (const [provider, consumer, credits] of extra) graph.add(provider, consumer, credits);
  for (const [provider, consumer, credits] of shuffled(rng, extra)) graph.add(provider, consumer, -credits);
  const expected = graphOf(edges);
  assert.deepEqual(graph.nodes(), expected.nodes());
  for (const node of nodes) {
    assert.deepEqual(new Map([...graph.servedBy(node)].sort()), new Map([...expected.servedBy(node)].sort()));
    assert.deepEqual(new Map([...graph.servedTo(node)].sort()), new Map([...expected.servedTo(node)].sort()));
  }
});

test('the evaluator\'s own ledger stands in for receipts about its own dealings', () => {
  // Receipts say s served e 100. The ledger also knows of 80 served to s for which s never countersigned.
  const graph = graphOf([['s', 'e', 100], ['s', 'm', 50], ['m', 'e', 50]]);
  const accounts = [{ peer_id: 's', served: 80, used: 100 }, { peer_id: 'm', served: 0, used: 50 }];
  assert.deepEqual(standing(graph, 'e', 's'), { direct: 100, backing: 150, standing: 150 });
  assert.deepEqual(standing(graph, 'e', 's', accounts), { direct: 20, backing: 150, standing: 70 });
  // A receipt naming the evaluator that its ledger does not know of counts for nothing.
  assert.deepEqual(standing(graph, 'e', 's', [{ peer_id: 'm', served: 0, used: 50 }]), { direct: 0, backing: 50, standing: 50 });
  assert.equal(unbacked(graph, 'e', [{ peer_id: 'z', served: 30, used: 0 }, ...accounts]), 30);
});

test('a credit line is standing, capped where it rests on others\' receipts, plus a bounded allowance', () => {
  const limits = { unconfirmedCap: 1000, newcomerAllowance: 200, newcomerBudget: 500 };
  const line = (account, owedOnTrust = 0, changed = {}) => creditLine(account, owedOnTrust, { ...limits, ...changed });
  assert.equal(line({ standing: 0, direct: 0 }), 200, 'a stranger gets the allowance');
  assert.equal(line({ standing: 0, direct: 0 }, 400), 100, 'or what is left of the budget for all strangers');
  assert.equal(line({ standing: 0, direct: 0 }, 900), 0);
  assert.equal(line({ standing: -150, direct: -150 }), 50, 'debt uses the allowance up');
  assert.equal(line({ standing: -300, direct: -300 }), -100, 'and a peer past it must serve before it is served');
  assert.equal(line({ standing: 5000, direct: 0 }), 1200, 'standing earned elsewhere counts up to the cap');
  assert.equal(line({ standing: 5000, direct: 3000 }), 4200, 'what the peer served this node directly is not capped');
  assert.equal(line({ standing: 700, direct: 3000 }), 900, 'but never more than its standing');
  assert.equal(line({ standing: 5000, direct: -100 }, 0, { unconfirmedCap: 0, newcomerAllowance: 0 }), 0);
});

test('the leaderboard ranks by service that reaches the viewer, so a ring ranks below every backed peer', () => {
  const honest = names('h', 12);
  const ring = names('r', 6);
  for (let seed = 1; seed <= GRAPHS; seed++) {
    const rng = generator(seed);
    const everyone = ring.flatMap(a => ring.filter(b => b !== a).map(b => [a, b, FAKE_CREDITS]));
    const graph = graphOf(shuffled(rng, [...randomEdges(rng, honest, 50), ...everyone]));
    for (const viewer of honest) {
      const rows = leaderboard(graph, viewer);
      assert.equal(rows.length, new Set([...graph.nodes(), viewer]).size);
      const firstRing = rows.findIndex(row => ring.includes(row.peer_id));
      for (const [index, row] of rows.entries()) {
        if (ring.includes(row.peer_id)) assert.equal(row.backed, 0);
        else if (row.backed > 0) assert.ok(index < firstRing, `seed ${seed}`);
        assert.ok(row.served >= row.backed || row.peer_id === viewer, `seed ${seed}, ${row.peer_id}`);
      }
      assert.equal(rows.find(row => row.peer_id === ring[0]).served, FAKE_CREDITS * (ring.length - 1), 'claims are shown, not ranked');
      assert.equal(rows.find(row => row.peer_id === viewer).backed, total(graph.servedBy(viewer).values()));
    }
  }
});

test('two viewers rank the same peers differently, each by what reached it', () => {
  const graph = graphOf([['a', 'v1', 100], ['b', 'v1', 10], ['b', 'v2', 100], ['a', 'm', 40], ['m', 'v2', 30]]);
  const ranked = viewer => leaderboard(graph, viewer).filter(row => ['a', 'b'].includes(row.peer_id)).map(row => [row.peer_id, row.backed]);
  assert.deepEqual(ranked('v1'), [['a', 100], ['b', 10]]);
  assert.deepEqual(ranked('v2'), [['b', 100], ['a', 30]]);
});

test('standing and the leaderboard stay fast on a network of thousands', t => {
  const rng = generator(11);
  const nodes = names('n', 3000);
  // Squaring the draw makes some peers far busier than others, as real networks are.
  const busy = () => nodes[Math.floor(rng() ** 2 * nodes.length)];
  const graph = new ServedGraph();
  for (let i = 0; i < 30_000; i++) {
    const [provider, consumer] = [busy(), busy()];
    if (provider !== consumer) graph.add(provider, consumer, amount(rng, 1000));
  }
  const timed = work => {
    const started = performance.now();
    work();
    return performance.now() - started;
  };
  const pairs = Array.from({ length: 300 }, () => [busy(), busy()]).filter(([a, b]) => a !== b);
  const each = pairs.map(([evaluator, subject]) => timed(() => standing(graph, evaluator, subject))).sort((a, b) => a - b);
  // The busiest peers have the largest flow networks.
  const hubs = timed(() => { for (let i = 1; i < 20; i++) standing(graph, nodes[0], nodes[i]); }) / 19;
  const board = timed(() => leaderboard(graph, nodes[0]));
  const median = each[Math.floor(each.length / 2)];
  t.diagnostic(`standing: median ${median.toFixed(2)} ms, slowest ${each.at(-1).toFixed(2)} ms, between the busiest peers ${hubs.toFixed(2)} ms`);
  t.diagnostic(`leaderboard of ${nodes.length} peers: ${board.toFixed(2)} ms`);
  // Bounds far above what this takes on a laptop (a few ms), so a loaded machine passes, while an
  // algorithm that grew past linear in the network's size would not.
  assert.ok(median < 200 && hubs < 2000 && board < 4000, `median ${median}, hubs ${hubs}, board ${board}`);
});
