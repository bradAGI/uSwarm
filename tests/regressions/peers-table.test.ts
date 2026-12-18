// The Peers view (src/page/views/peers/peers-view.ts) in the real page: a node connected to three
// real peers over a local relay, one of which answered a chat of its, drawn in a headless Chromium.
// Its list shows one row per connected peer, the details pane the facts of the peer chosen, the
// filter narrows the list and the leaderboard, and blocking a peer from its details lets it go and
// keeps it in the node's `blocked_peers`, and unblocking it from the peers seen before lets it back in.
// A peer added by the address its owner handed on, in the Add peer dialog, connects.
import assert from 'node:assert/strict';
import test from 'node:test';

import { chromium, type Page } from 'playwright';

import { formatCredits } from '../../src/shared/economy/money.ts';
import { ALONE, chatRequest, idOf, llamaServerOrStandIn, MODEL_ID, pinned, sharing, startNode, startRelay, stateWhen } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const stateOf = async (node: { url: string }): Promise<any> => (await fetch(`${node.url}/api/state`)).json();
// How the page names a peer with a nickname: the nickname, then its peer id's first eight characters.
const labelOf = (nickname: string, peerId: string) => `${nickname} (${peerId.slice(0, 8)})`;

// Waits until `check` returns nothing, and fails with what it last returned if that takes too long.
// Each try reads the node and the page afresh, since the node pushes its state whenever it changes.
async function until(check: () => Promise<string | null>, ms = 15_000) {
  const deadline = Date.now() + ms;
  let last = await check();
  while (last !== null && Date.now() < deadline) {
    await new Promise(resolve => setTimeout(resolve, 100));
    last = await check();
  }
  assert.equal(last, null);
}

// The ids of the peers drawn in the list, in order.
const listed = (page: Page) => page.$$eval('#peers-tbody > tr[data-peer-id]', rows => rows.map(row => (row as HTMLElement).dataset.peerId));
// The details pane's facts, by their term.
const factsOf = (page: Page) => page.$$eval('#peer-pane dl.facts > dt', terms => Object.fromEntries(terms.map(term => [term.textContent.trim(), (term.nextElementSibling as HTMLElement).innerText.replace(/\s+/g, ' ').trim()])));
// What the General tab says of a peer's connection, from the node's own record of it.
const connectionText = connection => (!connection ? 'No active path' : connection.kind === 'direct' ? `Direct (${connection.address})` : `Relayed via ${connection.relay}`);

test('the Peers view lists each connected peer, shows its facts, filters the list and the leaderboard, and blocks a peer from its details', { skip: await absent('chromium'), timeout: 180_000 }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const hub = await startNode(t, { ...pinned(relay), nickname: 'Hub' });
  const [alice, bob, carol] = await Promise.all([
    startNode(t, { ...pinned(relay), nickname: 'Alice' }),
    startNode(t, { ...pinned(relay), ...sharing(engine), nickname: 'Bob' }),
    startNode(t, { ...pinned(relay), nickname: 'Carol' }),
  ]);
  const nicknames = new Map([[idOf(alice), 'Alice'], [idOf(bob), 'Bob'], [idOf(carol), 'Carol']]);
  await stateWhen(hub, state => [...nicknames].every(([id, nickname]) => state.peers.some(peer => peer.peer_id === id && peer.nickname === nickname))
    && state.network_models.some(model => model.model_id === MODEL_ID));

  // Bob answers a chat of the hub's, so that the hub has used something of Bob's and of nobody else's.
  const answer = await hub.facade.infer({ model: MODEL_ID, request: chatRequest(), mode: 'p2p' });
  assert.equal(answer.peer, idOf(bob));
  await stateWhen(hub, state => state.peers.find(peer => peer.peer_id === idOf(bob))?.used > 0 && state.leaderboard.some(row => row.peer_id === idOf(bob)));

  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  // The engines list adds whatever answers on this machine's well-known ports; this test is about peers.
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
  await page.goto(hub.url);
  await page.locator('#sidebar [data-nav]').filter({ hasText: 'Network' }).first().click();
  await page.locator('#classic-network-tabs [data-net-view="peers"]').click();
  await page.locator('#peers-tbody > tr[data-peer-id]').nth(2).waitFor();

  // One row per connected peer, named by its nickname and the start of its peer id.
  const ids = await listed(page);
  assert.deepEqual([...ids].sort(), [...nicknames.keys()].sort(), 'one row per connected peer, and no other');
  for (const [id, nickname] of nicknames) {
    const name = (await page.locator(`#peers-tbody > tr[data-peer-id="${id}"] > td`).first().innerText()).trim();
    assert.ok(name.startsWith(labelOf(nickname, id)), `${nickname}'s row names it: ${name}`);
  }

  // Choosing a row shows that peer's facts, as the node records them.
  for (const [id, nickname] of nicknames) {
    await page.locator(`#peers-tbody > tr[data-peer-id="${id}"]`).click();
    assert.equal(await page.locator(`#peers-tbody > tr[data-peer-id="${id}"]`).getAttribute('aria-selected'), 'true');
    await until(async () => {
      const peer = (await stateOf(hub)).peers.find(candidate => candidate.peer_id === id);
      const shown = await factsOf(page);
      const expected = {
        Peer: labelOf(nickname, id),
        'Peer ID': id,
        Connection: connectionText(peer.connection),
        'Served / Used': `${formatCredits(peer.served)} served · ${formatCredits(peer.used)} used (points)`,
      };
      const wrong = Object.entries(expected).filter(([term, value]) => term === 'Peer ID' ? !shown[term]?.startsWith(value) : shown[term] !== value);
      return wrong.length ? `${nickname}'s facts: ${JSON.stringify(wrong.map(([term, value]) => ({ term, expected: value, shown: shown[term] })))}` : null;
    });
  }
  // The one peer that answered shows what the hub used of it; the others show none.
  await page.locator(`#peers-tbody > tr[data-peer-id="${idOf(bob)}"]`).click();
  const used = (await stateOf(hub)).peers.find(peer => peer.peer_id === idOf(bob)).used;
  assert.ok(used > 0);
  assert.match((await factsOf(page))['Served / Used'], new RegExp(`· ${formatCredits(used).replace(/[.,]/g, '\\$&')} used`));
  await page.locator(`#peers-tbody > tr[data-peer-id="${idOf(alice)}"]`).click();
  assert.equal((await factsOf(page))['Served / Used'], '0 served · 0 used (points)');

  // The filter narrows the list: by nickname, by peer id, and to nothing with a message.
  const filter = page.locator('#list-search');
  const filtered = async (query: string, expected: string[]) => {
    await filter.fill(query);
    await until(async () => {
      const shown = await listed(page);
      return shown.join() === expected.join() ? null : `filter ${JSON.stringify(query)} shows ${shown.map(id => nicknames.get(id))}`;
    });
  };
  await filtered('alice', [idOf(alice)]);
  await filtered(idOf(carol).slice(0, 12), [idOf(carol)]);
  await filtered('no such peer', []);
  assert.equal(await page.locator('#peers-empty').innerText(), 'No peers match this filter.');
  await filtered('', ids);
  assert.ok(await page.locator('#peers-empty').isHidden());

  // The leaderboard: the hub and the peer that served it, in the node's order, each with what reached it.
  await page.locator('#peers-tab-leaderboard').click();
  const board = (await stateOf(hub)).leaderboard;
  const boardRows = () => page.$$eval('#leaderboard-tbody > tr', rows => rows.map(row => [...row.children].map(cell => (cell as HTMLElement).innerText.trim())));
  await until(async () => ((await boardRows()).length === board.length ? null : `leaderboard rows: ${JSON.stringify(await boardRows())}`));
  assert.deepEqual((await boardRows()).map(([rank, label, reached]) => [rank, label.replace(/\s*you$/, ''), reached]),
    board.map((row, i) => [String(i + 1), labelOf(row.nickname, row.peer_id), formatCredits(row.backed)]), 'the leaderboard as the node ranks it');
  assert.ok(board.some(row => row.peer_id === idOf(bob) && row.backed > 0), 'the peer that served the hub is on the leaderboard');
  await filter.fill('bob');
  await until(async () => {
    const rows = await boardRows();
    return rows.length === 1 && rows[0][1] === labelOf('Bob', idOf(bob)) ? null : `filtered leaderboard: ${JSON.stringify(rows)}`;
  });
  await filter.fill('no such peer');
  await until(async () => ((await boardRows()).map(row => row.join(' ')).join() === 'No peers match your filter.' ? null : `leaderboard: ${JSON.stringify(await boardRows())}`));
  await filter.fill('');
  await page.locator('#peers-tab-list').click();
  await until(async () => ((await listed(page)).length === 3 ? null : 'the list is back'));

  // Blocking a peer from its details: confirmed, it leaves the list and the node keeps it blocked.
  await page.locator(`#peers-tbody > tr[data-peer-id="${idOf(carol)}"]`).click();
  await page.locator('#peer-pane [data-peer-block]').click();
  await page.locator('[data-confirm="yes"]').click();
  await page.locator(`#peers-tbody > tr[data-peer-id="${idOf(carol)}"]`).waitFor({ state: 'detached' });
  assert.deepEqual([...await listed(page)].sort(), [idOf(alice), idOf(bob)].sort(), 'the others stay listed');
  await until(async () => {
    const state = await stateOf(hub);
    return state.settings.blocked_peers.includes(idOf(carol)) && !state.peers.some(peer => peer.peer_id === idOf(carol))
      ? null : `blocked_peers ${JSON.stringify(state.settings.blocked_peers)}, peers ${state.peers.map(peer => peer.nickname)}`;
  });
  assert.deepEqual((await stateOf(hub)).settings.blocked_peers, [idOf(carol)], 'only the peer blocked');
  // It is listed among the peers seen before, as blocked, where it can be let in again.
  await page.locator('#peers-tab-seen').click();
  const seen = page.locator(`#peers-seen [data-seen-peer="${idOf(carol)}"]`);
  await seen.waitFor();
  assert.match(await seen.innerText(), /Blocked/);
  assert.equal(await seen.locator('[data-peer-unblock]').count(), 1);

  // Unblocking it there takes it off the node's `blocked_peers`, and it is met again: it comes back
  // among the connected peers, in the node's state and in the list, and leaves the peers seen before.
  await seen.locator('[data-peer-unblock]').click();
  await until(async () => {
    const state = await stateOf(hub);
    return state.settings.blocked_peers.length === 0 && state.peers.some(peer => peer.peer_id === idOf(carol))
      ? null : `blocked_peers ${JSON.stringify(state.settings.blocked_peers)}, peers ${state.peers.map(peer => peer.nickname)}`;
  }, 60_000);
  await seen.waitFor({ state: 'detached' });
  await page.locator('#peers-tab-list').click();
  await page.locator(`#peers-tbody > tr[data-peer-id="${idOf(carol)}"]`).waitFor();
  assert.deepEqual([...await listed(page)].sort(), [...nicknames.keys()].sort(), 'every peer is listed again');

  assert.deepEqual(errors, [], 'no console errors');
});

test('a peer added by its address in the Add peer dialog connects and is listed, found by hand', { skip: await absent('chromium'), timeout: 120_000 }, async t => {
  // Two nodes that discover nobody: the only way they meet is the address typed into the dialog.
  const [here, there] = await Promise.all([startNode(t, { ...ALONE, nickname: 'Here' }), startNode(t, { ...ALONE, nickname: 'There' })]);
  const address = there.facade.state().swarm_address;
  assert.equal(typeof address, 'string');
  assert.deepEqual((await stateOf(here)).peers, [], 'they have not met');

  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
  await page.goto(here.url);
  await page.locator('#sidebar [data-nav]').filter({ hasText: 'Network' }).first().click();
  await page.locator('#classic-network-tabs [data-net-view="peers"]').click();

  await page.locator('#peers-tb-add').click();
  const dialog = page.locator('#modal form.add-peer');
  await dialog.waitFor();
  // The dialog also shows this node's own address, to hand on.
  assert.equal(await dialog.locator('.add-peer__own').innerText(), here.facade.state().swarm_address);
  await dialog.locator('#add-peer-address').fill(address);
  const added = page.waitForResponse(response => response.url().endsWith('/api/peers/add'));
  await dialog.locator('button[type="submit"]').click();
  assert.deepEqual(await (await added).json(), { connected: true, peer_id: idOf(there) });
  const status = page.locator('#peers-add-status');
  await status.filter({ hasText: 'Connected to' }).waitFor();
  assert.equal((await status.innerText()).trim(), `Connected to ${idOf(there).slice(0, 16)}`);
  assert.equal(await dialog.locator('#add-peer-address').inputValue(), '', 'the field is cleared');

  // The node holds the connection, found by hand, and the list draws it once the dialog is closed.
  const state = await stateWhen(here, s => s.peers.some(peer => peer.peer_id === idOf(there) && peer.nickname === 'There'));
  assert.deepEqual(state.peers.map(peer => [peer.peer_id, peer.found_by]), [[idOf(there), 'manual']]);
  await dialog.locator('[data-close]').click();
  await page.locator(`#peers-tbody > tr[data-peer-id="${idOf(there)}"]`).waitFor();
  assert.deepEqual(await listed(page), [idOf(there)]);
  const name = (await page.locator(`#peers-tbody > tr[data-peer-id="${idOf(there)}"] > td`).first().innerText()).trim();
  assert.ok(name.startsWith(labelOf('There', idOf(there))), `the row names it: ${name}`);

  assert.deepEqual(errors, [], 'no console errors');
});
