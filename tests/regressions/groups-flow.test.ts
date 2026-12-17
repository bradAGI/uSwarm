// Friends & Devices (src/page/views/groups/groups-view.ts), end to end in a headless Chromium on
// two real nodes that meet only through a local relay and their group: the QR code drawn for an
// invite holds exactly the invite shown beside it, read back from the drawn modules by a decoder
// written here from the standard (ISO/IEC 18004), and the member's Online column follows the
// member's node, Online while it is connected and Offline once it has closed.
import assert from 'node:assert/strict';
import test from 'node:test';

import { chromium } from 'playwright';

import { qrMatrix } from '../../src/shared/ui/qr-code.ts';
import { ALONE, idOf, request, startNode, startRelay, stateWhen } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

// Level M's blocks by version (the standard's Table 9): error correction codewords per block, and
// the number of blocks.
const ECC_PER_BLOCK_M = [0, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26, 26, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28];
const BLOCKS_M = [0, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16, 17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49];
// The data masks, by column x and row y.
const MASKS: ((x: number, y: number) => boolean)[] = [
  (x, y) => (x + y) % 2 === 0,
  (_x, y) => y % 2 === 0,
  x => x % 3 === 0,
  (x, y) => (x + y) % 3 === 0,
  (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2 === 0,
  (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
  (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0,
  (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0,
];

// Multiplication in GF(256) modulo x^8 + x^4 + x^3 + x^2 + 1, for checking each block's codewords.
function gfMultiply(a: number, b: number) {
  let product = 0;
  for (; b; b >>= 1, a = (a << 1) ^ (a & 0x80 ? 0x11d : 0)) if (b & 1) product ^= a;
  return product;
}

// The modules [row][column] of the SVG path qrSvg draws: one unit square per dark module, offset by the quiet zone.
function drawnMatrix(viewBox: string, path: string): boolean[][] {
  const quiet = 4;
  const size = Number(viewBox.split(' ')[2]) - quiet * 2;
  const matrix = Array.from({ length: size }, () => Array<boolean>(size).fill(false));
  const squares = [...path.matchAll(/M(\d+) (\d+)h1v1h-1z/g)];
  assert.equal(squares.map(square => square[0]).join(''), path, 'the path is unit squares only');
  for (const [, x, y] of squares) matrix[Number(y) - quiet][Number(x) - quiet] = true;
  return matrix;
}

// Reads a level-M byte-mode symbol as a scanner does, from its modules alone: the format bits for
// the level and mask, the codewords in the standard's zigzag order with the mask taken off, the
// blocks put back together (each checked to be a Reed–Solomon codeword), and the bytes as UTF-8.
function decodeQr(matrix: boolean[][]): string {
  const size = matrix.length;
  const version = (size - 17) / 4;
  assert.ok(Number.isInteger(version) && version >= 1 && version <= 40, `a symbol's size: ${size}`);

  // The format bits beside the top-left finder, bit 0 first.
  const formatAt = [[0, 8], [1, 8], [2, 8], [3, 8], [4, 8], [5, 8], [7, 8], [8, 8], [8, 7], [8, 5], [8, 4], [8, 3], [8, 2], [8, 1], [8, 0]];
  const format = formatAt.reduce((bits, [y, x], i) => bits | (Number(matrix[y][x]) << i), 0) ^ 0x5412;
  assert.equal(format >> 13, 0, 'error correction level M');
  const mask = (format >> 10) & 7;

  // The function modules, which hold no data.
  const reserved = Array.from({ length: size }, () => Array<boolean>(size).fill(false));
  const reserve = (top: number, left: number, height: number, width: number) => {
    for (let y = top; y < top + height; y++) for (let x = left; x < left + width; x++) reserved[y][x] = true;
  };
  reserve(0, 0, 9, 9);
  reserve(0, size - 8, 9, 8);
  reserve(size - 8, 0, 8, 9);
  reserve(6, 0, 1, size);
  reserve(0, 6, size, 1);
  if (version >= 7) {
    reserve(0, size - 11, 6, 3);
    reserve(size - 11, 0, 3, 6);
  }
  if (version >= 2) {
    const count = Math.floor(version / 7) + 2;
    const step = version === 32 ? 26 : Math.ceil((version * 4 + 4) / (count * 2 - 2)) * 2;
    const centers = [6];
    for (let center = size - 7; centers.length < count; center -= step) centers.splice(1, 0, center);
    for (const [i, cy] of centers.entries()) {
      for (const [j, cx] of centers.entries()) {
        const onFinder = (i === 0 && j === 0) || (i === 0 && j === count - 1) || (i === count - 1 && j === 0);
        if (!onFinder) reserve(cy - 2, cx - 2, 5, 5);
      }
    }
  }

  // The codewords, read two columns at a time from the right, up and down in turn.
  const bits: number[] = [];
  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    const upward = ((right + 1) & 2) === 0;
    for (let step = 0; step < size; step++) {
      const y = upward ? size - 1 - step : step;
      for (const x of [right, right - 1]) {
        if (!reserved[y][x]) bits.push(Number(matrix[y][x] !== MASKS[mask](x, y)));
      }
    }
  }
  const codewords: number[] = [];
  for (let i = 0; i + 8 <= bits.length; i += 8) codewords.push(bits.slice(i, i + 8).reduce((byte, bit) => (byte << 1) | bit, 0));

  // The blocks: the short ones first, each long one a data codeword longer, interleaved codeword by codeword.
  const blockCount = BLOCKS_M[version];
  const eccLength = ECC_PER_BLOCK_M[version];
  const shortLength = Math.floor(codewords.length / blockCount);
  const shortBlocks = blockCount - (codewords.length % blockCount);
  const dataLengths = Array.from({ length: blockCount }, (_, b) => shortLength - eccLength + (b < shortBlocks ? 0 : 1));
  const blocks = dataLengths.map(() => [] as number[]);
  let next = 0;
  for (let i = 0; i < Math.max(...dataLengths); i++) for (const [b, length] of dataLengths.entries()) if (i < length) blocks[b].push(codewords[next++]);
  const data = blocks.flat();
  for (let i = 0; i < eccLength; i++) for (const block of blocks) block.push(codewords[next++]);
  // Every block evaluates to zero at the generator's roots, α^0 to α^(n-1).
  for (const [b, block] of blocks.entries()) {
    for (let i = 0, root = 1; i < eccLength; i++, root = gfMultiply(root, 2)) {
      assert.equal(block.reduce((sum, codeword) => gfMultiply(sum, root) ^ codeword, 0), 0, `block ${b} is a Reed–Solomon codeword at root ${i}`);
    }
  }

  // Byte mode, its count, and the bytes.
  const stream = data.flatMap(byte => Array.from({ length: 8 }, (_, i) => (byte >> (7 - i)) & 1));
  const read = (from: number, length: number) => stream.slice(from, from + length).reduce((value, bit) => value * 2 + bit, 0);
  assert.equal(read(0, 4), 0b0100, 'byte mode');
  const countBits = version <= 9 ? 8 : 16;
  const length = read(4, countBits);
  const bytes = Uint8Array.from({ length }, (_, i) => read(4 + countBits + i * 8, 8));
  return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
}

const LOCAL = (relay: { url: string }) => ({ ...ALONE, nostr_relays: [relay.url], public_network: false });

test('an invite\'s QR code holds exactly the invite shown, and a member reads Online while connected and Offline once its node closed', { skip: await absent('chromium'), timeout: 120_000 }, async t => {
  // The decoder first reads two symbols that tests/shared/ui/qr-code.test.ts checks module for
  // module against another encoder's (versions 2 and 16: alignment patterns and version bits).
  assert.equal(decodeQr(qrMatrix('µSwarm – ünïcode ✓')), 'µSwarm – ünïcode ✓');
  assert.equal(decodeQr(qrMatrix(`uswarm-invite:${'x'.repeat(400)}`)), `uswarm-invite:${'x'.repeat(400)}`);

  const relay = await startRelay(t);
  // Off the public network both: they meet only because they share the group.
  const owner = await startNode(t, { ...LOCAL(relay), nickname: 'Owner' });
  const friend = await startNode(t, { ...LOCAL(relay), nickname: 'Friend' });
  const friendId = idOf(friend);
  const created = await request(owner, 'POST', '/api/groups', { name: 'Team' });
  assert.equal(created.status, 200, JSON.stringify(created.body));
  const [{ group_id: groupId }] = created.body.groups;

  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  await page.goto(owner.url);
  await page.locator('#nav button[data-view="swarms"]').click();
  await page.locator(`#swarms-tbody tr[data-swarm-id="${groupId}"]`).click();

  // The owner makes an invite for the friend's peer id from the group's pane.
  await page.locator('#swarms-detail [data-group-invite-toggle]').click();
  await page.locator('#swarms-detail [data-group-invite-peer]').fill(friendId);
  await page.locator('#swarms-detail [data-group-invite-make]').click();
  const shown = page.locator('#swarms-detail [data-group-invite-out]');
  await shown.waitFor();
  const invite = await shown.inputValue();
  assert.match(invite, /^uswarm-invite:[A-Za-z0-9_-]+$/);

  // The code drawn beside it reads back as that invite, module for module the encoder's symbol for it.
  const svg = page.locator('#swarms-detail .swarm-invite__qr svg.qr-code');
  assert.equal(await svg.getAttribute('aria-label'), 'QR code of the invite');
  const matrix = drawnMatrix(await svg.getAttribute('viewBox'), await svg.locator('path.qr-code__modules').getAttribute('d'));
  assert.equal(decodeQr(matrix), invite);
  assert.deepEqual(matrix, qrMatrix(invite));

  // The shown invite is the real one: the friend joins with it, and the two nodes meet.
  const joined = await request(friend, 'POST', '/api/groups/join', { invite });
  assert.equal(joined.status, 200, JSON.stringify(joined.body));
  assert.deepEqual(joined.body.groups.map(group => group.group_id), [groupId]);

  const online = page.locator('#group-members-table tbody tr', { has: page.locator(`[title="${friendId}"]`) }).locator('td[data-online]');
  await page.locator('#group-members-table tbody tr td[data-online="true"]', { hasText: 'Online' }).waitFor();
  assert.equal(await online.getAttribute('data-online'), 'true');
  assert.equal((await online.textContent()).trim(), 'Online');
  assert.equal(await page.locator('#group-members-table tbody tr').count(), 2);
  assert.equal((await page.locator(`#swarms-tbody tr[data-swarm-id="${groupId}"] td`).nth(3).textContent()).trim(), '2 / 2');

  // The friend's node closes: it leaves its peers, and the column says Offline.
  await friend.close();
  await stateWhen(owner, state => state.groups[0].members.some(member => member.peer_id === friendId && !member.connected));
  await page.locator('#group-members-table tbody tr td[data-online="false"]').waitFor();
  assert.equal((await online.textContent()).trim(), 'Offline');
  assert.equal((await page.locator(`#swarms-tbody tr[data-swarm-id="${groupId}"] td`).nth(3).textContent()).trim(), '1 / 2');
  assert.deepEqual(errors, []);
});
