// downloadWatcher: the downloads list, read at every change, becomes download.progress and
// download.finished events, progress throttled, the end told exactly once.
import assert from 'node:assert/strict';
import test from 'node:test';

import { DOWNLOAD_PROGRESS_MS, downloadWatcher } from '../../../src/server/facade/node-events.ts';

function watched() {
  const events = [];
  let clock = 0;
  const watch = downloadWatcher((name, event) => events.push([name, event.downloaded_bytes, event.status]), () => clock);
  return { events, watch, advance: (ms: number) => { clock += ms; } };
}

const download = (bytes: number, status = 'downloading') => ({ model_id: 'm', name: 'M', source: 'hf', status, downloaded_bytes: bytes, total_bytes: 100 });

test('a new download is told at once, then at most every DOWNLOAD_PROGRESS_MS while its bytes move', () => {
  const { events, watch, advance } = watched();
  watch([download(0)]);
  watch([download(10)]);
  advance(DOWNLOAD_PROGRESS_MS);
  watch([download(20)]);
  advance(DOWNLOAD_PROGRESS_MS);
  watch([download(20)]);
  assert.deepEqual(events, [['download.progress', 0, 'downloading'], ['download.progress', 20, 'downloading']]);
});

test('a download that ends is told finished once, however often the list is read again', () => {
  const { events, watch } = watched();
  watch([download(50)]);
  watch([download(100, 'completed')]);
  watch([download(100, 'completed')]);
  assert.deepEqual(events.map(([name]) => name), ['download.progress', 'download.finished']);
});

test('a download dismissed from the list and started again is new', () => {
  const { events, watch } = watched();
  watch([download(100, 'failed')]);
  watch([]);
  watch([download(0)]);
  assert.deepEqual(events.map(([name, , status]) => `${name} ${status}`), ['download.finished failed', 'download.progress downloading']);
});
