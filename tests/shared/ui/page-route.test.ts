import { test } from 'node:test';
import assert from 'node:assert/strict';

import { routeOf } from '../../../src/shared/ui/page-route.ts';

test('a fragment names a view, a Settings section or a dialog, and anything else names nothing', () => {
  assert.deepEqual(routeOf('#chat'), { view: 'chat' });
  assert.deepEqual(routeOf('#Settings'), { view: 'settings' });
  assert.deepEqual(routeOf('#settings/keys'), { view: 'settings', section: 'keys' });
  assert.deepEqual(routeOf('#library'), { view: 'models', filter: 'all' });
  assert.deepEqual(routeOf('#activity'), { view: 'credits' });
  assert.deepEqual(routeOf('#peers/extra'), { view: 'peers' });
  assert.deepEqual(routeOf('#shortcuts'), { dialog: 'shortcuts' });
  for (const nothing of ['', '#', '#nope', '#__proto__', '#constructor', '#toString', '#%E0%A4%A']) assert.equal(routeOf(nothing), null, nothing);
});
