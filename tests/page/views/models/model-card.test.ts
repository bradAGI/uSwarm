import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../../support/page-imports.ts';

// views/models/model-card.ts: a model's card without its front matter, drawn as escaped Markdown.
const { cardBody, mayHaveCard } = await pageModule('views/models/model-card.ts');

test('a card is drawn without the front matter the node reads its license from', () => {
  assert.equal(cardBody('---\nlicense: mit\nbase_model: a/b\n---\n# Title\n\nText.\n'), '# Title\n\nText.');
  assert.equal(cardBody('﻿---\r\nlicense: mit\r\n---\r\nBody'), 'Body');
  assert.equal(cardBody('# No front matter\n---\nrule'), '# No front matter\n---\nrule');
});

test('only a model of this device with files in the models folder has a card to show', () => {
  assert.equal(mayHaveCard({ local: true, local_path: '/m/x', model_id: 'a'.repeat(64) }), true);
  assert.equal(mayHaveCard({ local: true, local_path: null, model_id: 'a'.repeat(64) }), false);
  assert.equal(mayHaveCard({ local: true, listing: {}, local_path: '/m/x', model_id: 'a' }), false);
  assert.equal(mayHaveCard({ local: false, local_path: '/m/x', model_id: 'a' }), false);
});
