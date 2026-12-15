import { test } from 'node:test';
import assert from 'node:assert/strict';

import { esc } from '../../../src/shared/ui/escape-html.ts';

test('esc leaves no character that can break out of text or a quoted attribute', () => {
  for (const hostile of ['"><img src=x onerror=alert(1)>', "' onmouseover='x", '&lt;', '<script>', null, undefined, 42]) {
    assert.doesNotMatch(esc(hostile).replace(/&(amp|lt|gt|quot|#39);/g, ''), /[&<>"']/, String(hostile));
  }
});
