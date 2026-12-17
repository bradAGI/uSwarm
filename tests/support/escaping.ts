// Escaping checks for markup a component writes. A test that only finds no raw `<img` in the output
// passes when the hostile text was dropped or mangled too, so this asserts both halves: none of it
// is markup, and it is all there, exactly as `esc` writes it, as many times as it was given.
import assert from 'node:assert/strict';

export const HOSTILE = '"><img src=x onerror=alert(1)>';
const ESCAPED = '&quot;&gt;&lt;img src=x onerror=alert(1)&gt;';

export function assertEscaped(html: string, times = 1) {
  assert.doesNotMatch(html, /<img/, 'no hostile text is written as markup');
  assert.equal(html.split(ESCAPED).length - 1, times, `the hostile text is shown escaped ${times} time(s):\n${html}`);
}
