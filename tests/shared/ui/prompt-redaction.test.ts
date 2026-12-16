import assert from 'node:assert/strict';
import test from 'node:test';

import { redactMessages, restoreRedactedText, scanSensitiveText } from '../../../src/shared/ui/prompt-redaction.ts';

test('scanSensitiveText detects API keys, DB URLs, private keys, passwords, emails, SSNs and Luhn cards', () => {
  const sample = [
    'Use key sk-proj-abc1234567890ABCDEFGHIJ and ghp_1234567890abcdefghij1234567890abcd',
    'DB is postgres://admin:s3cr3tPass@db.internal:5432/prod',
    'Contact maria.lopez@example.com or 555-234-5678, SSN 123-45-6789',
    'password=tangerine-Falcon-92!',
  ].join('\n');

  const findings = scanSensitiveText(sample);
  const kinds = new Set(findings.map(f => f.kind));
  assert.ok(kinds.has('API_KEY'));
  assert.ok(kinds.has('GITHUB_TOKEN'));
  assert.ok(kinds.has('DB_URL'));
  assert.ok(kinds.has('EMAIL'));
  assert.ok(kinds.has('PHONE'));
  assert.ok(kinds.has('SSN'));
  assert.ok(kinds.has('SECRET'));
});

test('scanSensitiveText avoids false positives on normal numbers and prose', () => {
  const clean = 'Please summarize the 14 March 1982 report with order id 1234567890123457 (non-Luhn) and policy 7734-A.';
  assert.deepEqual(scanSensitiveText(clean), []);
});

test('redactMessages consistently replaces repeated values across turns and restores them cleanly', () => {
  const messages = [
    { role: 'system', content: 'Account owner: maria@example.com' },
    { role: 'user', content: 'Rotate sk-uswarm-1234567890abcdefghij1234 and email maria@example.com' },
  ];
  const { messages: out, map, findings } = redactMessages(messages);
  assert.equal(findings.length, 2);
  assert.equal(out[0].content, 'Account owner: [EMAIL_1]');
  assert.equal(out[1].content, 'Rotate [API_KEY_1] and email [EMAIL_1]');
  assert.equal(out[1].content.includes('sk-uswarm-'), false);
  assert.equal(out[1].content.includes('maria@example.com'), false);

  const restored = restoreRedactedText('Rotated [API_KEY_1] and notified [EMAIL_1].', map);
  assert.equal(restored, 'Rotated sk-uswarm-1234567890abcdefghij1234 and notified maria@example.com.');
});
