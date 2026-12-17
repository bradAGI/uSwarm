import assert from 'node:assert/strict';
import test from 'node:test';

import { redactMessages, restoreRedactedText, scanSensitiveText } from '../../../src/shared/ui/prompt-redaction.ts';

// Each kind of secret and personal detail, in a sentence, with the exact text that must be found.
// The token-shaped samples are put together at run time, so that no scanner takes this file for a
// leaked credential.
const PRIVATE_KEY = ['-----BEGIN RSA PRIVATE KEY-----', 'MIIBOgIBAAJBAK', '-----END RSA PRIVATE KEY-----'].join('\n');
const JWT = ['eyJ' + 'hbGciOiJIUzI1NiJ9', 'eyJ' + 'zdWIiOiIxMjM0NTY3ODkwIn0', 'SflKxwRJSMeKKF2QT4fwpM'].join('.');
const SAMPLES: Array<[kind: string, text: string, found: string]> = [
  ['PRIVATE_KEY', `My key:\n${PRIVATE_KEY}\nthanks`, PRIVATE_KEY],
  ['DB_URL', 'DB is postgres://admin:s3cr3tPass@db.internal:5432/prod today', 'postgres://admin:s3cr3tPass@db.internal:5432/prod'],
  ['API_KEY', 'Use key sk-proj-abc1234567890ABCDEFGHIJ now', 'sk-proj-abc1234567890ABCDEFGHIJ'],
  ['GITHUB_TOKEN', `token ${'ghp_'}1234567890abcdefghij1234567890abcd ok`, `${'ghp_'}1234567890abcdefghij1234567890abcd`],
  ['AWS_KEY', `aws ${'AKIA'}${'IOSFODNN7EXAMPLE'} here`, `${'AKIA'}${'IOSFODNN7EXAMPLE'}`],
  ['GOOGLE_KEY', `maps ${'AIza'}${'SyD-1234567890abcdefghijklmnopqrstu'} key`, `${'AIza'}${'SyD-1234567890abcdefghijklmnopqrstu'}`],
  ['SLACK_TOKEN', `slack ${'xoxb'}-1234567890-abcdefghij bot`, `${'xoxb'}-1234567890-abcdefghij`],
  ['HF_TOKEN', `hub ${'hf_'}abcdefghijklmnopqrstuvwxyz12 token`, `${'hf_'}abcdefghijklmnopqrstuvwxyz12`],
  ['JWT', `Authorization: Bearer ${JWT}`, JWT],
  ['SECRET', 'password=tangerine-Falcon-92!', 'tangerine-Falcon-92!'],
  ['SSN', 'SSN 123-45-6789 on file', '123-45-6789'],
  ['CARD', 'card 4111 1111 1111 1111 exp 12/29', '4111 1111 1111 1111'],
  ['EMAIL', 'Contact maria.lopez@example.com please', 'maria.lopez@example.com'],
  ['PHONE', 'call 555-234-5678 tomorrow', '555-234-5678'],
];

test('each kind of secret and personal detail is found, exactly where it is', () => {
  for (const [kind, text, found] of SAMPLES) {
    const findings = scanSensitiveText(text);
    assert.deepEqual(findings.map(f => [f.kind, f.value]), [[kind, found]], kind);
    assert.equal(text.slice(findings[0].start, findings[0].end), found, `${kind} position`);
    assert.equal(findings[0].severity, ['SSN', 'CARD', 'EMAIL', 'PHONE'].includes(kind) ? 'pii' : 'secret', `${kind} severity`);
  }
});

test('a finding is previewed without showing the whole value', () => {
  const [key] = scanSensitiveText('Use key sk-proj-abc1234567890ABCDEFGHIJ now');
  assert.equal(key.preview, 'sk-p…HIJ');
  const [pem] = scanSensitiveText(PRIVATE_KEY);
  assert.equal(pem.preview, '-----BEGIN … PRIVATE KEY-----');
  // A secret is never shown whole in its preview.
  for (const [, text, found] of SAMPLES) assert.notEqual(scanSensitiveText(text)[0].preview, found);
});

test('a number that fails the card checksum is not a card, and a placeholder is not a password', () => {
  assert.deepEqual(scanSensitiveText('card 4111 1111 1111 1112'), []);
  assert.deepEqual(scanSensitiveText('password=[SECRET_1]'), []);
  // A database URL with credentials is one finding, not also an email for the part after the @.
  assert.deepEqual(scanSensitiveText('mysql://root:hunter22@db.example.com/app').map(f => f.kind), ['DB_URL']);

  // Redacting a card keeps the words around it apart.
  assert.equal(redactMessages([{ role: 'user', content: 'card 4111 1111 1111 1111 exp 12/29' }]).messages[0].content, 'card [CARD_1] exp 12/29');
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
