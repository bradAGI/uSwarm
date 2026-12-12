// Zero-dependency ephemeral ECDSA P-256 self-signed X.509 certificate generator.
// Used by the direct TLS 1.3 tensor lane so Windows (which rarely has `openssl` on PATH)
// gets the same pinned TLS 1.3 speed as macOS and Linux with zero external tools.

import { createHash, generateKeyPairSync, randomBytes, sign } from 'node:crypto';

function derLen(n) {
  if (n < 0x80) return Buffer.from([n]);
  const bytes = [];
  let v = n;
  while (v > 0) {
    bytes.unshift(v & 0xff);
    v >>= 8;
  }
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function derTag(tag, body) {
  return Buffer.concat([Buffer.from([tag]), derLen(body.length), body]);
}

function derSeq(...items) {
  return derTag(0x30, Buffer.concat(items));
}

function derSet(...items) {
  return derTag(0x31, Buffer.concat(items));
}

function derInt(buf) {
  let b = Buffer.isBuffer(buf) ? buf : Buffer.from([buf]);
  // Strip redundant leading 0x00 bytes, keep one if high bit is set (positive ASN.1 integer).
  let i = 0;
  while (i < b.length - 1 && b[i] === 0 && (b[i + 1] & 0x80) === 0) i++;
  b = b.subarray(i);
  if (b[0] & 0x80) b = Buffer.concat([Buffer.from([0x00]), b]);
  return derTag(0x02, b);
}

function derBitString(buf) {
  return derTag(0x03, Buffer.concat([Buffer.from([0x00]), buf]));
}

function derOid(bytes) {
  return derTag(0x06, Buffer.from(bytes));
}

function derUtcTime(date) {
  const pad = n => String(n).padStart(2, '0');
  const s = [
    String(date.getUTCFullYear()).slice(-2),
    pad(date.getUTCMonth() + 1),
    pad(date.getUTCDate()),
    pad(date.getUTCHours()),
    pad(date.getUTCMinutes()),
    pad(date.getUTCSeconds()),
    'Z',
  ].join('');
  return derTag(0x17, Buffer.from(s, 'ascii'));
}

function toPem(label, der) {
  const b64 = der.toString('base64').match(/.{1,64}/g).join('\n');
  return `-----BEGIN ${label}-----\n${b64}\n-----END ${label}-----\n`;
}

// OID 1.2.840.10045.4.3.2 (ecdsa-with-SHA256)
const OID_ECDSA_SHA256 = derOid([0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02]);
// OID 2.5.4.3 (commonName)
const OID_CN = derOid([0x55, 0x04, 0x03]);
// OID 2.5.29.17 (subjectAltName)
const OID_SAN = derOid([0x55, 0x1d, 0x11]);

export function generateEphemeralTlsCert(cn = 'sidecar-tensor') {
  const { publicKey, privateKey } = generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });
  const keyPem = privateKey.export({ type: 'pkcs8', format: 'pem' });

  const serial = randomBytes(16);
  serial[0] &= 0x7f; // positive
  if (serial[0] === 0) serial[0] = 1;

  const sigAlg = derSeq(OID_ECDSA_SHA256);
  const name = derSeq(derSet(derSeq(OID_CN, derTag(0x0c, Buffer.from(cn, 'utf8')))));
  const now = Date.now();
  const validity = derSeq(
    derUtcTime(new Date(now - 3600_000)),
    derUtcTime(new Date(now + 24 * 3600_000)),
  );
  // subjectAltName: dNSName [2] IMPLICIT IA5String
  const sanValue = derSeq(derTag(0x82, Buffer.from(cn, 'ascii')));
  const sanExt = derSeq(OID_SAN, derTag(0x04, sanValue));
  const extensions = derTag(0xa3, derSeq(sanExt));

  const tbs = derSeq(
    derTag(0xa0, derInt(2)), // v3
    derInt(serial),
    sigAlg,
    name,
    validity,
    name,
    spkiDer,
    extensions,
  );

  const signature = sign('sha256', tbs, privateKey);
  const certDer = derSeq(tbs, sigAlg, derBitString(signature));
  const certPem = toPem('CERTIFICATE', certDer);
  const certSha256 = createHash('sha256').update(certDer).digest('hex');

  return { certPem, keyPem, certSha256 };
}
