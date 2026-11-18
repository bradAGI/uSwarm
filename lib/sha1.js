// Web Crypto has no incremental digest and Blob.arrayBuffer() cannot hold a
// multi-gigabyte model, so large files go through the streaming implementation.
const WEB_CRYPTO_MAX_BYTES = 2 * 1024 ** 3;
const BLOCK_BYTES = 64;
const K = [0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xCA62C1D6];

const toHex = buffer =>
  [...new Uint8Array(buffer)].map(b => b.toString(16).padStart(2, '0')).join('');

export async function streamingSha1(blob) {
  const H = new Uint32Array([0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0]);
  const w = new Uint32Array(80);

  const processBlock = (bytes, at) => {
    for (let i = 0; i < 16; i++) {
      const o = at + i * 4;
      w[i] = (bytes[o] << 24) | (bytes[o + 1] << 16) | (bytes[o + 2] << 8) | bytes[o + 3];
    }
    for (let i = 16; i < 80; i++) {
      const t = w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16];
      w[i] = (t << 1) | (t >>> 31);
    }
    let [a, b, c, d, e] = H;
    for (let i = 0; i < 80; i++) {
      const f = i < 20 ? (b & c) | (~b & d) : i < 40 ? b ^ c ^ d : i < 60 ? (b & c) | (b & d) | (c & d) : b ^ c ^ d;
      const temp = (((a << 5) | (a >>> 27)) + f + e + K[(i / 20) | 0] + w[i]) >>> 0;
      e = d; d = c; c = (b << 30) | (b >>> 2); b = a; a = temp;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e;
  };

  let totalBytes = 0;
  let carry = new Uint8Array(0);
  const reader = blob.stream().getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    totalBytes += value.length;
    let data = value;
    if (carry.length) {
      data = new Uint8Array(carry.length + value.length);
      data.set(carry);
      data.set(value, carry.length);
    }
    let at = 0;
    for (; at + BLOCK_BYTES <= data.length; at += BLOCK_BYTES) processBlock(data, at);
    carry = data.slice(at);
  }

  // Padding: 0x80, zeros, then the message length in bits as a 64-bit big-endian integer.
  const paddedLength = carry.length < 56 ? BLOCK_BYTES : 2 * BLOCK_BYTES;
  const padded = new Uint8Array(paddedLength);
  padded.set(carry);
  padded[carry.length] = 0x80;
  const view = new DataView(padded.buffer);
  const bitLength = totalBytes * 8;
  view.setUint32(paddedLength - 8, Math.floor(bitLength / 2 ** 32));
  view.setUint32(paddedLength - 4, bitLength >>> 0);
  for (let at = 0; at < paddedLength; at += BLOCK_BYTES) processBlock(padded, at);

  const digest = new DataView(new ArrayBuffer(20));
  H.forEach((word, i) => digest.setUint32(i * 4, word));
  return toHex(digest.buffer);
}

export async function sha1Hex(blob) {
  if (blob.size > WEB_CRYPTO_MAX_BYTES) return streamingSha1(blob);
  return toHex(await crypto.subtle.digest('SHA-1', await blob.arrayBuffer()));
}
