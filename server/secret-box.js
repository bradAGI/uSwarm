// Transparent OS-keychain secret sealing for local credentials (such as `engine_keys`).
// When running inside Electron with `safeStorage` available (macOS Keychain, Windows DPAPI,
// Linux Secret Service / KWallet), secrets are encrypted at rest as `enc:v1:<base64>`.
// Headless CLI runs and legacy plaintext files continue to work transparently.

export const ENC_PREFIX = 'enc:v1:';

export function createSecretBox(provider = null) {
  const available = () => {
    try {
      return Boolean(provider && typeof provider.isEncryptionAvailable === 'function' && provider.isEncryptionAvailable());
    } catch {
      return false;
    }
  };

  return {
    available,
    seal(value) {
      if (typeof value !== 'string' || value.length === 0 || value.startsWith(ENC_PREFIX)) return value;
      if (!available()) return value;
      const encrypted = provider.encryptString(value);
      return `${ENC_PREFIX}${Buffer.from(encrypted).toString('base64')}`;
    },
    unseal(value) {
      if (typeof value !== 'string' || !value.startsWith(ENC_PREFIX)) return value;
      if (!available()) {
        console.warn('[secret-box] stored secret is OS-keychain encrypted, but keychain decryption is unavailable in this environment');
        return '';
      }
      try {
        const buf = Buffer.from(value.slice(ENC_PREFIX.length), 'base64');
        return provider.decryptString(buf);
      } catch (err) {
        console.warn('[secret-box] failed to decrypt stored secret:', err.message);
        return '';
      }
    },
  };
}

export function sealMap(map, secretBox) {
  if (!map || typeof map !== 'object' || Array.isArray(map) || !secretBox?.available?.()) return map;
  const out = {};
  for (const [k, v] of Object.entries(map)) {
    out[k] = typeof v === 'string' ? secretBox.seal(v) : v;
  }
  return out;
}

export function unsealMap(map, secretBox) {
  if (!map || typeof map !== 'object' || Array.isArray(map)) return map;
  const box = secretBox ?? createSecretBox(null);
  const out = {};
  for (const [k, v] of Object.entries(map)) {
    const plain = typeof v === 'string' ? box.unseal(v) : v;
    if (plain !== '') out[k] = plain;
  }
  return out;
}
