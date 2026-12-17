// Transparent OS-keychain secret sealing for local credentials (such as `engine_keys`).
// When running inside Electron with `safeStorage` available (macOS Keychain, Windows DPAPI,
// Linux Secret Service / KWallet), secrets are encrypted at rest as `enc:v1:<base64>`.
// Headless CLI runs and legacy plaintext files continue to work transparently.
import { log } from '../core/logger.ts';

export const ENC_PREFIX = 'enc:v1:';

// What Electron's `safeStorage` offers; a CLI node has none.
export interface SecretProvider {
  isEncryptionAvailable(): boolean;
  encryptString(plainText: string): Uint8Array;
  decryptString(encrypted: Buffer): string;
  getSelectedStorageBackend?(): string;
}

export interface SecretBox {
  available(): boolean;
  // A sealed secret, or the value as it is when it is not a secret to seal or nothing can seal it.
  seal<T>(value: T): T | string;
  // The plain secret; '' when it is sealed and cannot be opened here.
  unseal<T>(value: T): T | string;
}

export function createSecretBox(provider: SecretProvider | null = null): SecretBox {
  const available = (): boolean => {
    try {
      if (!provider || typeof provider.isEncryptionAvailable !== 'function' || !provider.isEncryptionAvailable()) {
        return false;
      }
      // On Linux with no keyring, Electron's safeStorage falls back to `basic_text`, which uses a
      // hard-coded key rather than a real keychain; refuse to claim encrypted storage for it.
      if (typeof provider.getSelectedStorageBackend === 'function' && provider.getSelectedStorageBackend() === 'basic_text') {
        return false;
      }
      return true;
    } catch {
      return false;
    }
  };

  return {
    available,
    seal(value) {
      if (typeof value !== 'string' || value.length === 0 || value.startsWith(ENC_PREFIX)) return value;
      if (!provider || !available()) return value;
      const encrypted = provider.encryptString(value);
      return `${ENC_PREFIX}${Buffer.from(encrypted).toString('base64')}`;
    },
    unseal(value) {
      if (typeof value !== 'string' || !value.startsWith(ENC_PREFIX)) return value;
      if (!provider || !available()) {
        log.warn('[secret-box] stored secret is OS-keychain encrypted, but keychain decryption is unavailable in this environment');
        return '';
      }
      try {
        const buf = Buffer.from(value.slice(ENC_PREFIX.length), 'base64');
        return provider.decryptString(buf);
      } catch (err) {
        log.warn('[secret-box] failed to decrypt stored secret:', (err as Error).message);
        return '';
      }
    },
  };
}

type SecretMap = Record<string, unknown>;
const isMap = (map: unknown): map is SecretMap => Boolean(map) && typeof map === 'object' && !Array.isArray(map);

// Every string of `map` sealed, when `secretBox` can seal; `map` as it is otherwise.
export function sealMap<T>(map: T, secretBox: SecretBox | null | undefined): T | SecretMap {
  if (!isMap(map) || !secretBox?.available?.()) return map;
  const out: SecretMap = {};
  for (const [k, v] of Object.entries(map)) {
    out[k] = typeof v === 'string' ? secretBox.seal(v) : v;
  }
  return out;
}

// Every string of `map` unsealed; entries whose OS-keychain ciphertext could not be opened are
// returned separately in `locked` so a subsequent save preserves them untouched instead of erasing them.
export function unsealMapPreserving(map: unknown, secretBox?: SecretBox | null): { plain: Record<string, string>; locked: Record<string, string> } {
  const plain: Record<string, string> = {};
  const locked: Record<string, string> = {};
  if (!isMap(map)) return { plain, locked };
  const box = secretBox ?? createSecretBox(null);
  for (const [k, v] of Object.entries(map)) {
    if (typeof v !== 'string') continue;
    const opened = box.unseal(v);
    if (opened !== '') {
      plain[k] = opened;
    } else if (v.startsWith(ENC_PREFIX)) {
      locked[k] = v;
    }
  }
  return { plain, locked };
}

// Every string of `map` unsealed; an entry that cannot be unsealed here is left out.
export function unsealMap<T>(map: T, secretBox?: SecretBox | null): T | SecretMap {
  if (!isMap(map)) return map;
  const box = secretBox ?? createSecretBox(null);
  const out: SecretMap = {};
  for (const [k, v] of Object.entries(map)) {
    const plain = typeof v === 'string' ? box.unseal(v) : v;
    if (plain !== '') out[k] = plain;
  }
  return out;
}
