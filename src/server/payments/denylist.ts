// The sanctions denylist: EVM addresses no payment is made to or taken from, from a bundled
// snapshot of the US Treasury's list, the owner's own file, and refreshes of the list.
import { readFile, rename, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { UswarmError } from '../core/uswarm-error.ts';

// The US Treasury's Specially Designated Nationals list. Sanctioned wallets appear in it as
//   <idType>Digital Currency Address - ETH</idType>
//   <idNumber>0x...</idNumber>
// with the currency ticker varying (ETH, USDC, USDT, ARB, BSC, ...).
export const OFAC_SDN_URL = 'https://www.treasury.gov/ofac/downloads/sdn.xml';

// EVM addresses taken from the list above when this file was last regenerated. It goes stale:
// `updateOfacList` writes a current copy into the data directory.
export const BUNDLED_SNAPSHOT = fileURLToPath(new URL('./ofac-snapshot.txt', import.meta.url));

const OFAC_ADDRESS = /<idType>Digital Currency Address - [^<]*<\/idType>\s*<idNumber>([^<]*)<\/idNumber>/g;
const EVM_ADDRESS = /^0x[0-9a-fA-F]{40}$/;

// One address is spelled many ways on an EVM chain (checksummed or not), so they are compared in lower case.
const normalize = address => (EVM_ADDRESS.test(address) ? address.toLowerCase() : address);

export class SanctionedAddressError extends UswarmError {
  static code = 'sanctioned_address' as const;

  declare address: string;
  constructor(address) {
    super(`${address} is on the sanctions denylist`);
    this.address = address;
  }
}

// Addresses the node will neither pay nor accept payment from.
//
// A denylist file is plain text with one address per line. Blank lines and lines that start
// with `#` are ignored. The owner keeps their own file in the data directory and may add any
// address to it.
export class Denylist {
  #addresses;

  constructor(addresses) {
    this.#addresses = new Set(addresses.map(normalize));
  }

  // Reads every file in `paths`; one that does not exist adds nothing.
  static async load(paths) {
    const addresses = [];
    for (const path of paths) {
      let text;
      try {
        text = await readFile(path, 'utf8');
      } catch (e) {
        if (e.code !== 'ENOENT') throw e;
        continue;
      }
      addresses.push(...text.split('\n').map(line => line.trim()).filter(line => line && !line.startsWith('#')));
    }
    return new Denylist(addresses);
  }

  get size() {
    return this.#addresses.size;
  }

  has(address) {
    return this.#addresses.has(normalize(address));
  }

  assertAllowed(address) {
    if (this.has(address)) throw new SanctionedAddressError(address);
  }
}

const SANCTIONS_FETCH_TIMEOUT_MS = 60_000;

// The EVM addresses in the text of an SDN list, in lower case and without duplicates.
function parseOfacAddresses(xml) {
  const addresses = new Set();
  for (const [, raw] of xml.matchAll(OFAC_ADDRESS)) {
    const address = raw.trim();
    if (EVM_ADDRESS.test(address)) addresses.add(address.toLowerCase());
  }
  return [...addresses].sort();
}

// Downloads the SDN list from `url` and writes its EVM addresses to `path` as a denylist file.
// Resolves to the number of addresses written.
export async function updateOfacList(path, url = OFAC_SDN_URL) {
  const response = await fetch(url, { signal: AbortSignal.timeout(SANCTIONS_FETCH_TIMEOUT_MS) });
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(`Could not fetch the sanctions list from ${url}: HTTP ${response.status}`);
  }
  const addresses = parseOfacAddresses(await response.text());
  // The real list has never been empty; nothing found means the format changed, and an
  // empty file would silently switch the check off.
  if (!addresses.length) throw new Error(`No digital currency addresses found in the sanctions list from ${url}`);
  const header = `# EVM addresses from the OFAC SDN list at ${url}, fetched ${new Date().toISOString()}`;
  // Through a rename, so a crash never leaves half a list.
  await writeFile(`${path}.tmp`, `${[header, ...addresses].join('\n')}\n`, { flush: true });
  await rename(`${path}.tmp`, path);
  return addresses.length;
}
