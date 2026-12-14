// Local interface addresses a peer can dial for a direct tensor lane, and the host part of an address.

import { networkInterfaces } from 'node:os';

export function extractHost(address) {
  if (!address || typeof address !== 'string') return null;
  if (address.startsWith('[')) {
    const end = address.indexOf(']');
    return end > 1 ? address.slice(1, end) : null;
  }
  const colon = address.lastIndexOf(':');
  return colon > 0 ? address.slice(0, colon) : address;
}

// Local interface IPs a peer on the same LAN, VPC, or datacenter can dial directly over our
// cert-pinned, token-authenticated TLS 1.3 tensor lane (bypassing WAN NAT hairpin blocks).
export function localDirectHosts() {
  const lanV4 = [];
  const loopV4 = [];
  const otherV6 = [];
  const ifaces = networkInterfaces();
  for (const entries of Object.values(ifaces)) {
    if (!Array.isArray(entries)) continue;
    for (const e of entries) {
      const addr = e?.address;
      if (!addr) continue;
      if ((e.family as string | number) === 'IPv4' || (e.family as string | number) === 4) {
        if (addr.startsWith('169.254.')) continue;
        if (e.internal || addr.startsWith('127.')) loopV4.push(addr);
        else lanV4.push(addr);
      } else if ((e.family as string | number) === 'IPv6' || (e.family as string | number) === 6) {
        if (addr.toLowerCase().startsWith('fe80:')) continue;
        if (!e.internal && addr !== '::1') otherV6.push(addr);
      }
    }
  }
  return [...new Set([...lanV4, ...loopV4, ...otherV6])].slice(0, 8);
}
