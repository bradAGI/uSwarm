// Whether an address is this machine's alone. The control listener, the swarm's address filter
// and the release downloads all ask this one function, because they guard access: a looser
// copy anywhere is a way in.

// `address` may be a peer's socket address, an interface to listen on, or a URL's hostname:
// `localhost`, 127.0.0.0/8, `::1` in any spelling, an IPv4-mapped `::ffff:127.x.y.z` (or the
// `::ffff:7fxx:xxxx` a URL writes it as), each optionally in brackets. Nothing else counts:
// not `0.0.0.0` or `::`, which mean every interface, nor a name that merely starts with `127.`.
export function isLoopbackAddress(address: string | null | undefined): boolean {
  if (typeof address !== 'string' || !address) return false;
  let bare = address.toLowerCase();
  if (bare.startsWith('[') && bare.endsWith(']')) bare = bare.slice(1, -1);
  if (bare === 'localhost' || bare === '::1' || /^(?:0{1,4}:){7}0{0,3}1$/.test(bare)) return true;
  const mapped = /^(?:::|(?:0{1,4}:){5})ffff:(.+)$/.exec(bare)?.[1];
  const ipv4 = mapped ?? bare;
  if (isLoopbackIpv4(ipv4)) return true;
  // A URL writes ::ffff:127.0.0.1 as ::ffff:7f00:1.
  return mapped !== undefined && /^7f[0-9a-f]{2}:[0-9a-f]{1,4}$/.test(mapped);
}

function isLoopbackIpv4(address: string): boolean {
  const octets = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(address);
  return Boolean(octets) && octets[1] === '127' && octets.slice(2).every(octet => Number(octet) <= 255);
}
