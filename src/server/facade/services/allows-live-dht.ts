// Whether the BitTorrent index may ask the Mainline DHT live: it runs, the node is not in
// relay-only privacy mode, and the DHT has somewhere to start from.
export function allowsLiveDht(settings, torrentIndex) {
  return Boolean(torrentIndex)
    && !settings.get('privacy_relay_only')
    && (settings.get('dht_bootstrap')?.length ?? 0) > 0;
}
