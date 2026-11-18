// What every peer must agree on to land in the same swarm.

// All peers seed this identical one-file torrent, so they share one infohash.
export const BEACON_NAME = 'sidecar-beacon-v1.txt';
export const BEACON_CONTENT = 'Sidecar Discovery Beacon v1';

export const DEFAULT_TRACKERS = ['wss://tracker.webtorrent.dev', 'wss://tracker.openwebtorrent.com'];

export const ICE_SERVERS = [
  { urls: 'stun:stun.l.google.com:19302' },
  { urls: 'stun:stun1.l.google.com:19302' },
  { urls: 'stun:stun2.l.google.com:19302' },
  { urls: 'turn:openrelay.metered.ca:80', username: 'openrelayproject', credential: 'openrelayproject' },
  { urls: 'turn:openrelay.metered.ca:443', username: 'openrelayproject', credential: 'openrelayproject' },
  { urls: 'turn:openrelay.metered.ca:443?transport=tcp', username: 'openrelayproject', credential: 'openrelayproject' },
  { urls: 'turn:freestun.net:3478', username: 'free', credential: 'free' },
];
