import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { basename } from 'node:path';

import { modelPieceLength } from '../lib/model-torrent.js';

// Offers a model file on disk to the swarm, read in place. Resolves to the
// catalog entry peers need to find and verify it; the id is the file's SHA-1,
// the same id a browser peer gives the file.
export async function seedModelFile(client, path, trackers) {
  const { size } = await stat(path);
  const hash = createHash('sha1');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  const name = basename(path);
  const torrent = await new Promise((resolve, reject) => {
    client.seed(path, { name, announce: trackers, pieceLength: modelPieceLength(size) }, resolve).once('error', reject);
  });
  return {
    model_id: hash.digest('hex'),
    name,
    size_bytes: size,
    source_url: null,
    can_infer: false,
    license: 'unknown',
    torrent_id: torrent.infoHash,
  };
}
