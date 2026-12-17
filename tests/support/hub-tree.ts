// What Hugging Face's tree API (`/api/models/<repo>/tree/<revision>`) lists for a repository's
// files: each with its git blob id, and a file kept in LFS (every `.safetensors`) with the SHA-256
// of its content. For test servers that stand in for the hub where shards are downloaded.
import { createHash } from 'node:crypto';

const bytesOf = (content: Buffer | string) => (Buffer.isBuffer(content) ? content : Buffer.from(content));

export const gitBlobId = (content: Buffer | string) => {
  const bytes = bytesOf(content);
  return createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex');
};

export function hubTree(files: Record<string, Buffer | string>) {
  return Object.entries(files).map(([path, content]) => {
    const bytes = bytesOf(content);
    return {
      type: 'file',
      path,
      oid: gitBlobId(bytes),
      size: bytes.length,
      ...(path.endsWith('.safetensors') ? { lfs: { oid: createHash('sha256').update(bytes).digest('hex'), size: bytes.length } } : {}),
    };
  });
}

// Whether `url` asks for the tree.
export const isTreeRequest = (url: string) => /\/api\/models\/[^/]+\/[^/]+\/tree\//.test(new URL(url, 'http://hub').pathname);
