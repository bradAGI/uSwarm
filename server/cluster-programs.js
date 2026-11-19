// What both sides of a cluster share: where llama.cpp's programs are found, and how a
// request that cannot be carried out is reported.
import { findBinary } from './starter.js';

export const LOOPBACK = '127.0.0.1';

// Where llama.cpp's installers and package managers put its programs, looked in after PATH.
const LOCATIONS = { darwin: ['/opt/homebrew/bin', '/usr/local/bin'], linux: ['/usr/local/bin', '/usr/bin'] };

// A cluster request that cannot be carried out, with the HTTP status that says why.
export class ClusterError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// The path of the first of the programs `names` that is installed, or null.
export async function findProgram(names, where) {
  for (const binary of names) {
    const path = await findBinary({ binary, locations: LOCATIONS }, where);
    if (path) return path;
  }
  return null;
}
