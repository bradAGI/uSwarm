// What both sides of a cluster share: where llama.cpp's programs are found.
import { findBinary } from '../system/find-binary.ts';

export const LOOPBACK = '127.0.0.1';

// Where llama.cpp's installers and package managers put its programs, looked in after PATH.
const LOCATIONS: Partial<Record<NodeJS.Platform, string[]>> = { darwin: ['/opt/homebrew/bin', '/usr/local/bin'], linux: ['/usr/local/bin', '/usr/bin'] };

// Where to look: the platform, its environment (for PATH) and the home folder, as `findBinary` takes them.
export interface ProgramSearch {
  platform: NodeJS.Platform;
  env: NodeJS.ProcessEnv;
  homeDir: string;
}

// The path of the first of the programs `names` that is installed, or null.
export async function findProgram(names: readonly string[], where: ProgramSearch): Promise<string | null> {
  for (const binary of names) {
    const path = await findBinary({ binary, locations: LOCATIONS }, where);
    if (path) return path;
  }
  return null;
}
