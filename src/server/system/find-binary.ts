// Where an installed program is: on PATH first, then in the folders its own installers use,
// for the engines the starter offers, the managed `llama-server` and llama.cpp's cluster programs.
import { access, constants, stat } from 'node:fs/promises';
import { delimiter, join } from 'node:path';

const locate = (location, { env, homeDir }) => location
  .replace(/^~/, homeDir)
  .replace(/%(\w+)%/g, (_, name) => env[name] ?? '');

async function isProgram(path) {
  try {
    await access(path, constants.X_OK);
    return (await stat(path)).isFile();
  } catch (e) {
    if (['ENOENT', 'ENOTDIR', 'EACCES', 'ELOOP', 'ENAMETOOLONG'].includes(e.code)) return false;
    throw e;
  }
}

// The path of an engine's program, or null: looked for on PATH first, then where the engine's
// own installers put it, since a service or a desktop app often runs with a short PATH.
export async function findBinary({ binary, locations }, { platform, env, homeDir }) {
  const file = platform === 'win32' ? `${binary}.exe` : binary;
  const directories = [
    ...(env.PATH ?? '').split(delimiter).filter(Boolean),
    ...(locations[platform] ?? []).map(location => locate(location, { env, homeDir })),
  ];
  for (const directory of directories) {
    const path = join(directory, file);
    if (await isProgram(path)) return path;
  }
  return null;
}
