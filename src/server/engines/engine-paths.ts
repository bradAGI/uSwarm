// Where on this machine lies a file an engine names. An engine in a container names its model
// files by paths inside the container (radiance's and vLLM's `root`, llama-server's `model_path`),
// and the owner maps each such folder to the folder on this machine it was mounted from (the
// `engine_paths` setting): `{ "<engine url>": { "/models": "/data/models/rad" } }`. Nothing outside
// a mapped folder is ever handed out, whatever the path or a link inside the folder says.
import { realpath } from 'node:fs/promises';
import { isAbsolute, join, normalize, posix, relative, sep } from 'node:path';
import { log } from '../core/logger.ts';

export const MAX_PATH_LENGTH = 4096;
// More folders than any engine mounts.
export const MAX_FOLDERS_PER_ENGINE = 8;

// One engine's entry of `engine_paths`: each folder the engine names, to the folder here it was mounted from.
export type EngineFolders = Record<string, string>;

const isMap = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === 'object' && !Array.isArray(value);
const isPlainPath = (value: unknown): value is string => typeof value === 'string' && value.length <= MAX_PATH_LENGTH && !value.includes('\0');
// An absolute folder written plainly: no `.` or `..`, no doubled or trailing separator, so that
// what the owner wrote is the folder read. Container paths use POSIX syntax even on Windows.
const isHostFolder = (value: unknown): value is string => isPlainPath(value) && isAbsolute(value)
  && normalize(value) === value && (value === sep || !value.endsWith(sep));
const isEngineFolder = (value: unknown): value is string => isPlainPath(value) && (
  (posix.isAbsolute(value) && posix.normalize(value) === value && (value === '/' || !value.endsWith('/')))
  || isHostFolder(value)
);

// Whether `value` is one engine's entry of `engine_paths`: its folders, each to a folder here.
export const isEngineFolders = (value: unknown): value is EngineFolders => isMap(value) && Object.keys(value).length <= MAX_FOLDERS_PER_ENGINE
  && Object.entries(value).every(([enginePath, hostPath]) => isEngineFolder(enginePath) && isHostFolder(hostPath));

const folderSep = (folder: string): string => (posix.isAbsolute(folder) ? '/' : sep);
const holds = (folder: string, path: string): boolean => {
  const s = folderSep(folder);
  return path === folder || path.startsWith(folder.endsWith(s) ? folder : `${folder}${s}`);
};
const isInside = (path: string, folder: string): boolean => {
  const rest = relative(folder, path);
  return rest === '' || (rest.split(sep)[0] !== '..' && !isAbsolute(rest));
};
const UNREADABLE_PATH_ERRORS = new Set(['ENOENT', 'ENOTDIR', 'EACCES', 'ELOOP', 'ENAMETOOLONG']);
const isUnreadable = (e: unknown): boolean => UNREADABLE_PATH_ERRORS.has((e as NodeJS.ErrnoException)?.code ?? '');
const refused = (path: string, folder: string, mapped: string): null => {
  log.warn(`[models] ${path} leads outside ${mapped}, the folder its engine's ${folder} is mapped to: not read`);
  return null;
};

// The file on this machine that the engine path `path` names, through the engine's `folders`
// (its entry of `engine_paths`), or null when there is none to read. When any folder is mapped
// for this engine, ONLY paths under a mapped folder are read (never falling through to arbitrary
// host paths even on loopback); the longest mapped folder that holds the path decides, and the
// file must really lie in that folder once links are followed. When no folders are mapped, a path
// is read as it is only from an engine on this machine (`local`).
export async function hostPathOf(path: unknown, folders: EngineFolders, local: boolean): Promise<string | null> {
  if (!isPlainPath(path)) return null;
  const entries = Object.keys(folders);
  if (entries.length === 0) return local && isAbsolute(path) ? path : null;
  if (!posix.isAbsolute(path) && !isAbsolute(path)) return null;
  const [folder] = entries.filter(enginePath => holds(enginePath, path)).sort((a, b) => b.length - a.length);
  if (folder === undefined) return null;
  const mapped = folders[folder];
  const lexical = join(mapped, ...path.slice(folder.length).split(folderSep(folder)));
  if (!isInside(lexical, mapped)) return refused(path, folder, mapped);
  let real: string;
  let realFolder: string;
  try {
    [real, realFolder] = await Promise.all([realpath(lexical), realpath(mapped)]);
  } catch (e) {
    if (isUnreadable(e)) return null;
    throw e;
  }
  return isInside(real, realFolder) ? real : refused(path, folder, mapped);
}

// Whether a resolved host file (such as a sibling shard of a split GGUF) is permitted under
// this engine's mapped `folders`, following symlinks.
export async function hostFileAllowed(hostPath: unknown, folders: EngineFolders, local = false): Promise<boolean> {
  if (!isPlainPath(hostPath) || !isAbsolute(hostPath)) return false;
  const mappedFolders = Object.values(folders);
  if (mappedFolders.length === 0) return Boolean(local);
  let real: string;
  try {
    real = await realpath(hostPath);
  } catch (e) {
    if (isUnreadable(e)) return false;
    throw e;
  }
  for (const mapped of mappedFolders) {
    try {
      const realFolder = await realpath(mapped);
      if (isInside(real, realFolder)) return true;
    } catch (e) {
      if (!isUnreadable(e)) throw e;
    }
  }
  return false;
}
