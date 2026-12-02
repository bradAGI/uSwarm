// Where on this machine lies a file an engine names. An engine in a container names its model
// files by paths inside the container (radiance's and vLLM's `root`, llama-server's `model_path`),
// and the owner maps each such folder to the folder on this machine it was mounted from (the
// `engine_paths` setting): `{ "<engine url>": { "/models": "/data/models/rad" } }`. Nothing outside
// a mapped folder is ever handed out, whatever the path or a link inside the folder says.
import { realpath } from 'node:fs/promises';
import { isAbsolute, join, normalize, relative, sep } from 'node:path';

export const MAX_PATH_LENGTH = 4096;
// More folders than any engine mounts.
export const MAX_FOLDERS_PER_ENGINE = 8;

const isMap = value => value !== null && typeof value === 'object' && !Array.isArray(value);
// An absolute folder written plainly: no `.` or `..`, no doubled or trailing separator, so that
// what the owner wrote is the folder read.
const isFolder = value => typeof value === 'string' && value.length <= MAX_PATH_LENGTH && !value.includes('\0') && isAbsolute(value)
  && normalize(value) === value && (value === sep || !value.endsWith(sep));

// Whether `value` is one engine's entry of `engine_paths`: its folders, each to a folder here.
export const isEngineFolders = value => isMap(value) && Object.keys(value).length <= MAX_FOLDERS_PER_ENGINE
  && Object.entries(value).every(([enginePath, hostPath]) => isFolder(enginePath) && isFolder(hostPath));

const holds = (folder, path) => path === folder || path.startsWith(folder.endsWith('/') ? folder : `${folder}/`);
const isInside = (path, folder) => {
  const rest = relative(folder, path);
  return rest === '' || (rest.split(sep)[0] !== '..' && !isAbsolute(rest));
};
const refused = (path, folder, mapped) => {
  console.warn(`[models] ${path} leads outside ${mapped}, the folder its engine's ${folder} is mapped to: not read`);
  return null;
};

// The file on this machine that the engine path `path` names, through the engine's `folders`
// (its entry of `engine_paths`), or null when there is none to read. The longest mapped folder that
// holds the path decides, and the file must really lie in that folder once links are followed. A
// path no folder holds is read as it is only from an engine on this machine (`local`).
export async function hostPathOf(path, folders, local) {
  if (typeof path !== 'string' || path.includes('\0') || !isAbsolute(path)) return null;
  const [folder] = Object.keys(folders).filter(enginePath => holds(enginePath, path)).sort((a, b) => b.length - a.length);
  if (folder === undefined) return local ? path : null;
  const mapped = folders[folder];
  const lexical = join(mapped, ...path.slice(folder.length).split('/'));
  if (!isInside(lexical, mapped)) return refused(path, folder, mapped);
  let real;
  let realFolder;
  try {
    [real, realFolder] = await Promise.all([realpath(lexical), realpath(mapped)]);
  } catch (e) {
    if (e.code === 'ENOENT' || e.code === 'ENOTDIR') return null;
    throw e;
  }
  return isInside(real, realFolder) ? real : refused(path, folder, mapped);
}
