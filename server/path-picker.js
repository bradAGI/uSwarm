// Native folder/file picker and fast local model scanner so users never have to type paths.
// Uses Electron's native `dialog.showOpenDialog` when running in the desktop app, and falls back
// cleanly to the platform's own OS dialog (macOS Finder via osascript, Windows Explorer via
// PowerShell WinForms, Linux zenity/kdialog) when opened in a regular browser.
import { execFile } from 'node:child_process';
import { existsSync, statSync } from 'node:fs';
import { readdir, readFile, realpath, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { basename, dirname, extname, join } from 'node:path';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const MAX_SCAN_DIRS = 400;
const MAX_RESULTS = 100;

function sanitizeTitle(title, fallback) {
  const s = typeof title === 'string' ? title.trim() : '';
  return s ? s.slice(0, 80) : fallback;
}

function sanitizeExtensions(extensions) {
  if (!Array.isArray(extensions)) return [];
  return extensions
    .map(ext => String(ext || '').trim().toLowerCase().replace(/^\./, ''))
    .filter(ext => /^[a-z0-9_-]{1,16}$/.test(ext));
}

function validDefaultPath(defaultPath) {
  if (typeof defaultPath !== 'string' || !defaultPath.trim()) return null;
  const trimmed = defaultPath.trim();
  try {
    if (!existsSync(trimmed)) {
      const parent = dirname(trimmed);
      return parent && parent !== trimmed && existsSync(parent) ? parent : null;
    }
    const st = statSync(trimmed);
    return st.isDirectory() ? trimmed : dirname(trimmed);
  } catch {
    return null;
  }
}

async function pickViaMacOs({ kind, title, defaultPath, extensions, exec }) {
  const isFile = kind === 'file';
  const script = isFile
    ? [
        'on run argv',
        '  set dlgTitle to item 1 of argv',
        '  set defPath to item 2 of argv',
        '  if defPath is not "" then',
        '    set chosen to choose file with prompt dlgTitle default location (POSIX file defPath)',
        '  else',
        '    set chosen to choose file with prompt dlgTitle',
        '  end if',
        '  return POSIX path of chosen',
        'end run',
      ].join('\n')
    : [
        'on run argv',
        '  set dlgTitle to item 1 of argv',
        '  set defPath to item 2 of argv',
        '  if defPath is not "" then',
        '    set chosen to choose folder with prompt dlgTitle default location (POSIX file defPath)',
        '  else',
        '    set chosen to choose folder with prompt dlgTitle',
        '  end if',
        '  return POSIX path of chosen',
        'end run',
      ].join('\n');
  try {
    const { stdout } = await exec('osascript', ['-e', script, '--', title, defaultPath || ''], { timeout: 300_000 });
    const picked = String(stdout || '').trim().replace(/\/+$/, '') || null;
    if (picked && isFile && extensions.length) {
      const ext = extname(picked).toLowerCase().replace(/^\./, '');
      if (ext && !extensions.includes(ext)) {
        // Still allow picking (user explicitly selected it) rather than surprising them.
      }
    }
    return { path: picked, canceled: !picked };
  } catch (err) {
    // AppleScript error -128 is User Canceled.
    const msg = String(err?.stderr || err?.message || '');
    if (msg.includes('-128') || /cancel/i.test(msg)) return { path: null, canceled: true };
    throw new Error(`Could not open macOS folder picker: ${msg.trim() || 'osascript failed'}`);
  }
}

async function pickViaWindows({ kind, title, defaultPath, extensions, exec }) {
  const isFile = kind === 'file';
  const filter = extensions.length
    ? `${extensions.map(e => `*.${e}`).join('; ')}|${extensions.map(e => `*.${e}`).join(';')}|All files (*.*)|*.*`
    : 'All files (*.*)|*.*';
  const ps = isFile
    ? [
        'Add-Type -AssemblyName System.Windows.Forms',
        '$d = New-Object System.Windows.Forms.OpenFileDialog',
        '$d.Title = $env:SIDECAR_PICK_TITLE',
        '$d.Filter = $env:SIDECAR_PICK_FILTER',
        'if ($env:SIDECAR_PICK_DEFAULT) { $d.InitialDirectory = $env:SIDECAR_PICK_DEFAULT }',
        'if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.FileName }',
      ].join('; ')
    : [
        'Add-Type -AssemblyName System.Windows.Forms',
        '$d = New-Object System.Windows.Forms.FolderBrowserDialog',
        '$d.Description = $env:SIDECAR_PICK_TITLE',
        '$d.UseDescriptionForTitle = $true',
        'if ($env:SIDECAR_PICK_DEFAULT) { $d.SelectedPath = $env:SIDECAR_PICK_DEFAULT }',
        'if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }',
      ].join('; ');
  const env = {
    ...process.env,
    SIDECAR_PICK_TITLE: title,
    SIDECAR_PICK_DEFAULT: defaultPath || '',
    SIDECAR_PICK_FILTER: filter,
  };
  const { stdout } = await exec('powershell.exe', ['-NoProfile', '-NonInteractive', '-STA', '-Command', ps], {
    env,
    timeout: 300_000,
  });
  const picked = String(stdout || '').trim() || null;
  return { path: picked, canceled: !picked };
}

async function pickViaLinux({ kind, title, defaultPath, extensions, exec }) {
  const isFile = kind === 'file';
  const zenityArgs = ['--file-selection', `--title=${title}`];
  if (!isFile) zenityArgs.push('--directory');
  if (defaultPath) zenityArgs.push(`--filename=${defaultPath.endsWith('/') ? defaultPath : `${defaultPath}/`}`);
  if (isFile && extensions.length) {
    zenityArgs.push(`--file-filter=${extensions.map(e => `*.${e}`).join(' ')}`);
  }
  try {
    const { stdout } = await exec('zenity', zenityArgs, { timeout: 300_000 });
    const picked = String(stdout || '').trim() || null;
    return { path: picked, canceled: !picked };
  } catch (err) {
    if (err?.code === 1) return { path: null, canceled: true };
    if (err?.code !== 'ENOENT') throw new Error(`Could not open folder picker: ${err.message}`);
  }
  const kdialogArgs = isFile
    ? ['--getopenfilename', defaultPath || homedir(), extensions.length ? extensions.map(e => `*.${e}`).join(' ') : '*']
    : ['--getexistingdirectory', defaultPath || homedir()];
  try {
    const { stdout } = await exec('kdialog', ['--title', title, ...kdialogArgs], { timeout: 300_000 });
    const picked = String(stdout || '').trim() || null;
    return { path: picked, canceled: !picked };
  } catch (err) {
    if (err?.code === 1) return { path: null, canceled: true };
    throw new Error('No native folder picker found (install zenity or kdialog, or use the Sidecar desktop app)');
  }
}

export async function pickNativePath({
  shell = null,
  kind = 'directory',
  title = '',
  defaultPath = '',
  extensions = [],
  platform = process.platform,
  exec = execFileAsync,
} = {}) {
  const normalizedKind = kind === 'file' ? 'file' : 'directory';
  const cleanTitle = sanitizeTitle(title, normalizedKind === 'file' ? 'Choose a file' : 'Choose a folder');
  const cleanDefault = validDefaultPath(defaultPath);
  const cleanExt = sanitizeExtensions(extensions);

  if (typeof shell?.pickPath === 'function') {
    const res = await shell.pickPath({
      kind: normalizedKind,
      title: cleanTitle,
      defaultPath: cleanDefault,
      extensions: cleanExt,
    });
    const picked = typeof res?.path === 'string' && res.path.trim() ? res.path.trim() : null;
    return { path: picked, canceled: !picked };
  }

  if (platform === 'darwin') {
    return pickViaMacOs({ kind: normalizedKind, title: cleanTitle, defaultPath: cleanDefault, extensions: cleanExt, exec });
  }
  if (platform === 'win32') {
    return pickViaWindows({ kind: normalizedKind, title: cleanTitle, defaultPath: cleanDefault, extensions: cleanExt, exec });
  }
  return pickViaLinux({ kind: normalizedKind, title: cleanTitle, defaultPath: cleanDefault, extensions: cleanExt, exec });
}

function defaultHfHubCache() {
  if (process.env.HF_HUB_CACHE) return process.env.HF_HUB_CACHE;
  if (process.env.HF_HOME) return join(process.env.HF_HOME, 'hub');
  return join(homedir(), '.cache', 'huggingface', 'hub');
}

function repoFromSnapshotPath(dirPath) {
  const parts = dirPath.split(/[\\/]/);
  const snapIdx = parts.lastIndexOf('snapshots');
  if (snapIdx >= 1 && snapIdx + 1 < parts.length && parts[snapIdx - 1].startsWith('models--')) {
    return {
      repo: parts[snapIdx - 1].slice('models--'.length).replace(/--/g, '/'),
      revision: parts[snapIdx + 1],
    };
  }
  return { repo: null, revision: null };
}

async function inspectSnapshotDir(dirPath, entries) {
  const names = new Set(entries.map(e => e.name));
  if (!names.has('config.json')) return null;
  const hasSafetensors =
    names.has('model.safetensors.index.json') ||
    entries.some(e => (e.isFile() || e.isSymbolicLink()) && e.name.endsWith('.safetensors'));
  if (!hasSafetensors) return null;

  let rawConfig;
  try {
    rawConfig = JSON.parse(await readFile(join(dirPath, 'config.json'), 'utf8'));
  } catch {
    return null;
  }
  const cfg = rawConfig?.text_config && typeof rawConfig.text_config === 'object' ? rawConfig.text_config : rawConfig;
  const layers = Number(cfg?.num_hidden_layers);
  if (!Number.isInteger(layers) || layers < 1) return null;

  let sizeBytes = 0;
  if (names.has('model.safetensors.index.json')) {
    try {
      const idx = JSON.parse(await readFile(join(dirPath, 'model.safetensors.index.json'), 'utf8'));
      if (Number(idx?.metadata?.total_size) > 0) sizeBytes = Number(idx.metadata.total_size);
    } catch {}
  }
  if (!sizeBytes) {
    for (const e of entries) {
      if (e.name.endsWith('.safetensors')) {
        try {
          sizeBytes += (await stat(join(dirPath, e.name))).size;
        } catch {}
      }
    }
  }

  let resolved = dirPath;
  try {
    resolved = await realpath(dirPath);
  } catch {}
  const { repo, revision } = repoFromSnapshotPath(dirPath);
  const resolvedMeta = repo ? { repo, revision } : repoFromSnapshotPath(resolved);
  const finalRepo = resolvedMeta.repo || null;
  const label = finalRepo || basename(dirPath);
  return {
    path: dirPath,
    label,
    repo: finalRepo,
    revision: resolvedMeta.revision || null,
    layers,
    size_bytes: sizeBytes,
    format: 'safetensors',
  };
}

// Fast bounded scan for local `.safetensors` model snapshots and `.gguf` files across the Hugging Face
// cache, Sidecar's downloaded models directory, and common local model directories.
export async function discoverLocalModels({
  modelsDir = null,
  hfCacheDir = defaultHfHubCache(),
  extraRoots = [],
} = {}) {
  const snapshots = [];
  const ggufs = [];
  const seenSnapshots = new Set();
  const seenGgufs = new Set();

  const home = homedir();
  const candidateRoots = [
    ...(hfCacheDir ? [{ dir: hfCacheDir, maxDepth: 3 }] : []),
    ...(modelsDir ? [{ dir: modelsDir, maxDepth: 3 }] : []),
    { dir: join(home, '.lmstudio', 'models'), maxDepth: 3 },
    { dir: join(home, '.cache', 'lm-studio', 'models'), maxDepth: 3 },
    ...extraRoots.filter(Boolean).map(dir => ({ dir, maxDepth: 3 })),
  ];

  let visitedDirs = 0;
  const seenDirs = new Set();

  async function walk(dirPath, depth, maxDepth) {
    if (visitedDirs >= MAX_SCAN_DIRS) return;
    if (snapshots.length >= MAX_RESULTS && ggufs.length >= MAX_RESULTS) return;
    let real;
    try {
      real = await realpath(dirPath);
    } catch {
      return;
    }
    if (seenDirs.has(real)) return;
    seenDirs.add(real);
    visitedDirs++;

    let entries;
    try {
      entries = await readdir(dirPath, { withFileTypes: true });
    } catch {
      return;
    }

    const snap = await inspectSnapshotDir(dirPath, entries);
    if (snap && !seenSnapshots.has(real)) {
      seenSnapshots.add(real);
      snapshots.push(snap);
      return; // Don't recurse inside a model snapshot directory.
    }

    for (const entry of entries) {
      if (entry.name.startsWith('.') || entry.name === 'blobs' || entry.name === 'refs' || entry.name === '.locks') {
        continue;
      }
      const full = join(dirPath, entry.name);
      if (entry.name.toLowerCase().endsWith('.gguf') && ggufs.length < MAX_RESULTS) {
        try {
          const st = await stat(full);
          if (st.isFile() && st.size > 0) {
            const realFile = await realpath(full).catch(() => full);
            if (!seenGgufs.has(realFile)) {
              seenGgufs.add(realFile);
              ggufs.push({
                path: full,
                label: entry.name,
                size_bytes: st.size,
                format: 'gguf',
              });
            }
          }
        } catch {}
      } else if (depth < maxDepth && entry.isDirectory()) {
        await walk(full, depth + 1, maxDepth);
      }
    }
  }

  for (const root of candidateRoots) {
    if (!root.dir || !existsSync(root.dir)) continue;
    await walk(root.dir, 0, root.maxDepth);
  }

  // Sort snapshots largest-first (main pooled models at top), GGUFs by name.
  snapshots.sort((a, b) => (b.size_bytes - a.size_bytes) || a.label.localeCompare(b.label));
  ggufs.sort((a, b) => a.label.localeCompare(b.label));
  return { snapshots, ggufs };
}
