// Native folder and file picker, so owners never have to type a path. Uses Electron's native `dialog.showOpenDialog` when running in the desktop app, and falls back
// cleanly to the platform's own OS dialog (macOS Finder via osascript, Windows Explorer via
// PowerShell WinForms, Linux zenity/kdialog) when opened in a regular browser.
import { execFile } from 'node:child_process';
import { existsSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, extname } from 'node:path';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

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
    throw new Error('No native folder picker found (install zenity or kdialog, or use the µSwarm desktop app)');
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
