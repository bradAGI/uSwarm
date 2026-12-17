// Desktop app settings and updates. Only the desktop app can do these, so a node run on its own shows none of them.
import { receiveNodeState } from '../../store/actions/node.ts';
import { checkForUpdates, installUpdate, writeSettings } from '../../store/actions/settings.ts';
import { getState } from '../../store/store.ts';
import { $ } from '../../components/dom.ts';
import { switchView } from '../shell/sidebar.ts';
import { showSettingsSection, showSettingsStatus } from './settings-form.ts';

// Only the desktop app can do these, so a node run on its own shows none of them.
// Each takes effect as soon as it is changed.
const DESKTOP_TOGGLES = ['share_when_idle', 'share_on_ac_only', 'auto_update', 'start_at_login', 'desktop_notifications'];
const UPDATE_NOTES = {
  disabled: () => 'Updates are off when run from source.',
  idle: () => 'Up to date.',
  checking: () => 'Checking GitHub Releases for updates…',
  downloading: (version, progress) => `Downloading version ${version}${typeof progress === 'number' ? ` (${progress}%)` : ''}…`,
  ready: version => `Version ${version} is verified and ready — restart now to update, or it will install automatically when you quit.`,
  failed: () => 'The last update check failed. Try again in a moment.',
};

// Fields whose change is on its way to the node. A state pushed meanwhile still holds the
// old value and must not put it back over what the owner just chose.
const savingDesktop = new Set();
let dismissedUpdateBanner = null;

async function triggerCheckUpdates() {
  const btn = $<HTMLButtonElement>('update-check-btn');
  if (btn) btn.disabled = true;
  try {
    await checkForUpdates();
  } catch (err) {
    showSettingsStatus(err.message, 'err');
  } finally {
    renderDesktopSettings();
  }
}

export async function triggerInstallUpdate() {
  const controls = [$<HTMLButtonElement>('update-install-btn'), $<HTMLButtonElement>('update-banner-install'), $<HTMLButtonElement>('toolbar-update'), $<HTMLButtonElement>('update-status')];
  for (const el of controls) if (el) el.disabled = true;
  try {
    await installUpdate();
  } catch (err) {
    for (const el of controls) if (el) el.disabled = false;
    showSettingsStatus(err.message, 'err');
  }
}

export function renderDesktopSettings() {
  for (const group of document.querySelectorAll<HTMLElement>('.shell-only')) group.hidden = !getState().node.shell;
  const pill = $<HTMLButtonElement>('update-status');
  const banner = $('update-banner');
  const toolbarBtn = $<HTMLButtonElement>('toolbar-update');
  if (!getState().node.shell) {
    pill.hidden = true;
    banner.hidden = true;
    toolbarBtn.hidden = true;
    return;
  }
  for (const key of DESKTOP_TOGGLES) if (!savingDesktop.has(`d-${key}`)) $<HTMLInputElement>(`d-${key}`).checked = getState().node.settings[key];
  $('d-start_at_login').closest<HTMLElement>('.setting-row').hidden = !getState().node.shell.can_start_at_login;
  // A pushed state must not overwrite a number that is being typed.
  if (document.activeElement !== $('d-idle_minutes')) $<HTMLInputElement>('d-idle_minutes').value = getState().node.settings.idle_minutes;
  if (getState().node.shell?.version) $('welcome-version').textContent = `Version ${getState().node.shell.version}`;
  const { status, version, progress } = getState().node.shell.updates;
  $('app-version').textContent = [`Version ${getState().node.shell.version}.`, UPDATE_NOTES[status]?.(version, progress) ?? ''].filter(Boolean).join(' ');
  const checkBtn = $<HTMLButtonElement>('update-check-btn');
  const installBtn = $<HTMLButtonElement>('update-install-btn');
  checkBtn.hidden = status === 'ready';
  checkBtn.disabled = !['idle', 'failed'].includes(status);
  checkBtn.textContent = status === 'checking' ? 'Checking…'
    : status === 'downloading' ? `Downloading${typeof progress === 'number' ? ` ${progress}%` : '…'}`
      : status === 'failed' ? 'Try update check again'
        : 'Check for updates';
  installBtn.hidden = status !== 'ready';
  installBtn.disabled = false;
  installBtn.textContent = version ? `Restart to update to v${version}` : 'Restart to update';

  if (status === 'downloading') {
    pill.hidden = false;
    pill.disabled = false;
    pill.dataset.state = 'downloading';
    pill.textContent = `Downloading update v${version}${typeof progress === 'number' ? ` · ${progress}%` : ''}`;
    pill.dataset.tip = 'Downloading verified update from GitHub Releases. Click to view in Settings.';
    toolbarBtn.hidden = false;
    toolbarBtn.disabled = false;
    toolbarBtn.className = 'btn';
    toolbarBtn.dataset.state = 'downloading';
    toolbarBtn.textContent = `Updating v${version}${typeof progress === 'number' ? ` · ${progress}%` : ''}`;
    toolbarBtn.dataset.tip = 'Downloading verified update in the background. Click to view details.';
    banner.hidden = true;
  } else if (status === 'ready') {
    const verTag = version ? `v${String(version).replace(/^v/i, '')}` : '';
    pill.hidden = false;
    pill.disabled = false;
    pill.dataset.state = 'ready';
    pill.textContent = `Update ready: ${verTag}`;
    pill.dataset.tip = `µSwarm ${verTag} is verified and ready. Click to restart and install.`;
    toolbarBtn.hidden = false;
    toolbarBtn.disabled = false;
    toolbarBtn.className = 'btn btn-primary';
    toolbarBtn.dataset.state = 'ready';
    toolbarBtn.textContent = `Update to ${verTag}`;
    toolbarBtn.dataset.tip = `Restart µSwarm now to install verified release ${verTag}.`;
    $('update-banner-title').textContent = `µSwarm ${verTag} is ready to install`;
    $<HTMLButtonElement>('update-banner-install').disabled = false;
    $<HTMLAnchorElement>('update-banner-notes').href = verTag
      ? `https://github.com/bradAGI/uswarm/releases/tag/${encodeURIComponent(verTag)}`
      : 'https://github.com/bradAGI/uswarm/releases/latest';
    banner.hidden = dismissedUpdateBanner === (version ?? '__dismissed__');
  } else {
    pill.hidden = true;
    delete pill.dataset.state;
    toolbarBtn.hidden = true;
    delete toolbarBtn.dataset.state;
    banner.hidden = true;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountDesktop() {
  $('update-check-btn').addEventListener('click', triggerCheckUpdates);
  $('update-install-btn').addEventListener('click', triggerInstallUpdate);
  $('update-banner-install').addEventListener('click', triggerInstallUpdate);
  $('update-banner-later').addEventListener('click', () => {
    dismissedUpdateBanner = getState().node?.shell?.updates?.version ?? '__dismissed__';
    renderDesktopSettings();
  });
  $('toolbar-update').addEventListener('click', async () => {
    const upd = getState().node?.shell?.updates;
    if (!upd) return;
    if (upd.status === 'ready') {
      await triggerInstallUpdate();
      return;
    }
    switchView('settings');
    showSettingsSection('general');
  });

  $('settings-form').addEventListener('change', async e => {
    const field = e.target as HTMLInputElement;
    if (!field.id.startsWith('d-')) return;
    const value = field.type === 'checkbox' ? field.checked : field.valueAsNumber;
    savingDesktop.add(field.id);
    try {
      const saved = await writeSettings({ [field.id.slice('d-'.length)]: value });
      savingDesktop.delete(field.id);
      receiveNodeState(saved);
      showSettingsStatus('Settings saved', 'ok');
    } catch (err) {
      savingDesktop.delete(field.id);
      // Blurred first, so that a refused number is replaced by the stored one.
      field.blur();
      renderDesktopSettings();
      showSettingsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
    }
  });
}
