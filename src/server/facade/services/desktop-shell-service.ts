// What the desktop app around a node offers it (`NodeShell`): the updater, the native file
// picker, and word that the machine changed.
import { pickNativePath } from '../../system/pick-native-path.ts';
import { FeatureUnavailableError } from '../feature-unavailable-error.ts';

// What the desktop app around this node offers (`shell`, null for a node on its own): telling
// the node that the machine or the updater changed, the updater itself, and the native file
// picker. `state` is the node's own; `changed` tells the page.
export class DesktopShellService {
  #shell;
  #sharing;
  #state;
  #changed;
  #picked = new Set<string>();

  constructor({ shell, sharing, state, changed }) {
    this.#shell = shell;
    this.#sharing = sharing;
    this.#state = state;
    this.#changed = changed;
  }

  // The desktop app calls this when what it reports about the machine or its updater has changed.
  shellChanged() {
    this.#sharing.refresh();
    this.#changed();
  }

  // Triggers a desktop app update check from the UI or local API.
  checkForUpdates() {
    if (!this.#shell?.checkForUpdates || this.#shell.updates().status === 'disabled') {
      throw new FeatureUnavailableError('Auto-updates are only available in the packaged desktop app');
    }
    this.#shell.checkForUpdates();
    return this.#state();
  }

  // Restarts the desktop app to apply a verified, downloaded update.
  installUpdate() {
    if (!this.#shell?.installUpdate) {
      throw new FeatureUnavailableError('Auto-updates are only available in the packaged desktop app');
    }
    if (this.#shell.updates().status !== 'ready') {
      throw new FeatureUnavailableError('No downloaded update is ready to install');
    }
    this.#shell.installUpdate();
    return { ok: true };
  }

  async pickPath({ kind = 'directory', title = '', defaultPath = '', extensions = [] } = {}) {
    const picked = await pickNativePath({ shell: this.#shell, kind, title, defaultPath, extensions });
    if (picked?.path) this.#picked.add(picked.path);
    return picked;
  }

  // Whether the owner chose `path` in the native picker during this run: what a program the node
  // runs may be set to over the API (`SettingsService.assertOwnerMaySet`).
  wasPicked(path: string) {
    return this.#picked.has(path);
  }
}
