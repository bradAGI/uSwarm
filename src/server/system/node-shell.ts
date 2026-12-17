// What a desktop app around the node offers it (src/desktop/system/shell-bridge.ts). A node
// run from the command line has none. The shell calls `NodeFacade.shellChanged()` when any of
// what it reports may have changed.
import type { SecretBox } from '../config/secret-box.ts';
import type { SharingHost } from '../network/sharing-gate.ts';

export interface PathPickRequest {
  kind: 'file' | 'directory';
  title: string;
  defaultPath: string | null;
  extensions: string[];
}

export interface PathPickResult {
  path: string | null;
  canceled: boolean;
}

export interface NodeShell extends SharingHost {
  // The app's version.
  version: string;
  // `{ status, version }` of the app's own updater, with `progress` while downloading.
  updates(): { status: string; version: string | null; progress?: number };
  // Keeps secrets such as engine keys with the operating system's own store.
  secretBox?: SecretBox;
  checkForUpdates?(): unknown;
  installUpdate?(): unknown;
  // Asks the owner for a file or folder in a native dialog.
  pickPath?(request: PathPickRequest): Promise<PathPickResult>;
  // Shows a file or folder in the system's file manager. The node hands it only a model's own
  // file or folder that it found itself, never a path a request named.
  revealPath?(path: string): void;
  // Registers the app to start at login; absent where that cannot be done.
  setLoginItem?(on: boolean): void;
}
