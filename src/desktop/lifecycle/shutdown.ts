// The one way out of the app. The connection library aborts the process if it is torn down while
// still running, so every exit (quitting, installing an update) closes the node first, and only
// then does `leave` end the app.

import { app, powerSaveBlocker } from 'electron';
import { log } from '../../server/core/logger.ts';

export class Shutdown {
  #node;
  #updates;
  #mainWindow;
  #appNapBlockerId;
  #closing = null;
  #nodeClosed = false;

  constructor({ node, updates, mainWindow, appNapBlockerId }) {
    this.#node = node;
    this.#updates = updates;
    this.#mainWindow = mainWindow;
    this.#appNapBlockerId = appNapBlockerId;
    // Quitting from anywhere (the menu, the system) is held until the node has closed.
    app.on('before-quit', event => {
      if (this.#nodeClosed) return;
      event.preventDefault();
      this.shutDown(() => this.#updates.installOnQuit().finally(() => app.quit()));
    });
  }

  // Closes the node, then calls `leave`. Further calls wait for the same close.
  shutDown(leave) {
    this.#mainWindow.allowClose();
    if (powerSaveBlocker.isStarted(this.#appNapBlockerId)) powerSaveBlocker.stop(this.#appNapBlockerId);
    this.#updates.stopSchedule();
    this.#closing ??= this.#node.close()
      .catch(e => log.error('[desktop] node close failed:', e))
      .finally(() => {
        this.#nodeClosed = true;
        leave();
      });
  }

  // Closes the node and restarts into the downloaded update.
  installUpdate() {
    this.shutDown(() => this.#updates.install());
  }
}
