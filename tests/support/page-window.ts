// An Electron window on the page of a node that a test started, for tests that drive the
// page of a node they configured themselves. Usage: electron page-window.ts <url>
// It opens behind the owner's work without taking the focus, and keeps out of the Dock.
import { BrowserWindow, app } from 'electron';

app.whenReady().then(() => {
  if (process.platform === 'darwin') app.setActivationPolicy('accessory');
  const window = new BrowserWindow({ show: false });
  window.loadURL(process.argv.at(-1));
  window.showInactive();
});
