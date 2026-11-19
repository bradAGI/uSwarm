// An Electron window on the page of a node that a test started, for tests that drive the
// page of a node they configured themselves. Usage: electron page-window.js <url>
import { BrowserWindow, app } from 'electron';

app.whenReady().then(() => new BrowserWindow().loadURL(process.argv.at(-1)));
