// The node's settings, engines, updates and links handed to it from outside.
import * as client from '../../api/client.js';
import { receiveNodeState } from './node.js';

export async function saveSettings(patch) {
  receiveNodeState(await client.putSettings(patch));
}

export async function checkForUpdates() {
  receiveNodeState(await client.checkUpdates());
}

// These answer with what the caller needs, and leave the store as it is.
export {
  putSettings as writeSettings,
  fetchEngines as detectEngines,
  installManagedEngine,
  pickPath,
  installUpdate,
  deleteExternalLink as clearExternalLink,
} from '../../api/client.js';
