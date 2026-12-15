// How this node names itself to the servers it fetches from (Hugging Face, GitHub releases, the
// uv and llama.cpp downloads): the product and its version, nothing about the owner.
import { APP_VERSION } from './app-version.ts';

export const USER_AGENT = `uSwarm/${APP_VERSION}`;
