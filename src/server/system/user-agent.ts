// How this node names itself to the servers it fetches from (Hugging Face, GitHub releases, the
// uv and llama.cpp downloads): the product and the version in package.json, nothing about the owner.
import { readFileSync } from 'node:fs';

const { version } = JSON.parse(readFileSync(new URL('../../../package.json', import.meta.url), 'utf8'));

export const USER_AGENT = `uSwarm/${version}`;
