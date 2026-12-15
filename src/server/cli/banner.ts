// The project's name, drawn for the terminal: shown by `uswarm help` and when `uswarm start` runs
// on a terminal. The first letter is a µ, drawn with its descender.
import type { TerminalStyle } from './terminal-style.ts';

export const BANNER_ART: readonly string[] = [
  "        ____",
  "  _   _/ ___|_      ____ _ _ __ _ __ ___",
  " | | | \\___ \\ \\ /\\ / / _` | '__| '_ ` _ \\",
  " | |_| |___) \\ V  V / (_| | |  | | | | | |",
  " | ._,_|____/ \\_/\\_/ \\__,_|_|  |_| |_| |_|",
  " |_|",
];

export const TAGLINE = 'µSwarm · peer-to-peer open-weight AI, with OpenAI and Anthropic APIs on your machine';

export function banner(style: TerminalStyle, version: string): string {
  return [...BANNER_ART.map(line => style.accent(line)), '', `${style.bold(TAGLINE)}  ${style.dim(`v${version}`)}`].join('\n');
}
