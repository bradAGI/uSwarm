// The project's name, drawn for the terminal: shown by `uswarm help` and when `uswarm start` runs
// on a terminal. Each letter is a glyph in the style of figlet's "standard" font, six rows tall so
// the µ can hang its descender below the line; the letters are set one space apart.
import type { TerminalStyle } from './terminal-style.ts';

const GLYPHS: readonly (readonly string[])[] = [
  ['       ', ' _   _ ', '| | | |', '| |_| |', '| ._,_|', '|_|    '],
  [' ____  ', '/ ___| ', '\\___ \\ ', ' ___) |', '|____/ ', '       '],
  ['          ', '__      __', '\\ \\ /\\ / /', ' \\ V  V / ', '  \\_/\\_/  ', '          '],
  ['       ', '  __ _ ', ' / _` |', '| (_| |', ' \\__,_|', '       '],
  ['      ', ' _ __ ', '| \'__|', '| |   ', '|_|   ', '      '],
  ['           ', ' _ __ ___  ', '| \'_ ` _ \\ ', '| | | | | |', '|_| |_| |_|', '           '],
];

// The art, one string per row: µ S w a r m.
export const BANNER_ART: readonly string[] = GLYPHS[0].map((_, row) => GLYPHS.map(glyph => glyph[row]).join(' ').trimEnd());

const TAGLINE = 'µSwarm · peer-to-peer open-weight AI, with OpenAI and Anthropic APIs on your machine';

export function banner(style: TerminalStyle, version: string): string {
  return [...BANNER_ART.map(line => style.accent(line)), '', `${style.bold(TAGLINE)}  ${style.dim(`v${version}`)}`].join('\n');
}
