// Colour for the command line, used only where it helps a person read: on a terminal, and never
// when NO_COLOR is set (https://no-color.org) or the output goes to a file or another program.

type Paint = (text: string) => string;

export interface TerminalStyle {
  enabled: boolean;
  bold: Paint;
  dim: Paint;
  accent: Paint;
  good: Paint;
  warn: Paint;
  bad: Paint;
}

const ansi = (open: number, close: number): Paint => text => `\u001b[${open}m${text}\u001b[${close}m`;
const plain: Paint = text => text;

export function terminalStyle({ isTTY = false, env = process.env }: { isTTY?: boolean; env?: Record<string, string | undefined> } = {}): TerminalStyle {
  const enabled = isTTY && !env.NO_COLOR && env.TERM !== 'dumb';
  if (!enabled) return { enabled, bold: plain, dim: plain, accent: plain, good: plain, warn: plain, bad: plain };
  return { enabled, bold: ansi(1, 22), dim: ansi(2, 22), accent: ansi(36, 39), good: ansi(32, 39), warn: ansi(33, 39), bad: ansi(31, 39) };
}

// Rows of cells as aligned columns, two spaces apart; the last column is not padded.
export function columns(rows: string[][], indent = ''): string {
  const widths = rows.reduce<number[]>((w, row) => row.map((cell, i) => Math.max(w[i] ?? 0, visibleLength(cell))), []);
  return rows.map(row => indent + row.map((cell, i) => (i === row.length - 1 ? cell : cell + ' '.repeat(widths[i] - visibleLength(cell)))).join('  ')).join('\n');
}

// eslint-disable-next-line no-control-regex
const visibleLength = (text: string) => text.replace(/\u001b\[\d+m/g, '').length;
