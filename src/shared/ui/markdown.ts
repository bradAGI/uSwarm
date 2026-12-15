// Markdown for a model's reply, as HTML that is safe to insert whatever the reply says.
// Every character of the reply reaches the output through `esc`, and the only markup is the
// fixed set of tags written in this file, so a reply cannot add an element or an attribute.
// Links are kept only when they are absolute http or https URLs; images are never loaded.
import { esc } from './escape-html.ts';

// Quotes, lists and emphasis nested deeper than this are shown as plain text, which keeps a
// hostile reply from overflowing the stack.
const MAX_DEPTH = 6;
const MAX_LANGUAGE_LENGTH = 24;

const FENCE = /^( {0,3})(`{3,}|~{3,})[ \t]*([^\s`]*)/;
const HEADING = /^ {0,3}(#{1,6})(?:[ \t]+|$)(.*)$/;
const RULE = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const QUOTE = /^ {0,3}>[ \t]?/;
const ITEM = /^( *)(?:[-+*]|(\d{1,9})[.)])(?:[ \t]+|$)/;
const TABLE_RULE = /^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/;
const ALIGNMENTS: [RegExp, string][] = [[/^:-+:$/, ' class="md-center"'], [/^-+:$/, ' class="md-right"']];

const isBlank = line => line.trim() === '';
const indentOf = line => line.length - line.trimStart().length;

// An absolute http or https address in the form the browser will follow, or null.
function httpUrl(raw) {
  if (!URL.canParse(raw)) return null;
  const url = new URL(raw);
  return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : null;
}

const anchor = (href, label) => `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${label}</a>`;

// ============================================================
// Inline text
// ============================================================
const SPECIAL = /[\\`*_~[<\n]|https?:\/\//g;
const ESCAPABLE = /[!-/:-@[-`{-~]/;
const WORD = /[\p{L}\p{N}]/u;
const INLINE_LINK = /\([ \t]*<?([^\s<>()]*(?:\([^\s<>()]*\)[^\s<>()]*)*)>?(?:[ \t]+(?:"[^"]*"|'[^']*'))?[ \t]*\)/y;
const ANGLE_LINK = /<(https?:\/\/[^\s<>]+)>/y;
const BARE_LINK = /https?:\/\/[^\s<>]*/y;
const EMPHASIS_TAGS = { '*': 'em', _: 'em', '**': 'strong', __: 'strong', '~~': 'del' };

const runLength = (text, at) => {
  let end = at;
  while (text[end] === text[at]) end++;
  return end - at;
};

// Each of these reads one construct that starts at `at` and returns { html, end }, or null
// when the text there is not that construct and is to be shown as it is written.
function codeSpan(text, at, context) {
  const length = runLength(text, at);
  const fence = '`'.repeat(length);
  if (context.absent.has(fence)) return null;
  for (let close = text.indexOf(fence, at + length); close !== -1; close = text.indexOf(fence, close)) {
    const closing = runLength(text, close);
    if (closing === length) {
      const code = text.slice(at + length, close).replace(/\n/g, ' ');
      const padded = code.startsWith(' ') && code.endsWith(' ') && code.trim() !== '';
      return { html: `<code>${esc(padded ? code.slice(1, -1) : code)}</code>`, end: close + length };
    }
    close += closing;
  }
  context.absent.add(fence);
  return null;
}

function emphasis(text, at, context) {
  const mark = text[at];
  const run = runLength(text, at);
  const delimiter = mark.repeat(Math.min(run, 2));
  const tag = EMPHASIS_TAGS[delimiter];
  const opens = tag && /\S/.test(text[at + delimiter.length] ?? ' ') && !(mark === '_' && WORD.test(text[at - 1] ?? ' '));
  if (!opens || context.absent.has(delimiter)) return null;
  for (let found = text.indexOf(delimiter, at + delimiter.length + 1); found !== -1;) {
    const closing = runLength(text, found);
    // A longer run closes with its last marks, so `***both***` nests cleanly.
    const close = found + closing - delimiter.length;
    const fits = closing >= delimiter.length && (delimiter.length === 2 || closing === 1);
    if (fits && /\S/.test(text[found - 1]) && !(mark === '_' && WORD.test(text[close + delimiter.length] ?? ' '))) {
      const inner = inline(text.slice(at + delimiter.length, close), { ...context, depth: context.depth + 1 });
      return { html: `<${tag}>${inner}</${tag}>`, end: close + delimiter.length };
    }
    found = text.indexOf(delimiter, found + closing);
  }
  // Whether a closing mark fits depends only on where it stands, so none later means none at all.
  context.absent.add(delimiter);
  return null;
}

function link(text, at, context) {
  if (context.inLink || context.absent.has(']')) return null;
  const close = text.indexOf(']', at + 1);
  if (close === -1) {
    context.absent.add(']');
    return null;
  }
  INLINE_LINK.lastIndex = close + 1;
  const target = INLINE_LINK.exec(text);
  const href = target && httpUrl(target[1]);
  if (!href) return null;
  const label = inline(text.slice(at + 1, close), { ...context, depth: context.depth + 1, inLink: true });
  return { html: anchor(href, label), end: INLINE_LINK.lastIndex };
}

function angleLink(text, at, context) {
  ANGLE_LINK.lastIndex = at;
  const match = !context.inLink && ANGLE_LINK.exec(text);
  const href = match && httpUrl(match[1]);
  return href ? { html: anchor(href, esc(match[1])), end: ANGLE_LINK.lastIndex } : null;
}

function bareLink(text, at, context) {
  BARE_LINK.lastIndex = at;
  if (context.inLink || WORD.test(text[at - 1] ?? ' ')) return null;
  // Punctuation that ends the sentence, or closes a bracket opened before the address, is not part of it.
  let address = BARE_LINK.exec(text)[0].replace(/[.,;:!?'"*_~\]]+$/, '');
  while (address.endsWith(')') && address.split(')').length > address.split('(').length) address = address.slice(0, -1);
  const href = httpUrl(address);
  return href ? { html: anchor(href, esc(address)), end: at + address.length } : null;
}

function escaped(text, at) {
  const next = text[at + 1] ?? '';
  return ESCAPABLE.test(next) ? { html: esc(next), end: at + 2 } : null;
}

const SPANS = {
  '\n': (text, at) => ({ html: '<br>', end: at + 1 }),
  '\\': escaped,
  '`': codeSpan,
  '*': emphasis,
  _: emphasis,
  '~': emphasis,
  '[': link,
  '<': angleLink,
  h: bareLink,
};

function inline(text, context = { depth: 0, inLink: false }) {
  if (context.depth >= MAX_DEPTH) return esc(text);
  // Marks already known to have no closing partner in this text, so each is searched for once.
  const scan = { ...context, absent: new Set() };
  let html = '';
  let at = 0;
  while (at < text.length) {
    SPECIAL.lastIndex = at;
    const special = SPECIAL.exec(text);
    if (!special) break;
    html += esc(text.slice(at, special.index));
    at = special.index;
    const span = SPANS[text[at]](text, at, scan);
    // A mark that opens nothing is shown whole, so its run is not read again one character at a time.
    const literalEnd = at + ('`*_~'.includes(text[at]) ? runLength(text, at) : 1);
    html += span ? span.html : esc(text.slice(at, literalEnd));
    at = span ? span.end : literalEnd;
  }
  return html + esc(text.slice(at));
}

// ============================================================
// Blocks
// ============================================================
// A fence left open, as it is while a reply is still arriving, runs to the end of the text.
function codeBlock(lines, start) {
  const [, indent, fence, language] = FENCE.exec(lines[start]);
  const closes = new RegExp(`^ {0,3}${fence[0]}{${fence.length},}[ \\t]*$`);
  let end = start + 1;
  while (end < lines.length && !closes.test(lines[end])) end++;
  const code = lines.slice(start + 1, end).map(line => line.slice(Math.min(indent.length, indentOf(line)))).join('\n');
  return {
    html: `<div class="md-code"><div class="md-code-head"><span>${esc(language.slice(0, MAX_LANGUAGE_LENGTH))}</span><button type="button" class="md-copy">Copy</button></div><pre><code>${esc(code)}</code></pre></div>`,
    next: end + 1,
  };
}

const tableCells = row => row.trim().replace(/^\|/, '').replace(/(?<!\\)\|$/, '').split(/(?<!\\)\|/).map(cell => cell.trim().replace(/\\\|/g, '|'));

// Lightweight check whether a header+rule pair starts a table, without building HTML.
function isTableStart(lines, start) {
  const rule = lines[start + 1];
  if (!lines[start].includes('|') || rule === undefined || !rule.includes('|') || !TABLE_RULE.test(rule)) return false;
  return tableCells(lines[start]).length === tableCells(rule).length;
}

// A header row is a table only once the row of dashes under it has as many cells.
function tableAt(lines, start) {
  if (!isTableStart(lines, start)) return null;
  const head = tableCells(lines[start]);
  const classes = tableCells(lines[start + 1]).map(cell => ALIGNMENTS.find(([pattern]) => pattern.test(cell))?.[1] ?? '');
  let end = start + 2;
  while (end < lines.length && !isBlank(lines[end]) && lines[end].includes('|')) end++;
  const row = (tag, cells) => `<tr>${classes.map((cls, column) => `<${tag}${cls}>${inline(cells[column] ?? '')}</${tag}>`).join('')}</tr>`;
  const body = lines.slice(start + 2, end).map(line => row('td', tableCells(line))).join('');
  return { html: `<div class="md-table"><table><thead>${row('th', head)}</thead><tbody>${body}</tbody></table></div>`, next: end };
}

function quote(lines, start, depth) {
  let end = start;
  while (end < lines.length && QUOTE.test(lines[end])) end++;
  const inner = lines.slice(start, end).map(line => line.replace(QUOTE, ''));
  return { html: `<blockquote>${blocks(inner, depth + 1).join('')}</blockquote>`, next: end };
}

// Lines indented past the list's markers belong to the item above them, nested lists
// included; an unindented marker of the same kind starts the next item.
function list(lines, start, depth) {
  const first = ITEM.exec(lines[start]);
  const listIndent = first[1].length;
  const ordered = first[2] !== undefined;
  const items = [];
  let offset = 0;
  let at = start;
  for (; at < lines.length; at++) {
    const line = lines[at];
    if (isBlank(line)) {
      let next;
      for (let look = at + 1; look < lines.length; look++) {
        if (!isBlank(lines[look])) {
          next = lines[look];
          break;
        }
      }
      const item = next !== undefined && ITEM.exec(next);
      const continues = next !== undefined && (indentOf(next) > listIndent || (item && (item[2] !== undefined) === ordered));
      if (!continues) break;
      items.at(-1).push('');
    } else if (items.length && indentOf(line) > listIndent) {
      items.at(-1).push(line.slice(Math.min(offset, indentOf(line))));
    } else {
      const item = ITEM.exec(line);
      if (!item || (item[2] !== undefined) !== ordered || RULE.test(line)) break;
      offset = item[0].length;
      items.push([line.slice(offset)]);
    }
  }
  const tag = ordered ? 'ol' : 'ul';
  const startAt = ordered && Number(first[2]) !== 1 ? ` start="${Number(first[2])}"` : '';
  const body = items.map(item => `<li>${blocks(item, depth + 1, true).join('')}</li>`).join('');
  return { html: `<${tag}${startAt}>${body}</${tag}>`, next: at };
}

// Whether a line that follows paragraph text starts a block of its own instead of continuing it.
function interrupts(lines, at, nests) {
  const line = lines[at];
  if (FENCE.test(line) || HEADING.test(line) || RULE.test(line) || isTableStart(lines, at)) return true;
  if (!nests) return false;
  const item = ITEM.exec(line);
  // A number other than 1 after text is far more often a sentence that starts with a year.
  return QUOTE.test(line) || Boolean(item && line.trim().length > item[0].trim().length && (item[2] === undefined || Number(item[2]) === 1));
}

// A lone `*` is the start of bold text more often than an empty list item.
const startsList = line => ITEM.test(line) && line.trim() !== '*';

function blocks(lines, depth, bareFirstParagraph = false) {
  const nests = depth < MAX_DEPTH;
  const out = [];
  let at = 0;
  const take = block => {
    out.push(block.html);
    at = block.next;
  };
  while (at < lines.length) {
    const line = lines[at];
    const heading = HEADING.exec(line);
    const table = tableAt(lines, at);
    if (isBlank(line)) at++;
    else if (FENCE.test(line)) take(codeBlock(lines, at));
    else if (heading) take({ html: `<h${heading[1].length}>${inline(heading[2].replace(/(?:^|[ \t]+)#+[ \t]*$/, '').trim())}</h${heading[1].length}>`, next: at + 1 });
    else if (RULE.test(line)) take({ html: '<hr>', next: at + 1 });
    else if (table) take(table);
    else if (nests && QUOTE.test(line)) take(quote(lines, at, depth));
    else if (nests && startsList(line)) take(list(lines, at, depth));
    else {
      let end = at + 1;
      while (end < lines.length && !isBlank(lines[end]) && !interrupts(lines, end, nests)) end++;
      const text = inline(lines.slice(at, end).map(part => part.trim()).join('\n'));
      // Inside a list item the first paragraph sits on the marker's line, without a gap above it.
      take({ html: bareFirstParagraph && !out.length ? text : `<p>${text}</p>`, next: end });
    }
  }
  return out;
}

// The reply as a list of HTML strings, one element per top-level block, so a page can redraw
// only the blocks that changed while the reply is still arriving.
export const markdownBlocks = text => blocks(text.replace(/\r\n?/g, '\n').split('\n'), 0);
