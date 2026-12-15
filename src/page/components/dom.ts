// Render helpers every component and view shares: finding elements, writing attributes escaped,
// the page's one HTML sink, and drawing a part of the page only when what it shows has changed.
import { esc } from '../shared/ui/escape-html.ts';

export const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;

// Attributes for a tag, each value escaped: `attrs({ id: 'x', disabled: true, title: null })` is
// ` id="x" disabled`. `false`, `null` and `undefined` leave the attribute out; `true` writes it bare.
export function attrs(map: Record<string, unknown> = {}): string {
  let out = '';
  for (const [name, value] of Object.entries(map)) {
    if (value === false || value === null || value === undefined) continue;
    if (!/^[a-z][a-z0-9-]*$/i.test(name)) throw new Error(`Not an attribute name: ${name}`);
    out += value === true ? ` ${name}` : ` ${name}="${esc(value)}"`;
  }
  return out;
}

// `data-` attributes from a map of names in camelCase or kebab-case: `{ rowAct: 'chat' }` is
// ` data-row-act="chat"`.
export const dataAttrs = (data: Record<string, unknown> = {}) =>
  attrs(Object.fromEntries(Object.entries(data).map(([key, value]) => [`data-${key.replace(/[A-Z]/g, c => `-${c.toLowerCase()}`)}`, value])));

// Class names joined, the empty ones left out.
export const classes = (...names: unknown[]) => names.filter(Boolean).join(' ');

// The page's one HTML sink. The page's Content Security Policy requires Trusted Types
// (`require-trusted-types-for 'script'; trusted-types uswarm`), so the browser refuses any string
// written into `innerHTML` that did not pass this one policy. Its markup is built by the
// components and views with esc() on every value (src/shared/ui/escape-html.ts), which is the
// policy's contract: it passes such markup through, and nothing else may create a policy.
interface HtmlPolicy { createHTML(html: string): unknown }
const trustedTypes = (globalThis as { trustedTypes?: { createPolicy(name: string, rules: { createHTML(html: string): string }): HtmlPolicy } }).trustedTypes;
export const HTML_POLICY_NAME = 'uswarm';
const policy: HtmlPolicy | null = trustedTypes?.createPolicy(HTML_POLICY_NAME, { createHTML: (html: string) => html }) ?? null;

// The page's one way to write HTML into an element: every string written goes through here.
export function setHtml(element: Element, html: string) {
  element.innerHTML = (policy ? policy.createHTML(html) : html) as string;
}

// `into(element).html = markup` writes through setHtml, for a statement that reads as an assignment.
export const into = (element: Element) => ({
  set html(value: string) {
    setHtml(element, value);
  },
});

// The node pushes its state often, and most pushes leave most of the page as it was. A part
// is rebuilt only when what it shows has changed: rebuilding it anyway would replace the
// element under the pointer in the middle of a click.
export const drawnParts = new Map<string, string>();
export const part = (id: string) => ({
  set html(value: string) {
    if (drawnParts.get(id) === value) return;
    drawnParts.set(id, value);
    setHtml($(id), value);
  },
});
