# The page

The page is plain ES modules, loaded by the browser as they are: there is no build step. Every
file is served by name from `STATIC_FILES` in `src/server/http/static-files.ts`, with its types
stripped (`src/server/http/read-page-file.ts`); a new file needs its line there. Imports are
relative paths that resolve to served URLs; `src/shared/` is served at `/shared/`.

## Layers

Data flows one way: the node pushes its state, the store keeps it, the views draw it, and what the
owner does goes back to the node through actions.

| Layer | Folder | Holds | May import |
|---|---|---|---|
| 1 | `src/shared/` (served at `/shared/`), `src/page/lib/` | Pure logic and text formatting: no DOM, no state. | layer 1 |
| 0 | `src/page/boot.ts` | A classic script `index.html` loads before first paint: it applies the saved theme and reports a crash at start. Imports nothing. | nothing |
| 2 | `src/page/node-api/` | The only code that talks to the node. `client.ts`: one function per HTTP call, each through the generated `ApiClient` (`src/shared/protocol/api-client.ts`). `events.ts`: the streams (`/api/events`, a starter download, a chat reply). No DOM. | layer 1 |
| 3 | `src/page/store/` | The page's state. `store.ts` (`getState`, `subscribe`, `update`), `selectors.ts` (data derived from the state), `actions/` (call `node-api/`, then update the store), and what is kept in `localStorage` (`storage.ts`, `conversations.ts`, `gpu-pool-models.ts`). No DOM. | layers 1 and 2 |
| 4 | `src/page/components/` | One module per widget pattern several views use (below), each with its stylesheet and its tests in `tests/page/components/`. | layers 1 to 3 |
| 4 | `src/page/views/` | One folder per screen (below), `shell/` for the window frame (sidebar, status bar, dialogs, theme, `node-state.ts`), `cluster/` for pairing the owner's machines and `welcome/` for the first screen. Views draw from the store and wire the page's controls to actions. Their looks are in `src/page/styles/`. | layers 1 to 3 |
| 5 | `src/page/app.ts` | The composition root: subscribes the drawing to the store, mounts the views, connects the node's events, starts on the chat. | everything |

The rule is that a layer imports only layers below it: `node-api/` and `store/` never import `views/`,
and never touch the DOM (they use only `fetch`, `EventSource` and `localStorage`). Views never call
`fetch`, and change the store only through `update()` or an action.

Views reach the node only through `store/actions/`: an action that takes the node's answer into the
store (`saveSettings`, `startPipeline`), or one of the node's commands that an action module
re-exports for a view to hand to `sendCommand` or `sendRequest` (`store/actions/node.ts`), which
take the state the node answers with (`startManagedEngine`, `downloadModel`, `createGroup`). The one
exception is a link: a view takes the URL of a download the node serves (`activityExportUrl`)
from `node-api/client.ts` as it is, since building a URL calls nothing.

## Components

Every button, chip, menu, table header, dialog, tab list, switch and icon starts from one of these;
a missing one is added here with its stylesheet and tests, never written by hand in a view. Each
escapes every value it writes.

| Module | What it draws | Pattern |
|---|---|---|
| `button.ts` | Buttons and links drawn as buttons, with an icon before or after the label; `bare` for a button another pattern styles (a segmented control's option, a list item, a sidebar link) | [Button](https://www.w3.org/WAI/ARIA/apg/patterns/button/) |
| `copy-button.ts` | A button that copies a text | [Button](https://www.w3.org/WAI/ARIA/apg/patterns/button/) |
| `icon.ts` | The one set of line icons, decorative inline SVG | [Non-text content](https://www.w3.org/WAI/WCAG22/Understanding/non-text-content) |
| `dialog.ts` | The one modal dialog; what its controls do is passed as `actions` (by `data-action`) and `onSubmit`, answered by one listener on `#modal` | [Dialog (modal)](https://www.w3.org/WAI/ARIA/apg/patterns/dialog-modal/) |
| `confirm-dialog.ts` | A question before something is destroyed, instead of `confirm()` | [Alert dialog](https://www.w3.org/WAI/ARIA/apg/patterns/alertdialog/) |
| `context-menu.ts` | Row menus, column menus and filter popovers | [Menu button](https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/) |
| `tabs.ts` | Tab lists tied to their panels, horizontal and vertical (Settings' section list) | [Tabs](https://www.w3.org/WAI/ARIA/apg/patterns/tabs/) |
| `splitter.ts` | The bar between a list and its detail pane | [Window splitter](https://www.w3.org/WAI/ARIA/apg/patterns/windowsplitter/) |
| `data-table.ts` | Tables (`dataTable`, `sortableTable`), sortable and plain headers, each table's sort kept per viewer, the columns menu, column widths by drag or keyboard | [Table](https://www.w3.org/WAI/ARIA/apg/patterns/table/), [sortable](https://www.w3.org/WAI/ARIA/apg/patterns/table/examples/sortable-table/) |
| `switch.ts` | On/off settings, checkbox rows, and a switch after its words (the welcome screen) | [Switch](https://www.w3.org/WAI/ARIA/apg/patterns/switch/) |
| `disclosure.ts` | Details blocks and show/hide toggles | [Disclosure](https://www.w3.org/WAI/ARIA/apg/patterns/disclosure/) |
| `tooltip.ts` | A control's description on hover and focus | [Tooltip](https://www.w3.org/WAI/ARIA/apg/patterns/tooltip/) |
| `form-field.ts` | Labelled inputs with hints | [Labels](https://www.w3.org/WAI/tutorials/forms/labels/) |
| `state-chip.ts`, `badge.ts` | Statuses, badges, tags and chips, in words | [Use of color](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color) |
| `alert-strip.ts`, `toast.ts` | Failure and notice strips, status lines | [Alert](https://www.w3.org/WAI/ARIA/apg/patterns/alert/) |
| `empty-state.ts` | What an empty list says | — |
| `qr-figure.ts` | A QR code of a text (an invite, a peer ID, an address), drawn as SVG from `shared/ui/qr-code.ts`, with its caption | [Non-text content](https://www.w3.org/WAI/WCAG22/Understanding/non-text-content) |
| `download-strip.ts` | Progress bars and a running download | [progressbar](https://www.w3.org/TR/wai-aria-1.2/#progressbar) |
| `computed-styles.ts` | Sizes from data, set through the CSSOM | — |
| `dom.ts` | Finding elements, escaped attributes, and the page's one HTML sink | [Trusted Types](https://developer.mozilla.org/en-US/docs/Web/API/Trusted_Types_API) |

**Every grid sorts.** Each data column's header in every table of the page is a button that sorts
it: a press (a click, or Enter or Space) sorts ascending, a second descending, a third returns
the table to its natural order (the order the view gives its rows), with `aria-sort` on the
header that sorts, a line arrow (`arrowUp`, `arrowDown`) for the direction and the tooltip "Sort
by" the column. A view draws such a table with `sortableTable({ id, columns, rows, row })` (or,
for a table whose header is in `index.html`, `sortableHead` and `sortedRows`), where each column
is `{ key, label, sort: row => value }` and an action column is `plain`. `sort` gives the raw
value behind the cell, never its formatted text: `numberSort` for sizes, counts, credits in base
units and speeds, `timeSort` for dates and times, `textSort` for text (compared case-insensitively
and naturally), `rankSort([...])` for a status in an order that means something; empty values
sort last in both directions (`src/shared/ui/table-sort.ts`, one comparator, `compareValues`).
A filter applies before the sort. One listener per view root, `wireTableSorts(root, redraw)`,
steps the sort and redraws; the sort is kept by the table's id under `uswarm_tables_view` in
localStorage, so it survives the node's state pushes and a reload, and the selected row stays
selected since rows are selected by id. The Library, Peers and Get Models lists keep their own
views (`uswarm_models_view_v2`, `uswarm_peers_view`, `uswarm_discover_view`) and cycle the
same way. Below 600 px the main lists and the `table--stack` tables hide their header row, so
`mountSortControls` draws a control right above each table with an id that has a sortable column
(`sortControl`): a "Sort by" select of the same columns, "Default order" first, and a direction
button with the arrow icon, shown by `tables.css` only where the header is hidden. It keeps no sort
of its own: it reads the header's buttons and `aria-sort`, and a choice presses those buttons
(`sortPresses`), so the view's own listener keeps and draws the sort, and the header and the control
always show the same one. Every table with an id has resizable columns, widths kept under `uswarm_col_widths`.

**Phones.** Under 600 px (`PHONE_QUERY` in `components/splitter.ts`, `@media (max-width: 599px)` in
the stylesheets) the page is laid out for a phone, and 600 px and up are left as they are. A view's
detail pane is a sheet: closed until a row is chosen (or one of its tabs, for the panes whose tabs
need no row, Get Models' and the GPU Pool's, which stay along the bottom), then the whole view, its
toggle a Back button at the start of its tabs; the phone never stores the pane's open state. Settings
picks its section from a list (`#settings-section-select`) instead of the tabs, dialogs and a list's
menu rise from the bottom edge, and the top bar shows the view's name where no search takes the row.
Controls are at least 32 px tall there, text at least 12 px, and fields 16 px so that the page does
not zoom on focus.

**Trusted Types.** The page's Content Security Policy is `require-trusted-types-for 'script';
trusted-types uswarm`: the browser refuses any string written into `innerHTML` that did not pass the
one policy `dom.ts` creates, so every write goes through `setHtml` (or `into(element).html`, or
`part(id).html`). `style-src` is `'self'` only: a size computed from data is set with
`style.setProperty`, never written as an attribute.

## Screens

| Folder | Sidebar label | View id |
|---|---|---|
| `chat/` | Chat | `chat` |
| `models/` | Library (On this device, On the network) | `models` |
| `discover/` | Get Models | `discover` |
| `gpu-pool/` | GPU Pool | `pool` |
| `groups/` | Friends & Devices | `swarms` |
| `peers/` | Peers | `peers` |
| `activity/` | Activity | `credits` |
| `settings/` | Settings | `settings` |

## State

`store.ts` holds one object: `node` (the state the node pushed last, null until the first push),
what is worked out from it at each push (`models`, `rows`, `attention`, `catalog`), and the page's
own state that more than one view reads (the view shown, the selected model, filters, open panes).
`update(patch)` changes it and tells every subscriber, with the patch; `app.ts` redraws the page
(`views/shell/node-state.ts`) only for a patch that carries `node`.

State that only one view reads stays in that view's module (`let` at its top), as a component's
own state would. No module-level `let` is shared between files.

## Views

A view module exports its `render…()` functions and one `mount…()` function, which wires its
controls once: one delegated listener per event on the view's root or pane (`data-` attributes
name what was clicked), never a listener or an `onclick` on markup a render just drew. A dialog's
controls go through `actions` (`components/dialog.ts`) the same way. `app.ts` calls the mounts in page order, which keeps the order in which listeners
were added. Views draw by writing HTML strings into elements; `components/dom.ts` (`part`) skips a
write that would not change anything.

Places where drawing, fetching and state are still coupled are marked `TODO(framework)`.

## Styles

The page's looks are in `styles/`, one stylesheet per concern, each linked from `index.html` and
listed in `STATIC_FILES` (served as `text/css`, untouched). Each file holds its rules in one CSS
cascade layer, and `tokens.css` declares their order once: `@layer tokens, base, components, views, design`.
A rule in a later layer wins over one in an earlier layer whatever their specificity, so a view's
rule overrides a component's without a longer selector.

| File | Layer | Holds |
|---|---|---|
| `tokens.css` | `tokens` | Every color, light and dark with `light-dark()`, the welcome screen's palette, fonts, radii, shadows, the spacing scale (`--space-1` to `--space-12`) and the type scale (`--text-10` to `--text-46`, one per size in use) |
| `base.css` | `base` | Element defaults and the page shell: the window grid, the sidebar column, the main pane, the brand, the loading overlay |
| `components/*.css` | `components` | One stylesheet per kind of element several views use: buttons, the toolbar, the sidebar, tables, strips, menus, chips and badges, segmented controls, bars, tabs, the splitter and detail pane, facts, forms, empty states, code, Markdown, dialogs, the update banner, the status bar, and small utilities (`.mono`, `.muted`, `.text-12`...) |
| `design/*.css` | `design` | A design other than Classic (`views/shell/design.ts`): Studio's window, lists, panes and chat, every rule under `:root[data-design="studio"]` and its fonts' `@font-face`, so Classic is untouched. A design changes styles, never views: it places the views' own parts (with CSS grid and `display: contents`) and restyles them, and its colours, sizes and fonts are tokens in `tokens.css` |
| `views/*.css` | `views` | What one view still needs: chat, models, discover, gpu-pool, groups, peers, activity, settings, the welcome screens, and `layout.css` (per-view overrides of the shell and the narrow-window layout, last so that it wins) |

The design is the root's `data-design` attribute (none for Classic), applied before the first paint by `boot.ts` from `uswarm_design` and changed in Settings › General. Studio's bundled fonts are in `fonts/` (Geist, SIL Open Font License, `fonts/OFL.txt`).

The rules for new code are in `AGENTS.md`: no inline `style` attribute (only a value computed from
data, such as a bar's width, is still written as one), no color outside `tokens.css`, sizes from
the scales, and class names in BEM (`block__element--modifier`).

## Moving to a framework

The layers are there so that a framework can take the page over one layer at a time: `views/`
first, then `store/`, while `node-api/`, `lib/` and `src/shared/` stay. The plan is in
[Architecture](../../docs/21-architecture.md#the-plan).
