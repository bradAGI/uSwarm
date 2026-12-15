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
| 4 | `src/page/components/` | Pieces several views use: `dom.ts`, `controls.ts`, `tables.ts`, `resizable-tables.ts`, `clipboard.ts`. | layers 1 to 3 |
| 4 | `src/page/views/` | One folder per screen (below), `shell/` for the window frame (sidebar, status bar, dialogs, theme, `node-state.ts`), `cluster/` for pairing the owner's machines and `welcome/` for the first screen. Views draw from the store and wire the page's controls to actions. Their looks are in `src/page/styles/`. | layers 1 to 3 |
| 5 | `src/page/app.ts` | The composition root: subscribes the drawing to the store, mounts the views, connects the node's events, starts on the chat. | everything |

The rule is that a layer imports only layers below it: `node-api/` and `store/` never import `views/`,
and never touch the DOM (they use only `fetch`, `EventSource` and `localStorage`). Views never call
`fetch`, and change the store only through `update()` or an action.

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
controls once. `app.ts` calls the mounts in page order, which keeps the order in which listeners
were added. Views draw by writing HTML strings into elements; `components/dom.ts` (`part`) skips a
write that would not change anything.

Places where drawing, fetching and state are still coupled are marked `TODO(framework)`.

## Styles

The page's looks are in `styles/`, one stylesheet per concern, each linked from `index.html` and
listed in `STATIC_FILES` (served as `text/css`, untouched). Each file holds its rules in one CSS
cascade layer, and `tokens.css` declares their order once: `@layer tokens, base, components, views`.
A rule in a later layer wins over one in an earlier layer whatever their specificity, so a view's
rule overrides a component's without a longer selector.

| File | Layer | Holds |
|---|---|---|
| `tokens.css` | `tokens` | Every color, light and dark with `light-dark()`, the welcome screen's palette, fonts, radii, shadows, the spacing scale (`--space-1` to `--space-12`) and the type scale (`--text-10` to `--text-46`, one per size in use) |
| `base.css` | `base` | Element defaults and the page shell: the window grid, the sidebar column, the main pane, the brand, the loading overlay |
| `components/*.css` | `components` | One stylesheet per kind of element several views use: buttons, the toolbar, the sidebar, tables, strips, menus, chips and badges, segmented controls, bars, tabs, the splitter and detail pane, facts, forms, empty states, code, Markdown, dialogs, the update banner, the status bar, and small utilities (`.mono`, `.muted`, `.text-12`...) |
| `views/*.css` | `views` | What one view still needs: chat, models, discover, gpu-pool, groups, peers, activity, settings, the welcome screens, and `layout.css` (per-view overrides of the shell and the narrow-window layout, last so that it wins) |

The rules for new code are in `AGENTS.md`: no inline `style` attribute (only a value computed from
data, such as a bar's width, is still written as one), no color outside `tokens.css`, sizes from
the scales, and class names in BEM (`block__element--modifier`).

## Moving to a framework

The layers are there so that a framework can take the page over one layer at a time: `views/`
first, then `store/`, while `node-api/`, `lib/` and `src/shared/` stay. The plan is in
[Architecture](../../docs/21-architecture.md#the-plan).
