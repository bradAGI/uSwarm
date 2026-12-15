# The page

The page is plain ES modules, loaded by the browser as they are: there is no build step. Every
file is served by name from `STATIC_FILES` in `src/server/http/http-server.ts`, with its types stripped (`src/server/http/read-page-file.ts`; a new file needs its
line there), and imports are relative URLs (`/app.ts`, `/views/...`, `/shared/...` for `src/shared/`).

## Layers

Data flows one way: the node pushes its state, the store keeps it, the views draw it, and what the
owner does goes back to the node through actions.

| Layer | Folder | Holds | May import |
|---|---|---|---|
| 1 | `src/shared/` (served at `/shared/`), `src/page/shared/` | Pure logic and text formatting: no DOM, no state. | layer 1 |
| 2 | `src/page/node-api/` | The only code that talks to the node. `client.ts`: one function per HTTP call. `events.ts`: the streams (`/api/events`, a starter download, a chat reply). No DOM. | layer 1 |
| 3 | `src/page/store/` | The page's state. `store.ts` (`getState`, `subscribe`, `update`), `selectors.ts` (data derived from the state), `actions/` (call `node-api/`, then update the store), and what is kept in `localStorage` (`storage.ts`, `conversations.ts`, `pool-models.ts`). No DOM. | layers 1 and 2 |
| 4 | `src/page/views/` | One file or folder per view, plus `components/` for pieces several views use. Views draw from the store and wire the page's controls to actions. | layers 1 to 3 |
| 5 | `src/page/app.ts` | The composition root: subscribes the drawing to the store, mounts the views, connects the node's events, starts on the chat. | everything |

The rule is that a layer imports only layers below it: `node-api/` and `store/` never import `views/`,
and never touch the DOM (they use only `fetch`, `EventSource` and `localStorage`). Views never call
`fetch`, and change the store only through `update()` or an action.

## State

`store.ts` holds one object: `node` (the state the node pushed last, null until the first push),
what is worked out from it at each push (`models`, `rows`, `attention`, `catalog`), and the page's
own state that more than one view reads (the view shown, the selected model, filters, open panes).
`update(patch)` changes it and tells every subscriber, with the patch; `app.ts` redraws the page
(`views/page.ts`) only for a patch that carries `node`, as the page always has.

State that only one view reads stays in that view's module (`let` at its top), as a component's
own state would. No module-level `let` is shared between files.

## Views

A view module exports its `render…()` functions and one `mount…()` function, which wires its
controls once. `app.ts` calls the mounts in page order, which keeps the order in which listeners
were added. Views draw by writing HTML strings into elements; `components/dom.ts` (`part`) skips a
write that would not change anything.

Places where drawing, fetching and state are still coupled are marked `TODO(framework)`.

## Moving to a framework

The layers are there so that a framework (React, Vue, Svelte) can take the page over one layer at a
time:

1. Replace `views/`, one view at a time. A component reads the store (`getState()`, the selectors)
   and calls the actions; a small adapter re-renders it from `subscribe()`. `mount…()` becomes the
   component's event handlers, and a view's module-level `let`s become its own state.
2. Then replace `store/` with the framework's own state (a Pinia store, Svelte stores, a React
   context or Zustand), keeping the action names. The actions call the same `node-api/` functions.
3. `node-api/`, `shared/` and `src/shared/` stay as they are.
