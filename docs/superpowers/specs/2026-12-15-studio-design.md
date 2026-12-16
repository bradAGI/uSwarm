# Studio: a second design the page can switch to

Date: 2026-12-15 · Branch: `Traves-Theberge/studio-design` (from `Traves-Theberge/ui-design`, PR #16) · New PR

## Intent

The page has one design, Classic: a uTorrent-like client with a dense sortable list, detail tabs
in a bottom pane and a one-line status bar (PR #16). The owner wants a second design, **Studio**,
modelled on LM Studio's desktop app, that anyone can switch to in Settings and back again. Studio
changes the skin and the layout; it adds no features and maps onto the same views, components and
data as Classic.

Success means: an owner who picks Studio in Settings sees, at once and without a reload, an
LM Studio-like window (roomy rows, a right-hand inspector, the chat list joined to the sidebar,
no status bar) in light and dark; every control still works, fits and has its tooltip at every size
from 360 to 2560 px; every table still sorts by every data column; and Classic is unchanged.

Decided by the owner:

- Depth: **skin plus layout** (not skin only, not separate views per design).
- The switch lives **only in Settings**. Classic is the default.
- A **new PR**, separate from #16.
- Assumed and not contested: µSwarm keeps its **blue accent** (not LM Studio's purple); none of
  LM Studio's branding, names or artwork is copied.

The reference is `.loupe/references/lm-studio/` (the owner's screenshots of LM Studio 0.4: Chat,
Library, Model Search, Model Server, Settings) and its `ref.json`.

## 1. The mechanism

### The choice

- `src/page/views/shell/design.ts` (new), shaped like `theme.ts`: `DESIGNS = ['classic', 'studio']`,
  `applyDesign(design)` sets `document.documentElement.dataset.design` (removed for `classic`),
  stores it, and notifies listeners (the splitters, below); `currentDesign()` reads it back.
- Stored in `localStorage` under `DESIGN_KEY` in `src/page/store/storage.ts`: `sidecar_design`
  on this branch, renamed with the other keys to `uswarm_design` when PR #17 lands. An unknown or
  missing value means Classic. The choice is per browser and per desktop window, like the theme;
  it is not a node setting and never reaches the node or the API.
- `src/page/boot.ts` applies the stored design before the first paint, beside the theme, so the
  page never flashes Classic.

### The setting

- Settings › General gets one row, built with the existing `selectInput` component in the
  settings card pattern: label **Design**, description "How the window is laid out: Classic, a
  compact torrent-client layout, or Studio, roomier with details on the right", options
  **Classic** and **Studio**. Changing it applies at once. It is not part of the node's settings
  form and is not saved with them.

### Styles

- A new top cascade layer: `@layer tokens, base, components, views, design;` declared once in
  `tokens.css`. Everything Studio changes about layout sits in that layer, under
  `:root[data-design="studio"]`, so it wins over the views without `!important` and Classic is
  untouched.
- Colours stay in `tokens.css` only (AGENTS.md): Studio's overrides are a
  `:root[data-design="studio"]` block there (and its light and dark variants), using the same
  custom properties. Font sizes and spacing come from the existing type and spacing scales; Studio
  may add tokens to those scales in `tokens.css` if a size it needs is missing.
- New stylesheets in `src/page/styles/design/`, one per area: `studio-shell.css`,
  `studio-tables.css`, `studio-panes.css`, `studio-chat.css`. Each is in `STATIC_FILES` and has
  its `<link>` in `src/page/index.html` after the views' links (`tests/packaging/page-styles.test.ts`
  learns the new layer and folder).
- BEM class names for anything new; no inline styles; no new colours outside `tokens.css`.

### The splitter

- `wirePaneSplitter` (`src/page/components/splitter.ts`) reads its axis from the CSS custom
  property `--pane-axis` (`block` or `inline`) on the view, read again whenever the design changes
  or the window crosses a breakpoint. `block` is today's behaviour (height); `inline` sizes the
  pane's width, `aria-orientation="vertical"`, arrow keys Left/Right, and its own clamp
  (`clampPaneWidth`, `MIN_PANE_WIDTH`).
- The saved size is kept per view and per axis (`{ height, width, collapsed }` under the existing
  key), so switching designs never carries a height into a width.
- Collapse, double-click, the toggle and the phone sheet behave as they do now.

## 2. What Studio looks like

Measured from the reference (`ref.json` → `measured`: row ≈ 45 px, nav item ≈ 34 px, radii 4–8 px,
type 11–18 px).

### 1024 px and wider

- **Sidebar**: same items and order; nav items about 34 px; quieter group headings; soft-radius
  selected item.
- **Status bar**: hidden. Its facts (peer count, Swarm ratio, what is shared, engines, node name
  with copy) move to a footer at the bottom of the sidebar, rendered from the same function that
  draws the status bar today, so the two never disagree.
- **Top bar**: the view's title centred; the actions stay where they are.
- **Lists** (Library, Get Models, GPU Pool, Friends & Devices, Peers, Activity, engines): rows
  about 44 px, quieter headers, more cell padding; formats, quantization and states drawn as pills
  (the existing `tag` and `stateChip` components restyled). Sorting, column filters, the column
  chooser and selection are unchanged.
- **Detail tabs → right inspector**: each view's detail pane sits to the right of its list (CSS
  grid on the view), resizable by the vertical splitter and collapsible; its tabs become a compact
  segmented control at its top, as in LM Studio's model panel. Default width about 360 px.
- **Chat**: the conversation list takes the sidebar's background and loses its divider, so it
  reads as part of the sidebar (CSS cannot move it into the sidebar's DOM, and we don't). The
  composer card is already LM Studio-like and keeps its look.
- **Settings**: already grouped cards; Studio gives the section list the sidebar's roomier items.
- **Dialogs, menus, tooltips**: Studio's radii and spacing; same components.

### A visual identity of its own (owner: "we could do so much better" → bolder visuals)

Studio is not Classic with more padding. Same structure and data, a stronger look:

- **Rounded, squircle, modern** (owner: "rounded and squircle and modern and looking beautiful").
  Generous, continuous corners everywhere: cards and the inspector 16 px, dialogs and the composer
  20 px, buttons, inputs, selects and segmented controls 10 px, list rows and nav items 10 px
  (inset from the edges, so a selected row is a rounded tile, not a full-width bar), pills fully
  round, avatars and icon tiles squircles. Corners are squircles where the engine draws them
  (`corner-shape: squircle`, Chromium 139+, so in Electron 45 and current Chrome and Edge), with
  plain `border-radius` as the fallback elsewhere. Radii are tokens (`--studio-radius-*`).
- **Depth.** Three surfaces with clear steps: the sidebar the deepest, the canvas above it, and
  raised cards (inspector sections, settings cards, the composer, dialogs) with a soft, layered
  shadow. Hairline borders only where surfaces meet the same tone. All of it as tokens in
  `tokens.css` (`--studio-shadow-*`, `--studio-surface-*`).
- **Hierarchy.** Each view opens with a header: the title at a larger step of the type scale, a
  count beside it, and one line saying what the view is for, from text the view already has.
  Numbers use tabular figures.
- **Models as objects.** A model row and the inspector's header show a monogram avatar (initials
  of the model's display name, its colour picked from a fixed token palette by a stable hash of the
  model id, so the same model always has the same colour) and its facts as pills: parameters,
  quantization, format, size, capabilities with their icons. The inspector's header is a card with
  the avatar, name, pills and the view's existing primary actions; its sections are cards below.
- **Charts from data the page already has.** Activity draws its served and used points per day as
  a bar chart above the table, and Peers shows each peer's share of what was served as a meter.
  Drawn as SVG by a small `chart` component in `components/` (with its stylesheet and tests),
  colours from tokens, a text equivalent for screen readers, and the table remains the source.
  No new data is fetched or stored.
- **Empty states.** An icon in a soft accent circle, a short headline, one line, and the view's
  existing action as a button.
- **Chat.** The reply column is at most 760 px wide and centred; the assistant's replies carry the
  model's avatar; the user's messages sit in soft accent-tinted cards; the quick-start prompts are
  cards with an icon each. The composer card floats above the canvas with the raised shadow.
- **Sidebar footer.** The status facts as a compact card: peers and engines as dots, the Swarm
  ratio as a small meter, the node's name with copy.
- **Accent.** The blue accent is used sparingly and with intent: the primary button, the selected
  item, focus rings (a 2 px ring with a soft glow), meters and charts.
- **Motion.** 120–180 ms ease for hover, selection, the inspector opening and tab changes; nothing
  moves when `prefers-reduced-motion` is set.

The avatar, the pills and the chart are drawn by components (`components/avatar.ts`,
`components/chart.ts`, the existing `tag`), so Classic may adopt them later; in this change only
Studio's rules show the avatar and the charts (Classic hides them).

### 600–1023 px

The inspector goes back to a bottom pane (`--pane-axis: block`); the rest of Studio's skin stays.

### Below 600 px

Exactly Classic's phone layout: list cards, detail sheets with Back, bottom-sheet dialogs. Studio
changes only tokens there.

### Not in scope

No new features, controls or data. No LM Studio-only functions (presets, model parameters panel,
Model Server page). No purple, no LM Studio names or artwork. No per-user sync of the choice.

## 3. Errors and edge cases

- A stored value that is not a design → Classic, and the bad value is overwritten on the next
  change.
- `localStorage` unavailable → Classic, and the setting still switches for the session.
- Switching while a pane is collapsed keeps it collapsed; while a sheet is open on a phone, the
  sheet stays open (phone layout is the same in both).
- A window resized across 1024 px in Studio moves the pane between right and bottom without losing
  either saved size.

## 4. Testing

- `tests/regressions/every-control.test.ts` and `tests/regressions/table-sorting.test.ts` run in
  **both designs** (parametrised over `data-design`), at the sizes they use now. Both must pass in
  Classic exactly as on `main`.
- New `tests/page/views/shell/design.test.ts`: stored value round trip,
  unknown value → Classic, `boot.ts` sets the attribute before paint.
- `tests/page/components/splitter.test.ts` (extend): `clampPaneWidth`, axis read from CSS, sizes kept
  per axis.
- `tests/packaging/page-styles.test.ts`: the `design` layer and folder; every Studio rule is
  inside `@layer design` and scoped to `[data-design="studio"]`.
- `tests/packaging/page-selectors.test.ts`, `page-modules.test.ts`, `page-icons.test.ts`: unchanged
  rules hold for the new files.
- A desktop check: the setting switches the Electron window too (one case in
  `tests/desktop/desktop.test.ts`).
- A Loupe run in **polish** mode against a Studio brief (LM Studio reference, both themes, 360–2560)
  before the PR is marked ready, with the every-control sweep at all 10 sizes in both designs.

## 5. Docs and the rest kept in step

`README.md` (screenshots or a line on the two designs), `docs/16-settings.md` (the Design row),
`docs/21-architecture.md` (the `design` layer and how a design is applied), `docs/02-glossary.md`
(Classic, Studio), `src/page/README.md` (the layer order and the rule that a design changes styles,
not views), `docs/24-repository-guide.md` (a row for every new file, this spec included),
`CHANGELOG.md` (Unreleased), `llms.txt` if it describes the page's look.

## 6. Open questions

None at the time of writing.
