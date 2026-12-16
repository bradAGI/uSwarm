# Studio: a second design the page can switch to

Date: 2026-12-15 · Branch: `Traves-Theberge/studio-design` (from `Traves-Theberge/ui-design`, PR #16) · New PR

## Intent

The page has one design, Classic: a uTorrent-like client with a dense sortable list, detail tabs
in a bottom pane and a one-line status bar (PR #16). The owner wants a second design, **Studio**,
that anyone can switch to in Settings and back again. Studio
changes the skin and the layout; it adds no features and maps onto the same views, components and
data as Classic.

Success means: an owner who picks Studio in Settings sees, at once and without a reload, the
Mono window of section 2 (the HLLM Studio design system with µSwarm's blue and logo: an icon rail,
a section list, a technical table, a right-hand inspector, no status bar) in light and dark; every control still works, fits and has its tooltip at every size
from 360 to 2560 px; every table still sorts by every data column; and Classic is unchanged.

Decided by the owner:

- Depth: **skin plus layout** (not skin only, not separate views per design).
- The switch lives **only in Settings**. Classic is the default.
- A **new PR**, separate from #16.
- Look: **HLLM** (the owner's own design system), with **µSwarm's blue** as the accent and
  **µSwarm's logo** (owner: "HLLM look but should keep ur blue and logos").

LM Studio was the first reference and still informs the layout (right inspector, chats beside the
navigation); the look is HLLM. The LM Studio reference is `.loupe/references/lm-studio/` (the owner's screenshots of LM Studio 0.4: Chat,
Library, Model Search, Model Server, Settings) and its `ref.json`.

## 1. The mechanism

### The choice

- `src/page/views/shell/design.ts` (new), shaped like `theme.ts`: `DESIGNS = ['classic', 'studio']`,
  `applyDesign(design)` sets `document.documentElement.dataset.design` (removed for `classic`),
  stores it, and notifies listeners (the splitters, below); `currentDesign()` reads it back.
- Stored in `localStorage` under `DESIGN_KEY` in `src/page/store/storage.ts`: `uswarm_design`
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

**Chosen direction (owner, after four rounds of mocks): "Mono" — the HLLM Studio design system,
with µSwarm's blue accent and µSwarm's own logo.** The approved mock is
`C:/Users/trave/AppData/Local/Temp/studio-mocks/distinct.html` → "1 · Mono" (screenshot
`x-mono.png`); earlier rounds (LM Studio restyle, Aurora/Paper/Console/Bento, Quiet/Soft, Atelier,
Aurora glass, Pebble) were declined. The design system is the owner's private repository
`HLLM-Studio/HLLM`, `apps/hllm-studio/src/app/globals.css`, `src/app/styleguide/_data/tokens.ts`
and `src/components/ui/*`; its values are copied into µSwarm's `tokens.css`, nothing is imported.

### The system (from HLLM, adapted)

- **Neutrals**: one grey family at hue 220, saturation 10% ("warmer gray like ChatGPT/Claude/
  Gemini"). Dark: background 9–10% lightness, card 11.5–12%, raised 14%, border 18–20%, strong
  border 26–28%, text 95% / 58% / 40%. Light: background 100%, card 98%, raised 96%, border 88%,
  strong border 78%, text 15% / 45% / 60%. Hover and pressed are translucent overlays (4–16%).
- **Accent: µSwarm blue, not HLLM's green** (owner). It marks selection (a 2 px inset edge on the
  selected row, the active rail icon, counts in the section list), focus rings (2 px, offset 2 px)
  and the accent badge (e.g. "swarms"). Status keeps its own semantic colours: success green
  (hue 142), warning amber (hue 45), error red; "Online" is green, never blue.
- **Primary button inverted**: near-white on dark, near-black on light (HLLM's `primary =
  foreground`), with its key hint (↵) in mono at half opacity. Secondary buttons are outlined.
- **Type**: Inter for text (Segoe UI Variable as the fallback; no web font is downloaded), JetBrains
  Mono for figures, ids, quantization, sizes, column headers and the system card (Cascadia Code /
  Consolas fallback). Column headers in mono, 11 px, letter-spaced, uppercase.
- **Shape**: radii 4 / 6 / 8 / 12 / 16 px (HLLM's xs–xl); controls 8 px, notes 8 px, cards and the
  inspector 12–16 px, badges fully round. Rounded, modern, squircle where the engine draws it
  (`corner-shape: squircle`) with `border-radius` as the fallback.
- **Spacing** 4 / 8 / 12 / 16 / 24 / 32 px; controls 34–36 px high at 13–14 px text; table rows
  44 px with hairline rules; dashed rules between inspector facts.
- **Depth** by lightness, not shadow: only cards and popovers carry HLLM's `shadow-sm`.
- **Motion**: 150 ms for hover and colour, 200 ms for transitions, 300 ms for dialogs, easing
  `cubic-bezier(0.4, 0, 0.2, 1)`; none under `prefers-reduced-motion`.
- **Voice** (HLLM): buttons start with a verb; warnings say what is wrong and what to do ("Needs
  check. Its license isn't stated, so it reaches your groups only. Check the license →").
- **Logo**: µSwarm's own mark (`src/page/icon.svg`) at the top of the rail, and the word "µSwarm"
  at the top of the section list. No HLLM branding.

### Mono+ — the approved final look (owner: "perfect")

The look was refined over four more passes into **Mono+**, which the owner approved. Its exact mock
is `.loupe/references/hllm-mono/mono-plus.html` (local, git-ignored) with screenshots
`s-{dark,light}-{library,chat,activity,settings}.png`. Where a number here differs from the list
above, this list wins.

- **Typeface: Geist and Geist Mono**, Vercel's open fonts (SIL Open Font License 1.1), **bundled**
  as variable WOFF2 files in `src/page/fonts/` (`Geist-Variable.woff2`, `GeistMono-Variable.woff2`,
  about 70 KB each) with the license beside them (`src/page/fonts/OFL.txt`). They come from the
  `geist` npm package, version 1.10.0, `dist/fonts/`; each file is checked against that package's
  published integrity when it is added. They are served by the node like any page file
  (`STATIC_FILES`, `font/woff2`, read as bytes), so no font is fetched from the web, and the page's
  CSP (`default-src 'self'`) already allows them. Only Studio uses them (`@font-face` in the
  `design` layer); Classic keeps its fonts. Fallbacks: Inter, Segoe UI Variable, system-ui; JetBrains
  Mono, Cascadia Code, Consolas.
- **Type scale** (the only sizes Studio uses): 11 (mono caps labels, badges, keys), 12 (meta),
  13 (body, controls, table cells), 14 (bar titles, chat replies, primary button), 16 (word mark),
  20 (inspector title, stat strip figures), 28 (Activity tiles). Line heights 16 / 20 / 24 / 28 /
  32 only. Weights 400 / 500 / 600 only. Headings track tight (−0.02 em); mono labels track +0.08 em.
- **Spacing** 4 / 8 / 12 / 16 / 24 / 32 (2 only inside segmented controls, 20 for the word mark's
  inset). Column padding 24 px everywhere; table rows 48 px.
- **Radius** 4 (keys, chart bars) · 6 (segment inside) · 8 (controls, rail and list items, tooltips)
  · 12 (cards, tiles, stat strip, note, system card, chat bubbles) · 20 (composer) · full (badges,
  chips, dots). Nested shapes follow inner = outer − padding.
- **Control heights** 24 (badges, keys, thinking pill) · 32 (buttons, inputs, nav and list items,
  tabs, chips, send) · 40 (primary action and its icon button, rail items).
- **Surfaces**: the chrome recedes. Dark: chrome (rail, section list) `#08080a`, canvas `#0c0c0e`,
  panel (inspector, cards, system card) `#101013`, raised `#16161a`, well `#131316`. Light: chrome
  `#f5f5f6`, canvas `#fdfdfd`, panel and raised `#ffffff`, well `#f4f4f5`. Hairlines are white or
  black at 7% and 12%; text `#ededef` / `#a1a1aa` / `#7c7c85` / `#52525a` on dark and `#18181b` /
  `#52525b` / `#6b6b74` / `#a1a1aa` on light (secondary text at least 4.5:1). Blue `#3b82f6`, light
  blue `#60a5fa`; success `#22c55e`; warning `#f5b13d` (dark) / `#c2780a` (light).
- **One header line**: the rail's logo cell, the section list's word mark (with the app's version),
  the main bar and the inspector's "Details" bar are all 58 px with one shared bottom rule; the
  section list's first caption sits on the same line as the table's header text.
- **Finishing**: a 3 px blue marker with a soft glow beside the active rail item; a 2 px blue inset
  edge and a 9% blue wash on the selected row, a 3.5% wash on hover; a chevron column that lights
  blue on the selected and hovered rows; status dots with a 3 px halo of their own colour; gradient
  hairlines on the tops of cards and the system card; a translucent, blurred sticky table header;
  a soft blue light at the top of the inspector; an inverted primary button that lifts 1 px on
  hover; a 1 px blue gradient rim on the chat composer; a quiet footer under the table with the
  `/` filter key and the counts. No shortcut is shown that the app does not have.
- **Inspector content**: header bar (Details, copy, collapse), the "on this device" caption, the
  name, fingerprint with copy, fact badges, a three-figure stat strip (size, output price,
  providers), underlined tabs, then the General facts grouped under mono captions (Model:
  architecture, parameters, context, engine; Sharing: license, who it reaches), the warning note
  and the pinned actions. These are facts the model pane already shows.
- **Table columns** as the Library's defaults: Model (name; family · quantization), Runs on, Size,
  Status, Output / M, Sharing, and the chevron. Every cell on one line, long names cut with "…".

### Layout at 1024 px and wider

- **Rail** (about 56 px): the logo, then the sidebar's items as icons only, each with its tooltip
  (the existing `tooltip` component) and `aria-label`; Settings at the bottom. This is the existing
  sidebar restyled; its labels are visually hidden, not removed.
- **Section list** (about 200 px): the word mark, the current view's name in mono caps, and the
  view's existing filters as a vertical list with counts (Library: All models, On this device, On
  the network, Needs attention; Peers: Connected peers, Leaderboard; Chat: the conversation list;
  Settings: its sections). These are the controls each view already has, placed in that column by
  CSS grid; none is added.
- **System card** at the foot of the section list, in mono: node name and id, peers (green dot),
  engines, Swarm ratio, points to spend. It replaces the status bar, which is hidden, and is drawn
  by the same function that draws the status bar today.
- **Main**: a 56 px top bar (view title, count in mono, the filter field with its `/` hint, the
  view's actions as outlined buttons), then the table: mono uppercase headers, 44 px rows, a
  two-line model cell (name; family · quantization · size in mono), status as a small square dot
  and word, prices right-aligned in mono, sharing as a round badge (accent for the current state).
  Sorting, column filters, the column chooser and selection are unchanged.
- **Inspector** (about 344 px, right; resizable and collapsible by the vertical splitter): header
  (name, fingerprint in mono, fact badges), underlined tabs, facts as a two-column list with dashed
  rules and mono values, the warning note, and the actions pinned at the bottom (inverted primary
  with its key hint, an outlined icon button).
- **Chat**: the conversation list sits in the section list; the thread is a centred column (at most
  760 px); the composer is a card with the model chip, options and route; the send button is the
  inverted primary.
- **Activity / Peers**: the bar chart and share meter from the earlier revision stay, drawn in the
  neutral greys with the blue accent for the highlighted series.
- **Dialogs, menus, tooltips**: card surface, 12 px radius, `shadow-sm`, 150 ms fade.

The monogram avatar from the earlier revision is dropped: in Mono, models are named by text, not
glyphs.

### Component polish and the collapsible sidebar (owner, after the review of every page)

- **One sidebar: rail + panel (owner chose option 2 of five mocks; this replaces the labelled
  sidebar above).** The approved mock is `.loupe/references/hllm-mono/sidebar-options.html`,
  option "2 · Rail + panel" (screenshots `sb-2-open-dark.png`, `sb-2-collapsed-dark.png`,
  `sb-2-open-light.png`). From 1024 px:
  - **One surface.** The icon rail (60 px) and the view's panel (about 212 px) share the chrome
    background, with no rule between them, and one 56–58 px header line that runs across both: the
    logo in the rail's cell, the view's name in the panel's cell. They read as one piece.
  - **Rail**: the logo at the top; each view as an icon (40 px item, blue marker and glow on the active
    one, the attention dot, the tooltip with the view's name); at the foot, from top to bottom, the
    round **light/dark toggle**, and the **Settings cog** (the version is the panel's alone, at its foot). The toggle is the
    existing theme control restyled: it shows the current theme's icon (sun, moon, or monitor for
    System), its tooltip names it, and a click moves to the next as the theme button does now.
  - **Panel**: the view's name at the top with the **collapse chevron at the top right**; the view's
    caption and its sections (the filters, tabs, conversations or controls already placed there); the
    system card at the foot; and the full version (`µSwarm v3.2.0`) at the very bottom.
  - **Collapsed**: the panel folds away (width and opacity, 220 ms, none under reduced motion) and the
    **expand chevron sits at the top of the rail**, under the logo. The view's sections then show as
    chips in a strip above the list, so nothing is lost.
  - The choice is kept per browser (`SIDEBAR_KEY`) and applied before paint; without one, the panel is
    open at 1280 px and wider and folded from 1024 to 1279 px.
  - Settings is a **cog** in Studio (a new `cog` icon in `components/icon.ts`); Classic keeps its icon.
  - Classic does not change: none of this exists outside `:root[data-design="studio"]`.
- **The panel is as wide as its owner drags it** (owner, after the desktop app: "this should fit
  properly and the sidebar is resizeable"). Its right edge is a window splitter
  (`wireEdgeSplitter` in `components/splitter.ts`: `role="separator"`, vertical, arrow keys step 16 px,
  Home and End go to its narrowest and widest, a double click or Enter goes back to the default):
  between 184 and 360 px, never so wide that the view beside it falls under 420 px, kept per
  browser (`PANEL_WIDTH_KEY`, `uswarm_panel_width`); dragged well under its narrowest it folds.
  Whatever its width, everything in it fits: words wrap or end with "…", a conversation shows its
  actions only when hovered, focused or open, and no control runs past its edge. Studio only.
- **Callouts** carry a tone: neutral (information), amber (warning), red (error), each with its icon.
  Information is never drawn as a warning.
- **Section lists are never empty**: each view's existing controls are placed there (Get Models: sources,
  formats, Sync magnets, Paste magnet; GPU Pool: Privacy and Lend GPU; Friends & Devices: New private
  group, Connect or join).
- **Inspector forms**: label above field, fields side by side where there are two, the action on the
  same line, help text full width.
- **Code block**: a framed mono well that scrolls sideways under a fade, with Copy in its header.
- **Actions in table rows**: quiet (icon and label, muted until the row is hovered or selected).
- **Segmented controls in rows**: one font, 24 px high, one clear pressed pill.
- **Menus**: raised panel, 32 px items, a soft hover wash, mono key hints at the right, dividers.
- **Dialogs**: 16 px title, 24 px padding, actions right-aligned in a footer, blurred backdrop.
- **Inline create forms**: a proper row, field and buttons 32 px.
- **Checkboxes and selects**: a 16 px rounded checkbox with a blue fill; selects cut long text with
  "…" and show it whole in their tooltip.
- **Inspector empty state**: an icon in a soft circle, a short headline and one line.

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
