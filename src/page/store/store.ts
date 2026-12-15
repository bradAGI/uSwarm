// The page's state: what the node pushed last (`node`, with the models and rows worked out from
// it) and the page's own state that more than one view reads. Views read it with getState() and
// change it only through update() or the actions; subscribe() is told of every change with the
// patch that made it. update() applies a patch at once, and returns it.
import { needsAttention } from '../shared/models/model-status.ts';
import { DEFAULT_FILTERS, EXPLORE_SORTS } from '../shared/ui/explore.ts';
import { DISCOVER_COLUMNS } from '../shared/ui/table-sort.ts';
import { DISCOVER_VIEW_KEY, storage } from './storage.ts';

// The state the node pushes on /api/events, whose shape is `NodeState` in
// src/shared/protocol/node-state.ts. The views read it field by field, some more loosely than that
// type says, so the store holds it loosely until they are typed against it.
export interface NodeState {
  [key: string]: any;
}

// A table's sort: the column's key (null for the default order) and its direction.
export interface TableView {
  sort: string | null;
  descending: boolean;
}

// The row being renamed or waiting for its delete to be confirmed.
export interface RowEdit {
  id: string;
  mode: string;
}

export interface PageState {
  node: NodeState | null;
  models: any[];
  rows: any[];
  attention: any;
  catalog: any[];
  modelsQuery: string;
  peersQuery: string;
  swarmsQuery: string;
  currentView: string;
  modelFilter: string;
  settingsSection: string;
  creditsTab: string;
  pulling: any;
  starterError: string;
  shareStarter: boolean;
  selectedKey: string;
  modelTab: string;
  apiRoute: string | null;
  modelView: any;
  modelsNotice: string;
  discoverHasMore: boolean;
  discoverLoadingMore: boolean;
  discoverQuery: string;
  discoverSource: string;
  discoverFormat: string;
  discoverSort: string;
  discoverLoaded: boolean;
  discoverLoading: boolean;
  discoverError: string;
  discoverNotice: string;
  discoverSelected: string | null;
  discoverRevision: string;
  discoverTab: string;
  discoverWantedMode: boolean;
  discoverView: TableView;
  filesView: TableView;
  modelsError: string;
  sharingBusy: boolean;
  exploreFilters: any;
  exploreSort: any;
  chatSaveIssue: 'limit' | 'changed' | 'unreadable' | 'conflict' | 'storage' | null;
  rowEdit: RowEdit | null;
  editingLastMessage: boolean;
  pinnedToEnd: boolean;
  detectedEngines: any[];
  pairDrawerOpen: boolean;
  pairDismissedCode: string | null;
  selectedPoolRepo: string;
  pendingChatPoolRepo: string;
  selectedSwarmId: string;
  welcomeStep: number;
}

// A change to the state: a patch, or a function of the state that returns one.
export type StatePatch = Partial<PageState>;
export type StateChange = StatePatch | ((state: PageState) => StatePatch);
export type StateListener = (state: PageState, patch: StatePatch) => void;

const state: PageState = {
  // The state the node pushed last, null until the first push.
  node: null,
  // Worked out from `node` at each push (src/page/store/actions/node.ts, src/page/store/selectors.ts).
  models: [],
  rows: [],
  // What needs the owner's attention, worked out once for each state the node pushes (src/shared/models/model-status.ts).
  attention: needsAttention([]),
  catalog: [],
  // The page's own state that more than one view reads.
  // Quick-filter query typed in the toolbar, kept per view (`models` or `peers`).
  modelsQuery: '',
  peersQuery: '',
  swarmsQuery: '',
  currentView: 'chat',
  modelFilter: 'all',
  settingsSection: 'general',
  creditsTab: 'activity',
  pulling: null,
  starterError: '',
  // Whether the model about to be downloaded is to be offered to peers: private, like any model, unless the owner says so.
  shareStarter: false,
  // The selected row of the Models list, by `rowKey`.
  selectedKey: '',
  modelTab: 'general',
  // Route chosen for the API snippet tab, null for balanced.
  apiRoute: null,
  modelView: null,
  modelsNotice: '',
  discoverHasMore: false,
  discoverLoadingMore: false,
  discoverQuery: '',
  discoverSource: 'all',
  discoverFormat: 'all',
  discoverSort: 'downloads',
  discoverLoaded: false,
  discoverLoading: false,
  discoverError: '',
  discoverNotice: '',
  discoverSelected: null, // repo string or swarm_model_id
  discoverRevision: 'main',
  discoverTab: 'files',
  discoverWantedMode: false,
  discoverView: (() => {
    const saved = storage.read(DISCOVER_VIEW_KEY, null);
    const valid = DISCOVER_COLUMNS.some(c => c.key === saved?.sort);
    return { sort: valid ? saved.sort : null, descending: saved?.descending === true };
  })(),
  filesView: { sort: 'name', descending: false },
  // Transient sharing error banner on Models, alongside moderation halt alerts.
  modelsError: '',
  sharingBusy: false,
  exploreFilters: { ...DEFAULT_FILTERS },
  exploreSort: EXPLORE_SORTS[0],
  // The row of the list being renamed or waiting for its delete to be confirmed: { id, mode }.
  rowEdit: null,
  chatSaveIssue: null,
  editingLastMessage: false,
  // Whether the newest text is in view. A reader who has scrolled up is left where they are.
  pinnedToEnd: true,
  // Engines are chosen from what is running, not typed: the scan found these.
  detectedEngines: [],
  pairDrawerOpen: false,
  pairDismissedCode: null,
  selectedPoolRepo: '',
  pendingChatPoolRepo: '',
  selectedSwarmId: 'public',
  welcomeStep: 1,
};

const listeners = new Set<StateListener>();

export const getState = (): PageState => state;

export function subscribe(listener: StateListener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

// `change` is a patch, or a function of the state that returns one.
export function update(change: StateChange): StatePatch {
  const patch = typeof change === 'function' ? change(state) : change;
  Object.assign(state, patch);
  for (const listener of listeners) listener(state, patch);
  return patch;
}
