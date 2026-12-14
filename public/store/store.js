// The page's state: what the node pushed last (`node`, with the models and rows worked out from
// it) and the page's own state that more than one view reads. Views read it with getState() and
// change it only through update() or the actions; subscribe() is told of every change with the
// patch that made it. update() applies a patch at once, and returns it.
import { needsAttention } from '../lib/models/model-status.ts';
import { DEFAULT_FILTERS, EXPLORE_SORTS } from '../lib/ui/explore.ts';
import { DISCOVER_COLUMNS } from '../lib/ui/table-sort.ts';
import { DISCOVER_VIEW_KEY, storage } from './storage.js';

const state = {
  // The state the node pushed last, null until the first push.
  node: null,
  // Worked out from `node` at each push (store/actions/node.js, store/selectors.js).
  models: [],
  rows: [],
  // What needs the owner's attention, worked out once for each state the node pushes (lib/model-status.js).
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
  exploreFilters: { ...DEFAULT_FILTERS },
  exploreSort: EXPLORE_SORTS[0],
  // The row of the list being renamed or waiting for its delete to be confirmed: { id, mode }.
  rowEdit: null,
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

const listeners = new Set();

export const getState = () => state;

export function subscribe(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

// `change` is a patch, or a function of the state that returns one.
export function update(change) {
  const patch = typeof change === 'function' ? change(state) : change;
  Object.assign(state, patch);
  for (const listener of listeners) listener(state, patch);
  return patch;
}
