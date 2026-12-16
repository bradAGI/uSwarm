// The filters of the models on the network (src/shared/ui/explore.ts), in Models → On the network.
import { compactCredits } from '../../shared/economy/money.ts';
import { UNKNOWN_LEVEL } from '../../shared/models/quantization.ts';
import { catalogCapabilities, catalogQuantizations, DEFAULT_FILTERS, EXPLORE_SORTS, highestOutputPrice, OTHER_LEVEL, SIZE_BUCKETS } from '../../shared/ui/explore.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { getState, update } from '../../store/store.ts';
import { button } from '../../components/button.ts';
import { placeMenu } from '../../components/context-menu.ts';
import { icon } from '../../components/icon.ts';
import { $, part, setHtml } from '../../components/dom.ts';
import { BYTES_PER_GB } from './model-facts.ts';
import { changeModelView, closeAllMenus } from './model-table.ts';
import { renderModels } from './models-view.ts';
import { checkbox } from '../../components/switch.ts';

const EXPLORE_SORT_NAMES = {
  popular: ['Popular', 'Most answers on the receipts your node holds, its own and those it learned from peers'],
  cheapest: ['Lowest cost', 'Lowest rate in Swarm Points per million tokens written, then read'],
  fastest: ['Fastest', 'Most tokens per second any provider wrote for you, then the quickest first token'],
};
const CAPABILITY_NAMES = { chat: 'Chat', completions: 'Completions', embeddings: 'Embeddings', tools: 'Tools', images: 'Images' };

const levelName = level => ({ [OTHER_LEVEL]: 'Other', [UNKNOWN_LEVEL]: 'Not stated' })[level] ?? level.toUpperCase();
const gigabytes = bytes => `${bytes / BYTES_PER_GB} GB`;
const sizeBucketName = ({ min, max }: { min?: number; max?: number }) => (min === undefined ? `Under ${gigabytes(max)}` : max === undefined ? `Over ${gigabytes(min)}` : `${gigabytes(min)} to ${gigabytes(max)}`);
export const connectionsKnown = () => getState().node.peers.some(peer => Object.hasOwn(peer, 'connection'));

export function closeFilterPopovers(exceptId = '') {
  for (const menu of $('network-filters').querySelectorAll<HTMLElement>('.filter-pop-menu')) {
    const keep = menu.id === exceptId;
    menu.hidden = !keep;
    const btn = $('network-filters').querySelector(`[data-pop="${menu.id}"]`);
    btn?.setAttribute('aria-expanded', String(keep));
  }
}

// The price slider is given numbers, which the browser writes as text.
type NumberSlider = Omit<HTMLInputElement, 'max' | 'value'> & { max: string | number; value: string | number };

export function renderNetworkFilters() {
  part('explore-capabilities').html = catalogCapabilities(getState().catalog).map((capability: string) =>
    checkbox({ data: { capability }, checked: getState().exploreFilters.capabilities.includes(capability), label: CAPABILITY_NAMES[capability] ?? capability, tip: `Only models that can do ${(CAPABILITY_NAMES[capability] ?? capability).toLowerCase()}` })).join('') || '<span class="muted">None listed</span>';
  part('explore-sizes').html = SIZE_BUCKETS.map(bucket => checkbox({ data: { size: bucket.key }, checked: getState().exploreFilters.sizes.includes(bucket.key), label: sizeBucketName(bucket), tip: `Only models ${sizeBucketName(bucket).toLowerCase()}` })).join('');
  part('explore-quantizations').html = catalogQuantizations(getState().catalog).map(level =>
    checkbox({ data: { quantization: level }, checked: getState().exploreFilters.quantizations.includes(level), label: levelName(level), tip: `Only copies quantized as ${levelName(level)}` })).join('') || '<span class="muted">None listed</span>';
  const highest = highestOutputPrice(getState().catalog);
  const slider = $('explore-price') as unknown as NumberSlider;
  slider.max = highest;
  slider.value = Math.min(getState().exploreFilters.maxOutputPrice ?? highest, highest);
  $('explore-price-value').textContent = getState().exploreFilters.maxOutputPrice === null ? 'Any' : `Up to ${compactCredits(getState().exploreFilters.maxOutputPrice)}`;
  for (const box of $('network-filters').querySelectorAll<HTMLInputElement>('[data-flag]')) {
    box.checked = getState().exploreFilters[box.dataset.flag];
    const pill = box.closest<HTMLElement>('.filter-pill');
    if (pill) pill.dataset.active = String(box.checked);
  }
  const setPopLabel = (id, base, active) => {
    const btn = $('network-filters').querySelector<HTMLElement>(`[data-pop="${id}"]`);
    if (!btn) return;
    btn.dataset.active = String(Boolean(active));
    setHtml(btn, `${esc(active ? `${base}: ${active}` : base)}${icon('chevronDown')}`);
  };
  setPopLabel('pop-capabilities', 'Capabilities', getState().exploreFilters.capabilities.length ? getState().exploreFilters.capabilities.length : '');
  setPopLabel('pop-quant', 'Quant', getState().exploreFilters.quantizations.length ? getState().exploreFilters.quantizations.map(levelName).join(', ') : '');
  setPopLabel('pop-price', 'Price', getState().exploreFilters.maxOutputPrice !== null ? `≤ ${compactCredits(getState().exploreFilters.maxOutputPrice)}` : '');
  setPopLabel('pop-size', 'Size', getState().exploreFilters.sizes.length ? getState().exploreFilters.sizes.length : '');
  const licActive = getState().exploreFilters.sharing || getState().exploreFilters.paidServing || !getState().exploreFilters.unknownLicense;
  setPopLabel('pop-license', 'License', licActive ? 'Filtered' : '');
  // A phone-sized window folds the filters behind one button that counts those in use.
  const inUse = $('network-filter-pills').querySelectorAll('[data-active="true"]').length;
  $('network-filters-count').textContent = inUse ? `Filters (${inUse})` : 'Filters';
  part('explore-sorts').html = EXPLORE_SORTS.map(sort =>
    button({ label: EXPLORE_SORT_NAMES[sort][0], kind: 'bare', pressed: !getState().modelView.sort && sort === getState().exploreSort, tip: EXPLORE_SORT_NAMES[sort][1], data: { sort } })).join('');
}

export function changeExploreFilters(change) {
  update({ exploreFilters: { ...getState().exploreFilters, ...change } });
  renderModels();
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountNetworkFilters() {
  $('network-filters-toggle').addEventListener('click', e => {
    const open = $('network-filters').classList.toggle('filter-bar--open');
    (e.currentTarget as HTMLElement).setAttribute('aria-expanded', String(open));
  });
  $('network-filters').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const pop = e.target.closest<HTMLElement>('[data-pop]');
    if (pop) {
      const id = pop.dataset.pop;
      const opening = $(id).hidden;
      closeAllMenus();
      if (opening) {
        closeFilterPopovers(id);
        const rect = pop.getBoundingClientRect();
        placeMenu($(id), rect.left, rect.bottom + 4);
      }
      return;
    }
    const sort = e.target.closest<HTMLElement>('#explore-sorts [data-sort]')?.dataset.sort;
    if (sort) {
      update({ exploreSort: sort });
      if (getState().modelView.sort) changeModelView({ sort: null, descending: false });
      else renderModels();
    }
  });
  $('network-filters').addEventListener('input', (e: Event & { target: HTMLInputElement }) => {
    const box = e.target;
    if (box.id === 'explore-price') {
      const price = Number(box.value);
      return changeExploreFilters({ maxOutputPrice: price >= highestOutputPrice(getState().catalog) ? null : price });
    }
    const toggled = (list, value) => (box.checked ? [...list, value] : list.filter(item => item !== value));
    if (box.dataset.capability) changeExploreFilters({ capabilities: toggled(getState().exploreFilters.capabilities, box.dataset.capability) });
    else if (box.dataset.size) changeExploreFilters({ sizes: toggled(getState().exploreFilters.sizes, box.dataset.size) });
    else if (box.dataset.quantization) changeExploreFilters({ quantizations: toggled(getState().exploreFilters.quantizations, box.dataset.quantization) });
    else if (box.dataset.flag) changeExploreFilters({ [box.dataset.flag]: box.checked });
  });
  $('explore-clear').addEventListener('click', () => {
    ($('list-search') as HTMLInputElement).value = '';
    closeFilterPopovers();
    changeExploreFilters({ ...DEFAULT_FILTERS });
  });
}
