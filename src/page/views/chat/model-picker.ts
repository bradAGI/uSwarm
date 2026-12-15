// Chat: choosing the model a conversation talks to, and the chat's options.
import { isListingId } from '../../shared/models/listings.ts';
import { engineHost, shareState } from '../../shared/models/model-status.ts';
import { conversationModel, revokeChatApproval } from '../../shared/ui/conversations.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, plural, priceText } from '../../lib/format.ts';
import { currentChat, saveChats } from '../../store/conversations.ts';
import { allModels, chatListings, chatModels, chatTargets } from '../../store/selectors.ts';
import { getState } from '../../store/store.ts';
import { hidePoolRowMenu } from '../gpu-pool/pool-controls.ts';
import { poolPaneControl, groupsPaneControl } from '../gpu-pool/pool-models.ts';
import { $, part } from '../../components/dom.ts';
import { formatOf, placeOf } from '../models/model-facts.ts';
import { leastBits } from '../models/model-pane.ts';
import { hideColumnMenu, isFsPath, nameHtml, nameText, shownName } from '../models/model-table.ts';
import { hideRowMenu } from '../models/row-menu.ts';
import { closeFilterPopovers } from '../models/network-filters.ts';
import { hidePeerColumnMenu } from '../peers/peers-view.ts';
import { discoverPaneControl, modelsPaneControl, peersPaneControl } from '../shell/sidebar.ts';
import { NO_MODEL_NOTICE, showConversationList } from './conversation-list.ts';

// --- The model ---
// What a conversation talks to, out of the models and listings that can answer.
export const chatModel = (conversation = currentChat()) => conversationModel(conversation, chatTargets());

// A node can call a LAN engine or a GPU pool in local mode. Only a loopback engine
// without helpers is described as running entirely on this device.
export function offDeviceDestination(model): string | null {
  if (!model.local) return 'a network peer';
  if (model.listing) {
    const places = model.copies.filter(copy => copy.local).map(offDeviceDestination).filter(Boolean);
    return [...new Set(places)].join(' or ') || null;
  }
  if (model.cluster?.mode === 'pipeline-coop') return 'a GPU pool hosted by a peer';
  if (model.cluster?.mode === 'pipeline') {
    return model.cluster.shielded ? 'a shielded GPU pool (helpers process intermediate data)' : 'a GPU pool (helpers may see prompts)';
  }
  if (model.cluster) return 'a cluster of machines';
  const host = engineHost(model.source);
  return host ? `an engine on ${host}` : null;
}

const privacyBadge = model => offDeviceDestination(model) ?? 'This device';

// The routes the node offers by name; Balanced, the node's own order, is sending none.
export const ROUTE_NAMES = { price: 'Cheapest', throughput: 'Fastest', latency: 'Quickest first token' };

const bitsText = bits => `${Number(bits.toFixed(1))}-bit or more`;

// What the picker says of a listing: how many copies, where it is answered, and the least precision asked for.
const listingMeta = (listing, least) => [
  `Any of ${listing.copies.filter(copy => copy.local === listing.local).length} copies`,
  listing.local ? privacyBadge(listing) : plural(listing.providers, 'peer'),
  least !== undefined && bitsText(least),
].filter(Boolean).join(' · ');

// Lists everything that can answer, listings of several copies first, and reports the state of
// the open conversation's choice, with the route it asks for where peers answer it.
export function renderModelPicker() {
  const conversation = currentChat();
  const models = chatModels();
  const selected = chatModel();
  // The first local choice may be automatic, so a click handler alone misses it.
  if (selected && conversation.approved_destination !== null && (!offDeviceDestination(selected)
    || (conversation.approved_model && conversation.approved_model !== selected.model_id))) {
    revokeChatApproval(conversation);
    saveChats();
  }
  $('chat-model-name').textContent = selected ? shownName(selected).title : 'No model yet';
  $('chat-model').title = selected ? nameText(selected) : '';

  const option = (m, meta) => `<button type="button" class="picker-option" role="option" data-model-id="${esc(m.model_id)}" aria-selected="${m.model_id === selected?.model_id}" title="${esc(nameText(m))}">
      <span class="picker-name">${nameHtml(m)}</span>
      <span class="picker-meta">${esc(meta)}</span>
    </button>`;
  const fileMeta = m => [privacyBadge(m), formatOf(m), fmtSize(m.file_bytes), !m.verified && 'not verified', ...(m.local ? [shareState(m).text] : [m.source, `${priceText(m.price)} per M`])].filter(Boolean).join(' · ');
  const group = (title, list, meta) => (list.length ? `<h3>${esc(title)}</h3>${list.map(m => option(m, meta(m))).join('')}` : '');
  part('model-menu').html = group('Any copy', chatListings(), listing => listingMeta(listing, leastBits.get(listing.model_id)))
    + [...new Set(models.filter(model => model.local).map(placeOf))].map(place => group(`On ${place}`, models.filter(model => model.local && placeOf(model) === place), fileMeta)).join('')
    + group('On the network', models.filter(model => !model.local), fileMeta)
    || `<p class="picker-empty">${NO_MODEL_NOTICE}</p>`;

  const where = !selected
    ? (getState().node.managed_engine?.installed ? 'llama-server installed · no model running yet' : 'No engine or peer serves a model')
    : selected.local ? privacyBadge(selected) : `Network peer · ${selected.listing ? plural(selected.providers, 'peer') : selected.source} · receives chat history`;
  const servedAs = selected && shownName(selected).served_as;
  $('chat-status').textContent = [where, servedAs && !isFsPath(servedAs) && servedAs, selected?.listing && conversation.min_bits_per_weight !== undefined && bitsText(conversation.min_bits_per_weight)].filter(Boolean).join(' · ');
  $('chat-status').dataset.tone = selected ? (selected.local ? 'ok' : 'peer') : '';

  part('chat-route').html = ['<option value="">Balanced</option>', ...getState().node.route_sorts.map(sort => `<option value="${esc(sort)}">${esc(ROUTE_NAMES[sort] ?? sort)}</option>`)].join('');
  ($('chat-route') as HTMLSelectElement).value = getState().node.route_sorts.includes(conversation.route) ? conversation.route : '';
  // A model on this device answers here first, whatever the route: there is no peer to choose.
  const here = !selected || selected.local;
  ($('chat-route') as HTMLSelectElement).disabled = here;
  $('chat-route').parentElement.hidden = here;
  $('chat-route').title = here ? 'Answered by your own engine: no peer is chosen' : 'How the peer that answers is chosen';
}

// Has the open conversation talk to a model or a listing (`target`, its id). A listing is asked
// for at the least precision chosen for it in the Models view, if any.
export function selectChatModel(target) {
  if (!target) return;
  const conversation = currentChat();
  const entry = isListingId(target)
    ? [...getState().node.local_listings, ...getState().node.network_listings].find(listing => listing.listing_id === target)
    : allModels().find(model => model.model_id === target);
  if (!entry) return;
  Object.assign(conversation, { model_id: target, model_name: entry.name });
  if (isListingId(target) && leastBits.has(target)) conversation.min_bits_per_weight = leastBits.get(target);
  else delete conversation.min_bits_per_weight;
  saveChats();
  renderModelPicker();
}

export function showModelMenu(open) {
  $('model-menu').hidden = !open;
  $('chat-model').setAttribute('aria-expanded', String(open));
}

export function sanitizeMaxTokens() {
  const field = $('chat-max-tokens') as HTMLInputElement;
  if (!field) return 2048;
  const rawMax = Math.floor(Number(field.value));
  const maxTokens = Number.isFinite(rawMax) && rawMax >= 1 ? rawMax : 2048;
  if (String(maxTokens) !== field.value) field.value = String(maxTokens);
  return maxTokens;
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountModelPicker() {
  $('chat-model').addEventListener('click', () => showModelMenu($('model-menu').hidden));
  $('chat-max-tokens').addEventListener('change', sanitizeMaxTokens);
  $('chat-max-tokens').addEventListener('blur', sanitizeMaxTokens);
  $('chat-options-btn').addEventListener('click', e => {
    e.stopPropagation();
    const pop = $('chat-options-pop');
    const nextHidden = !pop.hidden;
    if (nextHidden) sanitizeMaxTokens();
    pop.hidden = nextHidden;
    $('chat-options-btn').setAttribute('aria-expanded', String(!pop.hidden));
  });
  $('model-menu').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const option = e.target.closest<HTMLElement>('[data-model-id]');
    if (!option) return;
    showModelMenu(false);
    selectChatModel(option.dataset.modelId);
  });
  // The path is read as the click was made: a row that redrew itself has left the page by now.
  document.addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (!e.target.closest('.picker')) showModelMenu(false);
    if (!e.target.closest('.composer-opt-wrap')) {
      if (!$('chat-options-pop').hidden) sanitizeMaxTokens();
      $('chat-options-pop').hidden = true;
      $('chat-options-btn').setAttribute('aria-expanded', 'false');
    }
    if (!e.target.closest('#column-menu, #models-col-gear')) hideColumnMenu(false);
    if (!e.target.closest('#peer-column-menu, #peers-col-gear')) hidePeerColumnMenu(false);
    if (!e.target.closest('#row-menu')) hideRowMenu(false);
    if (!e.target.closest('#pool-row-menu')) hidePoolRowMenu(false);
    if (!e.target.closest('.filter-pop')) closeFilterPopovers();
    if (!e.composedPath().some(el => el === $('chat-list') || el === $('chat-list-toggle'))) showConversationList(false);
  });
  document.addEventListener('pointerdown', (e: PointerEvent & { target: HTMLElement }) => {
    if (e.button !== 0) return;
    if (!e.target.closest('#row-menu')) hideRowMenu(false);
    if (!e.target.closest('#pool-row-menu')) hidePoolRowMenu(false);
    if (!e.target.closest('#column-menu, #models-col-gear')) hideColumnMenu(false);
    if (!e.target.closest('#peer-column-menu, #peers-col-gear')) hidePeerColumnMenu(false);
  });
  document.addEventListener('keydown', (e: KeyboardEvent & { target: HTMLElement }) => {
    if (e.key === '/' && (getState().currentView === 'models' || getState().currentView === 'peers' || getState().currentView === 'discover') && !e.target.closest('input, textarea, select, [contenteditable]')) {
      e.preventDefault();
      const field = (getState().currentView === 'discover' ? $('discover-search') : $('list-search')) as HTMLInputElement;
      field.focus();
      field.select();
    }
    if (((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'j') && ['models', 'peers', 'discover', 'swarms', 'pool'].includes(getState().currentView)) {
      e.preventDefault();
      ({ models: modelsPaneControl, discover: discoverPaneControl, peers: peersPaneControl, swarms: groupsPaneControl, pool: poolPaneControl })[getState().currentView].toggle();
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'n' && getState().currentView === 'chat') {
      e.preventDefault();
      $('chat-new').click();
    }
    if (e.key !== 'Escape') return;
    showModelMenu(false);
    showConversationList(false);
    hideColumnMenu(true);
    hidePeerColumnMenu(true);
    hideRowMenu(true);
    hidePoolRowMenu(true);
    closeFilterPopovers();
  });
}
