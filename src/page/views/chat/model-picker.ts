// Chat: choosing the model a conversation talks to, and the chat's options.
import { TRUST_SCOPES, trustAllows, trustRank } from '../../shared/protocol/trust-scope.ts';
import type { TrustScope } from '../../shared/protocol/trust-scope.ts';
import { isListingId } from '../../shared/models/listings.ts';
import { engineHost, shareState } from '../../shared/models/model-status.ts';
import { acceptedSampling, acceptsImages, acceptsThinking, conversationModel, revokeChatApproval, typedSampling } from '../../shared/ui/conversations.ts';
import type { SamplingField } from '../../shared/ui/conversations.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, plural, priceText } from '../../lib/format.ts';
import { currentChat, saveChats } from '../../store/conversations.ts';
import { allModels, chatListings, chatModels, chatTargets } from '../../store/selectors.ts';
import { getState } from '../../store/store.ts';
import { hidePoolRowMenu } from '../gpu-pool/pool-controls.ts';
import { poolPaneControl, groupsPaneControl } from '../gpu-pool/pool-models.ts';
import { button } from '../../components/button.ts';
import { $, part } from '../../components/dom.ts';
import { formatOf, placeOf } from '../models/model-facts.ts';
import { leastBits } from '../models/model-pane.ts';
import { hideColumnMenu, isFsPath, nameHtml, nameText, shownName } from '../models/model-table.ts';
import { hideRowMenu } from '../models/row-menu.ts';
import { closeFilterPopovers } from '../models/network-filters.ts';
import { hidePeerColumnMenu } from '../peers/peers-view.ts';
import { discoverPaneControl, modelsPaneControl, peersPaneControl } from '../shell/sidebar.ts';
import { renderAttachments } from './attachments.ts';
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
    return model.cluster.shielded ? 'a split GPU pool (helpers process activations and can reconstruct text)' : 'a GPU pool (helpers receive prompts and replies)';
  }
  if (model.cluster) return 'a cluster of machines';
  const host = engineHost(model.source);
  return host ? `an engine on ${host}` : null;
}

const TRUST_LABELS: Record<TrustScope, string> = {
  local: 'This device',
  own: 'My devices',
  groups: 'Friends & Groups',
  public: 'Anyone',
};

function peerTrustTier(peerId: string, node): TrustScope {
  const own: string[] = node?.settings?.own_machines ?? [];
  if (own.includes(peerId)) return 'own';
  const groups = node?.groups ?? [];
  if (groups.some(g => Array.isArray(g.members) && g.members.some(m => m.peer_id === peerId))) return 'groups';
  return 'public';
}

export function modelTrustTier(model, node = getState().node): TrustScope {
  if (!model) return 'local';
  if (!model.local) {
    if (model.listing && Array.isArray(model.copies)) {
      const tiers = model.copies.map(copy => modelTrustTier(copy, node));
      return tiers.length ? tiers.reduce((narrowest, t) => (trustRank(t) < trustRank(narrowest) ? t : narrowest), 'public' as TrustScope) : 'public';
    }
    return 'public';
  }
  if (model.listing && Array.isArray(model.copies)) {
    const locals = model.copies.filter(copy => copy.local);
    return locals.length ? locals.reduce((narrowest, c) => {
      const t = modelTrustTier(c, node);
      return trustRank(t) < trustRank(narrowest) ? t : narrowest;
    }, 'public' as TrustScope) : 'local';
  }
  if (model.cluster?.mode === 'pipeline-coop') {
    return model.cluster.head_peer_id ? peerTrustTier(model.cluster.head_peer_id, node) : 'public';
  }
  if (model.cluster?.helpers?.length) {
    return model.cluster.helpers.reduce((widest: TrustScope, h) => {
      const t = peerTrustTier(h.peer_id, node);
      return trustRank(t) > trustRank(widest) ? t : widest;
    }, 'local' as TrustScope);
  }
  return engineHost(model.source) ? 'own' : 'local';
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
  $('chat-model').dataset.tip = selected ? `Choose the model to chat with (now ${nameText(selected)})` : 'Choose the model to chat with';

  const option = (m, meta) => button({
    kind: 'bare',
    className: 'picker-option',
    tip: `Chat with ${nameText(m)}`,
    data: { modelId: m.model_id },
    attributes: { role: 'option', 'aria-selected': String(m.model_id === selected?.model_id) },
    html: `
      <span class="picker-name">${nameHtml(m)}</span>
      <span class="picker-meta">${esc(meta)}</span>
    `,
  });
  const fileMeta = m => [privacyBadge(m), formatOf(m), fmtSize(m.file_bytes), !m.verified && 'not verified', ...(m.local ? [shareState(m).text] : [m.source, `${priceText(m.price)} per M`])].filter(Boolean).join(' · ');
  const group = (title, list, meta) => (list.length ? `<h3>${esc(title)}</h3>${list.map(m => option(m, meta(m))).join('')}` : '');
  part('model-menu').html = group('Any copy', chatListings(), listing => listingMeta(listing, leastBits.get(listing.model_id)))
    + [...new Set(models.filter(model => model.local).map(placeOf))].map(place => group(`On ${place}`, models.filter(model => model.local && placeOf(model) === place), fileMeta)).join('')
    + group('On the network', models.filter(model => !model.local), fileMeta)
    || `<p class="picker-empty">${NO_MODEL_NOTICE}</p>`;

  const trustSel = $<HTMLSelectElement>('chat-trust');
  const trustScope: TrustScope = TRUST_SCOPES.includes(conversation.trust_scope) ? conversation.trust_scope : 'public';
  if (trustSel) trustSel.value = trustScope;
  const trustBlocked = selected && !trustAllows(trustScope, modelTrustTier(selected));
  const where = !selected
    ? (getState().node.managed_engine?.installed ? 'llama-server installed · no model running yet' : 'No engine or peer serves a model')
    : trustBlocked
      ? `Blocked by chat lock (${TRUST_LABELS[trustScope]}) — switch model or widen lock`
      : selected.local ? privacyBadge(selected) : `Network peer · ${selected.listing ? plural(selected.providers, 'peer') : selected.source} · receives chat history`;
  const servedAs = selected && shownName(selected).served_as;
  $('chat-status').textContent = [where, servedAs && !isFsPath(servedAs) && servedAs, selected?.listing && conversation.min_bits_per_weight !== undefined && bitsText(conversation.min_bits_per_weight)].filter(Boolean).join(' · ');
  $('chat-status').dataset.tone = !selected ? '' : trustBlocked ? 'warn' : (selected.local ? 'ok' : 'peer');

  part('chat-route').html = ['<option value="">Balanced</option>', ...getState().node.route_sorts.map(sort => `<option value="${esc(sort)}">${esc(ROUTE_NAMES[sort] ?? sort)}</option>`)].join('');
  ($('chat-route') as HTMLSelectElement).value = getState().node.route_sorts.includes(conversation.route) ? conversation.route : '';
  // A model on this device answers here first, whatever the route: there is no peer to choose.
  const here = !selected || selected.local;
  ($('chat-route') as HTMLSelectElement).disabled = here;
  $('chat-route').parentElement.hidden = here;
  $('chat-route').dataset.tip = here ? 'Answered by your own engine: no peer is chosen' : 'How the peer that answers is chosen';
  // Images can be attached only for a model that takes them (src/shared/ui/conversations.ts, acceptsImages).
  const images = acceptsImages(selected);
  $('chat-attach').hidden = !images;
  renderAttachments(images);
  // The Thinking switch only for a model known to reason (acceptsThinking).
  const thinks = acceptsThinking(selected);
  $('chat-thinking').closest('label').hidden = !thinks;
  $('chat-thinking-hint').hidden = !thinks;
  renderSampling();
}

// The field of each sampling setting in the Options popover.
const SAMPLING_INPUTS: Record<SamplingField, string> = {
  temperature: 'chat-temperature', top_p: 'chat-top-p', frequency_penalty: 'chat-frequency-penalty',
  presence_penalty: 'chat-presence-penalty', seed: 'chat-seed', stop: 'chat-stop-sequences',
};

// Shows the sampling settings the chosen model honors (acceptedSampling), each with what the open
// conversation set; a field being typed in is left as it is.
export function renderSampling() {
  const conversation = currentChat();
  const accepted = acceptedSampling(chatModel());
  $('chat-sampling').hidden = !accepted.length;
  for (const [field, id] of Object.entries(SAMPLING_INPUTS)) {
    const input = $<HTMLInputElement>(id);
    input.closest('label').hidden = !accepted.includes(field as SamplingField);
    if (document.activeElement === input) continue;
    const value = conversation.sampling?.[field];
    input.value = value === undefined ? '' : field === 'stop' ? value.join('\n') : String(value);
    input.removeAttribute('aria-invalid');
  }
}

// Keeps what is typed into a sampling field on the open conversation; empty, or out of range, sets nothing.
function storeSampling(field: SamplingField, input: HTMLInputElement | HTMLTextAreaElement) {
  const conversation = currentChat();
  const value = typedSampling(field, input.value);
  const sampling = { ...conversation.sampling };
  if (value === undefined) delete sampling[field];
  else sampling[field] = value;
  if (Object.keys(sampling).length) conversation.sampling = sampling;
  else delete conversation.sampling;
  if (value === undefined && input.value.trim() !== '') input.setAttribute('aria-invalid', 'true');
  else input.removeAttribute('aria-invalid');
  saveChats();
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

// The model menu is a listbox (https://www.w3.org/WAI/ARIA/apg/patterns/listbox/): opening it puts
// the keyboard on the chosen model, the arrow keys, Home and End move between models, Enter or a
// click picks one, and Escape closes it and gives the keyboard back to the chip.
const menuOptions = () => [...$('model-menu').querySelectorAll<HTMLElement>('[role="option"]')];
export function showModelMenu(open, { focus = false } = {}) {
  const wasOpen = !$('model-menu').hidden;
  $('model-menu').hidden = !open;
  $('chat-model').setAttribute('aria-expanded', String(open));
  if (open && focus) (menuOptions().find(option => option.getAttribute('aria-selected') === 'true') ?? menuOptions()[0])?.focus();
  if (!open && wasOpen && focus) $('chat-model').focus();
}

// The Options popover, a non-modal dialog: Escape or a click outside closes it.
function showOptions(open, { focus = false } = {}) {
  const pop = $('chat-options-pop');
  if (pop.hidden === !open) return;
  if (!open) sanitizeMaxTokens();
  pop.hidden = !open;
  $('chat-options-btn').setAttribute('aria-expanded', String(open));
  if (open && focus) $($('chat-thinking').closest('label').hidden ? 'chat-max-tokens' : 'chat-thinking').focus();
  if (!open && focus) $('chat-options-btn').focus();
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
  $('chat-model').addEventListener('click', e => showModelMenu($('model-menu').hidden, { focus: e.detail === 0 }));
  $('chat-model').addEventListener('keydown', e => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    showModelMenu(true, { focus: true });
  });
  $('model-menu').addEventListener('keydown', e => {
    const options = menuOptions();
    const at = options.indexOf(document.activeElement as HTMLElement);
    const next = ({ ArrowDown: Math.min(options.length - 1, at + 1), ArrowUp: Math.max(0, at - 1), Home: 0, End: options.length - 1 })[e.key];
    if (next !== undefined) {
      e.preventDefault();
      options[next]?.focus();
    } else if (e.key === 'Escape') {
      e.stopPropagation();
      showModelMenu(false, { focus: true });
    } else if (e.key === 'Tab') showModelMenu(false);
  });
  $('chat-max-tokens').addEventListener('change', sanitizeMaxTokens);
  for (const [field, id] of Object.entries(SAMPLING_INPUTS)) {
    $(id).addEventListener('input', (e: Event & { target: HTMLInputElement }) => storeSampling(field as SamplingField, e.target));
    $(id).addEventListener('blur', renderSampling);
  }
  $('chat-max-tokens').addEventListener('blur', sanitizeMaxTokens);
  $('chat-options-btn').addEventListener('click', e => {
    e.stopPropagation();
    showOptions($('chat-options-pop').hidden, { focus: e.detail === 0 });
  });
  $('chat-options-pop').addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    e.stopPropagation();
    showOptions(false, { focus: true });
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
    if (!e.target.closest('.composer-opt-wrap')) showOptions(false);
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
    // In the chat, / goes to the search box of the conversations, opening the list over a narrow chat.
    if (e.key === '/' && getState().currentView === 'chat' && !e.target.closest('input, textarea, select, [contenteditable]')) {
      e.preventDefault();
      if (matchMedia('(max-width: 1023px)').matches) showConversationList(true);
      else if ($('chat-list').classList.contains('collapsed')) $('chat-list-toggle').click();
      ($('chat-search') as HTMLInputElement).focus();
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'n' && getState().currentView === 'chat') {
      e.preventDefault();
      $('chat-new').click();
    }
    if (e.key !== 'Escape') return;
    showModelMenu(false, { focus: !$('model-menu').hidden });
    showOptions(false, { focus: !$('chat-options-pop').hidden });
    showConversationList(false);
    hideColumnMenu(true);
    hidePeerColumnMenu(true);
    hideRowMenu(true);
    hidePoolRowMenu(true);
    closeFilterPopovers();
  });
}
