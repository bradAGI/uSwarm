// Friends & Devices: the public network, the owner's own devices and private groups in one table, with their detail pane.
import { createGroup, inviteToGroup, joinGroup, leaveGroup, putGroupModels, removeGroupMember } from '../../store/actions/groups.ts';
import { writeSettings } from '../../store/actions/settings.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { peerName, plural } from '../../lib/format.ts';
import { changeSharing } from '../../store/actions/models.ts';
import { sendRequest } from '../../store/actions/node.ts';
import { allModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { openGroupsConnect } from '../cluster/pairing.ts';
import { saveCluster, showStatusMessage } from '../gpu-pool/pool-controls.ts';
import { machineName, groupsPaneControl } from '../gpu-pool/pool-models.ts';
import { renderGpuPool } from '../gpu-pool/gpu-pool-view.ts';
import { tag } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { copyText } from '../../components/copy-button.ts';
import { emptyState } from '../../components/empty-state.ts';
import { checkboxChoice } from '../../components/switch.ts';
import { stateChip } from '../../components/state-chip.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { icon } from '../../components/icon.ts';
import { sortableHead, sortableTable, sortedRows, wireTableSorts } from '../../components/data-table.ts';
import { numberSort, rankSort, textSort } from '../../shared/ui/table-sort.ts';
import { $, drawnParts, part } from '../../components/dom.ts';
import { nameHtml, shownName } from '../models/model-table.ts';
import { fmtSigned } from '../peers/peers-view.ts';
import { switchActiveNode } from '../shell/device-switcher.ts';
import { switchView } from '../shell/sidebar.ts';
import { checkbox } from '../../components/switch.ts';
import { textInput } from '../../components/form-field.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { qrFigure } from '../../components/qr-figure.ts';
import { openDialog } from '../../components/dialog.ts';

// The list of the public network, the owner's devices and each group. Status sorts what is
// connected first; Models counts "All" (your own devices) above any number.
const STATUS_ORDER = rankSort(['connected', 'ready', 'paused']);
const GROUP_COLUMNS = [
  { key: 'name', label: 'Group', sort: entry => textSort(entry.name) },
  { key: 'access', label: 'Access', head: 'fit', sort: entry => textSort(entry.access) },
  { key: 'joined', label: 'Joined', head: 'fit', title: 'Whether you are on the public network', sort: entry => (entry.joined === null ? null : entry.joined ? 0 : 1) },
  { key: 'online', label: 'Online', head: 'fit num', sort: entry => numberSort(entry.online) },
  { key: 'models', label: 'Models', head: 'fit num', sort: entry => entry.models },
  { key: 'status', label: 'Status', head: 'fit', sort: entry => STATUS_ORDER(entry.status) },
  { key: 'action', label: 'Action', head: 'fit', plain: true },
];
// Connections sort straight ones first.
const CONNECTION_ORDER = rankSort(['direct', 'relayed']);

let groupsPaneTab = 'overview';
let leavingGroup = '';
let invitingGroup = '';
const generatedInvites = new Map();
let savingPublic = false;

function showGroupsPaneTab(tab) {
  groupsPaneTab = tab === 'models' ? 'models' : 'overview';
  for (const btn of $('swarms-pane-tabs').querySelectorAll<HTMLElement>('[data-swarms-pane]')) {
    const active = btn.dataset.swarmsPane === groupsPaneTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  renderSwarmDetail();
}

function renderSwarmDetail() {
  if (!getState().node) return;
  if (getState().selectedSwarmId !== 'public' && getState().selectedSwarmId !== 'devices' && !getState().node.groups.some(g => g.group_id === getState().selectedSwarmId)) {
    update({ selectedSwarmId: 'public' });
  }
  const isPublic = getState().selectedSwarmId === 'public';
  const isDevices = getState().selectedSwarmId === 'devices';
  const group = (isPublic || isDevices) ? null : getState().node.groups.find(g => g.group_id === getState().selectedSwarmId);
  const pubSharedCount = getState().node.engines.flatMap(e => e.models).filter(m => m.shared_publicly).length;
  $('swarms-pane-models-tab').hidden = isDevices;
  $('swarms-pane-models-tab').textContent = isPublic
    ? `Shared models (${pubSharedCount})`
    : `Shared models (${group?.shared_models?.length ?? 0})`;

  if (isDevices) {
    const machines: any[] = getState().node.cluster?.machines ?? [];
    const devRows = machines.length ? sortableTable({ id: 'group-devices-table', columns: [
      { key: 'device', label: 'Device', sort: m => textSort(machineName(m.peer_id)) },
      { key: 'peer_id', label: 'Peer ID', sort: m => textSort(m.peer_id) },
      { key: 'status', label: 'Status', head: 'fit', sort: m => (m.connected ? 0 : 1) },
      { key: 'action', label: 'Action', head: 'fit', plain: true },
    ], rows: machines, row: m => `<tr>
      <td>${esc(machineName(m.peer_id))}</td>
      <td class="mono muted">${esc(m.peer_id.slice(0, 12))}…</td>
      <td class="fit">${stateChip(m.connected ? 'Online' : 'Offline', m.connected ? 'ok' : '')}</td>
      <td class="fit"><span class="inline">${m.connected && !getState().activeTargetPeerId ? button({ tip: `View and control ${machineName(m.peer_id)} directly in this window`, label: 'Manage', small: true, data: { deviceManage: m.peer_id } }) : ''}${button({ tip: 'Unpair this device', label: 'Forget', small: true, data: { deviceForget: m.peer_id } })}</span></td>
    </tr>` }) : '';
    part('swarms-detail').html = `<div class="strip">
        <strong>My Devices</strong>
        <span class="muted">${plural(machines.length, 'paired device')} · Unlimited private sharing &amp; GPU pooling</span>
        <span class="spacer"></span>
        ${button({ tip: 'Pool the GPUs of your own devices', label: 'Pool GPUs', html: icon('pool'), small: true, data: { swarmPool: 'private' } })}
        ${button({ tip: 'Pair another of your devices with a code', label: 'Pair a device', html: icon('plus'), small: true, kind: 'primary', data: { devicesPairOpen: true } })}
      </div>
      ${devRows
        ? devRows
        : emptyState('No other devices paired yet. Pair your own Mac, Windows PC, or Linux GPU rig once with a pairing code to pool GPUs with zero limits.', { block: true })}`;
    return;
  }

  if (isPublic) {
    const pubOn = Boolean(getState().node.settings.public_network);
    if (groupsPaneTab === 'models') {
      const pubModels = allModels().filter(m => m.local && m.shared_publicly);
      part('swarms-detail').html = `<div class="strip">
          <span class="muted">Choose which local models are shared publicly in <strong>Library</strong> (Sharing column).</span>
        </div>
        ${pubModels.length
          ? sortableTable({ id: 'group-public-models-table', columns: [{ key: 'model', label: 'Model', sort: m => textSort(shownName(m).full) }, { key: 'status', label: 'Status', head: 'fit', sort: () => 'Public' }], rows: pubModels, row: m => `<tr><td>${nameHtml(m)}</td><td class="fit">${stateChip('Public', 'ok')}</td></tr>` })
          : emptyState('', { block: true, html: 'No models are shared publicly yet. Open <strong>Library</strong> and set a model\'s Sharing switch to Public.' })}`;
      return;
    }
    const peerRows = getState().node.peers.length ? sortableTable({ id: 'group-public-peers-table', columns: [
      { key: 'peer', label: 'Peer', sort: p => textSort(peerName(p)) },
      { key: 'connection', label: 'Connection', head: 'fit', sort: p => CONNECTION_ORDER(p.connection?.kind === 'direct' ? 'direct' : 'relayed') },
      { key: 'models', label: 'Models', head: 'fit num', sort: p => p.models?.length ?? 0 },
      { key: 'standing', label: 'Standing', head: 'fit num', sort: p => numberSort(p.standing) },
    ], rows: getState().node.peers, row: p => `<tr>
      <td>${esc(peerName(p))}</td>
      <td class="fit">${stateChip(p.connection?.kind === 'direct' ? 'Direct' : 'Relayed', p.connection?.kind === 'direct' ? 'ok' : '')}</td>
      <td class="fit num">${p.models?.length ?? 0}</td>
      <td class="fit num">${fmtSigned(p.standing)}</td>
    </tr>` }) : '';
    part('swarms-detail').html = `<div class="strip">
        <strong>Public network</strong>
        ${stateChip(pubOn ? `Connected · ${plural(getState().node.peers.length, 'peer')}` : 'Private groups only', pubOn ? 'ok' : '')}
        <span class="muted">Untick <strong>Joined</strong> in its row for invite-only · set model sharing in Library</span>
        <span class="spacer"></span>
        ${button({ tip: 'Pool GPUs with peers on the public network', label: 'Pool GPUs', html: icon('pool'), small: true, data: { swarmPool: 'public' } })}
      </div>
      ${peerRows
        ? peerRows
        : emptyState('No public peers connected yet.', { block: true })}`;
    return;
  }

  // Selected private group
  const shareable = getState().node.engines.flatMap(engine => engine.models).filter(model => model.shareable);
  if (groupsPaneTab === 'models') {
    const models = shareable.map(model => checkboxChoice({ tip: 'Share this model with the group', label: shownName(model).full, checked: group.shared_models.includes(model.name), disabled: getState().sharingBusy, data: { groupModel: model.name } })).join('');
    part('swarms-detail').html = `<div data-group="${esc(group.group_id)}">
      <div class="strip"><span class="muted">Models checked below are shared with <strong>${esc(group.name)}</strong> members even if kept off the public network.</span></div>
      ${models ? `<div class="choices swarm-models">${models}</div>` : emptyState('No shareable local model running yet.', { block: true })}
    </div>`;
    return;
  }

  const inviteBtn = group.owner
    ? button({ tip: invitingGroup === group.group_id ? 'Close the invite form' : 'Invite a peer to this group by its peer ID', label: invitingGroup === group.group_id ? 'Close invite' : 'Invite peer', html: invitingGroup === group.group_id ? '' : icon('plus'), small: true, kind: 'primary', data: { groupInviteToggle: group.group_id } })
    : '';
  const inviteVal = generatedInvites.get(group.group_id) ?? '';
  const inviteDrawer = group.owner && invitingGroup === group.group_id
    ? `<div class="strip swarm-invite">
        ${textInput({ data: { groupInvitePeer: true }, placeholder: 'Peer ID (32 hex characters)', code: true, className: 'strip-input swarm-invite__peer', ariaLabel: 'Peer ID of the peer to invite' })}
        ${button({ tip: 'Make an invite code for this peer', label: 'Make invite', small: true, kind: 'primary', data: { groupInviteMake: true } })}
        ${inviteVal ? `${textInput({ data: { groupInviteOut: true }, readOnly: true, value: inviteVal, className: 'strip-input swarm-invite__code', ariaLabel: 'Invite code' })}${button({ tip: 'Copy the invite code to send to the peer', label: 'Copy invite', small: true, data: { groupInviteCopy: true } })}` : ''}
        <span class="muted text-11-5">Single-peer invite — send privately</span>
        ${inviteVal ? qrFigure({ text: inviteVal, label: 'QR code of the invite', caption: 'Or scan it on the invited device', className: 'swarm-invite__qr' }) : ''}
      </div>`
    : '';
  const leave = leavingGroup === group.group_id
    ? `${button({ tip: 'Leave this group for good', label: group.owner ? 'Confirm leave' : 'Leave for good', small: true, data: { groupLeaveConfirm: true } })} ${button({ tip: 'Stay in this group', label: 'Stay', small: true, data: { groupStay: true } })}`
    : button({ tip: 'Leave this group (asks first)', label: 'Leave', small: true, data: { groupLeave: true } });
  const memberColumns = [
    { key: 'member', label: 'Member', sort: member => (member.is_self ? [0, ''] : [1, textSort(peerName(member)) ?? '']) },
    { key: 'peer_id', label: 'Peer ID', sort: member => textSort(member.peer_id) },
    { key: 'online', label: 'Online', head: 'fit', title: 'Whether the member is connected to you now', sort: member => (member.is_self || member.connected ? 0 : 1) },
    { key: 'action', label: 'Action', head: 'fit', plain: true },
  ];
  const memberRow = member => {
    const tone = member.is_self || member.connected ? 'ok' : '';
    const who = member.is_self ? 'You' : peerName(member);
    const role = member.peer_id === group.owner_id ? ` ${tag('Owner')}` : '';
    const remove = group.owner && !member.is_self ? button({ tip: 'Take this member out of the group', label: 'Remove', small: true, data: { groupRemove: member.peer_id } }) : '';
    return `<tr>
      <td>${stateChip(who, tone, { title: member.peer_id, after: role })}</td>
      <td class="mono muted">${esc(member.peer_id.slice(0, 12))}…</td>
      <td class="fit" data-online="${member.is_self || member.connected}">${member.is_self ? stateChip('You', 'ok') : stateChip(member.connected ? 'Online' : 'Offline', member.connected ? 'ok' : '')}</td>
      <td class="fit">${remove}</td>
    </tr>`;
  };
  part('swarms-detail').html = `<div data-group="${esc(group.group_id)}">
    <div class="strip">
      <strong>${esc(group.name)}</strong>
      <span class="muted">${group.owner ? 'Owner' : 'Member'} · ${plural(group.members.length, 'member')}</span>
      <span class="spacer"></span>
      ${button({ tip: 'Pool GPUs with this group', label: 'Pool GPUs', html: icon('pool'), small: true, data: { swarmPool: group.group_id } })}
      ${inviteBtn}
      ${leave}
    </div>
    ${inviteDrawer}
    ${sortableTable({ id: 'group-members-table', columns: memberColumns, rows: group.members, row: memberRow })}
  </div>`;
}

export function renderGroups() {
  $('g-own-id-short').textContent = getState().node.peer_id ? `${getState().node.peer_id.slice(0, 8)}…${getState().node.peer_id.slice(-4)}` : '';
  $('g-own-id-wrap').title = getState().node.peer_id ? `Your permanent Peer ID: ${getState().node.peer_id}` : 'Your permanent Peer ID';
  const pubOn = Boolean(getState().node.settings.public_network);
  const pubSharedCount = getState().node.engines.flatMap(e => e.models).filter(m => m.shared_publicly).length;
  const pairedMachines = getState().node.cluster?.machines ?? [];
  const pairedOnline = pairedMachines.filter(m => m.connected).length;
  const q = getState().swarmsQuery.trim().toLowerCase();
  const entries = [
    {
      search: 'public swarm open network',
      name: 'Public network', access: 'Open network', joined: pubOn, online: getState().node.peers.length,
      models: pubSharedCount + (getState().node.network_models?.length ?? 0), status: pubOn ? 'connected' : 'paused',
      html: `<tr data-swarm-id="public" aria-selected="${getState().selectedSwarmId === 'public'}">
        <td title="Public network">Public network</td>
        <td class="fit" title="Open network">Open network</td>
        <td class="fit">${checkbox({ className: 'inline public-toggle', id: 'g-public_network', ariaLabel: 'Join the public network', tip: pubOn ? 'Leave the public network: only your groups reach you' : 'Join the public network, where any peer can reach you', checked: pubOn, label: pubOn ? ' On' : ' Off' })}</td>
        <td class="fit num">${getState().node.peers.length}</td>
        <td class="fit num">${pubSharedCount + (getState().node.network_models?.length ?? 0)}</td>
        <td class="fit">${stateChip(pubOn ? 'Connected' : 'Paused', pubOn ? 'ok' : '')}</td>
        <td class="fit" data-empty><span class="muted">—</span></td>
      </tr>`,
    },
    {
      search: 'my devices paired pairing code',
      name: 'My Devices', access: '8-character pairing code', joined: null, online: pairedOnline + 1,
      models: Number.POSITIVE_INFINITY, status: pairedOnline ? 'connected' : 'ready',
      html: `<tr data-swarm-id="devices" aria-selected="${getState().selectedSwarmId === 'devices'}">
        <td title="My Devices">My Devices</td>
        <td class="fit" title="8-character pairing code">8-character pairing code</td>
        <td class="fit" data-empty><span class="muted">—</span></td>
        <td class="fit num">${pairedOnline + 1} / ${pairedMachines.length + 1}</td>
        <td class="fit num">All</td>
        <td class="fit">${stateChip(pairedOnline ? `${pairedOnline} online` : 'Ready', 'ok')}</td>
        <td class="fit">${button({ tip: 'Pair another of your devices with a code', label: 'Pair', html: `<span class="row-action__icon">${icon('link')}</span>`, small: true, data: { devicesPairOpen: true } })}</td>
      </tr>`,
    },
    ...getState().node.groups.map(group => {
      const online = group.members.filter(m => m.is_self || m.connected).length;
      return {
        search: `${group.name} private invite`.toLowerCase(),
        name: group.name, access: 'Private invite', joined: null, online,
        models: group.shared_models.length, status: 'connected',
        html: `<tr data-swarm-id="${esc(group.group_id)}" aria-selected="${getState().selectedSwarmId === group.group_id}">
          <td title="${esc(group.name)}">${esc(group.name)}</td>
          <td class="fit" title="Private invite">Private invite</td>
          <td class="fit" data-empty><span class="muted">—</span></td>
          <td class="fit num">${online} / ${group.members.length}</td>
          <td class="fit num">${group.shared_models.length}</td>
          <td class="fit">${stateChip('Connected', 'ok')}</td>
          <td class="fit"${group.owner ? '' : ' data-empty'}>${group.owner ? button({ tip: 'Invite a peer to this group', label: 'Invite', html: `<span class="row-action__icon">${icon('plus')}</span>`, small: true, data: { swarmInviteRow: group.group_id } }) : '<span class="muted">—</span>'}</td>
        </tr>`,
      };
    }),
  ];
  // The search filters first; the viewer's sort orders what is left.
  const shown = sortedRows('swarms-table', GROUP_COLUMNS, q ? entries.filter(e => e.search.includes(q)) : entries);
  part('swarms-columns').html = sortableHead('swarms-table', GROUP_COLUMNS);
  part('swarms-tbody').html = shown.map(e => e.html).join('');
  $('swarms-empty').hidden = shown.length > 0;
  $('g-starter-chips').hidden = getState().node.groups.length > 0;
  renderSwarmDetail();
}

// Shows text another device should read (this node's peer id or address) as a QR code, with the
// text itself to copy beside it.
export function showQrDialog({ title, text, label, caption }: { title: string; text: string; label: string; caption: string }) {
  const figure = qrFigure({ text, label, caption });
  openDialog({
    title,
    titleTag: 'h3',
    body: `<div class="qr-dialog">${figure || '<p class="muted">Too long for a QR code: copy it instead.</p>'}<code class="qr-dialog__text">${esc(text)}</code>
      <div class="modal-actions">${button({ tip: 'Copy it', label: 'Copy', data: { action: 'copy' } })}${button({ tip: 'Close this', label: 'Done', kind: 'primary', data: { close: true } })}</div></div>`,
    actions: { copy: control => copyText(control, text) },
  });
}

async function groupAction(endpoint, body, done) {
  try {
    const result = await sendRequest(endpoint, body);
    showStatusMessage(done, 'ok');
    return result;
  } catch (err) {
    showStatusMessage(err.message, 'err');
    return null;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountGroups() {
  wireTableSorts($('view-swarms'), () => renderGroups());
  $('swarms-tb-create').addEventListener('click', () => {
    $('swarms-connect-bar').hidden = true;
    update({ pairDrawerOpen: false });
    $('swarms-create-bar').hidden = !$('swarms-create-bar').hidden;
    if (!$('swarms-create-bar').hidden) $('g-new-name').focus();
  });
  $('swarms-create-close').addEventListener('click', () => { $('swarms-create-bar').hidden = true; });

  $('swarms-tbody').addEventListener('click', async e => {
    if ((e.target as HTMLElement).id === 'g-public_network' || (e.target as HTMLElement).closest<HTMLElement>('label')?.querySelector('#g-public_network')) return;
    const poolScope = (e.target as HTMLElement).closest<HTMLElement>('[data-swarm-pool]')?.dataset.swarmPool;
    if (poolScope) {
      await saveCluster({ pipeline_swarm: poolScope });
      switchView('pool');
      return;
    }
    if ((e.target as HTMLElement).closest<HTMLElement>('[data-devices-pair-open]')) {
      openGroupsConnect('pair', false);
      return;
    }
    const inviteRow = (e.target as HTMLElement).closest<HTMLElement>('[data-swarm-invite-row]')?.dataset.swarmInviteRow;
    if (inviteRow) {
      update({ selectedSwarmId: inviteRow });
      invitingGroup = inviteRow;
      groupsPaneControl.expand();
      renderGroups();
      return;
    }
    const tr = (e.target as HTMLElement).closest<HTMLElement>('tr[data-swarm-id]');
    if (!tr) return;
    update({ selectedSwarmId: tr.dataset.swarmId });
    for (const row of $('swarms-tbody').children as HTMLCollectionOf<HTMLElement>) row.setAttribute('aria-selected', String(row.dataset.swarmId === getState().selectedSwarmId));
    groupsPaneControl.expand();
    renderSwarmDetail();
  });
  $('swarms-tbody').addEventListener('change', async e => {
    if ((e.target as HTMLInputElement).id !== 'g-public_network') return;
    savingPublic = true;
    const saved = await groupAction(writeSettings, { public_network: (e.target as HTMLInputElement).checked }, (e.target as HTMLInputElement).checked ? 'Joined the public network' : 'Left the public network (private groups only)');
    savingPublic = false;
    if (!saved) (e.target as HTMLInputElement).checked = getState().node.settings.public_network;
  });
  $('swarms-pane-tabs').addEventListener('click', e => {
    const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-swarms-pane]');
    if (btn) { showGroupsPaneTab(btn.dataset.swarmsPane); groupsPaneControl.expand(); }
  });
  wireTablistKeys($('swarms-pane-tabs'), btn => { showGroupsPaneTab(btn.dataset.swarmsPane); groupsPaneControl.expand(); });

  $('s-copy-id').addEventListener('click', e => getState().node && copyText(e.currentTarget as HTMLElement, getState().node.peer_id));
  $('g-copy-id').addEventListener('click', e => getState().node && copyText(e.currentTarget as HTMLElement, getState().node.peer_id));
  for (const id of ['g-qr-id', 's-qr-id']) {
    $(id).addEventListener('click', () => getState().node && showQrDialog({ title: 'Your peer ID', text: getState().node.peer_id, label: 'QR code of your peer ID', caption: 'Scan it on the device that invites or pairs you' }));
  }
  $('g-create').addEventListener('click', async () => {
    const created = await groupAction(createGroup, { name: $<HTMLInputElement>('g-new-name').value }, 'Group created — invite peers from its details below');
    if (created) {
      $<HTMLInputElement>('g-new-name').value = '';
      $('swarms-create-bar').hidden = true;
      const newest = getState().node.groups.at(-1);
      if (newest) update({ selectedSwarmId: newest.group_id });
      renderGroups();
    }
  });
  $('g-starter-chips').addEventListener('click', async e => {
    const chip = (e.target as HTMLElement).closest<HTMLElement>('[data-starter-swarm]');
    if (!chip) return;
    const created = await groupAction(createGroup, { name: chip.dataset.starterSwarm }, `${chip.dataset.starterSwarm} swarm created`);
    if (created) {
      $('swarms-create-bar').hidden = true;
      const newest = getState().node.groups.at(-1);
      if (newest) update({ selectedSwarmId: newest.group_id });
      renderGroups();
    }
  });
  $('g-join').addEventListener('click', async () => {
    const joined = await groupAction(joinGroup, { invite: $<HTMLInputElement>('g-invite-in').value.trim() }, 'Joined the group');
    if (joined) {
      $<HTMLInputElement>('g-invite-in').value = '';
      $('swarms-connect-bar').hidden = true;
      $('swarms-join-bar').hidden = true;
      const newest = getState().node.groups.at(-1);
      if (newest) update({ selectedSwarmId: newest.group_id });
      renderGroups();
    }
  });
  $('swarms-detail').addEventListener('click', async e => {
    const poolScope = (e.target as HTMLElement).closest<HTMLElement>('[data-swarm-pool]')?.dataset.swarmPool;
    if (poolScope) {
      await saveCluster({ pipeline_swarm: poolScope });
      switchView('pool');
      return;
    }
    if ((e.target as HTMLElement).closest<HTMLElement>('[data-devices-pair-open]')) {
      update({ pairDrawerOpen: true });
      renderGpuPool();
      $('cluster-pair-code')?.focus();
      return;
    }
    const manageId = (e.target as HTMLElement).closest<HTMLElement>('[data-device-manage]')?.dataset.deviceManage;
    if (manageId) {
      switchActiveNode(manageId);
      return;
    }
    const forgetId = (e.target as HTMLElement).closest<HTMLElement>('[data-device-forget]')?.dataset.deviceForget;
    if (forgetId) {
      if (!await confirmDialog({ title: 'Forget this device?', message: 'It is no longer one of your own machines: it stops lending its GPU to you and you to it. Pair it again with a new code to undo this.', confirmLabel: 'Forget device', danger: true })) return;
      const without = list => list.filter(id => id !== forgetId);
      await saveCluster({ own_machines: without(getState().node.settings.own_machines), cluster_helpers: without(getState().node.settings.cluster_helpers), pipeline_helpers: without(getState().node.settings.pipeline_helpers ?? []) });
      renderGroups();
      return;
    }
    const card = (e.target as HTMLElement).closest<HTMLElement>('[data-group]');
    if (!card) return;
    const groupId = card.dataset.group;
    const remove = (e.target as HTMLElement).closest<HTMLElement>('[data-group-remove]');
    if (remove) {
      if (!await confirmDialog({ title: 'Remove this member?', message: 'They leave the group and no longer see the models it shares. Invite them again to undo this.', confirmLabel: 'Remove member', danger: true })) return;
      await groupAction(removeGroupMember, { group_id: groupId, peer_id: remove.dataset.groupRemove }, 'Removed member');
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-group-invite-toggle]')) {
      invitingGroup = invitingGroup === groupId ? '' : groupId;
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-group-invite-make]')) {
      const peerInput = card.querySelector<HTMLInputElement>('[data-group-invite-peer]');
      const peerId = peerInput?.value.trim().toLowerCase() ?? '';
      const made = await groupAction(inviteToGroup, { group_id: groupId, peer_id: peerId }, 'Invite made — copy and send it privately');
      if (made?.invite) generatedInvites.set(groupId, made.invite);
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-group-invite-copy]')) {
      const out = card.querySelector<HTMLInputElement>('[data-group-invite-out]');
      if (out?.value) copyText((e.target as HTMLElement).closest<HTMLElement>('[data-group-invite-copy]'), out.value);
      return;
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-group-leave]')) {
      leavingGroup = groupId;
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-group-stay]')) {
      leavingGroup = '';
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-group-leave-confirm]')) {
      leavingGroup = '';
      if (invitingGroup === groupId) invitingGroup = '';
      generatedInvites.delete(groupId);
      update({ selectedSwarmId: 'public' });
      await groupAction(leaveGroup, { group_id: groupId }, 'Left the group');
    } else return;
    drawnParts.delete('swarms-detail');
    renderGroups();
  });
  $('swarms-detail').addEventListener('change', async e => {
    const card = (e.target as HTMLElement).closest<HTMLElement>('[data-group]');
    if (!card || !(e.target as HTMLElement).dataset.groupModel) return;
    const names = [...card.querySelectorAll<HTMLInputElement>('[data-group-model]:checked')].map(box => box.dataset.groupModel);
    await changeSharing(async () => {
      await groupAction(putGroupModels, { group_id: card.dataset.group, shared_models: names }, 'Group sharing updated');
    });
    drawnParts.delete('swarms-detail');
    renderGroups();
  });
}
