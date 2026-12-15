// Swarms: the Public Swarm and private swarms in one table, with their detail pane.
import { esc } from '../shared/ui/html.ts';
import { peerName, plural } from '../shared/format.ts';
import { sendRequest } from '../store/actions/node.ts';
import { allModels } from '../store/selectors.ts';
import { getState, update } from '../store/store.ts';
import { openSwarmsConnect } from './cluster/pairing.ts';
import { saveCluster, showSwarmsStatus } from './cluster/pool-controls.ts';
import { machineName, swarmsPaneControl } from './cluster/pool-models.ts';
import { renderCluster } from './cluster/render-cluster.ts';
import { copyText } from './components/clipboard.ts';
import { wireTablistKeys } from './components/controls.ts';
import { $, drawnParts, part } from './components/dom.ts';
import { nameHtml, shownName } from './models/model-table.ts';
import { fmtSigned } from './peers.ts';
import { switchView } from './sidebar.ts';

let swarmsPaneTab = 'overview';
let leavingGroup = '';
let invitingGroup = '';
const generatedInvites = new Map();
let savingPublic = false;

function showSwarmsPaneTab(tab) {
  swarmsPaneTab = tab === 'models' ? 'models' : 'overview';
  for (const btn of $('swarms-pane-tabs').querySelectorAll<HTMLElement>('[data-swarms-pane]')) {
    const active = btn.dataset.swarmsPane === swarmsPaneTab;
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
    const machines = getState().node.cluster?.machines ?? [];
    const devRows = machines.map(m => `<tr>
      <td>${esc(machineName(m.peer_id))}</td>
      <td class="mono muted">${esc(m.peer_id.slice(0, 12))}…</td>
      <td class="fit"><span class="state" data-tone="${m.connected ? 'ok' : ''}">${m.connected ? 'Online' : 'Offline'}</span></td>
      <td class="fit"><button type="button" class="btn btn-sm" data-device-forget="${esc(m.peer_id)}">Forget</button></td>
    </tr>`).join('');
    part('swarms-detail').html = `<div class="strip">
        <strong>My Devices</strong>
        <span class="muted">${plural(machines.length, 'paired device')} · Unlimited private sharing &amp; GPU pooling</span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-sm" data-swarm-pool="private">⚡ Pool GPUs →</button>
        <button type="button" class="btn btn-sm btn-primary" data-devices-pair-open>＋ Pair a device</button>
      </div>
      ${devRows
        ? `<table><thead><tr><th>Device</th><th>Peer ID</th><th class="fit">Status</th><th class="fit">Action</th></tr></thead><tbody>${devRows}</tbody></table>`
        : '<div class="empty"><p>No other devices paired yet. Pair your own Mac, Windows PC, or Linux GPU rig once with a 6-digit code to pool GPUs with zero limits.</p></div>'}`;
    return;
  }

  if (isPublic) {
    const pubOn = Boolean(getState().node.settings.public_network);
    if (swarmsPaneTab === 'models') {
      const pubModels = allModels().filter(m => m.local && m.shared_publicly);
      part('swarms-detail').html = `<div class="strip">
          <span class="muted">Choose which local models are shared publicly in <strong>Library</strong> (Sharing column).</span>
        </div>
        ${pubModels.length
          ? `<table><thead><tr><th>Model</th><th class="fit">Status</th></tr></thead><tbody>${pubModels.map(m => `<tr><td>${nameHtml(m)}</td><td class="fit"><span class="state" data-tone="ok">Public</span></td></tr>`).join('')}</tbody></table>`
          : '<div class="empty"><p>No models are shared publicly yet. Open <strong>Library</strong> and set a model\'s Sharing switch to Public.</p></div>'}`;
      return;
    }
    const peerRows = getState().node.peers.map(p => `<tr>
      <td>${esc(peerName(p))}</td>
      <td class="fit"><span class="state" data-tone="${p.connection?.kind === 'direct' ? 'ok' : ''}">${p.connection?.kind === 'direct' ? 'Direct' : 'Relayed'}</span></td>
      <td class="fit num">${p.models?.length ?? 0}</td>
      <td class="fit num">${fmtSigned(p.standing)}</td>
    </tr>`).join('');
    part('swarms-detail').html = `<div class="strip">
        <strong>Public Swarm</strong>
        <span class="state" data-tone="${pubOn ? 'ok' : ''}">${pubOn ? `Connected · ${plural(getState().node.peers.length, 'peer')}` : 'Private swarms only'}</span>
        <span class="muted">Toggle <strong>Joined</strong> above for invite-only · set model sharing in Library</span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-sm" data-swarm-pool="public">⚡ Pool GPUs →</button>
      </div>
      ${peerRows
        ? `<table><thead><tr><th>Peer</th><th class="fit">Connection</th><th class="fit num">Models</th><th class="fit num">Standing</th></tr></thead><tbody>${peerRows}</tbody></table>`
        : '<div class="empty"><p>No public peers connected yet.</p></div>'}`;
    return;
  }

  // Selected private swarm
  const shareable = getState().node.engines.flatMap(engine => engine.models).filter(model => model.shareable);
  if (swarmsPaneTab === 'models') {
    const models = shareable.map(model => `<label class="choice"><input type="checkbox" data-group-model="${esc(model.name)}"${group.shared_models.includes(model.name) ? ' checked' : ''}><span class="choice-main"><strong>${esc(shownName(model).full)}</strong></span></label>`).join('');
    part('swarms-detail').html = `<div data-group="${esc(group.group_id)}">
      <div class="strip"><span class="muted">Models checked below are shared with <strong>${esc(group.name)}</strong> members even if kept off the public swarm.</span></div>
      ${models ? `<div class="choices" style="padding:10px 14px">${models}</div>` : '<div class="empty"><p>No shareable local model running yet.</p></div>'}
    </div>`;
    return;
  }

  const inviteBtn = group.owner
    ? `<button type="button" class="btn btn-sm btn-primary" data-group-invite-toggle="${esc(group.group_id)}">${invitingGroup === group.group_id ? 'Close invite' : '+ Invite peer'}</button>`
    : '';
  const inviteVal = generatedInvites.get(group.group_id) ?? '';
  const inviteDrawer = group.owner && invitingGroup === group.group_id
    ? `<div class="strip" style="background:var(--bg-raised)">
        <input type="text" data-group-invite-peer placeholder="Peer ID (32 hex characters)" spellcheck="false" autocomplete="off" style="flex:1;max-width:300px;height:24px;padding:0 8px;border:1px solid var(--border-active);border-radius:var(--radius);background:var(--bg-surface)">
        <button type="button" class="btn btn-sm btn-primary" data-group-invite-make>Make invite</button>
        ${inviteVal ? `<input type="text" data-group-invite-out readonly value="${esc(inviteVal)}" style="flex:1;max-width:260px;height:24px;padding:0 8px;border:1px solid var(--border-active);border-radius:var(--radius);background:var(--bg-surface)"><button type="button" class="btn btn-sm" data-group-invite-copy>Copy invite</button>` : ''}
        <span class="muted" style="font-size:11.5px">Single-peer invite — send privately</span>
      </div>`
    : '';
  const leave = leavingGroup === group.group_id
    ? `<button type="button" class="btn btn-sm" data-group-leave-confirm>${group.owner ? 'Confirm leave' : 'Leave for good'}</button> <button type="button" class="btn btn-sm" data-group-stay>Stay</button>`
    : '<button type="button" class="btn btn-sm" data-group-leave>Leave</button>';
  const memberRows = group.members.map(member => {
    const tone = member.is_self || member.connected ? 'ok' : '';
    const who = member.is_self ? 'You' : peerName(member);
    const role = member.peer_id === group.owner_id ? ' <span class="tag">Owner</span>' : '';
    const remove = group.owner && !member.is_self ? `<button type="button" class="btn btn-sm" data-group-remove="${esc(member.peer_id)}">Remove</button>` : '';
    return `<tr>
      <td><span class="state" data-tone="${tone}" title="${esc(member.peer_id)}">${esc(who)}${role}</span></td>
      <td class="mono muted">${esc(member.peer_id.slice(0, 12))}…</td>
      <td class="fit">${remove}</td>
    </tr>`;
  }).join('');
  part('swarms-detail').html = `<div data-group="${esc(group.group_id)}">
    <div class="strip">
      <strong>${esc(group.name)}</strong>
      <span class="muted">${group.owner ? 'Owner' : 'Member'} · ${plural(group.members.length, 'member')}</span>
      <span class="spacer"></span>
      <button type="button" class="btn btn-sm" data-swarm-pool="${esc(group.group_id)}">⚡ Pool GPUs →</button>
      ${inviteBtn}
      ${leave}
    </div>
    ${inviteDrawer}
    <table><thead><tr><th>Member</th><th>Peer ID</th><th class="fit">Action</th></tr></thead><tbody>${memberRows}</tbody></table>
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
      html: `<tr data-swarm-id="public" aria-selected="${getState().selectedSwarmId === 'public'}">
        <td>Public Swarm</td>
        <td class="fit">Open network</td>
        <td class="fit"><label class="inline" style="gap:4px;font-size:12px"><input type="checkbox" id="g-public_network" aria-label="Join Public Swarm"${pubOn ? ' checked' : ''}> ${pubOn ? 'On' : 'Off'}</label></td>
        <td class="fit num">${getState().node.peers.length}</td>
        <td class="fit num">${pubSharedCount + (getState().node.network_models?.length ?? 0)}</td>
        <td class="fit"><span class="state" data-tone="${pubOn ? 'ok' : ''}">${pubOn ? 'Connected' : 'Paused'}</span></td>
        <td class="fit"><span class="muted">—</span></td>
      </tr>`,
    },
    {
      search: 'my devices paired 6-digit code',
      html: `<tr data-swarm-id="devices" aria-selected="${getState().selectedSwarmId === 'devices'}">
        <td>My Devices</td>
        <td class="fit">6-digit code</td>
        <td class="fit"><span class="muted">—</span></td>
        <td class="fit num">${pairedOnline + 1} / ${pairedMachines.length + 1}</td>
        <td class="fit num">All</td>
        <td class="fit"><span class="state" data-tone="ok">${pairedOnline ? `${pairedOnline} online` : 'Ready'}</span></td>
        <td class="fit"><button type="button" class="btn btn-sm" data-devices-pair-open>Pair</button></td>
      </tr>`,
    },
    ...getState().node.groups.map(group => {
      const online = group.members.filter(m => m.is_self || m.connected).length;
      return {
        search: `${group.name} private invite`.toLowerCase(),
        html: `<tr data-swarm-id="${esc(group.group_id)}" aria-selected="${getState().selectedSwarmId === group.group_id}">
          <td>${esc(group.name)}</td>
          <td class="fit">Private invite</td>
          <td class="fit"><span class="muted">—</span></td>
          <td class="fit num">${online} / ${group.members.length}</td>
          <td class="fit num">${group.shared_models.length}</td>
          <td class="fit"><span class="state" data-tone="ok">Connected</span></td>
          <td class="fit">${group.owner ? `<button type="button" class="btn btn-sm" data-swarm-invite-row="${esc(group.group_id)}">Invite</button>` : '<span class="muted">—</span>'}</td>
        </tr>`,
      };
    }),
  ];
  const shown = q ? entries.filter(e => e.search.includes(q)) : entries;
  part('swarms-tbody').html = shown.map(e => e.html).join('');
  $('swarms-empty').hidden = shown.length > 0;
  $('g-starter-chips').hidden = getState().node.groups.length > 0;
  renderSwarmDetail();
}

async function groupAction(method, path, body, done) {
  try {
    const result = await sendRequest(method, path, body);
    showSwarmsStatus(done, 'ok');
    return result;
  } catch (err) {
    showSwarmsStatus(err.message, 'err');
    return null;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountSwarms() {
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
      openSwarmsConnect('pair', false);
      return;
    }
    const inviteRow = (e.target as HTMLElement).closest<HTMLElement>('[data-swarm-invite-row]')?.dataset.swarmInviteRow;
    if (inviteRow) {
      update({ selectedSwarmId: inviteRow });
      invitingGroup = inviteRow;
      swarmsPaneControl.expand();
      renderGroups();
      return;
    }
    const tr = (e.target as HTMLElement).closest<HTMLElement>('tr[data-swarm-id]');
    if (!tr) return;
    update({ selectedSwarmId: tr.dataset.swarmId });
    for (const row of $('swarms-tbody').children as HTMLCollectionOf<HTMLElement>) row.setAttribute('aria-selected', String(row.dataset.swarmId === getState().selectedSwarmId));
    swarmsPaneControl.expand();
    renderSwarmDetail();
  });
  $('swarms-tbody').addEventListener('change', async e => {
    if ((e.target as HTMLInputElement).id !== 'g-public_network') return;
    savingPublic = true;
    const saved = await groupAction('PUT', '/api/settings', { public_network: (e.target as HTMLInputElement).checked }, (e.target as HTMLInputElement).checked ? 'Joined Public Swarm' : 'Left Public Swarm (private swarms only)');
    savingPublic = false;
    if (!saved) (e.target as HTMLInputElement).checked = getState().node.settings.public_network;
  });
  $('swarms-pane-tabs').addEventListener('click', e => {
    const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-swarms-pane]');
    if (btn) { showSwarmsPaneTab(btn.dataset.swarmsPane); swarmsPaneControl.expand(); }
  });
  wireTablistKeys($('swarms-pane-tabs'), btn => { showSwarmsPaneTab(btn.dataset.swarmsPane); swarmsPaneControl.expand(); });

  $('s-copy-id').addEventListener('click', e => getState().node && copyText(e.currentTarget, getState().node.peer_id));
  $('g-copy-id').addEventListener('click', e => getState().node && copyText(e.currentTarget, getState().node.peer_id));
  $('g-create').addEventListener('click', async () => {
    const created = await groupAction('POST', '/api/groups', { name: $<HTMLInputElement>('g-new-name').value }, 'Swarm created — click + Invite peer below');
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
    const created = await groupAction('POST', '/api/groups', { name: chip.dataset.starterSwarm }, `${chip.dataset.starterSwarm} swarm created`);
    if (created) {
      $('swarms-create-bar').hidden = true;
      const newest = getState().node.groups.at(-1);
      if (newest) update({ selectedSwarmId: newest.group_id });
      renderGroups();
    }
  });
  $('g-join').addEventListener('click', async () => {
    const joined = await groupAction('POST', '/api/groups/join', { invite: $<HTMLInputElement>('g-invite-in').value.trim() }, 'Joined swarm');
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
      renderCluster();
      $('cluster-pair-code')?.focus();
      return;
    }
    const forgetId = (e.target as HTMLElement).closest<HTMLElement>('[data-device-forget]')?.dataset.deviceForget;
    if (forgetId) {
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
      await groupAction('POST', '/api/groups/remove', { group_id: groupId, peer_id: remove.dataset.groupRemove }, 'Removed member');
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-group-invite-toggle]')) {
      invitingGroup = invitingGroup === groupId ? '' : groupId;
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-group-invite-make]')) {
      const peerInput = card.querySelector<HTMLInputElement>('[data-group-invite-peer]');
      const peerId = peerInput?.value.trim().toLowerCase() ?? '';
      const made = await groupAction('POST', '/api/groups/invite', { group_id: groupId, peer_id: peerId }, 'Invite made — copy and send it privately');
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
      await groupAction('POST', '/api/groups/leave', { group_id: groupId }, 'Left swarm');
    } else return;
    drawnParts.delete('swarms-detail');
    renderGroups();
  });
  $('swarms-detail').addEventListener('change', async e => {
    const card = (e.target as HTMLElement).closest<HTMLElement>('[data-group]');
    if (!card || !(e.target as HTMLElement).dataset.groupModel) return;
    const names = [...card.querySelectorAll<HTMLInputElement>('[data-group-model]:checked')].map(box => box.dataset.groupModel);
    await groupAction('PUT', '/api/groups/models', { group_id: card.dataset.group, shared_models: names }, 'Swarm sharing updated');
    drawnParts.delete('swarms-detail');
    renderGroups();
  });
}
