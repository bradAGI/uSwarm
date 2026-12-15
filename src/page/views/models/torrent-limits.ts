// Seeding a model's files over BitTorrent and P2P, and the speed caps of its torrents: the controls
// in the Models view's details pane and the dialog that sets the caps.
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import { allModels } from '../../store/selectors.ts';
import { getState } from '../../store/store.ts';
import { button } from '../../components/button.ts';
import { closeDialog, openDialog } from '../../components/dialog.ts';
import { stateChip } from '../../components/state-chip.ts';
import { checkboxChoice } from '../../components/switch.ts';
import { $ } from '../../components/dom.ts';
import { saveSharing } from './models-view.ts';
import { textInput } from '../../components/form-field.ts';

// Per-model BitTorrent & P2P file seeding toggle (`unseeded_models` opt-out list).
export function torrentSeedingControl(model) {
  if (!model?.local || !model.shareable) return '';
  if (!model.seeded_only && !model.can_seed_files) return '';
  const enabled = !model.seeding_disabled;
  const globalOff = !getState().node.settings.share_model_files || (model.seeded_only && !getState().node.settings.seed_models_dir);
  let detail;
  if (!enabled) {
    detail = 'Torrent & P2P file seeding is paused for this model. Other models keep seeding.';
  } else if (globalOff) {
    detail = 'Enabled for this model, but file seeding is off globally in Settings → Sharing.';
  } else if (model.bt_seed?.active) {
    const speed = model.bt_seed.upload_bps ? ` · ${fmtSize(model.bt_seed.upload_bps)}/s` : '';
    detail = `Actively seeding via BitTorrent (${plural(model.bt_seed.peers, 'peer')}${speed}) and P2P.`;
  } else if (model.seeding_publicly) {
    detail = 'Seeding verified weights to peers over BitTorrent and iroh QUIC.';
  } else if (model.seeding) {
    detail = 'Seeding verified weights to your private swarms.';
  } else {
    detail = 'Enabled for this model. Seeds verified weights over BitTorrent & P2P when permitted by license.';
  }
  return checkboxChoice({ tip: 'Seed its files to other peers over BitTorrent', label: 'Seed model files (BitTorrent & P2P)', description: detail, checked: Boolean(enabled), data: { toggleSeed: model.name } });
}

export async function setModelSeeding(control, model, enable) {
  if (!model) return;
  const keys = new Set([model.name, model.repository, model.converted_from].filter(Boolean).map(v => String(v).toLowerCase()));
  const others = (getState().node.settings.unseeded_models ?? []).filter(v => !keys.has(String(v).toLowerCase()));
  const next = enable ? others : [...others, model.name];
  await saveSharing(control, { unseeded_models: next });
}

const MB_BYTES = 1024 * 1024;
function mbpsInputVal(bps) {
  if (!bps || bps <= 0) return '';
  const mb = bps / MB_BYTES;
  return mb >= 10 ? String(Math.round(mb * 10) / 10) : String(Math.round(mb * 100) / 100);
}
export function parseMbpsToBps(raw) {
  const s = String(raw ?? '').trim();
  if (!s) return null;
  const n = Number(s);
  if (!Number.isFinite(n) || n < 0) return Number.NaN;
  if (n === 0) return null;
  return Math.max(1, Math.round(n * MB_BYTES));
}
export function fmtCapTag(dlBps, ulBps) {
  const parts = [];
  if (dlBps) parts.push(`down ${mbpsInputVal(dlBps)} MB/s`);
  if (ulBps) parts.push(`up ${mbpsInputVal(ulBps)} MB/s`);
  return parts.join(' · ');
}
export function torrentLimitControl(model) {
  if (!model?.local || !model.shareable) return '';
  if (!model.seeded_only && !model.can_seed_files) return '';
  const lim = model.torrent_limit ?? { download_bps: null, upload_bps: null };
  const hasCap = Boolean(lim.download_bps || lim.upload_bps);
  return `<div class="strip">
    <span class="muted">Torrent speed caps (MB/s):</span>
    <label class="field"><span>Max download</span>${textInput({ id: 'torrent-dl-limit', type: 'number', step: 0.1, min: 0, placeholder: 'Unlimited', value: mbpsInputVal(lim.download_bps) })}</label>
    <label class="field"><span>Max upload</span>${textInput({ id: 'torrent-ul-limit', type: 'number', step: 0.1, min: 0, placeholder: 'Unlimited', value: mbpsInputVal(lim.upload_bps) })}</label>
    ${button({ tip: 'Save these speed limits', label: 'Save caps', small: true, data: { setTorrentLimit: model.name } })}
    ${hasCap ? button({ tip: 'Take the speed limits off', label: 'Unlimited', small: true, data: { clearTorrentLimit: model.name } }) : ''}
  </div>`;
}
export async function saveTorrentLimit(control, target, { download_bps = null, upload_bps = null } = {}) {
  const model = typeof target === 'string'
    ? (allModels().find(m => m.local && (m.name === target || m.repository === target || m.converted_from === target)) ?? { name: target })
    : target;
  if (!model?.name) return;
  const aliasSet = new Set([model.name, model.repository, model.converted_from].filter(Boolean).map(v => String(v).toLowerCase()));
  const next = {};
  for (const [k, v] of Object.entries(getState().node.settings.torrent_limits ?? {})) {
    if (!aliasSet.has(String(k).toLowerCase())) next[k] = v;
  }
  const entry: { download_bps?: number; upload_bps?: number } = {};
  if (download_bps && download_bps > 0) entry.download_bps = Math.round(download_bps);
  if (upload_bps && upload_bps > 0) entry.upload_bps = Math.round(upload_bps);
  if (Object.keys(entry).length) next[model.name] = entry;
  await saveSharing(control, { torrent_limits: next });
}
export function promptTorrentLimits(_control, key, curDlBps = null, curUlBps = null) {
  openDialog({ title: 'Torrent speed limits', body: `
    <p class="muted torrent-limits__intro">Set per-torrent bandwidth caps for <code>${esc(key)}</code>. Leave a field blank or <code>0</code> for unlimited speed.</p>
    <div class="torrent-limits__fields">
      <label class="field"><span>Max download (MB/s)</span>${textInput({ id: 'm-tor-dl', type: 'number', step: 0.1, min: 0, placeholder: 'Unlimited', value: mbpsInputVal(curDlBps) })}</label>
      <label class="field"><span>Max upload (MB/s)</span>${textInput({ id: 'm-tor-ul', type: 'number', step: 0.1, min: 0, placeholder: 'Unlimited', value: mbpsInputVal(curUlBps) })}</label>
    </div>
    ${stateChip('', 'err', { id: 'm-tor-err', paragraph: true, hidden: true })}
    <div class="modal-actions">
      ${button({ tip: 'Close without changing the limits', label: 'Cancel', id: 'm-tor-cancel', data: { close: true } })}
      ${button({ tip: 'Take the speed limits off', label: 'Unlimited', id: 'm-tor-clear', data: { action: 'clear' } })}
      ${button({ tip: 'Save these speed limits', label: 'Save caps', kind: 'primary', id: 'm-tor-save', data: { action: 'save' } })}
    </div>
  `, actions: {
    clear: async control => {
      await saveTorrentLimit(control, key, { download_bps: null, upload_bps: null });
      closeDialog();
    },
    save: async control => {
      const dlBps = parseMbpsToBps(($('m-tor-dl') as HTMLInputElement)?.value);
      const ulBps = parseMbpsToBps(($('m-tor-ul') as HTMLInputElement)?.value);
      if (Number.isNaN(dlBps) || Number.isNaN(ulBps)) {
        const err = $('m-tor-err');
        if (err) { err.textContent = 'Enter a non-negative number in MB/s (or leave blank for Unlimited).'; err.hidden = false; }
        return;
      }
      await saveTorrentLimit(control, key, { download_bps: dlBps, upload_bps: ulBps });
      closeDialog();
    },
  } });
  $('m-tor-dl')?.focus();
}
