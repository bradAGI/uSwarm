// The page's dialogs (components/dialog.ts draws and runs them): the links handed to the page from outside (magnets, models, pipelines).
import { shareChoice } from '../../shared/models/model-status.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { startPipeline } from '../../store/actions/gpu-pool.ts';
import { changeSharing, pirateFaceDownload } from '../../store/actions/models.ts';
import { addPoolModel } from '../../store/actions/gpu-pool-models.ts';
import { clearExternalLink, saveSettings } from '../../store/actions/settings.ts';
import { SHARE_CHOSEN_KEY, storage } from '../../store/storage.ts';
import { getState, update } from '../../store/store.ts';
import { localModels, renderSetup } from '../chat/messages.ts';
import { button } from '../../components/button.ts';
import { closeDialog, mountDialog, openDialog } from '../../components/dialog.ts';
import { icon } from '../../components/icon.ts';
import { $ } from '../../components/dom.ts';
import { checkboxChoice } from '../../components/switch.ts';
import { statusLine } from '../../components/toast.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { switchView } from './sidebar.ts';
import { textInput } from '../../components/form-field.ts';

let lastHandledPendingLinkId = null;

export function openPasteMagnetDialog() {
  openDialog({ title: 'Open Magnet Link', body: `
    <p class="hint">Paste any BitTorrent <code>magnet:?xt=urn:btih:…</code> link for an open-weight model to download and verify it in µSwarm.</p>
    <form id="paste-magnet-form" class="modal-form">
      <label for="paste-magnet-input">Magnet link</label>
      ${textInput({ id: 'paste-magnet-input', placeholder: 'magnet:?xt=urn:btih:…', code: true, required: true })}
      ${statusLine({ id: 'paste-magnet-err' })}
      <div class="modal-actions">
        ${button({ tip: 'Close without downloading', label: 'Cancel', id: 'paste-magnet-cancel', data: { close: true } })}
        ${button({ tip: 'Download the model this magnet link names', label: 'Download model', type: 'submit', kind: 'primary', id: 'paste-magnet-go' })}
      </div>
    </form>
  `, onSubmit: submitMagnet });
  $('paste-magnet-input').focus();
}

async function submitMagnet() {
  const errEl = $('paste-magnet-err');
  const raw = $<HTMLInputElement>('paste-magnet-input').value.trim();
  if (!/^magnet:/i.test(raw)) {
    errEl.textContent = 'Paste a valid magnet:? link.';
    errEl.hidden = false;
    return;
  }
  const btn = $<HTMLButtonElement>('paste-magnet-go');
  btn.disabled = true;
  btn.textContent = 'Starting…';
  errEl.hidden = true;
  try {
    await pirateFaceDownload({ magnet: raw });
    closeDialog();
    switchView('models', 'local');
  } catch (err) {
    btn.disabled = false;
    btn.textContent = 'Download Model';
    errEl.textContent = err.message;
    errEl.hidden = false;
  }
}

export function handlePendingLink() {
  const link = getState().node?.pending_link;
  if (!link || !link.id || link.id === lastHandledPendingLinkId) return;
  lastHandledPendingLinkId = link.id;
  const clearLink = () => clearExternalLink(link.id).catch(() => {});
  const cancelLink = () => {
    clearLink();
    closeDialog();
  };

  if (link.kind === 'magnet') {
    const relayBlocked = Boolean(getState().node?.settings?.privacy_relay_only);
    openDialog({ title: 'Download Model from Magnet Link', body: `
      <p><strong>${esc(link.name || 'BitTorrent model')}</strong></p>
      <p class="hint mono break-all">Infohash: ${esc(link.infohash || '')}</p>
      ${relayBlocked
        ? '<p class="status-msg err">Relay-only privacy mode is currently ON, which disables direct BitTorrent downloads. Turn off Relay-only mode in Settings to download magnet links.</p>'
        : '<p class="hint">µSwarm will download verified model files into your Library and never execute remote code.</p>'}
      ${statusLine({ id: 'ext-link-err' })}
      <div class="modal-actions">
        ${button({ tip: 'Close without downloading', label: 'Cancel', id: 'ext-link-cancel', data: { action: 'cancel' } })}
        ${relayBlocked ? '' : button({ tip: 'Download the model this link names', label: 'Download model', kind: 'primary', id: 'ext-link-accept', data: { action: 'accept' } })}
      </div>
    `, actions: { cancel: cancelLink, accept: async (btn: HTMLButtonElement) => {
      btn.disabled = true;
      btn.textContent = 'Starting…';
      try {
        await clearLink();
        await pirateFaceDownload({ magnet: link.uri });
        closeDialog();
        switchView('models', 'local');
      } catch (err) {
        btn.disabled = false;
        btn.textContent = 'Download Model';
        const errEl = $('ext-link-err');
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    } } });
    return;
  }

  if (link.kind === 'model' && link.repo) {
    openDialog({ title: 'Start Model in µSwarm', body: `
      <p><strong>${esc(link.repo)}</strong></p>
      <p class="hint">Runs locally on this device or automatically pools idle GPU Swarm peers while keeping prompts local.</p>
      ${statusLine({ id: 'ext-link-err' })}
      <div class="modal-actions">
        ${button({ tip: 'Close without starting it', label: 'Cancel', id: 'ext-link-cancel', data: { action: 'cancel' } })}
        ${button({ tip: 'Start the model this link names and chat with it', label: 'Start and chat', html: icon('play'), kind: 'primary', id: 'ext-link-accept', data: { action: 'accept' } })}
      </div>
    `, actions: { cancel: cancelLink, accept: async (btn: HTMLButtonElement) => {
      btn.disabled = true;
      btn.textContent = 'Starting…';
      try {
        await clearLink();
        addPoolModel(link.repo, 'auto');
        update({ selectedPoolRepo: link.repo });
        await saveSettings({ pipeline_model_dir: link.repo, pipeline_swarm: 'auto' });
        await startPipeline({ model_dir: link.repo, swarm: 'auto' });
        closeDialog();
        switchView('chat');
      } catch (err) {
        btn.disabled = false;
        btn.textContent = 'Start and chat';
        const errEl = $('ext-link-err');
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    } } });
  }
}

// Every model of this device, to tick for sharing: ticked to begin with are those shared now and
// those that may be shared (src/shared/models/model-status.ts); the rest say why not. Nothing changes until the owner confirms.
export function openShareChooser() {
  const models: any[] = localModels();
  const rows = models.map(model => {
    const choice = shareChoice(model, getState().node.groups);
    const ticked = model.share_requested || choice.preselected;
    return checkboxChoice({ tip: choice.selectable ? 'Tick to share this model' : choice.reason, label: model.name, description: choice.reason, checked: Boolean(ticked), disabled: !choice.selectable, data: { choose: model.name } });
  }).join('');
  openDialog({ title: 'Choose what to share', titleTag: 'h3', body: `
    <div class="prose"><p>Checked models can become available to public peers. Review the preselected models before saving. To change private or unclear-license models, choose Public individually in Library.</p></div>
    <div class="choices">${rows}</div>
    ${statusLine({ id: 'share-error' })}
    <div class="inline">${button({ tip: 'Offer the ticked models to public peers', label: 'Share the ticked models', kind: 'primary', id: 'share-confirm', data: { action: 'share' } })}${button({ tip: 'Close without sharing', label: 'Cancel', id: 'share-cancel', data: { close: true } })}</div>`, actions: { share: () => changeSharing(async () => {
    const confirm = $<HTMLButtonElement>('share-confirm');
    confirm.disabled = true;
    const { settings, groups } = getState().node;
    const ticked = new Set([...$('modal').querySelectorAll<HTMLInputElement>('[data-choose]:checked')].map(box => box.dataset.choose));
    const removed = new Set(models.filter(model => model.share_requested && !ticked.has(model.name)).map(model => model.name));
    // A model may have become private while the chooser was open.
    const added = localModels().filter(model => ticked.has(model.name) && shareChoice(model, groups).preselected);
    const keep = name => !removed.has(name);
    try {
      await saveSettings({
        shared_models: [...new Set([...settings.shared_models.filter(keep), ...added.map(model => model.name)])],
        public_override: settings.public_override.filter(keep),
      });
    } catch (err) {
      confirm.disabled = false;
      $('share-error').textContent = Object.values(err.errors ?? {}).join('; ') || err.message;
      $('share-error').hidden = false;
      return;
    }
    storage.write(SHARE_CHOSEN_KEY, true);
    closeDialog();
    renderSetup();
  }) } });
}

// What earns Swarm Points, for an owner whose request was refused for lack of them, with the way to start.
export function showEarnCredit() {
  const models = localModels();
  openDialog({ title: 'How to earn Swarm Points', titleTag: 'h3', body: `
    <div class="prose">
      <p>Peers extend Swarm Points to the nodes that serve them. A peer you answer lets you use there what your answers earned, and peers that learn of your work from the receipts it signed extend you some Swarm Points too.</p>
      <p>Until you have earned some, each peer gives a newcomer a small starter allowance. <strong>Share a model</strong> and leave your node running to build your swarm ratio.</p>
    </div>
    <div class="modal-actions">${button({ tip: 'Close this', label: 'Close', id: 'earn-close', data: { close: true } })}${models.length ? button({ tip: 'Pick models to offer to peers', label: 'Choose what to share', kind: 'primary', id: 'earn-share', data: { action: 'share' } }) : button({ tip: 'Open the Engines settings', label: 'Connect an engine', kind: 'primary', id: 'earn-engine', data: { action: 'engine' } })}</div>`, actions: {
    share() {
      closeDialog();
      openShareChooser();
    },
    engine() {
      closeDialog();
      switchView('settings');
      showSettingsSection('engines');
    },
  } });
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountDialogs() {
  mountDialog();
}
