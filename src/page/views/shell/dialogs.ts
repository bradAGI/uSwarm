// Dialogs: one at a time, and the links handed to the page from outside (magnets, models, pipelines).
import { shareChoice } from '../../shared/models/model-status.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { startPipeline } from '../../store/actions/gpu-pool.ts';
import { changeSharing, pirateFaceDownload } from '../../store/actions/models.ts';
import { addPoolModel } from '../../store/actions/gpu-pool-models.ts';
import { clearExternalLink, saveSettings } from '../../store/actions/settings.ts';
import { SHARE_CHOSEN_KEY, storage } from '../../store/storage.ts';
import { getState, update } from '../../store/store.ts';
import { localModels, renderSetup } from '../chat/messages.ts';
import { $ } from '../../components/dom.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { switchView } from './sidebar.ts';

// One dialog at a time. Escape closes one that may be left unanswered, and the keyboard goes
// back to where it was; the first-run notice must be answered.
let modalDismissable = false;
let modalOpener = null;

export function openModal(html, dismissable) {
  modalOpener = document.activeElement;
  modalDismissable = dismissable;
  $('modal').innerHTML = html;
  $('modal-backdrop').classList.add('open');
  $('modal').focus();
}

export function closeModal() {
  $('modal-backdrop').classList.remove('open');
  $('modal').innerHTML = '';
  modalOpener?.focus();
}

let lastHandledPendingLinkId = null;

export function openPasteMagnetDialog() {
  openModal(`
    <h2>Open Magnet Link</h2>
    <p class="hint">Paste any BitTorrent <code>magnet:?xt=urn:btih:…</code> link for an open-weight model to download and verify it in µSwarm.</p>
    <form id="paste-magnet-form" class="modal-form">
      <label for="paste-magnet-input">Magnet link</label>
      <input type="text" id="paste-magnet-input" placeholder="magnet:?xt=urn:btih:…" spellcheck="false" autocomplete="off" required>
      <p class="status-msg err" id="paste-magnet-err" hidden></p>
      <div class="modal-actions">
        <button type="button" class="btn" id="paste-magnet-cancel">Cancel</button>
        <button type="submit" class="btn btn-primary" id="paste-magnet-go">Download Model</button>
      </div>
    </form>
  `, true);
  const input = $<HTMLInputElement>('paste-magnet-input');
  const errEl = $('paste-magnet-err');
  $('paste-magnet-cancel').addEventListener('click', closeModal);
  $('paste-magnet-form').addEventListener('submit', async e => {
    e.preventDefault();
    const raw = input.value.trim();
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
      closeModal();
      switchView('models', 'local');
    } catch (err) {
      btn.disabled = false;
      btn.textContent = 'Download Model';
      errEl.textContent = err.message;
      errEl.hidden = false;
    }
  });
  input.focus();
}

export function handlePendingLink() {
  const link = getState().node?.pending_link;
  if (!link || !link.id || link.id === lastHandledPendingLinkId) return;
  lastHandledPendingLinkId = link.id;
  const clearLink = () => clearExternalLink(link.id).catch(() => {});

  if (link.kind === 'magnet') {
    const relayBlocked = Boolean(getState().node?.settings?.privacy_relay_only);
    openModal(`
      <h2>Download Model from Magnet Link</h2>
      <p><strong>${esc(link.name || 'BitTorrent model')}</strong></p>
      <p class="hint mono break-all">Infohash: ${esc(link.infohash || '')}</p>
      ${relayBlocked
        ? '<p class="status-msg err">Relay-only privacy mode is currently ON, which disables direct BitTorrent downloads. Turn off Relay-only mode in Settings to download magnet links.</p>'
        : '<p class="hint">µSwarm will download verified model files into your Library and never execute remote code.</p>'}
      <p class="status-msg err" id="ext-link-err" hidden></p>
      <div class="modal-actions">
        <button type="button" class="btn" id="ext-link-cancel">Cancel</button>
        ${relayBlocked ? '' : '<button type="button" class="btn btn-primary" id="ext-link-accept">Download Model</button>'}
      </div>
    `, true);
    $('ext-link-cancel').addEventListener('click', () => { clearLink(); closeModal(); });
    $('ext-link-accept')?.addEventListener('click', async () => {
      const btn = $<HTMLButtonElement>('ext-link-accept');
      btn.disabled = true;
      btn.textContent = 'Starting…';
      try {
        await clearLink();
        await pirateFaceDownload({ magnet: link.uri });
        closeModal();
        switchView('models', 'local');
      } catch (err) {
        btn.disabled = false;
        btn.textContent = 'Download Model';
        const errEl = $('ext-link-err');
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    });
    return;
  }

  if (link.kind === 'model' && link.repo) {
    openModal(`
      <h2>Start Model in µSwarm</h2>
      <p><strong>${esc(link.repo)}</strong></p>
      <p class="hint">Runs locally on this device or automatically pools idle GPU Swarm peers while keeping prompts local.</p>
      <p class="status-msg err" id="ext-link-err" hidden></p>
      <div class="modal-actions">
        <button type="button" class="btn" id="ext-link-cancel">Cancel</button>
        <button type="button" class="btn btn-primary" id="ext-link-accept">▶ Start &amp; Chat</button>
      </div>
    `, true);
    $('ext-link-cancel').addEventListener('click', () => { clearLink(); closeModal(); });
    $('ext-link-accept').addEventListener('click', async () => {
      const btn = $<HTMLButtonElement>('ext-link-accept');
      btn.disabled = true;
      btn.textContent = 'Starting…';
      try {
        await clearLink();
        addPoolModel(link.repo, 'auto');
        update({ selectedPoolRepo: link.repo });
        await saveSettings({ pipeline_model_dir: link.repo, pipeline_swarm: 'auto' });
        await startPipeline({ model_dir: link.repo, swarm: 'auto' });
        closeModal();
        switchView('chat');
      } catch (err) {
        btn.disabled = false;
        btn.textContent = '▶ Start & Chat';
        const errEl = $('ext-link-err');
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    });
  }
}

// Every model of this device, to tick for sharing: ticked to begin with are those shared now and
// those that may be shared (src/shared/models/model-status.ts); the rest say why not. Nothing changes until the owner confirms.
export function openShareChooser() {
  const models: any[] = localModels();
  const rows = models.map(model => {
    const choice = shareChoice(model, getState().node.groups);
    const ticked = model.share_requested || choice.preselected;
    return `<label class="choice"><input type="checkbox" data-choose="${esc(model.name)}"${ticked ? ' checked' : ''}${choice.selectable ? '' : ' disabled'}>
      <span class="choice-main"><strong>${esc(model.name)}</strong>${choice.reason ? `<span>${esc(choice.reason)}</span>` : ''}</span></label>`;
  }).join('');
  openModal(`<h3>Choose what to share</h3>
    <div class="prose"><p>Checked models can become available to public peers. Review the preselected models before saving. To change private or unclear-license models, choose Public individually in Library.</p></div>
    <div class="choices">${rows}</div>
    <p class="status-msg err" id="share-error" hidden></p>
    <div class="inline"><button class="btn btn-primary" id="share-confirm">Share the ticked models</button><button class="btn" id="share-cancel">Cancel</button></div>`, true);
  $('share-cancel').onclick = closeModal;
  const confirm = $<HTMLButtonElement>('share-confirm');
  confirm.onclick = () => changeSharing(async () => {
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
    closeModal();
    renderSetup();
  });
}

// What earns Swarm Points, for an owner whose request was refused for lack of them, with the way to start.
export function showEarnCredit() {
  const models = localModels();
  openModal(`<h3>How to earn Swarm Points</h3>
    <div class="prose">
      <p>Peers extend Swarm Points to the nodes that serve them. A peer you answer lets you use there what your answers earned, and peers that learn of your work from the receipts it signed extend you some Swarm Points too.</p>
      <p>Until you have earned some, each peer gives a newcomer a small starter allowance. <strong>Share a model</strong> and leave your node running to build your swarm ratio.</p>
    </div>
    <div class="inline">${models.length ? '<button class="btn btn-primary" id="earn-share">Choose what to share</button>' : '<button class="btn btn-primary" id="earn-engine">Connect an engine</button>'}<button class="btn" id="earn-close">Close</button></div>`, true);
  $('earn-close').onclick = closeModal;
  if (models.length) {
    $('earn-share').onclick = () => {
      closeModal();
      openShareChooser();
    };
  } else {
    $('earn-engine').onclick = () => {
      closeModal();
      switchView('settings');
      showSettingsSection('engines');
    };
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountDialogs() {
  $('modal-backdrop').addEventListener('click', e => {
    if (e.target === $('modal-backdrop') && modalDismissable) closeModal();
  });
  document.addEventListener('keydown', e => {
    const open = $('modal-backdrop').classList.contains('open');
    if (!open) return;
    if (e.key === 'Escape' && modalDismissable) return closeModal();
    if (e.key !== 'Tab') return;
    const focusable = [...$('modal').querySelectorAll<HTMLElement>('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')].filter(el => !el.hidden);
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable.at(-1);
    if (e.shiftKey && (document.activeElement === first || document.activeElement === $('modal'))) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  });
}
