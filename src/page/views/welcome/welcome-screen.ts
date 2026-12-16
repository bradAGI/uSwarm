// The welcome screen: the full-window first run.
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize } from '../../lib/format.ts';
import { pullHf } from '../../store/actions/models.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { installManagedEngine, saveSettings } from '../../store/actions/settings.ts';
import { DISCLAIMER_KEY, storage } from '../../store/storage.ts';
import { getState, update } from '../../store/store.ts';
import { $ } from '../../components/dom.ts';
import { renderDiscover } from '../discover/discover-list.ts';
import { isActiveDownload } from '../models/model-pane.ts';
import { fillSettings } from '../settings/settings-form.ts';
import { discoverPaneControl, switchView } from '../shell/sidebar.ts';

// The model the second step offers: the file as its repository lists it (size read 2026-12-11).
const FIRST_MODEL = {
  publisher: 'Qwen',
  name: 'Qwen3-4B',
  repo: 'Qwen/Qwen3-4B-GGUF',
  revision: 'main',
  file: 'Qwen3-4B-Q4_K_M.gguf',
  bytes: 2_497_280_256,
  tags: ['Q4_K_M', '4B', 'Apache-2.0'],
};
// The settings the third step offers, each shown only where it applies.
const WELCOME_TOGGLES = [
  { id: 'w-privacy-relay', setting: 'privacy_relay_only', title: 'Relay-only privacy mode', hint: 'Route peer traffic through relays to hide your IP address and nickname.', shown: () => true },
  { id: 'w-share-new', setting: 'share_new_models', title: 'Share open-license models automatically', hint: 'Offer each new open-license model to peers and build your swarm ratio.', shown: () => true },
  { id: 'w-seed-files', setting: 'share_model_files', title: 'Seed downloaded model files', hint: 'Let connected peers download the verified model files you share.', shown: () => true },
  { id: 'w-start-login', setting: 'start_at_login', title: 'Start µSwarm at login', hint: 'Launch quietly in the menu bar when you log in.', shown: () => Boolean(getState().node.shell?.can_start_at_login) },
  { id: 'w-auto-update', setting: 'auto_update', title: 'Check for updates automatically', hint: 'Check GitHub Releases in the background and install on restart (SHA-512 checksum checked; off by default while builds are unsigned).', shown: () => Boolean(getState().node.shell) },
];

let welcomeStartedDownload = false;

const engineToInstall = () => Boolean(getState().node?.managed_engine && !getState().node.managed_engine.installed && getState().node.managed_engine.status !== 'installing');

function welcomeEngineStatus(m) {
  if (!m) return ['muted', 'Not available on this node. Add an engine of your own under Engines.'];
  if (m.status === 'running') return ['ok', 'Running'];
  if (m.status === 'installing') return ['muted', `Installing… ${m.progress ?? 0}%`];
  if (m.installed) return ['ok', m.source === 'managed' && m.version ? `Installed · ${m.version}` : `Ready (${m.source_label ?? 'system'})`];
  if (m.status === 'error') return ['err', m.error ?? 'Could not be installed'];
  return ['muted', 'Not installed yet — installs automatically when you download below'];
}

function welcomeFirstModelState() {
  if (!getState().node) return { status: 'missing', pct: 0 };
  const targetFile = FIRST_MODEL.file.toLowerCase();
  const targetRepo = FIRST_MODEL.repo.toLowerCase();
  const baseRepo = targetRepo.replace(/-gguf$/, '');
  const matchesText = v => typeof v === 'string' && (v.toLowerCase().includes(targetFile) || v.toLowerCase() === targetRepo || v.toLowerCase() === baseRepo);

  const downloads = getState().node.downloads ?? [];
  const activeDl = downloads.find(d => isActiveDownload(d) && (matchesText(d.repo) || matchesText(d.file) || matchesText(d.name) || matchesText(d.path)));
  if (activeDl) {
    const pct = activeDl.total_bytes ? Math.min(100, Math.round(100 * activeDl.downloaded_bytes / activeDl.total_bytes)) : 0;
    return { status: 'downloading', pct, verifying: activeDl.status === 'verifying' };
  }
  const doneDl = downloads.find(d => d.status === 'completed' && (matchesText(d.repo) || matchesText(d.file) || matchesText(d.name) || matchesText(d.path)));
  if (doneDl) return { status: 'ready', pct: 100 };

  const inSeeded = (getState().node.seeded_models ?? []).some(m => matchesText(m.path) || matchesText(m.name) || matchesText(m.repository) || matchesText(m.converted_from));
  if (inSeeded) return { status: 'ready', pct: 100 };

  const inLocal = (getState().node.local_models ?? []).some(m => matchesText(m.name) || matchesText(m.repository) || matchesText(m.converted_from) || matchesText(m.declared_name));
  if (inLocal) return { status: 'ready', pct: 100 };

  const inManaged = (getState().node.managed_engine?.available_models ?? []).some(m => matchesText(m.path) || matchesText(m.name));
  if (inManaged) return { status: 'ready', pct: 100 };

  return { status: 'missing', pct: 0 };
}

// The engine row, model status, and button wording follow the node's state while the second step shows.
export function renderWelcomeEngine() {
  const m = getState().node?.managed_engine;
  const [tone, text] = welcomeEngineStatus(m);
  const action = m?.installed || m?.status === 'running'
    ? '<span class="welcome-ready">✓ Ready</span>'
    : engineToInstall() ? '<button type="button" class="btn btn-sm" id="welcome-install-engine-btn">Install</button>' : '';
  $('welcome-engine').innerHTML = `<div class="welcome-card-head">
    <span class="welcome-card-name"><strong>llama-server</strong><span class="welcome-pill">Managed</span></span>
    <span class="welcome-card-tags"><span>GGUF</span>${action}</span>
  </div>
  <p class="welcome-status" data-tone="${tone}">${esc(text)}</p>`;

  const fm = welcomeFirstModelState();
  const extraTag = fm.status === 'ready'
    ? '<span class="welcome-ready">✓ Downloaded</span>'
    : fm.status === 'downloading'
      ? `<span class="welcome-pill">${fm.verifying ? 'Verifying…' : `Downloading ${fm.pct}%`}</span>`
      : '';
  $('welcome-model-tags').innerHTML = FIRST_MODEL.tags.map(tag => `<span>${esc(tag)}</span>`).join('') + extraTag;

  const btn = $('welcome-download-btn');
  const skipLink = $('welcome-next-btn');
  if (fm.status === 'ready') {
    btn.innerHTML = engineToInstall() ? 'Install engine &amp; continue →' : 'Continue →';
    skipLink.hidden = true;
  } else if (fm.status === 'downloading') {
    btn.innerHTML = 'Continue while downloading →';
    skipLink.hidden = true;
  } else {
    btn.innerHTML = `↓ ${engineToInstall() ? 'Install engine &amp; download' : 'Download'} ${esc(FIRST_MODEL.name)}<span class="welcome-cta-size">${fmtSize(FIRST_MODEL.bytes)}</span>`;
    skipLink.hidden = false;
  }
}

export function fillWelcomeToggles() {
  for (const t of WELCOME_TOGGLES) {
    $(t.id).closest<HTMLElement>('.welcome-toggle').hidden = !getState().node || !t.shown();
    $<HTMLInputElement>(t.id).checked = Boolean(getState().node?.settings[t.setting]);
  }
  $('welcome-downloading').hidden = !welcomeStartedDownload;
  $('welcome-downloading').textContent = `Downloading ${FIRST_MODEL.name} in the background — Transfers will open next.`;
}

function showWelcomeStep(step) {
  update({ welcomeStep: step });
  for (const id of ['welcome-error', 'welcome-error-3']) $(id).hidden = true;
  if (step === 3) renderWelcomeEngine();
  if (step === 4) fillWelcomeToggles();
  for (const el of document.querySelectorAll<HTMLElement>('[data-welcome-step]')) {
    el.hidden = el.dataset.welcomeStep !== String(step);
    // The step itself takes the focus, so that Tab starts at its top and no button is ringed unasked.
    if (!el.hidden) el.focus();
  }
}

function openWelcomeScreen() {
  welcomeStartedDownload = false;
  $('welcome-details').hidden = true;
  $('welcome-screen').hidden = false;
  showWelcomeStep(1);
}

function closeWelcomeScreen() {
  storage.write(DISCLAIMER_KEY, 1);
  $('welcome-screen').hidden = true;
}

export function showDisclaimer() {
  if (storage.read(DISCLAIMER_KEY, null)) return;
  openWelcomeScreen();
}

// The engine's whole download is awaited by the node, so nothing here waits for it: the row
// follows the pushed state, and a failure arrives there as the engine's own error.
function installWelcomeEngine() {
  installManagedEngine().then(receiveNodeState, err => console.warn(`Managed engine install: ${err.message}`));
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountWelcomeScreen() {
  $('welcome-model-publisher').textContent = FIRST_MODEL.publisher;
  $('welcome-model-name').textContent = FIRST_MODEL.name;
  $('welcome-model-tags').innerHTML = FIRST_MODEL.tags.map(tag => `<span>${esc(tag)}</span>`).join('');
  $('welcome-toggles').innerHTML = WELCOME_TOGGLES.map(t => `<label class="welcome-toggle" for="${t.id}"><span><strong>${esc(t.title)}</strong><small>${esc(t.hint)}</small></span><input type="checkbox" id="${t.id}"></label>`).join('');

  $('disclaimer-accept-btn').addEventListener('click', () => {
    storage.write(DISCLAIMER_KEY, 1);
    showWelcomeStep(2);
  });
  $('welcome-terms-toggle').addEventListener('click', () => {
    const details = $('welcome-details');
    details.hidden = !details.hidden;
    $('welcome-screen').classList.toggle('terms-open', !details.hidden);
  });
  $('welcome-back-btn').addEventListener('click', () => showWelcomeStep(1));
  $('welcome-how-next-btn').addEventListener('click', () => showWelcomeStep(3));
  $('welcome-back-3').addEventListener('click', () => showWelcomeStep(2));
  $('welcome-back-4').addEventListener('click', () => showWelcomeStep(3));
  $('welcome-skip-btn').addEventListener('click', closeWelcomeScreen);
  $('welcome-skip-btn-3').addEventListener('click', closeWelcomeScreen);
  $('welcome-skip-btn-4').addEventListener('click', closeWelcomeScreen);
  $('welcome-next-btn').addEventListener('click', () => showWelcomeStep(4));
  $('welcome-engine').addEventListener('click', e => {
    if ((e.target as HTMLElement).closest<HTMLElement>('#welcome-install-engine-btn')) installWelcomeEngine();
  });
  $('welcome-download-btn').addEventListener('click', async e => {
    const button = e.currentTarget as HTMLButtonElement;
    button.disabled = true;
    $('welcome-error').hidden = true;
    if (engineToInstall()) installWelcomeEngine();
    const fm = welcomeFirstModelState();
    if (fm.status === 'ready' || fm.status === 'downloading') {
      welcomeStartedDownload = fm.status === 'downloading';
      button.disabled = false;
      showWelcomeStep(4);
      return;
    }
    try {
      const { repo, revision, file } = FIRST_MODEL;
      const pulled = await pullHf({ repo, revision, file });
      receiveNodeState(pulled.state);
      welcomeStartedDownload = true;
      showWelcomeStep(4);
    } catch (err) {
      $('welcome-error').textContent = err.message;
      $('welcome-error').hidden = false;
    } finally {
      button.disabled = false;
    }
  });
  $('welcome-toggles').addEventListener('change', () => { $('welcome-error-3').hidden = true; });
  $('welcome-finish-btn').addEventListener('click', async e => {
    const button = e.currentTarget as HTMLButtonElement;
    const changed = getState().node ? WELCOME_TOGGLES.filter(t => t.shown() && $<HTMLInputElement>(t.id).checked !== Boolean(getState().node.settings[t.setting])) : [];
    button.disabled = true;
    $('welcome-error-3').hidden = true;
    try {
      if (changed.length) {
        await saveSettings(Object.fromEntries(changed.map(t => [t.setting, $<HTMLInputElement>(t.id).checked])));
        fillSettings();
      }
    } catch (err) {
      $('welcome-error-3').textContent = Object.values(err.errors ?? {}).join('; ') || err.message;
      $('welcome-error-3').hidden = false;
      return;
    } finally {
      button.disabled = false;
    }
    closeWelcomeScreen();
    if (!welcomeStartedDownload) return;
    update({ discoverTab: 'transfers' });
    switchView('discover');
    discoverPaneControl.expand();
    renderDiscover();
  });
  $('show-welcome-btn')?.addEventListener('click', openWelcomeScreen);
}
