// The welcome screen: the full-window first run.
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize } from '../../lib/format.ts';
import { pullHf } from '../../store/actions/models.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { installManagedEngine, saveSettings } from '../../store/actions/settings.ts';
import { DISCLAIMER_KEY, storage } from '../../store/storage.ts';
import { getState, update } from '../../store/store.ts';
import { icon } from '../../components/icon.ts';
import { button } from '../../components/button.ts';
import { $, into } from '../../components/dom.ts';
import { trailingSwitch } from '../../components/switch.ts';
import { renderDiscover } from '../discover/discover-list.ts';
import { isActiveDownload } from '../models/model-pane.ts';
import { fillSettings } from '../settings/settings-form.ts';
import { discoverPaneControl, switchView } from '../shell/sidebar.ts';
import { chooseTheme, isDarkShown, onThemeChange } from '../shell/theme.ts';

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
// The settings the last step offers, each shown only where it applies, in the words Settings uses.
const WELCOME_TOGGLES = [
  { id: 'w-public-network', setting: 'public_network', title: 'Connect to the public peer network', tip: 'Find and connect to peers over public Nostr relays and the Mainline DHT', hint: 'Off keeps µSwarm local and private groups only until you turn it on here or in Settings.', shown: () => true },
  { id: 'w-privacy-relay', setting: 'privacy_relay_only', title: 'Hide IP address & nickname (relay-only mode)', tip: 'Peers reach you only through relays', hint: 'Routes all peer traffic through relays instead of direct IP connections, disables Mainline DHT announcements, and hides your nickname.', shown: () => true },
  { id: 'w-share-new', setting: 'share_new_models', title: 'Share new open-license models automatically', tip: 'Offer each new model whose license allows it to peers', hint: 'Offers each new model whose license allows sharing to peers once it can answer.', shown: () => true },
  { id: 'w-seed-files', setting: 'share_model_files', title: 'Let peers download shared model files', tip: 'Peers can download the files of the models you share', hint: 'Connected peers can pull verified weights you share over encrypted iroh QUIC.', shown: () => true },
  { id: 'w-start-login', setting: 'start_at_login', title: 'Start at login', tip: 'Start µSwarm when you log in to this computer', hint: 'In the menu bar or tray, without a window.', shown: () => Boolean(getState().node.shell?.can_start_at_login) },
  { id: 'w-auto-update', setting: 'auto_update', title: 'Check and download updates automatically', tip: 'Download new versions of µSwarm by itself', hint: 'Checks GitHub Releases on launch and periodically, and prepares updates to install on restart (SHA-512 checksum verified).', shown: () => Boolean(getState().node.shell) },
];

// The last step's checklist: what this node can already do, from the state it pushes. Nothing
// here is asked for; each line says what is true now and where to change it.
export function renderWelcomeChecks() {
  const node = getState().node;
  if (!node) return;
  const reachable = node.engines.filter(engine => !engine.error);
  const managed = node.managed_engine;
  const relays = node.settings.nostr_relays?.length ?? 0;
  const dht = (node.settings.dht_bootstrap?.length ?? 0) > 0;
  const checks = [
    reachable.length || managed?.status === 'running'
      ? ['ok', 'Engine', `${reachable.length ? `${reachable.length === 1 ? 'An engine answers' : `${reachable.length} engines answer`}` : 'llama-server is running'}, so models run on this device.`]
      : ['wait', 'Engine', 'No engine answers yet. Add one later under Settings › Engines.'],
    node.peers.length
      ? ['ok', 'Peers', `Connected to ${node.peers.length === 1 ? '1 peer' : `${node.peers.length} peers`}.`]
      : ['wait', 'Peers', 'No peers yet. They appear as your node finds them.'],
    !node.settings.public_network
      ? ['ok', 'Discovery', 'Local-only mode: no public Nostr or DHT connections until you opt in below or join a private group.']
      : relays || dht
        ? ['ok', 'Discovery', `Finding peers through ${[relays && `${relays} Nostr ${relays === 1 ? 'relay' : 'relays'}`, dht && 'the Mainline DHT'].filter(Boolean).join(' and ')}.`]
        : ['wait', 'Discovery', 'No relay or DHT entry point is set, so peers find you only by address.'],
  ];
  into($('welcome-checks')).html = checks.map(([tone, title, text]) =>
    `<li class="welcome-check" data-tone="${esc(tone)}">${icon(tone === 'ok' ? 'check' : 'info')}<span><strong>${esc(title)}</strong> ${esc(text)}</span></li>`).join('');
}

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

  const inLocal = (getState().node.engines ?? []).flatMap(engine => engine.models).some(m => matchesText(m.name) || matchesText(m.repository) || matchesText(m.converted_from) || matchesText(m.declared_name));
  if (inLocal) return { status: 'ready', pct: 100 };

  const inManaged = (getState().node.managed_engine?.available_models ?? []).some(m => matchesText(m.path) || matchesText(m.name));
  if (inManaged) return { status: 'ready', pct: 100 };

  return { status: 'missing', pct: 0 };
}

// The engine row, model status, and button wording follow the node's state while the second step shows.
export function renderWelcomeEngine() {
  const m = getState().node?.managed_engine;
  const [tone, text] = welcomeEngineStatus(m);
  // The button below installs the engine with the model, so the row only says how it stands.
  const action = m?.installed || m?.status === 'running' ? `<span class="welcome-ready">${icon('check')}Ready</span>` : '';
  into($('welcome-engine')).html = `<div class="welcome-card-head">
    <span class="welcome-card-name"><strong>llama-server</strong><span class="welcome-pill">Managed</span></span>
    <span class="welcome-card-tags"><span>GGUF</span>${action}</span>
  </div>
  <p class="welcome-status" data-tone="${tone}">${esc(text)}</p>`;

  const fm = welcomeFirstModelState();
  const extraTag = fm.status === 'ready'
    ? `<span class="welcome-ready">${icon('check')}Downloaded</span>`
    : fm.status === 'downloading'
      ? `<span class="welcome-pill">${fm.verifying ? 'Verifying…' : `Downloading ${fm.pct}%`}</span>`
      : '';
  into($('welcome-model-tags')).html = FIRST_MODEL.tags.map(tag => `<span>${esc(tag)}</span>`).join('') + extraTag;

  const btn = $('welcome-download-btn');
  const skipLink = $('welcome-next-btn');
  if (fm.status === 'ready') {
    into(btn).html = `${engineToInstall() ? 'Install engine &amp; continue' : 'Continue'}${icon('arrowRight')}`;
    skipLink.hidden = true;
  } else if (fm.status === 'downloading') {
    into(btn).html = `Continue while downloading${icon('arrowRight')}`;
    skipLink.hidden = true;
  } else {
    into(btn).html = `<span class="welcome-cta__label">${icon('download')}${engineToInstall() ? 'Install engine &amp; download' : 'Download'} ${esc(FIRST_MODEL.name)}</span><span class="welcome-cta-size">${esc(fmtSize(FIRST_MODEL.bytes))}</span>`;
    skipLink.hidden = false;
  }
}

// The theme is the page's own preference, kept in this browser, so it changes at once rather than on Continue.
const THEME_CHOICES = [{ theme: 'light', label: 'Light', icon: 'sun' }, { theme: 'dark', label: 'Dark', icon: 'moon' }] as const;
const welcomeThemeRow = () => `<div class="welcome-toggle welcome-theme" role="group" aria-labelledby="w-theme-title" aria-describedby="w-theme-hint"><span><strong id="w-theme-title">Appearance</strong><small id="w-theme-hint">Light or dark look. The toolbar’s theme button can also follow your system.</small></span><span class="segmented" id="w-theme">${
  THEME_CHOICES.map(c => button({ kind: 'bare', label: c.label, html: icon(c.icon), tip: `Show the ${c.label.toLowerCase()} look`, pressed: false, data: { theme: c.theme } })).join('')}</span></div>`;
const fillWelcomeTheme = () => {
  const shown = isDarkShown() ? 'dark' : 'light';
  for (const b of $('w-theme').querySelectorAll<HTMLElement>('button[data-theme]')) b.setAttribute('aria-pressed', String(b.dataset.theme === shown));
};

export function fillWelcomeToggles() {
  fillWelcomeTheme();
  for (const t of WELCOME_TOGGLES) {
    $(t.id).closest<HTMLElement>('.welcome-toggle').hidden = !getState().node || !t.shown();
    $<HTMLInputElement>(t.id).checked = Boolean(getState().node?.settings[t.setting]);
  }
  renderWelcomeChecks();
  $('welcome-downloading').hidden = !welcomeStartedDownload;
  $('welcome-downloading').textContent = `Downloading ${FIRST_MODEL.name} in the background — Transfers will open next.`;
}

// How long a step takes to fade out as the next one comes in (views/welcome.css); none when the
// owner asks for less motion.
const STEP_FADE_MS = 180;
const SCREEN_FADE_MS = 200;
const lessMotion = matchMedia('(prefers-reduced-motion: reduce)');
let leaving: { step: HTMLElement; timer: ReturnType<typeof setTimeout> } | null = null;

// Shows `step`: it comes in with a short slide while the one shown fades out in the same place.
function showWelcomeStep(step) {
  update({ welcomeStep: step });
  for (const id of ['welcome-error', 'welcome-error-3']) $(id).hidden = true;
  if (step === 3) renderWelcomeEngine();
  if (step === 4) fillWelcomeToggles();
  if (leaving) {
    clearTimeout(leaving.timer);
    leaving.step.hidden = true;
    leaving.step.classList.remove('is-leaving');
    leaving = null;
  }
  const animate = !lessMotion.matches && !$('welcome-screen').hidden;
  for (const el of document.querySelectorAll<HTMLElement>('[data-welcome-step]')) {
    const shown = el.dataset.welcomeStep === String(step);
    el.classList.remove('is-entering');
    if (shown) {
      el.hidden = false;
      if (animate) {
        void el.offsetWidth;
        el.classList.add('is-entering');
      }
      // The step itself takes the focus, so that Tab starts at its top and no button is ringed unasked.
      el.focus({ preventScroll: true });
    } else if (!el.hidden && animate) {
      el.classList.add('is-leaving');
      leaving = { step: el, timer: setTimeout(() => {
        el.hidden = true;
        el.classList.remove('is-leaving');
        leaving = null;
      }, STEP_FADE_MS) };
    } else {
      el.hidden = true;
    }
  }
}

// The terms open in place and close again (views/welcome.css moves them).
function setTermsOpen(open: boolean) {
  $('welcome-details').dataset.open = String(open);
  $('welcome-terms-toggle').setAttribute('aria-expanded', String(open));
  $('welcome-screen').classList.toggle('terms-open', open);
}

function openWelcomeScreen() {
  welcomeStartedDownload = false;
  setTermsOpen(false);
  $('welcome-screen').classList.remove('is-closing');
  showWelcomeStep(1);
  $('welcome-screen').hidden = false;
  $('welcome-screen').querySelector<HTMLElement>('[data-welcome-step]:not([hidden])')?.focus({ preventScroll: true });
}

// The screen fades out, then is gone.
function closeWelcomeScreen() {
  storage.write(DISCLAIMER_KEY, 1);
  const screen = $('welcome-screen');
  if (lessMotion.matches) {
    screen.hidden = true;
    return;
  }
  screen.classList.add('is-closing');
  setTimeout(() => {
    screen.hidden = true;
    screen.classList.remove('is-closing');
  }, SCREEN_FADE_MS);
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
  into($('welcome-model-tags')).html = FIRST_MODEL.tags.map(tag => `<span>${esc(tag)}</span>`).join('');
  into($('welcome-toggles')).html = welcomeThemeRow() + WELCOME_TOGGLES.map(t => trailingSwitch({ tip: t.tip, label: t.title, description: t.hint, id: t.id, className: 'welcome-toggle' })).join('');
  $('w-theme').addEventListener('click', e => {
    const choice = (e.target as HTMLElement).closest<HTMLElement>('button[data-theme]');
    if (choice) chooseTheme(choice.dataset.theme);
  });
  fillWelcomeTheme();
  onThemeChange(fillWelcomeTheme);

  $('disclaimer-accept-btn').addEventListener('click', () => {
    storage.write(DISCLAIMER_KEY, 1);
    showWelcomeStep(2);
  });
  $('welcome-terms-toggle').addEventListener('click', () => setTermsOpen($('welcome-details').dataset.open !== 'true'));
  $('welcome-back-btn').addEventListener('click', () => showWelcomeStep(1));
  $('welcome-how-next-btn').addEventListener('click', () => showWelcomeStep(3));
  $('welcome-back-3').addEventListener('click', () => showWelcomeStep(2));
  $('welcome-back-4').addEventListener('click', () => showWelcomeStep(3));
  $('welcome-skip-btn').addEventListener('click', closeWelcomeScreen);
  $('welcome-skip-btn-3').addEventListener('click', closeWelcomeScreen);
  $('welcome-skip-btn-4').addEventListener('click', closeWelcomeScreen);
  $('welcome-next-btn').addEventListener('click', () => showWelcomeStep(4));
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
