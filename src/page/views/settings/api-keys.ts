// Settings → API keys.
import { createApiKey, revokeApiKey, writeSettings } from '../../store/actions/settings.ts';
import { formatCredits, typedCount, typedCredits } from '../../shared/economy/money.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtRelativeTime, plural } from '../../lib/format.ts';
import { reloadNodeState, sendRequest } from '../../store/actions/node.ts';
import { getState } from '../../store/store.ts';
import { copyText } from '../../components/copy-button.ts';
import { button } from '../../components/button.ts';
import { $, part } from '../../components/dom.ts';
import { AS_SOME_CREDITS, lines } from './setting-readers.ts';
import { showSettingsStatus } from './settings-form.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';

// How each limit typed as a number is read, and what its owner is told when it cannot be; an empty field is no limit.
const AS_COUNT = { read: typedCount, invalid: 'Enter a whole number, such as 2,000 or 200k' };
const KEY_NUMBER_LIMITS = {
  requests_per_minute: AS_COUNT,
  tokens_per_day: AS_COUNT,
  max_price_per_million: { read: typedCredits, invalid: AS_SOME_CREDITS.invalid },
};
const usageText = used => `${plural(used.requests, 'request')}, ${plural(used.prompt_tokens + used.completion_tokens, 'token')}, ${formatCredits(used.credits)} points at peers`;

function keyLimitsText({ requests_per_minute: perMinute, tokens_per_day: perDay, max_price_per_million: price, models }) {
  const limits = [
    perMinute && `${perMinute} a minute`,
    perDay && `${perDay.toLocaleString()} tokens a day`,
    price && `peers at ${formatCredits(price)} points per million at most`,
    models && `only ${models.join(', ')}`,
  ].filter(Boolean);
  return limits.length ? limits.join(' · ') : 'No limits';
}

// When a key was made, and when a request last came through it.
function keyDatesText({ created_at: created, last_used_at: lastUsed }) {
  const used = lastUsed ? `last used ${fmtRelativeTime(lastUsed)}` : 'never used';
  return `Created ${new Date(created).toLocaleDateString()} · ${used}`;
}

function keyCard(key) {
  const action = key.revoked ? '<span class="muted">Revoked</span>' : button({ tip: 'Stop this key working (asks first)', label: 'Revoke', data: { keyRevoke: key.id } });
  return `<section class="group-card" data-key="${esc(key.id)}">
      <div class="group-head"><strong>${esc(key.name)}</strong><span class="muted mono">${esc(key.prefix)}</span><span class="spacer"></span>${action}</div>
      <p class="hint">${esc(keyDatesText(key))}</p>
      <p class="hint">${esc(keyLimitsText(key.limits))}</p>
      <p class="hint">Today: ${esc(usageText(key.today))}. Last 30 days: ${esc(usageText(key.last_30_days))}.</p>
    </section>`;
}

export function renderApiKeys() {
  const { listener, keys } = getState().node.api_keys;
  const origin = location.origin.replace('127.0.0.1', 'localhost');
  $<HTMLInputElement>('k-local-openai').value = `${origin}/v1`;
  $<HTMLInputElement>('k-local-anthropic').value = origin;
  // The field follows the setting when it changes, and is otherwise left as the owner is typing it.
  const field = $<HTMLInputElement>('k-listen');
  if (field.dataset.shown !== getState().node.settings.api_listen) field.value = field.dataset.shown = getState().node.settings.api_listen;
  $('k-listening').textContent = listener.url ? `Answering at ${listener.url}/v1 for anyone with a key.`
    : listener.error ? `Not listening: ${listener.error}` : 'Off. Write host:port, such as 127.0.0.1:8090 for this machine alone behind a proxy or tunnel; 0.0.0.0 means every network interface.';
  part('k-list').html = keys.length ? keys.map(keyCard).join('') : '<p class="hint">No keys yet.</p>';
}

async function keyAction(endpoint, body, done) {
  try {
    const result = await sendRequest(endpoint, body);
    showSettingsStatus(done, 'ok');
    return result;
  } catch (err) {
    showSettingsStatus(err.message, 'err');
    return null;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountApiKeys() {
  $('k-listen-save').addEventListener('click', () => keyAction(writeSettings, { api_listen: $<HTMLInputElement>('k-listen').value.trim() }, 'Listening address saved'));
  $('k-create').addEventListener('click', async () => {
    const typed = {};
    for (const [limit, { read, invalid }] of Object.entries(KEY_NUMBER_LIMITS)) {
      const text = $<HTMLInputElement>(`k-${limit}`).value.trim();
      if (!text) continue;
      typed[limit] = read(text);
      // Unreadable or zero: a limit of none would be a key that can do nothing.
      if (!typed[limit]) return showSettingsStatus(`${document.querySelector(`label[for="k-${limit}"]`).textContent}: ${invalid}`, 'err');
    }
    const models = lines($<HTMLTextAreaElement>('k-models').value);
    const made = await keyAction(createApiKey, { name: $<HTMLInputElement>('k-name').value, limits: { ...typed, ...(models.length && { models }) } }, 'Key created. Copy it now');
    $('k-made').hidden = !made;
    $<HTMLInputElement>('k-secret').value = made?.key ?? '';
    if (made) {
      for (const id of ['k-name', 'k-models', ...Object.keys(KEY_NUMBER_LIMITS).map(limit => `k-${limit}`)]) $<HTMLInputElement | HTMLTextAreaElement>(id).value = '';
      try { await reloadNodeState(); } catch {}
    }
  });
  $('k-copy').addEventListener('click', e => copyText(e.currentTarget as HTMLElement, $<HTMLInputElement>('k-secret').value));
  $('k-copy-openai').addEventListener('click', e => copyText(e.currentTarget as HTMLElement, $<HTMLInputElement>('k-local-openai').value));
  $('k-copy-anthropic').addEventListener('click', e => copyText(e.currentTarget as HTMLElement, $<HTMLInputElement>('k-local-anthropic').value));
  $('k-list').addEventListener('click', async e => {
    const id = (e.target as HTMLElement).closest<HTMLElement>('[data-key-revoke]')?.dataset.keyRevoke;
    if (!id) return;
    const sure = await confirmDialog({ title: 'Revoke this key?', message: 'Every program that uses it is refused from now on. A revoked key cannot be turned back on; make a new one instead.', confirmLabel: 'Revoke key', danger: true });
    if (sure) keyAction(revokeApiKey, { id }, 'Key revoked: it opens nothing from now on');
  });
  // Enter in these fields must not save the rest of the settings form.
  $('settings-form').querySelector<HTMLElement>('[data-section="keys"]').addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.target as HTMLElement).tagName === 'INPUT') e.preventDefault();
  });
}
