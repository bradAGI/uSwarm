// Payments: the wallet, its settings and the disclosure that comes before them.
import { formatTokenAmount, fromBaseUnits, toBaseUnits, TOKEN_DECIMALS } from '../../shared/economy/money.ts';
import { esc } from '../../shared/ui/html.ts';
import { plural, usd } from '../../shared/format.ts';
import { paymentsExportUrl } from '../../node-api/client.ts';
import { acceptPaymentDisclosure, fetchBindingStatement, fetchRecoveryKey, fetchWallet, withdraw } from '../../store/actions/payments.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { getState } from '../../store/store.ts';
import { copyText } from '../components/clipboard.ts';
import { $, part } from '../components/dom.ts';
import { closeModal, openModal } from '../dialogs.ts';
import { clearRefusal, explainRefusal, nameOf } from './settings-form.ts';

// Amounts of the payment token, real money: shown in whole tokens and kept by the node in its base units (src/shared/economy/money.ts).
const AMOUNT_FIELDS = ['payment_min_sale', 'payment_max_per_payment', 'payment_max_per_day'];
// Each switch, by its setting, and what the node reports of it: whether that is being done now.
const PAYMENT_SWITCHES = { accept_payments: 'accepting', pay_automatically: 'paying' };
const PAYMENT_STATUS = {
  settled: 'Received',
  settling: 'Being settled, or interrupted: looked up on the chain',
  not_settled: 'Never settled',
  confirmed: 'Confirmed on the chain',
  unconfirmed: 'Unconfirmed: the provider\'s word only',
  signed: 'Waiting for the provider',
  lapsed: 'Never collected',
};
const settler = () => document.querySelector<HTMLInputElement>('input[name="p-settler"]:checked')?.value;

function showPaymentsStatus(message, tone) {
  $('payments-status').textContent = message;
  $('payments-status').className = `status-msg ${tone}`;
}

async function renderBinding() {
  const address = $<HTMLInputElement>('p-payment_pay_to').value.trim();
  $('p-binding').hidden = !address;
  if (!address) return;
  try {
    $<HTMLTextAreaElement>('p-binding-statement').value = (await fetchBindingStatement(address)).statement;
  } catch (err) {
    $<HTMLTextAreaElement>('p-binding-statement').value = err.message;
  }
}

function networkDefaults(networkId) {
  return getState().node?.payments?.networks?.[networkId] ?? null;
}

export function fillPayments() {
  const { settings, payments } = getState().node;
  for (const key of AMOUNT_FIELDS) $<HTMLInputElement>(`p-${key}`).value = fromBaseUnits(settings[key], TOKEN_DECIMALS);
  const known = Object.entries(payments.networks as Record<string, any>).map(([id, network]) => [id, `${network.name}, USDC`]);
  const options = Object.hasOwn(payments.networks, settings.payment_network) ? known : [...known, [settings.payment_network, `${settings.payment_network}, ${settings.payment_asset.name}`]];
  $('p-payment_network').innerHTML = options.map(([id, label]) => `<option value="${esc(id)}">${esc(label)}</option>`).join('');
  $<HTMLSelectElement>('p-payment_network').value = settings.payment_network;
  const defaults = networkDefaults(settings.payment_network);
  $<HTMLInputElement>('p-payment_rpc_url').value = '';
  $<HTMLInputElement>('p-payment_rpc_url').placeholder = settings.payment_rpc_url
    ? `Saved: ${settings.payment_rpc_url}`
    : defaults?.rpcUrl
      ? `Default: ${defaults.rpcUrl}`
      : 'https://… (custom RPC server)';
  $('p-rpc-remove').hidden = !settings.payment_rpc_url;
  $('p-rpc-note').textContent = settings.payment_rpc_url
    ? 'Using your saved custom RPC server to read balances and confirm payments.'
    : defaults?.rpcUrl
      ? `Using Base's public RPC (${defaults.rpcUrl}) by default. Paste a custom Alchemy/QuickNode URL to override.`
      : 'Set an RPC server to read balances and confirm payments on-chain.';
  const self = settings.payment_facilitator === payments.self_facilitator;
  for (const radio of document.querySelectorAll<HTMLInputElement>('input[name="p-settler"]')) radio.checked = radio.value === (self ? 'self' : 'facilitator');
  $<HTMLInputElement>('p-payment_facilitator').value = self ? '' : (settings.payment_facilitator || defaults?.facilitatorUrl || '');
  $<HTMLInputElement>('p-sanctions_list_url').value = settings.sanctions_list_url;
  $<HTMLInputElement>('p-payment_pay_to').value = settings.payment_pay_to;
  $<HTMLInputElement>('p-payment_pay_to_signature').value = settings.payment_pay_to_signature;
  $('p-daily-cap-hint').textContent = `Per-payment cap: ${fromBaseUnits(settings.payment_max_per_payment, TOKEN_DECIMALS)} USDC (editable in Advanced).`;
  clearRefusal($('wallet-form'));
  renderBinding();
}

// The payment settings as the fields have them, switches aside. Throws when an amount is not one.
function paymentsPatch({ forKey = null } = {}) {
  const netId = $<HTMLSelectElement>('p-payment_network').value;
  const defaults = networkDefaults(netId);
  let facilitator = settler() === 'self'
    ? getState().node.payments.self_facilitator
    : $<HTMLInputElement>('p-payment_facilitator').value.trim();
  // 1-click default: on testnets with a public facilitator use it; on Base Mainnet default to self-settle over Base RPC.
  if (forKey === 'accept_payments' && !facilitator) {
    facilitator = defaults?.facilitatorUrl || getState().node.payments.self_facilitator;
  }
  const patch: Record<string, any> = {
    payment_facilitator: facilitator,
    sanctions_list_url: $<HTMLInputElement>('p-sanctions_list_url').value.trim(),
    payment_pay_to: $<HTMLInputElement>('p-payment_pay_to').value.trim(),
    payment_pay_to_signature: $<HTMLInputElement>('p-payment_pay_to').value.trim() ? $<HTMLInputElement>('p-payment_pay_to_signature').value.trim() : '',
  };
  for (const key of AMOUNT_FIELDS) {
    const text = $<HTMLInputElement>(`p-${key}`).value.trim();
    patch[key] = toBaseUnits(text, TOKEN_DECIMALS);
    if (patch[key] === null) {
      const err: Error & { field?: string } = new Error(`${nameOf(key)}: enter an amount of USDC such as 0.05, with at most ${TOKEN_DECIMALS} decimals`);
      err.field = `p-${key}`;
      throw err;
    }
  }
  if (patch.payment_max_per_day < patch.payment_max_per_payment) {
    patch.payment_max_per_payment = patch.payment_max_per_day;
  }
  const network = getState().node.payments.networks[netId];
  if (network) Object.assign(patch, { payment_network: netId, payment_asset: network.asset });
  const rpcInput = $<HTMLInputElement>('p-payment_rpc_url').value.trim();
  if (rpcInput) {
    patch.payment_rpc_url = rpcInput;
  } else if (forKey && !getState().node.settings.payment_rpc_url && defaults?.rpcUrl) {
    // 1-click default Base RPC so balance & on-chain confirmation work immediately with zero API keys!
    patch.payment_rpc_url = defaults.rpcUrl;
  }
  return patch;
}

function dismissInlineDisclosure() {
  const box = $('payment-disclosure-inline');
  box.hidden = true;
  box.innerHTML = '';
}

// Saves `patch`; `fromForm` says it holds every field, which are then shown as the node stored them.
async function savePayments(patch, fromForm) {
  clearRefusal($('wallet-form'));
  try {
    await saveSettings(patch);
  } catch (err) {
    showPaymentsStatus(explainRefusal(err), 'err');
    const first = $('wallet-form').querySelector<HTMLElement>('[aria-invalid]');
    if (first) {
      if (first.closest('#wallet-advanced')) $<HTMLDetailsElement>('wallet-advanced').open = true;
      first.focus();
    }
    return;
  }
  if (fromForm) fillPayments();
  refreshWallet();
  showPaymentsStatus('Payment settings saved', 'ok');
}

// Inline 2-line confirmation the first time the owner switches Earn USDC or Auto-pay on.
function showPaymentDisclosure(patch) {
  const { version, statements } = getState().node.payments.disclosure;
  const box = $('payment-disclosure-inline');
  box.hidden = false;
  box.innerHTML = `<div class="wallet-inline-confirm">
    <p><strong>Enable USDC payments on Base?</strong> µSwarm will create a local hot wallet on this machine. Peer payments are final and non-refundable, and whoever can read your data directory can spend this wallet.</p>
    <details><summary style="font-size:12px;color:var(--text-secondary);cursor:pointer">Read full payment notice</summary><div class="prose" style="margin-top:6px;font-size:12px">${statements.map(s => `<p>${esc(s)}</p>`).join('')}</div></details>
    <div class="inline"><button type="button" class="btn btn-primary" id="payment-disclosure-accept">Confirm &amp; turn on</button><button type="button" class="btn" id="payment-disclosure-cancel">Cancel</button></div>
  </div>`;
  $('payment-disclosure-cancel').onclick = dismissInlineDisclosure;
  $('payment-disclosure-accept').onclick = async () => {
    dismissInlineDisclosure();
    try {
      await acceptPaymentDisclosure({ version });
    } catch (err) {
      return showPaymentsStatus(err.message, 'err');
    }
    await savePayments(patch, true);
  };
}

function showPaymentsFieldError(err) {
  showPaymentsStatus(err.message, 'err');
  if (err.field && $(err.field)) {
    const field = $(err.field);
    field.setAttribute('aria-invalid', 'true');
    if (field.closest('#wallet-advanced')) $<HTMLDetailsElement>('wallet-advanced').open = true;
    field.focus();
  }
}

// Turning a switch on saves defaults + fields with it so 1-click works out of the box; turning it off saves the switch alone.
function setPaymentSwitch(key, on) {
  if (!on) {
    dismissInlineDisclosure();
    return savePayments({ [key]: false }, false);
  }
  let patch;
  try {
    patch = { ...paymentsPatch({ forKey: key }), [key]: true };
  } catch (err) {
    return showPaymentsFieldError(err);
  }
  const { disclosure } = getState().node.payments;
  if (disclosure.accepted?.version !== disclosure.version) return showPaymentDisclosure(patch);
  return savePayments(patch, true);
}

// TODO(framework): refreshWallet() fetches the wallet and draws it in one go, and what it last saw is
// kept in this module rather than in the store.
// The wallet is read from the node when its view is open and something about it may have changed.
let walletSeen = '';
let lastWalletData = null;

export async function refreshWallet() {
  let wallet;
  try {
    wallet = await fetchWallet();
  } catch (err) {
    return showPaymentsStatus(err.message, 'err');
  }
  lastWalletData = wallet;
  if (!wallet.address) {
    part('wallet-panel').html = '<label>Status</label><p class="muted">No wallet created yet. µSwarm creates a local Base wallet automatically when you turn on Earn USDC or Auto-pay below.</p>';
    return;
  }
  const { settings, payments } = getState().node;
  const amount = units => `${formatTokenAmount(units)} in ${settings.payment_asset.name}`;
  const networkName = payments.networks[settings.payment_network]?.name ?? settings.payment_network;
  const balance = wallet.balance !== null ? amount(wallet.balance) : wallet.balance_error ?? 'Not read: set an RPC server in Advanced';
  const rows = wallet.payments.map(entry => `<tr>
      <td class="fit">${esc(new Date(entry.timestamp).toLocaleString())}</td>
      <td class="fit">${entry.direction === 'paid' ? 'Paid to' : 'Received from'}</td>
      <td>${esc(entry.peer_id.slice(0, 16))}</td>
      <td class="fit num">${usd(entry.usd)}</td>
      <td class="fit">${esc(PAYMENT_STATUS[entry.status] ?? entry.status)}</td>
    </tr>`).join('');
  part('wallet-panel').html = `<label for="wallet-balance">Balance</label>
    <div class="inline"><input type="text" id="wallet-balance" readonly value="${esc(balance)}"><button type="button" class="btn btn-primary" id="wallet-withdraw">Withdraw USDC</button></div>
    <label for="wallet-address">Address (${esc(networkName)})</label>
    <div class="inline"><input type="text" id="wallet-address" readonly value="${esc(wallet.address)}"><button type="button" class="btn" id="wallet-copy">Copy</button></div>
    <p class="hint">Send USDC on ${esc(networkName)} to top up (${usd(wallet.earned_usd)} earned · ${usd(wallet.spent_usd)} spent). Tokens sent on any other network are lost.</p>
    <label>Recent payments</label>
    <div class="recent-payments">${rows ? `<table><thead><tr><th class="fit">When</th><th class="fit"></th><th>Peer</th><th class="fit num" title="In USDC. A payment buys one credit for each 0.01 USDC with the peer paid">Amount</th><th class="fit">Status</th></tr></thead><tbody>${rows}</tbody></table>` : '<p class="hint">No USDC payments yet.</p>'}</div>
    <div class="payment-actions"><a class="btn" id="payments-export" href="${paymentsExportUrl}" download>Export CSV</a><button type="button" class="btn" id="wallet-recovery">Show recovery key</button></div>`;
}

function showWithdrawModal() {
  const wallet = lastWalletData;
  if (!wallet?.address) return;
  const balUnits = wallet.balance !== null ? BigInt(wallet.balance) : 0n;
  const balStr = fromBaseUnits(Number(balUnits), TOKEN_DECIMALS);
  const noGas = wallet.eth_balance !== null && BigInt(wallet.eth_balance) === 0n;
  const networkName = getState().node.payments.networks[getState().node.settings.payment_network]?.name ?? getState().node.settings.payment_network;
  openModal(`<h3>Withdraw USDC (${esc(networkName)})</h3>
    <div class="prose">
      <p>Send USDC from this node's wallet to any ${esc(networkName)} address. Available: <strong>${esc(balStr)} USDC</strong>.</p>
      ${noGas ? '<p style="color:var(--warn, #d29922)"><strong>Gas note:</strong> This wallet currently has 0 ETH on Base. Send ~$0.01 of ETH on Base to this wallet address to pay network gas for a withdrawal.</p>' : ''}
    </div>
    <div class="form" style="padding:0;grid-template-columns:1fr;gap:8px;margin-top:8px">
      <label for="withdraw-to">Destination address (0x…)</label>
      <input type="text" id="withdraw-to" placeholder="0x…" spellcheck="false" autocomplete="off">
      <label for="withdraw-amount">Amount (USDC)</label>
      <div class="inline"><input type="text" inputmode="decimal" id="withdraw-amount" placeholder="${esc(balStr)}" spellcheck="false"><button type="button" class="btn" id="withdraw-max">Max</button></div>
    </div>
    <p class="status-msg err" id="withdraw-error" hidden></p>
    <p class="status-msg ok" id="withdraw-ok" hidden></p>
    <div class="inline" style="margin-top:12px"><button type="button" class="btn btn-primary" id="withdraw-confirm">Send withdrawal</button><button type="button" class="btn" id="withdraw-close">Close</button></div>`, true);
  $('withdraw-close').onclick = closeModal;
  $('withdraw-max').onclick = () => { $<HTMLInputElement>('withdraw-amount').value = balStr; };
  $('withdraw-confirm').onclick = async () => {
    $('withdraw-error').hidden = true;
    $('withdraw-ok').hidden = true;
    const to = $<HTMLInputElement>('withdraw-to').value.trim();
    const amount = toBaseUnits($<HTMLInputElement>('withdraw-amount').value.trim(), TOKEN_DECIMALS);
    if (!/^0x[0-9a-fA-F]{40}$/.test(to)) {
      $('withdraw-error').textContent = 'Enter a valid 0x destination address.';
      $('withdraw-error').hidden = false;
      return;
    }
    if (!amount || amount <= 0) {
      $('withdraw-error').textContent = 'Enter an amount of USDC greater than 0.';
      $('withdraw-error').hidden = false;
      return;
    }
    $<HTMLButtonElement>('withdraw-confirm').disabled = true;
    $('withdraw-confirm').textContent = 'Sending…';
    try {
      const res = await withdraw({ to, amount, confirm: true });
      $('withdraw-ok').textContent = `Sent ${fromBaseUnits(amount, TOKEN_DECIMALS)} USDC! Tx: ${res.hash.slice(0, 18)}…`;
      $('withdraw-ok').hidden = false;
      $('withdraw-confirm').hidden = true;
      refreshWallet();
    } catch (err) {
      $('withdraw-error').textContent = err.message;
      $('withdraw-error').hidden = false;
      $<HTMLButtonElement>('withdraw-confirm').disabled = false;
      $('withdraw-confirm').textContent = 'Send withdrawal';
    }
  };
}

export function renderPaymentsStatus() {
  const { payments } = getState().node;
  const doing = [payments.accepting && 'Earning USDC', payments.paying && 'Auto-paying', payments.awaiting && `${plural(payments.awaiting, 'payment')} unanswered`].filter(Boolean);
  $('payments-state').hidden = doing.length === 0;
  $('payments-state').textContent = doing.join(' · ');
}

export function renderPayments() {
  const { payments, settings, totals } = getState().node;
  renderPaymentsStatus();
  const doing = [payments.accepting && 'Earning USDC', payments.paying && 'Auto-paying', payments.awaiting && `${plural(payments.awaiting, 'payment')} unanswered`].filter(Boolean);
  for (const [key, on] of Object.entries(PAYMENT_SWITCHES)) $<HTMLInputElement>(`p-${key}`).checked = payments[on];
  part('payments-banner').html = doing.length
    ? `<span class="state" data-tone="ok">On</span><span>${esc(doing.join(' · '))}.</span>`
    : '<span class="state">Optional</span><span><strong>µSwarm runs on free swarm ratio by default</strong> — no wallet or crypto required. Turn on USDC below only if you want to settle credit tabs in USDC or auto-top-up.</span>';
  const { addresses, refreshed_at: refreshedAt, error } = payments.sanctions;
  $('p-sanctions-note').textContent = `${addresses.toLocaleString()} addresses listed here, ${refreshedAt ? `last fetched ${new Date(refreshedAt).toLocaleString()}` : 'not fetched since the node started'}.`
    + (error ? ` The last fetch failed: ${error}` : '');
  const seen = JSON.stringify([payments.wallet, payments.awaiting, totals]);
  if (seen !== walletSeen && getState().currentView === 'credits' && getState().creditsTab === 'wallet') refreshWallet();
  walletSeen = seen;
}

// The key is shown only to an owner who asked for it and was told what showing it means.
function showRecoveryKey() {
  openModal(`<h3>Show the recovery key?</h3>
    <div class="prose">
      <p>The recovery key is the wallet. <strong>Anyone who sees it can take everything in it</strong>, and nobody can take that back.</p>
      <p>Show it only where nobody else can see your screen, write it down or keep it in a password manager, and never paste it into a website or a message.</p>
    </div>
    <textarea id="recovery-key" rows="3" readonly hidden></textarea>
    <p class="status-msg err" id="recovery-error" hidden></p>
    <div class="inline"><button class="btn" id="recovery-confirm">Show the key</button><button class="btn btn-primary" id="recovery-close">Close</button></div>`, true);
  $('recovery-close').onclick = closeModal;
  $('recovery-confirm').onclick = async () => {
    $('recovery-error').hidden = true;
    $<HTMLButtonElement>('recovery-confirm').disabled = true;
    try {
      $<HTMLTextAreaElement>('recovery-key').value = (await fetchRecoveryKey({ confirm: true })).recovery_key;
      $('recovery-key').hidden = false;
      $('recovery-confirm').hidden = true;
    } catch (err) {
      $('recovery-error').textContent = err.message;
      $('recovery-error').hidden = false;
    } finally {
      $<HTMLButtonElement>('recovery-confirm').disabled = false;
    }
  };
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountPayments() {
  for (const [key, doing] of Object.entries(PAYMENT_SWITCHES)) {
    // The box shows what the node does, never what was asked of it: a click asks, and the box
    // changes only when the node's state says the switch is on or off.
    $(`p-${key}`).addEventListener('click', e => {
      e.preventDefault();
      setPaymentSwitch(key, !getState().node.payments[doing]);
    });
  }

  // Saving the simple Daily spend cap auto-derives a sensible per-payment cap (min(daily/5, 0.25 USDC))
  // unless the user already edited per-payment cap directly in Advanced.
  $('p-payment_max_per_day').addEventListener('change', async () => {
    const daily = toBaseUnits($<HTMLInputElement>('p-payment_max_per_day').value.trim(), TOKEN_DECIMALS);
    if (daily === null || daily <= 0) {
      showPaymentsStatus('Enter a daily cap in USDC such as 1.00', 'err');
      fillPayments();
      return;
    }
    const currentPer = getState().node.settings.payment_max_per_payment;
    const derivedPer = Math.max(10_000, Math.min(Math.floor(daily / 5), 250_000, daily));
    const nextPer = currentPer > daily ? daily : (currentPer === 250_000 || currentPer === 100_000 ? derivedPer : Math.min(currentPer, daily));
    await savePayments({ payment_max_per_day: daily, payment_max_per_payment: nextPer }, true);
  });
  $('p-payment_pay_to').addEventListener('change', renderBinding);
  $('p-rpc-remove').addEventListener('click', () => savePayments({ payment_rpc_url: '' }, true));
  $('wallet-form').addEventListener('submit', e => {
    e.preventDefault();
    let patch;
    try {
      patch = paymentsPatch();
    } catch (err) {
      return showPaymentsFieldError(err);
    }
    return savePayments(patch, true);
  });

  $('wallet-panel').addEventListener('click', e => {
    if ((e.target as HTMLElement).id === 'wallet-recovery') showRecoveryKey();
    if ((e.target as HTMLElement).id === 'wallet-copy') copyText(e.target, $<HTMLInputElement>('wallet-address').value);
    if ((e.target as HTMLElement).id === 'wallet-withdraw') showWithdrawModal();
  });
}
