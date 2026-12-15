// The Payments tag. Nothing here pays a peer: that happens only between nodes, within the owner's
// limits. These show the wallet and the records, take the owner's acceptance of the disclosure,
// and withdraw to an address the owner names.
import { HttpError } from '../http-error.ts';
import { readJson } from '../read-json.ts';
import type { Routes } from './route.ts';

const WALLET_ADDRESS = /^0x[0-9a-fA-F]{40}$/;

export const paymentsRoutes = (facade): Routes => ({
  'GET /api/wallet': () => facade.walletStatus(),
  'GET /api/payments': () => facade.payments(),
  'GET /api/wallet/binding-statement': (request, response, url) => {
    const address = url.searchParams.get('address') ?? '';
    if (!WALLET_ADDRESS.test(address)) throw new HttpError(400, 'invalid_request', 'address must be 0x and 40 hexadecimal digits');
    return { statement: facade.walletBindingStatement(address) };
  },
  'POST /api/payments/disclosure': async request => {
    await facade.acceptPaymentDisclosure((await readJson(request)).version);
    return facade.state();
  },
  // The one place the wallet's key leaves the node: to its owner's own page, when asked in so many words.
  'POST /api/wallet/recovery-key': async request => {
    if ((await readJson(request)).confirm !== true) throw new HttpError(400, 'invalid_request', 'confirm must be true');
    return { recovery_key: await facade.walletRecoveryKey() };
  },
  'POST /api/wallet/withdraw': async request => {
    const { to, amount, confirm } = await readJson(request);
    if (confirm !== true) throw new HttpError(400, 'invalid_request', 'confirm must be true');
    if (typeof to !== 'string' || !WALLET_ADDRESS.test(to)) throw new HttpError(400, 'invalid_request', 'to must be 0x and 40 hexadecimal digits');
    const amt = Number(amount);
    if (!Number.isInteger(amt) || amt <= 0 || amt > 1e12) throw new HttpError(400, 'invalid_request', 'amount must be a positive integer in USDC base units');
    return facade.withdrawFromWallet({ to, amount: amt });
  },
});
