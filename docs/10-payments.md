# Optional USDC Wallet (Base / x402)

Payments are **off by default** and completely optional. Free peer credits earned by serving remain the primary way µSwarm peers trade.

When enabled, the **Wallet** view lets a node that runs out of credit with a provider automatically top up credit in **USDC on Base** via [x402](https://docs.x402.org) — directly from your node's wallet to the provider's, with no fee taken by µSwarm.

> [!IMPORTANT]
> Nothing here is legal or tax advice. Read the [Operator's Guide](13-operators.md) before enabling payments.
> **Fixed rate:** `0.01 USDC` = `1 credit` (`10,000` base units; `1` smallest unit of 6-decimal USDC = `1` base unit of credit). Credit is not money, has no cash value, and is never refunded or cashed out.

---

## 1-Screen Wallet Overview

The **Wallet** view puts everything on one screen with working Base defaults built in (`https://mainnet.base.org` RPC and `https://x402.org/facilitator`):

1. **Balance & Address** — Your node's Base USDC balance, copyable address, **Withdraw USDC** button, recent payments list, and CSV export.
2. **Two Independent Switches:**
   - **Earn USDC (`accept_payments`)** — Sell credit to peers that have run out of free credit for models whose license permits paid serving.
   - **Auto-pay when out of credits (`pay_automatically`)** — Buy credit only after every non-paying provider has been tried, bounded by your **Daily spend cap** (`1.00 USDC / 24h` and `0.10 USDC / payment` by default).
3. **Advanced Drawer (collapsed)** — Override RPC URL, custom x402 facilitator URL (or self-settle with your own ETH gas), network (`Base Mainnet` / `Base Sepolia`), minimum sale threshold (`0.01 USDC`), sanctions list URL, and recovery key export.

The first time you flip either switch on, µSwarm shows an inline confirmation prompt, records which disclosure text you accepted, and generates a local hot wallet in `wallet.json` (owner-readable only inside your data directory).

---

## Withdrawing USDC

Click **Withdraw USDC** in the Wallet screen to transfer earned USDC to any Base address (`0x…`). µSwarm validates the destination address, screens it against the sanctions list, checks your USDC balance and Base ETH gas balance, submits the ERC-20 `transfer`, and waits for the on-chain receipt.

> [!WARNING]
> Your node wallet (`wallet.json`) is a **hot wallet** intended for small working balances. Anyone with read access to your data directory can spend its funds, and deleting the directory without backing up the recovery key loses access to the funds.

---

## How an x402 Payment Works

1. When a request exceeds your credit line at a peer, a provider with **Earn USDC** enabled returns standard **x402** terms (`exact` scheme, EIP-3009 transfer authorization) signed with its peer-to-wallet binding.
2. If you have **Auto-pay** enabled and no free provider could answer, your node verifies the quote against your per-payment cap, 24-hour cap, balance, network/token, and sanctions list.
3. Your node signs the authorization; the provider's facilitator (or self-settling provider) submits it on Base and credits your tab once settled (`4×` the request's worst-case cost, minimum `payment_min_sale`).
4. Your node verifies the settlement transaction on-chain via Base RPC before marking it final. Interrupted responses are reconciled from the provider's journal on reconnect so payments are never double-charged.

### Rules & Safeguards
- **Licenses:** Only models whose license is verified to allow paid serving are sold for USDC; others remain credit-only.
- **Bought credit:** Tied to the single provider paid, excluded from peer standing and leaderboards, non-transferable, and subject to the same content checks as free requests.
- **Sanctions screening:** Both sides screen counterparty addresses against the US Treasury [SDN list](https://www.treasury.gov/ofac/downloads/sdn.xml) (refreshed daily, with a bundled fallback in `src/server/payments/ofac-snapshot.txt`) plus your optional `sanctions.txt` in the data directory.
- **Non-custodial:** µSwarm holds no keys, routes no payments, operates no facilitator, and takes no fee.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Credit, prices and demand](09-economy.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Content check and model licenses](11-safety-and-licenses.md) →
