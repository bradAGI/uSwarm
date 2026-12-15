# Payments

Payments are optional and off by default. Credit earned by serving stays the main way peers trade ([Credit](10-economy.md)). With payments on, a node that runs out of credit with a provider can buy credit there in USDC on Base, through [x402](https://docs.x402.org): straight from its wallet to the provider's, with no fee to µSwarm. Read the [operator's guide](14-operators.md) before turning them on; nothing here is legal or tax advice.

**The rate is fixed.** One smallest unit of USDC (six decimals) buys one base unit of credit, so 0.01 USDC buys one credit, at the provider paid. A quote whose amount is not the credit it names is refused by both sides; there is no separate payment price. Payments are final. Credit is not money, has no cash value and is never refunded or cashed out.

## Turning them on

The controls are in the Activity view, on the **USDC Settlement (optional)** tab, which shows once a switch is on. There are two independent switches:

- **Accept USDC for credit tabs** (`accept_payments`): sell credit to peers that ran out of it, for models whose license allows paid serving.
- **Auto-top-up when out of credits** (`pay_automatically`): buy credit when no other provider would serve you.

Neither works until you accept the disclosure the page shows, at its current version; a changed text asks again. The first switch you turn on creates a hot wallet, `wallet.json` in the data directory, readable only by you.

| Setting | Default | What it does |
|---|---|---|
| `payment_network` | Base (`eip155:8453`) | Base, or Base Sepolia, a test network with no real value |
| `payment_facilitator` | none | Who settles payments you receive: a facilitator's URL, or `self` for your node itself |
| `payment_rpc_url` | none | A Base RPC server; it can carry an API key, and the state masks it |
| `payment_max_per_payment` | 0.10 USDC | Most one payment may be |
| `payment_max_per_day` | 1.00 USDC | Most you pay in 24 hours; at least the per-payment limit |
| `payment_min_sale` | 0.01 USDC | Smallest sale you make |
| `payment_pay_to`, `payment_pay_to_signature` | none | Receive at another address, with a signature binding it to your peer identity |
| `sanctions_list_url` | the Treasury's SDN list | Fetched at once and every 24 hours while a switch is on |

**Who settles.** On Base Sepolia, turning on Accept fills in the public x402.org facilitator. Base has no default facilitator: the node settles payments itself over Base RPC, which needs a little ETH in the wallet for gas, unless you name a facilitator under Advanced settlement settings. When a switch is turned on with no RPC server set, the page fills in the network's public one (`https://mainnet.base.org` for Base).

## How a payment flows

1. Your request does not fit your credit line at a provider. If the provider accepts payments and the model may be sold, it sends x402 terms (`exact` scheme, an EIP-3009 transfer authorization) with its signed wallet binding, before refusing for lack of credit.
2. Your node pays only after every other provider was asked, and at most once per provider per chat. It checks the quote against your two limits, its balance, the network and token, and the sanctions lists, then signs the authorization.
3. The quote is enough credit for your line to fit the request's worst case four times over, less the line you have; it first pays any debt you owe there for models that may be sold, and is at least `payment_min_sale`.
4. The provider writes a `settling` entry to its journal with the chain's newest block, has the payment settled, then writes `settled`. Only `settled` entries are credit. If it stops between the two, it finds the transfer on chain later, which needs `payment_rpc_url`. A repeated payment or a query is answered from the journal, so a payment is credited once.
5. Your node asks again with the bought credit. With `payment_rpc_url` set, it also checks the settlement on chain.

Bought credit pays only at the provider paid and only for models that may be sold. It never counts toward standing or the leaderboard, and those requests go through the same content check. Requests made with an [API key](06-api.md#api-keys) never pay.

**Sanctions.** Both sides screen the other's address against your `sanctions.txt` in the data directory, the fetched list and a snapshot bundled with µSwarm. A failed fetch leaves the last lists in force; an empty `sanctions_list_url` uses only your file and the snapshot.

**Records.** The payments CSV is at `GET /api/payments/export`; settled payments also appear in [Activity](10-economy.md#activity).

## The wallet

The tab shows the wallet's USDC balance and address, recent payments, **Export CSV** and **Show recovery key**. **Withdraw USDC** sends to any Base address after screening it and checking the balance; it needs Base ETH for gas.

`wallet.json` is a hot wallet for small working balances. Anyone who can read your data directory can spend it, and deleting the directory without the recovery key loses the funds. µSwarm holds no keys, routes no payments and runs no facilitator. The known gaps in payments are listed in the [operator's guide](14-operators.md).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Credit, prices and demand](10-economy.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Content check and model licenses](12-safety-and-licenses.md) →
