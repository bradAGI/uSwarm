# Credit, prices and demand

![This node's leaderboard](screenshots/leaderboard.png)

## Credit

Swarm Points (named `credit` in the API, settings and wire protocol for compatibility) are not a balance anyone holds for you. They are what each node concludes for itself from signed receipts: a peer-to-peer work ratio, settled strictly in service.

One Swarm Point is made of 10,000 base units. The page and the command line show and take Swarm Points (`points`), to four decimals at most ("47", "0.1971"), or in a compact form where space is tight ("1.5k"), and headline your **Swarm Ratio** (`shared ÷ used`, e.g. `1.42×`). The ledger, receipts, `settings.json` and the API count whole base units: 470,000 there is 47 points here. Swarm Points are not money, have no cash value, and cannot be bought, transferred, redeemed or cashed out.

Settings that this page names, with their defaults:

| Setting | Default | What it does |
|---|---|---|
| `newcomer_credit` | 2,000 base units (0.2 points) | How far a peer with nothing behind it may draw on you |
| `newcomer_credit_budget` | 50,000 (5 points) | The most all peers together may owe you with nothing behind it |
| `receipt_credit_cap` | 10,000 (1 point) | The most Swarm Points a peer gets from receipts you took no part in |
| `idle_seeding` | on | Serve peers past their Swarm Points allowance while idle ([below](#who-is-served-without-credit)) |
| `max_concurrent` | 4 | Peer requests served at once |
| `max_tokens` | 2,048 | Most tokens one peer request may generate |
| `price_floor`, `price_ceiling` | 1, 4 | Range demand moves your rate in, as multiples of the base rate |
| `max_price` | 4 | Highest rate you accept, as a multiple of the typical one |
| `price_cap_per_million` | 20,000,000 (2,000 points) | Highest rate you accept per million tokens, whatever anyone claims |

All are in [Settings](16-settings.md).

## Prices

Every model a node offers has a price in its catalog, as hosted APIs post theirs: so much per million tokens read (input, the prompt) and so much per million written (output, the reply). Each part is a whole number of base units, at least one.

**The suggested price** follows from the size of the weights an engine reads per token: 2 credits per million tokens written for each gigabyte, counted by started megabyte (0.002 credits each), and a quarter of that per million read. Size is what serving costs: the memory an engine holds and reads through for every token, which reflects both parameter count and quantization.

| Model | Size | Per million written | Per million read |
|---|---|---|---|
| 8B at Q4_K_M | 4.92 GB | 9.842 credits | 2.4605 |
| 70B at Q4_K_M | 42.5 GB | 85 | 21.25 |
| A 140 MB file | 140 MB | 0.28 | 0.07 |

The rate gives models a consistent relative weight by size: the median, per gigabyte of Q4_K_M weights, of relative OpenRouter pricing for ten popular open-weight models on 2026-12-02 (0.4 to 16 credits per gigabyte, 1.96 in the middle). The sources are in `src/shared/economy/pricing.ts`. The same models are priced to read at 0.15 to 0.97 of their writing price; the suggestion keeps a quarter, which is what batched reading costs an engine.

**Active size.** A mixture-of-experts model runs each token through a few experts, so only part of its weights is read. When the node reads a GGUF or `.rad` file itself, it takes the expert counts the file states and the tensors that hold the experts, and prices the active size: the file without the share of expert weights a token skips. A model with 8 experts of which 2 are used counts a quarter of its expert weights and all the rest. Everything else (Ollama, safetensors repositories, a model on another machine) is priced at its whole size, since nothing read there says reliably which weights are experts; hosted providers also price such models well above their active size. Set your own price for such a model if you like. Nothing is guessed from a name.

A model whose size cannot be read, such as one behind an engine on another machine, is priced as one gigabyte (2 credits per million written) until its owner states its size in the model's details (`model_sizes`). The stated size then counts as read: it sets the price and is what peers are told, as the owner's claim. A size the node read is never replaced by a statement.

**Your own price.** Set a model's base price in its Ratio cost tab in the Library (`model_base_prices`): per million read, per million written, or both. A part left empty stays at the suggestion. Demand applies to your price as to the suggestion.

**Demand.** Each peer request turned away because all `max_concurrent` slots are full raises that model's price by half its base price; each request served lowers it by a quarter, always between `price_floor` and `price_ceiling` times the base. Only requests whose sender could pay move it. Nothing runs on a timer: a price changes only when a request arrives. Each model's place is kept in `network-memory.json`, so a restart does not drop a busy model to its floor; one no request has moved for an hour is reset when the node starts, before any peer holds its catalog.

**Repriced requests.** A request carries the price its sender read in the catalog. The provider serves it only while that is still the posted price, and otherwise refuses it as repriced. The asker, which has the new catalog by then, tries its other peers and then asks again at the new price. Both sides always bill the same tokens at the same price.

**What you pay.** Your node skips a peer whose price is too high. Each limit holds for reading and writing separately, so a low price for one cannot hide a high price for the other:

- `max_price`, a multiple. Where other peers serve the same exact model, each part of a peer's price is held against their median. A peer cannot move that by what it asks or claims: one that advertises a 400 GB model for a fingerprint others serve at 100 credits per million is held to 400. A lone provider is held to the suggested price for the model's active size: your own copy's if you hold one, else the size the peer claims.
- `price_cap_per_million`, a ceiling that holds whatever anyone claims. The default, 2,000 credits per million, is above every open-weight model OpenRouter listed on 2026-12-02, so no market price is refused. It is the real protection against a lone provider, or a crowd of invented ones, claiming a huge model.

A request can lower these for itself and ask for the cheapest peer first ([Routing](06-api.md#routing)).

Beside your price, or the lowest on offer for a model you do not hold, the Library shows the typical price: the median of each part among the peers serving that exact model. A price more than twice the typical one in either part is marked.

## Billing

A request costs its prompt tokens at the input price plus its reply tokens at the output price, per million, rounded up to a whole base unit. Both sides work it out with the same function from the same numbers, and a receipt whose total is not exactly that is not a receipt. An 8B model at its suggested price (24,605 base units per million read, 98,420 per million written) bills a 400-token prompt and a 200-token reply (400 × 24,605 + 200 × 98,420) / 1,000,000 = 29.526 base units, so 30. A 20-token prompt and reply from a 140 MB model come to 0.07, billed as one.

**Reply tokens.** Both sides count a reply from what was delivered: the smallest of the engine's count, the `max_tokens` asked for, and the most the text can hold. That bound is one token per 4 visible characters, one per 16 whitespace characters, plus 4. So a provider gains nothing by over-reporting or padding. Text that runs to more tokens than that, such as Chinese or Japanese, is billed below the engine's count. The answer, a thinking model's reasoning and each tool call's name and arguments all count as reply text.

**Prompt tokens.** Neither side takes the other's word for the prompt. Both count it from the request they both hold: each message at the same bound, plus 4 tokens per message for the chat template, with tool definitions and `response_format` schemas counted as prompt text. When the engine counted fewer, its count is used. An image counts as 512 prompt tokens, since engines turn images into very different numbers of tokens. Embeddings bill each input as prompt tokens, once its embedding was delivered.

**Early stops.** A reply that stops early (engine failure, your cancel, a dropped connection) has no engine count: its text and its prompt are billed at the bound, never above `max_tokens`. The provider bills what it sent and the asker what it received. These match whenever the connection outlives the reply, a cancel included, because the asker waits for the provider's closing message. Only a dropped connection can leave them apart, by the pieces in flight.

**Nothing billed.** A request that produced no text costs nothing, prompt included: an asker that received nothing has no evidence its prompt was read, and a provider must not earn by answering nothing. A reply whose engine reported no token usage is also billed nothing, and ends as cut short on both sides.

**Reservation.** Before serving a peer, a node sets aside the request's worst case (`max_tokens` written and the whole prompt read) at the posted price, against that peer's line, counting everything set aside for its other requests in flight. When the reply ends, or the peer cancels or disconnects, the engine stops, the reservation is released, and the actual cost is booked.

A node serves at most `max_concurrent` peer requests at once and refuses the rest as busy. The asker moves on to the next peer; its API answers 503 when all were busy or repricing. Your own chats are not counted.

## Receipts, standing and credit

**Receipts.** Every request carries a fresh nonce. When a reply that costs something ends, cut short or not, the provider books it and signs a receipt: both peers' ids and public keys, the model, its prices, the billed prompt and reply tokens, the total, the nonce and the time. The asker works out the same receipt from its own figures and countersigns only if they agree. Both keep it in `receipts.jsonl` and pass it on: connected nodes say which receipts they hold, ask for the ones they lack, and verify each before storing it. A reply that cost nothing has no receipt.

Receipts are public by design. Anyone can learn who served whom, on which model, when, how many tokens and at what price. The prompt and the reply are never in a receipt.

**Standing.** A peer's standing with your node is the service it gave that leads back to you, less what you served it: what it served you, plus what it served a peer that served you, as far as that peer's service to you covers it. Two hops, no further. What a peer was served elsewhere is covered first, so the same work is not counted twice once the receipts are seen. Your node reads its own dealings from its ledger (`ledger.json`), never from receipts.

**Credit line.** How much more your node will serve a peer:

```
line = min(standing, its balance with you if positive + receipt_credit_cap), at least 0
     + min(newcomer_credit - how far its standing is below zero, what is left of newcomer_credit_budget)
```

What is left of `newcomer_credit_budget` is the budget less everything peers owe you that no service of theirs covers. A request is served only if its worst case, with everything already in flight for that peer, fits the line. The default `newcomer_credit` is one full 2,048-token reply from a 70B model at its suggested price, or about nine from an 8B one.

The Peers view shows each peer's standing and line. Each provider also tells each peer what is left of its line there: when they meet, before refusing it for lack of credit, and after each booked reply. The asker shows the sum in the Activity view and each figure in the peer's details as Can spend there. When every provider refused for lack of credit, the API answers with the longest reply that would fit ([Errors](06-api.md#errors)). That figure is the provider's word, used only to show and size requests.

### Who is served without credit

Some peers are served past their credit line. Their replies are still booked and receipted, so what they take counts as their debt to you.

| Who | When |
|---|---|
| Your own paired machines (`own_machines`) and members of any private group you share | Always, with no credit limit |
| Any peer, with `idle_seeding` on (the default) | While your node is serving no other peer request, up to a capped per-peer idle allowance |
| A peer with verified contribution (served you or holds backed receipts reaching you) | Even while you are busy, up to its idle allowance and `max_concurrent` |

Turn `idle_seeding` off in Settings → Sharing & seeding to hold every public peer to its credit line.

### What this guarantees

- Two identities that sign receipts for each other gain nothing with a node neither has served, however large the receipts.
- Fake identities behind one real peer that served you together draw no more on that service than it carries; a crowd of new identities shares one newcomer budget, not one allowance each.
- Nothing a peer says about itself counts: only receipts with both signatures, and your own ledger.

### Known limits

- Credit reaches two hops. Work for a peer three steps away earns nothing.
- A peer can spend the same work with several nodes before its receipts get around. Each node honors at most `receipt_credit_cap` of such standing at a time, so this is brief and capped, not prevented.
- An asker can take a reply and not sign. The provider keeps its ledger entry and has nothing to show others. A peer that leaves three offers in a row unsigned for 30 seconds each is refused until the provider restarts; one signature in between clears the count.
- When the two sides bill a reply differently, which happens when the connection drops mid-reply, the asker does not sign and that request has no receipt.
- A node keeps the newest 1,024 receipts per peer it dealt with, 50,000 of its own in total and 50,000 others, and asks a peer for at most 512 at once and 32 a second after that. Old service slowly stops counting with others.
- Idle seeding (per-peer capped and excluded from `newcomer_credit_budget`) and free service to groups and own machines (above) are outside the normal credit line by design. Unbacked trust debt ages out of `newcomer_credit_budget` after 30 days of inactivity so abandoned identities cannot exhaust the budget permanently.
- Because tokenizers vary across engines, billing caps token counts using a character bound (about 4 visible characters per token), which can under-count dense CJK text or compact code compared to an engine's tokenizer.

## Activity

![Credit served and used over 30 days](screenshots/activity.png)

The **Activity** view adds up what your node served and used over the last 7, 30 or 90 days: totals, a chart by UTC day with a dashed running balance (Swarm Points shared less used since the period began), and a table by model, peer or day with the tokens read and written. A peer and a model choice above them narrow the chart, the totals and every table to one peer, one model or both; a peer or model in a row opens it in Peers or the Library. The **Requests** tab lists each request of the period, one per receipt, newest first (the newest 500; `GET /api/activity/requests`): time, peer, model, served or used, tokens read and written, and points. Credit comes from the receipts both sides signed. Your ledger may hold a little more than the receipts show (a reply a peer left unsigned, or one older than the receipts kept); the view says how much.

**Export CSV** writes one row per day, peer and model: `day`, `peer_id`, `model_id`, `served_credits`, `used_credits` (credits, exact decimals), and `prompt_tokens` and `reply_tokens` (the tokens those requests read and wrote, both ways together).

## What the network wants

When a chat asks for a model nobody serves (no peer lists it, or every one refused or failed), or a peer asks your node for one it does not offer, your node notes the demand: the model, its name, fingerprint and Ollama tag where known, how often and by which peers. It tells its peers the 32 models it most recently saw wanted, in a `wanted` message sent at most every 10 seconds and only when the list changed.

A peer's list is its claim. Each peer counts once per model, a new list replaces its last, a list of more than 32 models is refused whole, one less than 5 seconds after the last is dropped, and demand not seen for 24 hours is forgotten.

**Requested by peers** in the Get Models view lists what is wanted that you do not offer, most wanted first, with the identifier to get it by where known: `ollama pull <tag>`, or the Hugging Face repository and revision a fingerprint names. Nothing is downloaded for you.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Choosing a peer and checking it](09-choosing-peers.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Content check and model licenses](11-safety-and-licenses.md) →
