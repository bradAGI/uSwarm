# Credit, prices and demand

## One credit, no keeper

![This node's leaderboard](screenshots/leaderboard.png)

Credit is not a balance anyone holds for you. It is what each node, for itself, concludes from signed receipts.

**Receipts.** Every request carries a fresh nonce. When a reply that costs something ends, cut short or not, the provider signs a receipt: both peers' ids and public keys, the model, its price to read and to write, the billed prompt and reply tokens, the total, the nonce and the time. The consumer works the same receipt out from its own figures and signs it only if they agree. Both keep it (`receipts.jsonl` in the data directory) and pass it on: connected nodes tell each other which receipts they hold, ask for the ones they lack, and get them in bounded batches, each verified before it is stored. A reply that cost nothing has no receipt.

**What everyone can see.** Receipts travel across the network and are meant to. Anyone can learn who served whom, how many tokens and credits, on which model and when. The prompt and the reply are never in a receipt.

**Standing.** A peer's standing with your node is the service it gave that leads back to you, less what you served it: what it served you, plus what it served a peer that served you, as far as that peer's service to you covers it. That is two hops and no further. What a peer has been served elsewhere is covered first, so the same work is not counted in two places once the receipts are seen. Your node reads its own dealings from its own ledger, never from receipts, so the two cannot disagree.

**Credit line.** How many more credits your node will serve a peer:

```
line = min(standing, its balance with you if positive + unconfirmed_credit_cap), at least 0
     + min(newcomer allowance - how far its standing is below zero, what is left of newcomer_budget)
```

The newcomer allowance is `refuse_threshold` without its sign, and what is left of `newcomer_budget` is that budget less everything peers owe you that no service of theirs covers. A request is served only if its worst case, with everything already in flight for that peer, fits the line. The Peers view shows each peer's standing and line. Each node also tells every peer what is left of its line there, less what its requests in flight hold, when they meet, before refusing it for lack of credit and after every reply it books; the asking node shows the sum as **Can spend** in the status bar and, after a refusal, offers a reply short enough to fit. That figure is the provider's word, used for nothing but showing and sizing a request.

**What this guarantees.** Two identities that sign receipts for each other gain nothing with a node neither has served, however large the receipts. A crowd of new identities gets one newcomer budget, not one allowance each. Nothing a peer says about itself counts: only receipts with both signatures, and your own ledger.

**Known limits.**

- Credit reaches two hops. Work for a peer three steps away from a node earns nothing there.
- One real peer that served you can let fake identities behind it draw up to twice what it served you.
- A peer can spend the same work with several nodes at once, before the receipts of its spending get around. Each node honors at most `unconfirmed_credit_cap` of such standing at a time, so this is brief and capped, not prevented. Two providers that never hear of each other's receipts would each honor it until the standing ran out.
- A consumer can take a reply and not sign. The provider keeps its own ledger entry and has nothing to show others for that request. A peer that leaves three offers in a row unsigned for 30 seconds each is refused until the provider restarts; one signature in between clears the count.
- A node keeps the newest 1,024 receipts per peer it dealt with and 50,000 others, and asks one peer for at most 512 at once and 32 a second after that. Older service slowly stops counting with others.
- If the two sides bill a reply differently, which happens when a consumer gives up on a reply the provider is still writing, the consumer does not sign, and that request has no receipt.

## What the network wants

![Models asked for that nobody served](screenshots/wanted.png)

When a chat asks for a model nobody serves (no peer lists it, or every peer that does refused or failed), or a peer asks your node for a model it does not offer, your node notes that demand: the model, its name, fingerprint and Ollama tag where known, how often it was asked for, by which peers and when. It tells its peers the 32 models it most recently saw wanted, in a `wanted` message sent at most every 10 seconds and only when the list has changed.

What a peer says it wants is its claim. Each peer counts once per model however often it asks or repeats itself, a new list from a peer replaces its last one, a list over 32 models is refused whole, one that comes less than 5 seconds after the last is dropped, and one peer can put at most 32 models on your node's own list. Demand not seen again for 24 hours is forgotten.

The **Wanted** filter of the Models view lists what is wanted that your node does not offer, most wanted first: how many peers want it, how many requests reached you, and, where it is known, the exact identifier to get it by: `ollama pull <tag>` for a tag a peer stated, or the Hugging Face repository and revision a fingerprint names. Nothing is ever downloaded for you.

## Prices

Every model a node offers has a price, posted in the node's catalog, as hosted APIs post theirs: so many credits per million tokens read (input, the prompt) and so many per million tokens written (output, the reply). Both are whole numbers of credits, 1 or more.

**The suggested price** follows from the size of the weights an engine reads to make a token: 1,000 credits per million tokens written for each started megabyte (10⁶ bytes), and a quarter of that per million tokens read. That is one credit per token written for a gigabyte of weights. Size is the most direct measure of what serving costs, the memory an engine has to hold and read through for every token, and it already reflects both the parameter count and the quantization. A 4.7 GB file is suggested at 4,684,000 credits per million tokens written and 1,171,000 per million read; a 140 MB file at 140,000 and 35,000. The size is read from the model itself: the GGUF file, what Ollama reports, or the safetensors files in the Hugging Face cache.

**Active size.** A mixture-of-experts model runs each token through a few of its experts, so only part of its weights is read per token. Where the node reads a GGUF file itself, it takes the counts the file states (`<architecture>.expert_count` and `<architecture>.expert_used_count`) and the tensors that hold the experts, and suggests the price from the active size: the file without the share of expert weights a token skips. A model with 8 experts of which 2 are used counts a quarter of its expert weights and all of the rest. For every other model the active size is the file's size. Nothing is guessed from a name. A model read through Ollama, a safetensors repository (MLX, vLLM) and a model on another machine are taken at their whole size, because nothing the node reads there says reliably which weights are experts: set your own price for such a model if it is a mixture of experts.

A model whose size cannot be read, such as one behind an engine on another machine, is suggested at a gigabyte's price until its owner states the size of its weights in the model's details (`model_sizes`). The stated size then counts as read: it sets the suggested price, and it is the size peers are told, as the owner's claim that no one can check, like everything in a catalog. A size the node read itself is never replaced by a statement.

**Your own price.** The owner can set a model's base price in its details in the Models view (`model_prices`): what a million tokens cost to read, to write, or both. A part left empty stays at the suggestion. Everything below applies to it as to the suggestion: demand multiplies both parts, and both sides bill the price the request carries.

**What you pay.** Your node skips a peer whose price is too high, by two settings. Each holds for reading and for writing by itself, so a low price for one cannot hide a high price for the other:

- `max_price`, a multiple. Where other peers serve the same exact model, each part of a peer's price is measured against what those others typically ask for it (their median). A peer cannot move that by what it asks or by what it claims about the model: a provider that advertises a 400 GB model for a fingerprint others serve at 1,000,000 is held to 4,000,000. Where a peer is the only one serving a model there is no market to compare with, and the multiple is of the suggested price for the model's active size: that of your own copy if you hold the model, else the one the peer advertises, which is its claim and cannot be checked.
- `max_price_per_million`, a ceiling in credits per million tokens that holds whatever anyone claims. It is the real protection against a lone provider, or a crowd of made-up ones, claiming a huge model.

A request can lower these for itself with `sidecar.max_price` (`{ input, output }` in credits per million tokens), and ask for the cheapest peer first with `provider.sort: "price"`, which counts each price by what that request could cost at worst ([Routing](api.md#routing)).

Demand moves the price. Each request a node has to turn away because all `max_concurrent` slots are full raises that model's price by half its base price (the suggestion, or the owner's own), and each request it serves lowers it by a quarter, always between `price_floor` and `price_ceiling` times the base price. Nothing runs on a timer: a price changes only when a request arrives. Each model's place between floor and ceiling is kept in `network-memory.json` in the data directory, so a restart does not drop a busy model to its floor and invite the queue back; one that no request has moved for an hour is forgotten when the node starts, since whoever queued for it then has been served elsewhere. It is forgotten only then, before any peer holds the node's catalog: a price that moved on its own would have peers' requests refused as repriced.

A request carries the price its sender read from the catalog. The provider serves it only while that is still the posted price and otherwise refuses it as repriced; the asking node, which has received the new catalog by then, tries its other peers and then asks again at the new price. So both sides always bill the same token counts at the same price.

Each node sees every price its peers post. Beside your own price, or the lowest one on offer for a model you do not have (lowest for writing, then for reading), the Models list shows the typical price: the median of each part among the peers that serve that exact model, which one peer asking a great deal cannot move. A price more than twice the typical one in either part is marked: yours in the list, each peer's in the model's details.

## Activity

![Credits served and used over 30 days](screenshots/activity.png)

The **Activity** view adds up what your node served and used, and the money it received and paid, over the last 7, 30 or 90 days: totals, a chart by day (UTC), and a table by model, by peer or by day. Credits come from the receipts both sides signed, payments from the journal once settled, so the figures are your ledger's and your journal's, split by day and model. Your ledger may hold a little more than the receipts show: a reply a peer left unsigned, or one older than the receipts kept; the view says how much. **Export CSV** writes the period's rows, one per day, peer and model: `day`, `peer_id`, `model_id` (empty for a payment), `served`, `used`, `received_usd`, `paid_usd`.

## Credits

Both sides count the tokens of a reply the same way, from what was delivered: the smallest of the tokens the engine reported, the `max_tokens` that were asked for, and the most the text itself can hold. That last bound is one token per 4 visible characters, one per 16 whitespace characters, and 4 to spare, so a provider gains nothing by reporting more than it sent or by padding a reply. Text that runs to more tokens than that, such as Chinese or Japanese, is billed below what the engine counted.

A reply that stops early (the engine failed, you canceled, or the connection dropped) is billed for its text alone, at that same bound and never above `max_tokens`, since no engine count exists for it. The provider bills the text it sent and the consumer the text it received. Those are the same text whenever the connection outlives the reply, which includes a cancel: the consumer waits for the provider's closing message before it books anything. Only when the connection itself drops can they differ, by the pieces that were on their way at that moment, which the provider books and the consumer does not. A reply that produced no text costs nothing, and neither does one whose engine never reported its token usage: that reply ends as cut short on both sides.

What a model writes is reply text whatever form it takes: the answer, a thinking model's reasoning (the engine counts those tokens too) and the name and arguments of each tool call all count toward the bound above. Tool definitions are prompt text. An image in a prompt is billed as a flat 512 prompt tokens, because engines turn images into very different numbers of tokens and neither side can check the other's count. Embeddings have no reply: each input is billed as prompt tokens, at the same bound, once its embedding was delivered.

The prompt is billed as well, because reading a long conversation is work. Neither side takes the other's word for its length. Both count it from the conversation they both hold: each message at the same bound as a reply's text, plus 4 tokens for what a chat template wraps around a message. When the engine counted fewer prompt tokens than that, its count is used. A prompt token is paid at the price for reading and a reply token at the price for writing. The suggestion puts reading at a quarter of writing: an engine takes in a prompt in one batched pass, several times faster per token than it writes, and hosted APIs price input at about a quarter of output for the same reason.

A request costs its prompt tokens times the input price plus its reply tokens times the output price, divided by a million and rounded up to a whole credit: the ledger and every receipt hold whole credits, a request that is billed at all costs at least one, and a receipt whose total is not exactly that is not a receipt. Both sides work it out with the same function from the same numbers. At 4,500,000 credits per million tokens read and 18,000,000 written, a 400-token prompt and a 200-token reply cost 400 × 4.5 + 200 × 18 = 5,400 credits; a 20-token prompt and a 20-token reply from a 140 MB model at its suggested price cost 20 × 0.035 + 20 × 0.14 = 3.5, so 4.

A reply that stops early has no engine count, so its prompt is billed at the bound: the prompt was read even though the reply was cut short. A request that produced no text at all still costs nothing, prompt included. A consumer that received nothing has no evidence that its prompt was ever read, and a provider must not be able to earn by accepting requests and answering none of them.

Before a node serves a peer's request it sets aside the request's worst case, `max_tokens` written and the whole prompt read, which is known up front, at the posted price, against that peer's balance. A request that could take the balance below the credit limit is refused, counting everything already set aside for the peer's other requests in flight, so a burst of requests cannot overshoot the limit together. When the reply ends, or the peer cancels or disconnects, the engine is stopped, the amount set aside is released and the actual cost is booked. A refused peer can ask for fewer tokens, or serve you back first.

A node serves at most `max_concurrent` peer requests at once and refuses the rest as busy; the asking node moves on to the next peer that serves the model, and its API answers 503 when every one of them was busy or changing its price. Your own chats are not counted.
