# Choosing a peer and checking it

![Each peer's standing, credit, success rate and speed](screenshots/peers.png)

## Choosing a peer

Your node scores every peer that serves the model and asks the best one first. The score uses only what your node has seen for itself, never what a peer says about itself, and what it has seen is kept for each peer and each exact model apart: one peer can write a small model fast and a large one slowly, or have one engine failing while its others answer, so what a peer did with one model says nothing of how it serves another. A model you never asked a peer for has no figures there, and is ranked as an untried one.

- **Success rate** of your last 20 requests to it for this model. A peer you have never asked ranks between a proven one and a failing one, and a reply that stopped midway counts as a failure.
- **Speed**, in billed tokens per second over those answers, timed from the first piece of each reply to its end. The wait before the first piece is left out: it grows with the length of your own prompt, so it says little about the peer. It is timed too, from the request to the first piece, and kept as the peer's **time to first token** for the model (the middle of its recent answers' waits): the balanced score does not use it, and a request that asks for the quickest start sorts by it (see [Routes](#routes)).
- **Price** it posts for this model: cheaper is better, and a peer asking more than you are willing to pay is not asked at all (see [Prices](10-economy.md#prices)).
- **Standing**: your credit with the peer, as far as your node can tell from the receipts it holds. A peer you served, or whose own providers you served, is the likeliest to say yes.

A peer that failed its spot checks for the model (below) is not asked for it at all.

### Routes

A request can ask for another order than the balanced one, the way OpenRouter's `provider.sort` does ([API](06-api.md#routing)): **price** asks first the peer with which it could cost least, counted by the tokens it reads and writes at each peer's price; **throughput** the peer that wrote fastest for this node; **latency** the one whose first token came soonest. Each puts what it names first and leaves the rest of the score to decide between equals; a peer that is cooling down still comes last, and one that failed spot checks is still not asked. A peer never measured is ranked as if it wrote 20 tokens per second and started in a second. A request can also name the peers to ask first, the only ones to ask, or ones never to ask, by peer id. All of it is the asking node's own business: nothing of it is sent to a peer. In the app, **Route** beside the model picker chooses one of these for a conversation (Cheapest, Fastest, Quickest first token) or Balanced, and the conversation keeps it.

Between two peers that score the same, the one that says it has the model **loaded** now goes first: it answers without spending seconds or minutes reading the weights. It is the peer's own word, so it settles a tie and never outweighs anything above. Each node finds out from its engines, which announce nothing, by asking them every 30 seconds and whenever it lists their models or has just asked a model to chat, and tells its peers when the answer changes. The Models list shows each model as warm, cold, or unknown:

| Engine | Loaded or not |
|---|---|
| llama-server | Loaded while it runs; in router mode, as it reports each model's status |
| vLLM | Loaded while it runs |
| Ollama | The models it lists at `/api/ps` |
| LM Studio | The models with loaded instances at `/api/v1/models` |
| MLX (`mlx_lm.server`) and any other | Unknown: it does not say |

A peer that fails or says it is busy is held back from that model for two seconds, doubling with each failure in a row up to five minutes, and its next answer for it clears that. While it is held back it is asked for that model only after every other peer. Failures count against the model they happened with, not the whole peer: your node cannot tell a peer's dropped connection or full slots from an engine that fails for one model (an error, a model too slow to load before the wait runs out, a receipt that claims more than it served), and holding a peer back from all its models for one broken engine would cost you its good ones. A peer that drops connections is out of the list anyway until it reconnects. The record of each peer's last 20 answers for each model, and its failures in a row, is kept in `network-memory.json` in the data directory for the 1,024 peer and model pairs most recently asked, so a restarted node still knows whom it can rely on; a hold-back lasts minutes at most and ends with the node. Only counts and timings are kept, never what was asked or answered. Each offer of a network model carries its peer's success rate, speed and time to first token for that model (`success_rate`, `tokens_per_second` and `first_token_ms` of each of `network_models[].offers` in the state), shown in the model's details. The Peers list shows each peer's success rate, speed and time to first token over all the models you asked it for together (`success_rate`, `tokens_per_second` and `first_token_ms` of each of `peers`): an overview of the peer, which no ranking uses, since a speed across models of different sizes describes none of them. Every reply in the chat names who answered it and how fast.

## Spot checks

A model is its exact weights, so two honest peers that serve the same fingerprint answer the same short prompt at temperature 0 with the same first word almost every time: 99 to 100% for the same engine, about 96% across two different engines, in our measurements. Different weights agree far less. Your node uses this to catch a peer that claims a fingerprint and serves something else.

After about one in `spot_check_every` requests to the network for a model (50 by default; never more than `spot_checks_per_minute`, 2 by default), your node sends one of the model's providers, chosen at random, a short prompt made up on the spot from templates ("Continue: The fox carried the lamp and…"), asks for four tokens, and compares the first word of the answer with another source of the same fingerprint. With a copy of the model on your own engines, that copy is the source, and it is right by definition. Without one, it is another provider; when the two disagree a third breaks the tie and whoever stands alone is counted as wrong; with no third, nothing is recorded against either. Your own prompts are never used as probes.

A provider is marked "failed checks" for that model when its agreement over its last 50 probes is too low to be an honest copy's bad luck: a one-sided binomial test against 80% agreement, below anything honest copies reached, at a 0.1% level, and only after at least 12 probes, so one or two unlucky probes condemn nobody. A marked provider is not asked for that model, shown in the Peers list and in the model's details, and cleared once its recent probes agree again (the same test at 5%, so it does not flap). The counts are kept in `spot-checks.json` in the data directory.

What this does not do:

- A probe is an ordinary request and costs credits like one, on both sides' ledgers; a probe that needs a tie-breaker costs three.
- A peer that passes probes on to a real copy elsewhere, or learns the templates (they are in this repository) and answers what looks like one from a real copy, passes. So does a set of colluding peers that all serve the same wrong weights, when you hold no copy yourself.
- Samples are small and the first word is a coarse signal. The thresholds were chosen from one experiment on small models; a pair of different models that happen to agree often can take many probes to tell apart.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Finding peers, groups and identity](08-network.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Credit, prices and demand](10-economy.md) →
