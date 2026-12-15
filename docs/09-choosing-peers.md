# Choosing a peer and checking it

![Each peer's standing, credit, success rate and speed](screenshots/peers.png)

## Choosing a peer

Your node scores every peer that serves the model and asks the best one first. The score uses only what your node has seen itself, never what a peer says about itself. What it has seen is kept per peer and per exact model: one peer can serve a small model fast and a large one slowly, or have one engine failing while its others answer. A model you never asked a peer for has no figures there and ranks as untried.

| Factor | Measured from |
|---|---|
| Success rate | Your last 20 requests to the peer for this model. An untried peer ranks between a proven one and a failing one. A reply that stopped midway is a failure. |
| Speed | Billed tokens per second, timed from the first piece of each reply to its end. |
| Price | What the peer posts for the model. Cheaper is better; a peer above your limits is not asked at all ([Prices](10-economy.md#prices)). |
| Standing | Your credit with the peer, as far as the receipts your node holds tell. A peer you served, or whose providers you served, is likeliest to say yes. |

The wait from the request to the first piece is kept too, as the peer's **time to first token** for the model (the median of recent waits). The balanced score leaves it out, since it grows with your own prompt; the latency route sorts by it.

A peer that failed its spot checks for the model (below) is not asked for it.

### Routes

A request can ask for an order other than the balanced one, as OpenRouter's `provider.sort` does. The parameters are in [the API page](06-api.md#routing).

- **price**: the peer at which the request could cost least, from the tokens it reads and writes at each peer's price.
- **throughput**: the peer that wrote fastest for your node.
- **latency**: the peer whose first token came soonest.

Each puts what it names first and lets the rest of the score decide between equals. A peer cooling down still comes last, and one that failed spot checks is still not asked. A peer never measured counts as writing 20 tokens per second and starting in one second. A request can also name peers to ask first, the only peers to ask, or peers never to ask. None of this is sent to any peer. In the app, **Route** beside the model picker sets one for a conversation: Cheapest, Fastest, Quickest first token, or Balanced.

### Loaded models

Between two peers that score the same, the one that says it has the model **loaded** goes first: it answers without first reading the weights. It is the peer's own word, so it only breaks ties. Each node asks its engines every 30 seconds, whenever it lists their models, and after it has just asked a model to chat, and tells peers when the answer changes. The Library shows a loaded model as Ready (yours) or Online (a peer's), otherwise Cold or a dash for unknown.

| Engine | Loaded or not |
|---|---|
| llama-server | Loaded while it runs; in router mode, as it reports each model's status |
| vLLM | Loaded while it runs |
| Ollama | The models it lists at `/api/ps` |
| LM Studio | The models with loaded instances at `/api/v1/models` |
| MLX (`mlx_lm.server`), radiance and any other | Unknown: it does not say |

### Cooldown and memory

A peer that fails or says it is busy is held back from that model for two seconds, doubling with each failure in a row up to five minutes; its next good answer clears that. While held back it is asked for that model only after every other peer. A refusal because the price changed, and a reply you canceled, are not failures.

Failures count against the model they happened with, not the whole peer: your node cannot tell a peer's fault from one engine's, and one broken engine should not cost you the peer's good models. A peer that disconnects is out of the list until it reconnects.

The last 20 answers and the failures in a row are kept in `network-memory.json` in the data directory for the 1,024 peer and model pairs asked most recently, so a restarted node still knows whom to rely on. Only counts and timings are kept, never what was asked or answered. A hold-back ends with the node.

The model's details show each provider's success rate, speed and time to first token for that model. The Peers view shows the same three pooled over every model you asked the peer for: an overview that no ranking uses. Every chat reply names who answered and how fast.

## Spot checks

A model is its exact weights. Two honest peers serving the same fingerprint, asked the same short prompt at temperature 0, start with the same word almost every time: 99 to 100% on the same engine, about 96% across engines, and never below 86% in the measurements behind the rule. Different weights agree far less. Your node uses this to catch a peer that claims a fingerprint and serves something else.

After about one in `spot_check_every` network requests for a model (50 by default, at most `spot_checks_per_minute`, 2 by default), your node sends a **probe**: one spot-check request. It goes to a provider chosen at random, with a short prompt made from templates ("Continue: The fox carried the lamp and…") and a budget of 4, 6, 8, 12 or 16 tokens at random, so probes cannot be told by their size. The first word of the answer is compared with another source of the same fingerprint:

- With a copy on your own engines, that copy is the source, and it is right by definition.
- Without one, another provider is. When the two disagree a third breaks the tie and whoever stands alone counts as wrong; with no third, nothing is recorded.

A probe runs only when there are at least two sources. A provider marked as failing is still probed, so that it can be cleared, but is never used as the reference. Your own prompts are never used as probes. Three refusals of probes in a row by one provider for one model count as one failed probe.

A provider is marked "failed checks" for a model when its agreement over its last 50 probes is too low for an honest copy's bad luck: a one-sided binomial test against 80% agreement at the 0.1% level, after at least 12 probes. A marked provider is not asked for that model and is shown so in the Peers view and the model's details. It is cleared once its recent probes agree again (the same test at 5%, so it does not flap). The counts are kept in `spot-checks.json`.

What this does not do:

- A probe costs credit like any request, on both sides; one that needs a tie-breaker costs three.
- A peer that forwards probes to a real copy, or learns the templates (they are in this repository) and answers what looks like a probe from a real copy, passes. So do colluding peers that all serve the same wrong weights, when you hold no copy.
- Samples are small and the first word is a coarse signal. The thresholds come from one experiment on small models; two different models that often agree can take many probes to tell apart.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Finding peers, groups and identity](08-network.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Credit, prices and demand](10-economy.md) →
