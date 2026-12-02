# How it works

![A chat answered by a peer, with what it cost](screenshots/chat-peer.png)

1. Each node asks its engines which models they serve, works out which exact weights each one is, and offers its peers the models its owner has chosen to share
2. Nodes find each other from memory, through each other, on public Nostr relays and in the BitTorrent DHT, and talk over QUIC, directly wherever the network allows it
3. A chat for a model one of your engines serves is answered there; otherwise it goes to the best peer that serves it, and on to the next one if that peer is busy, refuses, has changed its price or drops out before it has sent any text. Before a node answers a peer it checks the conversation, and one the check declines never reaches an engine
4. The reply is passed on piece by piece as the engine generates it. A peer that stops midway leaves the reply cut short: another peer's text is never joined onto it
5. Both sides book the exchange at the price the provider posted: its `served` and the consumer's `used` grow by the same amount, in microdollars of credit
6. The provider signs a receipt for it, the consumer checks it against its own figures and signs it too, and both pass it on to their peers
7. Every node works out from its own ledger and the receipts it holds how much credit each peer has with it, and ranks the peers it knows of

## What counts as the same model

**A model is its exact weights.** Two peers serve the same model only when they hold the same file. Every model has a fingerprint, and its id on the network follows from the fingerprint alone, so the name an engine gives a model changes nothing: the same file under two names is one model, and two files under one name are two.

The same model in another format or at another quantization is a separate entry, and that is deliberate. It answers differently. Measured on real models at temperature 0, the identical file agrees with itself on 99 to 100 percent of answers, and on 96 percent across two engines (llama-server and Ollama); an MLX 4-bit copy and a GGUF copy of the same small model agree on only 48 to 60 percent, no better than two neighboring models do. A request sent to "the same model" in another file would get another model's answer. Models' own metadata does not help either: only about one model in nine states which model it was converted from. So nothing is grouped by name, by family or by a rule such as "4-bit or better".

Where the fingerprint comes from:

| Engine | Fingerprint |
|---|---|
| llama-server | The SHA-256 of the GGUF file it loaded (for a model split over several files, of the files' SHA-256s) |
| Ollama | The SHA-256 of the weights file, which Ollama states. The same GGUF in llama-server has the same fingerprint, so the two serve one model. The digest of the tag's manifest, which also covers the template and parameters, is shown beside it and is not part of the identity |
| MLX, vLLM | The Hugging Face repository and the exact revision in the local cache |
| LM Studio, an engine on another machine | None: the engine states nothing to tell the weights by |

A model with no fingerprint goes by its name and is marked **not verified**. Two peers that give the same name for such a model are taken to serve the same one, because nothing better is known; it never counts as the same model as a fingerprinted one. A fingerprint a peer advertises is that peer's claim: nothing proves a peer runs the file it names.

Reading a file of many gigabytes takes a while. Until that is done the model is offered under its name, marked not verified; its id then changes once, to the one that follows from its fingerprint, and never again. Requests already on their way are still served, the chat keeps its chosen model, and the hash is kept in `model-facts.json` so the file is read once.

**Which copy others serve.** Each row of the Models list shows how many peers serve that exact model. When enough peers serve a different copy that calls itself by the same name as one of yours, and more than serve yours, the model's details say so and name that copy exactly: the Hugging Face repository and revision, or the file's SHA-256 and what peers call it. Peers count by their standing with you where any has some, so a crowd of new identities cannot make a copy look popular. It is a hint and nothing more: nothing is downloaded, replaced or ranked lower.

**Copies of one model.** Several files can hold the same weights at different precisions: a full-precision upload and its 8-bit and 4-bit quantizations. Each is its own model to the network, billed, receipted and spot-checked as that file. They are gathered under one **listing** only by what each file declares about itself: a GGUF file's `general.source.repo_url` (the Hugging Face repository llama.cpp's converter wrote it from), or a model card that names one `base_model` with `base_model_relation: quantized`. A model served straight from a Hugging Face repository (MLX, vLLM) is a copy of that repository, so an original and its conversions share a listing. Nothing is grouped by name. A file's `general.base_model.*` and a card's other base models are not read for this: they name the models a fine-tune or a merge was made from, which are other weights (`Qwen2.5-0.5B-Instruct` names `Qwen2.5-0.5B`). A model that declares nothing is a listing of its own, unless its owner states the repository its weights came from in its General tab (`model_sources`), which counts as its declaration. Nothing checks such a claim, a peer's or an owner's: a false one puts a file into a popular listing, where buyers who ask for the listing may reach it. The guards are those of any copy: each file is billed, receipted and spot-checked as itself, and a provider whose answers fail spot checks is no longer asked. A spot check compares answers with another source of the same exact file, though, so a file only one provider serves and nobody can fingerprint, as stated sources usually are, has nothing to be compared with: it is shown unverified, and a buyer who wants none of that can ask for one exact file, or leave the provider out (`provider.ignore`). Hugging Face takes a repository's name in any case, so copies are grouped by it in any case, and the listing is shown by the name as its copies write it (where they differ only in case, the form the most providers declare). For a peer's model, what it declares is that peer's claim, like the rest of its catalog. Asking for `hf:<repository>` asks for any copy in the listing (see [the API](api.md#listings)).

**Quantization.** Each copy says how its weights are stored, read from the weights and never from a name: a GGUF file's own `general.file_type` (`Q4_K_M`, `Q8_0`, `BF16`...), or, for a file that states none, the type llama.cpp itself takes it for from its tensors; what Ollama reports of that header; the quantization block of an MLX or transformers config (`4-bit (g64)`, `AWQ 4-bit`, `FP8`...); or, for safetensors weights kept as they are, the type most of their bytes have. The Models list shows it in its Quant column and Explore filters by it. For weights nothing can be read of, the owner may state it in the model's General tab (`model_quantizations`), from a fixed list; like a stated source, peers are told it and nothing checks it. A request may name OpenRouter's quantization levels (`provider.quantizations`), and only copies in them are asked ([the API](api.md#routing)).

**Can it chat?** Engines also list speech, embedding and other models. When you share a model, the node asks it for one token each way: a chat, a completion and an embedding. A model that answers none of them is not offered to peers, and its row says **Can't share: can't chat** with no box to tick; **Keep it private** in its details takes the request back, and sharing it again later asks once more. Only models you share are asked, because an engine loads a model to answer. The answer is remembered per fingerprint.

## The Models list

![The Models list, with a model's prices in the Pricing tab](screenshots/models.png)

One row per listing, yours first (the sidebar's **Yours** is every model of your engines, on this device or on another machine of yours): a model of one copy reads like a plain model, and the copies of one model (see above) share a row. On the network that row stands for any of its copies; on this device it opens, with the arrow beside its name or Enter on it, to a row per copy under it. The name leads, with the publisher in gray after it. The columns shown at first are Model, Runs on (**This device** for a model of an engine on this machine, the engine's host, such as `192.168.0.198`, for one on another machine of yours, or how many peers serve it), Providers (the peers that serve any of its copies, or, for a model of yours, the other peers that serve that exact file), Copies, Input / M and Output / M (what a million tokens cost to read and to write: "from" the lowest provider's price on the network, the lowest to the highest of your own copies' prices), Best speed (the fastest any provider answered you), License and Sharing. Click a header to sort by it, again to turn the order round. Right-click the header, or press Shift+F10 on it, to choose the columns: Format, Size, Verified and Loaded can be brought back. The order and the columns are kept in this browser only.

**Sharing** says one thing per model: **Shared**, **Shared, no license** (shared, though nobody knows its license allows it), **Checking** (being asked what it can do), **Private**, **Groups only**, or **Can't share** with the reason, where nothing can be ticked. Sharing and price are each copy's own; the row of a listing of your copies has one box that shares every copy that can be, or takes them all back, and shows a dash while only some are shared.

The pane under the list has four tabs: **General** (names, the repository the weights were converted from, which you can state for a model that declares none, format, size, peers, license and fingerprint; for a listing, its copies and the `hf:` id to ask for it by), **Pricing** (your prices for reading and writing, the size the suggestion follows from, the price asked now and the typical one), **Providers** (for a model you do not hold, every provider of every copy: the copy's format, precision and size, its prices, and how fast, how soon and how reliably it answered you, with its spot checks) and **Engines**. Where a listing's copies differ in precision, **Minimum quality** in its Providers tab leaves out the copies below the bits per weight chosen, and a chat started from it is answered only by a copy that precise.

**Chat with model** on a listing asks for any of its copies, here first; on a copy, for that exact file.

**Needs attention**, under Models in the sidebar, counts and lists a model you share whose license is not known, one you share that cannot be shared (its license forbids it, or it answered nothing), and an engine that cannot be reached. A model you keep private needs nothing, whatever its license.

## Explore

![Explore: the network's models as cards, with filters](screenshots/explore.png)

The Models list is where you run your own models; **Explore**, under Chat in the sidebar, is where you find and compare what the network serves. It shows one card per listing on the network (your own models are left out: they are in Models): the model and its publisher, the lowest price to read and to write a million tokens, the best speed and quickest first token any provider gave you, what it can do, its license (flagged when no provider names one your node has read the terms of), whether its copies are known by their exact weights, how many providers and copies it has, and how many answers to it your node has seen.

Search (press `/`) matches the model, its publisher, a copy's name and a provider's nickname. The filters narrow by what the model can do, the highest output price, its size (under 4 GB, 4 to 20 GB, over 20 GB; a model of unknown size meets none of them), its license (allows sharing, allows paid serving, and whether to include licenses that are not known) and its providers (two or more, verified copies only). Three sorts use only what your node has:

- **Popular**: the most answers on the receipts your node holds, its own and those it learned from peers, then the most providers.
- **Cheapest**: the lowest price to write a million tokens, then to read them.
- **Fastest**: the most tokens per second any provider wrote for you, then the quickest first token. A model nobody has answered you for comes last.

There is no "Newest": your node does not record when it first saw a model. Context length and a description are not shown either, because no engine or catalog tells your node either one.

A card opens the model's page: its prices, best speed, quickest first token and the best share of your requests a provider answered; **Providers**, every provider of every copy with its prices, speed, first token, answers and spot checks; **API**, a program for the OpenAI SDK that asks your node for this model by the id to use (the `hf:` listing where it has several copies) with the route you choose; and **About**, its license, source, copies and fingerprints. **Chat** opens a conversation with it, and **Copy API id** copies the id. Escape goes back to the catalog.

## The chat

![A thinking model's reasoning folded above its answer](screenshots/chat-thinking.png)

The app keeps several conversations, each with its own messages, model, route and optional system prompt. A reply is drawn as Markdown while it arrives and can be stopped, which cancels it at the engine and keeps the text so far; the last reply can be regenerated and the last message edited and sent again. A thinking model's reasoning is shown folded away above its answer, and never sent back to the model; the **Thinking** switch beside the message box turns thinking off for a conversation. A reply that reached **Max tokens** (2048 by default, room for a small model to think and then answer) while the model was still thinking says so, with one click to retry with twice the tokens or without thinking. Links in a reply open only if they are `http` or `https`, images are never loaded, and nothing a model writes can become markup or script.

**Model and route.** The model picker lists, under **Any copy**, the listings of several copies, then the exact files on this device and on the network. Beside it, **Route** chooses how the peer that answers is picked: **Balanced** (the node's own order, see [Choosing a peer](choosing-peers.md#choosing-a-peer)), **Cheapest**, **Fastest** or **Quickest first token**. Each conversation keeps its own, and a new one starts with the route of the one it was started from. It is grayed out while the model is on this device, which answers first. The line under a reply says who answered and how: the peer, its speed, how long its first token took and what the reply cost in dollars, or this device and its speed.

**Not enough credit.** When every peer serving a model refuses a request for lack of credit, the chat says so in plain words, offers **Retry with N tokens**, the longest reply the credit those peers told your node of holds, and **How to earn credit**. Each provider tells every peer what it may still spend there, when they meet and after every request; the status bar adds that up as **Can spend**, beside what you earned and spent, all in dollars of credit. It is what the peers you are connected to last said, and a peer that has said nothing is left out.

**A new node.** While a node is not set up, its empty chat lists three steps, each done or next: **Connect an engine**, **Choose what to share** and **Meet peers**. Choosing what to share lists every model of this device: those whose license is known to allow sharing and that did not fail to answer are ticked to begin with, the others say why not (a model whose license nobody knows is listed unticked), and nothing is shared until you confirm. The sample prompts appear only once a model can answer them.

Conversations live in the browser profile's `localStorage`, never on the node. At most 50 conversations of 200 messages each are kept, in about four million characters all told; past any of these limits the oldest conversations go first, then the oldest messages of the open one.
