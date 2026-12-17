# How it works

![A chat answered by a peer, with what it cost](screenshots/chat-peer.png)

µSwarm is not an inference engine. A node drives the engines you run (llama-server, Ollama, MLX,
vLLM, LM Studio, radiance), and can start llama-server, Ollama or the GPU Pool's workers for you.

1. Each node asks its engines which models they serve, works out which exact weights each one is, and offers its peers the models its owner has chosen to share.
2. Nodes find each other from memory, through each other, on public Nostr relays and in the BitTorrent DHT, and talk over QUIC, directly wherever the network allows it.
3. Chat sends a request to your configured engines or to peers according to the destination shown. A peer request can move to the next peer if the first is busy, refuses, has changed its price or drops out before sending any text. Before a node answers a peer, it checks the conversation; one the check declines never reaches an engine.
4. The reply is passed on piece by piece as the engine writes it. A peer that stops midway leaves the reply cut short: another peer's text is never joined onto it.
5. Both sides book the exchange at the price the provider posted: the provider's `served` and the asker's `used` grow by the same number of credits.
6. The provider signs a receipt for it, the asker checks it against its own figures and signs it too, and both pass it on to their peers.
7. Every node works out, from its own ledger and the receipts it holds, how much credit each peer has with it, and ranks the peers it knows of.

## What counts as the same model

**A model is its exact weights.** Two peers serve the same model only when they hold the same
file. Every model has a fingerprint, and its id on the network follows from the fingerprint alone.
The same file under two names is one model; two files under one name are two. Another format or
quantization answers differently, so it is a separate model.

| Engine | Fingerprint |
|---|---|
| llama-server | SHA-256 of the GGUF file it loaded (for a split model, of the parts' SHA-256s) |
| radiance | SHA-256 of the `.rad` container it lists (`root`); a hash a `files.txt` states is not taken |
| Ollama | SHA-256 of the weights file, which Ollama states. The same GGUF in llama-server has the same fingerprint. The tag's manifest digest is shown beside it and is not part of the identity |
| MLX, vLLM | The Hugging Face repository and the exact revision in the local cache |
| LM Studio, an engine on another machine | None: the engine states nothing to tell the weights by |

An engine in a container names its files by paths inside the container; map its folder to this
machine's to have them read ([Engines in a container](04-engines.md#engines-in-a-container)).

A model with no fingerprint goes by its name and is marked **not verified**. Peers that give the
same name for such a model are taken to serve the same one; it never counts as the same model as a
fingerprinted one. A fingerprint a peer advertises is that peer's claim: spot checks test it
([Choosing a peer](09-choosing-peers.md)).

Hashing a large file takes a while. Until it is done the model is offered under its name, marked
not verified; its id then changes once, to the one its fingerprint gives. Requests on their way are
still served, and the hash is kept in `model-facts.json` so the file is read once.

## Listings and copies

Several files can hold the same weights at different precisions: a full-precision upload and its
8-bit and 4-bit quantizations. Each file is its own model, billed, receipted and spot-checked as
itself. A **listing** gathers them, by what each file declares and never by name:

- a GGUF file's `general.source.repo_url`, the repository llama.cpp's converter read;
- a `.rad` container's `created_by`, when it names one Hugging Face repository;
- a model card with one `base_model` and `base_model_relation: quantized`;
- for a model served straight from a Hugging Face repository (MLX, vLLM), that repository;
- for a model that declares nothing, the repository its owner states in its General tab (`model_sources`).

A fine-tune's or merge's base models (`general.base_model.*`, other card bases) name other weights
and never group. A model that declares nothing, and has no stated source, is a listing of its own.
What a peer declares, and what an owner states, is a claim nothing checks
([Safety and licenses](11-safety-and-licenses.md)). A request for `hf:<repository>` asks for any
copy in the listing ([Listings](06-api.md#listings)).

When more peers serve a different copy under the same name as one of yours, the model's details
name that copy. Peers are counted by their standing with you, so new identities cannot make a copy
look popular. It is a hint only: nothing is downloaded or replaced.

## Quantization and context

How each copy's weights are stored is read from the weights, never from a name:

| Source | Field | Example |
|---|---|---|
| GGUF header | `general.file_type`, else the type llama.cpp infers from its tensors | `Q4_K_M`, `Q8_0`, `BF16` |
| Ollama | Its report of that header | `Q4_K_M` |
| `.rad` container | Each encoding's width | `INT8`, `4-bit`, `Mixed 4+8-bit` |
| MLX or transformers config | The quantization block | `4-bit (g64)`, `AWQ 4-bit`, `FP8` |
| Plain safetensors | The type most bytes have | `BF16` |
| Owner (`model_quantizations`) | Stated in the General tab, only where nothing was read | `Q4_K_M` |

The trained context length is read the same way (GGUF header, container, config). A request may
name OpenRouter's quantization levels (`provider.quantizations`), and only copies in them are asked
([Routing](06-api.md#routing)).

## Can it chat?

Engines also list speech, embedding and other models. When you share a model, the node asks it for
one token each way: a chat, a completion and an embedding, and, for a model that chats, a tool call
and an image. A model that answers none of the first three is not offered, and its row says
**Can't share: can't chat**. Only shared models are asked, because an engine loads a model to
answer. The answer is kept per fingerprint.

## Sharing and credit

In Library, **Swarms** clears the public request and shares with all current private groups.
To choose individual groups, use **Friends & Devices**. **Off** removes both public and group
access. If any update fails, check the reported groups and retry. **Public pending** means
public access was requested but is currently blocked. It can take effect later. A license
that forbids sharing blocks it everywhere. See [Model licenses](11-safety-and-licenses.md#model-licenses).

The listing checkbox, row menu and Space shortcut can add eligible copies to public
sharing. They skip copies already reserved for private groups and models with unclear
terms. To make one of those public, expand the listing and choose **Public** on that
copy. Wait for a sharing change to finish before starting another in the same window.

Peers pay for answers in credits. A peer may run below zero up to its credit line: what its
standing with you allows, plus a small allowance for newcomers ([Economy](10-economy.md)). Three
cases are served without that limit:

- **Your own machines and members of your private groups** are served with no credit limit.
- **Idle seeding** (`idle_seeding`, on by default): while your node serves no other peer request, it
  answers any peer that has run out of credit up to a capped idle allowance per peer, and does so
  even while busy for peers with verified contribution (that served you or hold backed receipts
  reaching you). The reply is still booked and receipted, and idle-unchoke debt does not consume
  the newcomer trust budget for other peers.
- **Pausing** stops all of it: the tray's **Pause sharing**, or the rules "only while I am away" and
  "only on AC power" ([Install](03-install.md#background-and-tray)).

Verified model files can also be served to connected peers over encrypted iroh QUIC when you opt
in to sharing files of models you share (`share_model_files`) or models in your models folder
(`seed_models_dir`), both off by default.

## The Models list

![The Models list](screenshots/models.png)

**Library** in the sidebar lists every model, with **On this device** and **On the network** under
it. A listing of several copies is one row; on this device it opens to a row per copy.

| Column | Shows |
|---|---|
| Model | The name, then the publisher |
| Size | The file's size |
| Runs on | **This device**, the host of an engine on another machine of yours, or how many peers serve it |
| Status | **Warm** (in an engine's memory) or **Cold** (the first answer waits for a load); for a network model, how many providers have it warm |
| Sharing | **Shared**, **Public (your override)**, **Checking**, **Private**, **Groups only** or **Out of the public network** with the reason, or **Can't share** with the reason |
| Output / M | The price in credits per million tokens written |

Those are the defaults. Quant, Providers, Best speed, Format, Verified, Copies, Input / M and
License can be added; the choice is kept in this browser. **⚠ Needs attention**, a filter beside
All, lists shared models whose license does not clearly allow public sharing, shared models that
cannot be shared, and engines that cannot be reached.

The details pane under the list has five tabs: **General** (names, source repository, format,
size, license, fingerprint; for a listing, its copies and its `hf:` id), **Price** (your prices
for reading and writing, the suggested and typical prices), **Providers** (each provider of each
copy, with its price, speed, reliability and spot checks; **Minimum quality** leaves out copies
below a bits-per-weight floor), **API** (a snippet for the model) and **Card** (the `README.md`
kept in the model's folder, drawn as escaped Markdown). The row menu also offers **Download P2P**,
P2P file seeding controls, and deleting a downloaded model's files. A GGUF in the models folder can
be **loaded in the built-in engine** (and unloaded) from its row menu or its General tab, which also
takes a context window and GPU layers for that load; models of engines the node does not manage
are never offered it. In the desktop app, **Open containing folder** shows a model's own file or
folder in the file manager.

Each model of this device has a box in the list's first column: Shift chooses a run of rows and
Ctrl (Cmd on a Mac) one more. The bar over the list then shares the chosen models (**Off**,
**Swarms** or **Public**: Public skips those whose license is unclear or that are kept to groups,
and says so), sets one price on them all, or deletes their files after one question naming how
many. Under the list, the line says what the models on this device take on disk and how much the
disk holding the models folder has free.

**On the network** filters by capability, quantization, price, size, license, verified copies and
provider count, and sorts by **Popular** (answers on the receipts your node holds), **Cheapest** or
**Fastest** (as measured by your node). **Get Models** searches connected peers and Hugging
Face for models to download ([Install](03-install.md#first-engine-and-model)).

In Get Models, a repository's files table names each GGUF file's quantization as its name states
it (marked **guess**, since the file itself is not read until it is downloaded) and, where the
node knows the machine's memory, whether the file **Fits**, is **Tight** or is **Too large**: a
model needs about a fifth more than its file for its context and runtime, and runs from whichever
is larger, the GPU's memory or system memory (three quarters of it on Apple Silicon's unified
memory). It fits within 80% of that, is tight within all of it, and is too large beyond. A
download shows its speed and time left, and can be **paused** and **resumed**: a Hugging Face file
goes on from the bytes it holds with an HTTP Range request, a peer download from its saved pieces,
and either is still checked whole by SHA-256. A gated repository downloads with the Hugging Face
token set in Settings → General, which goes to huggingface.co only.

## The chat

![A thinking model's reasoning folded above its answer](screenshots/chat-thinking.png)

Each conversation keeps its own messages, model, route and system prompt. A reply can be stopped,
which cancels it at the engine, and the last one regenerated. A thinking model's reasoning is folded
above its answer and never sent back. **Options**, in the message box, holds **Thinking** and **Max tokens** (2048 by
default); **Thinking** shows only for a model known to reason (its chat template or Ollama says so,
or its first words when asked were reasoning), and only then is it asked not to think. A reply
that hit the limit while thinking offers a retry with twice the tokens or without thinking. Replies are drawn as Markdown that cannot become markup or script. **Clear chat** asks
before it deletes a conversation's messages.

**Edit** works on any of your messages. Sending the edit starts a new branch of the conversation
from that message and keeps the old one: a **‹ 1/2 ›** switcher under the message moves between
them, and only the branch shown is sent to the model (each message keeps at most 10 versions).
**Export**, under the conversations, opens a menu: **JSON** saves every conversation, and
**Markdown** saves the open one as a `.md` file, without notices or reasoning.

**Options** also holds sampling for the conversation: **Temperature**, **Top P**, **Frequency
penalty**, **Presence penalty**, **Seed** and **Stop sequences**. Empty uses the model's default,
and only what you set is sent. A field shows only when the chosen model's engine is known to
honor it: the node tells llama-server, vLLM, Ollama, LM Studio, MLX and radiance apart by what they
say of themselves, each of which reads all six, while a GPU Pool model reads only temperature,
Top P and seed. An engine of another kind, or a peer's model whose providers do not all say, shows
none, and a listing shows what all its copies honor. When no field is shown, the Sampling group is hidden.

**Image** attaches pictures (PNG, JPEG, GIF or WebP, at most 8 per message) and shows only for
a model that showed it takes images (or, on the network, whose providers offer it). A large
picture is scaled down before it is kept, so that the history still fits the browser's storage.
Redaction scans the text; images are sent as they are.

The search box above **Conversations** finds a chat by its title or the text of its messages
(press **/** in the chat to go there, **Enter** to open the first match, **Escape** to clear it).
The pin on each row keeps that conversation at the top. Under **System prompt**, **Save as
preset** keeps the prompt under a name in this browser (at most 30), **Apply** puts a preset into
the open conversation and **Delete** removes one.

Check the destination beside the model. Chat pins a local selection to the node's engines,
including any configured LAN engines or pools. If no eligible local copy is available, the
request fails. A peer running the whole model receives prior turns and your system prompt.
A fresh chat can start directly with a displayed peer. If a local engine disappears before
you send the first message, Chat asks before sending the draft to a peer. It also asks
before moving history or a system prompt to a different off-device route or model.
Canceling keeps your draft. Peer approval covers any provider serving that model in the
conversation. Returning to this device or clearing the chat revokes approval.

The model chip at the bottom left of the message box opens the model picker, which lists listings
under **Any copy**, then exact files. **Route**, beside it, picks the peer:
**Balanced**, **Cheapest**, **Fastest** or **Quickest first token**
([Choosing a peer](09-choosing-peers.md#choosing-a-peer)). The line under a reply says who answered,
its speed, its first-token time and its cost in credits.

When every peer refuses for lack of credit, the chat offers **Retry with N tokens**, the longest
reply the credit those peers last reported allows. A new node's empty chat lists three steps:
**Connect an engine** (or **Download a model**), **Choose what to share** and **Meet peers**.

Chat saves history in the browser profile's `localStorage`. Changes to different conversations
merge across tabs. If two tabs change the same conversation, saving can pause. Export the
unsaved version before reloading. Exports merge independent edits from other tabs. When
there is a conflict or unreadable history, the export contains this tab’s copy. Keep the
JSON file private because it includes system prompts.

On normal page exit, pending edits are recorded separately for recovery the next time
the page opens. If a closed tab and another writer changed the same chat, recovery keeps
a separate copy without prior peer approval. Recovery depends on available browser storage.
If recovery cannot finish saving, export the recovered copy before closing the page.
A crash or forced quit can prevent the browser from recording pending edits.

## Peers and Friends & Devices

**Peers** has three tabs. **Connected peers** lists the peers connected now; a peer's details offer
**Block this peer**, which lets it go at once and refuses it each time it comes back. **Leaderboard**
ranks peers by standing. **Seen before** lists peers you met before and are not connected to now:
those your node remembers (with when it last met them and the nickname they last announced) and
those on your leaderboard, with **Unblock** for a blocked one. When connections were turned away
since the node started, a note under the list says how many and why.

**Add peer…** in the toolbar shows **My address**, this node's address as text and as a QR code, to
send to another owner, and dials an address another owner sent you, waiting up to 15 seconds. The
peer is kept only once it says who it is and is admitted ([Network](08-network.md#adding-a-peer-by-its-address)).

In **Friends & Devices**, a group's members table has an **Online** column, and an invite shows a
QR code beside its copy field, to scan on the invited device. **QR code** beside your peer ID (here
and in Settings → General) shows it the same way.

## Activity

**Activity** totals what you served and used over 7, 30 or 90 days, with a chart by day and a dashed
running balance, and narrows everything to one peer, one model or both. **By model**, **By peer** and
**By day** show tokens read and written; **Requests** lists each request with its tokens and points
([Economy](10-economy.md#activity)).

## Settings and the window

The box at the top of **Settings** shows only the settings whose label or help holds every word
typed. Settings → General holds **Settings file** (export, import and reset) and **Help**:
**Server log** → **View log** shows the node's last log lines (at most 1,000, kept in memory only)
with a level filter, **Refresh**, **Copy** and **Download**, and **Keyboard shortcuts** lists every
shortcut ([Settings](16-settings.md)). Each API key in Settings → API says when it was made and when a
request last came through it. Settings → Privacy lists your blocked peers and holds **Answer peers'
requests that carry images** (`peer_images`, off by default; the content check reads text only).

Press **?** outside a text field for the keyboard shortcuts; **Ctrl+1** to **8** (**⌘1** to **8** on a
Mac) switch to the sidebar's views, in order. The page also follows its address fragment: `#chat`,
`#library`, `#peers`, `#settings`, `#settings/<section>`, `#shortcuts` or `#logs` opens that view,
section or dialog, which is how the desktop app's tray opens Chat and Settings.

The welcome screen's **Preferences & privacy** step has an **Appearance** row with the toolbar's
theme button: each press moves between System, Light and Dark, at once. The desktop app's tray,
menus and notifications are in [Install](03-install.md#background-and-tray).

At 50 conversations, 200 messages per conversation or four million characters in total,
further changes that exceed the limit stay in memory. Use **Export** › **JSON** in
Conversations before choosing **Trim oldest and save**. Trimming takes effect only after a successful save. If another tab changes the history
after the warning, review the updated export before trying again. Chat sends at most
the latest 200 nonempty user and assistant messages plus the system prompt.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

[Contents](README.md) · [Glossary](02-glossary.md) · [Glossary](02-glossary.md) →
