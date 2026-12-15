# Finding peers, groups and identity

## Finding and reaching peers

No server of µSwarm's own is involved. A node learns where other nodes are in four ways that do not depend on each other, so no one kind of server has to be up:

- **Remembered peers.** A node keeps the addresses of the peers it has connected to in `peers.json` in its data directory (256 at most, each for 30 days after it was last met) and dials them when it starts, before it asks anyone else. Nodes that have met find each other again with every server below gone, as long as their addresses still hold.
- **Peer exchange.** Connected peers tell each other whom else they are connected to, so one connection leads to the rest of the network. A node passes on only addresses it is connected through itself, takes 16 addresses per message and lets one peer start 64 dials over the life of a connection, and remembers an address only once the peer it was told about has authenticated there.
- **Nostr relays** are a bulletin board. Every two minutes, and whenever its address changes, a node posts its network address there as a signed note that expires after five minutes, and reads the notes of the others. The defaults are nine public relays run by different people (`nos.lol`, `relay.primal.net`, `relay.snort.social`, `nostr.mom`, `offchain.pub`, `relay.nostr.net`, `nostr.bitcoiner.social`, `relay.ditto.pub`, `relay.nostr.wirednet.jp`); any Nostr relay works, including [one you run](https://github.com/hoytech/strfry). Every relay is used independently of the others, so two nodes meet this way if they share one relay that works.
- **The BitTorrent DHT** has millions of nodes and no operator. A node announces the UDP port of its DHT socket under a key all µSwarm nodes share, and a node that finds that port there asks it for the same signed note. The DHT is entered through `dht_bootstrap` (`dht.transmissionbt.com:6881` and `dht.libtorrent.org:25401` by default), which only make the introduction: if both are down, a node that is starting cannot enter the DHT. The limit of this way: the note is fetched from the announcing node itself, so only a node whose DHT port strangers can reach is found through the DHT. A node behind a home router usually is not, unless that port is forwarded to it; it still finds the nodes that are, and learns of the rest from them through peer exchange.

Emptying `nostr_relays` or `dht_bootstrap` turns that way off. A private network can run on remembered peers and peer exchange alone: let each new node meet one member once, through a relay you run or a DHT of your own, and then empty both lists.

Connecting is a separate matter, and it does still lean on servers:

- **iroh relays** help two nodes punch through their routers to a direct connection, and carry the traffic, encrypted end to end, for as long as that fails. The defaults are the four public relays of iroh's makers (`*.relay.n0.iroh.link`); you can run [your own](https://github.com/n0-computer/iroh/tree/main/iroh-relay). With none, a node connects only to peers it can reach directly, such as those on the same network or with a public address. Two nodes that are both behind routers need a relay they share to connect at all, however they found each other.

The Peers view's Connection column shows how traffic with each peer goes right now: Direct (hover for the address) or Relayed, with the relay's host. A connection made through a relay usually turns direct within moments, and the relay then stays open only as a fallback. The relay sees that two nodes talk, never what they say.

A node listens on two UDP ports that follow from its identity and so stay the same from one run to the next: one for connections and one for the DHT. They are what a peer remembers and what you would forward on a router; the node prints both when it starts. If another program holds one of them, the node takes any free port for that run.

Whoever connects is then authenticated by its peer identity, below; an address proves nothing by itself, wherever it came from. That does not stop someone from running many nodes, so a flood of real but useless nodes can still crowd the list of remembered peers.

## Private groups

![Groups under Settings](screenshots/groups.png)

A node can also be in private groups: invite-only networks of named peers, such as friends, a team or a company, with no server of their own. A group is two things:

- **A secret** of 32 random bytes. The place members announce themselves at (a Nostr `d` tag and a DHT key) and the key that seals their announcements (AES-GCM) both follow from it, and each node announces under a Nostr key of its own for each group. Without the secret, a group's announcements cannot be read or linked to the public network or to each other.
- **A roster**: the peer IDs of its members, signed by the node that created the group, its owner. A peer is a member only if its authenticated peer ID is on the newest roster your node holds; knowing the secret lets nobody in.

To invite someone, they send you their peer ID (Settings, Groups); you make an invite for it, which adds them to the roster, and send them the invite. It holds the group's name, its secret, your public key and the roster, and no private key: whoever holds it can neither join as anyone else nor change who is in the group. Only the owner changes the roster. Members pass the newest roster to each other when they meet. Removing a member takes effect at once on your node: it is served nothing more and let go. Other members stop serving it as soon as the new roster reaches them, and the removed node leaves the group when it reads it.

A node can be in the public network and in groups at once, or, with `public_network` off, in its groups alone: it then announces itself only on its groups' channels and closes every connection from a peer that is not a member, once that peer has said who it is. Models are shared separately: `shared_models` for the public network, and a list per group. Each peer is offered the models shared with the groups it is in with you, plus your public ones while you are public, and nothing else; a request for any other model is refused before an engine sees it. Peer exchange and receipts follow the same lines: your node introduces two peers, or passes on a receipt naming a peer, only when they are in a group together or both are outside all of your groups. Credit works as everywhere else.

Limits: a removed member keeps the secret, so it can still read the group's announcements and learn members' addresses, though every member that has the new roster refuses it. A member that was offline when someone was removed serves them until it meets another member. The owner's identity key is the group's: if it is lost, nobody can change the roster again. Within a group, members see each other's receipts and nicknames as on the public network. Groups are kept in `groups.json` in the data directory, readable only by you, since it holds the secrets.

## Peer identity

Each node generates an ECDSA key pair on first run and keeps it in its data directory, readable only by you. The peer ID is derived from the public key, and every protocol message is signed, so a peer cannot spend another peer's credit, and a receipt needs both peers' keys. Creating a fresh identity is free, and identities can sign receipts for each other at no cost; such receipts are stored and shown, and earn nothing with anyone they did not serve.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Local API (OpenAI and Anthropic)](06-api.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Choosing a peer and checking it](08-choosing-peers.md) →
