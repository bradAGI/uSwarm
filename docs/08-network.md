# Finding peers, groups and identity

## Finding peers

µSwarm runs no server of its own. A node learns where other nodes are in four independent ways, so no single kind of server has to be up.

| Way | How it works | Setting | Limits |
|---|---|---|---|
| Remembered peers | Addresses of peers met before, kept in `peers.json` in the data directory and dialed first at start. | always on | 256 peers, each kept 30 days after it was last met |
| Peer exchange | Connected peers tell each other whom else they are connected to. A node passes on only addresses it is connected through itself, and remembers one only after the peer has authenticated there. | always on | 16 addresses per message; 64 dials per peer per connection |
| Nostr relays | Every two minutes, and whenever its address changes, a node posts its address as a signed note that expires after five minutes, and reads the others' notes. Each relay is used on its own, so two nodes meet if they share one working relay. | `nostr_relays` (nine public relays run by different people) | Any Nostr relay works, including [one you run](https://github.com/hoytech/strfry) |
| BitTorrent DHT | A node announces its DHT port under a key all µSwarm nodes share; a node that finds the port asks it for the same signed note. | `dht_bootstrap` (`dht.transmissionbt.com:6881`, `dht.libtorrent.org:25401`) | Only a node whose DHT port strangers can reach is found this way |

Emptying `nostr_relays` or `dht_bootstrap` turns that way off. The bootstrap nodes only make the introduction: if both are down, a starting node cannot enter the DHT. A node behind a home router is usually not found through the DHT unless its port is forwarded; it still finds nodes that are, and learns of the rest through peer exchange.

A private network can run on remembered peers and peer exchange alone. Let each new node meet one member once, through a relay you run or a DHT of your own, then empty both lists.

A node that seeds model files also posts a separate note listing the models it seeds, on the same relays, and announces up to 64 of them as extra DHT keys. Downloads use it to find seeders.

## Connecting

Finding a peer and reaching it are separate. **iroh relays** (`iroh_relays`) help two nodes behind routers open a direct connection, and carry the traffic, encrypted end to end, while that fails. The defaults are the public relays of iroh's makers; you can run [your own](https://github.com/n0-computer/iroh/tree/main/iroh-relay). With none, a node connects only to peers it can reach directly. Two nodes both behind routers need a shared relay to connect at all.

The Peers view's Connection column shows how traffic with each peer goes now: Direct (hover for the address) or Relayed, with the relay's host. A relayed connection usually turns direct within moments, and the relay then stays open as a fallback. The relay sees that two nodes talk, never what they say.

A node listens on two UDP ports derived from its identity, so they stay the same across restarts: one for connections, one for the DHT. These are what peers remember and what you would forward on a router; the node prints both at start. If another program holds one, the node takes a free port for that run.

Whoever connects is authenticated by its peer identity (below). An address proves nothing by itself.

### Adding a peer by its address

A peer that no discovery reaches, such as one on your own network with every discovery list empty,
can still be added by hand. Its owner copies **My address** from the Peers view's **Add peer** dialog
(`state.swarm_address`: its iroh endpoint ticket, with its direct addresses and its iroh relay) and
sends it to you; you paste it in the same dialog (`POST /api/peers/add`). Your node dials it and
waits up to 15 seconds. The address is a hint like any other: the peer is kept only once it
authenticates and is admitted, is then remembered like any peer, and shows **Found by: You added
it**. Of the relay an address names, only one in your `iroh_relays` is used. A peer ID alone is no
address: iroh here has no lookup from an id to where it is.

### Blocking a peer

**Block** in a peer's details, or in Peers › Seen before, adds it to `blocked_peers`. Your node lets it go at
once, refuses it each time it connects again (counted as a peer turned away), never dials an address
said to be its, never tells other peers of it nor it of them, and passes on no receipt that names it.
Unblock it in Seen before or Settings › Privacy.

### Peers seen before

The Peers view's **Seen before** tab lists peers you are not connected to now: those your node
remembers in `peers.json` (with when it last met them, and the nickname they last announced) and those
on your leaderboard, of which no time is kept.

### Relay-only mode

With `privacy_relay_only` on, a node minimizes IP exposure to peers on a best-effort basis:

- its announcements, peer-exchange introductions, and dials carry no direct address, only its iroh relay;
- it does not join the DHT;
- it sends no nickname and omits direct GPU Pool hints.

It needs at least one entry in `iroh_relays`. Note that relay servers still see your IP address, and iroh's underlying transport may still attempt direct UDP hole-punching — use a VPN or Tor if you need strict IP anonymity.

## Private groups

A node can also be in private groups (Friends & Devices in the page): invite-only networks of named peers, such as friends or a team, with no server of their own. A group is two things:

- **A secret** of 32 random bytes. Where members announce themselves (an hourly rotating Nostr `d` tag derived from the secret) and the key that seals their announcements (AES-GCM) both follow from it, and each node announces under its own Nostr key per group. Private groups never announce on the public Mainline DHT, so their announcements cannot be read or tied to your public IP or identity.
- **A roster**: the peer IDs of its members, signed by the node that created the group, its owner. A peer is a member only if its authenticated peer ID is on the newest roster your node holds. Knowing the secret lets nobody in.

To invite someone, they send you their peer ID; you make an invite for it (Friends & Devices, Invite peer), which adds them to the roster, and send them the invite. It holds the group's name, its secret, the owner's public key and the roster, and no private key: whoever holds it cannot join as anyone else or change the roster. Only the owner changes the roster; members pass the newest one on when they meet. A removed member is served nothing more by your node at once, and by other members as soon as the new roster reaches them.

A node can be in the public network and in groups at once, or, with `public_network` off, in its groups alone: it then announces itself only on its groups' channels and drops every connection from a non-member once that peer has said who it is.

Models are shared separately: `shared_models` for the public network and a list per group. Each peer is offered the models shared with the groups it has in common with you, plus your public ones while you are public. A request for any other model is refused before an engine sees it. Peer exchange and receipt gossip follow the same lines: your node introduces two peers, or passes on a receipt naming one, only when they share a group or are both outside all your groups. How members are served is in [Credit](10-economy.md#who-is-served-without-credit).

Limits:

- A node can be in 16 groups. A group has at most 256 members and a name of 1 to 48 characters.
- A removed member keeps the secret, so it can still read announcements and learn members' addresses, though every member with the new roster refuses it.
- A member offline when someone was removed serves them until it meets another member.
- The owner's identity key is the group's: if it is lost, nobody can change the roster again.
- Members see each other's receipts and nicknames, as on the public network.

Groups are kept in `groups.json` in the data directory, readable only by you, since it holds the secrets.

## Peer identity

Each node makes an ECDSA P-256 key pair on first run and keeps it in its data directory, readable only by you. The peer ID, 32 hex characters, is derived from the public key. The opening `hello` frame is unsigned; every frame after it is signed. So a peer cannot spend another's credit, and a receipt needs both peers' keys. A fresh identity costs nothing: what that means for credit is in [What this guarantees](10-economy.md#what-this-guarantees).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Build on µSwarm](07-build-on-uswarm.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Choosing a peer and checking it](09-choosing-peers.md) →
