// A connected peer as the node keeps it (PeerNetwork.#connected): its link, who it is, what it
// has said of itself, and `send`, which takes only messages the protocol defines, typed as the
// receiving node will accept them (PeerMessage in src/shared/protocol/protocol.ts).
import type { PeerMessage } from '../../shared/protocol/protocol.ts';

// Anything a message can be sent to: a session, or a test's stand-in for one.
export interface PeerMessageSink {
  remotePeerId?: string;
  send(message: PeerMessage): unknown;
}

export interface PeerSession extends PeerMessageSink {
  link: any;
  remotePeerId: string;
  // The key the peer id is derived from, as the peer sent it.
  publicKey: string;
  // What its `announce`, `catalog` and `credit` messages said last.
  nickname: string;
  models: PeerMessage<'catalog'>['models'];
  gpuPool?: PeerMessage<'catalog'>['gpu_pool'] | null;
  creditToSpend: number | null;
  // The private groups it shares with this node.
  groups: string[];
}
