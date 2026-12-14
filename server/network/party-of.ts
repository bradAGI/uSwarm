// The party a session's peer is in a receipt.
export const partyOf = session => ({ peerId: session.remotePeerId, publicKey: session.publicKey });
