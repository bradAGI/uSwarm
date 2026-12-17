// The errors a request to peers can end with; the HTTP layer answers each with its own status.
// None reaches a client as it is: `NodeFacade` turns each into a `ChatError`. `PeerAddressError`
// alone is the owner's: an address to add a peer by that cannot be dialed.
import { BUSY_REFUSAL, CAPABILITY_REFUSAL, CONTENT_REFUSAL, CREDIT_REFUSAL, IMAGES_REFUSAL, PRICE_REFUSAL } from '../../shared/protocol/protocol.ts';
import type { ErrorCode } from '../core/error-codes.ts';
import { UswarmError } from '../core/uswarm-error.ts';

// Sent as a response's `error` when the asking side canceled.
export const CANCELED = 'The request was canceled';

// An address the owner gave to add a peer by is none this node can dial (400), or the node has
// not joined the swarm yet (409).
export class PeerAddressError extends UswarmError {
  static status = 400;
  static code: ErrorCode = 'peer_address_refused';
}

export class PeerError extends UswarmError {
  static status = 502;
  static code: ErrorCode = 'peer_failed';
}

// The peer could not take the request as it stood; asking again later may succeed.
export class PeerUnavailableError extends PeerError {
  static status = 503;
  static code: ErrorCode = 'peer_unavailable';
}

// The peer's price moved after the request's price was read from its catalog.
export class PeerRepricedError extends PeerUnavailableError {
  static code: ErrorCode = 'peer_repriced';
}

// The peer's content check declined the conversation; another peer's may not.
export class PeerDeclinedContentError extends PeerError {
  static status = 422;
  static code: ErrorCode = 'peer_declined_content';
}

// The request's own routing (its peers, price limit or least bits per weight) leaves no peer to ask.
export class PeerExcludedError extends PeerError {
  static status = 404;
  static code: ErrorCode = 'peer_excluded';
}

// The peer cannot do what the request needs with this model (tools, images, embeddings...), or will not take it from peers.
export class PeerIncapableError extends PeerError {
  static status = 400;
  static code: ErrorCode = 'peer_incapable';
}

// The peer refused for lack of credit. Where every peer did, `retryMaxTokens` is the longest
// reply the credit they told this node of would hold, or null when it holds none.
export class PeerShortOfCreditError extends PeerError {
  static code: ErrorCode = 'peer_short_of_credit';

  declare retryMaxTokens: number | null;
  constructor(message, retryMaxTokens = null) {
    super(message);
    this.retryMaxTokens = retryMaxTokens;
  }
}

// The error each refusal a provider closes a request with stands for, matched verbatim.
export const REFUSALS = new Map([
  [BUSY_REFUSAL, PeerUnavailableError], [PRICE_REFUSAL, PeerRepricedError], [CONTENT_REFUSAL, PeerDeclinedContentError],
  [CAPABILITY_REFUSAL, PeerIncapableError], [IMAGES_REFUSAL, PeerIncapableError], [CREDIT_REFUSAL, PeerShortOfCreditError],
]);
