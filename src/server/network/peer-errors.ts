// The errors a request to peers can end with; the HTTP layer answers each with its own status.
import { BUSY_REFUSAL, CAPABILITY_REFUSAL, CONTENT_REFUSAL, CREDIT_REFUSAL, IMAGES_REFUSAL, PRICE_REFUSAL } from '../../shared/protocol/protocol.ts';

// Sent as a response's `error` when the asking side canceled.
export const CANCELED = 'The request was canceled';

export class PeerError extends Error {}

// The peer could not take the request as it stood; asking again later may succeed.
export class PeerUnavailableError extends PeerError {}

// The peer's price moved after the request's price was read from its catalog.
export class PeerRepricedError extends PeerUnavailableError {}

// The peer's content check declined the conversation; another peer's may not.
export class PeerDeclinedContentError extends PeerError {}

// The request's own routing (its peers, price limit or least bits per weight) leaves no peer to ask.
export class PeerExcludedError extends PeerError {}

// The peer cannot do what the request needs with this model (tools, images, embeddings...), or will not take it from peers.
export class PeerIncapableError extends PeerError {}

// The peer refused for lack of credit. Where every peer did, `retryMaxTokens` is the longest
// reply the credit they told this node of would hold, or null when it holds none.
export class PeerShortOfCreditError extends PeerError {
  declare retryMaxTokens: number | null;
  constructor(message, retryMaxTokens = null) {
    super(message);
    this.retryMaxTokens = retryMaxTokens;
  }
}

// The peer refused for lack of credit and sells some: `quote` is the `payment_required` it sent first.
export class PeerWantsPaymentError extends PeerShortOfCreditError {
  declare quote: any;
  constructor(message, quote) {
    super(message);
    this.quote = quote;
  }
}

// The error each refusal a provider closes a request with stands for, matched verbatim.
export const REFUSALS = new Map([
  [BUSY_REFUSAL, PeerUnavailableError], [PRICE_REFUSAL, PeerRepricedError], [CONTENT_REFUSAL, PeerDeclinedContentError],
  [CAPABILITY_REFUSAL, PeerIncapableError], [IMAGES_REFUSAL, PeerIncapableError], [CREDIT_REFUSAL, PeerShortOfCreditError],
]);
