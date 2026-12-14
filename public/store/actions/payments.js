// Payments and the node's wallet.
import * as client from '../../api/client.js';
import { receiveNodeState } from './node.js';

export async function acceptPaymentDisclosure(body) {
  receiveNodeState(await client.acceptPaymentDisclosure(body));
}

// These answer with what the caller needs, and leave the store as it is.
export { fetchWallet, fetchBindingStatement, withdraw, fetchRecoveryKey } from '../../api/client.js';
