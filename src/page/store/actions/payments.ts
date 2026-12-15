// Payments and the node's wallet.
import * as client from '../../node-api/client.ts';
import { receiveNodeState } from './node.ts';

export async function acceptPaymentDisclosure(body) {
  receiveNodeState(await client.acceptPaymentDisclosure(body));
}

// These answer with what the caller needs, and leave the store as it is.
export { fetchWallet, fetchBindingStatement, withdraw, fetchRecoveryKey } from '../../node-api/client.ts';
