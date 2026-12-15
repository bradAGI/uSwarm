// What the chain itself shows about a payment, read through an RPC server the owner chose: the
// newest block, whether a transfer authorization was used, and the transaction that carried one
// out. Neither side takes the other's word for a settlement when it can ask the chain.
import { WaitForTransactionReceiptTimeoutError, createPublicClient, http, isAddressEqual, parseAbi, parseEventLogs } from 'viem';

import { WrongChainError, chainIdOf } from './wallet.ts';

// Blocks searched for a settlement in one request to an RPC server.
const LOG_SEARCH_BLOCKS = 2000n;
// What a token's contract logs when a transfer authorization is used (EIP-3009) and when tokens move (ERC-20).
const SETTLEMENT_EVENTS = parseAbi([
  'event AuthorizationUsed(address indexed authorizer, bytes32 indexed nonce)',
  'event Transfer(address indexed from, address indexed to, uint256 value)',
]);
const AUTHORIZATION_STATE_ABI = parseAbi([
  'function authorizationState(address authorizer, bytes32 nonce) view returns (bool)',
]);

// Whether the chain behind `rpcUrl` shows that `transaction` carried out the transfer
// authorization `nonce` of `from`, moving `value` of the token at `asset` to `to`. A provider's
// word that it settled is checked with this. Waits up to `timeoutMs` for a transaction the
// RPC server has not seen yet.
export async function seenOnChain({ rpcUrl, network, asset, from, to, value, nonce, transaction, timeoutMs }) {
  const client = await clientFor(rpcUrl, network);
  let receipt;
  try {
    receipt = await client.waitForTransactionReceipt({ hash: transaction, timeout: timeoutMs });
  } catch (e) {
    if (e instanceof WaitForTransactionReceiptTimeoutError) return false;
    throw e;
  }
  return carriedOut(receipt, { asset, from, to, value, nonce });
}

// Whether a transaction's receipt shows the token itself using that authorization and moving that amount.
function carriedOut(receipt, { asset, from, to, value, nonce }) {
  if (receipt.status !== 'success') return false;
  const logs = parseEventLogs({ abi: SETTLEMENT_EVENTS, logs: receipt.logs.filter(log => isAddressEqual(log.address, asset)) });
  // Both, from the token itself: the transfer alone could be an earlier payment of the same amount.
  const used = logs.some(({ eventName, args }) =>
    eventName === 'AuthorizationUsed' && isAddressEqual(args.authorizer, from) && args.nonce.toLowerCase() === nonce.toLowerCase());
  const moved = logs.some(({ eventName, args }) =>
    eventName === 'Transfer' && isAddressEqual(args.from, from) && isAddressEqual(args.to, to) && args.value === BigInt(value));
  return used && moved;
}

async function clientFor(rpcUrl, network) {
  const client = createPublicClient({ transport: http(rpcUrl) });
  const chainId = await client.getChainId();
  if (chainId !== chainIdOf(network)) throw new WrongChainError(chainId, network);
  return client;
}

// The number of the newest block of the chain behind `rpcUrl`, as a decimal string.
export const chainHead = async ({ rpcUrl, network }) => String(await (await clientFor(rpcUrl, network)).getBlockNumber());

// Looks on the chain, from block `fromBlock` on, for the transaction that carried out the
// transfer authorization `nonce` of `from`. Resolves to its hash, or to null when no block
// up to the newest holds one. A provider that began to settle a payment and never saw how
// that ended finds out with this. Blocks are searched a window at a time, because RPC
// servers refuse a search over too many at once.
export async function findSettlement({ rpcUrl, network, asset, from, to, value, nonce, fromBlock }) {
  const client = await clientFor(rpcUrl, network);
  const newest = await client.getBlockNumber();
  const [used] = SETTLEMENT_EVENTS;
  for (let start = BigInt(fromBlock); start <= newest; start += LOG_SEARCH_BLOCKS) {
    const end = start + LOG_SEARCH_BLOCKS - 1n < newest ? start + LOG_SEARCH_BLOCKS - 1n : newest;
    const logs = await client.getLogs({ address: asset, event: used, args: { authorizer: from, nonce }, fromBlock: start, toBlock: end });
    for (const { transactionHash } of logs) {
      const receipt = await client.getTransactionReceipt({ hash: transactionHash });
      if (carriedOut(receipt, { asset, from, to, value, nonce })) return transactionHash;
    }
  }
  return null;
}

// Whether the EIP-3009 transfer authorization `nonce` of `from` has already been used on chain.
export async function authorizationUsed({ rpcUrl, network, asset, from, nonce }) {
  const client = await clientFor(rpcUrl, network);
  // viem's parameter types need strictNullChecks: under strict: false they ask for authorizationList.
  return Boolean(await client.readContract({
    address: asset,
    abi: AUTHORIZATION_STATE_ABI,
    functionName: 'authorizationState',
    args: [from, nonce],
  } as any));
}
