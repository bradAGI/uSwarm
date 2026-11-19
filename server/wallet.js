import { readFile, writeFile } from 'node:fs/promises';

import { x402Version } from '@x402/core';
import { ExactEvmScheme } from '@x402/evm/exact/client';
import { createPublicClient, erc20Abi, http, isAddress, isHex, verifyMessage } from 'viem';
import { generatePrivateKey, privateKeyToAccount } from 'viem/accounts';

import { importPeerKey } from '../lib/identity.js';

const OWNER_ONLY = 0o600;
const PEER_SIGN_ALGORITHM = { name: 'ECDSA', hash: 'SHA-256' };
const BINDING_CONTEXT = 'sidecar-wallet-binding-v1';
// The only way of moving the token this wallet signs for: an EIP-3009 transfer authorization.
const TRANSFER_METHOD = 'eip3009';

// Both keys sign the same sentence: the peer says "this wallet is mine" and the wallet says
// "this peer is mine", so neither can be claimed by someone who holds only the other.
const bindingStatement = (peerId, address) => [BINDING_CONTEXT, peerId, address.toLowerCase()].join('\n');

// The EVM chain id of a CAIP-2 network such as `eip155:8453`.
export function chainIdOf(network) {
  const [namespace, reference] = network.split(':');
  if (namespace !== 'eip155' || !/^[1-9]\d*$/.test(reference)) throw new Error(`"${network}" is not an eip155 network id`);
  return Number(reference);
}

// The node's own wallet. Its key never leaves this object, and so never leaves this machine.
export class Wallet {
  #account;

  constructor(privateKey) {
    this.#account = privateKeyToAccount(privateKey);
  }

  get address() {
    return this.#account.address;
  }

  // The wallet's balance of the token at `asset`, in the token's base units. Refuses an RPC
  // server for another chain, whose answer would be a balance the wallet cannot spend here.
  async balance({ rpcUrl, network, asset }) {
    const client = createPublicClient({ transport: http(rpcUrl) });
    const chainId = await client.getChainId();
    if (chainId !== chainIdOf(network)) throw new Error(`${rpcUrl} serves chain ${chainId}, not ${network}`);
    return client.readContract({ address: asset, abi: erc20Abi, functionName: 'balanceOf', args: [this.address] });
  }

  // Signs an x402 `exact` payment for `requirements` and resolves to the PaymentPayload.
  // It signs whatever amount and recipient it is given: the caller checks those first.
  async signPayment(requirements) {
    if (requirements.scheme !== 'exact') throw new Error(`Cannot pay with the "${requirements.scheme}" scheme`);
    const method = requirements.extra?.assetTransferMethod ?? TRANSFER_METHOD;
    if (method !== TRANSFER_METHOD) throw new Error(`Cannot pay through "${method}"`);
    const { payload } = await new ExactEvmScheme(this.#account).createPaymentPayload(x402Version, requirements);
    return { x402Version, accepted: requirements, payload };
  }

  // A statement, signed by the peer identity and by the wallet, that the two belong together.
  async bind(identity) {
    const statement = bindingStatement(identity.peerId, this.address);
    const peerSignature = await crypto.subtle.sign(PEER_SIGN_ALGORITHM, identity.privateKey, new TextEncoder().encode(statement));
    return {
      address: this.address,
      peer_signature: Buffer.from(peerSignature).toString('base64'),
      wallet_signature: await this.#account.signMessage({ message: statement }),
    };
  }
}

// The wallet's key lives in a file only its owner can read; losing it means losing the funds in it.
export async function loadOrCreateWallet(path) {
  let stored;
  try {
    stored = JSON.parse(await readFile(path, 'utf8'));
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    const privateKey = generatePrivateKey();
    // `wx` fails rather than replace a key that appeared in the meantime.
    await writeFile(path, JSON.stringify({ privateKey }), { mode: OWNER_ONLY, flag: 'wx' });
    return new Wallet(privateKey);
  }
  return new Wallet(stored.privateKey);
}

// Whether `binding` proves that the peer with this public key and the wallet at
// `binding.address` are held by the same party. `binding` comes from a peer and may be anything.
export async function verifyWalletBinding(binding, publicKeyBase64) {
  const { address, peer_signature: peerSignature, wallet_signature: walletSignature } = binding ?? {};
  if (typeof address !== 'string' || !isAddress(address)) return false;
  if (typeof peerSignature !== 'string' || !isHex(walletSignature)) return false;
  const peer = await importPeerKey(publicKeyBase64);
  if (!peer) return false;
  const statement = bindingStatement(peer.peerId, address);
  const signedByPeer = await crypto.subtle.verify(
    PEER_SIGN_ALGORITHM, peer.key, Buffer.from(peerSignature, 'base64'), new TextEncoder().encode(statement));
  if (!signedByPeer) return false;
  try {
    return await verifyMessage({ address, message: statement, signature: walletSignature });
  } catch {
    // Recovering the signer throws on bytes that are not a signature at all, which proves nothing.
    return false;
  }
}
