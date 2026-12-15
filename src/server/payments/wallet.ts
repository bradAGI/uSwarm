// The node's wallet: its key, kept in a file only the owner can read, the payments it signs, and
// its binding to the peer identity, which both keys sign.
import { readFile, writeFile } from 'node:fs/promises';

import { x402Version } from '@x402/core';
import { ExactEvmScheme } from '@x402/evm/exact/client';
import { createPublicClient, createWalletClient, erc20Abi, http, isAddress, isHex, verifyMessage } from 'viem';
import { generatePrivateKey, privateKeyToAccount } from 'viem/accounts';

import { importPeerKey } from '../../shared/protocol/identity.ts';
import { UswarmError } from '../core/uswarm-error.ts';

const OWNER_ONLY = 0o600;
const PEER_SIGN_ALGORITHM = { name: 'ECDSA', hash: 'SHA-256' };
const BINDING_CONTEXT = 'sidecar-wallet-binding-v1';
// The only way of moving the token this wallet signs for: an EIP-3009 transfer authorization.
const TRANSFER_METHOD = 'eip3009';

// Both keys sign the same sentence: the peer says "this wallet is mine" and the wallet says
// "this peer is mine", so neither can be claimed by someone who holds only the other.
export const bindingStatement = (peerId, address) => [BINDING_CONTEXT, peerId, address.toLowerCase()].join('\n');

// The binding of `identity` to the wallet at `address`, given that wallet's signature of
// `bindingStatement`. This is how an owner binds a wallet whose key the node does not hold:
// they sign the statement with that wallet themselves.
export async function bindingFor(identity, address, walletSignature) {
  const statement = new TextEncoder().encode(bindingStatement(identity.peerId, address));
  const peerSignature = await crypto.subtle.sign(PEER_SIGN_ALGORITHM, identity.privateKey, statement);
  return { address, peer_signature: Buffer.from(peerSignature).toString('base64'), wallet_signature: walletSignature };
}

// The RPC server answers for another chain than the one asked about. The message leaves the
// server's URL out: it can carry an API key, and the message reaches the page and the log.
export class WrongChainError extends UswarmError {
  static code = 'wrong_chain' as const;

  constructor(chainId, network) {
    super(`The RPC server serves chain ${chainId}, not ${network}`);
  }
}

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

  // What signs for this wallet. It can sign and send transactions, and cannot reveal the key.
  get account() {
    return this.#account;
  }

  // The wallet's balance of the token at `asset`, in the token's base units. Refuses an RPC
  // server for another chain, whose answer would be a balance the wallet cannot spend here.
  async balance({ rpcUrl, network, asset }) {
    const client = createPublicClient({ transport: http(rpcUrl) });
    const chainId = await client.getChainId();
    if (chainId !== chainIdOf(network)) throw new WrongChainError(chainId, network);
    // viem's parameter types need strictNullChecks: under strict: false they ask for authorizationList.
    return client.readContract({ address: asset, abi: erc20Abi, functionName: 'balanceOf', args: [this.address] } as any);
  }

  // Native ETH balance (in wei) on `network`, used to check whether the wallet can pay gas for a withdrawal.
  async ethBalance({ rpcUrl, network }) {
    const client = createPublicClient({ transport: http(rpcUrl) });
    const chainId = await client.getChainId();
    if (chainId !== chainIdOf(network)) throw new WrongChainError(chainId, network);
    return client.getBalance({ address: this.address });
  }

  // Sends `amount` (BigInt base units) of ERC-20 `asset` to `to` on `network` and waits for confirmation.
  async withdraw({ rpcUrl, network, asset, to, amount }) {
    if (!isAddress(to)) throw new Error('Destination must be a valid 0x address');
    const value = BigInt(amount);
    if (value <= 0n) throw new Error('Withdrawal amount must be greater than zero');
    const expectedChainId = chainIdOf(network);
    const transport = http(rpcUrl);
    const pub = createPublicClient({ transport });
    const chainId = await pub.getChainId();
    if (chainId !== expectedChainId) throw new WrongChainError(chainId, network);

    const [tokenBal, gasBal] = await Promise.all([
      // viem's parameter types need strictNullChecks: under strict: false they ask for authorizationList.
      pub.readContract({ address: asset, abi: erc20Abi, functionName: 'balanceOf', args: [this.address] } as any) as Promise<bigint>,
      pub.getBalance({ address: this.address }),
    ]);
    if (tokenBal < value) throw new Error('Insufficient USDC balance in this wallet');
    if (gasBal === 0n) {
      throw new Error('This wallet needs a small amount of ETH on Base (~$0.01) to pay network gas for a withdrawal');
    }

    const chain = {
      id: expectedChainId,
      name: network,
      nativeCurrency: { name: 'Ether', symbol: 'ETH', decimals: 18 },
      rpcUrls: { default: { http: [rpcUrl] } },
    };
    const walletClient = createWalletClient({ account: this.#account, chain, transport });
    const hash = await walletClient.writeContract({
      address: asset,
      abi: erc20Abi,
      functionName: 'transfer',
      args: [to, value],
    } as any); // viem's parameter types need strictNullChecks: under strict: false they ask for authorizationList.
    const receipt = await pub.waitForTransactionReceipt({ hash });
    if (receipt.status !== 'success') throw new Error('Withdrawal transaction reverted on-chain');
    return { hash, to, amount: value.toString(), network };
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
    const message = bindingStatement(identity.peerId, this.address);
    return bindingFor(identity, this.address, await this.#account.signMessage({ message }));
  }
}

// The key in the wallet file, or null when there is no wallet yet. Whoever holds it holds the
// funds: it is read out only for the wallet itself and when the owner asks to see it.
export async function readWalletKey(path) {
  try {
    return JSON.parse(await readFile(path, 'utf8')).privateKey;
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    return null;
  }
}

// The wallet kept at `path`, or null when none has been created.
export async function loadWallet(path) {
  const privateKey = await readWalletKey(path);
  return privateKey && new Wallet(privateKey);
}

// The wallet's key lives in a file only its owner can read; losing it means losing the funds in it.
export async function loadOrCreateWallet(path) {
  const existing = await loadWallet(path);
  if (existing) return existing;
  const privateKey = generatePrivateKey();
  // `wx` fails rather than replace a key that appeared in the meantime.
  await writeFile(path, JSON.stringify({ privateKey }), { mode: OWNER_ONLY, flag: 'wx' });
  return new Wallet(privateKey);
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
