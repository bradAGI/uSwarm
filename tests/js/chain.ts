// A real EVM chain in this process (Hardhat's node, served over JSON-RPC on a free port) and
// a USDC-like token compiled from tests/fixtures/UsdcLikeToken.sol, so payment tests settle
// on chain without a testnet, funds or the network.
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';

import { createHardhatRuntimeEnvironment } from 'hardhat/hre';
import solc from 'solc';
import { createPublicClient, createWalletClient, http, parseEther, toHex } from 'viem';
import { hardhat } from 'viem/chains';

import { ROOT } from './helpers.ts';

const TOKEN_FILE = 'UsdcLikeToken.sol';
const TOKEN_CONTRACT = 'UsdcLikeToken';
const GAS_MONEY = parseEther('1');

async function compileToken() {
  const input = {
    language: 'Solidity',
    sources: { [TOKEN_FILE]: { content: await readFile(join(ROOT, 'tests/fixtures', TOKEN_FILE), 'utf8') } },
    settings: { outputSelection: { '*': { '*': ['abi', 'evm.bytecode.object'] } } },
  };
  const output = JSON.parse(solc.compile(JSON.stringify(input)));
  const errors = (output.errors ?? []).filter(error => error.severity === 'error');
  if (errors.length) throw new Error(errors.map(error => error.formattedMessage).join('\n'));
  const { abi, evm } = output.contracts[TOKEN_FILE][TOKEN_CONTRACT];
  return { abi, bytecode: `0x${evm.bytecode.object}` };
}

// Resolves to the chain's RPC URL and CAIP-2 network id, with what a test needs to set the scene.
export async function startChain() {
  const hre = await createHardhatRuntimeEnvironment({});
  const server = await hre.network.createServer('default', '127.0.0.1', 0);
  const { address, port } = await server.listen();
  const rpcUrl = `http://${address}:${port}`;
  const transport = http(rpcUrl);
  const reader = createPublicClient({ chain: hardhat, transport });
  // One of the node's own unlocked accounts pays for deployments and mints.
  const [deployer] = await reader.request({ method: 'eth_accounts' } as any) as any;
  const writer = createWalletClient({ account: deployer, chain: hardhat, transport });
  const token = await compileToken();
  const mined = hash => reader.waitForTransactionReceipt({ hash });

  return {
    rpcUrl,
    network: `eip155:${await reader.getChainId()}`,
    reader,
    close: () => server.close(),
    async deployToken() {
      const { contractAddress } = await mined(await writer.deployContract(token as any));
      return contractAddress;
    },
    async mint(asset, to, value) {
      await mined(await writer.writeContract({ address: asset, abi: token.abi, functionName: 'mint', args: [to, value] } as any));
    },
    // Gives an account the native coin it needs to pay gas.
    fundGas: account => reader.request({ method: 'hardhat_setBalance', params: [account, toHex(GAS_MONEY)] }),
    balanceOf: (asset, account) => reader.readContract({ address: asset, abi: token.abi, functionName: 'balanceOf', args: [account] } as any),
  };
}
