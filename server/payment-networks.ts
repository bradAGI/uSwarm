// The networks the page offers for payments, each with its stablecoin.
//
// Sources, read on 2026-11-19:
//  - Chain ids (the reference of the CAIP-2 id `eip155:<chain id>`): Base's own documentation,
//    https://docs.base.org/base-chain/quickstart/connecting-to-base (Base Mainnet 8453, Base Sepolia 84532).
//  - USDC contract addresses: Circle, the issuer, https://developers.circle.com/stablecoins/usdc-contract-addresses
//  - `name` and `version` are the token's EIP-712 domain, which a transfer authorization is signed
//    against. They are the ones the x402 reference implementation ships for these two contracts
//    (`DEFAULT_ASSETS` in @x402/evm); the testnet token really is named differently.
export const BASE = 'eip155:8453';
export const BASE_SEPOLIA = 'eip155:84532';

export const PAYMENT_NETWORKS = {
  [BASE]: {
    name: 'Base',
    rpcUrl: 'https://mainnet.base.org',
    // x402.org/facilitator is testnet-only (Base Sepolia); on Base Mainnet default to self-settle over Base RPC
    // unless the owner configures a mainnet x402 facilitator URL in Advanced.
    facilitatorUrl: null,
    asset: { address: '0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913', name: 'USD Coin', version: '2', decimals: 6 },
  },
  [BASE_SEPOLIA]: {
    name: 'Base Sepolia (test network, no real value)',
    rpcUrl: 'https://sepolia.base.org',
    facilitatorUrl: 'https://x402.org/facilitator',
    asset: { address: '0x036CbD53842c5426634e7929541eC2318f3dCF7e', name: 'USDC', version: '2', decimals: 6 },
  },
};
