// Trust scopes a chat or inference request may enforce: limits which engines and peers may ever
// answer it, including GPU Pool helpers, LAN engines and failover candidates (never widened).
export const TRUST_SCOPES = ['local', 'own', 'groups', 'public'] as const;
export type TrustScope = (typeof TRUST_SCOPES)[number];

export const trustRank = (scope: TrustScope | null | undefined): number =>
  (scope === 'local' ? 0 : scope === 'own' ? 1 : scope === 'groups' ? 2 : 3);

export const trustAllows = (limit: TrustScope | null | undefined, tier: TrustScope): boolean =>
  !limit || trustRank(tier) <= trustRank(limit);
