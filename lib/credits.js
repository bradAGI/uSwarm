const BASELINE_SIZE_BYTES = 1e9;

export const creditsPerToken = sizeBytes =>
  Math.max(1, Math.round((sizeBytes || 0) / BASELINE_SIZE_BYTES));

export const weightTokens = (tokens, sizeBytes) => tokens * creditsPerToken(sizeBytes);

// A provider reports its own token usage, so never credit more than was asked for.
export const billableTokens = (reported, requestedMax) =>
  Number.isInteger(reported) && reported > 0 ? Math.min(reported, requestedMax) : 0;
