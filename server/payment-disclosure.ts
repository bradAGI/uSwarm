// What an owner accepts before the node takes or makes a payment. The page shows these
// statements as they stand here, and the node stores which version was accepted and when.
// Change a statement and the version with it: an owner who accepted the old text is then
// asked again before payments can be switched on.
export interface PaymentDisclosure {
  readonly version: string;
  readonly statements: readonly string[];
}

export const PAYMENT_DISCLOSURE: PaymentDisclosure = Object.freeze({
  version: '2026-12-02.3',
  statements: Object.freeze([
    'Sidecar is software you run. The project holds no funds and no keys, moves no money, takes no fee, and gives no legal, tax or financial advice. Payments go straight from one user\'s wallet to another\'s.',
    'Payments are final. A transfer on the chain cannot be reversed, disputed or charged back, by you or by anyone else.',
    'Credit is not money and has no cash value. It is a tab between two peers, counted in credits and settled in service. A payment buys credits with the peer you pay, one for each 0.01 of the token (0.01 USDC buys one credit), to spend on that peer\'s service alone. Credit is never paid back: it cannot be cashed out, refunded or moved to another peer.',
    'You are responsible for the taxes on what you earn, and for reporting it where you live. The payment records can be exported for that.',
    'You are responsible for not transacting with sanctioned persons or places. The built-in address list is a narrow, dated check and does not make you compliant by itself.',
    'You are responsible for having the right to sell the models you sell. A model is offered for money only when its license is known to allow paid serving; that table can be wrong or out of date.',
    'You are responsible for following the law where you are, including any rules on selling services or handling digital assets.',
    'The wallet is a hot wallet on this machine, for small amounts. Whoever can read the data directory can spend it, and losing the data directory loses the funds.',
  ]),
});
