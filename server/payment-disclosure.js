// What an owner accepts before the node takes or makes a payment. The page shows these
// statements as they stand here, and the node stores which version was accepted and when.
// Change a statement and the version with it: an owner who accepted the old text is then
// asked again before payments can be switched on.
export const PAYMENT_DISCLOSURE = Object.freeze({
  version: '2026-11-19',
  statements: Object.freeze([
    'Sidecar is software you run. The project holds no funds and no keys, moves no money, takes no fee, and gives no legal, tax or financial advice. Payments go straight from one user\'s wallet to another\'s.',
    'Payments are final. A transfer on the chain cannot be reversed, disputed or charged back, by you or by anyone else.',
    'You are responsible for the taxes on what you earn, and for reporting it where you live. The payment records can be exported for that.',
    'You are responsible for not transacting with sanctioned persons or places. The built-in address list is a narrow, dated check and does not make you compliant by itself.',
    'You are responsible for having the right to sell the models you sell. A model is offered for money only when its license is known to allow paid serving; that table can be wrong or out of date.',
    'You are responsible for following the law where you are, including any rules on selling services or handling digital assets.',
    'The wallet is a hot wallet on this machine, for small amounts. Whoever can read the data directory can spend it, and losing the data directory loses the funds.',
  ]),
});
