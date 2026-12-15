# Security policy

Report a vulnerability privately through [GitHub's private reporting](https://github.com/bradAGI/uswarm/security/advisories/new), not in a public issue. Say what an attacker can do, against which version, and how to reproduce it. You will get an answer within a week.

Only the newest release is fixed.

## What counts

µSwarm talks to strangers and can hold money, so these matter most:

- A peer that makes your node run code, read files, reach its local API or page, or spend from its wallet
- A peer that gets served without being billed, or bills you for what it did not serve, past what [the economy page](docs/09-economy.md) says a peer can get away with
- A forged receipt, roster or signed message accepted as genuine
- A way past the content check that reaches an engine with text the check should have read
- A web page that drives the local API from a browser (the API refuses requests from other origins)
- A way into a cluster helper's `rpc-server` without the pairing token

Known limits are not vulnerabilities: they are listed in the [Operator's guide](docs/06-operators.md) and the docs. For example, a peer reads the prompts it answers, the local API has no authentication on `127.0.0.1`, and the cluster tunnel does not encrypt.
