# Security policy

Report a vulnerability privately through [GitHub's private reporting](https://github.com/bradAGI/uswarm/security/advisories/new), not in a public issue. Say what an attacker can do, against which version, and how to reproduce it. You will get an answer within a week.

**Supported versions:** only the newest release, and `main`, are fixed.

## What counts

µSwarm talks to strangers and can hold money, so these matter most:

- A peer that makes your node run code, read files, reach its local API or page, or spend from its wallet
- A peer that gets served without being billed, or bills you for what it did not serve, past what [the economy page](docs/10-economy.md) says a peer can get away with
- A forged receipt, roster or signed message accepted as genuine
- A payment credited twice, or any payment made or accepted without the payment disclosure accepted
- A way past the content check that reaches an engine with text the check should have read
- A web page that drives the local API from a browser (the API refuses requests from other origins)
- Reaching the control listener from another machine without the control token, or with a forged `Host`, `Origin` or forwarded-for header
- A request on the keyed listener that exceeds its key's limits or reaches a route other than inference and `/v1/models`
- A crafted model file or card that makes the node read outside the folders `engine_paths` maps
- A way into a Cluster helper's `rpc-server` without the pairing token

Known limits are not vulnerabilities; the [Operator's guide](docs/14-operators.md) lists them. For example, a peer reads the prompts it answers, the local API has no authentication on `127.0.0.1`, and the Cluster tunnel does not encrypt.
