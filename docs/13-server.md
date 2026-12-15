# Run on a server

## Ubuntu, start to finish

A headless Ubuntu 22.04 or 24.04 server (x64 or arm64) needs Node.js 22.18 or newer, an engine with a model, and the node. Ubuntu's own `nodejs` package is too old, so take the official build from nodejs.org and check it against the published checksums:

```bash
sudo apt-get install -y git curl xz-utils ca-certificates
ARCH=$(dpkg --print-architecture | sed 's/amd64/x64/')
DIST=https://nodejs.org/dist/latest-v22.x
FILE=$(curl -fsSL $DIST/SHASUMS256.txt | grep -o "node-v22[^ ]*-linux-$ARCH.tar.xz")
curl -fsSLO $DIST/$FILE
curl -fsSL $DIST/SHASUMS256.txt | grep " $FILE\$" | sha256sum -c
sudo tar -xJf $FILE -C /usr/local --strip-components=1 --exclude=CHANGELOG.md --exclude=README.md --exclude=LICENSE
node --version
```

Run an engine. [Ollama](https://ollama.com/download/linux) installs as a service of its own; `ollama pull qwen2.5:0.5b` gets a model. Any other engine in [Engines and model formats](04-engines.md) works the same way.

Install the node as a service, as described below, then tell it which engine to use and which models to share:

```bash
curl -fsSLO https://raw.githubusercontent.com/bradAGI/uswarm/v3.2.0/scripts/install.sh
sudo sh install.sh
sudoedit /etc/uswarm/uswarm.env
#   SIDECAR_ENGINES="http://localhost:11434/v1"
#   SIDECAR_SHARE="qwen2.5:0.5b"
#   SIDECAR_NICKNAME="my-server"
sudo systemctl restart uswarm
uswarm status                               # engines, models, peers and credit ([The command line](05-cli.md))
curl -s http://localhost:8000/v1/models     # "owned_by": "local" are this machine's models
```

Peers reach the node over UDP. It works behind a firewall or NAT through hole punching and relays; a direct connection is faster. To allow one, open the UDP ports the log names at start (`journalctl -u uswarm | grep UDP`: one per address family after "listening for peers", and one after "in the DHT"). They are derived from the node's identity and stay the same across restarts:

```bash
sudo ufw allow <port>/udp
```

The page is reached through an SSH tunnel; see [Reaching a node on a server](#reaching-a-node-on-a-server).

## The installer

`scripts/install.sh` installs a node on Linux or macOS and sets up a service that starts it at boot and restarts it if it fails. It needs Node.js 22.18 or newer and git, and installs neither: if Node.js is missing or too old it says where to get it and stops. Distribution packages are often older than that, and adding a third-party package source for you would mean running one more script as root.

Download it, read it, then run it:

```bash
curl -fsSLO https://raw.githubusercontent.com/bradAGI/uswarm/v3.2.0/scripts/install.sh
less install.sh
sudo sh install.sh        # the whole machine; without sudo, only your own account
```

The one-line form does the same without the reading:

```bash
curl -fsSL https://raw.githubusercontent.com/bradAGI/uswarm/v3.2.0/scripts/install.sh | sudo sh
```

**What you are trusting.** Piping a script from the network into a shell runs whatever the server sends, as the user you run it as; nothing checks the script first. Beyond that, the installer fetches the release with git and installs its dependencies from the npm registry:

- A tag or branch (`--version v3.2.0`, the default, or `--ref <name>`) is whatever the repository host says it is. The installer checks that the commit it fetched is the one the host names for that tag and prints the commit id, which you can compare with the release page. That catches a mix-up, not a host that lies.
- A full commit id (`--ref <40 hex digits>`) pins the content: git checks every object against it.
- Dependencies are the versions in `package-lock.json`, each checked by npm against the hash recorded there. Their install scripts are not run.

The script never calls `sudo` itself. What it does depends on who runs it:

| | As root | As yourself |
|---|---|---|
| Files | `/opt/uswarm` | `~/.local/share/uswarm` |
| Command | `/usr/local/bin/uswarm` | `~/.local/bin/uswarm` |
| Options | `/etc/uswarm/uswarm.env` | `~/.config/uswarm/uswarm.env` |
| Data (identity, settings, ledger) | `/var/lib/sidecar` | `~/.sidecar` |
| Runs as | a new system user, `uswarm` (`sidecar` for an install moved from that name) | you |
| Service | systemd unit `uswarm.service` | systemd user unit `uswarm.service` (Linux), launchd agent `app.uswarm.node` (macOS) |
| Log | the journal | the journal (Linux), `~/Library/Logs/uswarm.log` (macOS) |

The data directory keeps the name it had before µSwarm was renamed, on new installs too. It holds the node's identity key, which is who the node is to its peers, and its credit ledger and receipts; moving it is a risk with nothing to gain, and `~/.sidecar` is also the node's own default `--data-dir`, so a node started by hand finds the same identity.

On macOS only the per-user install exists. The system unit runs the node with no new privileges, a read-only file system apart from its data directory, no access to home directories, and a private `/tmp`; for that reason a system-wide install refuses a Node.js that lives in a home directory (nvm, for instance). A systemd user unit stops when you log out unless you turn lingering on: `loginctl enable-linger $USER`. On a system without systemd, such as Alpine, everything but the service is installed: have your init system run `/usr/local/bin/uswarm` as the `uswarm` user.

```bash
systemctl status uswarm             # as yourself: systemctl --user status uswarm
journalctl -u uswarm -f             # as yourself: journalctl --user -u uswarm -f
sudoedit /etc/uswarm/uswarm.env     # then: sudo systemctl restart uswarm
```

The options file is created once and never overwritten. It sets the engines, the port, the relays and the engines' keys (`SIDECAR_ENGINE_KEYS`); every line starts commented out, and a value set there is applied at each start, over what the Settings page saved. Each variable keeps its `SIDECAR_` name, which the node and older options files use; the launcher also takes it spelled `USWARM_` (`USWARM_ENGINES`, `USWARM_PORT`, ...), and where both are set the `USWARM_` one wins.

Other options: `--prefix <dir>`, `--source <directory or tarball>` to install from a copy you already have, `--repo <url>` for a mirror, `--no-start` to write the service without starting it. Running the installer again upgrades in place and keeps your options and data.

```bash
sudo sh /opt/uswarm/install.sh --uninstall            # as yourself: sh ~/.local/share/uswarm/install.sh --uninstall
sudo sh /opt/uswarm/install.sh --uninstall --purge    # the data directory too
```

Uninstalling removes what the installer created (files, the `uswarm` command and the `sidecar` one it may have left, options, service, and the service user) and leaves the data directory, which holds your identity and credits, unless you add `--purge`.

### Moving an install from the name sidecar

Releases up to 3.2.0 installed the node under the name `sidecar`: the command `sidecar`, the unit `sidecar.service` or agent `app.sidecar.node`, `/opt/sidecar` and `/etc/sidecar/sidecar.env` (or their places in your home). Run the new installer the same way you ran the old one, and it moves that install:

1. It installs the new files first, so a failed download or `npm ci` leaves the old node running.
2. It stops and disables the `sidecar` service, so two nodes never use one data directory.
3. It moves the options file to `/etc/uswarm/uswarm.env` (or `~/.config/uswarm/uswarm.env`) unchanged. If one is already there, the old file is left where it is.
4. It removes what the old install's manifest lists (its command, unit or agent, and `/opt/sidecar`), as the old `--uninstall` would, but keeps the data directory and the `sidecar` account.
5. It writes `sidecar` as a small command that runs `uswarm` and notes on stderr that the name changed, so scripts that call `sidecar status` keep working.
6. It starts `uswarm.service` (or loads `app.uswarm.node`), which runs the same node, with the same identity and credit.

A machine-wide install keeps running as the `sidecar` account, which owns `/var/lib/sidecar`: nothing changes owner, and no `uswarm` account is made. The installer finds an install made with `--prefix` through the prefix its `sidecar` command names. If it finds an old command or unit but not the old manifest, it stops before changing anything: remove the old install with its own `install.sh --uninstall`, which keeps the data, then run the installer again.

## Reaching a node on a server

The page and the API listen on `127.0.0.1` only and have no authentication: anyone who can reach the port can chat through your node and change its settings. The installer keeps it that way. From your own machine, forward the port over SSH and open http://localhost:8000 there:

```bash
ssh -L 8000:localhost:8000 you@server
```

Never put the port on a public interface or behind a plain reverse proxy. `--host 0.0.0.0` exists for containers. With it, a request from any other machine, the container runtime's own gateway included, must carry the node's control token: the node makes one at start, keeps it in `control-token` in the data directory and prints `open http://<this machine>:<port>/?token=…` to its log (`docker compose logs`). Opening that address once signs a browser in; a program sends the token as `Authorization: Bearer <token>`. The token opens the wallet, so treat it like the wallet's key. Peers do not use this port: they reach the node over iroh.

## Logs

The node logs to stderr: the journal under systemd, `docker compose logs` in a container. `--log-format json` (an option of `uswarm start`, added to the options file or to compose's `command`) writes one JSON object per line, with `time`, `level`, `scope`, `msg`, `request_id` for a line about an HTTP request, and `err` for an error; `--log-level warn` leaves out the routine lines, and `debug` adds one per HTTP request. Every HTTP answer carries its request id in `x-request-id` (a client's own, when it sends a sane one, else a new UUID), and an error's body names it as `request_id`, so a failure a client reports can be found in the log. No log line holds a key, a token's use, the text the content check judged, or a URL that can carry a key; the control token itself is printed once at start, as above.

## Health checks

`GET /healthz` answers 200 `{"status":"ok"}` whenever the node's process answers: point a liveness check at it. `GET /readyz` answers 200 when the node is ready to serve (it has joined the swarm, alone if every way of finding peers is off, and at least one engine it lists answers; a node that lists no engine is ready, since it serves through peers), and otherwise 503 with a `not_ready` problem whose `checks` say what is not: point a readiness check or a load balancer at it. Both answer without the control token, even from another machine, because they say nothing but ok, not ready and counts (no engine address, peer or setting); from this machine the request must still be addressed to `localhost` or `127.0.0.1`. The container image's `HEALTHCHECK` calls `/healthz` with Node itself (`node -e "fetch(...)"`), since the image has no curl.

`GET /metrics` answers the node's metrics in Prometheus text format for Prometheus or an OpenTelemetry collector: request durations as OpenTelemetry's `http.server.request.duration`, requests, tokens and credit (in base units) by role, peers connected, models shared, engines answering and readiness ([every metric](06-api.md#metrics)). Unlike the health checks it is guarded like `/api/*`: from another machine it needs the control token.

## Letting others use your node

To let friends use your node from elsewhere, give each one an API key instead of opening the port above. Start the node with `--api-listen 127.0.0.1:8090` (or set it in Settings, API keys), make a key in the page or with `curl http://localhost:8000/api/keys -H "Content-Type: application/json" -d '{"name":"alice"}'`, and send the key privately. That listener serves the inference API alone, to requests carrying a key, within each key's limits; never the page, its settings or the wallet ([API keys](06-api.md#api-keys)).

It does not encrypt, and every request carries its key, so put TLS in front of it and leave it on `127.0.0.1`:

```bash
caddy reverse-proxy --from api.example.com --to 127.0.0.1:8090   # a reverse proxy that gets its own certificate
cloudflared tunnel --url http://127.0.0.1:8090                     # or a tunnel, which opens no port at all
```

Clients then use `https://api.example.com/v1` (or the tunnel's address) with their key. Use `0.0.0.0:8090` only when something else on the machine terminates TLS for it.

## Windows

There is no installer script for Windows; none has been tested. Install [Node.js](https://nodejs.org) 22.18 or newer and git, then in PowerShell:

```powershell
git clone https://github.com/bradAGI/uswarm.git
cd uswarm
npm ci --omit=dev
node src/server/cli.ts
```

To have it start when you sign in, create a task in Task Scheduler that runs that last command in that folder. The desktop app's installer (`npm run dist`) is the other way.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Content check and model licenses](12-safety-and-licenses.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Running a µSwarm node](14-operators.md) →
