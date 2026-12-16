# Run on a server

This page covers a headless node on Linux or macOS run as a service. The desktop app and Docker are in [Getting started](03-install.md); every environment variable and port is in [Reference](18-reference.md#environment-variables).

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

Run an engine. [Ollama](https://ollama.com/download/linux) installs as a service of its own; `ollama pull qwen2.5:0.5b` gets a model. Any engine in [Engines and model formats](04-engines.md) works the same way.

Install the node as a service, then tell it which engine to use and which models to share:

```bash
curl -fsSLO https://raw.githubusercontent.com/bradAGI/uswarm/main/scripts/install.sh
sudo sh install.sh --ref main
sudoedit /etc/uswarm/uswarm.env
#   USWARM_ENGINES="http://localhost:11434/v1"
#   USWARM_SHARE="qwen2.5:0.5b"
#   USWARM_NICKNAME="my-server"
sudo systemctl restart uswarm
uswarm status                               # engines, models, peers and credit
curl -s http://localhost:8000/v1/models     # "owned_by": "local" are this machine's models
```

`--ref main` matters for now. Without `--version` or `--ref` the installer fetches its default release, v3.2.0, which is the code from before the rename. Installed by this script it runs under the `uswarm` names below, but it is the old node. Once the next release is tagged, the default will match this page.

Peers reach the node over UDP. Behind a firewall or NAT it still connects, through hole punching and relays, but a direct connection is faster. To allow one, open the UDP ports the log names at start (`journalctl -u uswarm | grep UDP`). They are derived from the node's identity and stay the same across restarts ([Ports](18-reference.md#ports)):

```bash
sudo ufw allow <port>/udp
```

If something does not work, run `uswarm doctor` first ([The command line](05-cli.md#doctor)).

## The installer

`scripts/install.sh` installs a node on Linux or macOS and a service that starts it at boot and restarts it if it fails. It needs Node.js 22.18 or newer, and git unless you install from a local copy with `--source`. It installs neither: if Node.js is missing or too old, it says where to get it and stops.

Download it, read it, then run it:

```bash
curl -fsSLO https://raw.githubusercontent.com/bradAGI/uswarm/main/scripts/install.sh
less install.sh
sudo sh install.sh --ref main     # the whole machine; without sudo, only your own account
```

A tag or branch is whatever the repository host says it is. To pin the content, pass a full commit id (`--ref <40 hex digits>`): git checks every object against it. Dependencies are the versions in `package-lock.json`, each checked by npm against its recorded hash, and their install scripts are not run (`npm ci --ignore-scripts`).

The script never calls `sudo` itself. What it does depends on who runs it:

| | As root | As yourself |
|---|---|---|
| Files | `/opt/uswarm` | `~/.local/share/uswarm` |
| Command | `/usr/local/bin/uswarm` | `~/.local/bin/uswarm` |
| Options | `/etc/uswarm/uswarm.env` | `${XDG_CONFIG_HOME:-~/.config}/uswarm/uswarm.env` |
| Data (identity, settings, ledger) | `/var/lib/uswarm` | `~/.uswarm` |
| Runs as | a new system user, `uswarm` | you |
| Service | systemd unit `uswarm.service` | systemd user unit `uswarm.service` (Linux), launchd agent `app.uswarm.node` (macOS) |
| Log | the journal | the journal (Linux), `~/Library/Logs/uswarm.log` (macOS) |

The data directory holds the identity key and the credit ledger; keep it when you upgrade or reinstall. `~/.uswarm` is also the default `--data-dir` of a node started by hand.

On macOS only the per-user install exists. The system unit runs the node with no new privileges, a read-only file system apart from its data directory, no access to home directories, and a private `/tmp`. For that reason a system-wide install refuses a Node.js that lives in a home directory (nvm, for instance). A systemd user unit stops when you log out unless lingering is on: `loginctl enable-linger $USER`. On a system without systemd, such as Alpine, everything but the service is installed, and the installer prints the command for your init system to run.

```bash
systemctl status uswarm             # as yourself: systemctl --user status uswarm
journalctl -u uswarm -f             # as yourself: journalctl --user -u uswarm -f
sudoedit /etc/uswarm/uswarm.env     # then: sudo systemctl restart uswarm
```

The options file is created once and never overwritten. Every line starts commented out, and a value set there is applied at each start, over what the Settings page saved. The variables it takes are listed in [Reference](18-reference.md#environment-variables).

Other options: `--prefix <dir>`, `--source <directory or tarball>` to install from a copy you already have, `--repo <url>` for a mirror, and `--no-start` to write the service without starting it. Running the installer again upgrades in place and keeps your options and data.

```bash
sudo sh /opt/uswarm/install.sh --uninstall            # as yourself: sh ~/.local/share/uswarm/install.sh --uninstall
sudo sh /opt/uswarm/install.sh --uninstall --purge    # the data directory too
```

Uninstalling removes what the installer created: files, the `uswarm` command, options, service and service user. It leaves the data directory unless you add `--purge`.

### Moving an install from the earlier name

Releases up to 3.2.0 installed the node under the earlier name, with its own command, service, prefix, options file, account and data directory. Run the new installer the same way you ran the old one. It installs the new files first, stops the old service, moves the options file unchanged, and removes the old files and the old command. Then it moves the data directory to `/var/lib/uswarm` or `~/.uswarm` by one rename, so the node keeps its identity and credit, and for a machine-wide install gives it to the `uswarm` account and removes the old account the old installer made. An install the installer of the in-between releases made (named `uswarm`, but still on the old data directory and account, with a command of the old name that runs `uswarm`) is moved the same way. A data directory already at the new path is left as it is, and the old one beside it. If the installer finds an old install without its manifest, it stops before changing anything: remove the old install with its own `install.sh --uninstall`, which keeps the data, then run the installer again. The old names are listed in the CHANGELOG's Upgrading notes.

Options in the options file still spelled with the earlier name's prefix work for this release, each read as its `USWARM_<NAME>`, which wins where both are set; the launcher names them on stderr at every start. Rename them: the old spelling stops working in the next release.

## Docker volume

`docker-compose.yml` keeps the node's data in the volume `uswarm-data` (Compose names it `<project>_uswarm-data`). A project started before the rename kept it in a volume of the earlier name: copy that volume into the new one once, before the first `docker compose up`, or the node starts with a new identity and an empty ledger. The CHANGELOG's Upgrading notes give the two commands.

### GPU Pool helpers in Docker

`docker-compose.yml` is locked down as a read-only CPU/API node. To lend an NVIDIA or AMD GPU from Docker with host networking for direct tensor lanes, use `docker-compose.gpu.yml` (defaults to `--lend-gpu friends`; set `USWARM_LEND_GPU=public` to also serve the public swarm):

```bash
docker compose -f docker-compose.gpu.yml up -d --build uswarm-nvidia   # NVIDIA CUDA
docker compose -f docker-compose.gpu.yml up -d --build uswarm-amd      # AMD ROCm (/dev/kfd, /dev/dri)
```

For high-speed single-node serving on AMD RDNA 3 / RDNA 4 / Strix Halo GPUs (100–180 tok/s with `.rad` models and native multi-GPU TP), `docker-compose.gpu.yml` also includes a `radiance` service (`stilldeadcode/radiance:2.9.0`, auto-detected on `http://127.0.0.1:8001/v1`):

```bash
RADIANCE_MODELS=/path/to/rad RADIANCE_CONFIG=/path/to/radiance.yaml \
  docker compose -f docker-compose.gpu.yml up -d radiance uswarm-amd
```

## Reaching a node on a server

The page and the API listen on `127.0.0.1` only. Anyone who can reach that port can chat through your node and change its settings, so the installer keeps it there. From your own machine, forward the port over SSH and open http://localhost:8000:

```bash
ssh -L 8000:localhost:8000 you@server
```

Never put the port on a public interface or behind a plain reverse proxy. `--host 0.0.0.0` exists for containers. With it, every request from another machine must carry the control token, which the node writes to `control-token` in the data directory and prints to its log at start. The token opens everything on the node, so keep it secret. The CLI's client commands send it from `USWARM_CONTROL_TOKEN`. How the token is sent and checked is in [Authentication](06-api.md#authentication). Peers never use this port: they reach the node over iroh.

## Logs

The node logs to stderr: the journal under systemd, `docker compose logs` in a container. Two options of `uswarm start` change it:

- `--log-format json` writes one JSON object per line, with `time`, `level`, `scope`, `msg`, `request_id` for a line about an HTTP request, and `err` for an error.
- `--log-level warn` leaves out routine lines; `debug` adds one line per HTTP request.

The options file cannot pass these. Under systemd, add them to the unit with `sudo systemctl edit uswarm`:

```ini
[Service]
ExecStart=
ExecStart=/usr/local/bin/uswarm --log-format json
```

Every HTTP answer carries its request id in `x-request-id`, and an error's body names it as `request_id`, so a failure a client reports can be found in the log. No log line holds a key, the text the content check judged, or a URL that can carry a key. The control token is printed once, at start.

## Health checks

| Route | Answers | Needs the control token |
|---|---|---|
| `GET /healthz` | 200 `{"status":"ok"}` whenever the process answers. Use it for liveness. | No |
| `GET /readyz` | 200 when the node has joined the network (alone, if every way of finding peers is off) and at least one engine it lists answers. A node with no engine is ready, since it serves through peers. Otherwise 503 with a `not_ready` problem whose `checks` say what is missing. Use it for readiness or a load balancer. | No |
| `GET /metrics` | Prometheus text: request durations, requests, tokens and credit in base units, peers, shared models, engines and readiness ([every metric](06-api.md#metrics)). | From another machine, yes |

The health checks name no engine, peer or setting, which is why they need no token. From this machine a request must still be addressed to `localhost` or `127.0.0.1`. The container image's `HEALTHCHECK` calls `/healthz` with Node itself, since the image has no curl.

## Letting others use your node

To let others use your node from elsewhere, give each one an API key instead of opening the port above. Set a second listener with `--api-listen 127.0.0.1:8090` (or Settings → API), make a key with `uswarm keys create <name>` or in the page, and send it privately. That listener serves only the inference API, only to requests that carry a key, and within each key's limits; never the page or its settings ([API keys](06-api.md#api-keys)).

It does not encrypt, and every request carries its key, so keep it on `127.0.0.1` and put TLS in front of it:

```bash
caddy reverse-proxy --from api.example.com --to 127.0.0.1:8090   # a reverse proxy that gets its own certificate
cloudflared tunnel --url http://127.0.0.1:8090                     # or a tunnel, which opens no port at all
```

Clients then use `https://api.example.com/v1` (or the tunnel's address) with their key. Use `0.0.0.0:8090` only when something else on the machine terminates TLS for it.

## Windows

There is no installer script for Windows. Install [Node.js](https://nodejs.org) 22.18 or newer and git, then in PowerShell:

```powershell
git clone https://github.com/bradAGI/uswarm.git
cd uswarm
npm ci --omit=dev
node src/server/cli.ts
```

The data directory is `%USERPROFILE%\.uswarm` (the directory of the earlier name is moved there the first time the node starts without `--data-dir`). To start the node when you sign in, create a Task Scheduler task that runs the last command in that folder. The desktop app is the other way ([Getting started](03-install.md)).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Content check and model licenses](11-safety-and-licenses.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Running a µSwarm node](13-operators.md) →
