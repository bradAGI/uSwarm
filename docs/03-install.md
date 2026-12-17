# Install

µSwarm runs on macOS (Apple Silicon), Linux (x64, arm64) and Windows (x64, arm64). Intel Macs are
not supported: the transport, [iroh](https://www.iroh.computer), ships no `x86_64` macOS build.

Identifiers are spelled `uswarm`: the `~/.uswarm` data directory, the `USWARM_*` environment
variables, the Docker volume `uswarm-data`. File and app names are spelled `uSwarm` (`uSwarm.app`,
`uSwarm-<version>-...`). Data, settings and installs of releases made under the earlier name are
moved to these names the first time the new version runs ([CHANGELOG](../CHANGELOG.md)).

## Desktop app (recommended)

Download the file for your platform from
[GitHub Releases](https://github.com/bradAGI/uswarm/releases). `SHA256SUMS.txt` beside the files
checks a download: `sha256sum -c SHA256SUMS.txt --ignore-missing`. The Windows installer, the
`.dmg` and the `.pkg` show the license and terms of use first.

| Platform | File | Installs to |
|---|---|---|
| Windows (x64, arm64) | `uSwarm-<version>-win-<arch>.exe` (installer) or `.zip` (portable) | Your user folder, or Program Files for every user |
| macOS (Apple Silicon) | `uSwarm-<version>-mac-arm64.dmg`, `.pkg` or `.zip` | `/Applications` |
| Linux (x64, arm64) | `.deb`, `.rpm`, `.AppImage` or `.tar.gz` | `/opt/uSwarm` for the packages; anywhere for the others |

Releases are unsigned unless the project has added signing certificates (the Mac app is ad-hoc
signed), so Windows and macOS warn on first launch.

**Windows.** Run the `.exe`. If SmartScreen says *Windows protected your PC*, choose **More info →
Run anyway**. **Only for me** installs into your user folder; **Anyone who uses this computer**
installs into Program Files and asks for administrator approval. The installer adds a desktop
shortcut and a Start Menu entry. The portable `.zip` installs nothing: unpack it and run
`uSwarm.exe`. Uninstall from Settings → Apps → Installed apps → **µSwarm**.

**macOS.** Drag **uSwarm** from the `.dmg` onto **Applications**, or run the `.pkg`. The first launch
is blocked ("Apple cannot check it" or "is damaged"). Control-click **uSwarm** in Applications and
choose **Open**, or choose **Open Anyway** in System Settings → Privacy & Security, or run
`xattr -dr com.apple.quarantine /Applications/uSwarm.app`. Uninstall by quitting µSwarm and moving
the app to the Bin.

**Linux.** `sudo apt install ./uSwarm-<version>-linux-<arch>.deb`, or
`sudo dnf install ./uSwarm-<version>-linux-<arch>.rpm`, or `chmod +x` the AppImage and run it, or
unpack the `.tar.gz` and run `uswarm-desktop`. The packages add the `uswarm-desktop` command
(named so it never shadows a headless node's `uswarm`) and the `uswarm://` link
handler. Uninstall with `sudo apt remove uswarm` or `sudo dnf remove uswarm`.

### Data folder

The app keeps the node's identity key, settings, credit ledger and receipts in its data
folder, never in the install folder. Uninstalling never removes it; delete it yourself to start
over. The files in it are listed in [Settings](16-settings.md).

| Platform | Data folder |
|---|---|
| Windows | `%APPDATA%\uswarm` |
| macOS | `~/Library/Application Support/uswarm` |
| Linux | `~/.config/uswarm` |

An app upgraded from a version made under the earlier name moves that version's data folder,
which sat beside this one under the old name, to this one the first time it starts, unless this
folder already holds an identity. A headless node keeps its data in `~/.uswarm`, or
`/var/lib/uswarm` for a system-wide server install, and moves the earlier name's directory there
the same way ([Upgrading a server](12-server.md#moving-an-install-from-the-earlier-name)).

## From source

Node.js 22.18 or newer runs the `.ts` files directly; there is no build step.

```bash
git clone https://github.com/bradAGI/uswarm.git
cd uswarm
npm ci
npm run desktop                                   # the desktop app, on http://127.0.0.1:47600
npm start -- --engine http://localhost:8080/v1    # a headless node, on http://127.0.0.1:8000
```

The `uswarm` commands are in [The command line](05-cli.md).

## Docker

```bash
docker compose up -d --build                      # the page and API on http://localhost:8001
```

- The port is published on loopback only; set another with `PORT=8002 docker compose up -d`.
- Open the `/?token=…` address from `docker compose logs` once: requests through Docker's gateway
  need the control token ([Authentication](06-api.md#authentication)).
- The identity, settings and ledger live in the `uswarm-data` volume. Keep it. A compose project
  started before the rename kept them in a volume of the earlier name: copy it into the new one
  before the first start, as [Docker](12-server.md#docker-volume) shows.
- The container is read-only, with every capability dropped.
- Reach an engine on the host at `http://host.docker.internal:<port>/v1`. Pass options such as
  `--engine` and `--share` in `command` in `docker-compose.yml`.
- To lend NVIDIA or AMD GPUs to GPU Pools from Docker, use `docker-compose.gpu.yml` ([GPU Pool helpers in Docker](12-server.md#gpu-pool-helpers-in-docker)).

## Server

`scripts/install.sh` installs a headless node on Linux or macOS as the `uswarm` command and service
([Run on a server](12-server.md)). Until the next release is tagged, its default is v3.2.0, which
installs under the earlier name; `--ref main` installs the current code as `uswarm`.

## First engine and model

The welcome screen explains who can read your chat. Download the suggested model there or continue without downloading to connect an existing engine. Review automatic sharing and file downloads separately.

After setup the chat lists three steps: **Connect an engine** (or **Download a model** when the
managed llama-server is installed), **Choose what to share** and **Meet peers**.

1. **An engine.** Settings → Engines lists engines found running on this machine, installs a managed
   llama-server, and takes any OpenAI-compatible URL with an optional key
   ([Engines](04-engines.md)). A device with no model at all is offered a starter: the Models view
   starts Ollama if it is installed and pulls a small model under a permissive license.
2. **A model.** **Get Models** searches connected peers and Hugging Face, filtered by source
   and format. A download comes from peers over encrypted iroh QUIC or from Hugging Face over
   HTTPS, and is saved to `models_dir` (`<data folder>/models` by default); it can be paused and
   resumed. A gated repository needs its terms accepted on Hugging Face and a token in Settings →
   General (`hf_token`, or `USWARM_HF_TOKEN`). What is checked on the way is in
   [Safety and licenses](11-safety-and-licenses.md).
3. **Sharing.** Every model starts private. Tick **Sharing** on its row to offer it to peers
   ([How it works](01-how-it-works.md#sharing-and-credit)).

## Background and tray

Closing the window keeps the node running in the menu bar (macOS) or tray (Windows, Linux). The tray
menu shows the peer count, the requests being served and the downloads under way, and the sharing
status, and offers **Open µSwarm**, **Open Chat**, **Open Settings**, **Copy my peer ID**, **Pause
sharing** (or **Share now**, **Resume sharing**, **Follow the sharing rules again**), **Check for
updates** and **Quit**. Linux desktops without a tray have the same items under the **Node** menu. On
Windows and Linux a **Help** menu has the documentation, **Keyboard shortcuts** and **About µSwarm**
with the version.

Settings → General → Desktop app → **Notifications** (`desktop_notifications`, off by default) shows a
notification when a peer connects for the first time this session, a download finishes, serving peers
stops for the content check, or you join a group or someone joins one of yours. Events close together are told as
one, and each kind at most once a minute.

Settings → Sharing & seeding holds two rules:

- **Only while I am away:** serve peers only after `idle_minutes` (10 by default) without keyboard or
  mouse input, or while the screen is locked.
- **Only on AC power:** never serve peers on battery.

While sharing is paused or held by a rule, requests under way finish, new peer requests are refused
as busy so the asker moves on, and your own chats are unaffected. Settings → General has **Start at
login**, which opens µSwarm in the menu bar or tray without a window.

## Updates

**Check and download updates automatically** (Settings → General, `auto_update`) is off by default,
until release builds are signed. When it is on, an installed app checks GitHub Releases at launch
and every four hours; **Check for updates** in the tray checks at once either way.

- **Windows x64 and the Linux AppImage:** electron-updater downloads the update in the background and installs it
  on quit or **Restart to update**.
- **macOS:** the app checks the download's SHA-512 against `latest-mac.yml`, then replaces itself on
  restart.
- **Windows arm64:** install new releases by hand; the published update feed is the x64 build's.
- **Portable `.zip`, `.tar.gz`, from source, Docker:** update by hand (`git pull`, a rebuilt image).

Building installers and releases is in [Development](20-development.md#releases-and-installers).

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Glossary](02-glossary.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Engines and model formats](04-engines.md) →
