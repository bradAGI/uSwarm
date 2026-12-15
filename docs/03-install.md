# Getting Started

µSwarm runs on **macOS (Apple Silicon)**, **Linux (x64 / arm64)**, and **Windows (x64 / arm64)**.

> [!NOTE]
> Intel Macs are not supported because the underlying transport ([iroh](https://www.iroh.computer)) ships no `x86_64` macOS binary. Running from source requires **Node.js 22.18+**.

---

## 1. Install µSwarm

### Desktop App (Recommended)

Download the installer for your platform from [GitHub Releases](https://github.com/bradAGI/uswarm/releases). Every installer shows the license and the terms of use first; continuing means you accept them. `SHA256SUMS.txt` beside the files lets you check a download (`sha256sum -c SHA256SUMS.txt --ignore-missing`).

| Platform | File | Installs to |
|---|---|---|
| **Windows** (x64, arm64) | `uSwarm-<version>-win-<arch>.exe` (installer) or `uSwarm-<version>-win-<arch>.zip` (portable, nothing installed) | Your user folder, or Program Files for every user |
| **macOS** (Apple Silicon) | `uSwarm-<version>-mac-arm64.dmg` (drag to Applications) or `uSwarm-<version>-mac-arm64.pkg` (installer) | `/Applications` |
| **Linux** (x64, arm64) | `.deb` (Debian, Ubuntu), `.rpm` (Fedora, openSUSE), `.AppImage` (any distribution, updates itself) or `.tar.gz` | `/opt/uSwarm` for the packages; anywhere for the others |

Releases are not signed with a publisher's certificate unless the project has added one (the Mac app is ad-hoc signed), so Windows and macOS warn on first launch. The steps below get past that once.

#### Windows

1. Run the `.exe`. If SmartScreen says *Windows protected your PC*, choose **More info → Run anyway**.
2. Accept the license and terms.
3. Choose who it is for: **Only for me** installs into your user folder and needs no administrator rights; **Anyone who uses this computer** installs into Program Files for every account, and Windows asks for an administrator's approval (UAC).
4. Choose the folder, or keep the one offered. The installer adds a desktop shortcut and a Start Menu entry named µSwarm, and can start the app when it finishes.

The portable `.zip` needs no installation: unpack it anywhere and run `uSwarm.exe`. It makes no shortcuts and does not update itself.

**Uninstall:** Settings → Apps → Installed apps → **µSwarm** → Uninstall (or *Add or remove programs*). An all-users install asks for an administrator's approval again.

#### macOS

- **DMG:** open it, accept the license, and drag **uSwarm** onto **Applications**.
- **PKG:** open it, accept the license, and enter your password when macOS asks; it installs into `/Applications` for every user.

An ad-hoc signed app downloaded from the internet is blocked the first time ("cannot be opened because Apple cannot check it" or "is damaged"). Either Control-click (right-click) **uSwarm** in Applications and choose **Open**, then **Open** again; or open **System Settings → Privacy & Security** and choose **Open Anyway**; or remove the quarantine flag in Terminal:

```bash
xattr -dr com.apple.quarantine /Applications/uSwarm.app
```

A release signed with a Developer ID and notarized by Apple opens without any of this.

**Uninstall:** quit µSwarm (menu bar icon → Quit) and move `/Applications/uSwarm.app` to the Bin.

#### Linux

- **`.deb`:** `sudo apt install ./uSwarm-<version>-linux-<arch>.deb`
- **`.rpm`:** `sudo dnf install ./uSwarm-<version>-linux-<arch>.rpm`
- **`.AppImage`:** `chmod +x uSwarm-*.AppImage` and run it. It is the only Linux build that updates itself.
- **`.tar.gz`:** unpack it anywhere and run `uswarm-desktop` inside.

The packages install system-wide through your package manager, which asks for your password; they add µSwarm to the applications menu, the `uswarm-desktop` command, and the `uswarm://` and `magnet:` link handlers. The desktop app's command is `uswarm-desktop` so that it never shadows the `uswarm` command of a headless node.

**Uninstall:** `sudo apt remove uswarm` or `sudo dnf remove uswarm`; delete the AppImage or the unpacked folder.

#### Your data stays when you uninstall

The app keeps the node's identity key, settings, credit ledger, receipts and chats in its data folder, never in the install folder:

| Platform | Data folder |
|---|---|
| Windows | `%APPDATA%\uswarm` |
| macOS | `~/Library/Application Support/uswarm` |
| Linux | `~/.config/uswarm` |

An app upgraded from Sidecar keeps using the `sidecar` folder beside it. Uninstalling never removes this folder (the Windows uninstaller says so), so reinstalling picks up the same identity and credit. Delete the folder yourself to remove them; a headless node keeps its own in `~/.sidecar`.

### From Source

```bash
git clone https://github.com/bradAGI/uswarm.git
cd uswarm
npm install
```

Start either the desktop app or a headless node:

```bash
npm run desktop                                   # Desktop app (API on http://127.0.0.1:47600)
npm start -- --engine http://localhost:8080/v1    # Headless CLI (UI + API on http://127.0.0.1:8000)
```

### Docker

```bash
docker compose up -d --build                      # UI + API on http://localhost:8001
```

The page asks for the control token the node printed at start: open the `/?token=…` address from `docker compose logs` once ([Authentication](06-api.md#authentication)). Reach an inference engine running on the Docker host via `http://host.docker.internal:<port>/v1`. Pass flags such as `--engine` and `--share` in `docker-compose.yml`'s `command`. Behind Docker NAT, some peers may connect through a relay rather than directly; run natively on the host for lowest latency.

For unattended headless servers (`systemd` / `launchd`), see [Server Deployment](13-server.md): `scripts/install.sh` installs the node as the `uswarm` command and service, with its options in `/etc/uswarm/uswarm.env`, and moves an install made under the earlier name, `sidecar`, keeping its identity and credit.

---

## 2. Connect an Engine & Pull Your First Model

On first launch, µSwarm walks you through setting up an engine, pulling a model, and choosing sharing preferences:

1. **Engine setup (**Settings → Engines**):**
   - **1-click managed `llama-server`:** Install, start, stop, or uninstall `llama-server` directly inside the app — zero manual builds.
   - **Existing local engines:** µSwarm automatically detects running local servers (`llama-server`, `mlx_lm.server`, `vLLM`, `LM Studio`, `radiance`) or lets you add any OpenAI-compatible URL + optional API key. See [Engines & Model Formats](04-engines.md).
2. **Pull a model (**Models → Discover**):**
   - Search both the **µSwarm P2P swarm** and **Hugging Face** in one unified table, filterable by source (`All`, `P2P / DHT`, `HF`) and format (`GGUF`, `MLX`, `Safetensors`, `LoRA`).
   - Downloads pull from µSwarm peers over encrypted QUIC whenever available, falling back automatically to **Hugging Face HTTPS** with LFS **SHA-256** verification and a strict static-file allowlist (never downloading `.py` scripts or pickle checkpoints).
   - Every downloaded model is saved to `models_dir` and automatically seeds to the swarm.
3. **Choose what to share:**
   - Every local model starts **private**. Tick the **Sharing** box on any row in **Models** to offer it to peers (models whose license forbids sharing are never offered).

---

## 3. Running in the Background

Closing the desktop window keeps your node running in the menu bar (macOS) or system tray (Windows / Linux) so you continue serving peers and earning credits.

- **Tray / menu controls:** Connected peer count, **Open µSwarm**, **Pause sharing** / **Share now**, **Check for updates**, and **Quit** (also available under the **Node** app menu on Linux desktops without a tray).
- **Sharing schedules (**Settings → Sharing**):**
  - **Only while I am away:** Serves peers only after keyboard/mouse idle time (or immediately when locked).
  - **Only on AC power:** Pauses peer serving while running on battery.
- **Startup (**Settings → General**):**
  - **Start at login:** Opens µSwarm silently in the menu bar/tray on macOS and Windows.
  - **Check for updates at launch:** Enabled by default.

When sharing is paused or held back by a schedule, in-flight requests finish cleanly, new peer requests are told the node is busy so they fail over immediately, and your own local chats are never interrupted.

---

## 4. Building Installers & Auto-Updates

### Local Builds

```bash
npm run dist
```

Builds the installers for the platform you are on into `dist/` without uploading anything: the `.dmg`, `.pkg` and `.zip` on macOS, the NSIS `.exe` and portable `.zip` on Windows, and the `.AppImage`, `.deb`, `.rpm` and `.tar.gz` on Linux (the `.rpm` needs `rpmbuild`). Signing and the release process are in [Development](21-development.md#releases-and-installers).

### Release Workflow

`.github/workflows/release.yml` builds every installer above on `macos-arm64`, `windows-x64`, `windows-arm64`, `linux-x64` and `linux-arm64` whenever a `v<version>` tag matching `package.json` is pushed, and attaches them with `SHA256SUMS.txt` to a draft GitHub Release. They are signed only when the project has added signing certificates to the repository; otherwise they are unsigned, and the Mac app ad-hoc signed.

### Updates

Installed desktop apps check [GitHub Releases](https://github.com/bradAGI/uswarm/releases) on launch and via **Check for updates** (`electron-updater`):

- **Windows x64 & Linux AppImage:** Downloads updates in the background and installs on quit or **Restart to update**.
- **macOS & Windows arm64:** Notifies you when a newer version is published; install the new release manually (macOS requires a Developer ID certificate for silent in-place replacement).
- **From source / Docker / CLI:** Update manually with `git pull` / image rebuild.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Glossary](02-glossary.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Engines & Model Formats](04-engines.md) →
