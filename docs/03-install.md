# Getting Started

µSwarm runs on **macOS (Apple Silicon)**, **Linux (x64 / arm64)**, and **Windows (x64 / arm64)**.

> [!NOTE]
> Intel Macs are not supported because the underlying transport ([iroh](https://www.iroh.computer)) ships no `x86_64` macOS binary. Running from source requires **Node.js 22.18+**.

---

## 1. Install µSwarm

### Desktop App (Recommended)

Download the prebuilt installer for your platform from [GitHub Releases](https://github.com/bradAGI/uswarm/releases).

Because releases are currently unsigned (ad-hoc signed on macOS), the first launch requires one confirmation:

| Platform | First-launch step |
|---|---|
| **macOS** | Run `xattr -cr /Applications/uSwarm.app` (or open **System Settings → Privacy & Security → Open Anyway**) |
| **Windows** | In SmartScreen, choose **More info → Run anyway** |
| **Linux** | Make the AppImage executable (`chmod +x uSwarm-*.AppImage`) and run it |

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

For unattended headless servers (`systemd` / `launchd`), see [Server Deployment](12-server.md): `scripts/install.sh` installs the node as the `uswarm` command and service, with its options in `/etc/uswarm/uswarm.env`, and moves an install made under the earlier name, `sidecar`, keeping its identity and credit.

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

Outputs platform installers to `dist/` (`.dmg`/`.zip` on macOS, NSIS `.exe` on Windows, `.AppImage` on Linux) without uploading anything.

### Release Workflow

`.github/workflows/release.yml` builds unsigned installers across `macos-arm64`, `windows-x64`, `windows-arm64`, `linux-x64`, and `linux-arm64` whenever a `v<version>` tag matching `package.json` is pushed, attaching all artifacts plus `SHA256SUMS.txt` to a draft GitHub Release.

### Updates

Installed desktop apps check [GitHub Releases](https://github.com/bradAGI/uswarm/releases) on launch and via **Check for updates** (`electron-updater`):

- **Windows x64 & Linux AppImage:** Downloads updates in the background and installs on quit or **Restart to update**.
- **macOS & Windows arm64:** Notifies you when a newer version is published; install the new release manually (macOS requires a Developer ID certificate for silent in-place replacement).
- **From source / Docker / CLI:** Update manually with `git pull` / image rebuild.

<!-- page-nav: previous · contents · glossary · next, kept last; tests/packaging/docs.test.ts checks it -->

---

← [Glossary](02-glossary.md) · [Contents](README.md) · [Glossary](02-glossary.md) · [Engines & Model Formats](04-engines.md) →
