# Getting started

Sidecar needs [Node.js](https://nodejs.org) 22 or newer, on macOS (Apple Silicon), Linux (x64 or arm64) or Windows (x64 or arm64). Intel Macs are not supported: the transport, [iroh](https://www.iroh.computer), ships no build for them.

```bash
git clone https://github.com/bradAGI/sidecar.git
cd sidecar
npm install
```

Then start it one of three ways.

**Desktop app**

```bash
npm run desktop
```

**In a terminal**, with the page at http://localhost:8000

```bash
npm start -- --engine http://localhost:11434/v1
```

**In Docker**, with the page at http://localhost:8001

```bash
docker compose up -d --build
```

An engine running on the Docker host is reached as `http://host.docker.internal:<port>/v1`. Options such as `--engine` and `--share` go in the compose file's `command`, as its comment shows. Behind Docker's network a node may reach some peers only through a relay, which is slower than a direct connection; run the node directly if that matters.

To keep a node running in the background on a server, see [Run on a server](server.md).

## No engine yet?

![The Models view offering a first model through Ollama](screenshots/first-model.png)

The empty chat of a new node lists the steps to take: connect an engine, choose what to share, meet peers. **Add engine** there, or **Models**, leads here. While this device has no model, the page offers a first one through [Ollama](https://ollama.com):

- **Ollama is not installed**: the page links to Ollama's download for your platform, and shows the install command where there is one (`brew install ollama` when Homebrew is present, Ollama's own install script on Linux). Sidecar never runs an installer for you. Come back to the window and it looks again.
- **Ollama is installed but not running**: **Start Ollama** runs `ollama serve` as a child of the node, on Ollama's usual address. The node stops it again when it closes. An Ollama that is already running is used as it is and never stopped.
- **Ollama is running**: pick one of the starter models. It is downloaded through Ollama's API with its progress shown, and can be canceled; Ollama keeps what it has and resumes from there. When it is done, Ollama is added to the node's engines and the model appears in the list. It is private like any other model unless you tick **Share the model with peers** before the download, and you can change that in the list at any time.

The starter models are small ones under Apache-2.0 or MIT, which let you serve them to other people:

| Model | From | Download | License |
|---|---|---|---|
| `smollm2:135m` | Hugging Face | 271 MB | Apache-2.0 |
| `qwen3:0.6b` | Alibaba | 523 MB | Apache-2.0 |
| `qwen3:1.7b` | Alibaba | 1.4 GB | Apache-2.0 |
| `granite3.3:2b` | IBM | 1.5 GB | Apache-2.0 |
| `phi4-mini:3.8b` | Microsoft | 2.5 GB | MIT |

The list lives in `server/starter-data.js`, with the registry entry each size and license was read from. It is only what is offered for download: once a model is on the device, its size, license and identity are read from the model itself. If `llama-server` or LM Studio's `lms` is installed, the page says how to start it; those fetch models their own way.

## The desktop app in the background

Closing the window does not stop the node: the app stays in the menu bar (macOS) or the tray (Windows, and Linux desktops that show one), and keeps serving peers. The icon's menu shows how many peers are connected and whether you are sharing, and offers **Open Sidecar**, **Pause sharing**, **Check for updates** and **Quit**. The same commands are in the application menu under **Node**, which is where to find them on a Linux desktop without a tray, such as GNOME without an indicator extension. Starting the app a second time brings the running one's window back.

Under **Settings → Sharing**:

- **Only while I am away** serves peers only once keyboard and mouse have been untouched for the number of minutes you set; a locked screen counts as away at once.
- **Only on AC power** never serves peers while the machine runs on its battery.

Under **Settings → General**:

- **Start at login** opens the app in the menu bar or tray, without a window, when you log in. It is offered by an installed app on macOS and Windows only; Sidecar does not set up autostart on Linux.
- **Check for updates at launch** is on by default.

While a rule holds peers off, a peer that asks is told the node is busy and moves on to another; a request already being answered is finished, and your own chats are never held back. **Pause sharing** and **Share now** in the menu override the rules until you choose the item again, or until the app restarts.

## Installers

`npm run dist` builds the installers for the platform it runs on, into `dist/`: a `.dmg` and a `.zip` on macOS, an NSIS installer on Windows, an AppImage on Linux, each named `Sidecar-<version>-<os>-<arch>`. Build each one on its own platform. It never uploads anything.

Releases are built by the `Release` workflow (`.github/workflows/release.yml`): pushing a tag `v<version>` builds macOS arm64, Windows x64 and arm64, and Linux x64 and arm64, each on its own kind of machine, and attaches every installer and update file to a draft release for that tag. Raise `version` in `package.json` first, check the draft, and publish it (`gh release edit v<version> --draft=false`); installed apps see only a published release, and only while the repository is public.

Releases are not signed: the Mac app is ad-hoc signed, which needs no certificate, and the Windows and Linux builds are not signed at all. Running from source (`npm run desktop`) or as a terminal node is unaffected; a downloaded installer needs one extra step the first time:

- **macOS:** the first launch is blocked. Open **System Settings → Privacy & Security**, choose **Open Anyway** next to Sidecar, and confirm.
- **Windows:** SmartScreen warns that the publisher is unknown. Choose **More info → Run anyway**.
- **Linux:** make the AppImage executable (`chmod +x`) and run it.

## Updates

An installed app looks for a newer release on this repository's [GitHub Releases](https://github.com/bradAGI/sidecar/releases) at launch and when you choose **Check for updates**, downloads it in the background, and installs it when you quit or choose **Restart to update**. It uses [electron-updater](https://www.npmjs.com/package/electron-updater); the feed is the `repository` in `package.json`. An app run from source never checks.

- **macOS** does not update itself: macOS installs an update only into an app signed with a Developer ID certificate. Install each new version by hand.
- **Windows x64** updates itself. Nothing proves where an unsigned update came from beyond the release it was downloaded from (release artifacts also ship with `SHA256SUMS.txt` for manual verification). **Windows arm64** is updated by hand: both Windows builds write `latest.yml`, and the release keeps the x64 one.
- **Linux** updates only the AppImage, and only when it is run from a place the user can write to. Like Windows, the AppImage is unsigned, so nothing proves where an update came from beyond the release it was downloaded from.

The Docker image and a node run from a terminal do not update themselves.
