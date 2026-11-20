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

An engine running on the Docker host is reached as `http://host.docker.internal:<port>/v1`. Behind Docker's network a node may reach some peers only through a relay, which is slower than a direct connection; run the node directly if that matters.

To keep a node running in the background on a server, see [Run on a server](server.md).

## No engine yet?

![The Models view offering a first model through Ollama](screenshots/first-model.png)

Open **Models**. While this device has no model, the page offers a first one through [Ollama](https://ollama.com):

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

`npm run dist` builds the installers for the platform it runs on, into `dist/`: a `.dmg` and a `.zip` on macOS, an NSIS installer on Windows, an AppImage on Linux. Build each one on its own platform. It never uploads anything.

Released builds are not signed. Running from source (`npm run desktop`) or as a terminal node is unaffected; a downloaded installer needs one extra step the first time:

- **macOS:** the first launch is blocked. Open **System Settings → Privacy & Security**, choose **Open Anyway** next to Sidecar, and confirm. An unsigned Mac app cannot update itself, so install each new version by hand.
- **Windows:** SmartScreen warns that the publisher is unknown. Choose **More info → Run anyway**.
- **Linux:** make the AppImage executable (`chmod +x`) and run it.

## Updates

An installed app looks for a newer release on this repository's [GitHub Releases](https://github.com/bradAGI/sidecar/releases) at launch and when you choose **Check for updates**, downloads it in the background, and installs it when you quit or choose **Restart to update**. It uses [electron-updater](https://www.npmjs.com/package/electron-updater); the feed is the `repository` in `package.json`. An app run from source never checks.

The code for this is in place, but updates only reach anyone once all of the following are done, none of which the build does by itself:

- **Publish a release for every version.** Raise `version` in `package.json`, build on each platform, and attach to a published (not draft, not pre-release) GitHub release tagged `v<version>` everything the build wrote next to the installers: the `.dmg`, the `.zip`, the `.exe`, the `.AppImage`, their `.blockmap` files, and the `latest-mac.yml`, `latest.yml` and `latest-linux.yml` that tell an installed app what the newest version is. `npx electron-builder --publish always` with a `GH_TOKEN` uploads them for you. The repository must be public, or every installed app would need a token.
- **macOS: sign and notarize.** macOS refuses to install an update into an app that is not signed, and the new version must be signed with the same Developer ID certificate. electron-builder signs with a Developer ID Application certificate it finds in the keychain. Notarization is not configured: without it Gatekeeper blocks the first launch of a downloaded build. Give electron-builder notarization credentials (`APPLE_API_KEY`, `APPLE_API_KEY_ID` and `APPLE_API_ISSUER`, or `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD` and `APPLE_TEAM_ID`) when building a release. macOS updates are taken from the `.zip`, so it must be on the release beside the `.dmg`.
- **Windows: sign the installer.** With a code-signing certificate configured for electron-builder, an installed app accepts only updates signed by the same publisher. Unsigned builds update too, but nothing then proves where an update came from, and SmartScreen warns on every install.
- **Linux** updates only the AppImage, and only when it is run from a place the user can write to.

The Docker image and a node run from a terminal do not update themselves.
