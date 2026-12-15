// magnet: and uswarm: links the operating system hands the app: on a cold macOS open-url, in the
// arguments on Windows and Linux, or from a second launch. A link that arrives before the node
// is ready waits for it.

const SCHEMES = ['magnet', 'uswarm'];

export const isSupportedProtocolUrl = v => typeof v === 'string' && /^(?:magnet:|uswarm:)/i.test(v.trim());
export const extractProtocolUrl = argv => (Array.isArray(argv) ? argv.find(isSupportedProtocolUrl) ?? null : null);

export class ExternalLinks {
  #queued;
  #handler = null;

  constructor(argv) {
    this.#queued = extractProtocolUrl(argv);
  }

  // Hands `rawUrl` to the handler, or keeps it until there is one.
  dispatch(rawUrl) {
    if (!isSupportedProtocolUrl(rawUrl)) return;
    const clean = rawUrl.trim();
    if (this.#handler) this.#handler(clean);
    else this.#queued = clean;
  }

  // From now on links go to `handler`, starting with the one that waited, if any.
  handleWith(handler) {
    this.#handler = handler;
    if (this.#queued) {
      const first = this.#queued;
      this.#queued = null;
      handler(first);
    }
  }
}

// Asks the system to open these links with the app; only a packaged app is one it can name.
export function registerProtocolClient(app) {
  if (!app.isPackaged) return;
  for (const scheme of SCHEMES) {
    try { app.setAsDefaultProtocolClient(scheme); } catch {}
  }
}
