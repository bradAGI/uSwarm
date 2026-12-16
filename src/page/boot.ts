// Pre-paint theme and design bootstrap + startup crash reporter (loaded synchronously before first paint).
// Applied before the first paint, so a chosen theme or design never flashes the other one.
{
  let theme = null;
  try {
    // A classic script cannot import store/storage.ts: this is its THEME_KEY, read the same way.
    theme = JSON.parse(localStorage.getItem('sidecar_theme'));
  } catch (e) {
    console.warn('[theme] could not read the saved theme:', e);
  }
  if (theme === 'light' || theme === 'dark') document.documentElement.dataset.theme = theme;
}
{
  let design = null;
  try {
    // store/storage.ts's DESIGN_KEY, read the same way; views/shell/design.ts keeps it. Classic has no attribute.
    design = JSON.parse(localStorage.getItem('sidecar_design'));
  } catch (e) {
    console.warn('[design] could not read the saved design:', e);
  }
  if (design === 'studio') document.documentElement.dataset.design = design;
}

// A failure while the app module starts would otherwise leave the overlay up forever with no explanation.
{
  const report = reason => {
    const box = document.getElementById('startup-error');
    if (!box) return;
    box.textContent = `µSwarm could not start: ${reason?.message ?? reason}`;
    box.hidden = false;
  };
  addEventListener('error', e => report(e.error ?? e.message));
  addEventListener('unhandledrejection', e => report(e.reason));
}
