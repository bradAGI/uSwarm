// How far a download has come and how long it has left, from what the node reports of it
// (`downloaded_bytes`, `total_bytes`, `bytes_per_second`), for the downloads rows and Get Models.

interface DownloadFigures {
  downloaded_bytes?: number | null;
  total_bytes?: number | null;
  bytes_per_second?: number | null;
}

// The share done, 0 to 100, and the seconds left at the present speed: null while the size or the
// speed is not known (a download that just started, paused, or verifying).
export function downloadEta(dl: DownloadFigures): { pct: number; secondsLeft: number | null } {
  const total = Number(dl?.total_bytes) || 0;
  const done = Math.min(total, Number(dl?.downloaded_bytes) || 0);
  const speed = Number(dl?.bytes_per_second) || 0;
  return {
    pct: total ? Math.min(100, Math.round(100 * done / total)) : 0,
    secondsLeft: total && speed > 0 ? Math.ceil((total - done) / speed) : null,
  };
}

// A time left as a person reads it: "45 s", "12 min", "2 h 5 min".
export function durationText(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return '';
  if (seconds < 60) return `${Math.ceil(seconds)} s`;
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return minutes % 60 ? `${hours} h ${minutes % 60} min` : `${hours} h`;
}
