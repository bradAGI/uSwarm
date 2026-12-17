// What the tray and the Node menu say about the node at a glance, worked out from its state: the
// peers connected, the requests it is serving now and the downloads under way. Pure, so it can be
// tested without Electron.

const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

// A download still moving, as the page counts one (downloading or verifying).
export const isActiveDownload = (download: { status?: string } | null) => download?.status === 'downloading' || download?.status === 'verifying';

// "3 peers connected · 1 serving · 2 downloading", leaving out what is at nothing.
export function nodeActivityLabel({ peers = [], transfers = [], downloads = [] }: { peers?: unknown[]; transfers?: { direction?: string }[]; downloads?: { status?: string }[] }) {
  const serving = transfers.filter(transfer => transfer.direction === 'serving').length;
  const downloading = downloads.filter(isActiveDownload).length;
  return [
    `${count(peers.length, 'peer')} connected`,
    serving ? `${serving} serving` : '',
    downloading ? `${downloading} downloading` : '',
  ].filter(Boolean).join(' · ');
}
