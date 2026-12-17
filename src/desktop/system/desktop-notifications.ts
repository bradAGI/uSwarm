// Desktop notifications for what the node does (event-notices.ts decides which and when), shown
// only while the owner's `desktop_notifications` setting is on. Listens to the node's typed events
// (src/server/facade/node-events.ts) and its `changed`; clicking a notification opens the window.
import { Notification } from 'electron';

import { EventNotices } from './event-notices.ts';

// Events that come within this long of each other are told together.
const COALESCE_MS = 3_000;

export function notifyNodeEvents(facade, { icon, onClick }: { icon: string; onClick: () => void }) {
  const notices = new EventNotices();
  const enabled = () => facade.state().settings.desktop_notifications === true && Notification.isSupported();
  notices.stateChanged(facade.state());
  let timer = null;

  const show = () => {
    timer = null;
    notices.stateChanged(facade.state());
    if (!enabled()) return notices.clear();
    for (const notice of notices.take()) {
      const note = new Notification({ title: notice.title, body: notice.body, icon, silent: true });
      note.on('click', onClick);
      note.show();
    }
    const next = notices.nextDueIn();
    if (next !== null) timer = setTimeout(show, Math.max(COALESCE_MS, next));
  };
  const soon = () => {
    timer ??= setTimeout(show, COALESCE_MS);
  };

  facade.on('peer.connected', ({ peer_id: peerId }) => {
    notices.peerConnected(peerId, facade.state().peers);
    soon();
  });
  facade.on('download.finished', event => {
    notices.downloadFinished(event);
    soon();
  });
  // The content check's stop and group changes are read from the state when the timer fires.
  facade.on('changed', soon);
}
