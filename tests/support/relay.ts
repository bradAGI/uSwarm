// A local Nostr relay so the tests do not depend on public ones. It keeps its events in memory:
// in an in-memory SQLite database where better-sqlite3 has a build for this machine, else in
// a plain list kept by the same rules (tests/support/memory-event-repository.ts). Either way it
// is the same relay, @nostr-relay/core over a real WebSocket server speaking NIP-01.
// Listens on the port given as the first argument (0 for a free one), prints the port, then runs until killed.
import { createOutgoingNoticeMessage } from '@nostr-relay/common';
import type { EventRepository } from '@nostr-relay/common';
import { NostrRelay } from '@nostr-relay/core';
import { Validator } from '@nostr-relay/validator';
import { WebSocketServer } from 'ws';

import { MemoryEventRepository } from './memory-event-repository.ts';

async function eventRepository(): Promise<EventRepository> {
  try {
    const { EventRepositorySqlite } = await import('@nostr-relay/event-repository-sqlite');
    const repository = new EventRepositorySqlite();
    await repository.init();
    return repository;
  } catch {
    return new MemoryEventRepository();
  }
}

const relay = new NostrRelay(await eventRepository());
const validator = new Validator();

const server = new WebSocketServer({ host: '127.0.0.1', port: Number(process.argv[2]) }, () => console.log(server.address().port));
server.on('connection', socket => {
  relay.handleConnection(socket);
  socket.on('message', async data => {
    try {
      await relay.handleMessage(socket, await validator.validateIncomingMessage(data));
    } catch (e) {
      socket.send(JSON.stringify(createOutgoingNoticeMessage(e.message)));
    }
  });
  socket.on('close', () => relay.handleDisconnect(socket));
});
