// A local Nostr relay so the tests do not depend on public ones. It keeps its events in memory.
// Listens on the port given as the first argument (0 for a free one), prints the port, then runs until killed.
import { createOutgoingNoticeMessage } from '@nostr-relay/common';
import { NostrRelay } from '@nostr-relay/core';
import { EventRepositorySqlite } from '@nostr-relay/event-repository-sqlite';
import { Validator } from '@nostr-relay/validator';
import { WebSocketServer } from 'ws';

const repository = new EventRepositorySqlite();
await repository.init();
const relay = new NostrRelay(repository);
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
