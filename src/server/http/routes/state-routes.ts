// The State tag: the node's whole state, as a snapshot or as the stream the page draws from.
import type { Routes } from './route.ts';

export const stateRoutes = (facade, events: { add(response): void }): Routes => ({
  'GET /api/state': () => facade.state(),
  'GET /api/events': (request, response) => events.add(response),
});
