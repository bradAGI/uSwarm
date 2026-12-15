// The Models tag: one path for both kinds of client, each answered in its own shape, from the
// state `stateFor(request)` gives (the node's own, or what an API key may use).
import type { IncomingMessage } from 'node:http';

import { speaksAnthropic } from '../answer-inference.ts';
import * as anthropic from '../anthropic-api.ts';
import * as openai from '../openai-api.ts';
import type { Routes } from './route.ts';

export const modelsRoutes = (stateFor: (request: IncomingMessage) => any): Routes => ({
  'GET /v1/models': request => (speaksAnthropic(request, '/v1/models') ? anthropic : openai).modelList(stateFor(request)),
});
