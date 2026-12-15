// What a route is: a function of the request, its response and its parsed URL. A route that
// answers with a value has it sent as JSON with status 200; one that writes its own answer (a
// stream, a CSV file) returns once it has begun or ended it. Each file of routes in this folder
// holds the routes of one tag of docs/openapi.yaml, keyed `METHOD /path` as the spec names them.
import type { IncomingMessage, ServerResponse } from 'node:http';

export type Route = (request: IncomingMessage, response: ServerResponse, url: URL) => unknown;
export type Routes = Record<string, Route>;
