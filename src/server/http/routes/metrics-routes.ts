// The Metrics tag: the node's counters and gauges for Prometheus or an OpenTelemetry collector
// (src/server/http/node-metrics.ts). Held to the same guards as `/api/*`: this machine, or the
// control token from another.
import type { NodeMetrics } from '../node-metrics.ts';
import { METRICS_CONTENT_TYPE } from '../node-metrics.ts';
import { SECURITY_HEADERS } from '../send-json.ts';
import type { Routes } from './route.ts';

export const metricsRoutes = (metrics: NodeMetrics): Routes => ({
  'GET /metrics': (request, response) => {
    response.writeHead(200, { 'Content-Type': METRICS_CONTENT_TYPE, 'Cache-Control': 'no-store', ...SECURITY_HEADERS }).end(metrics.render());
  },
});
