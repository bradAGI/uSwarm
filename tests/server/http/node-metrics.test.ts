// NodeMetrics: the Prometheus text GET /metrics answers, from the node's request.served events,
// the requests it timed and the vitals read at each scrape. Credit is in base units.
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';

import { NodeMetrics } from '../../../src/server/http/node-metrics.ts';

function facadeWith(vitals = {}) {
  const facade = new EventEmitter() as EventEmitter & { vitals: () => unknown };
  facade.vitals = () => ({ ready: true, peers_connected: 2, models_shared: 1, engines: 3, engines_answering: 2, credits_served: 50_000, credits_used: 20_000, ...vitals });
  return facade;
}

const sample = (text: string, line: string) => text.split('\n').includes(line);

test('requests served become counters by role, and credit counts only what peers billed', () => {
  const facade = facadeWith();
  const metrics = new NodeMetrics(facade);
  facade.emit('request.served', { role: 'served', model_id: 'm', peer_id: 'p', prompt_tokens: 10, completion_tokens: 5, credits: 7 });
  facade.emit('request.served', { role: 'local', model_id: 'm', peer_id: null, prompt_tokens: 3, completion_tokens: 2, credits: 0 });
  const text = metrics.render();
  assert.ok(sample(text, 'uswarm_requests_total{role="served"} 1'));
  assert.ok(sample(text, 'uswarm_requests_total{role="local"} 1'));
  assert.ok(sample(text, 'uswarm_tokens_total{role="served",gen_ai_token_type="output"} 5'));
  assert.ok(sample(text, 'uswarm_request_credits_base_units_total{role="served"} 7'));
  assert.ok(!text.includes('uswarm_request_credits_base_units_total{role="local"}'));
});

test('gauges come from the vitals at each scrape, and the balance is served less used', () => {
  const text = new NodeMetrics(facadeWith()).render();
  for (const line of ['uswarm_ready 1', 'uswarm_peers_connected 2', 'uswarm_engines{state="failing"} 1', 'uswarm_credit_balance_base_units 30000']) {
    assert.ok(sample(text, line), line);
  }
  assert.ok(!text.includes('$'), 'credit is never written as money');
});

test('a timed request fills the OpenTelemetry duration histogram, cumulatively by bucket', () => {
  const metrics = new NodeMetrics(facadeWith());
  metrics.observeRequest({ listener: 'local', method: 'GET', route: '/api/state', status: 200, seconds: 0.02 });
  const text = metrics.render();
  const labels = 'http_request_method="GET",http_route="/api/state",http_response_status_code="200",uswarm_listener="local"';
  assert.ok(sample(text, `http_server_request_duration_seconds_bucket{${labels},le="0.01"} 0`));
  assert.ok(sample(text, `http_server_request_duration_seconds_bucket{${labels},le="0.025"} 1`));
  assert.ok(sample(text, `http_server_request_duration_seconds_bucket{${labels},le="+Inf"} 1`));
  assert.ok(sample(text, `http_server_request_duration_seconds_count{${labels}} 1`));
});

test('a label value cannot break the format', () => {
  const metrics = new NodeMetrics(facadeWith());
  metrics.observeRequest({ listener: 'local', method: 'GET', route: 'a"b\nc', status: 404, seconds: 0 });
  assert.ok(metrics.render().includes('http_route="a\\"b\\nc"'));
});
