// What `GET /metrics` answers, in Prometheus's text format (version 0.0.4), written by hand. The
// HTTP histogram is OpenTelemetry's `http.server.request.duration` under its Prometheus name,
// with OpenTelemetry's attribute names and buckets; the rest are µSwarm's own, `uswarm_*`. Credit
// is counted in base units, never as money (AGENTS.md). One collector per node (`metricsOf`),
// fed by both listeners and by the node's `request.served` events; the gauges are read from
// `NodeFacade.vitals()` at each scrape.
import { APP_VERSION } from '../system/app-version.ts';

// OpenTelemetry's advised buckets for http.server.request.duration, in seconds.
const DURATION_BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10];
export const METRICS_CONTENT_TYPE = 'text/plain; version=0.0.4; charset=utf-8';

const escaped = (value: string) => value.replace(/\\/g, '\\\\').replace(/\n/g, '\\n').replace(/"/g, '\\"');
const labelsOf = (labels: Record<string, string | number>) => {
  const entries = Object.entries(labels);
  return entries.length ? `{${entries.map(([key, value]) => `${key}="${escaped(String(value))}"`).join(',')}}` : '';
};

interface Histogram {
  labels: Record<string, string | number>;
  counts: number[];
  sum: number;
  count: number;
}

export class NodeMetrics {
  #facade;
  #durations = new Map<string, Histogram>();
  #requests = new Map<string, { labels: Record<string, string>; value: number }>();
  #tokens = new Map<string, { labels: Record<string, string>; value: number }>();
  #credits = new Map<string, { labels: Record<string, string>; value: number }>();
  #startedAt = Date.now() / 1000;

  constructor(facade) {
    this.#facade = facade;
    facade.on('request.served', ({ role, prompt_tokens: input, completion_tokens: output, credits }) => {
      this.#add(this.#requests, { role }, 1);
      this.#add(this.#tokens, { role, gen_ai_token_type: 'input' }, input);
      this.#add(this.#tokens, { role, gen_ai_token_type: 'output' }, output);
      if (role !== 'local') this.#add(this.#credits, { role }, credits);
    });
  }

  #add(counters: Map<string, { labels: Record<string, string>; value: number }>, labels: Record<string, string>, by: number) {
    const key = JSON.stringify(labels);
    const counter = counters.get(key) ?? { labels, value: 0 };
    counter.value += by;
    counters.set(key, counter);
  }

  // One HTTP request answered: `route` is the route's `METHOD /path` pattern's path, `static` for
  // a page file, or `unmatched`, so that no client can make a label of its own.
  observeRequest({ listener, method, route, status, seconds }: { listener: string; method: string; route: string; status: number; seconds: number }) {
    const labels = { http_request_method: method, http_route: route, http_response_status_code: status, uswarm_listener: listener };
    const key = JSON.stringify(labels);
    const histogram = this.#durations.get(key) ?? { labels, counts: DURATION_BUCKETS.map(() => 0), sum: 0, count: 0 };
    DURATION_BUCKETS.forEach((bound, i) => {
      if (seconds <= bound) histogram.counts[i]++;
    });
    histogram.sum += seconds;
    histogram.count++;
    this.#durations.set(key, histogram);
  }

  render(): string {
    const vitals = this.#facade.vitals();
    const memory = process.memoryUsage();
    const cpu = process.cpuUsage();
    const out = [];
    const metric = (name: string, type: string, help: string, samples: [Record<string, string | number>, number][]) => {
      out.push(`# HELP ${name} ${help}`, `# TYPE ${name} ${type}`);
      for (const [labels, value] of samples) out.push(`${name}${labelsOf(labels)} ${value}`);
    };
    const counted = (counters: Map<string, { labels: Record<string, string>; value: number }>) => [...counters.values()].map(({ labels, value }) => [labels, value] as [Record<string, string>, number]);

    out.push('# HELP http_server_request_duration_seconds Duration of HTTP server requests (OpenTelemetry http.server.request.duration).', '# TYPE http_server_request_duration_seconds histogram');
    for (const { labels, counts, sum, count } of this.#durations.values()) {
      DURATION_BUCKETS.forEach((bound, i) => out.push(`http_server_request_duration_seconds_bucket${labelsOf({ ...labels, le: bound })} ${counts[i]}`));
      out.push(`http_server_request_duration_seconds_bucket${labelsOf({ ...labels, le: '+Inf' })} ${count}`);
      out.push(`http_server_request_duration_seconds_sum${labelsOf(labels)} ${sum}`, `http_server_request_duration_seconds_count${labelsOf(labels)} ${count}`);
    }
    metric('uswarm_info', 'gauge', 'The node\'s version, always 1.', [[{ version: APP_VERSION }, 1]]);
    metric('uswarm_ready', 'gauge', 'Whether the node is ready to serve, as GET /readyz says: 1 or 0.', [[{}, vitals.ready ? 1 : 0]]);
    metric('uswarm_peers_connected', 'gauge', 'Peers connected now.', [[{}, vitals.peers_connected]]);
    metric('uswarm_models_shared', 'gauge', 'Models on this device offered to peers.', [[{}, vitals.models_shared]]);
    metric('uswarm_engines', 'gauge', 'Engines listed, by whether they answer.', [[{ state: 'answering' }, vitals.engines_answering], [{ state: 'failing' }, vitals.engines - vitals.engines_answering]]);
    metric('uswarm_requests_total', 'counter', 'Requests answered since start: by an engine here (local), by a peer for this node (asked), or by this node for a peer (served).', counted(this.#requests));
    metric('uswarm_tokens_total', 'counter', 'Tokens billed since start, by role and by gen_ai_token_type (input: read, output: written).', counted(this.#tokens));
    metric('uswarm_request_credits_base_units_total', 'counter', 'Base units of credit billed for requests since start: spent at peers (asked) or earned from them (served).', counted(this.#credits));
    metric('uswarm_credits_served_base_units', 'gauge', 'Base units of credit this node has served to peers, as its ledger holds it.', [[{}, vitals.credits_served]]);
    metric('uswarm_credits_used_base_units', 'gauge', 'Base units of credit this node has used at peers, as its ledger holds it.', [[{}, vitals.credits_used]]);
    metric('uswarm_credit_balance_base_units', 'gauge', 'Credit served less credit used, in base units (10,000 to a credit). Not money.', [[{}, vitals.credits_served - vitals.credits_used]]);
    metric('process_resident_memory_bytes', 'gauge', 'Resident memory of the node\'s process.', [[{}, memory.rss]]);
    metric('process_cpu_seconds_total', 'counter', 'CPU time the node\'s process has used, user and system.', [[{}, (cpu.user + cpu.system) / 1e6]]);
    metric('process_start_time_seconds', 'gauge', 'When the node\'s metrics began, in seconds since the Unix epoch.', [[{}, this.#startedAt]]);
    return `${out.join('\n')}\n`;
  }
}

const collectors = new WeakMap<object, NodeMetrics>();

// The one collector of a node, shared by its two listeners.
export function metricsOf(facade): NodeMetrics {
  let metrics = collectors.get(facade);
  if (!metrics) collectors.set(facade, metrics = new NodeMetrics(facade));
  return metrics;
}
