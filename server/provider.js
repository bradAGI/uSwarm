import { weightTokens } from '../lib/credits.js';
import { PeerWire } from '../lib/peer-wire.js';

// Builds the wire class for a node that serves one model from an inference
// server. `model` is { id, name, sizeBytes }; `shared` holds the catalog
// entries of model files the node offers for download.
export function createProviderWire({ identity, upstream, ledger, model, shared, nickname, refuseThreshold, maxTokens, onServed }) {
  return class ProviderWire extends PeerWire {
    get identity() {
      return identity;
    }

    onReady() {
      this.send({ type: 'announce', nickname, can_infer: true, model_id: model.id });
      this.send({
        type: 'catalog',
        models: [{
          model_id: model.id,
          name: model.name,
          size_bytes: model.sizeBytes,
          source_url: null,
          can_infer: true,
          license: 'unknown',
          torrent_id: null,
        }, ...shared],
      });
      this.send({ type: 'leaderboard', entries: [], my_total_served: ledger.totalServed() });
    }

    // A dedicated node has no slots to ration; concurrency is the inference server's job.
    onInterested() {
      this.send({ type: 'unchoke' });
    }

    async onRequest({ job_id, model_id, messages, max_tokens }) {
      const peerId = this.remotePeerId;
      try {
        if (model_id !== model.id) throw new Error('Model not loaded');
        if (ledger.balanceOf(peerId) < refuseThreshold) throw new Error('Balance below threshold');
        const result = await upstream.chat(messages, Math.min(max_tokens, maxTokens));
        this.send({ type: 'response', job_id, output_text: result.text, usage: result.usage });
        const credits = weightTokens(result.usage.completion_tokens, model.sizeBytes);
        await ledger.recordServed(peerId, credits);
        onServed({ peer_id: peerId, credits });
      } catch (e) {
        this.send({ type: 'response', job_id, error: e.message });
      }
    }
  };
}
