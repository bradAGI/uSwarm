// Client for any OpenAI-compatible inference server: Ollama, vLLM, llama-server, LM Studio.
const TEMPERATURE = 0; // the network's deterministic policy, as in the browser app

const isTokenCount = value => Number.isInteger(value) && value >= 0;

export class Upstream {
  #baseUrl;
  #model;
  #apiKey;

  constructor({ baseUrl, model, apiKey }) {
    this.#baseUrl = baseUrl.replace(/\/+$/, '');
    this.#model = model;
    this.#apiKey = apiKey;
  }

  async #request(path, body) {
    const headers = { 'Content-Type': 'application/json' };
    if (this.#apiKey) headers.Authorization = `Bearer ${this.#apiKey}`;
    const response = await fetch(this.#baseUrl + path, {
      method: body ? 'POST' : 'GET',
      headers,
      body: body && JSON.stringify(body),
    });
    const text = await response.text();
    if (!response.ok) throw new Error(`Inference server answered ${response.status}: ${text.slice(0, 300)}`);
    return JSON.parse(text);
  }

  // Fails fast at startup instead of on the first peer request.
  async assertServesModel() {
    const { data } = await this.#request('/models');
    const available = data.map(model => model.id);
    if (!available.includes(this.#model)) {
      throw new Error(`The inference server does not serve "${this.#model}". It serves: ${available.join(', ') || 'nothing'}`);
    }
  }

  async chat(messages, maxTokens) {
    const completion = await this.#request('/chat/completions', {
      model: this.#model,
      messages,
      max_tokens: maxTokens,
      temperature: TEMPERATURE,
    });
    const { completion_tokens, prompt_tokens } = completion.usage ?? {};
    if (!isTokenCount(completion_tokens) || !isTokenCount(prompt_tokens)) {
      throw new Error('The inference server did not report token usage');
    }
    return { text: completion.choices[0].message.content ?? '', usage: { completion_tokens, prompt_tokens } };
  }
}
