// Requests, replies and prices as the tests sample them, and the peer parser as they probe it.
import { Reply, parseMessage as parsePeerMessage, wireDeltas } from '../../src/shared/protocol/protocol.ts';

// The parser as these tests probe it: any input, and its fields read back whatever its type,
// so typed loosely on purpose. The node itself works with the typed PeerMessage.
export const parseMessage = (json: string): any => parsePeerMessage(json);

export const samplePrice = (random, most = 5e6) => ({ input: 1 + Math.floor(random() * most), output: 1 + Math.floor(random() * most) });

const TEXT_PIECES = ['the', 'a', 'story', 'Once upon a time', '.', ' ', '\n', '\t', '    ', ' '.repeat(40), '。', '\u{1F642}', 'ß', ' ', '{"k": 1}', '\uD800'];
export const sampleText = random =>
  Array.from({ length: Math.floor(random() * 40) }, () => TEXT_PIECES[Math.floor(random() * TEXT_PIECES.length)]).join('');

export const PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
export const TOOLS = [{ type: 'function', function: { name: 'get_weather', description: 'The weather in a city', parameters: { type: 'object', properties: { city: { type: 'string' } } } } }];

// A reply of text, tool calls or both, as the pieces an engine streams it in.
export function sampleDeltas(random) {
  const deltas = [];
  if (random() < 0.7) deltas.push({ text: sampleText(random) });
  for (let index = 0; random() < 0.4 && index < 3; index++) {
    deltas.push({ tool_call: { index, id: `call_${index}`, name: 'get_weather' } }, { tool_call: { index, arguments: sampleText(random) } });
  }
  return deltas.filter(delta => delta.text !== '');
}

export const replyOf = deltas => {
  const reply = new Reply();
  for (const delta of deltas) reply.add(delta);
  return reply;
};

// A reply as the asking side puts it together: the provider's pieces cut to what the wire takes, each parsed on arrival.
export const replyOverTheWire = deltas => replyOf(deltas.flatMap(wireDeltas).map(delta => {
  const { type, job_id, ...parsed } = parseMessage(JSON.stringify({ type: 'fragment', job_id: 'j', ...delta }));
  return parsed;
}));

const CHAT = [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hello' }];
export const CHAT_REQUEST = { kind: 'chat', messages: CHAT, max_tokens: 5 };
export const PRICE = { input: 1, output: 4 };
export const REQUEST = { type: 'request', job_id: 'j', model_id: 'm', price: PRICE, nonce: 'n', request: CHAT_REQUEST };
// A request that uses every field a chat may carry, each in its own shape.
export const FULL_CHAT = {
  kind: 'chat',
  messages: [
    { role: 'system', content: [{ type: 'text', text: 'Be brief.' }] },
    { role: 'user', content: [{ type: 'text', text: 'Weather in this city?' }, { type: 'image_url', image_url: { url: PIXEL, detail: 'low' } }] },
    { role: 'assistant', content: null, tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } }] },
    { role: 'tool', content: '18 C', tool_call_id: 'call_1' },
  ],
  max_tokens: 64,
  temperature: 0.7, top_p: 0.9, frequency_penalty: 0.5, presence_penalty: -0.5, seed: 42, stop: ['\n\n'],
  tools: TOOLS, tool_choice: { type: 'function', function: { name: 'get_weather' } }, parallel_tool_calls: false,
  response_format: { type: 'json_schema', json_schema: { name: 'weather', schema: { type: 'object' }, strict: true } },
};
