// Reads a server-sent-events body in the OpenAI streaming format: one JSON
// document per `data:` line. Yields each document as it completes, skipping
// comments and the closing `[DONE]`, until the body ends.
const DATA_PREFIX = 'data:';
const DONE = '[DONE]';

export async function* sseEvents(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let unfinished = '';
  let done = false;
  try {
    for (;;) {
      const chunk = await reader.read();
      done = chunk.done;
      // A last line without a newline still counts once the body has ended.
      const lines = (unfinished + (done ? `${decoder.decode()}\n` : decoder.decode(chunk.value, { stream: true }))).split('\n');
      unfinished = lines.pop();
      for (const line of lines) {
        if (!line.startsWith(DATA_PREFIX)) continue;
        const data = line.slice(DATA_PREFIX.length).trim();
        if (data && data !== DONE) yield JSON.parse(data);
      }
      if (done) return;
    }
  } finally {
    if (!done) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
