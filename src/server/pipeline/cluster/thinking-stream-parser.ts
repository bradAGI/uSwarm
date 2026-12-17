// Splits a reasoning model's streamed text into its reasoning and its answer.

const THINK_OPEN_TAGS = ['<think>', '<|thought|>', '[THINK]'];
const THINK_CLOSE_TAGS = ['</think>', '</|thought|>', '[/THINK]'];

function partialTagSuffixLength(text: string, tags: string[]): number {
  let hold = 0;
  for (const tag of tags) {
    const maxLen = Math.min(text.length, tag.length - 1);
    for (let n = maxLen; n > hold; n--) {
      if (tag.startsWith(text.slice(text.length - n))) {
        hold = n;
        break;
      }
    }
  }
  return hold;
}

function findEarliestTag(text: string, tags: string[]): { idx: number; tag: string } | null {
  let bestIdx = -1;
  let bestTag = '';
  for (const tag of tags) {
    const idx = text.indexOf(tag);
    if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
      bestIdx = idx;
      bestTag = tag;
    }
  }
  return bestIdx === -1 ? null : { idx: bestIdx, tag: bestTag };
}

// Streaming splitter for reasoning models (<think>...</think> or prompts that open <think> before generation).
export class ThinkingStreamParser {
  inThinking: boolean;
  pending: string;
  trimLead: boolean;
  content: string;
  reasoning: string;

  constructor(startsInThinking: boolean = false) {
    this.inThinking = Boolean(startsInThinking);
    this.pending = '';
    this.trimLead = false;
    this.content = '';
    this.reasoning = '';
  }

  #takeContent(str: string): string {
    if (!str) return '';
    let out = str;
    if (this.trimLead) {
      out = out.replace(/^[\r\n]+/, '');
      if (out.length > 0) this.trimLead = false;
    }
    this.content += out;
    return out;
  }

  #takeReasoning(str: string): string {
    if (!str) return '';
    this.reasoning += str;
    return str;
  }

  push(chunk: string): { content: string; reasoning: string } {
    if (!chunk) return { content: '', reasoning: '' };
    this.pending += chunk;
    let content = '';
    let reasoning = '';
    while (this.pending.length > 0) {
      if (this.inThinking) {
        const hit = findEarliestTag(this.pending, THINK_CLOSE_TAGS);
        if (hit) {
          reasoning += this.#takeReasoning(this.pending.slice(0, hit.idx));
          this.pending = this.pending.slice(hit.idx + hit.tag.length);
          this.inThinking = false;
          this.trimLead = true;
          continue;
        }
        const hold = partialTagSuffixLength(this.pending, THINK_CLOSE_TAGS);
        reasoning += this.#takeReasoning(this.pending.slice(0, this.pending.length - hold));
        this.pending = hold ? this.pending.slice(this.pending.length - hold) : '';
        break;
      }
      const hit = findEarliestTag(this.pending, THINK_OPEN_TAGS);
      if (hit) {
        content += this.#takeContent(this.pending.slice(0, hit.idx));
        this.pending = this.pending.slice(hit.idx + hit.tag.length);
        this.inThinking = true;
        this.trimLead = false;
        continue;
      }
      const hold = partialTagSuffixLength(this.pending, THINK_OPEN_TAGS);
      content += this.#takeContent(this.pending.slice(0, this.pending.length - hold));
      this.pending = hold ? this.pending.slice(this.pending.length - hold) : '';
      break;
    }
    return { content, reasoning };
  }

  flush(): { content: string; reasoning: string } {
    if (!this.pending) return { content: '', reasoning: '' };
    const tail = this.pending;
    this.pending = '';
    return this.inThinking
      ? { content: '', reasoning: this.#takeReasoning(tail) }
      : { content: this.#takeContent(tail), reasoning: '' };
  }
}
