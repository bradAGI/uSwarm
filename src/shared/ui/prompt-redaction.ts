// Local secret & PII scanner and reversible placeholder redactor for off-device chats.
// Runs entirely in the browser/caller before messages leave the device; placeholder mappings
// stay in local memory for the turn and are restored locally in the displayed reply.

export type FindingSeverity = 'secret' | 'pii';

export interface RedactionFinding {
  kind: string;
  label: string;
  severity: FindingSeverity;
  value: string;
  preview: string;
  start: number;
  end: number;
}

interface PatternRule {
  kind: string;
  label: string;
  severity: FindingSeverity;
  pattern: RegExp;
  group?: number;
  verify?: (value: string) => boolean;
}

function passesLuhn(raw: string): boolean {
  const digits = raw.replace(/\D/g, '');
  if (digits.length < 13 || digits.length > 19) return false;
  let sum = 0;
  let alt = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    let n = digits.charCodeAt(i) - 48;
    if (alt) {
      n *= 2;
      if (n > 9) n -= 9;
    }
    sum += n;
    alt = !alt;
  }
  return sum % 10 === 0;
}

const RULES: PatternRule[] = [
  {
    kind: 'PRIVATE_KEY',
    label: 'Private key block',
    severity: 'secret',
    pattern: /-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+PRIVATE KEY-----/g,
  },
  {
    kind: 'DB_URL',
    label: 'Database URL with credentials',
    severity: 'secret',
    pattern: /\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|amqps):\/\/[^:\s/@]+:[^@\s/]+@[^\s"'<>]+/g,
  },
  {
    kind: 'API_KEY',
    label: 'API key',
    severity: 'secret',
    pattern: /\b(?:sk-ant-[A-Za-z0-9_-]{16,}|sk-(?:proj-|live-|test-|uswarm-)?[A-Za-z0-9_-]{20,})\b/g,
  },
  {
    kind: 'GITHUB_TOKEN',
    label: 'GitHub token',
    severity: 'secret',
    pattern: /\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b/g,
  },
  {
    kind: 'AWS_KEY',
    label: 'AWS access key',
    severity: 'secret',
    pattern: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g,
  },
  {
    kind: 'GOOGLE_KEY',
    label: 'Google API key',
    severity: 'secret',
    pattern: /\bAIza[0-9A-Za-z_-]{35}\b/g,
  },
  {
    kind: 'SLACK_TOKEN',
    label: 'Slack token',
    severity: 'secret',
    pattern: /\bxox[baprs]-[0-9A-Za-z-]{10,}\b/g,
  },
  {
    kind: 'HF_TOKEN',
    label: 'Hugging Face token',
    severity: 'secret',
    pattern: /\bhf_[A-Za-z0-9]{24,}\b/g,
  },
  {
    kind: 'JWT',
    label: 'JWT bearer token',
    severity: 'secret',
    pattern: /\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g,
  },
  {
    kind: 'SECRET',
    label: 'Password or secret value',
    severity: 'secret',
    pattern: /\b(?:password|passwd|pwd|api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)\s*(?:=|:|\bis\b)\s*["']?([^\s"'`<>[\]{},;]{8,})["']?/gi,
    group: 1,
    verify: v => !/^\[[A-Z_]+_\d+\]$/.test(v),
  },
  {
    kind: 'SSN',
    label: 'Social Security Number',
    severity: 'pii',
    pattern: /\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b/g,
  },
  {
    kind: 'CARD',
    label: 'Payment card number',
    severity: 'pii',
    // 13 to 19 digits, single spaces or dashes between them, ending on a digit, so that redacting a
    // card leaves the space after it.
    pattern: /\b\d(?:[ -]?\d){12,18}\b/g,
    verify: passesLuhn,
  },
  {
    kind: 'EMAIL',
    label: 'Email address',
    severity: 'pii',
    pattern: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g,
  },
  {
    kind: 'PHONE',
    label: 'Phone number',
    severity: 'pii',
    pattern: /(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}\b/g,
  },
];

function maskPreview(value: string, kind: string): string {
  if (kind === 'PRIVATE_KEY') return '-----BEGIN … PRIVATE KEY-----';
  if (value.length <= 8) return `${value.slice(0, 2)}…`;
  return `${value.slice(0, 4)}…${value.slice(-3)}`;
}

// Finds non-overlapping secrets and PII in `text`, prioritizing earlier / higher-specificity rules.
export function scanSensitiveText(text: string): RedactionFinding[] {
  if (!text) return [];
  const raw: RedactionFinding[] = [];
  for (const rule of RULES) {
    const re = new RegExp(rule.pattern.source, rule.pattern.flags);
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      const value = rule.group ? m[rule.group] : m[0];
      if (!value) continue;
      if (rule.verify && !rule.verify(value)) continue;
      const start = rule.group ? m.index + m[0].indexOf(value) : m.index;
      const end = start + value.length;
      raw.push({
        kind: rule.kind,
        label: rule.label,
        severity: rule.severity,
        value,
        preview: maskPreview(value, rule.kind),
        start,
        end,
      });
    }
  }
  raw.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
  const accepted: RedactionFinding[] = [];
  let cursor = 0;
  for (const item of raw) {
    if (item.start < cursor) continue;
    accepted.push(item);
    cursor = item.end;
  }
  return accepted;
}

// Replaces every detected secret/PII across `messages` with consistent placeholders (`[API_KEY_1]`,
// `[EMAIL_1]`, ...), returning the redacted copy, placeholder->original map, and unique findings.
export function redactMessages<T extends { role: string; content: string }>(messages: readonly T[]): {
  messages: T[];
  map: Map<string, string>;
  findings: RedactionFinding[];
} {
  const valueToPlaceholder = new Map<string, string>();
  const map = new Map<string, string>();
  const counters = new Map<string, number>();
  const findings: RedactionFinding[] = [];
  const seenValues = new Set<string>();

  const redacted = messages.map(message => {
    const hits = scanSensitiveText(message.content);
    if (!hits.length) return message;
    let out = '';
    let pos = 0;
    for (const hit of hits) {
      let placeholder = valueToPlaceholder.get(hit.value);
      if (!placeholder) {
        const next = (counters.get(hit.kind) ?? 0) + 1;
        counters.set(hit.kind, next);
        placeholder = `[${hit.kind}_${next}]`;
        valueToPlaceholder.set(hit.value, placeholder);
        map.set(placeholder, hit.value);
      }
      if (!seenValues.has(hit.value)) {
        seenValues.add(hit.value);
        findings.push(hit);
      }
      out += message.content.slice(pos, hit.start) + placeholder;
      pos = hit.end;
    }
    out += message.content.slice(pos);
    return { ...message, content: out };
  });

  return { messages: redacted, map, findings };
}

// Restores placeholders produced by `redactMessages` back to their original values locally.
export function restoreRedactedText(text: string, map: ReadonlyMap<string, string>): string {
  if (!text || !map.size) return text;
  return text.replace(/\[[A-Z_]+_\d+\]/g, token => map.get(token) ?? token);
}
