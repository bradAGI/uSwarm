// Escaping for the HTML the page writes as strings: every value interpolated into markup goes
// through `esc`, in text and in quoted attributes alike.
const HTML_ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

// Safe for both text and quoted-attribute contexts.
export const esc = value => String(value ?? '').replace(/[&<>"']/g, c => HTML_ESCAPES[c]);
