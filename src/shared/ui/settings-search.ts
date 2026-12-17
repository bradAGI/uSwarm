// What Settings' search box matches: a setting matches when every word typed is in its label or
// its help text, in any case and order. Pure, so the page and the tests read a query the same way.

// The words of a query, in lowercase, each once; none for a query of spaces.
export const searchTerms = (query: string): string[] => [...new Set(query.toLowerCase().split(/\s+/).filter(Boolean))];

// Whether `text` holds every one of `terms`; anything matches no terms at all.
export const matchesSearch = (text: string, terms: string[]): boolean => {
  const haystack = text.toLowerCase().replace(/\s+/g, ' ');
  return terms.every(term => haystack.includes(term));
};
