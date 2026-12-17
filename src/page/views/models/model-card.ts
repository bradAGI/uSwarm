// Models › details pane › Card: the model card (README.md) kept with a model's files, the card the
// node reads its license from, drawn through the chat's own Markdown (src/shared/ui/markdown.ts),
// which escapes every character and writes only its fixed tags.
import { markdownBlocks } from '../../shared/ui/markdown.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { fetchModelCard } from '../../store/actions/models.ts';
import { emptyState } from '../../components/empty-state.ts';

// The YAML front matter a card opens with: read by the node for the license, not drawn as text.
const FRONT_MATTER = /^﻿?---\r?\n[\s\S]*?\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|$)/;

// A card's text without its front matter.
export const cardBody = (text: string) => text.replace(FRONT_MATTER, '').trim();

// What was asked for each model's card, by model id: being asked, its text, or why there is none.
const cards = new Map<string, { loading: boolean; text?: string; truncated?: boolean; error?: string }>();

// Whether the Card tab has anything to show for a row: a model of its own with a folder in the models folder.
export const mayHaveCard = row => Boolean(row?.local && !row.listing && row.local_path && row.model_id);

// The Card tab for `row`. The first time a model is shown its card is asked for, and `redraw` is
// called when it arrives.
export function cardPanel(row, redraw: () => void) {
  if (!mayHaveCard(row)) return emptyState('Only models with files in your models folder carry a card here.', { iconName: 'info', headline: 'No card' });
  const card = cards.get(row.model_id);
  if (!card) {
    cards.set(row.model_id, { loading: true });
    fetchModelCard(row.model_id)
      .then(answer => cards.set(row.model_id, { loading: false, text: answer.text, truncated: answer.truncated }))
      .catch(err => cards.set(row.model_id, { loading: false, error: err.message }))
      .finally(redraw);
  }
  if (!card || card.loading) return emptyState('Reading the model card…');
  if (card.error) return emptyState(card.error, { iconName: 'info', headline: 'No card' });
  const body = cardBody(card.text ?? '');
  if (!body) return emptyState('The card states only its metadata.', { iconName: 'info', headline: 'Empty card' });
  const cut = card.truncated ? `<p class="hint">${esc('Only the first 256 KB of the card are shown.')}</p>` : '';
  return `<div class="md model-card">${markdownBlocks(body).join('')}</div>${cut}`;
}

// Forgets the cards read, so that each is read again when next shown (after a download or a deletion).
export const forgetCards = () => cards.clear();
