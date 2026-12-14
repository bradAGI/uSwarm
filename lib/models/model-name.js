// What a model is called where people see it: by what the node knows it is, never by what its
// engine happens to call it. The engine's id is still what the API asks for, so it is given
// beside the name wherever the two differ. Pure, so the page and the tests name a model alike.
import { fetchOf } from './standard-copy.js';

// A model's name as its title and the publisher in front of it ("Qwen/Qwen3-0.6B"), or no publisher.
export function titleOf(name) {
  const cut = name.lastIndexOf('/');
  return cut === -1 ? { title: name, publisher: null } : { title: name.slice(cut + 1), publisher: name.slice(0, cut) };
}

const fromRepository = (repo, stated) => ({ ...titleOf(repo), full: repo, stated });
const whole = name => ({ title: name, publisher: null, full: name, stated: false });

// The name to show a model by, from a local model's facts or a network model's claims:
// `{ title, publisher, full, stated, served_as }`. In order: the repository its own file or card
// says its weights were converted from; the repository it is served straight from (an
// `hf-revision` fingerprint, written as its engine serves it where known); the repository its
// owner stated (`stated`, since nothing ties the weights to it but their word); the name it
// declares; and only then its engine's id. A declared name or an id is never split, since
// neither is a repository. `served_as` is the engine's id where it differs from the name shown.
export function modelName({ name, converted_from, source_stated, repository, fingerprint, declared_name }) {
  const served = repository ?? (fingerprint ? fetchOf(fingerprint)?.repo : null);
  const shown = (converted_from && !source_stated && fromRepository(converted_from, false))
    || (served && fromRepository(served, false))
    || (converted_from && fromRepository(converted_from, true))
    || whole(declared_name ?? name);
  return { ...shown, served_as: shown.full === name ? null : name };
}
