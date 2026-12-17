// What each license says about serving a model to other people, keyed by the license
// a model declares: the `license` of its model card or the `general.license` of its
// GGUF file, and for the id `other` the `license_name` beside it. Nothing here is
// keyed by a model: a model is under whatever license it says it is under.
//
// `paid_serving`: may the owner charge third parties for inference from the model?
// `sharing`: may the owner serve third parties for free?
// Each is 'allowed', 'forbidden' or 'unknown'. 'allowed' means the license grants
// it, subject to `conditions`. 'unknown' also covers a license that grants it only
// after a step taken with the licensor or only to owners in some countries.
//
// To add a license: read its text, add an entry under the id that models declare
// for it, with `text_url` where the terms were read. A name that different
// publishers use for different texts (`modified-mit`, `deepseek`) cannot be an
// entry. A license nobody has read is left out, which makes it unknown.
//
// The terms were read at `text_url` on 2026-11-19, and the ids were checked against
// the cards of the publishers' own repositories on the same day.

const HF = 'https://huggingface.co';
const LLAMA = 'https://raw.githubusercontent.com/meta-llama/llama-models/main/models';

const KEEP_NOTICES = 'Keep the license and copyright notices with any copy of the weights you pass on';
const LLAMA_USER_CAP = 'Request a license from Meta above 700 million monthly active users';
const BUILT_WITH_LLAMA = 'Display "Built with Llama" on a related website, interface or documentation';
const NOT_IN_EU = 'not licensed to individuals domiciled in, or companies based in, the European Union';

export const PERMISSIONS = ['allowed', 'forbidden', 'unknown'];

// The id a model declares when its license is not one the hub knows; its name is then the key.
const NAMED_ELSEWHERE = 'other';

const GEMMA = {
  name: 'Gemma Terms of Use',
  paid_serving: 'allowed',
  sharing: 'allowed',
  conditions: [
    'Make the use restrictions in section 3.2 of the Gemma Terms of Use binding on the people you serve, and tell them the model is subject to them',
    'Follow the Gemma Prohibited Use Policy',
  ],
  text_url: 'https://ai.google.dev/gemma/terms',
};

export const LICENSE_TERMS = {
  'apache-2.0': {
    name: 'Apache-2.0',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: [KEEP_NOTICES],
    // The official text: many publishers use this license, and a link to one of them would
    // tell the owner of an unrelated model that its terms came from there.
    text_url: 'https://www.apache.org/licenses/LICENSE-2.0',
  },
  mit: {
    name: 'MIT',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: [KEEP_NOTICES],
    text_url: 'https://opensource.org/license/mit',
  },
  llama2: {
    name: 'Llama 2 Community License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Follow the Llama 2 Acceptable Use Policy', LLAMA_USER_CAP],
    text_url: `${LLAMA}/llama2/LICENSE`,
  },
  llama3: {
    name: 'Meta Llama 3 Community License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Display "Built with Meta Llama 3" on a related website, interface or documentation', 'Follow the Meta Llama 3 Acceptable Use Policy', LLAMA_USER_CAP],
    text_url: `${LLAMA}/llama3/LICENSE`,
  },
  'llama3.1': {
    name: 'Llama 3.1 Community License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: [BUILT_WITH_LLAMA, 'Follow the Llama 3.1 Acceptable Use Policy', LLAMA_USER_CAP],
    text_url: `${LLAMA}/llama3_1/LICENSE`,
  },
  // Text and vision models declare this one id, and its use policy withholds the
  // multimodal ones from the European Union; which kind a model is, the id does not say.
  'llama3.2': {
    name: 'Llama 3.2 Community License',
    paid_serving: 'unknown',
    sharing: 'unknown',
    conditions: [
      `The license allows serving, except that multimodal Llama 3.2 models are ${NOT_IN_EU}`,
      BUILT_WITH_LLAMA,
      'Follow the Llama 3.2 Acceptable Use Policy',
      LLAMA_USER_CAP,
    ],
    text_url: `${LLAMA}/llama3_2/USE_POLICY.md`,
  },
  'llama3.3': {
    name: 'Llama 3.3 Community License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: [BUILT_WITH_LLAMA, 'Follow the Llama 3.3 Acceptable Use Policy', LLAMA_USER_CAP],
    text_url: `${LLAMA}/llama3_3/LICENSE`,
  },
  llama4: {
    name: 'Llama 4 Community License',
    paid_serving: 'unknown',
    sharing: 'unknown',
    conditions: [
      `The license allows serving, except that the models are ${NOT_IN_EU}`,
      BUILT_WITH_LLAMA,
      'Follow the Llama 4 Acceptable Use Policy',
      LLAMA_USER_CAP,
    ],
    text_url: `${LLAMA}/llama4/USE_POLICY.md`,
  },
  gemma: GEMMA,
  'gemma-terms-of-use': GEMMA,
  'cc-by-nc-4.0': {
    name: 'CC-BY-NC-4.0',
    paid_serving: 'forbidden',
    sharing: 'allowed',
    conditions: ['Non-commercial use only', 'Credit the model\'s author'],
    text_url: 'https://creativecommons.org/licenses/by-nc/4.0/legalcode',
  },
  mrl: {
    name: 'Mistral Research License',
    paid_serving: 'forbidden',
    sharing: 'unknown',
    conditions: ['Research purposes only; anything meant to earn revenue needs a commercial license from Mistral AI'],
    text_url: 'https://mistral.ai/static/licenses/MRL-0.1.md',
  },
  mnpl: {
    name: 'Mistral Non-Production License',
    paid_serving: 'forbidden',
    sharing: 'forbidden',
    conditions: ['Testing, research, personal and evaluation use only, away from end users'],
    text_url: 'https://mistral.ai/static/licenses/MNPL-0.1.md',
  },
  // Read on 2026-12-17 from mistralai/NemoChonk-Nano-95B-A7B-Preview/LICENSE.md. Section 2:
  // whoever operates a "Model as a Service business" (giving third parties inference or
  // post-training access via API or hosted endpoints with meaningful control over inputs or
  // parameters) or exceeds US$1 billion in annual revenue needs a separate commercial license
  // from Mistral before using the Model for any purpose. Selling it is therefore not granted
  // here, and serving peers on the public network is unknown (not plainly a MaaS business, nor
  // plainly exempt), while private groups remain allowed.
  'mistral-5-ecosystem-open-weight-license': {
    name: 'Mistral 5 Ecosystem Open-Weight License',
    paid_serving: 'forbidden',
    sharing: 'unknown',
    conditions: [
      'Operating a Model as a Service business or exceeding US$1 billion in annual revenue needs a separate commercial license from Mistral',
      KEEP_NOTICES,
    ],
    text_url: `${HF}/mistralai/NemoChonk-Nano-95B-A7B-Preview/raw/main/LICENSE.md`,
  },
  'tongyi-qianwen': {
    name: 'Tongyi Qianwen License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Request a license from Alibaba Cloud above 100 million monthly active users', KEEP_NOTICES],
    text_url: `${HF}/Qwen/Qwen2-72B-Instruct/raw/main/LICENSE`,
  },
  qwen: {
    name: 'Qwen License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Request a license from Alibaba Cloud above 100 million monthly active users', KEEP_NOTICES],
    text_url: `${HF}/Qwen/Qwen2.5-72B-Instruct/raw/main/LICENSE`,
  },
  'qwen-research': {
    name: 'Qwen Research License',
    paid_serving: 'forbidden',
    sharing: 'unknown',
    conditions: ['Research and evaluation only; commercial use needs a license from Alibaba Cloud'],
    text_url: `${HF}/Qwen/Qwen2.5-3B-Instruct/raw/main/LICENSE`,
  },
  // Read on 2026-12-02 (blob 9557a89, last changed in commit 34567a4). Clause 2: whoever
  // "conducts a Model as a Service ... business" needs "a separate license from Qwen before
  // Using the Software ... for any commercial purpose", and Model as a Service is "giving a
  // third party access to language model inference ... via API ... in a manner that allows
  // such third parties to exercise meaningful control over the inputs, parameters", which is
  // what serving a peer is. Selling it is therefore not granted here, as with `qwen-research`.
  // Serving peers for credit is not plainly a business or a commercial purpose, nor plainly
  // not one, so sharing is unknown. Clause 1 sets the notice and the naming conditions.
  'qwen-community-1.0': {
    name: 'Qwen Community License 1.0',
    paid_serving: 'forbidden',
    sharing: 'unknown',
    conditions: [
      'Serving inference to third parties for any commercial purpose needs a separate license from Qwen',
      'Display the model\'s name prominently in a commercial product or service above 100 million monthly active users or US$20 million monthly revenue',
      KEEP_NOTICES,
    ],
    text_url: `${HF}/Qwen/Qwen3.8-Flash-Next/raw/main/LICENSE`,
  },
  'lfm1.0': {
    name: 'LFM Open License v1.0',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Commercial use is not licensed to an organization with $10 million or more in annual revenue', KEEP_NOTICES],
    text_url: `${HF}/LiquidAI/LFM2-1.2B/raw/main/LICENSE`,
  },
  'kimi-k3': {
    name: 'Kimi K3 License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Serving third parties commercially needs an agreement with Moonshot AI above $20 million in revenue over 12 months', KEEP_NOTICES],
    text_url: `${HF}/moonshotai/Kimi-K3/raw/main/LICENSE`,
  },
};

// What is said of a model that declares no license, or one nobody has read. Callers treat unknown as "not for sale".
export const UNKNOWN_TERMS = Object.freeze({
  license: 'unknown',
  paid_serving: 'unknown',
  sharing: 'unknown',
  conditions: Object.freeze([]),
  text_url: null,
});

// The key a declared license is looked up by, and what a peer is told the model is under:
// the id, or for the id `other` the name beside it. Null when the model declares neither.
export function licenseKey(license) {
  const declared = license?.id === NAMED_ELSEWHERE ? license.name : license?.id;
  return typeof declared === 'string' && declared.trim() ? declared.trim().toLowerCase() : null;
}

// What the license a model declares allows. `license` is the { id, name, link } of
// the model's facts, or null.
export function termsOf(license) {
  const key = licenseKey(license) ?? '';
  if (!Object.hasOwn(LICENSE_TERMS, key)) return UNKNOWN_TERMS;
  const { name, ...terms } = LICENSE_TERMS[key];
  return { license: name, ...terms };
}
