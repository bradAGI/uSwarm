// What each model's license says about serving it to other people. This is the
// only place to edit when a license changes or a model appears.
//
// `paid_serving`: may the owner charge third parties for inference from the model?
// `sharing`: may the owner serve third parties for free?
// Each is 'allowed', 'forbidden' or 'unknown'. 'allowed' means the license grants
// it, subject to `conditions`. 'unknown' also covers a license that grants it only
// after a step taken with the licensor (registering, a separate agreement) or only
// to owners in some countries: the owner settles those with an override.
//
// Every entry was read at `source_url` on the date in `verified_on`. A license or a
// model that was not read is left out, which makes it unknown.

const HF = 'https://huggingface.co';
const HF_CARD = `${HF}/api/models`;
const LLAMA = 'https://raw.githubusercontent.com/meta-llama/llama-models/main/models';

const KEEP_NOTICES = 'Keep the license and copyright notices with any copy of the weights you pass on';
const LLAMA_USER_CAP = 'Request a license from Meta above 700 million monthly active users';
const BUILT_WITH_LLAMA = 'Display "Built with Llama" on a related website, interface or documentation';

// `text_url` is where the terms themselves were read.
export const LICENSES = {
  'apache-2.0': {
    name: 'Apache-2.0',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: [KEEP_NOTICES],
    text_url: `${HF}/Qwen/Qwen3.8-27B/raw/main/LICENSE`,
  },
  mit: {
    name: 'MIT',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: [KEEP_NOTICES],
    text_url: `${HF}/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/LICENSE`,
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
  'llama3.2': {
    name: 'Llama 3.2 Community License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: [BUILT_WITH_LLAMA, 'Follow the Llama 3.2 Acceptable Use Policy', LLAMA_USER_CAP],
    text_url: `${LLAMA}/llama3_2/LICENSE`,
  },
  'llama3.2-multimodal': {
    name: 'Llama 3.2 Community License',
    paid_serving: 'unknown',
    sharing: 'unknown',
    conditions: [
      'Not licensed to individuals domiciled in, or companies based in, the European Union; elsewhere the license allows serving',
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
      'Not licensed to individuals domiciled in, or companies based in, the European Union; elsewhere the license allows serving',
      BUILT_WITH_LLAMA,
      'Follow the Llama 4 Acceptable Use Policy',
      LLAMA_USER_CAP,
    ],
    text_url: `${LLAMA}/llama4/USE_POLICY.md`,
  },
  gemma: {
    name: 'Gemma Terms of Use',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: [
      'Make the use restrictions in section 3.2 of the Gemma Terms of Use binding on the people you serve, and tell them the model is subject to them',
      'Follow the Gemma Prohibited Use Policy',
    ],
    text_url: 'https://ai.google.dev/gemma/terms',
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
  'mistral-ecosystem': {
    name: 'Mistral Ecosystem Open-Weight License',
    paid_serving: 'forbidden',
    sharing: 'unknown',
    conditions: ['Giving third parties access for a commercial purpose needs a separate license from Mistral AI'],
    text_url: `${HF}/mistralai/Mistral-Large-4-1T-A52B/raw/main/LICENSE`,
  },
  'mistral-modified-mit': {
    name: 'Mistral Modified MIT License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Not licensed to you if your company or employer has more than $20 million in monthly revenue', KEEP_NOTICES],
    text_url: `${HF}/mistralai/Devstral-2-123B-Instruct-2512/raw/main/LICENSE`,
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
  'qwen-community-1.0': {
    name: 'Qwen Community License 1.0',
    paid_serving: 'forbidden',
    sharing: 'unknown',
    conditions: ['Giving third parties access to inference for a commercial purpose needs a separate license from Qwen'],
    text_url: `${HF}/Qwen/Qwen3.8-Flash-Next/raw/main/LICENSE`,
  },
  'deepseek-1.0': {
    name: 'DeepSeek License v1.0',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Make the use restrictions in the DeepSeek License binding on the people you serve', 'Give a copy of the license to anyone you pass the weights to'],
    text_url: `${HF}/deepseek-ai/deepseek-coder-6.7b-instruct/raw/main/LICENSE`,
  },
  'cc-by-nc-4.0': {
    name: 'CC-BY-NC-4.0',
    paid_serving: 'forbidden',
    sharing: 'allowed',
    conditions: ['Non-commercial use only', 'Credit the model\'s author'],
    text_url: 'https://creativecommons.org/licenses/by-nc/4.0/legalcode',
  },
  'lfm-1.0': {
    name: 'LFM Open License v1.0',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Commercial use is not licensed to an organization with $10 million or more in annual revenue', KEEP_NOTICES],
    text_url: `${HF}/LiquidAI/LFM2-1.2B/raw/main/LICENSE`,
  },
  'kimi-modified-mit': {
    name: 'Kimi Modified MIT License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Display the model\'s name in your interface above 100 million monthly active users or $20 million in monthly revenue', KEEP_NOTICES],
    text_url: `${HF}/moonshotai/Kimi-K2.6/raw/main/LICENSE`,
  },
  'kimi-k3': {
    name: 'Kimi K3 License',
    paid_serving: 'allowed',
    sharing: 'allowed',
    conditions: ['Serving third parties commercially needs an agreement with Moonshot AI above $20 million in revenue over 12 months', KEEP_NOTICES],
    text_url: `${HF}/moonshotai/Kimi-K3/raw/main/LICENSE`,
  },
  'stability-community': {
    name: 'Stability AI Community License',
    paid_serving: 'unknown',
    sharing: 'allowed',
    conditions: ['Commercial use requires registering with Stability AI and ends at $1 million in annual revenue'],
    text_url: `${HF}/stabilityai/stablelm-2-1_6b/raw/main/LICENSE.md`,
  },
  'minimax-m2.7': {
    name: 'MiniMax M2.7 Non-Commercial License',
    paid_serving: 'forbidden',
    sharing: 'unknown',
    conditions: ['Commercial use needs prior written authorization from MiniMax'],
    text_url: 'https://raw.githubusercontent.com/MiniMax-AI/MiniMax-M2.7/main/LICENSE',
  },
};

// Tried in order against the model's own name in lowercase, without the publisher
// and without a .gguf ending; the first match wins. Patterns start at the beginning
// of the name and name their versions, so a derivative that only mentions a family
// and a version nobody has read both stay unknown. A family whose sizes differ in
// license ends with an entry without a license for the sizes that are not listed.
export const MODELS = [
  // Meta
  { family: 'llama2', match: /^(meta-)?llama-?2(?![.\d])/, license: 'llama2', source_url: `${LLAMA}/llama2/LICENSE`, verified_on: '2026-11-19' },
  { family: 'codellama', match: /^codellama/, license: 'llama2', source_url: `${HF}/codellama/CodeLlama-7b-Instruct-hf/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'llama3', match: /^(meta-)?llama-?3(?![.\d])/, license: 'llama3', source_url: `${LLAMA}/llama3/LICENSE`, verified_on: '2026-11-19' },
  { family: 'llama3.1', match: /^(meta-)?llama-?3\.1(?!\d)/, license: 'llama3.1', source_url: `${LLAMA}/llama3_1/LICENSE`, verified_on: '2026-11-19' },
  { family: 'llama3.2-vision', match: /^(meta-)?llama-?3\.2(?!\d).*(vision|[-:](11|90)b)/, license: 'llama3.2-multimodal', source_url: `${LLAMA}/llama3_2/USE_POLICY.md`, verified_on: '2026-11-19' },
  { family: 'llama3.2', match: /^(meta-)?llama-?3\.2(?!\d)/, license: 'llama3.2', source_url: `${LLAMA}/llama3_2/LICENSE`, verified_on: '2026-11-19' },
  { family: 'llama3.3', match: /^(meta-)?llama-?3\.3(?!\d)/, license: 'llama3.3', source_url: `${LLAMA}/llama3_3/LICENSE`, verified_on: '2026-11-19' },
  { family: 'llama4', match: /^(meta-)?llama-?4(?![.\d])/, license: 'llama4', source_url: `${LLAMA}/llama4/LICENSE`, verified_on: '2026-11-19' },

  // Google
  { family: 'gemma4', match: /^gemma-?4(?![.\d])/, license: 'apache-2.0', source_url: `${HF_CARD}/google/gemma-4-12B`, verified_on: '2026-11-19' },
  { family: 'gemma3', match: /^gemma-?3n?(?![.\d])/, license: 'gemma', source_url: `${HF_CARD}/google/gemma-3-4b-it`, verified_on: '2026-11-19' },
  { family: 'gemma2', match: /^gemma-?2(?![.\db])/, license: 'gemma', source_url: 'https://ai.google.dev/gemma/terms', verified_on: '2026-11-19' },
  { family: 'gemma', match: /^gemma(-1\.1)?(-(2b|7b)|:|$)/, license: 'gemma', source_url: 'https://ai.google.dev/gemma/terms', verified_on: '2026-11-19' },
  { family: 'codegemma', match: /^codegemma/, license: 'gemma', source_url: `${HF_CARD}/google/codegemma-7b-it`, verified_on: '2026-11-19' },
  { family: 'shieldgemma', match: /^shieldgemma/, license: 'gemma', source_url: `${HF_CARD}/google/shieldgemma-2b`, verified_on: '2026-11-19' },

  // Mistral AI
  { family: 'mistral-7b', match: /^mistral(-7b|:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Mistral-7B-Instruct-v0.3`, verified_on: '2026-11-19' },
  { family: 'mixtral', match: /^mixtral-8x(7|22)b|^mixtral(:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Mixtral-8x7B-Instruct-v0.1`, verified_on: '2026-11-19' },
  { family: 'mistral-nemo', match: /^mistral-nemo/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Mistral-Nemo-Instruct-2407`, verified_on: '2026-11-19' },
  { family: 'mistral-small', match: /^mistral-small(-instruct-2409|:22b)/, license: 'mrl', source_url: `${HF_CARD}/mistralai/Mistral-Small-Instruct-2409`, verified_on: '2026-11-19' },
  { family: 'mistral-small', match: /^mistral-small(-24b-instruct-2501|-?3\.[12](?!\d)|-4-|:24b)/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Mistral-Small-3.2-24B-Instruct-2506`, verified_on: '2026-11-19' },
  { family: 'mistral-small', match: /^mistral-small/, license: null },
  { family: 'mistral-large-4', match: /^mistral-large-4(?![.\d])/, license: 'mistral-ecosystem', source_url: `${HF}/mistralai/Mistral-Large-4-1T-A52B/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'mistral-large-3', match: /^mistral-large-3(?![.\d])/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Mistral-Large-3-675B-Instruct-2512`, verified_on: '2026-11-19' },
  { family: 'mistral-large', match: /^mistral-large(-instruct-24(07|11)|:|$)/, license: 'mrl', source_url: `${HF_CARD}/mistralai/Mistral-Large-Instruct-2411`, verified_on: '2026-11-19' },
  { family: 'mistral-medium-3.5', match: /^mistral-medium-3\.5(?!\d)/, license: 'mistral-modified-mit', source_url: `${HF}/mistralai/Mistral-Medium-3.5-128B/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'ministral-3', match: /^ministral-3(?![.\db])/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Ministral-3-8B-Instruct-2512`, verified_on: '2026-11-19' },
  { family: 'ministral', match: /^ministral-8b-instruct-2410/, license: 'mrl', source_url: `${HF_CARD}/mistralai/Ministral-8B-Instruct-2410`, verified_on: '2026-11-19' },
  { family: 'codestral', match: /^codestral(-22b|:|$)/, license: 'mnpl', source_url: `${HF_CARD}/mistralai/Codestral-22B-v0.1`, verified_on: '2026-11-19' },
  { family: 'codestral-mamba', match: /^mamba-codestral-7b/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Mamba-Codestral-7B-v0.1`, verified_on: '2026-11-19' },
  { family: 'mathstral', match: /^mathstral/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Mathstral-7B-v0.1`, verified_on: '2026-11-19' },
  { family: 'pixtral-12b', match: /^pixtral-12b/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Pixtral-12B-2409`, verified_on: '2026-11-19' },
  { family: 'pixtral-large', match: /^pixtral-large-instruct-2411/, license: 'mrl', source_url: `${HF_CARD}/mistralai/Pixtral-Large-Instruct-2411`, verified_on: '2026-11-19' },
  { family: 'devstral-2', match: /^devstral-2(?![.\d])/, license: 'mistral-modified-mit', source_url: `${HF}/mistralai/Devstral-2-123B-Instruct-2512/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'devstral-small', match: /^devstral(-small|:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Devstral-Small-2507`, verified_on: '2026-11-19' },
  { family: 'magistral-small', match: /^magistral(-small|:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}/mistralai/Magistral-Small-2509`, verified_on: '2026-11-19' },

  // Microsoft
  { family: 'phi', match: /^phi(-?(1|1[._]5|2|3|3\.5|4)(?![.\d])|:|$)/, license: 'mit', source_url: `${HF_CARD}/microsoft/phi-4`, verified_on: '2026-11-19' },

  // Alibaba
  { family: 'qwen2', match: /^qwen-?2[-:]72b/, license: 'tongyi-qianwen', source_url: `${HF}/Qwen/Qwen2-72B-Instruct/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'qwen2', match: /^qwen-?2[-:](0\.5|1\.5|7|57)b/, license: 'apache-2.0', source_url: `${HF_CARD}?author=Qwen&cardData=true`, verified_on: '2026-11-19' },
  { family: 'qwen2', match: /^qwen-?2(?![.\d])/, license: null },
  { family: 'qwen2.5', match: /^qwen-?2\.5(-coder)?[-:]3b/, license: 'qwen-research', source_url: `${HF_CARD}/Qwen/Qwen2.5-3B-Instruct`, verified_on: '2026-11-19' },
  { family: 'qwen2.5', match: /^qwen-?2\.5[-:]72b/, license: 'qwen', source_url: `${HF_CARD}/Qwen/Qwen2.5-72B-Instruct`, verified_on: '2026-11-19' },
  { family: 'qwen2.5', match: /^qwen-?2\.5(-coder)?[-:](0\.5|1\.5|7|14|32)b/, license: 'apache-2.0', source_url: `${HF_CARD}/Qwen/Qwen2.5-7B-Instruct`, verified_on: '2026-11-19' },
  { family: 'qwen2.5', match: /^qwen-?2\.5(?!\d)/, license: null },
  { family: 'qwq', match: /^qwq(-32b|:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}/Qwen/QwQ-32B`, verified_on: '2026-11-19' },
  { family: 'qwen3', match: /^qwen-?3(-coder(-next)?|-next)?([-:]\d|:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}/Qwen/Qwen3-8B`, verified_on: '2026-11-19' },
  { family: 'qwen3.5', match: /^qwen-?3\.5([-:]\d|:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}?author=Qwen&search=Qwen3.5&cardData=true`, verified_on: '2026-11-19' },
  { family: 'qwen3.6', match: /^qwen-?3\.6([-:]\d|:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}?author=Qwen&cardData=true`, verified_on: '2026-11-19' },
  { family: 'qwen3.8', match: /^qwen-?3\.8[-:]27b/, license: 'apache-2.0', source_url: `${HF}/Qwen/Qwen3.8-27B/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'qwen3.8', match: /^qwen-?3\.8-flash-next/, license: 'qwen-community-1.0', source_url: `${HF}/Qwen/Qwen3.8-Flash-Next/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'qwen3.8', match: /^qwen-?3\.8(?!\d)/, license: null },

  // DeepSeek
  { family: 'deepseek-r1', match: /^deepseek-r1(?![.\d])/, license: 'mit', source_url: `${HF_CARD}/deepseek-ai/DeepSeek-R1`, verified_on: '2026-11-19' },
  { family: 'deepseek-v3', match: /^deepseek-v3(-0324|\.[12])(?!\d)/, license: 'mit', source_url: `${HF_CARD}?author=deepseek-ai&cardData=true`, verified_on: '2026-11-19' },
  { family: 'deepseek-v3', match: /^deepseek-v3(-base)?(:|$)/, license: 'deepseek-1.0', source_url: `${HF}/deepseek-ai/DeepSeek-V3/raw/main/LICENSE-MODEL`, verified_on: '2026-11-19' },
  { family: 'deepseek-v4', match: /^deepseek-v4(\.1)?(?![.\d])/, license: 'mit', source_url: `${HF_CARD}?author=deepseek-ai&search=V4&cardData=true`, verified_on: '2026-11-19' },
  { family: 'deepseek-coder', match: /^deepseek-coder(?!-v2)/, license: 'deepseek-1.0', source_url: `${HF}/deepseek-ai/deepseek-coder-6.7b-instruct/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'deepseek-llm', match: /^deepseek-llm/, license: 'deepseek-1.0', source_url: `${HF_CARD}/deepseek-ai/deepseek-llm-7b-chat`, verified_on: '2026-11-19' },

  // IBM
  { family: 'granite', match: /^granite-?(3(\.[0-3])?|4(\.[0-2])?)(?![.\d])/, license: 'apache-2.0', source_url: `${HF_CARD}?author=ibm-granite&cardData=true`, verified_on: '2026-11-19' },
  { family: 'granite-guardian', match: /^granite-guardian-(3\.[0-3]|4\.[0-2])(?!\d)/, license: 'apache-2.0', source_url: `${HF_CARD}/ibm-granite/granite-guardian-3.3-8b`, verified_on: '2026-11-19' },
  { family: 'granite-code', match: /^granite-code|^granite-(3|8|20|34)b-code/, license: 'apache-2.0', source_url: `${HF_CARD}?author=ibm-granite&cardData=true`, verified_on: '2026-11-19' },

  // Others
  { family: 'smollm', match: /^smollm[23]?(?![.\d])/, license: 'apache-2.0', source_url: `${HF_CARD}/HuggingFaceTB/SmolLM2-1.7B-Instruct`, verified_on: '2026-11-19' },
  { family: 'gpt-oss', match: /^gpt-oss[-:](20|120)b/, license: 'apache-2.0', source_url: `${HF_CARD}/openai/gpt-oss-20b`, verified_on: '2026-11-19' },
  { family: 'tinyllama', match: /^tinyllama/, license: 'apache-2.0', source_url: `${HF_CARD}/TinyLlama/TinyLlama-1.1B-Chat-v1.0`, verified_on: '2026-11-19' },
  { family: 'zephyr', match: /^zephyr(-7b-beta|:|$)/, license: 'mit', source_url: `${HF_CARD}/HuggingFaceH4/zephyr-7b-beta`, verified_on: '2026-11-19' },
  { family: 'yi', match: /^yi(-1\.5|-coder)?(-\d|:|$)/, license: 'apache-2.0', source_url: `${HF_CARD}/01-ai/Yi-1.5-9B-Chat`, verified_on: '2026-11-19' },
  { family: 'command-r', match: /^(c4ai-)?command-r/, license: 'cc-by-nc-4.0', source_url: `${HF_CARD}/CohereLabs/c4ai-command-r-08-2024`, verified_on: '2026-11-19' },
  { family: 'command-a', match: /^(c4ai-)?command-a(-03-2025|:|$)/, license: 'cc-by-nc-4.0', source_url: `${HF_CARD}?author=CohereLabs&cardData=true`, verified_on: '2026-11-19' },
  { family: 'aya', match: /^(c4ai-)?aya(-23|-expanse|:|$)/, license: 'cc-by-nc-4.0', source_url: `${HF_CARD}?author=CohereLabs&cardData=true`, verified_on: '2026-11-19' },
  { family: 'solar', match: /^solar(-10\.7b|:|$)/, license: 'cc-by-nc-4.0', source_url: `${HF_CARD}/upstage/SOLAR-10.7B-Instruct-v1.0`, verified_on: '2026-11-19' },
  { family: 'lfm', match: /^lfm-?(2|2\.5|3)(?![.\d])/, license: 'lfm-1.0', source_url: `${HF}/LiquidAI/LFM2-1.2B/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'kimi-k2', match: /^kimi-k2(?!\d)/, license: 'kimi-modified-mit', source_url: `${HF}/moonshotai/Kimi-K2.6/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'kimi-k3', match: /^kimi-k3(?!\d)/, license: 'kimi-k3', source_url: `${HF}/moonshotai/Kimi-K3/raw/main/LICENSE`, verified_on: '2026-11-19' },
  { family: 'glm', match: /^glm-(4\.5|4\.7-flash|5\.2|5\.3-flash)(?!\d)/, license: 'mit', source_url: `${HF_CARD}?author=zai-org&cardData=true`, verified_on: '2026-11-19' },
  { family: 'stablelm', match: /^stablelm-?(2|zephyr)|^stable-code/, license: 'stability-community', source_url: `${HF}/stabilityai/stablelm-2-1_6b/raw/main/LICENSE.md`, verified_on: '2026-11-19' },
  { family: 'minimax-m2.7', match: /^minimax-m2\.7(?!\d)/, license: 'minimax-m2.7', source_url: 'https://raw.githubusercontent.com/MiniMax-AI/MiniMax-M2.7/main/LICENSE', verified_on: '2026-11-19' },
];
