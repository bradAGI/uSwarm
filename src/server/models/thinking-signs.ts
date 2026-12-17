// Whether a model reasons before it answers, as its engine states it: true, false, or null when
// the engine says nothing that tells. A model that reasons writes its reasoning apart from its
// answer (`reasoning_content`, `reasoning` or `thinking` in a reply) and is the one a chat can ask
// to answer without thinking (`enable_thinking`, `reasoning_effort`).

// What a chat template that lets a model reason reads or writes: the `enable_thinking` switch
// (Qwen3, SmolLM3, Granite), the `<think>` tags it wraps reasoning in, the `reasoning_content` of
// earlier turns, or a `reasoning_effort` (gpt-oss).
const THINKING_MARKS = /enable_thinking|<\/?think>|reasoning_content|reasoning_effort/;

// From llama-server's /props: the chat template it applies, and what llama.cpp found that
// template does with reasoning (`chat_template_caps`, common/jinja/caps.cpp: whether it renders
// earlier reasoning, or reads a reasoning effort). A template that shows none of it gives a model
// nothing to reason in apart from its answer. Null when /props shows no template.
export function templateThinks(props): boolean | null {
  const caps = props?.chat_template_caps;
  if (caps?.supports_reasoning_effort === true || caps?.supports_preserve_reasoning === true) return true;
  if (typeof props?.chat_template !== 'string' || !props.chat_template) return null;
  return THINKING_MARKS.test(props.chat_template);
}

// From Ollama's /api/show: the `capabilities` it lists for the model, `thinking` among them for a
// model that reasons (types/model/capability.go). Null for an Ollama that lists none.
export function ollamaThinks(shown): boolean | null {
  return Array.isArray(shown?.capabilities) ? shown.capabilities.includes('thinking') : null;
}
