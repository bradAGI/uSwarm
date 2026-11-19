// Model identity: which names stand for the same model, and which must never be mixed up.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { FAMILIES, KNOWN_UPLOADERS, OLLAMA_SHORT_TAGS } from '../../lib/model-families.js';
import { ENGINE_HINTS, MIN_GROUPED_BITS, SCHEME_VERSION, TYPES, identify, orderVariants, sameGroup } from '../../lib/model-identity.js';

const B = 1e9;
const M = 1e6;

// Every name below was read on 2026-11-19 from the Ollama library's tag lists, from
// Hugging Face's listings of the publishers and converters, or from LM Studio's
// catalog, except local file paths and the names marked as made up. `same` are
// spellings of one model; `near` are the names closest to it that are another model
// or cannot be told to be this one.
const GROUPS = [
  // Alibaba
  {
    family: 'qwen', version: '2.5', size: 0.5 * B, type: 'instruct',
    same: [
      'qwen2.5:0.5b', 'qwen2.5:0.5b-instruct', 'qwen2.5:0.5b-instruct-q8_0', 'Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF',
      'mlx-community/Qwen2.5-0.5B-Instruct-4bit', 'bartowski/Qwen2.5-0.5B-Instruct-GGUF',
    ],
    near: [
      'qwen2.5:0.5b-base', 'Qwen/Qwen2.5-0.5B', 'qwen2.5:1.5b', 'Qwen/Qwen2.5-1.5B-Instruct', 'qwen2.5-coder:0.5b', 'qwen2:0.5b', 'Qwen/Qwen2-0.5B-Instruct',
      'qwen3:0.6b', 'qwen2.5:0.5b-instruct-q2_K', 'qwen2.5:latest',
    ],
  },
  {
    family: 'qwen', version: '2.5', size: 7 * B, type: 'instruct',
    same: [
      'qwen2.5:7b', 'qwen2.5:7b-instruct', 'qwen2.5:7b-instruct-q4_K_M', 'Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-7B-Instruct-AWQ', 'Qwen/Qwen2.5-7B-Instruct-GGUF',
      'bartowski/Qwen2.5-7B-Instruct-GGUF', 'mlx-community/Qwen2.5-7B-Instruct-4bit', 'unsloth/Qwen2.5-7B-Instruct', 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
      'C:\\models\\Qwen2.5-7B-Instruct-Q4_K_M.gguf', '/models/qwen2.5-7b-instruct-q5_k_m.gguf', 'qwen2.5-7b-instruct',
    ],
    near: [
      'Qwen/Qwen2.5-7B', 'qwen2.5-coder:7b', 'Qwen/Qwen2.5-Coder-7B-Instruct', 'Qwen/Qwen2.5-VL-7B-Instruct', 'Qwen/Qwen2-7B-Instruct', 'qwen3:8b', 'qwen2.5:14b',
      'QuantFactory/Qwen2.5-7B-Instruct-abliterated-v2-GGUF', 'QuantFactory/Qwen2.5-7B-Instruct-Uncensored-GGUF', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
    ],
  },
  {
    family: 'qwen', version: '2.5', size: 32 * B, type: 'instruct',
    same: [
      'qwen2.5:32b', 'Qwen/Qwen2.5-32B-Instruct', 'Qwen/Qwen2.5-32B-Instruct-AWQ', 'Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8',
      'bartowski/Qwen2.5-32B-Instruct-GGUF',
    ],
    near: ['Qwen/Qwen2.5-Coder-32B-Instruct', 'Qwen/Qwen2.5-VL-32B-Instruct', 'qwen2.5:14b', 'qwen2.5:72b', 'qwq:32b', 'Qwen/Qwen3-32B'],
  },
  {
    family: 'qwen-coder', version: '2.5', size: 7 * B, type: 'instruct',
    same: [
      'qwen2.5-coder:7b', 'qwen2.5-coder:7b-instruct', 'Qwen/Qwen2.5-Coder-7B-Instruct', 'Qwen/Qwen2.5-Coder-7B-Instruct-AWQ', 'Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4',
      'Qwen/Qwen2.5-Coder-7B-Instruct-GGUF', 'mlx-community/Qwen2.5-Coder-7B-Instruct-4bit', 'bartowski/Qwen2.5-Coder-7B-Instruct-GGUF',
      'unsloth/Qwen2.5-Coder-7B-Instruct', 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit',
    ],
    near: ['qwen2.5-coder:7b-base', 'Qwen/Qwen2.5-Coder-7B', 'qwen2.5:7b', 'Qwen/Qwen2.5-7B-Instruct', 'bartowski/Qwen2.5-Coder-7B-Instruct-abliterated-GGUF', 'qwen2.5-coder:14b', 'qwen3-coder:30b'],
  },
  {
    family: 'qwen-coder', version: '2.5', size: 32 * B, type: 'instruct',
    same: [
      'qwen2.5-coder:32b', 'Qwen/Qwen2.5-Coder-32B-Instruct', 'Qwen/Qwen2.5-Coder-32B-Instruct-AWQ', 'bartowski/Qwen2.5-Coder-32B-Instruct-GGUF',
      'hf.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M',
    ],
    near: ['qwen2.5-coder:32b-base', 'qwen2.5:32b', 'Qwen/Qwen2.5-32B-Instruct', 'qwen2.5-coder:14b'],
  },
  {
    family: 'qwen-vl', version: '2.5', size: 7 * B, type: 'instruct',
    same: [
      'qwen2.5vl:7b', 'qwen2.5vl:7b-fp16', 'Qwen/Qwen2.5-VL-7B-Instruct', 'Qwen/Qwen2.5-VL-7B-Instruct-AWQ', 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit',
      'unsloth/Qwen2.5-VL-7B-Instruct-GGUF', 'lmstudio-community/Qwen2.5-VL-7B-Instruct-GGUF',
    ],
    near: ['qwen2.5:7b', 'Qwen/Qwen2.5-7B-Instruct', 'qwen2.5vl:3b', 'Qwen/Qwen2-VL-7B-Instruct', 'Qwen/Qwen2.5-Omni-7B'],
  },
  {
    family: 'qwen', version: '3', size: 8 * B, type: 'instruct',
    same: [
      'qwen3:8b', 'qwen3:8b-q4_K_M', 'qwen3:8b-fp16', 'Qwen/Qwen3-8B', 'Qwen/Qwen3-8B-AWQ', 'Qwen/Qwen3-8B-FP8', 'Qwen/Qwen3-8B-GGUF', 'bartowski/Qwen_Qwen3-8B-GGUF',
      'unsloth/Qwen3-8B-GGUF', 'unsloth/Qwen3-8B', 'unsloth/Qwen3-8B-unsloth-bnb-4bit', 'mlx-community/Qwen3-8B-4bit', 'lmstudio-community/Qwen3-8B-GGUF',
      'MaziyarPanahi/Qwen3-8B-GGUF', 'qwen/qwen3-8b',
    ],
    near: [
      'Qwen/Qwen3-8B-Base', 'qwen3:14b', 'Qwen/Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-Embedding-8B', 'qwen2.5:7b', 'Qwen/Qwen3.5-9B',
      'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B', 'deepseek-r1:8b-0528-qwen3-q4_K_M',
    ],
  },
  {
    family: 'qwen', version: '3', size: 4 * B, type: 'instruct',
    same: ['Qwen/Qwen3-4B', 'Qwen/Qwen3-4B-GGUF', 'mlx-community/Qwen3-4B-4bit', 'unsloth/Qwen3-4B-GGUF', 'unsloth/Qwen3-4B', 'MaziyarPanahi/Qwen3-4B-GGUF', 'qwen/qwen3-4b'],
    near: ['Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-4B-Thinking-2507', 'Qwen/Qwen3-4B-Base', 'qwen3:4b', 'qwen3:4b-q4_K_M', 'qwen3:4b-instruct', 'Qwen/Qwen3.5-4B', 'Qwen/Qwen3-VL-4B-Instruct'],
  },
  {
    family: 'qwen', version: '3-2507', size: 4 * B, type: 'instruct',
    same: [
      'Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-4B-Instruct-2507-FP8', 'qwen3:4b-instruct-2507-q4_K_M', 'mlx-community/Qwen3-4B-Instruct-2507-4bit',
      'bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF', 'unsloth/Qwen3-4B-Instruct-2507-GGUF', 'unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit',
      'lmstudio-community/Qwen3-4B-Instruct-2507-GGUF', 'MaziyarPanahi/Qwen3-4B-Instruct-2507-GGUF', 'qwen/qwen3-4b-2507',
    ],
    near: ['Qwen/Qwen3-4B', 'qwen/qwen3-4b', 'Qwen/Qwen3-4B-Thinking-2507', 'qwen/qwen3-4b-thinking-2507', 'qwen3:4b', 'qwen3:4b-instruct', 'Qwen/Qwen3-30B-A3B-Instruct-2507'],
  },
  {
    family: 'qwen', version: '3-2507', size: 4 * B, type: 'reasoning',
    same: ['Qwen/Qwen3-4B-Thinking-2507', 'qwen3:4b-thinking-2507-q4_K_M', 'qwen3:4b-thinking-2507-fp16', 'qwen/qwen3-4b-thinking-2507'],
    near: ['Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-4B', 'qwen3:4b-thinking', 'qwen3:30b-a3b-thinking-2507-q4_K_M'],
  },
  {
    family: 'qwen-coder', version: '3', size: 30 * B, type: 'instruct',
    same: [
      'qwen3-coder:30b', 'qwen3-coder:30b-a3b-q4_K_M', 'Qwen/Qwen3-Coder-30B-A3B-Instruct', 'Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8',
      'mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit', 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF', 'lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF',
      'lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-MLX-5bit',
    ],
    near: ['qwen3-coder:480b', 'Qwen/Qwen3-30B-A3B', 'Qwen/Qwen3-30B-A3B-Instruct-2507', 'Qwen/Qwen3-Coder-Next', 'qwen2.5-coder:32b', 'bartowski/huihui-ai_Qwen3-Coder-Next-abliterated-GGUF'],
  },
  {
    family: 'qwen-vl', version: '3', size: 8 * B, type: 'instruct',
    same: [
      'Qwen/Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-VL-8B-Instruct-GGUF', 'Qwen/Qwen3-VL-8B-Instruct-FP8', 'qwen3-vl:8b-instruct', 'qwen3-vl:8b-instruct-bf16',
      'mlx-community/Qwen3-VL-8B-Instruct-4bit', 'lmstudio-community/Qwen3-VL-8B-Instruct-MLX-6bit', 'unsloth/Qwen3-VL-8B-Instruct-GGUF',
    ],
    near: ['Qwen/Qwen3-VL-8B-Thinking', 'qwen3-vl:8b-thinking', 'qwen3-vl:8b', 'Qwen/Qwen3-8B', 'qwen3:8b', 'Qwen/Qwen3-VL-4B-Instruct', 'mradermacher/Qwen3-VL-8B-Instruct-abliterated-GGUF'],
  },
  {
    family: 'qwen-embedding', version: '3', size: 0.6 * B, type: 'embedding',
    same: ['qwen3-embedding:0.6b', 'qwen3-embedding:0.6b-fp16', 'Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-Embedding-0.6B-GGUF', 'mlx-community/Qwen3-Embedding-0.6B-8bit'],
    near: ['Qwen/Qwen3-0.6B', 'qwen3:0.6b', 'qwen3-embedding:4b', 'Qwen/Qwen3-Reranker-0.6B', 'mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ', 'Qwen/Qwen3-VL-Embedding-2B'],
  },
  {
    family: 'qwen', version: '3.5', size: 9 * B, type: 'instruct',
    same: [
      'qwen3.5:9b', 'qwen3.5:9b-q4_K_M', 'qwen3.5:9b-bf16', 'qwen3.5:9b-mlx', 'qwen3.5:9b-nvfp4', 'qwen3.5:9b-mxfp8', 'Qwen/Qwen3.5-9B', 'bartowski/Qwen_Qwen3.5-9B-GGUF',
      'unsloth/Qwen3.5-9B-GGUF', 'unsloth/Qwen3.5-9B', 'mlx-community/Qwen3.5-9B-4bit', 'mlx-community/Qwen3.5-9B-MLX-4bit', 'lmstudio-community/Qwen3.5-9B-MLX-8bit',
    ],
    near: [
      'Qwen/Qwen3.5-9B-Base', 'Qwen/Qwen3.5-4B', 'qwen3.5:4b', 'mlx-community/Qwen3.5-9B-OptiQ-4bit', 'unsloth/Qwen3.5-9B-MTP-GGUF', 'qwen3.5:9b-mtp-q4_K_M',
      'mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF', 'mradermacher/Qwen3.5-9B-Kimi-k3-Distilled-GGUF', 'qwen3:8b', 'qwen3.6:27b',
    ],
  },
  {
    family: 'qwen', version: '3.6', size: 35 * B, type: 'instruct',
    same: [
      'qwen3.6:35b', 'qwen3.6:35b-a3b', 'qwen3.6:35b-a3b-q8_0', 'Qwen/Qwen3.6-35B-A3B', 'Qwen/Qwen3.6-35B-A3B-FP8', 'bartowski/Qwen_Qwen3.6-35B-A3B-GGUF',
      'unsloth/Qwen3.6-35B-A3B-GGUF', 'unsloth/Qwen3.6-35B-A3B-NVFP4', 'mlx-community/Qwen3.6-35B-A3B-4bit', 'lmstudio-community/Qwen3.6-35B-A3B-MLX-6bit',
    ],
    near: [
      'Qwen/Qwen3.5-35B-A3B', 'qwen3.5:35b', 'qwen3.6:27b', 'qwen3.6:35b-a3b-coding', 'unsloth/Qwen3.6-35B-A3B-MTP-GGUF', 'unsloth/Qwen3.6-35B-A3B-NVFP4-Fast',
      'mlx-community/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-mlx-8bit',
    ],
  },
  {
    family: 'qwen', version: '3.8', size: 27 * B, type: 'instruct',
    same: [
      'qwen3.8:27b', 'qwen3.8:27b-q4_K_M', 'qwen3.8:27b-bf16', 'Qwen/Qwen3.8-27B', 'Qwen/Qwen3.8-27B-FP8', 'bartowski/Qwen3.8-27B-GGUF', 'unsloth/Qwen3.8-27B-GGUF',
      'unsloth/Qwen3.8-27B-NVFP4', 'mlx-community/Qwen3.8-27B-4bit', 'mlx-community/Qwen3.8-27B-8bit', 'mlx-community/Qwen3.8-27B-bf16',
      'lmstudio-community/Qwen3.8-27B-MLX-5bit', 'lmstudio-community/Qwen3.8-27B-GGUF', 'ggml-org/Qwen3.8-27B-GGUF',
    ],
    near: [
      'mlx-community/Qwen3.8-27B-Uncensored-OptiQ-4bit', 'bartowski/orcarouter_Qwen3.8-27B-Uncensored-GGUF', 'mlx-community/Qwen3.8-27B-MTP-4bit', 'Qwen/Qwen3.6-27B',
      'Qwen/Qwen3.5-27B', 'Qwen/Qwen3.8-Flash-Next', 'mradermacher/Qwen3.8-27B-Fable-5-Coding-Distilled-GGUF', 'qwen3.8:27b-dflash2-nvfp4', 'qwen3.8:latest',
    ],
  },
  {
    family: 'qwq', version: null, size: 32 * B, type: 'reasoning',
    same: ['qwq:32b', 'qwq:32b-fp16', 'Qwen/QwQ-32B'],
    near: ['qwq:32b-preview-fp16', 'qwen2.5:32b', 'Qwen/Qwen3-32B', 'qwq:latest'],
  },

  // Meta
  {
    family: 'llama', version: '3.2', size: 3 * B, type: 'instruct',
    same: [
      'llama3.2:3b', 'llama3.2:3b-instruct-q4_K_M', 'llama3.2:3b-instruct-fp16', 'meta-llama/Llama-3.2-3B-Instruct', 'mlx-community/Llama-3.2-3B-Instruct-4bit',
      'bartowski/Llama-3.2-3B-Instruct-GGUF', 'unsloth/Llama-3.2-3B-Instruct', 'unsloth/Llama-3.2-3B-Instruct-GGUF', 'lmstudio-community/Llama-3.2-3B-Instruct-GGUF',
      'Llama_3.2_3B_Instruct',
    ],
    near: [
      'llama3.2:3b-text-q4_K_M', 'meta-llama/Llama-3.2-3B', 'llama3.2:1b', 'llama3.1:8b', 'bartowski/Llama-3.2-3B-Instruct-uncensored-GGUF',
      'QuantFactory/Llama-3.2-3B-Instruct-abliterated-GGUF', 'meta-llama/Llama-3.2-3B-Instruct-SpinQuant_INT4_EO8', 'NousResearch/Hermes-3-Llama-3.2-3B',
      'hermes3:3b-llama3.2-q4_K_M', 'llama3.2:3b-instruct-q3_K_M', 'llama3.2:latest', 'HuggingFaceTB/FineMath-Llama-3B',
    ],
  },
  {
    family: 'llama', version: '3.2', size: 3 * B, type: 'base',
    same: ['llama3.2:3b-text-q4_K_M', 'llama3.2:3b-text-fp16', 'meta-llama/Llama-3.2-3B'],
    near: ['llama3.2:3b', 'meta-llama/Llama-3.2-3B-Instruct', 'meta-llama/Llama-3.2-1B', 'unsloth/Llama-3.2-1B', 'llama3.2:3b-text-q2_K'],
  },
  {
    family: 'llama', version: '3.2', size: 1 * B, type: 'instruct',
    same: [
      'llama3.2:1b', 'llama3.2:1b-instruct-q8_0', 'meta-llama/Llama-3.2-1B-Instruct', 'mlx-community/Llama-3.2-1B-Instruct-4bit', 'bartowski/Llama-3.2-1B-Instruct-GGUF',
      'unsloth/Llama-3.2-1B-Instruct',
    ],
    near: ['meta-llama/Llama-3.2-1B', 'NousResearch/Llama-3.2-1B', 'llama3.2:3b', 'meta-llama/Llama-3.2-1B-Instruct-QLORA_INT4_EO8', 'meta-llama/Llama-Guard-3-1B', 'tinyllama:1.1b-chat-v1-fp16'],
  },
  {
    family: 'llama', version: '3.1', size: 8 * B, type: 'instruct',
    same: [
      'llama3.1:8b', 'llama3.1:8b-instruct-fp16', 'meta-llama/Llama-3.1-8B-Instruct', 'bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 'mlx-community/Meta-Llama-3.1-8B-Instruct-4bit',
      'unsloth/Llama-3.1-8B-Instruct', 'unsloth/Meta-Llama-3.1-8B-Instruct', 'unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit', 'NousResearch/Meta-Llama-3.1-8B-Instruct',
      'lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF',
    ],
    near: [
      'meta-llama/Llama-3.1-8B', 'NousResearch/Meta-Llama-3.1-8B', 'meta-llama/Meta-Llama-3-8B-Instruct', 'llama3:8b', 'NousResearch/Hermes-3-Llama-3.1-8B', 'hermes3:8b',
      'dolphin3:8b', 'meta-llama/Llama-3.1-70B-Instruct', 'QuantFactory/DarkIdol-Llama-3.1-8B-Instruct-1.2-Uncensored-GGUF', 'zai-org/LongWriter-llama3.1-8b',
      'llama3.1:8b-instruct-q2_K', 'meta-llama/Llama-Guard-3-8B', 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B',
    ],
  },
  {
    family: 'llama', version: '3', size: 8 * B, type: 'instruct',
    same: [
      'llama3:8b', 'llama3:8b-instruct-q4_0', 'meta-llama/Meta-Llama-3-8B-Instruct', 'NousResearch/Meta-Llama-3-8B-Instruct', 'NousResearch/Meta-Llama-3-8B-Instruct-GGUF',
      'QuantFactory/Meta-Llama-3-8B-Instruct-GGUF', 'MaziyarPanahi/Meta-Llama-3-8B-Instruct-GGUF', 'unsloth/llama-3-8b-Instruct-bnb-4bit',
    ],
    near: [
      'llama3:8b-text', 'meta-llama/Meta-Llama-3-8B', 'llama3:70b', 'llama3:instruct', 'dolphin-llama3:8b', 'NousResearch/Hermes-2-Pro-Llama-3-8B', 'llama3.1:8b',
      'NousResearch/Meta-Llama-3-8B-Alternate-Tokenizer', 'meta-llama/Meta-Llama-Guard-2-8B',
    ],
  },
  {
    family: 'llama', version: '3.3', size: 70 * B, type: 'instruct',
    same: ['llama3.3:70b', 'llama3.3:70b-instruct-q8_0', 'meta-llama/Llama-3.3-70B-Instruct', 'mlx-community/Llama-3.3-70B-Instruct-4bit', 'bartowski/Llama-3.3-70B-Instruct-GGUF'],
    near: ['llama3.1:70b', 'meta-llama/Llama-3.1-70B-Instruct', 'bartowski/Llama-3.3-70B-Instruct-abliterated-GGUF', 'llama3.3:70b-instruct-q2_K', 'deepseek-r1:70b', 'llama3.3:latest'],
  },
  {
    family: 'llama-vision', version: '3.2', size: 11 * B, type: 'instruct',
    same: ['llama3.2-vision:11b', 'meta-llama/Llama-3.2-11B-Vision-Instruct'],
    near: ['meta-llama/Llama-3.2-11B-Vision', 'llama3.2-vision:90b', 'meta-llama/Llama-3.2-90B-Vision-Instruct', 'llama3.2:3b', 'meta-llama/Llama-Guard-3-11B-Vision'],
  },
  {
    family: 'llama', version: '4', size: 16 * 17 * B, type: 'instruct',
    same: ['llama4:scout', 'llama4:16x17b', 'llama4:17b-scout-16e-instruct-q4_K_M', 'llama4:17b-scout-16e-instruct-fp16', 'meta-llama/Llama-4-Scout-17B-16E-Instruct'],
    near: [
      'llama4:maverick', 'meta-llama/Llama-4-Maverick-17B-128E-Instruct', 'meta-llama/Llama-4-Scout-17B-16E', 'meta-llama/Llama-4-Scout-17B-16E-Instruct-Original',
      'llama4:latest',
    ],
  },
  {
    family: 'llama', version: '4', size: 128 * 17 * B, type: 'instruct',
    same: ['llama4:maverick', 'llama4:128x17b', 'llama4:17b-maverick-128e-instruct-q8_0', 'meta-llama/Llama-4-Maverick-17B-128E-Instruct', 'meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8'],
    near: ['llama4:scout', 'meta-llama/Llama-4-Maverick-17B-128E', 'meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8-Original'],
  },
  {
    family: 'llama', version: '2', size: 7 * B, type: 'instruct',
    same: ['llama2:7b', 'llama2:7b-chat', 'llama2:7b-chat-fp16', 'meta-llama/Llama-2-7b-chat-hf', 'NousResearch/Llama-2-7b-chat-hf', 'TheBloke/Llama-2-7B-Chat-GGUF', 'TheBloke/Llama-2-7B-Chat-GPTQ'],
    near: [
      'llama2:7b-text', 'meta-llama/Llama-2-7b-hf', 'TheBloke/Llama-2-7B-GGUF', 'llama2:13b', 'TheBloke/llama2_7b_chat_uncensored-GGUF', 'TheBloke/Llama-2-7B-32K-Instruct-GGUF',
      'NousResearch/Nous-Hermes-llama-2-7b', 'codellama:7b',
    ],
  },
  {
    family: 'codellama', version: null, size: 7 * B, type: 'instruct',
    same: ['codellama:7b', 'codellama:7b-instruct', 'codellama:7b-instruct-fp16', 'meta-llama/CodeLlama-7b-Instruct-hf', 'TheBloke/CodeLlama-7B-Instruct-GGUF'],
    near: [
      'codellama:7b-code', 'codellama:7b-python', 'meta-llama/CodeLlama-7b-hf', 'meta-llama/CodeLlama-7b-Python-hf', 'TheBloke/CodeLlama-7B-GGUF', 'codellama:13b',
      'TheBloke/Phind-CodeLlama-34B-v2-GGUF', 'llama2:7b',
    ],
  },

  // Google
  {
    family: 'gemma', version: '3', size: 4 * B, type: 'instruct',
    same: [
      'gemma3:4b', 'gemma3:4b-it-q4_K_M', 'gemma3:4b-it-fp16', 'gemma3:4b-it-qat', 'google/gemma-3-4b-it', 'mlx-community/gemma-3-4b-it-8bit',
      'mlx-community/gemma-3-4b-it-qat-4bit', 'bartowski/google_gemma-3-4b-it-GGUF', 'unsloth/gemma-3-4b-it-GGUF', 'lmstudio-community/gemma-3-4b-it-GGUF',
      'MaziyarPanahi/gemma-3-4b-it-GGUF',
    ],
    near: ['google/gemma-3-4b-pt', 'google/gemma-3-4b', 'gemma3:12b', 'gemma2:2b', 'google/medgemma-4b-it', 'gemma3n:e4b', 'google/gemma-4-E4B-it', 'gemma3:latest'],
  },
  {
    family: 'gemma', version: '3', size: 270 * M, type: 'instruct',
    same: ['gemma3:270m', 'gemma3:270m-it-q8_0', 'google/gemma-3-270m-it', 'unsloth/gemma-3-270m-it-GGUF'],
    near: ['google/gemma-3-270m', 'gemma3:1b', 'google/functiongemma-270m-it', 'embeddinggemma:300m', 'google/gemma-3-1b-it'],
  },
  {
    family: 'gemma', version: '3n', size: 4 * B, type: 'instruct',
    same: ['gemma3n:e4b', 'gemma3n:e4b-it-q4_K_M', 'google/gemma-3n-E4B-it', 'unsloth/gemma-3n-E4B-it'],
    near: ['gemma3n:e2b', 'google/gemma-3n-E2B-it', 'gemma3:4b', 'google/gemma-3-4b-it', 'gemma4:e4b', 'gemma3n:latest'],
  },
  {
    family: 'gemma', version: '4', size: 4 * B, type: 'instruct',
    same: [
      'gemma4:e4b', 'gemma4:e4b-it-q4_K_M', 'gemma4:e4b-it-qat', 'gemma4:e4b-mlx', 'gemma4:e4b-nvfp4', 'google/gemma-4-E4B-it', 'google/gemma-4-E4B-it-qat-q4_0-gguf',
      'mlx-community/gemma-4-e4b-it-4bit', 'bartowski/google_gemma-4-E4B-it-GGUF', 'unsloth/gemma-4-E4B-it-GGUF', 'unsloth/gemma-4-E4B-it',
      'unsloth/gemma-4-E4B-it-unsloth-bnb-4bit', 'unsloth/gemma-4-E4B-it-qat-GGUF', 'lmstudio-community/gemma-4-E4B-it-MLX-6bit', 'ggml-org/gemma-4-E4B-it-GGUF',
    ],
    near: [
      'google/gemma-4-E4B', 'google/gemma-4-e4b', 'google/gemma-4-E2B-it', 'gemma4:e2b', 'gemma4:12b', 'google/gemma-4-E4B-it-assistant',
      'google/gemma-4-E4B-it-qat-mobile-ct', 'google/gemma-4-E4B-it-qat-w4a16-ct', 'mlx-community/gemma-4-E4B-it-qat-mobile', 'gemma3n:e4b',
    ],
  },
  {
    family: 'gemma', version: '4', size: 26 * B, type: 'instruct',
    same: [
      'gemma4:26b', 'gemma4:26b-a4b', 'gemma4:26b-a4b-it-q8_0', 'google/gemma-4-26B-A4B-it', 'bartowski/google_gemma-4-26B-A4B-it-GGUF', 'unsloth/gemma-4-26B-A4B-it-GGUF',
      'mlx-community/gemma-4-26b-a4b-it-4bit', 'mlx-community/gemma-4-26B-A4B-it-qat-4bit', 'lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit',
    ],
    near: [
      'google/gemma-4-26B-A4B', 'google/gemma-4-31B-it', 'gemma4:31b', 'gemma4:26b-a4b-it-mtp-q4_K_M', 'google/diffusiongemma-26B-A4B-it',
      'bartowski/TheDrummer_Orion-26B-A4B-v1.1-GGUF', 'gemma4:31b-cloud',
    ],
  },
  {
    family: 'gemma', version: '2', size: 9 * B, type: 'instruct',
    same: ['gemma2:9b', 'gemma2:9b-instruct-fp16', 'google/gemma-2-9b-it', 'mlx-community/gemma-2-9b-it-4bit'],
    near: ['gemma2:9b-text-fp16', 'google/gemma-2-9b', 'gemma2:2b', 'QuantFactory/gemma-2-9b-it-abliterated-GGUF', 'gemma3:12b', 'google/shieldgemma-9b'],
  },
  {
    family: 'gemma', version: '1.1', size: 2 * B, type: 'instruct',
    same: ['gemma:2b-v1.1', 'gemma:2b-instruct-v1.1-fp16', 'google/gemma-1.1-2b-it'],
    near: ['gemma:2b', 'gemma:2b-instruct', 'google/gemma-2b-it', 'gemma:7b-v1.1', 'google/gemma-2-2b-it', 'gemma2:2b', 'google/codegemma-1.1-7b-it'],
  },
  {
    family: 'embeddinggemma', version: null, size: 300 * M, type: 'embedding',
    same: ['embeddinggemma:300m', 'embeddinggemma:300m-bf16', 'google/embeddinggemma-300m', 'ggml-org/embeddinggemma-300M-GGUF'],
    near: ['google/embeddinggemma-2', 'unsloth/embeddinggemma-2-GGUF', 'google/gemma-3-270m-it', 'embeddinggemma:latest'],
  },

  // Mistral AI
  {
    family: 'mistral', version: '0.3', size: 7 * B, type: 'instruct',
    same: [
      'mistralai/Mistral-7B-Instruct-v0.3', 'mistral:7b-instruct-v0.3-q4_K_M', 'mistral:7b-instruct-v0.3-fp16', 'mistral:v0.3', 'mlx-community/Mistral-7B-Instruct-v0.3-4bit',
      'bartowski/Mistral-7B-Instruct-v0.3-GGUF', 'QuantFactory/Mistral-7B-Instruct-v0.3-GGUF', 'MaziyarPanahi/Mistral-7B-Instruct-v0.3-GGUF',
      'mistralai/mistral-7b-instruct-v0.3',
    ],
    near: [
      'mistralai/Mistral-7B-Instruct-v0.2', 'mistralai/Mistral-7B-v0.3', 'unsloth/mistral-7b-v0.3-bnb-4bit', 'mistral:7b', 'mistral:latest', 'mistral:7b-instruct-q4_K_M',
      'TheBloke/OpenHermes-2.5-Mistral-7B-GGUF', 'TheBloke/Mistral-7B-OpenOrca-GGUF', 'mistral-nemo:12b', 'dolphin-mistral:7b',
    ],
  },
  {
    family: 'mistral', version: '0.2', size: 7 * B, type: 'instruct',
    same: [
      'mistralai/Mistral-7B-Instruct-v0.2', 'TheBloke/Mistral-7B-Instruct-v0.2-GGUF', 'TheBloke/Mistral-7B-Instruct-v0.2-AWQ', 'mistral:7b-instruct-v0.2-q4_K_M',
      'mistral:v0.2', '/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf',
    ],
    near: ['mistralai/Mistral-7B-Instruct-v0.1', 'TheBloke/Mistral-7B-Instruct-v0.1-GGUF', 'mistralai/Mistral-7B-Instruct-v0.3', 'TheBloke/Mistral-7B-v0.1-GGUF', 'mistral:7b-text'],
  },
  {
    family: 'mistral-nemo', version: '2407', size: 12 * B, type: 'instruct',
    same: [
      'mistral-nemo:12b', 'mistral-nemo:12b-instruct-2407-q4_0', 'mistral-nemo:12b-instruct-2407-fp16', 'mistralai/Mistral-Nemo-Instruct-2407',
      'mistralai/Mistral-Nemo-Instruct-FP8-2407', 'mlx-community/Mistral-Nemo-Instruct-2407-4bit', 'bartowski/Mistral-Nemo-Instruct-2407-GGUF',
      'mistralai/mistral-nemo-instruct-2407',
    ],
    near: ['mistralai/Mistral-Nemo-Base-2407', 'mistral-nemo:latest', 'mistral:7b-instruct-v0.3-q4_K_M', 'mistral-small:22b', 'dphn/dolphin-2.9.3-mistral-nemo-12b-gguf'],
  },
  {
    family: 'mistral-small', version: '2409', size: 22 * B, type: 'instruct',
    same: ['mistral-small:22b', 'mistral-small:22b-instruct-2409-q4_0', 'mistral-small:22b-instruct-2409-fp16', 'mistralai/Mistral-Small-Instruct-2409'],
    near: ['mistral-small:24b', 'mistralai/Mistral-Small-24B-Instruct-2501', 'mistral-small3.2:24b', 'mistral-small:latest', 'codestral:22b'],
  },
  {
    family: 'mistral-small', version: '2501', size: 24 * B, type: 'instruct',
    same: ['mistral-small:24b', 'mistral-small:24b-instruct-2501-q4_K_M', 'mistralai/Mistral-Small-24B-Instruct-2501'],
    near: [
      'mistralai/Mistral-Small-24B-Base-2501', 'mistral-small3.1:24b', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', 'mistralai/Mistral-Small-4-119B-2603',
      'mistral-small:22b',
    ],
  },
  {
    family: 'mistral-small', version: '3.2-2506', size: 24 * B, type: 'instruct',
    same: [
      'mistral-small3.2:24b', 'mistral-small3.2:24b-instruct-2506-fp16', 'mistralai/Mistral-Small-3.2-24B-Instruct-2506',
      'bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF', 'unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF',
    ],
    near: [
      'mistral-small3.1:24b', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', 'mistralai/Mistral-Small-3.1-24B-Base-2503', 'mistral-small:24b',
      'bartowski/cognitivecomputations_Dolphin-Mistral-24B-Venice-Edition-GGUF', 'magistral:24b', 'devstral:24b',
    ],
  },
  {
    family: 'mistral-large', version: '2411', size: 123 * B, type: 'instruct',
    same: ['mistral-large:123b-instruct-2411-q4_K_M', 'mistral-large:123b-instruct-2411-fp16', 'mistralai/Mistral-Large-Instruct-2411'],
    near: [
      'mistralai/Mistral-Large-Instruct-2407', 'mistral-large:123b-instruct-2407-q4_K_M', 'mistral-large:123b', 'mistralai/Mistral-Large-3-675B-Instruct-2512',
      'mistralai/Pixtral-Large-Instruct-2411', 'mistralai/Devstral-2-123B-Instruct-2512',
    ],
  },
  {
    family: 'mixtral', version: '0.1', size: 8 * 7 * B, type: 'instruct',
    same: ['mixtral:8x7b', 'mixtral:8x7b-instruct-v0.1-fp16', 'mistralai/Mixtral-8x7B-Instruct-v0.1', 'TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF'],
    near: [
      'mixtral:8x7b-text', 'mistralai/Mixtral-8x7B-v0.1', 'TheBloke/Mixtral-8x7B-v0.1-GGUF', 'mixtral:8x22b', 'mistralai/Mixtral-8x22B-Instruct-v0.1',
      'TheBloke/dolphin-2.7-mixtral-8x7b-GGUF', 'TheBloke/Mixtral-8x7B-MoE-RP-Story-GGUF', 'NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO', 'mistral:v0.3',
    ],
  },
  {
    family: 'ministral', version: '3-2512', size: 8 * B, type: 'instruct',
    same: [
      'ministral-3:8b', 'ministral-3:8b-instruct-2512-q8_0', 'mistralai/Ministral-3-8B-Instruct-2512', 'mistralai/Ministral-3-8B-Instruct-2512-GGUF',
      'mistralai/Ministral-3-8B-Instruct-2512-BF16',
    ],
    near: [
      'mistralai/Ministral-3-8B-Reasoning-2512', 'mistralai/Ministral-3-8B-Base-2512', 'mistralai/Ministral-8B-Instruct-2410', 'ministral-3:3b', 'ministral-3:14b',
      'mistralai/Ministral-3-3B-Instruct-2512-ONNX', 'ministral-3:latest',
    ],
  },
  {
    family: 'ministral', version: '3-2512', size: 14 * B, type: 'reasoning',
    same: ['mistralai/Ministral-3-14B-Reasoning-2512', 'mistralai/Ministral-3-14B-Reasoning-2512-GGUF'],
    near: ['mistralai/Ministral-3-14B-Instruct-2512', 'ministral-3:14b', 'mistralai/Ministral-3-14B-Base-2512', 'mistralai/Ministral-3-8B-Reasoning-2512'],
  },
  {
    family: 'codestral', version: '0.1', size: 22 * B, type: 'instruct',
    same: ['codestral:22b', 'codestral:v0.1', 'mistralai/Codestral-22B-v0.1', 'bartowski/Codestral-22B-v0.1-GGUF'],
    near: ['mistralai/Mamba-Codestral-7B-v0.1', 'codestral:latest', 'devstral:24b', 'mistral-small:22b'],
  },
  {
    family: 'devstral', version: '2-2512', size: 24 * B, type: 'instruct',
    same: [
      'devstral-small-2:24b', 'devstral-small-2:24b-instruct-2512-q4_K_M', 'mistralai/Devstral-Small-2-24B-Instruct-2512',
      'mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit', 'bartowski/mistralai_Devstral-Small-2-24B-Instruct-2512-GGUF',
      'unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF',
    ],
    near: ['mistralai/Devstral-2-123B-Instruct-2512', 'devstral:24b', 'mistralai/Devstral-Small-2507', 'devstral-small-2:24b-cloud', 'devstral-small-2:latest'],
  },
  {
    family: 'devstral', version: '2505', size: 24 * B, type: 'instruct',
    same: ['devstral:24b', 'devstral:24b-small-2505-fp16', 'mistralai/Devstral-Small-2505', 'mistralai/Devstral-Small-2505_gguf'],
    near: ['mistralai/Devstral-Small-2507', 'mistralai/Devstral-Small-2507_gguf', 'devstral-small-2:24b', 'devstral:latest'],
  },
  {
    family: 'magistral', version: '2506', size: 24 * B, type: 'reasoning',
    same: ['magistral:24b', 'magistral:24b-small-2506-fp16', 'mistralai/Magistral-Small-2506', 'mistralai/Magistral-Small-2506_gguf'],
    near: ['mistralai/Magistral-Small-2509', 'mistralai/Magistral-Small-2507-GGUF', 'mistral-small3.2:24b', 'magistral:latest'],
  },

  // DeepSeek
  {
    family: 'deepseek-r1-distill-qwen', version: null, size: 7 * B, type: 'reasoning',
    same: [
      'deepseek-r1:7b', 'deepseek-r1:7b-qwen-distill-q4_K_M', 'deepseek-r1:7b-qwen-distill-fp16', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
      'bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF',
    ],
    near: [
      'qwen2.5:7b', 'Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-7B', 'deepseek-r1:14b', 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'deepseek-r1:8b',
      'deepseek-ai/DeepSeek-R1', 'internlm/OREAL-DeepSeek-R1-Distill-Qwen-7B',
    ],
  },
  {
    family: 'deepseek-r1-distill-qwen', version: null, size: 32 * B, type: 'reasoning',
    same: [
      'deepseek-r1:32b', 'deepseek-r1:32b-qwen-distill-q8_0', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B', 'mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit',
      'bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF', 'unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF',
    ],
    near: ['bartowski/DeepSeek-R1-Distill-Qwen-32B-abliterated-GGUF', 'qwen2.5:32b', 'Qwen/Qwen2.5-32B-Instruct', 'qwq:32b', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B'],
  },
  {
    family: 'deepseek-r1-distill-llama', version: null, size: 70 * B, type: 'reasoning',
    same: ['deepseek-r1:70b', 'deepseek-r1:70b-llama-distill-q8_0', 'deepseek-ai/DeepSeek-R1-Distill-Llama-70B'],
    near: ['llama3.3:70b', 'meta-llama/Llama-3.3-70B-Instruct', 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'deepseek-r1:8b-llama-distill-q4_K_M', 'deepseek-r1:671b'],
  },
  {
    family: 'deepseek-r1-distill-llama', version: null, size: 8 * B, type: 'reasoning',
    same: ['deepseek-r1:8b-llama-distill-q4_K_M', 'deepseek-r1:8b-llama-distill-fp16', 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B'],
    near: ['deepseek-r1:8b', 'deepseek-r1:8b-0528-qwen3-q4_K_M', 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B', 'llama3.1:8b', 'meta-llama/Llama-3.1-8B-Instruct'],
  },
  {
    family: 'deepseek-r1-distill-qwen', version: '0528-qwen3', size: 8 * B, type: 'reasoning',
    same: [
      'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B', 'deepseek-r1:8b-0528-qwen3-q4_K_M', 'deepseek-r1:8b-0528-qwen3-fp16', 'unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF',
      'lmstudio-community/DeepSeek-R1-0528-Qwen3-8B-MLX-4bit', 'lmstudio-community/DeepSeek-R1-0528-Qwen3-8B-GGUF',
    ],
    near: ['qwen3:8b', 'Qwen/Qwen3-8B', 'deepseek-ai/DeepSeek-R1-0528', 'deepseek-r1:8b', 'deepseek-r1:8b-llama-distill-q4_K_M', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'],
  },
  {
    family: 'deepseek-r1', version: '0528', size: 671 * B, type: 'reasoning',
    same: ['deepseek-ai/DeepSeek-R1-0528', 'deepseek-r1:671b-0528-q4_K_M', 'deepseek-r1:671b-0528-fp16'],
    near: ['deepseek-ai/DeepSeek-R1', 'deepseek-r1:671b', 'deepseek-r1:671b-q4_K_M', 'deepseek-ai/DeepSeek-R1-Zero', 'deepseek-ai/DeepSeek-V3', 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'],
  },
  {
    family: 'deepseek-v3', version: null, size: 671 * B, type: 'instruct',
    same: ['deepseek-ai/DeepSeek-V3', 'deepseek-v3:671b', 'deepseek-v3:671b-q8_0'],
    near: ['deepseek-ai/DeepSeek-V3-0324', 'deepseek-ai/DeepSeek-V3-Base', 'deepseek-ai/DeepSeek-V3.1', 'deepseek-ai/DeepSeek-R1', 'deepseek-v3:latest'],
  },
  {
    family: 'deepseek-coder', version: null, size: 6.7 * B, type: 'instruct',
    same: ['deepseek-coder:6.7b', 'deepseek-coder:6.7b-instruct', 'deepseek-coder:6.7b-instruct-fp16', 'deepseek-ai/deepseek-coder-6.7b-instruct', 'TheBloke/deepseek-coder-6.7B-instruct-GGUF'],
    near: [
      'deepseek-coder:6.7b-base', 'deepseek-ai/deepseek-coder-6.7b-base', 'TheBloke/deepseek-coder-6.7B-base-GGUF', 'deepseek-coder:1.3b',
      'deepseek-ai/deepseek-coder-7b-instruct-v1.5', 'deepseek-coder-v2:16b', 'internlm/AlchemistCoder-DS-6.7B',
    ],
  },
  {
    family: 'deepseek-coder', version: '2', size: 16 * B, type: 'instruct',
    same: [
      'deepseek-coder-v2:16b', 'deepseek-coder-v2:lite', 'deepseek-coder-v2:16b-lite-instruct-q4_0', 'deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct',
      'bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF',
    ],
    near: ['deepseek-ai/DeepSeek-Coder-V2-Lite-Base', 'deepseek-coder-v2:236b', 'deepseek-ai/DeepSeek-Coder-V2-Instruct', 'deepseek-ai/DeepSeek-Coder-V2-Instruct-0724', 'deepseek-coder:6.7b'],
  },

  // Microsoft
  {
    family: 'phi', version: '4', size: 14 * B, type: 'instruct',
    same: ['phi4:14b', 'phi4:14b-q8_0', 'phi4:14b-fp16', 'microsoft/phi-4', 'microsoft/phi-4-gguf'],
    near: [
      'phi4-mini:3.8b', 'microsoft/Phi-4-mini-instruct', 'microsoft/Phi-4-reasoning', 'phi4-reasoning:14b', 'phi3:14b', 'phi4:latest', 'microsoft/Phi-4-reasoning-plus',
      'microsoft/Phi-4-reasoning-vision-15B', 'bartowski/NousResearch_Hermes-4-14B-GGUF',
    ],
  },
  {
    family: 'phi', version: '4', size: 3.8 * B, type: 'instruct',
    same: [
      'phi4-mini:3.8b', 'phi4-mini:3.8b-fp16', 'microsoft/Phi-4-mini-instruct', 'bartowski/microsoft_Phi-4-mini-instruct-GGUF', 'unsloth/Phi-4-mini-instruct-GGUF',
      'microsoft/phi-4-mini',
    ],
    near: ['microsoft/Phi-4-mini-reasoning', 'phi4-mini-reasoning:3.8b', 'microsoft/Phi-3.5-mini-instruct', 'phi3.5:3.8b', 'microsoft/phi-4', 'phi4-mini:latest'],
  },
  {
    family: 'phi', version: '4', size: 14 * B, type: 'reasoning',
    same: ['phi4-reasoning:14b', 'phi4-reasoning:14b-q4_K_M', 'microsoft/Phi-4-reasoning'],
    near: ['phi4-reasoning:plus', 'phi4-reasoning:14b-plus-q4_K_M', 'microsoft/Phi-4-reasoning-plus', 'phi4:14b', 'phi4-mini-reasoning:3.8b'],
  },
  {
    family: 'phi', version: '4', size: 3.8 * B, type: 'reasoning',
    same: ['phi4-mini-reasoning:3.8b', 'microsoft/Phi-4-mini-reasoning'],
    near: ['phi4-mini:3.8b', 'microsoft/Phi-4-mini-instruct', 'phi4-reasoning:14b'],
  },
  {
    family: 'phi', version: '3.5', size: 3.8 * B, type: 'instruct',
    same: ['phi3.5:3.8b', 'phi3.5:3.8b-mini-instruct-fp16', 'microsoft/Phi-3.5-mini-instruct', 'bartowski/Phi-3.5-mini-instruct-GGUF', 'MaziyarPanahi/Phi-3.5-mini-instruct-GGUF'],
    near: ['microsoft/Phi-3.5-vision-instruct', 'microsoft/Phi-3.5-MoE-instruct', 'microsoft/Phi-3-mini-4k-instruct', 'phi3:mini', 'phi4-mini:3.8b'],
  },
  {
    family: 'phi', version: '3-128k', size: 3.8 * B, type: 'instruct',
    same: ['phi3:mini-128k', 'phi3:3.8b-mini-128k-instruct-q4_K_M', 'microsoft/Phi-3-mini-128k-instruct'],
    near: [
      'microsoft/Phi-3-mini-4k-instruct', 'phi3:mini-4k', 'phi3:mini', 'phi3:3.8b', 'phi3:medium-128k', 'microsoft/Phi-3-medium-128k-instruct',
      'microsoft/Phi-3-vision-128k-instruct',
    ],
  },
  {
    family: 'phi', version: '3-4k', size: 3.8 * B, type: 'instruct',
    same: ['phi3:mini-4k', 'phi3:3.8b-mini-4k-instruct-q4_K_M', 'microsoft/Phi-3-mini-4k-instruct', 'microsoft/Phi-3-mini-4k-instruct-gguf'],
    near: ['microsoft/Phi-3-mini-128k-instruct', 'phi3:mini', 'phi3:medium-4k', 'microsoft/Phi-3-medium-4k-instruct', 'microsoft/Phi-3-small-8k-instruct'],
  },
  {
    family: 'phi', version: '2', size: 2.7 * B, type: 'instruct',
    same: ['phi:2.7b', 'phi:2.7b-chat-v2-q4_0', 'phi:chat', 'microsoft/phi-2', 'TheBloke/phi-2-GGUF'],
    near: ['microsoft/phi-1_5', 'microsoft/phi-1', 'TheBloke/dolphin-2_6-phi-2-GGUF', 'phi3:mini-4k', 'microsoft/Phi-tiny-MoE-instruct', 'phi:latest'],
  },

  // IBM
  {
    family: 'granite', version: '3.3', size: 8 * B, type: 'instruct',
    same: ['granite3.3:8b', 'ibm-granite/granite-3.3-8b-instruct', 'ibm-granite/granite-3.3-8b-instruct-GGUF'],
    near: [
      'ibm-granite/granite-3.3-8b-base', 'granite3.3:2b', 'ibm-granite/granite-3.2-8b-instruct', 'ibm-granite/granite-guardian-3.3-8b',
      'ibm-granite/granite-3.3-8b-math-prm-v2', 'granite4.1:8b', 'ibm-granite/granite-3.2-8b-instruct-preview',
    ],
  },
  {
    family: 'granite', version: '3.1', size: 3 * B, type: 'instruct',
    same: ['granite3.1-moe:3b', 'granite3.1-moe:3b-instruct-fp16', 'ibm-granite/granite-3.1-3b-a800m-instruct'],
    near: ['ibm-granite/granite-3.1-3b-a800m-base', 'granite3.1-moe:1b', 'granite3.1-dense:2b', 'ibm-granite/granite-guardian-3.2-3b-a800m', 'ibm-granite/granite-3.0-1b-a400m-instruct'],
  },
  {
    family: 'granite-h', version: '4.0', size: 7 * B, type: 'instruct',
    same: ['granite4:tiny-h', 'granite4:7b-a1b-h', 'ibm-granite/granite-4.0-h-tiny', 'ibm-granite/granite-4.0-h-tiny-GGUF', 'ibm/granite-4-h-tiny'],
    near: ['ibm-granite/granite-4.0-tiny-preview', 'granite4:small-h', 'granite4:micro-h', 'granite4:micro', 'ibm/granite-4-h-small'],
  },
  {
    family: 'granite', version: '4.0', size: 3 * B, type: 'instruct',
    same: ['granite4:micro', 'granite4:3b', 'ibm-granite/granite-4.0-micro', 'ibm-granite/granite-4.0-micro-GGUF', 'ibm/granite-4-micro'],
    near: [
      'granite4:micro-h', 'granite4:3b-h', 'ibm-granite/granite-4.0-h-micro', 'ibm/granite-4-h-micro', 'ibm-granite/granite-4.0-micro-base', 'granite4.1:3b',
      'ibm-granite/granite-4.1-3b', 'granite4:1b', 'ibm-granite/granite-4.0-3b-vision',
    ],
  },
  {
    family: 'granite', version: '4.2', size: 8 * B, type: 'instruct',
    same: [
      'granite4.2:8b', 'granite4.2:8b-q5_K_M', 'granite4.2:8b-q6_K', 'granite4.2:8b-bf16', 'ibm-granite/granite-4.2-8b', 'ibm-granite/granite-4.2-8b-GGUF',
      'ibm-granite/granite-4.2-8b-fp8', 'ibm-granite/granite-4.2-8b-nvfp4', 'ibm-granite/granite-4.2-8b-mxfp4',
    ],
    near: [
      'ibm-granite/granite-4.1-8b', 'granite4.1:8b', 'granite4.2:3b', 'granite4.2:30b', 'granite4.2:8b-q3_K_M', 'granite4.2:8b-q2_K', 'ibm-granite/granite-4.1-8b-base',
      'ibm-granite/granite-switch-4.1-8b', 'ibm-granite/granite-guardian-4.1-8b', 'granite4.2:latest',
    ],
  },

  // Hugging Face
  {
    family: 'smollm', version: '2', size: 1.7 * B, type: 'instruct',
    same: [
      'smollm2:1.7b', 'smollm2:1.7b-instruct-q8_0', 'HuggingFaceTB/SmolLM2-1.7B-Instruct', 'HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF',
      'HuggingFaceTB/SmolLM2-1.7B-Instruct-Q8-mlx',
    ],
    near: [
      'HuggingFaceTB/SmolLM2-1.7B', 'HuggingFaceTB/SmolLM2-1.7B-Instruct-16k', 'smollm2:360m', 'HuggingFaceTB/SmolLM-1.7B-Instruct', 'smollm:1.7b',
      'HuggingFaceTB/SmolLM2-1.7B-sft-only', 'HuggingFaceTB/SmolLM3-3B',
    ],
  },
  {
    family: 'smollm', version: '2', size: 135 * M, type: 'instruct',
    same: [
      'smollm2:135m', 'smollm2:135m-instruct-fp16', 'HuggingFaceTB/SmolLM2-135M-Instruct', 'bartowski/SmolLM2-135M-Instruct-GGUF', 'unsloth/SmolLM2-135M-Instruct-GGUF',
      'QuantFactory/SmolLM2-135M-Instruct-GGUF', 'HuggingFaceTB/SmolLM2-135M-Instruct-Q8-mlx',
    ],
    near: [
      'HuggingFaceTB/SmolLM2-135M', 'QuantFactory/SmolLM2-135M-GGUF', 'mlx-community/SmolLM-135M-Instruct-4bit', 'HuggingFaceTB/smollm2-135M-SFT-Only',
      'smollm2:135m-instruct-q2_K', 'smollm2:360m', 'HuggingFaceTB/SmolLM2-360M-Instruct',
    ],
  },
  {
    family: 'smollm', version: '0.2', size: 135 * M, type: 'instruct',
    same: ['smollm:135m-instruct-v0.2-q8_0', 'smollm:135m-instruct-v0.2-fp16', 'HuggingFaceTB/smollm-135M-instruct-v0.2-Q8_0-GGUF'],
    near: ['HuggingFaceTB/SmolLM-135M-Instruct', 'smollm:135m', 'smollm:135m-base-v0.2-fp16', 'HuggingFaceTB/smollm-360M-instruct-v0.2-Q8_0-GGUF', 'smollm2:135m'],
  },
  {
    family: 'smollm', version: '3', size: 3 * B, type: 'instruct',
    same: ['HuggingFaceTB/SmolLM3-3B', 'bartowski/HuggingFaceTB_SmolLM3-3B-GGUF'],
    near: ['HuggingFaceTB/SmolLM3-3B-Base', 'HuggingFaceTB/SmolLM3-3B-ONNX', 'HuggingFaceTB/SmolLM3-3B-GSM8K-SFT', 'HuggingFaceTB/FineMath-Llama-3B', 'llama3.2:3b'],
  },

  // OpenAI
  {
    family: 'gpt-oss', version: null, size: 20 * B, type: 'instruct',
    same: [
      'gpt-oss:20b', 'openai/gpt-oss-20b', 'unsloth/gpt-oss-20b-GGUF', 'lmstudio-community/gpt-oss-20b-GGUF', 'ggml-org/gpt-oss-20b-GGUF',
      'unsloth/gpt-oss-20b-unsloth-bnb-4bit', 'mlx-community/gpt-oss-20b-MXFP4-Q8',
    ],
    near: ['gpt-oss:120b', 'openai/gpt-oss-120b', 'openai/gpt-oss-safeguard-20b', 'gpt-oss:20b-cloud', 'gpt-oss:latest'],
  },

  // Cohere
  {
    family: 'command-r7b', version: '12.2024', size: 7 * B, type: 'instruct',
    same: ['command-r7b:7b', 'command-r7b:7b-12-2024-fp16', 'CohereLabs/c4ai-command-r7b-12-2024'],
    near: ['CohereLabs/c4ai-command-r7b-arabic-02-2025', 'command-r:35b', 'command-r7b:latest', 'CohereLabs/c4ai-command-r-08-2024'],
  },
  {
    family: 'command-r', version: '08.2024', size: 35 * B, type: 'instruct',
    same: ['command-r:35b-08-2024-fp16', 'CohereLabs/c4ai-command-r-08-2024'],
    near: ['CohereLabs/c4ai-command-r-v01', 'command-r:35b-v0.1-fp16', 'command-r:35b', 'CohereLabs/c4ai-command-r-plus-08-2024', 'command-r-plus:104b', 'command-r:latest'],
  },
  {
    family: 'command-a', version: '03.2025', size: 111 * B, type: 'instruct',
    same: ['command-a:111b', 'command-a:111b-03-2025-fp16', 'CohereLabs/c4ai-command-a-03-2025'],
    near: ['CohereLabs/command-a-vision-07-2025', 'CohereLabs/command-a-reasoning-08-2025', 'CohereLabs/command-a-plus-05-2026-fp8', 'CohereLabs/command-a-translate-08-2025'],
  },
  {
    family: 'aya-expanse', version: null, size: 8 * B, type: 'instruct',
    same: ['aya-expanse:8b', 'aya-expanse:8b-fp16', 'CohereLabs/aya-expanse-8b'],
    near: ['aya-expanse:32b', 'CohereLabs/aya-expanse-32b', 'aya:8b', 'CohereLabs/aya-23-8B', 'CohereLabs/aya-vision-8b', 'CohereLabs/tiny-aya-global'],
  },
  {
    family: 'aya', version: '23', size: 8 * B, type: 'instruct',
    same: ['aya:8b', 'aya:8b-23', 'CohereLabs/aya-23-8B'],
    near: ['aya:35b', 'CohereLabs/aya-23-35B', 'CohereLabs/aya-101', 'aya-expanse:8b', 'CohereLabs/aya-vision-8b'],
  },

  // Others
  {
    family: 'tinyllama', version: '1', size: 1.1 * B, type: 'instruct',
    same: ['TinyLlama/TinyLlama-1.1B-Chat-v1.0', 'TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF', 'tinyllama:1.1b-chat-v1-fp16', 'tinyllama:v1'],
    near: [
      'TinyLlama/TinyLlama-1.1B-Chat-v0.6', 'tinyllama:v0.6', 'TheBloke/TinyLlama-1.1B-Chat-v0.3-GGUF', 'tinyllama:1.1b', 'TinyLlama/TinyLlama_v1.1',
      'TinyLlama/TinyLlama-1.1B-python-v0.1', 'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T', 'llama3.2:1b',
    ],
  },
  {
    family: 'stablelm', version: '2', size: 1.6 * B, type: 'instruct',
    same: ['stablelm2:1.6b', 'stablelm2:1.6b-chat', 'stablelm2:1.6b-chat-fp16', 'stabilityai/stablelm-2-1_6b-chat'],
    near: [
      'stabilityai/stablelm-2-1_6b', 'stablelm2:1.6b-zephyr', 'stabilityai/stablelm-2-zephyr-1_6b', 'stablelm2:12b', 'stabilityai/stablelm-zephyr-3b',
      'stabilityai/japanese-stablelm-2-instruct-1_6b',
    ],
  },
  {
    family: 'stablelm', version: '2', size: 12 * B, type: 'instruct',
    same: ['stablelm2:12b', 'stablelm2:12b-chat', 'stabilityai/stablelm-2-12b-chat', 'stabilityai/stablelm-2-12b-chat-GGUF'],
    near: ['stablelm2:12b-text', 'stabilityai/stablelm-2-12b', 'stablelm2:1.6b'],
  },
  {
    family: 'yi', version: '1.5', size: 9 * B, type: 'instruct',
    same: ['01-ai/Yi-1.5-9B-Chat', 'yi:9b-chat-v1.5-fp16'],
    near: [
      '01-ai/Yi-1.5-9B', '01-ai/Yi-1.5-9B-Chat-16K', '01-ai/Yi-1.5-6B-Chat', '01-ai/Yi-9B', 'yi:9b', 'yi:9b-v1.5', '01-ai/Yi-Coder-9B-Chat',
      'TheBloke/Yi-34B-200K-DARE-megamerge-v8-GGUF',
    ],
  },
  {
    family: 'yi', version: null, size: 34 * B, type: 'instruct',
    same: ['01-ai/Yi-34B-Chat', '01-ai/Yi-34B-Chat-4bits', '01-ai/Yi-34B-Chat-8bits'],
    near: ['01-ai/Yi-34B', '01-ai/Yi-34B-200K', '01-ai/Yi-1.5-34B-Chat', 'yi:34b', 'NousResearch/Nous-Hermes-2-Yi-34B', '01-ai/Yi-VL-34B', 'TheBloke/Nous-Capybara-34B-GGUF'],
  },
  {
    family: 'yi-coder', version: null, size: 9 * B, type: 'instruct',
    same: ['yi-coder:9b', 'yi-coder:9b-chat', '01-ai/Yi-Coder-9B-Chat'],
    near: ['yi-coder:9b-base', '01-ai/Yi-Coder-9B', 'yi-coder:1.5b', '01-ai/Yi-1.5-9B-Chat'],
  },
  {
    family: 'internlm', version: '2.5', size: 7 * B, type: 'instruct',
    same: ['internlm/internlm2_5-7b-chat', 'internlm/internlm2_5-7b-chat-gguf', 'internlm/internlm2_5-7b-chat-4bit', 'internlm2:7b-chat-v2.5-fp16'],
    near: [
      'internlm/internlm2_5-7b', 'internlm/internlm2_5-7b-chat-1m', 'internlm/internlm2-chat-7b', 'internlm2:7b', 'internlm/internlm2_5-20b-chat',
      'internlm/internlm3-8b-instruct', 'internlm2:7b-chat-1m-v2.5-fp16',
    ],
  },
  {
    family: 'internlm', version: '3', size: 8 * B, type: 'instruct',
    same: ['internlm/internlm3-8b-instruct', 'internlm/internlm3-8b-instruct-gguf', 'internlm/internlm3-8b-instruct-awq', 'internlm/internlm3-8b-instruct-gptq-int4'],
    near: ['internlm/internlm3-8b-instruct-smoothquant-fp8', 'internlm/internlm2_5-7b-chat', 'internlm/Intern-S1-mini'],
  },
  {
    family: 'falcon', version: '3', size: 7 * B, type: 'instruct',
    same: ['falcon3:7b', 'falcon3:7b-instruct-fp16', 'tiiuae/Falcon3-7B-Instruct', 'tiiuae/Falcon3-7B-Instruct-GGUF', 'tiiuae/Falcon3-7B-Instruct-AWQ'],
    near: [
      'tiiuae/Falcon3-7B-Base', 'tiiuae/Falcon3-7B-Instruct-1.58bit', 'tiiuae/Falcon3-7B-Instruct-1.58bit-GGUF', 'tiiuae/Falcon3-Mamba-7B-Instruct', 'falcon3:10b',
      'tiiuae/falcon-7b-instruct', 'falcon:7b', 'tiiuae/Falcon-H1-7B-Instruct',
    ],
  },
  {
    family: 'falcon', version: null, size: 7 * B, type: 'instruct',
    same: ['falcon:7b', 'falcon:7b-instruct-fp16', 'tiiuae/falcon-7b-instruct'],
    near: ['falcon:7b-text', 'tiiuae/falcon-7b', 'tiiuae/falcon-mamba-7b-instruct', 'tiiuae/falcon-rw-7b', 'falcon:40b', 'tiiuae/falcon-40b-instruct', 'falcon3:7b'],
  },
];

// Recognized as a derivative of a known family: never grouped. The last one is made
// up: a publisher's exact name under an account nobody has checked.
const MODIFIED = [
  'NousResearch/Hermes-3-Llama-3.1-8B', 'NousResearch/Hermes-3-Llama-3.1-8B-GGUF', 'hermes3:8b', 'hermes3:8b-llama3.1-q4_K_M', 'NousResearch/Hermes-4-14B',
  'bartowski/NousResearch_Hermes-4-14B-GGUF', 'nous-hermes2:10.7b', 'NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO', 'NousResearch/DeepHermes-3-Llama-3-8B-Preview',
  'TheBloke/OpenHermes-2.5-Mistral-7B-GGUF', 'dolphin3:8b', 'dphn/Dolphin3.0-Llama3.1-8B-GGUF', 'dolphin-llama3:8b', 'dolphin-mistral:7b', 'dphn/dolphin-2.9.1-llama-3-8b',
  'bartowski/cognitivecomputations_Dolphin3.0-Mistral-24B-GGUF', 'TheBloke/dolphin-2.7-mixtral-8x7b-GGUF',
  'bartowski/Qwen2.5-Coder-7B-Instruct-abliterated-GGUF', 'bartowski/Llama-3.3-70B-Instruct-abliterated-GGUF', 'bartowski/Llama-3.2-3B-Instruct-uncensored-GGUF',
  'QuantFactory/Qwen2.5-7B-Instruct-Uncensored-GGUF', 'QuantFactory/Llama-3.2-3B-Instruct-abliterated-GGUF', 'mlx-community/Qwen3.8-27B-Uncensored-OptiQ-4bit',
  'bartowski/DeepSeek-R1-Distill-Qwen-32B-abliterated-GGUF', 'bartowski/gemma-2-2b-it-abliterated-GGUF', 'QuantFactory/gemma-2-9b-it-abliterated-GGUF',
  'mradermacher/Qwen3.8-27B-Fable-5-Coding-Distilled-GGUF', 'mradermacher/Qwen3.5-9B-Kimi-k3-Distilled-GGUF', 'mradermacher/Qwen3-VL-8B-Instruct-abliterated-GGUF',
  'meta-llama/Llama-3.2-3B-Instruct-SpinQuant_INT4_EO8', 'TheBloke/Mixtral-8x7B-MoE-RP-Story-GGUF', 'stabilityai/stablelm-2-zephyr-1_6b', 'Qwen/Qwen2.5-Math-1.5B-Instruct',
  'example-user/Qwen2.5-7B-Instruct-GGUF',
];

// Names the table cannot read in full: floating Ollama tags, sizes nobody released,
// other models that mention a known family, families nobody has listed.
const UNRECOGNIZED = [
  'gemma3:latest', 'llama3.2:latest', 'qwen2.5:latest', 'mistral:latest', 'deepseek-r1:latest', 'phi4:latest',
  'deepseek-r1:8b', 'deepseek-r1:671b', 'mistral:7b', 'mistral:7b-instruct', 'phi3:mini', 'phi3:3.8b', 'gemma:2b', 'gemma:2b-instruct', 'qwen3:4b', 'qwen3:30b',
  'qwen3:4b-instruct', 'qwen3-vl:8b', 'command-r:35b', 'command-r-plus:104b', 'mistral-large:123b', 'codegemma:2b', 'codegemma:7b', 'tinyllama:1.1b', 'smollm:135m',
  'yi:9b', 'internlm2:7b', 'granite-code:8b',
  'google/gemma-3-12b', 'google/gemma-4-12b', 'google/gemma-4-12B', 'google/gemma-2-9b', 'google/gemma-3-270m',
  'google/paligemma-3b-mix-224', 'google/paligemma2-3b-pt-224', 'google/medgemma-4b-it', 'google/shieldgemma-9b', 'google/functiongemma-270m-it',
  'google/t5gemma-2b-2b-ul2-it', 'meta-llama/Llama-Guard-3-8B', 'meta-llama/Llama-Guard-4-12B', 'meta-llama/Llama-Guard-3-1B', 'meta-llama/LlamaGuard-7b',
  'Qwen/Qwen3.8-Flash-Next', 'Qwen/Qwen3-Coder-Next', 'Qwen/Qwen3Guard-Gen-0.6B', 'Qwen/Qwen2.5-14B-Instruct-1M', 'Qwen/Qwen1.5-1.8B-Chat',
  'Qwen/Qwen3-Next-80B-A3B-Instruct', 'mlx-community/Qwen3.6-40B-Claude-4.6-Opus-Deckard-Heretic-Uncensored-Thinking-8bit',
  'moonshotai/Kimi-K3', 'zai-org/GLM-5.2', 'LiquidAI/LFM2.5-1.2B-Instruct', 'lfm2.5:8b', 'deepseek-ai/DeepSeek-V4.1-Flash', 'deepseek-ai/DeepSeek-V3.1',
  'mistralai/Mistral-Large-4-1T-A52B', 'mistralai/Mistral-Medium-3.5-128B', 'mistralai/Mistral-Small-4-119B-2603', 'mistralai/Mamba-Codestral-7B-v0.1',
  'mistralai/Pixtral-12B-2409', 'mistralai/Voxtral-Mini-3B-2507',
  'bartowski/L3-8B-Stheno-v3.2-GGUF', 'TheBloke/MythoMax-L2-13B-GGUF', 'bartowski/TheDrummer_Cydonia-24B-v4.3-GGUF', 'bartowski/huihui-ai_Qwen3-14B-abliterated-GGUF',
  'bartowski/mlabonne_Qwen3-14B-abliterated-GGUF', 'TheBloke/WizardLM-7B-uncensored-GGUF', 'TheBloke/Luna-AI-Llama2-Uncensored-GGUF', 'zai-org/LongWriter-llama3.1-8b',
  'zai-org/androidgen-llama-3-70b', 'internlm/OREAL-DeepSeek-R1-Distill-Qwen-7B', 'NousResearch/Arete-27B', 'nomic-embed-text:v1.5',
  'my-model', '', '/models/stories260K.gguf',
];

// The model is known and unmodified, but the file is too compressed to answer for its group.
const BELOW_4_BITS = [
  'qwen2.5:0.5b-instruct-q2_K', 'qwen2.5:0.5b-instruct-q3_K_M', 'llama3.2:3b-instruct-q3_K_L', 'llama3.2:3b-instruct-q3_K_S', 'llama3.1:8b-instruct-q2_K',
  'llama3.3:70b-instruct-q2_K', 'granite4.2:8b-q3_K_S', 'granite4.2:8b-q2_K', 'smollm2:135m-instruct-q2_K', 'tiiuae/Falcon3-7B-Instruct-1.58bit',
  'tiiuae/Falcon3-7B-Instruct-1.58bit-GGUF',
];

// name: [bits, label], or null when the name states none
const QUANTIZATIONS = {
  'qwen2.5:7b-instruct-q4_K_M': [4, 'Q4_K_M'],
  'llama3:8b-instruct-q4_0': [4, 'Q4_0'],
  'granite4.2:8b-q5_K_M': [5, 'Q5_K_M'],
  'granite4.2:8b-q6_K': [6, 'Q6_K'],
  'llama3.2:1b-instruct-q8_0': [8, 'Q8_0'],
  'llama3.2:3b-instruct-q3_K_L': [3, 'Q3_K_L'],
  'granite4.2:8b-q2_K': [2, 'Q2_K'],
  'C:\\models\\Qwen2.5-7B-Instruct-Q4_K_M.gguf': [4, 'Q4_K_M'],
  'hf.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M': [4, 'Q4_K_M'],
  'HuggingFaceTB/SmolLM2-1.7B-Instruct-Q8-mlx': [8, 'Q8'],
  'mlx-community/Qwen2.5-0.5B-Instruct-4bit': [4, '4bit'],
  'lmstudio-community/Qwen3.8-27B-MLX-5bit': [5, '5bit'],
  'lmstudio-community/Qwen3.6-35B-A3B-MLX-6bit': [6, '6bit'],
  'mlx-community/Qwen3.8-27B-8bit': [8, '8bit'],
  '01-ai/Yi-34B-Chat-4bits': [4, '4bits'],
  'tiiuae/Falcon3-7B-Instruct-1.58bit': [1.58, '1.58bit'],
  'mlx-community/Qwen3.8-27B-bf16': [16, 'bf16'],
  'qwen3:8b-fp16': [16, 'fp16'],
  'Qwen/Qwen3.8-27B-FP8': [8, 'fp8'],
  'qwen3.5:9b-mxfp8': [8, 'mxfp8'],
  'unsloth/Qwen3.8-27B-NVFP4': [4, 'nvfp4'],
  'ibm-granite/granite-4.2-8b-mxfp4': [4, 'mxfp4'],
  'Qwen/Qwen2.5-7B-Instruct-AWQ': [4, 'awq'],
  'Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4': [4, 'gptq-int4'],
  'Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8': [8, 'gptq-int8'],
  'unsloth/Qwen3-8B-unsloth-bnb-4bit': [4, 'bnb-4bit'],
  'gemma3:4b-it-qat': [4, 'qat'],
  'google/gemma-4-E4B-it-qat-q4_0-gguf': [4, 'Q4_0-qat'],
  'mlx-community/gpt-oss-20b-MXFP4-Q8': [4, 'Q8-mxfp4'],
  'qwen2.5:0.5b': null,
  'Qwen/Qwen2.5-0.5B-Instruct': null,
  'bartowski/Qwen2.5-0.5B-Instruct-GGUF': null,
  'gemma4:e4b-mlx': null,
};

// name: [uploader, engine_hint]
const SOURCES = {
  'qwen2.5:0.5b': [null, 'ollama'],
  'Qwen/Qwen2.5-0.5B-Instruct': ['Qwen', 'huggingface'],
  'qwen/qwen3-8b': ['qwen', 'huggingface'],
  'hf.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M': ['bartowski', 'ollama'],
  'bartowski/Qwen_Qwen3-8B-GGUF': ['bartowski', 'huggingface'],
  'C:\\models\\Qwen2.5-7B-Instruct-Q4_K_M.gguf': [null, 'file'],
  '/models/qwen2.5-7b-instruct-q5_k_m.gguf': [null, 'file'],
  'models/unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf': [null, 'file'],
  'Qwen3-8B-Q4_K_M.gguf': [null, 'file'],
  'qwen2.5-7b-instruct': [null, null],
  'my-model': [null, null],
};

const GGUF_SUFFIX = /-q[4-8]_[0-9a-z_]+$/i;
const isOllamaTag = name => name.includes(':') && !name.includes('/') && !name.includes('\\');

const keyOf = name => identify(name).group_key;
const everyName = [...new Set([...GROUPS.flatMap(group => [...group.same, ...group.near]), ...MODIFIED, ...UNRECOGNIZED, ...BELOW_4_BITS])];

// A small seeded generator, so a failing fuzz case can be found again.
function seeded(seed) {
  let state = seed;
  return () => {
    state = (state + 0x6D2B79F5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function assertWellFormed(identity, name) {
  const context = JSON.stringify(name);
  assert.equal(typeof identity.recognized, 'boolean', context);
  assert.equal(typeof identity.modified, 'boolean', context);
  assert.equal(typeof identity.display_name, 'string', context);
  assert.ok(identity.type === null || TYPES.includes(identity.type), context);
  assert.ok(identity.engine_hint === null || ENGINE_HINTS.includes(identity.engine_hint), context);
  assert.ok(identity.size === null || (Number.isInteger(identity.size) && identity.size > 0), context);
  assert.ok(identity.uploader === null || typeof identity.uploader === 'string', context);
  if (identity.quantization !== null) {
    assert.ok(identity.quantization.bits > 0, context);
    assert.equal(typeof identity.quantization.label, 'string', context);
  }
  if (!identity.recognized) {
    assert.deepEqual([identity.family, identity.version, identity.size, identity.type, identity.modified], [null, null, null, null, false], context);
  }
  if (identity.group_key !== null) {
    assert.match(identity.group_key, new RegExp(`^v${SCHEME_VERSION}/[a-z0-9-]+/[a-z0-9.-]+/[0-9.xe]+[mbt]/(${TYPES.join('|')})$`), context);
    assert.ok(identity.recognized && !identity.modified, context);
    assert.ok(identity.quantization === null || identity.quantization.bits >= MIN_GROUPED_BITS, context);
    assert.ok(identity.family && identity.size && identity.type, context);
  }
}

test('every spelling of a model reads as that model and shares one key', () => {
  for (const { family, version, size, type, same } of GROUPS) {
    const keys = new Set();
    for (const name of same) {
      const identity = identify(name);
      assert.deepEqual(
        { recognized: identity.recognized, modified: identity.modified, family: identity.family, version: identity.version, size: identity.size, type: identity.type },
        { recognized: true, modified: false, family, version, size, type },
        name,
      );
      assert.notEqual(identity.group_key, null, name);
      keys.add(identity.group_key);
    }
    assert.equal(keys.size, 1, `${same[0]}: ${[...keys].join(' ')}`);
  }
});

test('no near miss shares a model\'s key', () => {
  for (const { same, near } of GROUPS) {
    const key = keyOf(same[0]);
    for (const name of near) {
      assert.notEqual(keyOf(name), key, `${name} must not be grouped with ${same[0]}`);
      assert.equal(sameGroup(name, same[0]), false, name);
    }
  }
});

test('the table puts every group to the test from both sides', () => {
  for (const { same, near } of GROUPS) {
    assert.ok(same.length >= 2, `${same[0]} needs a second spelling`);
    assert.ok(near.length >= 1, `${same[0]} needs a near miss`);
  }
});

test('a key stands for one family, version, size and type, and a label for one key', () => {
  const facts = new Map();
  const keys = new Map();
  const labels = new Map();
  const names = new Map();
  for (const name of everyName) {
    const { group_key, family, version, size, type, display_name } = identify(name);
    if (group_key === null) continue;
    const fact = JSON.stringify([family, version, size, type]);
    assert.equal(facts.get(group_key) ?? fact, fact, `${name} shares ${group_key} with another model`);
    assert.equal(keys.get(fact) ?? group_key, group_key, `${name} has a second key for ${fact}`);
    assert.equal(labels.get(display_name) ?? group_key, group_key, `${name}: "${display_name}" names two groups`);
    assert.equal(names.get(group_key) ?? display_name, display_name, `${name}: ${group_key} goes by two labels`);
    facts.set(group_key, fact);
    keys.set(fact, group_key);
    labels.set(display_name, group_key);
    names.set(group_key, display_name);
  }
  assert.ok(facts.size > GROUPS.length, 'the near misses add groups of their own');
});

test('a derivative is recognized as one and has no key', () => {
  for (const name of MODIFIED) {
    const identity = identify(name);
    assert.deepEqual([identity.recognized, identity.modified, identity.group_key], [true, true, null], name);
    assert.equal(identity.display_name, name);
  }
});

test('a name that cannot be read in full is unrecognized and has no key', () => {
  for (const name of UNRECOGNIZED) {
    const identity = identify(name);
    assert.deepEqual([identity.recognized, identity.modified, identity.group_key], [false, false, null], name);
    assert.equal(identity.display_name, name);
  }
});

test('a name that contradicts itself or its family is unrecognized', () => {
  // The first three are made up; the others are real names whose 1M is a context length that reads as a size.
  for (const name of [
    'Qwen/Qwen2.5-7B-Base-Instruct', 'Qwen/Qwen2.5-7B-14B-Instruct', 'Qwen/QwQ-32B-Instruct', 'Qwen/Qwen2.5-14B-Instruct-1M', 'internlm/internlm2_5-7b-chat-1m',
  ]) assert.equal(identify(name).recognized, false, name);
});

test('a file below 4 bits is known for what it is and has no key', () => {
  for (const name of BELOW_4_BITS) {
    const identity = identify(name);
    assert.deepEqual([identity.recognized, identity.modified, identity.group_key], [true, false, null], name);
    assert.ok(identity.quantization.bits < MIN_GROUPED_BITS, name);
  }
});

test('the quantization a name states is read, and none is made up', () => {
  for (const [name, expected] of Object.entries(QUANTIZATIONS)) {
    const { quantization } = identify(name);
    assert.deepEqual(quantization, expected && { bits: expected[0], label: expected[1] }, name);
  }
});

test('the shape of a name says where it comes from', () => {
  for (const [name, [uploader, engine_hint]] of Object.entries(SOURCES)) {
    const identity = identify(name);
    assert.deepEqual([identity.uploader, identity.engine_hint], [uploader, engine_hint], name);
  }
});

test('a local file is the model its file name says, wherever it lies', () => {
  const key = keyOf('Qwen/Qwen3-8B');
  for (const path of [
    'Qwen3-8B-Q4_K_M.gguf', '/models/Qwen3-8B-Q4_K_M.gguf', 'models/unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf', 'C:\\Users\\me\\models\\Qwen3-8B-Q8_0.gguf',
    '/models/Qwen_Qwen3-8B-Q6_K.gguf', '/models/qwen3-8b.Q5_K_M.GGUF', '/data/My Models/Qwen3-8B-f16.gguf',
  ]) assert.equal(keyOf(path), key, path);
  assert.equal(keyOf('/models/Qwen3-8B-Q3_K_M.gguf'), null);
  assert.equal(keyOf('/models/Qwen3-8B-abliterated-Q4_K_M.gguf'), null);
});

test('case does not change what a name stands for', () => {
  for (const { same } of GROUPS) {
    const key = keyOf(same[0]);
    for (const name of same) {
      assert.equal(keyOf(name.toLowerCase()), key, name.toLowerCase());
      assert.equal(keyOf(name.toUpperCase()), key, name.toUpperCase());
    }
  }
});

test('adding or changing a quantization of 4 bits or more never changes the key, and less than 4 removes it', () => {
  const kept = { ollama: ['-q4_K_M', '-q4_0', '-q5_K_M', '-q6_K', '-q8_0', '-fp16'], repository: ['-GGUF', '-4bit', '-8bit', '-MLX-6bit', '-AWQ', '-GPTQ-Int4', '-bf16', '-Q5_K_M-GGUF'] };
  const dropped = { ollama: ['-q3_K_M', '-q2_K'], repository: ['-3bit', '-2bit', '-Q3_K_S-GGUF'] };
  let checked = 0;
  for (const { same } of GROUPS) {
    const key = keyOf(same[0]);
    for (const name of same) {
      const style = isOllamaTag(name) ? 'ollama' : 'repository';
      // A short tag that stands for a longer one is one exact name; no real tag extends it.
      const stems = identify(name).quantization === null && !Object.hasOwn(OLLAMA_SHORT_TAGS, name) && identify(name).engine_hint !== 'file' ? [name] : [];
      if (GGUF_SUFFIX.test(name)) stems.push(name.replace(GGUF_SUFFIX, ''));
      for (const stem of stems) {
        for (const suffix of kept[style]) assert.equal(keyOf(stem + suffix), key, stem + suffix);
        for (const suffix of dropped[style]) assert.equal(keyOf(stem + suffix), null, stem + suffix);
        checked++;
      }
    }
  }
  assert.ok(checked > 300, `only ${checked} names were varied`);
});

test('changing the size, the version or the type always changes the key', () => {
  const typeWords = { instruct: 'instruct', base: 'base', reasoning: 'thinking' };
  const expected = new Map();
  for (const entry of FAMILIES.filter(family => !family.modified)) {
    for (const spelling of entry.names) {
      for (const size of entry.sizes) {
        for (const type of entry.type ? [entry.type] : Object.keys(typeWords)) {
          const name = [...spelling.split(' +'), size, ...(entry.type ? [] : [typeWords[type]])].join('-');
          const identity = identify(name);
          assert.deepEqual([identity.family, identity.version, identity.type], [entry.family, entry.version, type], name);
          assert.notEqual(identity.group_key, null, name);
          const fact = [entry.family, entry.version, size, type].join(' ');
          assert.equal(expected.get(identity.group_key) ?? fact, fact, `${name} shares its key with ${expected.get(identity.group_key)}`);
          expected.set(identity.group_key, fact);
        }
      }
    }
  }
  assert.equal(expected.size, new Set(expected.values()).size);
});

test('the family table is consistent with itself', () => {
  for (const entry of FAMILIES) {
    assert.ok(entry.names.length > 0, entry.family);
    if (entry.modified) continue;
    const sizes = [entry.default_size, ...Object.values(entry.size_names ?? {}), ...Object.keys(entry.ollama_releases ?? {})].filter(Boolean);
    for (const size of sizes) assert.ok(entry.sizes.includes(size), `${entry.label}: ${size} is not one of its sizes`);
    for (const type of [entry.type, ...Object.values(entry.untyped ?? {})].filter(Boolean)) assert.ok(TYPES.includes(type), `${entry.label}: ${type}`);
  }
  for (const uploader of KNOWN_UPLOADERS) assert.equal(uploader, uploader.toLowerCase());
  for (const [short, full] of Object.entries(OLLAMA_SHORT_TAGS)) {
    assert.notEqual(keyOf(full), null, full);
    assert.equal(keyOf(short), keyOf(full), short);
  }
});

test('identify answers for any string, the same way every time, within its documented values', () => {
  const random = seeded(20261119);
  const pick = list => list[Math.floor(random() * list.length)];
  const characters = [...'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.:/\\ @()[]{}+*?^$|\'"%#\n\t\u00e9\u4e2d\ud83d\ude00'];
  const words = [
    ...new Set(everyName.flatMap(name => name.split(/[-_:/\\. ]+/))),
    'latest', 'gguf', 'constructor', '__proto__', 'toString', 'hasOwnProperty', '1e999b', '00000000000000000000b', '99999999999999999999x7b', 'e', 'x', 'q', 'v',
  ];
  const separators = ['-', '_', ':', '/', '\\', '.', ' ', ''];
  const names = ['constructor', '__proto__', 'hf.co/', 'hf.co//', '/', ':', '.gguf', 'a/b/c', '\\', 'latest', ':latest'];
  for (let i = 0; i < 4000; i++) {
    names.push(Array.from({ length: Math.floor(random() * 40) }, () => pick(characters)).join(''));
    names.push(Array.from({ length: 1 + Math.floor(random() * 8) }, () => pick(words) + pick(separators)).join(''));
    // A real name with something added is where a wrong reading would do harm.
    names.push(pick(everyName) + pick(separators) + pick(words));
  }
  let grouped = 0;
  for (const name of names) {
    const identity = identify(name);
    assertWellFormed(identity, name);
    assert.deepEqual(identify(name), identity, JSON.stringify(name));
    if (identity.group_key !== null) grouped++;
  }
  assert.ok(grouped > 200, `only ${grouped} of the generated names reached a group`);
});

test('sameGroup holds for a name and itself, for two spellings, and for nothing else', () => {
  assert.equal(sameGroup('qwen2.5:0.5b', 'mlx-community/Qwen2.5-0.5B-Instruct-4bit'), true);
  assert.equal(sameGroup('mlx-community/Qwen2.5-0.5B-Instruct-4bit', 'Qwen/Qwen2.5-0.5B-Instruct'), true);
  assert.equal(sameGroup('my-model', 'my-model'), true);
  assert.equal(sameGroup('my-model', 'my-other-model'), false);
  assert.equal(sameGroup('hermes3:8b', 'NousResearch/Hermes-3-Llama-3.1-8B'), false);
  assert.equal(sameGroup('gemma3:latest', 'llama3.2:latest'), false);
  for (const { same } of GROUPS) for (const name of same) assert.equal(sameGroup(same[0], name) && sameGroup(name, same[0]), true, name);
});

test('variants are ordered least compressed first, the same way on every node', () => {
  const variants = [
    'qwen2.5:0.5b', 'mlx-community/Qwen2.5-0.5B-Instruct-4bit', 'qwen2.5:0.5b-instruct-q8_0', 'bartowski/Qwen2.5-0.5B-Instruct-GGUF', 'Qwen/Qwen2.5-0.5B-Instruct',
    'qwen2.5:0.5b-instruct-fp16', 'qwen2.5:0.5b-instruct-q5_K_M',
  ];
  const ordered = orderVariants(variants);
  assert.deepEqual(ordered, [
    // Full precision by convention, then stated full precision, 8 and 5 bits, then the 4-bit files by name.
    'Qwen/Qwen2.5-0.5B-Instruct', 'qwen2.5:0.5b-instruct-fp16', 'qwen2.5:0.5b-instruct-q8_0', 'qwen2.5:0.5b-instruct-q5_K_M',
    'bartowski/Qwen2.5-0.5B-Instruct-GGUF', 'mlx-community/Qwen2.5-0.5B-Instruct-4bit', 'qwen2.5:0.5b',
  ]);
  assert.deepEqual(orderVariants(variants.toReversed()), ordered);
  assert.deepEqual(orderVariants(variants.toSorted()), ordered);
});
