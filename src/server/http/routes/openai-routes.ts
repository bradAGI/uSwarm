// The OpenAI tag: chat completions, completions and embeddings in OpenAI's formats, each a
// translator from its wording to the node's one request shape and back (src/server/http/openai-api.ts).
import { answerInference } from '../answer-inference.ts';
import type { Infer } from '../answer-inference.ts';
import * as openai from '../openai-api.ts';
import type { Routes } from './route.ts';

export const openaiRoutes = (infer: Infer): Routes => ({
  'POST /v1/chat/completions': (request, response) => answerInference(infer, request, response, openai.chatCompletions, false),
  'POST /v1/completions': (request, response) => answerInference(infer, request, response, openai.completions, false),
  'POST /v1/embeddings': (request, response) => answerInference(infer, request, response, openai.embeddings, false),
});
