// The Anthropic tag: `/v1/messages` in Anthropic's format and event sequence (src/server/http/anthropic-api.ts).
import { answerInference } from '../answer-inference.ts';
import type { Infer } from '../answer-inference.ts';
import * as anthropic from '../anthropic-api.ts';
import type { Routes } from './route.ts';

export const anthropicRoutes = (infer: Infer): Routes => ({
  'POST /v1/messages': (request, response) => answerInference(infer, request, response, anthropic.messages, true),
});
