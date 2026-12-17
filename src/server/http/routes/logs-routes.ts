// The Logs tag: the last lines the node logged, kept in memory (src/server/core/logger.ts), for
// the owner to read back in the page. Behind the same guards as every other control route.
import { LOG_LEVELS, LOG_RING_SIZE } from '../../core/logger.ts';
import type { LogLevel } from '../../core/logger.ts';
import { HttpError } from '../http-error.ts';
import type { Routes } from './route.ts';

export const logsRoutes = (facade): Routes => ({
  'GET /api/logs': (request, response, url) => {
    const level = (url.searchParams.get('level') ?? 'debug') as LogLevel;
    if (!LOG_LEVELS.includes(level)) throw new HttpError(400, 'invalid_request', `level must be one of: ${LOG_LEVELS.join(', ')}`);
    const asked = url.searchParams.get('limit');
    const limit = asked === null ? LOG_RING_SIZE : Number(asked);
    if (!Number.isInteger(limit) || limit < 1 || limit > LOG_RING_SIZE) throw new HttpError(400, 'invalid_request', `limit must be a whole number from 1 to ${LOG_RING_SIZE}`);
    return facade.recentLogs({ level, limit });
  },
});
