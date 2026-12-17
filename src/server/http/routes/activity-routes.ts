// The Activity tag: CSV exports for the owner's records, each offered as a file to keep under a
// name that says what it is, and the log of this node's own requests.
import { ACTIVITY_PERIODS, MAX_REQUEST_ROWS } from '../../../shared/economy/activity.ts';
import { HttpError } from '../http-error.ts';
import { SECURITY_HEADERS } from '../send-json.ts';
import type { Routes } from './route.ts';

const csvHeaders = name => ({
  'Content-Type': 'text/csv; charset=utf-8',
  'Content-Disposition': `attachment; filename="${name}"`,
  'Cache-Control': 'no-store',
  'X-Frame-Options': 'DENY',
  ...SECURITY_HEADERS,
});

const periodOf = url => {
  const days = Number(url.searchParams.get('days'));
  if (!ACTIVITY_PERIODS.includes(days)) throw new HttpError(400, 'invalid_request', `days must be one of: ${ACTIVITY_PERIODS.join(', ')}`);
  return days;
};

export const activityRoutes = (facade): Routes => ({
  'GET /api/activity/requests': (request, response, url) => {
    const days = periodOf(url);
    const asked = url.searchParams.get('limit');
    const limit = asked === null ? MAX_REQUEST_ROWS : Number(asked);
    if (!Number.isInteger(limit) || limit < 1 || limit > MAX_REQUEST_ROWS) throw new HttpError(400, 'invalid_request', `limit must be a whole number from 1 to ${MAX_REQUEST_ROWS}`);
    return facade.activityRequests(days, limit);
  },
  'GET /api/activity/export': (request, response, url) => {
    const days = periodOf(url);
    response.writeHead(200, csvHeaders(`uswarm-activity-${days}-days.csv`)).end(facade.activityCsv(days));
  },
});
