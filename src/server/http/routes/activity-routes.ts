// The Activity tag: CSV exports for the owner's records, each offered as a file to keep under a
// name that says what it is.
import { ACTIVITY_PERIODS } from '../../../shared/economy/activity.ts';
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

export const activityRoutes = (facade): Routes => ({
  'GET /api/activity/export': (request, response, url) => {
    const days = Number(url.searchParams.get('days'));
    if (!ACTIVITY_PERIODS.includes(days)) throw new HttpError(400, 'invalid_request', `days must be one of: ${ACTIVITY_PERIODS.join(', ')}`);
    response.writeHead(200, csvHeaders(`uswarm-activity-${days}-days.csv`)).end(facade.activityCsv(days));
  },
  'GET /api/payments/export': (request, response) => {
    response.writeHead(200, csvHeaders('uswarm-payments.csv')).end(facade.paymentsCsv());
  },
});
