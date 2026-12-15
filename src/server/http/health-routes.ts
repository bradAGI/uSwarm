// `GET /healthz` and `GET /readyz`, for a container's health check, a supervisor or a load
// balancer. `/healthz` says the process answers, and is 200 whenever it does. `/readyz` says
// whether the node is ready to serve (`NodeFacade.readiness`): 200 with each check, or 503 with a
// `not_ready` problem whose `checks` say what is not. Neither names an engine, a peer or a
// setting, so both answer before the control token is asked for (http-server.ts).
import { HttpError } from './http-error.ts';
import type { Routes } from './routes/route.ts';

export const healthRoutes = (facade): Routes => ({
  'GET /healthz': () => ({ status: 'ok' }),
  'GET /readyz': () => {
    const { ready, checks } = facade.readiness();
    if (!ready) throw new HttpError(503, 'not_ready', 'The node is not ready to serve', { checks });
    return { status: 'ready', checks };
  },
});
