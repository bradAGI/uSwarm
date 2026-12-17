FROM node:22-slim
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev --ignore-scripts --no-audit --no-fund \
  && mkdir -p /data \
  && chown -R node:node /data \
  && chmod 700 /data
# The node and its GPU pipeline workers: the desktop shell (src/desktop) and the tests stay out.
COPY LICENSE TERMS.md PRIVACY.md THIRD_PARTY_NOTICES.txt ./
COPY src/server src/server
COPY src/shared src/shared
COPY src/page src/page
COPY workers workers
USER node
EXPOSE 8000
# /healthz answers whenever the process does (docs/12-server.md); the image has no curl, so Node asks.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD node -e "fetch('http://127.0.0.1:8000/healthz').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
# Listens on every interface inside the container; the compose file publishes it on loopback only,
# and a request through Docker's gateway needs the control token printed at start.
# Arguments given to the container (compose's `command`) are added to these.
ENTRYPOINT ["node", "src/server/cli.ts", "--host", "0.0.0.0", "--data-dir", "/data"]
