FROM node:22-slim
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY index.html icon.svg sidecar.png ./
COPY lib lib
COPY server server
EXPOSE 8000
# Listens on every interface inside the container; the compose file publishes it on loopback only.
# Arguments given to the container (compose's `command`) are added to these.
ENTRYPOINT ["node", "server/node.js", "--host", "0.0.0.0", "--data-dir", "/data"]
