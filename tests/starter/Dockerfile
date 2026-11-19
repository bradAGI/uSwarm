# The node as its own image ships it, with the Ollama program beside it: the one place
# these tests can watch a node start and stop a real Ollama without installing one.
ARG NODE_IMAGE
FROM ollama/ollama:latest AS ollama
FROM ${NODE_IMAGE}
# Ollama checks the registry's certificate, and the slim image carries no authorities.
RUN apt-get update \
  && apt-get install -y --no-install-recommends ca-certificates \
  && rm -rf /var/lib/apt/lists/*
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
