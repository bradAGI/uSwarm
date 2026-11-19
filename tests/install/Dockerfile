# Debian with Node.js, plus what the installer tests need: systemd to check and boot
# the units, and git to fetch a release with.
FROM node:22-bookworm-slim
RUN apt-get update \
  && apt-get install -y --no-install-recommends systemd git ca-certificates \
  && rm -rf /var/lib/apt/lists/*
