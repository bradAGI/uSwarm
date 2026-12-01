# Machines for the installer tests, each with Node.js and what the tests need: systemd to
# check and boot the units, and git to fetch a release with.
FROM node:22-bookworm-slim AS debian
RUN apt-get update \
  && apt-get install -y --no-install-recommends systemd git ca-certificates \
  && rm -rf /var/lib/apt/lists/*

# Ubuntu's own Node.js is older than 22, so a server gets the official build, which is what
# is copied in here: the same files the nodejs.org tarball puts under /usr/local.
FROM ubuntu:24.04 AS ubuntu
COPY --from=debian /usr/local/bin/node /usr/local/bin/node
COPY --from=debian /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
  && apt-get update \
  && apt-get install -y --no-install-recommends systemd git ca-certificates \
  && rm -rf /var/lib/apt/lists/*
