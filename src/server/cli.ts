#!/usr/bin/env node
// The uswarm command: runs a node, or talks to one that is running (src/server/cli/cli-commands.ts).
import { runCli } from './cli/cli-commands.ts';
import { log } from './core/logger.ts';

runCli(process.argv.slice(2), { stdout: process.stdout, stderr: process.stderr, stdin: process.stdin, env: process.env }).then(outcome => {
  if (outcome !== 'running') process.exitCode = outcome;
}, e => {
  log.error(e);
  process.exit(1);
});
