// One side of an iroh QUIC stream held in memory: `recv` reads exactly from the bytes a peer sent,
// `send` keeps what is written back. For tests of code that answers a stream a peer opened, sent
// exactly the bytes a hostile peer would send; the iroh transport itself is tested over iroh.
// `hold` keeps the request from arriving until `release()`, as a peer that opens a stream and says
// nothing does.
export function memoryStream(request: Buffer | null = null, { hold = false } = {}) {
  let release: () => void = () => {};
  const held = hold ? new Promise<void>(resolve => { release = resolve; }) : Promise.resolve();
  let input = request ?? Buffer.alloc(0);
  const written: Buffer[] = [];
  const side = {
    stopped: false,
    finished: false,
    recv: {
      async readExact(length: number) {
        await held;
        if (input.length < length) throw new Error('stream ended early');
        const chunk = input.subarray(0, length);
        input = input.subarray(length);
        return Array.from(chunk);
      },
      stop: async (_code?: bigint) => { side.stopped = true; },
    },
    send: {
      async writeAll(bytes: number[]) { written.push(Buffer.from(bytes)); },
      finish: async () => { side.finished = true; },
      reset: async (_code?: bigint) => {},
    },
    release: () => release(),
    // Everything written back so far, in order.
    written: () => Buffer.concat(written),
  };
  return side;
}
