// Random-access reads and writes on one OPFS file. Synchronous access handles
// exist only in workers, and they are the only way to write a file in place
// without rewriting it on every change.
let handle = null;

const OPERATIONS = {
  async open({ path, length }) {
    let dir = await navigator.storage.getDirectory();
    for (const name of path.slice(0, -1)) dir = await dir.getDirectoryHandle(name, { create: true });
    const file = await dir.getFileHandle(path.at(-1), { create: true });
    handle = await file.createSyncAccessHandle();
    // Reserving the full size up front surfaces a storage quota problem before any download.
    if (handle.getSize() !== length) handle.truncate(length);
  },
  write({ position, data }) {
    handle.write(data, { at: position });
  },
  read({ position, length }) {
    const data = new Uint8Array(length);
    if (handle.read(data, { at: position }) !== length) throw new Error('Read past the end of the file');
    return data;
  },
  close() {
    handle?.flush();
    handle?.close();
    handle = null;
  },
};

onmessage = async ({ data: { id, operation, ...args } }) => {
  try {
    postMessage({ id, result: await OPERATIONS[operation](args) });
  } catch (e) {
    postMessage({ id, error: e.message });
  }
};
