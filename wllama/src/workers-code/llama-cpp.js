// Start the main llama.cpp
let wllamaMalloc;
let wllamaStart;
let wllamaAction;
let wllamaExit;
let wllamaDebug;

let Module = null;

//////////////////////////////////////////////////////////////
// UTILS
//////////////////////////////////////////////////////////////

// send message back to main thread
const msg = (data, transfer) => postMessage(data, transfer);

// Memory64 helpers: WASM pointers are BigInt, JS TypedArray APIs need Number
const toNum = (v) => typeof v === 'bigint' ? Number(v) : v;
const toBig = (v) => typeof v === 'bigint' ? v : BigInt(v);

// Convert CPP log into JS log
const cppLogToJSLog = (line) => {
  const matched = line.match(/@@(DEBUG|INFO|WARN|ERROR)@@(.*)/);
  return !!matched
    ? {
        level: (matched[1] === 'INFO' ? 'debug' : matched[1]).toLowerCase(),
        text: matched[2],
      }
    : { level: 'log', text: line };
};

// Get module config that forwards stdout/err to main thread
const getWModuleConfig = (_argMainScriptBlob) => {
  var pathConfig = RUN_OPTIONS.pathConfig;
  var pthreadPoolSize = RUN_OPTIONS.nbThread;
  var argMainScriptBlob = _argMainScriptBlob;

  if (!pathConfig['wllama.wasm']) {
    throw new Error('"wllama.wasm" is missing in pathConfig');
  }
  return {
    noInitialRun: true,
    print: function (text) {
      if (arguments.length > 1)
        text = Array.prototype.slice.call(arguments).join(' ');
      msg({ verb: 'console.log', args: [text] });
    },
    printErr: function (text) {
      if (arguments.length > 1)
        text = Array.prototype.slice.call(arguments).join(' ');
      const logLine = cppLogToJSLog(text);
      msg({ verb: 'console.' + logLine.level, args: [logLine.text] });
    },
    locateFile: function (filename, basePath) {
      const p = pathConfig[filename];
      const truncate = (str) =>
        str.length > 128 ? `${str.substr(0, 128)}...` : str;
      if (filename.match(/wllama\.worker\.js/)) {
        msg({
          verb: 'console.error',
          args: [
            '"wllama.worker.js" is removed from v2.2.1. Hint: make sure to clear browser\'s cache.',
          ],
        });
      } else {
        msg({
          verb: 'console.debug',
          args: [`Loading "${filename}" from "${truncate(p)}"`],
        });
        return p;
      }
    },
    mainScriptUrlOrBlob: argMainScriptBlob,
    pthreadPoolSize,
    wasmMemory: pthreadPoolSize > 1 ? getWasmMemory() : null,
    onAbort: function (text) {
      msg({ verb: 'signal.abort', args: [text] });
    },
  };
};

// Get the memory to be used by wasm. (Only used in multi-thread mode)
// Because we have a weird OOM issue on iOS, we need to try some values
// See: https://github.com/emscripten-core/emscripten/issues/19144
//      https://github.com/godotengine/godot/issues/70621
const getWasmMemory = () => {
  // Quick check: bail early if shared Memory64 isn't supported at all
  try {
    const test = new WebAssembly.Memory({
      initial: 1n, maximum: 2n, shared: true, index: 'i64',
    });
    // Immediately discard — just testing feature support
  } catch (e) {
    throw new Error(
      'Cannot allocate WebAssembly.Memory: shared Memory64 is not supported ' +
      'in this browser. Multi-thread mode requires shared Memory64. ' +
      'Falling back to single-thread.'
    );
  }
  let minBytes = 128 * 1024 * 1024;
  let maxBytes = 16 * 1024 * 1024 * 1024; // 16GB — match build flag sMAXIMUM_MEMORY
  let stepBytes = 512 * 1024 * 1024; // step down 512MB at a time for faster convergence
  while (maxBytes > minBytes) {
    try {
      // Memory64 requires BigInt page counts.
      const initialPages = BigInt(minBytes / 65536);
      const maximumPages = BigInt(maxBytes / 65536);
      const wasmMemory = new WebAssembly.Memory({
        initial: initialPages,
        maximum: maximumPages,
        shared: true,
        index: 'i64',
      });
      return wasmMemory;
    } catch (e) {
      maxBytes -= stepBytes;
      continue; // retry
    }
  }
  throw new Error('Cannot allocate WebAssembly.Memory');
};

//////////////////////////////////////////////////////////////
// MEMFS PATCH
//////////////////////////////////////////////////////////////

/**
 * By default, emscripten uses memfs. The way it works is by
 * allocating new Uint8Array in javascript heap. This is not good
 * because it requires files to be copied to wasm heap each time
 * a file is read.
 *
 * HeapFS is an alternative, which resolves this problem by
 * allocating space for file directly inside wasm heap. This
 * allows us to mmap without doing any copy.
 *
 * For llama.cpp, this is great because we use MAP_SHARED
 *
 * Ref: https://github.com/ngxson/wllama/pull/39
 * Ref: https://github.com/emscripten-core/emscripten/blob/main/src/library_memfs.js
 *
 * Note 29/05/2024 @ngxson
 * Due to ftell() being limited to MAX_LONG, we cannot load files bigger than 2^31 bytes (or 2GB)
 * Ref: https://github.com/emscripten-core/emscripten/blob/main/system/lib/libc/musl/src/stdio/ftell.c
 */

const fsNameToFile = {}; // map Name => File
const fsIdToFile = {}; // map ID => File
let currFileId = 0;

// Patch and redirect memfs calls to wllama
const patchMEMFS = () => {
  const m = Module;
  // save functions
  m.MEMFS.stream_ops._read = m.MEMFS.stream_ops.read;
  m.MEMFS.stream_ops._write = m.MEMFS.stream_ops.write;
  m.MEMFS.stream_ops._llseek = m.MEMFS.stream_ops.llseek;
  m.MEMFS.stream_ops._allocate = m.MEMFS.stream_ops.allocate;
  m.MEMFS.stream_ops._mmap = m.MEMFS.stream_ops.mmap;
  m.MEMFS.stream_ops._msync = m.MEMFS.stream_ops.msync;

  const patchStream = (stream) => {
    const name = stream.node.name;
    if (fsNameToFile[name]) {
      const f = fsNameToFile[name];
      stream.node.contents = m.HEAPU8.subarray(toNum(f.ptr), toNum(f.ptr) + f.size);
      stream.node.usedBytes = f.size;
    }
  };

  // replace "read" functions
  m.MEMFS.stream_ops.read = function (
    stream,
    buffer,
    offset,
    length,
    position
  ) {
    patchStream(stream);
    return m.MEMFS.stream_ops._read(stream, buffer, offset, length, position);
  };
  m.MEMFS.ops_table.file.stream.read = m.MEMFS.stream_ops.read;

  // replace "llseek" functions
  m.MEMFS.stream_ops.llseek = function (stream, offset, whence) {
    patchStream(stream);
    return m.MEMFS.stream_ops._llseek(stream, offset, whence);
  };
  m.MEMFS.ops_table.file.stream.llseek = m.MEMFS.stream_ops.llseek;

  // replace "mmap" functions
  m.MEMFS.stream_ops.mmap = function (stream, length, position, prot, flags) {
    patchStream(stream);
    const name = stream.node.name;
    if (fsNameToFile[name]) {
      const f = fsNameToFile[name];
      return {
        ptr: toBig(f.ptr) + toBig(position),
        allocated: false,
      };
    } else {
      return m.MEMFS.stream_ops._mmap(stream, length, position, prot, flags);
    }
  };
  m.MEMFS.ops_table.file.stream.mmap = m.MEMFS.stream_ops.mmap;

  // mount FS
  m.FS.mkdir('/models');
  m.FS.mount(m.MEMFS, { root: '.' }, '/models');
};

// Pre-grow WASM memory incrementally to avoid single huge grow() calls
// which can fail even when total system memory is sufficient.
// Chrome/V8 may reject large single-step growths but accept incremental ones.
const preGrowMemory = (targetBytes) => {
  const m = Module;
  const step = 512 * 1024 * 1024; // 512MB increments
  let current = m.HEAPU8.length;
  while (current < targetBytes) {
    const next = Math.min(current + step, targetBytes);
    const result = m.growMemory(next);
    if (!result) {
      const currentMB = Math.round(current / 1024 / 1024);
      const targetMB = Math.round(targetBytes / 1024 / 1024);
      msg({ verb: 'console.warn', args: [
        `[heapfs] Memory growth stalled at ${currentMB} MB (target: ${targetMB} MB)`
      ]});
      break; // let memalign try anyway — dlmalloc might still succeed
    }
    current = m.HEAPU8.length;
  }
};

// Allocate a new file in wllama heapfs, returns file ID
// Memory64: bypass Module.mmapAlloc because Emscripten's zeroMemory
// passes BigInt pointers to HEAPU8.fill() which throws
// "Cannot convert a BigInt value to a number"
const heapfsAlloc = (name, size) => {
  if (size < 1) {
    throw new Error('File size must be bigger than 0');
  }
  const m = Module;
  const alignedSize = Math.ceil(size / 65536) * 65536;
  // Pre-grow WASM memory in increments (avoids single huge grow that Chrome may reject)
  const overhead = 512 * 1024 * 1024; // 512MB for tokenizer + KV cache + dlmalloc metadata
  preGrowMemory(alignedSize + overhead);
  const ptr = m._emscripten_builtin_memalign(toBig(65536), toBig(alignedSize));
  // Check for allocation failure (null pointer)
  if (!ptr || (typeof ptr === 'bigint' && ptr === 0n)) {
    const sizeMB = Math.round(size / 1024 / 1024);
    throw new Error(
      `Failed to allocate ${sizeMB} MB in WASM heap for model file. ` +
      `Try a smaller model or quantization.`
    );
  }
  // Only zero-fill the alignment padding (fileWrite overwrites the rest)
  if (alignedSize > size) {
    const padStart = toNum(ptr) + size;
    const padEnd = toNum(ptr) + alignedSize;
    m.HEAPU8.fill(0, padStart, padEnd);
  }
  const file = {
    ptr: ptr,
    size: size,
    id: currFileId++,
  };
  fsIdToFile[file.id] = file;
  fsNameToFile[name] = file;
  return file.id;
};

// Add new file to wllama heapfs, return number of written bytes
const heapfsWrite = (id, buffer, offset) => {
  const m = Module;
  if (fsIdToFile[id]) {
    const { ptr, size } = fsIdToFile[id];
    const afterWriteByte = offset + buffer.byteLength;
    if (afterWriteByte > size) {
      throw new Error(
        `File ID ${id} write out of bound, afterWriteByte = ${afterWriteByte} while size = ${size}`
      );
    }
    m.HEAPU8.set(buffer, toNum(ptr) + offset);
    return buffer.byteLength;
  } else {
    throw new Error(`File ID ${id} not found in heapfs`);
  }
};

//////////////////////////////////////////////////////////////
// MAIN CODE
//////////////////////////////////////////////////////////////

// Memory64: bypass cwrap, call raw WASM exports with BigInt pointers directly
const ptrToStr = (ptr) => {
  const n = toNum(ptr);
  return n ? Module.UTF8ToString(n) : '';
};
const strToPtr = (str) => {
  const len = Module.lengthBytesUTF8(str) + 1;
  const ptr = Module._malloc(toBig(len));
  Module.stringToUTF8(str, toNum(ptr), len);
  return ptr;
};

onmessage = async (e) => {
  if (!e.data) return;
  const { verb, args, callbackId } = e.data;

  if (!callbackId) {
    msg({ verb: 'console.error', args: ['callbackId is required', e.data] });
    return;
  }

  if (verb === 'module.init') {
    const argMainScriptBlob = args[0];
    try {
      Module = getWModuleConfig(argMainScriptBlob);
      Module.onRuntimeInitialized = () => {
        // async call once module is ready
        // init FS
        patchMEMFS();
        // Memory64: call raw WASM exports with explicit BigInt conversion
        // Note: JSPI wraps these exports with WebAssembly.promising, so they return Promises
        // Note: second param of wllama_malloc is uint32_t (i32), only first param (size_t) is i64
        wllamaMalloc = async (size, alignment) =>
          await Module['_wllama_malloc'](toBig(size), alignment);
        wllamaStart = async () => ptrToStr(await Module['_wllama_start']());
        wllamaAction = async (actionStr, inputPtr) => {
          const sPtr = strToPtr(actionStr);
          const result = await Module['_wllama_action'](toBig(sPtr), toBig(inputPtr));
          Module['_free'](sPtr);
          return result;
        };
        wllamaExit = async () => ptrToStr(await Module['_wllama_exit']());
        wllamaDebug = async () => ptrToStr(await Module['_wllama_debug']());
        msg({ callbackId, result: null });
      };
      wModuleInit();
    } catch (err) {
      msg({ callbackId, err });
    }
    return;
  }

  if (verb === 'fs.alloc') {
    const argFilename = args[0];
    const argSize = args[1];
    try {
      // create blank file
      const emptyBuffer = new ArrayBuffer(0);
      Module['FS_createDataFile'](
        '/models',
        argFilename,
        emptyBuffer,
        true,
        true,
        true
      );
      // alloc data on heap
      const fileId = heapfsAlloc(argFilename, argSize);
      msg({ callbackId, result: { fileId } });
    } catch (err) {
      msg({ callbackId, err });
    }
    return;
  }

  if (verb === 'fs.write') {
    const argFileId = args[0];
    const argBuffer = args[1];
    const argOffset = args[2];
    try {
      const writtenBytes = heapfsWrite(argFileId, argBuffer, argOffset);
      msg({ callbackId, result: { writtenBytes } });
    } catch (err) {
      msg({ callbackId, err });
    }
    return;
  }

  if (verb === 'wllama.start') {
    try {
      const result = await wllamaStart();
      msg({ callbackId, result });
    } catch (err) {
      msg({ callbackId, err });
    }
    return;
  }

  if (verb === 'wllama.action') {
    const argAction = args[0];
    const argEncodedMsg = args[1];
    try {
      const inputPtr = await wllamaMalloc(argEncodedMsg.byteLength, 0);
      // copy data to wasm heap
      const inputBuffer = new Uint8Array(
        Module.HEAPU8.buffer,
        toNum(inputPtr),
        argEncodedMsg.byteLength
      );
      inputBuffer.set(argEncodedMsg, 0);
      const outputPtr = await wllamaAction(argAction, inputPtr);
      // length of output buffer is written at the first 4 bytes of input buffer
      const outputLen = new Uint32Array(Module.HEAPU8.buffer, toNum(inputPtr), 1)[0];
      // copy the output buffer to JS heap
      const outputBuffer = new Uint8Array(outputLen);
      const outputSrcView = new Uint8Array(
        Module.HEAPU8.buffer,
        toNum(outputPtr),
        outputLen
      );
      outputBuffer.set(outputSrcView, 0); // copy it
      msg({ callbackId, result: outputBuffer }, [outputBuffer.buffer]);
    } catch (err) {
      msg({ callbackId, err });
    }
    return;
  }

  if (verb === 'wllama.exit') {
    try {
      const result = await wllamaExit();
      msg({ callbackId, result });
    } catch (err) {
      msg({ callbackId, err });
    }
    return;
  }

  if (verb === 'wllama.debug') {
    try {
      const result = await wllamaDebug();
      msg({ callbackId, result });
    } catch (err) {
      msg({ callbackId, err });
    }
    return;
  }
};
