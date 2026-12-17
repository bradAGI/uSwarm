// Whether a model file fits in this device's memory: the hint Get Models shows beside each file.
// A model runs from whichever holds more, the GPU's own memory or system memory (llama.cpp falls back
// to the CPU), and needs about a fifth more than its file for the context cache and the runtime. It
// fits when that is within 80% of the memory, so the rest of the machine keeps room; it is tight when
// it is within all of it; otherwise it is too large. On unified memory (Apple Silicon) the GPU may use
// three quarters of system memory, as Metal allows by default.

// What a model needs beside its file, as a share of the file.
export const MEMORY_OVERHEAD = 1.2;
// The share of memory a model may take and still leave the machine comfortable.
export const COMFORT_SHARE = 0.8;
// The share of unified memory the GPU may use.
export const UNIFIED_GPU_SHARE = 0.75;

const GIB = 1024 ** 3;
const MIB = 1024 ** 2;

export type MemoryFit = 'fits' | 'tight' | 'too-large';

// What a chip says for each answer, and its tone.
export const MEMORY_FIT_TEXT: Record<MemoryFit, { label: string; tone: string }> = {
  fits: { label: 'Fits', tone: 'ok' },
  tight: { label: 'Tight', tone: 'unverified' },
  'too-large': { label: 'Too large', tone: 'err' },
};

// The memory a model can run from on this device, in bytes, from the GPU Pool's account of the
// machine (`state.pipeline`: `system_memory_gb`, `unified_memory`, and `env.vram_mb` where a GPU was
// found); null when nothing says.
export function memoryRoom(pipeline: { system_memory_gb?: number; unified_memory?: boolean; env?: { vram_mb?: number } | null } | null | undefined): number | null {
  const system = Number(pipeline?.system_memory_gb) > 0 ? Number(pipeline.system_memory_gb) * GIB : 0;
  const vram = Number(pipeline?.env?.vram_mb) > 0 ? Number(pipeline.env.vram_mb) * MIB : 0;
  const room = pipeline?.unified_memory ? system * UNIFIED_GPU_SHARE : Math.max(system, vram);
  return room > 0 ? room : null;
}

// Whether a file of `fileBytes` fits in `room` bytes of memory; null when either is not known.
export function memoryFit(fileBytes: number | null | undefined, room: number | null): MemoryFit | null {
  if (!(Number(fileBytes) > 0) || !room) return null;
  const need = Number(fileBytes) * MEMORY_OVERHEAD;
  return need <= room * COMFORT_SHARE ? 'fits' : need <= room ? 'tight' : 'too-large';
}
