// How much disk the models on this device take, for the Library's footer: the size of each model
// counted once, whichever engines serve it, and of the files in the models folder no engine serves.

interface ModelOnDisk {
  model_id?: string | null;
  local_path?: string | null;
  file_bytes?: number | null;
}

// The bytes the models take and how many models that counts; a model whose size is not known is
// counted in `unsized` instead. A model is one file or folder (`local_path`) where it has one, else one id.
export function diskUsage(models: ModelOnDisk[]): { bytes: number; count: number; unsized: number } {
  const seen = new Set<string>();
  let bytes = 0;
  let count = 0;
  let unsized = 0;
  for (const model of models) {
    const key = model.local_path || model.model_id;
    if (!key || seen.has(key)) continue;
    seen.add(key);
    if (Number(model.file_bytes) > 0) {
      bytes += Number(model.file_bytes);
      count += 1;
    } else {
      unsized += 1;
    }
  }
  return { bytes, count, unsized };
}
