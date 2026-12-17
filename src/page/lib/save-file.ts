// Offers text the page made as a file to keep, under `name`, as a download from the page itself.
export function saveFile(name: string, text: string, type = 'application/json') {
  const link = document.createElement('a');
  link.download = name;
  link.href = URL.createObjectURL(new Blob([text], { type }));
  link.click();
  URL.revokeObjectURL(link.href);
}
