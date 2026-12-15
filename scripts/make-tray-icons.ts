// Makes the Windows and Linux tray icons from build/icon.png, with Electron's own image code:
// build/tray.png and build/tray@2x.png (32 and 64 px) and build/tray.ico (16 to 256 px, from
// which Windows picks the size for each display scale). The macOS template icons are drawn by
// hand, black on transparent, and are not made here. Run: npm run icons:tray
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { app, nativeImage } from 'electron';
import type { NativeImage } from 'electron';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const ICO_SIZES = [16, 20, 24, 32, 40, 48, 64, 256];

// Halves until within twice the size asked for, then resizes once: one big step loses thin lines.
function scaled(source: NativeImage, size: number): NativeImage {
  let image = source;
  while (image.getSize().width / 2 >= size * 2) image = image.resize({ width: Math.round(image.getSize().width / 2), quality: 'best' });
  return image.resize({ width: size, height: size, quality: 'best' });
}

// An .ico whose images are PNGs, which Windows has read since Vista.
function icoOf(images: { size: number; png: Buffer }[]): Buffer {
  const directory = Buffer.alloc(6 + 16 * images.length);
  directory.writeUInt16LE(1, 2);
  directory.writeUInt16LE(images.length, 4);
  let offset = directory.length;
  images.forEach(({ size, png }, i) => {
    const entry = 6 + 16 * i;
    directory[entry] = directory[entry + 1] = size >= 256 ? 0 : size;
    directory.writeUInt16LE(1, entry + 4);
    directory.writeUInt16LE(32, entry + 6);
    directory.writeUInt32LE(png.length, entry + 8);
    directory.writeUInt32LE(offset, entry + 12);
    offset += png.length;
  });
  return Buffer.concat([directory, ...images.map(image => image.png)]);
}

// Electron is ready only once this module has loaded, so the work waits for it rather than awaiting it here.
app.whenReady().then(() => {
  const source = nativeImage.createFromPath(`${ROOT}build/icon.png`);
  if (source.isEmpty()) throw new Error('build/icon.png could not be read');
  const pngOf = (size: number) => scaled(source, size).toPNG();
  writeFileSync(`${ROOT}build/tray.ico`, icoOf(ICO_SIZES.map(size => ({ size, png: pngOf(size) }))));
  writeFileSync(`${ROOT}build/tray.png`, pngOf(32));
  writeFileSync(`${ROOT}build/tray@2x.png`, pngOf(64));
  console.log('Wrote build/tray.ico, build/tray.png and build/tray@2x.png');
  app.quit();
});
