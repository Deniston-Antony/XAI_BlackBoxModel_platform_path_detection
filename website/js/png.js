// Reads the pixels of a PNG file without a canvas. Some browsers add a little noise to everything that is
// read from a canvas, to protect the reader's privacy. Labels and photos must arrive exactly as Python saved them.
// Only for the page's own files: 8 bits each for red, green and blue, not interlaced.

export async function readPng(file) {
  const bytes = new Uint8Array(file), view = new DataView(file), parts = [];
  let width, height;
  for (let at = 8, length; at < bytes.length; at += length + 12) { // blocks of: length, name, content, checksum
    length = view.getUint32(at);
    const name = String.fromCharCode(...bytes.subarray(at + 4, at + 8));
    if (name === "IHDR") [width, height] = [view.getUint32(at + 8), view.getUint32(at + 12)];
    if (name === "IDAT") parts.push(bytes.subarray(at + 8, at + 8 + length));
  }
  const unpacked = new Blob(parts).stream().pipeThrough(new DecompressionStream("deflate"));
  const stored = new Uint8Array(await new Response(unpacked).arrayBuffer());

  // Each row starts with a number that says from which neighbour its values are predicted. Only the rest is stored.
  const perRow = width * 3, pixels = new Uint8Array(perRow * height);
  for (let y = 0, k = 0; y < height; y++) {
    const method = stored[k++];
    for (let x = 0; x < perRow; x++) {
      const i = y * perRow + x;
      const left = x >= 3 ? pixels[i - 3] : 0, above = y > 0 ? pixels[i - perRow] : 0, corner = x >= 3 && y > 0 ? pixels[i - perRow - 3] : 0;
      const guess = method === 0 ? 0 : method === 1 ? left : method === 2 ? above : method === 3 ? (left + above) >> 1 : nearest(left, above, corner);
      pixels[i] = stored[k++] + guess;
    }
  }
  return pixels;
}

function nearest(left, above, corner) { // the neighbour closest to left + above - corner
  const [a, b, c] = [left, above, corner].map((value) => Math.abs(left + above - corner - value));
  return a <= b && a <= c ? left : b <= c ? above : corner;
}
