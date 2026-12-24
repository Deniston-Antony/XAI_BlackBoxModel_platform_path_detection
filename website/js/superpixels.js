// Superpixels: SLIC, a translation of slic() in scikit-image 0.26.
// It groups pixels that are close together and similar in colour.

import { IMAGE_SIZE } from "./config.js";
import { roundHalfToEven } from "./numpy.js";

const SIZE = IMAGE_SIZE, PIXELS = SIZE * SIZE;
const COMPACTNESS = 20, ROUNDS = 10; // compactness: higher gives squarer patches

// Returns the patch number of every pixel, starting at 0
export function makeSuperpixels(photo, nSegments) {
  const colours = toLab(photo).map((value) => value * (1 / COMPACTNESS));
  const { labels, nCentres } = cluster(colours, nSegments);
  const patchSize = PIXELS / nCentres;
  return mergeSmallPieces(labels, Math.trunc(0.5 * patchSize), Math.trunc(3 * patchSize));
}

export const countPatches = (superpixels) => superpixels.reduce((a, b) => Math.max(a, b), 0) + 1;

// ---------- colours as the eye sees them: RGB -> CIE Lab ----------

const TO_XYZ = [[0.412453, 0.35758, 0.180423], [0.212671, 0.71516, 0.072169], [0.019334, 0.119193, 0.950227]];
const WHITE = [0.95047, 1, 1.08883];

function toLab(photo) {
  let low = 255, high = 0;
  for (const value of photo) { low = Math.min(low, value); high = Math.max(high, value); }
  const scale = 1 / 255;
  const linear = Float64Array.from({ length: 256 }, (_, level) => {
    let v = level * scale - low * scale;
    if (high !== low) v /= high * scale - low * scale;
    return v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92;
  });
  const lab = new Float64Array(PIXELS * 3);
  for (let i = 0; i < PIXELS; i++) {
    const r = linear[photo[i * 3]], g = linear[photo[i * 3 + 1]], b = linear[photo[i * 3 + 2]];
    const [x, y, z] = TO_XYZ.map((row, k) => {
      const v = (row[0] * r + row[1] * g + row[2] * b) / WHITE[k];
      return v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116;
    });
    lab[i * 3] = 116 * y - 16;
    lab[i * 3 + 1] = 500 * (x - y);
    lab[i * 3 + 2] = 200 * (y - z);
  }
  return lab;
}

// ---------- k-means: every pixel joins the closest centre, then the centres move ----------

const gridStep = (n) => Math.sqrt(PIXELS / n);

function cluster(colours, nSegments) {
  const step = roundHalfToEven(gridStep(nSegments));
  const centres = []; // each one: row, column, three colour values
  for (let y = Math.trunc(gridStep(nSegments) / 2); y < SIZE; y += step)
    for (let x = Math.trunc(gridStep(nSegments) / 2); x < SIZE; x += step) centres.push([y, x, 0, 0, 0]);
  const reach = 2 * roundHalfToEven(gridStep(centres.length));
  const nearness = 1 / (step * step);
  const labels = new Int32Array(PIXELS), distance = new Float64Array(PIXELS);

  for (let round = 0; round < ROUNDS; round++) {
    distance.fill(Infinity);
    let changed = false;
    centres.forEach(([cy, cx, c0, c1, c2], k) => {
      const top = Math.trunc(Math.max(cy - reach, 0)), bottom = Math.trunc(Math.min(cy + reach + 1, SIZE));
      const left = Math.trunc(Math.max(cx - reach, 0)), right = Math.trunc(Math.min(cx + reach + 1, SIZE));
      for (let y = top; y < bottom; y++) {
        const dy = (cy - y) * (cy - y);
        for (let x = left; x < right; x++) {
          const i = y * SIZE + x;
          const d0 = colours[i * 3] - c0, d1 = colours[i * 3 + 1] - c1, d2 = colours[i * 3 + 2] - c2;
          const d = (dy + (cx - x) * (cx - x)) * nearness + (d0 * d0 + d1 * d1 + d2 * d2);
          if (distance[i] > d) { distance[i] = d; labels[i] = k; changed = true; }
        }
      }
    });
    if (!changed) break;

    const count = new Int32Array(centres.length);
    for (const centre of centres) centre.fill(0);
    for (let i = 0; i < PIXELS; i++) {
      const centre = centres[labels[i]];
      count[labels[i]]++;
      centre[0] += Math.trunc(i / SIZE);
      centre[1] += i % SIZE;
      for (let c = 0; c < 3; c++) centre[2 + c] += colours[i * 3 + c];
    }
    centres.forEach((centre, k) => centre.forEach((sum, c) => { centre[c] = sum / count[k]; }));
  }
  return { labels, nCentres: centres.length };
}

// ---------- give loose pieces to a neighbour, so that every patch is connected ----------

function mergeSmallPieces(labels, smallest, largest) {
  const result = new Int32Array(PIXELS).fill(-1);
  const piece = new Int32Array(largest);
  let newLabel = 0;
  for (let start = 0; start < PIXELS; start++) {
    if (result[start] >= 0) continue;
    let neighbour = newLabel, size = 1;
    result[start] = newLabel;
    piece[0] = start;
    for (let visited = 0; visited < size && size < largest; visited++) {
      const x = piece[visited] % SIZE, y = Math.trunc(piece[visited] / SIZE);
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        if (x + dx < 0 || x + dx >= SIZE || y + dy < 0 || y + dy >= SIZE) continue;
        const next = (y + dy) * SIZE + x + dx;
        if (labels[next] === labels[start] && result[next] < 0) {
          result[next] = newLabel;
          piece[size++] = next;
          if (size >= largest) break;
        } else if (result[next] >= 0 && result[next] !== newLabel) {
          neighbour = result[next];
        }
      }
    }
    if (size < smallest) for (let i = 0; i < size; i++) result[piece[i]] = neighbour;
    else newLabel++;
  }
  return result;
}
