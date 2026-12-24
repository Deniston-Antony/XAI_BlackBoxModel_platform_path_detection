// Draws photos with labels, patches and heatmaps on a canvas of 512 x 512 pixels.

import { onPointing } from "./charts.js";
import { GRID, IMAGE_SIZE } from "./config.js";

const SIZE = IMAGE_SIZE, PIXELS = SIZE * SIZE, CELL = SIZE / GRID;
const ORANGE = [244, 114, 48], BLUE = [37, 125, 224], NEUTRAL = [239, 239, 239]; // as in plots.py
const WHITE = [255, 255, 255], DARK = [20, 33, 61];

// photo: red, green, blue for each pixel
// tint : a function that gives the colour to lay over pixel i, or nothing
// lines: lists of pixels to paint over everything, for example patch borders
export function draw(canvas, photo, { tint, strength = 0.6, grey = false, lines = [] } = {}) {
  canvas.width = canvas.height = SIZE;
  const context = canvas.getContext("2d");
  const image = context.createImageData(SIZE, SIZE);
  const { data } = image;
  for (let i = 0; i < PIXELS; i++) {
    let r = photo[i * 3], g = photo[i * 3 + 1], b = photo[i * 3 + 2];
    if (grey) r = g = b = (r + g + b) / 3;
    const colour = tint?.(i);
    if (colour) {
      r += (colour[0] - r) * strength;
      g += (colour[1] - g) * strength;
      b += (colour[2] - b) * strength;
    }
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = 255;
  }
  for (const { pixels, colour, opacity = 1 } of lines)
    for (const i of pixels)
      for (let c = 0; c < 3; c++) data[i * 4 + c] += (colour[c] - data[i * 4 + c]) * opacity;
  context.putImageData(image, 0, 0);
}

// ---------- colours ----------

// Blue opposes, grey is neutral, orange supports
function heatColour(value, limit) {
  const strength = Math.min(Math.abs(value) / (limit || 1), 1);
  const end = value > 0 ? ORANGE : BLUE;
  return NEUTRAL.map((neutral, c) => neutral + (end[c] - neutral) * strength);
}

// A heatmap: every patch in the colour of its SHAP value, over a grey copy of the photo
export function heatmap(patches, values) {
  const limit = Math.max(...Array.from(values, Math.abs));
  const colours = Array.from(values, (value) => heatColour(value, limit));
  return { grey: true, strength: 0.8, tint: (i) => colours[patches[i]] };
}

export const cellOf = (i) => Math.floor(Math.floor(i / SIZE) / CELL) * GRID + Math.floor((i % SIZE) / CELL);

// ---------- lines ----------

const found = new WeakMap(); // lines are calculated once per list of patches
function once(list, find) {
  if (!found.has(list)) found.set(list, find(list));
  return found.get(list);
}

const differs = (list, i, step) => list[i] !== list[i + step];

export const patchBorders = (patches) => once(patches, () => {
  const pixels = [];
  for (let i = 0; i < PIXELS; i++)
    if ((i % SIZE < SIZE - 1 && differs(patches, i, 1)) || (i < PIXELS - SIZE && differs(patches, i, SIZE))) pixels.push(i);
  return { pixels, colour: WHITE, opacity: 0.55 };
});

// The outline of region R: a white line with a dark edge, visible on every photo
export const outline = (regionPixels) => once(regionPixels, () => {
  const inner = [], outer = [];
  for (let y = 0; y < SIZE; y++)
    for (let x = 0; x < SIZE; x++) {
      const i = y * SIZE + x, inside = regionPixels[i];
      let near = 0; // 1 = next to the edge, 2 = two or three pixels away
      for (let d = 3; d >= 1; d--)
        if ((x >= d && regionPixels[i - d] !== inside) || (x < SIZE - d && regionPixels[i + d] !== inside)
          || (y >= d && regionPixels[i - d * SIZE] !== inside) || (y < SIZE - d && regionPixels[i + d * SIZE] !== inside)) near = d;
      if (near && inside) inner.push(i);
      else if (near && near < 3) outer.push(i);
    }
  return [{ pixels: outer, colour: DARK, opacity: 0.7 }, { pixels: inner, colour: WHITE }];
});

// The outline of one patch, for the one under the pointer
export function patchOutline(patches, patch) {
  const pixels = [];
  for (let i = 0; i < PIXELS; i++) {
    if (patches[i] !== patch) continue;
    const x = i % SIZE;
    for (let d = 1; d <= 3; d++)
      if (x < d || x >= SIZE - d || i < d * SIZE || i >= PIXELS - d * SIZE
        || patches[i - d] !== patch || patches[i + d] !== patch || patches[i - d * SIZE] !== patch || patches[i + d * SIZE] !== patch) {
        pixels.push(i);
        break;
      }
  }
  return { pixels, colour: DARK };
}

// ---------- pointing at a picture ----------

// Calls onPoint with the pixel under the mouse, finger or keyboard cursor, and onPick when it is chosen
export function pointAt(canvas, { onPoint, onLeave = () => {}, onPick = () => {} }) {
  let x = SIZE / 2, y = SIZE / 2;
  const pixel = () => Math.floor(y) * SIZE + Math.floor(x);
  const limit = (value) => Math.min(Math.max(value, 0), SIZE - 1);
  const follow = (event) => {
    const box = canvas.getBoundingClientRect();
    x = limit(((event.clientX - box.left) / box.width) * SIZE);
    y = limit(((event.clientY - box.top) / box.height) * SIZE);
    onPoint(pixel());
  };
  onPointing(canvas, follow, onLeave);
  canvas.addEventListener("click", (event) => { follow(event); onPick(pixel()); });
  canvas.addEventListener("focus", () => { if (canvas.matches(":focus-visible")) onPoint(pixel()); });
  canvas.addEventListener("blur", onLeave);
  canvas.addEventListener("keydown", (event) => {
    const move = { ArrowLeft: [-16, 0], ArrowRight: [16, 0], ArrowUp: [0, -16], ArrowDown: [0, 16] }[event.key];
    if (move) {
      x = limit(x + move[0]);
      y = limit(y + move[1]);
      onPoint(pixel());
    } else if (event.key === " " || event.key === "Enter") onPick(pixel());
    else return;
    event.preventDefault();
  });
}
