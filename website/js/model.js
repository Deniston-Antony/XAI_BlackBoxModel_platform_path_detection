// The frozen model: photo in, class probabilities out. Twin of run_model and SidewalkScore in common.py.
// It runs with ONNX Runtime Web, on the graphics card ("webgpu") or on the processor ("wasm").

import { GRID, IMAGE_SIZE, MODEL_URL, N_CLASSES, RUNTIME_URL } from "./config.js";
import { toInput } from "./image.js";

const CELLS = GRID * GRID;
let runtime, session;

export async function openModel(device, onBytes) {
  runtime = await import(RUNTIME_URL + "ort.webgpu.min.mjs");
  runtime.env.logLevel = "error";
  runtime.env.wasm.numThreads = 1; // several threads would need settings that GitHub Pages does not offer
  runtime.env.wasm.wasmPaths = RUNTIME_URL;
  runtime.env.wasm.wasmBinary = await download(RUNTIME_URL + "ort-wasm-simd-threaded.asyncify.wasm", onBytes);
  session = await runtime.InferenceSession.create(await download(MODEL_URL, onBytes), {
    executionProviders: [device],
    freeDimensionOverrides: { batch_size: 1, num_channels: 3, height: IMAGE_SIZE, width: IMAGE_SIZE },
  });
}

// Downloads a file once and keeps it in the browser's storage for the next visit
async function download(url, onBytes) {
  const storage = await caches.open("live-model").catch(() => null);
  const saved = await storage?.match(url);
  if (saved) {
    const file = await saved.arrayBuffer();
    onBytes(file.byteLength);
    return file;
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`The download failed (${response.status}): ${url}`);
  const parts = [], reader = response.body.getReader();
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    parts.push(part.value);
    onBytes(part.value.length);
  }
  const file = new Blob(parts);
  await storage?.put(url, new Response(file)).catch(() => {}); // storage may be full or switched off
  return file.arrayBuffer();
}

// The model's raw scores: 150 classes x 128 x 128 cells
async function classScores(photo) {
  const input = new runtime.Tensor("float32", toInput(photo), [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
  const { logits } = await session.run({ pixel_values: input });
  return logits.data;
}

// f(photo): the mean probability of one class over region R.
// Also counts what the model says in region R: how many cells go to each class.
export async function score(photo, region, target) {
  const scores = await classScores(photo);
  const cells = Int32Array.from(region.keys()).filter((cell) => region[cell]);
  const highest = new Float32Array(cells.length).fill(-Infinity);
  const winner = new Uint8Array(cells.length);
  const total = new Float64Array(cells.length);
  for (let c = 0; c < N_CLASSES; c++)
    cells.forEach((cell, i) => {
      const value = scores[c * CELLS + cell];
      if (value > highest[i]) { highest[i] = value; winner[i] = c; }
    });
  for (let c = 0; c < N_CLASSES; c++) // softmax: scores -> probabilities
    cells.forEach((cell, i) => { total[i] += Math.exp(scores[c * CELLS + cell] - highest[i]); });

  const f = cells.reduce((sum, cell, i) => sum + Math.exp(scores[target * CELLS + cell] - highest[i]) / total[i], 0) / cells.length;
  const says = {};
  for (const c of winner) says[c] = (says[c] ?? 0) + 1 / cells.length;
  return { f, says: Object.entries(says).map(([c, share]) => [Number(c), share]).sort((a, b) => b[1] - a[1]) };
}

// The three most likely classes of every cell, and their probabilities (0 to 255)
export async function segment(photo) {
  const scores = await classScores(photo);
  const classes = new Uint8Array(CELLS * 3), probabilities = new Uint8Array(CELLS * 3);
  const ofCell = new Float64Array(N_CLASSES);
  for (let cell = 0; cell < CELLS; cell++) {
    const best = [0, 0, 0], value = [-Infinity, -Infinity, -Infinity];
    for (let c = 0; c < N_CLASSES; c++) {
      ofCell[c] = scores[c * CELLS + cell];
      const place = value.findIndex((v) => ofCell[c] > v);
      if (place < 0) continue;
      best.splice(place, 0, c); best.pop();
      value.splice(place, 0, ofCell[c]); value.pop();
    }
    const total = ofCell.reduce((sum, v) => sum + Math.exp(v - value[0]), 0);
    for (let k = 0; k < 3; k++) {
      classes[cell * 3 + k] = best[k];
      probabilities[cell * 3 + k] = Math.round((255 * Math.exp(value[k] - value[0])) / total);
    }
  }
  return { classes, probabilities };
}
