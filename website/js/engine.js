// Hands work to the background workers. Every call returns a promise.

const DOWNLOAD_SIZE = 28_747_738 + 15_335_446; // the runtime and the model, unpacked, in bytes

function openWorker(onBytes) {
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  const waiting = new Map();
  let count = 0;
  worker.onmessage = ({ data }) => {
    if (data.bytes) return onBytes?.(data.bytes);
    const { resolve, reject } = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.error) reject(new Error(data.error));
    else resolve(data.result);
  };
  worker.onerror = (event) => {
    for (const { reject } of waiting.values()) reject(new Error(event.message || "The background worker stopped"));
    waiting.clear();
  };
  const run = (task, input) => new Promise((resolve, reject) => {
    waiting.set(++count, { resolve, reject });
    worker.postMessage({ id: count, task, input });
  });
  return { run, scenes: new Set(), close: () => worker.terminate() };
}

// ---------- work that needs no model ----------

const helper = openWorker();
export const resizePhoto = (photo, width, height) => helper.run("resize", { photo, width, height });
export const superpixels = (photo, n) => helper.run("superpixels", { photo, n });
export const hidePhoto = (photo, look, radius) => helper.run("hide", { photo, look, radius });
export const findRings = (regionPixels) => helper.run("rings", { regionPixels });

// ---------- the live model ----------

export const model = { workers: [], device: null, msPerCopy: null };

// check: receives a function that scores masks and says whether the answers are right
export async function startModel(onProgress, check) {
  const hasGpu = Boolean(await navigator.gpu?.requestAdapter().catch(() => null));
  for (const device of hasGpu ? ["webgpu", "wasm"] : ["wasm"]) {
    let loaded = 0;
    const worker = openWorker((bytes) => onProgress(Math.min((loaded += bytes) / DOWNLOAD_SIZE, 1)));
    try {
      await worker.run("openModel", { device });
      Object.assign(model, { workers: [worker], device });
      if (!(await check())) throw new Error("This device calculates wrong results");
      if (device === "wasm") await addProcessorWorkers();
      return;
    } catch (error) {
      worker.close();
      Object.assign(model, { workers: [], device: null });
      if (device === "wasm") throw error; // nothing left to try
    }
  }
}

// Without a graphics card, a few workers share the masked copies between them
async function addProcessorWorkers() {
  const isPhone = matchMedia("(pointer: coarse)").matches;
  const total = isPhone ? 1 : Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2));
  const extra = Array.from({ length: Math.max(total - 1, 0) }, () => openWorker());
  await Promise.all(extra.map((worker) => worker.run("openModel", { device: "wasm" })));
  model.workers.push(...extra);
}

// Photos are large, so a worker gets each scene once and keeps the ones it used last
let sceneCount = 0;
const sceneIds = new WeakMap();

async function sendScene(worker, scene) {
  if (!sceneIds.has(scene)) sceneIds.set(scene, ++sceneCount);
  const id = sceneIds.get(scene);
  const isNew = !worker.scenes.delete(id);
  worker.scenes.add(id); // now at the end of the list
  if (isNew) await worker.run("keepScene", { id, scene });
  if (worker.scenes.size > 6) {
    const [oldest] = worker.scenes;
    worker.scenes.delete(oldest);
    worker.run("forgetScene", { id: oldest });
  }
  return id;
}

// f for many masks. scene: { photo, hidden, patches, region, target }
export async function scoreMasks(scene, masks, { onEach = () => {}, signal } = {}) {
  const results = new Array(masks.length);
  const start = performance.now();
  let next = 0, done = 0;
  await Promise.all(model.workers.map(async (worker) => {
    const id = await sendScene(worker, scene);
    while (next < masks.length) {
      signal?.throwIfAborted();
      const i = next++;
      results[i] = await worker.run("score", { scene: id, visible: masks[i] });
      onEach(++done, masks.length);
    }
  }));
  if (masks.length >= 5) model.msPerCopy = (performance.now() - start) / masks.length;
  return results;
}

export const segmentPhoto = (photo) => model.workers[0].run("segment", { photo });
export async function segmentMasked(scene, visible) {
  const id = await sendScene(model.workers[0], scene);
  return model.workers[0].run("segmentMasked", { scene: id, visible });
}
