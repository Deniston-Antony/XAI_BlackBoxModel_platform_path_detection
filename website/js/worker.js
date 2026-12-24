// Does the heavy work in the background, one task after the other, so that the page never freezes.

import { ringsAround } from "./evaluate.js";
import { hiddenVersion, maskedPhoto, resize } from "./image.js";
import { openModel, score, segment } from "./model.js";
import { makeSuperpixels } from "./superpixels.js";

const scenes = new Map(); // everything f needs apart from the mask: photo, hidden version, patches, region, class

const tasks = {
  resize: ({ photo, width, height }) => resize(photo, width, height),
  superpixels: ({ photo, n }) => makeSuperpixels(photo, n),
  hide: ({ photo, look, radius }) => hiddenVersion(photo, look, radius),
  rings: ({ regionPixels }) => ringsAround(regionPixels),
  openModel: ({ device }) => openModel(device, (bytes) => postMessage({ bytes })),
  segment: ({ photo }) => segment(photo),
  segmentMasked: ({ scene, visible }) => segment(masked(scenes.get(scene), visible)),
  score: ({ scene, visible }) => {
    const { region, target } = scenes.get(scene);
    return score(masked(scenes.get(scene), visible), region, target);
  },
  keepScene: ({ id, scene }) => { scenes.set(id, scene); },
  forgetScene: ({ id }) => { scenes.delete(id); },
};

const masked = ({ photo, hidden, patches }, visible) => maskedPhoto(photo, hidden, patches, visible);

let previous = Promise.resolve();
onmessage = ({ data: { id, task, input } }) => {
  previous = previous.then(async () => {
    try {
      postMessage({ id, result: await tasks[task](input) });
    } catch (error) {
      postMessage({ id, error: error?.message ?? String(error) });
    }
  });
};
