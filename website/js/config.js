// The settings of the project, with the same names and values as config.py.
// The controls on the page change these values.

export const DEFAULTS = Object.freeze({
  TARGET: 11, // the class to explain: 11 = sidewalk
  N_SUPERPIXELS: 75,
  HIDDEN_LOOK: "blur", // or "mean colour"
  BLUR_RADIUS: 30,
  SHAP_EVALUATIONS: 1000,
  HIDDEN_AREA: 0.1,
  N_RANDOM: 20,
  SEED: 0,
});

export const IMAGE_SIZE = 512;
export const GRID = 128; // the model answers on a 128 x 128 grid, one cell per 4 x 4 pixels
export const N_CLASSES = 150;
export const ROAD = 6, SIDEWALK = 11, PATH = 52;

// The model, exported for browsers. The exact version is pinned, as in config.py.
export const MODEL_URL = "https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/d3e5499fa8701ff0453ca940a8dfeae39b2f1504/onnx/model.onnx";
// The program that runs it (ONNX Runtime Web)
export const RUNTIME_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

// Colour statistics the model was trained with
export const MEAN = [0.485, 0.456, 0.406];
export const STD = [0.229, 0.224, 0.225];
