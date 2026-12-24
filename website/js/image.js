// Photo handling that gives exactly the same pixels as Pillow in Python.
// A photo is a Uint8 array: red, green, blue of the first pixel, then the next pixel, ...

import { IMAGE_SIZE, MEAN, STD } from "./config.js";
import { roundHalfToEven } from "./numpy.js";

const PIXELS = IMAGE_SIZE * IMAGE_SIZE;
const float = Math.fround; // Pillow and PyTorch calculate with 32-bit numbers

// ---------- resize, as Image.resize((width, height), Image.BILINEAR) ----------

const PRECISION = 22; // Pillow calculates with whole numbers that have 22 bits after the point

// Which input pixels make up each output pixel, and with which weights
function resizeWeights(inputSize, outputSize) {
  const scale = inputSize / outputSize;
  const reach = Math.max(scale, 1), perPixel = 1 / reach;
  return Array.from({ length: outputSize }, (_, i) => {
    const centre = (i + 0.5) * scale;
    const first = Math.max(Math.trunc(centre - reach + 0.5), 0);
    const last = Math.min(Math.trunc(centre + reach + 0.5), inputSize);
    const weights = [];
    for (let x = first; x < last; x++) weights.push(Math.max(1 - Math.abs((x - centre + 0.5) * perPixel), 0));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return { first, weights: weights.map((weight) => Math.trunc(0.5 + (weight / total) * 2 ** PRECISION)) };
  });
}

function resizeRows(photo, width, height, newWidth) {
  const weightsOf = resizeWeights(width, newWidth);
  const result = new Uint8Array(newWidth * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < newWidth; x++) {
      const { first, weights } = weightsOf[x];
      for (let colour = 0; colour < 3; colour++) {
        let sum = 2 ** (PRECISION - 1);
        for (let k = 0; k < weights.length; k++) sum += photo[(y * width + first + k) * 3 + colour] * weights[k];
        result[(y * newWidth + x) * 3 + colour] = Math.min(sum / 2 ** PRECISION, 255);
      }
    }
  }
  return result;
}

function transpose(photo, width, height) {
  const result = new Uint8Array(photo.length);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++)
      for (let colour = 0; colour < 3; colour++)
        result[(x * height + y) * 3 + colour] = photo[(y * width + x) * 3 + colour];
  return result;
}

export function resize(photo, width, height, newWidth = IMAGE_SIZE, newHeight = IMAGE_SIZE) {
  const resizeWidth = () => {
    if (width !== newWidth) photo = resizeRows(photo, width, height, newWidth);
    width = newWidth;
  };
  const resizeHeight = () => {
    if (height === newHeight) return;
    photo = transpose(resizeRows(transpose(photo, width, height), height, width, newHeight), newHeight, width);
    height = newHeight;
  };
  // Pillow starts with the height if that shrinks more than twice as much as the width
  const heightFirst = height > newHeight && height - newHeight > 2 * (width - newWidth);
  for (const step of heightFirst ? [resizeHeight, resizeWidth] : [resizeWidth, resizeHeight]) step();
  return photo;
}

// ---------- blur, as ImageFilter.GaussianBlur(radius): three box blurs in each direction ----------

// The box size (with a fraction) for which three box blurs look like one Gaussian blur
function boxRadius(radius) {
  const variance = float(float(radius * radius) / 3);
  const whole = Math.floor((float(Math.sqrt(12 * variance + 1)) - 1) / 2);
  const top = float((2 * whole + 1) * float(whole * (whole + 1) - float(3 * variance)));
  const bottom = float(6 * float(variance - (whole + 1) ** 2));
  return float(whole + float(top / bottom));
}

function boxBlurRows(photo, size, radius) {
  const whole = Math.trunc(radius);
  const inner = Math.trunc(float(2 ** 24 / float(float(radius * 2) + 1))); // weight of the pixels inside the box
  const outer = Math.trunc((2 ** 24 - (whole * 2 + 1) * inner) / 2); // weight of the two pixels at its ends
  const result = new Uint8Array(photo.length);
  for (let y = 0; y < size; y++) {
    for (let colour = 0; colour < 3; colour++) {
      const at = (x) => photo[(y * size + Math.min(Math.max(x, 0), size - 1)) * 3 + colour];
      let sum = 0;
      for (let x = -whole - 1; x < whole; x++) sum += at(x);
      for (let x = 0; x < size; x++) {
        sum += at(x + whole) - at(x - whole - 1);
        const value = sum * inner + (at(x - whole - 1) + at(x + whole + 1)) * outer;
        result[(y * size + x) * 3 + colour] = Math.floor((value + 2 ** 23) / 2 ** 24);
      }
    }
  }
  return result;
}

export function gaussianBlur(photo, radius) {
  if (radius <= 0) return photo.slice();
  const box = boxRadius(radius);
  for (let direction = 0; direction < 2; direction++) {
    for (let pass = 0; pass < 3; pass++) photo = boxBlurRows(photo, IMAGE_SIZE, box);
    photo = transpose(photo, IMAGE_SIZE, IMAGE_SIZE);
  }
  return photo;
}

// ---------- what a hidden patch shows ----------

export function hiddenVersion(photo, look, radius) {
  if (look === "blur") return gaussianBlur(photo, radius);
  const mean = [0, 0, 0];
  for (let i = 0; i < photo.length; i++) mean[i % 3] += photo[i] / PIXELS;
  const colour = mean.map(roundHalfToEven);
  return photo.map((_, i) => colour[i % 3]);
}

// ---------- the model's input ----------

// Takes visible patches from the photo and hidden ones from the hidden version. visible: one 0 or 1 per patch.
export function maskedPhoto(photo, hidden, superpixels, visible) {
  const result = new Uint8Array(photo.length);
  for (let i = 0; i < PIXELS; i++) {
    const source = visible[superpixels[i]] ? photo : hidden;
    for (let k = i * 3; k < i * 3 + 3; k++) result[k] = source[k];
  }
  return result;
}

// The normalised value of all 256 levels of each colour, calculated once
const NORMALISED = MEAN.map((mean, colour) =>
  Float32Array.from({ length: 256 }, (_, level) => float(float(level / 255) - float(mean)) / float(STD[colour])));

export function toInput(photo) {
  const input = new Float32Array(3 * PIXELS);
  for (let i = 0; i < PIXELS; i++)
    for (let colour = 0; colour < 3; colour++)
      input[colour * PIXELS + i] = NORMALISED[colour][photo[i * 3 + colour]];
  return input;
}
