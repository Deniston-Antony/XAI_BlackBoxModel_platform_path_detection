// The 150 classes of the model, in its own order (from its config.json), and a colour for each kind of object

import { objectOf } from "./evaluate.js";

export const CLASS_NAMES = [
  "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed", "windowpane", "grass", "cabinet",
  "sidewalk", "person", "earth", "door", "table", "mountain", "plant", "curtain", "chair", "car", "water",
  "painting", "sofa", "shelf", "house", "sea", "mirror", "rug", "field", "armchair", "seat", "fence", "desk",
  "rock", "wardrobe", "lamp", "bathtub", "railing", "cushion", "base", "box", "column", "signboard",
  "chest of drawers", "counter", "sand", "sink", "skyscraper", "fireplace", "refrigerator", "grandstand",
  "path", "stairs", "runway", "case", "pool table", "pillow", "screen door", "stairway", "river", "bridge",
  "bookcase", "blind", "coffee table", "toilet", "flower", "book", "hill", "bench", "countertop", "stove",
  "palm", "kitchen island", "computer", "swivel chair", "boat", "bar", "arcade machine", "hovel", "bus",
  "towel", "light", "truck", "tower", "chandelier", "awning", "streetlight", "booth", "television receiver",
  "airplane", "dirt track", "apparel", "pole", "land", "bannister", "escalator", "ottoman", "bottle",
  "buffet", "poster", "stage", "van", "ship", "fountain", "conveyer belt", "canopy", "washer", "plaything",
  "swimming pool", "stool", "barrel", "basket", "waterfall", "tent", "bag", "minibike", "cradle", "oven",
  "ball", "food", "step", "tank", "trade name", "microwave", "pot", "animal", "bicycle", "lake",
  "dishwasher", "screen", "blanket", "sculpture", "hood", "sconce", "vase", "traffic light", "tray",
  "ashcan", "fan", "pier", "crt screen", "plate", "monitor", "bulletin board", "shower", "radiator", "glass",
  "clock", "flag",
];

const COLOURS = {
  Sidewalk: [237, 161, 0],
  Road: [76, 100, 184],
  Buildings: [168, 68, 42],
  Vehicles: [142, 63, 191],
  People: [224, 85, 154],
  "Trees and plants": [31, 157, 85],
  Sky: [31, 159, 196],
  "Everything else": [154, 160, 170],
};
export const colourOfObject = (name) => COLOURS[name];
export const colourOfClass = (classNumber) => COLOURS[objectOf(classNumber)];
