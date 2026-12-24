// A made-up photo and region from formulas. make_reference.py uses the same formulas,
// so Python and the browser work on exactly the same input.

export function madeUpPhoto(width, height) {
  const photo = new Uint8Array(width * height * 3);
  for (let y = 0, i = 0; y < height; y++)
    for (let x = 0; x < width; x++)
      for (let c = 0; c < 3; c++, i++)
        photo[i] = (Math.floor(x * (c + 1) * 3 / 4) + Math.floor(y * (3 - c) / 2)
          + 60 * ((Math.floor(x / 64) + Math.floor(y / 48)) % 3) + (x * x + y * 7 * (c + 1)) % 23) % 256;
  return photo;
}

export const madeUpRegion = () => Uint8Array.from({ length: 128 * 128 }, (_, i) => { // a disc and a corner
  const x = i % 128, y = Math.floor(i / 128);
  return (x - 60) ** 2 + (y - 80) ** 2 < 300 || (x > 100 && y > 118);
});
