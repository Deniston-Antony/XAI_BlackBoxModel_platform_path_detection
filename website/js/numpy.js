// The few numpy functions the page needs, with exactly the same results.

// np.round: halves go to the even neighbour
export function roundHalfToEven(x) {
  const down = Math.floor(x);
  if (x - down !== 0.5) return Math.round(x);
  return down % 2 ? down + 1 : down;
}

// np.argsort(-values): positions from the highest value to the lowest
export const fromHighest = (values) => Array.from(values, (_, i) => i).sort((a, b) => values[b] - values[a]);

// np.random.seed and np.random.shuffle: the same seed gives the same patch orders as in Python
export function numpyRandom(seed) {
  const key = new Uint32Array(624);
  let position = 624;
  key[0] = seed;
  for (let i = 1; i < 624; i++) key[i] = Math.imul(1812433253, key[i - 1] ^ (key[i - 1] >>> 30)) + i;

  function refill() {
    for (let i = 0; i < 624; i++) {
      const y = (key[i] & 0x80000000) | (key[(i + 1) % 624] & 0x7fffffff);
      key[i] = key[(i + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
    }
    position = 0;
  }

  function next32() {
    if (position === 624) refill();
    let y = key[position++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    return (y ^ (y >>> 18)) >>> 0;
  }

  // A random whole number from 0 to max
  function upTo(max) {
    let bits = max;
    for (const shift of [1, 2, 4, 8, 16]) bits |= bits >>> shift;
    for (;;) {
      const value = (next32() & bits) >>> 0;
      if (value <= max) return value;
    }
  }

  function shuffle(list) {
    for (let i = list.length - 1; i > 0; i--) {
      const j = upTo(i);
      [list[i], list[j]] = [list[j], list[i]];
    }
    return list;
  }

  return { upTo, shuffle };
}
