import test from "node:test";
import { loess } from "../src/index.js";
import assert from "./assert.js";
import { seededRandom } from "./random.js";

const x5 = [1, 2, 3, 4, 5];

test("loess returns one or two points unchanged", () => {
  assert.deepEqual(loess([.5], [.7]), [.7]);
  assert.deepEqual(loess([.5, .6], [.7, .8]), [.7, .8]);
});

test("loess fits a straight line exactly", () => {
  const y = [2, 4, 6, 8, 10];
  assert.deepEqual(loess(x5, y, {bandwidth: .6}), y);
  assert.inDelta(loess(x5, x5, {bandwidth: 1}), x5, 1e-12);
  assert.deepEqual(loess(x5, x5, {bandwidth: .6, robustnessIterations: 0}), x5);
});

test("loess does not modify its inputs", () => {
  const x = [1, 2, 3, 4, 5, 6, 7],
        y = [3, 1, 4, 1, 5, 9, 2],
        weights = [1, 1, 0, 1, 1, 1, 1];
  loess(x, y, {bandwidth: .8, weights});
  assert.deepEqual(x, [1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual(y, [3, 1, 4, 1, 5, 9, 2]);
  assert.deepEqual(weights, [1, 1, 0, 1, 1, 1, 1]);
});

test("loess rejects values that are not finite numbers", () => {
  const error = {name: "TypeError"};
  assert.throws(() => loess([1, 2, NaN, 4, 5], x5), error);
  assert.throws(() => loess(x5, [1, Infinity, 3, 4, 5]), error);
  assert.throws(() => loess(x5, [1, null, 3, 4, 5]), error);
  assert.throws(() => loess(["1", "2", "3", "4", "5"], x5), error);
  assert.throws(() => loess(x5, x5, {weights: [1, 1, NaN, 1, 1]}), error);
  assert.throws(() => loess(x5, x5, {weights: [1, true, 1, 1, 1]}), error);
  assert.throws(() => loess(1, x5), error);
});

test("loess rejects arrays of different lengths", () => {
  const error = {name: "RangeError", message: "Arrays must have the same length."};
  assert.throws(() => loess(x5, [1, 2, 3]), error);
  assert.throws(() => loess(x5, x5, {weights: [1, 1, 1]}), error);
});

test("loess rejects invalid options", () => {
  for (const bandwidth of [0, -.5, 1.5, NaN]) {
    assert.throws(() => loess(x5, x5, {bandwidth}), {name: "RangeError", message: "bandwidth must be greater than 0 and at most 1."});
    assert.throws(() => loess([1], [1], {bandwidth}), {name: "RangeError"});
  }
  for (const robustnessIterations of [-1, 1.5, NaN]) {
    assert.throws(() => loess(x5, x5, {bandwidth: .6, robustnessIterations}), {name: "RangeError", message: "robustnessIterations must be a non-negative integer."});
  }
  for (const accuracy of [-1, NaN]) {
    assert.throws(() => loess(x5, x5, {bandwidth: .6, accuracy}), {name: "RangeError", message: "accuracy must be a non-negative number."});
  }
  assert.throws(() => loess(x5, x5), {name: "RangeError", message: "bandwidth is too small for the number of points."});
  assert.throws(() => loess([], []), {name: "RangeError"});
});

test("loess rejects x values that are not sorted", () => {
  const error = {name: "RangeError", message: "x must be sorted in ascending order."};
  assert.throws(() => loess([5, 1, 4, 2, 3], [5, 1, 4, 2, 3], {bandwidth: .6}), error);
  assert.throws(() => loess([1, 2, 4, 3, 5], x5, {bandwidth: .6}), error);
});

test("loess rejects negative or all-zero weights", () => {
  assert.throws(() => loess(x5, x5, {bandwidth: .6, weights: [1, -.5, 1, 1, 1]}), {name: "RangeError", message: "weights must be non-negative."});
  assert.throws(() => loess(x5, x5, {bandwidth: .6, weights: [0, 0, 0, 0, 0]}), {name: "RangeError", message: "At least one weight must be positive."});
});

test("loess treats null or undefined weights as all 1", () => {
  const y = [2, 1, 4, 3, 5];
  assert.deepEqual(loess(x5, y, {bandwidth: .6, weights: undefined}), loess(x5, y, {bandwidth: .6}));
  assert.deepEqual(loess(x5, y, {bandwidth: .6, weights: null}), loess(x5, y, {bandwidth: .6}));
});

test("loess falls back to y when robustness weights empty a window", () => {
  assert.inDelta(loess([0, 1, 2, 3, 4, 5, 6], [0, 2, 5, 0, 4, 2, 0], {bandwidth: 4 / 7}), [0, 2, 2, 0, 2, 2, 0], 1e-9);
});

test("loess fits zero-weight points from their neighbours", () => {
  const res = loess([0, 1, 2, 3, 4], [100, -50, 4, 6, 8], {bandwidth: 1, robustnessIterations: 0, weights: [0, 0, 1, 1, 1]});
  assert.inDelta(res, [0, 2, 4, 6, 8], 1e-9);
});

test("loess fits from the nearest weighted points after leading zero weights", () => {
  const x = Array.from({length: 30}, (_, i) => i),
        masked = (i) => i >= 1 && i <= 8,
        y = x.map((v, i) => masked(i) ? 1000 : 2 * v + 1),
        weights = x.map((v, i) => masked(i) ? 0 : 1);
  assert.inDelta(loess(x, y, {bandwidth: .3, robustnessIterations: 0, weights}), x.map((v) => 2 * v + 1), 1e-9);
});

// Inserts zero-weight points into a weighted fit and maps each original point
// to its position in the expanded arrays.
function insertZeroWeightPoints(x, y, weights, random) {
  const x2 = [],
        y2 = [],
        weights2 = [],
        index = [];
  for (let i = 0; i < x.length; i++) {
    index[i] = x2.length;
    x2.push(x[i]);
    y2.push(y[i]);
    weights2.push(weights[i]);
    if (i < x.length - 1) {
      // One or two zero-weight points between each pair of originals, possibly
      // tied with an original x.
      const extra = 1 + Math.floor(random() * 2);
      for (let k = 0; k < extra; k++) {
        const tied = random() < .2;
        x2.push(tied ? x[i] : x[i] + random() * (x[i + 1] - x[i]));
        y2.push((random() - .5) * 1e6);
        weights2.push(0);
      }
    }
  }
  // Sort the expanded points while keeping the mapping to the originals.
  const order = x2.map((_, i) => i).sort((a, b) => x2[a] - x2[b]);
  return {
    x: order.map((i) => x2[i]),
    y: order.map((i) => y2[i]),
    weights: order.map((i) => weights2[i]),
    index: index.map((i) => order.indexOf(i))
  };
}

test("loess zero-weight points do not change the fits at the weighted points", () => {
  const random = seededRandom(7);
  for (let t = 0; t < 500; t++) {
    const n = 3 + Math.floor(random() * 25),
          x = [],
          y = [],
          weights = [];
    let v = random() * 10;
    for (let i = 0; i < n; i++) {
      x[i] = v;
      y[i] = Math.sin(v) + (random() - .5) * 2;
      weights[i] = .2 + random();
      v += .5 + random() * 2;
    }
    const expanded = insertZeroWeightPoints(x, y, weights, random);
    // The bandwidth is a fraction of the n weighted points, so choose values
    // that give at least two points in each window.
    const bandwidths = [.6, 1].filter((b) => Math.floor(b * n) >= 2);
    if (n >= 7) bandwidths.unshift(.3);
    for (const robustnessIterations of [0, 2]) {
      for (const bandwidth of bandwidths) {
        const options = {bandwidth, robustnessIterations},
              base = loess(x, y, {...options, weights}),
              withZeros = loess(expanded.x, expanded.y, {...options, weights: expanded.weights});
        assert.isTrue(withZeros.every(Number.isFinite), `non-finite result for input ${t}`);
        for (let i = 0; i < n; i++) {
          assert.inDelta(withZeros[expanded.index[i]], base[i], 1e-9,
            `weighted fit changed for input ${t}, point ${i}`);
        }
      }
    }
  }
});

test("loess zero-weight points do not change the robust fits at weighted points", () => {
  // Outliers must be down-weighted identically whether or not zero-weight
  // points are present.
  const random = seededRandom(11);
  const n = 40,
        x = Array.from({length: n}, (_, i) => i),
        y = x.map((v) => v + (random() - .5));
  y[7] = 100;
  y[25] = -100;
  const weights = x.map(() => 1);
  const expanded = insertZeroWeightPoints(x, y, weights, random);
  for (const robustnessIterations of [1, 2, 3, 4]) {
    const options = {bandwidth: .4, robustnessIterations},
          base = loess(x, y, options),
          withZeros = loess(expanded.x, expanded.y, {...options, weights: expanded.weights});
    for (let i = 0; i < n; i++) {
      assert.inDelta(withZeros[expanded.index[i]], base[i], 1e-9,
        `robust fit changed at point ${i}`);
    }
  }
});

test("loess zero-weight points are interpolated without taking part in the fit", () => {
  // The weighted points keep the linear fit, and the zero-weight points take
  // finite values from the surrounding weighted points.
  const x = [0, 1, 2, 3, 4, 5, 6],
        y = [0, 1000, 2, 1000, 4, 1000, 6],
        weights = [1, 0, 1, 0, 1, 0, 1];
  const res = loess(x, y, {bandwidth: 1, robustnessIterations: 0, weights});
  assert.isTrue(res.every(Number.isFinite));
  assert.inDelta(res.filter((_, i) => weights[i] > 0), [0, 2, 4, 6], 1e-9);
  // The junk values never enter the fit: interpolated values stay on the line.
  assert.inDelta(res[1], 1, 1e-9);
  assert.inDelta(res[3], 3, 1e-9);
  assert.inDelta(res[5], 5, 1e-9);
});

test("loess fits at weighted points are unchanged by zero-weight points beyond the x range", () => {
  // Zero-weight points can extend the x range; the accuracy tolerance must not
  // let them change the weighted fits.
  const x = [1, 2, 3, 4, 5, 6, 7],
        y = [2.1, 4.8, 5.5, 8.9, 9.2, 13.1, 12.5],
        weights = [1, 1, 1, 1, 1, 1, 1];
  const x2 = [-100, ...x, 100],
        y2 = [1e9, ...y, -1e9],
        weights2 = [0, ...weights, 0],
        base = loess(x, y, {bandwidth: .6, robustnessIterations: 2}),
        withZeros = loess(x2, y2, {bandwidth: .6, robustnessIterations: 2, weights: weights2});
  for (let i = 0; i < x.length; i++) assert.inDelta(withZeros[i + 1], base[i], 1e-9);
  assert.isTrue(withZeros.every(Number.isFinite));
});

test("loess keeps the window centred after a gap in x", () => {
  const x = [0, 1, 2, 3, 4, 5],
        y = [1000, 1000, 1000, 1000, 1000, 1000];
  for (let v = 100; v < 114; v++) x.push(v), y.push(v);
  assert.inDelta(loess(x, y, {bandwidth: .25, robustnessIterations: 0}).slice(6), x.slice(6), 1e-9);
});

test("loess keeps precision with large x values", () => {
  const y = Array.from({length: 50}, (_, i) => i),
        x = y.map((i) => 1.6e12 + i * 1000);
  assert.inDelta(loess(x, y), y, 1e-6);
});

test("loess accepts tied x values", () => {
  assert.inDelta(loess([1, 1, 2, 2, 3, 3, 4, 4], [2, 2, 4, 4, 6, 6, 8, 8], {bandwidth: .5, robustnessIterations: 0}), [2, 2, 4, 4, 6, 6, 8, 8], 1e-9);
  assert.inDelta(loess([1, 1, 1, 2, 2, 2, 3, 3, 3], [1, 2, 3, 4, 5, 6, 7, 8, 9], {bandwidth: 2 / 9, robustnessIterations: 0}), [2, 2, 2, 5, 5, 5, 8, 8, 8], 1e-9);
});

test("loess with zero accuracy returns finite values", () => {
  const res = loess([0, 1, 2, 3, 4], [0, 2, 4, 6, 8], {bandwidth: .4, accuracy: 0, robustnessIterations: 0, weights: [1, 0, 0, 0, 1]});
  assert.isTrue(res.every(Number.isFinite));
});

test("loess never returns NaN for valid input", () => {
  const random = seededRandom(42);
  for (let t = 0; t < 2000; t++) {
    const n = 3 + Math.floor(random() * 30),
          x = [],
          y = [],
          weights = [];
    let v = random();
    for (let i = 0; i < n; i++) {
      x[i] = v;
      y[i] = random() < .1 ? random() * 100 : random();
      weights[i] = random() < .3 ? 0 : random();
      v += 1e-9 + random() * (random() < .2 ? 1e-6 : 1);
    }
    weights[Math.floor(random() * n)] = 1;
    // The bandwidth is a fraction of the points that take part in the fits,
    // i.e. those with a positive weight.
    const positiveWeights = weights.filter((weight) => weight > 0).length;
    const options = {
      bandwidth: Math.min(1, (2 + Math.floor(random() * positiveWeights)) / positiveWeights),
      robustnessIterations: Math.floor(random() * 4),
      weights: random() < .5 ? weights : undefined
    };
    assert.isTrue(loess(x, y, options).every(Number.isFinite), `non-finite result for input ${t}`);
  }
});

function sineData(n, xNoise, yNoise, random) {
  const dx = 2 * Math.PI / n,
        x = [],
        y = [];
  let v = 0;
  for (let i = 0; i < n; i++) {
    x[i] = v;
    y[i] = Math.sin(v) + (2 * random() - 1) * yNoise;
    v += dx * (1 + (2 * random() - 1) * xNoise);
  }
  return {x, y};
}

test("loess smooths a noisy sine", () => {
  const {x, y} = sineData(100, .1, .2, seededRandom(1)),
        res = loess(x, y, {robustnessIterations: 4});
  let noisy = 0,
      fit = 0;
  for (let i = 0; i < x.length; i++) {
    noisy += (y[i] - Math.sin(x[i])) ** 2;
    fit += (res[i] - Math.sin(x[i])) ** 2;
  }
  assert.isTrue(fit < noisy);
});

test("loess is smoother with a larger bandwidth", () => {
  const {x, y} = sineData(100, .1, .2, seededRandom(2)),
        roughness = [.1, .5, 1].map((bandwidth) => {
          const res = loess(x, y, {bandwidth, robustnessIterations: 4});
          let s = 0;
          for (let i = 1; i < res.length; i++) s += (res[i] - res[i - 1]) ** 2;
          return s;
        });
  assert.isTrue(roughness[1] < roughness[0] && roughness[2] < roughness[1]);
});

test("loess is smoother with more robustness iterations when there are outliers", () => {
  const {x, y} = sineData(100, .1, .1, seededRandom(3));
  y[33] *= 100;
  y[66] *= -100;
  const roughness = [0, 1, 2, 3].map((robustnessIterations) => {
    const res = loess(x, y, {robustnessIterations});
    let s = 0;
    for (let i = 1; i < res.length; i++) s += Math.abs(res[i] - res[i - 1]);
    return s;
  });
  for (let k = 1; k < roughness.length; k++) assert.isTrue(roughness[k] < roughness[k - 1]);
});

// From Apache Commons Math issue MATH-296.
test("loess matches the Apache Commons Math reference values", () => {
  const x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0],
        y = [0.47, 0.48, 0.55, 0.56, -0.08, -0.04, -0.07, -0.07, -0.56, -0.46, -0.56, -0.52, -3.03, -3.08, -3.09, -3.04, 3.54, 3.46, 3.36, 3.35],
        expected = [0.461, 0.499, 0.541, 0.308, 0.175, -0.042, -0.072, -0.196, -0.311, -0.446, -0.557, -1.497, -2.133, -3.08, -3.09, -0.621, 0.982, 3.449, 3.389, 3.336];
  assert.inDelta(loess(x, y, {robustnessIterations: 3}), expected, .02);
});

test("loess does not depend on the units of x or y", () => {
  const i = Array.from({length: 10}, (_, k) => k),
        y = i.map((v) => v % 3),
        expected = loess(i, y, {bandwidth: .5});
  for (const unit of [1e-13, 1e13]) {
    assert.inDelta(loess(i.map((v) => v * unit), i, {bandwidth: .5}), i, 1e-12);
    assert.inDelta(loess(i.map((v) => v * unit), y, {bandwidth: .5}), expected, 1e-12);
  }
  assert.inDelta(loess(i, y.map((v) => v * 1e-20), {bandwidth: .5}).map((v) => v / 1e-20), expected, 1e-12);
});

test("loess with two points respects zero weights", () => {
  assert.deepEqual(loess([1, 2], [5, 100], {weights: [1, 0]}), [5, 5]);
  assert.deepEqual(loess([1, 2], [5, 100], {weights: [0, 2]}), [100, 100]);
});
