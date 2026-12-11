import test from "node:test";
import { bandwidths, kde, kernels } from "../src/index.js";
import assert from "./assert.js";

function integrate(f, from, to, step = 1e-3) {
  let s = 0;
  for (let x = from + step / 2; x < to; x += step) s += f(x) * step;
  return s;
}

test("each kernel integrates to 1", () => {
  for (const [name, kernel] of Object.entries(kernels)) {
    assert.inDelta(integrate(kernel, -10, 10), 1, 1e-5, name);
  }
});

test("kernels are zero outside [-1, 1], except the Gaussian", () => {
  for (const [name, kernel] of Object.entries(kernels)) {
    if (name !== "gaussian") assert.equal(kernel(1.5), 0, name);
  }
  assert.equal(kernels.epanechnikov(0), .75);
});

// Expected values are from R: bw.nrd0(c(1, 4, 3, 2)) and bw.nrd(c(1, 4, 3, 2)).
test("bandwidth selectors match R", () => {
  assert.inDelta(bandwidths.nrd0([1, 4, 3, 2]), .7635139420854616, 1e-15);
  assert.inDelta(bandwidths.nrd([1, 4, 3, 2]), .899249754011766, 1e-15);
});

test("nrd0 falls back when the spread is zero", () => {
  assert.equal(bandwidths.nrd0([5, 5]), .9 * 5 * Math.pow(2, -.2));
  assert.equal(bandwidths.nrd0([0, 0]), .9 * Math.pow(2, -.2));
  assert.equal(bandwidths.nrd([5, 5, 5, 5, 1]), 0);
});

test("bandwidth selectors need at least two values", () => {
  for (const f of Object.values(bandwidths)) assert.throws(() => f([5]), {name: "RangeError"});
});

test("kde computes the density with the given bandwidth", () => {
  const density = kde([1, 2, 4], {bandwidth: .5}),
        expected = [1, 2, 4].reduce((y, x) => y + kernels.gaussian((2 - x) / .5), 0) / (3 * .5);
  assert.inDelta(density(2), expected, 1e-15);
  assert.equal(density.bandwidth, .5);
});

test("kde uses nrd0 for the default bandwidth", () => {
  assert.equal(kde([1, 4, 3, 2]).bandwidth, bandwidths.nrd0([1, 4, 3, 2]));
  assert.equal(kde([1, 4, 3, 2], {bandwidth: bandwidths.nrd}).bandwidth, bandwidths.nrd([1, 4, 3, 2]));
});

test("kde handles samples with many repeated values", () => {
  const density = kde([1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]);
  assert.inDelta(integrate(density, -5, 11, .01), 1, 1e-3);
});

test("kde supports a bandwidth per observation", () => {
  const sample = [1, 2, 4],
        bandwidth = [.5, 1, 2],
        density = kde(sample, {bandwidth}),
        expected = sample.reduce((y, x, i) => y + kernels.gaussian((2 - x) / bandwidth[i]) / bandwidth[i], 0) / 3;
  assert.inDelta(density(2), expected, 1e-15);
  assert.deepEqual(density.bandwidth, bandwidth);
});

test("kde accepts per-observation bandwidths from a function", () => {
  const density = kde([1, 2, 4], {bandwidth: (sample) => sample.map(() => .5)});
  assert.deepEqual(density.bandwidth, [.5, .5, .5]);
  assert.inDelta(density(2), kde([1, 2, 4], {bandwidth: .5})(2), 1e-15);
});

test("kde with per-observation bandwidths integrates to 1", () => {
  const density = kde([0, 1, 2, 3, 4], {bandwidth: [.2, .5, 1, 2, 4]});
  assert.inDelta(integrate(density, -30, 40, .01), 1, 1e-6);
});

test("kde with per-observation bandwidths survives a change of units", () => {
  const density = kde([1, 2, 3, 4, 5], {bandwidth: [.5, .5, 1, 2, 2]}),
        scaled = kde([10, 20, 30, 40, 50], {bandwidth: [5, 5, 10, 20, 20]});
  for (const x of [1.5, 2.5, 3, 4.5]) assert.inDelta(scaled(10 * x) * 10, density(x), 1e-15);
});

test("kde with extremely wide components does not lose their mass", () => {
  const density = kde([0, 0, 0], {bandwidth: [1e308, 1e308, 1e308]});
  assert.inDelta(density(0), kernels.gaussian(0) / 1e308, 1e-315);
  assert.inDelta(density(1e307), kernels.gaussian(.1) / 1e308, 1e-315);
  const mixed = kde([0, 0], {bandwidth: [1e-300, 1e300]});
  assert.inDelta(mixed(0), (kernels.gaussian(0) / 1e-300 + kernels.gaussian(0) / 1e300) / 2, 1e285);
});

test("kde validates per-observation bandwidths", () => {
  assert.throws(() => kde([1, 2, 3], {bandwidth: [1, 2]}), {name: "RangeError"});
  assert.throws(() => kde([1, 2, 3], {bandwidth: [1, 0, 2]}), {name: "RangeError"});
  assert.throws(() => kde([1, 2, 3], {bandwidth: [1, -1, 2]}), {name: "RangeError"});
  assert.throws(() => kde([1, 2, 3], {bandwidth: [1, Infinity, 2]}), {name: "TypeError"});
  assert.throws(() => kde([1, 2, 3], {bandwidth: [1, NaN, 2]}), {name: "TypeError"});
  assert.throws(() => kde([1, 2, 3], {bandwidth: "1"}), {name: "TypeError"});
});

test("kde validates its input", () => {
  assert.throws(() => kde([1, 2, 3], {bandwidth: 0}), {name: "RangeError"});
  assert.throws(() => kde([5, 5, 5, 5, 1], {bandwidth: bandwidths.nrd}), {name: "RangeError"});
  assert.throws(() => kde([]), {name: "RangeError"});
  assert.throws(() => kde([1, NaN]), {name: "TypeError"});
  assert.throws(() => kde([1, 2], {kernel: "gaussian"}), {name: "TypeError"});
});
