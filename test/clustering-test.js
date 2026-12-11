import test from "node:test";
import { distances, hcluster, kmeans } from "../src/index.js";
import assert from "./assert.js";
import { seededRandom } from "./random.js";

test("distances", () => {
  const {euclidean, manhattan, chebyshev, minkowski, hamming, jaccard, braycurtis} = distances;
  assert.equal(euclidean([], []), 0);
  assert.equal(euclidean([0, 0], [3, 4]), 5);
  assert.equal(manhattan([0, 0], [3, 4]), 7);
  assert.equal(chebyshev([3, 2, 1], [1, 2, 3]), 2);
  assert.equal(minkowski(1)([0, 0], [3, 4]), 7);
  assert.equal(minkowski(2)([0, 0], [3, 4]), 5);
  assert.inDelta(minkowski(3)([0, 0], [3, 4]), Math.cbrt(91), 1e-15);
  assert.equal(minkowski(Infinity), chebyshev);
  assert.equal(hamming([3, 2, 1], [1, 2, 3]), 2);
  assert.equal(braycurtis([0, 1], [1, 1]), 1 / 3);
  assert.isTrue(Number.isNaN(braycurtis([0], [0])));
});

test("jaccard is the distance between sets of truthy positions", () => {
  assert.equal(distances.jaccard([1, 0, 1], [1, 1, 0]), 2 / 3);
  assert.equal(distances.jaccard([1, 1], [1, 1]), 0);
  assert.equal(distances.jaccard([1, 0], [0, 1]), 1);
  assert.equal(distances.jaccard([0, 0], [0, 0]), 0);
  assert.equal(distances.jaccard([true, false], [true, true]), .5);
});

test("distances reject arrays of different lengths", () => {
  for (const [name, f] of Object.entries(distances)) {
    if (name !== "minkowski") assert.throws(() => f([1, 2], [1]), {name: "RangeError"}, name);
  }
  assert.throws(() => distances.minkowski(0), {name: "RangeError"});
});

function twoBlobs(random) {
  const vectors = [];
  for (let i = 0; i < 100; i++) vectors.push([random(), random()]);
  for (let i = 0; i < 100; i++) vectors.push([10 + random(), 10 + random()]);
  return vectors;
}

test("kmeans separates two clusters", () => {
  const {assignments, centroids, iterations} = kmeans(twoBlobs(seededRandom(1)), {k: 2, random: seededRandom(2)});
  for (let i = 0; i < 200; i++) assert.equal(assignments[i], assignments[i < 100 ? 0 : 100]);
  assert.notEqual(assignments[0], assignments[100]);
  const low = centroids[assignments[0]];
  assert.inDelta(low, [.5, .5], .15);
  assert.isTrue(iterations >= 1);
});

test("kmeans is reproducible with a seeded random source", () => {
  const vectors = twoBlobs(seededRandom(3)).concat(twoBlobs(seededRandom(4)).map(([x, y]) => [x + 20, y]));
  assert.deepEqual(kmeans(vectors, {k: 3, random: seededRandom(5)}), kmeans(vectors, {k: 3, random: seededRandom(5)}));
});

test("kmeans validates its input", () => {
  assert.throws(() => kmeans([[1], [1], [1]], {k: 2}), {name: "RangeError", message: "There are fewer distinct vectors than clusters."});
  assert.throws(() => kmeans([[1], [2]], {}), {name: "RangeError"});
  assert.throws(() => kmeans([[1], [2]], {k: 1.5}), {name: "RangeError"});
  assert.throws(() => kmeans([[1], [2, 3]], {k: 1}), {name: "RangeError"});
  assert.throws(() => kmeans([], {k: 1}), {name: "RangeError"});
});

function heights(root) {
  const result = [];
  (function walk(node) {
    if (!node.left) return;
    result.push(node.height);
    walk(node.left);
    walk(node.right);
  })(root);
  return result.sort((a, b) => a - b);
}

// Expected heights are from https://github.com/jdfekete/reorder.js/pull/48.
test("hcluster linkage heights", () => {
  const small = [[1], [2], [5]],
        large = [[1], [2], [5], [7], [50], [55]],
        distance = distances.manhattan;
  assert.deepEqual(heights(hcluster(small, {distance})), [1, 3]);
  assert.deepEqual(heights(hcluster(large, {distance})), [1, 2, 3, 5, 43]);
  assert.deepEqual(heights(hcluster(small, {distance, linkage: "complete"})), [1, 4]);
  assert.deepEqual(heights(hcluster(large, {distance, linkage: "complete"})), [1, 2, 5, 6, 54]);
  assert.deepEqual(heights(hcluster(small, {distance, linkage: "average"})), [1, 3.5]);
  assert.deepEqual(heights(hcluster(large, {distance, linkage: "average"})), [1, 2, 4.5, 5, 48.75]);
});

test("hcluster parents are never closer than their children", () => {
  const random = seededRandom(1),
        vectors = Array.from({length: 250}, () => [random(), random(), random(), random()]);
  for (const linkage of ["single", "complete", "average"]) {
    (function walk(node) {
      if (!node.left) return;
      assert.isTrue(node.height >= node.left.height && node.height >= node.right.height, linkage);
      walk(node.left);
      walk(node.right);
    })(hcluster(vectors, {linkage}));
  }
});

test("hcluster nodes", () => {
  const root = hcluster([[1], [2], [5]]);
  assert.equal(root.size, 3);
  assert.equal(root.depth, 2);
  assert.equal(root.index, 4);
  assert.inDelta(root.centroid, [8 / 3], 1e-15);
  assert.equal(root.left.index, 3);
  assert.deepEqual([root.left.left.index, root.left.right.index].sort(), [0, 1]);
  assert.equal(root.right.index, 2);
  assert.deepEqual(hcluster([[7, 8]]), {left: null, right: null, height: 0, size: 1, depth: 0, index: 0, centroid: [7, 8]});
});

test("hcluster validates its input", () => {
  assert.throws(() => hcluster([[1], [2]], {linkage: "ward"}), {name: "RangeError", message: "Unknown linkage: ward"});
  assert.throws(() => hcluster([]), {name: "RangeError"});
  assert.throws(() => hcluster([[1], [2]], {distance: null}), {name: "TypeError"});
});

test("hcluster and kmeans reject distances that are not finite", () => {
  const error = {name: "RangeError"};
  assert.throws(() => hcluster([[0, 0], [0, 0], [1, 1]], {distance: distances.braycurtis}), error);
  assert.throws(() => hcluster([[0], [1], [100], [101]], {distance: (a, b) => Math.abs(a[0] - b[0]) > 50 ? Infinity : Math.abs(a[0] - b[0])}), error);
  assert.throws(() => kmeans([[0, 0], [1, 1]], {k: 2, distance: () => NaN}), error);
});

test("hcluster frequencies match the expanded observations", () => {
  const random = seededRandom(7),
        distinct = Array.from({length: 30}, () => [random(), random()]),
        frequencies = distinct.map(() => 1 + Math.floor(random() * 100)),
        expanded = [];
  for (let i = 0; i < distinct.length; i++) {
    for (let j = 0; j < frequencies[i]; j++) expanded.push(distinct[i]);
  }
  for (const linkage of ["single", "complete", "average"]) {
    const compressed = hcluster(distinct, {linkage, frequencies}),
          full = hcluster(expanded, {linkage});
    assert.equal(compressed.size, expanded.length);
    // The zero-height merges of identical observations are collapsed away.
    assert.inDelta(heights(compressed), heights(full).filter(h => h > 0), 1e-10, linkage);
    assert.inDelta(compressed.centroid, full.centroid, 1e-10, linkage);
    // Every cluster's centroid is the mean of its observations, and its size
    // their total frequency.
    (function walk(node) {
      if (!node.left) return;
      const leaves = [];
      (function collect({left, right, index}) {
        if (left) collect(left), collect(right);
        else leaves.push(index);
      })(node);
      const size = leaves.reduce((sum, i) => sum + frequencies[i], 0),
            centroid = [0, 0];
      for (const i of leaves) {
        centroid[0] += frequencies[i] * distinct[i][0] / size;
        centroid[1] += frequencies[i] * distinct[i][1] / size;
      }
      assert.equal(node.size, size);
      assert.inDelta(node.centroid, centroid, 1e-10, linkage);
      walk(node.left);
      walk(node.right);
    })(compressed);
  }
});

test("hcluster heights do not change when the frequencies are scaled", () => {
  const random = seededRandom(8),
        distinct = Array.from({length: 40}, () => [random(), random()]),
        frequencies = distinct.map(() => 1 + Math.floor(random() * 50));
  for (const linkage of ["single", "complete", "average"]) {
    const unscaled = heights(hcluster(distinct, {linkage, frequencies}));
    for (const factor of [1e-3, 7, 1000]) {
      const scaled = heights(hcluster(distinct, {linkage, frequencies: frequencies.map(f => f * factor)}));
      assert.inDelta(scaled, unscaled, 1e-10, `${linkage} × ${factor}`);
    }
  }
});

test("hcluster frequencies save space for many repeated observations", () => {
  const distinct = [[0], [1], [10], [11], [500]],
        frequencies = [400000, 300000, 200000, 99999, 1],
        root = hcluster(distinct, {linkage: "average", frequencies});
  // A million observations take the space of the five distinct vectors.
  assert.equal(root.size, 1000000);
  assert.inDelta(root.centroid, [(300000 * 1 + 200000 * 10 + 99999 * 11 + 1 * 500) / 1000000], 1e-10);
  assert.inDelta(heights(root), heights(hcluster(distinct, {linkage: "average", frequencies: frequencies.map(f => f / 1000)})), 1e-10);
});

test("hcluster validates frequencies", () => {
  assert.throws(() => hcluster([[1], [2]], {frequencies: [1]}), {name: "RangeError", message: "frequencies and vectors must have the same length."});
  assert.throws(() => hcluster([[1], [2]], {frequencies: [1, 0]}), {name: "RangeError", message: "frequencies must be positive."});
  assert.throws(() => hcluster([[1], [2]], {frequencies: [1, -2]}), {name: "RangeError", message: "frequencies must be positive."});
  assert.throws(() => hcluster([[1], [2]], {frequencies: [1, NaN]}), {name: "TypeError", message: "frequencies must contain only finite numbers."});
  assert.throws(() => hcluster([[1], [2]], {frequencies: [1, Infinity]}), {name: "TypeError", message: "frequencies must contain only finite numbers."});
  assert.throws(() => hcluster([[1], [2]], {frequencies: 5}), {name: "TypeError", message: "frequencies must be an array."});
  assert.deepEqual(hcluster([[7, 8]], {frequencies: [5]}), {left: null, right: null, height: 0, size: 5, depth: 0, index: 0, centroid: [7, 8]});
});

test("hcluster depth is the height of the node in merges", () => {
  const root = hcluster([[0], [1], [10], [11]]);
  assert.equal(root.size, 4);
  assert.equal(root.depth, 2);
  assert.equal(root.left.depth, 1);
  assert.equal(root.left.left.depth, 0);
});

test("distances neither overflow nor underflow", () => {
  assert.equal(distances.euclidean([1e200], [-1e200]), 2e200);
  assert.equal(distances.euclidean([3e-200, 0], [0, 4e-200]), 5e-200);
  assert.equal(distances.minkowski(1000)([0, 0], [3, 4]), 4);
  assert.inDelta(distances.braycurtis([1e308, 1e308], [1e308, 0]), 1 / 3, 1e-15);
  assert.equal(hcluster([[1e200], [-1e200]]).height, 2e200);
});

test("hcluster accepts vectors of any values that the distance accepts", () => {
  const booleans = hcluster([[true, false, true], [false, true, true], [true, false, false]], {distance: distances.jaccard});
  assert.equal(booleans.size, 3);
  assert.equal(booleans.centroid, null);
  assert.equal(booleans.left.left.centroid, null);
  const strings = hcluster([["a", "b"], ["a", "c"], ["x", "y"]], {distance: distances.hamming});
  assert.equal(strings.height, 2);
  assert.deepEqual([strings.left.left.index, strings.left.right.index].sort(), [0, 1]);
  assert.throws(() => hcluster([["a"], ["b"]]), {name: "RangeError"});
  assert.throws(() => kmeans([["a"], ["b"]], {k: 1}), {name: "TypeError"});
});

test("random sources must return numbers in [0, 1)", () => {
  for (const random of [() => -.1, () => 1, () => 1.5, () => NaN]) {
    assert.throws(() => kmeans([[0], [1]], {k: 2, random}), {name: "RangeError"});
  }
  assert.throws(() => kmeans([[0], [1]], {k: 1, random: 5}), {name: "TypeError"});
});
