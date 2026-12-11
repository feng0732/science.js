import { bandwidths } from "./bandwidths.js";
import { kernels } from "./kernels.js";
import { checkOptions, requireFiniteNumbers, requireFunction, requireSameLength } from "../validate.js";

// Kernel density estimation. Returns the estimated density function, with the
// bandwidth used as its bandwidth property: a number, or, when each
// observation has its own bandwidth, an array of numbers.
export function kde(sample, options) {
  const {kernel = kernels.gaussian, bandwidth = bandwidths.nrd0} = checkOptions(options, ["kernel", "bandwidth"], "kde");
  requireFiniteNumbers(sample, "sample");
  if (!sample.length) throw new RangeError("sample must not be empty.");
  requireFunction(kernel, "kernel");

  const values = Array.from(sample),
        n = values.length,
        h = typeof bandwidth === "function" ? bandwidth(values) : bandwidth;

  if (typeof h === "number") {
    if (!(h > 0 && h < Infinity)) throw new RangeError("Bandwidth must be a positive finite number.");

    function density(x) {
      let y = 0;
      for (let i = 0; i < n; i++) y += kernel((x - values[i]) / h);
      return y / (h * n);
    }

    density.bandwidth = h;
    return density;
  }

  // Per-observation bandwidths: the density is the mixture
  // (1/n) Σ kernel((x − xᵢ) / hᵢ) / hᵢ, in which each term integrates to 1/n,
  // so the total probability mass is 1. Each term is normalised on its own
  // before being summed, so that even extremely wide components, whose
  // bandwidths would overflow if multiplied by n, keep their mass.
  requireFiniteNumbers(h, "bandwidth");
  requireSameLength(sample, h);
  const hs = Array.from(h);
  for (let i = 0; i < n; i++) {
    if (!(hs[i] > 0)) throw new RangeError("Each bandwidth must be a positive number.");
  }

  function adaptiveDensity(x) {
    let y = 0;
    for (let i = 0; i < n; i++) y += kernel((x - values[i]) / hs[i]) / hs[i];
    return y / n;
  }

  adaptiveDensity.bandwidth = hs.slice();
  return adaptiveDensity;
}
