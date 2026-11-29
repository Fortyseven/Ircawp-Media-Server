// Upscale-mode helpers. The server is authoritative (it rejects an output whose
// longest edge exceeds the backend's `max_output_edge`); these mirror that rule
// so the form can say so before a request is sent.

export const FALLBACK_FACTORS = [1, 2, 4];
export const FALLBACK_CREATIVITY = [0, 8];
export const FALLBACK_FACTOR = 2;
export const FALLBACK_LEVEL = 4;
export const FALLBACK_MAX_EDGE = 8192;

const FACTOR_LABELS = { 1: "×1 · enhance only", 2: "×2", 4: "×4" };

export function factorLabel(factor) {
    return FACTOR_LABELS[factor] ?? `×${factor}`;
}

// The settings a backend advertises (`capabilities[id].upscale`), with
// fallbacks so a server that omits a field never breaks the form.
export function upscaleSettings(caps) {
    const advertised = caps?.upscale ?? {};
    const factors = Array.isArray(advertised.factors) && advertised.factors.length
        ? advertised.factors
        : FALLBACK_FACTORS;
    const [min, max] = Array.isArray(advertised.creativity)
        ? advertised.creativity
        : FALLBACK_CREATIVITY;
    return {
        factors,
        creativityMin: min,
        creativityMax: max,
        defaultFactor: factors.includes(advertised.default_factor)
            ? advertised.default_factor
            : factors.includes(FALLBACK_FACTOR)
              ? FALLBACK_FACTOR
              : factors[0],
        defaultCreativity: Number.isInteger(advertised.default_creativity)
            ? advertised.default_creativity
            : FALLBACK_LEVEL,
        maxOutputEdge: advertised.max_output_edge > 0
            ? advertised.max_output_edge
            : FALLBACK_MAX_EDGE,
    };
}

export function outputDimensions(width, height, factor) {
    return { width: width * factor, height: height * factor };
}

export function exceedsLimit(width, height, factor, maxEdge) {
    return Math.max(width, height) * factor > maxEdge;
}

// Words for the creativity slider; the model card: higher "allows more
// generated detail and less fidelity to the input".
export function creativityHint(level, min = 0, max = 8) {
    const t = max > min ? (level - min) / (max - min) : 0;
    if (t <= 0.125) return "most faithful";
    if (t < 0.5) return "faithful";
    if (t === 0.5) return "balanced";
    if (t < 1) return "inventive";
    return "most inventive";
}
