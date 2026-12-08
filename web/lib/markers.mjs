/**
 * Split an answer into text parts and [n] citation markers.
 * Only the single form "[n]" counts; "[1, 2]" stays text. Parts are rendered as
 * React text nodes, never as HTML.
 * @param {string} text
 * @returns {Array<{type: "text", value: string} | {type: "cite", n: number}>}
 */
export function splitMarkers(text) {
  return text
    .split(/\[(\d+)\]/)
    .map((value, i) => (i % 2 ? { type: "cite", n: Number(value) } : { type: "text", value }))
    .filter((part) => part.type === "cite" || part.value !== "");
}
