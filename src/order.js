export function natural(size) { return Array.from({ length: size }, (_, i) => i); }
export function composeOrder(original, change) { return change.map(i => original[i]); }
