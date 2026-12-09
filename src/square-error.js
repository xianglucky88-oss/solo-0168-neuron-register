export function squareError(a, b) { return a.reduce((sum, x, i) => sum + (x - b[i]) ** 2, 0); }
