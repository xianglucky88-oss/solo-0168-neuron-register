import { squareError } from './square-error.js';
export function costTable(left, right) { return left.map(a => right.map(b => squareError(a, b))); }
