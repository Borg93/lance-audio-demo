/**
 * The index arithmetic of the Space's worker: float16 decoding, L2 normalisation, and a top-k cosine search with a
 * per-modality calibration and a score floor.
 */
import type { Modality } from './types';

/** Audio similarities run higher than image and video ones; the Space subtracts this offset and rescales. */
export const AUDIO_OFFSET = 0.08;
/** Hits whose calibrated score is under this are dropped. */
export const SCORE_FLOOR = 0.65;
export const MAX_LIMIT = 60;

// Indexes below are in bounds by construction (loop bounds, heap positions), hence the `!` on typed-array and heap
// reads that `noUncheckedIndexedAccess` widens to `T | undefined`.
const POW2 = Float32Array.from({ length: 31 }, (_, e) => 2 ** (e - 25));

/** Little-endian IEEE half floats to f32. */
export function decodeFloat16(buffer: ArrayBuffer): Float32Array {
	if (buffer.byteLength % 2) throw new Error('Invalid float16 index length.');
	const view = new DataView(buffer);
	const out = new Float32Array(buffer.byteLength / 2);
	for (let i = 0; i < out.length; i++) {
		const h = view.getUint16(i * 2, true);
		const exp = (h >>> 10) & 31;
		const frac = h & 1023;
		const mag =
			exp === 0 ? frac * 2 ** -24 : exp === 31 ? (frac ? NaN : Infinity) : (1024 + frac) * POW2[exp]!;
		out[i] = h & 32768 ? -mag : mag;
	}
	return out;
}

function norm(v: Float32Array, offset: number, dims: number): number {
	let s = 0;
	for (let i = 0; i < dims; i++) s += v[offset + i]! * v[offset + i]!;
	const n = Math.sqrt(s);
	if (!Number.isFinite(n) || n === 0) throw new Error('Gemma returned an empty embedding.');
	return n;
}

/** Normalise one vector in place. */
export function normalize(v: Float32Array, dims = v.length): Float32Array {
	if (v.length !== dims) throw new Error(`Gemma embeddings must contain ${dims} values.`);
	const n = norm(v, 0, dims);
	for (let i = 0; i < dims; i++) v[i]! /= n;
	return v;
}

/** Normalise every row of a row-major matrix in place. */
export function normalizeRows(m: Float32Array, dims: number): Float32Array {
	if (!m.length || m.length % dims) throw new Error('Invalid media embedding dimensions.');
	for (let o = 0; o < m.length; o += dims) {
		const n = norm(m, o, dims);
		for (let i = 0; i < dims; i++) m[o + i]! /= n;
	}
	return m;
}

/** The Space's calibration: audio scores are shifted down by `AUDIO_OFFSET` and rescaled to [-1, 1]. */
export function calibrate(similarity: number, modality: Modality): number {
	const offset = modality === 'audio' ? AUDIO_OFFSET : 0;
	return Math.max(-1, Math.min(1, (similarity - offset) / (1 - offset)));
}

export interface Ranked {
	index: number;
	score: number;
	similarity: number;
}

/** Better first: higher score, then lower index. */
const worse = (a: Ranked, b: Ranked) => a.score < b.score || (a.score === b.score && a.index > b.index);

/**
 * The best `limit` rows of `matrix` for `query`, best first, skipping `excluded` rows and rows under the floor.
 * A min-heap of size `limit`, as in the Space.
 */
export function topK(
	query: Float32Array,
	matrix: Float32Array,
	modalities: Modality[],
	dims: number,
	limit = MAX_LIMIT,
	excluded: Set<number> = new Set(),
): Ranked[] {
	if (query.length !== dims) throw new Error(`Gemma embeddings must contain ${dims} values.`);
	if (!matrix.length || matrix.length % dims) throw new Error('Invalid media embedding dimensions.');
	if (!Number.isInteger(limit) || limit < 1 || limit > MAX_LIMIT)
		throw new Error(`Search limit must be between 1 and ${MAX_LIMIT}.`);
	const rows = matrix.length / dims;
	if (modalities.length !== rows) throw new Error('The media modalities do not match the embedding rows.');

	const qn = norm(query, 0, dims);
	const k = Math.min(limit, rows);
	const heap: Ranked[] = [];
	for (let r = 0; r < rows; r++) {
		if (excluded.has(r)) continue;
		let dot = 0;
		const o = r * dims;
		for (let i = 0; i < dims; i++) dot += query[i]! * matrix[o + i]!;
		if (!Number.isFinite(dot)) throw new Error('The media database contains an invalid embedding.');
		const similarity = Math.max(-1, Math.min(1, dot / qn));
		const score = calibrate(similarity, modalities[r]!);
		if (score < SCORE_FLOOR) continue;
		const hit = { index: r, score, similarity };
		if (heap.length < k) {
			heap.push(hit);
			let i = heap.length - 1;
			while (i > 0) {
				const p = (i - 1) >> 1;
				if (!worse(heap[i]!, heap[p]!)) break;
				[heap[p], heap[i]] = [heap[i]!, heap[p]!];
				i = p;
			}
		} else if (worse(heap[0]!, hit)) {
			heap[0] = hit;
			let i = 0;
			for (;;) {
				const l = i * 2 + 1;
				if (l >= heap.length) break;
				const rr = l + 1;
				const c = rr < heap.length && worse(heap[rr]!, heap[l]!) ? rr : l;
				if (!worse(heap[c]!, heap[i]!)) break;
				[heap[i], heap[c]] = [heap[c]!, heap[i]!];
				i = c;
			}
		}
	}
	return heap.sort((a, b) => b.score - a.score || a.index - b.index);
}

/** One int8 vector set over the items: row-major values and the factor that restores each row's unit length. */
export interface Leg {
	name: string;
	values: Int8Array;
	scale: Float32Array;
}

/** The first `dims` values of `v`, renormalised (EmbeddingGemma 2 vectors can be cut short: Matryoshka). */
export function truncate(v: Float32Array, dims: number): Float32Array {
	if (v.length < dims) throw new Error(`Gemma embeddings must contain at least ${dims} values.`);
	return normalize(v.slice(0, dims), dims);
}

/**
 * The best `limit` items for `query` when every item has several vectors (its words, its picture, its sound): an
 * item's score is its best leg, so a text query finds it by what is said and a dropped picture by what is shown.
 * The sound leg gets the Space's audio calibration.
 */
export function topKLegs(
	query: Float32Array,
	legs: readonly Leg[],
	dims: number,
	floor: number,
	limit = MAX_LIMIT,
	excluded: Set<number> = new Set(),
): Ranked[] {
	if (query.length !== dims) throw new Error(`Gemma embeddings must contain ${dims} values.`);
	const first = legs[0];
	if (!first) throw new Error('The archive has no vectors.');
	const rows = first.scale.length;
	const best = new Float32Array(rows).fill(-2);
	const raw = new Float32Array(rows).fill(-2);
	for (const leg of legs) {
		if (leg.values.length !== rows * dims) throw new Error(`The ${leg.name} vectors do not match the archive.`);
		const modality: Modality = leg.name === 'audio' ? 'audio' : 'video';
		const v = leg.values;
		for (let r = 0, o = 0; r < rows; r++, o += dims) {
			let dot = 0;
			for (let i = 0; i < dims; i++) dot += query[i]! * v[o + i]!;
			const similarity = Math.max(-1, Math.min(1, dot * leg.scale[r]!));
			const score = calibrate(similarity, modality);
			if (score > best[r]!) {
				best[r] = score;
				raw[r] = similarity;
			}
		}
	}
	const out: Ranked[] = [];
	for (let r = 0; r < rows; r++)
		if (best[r]! >= floor && !excluded.has(r)) out.push({ index: r, score: best[r]!, similarity: raw[r]! });
	return out.sort((a, b) => b.score - a.score || a.index - b.index).slice(0, limit);
}
