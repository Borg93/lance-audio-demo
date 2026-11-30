/**
 * Where the cards go: a wall of equal 4:3 screens on a grid that repeats in x and y, so the field never ends.
 *
 * The Space lays cards out in justified rows of their own aspect ratios; here every card is the same television, so
 * the tile is a plain grid of `cols × rows` slots. A search result set is placed in rings around the centre slot: the
 * best hit in the middle, the next ones on the nearest slots outward (the Space's spiral, on a grid).
 */
import type { Item } from '#lib/search/types.ts';

/** A television in layout units (a 4:3 tube plus its side panel); at zoom 1 it spans about 44% of the view width. */
export const CARD_W = 700;
export const CARD_H = 489;
/** Stacked sets touch: a hand's width between them, less between rows (they sit on each other). */
export const GAP_X = 14;
export const GAP_Y = 8;
export const PITCH_X = CARD_W + GAP_X;
export const PITCH_Y = CARD_H + GAP_Y;

export interface Slot {
	item: Item;
	/** Rank in the result set (0 = best), or the index in the browse order. */
	rank: number;
	score?: number | undefined;
}

export interface Layout {
	/** Columns and rows of the repeating tile. */
	cols: number;
	rows: number;
	/** `slots[row * cols + col]`; null for an empty slot. */
	slots: (Slot | null)[];
	/** The tile cell of the centre slot (rank 0 of a result set). */
	originCol: number;
	originRow: number;
}

/** The slot at grid cell (gx, gy) of the infinite field, gx/gy relative to the origin slot. */
export function slotAt(layout: Layout, gx: number, gy: number): Slot | null {
	const c = (((gx + layout.originCol) % layout.cols) + layout.cols) % layout.cols;
	const r = (((gy + layout.originRow) % layout.rows) + layout.rows) % layout.rows;
	return layout.slots[r * layout.cols + c] ?? null;
}

/** Browse: every item on a roughly square tile, in a stable shuffled order so kinds mix. */
export function browseLayout(items: readonly Item[], key: (item: Item) => number): Layout {
	const n = Math.max(1, items.length);
	const cols = Math.max(1, Math.ceil(Math.sqrt((n * PITCH_Y) / PITCH_X)));
	const rows = Math.max(1, Math.ceil(n / cols));
	const order = [...items].sort((a, b) => key(a) - key(b));
	const slots: (Slot | null)[] = Array.from({ length: cols * rows }, (_, i) => {
		const item = order[i];
		return item ? { item, rank: i } : null;
	});
	return { cols, rows, slots, originCol: Math.floor(cols / 2), originRow: Math.floor(rows / 2) };
}

/** Results: rank 0 in the centre slot, then the nearest free slots outward (by distance, then angle). */
export function resultLayout(hits: readonly { item: Item; score: number }[]): Layout {
	const n = Math.max(1, hits.length);
	// The tile repeats across the wall, so every slot of it must hold a hit: an empty slot would come back as a
	// regular pattern of dark sets. Take the near-square tile that fits the most hits (60 hits: 10 by 6) and leave
	// out the few weakest that do not fill a row.
	const root = Math.sqrt(n);
	let cols = 1;
	let rows = 1;
	for (let c = Math.max(1, Math.floor(root)); c <= Math.ceil(root) + 2; c++) {
		const r = Math.floor(n / c);
		if (r >= 1 && c * r > cols * rows) {
			cols = c;
			rows = r;
		}
	}
	const oc = Math.floor(cols / 2);
	const or = Math.floor(rows / 2);
	const cells: { c: number; r: number; d: number; a: number }[] = [];
	for (let r = 0; r < rows; r++)
		for (let c = 0; c < cols; c++) {
			const dx = (c - oc) * PITCH_X;
			const dy = (r - or) * PITCH_Y;
			cells.push({ c, r, d: Math.hypot(dx, dy), a: (Math.atan2(dy, dx) + 2 * Math.PI) % (2 * Math.PI) });
		}
	cells.sort((p, q) => p.d - q.d || p.a - q.a);
	const slots: (Slot | null)[] = Array.from({ length: cols * rows }, () => null);
	hits.forEach((h, rank) => {
		const cell = cells[rank];
		if (cell) slots[cell.r * cols + cell.c] = { item: h.item, rank, score: h.score };
	});
	return { cols, rows, slots, originCol: oc, originRow: or };
}

/**
 * How many top results stand out: a gap in the sorted score curve well above the median of the lower half.
 * The camera frames that many after a search (the Space's rule); null when no gap stands out.
 */
export function standoutCount(scores: readonly number[]): number | null {
	const s = scores.filter(Number.isFinite).sort((a, b) => b - a);
	if (s.length === 0) return null;
	if (s.length === 1) return 1;
	const lower = s.slice(Math.floor(s.length / 2));
	const m = Math.floor(lower.length / 2);
	const median = lower.length % 2 ? lower[m]! : (lower[m - 1]! + lower[m]!) / 2;
	const spread = s[0]! - median;
	if (spread < 0.08) return null;
	const steps = s.slice(0, Math.min(6, s.length - 1)).map((v, i) => v - s[i + 1]!);
	const need = Math.max(0.035, spread * 0.25, Math.max(...steps) * 0.9);
	const i = steps.findIndex((dv) => dv >= need - 1e-9);
	return i < 0 ? null : i + 1;
}
