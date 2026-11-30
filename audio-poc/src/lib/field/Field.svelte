<script lang="ts">
	/**
	 * The wall: an endless stack of television sets wrapped on a sphere, drawn with TypeGPU. Drag to move, wheel or
	 * pinch to zoom, click a set to open it. A new result set flies in on the Space's golden-angle spiral and the camera
	 * frames the hits that stand out.
	 *
	 * Drawing is on demand: a frame is drawn while the camera moves, a set flies in, a picture lands or a film shows a
	 * new frame; otherwise at 12 fps for the tubes' noise. The render scale follows the measured frame time.
	 */
	import type { Attachment } from 'svelte/attachments';
	import type { Item } from '#lib/search/types.ts';
	import {
		createFieldRenderer,
		MATERIALS,
		MAX_CARDS,
		type CardInstance,
		type FieldRenderer,
	} from './renderer.ts';
	import { decodeRGBE } from './hdr.ts';
	import { CardMedia, LIVE_LIMIT } from './media.ts';
	import { Navigation } from './navigation.ts';
	import { CARD_H, CARD_W, PITCH_X, PITCH_Y, slotAt, type Layout, type Slot } from './layout.ts';
	import {
		hash01,
		mulMat3Vec,
		projectPoint,
		quatMul,
		quatToMat3,
		easeOutQuart,
		sat,
		slerp,
		smootherstep,
		sphereAt,
		type Camera,
		type Quat,
	} from './math.ts';

	let {
		layout,
		version,
		frameCount = null,
		paused = false,
		onopen,
	}: {
		layout: Layout;
		/** Bumped for every new result set: the sets fly in and the camera frames them. */
		version: number;
		/** How many top hits to frame after a search (null: about nine). */
		frameCount?: number | null;
		/** The viewer is open: the films stop and the wall dims. */
		paused?: boolean;
		onopen: (item: Item, score: number | undefined, rank: number) => void;
	} = $props();

	let failure = $state<string | null>(null);
	let hover = $state<{ item: Item; score: number | undefined; x: number; y: number } | null>(null);
	let dragging = $state(false);

	const nav = new Navigation();
	const reducedMotion =
		typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
	const ENTRANCE_MS = 1100;
	const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
	const IDLE_MS = 1000 / 12;

	let host: HTMLDivElement | null = null;
	let media: CardMedia | null = null;
	let enteredAt = 0;
	let seenVersion = -1;
	let dim = 0;
	let dirty = true;
	/** `?fps` in the address shows the frame time and the render scale, to see how a machine copes. */
	const showStats = typeof location !== 'undefined' && new URLSearchParams(location.search).has('fps');
	let stats = $state('measuring…');
	let statsAt = 0;
	/** When the camera last moved, so films are only started once the view rests. */
	let lastMoveAt = 0;
	let hoverId: string | null = null;
	/** The wall before the latest result set; it is pushed out while the new one flies in. */
	let leaving: Layout | null = null;
	let shownLayout: Layout | null = null;

	/** The set flying to centre stage when clicked (in), or back to its place when the viewer closes (out). */
	const FOCUS_IN_MS = 520;
	const FOCUS_OUT_MS = 420;
	let focus: {
		gx: number;
		gy: number;
		id: string;
		dir: 'in' | 'out';
		at: number;
		opened: boolean;
		slot: Slot;
	} | null = null;
	let wasPaused = false;
	/** The clock of the last drawn frame; the rAF time, or the demo recorder's. */
	let clock = 0;

	/** Per-item looks, computed once: style, material, seed. */
	const looks = new Map<string, { style: number; material: number; seed: number }>();
	function lookOf(item: Item) {
		let l = looks.get(item.id);
		if (!l) {
			l = {
				style: hash01(item.id + '#tv') < 0.62 ? 0 : 1,
				material: Math.floor(hash01(item.id + '#m') * MATERIALS),
				seed: hash01(item.id),
			};
			looks.set(item.id, l);
		}
		return l;
	}
	/**
	 * Sets of different widths on a gapless grid: neighbours share their two slots unevenly. The wall between a pair
	 * moves left or right by up to WIDTH_SWING, so one set is wider and the other narrower by the same amount, and
	 * rows stay packed edge to edge. Pairs start on even columns in even rows and odd columns in odd rows, so the
	 * seams do not line up down the wall. Returns the set's width and how far its centre moves.
	 */
	const WIDTH_SWING = 56;
	function cellWidth(gx: number, gy: number): { w: number; shift: number } {
		const odd = gy & 1;
		const left = Math.floor((gx - odd) / 2) * 2 + odd;
		const swing = (cellHash(left, gy, 7) - 0.5) * 2 * WIDTH_SWING;
		return { w: gx === left ? CARD_W + swing : CARD_W - swing, shift: swing / 2 };
	}
	/** A grid cell's hand-stacked offset and tilt, from an integer hash (no strings per frame). */
	function cellHash(gx: number, gy: number, salt: number): number {
		let h = Math.imul(gx | 0, 0x27d4eb2d) ^ Math.imul(gy | 0, 0x165667b1) ^ salt;
		h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
		h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
		return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
	}

	/** Where a result set starts its flight: the Space's entrance, staggered 15 ms per rank. */
	function entrance(id: string, rank: number, t: number, W: number, H: number) {
		const r = Math.max(0, Math.floor(rank));
		const delay = Math.min(150, r * 15) / ENTRANCE_MS;
		const local = sat((t - delay) / (1 - delay));
		const e = smootherstep(local);
		const inv = 1 - e;
		const jitter = hash01(id);
		const ang = (r - 1) * GOLDEN_ANGLE + (jitter - 0.5) * 0.24 + e * 0.58;
		const dist = r === 0 ? 0 : Math.hypot(W, H) * (0.56 + jitter * 0.08) * inv;
		return {
			x: r === 0 ? 0 : Math.cos(ang) * dist,
			y: r === 0 ? 0 : Math.sin(ang) * dist,
			z: -Math.min(180, Math.min(W, H) * 0.18) * inv * (r === 0 ? 0.4 : 1),
			opacity: smootherstep(sat(local / 0.34)),
			scale: 1 - (r === 0 ? 0.04 : 0.14) * inv,
		};
	}

	/** Frame the first `count` hits around the centre slot. */
	function frameResults(count: number) {
		const cols = Math.max(1, Math.ceil(Math.sqrt(count)));
		const rows = Math.max(1, Math.ceil(count / cols));
		const narrow = nav.width < 650;
		const availW = nav.width - (narrow ? 48 : 100);
		const availH = nav.height - (narrow ? 224 : 208);
		const z = Math.min(availW / (cols * PITCH_X * nav.cardScale), availH / (rows * PITCH_Y * nav.cardScale));
		// Never closer than about three sets across: the hits are a wall, not a single set.
		nav.goTo(0, 0, Math.min(z, 0.8));
	}

	// ── per-frame state, reused across frames ──
	interface Drawn {
		card: CardInstance;
		slot: Slot;
		dist: number;
		leaving: boolean;
		gx: number;
		gy: number;
	}
	const pool: Drawn[] = [];
	let drawnCount = 0;
	const order: Drawn[] = [];
	const cards: CardInstance[] = [];
	let lastCamera: Camera = nav.camera();

	function cardAt(i: number): Drawn {
		let d = pool[i];
		if (!d) {
			d = {
				card: {
					x: 0,
					y: 0,
					z: 0,
					w: 0,
					h: 0,
					q: [0, 0, 0, 1],
					layer: 0,
					opacity: 1,
					hover: 0,
					style: 0,
					material: 0,
					seed: 0,
					live: 0,
					lens: 1,
					dispersion: 1,
					sphereRadius: 0,
				},
				slot: null as unknown as Slot,
				dist: 0,
				leaving: false,
				gx: 0,
				gy: 0,
			};
			pool[i] = d;
		}
		return d;
	}

	/** Lay out the visible sets; returns whether anything is still animating. */
	function buildFrame(now: number): boolean {
		clock = now;
		const W = nav.width;
		const H = nav.height;
		const cam = nav.camera();
		lastCamera = cam;
		const s = nav.scale;
		const t = reducedMotion ? 1 : sat((now - enteredAt) / ENTRANCE_MS);
		const ex = (W / 2 / s) * 1.2 + PITCH_X;
		const ey = (H / 2 / s) * 1.2 + PITCH_Y;
		const gx0 = Math.floor((nav.x - ex) / PITCH_X);
		const gx1 = Math.ceil((nav.x + ex) / PITCH_X);
		const gy0 = Math.floor((nav.y - ey) / PITCH_Y);
		const gy1 = Math.ceil((nav.y + ey) / PITCH_Y);
		const fade = 1 - dim * 0.8;
		if (t >= 1) leaving = null;

		// Focus progress: 0 on the wall, 1 at centre stage.
		let k = 0;
		if (focus) {
			if (focus.dir === 'in') k = easeOutQuart(sat((now - focus.at) / FOCUS_IN_MS));
			else {
				k = 1 - easeOutQuart(sat((now - focus.at) / FOCUS_OUT_MS));
				if (k <= 0) focus = null;
			}
		}

		let n = 0;
		const place = (from: Layout, mode: 'enter' | 'leave') => {
			const halfCols = Math.floor(from.cols / 2);
			const halfRows = Math.floor(from.rows / 2);
			for (let gy = gy0; gy <= gy1 && n < MAX_CARDS; gy++)
				for (let gx = gx0; gx <= gx1 && n < MAX_CARDS; gx++) {
					const slot = slotAt(from, gx, gy);
					if (!slot) continue;
					// Hand-stacked: each set sits a little off and a little askew, the same way every time.
					const cell = cellWidth(gx, gy);
					let dx = (gx * PITCH_X + cell.shift - nav.x) * s;
					let dy = (gy * PITCH_Y - nav.y) * s;
					if (Math.abs(dx) > cam.radius * 1.3 || Math.abs(dy) > cam.radius * 1.1) continue;
					let ox = 0;
					let oy = 0;
					let oz = 0;
					let opacity = 1;
					let scale = 1;
					if (mode === 'leave') {
						// The Space's departure: pushed outward, sunk, shrunk, faded by 72% of the way.
						const e = smootherstep(t);
						const ang = Math.hypot(dx, dy) > 1 ? Math.atan2(dy, dx) : cellHash(gx, gy, 3) * Math.PI * 2;
						const dist = Math.hypot(W, H) * 0.24 * e;
						ox = Math.cos(ang) * dist;
						oy = -Math.sin(ang) * dist;
						oz = -120 * e;
						opacity = 1 - smootherstep(sat(t / 0.72));
						scale = 1 - 0.16 * e;
						if (opacity <= 0.01) continue;
					} else if (t < 1) {
						const home =
							gx >= -halfCols && gx < from.cols - halfCols && gy >= -halfRows && gy < from.rows - halfRows;
						if (home) {
							const o = entrance(slot.item.id, slot.rank, t, W, H);
							ox = o.x;
							oy = o.y;
							oz = o.z;
							opacity = o.opacity;
							scale = o.scale;
						} else opacity = smootherstep(t);
					}
					dx += ox;
					dy -= oy;
					const sp = sphereAt(dx, dy, cam.radius);
					const tiltA = (cellHash(gx, gy, 2) - 0.5) * 0.026;
					const d = cardAt(n++);
					const c = d.card;
					c.x = sp.position[0];
					c.y = sp.position[1];
					c.z = sp.position[2] + oz;
					const look = lookOf(slot.item);
					c.w = cell.w * s * scale;
					c.h = CARD_H * s * scale;
					c.q = quatMul(sp.q, [0, 0, Math.sin(tiltA / 2), Math.cos(tiltA / 2)]);
					c.opacity = opacity * fade;
					c.hover = mode === 'enter' && hoverId === slot.item.id ? 1 : 0;
					c.sphereRadius = 0;
					// A narrow cabinet has no room for a side panel: it is a console, tube in the middle.
					c.style = cell.w < CARD_W - 24 ? 1 : look.style;
					c.material = look.material;
					c.seed = look.seed;
					c.dispersion = slot.item.type === 'audio' ? 0.12 : 1;
					d.slot = slot;
					d.dist = Math.hypot(dx, dy);
					d.leaving = mode === 'leave';
					d.gx = gx;
					d.gy = gy;
					// The clicked set: from its place on the wall to centre stage, flat and facing the viewer.
					if (
						focus &&
						mode === 'enter' &&
						gx === focus.gx &&
						gy === focus.gy &&
						slot.item.id === focus.id &&
						k > 0
					) {
						const P = cam.perspective;
						const zF = P * 0.18;
						const grow = (P - zF) / P;
						const targetW = Math.min(W * 0.62, H * 0.62 * (CARD_W / CARD_H)) * grow;
						c.x += (0 - c.x) * k;
						c.y += (0 - c.y) * k;
						c.z += (zF - c.z) * k;
						c.w += (targetW - c.w) * k;
						c.h += ((targetW * CARD_H) / CARD_W - c.h) * k;
						c.q = slerp(c.q as Quat, [0, 0, 0, 1], k);
						c.sphereRadius = k > 0.02 ? 1 / ((1 - k) / cam.radius + k * 1e-6) : 0;
						c.opacity = opacity;
						c.hover = 0;
					}
				}
		};
		if (leaving && t < 1) place(leaving, 'leave');
		place(layout, 'enter');
		shownLayout = layout;
		drawnCount = n;

		// Pictures and films, nearest the centre first.
		order.length = n;
		for (let i = 0; i < n; i++) order[i] = pool[i]!;
		order.sort((a, b) => a.dist - b.dist);
		const reach = Math.hypot(W, H) * 0.62;
		const wanted: Item[] = [];
		const seen = new Set<string>();
		for (const d of order) {
			if (d.dist > reach + d.card.w) break;
			if (!seen.has(d.slot.item.id)) {
				seen.add(d.slot.item.id);
				wanted.push(d.slot.item);
			}
		}
		if (media) {
			media.liveLimit = paused ? 0 : LIVE_LIMIT;
			if (media.frame(wanted, now - lastMoveAt > 180)) dirty = true;
			for (const d of order) {
				d.card.layer = media.layerOf(d.slot.item);
				d.card.live = media.isLive(d.slot.item) ? 1 : 0;
			}
		}
		// Back to front.
		order.sort((a, b) => a.card.z - b.card.z);
		cards.length = n;
		for (let i = 0; i < n; i++) cards[i] = order[i]!.card;
		return t < 1 || (focus !== null && (focus.dir === 'out' || !focus.opened));
	}

	/** The set under a screen point, front first; corners are projected only when asked. */
	function pick(px: number, py: number): Drawn | null {
		const W = nav.width;
		const H = nav.height;
		for (let i = drawnCount - 1; i >= 0; i--) {
			const d = order[i];
			if (!d || d.leaving) continue;
			const c = d.card;
			const m = quatToMat3(c.q as Quat);
			let inside = true;
			let prev: [number, number] | null = null;
			let first: [number, number] | null = null;
			const corners = [
				[-c.w / 2, -c.h / 2],
				[c.w / 2, -c.h / 2],
				[c.w / 2, c.h / 2],
				[-c.w / 2, c.h / 2],
			] as const;
			for (const [lx, ly] of corners) {
				const r = mulMat3Vec(m, [lx, ly, 0]);
				const pp = projectPoint([c.x + r[0], c.y + r[1], c.z + r[2]], lastCamera, W, H);
				const cur: [number, number] = [pp.x, pp.y];
				if (prev && (cur[0] - prev[0]) * (py - prev[1]) - (cur[1] - prev[1]) * (px - prev[0]) < 0) {
					inside = false;
					break;
				}
				first ??= cur;
				prev = cur;
			}
			if (
				inside &&
				prev &&
				first &&
				(first[0] - prev[0]) * (py - prev[1]) - (first[1] - prev[1]) * (px - prev[0]) >= 0
			)
				return d;
		}
		return null;
	}

	function setHover(next: typeof hover) {
		const id = next?.item.id ?? null;
		if (id !== hoverId) dirty = true;
		hoverId = id;
		hover = next;
	}

	/** Open the viewer when the set reaches centre stage; send it back when the viewer closes. */
	function advanceFocus(now: number) {
		if (focus && focus.dir === 'in' && !focus.opened && (reducedMotion || now - focus.at >= FOCUS_IN_MS)) {
			focus.opened = true;
			onopen(focus.slot.item, focus.slot.score, focus.slot.rank);
		}
		if (wasPaused && !paused && focus && focus.dir === 'in') {
			focus.dir = 'out';
			focus.at = now;
			dirty = true;
		}
		wasPaused = paused;
	}

	// ── pointer ──
	let down: { x: number; y: number; moved: boolean } | null = null;
	let lastMove = { x: 0, y: 0, t: 0, vx: 0, vy: 0 };
	const pointers = new Map<number, { x: number; y: number }>();
	let pinch: { dist: number } | null = null;

	function local(e: PointerEvent | WheelEvent) {
		const r = host!.getBoundingClientRect();
		return { x: e.clientX - r.left, y: e.clientY - r.top };
	}

	function onpointerdown(e: PointerEvent) {
		if (paused) return;
		host?.setPointerCapture(e.pointerId);
		const p = local(e);
		pointers.set(e.pointerId, p);
		if (pointers.size === 2) {
			const [a, b] = [...pointers.values()] as [{ x: number; y: number }, { x: number; y: number }];
			pinch = { dist: Math.hypot(a.x - b.x, a.y - b.y) };
			down = null;
			return;
		}
		nav.stop();
		down = { x: p.x, y: p.y, moved: false };
		lastMove = { x: p.x, y: p.y, t: performance.now(), vx: 0, vy: 0 };
	}

	function onpointermove(e: PointerEvent) {
		const p = local(e);
		if (pointers.has(e.pointerId)) pointers.set(e.pointerId, p);
		if (pinch && pointers.size === 2) {
			const [a, b] = [...pointers.values()] as [{ x: number; y: number }, { x: number; y: number }];
			const dist = Math.hypot(a.x - b.x, a.y - b.y);
			nav.zoomAt(dist / pinch.dist, (a.x + b.x) / 2, (a.y + b.y) / 2);
			pinch.dist = dist;
			return;
		}
		nav.pointAt(p.x, p.y);
		if (down) {
			const dx = p.x - lastMove.x;
			const dy = p.y - lastMove.y;
			if (!down.moved && Math.hypot(p.x - down.x, p.y - down.y) > 5) {
				down.moved = true;
				dragging = true;
				setHover(null);
			}
			if (down.moved) {
				nav.panBy(dx, dy);
				const now = performance.now();
				const dt = Math.max(1, now - lastMove.t);
				lastMove = { x: p.x, y: p.y, t: now, vx: (dx / dt) * 16.67, vy: (dy / dt) * 16.67 };
			}
			return;
		}
		if (paused) return;
		const hit = pick(p.x, p.y);
		setHover(hit ? { item: hit.slot.item, score: hit.slot.score, x: p.x, y: p.y } : null);
	}

	function onpointerup(e: PointerEvent) {
		pointers.delete(e.pointerId);
		if (pointers.size < 2) pinch = null;
		const d = down;
		down = null;
		dragging = false;
		if (!d) return;
		if (!d.moved) {
			const p = local(e);
			const hit = pick(p.x, p.y);
			if (hit && !focus) {
				focus = {
					gx: hit.gx,
					gy: hit.gy,
					id: hit.slot.item.id,
					dir: 'in',
					at: clock,
					opened: false,
					slot: hit.slot,
				};
				setHover(null);
				dirty = true;
			}
			return;
		}
		// A fling, unless the pointer rested before it let go.
		if (performance.now() - lastMove.t < 100) nav.fling(lastMove.vx, lastMove.vy);
	}

	function onwheel(e: WheelEvent) {
		if (paused) return;
		e.preventDefault();
		const p = local(e);
		const pan = !e.ctrlKey && (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY) * 0.3);
		if (pan) nav.panBy(-e.deltaX - (e.shiftKey ? e.deltaY : 0), e.shiftKey ? 0 : -e.deltaY);
		else nav.zoomAt(Math.exp(-e.deltaY * (e.ctrlKey ? 0.012 : 0.0015)), p.x, p.y);
	}

	/** Keyboard: +/- zoom, 0 frames the hits again, arrows move. */
	export function key(e: KeyboardEvent): boolean {
		const k = e.key;
		if (k === '+' || k === '=') nav.zoomAt(1.2, nav.width / 2, nav.height / 2);
		else if (k === '-') nav.zoomAt(1 / 1.2, nav.width / 2, nav.height / 2);
		else if (k === '0') frameResults(frameCount ?? 9);
		else if (k === 'ArrowLeft') nav.panBy(220, 0);
		else if (k === 'ArrowRight') nav.panBy(-220, 0);
		else if (k === 'ArrowUp') nav.panBy(0, 180);
		else if (k === 'ArrowDown') nav.panBy(0, -180);
		else return false;
		return true;
	}

	/** The renderer lives as long as the canvas: set up on attach, torn down on detach. */
	const wall: Attachment<HTMLCanvasElement> = (canvas) => {
		let raf = 0;
		let alive = true;
		let renderer: FieldRenderer | null = null;
		let ro: ResizeObserver | null = null;
		// Resolution governor: the device pixel ratio (capped at 1.5) times a scale that follows the frame time.
		const maxScale = Math.min(globalThis.devicePixelRatio || 1, 1.5);
		let scale = maxScale;
		let ema = 16.7;
		let slowFrames = 0;
		let fastFrames = 0;
		let drops = 0;
		let raiseAfter = 0;
		let lastDraw = 0;
		let lastNow = 0;

		const fit = () => {
			if (!renderer || !host) return;
			const rect = host.getBoundingClientRect();
			nav.resize(rect.width, rect.height);
			renderer.resize(rect.width * scale, rect.height * scale);
			dirty = true;
		};

		(async () => {
			if (!navigator.gpu) throw new Error('This browser has no WebGPU. Try a recent Chrome or Edge.');
			const res = await fetch('/data/studio.hdr');
			if (!res.ok) throw new Error('The studio lighting could not be loaded.');
			const hdr = decodeRGBE(await res.arrayBuffer());
			// Some drivers answer the first adapter request after start-up with nothing; ask once before TypeGPU does.
			await navigator.gpu.requestAdapter();
			const r = await createFieldRenderer(canvas, hdr);
			if (!alive) {
				r.destroy();
				return;
			}
			renderer = r;
			media = new CardMedia((layer, source) => r.upload(layer, source));
			ro = new ResizeObserver(fit);
			ro.observe(host!);
			fit();

			// Dev only: a demo recorder drives the wall on its own clock, one frame per call (see e2e/cli/demo.js).
			let demo = false;
			if (import.meta.env.DEV) {
				(globalThis as { __demo?: unknown }).__demo = {
					nav,
					/** The screen centre of the set nearest the middle of the view, for aiming a click. */
					nearest() {
						let best: { x: number; y: number; d: number } | null = null;
						for (let i = 0; i < drawnCount; i++) {
							const d = order[i];
							if (!d || d.leaving) continue;
							const pp = projectPoint([d.card.x, d.card.y, d.card.z], lastCamera, nav.width, nav.height);
							const dist = Math.hypot(pp.x - nav.width / 2, pp.y - nav.height / 2);
							if (!best || dist < best.d) best = { x: pp.x, y: pp.y, d: dist };
						}
						return best;
					},
					/** Returns the clock to continue from, so animations in flight keep their timing. */
					async start() {
						demo = true;
						media!.manualClock = true;
						return performance.now();
					},
					async frame(now: number) {
						if (version !== seenVersion) {
							seenVersion = version;
							leaving = shownLayout;
							enteredAt = now;
							frameResults(frameCount ?? 9);
						}
						advanceFocus(now);
						nav.step(now, reducedMotion);
						dim += ((paused ? 1 : 0) - dim) * 0.18;
						buildFrame(now);
						await media!.seekTo(now / 1000);
						buildFrame(now);
						r.render(cards, drawnCount, nav.camera(), nav.width, nav.height, now / 1000);
						const png = canvas.toDataURL('image/jpeg', 0.9);
						let img = document.getElementById('__demoimg') as HTMLImageElement | null;
						if (!img) {
							img = document.createElement('img');
							img.id = '__demoimg';
							img.style.cssText =
								'position:absolute;inset:0;width:100%;height:100%;z-index:0;pointer-events:none';
							host!.prepend(img);
							canvas.style.visibility = 'hidden';
						}
						img.src = png;
						await img.decode();
						return drawnCount;
					},
				};
			}

			const loop = (now: number) => {
				if (!alive) return;
				raf = requestAnimationFrame(loop);
				if (demo) return;
				if (version !== seenVersion) {
					seenVersion = version;
					leaving = shownLayout;
					enteredAt = now;
					frameResults(frameCount ?? 9);
					dirty = true;
				}
				advanceFocus(now);
				const moving = nav.step(now, reducedMotion);
				if (moving) lastMoveAt = now;
				const dimTarget = paused ? 1 : 0;
				const dimming = Math.abs(dim - dimTarget) > 0.002;
				dim += (dimTarget - dim) * 0.18;
				const busy =
					moving ||
					dimming ||
					now - enteredAt < ENTRANCE_MS ||
					(focus !== null && (focus.dir === 'out' || !focus.opened));
				// With films playing the wall redraws at their rate (the preview clips run at 12 frames a second).
				const cadence = media?.anyLive ? 1000 / 15 : IDLE_MS;
				if (!busy && !dirty && now - lastDraw < cadence) {
					lastNow = now;
					return;
				}
				dirty = false;
				buildFrame(now);
				r.render(cards, drawnCount, nav.camera(), nav.width, nav.height, now / 1000);
				// Governor: only consecutive frames say anything about the frame time.
				const dt = now - lastNow;
				lastNow = now;
				lastDraw = now;
				if (busy && dt > 0 && dt < 100) {
					ema = ema * 0.9 + dt * 0.1;
					if (ema > 19.5) slowFrames++;
					else slowFrames = 0;
					if (ema < 15) fastFrames++;
					else fastFrames = 0;
					// A slow GPU gets a smaller picture quickly: a few slow frames in a row are enough.
					if (slowFrames > 8 && scale > 0.5) {
						scale = Math.max(0.5, scale * 0.8);
						slowFrames = 0;
						// Changing the size redraws the whole wall, which reads as a flicker of every set at once: after
						// stepping down, stay there for a good while, and after a second step down stay for good.
						drops++;
						raiseAfter = drops > 1 ? Infinity : now + 45_000;
						fit();
					} else if (fastFrames > 600 && scale < maxScale && now > raiseAfter) {
						scale = Math.min(maxScale, scale * 1.1);
						fastFrames = 0;
						raiseAfter = now + 20_000;
						fit();
					}
				}
				if (showStats && now - statsAt > 250) {
					statsAt = now;
					stats = `${Math.round(1000 / Math.max(1, ema))} fps moving · ${ema.toFixed(1)} ms · scale ${scale.toFixed(2)} of ${maxScale.toFixed(2)} · ${drawnCount} sets · ${media?.playing ?? 0} playing`;
				}
				if (import.meta.env.DEV) {
					// e2e: read the canvas back in the same task as the draw (screenshots cannot see WebGPU canvases).
					const g = globalThis as { __snap?: boolean; __png?: string; __field?: unknown };
					g.__field = { cards: drawnCount, scale, ema, nav: { x: nav.x, y: nav.y, zoom: nav.zoom } };
					if (g.__snap) {
						g.__png = canvas.toDataURL('image/png');
						g.__snap = false;
					}
				}
			};
			raf = requestAnimationFrame(loop);
		})().catch((e: unknown) => (failure = e instanceof Error ? e.message : String(e)));

		return () => {
			alive = false;
			cancelAnimationFrame(raf);
			ro?.disconnect();
			media?.destroy();
			media = null;
			renderer?.destroy();
		};
	};

	const hoverKind = (item: Item) =>
		item.type === 'video' ? 'Film' : item.type === 'audio' ? 'Sound' : 'Still';
</script>

<div
	bind:this={host}
	class={['field', dragging && 'dragging', hover && 'pointing']}
	role="application"
	aria-label="A wall of television sets. Drag to move, scroll to zoom, click a set to open it."
	{onpointerdown}
	{onpointermove}
	{onpointerup}
	onpointercancel={onpointerup}
	onpointerleave={() => {
		setHover(null);
		nav.orbitTarget = { pitch: 0, yaw: 0 };
	}}
	{onwheel}
>
	<canvas {@attach wall}></canvas>
	{#if showStats}<div class="stats mono">{stats}</div>{/if}
	{#if failure}
		<div class="failure"><p>{failure}</p></div>
	{/if}
	{#if hover && !paused}
		<div class="label" style:left="{hover.x}px" style:top="{hover.y}px">
			<span class="kind mono">{hoverKind(hover.item)}</span>
			{#if hover.score != null}<span class="score mono">{hover.score.toFixed(3)}</span>{/if}
			<span class="title">{hover.item.title}</span>
		</div>
	{/if}
</div>

<style>
	.stats {
		position: absolute;
		left: 12px;
		bottom: 12px;
		z-index: 5;
		padding: 4px 8px;
		border-radius: 6px;
		background: #000a;
		color: #8dffb4;
		font-size: 11px;
		pointer-events: none;
	}
	.field {
		position: absolute;
		inset: 0;
		touch-action: none;
		user-select: none;
		cursor: grab;
		/* The room behind the stack: dark, with a warm floor light. */
		background:
			radial-gradient(70% 55% at 50% 100%, #2a1a0d55, transparent 70%),
			radial-gradient(90% 70% at 50% 45%, #15100b, #070605 75%);
	}
	.field.pointing {
		cursor: pointer;
	}
	.field.dragging {
		cursor: grabbing;
	}
	canvas {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		display: block;
	}
	.label {
		position: absolute;
		z-index: 5;
		transform: translate(14px, 16px);
		max-width: 320px;
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 4px 8px;
		padding: 7px 10px;
		border-radius: 8px;
		background: #120f0bee;
		border: 1px solid var(--line);
		box-shadow: 0 8px 24px #0009;
		pointer-events: none;
		font-size: 12px;
	}
	.kind {
		color: var(--phosphor);
		font-size: 10px;
		letter-spacing: 0.12em;
		text-transform: uppercase;
	}
	.score {
		color: var(--muted);
		font-size: 11px;
	}
	.title {
		flex-basis: 100%;
		color: var(--ink);
		line-height: 1.35;
		display: -webkit-box;
		-webkit-line-clamp: 2;
		line-clamp: 2;
		-webkit-box-orient: vertical;
		overflow: hidden;
	}
	.failure {
		position: absolute;
		inset: 0;
		display: grid;
		place-items: center;
		color: var(--danger);
		padding: 24px;
		text-align: center;
	}
</style>
