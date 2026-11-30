/**
 * What plays on each screen: the pictures in the renderer's layers, and the short loops of the films nearest the
 * middle of the view.
 *
 * Every picture is cropped to 4:3 into a layer (images: the 640 px thumbnail; films: the poster; sounds: an
 * oscilloscope trace of their waveform). Layers are handed out least-recently-used and loads run a few at a time,
 * nearest first. As in the Space, only a handful of films play at once, muted: here each repeats a short window from
 * 40% into the film, and its frames are copied into its layer as they are presented.
 */
import type { AudioItem, Item, VideoItem } from '#lib/search/types.ts';
import { LAYER_H, LAYER_W, LAYERS } from './renderer.ts';

export const LIVE_LIMIT = 8;
export const LOOP_SECONDS = 3.5;
const LOOP_FROM = 0.4;
const MAX_LOADS = 10;
/** The archive's preview clips are cut at 12 frames a second; copying frames faster only costs time. */
const LIVE_FPS = 12;

/**
 * A request budget. Hugging Face allows an address 3,000 file requests in five minutes (10 a second), and everyone
 * behind one office address shares that; past it every picture, clip and film answers 429 for minutes. The wall
 * asks for at most REQUESTS_PER_SECOND on average, with a burst for the first screenful, and leaves room for the
 * recording that plays in the viewer.
 */
const REQUESTS_PER_SECOND = 6;
const REQUEST_BURST = 90;
/** A picture that could not be fetched is asked for again after this long (it may have been rate limited). */
const RETRY_MS = 30_000;

type Upload = (
	layer: number,
	source: OffscreenCanvas | ImageBitmap | HTMLVideoElement,
	origin?: readonly [number, number],
) => void;

interface Entry {
	layer: number;
	state: 'loading' | 'ready' | 'failed';
	lastUsed: number;
}

interface Live {
	video: HTMLVideoElement;
	from: number;
	lastFrameAt: number;
	ready: boolean;
}

export class CardMedia {
	#upload: Upload;
	#entries = new Map<string, Entry>();
	#byLayer = new Map<number, string>();
	#queue: { item: Item; priority: number }[] = [];
	#queued = new Set<string>();
	#uploaded = false;
	#loading = 0;
	#live = new Map<string, Live>();
	/** Films whose clip could not be played: not tried again (a retry on every frame stalls the wall). */
	#deadLive = new Set<string>();
	#stage = new OffscreenCanvas(LAYER_W, LAYER_H);
	#ctx = this.#stage.getContext('2d')!;
	#tick = 0;
	#tokens = REQUEST_BURST;
	#tokensAt = performance.now();
	#waiting: ReturnType<typeof setTimeout> | undefined;

	/** Take one request from the budget; false when it is spent for the moment. */
	#spend(): boolean {
		const now = performance.now();
		this.#tokens = Math.min(REQUEST_BURST, this.#tokens + ((now - this.#tokensAt) / 1000) * REQUESTS_PER_SECOND);
		this.#tokensAt = now;
		if (this.#tokens < 1) return false;
		this.#tokens -= 1;
		return true;
	}
	/**
	 * Demo recording (dev only): films do not play on their own; `seekTo` puts each at the recording's clock before a
	 * frame is drawn, so a slow renderer still records them at true speed.
	 */
	manualClock = false;
	/** How many films may play at once; 0 while the viewer is open. */
	liveLimit = LIVE_LIMIT;
	/** Called when a picture lands, so the field redraws. */
	onchange: () => void = () => {};

	constructor(upload: Upload) {
		this.#upload = upload;
	}

	/** The layer showing this item, or 0 (snow) while its picture is on its way. */
	layerOf(item: Item): number {
		const e = this.#entries.get(item.id);
		if (!e) return 0;
		e.lastUsed = this.#tick;
		return e.state === 'ready' ? e.layer : 0;
	}

	isLive(item: Item): boolean {
		return this.#live.get(item.id)?.ready ?? false;
	}

	/**
	 * Called once per frame with the items on screen, nearest the centre first: queues what is missing and decides
	 * which films play.
	 */
	frame(visible: readonly Item[], settled = true): boolean {
		this.#tick++;
		let added = false;
		for (const [i, item] of visible.entries()) {
			const e = this.#entries.get(item.id);
			if (e) e.lastUsed = this.#tick;
			else if (!this.#queued.has(item.id)) {
				this.#queue.push({ item, priority: i });
				this.#queued.add(item.id);
				added = true;
			}
		}
		if (added) this.#queue.sort((a, b) => a.priority - b.priority);
		this.#pump();
		// While the view is moving the nearest films change every frame; starting and stopping their players then is
		// what makes dragging stutter. Films already playing carry on, and the set is chosen again once the view rests.
		if (settled || this.liveLimit === 0)
			this.#reconcileLive(visible.filter((x): x is VideoItem => x.type === 'video').slice(0, this.liveLimit));
		this.#pumpLive();
		const uploaded = this.#uploaded;
		this.#uploaded = false;
		return uploaded;
	}

	/** Whether a film is playing, so the wall keeps drawing at the films' rate. */
	get anyLive(): boolean {
		for (const l of this.#live.values()) if (l.ready) return true;
		return false;
	}

	#takeLayer(id: string): number {
		const used = this.#byLayer.size;
		let layer = -1;
		if (used < LAYERS - 1) {
			for (let l = 1; l < LAYERS; l++)
				if (!this.#byLayer.has(l)) {
					layer = l;
					break;
				}
		} else {
			// Least recently used picture that is not playing.
			let oldest = Infinity;
			for (const [l, owner] of this.#byLayer) {
				const e = this.#entries.get(owner);
				if (e && e.lastUsed < oldest && !this.#live.has(owner)) {
					oldest = e.lastUsed;
					layer = l;
				}
			}
			const owner = this.#byLayer.get(layer);
			if (owner) this.#entries.delete(owner);
		}
		this.#byLayer.set(layer, id);
		return layer;
	}

	#pump() {
		while (this.#loading < MAX_LOADS && this.#queue.length) {
			if (!this.#spend()) {
				// Out of budget: look again shortly, even if the wall is standing still.
				this.#waiting ??= setTimeout(() => {
					this.#waiting = undefined;
					this.#pump();
				}, 250);
				return;
			}
			const { item } = this.#queue.shift()!;
			this.#queued.delete(item.id);
			if (this.#entries.has(item.id)) continue;
			const entry: Entry = { layer: this.#takeLayer(item.id), state: 'loading', lastUsed: this.#tick };
			this.#entries.set(item.id, entry);
			this.#loading++;
			this.#load(item)
				.then((source) => {
					if (this.#entries.get(item.id) !== entry) {
						if (source instanceof ImageBitmap) source.close();
						return;
					}
					if (source instanceof ImageBitmap && source.width === LAYER_W && source.height === LAYER_H) {
						// Already the layer's size (cropped and scaled off the main thread): straight to the GPU.
						this.#upload(entry.layer, source);
						source.close();
					} else {
						this.#draw(source);
						this.#upload(entry.layer, this.#stage);
					}
					entry.state = 'ready';
					this.#uploaded = true;
					this.onchange();
				})
				.catch(() => {
					entry.state = 'failed';
					// Let it be asked for again later: give the layer back and forget the attempt.
					setTimeout(() => {
						if (this.#entries.get(item.id) !== entry) return;
						this.#entries.delete(item.id);
						if (this.#byLayer.get(entry.layer) === item.id) this.#byLayer.delete(entry.layer);
					}, RETRY_MS);
				})
				.finally(() => {
					this.#loading--;
					this.#pump();
				});
		}
	}

	async #load(item: Item): Promise<CanvasImageSource & { width: number; height: number }> {
		if (item.type === 'audio') return paintScope(item);
		const url = item.type === 'image' ? item.thumbnail : item.poster;
		const res = await fetch(url, { mode: 'cors', referrerPolicy: 'no-referrer' });
		if (!res.ok) throw new Error(`picture ${res.status}`);
		// Decode, crop to 4:3 and scale to the layer's size off the main thread, so a picture landing costs the wall
		// one small GPU copy instead of a canvas draw.
		const full = await createImageBitmap(await res.blob());
		const target = LAYER_W / LAYER_H;
		let cw = full.width;
		let ch = full.height;
		if (cw / ch > target) cw = Math.round(ch * target);
		else ch = Math.round(cw / target);
		try {
			return await createImageBitmap(
				full,
				Math.floor((full.width - cw) / 2),
				Math.floor((full.height - ch) / 2),
				cw,
				ch,
				{ resizeWidth: LAYER_W, resizeHeight: LAYER_H, resizeQuality: 'medium' },
			);
		} finally {
			full.close();
		}
	}

	/** Copy a playing film's current frame into its layer. */
	#uploadFrame(layer: number, v: HTMLVideoElement) {
		// A clip as wide as a layer (the archive's previews are) is copied straight from the video, its middle rows
		// only; any other size goes through the staging canvas to be cropped and scaled.
		if (v.videoWidth === LAYER_W && v.videoHeight >= LAYER_H) {
			this.#upload(layer, v, [0, Math.floor((v.videoHeight - LAYER_H) / 2)]);
		} else {
			this.#draw(v, v.videoWidth, v.videoHeight);
			this.#upload(layer, this.#stage);
		}
	}

	/** Crop to fill 4:3, centre kept, into the staging canvas. */
	#draw(source: CanvasImageSource, sw?: number, sh?: number) {
		const w = sw ?? (source as { width: number }).width;
		const h = sh ?? (source as { height: number }).height;
		const target = LAYER_W / LAYER_H;
		let cw = w;
		let ch = h;
		if (w / h > target) cw = h * target;
		else ch = w / target;
		this.#ctx.drawImage(source, (w - cw) / 2, (h - ch) / 2, cw, ch, 0, 0, LAYER_W, LAYER_H);
	}

	#reconcileLive(wanted: VideoItem[]) {
		const keep = new Set(wanted.map((v) => v.id));
		for (const [id, live] of this.#live)
			if (!keep.has(id)) {
				live.video.pause();
				live.video.removeAttribute('src');
				live.video.load();
				this.#live.delete(id);
			}
		for (const item of wanted) {
			if (this.#live.has(item.id) || this.#deadLive.has(item.id)) continue;
			if (this.#entries.get(item.id)?.state !== 'ready') continue;
			if (!this.#spend()) break;
			if (this.#entries.get(item.id)?.state !== 'ready') continue;
			const video = document.createElement('video');
			video.muted = true;
			video.playsInline = true;
			video.crossOrigin = 'anonymous';
			video.preload = 'auto';
			const live: Live = { video, from: 0, lastFrameAt: 0, ready: false };
			video.addEventListener(
				'loadedmetadata',
				() => {
					const d = Number.isFinite(video.duration) ? video.duration : 0;
					// An archive moment has its own short clip: play that from its start.
					live.from = item.preview ? 0 : Math.max(0, Math.min(d * LOOP_FROM, d - LOOP_SECONDS - 0.05));
					video.currentTime = live.from;
					if (this.manualClock) video.addEventListener('seeked', () => (live.ready = true), { once: true });
					else video.play().catch(() => undefined);
				},
				{ once: true },
			);
			video.addEventListener('playing', () => (live.ready = true));
			video.addEventListener(
				'error',
				() => {
					this.#deadLive.add(item.id);
					this.#live.delete(item.id);
				},
				{ once: true },
			);
			video.src = item.preview ?? item.src;
			this.#live.set(item.id, live);
		}
	}

	/** Copy the playing films' current frames into their layers, at most LIVE_FPS times a second; keep them looping. */
	#pumpLive() {
		if (this.manualClock) return;
		const now = performance.now();
		for (const [id, live] of this.#live) {
			const v = live.video;
			if (!live.ready || v.readyState < 2) continue;
			const end = Math.min(live.from + LOOP_SECONDS, (v.duration || Infinity) - 0.05);
			if (v.currentTime >= end || v.ended) {
				v.currentTime = live.from;
				if (v.paused) v.play().catch(() => undefined);
			}
			if (now - live.lastFrameAt < 1000 / LIVE_FPS) continue;
			const e = this.#entries.get(id);
			if (!e || e.state !== 'ready' || !v.videoWidth) continue;
			live.lastFrameAt = now;
			this.#uploadFrame(e.layer, v);
			this.#uploaded = true;
		}
	}

	/** Demo recording: put every film at `seconds` into its loop, wait for the frames, and upload them. */
	async seekTo(seconds: number): Promise<void> {
		const waits: Promise<void>[] = [];
		for (const [id, live] of this.#live) {
			const v = live.video;
			if (!live.ready || !v.videoWidth) continue;
			const span = Math.max(0.1, Math.min(LOOP_SECONDS, (v.duration || LOOP_SECONDS) - live.from - 0.05));
			const target = live.from + (seconds % span);
			waits.push(
				new Promise<void>((resolve) => {
					const done = () => {
						clearTimeout(timer);
						const e = this.#entries.get(id);
						if (e && e.state === 'ready') this.#uploadFrame(e.layer, v);
						resolve();
					};
					const timer = setTimeout(done, 3000);
					if (Math.abs(v.currentTime - target) < 0.004) done();
					else {
						v.addEventListener('seeked', done, { once: true });
						v.currentTime = target;
					}
				}),
			);
		}
		await Promise.all(waits);
	}

	get playing(): number {
		let n = 0;
		for (const l of this.#live.values()) if (l.ready) n++;
		return n;
	}

	destroy() {
		for (const live of this.#live.values()) {
			live.video.pause();
			live.video.removeAttribute('src');
			live.video.load();
		}
		this.#live.clear();
		clearTimeout(this.#waiting);
		this.#queue.length = 0;
		this.#queued.clear();
	}
}

/** A sound's card: its waveform as a green oscilloscope trace on a dark tube. */
function paintScope(item: AudioItem): OffscreenCanvas {
	const c = new OffscreenCanvas(LAYER_W, LAYER_H);
	const g = c.getContext('2d')!;
	const bg = g.createRadialGradient(LAYER_W / 2, LAYER_H / 2, 10, LAYER_W / 2, LAYER_H / 2, LAYER_W * 0.7);
	bg.addColorStop(0, '#0d1f17');
	bg.addColorStop(1, '#030806');
	g.fillStyle = bg;
	g.fillRect(0, 0, LAYER_W, LAYER_H);
	g.strokeStyle = '#1f4a35';
	g.lineWidth = 1;
	for (let x = 0; x <= LAYER_W; x += LAYER_W / 8) {
		g.beginPath();
		g.moveTo(x, 0);
		g.lineTo(x, LAYER_H);
		g.stroke();
	}
	for (let y = 0; y <= LAYER_H; y += LAYER_H / 6) {
		g.beginPath();
		g.moveTo(0, y);
		g.lineTo(LAYER_W, y);
		g.stroke();
	}
	const wave = item.waveform ?? [];
	const mid = LAYER_H / 2;
	const n = Math.max(1, wave.length);
	g.shadowColor = '#8dffb4';
	g.shadowBlur = 8;
	g.fillStyle = '#8dffb4cc';
	const bw = LAYER_W / n;
	for (let i = 0; i < n; i++) {
		const v = Math.max(0.02, wave[i] ?? 0) * LAYER_H * 0.38;
		g.fillRect(i * bw, mid - v, Math.max(1, bw * 0.7), v * 2);
	}
	return c;
}
