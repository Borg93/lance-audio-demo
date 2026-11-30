/**
 * The items of the collection and the messages between the page and the search worker.
 *
 * Mirrors the Space's worker protocol (initialize / embed / search / cancel, one id per request), with the item
 * fields the Space builds from its three manifests (images, audio, video), plus what an archive recording adds: a
 * sidecar with its transcript and speaker turns.
 */

export type Modality = 'image' | 'audio' | 'video';

interface ItemBase {
	id: string;
	type: Modality;
	title: string;
	description?: string | undefined;
	topic?: string | undefined;
	/** Width over height of the media itself; cards are all the same size and crop to it. */
	aspectRatio: number;
	/** Where the item comes from (a page to credit), when known. */
	source?: string | undefined;
	color?: string | undefined;
}

export interface ImageItem extends ItemBase {
	type: 'image';
	thumbnail: string;
	src: string;
}

export interface AudioItem extends ItemBase {
	type: 'audio';
	src: string;
	durationSeconds: number;
	duration: string;
	/** 256 peak values in [0, 1], drawn on the card's screen. */
	waveform?: number[] | undefined;
	playbackEndSeconds?: number | undefined;
}

export interface VideoItem extends ItemBase {
	type: 'video';
	src: string;
	poster: string;
	durationSeconds: number;
	duration: string;
	/** A JSON sidecar with the transcript and the speaker turns (see `#lib/viewer/sidecar.ts`). */
	sidecar?: string | undefined;
	/**
	 * An archive moment (a stretch of a longer recording): `src` is the whole recording, `preview` a short muted
	 * clip of the moment for the card, and the viewer opens the recording at `startSeconds`.
	 */
	preview?: string | undefined;
	startSeconds?: number | undefined;
	endSeconds?: number | undefined;
}

export type Item = ImageItem | AudioItem | VideoItem;

export interface SearchHit {
	item: Item;
	/** Cosine similarity after the per-modality calibration, in [-1, 1]; hits under 0.65 are dropped. */
	score: number;
	/** The raw cosine similarity. */
	similarity: number;
}

/** What the user searches with. */
export type Query =
	| { type: 'text'; text: string }
	| { type: 'image'; image: Blob }
	| { type: 'audio'; audio: Float32Array }
	| { type: 'video'; video: { frames: VideoFrameData[]; duration: number } }
	/** An item already in the index: its stored embedding, no model run. */
	| { type: 'item'; itemId: string };

export interface VideoFrameData {
	data: Uint8ClampedArray;
	width: number;
	height: number;
	timestamp: number;
}

/** WebGPU on a real GPU; WASM where the only WebGPU adapter is a software fallback (or none). */
export type Backend = 'webgpu' | 'wasm';

export type WorkerPhase = 'idle' | 'loading' | 'ready' | 'error';

export interface WorkerState {
	phase: WorkerPhase;
	label: string;
	backend: Backend;
	progress?: number | undefined;
	count?: number | undefined;
}

export type WorkerRequest =
	| { type: 'initialize'; id: string; assetBase: string; ortBase?: string }
	| { type: 'embed'; id: string; input: Query }
	| { type: 'search'; id: string; values: Float32Array; limit?: number; excludedIds?: string[] }
	| { type: 'cancel'; id: string; targetId: string };

export type WorkerResponse =
	| { type: 'state'; state: WorkerState }
	| { type: 'result'; id: string; result: unknown }
	| { type: 'error'; id: string; error: { name: string; message: string } };

export interface InitializeResult {
	count: number;
	dimensions: number;
	backend: Backend;
}

export interface EmbedResult {
	values: Float32Array;
	elapsedMs: number;
}

export interface SearchResult {
	results: { id: string; score: number; similarity: number }[];
	elapsedMs: number;
}
