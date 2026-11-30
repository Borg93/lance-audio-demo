/// <reference lib="webworker" />
/**
 * The search worker: EmbeddingGemma 2 (ONNX, q4, WebGPU) embeds the query, and a cosine top-k over the precomputed
 * index finds the items. A port of the Space's worker, message for message.
 *
 * The collection's own embeddings are computed ahead of time and shipped as float16 files (N x 768); only the query
 * is embedded here. Requests run one at a time, a request can be cancelled, and every tensor is disposed after use.
 */
import {
	AutoModel,
	AutoProcessor,
	RawImage,
	RawVideo,
	RawVideoFrame,
	Tensor,
	env,
} from '@huggingface/transformers';
import { DIMENSIONS, loadCollection } from './collections';
import type {
	Backend,
	EmbedResult,
	InitializeResult,
	Item,
	Modality,
	Query,
	SearchResult,
	WorkerRequest,
	WorkerResponse,
	WorkerState,
} from './types';
import { decodeFloat16, normalize, normalizeRows, topK, topKLegs, truncate, type Leg } from './vectors';

export const MODEL_ID = 'onnx-community/embeddinggemma-2-ONNX';
/** The prompt EmbeddingGemma 2 expects in front of a search query. */
export const QUERY_PREFIX = 'task: search result | query: ';
const ORT_BUILD = 'ort-wasm-simd-threaded.asyncify';

const scope = self as unknown as DedicatedWorkerGlobalScope;
const post = (msg: WorkerResponse, transfer: Transferable[] = []) => scope.postMessage(msg, transfer);

// Media URLs are fetched without a referrer, as in the Space.
env.fetch = (url, init) => fetch(url, { ...init, referrerPolicy: 'no-referrer' });

type Processor = Awaited<ReturnType<typeof AutoProcessor.from_pretrained>>;
type Model = Awaited<ReturnType<typeof AutoModel.from_pretrained>>;

/** The precomputed index: enough for searching with a stored embedding, before the model is ready. */
interface Index {
	items: Item[];
	modalities: Modality[];
	embeddings: Float32Array;
	rowOf: Map<string, number>;
	/** An archive export: int8 vector sets over the same rows, instead of `embeddings`. */
	archive?: { dims: number; legs: Leg[]; floor: number } | undefined;
}

let assetBase = '';
let index: Promise<Index> | undefined;
let encoder: Promise<{ processor: Processor; model: Model }> | undefined;
let queue: Promise<unknown> = Promise.resolve();
let itemCount: number | undefined;
let backend: Backend = 'webgpu';
/** Set once the model has warmed up, so a later index message does not hide that it is ready. */
let modelReady = false;

/** WebGPU when the browser has a hardware adapter; a software fallback (SwiftShader) is slower than WASM. */
async function pickBackend(): Promise<Backend> {
	const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
	if (!gpu) return 'wasm';
	const adapter =
		(await gpu.requestAdapter({ powerPreference: 'high-performance' })) ?? (await gpu.requestAdapter());
	return adapter && !adapter.info.isFallbackAdapter ? 'webgpu' : 'wasm';
}

interface Job {
	id: string;
	cancelled: boolean;
	complete: boolean;
}
const jobs = new Map<string, Job>();

function configure(base: string, ortBase: string) {
	if (assetBase && assetBase !== base) throw new Error('Search assets are already configured.');
	assetBase = base;
	const wasm = env.backends.onnx.wasm;
	if (!wasm) throw new Error('The local ONNX runtime is unavailable.');
	wasm.numThreads = 1;
	// The runtime is served from this site, the build that matches the installed onnxruntime-web.
	wasm.wasmPaths = { mjs: `${ortBase}${ORT_BUILD}.mjs`, wasm: `${ortBase}${ORT_BUILD}.wasm` };
}

function state(phase: WorkerState['phase'], label: string, progress?: number) {
	post({
		type: 'state',
		state: {
			phase,
			label,
			backend,
			...(progress == null ? {} : { progress }),
			...(itemCount == null ? {} : { count: itemCount }),
		},
	});
}

function friendly(e: unknown): Error {
	if (e instanceof Error) {
		return e.name === 'TypeError' && /fetch|network|load failed/i.test(e.message)
			? new Error('Could not load Embedding Gemma 2. Check your connection and retry.')
			: e;
	}
	return new Error(typeof e === 'string' ? e : 'Gemma search could not complete.');
}

function abortError() {
	const e = new Error('The Gemma request was cancelled.');
	e.name = 'AbortError';
	return e;
}
function checkCancelled(job: Job) {
	if (job.cancelled) throw abortError();
}

function fail(job: Job, e: unknown) {
	if (job.complete) return;
	job.complete = true;
	jobs.delete(job.id);
	const err = friendly(e);
	post({ type: 'error', id: job.id, error: { name: err.name, message: err.message } });
}

function succeed(job: Job, result: unknown, transfer: Transferable[] = []) {
	if (job.complete) return;
	checkCancelled(job);
	job.complete = true;
	jobs.delete(job.id);
	post({ type: 'result', id: job.id, result }, transfer);
}

async function readIndex(filename: string, count: number): Promise<Float32Array> {
	const res = await fetch(new URL(filename, assetBase));
	if (!res.ok) throw new Error(`Local index unavailable: ${filename} (${res.status}).`);
	const buf = await res.arrayBuffer();
	if (buf.byteLength !== count * DIMENSIONS * 2)
		throw new Error(`The ${filename} index does not match its manifest.`);
	return normalizeRows(decodeFloat16(buf), DIMENSIONS);
}

function loadIndex(): Promise<Index> {
	index ??= (async () => {
		if (!assetBase) throw new Error('Initialize Embedding Gemma 2 before searching.');
		const collection = await loadCollection(assetBase);
		if (collection.archive) {
			const { dimensions: dims, legs: names, scoreFloor: floor } = collection.archive;
			const n = collection.items.length;
			const bytes = async (name: string, size: number) => {
				const res = await fetch(new URL(name, assetBase));
				if (!res.ok) throw new Error(`Archive index unavailable: ${name} (${res.status}).`);
				const buf = await res.arrayBuffer();
				if (buf.byteLength !== size) throw new Error(`The ${name} index does not match its manifest.`);
				return buf;
			};
			// The vector sets download together (tens of megabytes each), so the wall is searchable sooner.
			if (!modelReady) state('loading', 'Loading the archive');
			const legs: Leg[] = await Promise.all(
				names.map(async (name) => {
					const [values, scale] = await Promise.all([
						bytes(`${name}.i8`, n * dims),
						bytes(`${name}.scale.f32`, n * 4),
					]);
					return { name, values: new Int8Array(values), scale: new Float32Array(scale) };
				}),
			);
			itemCount = n;
			if (modelReady) state('ready', 'Embedding Gemma 2 ready');
			return {
				items: collection.items,
				modalities: collection.items.map((x) => x.type),
				embeddings: new Float32Array(0),
				rowOf: new Map(collection.items.map((x, i) => [x.id, i])),
				archive: { dims, legs, floor },
			};
		}
		const parts = await Promise.all(collection.indexes.map((x) => readIndex(x.filename, x.count)));
		const embeddings = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
		let offset = 0;
		for (const p of parts) {
			embeddings.set(p, offset);
			offset += p.length;
		}
		itemCount = collection.items.length;
		return {
			items: collection.items,
			modalities: collection.items.map((x) => x.type),
			embeddings,
			rowOf: new Map(collection.items.map((x, i) => [x.id, i])),
		};
	})().catch((e) => {
		index = undefined;
		throw friendly(e);
	});
	return index;
}

function loadModel(): Promise<{ processor: Processor; model: Model }> {
	encoder ??= (async () => {
		backend = await pickBackend();
		state('loading', 'Loading Embedding Gemma 2');
		const [processor, model] = await Promise.all([
			AutoProcessor.from_pretrained(MODEL_ID),
			AutoModel.from_pretrained(MODEL_ID, {
				// q4 needs GatherBlockQuantized, which the WASM backend lacks; int8 runs there.
				dtype: backend === 'wasm' ? 'q8' : 'q4',
				device: backend,
				progress_callback: (p: { status: string; progress?: number }) => {
					if (p.status === 'progress_total') state('loading', 'Loading Embedding Gemma 2', p.progress);
				},
			}),
		]);
		state('loading', 'Warming up Embedding Gemma 2', 100);
		try {
			await embedWith(model, await processor(QUERY_PREFIX + 'a photograph'));
		} catch (e) {
			await model.dispose().catch(() => undefined);
			throw e;
		}
		modelReady = true;
		state('ready', 'Embedding Gemma 2 ready');
		return { processor, model };
	})().catch((e) => {
		encoder = undefined;
		const err = friendly(e);
		state('error', err.message);
		throw err;
	});
	return encoder;
}

/** Run model work one request at a time. */
function serial<T>(job: Job, work: () => Promise<T>): Promise<T> {
	const run = queue.then(async () => {
		checkCancelled(job);
		const out = await work();
		checkCancelled(job);
		return out;
	});
	queue = run.catch(() => undefined);
	return run;
}

/** Dispose every tensor reachable from `value` once. */
function disposeAll(value: unknown, seen = new Set<unknown>()) {
	if (typeof value !== 'object' || value === null || seen.has(value)) return;
	seen.add(value);
	if (value instanceof Tensor) {
		try {
			value.dispose();
		} catch {
			// already released
		}
	} else if (Array.isArray(value)) {
		for (const v of value) disposeAll(v, seen);
	} else if (!ArrayBuffer.isView(value) && !(value instanceof ArrayBuffer)) {
		for (const v of Object.values(value)) disposeAll(v, seen);
	}
}

async function embedWith(model: Model, inputs: unknown, job?: Job): Promise<Float32Array> {
	let out: { sentence_embedding?: unknown } | undefined;
	try {
		if (job) checkCancelled(job);
		out = (await model(inputs as Record<string, unknown>)) as { sentence_embedding?: unknown };
		if (job) checkCancelled(job);
		const t = out?.sentence_embedding;
		if (!(t instanceof Tensor)) throw new Error('Gemma returned an invalid embedding.');
		const row = (t.tolist() as number[][])[0];
		if (!row) throw new Error('Gemma returned an empty embedding.');
		return normalize(Float32Array.from(row), DIMENSIONS);
	} finally {
		disposeAll([inputs, out]);
	}
}

async function embed(input: Query, job: Job): Promise<EmbedResult> {
	if (input.type === 'text' && !input.text.trim()) throw new Error('Enter text to search.');
	if (input.type === 'item') {
		const e = await loadIndex();
		checkCancelled(job);
		const t0 = performance.now();
		const row = e.rowOf.get(input.itemId);
		if (row == null) throw new Error('This item is not in the local Gemma index.');
		if (e.archive) {
			// The stored vector of the item's first leg (its words), back at unit length.
			const { dims, legs } = e.archive;
			const leg = legs[0]!;
			const values = new Float32Array(dims);
			for (let i = 0; i < dims; i++) values[i] = leg.values[row * dims + i]! * leg.scale[row]!;
			return { values: normalize(values, dims), elapsedMs: performance.now() - t0 };
		}
		return {
			values: e.embeddings.slice(row * DIMENSIONS, (row + 1) * DIMENSIONS),
			elapsedMs: performance.now() - t0,
		};
	}
	const e = await loadModel();
	checkCancelled(job);
	return serial(job, async () => {
		const t0 = performance.now();
		let inputs: unknown;
		if (input.type === 'text') inputs = await e.processor(QUERY_PREFIX + input.text.trim());
		else if (input.type === 'image') inputs = await e.processor(null, await RawImage.fromBlob(input.image));
		else if (input.type === 'audio' && input.audio.length)
			inputs = await e.processor(null, null, input.audio);
		else if (input.type === 'video' && input.video.frames.length) {
			const frames = input.video.frames.map(
				(f) => new RawVideoFrame(new RawImage(f.data, f.width, f.height, 4), f.timestamp),
			);
			inputs = await e.processor(null, null, null, new RawVideo(frames, input.video.duration));
		} else throw new Error(`Choose a readable ${input.type} to search.`);
		return { values: await embedWith(e.model, inputs, job), elapsedMs: performance.now() - t0 };
	});
}

async function handle(msg: WorkerRequest, job: Job) {
	try {
		if (msg.type === 'initialize') {
			configure(msg.assetBase, msg.ortBase ?? new URL('../ort/', msg.assetBase).href);
			// The model loads in the background; the index alone answers searches with stored embeddings.
			void loadModel().catch(() => undefined);
			const e = await loadIndex();
			const result: InitializeResult = { count: e.items.length, dimensions: DIMENSIONS, backend };
			succeed(job, result);
		} else if (msg.type === 'embed') {
			const result = await embed(msg.input, job);
			succeed(job, result, [result.values.buffer]);
		} else if (msg.type === 'search') {
			if (!(msg.values instanceof Float32Array)) throw new Error('Search requires a Gemma embedding.');
			const e = await loadIndex();
			checkCancelled(job);
			const query = e.archive
				? truncate(new Float32Array(msg.values), e.archive.dims)
				: normalize(new Float32Array(msg.values), DIMENSIONS);
			const t0 = performance.now();
			const excluded = new Set<number>();
			for (const id of msg.excludedIds ?? []) {
				const row = e.rowOf.get(id);
				if (row != null) excluded.add(row);
			}
			const result: SearchResult = {
				results: (e.archive
					? topKLegs(query, e.archive.legs, e.archive.dims, e.archive.floor, msg.limit ?? 60, excluded)
					: topK(query, e.embeddings, e.modalities, DIMENSIONS, msg.limit ?? 60, excluded)
				).map((r) => ({
					id: e.items[r.index]!.id,
					score: r.score,
					similarity: r.similarity,
				})),
				elapsedMs: performance.now() - t0,
			};
			succeed(job, result);
		}
	} catch (e) {
		fail(job, e);
	}
}

scope.addEventListener('message', ({ data }: MessageEvent<WorkerRequest>) => {
	if (data.type === 'cancel') {
		const job = jobs.get(data.targetId);
		if (job) {
			job.cancelled = true;
			fail(job, abortError());
		}
		return;
	}
	if (jobs.has(data.id)) {
		post({
			type: 'error',
			id: data.id,
			error: { name: 'Error', message: 'A Gemma request with this ID is already running.' },
		});
		return;
	}
	const job: Job = { id: data.id, cancelled: false, complete: false };
	jobs.set(data.id, job);
	void handle(data, job);
});
