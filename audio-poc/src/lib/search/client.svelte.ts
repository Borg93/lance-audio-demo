/**
 * The page's side of the search worker: one worker, promise per request, cancellation through an AbortSignal, and
 * the worker's loading state as reactive state.
 */
import type {
	EmbedResult,
	InitializeResult,
	Query,
	SearchResult,
	WorkerRequest,
	WorkerResponse,
	WorkerState,
} from './types';

type Pending = { resolve: (v: unknown) => void; reject: (e: Error) => void };

export class SearchClient {
	state = $state<WorkerState>({ phase: 'idle', label: 'Embedding Gemma 2', backend: 'webgpu' as const });

	#worker: Worker;
	#pending = new Map<string, Pending>();
	#next = 0;

	constructor() {
		this.#worker = new Worker(new URL('./search.worker.ts', import.meta.url), {
			type: 'module',
			name: 'gemma',
		});
		this.#worker.addEventListener('message', ({ data }: MessageEvent<WorkerResponse>) => {
			if (data.type === 'state') {
				this.state = data.state;
				return;
			}
			const p = this.#pending.get(data.id);
			if (!p) return;
			this.#pending.delete(data.id);
			if (data.type === 'result') p.resolve(data.result);
			else {
				const e = new Error(data.error.message);
				e.name = data.error.name;
				p.reject(e);
			}
		});
	}

	#request<T>(
		msg: Omit<WorkerRequest, 'id'> & { type: WorkerRequest['type'] },
		signal?: AbortSignal,
		transfer: Transferable[] = [],
	): Promise<T> {
		const id = `r${++this.#next}`;
		return new Promise<T>((resolve, reject) => {
			if (signal?.aborted) {
				reject(new DOMException('Aborted', 'AbortError'));
				return;
			}
			this.#pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
			signal?.addEventListener(
				'abort',
				() => this.#worker.postMessage({ type: 'cancel', id: `c${id}`, targetId: id }),
				{
					once: true,
				},
			);
			this.#worker.postMessage({ ...msg, id }, transfer);
		});
	}

	/** Load the model and the index; `assetBase` is the absolute URL of the data folder, ending in `/`. */
	initialize(assetBase: string, ortBase?: string): Promise<InitializeResult> {
		return this.#request({ type: 'initialize', assetBase, ortBase } as WorkerRequest);
	}

	embed(input: Query, signal?: AbortSignal): Promise<EmbedResult> {
		return this.#request({ type: 'embed', input } as WorkerRequest, signal);
	}

	search(
		values: Float32Array,
		opts: { limit?: number; excludedIds?: string[] } = {},
		signal?: AbortSignal,
	): Promise<SearchResult> {
		return this.#request({ type: 'search', values, ...opts } as WorkerRequest, signal);
	}

	destroy() {
		this.#worker.terminate();
		for (const p of this.#pending.values()) p.reject(new DOMException('Closed', 'AbortError'));
		this.#pending.clear();
	}
}
