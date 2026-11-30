/**
 * The page's side of the keyword worker: the word index is loaded the first time it is asked for (it is large), and
 * its state is reactive so the page can say what it is waiting for.
 */
import type { KeywordRequest, KeywordResponse } from './keyword.worker.ts';

export type KeywordPhase = 'idle' | 'loading' | 'ready' | 'error';

export class KeywordClient {
	phase = $state<KeywordPhase>('idle');
	message = $state('');

	#worker: Worker | undefined;
	#url: string;
	#loaded: Promise<void> | undefined;
	#pending = new Map<number, (rows: { row: number; score: number }[]) => void>();
	#next = 0;

	/** `url` is the word index of the archive (`bm25.json` in the data folder). */
	constructor(url: string) {
		this.#url = url;
	}

	/** Start reading the index; resolves when it can be searched. */
	load(): Promise<void> {
		this.#loaded ??= new Promise<void>((resolve, reject) => {
			this.phase = 'loading';
			const worker = new Worker(new URL('./keyword.worker.ts', import.meta.url), { type: 'module', name: 'words' });
			this.#worker = worker;
			worker.addEventListener('message', ({ data }: MessageEvent<KeywordResponse>) => {
				if (data.type === 'ready') {
					this.phase = 'ready';
					resolve();
				} else if (data.type === 'failed') {
					this.phase = 'error';
					this.message = data.message;
					reject(new Error(data.message));
				} else {
					this.#pending.get(data.id)?.(data.rows);
					this.#pending.delete(data.id);
				}
			});
			worker.postMessage({ type: 'load', url: this.#url } satisfies KeywordRequest);
		});
		return this.#loaded;
	}

	/** The best rows for these words, best first; each score is the index's own (BM25). */
	async search(text: string, limit = 60): Promise<{ row: number; score: number }[]> {
		await this.load();
		const id = ++this.#next;
		return new Promise((resolve) => {
			this.#pending.set(id, resolve);
			this.#worker?.postMessage({ type: 'search', id, text, limit } satisfies KeywordRequest);
		});
	}

	destroy() {
		this.#worker?.terminate();
		this.#pending.clear();
	}
}
