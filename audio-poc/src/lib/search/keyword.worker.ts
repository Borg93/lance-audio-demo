/// <reference lib="webworker" />
/**
 * The keyword worker: classic word search (BM25) over the transcripts of an archive export.
 *
 * The index (`bm25.json`, built by scripts/eg2/build_bm25.mjs) is tens of megabytes of JSON; it is read and queried
 * here so the page never stalls. Words are reduced to their Swedish stems, exactly as when the index was built, so
 * "kärnkraften" finds "kärnkraft". A hit's id is the item's row in the export.
 */
import MiniSearch from 'minisearch';
import snowball from 'snowball-stemmers';

export type KeywordRequest =
	| { type: 'load'; url: string }
	| { type: 'search'; id: number; text: string; limit: number };
export type KeywordResponse =
	| { type: 'ready'; count: number }
	| { type: 'failed'; message: string }
	| { type: 'result'; id: number; rows: { row: number; score: number }[] };

const scope = self as unknown as DedicatedWorkerGlobalScope;
const post = (msg: KeywordResponse) => scope.postMessage(msg);
const swedish = snowball.newStemmer('swedish');
/** The same rule as the index builder: drop one-letter words, lower-case, stem. */
const processTerm = (t: string) => (t.length < 2 ? null : swedish.stem(t.toLowerCase()));

let index: MiniSearch | undefined;

scope.addEventListener('message', ({ data }: MessageEvent<KeywordRequest>) => {
	if (data.type === 'load') {
		void (async () => {
			try {
				const res = await fetch(data.url);
				if (!res.ok) throw new Error(`The word index is unavailable (${res.status}).`);
				index = MiniSearch.loadJSON(await res.text(), { fields: ['text'], processTerm });
				post({ type: 'ready', count: index.documentCount });
			} catch (e) {
				post({ type: 'failed', message: e instanceof Error ? e.message : String(e) });
			}
		})();
		return;
	}
	const hits = index ? index.search(data.text).slice(0, data.limit) : [];
	post({ type: 'result', id: data.id, rows: hits.map((h) => ({ row: Number(h.id), score: h.score })) });
});
