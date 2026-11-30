<script lang="ts">
	/** A bare check of the search worker: load the model and the index, embed a text, list the hits. */
	import { onMount } from 'svelte';
	import { SearchClient } from '#lib/search/client.svelte.ts';
	import { dataBase, loadCollection } from '#lib/search/collections.ts';

	const titles = new Map<string, string>();
	loadCollection(dataBase()).then((c) =>
		c.items.forEach((x) => titles.set(x.id, `[${x.type}] ${x.title.slice(0, 70)}${x.type === 'video' && x.startSeconds != null ? ` @${x.duration}` : ''}`)),
	);

	let client = $state<SearchClient | null>(null);
	let query = $state('a dog playing in the snow');
	let out = $state<string[]>([]);
	let err = $state('');

	onMount(() => {
		const c = new SearchClient();
		client = c;
		c.initialize(dataBase(), new URL('/ort/', location.href).href).catch((e) => (err = String(e)));
		return () => c.destroy();
	});

	async function run() {
		if (!client) return;
		err = '';
		try {
			const t0 = performance.now();
			const { values, elapsedMs } = await client.embed({ type: 'text', text: query });
			const { results } = await client.search(values, { limit: 20 });
			out = [
				`embed ${elapsedMs.toFixed(0)} ms, total ${(performance.now() - t0).toFixed(0)} ms`,
				...results.map((r) => `${r.score.toFixed(3)}  ${r.id}  ${titles.get(r.id) ?? ''}`),
			];
		} catch (e) {
			err = String(e);
		}
	}
</script>

<p data-testid="state">
	{client?.state.phase}: {client?.state.label}
	{client?.state.progress?.toFixed(0) ?? ''}
</p>
<input bind:value={query} data-testid="q" />
<button onclick={run} data-testid="go">search</button>
<pre data-testid="err">{err}</pre>
<pre data-testid="out">{out.join('\n')}</pre>
