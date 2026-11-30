<script lang="ts">
	/**
	 * The archive wall: every item on a television, searched with EmbeddingGemma 2 in the browser. Type what you look
	 * for, or drop a picture, a sound or a film; the closest items gather in the middle of the wall. Open a set to
	 * watch it with its transcript and speakers.
	 */
	import { onMount, tick } from 'svelte';
	import { CircleHelp, CornerDownLeft, FileUp, LoaderCircle, RotateCcw, Search, X } from '@lucide/svelte';
	import Field from '#lib/field/Field.svelte';
	import Viewer from '#lib/viewer/Viewer.svelte';
	import { browseLayout, resultLayout, standoutCount, type Layout } from '#lib/field/layout.ts';
	import { hash01 } from '#lib/field/math.ts';
	import { SearchClient } from '#lib/search/client.svelte.ts';
	import { KeywordClient } from '#lib/search/keywords.svelte.ts';
	import { dataBase, loadCollection } from '#lib/search/collections.ts';
	import { kindOf, queryFromFile } from '#lib/search/decode.ts';
	import type { Item, Query } from '#lib/search/types.ts';

	// Raw state: with an archive these hold over a hundred thousand items, and a deep proxy over them makes every
	// read on the wall's frame loop slow. They are only ever replaced whole.
	let items = $state.raw<Item[]>([]);
	let byId = new Map<string, Item>();
	let layout = $state.raw<Layout>({ cols: 1, rows: 1, slots: [null], originCol: 0, originRow: 0 });
	let version = $state(0);
	let frameCount = $state<number | null>(null);
	let hits = $state.raw<{ item: Item; score: number }[]>([]);
	let query = $state('');
	let lastQuery = $state('');
	let searching = $state(false);
	let error = $state<string | null>(null);
	let elapsed = $state<number | null>(null);
	let open = $state<{ item: Item; score: number | undefined; rank: number } | null>(null);
	let dropping = $state(false);
	let client = $state<SearchClient | null>(null);
	let input = $state<HTMLInputElement | null>(null);
	let fileInput = $state<HTMLInputElement | null>(null);
	let field = $state<{ key: (e: KeyboardEvent) => boolean } | null>(null);
	let controller: AbortController | null = null;

	/**
	 * How typed words are searched. "meaning": the model turns them into a vector and the closest moments win, even
	 * when said in other words. "words": classic keyword search (BM25) over the transcripts. "both": the two rankings
	 * merged. A dropped file is always searched by meaning.
	 */
	type Mode = 'meaning' | 'words' | 'both';
	const MODES: { id: Mode; label: string; hint: string }[] = [
		{ id: 'meaning', label: 'Meaning', hint: 'Vector search: finds what is meant, in any wording or language' },
		{ id: 'words', label: 'Words', hint: 'Keyword search (BM25): finds the exact words, best for names and terms' },
		{ id: 'both', label: 'Both', hint: 'Hybrid: the two rankings merged' },
	];
	const MODE_NOTE: Record<Mode, string> = { meaning: 'by meaning', words: 'by exact words', both: 'by meaning and words' };
	let mode = $state<Mode>('meaning');
	let lastMode = $state<Mode | null>(null);
	/** Only an archive export has transcripts to search by word. */
	let words = $state<KeywordClient | null>(null);
	let help = $state(false);

	function pick(m: Mode) {
		mode = m;
		// The word index is large: it is fetched the first time it is wanted.
		if (m !== 'meaning') void words?.load().catch(() => undefined);
		const text = query.trim();
		if (text && lastQuery === text) void run({ type: 'text', text }, text);
	}

	/** Rank scores to the wall's scale (the floor to 1), so the best hit reads as the strongest. */
	const toWallScore = (value: number, top: number) => 0.72 + 0.27 * (top > 0 ? value / top : 0);

	/** An archive's items are moments of longer recordings: how many recordings there are. */
	const recordings = $derived.by(() => {
		if (!words) return 0;
		const seen = new Set<string>();
		for (const x of items) if (x.type === 'video') seen.add(x.src);
		return seen.size;
	});
	const counts = $derived({
		image: items.filter((x) => x.type === 'image').length,
		audio: items.filter((x) => x.type === 'audio').length,
		video: items.filter((x) => x.type === 'video').length,
	});

	function browse() {
		layout = browseLayout(items, (x) => hash01(x.id));
		hits = [];
		lastMode = null;
		lastQuery = '';
		elapsed = null;
		// Browsing: a wall of about six by five sets.
		frameCount = 30;
		version++;
	}

	onMount(() => {
		const base = dataBase();
		const c = new SearchClient();
		client = c;
		loadCollection(base)
			.then((col) => {
				items = col.items;
				byId = new Map(col.items.map((x) => [x.id, x]));
				if (col.archive) words = new KeywordClient(new URL('bm25.json', base).href);
				browse();
			})
			.catch((e) => (error = e instanceof Error ? e.message : String(e)));
		c.initialize(base, new URL('/ort/', location.href).href).catch((e) => (error = e instanceof Error ? e.message : String(e)));
		if (import.meta.env.DEV) {
			// e2e/demo: search with an item's stored embedding without going through the viewer.
			(globalThis as { __app?: unknown }).__app = {
				hits: () => hits.map((h) => [h.item.id, Number(h.score.toFixed(3))]),
				similar: (id: string) => {
					const item = byId.get(id);
					if (item) similar(item);
				},
			};
		}
		return () => {
			c.destroy();
			words?.destroy();
		};
	});

	async function run(q: Query, label: string) {
		if (!client) return;
		controller?.abort();
		const ctl = new AbortController();
		controller = ctl;
		searching = true;
		error = null;
		try {
			const t0 = performance.now();
			const used: Mode = q.type === 'text' && words ? mode : 'meaning';
			let found: { item: Item; score: number }[] = [];
			if (used !== 'words') {
				const { values } = await client.embed(q, ctl.signal);
				const { results } = await client.search(values, { limit: 60 }, ctl.signal);
				found = results.flatMap((r) => {
					const item = byId.get(r.id);
					return item ? [{ item, score: r.score }] : [];
				});
			}
			if (used !== 'meaning' && q.type === 'text' && words) {
				const rows = await words.search(q.text, 60);
				const byWords = rows.flatMap((r) => {
					const item = items[r.row];
					return item ? [{ item, score: r.score }] : [];
				});
				if (used === 'words') {
					const top = byWords[0]?.score ?? 0;
					found = byWords.map((h) => ({ item: h.item, score: toWallScore(h.score, top) }));
				} else {
					// Reciprocal rank fusion: a moment high on either list rises, one high on both rises most.
					const fused = new Map<string, { item: Item; value: number }>();
					for (const list of [found, byWords])
						list.forEach((h, rank) => {
							const e = fused.get(h.item.id) ?? { item: h.item, value: 0 };
							e.value += 1 / (60 + rank);
							fused.set(h.item.id, e);
						});
					const merged = [...fused.values()].sort((a, b) => b.value - a.value).slice(0, 60);
					const top = merged[0]?.value ?? 0;
					found = merged.map((h) => ({ item: h.item, score: toWallScore(h.value, top) }));
				}
			}
			if (ctl.signal.aborted) return;
			lastMode = used;
			elapsed = performance.now() - t0;
			lastQuery = label;
			hits = found;
			if (found.length === 0) {
				error =
					used === 'words'
						? 'No transcript has those words. Try Meaning.'
						: 'Nothing on the wall is close enough to that.';
				return;
			}
			layout = resultLayout(found);
			frameCount = Math.min(standoutCount(found.map((h) => h.score)) ?? 9, 16);
			version++;
		} catch (e) {
			if (e instanceof Error && e.name === 'AbortError') return;
			error = e instanceof Error ? e.message : String(e);
		} finally {
			if (controller === ctl) searching = false;
		}
	}

	function submit(e: SubmitEvent) {
		e.preventDefault();
		const text = query.trim();
		if (text) void run({ type: 'text', text }, text);
	}

	async function searchFile(file: File) {
		const kind = kindOf(file);
		if (!kind) {
			error = 'Drop an image, a sound or a film.';
			return;
		}
		searching = true;
		try {
			const q = await queryFromFile(file);
			query = '';
			await run(q, file.name);
		} catch (e) {
			searching = false;
			error = e instanceof Error ? e.message : String(e);
		}
	}

	function similar(item: Item) {
		open = null;
		void run({ type: 'item', itemId: item.id }, `like “${item.title.slice(0, 48)}”`);
	}

	function step(delta: number) {
		if (!open || hits.length === 0) return;
		const i = Math.min(hits.length - 1, Math.max(0, open.rank + delta));
		const h = hits[i];
		if (h) open = { item: h.item, score: h.score, rank: i };
	}

	function onkeydown(e: KeyboardEvent) {
		if (open) return;
		const typing = e.target instanceof HTMLElement && e.target.closest('input, textarea');
		if ((e.key === '/' || (e.key === 'k' && (e.metaKey || e.ctrlKey))) && !typing) {
			e.preventDefault();
			void tick().then(() => input?.focus());
			return;
		}
		if (e.key === 'Escape') {
			if (help) help = false;
			else if (typing) (e.target as HTMLElement).blur();
			else if (hits.length) browse();
			return;
		}
		if (!typing && field?.key(e)) e.preventDefault();
	}

	const ready = $derived(client?.state.phase === 'ready');
	const progress = $derived(client?.state.progress);
</script>

<svelte:window
	{onkeydown}
	ondragover={(e) => {
		if (e.dataTransfer?.types.includes('Files')) {
			e.preventDefault();
			dropping = true;
		}
	}}
	ondragleave={(e) => {
		if (e.relatedTarget === null) dropping = false;
	}}
	ondrop={(e) => {
		e.preventDefault();
		dropping = false;
		const f = e.dataTransfer?.files[0];
		if (f) void searchFile(f);
	}}
/>

<svelte:head>
	<title>Archive Wall</title>
	<meta
		name="description"
		content="Search films, sounds and stills with EmbeddingGemma 2, running on your own GPU."
	/>
</svelte:head>

<main>
	<Field
		bind:this={field}
		{layout}
		{version}
		{frameCount}
		paused={open !== null}
		onopen={(item, score, rank) => (open = { item, score, rank })}
	/>

	<header class="topbar">
		<div class="brand">
			<span class="mark" aria-hidden="true"></span>
			<div>
				<h1>Archive Wall</h1>
				<p>
					{#if recordings}
						{counts.video.toLocaleString('en')} moments from {recordings.toLocaleString('en')} press conferences
					{:else}
						{counts.video} films · {counts.audio} sounds · {counts.image} stills
					{/if}
				</p>
			</div>
		</div>
		<div class={['model', client?.state.phase]} title={client?.state.label}>
			<span class="lamp" aria-hidden="true"></span>
			<span class="mono">
				{#if ready}EmbeddingGemma 2 · {client?.state.backend === 'wasm'
						? 'CPU'
						: 'WebGPU'}{:else if client?.state.phase === 'error'}Model unavailable{:else}{client?.state
						.label ?? 'Starting'}{progress != null ? ` ${Math.round(progress)}%` : ''}{/if}
			</span>
		</div>
	</header>

	<form class="dock" onsubmit={submit} role="search">
		<div class="bar">
			<Search size={18} aria-hidden="true" />
			<input
				bind:this={input}
				bind:value={query}
				placeholder={ready ? 'Describe a film, a sound or a picture…' : 'Tuning in…'}
				aria-label="Search the archive"
				autocomplete="off"
				spellcheck="false"
			/>
			{#if searching}
				<LoaderCircle size={18} class="spin" aria-label="Searching" />
			{:else}
				<button type="submit" class="go" disabled={!ready || !query.trim()} aria-label="Search"
					><CornerDownLeft size={16} /></button
				>
			{/if}
			<button
				type="button"
				class="tool"
				onclick={() => fileInput?.click()}
				disabled={!ready}
				title="Search with a picture, sound or film"
				aria-label="Search with a file"><FileUp size={17} /></button
			>
			{#if hits.length}
				<button
					type="button"
					class="tool"
					onclick={browse}
					title="Back to the whole wall (Esc)"
					aria-label="Clear search"><RotateCcw size={16} /></button
				>
			{/if}
			<input
				bind:this={fileInput}
				type="file"
				accept="image/*,audio/*,video/*"
				hidden
				onchange={(e) => {
					const f = e.currentTarget.files?.[0];
					e.currentTarget.value = '';
					if (f) void searchFile(f);
				}}
			/>
		</div>
		{#if words}
			<div class="modes" role="radiogroup" aria-label="How to search typed words">
				{#each MODES as m (m.id)}
					<button
						type="button"
						role="radio"
						aria-checked={mode === m.id}
						class={[mode === m.id && 'on']}
						title={m.hint}
						onclick={() => pick(m.id)}
						>{m.label}{#if m.id !== 'meaning' && mode === m.id && words.phase === 'loading'}
							<LoaderCircle size={12} class="spin" aria-label="Loading the word index" />{/if}</button
					>
				{/each}
				<button type="button" class="helpbtn" onclick={() => (help = true)} aria-label="How search works" title="How search works"
					><CircleHelp size={15} /></button
				>
			</div>
		{/if}
		<p class={['caption', error && 'alert', !error && lastQuery && 'found']} aria-live="polite">
			{#if error}
				<span class="err">{error}</span>
			{:else if lastQuery}
				<span class="mono">{hits.length}</span> on the wall for <em>{lastQuery}</em>{#if lastMode && words}
					· {MODE_NOTE[lastMode]}{/if}{#if elapsed != null}<span
						class="mono"
					>
						· {Math.round(elapsed)} ms</span
					>{/if}
			{:else}
				Drag to look around · scroll to zoom · drop a file to search with it
			{/if}
		</p>
	</form>

	{#if help}
		<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
		<div class="scrim" onclick={() => (help = false)}></div>
		<div class="help" role="dialog" aria-modal="true" aria-label="How search works">
			<header>
				<h2>How this works</h2>
				<button class="tool" onclick={() => (help = false)} aria-label="Close"><X size={16} /></button>
			</header>
			<div class="help-body">
				<p>
					Every television is one <strong>moment</strong> (up to 30 seconds) of a Swedish government press
					conference: {counts.video.toLocaleString('en')} moments in all. Searching brings the closest moments
					to the middle of the wall, best in the centre.
				</p>
				<h3>Three ways to search typed words</h3>
				<dl>
					<dt>Meaning <span class="tag">vector search</span></dt>
					<dd>
						EmbeddingGemma 2 turns your words into a vector and compares it with what is said, shown and
						heard in every moment. It finds things said in other words, and you can ask in English or
						Swedish. Example: <em>hur ska arbetslösheten minska</em>.
					</dd>
					<dt>Words <span class="tag">keyword search, BM25</span></dt>
					<dd>
						Looks for the words themselves in the transcripts (Swedish word stems, so
						<em>kärnkraften</em> finds <em>kärnkraft</em>). Best for names and exact terms. Example:
						<em>Göran Persson</em>.
					</dd>
					<dt>Both <span class="tag">hybrid</span></dt>
					<dd>Runs both and merges the two rankings. A moment high on both lists comes first.</dd>
				</dl>
				<h3>Search with a picture, a sound or a film</h3>
				<p>
					Drop a file anywhere, or use the file button. A picture finds moments that look like it, a sound
					finds moments that sound like it. Files are always searched by meaning.
				</p>
				<h3>Watching</h3>
				<p>
					Click a television to play the whole recording from that moment, with its transcript and
					speakers. <strong>More like this</strong> searches with the moment itself.
				</p>
				<h3>Where it runs</h3>
				<p>
					In your browser. The model and the index are downloaded once; what you type or drop is not sent
					to a server.
				</p>
				<p class="keys">Drag to look around · scroll to zoom · <kbd>/</kbd> to type · <kbd>Esc</kbd> to go back</p>
			</div>
		</div>
	{/if}

	{#if dropping}
		<div class="drop" aria-hidden="true"><p>Drop a picture, a sound or a film to search with it</p></div>
	{/if}

	{#if open}
		<Viewer
			item={open.item}
			score={open.score}
			position={hits.length ? open.rank : undefined}
			total={hits.length || undefined}
			query={lastQuery}
			onclose={() => (open = null)}
			onprev={hits.length && open.rank > 0 ? () => step(-1) : undefined}
			onnext={hits.length && open.rank < hits.length - 1 ? () => step(1) : undefined}
			onsimilar={similar}
		/>
	{/if}
</main>

<style>
	.modes {
		display: flex;
		justify-content: center;
		align-items: center;
		gap: 4px;
		margin-top: 8px;
	}
	.modes button {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		padding: 4px 12px;
		border-radius: 999px;
		border: 1px solid var(--line);
		background: #14110dcc;
		color: var(--muted);
		font: inherit;
		font-size: 12px;
		cursor: pointer;
	}
	.modes button.on {
		color: var(--phosphor-ink);
		background: var(--phosphor);
		border-color: var(--phosphor);
	}
	.modes .helpbtn {
		padding: 4px 6px;
		margin-left: 6px;
	}
	.scrim {
		position: fixed;
		inset: 0;
		z-index: 40;
		background: #030201cc;
		backdrop-filter: blur(8px);
	}
	.help {
		position: fixed;
		z-index: 41;
		inset: 6vh auto auto 50%;
		translate: -50% 0;
		width: min(640px, calc(100vw - 32px));
		max-height: 88vh;
		display: flex;
		flex-direction: column;
		background: linear-gradient(180deg, #1c1813, #120f0b);
		border: 1px solid var(--line);
		border-radius: 16px;
		box-shadow: 0 30px 80px #000c;
	}
	.help header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		padding: 12px 16px;
		border-bottom: 1px solid var(--line-soft);
	}
	.help h2 {
		margin: 0;
		font-size: 16px;
	}
	.help-body {
		padding: 6px 18px 16px;
		overflow: auto;
		font-size: 14px;
		line-height: 1.55;
	}
	.help h3 {
		margin: 16px 0 4px;
		font-size: 12px;
		letter-spacing: 0.06em;
		text-transform: uppercase;
		color: var(--phosphor);
	}
	.help p {
		margin: 8px 0;
	}
	.help dl {
		margin: 4px 0;
	}
	.help dt {
		margin-top: 8px;
		font-weight: 600;
	}
	.help dd {
		margin: 2px 0 0;
		color: var(--muted);
	}
	.help .tag {
		margin-left: 6px;
		font-weight: 400;
		font-size: 11px;
		color: var(--muted);
		border: 1px solid var(--line);
		border-radius: 999px;
		padding: 1px 7px;
	}
	.help .keys {
		color: var(--muted);
		font-size: 12px;
	}
	.help kbd {
		border: 1px solid var(--line);
		border-radius: 4px;
		padding: 0 5px;
		font-size: 11px;
	}
	main {
		position: fixed;
		inset: 0;
		overflow: hidden;
	}
	.topbar {
		position: absolute;
		z-index: 10;
		top: 0;
		left: 0;
		right: 0;
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
		padding: 14px 18px;
		pointer-events: none;
		background: linear-gradient(#0b0a08f2 35%, #0b0a0800);
		padding-bottom: 28px;
	}
	.topbar > * {
		pointer-events: auto;
	}
	.brand {
		display: flex;
		align-items: center;
		gap: 12px;
	}
	.mark {
		width: 30px;
		height: 24px;
		border-radius: 6px;
		border: 3px solid #3a3128;
		background: radial-gradient(circle at 40% 35%, #ffcf8a, var(--phosphor) 45%, #6b3d0a);
		box-shadow:
			0 0 14px #ffb34755,
			inset 0 0 4px #0008;
	}
	h1 {
		margin: 0;
		font-size: 15px;
		font-weight: 600;
		letter-spacing: 0.02em;
	}
	.brand p {
		margin: 1px 0 0;
		font-size: 11px;
		color: var(--muted);
	}
	.model {
		display: flex;
		align-items: center;
		gap: 8px;
		padding: 6px 10px;
		border-radius: 999px;
		border: 1px solid var(--line);
		background: var(--panel);
		backdrop-filter: blur(8px);
		font-size: 11px;
		color: var(--muted);
	}
	.lamp {
		width: 7px;
		height: 7px;
		border-radius: 50%;
		background: #5a2a14;
	}
	.model.loading .lamp {
		background: var(--phosphor);
		animation: blink 1s steps(2) infinite;
	}
	.model.ready .lamp {
		background: var(--signal);
		box-shadow: 0 0 8px var(--signal);
	}
	.model.error .lamp {
		background: var(--danger);
	}
	@keyframes blink {
		50% {
			opacity: 0.25;
		}
	}
	.dock {
		position: absolute;
		z-index: 10;
		left: 50%;
		bottom: 22px;
		transform: translateX(-50%);
		width: min(640px, calc(100vw - 32px));
	}
	.bar {
		display: flex;
		align-items: center;
		gap: 10px;
		padding: 8px 8px 8px 16px;
		border-radius: 14px;
		border: 1px solid #ffb34733;
		background: linear-gradient(180deg, #221c15f2, #15110cf2);
		box-shadow:
			0 16px 40px #000a,
			inset 0 1px 0 #ffffff12,
			0 0 0 4px #0006;
		color: var(--muted);
	}
	.bar:focus-within {
		border-color: #ffb34788;
		box-shadow:
			0 16px 40px #000a,
			inset 0 1px 0 #ffffff12,
			0 0 24px #ffb34722;
	}
	.bar input {
		flex: 1;
		min-width: 0;
		border: 0;
		outline: 0;
		background: transparent;
		color: var(--ink);
		font: inherit;
		font-size: 15px;
		padding: 6px 0;
	}
	.bar input::placeholder {
		color: var(--faint);
	}
	.go,
	.tool {
		display: grid;
		place-items: center;
		width: 34px;
		height: 34px;
		border-radius: 10px;
		border: 1px solid var(--line);
		background: #ffffff08;
		color: var(--muted);
		cursor: pointer;
	}
	.go:not(:disabled) {
		background: var(--phosphor);
		border-color: var(--phosphor);
		color: var(--phosphor-ink);
	}
	.go:disabled,
	.tool:disabled {
		opacity: 0.4;
		cursor: default;
	}
	.tool:hover:not(:disabled) {
		color: var(--ink);
		border-color: var(--faint);
	}
	:global(.spin) {
		animation: spin 0.9s linear infinite;
		color: var(--phosphor);
	}
	@keyframes spin {
		to {
			transform: rotate(360deg);
		}
	}
	/* The line under the search bar sits on a moving wall of pictures, so it carries its own dark plate. */
	.caption {
		width: fit-content;
		max-width: 100%;
		margin: 10px auto 0;
		padding: 5px 14px;
		border-radius: 999px;
		text-align: center;
		font-size: 13px;
		color: #d9cdb6;
		background: #0c0a08d9;
		border: 1px solid var(--line-soft);
		backdrop-filter: blur(6px);
	}
	.caption.found {
		color: var(--ink);
		border-color: var(--line);
	}
	.caption.alert {
		font-size: 14px;
		font-weight: 600;
		padding: 8px 18px;
		background: #2a1208f2;
		border-color: #ff8a5c;
		box-shadow: 0 6px 24px #000a;
	}
	.caption.alert .err {
		color: #ffc7a8;
	}
	.caption em {
		color: var(--ink);
		font-style: normal;
	}
	.err {
		color: var(--danger);
	}
	.drop {
		position: absolute;
		inset: 12px;
		z-index: 20;
		display: grid;
		place-items: center;
		border: 2px dashed #ffb34799;
		border-radius: 20px;
		background: #0b0a08b3;
		pointer-events: none;
	}
	.drop p {
		font-size: 16px;
		color: var(--phosphor);
	}
</style>
