<script lang="ts">
	/**
	 * The archive wall: every item on a television, searched with EmbeddingGemma 2 in the browser. Type what you look
	 * for, or drop a picture, a sound or a film; the closest items gather in the middle of the wall. Open a set to
	 * watch it with its transcript and speakers.
	 */
	import { onMount, tick } from 'svelte';
	import { CornerDownLeft, FileUp, LoaderCircle, RotateCcw, Search } from '@lucide/svelte';
	import Field from '#lib/field/Field.svelte';
	import Viewer from '#lib/viewer/Viewer.svelte';
	import { browseLayout, resultLayout, standoutCount, type Layout } from '#lib/field/layout.ts';
	import { hash01 } from '#lib/field/math.ts';
	import { SearchClient } from '#lib/search/client.svelte.ts';
	import { loadCollection } from '#lib/search/collections.ts';
	import { kindOf, queryFromFile } from '#lib/search/decode.ts';
	import type { Item, Query } from '#lib/search/types.ts';

	let items = $state<Item[]>([]);
	let byId = new Map<string, Item>();
	let layout = $state<Layout>({ cols: 1, rows: 1, slots: [null], originCol: 0, originRow: 0 });
	let version = $state(0);
	let frameCount = $state<number | null>(null);
	let hits = $state<{ item: Item; score: number }[]>([]);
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

	const counts = $derived({
		image: items.filter((x) => x.type === 'image').length,
		audio: items.filter((x) => x.type === 'audio').length,
		video: items.filter((x) => x.type === 'video').length,
	});

	function browse() {
		layout = browseLayout(items, (x) => hash01(x.id));
		hits = [];
		lastQuery = '';
		elapsed = null;
		// Browsing: a wall of about six by five sets.
		frameCount = 30;
		version++;
	}

	onMount(() => {
		const base = new URL('/data/', location.href).href;
		const c = new SearchClient();
		client = c;
		loadCollection(base)
			.then((col) => {
				items = col.items;
				byId = new Map(col.items.map((x) => [x.id, x]));
				browse();
			})
			.catch((e) => (error = e instanceof Error ? e.message : String(e)));
		c.initialize(base).catch((e) => (error = e instanceof Error ? e.message : String(e)));
		if (import.meta.env.DEV) {
			// e2e/demo: search with an item's stored embedding without going through the viewer.
			(globalThis as { __app?: unknown }).__app = {
				similar: (id: string) => {
					const item = byId.get(id);
					if (item) similar(item);
				},
			};
		}
		return () => c.destroy();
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
			const { values } = await client.embed(q, ctl.signal);
			const { results } = await client.search(values, { limit: 60 }, ctl.signal);
			if (ctl.signal.aborted) return;
			const found = results.flatMap((r) => {
				const item = byId.get(r.id);
				return item ? [{ item, score: r.score }] : [];
			});
			elapsed = performance.now() - t0;
			lastQuery = label;
			hits = found;
			if (found.length === 0) {
				error = 'Nothing on the wall is close enough to that.';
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
			if (typing) (e.target as HTMLElement).blur();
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
				<p>{counts.video} films · {counts.audio} sounds · {counts.image} stills</p>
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
		<p class="caption" aria-live="polite">
			{#if error}
				<span class="err">{error}</span>
			{:else if lastQuery}
				<span class="mono">{hits.length}</span> on the wall for <em>{lastQuery}</em>{#if elapsed != null}<span
						class="mono"
					>
						· {Math.round(elapsed)} ms</span
					>{/if}
			{:else}
				Drag to look around · scroll to zoom · drop a file to search with it
			{/if}
		</p>
	</form>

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
	.caption {
		margin: 8px 4px 0;
		text-align: center;
		font-size: 12px;
		color: var(--muted);
		text-shadow: 0 1px 3px #000;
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
