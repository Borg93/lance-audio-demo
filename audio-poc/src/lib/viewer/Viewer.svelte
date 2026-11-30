<script lang="ts">
	/**
	 * The opened item: the media in a television frame, the transport, and the views synced to the playhead that the
	 * item has (transcript, speakers), with its metadata and its score for the search.
	 *
	 * Follows the workbench explorer's player pane: one media element per item whose position the views read, a
	 * transcript line or a speaker turn pressed seeks there, Space plays, the arrows step five seconds, M mutes,
	 * F goes fullscreen, Escape closes, and [ / ] move to the previous or next hit.
	 */
	import type { Attachment } from 'svelte/attachments';
	import {
		ChevronLeft,
		ChevronRight,
		ExternalLink,
		Maximize2,
		Minimize2,
		RotateCcw,
		Search,
		X,
	} from '@lucide/svelte';
	import type { Item } from '#lib/search/types.ts';
	import { speakerTurns, transcriptLines } from './sidecar.ts';
	import { formatClock } from './timeline.ts';
	import { SidecarRead } from './sidecar-read.svelte.ts';
	import TranscriptView from './TranscriptView.svelte';
	import DiarizationTimeline from './DiarizationTimeline.svelte';
	import Transport from './Transport.svelte';

	let {
		item,
		score,
		position,
		total,
		query = '',
		onclose,
		onprev,
		onnext,
		onsimilar,
	}: {
		item: Item;
		score?: number | undefined;
		position?: number | undefined;
		total?: number | undefined;
		query?: string | undefined;
		onclose: () => void;
		onprev?: (() => void) | undefined;
		onnext?: (() => void) | undefined;
		/** Search with this item's own embedding. */
		onsimilar?: ((item: Item) => void) | undefined;
	} = $props();

	const plays = $derived(item.type === 'audio' || item.type === 'video');

	// ── the sidecar: transcript and speakers, when the item has one ──
	const read = $derived(new SidecarRead(item.type === 'video' ? item.sidecar : undefined));
	const sidecar = $derived(read.current);
	const sidecarError = $derived(read.error);
	const lines = $derived(sidecar ? transcriptLines(sidecar) : []);
	const turns = $derived(sidecar ? speakerTurns(sidecar) : []);
	const speakerOrder = $derived.by(() => {
		const out: string[] = [];
		for (const t of turns) if (!out.includes(t.speaker)) out.push(t.speaker);
		return out;
	});
	const speakerColor = (s: string) => `var(--spk-${Math.max(0, speakerOrder.indexOf(s)) % 8})`;
	const terms = $derived(
		new Set(
			query
				.toLowerCase()
				.split(/\s+/)
				.map((w) => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, ''))
				.filter((w) => w.length > 2),
		),
	);

	let tab = $state<'transcript' | 'speakers'>('transcript');

	/** What the source link says: the archive's own name for the recording when the link goes there. */
	const sourceLabel = $derived.by(() => {
		const m = /^https:\/\/sok\.riksarkivet\.se\/bildvisning\/([^/?#]+)/.exec(item.source ?? '');
		return m ? `Riksarkivet · ${m[1]}` : 'Source';
	});

	/** An archive hit is a moment of a longer recording: where it is, and what is said in it. */
	const moment = $derived(
		item.type === 'video' && item.startSeconds != null && item.endSeconds != null
			? { start: item.startSeconds, end: item.endSeconds }
			: undefined,
	);
	const momentText = $derived(
		moment
			? lines
					.filter((l) => l.end > moment.start + 0.05 && l.start < moment.end - 0.05)
					.map((l) => l.text)
					.join(' ')
			: '',
	);

	// ── the media element ──
	let currentTime = $state(0);
	let duration = $state(0);
	let paused = $state(true);
	let muted = $state(false);
	let playbackRate = $state(1);
	/** A playback failure, kept with the item it belongs to so a new item starts clean. */
	let failed = $state<{ id: string; message: string } | null>(null);
	const mediaError = $derived(failed?.id === item.id ? failed.message : null);

	/** A new item plays from its start: the attachment re-runs when the id changes. */
	const autoplay =
		(id: string): Attachment<HTMLMediaElement> =>
		(el) => {
			void id;
			const start = () => el.play().catch(() => (paused = true));
			if (el.readyState >= 1) start();
			else el.addEventListener('loadedmetadata', start, { once: true });
			return () => el.removeEventListener('loadedmetadata', start);
		};

	/**
	 * A recording served as an HLS playlist (the archive's films): hls.js where the browser cannot play it itself
	 * (Safari can), and the player opens at the moment the card shows.
	 */
	const isHls = $derived(item.type === 'video' && /\.m3u8(\?|$)/.test(item.src));
	const recording =
		(id: string): Attachment<HTMLVideoElement> =>
		(el) => {
			void id;
			if (item.type !== 'video') return;
			const at = item.startSeconds ?? 0;
			const src = item.src;
			let hls: { destroy(): void } | undefined;
			let gone = false;
			const jump = () => {
				if (at > 0) el.currentTime = at;
			};
			if (!isHls || el.canPlayType('application/vnd.apple.mpegurl')) {
				if (at > 0) el.addEventListener('loadedmetadata', jump, { once: true });
				if (isHls) el.src = src;
			} else {
				void import('hls.js').then(({ default: Hls }) => {
					if (gone) return;
					if (!Hls.isSupported()) {
						failed = { id, message: 'This browser cannot play the recording.' };
						return;
					}
					const h = new Hls({ startPosition: at });
					h.on(Hls.Events.ERROR, (_e, data) => {
						if (data.fatal) failed = { id, message: 'This film could not be played.' };
					});
					h.loadSource(src);
					h.attachMedia(el);
					hls = h;
				});
			}
			return () => {
				gone = true;
				el.removeEventListener('loadedmetadata', jump);
				hls?.destroy();
			};
		};

	const seekTo = (t: number) => {
		currentTime = t;
		paused = false;
	};

	// ── fullscreen ──
	let root = $state<HTMLDivElement | null>(null);
	let isFullscreen = $state(false);
	const toggleFullscreen = () => {
		if (document.fullscreenElement) void document.exitFullscreen();
		else void root?.requestFullscreen();
	};

	function onkeydown(e: KeyboardEvent) {
		if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) return;
		const t = e.target instanceof Element ? e.target : null;
		if (t?.closest('input, textarea, select')) return;
		const control = t?.closest('button, a, [role="slider"]') ?? null;
		const k = e.key;
		if (k === 'Escape' && !document.fullscreenElement) onclose();
		else if (k === 'f' || k === 'F') toggleFullscreen();
		else if (k === '[' && onprev) onprev();
		else if (k === ']' && onnext) onnext();
		else if (plays && (k === ' ' || k === 'k') && control === null) paused = !paused;
		else if (plays && k === 'ArrowRight' && control === null)
			currentTime = Math.min(duration || 0, currentTime + 5);
		else if (plays && k === 'ArrowLeft' && control === null) currentTime = Math.max(0, currentTime - 5);
		else if (plays && (k === 'm' || k === 'M')) muted = !muted;
		else return;
		e.preventDefault();
	}

	const waveform = $derived(item.type === 'audio' ? item.waveform : undefined);
	const kindLabel = $derived(item.type === 'video' ? 'Film' : item.type === 'audio' ? 'Sound' : 'Still');
</script>

<svelte:window {onkeydown} />
<svelte:document
	onfullscreenchange={() => (isFullscreen = root !== null && document.fullscreenElement === root)}
/>

<div class="scrim" role="presentation" onclick={onclose}></div>

<div
	bind:this={root}
	class={['viewer', isFullscreen && 'full']}
	role="dialog"
	aria-modal="true"
	aria-label={item.title}
>
	<header>
		<div class="meta-line">
			<span class="kind mono">{kindLabel}</span>
			{#if item.topic}<span class="topic">{item.topic}</span>{/if}
			{#if score != null}<span class="score mono" title="Similarity to the search"
					>{Math.round(score * 100)}%</span
				>{/if}
			{#if position != null && total}<span class="pos mono">{position + 1} / {total}</span>{/if}
		</div>
		<div class="actions">
			{#if onprev}<button class="icon" onclick={onprev} aria-label="Previous hit" title="Previous ([)"
				><ChevronLeft size={16} /></button
			>{/if}
			{#if onnext}<button class="icon" onclick={onnext} aria-label="Next hit" title="Next (])"
				><ChevronRight size={16} /></button
			>{/if}
			{#if onsimilar}<button
					class="icon"
					onclick={() => onsimilar(item)}
					aria-label="Find similar"
					title="Find similar"
				><Search size={15} /></button>{/if}
			<button
				class="icon"
				onclick={toggleFullscreen}
				aria-label={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
				title="Fullscreen (F)"
			>
				{#if isFullscreen}<Minimize2 size={15} />{:else}<Maximize2 size={15} />{/if}
			</button>
			<button class="icon" onclick={onclose} aria-label="Close" title="Close (Esc)"><X size={16} /></button>
		</div>
	</header>

	<div class="body">
		<div class="left">
			<div class="stage">
				<div class="tv">
					<div class="screen">
						{#if item.type === 'video'}
							<!-- svelte-ignore a11y_media_has_caption -->
							<video
								{@attach recording(item.id)}
								{@attach autoplay(item.id)}
								bind:currentTime
								bind:duration
								bind:paused
								bind:muted
								bind:playbackRate
								src={isHls ? undefined : item.src}
								poster={item.poster}
								crossorigin="anonymous"
								preload="auto"
								playsinline
								onerror={() => (failed = { id: item.id, message: 'This film could not be played.' })}
							></video>
						{:else if item.type === 'audio'}
							<audio
								{@attach autoplay(item.id)}
								bind:currentTime
								bind:duration
								bind:paused
								bind:muted
								bind:playbackRate
								src={item.src}
								preload="auto"
								onerror={() => (failed = { id: item.id, message: 'This sound could not be played.' })}
							></audio>
							<div class="scope" aria-hidden="true">
								{#each item.waveform ?? [] as v, i (i)}
									<span
										style:height="{Math.max(2, v * 92)}%"
										class={[
											duration > 0 && i / (item.waveform?.length ?? 1) <= currentTime / duration && 'past',
										]}
									></span>
								{/each}
							</div>
						{:else}
							<img src={item.src} alt={item.title} />
						{/if}
						<div class="glass" aria-hidden="true"></div>
						{#if isFullscreen && lines.length}
							<div class="caption-band">
								<TranscriptView {lines} {currentTime} onseek={seekTo} {terms} variant="caption" />
							</div>
						{/if}
					</div>
				</div>
				{#if mediaError}<p class="error">{mediaError}</p>{/if}
			</div>

			{#if plays}
				<Transport
					bind:currentTime
					bind:paused
					bind:muted
					bind:playbackRate
					{duration}
					{waveform}
					mark={moment}
					noun={item.type === 'video' ? 'film' : 'sound'}
				/>
			{/if}

			{#if !isFullscreen}
				<footer>
					<h2>{item.title}</h2>
					{#if moment}
						<div class="moment">
							<div class="moment-head">
								<span class="mono moment-range">{formatClock(moment.start)} – {formatClock(moment.end)}</span>
								<span class="moment-label">the moment you found</span>
								<button class="pill" onclick={() => seekTo(moment.start)} title="Play the moment again">
									<RotateCcw size={13} /> Replay
								</button>
								{#if onsimilar}<button class="pill" onclick={() => onsimilar(item)} title="Find moments like this one">
										<Search size={13} /> More like this
									</button>{/if}
							</div>
							{#if momentText}<p class="moment-text">{momentText}</p>{/if}
						</div>
					{/if}
					{#if item.description && item.description !== item.title}<p>{item.description}</p>{/if}
					{#if item.source}<a class="source" href={item.source} target="_blank" rel="noreferrer noopener"
							><ExternalLink size={13} />
							{sourceLabel}</a
						>{/if}
				</footer>
			{/if}
		</div>
		{#if !isFullscreen}
			<section class="synced">
				<div class="tabs" role="tablist">
					<button
						role="tab"
						aria-selected={tab === 'transcript'}
						class={[tab === 'transcript' && 'on']}
						onclick={() => (tab = 'transcript')}>Transcript</button
					>
					<button
						role="tab"
						aria-selected={tab === 'speakers'}
						class={[tab === 'speakers' && 'on']}
						onclick={() => (tab = 'speakers')}
					>
						Speakers {#if speakerOrder.length}<span class="count mono">{speakerOrder.length}</span>{/if}
					</button>
				</div>
				{#if sidecarError}
					<p class="note">{sidecarError}</p>
				{:else if tab === 'speakers'}
					{#if turns.length}
						<DiarizationTimeline {turns} {currentTime} {duration} onseek={seekTo} {speakerColor} />
						<TranscriptView {lines} {currentTime} onseek={seekTo} {speakerColor} {terms} />
					{:else}
						<p class="note">No speaker turns for this {item.type === 'video' ? 'film' : 'item'}.</p>
					{/if}
				{:else}
					<TranscriptView
						{lines}
						{currentTime}
						onseek={seekTo}
						{speakerColor}
						{terms}
						empty={read.pending && !sidecar && !sidecarError
							? 'Reading the transcript…'
							: 'No transcript for this item.'}
					/>
				{/if}
			</section>
		{/if}
	</div>
</div>

<style>
	@keyframes viewer-in {
		from {
			opacity: 0;
			translate: 0 14px;
			scale: 0.94;
			filter: blur(6px);
		}
	}
	@keyframes scrim-in {
		from {
			opacity: 0;
		}
	}
	.scrim {
		animation: scrim-in 220ms ease-out both;
		position: fixed;
		inset: 0;
		z-index: 30;
		background: radial-gradient(ellipse at 50% 45%, #0a0806c7, #030201eb);
		backdrop-filter: blur(10px) saturate(0.7);
	}
	.viewer {
		position: fixed;
		z-index: 31;
		inset: 3vh auto 3vh 50%;
		transform: translateX(-50%);
		width: min(980px, calc(100vw - 32px));
		display: flex;
		flex-direction: column;
		background: linear-gradient(180deg, #1c1813, #120f0b);
		border: 1px solid var(--line);
		border-radius: 16px;
		box-shadow:
			0 30px 80px #000c,
			inset 0 1px 0 #ffffff10;
		overflow: hidden;
		animation: viewer-in 280ms cubic-bezier(0.16, 1, 0.3, 1) both;
	}
	.viewer.full {
		inset: 0;
		transform: none;
		width: 100%;
		border-radius: 0;
	}
	header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
		padding: 10px 12px 8px 16px;
		border-bottom: 1px solid var(--line-soft);
	}
	.meta-line {
		display: flex;
		align-items: center;
		gap: 10px;
		min-width: 0;
		font-size: 12px;
		color: var(--muted);
	}
	.kind {
		color: var(--phosphor);
		letter-spacing: 0.12em;
		text-transform: uppercase;
		font-size: 11px;
	}
	.score {
		padding: 1px 6px;
		border-radius: 4px;
		background: var(--phosphor-soft);
		color: var(--phosphor);
	}
	.actions {
		display: flex;
		gap: 4px;
	}
	.icon {
		display: grid;
		place-items: center;
		width: 30px;
		height: 30px;
		border: 1px solid transparent;
		border-radius: 8px;
		background: transparent;
		color: var(--muted);
		cursor: pointer;
	}
	.icon:hover {
		color: var(--ink);
		border-color: var(--line);
		background: #ffffff08;
	}
	.stage {
		padding: 14px 16px 6px;
		flex: none;
	}
	.full .stage {
		flex: 1;
		display: grid;
		place-items: center;
	}
	/* The television: a moulded bezel around a curved, slightly rounded screen. */
	.tv {
		margin: 0 auto;
		width: min(100%, 78vh);
		padding: 14px;
		border-radius: 22px;
		background: linear-gradient(160deg, #3a3128, #1d1813 60%, #2a231b);
		box-shadow:
			inset 0 2px 0 #ffffff14,
			inset 0 -3px 8px #0008,
			0 10px 30px #0009;
	}
	.full .tv {
		width: min(96vw, 150vh);
	}
	.screen {
		position: relative;
		aspect-ratio: 4 / 3;
		border-radius: 18px / 22px;
		overflow: hidden;
		background: #050505;
		box-shadow: inset 0 0 40px #000;
	}
	.screen video,
	.screen img {
		width: 100%;
		height: 100%;
		object-fit: contain;
		display: block;
		background: #000;
		filter: saturate(0.85) contrast(1.05);
	}
	.glass {
		position: absolute;
		inset: 0;
		pointer-events: none;
		background:
			repeating-linear-gradient(0deg, #0000 0 2px, #0000002a 2px 3px),
			radial-gradient(120% 90% at 30% 20%, #ffffff14, transparent 45%),
			radial-gradient(100% 100% at 50% 50%, transparent 60%, #000a 100%);
		mix-blend-mode: normal;
	}
	.scope {
		position: absolute;
		inset: 16% 6%;
		display: flex;
		align-items: center;
		gap: 1px;
	}
	.scope span {
		flex: 1;
		background: #8dffb43a;
		border-radius: 1px;
	}
	.scope span.past {
		background: var(--signal);
		box-shadow: 0 0 6px #8dffb488;
	}
	.caption-band {
		position: absolute;
		left: 6%;
		right: 6%;
		bottom: 6%;
		padding: 10px 18px;
		border-radius: 10px;
		background: #000a;
	}
	.error {
		margin: 8px 0 0;
		text-align: center;
		color: var(--danger);
		font-size: 12px;
	}

	.body {
		display: flex;
		flex-direction: column;
		flex: 1;
		min-height: 0;
	}
	.left {
		display: flex;
		flex-direction: column;
		min-height: 0;
	}
	@media (min-width: 1000px) {
		.viewer:not(.full) {
			width: min(1360px, calc(100vw - 48px));
		}
		.viewer:not(.full) .body {
			display: grid;
			grid-template-columns: minmax(0, 1.45fr) minmax(340px, 1fr);
		}
		.viewer:not(.full) .synced {
			border-top: 0;
			border-left: 1px solid var(--line-soft);
		}
		.viewer:not(.full) footer {
			border-top: 0;
			max-height: none;
			flex: 1;
			/* Scroll inside the column on a short window, so the moment's text is never cut off. */
			min-height: 0;
		}
	}
	.full .body,
	.full .left {
		flex: 1;
	}
	.moment {
		margin-top: 10px;
		padding: 10px 12px;
		border-radius: 10px;
		background: #ffb45c0f;
		box-shadow: inset 0 0 0 1px #ffb45c2e;
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.moment-head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 6px 10px;
	}
	.moment-range {
		color: var(--phosphor);
		font-size: 12px;
	}
	.moment-label {
		color: var(--muted, #9a927f);
		font-size: 12px;
		flex: 1 1 auto;
	}
	.moment-text {
		margin: 0;
		font-size: 13px;
		line-height: 1.5;
		display: -webkit-box;
		-webkit-line-clamp: 5;
		line-clamp: 5;
		-webkit-box-orient: vertical;
		overflow: hidden;
	}
	.pill {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		padding: 4px 10px;
		border-radius: 999px;
		border: 1px solid var(--line);
		background: #ffffff0a;
		color: inherit;
		font: inherit;
		font-size: 12px;
		cursor: pointer;
	}
	.pill:hover {
		border-color: var(--phosphor);
	}
	.pill:focus-visible {
		outline: 2px solid var(--phosphor);
		outline-offset: 2px;
	}
	.synced {
		display: flex;
		flex-direction: column;
		min-height: 0;
		flex: 1;
		border-top: 1px solid var(--line-soft);
	}
	.synced :global(.transcript) {
		flex: 1;
	}
	.tabs {
		display: flex;
		gap: 4px;
		padding: 8px 10px 0;
	}
	.tabs button {
		border: 1px solid transparent;
		background: transparent;
		color: var(--muted);
		padding: 4px 10px;
		border-radius: 6px;
		font-size: 12px;
		cursor: pointer;
	}
	.tabs button.on {
		color: var(--ink);
		background: #ffffff0c;
		border-color: var(--line);
	}
	.count {
		margin-left: 4px;
		color: var(--phosphor);
		font-size: 11px;
	}
	.note {
		margin: 0;
		padding: 14px 16px;
		color: var(--faint);
		font-size: 12px;
	}
	footer {
		padding: 10px 16px 14px;
		border-top: 1px solid var(--line-soft);
		max-height: 22vh;
		overflow: auto;
	}
	footer h2 {
		margin: 0 0 4px;
		font-size: 14px;
		font-weight: 600;
	}
	footer p {
		margin: 0 0 6px;
		color: var(--muted);
		font-size: 12px;
		line-height: 1.5;
	}
	footer a {
		color: var(--phosphor);
		font-size: 12px;
	}
	footer a.source {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		margin-top: 10px;
		padding: 4px 10px;
		border: 1px solid var(--line);
		border-radius: 999px;
		text-decoration: none;
	}
	footer a.source:hover {
		border-color: var(--phosphor);
	}
</style>
