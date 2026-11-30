<script lang="ts">
	/**
	 * A recording's transcript, synced to its playhead: every line in order with its speaker, the line being spoken
	 * marked and kept in view, the word under the playhead lit, and a line pressed seeks there. `caption` is the band
	 * over a fullscreen video: the line being spoken, alone.
	 *
	 * Ported from the workbench explorer's TranscriptView; follows the playhead unless the reader scrolled in the
	 * last four seconds.
	 */
	import { formatClock, spanAt } from './timeline';
	import type { TranscriptLine } from './sidecar';

	let {
		lines,
		currentTime,
		onseek,
		speakerColor,
		terms = new Set<string>(),
		variant = 'panel',
		empty = 'No transcript for this recording.',
	}: {
		lines: readonly TranscriptLine[];
		currentTime: number;
		onseek: (t: number) => void;
		/** The CSS colour of a speaker, so the transcript and the speaker lanes agree. */
		speakerColor?: ((speaker: string) => string) | undefined;
		/** Lowercased words to mark as matches of the search. */
		terms?: ReadonlySet<string> | undefined;
		variant?: 'panel' | 'caption' | undefined;
		empty?: string | undefined;
	} = $props();

	const current = $derived(spanAt(lines, currentTime));
	const currentLine = $derived(current >= 0 ? lines[current] : undefined);
	const currentWord = $derived(
		currentLine?.words && currentTime < currentLine.end ? spanAt(currentLine.words, currentTime) : -1,
	);

	function parts(text: string) {
		const m = /^(\s*)([\s\S]*?)(\s*)$/.exec(text);
		return { lead: m?.[1] ?? '', core: m?.[2] ?? text, trail: m?.[3] ?? '' };
	}
	const normalize = (w: string) => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '').toLowerCase();

	let scroller = $state<HTMLDivElement | null>(null);
	let readerScrolledAt = 0;
	const READER_HOLD_MS = 4000;
	const readerScrolled = () => (readerScrolledAt = performance.now());

	$effect(() => {
		const el = scroller;
		const i = current;
		if (el === null || i < 0 || variant !== 'panel') return;
		if (performance.now() - readerScrolledAt < READER_HOLD_MS) return;
		const line = el.querySelector<HTMLElement>(`[data-line="${i}"]`);
		if (!line) return;
		const top = line.offsetTop;
		const bottom = top + line.offsetHeight;
		if (top >= el.scrollTop && bottom <= el.scrollTop + el.clientHeight) return;
		el.scrollTo({ top: Math.max(0, top - el.clientHeight / 3), behavior: 'smooth' });
	});
</script>

{#snippet words(line: TranscriptLine, isCurrent: boolean)}
	{#if line.words && line.words.length > 0}
		{#each line.words as word, w (`${word.start}:${w}`)}
			{@const p = parts(word.text)}
			{p.lead}<span
				class={['word', isCurrent && w === currentWord && 'now', terms.has(normalize(p.core)) && 'match']}>{p.core}</span
			>{p.trail}
		{/each}
	{:else}
		{line.text}
	{/if}
{/snippet}

{#if variant === 'caption'}
	{#if currentLine}
		<p class="caption" aria-live="off">{@render words(currentLine, true)}</p>
	{/if}
{:else}
	<div
		bind:this={scroller}
		class="transcript"
		role="region"
		aria-label="Transcript"
		onwheel={readerScrolled}
		ontouchmove={readerScrolled}
	>
		{#if lines.length === 0}
			<p class="empty">{empty}</p>
		{:else}
			<ol>
				{#each lines as line, i (line.key)}
					{@const isCurrent = i === current}
					<li data-line={i}>
						<button
							type="button"
							class={['line', isCurrent && 'current']}
							aria-current={isCurrent ? 'true' : undefined}
							title={`Play from ${formatClock(line.start)}`}
							onclick={() => onseek(line.start)}
						>
							<span class="clock mono">{formatClock(line.start)}</span>
							<span class="body">
								{#if line.speaker}
									<span class="speaker" style:color={speakerColor?.(line.speaker)}>{line.speaker}</span>
								{/if}
								<span class="text">{@render words(line, isCurrent)}</span>
							</span>
						</button>
					</li>
				{/each}
			</ol>
		{/if}
	</div>
{/if}

<style>
	.transcript {
		position: relative;
		min-height: 0;
		overflow-x: hidden;
		overflow-y: auto;
		scrollbar-color: var(--line) transparent;
	}
	ol {
		list-style: none;
		margin: 0;
		padding: 6px;
		display: flex;
		flex-direction: column;
		gap: 2px;
	}
	.line {
		display: grid;
		grid-template-columns: auto minmax(0, 1fr);
		gap: 12px;
		align-items: baseline;
		width: 100%;
		text-align: left;
		padding: 7px 10px;
		border: 0;
		border-radius: 8px;
		background: transparent;
		color: var(--muted);
		line-height: 1.55;
		cursor: pointer;
		transition:
			background 120ms,
			color 120ms;
	}
	.line:hover {
		background: #ffffff08;
	}
	.line.current {
		background: var(--phosphor-soft);
		color: var(--ink);
	}
	.clock {
		font-size: 11px;
		color: var(--faint);
	}
	.current .clock {
		color: var(--phosphor);
	}
	.body {
		min-width: 0;
		overflow-wrap: anywhere;
	}
	.speaker {
		display: block;
		font-size: 11px;
		font-weight: 600;
		letter-spacing: 0.04em;
		text-transform: uppercase;
		margin-bottom: 1px;
	}
	.word {
		border-radius: 3px;
	}
	.word.now {
		background: var(--phosphor);
		color: var(--phosphor-ink);
		box-shadow: 0 0 10px #ffb34766;
	}
	.word.match {
		text-decoration: underline 2px var(--phosphor);
		text-underline-offset: 3px;
	}
	.empty {
		margin: 0;
		padding: 14px;
		color: var(--faint);
		font-size: 12px;
	}
	.caption {
		margin: 0;
		text-align: center;
		font-size: 19px;
		line-height: 1.6;
		text-wrap: balance;
		text-shadow: 0 1px 2px #000;
	}
</style>
