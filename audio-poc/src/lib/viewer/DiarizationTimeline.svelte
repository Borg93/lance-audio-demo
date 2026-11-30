<script lang="ts">
	/**
	 * Who speaks when: one lane per speaker, their turns as bars on the recording's time axis, the playhead across
	 * all lanes, the speaker talking now lit. A turn pressed seeks to its start; a lane pressed seeks to that moment.
	 *
	 * Ported from the workbench explorer's DiarizationTimeline (whole-recording scope; a zoom to the shown window).
	 */
	import { formatClock } from './timeline';
	import type { SpeakerTurn } from './sidecar';

	let {
		turns,
		currentTime,
		duration,
		onseek,
		speakerColor,
	}: {
		turns: readonly SpeakerTurn[];
		currentTime: number;
		duration: number;
		onseek: (t: number) => void;
		speakerColor: (speaker: string) => string;
	} = $props();

	/** Every speaker, in order of first appearance. */
	const speakers = $derived.by(() => {
		const out: string[] = [];
		for (const t of turns) if (!out.includes(t.speaker)) out.push(t.speaker);
		return out;
	});
	const span = $derived(Math.max(duration, turns.at(-1)?.end ?? 0, 0.001));
	const active = $derived(turns.find((t) => currentTime >= t.start && currentTime < t.end)?.speaker ?? null);
	const pct = (t: number) => Math.min(100, Math.max(0, (t / span) * 100));
	const play = $derived(pct(currentTime));

	/** Seconds of speech per speaker, for the lane label. */
	const talk = $derived.by(() => {
		const m = new Map<string, number>();
		for (const t of turns) m.set(t.speaker, (m.get(t.speaker) ?? 0) + (t.end - t.start));
		return m;
	});

	function seekFrom(e: MouseEvent, lane: HTMLElement) {
		const r = lane.getBoundingClientRect();
		if (r.width > 0) onseek(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * span);
	}
</script>

{#if turns.length > 0}
	<div class="lanes" role="group" aria-label="Speaker timeline">
		{#each speakers as speaker (speaker)}
			{@const c = speakerColor(speaker)}
			<div class={['row', speaker === active && 'active']}>
				<div class="who">
					<span
						class="dot"
						style:background={c}
						style:box-shadow={speaker === active ? `0 0 8px ${c}` : 'none'}
					></span>
					<span class="name" title={speaker}>{speaker}</span>
					<span class="talk mono">{formatClock(talk.get(speaker) ?? 0)}</span>
				</div>
				<div class="lane" role="presentation" onclick={(e) => seekFrom(e, e.currentTarget)}>
					{#each turns as t (t.id)}
						{#if t.speaker === speaker}
							{@const left = pct(t.start)}
							<button
								type="button"
								class={['turn', currentTime >= t.start && currentTime < t.end && 'now']}
								style:left="{left}%"
								style:width="{Math.max(0.4, pct(t.end) - left)}%"
								style:background={c}
								title={`${speaker} · ${formatClock(t.start)} → ${formatClock(t.end)}`}
								aria-label={`${speaker} from ${formatClock(t.start)} to ${formatClock(t.end)}`}
								onclick={(e) => {
									e.stopPropagation();
									onseek(t.start);
								}}
							></button>
						{/if}
					{/each}
					<div class="head" style:left="{play}%"></div>
				</div>
			</div>
		{/each}
	</div>
{/if}

<style>
	.lanes {
		display: flex;
		flex-direction: column;
		gap: 4px;
		padding: 8px 10px;
	}
	.row {
		display: grid;
		grid-template-columns: 150px minmax(0, 1fr);
		gap: 10px;
		align-items: center;
	}
	.who {
		display: flex;
		align-items: center;
		gap: 6px;
		min-width: 0;
		font-size: 12px;
		color: var(--muted);
	}
	.active .who {
		color: var(--ink);
	}
	.dot {
		width: 8px;
		height: 8px;
		border-radius: 2px;
		flex: none;
	}
	.name {
		flex: 1;
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font-weight: 500;
	}
	.talk {
		font-size: 10px;
		color: var(--faint);
	}
	.lane {
		position: relative;
		height: 14px;
		border-radius: 3px;
		background: repeating-linear-gradient(90deg, #ffffff06 0 1px, transparent 1px 10%), #ffffff0a;
		overflow: hidden;
		cursor: pointer;
	}
	.active .lane {
		box-shadow: inset 0 0 0 1px #ffb34755;
	}
	.turn {
		position: absolute;
		top: 2px;
		bottom: 2px;
		padding: 0;
		border: 0;
		border-radius: 2px;
		opacity: 0.55;
		cursor: pointer;
	}
	.turn:hover {
		opacity: 0.85;
	}
	.turn.now {
		opacity: 1;
		box-shadow: 0 0 8px currentColor;
	}
	.head {
		position: absolute;
		top: 0;
		bottom: 0;
		width: 2px;
		margin-left: -1px;
		background: var(--phosphor);
		box-shadow: 0 0 6px var(--phosphor);
		pointer-events: none;
	}
</style>
