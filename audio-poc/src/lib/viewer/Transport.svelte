<script lang="ts">
	/**
	 * Play/pause, the scrubber with the waveform under it, the clock, the speed and mute. Controlled: every value is
	 * the media element's own, bound by the holder, as in the workbench's MediaTransport.
	 */
	import { Pause, Play, Volume2, VolumeX } from '@lucide/svelte';
	import { formatClock } from './timeline';

	let {
		currentTime = $bindable(0),
		duration,
		paused = $bindable(true),
		muted = $bindable(false),
		playbackRate = $bindable(1),
		waveform,
		mark,
		noun = 'recording',
	}: {
		currentTime?: number | undefined;
		duration: number;
		paused?: boolean | undefined;
		muted?: boolean | undefined;
		playbackRate?: number | undefined;
		/** Peak values in [0, 1] across the recording, drawn under the scrubber. */
		waveform?: readonly number[] | undefined;
		noun?: string | undefined;
		/** A stretch to point out on the scrubber (the moment a search hit is about), in seconds. */
		mark?: { start: number; end: number } | undefined;
	} = $props();

	const markStyle = $derived.by(() => {
		if (!mark || !known) return null;
		const left = Math.max(0, Math.min(1, mark.start / duration));
		const width = Math.max(0.004, Math.min(1 - left, (mark.end - mark.start) / duration));
		return { left: `${left * 100}%`, width: `${width * 100}%` };
	});

	const known = $derived(Number.isFinite(duration) && duration > 0);
	const frac = $derived(known ? Math.min(1, currentTime / duration) : 0);
	const SPEEDS = [1, 1.25, 1.5, 2, 0.5, 0.75];
	const nextSpeed = $derived(SPEEDS[(SPEEDS.indexOf(playbackRate) + 1) % SPEEDS.length] ?? 1);

	let bar = $state<HTMLDivElement | null>(null);
	let dragging = false;

	function seekAt(clientX: number) {
		if (!bar || !known) return;
		const r = bar.getBoundingClientRect();
		currentTime = Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * duration;
	}

	function onkeydown(e: KeyboardEvent) {
		const d = e.key === 'ArrowRight' ? 5 : e.key === 'ArrowLeft' ? -5 : 0;
		if (!d || !known) return;
		e.preventDefault();
		currentTime = Math.min(duration, Math.max(0, currentTime + d));
	}

	const bars = $derived.by(() => {
		const w = waveform ?? [];
		const n = 120;
		if (w.length === 0) return [];
		return Array.from({ length: n }, (_, i) => w[Math.floor((i / n) * w.length)] ?? 0);
	});
</script>

<div class="transport">
	<button
		type="button"
		class="play"
		onclick={() => (paused = !paused)}
		aria-label={paused ? 'Play' : 'Pause'}
		title={paused ? 'Play (Space)' : 'Pause (Space)'}
	>
		{#if paused}<Play size={16} fill="currentColor" />{:else}<Pause size={16} fill="currentColor" />{/if}
	</button>

	<div
		bind:this={bar}
		class="scrub"
		role="slider"
		tabindex="0"
		aria-label={`Seek in the ${noun}`}
		aria-valuemin={0}
		aria-valuemax={Math.round(duration || 0)}
		aria-valuenow={Math.round(currentTime)}
		aria-valuetext={formatClock(currentTime)}
		{onkeydown}
		onpointerdown={(e) => {
			dragging = true;
			e.currentTarget.setPointerCapture(e.pointerId);
			seekAt(e.clientX);
		}}
		onpointermove={(e) => dragging && seekAt(e.clientX)}
		onpointerup={() => (dragging = false)}
		onpointercancel={() => (dragging = false)}
	>
		{#if bars.length}
			<div class="wave" aria-hidden="true">
				{#each bars as v, i (i)}
					<span style:height="{Math.max(6, v * 100)}%" class={[i / bars.length <= frac && 'past']}></span>
				{/each}
			</div>
		{:else}
			<div class="track"><div class="fill" style:width="{frac * 100}%"></div></div>
		{/if}
		{#if markStyle}<div class="mark" style:left={markStyle.left} style:width={markStyle.width}></div>{/if}
		<div class="head" style:left="{frac * 100}%"></div>
	</div>

	<span class="clock mono">{formatClock(currentTime)} / {known ? formatClock(duration) : '–:––'}</span>
	<button type="button" class="chip mono" onclick={() => (playbackRate = nextSpeed)} title="Playback speed"
		>{playbackRate}×</button
	>
	<button
		type="button"
		class="icon"
		onclick={() => (muted = !muted)}
		aria-label={muted ? 'Unmute' : 'Mute'}
		title={muted ? 'Unmute (M)' : 'Mute (M)'}
	>
		{#if muted}<VolumeX size={16} />{:else}<Volume2 size={16} />{/if}
	</button>
</div>

<style>
	.transport {
		display: flex;
		align-items: center;
		gap: 10px;
		padding: 8px 12px;
	}
	.play {
		display: grid;
		place-items: center;
		width: 34px;
		height: 34px;
		flex: none;
		border-radius: 50%;
		border: 1px solid #ffb34766;
		background: radial-gradient(circle at 35% 30%, #ffcf8a, var(--phosphor) 60%, #b86f10);
		color: var(--phosphor-ink);
		box-shadow: 0 0 14px #ffb34744;
		cursor: pointer;
	}
	.scrub {
		position: relative;
		flex: 1;
		height: 30px;
		cursor: pointer;
		touch-action: none;
	}
	.wave {
		position: absolute;
		inset: 0;
		display: flex;
		align-items: center;
		gap: 1px;
	}
	.wave span {
		flex: 1;
		border-radius: 1px;
		background: #8dffb433;
	}
	.wave span.past {
		background: var(--signal);
		box-shadow: 0 0 4px #8dffb455;
	}
	.track {
		position: absolute;
		left: 0;
		right: 0;
		top: 13px;
		height: 4px;
		border-radius: 2px;
		background: #ffffff14;
	}
	.mark {
		position: absolute;
		top: 9px;
		height: 12px;
		min-width: 4px;
		border-radius: 3px;
		background: #ffb45c40;
		box-shadow: inset 0 0 0 1px #ffb45c99;
		pointer-events: none;
	}
	.fill {
		height: 100%;
		border-radius: 2px;
		background: var(--phosphor);
	}
	.head {
		position: absolute;
		top: 2px;
		bottom: 2px;
		width: 2px;
		margin-left: -1px;
		background: var(--phosphor);
		box-shadow: 0 0 6px var(--phosphor);
	}
	.clock {
		font-size: 12px;
		color: var(--muted);
		white-space: nowrap;
	}
	.chip,
	.icon {
		border: 1px solid var(--line);
		background: #ffffff08;
		border-radius: 6px;
		padding: 4px 7px;
		font-size: 11px;
		cursor: pointer;
		color: var(--muted);
		display: grid;
		place-items: center;
	}
	.chip:hover,
	.icon:hover {
		color: var(--ink);
		border-color: var(--faint);
	}
</style>
