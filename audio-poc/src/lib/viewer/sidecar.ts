/**
 * The sidecar of a recording: its transcript and who speaks when, one JSON file next to the media.
 *
 * The shape is what an ASR + diarization pass gives (WhisperX-style segments with words and a speaker per segment);
 * the viewer derives from it the transcript lines and the speaker turns the workbench explorer shows.
 *
 * ```json
 * {
 *   "language": "sv",
 *   "speakers": { "SPEAKER_00": "Olof Palme" },
 *   "segments": [
 *     { "start": 0.0, "end": 4.2, "speaker": "SPEAKER_00", "text": "Mina damer och herrar ...",
 *       "words": [{ "start": 0.0, "end": 0.4, "text": "Mina" }] }
 *   ]
 * }
 * ```
 */
import type { Span } from './timeline';

export interface SidecarWord extends Span {
	text: string;
}

export interface SidecarSegment extends Span {
	text: string;
	speaker?: string | undefined;
	words?: SidecarWord[] | undefined;
}

export interface Sidecar {
	language?: string | undefined;
	/** Display names by speaker id; an id with no name is shown as it is. */
	speakers?: Record<string, string> | undefined;
	segments: SidecarSegment[];
}

/** A transcript line, as `TranscriptView` shows it. */
export interface TranscriptLine extends Span {
	key: string;
	text: string;
	speaker?: string | undefined;
	words?: SidecarWord[] | undefined;
}

/** A stretch in which one speaker talks, as `DiarizationTimeline` shows it. */
export interface SpeakerTurn extends Span {
	id: string;
	speaker: string;
}

export async function loadSidecar(url: string, signal?: AbortSignal): Promise<Sidecar> {
	const res = await fetch(url, { signal: signal ?? null });
	if (!res.ok) throw new Error(`The transcript could not be read (${res.status}).`);
	const data = (await res.json()) as Sidecar;
	if (!Array.isArray(data.segments)) throw new Error('The transcript has no segments.');
	return data;
}

/** A diarization id with no name reads as a person: SPEAKER_06 is "Speaker 7". */
const plain = (id: string) => {
	const m = /^SPEAKER_(\d+)$/.exec(id);
	return m ? `Speaker ${Number(m[1]) + 1}` : id;
};
const nameOf = (s: Sidecar, id: string | undefined) => (id ? (s.speakers?.[id] ?? plain(id)) : undefined);

/** The transcript lines, in time order; words keep their leading space so a line reads as the segment's text. */
export function transcriptLines(s: Sidecar): TranscriptLine[] {
	return [...s.segments]
		.sort((a, b) => a.start - b.start)
		.map((seg, i) => ({
			key: `${i}:${seg.start}`,
			start: seg.start,
			end: seg.end,
			text: seg.text.trim(),
			speaker: nameOf(s, seg.speaker),
			words: seg.words?.map((w, j) => ({ ...w, text: j === 0 ? w.text.trimStart() : ` ${w.text.trim()}` })),
		}));
}

/** Speaker turns: consecutive segments of one speaker merged when the gap between them is under `maxGap` seconds. */
export function speakerTurns(s: Sidecar, maxGap = 1): SpeakerTurn[] {
	const turns: SpeakerTurn[] = [];
	for (const seg of [...s.segments].sort((a, b) => a.start - b.start)) {
		const speaker = nameOf(s, seg.speaker);
		if (!speaker) continue;
		const last = turns.at(-1);
		if (last && last.speaker === speaker && seg.start - last.end < maxGap)
			last.end = Math.max(last.end, seg.end);
		else turns.push({ id: `${turns.length}`, speaker, start: seg.start, end: seg.end });
	}
	return turns;
}
