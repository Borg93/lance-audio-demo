/**
 * Turning a dropped or chosen file into a query, as the Space does: an image as it is, a sound as 16 kHz mono (at
 * most a minute), a film as up to 32 frames about a second apart (at most 720 px on the long side).
 */
import type { Query, VideoFrameData } from './types.ts';

export const SAMPLE_RATE = 16_000;
const MAX_AUDIO_SECONDS = 60;
const MAX_FRAMES = 32;
const MAX_SIDE = 720;

export type FileKind = 'image' | 'audio' | 'video';

export function kindOf(file: File): FileKind | null {
	if (file.type.startsWith('image/')) return 'image';
	if (file.type.startsWith('audio/')) return 'audio';
	if (file.type.startsWith('video/')) return 'video';
	const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
	if (['jpg', 'jpeg', 'png', 'webp', 'gif', 'avif'].includes(ext)) return 'image';
	if (['mp3', 'wav', 'ogg', 'flac', 'm4a', 'aac', 'opus'].includes(ext)) return 'audio';
	if (['mp4', 'webm', 'mov', 'mkv', 'ogv'].includes(ext)) return 'video';
	return null;
}

export async function decodeAudio(file: Blob, signal?: AbortSignal): Promise<Float32Array> {
	signal?.throwIfAborted();
	const buffer = await new OfflineAudioContext(1, 1, SAMPLE_RATE).decodeAudioData(await file.arrayBuffer());
	signal?.throwIfAborted();
	if (buffer.duration > MAX_AUDIO_SECONDS) throw new Error('Sound search takes clips up to 60 seconds.');
	const out = new Float32Array(buffer.length);
	for (let c = 0; c < buffer.numberOfChannels; c++) {
		const ch = buffer.getChannelData(c);
		for (let i = 0; i < out.length; i++) out[i]! += ch[i]! / buffer.numberOfChannels;
	}
	return out;
}

export async function decodeVideo(
	file: Blob,
	signal?: AbortSignal,
): Promise<{ frames: VideoFrameData[]; duration: number }> {
	const video = document.createElement('video');
	const url = URL.createObjectURL(file);
	video.muted = true;
	video.preload = 'auto';
	const when = (event: string, start: () => void) =>
		new Promise<void>((resolve, reject) => {
			signal?.throwIfAborted();
			const timer = setTimeout(() => done(new Error('Could not decode this film.')), 15_000);
			const ok = () => done();
			const bad = () => done(new Error('Could not decode this film.'));
			const abort = () => done(new DOMException('Aborted', 'AbortError'));
			function done(err?: Error) {
				clearTimeout(timer);
				video.removeEventListener(event, ok);
				video.removeEventListener('error', bad);
				signal?.removeEventListener('abort', abort);
				if (err) reject(err);
				else resolve();
			}
			video.addEventListener(event, ok, { once: true });
			video.addEventListener('error', bad, { once: true });
			signal?.addEventListener('abort', abort, { once: true });
			start();
		});
	try {
		await when('loadeddata', () => {
			video.src = url;
			video.load();
		});
		const duration = video.duration;
		if (!Number.isFinite(duration) || duration <= 0) throw new Error('This film has no readable length.');
		const scale = Math.min(1, MAX_SIDE / Math.max(video.videoWidth, video.videoHeight));
		const canvas = document.createElement('canvas');
		canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
		canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
		const ctx = canvas.getContext('2d', { willReadFrequently: true });
		if (!ctx) throw new Error('Film frames cannot be read in this browser.');
		const count = Math.max(1, Math.min(MAX_FRAMES, Math.floor(duration)));
		const frames: VideoFrameData[] = [];
		for (let i = 0; i < count; i++) {
			const t = ((i + 0.5) / count) * duration;
			await when('seeked', () => (video.currentTime = t));
			ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
			const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height);
			frames.push({ data, width, height, timestamp: t });
		}
		return { frames, duration };
	} finally {
		video.removeAttribute('src');
		video.load();
		URL.revokeObjectURL(url);
	}
}

export async function queryFromFile(file: File, signal?: AbortSignal): Promise<Query> {
	const kind = kindOf(file);
	if (kind === 'image') return { type: 'image', image: file };
	if (kind === 'audio') return { type: 'audio', audio: await decodeAudio(file, signal) };
	if (kind === 'video') return { type: 'video', video: await decodeVideo(file, signal) };
	throw new Error('Drop an image, a sound or a film.');
}
