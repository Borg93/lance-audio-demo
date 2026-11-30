/**
 * The collection: the three manifests the Space ships (images, audio, video), turned into items in index order.
 *
 * The rows of the three float16 indexes are concatenated in this same order (images, then audio, then video), so an
 * item's position in `loadCollection().items` is its row in the joined embedding matrix.
 */
import type { AudioItem, ImageItem, Item, VideoItem } from './types';

export const DIMENSIONS = 768;

interface Manifest<A> {
	dimensions: number;
	count?: number;
	dtype: 'float16';
	normalized: boolean;
	embedding_file: string;
	assets: A[];
}

interface ImageAsset {
	catalog_id: string;
	url: string;
	description?: string;
	photographer_description?: string;
	category?: string;
	photo_page?: string;
	dominant_color?: string;
	aspect_ratio: number;
}

interface AudioAsset {
	id: string;
	local_file?: string;
	url?: string | null;
	description: string;
	duration_seconds: number;
	source?: string;
	waveform?: number[];
	clip_end_seconds?: number | null;
}

interface VideoAsset {
	id: string;
	url: string;
	poster: string;
	description: string;
	topic?: string;
	source?: string;
	width: number;
	height: number;
	duration_seconds: number;
	sidecar?: string;
}

export interface Collection {
	items: Item[];
	/** One entry per index file, in row order. */
	indexes: { filename: string; count: number }[];
	/** Set for an archive export: several int8 vector sets ("legs") over the same rows, one row per item. */
	archive?: { dimensions: number; legs: string[]; scoreFloor: number } | undefined;
}

/** The archive export (scripts/eg2/export_static.py): `meta.json` + `rows.json` + one `<leg>.i8` per vector set. */
interface ArchiveMeta {
	count: number;
	dim: number;
	quant: 'int8';
	legs: string[];
	score_floor?: number;
	docs: { id: string; title: string; media: string }[];
}
interface ArchiveRows {
	doc: number[];
	/** Chunk id inside its recording; names the preview clip. */
	c: number[];
	/** Start and end on the recording's playlist, in seconds. */
	start: number[];
	end: number[];
}

/** On this archive a query that matches scores about 0.82 and one that matches nothing about 0.68 (measured 2026-11-30). */
export const ARCHIVE_SCORE_FLOOR = 0.72;

async function loadArchive(meta: ArchiveMeta, base: string, fetcher: typeof fetch): Promise<Collection> {
	const res = await fetcher(new URL('rows.json', base));
	if (!res.ok) throw new Error(`The rows.json manifest is unavailable (${res.status}).`);
	const rows = (await res.json()) as ArchiveRows;
	const stems = meta.docs.map((d) => d.media.split('/').at(-2) ?? d.id);
	const items = rows.doc.map((d, i): VideoItem => {
		const doc = meta.docs[d]!;
		const stem = stems[d]!;
		const start = rows.start[i]!;
		const end = rows.end[i]!;
		return {
			id: `${stem}:${rows.c[i]}`,
			type: 'video',
			title: doc.title,
			topic: 'Presskonferens',
			src: doc.media,
			poster: `${base}clips/${stem}/${rows.c[i]}.jpg`,
			preview: `${base}clips/${stem}/${rows.c[i]}.mp4`,
			aspectRatio: 5 / 4,
			durationSeconds: Math.max(0, end - start),
			duration: formatDuration(start),
			startSeconds: start,
			endSeconds: end,
			sidecar: `${base}sidecar/${stem}.json`,
			// The recording's page in the National Archives' own viewer: T0001646_00001 is volume T0001646.
			source: `https://sok.riksarkivet.se/bildvisning/${stem.split('_')[0]}`,
		};
	});
	return {
		items,
		indexes: [],
		archive: { dimensions: meta.dim, legs: meta.legs, scoreFloor: meta.score_floor ?? ARCHIVE_SCORE_FLOOR },
	};
}

/**
 * The absolute URL of the data folder, ending in `/`: this site's /data/ (the Space's demo set), or an archive
 * export elsewhere, such as a Hugging Face bucket (VITE_DATA_BASE at build time, or ?data= while developing).
 */
export function dataBase(): string {
	const wanted =
		(import.meta.env.DEV && new URLSearchParams(location.search).get('data')) ||
		(import.meta.env.VITE_DATA_BASE as string | undefined) ||
		'/data/';
	return new URL(wanted.endsWith('/') ? wanted : wanted + '/', location.href).href;
}

/** `m:ss`, or `h:mm:ss` from an hour. */
export function formatDuration(seconds: number): string {
	const s = Math.max(0, Math.floor(seconds));
	const m = Math.floor(s / 60);
	const ss = String(s % 60).padStart(2, '0');
	return m < 60 ? `${m}:${ss}` : `${Math.floor(m / 60)}:${String(m % 60).padStart(2, '0')}:${ss}`;
}

function resolve(path: string, base: string): string {
	return /^https?:\/\//.test(path) ? path : new URL(path, base).href;
}

/** Fetch the three manifests under `base` (an absolute URL ending in `/`) and build the items. */
export async function loadCollection(base: string, fetcher: typeof fetch = fetch): Promise<Collection> {
	// An archive export announces itself with a meta.json; the Space's demo data has three manifests instead.
	const metaRes = await fetcher(new URL('meta.json', base)).catch(() => null);
	if (metaRes?.ok) {
		const meta = (await metaRes.json()) as ArchiveMeta;
		if (Array.isArray(meta.legs) && meta.quant === 'int8') return loadArchive(meta, base, fetcher);
	}
	const read = async <A>(name: string): Promise<Manifest<A>> => {
		const res = await fetcher(new URL(name, base));
		if (!res.ok) throw new Error(`The ${name} manifest is unavailable (${res.status}).`);
		return res.json();
	};
	const [images, audio, video] = await Promise.all([
		read<ImageAsset>('images.json'),
		read<AudioAsset>('audio.json'),
		read<VideoAsset>('video.json'),
	]);

	const imageItems = images.assets.map((e): ImageItem => ({
		id: e.catalog_id,
		type: 'image',
		title: e.description || 'Unsplash photo',
		description: e.photographer_description || e.description,
		topic: e.category,
		thumbnail: `https://images.unsplash.com/${e.url}?fm=jpg&fit=max&w=640&h=640&q=90`,
		src: `https://images.unsplash.com/${e.url}?fm=jpg&fit=max&w=3840&h=3840&q=90`,
		aspectRatio: e.aspect_ratio,
		source: e.photo_page,
		color: e.dominant_color ? `#${e.dominant_color}` : undefined,
	}));
	const audioItems = audio.assets.map((t): AudioItem => ({
		id: t.id,
		type: 'audio',
		title: t.description,
		description: t.description,
		topic: 'Sounds',
		src: t.url ?? resolve(t.local_file ?? '', base),
		aspectRatio: 3 / 2,
		durationSeconds: t.duration_seconds,
		duration: formatDuration(t.duration_seconds),
		color: '#12363d',
		source: t.source,
		waveform: t.waveform,
		playbackEndSeconds: t.clip_end_seconds ?? undefined,
	}));
	const videoItems = video.assets.map((t): VideoItem => ({
		id: t.id,
		type: 'video',
		title: t.description,
		description: t.description,
		topic: t.topic,
		src: t.url,
		poster: resolve(t.poster, base),
		aspectRatio: t.width / t.height,
		durationSeconds: t.duration_seconds,
		duration: formatDuration(t.duration_seconds),
		source: t.source,
		sidecar: t.sidecar && resolve(t.sidecar, base),
	}));

	return {
		items: [...imageItems, ...audioItems, ...videoItems],
		indexes: [images, audio, video].map((m) => ({ filename: m.embedding_file, count: m.assets.length })),
	};
}
