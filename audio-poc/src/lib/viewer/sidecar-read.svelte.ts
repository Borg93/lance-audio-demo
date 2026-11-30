/**
 * A sidecar being read: `current` once it has arrived, `error` if it could not be read. One read per URL; the viewer
 * derives a new one when the item changes, so no effect has to reset anything.
 */
import { loadSidecar, type Sidecar } from './sidecar.ts';

export class SidecarRead {
	current = $state.raw<Sidecar | null>(null);
	error = $state<string | null>(null);
	readonly pending: boolean;

	constructor(url: string | undefined) {
		this.pending = Boolean(url);
		if (!url) return;
		loadSidecar(url).then(
			(s) => (this.current = s),
			(e: unknown) => (this.error = e instanceof Error ? e.message : String(e)),
		);
	}
}
