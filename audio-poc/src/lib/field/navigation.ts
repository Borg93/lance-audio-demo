/**
 * The camera over the field, with the Space's feel: the view eases 16% of the way to its target per frame, a fling
 * keeps going and decays by 0.88 per frame, the pointer tilts the field ±0.05 rad, and the field sinks back while it
 * moves fast. Positions are in layout units; `scale` turns them into px at the current zoom.
 */
import { clamp, orbitMatrix, screenToSphere, type Camera } from './math.ts';
import { CARD_W } from './layout.ts';

export const MIN_ZOOM = 0.18;
export const MAX_ZOOM = 2.5;
const FRAME_MS = 16.67;

export class Navigation {
	x = 0;
	y = 0;
	zoom = 0.55;
	target = { x: 0, y: 0, zoom: 0.55 };
	velocity = { x: 0, y: 0 };
	width = 1;
	height = 1;
	pitch = 0;
	yaw = 0;
	shift = 0;
	orbitTarget = { pitch: 0, yaw: 0 };
	/** A zoom around a screen point keeps the plane point under it there. */
	#anchor: { ux: number; uy: number; px: number; py: number } | null = null;
	#last = 0;

	resize(width: number, height: number) {
		this.width = Math.max(1, width);
		this.height = Math.max(1, height);
	}

	/** A layout unit in px at zoom 1: a card is 38% of the width (72% in portrait). */
	get cardScale(): number {
		const portrait = this.height > this.width;
		return (this.width * (portrait ? 0.72 : 0.38)) / CARD_W;
	}

	get scale(): number {
		return this.zoom * this.cardScale;
	}

	get k(): number {
		return Math.max(this.width, this.height) / 1728;
	}

	camera(): Camera {
		const P = 1200 * this.k;
		return {
			orbit: orbitMatrix(this.pitch, this.yaw),
			perspective: P,
			radius: 5000 * this.k,
			shift: this.shift,
		};
	}

	panBy(dxPx: number, dyPx: number) {
		const s = this.scale;
		this.target.x -= dxPx / s;
		this.target.y -= dyPx / s;
		this.x = this.target.x;
		this.y = this.target.y;
		this.#anchor = null;
	}

	fling(vxPx: number, vyPx: number) {
		const s = this.scale;
		this.velocity = { x: -vxPx / s, y: -vyPx / s };
	}

	stop() {
		this.velocity = { x: 0, y: 0 };
	}

	/** Zoom by `factor` around the screen point (px, py) (px from the top left). */
	zoomAt(factor: number, px: number, py: number) {
		const z = clamp(this.target.zoom * factor, MIN_ZOOM, MAX_ZOOM);
		const cam = this.camera();
		const [sx, sy] = screenToSphere(px - this.width / 2, py - this.height / 2, cam);
		const s = this.scale;
		this.#anchor = { ux: this.x + sx / s, uy: this.y + sy / s, px: sx, py: sy };
		this.target.zoom = z;
	}

	/** Centre on (x, y) at `zoom`. */
	goTo(x: number, y: number, zoom: number) {
		this.target = { x, y, zoom: clamp(zoom, MIN_ZOOM, MAX_ZOOM) };
		this.velocity = { x: 0, y: 0 };
		this.#anchor = null;
	}

	/** Tilt toward the pointer, ±0.05 rad. */
	pointAt(px: number, py: number) {
		this.orbitTarget = {
			pitch: -((py / this.height) * 2 - 1) * 0.05,
			yaw: ((px / this.width) * 2 - 1) * 0.05,
		};
	}

	/** One frame; returns whether anything is still moving. */
	step(now: number, reducedMotion = false): boolean {
		const dt = this.#last ? now - this.#last : FRAME_MS;
		this.#last = now;
		const f = clamp(dt / FRAME_MS, 0.2, 2);

		if (Math.abs(this.velocity.x) + Math.abs(this.velocity.y) > 0.05) {
			this.target.x += this.velocity.x * f;
			this.target.y += this.velocity.y * f;
			const decay = 0.88 ** f;
			this.velocity.x *= decay;
			this.velocity.y *= decay;
		} else this.velocity = { x: 0, y: 0 };

		const ease = reducedMotion ? 1 : 1 - 0.84 ** f;
		const before = { x: this.x, y: this.y, zoom: this.zoom };
		this.zoom = Math.exp(Math.log(this.zoom) + (Math.log(this.target.zoom) - Math.log(this.zoom)) * ease);
		if (this.#anchor) {
			// Keep the anchored plane point under the same screen point as the zoom eases.
			const s = this.scale;
			this.x = this.#anchor.ux - this.#anchor.px / s;
			this.y = this.#anchor.uy - this.#anchor.py / s;
			this.target.x = this.x;
			this.target.y = this.y;
			if (Math.abs(this.target.zoom - this.zoom) < 1e-4) this.#anchor = null;
		} else {
			this.x += (this.target.x - this.x) * ease;
			this.y += (this.target.y - this.y) * ease;
		}

		const orbitEase = reducedMotion ? 1 : 1 - 0.89 ** f;
		this.pitch += (this.orbitTarget.pitch - this.pitch) * orbitEase;
		this.yaw += (this.orbitTarget.yaw - this.yaw) * orbitEase;
		const P = 1200 * this.k;
		const speed = Math.hypot(this.x - before.x, this.y - before.y) / f;
		const shiftTarget = reducedMotion ? 0 : -0.095 * P * Math.tanh((speed * this.scale) / (0.065 * P));
		this.shift += (shiftTarget - this.shift) * orbitEase;

		return (
			Math.abs(this.x - before.x) + Math.abs(this.y - before.y) + 1000 * Math.abs(this.zoom - before.zoom) >
				0.09 ||
			Math.abs(this.velocity.x) + Math.abs(this.velocity.y) > 0 ||
			Math.abs(this.orbitTarget.pitch - this.pitch) + Math.abs(this.orbitTarget.yaw - this.yaw) > 2e-5 ||
			Math.abs(this.shift - shiftTarget) > 0.025
		);
	}
}
