/**
 * The field's geometry, as in the Space: column-major 3×3 matrices, quaternions, and the wrap of the flat card plane
 * onto a sphere that bulges toward the viewer (centre at (0, 0, −R), the point under the view centre at z = 0).
 *
 * World units are screen pixels at z = 0, y pointing down. The camera sits at z = perspective looking down −Z.
 */

export type Mat3 = [number, number, number, number, number, number, number, number, number];
export type Quat = [number, number, number, number];

export interface Camera {
	/** Column-major rotation applied to the whole field (the mouse parallax). */
	orbit: Mat3;
	/** Focal distance in px; the camera is at z = perspective. */
	perspective: number;
	/** Radius of the sphere the field is wrapped on. */
	radius: number;
	/** Added to every z after the orbit: the field sinks back while it is flung. */
	shift: number;
}

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const sat = (v: number) => clamp(v, 0, 1);
export const smootherstep = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
export const easeOutQuart = (t: number) => 1 - (1 - t) ** 4;

/** Rotation from pitch (about X) and yaw (about Y). */
export function orbitMatrix(pitch: number, yaw: number): Mat3 {
	const cp = Math.cos(pitch);
	const sp = Math.sin(pitch);
	const cy = Math.cos(yaw);
	const sy = Math.sin(yaw);
	return [cy, sp * sy, -cp * sy, 0, cp, sp, sy, -sp * cy, cp * cy];
}

export function mulMat3Vec(m: Mat3, v: readonly [number, number, number]): [number, number, number] {
	return [
		m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
		m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
		m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
	];
}

export function transpose3(m: Mat3): Mat3 {
	return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

/** Same formula as the vertex shader's quaternion matrix. */
export function quatToMat3([x, y, z, w]: Quat): Mat3 {
	return [
		1 - 2 * (y * y + z * z),
		2 * (x * y + z * w),
		2 * (x * z - y * w),
		2 * (x * y - z * w),
		1 - 2 * (x * x + z * z),
		2 * (y * z + x * w),
		2 * (x * z + y * w),
		2 * (y * z - x * w),
		1 - 2 * (x * x + y * y),
	];
}

/** Quaternion product a·b (apply b, then a). */
export function quatMul(a: Quat, b: Quat): Quat {
	return [
		a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
		a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
		a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
		a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
	];
}

/** Shortest-path spherical interpolation. */
export function slerp(a: Quat, b: Quat, t: number): Quat {
	const k = sat(t);
	let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
	const sign = dot < 0 ? -1 : 1;
	dot = sat(Math.abs(dot));
	let wa = 1 - k;
	let wb = k;
	if (dot < 0.9995) {
		const th = Math.acos(dot);
		const s = Math.sin(th);
		wa = Math.sin((1 - k) * th) / s;
		wb = Math.sin(k * th) / s;
	}
	const r: Quat = [
		a[0] * wa + sign * b[0] * wb,
		a[1] * wa + sign * b[1] * wb,
		a[2] * wa + sign * b[2] * wb,
		a[3] * wa + sign * b[3] * wb,
	];
	const n = Math.hypot(...r);
	return [r[0] / n, r[1] / n, r[2] / n, r[3] / n];
}

/** A plane offset (px from the view centre) to its place on the sphere and the rotation turning +Z to its normal. */
export function sphereAt(dx: number, dy: number, R: number): { position: [number, number, number]; q: Quat } {
	const lon = dx / R;
	const lat = dy / R;
	const n = [Math.sin(lon) * Math.cos(lat), Math.sin(lat), Math.cos(lon) * Math.cos(lat)] as const;
	const raw = [-n[1], n[0], 0, 1 + n[2]] as const;
	const len = Math.hypot(...raw);
	const q: Quat = len > 1e-12 ? [raw[0] / len, raw[1] / len, 0, raw[3] / len] : [1, 0, 0, 0];
	return { position: [n[0] * R, n[1] * R, (n[2] - 1) * R], q };
}

/** A world point to screen px (the vertex shader's projection, y down). */
export function projectPoint(p: readonly [number, number, number], cam: Camera, W: number, H: number) {
	const v = mulMat3Vec(cam.orbit, p);
	v[2] += cam.shift;
	const depth = cam.perspective - v[2];
	return { x: W / 2 + (v[0] * cam.perspective) / depth, y: H / 2 + (v[1] * cam.perspective) / depth, depth };
}

/** A screen point (px from the centre) to plane coordinates on the sphere, by a ray–sphere hit (inverse of `sphereAt`). */
export function screenToSphere(px: number, py: number, cam: Camera): [number, number] {
	const inv = transpose3(cam.orbit);
	const origin = mulMat3Vec(inv, [0, 0, cam.perspective - cam.shift]);
	const dir = mulMat3Vec(inv, [px / cam.perspective, py / cam.perspective, -1]);
	const oc = [origin[0], origin[1], origin[2] + cam.radius] as const;
	const a = dir[0] ** 2 + dir[1] ** 2 + dir[2] ** 2;
	const b = 2 * (oc[0] * dir[0] + oc[1] * dir[1] + oc[2] * dir[2]);
	const c = oc[0] ** 2 + oc[1] ** 2 + oc[2] ** 2 - cam.radius * cam.radius;
	const disc = b * b - 4 * a * c;
	if (disc < 0) return [px, py];
	const t = (-b - Math.sqrt(disc)) / (2 * a);
	const hit = [origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t] as const;
	return [
		Math.atan2(hit[0], hit[2] + cam.radius) * cam.radius,
		Math.asin(clamp(hit[1] / cam.radius, -1, 1)) * cam.radius,
	];
}

/** FNV-1a of a string, to [0, 1]. */
export function hash01(s: string): number {
	let h = 2166136261;
	for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
	return (h >>> 0) / 4294967295;
}
