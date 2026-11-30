/**
 * The field renderer: every card a television set, drawn with TypeGPU on WebGPU in one instanced draw.
 *
 * The geometry and the glass are the Space's (its WebGL2 shaders ported to TypeGPU): a grid mesh per card bent onto
 * the field's sphere, rotated by the card's quaternion, orbited, sunk by the camera shift and projected by hand; the
 * screen glass refracts the picture per colour channel and reflects the studio HDR with a Fresnel term.
 *
 * The set is ours: a cabinet in wood, bakelite or seventies plastic with rounded edges, a convex 4:3 tube in a chrome
 * trim, and either a side panel (channel and volume knobs over a speaker grille) or a console front (grilles either
 * side of the tube). On the tube: barrel distortion, scanlines, phosphor tint, vignette, a slow hum bar and grain, snow
 * while the picture is on its way, and an amber lamp while the set plays.
 *
 * Performance: the cabinet's rounded edge is lit from an analytic gradient (no extra distance evaluations), the cards
 * are drawn back to front with blending and no depth buffer, and the per-card data is written as one typed array.
 */
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Camera } from './math.ts';

export const MAX_CARDS = 1200;
export const LAYER_W = 320;
export const LAYER_H = 240;
export const LAYERS = 224;
/** Cabinet proportions: a 4:3 tube plus a side panel. */
export const CABINET_ASPECT = 700 / 489;
const GRID_X = 16;
const GRID_Y = 10;
const VERTICES = GRID_X * GRID_Y * 6;
const FLOATS_PER_CARD = 24;
/** Materials: walnut, teak, black bakelite, burnt orange, avocado. */
export const MATERIALS = 5;

/**
 * One card, all vec4s, packed by the CPU as 24 floats.
 * - rect: centre x, y and size w, h (world px)
 * - quat: rotation (x, y, z, w)
 * - info: z, picture layer (0 = snow), opacity, hover 0..1
 * - look: style (0 side panel, 1 console), material 0..4, seed 0..1, live 0..1 (the lamp)
 * - glass: sphere radius (0 = the field's), lens 0..1, chromatic dispersion 0..1, unused
 * - spare: unused (keeps the stride a multiple of 16 bytes for later fields)
 */
export const CardData = d.struct({
	rect: d.vec4f,
	quat: d.vec4f,
	info: d.vec4f,
	look: d.vec4f,
	glass: d.vec4f,
	spare: d.vec4f,
});

const FrameData = d.struct({
	orbit: d.mat3x3f,
	viewport: d.vec2f,
	perspective: d.f32,
	radius: d.f32,
	shift: d.f32,
	time: d.f32,
});

export interface CardInstance {
	x: number;
	y: number;
	z: number;
	w: number;
	h: number;
	q: readonly [number, number, number, number];
	layer: number;
	opacity: number;
	hover: number;
	style: number;
	material: number;
	seed: number;
	live: number;
	lens: number;
	dispersion: number;
	/** The card's own bulge radius (0: the field's); a huge one draws it flat. */
	sphereRadius: number;
}

export interface FieldRenderer {
	readonly root: TgpuRoot;
	resize(width: number, height: number): void;
	/** Upload a 4:3 picture (LAYER_W × LAYER_H) into a layer. */
	upload(
		layer: number,
		source: ImageBitmap | OffscreenCanvas | HTMLCanvasElement | HTMLVideoElement,
		/** Top-left corner of the LAYER_W × LAYER_H window to copy out of a larger source. */
		origin?: readonly [number, number],
	): void;
	render(
		cards: readonly CardInstance[],
		count: number,
		camera: Camera,
		viewportW: number,
		viewportH: number,
		time: number,
	): void;
	destroy(): void;
}

const CORNERS = tgpu.const(d.arrayOf(d.vec2f, 6), [
	d.vec2f(0, 0),
	d.vec2f(1, 0),
	d.vec2f(0, 1),
	d.vec2f(0, 1),
	d.vec2f(1, 0),
	d.vec2f(1, 1),
]);

const quatMatrix = (q: d.v4f) => {
	'use gpu';
	const a = q.xyz;
	const w = q.w;
	return d.mat3x3f(
		d.vec3f(1 - 2 * (a.y * a.y + a.z * a.z), 2 * (a.x * a.y + a.z * w), 2 * (a.x * a.z - a.y * w)),
		d.vec3f(2 * (a.x * a.y - a.z * w), 1 - 2 * (a.x * a.x + a.z * a.z), 2 * (a.y * a.z + a.x * w)),
		d.vec3f(2 * (a.x * a.z + a.y * w), 2 * (a.y * a.z - a.x * w), 1 - 2 * (a.x * a.x + a.y * a.y)),
	);
};

/** Signed distance to a rounded rectangle of half-size `half` and corner radius `r`. */
const roundRect = (p: d.v2f, half: d.v2f, r: number) => {
	'use gpu';
	const q = std.abs(p) - half + r;
	return std.length(std.max(q, d.vec2f(0))) + std.min(std.max(q.x, q.y), 0) - r;
};

/** The outward unit gradient of `roundRect`, without evaluating it again. */
const roundRectNormal = (p: d.v2f, half: d.v2f, r: number) => {
	'use gpu';
	const q = std.abs(p) - half + r;
	let g = d.vec2f(std.select(0, 1, q.x > q.y), std.select(1, 0, q.x > q.y));
	if (q.x > 0 || q.y > 0) {
		g = std.normalize(std.max(q, d.vec2f(0)) + 0.0001);
	}
	const s = std.select(d.vec2f(-1), d.vec2f(1), std.ge(p, d.vec2f(0)));
	return g * s;
};

const hash21 = (p: d.v2f) => {
	'use gpu';
	return std.fract(std.sin(std.dot(p, d.vec2f(12.9898, 78.233))) * 43758.5453);
};

const valueNoise = (p: d.v2f) => {
	'use gpu';
	const i = std.floor(p);
	const f = std.fract(p);
	const u = f * f * (3 - f * 2);
	const a = hash21(i);
	const b = hash21(i + d.vec2f(1, 0));
	const c = hash21(i + d.vec2f(0, 1));
	const e = hash21(i + d.vec2f(1, 1));
	return std.mix(std.mix(a, b, u.x), std.mix(c, e, u.x), u.y);
};

/** The cabinet's surface colour (linear) at cabinet-relative point `q` (in cabinet heights). */
const cabinetColor = (material: number, q: d.v2f, seed: number) => {
	'use gpu';
	// Wood: long grain along x with slow wobble and fine pores.
	const warp = valueNoise(d.vec2f(q.x * 1.3 + seed * 17, q.y * 9)) * 2.4;
	const rings = std.fract((q.y + warp * 0.12) * 26 + seed * 3);
	const grain = std.smoothstep(0, 0.5, rings) * std.smoothstep(1, 0.5, rings);
	const pores = valueNoise(d.vec2f(q.x * 90, q.y * 14) + seed * 31);
	const wood = 0.78 + 0.22 * grain - 0.08 * pores;
	let c = d.vec3f(0.085, 0.048, 0.03) * wood;
	if (material > 0.5) {
		c = d.vec3f(0.15, 0.082, 0.045) * wood;
	}
	if (material > 1.5) {
		c = d.vec3f(0.022, 0.02, 0.019) * (0.95 + 0.05 * pores);
	}
	if (material > 2.5) {
		c = d.vec3f(0.12, 0.05, 0.022) * (0.97 + 0.03 * pores);
	}
	if (material > 3.5) {
		c = d.vec3f(0.055, 0.06, 0.032) * (0.97 + 0.03 * pores);
	}
	return c;
};

export async function createFieldRenderer(
	canvas: HTMLCanvasElement,
	environment: { width: number; height: number; pixels: Uint8Array<ArrayBuffer> },
): Promise<FieldRenderer> {
	const root = await tgpu.init({ adapter: { powerPreference: 'high-performance' } });
	const context = root.configureContext({ canvas, alphaMode: 'premultiplied' });

	const cards = root.createReadonly(d.arrayOf(CardData, MAX_CARDS));
	const frame = root.createUniform(FrameData);

	const pictures = root
		.createTexture({ size: [LAYER_W, LAYER_H, LAYERS], format: 'rgba8unorm' })
		.$usage('sampled', 'render');
	const picturesView = pictures.createView(d.texture2dArray(d.f32));

	const env = root
		.createTexture({ size: [environment.width, environment.height], format: 'rgba8unorm' })
		.$usage('sampled');
	env.write(environment.pixels);
	const envView = env.createView(d.texture2d(d.f32));

	const smooth = root.createSampler({
		magFilter: 'linear',
		minFilter: 'linear',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
	});
	const envSampler = root.createSampler({
		magFilter: 'linear',
		minFilter: 'linear',
		addressModeU: 'repeat',
		addressModeV: 'clamp-to-edge',
	});

	/** The studio around the wall, equirectangular RGBE, rotated −2 rad about Y as in the Space; kept dim. */
	const environmentColor = (ray: d.v3f) => {
		'use gpu';
		const c = std.cos(-2.0);
		const s = std.sin(-2.0);
		const r = d.vec3f(ray.x * c - ray.z * s, ray.y, ray.x * s + ray.z * c);
		const uv = d.vec2f(
			std.atan2(r.z, r.x) / 6.2831853 + 0.5,
			std.asin(std.clamp(r.y, -1, 1)) / 3.14159265 + 0.5,
		);
		const rgbe = std.textureSampleLevel(envView.$, envSampler.$, uv, 0);
		const hdr = rgbe.xyz * std.exp2(rgbe.w * 255 - 128) * (255 / 256);
		// Soft-clip: the studio lamps are far above 1 and would read as white blotches.
		return (hdr / (hdr + 0.6)) * 0.9;
	};

	const pictureAt = (uv: d.v2f, layer: number) => {
		'use gpu';
		const u = std.clamp(uv, d.vec2f(0.002), d.vec2f(0.998));
		return std.pow(std.textureSampleLevel(picturesView.$, smooth.$, u, layer, 0).xyz, d.vec3f(2.2));
	};

	const pipeline = root.createRenderPipeline({
		vertex: ({ $vertexIndex: vid, $instanceIndex: iid }) => {
			'use gpu';
			const card = cards.$[iid]!;
			const cell = std.intdiv(vid, 6);
			const corner = CORNERS.$[vid % 6]!;
			const gx = d.f32(cell % GRID_X);
			const gy = d.f32(std.intdiv(cell, GRID_X));
			const vertex = (d.vec2f(gx, gy) + corner) / d.vec2f(GRID_X, GRID_Y) - 0.5;
			const local = vertex * card.rect.zw;
			const radius = std.select(frame.$.radius, card.glass.x, card.glass.x > 0);
			const bulge =
				-std.dot(local, local) / (std.sqrt(std.max(radius * radius - std.dot(local, local), 1)) + radius);
			const model = quatMatrix(card.quat);
			let world = frame.$.orbit * (model * d.vec3f(local, bulge) + d.vec3f(card.rect.xy, card.info.x));
			world.z += frame.$.shift;
			const P = frame.$.perspective;
			const depth = P - world.z;
			const near = std.max(1, P * 0.05);
			const far = d.f32(30000);
			return {
				$position: d.vec4f(
					((world.x * P) / frame.$.viewport.x) * 2,
					((-world.y * P) / frame.$.viewport.y) * 2,
					(far * (depth - near)) / (far - near),
					depth,
				),
				uv: vertex + 0.5,
				world: d.vec3f(world),
				card: iid,
			};
		},
		fragment: ({ uv, world, card: iid }) => {
			'use gpu';
			const card = cards.$[iid]!;
			const size = card.rect.zw;
			const half = size * 0.5;
			const p = (uv - 0.5) * size;
			const h = size.y;
			const time = frame.$.time;
			const style = card.look.x;
			const seed = card.look.z;
			const live = card.look.w;

			// ── silhouette of the cabinet ──
			const cabR = h * 0.07;
			const dOuter = roundRect(p, half, cabR);
			const aa = std.max(std.fwidth(dOuter) * 0.5, 0.3);
			const alpha = (1 - std.smoothstep(-aa, aa, dOuter)) * card.info.z;

			// ── the tube: 4:3, on the left (side panel) or centred (console) ──
			const margin = h * 0.06;
			const sh = half.y - margin;
			const sw = (sh * 4) / 3;
			const tubeX = std.select(-half.x + margin + sw, d.f32(0), style > 0.5);
			const ps = p - d.vec2f(tubeX, 0);
			const tubeHalf = d.vec2f(sw, sh);
			const tubeR = sh * 0.16;
			const dTube = roundRect(ps, tubeHalf, tubeR);
			const aaT = std.max(std.fwidth(dTube) * 0.5, 0.3);
			const onTube = 1 - std.smoothstep(-aaT, aaT, dTube);
			let cc = ps / tubeHalf;
			cc = cc * (1 + 0.06 * std.dot(cc, cc));
			const su = cc * 0.5 + 0.5;
			const linePhase = su.y * LAYER_H;
			const lineDensity = std.fwidth(linePhase);

			if (alpha < 0.01) {
				std.discard();
			}

			// ── panel furniture ──
			const panelL = tubeX + sw + margin * 0.6;
			const panelX = (panelL + half.x - margin * 0.6) * 0.5;
			const panelHW = (half.x - margin * 0.6 - panelL) * 0.5;
			const knobR = std.min(panelHW * 0.62, h * 0.06);
			const knob1 = p - d.vec2f(panelX, -h * 0.27);
			const knob2 = p - d.vec2f(panelX, -h * 0.04);
			const dKnob = std.min(std.length(knob1), std.length(knob2)) - knobR;
			const onKnob = (1 - std.smoothstep(-aa, aa, dKnob)) * std.select(1, 0, style > 0.5);
			const knobLocal = std.select(knob2, knob1, std.length(knob1) < std.length(knob2));
			// Grille: the side panel's lower half, or both cheeks of a console.
			const cheekX = (sw + half.x) * 0.5;
			const cheekHW = (half.x - sw) * 0.5 - margin * 0.7;
			const grilleCenter = std.select(
				d.vec2f(panelX, h * 0.23),
				d.vec2f(std.select(-cheekX, cheekX, p.x > 0), 0),
				style > 0.5,
			);
			const grilleHalf = std.select(
				d.vec2f(panelHW * 0.82, h * 0.17),
				d.vec2f(cheekHW, sh * 0.82),
				style > 0.5,
			);
			const dGrille = roundRect(p - grilleCenter, grilleHalf, h * 0.02);
			const onGrille = 1 - std.smoothstep(-aa, aa, dGrille);
			const slotPeriod = h * 0.034;
			const slot = std.smoothstep(0.3, 0.42, std.abs(std.fract((p.y - grilleCenter.y) / slotPeriod) - 0.5));
			// The lamp.
			const lampAt = std.select(
				d.vec2f(panelX, h * 0.43),
				d.vec2f(half.x - margin * 1.6, half.y - margin * 0.5),
				style > 0.5,
			);
			const lampD = std.length(p - lampAt);
			const lampR = h * 0.016;

			// ── normal: the field's sphere, the cabinet's rounded edge, the tube's convex glass, the knob domes ──
			const bevel = h * 0.06;
			const tEdge = std.clamp(1 + dOuter / bevel, 0, 1);
			const edgeSlope = std.min(std.pow(tEdge, 3) * 2.2, 1.6);
			let tilt = roundRectNormal(p, half, cabR) * -edgeSlope;
			const sphere = std.select(frame.$.radius, card.glass.x, card.glass.x > 0);
			tilt = tilt + p / std.sqrt(std.max(sphere * sphere - std.dot(p, p), 1));
			tilt = tilt + (ps / tubeHalf) * 0.3 * onTube;
			tilt = tilt + (knobLocal / knobR) * 0.9 * onKnob;
			const normal = std.normalize(d.vec3f(tilt * -1, 1));

			const rotation = frame.$.orbit * quatMatrix(card.quat);
			const eye = d.vec3f(0, 0, frame.$.perspective) - world;
			const view = std.normalize(std.transpose(rotation) * eye);
			const lens = card.glass.y;

			// Shared by the glass and the plastic: the studio reflected along the normal, and the Fresnel term.
			const worldNormal = std.normalize(rotation * normal);
			const worldView = std.normalize(eye);
			const reflection = environmentColor(std.reflect(worldView * -1, worldNormal));
			const fresnel = 0.04 + 0.96 * std.pow(std.clamp(1 - std.dot(normal, view), 0, 1), 5);

			// ── the tube: only where the tube is (three picture samples are the costliest part) ──
			let tube = d.vec3f(0);
			if (onTube > 0.001) {
				// The picture through the glass, refracted per channel as in the Space.
				const thickness = h * 0.05 * lens;
				const incident = view * -1;
				const green = std.refract(incident, normal, 1 / 2.3);
				const red = std.mix(green, std.refract(incident, normal, 1 / 2.14), card.glass.z);
				const blue = std.mix(green, std.refract(incident, normal, 1 / 2.46), card.glass.z);
				const toUv = (0.7 / (tubeHalf.x * 2)) * thickness;
				const layer = d.i32(card.info.y);
				const grainCell = std.floor(su * d.vec2f(LAYER_W * 0.5, LAYER_H * 0.5));
				const tick = std.floor(time * 24);
				const snow = hash21(grainCell + d.vec2f(tick * 7.13, tick * 3.71) + seed * 91.7);
				// A set with no picture yet: a dim, resting tube. Coarse, low-contrast static that changes a few times a
				// second, easy on the eyes when most of the wall is waiting for its pictures.
				const restCell = std.floor(su * d.vec2f(LAYER_W * 0.11, LAYER_H * 0.11));
				const restTick = std.floor(time * 5);
				const rest = hash21(restCell + d.vec2f(restTick * 5.31, restTick * 2.17) + seed * 37.3);
				// Darker still, with a faint tint of the glass: some tubes rest a little blue-green, some a little amber.
				const glassTint = std.mix(d.vec3f(0.7, 1.0, 1.05), d.vec3f(1.1, 0.95, 0.7), std.fract(seed * 7.31));
				let picture = glassTint * (0.014 + rest * 0.026);
				if (layer !== 0) {
					picture = d.vec3f(
						pictureAt(su + red.xy * (toUv / std.max(std.abs(red.z), 0.05)), layer).x,
						pictureAt(su + green.xy * (toUv / std.max(std.abs(green.z), 0.05)), layer).y,
						pictureAt(su + blue.xy * (toUv / std.max(std.abs(blue.z), 0.05)), layer).z,
					);
				}
				// What the tube does.
				const scanAmount = 0.32 * (1 - std.smoothstep(0.35, 0.75, lineDensity));
				const scan = 1 - scanAmount * (0.5 + 0.5 * std.cos(linePhase * 6.2831853));
				const vignette = 1 - 0.55 * std.pow(std.min(std.length(cc) * 0.72, 1), 3);
				const hum = 1 + 0.035 * std.sin((su.y - time * 0.11) * 9.42);
				// A few sets (about one in twelve) have a loose connection. Each of them acts up about every 15 seconds,
				// give or take 5, for a second and a half: the picture shivers hard, drops out for single frames and a
				// dark band rolls up the tube. The rest are steady.
				// Which sets, and when, comes from each set's own seed: no two share a clock, so they never go together.
				const faulty = std.step(0.915, hash21(d.vec2f(seed * 91.7, seed * 13.37)));
				// The set's own clock, in 15-second turns; in each turn the fault starts at a random point of the first
				// 5 seconds, so two faults of one set are 10 to 20 seconds apart and no two sets keep time together.
				const ownTime = time + seed * 977;
				const turn = std.floor(ownTime / 15);
				const since = ownTime - turn * 15 - 5 * hash21(d.vec2f(turn, seed * 17));
				const spell = std.step(0, since) * std.step(since, 1.6);
				const fault = faulty * spell;
				const shiver = 0.34 + 0.24 * std.sin(time * 43 + seed * 9) + 0.1 * std.sin(time * 97);
				// Single frames where the picture almost goes: about one in six while the fault lasts.
				const dropout = 0.75 * std.step(0.84, hash21(d.vec2f(std.floor(time * 13), seed * 7.7)));
				const rollBand = std.smoothstep(0.16, 0, std.abs(std.fract(su.y + time * 0.8 + seed) - 0.5));
				// No shared shimmer: a steady set is steady, only a faulty one moves.
				const flicker = (1 - fault * shiver) * (1 - fault * 0.6 * rollBand) * (1 - fault * dropout);
				const luma = std.dot(picture, d.vec3f(0.2126, 0.7152, 0.0722));
				tube = std.mix(d.vec3f(luma), picture, 0.82) * d.vec3f(1.05, 1.0, 0.88);
				tube = tube * scan * vignette * hum * flicker * (1.1 + 0.1 * card.info.w);
				tube = tube + (snow - 0.5) * 0.03;
				tube = tube * std.smoothstep(0, h * 0.012, -dTube);
				tube = std.mix(tube, reflection, std.min(fresnel * 1.6, 0.16) * lens);
			}

			// ── the cabinet: only where the cabinet shows ──
			let body = d.vec3f(0);
			if (onTube < 0.999) {
				const light = std.normalize(d.vec3f(-0.4, -0.65, 0.65));
				const diffuse = 0.45 + 0.5 * std.max(std.dot(normal, light), 0);
				body = cabinetColor(card.look.y, p / h, seed) * diffuse;
				// Contact shadow: the set above presses on the top edge, the set below darkens the bottom.
				const contact =
					0.72 +
					0.28 *
						std.smoothstep(-half.y, -half.y + h * 0.12, p.y) *
						std.smoothstep(half.y, half.y - h * 0.08, p.y);
				body = body * contact;
				// Chrome trim around the tube, then a dark gasket into it.
				const trimW = h * 0.02;
				const onTrim = std.smoothstep(-aa, aa, dTube) * (1 - std.smoothstep(trimW - aa, trimW + aa, dTube));
				const chrome = d.vec3f(0.42, 0.4, 0.36) * (0.25 + reflection * 0.8);
				body = std.mix(body, chrome, onTrim);
				body = body * (0.55 + 0.45 * std.smoothstep(trimW, trimW + h * 0.03, dTube));
				// Grille: dark slots in a recessed fabric-backed plate.
				const grilleColor = std.mix(d.vec3f(0.01, 0.009, 0.008), body * 0.7, slot);
				body = std.mix(body, grilleColor, onGrille);
				// Knobs: ridged bakelite with a pointer line.
				const ang = std.atan2(knobLocal.y, knobLocal.x);
				const ridges = 0.85 + 0.15 * std.cos(ang * 24);
				const pointer =
					1 - std.smoothstep(0.05, 0.11, std.abs(knobLocal.x / knobR + 0.05 * std.sin(seed * 20)));
				const pointerOn = pointer * std.step(knobLocal.y, 0);
				let knobColor = d.vec3f(0.028, 0.026, 0.024) * ridges * diffuse;
				knobColor = std.mix(knobColor, d.vec3f(0.45, 0.41, 0.34), pointerOn * 0.8);
				body = std.mix(body * (0.6 + 0.4 * std.smoothstep(0, knobR * 0.35, dKnob)), knobColor, onKnob);
				// The lamp, amber while the set plays.
				const lampColor = std.mix(d.vec3f(0.1, 0.012, 0.006), d.vec3f(3.2, 1.45, 0.35), live);
				body = std.mix(body, lampColor, 1 - std.smoothstep(lampR * 0.6, lampR, lampD));
				body = body + d.vec3f(1, 0.45, 0.1) * live * 0.22 * std.exp(-lampD / (lampR * 2.5));
				// A little gloss on plastic and bakelite, less on wood.
				const gloss = std.select(0.04, 0.11, card.look.y > 1.5);
				body = body + reflection * fresnel * gloss;
			}

			let color = std.mix(body, tube, onTube);
			// Hover: a warm glow along the cabinet edge.
			color = color + d.vec3f(1, 0.6, 0.2) * 0.12 * card.info.w * std.smoothstep(-h * 0.05, 0, dOuter);

			return d.vec4f(std.pow(std.max(color, d.vec3f(0)), d.vec3f(1 / 2.2)), alpha);
		},
		targets: {
			blend: {
				color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
				alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
			},
		},
	});

	const staging = new Float32Array(MAX_CARDS * FLOATS_PER_CARD);
	const cardsGpu = root.unwrap(cards.buffer);
	const picturesGpu = root.unwrap(pictures);
	const orbit = d.mat3x3f();
	const viewport = d.vec2f();

	return {
		root,
		resize(width, height) {
			canvas.width = Math.max(1, Math.round(width));
			canvas.height = Math.max(1, Math.round(height));
		},
		upload(layer, source, origin) {
			if (layer <= 0 || layer >= LAYERS) return;
			root.device.queue.copyExternalImageToTexture(
				origin ? { source, origin: [origin[0], origin[1]] } : { source },
				{ texture: picturesGpu, origin: [0, 0, layer] },
				[LAYER_W, LAYER_H, 1],
			);
		},
		render(list, count, camera, viewportW, viewportH, time) {
			const n = Math.min(count, MAX_CARDS);
			const f = staging;
			for (let i = 0; i < n; i++) {
				const c = list[i]!;
				const o = i * FLOATS_PER_CARD;
				f[o] = c.x;
				f[o + 1] = c.y;
				f[o + 2] = c.w;
				f[o + 3] = c.h;
				f[o + 4] = c.q[0];
				f[o + 5] = c.q[1];
				f[o + 6] = c.q[2];
				f[o + 7] = c.q[3];
				f[o + 8] = c.z;
				f[o + 9] = c.layer;
				f[o + 10] = c.opacity;
				f[o + 11] = c.hover;
				f[o + 12] = c.style;
				f[o + 13] = c.material;
				f[o + 14] = c.seed;
				f[o + 15] = c.live;
				f[o + 16] = c.sphereRadius;
				f[o + 17] = c.lens;
				f[o + 18] = c.dispersion;
			}
			if (n > 0) root.device.queue.writeBuffer(cardsGpu, 0, staging, 0, n * FLOATS_PER_CARD);
			const m = camera.orbit;
			orbit.columns[0]!.x = m[0];
			orbit.columns[0]!.y = m[1];
			orbit.columns[0]!.z = m[2];
			orbit.columns[1]!.x = m[3];
			orbit.columns[1]!.y = m[4];
			orbit.columns[1]!.z = m[5];
			orbit.columns[2]!.x = m[6];
			orbit.columns[2]!.y = m[7];
			orbit.columns[2]!.z = m[8];
			viewport.x = viewportW;
			viewport.y = viewportH;
			frame.write({
				orbit,
				viewport,
				perspective: camera.perspective,
				radius: camera.radius,
				shift: camera.shift,
				time,
			});
			pipeline.withColorAttachment({ view: context, clearValue: [0, 0, 0, 0] }).draw(VERTICES, n);
		},
		destroy() {
			root.destroy();
		},
	};
}
