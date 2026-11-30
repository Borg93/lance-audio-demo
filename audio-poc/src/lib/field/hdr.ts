/**
 * A minimal Radiance RGBE (.hdr) decoder, as the Space ships it: the pixels stay RGBE (mantissas in rgb, the shared
 * exponent in a) and the shader decodes them, so the environment fits an rgba8 texture.
 */
export interface RgbeImage {
	width: number;
	height: number;
	pixels: Uint8Array<ArrayBuffer>;
}

export function decodeRGBE(buffer: ArrayBuffer): RgbeImage {
	const bytes = new Uint8Array(buffer);
	let pos = 0;
	let width = 0;
	let height = 0;
	const text = new TextDecoder();
	while (pos < bytes.length) {
		let end = pos;
		while (end < bytes.length && bytes[end] !== 10) end++;
		const m = text.decode(bytes.subarray(pos, end)).match(/-Y\s+(\d+)\s+\+X\s+(\d+)/);
		pos = end + 1;
		if (m) {
			height = Number(m[1]);
			width = Number(m[2]);
			break;
		}
	}
	if (!width || !height || width * height > 32e6) throw new Error('Invalid environment image');

	const pixels = new Uint8Array(width * height * 4);
	const scan = new Uint8Array(width * 4);
	const at = (i: number) => bytes[i] ?? 0;
	for (let y = 0; y < height; y++) {
		if (at(pos) === 2 && at(pos + 1) === 2) {
			if (((at(pos + 2) << 8) | at(pos + 3)) !== width) throw new Error('Invalid environment scanline');
			pos += 4;
			// New-style run-length scanline: four planes (R, G, B, E), each runs and literals.
			for (let c = 0; c < 4; c++) {
				let x = 0;
				while (x < width) {
					const n = at(pos++);
					const run = n > 128 ? n - 128 : n;
					if (!run || x + run > width || pos + (n > 128 ? 1 : run) > bytes.length)
						throw new Error('Truncated environment image');
					if (n > 128) scan.fill(at(pos++), c * width + x, c * width + x + run);
					else {
						scan.set(bytes.subarray(pos, pos + run), c * width + x);
						pos += run;
					}
					x += run;
				}
			}
			for (let x = 0; x < width; x++)
				for (let c = 0; c < 4; c++) pixels[(y * width + x) * 4 + c] = scan[c * width + x] ?? 0;
		} else {
			if (pos + width * 4 > bytes.length) throw new Error('Truncated environment image');
			pixels.set(bytes.subarray(pos, pos + width * 4), y * width * 4);
			pos += width * 4;
		}
	}
	return { width, height, pixels };
}
