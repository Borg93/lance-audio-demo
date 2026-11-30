// A Chromium with WebGPU on Vulkan, pinned to GPU 0 by PCI bus through Mesa's device-select layer
// (audio-poc tests run on GPU 0 only; GPU 2 belongs to the generator and RL work). Used by the e2e checks.
import { chromium } from 'playwright-core';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

export const GPU_PCI = process.env.GPU_PCI ?? 'pci-0000_47_00_0';

function chromiumPath() {
	const base = path.join(os.homedir(), '.cache/ms-playwright');
	const dirs = fs
		.readdirSync(base)
		.filter((d) => /^chromium-\d+$/.test(d))
		.sort((a, b) => Number(b.split('-')[1]) - Number(a.split('-')[1]));
	for (const d of dirs) {
		const p = path.join(base, d, 'chrome-linux64/chrome');
		if (fs.existsSync(p)) return p;
		const q = path.join(base, d, 'chrome-linux/chrome');
		if (fs.existsSync(q)) return q;
	}
	throw new Error('no playwright chromium found');
}

export async function launch({ headless = true } = {}) {
	return chromium.launch({
		executablePath: chromiumPath(),
		headless,
		env: { ...process.env, DRI_PRIME: GPU_PCI, MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE: '1' },
		args: [
			'--enable-unsafe-webgpu',
			'--use-angle=vulkan',
			'--use-vulkan=native',
			'--disable-vulkan-surface',
			'--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan,WebGPU',
			'--ignore-gpu-blocklist',
			'--autoplay-policy=no-user-gesture-required',
		],
	});
}

/**
 * The sandbox this runs in intercepts TLS to the media hosts (Unsplash, Pexels, Wikimedia), so the e2e checks serve
 * local fixtures in their place: stills for pictures and posters, test-pattern clips for films. A real browser loads
 * the real media.
 */
const FIXTURES = path.join(import.meta.dirname, 'fixtures');
const MEDIA_HOSTS =
	/^https:\/\/(images\.unsplash\.com|images\.pexels\.com|videos\.pexels\.com|[a-z.]*wikimedia\.org)\//;
export async function withFixtures(page) {
	let n = 0;
	await page.route(MEDIA_HOSTS, async (route) => {
		const url = route.request().url();
		const film = /\.(mp4|webm)(\?|$)/.test(url);
		const name = film ? `clip-${'abc'[n++ % 3]}.mp4` : `still-${'ab'[n++ % 2]}.jpg`;
		await route.fulfill({
			status: 200,
			body: fs.readFileSync(path.join(FIXTURES, name)),
			headers: { 'content-type': film ? 'video/mp4' : 'image/jpeg', 'access-control-allow-origin': '*' },
		});
	});
}

/** Give every film a fixture transcript (two-to-three made-up speakers), to exercise the transcript and speaker views. */
export async function withSidecars(page) {
	await page.route('**/data/video.json', async (route) => {
		const res = await route.fetch();
		const manifest = await res.json();
		for (const a of manifest.assets) a.sidecar = '/e2e-sidecar.json';
		await route.fulfill({ response: res, json: manifest });
	});
	await page.route('**/e2e-sidecar.json', (route) =>
		route.fulfill({
			status: 200,
			contentType: 'application/json',
			body: fs.readFileSync(path.join(FIXTURES, 'sidecar.json')),
		}),
	);
}
