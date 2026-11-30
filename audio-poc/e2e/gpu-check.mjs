// Which adapter does the pinned Chromium get? Prints the adapter info and holds a buffer for a few seconds
// so nvidia-smi can show which GPU the browser landed on.
import { launch } from './browser.mjs';
const browser = await launch();
const page = await browser.newPage();
await page.goto(process.env.URL ?? 'http://localhost:5199/');
const info = await page.evaluate(async () => {
	if (!navigator.gpu) return 'no navigator.gpu';
	const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
	if (!a) return 'no adapter';
	const d = await a.requestDevice();
	globalThis.__buf = d.createBuffer({ size: 256 * 1024 * 1024, usage: GPUBufferUsage.STORAGE });
	d.queue.writeBuffer(globalThis.__buf, 0, new Uint8Array(1024));
	await d.queue.onSubmittedWorkDone();
	return JSON.stringify(a.info);
});
console.log(info);
await new Promise((r) => setTimeout(r, Number(process.env.HOLD_MS ?? 6000)));
await browser.close();
