import { launch } from './browser.mjs';
const browser = await launch();
const page = await browser.newPage();
page.on('console', (m) => console.log('console:', m.text()));
await page.goto('http://localhost:5199/');
console.log(
	await page.evaluate(async () => {
		const out = [`secure=${isSecureContext}`];
		for (const opts of [
			undefined,
			{ powerPreference: 'high-performance' },
			{ featureLevel: 'compatibility' },
			{ forceFallbackAdapter: true },
		]) {
			try {
				const a = await navigator.gpu.requestAdapter(opts);
				out.push(
					`${JSON.stringify(opts)} -> ${a ? JSON.stringify({ vendor: a.info.vendor, arch: a.info.architecture, desc: a.info.description, fallback: a.info.isFallbackAdapter }) : 'null'}`,
				);
			} catch (e) {
				out.push(`${JSON.stringify(opts)} threw ${e}`);
			}
		}
		return out.join('\n');
	}),
);
await browser.close();
