// Open a route, wait, then have the page read its WebGPU canvas back (window.__snap → window.__png) and save it.
import { launch } from './browser.mjs';
import fs from 'node:fs';
const [route = '/dev/field', out = 'snap.png', wait = '4000', w = '1440', h = '900'] = process.argv.slice(2);
const browser = await launch();
const page = await browser.newPage({ viewport: { width: Number(w), height: Number(h) } });
page.on('console', (m) => {
	if (['error', 'warning'].includes(m.type()) && !/external Instance|Failed to load resource/.test(m.text()))
		console.log(`console.${m.type()}:`, m.text().slice(0, 800));
});
page.on('pageerror', (e) => console.log('pageerror:', e.message.slice(0, 1200)));
await page.goto('http://localhost:5199/');
await page.evaluate(() => navigator.gpu.requestAdapter());
await page.goto(`http://localhost:5199${route}`);
await page.waitForTimeout(Number(wait));
console.log(
	'status:',
	await page
		.locator('[data-testid=status]')
		.first()
		.innerText()
		.catch(() => ''),
);
await page.evaluate(() => (globalThis.__snap = true));
await page
	.waitForFunction(() => typeof globalThis.__png === 'string', null, { timeout: 10000 })
	.catch(() => console.log('no readback'));
const png = await page.evaluate(() => globalThis.__png ?? '');
if (png) fs.writeFileSync(out, Buffer.from(png.split(',')[1], 'base64'));
await page.screenshot({ path: out.replace(/\.png$/, '-page.png') });
await browser.close();
