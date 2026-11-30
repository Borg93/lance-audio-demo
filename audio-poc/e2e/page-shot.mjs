// Screenshot a route with its WebGPU canvas: read the canvas back, lay it under the page as an <img>, screenshot.
// Optional actions run between load and shot: "search:<text>", "click:<x>,<y>", "wait:<ms>", "wheel:<dy>".
import { launch, withFixtures, withSidecars } from './browser.mjs';
import fs from 'node:fs';
const [route = '/', out = 'page.png', ...actions] = process.argv.slice(2);
const browser = await launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
await withFixtures(page);
if (process.env.SIDECARS) await withSidecars(page);
page.on('console', (m) => {
	if (['error', 'warning'].includes(m.type()) && !/external Instance|Failed to load resource/.test(m.text()))
		console.log(`console.${m.type()}:`, m.text().slice(0, 600));
});
page.on('pageerror', (e) => console.log('pageerror:', e.message.slice(0, 1200)));
await page.goto('http://localhost:5199/dev/search');
await page.evaluate(() => navigator.gpu.requestAdapter());
await page.goto(`http://localhost:5199${route}`);
for (const a of actions) {
	const [verb, arg = ''] = [a.slice(0, a.indexOf(':')), a.slice(a.indexOf(':') + 1)];
	if (verb === 'wait') await page.waitForTimeout(Number(arg));
	else if (verb === 'search') {
		await page.waitForFunction(() => document.querySelector('.model.ready'), null, { timeout: 120000 });
		await page.fill('input[aria-label="Search the archive"]', arg);
		await page.keyboard.press('Enter');
		await page.waitForFunction(() => !document.querySelector('.spin'), null, { timeout: 60000 });
		await page.waitForTimeout(1500);
	} else if (verb === 'click') {
		const [x, y] = arg.split(',').map(Number);
		await page.mouse.move(x, y);
		await page.waitForTimeout(200);
		await page.mouse.click(x, y);
	} else if (verb === 'move') {
		const [x, y] = arg.split(',').map(Number);
		await page.mouse.move(x, y, { steps: 4 });
	} else if (verb === 'key') {
		await page.keyboard.press(arg);
	} else if (verb === 'press') {
		await page.click(arg);
	} else if (verb === 'wheel') {
		await page.mouse.move(720, 450);
		await page.mouse.wheel(0, Number(arg));
	}
}
await page.evaluate(() => (globalThis.__snap = true));
await page
	.waitForFunction(() => typeof globalThis.__png === 'string', null, { timeout: 10000 })
	.catch(() => console.log('no readback'));
const raw = await page.evaluate(() => globalThis.__png ?? '');
if (raw) fs.writeFileSync(out.replace(/\.png$/, '-canvas.png'), Buffer.from(raw.split(',')[1], 'base64'));
await page.evaluate(() => {
	const img = document.createElement('img');
	img.src = globalThis.__png;
	img.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;z-index:0;pointer-events:none';
	(document.querySelector('main') ?? document.body).prepend(img);
	const c = document.querySelector('canvas');
	if (c) c.style.visibility = 'hidden';
});
await page.waitForTimeout(300);
console.log(
	'caption:',
	await page
		.locator('.caption')
		.innerText()
		.catch(() => ''),
);
await page.screenshot({ path: out });
await browser.close();
