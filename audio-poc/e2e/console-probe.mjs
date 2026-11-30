import { launch } from './browser.mjs';
const browser = await launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on('console', (m) => {
	if (!/vite|Failed to load resource/.test(m.text())) console.log(`[${m.type()}]`, m.text().slice(0, 400));
});
page.on('pageerror', (e) => console.log('pageerror:', e.message.slice(0, 800)));
await page.goto('http://localhost:5199/').catch((e) => console.log('goto', e.message));
for (let i = 0; i < 6; i++) {
	await new Promise((r) => setTimeout(r, 2500));
	const st = await Promise.race([
		page.evaluate(() =>
			JSON.stringify({
				failure: document.querySelector('.failure')?.textContent ?? null,
				field: globalThis.__field ?? null,
				model: document.querySelector('.model')?.className,
			}),
		),
		new Promise((r) => setTimeout(() => r('EVAL TIMEOUT'), 4000)),
	]);
	console.log(i, String(st).slice(0, 300));
}
process.exit(0);
