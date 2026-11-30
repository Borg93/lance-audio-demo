import { launch } from './browser.mjs';
const browser = await launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on('pageerror', (e) => console.log('pageerror:', e.message.slice(0, 1200)));
page.on('console', (m) => {
	if (['error', 'warning'].includes(m.type()) && !/external Instance|Failed to load resource/.test(m.text()))
		console.log(`console.${m.type()}:`, m.text().slice(0, 600));
});
await page.goto('http://localhost:5199/');
await page.waitForTimeout(Number(process.argv[2] ?? 5000));
console.log(JSON.stringify(await page.evaluate(() => globalThis.__field), null, 1).slice(0, 1500));
await browser.close();
