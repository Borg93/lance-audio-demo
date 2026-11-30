// Open a route in the pinned Chromium, wait, print console errors and the status line, save a screenshot.
import { launch } from './browser.mjs';
const [route = '/dev/field', out = 'shot.png', wait = '4000'] = process.argv.slice(2);
const browser = await launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on('console', (m) => {
	if (['error', 'warning'].includes(m.type())) console.log(`console.${m.type()}:`, m.text().slice(0, 600));
});
page.on('pageerror', (e) => console.log('pageerror:', e.message.slice(0, 1200)));
await page.goto('http://localhost:5199/');
await page.evaluate(() => navigator.gpu.requestAdapter());
await page.goto(`http://localhost:5199${route}`);
await page.waitForTimeout(Number(wait));
const st = await page
	.locator('[data-testid=status]')
	.first()
	.innerText()
	.catch(() => '');
console.log('status:', st);
await page.screenshot({ path: out });
await browser.close();
