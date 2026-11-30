// Load the model and the index on /dev/search, run text queries and print the hits.
import { launch } from './browser.mjs';
const browser = await launch();
const page = await browser.newPage();
page.on('console', (m) => {
	if (m.type() === 'error' || m.type() === 'warning')
		console.log(`console.${m.type()}:`, m.text().slice(0, 300));
});
page.on('pageerror', (e) => console.log('pageerror:', e.message));
await page.goto('http://localhost:5199/dev/search');
await page.evaluate(() => navigator.gpu.requestAdapter()); // absorb the first-call race
const t0 = Date.now();
let last = '';
while (Date.now() - t0 < 600_000) {
	const s = await page.getByTestId('state').innerText();
	const e = await page.getByTestId('err').innerText();
	if (s !== last) {
		console.log(`${((Date.now() - t0) / 1000).toFixed(0)}s ${s}`);
		last = s;
	}
	if (e) {
		console.log('ERR', e);
		break;
	}
	if (s.startsWith('ready')) break;
	await page.waitForTimeout(1000);
}
for (const q of (
	process.env.QUERIES ?? 'a dog playing in the snow|ocean waves at night|people talking at a press conference'
).split('|')) {
	await page.getByTestId('q').fill(q);
	await page.getByTestId('go').click();
	const before = await page.getByTestId('out').innerText();
	await page.waitForFunction(
		(b) =>
			document.querySelector('[data-testid=out]').textContent !== b ||
			document.querySelector('[data-testid=err]').textContent.length > 0,
		before,
		{ timeout: 120_000 },
	);
	console.log(
		`\n# ${q}\n` +
			(await page.getByTestId('err').innerText()) +
			(await page.getByTestId('out').innerText()).split('\n').slice(0, 9).join('\n'),
	);
}
await browser.close();
