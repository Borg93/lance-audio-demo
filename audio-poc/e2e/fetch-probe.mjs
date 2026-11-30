import { launch } from './browser.mjs';
const browser = await launch();
const page = await browser.newPage();
await page.goto('http://localhost:5199/dev/search');
const urls = await page.evaluate(async () => {
	const img = (await (await fetch('/data/images.json')).json()).assets[0];
	const vid = (await (await fetch('/data/video.json')).json()).assets;
	return [
		`https://images.unsplash.com/${img.url}?fm=jpg&fit=max&w=640&h=640&q=90`,
		vid[0].poster,
		vid.find((v) => v.url.includes('wikimedia')).poster,
	];
});
for (const u of urls) {
	const r = await page.evaluate(async (u) => {
		try {
			const res = await fetch(u, { mode: 'cors', referrerPolicy: 'no-referrer' });
			return `${res.status} ${res.headers.get('content-type')} ${(await res.blob()).size}`;
		} catch (e) {
			return 'ERR ' + e;
		}
	}, u);
	console.log(u.slice(0, 110), '->', r);
}
await browser.close();
