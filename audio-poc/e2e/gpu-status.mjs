// Dump chrome://gpu's WebGPU-related lines from the pinned Chromium.
import { launch } from './browser.mjs';
const browser = await launch();
const page = await browser.newPage();
await page.goto('chrome://gpu');
await page.waitForTimeout(2500);
const text = await page.evaluate(() => {
	const root = document.querySelector('info-view')?.shadowRoot;
	return root
		? [...root.querySelectorAll('tr, li, h3')]
				.map((e) => e.textContent.replace(/\s+/g, ' ').trim())
				.join('\n')
		: document.body.innerText;
});
console.log(
	text
		.split('\n')
		.filter((l) => /webgpu|vulkan|dawn|adapter|blocklist|disabled/i.test(l))
		.slice(0, 40)
		.join('\n'),
);
await browser.close();
