import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vite';

export default defineConfig({
	plugins: [
		// Turns the 'use gpu' functions of the field renderer into WGSL; must see the sources before Svelte does.
		typegpu({ enforce: 'pre' }),
		sveltekit({
			compilerOptions: {
				// Force runes mode for the project, except for libraries. Can be removed in svelte 6.
				runes: ({ filename }) => (filename.split(/[/\\]/).includes('node_modules') ? undefined : true),
			},
			// A static site, like the Space it follows: every page is prerendered and runs in the browser.
			adapter: adapter({ fallback: '200.html' }),
		}),
	],
	worker: { format: 'es' },
	// Transformers.js ships its own ONNX runtime loader; pre-bundling it breaks the wasm paths.
	optimizeDeps: { exclude: ['@huggingface/transformers', 'onnxruntime-web'] },
});
