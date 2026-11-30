// Pull the aj/oj/sj object literals out of the minified worker and save them as JSON.
// Evaluated in an empty vm context (no require/process), literal text only.
import fs from 'node:fs';
import vm from 'node:vm';
const [, , workerPath, outDir] = process.argv;
const src = fs.readFileSync(workerPath, 'utf8');
function literalAfter(marker) {
	const start = src.indexOf(marker);
	if (start < 0) throw new Error('missing ' + marker);
	let i = start + marker.length - 1,
		depth = 0,
		q = null;
	for (; i < src.length; i++) {
		const c = src[i];
		if (q) {
			if (c === '\\') {
				i++;
				continue;
			}
			if (c === q) q = null;
			continue;
		}
		if (c === '"' || c === "'" || c === '`') {
			q = c;
			continue;
		}
		if (c === '{') depth++;
		else if (c === '}') {
			depth--;
			if (depth === 0) break;
		}
	}
	return src.slice(start + marker.length - 1, i + 1);
}
fs.mkdirSync(outDir, { recursive: true });
for (const [name, file] of [
	['aj', 'images'],
	['oj', 'audio'],
	['sj', 'video'],
]) {
	const text = literalAfter(name + '={');
	if (/\b(function|=>|require|import|process|globalThis)\b/.test(text.replace(/`[^`]*`|"[^"]*"/g, '')))
		throw new Error('not a plain literal: ' + name);
	const obj = vm.runInNewContext('(' + text + ')', Object.create(null), { timeout: 2000 });
	fs.writeFileSync(`${outDir}/${file}.json`, JSON.stringify(obj));
	console.log(file, obj.count ?? obj.assets.length, obj.embedding_file, Object.keys(obj.assets[0]).join(','));
}
