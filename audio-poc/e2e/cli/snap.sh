#!/usr/bin/env bash
# Screenshot the page with its WebGPU canvas: the page reads the canvas back in the draw's own task (__snap → __png),
# lays it under itself as an <img>, and playwright-cli takes an ordinary screenshot. PWS picks the session.
set -euo pipefail
out="$1"
pw() { playwright-cli -s="${PWS:-default}" "$@"; }
pw --raw eval "(() => { globalThis.__png = undefined; globalThis.__snap = true; return 1; })()" >/dev/null
for _ in $(seq 1 40); do
	[ "$(pw --raw eval "typeof globalThis.__png")" = '"string"' ] && break
	sleep 0.5
done
pw --raw eval "(() => { const img = document.createElement('img'); img.id = '__snapimg'; img.src = globalThis.__png; img.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;z-index:0;pointer-events:none'; (document.querySelector('.field') ?? document.body).prepend(img); document.querySelector('canvas').style.visibility = 'hidden'; return 1; })()" >/dev/null
sleep 0.4
pw screenshot --filename="$out" >/dev/null
pw --raw eval "(() => { document.getElementById('__snapimg')?.remove(); document.querySelector('canvas').style.visibility = ''; return JSON.stringify(globalThis.__field); })()"
