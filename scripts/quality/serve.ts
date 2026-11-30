// Local server for the noise tools. Run from the repo root:
//   bun scripts/quality/serve.ts [port]
// Remote box? Tunnel from your laptop:  ssh -L 8765:localhost:8765 <host>  → http://localhost:8765/
//
//   /atlas/                 the noise atlas (scripts/quality/atlas/index.html)
//   /atlas/app/X.js         its scripts (scripts/quality/atlas/)
//   /atlas/data/...         exported points / sheets / thumbs / timelines (input/atlas_tool/data)
//   /atlas/clip?f&s&e       a short clip cut on demand from input/sv (cached on disk)
//   /atlas/frame?f&t        one frame at time t, 240 px wide (cached on disk)
//   /atlas/api/labels       GET: latest label per key · POST {items, label, source}: append
//   /review/, /input/sv/    the older chunk review page and the source videos (byte ranges)
//
// Everything is tuned for a slow SSH tunnel: text and binary tables are gzipped, anything requested
// with ?v=<build> (or derived purely from its URL, like clips and frames) is cached for good.
import { file, gzipSync, spawn } from "bun";
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync } from "node:fs";
import { normalize } from "node:path";

const port = Number(Bun.argv[2] ?? 8765);
const ROOT = process.cwd();
const ATLAS_APP = "scripts/quality/atlas/";
const ATLAS_DATA = "input/atlas_tool/data/";
const CLIP_DIR = "input/atlas_tool/clips/";
const FRAME_DIR = "input/atlas_tool/frames/";
const LABELS = "input/atlas_tool/labels.jsonl";
const LABEL_SET = new Set(["prune", "picture", "keep", "clear"]);
const VIDEO_RE = /^T\d+_\d+\.mp4$/;
const IMMUTABLE = "public, max-age=31536000, immutable";
mkdirSync(CLIP_DIR, { recursive: true });
mkdirSync(FRAME_DIR, { recursive: true });

const json = (v: unknown, status = 200) =>
  new Response(JSON.stringify(v), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });

// gzip cache for compressible files (keyed by path, invalidated by etag)
const zipped = new Map<string, { etag: string; body: Uint8Array }>();
const COMPRESSIBLE = /\.(json|js|html|bin)$/;

// Static file: ETag revalidation, byte ranges (video seeking), gzip for text/tables, immutable when versioned.
async function serveFile(req: Request, rel: string, immutable = false): Promise<Response> {
  const f = file(`${ROOT}/${rel}`);
  if (!(await f.exists())) return new Response("not found", { status: 404 });
  const etag = `"${f.size.toString(16)}-${Math.floor(f.lastModified).toString(16)}"`;
  const base: Record<string, string> = { etag, "cache-control": immutable ? IMMUTABLE : "no-cache", "content-type": f.type };
  if (req.headers.get("if-none-match") === etag) return new Response(null, { status: 304, headers: base });
  const range = req.headers.get("range");
  if (range) {
    const [s, e] = range.replace("bytes=", "").split("-");
    const start = Number(s), end = e ? Number(e) : Math.min(start + 2_000_000, f.size) - 1;
    return new Response(f.slice(start, end + 1), {
      status: 206,
      headers: { ...base, "accept-ranges": "bytes", "content-range": `bytes ${start}-${end}/${f.size}`, "content-length": String(end - start + 1) },
    });
  }
  if (COMPRESSIBLE.test(rel) && f.size < 12_000_000 && (req.headers.get("accept-encoding") ?? "").includes("gzip")) {
    let z = zipped.get(rel);
    if (!z || z.etag !== etag) {
      z = { etag, body: gzipSync(new Uint8Array(await f.arrayBuffer())) };
      zipped.set(rel, z);
    }
    return new Response(z.body, { headers: { ...base, "content-encoding": "gzip", vary: "accept-encoding" } });
  }
  return new Response(f, { headers: { ...base, "accept-ranges": "bytes" } });
}

// ffmpeg jobs: one per output file at a time, at most MAX_JOBS running (the box is shared)
const MAX_JOBS = 4;
let running = 0;
const waiting: (() => void)[] = [];
const inflight = new Map<string, Promise<boolean>>();
async function ffmpegOnce(out: string, args: (tmp: string) => string[]): Promise<boolean> {
  if (existsSync(out)) return true;
  let job = inflight.get(out);
  if (!job) {
    job = (async () => {
      if (running >= MAX_JOBS) await new Promise<void>((r) => waiting.push(r));
      running++;
      try {
        const tmp = out.replace(/(\.\w+)$/, ".part$1");
        const p = spawn(["nice", "-n", "5", "ffmpeg", "-nostdin", "-loglevel", "error", "-y", ...args(tmp)], { stdout: "ignore", stderr: "ignore" });
        const ok = (await p.exited) === 0 && existsSync(tmp);
        if (ok) renameSync(tmp, out);
        return ok;
      } finally {
        running--;
        waiting.shift()?.();
      }
    })().finally(() => inflight.delete(out));
    inflight.set(out, job);
  }
  return job;
}
const stem = (name: string) => name.replace(/\.mp4$/, "");
const clip = (name: string, s: number, e: number) => {
  const out = `${CLIP_DIR}${stem(name)}_${s.toFixed(1)}_${e.toFixed(1)}.mp4`;
  return ffmpegOnce(out, (tmp) => ["-ss", s.toFixed(2), "-i", `input/sv/${name}`, "-t", (e - s).toFixed(2), "-vf", "scale=480:-2",
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart", tmp]).then((ok) => (ok ? out : null));
};
const frame = (name: string, t: number) => {
  const out = `${FRAME_DIR}${stem(name)}_${t.toFixed(1)}.jpg`;
  return ffmpegOnce(out, (tmp) => ["-ss", t.toFixed(2), "-i", `input/sv/${name}`, "-frames:v", "1", "-vf", "scale=240:-2", "-q:v", "5", tmp]).then((ok) => (ok ? out : null));
};

function readLabels(): Record<string, string> {
  if (!existsSync(LABELS)) return {};
  const latest: Record<string, string> = {};
  for (const line of readFileSync(LABELS, "utf8").split("\n")) {
    if (!line) continue;
    try {
      const r = JSON.parse(line);
      if (r.label === "clear") delete latest[r.key];
      else latest[r.key] = r.label;
    } catch {}
  }
  return latest;
}

Bun.serve({
  port,
  hostname: "127.0.0.1",
  idleTimeout: 120,
  async fetch(req) {
    const url = new URL(req.url);
    let p = decodeURIComponent(url.pathname).replace(/^\/+/, "");
    const versioned = url.searchParams.has("v");
    if (p === "" || p === "atlas") return Response.redirect("/atlas/", 302);
    if (p === "review" || p === "index.html") return Response.redirect("/review/", 302);

    if (p === "atlas/") return serveFile(req, ATLAS_APP + "index.html");
    if (p === "atlas/api/labels") {
      if (req.method === "GET") return json(readLabels());
      if (req.method !== "POST") return json({ error: "method" }, 405);
      let body: { items?: unknown; label?: unknown; source?: unknown };
      try { body = await req.json(); } catch { return json({ error: "body is not JSON" }, 400); }
      const { items, label, source } = body;
      if (typeof label !== "string" || !LABEL_SET.has(label)) return json({ error: "label must be prune|picture|keep|clear" }, 400);
      if (!Array.isArray(items) || items.length === 0 || items.length > 200_000) return json({ error: "items: 1-200000" }, 400);
      const at = new Date().toISOString(), src = typeof source === "string" ? source.slice(0, 200) : "";
      const lines: string[] = [];
      for (const it of items as Record<string, unknown>[]) {
        const { key, file: f, start, end } = it ?? {};
        if (typeof key !== "string" || key.length > 80 || typeof f !== "string" || !VIDEO_RE.test(f)
          || typeof start !== "number" || typeof end !== "number" || !(end >= start)) return json({ error: "bad item" }, 400);
        lines.push(JSON.stringify({ key, file: f, start, end, label, at, source: src }));
      }
      appendFileSync(LABELS, lines.join("\n") + "\n");
      return json({ ok: true, n: lines.length });
    }
    if (p === "atlas/clip" || p === "atlas/frame") {
      const f = url.searchParams.get("f") ?? "";
      if (!VIDEO_RE.test(f) || !existsSync(`input/sv/${f}`)) return new Response("unknown video", { status: 400 });
      if (p === "atlas/frame") {
        const t = Number(url.searchParams.get("t"));
        if (!Number.isFinite(t) || t < 0) return new Response("bad frame request", { status: 400 });
        const out = await frame(f, t);
        return out ? serveFile(req, out, true) : new Response("no frame at that time", { status: 404 });
      }
      const s = Number(url.searchParams.get("s")), e = Number(url.searchParams.get("e"));
      if (!Number.isFinite(s) || !Number.isFinite(e) || s < 0 || e <= s || e - s > 120) return new Response("bad clip request", { status: 400 });
      const out = await clip(f, s, e);
      return out ? serveFile(req, out, true) : new Response("ffmpeg failed", { status: 500 });
    }

    p = normalize(p);
    if (p.startsWith("atlas/app/")) {
      const name = p.slice("atlas/app/".length);
      return /^[\w-]+\.js$/.test(name) ? serveFile(req, ATLAS_APP + name) : new Response("not found", { status: 404 });
    }
    if (p.startsWith("atlas/data/")) return serveFile(req, ATLAS_DATA + p.slice("atlas/data/".length), versioned);
    if (p.startsWith("review/") || p.startsWith("input/sv/")) {
      if (p.endsWith("/")) p += "index.html";
      return serveFile(req, p);
    }
    return new Response("not found", { status: 404 });
  },
});
console.log(`noise atlas: http://localhost:${port}/atlas/   (older review page: /review/)`);
