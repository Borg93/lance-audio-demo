"""Replace the frame of the chunks in better_frames.lance inside a chunk_frames table: delete those rows and
append them again with the new picture; caption and embeddings are left empty (they described the old frame)."""
import sys, io
import lance, pyarrow as pa
from lance import blob_array
from PIL import Image

target, better = sys.argv[1], sys.argv[2]
ds = lance.dataset(target)
b = lance.dataset(better).to_table().to_pandas()
v0, n0 = ds.version, ds.count_rows()
keys = ds.to_table(columns=["doc_id", "speech_id", "chunk_id", "frame_idx"]).to_pandas()
hit = keys.merge(b[["doc_id", "chunk_id"]], on=["doc_id", "chunk_id"])
assert len(hit) == len(b), (len(hit), len(b))
b = b.merge(hit, on=["doc_id", "chunk_id"])
sizes = [Image.open(io.BytesIO(x)).size for x in b.frame_blob]
cond = " OR ".join(f"(doc_id = '{d}' AND chunk_id = {int(c)})" for d, c in zip(b.doc_id, b.chunk_id))
ds.delete(cond)
n1 = ds.count_rows()
assert n0 - n1 == len(b), (n0, n1)
schema = ds.schema
cols = {
    "doc_id": pa.array(b.doc_id.tolist(), pa.string()), "speech_id": pa.array(b.speech_id.tolist(), pa.int32()),
    "chunk_id": pa.array(b.chunk_id.tolist(), pa.int32()), "frame_idx": pa.array(b.frame_idx.tolist(), pa.int32()),
    "frame_blob": blob_array([bytes(x) for x in b.frame_blob]), "frame_mime": pa.array(["image/jpeg"] * len(b)),
    "frame_width": pa.array([s[0] for s in sizes], pa.int32()), "frame_height": pa.array([s[1] for s in sizes], pa.int32()),
    "frame_embedding": pa.nulls(len(b), schema.field("frame_embedding").type), "caption": pa.nulls(len(b), pa.string()),
    "caption_embedding": pa.nulls(len(b), schema.field("caption_embedding").type),
}
table = pa.Table.from_arrays([cols[f.name] for f in schema], schema=schema)
ds = lance.write_dataset(table, target, mode="append")
assert ds.count_rows() == n0
# read back one replaced frame and compare bytes
bad = 0
for d, c, blob in zip(b.doc_id, b.chunk_id, b.frame_blob):
    t = ds.to_table(columns=["caption"], with_row_id=True, filter=f"doc_id = '{d}' AND chunk_id = {int(c)}")
    back = ds.take_blobs("frame_blob", ids=[t.column("_rowid")[0].as_py()])[0].read()
    bad += not (t.num_rows == 1 and back == bytes(blob) and t.column("caption")[0].as_py() is None)
assert bad == 0, bad
print(f"replaced {len(b)} frames: version {v0} -> {ds.version}, rows {ds.count_rows()} (unchanged), read-back OK")
