"use strict";
// Collapse look-alike frames into stacks: chunks whose frames are near-identical (same slide, same
// black screen, same camera shot) become one thumbnail with a count. Uses the similarity index that
// "Find similar" loads (select-tools.js). Greedy: each chunk joins the first stack whose first frame
// it matches, else starts a new one.
const LOOKALIKE = 0.96;  // cosine in the reduced space; near-duplicates sit at 0.97+, unrelated frames below 0.85

/** → [{ rep, members: [point index…] }] in the order stacks first appear. Needs loadEmb() to have resolved true. */
function collapseLookalikes(list, thr = LOOKALIKE) {
  const D = meta.emb.dim, groups = [];
  for (const i of list) {
    const oi = i * D, ni = embNorm[i];
    let hit = null;
    for (const g of groups) {
      let s = 0;
      for (let d = 0, og = g.rep * D; d < D; d++) s += emb[oi + d] * emb[og + d];
      if (s / (ni * embNorm[g.rep]) >= thr) { hit = g; break; }
    }
    if (hit) hit.members.push(i); else groups.push({ rep: i, members: [i] });
  }
  return groups;
}
