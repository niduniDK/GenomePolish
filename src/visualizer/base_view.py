"""Dashboard data for the base model: alignment windows, density tracks and the list of changes.

A position can have several predictions (the base itself plus insertion slots after it), and what
happened to each is given by its `action`, so this view does not use the error-type model's rules.
"""
from __future__ import annotations

import json

import numpy as np

from base_error_correction.base_polisher import APPLIED, AUTO, DEL, INS, KEEP, REVIEW, SUB, VERIFY

from .genome_diff import BINS, aligned_columns
from .visualize import ChunkStore

# status letters used by the browser
CORRECTED, VERIFIED, NEEDS_REVIEW, KEPT, CHECKED, NOT_CHECKED = "g", "v", "r", "y", "c", "n"
FLANK = 8                                             # bases shown on each side of a listed change


class BaseChunkStore(ChunkStore):
    def __init__(self, records, raw_by_name, result, feature_names, chunk_bases):
        super().__init__(records, raw_by_name, result.table, feature_names, chunk_bases)
        self.result = result
        table = result.table
        self.kind = table["change_type"].astype(str).to_numpy()
        self.action = table["action"].astype(str).to_numpy()
        self.position = table["position"].to_numpy()
        self.slot = table["slot"].to_numpy()
        rank = np.select([np.isin(self.action, APPLIED), self.action == REVIEW, self.kind != ""],
                         [0, 1, 2], 3)
        for c in self.contigs:
            pos0, kind, verify = result.edits[c["name"]]
            c["edits"], c["verify"] = (pos0, kind), verify    # exact edits, not a re-alignment
            if c["rows"] is None:
                continue
            rows = c["rows"]                          # sorted by position, then slot
            rows = rows[np.lexsort((self.slot[rows], self.position[rows]))]
            c["rows"], c["row_pos"] = rows, self.position[rows]
            order = np.lexsort((self.slot[rows], rank[rows], c["row_pos"]))
            first = np.r_[True, np.diff(c["row_pos"][order]) != 0]
            c["row_of"][:] = -1                       # the most important prediction represents the position
            c["row_of"][c["row_pos"][order][first]] = order[first]

    def rows_at(self, c, position):
        if c["rows"] is None:
            return []
        a, b = np.searchsorted(c["row_pos"], [position, position + 1])
        return c["rows"][a:b].tolist()

    def find_row(self, contig, position, slot=None):
        if slot is None:
            return super().find_row(contig, position)
        i = self.by_name.get(contig)
        rows = [] if i is None else self.rows_at(self.contigs[i], position)
        return next((r for r in rows if self.slot[r] == slot), None)

    def site(self, c, position):
        """Everything the side panel shows for one draft position (1-based), or None."""
        local = c["row_of"][position] if c["row_of"] is not None else -1
        if local < 0:
            return None
        main, draft = int(c["rows"][local]), c["raw"][position - 1]
        calls, base, inserted = [], draft, ""
        for r in self.rows_at(c, position):
            row, applied = self.result.table.iloc[r], self.action[r] in APPLIED and self.kind[r] != ""
            predicted, p = str(row["predicted_label"]), float(row["p_correct"])
            if applied and self.kind[r] == "ins":
                inserted += predicted
            elif applied:
                base = predicted
            calls.append({
                "slot": int(self.slot[r]), "predicted": predicted, "change": self.kind[r],
                "decision": str(row["error_type"]), "action": self.action[r],
                "confidence": round(float(row["confidence"]), 6),
                "p_correct": None if np.isnan(p) else round(p, 6), "event": int(row["event"]),
            })
        call = next(k for k in calls if k["slot"] == self.slot[main])
        return {**call, "position": position, "contig": c["name"], "assembly_base": draft,
                "corrected_base": base, "inserted": inserted, "p_error": call["confidence"],
                "calls": calls}

    def _build(self, ci, start):
        c = self.contigs[ci]
        end = min(start + self.chunk_bases, c["length"])
        raw, cor, pos = aligned_columns(c["raw"], c["corrected"], c["edits"], start, end)
        first = int(np.searchsorted(c["edits"][0], start))
        status, sites, edit, anchor = [], [], first, start - 1
        for a, b, p in zip(raw, cor, pos):
            anchor = p if p >= 0 else anchor
            site = self.site(c, anchor + 1) if anchor >= 0 else None
            if p < 0 or a != b:                       # columns that differ are the edits, in order
                status.append(VERIFIED if c["verify"][edit] else CORRECTED)
                edit += 1
            elif site is None:
                status.append(NOT_CHECKED)
            elif any(k["action"] == REVIEW for k in site["calls"]):
                status.append(NEEDS_REVIEW)
            elif any(k["action"] == KEEP and k["change"] for k in site["calls"]):
                status.append(KEPT)
            else:
                status.append(CHECKED)
            sites.append(site)
        return json.dumps({"start": start, "raw": raw, "corrected": cor, "status": "".join(status),
                           "pos": [p + 1 if p >= 0 else None for p in pos], "metadata": sites},
                          separators=(",", ":"), allow_nan=False).encode("utf-8")

    def first_site(self):
        """Where the dashboard opens: the first change, or the first checked position."""
        found = None
        for c in self.contigs:
            if c["rows"] is None:
                continue
            changed = self.kind[c["rows"]] != ""
            if changed.any():
                return self.site(c, int(c["row_pos"][changed.argmax()]))
            found = found or self.site(c, int(c["row_pos"][0]))
        return found


def base_overview(store):
    out = []
    event = store.result.table["event"].to_numpy()
    for c in store.contigs:
        n, rows = max(c["length"], 1), c["rows"] if c["rows"] is not None else np.zeros(0, np.int64)
        kind, action, at = store.kind[rows], store.action[rows], store.position[rows]
        pos0, edit_kind = c["edits"]

        def track(label, colour, positions):
            bins = np.histogram(np.asarray(positions) - 1, bins=min(BINS, n), range=(0, n))[0]
            return {"label": label, "colour": colour, "bins": bins.tolist(),
                    "marks": np.unique(positions).tolist()}

        def events(name):
            return int(len(np.unique(event[rows][(action == name) & (kind != "")])))

        changed = kind != ""
        applied = changed & np.isin(action, APPLIED)
        touched = int((edit_kind != INS).sum())
        out.append({
            "name": c["name"], "length": c["length"], "corrected_length": len(c["corrected"]),
            "changed": [0] * min(BINS, n),            # only its length is used: the number of bins
            "sub": int((edit_kind == SUB).sum()), "ins": int((edit_kind == INS).sum()),
            "dele": int((edit_kind == DEL).sum()),
            "kept_percent": 100 * (1 - touched / n),
            "auto": events(AUTO), "verify": events(VERIFY), "review": events(REVIEW), "keep": events(KEEP),
            "tracks": [
                track("Corrected", "#2ecc71", at[applied]),
                track("To verify", "#38bdf8", at[changed & (action == VERIFY)]),
                track("Needs review", "#ffa64d", at[changed & (action == REVIEW)]),
                track("Checked, correct", "#a3b1c9", at[~changed]),
            ],
        })
    return out


def change_list(store):
    """One entry per event, with the draft and the proposed sequence aligned column by column."""
    table, entries = store.result.table, []
    predicted = table["predicted_label"].astype(str).to_numpy()
    p_min, gain, event = (table[k].to_numpy() for k in ("p_min", "gain", "event"))
    for c in store.contigs:
        if c["rows"] is None:
            continue
        rows = c["rows"][store.kind[c["rows"]] != ""]
        rows = rows[np.argsort(event[rows], kind="stable")]      # keeps genome order inside an event
        for group in np.split(rows, np.flatnonzero(np.diff(event[rows])) + 1) if len(rows) else []:
            draft, new, raw = [], [], c["raw"]
            at = int(store.position[group[0]]) - (store.kind[group[0]] != "ins")     # 0-based start
            left = max(0, at - FLANK)
            draft.append(raw[left:at]); new.append(raw[left:at])
            for r in group.tolist():
                p = int(store.position[r])
                upto = p if store.kind[r] == "ins" else p - 1
                same = raw[at:upto]
                draft.append(same); new.append(same)
                at = max(at, p)
                draft.append("-" if store.kind[r] == "ins" else raw[p - 1])
                new.append(predicted[r])
            tail = raw[at:at + FLANK]
            draft.append(tail); new.append(tail)
            g = group[0]
            entries.append({
                "contig": c["name"], "position": int(store.position[g]),
                "kinds": sorted(set(store.kind[group].tolist())), "bases": len(group),
                "draft": "".join(draft), "new": "".join(new), "action": store.action[g],
                "p": round(float(p_min[g]), 4), "gain": round(float(gain[g]), 4),
            })
    entries.sort(key=lambda e: (e["action"] not in (VERIFY, REVIEW), -e["gain"]))
    return entries
