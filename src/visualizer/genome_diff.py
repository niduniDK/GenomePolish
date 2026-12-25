"""Draft -> corrected edits, aligned chunk columns and overview statistics."""
import numpy as np

SUB, INS, DEL = 0, 1, 2
LOW, HIGH, BINS = 0.5, 0.95, 8000


def diff_edits(raw: str, cor: str, anchor=10, max_k=10):
    """Single-base edits as (draft_pos0, kind) arrays. Fast anchor-resync diff for polishing-scale changes."""
    a, b = raw.encode(), cor.encode()
    av, bv = np.frombuffer(a, np.uint8), np.frombuffer(b, np.uint8)
    steps = [(1, 1)] + [s for k in range(1, max_k + 1) for s in ((0, k), (k, 0))] + [(k, k) for k in range(2, max_k + 1)]
    pos, kind = [], []
    i = j = 0
    block = 64
    while i < len(a) and j < len(b):
        n = min(block, len(a) - i, len(b) - j)
        ne = av[i:i + n] != bv[j:j + n]
        m = int(ne.argmax())
        if not ne[m]:
            i, j, block = i + n, j + n, min(block * 2, 65536)
            continue
        i, j, block = i + m, j + m, 64
        da, db = next((s for s in steps if a[i + s[0]:i + s[0] + anchor] == b[j + s[1]:j + s[1] + anchor]), (1, 1))
        common = min(da, db)
        pos += range(i, i + common); kind += [SUB] * common
        pos += range(i + common, i + da); kind += [DEL] * (da - common)
        # pos += [i + da] * (db - common); kind += [INS] * (db - common)
        n_ins, at = db - common, i + da
        if n_ins:                                  # slide the insertion left through repeats
            s = b[j + common:j + db]
            floor = pos[-1] + 1 if pos else 0      # never cross an earlier edit
            while at > floor and a[at - 1] == s[-1]:
                at -= 1
                s = s[-1:] + s[:-1]
        pos += [at] * n_ins; kind += [INS] * n_ins
        i, j = i + da, j + db
    pos += range(i, len(a)); kind += [DEL] * (len(a) - i)
    pos += [len(a)] * (len(b) - j); kind += [INS] * (len(b) - j)
    return np.array(pos, np.int64), np.array(kind, np.int8)


def aligned_columns(raw, cor, edits, start, end):
    """Columns for draft window [start, end): draft, corrected, draft position (-1 for insertions)."""
    pos, kind = edits
    k0 = np.searchsorted(pos, start)
    k1 = len(pos) if end >= len(raw) else np.searchsorted(pos, end)
    j = start + int((kind[:k0] == INS).sum()) - int((kind[:k0] == DEL).sum())
    i, r, c, p = start, [], [], []

    def match(to):
        nonlocal i, j
        n = max(0, to - i)
        r.extend(raw[i:i + n]); c.extend(cor[j:j + n]); p.extend(range(i, i + n))
        i += n; j += n

    for at, k in zip(pos[k0:k1].tolist(), kind[k0:k1].tolist()):
        match(at)
        r.append("-" if k == INS else raw[i]); c.append("-" if k == DEL else cor[j]); p.append(-1 if k == INS else i)
        i += k != INS; j += k != DEL
    match(end)
    return "".join(r), "".join(c), p


def overview(store):
    pred = store.pred
    probs = pred["error_proba"].to_numpy(float) if pred is not None and "error_proba" in pred else None
    # truth = pred["is_true_error"].to_numpy(bool) if pred is not None and "is_true_error" in pred else None
    out = []
    et_all = pred["error_type"].cat.codes.to_numpy() if pred is not None and "error_type" in pred else None
    for c in store.contigs:
        pos, kind = c["edits"]
        n = max(c["length"], 1)

        def hist(x):
            return np.histogram(x, bins=min(BINS, n), range=(0, n))[0].tolist()

        row = dict(name=c["name"], length=c["length"], corrected_length=len(c["corrected"]),
                   sub=int((kind == SUB).sum()), ins=int((kind == INS).sum()), dele=int((kind == DEL).sum()), predicted=None, real=None, flagged=None, low=None)
        
        edited = np.union1d(pos, pos[kind == INS] - 1)

        # if probs is not None and c["rows"] is not None:
        #     p = probs[c["rows"]]
        #     at = pred["position"].to_numpy()[c["rows"]] - 1
        #     is_low = (p > LOW) & (p < HIGH)
        #     row["low"] = int(is_low.sum())
        #     row["low_bins"] = hist(at[is_low])
        #     row["low_at"] = np.sort(at[is_low] + 1).tolist()
        #     print(row["low"], row["low_at"])
        #     # row["predicted"] = hist(at[p >= 0.5])
        #     if "predicted_label" in pred:
        #         labels = pred["predicted_label"].iloc[c["rows"]].astype(str).str.strip().str.lower()
        #         idx = np.minimum(pos, n - 1)
        #         mask = labels.iloc[idx].isin(["insertion", "deletion", "mismatch"]).to_numpy()
        #         confident_mask = mask & (p[idx] >= 0.95)
        #         row["changed"] = hist(at[idx][confident_mask])
        #         row["changed_at"] = np.unique(pos + 1).tolist()
        #         # row["predicted"] = hist(at[labels.isin(["insertion", "deletion", "mismatch"]).to_numpy() & (p >= 0.95)])
        #         mask1 = labels.isin(["insertion", "deletion", "mismatch"]).to_numpy()
        #         row["predicted"] = hist(at[mask1])
        #         row["predicted_at"] = np.sort(at[mask1] + 1).tolist()
        #     row["unchanged"] = int(((p >= HIGH) & ~np.isin(at, pos) & labels.isin(["correct"]).to_numpy()).sum())
        #     # row["real"] = hist(at[p >= 0])
        #     # if truth is not None:
        #     #     row["real"] = hist(at[truth[c["rows"]]])
        
        if probs is not None and c["rows"] is not None:
            p = probs[c["rows"]]
            at = pred["position"].to_numpy()[c["rows"]] - 1
            is_edit = np.isin(at, pos)                     # rows whose base was edited
            is_low = (p > LOW) & (p < HIGH)
            row["low"] = int(is_low.sum())
            row["low_bins"] = hist(at[is_low])
            row["low_at"] = np.sort(at[is_low] + 1).tolist()
            # if "predicted_label" in pred:
            #     labels = pred["predicted_label"].iloc[c["rows"]].astype(str).str.strip().str.lower()
            #     is_error = labels.isin(["insertion", "deletion", "mismatch"]).to_numpy()
            #     shown = is_edit & is_error & (p >= 0.95)   # edited bases with a confident error call
            #     row["changed"] = hist(at[shown])
            #     row["changed_at"] = np.sort(at[shown] + 1).tolist()
            #     row["predicted"] = hist(at[is_error])
            #     row["predicted_at"] = np.sort(at[is_error] + 1).tolist()
            #     row["unchanged"] = int(((p >= HIGH) & ~is_edit & (labels == "correct").to_numpy()).sum())

            if et_all is not None:
                et = et_all[c["rows"]]               # 0 correct, 1 mismatch, 2 insertion, 3 deletion
                is_error = et > 0
                shown = is_edit & is_error & (p >= 0.95)
                row["changed"] = hist(at[shown])
                row["changed_at"] = np.sort(at[shown] + 1).tolist()
                row["predicted"] = hist(at[is_error])
                row["predicted_at"] = np.sort(at[is_error] + 1).tolist()
                row["unchanged"] = int(((p >= HIGH) & ~is_edit & (et == 0)).sum())

        out.append(row)
    return out
