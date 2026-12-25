"""
features_v4.py - inference-time feature table that matches base-polishingv4.ipynb exactly.

Produces the 121 columns listed in features.json (same names, same order, float32),
plus meta columns: contig (int), gpos (global position), slot (0 = base row, >0 = insertion slot).
No reference / labels needed.

Usage:
    from base_error_correction.features_v4 import build_feature_table, load_feature_order
    meta, X = build_feature_table(assembly_fasta, illumina_bam, ont_bam, features_json)
    probs = sess.run(None, {"input": X})[1]          # (n, 5): A C G T gap
"""
import json
import numpy as np
import pandas as pd
import pysam

# ---- must match the notebook CONFIG cell (training values) ----
W              = 5
SLOT_CAP       = 20
SLOT_MIN_FRAC  = {"il": 0.20, "on": 0.25}
SLOT_MIN_READS = 2
CAND_FRAC      = {"il": 0.15, "on": 0.30}
MIN_MAPQ       = 5
FLUSH_BASES    = 20_000_000
TECHS          = ("il", "on")
SYMBOLS        = np.array(list("ACGT-"))

LUT = np.full(256, 4, np.int8)
for _i, _b in enumerate("ACGT"):
    LUT[ord(_b)] = _i; LUT[ord(_b.lower())] = _i
LUT_READ = LUT.copy(); LUT_READ[LUT_READ == 4] = 5

REF_CONS = np.array([1, 0, 1, 1, 0, 0, 0, 1, 1, 0], np.int64)
QRY_CONS = np.array([1, 1, 0, 0, 1, 0, 0, 1, 1, 0], np.int64)
IS_M     = np.array([1, 0, 0, 0, 0, 0, 0, 1, 1, 0], bool)


def load_feature_order(path):
    with open(path) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- draft
class Draft:
    def __init__(self, path):
        with pysam.FastxFile(path) as fh:
            recs = [(r.name, r.sequence.upper()) for r in fh]
        self.names = [n for n, _ in recs]
        self.lens = np.array([len(s) for _, s in recs], np.int64)
        self.offs = np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(np.int64)
        self.seqs = [s for _, s in recs]
        self.D = "".join(self.seqs).encode()
        self.G = len(self.D)
        self.code = LUT[np.frombuffer(self.D, np.uint8)]
        cid = np.repeat(np.arange(len(recs)), self.lens)
        self.cid = cid.astype(np.int16)
        self.cstart = self.offs[cid]
        self.cend = (self.offs + self.lens)[cid]
        idx = np.arange(self.G)
        new = np.ones(self.G, bool); new[1:] = self.code[1:] != self.code[:-1]; new[self.offs] = True
        self.run_start = np.maximum.accumulate(np.where(new, idx, 0))
        newe = np.ones(self.G, bool); newe[:-1] = self.code[:-1] != self.code[1:]; newe[self.offs + self.lens - 1] = True
        self.run_end = np.minimum.accumulate(np.where(newe, idx, self.G)[::-1])[::-1]
        self.name2off = {n: int(o) for n, o in zip(self.names, self.offs)}


def left_align_del(p, L, D, cs):
    while p > cs and D[p - 1] == D[p + L - 1]:
        p -= 1
    return p


def left_align_ins(a, S, D, cs):
    while a > cs and D[a] == S[-1]:
        S = S[-1:] + S[:-1]; a -= 1
    return a, S


# --------------------------------------------------------------------------- pileup
def pileup_bam(bam_path, dr):
    G, D = dr.G, dr.D
    cnt = np.zeros((2, 5, G), np.int32)
    bq = np.zeros(G, np.float32); altbq = np.zeros(G, np.float32); altn = np.zeros(G, np.int32)
    mqd = np.zeros(G + 1, np.float64); clip = np.zeros(G, np.int32)
    buf = {0: [], 1: []}; nbuf = 0
    mq_st, mq_en, mq_w = [], [], []
    d1 = {0: [], 1: []}; dm = {0: [], 1: []}
    i1_a, i1_b, im = [], [], []
    clips = []

    def flush():
        nonlocal nbuf
        for s in (0, 1):
            if not buf[s]:
                continue
            P = np.concatenate([b[0] for b in buf[s]]); C = np.concatenate([b[1] for b in buf[s]])
            Q = np.concatenate([b[2] for b in buf[s]])
            ok = C < 4; P, C, Q = P[ok], C[ok], Q[ok]
            for b in range(4):
                cnt[s, b] += np.bincount(P[C == b], minlength=G).astype(np.int32)
            bq[:] += np.bincount(P, weights=Q, minlength=G).astype(np.float32)
            alt = C != dr.code[P]
            altn[:] += np.bincount(P[alt], minlength=G).astype(np.int32)
            altbq[:] += np.bincount(P[alt], weights=Q[alt], minlength=G).astype(np.float32)
            buf[s] = []
        if mq_st:
            st = np.concatenate(mq_st); en = np.concatenate(mq_en); w = np.concatenate(mq_w)
            mqd[:] += np.bincount(st, weights=w, minlength=G + 1) - np.bincount(en, weights=w, minlength=G + 1)
            mq_st.clear(); mq_en.clear(); mq_w.clear()
        nbuf = 0

    bam = pysam.AlignmentFile(bam_path, "rb", check_sq=False)
    tid_off = [dr.name2off.get(n, -1) for n in bam.references]
    n_used = 0
    for r in bam.fetch(until_eof=True):
        if r.is_unmapped or r.is_secondary or r.mapping_quality < MIN_MAPQ:
            continue
        off = tid_off[r.reference_id]
        seq = r.query_sequence
        if off < 0 or seq is None:
            continue
        n_used += 1
        s = 1 if r.is_reverse else 0
        codes = LUT_READ[np.frombuffer(seq.encode(), np.uint8)]
        qq = r.query_qualities
        quals = np.frombuffer(qq, np.uint8) if qq is not None else np.full(len(seq), 20, np.uint8)
        ct = np.asarray(r.cigartuples, np.int64); ops, lens = ct[:, 0], ct[:, 1]
        rl = lens * REF_CONS[ops]; ql = lens * QRY_CONS[ops]
        rs = r.reference_start + np.cumsum(rl) - rl; qs = np.cumsum(ql) - ql
        m = IS_M[ops]
        lm = lens[m]; tot = int(lm.sum())
        if tot:
            shift = np.cumsum(lm) - lm
            ar = np.arange(tot)
            rp = np.repeat(rs[m] - shift, lm) + ar + off
            qp = np.repeat(qs[m] - shift, lm) + ar
            buf[s].append((rp, codes[qp], quals[qp])); nbuf += tot
            mq_st.append(rs[m] + off); mq_en.append(rs[m] + lm + off)
            mq_w.append(np.full(len(lm), r.mapping_quality, np.float64))
        dmask = ops == 2
        if dmask.any():
            ds, dl = rs[dmask] + off, lens[dmask]
            d1[s].append(ds[dl == 1]); dm[s].append(np.stack([ds[dl > 1], dl[dl > 1]], 1))
        imask = (ops == 1) & (rs > r.reference_start)
        if imask.any():
            ia, il, iq = rs[imask] - 1 + off, lens[imask], qs[imask]
            one = il == 1
            i1_a.append(ia[one]); i1_b.append(codes[iq[one]])
            for a, L, q0 in zip(ia[~one], il[~one], iq[~one]):
                im.append((int(a), seq[q0:q0 + L].encode()))
        f, l = ops[0], ops[-1]
        if f == 4 or (f == 5 and len(ops) > 1 and ops[1] == 4):
            clips.append(r.reference_start + off)
        if l == 4 or (l == 5 and len(ops) > 1 and ops[-2] == 4):
            clips.append(r.reference_end - 1 + off)
        if nbuf >= FLUSH_BASES:
            flush()
    flush(); bam.close()

    for s in (0, 1):
        st = np.concatenate(d1[s]) if d1[s] else np.zeros(0, np.int64)
        st = dr.run_start[st]
        ln = np.ones(len(st), np.int64)
        if dm[s]:
            mm = np.concatenate(dm[s])
            st2 = np.array([left_align_del(int(p), int(L), D, int(dr.cstart[p])) for p, L in mm], np.int64)
            st = np.concatenate([st, st2]); ln = np.concatenate([ln, mm[:, 1]])
        diff = np.bincount(st, minlength=G + 1) - np.bincount(st + ln, minlength=G + 1)
        cnt[s, 4] += np.cumsum(diff)[:G].astype(np.int32)

    a1 = np.concatenate(i1_a) if i1_a else np.zeros(0, np.int64)
    b1 = np.concatenate(i1_b) if i1_b else np.zeros(0, np.int8)
    keep = b1 < 4; a1, b1 = a1[keep], b1[keep].astype(np.int64)
    same = dr.code[a1] == b1
    a1 = np.where(same, np.maximum(dr.run_start[a1] - 1, dr.cstart[a1]), a1)
    A, J, B = [a1], [np.ones(len(a1), np.int64)], [b1]
    ma, mj, mb = [], [], []
    for a, S in im:
        a2, S2 = left_align_ins(a, S, D, int(dr.cstart[a]))
        for j, ch in enumerate(S2[:SLOT_CAP], 1):
            c = LUT_READ[ch]
            if c < 4:
                ma.append(a2); mj.append(j); mb.append(c)
    A.append(np.array(ma, np.int64)); J.append(np.array(mj, np.int64)); B.append(np.array(mb, np.int64))
    A, J, B = np.concatenate(A), np.concatenate(J), np.concatenate(B)
    key = (A * SLOT_CAP + (J - 1)) * 4 + B
    uk, uc = np.unique(key, return_counts=True)
    slots = pd.DataFrame({"anchor": uk // (4 * SLOT_CAP), "j": (uk // 4) % SLOT_CAP + 1, "b": uk % 4, "n": uc})
    if len(slots):
        slots = slots.pivot_table(index=["anchor", "j"], columns="b", values="n", fill_value=0, aggfunc="sum")
        slots = slots.reindex(columns=range(4), fill_value=0).reset_index()
        slots.columns = ["anchor", "j", "A", "C", "G", "T"]
    else:
        slots = pd.DataFrame({c: np.zeros(0, np.int64) for c in ["anchor", "j", "A", "C", "G", "T"]})

    if clips:
        clip += np.bincount(np.array(clips, np.int64), minlength=G).astype(np.int32)
    mcov = cnt[:, :4].sum((0, 1))
    mq = (np.cumsum(mqd)[:G] / np.maximum(mcov, 1)).astype(np.float32)
    return dict(cnt=cnt, bq=bq, altbq=altbq, altn=altn, mq=mq, clip=clip, slots=slots, n_reads=n_used)


def tech_arrays(pu, dr):
    cnt = pu["cnt"]; G = dr.G
    tot_s = cnt.sum(1)
    cov = tot_s.sum(0).astype(np.float32); covd = np.maximum(cov, 1)
    sym = cnt.sum(0).astype(np.float32) / covd
    dc = np.minimum(dr.code, 4).astype(np.int64)
    idx = np.arange(G)
    match = np.where(dr.code < 4, sym[np.minimum(dc, 3), idx], 0).astype(np.float32)
    f_s = cnt[0][np.minimum(dc, 3), idx] / np.maximum(tot_s[0], 1)
    r_s = cnt[1][np.minimum(dc, 3), idx] / np.maximum(tot_s[1], 1)
    sb = np.abs(f_s - r_s).astype(np.float32); sb[(tot_s[0] < 3) | (tot_s[1] < 3)] = np.nan
    sl = pu["slots"]; s1 = sl[sl.j == 1]
    ins_any = np.zeros(G, np.float32)
    ins_any[s1.anchor.values] = s1[["A", "C", "G", "T"]].sum(axis=1).values
    clipw = np.convolve(pu["clip"].astype(np.float32), np.ones(2 * W + 1, np.float32), "same")
    mcov = np.maximum(cnt[:, :4].sum((0, 1)), 1)
    return dict(cov=cov, sym=sym.astype(np.float32), match=match, gapf=sym[4].astype(np.float32),
                insf=(ins_any / covd).astype(np.float32), sb=sb,
                mq=pu["mq"], bq=(pu["bq"] / mcov).astype(np.float32),
                altbq=np.where(pu["altn"] > 0, pu["altbq"] / np.maximum(pu["altn"], 1), np.nan).astype(np.float32),
                clipf=(clipw / covd).astype(np.float32))


def window_take(arr, p, d, dr, fill=np.nan):
    q = p + d
    ok = (q >= dr.cstart[p]) & (q < dr.cend[p])
    out = np.full(len(p), fill, dtype=np.float32)
    out[ok] = arr[q[ok]]
    return out


# --------------------------------------------------------------------------- table
def build_feature_table(assembly_fasta, illumina_bam, ont_bam, features_json=None, verbose=True):
    """Returns (meta DataFrame, X float32 array in features.json order, Draft)."""
    dr = Draft(assembly_fasta)
    T, slot_tabs = {}, {}
    for t, bam in (("il", illumina_bam), ("on", ont_bam)):
        pu = pileup_bam(bam, dr)
        slot_tabs[t] = pu.pop("slots")
        T[t] = tech_arrays(dict(pu, slots=slot_tabs[t]), dr)
        if verbose:
            print(f"[pileup {t}] {pu['n_reads']:,} reads")
        del pu

    cand = dr.code == 4
    for t in TECHS:
        cand |= (T[t]["cov"] > 0) & (1 - T[t]["match"] >= CAND_FRAC[t])
    pb = np.flatnonzero(cand)

    sl = None
    for t in TECHS:
        s = slot_tabs[t].rename(columns={b: f"{t}_n{b}" for b in "ACGT"})
        sl = s if sl is None else sl.merge(s, on=["anchor", "j"], how="outer")
    sl = sl.fillna(0).sort_values(["anchor", "j"]).reset_index(drop=True)
    ok = np.zeros(len(sl), bool)
    for t in TECHS:
        n = sl[[f"{t}_n{b}" for b in "ACGT"]].sum(axis=1).values
        cov = T[t]["cov"][sl.anchor.values.astype(np.int64)]
        sl[f"{t}_support"] = (n / np.maximum(cov, 1)).astype(np.float32)
        ok |= (n >= SLOT_MIN_READS) & (sl[f"{t}_support"].values >= SLOT_MIN_FRAC[t])
    rank = sl.groupby("anchor").cumcount().values + 1
    sl["ok"] = ok & (sl.j.values == rank)
    sl = sl[sl.groupby("anchor")["ok"].cumprod().astype(bool)].drop(columns="ok").reset_index(drop=True)
    anc = sl.anchor.values.astype(np.int64)

    p = np.concatenate([pb, anc]).astype(np.int64)
    slot = np.concatenate([np.zeros(len(pb), np.int64), sl.j.values.astype(np.int64)])
    is_slot = slot > 0; nb = len(pb)
    F = {}
    F["is_slot"] = is_slot.astype(np.float32); F["slot_idx"] = slot.astype(np.float32)
    F["draft_base"] = np.where(is_slot, 4, dr.code[p]).astype(np.float32)
    for d in range(-W, W + 1):
        F[f"dnb_{d}"] = window_take(dr.code.astype(np.float32), p, d, dr, fill=5)
    F["hp_len"] = (dr.run_end[p] - dr.run_start[p] + 1).astype(np.float32)
    F["hp_pos"] = (p - dr.run_start[p]).astype(np.float32)
    nxt = np.minimum(p + 1, dr.cend[p] - 1)
    F["hp_len_next"] = (dr.run_end[nxt] - dr.run_start[nxt] + 1).astype(np.float32)
    F["dist_to_contig_end"] = np.minimum(p - dr.cstart[p], dr.cend[p] - 1 - p).astype(np.float32)
    oh = [np.concatenate([[0], np.cumsum(dr.code == b)]) for b in range(4)]
    lo = np.maximum(p - 25, dr.cstart[p]); hi = np.minimum(p + 26, dr.cend[p])
    comp = np.stack([(c[hi] - c[lo]) for c in oh]).astype(np.float32) / (hi - lo)
    F["gc_50"] = comp[1] + comp[2]
    F["entropy_50"] = -(comp * np.log2(np.where(comp > 0, comp, 1))).sum(0)

    for t in TECHS:
        A = T[t]
        for nm in ["cov", "mq", "bq", "altbq", "sb", "clipf", "insf"]:
            F[f"{t}_{nm}"] = A[nm][p]
        fr = np.zeros((5, len(p)), np.float32)
        fr[:, :nb] = A["sym"][:, pb]
        cnts = sl[[f"{t}_n{b}" for b in "ACGT"]].values.T.astype(np.float32)
        fr[:4, nb:] = cnts / np.maximum(A["cov"][anc], 1)
        fr[4, nb:] = np.clip(1 - fr[:4, nb:].sum(0), 0, 1)
        for k, b in enumerate("ACGT-"):
            F[f"{t}_f{b if b != '-' else 'gap'}"] = fr[k]
        srt = np.sort(fr, 0)
        F[f"{t}_top_sym"] = fr.argmax(0).astype(np.float32)
        F[f"{t}_top_frac"] = srt[-1]; F[f"{t}_margin"] = srt[-1] - srt[-2]
        db = F["draft_base"].astype(np.int64)
        F[f"{t}_f_draft"] = np.where(db < 4, fr[np.minimum(db, 3), np.arange(len(p))], np.nan).astype(np.float32)
        F[f"{t}_alt_max"] = np.where(db < 4, np.max(np.where(np.arange(5)[:, None] == db, -1, fr), 0),
                                     np.nan).astype(np.float32)
        sup = np.full(len(p), np.nan, np.float32); sup[nb:] = sl[f"{t}_support"].values
        prev = np.full(len(p), np.nan, np.float32)
        prev[nb:] = sl.groupby("anchor")[f"{t}_support"].shift(1).fillna(1.0).values
        F[f"{t}_slot_support"] = sup; F[f"{t}_slot_prev_support"] = prev
        F[f"{t}_slot_drop"] = (sup / np.maximum(prev, 1e-6)).astype(np.float32)
        for d in range(-W, W + 1):
            if d == 0:
                continue
            F[f"{t}_match_{d}"] = window_take(A["match"], p, d, dr)
            F[f"{t}_gap_{d}"] = window_take(A["gapf"], p, d, dr)
            F[f"{t}_ins_{d}"] = window_take(A["insf"], p, d, dr)
    F["tech_agree"] = (F["il_top_sym"] == F["on_top_sym"]).astype(np.float32)

    order = load_feature_order(features_json) if features_json else list(F)
    missing = [c for c in order if c not in F]
    if missing:
        raise ValueError(f"features.json lists columns not built here: {missing[:10]}")
    X = np.column_stack([F[c].astype(np.float32) for c in order])   # NaN kept: LightGBM/ONNX handles missing

    meta = pd.DataFrame({
        "contig": dr.cid[p].astype(np.int16),
        "contig_name": np.array(dr.names)[dr.cid[p]],
        "gpos": p,
        "position_1based": p - dr.offs[dr.cid[p]] + 1,
        "slot": slot.astype(np.int16),
        "draft_base": F["draft_base"].astype(np.int8),
    })
    return meta, X, dr