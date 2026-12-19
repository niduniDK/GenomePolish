#!/usr/bin/env python3
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pysam
import sys
import contextlib

import gc, multiprocessing as mp

from .cpu import usable_cpus

_BAMS = {}
CONSUMES_REF = np.array([1, 0, 1, 1, 0, 0, 0, 1, 1], bool)
CONSUMES_QUERY = np.array([1, 1, 0, 0, 1, 0, 0, 1, 1], bool)
BASE_LUT = np.full(256, 4, np.uint8)
for _i, _b in enumerate(b"ACGT"):
    BASE_LUT[_b] = _i

COUNT_TRAILING_SOFTCLIP_AS_INSERTION = True   # same switch as before
SUFFIXES = ["coverage", "mismatch_rate", "insertion_rate", "deletion_rate",
            "mean_mapq", "strand_bias", "softclip_rate",
            "A_fraction", "C_fraction", "G_fraction", "T_fraction", "alt_mean_bq"]

_MD = re.compile(r"(\d+)|(\^[A-Z]+)|([A-Z])")

def _pool_context():
    if sys.platform.startswith("linux") and "fork" in mp.get_all_start_methods():
        gc.collect(); gc.freeze()
        return mp.get_context("fork")
    return mp.get_context("spawn")

def _md_mismatch_offsets(md):
    pos, out = 0, []
    for num, dele, sub in _MD.findall(md):
        if num:
            pos += int(num)
        elif dele:
            pos += len(dele) - 1
        else:
            out.append(pos)
            pos += 1
    return np.asarray(out, np.int64)


def _expand(offsets, lens):
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, np.int64)
    starts = np.cumsum(lens) - lens
    return np.arange(total) + np.repeat(offsets - starts, lens)


def _bam(path):
    if path not in _BAMS:
        _BAMS[path] = pysam.AlignmentFile(path, "rb")
    return _BAMS[path]


def _region(task):
    """Features for [start, end) of one contig. Returns an (n, 12) float32 matrix."""
    bam_path, contig, start, end = task
    n = end - start
    cov = np.zeros(n, np.int32); mm = np.zeros(n, np.int32)
    dele = np.zeros(n, np.int32); ins = np.zeros(n, np.int32)
    fwd = np.zeros(n, np.int32); rev = np.zeros(n, np.int32)
    sc = np.zeros(n, np.int32); mapq_sum = np.zeros(n, np.int64)
    alt_sum = np.zeros(n, np.int64); alt_n = np.zeros(n, np.int32)
    base = np.zeros((4, n), np.int32)

    def clip(idx):
        return idx[(idx >= start) & (idx < end)] - start

    with contextlib.nullcontext(_bam(bam_path)) as bam:
    # with pysam.AlignmentFile(bam_path, "rb") as bam:
        for read in bam.fetch(contig, start, end):
            if (read.is_unmapped or read.is_secondary
                    or read.is_supplementary or not read.cigartuples):
                continue
            ct = np.asarray(read.cigartuples, dtype=np.int64)
            op, ln = ct[:, 0], ct[:, 1]
            ref_adv = ln * CONSUMES_REF[op]
            if ref_adv.sum() == 0:
                continue
            q_adv = ln * CONSUMES_QUERY[op]
            rs = read.reference_start
            last_ref = read.reference_end - 1
            ref_off = rs + np.cumsum(ref_adv) - ref_adv
            q_off = np.cumsum(q_adv) - q_adv

            if op[0] == 4 and ln[0] > 0 and start <= rs < end:
                sc[rs - start] += 1
            if op[-1] == 4 and ln[-1] > 0:
                if last_ref != rs and start <= last_ref < end:
                    sc[last_ref - start] += 1
                if COUNT_TRAILING_SOFTCLIP_AS_INSERTION and start <= last_ref < end:
                    ins[last_ref - start] += int(ln[-1])

            m = (op == 0) | (op == 7) | (op == 8)
            ridx = _expand(ref_off[m], ln[m])
            qidx = _expand(q_off[m], ln[m])
            inr = (ridx >= start) & (ridx < end)
            if not inr.all():
                ridx, qidx = ridx[inr], qidx[inr]
            r = ridx - start

            seq = np.frombuffer(read.query_sequence.upper().encode(), np.uint8)
            code = BASE_LUT[seq[qidx]]
            cov[r] += 1
            mapq_sum[r] += read.mapping_quality
            (rev if read.is_reverse else fwd)[r] += 1
            ok = code < 4
            base[code[ok], r[ok]] += 1

            if not read.has_tag("MD"):
                raise ValueError(
                    f"{bam_path}: read {read.query_name} has no MD tag. "
                    "Re-align with minimap2 --MD, or run `samtools calmd`.")
            k = _md_mismatch_offsets(read.get_tag("MD"))
            if len(k):
                md_adv = ln * (m | (op == 2))
                md_start = np.cumsum(md_adv) - md_adv
                ms, ro, qo = md_start[m], ref_off[m], q_off[m]
                j = np.searchsorted(ms, k, side="right") - 1
                bi = ro[j] + (k - ms[j])
                qi = qo[j] + (k - ms[j])
                kk = (bi >= start) & (bi < end)
                q = read.query_qualities
                qual_at = (np.asarray(q, dtype=np.int32)[qi[kk]] if q is not None
                           else np.zeros(int(kk.sum()), np.int32))
                bi = bi[kk] - start
                mm[bi] += 1
                alt_sum[bi] += qual_at
                alt_n[bi] += 1

            d = op == 2
            if d.any():
                dele[clip(_expand(ref_off[d], ln[d]))] += 1

            i = (op == 1) & (ref_off > rs)
            if i.any():
                pos, w = ref_off[i] - 1, ln[i]
                keep = (pos >= start) & (pos < end)
                np.add.at(ins, pos[keep] - start, w[keep])

    has = cov > 0
    den = np.maximum(cov, 1)
    rate = lambda x: np.where(has, x / den, 0.0)
    alt = np.divide(alt_sum, alt_n, out=np.zeros(n), where=alt_n > 0)
    out = np.column_stack([
        cov, rate(mm), rate(ins), rate(dele), rate(mapq_sum),
        rate(np.abs(fwd - rev)), rate(sc),
        rate(base[0]), rate(base[1]), rate(base[2]), rate(base[3]), alt,
    ])
    return np.round(out, 6).astype(np.float32)


def _default_workers(cap=None):
    """Workers = SLURM allocation (or visible CPUs), capped."""
    cap = cap or int(os.environ.get("POLISH_MAX_WORKERS", 8))
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or len(os.sched_getaffinity(0))
    return max(1, min(n, cap))


def extract_all(bam_paths, workers=None, max_workers=None):
    """bam_paths: {"illumina": path, "ont": path} -> {"illumina": df, "ont": df}"""
    # workers = workers or len(os.sched_getaffinity(0))
    tasks, tags, cost = [], [], []
    for tech, path in bam_paths.items():
        with pysam.AlignmentFile(str(path), "rb") as b:
            lengths = {c: b.get_reference_length(c) for c in b.references}
        # BAM file size per assembly base ~ relative work per base for this technology
        weight = os.path.getsize(str(path)) / sum(lengths.values())
        step = 150_000 if tech == "illumina" else 300_000
        for contig, L in lengths.items():
            for s in range(0, L, step):
                e = min(s + step, L)
                tasks.append((str(path), contig, s, e))
                tags.append(tech)
                cost.append(weight * (e - s))

    workers = min(workers or _default_workers(max_workers), len(tasks))
    print(f"[extract] {workers} workers")

    gc.collect(); gc.freeze()
    ctx = _pool_context()
    ctx.set_forkserver_preload(["numpy", "pysam"])   # plus your extraction module path
    # with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
    with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        futures = {i: ex.submit(_region, tasks[i])
                   for i in sorted(range(len(tasks)), key=lambda i: -cost[i])}
        results = [futures[i].result() for i in range(len(tasks))]   # back in genomic order

    out = {}

    for tech in bam_paths:
        sel = [i for i, t in enumerate(tags) if t == tech]
        total = sum(tasks[i][3] - tasks[i][2] for i in sel)
        mat = np.empty((total, 12), np.float32)
        o = 0
        for i in sel:
            r = results[i]
            mat[o:o + len(r)] = r
            o += len(r)
            results[i] = None            # free each chunk once copied
        df = pd.DataFrame(mat, columns=[f"{tech}_{s}" for s in SUFFIXES], copy=False)
        df.insert(0, "position", np.concatenate(
            [np.arange(tasks[i][2] + 1, tasks[i][3] + 1) for i in sel]).astype(np.int32))
        df.insert(0, "contig", pd.Categorical(np.concatenate(
            [np.full(tasks[i][3] - tasks[i][2], tasks[i][1], dtype=object) for i in sel])))
        out[tech] = df
    return out
