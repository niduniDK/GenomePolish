from collections import Counter
import math

import os
import numpy as np
import pandas as pd
import onnxruntime as ort
import pysam
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import time

from .aligner import Aligner
# from .utils.extract_illumina_features import extract_illumina_features
# from .utils.extract_ont_features import extract_ont_features
from .utils.extract_pileup_features import extract_all


FEATURE_COLUMNS = (
    "distance_to_contig_end",
    "illumina_coverage",
    "illumina_mismatch_rate",
    "illumina_insertion_rate",
    "illumina_deletion_rate",
    "illumina_mean_mapq",
    "illumina_strand_bias",
    "illumina_softclip_rate",
    "illumina_A_fraction",
    "illumina_C_fraction",
    "illumina_G_fraction",
    "illumina_T_fraction",
    "illumina_alt_mean_bq",
    "ont_coverage",
    "ont_mismatch_rate",
    "ont_insertion_rate",
    "ont_deletion_rate",
    "ont_mean_mapq",
    "ont_strand_bias",
    "ont_softclip_rate",
    "ont_A_fraction",
    "ont_C_fraction",
    "ont_G_fraction",
    "ont_T_fraction",
    "ont_alt_mean_bq",
    "gc_content",
    "homopolymer_length",
    "is_homopolymer",
    "homopolymer_position",
    "distance_to_homopolymer",
    "sequence_complexity",
)


def preprocess(feature_table, feature_columns=FEATURE_COLUMNS):
    """Return the complete ordered numeric feature matrix for inference."""
    if isinstance(feature_table, (str, bytes)):
        table = pd.read_csv(feature_table)
    elif isinstance(feature_table, pd.DataFrame):
        # table = feature_table.copy()
        table = feature_table
    else:
        raise TypeError("feature_table must be a CSV path or pandas DataFrame")

    if "contig" not in table.columns:
        raise ValueError("Feature table must contain 'contig'")

    if "position" not in table.columns:
        if "assembly_position" in table.columns:
            table = table.rename(columns={"assembly_position": "position"})
        else:
            raise ValueError(
                "Feature table must contain 'position' or 'assembly_position'"
            )

    missing = [column for column in feature_columns if column not in table]
    if missing:
        raise ValueError(f"Feature table is missing columns: {missing}")

    # values = table.loc[:, list(feature_columns)].apply(
    #     pd.to_numeric,
    #     errors="raise",
    # )
    # if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
    #     raise ValueError("Feature table contains NaN or infinite feature values")

    # return values.to_numpy(dtype=np.float32)

    X = table.loc[:, list(feature_columns)].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Feature table contains NaN or infinite feature values")
    return X


# def _sequence_context(sequence, position, window_size=21):
#     base = sequence[position]
#     left = position
#     right = position
#     while left > 0 and sequence[left - 1] == base:
#         left -= 1
#     while right < len(sequence) - 1 and sequence[right + 1] == base:
#         right += 1
#     run_length = right - left + 1
#     is_homopolymer = int(base in "ACGT" and run_length >= 4)
#     homopolymer_position = position - left + 1 if is_homopolymer else 0
#     if is_homopolymer:
#         distance_to_homopolymer = 0
#     else:
#         distance_to_homopolymer = -1
#         for index in range(len(sequence)):
#             candidate = sequence[index]
#             start = index
#             while start > 0 and sequence[start - 1] == candidate:
#                 start -= 1
#             end = index
#             while end < len(sequence) - 1 and sequence[end + 1] == candidate:
#                 end += 1
#             if end - start + 1 >= 4:
#                 distance_to_homopolymer = min(
#                     abs(position - start), abs(position - end)
#                 )
#                 break

#     half_window = window_size // 2
#     window = sequence[
#         max(0, position - half_window) : min(len(sequence), position + half_window + 1)
#     ]
#     valid_bases = [item for item in window if item in "ACGT"]
#     gc_content = (
#         sum(item in "GC" for item in valid_bases) / len(valid_bases)
#         if valid_bases
#         else 0.0
#     )
#     counts = Counter(window)
#     sequence_complexity = (
#         -sum(
#             (count / len(window)) * math.log2(count / len(window))
#             for count in counts.values()
#         )
#         if window
#         else 0.0
#     )
#     return {
#         "distance_to_contig_end": min(position, len(sequence) - position - 1),
#         "gc_content": gc_content,
#         "homopolymer_length": run_length,
#         "is_homopolymer": is_homopolymer,
#         "homopolymer_position": homopolymer_position,
#         "distance_to_homopolymer": distance_to_homopolymer,
#         "sequence_complexity": sequence_complexity,
#     }


# def build_sequence_feature_table(assembly_fasta, window_size=21):
#     """Build the assembly and sequence features expected by the model."""
#     assembly_fasta = Path(assembly_fasta)
#     if not assembly_fasta.is_file():
#         raise FileNotFoundError(f"Assembly FASTA not found: {assembly_fasta}")
#     rows = []
#     fasta = pysam.FastaFile(str(assembly_fasta))
#     try:
#         for contig in fasta.references:
#             sequence = fasta.fetch(contig).upper()
#             for position, base in enumerate(sequence):
#                 row = {
#                     "contig": contig,
#                     "position": position + 1,
#                     "assembly_base": base,
#                 }
#                 row.update(_sequence_context(sequence, position, window_size))
#                 rows.append(row)
#     finally:
#         fasta.close()
#     return pd.DataFrame(rows)

def _contig_features(sequence, window_size=21):
    """All per-base sequence features for one upper-case contig, as numpy arrays."""
    L = len(sequence)
    s = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    idx = np.arange(L)

    # homopolymer runs
    change = np.flatnonzero(s[1:] != s[:-1]) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, L] - 1
    run_len = ends - starts + 1
    run_id = np.repeat(np.arange(len(starts)), run_len)
    length, left = run_len[run_id], starts[run_id]
    is_acgt = np.isin(s, np.frombuffer(b"ACGT", np.uint8))
    is_hp = is_acgt & (length >= 4)

    long_runs = np.flatnonzero(run_len >= 4)          # same rule as the old loop:
    if len(long_runs):                                 # distance to the FIRST long run
        fs, fe = starts[long_runs[0]], ends[long_runs[0]]
        dist = np.minimum(np.abs(idx - fs), np.abs(idx - fe))
    else:
        dist = np.full(L, -1)

    # sliding-window counts via prefix sums
    half = window_size // 2
    lo, hi = np.maximum(0, idx - half), np.minimum(L, idx + half + 1)
    wlen = hi - lo

    def window_count(mask):
        c = np.concatenate(([0], np.cumsum(mask, dtype=np.int32)))
        return c[hi] - c[lo]

    gc, valid = window_count((s == ord("G")) | (s == ord("C"))), window_count(is_acgt)
    entropy = np.zeros(L)
    for b in np.unique(s):
        p = window_count(s == b) / wlen
        nz = p > 0
        entropy[nz] -= p[nz] * np.log2(p[nz])

    return {
        "distance_to_contig_end": np.minimum(idx, L - idx - 1),
        "gc_content": np.divide(gc, valid, out=np.zeros(L), where=valid > 0).astype(np.float32),
        "homopolymer_length": length,
        "is_homopolymer": is_hp.astype(np.int8),
        "homopolymer_position": np.where(is_hp, idx - left + 1, 0),
        "distance_to_homopolymer": np.where(is_hp, 0, dist),
        "sequence_complexity": entropy.astype(np.float32),
    }


def build_sequence_feature_table(assembly_fasta, window_size=21):
    """Build the assembly and sequence features expected by the model."""
    assembly_fasta = Path(assembly_fasta)
    if not assembly_fasta.is_file():
        raise FileNotFoundError(f"Assembly FASTA not found: {assembly_fasta}")
    frames = []
    fasta = pysam.FastaFile(str(assembly_fasta))
    try:
        for contig in fasta.references:
            sequence = fasta.fetch(contig).upper()
            L = len(sequence)
            if L == 0:
                continue
            # frames.append(pd.DataFrame({
            #     "contig": np.full(L, contig, dtype=object),
            #     "position": np.arange(1, L + 1),
            #     "assembly_base": np.frombuffer(sequence.encode("ascii"), dtype="S1").astype("U1"),
            #     **_contig_features(sequence, window_size),
            # }))
            frames.append(pd.DataFrame({
                "contig": pd.Categorical([contig] * L),
                "position": np.arange(1, L + 1, dtype=np.int32),
                "assembly_base": pd.Categorical(
                    np.frombuffer(sequence.encode("ascii"), dtype="S1").astype("U1")),
                **{k: v.astype(np.float32) for k, v in _contig_features(sequence, window_size).items()},
            }))
    finally:
        fasta.close()
    return pd.concat(frames, ignore_index=True)


def build_feature_table(illumina_bam, ont_bam, assembly_fasta, output_csv=None):
    """Extract and merge the complete feature table from two BAM files.

    The assembly provides the seven sequence-context features required by the
    trained ONNX model in addition to the 24 read-alignment features.
    """
    illumina_bam = Path(illumina_bam)
    ont_bam = Path(ont_bam)
    if not illumina_bam.is_file():
        raise FileNotFoundError(f"Illumina BAM not found: {illumina_bam}")
    if not ont_bam.is_file():
        raise FileNotFoundError(f"ONT BAM not found: {ont_bam}")

    # feats = extract_all({"illumina": illumina_bam, "ont": ont_bam})
    # sequence = build_sequence_feature_table(assembly_fasta)
    # key = ["contig", "position"]

    # aligned = all(
    #     len(df) == len(sequence)
    #     and (df["position"].to_numpy() == sequence["position"].to_numpy()).all()
    #     and (df["contig"].to_numpy() == sequence["contig"].to_numpy()).all()
    #     for df in feats.values()
    # )
    # if aligned:   # same contig order and length as the FASTA: plain column concat
    #     table = pd.concat(
    #         [sequence.reset_index(drop=True),
    #          feats["ont"].drop(columns=key),
    #          feats["illumina"].drop(columns=key)],
    #         axis=1,
    #     )
    # else:         # fallback: key-based alignment (slower)
    #     seq_idx = sequence.set_index(key)
    #     table = pd.concat(
    #         [seq_idx] + [feats[t].set_index(key).reindex(seq_idx.index)
    #                      for t in ("ont", "illumina")],
    #         axis=1,
    #     ).reset_index()

    # table = table[["contig", "position", "assembly_base", *FEATURE_COLUMNS]]
    # table.loc[:, list(FEATURE_COLUMNS)] = table.loc[:, list(FEATURE_COLUMNS)].fillna(
    #     0.0
    # )

    t = time.perf_counter()
    feats = extract_all({"illumina": illumina_bam, "ont": ont_bam})
    print(f"[extract_all] {time.perf_counter() - t:.1f}s"); t = time.perf_counter()
    sequence = build_sequence_feature_table(assembly_fasta)
    print(f"[sequence features] {time.perf_counter() - t:.1f}s"); t = time.perf_counter()

    # feats = extract_all({"illumina": illumina_bam, "ont": ont_bam})
    # sequence = build_sequence_feature_table(assembly_fasta)
    key = ["contig", "position"]
    N = len(sequence)
    col = {c: i for i, c in enumerate(FEATURE_COLUMNS)}
    M = np.zeros((N, len(FEATURE_COLUMNS)), np.float32)

    for c in FEATURE_COLUMNS:                       # sequence features
        if c in sequence.columns:
            M[:, col[c]] = sequence[c].to_numpy()

    for tech, df in feats.items():                  # read features
        aligned = (len(df) == N
                   and (df["position"].to_numpy() == sequence["position"].to_numpy()).all()
                   and (df["contig"].astype(str).to_numpy() == sequence["contig"].astype(str).to_numpy()).all())
        if not aligned:                             # slow path: align by key
            df = df.set_index(key).reindex(pd.MultiIndex.from_frame(sequence[key])).reset_index()
        for c in df.columns:
            if c in col:
                M[:, col[c]] = np.nan_to_num(df[c].to_numpy(), nan=0.0)
    del feats

    table = pd.concat(
        [sequence[["contig", "position", "assembly_base"]],
         pd.DataFrame(M, columns=list(FEATURE_COLUMNS), copy=False)],
        axis=1,
    )
    
    print(f"[merge] {time.perf_counter() - t:.1f}s")
    del sequence, M

    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_csv, index=False)

    return table


class ErrorDetectionModel:
    def __init__(self, model_path, providers=["CPUExecutionProvider"]):
        so = ort.SessionOptions()
        # so.intra_op_num_threads = len(os.sched_getaffinity(0))
        so.intra_op_num_threads = min(len(os.sched_getaffinity(0)), 8)
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(model_path, so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def predict(
        self,
        feature_table=None,
        *,
        assembly_fasta=None,
        illumina_bam=None,
        ont_bam=None,
        output_csv=None,
        threads=4,
    ):

        if feature_table is None:
            feature_table = build_feature_table(
                illumina_bam,
                ont_bam,
                assembly_fasta,
                output_csv=output_csv,
            )

        # X = preprocess_for_base_err_detection(
        #     feature_table,
        #     assembly_fasta=assembly_fasta,
        #     illumina_bam=illumina_bam,
        #     ont_bam=ont_bam,
        #     output_csv=output_csv,
        #     threads=threads,
        # )
        # model_width = self.session.get_inputs()[0].shape[1]
        # if model_width != X.shape[1]:
        #     raise ValueError(
        #         f"Model expects {model_width} features, but inference produced {X.shape[1]}"
        #     )
        # # outputs = self.session.run(None, {self.input_name: X})
        # # labels = np.asarray(outputs[0]).reshape(-1)
        # # probability_maps = outputs[1]
        # # probabilities = np.asarray(
        # #     [
        # #         float(probability_map.get(int(label), 0.0))
        # #         for label, probability_map in zip(labels, probability_maps)
        # #     ]
        # # )
        # # label_names = {
        # #     0: "correct",
        # #     1: "mismatch",
        # #     2: "insertion",
        # #     3: "deletion",
        # # }
        # # metadata = feature_table.reset_index(drop=True).copy()
        # # metadata["assembly_position"] = metadata["position"]
        # # metadata["predicted_label"] = [
        # #     label_names.get(int(label), "correct") for label in labels
        # # ]
        # # metadata["error_proba"] = probabilities
        # # result = metadata
        # # result.to_csv(output_csv, index=False)
        # # return result

        # n = len(X)
        # labels = np.empty(n, np.int64)
        # probs = np.empty(n, np.float32)
        # step = 500_000
        # for i in range(0, n, step):
        #     lab, pm = self.session.run(None, {self.input_name: X[i:i + step]})
        #     lab = np.asarray(lab).reshape(-1)
        #     labels[i:i + len(lab)] = lab
        #     if isinstance(pm, np.ndarray):            # model exported without ZipMap
        #         probs[i:i + len(lab)] = pm[np.arange(len(lab)), lab]
        #     else:                                     # current model: list of dicts
        #         probs[i:i + len(lab)] = [m.get(int(l), 0.0) for l, m in zip(lab, pm)]
        # del X

        # codes = np.where((labels >= 0) & (labels <= 3), labels, 0)
        # result = feature_table.reset_index(drop=True)
        # result["assembly_position"] = result["position"]
        # result["predicted_label"] = pd.Categorical.from_codes(
        #     codes, categories=["correct", "mismatch", "insertion", "deletion"])
        # result["error_proba"] = probs
        # if output_csv is not None:
        #     result.to_csv(output_csv, index=False)
        # return result

        cols = list(FEATURE_COLUMNS)
        model_width = self.session.get_inputs()[0].shape[1]
        if model_width != len(cols):
            raise ValueError(f"Model expects {model_width} features, but inference uses {len(cols)}")

        n = len(feature_table)
        labels = np.empty(n, np.int8)
        probs = np.empty(n, np.float32)
        step = 500_000
        for i in range(0, n, step):
            X = feature_table.iloc[i:i + step][cols].to_numpy(dtype=np.float32)
            if not np.isfinite(X).all():
                raise ValueError("Feature table contains NaN or infinite feature values")
            lab, pm = self.session.run(None, {self.input_name: X})
            lab = np.asarray(lab).reshape(-1)
            labels[i:i + len(lab)] = lab
            if isinstance(pm, np.ndarray):
                probs[i:i + len(lab)] = pm[np.arange(len(lab)), lab]
            else:
                probs[i:i + len(lab)] = [m.get(int(l), 0.0) for l, m in zip(lab, pm)]
            del X, lab, pm

        feature_table["assembly_position"] = feature_table["position"]
        feature_table["predicted_label"] = pd.Categorical.from_codes(
            np.where((labels >= 0) & (labels <= 3), labels, 0),
            categories=["correct", "mismatch", "insertion", "deletion"])
        feature_table["error_proba"] = probs
        if output_csv is not None:
            feature_table.to_csv(output_csv, index=False)
        return feature_table


def preprocess_for_base_err_detection(
    feature_table=None,
    *,
    assembly_fasta=None,
    illumina_bam=None,
    ont_bam=None,
    output_csv=None,
    threads=4,
):
    if feature_table is None:
        feature_table = build_feature_table(
            illumina_bam,
            ont_bam,
            assembly_fasta,
            output_csv=output_csv,
        )
    return preprocess(feature_table)
