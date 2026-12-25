"""Turn base-model predictions into decisions and a corrected genome (notebook Cell 19).

    classify()       prediction vs draft base and slot  -> change_type, error_type
    calibrate()      raw confidence                     -> p_correct
    decide()         rows -> events                     -> action: auto, auto (verify), review, keep
    apply_changes()  auto + auto (verify)               -> corrected contigs and the exact edits

Two names describe the same change:
    change_type  what is done to the draft:  sub, del (remove a base), ins (add a base)
    error_type   what is wrong with the draft, as in the rest of the dashboard:
                 mismatch, insertion (draft has an extra base), deletion (draft is missing a base)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = tuple("ACGT-")
GAP = 4
ERROR_TYPES = ("correct", "mismatch", "insertion", "deletion")
ERROR_OF_CHANGE = {"": "correct", "sub": "mismatch", "del": "insertion", "ins": "deletion"}

AUTO, VERIFY, REVIEW, KEEP = "auto", "auto (verify)", "review", "keep"
ACTIONS = (AUTO, VERIFY, REVIEW, KEEP)
APPLIED = (AUTO, VERIFY)

SUB, INS, DEL = 0, 1, 2          # same codes as visualizer.genome_diff


@dataclass(frozen=True)
class Calibration:
    curves: dict                 # change_type -> (confidence points, p_correct points)
    auto_min_p: float            # lowest p_correct allowed in an automatically applied event
    review_budget: int           # number of events per genome put forward for a human check
    max_auto_indel: int          # longest indel event applied without approval
    event_gap: int               # indel rows at most this far apart form one event

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        s = data["settings"]
        curves = {
            kind: (np.asarray(c["confidence"], float), np.asarray(c["p_correct"], float))
            for kind, c in data["calibrators"].items()
        }
        missing = {"sub", "ins", "del"} - set(curves)
        if missing:
            raise ValueError(f"Calibration file has no curve for: {sorted(missing)}")
        return cls(curves, s["AUTO_MIN_P"], s["REVIEW_BUDGET"], s["MAX_AUTO_INDEL"], s["EVENT_GAP"])


@dataclass
class BaseResult:
    """Everything the dashboard and the report files need."""
    table: pd.DataFrame
    corrected: dict              # contig -> sequence
    edits: dict                  # contig -> (pos0, kind, is_verify), in genome order
    calibration: Calibration


def classify(table):
    """Compare each prediction with the draft base (slot 0) or with 'no base' (insertion slot)."""
    pred = table["predicted_label"].astype(str).to_numpy()
    draft = table["draft_symbol"].astype(str).to_numpy()
    slot = table["slot"].to_numpy()
    kind = np.full(len(table), "", dtype=object)
    kind[(slot == 0) & (pred != draft)] = "sub"
    kind[(slot == 0) & (pred == "-")] = "del"
    kind[(slot > 0) & (pred != "-")] = "ins"
    table["change_type"] = pd.Categorical(kind, categories=["", "sub", "del", "ins"])
    table["error_type"] = pd.Categorical(
        [ERROR_OF_CHANGE[k] for k in kind], categories=list(ERROR_TYPES))
    return table


def calibrate(table, calibration):
    """p_correct for proposed changes. Rows that agree with the draft have no calibrator (NaN)."""
    p = np.full(len(table), np.nan)
    kind = table["change_type"].astype(str).to_numpy()
    confidence = table["confidence"].to_numpy(float)
    for name, (x, y) in calibration.curves.items():
        rows = kind == name
        p[rows] = np.interp(confidence[rows], x, y)      # clips outside the fitted range
    table["p_correct"] = p
    return table


def decide(table, calibration):
    """Group changes into events and choose an action for each event.

    * every substitution is its own event; indels within `event_gap` bases share one
    * safe to apply: lowest p_correct >= auto_min_p and at most max_auto_indel indel bases
    * gain = expected number of mistakes a human check would fix: sum(1 - p) for a safe event
      (it is applied), sum(p) for the others (they are not)
    * the review_budget events with the highest gain are checked: safe -> auto (verify), other -> review
    * the rest: safe -> auto, other -> keep the draft
    """
    n = len(table)
    event = np.full(n, -1, np.int64)
    action = np.full(n, KEEP, dtype=object)
    gain, p_min = np.full(n, np.nan), np.full(n, np.nan)

    kind = table["change_type"].astype(str).to_numpy()
    contig = pd.factorize(table["contig"])[0]
    position, slot = table["position"].to_numpy(np.int64), table["slot"].to_numpy(np.int64)
    order = np.lexsort((slot, position, contig))
    order = order[kind[order] != ""]
    if len(order):
        indel = order[kind[order] != "sub"]
        if len(indel):
            new = np.ones(len(indel), bool)
            new[1:] = ((contig[indel][1:] != contig[indel][:-1])
                       | (np.diff(position[indel]) > calibration.event_gap))
            event[indel] = np.cumsum(new) - 1
        sub = order[kind[order] == "sub"]
        event[sub] = event.max() + 1 + np.arange(len(sub))

        e, p = event[order], table["p_correct"].to_numpy()[order]
        count = int(e.max()) + 1
        low = np.ones(count)
        np.minimum.at(low, e, p)
        n_indel = np.bincount(e, weights=kind[order] != "sub", minlength=count)
        safe = (low >= calibration.auto_min_p) & (n_indel <= calibration.max_auto_indel)
        value = np.where(safe, np.bincount(e, weights=1 - p, minlength=count),
                         np.bincount(e, weights=p, minlength=count))
        queued = np.zeros(count, bool)
        queued[np.argsort(-value, kind="stable")[:calibration.review_budget]] = True
        queued &= value > 0
        chosen = np.select([safe & queued, safe, queued], [VERIFY, AUTO, REVIEW], KEEP)
        action[order], gain[order], p_min[order] = chosen[e], value[e], low[e]

    table["event"], table["gain"], table["p_min"] = event, gain, p_min
    table["action"] = pd.Categorical(action, categories=list(ACTIONS))
    return table


def apply_changes(table, draft):
    """Apply auto and auto (verify) rows. Each contig is rebuilt once from its draft pieces."""
    use = table[table["action"].isin(APPLIED) & (table["change_type"] != "")]
    corrected, edits = {}, {}
    groups = dict(list(use.groupby(use["contig"].astype(str), sort=False)))
    for name, sequence in zip(draft.names, draft.seqs):
        rows = groups.get(name)
        if rows is None:
            corrected[name] = sequence
            edits[name] = (np.zeros(0, np.int64), np.zeros(0, np.int8), np.zeros(0, bool))
            continue
        rows = rows.sort_values(["position", "slot"], kind="stable")
        parts, at, pos, kind = [], 0, [], []
        for p, change, base in zip(rows["position"].tolist(), rows["change_type"].astype(str),
                                   rows["predicted_label"].astype(str)):
            if change == "ins":                      # after base p, i.e. before 0-based index p
                parts.append(sequence[at:p]); parts.append(base)
                at = p; pos.append(p); kind.append(INS)
            else:
                parts.append(sequence[at:p - 1])
                if change == "sub":
                    parts.append(base)
                at = p; pos.append(p - 1); kind.append(SUB if change == "sub" else DEL)
        parts.append(sequence[at:])
        corrected[name] = "".join(parts)
        edits[name] = (np.array(pos, np.int64), np.array(kind, np.int8),
                       (rows["action"] == VERIFY).to_numpy())
    return corrected, edits


def polish_bases(table, draft, calibration):
    """classify -> calibrate -> decide -> apply."""
    table = decide(calibrate(classify(table), calibration), calibration)
    corrected, edits = apply_changes(table, draft)
    return BaseResult(table, corrected, edits, calibration)


REPORT_COLUMNS = ["contig", "position", "slot", "draft_symbol", "predicted_label", "confidence",
                  "p_correct", "change_type", "error_type", "event", "action", "gain", "p_min"]


def write_reports(result, directory):
    """changes.csv: every proposed change. review_queue.csv: events to check, most valuable first."""
    directory = Path(directory)
    changes = result.table.loc[result.table["change_type"] != "", REPORT_COLUMNS]
    changes = changes.sort_values(["contig", "position", "slot"], kind="stable")
    queue = changes[changes["action"].isin((VERIFY, REVIEW))]
    queue = queue.sort_values(["gain", "event", "position", "slot"],
                              ascending=[False, True, True, True], kind="stable")
    paths = directory / "changes.csv", directory / "review_queue.csv"
    changes.to_csv(paths[0], index=False)
    queue.to_csv(paths[1], index=False)
    return paths


def summarize(result):
    """One line per action, for the terminal."""
    t = result.table[result.table["change_type"] != ""]
    lines = [f"[base model] {len(result.table):,} rows checked, {len(t):,} proposed changes, "
             f"{t['event'].nunique():,} events"]
    for name in ACTIONS:
        rows = t[t["action"] == name]
        kinds = rows["change_type"].value_counts()
        lines.append(f"  {name:<14}{rows['event'].nunique():>7,} events | "
                     + ", ".join(f"{k} {int(kinds.get(k, 0)):,}" for k in ("sub", "ins", "del")))
    return "\n".join(lines)
