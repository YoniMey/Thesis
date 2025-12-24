"""
Fill missing TIMEX3 values in a PKL (dict[name -> Document]) using the corrected TimeML directory.

Goal:
- You have a PKL file that contains a dictionary: doc_name -> Document
- Some TIMEX3 in those Document objects are missing `Timex.value`
- You want to fill those missing values from `BaseLine/data/timeml_corrected`
  (matching documents by filename stem, and timexes primarily by `tid` / `Timex.id`)

Constraints / notes:
- Uses the existing `Document` + `Timex` classes (and the existing parser),
  so we don't re-implement TimeML parsing.
- Single mode: the input/output paths are configured by editing variables below
  (no command line flags).
- For now, this script prints results to stdout and writes a new PKL.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import pickle
import difflib
import re

from Document import Document
from entities import Timex


DEFAULT_CORRECTED_DIR = Path(__file__).parent / "data" / "timeml_corrected"

# =========================
# USER CONFIG (EDIT THESE)
# =========================
#
# Input PKL that contains: dict[name -> Document]
# Example:
#   PKL_IN_PATH = Path(r"C:\...\Experiments\BaseLine\data\TimebankNT\timebankNT_docs_clean.pkl")
PKL_IN_PATH = Path(__file__).parent / "data" / "TimebankNT" / "timebankNT_start_point_docs_clean.pkl"

# Output PKL path. If None, we save next to input as: <input_stem>_timex_filled.pkl
PKL_OUT_PATH: Optional[Path] = None

# Folder containing the corrected TimeML docs (*.tml)
CORRECTED_DIR = DEFAULT_CORRECTED_DIR

# If True, when TIMEX ids differ we try a fallback match by unique offsets.
ENABLE_OFFSETS_FALLBACK = True

# Context matching fallback (used when id + offsets matching fail).
# This helps when offsets drift between sources due to different whitespace/tokenization.
ENABLE_CONTEXT_FALLBACK = True
CONTEXT_WINDOW_CHARS = 50
CONTEXT_SIMILARITY_THRESHOLD = 0.72
CONTEXT_SIMILARITY_MIN_MARGIN = 0.05


def _has_value(value: Optional[str]) -> bool:
    return value is not None and str(value).strip() != ""


def _timex_has_value(timex: Timex) -> bool:
    return _has_value(getattr(timex, "value", None))


def _collect_tml_files(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted([p for p in root.rglob("*.tml") if p.is_file()])


def _index_by_stem(files: Iterable[Path]) -> Dict[str, List[Path]]:
    idx: Dict[str, List[Path]] = {}
    for p in files:
        idx.setdefault(p.stem, []).append(p)
    return idx


def _load_doc(path: Path) -> Document:
    # create_closure=False: this analysis only needs entities/timexs, not TLINK closure.
    return Document(html_path=str(path), create_closure=False, ignore_event_instances=True)


def _build_timex_by_id(timexs: Iterable[Timex]) -> Dict[str, Timex]:
    out: Dict[str, Timex] = {}
    for t in timexs:
        if getattr(t, "id", None):
            out[t.id] = t
    return out


def _build_timex_by_offsets(timexs: Iterable[Timex]) -> Dict[Tuple[int, int], List[Timex]]:
    out: Dict[Tuple[int, int], List[Timex]] = {}
    for t in timexs:
        offsets = getattr(t, "offsets", None)
        if offsets and len(offsets) == 2:
            out.setdefault(offsets, []).append(t)
    return out


def _norm_ws(s: str) -> str:
    # Normalize whitespace + case for more robust matching.
    return re.sub(r"\s+", " ", (s or "")).strip().casefold()


def _context_signature(
    *,
    doc_text: str,
    timex_text: Optional[str],
    offsets: Optional[Tuple[int, int]],
    window: int,
) -> str:
    """
    Return a normalized context string around the timex span.
    Format includes left/right context to disambiguate repeated surface texts.
    """
    text = doc_text or ""
    ttxt = timex_text or ""
    if offsets and len(offsets) == 2:
        start, end = offsets
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            left = text[max(0, start - window) : start]
            mid = text[start:end]
            right = text[end : min(len(text), end + window)]
            return _norm_ws(f"{left} <TIMEX> {mid} </TIMEX> {right}")
    # Fallback when offsets are unavailable/invalid
    return _norm_ws(f"<TIMEX> {ttxt} </TIMEX>")


def _best_context_match(
    a1_ctx: str,
    corrected_candidates: List[Tuple[Timex, str]],
    *,
    threshold: float,
    min_margin: float,
) -> Optional[Timex]:
    """
    Pick the best corrected timex candidate by context similarity.
    Returns a Timex only if:
    - best similarity >= threshold
    - best - second_best >= min_margin (to avoid ambiguous matches)
    """
    if not corrected_candidates:
        return None
    scored: List[Tuple[float, Timex]] = []
    for t, ctx in corrected_candidates:
        # difflib is stdlib and good enough for short local contexts
        score = difflib.SequenceMatcher(a=a1_ctx, b=ctx).ratio()
        scored.append((score, t))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_t = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    if best_score < threshold:
        return None
    if (best_score - second_score) < min_margin:
        return None
    return best_t


@dataclass
class DocStats:
    doc_id: str
    a1_path: Path
    corrected_path: Optional[Path]

    a1_timex_total: int = 0
    a1_timex_with_value: int = 0
    a1_timex_missing_value: int = 0

    matched_by_id: int = 0
    matched_by_offsets_unique: int = 0
    unmatched: int = 0

    corrected_value_present_for_a1_timex: int = 0
    recoverable_missing_value: int = 0  # missing in a1, but corrected has a value


@dataclass
class FillStats:
    docs_total: int = 0
    docs_with_corrected: int = 0
    docs_missing_corrected: int = 0
    corrected_stem_collisions: int = 0

    timex_total: int = 0
    timex_missing_value_before: int = 0
    filled_values: int = 0
    timex_missing_value_after: int = 0
    timex_type_filled: int = 0

    matched_by_id: int = 0
    matched_by_offsets_unique: int = 0
    matched_by_context: int = 0
    context_ambiguous_or_low_score: int = 0
    unmatched: int = 0


def fill_pkl_missing_timex_values(
    *,
    pkl_in: Path,
    pkl_out: Path,
    corrected_dir: Path,
    enable_offsets_fallback: bool = True,
) -> FillStats:
    """
    Load a PKL containing dict[name -> Document], fill missing Timex.value from
    the corrected TimeML directory, then save a new PKL.

    Matching:
    - Primary: Timex.id (tid)
    - Fallback (optional): unique offsets match
    """
    with open(pkl_in, "rb") as f:
        docs = pickle.load(f)

    if not isinstance(docs, dict):
        raise TypeError(f"Expected PKL to contain dict[name -> Document], got: {type(docs)}")

    corrected_files = _collect_tml_files(corrected_dir)
    corrected_by_stem = _index_by_stem(corrected_files)

    fs = FillStats()
    fs.docs_total = len(docs)
    fs.corrected_stem_collisions = sum(1 for _, paths in corrected_by_stem.items() if len(paths) > 1)

    # Cache corrected docs so we don't repeatedly parse the same file.
    corrected_doc_cache: Dict[str, Document] = {}

    for key, doc in docs.items():
        doc_id = getattr(doc, "name", None) or str(key)
        candidates = corrected_by_stem.get(doc_id, [])

        a1_timexs = list(getattr(doc, "timexs", []) or [])
        fs.timex_total += len(a1_timexs)

        if not candidates:
            fs.docs_missing_corrected += 1
            for t in a1_timexs:
                if not _timex_has_value(t):
                    fs.timex_missing_value_before += 1
                    fs.timex_missing_value_after += 1
            continue

        fs.docs_with_corrected += 1
        corrected_path = candidates[0]

        if doc_id in corrected_doc_cache:
            corrected_doc = corrected_doc_cache[doc_id]
        else:
            corrected_doc = _load_doc(corrected_path)
            corrected_doc_cache[doc_id] = corrected_doc

        corrected_timexs = list(getattr(corrected_doc, "timexs", []) or [])
        # NOTE: tid/id matching is disabled for now (per request).
        # corrected_by_id = _build_timex_by_id(corrected_timexs)
        corrected_by_offsets = _build_timex_by_offsets(corrected_timexs) if enable_offsets_fallback else {}
        corrected_by_text_ctx: Dict[str, List[Tuple[Timex, str]]] = {}
        if ENABLE_CONTEXT_FALLBACK:
            corr_text = getattr(corrected_doc, "text", "") or ""
            for ct in corrected_timexs:
                key_txt = _norm_ws(getattr(ct, "text", "") or "")
                ctx = _context_signature(
                    doc_text=corr_text,
                    timex_text=getattr(ct, "text", None),
                    offsets=getattr(ct, "offsets", None),
                    window=CONTEXT_WINDOW_CHARS,
                )
                corrected_by_text_ctx.setdefault(key_txt, []).append((ct, ctx))

        for t in a1_timexs:
            before_missing = not _timex_has_value(t)
            if before_missing:
                fs.timex_missing_value_before += 1

            matched = False
            corr_t = None

            # Primary: match by tid/id. (DISABLED)
            # t_id = getattr(t, "id", None)
            # if t_id and t_id in corrected_by_id:
            #     matched = True
            #     fs.matched_by_id += 1
            #     corr_t = corrected_by_id[t_id]
            #     if before_missing and _timex_has_value(corr_t):
            #         # Update in-place: safe because Timex hash/eq are based on (text,id) not value.
            #         t.value = corr_t.value
            #         fs.filled_values += 1

            # Fallback: match by offsets (only if unique).
            if not matched and enable_offsets_fallback:
                offsets = getattr(t, "offsets", None)
                if offsets and len(offsets) == 2:
                    candidates_off = corrected_by_offsets.get(offsets, [])
                    if len(candidates_off) == 1:
                        matched = True
                        fs.matched_by_offsets_unique += 1
                        corr_t = candidates_off[0]

            # Fallback: match by local context (surface text + surrounding chars).
            if not matched and ENABLE_CONTEXT_FALLBACK:
                a1_text = getattr(doc, "text", "") or ""
                a1_ctx = _context_signature(
                    doc_text=a1_text,
                    timex_text=getattr(t, "text", None),
                    offsets=getattr(t, "offsets", None),
                    window=CONTEXT_WINDOW_CHARS,
                )
                a1_key_txt = _norm_ws(getattr(t, "text", "") or "")
                candidates = corrected_by_text_ctx.get(a1_key_txt, [])
                corr_t = _best_context_match(
                    a1_ctx,
                    candidates,
                    threshold=CONTEXT_SIMILARITY_THRESHOLD,
                    min_margin=CONTEXT_SIMILARITY_MIN_MARGIN,
                )
                if corr_t is not None:
                    matched = True
                    fs.matched_by_context += 1
                else:
                    # only count "context attempted but failed" when there were candidates
                    if candidates:
                        fs.context_ambiguous_or_low_score += 1

            # Apply fills from the matched corrected timex (value + timex_type).
            if matched and corr_t is not None:
                # NOTE: use _has_value() here because corr_t.value is a string.
                if before_missing and _has_value(getattr(corr_t, "value", None)):
                    # Update in-place: safe because Timex hash/eq are based on (text,id) not value.
                    t.value = corr_t.value
                    fs.filled_values += 1

                # Fill TIMEX3 temporal type if missing on the PKL object
                if not _has_value(getattr(t, "timex_type", None)) and _has_value(getattr(corr_t, "timex_type", None)):
                    t.timex_type = corr_t.timex_type
                    fs.timex_type_filled += 1

            if not matched:
                fs.unmatched += 1

            if not _timex_has_value(t):
                fs.timex_missing_value_after += 1

    with open(pkl_out, "wb") as f:
        pickle.dump(docs, f)

    return fs


def _print_fill_summary(fs: FillStats, *, pkl_in: Path, pkl_out: Path, corrected_dir: Path) -> None:
    print("=== Fill missing TIMEX values from corrected ===")
    print(f"PKL in:        {pkl_in}")
    print(f"PKL out:       {pkl_out}")
    print(f"Corrected dir: {corrected_dir}")
    print("")
    print(f"Docs total:                 {fs.docs_total}")
    print(f"Docs with corrected match:  {fs.docs_with_corrected}")
    print(f"Docs missing corrected:     {fs.docs_missing_corrected}")
    print(f"Corrected stem collisions:  {fs.corrected_stem_collisions}")
    print("")
    print(f"TIMEX total:                {fs.timex_total}")
    print(f"TIMEX missing (before):     {fs.timex_missing_value_before}")
    print(f"Filled values:              {fs.filled_values}")
    print(f"TIMEX missing (after):      {fs.timex_missing_value_after}")
    print(f"TIMEX types filled:         {fs.timex_type_filled}")
    print("")
    print("Matching:")
    # tid/id matching currently disabled:
    # print(f"- matched by tid/id:         {fs.matched_by_id}")
    print(f"- matched by offsets unique: {fs.matched_by_offsets_unique}")
    print(f"- matched by context:        {fs.matched_by_context}")
    print(f"- context ambiguous/low:     {fs.context_ambiguous_or_low_score}")
    print(f"- unmatched:                 {fs.unmatched}")
    print("")
    print("=== Report ===")
    print(f"Modified TIMEXes (value filled): {fs.filled_values}")
    print(f"TIMEXes still missing value:     {fs.timex_missing_value_after}")


def main() -> None:
    pkl_in = PKL_IN_PATH
    if not pkl_in.exists():
        raise FileNotFoundError(
            "PKL_IN_PATH does not exist. Please edit PKL_IN_PATH at the top of this file.\n"
            f"Current value: {pkl_in}"
        )

    pkl_out = PKL_OUT_PATH if PKL_OUT_PATH is not None else pkl_in.with_name(f"{pkl_in.stem}_timex_filled.pkl")
    corrected_dir = CORRECTED_DIR

    fs = fill_pkl_missing_timex_values(
        pkl_in=pkl_in,
        pkl_out=pkl_out,
        corrected_dir=corrected_dir,
        enable_offsets_fallback=ENABLE_OFFSETS_FALLBACK,
    )
    _print_fill_summary(fs, pkl_in=pkl_in, pkl_out=pkl_out, corrected_dir=corrected_dir)


if __name__ == "__main__":
    main()


