"""Post-processing pipeline (v2).

This module is a deploy-friendly, modular rewrite of `utils/post_processor.py`.

Key goals:
- Keep the original *selection logic* for choosing number/code.
- Apply UAE-style text scoring + `list[list[str]]` handling to KSA as well.
- Provide composable, integration-friendly processors (no "shared" auto-routing).

Public entry points:
- `KSAPlatePostProcessor.process(...)`
- `UAEPlatePostProcessor.process(...)`

The returned structure is a plain dict for easy integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from collections import Counter, defaultdict
import re

# -------------------------
# Types
# -------------------------


@dataclass(frozen=True)
class TextBox:
    poly: List[Tuple[float, float]]
    x0: float
    y0: float
    x1: float
    y1: float
    cx: float
    cy: float
    w: float
    h: float


@dataclass(frozen=True)
class ScoredToken:
    text: str
    box: TextBox
    score: float


Buckets = Dict[str, List[Union[Tuple[str, TextBox], ScoredToken]]]

ClassifierResult = Union[
    Tuple[str, str, TextBox],
    Tuple[str, Dict[str, Any]],
    None,
]
TextsInput = Union[List[str], List[List[str]]]
ScoresInput = Union[None, List[float], List[List[float]]]

# -------------------------
# Geometry / Box building
# -------------------------


def build_boxes(
    texts: Sequence[Any], polys: Sequence[Sequence[Sequence[int]]]
) -> List[TextBox]:
    """Build `TextBox` objects from polygons.

    `texts` is only used for length validation and can be dummy.
    """
    if len(texts) != len(polys):
        raise ValueError(
            f"texts ({len(texts)}) and polys ({len(polys)}) must have same length"
        )

    boxes: List[TextBox] = []

    for poly in polys:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]

        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        w = x1 - x0
        h = y1 - y0

        boxes.append(
            TextBox(
                poly=[(float(x), float(y)) for x, y in poly],
                x0=float(x0),
                y0=float(y0),
                x1=float(x1),
                y1=float(y1),
                cx=float(cx),
                cy=float(cy),
                w=float(w),
                h=float(h),
            )
        )

    return boxes


def is_in_top_third(box: TextBox, frame_h: int = 176) -> bool:
    return box.cy <= int(frame_h * 0.28)


def _is_in_bottom_left_quarter(box: TextBox, frame_w: int, frame_h: int) -> bool:
    x_mid = frame_w * 0.5
    y_mid = frame_h * 0.5
    return (box.cx <= x_mid) and (box.cy >= y_mid)


def _is_in_bottom_right_quarter(
    box: TextBox, frame_w: int = 528, frame_h: int = 176
) -> bool:
    x_mid = frame_w * 0.5
    y_mid = frame_h * 0.5
    return (box.cx >= x_mid) and (box.cy >= y_mid)


def is_in_left_quarter(box: TextBox, frame_w: int = 528) -> bool:
    return box.cx <= (frame_w * 0.25)


def is_in_right_third(box: TextBox, frame_w: int = 528) -> bool:
    return box.cx >= (frame_w * (2.0 / 3.0))


def is_width_dominating(box: TextBox, frame_w: int, ratio: float = 0.80) -> bool:
    """
    True if the box width is >= ratio * frame_w.
    """
    if frame_w <= 0:
        return False
    return box.w >= ratio * frame_w


# -------------------------
# Text utils
# -------------------------

LETTER_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "R": "8",
}
DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}


def clean_text(text: str) -> Tuple[str, str]:
    """
    Returns:
      compact: Uppercase and keep only A-Z and 0-9 (no spaces).
      spaced : Uppercase and keep only A-Z, 0-9, and spaces (spaces preserved/normalized).
    """
    if not text:
        return "", ""

    t = text.upper()

    # preserve spaces (normalize any whitespace to single spaces)
    t_ws = re.sub(r"\s+", " ", t).strip()

    # remove everything except A-Z, 0-9, and spaces
    spaced = re.sub(r"[^A-Z0-9 ]", "", t_ws).strip()

    # remove spaces too
    compact = spaced.replace(" ", "")

    return compact, spaced


def digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digits = sum(ch.isdigit() for ch in text)
    return digits / len(text)


def _normalize_ambiguous(t: str, is_code: bool) -> str:
    """Normalize ambiguous characters for MIXED strings only."""
    t = t.upper()
    result_chars: List[str] = []

    if not is_code:
        for ch in t:
            if ch.isalpha():
                result_chars.append(LETTER_TO_DIGIT.get(ch, ch))
            else:
                result_chars.append(ch)
    else:
        for ch in t:
            if ch.isdigit():
                result_chars.append(DIGIT_TO_LETTER.get(ch, ch))
            else:
                result_chars.append(ch)

    return "".join(result_chars)


def split_tail_letters_token(
    text: str, number_idx: int, code_idx: int
) -> Optional[Tuple[str, str]]:
    """Try to split a mixed token into (digits_part, letters_part) using indices."""
    if len(text) <= 3:
        return None

    head, tail = text[:number_idx], text[code_idx:]
    head_final = ""
    tail_final = ""

    head_r = digit_ratio(head)
    tail_r = digit_ratio(tail)

    if head_r == 1.0:
        head_final = head
    else:
        head = _normalize_ambiguous(head, is_code=False)
        if digit_ratio(head) == 1.0:
            head_final = head
        else:
            for ch in head:
                if ch.isdigit():
                    head_final += ch
                else:
                    break

    if tail_r == 0.0:
        tail_final = tail
    else:
        tail = _normalize_ambiguous(tail, is_code=True)
        if digit_ratio(tail) == 0.0:
            tail_final = tail

    return head_final, tail_final


# -------------------------
# Scoring / candidate aggregation
# -------------------------


def _as_candidate_lists(
    texts: TextsInput, scores: ScoresInput, polys_len: int
) -> Tuple[List[List[str]], List[List[float]]]:
    """Normalize inputs to per-polygon candidate lists.

    - If `texts` is `List[str]`, each polygon gets one candidate.
    - If `texts` is `List[List[str]]`, used as-is.

    `scores`:
    - None -> 1.0 for each candidate
    - `List[float]` -> one score per polygon (paired with single candidate per polygon)
    - `List[List[float]]` -> per-polygon candidates scores
    """
    if len(texts) != polys_len:
        raise ValueError("texts and polys must have the same length")

    if texts and isinstance(texts[0], list):
        text_lists = texts  # type: ignore[assignment]
    else:
        text_lists = [[t] for t in texts]  # type: ignore[arg-type]

    if scores is None:
        score_lists = [[1.0 for _ in tl] for tl in text_lists]
    else:
        if len(scores) != polys_len:
            raise ValueError("scores and polys must have the same length")

        if scores and isinstance(scores[0], list):
            score_lists = scores  # type: ignore[assignment]
        else:
            score_lists = [[float(s)] for s in scores]  # type: ignore[arg-type]

    for i, (tl, sl) in enumerate(zip(text_lists, score_lists)):
        if len(tl) != len(sl):
            raise ValueError(f"texts[{i}] and scores[{i}] must have the same length")
    return text_lists, score_lists


def split_alpha_num_runs(s: str) -> List[str]:
    """
    Split into consecutive runs of letters or digits.
    Example: "MME7853A" -> ["MME", "7853", "A"]
    """
    if not s:
        return []
    return re.findall(r"[A-Za-z]+|\d+", s)


def aggregate_cleaned_scores_UAE(
    texts: TextsInput, scores: ScoresInput, polys_len: int
) -> List[Dict[str, float]]:
    """Aggregate scores per polygon by *cleaned* token value (sum of duplicates)."""
    text_lists, score_lists = _as_candidate_lists(texts, scores, polys_len=polys_len)
    seq_beam_scores = []

    if polys_len == 1:
        for beam, b_scores in zip(text_lists, score_lists):
            token_count = defaultdict(int)
            token_sum = defaultdict(float)  # sum(score * occurrences)
            token_max = defaultdict(float)  # optional: best single hit
            char_count = defaultdict(int)  # only for extracted single letters
            char_sum = defaultdict(float)  # weighted sum for extracted single letters
            for t, s in zip(beam, b_scores):
                tokens = []
                char_tokens = []
                compact, spaced = clean_text(t)
                if not spaced or spaced == "":
                    continue

                splits = spaced.split(" ")  # ---- ["A","J"]/["AJ"]

                if len(splits) == 1:  # --- ["AJ"]/["A"]
                    if len(splits[0]) == 1:  # ---- ["A"]
                        tokens.append(splits[0])  # ---- "A"

                    elif len(splits[0]) == 2:  # ---- ["AJ"]/["2Z"]
                        if splits[0][0] == splits[0][1]:
                            tokens.append(splits[0])
                        else:
                            if splits[0].isdigit():
                                tokens.append(splits[0])
                            normalized = _normalize_ambiguous(splits[0], is_code=True)
                            if normalized[0] == normalized[1]:  # ---- ["AA"]/["ZZ"]
                                tokens.append(
                                    normalized[0] + normalized[1]
                                )  # ---- "AA"

                                normalized = _normalize_ambiguous(
                                    splits[0], is_code=False
                                )
                                if (normalized[0] + normalized[1]).isdigit():
                                    tokens.append(
                                        normalized[0] + normalized[1]
                                    )  # ---- "52"

                            else:

                                char_tokens.append(splits[0][0])
                                char_tokens.append(splits[0][1])
                    else:
                        chunks = split_alpha_num_runs(splits[0])
                        for part in chunks:
                            if part.isalpha():
                                if len(part) > 1 and part[0] == part[1]:
                                    tokens.append(part)
                                else:
                                    tokens.append(part[0])
                            else:
                                tokens.append(part)

                elif len(splits) >= 2:

                    for part in (splits[0], splits[-1]):
                        if part == "":
                            continue
                        if len(part) == 1:  # ---- ["A"]/["5"]
                            tokens.append(part)  # ---- "A"/"5"

                        elif len(part) == 2:  # ---- ["AJ"]/["2Z"]

                            if part[0] == part[1]:
                                tokens.append(part)
                            else:
                                if part.isdigit():
                                    tokens.append(part)

                                normalized = _normalize_ambiguous(part, is_code=True)
                                if normalized[0] == normalized[1]:  # ---- ["AA"]/["ZZ"]
                                    tokens.append(
                                        normalized[0] + normalized[1]
                                    )  # ---- "AA"
                                else:

                                    char_tokens.append(part[0])
                                    char_tokens.append(part[1])
                        else:  # ---- ["AJX"]/["452"]/["4524792"]
                            tokens.append(part)

                if not tokens and not char_tokens:
                    continue
                c = Counter(tokens)  # counts within this one text candidate
                for tok, k in c.items():
                    token_count[tok] += k
                    token_sum[tok] += float(s) * k  # Σ(score * occurrences)
                    token_max[tok] = max(token_max[tok], float(s))

                # extracted letters: score, but will be filtered later
                cc = Counter(
                    [ch for ch in char_tokens if len(ch) == 1 and ch.isalpha()]
                )
                for ch, k in cc.items():
                    char_count[ch] += k
                    char_sum[ch] += float(s) * k

                for ch, cnt in char_count.items():
                    if cnt >= 2:
                        token_sum[ch] += char_sum[ch]

        beam_token_scores = dict(token_sum)  # this already includes frequency effect
        seq_beam_scores.append(beam_token_scores)
        return seq_beam_scores

    for beam, b_scores in zip(text_lists, score_lists):

        token_count = defaultdict(int)
        token_sum = defaultdict(float)  # sum(score * occurrences)
        token_max = defaultdict(float)  # optional: best single hit
        char_count = defaultdict(int)  # only for extracted single letters
        char_sum = defaultdict(float)  # weighted sum for extracted single letters
        for t, s in zip(beam, b_scores):
            tokens = []
            char_tokens = []
            compact, spaced = clean_text(t)
            if not spaced or spaced == "":
                continue

            splits = spaced.split(" ")  # ---- ["A","J"]/["AJ"]

            if len(splits) == 1:  # --- ["AJ"]/["A"]
                if len(splits[0]) == 1:  # ---- ["A"]
                    tokens.append(splits[0])  # ---- "A"

                elif len(splits[0]) == 2:  # ---- ["AJ"]/["2Z"]
                    if splits[0][0] == splits[0][1]:
                        tokens.append(splits[0])
                    else:
                        if splits[0].isdigit():
                            tokens.append(splits[0])
                        normalized = _normalize_ambiguous(splits[0], is_code=True)
                        if normalized[0] == normalized[1]:  # ---- ["AA"]/["ZZ"]
                            tokens.append(normalized[0] + normalized[1])  # ---- "AA"

                            normalized = _normalize_ambiguous(splits[0], is_code=False)
                            if (normalized[0] + normalized[1]).isdigit():
                                tokens.append(
                                    normalized[0] + normalized[1]
                                )  # ---- "52"

                        else:
                            char_tokens.append(splits[0][0])
                            char_tokens.append(splits[0][1])
                else:
                    tokens.append(splits[0])

            elif len(splits) >= 2:

                for part in (splits[0], splits[-1]):
                    if part == "":
                        continue
                    if len(part) == 1:  # ---- ["A"]/["5"]
                        tokens.append(part)  # ---- "A"/"5"

                    elif len(part) == 2:  # ---- ["AJ"]/["2Z"]

                        if part[0] == part[1]:
                            tokens.append(part)
                        else:
                            if part.isdigit():
                                tokens.append(part)

                            normalized = _normalize_ambiguous(part, is_code=True)
                            if normalized[0] == normalized[1]:  # ---- ["AA"]/["ZZ"]
                                tokens.append(
                                    normalized[0] + normalized[1]
                                )  # ---- "AA"
                            else:

                                char_tokens.append(part[0])
                                char_tokens.append(part[1])
                    else:  # ---- ["AJX"]/["452"]/["4524792"]
                        tokens.append(part)

            # ✅ IMPLEMENTATION: score each token by (text_score * frequency over beam)
            if not tokens and not char_tokens:
                continue
            c = Counter(tokens)  # counts within this one text candidate
            for tok, k in c.items():
                token_count[tok] += k
                token_sum[tok] += float(s) * k  # Σ(score * occurrences)
                token_max[tok] = max(token_max[tok], float(s))

            # extracted letters: score, but will be filtered later
            cc = Counter([ch for ch in char_tokens if len(ch) == 1 and ch.isalpha()])
            for ch, k in cc.items():
                char_count[ch] += k
                char_sum[ch] += float(s) * k

            for ch, cnt in char_count.items():
                if cnt >= 2:
                    token_sum[ch] += char_sum[ch]

        # ✅ one dict per beam (polygon)
        beam_token_scores = dict(token_sum)  # this already includes frequency effect
        seq_beam_scores.append(beam_token_scores)
    return seq_beam_scores


# ------------------------
# Scoring the KSA Tokens
# ------------------------


def is_in_lower_half(
    box, *, frame_h: Optional[int] = None, y_mid: Optional[float] = None
) -> bool:
    """
    Return True if `box` is in the lower half of the frame.

    You can provide either:
      - frame_h: image height in pixels (recommended), OR
      - y_mid: the y-coordinate that defines the half split (e.g., frame_h/2)

    If neither is provided, it falls back to: box.cy >= 0 (always True for normal images),
    so prefer passing frame_h (or y_mid).
    """
    cy = float(getattr(box, "cy"))

    if y_mid is not None:
        return cy >= float(y_mid)

    if frame_h is not None:
        return cy >= (float(frame_h) * 0.5)

    # Fallback: cannot decide without a reference frame; treat as "not filtered out".
    return True


def aggregate_cleaned_scores_KSA(
    texts,
    scores,
    boxes: List[TextBox],
    *,
    frame_h: Optional[int] = None,
    frame_w: Optional[int] = None,
) -> List[Dict[str, float]]:
    """
    KSA v0 (simple):
    - KSA plate code is always 3 chars.
    - If len(polys)==1 and poly[0] is width_dominating and in_lower_half:
        - For each candidate text in the beam:
            - clean -> spaced, compact
            - splits = spaced.split(" ")
            - if len(splits)==1:
                - code = last 3 chars of compact normalized as code
                - number = remaining prefix normalized as number
            - elif len(splits)>=2:
                - number = first split normalized as number
                - code = last split normalized as code
            - aggregate token_sum[token] += score * frequency
    Returns: list[dict] (one dict per beam/polygon), matching UAE function output style.
    """
    text_lists, score_lists = _as_candidate_lists(texts, scores, polys_len=len(boxes))

    seq_beam_scores: List[Dict[str, float]] = []

    def _process_beam_one_dominating_box(beam, b_scores) -> Dict[str, float]:
        token_count = defaultdict(int)
        token_sum = defaultdict(float)
        token_max = defaultdict(float)

        for t, s in zip(beam, b_scores):
            tokens: List[str] = []
            compact, spaced = clean_text(t)
            if not spaced:
                continue

            spaced = spaced.strip()
            if not spaced:
                continue

            splits = [p for p in spaced.split(" ") if p != ""]
            if len(splits) == 1:
                raw = splits[0].replace(" ", "")
                if len(raw) < 3:
                    continue
                code_raw = raw[-3:]
                num_raw = raw[:-3]

                code = _normalize_ambiguous(code_raw, is_code=True)
                R = digit_ratio(code)
                if code and R == 0.0:
                    tokens.append(code)

                if num_raw:
                    num = _normalize_ambiguous(num_raw, is_code=False)
                    R = digit_ratio(num)
                    if num and R == 1.0:
                        tokens.append(num)

            elif len(splits) >= 2:
                first = splits[0][:5]
                last = splits[-1][-3:]

                num = _normalize_ambiguous(first, is_code=False)
                R = digit_ratio(num)
                if num and R == 1.0:
                    tokens.append(num)

                code = _normalize_ambiguous(last, is_code=True)
                R = digit_ratio(code)
                if code and R == 0.0:
                    tokens.append(code)

            if not tokens:
                continue

            c = Counter(tokens)
            for tok, k in c.items():
                token_count[tok] += k
                token_sum[tok] += float(s) * k
                token_max[tok] = max(token_max[tok], float(s))
        return dict(token_sum)

    def _process_beam_one_box(
        beam: str,
        b_scores: float,
        box,  # TextBox (has cx, cy, etc.)
        frame_w: int,
        frame_h: int,
    ) -> Dict[str, float]:
        """
        One-box KSA logic (non-dominating case):
        - If box is in (left_bottom_quarter OR left_quarter): treat as NUMBER
            -> clean_text -> use compact -> normalize as number -> take first 6 chars as token
        - Else if box is in right_bottom_quarter: treat as CODE
            -> clean_text -> use compact -> normalize as code -> take first 3 chars as token
        Returns dict(token -> summed score) same structure as other _process_beam_* fns.
        """

        is_number_region = bool(
            _is_in_bottom_left_quarter(box, frame_w=frame_w, frame_h=frame_h)
        ) or bool(is_in_left_quarter(box, frame_w=frame_w))
        is_code_region = bool(
            _is_in_bottom_right_quarter(box, frame_w=frame_w, frame_h=frame_h)
        )

        token_sum = defaultdict(float)
        token_max = defaultdict(
            float
        )  # kept for parity / debugging if you need it later
        token_count = defaultdict(int)

        # If the box isn't in any expected region, skip.
        if not (is_number_region or is_code_region):
            return {}

        for t, s in zip(beam, b_scores):
            tokens: List[str] = []

            compact, _ = clean_text(t)
            raw = (compact or "").strip()
            if not raw:
                continue

            if is_number_region:
                norm = _normalize_ambiguous(raw, is_code=False)
                R = digit_ratio(norm)
                tok = (norm or "").strip()[:6]
                if tok and R == 1.0:
                    tokens.append(tok)

            elif is_code_region:
                norm = _normalize_ambiguous(raw, is_code=True)
                R = digit_ratio(norm)
                tok = (norm or "").strip()[:3]
                if tok and R == 0.0:
                    tokens.append(tok)

            if not tokens:
                continue

            c = Counter(tokens)
            for tok, k in c.items():
                token_count[tok] += k
                token_sum[tok] += float(s) * k
                token_max[tok] = max(token_max[tok], float(s))

        return dict(token_sum)

    if len(boxes) == 1:
        if is_width_dominating(boxes[0], frame_w=frame_w, ratio=0.75):
            beam_token_scores = _process_beam_one_dominating_box(
                text_lists[0], score_lists[0]
            )
            seq_beam_scores.append(beam_token_scores)

            return seq_beam_scores

    for idx, box in enumerate(boxes):
        beams = text_lists[idx]
        b_scores = score_lists[idx]
        if is_width_dominating(box, frame_w=frame_w, ratio=0.75) and is_in_lower_half(
            box=box, frame_h=frame_h
        ):
            beam_token_scores = _process_beam_one_dominating_box(beams, b_scores)
            seq_beam_scores[:] = [beam_token_scores]
            seq_beam_scores.extend({} for _ in range(len(boxes)))
            break
        else:
            beam_token_scores = _process_beam_one_box(
                beam=beams, b_scores=b_scores, box=box, frame_w=frame_w, frame_h=frame_h
            )
            seq_beam_scores.append(beam_token_scores)

    return seq_beam_scores


def is_too_small(
    box: TextBox, frame_w: int, frame_h: int, min_rel_area: float = 0.05
) -> bool:
    """
    True if box area < min_rel_area * frame area.
    """
    if frame_w <= 0 or frame_h <= 0:
        return True

    frame_area = float(frame_w) * float(frame_h)
    box_area = max(0.0, box.w) * max(0.0, box.h)  # or (box.x1-box.x0)*(box.y1-box.y0)
    return (box_area / frame_area) < float(min_rel_area)


def classify_token_UAE(cleaned: str, box: TextBox) -> ClassifierResult:
    """Copied from v1.1 (unchanged)."""
    dominant = False
    if is_too_small(box, frame_w=528, frame_h=176, min_rel_area=0.008):
        return None

    R = digit_ratio(cleaned)
    L = len(cleaned)

    if is_width_dominating(box, frame_w=528, ratio=0.80):
        dominant = True

    if L == 0:
        return None

    if L > 3:
        if R == 1.0:
            if L < 6:
                return ("number", cleaned, box)
            elif L > 6:
                return ("number", cleaned[-5:], box)

        elif R == 0.0:
            return ("semantic", cleaned, box)
        else:
            if R > 0.5:
                normalized = _normalize_ambiguous(cleaned, is_code=False)
                if digit_ratio(normalized) == 1.0:
                    return ("number", normalized[-5:], box)
            return ("semantic", cleaned, box)

    if L == 3:
        if R > 0.5:
            normalized = _normalize_ambiguous(cleaned, is_code=False)
            if digit_ratio(normalized) == 1.0:
                return ("number", normalized, box)
            return ("semantic", normalized, box)

        return ("semantic", cleaned, box)

    if L == 2:
        if R == 1.0:
            if dominant:
                return ("both", cleaned, box)
            if is_in_left_quarter(box) or is_in_top_third(box):
                return ("code", cleaned, box)
            if is_in_top_third(box):
                return ("code", cleaned, box)
            return ("number", cleaned, box)
        elif R == 0.0:
            return ("code", cleaned, box)
        elif R == 0.5:
            normalized_text = _normalize_ambiguous(cleaned, is_code=True)
            if (
                digit_ratio(normalized_text) == 0.0
                and normalized_text[0] == normalized_text[1]
            ):
                return ("code", normalized_text, box)

            normalized_num = _normalize_ambiguous(cleaned, is_code=False)
            if digit_ratio(normalized_num) == 1.0:
                if dominant:
                    return ("both", cleaned, box)
                if is_in_left_quarter(box) or is_in_top_third(box):
                    return ("code", cleaned, box)
                if is_in_top_third(box):
                    return ("code", cleaned, box)
            return ("semantic", cleaned, box)
        return ("semantic", cleaned, box)

    if L == 1:

        if R == 1.0:
            if dominant:
                return ("both", cleaned, box)
            if is_in_left_quarter(box) or is_in_top_third(box):
                return ("code", cleaned, box)
            if is_in_top_third(box):
                return ("code", cleaned, box)
            return ("number", cleaned, box)
        elif R == 0.0:
            return ("code", cleaned, box)
        return ("semantic", cleaned, box)

    return None


def classify_token_KSA(cleaned: str, box: TextBox) -> ClassifierResult:
    """Copied from v1.1 (unchanged)."""
    L = len(cleaned)
    if L == 0:
        return None

    R = digit_ratio(cleaned)

    if L > 3:
        if R == 1.0:
            if L < 6:
                return ("number", cleaned, box)
            else:
                return ("number", cleaned[:4], box)

        elif R == 0.0:
            if _is_in_bottom_right_quarter(box):
                return ("code", cleaned[:3], box)
            return ("semantic", cleaned, box)

        else:
            parts = split_tail_letters_token(cleaned, number_idx=4, code_idx=-3)
            if parts is None:
                return ("semantic", cleaned, box)
            num_part, code_part = parts
            return ("split", {"number": num_part, "code": code_part, "box": box})

    if L == 3:
        if R > 0.5:
            normalized = _normalize_ambiguous(cleaned, is_code=False)
            if digit_ratio(normalized) == 1.0:
                return ("number", normalized, box)
            return ("semantic", normalized, box)

        elif R < 0.5:
            normalized = _normalize_ambiguous(cleaned, is_code=True)
            if digit_ratio(normalized) == 0.0:
                return ("code", normalized, box)
            return ("semantic", normalized, box)

        return ("semantic", cleaned, box)

    if L == 2:
        if R == 1.0:
            return ("number", cleaned, box)
        elif R == 0.0:
            return ("code", cleaned, box)
        elif R == 0.5:
            normalized_text = _normalize_ambiguous(cleaned, is_code=True)
            if digit_ratio(normalized_text) == 0.0:
                return ("code", normalized_text, box)

            normalized_num = _normalize_ambiguous(cleaned, is_code=False)
            if digit_ratio(normalized_num) == 1.0:
                return ("number", normalized_num, box)

            return ("semantic", cleaned, box)

        return ("semantic", cleaned, box)

    if L == 1:
        if R == 1.0:
            return ("number", cleaned, box)
        elif R == 0.0:
            return ("code", cleaned, box)
        return ("semantic", cleaned, box)

    return None


def _phase1_classify_scored(
    *,
    polys: List[List[List[int]]],
    classifier: Callable[[str, TextBox], ClassifierResult],
    score_maps: List[Dict[str, float]],
) -> Dict[str, List[ScoredToken]]:
    """Shared implementation for Phase 1 that uses candidate scoring."""
    boxes = build_boxes([""] * len(polys), polys)

    numbers: List[ScoredToken] = []
    codes: List[ScoredToken] = []
    semantic_texts: List[ScoredToken] = []

    for i, box in enumerate(boxes):
        if not score_maps:
            continue
        score_map = score_maps[i]
        if not score_map:
            continue

        for cleaned, s in sorted(score_map.items(), key=lambda kv: kv[1], reverse=True):
            result = classifier(cleaned, box)
            if result is None:
                continue

            bucket = result[0]
            if bucket == "number":
                _, val, b = result
                if val[0] == "0":
                    continue
                numbers.append(ScoredToken(text=val, box=b, score=float(s)))
            elif bucket == "code":
                _, val, b = result
                codes.append(ScoredToken(text=val, box=b, score=float(s)))

            elif bucket == "both":
                _, val, b = result
                # numbers.append(ScoredToken(text=val, box=b, score=float(s)))
                codes.append(ScoredToken(text=val, box=b, score=float(s)))

            elif bucket == "semantic":
                _, val, b = result
                semantic_texts.append(ScoredToken(text=val, box=b, score=float(s)))

    return {"numbers": numbers, "codes": codes, "semantic_texts": semantic_texts}


# -------------------------
# Phase 2: refinement (merge adjacent pieces)
# -------------------------


def _height_ratio(b1: TextBox, b2: TextBox) -> float:
    if b1.h == 0 or b2.h == 0:
        return 0.0
    return max(b1.h, b2.h) / min(b1.h, b2.h)


def _vertical_overlap_ratio(b1: TextBox, b2: TextBox) -> float:
    overlap = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
    if overlap <= 0:
        return 0.0
    min_h = min(b1.h, b2.h)
    if min_h <= 0:
        return 0.0
    return overlap / min_h


def _horizontal_gap(b_left: TextBox, b_right: TextBox) -> float:
    return b_right.x0 - b_left.x1


def _can_merge_pair(
    t1: str,
    b1: TextBox,
    t2: str,
    b2: TextBox,
    *,
    max_total_len: int,
    min_len: int,
    max_gap_ratio: float = 0.4,
    max_height_ratio: float = 1.4,
    min_vert_overlap_ratio: float = 0.5,
) -> bool:
    if b1 == b2:
        return False

    if len(t1) + len(t2) > max_total_len or len(t1) + len(t2) < min_len:
        return False

    left_box, right_box = (b1, b2) if b1.cx <= b2.cx else (b2, b1)

    if _height_ratio(b1, b2) > max_height_ratio:
        return False

    avg_h = (b1.h + b2.h) / 2.0 if (b1.h + b2.h) > 0 else 1.0
    max_gap = max_gap_ratio * avg_h
    if abs(_horizontal_gap(left_box, right_box)) > max_gap:
        return False

    if _vertical_overlap_ratio(b1, b2) < min_vert_overlap_ratio:
        return False

    return True


def _merge_text_boxes(
    t1: str, b1: TextBox, t2: str, b2: TextBox
) -> Tuple[str, TextBox]:
    if b1.cx <= b2.cx:
        left_text, left_box = t1, b1
        right_text, right_box = t2, b2
    else:
        left_text, left_box = t2, b2
        right_text, right_box = t1, b1

    merged_text = left_text + right_text

    x0 = min(b1.x0, b2.x0)
    y0 = min(b1.y0, b2.y0)
    x1 = max(b1.x1, b2.x1)
    y1 = max(b1.y1, b2.y1)

    merged_box = TextBox(
        poly=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        cx=0.5 * (x0 + x1),
        cy=0.5 * (y0 + y1),
        w=x1 - x0,
        h=y1 - y0,
    )

    return merged_text, merged_box


def merge_adjacent_scored(
    entries: List[ScoredToken], *, max_total_len: int, min_total_len: int
) -> List[ScoredToken]:
    """Merge adjacent tokens within the same bucket until stable."""
    if not entries:
        return []

    changed = True
    current = entries[:]

    while changed:
        changed = False
        new_list: List[ScoredToken] = []
        used: set[int] = set()

        sorted_entries = sorted(current, key=lambda e: e.box.cx)
        n = len(sorted_entries)

        i = 0
        while i < n:
            if i in used:
                i += 1
                continue

            e1 = sorted_entries[i]
            merged_this = False

            for j in range(i + 1, n):
                if j in used:
                    continue

                e2 = sorted_entries[j]
                if _can_merge_pair(
                    e1.text,
                    e1.box,
                    e2.text,
                    e2.box,
                    max_total_len=max_total_len,
                    min_len=min_total_len,
                ):
                    merged_text, merged_box = _merge_text_boxes(
                        e1.text, e1.box, e2.text, e2.box
                    )
                    new_list.append(
                        ScoredToken(
                            text=merged_text, box=merged_box, score=e1.score + e2.score
                        )
                    )
                    used.add(i)
                    used.add(j)
                    merged_this = True
                    changed = True
                    break

            if not merged_this and i not in used:
                new_list.append(e1)
                used.add(i)

            i += 1

        current = new_list

    return current


# -------------------------
# Phase 3: selection (KEEP LOGIC)
# -------------------------


def _select_ksa_number(
    numbers: List[Tuple[str, TextBox]], frame_w: int, frame_h: int
) -> Optional[Tuple[str, TextBox]]:
    """Copied from v1.1 (unchanged)."""
    cand = [(t, b, s) for (t, b, s) in numbers if 1 <= len(t) and t.isdigit()]
    if not cand:
        return None

    bl_cand = [
        (t[:4], b, s)
        for (t, b, s) in cand
        if _is_in_bottom_left_quarter(b, frame_w, frame_h)
    ]
    if bl_cand:
        qx = frame_w * 0.25
        qy = frame_h * 0.75
        return [min(bl_cand, key=lambda e: (e[1].cx - qx) ** 2 + (e[1].cy - qy) ** 2)]

    return [max(cand, key=lambda e: len(e[0]))]


def _select_ksa_code(
    codes: List[Tuple[str, TextBox]], frame_w: int, frame_h: int
) -> Optional[Tuple[str, TextBox]]:
    """Copied from v1.1 (unchanged)."""
    candidates = [(t, b, s) for (t, b, s) in codes if len(t) == 3 and t.isalpha()]
    if not candidates:
        return None

    candidates = sorted(candidates, key=lambda e: e[1].cx)

    if len(candidates) == 1:
        return [candidates[0]]

    if len(candidates) == 2:
        (t1, b1, s1), (t2, b2, s2) = candidates
        is_ksa1 = t1.upper() == "KSA"
        is_ksa2 = t2.upper() == "KSA"

        if is_ksa1 and is_ksa2:
            return [("KSA", b1)]
        if is_ksa1 and not is_ksa2:
            return [(t2, b2)]
        if is_ksa2 and not is_ksa1:
            return (t1, b1)
        return [candidates[0]]

    non_ksa = [(t, b) for (t, b) in candidates if t.upper() != "KSA"]
    if non_ksa:
        return [non_ksa[0]]

    t0, b0 = max(candidates, key=lambda e: e[2])
    return [("KSA", b0)]


def select_ksa_number_and_code(
    *, buckets: Dict[str, List[ScoredToken]], frame_w: int, frame_h: int
) -> Tuple[Optional[Tuple[str, TextBox]], Optional[Tuple[str, TextBox]]]:
    numbers = [(t.text, t.box, t.score) for t in buckets.get("numbers", [])]
    codes = [(t.text, t.box, t.score) for t in buckets.get("codes", [])]

    number = _select_ksa_number(numbers, frame_w, frame_h)
    code = _select_ksa_code(codes, frame_w, frame_h)
    return number, code


def _select_uae_number(
    numbers: List[ScoredToken], frame_w: int, frame_h: int, polys_length: int
) -> Optional[List[Tuple[str, TextBox, float]]]:
    """Maintains v1.1 behavior: returns top-5 candidates (not a single best)."""
    cand = [
        (t.text, t.box, t.score)
        for t in numbers
        if t.text.isdigit() and len(t.text) >= 1
    ]
    if not cand:
        return None

    cx_frame = frame_w * 0.5
    cy_frame = frame_h * 0.5

    top5 = sorted(
        cand,
        key=lambda e: (
            len(e[0]),
            -((e[1].cx - cx_frame) ** 2 + (e[1].cy - cy_frame) ** 2),
        ),
        reverse=True,
    )[:5]

    # sort these by score (desc)
    top5_by_score = sorted(top5, key=lambda e: e[2], reverse=True)

    first = top5_by_score[0]
    if len(top5_by_score) == 1:
        return [first]

    second = top5_by_score[1]

    # if length difference > 1 => choose second, else choose first
    if len(second[0]) - len(first[0]) > 1:
        return [second]
    return [first]


def _select_uae_code(
    codes: List[ScoredToken],
) -> Optional[List[Tuple[str, TextBox, float]]]:
    """Maintains v1.1 behavior: returns a list with the best candidate."""
    candidates: List[Tuple[str, TextBox, float]] = []
    for tok in codes:
        t, b, score = tok.text, tok.box, tok.score
        if is_width_dominating(b, frame_w=528, ratio=0.75):
            candidates.append((t, b, score))

        if (
            len(t) == 2
            and t.isalpha()
            and t[0] == t[1]
            and (is_in_left_quarter(b) or is_in_right_third(b))
        ):
            candidates.append((t, b, score))

        if (
            len(t) == 2
            and t.isdigit()
            and (is_in_top_third(b) or is_in_left_quarter(b))
        ):
            candidates.append((t, b, score))

        if (
            len(t) == 1
            and t.isdigit()
            and (is_in_left_quarter(b) or is_in_right_third(b) or is_in_top_third(b))
        ):
            candidates.append(("O" if t == "0" else t, b, score))

        if (
            len(t) == 1
            and t.isalpha()
            and (is_in_left_quarter(b) or is_in_right_third(b))
        ):
            candidates.append((t, b, score))

    if not candidates:
        return None

    best_candidate = sorted(candidates, key=lambda kv: kv[2], reverse=True)[0]
    return [best_candidate]


def select_uae_number_and_code(
    *,
    buckets: Dict[str, List[ScoredToken]],
    frame_w: int,
    frame_h: int,
    polys_length: int,
) -> Tuple[
    Optional[List[Tuple[str, TextBox, float]]],
    Optional[List[Tuple[str, TextBox, float]]],
]:
    number = _select_uae_number(
        buckets.get("numbers", []), frame_w, frame_h, polys_length=polys_length
    )
    code = _select_uae_code(buckets.get("codes", []))

    return number, code


# -------------------------
# Deploy-friendly processors
# -------------------------


class KSAPlatePostProcessor:
    """KSA pipeline with UAE-style scored candidate handling (Phase 1)."""

    def process(
        self,
        *,
        texts: TextsInput,
        polys: List[List[List[int]]],
        scores: ScoresInput = None,
        frame_w: int = 240,
        frame_h: int = 80,
    ) -> Dict[str, Any]:

        boxes = build_boxes(polys=polys, texts=texts)
        phase1 = _phase1_classify_scored(
            polys=polys,
            classifier=classify_token_KSA,
            score_maps=aggregate_cleaned_scores_KSA(
                texts=texts,
                scores=scores,
                boxes=boxes,
                frame_h=frame_h,
                frame_w=frame_w,
            ),
        )

        
        refined = {
            "numbers": merge_adjacent_scored(
                phase1.get("numbers", []), max_total_len=4, min_total_len=2
            ),
            "codes": merge_adjacent_scored(
                phase1.get("codes", []), max_total_len=4, min_total_len=2
            ),
            "semantic_texts": phase1.get("semantic_texts", []),
        }
        number, code = select_ksa_number_and_code(
            buckets=refined, frame_w=frame_w, frame_h=frame_h
        )

        return {
            "buckets": refined,
            "number": number,
            "code": code,
        }


class UAEPlatePostProcessor:
    """UAE pipeline using scored candidate handling (Phase 1)."""

    def process(
        self,
        *,
        texts: TextsInput,
        polys: List[List[List[int]]],
        scores: ScoresInput = None,
        frame_w: int = 240,
        frame_h: int = 80,
    ) -> Dict[str, Any]:
        phase1 = _phase1_classify_scored(
            polys=polys,
            classifier=classify_token_UAE,
            score_maps=aggregate_cleaned_scores_UAE(
                texts=texts, scores=scores, polys_len=len(polys)
            ),
        )

        refined = {
            "numbers": merge_adjacent_scored(
                phase1.get("numbers", []), max_total_len=5, min_total_len=2
            ),
            "codes": phase1.get("codes", []),
            "semantic_texts": phase1.get("semantic_texts", []),
        }

        number, code = select_uae_number_and_code(
            buckets=refined, frame_w=frame_w, frame_h=frame_h, polys_length=len(polys)
        )

        return {
            "buckets": refined,
            "number": number,
            "code": code,
        }
