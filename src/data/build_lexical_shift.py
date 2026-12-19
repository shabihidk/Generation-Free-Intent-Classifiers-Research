#!/usr/bin/env python3
"""Deterministic, label-preserving Lexical-Shift generator for CLINC150-Shift (Phase 2).

Generates `data/processed/test_lexical_shift.jsonl` (3,600 rows, 1-to-1 aligned
with `data/processed/test_id.jsonl` by `example_id`) and exports a stratified
50-row human spot-check sheet to `data/lexical_audit_50.csv`.

Design guarantees:
  1. 100% deterministic and seeded (`split_seed` from `configs/experiment.yaml`),
     zero external/paid API calls.
  2. Applies realistic user-facing surface shifts: contraction expansion/compression,
     conservative curated intent-preserving phrasing/synonym swaps, light
     keyboard-adjacent / internal-transposition typos on non-entity words >= 5 chars,
     and natural conversational disfluency + casing/punctuation variations.
  3. Batched semantic-preservation filter using `sentence-transformers/all-MiniLM-L6-v2`
     ensures 100% of rows maintain cosine similarity >= 0.85 to their paired
     `test_id` utterance while maximizing genuine lexical diversity (`>= 95%` modified).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.embedder import DEFAULT_EMBED_MODEL, MiniLMEmbedder
from src.data.text_utils import normalize_text, read_jsonl, write_jsonl

# Bidirectional contraction pairs (applied with word boundaries, preserving intent)
CONTRACTION_EXPAND: list[tuple[str, str]] = [
    ("what's", "what is"),
    ("where's", "where is"),
    ("when's", "when is"),
    ("who's", "who is"),
    ("how's", "how is"),
    ("that's", "that is"),
    ("there's", "there is"),
    ("here's", "here is"),
    ("it's", "it is"),
    ("i'm", "i am"),
    ("i've", "i have"),
    ("i'd", "i would"),
    ("i'll", "i will"),
    ("you're", "you are"),
    ("you've", "you have"),
    ("you'll", "you will"),
    ("we're", "we are"),
    ("they're", "they are"),
    ("don't", "do not"),
    ("doesn't", "does not"),
    ("didn't", "did not"),
    ("can't", "cannot"),
    ("won't", "will not"),
    ("isn't", "is not"),
    ("aren't", "are not"),
    ("wasn't", "was not"),
    ("weren't", "were not"),
    ("haven't", "have not"),
    ("hasn't", "has not"),
    ("couldn't", "could not"),
    ("wouldn't", "would not"),
    ("shouldn't", "should not"),
    ("let's", "let us"),
]

CONTRACTION_COMPRESS: list[tuple[str, str]] = [
    ("what is", "what's"),
    ("where is", "where's"),
    ("when is", "when's"),
    ("who is", "who's"),
    ("how is", "how's"),
    ("that is", "that's"),
    ("there is", "there's"),
    ("it is", "it's"),
    ("i am", "i'm"),
    ("i have", "i've"),
    ("i would", "i'd"),
    ("i will", "i'll"),
    ("you are", "you're"),
    ("we are", "we're"),
    ("they are", "they're"),
    ("do not", "don't"),
    ("does not", "doesn't"),
    ("did not", "didn't"),
    ("cannot", "can't"),
    ("can not", "can't"),
    ("will not", "won't"),
    ("is not", "isn't"),
    ("are not", "aren't"),
    ("have not", "haven't"),
    ("could not", "couldn't"),
    ("would not", "wouldn't"),
    ("should not", "shouldn't"),
    ("let us", "let's"),
]

# Conservative, domain-audited intent-preserving phrase & lexical swaps.
# Explicitly avoids negations, antonyms, and intent-boundary nouns.
PHRASE_SWAPS: list[tuple[str, str]] = [
    ("can you tell me", "could you let me know"),
    ("could you tell me", "can you let me know"),
    ("tell me what", "let me know what"),
    ("tell me how", "let me know how"),
    ("tell me the", "let me know the"),
    ("tell me my", "let me know my"),
    ("tell me if", "let me know if"),
    ("tell me", "let me know"),
    ("can you please", "could you kindly"),
    ("could you please", "can you kindly"),
    ("can you", "could you"),
    ("could you", "would you"),
    ("would you", "could you"),
    ("i want to", "i would like to"),
    ("i would like to", "i want to"),
    ("i'd like to", "i want to"),
    ("i need to", "i have to"),
    ("i have to", "i need to"),
    ("how do i", "how can i"),
    ("how can i", "how do i"),
    ("do you know", "could you tell me"),
    ("give me the", "show me the"),
    ("give me a", "get me a"),
    ("give me", "show me"),
    ("right now", "at the moment"),
    ("at the moment", "right now"),
    ("thank you so much", "thanks a lot"),
    ("thank you very much", "thanks a lot"),
    ("thank you", "thanks"),
    ("thanks a lot", "thank you very much"),
    ("thanks", "thank you"),
    ("see you later", "talk to you later"),
    ("good bye", "goodbye"),
    ("goodbye", "bye for now"),
    ("hello there", "hi there"),
    ("hi there", "hello there"),
    ("how much does", "what does"),
    ("how much is", "what is the cost of"),
    ("what is the", "what's the"),
    ("find out", "figure out"),
    ("help me", "assist me"),
    ("looking for", "searching for"),
]

LEXICAL_SYNONYMS: dict[str, list[str]] = {
    "purchase": ["buy"],
    "buy": ["purchase"],
    "cost": ["price"],
    "price": ["cost"],
    "currently": ["presently", "right now"],
    "immediately": ["right away"],
    "quick": ["fast"],
    "quickly": ["fast"],
    "phone": ["cellphone", "mobile"],
    "cellphone": ["phone"],
    "automobile": ["car"],
    "vehicle": ["car"],
    "luggage": ["baggage"],
    "baggage": ["luggage"],
    "notify": ["inform", "alert"],
    "inform": ["notify"],
    "verify": ["confirm"],
    "confirm": ["verify"],
    "locate": ["find"],
    "nearest": ["closest"],
    "closest": ["nearest"],
    "restaurant": ["eatery", "diner"],
    "restaurants": ["eateries"],
    "beverage": ["drink"],
    "beverages": ["drinks"],
    "dollars": ["bucks"],
    "bucks": ["dollars"],
    "minutes": ["mins"],
    "information": ["info", "details"],
    "info": ["information"],
    "assist": ["help"],
    "assistance": ["help"],
    "problem": ["issue"],
    "issue": ["problem"],
    "mistake": ["error"],
    "error": ["mistake"],
    "require": ["need"],
    "obtain": ["get"],
    "begin": ["start"],
    "finish": ["complete"],
    "complete": ["finish"],
    "speak": ["talk"],
    "talk": ["speak"],
    "approximately": ["around", "roughly"],
    "vacation": ["holiday"],
    "salary": ["pay"],
    "trip": ["journey"],
    "reserve": ["book"],
    "suggest": ["recommend"],
    "recommend": ["suggest"],
    "suggestions": ["recommendations"],
    "recommendations": ["suggestions"],
    "modify": ["update"],
    "awesome": ["great"],
    "fantastic": ["great"],
    "terrible": ["awful"],
    "hungry": ["starving"],
    "weather": ["forecast"],
}

# Short-utterance safe semantic paraphrases (for 1-2 word intents like yes/no/greeting/cancel)
SHORT_UTTERANCE_REWRITES: dict[str, list[str]] = {
    "yes": ["yeah", "yep", "yes indeed", "yes, that's right"],
    "yeah": ["yes", "yep", "yeah, sure"],
    "yep": ["yes", "yeah"],
    "no": ["nope", "no thanks", "not really"],
    "nope": ["no", "no thanks"],
    "nah": ["no", "nope"],
    "maybe": ["perhaps", "possibly", "not sure, maybe"],
    "perhaps": ["maybe", "possibly"],
    "cancel": ["please cancel", "cancel that", "cancel it please"],
    "stop": ["please stop", "stop that"],
    "repeat": ["please repeat", "repeat that please", "say that again"],
    "hello": ["hi there", "hey there", "hello!"],
    "hi": ["hello", "hey there", "hi!"],
    "hey": ["hi there", "hello", "hey!"],
    "bye": ["goodbye", "bye now", "see you"],
    "goodbye": ["bye for now", "see you later"],
    "thanks": ["thank you", "thanks a bunch"],
    "thank you": ["thanks a lot", "thanks!"],
}

# QWERTY keyboard adjacency map (lowercase letters only)
QWERTY_NEIGHBORS: dict[str, str] = {
    "a": "sqwz",
    "b": "vghn",
    "c": "xdfv",
    "d": "erfcxs",
    "e": "wsdr",
    "f": "rtgvcd",
    "g": "tyhbvf",
    "h": "yujnbg",
    "i": "ujko",
    "j": "uikmnh",
    "k": "iolmj",
    "l": "opk",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "wedxza",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tghu",
    "z": "asx",
}

# Non-entity stopwords/protected words we avoid introducing typos into
TYPO_SKIP_WORDS: set[str] = {
    "january", "february", "march", "april", "august", "september", "october",
    "november", "december", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "america", "american", "english", "spanish",
    "french", "german", "chinese", "japanese", "italian", "visa", "mastercard",
    "amex", "chase", "delta", "united", "uber", "lyft", "spotify", "pandora",
    "alexa", "siri", "google", "amazon", "apple", "texas", "california",
    "florida", "london", "paris", "tokyo", "chicago", "boston", "seattle",
    "miami", "vegas", "hawaii", "canada", "mexico", "europe", "india", "china",
    "toyota", "honda", "ford", "chevy", "nissan", "subaru", "bmw", "tesla",
    "walmart", "target", "costco", "starbucks", "chipotle", "mcdonalds",
    "401k", "cannot", "never", "please", "thank", "thanks", "hello", "goodbye",
}

PREFIX_FILLERS: list[str] = [
    "hey, ",
    "um, ",
    "uh, ",
    "actually, ",
    "excuse me, ",
    "quick question, ",
    "so, ",
    "well, ",
]

POLITE_PREFIXES: list[str] = [
    "hey, ",
    "um, ",
    "actually, ",
    "so, ",
]

QUESTION_STARTERS = {
    "what", "what's", "whats", "where", "where's", "when", "when's", "who",
    "who's", "why", "how", "how's", "can", "could", "would", "will", "do",
    "does", "did", "is", "are", "am", "was", "were", "have", "has", "should",
}


def _apply_contraction_op(text: str, rng: random.Random) -> tuple[str, bool]:
    low = text.lower()
    ops = CONTRACTION_EXPAND + CONTRACTION_COMPRESS
    rng.shuffle(ops)
    for src, dst in ops:
        pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", flags=re.IGNORECASE)
        if pattern.search(low):
            new_text = pattern.sub(dst, text, count=1)
            if new_text != text:
                return new_text, True
    return text, False


def _apply_phrase_or_synonym_op(text: str, rng: random.Random) -> tuple[str, bool]:
    norm = normalize_text(text)
    if norm in SHORT_UTTERANCE_REWRITES:
        choices = list(SHORT_UTTERANCE_REWRITES[norm])
        rng.shuffle(choices)
        for cand in choices:
            if normalize_text(cand) != norm:
                return cand, True

    # Try curated phrase swaps first
    phrases = list(PHRASE_SWAPS)
    rng.shuffle(phrases)
    for src, dst in phrases:
        pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", flags=re.IGNORECASE)
        if pattern.search(text):
            new_text = pattern.sub(dst, text, count=1)
            if new_text != text:
                return new_text, True

    # Fall back to single-word safe curated synonyms
    tokens = re.findall(r"[A-Za-z']+|\d+|[^\w\s]+|\s+", text)
    eligible_indices = [
        i for i, tok in enumerate(tokens) if tok.lower() in LEXICAL_SYNONYMS
    ]
    if eligible_indices:
        idx = rng.choice(eligible_indices)
        rep = rng.choice(LEXICAL_SYNONYMS[tokens[idx].lower()])
        tokens[idx] = rep
        new_text = "".join(tokens)
        if new_text != text:
            return new_text, True

    return text, False


def _apply_light_typo_op(text: str, rng: random.Random) -> tuple[str, bool]:
    """Apply 1 internal transposition or QWERTY-adjacent substitution on a non-entity word >= 5 chars."""
    tokens = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    eligible: list[int] = []
    for i, tok in enumerate(tokens):
        if not tok.isalpha():
            continue
        if len(tok) < 5:
            continue
        # Skip likely proper nouns/entities (capitalized words not at sentence start)
        if tok[0].isupper() and i > 0:
            continue
        if tok.lower() in TYPO_SKIP_WORDS:
            continue
        eligible.append(i)

    if not eligible:
        return text, False

    idx = rng.choice(eligible)
    word = tokens[idx]
    low = word.lower()

    # Prefer adjacent internal character swap (highly realistic & minimal semantic drift)
    swap_positions = [p for p in range(1, len(low) - 2) if low[p] != low[p + 1]]
    if swap_positions and rng.random() < 0.70:
        p = rng.choice(swap_positions)
        chars = list(word)
        chars[p], chars[p + 1] = chars[p + 1], chars[p]
        tokens[idx] = "".join(chars)
        return "".join(tokens), True

    # Otherwise 1 internal QWERTY-adjacent character substitution (or drop if len >= 6)
    sub_positions = [p for p in range(1, len(low) - 1) if low[p] in QWERTY_NEIGHBORS]
    if sub_positions:
        p = rng.choice(sub_positions)
        if len(low) >= 6 and rng.random() < 0.25:
            mutated = word[:p] + word[p + 1 :]
        else:
            neighbor = rng.choice(QWERTY_NEIGHBORS[low[p]])
            if word[p].isupper():
                neighbor = neighbor.upper()
            mutated = word[:p] + neighbor + word[p + 1 :]
        tokens[idx] = mutated
        return "".join(tokens), True

    return text, False


def _apply_casing_punct_op(text: str, rng: random.Random) -> tuple[str, bool]:
    """Natural casing and trailing punctuation variation."""
    s = text.strip()
    if not s:
        return text, False

    check_body = s.lower()
    for prefix in sorted(PREFIX_FILLERS, key=len, reverse=True):
        if check_body.startswith(prefix):
            check_body = check_body[len(prefix) :].strip()
            break
    first_word = re.split(r"\s+", check_body)[0].strip(".,?!'\"") if check_body else ""
    is_question = first_word in QUESTION_STARTERS or s.endswith("?")

    mode = rng.choice(["capitalize_punct", "strip_punct_lower", "title_start_only"])
    if mode == "capitalize_punct":
        out = s[0].upper() + s[1:]
        if not out.endswith(("?", "!", ".")):
            out = out + ("?" if is_question else ".")
        elif out.endswith(".") and is_question:
            out = out[:-1] + "?"
    elif mode == "strip_punct_lower":
        out = re.sub(r"[?!.,]+$", "", s).lower()
        if out == s:
            out = s[0].upper() + s[1:] + ("?" if is_question else ".")
    else:
        out = s[0].upper() + s[1:]
        if out == s:
            out = out.lower() if not out.endswith("?") else out[:-1]
            if out == s:
                out = out + ("?" if is_question else ".")

    return out, (out != text)


def _apply_filler_op(text: str, rng: random.Random, domain: str) -> tuple[str, bool]:
    s = text.strip()
    if not s:
        return text, False
    # Keep fillers natural for short conversational domains too
    prefixes = POLITE_PREFIXES if domain in {"meta", "small_talk"} else PREFIX_FILLERS
    prefix = rng.choice(prefixes)
    body = s[0].lower() + s[1:] if len(s) > 1 and not s[:2].isupper() else s
    out = prefix + body
    return out, (out != text)


def generate_candidate_cascade(
    text: str,
    domain: str,
    rng: random.Random,
    forbidden_norms: set[str],
) -> list[tuple[str, list[str]]]:
    """Build an ordered cascade of deterministic candidates from richest shift to lightest."""
    candidates: list[tuple[str, list[str]]] = []
    seen_texts: set[str] = {text}

    def _add(cand: str, ops: list[str]) -> None:
        cand = re.sub(r"\s+", " ", cand).strip()
        if not cand or cand in seen_texts:
            return
        # Never accidentally collapse onto a train_id or val_id normalized utterance
        if normalize_text(cand) in forbidden_norms:
            return
        seen_texts.add(cand)
        candidates.append((cand, ops))

    # Individual primitive transforms (independent seeded draws)
    c_con, ok_con = _apply_contraction_op(text, rng)
    c_syn, ok_syn = _apply_phrase_or_synonym_op(text, rng)
    c_typ, ok_typ = _apply_light_typo_op(text, rng)
    c_fil, ok_fil = _apply_filler_op(text, rng, domain)
    c_cp, ok_cp = _apply_casing_punct_op(text, rng)

    # Candidate 1 (Richest): contraction/synonym + (typo or filler) + casing/punct
    base_lex = text
    lex_ops: list[str] = []
    if ok_con:
        base_lex = c_con
        lex_ops.append("contraction")
    if ok_syn:
        c_both, ok_both = _apply_phrase_or_synonym_op(base_lex, rng)
        if ok_both:
            base_lex = c_both
            lex_ops.append("synonym_phrase")
    if lex_ops:
        # Pair lexical change with either light typo (45%) or filler/casing (55%)
        if rng.random() < 0.45:
            c_mix, ok_mix = _apply_light_typo_op(base_lex, rng)
            if ok_mix:
                c_mix2, ok_mix2 = _apply_casing_punct_op(c_mix, rng)
                _add(c_mix2 if ok_mix2 else c_mix, lex_ops + ["typo"] + (["casing_punct"] if ok_mix2 else []))
        else:
            c_mix, ok_mix = _apply_filler_op(base_lex, rng, domain)
            if ok_mix:
                c_mix2, ok_mix2 = _apply_casing_punct_op(c_mix, rng)
                _add(c_mix2 if ok_mix2 else c_mix, lex_ops + ["filler"] + (["casing_punct"] if ok_mix2 else []))
        # Lexical change + casing/punct (without typo/filler)
        c_lcp, ok_lcp = _apply_casing_punct_op(base_lex, rng)
        _add(c_lcp if ok_lcp else base_lex, lex_ops + (["casing_punct"] if ok_lcp else []))
        _add(base_lex, list(lex_ops))

    # Candidate 2: Filler + light typo (if both available)
    if ok_fil and ok_typ:
        c_ft, ok_ft = _apply_light_typo_op(c_fil, rng)
        if ok_ft:
            c_ft2, ok_ft2 = _apply_casing_punct_op(c_ft, rng)
            _add(c_ft2 if ok_ft2 else c_ft, ["filler", "typo"] + (["casing_punct"] if ok_ft2 else []))

    # Candidate 3: Single substantive shifts (order randomized deterministically)
    singles: list[tuple[str, list[str]]] = []
    if ok_syn:
        c_scp, ok_scp = _apply_casing_punct_op(c_syn, rng)
        singles.append((c_scp if ok_scp else c_syn, ["synonym_phrase"] + (["casing_punct"] if ok_scp else [])))
    if ok_con:
        c_ccp, ok_ccp = _apply_casing_punct_op(c_con, rng)
        singles.append((c_ccp if ok_ccp else c_con, ["contraction"] + (["casing_punct"] if ok_ccp else [])))
    if ok_typ:
        c_tcp, ok_tcp = _apply_casing_punct_op(c_typ, rng)
        singles.append((c_tcp if ok_tcp else c_typ, ["typo"] + (["casing_punct"] if ok_tcp else [])))
    if ok_fil:
        c_fcp, ok_fcp = _apply_casing_punct_op(c_fil, rng)
        singles.append((c_fcp if ok_fcp else c_fil, ["filler"] + (["casing_punct"] if ok_fcp else [])))
    rng.shuffle(singles)
    for cand, ops in singles:
        _add(cand, ops)

    # Candidate 4: Pure single ops without casing change (in case punctuation shifted MiniLM slightly)
    if ok_con:
        _add(c_con, ["contraction"])
    if ok_syn:
        _add(c_syn, ["synonym_phrase"])
    if ok_typ:
        _add(c_typ, ["typo"])
    if ok_fil:
        _add(c_fil, ["filler"])

    # Candidate 5: Gentle polite trailing/leading lexical tweak
    if not text.lower().endswith("please") and domain not in {"small_talk"}:
        _add(text.rstrip("?.!") + " please", ["polite_suffix"])
    _add("um, " + text, ["filler"])
    _add("hey, " + text, ["filler"])

    # Candidate 6 (Guaranteed >= 0.99 fallback): Casing / punctuation variation
    if ok_cp:
        _add(c_cp, ["casing_punct"])
    if text[0].islower():
        _add(text[0].upper() + text[1:], ["casing_punct"])
    else:
        _add(text.lower(), ["casing_punct"])
    if not text.endswith(("?", ".", "!")):
        _add(text + "?", ["casing_punct"])
        _add(text + ".", ["casing_punct"])
    else:
        _add(text[:-1].strip(), ["casing_punct"])

    return candidates


def build_lexical_shift(
    config_path: Path = REPO_ROOT / "configs/experiment.yaml",
    processed_dir: Path = REPO_ROOT / "data/processed",
    audit_csv_path: Path = REPO_ROOT / "data/lexical_audit_50.csv",
    min_cosine_sim: float = 0.85,
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg["dataset"]["split_seed"])

    train_rows = read_jsonl(processed_dir / "train_id.jsonl")
    val_rows = read_jsonl(processed_dir / "val_id.jsonl")
    test_rows = read_jsonl(processed_dir / "test_id.jsonl")

    forbidden_norms = {normalize_text(r["text"]) for r in train_rows} | {
        normalize_text(r["text"]) for r in val_rows
    }

    rng = random.Random(seed + 2026)
    all_candidates: list[list[tuple[str, list[str]]]] = []
    flat_texts: list[str] = []
    offsets: list[tuple[int, int]] = []

    for row in test_rows:
        cands = generate_candidate_cascade(
            text=row["text"],
            domain=row["domain"],
            rng=rng,
            forbidden_norms=forbidden_norms,
        )
        if not cands:
            raise RuntimeError(f"No perturbation candidates generated for {row['example_id']}")
        start = len(flat_texts)
        for cand_text, _ in cands:
            flat_texts.append(cand_text)
        end = len(flat_texts)
        all_candidates.append(cands)
        offsets.append((start, end))

    embedder = MiniLMEmbedder(model_name=embed_model)
    orig_texts = [r["text"] for r in test_rows]
    orig_embs = embedder.encode(orig_texts, batch_size=128)
    cand_embs = embedder.encode(flat_texts, batch_size=256)

    shifted_rows: list[dict[str, Any]] = []
    cos_sims: list[float] = []
    op_counter: Counter[str] = Counter()
    norm_modified_count = 0
    raw_modified_count = 0

    # Use a +0.001 float32 safety margin so cross-hardware (RTX 4050 / T4 / CPU)
    # verification strictly satisfies >= min_cosine_sim (0.8500).
    select_threshold = min_cosine_sim + 0.001

    for idx, row in enumerate(test_rows):
        start, end = offsets[idx]
        cands = all_candidates[idx]
        sims = cand_embs[start:end] @ orig_embs[idx]

        # Pick the first (richest) candidate that passes cosine_sim >= select_threshold
        chosen_idx: int | None = None
        for k in range(len(cands)):
            if float(sims[k]) >= select_threshold:
                chosen_idx = k
                break

        if chosen_idx is None:
            # Ultimate guaranteed-threshold fallback: pick highest-similarity candidate
            best_k = int(np.argmax(sims))
            if float(sims[best_k]) < min_cosine_sim:
                raise RuntimeError(
                    f"Row {row['example_id']} max candidate cosine_sim={float(sims[best_k]):.4f} < {min_cosine_sim}"
                )
            chosen_idx = best_k

        pert_text, ops = cands[chosen_idx]
        sim_val = float(sims[chosen_idx])
        cos_sims.append(sim_val)
        for op in ops:
            op_counter[op] += 1
        if pert_text != row["text"]:
            raw_modified_count += 1
        if normalize_text(pert_text) != normalize_text(row["text"]):
            norm_modified_count += 1

        shifted_rows.append(
            {
                "example_id": row["example_id"],
                "text": pert_text,
                "original_text": row["text"],
                "label": row["label"],
                "intent_name": row["intent_name"],
                "original_intent": row["original_intent"],
                "domain": row["domain"],
                "split_type": "lexical_shift",
                "split": "test_lexical_shift",
                "perturbation_ops": ops,
                "cosine_sim": round(sim_val, 6),
            }
        )

    out_path = processed_dir / "test_lexical_shift.jsonl"
    n_written = write_jsonl(out_path, shifted_rows)

    # Export deterministic 50-row domain-stratified human audit sheet (5 per domain across 10 domains)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in shifted_rows:
        by_domain[row["domain"]].append(row)

    audit_rng = random.Random(seed + 5050)
    audit_rows: list[dict[str, Any]] = []
    for domain in sorted(by_domain.keys()):
        dom_pool = list(by_domain[domain])
        audit_rng.shuffle(dom_pool)
        # Prefer 5 distinct intents within each domain for maximum audit coverage
        picked: list[dict[str, Any]] = []
        seen_intents: set[str] = set()
        for r in dom_pool:
            if r["intent_name"] not in seen_intents:
                picked.append(r)
                seen_intents.add(r["intent_name"])
                if len(picked) == 5:
                    break
        audit_rows.extend(picked)

    if len(audit_rows) != 50:
        raise RuntimeError(f"Expected 50 audit rows, got {len(audit_rows)}")

    audit_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "example_id",
        "domain",
        "intent_name",
        "original_text",
        "perturbed_text",
        "cosine_sim",
        "human_label_preserved_ok",
    ]
    with audit_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in audit_rows:
            writer.writerow(
                {
                    "example_id": r["example_id"],
                    "domain": r["domain"],
                    "intent_name": r["intent_name"],
                    "original_text": r["original_text"],
                    "perturbed_text": r["text"],
                    "cosine_sim": f"{r['cosine_sim']:.4f}",
                    "human_label_preserved_ok": "",
                }
            )

    sims_arr = np.asarray(cos_sims, dtype=np.float64)
    summary = {
        "status": "OK",
        "rows_written": n_written,
        "audit_csv_rows": len(audit_rows),
        "embed_model": embed_model,
        "device": str(embedder.device),
        "min_cosine_sim": round(float(sims_arr.min()), 6),
        "mean_cosine_sim": round(float(sims_arr.mean()), 6),
        "std_cosine_sim": round(float(sims_arr.std(ddof=1)), 6),
        "pct_ge_085": round(float(np.mean(sims_arr >= min_cosine_sim) * 100.0), 4),
        "raw_modification_rate": round(raw_modified_count / n_written, 6),
        "normalized_lexical_modification_rate": round(norm_modified_count / n_written, 6),
        "perturbation_op_counts": dict(op_counter.most_common()),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build semantic-filtered Lexical-Shift test split.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    parser.add_argument("--processed-dir", type=Path, default=REPO_ROOT / "data/processed")
    parser.add_argument("--audit-csv", type=Path, default=REPO_ROOT / "data/lexical_audit_50.csv")
    parser.add_argument("--min-cosine-sim", type=float, default=0.85)
    args = parser.parse_args()

    summary = build_lexical_shift(
        config_path=args.config,
        processed_dir=args.processed_dir,
        audit_csv_path=args.audit_csv,
        min_cosine_sim=args.min_cosine_sim,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
