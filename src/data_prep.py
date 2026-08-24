"""
data_prep.py

Builds the fixed evaluation sample for the Hinglish intent classification
benchmark. This is a one-time, reproducible step -- the resulting sample is
what every model gets evaluated against (decision D13), so it's generated
once and then frozen, not regenerated per model run.

What this does:
1. Loads the Hinglish-TOP human-annotated test split.
2. Extracts the top-level intent label from each row's TOP-notation parse
   string (the `[IN:INTENT_NAME ...]` bracket at the front of cs_parse).
3. Keeps only single-intent (non-compositional) utterances (decision D11).
4. Draws a stratified sample of TARGET_SAMPLE_SIZE utterances across all
   intent classes: every class gets a guaranteed minimum so long-tail
   intents aren't accidentally dropped to zero, then the remaining budget
   is filled proportional to each class's real size (decision D13).
5. Saves the sample to data/processed/eval_sample.csv.

Reproducible: fixed random seed, so re-running this script always produces
the exact same sample -- important for a published, reusable harness.
"""

import re

import numpy as np
import pandas as pd

RAW_PATH = "data/raw/Hinglish-TOP-Dataset/Dataset/Human Annotated Data/test.tsv"
OUT_PATH = "data/processed/eval_sample.csv"
TARGET_SAMPLE_SIZE = 1200
MIN_PER_CLASS = 10
RANDOM_SEED = 42


def extract_intent(parse_str: str) -> str:
    """Top-level intent = the very first IN:xxx tag in the TOP parse string."""
    m = re.match(r"\[IN:(\S+)", parse_str.strip())
    return m.group(1) if m else None


def count_intents(parse_str: str) -> int:
    return len(re.findall(r"\[IN:\S+", parse_str))


def load_clean_single_intent_data() -> pd.DataFrame:
    """
    Base loader shared by both the classification sample (this file) and the
    abstention set's real UNSUPPORTED_* examples (abstention_set.py). Applies
    the cleaning steps that are correctness fixes regardless of downstream
    use: single-intent only, and the genuine cross-intent-ambiguous text
    removed (decision D18). Does NOT remove UNSUPPORTED_* -- callers decide
    what to do with those, since one file excludes them and the other wants
    exactly those rows.
    """
    df = pd.read_csv(RAW_PATH, sep="\t")
    df["intent"] = df["cs_parse"].apply(extract_intent)
    df["num_intents"] = df["cs_parse"].apply(count_intents)
    single = df[df["num_intents"] == 1].reset_index(drop=True)
    single = single[["cs_query", "en_query", "intent", "domain"]]

    # Exclude genuinely ambiguous input text: the same cs_query string
    # occasionally appears more than once in the source data mapped to
    # DIFFERENT intents (found by inspection -- e.g. "timer me 2 minutes
    # add karen" labeled both CREATE_TIMER and ADD_TIME_TIMER). There's no
    # principled way to say which label is "right," so any input text with
    # more than one distinct intent attached is dropped entirely -- not
    # deduplicated to one copy, removed altogether, since keeping either
    # copy would silently penalize a model for an unresolvable case. This
    # affects a tiny fraction of the data (~4 of 5,514 rows).
    intent_counts_per_text = single.groupby("cs_query")["intent"].nunique()
    ambiguous_text = intent_counts_per_text[intent_counts_per_text > 1].index
    single = single[~single["cs_query"].isin(ambiguous_text)].reset_index(drop=True)

    return single


def load_single_intent_data() -> pd.DataFrame:
    """Classification-target pool: the base data, minus UNSUPPORTED_* intents."""
    single = load_clean_single_intent_data()

    # Exclude UNSUPPORTED_* intents from the classification target entirely.
    # These are the original TOP-schema annotators' own catch-all label for
    # "in-domain, but the system doesn't support this specific request" --
    # e.g. UNSUPPORTED_EVENT for "how much do Katy Perry tickets cost in
    # Houston". Treating "UNSUPPORTED_EVENT" as a normal intent a model must
    # correctly *name* is a strange task -- it's conceptually an abstention
    # case (the annotators already decided this isn't answerable within the
    # schema), not a classification target. Moved to the abstention set
    # instead, as real data-sourced examples (see abstention_set.py).
    single = single[~single["intent"].str.startswith("UNSUPPORTED")].reset_index(drop=True)

    return single


def allocate_sample_sizes(
    class_counts: pd.Series, target_total: int, min_per_class: int
) -> pd.Series:
    """
    Decide how many examples to draw from each intent class.

    Step 1: every class gets min(its real count, min_per_class) -- this is
            the floor that guarantees tiny classes aren't dropped to zero.
    Step 2: whatever budget remains is distributed proportional to each
            class's remaining size (count beyond what step 1 already took),
            using the largest-remainder method so totals add up exactly to
            target_total (or as close as class sizes allow).
    """
    floor_alloc = class_counts.clip(upper=min_per_class)
    remaining_budget = target_total - floor_alloc.sum()

    remaining_capacity = class_counts - floor_alloc
    if remaining_budget <= 0 or remaining_capacity.sum() == 0:
        return floor_alloc.clip(upper=class_counts)

    raw_extra = remaining_capacity * (remaining_budget / remaining_capacity.sum())
    extra_alloc = np.floor(raw_extra).astype(int)
    leftover = int(remaining_budget - extra_alloc.sum())

    # Distribute leftover units by largest fractional remainder first,
    # never exceeding a class's remaining capacity.
    remainders = (raw_extra - extra_alloc).sort_values(ascending=False)
    for cls in remainders.index:
        if leftover <= 0:
            break
        if extra_alloc[cls] < remaining_capacity[cls]:
            extra_alloc[cls] += 1
            leftover -= 1

    final_alloc = (floor_alloc + extra_alloc).clip(upper=class_counts)
    return final_alloc


def build_eval_sample() -> pd.DataFrame:
    data = load_single_intent_data()
    class_counts = data["intent"].value_counts()

    alloc = allocate_sample_sizes(class_counts, TARGET_SAMPLE_SIZE, MIN_PER_CLASS)

    rng = np.random.default_rng(RANDOM_SEED)
    sampled_parts = []
    for intent, n in alloc.items():
        pool = data[data["intent"] == intent]
        idx = rng.choice(pool.index, size=int(n), replace=False)
        sampled_parts.append(data.loc[idx])

    sample = (
        pd.concat(sampled_parts)
        .sample(frac=1, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )
    sample.to_csv(OUT_PATH, index=False)

    print(f"Built eval sample: {len(sample)} rows across {sample['intent'].nunique()} intent classes")
    print(f"Smallest class in sample: {sample['intent'].value_counts().min()} rows")
    print(f"Largest class in sample: {sample['intent'].value_counts().max()} rows")
    print(f"Saved to {OUT_PATH}")
    return sample


if __name__ == "__main__":
    build_eval_sample()
