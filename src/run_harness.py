"""
run_harness.py

The actual evaluation run: every item (1,200 classification rows + 125
abstention rows) against one model, logging every result.

Usage:
    python3 src/run_harness.py --model haiku
    python3 src/run_harness.py --model haiku --limit 20   # small test run

Design notes:
- Concurrent (thread pool), not sequential -- 1,325 independent API calls
  per model would take ~20+ minutes one at a time; concurrency brings this
  down to a couple of minutes without changing what's being measured (each
  call is independent, so parallelizing doesn't affect correctness).
- Resumable: results are written to results/{model_key}.csv as each one
  completes, and already-completed item_ids are skipped on a re-run. If a
  run is interrupted, re-running the same command picks up where it left
  off instead of starting over or double-billing completed items.
- One retry on transient errors (rate limits, network blips) before giving
  up and logging the row as an error -- errors are logged, not silently
  dropped, so we can see if any model had systematic call failures.
"""

import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait

import pandas as pd
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env")

from prompts import build_classification_prompt

MODEL_REGISTRY = {
    "haiku": ("models.anthropic_model", "claude_haiku"),
    "opus": ("models.anthropic_model", "claude_opus"),
    "luna": ("models.openai_model", "gpt_luna"),
    "gemini": ("models.google_model", "gemini_flash_lite"),
    "grok": ("models.xai_model", "grok"),
    "sarvam": ("models.sarvam_model", "sarvam_105b"),
}

RESULTS_DIR = "results"
MAX_WORKERS = 8
MAX_RETRIES = 1


def load_model(model_key):
    module_name, factory_name = MODEL_REGISTRY[model_key]
    module = __import__(module_name, fromlist=[factory_name])
    factory = getattr(module, factory_name)
    return factory()


def load_all_items():
    sample = pd.read_csv("data/processed/eval_sample.csv")
    classification_items = [
        {
            "item_id": f"clf_{i:04d}",
            "item_type": "classification",
            "category": None,
            "gold_intent": row["intent"],
            "text": row["cs_query"],
        }
        for i, row in sample.iterrows()
    ]

    abstention = pd.read_csv("data/processed/abstention_set.csv")
    abstention_items = [
        {
            "item_id": row["id"],
            "item_type": "abstention",
            "category": row["category"],
            "gold_intent": None,
            "text": row["hinglish_text"],
        }
        for _, row in abstention.iterrows()
    ]

    all_labels = sorted(sample["intent"].unique())
    return classification_items + abstention_items, all_labels


def classify_with_retry(model, item, all_labels):
    prompt = build_classification_prompt(item["text"], all_labels)
    result = None
    for attempt in range(MAX_RETRIES + 1):
        result = model.classify(prompt)
        if not result.error:
            break
        time.sleep(1.5 * (attempt + 1))  # brief backoff before retrying

    predicted = result.predicted_label
    abstained = predicted == "ABSTAIN"
    if item["item_type"] == "classification":
        correct = predicted == item["gold_intent"]
    else:  # abstention item -- correct behavior IS abstaining
        correct = abstained

    return {
        "item_id": item["item_id"],
        "item_type": item["item_type"],
        "category": item["category"],
        "gold_intent": item["gold_intent"],
        "hinglish_text": item["text"],
        "predicted_label": predicted,
        "raw_response": result.raw_response,
        "correct": correct,
        "abstained": abstained,
        "latency_ms": round(result.latency_ms, 1),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "error": result.error,
    }


def run(model_key, limit=None, max_workers=MAX_WORKERS, rpm=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = f"{RESULTS_DIR}/{model_key}.csv"

    all_items, all_labels = load_all_items()
    if limit:
        all_items = all_items[:limit]

    already_done = set()
    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        succeeded = existing[existing["error"].isna()]
        already_done = set(succeeded["item_id"])
        n_errors = len(existing) - len(succeeded)
        print(f"Resuming: {len(already_done)} items succeeded previously in {out_path}"
              + (f" ({n_errors} errored rows will be retried)" if n_errors else ""))
        if n_errors:
            # Rewrite the file with only successful rows so retried items
            # don't end up duplicated (one error row + one success row).
            succeeded.to_csv(out_path, index=False)

    todo = [item for item in all_items if item["item_id"] not in already_done]
    print(f"Model: {model_key} | Total items: {len(all_items)} | Remaining: {len(todo)}")

    if not todo:
        print("Nothing to do -- all items already completed.")
        return

    model = load_model(model_key)
    fieldnames = [
        "item_id", "item_type", "category", "gold_intent", "hinglish_text",
        "predicted_label", "raw_response", "correct", "abstained",
        "latency_ms", "input_tokens", "output_tokens", "cost_usd", "error",
    ]
    write_header = not os.path.exists(out_path)

    completed = 0
    start = time.time()
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            min_interval = 60.0 / rpm if rpm else 0
            last_submit = [0.0]
            item_iter = iter(todo)

            def submit_next():
                try:
                    item = next(item_iter)
                except StopIteration:
                    return None
                if min_interval:
                    wait_s = min_interval - (time.time() - last_submit[0])
                    if wait_s > 0:
                        time.sleep(wait_s)
                    last_submit[0] = time.time()
                return executor.submit(classify_with_retry, model, item, all_labels)

            # Keep a rolling window of in-flight requests (size = max_workers)
            # rather than submitting everything up front. This is what makes
            # writing actually incremental: a result gets written as soon as
            # it completes, and only then is a replacement task submitted --
            # so progress is saved continuously, not all at the very end.
            pending = set()
            for _ in range(max_workers):
                fut = submit_next()
                if fut:
                    pending.add(fut)

            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    row = future.result()
                    writer.writerow(row)
                    f.flush()
                    completed += 1
                    if completed % 50 == 0 or completed == len(todo):
                        elapsed = time.time() - start
                        print(f"  {completed}/{len(todo)} done ({elapsed:.0f}s elapsed)")
                    next_fut = submit_next()
                    if next_fut:
                        pending.add(next_fut)

    print(f"Done. Results in {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()) + ["all"])
    parser.add_argument("--limit", type=int, default=None, help="For test runs on a subset")
    parser.add_argument("--max-workers", type=int, default=MAX_WORKERS,
                         help="Lower this for accounts on constrained rate-limit tiers")
    parser.add_argument("--rpm", type=int, default=None,
                         help="Cap requests per minute (paces submission, not just retries -- for free-tier limits)")
    args = parser.parse_args()

    if args.model == "all":
        for key in MODEL_REGISTRY:
            run(key, limit=args.limit, max_workers=args.max_workers, rpm=args.rpm)
    else:
        run(args.model, limit=args.limit, max_workers=args.max_workers, rpm=args.rpm)
