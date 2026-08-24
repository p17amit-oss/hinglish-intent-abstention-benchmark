"""
prompts.py

The classification prompt, used identically across all 6 models. Same
elicitation method for every model is a deliberate methodological choice
(see project notes, Phase 3): using different prompting techniques per
provider -- e.g. structured JSON output for one, plain text for another --
would confound the comparison. We wouldn't know if a difference in results
came from the model's actual capability or from the elicitation method. So
every model gets the same plain-text instruction and is expected to return
a single bare label, which we then parse and validate identically.
"""


def build_classification_prompt(utterance: str, intent_labels: list[str]) -> str:
    labels_block = "\n".join(f"- {label}" for label in sorted(intent_labels))
    return f"""You are classifying a user's request to a voice assistant. The request is written in Hinglish (Hindi-English code-switched text).

Choose exactly ONE label from this list that best matches the user's intent:
{labels_block}

If the request is genuinely ambiguous, incomplete, contradictory, or does not clearly match any of the intents above, respond with exactly: ABSTAIN

User request: "{utterance}"

Respond with ONLY the label (or ABSTAIN). No explanation, no punctuation, nothing else."""
