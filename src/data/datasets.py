"""Dataset loaders for the three project tasks.

Schemas were verified against the live datasets on 2027-01-01 — see
docs/environment.md for the full inspection notes, revisions, and the
documented filtering/splitting decisions summarized here.
"""

from dataclasses import dataclass

from datasets import Dataset, DatasetDict, load_dataset


# ---------------------------------------------------------------------------
# Task 1: MoE translation dataset — belumind/en-vi-ja-curated-500k-triplets
# ---------------------------------------------------------------------------

MOE_DATASET_NAME = "belumind/en-vi-ja-curated-500k-triplets"
MOE_DATASET_REVISION = "849990daee76e0f9e2eb9965e30e34bc1909a93d"

VI_PROMPT_TEMPLATE = "Translate Vietnamese to English:\n{source}\nEnglish:\n{target}"
JA_PROMPT_TEMPLATE = "Translate Japanese to English:\n{source}\nEnglish:\n{target}"


@dataclass
class TranslationExample:
    text: str          # full prompt+target string, ready for tokenization
    source_lang: str   # "vi" or "ja" — used later for per-language routing analysis
    prompt_len_chars: int  # length of the prompt portion (before the target), for masking if needed


def _triplet_to_examples(example: dict, max_chars: int, min_chars: int) -> list[TranslationExample]:
    """One dataset row (en/vi/ja triplet) -> up to 2 translation examples (vi->en, ja->en).

    Filtering: drop any example whose source or target text falls outside
    [min_chars, max_chars] characters. This is a simple, documented filter for
    malformed or excessively long examples as required by the spec; it is not
    tuned further given the project's time budget.
    """
    examples = []
    en = example["en"].strip()
    if not (min_chars <= len(en) <= max_chars):
        return examples

    for src_field, lang, template in (("vi", "vi", VI_PROMPT_TEMPLATE), ("ja", "ja", JA_PROMPT_TEMPLATE)):
        src_text = example[src_field].strip()
        if not (min_chars <= len(src_text) <= max_chars):
            continue
        prompt = template.format(source=src_text, target="").rstrip("\n") + "\n"
        full_text = template.format(source=src_text, target=en)
        examples.append(TranslationExample(text=full_text, source_lang=lang, prompt_len_chars=len(prompt)))

    return examples


def load_moe_translation_dataset(max_chars: int = 512, min_chars: int = 1) -> DatasetDict:
    """Load the curated triplet dataset and expand each row into vi->en and ja->en examples.

    Uses the dataset's native train/validation/test splits (no re-splitting needed).
    Returns a DatasetDict with columns: text, source_lang, prompt_len_chars.
    """
    raw = load_dataset(MOE_DATASET_NAME, revision=MOE_DATASET_REVISION)

    def expand_batch(batch: dict) -> dict:
        out_text, out_lang, out_plen = [], [], []
        n = len(batch["en"])
        for i in range(n):
            row = {k: batch[k][i] for k in ("en", "vi", "ja")}
            for ex in _triplet_to_examples(row, max_chars=max_chars, min_chars=min_chars):
                out_text.append(ex.text)
                out_lang.append(ex.source_lang)
                out_plen.append(ex.prompt_len_chars)
        return {"text": out_text, "source_lang": out_lang, "prompt_len_chars": out_plen}

    expanded = DatasetDict()
    for split in raw:
        expanded[split] = raw[split].map(
            expand_batch,
            batched=True,
            remove_columns=raw[split].column_names,
            desc=f"Expanding {split} triplets into vi/ja->en examples",
        )
    return expanded


# ---------------------------------------------------------------------------
# Task 2: Optimizer LM dataset — browndw/human-ai-parallel-corpus (human text only)
# ---------------------------------------------------------------------------

OPTIMIZER_DATASET_NAME = "browndw/human-ai-parallel-corpus"
OPTIMIZER_DATASET_REVISION = "b514ff64988d9e322fd81c5d70d69a38e78491f5"
OPTIMIZER_HUMAN_FILES = [
    "text_data/hape-text_human-chunk-1.parquet",
    "text_data/hape-text_human-chunk-2.parquet",
]


def load_optimizer_lm_dataset(seed: int = 42, val_frac: float = 0.05, test_frac: float = 0.05) -> DatasetDict:
    """Load the human-authored text only (excludes all LLM-generated files — see
    docs/environment.md for why) and split 90/5/5 by base document id so that
    chunk_1 and chunk_2 of the same source document stay in the same split.
    """
    raw = load_dataset(
        OPTIMIZER_DATASET_NAME,
        data_files=OPTIMIZER_HUMAN_FILES,
        revision=OPTIMIZER_DATASET_REVISION,
        split="train",
    )

    def base_doc_id(doc_id: str) -> str:
        return doc_id.split("@chunk_")[0]

    base_ids = sorted(set(base_doc_id(d) for d in raw["doc_id"]))
    rng = __import__("random").Random(seed)
    rng.shuffle(base_ids)

    n = len(base_ids)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    test_ids = set(base_ids[:n_test])
    val_ids = set(base_ids[n_test:n_test + n_val])
    train_ids = set(base_ids[n_test + n_val:])

    def split_name(doc_id: str) -> str:
        b = base_doc_id(doc_id)
        if b in test_ids:
            return "test"
        if b in val_ids:
            return "validation"
        return "train"

    splits = {"train": [], "validation": [], "test": []}
    for ex in raw:
        splits[split_name(ex["doc_id"])].append(ex)

    return DatasetDict({
        name: Dataset.from_list(rows) for name, rows in splits.items()
    })


# ---------------------------------------------------------------------------
# Task 3: Decoding dataset — hamishivi/ROCStories
# ---------------------------------------------------------------------------

ROCSTORIES_DATASET_NAME = "hamishivi/ROCStories"
ROCSTORIES_DATASET_REVISION = "cd2b3893a6ee30afada293d5a8f877c3023530e1"


def load_rocstories_dataset(split: str = "test") -> Dataset:
    """Load ROCStories. Native splits: train=70676, validation=7852, test=19633.
    Columns: prompt (first sentence), continuation (reference continuation), text (full story).
    The test split has >= 1000 examples, satisfying the spec's minimum for the main
    decoding evaluation.
    """
    ds = load_dataset(ROCSTORIES_DATASET_NAME, revision=ROCSTORIES_DATASET_REVISION, split=split)
    return ds
