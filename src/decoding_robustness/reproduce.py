"""Run the paper's generation, scoring, Trestore fitting, and AUROC pipeline.

All data/model/cache/output paths are user supplied in a JSON configuration.
Prompt input is JSONL with fields: id, dataset, split (train/eval), text.
"""

import argparse
import hashlib
import json
import random
import zlib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .conditions import TABLE2_CONDITIONS, TRESTORE_CONDITION_WEIGHTS
from .evaluation import pooled_auc
from .fast_detect_gpt import analytic_sampling_discrepancy
from .trestore import Trestore, surface_features

SCHEMA = "decoding-robustness-release-v1"
MIXED_CONDITIONS = {
    f"mixed_t{temperature:g}_r{penalty:g}": {
        "do_sample": True,
        "temperature": temperature,
        "repetition_penalty": penalty,
    }
    for temperature in (0.8, 1.0, 1.2)
    for penalty in (0.4, 0.8, 1.2)
}
ALL_CONDITIONS = {**TABLE2_CONDITIONS, **MIXED_CONDITIONS}
MIXED_TO_TABLE2 = {
    "mixed_t0.8_r0.4": "rep04",
    "mixed_t0.8_r0.8": "rep08",
    "mixed_t0.8_r1.2": "rep12",
}


def _stable_seed(*parts):
    payload = "/".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_prompts(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = {"id", "dataset", "split", "text"} - row.keys()
            if missing:
                raise ValueError(f"prompt JSONL line {line_no} misses fields: {sorted(missing)}")
            if row["split"] not in {"train", "eval"}:
                raise ValueError(f"line {line_no}: split must be train or eval")
            rows.append({
                "id": str(row["id"]),
                "dataset": str(row["dataset"]),
                "split": str(row["split"]),
                "text": str(row["text"]),
            })
    if not rows:
        raise ValueError("prompt JSONL contains no rows")
    keys = [(row["dataset"], row["split"], row["id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("prompt IDs must be unique within each dataset and split")
    for dataset in sorted({row["dataset"] for row in rows}):
        train_ids = {r["id"] for r in rows if r["dataset"] == dataset and r["split"] == "train"}
        eval_ids = {r["id"] for r in rows if r["dataset"] == dataset and r["split"] == "eval"}
        if not train_ids or not eval_ids:
            raise ValueError(f"dataset {dataset!r} needs non-empty train and eval splits")
        if train_ids & eval_ids:
            raise ValueError(f"train/eval ID overlap in dataset {dataset!r}")
    return rows


def _load_model(model_ref, cache_dir, device, dtype_name):
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(
        model_ref, cache_dir=cache_dir, trust_remote_code=True, use_fast=True
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_ref, cache_dir=cache_dir, trust_remote_code=True, torch_dtype=dtype
    )
    model.to(device)
    model.eval()
    if max(tokenizer.get_vocab().values()) >= model.config.vocab_size:
        raise ValueError(f"tokenizer vocabulary exceeds model vocabulary: {model_ref}")
    return model, tokenizer


def _score_text(text, model, tokenizer, device, max_input_tokens):
    encoded = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_input_tokens,
        return_token_type_ids=False,
    ).to(device)
    if encoded.input_ids.shape[1] < 3:
        raise ValueError("scored text must contain at least three tokens")
    with torch.inference_mode():
        logits = model(**encoded).logits[:, :-1].float()
    labels = encoded.input_ids[:, 1:]
    score = analytic_sampling_discrepancy(logits, logits, labels)
    value = float(score.detach().cpu())
    features = surface_features(text)
    if not np.isfinite([value, *features]).all():
        raise ValueError("non-finite detector score or Trestore feature")
    return {"score": value, "features": features.tolist(),
            "n_words": len(text.split()), "n_tokens": int(encoded.input_ids.shape[1])}


def _cache_path(work_dir, model_alias, dataset, split, condition):
    return (Path(work_dir) / model_alias / dataset / split / f"{condition}.json")


def _input_digest(rows, model_ref, condition, generation, config):
    payload = {
        "schema": SCHEMA,
        "model_ref": model_ref,
        "condition": condition,
        "generation": generation,
        "runtime": {key: config[key] for key in (
            "seed", "dtype", "batch_size", "max_input_tokens", "max_new_tokens", "min_length"
        )},
        "rows": [(r["id"], hashlib.sha256(r["text"].encode()).hexdigest()) for r in rows],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _generate_and_score(rows, model_alias, model_ref, dataset, split, condition,
                        generation, model, tokenizer, config):
    cache = _cache_path(config["work_dir"], model_alias, dataset, split, condition)
    digest = _input_digest(rows, model_ref, condition, generation, config)
    if cache.exists():
        artifact = json.loads(cache.read_text(encoding="utf-8"))
        if artifact.get("schema") != SCHEMA or artifact.get("input_digest") != digest:
            raise ValueError(f"stale cache; move or clear this user cache file: {cache}")
        return artifact["rows"]

    output_rows = []
    batch_size = config["batch_size"]
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prefixes = [" ".join(row["text"].split()[:30]) for row in batch]
        _seed_everything(_stable_seed(config["seed"], model_alias, dataset, split,
                                      condition, start))
        encoded = tokenizer(
            prefixes, return_tensors="pt", truncation=True,
            max_length=config["max_input_tokens"], padding=True,
        ).to(config["device"])
        kwargs = dict(generation)
        kwargs.update({
            "max_new_tokens": config["max_new_tokens"],
            "min_length": config["min_length"],
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        })
        with torch.inference_mode():
            generated = model.generate(**encoded, **kwargs)
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
        if len(texts) != len(batch):
            raise RuntimeError("generation returned an unexpected batch size")
        for source, prefix, generated_text in zip(batch, prefixes, texts):
            if not generated_text.strip() or generated_text.strip() == prefix.strip():
                raise RuntimeError(f"empty generation for {model_alias}/{dataset}/{source['id']}/{condition}")
            human_words = source["text"].split()
            ai_words = generated_text.split()
            n_words = min(len(human_words), len(ai_words))
            human_text = " ".join(human_words[:n_words])
            ai_text = " ".join(ai_words[:n_words])
            output_rows.append({
                "id": source["id"],
                "human": _score_text(human_text, model, tokenizer, config["device"], config["max_input_tokens"]),
                "ai": _score_text(ai_text, model, tokenizer, config["device"], config["max_input_tokens"]),
            })
    _atomic_json(cache, {"schema": SCHEMA, "input_digest": digest, "rows": output_rows})
    return output_rows


def _fit_trestore(rows_by_condition, steps, seed, device):
    base, features, labels, conditions = [], [], [], []
    for condition in TABLE2_CONDITIONS:
        rows = rows_by_condition[condition]
        for row in rows:
            for key, label in (("human", 0), ("ai", 1)):
                base.append(row[key]["score"])
                features.append(row[key]["features"])
                labels.append(label)
                conditions.append(condition)
    return Trestore(steps=steps, seed=seed, device=device).fit(
        base_scores=base, features=features, labels=labels, conditions=conditions
    )


def _score_condition(rows, corrector=None):
    labels, raw_scores, corrected_scores = [], [], []
    for row in rows:
        for key, label in (("human", 0), ("ai", 1)):
            labels.append(label)
            raw_scores.append(row[key]["score"])
            if corrector is not None:
                corrected = corrector.predict([row[key]["score"]], [row[key]["features"]])[0]
                corrected_scores.append(float(corrected))
    result = {"fast_detect_gpt_pooled_auc": pooled_auc(labels, raw_scores)}
    if corrector is not None:
        result["trestore_pooled_auc"] = pooled_auc(labels, corrected_scores)
    return result, labels, raw_scores, corrected_scores


def run(config):
    required = {"prompt_jsonl", "work_dir", "results_json", "model_cache_dir", "models", "device",
                "dtype", "batch_size", "max_input_tokens", "max_new_tokens",
                "min_length", "train_steps", "seed"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"config misses keys: {sorted(missing)}")
    placeholders = [key for key in ("prompt_jsonl", "work_dir", "results_json", "model_cache_dir")
                   if str(config[key]).startswith("<")]
    if placeholders:
        raise ValueError(f"replace path placeholders before running: {placeholders}")
    if not config["models"]:
        raise ValueError("config.models must map source-model names to model paths")
    unresolved_models = [name for name, ref in config["models"].items() if str(ref).startswith("<")]
    if unresolved_models:
        raise ValueError(f"replace model path placeholders: {unresolved_models}")
    prompts = _read_prompts(config["prompt_jsonl"])
    datasets = sorted({row["dataset"] for row in prompts})
    result = {
        "protocol": SCHEMA,
        "models": list(config["models"].keys()),
        "table2": {},
        "mixed": {},
        "settings": {
            "table2_conditions": TABLE2_CONDITIONS,
            "mixed_conditions": MIXED_CONDITIONS,
            "trestore_condition_weights": TRESTORE_CONDITION_WEIGHTS,
            "max_new_tokens": config["max_new_tokens"],
            "min_length": config["min_length"],
            "top_p_top_k": "not overridden; checkpoint generation defaults apply",
        },
    }
    strata = {condition: [] for condition in ALL_CONDITIONS}

    for model_alias, model_ref in config["models"].items():
        model, tokenizer = _load_model(model_ref, config["model_cache_dir"],
                                       config["device"], config["dtype"])
        for dataset in datasets:
            split_rows = {
                split: [r for r in prompts if r["dataset"] == dataset and r["split"] == split]
                for split in ("train", "eval")
            }
            train_by_condition = {}
            eval_by_condition = {}
            for condition, generation in ALL_CONDITIONS.items():
                if condition in TABLE2_CONDITIONS:
                    train_by_condition[condition] = _generate_and_score(
                        split_rows["train"], model_alias, str(model_ref), dataset, "train",
                        condition, generation, model, tokenizer, config
                    )
                if condition in MIXED_TO_TABLE2:
                    eval_by_condition[condition] = eval_by_condition[MIXED_TO_TABLE2[condition]]
                else:
                    eval_by_condition[condition] = _generate_and_score(
                        split_rows["eval"], model_alias, str(model_ref), dataset, "eval",
                        condition, generation, model, tokenizer, config
                    )
            corrector = _fit_trestore(
                train_by_condition, config["train_steps"],
                _stable_seed(config["seed"], model_alias, dataset, "trestore"), config["device"]
            )
            result.setdefault("train_counts", {})[f"{model_alias}/{dataset}"] = {
                "train_prompts": len(split_rows["train"]),
                "eval_prompts": len(split_rows["eval"]),
            }
            for condition, eval_rows in eval_by_condition.items():
                metrics, labels, raw_scores, corrected_scores = _score_condition(eval_rows, corrector)
                strata[condition].append((f"{model_alias}/{dataset}", metrics,
                                          labels, raw_scores, corrected_scores))
        del model, tokenizer
        if torch.cuda.is_available() and str(config["device"]).startswith("cuda"):
            torch.cuda.empty_cache()

    for condition, condition_strata in strata.items():
        method_fields = {
            "Fast-DetectGPT": ("fast_detect_gpt_pooled_auc", 3),
            "Trestore": ("trestore_pooled_auc", 4),
        }
        pooled = {method: _pooled_auc(condition_strata, score_index)
                  for method, (_, score_index) in method_fields.items()}
        macro = {method: float(np.mean([metrics[metric_key]
                                        for _, metrics, *_ in condition_strata]))
                 for method, (metric_key, _) in method_fields.items()}
        record = {"pooled_auc": pooled, "macro_auc": macro,
                  "per_stratum": {name: metrics for name, metrics, *_ in condition_strata}}
        target = result["table2"] if condition in TABLE2_CONDITIONS else result["mixed"]
        target[condition] = record

    _atomic_json(config["results_json"], result)
    return result


def _pooled_auc(strata, score_index):
    labels = np.concatenate([np.asarray(item[2], dtype=np.int64) for item in strata])
    scores = np.concatenate([np.asarray(item[score_index], dtype=np.float64) for item in strata])
    return pooled_auc(labels, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="User-authored JSON config; no paths are hard-coded")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run(config)


if __name__ == "__main__":
    main()
