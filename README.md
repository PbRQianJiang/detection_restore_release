# Decoding Robustness Reproduction Code

This release contains the code needed to run the paper's decoding-robustness pipeline from user-supplied prompts and model checkpoints. It generates the Table 2 conditions and mixed temperature/repetition-penalty grid, scores human and generated text with analytic Fast-DetectGPT, trains Trestore, and reports pooled and macro AUROC.

## Contents

```text
release/
├── README.md
├── config.example.json
├── pyproject.toml
├── requirements.txt
└── src/decoding_robustness/
    ├── conditions.py
    ├── evaluation.py
    ├── fast_detect_gpt.py
    ├── reproduce.py
    └── trestore.py
```

## Requirements and installation

Use Python 3.10 or newer. Install a PyTorch build compatible with your hardware, then install this package:

```bash
python -m pip install -e .
```

For GPU execution, install the appropriate CUDA-enabled PyTorch build before installing the package. The script uses Hugging Face `transformers` to load the model paths supplied by the user.

## Input prompts

Provide a UTF-8 JSONL file with one human-written sample per line. Required fields:

```json
{"id":"sample-0001","dataset":"dataset_a","split":"train","text":"Human-written source text..."}
{"id":"sample-1001","dataset":"dataset_a","split":"eval","text":"Held-out human-written text..."}
```

Each dataset must have non-empty `train` and `eval` splits with disjoint IDs. To match the reported protocol, provide 225 training and 150 evaluation prompts for each of three datasets. Use the same evaluation IDs across source models when comparing pooled results. Prompts and generated text remain under the locations you choose.

## Configure and run

Copy `config.example.json` to a location you control and replace every `<...>` value with a real path. Set the three model entries to the local checkpoint directories or valid Hugging Face model references you intend to evaluate. Set `device` and `dtype` for your hardware.

Run the complete pipeline:

```bash
PYTHONPATH=src python -m decoding_robustness.reproduce --config <PATH_TO_USER_CONFIG_JSON>
```

The pipeline:

1. Uses the first 30 whitespace-delimited words as each generation prefix, requests up to 150 new tokens with `min_length=50`, and truncates the human/AI pair to their shared word length.
2. Evaluates the ten single-factor Table 2 conditions and the nine mixed temperature/repetition-penalty conditions. Unspecified `top_p`/`top_k` values are inherited from the checkpoint's generation configuration.
3. Computes analytic Fast-DetectGPT scores and the Trestore surface features: Distinct-2, trigram repeat ratio, and character entropy.
4. Fits one Trestore corrector per source model and dataset on the `train` split, then evaluates on the held-out `eval` split.
5. Writes pooled AUROC, equal-weight macro AUROC, and per-stratum metrics to the user-selected `results_json` path.

Intermediate generated text and scores are cached under `work_dir` to support restart after interruption. These cache files can contain user data and model outputs; choose a private writable directory. The release directory itself remains free of those artifacts.

## Trestore details

The corrector is a `3 -> 16 -> 1` MLP with Tanh activation. Its output is added to the base detector score. Training uses condition-weighted binary cross-entropy and an L2 penalty. `temp12` and `rep12` each receive weight 2; the other eight Table 2 conditions receive weight 1. Train and evaluation prompts must remain disjoint.

The Trestore code is a local implementation of the method described in the paper, not author-original source code or a pretrained checkpoint. Reproduction results may vary with model revisions, tokenizer versions, hardware, and checkpoint generation defaults; record those choices with your run.
