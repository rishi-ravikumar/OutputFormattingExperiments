# Lost in Formatting

Code and data for the EACL 2026 paper [Lost in Formatting: How Output Formats Skew LLM Performance on Information Extraction](https://aclanthology.org/2026.eacl-long.256/).

We fine-tune eight instruction-tuned LLMs on six information extraction benchmarks, varying only the format in which the model is asked to write its answer. This repository holds the formatted datasets, the fine-tuning and inference scripts and the evaluation script.

## Output formats

Six informationally equivalent formats, shown here for event detection on PHEE:

| Format | Example completion |
| --- | --- |
| `freetext` | `'associated' is an event of type 'Adverse_event'` |
| `tuple` | `((associated; Adverse_event))` |
| `standoff` | `[{'event_type': 'Adverse_event', 'trigger': 'associated'}]` |
| `inline_xml` | `... and <Adverse_event> developed </Adverse_event> a spontaneous ...` |
| `inline_linear` | `... and\|O developed\|B-Adverse_event a\|O spontaneous\|O ...` |
| `column` | one `token tag` pair per line |

## Structure

```
ED/   ACE05, PHEE                 event detection
NER/  CDR, Ontonotes              named entity recognition
SRL/  NounAtlas, SemEval12 SpRL   semantic role labelling
Evaluation/eval.py
```

Each benchmark folder contains:

- `unprocessed/` the source dataset
- `processed/<format>/{train,valid,test}.jsonl` prompt-completion pairs, one JSON object per line
- `data_processing.ipynb` converts `unprocessed/` into every format
- `train_inference.py` fine-tunes one model on one format and writes its test set predictions
- `run_*.sh` the runs reported in the paper, grouped by model size

## Data

Formatted data is included for five of the six benchmarks. ACE 2005 is not open access, so only its folder structure and processing notebook are provided. To rebuild it:

1. Obtain ACE 2005 from the LDC and preprocess it with [TextEE](https://github.com/ej0cl6/TextEE/tree/main/data/preprocessing/ace05).
2. Copy the split1 `train.json`, `dev.json` and `test.json` into `ED/ACE05/unprocessed/`.
3. Run `ED/ACE05/data_processing.ipynb` to produce `processed/<format>/`.

## Fine-tuning and inference

Training uses [Unsloth](https://github.com/unslothai/unsloth) with 4-bit QLoRA. From a benchmark folder:

```
python train_inference.py <format> <model> <run_name>
python train_inference.py standoff unsloth/Qwen2.5-3B-Instruct qw3b_standoff
```

Predictions are pickled to `<run_name>_responses.pkl`. Models used in the paper: Qwen2.5 3B/14B/32B, Llama 3.1 8B, Mistral 7B v0.3, Mistral Nemo 12B, Phi-3.5-mini and OLMo-2 32B.

## Evaluation

Place the response pickles in `Evaluation/<benchmark>/`, keeping the `<run_name>_responses.pkl` names so the format can be read off the filename. Then, from `Evaluation/`:

```
python eval.py <benchmark> <partial> <metric>
python eval.py ED-PHEE False f1
```

`<benchmark>` is one of `ED-ACE05`, `ED-PHEE`, `NER-CDR`, `NER-OntoNotes`, `SRL-NounAtlas`, `SRL-SpRL`. With `partial` set to `False` the full score dictionary is printed for every pickle in the folder; with `True` only `<metric>` is printed, one of `f1`, `precision`, `recall`, `gold_num` or `incorrect_class`. Gold answers are read from the corresponding `processed/<format>/test.jsonl`, so predictions are scored by parsing both sides with the same format-specific parser.

## Citation

```bibtex
@inproceedings{ravikumar-etal-2026-lost,
    title = "Lost in Formatting: How Output Formats Skew {LLM} Performance on Information Extraction",
    author = "Ravikumar, Rishi  and
      Ibrahim, Nuhu  and
      Batista-Navarro, Riza",
    editor = "Demberg, Vera  and
      Inui, Kentaro  and
      Marquez, Llu{\'i}s",
    booktitle = "Proceedings of the 19th Conference of the {E}uropean Chapter of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = mar,
    year = "2026",
    address = "Rabat, Morocco",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.eacl-long.256/",
    doi = "10.18653/v1/2026.eacl-long.256",
    pages = "5498--5513",
    ISBN = "979-8-89176-380-7",
}
```

## Licence

Code and formatted data are released under the Apache 2.0 licence in `LICENSE`. The underlying corpora remain subject to their own licences.
