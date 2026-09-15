# Lost in Formatting: How Output Formats Skew LLM Performance on Information Extraction

Authors: [Rishi Ravikumar](https://rishiravikumar.com) and [Riza Batista-Navarro](https://scholar.google.com/citations?user=fRBJmp9gk_cC&hl=en)

Code and data for the EACL 2026 paper [Lost in Formatting: How Output Formats Skew LLM Performance on Information Extraction](https://aclanthology.org/2026.eacl-long.256/).


We fine-tune eight instruction-tuned LLMs on six information extraction benchmarks, varying only the output format the model is asked to respond in. This repository holds the formatted datasets, the fine-tuning and inference scripts and the evaluation script.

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

- `unprocessed/` the source dataset, where it is redistributable
- `processed/<format>/{train,valid,test}.jsonl` prompt-completion pairs, one JSON object per line
- `data_processing.ipynb` builds every format from the source dataset
- `train_inference.py` fine-tunes one model on one format and writes its test set predictions
- `run_*.sh` the runs reported in the paper, grouped by model size

## Data

Formatted data is included for five of the six benchmarks. ACE2005 is not open access, so only its folder structure and processing notebook are provided. To rebuild it:

1. Obtain ACE2005 from the LDC and preprocess it with [TextEE](https://github.com/ej0cl6/TextEE/tree/main/data/preprocessing/ace05).
2. Copy the split1 `train.json`, `dev.json` and `test.json` into `ED/ACE05/unprocessed/`.
3. Run `ED/ACE05/data_processing.ipynb` to produce `processed/<format>/`.

Ontonotes and NounAtlas have no `unprocessed/` folder: their notebooks pull `tner/ontonotes5` and `sapienzanlp/nounatlas_srl_corpus` from the Hugging Face Hub. SemEval12 SpRL has no official validation split, so the notebook pools the provided train and test files and re-splits them 70/10/20 under a fixed seed.

Every split is shuffled with a fixed seed at the end of each notebook, so row order carries no meaning.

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

## Known issues

Two bugs in the data processing came to light while preparing this release.

- The CDR freetext cell wrote the training set into all three splits, so the CDR freetext results in the paper were produced by fine-tuning and evaluating on the same 1050 training documents. The notebook and `NER/CDR/processed/freetext/{valid,test}.jsonl` are corrected here, which means those two files no longer correspond to the CDR freetext runs reported in the paper. Every other benchmark and format is unaffected.
- In `NER/Ontonotes/data_processing.ipynb`, an entity whose first tag is `I-` is written as `B-I-` rather than `B-<type>` in the column and inline_linear formats. This affects 35 sentences (30 train, 4 validation, 1 test). The code and data are left as they were used in the paper.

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
