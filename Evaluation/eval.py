import sys
import os
import json
import pickle
import re

# Usage: python eval.py <benchmark> <partial> <metric>
# benchmark: ED-ACE05, ED-PHEE, NER-CDR, NER-OntoNotes, SRL-NounAtlas, SRL-SpRL
# partial:   True to print a single metric, False to print the full score dict
# metric:    f1, precision, recall, gold_num, incorrect_class
if len(sys.argv) < 4:
    print("Usage: python eval.py <benchmark> <partial> <metric>")
    sys.exit(1)

benchmark = sys.argv[1]
partial = sys.argv[2]
metric = sys.argv[3]

task_name = benchmark.split("-")[0]

benchmark_name = benchmark.split("-")[1]
if benchmark_name == "OntoNotes":
    benchmark_name = "Ontonotes"
elif benchmark_name == "SpRL":
    benchmark_name = "SemEval12 SpRL"

if benchmark[:2] == "ED":
    freetext_format_id = "ed"
elif benchmark[:3] == "NER":
    freetext_format_id = "ner"
elif benchmark == "SRL-NounAtlas":
    freetext_format_id = "srl_nounatlas"
elif benchmark == "SRL-SpRL":
    freetext_format_id = "srl_sprl"
else:
    print("Unknown benchmark", benchmark)
    sys.exit(1)

if benchmark[:2] == "ED":
    standoff_format_id = "ed"
elif benchmark == "NER-CDR":
    standoff_format_id = "ner_cdr"
elif benchmark == "NER-OntoNotes":
    standoff_format_id = "ner_ontonotes"
else:
    standoff_format_id = freetext_format_id

files_to_test = [f for f in os.listdir(benchmark) if os.path.isfile(os.path.join(benchmark, f))]

# ------------------------------

def safe_div(num, denom):
    return num / denom if denom > 0 else 0.0

def compute_f1(predicted, gold, matched):
    precision = safe_div(matched, predicted)
    recall = safe_div(matched, gold)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return precision*100.0, recall*100.0, f1*100.0

def compute_metrics(gold_tri_id, pred_tri_id):
    tri_id_f1 = compute_f1(len(pred_tri_id), len(gold_tri_id), len(gold_tri_id & pred_tri_id))
    if partial == "True":
        if metric == "f1":
            return tri_id_f1[2]
        elif metric == "precision":
            return tri_id_f1[0]
        elif metric == "recall":
            return tri_id_f1[1]
        elif metric == "gold_num":
            return len(gold_tri_id)
        elif metric == "incorrect_class":
            count = 0
            for x in gold_tri_id - pred_tri_id:
                for y in pred_tri_id - gold_tri_id:
                    if x[0] == y[0] and not x[1] == y[1] and x[2] == y[2] and x[3] == y[3]:
                        count += 1
            return safe_div(count, len(pred_tri_id - gold_tri_id))
    else:
        return {
            "pred_num": len(pred_tri_id),
            "gold_num": len(gold_tri_id),
            "match_num": len(gold_tri_id & pred_tri_id),
            "precision": tri_id_f1[0],
            "recall": tri_id_f1[1],
            "f1": tri_id_f1[2],
        }

# (pattern, group of first tuple element, group of second element, group the
# occurrence counter is keyed on)
FREETEXT_PATTERNS = {
    "ed": (r"'((?:\\'|[^'])*)' is an event of type '((?:\\'|[^'])*)';?", 1, 0, 0),
    "ner": (r"'((?:\\'|[^'])*)' is an entity of type '((?:\\'|[^'])*)';?", 1, 0, 0),
    "srl_nounatlas": (r"\[\[\s*(.*?)\s*\]\]\s*has the semantic role\s*\[\[\s*(.*?)\s*\]\];?", 1, 0, 0),
    "srl_sprl": (r"'((?:\\'|[^'])*)' has the semantic role '((?:\\'|[^'])*)';?", 1, 0, 0),
}

STANDOFF_PATTERNS = {
    "ed": (r"{'event_type'\s*:\s*'((?:\\'|[^'])*)'\s*,\s*'trigger'\s*:\s*'((?:\\'|[^'])*)'}", 1, 0, 1),
    "srl_sprl": (r"{'span_text'\s*:\s*'((?:\\'|[^'])*)'\s*,\s*'semantic_role'\s*:\s*'((?:\\'|[^'])*)'}", 0, 1, 0),
    "srl_nounatlas": (r"{'span'\s*:\s*'((?:\\'|[^'])*)'\s*,\s*'role'\s*:\s*'((?:\\'|[^'])*)'}", 0, 1, 0),
    "ner_cdr": (r"{'entity_text'\s*:\s*'((?:\\'|[^'])*)'\s*,\s*'entity_type'\s*:\s*'((?:\\'|[^'])*)'}", 0, 1, 0),
    "ner_ontonotes": (r"{'entity_type'\s*:\s*'((?:\\'|[^'])*)'\s*,\s*'entity_span'\s*:\s*'((?:\\'|[^'])*)'}", 1, 0, 1),
}

def extract_pairs(lst, patterns, format_id):
    if format_id not in patterns:
        print("Format id", format_id, "doesn't exist")
        return []
    pattern, first, second, key_group = patterns[format_id]

    parsed = []
    for i, item in enumerate(lst):
        span = dict()
        for match in re.findall(pattern, item):
            key = match[key_group]
            parsed.append((match[first], match[second], span.get(key, 0), i))
            span[key] = span.get(key, 0) + 1
    return parsed

def extract_bio(strings, pattern):
    """Spans from token|tag (inline linear) or token tag (column) sequences."""
    pattern = re.compile(pattern)

    result = []
    for i, line in enumerate(strings):
        parsed_pairs = []
        span = ''
        inside = False
        curr_label = None

        for token, tag in pattern.findall(line):
            if tag[:2] == 'B-':
                if inside:
                    parsed_pairs.append((span.strip(), curr_label))
                span = token + " "
                curr_label = tag[2:]
                inside = True
            elif tag[:2] == "I-":
                if not inside:
                    continue
                elif not tag[2:] == curr_label:
                    parsed_pairs.append((span.strip(), curr_label))
                    inside = False
                    curr_label = None
                    span = ''
                else:
                    span += token + " "
            elif tag == "O":
                if inside:
                    parsed_pairs.append((span.strip(), curr_label))
                inside = False
                curr_label = None
                span = ''
        if inside:
            parsed_pairs.append((span.strip(), curr_label))

        prediction_counts = dict()
        for p in parsed_pairs:
            result.append((p[0], p[1], prediction_counts.get(p, 0), i))
            prediction_counts[p] = prediction_counts.get(p, 0) + 1

    return result

def extract_ix(spans_list):
    extracted_spans = []
    for i, sentence in enumerate(spans_list):
        spans = dict()
        for label_type, span_text in re.findall(r'<([^>]+)> (.*?) </\1>', sentence):
            extracted_spans.append((span_text, label_type, spans.get(span_text, 0), i))
            spans[span_text] = spans.get(span_text, 0) + 1
    return extracted_spans

def extract_tu(lst):
    parsed = []
    for i, item in enumerate(lst):
        spans = dict()
        for trigger, label in re.findall(r'(?:\()?[(](.*?); (.*?)\)', item):
            trigger, label = trigger.strip(), label.strip()
            parsed.append((trigger, label, spans.get(trigger, 0), i))
            spans[trigger] = spans.get(trigger, 0) + 1
    return parsed

def extract(lst, format):
    if format == "freetext":
        return extract_pairs(lst, FREETEXT_PATTERNS, freetext_format_id)
    elif format == "standoff":
        return extract_pairs(lst, STANDOFF_PATTERNS, standoff_format_id)
    elif format == "inline_linear":
        return extract_bio(lst, r'(\S+)\|(\S+)')
    elif format == "column":
        return extract_bio(lst, r'(\S+) (\S+)')
    elif format == "inline_xml":
        return extract_ix(lst)
    elif format == "tuple":
        return extract_tu(lst)
    else:
        print("Format", format, "doesn't exist")
        return []

# --------------------------

FORMATS = ["freetext", "inline_linear", "standoff", "inline_xml", "column", "tuple"]

for file in sorted(files_to_test):
    if file[0] == ".":
        continue

    format = next((f for f in FORMATS if f in file), None)
    if format is None:
        print("File name out of place", file)
        continue

    with open(f"./{benchmark}/{file}", 'rb') as f:
        outputs = pickle.load(f)

    original = []
    with open(f"../{task_name}/{benchmark_name}/processed/{format}/test.jsonl", 'r') as infile:
        for line in infile:
            original.append(json.loads(line)["completion"])

    print(file)
    print(compute_metrics(set(extract(original, format)), set(extract(outputs, format))))
    print("-----")
