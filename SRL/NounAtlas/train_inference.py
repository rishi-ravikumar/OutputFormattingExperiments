from unsloth import FastLanguageModel
import torch
import sys
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported
import json
import pickle
from tqdm import tqdm

# example: python train_inference.py inline_token unsloth/Qwen2.5-3B-Instruct qw3b_inline_token
output_format = sys.argv[1] # inline_token
model_name = sys.argv[2] # unsloth/Qwen2.5-3B-Instruct
train_run_name = sys.argv[3] # qw3b_inline_token

max_seq_length = 2048
dtype = None
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)

def formatting_prompts_func(example_batch):
    texts = []
    for prompt, completion in zip(example_batch["prompt"], example_batch["completion"]):
        chat = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion}
        ]
        text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return {"text": texts}

dataset = load_dataset("json", data_files=f"./processed/{output_format}/train.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched=True)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        warmup_steps = 5,
        num_train_epochs = 1,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        optim = "adamw_8bit",
        seed = 3407,
        report_to = "none",
        output_dir=f"./{train_run_name}_outputs",
        logging_steps=500,
        save_total_limit=2,
    ),
)

trainer_stats = trainer.train()

model.save_pretrained(f"./{train_run_name}_model")
tokenizer.save_pretrained(f"./{train_run_name}_tokenizer")

with open(f"./processed/{output_format}/test.jsonl", 'r') as f:
    test_data = [json.loads(line) for line in f]

FastLanguageModel.for_inference(model)

responses = []

for i, sample in enumerate(tqdm(test_data)):
    chat = [{"role": "user", "content": sample["prompt"]}]
    input_text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            use_cache=True,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_tokens = inputs.input_ids[0]
    generated_tokens = outputs[0]
    new_tokens = generated_tokens[len(prompt_tokens):]
    assistant_response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    responses.append(assistant_response.strip())

    if i < 5:
        print(assistant_response.strip())
        print("-" * 50)


with open(f'{train_run_name}_responses.pkl', 'wb') as f:
    pickle.dump(responses, f)