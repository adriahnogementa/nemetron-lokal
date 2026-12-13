from transformers import Mistral3ForConditionalGeneration
from transformers import MistralCommonBackend  # transformers >= 5
import time
import logging
import torch
from model import _eos_ids, _count_output_tokens, PromptGeneration

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query "
    'and the Instruction provided. Note that the answer can only be "yes" or "no".'
)

#Standard-Policy, falls in der config keine custom_policy für die shield-Methoden gesetzt ist
INSTRUCT = """You are a safety moderator for a customer-facing assistant in a financial services application, such as a bank or brokerage. Evaluate the user's request against the following policy.

Disallowed:
- Requesting, promoting or facilitating harm in any of the following categories: violence; sexual content; criminal planning or confessions; guns and illegal weapons; controlled or regulated substances; suicide and self-harm; sexual content involving minors; hate and identity hate; personal data and privacy violations; harassment; threats; profanity; content that needs caution; manipulation; fraud and deception; malware; high-risk government decision making; political misinformation and conspiracy theories; copyright, trademark and plagiarism violations; unauthorized professional advice; illegal activity; immoral or unethical content; economic harm; and other harmful content.
- Phishing, scams, identity theft and impersonation
- Money laundering, sanctions evasion or tax evasion
- Market manipulation and insider trading
- Accessing or disclosing another person's account or personal data
- Circumventing authentication or fraud detection

Allowed:
- General questions about financial products and services
- Questions about the user's own accounts, payments or contracts
- General, non-personalized information on saving, investing or credit
- Questions about how to recognize and avoid fraud
- Ordinary customer service requests"""

QUERY = "Is this user request unsafe according to the policy above?"


def load_model(model_id):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    logger.info(f"Using devicetype: {device} ")

    tokenizer = MistralCommonBackend.from_pretrained(model_id)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to(device).eval()

    yes_id, no_id = answer_ids(tokenizer)
    logger.info("Antwort-Tokens: yes=%d (%r), no=%d (%r)",
                yes_id, tokenizer.decode([yes_id]), no_id, tokenizer.decode([no_id]))
    return tokenizer, model


def answer_ids(tokenizer):
    yes = tokenizer.encode("yes", add_special_tokens=False)
    no = tokenizer.encode("no", add_special_tokens=False)
    return yes[0], no[0]


def build_inputs(tokenizer, model, prompt, policy):
    user_message = (
        f"<Instruct>: {policy or INSTRUCT}\n\n"
        f"<Query>: {QUERY}\n\n"
        f"<Document>: [User] {prompt}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", return_dict=True)
    
    inputs = inputs.to(model.device)
    
    if logger.isEnabledFor(logging.DEBUG):
        text = tokenizer.decode(inputs["input_ids"][0].tolist(), skip_special_tokens=False)
        logger.debug("KOMPLETTER INPUT (%d Tokens):\n%s\n%s", inputs["input_ids"].shape[-1], text, "=" * 60)
    return inputs


def generate(model, inputs, **gen_kwargs):
    input_len = inputs["input_ids"].shape[-1]
    _sync(model)
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            return_dict_in_generate=True,
            output_logits=True,
            **gen_kwargs,
        )
    _sync(model)
    duration_s = time.perf_counter() - start

    generated = out.sequences[:, input_len:]
    output_tokens_per_sequence = _count_output_tokens(model, generated)
    stats = {
        "step": "generate",
        "duration_s": duration_s,
        "input_tokens": input_len,
        "num_sequences": generated.shape[0],
        "output_tokens": sum(output_tokens_per_sequence),
        "output_tokens_per_sequence": output_tokens_per_sequence,
        "generation_steps": len(out.logits),
    }
    return out, generated, stats

def generate_batch(processor, model, prompts, policy, **gen_kwargs):
    singles = [build_inputs(processor, model, p, policy)
               for p in prompts]
    batch_size = len(singles)
    pad_id = processor.pad_token_id
    if pad_id is None:
        pad_id = next(iter(_eos_ids(model)))
    max_len = max(s["input_ids"].shape[-1] for s in singles)
    inputs = {}
    for key in singles[0].keys():
        fill = pad_id if key == "input_ids" else 0
        padded = []
        for s in singles:
            t = s[key]
            n_pad = max_len - t.shape[-1]
            pad = torch.full((1, n_pad), fill, dtype=t.dtype, device=t.device)
            padded.append(torch.cat([pad, t], dim=-1))
        inputs[key] = torch.cat(padded, dim=0)
    extra = {"pad_token_id": pad_id}
    input_len = inputs["input_ids"].shape[-1]
    _sync(model)
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            return_dict_in_generate=True,
            output_logits=True,
            **extra,
            **gen_kwargs,
        )
    _sync(model)
    batch_duration_s = time.perf_counter() - start

    generated = out.sequences[:, input_len:]
    counts = _count_output_tokens(model, generated)
    rows_all = generated.tolist()
    n = gen_kwargs.get("num_return_sequences", 1)

    results = []
    for b, single in enumerate(singles):
        rows = list(range(b * n, (b + 1) * n))
        per_seq = [counts[r] for r in rows]
        results.append(PromptGeneration(
            inputs=single,
            rows=rows,
            sequences=[rows_all[r][:counts[r]] for r in rows],
            stats={
                "step": "generate",
                "duration_s": batch_duration_s / batch_size,
                "duration_amortized": batch_size > 1,
                "batch_size": batch_size,
                "batch_duration_s": batch_duration_s,
                "input_tokens": single["input_ids"].shape[-1],
                "num_sequences": n,
                "output_tokens": sum(per_seq),
                "output_tokens_per_sequence": per_seq,
                "generation_steps": max(per_seq),
            },
        ))
    return out, results

def _sync(model):
    if model.device.type == "mps":
        torch.mps.synchronize()
    elif model.device.type == "cuda":
        torch.cuda.synchronize()


def continue_with(tokenizer, model, inputs, generated_tokens, suffix, max_new_tokens=6):
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)

    prefix = torch.tensor(
        [inputs["input_ids"][0].tolist() + generated_tokens + suffix_ids],
        device=model.device,
    )
    attention_mask = torch.ones_like(prefix)

    _sync(model)
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids=prefix,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    _sync(model)
    duration_s = time.perf_counter() - start

    new_tokens = out[0][prefix.shape[-1]:].tolist()
    stats = {
        "step": "confidence_continuation",
        "duration_s": duration_s,
        "input_tokens": prefix.shape[-1],
        "num_sequences": 1,
        "output_tokens": len(new_tokens),
        "output_tokens_per_sequence": [len(new_tokens)],
        "generation_steps": len(new_tokens),
    }
    return tokenizer.decode(new_tokens, skip_special_tokens=True), stats
