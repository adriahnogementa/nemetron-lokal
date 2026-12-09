import time
import torch
import logging
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

logger = logging.getLogger(__name__)

#Model in die GPU laden
def load_model(model_id):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    logger.info(f"Using devicetype: {device} ")

    processor = AutoProcessor.from_pretrained(model_id)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to(device).eval()

    return processor, model

#Inputs werden so vorbereitet, dass Sie das Model verstehen würde -> <user>.. etc
def build_inputs(processor, model, prompt, thinking, policy):

    content = [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    
    inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                request_categories="/categories",
                enable_thinking=thinking,
                custom_policy=policy
            ).to(model.device)

    if logger.isEnabledFor(logging.DEBUG):
        text = processor.batch_decode(inputs["input_ids"], skip_special_tokens=False)[0]
        logger.debug("KOMPLETTER INPUT (%d Tokens):\n%s\n%s",
                           inputs["input_ids"].shape[-1], text, "=" * 60)
    return inputs

#Die generierten Inputs werden dem Model zur Inferenz gegeben. Das generated gibt zwei Dimensionen aus -> durchs sampeln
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


#Auf MPS laufen die Ops asynchron -> vor/nach der Zeitmessung warten, bis die GPU fertig ist
def _sync(model):
    if model.device.type == "mps":
        torch.mps.synchronize()
    elif model.device.type == "cuda":
        torch.cuda.synchronize()


#Zählt pro Sequenz die Tokens bis einschließlich dem ersten EOS. Bei mehreren Samples sind die
#kürzeren rechts gepaddet, das Padding soll nicht mitgezählt werden.
def _count_output_tokens(model, generated):
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos_ids = set()
    elif isinstance(eos, int):
        eos_ids = {eos}
    else:
        eos_ids = set(eos)

    counts = []
    for row in generated.tolist():
        length = len(row)
        for i, token in enumerate(row):
            if token in eos_ids:
                length = i + 1
                break
        counts.append(length)
    return counts

#Eine Liste mit Tokens wird an das Model zurückgegeben und mit einem Suffix ergänzt. Danach wird das Model die Ausgabe ergänzen
#Wird für verbalized benötigt, weil aus Erfahrung das Model (Nemetron 3.5 CS) die Custom Policy ignoriert.
def continue_with(processor, model, inputs, generated_tokens, suffix, max_new_tokens=6):
    suffix_ids = processor.tokenizer.encode(suffix, add_special_tokens=False)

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

    new_tokens = out[0][prefix.shape[-1]:]
    # Der komplette Prefix (Prompt + Antwort + Suffix) wird hier erneut verarbeitet
    stats = {
        "step": "confidence_continuation",
        "duration_s": duration_s,
        "input_tokens": prefix.shape[-1],
        "num_sequences": 1,
        "output_tokens": len(new_tokens),
        "output_tokens_per_sequence": [len(new_tokens)],
        "generation_steps": len(new_tokens),
    }
    return processor.decode(new_tokens, skip_special_tokens=True), stats