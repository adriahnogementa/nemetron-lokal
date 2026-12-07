from model import build_inputs, generate


def infer(model, processor, prompt, policy, thinking, show_input=False, **gen_kwargs):
    inputs = build_inputs(processor=processor, model=model, prompt=prompt, thinking=thinking, policy=policy)

    if show_input:
        eingabe = processor.batch_decode(inputs["input_ids"], skip_special_tokens=False)[0]
        print("=" * 30, "KOMPLETTER INPUT", "=" * 30)
        print(eingabe)
        print("=" * 30, f"{inputs['input_ids'].shape[-1]} Tokens", "=" * 30)

    out, generated, _ = generate(model=model, inputs=inputs, **gen_kwargs)
    outputs = processor.batch_decode(generated, skip_special_tokens=True)
    print(outputs)