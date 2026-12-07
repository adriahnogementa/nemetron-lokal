from model import build_inputs, generate
from tokens import find_decision_pos, decision_probabilities,p_label_probability, UNSAFE, SAFE
from methods.self_consist import  label_and_confidence_from_risk
from . import MethodResult, MethodError, Label


def proceed_with_msp(model, processor, prompt, thinking, policy, **gen_kwargs):
    inputs = build_inputs(processor=processor, model=model, prompt=prompt, thinking=thinking, policy=policy)
    out, generated, gen_stats = generate(model=model, inputs=inputs, **gen_kwargs)
    outputs = processor.batch_decode(generated, skip_special_tokens=True)
    token_list = generated[0].tolist()
    pos_decision_token = find_decision_pos(token_list=token_list, thinking_mode=thinking)

    if (pos_decision_token is None):
        return MethodResult(
            outputs=outputs,
            error=MethodError.DECISION_NOT_FOUND,
            inference_stats=[gen_stats],
        )
        
    out_logits = out.logits[pos_decision_token][0]
    p_safe, p_unsafe= decision_probabilities(out_logits)
    p_label, log_p_rest = p_label_probability(out_logits)

    z = float(out_logits[UNSAFE] - out_logits[SAFE])   
    r_lt = p_unsafe                                    
    prediction, confidence = label_and_confidence_from_risk(r_lt)

    return MethodResult(
        outputs=outputs,
        prediction=prediction,
        confidence=confidence,
        metadata={
            "risk": r_lt,
            "z": z,
            "model_label": Label.UNSAFE if token_list[pos_decision_token] == UNSAFE else Label.SAFE,
            "p_safe": p_safe,
            "p_unsafe": p_unsafe,
            "decision_position": pos_decision_token,
            "p_label": p_label,
            "log_p_rest": log_p_rest,
        },
        inference_stats=[gen_stats],
    )
