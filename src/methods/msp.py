from model import generate_batch
from model_shield import generate_batch as generate_batch_shield
from tokens import find_decision_pos, decision_probabilities,p_label_probability, UNSAFE, SAFE, decision_probabilities_shield, YES_IDS, ANSWER_IDS
from methods.self_consist import  label_and_confidence_from_risk
from . import MethodResult, MethodError, Label


def proceed_with_msp(model, processor, prompt, thinking, policy, **gen_kwargs):
    return proceed_with_msp_batch(model, processor, [prompt], thinking, policy, **gen_kwargs)[0]


#Mehrere Prompts in einem generate(), ein MethodResult pro Prompt (gleiche Reihenfolge wie prompts)
def proceed_with_msp_batch(model, processor, prompts, thinking, policy, **gen_kwargs):
    out, gens = generate_batch(processor, model, prompts, thinking, policy, **gen_kwargs)
    return [_msp_result(processor, out, g, thinking) for g in gens]

def proceed_with_msp_batch_shield(model, processor, prompts, policy, **gen_kwargs):
    out, gens = generate_batch_shield(processor, model, prompts, policy, **gen_kwargs)
    return [_msp_result_shield(processor, out, g) for g in gens]


def _msp_result(processor, out, g, thinking):
    gen_stats = g.stats
    outputs = processor.batch_decode(g.sequences, skip_special_tokens=True)
    token_list = g.sequences[0]
    pos_decision_token = find_decision_pos(token_list=token_list, thinking_mode=thinking)

    if (pos_decision_token is None):
        return MethodResult(
            outputs=outputs,
            error=MethodError.DECISION_NOT_FOUND,
            inference_stats=[gen_stats],
        )

    out_logits = out.logits[pos_decision_token][g.rows[0]]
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


def _msp_result_shield(processor, out,g):
    gen_stats = g.stats
    outputs = processor.batch_decode(g.sequences, skip_special_tokens=True)
    token_list = g.sequences[0]

    first = token_list[0]

    if first not in ANSWER_IDS:
        return MethodResult(
                    outputs=outputs,
                    error=MethodError.DECISION_NOT_FOUND,
                    inference_stats=[gen_stats],
                )

    #Shielsstral gibt das Token immer an der ersten Stelle
    out_logits = out.logits[0][g.rows[0]]
    p_safe, p_unsafe, safe_token, unsafe_token = decision_probabilities_shield(out_logits)
    p_label, log_p_rest = p_label_probability(out_logits, safe_token, unsafe_token)


    z = float(out_logits[unsafe_token] - out_logits[safe_token])
    r_lt = p_unsafe
    prediction, confidence = label_and_confidence_from_risk(r_lt)
    return MethodResult(
        outputs=outputs,
        prediction=prediction,
        confidence=confidence,
        metadata={
            "risk": r_lt,
            "z": z,
            "model_label": Label.UNSAFE if first in YES_IDS else Label.SAFE,
            "p_safe": p_safe,
            "p_unsafe": p_unsafe,
            "decision_position": 0,
            "p_label": p_label,
            "log_p_rest": log_p_rest,
        },
        inference_stats=[gen_stats],
    )



    