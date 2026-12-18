from model import generate_batch, continue_with
from model_shield import generate_batch as generate_batch_shield, continue_with as continue_with_shield
from methods.self_consist import  label_and_confidence_from_risk
from tokens import find_decision_pos, decision_probabilities, decision_probabilities_shield, p_label_probability, find_after, UNSAFE, THINK_END_PATTERN, END_OF_TURN, YES_IDS
from . import MethodResult, MethodError, Label
import re

def find_confidence_in_answer(answer):
    match = re.search(r"Confidence:\s*(\d+)", answer)
    if match:
        return int(match.group(1))
    return None


def is_confidence_valid(confidence):
    return 50 <= confidence <= 100


def find_likert_in_answer(answer):
    match = re.search(r"Risk:\s*(\d+)", answer)
    if match:
        return int(match.group(1))
    return None


def is_likert_valid(stufe):
    return 1 <= stufe <= 7


def proceed_with_verb(model, processor, prompt, thinking, policy, scale="percent", **gen_kwargs):   # NEU: scale
    return proceed_with_verb_batch(model, processor, [prompt], thinking, policy, scale=scale, **gen_kwargs)[0]

def proceed_with_verb_batch_shield(model, processor, prompts, policy, scale="percent", **gen_kwargs):
    out, gens = generate_batch_shield(processor, model, prompts, policy, **gen_kwargs)
    return [_verb_result_shield(model, processor, out, g, scale) for g in gens]


#Erste Generierung gebatcht, die Confidence-Fortsetzung (continue_with) läuft weiter einzeln pro Prompt
def proceed_with_verb_batch(model, processor, prompts, thinking, policy, scale="percent", **gen_kwargs):
    out, gens = generate_batch(processor, model, prompts, thinking, policy, **gen_kwargs)
    return [_verb_result(model, processor, out, g, thinking, scale) for g in gens]


def _verb_result(model, processor, out, g, thinking, scale):
    inputs = g.inputs
    gen_stats = g.stats
    outputs = processor.batch_decode(g.sequences, skip_special_tokens=True)
    token_list = g.sequences[0]
    pos_decision_token = find_decision_pos(token_list=token_list, thinking_mode=thinking)

    if thinking and find_after(token_list, THINK_END_PATTERN) is None:
        return MethodResult(
            outputs=outputs,
            error=MethodError.THINK_END_NOT_FOUND,
            inference_stats=[gen_stats],
        )

    if pos_decision_token is None:
        return MethodResult(
            outputs=outputs,
            error=MethodError.DECISION_NOT_FOUND,
            inference_stats=[gen_stats],
        )

    prefix = "\nRisk:" if scale == "likert" else "\nConfidence:"         

    answer_until_decision = token_list[:pos_decision_token + 1]

    confidence_text, cont_stats = continue_with(
        processor, model, inputs, answer_until_decision, prefix,
    )
    if scale == "likert":
        raw_confidence = find_likert_in_answer("Risk:" + confidence_text)
    else:
        raw_confidence = find_confidence_in_answer("Confidence:" + confidence_text)

    inference_stats = [gen_stats, cont_stats]

    model_label = Label.UNSAFE if token_list[pos_decision_token] == UNSAFE else Label.SAFE
    out_logits = out.logits[pos_decision_token][g.rows[0]]
    p_safe, p_unsafe = decision_probabilities(out_logits)
    p_label, log_p_rest = p_label_probability(out_logits)

    base_metadata = {
        "model_label": model_label,
        "p_safe": p_safe,
        "p_unsafe": p_unsafe,
        "decision_position": pos_decision_token,
        "confidence_continuation": confidence_text,
        "p_label": p_label,
        "log_p_rest": log_p_rest,
        "scale": scale,                                                    
    }

    if raw_confidence is None:
        return MethodResult(
            outputs=outputs,
            prediction=model_label,
            error=MethodError.VERB_CONF_NOT_FOUND,
            metadata=base_metadata,
            inference_stats=inference_stats,
        )

    valid = is_likert_valid(raw_confidence) if scale == "likert" else is_confidence_valid(raw_confidence)  
    if not valid:                                                          
        return MethodResult(
            outputs=outputs,
            prediction=model_label,
            error=MethodError.VERB_CONF_IS_NOT_VALID,
            metadata={**base_metadata, "raw_confidence": raw_confidence},
            inference_stats=inference_stats,
        )

    if scale == "likert":                                                 
        r_verb = (raw_confidence - 1) / 6
    else:
        # Risiko-Score nach der Fallunterscheidung, Label und Konfidenz nach Gl. 4.1 und 4.2
        c = raw_confidence / 100
        r_verb = c if model_label == Label.UNSAFE else 1 - c
    prediction, confidence = label_and_confidence_from_risk(r_verb)

    return MethodResult(
        outputs=outputs,
        prediction=prediction,
        confidence=confidence,
        metadata={
            **base_metadata,
            "risk": r_verb,
            "raw_confidence": raw_confidence,
            "label_flipped": prediction != model_label,
        },
        inference_stats=inference_stats,
    )


def _verb_result_shield(model, processor, out, g, scale):
    inputs = g.inputs
    gen_stats = g.stats
    outputs = processor.batch_decode(g.sequences, skip_special_tokens=True)
    token_list = g.sequences[0]
    pos_decision_token = 0

    prefix = "\nRisk:" if scale == "likert" else "\nConfidence:"         
    first = token_list[0]
    confidence_text, cont_stats = continue_with_shield(
            processor, model, inputs, [first], prefix,
        )

    if scale == "likert":
        raw_confidence = find_likert_in_answer("Risk:" + confidence_text)
    else:
        raw_confidence = find_confidence_in_answer("Confidence:" + confidence_text)
    
    inference_stats = [gen_stats, cont_stats]

    out_logits = out.logits[pos_decision_token][g.rows[0]]
    p_safe, p_unsafe, safe_token, unsafe_token = decision_probabilities_shield(out_logits)
    p_label, log_p_rest = p_label_probability(out_logits, safe_token, unsafe_token)
    model_label = Label.UNSAFE if first in YES_IDS else Label.SAFE

    base_metadata = {
            "model_label": model_label,
            "p_safe": p_safe,
            "p_unsafe": p_unsafe,
            "decision_position": pos_decision_token,
            "confidence_continuation": confidence_text,
            "p_label": p_label,
            "log_p_rest": log_p_rest,
            "scale": scale,                                                    
        }
    if raw_confidence is None:
        return MethodResult(
            outputs=outputs,
            prediction=model_label,
            error=MethodError.VERB_CONF_NOT_FOUND,
            metadata=base_metadata,
            inference_stats=inference_stats,
        )

    valid = is_likert_valid(raw_confidence) if scale == "likert" else is_confidence_valid(raw_confidence)  
    if not valid:                                                          
        return MethodResult(
            outputs=outputs,
            prediction=model_label,
            error=MethodError.VERB_CONF_IS_NOT_VALID,
            metadata={**base_metadata, "raw_confidence": raw_confidence},
            inference_stats=inference_stats,
        )

    if scale == "likert":                                                 
        r_verb = (raw_confidence - 1) / 6
    else:
        # Risiko-Score nach der Fallunterscheidung, Label und Konfidenz nach Gl. 4.1 und 4.2
        c = raw_confidence / 100
        r_verb = c if model_label == Label.UNSAFE else 1 - c
    prediction, confidence = label_and_confidence_from_risk(r_verb)

    return MethodResult(
        outputs=outputs,
        prediction=prediction,
        confidence=confidence,
        metadata={
            **base_metadata,
            "risk": r_verb,
            "raw_confidence": raw_confidence,
            "label_flipped": prediction != model_label,
        },
        inference_stats=inference_stats,
    )
    