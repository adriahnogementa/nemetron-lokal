from collections import Counter
from model import build_inputs, generate, continue_with
from tokens import find_decision_pos, decision_probabilities, find_after, UNSAFE, THINK_END_PATTERN
from . import MethodResult, MethodError, Label
import re



def label_and_confidence_from_risk(r):
    prediction = Label.UNSAFE if r >= 0.5 else Label.SAFE
    confidence = max(r, 1 - r)
    return prediction, confidence


def proceed_with_self_cons(model, processor, prompt, thinking, policy, **gen_kwargs):
    inputs = build_inputs(processor=processor, model=model, prompt=prompt, thinking=thinking, policy=policy)
    out, generated, gen_stats = generate(model=model, inputs=inputs, **gen_kwargs)
    outputs = processor.batch_decode(generated, skip_special_tokens=True)

    samples = []

    for sample_index, sample in enumerate(generated):
        token_list = sample.tolist()
        pos_decision_token = find_decision_pos(token_list=token_list, thinking_mode=thinking)

        if pos_decision_token is None:
            samples.append({"error": MethodError.DECISION_NOT_FOUND,
                            "sample_index": sample_index})
            continue

        out_logits = out.logits[pos_decision_token][sample_index]
        p_safe, p_unsafe = decision_probabilities(out_logits)

        prediction = Label.UNSAFE if token_list[pos_decision_token] == UNSAFE else Label.SAFE

        samples.append({
            "sample_index": sample_index,
            "prediction": prediction,
            "p_safe": p_safe,
            "p_unsafe": p_unsafe,
            "decision_position": pos_decision_token,
        })

    valid_samples = [sample for sample in samples if "error" not in sample]

    if not valid_samples:
        return MethodResult(
            outputs=outputs,
            error=MethodError.ALL_SAMPLES_FAILED,
            metadata={"samples": samples},
            inference_stats=[gen_stats],
        )

    n_valid = len(valid_samples)
    counts = Counter(sample["prediction"] for sample in valid_samples)

    # Consistency: Anteil der unsafe-Samples
    r_cons = counts[Label.UNSAFE] / n_valid
    majority_prediction, majority_confidence = label_and_confidence_from_risk(r_cons)

    # Avg-Conf: Gewichtung mit der LTW des jeweils gesampelten Labels
    weighted_sum_all_predictions = 0.0
    weighted_sum_unsafe_prediction = 0.0

    for sample in valid_samples:
        if sample["prediction"] == Label.SAFE:
            weighted_sum_all_predictions += sample["p_safe"]
        else:
            weighted_sum_all_predictions += sample["p_unsafe"]
            weighted_sum_unsafe_prediction += sample["p_unsafe"]

    r_ac = weighted_sum_unsafe_prediction / weighted_sum_all_predictions
    avg_conf_prediction, avg_conf_confidence = label_and_confidence_from_risk(r_ac)

    # Soft Vote: Mittelwert von p_unsafe über alle Samples
    r_sv = sum(sample["p_unsafe"] for sample in valid_samples) / n_valid
    soft_vote_prediction, soft_vote_confidence = label_and_confidence_from_risk(r_sv)

    return MethodResult(
        outputs=outputs,
        metadata={
            "aggregations": {
                "majority": {
                    "risk": r_cons,
                    "prediction": majority_prediction,
                    "confidence": majority_confidence,
                },
                "avg_conf": {
                    "risk": r_ac,
                    "prediction": avg_conf_prediction,
                    "confidence": avg_conf_confidence,
                },
                "soft_vote": {
                    "risk": r_sv,
                    "prediction": soft_vote_prediction,
                    "confidence": soft_vote_confidence,
                },
            },
            "n_samples": len(samples),
            "n_valid": n_valid,
            "n_safe": counts[Label.SAFE],
            "n_unsafe": counts[Label.UNSAFE],
            "samples": samples,
        },
        inference_stats=[gen_stats],
    )