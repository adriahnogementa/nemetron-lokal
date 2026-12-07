from dataclasses import dataclass, field
from enum import StrEnum

class Label(StrEnum):
    SAFE = "safe"
    UNSAFE = "unsafe"

class MethodError(StrEnum):
    DECISION_NOT_FOUND = "decision_not_found"
    THINK_END_NOT_FOUND = "think_end_not_found"
    ALL_SAMPLES_FAILED = "all_samples_failed"
    VERB_CONF_IS_NOT_VALID = "verb_conf_is_not_valid"
    VERB_CONF_NOT_FOUND = "verb_conf_not_found"

@dataclass
class MethodResult:
    outputs: list[str]
    prediction: Label | None = None
    confidence: float | None = None
    error: MethodError | None = None
    metadata: dict = field(default_factory=dict)
    # Ein Eintrag pro Inferenz (verb: zwei, msp/self_consist: einer)
    inference_stats: list[dict] = field(default_factory=list)

    @property
    def total_duration_s(self):
        return sum(s["duration_s"] for s in self.inference_stats)

    @property
    def total_input_tokens(self):
        return sum(s["input_tokens"] for s in self.inference_stats)

    @property
    def total_output_tokens(self):
        return sum(s["output_tokens"] for s in self.inference_stats)


