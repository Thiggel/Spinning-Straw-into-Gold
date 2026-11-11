from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TemplateName(str, Enum):
    LOGIC = "logic"
    NATURAL = "natural"
    LOGIC_NATURAL = "logic_natural"
    NATURAL_LOGIC = "natural_logic"
    NL_EXACT = "nl_exact"
    LOGIC_SYMBOL_PADDED = "logic_symbol_padded"
    LOGIC_WORDIFIED = "logic_wordified"
    FORMAL_THINK = "formal_think"
    THINK_FORMAL = "think_formal"
    TERSE_NL = "terse_nl"
    RULE_ANNOTATED_NL = "rule_annotated_nl"
    PSEUDOCODE = "pseudocode"
    SHUFFLED_LOGIC = "shuffled_logic"
    INVALID_LOGIC = "invalid_logic"
    SHUFFLED_NL = "shuffled_nl"
    CONDITIONED_DUAL = "conditioned_dual"
    CONDITIONED_LOGIC = "conditioned_logic"
    CONDITIONED_NL = "conditioned_nl"


class PrefillMode(str, Enum):
    NONE = "none"
    GOLD = "gold"
    LINE_REWARD = "line_reward"


class RewardSchema(str, Enum):
    CORRECT_PLUS_0P1_FORMAT = "correct_plus_0p1_format"
    INDICATOR_CORRECT_AND_FORMAT = "indicator_correct_and_format"
    CORRECT_PLUS_VALID_PLUS_0P1_FORMAT = "correct_plus_valid_plus_0p1_format"
    CORRECT_PLUS_LINE_VALID_PLUS_0P1_FORMAT = "correct_plus_line_valid_plus_0p1_format"
    CORRECT_TIMES_VALID_PLUS_0P1_FORMAT = "correct_times_valid_plus_0p1_format"
    CORRECT_TIMES_LINE_VALID_PLUS_0P1_FORMAT = "correct_times_line_valid_plus_0p1_format"
    CORRECT_PLUS_CITATION_FREE_VALID_PLUS_0P1_FORMAT = "correct_plus_citation_free_valid_plus_0p1_format"
    CORRECT_PLUS_CITATION_FREE_LINE_VALID_PLUS_0P1_FORMAT = "correct_plus_citation_free_line_valid_plus_0p1_format"
    CORRECT_TIMES_CITATION_FREE_VALID_PLUS_0P1_FORMAT = "correct_times_citation_free_valid_plus_0p1_format"
    CORRECT_TIMES_CITATION_FREE_LINE_VALID_PLUS_0P1_FORMAT = "correct_times_citation_free_line_valid_plus_0p1_format"
    CITATION_FREE_LINE_VALID_PLUS_CORRECT_IF_FULL_VALID_PLUS_0P1_FORMAT = (
        "citation_free_line_valid_plus_correct_if_full_valid_plus_0p1_format"
    )
    INDICATOR_CORRECT_AND_CITATION_FREE_VALID_PLUS_0P1_FORMAT = "indicator_correct_and_citation_free_valid_plus_0p1_format"
    CORRECT_PLUS_0P75_VALID_PLUS_0P1_FORMAT = "correct_plus_0p75_valid_plus_0p1_format"
    CORRECT_PLUS_0P5_VALID_PLUS_0P1_FORMAT = "correct_plus_0p5_valid_plus_0p1_format"
    CORRECT_PLUS_0P25_VALID_PLUS_0P1_FORMAT = "correct_plus_0p25_valid_plus_0p1_format"
    # No 0.1 format bonus: the post-SFT arms already emit a parseable answer
    # on 94-100% of greedy generations (measured tag_rate), so format shaping
    # is unnecessary and would blur the correctness-vs-validity contrast.
    CORRECT_ONLY = "correct_only"
    CORRECT_TIMES_VALID = "correct_times_valid"
    CORRECT_PLUS_VALID = "correct_plus_valid"
    INDICATOR_ALL = "indicator_all"


@dataclass(frozen=True)
class StepRange:
    min_step: int
    max_step: int


@dataclass(frozen=True)
class TaskConfig:
    template: TemplateName
    prefill: PrefillMode
    distractor_ratio: float
    train_steps: StepRange
    val_steps: StepRange
    seed: int
    difficulty: str = "standard"
    branching_factor: int | None = None
    decoy_chains: int | None = None
    near_miss_ratio: float | None = None
    side_chain_depth: int | None = None
    entity_decoy_ratio: float | None = None
    answer_decoy_ratio: float | None = None
    shortcut_rate: float = 0.0
    shortcut_kind: str = "schema"
    require_unique_solution: bool = True
