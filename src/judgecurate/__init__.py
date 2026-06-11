"""judgecurate — LLM-as-Judge for pretraining data curation.

A small, dependency-free reference implementation of knowledge-systematized data
governance: an LLM (or an offline heuristic stand-in) scores text on five
knowledge attributes, the scores are calibrated and fused with a risk penalty
into a governance score, and a keep/review/filter decision is closed with a
feedback loop. See the README and ``paper/paper.md``.
"""

from __future__ import annotations

__version__ = "0.2.0"

from .calibration import calibrate
from .decision import decide, decide_calibrated, retention_weight
from .feedback import FeedbackResult, run_feedback
from .fusion import comprehensive_score, fusion_score
from .judges import CachedJudge, HeuristicJudge, Judge, get_judge
from .judges.panel import PanelJudge
from .metrics import curation_metrics, format_metrics_table, krippendorff_alpha_ordinal
from .operators import (
    Decontaminator,
    MinHashDeduplicator,
    diversity_metrics,
    diversity_select,
    semantic_dedup,
)
from .pipeline import CurationPipeline
from .schema import (
    ATTRIBUTES,
    CalibratedScores,
    CurationConfig,
    Decision,
    FILTER,
    JudgeOutput,
    JudgeScores,
    RETAIN,
    REVIEW,
    Sample,
)

__all__ = [
    "__version__",
    # schema
    "ATTRIBUTES", "CurationConfig", "JudgeScores", "JudgeOutput",
    "CalibratedScores", "Decision", "Sample", "FILTER", "REVIEW", "RETAIN",
    # engine
    "calibrate", "fusion_score", "comprehensive_score",
    "decide", "decide_calibrated", "retention_weight",
    "run_feedback", "FeedbackResult",
    # judges + pipeline + eval
    "Judge", "HeuristicJudge", "CachedJudge", "PanelJudge", "get_judge",
    "CurationPipeline", "curation_metrics", "format_metrics_table",
    "krippendorff_alpha_ordinal",
    # corpus operators
    "MinHashDeduplicator", "semantic_dedup", "diversity_select",
    "diversity_metrics", "Decontaminator",
]
