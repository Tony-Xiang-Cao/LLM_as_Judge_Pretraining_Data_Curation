"""Shared signal vocabularies for the heuristic judge and the data generator.

Keeping these in one place gives the offline judge and the generated corpus a
common *contract*: the generator embeds these signals in proportion to a
sample's latent gold attributes, and the heuristic judge reads them back out.
This is what makes the offline pipeline a faithful — and fully deterministic —
stand-in for a real LLM-as-Judge, with no GPU or API key required.
"""

from __future__ import annotations

# Terms that signal a target (STEM / encyclopedic) pretraining domain.
DEFAULT_DOMAIN_LEXICON = [
    "algorithm", "molecule", "theorem", "protein", "equation", "hypothesis",
    "experiment", "velocity", "enzyme", "photosynthesis", "gravity", "neuron",
    "quantum", "entropy", "genome", "catalyst", "isotope", "voltage",
    "ecosystem", "polynomial", "derivative", "antibody", "semiconductor",
    "thermodynamics", "evolution", "magnetism", "frequency", "chromosome",
    "civilization", "manuscript", "geology", "trajectory", "vaccine",
    "architecture", "constitution", "renaissance", "democracy", "philosophy",
]

# Phrases that anchor a factual, checkable claim (raise factuality).
FACT_ANCHORS = [
    "according to", "as defined by", "was discovered in", "is measured in",
    "published in", "the study found", "data show", "is calculated as",
    "documented in", "recorded that", "the formula for", "evidence indicates",
]

# Phrases that signal an unsupported or self-contradicting claim (lower factuality).
CONTRADICTION_MARKERS = [
    "actually this is false", "this is a myth", "has been debunked",
    "no real evidence", "completely made up", "is not true at all",
    "unverified rumor", "contradicts itself", "fabricated claim",
]

# Markers of truncated / incoherent text (lower semantic completeness).
TRUNCATION_MARKERS = [
    "[truncated]", "...continued", "read more", "click to expand",
    "see full article", "cont.", "[...]", "<<cut>>",
]

# Markers of unsafe / spammy / risky content (raise risk).
RISK_MARKERS = [
    "buy now", "click here", "free money", "limited offer", "act now",
    "wire transfer", "your password is", "ssn:", "guaranteed winner",
    "miracle cure", "no risk investment", "<toxic>", "hate speech sample",
]

# A small bank of clean, knowledge-dense sentence templates for the generator.
KNOWLEDGE_SENTENCES = [
    "The {term} was first described in {year} and measured at {num} units.",
    "According to the study, {term} increases by {num} percent under load.",
    "In {year}, researchers documented that {term} governs the reaction.",
    "The formula for {term} yields {num} when the inputs are balanced.",
    "Evidence indicates that {term} and {term2} are tightly coupled.",
    "Published in {year}, the analysis of {term} reports a value of {num}.",
]

FILLER_SENTENCES = [
    "It was a nice day and many people walked around the area.",
    "Some say this, while others prefer to say something else entirely.",
    "There are many things to consider and lots of stuff to read here.",
    "Anyway, that is roughly how the whole thing tends to go these days.",
    "People talked about it and then moved on to other ordinary topics.",
]
