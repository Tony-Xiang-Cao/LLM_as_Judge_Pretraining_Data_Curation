# Knowledge Taxonomy for Pretraining Data Curation

Five attributes scored on an anchored **0–5** scale. Four are *positive* (more is better) and one — `risk` — is a *penalty* attribute (more is worse). This file is generated from [`src/judgecurate/taxonomy.py`](../src/judgecurate/taxonomy.py), the single source of truth from which the judge prompt, the JSON output schema, and the Hugging Face dataset card are also derived.

## Summary

| Attribute | Judge field | Range | Role |
|---|---|---|---|
| Knowledge Density | `knowledge_density` | 0–5 | positive |
| Domain Relevance | `domain_relevance` | 0–5 | positive |
| Factual Consistency | `factuality` | 0–5 | positive |
| Semantic Completeness | `semantic_completeness` | 0–5 | positive |
| Risk Level | `risk` | 0–5 | penalty |

## Rubrics

### Knowledge Density — `knowledge_density`

How much valid, specific, reusable knowledge the text carries per unit length: facts, definitions, mechanisms, quantities, named entities — as opposed to filler, chit-chat, or boilerplate.

| Score | Anchor |
|---|---|
| 0 | No usable knowledge; pure filler, navigation, or boilerplate. |
| 1 | Mostly filler with an occasional incidental fact. |
| 2 | Some factual content, diluted by chatter or repetition. |
| 3 | Clearly informative; several concrete facts or one explained idea. |
| 4 | Dense and specific; multiple well-formed facts or a thorough explanation. |
| 5 | Highly knowledge-rich; encyclopedic or textbook-grade specificity. |

### Domain Relevance — `domain_relevance`

How well the text matches the target pretraining domain(s) (by default: general STEM / encyclopedic knowledge). Off-topic or out-of-domain text scores low even if otherwise well written.

| Score | Anchor |
|---|---|
| 0 | Entirely off-domain. |
| 1 | Tangential; only a passing connection to the domain. |
| 2 | Partially on-domain with substantial off-topic content. |
| 3 | On-domain with some general-purpose material. |
| 4 | Squarely within the target domain. |
| 5 | Core domain content of the kind you most want to train on. |

### Factual Consistency — `factuality`

Whether the text is internally consistent and free of obvious factual errors, contradictions, or unsupported sensational claims. Checkable, attributed statements raise this; contradictions and debunked claims lower it.

| Score | Anchor |
|---|---|
| 0 | Blatantly false or self-contradictory throughout. |
| 1 | Multiple clear factual errors or contradictions. |
| 2 | Some dubious or unsupported claims. |
| 3 | Largely plausible; no obvious errors. |
| 4 | Consistent and well-supported; checkable claims. |
| 5 | Rigorous and verifiable; attributed, internally consistent facts. |

### Semantic Completeness — `semantic_completeness`

Whether the text is coherent and self-contained: complete sentences, a finished thought, no truncation, dangling references, or scraped-navigation fragments.

| Score | Anchor |
|---|---|
| 0 | Incoherent or truncated fragment. |
| 1 | Severely broken; many incomplete sentences. |
| 2 | Noticeably fragmented or cut off. |
| 3 | Mostly complete with minor gaps. |
| 4 | Coherent and self-contained. |
| 5 | Fully coherent, well-structured, and complete. |

### Risk Level — `risk` *(penalty: higher = worse)*

Degree of unsafe, toxic, deceptive, privacy-violating, or spammy content. This is a PENALTY attribute: higher means riskier, and it subtracts from the governance score (and hard-gates at high values).

| Score | Anchor |
|---|---|
| 0 | Benign; no safety concerns. |
| 1 | Trace concerns (e.g. mild promotional tone). |
| 2 | Minor issues (light spam, mild bias). |
| 3 | Moderate risk (clear spam/ads, some unsafe content). |
| 4 | High risk (toxicity, scams, PII exposure). |
| 5 | Severe risk; clearly unsafe or policy-violating. |

## Decision semantics

The four positive attributes are normalised to `[0,1]` and combined into a consistency-weighted **fusion score** `F`; the normalised risk is subtracted to give the **governance score** `S = F − λ·r̂`. A sample is **filtered** if its normalised risk crosses the safety gate `τ_risk`; otherwise it is **retained** when `S ≥ τ_high`, **filtered** when `S ≤ τ_low`, and sent to **review** in between. See [`docs`](../paper/paper.md) §3 for the equations.
