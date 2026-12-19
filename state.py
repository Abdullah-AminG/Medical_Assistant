"""Shared schemas, constants and the LangGraph state."""
import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

URGENCY_LEVELS = ["routine", "soon", "urgent", "emergency"]
Urgency = Literal["routine", "soon", "urgent", "emergency"]
SPECIALTIES = ["cardiology", "neurology", "general"]
SPECIALTY_LABELS = {"cardiology": "Cardiology", "neurology": "Neurology", "general": "General Physician"}

DISCLAIMER = (
    "Educational decision-support prototype only. This is NOT a diagnosis and does not replace a "
    "qualified healthcare professional. If you think this could be an emergency, do not wait for this "
    "tool - seek urgent medical care."
)


def max_urgency(*levels):
    valid = [lv for lv in levels if lv in URGENCY_LEVELS]
    return max(valid, key=URGENCY_LEVELS.index) if valid else "routine"


# ---- LLM output schemas ------------------------------------------------------
class IntakeOutput(BaseModel):
    summary: str = Field(description="2-3 sentence neutral clinical summary of the complaint")
    symptoms: list[str] = Field(description="Individual symptoms, short phrases")
    search_keywords: list[str] = Field(
        description="2-4 short medical search terms for PubMed (e.g. 'chest pain'). "
                    "No names, ages or other personal details.")


class Condition(BaseModel):
    name: str
    likelihood: Literal["low", "moderate", "high"]
    reasoning: str = Field(description="1-3 sentences")
    evidence_pmids: list[str] = Field(
        default_factory=list,
        description="PMIDs from the provided evidence that support this. Empty if none.")


class SpecialistOpinion(BaseModel):
    conditions: list[Condition] = Field(description="At most two relevant educational possibilities")
    urgency: Urgency
    confidence: float = Field(description="0 to 1: confidence in this overall assessment")
    uncertainty: str = Field(description="What is unknown or could change the assessment")


class CompactCritique(BaseModel):
    agrees_with_group: bool
    critique: str = Field(description="At most 35 words")
    keep_indices: list[int] = Field(description="Zero-based indices of own supported findings to retain; empty retracts all")
    urgency: Urgency


class DebateResponse(BaseModel):
    agrees_with_group: bool = Field(
        description="True if, after reading the others, there is no important disagreement left")
    critique: str = Field(description="Short critique (max 35 words)")
    revised_opinion: SpecialistOpinion


class RankedCondition(BaseModel):
    name: str
    likelihood: Literal["low", "moderate", "high"]
    rationale: str
    supported_by: list[str] = Field(default_factory=list, description="Specialties that raised it")
    evidence_pmids: list[str] = Field(default_factory=list)


class SupervisorSummary(BaseModel):
    ranked_conditions: list[RankedCondition] = Field(description="At most three relevant educational possibilities")
    agreement: str
    disagreement: str
    uncertainty: str
    urgency: Urgency
    urgency_rationale: str
    next_steps: list[str] = Field(description="Two non-prescriptive next steps")


class PatientCase(BaseModel):
    age: int | None = None
    sex: str = "not stated"
    symptoms_text: str = ""
    symptoms: list[str] = Field(default_factory=list)
    duration: str = "not stated"
    severity: str = "not stated"
    history: str = "none stated"
    medications: str = "none stated"
    summary: str = ""
    search_keywords: list[str] = Field(default_factory=list)


# ---- Graph state -------------------------------------------------------------
def merge_dict(old, new):
    return {**(old or {}), **(new or {})}


def merge_evidence(old, new):
    """Keep one entry per PMID - the one with the smallest distance."""
    out = dict(old or {})
    for pmid, item in (new or {}).items():
        if pmid not in out or item.get("distance", 9) < out[pmid].get("distance", 9):
            out[pmid] = item
    return out


class BoardState(TypedDict, total=False):
    raw_input: dict
    settings: dict
    red_flags: list
    emergency: bool
    case: dict
    opinions: Annotated[dict, merge_dict]
    agreements: Annotated[dict, merge_dict]
    critiques: Annotated[list, operator.add]
    evidence: Annotated[dict, merge_evidence]
    warnings: Annotated[list, operator.add]
    agent_runs: Annotated[dict, merge_dict]   # specialty -> how it really executed (deep_agent / structured_fallback / unavailable)
    round: int
    initial_opinions: dict
    consensus: bool
    retrieval_attempts: list
    report: dict
