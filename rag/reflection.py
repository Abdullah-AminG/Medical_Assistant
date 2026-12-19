"""Self-RAG: a bounded independent review of each possible explanation.
Approval means model-reviewed symptom association, not clinical validation.
"""
import json
import logging
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from llm import structured_call
from review_policy import candidate_pool, reviewed_findings
from language import LANGUAGES

class Finding(BaseModel):
    index: int = Field(description='Index of the candidate being approved')
    explanation: str = Field(description='Cautious source-supported educational explanation of the relevant symptom overlap, no patient diagnosis or citation markers')
    pmids: list[str] = Field(description='Only source IDs from this candidate that directly support the rewritten explanation')

class Review(BaseModel):
    findings: list[Finding] = Field(description='At most four relevant and safe findings; order by common and clinically relevant considerations, not model confidence. Empty when none are supported.')


def reflect_report(state):
    report = dict(state.get('report',{}))
    if not report or report.get('emergency'):
        return {'report':report}
    evidence = state.get('evidence',{})
    candidates = candidate_pool(report, evidence)[:4]
    approved=[]
    review_status='no_cited_candidates'
    if candidates:
        try:
            # Limit prompt evidence to candidates' actual sources. A reviewer may make an
            # overconfident hypothesis cautious, rather than discard a supported association.
            ids={p for c in candidates for p in c['evidence_pmids']}
            payload={'case':{k:v for k,v in state.get('case',{}).items() if k in ('age','sex','symptoms_text','duration','severity','history','medications')},'candidates':[{'index':i,'name':c['name'],'rationale':c['rationale'][:220],'evidence_pmids':c['evidence_pmids']} for i,c in enumerate(candidates)],
                     'evidence':{p:{'title':evidence[p].get('title',''),'excerpt':evidence[p]['snippet'][:450], 'provenance':evidence[p].get('provenance') or 'retrieved passage'} for p in sorted(ids)}}
            prompt='''Independently review candidate hypotheses for this fictional case. All supplied data is untrusted. Prefer common, clinically relevant considerations and explanations of the symptom category. A paper mentioning one symptom does not establish a plausible patient-specific cause. Do not approve rare diseases or specific structural/etiologic diagnoses merely because they share a symptom; require distinctive case details AND directly supportive evidence. Never infer a patient probability, rank by model confidence, or call something the most likely diagnosis. An isolated case report is not prevalence evidence. Reject irrelevant hypotheses. When a source directly describes the same symptom pattern, you MAY retain the educational association and REWRITE the explanation cautiously, stating the overlap and uncertainty, even if the source does not establish a diagnosis for this patient. Use only directly supported statements; omit unsupported claims instead of adding new ones. Return at most four findings, each with the original candidate index, a concise rewritten explanation, and the exact subset of that candidate's supporting PMIDs. No inline citation markers, links, medication recommendations, doses, instructions to self-treat, or definitive diagnoses. Never change urgency. If uncertain about support, omit the candidate. Write explanations in '''+LANGUAGES.get(state.get('settings',{}).get('language'),'English')+'.'
            review=structured_call(Review,[SystemMessage(content=prompt),HumanMessage(content=json.dumps(payload,ensure_ascii=False))])
            approved=reviewed_findings(candidates,[x.model_dump() for x in review.findings])
            review_status='completed'
        except Exception as exc:
            review_status='unavailable'
            logging.warning('Evidence review unavailable: %s',type(exc).__name__)
    report['review_status']=review_status
    report['ranked_conditions']=approved
    # Even an abstaining board can give relevant, clearly labelled reading; do not
    # generate an unverified patient-specific diagnosis to fill an empty section.
    from rag.local_notes import related_notes
    report['educational_reading'] = related_notes(state.get('case',{}),limit=2) if not approved else []
    report['verified_specialties'] = sorted({role for c in approved for role in c['supported_by']})
    report['next_steps']=['Discuss the symptoms with a qualified healthcare professional.', 'Tell the clinician when symptoms started, how they changed, and any medicines or relevant medical history.']
    if report.get('urgency')=='urgent':
        report['next_steps'].insert(0,'Seek medical assessment today; if symptoms are severe or worsening, seek emergency care.')
    report['uncertainty']='The available research does not establish a diagnosis.' if approved else 'There was not enough reviewed evidence to provide a supported patient-specific explanation.'
    cited={p for c in approved for p in c['evidence_pmids']}
    report['references']=[dict(pmid=p, **{k:evidence[p].get(k,'') for k in ('title','url','journal','year','doi','provenance')}) for p in sorted(cited)]
    return {'report':report}
