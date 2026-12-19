"""One shared research step, three independent specialists, one critique round,
then a supervisor report and evidence check. No nested autonomous agents."""
from functools import lru_cache
from copy import deepcopy
import logging
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from state import BoardState, SPECIALTIES, PatientCase, SpecialistOpinion, max_urgency
from agents.common import case_block, evidence_digest, sanitize_opinion, to_evidence_dict
from agents.specialists import INFO, SYSTEM
from agents.specialty_prompts import PROMPTS
from agents.debate import make_debate_node, consensus_node
from agents.supervisor import supervisor_node
from rag.reflection import reflect_report
from rag.local_notes import related_notes
from safety.red_flags import detect_red_flags, overall_level
from llm import structured_call
from activity import emit
from privacy import scrub_query
from report import build_report


def prepare(state):
    raw=state['raw_input']; facts=raw['facts']; query=scrub_query(raw.get('query',''))
    age=str(facts.get('age',''))
    case=PatientCase(age=int(age) if age.isdigit() and 0<=int(age)<=120 else None,
        sex=facts.get('sex','not stated'),symptoms_text=facts.get('symptoms',''),
        symptoms=[facts.get('symptoms','')],duration=facts.get('duration','not stated'),
        severity=facts.get('severity','not stated'),history=facts.get('history','not stated'),
        medications=facts.get('medications','not stated'),summary=facts.get('symptoms',''),
        search_keywords=[query] if query else [])
    # Preserve age units in the case summary for infants.
    if age and not age.isdigit(): case.summary=f'Age as reported: {age}. '+case.summary
    flags=detect_red_flags(case.symptoms_text)
    return {'case':case.model_dump(),'red_flags':flags,'emergency':overall_level(flags)=='emergency'}


def research(state):
    from agents.research import retrieve_shared
    case=state['case']; query=' '.join(case.get('search_keywords',[]))
    items={}; warnings=[]
    if query:
        try:
            result=retrieve_shared(query,True,3)
            items=to_evidence_dict(result.get('items',[]));warnings=list(result.get('warnings',[]))
        except Exception as exc:
            logging.warning('Research incomplete: %s',type(exc).__name__)
            warnings=['Research unavailable; using relevant labelled local notes if available.']
    for note in related_notes(case,limit=3):
        p=note['pmid']
        if p not in items:
            items[p]={'pmid':p,'title':note['title'],'url':note['url'],'journal':note.get('journal',''),
                      'year':note.get('year',''),'doi':note.get('doi',''),'snippet':note['abstract'],
                      'distance':1.0,'provenance':'group-curated note'}
            emit('Added related group-curated note: PMID '+p)
    return {'evidence':items,'warnings':warnings}


def specialist(role):
    def node(state):
        info=INFO[role]; case=PatientCase(**state['case']); evidence=state.get('evidence',{})
        try:
            opinion=structured_call(SpecialistOpinion,[SystemMessage(content=SYSTEM.format(title=info['title'],focus=info['focus'])+'\nConfidence is model confidence, not a clinical probability.'),HumanMessage(content=case_block(case,state.get('red_flags',[]))+'\nEvidence excerpts:\n'+evidence_digest(evidence))])
            clean,_=sanitize_opinion(opinion,evidence)
            clean['specialty']=role
            return {'opinions':{role:clean},'agent_runs':{role:'structured_specialist'}}
        except Exception as exc:
            logging.warning('%s specialist unavailable: %s',role,type(exc).__name__)
            return {'agent_runs':{role:'unavailable'},'warnings':[role+' specialist unavailable.']}
    return node


def begin_critique(state):
    return {'round':1, 'initial_opinions':deepcopy(state.get('opinions',{}))}


def after_review(state):
    result=reflect_report(state)
    report=result['report']
    # No unreviewed hypotheses or unsupported citations are displayed as findings.
    # Keep actual participation and the verified portion of consensus distinct.
    report['critique_count']=len(state.get('critiques',[]))
    if not report.get('emergency') and (report.get('review_status')=='unavailable' or report['critique_count']<3):
        report['urgency']=max_urgency(report.get('urgency'),'soon')
    report['agreement_status']='completed' if len(state.get('opinions',{}))==3 and len(state.get('critiques',[]))==3 else 'incomplete'
    report['board_complete'] = (report['agreement_status']=='completed' and bool(report.get('supervisor_llm_used')) and report.get('review_status') in ('completed','no_cited_candidates'))
    report['case']['age_display']=state['raw_input']['facts'].get('age','not stated')
    return {'report':report}


def emergency_report(state):
    return {'report':build_report(state)}

@lru_cache(maxsize=1)
def board_graph():
    g=StateGraph(BoardState)
    g.add_node('prepare',prepare);g.add_node('research',research)
    g.add_node('emergency_report',emergency_report)
    g.add_node('begin_critique',begin_critique);g.add_node('consensus',consensus_node)
    g.add_node('supervisor',supervisor_node);g.add_node('review',after_review)
    g.add_edge(START,'prepare')
    g.add_conditional_edges('prepare',lambda s:'emergency' if s['emergency'] else 'research',{'emergency':'emergency_report','research':'research'})
    g.add_edge('emergency_report',END)
    for role in SPECIALTIES:
        g.add_node(role,specialist(role));g.add_node('critique_'+role,make_debate_node(role))
    roles=list(SPECIALTIES)
    g.add_edge('research',roles[0])
    for a,b in zip(roles,roles[1:]): g.add_edge(a,b)
    g.add_edge(roles[-1],'begin_critique')
    g.add_edge('begin_critique','critique_'+roles[0])
    for a,b in zip(roles,roles[1:]): g.add_edge('critique_'+a,'critique_'+b)
    g.add_edge('critique_'+roles[-1],'consensus')
    g.add_edge('consensus','supervisor');g.add_edge('supervisor','review');g.add_edge('review',END)
    return g.compile()


def assess(facts,query,lang):
    initial={'raw_input':{'facts':facts,'query':query},'settings':{'language':lang,'max_rounds':1},
             'opinions':{},'agreements':{},'evidence':{},'warnings':[], 'agent_runs':{},'critiques':[], 'round':0}
    final=None
    for mode,payload in board_graph().stream(initial,stream_mode=['updates','values']):
        if mode=='values': final=payload
        else:
            for name,update in payload.items():
                if not isinstance(update,dict): continue
                if name in SPECIALTIES and update.get('agent_runs',{}).get(name)=='unavailable':
                    emit(name.title()+' specialist unavailable')
                elif name.startswith('critique_'):
                    emit(name.replace('_',' ').title()+(': completed' if update.get('critiques') else ': unavailable or skipped'))
                elif name=='supervisor':
                    emit('Supervisor: '+('completed' if update.get('report',{}).get('supervisor_llm_used') else 'fallback merge'))
                elif name=='review':
                    emit('Evidence review: '+update.get('report',{}).get('review_status','not performed'))
                else: emit('Completed: '+name.replace('_',' ').title())
    if not final or not final.get('report'): raise RuntimeError('No board report')
    return final
