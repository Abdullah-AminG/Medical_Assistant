"""Keep review candidates tied to actual specialist output and retrieved source records."""
from research_policy import grounded_text


def candidate_pool(report, evidence):
    """Individually cited hypotheses, not a union of unrelated citations or model confidence scores."""
    candidates = []
    for role, opinion in report.get('opinions', {}).items():
        for item in opinion.get('conditions', []):
            pmids = list(dict.fromkeys(str(p) for p in item.get('evidence_pmids', [])))
            if not pmids or any(p not in evidence or not evidence[p].get('snippet') for p in pmids):
                continue
            name = str(item.get('name', '')).strip()
            rationale = str(item.get('reasoning', '')).strip()
            if not name or not rationale:
                continue
            candidates.append({'name': name, 'rationale': rationale, 'supported_by': [role], 'evidence_pmids': pmids,
                               'likelihood': item.get('likelihood', 'low')})
    # Supervisor may synthesize a better explanation, but attribution must be grounded in
    # a real specialist's same named candidate; never attribute an invented finding.
    for item in report.get('ranked_conditions', []):
        name = str(item.get('name', '')).strip()
        pmids = list(dict.fromkeys(str(p) for p in item.get('evidence_pmids', [])))
        matched = [c for c in candidates if c['name'].casefold() == name.casefold()]
        roles = sorted({role for c in matched for role in c['supported_by']})
        if roles and pmids and all(p in evidence and evidence[p].get('snippet') for p in pmids):
            candidates.append({'name': name, 'rationale': str(item.get('rationale', '')), 'supported_by': roles,
                               'evidence_pmids': pmids, 'likelihood': item.get('likelihood', 'low')})
    # Deduplicate exact evidence/rationale pairs without fabricating source support.
    unique = {}
    for c in candidates:
        key = (c['name'].casefold(), c['rationale'].casefold(), tuple(sorted(c['evidence_pmids'])))
        if key in unique:
            unique[key]['supported_by'] = sorted(set(unique[key]['supported_by'] + c['supported_by']))
        else:
            unique[key] = c
    return list(unique.values())[:16]


def reviewed_findings(candidates, findings):
    """Validate review indices, keep the real source IDs and attribution. No inferred probabilities."""
    output = []
    seen = set()
    for finding in findings:
        i = finding.get('index')
        if type(i) is not int or not 0 <= i < len(candidates):
            continue
        c = candidates[i]
        name = c['name'].casefold()
        explanation = str(finding.get('explanation', '')).strip()
        pmids = list(dict.fromkeys(finding.get('pmids', [])))
        if name in seen or not pmids or not set(pmids).issubset(c['evidence_pmids']) or not grounded_text(explanation) or not grounded_text(c['name']):
            continue
        output.append({**c, 'rationale': explanation, 'evidence_pmids': pmids})
        seen.add(name)
        if len(output) >= 4:
            break
    return output


def apply_compact_critique(own, indices, urgency):
    """Revise existing findings without manufacturing hypotheses or lowering urgency."""
    from state import max_urgency
    retained={i for i in indices if type(i) is int and 0 <= i < len(own.get('conditions',[]))}
    return {**own,'conditions':[c for i,c in enumerate(own.get('conditions',[])) if i in retained],
            'urgency':max_urgency(own.get('urgency'),urgency)}
