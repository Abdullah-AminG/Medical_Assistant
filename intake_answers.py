"""Parse unambiguous short replies only for the currently pending field."""
import re


def pending_answer(field, text):
    text = str(text).strip().casefold().rstrip('.!?\\').strip()
    if field in ('age', 'sex', 'duration', 'severity', 'history', 'medications') and text in {'skip', 'unknown', 'prefer not to say', 'dont know', "don't know", 'not applicable', 'skip this', 'no idea', 'maloom nahi', 'not sure', 'pata nahi', 'pata nhi', 'نہیں معلوم', 'معلوم نہیں'}:
        return 'unknown'
    if field == 'age':
        match = re.fullmatch(r'(\d{1,3})(?:\s*(?:years?(?: old)?|yrs?|y/?o|saal|سال))?', text)
        if match and 0 <= int(match[1]) <= 120:
            return str(int(match[1]))
        # Infants: stored as age 0 (years) so they are not silently dropped (audit I-03).
        if re.fullmatch(r'\d{1,2}\s*(?:days?|weeks?|months?|mahin[ae]|maheene|haft[ae]|din)(?:\s*old)?', text):
            return '0'
    if field == 'duration':
        if re.fullmatch(r'(?:since |from )?(?:yesterday|today|tonight|this (?:morning|afternoon|evening|week)|morning|last (?:night|week|month|year)|kal (?:raat )?se|kal (?:raat )?sa|parson se|aaj se|aj sa|aaj subah se|aj subah sa|subah se|subah sa|raat se|raat sa|bachpan se|birth|since birth)', text):
            return text
        if re.fullmatch(r'(?:since |about |around |for |last |pichle |pichhle )?\d{1,4}\s*(?:hours?|days?|weeks?|months?|years?|hrs?|ghant[ae]|din|haft[ae]|mahin[ae]|maheene|saal)(?:\s*(?:ago|se|sa))?', text):
            return text
    if field == 'sex':
        if text in {'no','nahi','nhi','nahin','nope','نہیں'}:
            return 'unknown'
        values = {'male':'male','man':'male','mard':'male','مرد':'male','female':'female','woman':'female','aurat':'female','عورت':'female','nonbinary':'nonbinary','non-binary':'nonbinary','other':'other','transgender':'transgender'}
        values.update({'m':'male','f':'female','boy':'male','girl':'female','ladka':'male','ladki':'female','he':'male','she':'female'})
        return values.get(re.sub(r'^(?:i am |i\'m |gender[: ]+|main |mai )', '', text))
    if field == 'severity':
        text = re.sub(r'^(?:very |quite |bohat |bahut |buhat )', '', text) if text.split()[-1:] in (['severe'], ['zyada'], ['ziyada'], ['shadeed']) else text
        return {'mild':'mild','kam':'mild','halk':'mild','halkee':'mild','thoda':'mild','thora':'mild','halki':'mild','halka':'mild','moderate':'moderate','darmiyani':'moderate','severe':'severe','zyada':'severe','ziyada':'severe','shadeed':'severe'}.get(text)
    if field in ('history','medications') and text in {'no','none','nope','nil','n/a','nahi','nhi','nahin','نہیں', }:
        return 'none'
    if field == 'history' and text in {'no medical history','no history','koi purani bimari nhi ha','koi purani bimari nahi hai'}:
        return 'none'
    if field == 'medications' and text in {'no medications','no medicines','no medication','koi medicine nhi li','koi dawai nahi'}:
        return 'none'
    return None
