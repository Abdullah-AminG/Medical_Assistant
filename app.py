"""Minimal conversational UI. Technical configuration stays in the backend."""
import logging
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
from activity import capture
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
from uuid import uuid4
import config
import streamlit as st
from checkpoint import delete_chat_data
from chat_history import ChatHistory, date_group, placeholder
from conversation import messages_for, send_message, conversation_graph
from language import tr, detect_language

st.set_page_config(page_title='Medical Assistant', page_icon='✚', layout='wide')
history = ChatHistory()
st.markdown('''<style>
.block-container {max-width: 900px; padding-top: 2.2rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
[data-testid="stSidebar"] button {text-align:left; border-radius:9px; min-height:2.45rem;}
[data-testid="stSidebar"] button p {font-weight:500; font-size:.9rem;}
[data-testid="stChatMessage"] {padding: .9rem .65rem; border-radius: 16px; margin: .35rem 0;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background:rgba(127,127,127,.075);}
[data-testid="stChatMessage"] p {line-height:1.65;}
[data-testid="stChatInput"] {border-radius: 22px;}
[data-testid="stChatInput"] textarea {padding: .7rem;}
.brand {font-size:1.12rem; font-weight:650; letter-spacing:-.025em; padding:.3rem 0 1rem;}
.welcome {text-align:center; padding: 10vh 0 1.5rem;}
.welcome .mark {display:inline-flex; align-items:center; justify-content:center; background:#e0f2eb; color:#16745f; width:64px; height:64px; border-radius:20px; font-size:30px;}
.welcome h1 {font-size:2.15rem; font-weight:650; letter-spacing:-.045em; margin:16px 0 8px;}
.welcome p {opacity:.75; font-size:1rem; max-width:520px; margin:auto; line-height:1.65;}
.welcome .eyebrow {font-size:.72rem; text-transform:uppercase; letter-spacing:.13em; margin-top:20px; color:#72877e;}
@media(max-width:640px) {.block-container {padding:1.4rem .9rem 1rem;} .welcome {padding:5vh 0 1rem;} .welcome h1 {font-size:1.7rem;}}
</style>''',unsafe_allow_html=True)


def select(thread=None):
    st.session_state.thread_id=thread or str(uuid4())


def render_report(r):
    from conversation import localized
    from turn_policy import recall_text
    from research_policy import clean_reference
    lang=r.get('language','en')
    if r.get('emergency'):
        st.error(tr(lang,'emergency'))
        from followup import ACTIONS
        st.write(ACTIONS[lang]['emergency'])
        return
    st.markdown('**'+localized(lang,'Patient information','Patient ki maloomat','مریض کی معلومات')+'**')
    case=r.get('case',{})
    facts={**case,'age':case.get('age_display') or case.get('age'),'symptoms':case.get('symptoms_text')}
    st.markdown(recall_text(facts,[],lang))
    level=r.get('urgency','soon')
    care={'routine':localized(lang,'Arrange a routine assessment if symptoms persist or concern you.','Agar symptoms rahen ya fikr ho to doctor se checkup karwaein.','علامات برقرار رہیں تو ڈاکٹر سے رجوع کریں۔'), 'soon':localized(lang,'Arrange professional assessment soon.','Doctor se jald checkup karwaein.','جلد طبی معائنہ کروائیں۔'), 'urgent':tr(lang,'urgent')}
    st.info(care.get(level,care['soon']))
    if r.get('ranked_conditions'):
        st.markdown('**'+localized(lang,'Evidence-reviewed possible explanations','Evidence-reviewed mumkin wazahat','شواہد کی بنیاد پر ممکنہ وضاحتیں')+'**')
        st.caption(localized(lang,'Symptom associations, not confirmed causes or probabilities.','Symptoms ka talluq, confirmed wajah ya probability nahi.','علامات کا تعلق، تصدیق شدہ وجہ نہیں۔'))
        for c in r['ranked_conditions']:
            st.write(c['name']+' — '+c['rationale'])
            links=[f'[PMID {p}](https://pubmed.ncbi.nlm.nih.gov/{p}/)' for p in c.get('evidence_pmids',[]) if str(p).isdigit()]
            if links: st.markdown(' · '.join(links))
    else:
        st.info(localized(lang,'The board could not verify a patient-specific explanation. Related educational reading is shown below when available.','Board patient ki specific wajah verify nahi kar saka. Neeche related medical reading dekh sakte hain.','بورڈ مخصوص وجہ کی تصدیق نہیں کر سکا۔ متعلقہ مطالعہ نیچے دیکھیں۔'))
        if r.get('general_background'):
            st.markdown('**'+localized(lang,'General medical background (not verified research)','Aam medical maloomat (verified research nahi)','عمومی طبی معلومات (تصدیق شدہ تحقیق نہیں)')+'**')
            st.write(r['general_background'])
        for note in r.get('educational_reading',[]):
            st.write(note['abstract'].replace('Curated educational note (paraphrase, not the full abstract): ','',1))
            st.markdown(f"[PMID {note['pmid']}]({note['url']}) — group-curated note, not a patient diagnosis")
    st.markdown('**'+tr(lang,'steps')+'**')
    if level=='urgent':
        from followup import ACTIONS
        st.write(ACTIONS[lang]['urgent'])
    else:
        st.write(localized(lang,'Discuss the symptoms with a qualified clinician. Bring notes about onset, changes, medical history and medicines.','Doctor ko symptoms, shuru hone ka waqt, tabdeeli, purani bimari aur dawai batayein.','ڈاکٹر کو علامات، آغاز، تبدیلی، طبی تاریخ اور ادویات بتائیں۔'))
    with st.expander('Specialist board & evidence review'):
        roles={'cardiology':'Cardiology','neurology':'Neurology','general':'General Physician'}
        for role,label in roles.items():
            mode=r.get('agent_runs',{}).get(role,'unavailable')
            st.write(label+': '+('Completed' if mode!='unavailable' else 'Unavailable'))
            matches=[c for c in r.get('ranked_conditions',[]) if role in c.get('supported_by',[])]
            for item in matches: st.write('• '+item['name']+' — '+item['rationale'])
            if mode!='unavailable' and not matches: st.caption('No independently attributable evidence-reviewed finding displayed.')
        st.caption(f"Critique responses returned: {r.get('critique_count',0)}/3. Supervisor: {'completed' if r.get('supervisor_llm_used') else 'fallback merge'}. Agreement: {'three agreement flags returned' if r.get('consensus') else 'not established'}.")
        for role,label in roles.items():
            op=r.get('opinions',{}).get(role)
            if op:
                st.caption(f"{label}: model confidence {op.get('confidence',0):.2f} (not a clinical probability).")
        status=r.get('review_status')
        if status:
            st.caption('Evidence review: '+{'completed':'completed', 'unavailable':'service unavailable', 'no_cited_candidates':'no cited candidate to review'}.get(status,status))
        st.caption('Only evidence-reviewed explanations are displayed; raw specialist hypotheses are not diagnoses.')
        if r.get('warnings'):
            st.caption('Some board steps reported limitations; see agent activity. Missing results are not counted as successful.')
        st.write(localized(lang,'The available information cannot establish a diagnosis.','Available maloomat se diagnosis confirm nahi hota.','دستیاب معلومات سے تشخیص کی تصدیق نہیں ہوتی۔'))
    refs = [clean_reference(ref) for ref in r.get('references', [])]
    refs = [ref for ref in refs if ref]
    if refs:
        with st.expander(tr(lang,'sources')):
            for ref in refs:
                st.text(ref['title'])
                st.markdown(f"[PMID {ref['pmid']}]({ref['url']})")
                st.caption(ref['provenance'])
    st.caption(localized(lang,'Decision support only — not a confirmed diagnosis.','Yeh decision support hai, confirmed diagnosis nahi.','یہ فیصلہ سازی میں معاونت ہے، حتمی تشخیص نہیں۔'))


if 'thread_id' not in st.session_state:
    select()
with st.sidebar:
    st.markdown('<div class="brand">✚ &nbsp; Medical Assistant</div>',unsafe_allow_html=True)
    st.button('＋ New chat',use_container_width=True,on_click=select, type='primary')
    st.divider()
    st.caption('Your conversations')
    st.caption('Use a new chat for each fictional patient.')
    st.caption('You can reply with “unknown” or “skip” to optional intake questions.')
    search = st.text_input('Search conversations', placeholder='Search chats…', label_visibility='collapsed')
    try:
        # Recover older generated-ID titles from available local conversation messages.
        for thread_id, title, _ in history.list():
            if placeholder(title) and title != 'New chat':
                try:
                    history.recover_title(thread_id, [m.content for m in messages_for(thread_id) if m.type == 'human'])
                except Exception:
                    logging.exception('Legacy title recovery failed')
        group = None
        for thread_id,title,stamp in history.list(search):
            category = date_group(stamp)
            if category != group:
                st.caption(category)
                group = category
            label = 'New chat' if placeholder(title) else title
            st.button(label,key='chat_'+thread_id,use_container_width=True,on_click=select,args=(thread_id,),type='primary' if thread_id==st.session_state.thread_id else 'secondary')
        active = next((row for row in history.list() if row[0]==st.session_state.thread_id),None)
        if active:
            with st.expander('Manage current chat'):
                title = st.text_input('Rename chat',value='New chat' if placeholder(active[1]) else active[1],key='rename_'+active[0],max_chars=64)
                if st.button('Save title',key='save_'+active[0],use_container_width=True):
                    if title.strip():
                        history.rename(active[0],title)
                        st.rerun()
                    else: st.warning('Enter a chat title.')
                if st.checkbox('Confirm local chat deletion',key='confirm_'+active[0]):
                    if st.button('Delete chat',key='delete_'+active[0],use_container_width=True):
                        try:
                            # Delete checkpoint contents, not just the visible title.
                            delete_chat_data(active[0])
                            history.remove(active[0])
                            select()
                            st.rerun()
                        except Exception:
                            logging.exception('Chat deletion failed')
                            st.error('Could not delete the local chat. Please retry.')
                st.caption('Deletion affects local chat history, not external evaluation traces.')
    except Exception:
        logging.exception('Chat list unavailable')
        st.caption('Saved conversations are unavailable.')
    st.divider()
    st.caption('Privacy & safety')
    consent=st.checkbox('I will use fictional patient information only.',key='synthetic_consent')

thread=st.session_state.thread_id
try:
    messages=messages_for(thread)
except Exception:
    logging.exception('History unavailable')
    st.error('Conversation could not be loaded. Start a new chat.')
    st.stop()
st.markdown('<div class="brand">Medical Assistant</div>',unsafe_allow_html=True)
if not messages:
    st.markdown('<div class="welcome"><div class="mark">✚</div><h1>How can I help you?</h1><p>Describe a fictional patient’s symptoms. I’ll ask relevant questions and help explain the available research.</p><div class="eyebrow">Start a conversation</div></div>',unsafe_allow_html=True)
    cols=st.columns(2)
    examples=['Headache and nausea','Fever and fatigue','What is a medical assessment?','Cough and sore throat']
    example=None
    for i,v in enumerate(examples):
        if cols[i%2].button(v,use_container_width=True,disabled=not consent,key=f'example_{i}'):
            example=v
    if not consent:
        st.info('To begin, confirm fictional patient use in the sidebar.')
else:
    example=None
    for m in messages:
        with st.chat_message('user' if m.type=='human' else 'assistant', avatar=':material/person:' if m.type=='human' else ':material/health_and_safety:'):
            st.write(m.content)
            if m.additional_kwargs.get('assessment'):
                render_report(m.additional_kwargs['assessment'])
if st.session_state.get('activity_'+thread):
    with st.expander('Last response — agent activity'):
        for line in st.session_state['activity_'+thread]:
            st.write(line)
st.caption('Educational use only. Not a diagnosis. For emergencies, seek immediate professional care.')
message=st.chat_input('Message Medical Assistant…',disabled=not consent) or example
if message and message.strip():
    message=message.strip()[:4000]
    from privacy import find_identifiers, privacy_message
    if find_identifiers(message):
        # Do not display or persist identifying input. Safety remains independent.
        result = send_message(thread, message)
        st.warning(result["messages"][-1].content)
        st.stop()
    with st.chat_message('user', avatar=':material/person:'):
        st.write(message)
    with st.chat_message('assistant', avatar=':material/health_and_safety:'):
        try:
            events = Queue()
            def work():
                with capture(events.put):
                    return send_message(thread, message)
            lines = []
            with st.status('Processing your message…', expanded=True) as status:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(work)
                    while not future.done() or not events.empty():
                        try:
                            event = events.get(timeout=.1)
                        except Empty:
                            continue
                        lines.append(event)
                        st.write(event)
                    result = future.result()
                status.update(label='Response ready', state='complete', expanded=False)
            if result.get('private_input_rejected'):
                st.warning(result['messages'][-1].content)
            else:
                history.record(thread,message)
                st.session_state['activity_'+thread] = lines
                st.rerun()
        except Exception:
            logging.exception('Chat failed')
            st.error('The assistant could not respond. Please try again or seek professional care if concerned.')
