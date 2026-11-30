import json, hashlib
from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import requests

st.set_page_config(page_title='Credit Risk Research Lab', page_icon='📊', layout='wide')
RESULTS_DIR = Path(r'C:\Users\akank\OneDrive\Documents\credit_risk_backend\research result')
FALLBACK_DIR = Path(__file__).parent / 'research result'
API = 'http://127.0.0.1:8000'
METRICS = {'accuracy':'Accuracy','precision':'Precision','recall':'Recall','f1':'F1-score','roc_auc':'ROC-AUC','brier_score':'Brier score'}

st.markdown('''<style>
.stApp { background-color: #EEF2EF; color: #34423A; }
[data-testid="stSidebar"] { background-color: #E4EAE5; border-right: 1px solid #D3DDD5; }
.block-container { padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1500px; }
h1, h2, h3, h4 { color: #28352F !important; }
p, li, label { color: #45534B; }
div[data-testid="stMetric"] { background-color: #FAFBF9; border: 1px solid #DCE4DE; padding: 14px 16px; border-radius: 12px; box-shadow: 0 1px 3px rgba(44,60,50,0.04); }
div[data-testid="stMetricLabel"] { color: #6B7A70 !important; }
div[data-testid="stMetricValue"] { color: #35463D !important; }
</style>''', unsafe_allow_html=True)

def results_folder():
    return RESULTS_DIR if RESULTS_DIR.exists() else (FALLBACK_DIR if FALLBACK_DIR.exists() else None)

def load_results(folder):
    out=[]
    if not folder: return out
    for p in sorted(folder.glob('*.txt'))+sorted(folder.glob('*.json')):
        try:
            data=json.loads(p.read_text(encoding='utf-8-sig'))
            if isinstance(data,dict) and isinstance(data.get('results'),dict): out.append({'file':p.name,'data':data})
        except Exception: pass
    return out

def dataset_name(data, filename):
    s=(str(data.get('dataset',filename))+' '+filename).lower()
    if 'german' in s: return 'German Credit'
    if 'give_me_some_credit' in s or 'give me some credit' in s or 'give_me_credit' in s: return 'Give Me Some Credit'
    if 'loantap' in s or 'loan_tap' in s or 'loan tap' in s: return 'LoanTap'
    if 'australian' in s and 'default of credit card' not in s: return 'Australian Credit Approval'
    if 'taiwan' in s or 'default of credit card' in s or 'credit_card' in filename.lower(): return 'Taiwan Default of Credit Card Clients'
    return str(data.get('dataset',filename)).replace('.csv','')

def deduplicate(items):
    result=[]; seen=set()
    for it in items:
        sig=[]
        for model,vals in sorted(it['data'].get('results',{}).items()):
            sig.append((model,tuple(round(float(vals.get(k,0) or 0),8) for k in METRICS)))
        h=hashlib.sha256(repr(sig).encode()).hexdigest()
        if h not in seen: seen.add(h); result.append(it)
    return result

def metric_table(data):
    rows=[]
    for model,vals in data.get('results',{}).items():
        row={'Model':model}
        for k,label in METRICS.items():
            v=vals.get(k); row[label]=v if isinstance(v,(int,float)) else None
        rows.append(row)
    return pd.DataFrame(rows)

def dataset_picker(title='Select experiment'):
    labels=[f"{dataset_name(x['data'],x['file'])} — {x['file']}" for x in exps]
    choice=st.selectbox(title,labels)
    return exps[labels.index(choice)]

folder=results_folder(); raw=load_results(folder); exps=deduplicate(raw)
nav=st.sidebar.radio('Navigation',['Overview','Dataset Explorer','Model Comparison','Fairness Analysis','Calibration','Explanation Stability','Research Insights','Prediction Lab'])
st.sidebar.title('📊 Credit Risk Lab'); st.sidebar.caption('Research dashboard · model evaluation')
st.sidebar.divider(); st.sidebar.caption(f'Results directory: {"Found" if folder else "Not found"}'); st.sidebar.caption(f'Files: {len(raw)} · Unique result sets: {len(exps)}')
st.title('Credit Risk Research Lab'); st.caption('Accuracy · Fairness · Calibration · Explanation Stability')
if raw: st.success(f'Loaded {len(raw)} result file(s) representing {len(exps)} unique experiment set(s).')
else: st.warning('No result files loaded. Check the configured folder and JSON structure.')

if nav=='Overview':
    st.header('Research Overview')
    a,b,c,d=st.columns(4); a.metric('Result files',len(raw)); b.metric('Unique result sets',len(exps)); c.metric('Datasets detected',len(set(dataset_name(x['data'],x['file']) for x in exps))); d.metric('Models per experiment',max((len(x['data'].get('results',{})) for x in exps),default=0))
    st.subheader('Evaluation dimensions'); cc=st.columns(4)
    cc[0].markdown('**Performance**\n\nAccuracy, precision, recall, F1 and ROC-AUC'); cc[1].markdown('**Fairness**\n\nGroup metrics and disparities'); cc[2].markdown('**Calibration**\n\nProbability quality and Brier score'); cc[3].markdown('**Explanation stability**\n\nTop-feature consistency')
    st.subheader('Saved experiments')
    if exps:
        st.dataframe(pd.DataFrame([{'Dataset':dataset_name(x['data'],x['file']),'File':x['file'],'Test rows':x['data'].get('test_rows','—'),'Models':len(x['data'].get('results',{}))} for x in exps]),use_container_width=True,hide_index=True)
    st.info('Saved files represent 4 unique experiments; one credit-card result duplicates Taiwan. The separate Australian Credit Approval experiment is still missing.')
elif nav=='Dataset Explorer':
    st.header('Dataset Explorer')
    if exps:
        x=dataset_picker(); data=x['data']; left,right,third=st.columns(3); left.metric('Dataset',dataset_name(data,x['file'])); right.metric('Test rows',data.get('test_rows','—')); third.metric('Models',len(data.get('results',{})))
        st.write('**File:**',x['file']); st.subheader('Saved metadata'); st.json({k:v for k,v in data.items() if k!='results'}); st.subheader('Model metrics'); st.dataframe(metric_table(data),use_container_width=True,hide_index=True)
    else: st.info('No saved experiments to explore.')
elif nav=='Model Comparison':
    st.header('Model Comparison')
    if exps:
        x=dataset_picker('Dataset'); df=metric_table(x['data']); st.subheader(dataset_name(x['data'],x['file'])); st.dataframe(df,use_container_width=True,hide_index=True)
        m=st.selectbox('Metric chart',list(METRICS.values())); chart=df[['Model',m]].dropna().set_index('Model')
        if not chart.empty: st.bar_chart(chart)
        st.subheader('Accuracy and F1 comparison'); pair=df[['Model','Accuracy','F1-score']].dropna(how='all').set_index('Model');
        if not pair.empty: st.bar_chart(pair)
    else: st.info('No experiment metrics found.')
elif nav=='Fairness Analysis':
    st.header('Fairness Analysis')
    if exps:
        x=dataset_picker('Dataset'); data=x['data']; st.subheader(dataset_name(data,x['file']))
        fairness=data.get('fairness') or data.get('fairness_metrics')
        if fairness is None:
            fairness={m:v.get('fairness') for m,v in data.get('results',{}).items() if v.get('fairness') is not None}
        if fairness: st.json(fairness)
        else: st.warning('Fairness details were not found in this result file.')
        st.caption('Interpret disparities with group sizes and class balance. Small groups can make fairness estimates unstable.')
    else: st.info('No results available.')
elif nav=='Calibration':
    st.header('Calibration')
    if exps:
        x=dataset_picker('Dataset'); df=metric_table(x['data']); st.subheader(dataset_name(x['data'],x['file']))
        if not df.empty:
            brier=df[['Model','Brier score']].dropna()
            if not brier.empty: st.subheader('Brier scores (lower is better)'); st.bar_chart(brier.set_index('Model')); st.dataframe(brier,use_container_width=True,hide_index=True)
        curve={m:v.get('calibration_curve') for m,v in x['data'].get('results',{}).items() if v.get('calibration_curve') is not None}
        if curve: st.subheader('Saved calibration-curve data'); st.json(curve)
        else: st.info('No calibration curve points saved; showing Brier score only.')
    else: st.info('No results available.')
elif nav=='Explanation Stability':
    st.header('Explanation Stability')
    if exps:
        x=dataset_picker('Dataset'); st.subheader(dataset_name(x['data'],x['file']))
        rows=[{'Model':m,'Stability score':v.get('explanation_stability')} for m,v in x['data'].get('results',{}).items()]
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        top={m:v.get('top_features') for m,v in x['data'].get('results',{}).items() if v.get('top_features') is not None}
        if top: st.subheader('Top features (saved)'); st.json(top)
        st.caption('Stability scores reflect top-feature consistency in your experiment implementation; they are not SHAP stability unless explicitly saved that way.')
    else: st.info('No results available.')
elif nav=='Research Insights':
    st.header('Research Insights & Limitations')
    st.warning('Five result files correspond to only four unique experiment sets. A file labeled Australian Credit Card duplicates the Taiwan credit-card default dataset. The Australian Credit Approval experiment is still missing.')
    st.warning('LoanTap has suspiciously near-perfect model results. Investigate target leakage and post-outcome predictors before interpreting these metrics.')
    st.markdown('### Experimental protocol'); st.write('Current saved experiments use a 25% holdout test split with random_state=42, not cross-validation. Results represent a single split.')
    st.markdown('### Fairness'); st.write('Group metrics can be sensitive to class imbalance and small subgroup sizes; report sample sizes and interpret carefully.')
    st.markdown('### Explanation stability'); st.write('Top-feature consistency measures repeatability, not whether a feature explanation is correct or causal.')
    st.markdown('### Required work'); st.write('Run the separate Australian Credit Approval dataset and audit LoanTap leakage before claiming five distinct datasets or trusting its near-perfect scores.')
elif nav=='Prediction Lab':
    st.header('Prediction Lab')
    st.write('FastAPI backend connectivity and documentation links')
    try:
        r=requests.get(API+'/health',timeout=2)
        if r.ok: st.success('Backend reachable'); st.json(r.json())
        else: st.warning(f'Backend returned HTTP {r.status_code}')
    except requests.RequestException: st.error('Backend is offline. Start FastAPI in a separate terminal.')
    st.markdown(f'[Open API documentation]({API}/docs)')
    st.info('For prediction payloads, check the backend Swagger docs so the required input schema is respected; this page does not invent request fields.')
