from pathlib import Path
import hashlib, platform
import numpy as np
import pandas as pd
import sklearn, yaml, joblib
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

R=Path('results'); R.mkdir(exist_ok=True)
SEED=42
NUM=['age','fnlwgt','education-num','capital-gain','capital-loss','hours-per-week']
ALLOWED={
'workclass':'Private,Self-emp-not-inc,Self-emp-inc,Federal-gov,Local-gov,State-gov,Without-pay,Never-worked',
'education':'Bachelors,Some-college,11th,HS-grad,Prof-school,Assoc-acdm,Assoc-voc,9th,7th-8th,12th,Masters,1st-4th,10th,Doctorate,5th-6th,Preschool',
'marital-status':'Married-civ-spouse,Divorced,Never-married,Separated,Widowed,Married-spouse-absent,Married-AF-spouse',
'occupation':'Tech-support,Craft-repair,Other-service,Sales,Exec-managerial,Prof-specialty,Handlers-cleaners,Machine-op-inspct,Adm-clerical,Farming-fishing,Transport-moving,Priv-house-serv,Protective-serv,Armed-Forces',
'relationship':'Wife,Own-child,Husband,Not-in-family,Other-relative,Unmarried',
'race':'White,Asian-Pac-Islander,Amer-Indian-Eskimo,Other,Black',
'sex':'Female,Male',
'native-country':'United-States,Cambodia,England,Puerto-Rico,Canada,Germany,Outlying-US(Guam-USVI-etc),India,Japan,Greece,South,China,Cuba,Iran,Honduras,Philippines,Italy,Poland,Jamaica,Vietnam,Mexico,Portugal,Ireland,France,Dominican-Republic,Laos,Ecuador,Taiwan,Haiti,Columbia,Hungary,Guatemala,Nicaragua,Scotland,Thailand,Yugoslavia,El-Salvador,Trinadad&Tobago,Peru,Hong,Holand-Netherlands',
'income':'>50K,<=50K'}
CAT=[c for c in ALLOWED if c!='income']
RANGES={'age':(17,90),'hours-per-week':(1,99),'capital-gain':(0,99999),'capital-loss':(0,4356)}

def validate(df):
    out={'rows':len(df),'columns':len(df.columns),'observed_types':{c:str(df[c].dtype) for c in df},'missing':{},'type_violations':{},'range_violations':{},'category_violations':{},'exact_duplicates':int(df.duplicated().sum())}
    for c in df:
        out['missing'][c]=int((df[c].isna() | df[c].astype(str).eq('?')).sum())
    for c in NUM:
        s=pd.to_numeric(df[c],errors='coerce'); missing=df[c].isna() | df[c].astype(str).eq('?')
        out['type_violations'][c]=int(((s.isna() & ~missing)|(s.notna() & (s%1!=0))).sum())
    for c,(lo,hi) in RANGES.items():
        s=pd.to_numeric(df[c],errors='coerce'); out['range_violations'][c]=int(((s<lo)|(s>hi)).sum())
    for c,values in ALLOWED.items():
        s=df[c].astype(object); out['category_violations'][c]=int((s.notna() & ~s.isin(values.split(',')+['?'])).sum())
        out['type_violations'][c]=int(sum(not isinstance(v,str) for v in s.dropna()))
    return out

def dump_yaml(path,value):
    path.write_text(yaml.safe_dump(value,sort_keys=False),encoding='utf-8')

print('Downloading Adult dataset...',flush=True)
from types import SimpleNamespace
from pathlib import Path

columns = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain",
    "capital-loss", "hours-per-week", "native-country",
    "income"
]

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"

a = pd.read_csv(url + "adult.data", names=columns, skipinitialspace=True)
b = pd.read_csv(url + "adult.test", names=columns, skipinitialspace=True, skiprows=1)

adult = pd.concat([a, b], ignore_index=True)
adult["income"] = adult["income"].str.strip().str.rstrip(".")

for c in adult.select_dtypes(include="object").columns:
    adult[c] = adult[c].str.strip().astype("category")

assert adult.shape == (48842, 15)

d = SimpleNamespace(frame=adult, target=adult["income"])
print("Dataset successfully loaded from UCI.")
raw=d.frame.rename(columns={d.target.name:'income'})
print('Raw shape:',raw.shape,flush=True)
raw.to_csv(R/'raw_data.csv',index=False)
assert set(raw.columns)==set(NUM+CAT+['income']), 'Unexpected schema'
validation=validate(raw); validation['expected_shape']=raw.shape==(48842,15)
dump_yaml(R/'validation_report.yaml',validation)
assert raw['income'].astype(str).isin(['>50K','<=50K']).all(), 'Unexpected target labels'
train,test=train_test_split(raw,test_size=.30,stratify=raw.income,random_state=SEED)
before=len(train); train=train.drop_duplicates().copy()

def prepare(df):
    x=df.drop(columns='income').copy()
    for c in NUM: x[c]=pd.to_numeric(x[c],errors='coerce')
    for c in CAT:
        s=x[c].astype(object); x[c]=s.where(s.notna() & s.ne('?'),np.nan)
    return x

A,B=prepare(train),prepare(test)
y=train.income.astype(str).eq('>50K').astype(int); z=test.income.astype(str).eq('>50K').astype(int)
ni=SimpleImputer(strategy='median'); ci=SimpleImputer(strategy='most_frequent')
A[NUM]=ni.fit_transform(A[NUM]); B[NUM]=ni.transform(B[NUM])
A[CAT]=ci.fit_transform(A[CAT]); B[CAT]=ci.transform(B[CAT])
lo=A[NUM].quantile(.01); hi=A[NUM].quantile(.99)
A[NUM]=A[NUM].clip(lo,hi,axis=1); B[NUM]=B[NUM].clip(lo,hi,axis=1)

def derive(x):
    x=x.copy(); x['capital_net']=x['capital-gain']-x['capital-loss']; x['hours_per_age']=x['hours-per-week']/(x.age-16); return x

def fit(a,b,numerical):
    pre=ColumnTransformer([('numeric',StandardScaler(),numerical),('categorical',OneHotEncoder(handle_unknown='ignore'),CAT)])
    model=Pipeline([('preprocessor',pre),('classifier',LogisticRegression(max_iter=2000,random_state=SEED))]); model.fit(a,y); p=model.predict(b)
    return model,{'accuracy':float(accuracy_score(z,p)),'f1':float(f1_score(z,p))}

print('Training baseline and engineered models...',flush=True)
m0,s0=fit(A,B,NUM); A1,B1=derive(A),derive(B); m1,s1=fit(A1,B1,NUM+['capital_net','hours_per_age'])
metrics=pd.DataFrame([{'model':'baseline',**s0},{'model':'engineered',**s1}]); metrics.to_csv(R/'metrics.csv',index=False)
joblib.dump({'numeric_imputer':ni,'categorical_imputer':ci,'clip_lower':lo,'clip_upper':hi,'numeric_columns':NUM,'categorical_columns':CAT,'encoder_scaler':m1.named_steps['preprocessor'],'derived_features':['capital_net','hours_per_age']},R/'preprocessor.joblib')
joblib.dump(m1,R/'model.joblib')
cols=NUM+CAT
counts=raw.groupby(cols,dropna=False,observed=True).income.transform('nunique')
conflicts=raw.loc[counts>1]; groups=len(conflicts[cols].drop_duplicates()); conflicts.to_csv(R/'conflicting_labels.csv',index=False)
sample=raw.sample(50,random_state=SEED); sample.to_csv(R/'audit_sample_50.csv',index_label='raw_row')
audit=validate(sample); dump_yaml(R/'sample_validation.yaml',audit)
(R/'label_quality_report.md').write_text(f'# Label quality\n\nConflicting feature groups: {groups}\n\nRows in conflicting groups: {len(conflicts)}\n\nRandom sample: 50 rows, seed 42. Automated checks: sample_validation.yaml.\n\nManual review: PENDING. Compare audit_sample_50.csv with https://archive.ics.uci.edu/dataset/2/adult and record any impossible values.\n',encoding='utf-8')
processed=pd.concat([A1.assign(income=y,split='train'),B1.assign(income=z,split='test')],ignore_index=True)
p=R/'processed_data.csv'; processed.to_csv(p,index=False,float_format='%.10g'); digest=hashlib.sha256(p.read_bytes()).hexdigest()
(R/'sha256.txt').write_text(digest+'  processed_data.csv\n',encoding='utf-8')
dump_yaml(Path('config.yaml'),{'dataset':'adult','version':2,'seed':SEED,'test_size':.3,'stratified':True,'imputation':{'numeric':'median','categorical':'most_frequent'},'clip_percentiles':[1,99],'duplicates':'train only','derived_features':['capital_net','hours_per_age'],'positive_class':'>50K','processed_sha256':digest,'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__})
Path('problem_definition.md').write_text('''# Problem definition

The goal is to predict whether annual income exceeds $50,000 using the Adult census dataset. The 14 inputs describe age, employment, census weight, education, marital status, occupation, relationship, race, sex, capital gains and losses, weekly working hours and native country. The output is a binary income class: above $50,000 or at most $50,000.

Accuracy measures overall correctness, while F1 balances precision and recall for the positive class. Both metrics are important because the income categories are imbalanced. A logistic regression baseline is compared with a model using two additional derived features, capital net and hours per age.

The main constraints are reproducibility and prevention of preprocessing leakage. Raw data is preserved, schema and range violations are recorded, and a stratified split is made before cleaning. Imputation, clipping, scaling and categorical encoding are fitted using training data exclusively. Only training duplicates are removed; all test rows remain available for evaluation. A fixed seed, saved preprocessing components, configuration and SHA256 fingerprint document the experiment. Historical demographic biases and privacy risks limit the suitability of the dataset for real decisions.
''',encoding='utf-8')
Path('data_card.md').write_text(f'''# Adult data card

Source: UCI Adult census income dataset, Becker and Kohavi (1996), OpenML adult version 2. https://archive.ics.uci.edu/dataset/2/adult

License: CC BY 4.0 (UCI repository).

Size: {len(raw)} rows, 14 features, one target. Training after deduplication: {len(train)}; test: {len(test)}.

Known biases: historical US census sampling, class imbalance and demographic income inequalities. Race and sex are sensitive features and may produce disparate outcomes. The historical threshold is not necessarily relevant today.

Privacy: no direct names, but combinations of demographic attributes may create re-identification risks. Educational use only; not suitable for consequential decisions without further assessment.

Quality: missing values, duplicates, conflicting labels and range violations are documented in results. Preprocessing is fitted on training only.

SHA256: {digest}
''',encoding='utf-8')
Path('report.md').write_text(f'''# Lab 04: Data pipeline and quality

Raw shape: {raw.shape}. See results/validation_report.yaml for schema, missing values, ranges and duplicate counts.

Stratified 70/30 split, seed 42. Training rows before cleaning: {before}; removed exact duplicates: {before-len(train)}; final training rows: {len(train)}; test rows retained: {len(test)}.

Median/mode imputation and 1st/99th percentile clipping fitted only on training. Scaling and encoding also fitted only on training.

| Model | Accuracy | F1 |
|---|---:|---:|
| Baseline | {s0['accuracy']:.6f} | {s0['f1']:.6f} |
| Engineered | {s1['accuracy']:.6f} | {s1['f1']:.6f} |

Accuracy change: {s1['accuracy']-s0['accuracy']:+.6f}; F1 change: {s1['f1']-s0['f1']:+.6f}.

Derived features: capital_net = capital-gain minus capital-loss; hours_per_age = hours-per-week divided by (age minus 16).

Conflicting label groups: {groups}; rows in those groups: {len(conflicts)}. Manual 50-row review: PENDING.

The prescribed random split can retain identical feature rows across train and test; this is a limitation of the required train-only deduplication policy.

SHA256: {digest}

Run: python pipeline.py
''',encoding='utf-8')
Path('requirements.txt').write_text('numpy==1.26.4\npandas==2.2.3\nscikit-learn==1.5.2\njoblib==1.4.2\nPyYAML==6.0.2\n',encoding='utf-8')
Path('README.md').write_text('# Lab 04\n\nInstall: python -m pip install -r requirements.txt\n\nRun: python pipeline.py\n\nEvidence: report.md, problem_definition.md, data_card.md, config.yaml and results/. Complete the manual audit separately.\n',encoding='utf-8')
print(metrics.to_string(index=False)); print('SHA256:',digest); print('PIPELINE COMPLETED SUCCESSFULLY'); print('Manual review of 50 rows remains pending.')



