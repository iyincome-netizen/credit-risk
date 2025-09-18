import os,json,joblib,warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator,TransformerMixin

import optuna
from lightgbm import LGBMClassifier

# ----------------------------------------------------------------
# Utility Functions
# ----------------------------------------------------------------
def clean_percent(series):
    return pd.to_numeric(series.astype(str).str.replace('%','',regex=False),errors='coerce')

def ks_statistic(y_true,y_score):
    df = pd.DataFrame({'y':y_true,'score':y_score}).sort_values('score',ascending=False)
    pos = (df['y'] == 1).sum()
    neg = (df['y'] == 0).sum()
    cum_pos = (df['y'] == 1).cumsum() / max(pos,1)
    cum_neg = (df['y'] == 0).cumsum() / max(neg,1)
    return float(np.max(np.abs(cum_pos - cum_neg)))

def gini_from_auc(auc): return 2 * auc - 1

# ----------------------------------------------------------------
# Feature Engineering Transformer
# ----------------------------------------------------------------
class FeatureEngineer(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): return self
    def transform(self,X):
        X = X.copy()
        if 'int_rate' in X.columns:
            X['int_rate_num'] = clean_percent(X['int_rate'])
        if 'revol_util' in X.columns:
            X['revol_util_num'] = clean_percent(X['revol_util'])
        if all(c in X.columns for c in ['loan_amnt','annual_inc']):
            X['loan_to_income'] = X['loan_amnt'] / (X['annual_inc'].replace({0:np.nan}))
        else:
            X['loan_to_income'] = np.nan
        if 'loan_amnt' in X.columns:
            X['loan_x_rate'] = X['loan_amnt'] * X.get('int_rate_num',np.nan)
        else:
            X['loan_x_rate'] = np.nan
        if 'emp_length' in X.columns:
            map_emp = (
                X['emp_length'].astype(str)
                .str.replace('years','',regex=False)
                .str.replace('year','',regex=False)
                .str.replace('< 1','0',regex=False)
                .str.replace('n/a','',regex=False)
            )
            X['emp_length_num'] = pd.to_numeric(map_emp,errors='coerce')
        else:
            X['emp_length_num'] = np.nan
        return X
    
# ----------------------------------------------------------------
# Load Data
# ----------------------------------------------------------------
DATA_PATH = 'data/Sample.csv'
if not os.path.exists(DATA_PATH):
    print(f" No CSV found. sample data created at {DATA_PATH}")
    input(" Press Enter to continue...")# Pause before creating data
    # Download sample data if not present
    np.random.seed(42)
    n = 3000
    df = pd.DataFrame({
        'loan_amnt' : np.random.randint(1000,30000,n),
        'annual_inc': np.random.randint(20000,200000,n),
        'dti' : np.random.uniform(1,35,n),
        'open_acc' : np.random.randint(1,20,n),
        'pub_rec' : np.random.randint(0,3,n),
        'revol_bal' : np.random.uniform(0,50000,n),
        'total_acc' : np.random.randint(5,60,n),
        'installment' : np.random.uniform(50,800,n),
        'int_rate' : [f"{x}%" for x in np.random.uniform(5, 25, n).round(2)],
        'revol_util' : [f"{x}%" for x in np.random.uniform(5,95,n).round(2)],
        'emp_length' : np.random.choice(['< 1 year','1 year','3 years','7 years','10+ years','n/a'],n),
        'term' : np.random.choice(['36 months','60 months'],n,p=[0.7,0.3]),
        'home_ownership' : np.random.choice(['RENT','MORTGAGE','OWN','OTHER'],n,p=[0.45,0.4,0.1,0.05]),
        'verification_status' : np.random.choice(['Verified','Source Verified','Not Verified'],n),
        'purpose' : np.random.choice(['debt_consolidation','credit_card','car','home_improvement','other'],n),
        'addr_state' : np.random.choice(['CA','TX','NY','FL','IL','PA','OH','MI','GA','NC'],n),
        'grade' : np.random.choice(list('ABCDEFG')[:5],n),
        'sub_grade' : np.random.choice([f"{g}{i}" for g in list('ABCDE') for i in range(1,6)],n),
        'application_type' : np.random.choice(['Individual','Joint App'],n,p=[0.9,0.1]),
        })
    # Create a binary target with some noise
    logit = (
        0.00005*df['loan_amnt'] - 0.00001*df['annual_inc'] + 0.04*df['dti'] + 0.03*clean_percent(df['int_rate'])
        + 0.00001*df['revol_bal'] - 0.01*df['open_acc']
    )
    prob = 1 / (1 + np.exp(-logit))
    df['loan_status'] = np.where(np.random.rand(n) < prob, 'Charged Off','Fully Paid')
    df.to_csv(DATA_PATH, index=False)
else:
    print(f" Using existing data at {DATA_PATH}")
    input(" Press Enter to continue...")# Pause before using existing data

df = pd.read_csv(DATA_PATH, low_memory=False)
if 'loan_status' not in df.columns:
    raise ValueError("CSV must contain 'loan_status' column")

df = df[df['loan_status'].isin(['Fully Paid','Charged Off'])].copy()
df['target'] = (df['loan_status'] == 'Charged Off').astype(int)

num_features = ['loan_amnt','annual_inc','dti','open_acc','pub_rec','revol_bal','total_acc','installment']
percent_like = ['int_rate','revol_util']
cat_features = ['term','home_ownership','verification_status','purpose','addr_state','grade','sub_grade','application_type']

use_cols = list(set(num_features + percent_like + cat_features + ['emp_length']))
use_cols = [c for c in use_cols if c in df.columns]
df = df[use_cols + ['target']].copy()

X = df.drop(columns=['target'])
y = df['target'].values

X_train,X_valid,y_train,y_valid = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

fe = FeatureEngineer()

final_num = list(set(num_features + ['int_rate_num','revol_util_num','loan_x_rate','emp_length_num']))
num_pipe = Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])

cat_existing = [c for c in cat_features if c in X.columns]
cat_pipe = Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])

preprocess = ColumnTransformer(
    transformers=[
        ('num',num_pipe,final_num),
        ('cat',cat_pipe,cat_existing)
    ],
    remainder='drop',
    verbose_feature_names_out=False
)

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators',300,700),
        'learning_rate': trial.suggest_float('learning_rate',1e-3,0.2,log=True),
        'num_leaves': trial.suggest_int('num_leaves',16,128),
        'max_depth': trial.suggest_int('max_depth',3,10),
        'min_child_samples': trial.suggest_int('min_child_samples',10,150),
        'subsample': trial.suggest_float('subsample',0.7,1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree',0.7,1.0),
        'reg_alpha': trial.suggest_float('reg_alpha',1e-4,10.0,log=True),
        'reg_lambda': trial.suggest_float('reg_lambda',1e-4,10.0,log=True),
        'objective': 'binary',
        'n_jobs': -1,
        'class_weight' : 'balanced'
    }
    model = LGBMClassifier(**params)
    pipe = Pipeline([('fe',fe),('prep',preprocess),('clf',model)])
    
    skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    preds,ys = [],[]
    for tr,va in skf.split(X_train,y_train):
        X_tr,X_va = X_train.iloc[tr],X_train.iloc[va]
        y_tr,y_va = y_train[tr],y_train[va]
        pipe.fit(X_tr,y_tr)
        p = pipe.predict_proba(X_va)[:,1]
        preds.extend(p); ys.extend(y_va)
    auc = roc_auc_score(ys,preds)
    return auc

study = optuna.create_study(direction='maximize')
study.optimize(objective,n_trials=12,show_progress_bar=False) # Can be Changed for more trials
best_params = study.best_trial.params

best_clf = LGBMClassifier(**{**best_params,'objective':'binary','n_jobs':-1,'class_weight':'balanced'})
# Save pipeline with FeatureEngineer + preprocess + best model
final_pipe = Pipeline([('fe',fe),('prep',preprocess),('clf',best_clf)])
final_pipe.fit(X_train,y_train)
valid_pred = final_pipe.predict_proba(X_valid)[:,1]

auc = roc_auc_score(y_valid,valid_pred)
ks = ks_statistic(y_valid,valid_pred)
gini = gini_from_auc(auc)
print(f"VALID AUC:{auc:.4f} | GINI: {gini:.4f} | KS: {ks:.4f}")

os.makedirs("app",exist_ok=True)
joblib.dump(final_pipe,"app/model.pkl") # Save the whole pipeline (FeatureEngineer + model)

# background data for SHAP values
bg = X_train.sample(min(50,len(X_train)),random_state=42)
joblib.dump(bg,"app/background.pkl")

with open("app/model_meta.json","w",encoding='utf-8') as f:
    json.dump({"metrics":{"auc":float(auc),"ks":float(ks),"gini":float(gini)}},f,indent=2)

print("Saved: app/model.pkl, app/background.pkl, app/model_meta.json")