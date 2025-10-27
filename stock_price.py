
!pip -q install xgboost catboost pandas==2.2.2 numpy==1.26.4 scikit-learn==1.4.2 seaborn==0.13.2 matplotlib==3.8.4 pytz==2024.1

import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, datetime, pytz, time, warnings, os, sys
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, Normalizer
from sklearn.metrics import accuracy_score
from sklearn.decomposition import FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
sns.set(style="whitegrid")
np.set_printoptions(suppress=True)


def dateparse (time_in_secs):
    
    return pytz.utc.localize(datetime.datetime.fromtimestamp(float(time_in_secs)))


plot_period = slice('2020-07-07 00:00','2020-07-07 08:00')
data_period = slice('2020-07-06 13:21','2020-09-14 00:00')

RANDOM_STATE = 42


USE_UPLOAD = True   

if USE_UPLOAD:
    from google.colab import files
    uploaded = files.upload()
    path = next(iter(uploaded))  
else:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=True)
 
    path = "/content/drive/MyDrive/Markets/bitstampUSD_1-min_data_2012-01-01_to_2021-03-31.csv"


df = pd.read_csv(path, parse_dates=[0], date_parser=dateparse, index_col='Timestamp')
df = df.loc[data_period]
df = df.sort_index()


def TimeSeries_Split(ldf, split_id=[0.2,None], cut_id=None):
    if cut_id is not None:
        ldf = ldf.loc[cut_id]
    n = len(ldf)
    tsize = split_id[0] if split_id[0] is not None else 0.2
    split_idx = int((1 - tsize) * n)
    return ldf.iloc[:split_idx].copy(), ldf.iloc[split_idx:].copy()

def forward_fill_na(ldf):
    for c in ['Open','High','Low','Close']:
        if c in ldf.columns:
            ldf[c].fillna(method='ffill', inplace=True)
    return ldf

df_tr, df_te = TimeSeries_Split(df, split_id=[0.2,None], cut_id=data_period)
df_tr = forward_fill_na(df_tr).dropna()
df_te = forward_fill_na(df_te).dropna()


def create_target(ldf):
    ldf = ldf.copy()
    ldf['SMA1'] = ldf['Close'].rolling(window=10, min_periods=1).mean()
    ldf['SMA2'] = ldf['Close'].rolling(window=60, min_periods=1).mean()
    ldf['signal'] = np.where(ldf['SMA1'] > ldf['SMA2'], 1.0, 0.0)
    return ldf

df_tr1 = create_target(df_tr).drop(columns=['SMA1','SMA2'])
df_te1 = create_target(df_te).drop(columns=['SMA1','SMA2'])


def ma(df_, n):
    return pd.Series(df_['Close'].rolling(n, min_periods=n).mean(), name='MA'+str(n))
def ema(df_, n):
    return pd.Series(df_['Close'].ewm(span=n,min_periods=n).mean(), name='EMA'+str(n))
def mom(df_, n):
    return pd.Series(df_['Close'].diff(n), name='MOM'+str(n))
def roc(df_, n):
    M = df_['Close'].diff(n - 1)
    N = df_['Close'].shift(n - 1)
    return pd.Series(((M / N) * 100), name='ROC'+str(n))
def rsi(df_, period):
    delta = df_['Close'].diff()
    up = np.where(delta>0, delta, 0)
    dn = np.where(delta<0, -delta, 0)
    roll_up = pd.Series(up, index=df_.index).ewm(com=period-1, adjust=False).mean()
    roll_dn = pd.Series(dn, index=df_.index).ewm(com=period-1, adjust=False).mean()
    rs = roll_up/roll_dn
    return 100 - (100/(1+rs))
def sto(close, low, high, n, d=False):
    k = ((close - low.rolling(n).min())/(high.rolling(n).max() - low.rolling(n).min()))*100
    return k.rolling(3).mean() if d else k

def tech_indi(ldf):
    ldf = ldf.copy()
    ldf['MA21'] = ma(ldf, 21)
    ldf['MA63'] = ma(ldf, 63)
    ldf['MA252'] = ma(ldf, 252)
    ldf['EMA10'] = ema(ldf, 10)
    ldf['EMA30'] = ema(ldf, 30)
    ldf['EMA200'] = ema(ldf, 200)
    ldf['MOM10'] = mom(ldf, 10)
    ldf['MOM30'] = mom(ldf, 30)
    ldf['RSI10'] = rsi(ldf, 10)
    ldf['RSI30'] = rsi(ldf, 30)
    ldf['RSI200'] = rsi(ldf, 200)
    ldf['%K10'] = sto(ldf['Close'], ldf['Low'], ldf['High'], 10, d=False)
    ldf['%K30'] = sto(ldf['Close'], ldf['Low'], ldf['High'], 30, d=False)
    ldf['%K200'] = sto(ldf['Close'], ldf['Low'], ldf['High'], 200, d=False)
    ldf['%D10'] = sto(ldf['Close'], ldf['Low'], ldf['High'], 10, d=True)
    ldf['%D30'] = sto(ldf['Close'], ldf['Low'], ldf['High'], 30, d=True)
    ldf['%D200'] = sto(ldf['Close'], ldf['Low'], ldf['High'], 200, d=True)
    return ldf

df_tr2 = tech_indi(df_tr1).dropna()
df_te2 = tech_indi(df_te1).dropna()


models = []
models.append(('LDA', LinearDiscriminantAnalysis()))
models.append(('KNN', KNeighborsClassifier()))
models.append(('TREE', DecisionTreeClassifier(random_state=RANDOM_STATE)))
models.append(('NB', GaussianNB()))
models.append(('GBM', GradientBoostingClassifier(n_estimators=25, random_state=RANDOM_STATE)))
models.append(('XGB', XGBClassifier(n_estimators=25, eval_metric='logloss',
                                    max_depth=5, learning_rate=0.1,
                                    subsample=0.8, colsample_bytree=0.8,
                                    n_jobs=-1, random_state=RANDOM_STATE)))
models.append(('CAT', CatBoostClassifier(silent=True, n_estimators=25, random_seed=RANDOM_STATE)))
models.append(('RF', RandomForestClassifier(n_estimators=25, n_jobs=-1, random_state=RANDOM_STATE)))


def modelEval(ldf, feature='signal', split_id=[0.2,None], eval_id=[True,True,True,True],
              n_fold=5, scoring='accuracy', plot_id=[False,True],
              cv_yrange=None, hm_vvals=[0.5,1.0,0.75]):
    
    if split_id[0] is not None:
        train_df, eval_df = train_test_split(ldf, test_size=split_id[0], shuffle=False)
    else:
        train_df = ldf.loc[:split_id[1]]
        eval_df  = ldf.loc[split_id[1]:]

    y_train = train_df[feature].astype(int)
    X_train = train_df.drop(columns=[feature])
    y_eval  = eval_df[feature].astype(int)
    X_eval  = eval_df.drop(columns=[feature])

    X_one = pd.concat([X_train,X_eval],axis=0)
    y_one = pd.concat([y_train,y_eval],axis=0)

    lst_res, names, lst_train, lst_eval, lst_one, lst_res_mean = [], [], [], [], [], []

    for name, model in models:
        names.append(name)
  
        if eval_id[0]:
            t0=time.time()
            kfold = KFold(n_splits=n_fold, shuffle=False)
            cv_res = cross_val_score(model, X_train, y_train, cv=kfold, scoring=scoring)
            t1=time.time()
            lst_res.append(cv_res)
            tt1=t1-t0
       
        t2=time.time()
        if eval_id[1]:
            res = model.fit(X_train, y_train)
            train_res = accuracy_score(res.predict(X_train), y_train); lst_train.append(train_res)
      
        if eval_id[2]:
            if not eval_id[1]:
                res = model.fit(X_train, y_train)
            eval_res = accuracy_score(res.predict(X_eval), y_eval); lst_eval.append(eval_res)
        t3=time.time()
        tt2=t3-t2
        
        if eval_id[3]:
            t4=time.time()
            res = model.fit(X_one, y_one)
            one_res = accuracy_score(res.predict(X_one), y_one); lst_one.append(one_res)
            t5=time.time()
            tt3=t5-t4

        lst_res_mean.append(cv_res.mean())
        fn1=cv_res.mean(); fn2=cv_res.std(); fn3=train_res; fn4=eval_res; fn5=one_res
        print(f"{name} : {fn1:.3f}({fn2:.3f}) -> {tt1:.2f}s | {fn3:.3f} & {fn4:.3f} -> {tt2:.2f}s | {fn5:.3f} -> {tt3:.2f}s")

    s0=pd.Series(np.array(lst_res_mean),index=names)
    s1=pd.Series(np.array(lst_train),index=names)
    s2=pd.Series(np.array(lst_eval),index=names)
    s3=pd.Series(np.array(lst_one),index=names)
    pdf=pd.concat([s0,s1,s2,s3],axis=1)
    pdf.columns=['cv_average','train','test','all']

    if plot_id[1]:
        fig,ax=plt.subplots(1,2,figsize=(15,4))
        ax[0].set_title(f'{n_fold} Fold CV')
        sns.boxplot(data=lst_res, ax=ax[0], orient="v", width=0.3)
        sns.stripplot(data=lst_res, ax=ax[0], orient='v', color=".3", linewidth=1)
        ax[0].set_xticklabels(names); ax[0].xaxis.grid(True); ax[0].set(xlabel="")
        if cv_yrange is not None: ax[0].set_ylim(cv_yrange)
        sns.heatmap(pdf, vmin=hm_vvals[0], vmax=hm_vvals[1], center=hm_vvals[2],
                    ax=ax[1], lw=2, annot=True, fmt='.3f', cmap='Blues')
        ax[1].set_title('Accuracy Scores'); plt.show()
    return pdf


print("Baseline features evaluation")
pdf_base = modelEval(df_tr1, split_id=[0.2,None], plot_id=[False,True])


df_tr2 = df_tr2.dropna()
print("Engineered features evaluation")
pdf_eng = modelEval(df_tr2, split_id=[0.2,None], plot_id=[False,True],
                    cv_yrange=(0.8,1.0), hm_vvals=[0.8,1.0,0.9])


drop_cols = ['Open','High','Low','Close','Volume_(BTC)','Volume_(Currency)',
             'Weighted_Price','MA63','EMA10','%K10']
df_tr2_FI = df_tr2.drop(columns=drop_cols, errors='ignore').dropna()
print("Reduced features (FI) evaluation")
pdf_fi = modelEval(df_tr2_FI, split_id=[0.2,None], plot_id=[False,True],
                   cv_yrange=(0.8,1.0), hm_vvals=[0.8,1.0,0.9])

def dimRed(ldf, split_id=[0.2,None], model_id='fastica', n_comp=5, scaler_id=[False,0]):
    if split_id[0] is not None:
        train_df, eval_df = train_test_split(ldf, test_size=split_id[0], shuffle=False)
    else:
        train_df = ldf.loc[:split_id[1]]
        eval_df  = ldf.loc[split_id[1]:]
    y = pd.concat([train_df['signal'], eval_df['signal']], axis=0).astype(int)
    X = pd.concat([train_df.drop(columns=['signal']), eval_df.drop(columns=['signal'])], axis=0)

    scaler = None
    if scaler_id[0]:
        if scaler_id[1]==0: scaler = StandardScaler()
        elif scaler_id[1]==1: scaler = RobustScaler()
        elif scaler_id[1]==2: scaler = MinMaxScaler()
        elif scaler_id[1]==3: scaler = Normalizer()
    Xv = scaler.fit_transform(X.values) if scaler is not None else X.values

    if model_id=='fastica':
        ica = FastICA(n_components=n_comp, random_state=RANDOM_STATE, max_iter=1000, whiten='unit-variance')
        Z = ica.fit_transform(Xv)
    else:
        raise ValueError("Only 'fastica' is implemented in this notebook.")
    Z = pd.DataFrame(Z, index=X.index)
    Z['signal'] = y.values
    return Z

print("ICA (no scaling)")
df_tr2_ICA = dimRed(df_tr2, split_id=[0.2,None], model_id='fastica', n_comp=5, scaler_id=[False,0])
pdf_ica = modelEval(df_tr2_ICA, split_id=[0.2,None], plot_id=[False,True],
                    cv_yrange=(0.8,1.0), hm_vvals=[0.8,1.0,0.9])

print("ICA + StandardScaler")
df_tr2_ICA_s0 = dimRed(df_tr2, split_id=[0.2,None], model_id='fastica', n_comp=5, scaler_id=[True,0])
pdf_ica_s0 = modelEval(df_tr2_ICA_s0, split_id=[0.2,None], plot_id=[False,True],
                       cv_yrange=(0.8,1.0), hm_vvals=[0.8,1.0,0.9])

print("ICA + RobustScaler")
df_tr2_ICA_s1 = dimRed(df_tr2, split_id=[0.2,None], model_id='fastica', n_comp=5, scaler_id=[True,1])
pdf_ica_s1 = modelEval(df_tr2_ICA_s1, split_id=[0.2,None], plot_id=[False,True],
                       cv_yrange=(0.8,1.0), hm_vvals=[0.8,1.0,0.9])

print("ICA + MinMaxScaler")
df_tr2_ICA_s2 = dimRed(df_tr2, split_id=[0.2,None], model_id='fastica', n_comp=5, scaler_id=[True,2])
pdf_ica_s2 = modelEval(df_tr2_ICA_s2, split_id=[0.2,None], plot_id=[False,True],
                       cv_yrange=(0.8,1.0), hm_vvals=[0.8,1.0,0.9])

print("ICA + Normalizer")
df_tr2_ICA_s3 = dimRed(df_tr2, split_id=[0.2,None], model_id='fastica', n_comp=5, scaler_id=[True,3])
pdf_ica_s3 = modelEval(df_tr2_ICA_s3, split_id=[0.2,None], plot_id=[False,True],
                       cv_yrange=(0.8,1.0), hm_vvals=[0.8,1.0,0.9])
