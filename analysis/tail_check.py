"""
How much do the sparse days after 2022-09-10 change the test scores?

    python analysis/tail_check.py PATH_TO_LI-Small_Trans.csv [--with-b]

Trains branch A (5 seeds) and, with --with-b, branch B and A+B (2 seeds, about 4 minutes).
Every score is printed for the whole test set and again without the tail days.
The feature cache is written to the current folder.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'aml_v3'))
import numpy as np, config as C
C.CSV_PATH=sys.argv[1]
import data_features as DF, tabular_models as TM, evaluation as EV
df,_=DF.load_or_build_features()
y=df['label'].to_numpy().astype(np.int64); tr,va,te=DF.time_split(len(df))
sub=DF.training_subsample(tr,y,np.random.RandomState(C.SEED))
tail=(df['ts'].to_numpy()[te]>=1662854400)   # 2022-09-11 00:00
X=lambda i: df[DF.TABULAR_REALTIME_COLS].iloc[i].to_numpy(np.float32)
Xs,Xv,Xt=X(sub),X(va),X(te)
def rep(n,s):
    a=EV.ranking_metrics(y[te],s); b=EV.ranking_metrics(y[te][~tail],s[~tail])
    top=np.argsort(-s)[:1000]
    print(f"{n}: all PR {a['pr_auc']:.4f} R@1000 {a['recall@1000']:.4f} | without tail PR {b['pr_auc']:.4f} R@1000 {b['recall@1000']:.4f} | tail rows in top1000 {tail[top].sum()} hits {y[te][top][tail[top]].sum()} of {y[te][top].sum()}",flush=True)
print('tail',tail.sum(),y[te][tail].sum(),flush=True)
A={}
for s in [42,100,255,7,2024]:
    m=TM.fit_xgboost(Xs,y[sub],seed=s); A[s]=(TM.predict_in_chunks(m,Xv),TM.predict_in_chunks(m,Xt)); rep(f'A {s}',A[s][1])
if '--with-b' not in sys.argv: sys.exit()
import torch, sequence_models as SM
C.SEQ_EPOCHS_CLF=10
st=df[DF.SEQ_STEP_COLS].to_numpy(np.float32); mu,sd=st[tr].mean(0),st[tr].std(0)+1e-6
seq=SM.SequenceIndex(df['src_id'].to_numpy(),(st-mu)/sd)
for s in [42,100]:
    torch.manual_seed(s); np.random.seed(s)
    m=SM.train(SM.SeqClassifier(seq.n_feat),seq.batch,sub,y[sub],va,y[va],np.random.RandomState(s),tag=f'B {s}')
    bv,bt=SM.predict(m,seq.batch,va),SM.predict(m,seq.batch,te)
    rep(f'B {s}',bt); rep(f'A+B {s}',EV.rank_average(A[s][0],bv,A[s][1],bt))
