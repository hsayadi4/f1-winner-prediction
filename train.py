"""Construit un jeu de données 'avant course' (aucune info connue après le départ)
et entraîne un modèle qui prédit le vainqueur d'un Grand Prix de F1."""
import pandas as pd, numpy as np, json
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

races=pd.read_csv('data/races.csv')[['raceId','year','round','circuitId','name','date']]
res=pd.read_csv('data/results.csv',na_values='\\N')
q=pd.read_csv('data/qualifying.csv',na_values='\\N')[['raceId','driverId','position']].rename(columns={'position':'qual_pos'})
drv=pd.read_csv('data/drivers.csv',na_values='\\N'); cons=pd.read_csv('data/constructors.csv')
d=res.merge(races,on='raceId').merge(q,on=['raceId','driverId'],how='left')
d=d[d.year>=2010].copy()
d['win']=(d.positionOrder==1).astype(int); d['podium']=(d.positionOrder<=3).astype(int)
d['grid']=d.grid.replace(0,25)  # départ des stands
d['qual_pos']=d.qual_pos.fillna(d.grid)
d=d.sort_values(['date','raceId'])
g=d.groupby('driverId')
# historique pilote AVANT la course (shift)
d['wins_before']=g.win.transform(lambda s:s.shift().fillna(0).cumsum())
d['podiums_before']=g.podium.transform(lambda s:s.shift().fillna(0).cumsum())
d['races_before']=g.cumcount()
d['avg_finish_last5']=g.positionOrder.transform(lambda s:s.shift().rolling(5,min_periods=1).mean()).fillna(15)
d['avg_grid_last5']=g.grid.transform(lambda s:s.shift().rolling(5,min_periods=1).mean()).fillna(15)
# points de la saison avant la course (pilote et écurie)
d['pts_season_before']=d.groupby(['driverId','year']).points.transform(lambda s:s.shift().fillna(0).cumsum())
cs=d.groupby(['raceId','constructorId','year','date']).points.sum().reset_index().sort_values('date')
cs['team_pts_season_before']=cs.groupby(['constructorId','year']).points.transform(lambda s:s.shift().fillna(0).cumsum())
d=d.merge(cs[['raceId','constructorId','team_pts_season_before']],on=['raceId','constructorId'])
g=d.groupby('driverId')
d['wins_last10']=g.win.transform(lambda s:s.shift().rolling(10,min_periods=1).sum()).fillna(0)
d['podiums_last5']=g.podium.transform(lambda s:s.shift().rolling(5,min_periods=1).sum()).fillna(0)
tb=d.groupby(['raceId','constructorId','date']).positionOrder.min().reset_index().sort_values('date')
tb['team_best_last3']=tb.groupby('constructorId').positionOrder.transform(lambda s:s.shift().rolling(3,min_periods=1).mean()).fillna(10)
d=d.merge(tb[['raceId','constructorId','team_best_last3']],on=['raceId','constructorId'])
d['circuit_wins_before']=d.groupby(['driverId','circuitId']).win.transform(lambda s:s.shift().fillna(0).cumsum())
# météo moyenne de la course (prévisible avant le départ) – dispo 2018-2023
w=pd.read_csv('data/weather.csv').groupby(['Year','Round Number']).agg(air=('AirTemp','mean'),track=('TrackTemp','mean'),hum=('Humidity','mean'),rain=('Rainfall','max'),wind=('WindSpeed','mean')).reset_index()
w['rain']=w.rain.astype(int)
d=d.merge(w,left_on=['year','round'],right_on=['Year','Round Number'],how='left')
FEATS=['grid','qual_pos','wins_before','podiums_before','races_before','avg_finish_last5','avg_grid_last5','pts_season_before','team_pts_season_before','circuit_wins_before','wins_last10','podiums_last5','team_best_last3','air','track','hum','rain','wind']
data=d[(d.year>=2018)&(d.year<=2023)].dropna(subset=['air']).copy()
train=data[data.year<=2021]; test=data[data.year>=2022]
X,y=train[FEATS],train.win; Xt,yt=test[FEATS],test.win
rf=RandomForestClassifier(n_estimators=400,min_samples_leaf=3,random_state=42,n_jobs=-1,class_weight='balanced_subsample').fit(X,y)
test=test.assign(p=rf.predict_proba(Xt)[:,1])
def top1(df,col):  # le pilote le plus probable de chaque course a-t-il gagné ?
    pick=df.loc[df.groupby('raceId')[col].idxmax()]
    return float(pick.win.mean()), len(pick)
acc_model,nr=top1(test,'p')
def top3(df,col):
    return float(df.groupby('raceId').apply(lambda g:g.nlargest(3,col).win.sum()>0).mean())
t3=top3(test,'p'); t3p=top3(test.assign(pp=-test.grid),'pp')
print(f'top-3 modèle {t3:.1%} | top-3 grille {t3p:.1%}')
test['pole']=-test.grid
acc_pole,_=top1(test,'pole')
auc=roc_auc_score(yt,test.p)
imp=sorted(zip(FEATS,rf.feature_importances_),key=lambda t:-t[1])
print(f'Courses test 2022-2023: {nr}  | modèle top-1: {acc_model:.1%} | baseline poleman: {acc_pole:.1%} | AUC {auc:.3f}')
print(imp)
# export pour la démo web: arbres -> on exporte plutôt une régression logistique interprétable + RF probas test
lr=LogisticRegression(max_iter=2000,class_weight='balanced').fit((X-X.mean())/X.std(),y)
test['p_lr']=lr.predict_proba((Xt-X.mean())/X.std())[:,1]
acc_lr,_=top1(test,'p_lr')
print(f'logreg top-1: {acc_lr:.1%}  AUC {roc_auc_score(yt,test.p_lr):.3f}')
names=drv.set_index('driverId'); cn=cons.set_index('constructorId').name
out=[]
for rid,grp in test.sort_values(['date','p'],ascending=[True,False]).groupby('raceId',sort=False):
    r=grp.iloc[0]
    out.append({'race':f"{int(r.year)} – {r['name']}", 'date':str(r.date),
      'rows':[{'pilote':f"{names.loc[x.driverId,'forename']} {names.loc[x.driverId,'surname']}", 'ecurie':cn[x.constructorId],'grille':int(x.grid),'proba':round(float(x.p),3),'pos':int(x.positionOrder)} for _,x in grp.head(6).iterrows()],
      'vainqueur':f"{names.loc[grp[grp.win==1].driverId.iloc[0],'forename']} {names.loc[grp[grp.win==1].driverId.iloc[0],'surname']}" if grp.win.sum() else None})
json.dump({'metrics':{'courses_test':nr,'top1_modele':acc_model,'top1_pole':acc_pole,'auc':auc,'top3_modele':t3,'top3_grille':t3p,'top1_logreg':acc_lr},
  'importances':[[f,float(v)] for f,v in imp],'lr':{'feats':FEATS,'mean':X.mean().round(4).tolist(),'std':X.std().round(4).tolist(),'coef':lr.coef_[0].round(4).tolist(),'b':float(lr.intercept_[0])},
  'courses':out},open('docs/results.json','w'),ensure_ascii=False)
data.to_csv('data/dataset_avant_course.csv',index=False)
