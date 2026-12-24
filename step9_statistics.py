import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from config import RESULTS as R

def compute():
    data = pd.read_csv(R/'8_faithfulness_metrics.csv')
    expected = set(pd.read_csv(R/'3_photos.csv').query("split == 'evaluation'").photo)
    rng = np.random.default_rng(42)
    rows = []
    pairs = [('LIME','SHAP'),('LIME','random'),('SHAP','random'),
             ('LIME','sidewalk first'),('SHAP','sidewalk first')]
    for metric in ['deletion_auc','insertion_auc','score_drop_10']:
        t = data.pivot(index='photo',columns='method',values=metric).sort_index()
        assert set(t.index)==expected and len(t)==30 and np.isfinite(t.to_numpy()).all()
        for a,b in pairs:
            d = (t[a]-t[b]).to_numpy()
            d = np.round(-d if metric=='deletion_auc' else d,4)
            p = 1. if not d.any() else wilcoxon(d,alternative='two-sided',method='auto').pvalue
            boot = rng.choice(d,(10000,len(d)),replace=True).mean(axis=1)
            lo,hi = np.percentile(boot,[2.5,97.5])
            rows.append([metric,a,b,d.mean(),lo,hi,p,(d>0).sum(),(d<0).sum(),(d==0).sum()])
    out = pd.DataFrame(rows,columns='metric method_A method_B mean_advantage_A ci_lower ci_upper p_value A_wins B_wins ties'.split())
    p = out.p_value.to_numpy()
    idx = np.argsort(p)
    adj = np.empty_like(p)
    adj[idx] = np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    out['holm_p'] = adj
    out['significant'] = adj < .05
    return out

if __name__ == '__main__':
    compute().to_csv(R/'9_statistical_analysis.csv',index=False)
