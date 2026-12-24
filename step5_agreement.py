import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from config import RESULTS as R

def compute():
    photos = pd.read_csv(R/'3_photos.csv').query("split == 'evaluation'")
    assert len(photos) == photos.photo.nunique() == 30
    tables = [pd.read_csv(R/f'4_{name}_values.csv') for name in ('lime','shap')]
    rows = []
    for p in photos.itertuples():
        n = int(p.superpixels)
        a,b = [t[t.photo == p.photo].sort_values('superpixel') for t in tables]
        for t in (a,b):
            np.testing.assert_array_equal(t.superpixel.to_numpy(), np.arange(n))
            assert np.isfinite(t.value).all() and t.value.nunique() > 1
        k = max(1, round(n*.1))
        top = lambda t: set(t.nlargest(k,'value').superpixel)
        rows.append((p.photo,n,spearmanr(a.value,b.value).statistic,len(top(a)&top(b))/k))
    return pd.DataFrame(rows,columns=['photo','superpixels','spearman','top10_overlap'])

if __name__ == '__main__':
    compute().to_csv(R/'5_lime_shap_agreement.csv',index=False)
