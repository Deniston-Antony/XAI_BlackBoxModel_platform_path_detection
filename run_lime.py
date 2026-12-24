import argparse
import subprocess
import sys
import pandas as pd
from config import RESULTS as R, ROOT
import step5_agreement
import step9_statistics

parser = argparse.ArgumentParser()
parser.add_argument('--rebuild',action='store_true',help='Regenerate LIME outputs, replacing prior results')
args = parser.parse_args()
if args.rebuild:
    for script in ['step1_download_data','step4_explain_lime','step5_agreement',
                   'step7_visual_comparison','step8_faithfulness_lime',
                   'step9_statistics','step10_surface_context','step11_runtime_comparison']:
        subprocess.run([sys.executable,str(ROOT/(script+'.py'))],check=True,cwd=ROOT)

for module,name,keys in [(step5_agreement,'5_lime_shap_agreement',['photo']),
                         (step9_statistics,'9_statistical_analysis',['metric','method_A','method_B'])]:
    saved = pd.read_csv(R/(name+'.csv')).set_index(keys).sort_index()
    new = module.compute().set_index(keys).sort_index()
    pd.testing.assert_frame_equal(saved,new,check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-7)
    print('PASS',name,len(new),'rows')
