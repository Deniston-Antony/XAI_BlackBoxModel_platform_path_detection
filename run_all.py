"""Run the whole project from start to finish:  python run_all.py"""
import step1_download_data
import step2_check_model
import step3_prepare_features
import step4_explain_shap
import step5_test_explanations
import step6_surface_or_context

STEPS = [step1_download_data, step2_check_model, step3_prepare_features,
         step4_explain_shap, step5_test_explanations, step6_surface_or_context]

if __name__ == "__main__":
    for step in STEPS:
        title = step.__doc__.splitlines()[0]
        print(f"\n===== {title} =====")
        step.main()
