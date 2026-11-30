"""
Run the pipeline from a terminal (the Databricks notebooks call the same functions).

    python run_pipeline.py                 # every stage (~1 hour; research tests: stored results + quick check)
    python run_pipeline.py --stages 4 6    # only some stages
    python run_pipeline.py --full-tests    # also re-run every research-question test completely (~2.5 h more)
    python run_pipeline.py --figures       # only redraw the figures from the stored results
    python run_pipeline.py --extra         # only the extra analyses for the final presentation (~25 min)
"""
import argparse
import time

from pm25 import figures
from pm25 import extra_analyses as X
from pm25 import pipeline as P

STAGES = {1: P.stage_1_data_acquisition, 2: P.stage_2_embedded_processing, 3: P.stage_3_training,
          4: P.stage_4_evaluation, 5: P.stage_5_research_questions, 6: P.stage_6_decision_making,
          7: P.stage_7_digital_twin, 8: P.stage_8_dashboard}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", type=int, default=list(STAGES))
    ap.add_argument("--full-tests", action="store_true")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.extra:
        X.run_all()
        raise SystemExit
    if not a.figures:
        for s in a.stages:
            print(f"=== stage {s}: {STAGES[s].__name__}", flush=True)
            STAGES[s](full=a.full_tests) if s == 5 else STAGES[s]()
            print(f"    done ({time.time() - t0:.0f} s)", flush=True)
    figures.make_all()
