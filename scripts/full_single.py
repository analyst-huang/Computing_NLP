import os
from pathlib import Path
root = Path(__file__).resolve().parents[1]
os.environ['BFCL_PROJECT_ROOT'] = str(root / 'outputs/full')
import run_baseline as run
from bfcl_eval.constants.category_mapping import SINGLE_TURN_CATEGORY
import json
run.OUTPUT.mkdir(exist_ok=True)
run.MANIFEST = run.OUTPUT / 'single_ids.json'
run.MANIFEST.write_text(json.dumps({cat: [r['id'] for r in run.load_dataset_entry(cat)] for cat in SINGLE_TURN_CATEGORY},indent=2)+'\n')
run.main()
