"""Builds notebooks/06_study3_more_runs_kaggle.ipynb. Run: python scripts/make_notebook_study3.py"""
from nbcommon import code, md, write

SETUP = '''import base64, glob, importlib.util, io, os, shutil, subprocess, sys, time, zipfile
import torch
N_GPU = torch.cuda.device_count()
assert N_GPU > 0, "No GPU. In the right-hand panel set Accelerator = GPU T4 x2, then run again."
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(N_GPU)])

# Kaggle ships an old torchao that makes PEFT fail. This notebook does not use it.
if importlib.util.find_spec("torchao") is not None:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)

# The finnum package is embedded here, so there is nothing else to upload.
FINNUM_ZIP = "__FINNUM_ZIP_B64__"
SRC = "/tmp/finnum"
zipfile.ZipFile(io.BytesIO(base64.b64decode(FINNUM_ZIP))).extractall(SRC)
sys.path.insert(0, SRC + "/src")
OUT = "/kaggle/working/study3_v2"

# Continue an earlier session if its output was added with "Add Input".
old = glob.glob("/kaggle/input/**/study3_v2", recursive=True)
if old and not os.path.exists(OUT):
    shutil.copytree(old[0], OUT)
    print("continuing from", old[0])
os.makedirs(OUT, exist_ok=True)'''

DATA = '''import json
from finnum.data.auto import load_stocks
from finnum.retrofit import study3

# "nse" stops with an error if NSE cannot be reached. It never switches to another source silently.
stocks, used = load_stocks("nse", cache_csv=f"{OUT}/stocks.csv", nse_cache_dir="/tmp/nse_cache")
if not os.path.exists(f"{OUT}/items.json"):
    info = study3.prepare(stocks, OUT)
    json.dump(info, open(f"{OUT}/info.json", "w"))
info = json.load(open(f"{OUT}/info.json"))
print(info)
if not info["same_questions_as_archived_run"]:
    print("NOTE: the questions differ from the first run. The new runs are still valid together,"
          " but do not mix them with the old seed 0 files.")
study3.prepare(stocks, "/tmp/quick", quick=True);'''

RUN = '''def run_all(work, quick, hours):
    """One worker per GPU. They share a job list, and each job is done once."""
    shutil.rmtree(f"{work}/_locks", ignore_errors=True)
    jobs, workers, t0 = study3.job_list(quick), [], time.time()
    for g in range(N_GPU):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": SRC + "/src",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false"}
        cmd = [sys.executable, "-u", "-m", "finnum.retrofit.study3", "--work", work, "--hours", str(hours)]
        log = open(f"{work}/log_gpu{g}.txt", "a")
        workers.append(subprocess.Popen(cmd + (["--quick"] if quick else []), env=env, stdout=log, stderr=log))
    seen = -1
    while True:
        running = any(w.poll() is None for w in workers)
        done = sum(study3.is_done(j, study3.Path(work)) for j in jobs)
        if done != seen:
            print(f"{(time.time() - t0) / 60:6.0f} min  {done}/{len(jobs)} jobs done", flush=True)
            seen = done
        if not running:
            break
        time.sleep(15)
    missing = [f"{j.name}/{j.method}" for j in jobs if not study3.is_done(j, study3.Path(work))]
    if missing:
        print("not finished:", missing)
        for f in sorted(glob.glob(f"{work}/log_gpu*.txt")):
            print(f"--- end of {f} ---\\n" + open(f, errors="replace").read()[-2500:])
    return missing

assert not run_all("/tmp/quick", True, 1), "The quick check failed. Copy the messages above and send them to Claude."
print("Quick check passed.")'''

cells = [md("""# FinNum Study 3: more seeds, longer training, and a copy test

The first run of Study 3 used one training seed and one short pass over the data. This notebook tests whether its
main result holds: replacing digits with a single number token took table lookup from 100% to 0%.

| Part | Question | Jobs |
|---|---|---|
| 1. Seeds | Does the result repeat? | 6 methods × 3 seeds |
| 2. Copy test | Can a model read back **one** encoded number, with no table to search? | 5 methods × 2 training sizes |
| 3. Longer training | Does more training fix lookup? | `text` and `fone`, 3 and 10 passes |

**How to run it on Kaggle**
1. In the right-hand panel, set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
2. Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**. You can close the tab.
3. When it finishes, open the version's **Output** tab and download **`study3_v2_results.zip`**.

It runs a quick check first and stops there if something is wrong. No new job starts after 9 hours. If some jobs are
left, add this notebook's own output with **Add Input** and run it again: finished jobs are skipped.

Keep this notebook **private**, because its output includes NSE prices."""),
    code(SETUP), md("## Data"), code(DATA), md("## Quick check (small, a few minutes)"), code(RUN),
    md("## Full run"), code('missing = run_all(OUT, False, hours=9)'),
    md("## Results"),
    code('''text = study3.report(OUT)
summary = f"{info}\\nunfinished jobs: {missing}\\n\\n{text}"
open(f"{OUT}/summary.txt", "w").write(summary)
print(summary)

# Everything needed for the paper, without the price file.
with zipfile.ZipFile("/kaggle/working/study3_v2_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{OUT}/**/*", recursive=True):
        if os.path.isfile(f) and os.path.basename(f) not in ("stocks.csv", "items.json") and "_locks" not in f:
            z.write(f, os.path.relpath(f, OUT))
print("\\nFINNUM_STUDY3_V2_DONE - download study3_v2_results.zip from the Output tab")''')]

if __name__ == "__main__":
    write(cells, "06_study3_more_runs_kaggle.ipynb")
