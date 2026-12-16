# Kaggle runner: paste this ONE cell into an empty Kaggle notebook (once).
# Each run pulls the latest code from GitHub and executes the notebook named in STEP.
# For a new step, change STEP (and PARAMS if the step takes parameters, e.g. SHARD).
STEP = "04_neural_extract"
PARAMS = {"SHARD": 0, "N_SHARDS": 4}

import os, subprocess
from kaggle_secrets import UserSecretsClient
_s = UserSecretsClient()
for k in ("IBL_TOKEN", "IBL_USER", "IBL_PASS", "GITHUB_TOKEN"):
    try:
        os.environ[k] = _s.get_secret(k)
    except Exception:
        pass
REPO, BRANCH = "omidiz/learned-priors-mice", "main"
tok = os.environ.get("GITHUB_TOKEN", "")
url = f"https://{tok}@github.com/{REPO}.git" if tok else f"https://github.com/{REPO}.git"
subprocess.run(f"rm -rf /kaggle/working/runner && git clone -q --depth 1 -b {BRANCH} {url} /kaggle/working/runner",
               shell=True, check=True)
subprocess.run("pip install -q papermill", shell=True, check=True)
p = " ".join(f"-p {k} {v}" for k, v in PARAMS.items())
subprocess.run(f"papermill /kaggle/working/runner/notebooks/{STEP}.ipynb /kaggle/working/{STEP}_executed.ipynb "
               f"--log-output --cwd /kaggle/working {p}", shell=True, check=True)
