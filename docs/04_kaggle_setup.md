# Running the analyses on Kaggle

## Workflow
1. **GitHub:** the code lives in this repository.
2. **Kaggle:** a notebook clones the code and runs it.
3. **Results:** results and a short `summary.txt` are pushed back to the repository and interpreted.

Heavy processing therefore runs on Kaggle, and the development environment is used only for writing code and
interpreting results.

## One-time setup
1. **IBL account:** register at https://openalyx.internationalbrainlab.org/signup. IBL has announced that the
   shared public account will soon be disabled.
2. **Phone verification on Kaggle:** required to enable internet access in notebooks.
3. **Runner notebook (once):** create an empty notebook and paste the contents of
   `notebooks/kaggle_runner_cell.py` into **one cell**.
   - On every run, this cell pulls the latest code from GitHub (branch `main`) and executes the notebook named
     in the `STEP` variable.
   - For later steps, change only `STEP`.
4. **Notebook settings:**
   - **Internet:** On
   - **Accelerator:** None. No GPU is needed; the CPU (4 cores) is enough.
5. **Secrets** (Add-ons → Secrets; tick "Attached"):
   - `IBL_TOKEN`: REST API token from https://openalyx.internationalbrainlab.org/me (recommended).
     Alternatively set `IBL_USER` and `IBL_PASS`.
   - `GITHUB_TOKEN` (optional): only if the repository is private or results should be pushed directly.
     Create a fine-grained token with Contents: Read/Write on this repository only.
6. **Run All**

## Use of computing resources
| Stage | Kind of work | Parallelisation |
|---|---|---|
| 1. Download | network | 32 concurrent threads, direct download from the public IBL S3 bucket |
| 2. Model fitting | CPU | one process per core (all 4 cores), single-threaded BLAS to avoid oversubscription |
| 3. Summary | light | — |

Estimated time for the behavioural pilot: download about 5–15 minutes, fitting about 10 minutes on 4 cores, so
**one notebook is enough for the behavioural pilot.**

## Several notebooks in parallel (shards)
Scripts accept `--shard i --n-shards N` and split mice across N notebooks:
- **Notebook i:** set `SHARD = i` and `N_SHARDS = N` in the settings cell.
- **Merge:** in one notebook, add the other outputs with Add Input and run
  `03_summarize.py --results <folders>`.

This matters for the **neural stage** (spike data, several gigabytes), where each notebook processes a subset of
sessions or probes.

**Caution:** running 20 notebooks that all download from the IBL server at once may hit rate limits. At most
4–5 concurrent notebooks are recommended for downloads.

## Keeping data between runs
The contents of `/kaggle/working` are saved after **Save Version**. To avoid repeating downloads:
1. Create a New Dataset from the notebook output (e.g. `ibl-trials`).
2. In later notebooks, add it with Add Input and pass
   `--trials /kaggle/input/ibl-trials/all_trials.parquet`.
