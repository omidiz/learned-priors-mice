"""Commit files under results/ and push them to the working branch, retrying on races.

Several Kaggle notebooks may push to the same branch at the same time; each retry
re-bases the commit on the latest remote state (new files only, so no conflicts).

Usage (from the repo root, inside a notebook):
    python scripts/push_results.py --branch BRANCH --message "..." results/neural
"""
import argparse
import subprocess
import time


def sh(cmd, check=True):
    return subprocess.run(cmd, shell=True, check=check, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--branch", required=True)
    ap.add_argument("--message", required=True)
    ap.add_argument("--retries", type=int, default=8)
    args = ap.parse_args()
    sh("git config user.name 'Hossein Omidi'")
    sh("git config user.email '343078013+omidiz@users.noreply.github.com'")
    for k in range(args.retries):
        sh(f"git fetch -q --depth 1 origin {args.branch}")
        sh("git reset -q --mixed FETCH_HEAD")  # index = latest remote tree; only `paths` are added on top
        sh("git add -f " + " ".join(args.paths))
        if not sh("git diff --cached --quiet", check=False).returncode:
            print("nothing to push")
            return
        sh(f"git commit -q -m '{args.message}'")
        r = sh(f"git push -q origin HEAD:{args.branch}", check=False)
        if r.returncode == 0:
            print("pushed to GitHub")
            return
        print(f"push rejected (attempt {k + 1}), retrying:", r.stderr.strip()[:200])
        sh("git reset -q --soft HEAD~1")
        time.sleep(5 + 5 * k)
    raise SystemExit("push failed")


if __name__ == "__main__":
    main()
