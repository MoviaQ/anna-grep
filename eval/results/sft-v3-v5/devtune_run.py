"""run_baseline na dev-tune z wynikami poza repozytorium."""
import subprocess, sys
from pathlib import Path
from anna_grep.harness import run_baseline as rb
code_root = rb.ROOT
rb.ROOT = Path(__file__).resolve().parent / "devtune"
rb.git_commit = lambda: subprocess.run(["git","rev-parse","HEAD"],cwd=code_root,capture_output=True,text=True,check=True).stdout.strip()
sys.exit(rb.main())
