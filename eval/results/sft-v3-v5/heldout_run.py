"""run_baseline na 120 odłożonych zadaniach SWE-Gym: te same ustawienia, inny plik zadań."""
import subprocess, sys
from pathlib import Path
from anna_grep.harness import run_baseline as rb
code_root = rb.ROOT
rb.ROOT = Path(__file__).resolve().parent / "heldout"
orig = rb.problem_statements
rb.problem_statements = lambda key: orig("swegym")
rb.git_commit = lambda: subprocess.run(["git","rev-parse","HEAD"],cwd=code_root,capture_output=True,text=True,check=True).stdout.strip()+"+heldout"
sys.exit(rb.main())
