# Trzyma sesję, a po pobraniu wyników (plik /content/POBRANE) albo po 3 h wyłącza GPU.
import time
from pathlib import Path
from google.colab import runtime
end = time.time() + 3 * 3600
last = ""
while time.time() < end and not Path("/content/POBRANE").exists():
    marks = [x for x in Path("/content/run.log").read_text(errors="replace").splitlines() if x.startswith("===")]
    if marks and marks[-1] != last:
        last = marks[-1]
        print(last, flush=True)
    time.sleep(15)
print("wylaczam GPU", flush=True)
runtime.unassign()
