# Pomiar na 206 świeżych zadaniach (D-058)

- `*-fresh*.predictions.jsonl` i `.meta.json`: przebiegi `rg`, `oracle-agent`, MiniCPM5-2B bez treningu i ColGrep-Agent-2B na podziale `fresh` (`eval/tasks/gold_fresh.jsonl`).
- `dev-tune/`: ColGrep-Agent-2B na 50 zadaniach `dev-tune`. MiniCPM5-2B na tych samych zadaniach: `../sft-v3-v5/dev-tune/`.
- `groups.json`: `repo_in_lighton_data` to zadania z projektów obecnych w SWE-rebench i SWE-Fixer (na nich uczono ColGrepa); `gold_path_in_statement` to zadania, w których opis podaje ścieżkę pliku z wzorca.
- `compare.py`: odtwarza liczby z D-058.

Pomiar: `anna_grep.harness.run_baseline --split fresh --system …`. Potrzebuje treści zgłoszeń z `eval/cache/fresh/problems.jsonl`. Tego pliku nie ma w repozytorium, bo to cudze teksty; `gold_fresh.meta.json` trzyma jego sha256. Ponowne uruchomienie `harness.fresh` nie odtworzy tych samych zadań, bo lista PR na GitHubie się zmienia, więc kopię pliku trzeba zachować.

`-dirty` w meta: przebiegi zrobiono przed commitem tego kodu. Czasów nie porównujemy, bo Mac był obciążony.
