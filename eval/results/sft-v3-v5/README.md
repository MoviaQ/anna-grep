# Treningi sft-v3 do sft-v5 (D-056)

- `dev-tune/`: przebiegi na 50 zadaniach `dev-tune`; nazwa pliku kończy się pierwszymi 8 znakami sha256 `adapter.gguf` (bez `-lora-` to model bez treningu).
- `heldout/`: przebiegi na 120 zadaniach SWE-Gym odłożonych z treningu. `gold.jsonl` to wzorzec tych zadań, `gold-file-in-training.json` to zadania, których plik wzorca był w odpowiedziach treningowych.
- `meta/`: `sft.meta.json` każdego treningu (dane, hiperparametry, wersje).
- `compare.py`: odtwarza liczby z D-056.

Pomiary: `anna_grep.harness.run_baseline --system agent --split dev-tune --model minicpm5-2b-q4_k_s --lora <adapter.gguf>`. Dla zadań odłożonych podmieniono plik wzorca na `heldout/gold.jsonl` i źródło opisów na `swegym`.

Treningi: `anna_grep.train.sft --epochs … --lr …` (wartości w `meta/`). W `sft-v4-*` podmieniono `sft.masked_turns` tak, żeby maskował wszystkie tury asystenta oprócz ostatniej (`finish`); `masked_turns` w meta to pokazuje.
