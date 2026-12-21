# Treningi sft-v3 do sft-v5 (D-056)

- `dev-tune/`: przebiegi na 50 zadaniach `dev-tune` (model bez treningu i adaptery; nazwa pliku kończy się pierwszymi 8 znakami sha256 `adapter.gguf`).
- `heldout/`: przebiegi na 120 zadaniach SWE-Gym odłożonych z treningu; `gold.jsonl` to wzorzec tych zadań.
- `meta/`: `sft.meta.json` każdego treningu (dane, hiperparametry, wersje).
- `colab/`: skrypty uruchomione na Colabie (`colab_run*.sh`, `sft_finish.py` = cel tylko w turze `finish`).
- `pair.py`: tabela porównań z CI; `seen.py`: podział według plików widzianych w treningu; `beh.py`: wzorce użycia narzędzi; `heldout_run.py`, `devtune_run.py`, `queue.sh`: uruchomienie pomiarów.

Skrypty mają ścieżki z sesji, w której powstały (`<repo>`, `<scratchpad>`); to zapis tego, co uruchomiono, nie gotowe narzędzie.
