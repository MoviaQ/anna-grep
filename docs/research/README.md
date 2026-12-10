# Research

Notatki z przeglądu literatury i rynku. To materiał roboczy: liczby z cudzych źródeł są oznaczone poziomem pewności (pierwotne, deklaracja, wtórne, szacunek), a decyzje zapadają w [`DECISIONS.md`](../../DECISIONS.md), nie tutaj.

| Data | Temat | Raport | Notatki źródłowe |
|---|---|---|---|
| 2026-12-03 | Metody ewaluacji lokalizacji kodu | [eval-methods-2026-12.md](eval-methods-2026-12.md) | — |
| 2026-12-03 | Mały model lokalizacji kodu: trening, dane, architektura, Apple Silicon, ewaluacja, koszty | [raport](2026-12-03-maly-model-lokalizacji/raport.md) | [notatki](2026-12-03-maly-model-lokalizacji/notatki/) |
| 2026-12-04 | Subagenty wyszukiwania, opłacalność, nowe modele bazowe, kierunki „czegoś nowego” | [raport](2026-12-04-subagenty-i-modele-bazowe/raport.md) | [notatki](2026-12-04-subagenty-i-modele-bazowe/notatki/) |
| 2026-12-04 | Trzecia perspektywa: benchmarki po lutym 2026, metryka linii a naprawa, pamięć/KV, MCP 2026-07-28, bezpieczeństwo | [raport](2026-12-04-trzecia-perspektywa/raport.md) | — |
| 2026-12-07 | Synteza: nowe dowody o konwersji małych modeli, trening ColGrep, SWE-Explore/ContextBench, prefill na Apple Silicon, bezpieczeństwo uprawnień | [raport](2026-12-07-synteza/raport.md) | — |
| 2026-12-10 | Post-trening na HF: GRPO, `GRPOTrainer` z `environment_factory`, OpenEnv, FineEnvs, RL dla lokalizacji kodu, darmowe dane SFT, koszty bez budżetu na GPU | [raport](2026-12-10-post-trening-hf/raport.md) | — |

Uwaga: raport z 2026-12-04 koryguje raport z 2026-12-03 (m.in. model bazowy ColGrep-Agent-2B to MiniCPM5-2B, a Qwen3-1.7B nie jest już wyborem z góry). Przy sprzecznościach obowiązuje nowszy raport. Raport „Trzecia perspektywa” nie zastępuje dwóch poprzednich — czyta je jako recenzent i dodaje warstwy, których w nich nie było; jego rekomendacje są propozycjami do decyzji, nie zmianami w `DECISIONS.md`.
