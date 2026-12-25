# AG-RL-3: model przed treningiem, po 300 i po 800 krokach GRPO

Etap 2 (kroki 300 → 1300) jest opisany w sekcji „Etap 2: krok 800” niżej. Wynik w skrócie: krok 800 nie jest lepszy od kroku 300 w wersji produktowej.

MiniCPM5-2B `Q4_K_S`, ten sam Mac (12 rdzeni, Metal), `temperature=0`, narzędzia `--grep-scope --grep-rank` (D-062), kod `ca62cd4`. Oba przebiegi w nocy 2026-12-24, jeden po drugim. Adapter: `ag-rl-3-300.gguf`, sha256 `d8aa9ad6…b44a0f`, 50 MB, poza gitem.

## Egzamin `fresh-extra` (407 zadań, 173 projekty)

Żaden projekt z testu nie występuje w `rl_mixed.jsonl` (1234 projekty treningowe) ani w `rebench_val.jsonl` (porównanie po nazwie repozytorium). Δ parami, 95% CI z losowania całych projektów. Tabela: `uv run python eval/results/ag-rl-3/compare.py`.

| | przed | po 300 krokach | Δ [CI] | lepiej / gorzej |
|---|---|---|---|---|
| F1 plików | 0,627 | 0,697 | **+0,070 [+0,046; +0,094]** | 104 / 28 |
| F1 linii | 0,397 | 0,482 | **+0,086 [+0,058; +0,114]** | 188 / 69 |
| F1 plików, 1 plik (241) | 0,694 | 0,770 | +0,076 [+0,044; +0,109] | 52 / 10 |
| F1 linii, 1 plik | 0,464 | 0,564 | +0,100 [+0,061; +0,142] | 101 / 34 |
| F1 plików, 2–5 plików (166) | 0,528 | 0,590 | +0,062 [+0,032; +0,094] | 52 / 18 |
| F1 linii, 2–5 plików | 0,299 | 0,364 | +0,065 [+0,027; +0,101] | 87 / 35 |
| awarie | 10 | 4 | | |
| mediana czasu zadania | 17,3 s | 31,0 s | | |
| tokeny modelu / zadanie | 354 | 721 | | |

**Wynik: model po treningu jest lepszy w wersji produktowej.** Wszystkie przedziały są powyżej zera.

**Koszt: jest wolniejszy.** Pisze około dwa razy więcej tokenów, a silnik liczył wolniej (61 zamiast 72 tokenów/s). Nie rozdzielono, ile z tego to osobno dołączony adapter, a ile obciążenie Maca.

## Walidacja w trakcie treningu (Colab A100, bf16)

150 zadań z osobnych projektów po 2 próby, temperatura 0,8. Trening trwał 14 469 s, szczyt pamięci karty 27,73 GB.

| krok | F1 plików | F1 linii | awarie na 300 |
|---|---|---|---|
| 0 | 0,725 | 0,413 | 3 |
| 100 | 0,740 | 0,418 | 5 |
| 200 | 0,737 | 0,435 | 1 |
| 300 | 0,756 | 0,463 | 1 |

Krok 300 wobec 0: pliki +0,030 [−0,005; +0,072], linie +0,050 [+0,020; +0,080].

## Etap 2: krok 800

Egzamin 2026-12-25, te same zadania, narzędzia i ustawienia, kod `082ad29` (harness bez zmian od `ca62cd4`). Adapter: `ag-rl-3-800.gguf`, sha256 `72ec2409…dab2c`, 50 MB, poza gitem. Krok 800 wybrany przed egzaminem, na podstawie walidacji.

| `fresh-extra`, 407 zadań | przed | 300 | 800 | 800 wobec 300, Δ [CI] | lepiej / gorzej |
|---|---|---|---|---|---|
| F1 plików | 0,627 | 0,697 | 0,679 | −0,018 [−0,039; +0,003] | 45 / 66 |
| F1 linii | 0,397 | 0,482 | 0,479 | −0,003 [−0,027; +0,021] | 111 / 117 |
| F1 linii, 1 plik (241) | 0,464 | 0,564 | 0,542 | −0,023 [−0,055; +0,009] | 50 / 60 |
| F1 linii, 2–5 plików (166) | 0,299 | 0,364 | 0,389 | +0,026 [−0,005; +0,056] | 61 / 57 |
| awarie | 10 | 4 | 10 | | |
| mediana czasu zadania | 17,3 s | 31,0 s | 32,0 s | | |
| tokeny modelu / zadanie | 354 | 721 | 624 | | |
| wywołania narzędzi / zadanie | 8,5 | 12,8 | 9,2 | | |
| tokeny/s przy pisaniu | 71,7 | 60,7 | 56,6 | | |

Krok 800 jest pewnie lepszy od modelu bez treningu: pliki +0,053 [+0,025; +0,079], linie +0,083 [+0,055; +0,110]. **Dodatkowej korzyści z kroków 300 → 800 egzamin nie pokazuje.**

Walidacja w treningu pokazywała co innego (150 zadań, po 2 próby, temperatura 0,8):

| krok | F1 plików | F1 linii | nagroda | tokeny |
|---|---|---|---|---|
| 300 | 0,756 | 0,463 | 0,609 | 343 |
| 800 | 0,783 | 0,526 | 0,654 | 428 |
| 900 | 0,771 | 0,525 | 0,648 | 438 |
| 1000 | 0,767 | 0,515 | 0,641 | 512 |
| 1100 | 0,786 | 0,518 | 0,652 | 624 |
| 1200 | 0,778 | 0,538 | 0,658 | 682 |
| 1300 | 0,783 | 0,528 | 0,655 | 724 |

Przyczyna rozjazdu nie jest znana. Walidacja różni się od egzaminu trzema rzeczami naraz: zadaniami (SWE-rebench, jak większość treningu), temperaturą (0,8 zamiast 0) i precyzją modelu (bf16 zamiast `Q4_K_S`). Krok 800 był też wybrany po wyniku walidacji, więc ten wynik jest zawyżony.

Ok. 7 pierwszych minut egzaminu kroku 800 szło równolegle z innym obciążającym procesem, więc czasy początkowych zadań mogą być zawyżone.

## Nie sprawdzone

- Dlaczego walidacja rosła, a egzamin nie.
- Kroki 900–1300 na egzaminie. Celowo: `fresh-extra` nie służy do wybierania kroku.

- Szybkość z adapterem wtopionym w plik modelu.
- Powtórka treningu z innym ziarnem: to wynik jednego przebiegu.

## Dane

Z przebiegów usunięto teksty modelu (`content`), bo cytowały cudze zgłoszenia. Do ponownego uruchomienia podziału `fresh-extra` potrzebny jest `eval/cache/fresh/problems_extra.jsonl` (poza gitem).
