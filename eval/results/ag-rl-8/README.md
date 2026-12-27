# AG-RL-8 i AG-RL-9: kroki 300 i 800 na zadaniach walidacyjnych

150 zadań `rebench_val`, MiniCPM5-2B `Q4_K_S`, Mac, `temperature=0`, `--grep-scope --grep-rank`, 2026-12-25. Tabela: `uv run python eval/results/ag-rl-8/compare.py`. Teksty modelu (`content`) usunięte, bo cytowały cudze zgłoszenia.

| | krok 300 | krok 800 | Δ [CI] |
|---|---|---|---|
| F1 plików | 0,739 | 0,767 | +0,028 [−0,011; +0,067] |
| F1 linii | 0,458 | 0,507 | +0,049 [+0,011; +0,087] |
| mediana czasu zadania | 24,7 s | 22,3 s | |
| tokeny / zadanie | 678 | 613 | |
| wywołania / zadanie | 12,4 | 8,2 | |

## Czemu walidacja rosła, a egzamin nie

Temperatura i kwantyzacja tego nie tłumaczą: przy ustawieniach egzaminu krok 800 dalej wygrywa na tych zadaniach w liniach. Zostają dwa wyjaśnienia, których ten pomiar nie rozdziela: kroki 300 → 800 poprawiły model głównie na zadaniach podobnych do treningowych (walidacja i większość treningu pochodzą ze SWE-rebench) albo krok 800, wybrany na tych 150 zadaniach, miał na nich trochę szczęścia.

## Co się wydłuża (AG-RL-8)

Po treningu część tur z narzędziami dochodzi do limitu 1024 tokenów i zostaje ucięta. W obejrzanych czterech takich turach kroku 800 model miał już pliki, ale zamiast odpowiedzieć zaczynał prozą rozwiązywać zgłoszenie.

| przebieg | zadania z uciętą turą | udział w tokenach |
|---|---|---|
| egzamin, bez treningu | 2% | 6% |
| egzamin, krok 300 | 13% | 27% |
| egzamin, krok 800 | 13% | 25% |
| walidacja, krok 300 | 13% | 25% |
| walidacja, krok 800 | 15% | 26% |

Pozostałe tury są krótkie: 99% ma mniej niż 490 tokenów. Propozycja do pomiaru: limit 512 tokenów na turę z narzędziami. To nie wyjaśnia całego spowolnienia: na egzaminie zadania bez uciętej tury też zajmują 30 s zamiast 17 s.

## Dwie poprawki na kroku 800 (2026-12-26)

Każda osobno wobec kroku 800 bez poprawki, te same 150 zadań.

| | bez poprawki | dopisek w prompcie (`--finish-now`) | limit 512 (`--tool-turn-tokens 512`) |
|---|---|---|---|
| F1 plików | 0,767 | 0,755, Δ −0,012 [−0,040; +0,015] | 0,761, Δ −0,007 [−0,023; +0,005] |
| F1 linii | 0,507 | 0,495, Δ −0,012 [−0,050; +0,026] | 0,496, Δ −0,011 [−0,028; +0,003] |
| tokeny / zadanie | 613 | 567, Δ −46 [−113; +23] | 536, Δ −77 [−107; −48] |
| zadania z uciętą turą | 22 | 22 | 27 |

Dopisek nie pomaga: ucięć jest tyle samo, a oszczędność tokenów niepewna. Limit pewnie zmniejsza liczbę tokenów (o ok. 13%), a straty trafności nie widać, choć małej nie da się wykluczyć. Dalej idzie limit.

Dwie z trzech awarii przy limicie zrobił sam limit: uciął `finish` w połowie i zadanie przepadało. Poprawka w `agent/loop.py`: takie ucięcie kosztuje turę, a model dostaje krok na samą odpowiedź. Liczby w tabeli są sprzed poprawki (pliki `-przed-poprawka`). Poprawka działa też bez limitu 512; we wcześniejszych wynikach dotyczyłaby jednego zadania egzaminu modelu bez treningu.

Czasów nie porównujemy, bo Mac był różnie obciążony.

## Pięć kroków z limitem 512 (2026-12-26)

Po poprawce, te same 150 zadań. Przy kroku 800 poprawka zmieniła tylko dwa zadania, te z uciętym `finish`.

| krok | F1 plików | F1 linii | tokeny / zadanie | zadania z uciętą turą | awarie |
|---|---|---|---|---|---|
| 300 | 0,738 | 0,459 | 581 | 25 | 2 |
| 500 | 0,771 | 0,499 | 697 | 42 | 1 |
| 800 | 0,770 | 0,499 | 537 | 27 | 1 |
| 1000 | 0,764 | 0,485 | 618 | 39 | 2 |
| 1200 | 0,782 | 0,537 | 807 | 65 | 0 |

Krok 1200 wobec 800: pliki +0,012 [−0,017; +0,041], linie +0,037 [+0,001; +0,077], tokeny +270 [+230; +311]. Dolny koniec przedziału linii jest tuż nad zerem, a porównujemy pięć kroków naraz, więc to jeszcze nie dowód. Do potwierdzenia na `dev-select` idą 1200 i 800 oraz model bez treningu. Krok 500 ma trafność jak 800, ale zużywa o 160 tokenów więcej.

## Potwierdzenie na `dev-select` (2026-12-26)

99 zadań nieużytych do wyboru kroku, 11 projektów, wszystkie trzy przebiegi z limitem 512. Tabela: `uv run python eval/results/ag-rl-8/compare_select.py`.

| | bez treningu | krok 800 | krok 1200 |
|---|---|---|---|
| F1 plików | 0,754 | 0,800 | 0,800 |
| F1 linii | 0,505 | 0,543 | 0,556 |
| tokeny / zadanie | 250 | 537 | 784 |
| mediana czasu zadania | 10,5 s | 23,0 s | 27,7 s |
| awarie | 0 | 1 | 0 |

- **Trening pomaga w plikach:** krok 800 wobec modelu bez treningu +0,045 [+0,010; +0,080], krok 1200 +0,046 [+0,006; +0,138].
- **W liniach poprawa niepewna:** +0,037 [−0,014; +0,096] i +0,050 [−0,036; +0,111].
- **Krok 1200 nie jest potwierdzony jako lepszy od 800:** pliki +0,001 [−0,038; +0,091], linie +0,013 [−0,081; +0,080], a zużywa o 247 tokenów więcej. Przy remisie wygrywa krok 800.
- **Koszt treningu:** krok 800 pisze ponad dwa razy więcej tokenów niż model bez treningu. Czasy są orientacyjne, bo Mac był różnie obciążony.

Przedziały są szerokie: 46 z 99 zadań to django, a projektów jest tylko 11. Losowanie po zadaniach zamiast po projektach daje te same wnioski.

F1 plików / linii w projektach (D-026):

| projekt (zadania) | bez treningu | krok 800 | krok 1200 |
|---|---|---|---|
| django (46) | 0,703 / 0,509 | 0,753 / 0,537 | 0,719 / 0,566 |
| sympy (14) | 0,833 / 0,421 | 0,833 / 0,548 | 0,857 / 0,579 |
| sphinx (9) | 0,667 / 0,550 | 0,741 / 0,439 | 0,889 / 0,616 |
| scikit-learn (7) | 0,810 / 0,694 | 0,857 / 0,711 | 0,810 / 0,428 |
| matplotlib (6) | 0,889 / 0,250 | 0,944 / 0,394 | 0,778 / 0,227 |
| xarray (5) | 0,833 / 0,663 | 0,833 / 0,718 | 0,833 / 0,694 |
| astropy (4) | 1,000 / 0,750 | 1,000 / 0,750 | 1,000 / 0,719 |
| pytest (4) | 0,750 / 0,481 | 1,000 / 0,459 | 1,000 / 0,639 |
| pylint (2) | 0,583 / 0,026 | 0,333 / 0,152 | 0,833 / 0,206 |
| seaborn (1) | 0,667 / 0,667 | 1,000 / 1,000 | 1,000 / 1,000 |
| requests (1) | 0,667 / 0,468 | 0,667 / 0,347 | 1,000 / 0,667 |

## Na czym się myli (AG-RL-9), krok 800

| wynik zadania | liczba |
|---|---|
| wszystkie pliki trafione dokładnie | 78 |
| pliki trafione częściowo | 47 |
| dobry plik, złe linie | 11 |
| żadnego dobrego pliku, choć był w wynikach narzędzi | 10 |
| żadnego dobrego pliku i nie pojawił się w wynikach | 4 |

Z 225 dobrych plików model pominął 77, z czego 40 było w wynikach jego narzędzi, a 37 nie. Połowa strat to więc wybór, a połowa wyszukiwanie.

## Nie sprawdzone

- Krok 1300 na Macu.
- Czy limit skraca czas zadania (potrzebny pomiar na przemian).
- Krok 800 z limitem na `fresh-extra`: egzamin był bez limitu.
- Jakie wzorce `grep` gubią 37 niewidzianych plików.
