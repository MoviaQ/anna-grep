# Przegląd metod ewaluacji lokalizacji kodu (stan na 2026-12-03)

Notatka robocza, napisana prostym językiem. Nie jest zatwierdzona jako decyzja projektu. Decyzje trafiają do `DECISIONS.md` dopiero po akceptacji.

## Jak czytać te liczby

- Liczby pochodzą z prac, które czytałem przez pomocnicze agenty. Część plików PDF była nieczytelna, więc czytano wersje HTML. Przy każdej pracy zaznaczam, co przeczytano w całości, a co tylko w streszczeniu.
- Liczb z różnych prac **nie wolno porównywać wprost**. Każda praca ma inny budżet, inny zbiór zadań i inny sposób uruchamiania agenta.
- To wersje robocze (preprinty) z 2026 roku. Nie sprawdzałem, czy przeszły recenzję.
- Niczego nie uruchamiałem. To jest przegląd literatury, a nie wynik naszego egzaminu.

## 1. SWE-grep (blog Cognition, 2025-10-16): to, co sprawdziłem u źródła

| Co | Co napisano |
|---|---|
| Budżet | do 4 tur, w tym 3 tury szukania i 1 tura odpowiedzi. **Odpowiedź wlicza się w te 4 tury.** Do 8 równoległych wywołań na turę. |
| Narzędzia | ograniczony zestaw (`grep`, `read`, `glob`, ...), dla przenośności między systemami i bezpieczeństwa. Pełnej listy nie podano. |
| Zbiór | wewnętrzny, nieudostępniony: prawdziwe repozytoria, zapytania użytkowników, wzorzec z plikami i zakresami linii. |
| Metryka | ważone F1 plików i zakresów linii, czyli **F-β z β=0,5** (precyzja waży więcej niż kompletność). Sposób uśredniania nie jest podany. |
| Trening | uczenie ze wzmocnieniem (RL) wieloturowe, nagroda to średnia ważonego F1 dla plików i linii. Model bazowy nie jest podany. |
| Zastrzeżenie autorów | porównanie „nie ma być bardzo rygorystycznym benchmarkiem”. Wykresy są obrazkami, nie udało się ich odczytać. |

## 2. Prace o lokalizacji kodu

### CodeScout (arXiv 2603.17829), przeczytane w ok. 2/3

- **Dane treningowe:** SWE-Smith, 39 tys. zadań ze 128 repozytoriów. **Podział po repozytoriach**: żadne repo treningowe nie występuje w zbiorach testowych.
- **Egzamin:** SWE-bench Verified (500), Lite (300), Pro, tylko podzbiór Python (266).
- **Wzorzec z poprawki:** pliki, moduły i funkcje. **Poprawki tworzące lub usuwające pliki są odrzucane.** Pliki nie-Pythonowe są pomijane. Zakresów linii nie używają.
- **Metryka:** F1 na trzech poziomach (plik, moduł, funkcja), średnia po zadaniach.
- **Narzędzia:** terminal z ripgrepem i narzędzie do oddania wyniku. Budżet to 4–6 tur zależnie od modelu.
- **Trening:** RL (GSPO) na 8 kartach H100.
- **Wyniki na Verified (F1 plik / funkcja):** CodeScout-14B 68,57 / 40,32, CodeScout-4B 68,52 / 36,78. Claude Sonnet 4.5 w OpenHands: 82,01 / 61,78.
- **Wniosek dla nas:** modele 4B i 14B są wyraźnie poniżej modelu zamkniętego, zwłaszcza na poziomie funkcji (różnica ok. 25 punktów). To model 4B, czyli większy niż nasz limit.
- **Nierozstrzygnięte:** czy autorzy omawiają ryzyko kontaminacji (podsumowanie i tekst sobie przeczą). Ostatnia część artykułu nie została przeczytana.

### Small Agents with Semantic Search (arXiv 2610.05099), przeczytane w ok. połowie

To praca najbliższa naszemu projektowi, bo dotyczy modeli **1–1,7B**.

- **Modele:** Qwen3-1.7B, MiniCPM5-1B, LFM2.5-1.2B. Nauczyciel: DeepSeek-V4-Flash.
- **Zbiory:** SWE-bench Lite (300) i Multi-SWE-bench Flash (300 zadań, 24 repozytoria, 7 języków).
- **Wzorzec:** pliki i zakresy linii zmienione w poprawce, przed poprawką. Klasy i funkcje to definicje otaczające zmienione linie (tree-sitter, tylko Lite).
- **Metryka:** F1 plików, **puste odpowiedzi liczone jako zero**, średnia po zadaniach.
- **Budżet:** do 10 tur i 5 równoległych wywołań, kontekst 32 tys. tokenów. To inny budżet niż SWE-grep.
- **Wyniki (F1 plików, Lite / Flash):** Qwen3-1.7B bez treningu 18,75 / 12,38 (grep). Po SFT 55,09 / 28,62. Po SFT i RL **67,29 / 54,00** (colgrep). Qwen3-32B: 63,50 / 54,02.
- **Opóźnienie:** użycie wyszukiwania semantycznego skraca średni czas trajektorii o 44,1% na CPU. **Zużycia pamięci nie mierzyli** (nie znaleziono w tekście).
- **Rozbieżność do sprawdzenia:** streszczenie podaje 67,34 / 53,37 dla tego samego modelu, a Tabela 1 podaje 67,29 / 54,00.

### A²Agent (arXiv 2608.29831), tylko częściowo przeczytane

- **Nauczyciel:** Qwen3-30B-A3B-Instruct (model z otwartymi wagami). Zachowano **1410 trajektorii trafiających w wzorzec** z 2438 zadań SWE-Gym, czyli odpowiednik naszego pomysłu z odrzucaniem nieudanych ścieżek.
- **Trening:** SFT, potem RL. LoRA rank 16, modele 4B i 8B, 4 karty RTX Pro 6000.
- **Wyniki na Verified (F1 plik / moduł / funkcja):** A²Agent-8B 73,31 / 47,98 / 41,01. CodeScout-14B 68,57 / 50,88 / 40,32.
- **Ablacje (według streszczenia):** samo SFT 66,20 plik, pełny pipeline 73,31 plik.
- **Zastrzeżenie:** autorzy piszą o poprawie +1,58% względem poprzedniego najlepszego, a różnica średnich z Tabeli 1 wychodzi 0,84. Rozbieżność niewyjaśniona.

### SHERLOC (arXiv 2606.24820), przeczytane w ok. 2/3

- **Metryki:** poziom pliku (accuracy@1, recall@1) oraz **poziom fragmentu**: pokrycie, precyzja i „ciasność” zakresów linii.
- **Uwaga o funkcjach:** wcześniejsze prace oceniające na poziomie funkcji **odrzucały 26 z 300 zadań** SWE-bench Lite, bo poprawka nie miała funkcji ani klasy jako celu. SHERLOC zostawia wszystkie zadania.
- **Test kontaminacji:** po zamaskowaniu ścieżek plików w opisie błędu recall spadł z 81,27% do 79,96%. Przy samym tekście bez żadnych wskazówek wyniósł **57,86%**. Modele „wiedzą” o popularnych repozytoriach niezależnie od opisu.
- **Statystyka:** 3 ziarna, średnia ± odchylenie, korekta Holma przy wielu porównaniach.

### SWE-Explore (arXiv 2606.07297), przeczytane w ok. połowie

- **Zbiór:** 848 zadań, 10 języków, 203 repozytoria.
- **Skąd wzorzec:** **z udanych trajektorii agentów**, a nie z poprawki. Część wspólna linii, które przeczytały co najmniej dwa udane agenty, plus ręczna weryfikacja.
- **Metryki:** precyzja i recall na poziomie linii, nDCG przy budżecie linii (100, 300, 500), HitFile, czas do pierwszego użytecznego trafienia, efektywność kontekstu. Każdy system zwraca **5 uporządkowanych regionów**.
- **Główny wniosek:** metryki na poziomie pliku ukrywają różnice. Agenci ogólni trafiają w plik w ok. 64–68% przypadków, ale recall linii wynosi tylko 14–19%.
- **Związek z wynikiem końcowym:** efektywność kontekstu koreluje z odsetkiem rozwiązanych zadań (Pearson +0,950, podzbiór 150 zadań). BM25 dał 12,7% rozwiązanych zadań, a wzorcowy kontekst 59,7%.
- **Ograniczenie:** obejmuje tylko zadania rozwiązane przez przynajmniej jednego agenta.

### Agent Retrieval Bench (arXiv 2607.24882), PDF nieczytelny, użyto README i streszczenia

- 427 próbek z 25 repozytoriów. Zadania to pytania o pliki potrzebne **w następnym kroku**, a nie o pliki zmienione w poprawce.
- **Metryki:** MRR, Recall@20, wyniki przy budżetach tokenów (4–32 tys.) i miary wstrzymania się od odpowiedzi. Przedziałów ufności nie znaleziono.
- **Wyniki:** BM25 i prosty lexical najsłabsze, osadzenia (embeddings) i RepoMap lepsze.
- **Uwagi autorów:** zbiór jest niezrównoważony (88 z 345 próbek z jednego repozytorium). Licencje danych należą do projektów źródłowych.
- Kod ewaluatora jest na licencji MIT.

### Tylko z wyników wyszukiwania, nieotwarte

LocAgent (douczony Qwen2.5-Coder-32B, według streszczenia porównywalny z modelami zamkniętymi przy ok. 86% niższym koszcie), SweRank, CoSIL, OrcaLoca, RepoNavigator, MULocBench (niska dokładność na niższych poziomach), CORE-Bench, badanie ESEM 2026 na projektach w Javie. Nie czytałem ich w tej sesji.

## 3. Co to zmienia w naszym planie

Poniżej wnioski i propozycje, nie decyzje.

1. **Budżet (D-007).** SWE-grep liczy odpowiedź jako jedną z 4 tur. Nasz wpis zakłada 4 tury z narzędziami i dodatkowy krok odpowiedzi. Rozbieżność trzeba rozstrzygnąć: dopasować się do SWE-grep (3 tury szukania + 1 odpowiedź) albo zapisać różnicę i pokazać ją na wykresie.
2. **Metryka (D-006).** SWE-grep używa F-β z β=0,5, a nie zwykłego F1. Różnica jest tania do policzenia obu wariantów. Warto zdecydować, która jest główna.
3. **Limit odpowiedzi (D-015).** SWE-Explore używa 5 regionów i budżetów 100/300/500 linii. To dobry punkt odniesienia do naszych pomiarów, ale limit nadal ustalamy z naszych danych.
4. **Zadania z nowymi i usuwanymi plikami.** CodeScout po prostu je odrzuca. To prostsze niż nasz plan (usunięte pliki tylko na poziomie pliku). Przy kilkuset dostępnych zadaniach odrzucenie jest uzasadnione i łatwiejsze do zrozumienia i przetestowania.
5. **Wzorzec na poziomie regionu.** SHERLOC i Small Agents potwierdzają kierunek: zakresy linii i definicje otaczające zmiany. Zadań bez funkcji nie odrzucamy, bo SHERLOC wskazuje to jako błąd wcześniejszych prac.
6. **Statystyka.** Prace używają średniej po zadaniach, pustych odpowiedzi jako zero i kilku ziaren. Nasz plan (bootstrap sparowany, 3 ziarna) jest zgodny z praktyką, a część prac nie podaje przedziałów w ogóle.
7. **Kontaminacja.** SHERLOC pokazuje, że model uzyskuje 57,86% recallu bez żadnych wskazówek w opisie. Nasz tag `path_in_issue` jest krokiem w tym kierunku. Warto dodać wariant z zamaskowanymi ścieżkami.
8. **Trening.** Dwie prace pokazują duży zysk z RL względem samego SFT (Small Agents: 55,09 → 67,29 na Lite; A²Agent: 66,20 → 73,31 plików). Nasz plan zakłada tylko LoRA SFT. To prawdopodobnie zostawia dużą część poprawy. RL wymaga jednak GPU (8×H100 w CodeScout, 2×H100 w Small Agents według streszczenia). Cena i dostępność w naszym budżecie wymagają osobnego sprawdzenia.
9. **Skąd dane treningowe.** SWE-Smith (128 repozytoriów), SWE-Gym, SWE-rebench i SWE-Fixer. Nauczyciel z otwartymi wagami (Qwen3-30B-A3B, DeepSeek) jest sprawdzonym wyborem i omija problem regulaminów z D-010.
10. **Nowość pomysłu.** Praca Small Agents pokazuje, że modele 1–1,7B z treningiem osiągają na lokalizacji wynik zbliżony do modelu 32B z tej samej rodziny. Pomysł **nie jest niezbadany**. Luka, którą widać w literaturze: żadna z przeczytanych prac nie mierzyła RAM-u ani opóźnienia na laptopie konsumenckim, a opóźnienie zmierzono tylko w Small Agents. To jest miejsce, w którym nasz projekt może wnieść coś nowego.
11. **Założenie D-001.** Dane częściowo je wspierają: model 1,7B z RL dorównuje modelowi 32B z tej samej rodziny na Lite. **Nie dorównuje jednak modelom zamkniętym**: w CodeScout model 4B jest o ok. 13 punktów F1 plików poniżej Sonnet 4.5 na Verified (68,52 wobec 82,01), a na poziomie funkcji o ok. 25 punktów. Porównanie jest przybliżone (różne ustawienia).

## 4. Nie sprawdzone

- Brak odczytu Appendixów i końcowych sekcji kilku prac. Liczby oznaczone „według streszczenia” pochodzą ze streszczenia modelu, a nie z tekstu.
- Rozbieżności liczbowe w Small Agents i A²Agent nie zostały rozstrzygnięte.
- Definicji metryk SWE-Explore (efektywność kontekstu) nie odczytano w całości.
- Czy kod i wagi CodeScout, A²Agent i Small Agents są publiczne i na jakiej licencji. Nie sprawdzano.
- Ceny GPU i dostępność w naszych kredytach. Nie sprawdzano.
- Cytat zdania o ograniczonym zestawie narzędzi w SWE-grep potwierdzono tylko częściowo (jest skrócony), reszta zdania opisuje przenośność i bezpieczeństwo.

## 5. Źródła

- SWE-grep: https://cognition.com/blog/swe-grep
- CodeScout: https://arxiv.org/abs/2603.17829
- Small Agents with Semantic Search: https://arxiv.org/abs/2610.05099
- A²Agent: https://arxiv.org/abs/2608.29831
- SHERLOC: https://arxiv.org/abs/2606.24820
- SWE-Explore: https://arxiv.org/abs/2606.07297
- Agent Retrieval Bench: https://arxiv.org/abs/2607.24882 oraz https://github.com/eyuansu62/agent-retrieval-bench
- LocAgent: https://arxiv.org/abs/2503.09089
- SweRank: https://arxiv.org/abs/2505.07849
- CoSIL / OrcaLoca porównanie: https://arxiv.org/abs/2503.22424
- RepoNavigator: https://arxiv.org/abs/2512.20957
- MULocBench: https://arxiv.org/abs/2509.25242
- CORE-Bench: https://arxiv.org/abs/2606.11864
