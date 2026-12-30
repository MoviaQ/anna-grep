# DECISIONS

Dziennik decyzji projektu Fast Context. Każdy wpis ma status:

- **Przyjęte**: właściciel projektu zdecydował.
- **Propozycja**: rekomendacja z planu, jeszcze nie zatwierdzona.
- **Otwarte**: czeka na odpowiedź.

Wpis zmieniamy tylko przez dopisanie nowego wpisu ze starszym numerem w polu „zastępuje”.

---

## D-001: Założenie robocze o rozmiarze modelu

- **Data:** 2026-12-03
- **Status:** Przyjęte
- **Decyzja:** Zakładamy, że model mieszczący się w niewielkiej pamięci (ok. 1–1,5 GB RAM) może dorównać większym modelom na zadaniu „znajdź w repozytorium kod potrzebny do zadania”. Cel jest ambitny i przyjmujemy go świadomie.
- **Warunek:** Ewaluacja musi być w stanie pokazać, że założenie się nie spełnia. Wynik publikujemy niezależnie od tego, jak wypadnie.
- **Powód:** Zadanie jest wąskie (lokalizacja kodu, bez pisania poprawek), a ciężką pracę wykonują narzędzia (ripgrep, BM25). Mały model tylko planuje wyszukiwania i filtruje wyniki.
- **Do zrobienia:** przeczytać LocAgent, artykuł o destylacji agentów i Agent Retrieval Bench, zanotować, jakie liczby uzyskali autorzy i czym je osiągnęli. Dopiero to pokaże, jak daleko jest realne „bez straty”.

## D-002: Sprzęt referencyjny

- **Data:** 2026-12-03
- **Status:** Przyjęte (stwierdzony fakt)
- **Decyzja:** Pomiary opóźnienia i pamięci wykonujemy na MacBooku Pro z układem M2 Pro i 16 GB RAM. Przy każdej liczbie podajemy sprzęt.
- **Uwaga:** Wyniki z chmury (GPU) nie trafiają na ten sam wykres opóźnienia.

## D-003: Limit pamięci modelu

- **Status:** Otwarte
- **Pytanie:** 1 GB czy 1,5 GB RAM (model plus kontekst)? Osobny limit rozmiaru pliku do pobrania.
- **Skutek wyboru:** przy 1,5 GB mieszczą się modele do ok. 1,5–2B w 4 bitach, ale odpada część komputerów z 8 GB RAM.

## D-004: Rola większych modeli

- **Status:** Propozycja
- **Decyzja:** Modele ponad limit z D-003 (np. 7–8B lokalnie, mały model z API) występują wyłącznie jako punkt odniesienia i są oznaczone na wykresie „poza limitem, tylko porównanie”. Produktem jest model w limicie.

## D-005: Zbiór zadań

- **Status:** Propozycja, rozmiar otwarty
- **Źródło:** SWE-bench Verified, tylko Python, losowanie warstwowe po repozytoriach (najwyżej 4–5 zadań z jednego).
- **Podział:** dev (do strojenia) i test (zamknięty). Rekomendacja: dev 30, test 100. Na pierwszy tydzień wystarczy mniejszy zbiór, ale kod nie zakłada liczby zadań.
- **Zasada:** zbiór treningowy pochodzi z innych repozytoriów niż dev i test.
- **Otwarte:** czy Python na start odpowiada, czy codzienna praca odbywa się głównie w innym języku.

## D-006: Odpowiedź wzorcowa i punktacja

- **Status:** Propozycja
- **Wzorzec:** pliki i regiony (funkcja lub klasa otaczająca zmienione linie) ze starej strony gold patcha. Pomijamy testy, dokumentację i nowe pliki. Usunięte pliki liczą się tylko na poziomie pliku.
- **Główne miary:** F1 plików oraz kompletność linii przy limicie wyjścia.
- **Limit wyjścia:** wspólny dla wszystkich systemów. Wartość wyznaczamy z pomiaru na prawdziwych danych, patrz D-015. Liczby 10 plików i 300 linii z wcześniejszego szkicu były zgadywane i nie obowiązują.
- **Agregacja:** średnia po zadaniach, przedziały ufności bootstrapem.

## D-007: Budżet i jego egzekwowanie

- **Status:** Propozycja
- **Decyzja:** Do 4 tur z narzędziami i do 8 wywołań na turę, potem jeden krok tylko-odpowiedź. Budżet egzekwuje wspólny program, a nie prompt. Nadmiarowe wywołania są odrzucane i zapisywane. Współczynnik naruszeń raportujemy.
- **Wspólne dla wszystkich:** te same narzędzia i te same limity wyniku.

## D-008: Platforma i program do uruchamiania modelu

- **Status:** Otwarte
- **Pytanie:** tylko macOS czy też Linux. Wybór między MLX (tylko Apple) a llama.cpp (też Linux) zależy od odpowiedzi.

## D-009: Licencja repozytorium

- **Data:** 2026-12-03
- **Status:** Przyjęte
- **Decyzja:** MIT. Kod jest publiczny, a w pliku `LICENSE` stoi `Copyright (c) 2026 Maciej Klimczyk (MoviaQ)`.
- **Powód:** MIT jest bardzo swobodna, a jednocześnie wymaga zachowania informacji o autorze w kopiach kodu.
- **Zakres:** licencja dotyczy kodu w repozytorium. Wagi wytrenowanego modelu dostaną osobną licencję, zgodną z licencją modelu bazowego (patrz D-010).

## D-010: Nauczyciel do generowania ścieżek

- **Status:** Otwarte (do sprawdzenia przed treningiem)
- **Warunek wstępny:** przed wyborem nauczyciela sprawdzić regulamin dostawcy, bo wiele z nich zabrania uczenia własnych modeli na wyjściach ich modeli. Alternatywa: model z otwartymi wagami i licencją, która na to pozwala. Policzyć koszt (tokeny na tysiące ścieżek).
- **Dodatkowo:** licencja modelu bazowego przenosi się na douczone wagi (np. ograniczenia komercyjne lub obowiązek wzmianki). Sprawdzić przy wyborze modelu bazowego. Zapisać też, z jakich źródeł pochodzą dane treningowe, i ich licencje.

## D-011: Nazwa projektu

- **Data:** 2026-12-03
- **Status:** Przyjęte
- **Decyzja:** Projekt nazywa się `anna-grep`. Repozytorium: `MoviaQ/anna-grep`, publiczne.
- **Uwagi:** nazwa projektu (repo, serwer MCP, pakiet) i nazwa modelu (np. na Hugging Face) mogą być osobne. Dostępność nazwy sprawdzono na PyPI i npm (wolne, stan z 2026-12-03). Na GitHubie i Hugging Face nie sprawdzono.

## D-012: Menedżer pakietów

- **Data:** 2026-12-03
- **Status:** Przyjęte (pod warunkiem potwierdzenia Pythona jako języka na start, patrz D-005)
- **Decyzja:** `uv`. Podejście „AI first”: jedna konfiguracja (`pyproject.toml`), powtarzalne środowisko, jedno polecenie na instalację, testy i lint.

## D-013: Format odpowiedzi agenta

- **Data:** 2026-12-03
- **Status:** Przyjęte
- **Decyzja:** Odpowiedź to lista `{path, start_line, end_line}` posortowana od najważniejszej pozycji. **Bez treści kodu**: model nie przepisuje kodu, bo mógłby go przekręcić i kosztowałoby to tokeny.
- **Walidacja robi program, nie model:** plik musi istnieć, zakres musi mieścić się w pliku. Błędną pozycję odrzucamy i zapisujemy jako błąd. Nie poprawiamy jej po cichu.
- **Później (serwer MCP):** serwer może dopisywać prawdziwy kod z dysku do współrzędnych zwróconych przez model. Egzamin punktuje tylko współrzędne.
- **Pominięte na start:** opisy „dlaczego” przy pozycjach (więcej tokenów i większe ryzyko zmyślania, niepunktowane).

## D-014: Miary pomocnicze (tabela, nie główny wykres)

- **Data:** 2026-12-03
- **Status:** Przyjęte
- **Decyzja:** Od pierwszego przebiegu logujemy: liczbę użytych tur (mediana i rozkład), wywołania na turę (mediana i rozkład), łączną liczbę wywołań, współczynnik naruszeń budżetu, odsetek niepoprawnych lub pustych odpowiedzi oraz turę, w której wyniki narzędzi po raz pierwszy zawierają plik z wzorca.
- **Zastrzeżenie:** „zobaczył plik” to nie to samo co „zwrócił go w odpowiedzi”. To miara uzupełniająca recall, a nie jego zamiennik. Główny wykres zostaje przy F1 plików, recallu linii, czasie i RAM.
- **Powód logowania od początku:** dopisanie po fakcie wymagałoby powtórzenia przebiegów.

## D-015: Limit odpowiedzi, ucięcie i błędy modelu

- **Data:** 2026-12-03
- **Status:** Przyjęte (poza punktami oznaczonymi jako otwarte)
- **Limit z danych:** wartość limitu (pliki i linie) wyznaczamy z pomiaru wielkości wzorców w SWE-bench Verified, szukając równowagi między mieszczeniem typowych zadań a ochroną kontekstu głównego agenta. Pomiar i wynik trafiają do tego wpisu.
- **Ucięcie jest jawne:** gdy odpowiedź przekracza limit, wynik zawiera `truncated: true` i informację, ile pominięto. Kolejność wg ważności sprawia, że giną pozycje najmniej ważne. W produkcie limit jest konfigurowalny. W egzaminie jest jednakowy dla wszystkich systemów.
- **Rola pomocnika:** wskazuje, gdzie patrzeć, a nie co zmienić. Przy dużych zmianach główny agent może zapytać ponownie.
- **Ograniczenie zbioru:** egzamin obejmuje zadania z 1–5 plikami w wzorcu, więc nie mierzy dużych refaktorów. Opisać w README.
- **Zmyślanie, kontrola strukturalna (do sprawdzenia na egzaminie):** model może zwrócić tylko zakresy, które faktycznie zobaczył w wynikach narzędzi. Skutek (utrata poprawnych, ale niewidzianych plików) mierzymy, zanim zasadę włączymy na stałe.
- **Awaria modelu:** zwracamy jawny status `{"status": "failed", "reason": "..."}`. Nie uruchamiamy po cichu zastępczego wyszukiwania. W egzaminie awaria liczy się jako zero i zadanie nie jest wykluczane ze średniej.
- **Otwarte:** czy po awarii wywołać większy model, żeby próbował naprawić wynik. Nie decydujemy teraz, wrócimy po pierwszych pomiarach.

## D-016: Ograniczony zestaw narzędzi agenta

- **Data:** 2026-12-03
- **Status:** Przyjęte
- **Decyzja:** Model dostaje wyłącznie ograniczony zestaw narzędzi tylko do odczytu: `grep` (ripgrep), `glob` i `read`. Bez dowolnych poleceń powłoki.
- **Powód:** bezpieczeństwo (model nie może wykonać ani zmienić niczego poza odczytem) i przenośność między systemami, w tym Windows.
- **Źródło pomysłu:** zdanie z bloga SWE-grep podane przez właściciela projektu. Nie zweryfikowałem go w źródle.
- **Do zrobienia:** narzędzia ograniczone do katalogu repozytorium (sprawdzanie ścieżek, żeby `../` nie wychodziło poza repo), z limitami wyniku. Test: próba odczytu pliku poza repo jest odrzucana.
- **Uwaga:** przenośność narzędzi to nie to samo co przenośność modelu. Czy model działa na Windows, zależy od D-008 (MLX nie działa na Windows).

## D-017: Język na start

- **Data:** 2026-12-04
- **Status:** Przyjęte
- **Zastępuje:** punkt „Otwarte” w D-005
- **Decyzja:** Zaczynamy od Pythona: zbiór zadań to pythonowe repozytoria z SWE-bench Verified, a regiony w gold wyznaczamy parserem Pythona. Inne języki dopiero po pierwszych wynikach.
- **Skutek:** warunek w D-012 jest spełniony, więc `uv` obowiązuje bez zastrzeżeń.

## D-018: Platformy

- **Data:** 2026-12-04
- **Status:** Przyjęte (platformy); Propozycja (program do uruchamiania modelu)
- **Zastępuje:** D-008
- **Decyzja:** Celujemy w macOS (Apple Silicon) i Linux. Windows nie jest celem na start.
- **Skutek:** MLX działa tylko na Macu, więc wspólnym programem do uruchamiania modelu powinien być llama.cpp (format GGUF, działa na obu systemach). MLX zostaje jako opcja przyspieszenia na Macu, jeśli pomiar pokaże zysk. Ta część czeka na zatwierdzenie.
- **Pomiary:** liczby opóźnienia nadal podajemy dla M2 Pro (D-002). Wyniki z Linuksa trafiają do osobnej tabeli.

## D-019: Limit pamięci

- **Data:** 2026-12-04
- **Status:** Przyjęte
- **Zastępuje:** D-003
- **Decyzja:** Limit 1,5 GB dotyczy pliku wag po kwantyzacji. Szczytowy ślad pamięci całego procesu (wagi plus kontekst) mierzymy i raportujemy osobno, ale nie jest on limitem.
- **Powód:** sam proces przy dłuższym kontekście zajmuje kilka razy więcej niż plik wag (szacunek z researchu: Qwen3-1.7B przy 16 tys. tokenów około 3,5–4 GB), więc limit procesu 1,5 GB wykluczyłby wszystkie modele.

## D-020: Budżet tur

- **Data:** 2026-12-04
- **Status:** Przyjęte
- **Zastępuje:** D-007 (status Propozycja → Przyjęte, treść bez zmian)
- **Decyzja:** Do 4 tur z narzędziami i do 8 wywołań na turę, potem jeden krok tylko-odpowiedź. Budżet egzekwuje program.
- **Powód:** krótsza trajektoria to szybsza odpowiedź, a czas decyduje o opłacalności. ColGrep-Agent-2B ma 10 tur. Budżet zwiększymy tylko wtedy, gdy pomiary pokażą, że 4 tury za mało.
- **Uwaga:** SWE-grep liczy 4 tury łącznie z odpowiedzią (3 szukania + 1 odpowiedź). Nasz budżet daje 4 tury szukania plus odpowiedź, więc przy porównaniach z SWE-grep trzeba to zaznaczać.

## D-021: Główna metryka

- **Data:** 2026-12-04
- **Status:** Przyjęte
- **Uzupełnia:** D-006
- **Decyzja:** Główną metryką jest F1 plików, bo trafne pliki najbardziej pomagają głównemu agentowi. Precyzję i kompletność plików raportujemy osobno. Metryki linii (F1 linii, pokrycie, ciasność) są drugą osią wykresu i miejscem, w którym chcemy się wyróżnić na tle rywali.
- **Zastrzeżenie:** to, co naprawdę pomaga głównemu agentowi, rozstrzygnie dopiero test end-to-end (główny agent z anna-grep i bez niego: koszt, czas, trafność). Jeśli ten test pokaże, że ważniejsza jest inna miara (np. kompletność plików albo linie), wracamy do tej decyzji.
- **Źródła napięcia:** ContextBench wskazuje, że agenci lepiej korzystają z wyższej kompletności. SHERLOC pokazuje, że błędne wskazania obniżają skuteczność, co przemawia za precyzją. F1 waży obie tak samo.

## D-022: Główny punkt odniesienia

- **Data:** 2026-12-04
- **Status:** Przyjęte
- **Uzupełnia:** D-004
- **Decyzja:** Głównym rywalem jest ColGrep-Agent-2B (LightOn, Apache-2.0), mierzony w Q8 (tak jak go wydano) i w Q4 (w naszym limicie), w naszym harnessie na tych samych zadaniach. Liczby z jego karty traktujemy jako deklarację autorów, nie jako fakt. Modele frontier służą tylko jako sufit.
- **Pozostałe ramiona porównania:** sam `rg`, CodeScout-1.7B, nasz model bazowy bez treningu.

## D-023: Wybór modelu bazowego

- **Data:** 2026-12-04
- **Status:** Przyjęte
- **Decyzja:** Model bazowy wybieramy w konkursie, a nie z góry. Kandydaci: Qwen3-1.7B, MiniCPM5-2B i Qwen3.5-2B, plus jeden mniejszy model jako kontrola (MiniCPM5-1B albo LFM2.5-1.2B). Wszystkie bez treningu, w Q4, na 100 zadaniach, w naszym harnessie z budżetem z D-020.
- **Kryteria, w tej kolejności:** F1 plików, metryki linii, odsetek błędów formatu, czas na M2 Pro, licencja (D-010).
- **Odrzucone:** Gemma 4 E2B. W Q4 waży około 3,1 GB, czyli ponad limit z D-019.
- **Ryzyko:** rozmiar MiniCPM5-2B w Q4 to szacunek (około 1,4 GB), na granicy limitu. Sprawdzamy go przed konkursem.

## D-024: Program do uruchamiania modelu

- **Data:** 2026-12-04
- **Status:** Przyjęte
- **Zastępuje:** część „Propozycja” w D-018
- **Decyzja:** Wspólnym programem do uruchamiania modelu jest llama.cpp (pliki GGUF), na macOS i na Linuksie. Wszystkie pomiary jakości i czasu robimy na nim. MLX to tylko opcja przyspieszenia na Macu, dodawana wyłącznie wtedy, gdy pomiar pokaże zysk przy tej samej jakości.
- **Powód:** jeden format i jeden program na obu platformach, a ColGrep-Agent-2B też jest wydany jako GGUF, więc porównanie odbywa się na tym samym silniku.

## D-025: Trafienie w linie

- **Data:** 2026-12-07
- **Status:** Przyjęte
- **Uzupełnia:** D-006, D-021
- **Decyzja:** Hybryda. **Kompletność** linii liczymy względem jednostek wzorca ze starej strony gold patcha: każda zmieniona lub usunięta linia to jedna jednostka, a każde miejsce samego dopisania to też **jedna** jednostka, trafiona, gdy odpowiedź zawiera linię tuż przed miejscem wstawienia albo tuż po nim. **Precyzję** liczymy względem regionu: najmniejszej funkcji lub metody (z dekoratorami) w wersji `base_commit`, w której leży jednostka, wyznaczonej przez `ast`. Zwrócone linie w regionie nie są błędem, linie poza regionem są. F1 linii to średnia harmoniczna obu. Osobno raportujemy ciasność.
- **Powód poprawki „dopisanie = 1 jednostka”:** bez niej każde dopisanie ważyłoby podwójnie (linia przed i linia po), choć to jedno miejsce w kodzie.
- **Otwarte:** region dla jednostek poza funkcją (ciało klasy, poziom modułu, dopisanie między dwiema definicjami). Najpierw pomiar w etapie 1, potem osobny wpis.
- **Odrzucone:** tylko zmienione linie (każda linia obok zmiany byłaby błędem precyzji) i cała funkcja jako wzorzec (nagradza zwracanie dużych zakresów).

## D-026: Podział zadań

- **Data:** 2026-12-07
- **Status:** Przyjęte
- **Zastępuje:** punkt „Podział” w D-005 (limit 4–5 zadań na repo i rozmiary dev 30 / test 100)
- **Decyzja:** Wszystkie 500 zadań SWE-bench Verified dzielimy na trzy części: `dev-tune` 50 (strojenie), `dev-select` 100 (wyłącznie konkurs modeli bazowych z D-023) i `test` 350 (zamknięty do końca). Losowo, proporcjonalnie do liczby zadań w repozytorium (reguła największych reszt), ze stałym ziarnem, bez limitu na repozytorium. Wyniki podajemy też osobno dla każdego repozytorium.
- **Powód:** wybór modelu bazowego to decyzja na podstawie wyników, więc zrobiony na teście „zużyłby” test. Limit 4–5 zadań na repo dałby test około 60 zadań i bardzo szerokie przedziały ufności.
- **Skutek:** django ma 46% zadań, więc średnia ogólna jest w dużej mierze wynikiem na django. Dlatego wyniki per repozytorium są obowiązkowe.

## D-027: Kontrola harnessu na SWE-bench Lite

- **Data:** 2026-12-07
- **Status:** Przyjęte
- **Decyzja:** ColGrep-Agent-2B uruchamiamy w jego własnym harnessie na SWE-bench Lite, a jego odpowiedzi liczymy naszym gold i naszymi metrykami. Wynik około 76 F1 plików (jak na karcie modelu) znaczy, że nasz gold i metryki są zgodne z jego. Przebieg w naszym harnessie (budżet D-020) to osobny, zwykły wynik i nie musi dać 76.
- **Powód:** karta podaje wynik przy 10 turach, a nasz budżet to 4 tury. Różnica w naszym harnessie mogłaby wynikać z budżetu, a nie z błędu, więc nie nadaje się na kontrolę.
- **Skutek:** program budujący gold przyjmuje nazwę zbioru i rewizję jako parametry, bo Lite nie jest podzbiorem Verified.

## D-028: Region dla jednostek poza funkcją

- **Data:** 2026-12-07
- **Status:** Przyjęte (właściciel, 2026-12-07)
- **Uzupełnia:** D-025 (punkt „Otwarte”)
- **Pomiar** (`eval/tasks/gold_stats.md`, 498 zadań eligible): 84,9% jednostek wzorca leży w funkcjach, 3,4% w ciele klasy, 7,9% na poziomie modułu, 3,9% to dopisania na granicy (np. nowa metoda między dwiema istniejącymi albo kod dopisany za ostatnią funkcją pliku). Tylko 329 z 498 zadań ma wszystkie jednostki w funkcjach, więc reguła dotyczy co trzeciego zadania.
- **Dlaczego nie cała klasa:** regiony klas mają medianę 122 linii, p95 2332 i maksimum 4103. Klasa jako region robi z precyzji miarę bez znaczenia.
- **Decyzja:**
  - jednostki `class` i `module`: regionem jest najmniejsza instrukcja (węzeł `ast`), w której leży linia, np. całe przypisanie albo cały import;
  - instrukcja złożona (klasa, `if`, `for`, `while`, `with`, `try`, `match`, `except`, `case`) ma za region tylko swój nagłówek: od pierwszej linii (z dekoratorami) do linii z dwukropkiem; linie w jej środku należą do instrukcji wewnętrznych;
  - linia, która nie należy do żadnej instrukcji (pusta, komentarz, `else:`, `finally:`): regionem jest ta jedna linia;
  - dopisanie `boundary`: regionem są same dwie kotwice (linia przed i linia po); dopisanie `class` albo `module`: najmniejsze instrukcje obu kotwic.
- **Skutek zmierzony po wdrożeniu:** regiony-instrukcje mają medianę 1 linii, p95 95, max 296. Największe to docstringi modułów i klas (20 regionów, mediana 87 linii) oraz jedno przypisanie dużego słownika (95 linii). Przy zmianie jednego słowa w długim docstringu precyzja jest więc łagodna; zostawiamy to, bo docstring to jedna instrukcja i mniejszej jednostki `ast` nie ma.

## D-029: Limit odpowiedzi w egzaminie

- **Data:** 2026-12-07
- **Status:** Przyjęte (właściciel, 2026-12-07)
- **Uzupełnia:** D-015 (punkt „Limit z danych”)
- **Pomiar** (SWE-bench Verified, 498 zadań eligible): 498 z 500 zadań ma ≤5 plików w patchu. Suma linii wszystkich regionów wzorca na zadanie (po D-028): mediana 35, p90 161, p95 232, max 1293. Mieści się w 100 liniach w 80% zadań, w 200 w 94%, w 300 w 97%.
- **Decyzja:** limit linii nie jest dziś ustalany na sztywno. Limit plików to 5 (D-015). Odpowiedź systemu jest uporządkowana od najpewniejszej pozycji, a metryki linii liczymy dla progów 100, 200 i 300 linii, ucinając odpowiedź od końca listy. Główny próg wybieramy na dev-select, na podstawie wyników baseline'ów i modeli (etapy 4–6), zanim ktokolwiek zobaczy wyniki na test.
- **Dlaczego:** wybór jednej liczby przed pomiarem byłby zgadywaniem. Kilka progów pokazuje, od którego limitu systemy przestają zyskiwać; każdy próg kosztuje kontekst głównego agenta (300 linii to kilka tysięcy tokenów).

## D-030: Bramki jakości harnessu

- **Data:** 2026-12-07
- **Status:** Propozycja
- **Uzupełnia:** D-005, D-006
- **Decyzja:** `gold.jsonl` jest artefaktem związanym z kodem. `gold.meta.json` zapisuje odcisk surowych bajtów modułów budujących gold (`build_gold`, `dataset`, `diff`, `exclusions`, `fingerprint`, `git_repo`, `gold`, `regions`, `split`) oraz sha256 samego pliku. CI wymaga zgodności obu; ręczna edycja wzorca albo zmiana logiki bez regeneracji kończy się błędem.
- **CI dodatkowo:** test zgodności z przypiętym zbiorem (bez klonów) na Ubuntu i macOS, próg pokrycia 80%, `pyright` w trybie basic, cache przypiętego parquetu, limit czasu joba i anulowanie nieaktualnych przebiegów PR.
- **Dlaczego:** bez tego zielone CI nie dowodzi, że gold odpowiada kodowi ani że metryki liczą się na aktualnym wzorcu.
- **Odrzucone:** odcisk z `ast.unparse` (zależy od wersji Pythona) i pełny test z klonami w każdym PR (1,7 GB, zbyt wolny).

## D-031: Szczegóły punktacji, których D-025 i D-029 nie rozstrzygają

- **Data:** 2026-12-07
- **Status:** Przyjęte (właściciel, 2026-12-07; ucięcie przez skracanie zakresu)
- **Uzupełnia:** D-025, D-029, D-006
- **Kod:** `src/anna_grep/harness/scoring.py`, `anna_grep.answer.truncate`.
- **Ustalenia:**
  - **ucięcie do progu linii (przyjęte: skracanie):** liczymy linie każdego zakresu, także powtórzone (serwer MCP wkleja kod dla każdej pozycji osobno). Zakres, który nie mieści się w całości, jest skracany do pozostałego budżetu, a dalsze pozycje odpadają. Alternatywa (pomijanie całej pozycji, jak w D-015 „giną pozycje”) dawałaby zero zadaniu z jednym zakresem dłuższym niż próg;
  - **powtórzenia:** dla anna-grep powtórzona linia to błąd jakości odpowiedzi, a nie coś, co wolno robić. Egzamin go nie poprawia (tak samo dla wszystkich systemów, także rywali), tylko liczy: powtórzenie zjada budżet linii, a `n_lines_repeated` trafia do miar pomocniczych (D-014). Czy serwer MCP ma scalać nakładające się zakresy przed wklejeniem kodu, rozstrzygniemy przy budowie serwera;
  - **limit 5 plików** obowiązuje we wszystkich progach, także bez progu linii; pozycja z szóstym plikiem kończy odpowiedź;
  - **linie w pliku wzorca bez metryki linii** (`line_scored: false`, np. plik usunięty) nie są ani poprawne, ani błędne. Dziś takich plików w `gold.jsonl` jest 0;
  - **zadanie bez jednostek linii** ma metryki linii `None`, nie 0 ani 1; agregacja podaje ich liczbę. Dziś takich zadań jest 0;
  - **ciasność** = linie regionów wzorca / linie zwrócone w punktowanych plikach, najwyżej 1;
  - **przedział ufności:** 95%, percentylowy bootstrap grupowy po repozytoriach (2000 losowań, stałe ziarno), zgodnie z raportem 2026-12-03.
- **Sprawdzian:** odpowiedź idealna (regiony wzorca) dostaje F1 plików i linii równe 1 na wszystkich 498 zadaniach (`tests/harness/test_scoring.py`). Odsetek zadań, których regiony mieszczą się w progach 100/200/300, wynosi 79,7% / 93,8% / 96,6%, zgodnie z pomiarem w D-029.

## D-032: Pętla agenta: szczegóły, których D-020 nie rozstrzyga

- **Data:** 2026-12-08
- **Status:** Przyjęte (właściciel, 2026-12-08)
- **Uzupełnia:** D-013, D-014, D-015, D-016, D-020
- **Kod:** `src/anna_grep/agent/loop.py`, `src/anna_grep/agent/prompts.py`, `AGENT_LIMITS` w `harness/run_baseline.py`.
- **Propozycja:**
  - **tura** to jedna wypowiedź modelu. Tura bez żadnego wywołania też zużywa budżet (inaczej model mógłby „myśleć” bez końca);
  - **odpowiedź** to wywołanie narzędzia `finish(locations=[...])`, a nie tekst do parsowania. Wywołania obok `finish` w tej samej turze nie są wykonywane i trafiają do logu jako zignorowane;
  - **krok tylko-odpowiedź:** model dostaje tylko `finish`. Inne wywołanie w tym kroku kończy epizod jako `failed` i jest liczone jako naruszenie budżetu;
  - **wywołania ponad 8 w turze** nie są wykonywane; model dostaje komunikat „Odrzucone”. Nieznane narzędzie i złe argumenty to błąd narzędzia, który zużywa miejsce w budżecie tury;
  - **limity wyników narzędzi agenta:** `read` 200 linii, `grep` 50 trafień, `glob` 100 ścieżek, 300 znaków na linię, 10 s na `grep`. To zgadywane wartości startowe; raport podaje odsetek uciętych wyników, a wartości poprawiamy na dev-tune po pierwszym przebiegu modelu;
  - **prompt po angielsku**, stały dla wszystkich zadań; zmienna część (zgłoszenie) jest w pierwszej wiadomości użytkownika. Historia jest tylko dopisywana, żeby prefiks był stały (cache prefiksu, synteza 2026-12-07 §1.4). Opisy narzędzi deklarują „read-only, idempotent, no side effects” (synteza §1.5);
  - **„widziane linie”** (D-015): liczymy, ile linii odpowiedzi model wcześniej dostał w wynikach `read` albo `grep`. Na razie tylko mierzymy; reguły „zwracaj tylko widziane” nie włączamy.
- **Sprawdzian:** agent-wyrocznia (zna wzorzec, czyta regiony i je zwraca) na dev-tune: F1 plików i linii bez progu 1,000 w 50 z 50 zadań, plik wzorca w wynikach narzędzi w turze 1 w 50 zadaniach, 0 naruszeń budżetu, 3 ze 110 wyników ucięte przez limit `read`.

## D-033: Model bez treningu w llama.cpp: ustawienia przebiegu

- **Data:** 2026-12-08
- **Status:** Przyjęte (właściciel, 2026-12-08, plik Q4 od Unsloth)
- **Uzupełnia:** D-023, D-024
- **Kod:** `anna_grep/agent/llama.py` (`MODELS`, `ServerConfig`, `LlamaServerPolicy`), `D033_*` w `harness/run_baseline.py`.
- **Propozycja:**
  - **plik modelu:** Qwen publikuje Qwen3-1.7B w GGUF tylko jako Q8_0, a D-023 wymaga Q4. Bierzemy `Qwen3-1.7B-Q4_K_M.gguf` z `unsloth/Qwen3-1.7B-GGUF` (Apache-2.0), przypięty rewizją i sha256; 1,107 GB, mieści się w limicie D-019. Alternatywa: własna kwantyzacja z wag Qwen przez `llama-quantize`, jeśli kwantyzacja zewnętrzna okaże się podejrzana;
  - **dekodowanie:** temperatura 0, ziarno 0, najwyżej 1024 tokeny na turę, tryb myślenia Qwen3 wyłączony (`enable_thinking: false`): myślenie wydłuża trajektorię, a czas decyduje o opłacalności (D-020). Tryb myślenia można zmierzyć osobno;
  - **serwer:** `--ctx-size 32768`, `--parallel 1` (jeden slot, cache prefiksu należy do bieżącego zadania), `--jinja`, wszystkie rdzenie maszyny. Kontekst 32k, bo 4 tury × 8 wywołań z limitami D-032 mogą przekroczyć 16k; przekroczenie kończy zadanie jawną awarią;
  - **metadane:** każdy przebieg zapisuje `.meta.json` (commit anna-grep, wersja llama-server, model, ustawienia, maszyna) i log serwera.
- **Zastrzeżenie:** czasy z kontenera (4 rdzenie x86, bez GPU) nie są czasami z D-002. Na wykres opóźnienia trafiają tylko pomiary z M2 Pro.

## D-034: Krok tylko-odpowiedź bez zmiany listy narzędzi

- **Data:** 2026-12-08
- **Status:** Przyjęte (właściciel, 2026-12-08)
- **Zastępuje:** punkt „krok tylko-odpowiedź” w D-032
- **Decyzja:** w kroku tylko-odpowiedź model dostaje tę samą listę narzędzi co wcześniej, a odpowiedź wymusza `tool_choice: "required"` i komunikat „Call `finish` now”. Wywołanie innego narzędzia niż `finish` nadal kończy zadanie jako `failed` i liczy się jako naruszenie budżetu.
- **Powód (pomiar):** lista narzędzi jest częścią promptu. Gdy w kroku odpowiedzi zostawało samo `finish`, prefiks się zmieniał i serwer liczył cały prompt od nowa: w teście dymnym cache spadł z ok. 2650 do 198 tokenów, a ta tura trwała 39 s. Po zmianie cache objął 1896 z 1983 i 2708 z 4025 tokenów promptu.

## D-035: Poprawki harnessu po pierwszym przebiegu modelu

- **Data:** 2026-12-08
- **Status:** Przyjęte (właściciel, 2026-12-08: lista katalogów i naprawa problemów z przebiegu); szczegóły rozwiązań poniżej to moja propozycja w ramach tej zgody
- **Uzupełnia:** D-032, D-034
- **Pomiar, który to wywołał** (`eval/results/agent-qwen3-1.7b-q4_k_m-dev-tune.md`, commit `e8259ee`): 30 z 50 awarii to odpowiedzi z nieistniejącymi ścieżkami (najczęstszy błąd: `src/...`), w 38 zadaniach model powtarzał identyczne wywołania, 7 razy w kroku odpowiedzi wywołał inne narzędzie niż `finish`, raz serwer odrzucił nieczytelne wywołanie (HTTP 500) i zadanie przepadło w całości.
- **Zmiany (takie same dla każdego systemu w pętli):**
  - **lista wpisów katalogu głównego** repozytorium w pierwszej wiadomości (`<repository_root>`), bez `.git`, z tymi samymi zabezpieczeniami co narzędzia (D-016);
  - **powtórzone identyczne wywołanie** (ta sama nazwa i argumenty po normalizacji JSON, wcześniej udane) nie jest wykonywane ponownie: model dostaje „Same call as in turn N; the result is unchanged (see above)”. Nadal zużywa miejsce w budżecie. Wywołanie, które wcześniej skończyło się błędem, można powtórzyć;
  - **nieczytelne wywołanie** (serwer nie umie sparsować JSON) kosztuje turę, a nie całe zadanie: model dostaje komunikat i gra dalej. W kroku tylko-odpowiedź nadal kończy zadanie jako `failed`. Inne błędy serwera nadal kończą zadanie (D-015);
  - **krok tylko-odpowiedź** wymusza konkretnie `finish` przez `tool_choice: {"type": "function", "function": {"name": "finish"}}` zamiast `"required"` (zastępuje ten punkt D-034). Lista narzędzi w prompcie zostaje ta sama, więc cache prefiksu nie przepada;
  - **`parallel_tool_calls: true`** jawnie w zapytaniu, zgodnie z promptem, który zachęca do kilku wywołań w turze.
- **Czego te zmiany nie naprawiają (celowo):** że model odpowiada bez patrzenia w kod i rzadko widzi plik wzorca. To zachowanie modelu, które ma poprawić trening, a nie harness.

## D-036: Przyczyna błędów HTTP 500 i poprawka historii

- **Data:** 2026-12-08
- **Status:** Przyjęte (naprawa błędu w ramach zgody z D-035)
- **Koryguje:** D-035, punkt „nieczytelne wywołanie”
- **Ustalenie:** HTTP 500 „Failed to parse tool call arguments as JSON” nie dotyczył odpowiedzi modelu, tylko **historii**, którą wysyłał harness. Model przerwany limitem tokenów zostawił ucięty JSON argumentów (`{`). Pętla odsyłała go w historii bez zmian, a serwer parsuje argumenty z historii przy każdej turze, więc każda kolejna tura kończyła się błędem 500. Widać to w teście dymnym po D-035: po turze z uciętym wywołaniem wszystkie 4 kolejne tury dostały 500.
- **Decyzja:** w historii argumenty, które nie są poprawnym obiektem JSON, zastępujemy `{}`. Surowy tekst zostaje w logu (`CallLog.arguments`), a model dostaje w wyniku tego wywołania błąd „argumenty nie są poprawnym JSON”.
- **Skutek dla D-035:** obsługa `MalformedReply` (tura przepada, zadanie trwa) zostaje dla błędów, których źródłem jest odpowiedź modelu. Po tej poprawce historia nie powinna już ich wywoływać; raport liczy je osobno.

## D-037: Pliki modeli do konkursu D-023 i sprawdzanie limitu D-019

- **Data:** 2026-12-08
- **Status:** Przyjęte (właściciel, 2026-12-10: limit dziesiętny, własna kwantyzacja MiniCPM5-2B, MiniCPM5-1B jako mniejsza kontrola)
- **Uzupełnia:** D-019, D-023, D-033
- **Kod:** `MODELS`, `MAX_WEIGHTS_BYTES` i `fetch_model` w `anna_grep/agent/llama.py`.
- **Ustalenie:** kandydaci D-023 sprawdzeni na Hugging Face (2026-12-08). Wszystkie szablony czatu w GGUF obsługują narzędzia, a architektury (`llama`, `qwen35`, `lfm2`) są w llama.cpp 6e782a1.

  | Kandydat | Plik Q4_K_M | Rozmiar | Źródło | Licencja |
  |---|---|---|---|---|
  | Qwen3-1.7B | przypięty w D-033 | 1,107 GB | Unsloth | Apache-2.0 |
  | Qwen3.5-2B | `unsloth/Qwen3.5-2B-GGUF` | 1,281 GB | Unsloth (Qwen nie publikuje Q4) | Apache-2.0 |
  | MiniCPM5-1B | `openbmb/MiniCPM5-1B-GGUF` | 0,688 GB | autorzy | Apache-2.0 |
  | LFM2.5-1.2B-Instruct | `LiquidAI/LFM2.5-1.2B-Instruct-GGUF` | 0,731 GB | autorzy | LFM Open License v1.0 |
  | MiniCPM5-2B | `openbmb/MiniCPM5-2B-GGUF` | **1,561 GB** | autorzy (jedyny plik Q4) | Apache-2.0 |

- **Propozycja:**
  - **limit w kodzie:** D-019 liczymy dziesiętnie (1,5 GB = 1 500 000 000 B), tak jak „1,107 GB” w D-033. `fetch_model` odmawia pliku ponad limit i sprawdza rozmiar oraz sha256; test pilnuje, żeby każdy przypięty plik mieścił się w limicie;
  - **MiniCPM5-2B:** jedyny Q4 od autorów przekracza limit o 61 MB (w GiB byłby to 1,454 i by się zmieścił, dlatego wybór jednostki jest decyzją). Rekomendacja: własna kwantyzacja `Q4_K_S` z pliku F16 autorów przez `llama-quantize` z przypiętej wersji llama.cpp, z sha256 pliku wejściowego i wyniku w `MODELS`. Alternatywy: liczyć limit w GiB albo odrzucić MiniCPM5-2B z konkursu;
  - **mniejsza kontrola:** oba mniejsze modele są gotowe. Rekomendacja: MiniCPM5-1B, bo ma licencję Apache-2.0 (kryterium licencji z D-023); LFM2.5 ma licencję własną Liquid AI.

## D-038: Poprawki harnessu po drugim przebiegu Qwen3-1.7B

- **Data:** 2026-12-08
- **Status:** Przyjęte (właściciel, 2026-12-10)
- **Dotyczy:** D-034, D-035, przebieg `eval/results/agent-qwen3-1.7b-q4_k_m-dev-tune.*` (commit 20549f8)
- **Ustalenia:**
  - **11 z 27 awarii („brak finish w kroku tylko-odpowiedź”)** to nie brak odpowiedzi, tylko jej forma. Model napisał wywołanie `finish` jako zwykły tekst, bez znacznika `<tool_call>`, i powtarzał je do limitu 1024 tokenów (około 130 s dekodowania na zadanie). Wymuszenie `tool_choice` w llama.cpp 6e782a1 tego nie blokuje: gramatyka z logu serwera (`--verbose`) to `... until-N? tool-calls`, czyli dowolnie długi tekst przed wywołaniem. Wyłączenie `parallel_tool_calls` w kroku odpowiedzi niczego nie zmienia (3 z 3 zadań nadal padają).
  - **Prefill** w kroku odpowiedzi, czyli dopisany początek odpowiedzi asystenta `<tool_call>\n`, naprawia formę: na tych samych 3 zadaniach 3 z 3 dają poprawne wywołanie `finish` (2 ok, 1 z pustą listą pozycji, co jest wyborem modelu), w 16–421 tokenach.
  - **52 wywołania z nieistniejącą ścieżką katalogu głównego:** `"/"` (30) i `"repository_root"` (22). Drugie to nazwa naszego znacznika z D-035, więc błąd jest nasz.
- **Propozycja:**
  1. prefill w kroku tylko-odpowiedź, zapisany w przypięciu modelu (`ModelPin`), bo znacznik zależy od szablonu: Qwen3 i Qwen3.5 mają `<tool_call>\n`, MiniCPM5 `<tool_sep>`, a LFM2.5 jeszcze inny. Przed konkursem każdy model przechodzi test dymny kroku odpowiedzi. Prefill nie trafia do historii, a epizod i tak kończy się po tej turze, więc nie psuje cache prefiksu;
  2. znacznik `<repository_root>` zamieniony na zwykły nagłówek („Top-level entries of the repository:”), a opis parametru `path` uzupełniony o „relative, e.g. `src/app.py`; use `.` for the root”. Komunikat błędu dla ścieżki bezwzględnej podpowiada `.`. Ścieżki `/` **nie** przyjmujemy po cichu jako katalogu głównego;
  3. po obu zmianach ponowny przebieg Qwen3-1.7B na dev-tune, a dopiero potem konkurs D-023 na dev-select.
- **Odrzucone:** odczytywanie JSON-a `finish` ze zwykłego tekstu („rescue”). To naprawa po cichu, a karta ColGrep-Agent-2B też podaje wyniki „without rescue”.

## D-039: Qwen3.5-0.8B w konkursie D-023

- **Data:** 2026-12-10
- **Status:** Przyjęte (właściciel, 2026-12-10)
- **Uzupełnia:** D-023, D-037
- **Decyzja:** do konkursu D-023 dochodzi Qwen3.5-0.8B jako dodatkowa mała kontrola, obok MiniCPM5-1B i LFM2.5-1.2B.
- **Powód:** to najmniejszy model, na którym Hugging Face pokazał GRPO z LoRA (PyTorch Day Japan 2026), a TRL oficjalnie obsługuje w nim narzędzia (por. `docs/research/2026-12-10-post-trening-hf/raport.md`). Jeśli wypadnie blisko większych modeli, będzie najtańszy do treningu i najszybszy w użyciu.
- **Plik:** `Qwen3.5-0.8B-Q4_K_M.gguf` z `unsloth/Qwen3.5-0.8B-GGUF` (Apache-2.0), 0,533 GB, przypięty rewizją i sha256 w `MODELS`. Qwen nie publikuje GGUF tego modelu, więc jak dla Qwen3.5-2B (D-037) bierzemy kwantyzację Unsloth.

## D-040: Wykonanie D-037 i D-038 oraz korekty po próbach

- **Data:** 2026-12-10
- **Status:** Przyjęte (wykonanie zgody właściciela na D-037 i D-038 z 2026-12-10); korekty poniżej to ustalenia z prób, nie nowe wybory
- **Koryguje:** D-038 (punkt 1: znacznik MiniCPM5), D-039 (lista kontroli)
- **Kod:** `ModelPin`, `HubFile`, `Quantization`, `fetch_model`, `LlamaServerPolicy` w `anna_grep/agent/llama.py`; `anna_grep/agent/prompts.py`; `RepoTools.resolve`.
- **Skład konkursu D-023:** Qwen3-1.7B (punkt odniesienia), Qwen3.5-2B, MiniCPM5-2B (`Q4_K_S`, własna kwantyzacja), MiniCPM5-1B, Qwen3.5-0.8B. **LFM2.5-1.2B wypada** (D-037: mniejszą kontrolą jest MiniCPM5-1B), więc nie ma go też w `MODELS`. To koryguje zdanie D-039 „obok MiniCPM5-1B i LFM2.5-1.2B”.
- **MiniCPM5-2B (D-037):**
  - plik F16 autorów (`openbmb/MiniCPM5-2B-GGUF` @ 8ad02b7, 5 039 006 688 B, sha256 sprawdzony) skwantyzowany przez `llama-quantize` z llama.cpp 6e782a1 do `Q4_K_S`: **1 498 481 632 B**, 1,5 MB poniżej limitu D-019;
  - trzy przebiegi (8 i 4 wątki ręcznie, trzeci przez `fetch_model`) dały ten sam sha256 `bf4493ab…41ad`. Czy na innym procesorze wyjdzie ten sam plik, nie sprawdzaliśmy; inny wynik kończy się odmową, a nie cichą zmianą wag;
  - metadane pliku podają rozmiar „2.6B” parametrów, mimo nazwy modelu.
- **Przypięcie modeli:** `ModelPin` ma `source` (plik z Hugging Face) i `quantization` (typ, commit llama.cpp, plik, rozmiar, sha256) albo jawne `None`. Limit D-019 dotyczy pliku, który ładujemy, a nie źródła. `fetch_model` kwantyzuje tylko narzędziem, które wypisuje przypięty commit (`run_baseline --llama-quantize`); bez tej ścieżki odmawia.
- **Prefill (D-038 p. 1), korekta:** MiniCPM5 nie ma znacznika `<tool_sep>`; jego wywołanie to `<function name="...">`. Próba z `--verbose` pokazała też, że llama.cpp 6e782a1 w tym formacie **nie wymusza nazwanego `tool_choice`**: gramatyka dopuszcza wszystkie 4 narzędzia, a model z `FINISH_CHOICE` wywołał `grep`. Prefill MiniCPM5 to więc `<function name="finish">`, który wymusza też nazwę. Qwen3 i Qwen3.5: `<tool_call>\n` (w Qwen3.5 to token specjalny, gramatyka go przyjmuje). `ModelPin.answer_prefill` jest wymagany, pusty jest odrzucany.
- **Ścieżki (D-038 p. 2):** nagłówek „Top-level entries of the repository:” zamiast znacznika; opisy `path` w `grep` („relative, e.g. `src/app.py`; use `.` for the root”) i `read`; zdanie o `.` w prompcie systemowym; podpowiedź „katalog główny to `.`” w błędzie ścieżki bezwzględnej. `/` nadal jest odrzucane.
- **Nie zrobione, do decyzji:** ograniczenie długości `finish.locations` (`maxItems` w schemacie, które gramatyka llama.cpp by egzekwowała). Powód do rozważenia: Qwen3.5-0.8B z prefillem na sztucznym prompcie powtarzał tę samą pozycję do limitu tokenów. Bez ograniczenia ten przypadek kończy się w raporcie jako awaria, a nie znika po cichu.

## D-041: Ograniczenie listy `finish` i przykład ścieżki po teście dymnym

- **Data:** 2026-12-10
- **Status:** Przyjęte (właściciel, 2026-12-10; przykład ścieżki do dalszego zbadania, D-042)
- **Dotyczy:** D-038, D-040 (punkt „nie zrobione, do decyzji”)
- **Test dymny (commit 217e6d7):** 5 modeli × 2 zadania dev-tune (`django__django-12754`, `sympy__sympy-15017`, w drugim przebiegu Qwen3-1.7B oba kończyły się „brak finish”). Wszystkie 10 epizodów doszło do kroku tylko-odpowiedź i we wszystkich 10 serwer odczytał wywołanie `finish`, więc prefill działa we wszystkich trzech szablonach. Wyniki:

  | Model | 12754 | 15017 |
  |---|---|---|
  | Qwen3-1.7B | zła ścieżka (`models/fields/related.py`) | zła ścieżka (`NDimArray.py`) |
  | Qwen3.5-2B | ok (`setup.py`) | ok (`ndim_array.py:164-178`) |
  | Qwen3.5-0.8B | `setup.py:1-100`, plik ma 76 linii | **lista do limitu 1024 tokenów** (`array.py` co 100 linii) |
  | MiniCPM5-1B | **`src/app.py`**, przykład z opisu `path` | **lista do limitu 1024 tokenów** (powtarzane `coverage_doctest.py:205`) |
  | MiniCPM5-2B | ok (`autodetector.py:511-586`) | ok (`ndim_array.py:1-100`) |

- **Ustalenia:**
  - u dwóch najmniejszych modeli połowa odpowiedzi to lista pozycji rosnąca do limitu tokenów; ucięty JSON przepada w całości, razem z dobrymi pozycjami z początku;
  - MiniCPM5-1B przepisał przykład `src/app.py`, który D-038 dodał do opisu `path`. Przykład szkodzi.
- **Propozycja:**
  1. `"maxItems": 10` w schemacie `finish.locations`. llama.cpp 6e782a1 czyta `maxItems` (`common/json-schema.cpp`), więc gramatyka zamknie listę po 10 pozycjach. W drugim przebiegu Qwen3-1.7B 38 z 39 list `finish` miało do 7 pozycji, jedna 16. Limit jest widoczny dla modelu w schemacie, więc to nie jest cicha naprawa;
  2. opisy `path` bez przykładowej ścieżki: „Relative to the repository root; `.` is the root.” Zdanie w prompcie systemowym tak samo.
- **Do sprawdzenia po zmianie:** że gramatyka faktycznie zamyka listę (próba `--verbose` na Qwen3.5-0.8B i MiniCPM5-1B z tymi samymi zadaniami).
- **Wykonanie i sprawdzenie (2026-12-10):**
  - `maxItems: 10` (`MAX_LOCATIONS` w `prompts.py`) w schemacie i „at most 10” w prompcie systemowym; przykład `src/app.py` usunięty z promptu i opisów `path`;
  - pętla odrzuca `finish` z ponad 10 pozycjami jako awarię („limit 10”), nie przycina listy po cichu. W praktyce nie powinno do tego dochodzić, bo pilnuje gramatyka;
  - **gramatyka działa:** próba z poleceniem „podaj wszystkie 15 pozycji” dała w wywołaniu `finish` dokładnie 10 pozycji u MiniCPM5-1B, Qwen3.5-0.8B i Qwen3-1.7B. Qwen3-1.7B dopisał resztę w drugim wywołaniu `finish`; pętla bierze pierwsze, a drugie zapisuje w logu jako `ignored_with_finish`;
  - powtórzony test dymny dwóch najmniejszych modeli: 4 z 4 odpowiedzi to poprawnie odczytane `finish`, bez ucięcia (MiniCPM5-1B dał 10 pozycji). Przebiegi różnią się od poprzednich także dlatego, że zmienił się prompt, więc sam ten test nie dowodzi działania limitu; dowodem jest próba z 15 pozycjami.

## D-042: Czy przykład ścieżki w opisie narzędzi pomaga, czy szkodzi

- **Data:** 2026-12-10, rozstrzygnięte 2026-12-14
- **Status:** Przyjęte (właściciel, 2026-12-14): zostaje wariant A bez przykładu (D-041).
- **Dotyczy:** D-038, D-041
- **Pytanie:** właściciel zauważył, że przepisanie `src/app.py` przez MiniCPM5-1B mogło być jednorazowe (1 odpowiedź na 10). D-041 usunął przykład na wszelki wypadek, ale wpływ przykładu trzeba zmierzyć.
- **Warianty** (flaga `--path-example` w `run_baseline`, wszystko inne bez zmian): A `none` bez przykładu (stan po D-041); B `fixed` z przykładem `src/app.py`; C `repo` z pierwszym plikiem `.py` z listy katalogu głównego danego repozytorium. B i C mają brzmienie sprzed D-041 w trzech miejscach: zdanie w prompcie systemowym i opisy `path` w `grep` i `read`. Limit 10 pozycji z D-041 zostaje. Przez `/apply-template` serwera sprawdziłem, że szablon czatu obu modeli przenosi przykład w te trzy miejsca.
- **Reguła decyzji (ustalona przed wynikami):** B albo C wchodzi tylko wtedy, gdy u MiniCPM5-2B różnica F1 plików liczona parami (wariant minus A, te same zadania) ma dolną granicę 95% CI powyżej zera, a liczba ścieżek spoza repozytorium w `finish` nie rośnie. W przeciwnym razie zostaje A, bo jest prostszy. MiniCPM5-1B służy tylko do oceny szkody, czyli kopiowania przykładu.
- **Przebiegi:** dev-tune, M2 Pro (Metal), llama.cpp 6e782a1, wszystkie 6 z commita `d0fb760`. Zadanie `sphinx-doc__sphinx-10614` nie ma pliku `.py` w katalogu głównym (repo ma tylko `pyproject.toml`), więc wariant C go pomija (status `skipped`, decyzja właściciela 2026-12-14). Porównanie obejmuje 49 zadań wspólnych. Raport: `eval/results/d042-path-example.md` (`anna_grep.harness.path_example_report`).

  | Model | Wariant | F1 plików [95% CI] | Różnica do A [95% CI] | Awarie | `finish` spoza repo | `read`/`grep` spoza repo | Kopie `src/app.py` w `finish` | Kopie przykładu z repo w `finish` |
  |---|---|---|---|---|---|---|---|---|
  | MiniCPM5-2B | A | 0,695 [0,641; 0,845] | — | 1 | 1 z 75 | 8 z 248 | 0 | 0 |
  | MiniCPM5-2B | B | 0,695 [0,626; 0,841] | +0,000 [−0,093; +0,048] | 3 | 3 z 73 | 6 z 218 | 0 | 0 |
  | MiniCPM5-2B | C | 0,690 [0,630; 0,855] | −0,005 [−0,028; +0,058] | 1 | 1 z 74 | 3 z 233 | 0 | 0 |
  | MiniCPM5-1B | A | 0,027 [0,000; 0,063] | — | 38 | 28 z 125 | 67 z 365 | 0 | 0 |
  | MiniCPM5-1B | B | 0,014 [0,000; 0,023] | −0,014 [−0,062; +0,000] | 41 | 45 z 119 | 55 z 247 | **11** | 2 |
  | MiniCPM5-1B | C | 0,020 [0,000; 0,035] | −0,007 [−0,062; +0,011] | 42 | 13 z 80 | 50 z 197 | 0 | **7** |

  Żadna z kopii nie należała do wzorca. Awarie to „odpowiedź bez poprawnych pozycji”.
- **Wynik:**
  - u MiniCPM5-2B przykład nie zmienia F1 plików: obie różnice są bliskie zera, a przedziały obejmują zero. B ma więcej ścieżek spoza repozytorium w `finish` (3 zamiast 1) i więcej awarii (3 zamiast 1). Żaden wariant nie spełnia reguły, więc **zostaje A**;
  - model 2B nie przepisał przykładu w `finish` w żadnym wariancie. W argumentach narzędzi raz użył ścieżki `setup.py` (wariant B, `sphinx-doc__sphinx-10323`), która jest przykładem wariantu C dla tego repozytorium, a nie przykładem pokazanym w B;
  - u MiniCPM5-1B przykład szkodzi: w wariancie B 11 ścieżek `src/app.py` w `finish` (w A 0), a liczba ścieżek spoza repozytorium w `finish` rośnie z 28 do 45. W wariancie C 7 kopii przykładu z repozytorium (istniejący plik, ale nigdy z wzorca). To potwierdza obserwację z D-041: kopiowanie nie było jednorazowe.
- **Czas:** mediana na zadanie u 2B około 10 s (A 10,7 s, B 9,9 s, C 9,1 s), więcej niż 6,3 s z próby 10 zadań dev-select w D-044; u 1B około 3 s. Wariant C ma inny prompt dla każdego repozytorium, więc cache prefiksu działa tylko w obrębie zadań z tym samym przykładem. Na czas nie wpłynęło to widocznie.
- **Nie sprawdzone:**
  - opis `glob` ma we wszystkich wariantach przykład `src/**/*.py`; jego wpływ nie był badany;
  - jeden przebieg na wariant, bez powtórzeń. Przy `temperature 0` wynik zależy od platformy (D-044), więc liczby obowiązują dla M2 Pro;
  - dev-select i test nietknięte.

## D-043: Wynik konkursu D-023: MiniCPM5-2B modelem bazowym

- **Data:** 2026-12-14
- **Status:** Przyjęte (właściciel, 2026-12-14)
- **Rozstrzyga:** D-023
- **Decyzja:** modelem bazowym jest MiniCPM5-2B w pliku `Q4_K_S` z własnej kwantyzacji (D-040), Apache-2.0.
- **Wyniki na dev-select (99 zadań, bez treningu, bez progu linii):**

  | Model | F1 plików [95% CI] | F1 linii | Awarie | Czas na zadanie (mediana) |
  |---|---|---|---|---|
  | **MiniCPM5-2B** | **0,777 [0,738; 0,855]** | **0,487** | **0** | 73,9 s |
  | Qwen3.5-2B | 0,535 [0,448; 0,787] | 0,266 | 21 | 47,6 s |
  | Qwen3.5-0.8B | 0,308 [0,201; 0,442] | 0,148 | 33 | 20,9 s |
  | Qwen3-1.7B | 0,287 [0,214; 0,414] | 0,067 | 16 | 58,9 s |
  | MiniCPM5-1B | 0,000 | 0,000 | 89 | 14,7 s |

  Źródło: `eval/results/agent-*-dev-select.md`, podsumowanie w `docs/research/2026-12-11-konkurs-d023/index.html`.
- **Powód:** wygrywa w trzech pierwszych kryteriach D-023 (F1 plików, metryki linii, awarie). Przedział ufności F1 plików nie zachodzi na żaden inny model.
- **Ryzyka:**
  - jest najwolniejszy. Czasy pochodzą z maszyny z `.meta.json`, nie z M2 Pro, więc czwarte kryterium D-023 jest jeszcze niezmierzone. Prefill to około 73% czasu (mediana 53,9 s z 73,9 s), więc zgodnie z syntezą z 2026-12-07 optymalizujemy najpierw prefill i cache prefiksu;
  - metadane pliku podają 2,6 mld parametrów (D-040), a plik ma 1,5 MB zapasu do limitu D-019. Douczone wagi po kwantyzacji muszą zmieścić się w tym samym limicie;
  - TRL nie wymienia MiniCPM5 wśród przetestowanych modeli (`docs/research/2026-12-10-post-trening-hf/raport.md`). Zanim zaplanujemy trening, sprawdzamy, czy szablon czatu i narzędzia działają w TRL.
- **Następny krok:** badanie D-042 na MiniCPM5-2B i MiniCPM5-1B.

## D-044: Kwantyzacja i przebiegi na Macu

- **Data:** 2026-12-14
- **Status:** Przyjęte (właściciel, 2026-12-14)
- **Uzupełnia:** D-037, D-040
- **Ustalenie:** `llama-quantize` z llama.cpp 6e782a1 zbudowany na M2 Pro z domyślnymi flagami daje inny plik MiniCPM5-2B `Q4_K_S` (sha256 `b8d9d36f…4298`) niż przypięty z Linuksa x86 (`bf4493ab…41ad`). Przyczyną jest łączenie mnożenia z dodawaniem (FMA) przez kompilator, które zmienia zaokrąglenia. Ten sam kod zbudowany z `-ffp-contract=off` daje na Macu plik identyczny z przypiętym (sha256 `bf4493ab…41ad`).
- **Zasada 1:** `llama-quantize` do przypiętych kwantyzacji budujemy z wyłączonym FMA:

  ```bash
  cmake -B build-nofma -DGGML_METAL=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS=-ffp-contract=off -DCMAKE_CXX_FLAGS=-ffp-contract=off
  cmake --build build-nofma --target llama-quantize
  ```

  `llama-server` budujemy normalnie (z Metal); flaga dotyczy tylko tworzenia pliku wag, a `fetch_model` i tak sprawdza jego sha256.
- **Zasada 2:** wyniki z Maca (Metal) i z Linuksa (CPU) przy tych samych wagach i `temperature 0` nie są identyczne, bo obliczenia na GPU zaokrąglają inaczej. Na pierwszych 10 zadaniach dev-select odpowiedzi zgadzały się w 7 z 10. Liczby porównujemy więc tylko w obrębie jednej platformy, a `.meta.json` (pole `host`) mówi, z której pochodzą.
- **Pomiar czasu (M2 Pro, Metal, 10 zadań dev-select):** mediana 6,3 s na zadanie, maks. 25,6 s; te same zadania na Linuksie x86 z 4 wątkami CPU: 56,3 s i 294,8 s. `llama-bench`: prefill 908 tok/s przy 3200 tokenach, dekodowanie 96 tok/s. To zamyka ryzyko czasu z D-043 dla M2 Pro, ale tylko na próbie 10 zadań.
- **Nie sprawdzone:** czy rozbieżność 3 z 10 odpowiedzi zmienia F1; czy wynik kwantyzacji jest ten sam na Linuksie z `-ffp-contract=off`.

## D-045: Bramka TRL: MiniCPM5-2B da się trenować, ale model bez SFT nie kończy odpowiedzi

- **Data:** 2026-12-14
- **Status:** Przyjęte (wykonanie bramki z D-043; liczby to pomiar, nie nowa decyzja)
- **Kod:** `anna_grep/train/trl_check.py` (bramki), `anna_grep/train/trl_step.py` (jeden krok GRPO), grupa zależności `train` w `pyproject.toml`.
- **Środowisko:** TRL 1.20.0, transformers 5.27.1, torch 2.15.0, peft 0.22.0; M2 Pro (Metal); model `openbmb/MiniCPM5-2B`.

**Bramki statyczne (5/5 OK):**

| bramka | wynik |
|---|---|
| `trl-api` | `environment_factory` w `GRPOTrainer`; `max_tool_calling_iterations`, `num_generations`, `max_completion_length` w `GRPOConfig` |
| `template` | prompt z narzędziami 3 341 znaków, bez narzędzi 844; wszystkie 4 narzędzia w środku |
| `template-schema` | nazwy pól argumentów (`start_line`) są w prompcie |
| `template-history` | historia z wynikiem narzędzia renderuje się (3 511 znaków) |
| `arch` | `model_type=llama`, klasa `LlamaForCausalLM`: bez `trust_remote_code` |

Wagi: 5 033 557 096 B (5,03 GB dziesiętnie), jeden plik `.safetensors`.

**Czego bramki nie obejmowały, a wyszło przy kroku treningu:**

- **Szablon odpowiedzi:** TRL nie zna szablonu MiniCPM5 i `add_response_schema` rzuca „Unrecognized chat template”. Potrzebny własny opis (`MINICPM5_RESPONSE_TEMPLATE`): format modelu to `<function name="…"><param name="…">…</param></function>` (ta sama rodzina co Qwen3.5, ale inne znaczniki). Sprawdzone na dwóch wywołaniach, w tym `finish` z listą obiektów.
- **Argumenty historii:** szablon przyjmuje argumenty jako słownik; JSON w postaci napisu kończy się `UndefinedError: 'str object' has no attribute 'items'`. Nasza pętla llama.cpp trzyma surowy JSON, więc format treningowy i produkcyjny nie są tym samym napisem (ryzyko z raportu 2026-12-10, §1.1).
- **Schemat narzędzi z typów:** transformers 5.27 nie zna dataclass ani TypedDict w typach narzędzi. Schemat `finish` w treningu nie ma więc nazw pól ani `maxItems: 10` z D-041; nazwy pól są tylko w opisie argumentu. To różnica wobec `prompts.TOOL_SPECS` do rozstrzygnięcia przed SFT.
- **Szablon czatu:** `is_chat_template_prefix_preserving` = True, więc TRL nie podmienia szablonu modelu na swoją wersję treningową.

**Jeden krok GRPO (LoRA r=8, jeden syntetyczny task, MPS):**

| generacji | limit tokenów | czas kroku | nagroda | rozrzut nagród | ucięte | wywołania narzędzi |
|---|---|---|---|---|---|---|
| 2 | 96 | 103 s | 0,0 | 0,0 | 100% | 1,5 na przebieg |
| 4 | 256 | 233 s | 0,0 | 0,0 | 100% | 2,75 na przebieg |

- `loss` i `grad_norm` = 0: grupa bez rozrzutu nagród nie daje przewagi (GRPO), więc krok nie zmienia wag.
- Parser działa na prawdziwym wyjściu modelu: 0 błędów narzędzi, model wywołuje `glob` i `read`, czyta `src/app.py`. Nie wywołuje `finish` — dobija do limitu tokenów w trakcie rozumowania, tak jak w D-038 i D-041.

**Wniosek:** technicznie trening jest wykonalny lokalnie (5 GB wag, LoRA, 40–220 s na krok), ale **model bazowy nie daje sygnału do GRPO**, bo nie kończy odpowiedzi `finish`. Kolejność: (1) SFT z przebiegów, które kończą `finish`; (2) GRPO z większą liczbą generacji (≥8) i dłuższym limitem tokenów; (3) decyzja, czy schemat `finish` w treningu zostaje w opisie argumentu, czy dostaje własny opis zgodny z `TOOL_SPECS`.

**Nie sprawdzone:** jakość i czas pełnego treningu; zachowanie parsera, gdy wartość `<param>` jest w CDATA (nasze wartości jej nie wywołują); czy różnica formatu historii (słownik vs napis JSON) zmienia wyniki po treningu; czy `-ffp-contract=off` daje te same wagi po treningu na Linuksie.

**Znalezione po drodze, poza zakresem:** 7 testów `tests/agent/test_llama.py` nie przechodzi, bo repozytorium leży w ścieżce ze spacją („Wind-Up Systems”), a testy tworzą skrypty z `#!{sys.executable}`; jądro bierze z niej tylko pierwszy człon. To nie zmiana z tej sesji: te same testy padają bez nowych plików.

## D-046: SFT (LoRA) na Colabie, pomiar z adapterem na przypiętym GGUF

- **Data:** 2026-12-18
- **Status:** Przyjęte (sposób treningu i pomiaru; wyniku treningu jeszcze nie ma)
- **Kod:** `anna_grep/train/sft.py`, `notebooks/sft_colab.ipynb`, flaga `--lora` w `run_baseline`.

**Decyzja:**
- Trening SFT na GPU w Colabie (Mac zbiera dane i mierzy). LoRA r=16 na wszystkich warstwach liniowych, wagi `openbmb/MiniCPM5-2B@42433e9`.
- Cała rozmowa to jedna sekwencja; strata tylko na turach `assistant` (do `<|im_end|>` włącznie). Za długie przykłady odpadają w całości, nie są ucinane.
- Model po treningu nie jest konwertowany od nowa: adapter idzie do GGUF (`convert_lora_to_gguf.py` z llama.cpp `6e782a1`) i llama-server nakłada go flagą `--lora` na przypięty Q4_K_S. Plik wyników dostaje `-lora-<sha256[:8]>`, `.meta.json` pole `lora`.
- Pomiar przed/po: dev-tune, ten sam commit, ten sam Mac, bazowy przebieg powtórzony (nie stare `path-*` z D-042).

**Sprawdzone (2026-12-18):**
- Szablon czatu z HF `42433e9` i szablon w GGUF `8ad02b7` różnią się kodem (HF usunął gałąź `<tool_sep>`), ale dla danych z `select` dają ten sam tekst.
- Dla każdej tury `assistant` prompt z `apply_chat_template` (bez `<s>`) jest równy `/apply-template` llama-servera; tokeny prefiksu ostatniej tury równe `/tokenize` serwera w 10/10 przykładów.
- Model sam pisze `locations` w `finish` jako listę w stylu Pythona (`[{'path': ...}]`), tak jak renderuje ją szablon; dane treningowe mają ten sam format.
- Adapter z zerowym `lora_B` daje na 3 zadaniach dev-tune identyczne odpowiedzi jak model bez adaptera; adapter z losowym `lora_B` je zmienia (3/3 `failed`), więc llama-server go nakłada.
- Pętla treningu na małym losowym modelu tej architektury (CPU): strata > 0 i spada (11,71 → 11,59), adapter się zapisuje.

**Nie sprawdzone:** trening na prawdziwych wagach i pamięć GPU (przykłady do ~8 tys. tokenów, słownik 130 560: same logity to ~4 GB w fp32). Schemat `finish` z D-045 (typy w TRL) tu nie dotyczy: SFT bierze `tools` z rekordów, czyli `TOOL_SPECS`.

## D-047: Zebrane przebiegi i selekcja SFT (904 zadania, 326 przykładów)

- **Data:** 2026-12-20
- **Status:** Wynik pomiaru / zebrania danych
- **Model zbierający:** `minicpm5-2b-q4_k_s` (`openbmb/MiniCPM5-2B-GGUF`, Q4_K_S, `sha256: bf4493ab…41ad`), `llama-server` 6e782a1e6 (M2 Pro, Metal), `temperature=0.8`, `samples=4`, budżet D-020 (`max_tool_turns=4`, `max_calls_per_turn=8`).
- **Zbiór zadań:** SWE-Gym (`--problems-dataset swegym`, bez nakładania ze SWE-bench Verified). Oba przebiegi są rozłączne (0 wspólnych zadań).

| plik przebiegów | zadania | przebiegi | `ok` / `failed` | `file_f1 > 0` | `file_f1 = 1.0` | śr. `file_f1` | plik SFT (w `eval/results/`) | zadania SFT | przykłady SFT |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| `rs-strat300x4.jsonl` | 304 | 1216 | 1196 / 20 | 939 | 460 | 0,611 | `sft-strat300.jsonl` | 77 | 109 |
| `rs-strat600bx4.jsonl` | 600 | 2400 | 2354 / 46 | 1889 | 886 | 0,616 | `sft-strat600b.jsonl` | 155 | 217 |
| **razem (rozłączne)** | **904** | **3616** | **3550 / 66** | **2828** | **1346** | **—** | **—** | **232** | **326** |

- **Przebieg `rs-strat600bx4.jsonl`:** commit `0b79cc0` (`fix/collect-meta-resume`). Przerwany po 39 próbach (2026-12-19 16:59), wznowiony (17:04) z pominięciem gotowych 39 prób, zakończony czysto 2026-12-20 03:55 (`2361 nowych przebiegów, 39 pominięto`).
- **Odrzucenia w selekcji `rs-strat600bx4.jsonl` (`anna_grep.train.select`):** `status 46`, `budget 1`, `rejected_locations 40`, `file_f1 1435`, `line_f1 527`, `tool_turns 0`, `tool_arguments 0`, `duplicate 118`, `limit 16`.
- **Co jest w repozytorium:** gotowe pliki SFT (`eval/results/sft-strat300.jsonl`, 2,3 MB; `eval/results/sft-strat600b.jsonl`, 4,9 MB) oraz oba pliki `.meta.json` (`eval/results/rs-strat300x4.jsonl.meta.json`, `eval/results/rs-strat600bx4.jsonl.meta.json`). Surowe pliki przebiegów (`rs-strat300x4.jsonl` 31 MB, `rs-strat600bx4.jsonl` 60 MB) zostają w lokalnym `eval/cache/` (poza git).
- **Nie sprawdzone:** czy 326 przykładów SFT wystarcza do poprawy `finish` i F1 na zbiorze dev; nie uruchomiono jeszcze treningu SFT z D-046 na tych danych ani ewaluacji po nim.

## D-048: Pierwszy trening SFT (`sft-v1`: LoRA `lr=1e-4`, 2 epoki) i pomiar na `dev-tune`

- **Data:** 2026-12-20
- **Status:** Wynik pomiaru (odrzucone — regresja względem baseline)
- **Trening (Colab, `NVIDIA A100-SXM4-40GB`, `anna_grep_commit: c22695d`):**
  - Dane: `sft-strat300.jsonl` + `sft-strat600b.jsonl` (D-047): 326 rekordów / 232 zadania; do treningu weszło **324** (2 odrzucone > `16384` tokenów; mediana `5648,5`, max `16973`, `104016` tokenów celu).
  - Hiperparametry: `epochs=2.0`, `lr=1e-4`, `lora_r=16`, `lora_alpha=32`, `grad_accum=8`, `seed=0`, `max_tokens=16384`.
  - Parametry trenowalne: `25 116 672` z `2 541 873 152` (`0,9881%`).
  - Czas: `757,7 s` (`82/82` kroków, `12:37`); `train_loss=0,169` (`0,2430` w kroku 5 → `0,1323` w kroku 80).
  - Artefakt: `adapter.gguf` (`50 274 016` B, 588 tensorów, `adapter.lora.alpha=32.0`, `sha256: 43fedb2bcfe8fdc53b54028bbee4d8d36134845b1e1bf0a97b71d7f91e072f55`) zapisany na Dysku Google w `anna-grep/sft-runs/sft-v1/` (oraz kopia lokalna w `eval/cache/sft-v1/`).
- **Pomiar na `dev-tune` (50 zadań, M2 Pro Metal, `llama-server` 6e782a1e6, `Q4_K_S`, `temperature=0.0`, `eval/results/agent-minicpm5-2b-q4_k_s-dev-tune-path-none-lora-43fedb2b.{predictions.jsonl,meta.json,md}`):**

  | wariant | F1 plików [95% CI] | F1 linii [95% CI] | ciasność | awarie | powt. linie | powt. wywołania | puste tury | `glob` | błędy narzędzi | mediana czasu |
  |---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
  | baseline (`path-none`) | 0,701 [0,646; 0,847] | 0,397 [0,346; 0,491] | 0,795 | 1 | 42 | 8 | 0 | 36 | 11 | 10,67 s |
  | `sft-v1` (LoRA) | 0,657 [0,565; 0,880] | 0,395 [0,297; 0,595] | 0,713 | 5 | 6 | 37 | 5 | 10 | 6 | 15,02 s |

  Uwaga: w trakcie pomiaru `sft-v1` katalog roboczy miał `anna_grep_commit: 38a8b758ea4ba171dfb7eca89b485feed1a93c98-dirty`.
- **Diagnoza regresji:**
  - Wszystkie 5 awarii to nieistniejące ścieżki lub katalog w `finish` (`django/template/backends.py`, `src/axes.py`, `doc/sphinx/directives.py`, `sphinx/ext/autodoc`, `sympy/tensor/array.py`); w baseline wszystkie 5 było `ok`.
  - Objawy przeuczenia przy `temperature=0`: puste tury `0 → 5`, powtórzone identyczne wywołania `8 → 37` (mimo że w danych SFT duplikaty to tylko `0,9%`: 16 / 1715), spadek `glob` `36 → 10` (w SFT `glob` to `5,7%`: 97 / 1715).
  - Kontrola `fidelity.json` (`bf16` PyTorch vs `Q4_K_S` `llama-server`, 3 prompty): nagłówek GGUF poprawny (`architecture=llama`, `alpha=32.0`, 588 tensorów), `llama-server` aktywnie nakłada adapter (zmienił odpowiedź w `[1] MONAI-2344` z `37..49, 89..109` na `24..125`, wydłużył `prompt eval` w `[0]` z `1,45` na `2,52 ms/tok`), choć `Q4_K_S` różni się od `bf16` już bez adaptera w `[0]`.
- **Nie sprawdzone:** numeryczna różnica logitów PyTorch vs `llama-server` (sprawdzono tylko tekst dla 3 promptów); czy mniejszy `lr` i 1 epoka (`sft-v2`) usuną zapętlanie i regresję awarii.
- **Następny krok:** drugi krótki przebieg `sft-v2` (`epochs=1`, `lr=2e-5`, te same dane `c22695d`) na A100 i porównanie na `dev-tune`.

## D-049: Drugi trening SFT (`sft-v2`: LoRA `lr=2e-5`, 1 epoka) i porównanie z `sft-v1`

- **Data:** 2026-12-20
- **Status:** Wynik pomiaru (odrzucone — mniejszy `lr` i 1 epoka nie usunęły regresji)
- **Trening (Colab, `NVIDIA A100-SXM4-80GB`, `anna_grep_commit: c22695d`):**
  - Dane: dokładnie te same 324 przykłady co w D-048 (`--max-tokens 16384`, 2 odrzucone; mediana `5648,5`, max `16973`, `104016` tokenów celu).
  - Hiperparametry: `epochs=1.0`, `lr=2e-5`, `lora_r=16`, `lora_alpha=32`, `grad_accum=8`, `seed=0`.
  - Próba na L4 (`23034 MiB`) zakończyła się `CUDA out of memory` w kroku 5 nawet z `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (zapotrzebowanie ~24,4 GiB przy `--max-tokens 16384`).
  - Czas na A100-80GB: `358,5 s` (`41/41` kroków, `5:58`); `train_loss=0,207` (`0,2448` w kroku 5 → `0,2222` w kroku 40).
  - Artefakt: `adapter.gguf` (`50 274 016` B, 588 tensorów, `sha256: f98cc8b025175a26bc3523e07eb59531eef9383f77f56d1e14b0ce4853be7d51`) w `anna-grep/sft-runs/sft-v2/` i lokalnie w `eval/cache/sft-v2/`.
- **Pomiar na `dev-tune` (50 zadań, M2 Pro Metal, `llama-server` 6e782a1e6, `Q4_K_S`, `temperature=0.0`, `eval/results/agent-minicpm5-2b-q4_k_s-dev-tune-path-none-lora-f98cc8b0.{predictions.jsonl,meta.json,md}`):**

  | wariant | F1 plików (≤100 / bez progu) | F1 linii (≤100 / bez progu) | ciasność (≤100) | awarie | powt. linie | powt. wywołania | puste tury | `glob` | mediana czasu |
  |---|---|---|---|---:|---:|---:|---:|---:|---:|
  | baseline (`path-none`) | **0,701** / **0,701** | 0,397 / 0,397 | **0,797** | **1** | 42 | **8** | **0** | **36** | **10,67 s** |
  | `sft-v1` (2 ep, `lr=1e-4`) | 0,657 / 0,657 | 0,395 / 0,395 | 0,719 | 5 | **6** | 37 | 5 | 10 | 15,02 s |
  | `sft-v2` (1 ep, `lr=2e-5`) | 0,643 / 0,639 | **0,422** / **0,413** | 0,736 | 3 | 3650 | 54 | 8 | 1 | 16,83 s |

- **Ustalenia:**
  - Obniżenie `lr` (`1e-4 → 2e-5`) i skrócenie do 1 epoki poprawiło **F1 linii** (`0,397 → 0,422` przy `≤100`) i zmniejszyło awarie (`5 → 3`: `django-13794` z `django/template/filters.py`, `django-13821` z `django`, `sphinx-8265` z `.`), **ale nie usunęło problemu**: `F1 plików` nadal poniżej baseline (`0,643`), `powt. wywołania` wzrosły (`8 → 37 → 54`), `puste tury` (`0 → 5 → 8`), `glob` spadł do **`1`** (z `36` w baseline), a `django__django-16263` zapętliło się w `finish` (`[1, 50], [1, 100], [1, 200], [1, 300]...`, razem `3650` powtórzonych linii).
  - Ponieważ nawet łagodny trening (`train_loss: 0,245 → 0,207`) wywołuje zanik `glob`, puste tury i duplikaty, hipoteza „samo przeuczenie przez zbyt duży `lr`” nie wystarcza. Kolejny krok powinien najpierw sprawdzić numerycznie **`lora_scale` / zgodność logitów PyTorch vs `llama-server`** (albo złączenie `merge_and_unload`) oraz **sam rozkład danych SFT** (brak `django`, tylko `5,7%` `glob`, brak sygnału negatywnego na powtórzenia i wymyślone ścieżki).
- **Nie sprawdzone:** porównanie `fidelity.json` z `sft-v2` na `llama-server`; złączenie wag (`merge_and_unload`) i porównanie logitów; warianty danych (więcej `glob`, dodanie przykładów z `django`, DPO/GRPO z karą za duplikaty i nieistniejące ścieżki).

## D-050: Kontrola pomiaru i zgodność adaptera PyTorch vs `llama-server` (`sft-v2`)

- **Data:** 2026-12-20
- **Status:** Wynik pomiaru
- **Pytanie:** czy regresja `sft-v1`/`sft-v2` (D-048, D-049) to efekt wag adaptera, czy pomiaru (zmiany kodu między baseline a przebiegami z adapterem, wczytanie adaptera, błąd `llama-server` przy nakładaniu LoRA).
- **Krok 1 — kontrola pomiaru (`dev-tune`, 50 zadań, M2 Pro Metal, `llama-server` 6e782a1e6, `Q4_K_S`, `temperature=0.0`):**
  - Baseline powtórzony na `c681a48` (czysty commit): na **50/50** zadaniach identyczne wywołania narzędzi (nazwa i argumenty), identyczne `locations` i `status` jak w zapisanym baseline z `d0fb760`. Plików nie zapisano osobno (są bajt w bajt tym samym wynikiem modelu).
  - Adapter `sft-v2` wczytany ze skalą `0` (`--lora-scale 0` → `--lora-scaled adapter.gguf:0.0`): także **50/50** identyczne z baseline (`eval/results/agent-minicpm5-2b-q4_k_s-dev-tune-path-none-lora-f98cc8b0-x0.*`; `-dirty` w meta to wyłącznie chwilowo usunięte pliki wyników baseline, nie kod).
  - Wniosek: pomiar jest deterministyczny, zmiany kodu między `d0fb760` a `c681a48` nie zmieniają zachowania agenta, a samo wczytanie adaptera nic nie zmienia. Różnice `sft-v1`/`sft-v2` pochodzą wyłącznie z wag adaptera.
- **Krok 2 — zgodność PyTorch vs `llama-server` (`eval/fidelity/lora_fidelity.py`, wyniki `eval/fidelity/sft-v2-*.json`, pochodzenie w `*.meta.json`):**
  - Metoda: 9 punktów decyzyjnych z danych SFT (2 rekordy z `sft-strat300.jsonl` + `sft-strat600b.jsonl` w tej kolejności, `seed=0`), te same identyfikatory tokenów w obu silnikach i rozkłady indeksowane identyfikatorami; rozkład wyboru narzędzia po `<function name="` (`grep` = `g`+`rep`, pozostałe to jeden token). PyTorch bf16 (MPS), adapter z `adapter.gguf` (odwrócona permutacja q/k sprawdzona na warstwie 0: `unpermute(GGUF F16) == HF` z błędem `3e-8`). `llama-server` F16 i `Q4_K_S` z `--lora`, skala `0`/`1` w żądaniu (`/lora-adapters` potwierdza wczytanie).
  - Wyniki (średnio na 9 punktach; zmiana log-prawdopodobieństwa narzędzia z danych, całkowite przesunięcie rozkładu narzędzi, TV):

    | silnik | Δ logp celu | TV | punkt 0: `glob` base → lora |
    |---|---:|---:|---|
    | PyTorch bf16, adapter scalony z wagami (`sft-v2-fid-torch-merged-bf16.json`, `--engine torch-merged-bf16`: `W += 2·B·A` w bf16) | 0,157 | 0,065 | 0,285 → 0,050 |
    | PyTorch bf16, adapter doliczany w fp32 (`sft-v2-fid-torch-fp32.json`) | 0,274 | 0,097 | 0,285 → 0,011 |
    | `llama-server` F16 | 0,388 | 0,118 | 0,271 → 0,004 |
    | `llama-server` `Q4_K_S` | 0,251 | 0,074 | 0,017 → 0,002 |

  - PyTorch (fp32, bez scalania) i `llama-server` F16 zgadzają się: największa różnica prawdopodobieństwa narzędzia z adapterem `0,088`, bez adaptera `0,073` (szum bf16 vs f16). Kierunek zmiany narzędzia z danych ten sam we wszystkich 9 punktach, a `P(<function)` na starcie tury różni się najwyżej o `0,047` bez adaptera i `0,071` z adapterem. **`llama-server` nakłada adapter poprawnie**; zanik `glob` i przesunięcie w stronę `grep`/`read` to zachowanie wyuczone przez adapter, nie błąd inferencji.
  - Scalenie adaptera z wagami w bf16 gubi około połowy efektu (Δ logp `0,157` zamiast `0,274`): poprawki LoRA są mniejsze niż precyzja bf16. Pomysł `merge_and_unload` z D-049 trzeba robić w fp32/f16, nie w bf16.
  - `Q4_K_S` bez adaptera różni się od bf16 bardziej niż adapter zmienia model (punkt 0: `glob` `0,27` w F16 vs `0,02` w `Q4_K_S`; punkt 7: `grep` `0,51` vs `0,73`). Trening widzi model bf16, a pomiar używa `Q4_K_S`.
- **Nie sprawdzone:** konwersja PEFT → GGUF (`convert_lora_to_gguf.py`): oryginalny `adapter_model.safetensors` jest na Dysku, nie lokalnie, więc PyTorch używa wag odczytanych z GGUF; tylko 9 punktów decyzyjnych i tylko z danych treningowych (pełne 74 punkty przerwane: brak pamięci na M2 Pro 16 GB, intensywne użycie swapu); `sft-v1` nie badany tym narzędziem.
- **Następny krok (do decyzji):** krok 3 z oceny — dane lub metoda treningu. Pomiar i inferencja są wykluczone jako przyczyna regresji.

## D-051: Próba nauczyciela — DeepSeek V4.1 Flash na 30 zadaniach

- **Data:** 2026-12-21
- **Status:** Wynik pomiaru; sposób użycia przebiegów nauczyciela do decyzji
- **Nauczyciel (D-010):** `deepseek-ai/DeepSeek-V4.1-Flash-1214`, wagi MIT, przez Hugging Face Inference Providers z przypiętym dostawcą `deepinfra`. OpenCode Go odrzucone: regulamin zabrania automatycznego pobierania odpowiedzi i trenowania na nich konkurencyjnych modeli. W regulaminach Hugging Face i DeepInfra nie znaleziono zakazu trenowania na odpowiedziach (własny odczyt, nie porada prawna).
- **Zadania:** 30 wylosowanych (`random.Random(0)`) z 672 zadań D-047, z których selekcja SFT nie dała przykładu. To nie są zadania „nierozwiązane”: uczeń często trafia w nich pliki, ale odpada na progu linii. Porównanie jest przez to przesunięte na niekorzyść ucznia.
- **Warunki:** `anna_grep.train.teacher`, budżet D-020, te same prompty i narzędzia co uczeń, jedna próba z temperaturą 0. Uruchomione w 3 równoległych częściach; plik `.meta.json` jest z części 0, pozostałe różnią się tylko ścieżką `gold`.

| model (próba 0, 30 zadań) | F1 plików | F1 linii | precyzja plików | czułość plików | wszystkie pliki wzorca w odpowiedzi | F1 plików = 1 | udział `glob` |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5-2B Q4_K_S | 0,657 | 0,272 | 0,761 | 0,674 | 17 | 12 | 10,9% |
| DeepSeek V4.1 Flash | 0,698 | 0,393 | 0,666 | 0,851 | 21 | 7 | 4,8% |

- **Selekcja (`F1 plików = 1`, `F1 linii ≥ 0,8`): 0 z 30.** Nauczyciel znajduje więcej, ale dokłada zbędne pliki (średnio 2,2 pliku, wzorzec 2,0; 163 linie wobec 61 u ucznia), więc odpada na precyzji.
- **Po obcięciu odpowiedzi** do pozycji, które trafiają w zmienione linie wzorca: 5 z 30 przy progu linii 0,8 i 15 z 30 przy progu 0,5 (uczeń po tym samym obcięciu: 0 i 7).
- **`glob`:** nauczyciel używa go rzadziej niż uczeń. Same przebiegi tego nauczyciela nie przywrócą `glob`, a spadek `glob` w D-048/D-049 nie musi być przyczyną regresji.
- **Koszt:** 148 zapytań, 0,038 USD według API (górna granica z rejestru 0,086 USD), bez awarii.
- **Nie sprawdzone:** czy SFT na obciętych przebiegach poprawia `dev-tune`; więcej prób na zadanie; inny prompt nauczyciela; przekazywanie rozumowania (`reasoning`) między turami. 30 zadań to mała próba: różnica F1 plików (12 wygranych, 10 przegranych, 8 remisów) nie jest rozstrzygająca.

## D-052: Skąd wziąć więcej zadań treningowych

- **Data:** 2026-12-21
- **Status:** Zapis źródeł na później. Najpierw zbieranie na 672 zadaniach (D-051), trening i pomiar; więcej danych dopiero wtedy, gdy ten kierunek poprawi wynik.
- **Źródła, w kolejności rozważania** (liczby i licencje z Hugging Face, 2026-12-21):

| źródło | zadania | licencja zbioru | uwagi |
|---|---:|---|---|
| reszta SWE-Gym (`eval/cache/train-gold-full.jsonl`) | 1327 kwalifikowanych z 1522 nieużytych | MIT | głównie pandas (526), MONAI (243), moto (238), mypy (153), dvc (105): mała różnorodność |
| `nebius/SWE-rebench` | 21 336 (`test`), w tym 6542 w `filtered` | CC-BY-4.0 | prawdziwe zgłoszenia z wielu projektów; pierwszy wybór po SWE-Gym |
| `nebius/SWE-rebench-V2` | 32 079 | CC-BY-4.0 | nowsza wersja; zawartość nieprzejrzana |
| `SWE-bench/SWE-smith` | 59 136 | MIT | błędy wprowadzone sztucznie, mniej podobne do prawdziwych |
| własne zadania z GitHuba | bez limitu | zależna od projektu | zgłoszenie i poprawka, która je zamknęła; nie trzeba uruchamiać testów projektu, bo oceniamy tylko pliki i linie |

- **Warunek dla każdego źródła:** usunąć zadania i repozytoria z SWE-bench Verified (`assert_no_overlap`, D-005) oraz powtórzenia między zbiorami.
- **Pomiar:** `dev-tune` ma 50 zadań, więc mała poprawa może zginąć w szumie. Przed kolejnym treningiem odłożyć dodatkowe zadania tylko do testów.
- **Nie sprawdzone:** ile zadań z każdego zbioru zostaje po usunięciu nakładania i filtrze 1–5 plików.

## D-053: Porównanie czterech nauczycieli i wybór do zbierania

- **Data:** 2026-12-21
- **Status:** Decyzja: zbieramy GLM-5.3-Flash i Qwen4-35B, po jednej próbie na zadanie
- **Warunki:** te same 30 zadań i ustawienia co w D-051 (jedna próba, temperatura 0, dostawca `deepinfra`, bez przekazywania rozumowania między turami). Koszt według API.

| nauczyciel | F1 plików | czułość plików | F1 linii | dobre bez przycięcia (próg linii 0,8 / 0,5) | dobre po przycięciu (0,8 / 0,5) | koszt 30 zadań |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 0,698 | 0,851 | 0,393 | 0 / 6 | 5 / 15 | 0,038 USD |
| GLM-5.3-Flash | 0,620 | 0,774 | 0,401 | 2 / 5 | 10 / 15 | 0,075 USD |
| MiMo-V2.6-Flash | 0,638 | 0,789 | 0,333 | 1 / 7 | 2 / 12 | 0,035 USD |
| Qwen4-35B-A3B | 0,598 | 0,841 | 0,353 | 1 / 2 | 9 / 18 | 0,040 USD |

- **Wniosek:** żaden model nie wygrywa wyraźnie, ale trafiają w różne zadania. GLM i Qwen razem dają po przycięciu dobry przykład w 14 z 30 zadań (próg 0,8) i 20 z 30 (próg 0,5), najwięcej ze wszystkich par.
- **Nie sprawdzone:** czy druga próba tego samego modelu dałaby tyle samo co drugi model; powtarzalność. Przy 30 zadaniach różnice kilku przykładów mogą być przypadkowe.

## D-054: Jakość drogi do odpowiedzi w danych SFT (puste tury, powtórzenia, tury z błędem)

- **Data:** 2026-12-21
- **Status:** Zmiana w kodzie; wpływ na model niesprawdzony (brak treningu)
- **Problem:** `anna_grep.train.select` sprawdzał końcową odpowiedź (F1 plików i linii), ale nie drogę do niej. W 326 przykładach z `eval/results/sft-strat300.jsonl` i `sft-strat600b.jsonl` jest: 14 tur asystenta bez wywołania narzędzia w 10 przykładach (długie teksty, ok. 13% tokenów celu; w sprawdzonym przykładzie ucięte w pół zdania), 16 powtórzonych wywołań w 14 przykładach i 57 wyników narzędzi zaczynających się od `Błąd` w 44 przykładach. Po treningu na tych danych model robił puste tury (`0 → 8`) i powtarzał wywołania (`8 → 54`), zob. D-048 i D-049. Związek jest **prawdopodobny, ale niepotwierdzony treningiem**.
- **Reguła 1 (`select.py`):** odrzucamy cały przebieg, gdy (a) któraś tura asystenta nie ma wywołania narzędzia (`empty_turn`), albo (b) to samo wywołanie (nazwa i argumenty, bez względu na kolejność kluczy) pojawia się drugi raz, także gdy pierwsze skończyło się błędem, lub wynik narzędzia to komunikat pętli `Same call as in turn ...` (`repeated_call`). Oba powody są w `REASONS` i w raporcie, a sprawdzane są przed limitem prób na zadanie, więc zły przebieg nie zajmuje miejsca dobremu. Próg F1 linii `0,8` bez zmian.
- **Reguła 2 (`sft.py`):** tura asystenta, po której choć jedno wywołanie skończyło się błędem narzędzia (wynik zaczyna się od `Błąd: `), zostaje w tekście jako kontekst, ale wszystkie jej etykiety to `-100`. Wyniki dopasowujemy do tury po pozycji (wiadomości `tool` do następnej tury asystenta), nie po id. Następne tury nadal są celem. `input_ids` bez zmian (kod to sprawdza i odmawia przy różnicy). `sft.meta.json` ma `masked_turns` i `masked_tokens`.
- **Liczby (te same dwa pliki, 326 przykładów):**
  - nowe reguły odrzuciłyby 10 przykładów z pustą turą i 14 z powtórzeniem, razem 24 (żaden nie ma obu); zostałoby 302;
  - `sft --dry-run` na obu plikach bez filtra: 324 przykłady po filtrze długości, `target_tokens=100414` (D-048: `104016`, różnica `3602` = zamaskowane tokeny), `masked_turns=50`, `masked_tokens=3602`;
  - `--dry-run` na 302 przykładach po nowym filtrze: 301 po filtrze długości, `target_tokens=79202`, `masked_turns=41`, `masked_tokens=2846`.
- **Nie sprawdzone:** czy dane po tych zmianach zmniejszają puste tury i powtórzenia po treningu (nie trenowaliśmy); czy po filtrze zostaje dość zadań (302 przykłady w 218 zadaniach z 232); czy maska błędów nie osłabia nauki odzyskiwania po błędzie; pliki `sft-*.jsonl` nie zostały przefiltrowane ani nadpisane (są zapisem poprzednich treningów); skutki w kodzie `collect`/`teacher`/`trim`/`llama` (zmienia je PR #24). Numery D-050 do D-053 są w PR #23 i #24, więc konflikt na końcu tego pliku przy scalaniu jest spodziewany.

## D-055: Odrzucamy przykłady ze zgadniętymi liniami

- **Data:** 2026-12-21
- **Status:** Zmiana w kodzie; wpływ na model niesprawdzony (brak treningu)
- **Problem:** nauczyciele podawali czasem zakresy linii, których nie widzieli w wynikach `grep` ani `read` (np. znaleźli tylko nagłówek funkcji i zgadli jej koniec). Odpowiedź trafia we wzorzec, ale uczy zgadywania numerów.
- **Reguła (`select.py`, `unseen_lines`):** odrzucamy przebieg, gdy model widział mniej niż 80% linii, które podał. Liczniki `answer_lines_seen` i `answer_lines_total` liczy pętla (D-015) i zapisuje `collect`; `select` nie czyta historii drugi raz. Przebiegi bez tych pól odrzuca z błędem; uzupełnia je `train.migrate_seen` (ta sama klasa `SeenLines`, ścieżki `read` rozwiązane także przez dowiązania). Sprawdzamy przed limitem na zadanie.
- **Liczby:** 1344 przebiegi GLM-5.3-Flash i Qwen4-35B (672 zadania, próg F1 linii 0,8): reguła odrzuca 44, zostają 234 przykłady ze 185 zadań. W danych z D-048 dotyczyła 11 z 326 przykładów. DeepSeek jako sędzia wskazał tylko 16 z 44, dlatego reguła jest w kodzie.
- **Nie sprawdzone:** wpływ na model po treningu; próg 80% to wybór, nie wynik porównania.

## D-056: Treningi `sft-v3`–`sft-v5` na danych nauczycieli i pomiar na zadaniach odłożonych

- **Data:** 2026-12-22
- **Status:** Wynik pomiaru (żaden wariant nie zastępuje modelu bez treningu; kolejne treningi na tych samych danych wstrzymane)
- **Dane:** `sft-teachers-final.jsonl` (683 przykłady, 517 zadań SWE-Gym, próg F1 linii `0,8`, reguły D-054; `sha256: ead1928e…`). Po filtrze długości 680, `179876` tokenów celu, `masked_turns=172`.
- **Trening (Colab, A100-80GB, `anna_grep_commit: c512c9c`, LoRA `r=16`, `alpha=32`, `grad_accum=8`, `seed=0`):**

  | wariant | zmiana | `train_loss` | `adapter.gguf` (sha256, pierwsze 8) |
  |---|---|---:|---|
  | `sft-v3` | 1 epoka, `lr=2e-5` | 0,352 | `140a5e6e` |
  | `sft-v3-lr1e4` | 1 epoka, `lr=1e-4` | 0,331 | `0c888262` |
  | `sft-v3-ep3` | 3 epoki, `lr=2e-5` | – | `bdb8f969` |
  | `sft-v4-finish` | cel tylko w turze `finish`, `lr=2e-5` | 0,322 | `312a26e7` |
  | `sft-v4-finish-lr1e4` | jw., `lr=1e-4` | 0,297 | `8d8c3d67` |
  | `sft-v5-lr1e4-ep3` | 3 epoki, `lr=1e-4` | – | `08afba9a` |

- **Pomiar** (M2 Pro, `Q4_K_S`, `temperature=0`, bez progu linii): `dev-tune` (50 zadań, inne projekty niż w treningu, głównie django/sympy) i 120 zadań SWE-Gym odłożonych z treningu (te same projekty co trening; część wspólna `instance_id` z treningiem = 0). Δ to różnica parami z modelem bez treningu, 95% CI z bootstrapu warstwowanego po projekcie. Pliki i skrypt odtwarzający liczby (`compare.py`): `eval/results/sft-v3-v5/`.

  | wariant | `dev-tune` F1 plików / linii | Δ plików [CI] | odłożone F1 plików / linii | Δ plików [CI] | Δ linii [CI] |
  |---|---|---|---|---|---|
  | bez treningu | 0,701 / 0,397 | – | 0,544 / 0,344 | – | – |
  | `sft-v2` (D-049) | 0,639 / 0,413 | −0,062 [−0,136; +0,007] | 0,555 / 0,336 | +0,011 [−0,044; +0,062] | −0,008 [−0,061; +0,043] |
  | `sft-v3` | 0,607 / 0,413 | −0,095 [−0,183; −0,014] | 0,499 / 0,274 | −0,044 [−0,109; +0,018] | −0,071 [−0,130; −0,015] |
  | `sft-v3-lr1e4` | 0,661 / 0,428 | −0,040 [−0,134; +0,047] | 0,564 / 0,366 | +0,020 [−0,047; +0,085] | +0,022 [−0,036; +0,077] |
  | `sft-v3-ep3` | 0,628 / 0,398 | −0,073 [−0,185; +0,031] | **0,581 / 0,384** | +0,037 [−0,024; +0,097] | +0,039 [−0,014; +0,091] |
  | `sft-v4-finish` | 0,550 / 0,208 | −0,151 [−0,257; −0,051] | 0,487 / 0,227 | −0,057 [−0,127; +0,012] | −0,118 [−0,173; −0,063] |
  | `sft-v4-finish-lr1e4` | 0,227 / 0,062 | −0,475 [−0,585; −0,361] | nie zmierzono | – | – |
  | `sft-v5-lr1e4-ep3` | 0,581 / 0,385 | −0,120 [−0,219; −0,028] | **0,590** / 0,362 | +0,046 [−0,015; +0,105] | +0,017 [−0,039; +0,071] |

- **Ustalenia:**
  - Mocniejszy trening (większy `lr` albo więcej epok) poprawia wynik na zadaniach z projektów z treningu, ale żaden zysk nie jest pewny (wszystkie CI obejmują 0), a sprawdzaliśmy 7 wariantów na tych samych 120 zadaniach, więc najlepszy wynik jest zawyżony przez wybór.
  - Na `dev-tune` (inne projekty) każdy wariant ma niższe F1 plików niż model bez treningu; dla `sft-v3`, `sft-v4-finish` i `sft-v5-lr1e4-ep3` CI jest całe poniżej zera. Ponowny pomiar modelu bez treningu na obecnym kodzie dał te same liczby (`0,701 / 0,397`).
  - Uczenie tylko tury `finish` (`sft-v4-*`) szkodzi: `sft-v4-finish-lr1e4` w ogóle przestaje używać narzędzi (w sprawdzonych przebiegach od razu wywołuje `finish`, 26 z 50 awarii).
  - Podział 120 odłożonych zadań według tego, czy plik wzorca był w odpowiedziach treningowych (91 tak, 29 nie): `sft-v3-ep3` zyskuje tylko w pierwszej grupie (Δ plików +0,063 wobec −0,043), ale `sft-v5-lr1e4-ep3` zyskuje też w drugiej (+0,077, CI −0,063…+0,208). Hipoteza „model uczy się projektów, a nie szukania” jest więc możliwa, ale niepotwierdzona.
- **Decyzja:** nie trenujemy dalej na tym samym zbiorze z innymi hiperparametrami. Następny krok wymaga zmiany danych (zadania z większej liczby projektów, zob. D-052), a ocena ma się opierać na `dev-tune`, nie na zadaniach z projektów treningowych.
- **Nie sprawdzone:** pomiar `sft-v4-finish-lr1e4` na zadaniach odłożonych (trzy razy przerwany błędem `git fetch`: „shallow file has changed since we read it”, prawdopodobnie kolizja z automatycznym `git gc` w `eval/work`); powtarzalność wyników przy innym `seed`; zgodność adapterów `sft-v3`–`sft-v5` między PyTorch a `llama-server`; wagi PEFT `sft-v3-ep3` nie zostały pobrane z Colaba (jest tylko `adapter.gguf`).

## D-057: macOS w CI dopiero po merge na `main`

- **Data:** 2026-12-22
- **Status:** Przyjęta (decyzja Macieja)
- **Uzupełnia:** D-018, D-030
- **Decyzja:** na PR CI działa tylko na Ubuntu; po pushu na `main` na Ubuntu i macOS. Z wymaganych testów rulesetu `Protect main` usunięto `check (macos-latest)`.
- **Dlaczego:** kolejka maszyn macOS u GitHuba blokowała merge (PR #27: job nie dostał maszyny po 15 minutach).
- **Koszt:** błąd tylko na macOS widać dopiero po merge. Sprawdzaj przebieg CI na `main`.

## D-058: Egzamin `fresh` i pomiar ColGrep-Agent-2B w naszym harnessie

- **Data:** 2026-12-22
- **Status:** Wynik pomiaru
- **Uzupełnia:** D-004, D-019, D-022, D-027, D-043
- **Egzamin:** `eval/tasks/gold_fresh.jsonl`, 206 zadań z 81 projektów Pythona na GitHubie. Zgłoszenie i poprawka scalona od 2026-10-12, czyli po ostatniej zmianie wag ColGrepa. Najwyżej 5 zadań z projektu, bez projektów z SWE-bench Verified i SWE-Gym (także po zmianie nazwy). Zbiera je `harness/fresh.py`; treści zgłoszeń są poza gitem.
- **Po co:** 50 zadań `dev-tune` dawało niepewność około ±0,1, czyli tyle, ile wynosi szukana poprawa.
- **Ręczna poprawka:** po zebraniu usunięto `firewalld__firewalld-1639` (dwa pliki różnią się tylko wielkością liter, więc macOS nie odtworzy drzewa). Reguła `dirty_checkout` odrzuca teraz takie zadania sama.
- **Model rywala:** ColGrep-Agent-2B w Q8 (2,68 GB) ma `reference_only`: limit D-019 go nie dotyczy, a `anna-grep serve` go nie oferuje.
- **Wyniki** (nasze narzędzia, budżet D-020, `temperature=0`; Δ parami do MiniCPM5-2B, 95% CI z losowania całych projektów):

  | system | F1 plików | F1 linii | awarie | Δ plików [CI] | Δ linii [CI] |
  |---|---|---|---|---|---|
  | MiniCPM5-2B `Q4_K_S` bez treningu | 0,673 | 0,484 | 5 | – | – |
  | ColGrep-Agent-2B `Q8_0` | 0,659 | 0,346 | 17 | −0,013 [−0,061; +0,032] | −0,138 [−0,186; −0,093] |
  | `rg` | 0,289 | 0,116 | 7 | −0,384 [−0,438; −0,326] | −0,367 [−0,426; −0,307] |

- **Ustalenia:**
  - W plikach remis, w liniach ColGrep jest gorszy. Podaje krótkie zakresy (mediana 4 linie w odpowiedzi wobec 31,5): precyzja linii 0,62 wobec 0,57, kompletność 0,31 wobec 0,51.
  - MiniCPM5-2B jest najsłabszy w zadaniach z 2–5 plikami (F1 plików 0,51 wobec 0,75 przy jednym) i bez ścieżki w opisie (0,57 wobec 0,85).
  - `oracle-agent` ma 1,0 w 182 zadaniach. W 24 wzorzec ma ponad 10 pozycji i nie mieści się w limicie `finish`; bez nich wniosek jest ten sam.
  - `dev-tune` (50 zadań): ColGrep 0,621 / 0,337, 9 awarii; MiniCPM5-2B 0,701 / 0,397, 1 awaria.
- **Czego to nie mówi:** nie ocenia RL firmy LightOn. ColGrep był uczony z własnym narzędziem `colgrep` i 10 turami, u nas miał inne narzędzia i 4 tury. Kompresja też była różna (Q8 i Q4).
- **Zasada:** `fresh` nie służy do strojenia. Następny raz używamy go w AG-015.
- **Korekta D-043:** zdanie, że przedział F1 plików MiniCPM5-2B nie zachodzi na żaden inny model, jest błędne: [0,738; 0,855] zachodzi na [0,448; 0,787] modelu Qwen3.5-2B. Średnie (0,777 i 0,535), linie i awarie (0 i 21) dalej wskazują MiniCPM5-2B. Różnicy parami nie policzono.
- **Nie sprawdzone:** ColGrep z własnymi narzędziami; nowsze modele bazowe (AG-016); powtarzalność przy innym `seed`; czasy.

## D-059: Dogrywka D-023 (AG-016): zostaje MiniCPM5-2B

- **Data:** 2026-12-22
- **Status:** Wynik pomiaru; reguła zmiany modelu (ustalona w AG-016 przed pomiarem) nie jest spełniona, więc zostaje MiniCPM5-2B
- **Uzupełnia:** D-019, D-023, D-038, D-043
- **Przebiegi:** `dev-select` (99 zadań), bez treningu, M2 Pro (Metal), llama.cpp 6e782a1 (ma już obsługę LFM3, aktualizacja nie była potrzebna), commit `13224a2` (po rebase na #37 to `563fd4c`, ta sama zmiana), te same ustawienia D-033. Pliki `eval/results/agent-*-dev-select-path-none.*`. MiniCPM5-2B zmierzony od nowa na tej samej maszynie (D-044: z Linuksa było 0,777).
- **Prefill:** LFM3 i Qwen3.5-4B zaczynają wywołanie od `<tool_call>`; test dymny kroku odpowiedzi przeszedł w obu.
- **Wyniki** (bez progu linii; Δ parami do MiniCPM5-2B, 95% CI z losowania całych repozytoriów):

  | Model | Plik | F1 plików | F1 linii | awarie | Δ plików [CI] | Δ linii [CI] | czas, mediana |
  |---|---|---|---|---|---|---|---|
  | MiniCPM5-2B `Q4_K_S` | 1,498 GB | 0,753 | 0,495 | 0 | – | – | 9,0 s |
  | LFM3-1.7B `Q4_K_M` | 1,100 GB | 0,663 | 0,402 | 15 | −0,090 [−0,337; +0,002] | −0,094 [−0,283; −0,009] | 5,7 s |
  | Qwen3.5-4B `Q4_K_S` | 2,590 GB | 0,741 | 0,457 | 5 | −0,012 [−0,131; +0,043] | −0,038 [−0,154; +0,024] | 16,9 s |

- **Ustalenia:**
  - LFM3 pisze ścieżki od `/` (np. `/astropy/coordinates/sky_coordinate.py`), a harness je odrzuca (D-038): 103 ze 123 błędów narzędzi i 4 z 15 awarii. Nie sprawdziliśmy, jaki miałby wynik, gdyby harness lub prompt to obsłużył; to byłby osobny wariant.
  - Większy model (Qwen3.5-4B) nie jest lepszy, więc nie ma powodu podnosić limitu D-019 ani mierzyć K2-Horizon-3.7B.
- **Licencja (D-010):** LFM Open License v1.0 pozwala na modele pochodne, ale użycie komercyjne tylko przy rocznym przychodzie poniżej 10 mln USD; ograniczenie przeszłoby na douczone wagi.
- **Nie sprawdzone:** powtarzalność przy innym `seed`; zalecane przez Liquid AI próbkowanie (`temperature 0.1`, `repeat penalty`); czasy LFM3 są częściowo zawyżone, bo w tle działała Ollama.

## D-060: Przygotowanie GRPO (AG-ML-2): trening w naszej pętli i plan pilota

- **Data:** 2026-12-22
- **Status:** Pilot zakończony 2026-12-23 (wyniki na końcu wpisu); pełny trening czeka na decyzję Macieja
- **Uzupełnia:** D-045, D-048, D-056
- **Kod:** `anna_grep/train/rollout.py` (przebieg na tokenach), `grpo.py` (trener), `rl_tasks.py` (wybór zadań), `notebooks/grpo_colab.ipynb`.
- **Pętla:** trening używa `run_episode`, a nie `environment_factory` z TRL, więc model widzi ten sam schemat `finish`, noty o budżecie i krok tylko-odpowiedź co w użyciu. TRL (`rollout_func`, `env_mask`) liczy tylko stratę i aktualizuje LoRA.
- **D-045 mówiło, że model bazowy nie daje sygnału, bo nie kończy odpowiedzi.** To dotyczyło pętli TRL. W naszej pętli 3550 z 3616 zapisanych przebiegów (98%) kończy się poprawną odpowiedzią (D-047). SFT nie jest więc potrzebne, żeby GRPO miało sygnał.
- **Nagroda:** `0,5 · F1 plików + 0,5 · F1 linii`, liczona po ucięciu do 5 plików i 200 linii (D-029), czyli z tego, co `locate` domyślnie oddaje. Bez ucięcia model dostawałby punkty za pozycje, których użytkownik nie zobaczy (dotyczy 193 z 2712 zapisanych prób). Na 904 zadaniach po 3 losowane próby (zapisane przebiegi modelu bez treningu) wszystkie próby dostają tę samą nagrodę w:

  | nagroda | zadania bez sygnału |
  |---|---:|
  | samo F1 plików | 50,7% |
  | samo F1 linii | 35,4% |
  | średnia obu | 26,2% |

- **Zadania:** `eval/tasks/rl_train.jsonl`, 667 zadań z 11 projektów SWE-Gym: 904 minus 237 bez sygnału. Zero wspólnych ze 120 odłożonymi i z SWE-bench Verified. Kolejność przeplata projekty.
- **Format wartości:** MiniCPM5 bez gramatyki pisze `finish` jako literał Pythona (`[{'path': …}]`), bo tak renderuje go szablon czatu, a gramatyka llama-server wymusza JSON. W treningu prefill kroku odpowiedzi kończy się na `[{"path": "`, czyli tam, dokąd gramatyka i tak prowadzi, a parser przyjmuje oba zapisy. **Uwaga do D-046–D-056:** cele SFT były renderowane tym samym szablonem, więc SFT uczyło zapisu, którego produkt nie dopuszcza. Czy to pogorszyło wyniki SFT, nie sprawdziliśmy.
- **Ustawienia pilota:** 20 kroków, 2 zadania × 8 prób na krok, LoRA `r=16`, `lr=1e-5`, temperatura 0,8, `dr_grpo` bez dzielenia przez odchylenie, bez kary KL. Wartości są punktem startu, nie wynikiem strojenia.
- **Co pilot ma rozstrzygnąć:** czy przechodzi bez błędu pamięci, ile trwa krok (z tego koszt pełnego treningu), ile grup nie ma sygnału i ile wywołań jest źle zapisanych. Punkt odniesienia: na tych samych 40 zadaniach model bez treningu w llama.cpp ma średnią nagrodę 0,486 [0,412; 0,561] i 4,2% awarii. Wyraźnie niższa nagroda na początku pilota znaczy, że pętla treningowa różni się od produktu, i trzeba to naprawić przed pełnym treningiem. 20 kroków nie mówi nic o jakości.
- **Warunki startu:** (1) zamrożone narzędzia (AG-015); (2) szacunek kosztu podany Maciejowi przed startem na płatnym GPU. Warunek „najpierw dodatni SFT” (D-045, D-048) **zniesiony decyzją Macieja 2026-12-22**: w naszej pętli GRPO ma sygnał bez SFT.
- **Sprawdzone:** 2947 tur z zapisanych przebiegów (co szósty przebieg) przez prawdziwy szablon i parser: 0 różnic. Dwa kroki prawdziwego `GRPOTrainer` (TRL 1.20.0) na losowym mini-modelu: wszystkie 28 macierzy LoRA się zmieniają. `--prepare-only` na 4 prawdziwych zadaniach.
- **Nie sprawdzone:** nic nie działało jeszcze na CUDA ani z vLLM (wersje w `notebooks/grpo-requirements.txt` tylko się rozwiązują); prawdziwe wagi w tej pętli; zużycie pamięci i czas; jak często model zapisuje turę inaczej niż szablon (`drift_turns` w dzienniku). Dane pochodzą z 11 projektów, więc ryzyko z D-056 (model uczy się projektów) zostaje; oceniamy na `dev-tune`.
- **Próba na GPU 2026-12-23 (L4, 23 GB; Colab nie miał wolnego A100):** instalacja, vLLM, 2 kroki treningu i zapis adaptera przeszły (torch 2.13.0, vLLM 0.30.0, TRL 1.20.0). Szczyt pamięci 21,4 GB, 406 s na 2 kroki, `drift_turns` 0, tokeny sekwencji zgodne z ponownym kodowaniem w 64 z 64 tur. Dlatego pilot dalej wymaga A100, a notatnik odmawia pracy na innej karcie.
- **Znaleziony błąd:** 6 z 32 prób zakończyło się porażką (w llama.cpp na 40 zadaniach 4,2%). Zbadany krok 0 (5 porażek): model pisał numery linii w cudzysłowie (`"start_line": "55"`), czego gramatyka llama-server nie dopuszcza. Trening przyjmuje teraz taki zapis jako liczbę; niedomknięty cudzysłów (`"53}]`) dalej daje nagrodę 0.
- **Pilot 2026-12-23 (A100 80 GB, commit `7bd275e`, 20 kroków, 40 zadań, 320 prób): przeszedł bez awarii.** 892 s treningu (45 s na krok), szczyt pamięci 37,5 GB, `drift_turns` 0, najdłuższa sekwencja 15 927 tokenów. Średnia nagroda 0,488 (punkt odniesienia 0,486), więc pętla treningowa zgadza się z produktem. Bez sygnału 3 z 40 grup. Adapter zapisany i zamieniony na GGUF. Wyniki: Dysk Google Macieja, `anna-grep/grpo-runs/grpo-pilot` (`adapter.gguf` sha256 `79e6109e…1edf82ea`). O jakości adaptera pilot nic nie mówi.
- **Złe odpowiedzi w pilocie:** 15 z 320 (4,7%): 10 bez poprawnych pozycji, 5 nieczytelnych. Wśród odpowiedzi z pierwszego kroku jest `"end_line": -1`, czego gramatyka llama-server nie dopuszcza. Przed pełnym treningiem do rozważenia: gramatyka w kroku odpowiedzi także w vLLM.
- **Koszt:** maszyna A100 z dużą ilością RAM zużywa 13,1 jednostki Colaba na godzinę (odczyt z Colaba). Jedno przejście przez 667 zadań to ok. 334 kroki, czyli ok. 4,2 h i 55 jednostek przy tej stawce. Maciej nie chce opcji dużej ilości RAM (używaliśmy ok. 6 ze 167 GB).


## D-061: `--grep-scope` wchodzi do zestawu narzędzi, `finish` w zapisie Pythona nie (AG-011, AG-017)

- **Data:** 2026-12-23
- **Status:** Wynik pomiaru; reguła „kiedy zostaje” z KANBAN.md
- **Uzupełnia:** D-041, D-044, D-056
- **Przebiegi:** `dev-tune` (50) i odłożone SWE-Gym (120), bez treningu, M2 Pro, commit `c774a2f`, baza i warianty z tej samej nocy. Tabele i skrypt: [eval/results/ag-017](eval/results/ag-017/README.md).
- **Wyniki** (170 zadań, Δ parami do bazy, 95% CI z bootstrapu warstwowanego po projekcie):

  | Wariant | Δ F1 plików | Δ F1 linii | awarie (baza 5) |
  |---|---|---|---|
  | `--grep-scope` | +0,035 [+0,010; +0,061] | +0,013 [−0,012; +0,036] | 2 |
  | `--answer-format python` | +0,000 [−0,002; +0,002] | −0,013 [−0,029; +0,003] | 6 |

- **Decyzja:** do AG-015 wchodzą `--grep-scope` i `--grep-rank` (AG-013). Odpowiedź zostaje w JSON-ie; przełącznik `--answer-format python` zostaje w kodzie, domyślnie wyłączony.
- **Nie sprawdzone:** oba warianty razem (AG-015), inny `seed`, GPU.

## D-062: Zamrożony zestaw narzędzi do końca RL (AG-015)

- **Data:** 2026-12-23
- **Status:** Przyjęte; narzędzi nie zmieniamy do końca RL
- **Uzupełnia:** D-058, D-060, D-061
- **Zestaw:** `--grep-scope --grep-rank`, `read` z AG-014, odpowiedź w JSON-ie, bez `--path-hints`.
- **170 zadań** (`dev-tune` + odłożone), Δ parami do bazy: F1 plików 0,589 → 0,629, +0,040 [+0,008; +0,071]; F1 linii 0,361 → 0,388, +0,027 [−0,010; +0,063]. Zestaw nie jest gorszy od żadnego wariantu osobno.
- **`fresh`** (206 zadań, jeden pomiar), Δ parami do D-058: F1 plików 0,673 → 0,687, +0,015 [−0,008; +0,041]; F1 linii 0,484 → 0,499, +0,015 [−0,005; +0,036]; awarie 5 → 6. Średnie rosną, ale poprawa na świeżych zadaniach **nie jest potwierdzona**. Reguła zapisana przed pomiarem wymagała tylko, żeby nie spadły.
- **Dowody:** [eval/results/ag-015](eval/results/ag-015/README.md).
- **Uwaga do pilota (D-060):** nagroda odniesienia 0,486 pochodzi ze starych narzędzi, więc z nowymi może być trochę inna.
- **Zrobione (AG-018, PR #49):** `locate` w trybie agenta włącza `--grep-scope` i `--grep-rank`; `--mode rg` bez zmian.
- **Nie sprawdzone:** inny `seed`, GPU.

## D-063: Złe odpowiedzi w treningu losujemy od nowa, bez gramatyki w vLLM (AG-RL-1)

- **Data:** 2026-12-23
- **Uzupełnia:** D-060
- **Przyczyny (pilot, 320 prób, 322 zapisane tury z `finish`):** 15 porażek = 10 „bez poprawnych pozycji” i 5 „nieczytelne”. Z 12 złych zapisów 11 gramatyka llama-server by zablokowała: 5 niedomkniętych cudzysłowów (`"53}]`), 5 pozycji bez `end_line` lub `start_line`, 1 `end_line: -1`. Jeden (`end_line` < `start_line`) i pozostałe porażki (np. zła ścieżka) gramatyka przepuszcza, więc w produkcie też są porażką.
- **Decyzja:** turę z `finish` niezgodnym ze schematem narzędzia albo nieczytelnym losujemy od nowa (najwyżej 64 próby). Do sekwencji idzie tylko przyjęta, z logprobami modelu bez maski. Dziennik ma `rejected_answers` i `blocked_answer`.
- **Czemu nie gramatyka:** TRL 1.20.0 w ścieżce `rollout_func` ustawia `sampling_mask = None`, więc logproby po odcięciu tokenów dałyby obciążoną poprawkę importance sampling; do tego parametry próbkowania w trybie `colocate` są wspólne dla wszystkich tur.
- **Różnica wobec produktu:** to losowanie warunkowe całej tury, a gramatyka odcina tokeny po jednym, więc rozkłady nie są identyczne. Zapisy, które parser czyta na te same wartości (`"55"`, literał Pythona), zostają przyjęte jak w D-060.
- **Limit prób:** pierwsza próba na GPU (L4, limit 8) miała 1 na 32 odpowiedzi nadal blokowaną (`pandas-52036`: 8 złych losowań z rzędu; 14 odrzuceń w 32 przebiegach). Błędy są skupione w pojedynczych kontekstach, więc limit to 64. To nie jest gwarancja: taki przypadek zostaje w dzienniku jako `blocked_answer`. Gwarancję dałaby gramatyka jako ostatnia próba z tokenami odpowiedzi poza stratą; nie zrobione.
- **Próba na GPU 2026-12-23 (L4, A100 niedostępne, commit `e33e9a4`, limit 64):** 2 kroki przeszły, 32 przebiegi, 21 odrzuconych losowań (najwięcej 17 w jednym przebiegu), 0 blokowanych. Trening 416 s, szczyt 20,69 GB z 22. Na L4 potrzebne były `--vllm-memory 0.38` i `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; przy domyślnych 0.3 vLLM nie startuje, przy 0.4 bez drugiej zmiennej brakło pamięci w 2. kroku.

## D-064: Poważny trening GRPO w dwóch etapach, ze wznawianiem i walidacją (AG-RL-3)

- **Data:** 2026-12-23
- **Status:** Etap 1 (300 kroków) i etap 2 (do kroku 1300) zrobione; krok do produktu czeka na decyzję Macieja (AG-RL-7)
- **Uzupełnia:** D-060, D-062, D-063
- **Zadania:** `eval/tasks/rl_mixed.jsonl`, 667 z SWE-Gym i 2000 z SWE-rebench (1234 projekty) w losowej, stałej kolejności. Przeplatanie po projektach (`interleave`) nie pasuje: SWE-rebench ma najwyżej 3 zadania na projekt, więc koniec treningu składałby się z samych 11 projektów SWE-Gym.
- **Etapy:** 300 kroków, potem do 1300 (`--resume`, większe `--max-steps`). Limit 1300 zamiast pełnych 1333 zostawia 67 zadań zapasu na repozytoria, których nie uda się pobrać.
- **Punkty kontrolne:** co 100 kroków prosto na Dysk, z optymalizatorem. Punkt liczy się dopiero z plikiem `complete.json` (sumy plików), bo maszyna może zniknąć w połowie zapisu. Wznowienie odmawia, gdy zmieniły się ustawienia albo kolejność zadań. Przerwanie przed pierwszym punktem (krok 100) zaczyna trening od zera.
- **Walidacja:** 150 zadań z osobnych projektów, po 2 próby, w kroku 0 i co 100 kroków, z temperaturą treningu (0,8), a nie zachłannie jak w produkcie: ponowne losowanie odpowiedzi z D-063 przy temperaturze 0 dawałoby w kółko to samo.
- **Zatrzymanie:** gdy ta sama miara (F1 plików albo F1 linii) w dwóch pomiarach z rzędu ma cały 95% przedział różnicy do kroku 0 poniżej zera. Jeden pomiar nie wystarcza, bo przy kilkunastu pomiarach fałszywy alarm byłby prawdopodobny.
- **Najlepszy krok** wybieramy po nagrodzie na walidacji, więc jego wynik na walidacji jest zawyżony. O jakości rozstrzyga `dev-tune` na Macu.
- **Treść zgłoszenia** bierzemy ze zbioru, z którego pochodzi zadanie. SWE-Gym i SWE-rebench mają 78 wspólnych zadań z różną treścią (zwykle końcowa spacja), więc łączenie obu zbiorów w jeden słownik przerywało każdy start.
- **Sprawdzone:** prawdziwy `GRPOTrainer` na losowym mini-modelu (Mac): 2 kroki + wznowienie do 4 dają te same wagi i zadania co 4 kroki bez przerwy.
- **Etap 1 (2026-12-23, Colab, A100 40 GB bez dużego RAM, kod `8c152ee`):** próba 2 + 2 kroki ze wznowieniem i walidacją z vLLM przeszła. 300 kroków razem z walidacją trwało 14 469 s, szczyt pamięci karty 27,73 GB. Colab pokazywał 9,59 jednostki/h; cały etap zużył ok. 40 jednostek (ok. 4 USD). Wynik w `Q4_K_S` na 407 zadaniach `fresh-extra`: F1 plików +0,070 [+0,046; +0,094], F1 linii +0,086 [+0,058; +0,114], ale czas zadania 17 → 31 s ([wyniki](eval/results/ag-rl-3/README.md)).
- **Karta:** wymóg 80 GB zniesiony, notatnik przyjmuje A100 od 40 GB. Colab bez dużego RAM przydzielił kartę 40 GB.
- **Etap 2 (2026-12-25, Colab A100):** kroki 300 → 1300 wznowione na nowej maszynie, 61 037 s, 166 jednostek (ok. 16,60 USD). Na walidacji krok 800 był lepszy od 300, ale w `Q4_K_S` na 407 zadaniach `fresh-extra` nie jest: F1 plików −0,018 [−0,039; +0,003], F1 linii −0,003 [−0,027; +0,021], czas zadania 31 → 32 s ([wyniki](eval/results/ag-rl-3/README.md)).
- **Nie sprawdzone:** powtórka z innym ziarnem; dlaczego walidacja i egzamin się rozjechały.

## D-065: Krok 800 z limitem 512 tokenów na turę jako kandydat do produktu (AG-RL-8)

- **Data:** 2026-12-26
- **Status:** Propozycja; krok do produktu wybiera Maciej (AG-RL-7)
- **Uzupełnia:** D-062, D-064
- **Limit:** `--tool-turn-tokens 512` dla modelu po treningu. Na 150 zadaniach `rebench-val` krok 800 zużywa o 76 tokenów na zadanie mniej [−106; −47], a straty trafności nie widać: F1 plików +0,003 [0,000; +0,008], F1 linii −0,007 [−0,024; +0,004]. Dopisek w prompcie (`--finish-now`) odrzucony: tak samo dużo uciętych tur, oszczędność niepewna.
- **Krok:** z 300, 500, 800, 1000 i 1200 do potwierdzenia weszły 800 i 1200. Na 99 zadaniach `dev-select` różnicy między nimi nie widać (pliki +0,001, linie +0,013, oba przedziały obejmują zero), a 1200 zużywa o 247 tokenów więcej. Przy remisie wygrywa krótszy, czyli 800.
- **Zysk z treningu na `dev-select`, krok 800:** F1 plików 0,754 → 0,800, +0,045 [+0,010; +0,080]; F1 linii +0,037 [−0,014; +0,096], niepewne. Koszt: 250 → 537 tokenów na zadanie.
- **Odstępstwo od D-026:** `dev-select` był tylko do konkursu modeli bazowych. Za zgodą Macieja posłużył do potwierdzenia kroku, więc do oceny gotowego modelu zostaje `test`.
- **Przyczyna długich odpowiedzi zostaje:** limit tylko ją przycina. Kara za zbędne pisanie należy do planu następnego treningu (AG-RL-11).
- **Dowody:** [eval/results/ag-rl-8](eval/results/ag-rl-8/README.md).
- **Nie sprawdzone:** wpływ limitu na czas zadania; `fresh-extra` z limitem.

## D-066: Koniec eksperymentu

- **Data:** 2026-12-28
- **Status:** Przyjęte
- **Decyzja:** Nie rozwijamy dalej `anna-grep` i nie robimy następnego treningu. Kod, wyniki i adaptery zostają. Propozycja z D-065 zostaje bez rozstrzygnięcia.
- **Powód:** Agent sam decyduje, czy użyje narzędzia, a w próbach go nie wybierał:
  - Zwykła sesja OpenCode (DeepSeek V4.1 Flash) w projekcie w Ruście: 0 użyć `locate`, choć serwer był podłączony.
  - Pytanie bez nazw symboli w tym samym projekcie, po jednym przebiegu: 0 użyć u Claude Haiku i DeepSeek V4.1 Flash. Nowy opis narzędzia, który mówił, kiedy je wybrać, nic nie zmienił, więc go nie wprowadzamy.
  - Haiku odpowiedział w 15–17 s. Wymuszone pojedyncze pytanie do `anna-grep`, na innym repozytorium, trwało z całą turą agenta 50–66 s.
- **Co się udało:** trening podniósł trafność (D-064), a serwer sam startuje i zwalnia pamięć (AG-019).
- **Lekcja:** najpierw sprawdzić, czy agent sięga po narzędzie i czy na tym zyskuje, najlepiej na prostej wersji z gotowym modelem. Dopiero potem zbierać dane i trenować. F1 na zbiorze zadań nie odpowiada na to pytanie.
- **Nie sprawdzone:** duże repozytoria i projekty w Pythonie, powtórzenia, trafność odpowiedzi agenta z narzędziem i bez niego. To mała próba, a nie dowód, że pomysł nie może działać.
- **Kiedy wrócić:** gdy wyszukiwanie zacznie być mierzalnym kosztem w pracy agentów albo mały model będzie odpowiadał w kilka sekund.

## D-067: Wtopiony krok 300 (`Q4_K_S`) jako domyślny model produktu (AG-RL-4, AG-RL-7)

- **Data:** 2026-12-28
- **Status:** Przyjęte (decyzja Macieja)
- **Uzupełnia:** D-064, D-065, D-066 (rozstrzyga propozycję z D-065 wyborem kroku 300 z limitem 512)
- **Dlaczego krok 300 zamiast 800:** na `dev-select` (99 zadań, limit 512) krok 300 osiągnął F1 plików `0,799` (równo z 800: `0,800`), najwyższe F1 linii `0,564` (800: `0,543`, 1200: `0,556`), `0` awarii i prawie dwa razy węższe zakresy linii (`63,5` vs `120,0` linii/zad). Na `fresh-extra` (407 zadań) krok 300 też był najlepszy (`0,697` / `0,482`, 4 awarie vs 10).
- **Wtopienie i szybkość (AG-RL-4):** adapter `ag-rl-3-300.gguf` wtopiony w `MiniCPM5-2B-F16.gguf` (`llama-export-lora`) i skwantyzowany do `Q4_K_S` (`llama-quantize`, oba z przypiętego `llama.cpp` `6e782a1e6`): rozmiar `1 498 481 632 B` (< limit D-019), sha256 `58bcb2cc9022e2d3c394fea0fcb7a648b0a5a85b4f779c9993da0e54ad6a6c5d`. Naprzemienny pomiar (3×5 zadań `dev-tune`, kwadrat łaciński, limit 512):

  | Wariant | Gen (tok/s) | Prefill (tok/s) | Tokeny/zad (med) | Czas/zad (med) |
  |---|---:|---:|---:|---:|
  | bazowy (bez adaptera) | 70,2 | 561,4 | 293 (270) | 16,7 s (16,3 s) |
  | osobny `--lora` (krok 300) | 59,6 | 514,1 | 535 (486) | 25,5 s (26,1 s) |
  | wtopiony `Q4_K_S` (krok 300) | 67,2 | 551,7 | 425 (388) | 24,9 s (20,5 s) |

  Osobny adapter zabierał ok. 15% szybkości generowania; wtopienie odzyskuje 96% prędkości bazy.
- **Trafność wtopionego pliku (`dev-select`, 99 zadań, limit 512):** F1 plików `0,783`, F1 linii `0,556`, `0` awarii, mediana `19,9 s` (vs `25,8 s` z osobnym adapterem), `492` tokenów/zad (`60,9` linii/zad). Różnica do osobnego adaptera mieści się w szumie (pliki `−0,016 [−0,057; +0,020]`, linie `−0,008 [−0,062; +0,048]`).
- **Dystrybucja i domyślne użycie (AG-RL-7):** plik `anna-grep-minicpm5-2b-step300-Q4_K_S.gguf` wystawiony na GitHub Releases (`MoviaQ/anna-grep`, tag `weights-v0.1`), przypięty przez `ReleaseFile` (rozmiar + sha256) pod kluczem `DEFAULT_MODEL = "anna-grep-minicpm5-2b-q4_k_s"` z domyślnym `default_tool_turn_tokens=512`. Użytkownik nie potrzebuje już `llama-quantize` ani pobierania 5 GB `F16`; `serve`, `locate` i `mcp --auto-serve` używają go domyślnie bez podawania `--model`.
- **Nie sprawdzone:** pomiar wtopionego pliku na nietkniętym `test` (`AG-ML-2`) ani na `fresh-extra`.
