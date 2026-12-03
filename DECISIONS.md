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
