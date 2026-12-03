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
- **Limit wyjścia:** wspólny dla wszystkich systemów (propozycja: 10 plików i 300 linii). Wartość do zatwierdzenia.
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
