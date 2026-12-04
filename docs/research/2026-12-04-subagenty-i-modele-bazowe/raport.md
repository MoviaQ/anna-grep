# Wygraj na liniach i sekundach, nie na plikach

Mały lokalny subagent do wyszukiwania kodu (1–1,5 GB) ma realną szansę dać coś nowego, ale nie w formie „lokalny mały model zwraca pliki i zakresy linii”. To już istnieje: LightOn wydał w październiku 2026 **ColGrep-Agent-2B**, otwarty model (Apache-2.0), który robi dokładnie to i ma instalatory do Claude Code, Codex i OpenCode ([HF](https://huggingface.co/lightonai/colgrep-agent-2B)). Jego słabe punkty są jednak zmierzone i powtarzają się w całej literaturze. Po pierwsze, **F1 linii (zgodność zwróconych linii z wzorcem) wynosi tylko 16–20%** nawet u modeli 27–31B. Po drugie, w teście LightOn z Claude Code delegowanie wyszukiwania **wydłużyło średni czas pytania z 13,0 s do 21,6 s** i nieznacznie obniżyło trafność (83,3% → 80,8%), choć koszt spadł o 40% ([LDS](https://letsdatascience.com/news/lighton-tells-lds-why-finding-the-right-file-is-not-enough-b73a7670)). Po trzecie, model waży około 2,5 GB w Q8 i nikt nie opublikował jego dokładności po kwantyzacji 4-bitowej. Niezależne badania mówią to samo: subagent oszczędza tokeny głównego agenta (średnio −37% tokenów lokalizacji i −23% wszystkich tokenów), ale **błędne wskazania obniżają skuteczność napraw**, a silne modele główne zyskują tylko na koszcie, nie na trafności ([SHERLOC](https://arxiv.org/pdf/2606.24820)). Pieniądze da się więc oszczędzić, ale skromnie (centy na pytanie, dziesiątki dolarów miesięcznie przy intensywnym użyciu API, zero przy abonamencie ryczałtowym). Czas lokalnie na razie się traci, nie zyskuje. Najlepsza droga dla anna-grep to cztery konkretne, falsyfikowalne zakłady: precyzyjne zakresy linii (dociąganie do granic składni plus nagroda za pokrycie i ciasność), krótka trajektoria ze skompresowanymi wynikami narzędzi (żeby wygrać na sekundach na laptopie), odporność na kwantyzację Q4 i skalibrowana pewność („wiem / nie wiem”). Każdy z nich da się wstępnie sprawdzić na MacBooku za 0–20 USD, zanim wyda się pieniądze na GPU. Jest jeszcze jedna zmiana względem wcześniejszego planu: wybór Qwen3-1.7B jako modelu bazowego trzeba ponownie otworzyć. Najlepszy wydany model tej klasy jest zbudowany na MiniCPM5-2B, nie na Qwen3-1.7B.

## Streszczenie na jedną stronę

**Pytanie.** Czy anna-grep może zbudować mały lokalny subagent wyszukiwania kodu, czyli pomocniczego agenta, któremu główny agent (Claude Code, Codex, OpenCode) zleca znalezienie miejsc w kodzie, a ten zwraca pliki i zakresy linii? Ma mieć do 4 tur i do 8 równoległych, tylko czytających wywołań narzędzi. Czy może przy tym zrobić coś lepszego i nowego, i czy to się użytkownikowi opłaci?

**Krótka odpowiedź.** Tak, ale tylko jeśli projekt wygra w wąskich, mierzalnych wymiarach, w których istniejące rozwiązania są słabe. Nie wystarczy samo istnienie.

- **Co już jest.** Zamknięte subagenty (SWE-grep firmy Cognition, WarpGrep firmy Morph, Relace FAS) używają tego samego wzorca co projekt: mały model trenowany RL (uczeniem ze wzmocnieniem), 4 tury, około 8 równoległych wywołań grep/read, wynik jako pliki z zakresami linii, nagroda F0,5. Wszystkie ich liczby to deklaracje producentów. Wśród modeli otwartych jest ColGrep-Agent-2B (lokalny, z zakresami linii) i CodeScout (bez zakresów linii, serwowany przez vLLM). Claude Code Explore to nie osobny model, tylko ogólny model z ograniczonymi narzędziami. Od lipca 2026 domyślnie dziedziczy model sesji (do Opus), a nie Haiku ([Claude Code W27](https://code.claude.com/docs/en/whats-new/2026-w27)).
- **Czy się opłaca.** Najlepiej udokumentowana korzyść to **20–40% mniej tokenów głównego modelu**. Korzyść dla trafności pojawia się głównie przy słabszych modelach głównych. Czas: lokalny ColGrep-Agent-2B w Claude Code był **o 66% wolniejszy** od samego głównego agenta. Szybkość deklarują tylko dostawcy chmurowi na sprzęcie Cerebras albo B200. Mój szacunek progu opłacalności dla pytań w stylu LightOn: oszczędność 2,9 centa na pytaniu przy 8,6 s dłuższym oczekiwaniu zwraca się tylko wtedy, gdy godzina czasu użytkownika jest warta **mniej niż około 12 USD**. Opłacalność zależy więc od tego, czy subagent będzie **szybszy**, a nie tylko tańszy.
- **Modele bazowe w budżecie 1–1,5 GB.** Qwen3-1.7B (~1 GB w 4 bitach), Qwen3.5-2B (szacunkowo 1,1–1,3 GB), MiniCPM5-2B (szacunkowo ~1,4 GB w Q4; to baza ColGrep-Agent-2B), MiniCPM5-1B i LFM2.5-1.2B (0,6–0,8 GB). **Gemma 4 E2B się nie mieści** (Q4 ≈ 3,0–3,2 GB), choć bez dostrajania jest najlepszym małym lokalizatorem w jedynym badaniu porównawczym.
- **Gdzie możemy zrobić coś nowego (ranking).** (1) precyzja zakresów linii, (2) szybkość na laptopie dzięki skompresowanym wynikom narzędzi i krótkim trajektoriom, (3) skalibrowana pewność i rezygnacja z odpowiedzi, (4) odporność na kwantyzację Q4, (5) zbiór prawdziwych zapytań głównych agentów, (6) narzędzia symboli (LSP) dla modeli ≤2B. Fundamentem dla wszystkich jest niezależny benchmark „ten sam harness, ten sam laptop”, którego nikt nie opublikował.
- **Co zmienić w planie.** Głównym rywalem jest teraz ColGrep-Agent-2B w Q4 i Q8, mierzony w naszym harnessie (pętli z narzędziami i oceną). Model bazowy wybieramy w tanim „konkursie baz” (Qwen3-1.7B vs MiniCPM5-2B vs Qwen3.5-2B) przy Q4, zamiast z góry brać Qwen3-1.7B. Metryką główną jest metryka zakresów linii plus czas na M2 Pro, a nie samo F1 plików. Słowo „przełom” zastępujemy listą twierdzeń, które da się obalić (sekcja o decyzjach).

**Przykład twierdzenia, które da się sprawdzić:** „Przy wagach ≤1,5 GB (Q4) i medianie ≤8 s na pytanie na M2 Pro anna-grep ma na SWE-bench Lite F1 linii wyższe o ≥3 punkty niż ColGrep-Agent-2B w Q8, w tym samym harnessie i przy tym samym wzorcu poprawnych linii, bez spadku F1 plików o więcej niż 2 punkty.” Progi 3 i 2 punkty oraz 8 s to moje propozycje, nie liczby ze źródeł.

## Słowniczek na start

Krótko, dla początkujących. **Subagent** to osobny agent z własnym oknem kontekstu, któremu główny agent zleca podzadanie i dostaje z powrotem tylko wynik. **Lokalizacja kodu** to znalezienie plików i linii związanych z zadaniem. **F1** to średnia harmoniczna precyzji (ile zwróconych rzeczy jest trafnych) i kompletności (ile trafnych rzeczy zwrócono). **F0,5** waży precyzję mocniej niż kompletność. **F1 linii** liczy to samo na poziomie pojedynczych linii, a nie całych plików. **Gold** to wzorzec poprawnej odpowiedzi; zwykle są to linie zmienione przez prawdziwą łatkę (patch). **SFT** to uczenie nadzorowane: model naśladuje zapisane przebiegi większego modelu, czyli nauczyciela. **RL / GRPO** to uczenie ze wzmocnieniem: model dostaje nagrodę za dobre wyniki, a GRPO jest popularnym wariantem, który porównuje kilka prób tego samego zadania. **Kwantyzacja** to zapis wag na mniejszej liczbie bitów: Q8 to 8 bitów, Q4 to 4 bity. Daje mniejszy plik, ale grozi błędami. **GGUF** i **MLX** to formaty plików modeli dla llama.cpp i dla Apple Silicon. **QAT** (trening świadomy kwantyzacji) to dotrenowanie modelu tak, żeby lepiej znosił kwantyzację. **Prefill** to przetwarzanie tekstu wejściowego przed wygenerowaniem pierwszego tokenu; na laptopie zwykle zajmuje więcej czasu niż samo generowanie. **Cache (pamięć podręczna promptu)** u dostawców API oznacza, że ponowne wczytanie tego samego kontekstu kosztuje ułamek ceny. **MCP** (Model Context Protocol) to standard podłączania narzędzi do agentów. **Tree-sitter** to biblioteka, która parsuje kod na drzewo składni: funkcje, klasy, bloki. **LSP** to serwer języka, który daje funkcje „idź do definicji” i „znajdź odwołania”. **Kalibracja** oznacza, że deklarowana pewność modelu zgadza się z rzeczywistą trafnością.

## Rynek już zbudował „4 tury, 8 wywołań, zakresy linii”

### Zamknięte subagenty: jeden wzorzec, same deklaracje producentów

Cognition opisał SWE-grep i SWE-grep-mini w październiku 2025. Wzorzec, który potem skopiowali inni, wygląda tak: modele trenowane wieloturowym RL, **najwyżej 4 tury (3 szukania i 1 odpowiedź), do 8 równoległych wywołań na turę**, narzędzia grep, read i glob, wynik jako lista plików z zakresami linii, nagroda jako średnia F1 plików i F1 linii, ewaluacja ważonym F z β=0,5 ([Cognition](https://cognition.com/blog/swe-grep)). Cognition deklaruje ponad 2 800 tok/s dla wersji mini i ponad 650 tok/s dla pełnej (wobec ~140 tok/s dla Haiku 4.5), serwowanych na Cerebras, z celem „5-sekundowego okna przepływu”. Jego ewaluacja jest prywatna, a liczby pokazano tylko na wykresach. Sami autorzy nazywają porównanie z Claude Code „demem, nie rygorystycznym benchmarkiem”. API nie ma, więc tego modelu **nie da się użyć jako porównania**.

WarpGrep v2 firmy Morph powtarza ten projekt: 4 tury, 8 wywołań, wynik `(plik, [start, koniec])`, nagroda F0,5 ([Morph](https://www.morphllm.com/blog/warpgrep-v2.md)). W przeciwieństwie do SWE-grep ma płatne API, SDK, CLI i serwer MCP. Kosztuje 0,80 USD za 1 mln tokenów i ma 200 darmowych zapytań miesięcznie ([Morph docs](https://docs.morphllm.com/sdk/components/warp-grep/index), [cennik](https://morphllm.com/pricing)). To najłatwiejszy zamknięty punkt odniesienia. Liczby Morph są jednak wewnętrznie niespójne (szczegóły w sekcji o rozbieżnościach). Najmocniejsza deklaracja dotyczy Opus 4.6 na SWE-Bench Pro: 55,4% → 57,5% rozwiązanych zadań, koszt 3,06 → 2,51 USD na zadanie i czas 618 → 445 s. Relace FAS to kolejny model RL „inspirowany SWE-grep”, dostępny jako surowy model na OpenRouter (1 USD / 3 USD za 1 mln tokenów wejścia/wyjścia). Relace podaje, że na SWE-bench Verified z wyrocznią rozwiązał 71,4% zadań wobec 72,0% bez FAS, przy medianie czasu 7 min 01 s wobec 7 min 44 s i 890 mln wobec 1,03 mld tokenów ([Relace](https://hn.jakechampion.name/reader/https://www.relace.ai/blog/fast-agentic-search), [OpenRouter](https://openrouter.ai/models/relace/relace-search)). Relace sam ostrzega, że jakość spada przy odejściu od jego promptu i schematów narzędzi. Uczciwe porównanie trzeba więc robić w jego harnessie.

Claude Code Explore to nie wyspecjalizowany model, tylko ogólny model z promptem, ograniczonymi narzędziami (bez edycji) i obciętym kontekstem: startuje bez CLAUDE.md i bez stanu gita. Główny agent zleca mu zadanie z poziomem dokładności „quick”, „medium” albo „very thorough”. Wynik wraca jako tekst, nie jako ustrukturyzowane zakresy ([dokumentacja subagentów](https://code.claude.com/docs/en/sub-agents)). Ważna zmiana: od v2.1.198 (tydzień 2026-06-29) **Explore dziedziczy model sesji (maksymalnie Opus) zamiast Haiku** ([W27](https://code.claude.com/docs/en/whats-new/2026-w27)). Każdy pomiar kosztu Explore z 2025 roku jest więc nieaktualny. Anthropic nie publikuje liczb dotyczących trafności ani oszczędności. Morph twierdzi, że mediana Explore to 75 s wobec 5 s dla WarpGrep, ale nie podaje metody ([Morph](https://www.morphllm.com/comparisons/swe-grep-vs-warpgrep)). Cursor, Copilot, Augment i Amp publikują tylko wewnętrzne testy A/B (np. Copilot: 2% krótszy czas zadania po dodaniu wyszukiwania semantycznego ([GitHub](https://github.blog/changelog/2026-03-17-copilot-coding-agent-works-faster-with-semantic-code-search/)); Cursor: +12,5% trafności odpowiedzi o kodzie ([Cursor](https://cursor.com/blog/semsearch))) i nie mają osobnego modelu-subagenta do porównania. **Nie istnieje żaden niezależny benchmark, który porównuje SWE-grep, WarpGrep, Relace, Explore i Cursor w jednym środowisku.**

### Otwarte narzędzia: ColGrep-Agent-2B zajął już miejsce, w które celował projekt

Otwarte narzędzia dzielą się na pięć grup: serwery symboli i LSP (Serena), indeksy wektorowe lub hybrydowe BM25+wektory (claude-context, ck, osgrep, mgrep), wyszukiwanie wielowektorowe (ColGREP / LateOn-Code), indeksy grafowe (codebase-memory-mcp) i wyszukiwanie bez indeksu (Probe) ([notatki, m.in. Serena](https://github.com/oraios/serena), [claude-context](https://github.com/zilliztech/claude-context), [Probe](https://github.com/probelabs/probe)). Szóstą, najnowszą grupę tworzą **małe, otwarte, trenowane RL agenty wyszukiwania**, a dla anna-grep to ona ma znaczenie.

ColGrep-Agent-2B jest najbliższym bezpośrednim konkurentem. Bazuje na MiniCPM5-2B. Trenowano go krótkim SFT na przebiegach nauczyciela Qwen3.5-27B, a potem 500 krokami GRPO z nagrodą za „trafną identyfikację plików i linii” i karą za zbędną eksplorację. Narzędzia to `colgrep` (wyszukiwanie semantyczne z opcjonalnym filtrem regex), terminal tylko do odczytu i `finish`, który zwraca `ścieżka:START-KONIEC`. Budżet wynosi 10 tur. Domyślny plik to GGUF Q8_0 o rozmiarze ~2,5 GB, działający na CPU lub GPU. Model ma instalatory dla Claude Code, Codex i OpenCode, wspiera też Windows (PowerShell), ale **nie wspomina o MCP** ([HF](https://huggingface.co/lightonai/colgrep-agent-2B)). Deklarowane wyniki (5 ziaren × 300 zadań, 10 tur, bez „ratunkowego” promptu): **SWE-bench Lite F1 plików 76,18, F1 linii 19,92; Multi-SWE-bench Flash 62,57 / 15,93**. Model bazowy bez treningu ma 66,72 / 9,62, a Gemma-4-31B ma 79,93 / 17,08 i 68,30 / 19,14, czyli na Flash ma wyższe F1 linii niż agent. To deklaracje autorów, bez artykułu opisującego dokładnie ten przepis.

CodeScout (OpenHands, 1,7B / 4B / 14B) używa tylko terminala bash (`rg`, `find`, `grep`) i zwraca pliki, moduły i funkcje, **bez zakresów linii**. CodeScout-4B deklaruje 68,52 F1 plików i 36,78 F1 funkcji na SWE-Bench Verified ([HF](https://huggingface.co/OpenHands/CodeScout-4B)). Jest serwowany przez vLLM lub SGLang i nie ma integracji z Claude Code. Do porównań nadaje się na poziomie plików i funkcji, a jego wersja 1,7B ma tę samą bazę co wcześniejszy plan.

Wśród narzędzi indeksujących **dowody oszczędności są prawie wyłącznie deklaracjami autorów**. claude-context podaje „~40% mniej tokenów”, mgrep „~2× mniej tokenów”, a codebase-memory-mcp 10× mniej tokenów, ale przy jakości odpowiedzi 83% wobec 92% przy czytaniu plików ([arXiv 2603.27277](https://arxiv.org/abs/2603.27277); recenzja uznająca nagłówkowe 99% za zawyżone przez słabą linię bazową: [andrew.ooo](https://andrew.ooo/posts/codebase-memory-mcp-review/)). Jeden mały projekt, semantic-code-mcp, uczciwie raportuje **brak zysku** z wyszukiwania embeddingami w testach agentów z narzędziem i bez niego ([GitHub](https://github.com/vrppaul/semantic-code-mcp)). Niezależne SWE-Explore potwierdza kierunek: statyczne wyszukiwanie (TF-IDF 26,0%, embeddingi 23,3%, BM25 12,7% rozwiązanych zadań) wypada dużo gorzej niż agentowe eksplorowanie (Codex 50,3%, Claude Code 48,0%; wyrocznia 59,7%) ([SWE-Explore](https://arxiv.org/html/2606.07297)). **Wniosek: subagent musi być agentowy (pętla grep/read), nie sam indeks.**

### Tabela konkurentów z poziomem pewności

Etykiety: **Pierwotne** = liczba odczytana w źródle pierwotnym (artykuł, dokumentacja); **Deklaracja** = deklaracja producenta lub autora, bez niezależnego powtórzenia; **Wtórne** = blog, prasa, mirror, fragment wyszukiwania; **Szacunek** = moje obliczenie; **Nie znaleziono**.

| System | Dostęp | Budżet / wynik | Kluczowe liczby | Pewność | Czy nadaje się do porównania |
|---|---|---|---|---|---|
| Claude Code Explore | W CLI, model sesji (Opus) od v2.1.198 | Poziomy „quick/medium/very thorough”; wynik prozą | Brak liczb Anthropic; Morph: 75 s mediany | Pierwotne (opis); Deklaracja konkurenta (75 s) | Tak, po przypięciu wersji i modelu; wynik trzeba sparsować do zakresów |
| SWE-grep / mini (Cognition) | Tylko w Windsurf/Devin | 4 tury (3+1), 8 równoległych; pliki + linie; F0,5 | >2 800 / >650 tok/s; F1 tylko na wykresach | Deklaracja | Nie (brak API) |
| WarpGrep v2 (Morph) | API, SDK, MCP; 0,80 USD/1 mln tok.; 200 zapytań/mies. gratis | 4 tury, 8 równoległych; `(plik, [start,koniec])` | SWE-Bench Pro Opus 4.6 55,4→57,5%; −15,6% kosztu; −28% czasu; ~73% F1 | Deklaracja, niespójna | Tak (mała próbka w darmowym limicie; regulamin benchmarków nieprzeczytany) |
| Relace FAS | OpenRouter, 1/3 USD za 1 mln | 4–12 równoległych; raport plików | 71,4 vs 72,0% rozwiązanych; ~4× mniejsze opóźnienie | Deklaracja | Tak, ale tylko w harnessie Relace |
| Cursor (semsearch, Instant Grep) | Tylko w produkcie | Embeddingi + indeks n-gramów | +12,5% trafności pytań; ~13 ms na wyszukiwanie | Deklaracja; Wtórne (13 ms) | Nie |
| Augment Context Engine | MCP (płatny) | Silnik kontekstu | „>70% lepsze wyniki agenta”; −33% wydatków na Terminal Bench 2.0 | Deklaracja | Możliwe (MCP), metoda nieopublikowana |
| Copilot semantic search | W produkcie | Embeddingi | −2% czasu zadania | Deklaracja | Nie |
| Amp Librarian | W produkcie | Subagent wyszukiwania | Brak liczb | Nie znaleziono | Nie |
| Codex CLI | Otwarty CLI | `rg` przez powłokę, delegacja subagentów | Brak liczb | Wtórne | Tak, jako „główny agent szuka sam” |
| Factory | — | — | — | Nie znaleziono | — |
| **ColGrep-Agent-2B** (LightOn) | Otwarte wagi, Apache-2.0, GGUF Q8 ~2,5 GB | 10 tur; `ścieżka:START-KONIEC` | Lite 76,18 / 19,92 (plik/linia); Flash 62,57 / 15,93; w Claude Code: −40% kosztu, 13,0→21,6 s, 83,3→80,8% | Deklaracja (karta); Wtórne (wyniki w Claude Code, z prasy) | **Tak, główny punkt odniesienia** |
| Small Agents, Qwen3-1.7B (arXiv 2610.05099) | Artykuł; czy wydano wagi: Nie znaleziono | 10 tur, ≤5 równoległych; ocena tylko na plikach | Lite 67,29 / Flash 54,00 F1 plików po RL | Pierwotne | Jako przepis i liczby, nie jako model |
| CodeScout 1,7B / 4B / 14B | Otwarte wagi (licencja 4B: Apache-2.0), vLLM | ≤6 tur, bash; pliki/moduły/funkcje, **bez linii** | 4B: Verified 68,52 / 36,78 (plik/funkcja) | Deklaracja (karta) | Tak, na poziomie plików i funkcji |
| ColGREP (narzędzie) | Rust, Apache-2.0 | Regex + ranking semantyczny | NDCG@10 0,846–0,859 (Semble) | Deklaracja | Jako narzędzie w ablacji |
| Serena | MCP, GPL-3.0 | Poziom symboli (LSP) | Brak liczb | Deklaracja | Jako narzędzie (kierunek LSP) |
| claude-context / mgrep / ck / Probe / codebase-memory-mcp | MCP / CLI | Indeksy lub brak indeksu | −40% / ~2× / — / — / 10× tokenów (83 vs 92% jakości) | Deklaracja | Jako linie bazowe „indeks bez agenta” |
| semantic-code-mcp | MCP | Embeddingi | **Brak zysku** w testach z narzędziem i bez | Deklaracja (negatywna) | Ważny wynik ostrzegawczy |
| SHERLOC (lokalizator badawczy, ~30B) | Artykuł EMNLP 2026 | Narzędzia view/search/tree, graf importów | acc@1 84,33% na Lite | Pierwotne | Jako sufit badawczy, nie produkt |

Wspólny wzorzec zamkniętych systemów (RL, 4 tury, ~8 wywołań, zakresy, F0,5) jest dobrze udokumentowany ([Cognition](https://cognition.com/blog/swe-grep), [Morph](https://www.morphllm.com/blog/warpgrep-v2.md), [Relace](https://hn.jakechampion.name/reader/https://www.relace.ai/blog/fast-agentic-search)). Projekt, który ten wzorzec tylko powtarza, nie wnosi nic nowego.

## Czy to się opłaca: pieniądze tak, skromnie; czas na razie nie

### Ile kosztuje eksploracja głównego agenta

Eksploracja to największa pojedyncza czynność w trajektoriach agentów. SHERLOC zbadał 5 otwartych modeli w SWE-Agent i OpenHands: agenci spędzają średnio **18,5 tury (48% interakcji) na szukaniu błędu przed pierwszą łatką** i zużywają na to ponad 320 tys. tokenów na zadanie ([SHERLOC](https://arxiv.org/pdf/2606.24820)). Bai i in. zmierzyli dla Claude Sonnet 4.5 w OpenHands, że **eksploracja to 30,37% rund**. Średnie zadanie agentowe kosztowało tam około 4,17 mln tokenów i 1,857 USD. Największą pozycją kosztową w każdej fazie było **ponowne odczytywanie cache**, nie generowanie ([Bai i in.](https://arxiv.org/pdf/2604.22750v2)). Wniosek, który z tego wynika (moje wnioskowanie): w dolarach liczy się przede wszystkim to, ile **nowego** tekstu eksploracja dorzuca do kontekstu, bo każda późniejsza tura czyta go ponownie. Subagent oszczędza głównie dzięki temu, że trzyma surowe wyniki grep/read poza kontekstem głównego modelu.

### Dowody pozytywne

Najmocniejszy niezależny dowód to SHERLOC. Wstrzyknięcie wyników osobnego lokalizatora do agentów naprawczych obniżyło **tokeny lokalizacji o 9–66% (średnio 36,7%) i wszystkie tokeny o 23,1%** w 10 kombinacjach model×framework. Skuteczność wzrosła lub się utrzymała w 8 z 10 przypadków, średnio o +4,39 pp w wersji możliwej do wdrożenia. Słabsze modele zyskały najwięcej: Qwen3-Coder-30B w SWE-Agent poszedł z 44,7% na 54,0%. Dla Qwen3-Next-80B tokeny całego przebiegu spadły o 48,4% i 33,0% **już po doliczeniu kosztu samego lokalizatora** ([SHERLOC](https://arxiv.org/pdf/2606.24820)). LightOn podaje dla Claude Code z Sonnet 5.5 (52 pytania, 13 repozytoriów, 3 przebiegi): **−34% tokenów API i −40% kosztu z uwzględnieniem cache (7,3¢ → 4,4¢)**. Oszczędność ma rosnąć z rozmiarem repozytorium: 19% (<50 tys. linii), 29% (50–150 tys.), 40% (150–600 tys.) ([LDS](https://letsdatascience.com/news/lighton-tells-lds-why-finding-the-right-file-is-not-enough-b73a7670), [explainx](https://explainx.ai/blog/colgrep-agent-2b-local-code-search-cuts-claude-code-tokens-34-percent-2026)). Obie te liczby znam tylko z prasy. Samego bloga LightOn nie odnaleziono.

### Dowody negatywne i neutralne

**Czas.** W tym samym teście LightOn średni czas pytania wzrósł z **13,0 s do 21,6 s**, a trafność spadła z 83,3% na 80,8%. LightOn uznaje ten spadek za nieistotny statystycznie, ale „nie może wykluczyć znaczącego spadku”. Tryb „Balanced”, w którym główny agent sam decyduje, czy delegować, utrzymał 83,3%, oszczędził 21% tokenów (5,1¢) i trwał 17,7 s ([LDS](https://letsdatascience.com/news/lighton-tells-lds-why-finding-the-right-file-is-not-enough-b73a7670)). Morph w swoim materiale startowym podaje dla Opus 4.6 **518 s bez WarpGrep i 545 s z nim**, czyli wolniej, co przeczy jego własnym deklaracjom przyspieszenia ([YC](https://www.ycombinator.com/launches/PZx-warpgrep-v2-code-search-subagent-1-on-swe-bench-pro)). Nie znalazłem żadnego niezależnego, recenzowanego pomiaru czasu subagenta podłączonego do Claude Code lub Codex.

**Błędne wskazania szkodzą.** W SHERLOC wyniki poniżej progu jakości obniżyły skuteczność **z 38,5% do 31,3%**, a powyżej progu podniosły ją z 74,8% do 80,4%. Kontrola z przemieszanymi (losowymi) wynikami pogorszyła skuteczność w 9 z 10 przypadków ([SHERLOC](https://arxiv.org/pdf/2606.24820)).

**Silne modele zyskują mało albo tracą.** Qwen3-Coder-480B: tokeny lokalizacji 188,9 tys. → 64,6 tys. (−66%), skuteczność **bez zmian, 63,0%**. MiniMax-M2.5: skuteczność **spadła o 4–5 pp** w obu frameworkach, choć tokeny spadły ([SHERLOC](https://arxiv.org/pdf/2606.24820)).

**Subagenty gubią kontekst.** Cognition opisuje, że subagenty tracą niuanse zadania, a małe modele źle odczytują polecenia dużych ([Cognition](https://cognition.com/blog/dont-build-multi-agents)). Anthropic zauważa, że w kodowaniu mniej zadań da się naprawdę zrównoleglić niż w researchu ([Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)).

**Druga strona medalu.** Badania „context rot” pokazują, że modele działają gorzej przy dłuższym wejściu i że „nawet jeden dystraktor obniża wynik” ([Chroma](https://www.trychroma.com/research/context-rot)). To przemawia za zwięzłymi wynikami subagenta, ale tylko wtedy, gdy jego kompletność jest wysoka. ContextBench wskazuje, że agenci konsekwentnie lepiej korzystają z wyższej kompletności niż z wyższej precyzji ([ContextBench](https://arxiv.org/html/2602.05892v1)). Pozostaje to w napięciu z nagrodą F0,5 używaną przez Cognition i Morph.

### Rachunek progu opłacalności (wszystko poniżej to **szacunek**, z jawnymi założeniami)

**Pieniądze na pytanie (dane LightOn, Sonnet 5.5).** Tryb delegowany oszczędza 7,3¢ − 4,4¢ = **2,9¢ na pytaniu** kosztem **+8,6 s** oczekiwania. Jeśli użytkownik czeka na wynik i wycenia swój czas na V USD/h, delegacja się opłaca, gdy 2,9¢ > 8,6 s × V / 3600 s, czyli **V < ~12 USD/h**. Dla trybu Balanced (oszczędność 2,2¢, +4,7 s) próg to **V < ~17 USD/h**. Przy stawkach programistów wyższych niż te wartości lokalny subagent w obecnej formie **traci** pieniądze użytkownika, liczone razem z czasem. Wyjątkiem jest sytuacja, w której użytkownik w tym czasie robi coś innego, np. gdy subagenty działają w tle, co Claude Code robi domyślnie od v2.1.198 ([W27](https://code.claude.com/docs/en/whats-new/2026-w27)).

**Pieniądze na zadanie agentowe (Opus 5.5).** Ceny: wejście 4 USD, zapis cache 5 USD, odczyt cache 0,20 USD, wyjście 20 USD za 1 mln tokenów ([cennik Anthropic](https://platform.claude.com/docs/en/about-claude/pricing)). Założenia: eksploracja dorzuca 30 tys. nowych tokenów, powoduje 300 tys. odczytów cache i 5 tys. tokenów wyjścia. Daje to ≈0,15 + 0,06 + 0,10 = **≈0,31 USD na zadanie za eksplorację**. Jeśli obniżka o 23% całości tokenów (SHERLOC) przenosi się na zadanie za 1–2 USD (Bai i in. zmierzyli średnio 1,86 USD), oszczędność wynosi około **0,25–0,45 USD na zadanie**. Przy 420 zadaniach miesięcznie (20 dziennie × 21 dni) daje to **około 45–190 USD miesięcznie** przed kosztem własnym subagenta. Na Sonnet 5.5 kwoty spadają mniej więcej o połowę. **Przy abonamencie ryczałtowym oszczędność w dolarach wynosi zero**: zysk to wyłącznie zapas w limitach użycia, proporcjonalny do redukcji tokenów (~20–40%).

**Uwaga o Explore.** Explore działa teraz na modelu sesji (Opus), a zapytania subagentów liczą się do tych samych limitów co sesja główna ([dokumentacja](https://code.claude.com/docs/en/sub-agents)). Lokalny subagent zastępujący Explore zastępuje więc **tokeny po cenie Opus**, a nie Haiku. Moje wnioskowanie: to wzmacnia argument „oszczędzaj limity” dla użytkowników abonamentu. Słabość tego argumentu polega na tym, że użytkownik może sam przełączyć Explore na Haiku jednym plikiem konfiguracyjnym.

**Czas.** Oznaczmy: T_s to czas, który główny agent spędziłby na szukaniu sam; T_r to czas, który główny agent nadal spędza na sprawdzaniu wyników subagenta; T_sub to czas subagenta; p to prawdopodobieństwo, że subagent chybi i główny agent szuka od nowa. Subagent oszczędza czas, gdy **T_sub < (1 − p)·(T_s − T_r)**, w uproszczeniu, w którym chybienie kosztuje całe T_s. Przykład: T_s = 120 s (≈15 tur po 8 s), T_r = 30 s, p = 0,2 daje T_sub < 72 s. Przy p = 0,4 próg to 54 s. W pytaniach w stylu LightOn cały czas głównego agenta wynosił 13,0 s, więc **żeby nie stracić czasu, subagent musiałby kończyć w kilka sekund**. Szacowana prędkość prefillu Qwen3-1.7B w 4 bitach na M2 Pro to 600–1 400 tok/s (ekstrapolacja z wcześniejszego raportu, nie pomiar). Trajektoria małego agenta ma średnio około 5,6 tys. tokenów ([Small Agents](https://arxiv.org/html/2610.05099)). Sam prefill zajmie więc około 4–9 s, a więcej tur i dłuższe wyniki narzędzi to wydłużą.

### Kiedy się opłaca, a kiedy nie (wnioskowanie z dowodów powyżej)

**Opłaca się:**

- duże lub nieznane repozytoria, gdzie T_s liczy się w minutach (LightOn: oszczędność rośnie z 19% do 40% wraz z rozmiarem repozytorium);
- słabsze lub tańsze modele główne (SHERLOC: +8–12 pp dla modeli 30–80B);
- użytkownicy dobijający do limitów użycia;
- kod, który nie powinien opuszczać maszyny (z zastrzeżeniem, że fragmenty i tak trafiają do zdalnego modelu głównego, co przyznaje sam LightOn);
- wiele równoległych zadań i praca w tle.

**Nie opłaca się:**

- małe repozytoria, gdzie 2–3 grepy wystarczą;
- silny model główny z dobrym cache, gdzie eksploracja kosztuje ~0,1–0,3 USD na zadanie;
- błędy, przy których czytanie kodu jest właśnie rozumowaniem;
- wolny sprzęt, na którym T_sub przekracza próg z wzoru;
- subagent bez pewności siebie, który zwraca złe miejsca, bo wtedy szkodzi trafności.

**Uczciwa odpowiedź na „czy jest realna szansa”:** w pieniądzach i limitach tak, w skali dziesiątek procent tokenów. W czasie jeszcze nikt tego lokalnie nie pokazał. To właśnie jest przestrzeń dla anna-grep.

## Modele bazowe: limit 1–1,5 GB wyklucza Gemmę 4 i otwiera MiniCPM5-2B

Wcześniejszy raport rekomendował Qwen3-1.7B, bo był jedynym modelem ≤2B z opublikowanym przepisem SFT+RL do lokalizacji. To nadal prawda dla **artykułu** 2610.05099: Qwen3-1.7B po SFT miał 55,09 F1 plików na Lite, wyraźnie więcej niż MiniCPM5-1B (47,10) i LFM2.5-1.2B (46,87). RL dostał tylko Qwen3-1.7B, który doszedł do 67,29 ([Small Agents](https://arxiv.org/html/2610.05099)). Pojawiły się jednak trzy nowe fakty. Po pierwsze, najlepszy **wydany** model tej klasy (ColGrep-Agent-2B) jest zbudowany na **MiniCPM5-2B**, a ta baza bez treningu ma w harnessie LightOn 66,72 F1 plików ([HF](https://huggingface.co/lightonai/colgrep-agent-2B)). Qwen3-1.7B bez treningu miał w artykule 34,51. Protokoły różnią się (karta: „strict, no rescue”, 5 ziaren; artykuł: z promptem ratunkowym i ponowieniami), więc **to nie jest porównanie jeden do jednego**, ale różnica jest zbyt duża, żeby ją zignorować. Po drugie, przedrejestrowane badanie skali niedostrajanych modeli pokazało, że Gemma 4 E2B (0,146 / 0,226 Acc@10 funkcji, z grepem / z rozszerzonymi narzędziami) bije Qwen3-1.7B (0,089 / 0,166) ([arXiv 2610.33958](https://arxiv.org/html/2610.33958)). Po trzecie, wyszedł Qwen3.5-2B z dobrymi deklarowanymi wynikami w narzędziach, ale bez żadnych wyników po dostrojeniu.

| Model | Parametry | Rozmiar w 4 bitach | Mieści się w 1–1,5 GB? | Licencja | Dowód dla lokalizacji / narzędzi | Pewność | Ryzyka |
|---|---|---|---|---|---|---|---|
| **Qwen3-1.7B** | 1,7B | MLX 4-bit 968 MB | Tak (wagi) | Apache-2.0 | Lite 34,51 → SFT 55,09 → RL 67,29 (F1 plików); bez treningu słabszy od Gemma 4 E2B | Pierwotne (artykuł); Pierwotne (rozmiar, wcześniejszy raport) | Q4_K_M: wieloturowy BFCL 14,50% → 8,75% ([NeurIPS](https://neurips.cc/virtual/2026/171271)) |
| **MiniCPM5-2B** | „2B” w nazwie; widżet HF podaje „3B” | ~1,4 GB w Q4 (**szacunek** z Q8 ≈2,5 GB pliku ColGrep-Agent) | Na granicy | Nie sprawdzono karty 2B (karta 1B: Apache-2.0) | Baza ColGrep-Agent-2B: 66,72 / 9,62 bez treningu; po przepisie LightOn 76,18 / 19,92 | Deklaracja (karta LightOn); Szacunek (rozmiar) | Rozmiar niepewny; wywołania narzędzi w XML (parser `minicpm5`) |
| **Qwen3.5-2B** | ~2B, hybryda Gated DeltaNet + attention | ~1,1–1,3 GB (**szacunek**; AA: „<2 GB”) | Tak (szacunek) | Apache-2.0 | BFCL-V4 43,6; TAU2 48,8 (tryb myślenia); **brak wyników lokalizacji i dostrajania** | Deklaracja ([HF](https://huggingface.co/Qwen/Qwen3.5-2B)) | „Pętle myślenia” przy 2B; dojrzałość nowej architektury w llama.cpp/MLX niesprawdzona; karta sama sobie przeczy (MoE vs gęsty) |
| **MiniCPM5-1B** | 1,08B (680M bez embeddingów) | ~0,6–0,7 GB (**szacunek**) | Tak, z zapasem | Apache-2.0 | Bez treningu 7,72 → SFT 47,10 (Lite); RL nie testowano | Pierwotne ([HF](https://huggingface.co/openbmb/MiniCPM5-1B), [artykuł](https://arxiv.org/html/2610.05099)) | Najsłabszy start; oficjalne GGUF/MLX i poradniki dostrajania są |
| **LFM2.5-1.2B-Instruct** | 1,2B | Q4_K_M 731 MB | Tak, z zapasem | LFM Open License v1.0 z progiem przychodu 10 mln USD (wcześniejszy raport) | Bez treningu 11,29 → SFT 46,87; z samym grepem po SFT lepszy od MiniCPM5-1B (39,28 vs 31,93) | Pierwotne (artykuł); BFCLv3 49,12 to Deklaracja z własnym handlerem | Licencja z progiem; wywołania „pythonowe” |
| **Gemma 4 E2B** | 2,3B efektywnie, 5,1B łącznie (PLE) | Q4_K_M 3,11 GB; Q3_K_M 2,54; UD-IQ2_M 2,29 | **Nie** | Apache 2.0 | Najlepszy niedostrajany mały lokalizator w 2610.33958; Tau2 24,5; brak BFCL | Pierwotne ([karta](https://gemma.ai/models/gemma-4/model-card/), [Unsloth GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main)) | Mieści się dopiero przy budżecie ~3 GB; myślenie trzeba zachować w turach z narzędziami |
| Gemma 4 E4B | 4,5B efektywnie, 8B łącznie | LiteRT 3,65 GB (wtórne) | Nie | Apache 2.0 | 0,188 / 0,254 Acc@10 bez treningu | Pierwotne / Wtórne | Poza budżetem |

Moja interpretacja: **żaden opublikowany wynik nie pokazuje, że nowsza baza bije Qwen3-1.7B po identycznym dostrajaniu.** Mocne wskazówki (MiniCPM5-2B jako baza najlepszego wydanego agenta, Gemma 4 E2B bez treningu) uzasadniają jednak **tani konkurs baz** zamiast dalszego trzymania się Qwen3-1.7B. Trzeba też pamiętać o rozmiarze: MiniCPM5-2B i Qwen3.5-2B są nieco większe od Qwen3-1.7B, więc ewentualna wygrana miesza jakość bazy z liczbą parametrów. Limit 1–1,5 GB dotyczy tu **pliku wag**. Wcześniejszy raport policzył, że cały proces Qwen3-1.7B przy 16 tys. tokenów kontekstu potrzebuje około 3,5–4 GB (szacunek). Ta decyzja pozostaje otwarta.

## Gdzie możemy zrobić coś nowego

Poniższy ranking jest moim wnioskowaniem. Ocena = dowód, że luka istnieje × wykonalność na MacBooku 16 GB i przy małym budżecie × wpływ na pytanie „czy to się opłaca”. Żaden kierunek nie był testowany przeciwko ColGrep-Agent-2B, więc wszystkie zyski są hipotezami. Przy każdym kierunku podaję twierdzenie, które da się obalić.

### Krok 0, warunek wszystkiego: wspólny harness i benchmark „jeden laptop”

**Luka.** Wszystkie liczby konkurentów pochodzą od producentów albo z różnych harnessów. Liczb CodeScout (4 tury, bash) i Small Agents (10 tur, colgrep) nie wolno nawet porównywać między sobą (wcześniejszy raport). Otwarte agenty nie mają opublikowanego pomiaru end-to-end „z narzędziem i bez” w Claude Code lub Codex. Jedynym wyjątkiem jest test LightOn, znany tylko z prasy. **Co zrobić.** Jeden harness: te same zadania, ten sam gold, ten sam M2 Pro. Ramiona porównania: sam `rg`, ColGrep-Agent-2B (Q8 i Q4), CodeScout-1.7B, bazowy model anna-grep, a na małej próbce WarpGrep (darmowy limit), Relace przez OpenRouter i Explore z przypiętą wersją i modelem. Mierzymy F1 plików, metrykę linii, czas p50/p95 i szczytowy ślad pamięci. **Koszt.** 0 USD lokalnie, plus około 5–20 USD na zamknięte API (szacunek). **Ryzyko.** Regulaminy Morph, Relace i Augment dotyczące publikowania benchmarków nie zostały przeczytane.

### 1. Precyzja zakresów linii: dociąganie do składni, rafinacja zakresu, nagroda „pokrycie × ciasność”

**Dowód luki.** F1 linii wynosi **19,92 / 15,93** dla ColGrep-Agent-2B i **17,08 / 19,14** dla Gemma-4-31B ([HF](https://huggingface.co/lightonai/colgrep-agent-2B)). Ogólni agenci kodujący mają recall linii tylko **0,14–0,19** ([SWE-Explore](https://arxiv.org/html/2606.07297)). Artykuł 2610.05099 nagradza tylko pliki (i ewentualnie klasy/funkcje w Pythonie) i nie raportuje F1 linii ([Small Agents](https://arxiv.org/html/2610.05099)). LightOn sam pokazał przykład, w którym agent trafił w plik (1,0), ale nie w funkcję (0,0) ([LDS](https://letsdatascience.com/news/lighton-tells-lds-why-finding-the-right-file-is-not-enough-b73a7670)). Nie znalazłem pracy z 2026 roku, która trenowałaby agenta lokalizacji z nagrodą za zakresy. Część niskiego F1 linii wynika prawdopodobnie z samego gold: linie zmienione łatką nie są tym samym co linie potrzebne do edycji (wnioskowanie).

**Co nowego.** Mamy trzy warstwy, od najtańszej:

- deterministyczne **dociąganie zakresów do najbliższego węzła tree-sitter** (funkcja, blok instrukcji), bez treningu;
- **drugi przebieg** zawężający granice zakresu (ten sam model albo mały klasyfikator, w duchu 0,6B „skimmera” SWE-Pruner ([arXiv 2601.16746](https://arxiv.org/html/2601.16746v1)));
- nagroda RL oparta na **pokryciu i ciasności** z SHERLOC (ciasność = rozmiar gold / rozmiar zwróconego zakresu) ([SHERLOC](https://arxiv.org/html/2606.24820)) oraz nagroda za „zatwierdzenie” znalezionego fragmentu z A²Agent ([A²Agent](https://arxiv.org/html/2608.29831)).

**Oczekiwany zysk.** Nieznany. To bezpośrednio wymagany wynik projektu, a precyzja chroni przed szkodą udokumentowaną w SHERLOC. **Ryzyko.** Gold z łatki może ograniczać możliwy zysk. Dociąganie może poszerzać zakresy i obniżać precyzję. Dlatego wyniki trzeba raportować na dwóch gold: z łatki i z trajektorii (SWE-Explore; jego licencja CC BY-NC-ND prawdopodobnie zabrania rozpowszechniania zbiorów pochodnych). **Najtańszy eksperyment.** Uruchomić ColGrep-Agent-2B na 300 zadaniach Lite na MacBooku (rzędu kilku godzin przy ~20 s na zadanie, szacunek), dociągnąć zakresy przez tree-sitter i zmierzyć zmianę F1 linii, pokrycia i ciasności. Koszt: **0 USD**. **Twierdzenie do obalenia.** „Dociąganie do składni podnosi F1 linii ColGrep-Agent-2B na Lite o ≥3 pkt bez spadku F1 plików.” Jeśli się nie uda, trzeba trenować nagrodę zakresów. Jeśli się uda, to tani, niezależny od modelu wkład, który można zgłosić także jako ulepszenie do LightOn.

### 2. Szybkość na laptopie: skompresowane wyniki narzędzi i krótkie trajektorie

**Dowód luki.** To najsłabszy wymiar produktu, który już istnieje: **13,0 → 21,6 s** w Claude Code ([LDS](https://letsdatascience.com/news/lighton-tells-lds-why-finding-the-right-file-is-not-enough-b73a7670)). Przykładowa sesja ColGrep-Agent-2B na M3 Pro trwała 21,7 s i miała 9 tur ([HF](https://huggingface.co/lightonai/colgrep-agent-2B)). Rachunek opłacalności pokazuje, że czas decyduje o wyniku. Na laptopie dominuje prefill (wcześniejszy raport, szacunek). Narzędzia z artykułu zwracają surowy tekst ([Small Agents](https://arxiv.org/html/2610.05099)). Kompresja obserwacji działa dla dużych agentów: odczyty to 76,1% tokenów agentów kodujących, a SWE-Pruner tnie 23–54% tokenów przy równej lub lepszej skuteczności ([SWE-Pruner](https://arxiv.org/html/2601.16746v1), [SWE-Pruner Pro](https://huggingface.co/papers/2607.18213)). Dla agentów ≤2B nikt tego nie mierzył.

**Co nowego.** Domyślny `read` zwraca szkielet pliku (sygnatury funkcji i klas z numerami linii, z tree-sitter), a osobne narzędzie `expand(ścieżka:zakres)` dociąga treść. Do tego twardy budżet 4 tur zamiast 10 i nagroda RL za mniej przetworzonych tokenów. **Oczekiwany zysk.** Potencjalnie największy wpływ na opłacalność, bo przesuwa T_sub pod próg z wzoru. **Ryzyko.** Mały model bez pełnego tekstu może tracić precyzję linii, co wiąże ten kierunek z kierunkiem 1. **Najtańszy eksperyment.** Test A/B tego samego modelu (Qwen3-1.7B albo ColGrep-Agent-2B przez jego terminal) z `cat` surowym i szkieletowym na 100 zadaniach. Mierzymy F1, tokeny promptu i czas na M2 Pro. Koszt: **0 USD**. **Twierdzenie do obalenia.** „Szkielet + expand obniża medianę tokenów prefillu o ≥40% i czas o ≥30% przy spadku F1 plików ≤2 pkt.”

### 3. Skalibrowana pewność i rezygnacja z odpowiedzi („wiem / nie wiem”)

**Dowód luki.** SHERLOC pokazał, że to jakość wyników decyduje, czy subagent pomaga (74,8 → 80,4%), czy szkodzi (38,5 → 31,3%) ([SHERLOC](https://arxiv.org/pdf/2606.24820)). Agent Retrieval Bench znalazł „lukę kalibracji”: progi pewności nie poprawiają selektywnej skuteczności na 50 naturalnych zapytaniach bez poprawnej odpowiedzi ([ARB](https://arxiv.org/html/2607.24882)). Tryb Balanced LightOn, w którym główny agent wybiera, kiedy delegować, utrzymał trafność przy połowie oszczędności. Kara za tury w artykule 2610.05099 jest prymitywna (−1% na turę, maks. −8%) i wymaga „promptu ratunkowego” ([Small Agents](https://arxiv.org/html/2610.05099)). **Co nowego.** Akcja `finish(pewność)` lub `abstain`, trenowana nagrodą opartą na właściwej regule punktacji (proper scoring rule), oraz raport krzywych ryzyko–pokrycie. Główny agent dostaje wtedy sygnał: „te zakresy są pewne, a tu szukaj sam”. **Oczekiwany zysk.** Obniża p we wzorze na czas i chroni trafność silnych modeli głównych. To bezpośrednia odpowiedź na najpoważniejszy negatywny dowód. **Ryzyko.** Małe modele słabo się kalibrują. Może wystarczyć prosty kalibrator na cechach trajektorii zamiast RL. **Najtańszy eksperyment.** Offline, z zapisanych trajektorii z kroku 0: dla każdej trajektorii wyznaczyć, w której turze po raz pierwszy dotknięto gold, a w której agent wywołał `finish`. Potem zbudować prosty wskaźnik pewności (np. czy zwrócony zakres był faktycznie przeczytany, liczba trafień grep) i narysować krzywą ryzyko–pokrycie. Koszt: **0 USD**. **Twierdzenie do obalenia.** „Przy oddawaniu tylko 70% odpowiedzi precyzja zakresów rośnie o ≥15 pkt względem oddawania wszystkich” (próg to moja propozycja).

### 4. Odporność na kwantyzację Q4

**Dowód luki.** Żaden artykuł o lokalizacji nie mierzy dokładności po kwantyzacji ani pamięci na laptopie. ColGrep-Agent-2B wydano domyślnie jako Q8 (2,5 GB), a dokładności jego sześciu wariantów kwantyzacji nie podano ([HF](https://huggingface.co/lightonai/colgrep-agent-2B)). Q4_K_M obniżyło wieloturowy BFCL Qwen3-1.7B z 14,50% do 8,75% ([NeurIPS 171271](https://neurips.cc/virtual/2026/171271)). Inna praca z NeurIPS stwierdza, że u małych modeli kwantyzacja psuje „dyscyplinę wywoływania narzędzi, a nie wiedzę” ([NeurIPS 171153](https://neurips.cc/virtual/2026/171153)). Nie znalazłem pracy łączącej QAT albo RL świadome kwantyzacji z agentami narzędziowymi. Dla porządku: test Dockera na 21 modelach nie wykazał istotnej różnicy po kwantyzacji ([Docker](https://www.docker.com/blog/local-llm-tool-calling-a-practical-evaluation/)), więc problem może okazać się mały.

**Co nowego.** Rollouty GRPO na modelu z symulowaną kwantyzacją (fake-quant) albo krótki etap QAT/destylacji po RL na własnych trajektoriach agenta. **Oczekiwany zysk.** To warunek wejścia w limit 1–1,5 GB. Sam pomiar jest już nowością. **Ryzyko.** Jeśli spadek okaże się mały, kierunek kurczy się do pomiaru. To nadal wartościowy wynik, ale nie metoda. **Najtańszy eksperyment.** ColGrep-Agent-2B i CodeScout-1.7B w Q8, Q5 i Q4 na 300 zadaniach. Mierzymy F1 i odsetek błędów formatu. Koszt: **0 USD**. LoRA-QAT na ~2 tys. trajektorii warto uruchomić tylko wtedy, gdy spadek przekroczy ~3 pkt (szacunkowo 5–20 USD na wynajętym GPU). **Twierdzenie do obalenia.** „Model anna-grep w Q4_K_M (≤1,5 GB) traci ≤2 pkt F1 plików względem BF16, a ColGrep-Agent-2B w Q4 traci więcej.”

### 5. Zbiór prawdziwych zapytań głównych agentów

**Dowód luki.** Cały trening korzysta z opisów zgłoszeń GitHub, a główni agenci wysyłają krótkie polecenia z poziomem dokładności (Explore: „quick/medium/very thorough” ([dokumentacja](https://code.claude.com/docs/en/sub-agents))). ARB jest jedynym benchmarkiem z typami zapytań wyprowadzonymi z przepływów pracy, a zwycięzcy różnią się w nim zależnie od typu ([ARB](https://arxiv.org/html/2607.24882)). **Nie znalazłem publicznego zbioru prawdziwych zapytań do subagentów Claude Code ani Codex.** **Co nowego.** 500+ zapytań „w stylu głównego agenta” do repozytoriów z SWE-bench, wygenerowanych przez głównego agenta pracującego nad prawdziwymi zadaniami (albo zebranych za zgodą), z gold z łatki i z trajektorii, wydanych otwarcie. **Oczekiwany zysk.** Trwały wkład, z którego może korzystać cała społeczność. Pokaże też, ile tracą istniejące modele trenowane na zgłoszeniach. **Ryzyko.** Regulaminy Anthropic i OpenAI zabraniają używania wyników do trenowania konkurencyjnych modeli (wcześniejszy raport). Do ewaluacji to prawdopodobnie bezpieczne, ale do treningu lepiej użyć głównego agenta z otwartym modelem (np. OpenCode). To nie jest porada prawna. **Najtańszy eksperyment.** Około **10–20 USD** API na 500 zapytań, potem ponowna ocena ColGrep-Agent-2B na tych samych zadaniach z tekstem zgłoszenia i z tekstem w stylu głównego agenta. **Twierdzenie do obalenia.** „Na zapytaniach w stylu głównego agenta F1 plików ColGrep-Agent-2B spada o ≥5 pkt względem tekstu zgłoszenia.” Jeśli spadek wystąpi, mamy jednocześnie lukę i dane do jej zamknięcia.

### 6. Narzędzia symboli (LSP/graf) dla modeli ≤2B

**Dowód.** RepoNavigator z jednym narzędziem `jump` na Pyright działa przy 7B+, ale tylko w Pythonie ([RepoNavigator](https://arxiv.org/html/2512.20957v3)). SHERLOC i A²Agent używają grafów importów lub wywołań. F1 funkcji po SFT przy ≤2B spada w artykule 2610.05099 nawet do 8,00, a grep pomaga na poziomie symboli. Żaden agent ≤2B nie używa LSP. **Ryzyko.** Małe modele gubią się przy bogatszych zestawach narzędzi, start serwera języka kosztuje czas, a każdy język wymaga osobnej obsługi. **Najtańszy eksperyment.** Dodać narzędzia „definicja/odwołania” (np. przez Serena) do harnessu z Qwen3-1.7B i zmierzyć F1 funkcji i linii bez treningu. Koszt: **0 USD**. Ranking niski, bo nie trafia w opłacalność tak bezpośrednio jak kierunki 1–3.

### Dodatki inżynierskie, nie badawcze

Do zakresów dołączamy skrót treści pliku (hash) i commit, bo LightOn przyznaje, że zakresy z jednorazowo wczytanego indeksu mogą być nieaktualne po edycjach ([LDS](https://letsdatascience.com/news/lighton-tells-lds-why-finding-the-right-file-is-not-enough-b73a7670)). Do tego serwer MCP, którego ColGrep-Agent-2B nie ma, i ciepły proces modelu z ponownym użyciem cache prefiksu między zapytaniami w tym samym repozytorium. Każdy z tych dodatków to przewaga produktowa, nie naukowa.

### Podsumowanie rankingu

| # | Kierunek | Dowód luki | Zysk dla opłacalności | Ryzyko | Najtańszy test | Koszt |
|---|---|---|---|---|---|---|
| 0 | Wspólny harness + benchmark „jeden laptop” | Brak niezależnego porównania | Warunek każdej deklaracji | Regulaminy API | 6 ramion na tych samych zadaniach | 0–20 USD |
| 1 | Precyzja zakresów linii | F1 linii 16–20%; recall linii 0,14–0,19 | Trafność, mniej szkód | Gold z łatki ogranicza zysk | Dociąganie tree-sitter na wynikach ColGrep-Agent | 0 USD |
| 2 | Szybkość: szkielety + 4 tury | 13,0→21,6 s; prefill dominuje | Czas (decydujący) | Utrata precyzji | A/B surowy vs szkieletowy `cat` | 0 USD |
| 3 | Pewność / rezygnacja | Luka kalibracji ARB; próg SHERLOC | Chroni trafność, obniża p | Słaba kalibracja małych modeli | Krzywe ryzyko–pokrycie offline | 0 USD |
| 4 | Odporność na Q4 | Brak pomiaru w lokalizacji | Wejście w limit 1–1,5 GB | Może być małym problemem | Q8/Q5/Q4 dwóch modeli | 0 USD (QAT 5–20 USD) |
| 5 | Zbiór zapytań głównych agentów | Brak publicznego zbioru | Realizm danych | Regulaminy | 500 zapytań, ponowna ocena | 10–20 USD |
| 6 | LSP/graf dla ≤2B | Brak przy ≤2B | Symbole, funkcje | Zamieszanie narzędzi | Narzędzia Serena bez treningu | 0 USD |

Proponowana teza projektu, złożona z najmocniej udokumentowanych części: **„Lokalizator ≤1,5 GB odporny na Q4, z zakresami dociągniętymi do składni, szkieletowymi obserwacjami i deklarowaną pewnością, mierzony F1 linii i czasem na M2 Pro w tym samym harnessie co ColGrep-Agent-2B.”** Każdy element ma tanią ablację.

## Rozbieżności między źródłami, w tym z wcześniejszym raportem

**Kto co trenował: arXiv 2610.05099 a karta ColGrep-Agent-2B.** Wcześniejszy raport (i jego notatki) traktował artykuł „Small Agents with Semantic Search” jako źródło „wyniku colgrep” i na tej podstawie rekomendował Qwen3-1.7B. Artykuł trenuje **Qwen3-1.7B, MiniCPM5-1B i LFM2.5-1.2B** na trajektoriach nauczyciela **DeepSeek-V4-Flash**, stosuje RL **tylko do Qwen3-1.7B** i używa nagród **wyłącznie na poziomie plików** (F1, F2 albo plik+klasa+funkcja dla Pythona). **Nie wspomina o MiniCPM5-2B** ([Small Agents](https://arxiv.org/html/2610.05099)). Wydany model ColGrep-Agent-2B to według karty **MiniCPM5-2B**, nauczyciel **Qwen3.5-27B**, 500 kroków GRPO i nagroda za **pliki i linie** ([HF](https://huggingface.co/lightonai/colgrep-agent-2B)). Karta wskazuje artykuł jako źródło, ale przepis wydanego modelu jest inny i nieopublikowany. Wspólne są tylko liczba kroków (500), budżet 10 tur i narzędzie colgrep. Konsekwencja: wyniki F1 linii ColGrep-Agent-2B to deklaracje autora bez artykułu. Zdanie z wcześniejszego raportu „nikt nie opublikował liczb dla nagrody na zakresach linii przy ≤2B” jest już tylko częściowo prawdziwe: liczby są, ale bez opisu metody i bez ablacji.

**Rekomendacja Qwen3-1.7B a nowe dowody.** Wcześniejszy raport: „Qwen3-1.7B jako jedyny sprawdzony kandydat”. Nowe dane: MiniCPM5-2B bez treningu 66,72 F1 plików (karta LightOn) wobec Qwen3-1.7B bez treningu 34,51 (artykuł). Protokoły się różnią, ale skala różnicy wymaga testu. Gemma 4 E2B bez treningu bije Qwen3-1.7B w badaniu skali ([2610.33958](https://arxiv.org/html/2610.33958)). Notatka o nowych modelach bazowych nadal stawia Qwen3-1.7B na pierwszym miejscu, bo tylko on ma opublikowany SFT+RL. Moja synteza: **Qwen3-1.7B przestaje być wyborem domyślnym, a staje się jednym z trzech kandydatów w tanim konkursie.**

**MiniCPM5-1B: nazwa „niepotwierdzona” a karta HF.** Wcześniejszy raport uznał nazwy z artykułu (MiniCPM5-1B, LFM2.5-1.2B) za niepotwierdzone. Karta [openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) potwierdza istnienie modelu (1,08B, Apache-2.0, kontekst 131 tys.).

**„2B” a „3B”.** Nazwa i tytuł ColGrep-Agent-2B mówią 2B, a widżet Safetensors na HF pokazuje „3B params”, prawdopodobnie łącznie z embeddingami. Nierozstrzygnięte. Mój szacunek z pliku Q8 (~2,5 GB) to ~2,3B parametrów.

**Wsparcie Windows dla ColGREP.** Notatka o otwartych narzędziach podała, że ColGREP ma tylko Homebrew i instalator powłoki. Karta ColGrep-Agent-2B wymienia instalator PowerShell. Obowiązuje karta.

**Licencja Gemmy.** Wcześniejszy raport zaliczył Gemmę (3) do modeli z warunkami ograniczającymi. Gemma 4 jest według bloga Google na licencji Apache 2.0 ([Google](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)). Licencja przestała być przeszkodą. Przeszkodą jest rozmiar.

**Gemma 4 12B.** Blog premierowy wymienia cztery modele (E2B, E4B, 26B MoE, 31B), a fragment karty i badanie skali wspominają o 12B. Prawdopodobnie dodany później, ale tego nie zweryfikowano.

**Karta Qwen3.5-2B.** Wyróżnienia wspominają MoE, a opis architektury pokazuje gęste warstwy FFN ([HF](https://huggingface.co/Qwen/Qwen3.5-2B)).

**Liczby Morph.** Morph podaje, że MiniMax 2.5 zyskał „+3,7” na SWE-Bench Pro, ale z jego własnych liczb wynika +2,2 (55,4 → 57,6). Podaje −28% czasu (618 → 445 s), a w innym miejscu 518 s bez i 545 s z WarpGrep. Podaje ~2 500 tok/s, a gdzie indziej ~900 tok/s na B200. Cena w dokumentacji to 0,80 USD/1 mln, a na innej stronie „0,80 USD/100 tys.”. Wyniki v1 (−39% tokenów, 74,4 → 81,9%) przypisywane są raz MiniMax 2.5, raz Claude 4.5 Opus ([Morph](https://www.morphllm.com/blog/warpgrep-v2.md), [YC](https://www.ycombinator.com/launches/PZx-warpgrep-v2-code-search-subagent-1-on-swe-bench-pro), [Morph dedicated](https://www.morphllm.com/dedicated)).

**Model Explore.** Starsza dokumentacja mówiła o Haiku. Changelog W27 mówi o dziedziczeniu modelu sesji (maks. Opus). Na Bedrock, Vertex i Foundry Explore zostaje na innym modelu. Zgłoszono też zaległości w dokumentacji ([W27](https://code.claude.com/docs/en/whats-new/2026-w27), [GH #72940](https://github.com/anthropics/claude-code/issues/72940)).

**Wewnątrz artykułów.** Bai i in. piszą, że wyjście jest „ok. 80×” droższe od wejścia, a według cennika Sonnet 4.5 jest to 50×. SHERLOC przypisuje metryki pokrycia i ciasności w tekście innemu modelowi niż w Tabeli 3. SWE-Explore podaje w podpisie tabeli i w sekcji 4.2 różne modele naprawcze. ck podaje rozmiar indeksu „~2×” źródła, a w FAQ „1–3×”. Karta ColGrep-Agent-2B zawiera wiersz „Qwen3.8-27B”, który wygląda na literówkę.

**Czas colgrep: dwa pomiary bez sprzeczności.** Wcześniejszy raport: colgrep skrócił czas trajektorii małego agenta na CPU z 36,08 s do 20,18 s (wobec grepa). Nowe dane: delegacja do ColGrep-Agent-2B wydłużyła czas pytania w Claude Code z 13,0 s do 21,6 s (wobec głównego agenta działającego samodzielnie). To różne porównania. Pierwsze mówi, że colgrep przyspiesza małego agenta, a drugie, że mały agent wciąż jest wolniejszy od dużego w chmurze.

**codebase-memory-mcp.** 10× mniej tokenów, ale jakość 83% wobec 92%. Recenzent uważa nagłówkowe 99% za wynik słabej linii bazowej i powołuje się na „niezależny benchmark”, którego nie podlinkował ([andrew.ooo](https://andrew.ooo/posts/codebase-memory-mcp-review/)).

## Rekomendowane zmiany w decyzjach projektu

1. **Główny punkt odniesienia: ColGrep-Agent-2B** w Q8 (tak, jak go wydano) i w Q4 (w naszym budżecie), uruchamiany w swoim harnessie i w naszym. Liczby z karty traktujemy jako deklarację, nie fakt. Pozostałe ramiona: sam `rg`, CodeScout-1.7B, nasz model bez treningu, a na małej próbce WarpGrep, Relace i Explore z przypiętą wersją. Modele frontier służą tylko jako sufit.
2. **Model bazowy wybieramy w konkursie, nie z góry.** Qwen3-1.7B vs MiniCPM5-2B vs Qwen3.5-2B (plus LFM2.5-1.2B lub MiniCPM5-1B jako kontrola mniejszego rozmiaru), bez treningu, w Q4, na 100 zadaniach, w naszym harnessie z 4 turami. Kryteria w kolejności: F1 plików, metryka linii, odsetek błędów formatu, czas na M2 Pro, licencja. Opcja do rozważenia: start od checkpointu ColGrep-Agent-2B (Apache-2.0). Ma on jednak inne narzędzia i budżet 10 tur, więc byłoby to dostrajanie cudzego agenta, a nie własny przepis. Decyzję trzeba zapisać jawnie.
3. **Metryka główna, ustalona z góry:** metryka zakresów linii (F1 linii plus pokrycie i ciasność), liczona na dwóch gold (z łatki i z trajektorii). Metryki wtórne: F0,5 plików, czas p50/p95 na M2 Pro, szczytowy ślad pamięci. F1 plików pełni rolę bramki („nie gorzej niż −2 pkt”), nie celu.
4. **Budżet 4 tur i 8 wywołań zostaje, ale jako świadomy zakład o czas.** ColGrep-Agent-2B ma 10 tur. Jeśli wygramy na czasie przy porównywalnym F1, to właśnie krótszy budżet będzie jedną z przyczyn.
5. **Narzędzia:** `grep`/`glob`/`read`, przy czym `read` domyślnie zwraca szkielet, a `expand(zakres)` dociąga treść. colgrep zostaje jako ablacja, LSP jako późniejszy eksperyment.
6. **Format wyniku:** `{ścieżka, start, koniec, pewność, hash treści, commit}`, udostępniany przez MCP (z `structuredContent`) i jako CLI.
7. **Trening (po bramkach 0 USD):** SFT → RL z nagrodą zakresów (pokrycie × ciasność, plus „zatwierdzenie” znalezionego fragmentu) i z nagrodą kalibracji, a potem pomiar Q4. QAT tylko przy spadku >3 pkt.
8. **Bramki wydatków.** Przed jakimkolwiek płatnym GPU (i przed rejestracją kredytu GCP, której zegar biegnie od dnia rejestracji, jak przypomina wcześniejszy raport) wykonać krok 0 i testy 1–4, łącznie za 0–20 USD. Wydatki na trening tylko wtedy, gdy przynajmniej jeden z kierunków 1–3 pokaże zysk w taniej wersji.
9. **Zamiast „przełomu” trzy twierdzenia do obalenia** (progi to moje propozycje, do zatwierdzenia przez właściciela):
   - (T1) przy ≤1,5 GB wag i medianie ≤8 s na M2 Pro F1 linii na SWE-bench Lite wyższe o ≥3 pkt niż ColGrep-Agent-2B w Q8, w tym samym harnessie;
   - (T2) spadek F1 plików z BF16 do Q4_K_M ≤2 pkt;
   - (T3) w Claude Code z Sonnet 5.5, na co najmniej 50 pytaniach, koszt niższy o ≥30% przy trafności nie niższej o więcej niż 1 pp i czasie nie dłuższym o więcej niż 2 s względem samego głównego agenta.
   
   T3 to jedyne twierdzenie, które odpowiada wprost na pytanie „czy użytkownik oszczędza”. Wymaga własnego zbioru pytań, bo zbioru LightOn nie znaleziono.
10. **Definicja limitu pamięci** pozostaje otwarta (pytanie z wcześniejszego raportu). Proponuję: limit dotyczy pliku wag (≤1,5 GB), a szczyt pamięci procesu raportujemy osobno.

## Czego nie sprawdzono

**Źródła nieodnalezione lub nieprzeczytane:**

- blog LightOn „Cutting Frontier Coding Agents' Tokens by a Third”: wyniki z Claude Code znam tylko z prasy, a zbiór 52 pytań nie został odnaleziony;
- ostatnie ~15 tys. znaków artykułu 2610.05099;
- dokładna definicja F1 linii na karcie ColGrep-Agent-2B;
- rozmiary i dokładność jego 6 wariantów kwantyzacji;
- karta MiniCPM5-2B (licencja, dokładna liczba parametrów);
- czy wagi modeli z artykułu Small Agents zostały wydane.

**Regulaminy i licencje:**

- regulaminy Morph, Relace i Augment dotyczące publikowania benchmarków;
- licencja LFM2.5 (znana tylko z wcześniejszego raportu);
- licencja wag CodeScout-1.7B.

**Pomiary, których nikt (w tym my) nie wykonał:**

- czas prefillu i generowania oraz pamięć dowolnego z kandydatów na M2 Pro;
- dojrzałość obsługi Gated DeltaNet (Qwen3.5) w llama.cpp i MLX;
- jakość po kwantyzacji w lokalizacji kodu dla jakiegokolwiek modelu;
- wpływ szkieletowych obserwacji na agenty ≤2B;
- dociąganie do składni w lokalizacji;
- jak cache tokenów liczy się do limitów abonamentu.

**Rynek:**

- Factory, model bazowy Cursora, Amp Librarian;
- czy indeks embeddingów w Codex CLI został wydany;
- niezależne powtórzenie dowolnej liczby SWE-grep, WarpGrep, Relace, Augment, claude-context, mgrep i codebase-memory;
- modele bazowe nieprzebadane w tej rundzie: Gemma 3n/3 1B, SmolLM3, Granite 4 nano, Phi-4-mini, Nemotron Nano, Ministral, Llama 3.2 1B, OLMo.

**Ekonomia:** wszystkie progi opłacalności to szacunki oparte na założeniach. Nie ma kontrolowanego badania, które mierzy lokalnego małego subagenta i tego samego głównego agenta szukającego samodzielnie jednocześnie pod kątem czasu, kosztu i skuteczności.

## Wnioski

Pytanie zmieniło się z „czy da się zbudować mały lokalny model, który zwraca zakresy linii” na „czy da się zbudować taki, który użytkownikowi **nie zabiera czasu** i **nie psuje trafności**”. Pierwsze już rozstrzygnięto (ColGrep-Agent-2B). Drugie jest otwarte, a jedyny opublikowany pomiar wypada negatywnie dla czasu. To dobra wiadomość dla anna-grep, bo zwycięstwo w tej konkurencji jest wąskie, mierzalne i nie wymaga konkurowania z modelami frontier. Wymaga trzech rzeczy: krótszej trajektorii, ciaśniejszych zakresów i umiejętności powiedzenia „nie wiem”. Wszystkie trzy da się wstępnie sprawdzić na MacBooku, zanim wyda się pierwszego dolara na GPU.

Drugi wniosek dotyczy kolejności pracy. Najtańszy i najbardziej nowatorski pierwszy krok to nie trening, tylko uczciwy pomiar: istniejący otwarty agent w Q4, na laptopie, z dociąganiem do składni i z krzywą ryzyko–pokrycie. Jeśli te pomiary pokażą, że F1 linii rośnie po dociąganiu, że Q4 nie psuje wyniku i że prosta pewność oddziela dobre odpowiedzi od złych, projekt ma gotową, falsyfikowalną tezę i uzasadnienie wydatków na trening. Jeśli nie pokażą, ta sama praca jest publikowalnym, niezależnym benchmarkiem, którego dziś brakuje całej dziedzinie.

## Źródła

**Zamknięte subagenty i produkty**

- Claude Code, zmiany W27: https://code.claude.com/docs/en/whats-new/2026-w27
- Claude Code, subagenty: https://code.claude.com/docs/en/sub-agents
- Zgłoszenia Explore: https://claudeissues.com/issue/45357-explore-agent-defaults-to-haiku-overflows-with-real-world-mcp-setups, https://claudeissues.com/issue/50284-explore-subagent-always-fails-with-prompt-is-too-long-when-many-mcp-servers-are, https://github.com/anthropics/claude-code/issues/72940
- Cognition, SWE-grep: https://cognition.com/blog/swe-grep
- Cognition, Don't build multi-agents: https://cognition.com/blog/dont-build-multi-agents
- Morph WarpGrep v2: https://www.morphllm.com/blog/warpgrep-v2.md; dokumentacja: https://docs.morphllm.com/sdk/components/warp-grep/index; cennik: https://morphllm.com/pricing; benchmarki: https://morphllm.com/benchmarks/warp-grep; porównanie: https://www.morphllm.com/comparisons/swe-grep-vs-warpgrep; dedicated: https://www.morphllm.com/dedicated; MCP: https://docs.morphllm.com/mcpquickstart
- YC launch WarpGrep v2: https://www.ycombinator.com/launches/PZx-warpgrep-v2-code-search-subagent-1-on-swe-bench-pro
- Relace FAS: https://hn.jakechampion.name/reader/https://www.relace.ai/blog/fast-agentic-search; https://openrouter.ai/models/relace/relace-search; https://docs.relace.ai/docs/fast-agentic-search/agent
- Cursor: https://cursor.com/blog/semsearch, https://cursor.com/blog/fast-regex-search
- Codex CLI (wtórne): https://codex.danielvaughan.com/2026/08/13/deep-agentic-search-vs-semantic-search-repository-code-qa-codex-cli-subagent-delegation-context-rot/; https://github.com/openai/codex/issues/5181
- Augment: https://www.augmentcode.com/changelog/context-engine-mcp-in-ga, https://www.augmentcode.com/product/context-engine-mcp
- Amp Librarian: https://ampcode.com/news/librarian
- GitHub Copilot: https://github.blog/changelog/2026-03-17-copilot-coding-agent-works-faster-with-semantic-code-search/
- Cline: https://cline.bot/blog/why-cline-doesnt-index-your-codebase-and-why-thats-a-good-thing; Roo: https://docs.roocode.com/features/codebase-indexing

**Otwarte narzędzia i modele wyszukiwania**

- ColGrep-Agent-2B: https://huggingface.co/lightonai/colgrep-agent-2B
- LightOn w prasie: https://letsdatascience.com/news/lighton-tells-lds-why-finding-the-right-file-is-not-enough-b73a7670, https://explainx.ai/blog/colgrep-agent-2b-local-code-search-cuts-claude-code-tokens-34-percent-2026
- ColGREP / next-plaid: https://github.com/lightonai/next-plaid
- Small Agents with Semantic Search (2610.05099): https://arxiv.org/html/2610.05099
- CodeScout: https://huggingface.co/OpenHands/CodeScout-4B, https://huggingface.co/OpenHands/CodeScout-1.7B/blob/main/README.md, https://arxiv.org/html/2603.17829
- Serena: https://github.com/oraios/serena; claude-context: https://github.com/zilliztech/claude-context; mgrep: https://github.com/mixedbread-ai/mgrep; ck: https://github.com/BeaconBay/ck; Probe: https://github.com/probelabs/probe; codebase-memory-mcp: https://github.com/DeusData/codebase-memory-mcp, https://arxiv.org/abs/2603.27277, https://andrew.ooo/posts/codebase-memory-mcp-review/; semantic-code-mcp: https://github.com/vrppaul/semantic-code-mcp

**Oszczędności, koszty, dowody negatywne**

- SHERLOC (2606.24820): https://arxiv.org/pdf/2606.24820, https://arxiv.org/html/2606.24820
- How Do AI Agents Spend Your Money? (2604.22750): https://arxiv.org/pdf/2604.22750v2
- SWE-Explore (2606.07297): https://arxiv.org/html/2606.07297
- Agent Retrieval Bench: https://arxiv.org/html/2607.24882, https://agent-retrieval-bench.github.io/blog.html
- ContextBench: https://arxiv.org/html/2602.05892v1
- Chroma, Context Rot: https://www.trychroma.com/research/context-rot
- Anthropic: https://www.anthropic.com/engineering/multi-agent-research-system, https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Cennik Anthropic: https://platform.claude.com/docs/en/about-claude/pricing; cennik OpenAI: https://developers.openai.com/api/docs/pricing

**Kierunki badawcze**

- A²Agent: https://arxiv.org/html/2608.29831
- RepoNavigator: https://arxiv.org/html/2512.20957v3
- SWE-Pruner: https://arxiv.org/html/2601.16746v1; SWE-Pruner Pro: https://huggingface.co/papers/2607.18213
- Kwantyzacja a narzędzia: https://neurips.cc/virtual/2026/171271, https://neurips.cc/virtual/2026/171153, https://www.docker.com/blog/local-llm-tool-calling-a-practical-evaluation/; mieszana precyzja: https://arxiv.org/html/2602.02711
- T2L-Agent: https://arxiv.org/html/2510.02389v3

**Modele bazowe**

- Gemma 4: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/, https://gemma.ai/models/gemma-4/model-card/, https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main, https://huggingface.co/unsloth/gemma-4-e2b-it-qat-GGUF, https://ai.google.dev/edge/litert-lm/models/gemma-4
- Qwen3.5-2B: https://huggingface.co/Qwen/Qwen3.5-2B; Artificial Analysis: https://artificialanalysis.ai/articles/qwen3-5-small-models, https://artificialanalysis.ai/models/open-source/tiny
- MiniCPM5-1B: https://huggingface.co/openbmb/MiniCPM5-1B
- LFM2.5-1.2B: https://ollama.com/LiquidAI/lfm2.5-1.2b-instruct, https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/tree/main, https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/LICENSE, https://recipes.vllm.ai/LiquidAI/LFM2.5-1.2B-Instruct
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json; pomiar na M4 Pro: https://omlx.ai/benchmarks/hux2lr1t
- Badanie skali niedostrajanych modeli (2610.33958): https://arxiv.org/html/2610.33958
