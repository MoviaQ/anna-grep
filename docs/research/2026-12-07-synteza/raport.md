# Synteza researchu: co nowe dowody zmieniają w planie anna-grep

> To nie jest czwarty przegląd literatury od zera. Łączę trzy wcześniejsze raporty (2026-12-03, 2026-12-04, 2026-12-04 „trzecia perspektywa”) z nowymi pracami, które przeczytałem w tej sesji. Każda teza ma etykietę: **Pierwotne** (abstrakt lub pełny tekst źródła), **Wtórne** (blog/prasa), **Szacunek** (moje obliczenie), **Nie sprawdzono**.

## Streszczenie: sześć wniosków

1. **Teza projektu ma teraz bezpośredni dowód.** W artykule ColGrep wytrenowany Qwen3-1.7B osiąga 67,29 F1 plików, więcej niż nietrenowany Qwen3-32B z tym samym narzędziem (63,50). Mały, wytrenowany lokalizator potrafi pobić dużo większy model bez treningu. [Pierwotne, arXiv 2610.05099]

2. **Wąskim gardłem małego modelu nie jest znalezienie kodu, tylko użycie tego, co już widzi.** W badaniu pre-rejestrowanym na 9 modelach „konwersja” pokazanego złotego fragmentu wynosi 0,09 dla 1,7B, 0,24 dla 4B i 0,40 dla 32B. Narzędzia pomagają głównie dlatego, że częściej *pokazują* złoty kod, a nie dlatego, że model lepiej go szuka. [Pierwotne, arXiv 2610.33958]

3. **Błędne wyniki narzędzi aktywnie szkodzą małym modelom.** Placebo z losowymi fragmentami obniżyło wynik Qwen3-1.7B o 2,0 pp, a Gemma 4 E2B o 4,4 pp. To argument za precyzją, nie tylko kompletnością. [Pierwotne, 2610.33958]

4. **Na Apple Silicon optymalizuj prefill i cache prefiksu, nie dekodowanie.** W niezależnym pomiarze kroki agenta spędzały 77% czasu w prefillu, a wszystkie sześć metod spekulacyjnego dekodowania spowalniały M2 Pro. Cache prefiksu skrócił czas ścienny na 9. turze o 57%. [Pierwotne, arXiv 2610.31479; pomiar blogowy, Towards Data Science]

5. **F1 linii to otwarte pole, bo nikt go poważnie nie publikuje.** Artykuł ColGrep raportuje F1 plików, klas i funkcji, ale nie linii; 19,92 F1 linii pojawia się tylko na karcie modelu. SWE-Explore jest jednym z niewielu zbiorów z prawdziwym złotem na poziomie linii. To jednocześnie szansa i ryzyko: łatwo wygrać metrykę, której nikt nie sprawdził. [Pierwotne: 2610.05099, 2606.07297]

6. **Bezpieczeństwo trzeba rozwiązać architekturą, nie promptem.** W badaniu CapScope wstrzyknięta akcja wykonała się w 33–47 z 75 przebiegów przy zwykłych uprawnieniach, ale w 3 z 75 przy uprawnieniach ograniczonych per agent. Skuteczność naprawy pozostała podobna (68/75 vs 68–72/75). [Pierwotne, arXiv 2609.08371]

## 1. Nowe dowody, które naprawdę zmieniają obraz

### 1.1 Pre-rejestrowane badanie skali (arXiv 2610.33958)

To najbardziej rzetelna praca o małych agentach lokalizujących, jaką znalazłem. 9 modeli (Qwen3 0,6B–32B; Gemma 4 E2B, E4B, 12B), 500 zadań SWE-bench spoza Verified, 4 zestawy narzędzi plus placebo, 5 ziaren na warunek, 170 500 epizodów w części głównej (227 800 łącznie). Hipotezy zamrożono przed uruchomieniem.

Wyniki, które mają znaczenie:

- Narzędzia strukturalne podnoszą Acc@10 funkcji o +0,077 przy 1,7B, +0,101 przy 4B, +0,068 przy 8B i +0,073 przy 14B. Przy 32B zysk to +0,026 i nie przechodzi korekty Holma.
- Zysk pochodzi z indeksu embeddingów, nie z grafu kodu. Graf nie dodaje nic mierzalnego dla większości rozmiarów, a sam graf bez embeddingów nie pomaga przy 1,7B, 14B i 32B.
- Dekompozycja pokazuje, że to głównie **ekspozycja**: narzędzia częściej pokazują złoty fragment. Po wstrzyknięciu jednej linii grep z goldem zysk wyniósł +0,069 przy 1,7B, +0,164 przy 4B, +0,214 przy 32B. Znormalizowany przez „wolne miejsce” wskaźnik konwersji to 0,09 / 0,24 / 0,40.
- Placebo nie pomaga, a dwóm małym modelom szkodzi: −0,020 dla Qwen3-1.7B, −0,044 dla Gemma 4 E2B.
- Model 4B z narzędziami **nie** dorównuje 32B bez narzędzi (H3 odrzucona).
- Przy 4B zestaw narzędzi skrócił epizod z 15,1 kroków i 20 s do 8,4 kroków i 12,7 s.
- Pojedynczy przebieg jest tak zaszumiony, że 5 ziaren było konieczne: szum między przebiegami to 65–93% wariancji różnicy na zadanie.

**Co to znaczy dla anna-grep.** Po pierwsze, samo dodanie narzędzi to za mało: model musi *działać* na tym, co widzi. Trening powinien więc zawierać przykłady, w których właściwy plik jest już w kontekście, a model ma go poprawnie zgłosić i wykorzystać. Po drugie, fałszywe wskazania są gorsze niż brak narzędzia, więc precyzja jest ważniejsza, niż sugerowałaby ogólna obserwacja z ContextBench, że modele wolą kompletność. Po trzecie, graf kodu jako osobna funkcja nie jest wart inżynierii przed pomiarem.

### 1.2 Artykuł ColGrep (arXiv 2610.05099) a karta modelu

Poprzedni raport cytował kartę ColGrep-Agent-2B. Artykuł daje pełniejszy obraz:

| Etap (Qwen3-1.7B) | grep, F1 plików | colgrep, F1 plików |
|---|---:|---:|
| baza | 18,75 | 34,51 |
| ważony SFT | 50,13 | 55,09 |
| + RL (nagroda F1 plików) | 63,75 | 67,29 |

- Qwen3-32B bez treningu z colgrep: 63,50. Czyli 1,7B po pełnym treningu jest o 3,79 pp wyżej.
- Przewaga semantycznego wyszukiwania nad grepem maleje wraz z treningiem: 15,8 pp na bazie, 5,0 po SFT, 3,5 po RL. **Trening jest większą dźwignią niż interfejs.**
- Agent wieloturowy zużywa średnio 3,7 tury i 2,06 wywołania wyszukiwania, mimo limitu 10 tur.
- Trening: 2 etapy. Ważony SFT, gdzie wagi tur zależą od wyniku wyszukiwania (nowy złoty plik 1,0; ponowne sprawdzenie 0,6; tylko nietrafne 0,3; błąd/pusty 0,05), potem GRPO. Dane SFT: 2 688 repozytoriów, 13 452 checkoutów, 4 288 przypadków Pythona i 9 164 w 7 innych językach. RL: ~11 000 przypadków z 33 repozytoriów. Deduplikacja i dekontaminacja przez dopasowanie długich n-gramów.
- Abstrakt podaje 44,1% krótszą trajektorię na CPU i 29,1% mniej tokenów.
- Artykuł **nie raportuje F1 linii**. Karta modelu podaje 19,92 F1 linii przy 76,18 F1 plików (SWE-bench Lite). To nadal deklaracja autorów, nie recenzowany wynik.

**Co to znaczy.** Plan treningu z poprzedniego raportu (SFT → RL z nagrodą zakresów) jest zgodny z literaturą, ale brakuje w nim ważenia tur według trafności wyszukiwania. To tani element, który w ColGrep dał wyraźny zysk. Drugi wniosek: jeśli Zoptymalizujemy tylko F1 plików, powtórzymy ColGrep. Różnicą ma być linia.

### 1.3 SWE-Explore i ContextBench: jak naprawdę mierzyć linie

**SWE-Explore** (arXiv 2606.07297): 848 zgłoszeń, 10 języków, 203 repozytoria. Explorer zwraca ranking regionów kodu w stałym budżecie linii. Złoto na poziomie linii pochodzi z niezależnych trajektorii, które rozwiązały to samo zgłoszenie, a nie z jednej łatki. Metryki: pokrycie, ranking, efektywność kontekstu. Autorzy raportują, że te metryki śledzą późniejsze zachowanie naprawy, a F1 plików jest już wysoki dla nowoczesnych metod, różnice zaś widać w pokryciu linii. Licencja artykułu to CC BY-NC-ND 4.0; licencji samego zbioru nie sprawdziłem.

**ContextBench** (arXiv 2602.05892): 1 136 zadań, 66 repozytoriów, 8 języków, ręcznie oznaczony kontekst złoty. Wnioski: wyszukane konteksty mają dużą lukę „zbadane vs wykorzystane”, modele konsekwentnie wolą kompletność nad precyzją, a wymyślne ramy agenta dają tylko marginalny zysk nad samym modelem.

**Synteza.** Złoto z jednej łatki jest zbyt wąskie; złoto z udanych trajektorii jest lepsze i już ma benchmark. Budżet linii z D-015 jest właściwym pomysłem. Ale ContextBench i badanie skali mówią coś sprzecznego o precyzji: ogólnie modele ją poświęcają dla kompletności, natomiast małym modelom błędne wyniki szkodzą. Rozwiązanie: raportować oba i testować osobno na małym modelu, zamiast przenosić wniosek z 30B na 2B.

### 1.4 Apple Silicon: co naprawdę przyspiesza

Niezależne badanie czterech rodzin optymalizacji (arXiv 2610.31479) na M2 Pro, M3 Ultra, M4 Pro i RTX 4090:

- **Spekulacyjne dekodowanie: brak zysku end-to-end na Apple.** Wszystkie sześć metod obniżyły przepustowość dekodowania na M2 Pro o 25,2–69,8% dla modelu 4-bit. Najbliżej remisu był N-gram: −5,5% E2E.
- **Przycinanie KV cache pomaga:** do 1,75× przepustowości E2E przy kontekście 4096 i 256 wygenerowanych tokenach na M2 Pro. Przy 512 tokenach maksimum to tylko 1,24×.
- **Ponowne użycie prefiksu pomaga najbardziej:** czas ścienny na turach 3, 5 i 9 spadł o 33%, 42% i 57%. To oszczędność prefillu, nie szybsze dekodowanie.
- **Kwantyzacja zależy od maszyny.** Zysk nie jest cechą metody, tylko kombinacji metoda–runtime–sprzęt–obciążenie.

Blog na Towards Data Science mierzy to samo z innej strony: 29 854 zliczonych żądań, kroki agenta z kontekstem ~4 tys. tokenów spędzały 77% czasu w prefillu. Spekulacyjne dekodowanie przyspieszyło pojedyncze wywołania narzędzi 1,4–1,7×, ale w pętli agenta bez cache było 6% wolniejsze; z cache prefiksu stało się 10% szybsze. To pomiar blogowy, nie recenzowany.

**Co to znaczy.** Nie planuj zysku z dekodowania. Mierz **TTFT i czas prefllu** przy realistycznych promptach, włącz cache prefiksu między turami, trzymaj kontekst krótki. To zgadza się z D-020 (krótka trajektoria) i dodaje konkretną technikę: ponowne użycie prefiksu, nie draft model.

### 1.5 Projekt narzędzi i dane treningowe (arXiv 2610.35981)

Praca „Small agents should know what their tools do” pokazuje, że małe modele wywołują narzędzia, ale nie rozumieją ich skutków: usuwają bez pytania, powtarzają zapisy, czytają stan, który już mają. Autorzy budują EffectWorld, gdzie każde narzędzie deklaruje efekt, idempotencję i zasoby odczytu/zapisu. LoRA trenowana na takich danych:

- Qwen3-4B: sukces 53% → 99% w rozkładzie, 52% → 81% na odłożonym podziale z nieznanymi typami zadań, 74% → 83% w nieznanej domenie, przy ~1/3 tokenów wyjścia;
- BFCL: wieloturowa dokładność 21,9 → 26,6, przy zachowanej dokładności live;
- **pułapka danych:** szablony odmowy w popularnych publicznych korpusach uczą mały model *nie* wywoływać narzędzi; BFCL non-live spadł z 88,0 do 31,4. Przefiltrowanie przywróciło 84,8;
- uczenie niosą przykłady pozytywne, nie negatywne: cele supresji i preferencji na zweryfikowanych negatywach nie dały nic ponad samo SFT.

**Co to znaczy.** Schemat narzędzia anna-grep powinien deklarować „read-only, idempotent, no network, effects: none”, a nie tylko opisywać parametry. Przy budowie danych treningowych trzeba odfiltrować szablony odmowy i nie liczyć na trening negatywami.

### 1.6 Bezpieczeństwo: uprawnienia per agent (arXiv 2609.08371)

CapScope wylicza „sufit uprawnień” z zaufanego wejścia, a potem daje każdemu podagentowi osobny zestaw typowanych uprawnień trzymanych poza kontekstem modelu. Każde wywołanie narzędzia jest sprawdzane względem uprawnień tego agenta, który je wydał. Wynik: wstrzyknięty efekt wykonał się w 33–47 z 75 przebiegów przy zwykłych uprawnieniach i globalnej polityce, ale w 3 z 75 przy CapScope. Jednocześnie ukończono 68 z 75 napraw, a warianty bazowe 68–72 z 75 (5 zadań, 5 powierzchni wstrzyknięcia, 3 próby).

**Co to znaczy.** To mocniejszy dowód niż mój poprzedni wpis o „tylko odczycie”. Dla anna-grep: serwer ma mieć sufity uprawnień (tylko odczyt w katalogu repo, bez sieci, bez wykonywania), a nie polegać na tym, że model rozpozna złośliwy tekst. To wspiera propozycję D-025 z „trzeciej perspektywy”.

## 2. Co się zgadza, a co się kłóci między raportami

| Twierdzenie z wcześniejszych raportów | Nowy dowód | Werdykt |
|---|---|---|
| Qwen3-1.7B jest domyślną bazą | ColGrep trenuje go skutecznie, ale MiniCPM5-2B i Qwen3.5-2B mają lepsze profile pamięci | **Utrzymać D-023**: konkurs baz, bez domyślnego |
| Semantyczne wyszukiwanie to główna dźwignia | Pomaga bazie bardzo (+15,8 pp), ale po treningu różnica spada do 3,5 pp | **Częściowo**: dźwignią jest trening + interfejs, nie sam interfejs |
| Więcej narzędzi = lepiej | Graf kodu nie dodaje nic ponad embeddingi; placebo szkodzi | **Odrzucone** |
| Spekulacyjne dekodowanie przyspieszy lokalny model | Na Apple brak zysku E2E, dekodowanie wolniejsze | **Odrzucone** dla M2 Pro |
| Wąskim gardłem jest szybkość dekodowania (tok/s) | 77% czasu to prefill; cache prefiksu daje −57% czasu | **Zastąpione**: mierzyć TTFT i prefill |
| F1 linii to metryka, którą trzeba wygrać | Nikt jej nie publikuje poza kartami modeli; SWE-Explore mierzy pokrycie linii | **Wzmacniane**: to pole jest otwarte, ale wymaga własnego złota |
| 4 tury z narzędziami wystarczą | SWE-grep używa 4 tur i 8 równoległych wywołań; ColGrep średnio 3,7 przy limicie 10 | **Utrzymać D-020**, ale logować, gdy model dobija do limitu |
| Q4 jest akceptowalne, jeśli średnia dokładność się nie zmienia | Średnia ukrywa pominięte wywołania; NF4 prawie potroił pominięcia przy 1,7B | **Utrzymać bramkę Q4**, mierzyć tryby błędów |

## 3. Wnioski dla projektu

1. **Teza jest obroniona, ale przewaga nie leży tam, gdzie wygląda.** „Mały model + semantyczne wyszukiwanie” to już ColGrep. anna-grep musi wygrać gdzie indziej: precyzyjne zakresy linii, trening na konwersję („zgłoś to, co widzisz”), niski koszt prefllu i bezpieczeństwo egzekwowane po stronie serwera.

2. **Główna metryka zostaje F1 plików, ale brama produktowa powinna być pokrycie linii przy budżecie.** Skoro różnica między metodami jest głównie w liniach, to tam jest miejsce na wynik. Zgadzam się z D-021, z zastrzeżeniem: nie da się uczciwie porównać F1 linii z ColGrep, bo on go nie publikuje. Trzeba zbudować własny pomiar i porównywać na tym samym harnessie.

3. **Precyzja przed kompletnością.** Dla małego modelu błędne wskazania obniżają wynik. W nagrodzie RL warto karać fałszywe pozycje, a nie tylko nagradzać pokrycie. To odwrotność domyślnego zachowania dużych modeli opisanej w ContextBench.

4. **Trening na konwersję, nie tylko na wyszukiwanie.** Zestaw danych powinien zawierać epizody, w których złoty fragment już jest w kontekście narzędzia, a nagroda zależy od poprawnego wykorzystania. To odpowiedź na konwersję 0,09.

5. **Latencja: prefill i cache prefiksu.** Krótkie prompty, stały prefiks systemowy, brak spekulacji. Kolejność optymalizacji: (a) cache prefiksu między turami, (b) krótszy kontekst, (c) przycinanie KV przy długim kontekście, (d) dopiero potem szybszy dekoder.

6. **Bezpieczeństwo: uprawnienia, nie filtry.** Odczyt tylko w realpath repo, bez sieci, bez powłoki, limity rozmiaru, schemat wyniku. Testy z wrogimi fixture’ami mają sprawdzać, że żądanie jest *zablokowane*, a nie że model „nie chciał”.

## 4. Plan eksperymentów po syntezie (0 USD najpierw)

| # | Eksperyment | Rozstrzyga | Kryterium zabicia |
|---|---|---|---|
| 1 | Test konwersji: wstrzyknij złote linie do wyniku narzędzia i zmierz, jak często model je zgłasza | Czy nasz model cierpi na problem 0,09 | Konwersja < 0,2 → trening na konwersję przed skalowaniem |
| 2 | Q4/Q5/Q8 na 100 zadaniach; osobno pominięte i błędne wywołania | Czy Q4 wchodzi | >3 pp spadku lub >2× pominięć → Q5/QAT |
| 3 | Prefill i TTFT: 3 modele × 4k/8k/16k, z cache prefiksu i bez | Czy optymalizujemy właściwą rzecz | Cache daje < 10% → zmierzyć ponownie na prawdziwych promptach |
| 4 | Złoto A (łatka) vs B (trajektorie) na 100 zadaniach | Czy ranking modeli się zmienia | Ranking się zmienia → raportować oba, decyzje oprzeć na B |
| 5 | Placebo: losowe fragmenty zamiast trafnych | Czy błędne wyniki szkodzą naszemu modelowi | Spadek > 2 pp → priorytet precyzji |
| 6 | Testy uprawnień: 10–20 wrogich fixture’ów | Czy „tylko odczyt” wystarcza | Każdy wyciek lub odczyt poza repo = blokada |
| 7 | End-to-end: 50–100 zadań, agent ± anna-grep | Czy to się opłaca | Czas rośnie, trafność nie → produkt przegrywa |

Kolejność ma znaczenie: 1, 5 i 3 są tańsze niż trening i mogą go unieważnić.

## 5. Czego nie sprawdziłem

- **FastContext (arXiv 2606.14066)** jest wycofany przez autora. Nie cytuję jego liczb jako dowodu, choć kierunek (osobny subagent eksploracji) zgadza się z SWE-grep.
- **Badanie skali** dotyczy tylko Pythona, jednego minimalnego harnessu i serwera RTX PRO 6000, nie Apple Silicon.
- **Praca o Apple Silicon** używa Qwen3-4B i LFM2.5-2.6B, nie naszych modeli 1,7–2B. Wnioski o spekulacji są dla tych konfiguracji.
- **ColGrep** to liczby autorów (LightOn), 5 ziaren, ich harness. Karta modelu to deklaracja, nie recenzja.
- **SWE-Explore**: licencja artykułu CC BY-NC-ND 4.0; licencji zbioru i kodu nie sprawdziłem.
- **ContextBench** nie testuje modeli ≤2B.
- **EffectWorld** to syntetyczny świat efektów, nie prawdziwe repozytoria.
- **CapScope** to 5 zadań, 5 powierzchni, 3 próby na komórkę (300 przebiegów łącznie) — mała, ale dobrze zaprojektowana próba.
- **Własne pomiary**: żadnego nie wykonałem w tej sesji; wszystkie liczby pamięci i szybkości dla anna-grep pozostają szacunkami.

## 6. Źródła

**Pierwotne (przeczytane w tej sesji)**

- Saurav Bellam, „How Much Do Structural Tools Help Small Coding Agents? A Pre-Registered Scale Study of Code Localization”, arXiv 2610.33958: https://arxiv.org/abs/2610.33958
- LightOn i in., „Small Agents with Semantic Search: Efficient Multilingual Code Localization”, arXiv 2610.05099: https://arxiv.org/html/2610.05099v1
- „Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon”, arXiv 2610.31479: https://arxiv.org/abs/2610.31479
- „Small agents should know what their tools do”, arXiv 2610.35981: https://arxiv.org/abs/2610.35981
- „Authority Is Not a String: A Capability-Scoped Harness for Prompt-Injection-Resistant Coding Agents”, arXiv 2609.08371: https://arxiv.org/abs/2609.08371
- „SWE-Explore: Benchmarking How Coding Agents Explore Repositories”, arXiv 2606.07297: https://arxiv.org/abs/2606.07297
- „ContextBench: A Benchmark for Context Retrieval in Coding Agents”, arXiv 2602.05892: https://arxiv.org/abs/2602.05892
- Cognition, „Introducing SWE-grep and SWE-grep-mini”: https://cognition.com/blog/swe-grep
- ColGrep-Agent-2B, karta modelu: https://huggingface.co/lightonai/colgrep-agent-2B

**Wtórne / pomiar blogowy**

- Ankur Tomar, „Speculative Decoding Makes Tool Calls Faster. Agents Need a Cache.”, Towards Data Science, 2026-11-27: https://towardsdatascience.com/speculative-decoding-makes-tool-calls-faster-agents-need-a-cache
- Morph, „Agentic Search: How Coding Agents Find the Right Code”, 2026-02-23: https://www.morphllm.com/agentic-search
- FastContext, arXiv 2606.14066 (wycofany): https://arxiv.org/abs/2606.14066

**Wcześniejsze raporty**

- [2026-12-03: mały model lokalizacji](../2026-12-03-maly-model-lokalizacji/raport.md)
- [2026-12-04: subagenty i modele bazowe](../2026-12-04-subagenty-i-modele-bazowe/raport.md)
- [2026-12-04: trzecia perspektywa](../2026-12-04-trzecia-perspektywa/raport.md)
