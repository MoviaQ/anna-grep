# Post-trening na Hugging Face: GRPO, GRPOTrainer, środowiska (OpenEnv, FineEnvs) i co z tego dla anna-grep

Data: 2026-12-10. Powód: właściciel nie ma budżetu na płatne GPU i pyta, czy praktyki post-treningu z ekosystemu Hugging Face pozwolą zrobić z małego modelu wyspecjalizowany „model grep”.

Poziomy pewności jak w poprzednich raportach: **[P]** źródło pierwotne (dokumentacja, kod, artykuł), **[D]** deklaracja autorów bez naszej weryfikacji, **[W]** źródło wtórne, **[S]** nasz szacunek. Niczego z tego raportu nie uruchamialiśmy.

## TL;DR

1. **GRPO** to uczenie przez wzmacnianie bez osobnego krytyka: model generuje grupę prób tego samego zadania, każdą ocenia funkcja nagrody, a przewagą jest odchylenie od średniej grupy. Do naszego zadania pasuje idealnie, bo mamy już **sprawdzalną nagrodę**: nasz scoring (F1 plików i linii) z `harness/scoring.py`. [P]
2. **`GRPOTrainer` w TRL ma `environment_factory`**: klasa z metodą `reset()` (zwraca prompt), publicznymi metodami jako narzędziami i opcjonalnym `get_reward()`. To prawie 1:1 nasz `RepoTools` (`grep`, `glob`, `read`, `finish`) plus scoring. Qwen3 i Qwen3.5 są na liście przetestowanych modeli. [P]
3. **OpenEnv** (Meta/PyTorch + HF) i **FineEnvs** to standard i katalog środowisk z gotowymi przepisami. Nie potrzebujemy ich do treningu (nasze środowisko to lokalny `ripgrep`, nie piaskownica), ale ich przepisy są najlepszym wzorem. [P]
4. **Przepis już istnieje dla naszego zadania**: LightOn na Qwen3-1.7B: ważone SFT na przebiegach nauczyciela, potem RL z nagrodą F1 plików → F1 plików na SWE-bench Lite z 55,09 do 67,29; kara za tury utrzymała 67,34 przy krótszych przebiegach. Kosztowało to 8× H100 (2 do treningu, 6 do generowania). [D]
5. **Bez GPU RL się nie da** w rozsądnym czasie: GRPO na Macu (MLX) istnieje, ale jest o rzędy wielkości za wolne na wieloturowe przebiegi. [W] Realne tanie opcje: darmowe T4 (Colab/Kaggle) albo HF Jobs (T4 0,40 USD/h, L4 0,80 USD/h, A10G 1,00 USD/h). [W, ceny do sprawdzenia]
6. **Darmowe dane do SFT istnieją**: otwarte zbiory przebiegów agentów SWE (np. `nvidia/Open-SWE-Traces`, 207 tys. przebiegów, CC BY 4.0). Część „szukania” przed pierwszą edycją to gotowe przebiegi lokalizacji. Trzeba je przepisać na nasze narzędzia i odfiltrować repozytoria z SWE-bench Verified (D-005). [P/S]
7. **Rekomendacja**: (a) zbudować `AnnaGrepEnv` dla TRL na naszym `RepoTools` i scoringu, sprawdzić na CPU na Qwen3-0.6B przez kilka kroków; (b) darmowe SFT z otwartych przebiegów; (c) mały płatny pilot GRPO z LoRA na 1 GPU (rzędu kilku USD), żeby **zmierzyć** koszt pełnego przebiegu, zanim cokolwiek obiecamy.

## 1. GRPO w pigułce

Źródło: dokumentacja TRL `GRPOTrainer` [P].

- **Generowanie**: dla każdego promptu G prób (completions). U LightOn: grupy po 16, 8 grup w batchu, temperatura 1,0. [D]
- **Przewaga**: `(r_i − mean(r)) / std(r)` w obrębie grupy. Stąd nazwa: *Group Relative*. Nie trzeba modelu krytyka, więc pamięci potrzeba dużo mniej niż w PPO.
- **KL do modelu referencyjnego**: w TRL domyślnie `beta = 0` (wyłączone), bo nowsze prace pokazały, że nie jest potrzebne. Brak KL oszczędza drugą kopię modelu w pamięci.
- **Warianty funkcji straty** (`loss_type` w `GRPOConfig`):
  - `grpo`: oryginał, ma skrzywienie długości odpowiedzi;
  - `dapo`: normalizacja po tokenach;
  - `dr_grpo`: dzielenie przez stałą, bez skrzywienia długości; LightOn i CodeScout używają wariantów z tej rodziny;
  - `sapo`: miękkie obcinanie zamiast twardego clip;
  - `scale_rewards=False` wyłącza dzielenie przez std (Dr. GRPO), `"batch"` liczy std po całym batchu.
- **Generowanie szybkie przez vLLM** (tryb colocate albo server) lub przez continuous batching w transformers. vLLM wprowadza rozjazd trening/inferencja; TRL koryguje to importance samplingiem (domyślnie `sequence_mask`).
- **`AsyncGRPOTrainer`**: generowanie i trening równolegle, kosztem „przestarzałych” prób. Przydatne, gdy jedna próba trwa długo (piaskownice). U nas próba to milisekundy `ripgrep`, więc zwykły `GRPOTrainer` wystarczy. [S]

### Trening agenta w `GRPOTrainer`

Źródło: sekcja „Agent training” w dokumentacji TRL [P].

- `tools=[...]`: zwykłe funkcje Pythona z typami i docstringiem w stylu Google, bez stanu.
- `environment_factory=Klasa`: jedna instancja na próbę (rollout), publiczne metody to narzędzia, `reset(**kolumny_wiersza)` dostaje kolumny z `train_dataset` (np. `instance_id`, `repo`, `commit`) i zwraca prompt, `get_reward()` ocenia epizod ze stanu środowiska. Nagrody ze środowiska i z `reward_funcs` się sumują.
- `max_tool_calling_iterations` ogranicza liczbę tur z narzędziami. Odpowiednik naszego D-020 (4 tury).
- Szablon czatu musi być „prefix-preserving”. Dla Qwen3 TRL sam podmienia szablon na wersję treningową. **Ryzyko dla nas**: w inferencji używamy szablonu z GGUF w llama.cpp, więc trzeba sprawdzić, że formaty się zgadzają. [P/S]
- Przetestowane modele: m.in. Qwen3 (np. Qwen3-0.6B), Qwen3.5 (np. Qwen3.5-2B), Qwen2.5, Llama 3.x, Gemma 4. **MiniCPM5 i LFM2.5 nie są na liście**, choć FineEnvs trenuje LFM2.5 własnymi skryptami. [P]
- `environment_factory` wymaga `transformers>=5.2.0`. API zmieniało się między wersjami (`rollout_func` miał inną sygnaturę w 0.25 i 0.27), więc trzeba przypiąć wersję TRL. [P]

## 2. Środowiska: OpenEnv i FineEnvs

**OpenEnv** [P]: wspólny interfejs `reset()` / `step()` / `state()` po WebSocket, każde środowisko to obraz Dockera (lokalnie, w piaskownicy albo jako Space na HF), 40+ gotowych środowisk, integracje z TRL, Unsloth, SkyRL, ART, Oumi i innymi. Tryb „harness”: Harbor uruchamia prawdziwe agenty (Claude Code, Codex, OpenCode, mini-swe-agent) i nagrywa tokeny do RL. Środowisko może też wystawić narzędzia przez MCP w produkcji.

**FineEnvs** (Adithya S Kolavi, Apache-2.0, 2026) [P/D]: kurs i katalog „RL Environments 101” z działającymi przepisami end-to-end. Najbardziej pouczające dla nas:

- **05-multi-harness-rl**: małe modele (LFM2.5-2.6B, Qwen3.5-2B, bez myślenia) uczone GRPO na 1000 zadań z narzędziami. Ustawienia warte skopiowania: lr 3e-6 stały, temperatura 0,8, 8 prób na grupę, do 1000 aktualizacji, ewaluacja co 100. Nagroda: poprawność × (1 + premia za mało wywołań narzędzi), a środowisko, które się wysypało, jest **wykluczane**, nie liczone jako zero. Sprzęt: dwa H100/H200. [D]
- **04-smoldataenvs**: 5394 zweryfikowane zadania plus 4677 zweryfikowanych przebiegów do SFT. Wzorzec „najpierw SFT z przebiegów, potem RL”. [D]
- **03-geoguesser**: Qwen3.5-4B, wieloturowa gra, około 100 USD, 10 h na 4× A100 („albo jeden GPU, jeśli się nie spieszysz”). Daje rząd wielkości kosztu małego projektu RL. [D]
- **Skille do Claude Code** (`npx skills add adithya-s-k/FineEnvs`) generujące środowisko z opisu w czterech standardach (OpenEnv, ORS, Verifiers, NeMo Gym). [D]

Blog HF o środowiskach w laboratoriach (wrzesień 2026) [W]: wszyscy duzi gracze zbiegają się na tych samych czterech elementach: zadanie z weryfikatorem, interfejs agenta (coraz częściej cały harness), piaskownica i trener, który nie czeka na najwolniejszą próbę. Liquid AI trenuje LFM2.5 (2,6B) tak samo: osobna piaskownica na każdą próbę. Wniosek dla nas: **trudną częścią jest środowisko i nagroda, nie algorytm**, a my jedno i drugie już mamy.

## 3. Prace o RL dla lokalizacji kodu (nasz przypadek)

| Praca | Model | Przepis | Wynik | Sprzęt |
|---|---|---|---|---|
| LightOn, *Small Agents with Semantic Search* (arXiv 2610.05099) | Qwen3-1.7B i in. (ColGrep-Agent-2B na MiniCPM5-2B) | ważone SFT z przebiegów nauczyciela (Qwen3.5-27B) na 13 452 checkoutach, potem 500 kroków RL, pełne dostrajanie, bez KL i bez std, dynamiczne odrzucanie grup bez sygnału (jak DAPO), 32k kontekstu, ≤2048 tokenów na turę | F1 plików 55,09 → 67,29 (SWE-bench Lite); nagroda F2 (pod kompletność) gorsza: 55,47; F1 + kara za tury: 67,34 i krótsze przebiegi. **Porównanie grep i colgrep w tabeli: zwykły grep też korzysta** | 2× H100 trening + 6× H100 inferencja [D] |
| CodeScout (arXiv 2603.17829) | 1,7B / 4B / 14B | RL, nagroda = suma F1 na poziomie pliku, modułu i funkcji | 1,7B blisko bazowego 32B na F1 funkcji; GSPO najlepsze dla plików, Dr. GRPO dla modułów i funkcji | 8× H100 [D] |
| A²Agent (arXiv 2608.29831) | 4B | GRPO bez zamkniętego nauczyciela, przypisanie zasługi do akcji (zwykłe GRPO daje każdej turze tę samą przewagę) | +1,58 F1 na SWE-bench Verified, +8,55 na SWE-bench Pro; 4B bije 8× większe | 4× RTX Pro 6000; przebiegi + trening ~3 dni na iterację [D] |

Co z tego bierzemy [S]:

- **Nagroda**: F1 plików plus nasza miara linii, kara za tury powyżej progu i kara za zły format. Wszystko to już liczy `harness/scoring.py` i pętla (D-020, D-035). Nagroda w treningu i metryka w ewaluacji to ten sam kod, co jest ważną gwarancją.
- **Nie uczyć pod kompletność (F2)**: u LightOn pogorszyło F1.
- **Kara za tury działa**: skraca przebiegi bez straty jakości. To bezpośrednio nasz cel czasowy (D-020).
- **Najpierw SFT, potem RL**: wszystkie trzy prace mają jakiś „zimny start”.

## 4. Darmowe dane do SFT

Otwarte zbiory przebiegów agentów naprawiających błędy (sprawdzone przez API Hub, 2026-12-10) [P]:

| Zbiór | Licencja | Rozmiar | Uwagi |
|---|---|---|---|
| `nvidia/Open-SWE-Traces` | CC BY 4.0 | 207 489 przebiegów (SWE-agent, OpenHands; MiniMax-M2.5 i Qwen3.5-122B) | aktualizowany 2026-12-08 |
| `nebius/SWE-rebench-openhands-trajectories` | CC BY 4.0 | 10–100 tys. | Qwen3-Coder-480B + OpenHands |
| `nebius/SWE-agent-trajectories` | CC BY 4.0 | 10–100 tys. | |
| `SWE-bench/SWE-smith-trajectories` | MIT | 1–10 tys. | |

Pomysł [S]: wyciąć z każdego przebiegu część do pierwszej edycji pliku (to jest lokalizacja), przemapować polecenia `grep`/`find`/`cat`/`sed -n` na nasze narzędzia `grep`/`glob`/`read`, a jako odpowiedź `finish` wziąć pliki i zakresy z końcowej łatki. Filtry:

- **D-005**: wyrzucić repozytoria i zadania z SWE-bench Verified (dev i test). Dane tych zbiorów często pochodzą z tych samych repozytoriów, więc bez filtra dostaniemy przeciek;
- zostawić tylko przebiegi, których łatka przeszła testy;
- opcjonalnie przeliczyć je naszym scoringiem i odrzucić długie (>4 tury po przemapowaniu).

To obchodzi koszt nauczyciela z D-010 (płacenia za API). Zostaje sprawdzić licencje modeli, które wygenerowały przebiegi, i warunek atrybucji CC BY.

## 5. Sprzęt i koszty bez budżetu

| Opcja | Co da się zrobić | Koszt |
|---|---|---|
| CPU (ten kontener, Mac) | `AnnaGrepEnv`, testy, kilka kroków GRPO na Qwen3-0.6B jako test dymny; generowanie danych przez llama.cpp | 0 |
| M2 Pro, MLX | LoRA SFT 1–2B tak. GRPO istnieje (`mlx-lm-lora`, `mlxrl`, `mlx-tune`), ale stary pomiar `mlx-lm-lora` to ~0,02 it/s dla Qwen3-0.6B [W], więc wieloturowe RL jest niepraktyczne | 0 |
| Colab / Kaggle, darmowe T4 (16 GB) | LoRA SFT i krótkie GRPO z LoRA dla 0,6–1,7B; Unsloth deklaruje GRPO Qwen3-4B na darmowym T4 (jednoturowe, matematyka) [W]. Limity sesji i tygodniowe do sprawdzenia | 0 |
| HF Jobs | T4 small 0,40 USD/h, L4 0,80 USD/h, A10G small 1,00 USD/h, rozliczanie za minutę [W, sprawdzić na stronie cennika] | płatne, ale małe kwoty |
| Przepis LightOn w skali 1:1 | 8× H100 | poza zasięgiem |

Szacunek [S, do zmierzenia]: LoRA GRPO na 1,7B na jednym GPU klasy L4 lub A10G, z grupami po 8 i krótkimi przebiegami (4 tury, ≤1024 tokenów na turę), to raczej dziesiątki godzin GPU na 100–300 kroków, czyli rząd 10–50 USD. Ten szacunek może się mylić kilkukrotnie w obie strony, dlatego pierwszy krok to płatny pilot za kilka dolarów, który zmierzy czas jednego kroku.

### 5a. Gdzie najtaniej (sprawdzone 2026-12-10)

| Dostawca | Co dostajemy | Cena | Pewność |
|---|---|---|---|
| **Modal, plan Starter** | **30 USD darmowych kredytów co miesiąc** (bez przenoszenia); płatność za sekundę: T4 0,54 USD/h, L4 0,74 USD/h, A10 0,99 USD/h, A100 80 GB 2,69 USD/h, H100 4,29 USD/h; wolumeny do 1 TiB w cenie | 0 USD + karta w systemie | [P] strona cennika Modal |
| **HF Jobs** | T4 0,40 USD/h, L4 0,80 USD/h, A10G 1,00 USD/h, A100 2,50 USD/h, H200 5,00 USD/h; rozliczanie za minutę; Job działa przy dodatnim saldzie kredytów | pay-as-you-go | [P] `hub-docs/jobs-pricing.md` |
| **HF PRO** | 9 USD/mies.; kredyty liczą się do Jobs, ale to tylko około 2 USD/mies. [W]; ZeroGPU ×8 (ZeroGPU służy do demo w Spaces, nie do długiego treningu) | 9 USD/mies. | [P] zakres, [W] kwota |
| **Kaggle** | ~30 h GPU tygodniowo (T4×2), sesja do 12 h | 0 USD | [W] |
| **Colab, wersja darmowa** | T4, bez gwarancji przydziału, do 12 h | 0 USD | [W] |
| **Lightning AI** | „do 80 darmowych godzin GPU” (źródła się różnią) | 0 USD | [W] |
| **Vast.ai, RunPod Community** | najtańszy rynek: L4 od ~0,35 USD/h, A100 80 GB od ~1,1 USD/h, ale różna niezawodność hostów | pay-as-you-go | [W] agregatory cen |
| **Cloudflare Workers AI** | **nie trenuje**: tylko serwuje gotowe adaptery LoRA (beta, rank ≤ 8) | — | [W] + blog Cloudflare |

Wnioski [S]:
- **Modal Starter to najlepsza darmowa opcja**: 30 USD miesięcznie to ~40 h L4 albo ~55 h T4. Pilot GRPO (kilka godzin L4) i prawdopodobnie cały pierwszy trening z LoRA zmieszczą się w jednym albo dwóch miesiącach darmowych kredytów.
- **L4 lub A10G zamiast T4**: T4 nie obsługuje bf16, a trening Qwen3/Qwen3.5 w fp16 bywa niestabilny. L4 (24 GB, bf16) to najlepszy stosunek ceny do pamięci.
- **HF PRO nie opłaca się dla obliczeń**: 9 USD daje około 2 USD kredytu. Lepiej płacić HF Jobs za faktyczne użycie albo użyć darmowych kredytów Modal.
- **Kaggle jako darmowe uzupełnienie** do SFT i ewaluacji w transformers. Pod GRPO z vLLM T4 jest słabszy.
- **Cloudflare odpada** w tym zastosowaniu. Model i tak uruchamiamy lokalnie w llama.cpp.

## 6. Ryzyka specyficzne dla nas

1. **Trening w transformers, inferencja w llama.cpp Q4.** Zyski z RL mogą się częściowo zgubić przy kwantyzacji do Q4. Oceniamy zawsze po konwersji do GGUF w naszym harnessie, nigdy w transformers. [S]
2. **Zgodność formatu wywołań narzędzi** między szablonem treningowym TRL a szablonem z GGUF (por. D-038: Qwen3 potrafi pisać wywołanie jako tekst). Trening może to naprawić albo utrwalić. [S]
3. **LoRA zamiast pełnego dostrajania**: prace używają pełnego dostrajania. LoRA w RL zwykle działa, ale może dać mniej. [S]
4. **Dysk**: środowisko potrzebuje checkoutów tysięcy repozytoriów. U LightOn było to 13 452 checkoutów. Na darmowym Colabie dysk jest ograniczony, więc trzeba mieć mały, stały zestaw repozytoriów. [S]
5. **Zmienność API TRL**: przypiąć wersję i testować `environment_factory` w CI na małym modelu. [P]
6. **Licencje**: model bazowy (Apache-2.0 dla Qwen3, Qwen3.5, MiniCPM5), dane (CC BY 4.0 wymaga atrybucji), modele, które wygenerowały przebiegi (D-010). [S]

## 6a. Notatki z wystąpienia HF na PyTorch Day Japan 2026 (zdjęcia slajdów od właściciela)

Liczby ze slajdów zgadzają się z README FineEnvs tam, gdzie się pokrywają (RetroEnv 0,12 → 0,34, DesignWorld 4,1 → 41,7). [D]

- **„An environment = tasks + a verifier”**: zadanie (prompt, stan świata), polityka (model działa narzędziami przez wiele tur), weryfikator, nagroda, aktualizacja wag. Teza slajdu: trudno jest zdobyć zróżnicowane zadania z prawdziwych danych i weryfikatory, którym można ufać. U nas oba elementy już są: zadania z prawdziwych łatek i scoring z D-025 i D-031. Brakuje tylko zadań z repozytoriów treningowych (D-005).
- **„Train agents inside the harness they'll run in”**: proxy OpenEnv nagrywa dokładne tokeny i logprob z niezmienionego harnessu (Claude Code, Codex, OpenCode, Mini-SWE-Agent), a TRL GRPO uczy na tych tokenach. Dla nas: model ma działać w **naszej** pętli, więc trening ma iść w tej samej pętli, z tym samym formatem narzędzi i tym samym krokiem odpowiedzi (D-038). Najprościej przez `environment_factory`; proxy nie jest nam potrzebne.
- **„All six, before and after”**:
  - GeoGuesser 0,48 → 0,64 (+33%);
  - SmolDataEnvs 42% → 55% pass@1 w 4 harnessach (+29%);
  - Multilingual 57% → 64% (+12%);
  - Simulation 0,20 → 0,89 (bez RL, naiwny plan wobec najlepszego modelu);
  - RetroEnv 0,12 → 0,34 (+186%);
  - DesignWorld 4,1 → 41,7 (baza → SFT → RL).

  Typowy zysk z RL na trudnym, wąskim zadaniu to +10–35% względnie. Duże mnożniki są tam, gdzie punkt wyjścia był bliski zera. U LightOn było podobnie: F1 plików 55 → 67, czyli +22%.
- **RetroEnv na tle modeli frontier**: Qwen3.8-27B po treningu wyraźnie poprawia się wobec bazy, ale zostaje za najlepszymi modelami zamkniętymi. Wniosek dla nas: celem jest przebicie rg, modelu bez treningu i ColGrep-Agent-2B, a nie dużego agenta.
- **LoRA GRPO („small & efficient”)**: dla dużego modelu synchronizacja wag spada z 1,63 TB do 51 MB na krok. **Dla małego modelu (Qwen3.5-0.8B, Geometry3K, 4× GB300)**: synchronizacja z 2,2 GB do 38 MB, krok z 10,4 s do 8,6 s, LoRA rank 8 na projekcjach attention. Potwierdza, że LoRA GRPO to zalecana ścieżka także dla małych modeli. Czas kroku pochodzi z GB300; na T4 lub L4 będzie wielokrotnie dłuższy. [D]
- **Qwen3.5-0.8B** jako przykład małego modelu w GRPO: nie było go w kandydatach D-023. To naturalna mniejsza kontrola obok MiniCPM5-1B i LFM2.5-1.2B, z oficjalnym wsparciem narzędzi w TRL. [S]

## 7. Proponowany plan (do decyzji, nie zmiana `DECISIONS.md`)

1. **`AnnaGrepEnv` dla TRL** [0 USD]: `reset(instance_id, repo, commit)` robi checkout i zwraca `user_prompt`, metody `grep`/`glob`/`read`/`finish` delegują do `RepoTools`, a `get_reward()` liczy nasz scoring plus karę za tury. Test na CPU: 2–3 kroki GRPO na Qwen3-0.6B na kilku zadaniach z repozytoriów treningowych.
2. **Gold dla repozytoriów treningowych** [0 USD]: nasz program do gold na zbiorze innym niż Verified (D-005, D-027 już wymaga parametryzacji zbioru).
3. **Darmowe SFT** [0 USD]: konwersja otwartych przebiegów (sekcja 4), LoRA SFT na M2 Pro w MLX albo na darmowym T4.
4. **Pilot GRPO** [kilka USD]: LoRA, 1 GPU (L4 lub A10G na HF Jobs albo darmowy T4), 20 kroków; mierzymy czas kroku i sens nagrody. Dopiero na tej podstawie budżet pełnego przebiegu.
5. **Ocena zawsze w llama.cpp Q4 na dev-select** w porównaniu z modelem bez treningu i z ColGrep-Agent-2B (D-022).

Punkty 1–3 nie wymagają pieniędzy i nie zależą od wyniku konkursu D-023, poza wyborem modelu. Qwen3 i Qwen3.5 mają oficjalne wsparcie narzędzi w TRL.

## Źródła

TRL i HF:
- [TRL: GRPO Trainer](https://huggingface.co/docs/trl/main/grpo_trainer) (źródło: `docs/source/grpo_trainer.md` w `huggingface/trl`, gałąź main, pobrane 2026-12-10)
- [TRL: Asynchronous GRPO Trainer](https://huggingface.co/docs/trl/main/en/async_grpo_trainer)
- [TRL: integracja z OpenEnv](https://huggingface.co/docs/trl/openenv), oraz wersje [v0.25.0](https://huggingface.co/docs/trl/v0.25.0/en/openenv) i [v0.27.1](https://huggingface.co/docs/trl/v0.27.1/en/openenv) (zmiany API)
- [OpenEnv (GitHub)](https://github.com/huggingface/OpenEnv), [dokumentacja OpenEnv](https://huggingface.co/docs/openenv/index), [Wordle z GRPO](https://huggingface.co/docs/openenv/en/tutorials/wordle-grpo)
- [HF blog: OpenEnv dla agentowego RL](https://huggingface.co/blog/openenv-agentic-rl)
- [HF blog: One sandbox per rollout (2026)](https://huggingface.co/blog/sergiopaniego/rl-environments-2026)
- [HF blog: trening agenta OpenCode z TRL i OpenEnv](https://huggingface.co/blog/sergiopaniego/trl-openenv-harness-training)
- [Cennik HF Jobs](https://huggingface.co/docs/hub/jobs-pricing), [przewodnik HF Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs), [HF PRO](https://huggingface.co/pro)
- [Cennik Modal](https://modal.com/pricing), [Modal: darmowe GPU](https://modal.com/resources/best-free-cloud-gpu-tiers), [Spheron: darmowe kredyty 2026](https://www.spheron.network/blog/free-gpu-cloud-credits-2026/), [Thunder Compute: najtańsze GPU](https://www.thundercompute.com/blog/cheapest-cloud-gpu-providers), [porównanie RunPod/Lambda/Vast.ai](https://klymentiev.com/blog/runpod-vs-lambda-vs-vast)
- [Cloudflare: LoRA w Workers AI](https://blog.cloudflare.com/fine-tuned-inference-with-loras)

FineEnvs:
- [FineEnvs (GitHub)](https://github.com/adithya-s-k/FineEnvs), [organizacja na HF](https://huggingface.co/FineEnvs), [RL Explorer](https://huggingface.co/spaces/FineEnvs/RL-Explorer), [SmolDataEnvs](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs)
- [05-multi-harness-rl](https://github.com/adithya-s-k/FineEnvs/tree/main/05-multi-harness-rl), [artykuł multi-harness RL](https://huggingface.co/spaces/FineEnvs/multi-harness-rl)

Prace o lokalizacji kodu:
- [LightOn: Small Agents with Semantic Search (arXiv 2610.05099)](https://arxiv.org/abs/2610.05099)
- [CodeScout (arXiv 2603.17829)](https://arxiv.org/abs/2603.17829)
- [A²Agent (arXiv 2608.29831)](https://arxiv.org/abs/2608.29831)
- [LocAgent (arXiv 2503.09089)](https://arxiv.org/abs/2503.09089)

Dane:
- [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces), [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories), [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), [SWE-bench/SWE-smith-trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories)

Sprzęt (Mac, darmowe GPU):
- [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora), [mlxrl](https://github.com/TarangKhanna/mlxrl), [mlx-tune](https://github.com/ARahim3/mlx-tune)
- [Unsloth: Qwen3](https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune), [Unsloth: VLM RL na darmowym T4](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/vision-reinforcement-learning-vlm-rl)
