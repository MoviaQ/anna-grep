# agent-qwen3-1.7b-q4_k_m-dev-tune.predictions.jsonl

Podział `dev-tune`, 50 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.157 [0.078, 0.375] | 0.157 [0.078, 0.375] | 0.157 [0.078, 0.375] | 0.157 [0.078, 0.375] |
| precyzja plików | 0.170 [0.096, 0.375] | 0.170 [0.096, 0.375] | 0.170 [0.096, 0.375] | 0.170 [0.096, 0.375] |
| kompletność plików | 0.150 [0.068, 0.375] | 0.150 [0.068, 0.375] | 0.150 [0.068, 0.375] | 0.150 [0.068, 0.375] |
| F1 linii | 0.075 [0.027, 0.189] | 0.073 [0.024, 0.188] | 0.072 [0.022, 0.185] | 0.071 [0.018, 0.184] |
| precyzja linii | 0.114 [0.037, 0.311] | 0.111 [0.034, 0.305] | 0.110 [0.033, 0.301] | 0.109 [0.032, 0.299] |
| kompletność linii | 0.074 [0.026, 0.189] | 0.074 [0.026, 0.189] | 0.074 [0.026, 0.189] | 0.074 [0.026, 0.189] |
| ciasność | 0.237 [0.148, 0.471] | 0.221 [0.136, 0.441] | 0.218 [0.133, 0.431] | 0.214 [0.127, 0.422] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 38 z 50
  - astropy__astropy-13977: odpowiedź bez poprawnych pozycji
  - django__django-11211: odpowiedź bez poprawnych pozycji
  - django__django-11299: odpowiedź bez poprawnych pozycji
  - django__django-12754: brak finish w kroku tylko-odpowiedź
  - django__django-12858: odpowiedź bez poprawnych pozycji
  - django__django-13794: odpowiedź bez poprawnych pozycji
  - django__django-13821: brak finish w kroku tylko-odpowiedź
  - django__django-13925: odpowiedź bez poprawnych pozycji
  - django__django-14434: brak finish w kroku tylko-odpowiedź
  - django__django-14534: brak finish w kroku tylko-odpowiedź
  - django__django-14608: odpowiedź bez poprawnych pozycji
  - django__django-15103: odpowiedź bez poprawnych pozycji
  - django__django-15563: odpowiedź bez poprawnych pozycji
  - django__django-15863: odpowiedź bez poprawnych pozycji
  - django__django-15916: odpowiedź bez poprawnych pozycji
  - django__django-16263: odpowiedź bez poprawnych pozycji
  - django__django-16333: brak finish w kroku tylko-odpowiedź
  - django__django-16662: odpowiedź bez poprawnych pozycji
  - django__django-16801: odpowiedź bez poprawnych pozycji
  - django__django-16938: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-14623: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-20826: odpowiedź bez poprawnych pozycji
  - pydata__xarray-4075: błąd modelu: HTTP 500: {"error":{"code":500,"message":"Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] parse error at line 1, column 2: syntax error while parsing object key - unexpected end of input; expected string literal","type":"server_error"}}
  - pydata__xarray-7229: odpowiedź bez poprawnych pozycji
  - pytest-dev__pytest-5262: odpowiedź bez poprawnych pozycji
  - scikit-learn__scikit-learn-12682: odpowiedź bez poprawnych pozycji
  - scikit-learn__scikit-learn-14141: odpowiedź bez poprawnych pozycji
  - scikit-learn__scikit-learn-14983: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-10323: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-10614: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-8265: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-9711: brak finish w kroku tylko-odpowiedź
  - sympy__sympy-15017: brak finish w kroku tylko-odpowiedź
  - sympy__sympy-15875: odpowiedź bez poprawnych pozycji
  - sympy__sympy-16766: odpowiedź bez poprawnych pozycji
  - sympy__sympy-16886: odpowiedź bez poprawnych pozycji
  - sympy__sympy-17630: odpowiedź bez poprawnych pozycji
  - sympy__sympy-21930: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 20
- powtórzone linie (bez progu, D-031): 2
- czas na zadanie: mediana 28.90 s, maks. 189.33 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4.0; 2: 1, 3: 1, 4: 48
- wywołania na turę: mediana 1; 0: 1, 1: 180, 2: 6, 3: 6, 5: 2, 21: 1, 41: 1
- wywołania na zadanie: mediana 4.0, łącznie 282
- naruszenia budżetu: 46 (zadań z naruszeniem: 2 z 50)
- wywołania zakończone błędem narzędzia: 154
- wyniki narzędzi ucięte limitem (D-032): 16 z 282 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 6, 2: 2, 4: 1, nigdy: 41
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 62 z 1083 (5.7%)
- czas modelu na zadanie: mediana 28.89 s; czas narzędzi: mediana 0.00 s
- tokeny promptu na turę: mediana 1291, maks. 9108
- prefill na zadanie: mediana 6.1 s; dekodowanie: mediana 20.9 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 322408 z 385709 (83.6%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 3 | 0.333 | 0.000 |
| django/django | 23 | 0.058 | 0.022 |
| matplotlib/matplotlib | 4 | 0.500 | 0.250 |
| psf/requests | 1 | 1.000 | 0.000 |
| pydata/xarray | 2 | 0.000 | 0.000 |
| pylint-dev/pylint | 1 | 1.000 | 1.000 |
| pytest-dev/pytest | 2 | 0.250 | 0.029 |
| scikit-learn/scikit-learn | 3 | 0.000 | 0.000 |
| sphinx-doc/sphinx | 4 | 0.000 | 0.000 |
| sympy/sympy | 7 | 0.143 | 0.143 |
