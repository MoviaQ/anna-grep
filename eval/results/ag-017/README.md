# AG-011 i AG-017: zakres funkcji w `grep` i `finish` zapisany jak w Pythonie

MiniCPM5-2B `Q4_K_S` bez treningu, M2 Pro, `temperature=0`, commit `c774a2f` (dopisek `-dirty` w meta: pliki nieśledzone przez gita, kod bez zmian). Bazę i oba warianty zmierzono jednej nocy, po kolei, na tym samym commicie (AG-014 włączone, `--grep-rank` wyłączone). Δ parami, 95% CI z bootstrapu warstwowanego po projekcie.

```text
## answer-python
dev-tune 50
  pliki: 0.701 -> 0.699  Δ -0.002 [-0.006; +0.000]  lepiej 0 gorzej 1
  linie: 0.393 -> 0.380  Δ -0.012 [-0.053; +0.028]  lepiej 3 gorzej 4
  bez: awarie 1, tokeny promptu/zad 18685, czas 11.9 s
  z:   awarie 1, tokeny promptu/zad 18689, czas 12.0 s
heldout 120
  pliki: 0.543 -> 0.543  Δ +0.001 [+0.000; +0.002]  lepiej 1 gorzej 0
  linie: 0.348 -> 0.335  Δ -0.013 [-0.029; +0.000]  lepiej 3 gorzej 8
  bez: awarie 4, tokeny promptu/zad 23535, czas 14.8 s
  z:   awarie 5, tokeny promptu/zad 23540, czas 14.7 s
razem
  pliki: 0.589 -> 0.589  Δ +0.000 [-0.002; +0.002]  lepiej 1 gorzej 1
  linie: 0.361 -> 0.348  Δ -0.013 [-0.029; +0.003]  lepiej 6 gorzej 12
## grep-scope
dev-tune 50
  pliki: 0.701 -> 0.725  Δ +0.023 [+0.007; +0.043]  lepiej 4 gorzej 0
  linie: 0.393 -> 0.413  Δ +0.021 [-0.005; +0.050]  lepiej 9 gorzej 2
  bez: awarie 1, tokeny promptu/zad 18685, czas 11.9 s
  z:   awarie 1, tokeny promptu/zad 19436, czas 13.8 s
heldout 120
  pliki: 0.543 -> 0.582  Δ +0.039 [+0.005; +0.076]  lepiej 16 gorzej 11
  linie: 0.348 -> 0.357  Δ +0.009 [-0.024; +0.040]  lepiej 23 gorzej 18
  bez: awarie 4, tokeny promptu/zad 23535, czas 14.8 s
  z:   awarie 1, tokeny promptu/zad 24805, czas 15.7 s
razem
  pliki: 0.589 -> 0.624  Δ +0.035 [+0.010; +0.061]  lepiej 20 gorzej 11
  linie: 0.361 -> 0.373  Δ +0.013 [-0.012; +0.036]  lepiej 32 gorzej 20
```

**Werdykt AG-011 (`--grep-scope`): zostaje.** F1 plików rośnie pewnie (dolna granica +0,010), F1 linii rośnie, ale CI obejmuje 0. Koszt: około 5% więcej tokenów promptu i 1–2 s na zadanie.

**Werdykt AG-017 (`--answer-format python`): nie wchodzi do AG-015.** F1 plików bez zmian, F1 linii średnio niżej (12 zadań gorzej, 6 lepiej) i jedna awaria więcej. CI obejmuje 0, więc strata nie jest pewna, ale zysku też nie widać. Przełącznik zostaje w kodzie, domyślnie wyłączony.

Nie sprawdzone: warianty razem z `--grep-rank` (to AG-015), inny `seed`, GPU.
