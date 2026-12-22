# AG-013: kolejność trafień `grep` (`--grep-rank`)

MiniCPM5-2B `Q4_K_S` bez treningu, M2 Pro, `temperature=0`, commit `8512f1a`. Baza: przebiegi z D-056 (`../sft-v3-v5/`, starszy commit, nie powtarzana). Δ parami, 95% CI z bootstrapu warstwowanego po projekcie.

```text
dev-tune 50
  pliki: 0.701 -> 0.707  Δ +0.005 [-0.015; +0.024]  lepiej 3 gorzej 1
  linie: 0.397 -> 0.399  Δ +0.002 [-0.013; +0.014]  lepiej 3 gorzej 1
  bez: awarie 1, tokeny promptu/zad 18582, czas 11.3 s, ucięte grep 16
  z:   awarie 2, tokeny promptu/zad 19284, czas 12.5 s, ucięte grep 16
heldout 120
  pliki: 0.544 -> 0.579  Δ +0.036 [+0.001; +0.073]  lepiej 13 gorzej 7
  linie: 0.344 -> 0.369  Δ +0.025 [-0.003; +0.058]  lepiej 13 gorzej 12
  bez: awarie 4, tokeny promptu/zad 23331, czas 14.9 s, ucięte grep 57
  z:   awarie 1, tokeny promptu/zad 23616, czas 14.8 s, ucięte grep 56
razem
  pliki: 0.590 -> 0.617  Δ +0.027 [+0.002; +0.054]
  linie: 0.360 -> 0.378  Δ +0.018 [-0.002; +0.041]
```

**Werdykt:** wariant zostaje (średnie F1 plików i linii razem nie spadają, oba rosną). Zysk plików jest ledwie pewny (dolna granica +0,002) i pochodzi z zadań odłożonych; na `dev-tune` różnicy nie widać. CI dla linii obejmuje 0. Czas nie jest miarodajny: komputer mógł mieć inne obciążenie niż przy bazie.
