# Źródła i licencje danych treningowych

Pliki `sft-*.jsonl` zawierają opisy zgłoszeń i fragmenty kodu z projektów open source oraz przebiegi modelu. Licencja tego repozytorium nie zastępuje licencji źródeł: prawa do cudzych fragmentów należą do ich autorów. Dane przerobiono: dodano wywołania narzędzi i odpowiedzi modelu.

- **Zadania:** [SWE-Gym](https://huggingface.co/datasets/SWE-Gym/SWE-Gym), MIT.
- **Przebiegi w `sft-*.jsonl`:** [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B).

Kod i zgłoszenia pochodzą z projektów (licencje sprawdzone na GitHubie 2026-12-21):

| projekt | licencja |
|---|---|
| [Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI) | Apache-2.0 |
| [bokeh/bokeh](https://github.com/bokeh/bokeh) | BSD-3-Clause |
| [conan-io/conan](https://github.com/conan-io/conan) | MIT |
| [dask/dask](https://github.com/dask/dask) | BSD-3-Clause |
| [facebookresearch/hydra](https://github.com/facebookresearch/hydra) | MIT |
| [getmoto/moto](https://github.com/getmoto/moto) | Apache-2.0 |
| [iterative/dvc](https://github.com/iterative/dvc) | Apache-2.0 |
| [modin-project/modin](https://github.com/modin-project/modin) | Apache-2.0 |
| [pandas-dev/pandas](https://github.com/pandas-dev/pandas) | BSD-3-Clause |
| [pydantic/pydantic](https://github.com/pydantic/pydantic) | MIT |
| [python/mypy](https://github.com/python/mypy) | MIT, części PSF (GitHub nie rozpoznaje jej automatycznie) |

## `eval/tasks/rl_train.jsonl` (D-060)

Zadania z SWE-Gym (MIT), te same projekty co wyżej. Plik zawiera identyfikatory, commity, ścieżki i numery linii, bez treści zgłoszeń i bez kodu. Zgłoszenia trening pobiera z przypiętego zbioru.
