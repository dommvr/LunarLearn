# STATUS — stan projektu LunarLearn

> Żywy dokument. **Agent czyta go na początku każdego zadania i aktualizuje na końcu** (AGENTS.md §7).
> Właściciel dopisuje tu decyzje. Szczegółowy plan i prompty: `docs/PLAN.md`.

Ostatnia aktualizacja: 2026-12-14 — F2.9 zakończone, M1 potwierdzony, F3 rozpisana. Następne zadanie to F3.1.

---

## 1. Gdzie jesteśmy

| | |
|---|---|
| Gałąź robocza | `rework`. F1.8 scalone z `rework-F1.8` w `e8eaf85`. |
| Punkt powrotu | tag `pre-rework` = commit `d381ff3`, stan `main` sprzed prac. Od F2.9 `main` zawiera `rework` (D-078). |
| Bieżąca faza | **F3 — pełne `nn`** (F0 zakończona w F0.4, F1 w F1.11 z M0, F2 w F2.9 z M1) |
| Następne zadanie | **F3.1 (T)** — zwalnianie grafu po `backward` i `checkpoint`. Potem F3.1N w Claude Code. |
| Testy | F2.9 na `c132837`. `pytest` — 4618 passed (89 s). `pytest -m gpu` — 3899 passed (239 s). `slow` bez `gpu` i `network` — 60 passed (97 s). `network` — 2 passed. W każdym przebiegu 0 failed, 0 xfailed, 0 skipped. Ruff `lunarlearn` — 70 problemów. |
| Import biblioteki | W F1.9 wszystkie 59 pakietów i podpakietów z listy `test_imports` przechodzi próbę z zablokowanymi zależnościami opcjonalnymi, niezatwierdzonymi i testowymi. |

### Środowisko F0.1

- Conda `lunarlearn`, Python 3.12.16. Zainstalowano `lunarlearn` 0.1.0 przez `pip install -e ".[dev]"`
  i PyTorch 2.15.0+cpu z indeksu CPU. Sprawdzono import tokenizera spoza repozytorium i obliczenie na CPU w PyTorchu.
- Wheel zawiera `lunarlearn/lunar_config.yaml` i moduły z podpakietu `nn/transformer/utils/`.
- `nvidia-smi` wykrył NVIDIA GeForce GTX 1060 6GB, sterownik 560.94 i obsługę CUDA 12.6.
- CuPy 14.2.0 zainstalowano poleceniem `pip install "cupy-cuda12x[ctk]" "cuda-toolkit[nvjitlink]==12.6.2"`.
  `cupy.cuda.runtime.getDeviceCount()` zwróciło `1`. Na koncie właściciela sprawdzono kompilację kernela
  przez NVRTC 12.6 i mnożenie macierzy przez cuBLAS z domyślnym cache. CuPy zgłasza ostrzeżenie o braku `CUDA_PATH`.
- `pip check` potwierdził spójność zainstalowanych zależności.
- `pytest` zebrał 0 testów (kod wyjścia 5). Na tymczasowych testach sprawdzono domyślny filtr i każdą z trzech opcji `-m`.
- `ruff check lunarlearn` (Ruff 0.17.6) zgłosił 183 problemy w istniejącym kodzie, w tym 4 błędy składni dla Pythona 3.10 (K-034).

### Punkt kontrolny F1.11

Stan na `68d34b8`. Kodu ani testów nie zmieniono.

- **M0 osiągnięty.** Wszystkie 59 podpakietów się importuje, operacje i autograd zgadzają się z PyTorchem, strażnik K-004 przechodzi,
  a `use_gpu()` działa po imporcie. Poza M0 zostają znane przypadki brzegowe rdzenia: K-099, K-106, K-109, K-220, K-221 i K-253
  (F3 gr. 0) oraz K-252 (F2.7). Nie blokują F2.

| Przebieg | Wynik | Czas |
|---|---|---|
| `pytest` | 3780 passed, 3872 deselected, 0 failed, 0 xfailed, 0 skipped | 66 s (limit 2 min) |
| `pytest -m gpu` | 3813 passed, 0 skipped (GTX 1060, CuPy 14.2.0) | 85 s |
| `pytest -m "slow and not gpu and not network"` | 59 passed | 85 s |
| `ruff check lunarlearn` | 95 problemów (F0.4: 175): F841 20, B904 19, B905 19, F401 15, B007 11, B006 6, F821 3, B009 2 | |

Testy według obszaru w domyślnym przebiegu: operacje 3255 (A 523, B 1102, C 961, D 669), tensor i autograd 162, backend 85, pretrained 68,
importy 59, strażnik 43, tokenizer 43, AMP 35, helpery 14, reszta 16.

- **Wnioski o procesie.**
  - Przeglądy C cztery razy znalazły testy, które przechodziły na zepsutym kodzie (układ Fortran w K-139, okna 1D i 3D w Z-023, AMP w Z-049
    i Z-051). Każdy taki przypadek kosztował dodatkową parę zadań. Szablon T wymaga teraz kontroli czułości.
  - F1.6, F1.7 i F1.10 były za duże i rosły po przeglądach. F2.7 podzielono z góry na F2.6a i F2.7.
  - Przydział agentów i effortu się sprawdził. Medium wystarczało dla S, docstringów i testów tabelarycznych z gotowego rejestru.
    Dla `Trainer` z AMP ustawiono xhigh.
  - F841 (20) nadal nie poprawiać automatycznie. Przejrzeć przy testach danego modułu.
- **Sonda F2 i F3** (skrypty poza repo) utworzyła i uruchomiła każdą klasę z zakresu F2 i większość warstw, optymalizatorów i regularyzatorów
  z F3. Dała K-260–K-299, z czego 29 dotyczy ścieżki do M1. Z tymczasowymi poprawkami `Trainer` przeucza jedną partię na CPU i GPU
  (strata 0,0066, accuracy 1,0), więc sama architektura jest poprawna.
  - Zgodne z PyTorchem już dziś: `CrossEntropy`, MSE, obie straty binarne dla zgodnych kształtów, kroki `SGD`, `SGDMomentum`, `Adam`
    i `AdamW` bez zaniku wag.
  - Epoka MLP 784 → 256 → 10, partia 128, na danych losowych: 4,1 s na CPU i 11,4 s na GPU. Ok. 5 s zabiera loader (K-278).
- **Nie sprawdzono:** Transformera i modeli z `train/models/` (F3 gr. 10, F7), warstw F3 na GPU oraz wartości liczbowych normalizacji
  i pozostałych optymalizatorów.

### Punkt kontrolny F2.9

Stan na `c132837`. Kodu ani testów nie zmieniono.

- **M1 potwierdzony.** `examples/01_mlp_mnist.py`, 5 epok, partia 128, bez obejść:

| Wariant | Accuracy | Czas epoki po rozgrzewce | F2.8 |
|---|---|---|---|
| CPU | 97,79% | 4,275 s | 4,414 s |
| GPU | 97,90% | 6,757 s | 5,466 s |
| GPU + AMP | 97,89% | 8,382 s | 6,719 s |

| Przebieg | Wynik | Czas |
|---|---|---|
| `pytest` | 4618 passed | 89 s (limit 2 min) |
| `pytest -m gpu` | 3899 passed | 239 s (F1.11: 85 s) |
| `pytest -m "slow and not gpu and not network"` | 60 passed | 97 s |
| `pytest -m network` | 2 passed | 21 s |
| `ruff check lunarlearn` | 70 problemów (F1.11: 95): F841 19, B905 18, F401 13, B007 9, B006 6, F821 3, B904 2 | |

Zebrane testy według obszaru, ze wszystkimi markerami: rdzeń 7283, `train` 216, inicjalizacje 174, aktywacje 174, katalog główny 165, warstwy 148,
optymalizatory 137, AMP 71, dane 61, moduły i kontenery 46, tokenizer 43, straty 25, helpery 15, `utils` 13, `ml` 7, przykłady 1.

- **Wnioski o procesie.**
  - Kontrola czułości działa, ale nie wystarcza. Każdy z sześciu wykonanych przeglądów C znalazł uszkodzenia, których testy nie wykrywały:
    F2.1 8, F2.2 4, F2.3 5, F2.5 2, F2.6a 2, F2.7 5, razem 26. Każdy kończył się dodatkowym zadaniem lub parą zadań. Od F3 przegląd sam dopisuje testy (D-076).
  - Reguła ruff z Z-005 zostaje. B904 spadło z 19 do 2, F401 z 15 do 13, B905 z 19 do 18. Resztę usuną zadania N w swoich plikach.
  - Z-052–Z-062 są przyjęte lub zrealizowane. Otwartych propozycji z F2 nie ma.
  - Osobny pomiar wydajności GPU przed F3 jest zbędny (D-077). Ograniczeniem jest pamięć, a tę naprawia F3.1.
- **Sonda F3** (skrypty poza repo) utworzyła i uruchomiła każdą klasę z zakresu F3 i porównała ją z PyTorchem lub wzorem. Dała K-354–K-417.
  - Najważniejszy jest K-354: graf po `backward` czeka na odśmiecanie. Na GPU pamięć rosła ze 137 do 627 MiB w 6 krokach małej CNN, a trening z partią 128
    zajął ok. 5,8 GB i stanął.
  - Na kopii ze zwalnianiem grafu: CNN z 5 konwolucjami po 32 filtry i partią 128 potrzebuje 385–435 ms na krok (ok. 150–170 s na epokę CIFAR-10) i 3,3 GiB.
    GPT (d = 128, 4 warstwy, T = 128, partia 64, 816 tys. parametrów) potrzebuje 739 ms na krok i 3,1 GiB. M2 i M3 są osiągalne na GTX 1060.
  - Po tymczasowym odsłonięciu z wyrocznią zgadzają się: konwolucje i konwolucje transponowane 1D–3D, BatchNorm, LayerNorm, GroupNorm i InstanceNorm (wartości), komórki
    i sekwencje RNN, LSTM i GRU, ConvLSTM, kernele SDPA, FlashAttentionLike i LocalAttention, MHA z cache, EncoderBlock, Huber, KL, MAE, Cosine, Dice, BCEDice i Focal,
    AdaDelta, AdaGrad, RMSProp i LAMB, 8 schedulerów oraz regularyzatory L1, L2, ElasticNet, Orthogonal, Nuclear i Spectral. Te testy w F3 mają przejść bez nowych napraw.
- **Nie sprawdzono:** 19 optymalizatorów i regularyzatorów na GPU, klas F3 w AMP, dalszych błędów Swin, wzorów `Ranger21` i `AdaNorm` z publikacjami, accuracy CNN dla M2 i jakości
  tekstu dla M3.

**Dawne numery grup F3** („F3 gr. N”) we wpisach sprzed F2.9: gr. 0 → F3.1, F3.2 · gr. 1 → F3.3, F3.4, F3.7 · gr. 2 → F3.5, F3.8 · gr. 3 → F3.9 · gr. 4 → F3.15 · gr. 5 → F3.16 ·
gr. 6 → F3.20–F3.22 · gr. 7 → F3.23, F3.24 · gr. 8 → F3.25, F3.26 · gr. 9 → F3.17, F3.18 · gr. 10 → F3.10–F3.12, F3.19 · gr. 11 → F3.6, F3.13.

### Weryfikacja F2.1

| Grupa | Wynik | Markery |
|---|---|---|
| `test_module.py` | 4 passed, 12 xfailed | K-095, K-260, K-261, K-264, K-300 |
| `test_container.py` | 9 passed, 8 xfailed | K-260, K-261, K-300 |
| `test_base_layer.py` | 4 passed na CPU, 1 passed na GPU, 15 xfailed | K-261–K-264, K-301 |

Pełny szybki przebieg trwał 84 s. `ruff check lunarlearn tests` zgłosił te same 95 problemów co przed F2.1.
`ruff check tests/nn` przeszedł.

Na kopii pakietu poza repozytorium po tymczasowym usunięciu przyczyn `xfail` z zakresu F2.1N przeszło 51 testów CPU
oraz test GPU. W przebiegu CPU pominięto przypadek K-095, który należy do F2.5N. Każde z osobnych uszkodzeń tej kopii
spowodowało porażkę wskazanego testu uruchomionego z `--runxfail`.

| Celowe uszkodzenie | Test, który je wykrył |
|---|---|
| `eval()` pomija dzieci w zwykłych listach | `test_training_mode_reaches_whole_tree[eval]` |
| Wyliczanie parametrów pomija `stage.branches.1.W` | `test_parameters_follow_declaration_order_in_nested_tree[named_parameters]` |
| Dwie warstwy zwracają tę samą wagę dwukrotnie | `test_two_layers_share_one_parameter` |
| `state_dict()` zwraca żywą tablicę wagi | `test_state_snapshot_survives_weight_step_and_gradient_update` |
| `state_dict()` zwraca żywą tablicę gradientu | `test_state_snapshot_survives_weight_step_and_gradient_update` |

### Weryfikacja F2.1N

- Zamknięto K-260–K-264, K-300 i K-301 w `7a20f74`. Z testów zdjęto wyłącznie odpowiadające im
  markery `xfail` (34 przypadki). `BaseLayer` dziedziczy wspólne przejście po drzewie i inspekcję z `Module`.
  Współdzielony parametr zachowuje pierwszą ścieżkę z przejścia przez kwalifikujące się warstwy.
- Próba dwóch użyć wagi potwierdziła sumę gradientów i pojedynczy krok SGD z 2,0 do 1,6. Sprawdzono też
  ścieżki przez krotkę, podmianę elementów w obu kontenerach i wczytanie statystyk do leniwego `BatchNorm`.
- `pytest` trwał 111 s, a `pytest -m gpu` 142 s. Oba przebiegi korzystały z `--basetemp` wewnątrz
  `.pytest_cache`. Testy `Stateful.to`, przełączania backendu i AMP przeszły na CPU i GPU.
- `ruff check lunarlearn tests` zgłasza 76 problemów (przed naprawą 95), w tym 3 B904 (przed naprawą 19).
  Wszystkie zmienione pliki przechodzą Ruff.

### Przegląd F2.1N-C

- Naprawy K-260, K-261, K-262, K-264, K-300 i K-301 są poprawne. K-263 działa dla warstw, które tworzą wagi w `initialize()`.
  Pozostałe przypadki opisują K-304 i K-305. Diff testów w `7a20f74` to wyłącznie usunięte markery `xfail`,
  a oczekiwane nazwy, kolejność i liczby pochodzą z PyTorcha albo z D-061.
- Na kopii `094deeb` `pytest` dał 3831 passed i 1 xfailed, a `pytest -m gpu` 3814 passed. Ruff zgłasza 76 problemów.
- Drzewo spoza testów (dwie ModuleList w liście w BaseLayer w Module, ze wspólną wagą i SharedBlock) ma te same nazwy, kolejność
  i liczbę parametrów co odpowiednik w PyTorchu. Odłożony stan działa też po ręcznym `initialize()`, a drugi forward nie nadpisuje wag.
  Wczytanie stanu między CPU i GPU oraz `to()` działają w obie strony, także dla leniwego modelu.
- Najważniejszy nowy błąd: `summary(input_shape=…)` na leniwym modelu wyłącza uczenie jego wag (K-303).
- Testy wykrywają cztery uszkodzenia z promptu F2.1 i pięć z czternastu własnych. Osiem niewykrytych to luki w testach.
  Przechodzą w całym szybkim zestawie (bez plików `test_ops*`), choć dzisiejszy kod działa w tych miejscach poprawnie (Z-053):

| Uszkodzenie, którego testy nie wykrywają | Miejsce |
|---|---|
| `state_dict()` oddaje żywe tablice inne niż Parameter, np. statystyki `BatchNorm` | `nn/module.py:16` |
| `load_state_dict` wstawia do modelu tablicę ze stanu bez kopii | `nn/module.py:51` |
| Stan odłożony dla leniwej warstwy nie jest kopiowany | `nn/layers/base_layer.py:127` |
| `state_dict()` leniwej warstwy gubi odłożony stan | `nn/layers/base_layer.py:107` |
| `summary(input_shape=…)` zostawia model w trybie `eval` | `nn/module.py:329` |
| `count_parameters` pomija warstwy z `trainable=False` | `nn/module.py:278` |
| `summary` liczy zamrożone wagi jako uczące się | `nn/module.py:333` |
| Przejście po drzewie pomija warstwy w krotce | `nn/module.py:142` |

- Dziewiąta niewykryta zmiana (ochrona zagnieżdżonego `initialize`, `nn/layers/base_layer.py:28`) nie wymaga testu.
  Żadna warstwa w repo nie woła dziś `super().initialize()`.
- Opis commita `7a20f74` podaje przy K-262, K-263, K-264 i K-301 zmianę bez przyczyny i nie wspomina, że `BaseLayer` dziedziczy
  teraz po `Module`. Historii nie zmieniamy, obowiązują wpisy w §6.

### Weryfikacja F2.1a

| Plik | Wynik nowych przypadków | Markery |
|---|---|---|
| `test_module.py` | 6 passed, 5 xfailed | K-306, K-309 |
| `test_container.py` | 2 xfailed | K-307, K-308 |
| `test_base_layer.py` | 4 passed, 2 xfailed | K-303, K-307 |
| `test_parameter.py` | 1 passed, 1 xfailed | K-303 (`requires_grad=True`) |

- Wszystkie przypadki z części A i wczytanie listy liczb przeszły. Po tymczasowych poprawkach na kopii poza repozytorium
  `pytest --runxfail` zaliczył 12 przypadków z części B, w tym oba ustawienia `requires_grad` i listę liczb.
- Cztery zmienione pliki testowe razem dały 76 passed i 11 xfailed, w tym istniejący K-095.
  `ruff check` tych plików przeszedł, a `ruff check lunarlearn tests` zgłasza nadal 76 problemów.
- Osiem mutacji sprawdzono pojedynczo na kopii pakietu poza repozytorium. Przed mutacjami wszystkie dziewięć wybranych
  przypadków przeszło. Każda mutacja spowodowała porażkę wskazanych przypadków.

| Celowe uszkodzenie | Test, który je wykrył |
|---|---|
| `state_dict()` zwraca żywą tablicę | `test_state_snapshot_copies_plain_arrays[module/batchnorm]` |
| `load_state_dict()` zachowuje tablicę ze stanu bez kopii | `test_loading_state_copies_plain_arrays[module/batchnorm]` |
| Leniwa warstwa zachowuje odłożony stan bez kopii | `test_lazy_load_copies_weights_before_first_forward` |
| `state_dict()` pomija stan odłożony | `test_lazy_snapshot_can_be_loaded_into_a_third_layer` |
| `summary()` zostawia model w trybie `eval` | `test_summary_restores_each_modules_training_mode` |
| `count_parameters()` pomija warstwę z `trainable=False` | `test_parameter_counts_include_disabled_layers_and_frozen_weights` |
| `summary()` liczy zamrożone wagi jako uczące się | `test_parameter_counts_include_disabled_layers_and_frozen_weights` |
| Przejście po drzewie pomija dzieci w krotce | `test_tuple_children_have_parameter_paths_and_enter_eval_mode` |

### Weryfikacja F2.1aN

- Zamknięto K-303 i K-306–K-309 w `fe772b2`. Zdjęto markery `xfail` z 10 przypadków. Marker K-095 należy do F2.5N.
- `Parameter.master` przyjmuje `requires_grad` z konstruktora również w `no_grad()` i dla wejścia typu `Tensor`.
  Leniwe wagi utworzone przez `summary()` otrzymują gradient na CPU i GPU. Reprezentacja `BaseLayer` używa tego samego przejścia po
  dzieciach co `Module`. Zagnieżdżone listy i krotki trafiają do inspekcji, parametrów i `train`/`eval`.
- Sprawdzono odrzucanie niezgodnych długości list i krotek parametrów przed zmianą ich wag, także dla pustej sekwencji.
  Zwykłe sekwencje liczb nadal można wczytać z inną długością. Kontrola kluczy, kształtów i stanów kontenerów należy do F4.
- Przebieg `pytest` dał 3852 passed, 1 xfailed, 0 failed i 0 skipped w 87 s. Przebieg `pytest -m gpu` dał
  3814 passed, 0 xfailed, 0 failed i 0 skipped w 303 s. Testy `checkpoint`, `Stateful.to()`,
  `tests/test_runtime_switch.py` i `tests/amp` przeszły w obu przebiegach.
- `ruff check lunarlearn tests` zgłasza 76 dotychczasowych problemów. Wszystkie zmienione pliki Python przechodzą Ruff.

### Weryfikacja F2.2

| Grupa | Wynik | Markery |
|---|---|---|
| Aktywacje CPU | 100 passed, 31 xfailed | K-096, K-113, K-267, K-310 |
| Aktywacje GPU | 3 passed, 1 xfailed | K-267 |
| Inicjalizacje CPU | 39 passed, 63 xfailed | K-060, K-202, K-265, K-266, K-311, K-312 |
| Inicjalizacje GPU | 0 passed, 12 xfailed | K-201 |

- PyTorch jest wyrocznią dla wartości i gradientów całego `ACTIVATIONS` oraz fan_in i fan_out. Gradienty float64
  sprawdzono również różnicami skończonymi. Testy inicjalizacji sprawdzają rozkłady na co najmniej 26 880 wagach.
  Tolerancje średniej i odchylenia to sześć błędów standardowych, z uwzględnieniem czwartego momentu rozkładu.
- `auto` dobiera He dla `relu6` i Xaviera dla obu postaci `None`. Aliasy wybierają rozkład zapisany w nazwie
  przy obu wartościach `uniform=`. Marker K-060 dotyczy wywołania `get_initialization` przez `initialize_weights`.
- Pełny szybki przebieg trwał 71 s. Nowe testy przeszły Ruff, a `ruff check lunarlearn tests` zgłasza 76 dotychczasowych
  problemów. Nie uruchamiano pełnego zestawu GPU, przebieg GPU objął wszystkie 16 przypadków F2.2.
- Po tymczasowych poprawkach na kopii pakietu poza repozytorium wszystkie 249 nowych przypadków przeszło na CPU i GPU
  z `--runxfail`. Każdą mutację sprawdzono osobno po zaliczeniu odpowiadających jej testów na tej kopii.

| Celowe uszkodzenie | Test, który je wykrył |
|---|---|
| Zamiana fan_in i fan_out | `test_fan_in_and_fan_out` (kształty 2D–5D) |
| Pochodna `relu6` w 6 równa 0,5 | `test_relu_gradient_at_boundary[relu6-six-cpu]` |
| `xavier_uniform` losuje z rozkładu normalnego | `test_initialize_weights_alias_selects_named_distribution` (oba ustawienia `uniform`) |
| `softmax` ignoruje podaną oś | `test_activation_matches_torch[softmax-axis0-float64-cpu]` |
| Xavier przez `initialize_weights` ignoruje `gain` | `test_initialize_weights_gain[xavier-cpu]` |

### Weryfikacja F2.2N

- Naprawy w `07f318c`. Wszystkie 249 przypadków F2.2 przeszło, w tym 233 na CPU i 16 na GPU.
  Zdjęto markery `xfail` z 94 przypadków CPU i 13 przypadków GPU. K-095 należy do F2.5N.
- Aktywacje używają stabilnych operacji rdzenia. `linear` zachowuje tożsamość wejścia i ścieżkę gradientu
  przez `checkpoint`. Sprawdzono zerowe pochodne ReLU i ReLU6 na granicach oraz wartości i gradienty na krańcach
  z F2.2 w float32 i float64 względem PyTorcha.
- Inicjalizatory liczą fan z układu D-061. `Dense` przekazuje `(out, in)`. Konwolucje przekazują
  `(G, out, in, *k)`, transponowane `(G, in, out, *k)`, a komórki RNN `(n_in, hs)`.
  Te wywołania należą do F3 gr. 1 i 4 (K-265). Testy potwierdziły ortogonalność także dla szerokich
  macierzy i jąder GPU, rozkłady aliasów, dobór `auto` i skalowanie `gain`.
- Pełny przebieg CPU trwał 82 s, a GPU 104 s. `ruff check lunarlearn tests` nadal zgłasza 76 problemów.
  Wszystkie zmienione pliki Python przechodzą Ruff. W próbie z `np.errstate(invalid="raise")` potwierdzono K-313,
  związany z ostrzeżeniem z gradientu `power` zapisanym wcześniej przy K-111.

### Przegląd F2.2N-C

- Naprawy z `07f318c` są poprawne i nie blokują F2.3. Diff testów to usunięte markery `xfail` z pomocnikami,
  a lista 249 przypadków jest taka sama przed naprawą i po niej. Warstwy i `core/` są bez zmian.
- Wartości i gradienty aktywacji zgadzają się z PyTorchem od −1000 do 1000 oraz dla ±0 i ±inf, w float32 i float64,
  na CPU i GPU. Odchylenie wag różni się od `torch.nn.init` najwyżej o ok. 0,5%.
- Strata startowa 784 → 256 → 10 (He, bez biasu, 20 seedów) to 3,11 ± 0,11, w PyTorchu 3,11. Po zamianie fan 19,4 ± 1,4.
- `linear` nie psuje `checkpoint` ani hooków gradientu. Wynik jest tym samym obiektem co wejście, więc hook aktywacji
  dodany do wyniku trafia też na wejście i działa dopiero na następnej operacji, jak przy `torch.nn.Identity`.
- Nowe błędy: K-314 (hooki na aktywacjach złożonych), K-315 (`gain` typu `np.float64`), K-316 (`leaky_relu` na CPU przy
  włączonym GPU). K-314 i K-316 są starsze niż F2.2N. Do K-265 dopisano przejściowe pogorszenie skali w RNN.
- Testy wykrywają m.in. zamianę fan_in i fan_out, zamianę rozkładu normalnego z jednostajnym i odchylenie większe o 3%.
  Cztery uszkodzenia przechodzą, choć dzisiejszy kod działa w tych miejscach poprawnie (Z-055):

| Uszkodzenie, którego testy nie wykrywają | Miejsce |
|---|---|
| `initialize_weights` ignoruje `uniform=True` | `nn/initializations/initializations.py:224` |
| `Orthogonal` zwraca zawsze macierz jednostkową | `nn/initializations/initializations.py:100` |
| `Orthogonal` bez korekty znaków kolumn | `nn/initializations/initializations.py:110` |
| Domyślny bias 0,01 tylko dla `relu`, bez `leaky_relu` i `elu` | `nn/initializations/initializations.py:234` |

### Weryfikacja F2.2a

| Grupa | Wynik nowych przypadków | Markery |
|---|---|---|
| Rozkłady `initialize_weights`, losowość `Orthogonal`, domyślny bias | 48 passed | — |
| Hook wejścia i tożsamość `linear` | 11 passed, 8 xfailed | K-314 |
| `gain=np.sqrt(2)` przy `DTYPE=float32` | 12 xfailed | K-315 |
| Tensor CPU przy aktywnym GPU | 18 passed, 2 xfailed | K-316 |

- Testy wykorzystują istniejące tabele i `ops_backend`. Dla aktywacji porównują wartości oraz gradienty z PyTorchem.
  Dla obu kształtów `Orthogonal` próba obejmuje po 2000 macierzy. Największe odchylenia średnich elementów od zera
  wyniosły 2,34 i 2,07 błędu standardowego przy progu 6.
- Szybki przebieg trwał 85 s, a pełny przebieg GPU 303 s. Oba zmienione pliki dały razem 326 passed i 22 xfailed na CPU i GPU.
  Ruff zaliczył oba pliki, a `ruff check lunarlearn tests` nadal zgłasza 76 problemów.
  Żaden przypadek z części A nie ujawnił nowego K.
- Po tymczasowych poprawkach K-314–K-316 na kopii poza repozytorium wszystkie 50 przypadków z tych grup
  przeszło na CPU i GPU z `--runxfail`.
- Przed mutacjami wszystkie 74 wybrane przypadki przeszły na kopii pakietu poza repozytorium. Każde uszkodzenie
  sprawdzono na tej kopii osobno.

| Celowe uszkodzenie | Test, który je wykrył |
|---|---|
| `initialize_weights` ignoruje `uniform=True` | `test_initialize_weights_distribution` (3 przypadki) i `test_initialize_weights_auto` (16 przypadków) |
| `Orthogonal` zawsze zwraca macierz jednostkową | `test_orthogonal_depends_on_seed` (macierz wysoka i szeroka) |
| `Orthogonal` pomija korektę znaków kolumn QR | `test_orthogonal_entries_have_zero_mean` (36,59 i 36,56 błędu standardowego) |
| Domyślny bias 0,01 tylko dla `relu` | `test_initialize_weights_repeats_seed_and_uses_backend_dtype` (`leaky_relu` i `elu` w obu typach) |

### Weryfikacja F2.2aN

- Naprawy w `72a0347`. Aktywacje złożone wywołują hook wejścia raz, po zbudowaniu grafu i ustawieniu
  `grad_fn` wyniku. Osobna próba ReLU6 potwierdziła nazwę `relu6` w hooku oraz wartości i gradient po
  przemnożeniu wyniku przez 0,5.
- Skalowanie wag przez `gain=np.sqrt(2)` zachowuje float32. Tensor wejściowy `leaky_relu` na CPU
  przy aktywnym GPU zachowuje urządzenie wyniku i gradientu. Wszystkie 348 przypadków aktywacji i inicjalizacji
  przeszło w przebiegu CPU i GPU z `--runxfail`. Zdjęto markery z 22 przypadków K-314–K-316.
- Osobno przeszło 71 przypadków `tests/amp` oraz 30 przypadków wybranych przez `-k checkpoint` z włączonymi
  testami CPU i GPU. Dodatkowa próba z PyTorchem potwierdziła wartości i gradienty ośmiu wariantów naprawianych
  aktywacji na obu urządzeniach. Hook działał raz w forwardzie `checkpoint` i raz przy rekalkulacji.
- Pełny `pytest` trwał 82 s, a `pytest -m gpu` 236 s. Ruff zaliczył wszystkie zmienione pliki Python.
  `ruff check lunarlearn tests` nadal zgłasza 76 problemów. Ostrzeżenie w gradiencie przybliżonego GELU
  przypisano wcześniej do K-313 (F3 gr. 0).

### Weryfikacja F2.3

| Grupa | Wynik | Markery |
|---|---|---|
| `Dense` i `Sequential` | 50 passed na CPU, 1 passed na GPU, 14 xfailed | K-060, K-199, K-268, K-269, K-317–K-320 |
| `Dropout` | 8 passed, 1 xfailed | K-321 |
| `Flatten` | 5 passed, 3 xfailed | K-322 |
| `Activation` | 4 passed, 1 xfailed | K-323 |
| `ReLU` | 3 passed, 2 xfailed | K-113, K-324 |
| `Identity` | 2 passed | — |

- Wszystkie aktywacje z rejestru porównano z PyTorchem osobno dla `bias=False` i dla jawnie wstawionego `Parameter`
  o kształcie `(1, nodes)`. Drugi wariant sprawdza gradient biasu niezależnie od jego domyślnej alokacji. Przypadek K-199
  z `N = nodes` wykazał błędne wartości przed sprawdzeniem kształtu biasu. Przypadek z `N != nodes` zgłosił błąd rozgłaszania.
- W przebiegu porównawczym `Flatten → Dense → Dense` float32 sprawdzono wynik i gradient wejścia oraz obu macierzy wag.
  Model działa na NumPy i CuPy, a wyrocznia PyTorch działa na CPU. Pełny `pytest` trwał 73 s. Ruff zaliczył nowe pliki
  testowe. Pełny Ruff zgłosił 76 problemów, tyle samo co przed F2.3. GELU zgłosiła ostrzeżenia znane z K-313.
- Na kopii pakietu poza repo po tymczasowym usunięciu przyczyn markerów wszystkie 94 przypadki przeszły z `--runxfail`
  na CPU i GPU. Każde z osobnych uszkodzeń tej kopii spowodowało porażkę wskazanych testów.

| Celowe uszkodzenie | Testy, które je wykryły |
|---|---|
| Bias `(nodes, 1)` | `test_dense_default_bias_is_per_output_feature` przy obu rozmiarach partii, z `auto` i `he` |
| Brak transpozycji W w standardowej `Dense` | `test_dense_activation_matches_torch[no-bias-linear]` |
| Dropout aktywny w `eval()` | `test_dropout_identity_forward_and_backward[eval]`, `test_dense_dropout_follows_training_mode[eval]` |
| Brak mnożnika `1 / keep_prob` | `test_dropout_seeded_mask_scale_and_gradient`, `test_dropout_preserves_mean_in_training`, `test_dense_dropout_follows_training_mode[train]` |

### Weryfikacja F2.3N

- W `f71e81f` zamknięto K-033, K-113, K-199, K-268 i K-317–K-324 oraz część K-060 i K-269 dotyczącą `Dense`.
  Zdjęto odpowiadające markery `xfail` dla 21 przypadków. Testy F2.3 obejmują 94 przypadki na CPU i GPU.
  Potwierdzono, że `lunarlearn.nn.activations.ACTIVATIONS` jest dostępne i wskazane w docstringu.
- W sondach CPU i GPU porównano wartości i gradienty `Dense` z PyTorchem dla wejść 2D–5D w float32 i float64,
  z biasem i w obu układach wag. Sprawdzono wczytanie starego biasu i jego gradientu przed oraz po inicjalizacji.
  Inicjalizacja domyślna używa mapowania nazw aktywacji, a dla własnej funkcji wybiera Xavier, jak dla aktywacji liniowej.
- Porównano też wartości i gradienty `Flatten`, `Activation`, `ReLU` i `Identity` na GPU. Dla `Dropout`
  na GPU sprawdzono typ, maskę, skalowanie i gradient w float32 oraz w float16 z włączonym AMP.
- Wyniki pełnych zestawów podaje tabela na początku §1. `pytest` trwał 99 s, a `pytest -m gpu` 296 s.
  Ruff zaliczył zmienione pliki Python, a pełne
  `ruff check lunarlearn tests` nadal zgłasza 76 problemów. Ostrzeżenia GELU są opisane w K-313.
- Pozostałe prace obejmują K-060 w F3 gr. 1 oraz K-269 w F3 gr. 10. Sonda Dropout z wejściem CPU przy
  aktywnym GPU ujawniła wcześniej istniejący K-325.

### Przegląd F2.3N-C

- Naprawy z `f71e81f` są poprawne i nie blokują F2.4. W diffie testów zniknęły tylko markery `xfail`. Konwolucje, Transformer
  i BERT są bez zmian, a argumenty warstw mają te same nazwy i wartości domyślne.
- `Dense` zgadza się z `torch.nn.Linear` w 384 losowych przypadkach 2D–5D: float32 i float64, CPU i GPU, oba układy wag,
  z biasem i bez. Największa różnica wartości i gradientów to 1,5e-5 w float32 i 2,1e-14 w float64.
- W domyślnej sieci `Dense(16, activation="relu") → Dense(3)` po kilku krokach zmieniają się wszystkie parametry, a strata spada.
  Sprawdzono SGD i Adam na CPU i GPU oraz SGD w `autocast`. `Dropout` w `autocast` zachowuje float16 i skalę `1 / keep_prob`
  na obu urządzeniach.
- Testy wykrywają wszystkie cztery uszkodzenia z promptu F2.3. Na kopii powtórzono pełne przebiegi: `pytest` 4257 passed
  i 1 xfailed, `pytest -m gpu` 3851 passed.
- Nowe wpisy: K-326 (konwersja starego biasu) i K-327 (skalary NumPy w `keep_prob` i `gain`). K-269 uzupełniono o brak biasu
  przy wspólnej wadze, K-325 o zmianę typu poza `autocast` i o `state_dict`. Błędy z K-269 i K-325 są starsze niż F2.3N.
- Jedyny test GPU z F2.3 używa `w_init="he"` i `bias=False`. Domyślną `Dense` oraz warstwę `Dropout` na GPU i w `autocast`
  sprawdzały dotąd tylko sondy poza repo.
- Pięć uszkodzeń przechodzi przez wszystkie testy z `tests/nn/layers`, choć dzisiejszy kod działa w tych miejscach poprawnie (Z-057):

| Uszkodzenie, którego testy nie wykrywają | Miejsce |
|---|---|
| Wagi dla `transpose_weight=True` losowane od razu w układzie `(n_in, nodes)`, czyli ze złym fan_in | `nn/layers/dense.py:110,121` |
| `weight_norm` zawsze po osi 1, także przy `transpose_weight=True` | `nn/layers/dense.py:172` |
| `initialize` nie przekazuje nazwy aktywacji, więc `relu` dostaje Xavier i bias 0 zamiast He i 0,01 | `nn/layers/dense.py:114` |
| Własna aktywacja przekazana do `auto`, w konstruktorze albo w `initialize` | `nn/layers/dense.py:81,114` |
| `output_shape` równe zawsze `(nodes,)`, także dla wejść 3D i większych | `nn/layers/dense.py:130` |

### Weryfikacja F2.3a

| Grupa | Wynik | Markery |
|---|---|---|
| `Dense`: oba układy wag, `auto`, kształty 2D–4D | Wszystkie przypadki przechodzą na CPU | — |
| `Dense` z ReLU i biasem → `Dropout` w `autocast` | 1 passed na GPU, wyjścia float16, parametry i gradienty float32 | — |
| `Dropout`: urządzenie, typ i stan | 4 xfailed na CPU, 1 xfailed na GPU | K-325 |
| `Dense`: starszy bias kolumnowy | 2 xfailed na CPU | K-326 |
| `Dense` i `Dropout`: skalary NumPy | 2 passed (`gain` w `Dense` i `keep_prob` w `Dropout` dla `np.float64`), 7 xfailed na CPU | K-327 |

- Pełny szybki `pytest` trwał 101 s. Ruff zaliczył oba zmienione pliki testowe. `ruff check lunarlearn tests`
  zgłasza 76 dotychczasowych problemów, a ostrzeżenia GELU odpowiadają K-313. Nie znaleziono nowych K ani propozycji Z.
- Na kopii z tymczasowymi poprawkami z promptu F2.3aN oba pliki przeszły z `--runxfail`: 99 przypadków CPU i 3 GPU.

Każde uszkodzenie uruchomiono osobno na kopii pakietu poza repozytorium.

| Celowe uszkodzenie | Testy, które je wykryły |
|---|---|
| Losowanie wag bezpośrednio w układzie `(n_in, nodes)` | `test_dense_transposed_initialization_preserves_weights` dla `he`, `lecun`, `xavier`, `auto` |
| Normalizacja wag zawsze po osi 1 | `test_dense_normalizes_each_output_weight_vector[transposed]` |
| Brak nazwy aktywacji w `initialize_weights` | `test_dense_auto_initializer_matches_activation[relu]` |
| Przekazanie własnej aktywacji do `get_initialization` w konstruktorze | `test_dense_auto_initializer_matches_activation[custom]` |
| Przekazanie własnej aktywacji do `initialize_weights` w `initialize` | `test_dense_auto_initializer_matches_activation[custom]` |
| `output_shape` zawsze `(nodes,)` | `test_dense_records_shapes_after_first_forward[3d]` i `[4d]` |

### Weryfikacja F2.3aN

- Naprawy w `60f2959`. Zdjęto markery `xfail` z 14 przypadków K-325–K-327. K-095 czeka na F2.5N.
- `Dropout` zachowuje urządzenie wejścia i jego typ poza `autocast`. Nowy stan warstwy nie zawiera `keep_prob`, a wczytanie
  starego stanu zachowuje prawdopodobieństwo ustawione w konstruktorze. Ponowny zapis odłożonego starego stanu opisuje K-328.
- `Dense` zgłasza `ValueError` dla starego biasu `(nodes, 1)` przy wczytaniu do zainicjalizowanej warstwy lub przy pierwszym
  forwardzie leniwej warstwy. Obie warstwy przyjmują skalary zmiennoprzecinkowe NumPy i przechowują je jako `float`.
- Pełny `pytest` trwał 112 s, a `pytest -m gpu` 145 s na GTX 1060. Ruff zaliczył wszystkie zmienione pliki Python.
  `ruff check lunarlearn tests` zgłasza te same 76 problemów. Ostrzeżenia GELU odpowiadają K-313.

### Weryfikacja F2.4

| Grupa | Wynik na CPU | Markery |
|---|---|---|
| `CrossEntropy`: domyślna oś, indeksy z tablicy i tensora, NCHW, logity ±1000, walidacja etykiet | 6 passed | — |
| `MeanSquaredError`: zwykłe i rozgłaszane kształty, gradient obu argumentów | 3 passed | — |
| `BinaryCrossEntropy`: prawdopodobieństwa wewnętrzne i graniczne, typy etykiet, cele `(N, 1)` i `(N,)` | 7 passed | — |
| `BinaryCrossEntropyWithLogits`: wartości, gradienty i kształty celów | 4 passed, 1 xfailed | K-287 |
| Cztery straty w `no_grad` | 4 passed | — |

- `CrossEntropy` dodaje domyślne `eps=1e-8` do każdego z `C` przesuniętych składników wykładniczych. Test porównuje z `torch.nn.functional.cross_entropy` powiększoną o średnią z `log1p(C * eps / Z)`, gdzie `Z = sum(exp(logit - max(logits)))`. Gradient wzorca obejmuje tę poprawkę. Dla NCHW użyto `eps=0`.
- Przy `p=0` i `p=1` wzorzec BCE bierze logarytmy `p` i `1-p` po przycięciu obu do `[eps, 1-eps]`. Test obejmuje domyślny i jawny `eps` oraz zerowy gradient na końcach.
- K-287 potwierdzony dla logitów `[-2, 1.5, -0.4]` i etykiet `[0, 1, 1]`: wynik `0,980452` dla wektora zamiast `0,413786` z PyTorcha dla kolumny. Po tymczasowej poprawce K-287 na kopii poza repozytorium wszystkie 25 przypadków przeszło z `--runxfail`.
- Pełny szybki `pytest` trwał 100 s. Ruff zaliczył plik testowy, a `ruff check lunarlearn tests` zgłasza 76 dotychczasowych problemów.
- Zgłoszono K-329 w docstringu MSE. Aktualizacja tego docstringa jest przewidziana w F2.4N. Brak nowych propozycji Z.

Celowe uszkodzenia sprawdzono pojedynczo na kopii z tymczasową poprawką K-287.

| Uszkodzenie | Testy, które je wykryły |
|---|---|
| Suma zamiast średniej w MSE | `test_mean_squared_error_matches_torch_on_both_arguments` dla `matrix` i `broadcast` |
| Normalizacja `CrossEntropy` po ostatniej osi przy `axis=1` | `test_cross_entropy_channel_axis_and_extreme_logits_match_torch` |
| Rozgłoszenie `(N, 1)` i `(N,)` do `(N, N)` w BCE | `test_binary_loss_pairs_one_target_with_each_prediction[bce-vector]` |
| Przywrócenie rozgłaszania `(N, N)` w BCE z logitów | `test_binary_loss_pairs_one_target_with_each_prediction[logits-vector]` |
| Stałe `eps=1e-8` mimo `eps=0` w `CrossEntropy` | `test_cross_entropy_channel_axis_and_extreme_logits_match_torch` |
| Stałe `eps=1e-8` mimo własnego `eps` w BCE | `test_binary_cross_entropy_clips_endpoint_probabilities[custom]` |

### Weryfikacja F2.4N

- Naprawy w `cadad04`. Dla logitów `(N, 1)` i celu `(N,)` BCE z logitów oblicza średnią z N par. Zdjęto marker K-287. K-095 czeka na F2.5N.
- Przykład z docstringa `CrossEntropy` zwrócił 0,126928. Docstringi obu strat binarnych opisują wybór na podstawie wyjścia modelu, a MSE opisuje rozgłaszanie wartości i gradient obu argumentów.
- Testy celowane klas strat i operacji grupy D objęły `focal`, `binary_cross_entropy_dice` i obie operacje BCE. Wynik to 115 passed. Pełny szybki `pytest` trwał 98 s.
- `pytest -m gpu tests/core` na GTX 1060 zakończył się wynikiem 3773 passed w 322 s. W osobnej próbie K-287 na GPU wynik 0,413786 oraz gradienty względem logitów i celów zgodziły się z PyTorchem.
- Ruff zaliczył trzy zmienione pliki Python. `ruff check lunarlearn tests` nadal zgłasza 76 dotychczasowych problemów. Brak nowych K i propozycji Z.

### Weryfikacja F2.5

| Grupa | Wynik | Markery |
|---|---|---|
| Pięć kroków SGD, SGDMomentum, Adam i AdamW bez zaniku, float64 | 7 passed | — |
| Wagi float32 po każdym kroku względem PyTorcha oraz zgodność CPU ↔ GPU | 7 passed na CPU, 7 passed na GPU | `gpu` dla porównania urządzeń |
| Brak gradientu po aktualizacji i pierwszy gradient w trzecim kroku | 1 passed, 2 xfailed | K-288 |
| Automatyczny zanik AdamW, jawny wyłącznik i zanik przed aktualizacją w czterech klasach | 1 passed, 5 xfailed | K-270, K-271 |
| Priorytety `base_lr` i `lr_scale`, niezmienny krok drugiego parametru | 6 passed, 3 xfailed | K-204, K-330 |
| Priorytety i skale zaniku, wyłączenie zaniku i zamrożenie parametru lub warstwy | 5 passed, 8 xfailed | K-095, K-331 |
| Delegowanie kroku do optymalizatora parametru lub warstwy | 7 passed | — |
| `zero_grad` dla obu formatów listy i istniejący test `Module.zero_grad` | 3 xfailed (1 z F2.1) | K-095, K-273 |

- Test tabelaryczny sprawdza wagi macierzy i skalara po każdym z pięciu kroków, zachowanie danych gradientu oraz tożsamość tablicy wag. Wzorzec `SGDMomentum` używa `torch.optim.SGD` z krokiem `lr * (1 - beta)` według Z-032.
- Gdy skala parametru ma domyślne `1.0`, test używa skali warstwy. Gdy obie skale kroku są jawnie różne od domyślnych, test egzekwuje pierwszeństwo parametru z docstringa. Skale zaniku parametru i warstwy są mnożone.
- Na kopii pakietu poza repo z tymczasowymi poprawkami wszystkie 55 przypadków CPU (w tym `Module.zero_grad`) i 7 GPU przeszło z `--runxfail`. Setter z K-095 odsłonił na kopii błędy kolejności zaniku K-271 i zmiany globalnego zaniku K-331. Zapis i odczyt stanu (K-272) należy do F4.
- Szybki `pytest` trwał 82 s. Testy float32 GPU przeszły na GTX 1060. Ruff zaliczył nowy plik testowy, a `ruff check lunarlearn tests` zgłasza 76 dotychczasowych problemów. Brak nowych decyzji, pytań i propozycji zmian planu.

Celowe uszkodzenia sprawdzono pojedynczo, przywracając tymczasowe poprawki przed każdym przebiegiem.

| Uszkodzenie | Testy, które je wykryły |
|---|---|
| Pominięcie korekcji obciążenia obu momentów w `Adam` | `test_optimizer_five_steps_match_torch` dla `adam-default` i `adam-custom` |
| Zanik po aktualizacji wag | `test_adamw_weight_decay_matches_torch[decay-before-update]`, `test_sgd_parameter_weight_decay_matches_torch`, oba przypadki `test_sgd_momentum_and_adam_decay_the_old_weights` |
| Skalowanie kroku w miejscu | Oba przypadki `test_sgd_lr_scale_does_not_change_the_global_rate` |
| Wspólny licznik kroków w Adamie i AdamW | Oba przypadki `test_adaptive_optimizer_counts_steps_for_each_parameter` |
| Mnożenie obu skal kroku bez uwzględnienia priorytetu | `test_sgd_learning_rate_priority[parameter-scale-overrides-layer]` |
| Skalowanie zaniku w miejscu | Oba przypadki `test_adamw_decay_scale_does_not_change_the_optimizer_default` |
| Wyłączony automatyczny zanik AdamW | `test_adamw_weight_decay_matches_torch[automatic]` |
| Pominięcie słowników z metadanymi w `zero_grad` | `test_optimizer_zero_grad_clears_backward_gradients[parameters-with-layer]` |

### Weryfikacja F2.5N

- Naprawy w `c9b0d81`. Zdjęto markery `xfail` z 20 przypadków F2.5 i istniejącego przypadku `Module.zero_grad` z F2.1.
- Settery `Parameter.data` i `Parameter.grad` zapisują do tensora master. Próba na CPU i GPU potwierdziła zachowanie tożsamości tablicy wag przy aktualizacji w miejscu, przycinanie gradientu według normy i wartości przez `GradientProcessor` oraz czyszczenie gradientu przez `Module.zero_grad()`.
- Cztery optymalizatory stosują zanik wag przed aktualizacją. AdamW włącza go przy konstrukcji i respektuje jawny wyłącznik. Efektywny krok i zanik są liczone bez zmiany współdzielonych ustawień. Adam i AdamW korygują momenty według liczby aktualizacji danego parametru. Atrybut `t` liczy wywołania `step()`, zgodnie z kontraktem używanym w teście wznowienia na GPU.
- Dodatkowe 11 przypadków float64 na GPU potwierdziło względem PyTorcha zanik przed aktualizacją w czterech klasach, późny pierwszy gradient w Adamie i AdamW oraz brak przenoszenia skali kroku i zaniku między parametrami.
- Pełny `pytest` trwał 102 s, a pełny `pytest -m gpu` 106 s na GTX 1060. Przebieg GPU użył zapisywalnego tymczasowego katalogu `CUPY_CACHE_DIR`, ponieważ próba zapisu nowego kernela w domyślnym cache zatrzymała pierwszy przebieg w sandboksie.
- Ruff zaliczył wszystkie zmienione pliki Python. `ruff check lunarlearn tests` nadal zgłasza 76 dotychczasowych problemów. Brak nowych K, decyzji, pytań i propozycji zmian planu.

### Przegląd F2.5N-C

- Naprawy z `c9b0d81` są poprawne. W diffie testów zniknęły tylko markery `xfail`. Pozostałe optymalizatory są bez zmian, a listy klas
  w K-271 (18) i K-288 (15) są poprawne. Wyprowadzenie składnika lr²·wd·u i współczynnik 0,639 w opisie commita też się zgadzają.
- Cztery klasy zgadzają się z `torch.optim` przez 50 kroków z losowymi gradientami, zanikiem i parametrami, które czasem nie dostają
  gradientu (5 seedów, CPU i GPU). Największa różnica względna wag to 4,8e-5 w float32 i 3,4e-14 w float64.
- Settery `Parameter` zachowują obiekt `master`, a krok nie podmienia tablicy wag. Waga wspólna dla dwóch warstw `Dense` jest aktualizowana
  raz na krok i po 5 krokach `AdamW` zgadza się z PyTorchem na CPU i GPU.
- `frozen` działa zawsze. `decay_exempt` i pozostałe ustawienia warstwy przepadają, gdy krok wykonuje optymalizator przypisany do warstwy
  lub parametru (K-332). Błąd jest starszy niż F2.5N, ale od D-063 `AdamW` stosuje wtedy niechciany zanik.
- Poprawiono opis K-270. `Adan`, `QHAdamW`, `Ranger21` i `RMSProp` mają własny zanik, więc samo `enable_weight_decay = True`
  zastosowałoby go dwa razy.
- Nowe wpisy: K-332 (delegowanie kroku), K-333 (wolne wagi w `Ranger` i `Ranger21`), K-334 (brak licznika w stanie).
- Testy wykrywają wszystkie cztery uszkodzenia z promptu F2.5. Na kopii powtórzono pełne przebiegi: `pytest` 4363 passed,
  `pytest -m gpu` 3860 passed. Testy GPU w repo nie obejmują zaniku.
- Dwa uszkodzenia przechodzą przez wszystkie testy optymalizatorów, choć dzisiejszy kod działa w tych miejscach poprawnie (Z-058):

| Uszkodzenie, którego testy nie wykrywają | Miejsce |
|---|---|
| Zanik liczony z `self.learning_rate` zamiast z kroku po `base_lr` i `lr_scale` | `nn/optim/optimizers/base_optimizer.py:144` |
| Domyślne `weight_decay=0.1` zamiast 0,01 w `AdamW` | `nn/optim/optimizers/adamw.py:24` |

### Weryfikacja F2.5a

| Grupa | Wynik | K |
|---|---|---|
| Domyślny i jawny zanik `AdamW` względem PyTorcha, float64 i float32 | 4 passed na CPU, 2 passed na GPU | — |
| Zanik `AdamW` przy `base_lr` i `lr_scale` parametru lub warstwy | 4 passed | — |
| Delegowanie do `AdamW` przy pojedynczym ustawieniu warstwy | 40 xfailed | K-332 |
| Delegowanie bez ustawień warstwy, z nadrzędnym `base_lr` i `weight_decay` parametru oraz z zamrożoną warstwą | 24 passed | — |

- Każdy wariant porównuje wagi z `torch.optim` po każdym z pięciu kroków z różnymi gradientami. Dwa nowe wiersze `OPTIMIZER_CASES` przechodzą także przez istniejący test delegowania (2 passed). Test GPU porównuje wagi z PyTorchem i z przebiegiem LunarLearn na CPU.
- Główny optymalizator ma krok 0,07, a delegowany `AdamW` ma krok 0,1. Zamrożenie odpowiada w teście nieruchomym wagom wyroczni przy `lr=0` i tych samych gradientach.
- Testy optymalizatorów na CPU dały 88 passed i 40 xfailed, a na GTX 1060 9 passed. Szybki `pytest` trwał 77 s. Ruff zaliczył plik testowy, a `ruff check lunarlearn tests` zgłosił 76 dotychczasowych problemów. Brak nowych K, decyzji, pytań i propozycji zmian planu.
- K-334 pozostaje do sprawdzenia próbą z promptu F2.5aN. Format zapisu stanu należy do K-272 w F4.

Kontrola czułości na kopii poza repo. Po tymczasowym przekazaniu parametru wraz z warstwą we wszystkich czterech klasach `pytest --runxfail` dla pliku testowego dał 128 passed na CPU.

| Uszkodzenie | Testy, które je wykryły |
|---|---|
| `self.learning_rate` zamiast efektywnego `lr` w `_apply_weight_decay` | `test_adamw_weight_decay_uses_effective_learning_rate` — 4 porażki |
| Domyślne `weight_decay=0.1` w `AdamW` | `test_optimizer_five_steps_match_torch` i `test_optimizer_float32_matches_torch_and_cpu` dla `adamw-default` na CPU — 2 porażki |
| Domyślne `weight_decay=0.02` albo `0` w `AdamW` | `test_optimizer_five_steps_match_torch[adamw-default]` — 1 porażka na każdą zmianę. Float32 mieści się przy tych zmianach w istniejącej tolerancji. |
| Przywrócenie `step([param])` osobno w `SGD`, `SGDMomentum`, `Adam` i `AdamW` | `test_optimizer_preserves_layer_settings_when_delegating` — 10 porażek w każdej zmienionej klasie, po jednej dla każdej kombinacji ustawienia warstwy i właściciela delegowanego optymalizatora |

### Weryfikacja F2.5aN

- `SGD`, `SGDMomentum`, `Adam` i `AdamW` przekazują warstwę przy delegowaniu kroku. Wszystkie 40 przypadków K-332 przechodzi po zdjęciu markerów `xfail`. Testy optymalizatorów dały 128 passed na CPU i 9 passed na GPU.
- Próba poza repo potwierdziła na CPU i GPU, że po usunięciu `step` ze stanu `Adam` lub `AdamW` po 10 aktualizacjach następne wywołanie `step()` zgłasza `KeyError('step')` przed zmianą wag i momentów (K-334). W tej samej próbie delegowany `AdamW` zachował wagę 2,0 przy zerowym gradiencie i `decay_exempt=True` dla obu miejsc przypisania optymalizatora i wszystkich czterech klas delegujących.
- Pełne przebiegi trwały 77 s na CPU i 268 s na GTX 1060. Oba użyły `--basetemp` w `.pytest_cache`, a przebieg GPU użył nowego cache CuPy. Zmienione pliki Python przechodzą Ruff. `ruff check lunarlearn tests` zgłasza 76 dotychczasowych problemów.
- Brak nowych K, decyzji, pytań i propozycji zmian planu.

### Weryfikacja F2.6

| Grupa | passed | xfailed | Przyczyny |
|---|---:|---:|---|
| DataLoader CPU | 16 | 19 | K-274, K-277, K-335–K-337 |
| DataLoader GPU | 1 | 5 | K-223, K-274, K-278 |
| MNIST CPU offline | 11 | 4 | K-275, K-276 |
| MNIST GPU offline | 0 | 3 | K-276 |
| MNIST network | 0 | 1 | K-275, błąd przed połączeniem |

- Testy porównują partie z PyTorch, statystyki z NumPy, a MNIST z ręcznie zapisanymi plikami IDX. Na GPU domyślne tensory mają właściwe urządzenie i wartości, ale tracą typy. Licznik wywołań `get()` na widokach permutacji CuPy wykazał 11 transferów skalarnych dla 11 próbek.
- Na kopii poza repo po tymczasowym usunięciu przyczyn xfaili przeszło 59/59 testów offline (CPU i GPU). W F2.6N sprawdzić rzeczywiste pobranie 60 000 i 10 000 próbek. Wbrew opisowi w PLAN.md wersje pomocników z MD5 w `data/datasets/utils.py:57–86` są wewnątrz napisu. Aktywne definicje w liniach 42 i 89 obsługują tylko `timeout` spośród tych dwóch opcji.
- Kontrola czułości na tej samej kopii, po jednej zmianie naraz. Przesunięcie y o jeden indeks wykryły `test_batches_match_torch` i `test_shuffle_epochs`. Pominięcie krótkiej partii wykrył `test_batches_match_torch` dla N=1 i 11. Rzutowanie etykiet na float32 wykryły `test_tensor_dtype[labels]` i `test_cross_entropy_batch`. Pominięcie kontroli MD5 wykrył `test_reject_bad_md5`, a dzielenie przez 256 zamiast 255 wykrył `test_mnist_arrays` dla wszystkich trzech podzbiorów.
- Brak nowych decyzji i pytań. Propozycja Z-059 dotyczy F6.

### Weryfikacja F2.6N (`f0b1fa9`)

- Przeszło 59 testów offline F2.6 oraz test sieciowy MNIST (60 000 próbek treningowych i 10 000 testowych). Dodatkowa próba z błędną sumą pierwszego źródła potwierdziła zachowanie starego pliku do chwili sprawdzenia drugiego źródła oraz przekazanie timeout.
- Jedna epoka samego DataLoadera (60 000 × 784 float32 na hoście, etykiety int64, bs 128, 469 partii, shuffle i to_tensor włączone). Przed (`cafa4c1`) i po (`f0b1fa9`) na CPU 0,230 s → 0,162 s, na GPU GTX 1060 4,610 s → 0,391 s (ok. 11,8×). Wspólny proces, zapisywalny `CUPY_CACHE_DIR`, rozgrzewka jedną partią, seed 42, synchronizacja GPU po obu stronach pomiaru. Wszystkie 60 000 indeksów identyczne przed i po na każdym urządzeniu. Test GPU potwierdził jeden transfer permutacji.
- W testach usunięto wyłącznie xfaile. W zmienionych plikach pozostały trzy wcześniejsze F841 w `data/datasets/datasets.py`. Bez nowych K, pytań i propozycji. Wspólne testy innych loaderów pozostają w F6 (Z-059).

### Weryfikacja F2.6a

| Grupa | passed CPU | passed GPU | xfailed CPU | K |
|---|---:|---:|---:|---|
| GradientProcessor | 19 | 1 | 19 | K-258, K-280, K-289, K-338 |
| SchedulerManager | 1 | 0 | 5 | K-279, K-339 |
| accuracy | 7 | 0 | 5 | K-281 |
| bar | 1 | 0 | 3 | K-290 |
| History | 1 | 2 | 1 | K-340 |

- Testy D-064 porównują rzeczywiste backward z PyTorchem (strata dzielona przez liczbę zebranych partii). W testach samych transformacji ustawiono `accum_step = 1`, żeby brak `accumulate()` nie zasłaniał kolejnych błędów. Dla szumu przyjęto t = liczba wcześniejszych zaakceptowanych kroków, począwszy od 0. Przy „skip” procesor pozostawia gradienty bez zmian, ich wyzerowanie w pętli należy do F2.7. K-289 obejmuje też centralizację, która przed kontrolą NaN niszczy cały wiersz.
- Na kopii poza repo po tymczasowym usunięciu przyczyn błędów wszystkie 65 przypadków CPU i GPU przeszło z `--runxfail`. Kontrola czułości na tej kopii, każda zmiana osobno:
  - dzielenie przez skonfigurowane 3 zamiast faktycznych 2 → `test_accumulation_matches_mean_loss[3-2]`;
  - clipping przed kontrolą NaN/inf → `test_invalid_before_clipping` (skip dla ±inf oraz zero dla NaN i ±inf);
  - dzielenie przez B zamiast liczby etykiet → `test_accuracy` (maps i perfect_maps, tablice i tensory).
- Bez zmian biblioteki i testów Trainer. Brak nowych decyzji, pytań i propozycji zmian planu. F2.6aN obejmuje wszystkie nowe xfaile.

### Weryfikacja F2.6aN

- `a837b84` zamyka 9 problemów. W testach usunięto tylko oznaczenia xfail dla 33 przypadków. Pełne wyniki w §1. GPU z zapisywalnym tymczasowym `CUPY_CACHE_DIR`.
- Dodatkowa próba z 101 przyjętymi i 101 odrzuconymi grupami po trzy partie potwierdziła zachowanie sum po „skip” i wypis `[GradStats]` wyłącznie w krokach 50 i 100. Sprawdzono też `accuracy` z etykietami one-hot na drugim urządzeniu w obu kierunkach CPU ↔ GPU.
- Trainer zgłasza każdy backward i przetwarza także niepełną grupę na końcu epoki. Licznik kroków procesora oznacza akceptacje przez `process`. Odskalowanie i obsługa odrzucenia w pętli pozostają w F2.7N (K-245, K-282). Bez nowych decyzji, pytań i propozycji zmian planu.

### Przegląd F2.6aN-C

- Naprawy z `a837b84` są zgodne z D-064. W diffie testów zniknęły tylko markery `xfail` i dwie stałe, które je przechowywały.
- Akumulacja 1–3 partii z centralizacją i trzema rodzajami clippingu zgadza się z PyTorchem. W 900 losowych próbach float64 na CPU
  największa różnica to 1,3e-15. Dwie próby float32 na GPU z niepełną grupą (2 z 3 partii) dały różnicę do 6e-8.
- „zero” i „skip” dają poprawny wynik dla NaN, inf i −inf w różnych parametrach, we wszystkich układach i dla 1–3 partii. Licznik wraca do 0.
- Scheduler wspólnej warstwy jest rejestrowany raz, także po dwukrotnym `auto_register_all()`.
- `Trainer` zmienił się tylko o nowe API i niepełną grupę z D-064. Pięć partii z akumulacją 3 i `clip_norm` daje dwa kroki zgodne
  z PyTorchem (różnica wag 3e-10). Próba kończy się potem na K-257. K-245 pozostaje otwarty.
- Wyjaśnienie akumulacji w opisie `a837b84` jest poprawne. Przypadek inf · 0 = NaN, którego opis nie podaje, dopisano w K-289.
- Nowe wpisy: K-341–K-345. K-341 to regresja z `a837b84`. K-342 i K-345 istniały wcześniej.
- Testy wykrywają wszystkie trzy uszkodzenia z promptu F2.6a. `pytest` powtórzono w całości: 4549 passed. Z testów GPU powtórzono tylko
  te z `tests/train` i `tests/utils`: 3 passed.
- Dwa uszkodzenia przechodzą przez wszystkie testy komponentów, choć dzisiejszy kod działa w tych miejscach poprawnie (Z-060):

| Uszkodzenie, którego testy nie wykrywają | Miejsce |
|---|---|
| Przy „skip” i kilku partiach średnie trafiają do `p.grad` przed kontrolą NaN/inf, więc odrzucone gradienty się zmieniają | `train/gradient_processor/gradient_processor.py:164–171` |
| Wypis `[GradStats]` w każdym kroku zamiast co 50 | `train/gradient_processor/gradient_processor.py:115` |

### Weryfikacja F2.6b

- Etap T (`646f4e5`). Bez markerów w obu plikach na CPU 52 passed i 14 failed z K-341–K-345. Po oznaczeniu pełny zestaw szybki dał 4551 passed, 0 failed i 14 xfailed.
- Kontrola czułości na kopii poza repo. Z kompletem tymczasowych poprawek 66 passed na CPU. Każde z siedmiu uszkodzeń osobno dało porażkę.

| Zmiana | Testy, które ją wykryły | Porażki |
|---|---|---:|
| Zapis średnich przed kontrolą NaN/inf | `test_skip_preserves_accumulated_sums` | 1 |
| Wypis w każdym kroku | `test_grad_stats_frequency` | 1 |
| Cofnięcie K-341 | `test_scalar_gradient` | 4 |
| Cofnięcie K-342 | `test_live_options`, `test_invalid_live_policy_preserves_group` | 5 |
| Cofnięcie K-343 | `test_accuracy_rejects_column_indices` | 2 |
| Cofnięcie K-344 | `test_process_without_accumulate` | 1 |
| Cofnięcie K-345 | `test_warn_preserves_norm_stats` | 2 |

Etap N. Naprawiono K-341–K-345 w procesorze i `accuracy`. W testach usunięto wyłącznie markery `xfail`.
Pełne zestawy CPU i GPU dały odpowiednio 4565 i 3878 passed, 0 failed i 0 xfailed. GPU wymagało osobnego `--basetemp` z powodu braku dostępu do `pytest-of-tiron`. Ruff nadal zgłasza 70 problemów poza zakresem.
Bez zmian w `Trainer`. K-245 i K-257 pozostają otwarte. Brak nowych K, Q i Z.

### Weryfikacja F2.7

- 45 nowych przypadków `Trainer` i 4 dla D-062. Pięć istniejących testów korzysta z aktywnego `autocast` bez zmiany oczekiwań.
  W czterech plikach łącznie bez markerów 60 passed i 45 failed. Na kopii pakietu poza repo z tymczasowymi poprawkami 105 passed
  (CPU, GPU i slow). W repo tylko testy i STATUS. Pełny szybki zestaw trwał 88 s. Dwa testy GPU slow są też w wyniku GPU w §1.
- Przywracano osobno każdy błąd na poprawionej kopii. Porównanie identyfikatorów testów i powodów wszystkich 45 ścisłych
  `xfail` potwierdziło komplet blokad. Sam K-257 blokuje 38 przypadków, K-245 pięć, K-252 sześć, K-282 pięć,
  K-283 trzy, K-284, K-285 i K-346 po jednym. Po odrzuceniu kroku przy S = 16 i wyłączonym następnie AMP strata 3 dała 48.
- Wyrocznia CPU porównuje każdy gradient przekazany SGD lub Adamowi i końcowe wagi po dwóch epokach po siedem partii.
  W historii obowiązuje średnia z partii treningowych, w walidacji średnia po próbkach. Pętla AMP porównuje gradienty,
  wagi i skale z `torch.amp.GradScaler("cpu")` z interwałem wzrostu 2. Wszystkie trzy warianty przeuczenia na kopii
  osiągnęły stratę poniżej 0,05 i accuracy 1,0. Bez nowych decyzji, pytań i propozycji zmian planu.

Kontrola czułości na tej samej kopii, każda zmiana osobno.

| Zmiana | Testy, które ją wykryły | Porażki |
|---|---|---:|
| `process` z clippingiem przed odskalowaniem | `test_amp_step_order_and_growth`, `test_amp_rejection_and_final_cleanup` | 4 |
| Brak `update_scale()` po kroku | `test_amp_step_order_and_growth`, `test_amp_rejection_and_final_cleanup`, `test_overfit_one_batch[gpu-amp]` | 5 |
| Brak `update_scale()` po odrzuceniu | `test_last_rejection_ends_loss_scaling`, `test_amp_rejection_and_final_cleanup` | 3 |
| Brak zerowania gradientów po odrzuceniu | `test_nan_discards_group_and_restarts`, `test_last_rejection_ends_loss_scaling`, `test_amp_rejection_and_final_cleanup` | 5 |
| Pominięta niepełna grupa | `test_two_epochs`, `test_unsized_loader`, `test_amp_step_order_and_growth`, `test_amp_rejection_and_final_cleanup` | 16 |
| Średnia strat partii bez wag | `test_evaluate_weights_by_sample` | 1 |
| Pozostawienie trybu `eval` | `test_evaluate_restores_mode`, `test_dropout_after_validation` | 3 |

### Weryfikacja F2.7N (`04e39dc`)

- Zamknięto osiem K. W testach usunięto tylko markery `xfail` dla 45 przypadków F2.7. Szybki zestaw trwał 102 s,
  GPU 139 s z zapisywalnym `CUPY_CACHE_DIR`, a `slow tests/train` 24 s. Dwa testy GPU slow wchodzą też do wyniku GPU.
- Pełne i niepełne grupy przechodzą przez ten sam krok. Testy z PyTorchem potwierdziły gradienty i wagi dla SGD i Adama,
  także przy akumulacji i clippingu. Loader bez długości z pięcioma partiami i akumulacją 2 daje trzy kroki na epokę.
  Trening zapisuje średnie z partii, walidacja waży wyniki liczbą próbek i przywraca tryb każdego modułu.
- Przy skali 16 i gradiencie 3 clipping po odskalowaniu daje ok. 2. Przebieg skali zgadza się z `torch.amp.GradScaler`.
  Po odrzuceniu ostatniej grupy z inf skala spada do 8, gradienty są wyzerowane i wyłączenie AMP pozostawia stratę 3 bez zmian.
  Poza aktywnym `autocast` kopia wagi zachowuje typ mastera. Gradient 1e-8 przy `train_amp=False` dociera do wagi.
- `Dense(relu) → Dense` po 60 epokach na jednej partii osiąga stratę < 0,05 i accuracy 1,0 na CPU oraz na GPU z AMP i bez AMP.
  Dodatkowa próba z przerwanym iteratorem ujawniła K-347 (Z-061). K-286 pozostaje w F4. Bez nowych decyzji i pytań.

### Przegląd F2.7N-C

- Naprawy z `04e39dc` są zgodne z D-058, D-062 i D-064. W diffie testów zniknęły tylko markery `xfail`. Pięć dostosowanych testów ma
  te same oczekiwane wartości i przechodzi przed naprawą i po niej.
- Własna pętla z `torch.amp.GradScaler` i losowe konfiguracje: akumulacja 1–4, różna liczba partii, clipping, NaN/inf, dwa kolejne
  `train()`, loader bez długości. W float32 528 konfiguracji na CPU i 60 na GPU bez rozbieżności (różnica wag do 1,9e-6).
  W float16 348 i 70, z jedną rozbieżnością, tą samą na obu urządzeniach. Powoduje ją ReLU (K-350), po poprawce na kopii znika.
  Nie liczono konfiguracji wychodzących poza `min_scale` i `max_scale`, bo `GradScaler` nie ma tych limitów.
- Wszystkie siedem uszkodzeń z promptu F2.7 daje porażki. Brak `update_scale()` po odrzuceniu wykrywają trzy przypadki.
- `to_compute()`: wyniki LRFinder, GAN i LogisticRegression z AMP i bez mixed precision są bitowo identyczne jak na `11c01ad`. Przy samej
  fladze, bez `autocast`, są równe pełnej precyzji. W GAN obejście K-231, w LRFinder K-352.
- Dropout działa po walidacji, także po takiej, która zgłosiła wyjątek. Callbacki, regularyzator i deep supervision bez zmian.
  K-286 otwarty. Matematyka w opisach commitów jest poprawna.
- Na kopii powtórzono pełne zestawy: 4603 passed na CPU i 3888 na GPU. Ruff — 70 dotychczasowych problemów.
- Nowe wpisy: K-348–K-353 i szerszy K-347. K-348 i K-349 powstały w `04e39dc`, pozostałe istniały wcześniej.
- Pięć uszkodzeń przechodzi przez testy `Trainer`, choć w czterech z tych miejsc kod działa dziś poprawnie (Z-061 → F2.8a):

| Uszkodzenie, którego testy nie wykrywają | Miejsce |
|---|---|
| Strata w historii pomnożona przez skalę AMP | `train/trainer.py:183` |
| `evaluate` przywraca jeden tryb całemu modelowi i gubi podmoduł w trybie `eval` | `train/trainer.py:271–273` |
| Brak `model.train()` na początku `train()` | `train/trainer.py:142` |
| Brak wywołań `scheduler_manager.step` dla epok albo partii | `train/trainer.py:159,165` |
| Brak `finally` w `_optimizer_step` (tu także błąd, K-348) | `train/trainer.py:107–110` |

- Próba przed F2.8 (skrypt i dane poza repo, kod z `284cfaf`): MLP z promptu F2.8 po 5 epokach osiąga accuracy na zbiorze testowym
  0,977 na CPU, 0,979 na GPU i 0,978 na GPU z AMP, bez obejść. To nie zastępuje pomiaru w F2.8, M1 pozostaje otwarty.

### Weryfikacja F2.8a — Trainer

- Etap T, `tests/train/test_trainer.py -m "not slow"` na CPU i GPU — 52 passed, 16 xfailed. Spośród 26 nowych przypadków 10 przeszło od razu. K-347 obejmuje 10 xfail, K-348 cztery (w tym krok niepełnej grupy), K-349 dwa.
- Etap N, testy z `c222580` po zdjęciu markerów. Wspólne czyszczenie usuwa sumę gradientów i licznik, aby po ponowieniu gradient 2 z jednej partii nie został podzielony przez 2. Próba GPU z `KeyboardInterrupt` przed odskalowaniem zachowała skalę 16 i `good_steps=1`, a `loss_scaled` wróciło do False. Sprawdzono docstringi `Parameter` i `Trainer.train` (K-353). Poziom L3 bez zmian. Bez nowych K, Q i Z.
- Na kopii poza repo wszystkie 26 przeszło z próbną naprawą. Testy historii AMP, mieszanych trybów, powrotu do treningu i indeksów schedulerów wykryły odpowiednio skalowanie zapisanej straty, wspólny tryb po walidacji, brak `model.train()` oraz osobno brak kroku epoki i partii (po jednej porażce).
- `test_interrupted_epoch` wykrył usunięcie obsługi wyjątków (14 porażek), zawężenie do `Exception` (4) i pominięcie `reset()` (10). Bez wyjątku dla pustej epoki zawiodły oba testy K-349.

### Weryfikacja F2.8 — MLP na MNIST

`python examples/01_mlp_mnist.py` z opcjami z tabeli. Każdy przebieg obejmował 5 epok na 60 000 obrazów, seed 42, partie po 128, Adam z lr 0,001. Po treningu `Trainer.evaluate` ocenił 10 000 obrazów testowych. Czas to średnia z epok 2–5 z historii `Trainer`, bez oceny na zbiorze testowym.

| Opcje | Accuracy na zbiorze testowym | CrossEntropy na zbiorze testowym | Średni czas epoki |
|---|---:|---:|---:|
| `--device cpu` | 97,79% | 0,074667 | 4,414 s |
| `--device gpu` | 97,90% | 0,072182 | 5,466 s |
| `--device gpu --amp` | 97,89% | 0,072576 | 6,719 s |

- Sprzęt użyty do pomiarów to Intel Core i5-4460 3,20 GHz i NVIDIA GeForce GTX 1060 6 GB. Przy tak małej sieci GPU może być wolniejsze od CPU. W obu pomiarach GPU epoka trwała dłużej niż na CPU.
- Przy AMP skala straty wzrosła z początkowych 1024 do 65 536 już w pierwszej epoce. Historia pokazuje 65 536 na końcu każdej z pięciu epok. Próba `--device cpu --amp` zakończyła się błędem argumentów (kod 2).
- `pytest -m "slow and network" tests/examples/test_mlp_mnist.py` — 1 passed. Test uruchamia skrypt na CPU na jedną epokę i wymaga ≥ 90% na zbiorze testowym. Bez nowych K, decyzji, pytań i propozycji zmian planu.

### Kamienie milowe

| ID | Kryterium | Status |
|---|---|---|
| M0 | Wszystkie podpakiety się importują; rdzeń (ops + autograd) zgodny z PyTorchem; przełączanie CPU/GPU działa | ✓ 2026-12-13 (F1.11, `68d34b8`) |
| M1 | MLP na MNIST ≥ 97% test accuracy, na CPU i GPU, przez `Trainer` | ✓ 2026-12-14 (F2.8), potwierdzony w F2.9 |
| M2 | Mała CNN na CIFAR-10 ≥ 70% test accuracy (GPU) | ✗ |
| M3 | Mały GPT na poziomie znaków generuje sensowny tekst (np. Tiny Shakespeare) | ✗ |
| M4 | Wszystkie estymatory `ml` zgodne ze scikit-learn | ✗ |
| M5 | Portfolio-ready: README, przykłady, benchmarki, `rework` zmergowany do `main` | ✗ |

---

## 2. Poziomy ukończenia

| Poziom | Znaczenie |
|---|---|
| — | nic nie zweryfikowano |
| L0 | moduł się importuje |
| L1 | forward / podstawowe wywołanie działa, kształty poprawne (test) |
| L2 | wyniki (forward **i** backward) zgodne z wyrocznią: PyTorch / sklearn / gradient numeryczny / wzór |
| L3 | trenuje: przeucza mały batch lub zbiega na prostym zadaniu (test `slow`) |
| L4 | L2/L3 potwierdzone także na GPU (CuPy), zgodność CPU↔GPU |
| L5 | udokumentowany (docstringi + przykład) |

Status modułu: **Rdzeń** (musi działać, cel L4) · **Zostaje** · **Zamrożony** (nie ruszać do odwołania) · **Usunąć**.

---

## 3. Moduły

| Obszar | Ścieżka | Status | Cel | Teraz | Uwagi / problemy |
|---|---|---|---|---|---|
| Backend CPU/GPU, config | `core/backend/` | Rdzeń | L4 | L4 | Pomocniki, konteksty, CLI, stan generatorów i wycofanie zmian po błędach sprawdzone na CPU/GPU. Po `use_gpu()` predykcja, gradient i krok SGD w float32 zgadzają się z CPU. Wynik CPU potwierdzony w PyTorchu. Strażnik K-004 przechodzi. |
| Tensor, Parameter, autograd | `core/tensor/tensor.py`, `parameter.py`, `utils.py` | Rdzeń | L4 | L4 | Gradienty, hooki, kopie, maski i promocja typów sprawdzone na CPU. Transfery z gradientem i `checkpoint` zgodne z PyTorchem, także na CuPy. Sprawdzono wczytywanie danych i gradientów między urządzeniami oraz narzędzia konwolucji i interpolacji grupy C. F1.7dN potwierdza zwalnianie wyników pośrednich w `checkpoint` (K-195). Sprawdzono rzeczywisty brak pamięci w puli CuPy i ponowienia po `MemoryError` (K-194). Otwarte K-354, K-106 i K-253 (F3.1), K-099, K-109, K-220 i K-221 (F3.2) oraz K-015 (F3.26). F2.7N potwierdziło D-062 (K-252). |
| Operacje (114 funkcji) | `core/tensor/ops.py` | Rdzeń | L4 | L4 | Grupy A–D przechodzą przypadki z rejestru na CPU i GPU, w tym hooki, krańce sigmoidu i zakres etykiet. Grupa C obejmuje ścieżki awaryjnego przetwarzania kolumn z F1.7c, a grupa A granice `clip` z F1.7e. Grupa B przechodzi przypadki brzegowe `logsumexp`, powtórzonych zapisów `scatter` i gradientów `concatenate(axis=None)`. Testy A–D działają po przełączeniu w jednym procesie. 469 przypadków float32 sprawdza urządzenie wyników i gradientów przy przeciwnym ustawieniu backendu. K-109, K-313 i K-350 pozostają otwarte (F3.2). |
| Mixed precision | `amp/` | Rdzeń | L4 | L4 | D-058 wdrożona. Redukcje i straty zachowują typ mastera. Potwierdzono gradienty na CPU i GPU, na CPU również wspólną skalę dwóch modeli względem `torch.amp.GradScaler`. F1.10b pokrywa akumulację, przerwanie iteracji, zwalnianie modeli oraz stan skalera. F2.7N potwierdziło integrację z `Trainer`, w tym odskalowanie przed clippingiem i aktualizację skali po odrzuceniu kroku. |
| Module, kontenery, Stateful | `nn/*.py`, `nn/layers/base_layer.py`, `core/stateful.py` | Rdzeń | L4 | L2 | Zgodność forwardu i gradientów `Sequential` z PyTorchem. F2.1N potwierdziło przejście po drzewie, unikatowe parametry, inspekcję, niezależne kopie stanu i wczytanie leniwych wag przed pierwszym forwardem. Sprawdzono wczytanie stanu CPU ↔ GPU i zachowanie cykli oraz współdzielenia przez `Stateful.to`. F2.1a pokrywa kopie zwykłych tablic, ponowny zapis stanu odłożonego, tryby po `summary`, liczniki i krotki. F2.1aN potwierdza gradienty po `summary`, inspekcję dzieci warstw, `SharedBlock` dla zwykłego `Module`, przejście po zagnieżdżonych sekwencjach i walidację ich długości przy wczytywaniu stanu. F2.5N potwierdziło czyszczenie gradientu przez `Module.zero_grad` (K-095). Otwarte K-304 (F3, F7), K-302 i K-305 (F4). |
| Aktywacje, inicjalizacje | `nn/activations/`, `nn/initializations/` | Rdzeń | L4 | L4 | F2.2N potwierdziło wartości i gradienty aktywacji oraz rozkłady i ortogonalność wag na CPU i w przypadkach GPU z F2.2. F2.2a sprawdza flagę `uniform`, losowość `Orthogonal` i domyślny bias. F2.2aN potwierdziło pojedyncze wywołanie hooków na wyniku końcowym, zachowanie float32 przy skalowaniu wag i działanie `leaky_relu` na CPU przy aktywnym GPU. Integracja z warstwami konwolucyjnymi i RNN pozostaje w K-060 i K-265. K-313 dotyczy gradientu `power` w rdzeniu. |
| Warstwy | `nn/layers/` | Rdzeń | L4 | L4 (podstawowe), L0 (pozostałe) | F2.3N potwierdziło na CPU i GPU wartości oraz gradienty `Dense`, `Dropout`, `Flatten`, `Activation`, `ReLU` i `Identity` w przypadkach opisanych w §1. `Dense` z `tanh`, `he` i bez biasu przechodzi wznowienie treningu z Adamem i krok SGD po zmianie urządzenia. Przegląd F2.3N-C potwierdził te wyniki. F2.3a potwierdziło inicjalizację `auto`, skalę i normalizację przy transpozycji wag, metadane kształtu oraz `Dense` i `Dropout` na GPU w `autocast`. F2.3aN zamknęło K-325–K-327. Nadmiarowy klucz odłożonego stanu opisuje K-328. Pozostałe warstwy czekają na F3.3–F3.9, F3.15 i F3.26. Większość dziś nie powstaje lub nie przechodzi forwardu, a wartości po odsłonięciu opisuje „Punkt kontrolny F2.9”. Notatka z F1.11, że `AveragePool2D` działa, dotyczyła tylko kształtu. Wynik jest błędny (K-357). `conv2d.py` i `conv2d_transpose.py` usunięto zgodnie z D-006. `spectralnorm.py` → dokończyć jako wrapper (D-007). |
| Funkcje strat | `nn/loss/` | Rdzeń | L4 | L2 (podstawowe), L0 (pozostałe) | F2.4–F2.4N potwierdziły wartości i gradienty `CrossEntropy`, `MeanSquaredError` i obu strat binarnych na CPU, w tym dla predykcji `(N, 1)` i celów `(N,)` w obu stratach binarnych. Zaktualizowano docstringi czterech klas. `YOLOLoss` zależy od `train/models/detection/utils.py` (F7). Pozostałe: K-231 i K-373 (F3.16). |
| Optymalizatory (23) | `nn/optim/optimizers/` | Rdzeń | L4 | L4 (podstawowe), L0 (pozostałe) | F2.5–F2.5N potwierdziły pięć kroków `SGD`, `SGDMomentum`, `Adam` i `AdamW` względem PyTorcha na CPU i GPU, priorytet ustawień, kolejność zaniku oraz korekcję momentów po opóźnionym gradiencie. `Adam` przechodzi też test kontynuacji treningu po przeniesieniu stanu na GPU. Przegląd F2.5N-C potwierdził te wyniki przez 50 losowych kroków. F2.5a potwierdziło zanik `AdamW` na CPU i GPU oraz zanik po zmianie efektywnego kroku na CPU. F2.5aN potwierdziło zachowanie ustawień warstwy przy delegowaniu w czterech podstawowych klasach (K-332) i zgłaszanie braku licznika w stanie `Adam` i `AdamW` (K-334). K-270, K-271, K-288 i reszta K-332 oraz K-222, K-297, K-333 i K-374–K-383 należą do F3.20–F3.22. Zapis i odczyt stanu to K-272 (F4). |
| Schedulery (22), LR finder | `nn/optim/schedulers/`, `lr_finder/` | Zostaje | L2 | L0 | K-226, K-254, K-352, K-384–K-394 (F3.23, F3.24). |
| Regularyzatory | `nn/regularizers/` | Zostaje | L2 | L0 | jacobian, hessian_trace (i inne wymagające pochodnych 2. rzędu — do ustalenia w F3) **zamrożone** (D-008, K-014). K-298, K-395–K-397 (F3.25), K-398 (F4). |
| Reparametryzacje wag | `nn/normalization/` | Zostaje | L2 | L0 | K-015, K-097, K-399, K-400 (F3.26) |
| ResBlocki, Inception, DeepSupervision | `nn/resblocks/`, `nn/inception/`, `nn/deepsupervision/` | Zostaje | L3 | L0 | K-304, K-351, K-401 (F3.17), K-402, K-403 (F3.18) |
| Transformer, attention | `nn/transformer/` | Zostaje | L3 | L0 | F1.7N dodało `ops.elu` używane w linear attention. Otwarte K-035, K-205, K-232, K-269 i K-404–K-416 (F3.10, F3.11, F3.19) oraz brak `__init__.py` w `transformer/utils/`. |
| GAN | `nn/gans/` | Zostaje | L3 | L0 | `sample_noise` używa aktualnego typu wag przy włączonym i wyłączonym AMP (L1 dla tego pomocnika). K-255 dotyczy kar gradientowych, K-256 zwracanych strat, K-231 konstruktora `GANLoss`. |
| Trainer | `train/trainer.py` | Rdzeń | L3 | L3 | F2.7N potwierdziło zgodność z PyTorchem, historię, akumulację, obsługę NaN/inf i walidację. Model przeucza jedną partię na CPU i na GPU z AMP i bez AMP. F2.8 potwierdziło zbieżność na pełnym MNIST we wszystkich trzech wariantach (M1). F2.8a potwierdziło ponowienie po przerwaniu na CPU i GPU z AMP oraz odrzucanie pustych epok. Otwarte K-286 (callbacki, F4) oraz K-384–K-386 (schedulery krokowe i metryka, F3.24). |
| Callbacki, metryki, grad processor, scheduler manager, freeze manager | `train/callbacks/`, `metrics/`, `gradient_processor/`, `scheduler_manager/`, `freezemanager/`, `utils/` | Zostaje | L2 | L2 częściowo | F2.6b rozszerza testy GradientProcessor i accuracy (K-341–K-345). F2.6aN potwierdza GradientProcessor, rejestrację i wywołania SchedulerManager na atrapach oraz accuracy. Pozostałe L0, K-023 i K-286 (F4). |
| Finetuning (LoRA, adaptery…) | `train/finetuning/` | Zostaje | L3 | L0 | |
| Zoo: vision | `train/models/vision/` | Zostaje | L1 (ResNet: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. Otwarte K-035, K-060, K-233. |
| Zoo: nlp | `train/models/nlp/` | Zostaje | L1 (GPT-2 mały: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. Otwarte K-232, K-269 (BERT) i K-417. |
| Zoo: segmentation | `train/models/segmentation/` | Zostaje | L1 (U-Net: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. |
| Zoo: detection | `train/models/detection/` | Zostaje | L1 | L0 | `FasterRCNN` i publiczne komponenty eksportowane od F1.1 (D-015) |
| Zoo: diffusion, hybrid | `train/models/diffusion/`, `hybrid/` | Zostaje | L1 (DDPM toy: L3) | L0 | |
| Skrypty treningowe | `examples/train_yolo.py`, `examples/train_clip.py`, `examples/train_dino.py` | Zostaje | — | — | Przeniesione zgodnie z D-011. K-026 otwarte. |
| DataLoader, splity, collate | `data/dataloader/` | Rdzeń | L3 | L2 częściowo | F2.6N potwierdziło partie, typy, shuffle, normalizację, drop_last i domyślny collate. Splity i pozostałe collate L0 (F6, K-059). |
| Pobieranie zbiorów | `data/datasets/` | Zostaje | L2 | L2 częściowo | MNIST z lokalnych IDX i z sieci, cache MD5, shuffle oraz as_dataset na CPU i GPU. Pozostałe zbiory L0 (F6, Z-059). |
| Augmentacje | `data/augmentation/` | Zostaje | L2 | L0 | Konwersja listy do tablicy obrazu używa typu backendu (L1 dla pomocnika). K-059. |
| Generatory syntetyczne | `data/synthetic/` | Zostaje | L2 | L0 | K-030 (`train_test_split_interactions.py`), K-225, K-227–K-229 |
| Klasyczne ML | `ml/` (10 podpakietów) | Zostaje | L2 | L0 | `Normalizer` zgodny ze scikit-learn dla `l1`, `l2` i `max`. Akumulacja wierszy z powtórzonymi indeksami sprawdzona na CPU i GPU. K-224. |
| Tokenizery | `tokenizer/` | Zostaje | L2 | L2 | Scalenia BPE i prawdopodobieństwa Unigram potwierdzone obliczeniami ręcznymi. Sprawdzono segmentację, zapis i odczyt oraz oba silniki regex. Otwarte K-046. |
| Logi, serializacja, pasek postępu | `utils/` | Zostaje | L2 | L2 częściowo | F2.6aN potwierdza History (CSV i JSON na CPU i GPU) oraz bar dla znanej i nieznanej długości. Serializacja konfiguracji L1, otwarte K-234. |
| Kwantyzacja | `quantization/` | **Zamrożony** | — | L0 | D-009, K-021, K-198 |

---

## 4. Dziennik decyzji właściciela

| ID | Data | Decyzja |
|---|---|---|
| D-001 | 2026-12-09 | Cel: edukacja + portfolio. Biblioteka ma realnie działać (wytrenować użyteczny model), ale nie konkuruje z PyTorchem. Czytelność > wydajność. Później powstanie strona edukacyjna oparta na tym kodzie. |
| D-002 | 2026-12-09 | Przełączanie CPU/GPU **musi działać w runtime**: użytkownik importuje bibliotekę, woła `use_gpu()`, tworzy model → model liczy na GPU. Właściciel ma kartę NVIDIA. (Naprawa: K-004, zadanie F1.8.) |
| D-003 | 2026-12-09 | Wyrocznie w testach: PyTorch (CPU) i scikit-learn — **tylko jako zależności testowe**. |
| D-004 | 2026-12-09 | Agenci: Codex i Claude Code zamiennie. Źródło instrukcji: `AGENTS.md`; `CLAUDE.md` go importuje. |
| D-005 | 2026-12-09 | `core/engine/` — usunąć. Funkcje bez odpowiednika (`serialize_value`, `deserialize_value`, `load_from_config`, `object_from_config`) przenieść do `lunarlearn/utils/serialization.py`. Mapa odpowiedników niżej (§4.1). |
| D-006 | 2026-12-09 | Konwolucje: dwa osobne pliki — `nn/layers/conv_nd.py` (Conv1D/2D/3D) i `nn/layers/conv_transpose_nd.py` (Conv1D/2D/3DTranspose). **Oba już istnieją** i obsługują `groups` i `dilation`. Usunąć samodzielne `conv2d.py` i `conv2d_transpose.py` (nic ich nie importuje; jedyne użycia brakujących op-ów `im2col_grouped` itd. — K-013 — znikną razem z nimi). |
| D-007 | 2026-12-09 | SpectralNorm (zmienione po Q-1): **trzy role, bez duplikacji logiki.** (1) `nn/normalization/spectralnorm.py` — reparametryzacja `Parameter` (iteracja potęgowa, σ) — jedyne miejsce z tą matematyką. (2) `nn/layers/spectralnorm.py` — **zostaje i zostanie dokończona jako warstwa-wrapper** (punkt z TODO): `SpectralNorm(Dense(64))` normalizuje wagi opakowanej warstwy, korzystając z (1); musi wywoływać opakowaną warstwę raz (obecnie woła ją 2×). Zadanie w F3 (grupa 8), zależne od K-015. (3) `nn/regularizers/spectralnorm.py` — kara λ·σ(W) dodawana do straty; inne pojęcie, nie duplikat — zostaje. |
| D-008 | 2026-12-09 | Pochodne drugiego rzędu — na sam koniec (F8). Do tego czasu regularyzatory, które ich wymagają, są zamrożone. |
| D-009 | 2026-12-09 | `quantization/` zamrożone. |
| D-010 | 2026-12-09 | `pretrained=True` w modelach → czytelny błąd (`NotImplementedError` z komunikatem, że wag nie ma). Decyzja o usunięciu argumentu — później. |
| D-011 | 2026-12-09 | Skrypty treningowe (`train_yolo.py`, `train_clip.py`, `train_dino.py`) → katalog `examples/`. |
| D-012 | 2026-12-09 | Praca na gałęzi `rework`; `main` nietknięty do czasu świadomego merge'a; tag `pre-rework` jako punkt powrotu. |
| D-013 | 2026-12-09 | Domyślnie `mixed_precision: false` (yaml i `backend.py`) — mixed precision jest opt-in. Wdrożono i sprawdzono w F1.2 (K-007). |
| D-014 | 2026-12-09 | `core/backend/context.py` — **naprawić i eksportować** (z `lunarlearn.core`). Zachować istniejące klasy i nazwy (`gpu_scope`, `mixed_precision`, `precision_scope`, `precision_and_device`); naprawić: brak efektu (K-004), niepełne przywracanie stanu (`DTYPE`/`C_DTYPE`), ponowne ustawianie seeda / drukowanie / rozgrzewka GPU przy każdym wejściu w blok, `precision_scope` zmieniające nieużywane `GLOBAL_DTYPE`, K-027. Uproszczenia (np. usunięcie `precision_and_device` jako złożenia dwóch innych) — tylko jako propozycja w planie F1.8. Zadanie: F1.8. |
| D-015 | 2026-12-09 | Nieeksportowane modele **eksportować**: `FasterRCNN` (+ komponenty publiczne z `faster_rcnn.py`), `GoogLeNet`, `Swin`/`SwinTiny`/`SwinSmall`/`SwinBase`. Wdrożono w F1.1 (`d8ff62e`). `data/synthetic/train_test_split_interactions.py` — nierozstrzygnięte, wróci w F6. |
| D-016 | 2026-12-09 | **Spójność ze stylem istniejącego kodu.** Naprawy i nowy kod mają wyglądać jak reszta projektu: naprawiać w miejscu, rozbudowywać istniejący szkielet (klasy bazowe, nazewnictwo, wzorce plików), a nie pisać od nowa. Zmiana stylu/struktury jest dozwolona tylko, gdy upraszcza kod, poprawia logikę lub wydajność — z uzasadnieniem. Szczegóły: AGENTS.md §6. |
| D-017 | 2026-12-09 | **Komentarze i teksty dla użytkownika po angielsku**: docstringi (widoczne w `help()` / IDE), komentarze w kodzie ułatwiające przeglądanie, komunikaty błędów, ostrzeżenia i `print`. Dokumenty planistyczne w `docs/` (STATUS, PLAN) zostają po polsku. Szczegóły: AGENTS.md §6. |
| D-018 | 2026-12-10 | **Podział pracy między agentami i przekazywanie planów.** Claude Code (Opus 5.5): planowanie zadań [PLAN] (etap P), punkty kontrolne R, diagnozy D, przeglądy C pracy Codexa. Codex (GPT 6.2 sol): zadania S, T, N, F i realizacja planów (etap E). Każde zadanie i gotowy prompt w PLAN.md ma podanego agenta i effort (medium / high / xhigh); domyślnie high, xhigh dla rdzenia, backendu/GPU, trudnych numerycznie backwardów, AMP, R i D; medium dla zadań mechanicznych. Plan zadania [PLAN] przechodzi między agentami jako plik `docs/plans/<ID>.md` (AGENTS.md §8, `docs/plans/README.md`). W rdzeniu autogradu testy (F1.3) i naprawę (F1.3N) robią różne modele. Szczegóły: PLAN.md §2. |
| D-019 | 2026-12-10 | **Nazwa pakietu: `lunarlearn`** (małe litery, PEP 8) — katalog, importy (`import lunarlearn`, `from lunarlearn.nn import …`), ścieżki i odwołania do modułów w kodzie i dokumentacji. **Nazwa projektu w tekście zostaje „LunarLearn”** (jak „PyTorch” / `torch`): proza w docs/ i docstringach, prefiks komunikatów `[LunarLearn]`. Nazwa dystrybucji w `pyproject.toml`: `lunarlearn`. Repo na GitHubie i folder projektu na dysku — bez zmian. Wdrożono w F0.0. |
| D-020 | 2026-12-10 | **Sugestie zmian planu zapisywane w repo.** Każdą sugestię zmiany planu z raportu agent dopisuje do STATUS.md §8 jako `Z-xxx` (z oznaczeniem „pilna”, gdy dotyczy następnego zadania). Agent nie zmienia sam PLAN.md; otwarte `Z` rozpatruje punkt kontrolny R lub właściciel. Raportu agenta nie wkleja się do kolejnego promptu — ciągłość zapewniają STATUS.md, commity i `docs/plans/`. Szczegóły: AGENTS.md §7, PLAN.md §2. |
| D-021 | 2026-12-10 | W F0.3N, zgodnie ze zleceniem właściciela, zmieniono nazwę `tokenizer/utlis.py` na `tokenizer/utils.py`. Wyszukanie `utlis` w repozytorium wskazało trzy importy, wszystkie w `lunarlearn/tokenizer/`. Funkcje nadal są dostępne przez `lunarlearn.tokenizer`. |
| D-022 | 2026-12-10 | **Efekty uboczne backendu (K-054).** Import biblioteki niczego nie drukuje (informacje o urządzeniu tylko na żądanie, np. `device_name()`; ostrzeżenia przez `warnings` tylko przy realnym problemie). `use_cpu()` / `use_gpu()` nie zmieniają ponownie seeda (spójnie z D-014). Seed z configu jest ustawiany raz, przy imporcie backendu; później tylko przez `set_seed()`. Zadanie: F1.2. Seed CuPy doprecyzowuje D-028. |
| D-023 | 2026-12-10 | **Wyjątek od AGENTS.md §5 w F1.1.** Wykonawca planu F1.1 (typ N) może w `tests/test_imports.py` (1) przepinać wyłącznie tabele markerów (`_K00x_PACKAGES`, `_KNOWN_ERRORS`) na bieżącą blokadę importu z numerem K ze STATUS.md, bez zmiany asercji; (2) przyspieszyć test wg planu: domyślnie jeden podproces importujący wszystkie podpakiety i raportujący każdy z osobna, wariant „każdy pakiet w osobnym procesie” z markerem `slow`. Powód: markery są przypięte do dokładnego komunikatu błędu, a pełny import ~60 podpakietów w osobnych procesach przekroczy budżet 2 min. |
| D-024 | 2026-12-10 | **Python ≥ 3.10 zostaje** (`requires-python` bez zmian). K-034 naprawiane w F1.1 jawną krotką indeksów zamiast rozpakowania `*` w indeksie; zgodność składni sprawdza `ruff` z `target-version = "py310"`. |
| D-025 | 2026-12-11 | **Strażnik reguł importów** (decyzja właściciela przy akceptacji planu F1.1, D13). Wdrożono w `tests/test_import_rules.py` (`0585dc9`). Test AST sprawdza importowanie nazw z modułów definiujących także wtedy, gdy nazwa jest jednocześnie podmodułem i re-eksportem z pakietu-przodka. W grafie importów wykonywanych przy ładowaniu modułu (także w ciałach klas) jedyną wieloelementową silnie spójną składową tworzą `core.tensor.tensor`, `core.tensor.ops`, `core.tensor.utils`, `core.tensor.parameter` (D2). |
| D-026 | 2026-12-11 | **Własne kernele CUDA dla wybranych operacji** — w F8 jako zadanie [PLAN], po F1.8 i benchmarku z F4. Cel: wydajność na GPU i materiał edukacyjny. Operacje wybieramy według pomiarów, a czytelna wersja NumPy/CuPy zostaje. Szczegóły: PLAN.md §4, F8. |
| D-027 | 2026-12-11 | **Błędna konfiguracja jest zgłaszana** (właściciel przyjął uwagi z przeglądu F1.2). Ostrzeżenie: `LUNAR_CONFIG` wskazuje nieistniejący plik albo `device: gpu` bez CuPy. Wyjątek: `load_yaml_config(path)` i `--config` z nieistniejącym plikiem (`FileNotFoundError`, wcześniej pusty słownik) oraz błędne `device`, `seed`, `mixed_precision`, `autograd` lub YAML niebędący mapą (`ValueError`). Wdrożono w K-065. |
| D-028 | 2026-12-11 | **Seed CuPy przy pierwszym `use_gpu()`** (odpowiedź na Q-6, doprecyzowuje D-022). Import z `device: cpu` ustawia tylko seed NumPy i nie uruchamia CUDA. Pierwsze `use_gpu()` ustawia seed CuPy z bieżącego `SEED`, chyba że wcześniej wywołano `set_seed()` na GPU. Kolejne przełączenia nie zmieniają stanu RNG. `set_seed()` na GPU działa na oba generatory od razu, a na CPU ustawia NumPy, a CuPy przy najbliższym `use_gpu()`. Import z `device: gpu` ustawia oba. Zadanie: F1.8 (K-067). |
| D-029 | 2026-12-11 | **Hash tensora według tożsamości.** `Tensor.__hash__` zwraca `id(self)` jak w PyTorchu. Zbiory rodziców i odwiedzonych węzłów autogradu rozróżniają obiekty o takich samych wartościach. `Tensor.__eq__` wykonuje porównanie elementowe. Zadanie F1.3a (K-003). |
| D-030 | 2026-12-11 | **Promocja typów jak w PyTorchu.** Publiczne `promote_dtype` zwraca wspólny typ argumentów, a typy całkowite i bool nie poszerzają zmiennoprzecinkowych (int32 + float32 daje float32, a nie float64 jak w NumPy). Wcześniej zwracało tylko float32 lub float16. Wynik dla pary float16 i float32 się nie zmienił. Zmienia to typ wyniku `concatenate` i `einsum` oraz dokładność `+`, `*`, `matmul`, `dot` i `solve` w float64. Przegląd F1.3a (K-070). |
| D-031 | 2026-12-11 | **Maski są typu bool, jak w PyTorchu** (odpowiedź na Q-7). Porównania, operacje logiczne oraz `all` i `any` zwracają `Tensor` bool bez gradientu. Arytmetyka na masce stosuje D-030 (`mask * x` ma typ `x`), a `sum` maski liczy `True` w int64. Wdrożenie: F1.3N (K-069 razem z K-010). |
| D-032 | 2026-12-11 | **Zachowanie API po F1.3N i F1.3N-C.** (1) `clone` i zmiennoprzecinkowe `astype` są częścią grafu. `clone` jest tożsamością, a po rzutowaniu zmiennoprzecinkowym gradient przechodzi w typie źródła zgodnie z konwencją autogradu. `detach` odłącza kopię. Całkowite i boolowskie wyniki `astype` oraz `checkpoint` nie mają gradientu. (2) Publiczne `ensure_tensor(obj, dtype=None, like=None)` z `like` zachowuje dtype tablic NumPy/CuPy i skalarów NumPy, jeśli nie podano `dtype`. Zwykłe skalary i listy przyjmują typ tensora lub promują rodzaj wartości, np. `1 - mask` daje int64. Skalar całkowity w arytmetyce z tensorem całkowitym jest konwertowany w jego szerokości. (3) `sum` liczb całkowitych i masek daje int64. Dzielenie całkowite oraz `mean` masek i liczb całkowitych zwracają domyślny float. Obsługa takich wejść przez `mean` jest konwencją LunarLearn. (4) `ops.logical_not(a)` ma jeden argument. (5) Hook gradientu działa raz na przebieg `backward`, na sumie wkładów, także z rekalkulacji `checkpoint` i z różnych kopii compute. (6) `backward(grad)` sprawdza kształt `grad` i rzuca `RuntimeError`. |
| D-033 | 2026-12-11 | **Promocja w poszczególnych operacjach.** F1.3N zastosowało wspólny typ wyniku również w `where`, `stack`, `matmul`, `dot` i `solve`. `matmul`, `dot` i `solve` akceptują w LunarLearn mieszane typy i stosują promocję D-030. To rozszerzenie kontraktu tych operacji względem PyTorcha, którego standardowe wywołania wymagają zgodnych typów wejściowych. |
| D-034 | 2026-12-11 | **Gradient `clip`.** Dla wartości wewnątrz przedziału pochodna wynosi 1, a poza nim 0. Na obu granicach przyjmujemy 0 zgodnie z konwencją PyTorcha 2.15 (K-108, Z-013). |
| D-035 | 2026-12-11 | **Typ wyniku w grupie A.** `exp`, `log`, `sqrt`, `tanh`, `erf` i `erfc` promują typy całkowite i bool do domyślnego typu zmiennoprzecinkowego. `clip` zachowuje typ wejścia zmiennoprzecinkowego niezależnie od typu granic (skalar NumPy i tablica nie podnoszą float32 do float64, jak skalar w PyTorchu), a wejście całkowite lub bool z granicą ułamkową daje domyślny float (K-110). `abs` zwraca rzeczywisty moduł liczb zespolonych. `Tensor` przekazuje arytmetykę z tablicą NumPy po lewej do operatorów odbitych. Do jawnych wywołań zamiast ufunc NumPy służą operacje LunarLearn. |
| D-036 | 2026-12-11 | **Remis w `maximum` i `minimum` jak w PyTorchu** (decyzja właściciela po przeglądzie F1.4N-C). Gradient trafia do wybranego argumentu, a przy `a == b` każdy argument dostaje połowę. Wcześniej cały gradient dostawał lewy argument, więc pochodna ReLU w zerze zależała od kolejności argumentów. Spójne z D-034 (`clip`). Skutek dla ReLU: K-113 (K-112). |
| D-037 | 2026-12-12 | **Redukcje i kształty grupy B.** `cumsum` dla bool i int oraz `argmax` i `argmin` zwracają int64. Redukcje `max` i `min` dzielą gradient równo pomiędzy remisy jak `torch.amax` i `torch.amin`. `expand_dims(a, axis)` przyjmuje liczbę, krotkę lub listę osi określonych względem rangi wyjścia. `norm` liczy normę wektorową i przy `ord=2` dodaje `eps` pod pierwiastkiem. `normalize` i `l2_normalize` dodają `eps` do normy. Wdrożenie F1.5N. |
| D-038 | 2026-12-12 | **Weryfikacja `renorm` na progu przycinania (Q-9).** Właściciel zatwierdził przesunięcie wektora z progu wyłącznie w próbie różnic skończonych. Oryginalny punkt pozostaje w porównaniach z PyTorchem. |
| D-039 | 2026-12-12 | **`upsample` wymaga dodatniego całkowitego `scale_factor`** (zmiana z F1.6N, `e17ea43`, dopisana w F1.6N-C, bez osobnej decyzji właściciela). Inne wartości dają `ValueError`. Wcześniej forward biliniowy na CPU przyjmował też 1.5 i 2.0, ale wartości były błędne (K-155), a backward nie działał (K-157). Adnotacja typu od początku podawała `int`. |
| D-040 | 2026-12-12 | **Kształty w grupie C** (Z-022 i Z-024, F1.6aN, `f370f1e`). Jak w `torch.linalg.solve`, `b` o kształcie `(n,)` jest wspólnym wektorem, a dokładne dopasowanie do `a.shape[:-1]` oznacza wsad wektorów, także gdy `b` jest kwadratowe. Dla macierzy rozgłaszane są osie wsadu. `trace` przyjmuje wyłącznie macierze, również prostokątne. Inna ranga oraz zbyt duże okno `avg_pool2d` dają `ValueError`. Rozmiary okien i kroki normalizowane przez `_to_tuple` mogą być liczbami całkowitymi NumPy. Podpisy funkcji pozostały bez zmian. |
| D-041 | 2026-12-12 | **`solve` odrzuca układy bez typu zmiennoprzecinkowego** (odpowiedź na Q-10, dotyczy K-171). Gdy wspólny typ `a` i `b` według D-030 jest całkowity lub bool, `solve` rzuca `TypeError` z typami obu wejść, podobnie jak PyTorch odrzuca takie wywołanie. Mieszane pary, np. int64 z float32, działają nadal zgodnie z D-033. Wdrożono w F1.6bN (`8bb7b96`). |
| D-042 | 2026-12-12 | **Typ śladu i walidacja okien w grupie C** (F1.6bN, `8bb7b96`). Dla macierzy całkowitych i bool `trace` sumuje przekątną i zwraca skalar w `int64`, jak `sum`. `im2col` i `col2im` zgłaszają `ValueError` z oboma rozmiarami, gdy na dowolnej osi `dilation * (kernel_size - 1) + 1` przekracza rozmiar obrazu. Równość jest dozwolona. Cztery operacje kolumnowe przyjmują dodatnie `groups` typu `int` i `np.integer`. Podpisy funkcji bez zmian. |
| D-043 | 2026-12-12 | **Zachowanie operacji w F1.7N** (`172044c`). `ops.elu(a, alpha=1.0)` przyjmuje pochodną `alpha` w zerze, a `ops.stop_gradient(a)` korzysta z kopii `Tensor.detach()` z D-032. `nll_loss` oczekuje osi klas na pozycji 1, a `cross_entropy` korzysta z podanej osi klas. Jawne `epsilon` w `log_softmax` zostaje dodane do każdego przesuniętego wykładnika. `multinomial` losuje ze zwracaniem osobno w każdym wierszu i stosuje istniejącą ścieżkę softmax, gdy sumy wierszy odbiegają od 1. |
| D-044 | 2026-12-12 | **Zachowanie strat i operacji losowych po F1.7N i F1.7N-C** (wdrożone na polecenie właściciela po przeglądzie, `4b7afc5`). (1) `multinomial` dzieli każdy wiersz nieujemnych wag przez jego sumę, jak `torch.multinomial`, a ujemne, nieskończone lub zerowe wagi dają `ValueError`. Logity trzeba najpierw przepuścić przez `softmax`. Zastępuje to ścieżkę softmax z D-043. (2) `nll_loss` i `cross_entropy` wymagają etykiet o kształcie wyników bez osi klas. (3) `dropout` rzuca `ValueError` dla `keep_prob` spoza (0, 1], także w ewaluacji. (4) `sigmoid`, `softmax`, `log_softmax`, `log_sigmoid` i `nll_loss` promują typy całkowite i bool do domyślnego typu zmiennoprzecinkowego (jak D-035). (5) Straty binarne przyjmują etykiety bool i całkowite. (6) Zmiany z F1.7N nieopisane w D-043: `huber` ma skalę `delta * (abs(e) - delta / 2)`, `binary_cross_entropy_dice` przyjmuje logity, `epsilon` w `cosine_similarity` jest dolnym progiem każdej normy, a wynik nie jest przycinany do [-1, 1] (strata może wynieść ok. -4e-16), `relu` maski bool zwraca bool. |
| D-045 | 2026-12-12 | **Hooki i graf operacji (F1.7a).** Hook aktywacji otrzymuje wynik po podpięciu grafu. Złożenie wywołuje hooki każdego odrębnego wejścia tensorowego raz na wyniku końcowym. Ścieżka `dropout` bez maski i z hookiem podaje mu różniczkowalną kopię dla wejścia float lub complex, żeby hook mógł wykonać operację na wyniku bez ponownego wywołania tego samego hooka. |
| D-046 | 2026-12-12 | **Zakres etykiet klas (F1.7bN, `f54a3c1`).** `nll_loss` i `cross_entropy` zgłaszają `ValueError` z błędną etykietą i dozwolonym zakresem [0, C). Po kontroli kształtu `nll_loss` zawsze waliduje zakres dla niepustych etykiet. Na GPU sprawdzenie wykonuje jedną redukcję i jeden odczyt skalara. |
| D-047 | 2026-12-12 | **Powtórzone indeksy w `scatter`** (propozycja Claude Code przy przyjęciu Z-017, dotyczy K-138). Wygrywa ostatni zapis w kolejności C rozgłoszonych indeksów, na CPU i GPU. Gradient `src` trafia tylko do zapisu, który wygrał, a pozostałe zapisy dostają 0. PyTorch nie gwarantuje wyniku ani poprawnego gradientu w takim przypadku. Testy: F1.7e. Wdrożenie: F1.7eN (`29d1892`). |
| D-048 | 2026-12-12 | **Strona edukacyjna powstaje równolegle z biblioteką.** Wersja 1 obejmuje cały docelowy projekt, także funkcje, których nie ma jeszcze w kodzie (np. kernele CUDA). Angielska wersja jest główna, polska dostępna z przełącznika. Wyniki z LunarLearn trafiają do nazwanych slotów, a pusty slot mówi, na co czeka. Specyfikacja i status sesji: `docs/website/README.md`. Zmienia to kolejność z F9, gdzie strona była projektem po bibliotece. |
| D-049 | 2026-12-12 | **Urządzenia i seed** (F1.8, D5, D6, D9 i D10). Pomocniki backendu przyjmują `cpu`, `gpu` i alias `cuda`. Tablice z różnych urządzeń w jednej operacji dają `RuntimeError`. Przeniesienie jest jawne. Brak CuPy przy `use_gpu()` daje `ImportError`, brak karty daje `RuntimeError`. Przy starcie z YAML w obu przypadkach pozostaje CPU z ostrzeżeniem. D-028 obejmuje także pierwszy transfer na GPU przed `use_gpu()`. |
| D-050 | 2026-12-12 | **Konfiguracja i konteksty** (F1.8, D11 i D12). Z `lunarlearn.core` eksportowane są `apply_config`, `gpu_scope`, `mixed_precision`, `precision_scope` oraz `precision_and_device`. CLI działa po `apply_config(load_config())`. Brak klucza zachowuje wcześniejszą wartość. Błąd cofa zmiany. Konteksty przywracają urządzenie, typy i flagę mixed precision także po wyjątku. Domyślna precyzja dopuszcza float32 i float64. |
| D-051 | 2026-12-12 | **Czekający seed CuPy** (F1.8, Z-035, rozszerza D-028 i D-049). Oprócz `use_gpu()` i transferu na GPU stosuje go operacja losowa na danych z GPU, także przy backendzie CPU. To samo dotyczy powrotu na GPU przy wyjściu z kontekstu (K-212). Operacje na danych z CPU nie uruchamiają CUDA. |
| D-052 | 2026-12-13 | **Urządzenie tensora i gradientów** (F1.8, D1–D7). `Tensor(..., device=None)` zachowuje urządzenie tensora i tablicy CuPy, a dane hosta umieszcza na bieżącym urządzeniu. `Tensor.device` odczytuje urządzenie danych. `ensure_tensor(..., device=None)` z `like` korzysta z jego urządzenia. Operacje liczą na urządzeniu wejść, także po przełączeniu backendu, a funkcje tworzące bez wejść odczytują bieżące ustawienia. `backward` wymaga gradientu na urządzeniu wyniku. `to`, `cpu` i `cuda` zachowują graf dla kopii zmiennoprzecinkowych, gradient wraca na urządzenie i w typie źródła. Kopie całkowite i bool są odłączone. Brak zmiany zwraca `self`. |
| D-053 | 2026-12-13 | **Pamięć operacji kolumnowych** (F1.8, D13 i D14). Po `MemoryError` operacja zmniejsza partię o połowę, aż do jednej próbki. Usunięto `set_safety_factor` z publicznego API, `SAFE_FACTOR`, opcję `--safe_factor` i klucz z domyślnego YAML. W starszych plikach YAML `safe_factor` jest ignorowany. Stary silnik pozostaje do F1.9. |
| D-054 | 2026-12-13 | **Przenoszenie modelu** (F1.8, D8). `Stateful.to(device)` działa w miejscu i zwraca `self`. Przenosi stan modelu, w tym tablice, dane i gradienty tensorów, bez przechodzenia po grafie. Optymalizator przenosi się przez `optimizer.to(device)`. Przed tworzeniem leniwych wag na GPU trzeba też wywołać `use_gpu()`. Osobne `Tensor.to` zachowuje zasady D-052. |
| D-055 | 2026-12-13 | **Kontrola odczytów backendu** (F1.8, D15–D17). Testy operacji przełączają urządzenie w procesie pytest. Testowy YAML izoluje testy od ustawień użytkownika i zaczyna od float32, a fixture `lunar` ustawia float64. F1.9 usunęło `core/engine/`, dwa stare moduły konwolucji i ich wyłączenia. Strażnik wykrywa też pośrednie odczyty opisane w Z-043. |
| D-056 | 2026-12-13 | **Usunięcie starego silnika bez selektora fuzji i estymatora partii** (odpowiedź na Q-11, Z-044, uzupełnia D-005). Użytkownik wybiera stratę jawnie, jak w PyTorchu. Dla sigmoid + BCE i softmax + CE są to `BinaryCrossEntropyWithLogits` i `CrossEntropy`, podawane na logitach bez końcowej aktywacji. Pozostałe pary liczy zwykła strata po aktywacji, a połączony gradient wynika z reguły łańcuchowej w autogradzie. `safe_batch_size` zastępuje ponawianie z D-053. `check_for_fusion`, `fuse` i `safe_batch_size` znikają bez następców w API. |
| D-057 | 2026-12-13 | **Stan skalera dynamicznego** (F1.10, K-241). `DynamicLossScaler.state_dict()` zapisuje stan między krokami optymalizatora. `load_state_dict(state)` odtwarza w tym samym obiekcie bieżącą skalę, `temp_scale`, mnożnik, granice, interwał i licznik poprawnych kroków. Istniejące `get_config` i `from_config` zachowują swój format. |
| D-058 | 2026-12-13 | **Osobna aktualizacja skali i redukcje w float32** (odpowiedź na Q-12, K-246–K-250). Obie zmiany są zgodne z PyTorchem. (1) `unscale_grads` i `step_if_ready` nie zmieniają skali. Zmienia ją `amp.update_scale()` (na skalerze `update()`), wywoływane raz po krokach wszystkich modeli. Własna pętla treningowa z AMP musi je dodać. Powtórzone odskalowanie lub krok tego samego modelu przed aktualizacją zgłasza `RuntimeError`, jeśli stratę przeskalowano. (2) Operacje z `REDUCE_FP32` i `nll_loss` zwracają typ mastera (domyślnie float32) także dla wejść float16, mimo większego zużycia pamięci. Wyniki całkowite bez zmian. Wdrożono w F1.10aN (`267fb8a`), potwierdzono na CPU i GPU. |
| D-059 | 2026-12-13 | **Extra `data` dla zbiorów danych** (odpowiedź na Q-5, K-059). `pyproject.toml` dostanie extra `data` = Pillow, SciPy, NLTK. Importy zostają leniwe, a brak pakietu daje błąd z poleceniem instalacji. Rdzeń, w tym `erf`, nie używa SciPy (Z-015). Wdrożenie: F6. |
| D-060 | 2026-12-13 | **Autograd tylko dla liczb rzeczywistych** (odpowiedź na Q-8, K-109). Obliczenia w przód na liczbach zespolonych pozostają dozwolone. `requires_grad=True` dla tensora zespolonego i `backward` przez wynik zespolony zgłaszają czytelny błąd zamiast zwracać gradient bez sprzężenia. Biblioteka nie używa nigdzie autogradu zespolonego. Wdrożenie: F3.2N. |
| D-061 | 2026-12-13 | **Moduły i wagi jak w PyTorchu** (K-260–K-266). `parameters()` i `train`/`eval` obejmują całe drzewo, także listy i Parameter wprost w Module, a wspólna waga pojawia się raz. Nazwy to ścieżki dla `get_submodule`, np. `0.W` w `Sequential`. `state_dict()` zwraca niezależną kopię, a stan wczytany do leniwej warstwy działa od pierwszego forwardu. Wagi mają układ `(out, in, *kernel)` i z niego wynika fan_in, a `gain` działa dla każdej inicjalizacji. Wdrożenie drzewa modułów i stanu: F2.1N (`7a20f74`) i F2.1aN (`fe772b2`). Inicjalizacje wdrożono w F2.2N (`07f318c`). F2.3N (`f71e81f`) inicjalizuje `Dense` w układzie (out, in) i transponuje wynik do zapisu wyłącznie dla `transpose_weight=True`. Konwolucje w F3.3N i F3.7N, komórki RNN w F3.15N. |
| D-062 | 2026-12-13 | **`Parameter.to_compute()` rzutuje tylko wewnątrz aktywnego `autocast()`** (K-252), jak w PyTorchu. Samo `mixed_precision: true` bez `autocast` nie zmienia typu wag. Dotąd decydowała tylko flaga, więc wagi były w float16 mimo wyłączonego skalowania straty. Pięć testów, które zakładały stare zachowanie, dostosowano w F2.7. Wdrożono w F2.7N (`04e39dc`). |
| D-063 | 2026-12-13 | **Zanik wag** (K-270, K-271, K-288). Optymalizator z argumentem `weight_decay` stosuje go bez ustawiania `enable_weight_decay`. Zanik liczy się od wag sprzed kroku: θ ← θ(1 − lr·wd) − lr·u, jak w publikacji o AdamW i w PyTorchu. Licznik kroków do korekcji obciążenia jest osobny dla każdego parametru. Wdrożenie: F2.5N, pozostałe optymalizatory w F3.20N–F3.22N. |
| D-064 | 2026-12-13 | **Kontrakt pętli treningowej** (K-280, K-282–K-285, K-289). `GradientProcessor.accumulate()` liczy wykonane `backward`, a `process()` wywołuje się raz na krok, po odskalowaniu. Gradient jest średnią z faktycznej liczby partii, więc niepełna grupa na końcu epoki też daje poprawny krok. NaN/inf jest wykrywany przed clippingiem, a odrzucony krok zeruje gradienty. `evaluate` waży wyniki liczbą próbek i przywraca tryb modelu. `train(epochs=n)` oznacza łączną liczbę epok. Model nie musi przyjmować `return_activations`. Wdrożono w F2.6aN i F2.7N (`04e39dc`). |
| D-065 | 2026-12-13 | **Cykle w `state_dict()`** (K-302, Z-052). Odwołanie do modułu, który jest właśnie zapisywany (np. `child.parent`), jest pomijane zamiast kończyć się `RecursionError`. Nic nie przepada, bo stan tego modułu jest już w wyniku, a `load_state_dict` zostawia brakujący atrybut bez zmian. Moduł współdzielony bez cyklu nadal zapisuje się pod każdą ścieżką. To świadoma różnica: PyTorch zgłasza tu `RecursionError`. Tak samo cykle obsługują już `parameters()`, `repr` i `Stateful.to()`. Wdrożenie: F4. |
| D-066 | 2026-12-13 | **Konfiguracja `Dropout` poza stanem warstwy** (F2.3aN, K-325). `keep_prob` jest skalarem Pythona ustawianym przy tworzeniu warstwy. Nowy stan `Dropout` nie zawiera `keep_prob`, a klucz ze starego stanu nie zmienia ustawienia warstwy. |
| D-067 | 2026-12-14 | **DataLoader (F2.6N)**. Ostatni argument `drop_last=False` pozwala pomijać niepełną partię. Konwersja na tensor zachowuje typy obrazów i etykiet. Loader losuje kolejność na aktywnym backendzie, a funkcje wczytujące zbiory na hoście używają NumPy. |
| D-068 | 2026-12-14 | **Uzupełnienie D-064 (F2.6b, K-342, K-344)**. `GradientProcessor` odczytuje opcje ze słownika w chwili użycia. `nan_inf_policy`, `noise_std`, `noise_decay` i `ema_decay` pozostają dostępne do odczytu. Konstruktor i `process()` odrzucają nieznaną politykę przez `ValueError` przed zmianą stanu grupy. Po każdym `backward()` trzeba wywołać `accumulate()`. Bez zarejestrowanej partii `process()` zgłasza `RuntimeError`. Tylko „skip” zwraca False i pozostawia sumy gradientów do wyzerowania przez pętlę. |
| D-069 | 2026-12-14 | **Uzupełnienie D-064 (F2.8a, K-347–K-349)**. Po wyjątku w pętli partii lub przy kroku niepełnej grupy `train()` odrzuca oczekujące gradienty, zeruje licznik, kończy skalowanie AMP i zgłasza pierwotny wyjątek. Wykonane kroki pozostają w mocy. Bez odskalowania skala i licznik wzrostu pozostają bez zmian. Każda epoka wymaga nowego przejścia po `train_loader`. Brak partii powoduje `ValueError` przed walidacją. Pusta ani przerwana epoka nie trafia do historii i nie zwiększa `trained_epochs`. |
| D-070 | 2026-12-14 | **`backward()` zwalnia graf** (odpowiedź na Q-13, K-354), jak w PyTorchu. Po przejściu wyniki pośrednie tracą powiązania z grafem i znikają od razu, a nie dopiero przy `gc`. `retain_graph=True` zachowuje graf. Drugi `backward` na zwolnionym grafie zgłasza `RuntimeError`. Próba na kopii: z 1047 testów padło 5, bo świadomie wołają `backward` dwa razy. Wdrożenie: F3.1N. |
| D-071 | 2026-12-14 | **`padding="same"` daje ⌈n/stride⌉** (odpowiedź na Q-14, K-356) w konwolucjach i poolingu. Łączny padding to `dilation·(k−1)`, po lewej `total // 2`, po prawej reszta. Dla stride 1 to dokładnie PyTorch. PyTorch nie pozwala na „same” przy stride > 1, więc tu przyjęto rozszerzenie tej samej reguły. Dla nieparzystych jąder bez dylatacji daje zwykłe `k // 2`. Wdrożenie: F3.3N i F3.4. Konwolucji transponowanych dotyczy Q-20. |
| D-072 | 2026-12-14 | **Optymalizatory zgodne z `torch.optim`** (odpowiedź na Q-15, K-374–K-383), a gdy odpowiednika nie ma, z publikacją i oficjalną implementacją. `Muon` zostanie napisany od nowa, bo obecny nie ortogonalizuje aktualizacji (wyrocznia `torch.optim.Muon`). Wzór `SGDMomentum` zostaje (Z-032). Wdrożenie: F3.20N–F3.22N. |
| D-073 | 2026-12-14 | **Domyślne ustawienia normalizacji jak w PyTorchu** (odpowiedź na Q-16, K-362, K-365). `LayerNorm()` normalizuje ostatnią oś (`axis=-1`), więc waga nie zależy od długości sekwencji, a pozycja nie widzi przyszłości. BatchNorm zapisuje w `running_var` wariancję nieobciążoną i ma `epsilon=1e-5`. Wdrożenie: F3.5N i F3.8N. |
| D-074 | 2026-12-14 | **`Transformer` zwraca logity** (odpowiedź na Q-17, K-412) zamiast wyniku softmaxu, zgodnie z D-056. Wdrożenie: F3.11N. |
| D-075 | 2026-12-14 | **Schedulery w treningu** (odpowiedź na Q-18, K-384–K-386). `Trainer` podaje schedulerom krokowym globalny numer wykonanego kroku optymalizatora, a epokowym numer epoki, oba od 0. Rozgrzewka zaczyna od wartości większej od 0. `ReduceLROnPlateau` i `AdaS` dostają na końcu epoki stratę walidacyjną, a bez walidacji treningową. Wdrożenie: F3.23N i F3.24N. |
| D-076 | 2026-12-14 | **Przegląd C dopisuje testy** (odpowiedź na Q-19). Przegląd może sam dodać brakujący test, jeśli przechodzi on na obecnym kodzie i pada na uszkodzeniu, które ma wykrywać. Robi to w osobnym commicie `<ID>-C`, bez zmian w kodzie biblioteki i w istniejących testach. Nowy błąd nadal trafia do K i osobnego zadania. Zasada: AGENTS.md §5 pkt 11, szablon PLAN.md §5.4. |
| D-077 | 2026-12-14 | **Ustalenia do planu F3.** (1) K-015: `SpectralNorm` liczy W/σ operacjami z grafu, a u i v są odłączone, więc `skip_grad` nie będzie implementowane. (2) Regularyzatory czytające `layer.A` (K-398) przechodzą do F4. (3) Osobnego pomiaru wydajności GPU przed F3 nie będzie. (4) Reguła ruff Z-005 zostaje bez zmian. |
| D-078 | 2026-12-14 | **Merge `rework` → `main` po M1** wykonany w F2.9 na polecenie właściciela, jako commit merge, bez pusha. Reguła „nigdy nie commituj na `main`” z AGENTS.md obowiązuje dalej. Każdy następny merge wymaga osobnego polecenia. |

### 4.2. Otwarte pytania do właściciela

- **Q-20** (2026-12-14, F2.9; potrzebne przed F3.7): co ma dawać `padding="same"` w konwolucjach transponowanych? Dziś warstwa odejmuje `k // 2` z każdej strony i dla jądra 3 daje
  (n − 1)·stride + 1, np. 4 → 7 przy stride 2, więc nie odtwarza rozmiaru sprzed konwolucji „same”. PyTorch nie ma tego trybu. Rekomendacja: wyjście n·stride, jak w Kerasie,
  bo wtedy dekoder wraca do rozmiaru enkodera. Alternatywa: `ValueError` i jawny padding.

Rozstrzygnięte: Q-1 → D-007 · Q-2 → D-013 · Q-3 → D-014 · Q-4 → D-015 · Q-5 → D-059 · Q-6 → D-028 · Q-7 → D-031 · Q-8 → D-060 · Q-9 → D-038 · Q-10 → D-041 · Q-11 → D-056 · Q-12 → D-058 ·
Q-13 → D-070 · Q-14 → D-071 · Q-15 → D-072 · Q-16 → D-073 · Q-17 → D-074 · Q-18 → D-075 · Q-19 → D-076.

---

## 5. Konwencje (uzupełniane w trakcie)

Ustalane w zadaniach F0–F1; agent dopisuje tu wzorce, które obowiązują w całym kodzie.

- Helpery importujemy z `tests.helpers`. Tolerancje są wspólne: float64 `rtol=1e-6`, `atol=1e-8`,
  float32 `rtol=1e-4`, `atol=1e-5`.
  - `numeric_grad(f, *arrays, eps=1e-6)` liczy różnice centralne dla skalarnej funkcji `f`.
    Zwraca krotkę gradientów NumPy float64 o kształtach wejść.
  - `check_grad(fn, inputs, *, eps=1e-6, rtol=None, atol=None, seed=0)` leniwie importuje `Tensor`.
    `fn(*inputs)` ma zwracać jeden tensor. Helper porównuje `backward(v)` dla ustalonego losowego
    `v` z różnicami centralnymi skalara `sum(fn(*inputs) * v)` w float64. Komunikat podaje wejście,
    maksymalne błędy bezwzględny i względny oraz ich indeksy. Funkcje sprawdzane numerycznie muszą być deterministyczne.
  - `assert_close_torch(ours, theirs, rtol=None, atol=None)` porównuje kształty i wartości Tensorów
    LunarLearn, NumPy, CuPy lub PyTorcha po sprowadzeniu na CPU. Używa tolerancji float32, gdy co
    najmniej jedna strona jest float32, a w pozostałych przypadkach tolerancji float64.
  - `to_torch(value, *, dtype=None, device="cpu", requires_grad=False)` zwraca niezależną kopię
    w PyTorchu. `from_torch(tensor)` zwraca odłączoną kopię NumPy na CPU do przypisania wag lub
    utworzenia tensora LunarLearn.
- Fixture `lunar` zwraca `lunarlearn.core`, ustawia CPU, float64, włącza autograd, wyłącza
  mixed precision i przywraca stan backendu oraz generatora NumPy po teście. Fixture autouse
  ustawia seed dla `random`, NumPy i PyTorcha na CPU. Fixture `gpu` zwraca CuPy z ustawionym seedem.
  Testy oznaczone `gpu` są pomijane, gdy CuPy lub urządzenie CUDA są niedostępne.
- `tests/conftest.py` wskazuje `tests/lunar_config.yaml` przez `LUNAR_CONFIG` przed importem pakietu.
  YAML ustawia float32. Dopiero fixture `lunar` przełącza na float64, co ujawnia kopie typu z chwili importu.
  Testy innych konfiguracji uruchamiają świeży proces z własnym katalogiem roboczym i środowiskiem.
- **Kierunek zależności podczas importu (D5 planu F1.1).** `core.backend` jest najniższą warstwą.
  Wyżej są kolejno `core`, `amp`, `nn`, a nad nimi `train` i `quantization`. `utils` i `data`
  zależą od `core`, a `ml` korzysta z `core`, `amp`, `nn` i `train`. Importy na poziomie modułu
  prowadź od warstw wyższych do niższych. Jeśli niższa warstwa
  potrzebuje wyższej dopiero przy wywołaniu, umieść import w funkcji lub metodzie i skomentuj cykl,
  któremu to zapobiega. Ten sam wzorzec służy do rozplątywania cykli między sąsiednimi modułami.
  - `core.tensor.ops.dispatch_amp` importuje dyspozytor z `amp.amp`.
  - `BaseLayer` dziedziczy po `Module`, który nie importuje warstw. Kontenery importują klasy bazowe
    z modułów, w których są zdefiniowane.
  - `CheckpointBlock.__init__` importuje `Sequential` z `nn.container`, a
    `MultiHeadAttention.forward` importuje `LoRAParameter` z `train.finetuning.lora`.
  - `split_dataset_by_indices` i `random_split` w `data.dataloader.utils` importują
    `SubsetDataset` z `data.dataloader.datasets`. `YOLOLoss.forward` importuje `yolo_decode`
    z `train.models.detection.utils`.
- **Import z modułu definiującego (D6 i D7).** Wewnątrz pakietu importuj symbole z modułu,
  który je definiuje, np. `from lunarlearn.nn.layers.base_layer import BaseLayer`. Dotyczy to
  importów z własnego pakietu i jego przodków, także w formie względnej. Import podmodułu, np.
  `from . import ops`, jest dozwolony. Gdy pakiet eksportuje obiekt o nazwie podmodułu, wskaż wprost
  moduł definiujący obiekt. Spoza pakietu można korzystać z jego publicznego API, np.
  `from lunarlearn.core import Tensor`. Importy z pakietów-przodków i cykle na poziomie modułu
  sprawdza `tests/test_import_rules.py` (D-025).
- **`Stateful`** jest zdefiniowany w `lunarlearn.core.stateful`. W kodzie biblioteki importuj go stamtąd.
  Publiczny import `from lunarlearn.nn import Stateful` korzysta z re-eksportu dla zgodności.
- **Kolejność importu tensorów (D2).** `core/tensor/__init__.py` musi najpierw zaimportować `Tensor`
  z `.tensor`. Dopiero po definicji klasy w `tensor.py` wczytywane są `.ops` i `ensure_tensor` z `.utils`,
  używane w metodach klasy. `ops`, `utils` i `parameter` potrzebują zdefiniowanego już `Tensor`.
  Te cztery moduły tworzą jedyny dozwolony cykl importów na poziomie modułu.
- **Zależności opcjonalne (D8).** Importuj je przy wywołaniu funkcji, która ich potrzebuje.
  `History.plot()` ładuje matplotlib, a metody `__getitem__` klas `ImageDataset` i `CSVImageDataset`
  ładują Pillow. Przechwycony `ImportError` wskazuje użytkownikowi, co zainstalować. W często
  wywoływanych ścieżkach można obsłużyć brak biblioteki raz przy imporcie modułu. W
  `data.dataloader.utils` przy braku CuPy `cp = None`, więc rozpoznawanie tablic działa z samym NumPy.
- **Gradienty i graf w operacjach (F1.3N, F1.7a, F1.7dN).** Wzorem są `elementwise_op` i `unary_op` w `core/tensor/ops.py`.
  - `_backward` czyta `out.grad` i dla każdego rodzica woła `p._accumulate_grad(wkład)`. Wkład ma kształt rodzica
    (`unbroadcast`) i może współdzielić pamięć z innymi. Nie modyfikuj `p.grad` w miejscu. Typ wkładu dopasowuje silnik.
  - `_record_backward(out, _backward, a, b)` podpina regułę i krawędzie `_prev`, gdy `out.requires_grad`.
    Krawędzie zapisuje przez `_parents(a, b)` bez powtórzeń, w stałej kolejności (K-071).
  - W forwardzie `checkpoint` operacje i różniczkowalne kopie korzystają z `_record_checkpoint_inputs`.
    Operand z bieżącego zakresu wnosi swoją krotkę `_checkpoint_inputs`. Operand spoza zakresu wnosi siebie,
    jeśli wymaga gradientu. Powtórzenia są usuwane w kolejności pierwszego użycia (K-071). Wyniki pośrednie
    mogą zostać zwolnione, gdy obliczenia przestają ich używać (K-195). Rekalkulacja sprawdza granicę segmentu
    przez `_prev` z grafu autogradu. Dla wyniku bez grafu `_checkpoint_forward` odczytuje jego krotkę.
  - Po podpięciu grafu operacja zwraca `_apply_activation_hooks(out, a, b)` (K-079 i K-084).
    Hooki gradientu wywołuje `Tensor.backward`.
    Stan po F1.7a: op-y proste nie wywołują hooków `target` w `nll_loss`, `condition` w `where`
    ani `sorted_sequence` w `searchsorted`. `gather` i `scatter` wywołują hooki `index`, a złożenia
    (np. `cross_entropy`) hooki `target`. Porównania, operacje logiczne i `*_like` nie wywołują hooków.
  - Operacja złożona oblicza kroki pośrednie w `with _suppress_activation_hooks():`. Kontekst zawiesza
    wyłącznie hooki aktywacji, także w zagnieżdżonych operacjach złożonych. Po wyjściu z bloku złożenie
    wywołuje `_apply_activation_hooks(out, ...)` dla swoich pierwotnych wejść. Autograd śledzi
    obliczenia pośrednie zgodnie z bieżącym trybem gradientów, a operacje hooka korzystają z gotowego grafu.
  - Argumenty, które nie są tensorami, zamienia `ensure_tensor(b, like=a)`. Wynik ma typ promowany (D-030), a nie `a.dtype`.
- **Testy operacji (F1.4).** `tests/core/ops_registry.py` przechowuje `OpSpec` i generatory `InputCase`.
  Kolejne grupy używają `tests/core/test_ops_b.py`, `test_ops_c.py` i `test_ops_d.py`, na wzór `test_ops_a.py`.
  Tablice NumPy w danych reprezentują argumenty tensorowe. `grad_args` zawiera ich indeksy pozycyjne,
  również dla argumentów zawierających sekwencje tensorów. Sygnaturę wyroczni dopasowuje test grupy.
  Przypadki w punktach nieróżniczkowalnych mają `smooth=False` i są sprawdzane bez różnic skończonych.
  Markery `xfail` należą do konkretnych testów lub parametrów w pliku grupy i podają numer K.
  Każdy op ma też być sprawdzony z wejściem w układzie Fortran (jak po `transpose`) i z hookiem aktywacji,
  na wzór `test_backward_fortran_layout` i `test_activation_hook_replaces_output` z grupy B.
- **Zapis przez spłaszczony gradient.** `xp.zeros_like(a)` zachowuje układ pamięci `a`, a `reshape(-1)` tablicy
  w układzie Fortran zwraca kopię. Jeśli backward sumuje do spłaszczonej tablicy, utwórz ją z `order="C"` (K-139).
- **Testy operacji na GPU (F1.8, krok 11).** `pytest -m gpu tests/core/test_ops_a.py` uruchamia przypadki
  grupy A w procesie pytest. Fixture `ops_backend` z `tests/core/ops_checks.py` korzysta z `lunar` i ma parametry
  `cpu` oraz `gpu` z markerem `gpu`. Ustawia float64, włącza autograd, wyłącza AMP i po teście przywraca stan.
  Przypadki tylko dla CPU mają `@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)`.
  `tests/core/test_ops_devices.py` sprawdza też zgodność float32 po przełączeniu backendu na drugie urządzenie.
- **Backend w czasie wywołania (F1.8, D1–D3).** Importuj moduł przez `import lunarlearn.core.backend.backend as backend`.
  - W `core/tensor/ops.py` wybieraj moduł na podstawie wejść. Przykład dla dwóch tensorów po konwersji
    przez `ensure_tensor` pokazuje sam forward. Jawne urządzenie zachowuje też położenie wyniku redukcji skalarnej.

    ```python
    xp = _array_module(a, b)
    data = xp.matmul(a.data, b.data)
    out = Tensor(data, dtype=data.dtype, device=a.device)
    ```

  - Dla surowych tablic i gradientów używaj `backend.get_array_module(*arrays)`. Funkcje `*_like` korzystają
    z urządzenia wejścia. Dane hosta w operacji z tensorem przekazuj przez `ensure_tensor(value, device=a.device)`.
    Transfer między tensorami z różnych urządzeń wymaga jawnego `Tensor.to(device)`.
  - W funkcjach tworzących bez tensora wejściowego i w pozostałym kodzie pobieraj `xp` wewnątrz funkcji.
    Odczytuj `backend.DTYPE`, `backend.C_DTYPE` i flagi bezpośrednio w miejscu użycia.

    ```python
    def zeros(shape, dtype=None):
        xp = backend.xp
        dtype = backend.DTYPE if dtype is None else dtype
        return xp.zeros(shape, dtype=dtype)
    ```

  - `tests/test_backend_guard.py` sprawdza kod wykonywany przy imporcie, w tym ciała klas, dekoratory i wartości
    domyślne. Zakazuje odczytów `backend.*`, importu nazw stanu, tworzenia `Tensor` lub `Parameter`, wywołań
    `ops.*` oraz wywołań zaimportowanych funkcji odczytujących stan, np. `get_device()` i `is_gpu()`.
    Wyjątkami są adnotacje, `no_grad`, `enabled_grad` i moduł definiujący backend.

---

## 6. Znane problemy

Zamknięte wpisy z F0–F1: `docs/archive/F0-F1.md`.

Format: `K-xxx` — `plik:linia` — objaw — (podejrzana) przyczyna. Jeden wpis na **jedną przyczynę**, nie na test.
Status: `otwarte` / `naprawione (commit)` / `zamrożone`. Nowe wpisy dodawaj na końcu z kolejnym numerem.
Ścieżki względem `lunarlearn/`.

| ID | Status | Miejsce | Opis |
|---|---|---|---|
| K-013 | otwarte częściowo | różne | `expand_dims` dodano w `319330e`, a `elu` i `stop_gradient` w `172044c` (D-043). F1.9 usunęło pliki z D-006 i ich odwołania do brakujących operacji. Pozostają `grad` (`nn/regularizers/jacobian.py:62`, → K-014) oraz `ops.im2col_transpose` i `ops.col2im_transpose` w `nn/layers/conv_transpose_nd.py:154,165`. Grupa C udostępnia `im2col_transpose_flat` i `col2im_transpose_gather` z innymi nazwami argumentów. Zadanie: F3.7 (`grad` → K-014). |
| K-014 | zamrożone | `nn/regularizers/jacobian.py:62`, `nn/regularizers/hessian_trace.py:67` | Autograd nie wspiera pochodnych 2. rzędu (`ops.grad`, `backend.BACKWARD_CREATE_GRAPH`). D-008. |
| K-015 | otwarte | `core/tensor/tensor.py:65`, `nn/normalization/spectralnorm.py:62` | Flaga `skip_grad` istnieje, ale autograd jej nie obsługuje (punkt z TODO). `SpectralNorm` z `normalization` na niej polega → gradient przez W/σ niepoprawny. Po F1.3N wynik `normalization` musi być policzony operacjami z grafu, bo gradient nie jest już przepisywany na `master` hookiem. Wywołanie `SpectralNorm` kończy się dziś `TypeError` w `xp.linalg.norm` (K-097). Rozwiązanie według D-077: W/σ z operacji grafu, u i v odłączone, bez `skip_grad`. Zadanie: F3.26. |
| K-021 | zamrożone | `quantization/quantized_model.py:8`, `quantization/quantization.py:24` | `super.__init__()` zamiast `super().__init__()`; niezdefiniowane `model`; `Tensor._activation_hooks` jako globalny hook. |
| K-023 | otwarte | `train/metrics/utils.py:327`, `:477` | Niezdefiniowane `ops`, `box_iou`. Zadanie: F4 (metryki). |
| K-026 | otwarte | `examples/train_clip.py:45,55`, `examples/train_dino.py` | Niezdefiniowane nazwy (`optimizer`; `ops`, `DINO`, `VisionTransformer`, `AdamW`, `multi_crop_loader`). Naprawa w F7. |
| K-030 | częściowo naprawione (`d8ff62e`) | `train/models/detection/__init__.py`, `train/models/vision/__init__.py`, `data/synthetic/train_test_split_interactions.py` | Wyeksportowano FasterRCNN z publicznymi komponentami, GoogLeNet i rodzinę Swin (D-015). Decyzja o eksporcie `train_test_split_interactions.py`: zadanie F6. |
| K-033 | naprawione (`f71e81f`) | `nn/layers/activation.py:11` | Docstring wskazuje `lunarlearn.nn.activations.ACTIVATIONS`. W F2.3N potwierdzono, że pakiet eksportuje rejestr. |
| K-035 | otwarte | `nn/transformer/swin_transformer.py:12-13,23-24`, `train/models/vision/swin.py:12-13,24-25` | Domyślne `depths` i `num_heads` to listy zachowywane w atrybutach bez kopiowania. Zmiana listy w jednej instancji może zmienić konfigurację innych instancji utworzonych z wartościami domyślnymi. Zadanie: F3.19 (`nn/transformer/`), F7 (`train/models/vision/swin.py`). |
| K-046 | otwarte | `tokenizer/unigram.py:276` | `decode()` usuwa początkowe i końcowe białe znaki przez `.strip()`, także te zachowane przez pretokenizer. W dodatkowej próbie z `wordpunct` po treningu na `[" ala "]` cykl encode/decode zwraca `"ala"`. Zadanie: F3.12. |
| K-059 | otwarte częściowo | `data/datasets/datasets.py:1086,1436`, `data/augmentation/utils.py:272` | Wczytywanie plików MAT używa SciPy, a synonimy wymagają NLTK i WordNet. Importy są leniwe. Zależności trafią do extra `data` (D-059). Zadanie: F6. Naprawy K-155, K-157 i K-158 w `e17ea43` usunęły zależność interpolacji od SciPy. |
| K-060 | otwarte częściowo | `nn/layers/conv_nd.py:36`, `nn/layers/conv_transpose_nd.py:37` | F2.2N (`07f318c`) przekazuje `activation` do `get_initialization`. F2.3N (`f71e81f`) używa tego resolvera do walidacji `Dense`, więc domyślne `w_init='auto'` działa. Zadanie: F3.3 (`Conv1D`–`Conv3D`), F3.7 (`Transpose`), F3.9 i F3.15 (potwierdzenie w `ConvPatchEmbedding` i ConvLSTM). Konstruktory `Conv1D`–`Conv3D` i ich wersji `Transpose` nadal odrzucają `auto`, bo sprawdzają bezpośrednio `ALL_INITIALIZATIONS`. `ConvPatchEmbedding`, `ConvLSTMCell` i `ConvLSTM` korzystają z tych konstruktorów i nie pozwalają przekazać jawnego inicjalizatora. |
| K-061 | otwarte | `nn/layers/rnn.py:37`, `nn/layers/lstm.py:31`, `nn/layers/gru.py:49` | `RNN`, `LSTM` i `GRU` nie dają się utworzyć: `TypeError: RecurrentBase.__init__() got an unexpected keyword argument 'zero_bias'`. Przekazują `zero_bias`, `bias` (LSTM także `forget_bias`) do `RecurrentBase.__init__` (`recurrent_base.py:44`), które tych argumentów nie przyjmuje ani nie przekazuje do komórki. Same komórki (`RNNCell`, `LSTMCell`, `GRUCell`) powstają poprawnie. Potwierdzone uruchomieniem (przegląd F1.1, `8de285c`). Zadanie: F3.15. |
| K-095 | naprawione (`c9b0d81`) | `core/tensor/parameter.py:108–123` | Brak setterów powodował `AttributeError` przy czyszczeniu gradientu, clippingu i zaniku wag, także po wykonaniu operacji w miejscu. `Parameter.data` i `Parameter.grad` zapisują bezpośrednio do tensora master, a `grad` przyjmuje `None`. |
| K-096 | naprawione (`07f318c`) | `nn/activations/activations.py:8` (`linear`) | Ręczne ustawienie `_prev` bez reguły gradientu odłączało wejście i zmieniało wykrywanie wejść `checkpoint`. `linear` i `"None"` zwracają tensor wejściowy z jego grafem. Sprawdzono zwykły backward oraz `checkpoint` z wejściem jawnym, przechwyconym przez domknięcie i z dwoma wejściami. |
| K-097 | otwarte | `nn/normalization/weightnorm.py:13-14`, `spectralnorm.py:27-53` | `WeightNorm` nie da się utworzyć (`Tensor` nie ma `copy`, potem `ops.norm` dostaje `Parameter` i trafia na K-090). Wywołanie `SpectralNorm` rzuca `TypeError`, bo miesza tablice z tensorem `u`. `WeightNorm.load_state_dict` (`:27,32`) przypisuje gradient ze stanu bez kopii i bez przeniesienia na urządzenie modelu, więc dwa modele wczytane z jednego stanu mają wspólną tablicę gradientu (przegląd F2.1N-C). Zadanie: F3.26. |
| K-098 | otwarte | `nn/layers/embedding.py:22` | Przy `padding_idx` hook gradientu używa składni JAX-a `g.at[...].set(0)`, której nie ma w NumPy ani CuPy (z lektury kodu). Zadanie: F3.9. |
| K-099 | otwarte | `core/tensor/tensor.py:503,526` (`visualize`) | Znak `↳` w trybie tekstowym rzuca `UnicodeEncodeError`, gdy wyjście używa kodowania Windows (cp1250, cp1252), np. po przekierowaniu do pliku. Potwierdzone pod cp1250 w F2.9. Zadanie: F3.2. |
| K-106 | otwarte | `core/tensor/utils.py` (`checkpoint`) | Rekalkulacja nie odtwarza stanu RNG z forward. Dla `z * Tensor(np.random.random(3))` gradient powinien równać się mnożnikowi z forward, a dostaje świeże losowanie. Dotyczy m.in. bloków z dropout. Zadanie: F3.1, jak `preserve_rng_state=True` w PyTorchu. |
| K-109 | otwarte | `core/tensor/ops.py` (`_exp_impl`, `_log_impl`, `_sqrt_impl`, `_tanh_impl`, `_multiply_impl` i inne) | Backward liczb zespolonych nie stosuje sprzężenia z konwencji PyTorcha (`grad * conj(f'(z))`). Dla `z=0.3+0.7j` oraz upstream 1 `exp` daje `1.0324+0.8696j`, a PyTorch `1.0324-0.8696j`. W przeglądzie F1.4N-C to samo wyszło dla `log`, `sqrt`, `tanh` i `multiply` (z `w=-0.4+0.2j` daje `-0.4+0.2j`, PyTorch `-0.4-0.2j`). To konwencja całego autogradu, nie jednej operacji. Według D-060 ma zgłaszać czytelny błąd. Sonda F2.9: D-060 nie jest jeszcze wdrożone. `ops.abs(x * 1j)` dla x > 0 daje gradient −1 zamiast 1, a `Parameter` z tensora zespolonego po cichu staje się rzeczywisty. Zadanie: F3.2. |
| K-113 | naprawione (`f71e81f`) | `nn/layers/relu.py:49` | Remis w `maximum` lub `minimum` (D-036) dawał nachylenie 0,5 na granicy. Od F2.2N (`07f318c`) aktywacja ReLU używa `ops.relu`, a ReLU6 używa `ops.clip`. F2.3N przełącza też warstwę `ReLU` na `ops.relu`, z pochodną 0 w zerze. |
| K-161 | otwarte | `nn/layers/conv_transpose_nd.py:119` | Z lektury warstwy wynika, że rozmiar wyjścia pomija dylatację. Efektywny rozmiar jądra to `dilation * (kernel - 1) + 1`. Przy jądrze 3 i dylatacji 2 brakuje dwóch pozycji. Zadanie: F3.7. |
| K-162 | otwarte | `nn/layers/conv_nd.py:163,193`, `nn/layers/conv_transpose_nd.py:143,175` | Warstwy wpisują wyniki tensorowe grup do surowego bufora `xp.zeros`. Na CPU osobna próba przypisania tensora 4D do wycinka NumPy rzuca `ValueError`. Zapis samych danych utraciłby graf autogradu. Sprawdzić warstwy po K-060 i K-013. Zadanie: F3.3 (`conv_nd.py`) i F3.7 (`conv_transpose_nd.py`). |
| K-169 | otwarte częściowo | `nn/layers/conv_nd.py:40`, `nn/layers/conv_transpose_nd.py:41` | W `8bb7b96` naprawiono `groups=np.int64(2)` w czterech operacjach kolumnowych (D-042). Pozostają `Conv1D`, `Conv2D` i `Conv2DTranspose`, które z `kernel_size=np.int64(3)` rzucają `ValueError` przez własne kopie `_to_tuple`. Zadanie: F3.3 i F3.7. Użyć wspólnego `_to_tuple` z `core/tensor/utils.py` (Z-025). |
| K-198 | zamrożone | `quantization/utils.py:112` (`quantize_4bit`) | `fake_quantize_4bit` z włączonym gradientem trafia na `ops.argmin(diffs, dim=1)` i zgłasza `TypeError`, ponieważ `argmin` przyjmuje `axis`. Potwierdzone przed i po F1.7dN. W `no_grad()` `fake_quantize_4bit` zwraca wejście bezpośrednio, więc ręczne `_prev` z tej funkcji nie uczestniczy w forwardzie `checkpoint`. |
| K-199 | naprawione (`f71e81f`) | `nn/layers/dense.py:110–112,132–143` | Bias ma kształt (1, nodes), więc każda jednostka dostaje ten sam składnik we wszystkich próbkach. Dawny kształt (nodes, 1) powodował błąd rozgłaszania przy różnej liczbie próbek i jednostek, a przy równej dodawał osobny bias do każdej próbki. Wczytywanie starszego stanu transponuje dane i gradient biasu. |
| K-201 | naprawione (`07f318c`) | `nn/initializations/initializations.py:6,79` | `calculate_fan_in_and_fan_out` i `Orthogonal` przekazywały krotkę do `cupy.prod`, które oczekuje tablicy. `math.prod` oblicza iloczyn wymiarów na hoście. |
| K-202 | naprawione (`07f318c`) | `nn/initializations/initializations.py:79` | Dla szerokiej macierzy zredukowane QR dawało za mało kolumn w Q, np. 4 × 4 przy żądanym 4 × 6. Rozkład transpozycji daje po odwróceniu ortonormalne wiersze i żądany kształt. |
| K-203 | otwarte | `nn/layers/conv_nd.py:61`, `nn/layers/conv_transpose_nd.py:61` | `super().__init__()` jest wywołane po ustawieniu atrybutów, a `BaseLayer.__init__` zeruje m.in. `filters`, `kernel_size`, `strides`, `padding`, `activation` i `w_init`. Pierwszy forward `Conv1D`–`Conv3D` i ich wersji `Transpose` z `w_init="he"` rzuca `TypeError` (`None % int`). Z domyślnym `w_init="auto"` warstwa nie powstaje wcale (K-060). Potwierdzone na CPU na `7dc109a`. Zasłania K-013 i K-162. Zadanie: F3.3 i F3.7. |
| K-204 | naprawione (`c9b0d81`) | `nn/optim/optimizers/base_optimizer.py:77–95` | `lr *= lr_scale` zmieniało tablicę `self.learning_rate`. Metoda zwraca nową wartość. Dla `lr=0.1`, `lr_scale=0.5` i gradientu 1 każdy krok skaluje aktualizację do 0,05, a drugi parametr nadal dostaje pełne 0,1. |
| K-205 | otwarte | `nn/transformer/attention/causal_scaled_dot_product_attention.py:29` | `ops.ones(seq_len, seq_len)` przekazuje drugi wymiar jako `dtype`, więc forward rzuca `TypeError`. Potrzebne `ops.ones((seq_len, seq_len))`. Potwierdzone na CPU na `7dc109a`. Zadanie: F3.10. |
| K-220 | otwarte | `core/tensor/tensor.py:63` | `Tensor(np.int64(300), dtype="uint8")` daje 44, a `Tensor([300], dtype="uint8")` daje `[44]`. PyTorch w obu przypadkach zgłasza `RuntimeError`. To nie regresja, tak samo było przed F1.8. K-213 objęło tylko skalary Pythona, a plan zostawił listy bez zmian. Zadanie: F3.2. |
| K-221 | otwarte | `core/tensor/ops.py:2104` (`_slice_impl`) | Przy backendzie CPU `ops.slice(tablica_numpy, (indeks_na_gpu,))` zgłasza błąd D6, choć dane hosta powinny przejść na urządzenie tensora (D6 planu F1.8), jak w `add` i `gather`. `ensure_tensor(a)` nie uwzględnia urządzenia indeksów. Komunikat jest czytelny, a przypadek rzadki. Zadanie: F3.2. |
| K-222 | otwarte | `nn/optim/optimizers/adafactor.py:31` | `AdaFactor` z domyślnym `relative_step=True` czyta nieistniejące `self.learning_rate0` i w pierwszym kroku zgłasza `AttributeError`. Z `relative_step=False` krok się wykonuje. Potwierdzone na CPU na `a127852`. Zadanie: F3.22. |
| K-223 | naprawione (`f0b1fa9`) | `data/dataloader/utils.py:287` (`to_backend`) | Tablice NumPy przechodziły bez transferu na GPU. `to_backend` przenosi tablice na bieżące urządzenie przed normalizacją. |
| K-224 | otwarte | `ml/cluster/kmeans.py:77` | CuPy nie obsługuje `random.choice(n, p=probs)` bez `size`, więc `KMeans` i `MiniBatchKMeans` zgłaszają na GPU `NotImplementedError`. Sprawdzona poprawka: `int(xp.random.choice(n_samples, size=1, p=probs)[0])`, która na CPU daje te same losowania. → F5. |
| K-225 | otwarte | `data/synthetic/utils.py:208,246`, `data/synthetic/make_shapes_detection_occluded.py:108-109` | `xp.clip` dostaje liczbę `float`, co w CuPy daje `AttributeError: 'float' object has no attribute 'clip'`. Na GPU nie działają `make_shapes_detection`, `make_shapes_detection_occluded`, `make_shapes_segmentation` i `make_bouncing_shapes_tracking`. W `utils.py` wystarczy przyciąć gotową tablicę ramki (sprawdzone), a w `occluded` użyć `min` i `max` na liczbach (niesprawdzone). → F6. |
| K-226 | otwarte | `nn/optim/schedulers/warm_restarts_cosine_annealing.py:8` | `super().__init(...)` zamiast `super().__init__(...)`, więc utworzenie `WarmRestartsCosineAnnealing` zgłasza `AttributeError`. Zadanie: F3.23. |
| K-227 | otwarte | `data/synthetic/make_regression.py:39` | `_get_rng(xp, random_state)` przekazuje dwa argumenty do funkcji jednoargumentowej. `make_regression()` zgłasza `TypeError`. → F6. |
| K-228 | otwarte | `data/synthetic/utils.py:187` (`_triangle_mask`), wywołania w `make_shapes.py:108,131`, `make_bouncing_shapes.py:86`, `make_shapes_caption.py:67`, `make_attribute_binding.py:66` | Wywołania nie pasują do `_triangle_mask(yy, xx, cy, cx, size, theta, dtype)`, które zwraca parę (maska, wierzchołki). `make_shapes` pomija `dtype`, a `make_bouncing_shapes` podaje `r` (`TypeError`). `make_shapes_caption` i `make_attribute_binding` z kształtem `triangle` używają całej pary jako maski (`IndexError`). → F6. |
| K-229 | otwarte | `data/synthetic/make_sparse_classification.py:83` | `inf_sorted[pos]` jest liczone przed odrzuceniem `pos == n_informative`, więc na CPU `make_sparse_classification()` zgłasza `IndexError: index 50 is out of bounds`. Na GPU błąd się nie pojawia, bo CuPy nie zgłasza indeksów spoza zakresu. → F6. |
| K-230 | naprawione (`cadad04`) | `nn/loss/loss.py:104` (`CrossEntropy`) | Docstring opisuje surowe logity, wewnętrzny log-softmax oraz indeksy klas z [0, C) o kształcie bez osi klas (D-044, D-056). Dla przykładu z logitami `[[2, 0]]` i indeksem `[0]` potwierdzono wynik 0,126928. |
| K-231 | otwarte | `nn/loss/loss.py:100–130` (`Focal`) | `Focal()` zgłasza `TypeError`, bo `__init__` woła `super().__init__(trainable=False)`, a `BaseLoss` nie ma konstruktora. Potwierdzone na CPU. Docstring obiecuje prawdopodobieństwa po softmax oraz indeksy klas lub one-hot, a `ops.focal` przyjmuje logity i etykiety z [0, 1] dla każdego elementu. Ten sam `TypeError` z konstruktora daje `GANLoss()` (`nn/gans/ganloss.py:14`), więc `GAN` nie da się utworzyć. Zadanie: F3.16. |
| K-232 | otwarte | `nn/transformer/transformer.py:66–80`, `nn/transformer/decoder_block.py:23` | `Transformer` wywołuje `DecoderBlock(cross_attn=...)`, którego argument nazywa się `use_cross_attn`. `GPT2Small(vocab_size=16)` kończy się `TypeError` na CPU. Zadanie: F3.11. |
| K-233 | otwarte | `train/models/vision/resnet.py:17–26,31` | `ResNet` ustawia `self.groups` po wywołaniach `_make_layer`, które już odczytują to pole. `ResNet18(stem=False)` kończy się `AttributeError` na CPU. Zadanie: F7. |
| K-234 | otwarte | `utils/serialization.py:22,29` | `serialize_value` pozostawia elementy zespolone zwrócone przez NumPy, których `json.dumps` nie obsługuje. Na CPU `json.dumps(serialize_value(np.array([1 + 2j])))` zwraca `TypeError`. Stara funkcja z `core/engine/engine.py` zachowywała się tak samo. Zadanie: F4 (zapis i odczyt). |
| K-245 | naprawione (`04e39dc`) | `train/trainer.py:116–128` | `Trainer` wywołuje `process` przed odskalowaniem. Przycięcie do 2 dla gradientu 3 i skali 16 dałoby 2/16 zamiast 2. Gdy `process` odrzuci inf/nan, nie dojdzie do `step_if_ready` i zmniejszenia skali. Od `267fb8a` odrzucony krok zostawia też włączone skalowanie: następne `scale_loss` przy wyłączonym AMP dało 3072 dla straty 3 (S = 1024). Odskalować przed `process`, a `update_scale()` wywołać także po odrzuceniu kroku. Zadanie: F2.7N (Z-048, Z-051). |
| K-252 | naprawione (`04e39dc`) | `core/tensor/parameter.py:158–171` | `to_compute()` patrzy tylko na `MIXED_PRECISION`. W bloku `autocast(enabled=False)`, np. `Trainer.train(train_amp=False)`, wagi są w float16, a strata nie jest skalowana, więc gradient 1e-8 staje się zerem. Potwierdzone też na CPU z niedostępnym AMP. Przy domyślnym `mixed_precision: false` problem nie występuje. Kontrakt: D-062. Zadanie: F2.7N. |
| K-253 | otwarte | `core/tensor/utils.py:221–223` | `checkpoint` nie odtwarza ustawień `autocast` przy ponownym liczeniu segmentu. Mnożenie liczone w przód w float16 powtarza się w float32, więc gradient odpowiada innym wartościom pośrednim. Zadanie: F3.1. |
| K-254 | otwarte | `nn/optim/lr_finder/lr_finder.py:80–84` | `LRFinder.find` skaluje stratę przed `_check_loss`. Gdy odrzuci inf i przerwie pętlę przed krokiem, pozostaje aktywne skalowanie (regresja z `267fb8a`, na `c558c05` strata wraca bez zmian). Przy S = 16 następne `scale_loss` po `autocast(enabled=False)` zwróciło 48 dla straty 3. Sprawdzić stratę przed skalowaniem. Zadanie: F3.24 (Z-050). |
| K-255 | otwarte | `nn/gans/utils.py:81–87,95–99` | `r1_penalty` i `standard_penalty` liczą normę gradientu wejścia po skalowaniu pomocniczej straty bez dzielenia przez S. Na GPU dla D(x) = −x, x o kształcie (2, 1) i γ = 2 kara R1 wyniosła 1 bez AMP i 256 przy S = 16 (czynnik S²). Zadanie: F7 (Z-050). |
| K-256 | otwarte | `nn/gans/gan.py:80,94,102` | `GAN.step` zwraca `d_loss` i `g_loss` po `scale_loss`, czyli pomnożone przez S, np. 1328 przy S = 1024. Zapamiętać wartości przed skalowaniem. Błąd sprzed F1.10. Zadanie: F7. |
| K-257 | naprawione (`04e39dc`) | `train/trainer.py:156` | `Trainer` nigdzie nie ustawia `self.scaler`, więc zapis historii na końcu pierwszej epoki zgłasza `AttributeError`. Użyć `amp.STATE.scaler`. Błąd sprzed F1.10. Zadanie: F2.7N. |
| K-258 | naprawione (`a837b84`) | `train/trainer.py:37–39`, `train/gradient_processor/gradient_processor.py:114` | `Trainer` przekazuje domyślne `grad_noise_std=None`, a `_add_gradient_noise` porównuje je z 0. Pierwszy `process` zgłasza `TypeError`. `None` zastępuje też domyślne `grad_noise_decay` i `grad_ema_decay`, bo `options.get` zwraca istniejący klucz (`gradient_processor.py:24–25`). Błąd sprzed F1.10. Zadanie: F2.6aN (w F1.11 przeniesione z F2.7 razem z `GradientProcessor`). |
| K-260 | naprawione (`7a20f74`) | `nn/module.py:227–239`, `nn/layers/base_layer.py:161–179` | `train()` i `eval()` nie przechodzą przez listy ani dzieci warstw. Po `Sequential(...).eval()` warstwy zostają w trybie uczenia, więc Dropout działa podczas ewaluacji. To samo dotyczy `ModuleList`. Zadanie: F2.1N. |
| K-261 | naprawione (`7a20f74`) | `nn/module.py:78–103`, `nn/container.py:53–66,114–118`, `nn/layers/base_layer.py:197–216` | Zbieranie parametrów jest niepełne. `Module` pomija Parameter wprost w atrybucie i warstwy w listach, `BaseLayer` pomija dzieci typu `Module`, `Sequential.named_parameters()` zwraca pustą listę, a `Sequential.parameters(with_layer=True)` zgłasza `TypeError`, choć używają go amp/ i `GradientProcessor`. Wspólna waga dwóch warstw jest zwracana dwa razy. Nazwy z `ModuleList` mają postać `mlblock0..W`. Oba kontenery zwracają też parametry warstw z `trainable=False`. Zadanie: F2.1N. |
| K-262 | naprawione (`7a20f74`) | `nn/module.py:54–58,262–350`, `nn/layers/base_layer.py:130–137` | `repr` modelu zgłasza `AttributeError`, bo `Module` nie ma `extra_repr` ani `count_parameters`. `summary()` czyta nieistniejące `_modules`. `BaseLayer.count_parameters` liczy tylko W i b. Zadanie: F2.1N. |
| K-263 | naprawione (`7a20f74`) | `nn/layers/base_layer.py:79–97` | `load_state_dict` na warstwie bez wag zapisuje stan w `_pending_state`, ale nikt nie woła `apply_pending_state_if_any`. Pierwszy forward po cichu używa losowych wag. Zadanie: F2.1N. |
| K-264 | naprawione (`7a20f74`) | `nn/module.py:17–34`, `core/tensor/parameter.py:50–72` | `state_dict()` zwraca żywe tablice, więc zapisany stan zmienia się razem z wagami. Listy warstw zapisuje jako te same obiekty i po `load_state_dict` dwa modele współdzielą warstwy. Zadanie: F2.1N. |
| K-265 | otwarte częściowo | `nn/initializations/initializations.py:6`, `nn/layers/conv_nd.py:92`, `nn/layers/conv_transpose_nd.py:89`, `nn/layers/rnncell.py:50`, `nn/layers/grucell.py:49`, `nn/layers/lstmcell.py:52` | F2.2N (`07f318c`) liczy fan z układu `(out, in, *kernel)` według D-061. `Dense(400)` dla 100 wejść dostaje odchylenie He 0,141 zamiast 0,071. W sondzie dla sieci 784 → 256 → 10 zamiana wejść z wyjściami zwiększała stratę startową z ok. 3,2 do 20,3. Pozostałe wywołania wymagają dostosowania. Konwolucje przekazują `(G, out, in, *k)`, a transponowane `(G, in, out, *k)` → F3.3 i F3.7. Macierze wejściowe komórek RNN przekazują `(n_in, hs)` → F3.15. Do tego czasu skala jest gorsza niż przed F2.2N, bo `(n_in, hs)` pasowało do starej konwencji. Odchylenie He względem docelowego: RNN 32 → 256 z 1,00 na 0,35, `Conv` 3 → 64 z jądrem 3×3 z 0,21 na 0,12. Xavier w RNN jest symetryczny, więc domyślne `tanh` nie ucierpiało (przegląd F2.2N-C). |
| K-266 | naprawione (`07f318c`) | `nn/initializations/initializations.py:123,134,194` | Przekazywanie `uniform` aliasom zmieniało rozkład z nazwy lub dawało `TypeError`. Aliasy wybierają własny rozkład. `auto` rozpoznaje `relu6`, klucz `"None"` i Pythonowe `None`. `gain` skaluje wagi każdej metody. |
| K-267 | naprawione (`07f318c`) | `nn/activations/activations.py` (`sigmoid`, `swish`, `mish`, `softplus`, `elu`, `selu`) | Przepełnienie `exp` dawało iloczyn 0 · inf w backwardzie, a w `softplus` także inf w forwardzie. Aktywacje używają stabilnych `ops.sigmoid`, `ops.elu` i `ops.log_sigmoid`. Wartości i gradienty dla ±100 w float32 i ±1000 w float64 przeszły porównanie z PyTorchem. |
| K-268 | naprawione (`f71e81f`) | `nn/layers/dense.py:108–109,161–165` | Leniwa i ręczna inicjalizacja biorą liczbę cech z ostatniej osi. Dodatkowe osie są zachowane, a wejście o mniej niż dwóch osiach zgłasza `ValueError` także po inicjalizacji. |
| K-269 | otwarte częściowo | `nn/layers/dense.py:110–121`, `nn/transformer/transformer.py:81–82,95–96,107–108`, `train/models/nlp/bert.py:48,66–67` | Od F2.3N (`f71e81f`) własna inicjalizacja z `transpose_weight=True` zapisuje W w układzie (n_in, nodes) i forward liczy `A @ W`. Zadanie: F3.11 (`Transformer`), F7 (BERT). Projekcje Transformera i BERT muszą używać układu domyślnego i `A @ W.T` dla współdzielonego parametru embeddingu o kształcie (vocab, d). Współdzielenie ma zachować ten sam obiekt `Parameter`. Sam układ wag nie wystarczy. `Dense` tworzy parametry tylko przy `W is None`, więc po ręcznym wstawieniu wspólnej wagi `b`, `input_shape` i `output_shape` zostają `None`, mimo `bias=True` i bez ostrzeżenia (przegląd F2.3N-C, sprawdzone na samej `Dense`). |
| K-270 | otwarte częściowo | `nn/optim/optimizers/adan.py:45–50`, `qhadamw.py:42–46`, `ranger21.py:87–95`, `rmsprop.py:30–33`, `radamw.py` | `AdamW` włącza zanik w `c9b0d81` i zachowuje jawny wyłącznik. Poprzedni opis pozostałych klas był błędny (przegląd F2.5N-C). `Adan`, `QHAdamW`, `Ranger21` i `RMSProp` mają własny zanik w `step` i stosują go bez flagi. Dla `lr=0.1`, `weight_decay=0.5`, wagi 2,0 i zerowego gradientu dają 1,9. Z `enable_weight_decay=True` dają 1,805, bo `_apply_weight_decay` stosuje zanik drugi raz, a z `False` nadal 1,9. Własny zanik pomija wyłącznik, `decay_exempt` oraz ustawienia parametru i warstwy. Nie kopiować samej flagi z `AdamW`. Usunąć własny zanik, włączyć flagę w konstruktorze i wołać `_apply_weight_decay` przed krokiem. `RAdamW` nie stosuje zaniku, bo jego `step` jest urwany (K-297). Zadanie: F3.20 (`RMSProp`), F3.21 (`Adan`, `QHAdamW`, `Ranger21`). |
| K-271 | otwarte częściowo | Wywołania `_apply_weight_decay` w `nn/optim/optimizers/` | Zanik po aktualizacji dodaje składnik lr²·wd·u względem zaniku starych wag. `SGD`, `SGDMomentum`, `Adam` i `AdamW` wykonują poprawną kolejność od `c9b0d81`. F3.20–F3.22 obejmują 18 pozostałych klas: `AdaBound`, `AdaDelta`, `AdaFactor`, `AdaGrad`, `Adan`, `AdaNorm`, `LAMB`, `Lion`, `Muon`, `Nadam`, `QHAdam`, `QHAdamW`, `RAdam`, `Ranger`, `Ranger21`, `RMSProp`, `Shampoo` i `Sophia`. |
| K-272 | otwarte | `nn/optim/optimizers/base_optimizer.py:15–52` | `state_dict()` kopiuje głęboko słownik, którego kluczami są obiekty `Parameter`. Po wczytaniu klucze to inne obiekty, więc stan traci powiązanie z parametrami, w tym momenty i liczniki aktualizacji. Klucze powinny być nazwami parametrów. Zadanie: F4 (zapis i odczyt). |
| K-273 | naprawione (`c9b0d81`) | `nn/optim/optimizers/base_optimizer.py:150–160` | Słowniki z `model.parameters(with_layer=True)` były pomijane. `zero_grad` odczytuje z nich parametr i czyści gradient tak samo jak dla listy parametrów. |
| K-274 | naprawione (`f0b1fa9`) | `data/dataloader/utils.py:61–77` (`_to_tensor_tree`) | Domyślny typ tensora zmieniał etykiety int64 na float. Konwersja partii zachowuje dtype tablic i działa z CrossEntropy. |
| K-275 | naprawione (`f0b1fa9`) | `data/datasets/datasets.py:952`, `data/datasets/utils.py:42–98` | Kod MD5 znajdował się w napisie. Aktywna para pomocników obsługuje timeout i expected_md5 oraz podmienia plik dopiero po weryfikacji. |
| K-276 | naprawione (`f0b1fa9`) | `data/datasets/datasets.py` (19 loaderów), `data/datasets/utils.py:111` | Usunięto nieobsługiwany argument dtype w 19 wywołaniach ArrayDataset. Permutacje zbiorów na hoście tworzy NumPy. |
| K-277 | naprawione (`f0b1fa9`) | `data/dataloader/dataloader.py:15–60` | DataLoader sprawdza dodatni batch_size, uwzględnia drop_last w iteracji i długości oraz przelicza oś kanałów partii na oś próbki. |
| K-278 | naprawione (`f0b1fa9`) | `data/dataloader/dataloader.py:65,155` | Zamiast pobierać każdy indeks osobno, loader przenosi całą permutację CuPy na CPU raz na epokę. Pomiary w §1. |
| K-279 | naprawione (`a837b84`) | `train/scheduler_manager/scheduler_manager.py:14,19–20,38,43` | `auto_register_all` woła nieistniejące `model.layers()` i czyta `layer.optimizer.scheduler`, gdy `optimizer` jest None. `Trainer` nie daje się utworzyć. Zadanie: F2.6aN. |
| K-280 | naprawione (`a837b84`) | `train/gradient_processor/gradient_processor.py:32–39,136,190–198`, `train/trainer.py:115–124` | `process` zeruje licznik akumulacji, zanim `Trainer` zapyta `step_ready()`. Dla `accumulation_steps` równego 2 lub 3 optymalizator nie wykonuje żadnego kroku. Clipping działa na każdej partii, przed uśrednieniem. Szum i wypis statystyk liczą partie zamiast kroków. Kontrakt: D-064. Zadanie: F2.6aN. |
| K-281 | naprawione (`a837b84`) | `train/utils/utils.py:27–37` (`accuracy`) | Etykiety one-hot jako `Tensor` zgłaszają `AttributeError` (`argmax`). Dla map (B, C, H, W) wynik jest dzielony przez B, więc idealna predykcja 4 × 4 daje 16 zamiast 1. Zadanie: F2.6aN. |
| K-282 | naprawione (`04e39dc`) | `train/trainer.py:119–128` | Po odrzuceniu kroku przez NaN/inf gradienty nie są zerowane, więc NaN zostaje w nich na stałe. W próbie z 15 partiami, w tym 3 z NaN, wykonało się 0 kroków zamiast 12. Zadanie: F2.7N. |
| K-283 | naprawione (`04e39dc`) | `train/trainer.py:181` (`evaluate`) | `evaluate` zostawia model w trybie `eval`. Po pierwszej walidacji kolejne epoki uczą się bez dropoutu. W F2.7 potwierdzono to po tymczasowej poprawce K-257, także utratę trybu po wyjątku w walidacji. Zadanie: F2.7N. |
| K-284 | naprawione (`04e39dc`) | `train/trainer.py:98` | `train` zawsze przekazuje modelowi `return_activations` i `activations_mode`. Własny `Module` z `forward(self, x)` zgłasza `TypeError`. Zadanie: F2.7N. |
| K-285 | naprawione (`04e39dc`) | `train/trainer.py:181–196` | `evaluate` uśrednia straty partii bez wag. Dla 20 próbek w partiach po 8 daje 2,171 zamiast 2,088. Zadanie: F2.7N. |
| K-286 | otwarte | `train/trainer.py:202–203,233–234`, `train/callbacks/` | `Trainer` woła `on_batch_end` i `on_epoch_end` z innymi argumentami, niż przyjmują `EarlyStopping` i `ModelCheckpoint`, które nie mają też `on_batch_end`. `stop_training` nikt nie czyta. Zadanie: F4. |
| K-287 | naprawione (`cadad04`) | `core/tensor/ops.py:3598` (`_binary_cross_entropy_with_logits_impl`) | Cel (N,) staje się kolumną (N, 1) przed rozgłaszaniem przy wieloosiowych predykcjach, tak jak w BCE dla prawdopodobieństw. Dla logitów (N, 1) średnia obejmuje N sparowanych składników. Usunięto marker `xfail` po porównaniu wyniku i gradientu z PyTorchem. |
| K-288 | otwarte częściowo | Korekcja momentów w `nn/optim/optimizers/` | Wspólny licznik błędnie koryguje momenty parametrów, które pomijają kroki. Adam i AdamW używają liczby aktualizacji parametru od `c9b0d81`. F3.20–F3.22 obejmują pozostałe klasy: `AdaBound`, `AdaFactor`, `Adan`, `AdaNorm`, `LAMB`, `Muon`, `Nadam`, `QHAdam`, `QHAdamW`, `RAdam`, `RAdamW`, `Ranger`, `Ranger21`, `Shampoo` i `Sophia`. Korekta z F2.9: `AdaFactor`, `QHAdam`, `QHAdamW` i `Sophia` nie używają dziś licznika `t`, więc błędu w nich nie ma. Po K-375 i K-381 korekta się pojawi i też musi liczyć kroki osobno dla parametru. |
| K-289 | naprawione (`a837b84`) | `train/gradient_processor/gradient_processor.py:148–190` | Kontrola NaN/inf następuje po clippingu. Z polityką "zero" norma inf daje współczynnik 0, więc gradient [inf, 3, 4] z `clip_norm=1` staje się [0, 0, 0] zamiast [0, 0,6, 0,8]. Skończone elementy zeruje współczynnik, a inf · 0 daje NaN, który zeruje dopiero polityka. Zadanie: F2.6aN. |
| K-290 | naprawione (`a837b84`) | `utils/bar/bar.py:56,93–95` | `update` dzieli przez czas od początku epoki. `time.time()` ma na Windows krok ok. 15 ms, więc szybka pierwsza partia zgłasza `ZeroDivisionError` (1999 z 2000 prób). Bez znanej liczby partii średnie epoki są sumami. Zadanie: F2.6aN. |
| K-291 | otwarte | `nn/layers/maxpool2d.py:92–100` | Forward nie woła `initialize`, więc `n_H` i `n_W` są None i `MaxPool2D` zgłasza `TypeError`. Zadanie: F3.4. |
| K-292 | otwarte | `nn/layers/batchnorm.py:129` | `BatchNorm1D` dla wejścia (N, C) zgłasza błąd osi. `torch.nn.BatchNorm1d` przyjmuje (N, C) i (N, C, L). Zadanie: F3.5. |
| K-293 | otwarte | `nn/layers/instancenorm.py:15` | Liczba kanałów pochodzi z `input_shape[1]`, czyli z wysokości, zamiast z `input_shape[0]`. Zadanie: F3.8. |
| K-294 | otwarte | `nn/layers/embedding.py:20–26` | Dla indeksów (N, T) leniwa inicjalizacja czyta `input_shape[1]` i zgłasza `IndexError`. `padding_idx` nie ma wartości domyślnej. Zadanie: F3.9, razem z K-098. |
| K-295 | otwarte | `nn/layers/class_encoding.py:28` | Wywołanie `expand(batch, -1, -1)` nie pasuje do podpisu `Tensor.expand`, więc `ClassEncoding` zgłasza `TypeError`. Zadanie: F3.9. |
| K-296 | otwarte | `nn/layers/rnncell.py:44`, `lstmcell.py:45`, `grucell.py:42` | Komórki użyte samodzielnie nie inicjalizują wag w forwardzie i zgłaszają `AttributeError`. Zadanie: F3.15. |
| K-297 | otwarte | `nn/optim/optimizers/radamw.py` (koniec pliku) | `step` urywa się po policzeniu `v_hat`, więc `RAdamW` nigdy nie zmienia wag. Tak samo było w `pre-rework`. Zadanie: F3.20. |
| K-298 | otwarte | `nn/regularizers/l2.py:21`, `maxnorm.py:25` | `param ** 2` na `Parameter` zgłasza `TypeError`, bo `Parameter` nie ma operatorów. Potwierdzone dla `L2` i `ElasticNet`, dla `MaxNorm` z lektury. Zadanie: F3.25. |
| K-299 | otwarte | `nn/layers/conv_nd.py:191` | `Z.transpose(perm)` przekazuje krotkę do metody, która oczekuje osobnych osi (`TypeError`). Widoczne po obejściu K-060 i K-203. Dalej czeka K-162. Zadanie: F3.3. |
| K-300 | naprawione (`7a20f74`) | `nn/module.py:108–163`, `nn/container.py:23–24`, `nn/layers/base_layer.py:221–273` | Metody wyliczają i odczytują ścieżki różnymi sposobami. `Module.named_modules()` pomija bieżący moduł, `ModuleList.modules()` oddaje surową listę dzieci, a wyliczanie nie usuwa powtórzeń tego samego obiektu. Ścieżki kontenerów ujawniają nazwy `_layers` i `_modules`. `get_submodule("encoder.0")` próbuje odczytać atrybut `0` i zgłasza `AttributeError`. Zadanie F2.1N obejmuje nowe markery z F2.1. |
| K-301 | naprawione (`7a20f74`) | `nn/layers/base_layer.py:6`, `nn/module.py:256` | `BaseLayer` dziedziczy po `Stateful` i nie ma metody `summary()`. Samodzielna warstwa zgłasza `AttributeError` także bez podawania kształtu wejścia. Zadanie F2.1N obejmuje nowe markery z F2.1. |
| K-302 | otwarte | `nn/module.py:9–14,103–107` | `state_dict()` dla pary modułów, w której dziecko ma atrybut wskazujący na rodzica, kończy się `RecursionError`. Potwierdzone przed i po F2.1N. Przejście do zapisu nie pamięta odwiedzonych modułów. Zadanie: F4, zachowanie według D-065. |
| K-303 | naprawione (`fe772b2`) | `core/tensor/parameter.py:17–23` | `Parameter` utworzony w `no_grad()` mógł mieć `master.requires_grad=False` mimo `requires_grad=True`. `summary(input_shape=…)` i `Trainer.evaluate` przed uczeniem tworzyły przez to leniwe wagi bez gradientów. Konstruktor ustawia teraz flagę mastera bezwarunkowo według argumentu. |
| K-304 | otwarte | `nn/resblocks/base_resblock.py:36`, `preact_resblock.py:21`, `resnext_block.py:26`, `seres_block.py:26`, `nn/layers/class_encoding.py:13`, `train/models/vision/regnet.py:52` | Pozostałość po K-263. Odłożony stan stosuje się po `initialize()`, a bloki resztkowe tworzą `shortcut` w forwardzie i `ClassEncoding` używa `_initialize`. Po `load_state_dict` na leniwym bloku zostają losowe wagi, bez błędu. Potwierdzone na podklasie `BaseResBlock` z `Dense` i na `ClassEncoding`, dla pozostałych z lektury. Naprawa: `initialize` zamiast `_initialize`, a po `_make_shortcut` wywołanie `apply_pending_state_if_any()`. Zadanie: F3.9 (`ClassEncoding`), F3.17 (bloki), F7 (`RegNetBlock`). |
| K-305 | otwarte | `nn/layers/base_layer.py:120–127` | Warstwa z jednym Parameter z `__init__` i drugim tworzonym leniwie uchodzi za zainicjalizowaną, więc `load_state_dict` po cichu odrzuca stan drugiego. W repo nie ma dziś takiej klasy. Zadanie: F4, razem z kontrolą brakujących i nadmiarowych kluczy. |
| K-306 | naprawione (`fe772b2`) | `nn/module.py:46–73,134–145` | Wczytanie stanu o innej długości mogło wstawić do sekwencji słowniki lub usunąć warstwy. Teraz sekwencje modułów i parametrów wymagają zgodnej długości przed zmianą elementów. Wczytanie stanu modułu do atrybutu `None` zgłasza `ValueError` z nazwą atrybutu. |
| K-307 | naprawione (`fe772b2`) | `nn/layers/base_layer.py:150–160`, `nn/module.py:159–169` | `repr` warstwy złożonej pomijał dzieci. Kod formatujący drzewo modułów jest wspólny dla `BaseLayer` i `Module`, dzięki czemu `ModuleList` i inne warstwy złożone pokazują ścieżki oraz klasy dzieci. |
| K-308 | naprawione (`fe772b2`) | `nn/container.py:55–60` | `SharedBlock(Sequential(...))` zgłaszał `AttributeError`, bo `Module` nie ma `trainable`. Blok bez tej flagi jest domyślnie uczący się. |
| K-309 | naprawione (`fe772b2`) | `nn/module.py:175–192` | Dotychczas przejście po członkach kończyło się na pierwszej liście lub krotce. `_named_members` odczytuje teraz zagnieżdżone sekwencje. Inspekcja używa tych samych ścieżek do modułów co `get_submodule`, a parametry są zbierane pod odpowiadającymi im nazwami. |
| K-310 | naprawione (`07f318c`) | `nn/activations/__init__.py:8,26` | Dodano import i wpis w `__all__`, więc `relu6` jest dostępne bezpośrednio z pakietu. |
| K-311 | naprawione (`07f318c`) | `nn/initializations/initializations.py:194` | Własny inicjalizator `init(shape)` dostawał nieobsługiwane `uniform=`. Wywołanie przekazuje kształt, a `initialize_weights` stosuje `gain` do wyniku. |
| K-312 | naprawione (`07f318c`) | `nn/initializations/initializations.py:152,194` | `'ORTHOGONAL'` rozpoznawało funkcję, ale wybór argumentów zależał od pisowni i przekazywał nieobsługiwane `uniform=`. Dyspozycja używa zwróconej funkcji po rozpoznaniu nazwy. |
| K-313 | otwarte | `core/tensor/ops.py:886–894`, `nn/activations/activations.py:231` | Dla ujemnego wejścia `x ** 3` wylicza pochodną po stałym wykładniku przez `log(x)`. Przy domyślnym NumPy daje ostrzeżenie znane z K-111, a w `np.errstate(invalid="raise")` przerywa backward, np. `gelu(Tensor([-3.0, 0.4], requires_grad=True)).sum().backward()` na CPU. Potwierdzone w F2.2N. Zadanie: F3.2. |
| K-314 | naprawione (`72a0347`) | `nn/activations/activations.py:59,84,164,186,208,237,278` | Wywołania hooków na krokach pośrednich naruszały D-045, np. hook `out * 0.5` dawał w `swish` łączne skalowanie przez 0,25. Kroki pośrednie działają w `_suppress_activation_hooks()`, a `_apply_activation_hooks(out, x)` wywołuje hooki po przypisaniu docelowego `grad_fn`, również w `relu6`. |
| K-315 | naprawione (`72a0347`) | `nn/initializations/initializations.py:114,229` | Skalar `np.float64` w `gain` promował wagi float32 do float64. `Orthogonal` i `initialize_weights` skalują wagi przez `float(gain)`, co zachowuje ich typ zmiennoprzecinkowy. |
| K-316 | naprawione (`72a0347`) | `nn/activations/activations.py:77–80` | `backend.xp` tworzył `alpha` na GPU także dla wejścia CPU. `leaky_relu` mnoży przez skalar Pythona, a operacja tensorowa dobiera urządzenie do wejścia. |
| K-317 | naprawione (`f71e81f`) | `nn/layers/dense.py:129–130` | `initialize` zapisuje kształt wejścia bez partii i zastępuje ostatnią oś przez `nodes` w `output_shape`. |
| K-318 | naprawione (`f71e81f`) | `nn/layers/dense.py:79–81` | `get_activation` akceptuje `None` jako aktywację liniową i przyjmuje funkcje. Z własną aktywacją i `w_init='auto'` wybierany jest inicjalizator Xavier. |
| K-319 | naprawione (`f71e81f`) | `nn/layers/dense.py:60–62,86` | Walidacja akceptuje dodatnie `numbers.Integral`, w tym `np.int64`. Liczba jednostek jest zapisywana jako `int`. |
| K-320 | naprawione (`f71e81f`) | `nn/layers/dense.py:81,110–118` | `get_initialization` akceptuje własny inicjalizator, a `initialize_weights` przekazuje mu kształt (nodes, n_in) i stosuje `gain`. |
| K-321 | naprawione (`f71e81f`) | `nn/layers/dropout.py:34–35` | Konstruktor dopuszcza `keep_prob=1`. W zwykłym forwardzie bez hooków operacja zwraca wejście z zachowanym grafem. |
| K-322 | naprawione (`f71e81f`) | `nn/layers/flatten.py:37–38,50` | `initialize` i forward używają iloczynu rozmiarów wszystkich osi cech. Wcześniej metadane zakładały dokładnie trzy takie osie. |
| K-323 | naprawione (`f71e81f`) | `nn/layers/activation.py:32–35` | Konstruktor korzysta z `get_activation`, więc przyjmuje własną funkcję `Tensor → Tensor`. |
| K-324 | naprawione (`f71e81f`) | `nn/layers/relu.py:30–37` | Kształt wyjściowy jest równy kształtowi cech wejścia przy dowolnej liczbie osi. Metadane C, H, W są dostępne dla wejść o trzech osiach cech. |
| K-325 | naprawione (`60f2959`) | `nn/layers/dropout.py:37`, `core/tensor/ops.py:3923` | Tablica `keep_prob` w `backend.DTYPE` powodowała `TypeError` dla tensora CPU przy aktywnym GPU, promowała typ wyniku poza `autocast` i nadpisywała konfigurację przy wczytaniu stanu. `float(keep_prob)` pozwala operacji dobrać urządzenie i typ do wejścia. Nowy `state_dict()` nie zawiera `keep_prob`, a wczytanie tego klucza ze starego stanu zachowuje ustawienie warstwy. Odłożony stary klucz opisuje K-328. Zadanie: F2.3aN (Z-056, Z-057). |
| K-326 | naprawione (`60f2959`) | `nn/layers/base_layer.py:116–145` | Dawny bias `(nodes, 1)` dodawał wartości według próbek (K-199). Po transpozycji przy wczytaniu te same wartości były przypisane do jednostek. Usunięto konwersję z `Dense`. Wspólna metoda zgłasza `ValueError` o kształcie, dla leniwej warstwy przy pierwszej inicjalizacji. Zadanie: F2.3aN. |
| K-327 | naprawione (`60f2959`) | `nn/layers/dense.py:65–89`, `nn/layers/dropout.py:32–37` | Walidacja odrzucała `np.float32` i `np.float16` w `keep_prob` i `gain`. `np.float64` w `keep_prob` promowało wynik `Dense` z float32 do float64. Walidacja przez `numbers.Real` przyjmuje te skalary, a zapis jako `float` zachowuje typ wyniku. Zadanie: F2.3aN. |
| K-328 | otwarte | `nn/layers/base_layer.py:107,129–130` | `BaseLayer` odkłada nadmiarowe klucze wczytane do warstwy bez parametrów. Po wczytaniu starego stanu `Dropout` ponowny zapis przed `initialize()` zachowuje odłożony klucz `keep_prob`. Próba z wartością 0,8 w stanie i 0,5 w konstruktorze potwierdziła ustawienie 0,5 oraz zniknięcie odłożonego klucza po `initialize()`. Do uwzględnienia przy sprawdzaniu nadmiarowych kluczy w F4. |
| K-329 | naprawione (`cadad04`) | `nn/loss/loss.py:283` (`MeanSquaredError`) | Docstring MSE opisuje bezpośrednie odejmowanie wartości z rozgłaszaniem, redukcję do średniej oraz gradient obu argumentów. |
| K-330 | naprawione (`c9b0d81`) | `nn/optim/optimizers/base_optimizer.py:91–95` | Mnożenie obu skal łamało priorytet z docstringa. Skala parametru różna od domyślnego 1,0 ma pierwszeństwo przed skalą warstwy. |
| K-331 | naprawione (`c9b0d81`) | `nn/optim/optimizers/base_optimizer.py:135–137` | Skalowanie `wd` w miejscu mutowało współdzielony współczynnik zaniku. Obie skale mnożą lokalną wartość, dzięki czemu kolejny parametr używa swojego współczynnika. |
| K-332 | otwarte częściowo | `nn/optim/optimizers/` (np. `adagrad.py:17`, `ranger.py:27`) | `custom_optim.step([param])` gubi warstwę, więc delegowany optymalizator ignoruje jej `decay_exempt`, `weight_decay`, `weight_decay_scale`, `lr_scale` i `base_lr`. `frozen` jest sprawdzane wcześniej przez `_iter_params`. Przed naprawą warstwa z `decay_exempt=True` i własnym `AdamW(0.1, weight_decay=0.5)` zmieniała wagę 2,0 na 1,9 przy zerowym gradiencie. F2.5aN (`c104ef7`) przekazuje `{"param": param, "layer": layer}` w `SGD`, `SGDMomentum`, `Adam` i `AdamW`. Pozostałe 19 klas nadal wywołuje `custom_optim.step([param])`. W F3.20–F3.22 przekazać deskryptor warstwy i dodać testy obu wariantów delegowania, do optymalizatora parametru i do optymalizatora warstwy. |
| K-333 | otwarte | `nn/optim/optimizers/ranger.py:56`, `ranger21.py:92` | `data = state["slow"].copy()` zmienia tylko zmienną lokalną, więc Lookahead nigdy nie zapisuje wolnych wag do parametru. Po synchronizacji w 6. kroku (waga 2,0, gradient 1, `lr=0.1`) `Ranger` ma wagę 1,596 przy wolnej wadze 1,798. Potrzebny zapis w miejscu `data[...] = state["slow"]`. Zadanie: F3.21. |
| K-334 | naprawione (`c104ef7`) | `nn/optim/optimizers/adam.py:62–70`, `adamw.py:56–63` | `state.get("step", 0)` ukrywało brak licznika i wznawiało korekcję obciążenia od pierwszego kroku mimo nagromadzonych momentów. Po 10 krokach z `lr=0.1` i gradientem 1 dawało to następny krok ok. 0,21 zamiast 0,1. Nowy stan zaczyna od `"step": 0`, a istniejący stan z momentami bez licznika zgłasza `KeyError('step')`. Wczytywanie stanu optymalizatora opisuje K-272 (F4). |
| K-335 | naprawione (`f0b1fa9`) | `data/dataloader/utils.py:215` | Statystyki dopuszczają próbki (D,), z jedną obserwacją każdej cechy na wiersz. |
| K-336 | naprawione (`f0b1fa9`) | `data/dataloader/datasets.py:136` | DictDataset wywołuje _is_np_scalar(v), więc napisy i None pozostają metadanymi. |
| K-337 | naprawione (`f0b1fa9`) | `data/dataloader/datasets.py:71–72` | ArrayDataset i analogiczne konwersje par przekazują typy danych przy tworzeniu tensorów przed collate. |
| K-338 | naprawione (`a837b84`) | `train/gradient_processor/gradient_processor.py:22,54–69,186–189` | Nieznana polityka NaN/inf jest pomijana przez wszystkie gałęzie i krok z NaN zostaje przyjęty. Wymagany ValueError. F2.6aN. |
| K-339 | naprawione (`a837b84`) | `train/scheduler_manager/scheduler_manager.py:16,21,26,36,41` | Każde źródło dopisuje scheduler bez sprawdzenia tożsamości. Po obejściu K-279 na kopii wspólna atrapa przypięta w pięciu miejscach trafia do listy pięć razy, więc jeden krok wywoła ją wielokrotnie. F2.6aN. |
| K-340 | naprawione (`a837b84`) | `utils/loggers/history.py:95–102` | `History.to_json` konwertuje tablice, ale skalar `np.float32` ze średniej pozostaje bez konwersji i `json.dump` zgłasza TypeError. CSV oraz oba formaty dla wyniku średniej CuPy przechodzą. F2.6aN. |
| K-341 | naprawione (F2.6b, `646f4e5` + 1) | `train/gradient_processor/gradient_processor.py:165,78,205` | Dla gradientu 0-d w NumPy `p.grad / count` zwraca skalar `np.float32` zamiast tablicy. Przy co najmniej dwóch partiach polityka „zero” z inf zgłasza `TypeError`, a `clip_norm` zmienia typ na float64. `xp.clip` zwraca skalar także dla jednej partii. Dwa pierwsze objawy to regresja z `a837b84`. Na GPU problem nie występuje. Warstwy biblioteki nie mają parametrów 0-d, ale własny `Module` może je mieć (np. uczona temperatura). Sprawdzona próba: `xp.asarray(p.grad / count)` i `xp.clip(..., out=p.grad)`. Zadanie: F2.6b. |
| K-342 | naprawione (F2.6b, `646f4e5` + 1) | `train/gradient_processor/gradient_processor.py:37–42`, `train/trainer.py:31–40` | Politykę NaN/inf, szum i EMA procesor odczytuje raz, w konstruktorze, a pozostałe opcje przy każdym użyciu. `Trainer` sam tworzy słownik i procesor, więc późniejsze `trainer.gradient_options["nan_inf_policy"] = "zero"` jest po cichu ignorowane. Z nieznaną polityką i `grad_noise_std=1.0` nie było błędu, a wagi były identyczne jak bez opcji. Starsze niż F2.6aN. Sprawdzona próba: odczyt opcji w chwili użycia. Zadanie: F2.6b. |
| K-343 | naprawione (F2.6b, `646f4e5` + 1) | `train/utils/utils.py:38–42` (`accuracy`) | Indeksy klas o kształcie (B, 1) rozgłaszają się z predykcjami (B,) do (B, B). Dla etykiet [1, 0, 1, 2] i predykcji samych jedynek wynik to 2,0 zamiast 0,5. Mapy z etykietami (B, 1, H, W) też dają wynik powyżej 1. Przed `a837b84` kolumna dawała błędne 0,0. `CrossEntropy` odrzuca kształt (B, 1), więc z tą stratą `Trainer` tu nie dojdzie. Potrzebny `ValueError` przy niezgodnych kształtach. Zadanie: F2.6b. |
| K-344 | naprawione (F2.6b, `646f4e5` + 1) | `train/gradient_processor/gradient_processor.py:158–161` | `process()` bez wcześniejszego `accumulate()` po cichu zwraca False. Kod napisany pod API sprzed `a837b84` przestaje się uczyć bez komunikatu, a docstring opisuje False tylko jako odrzucone gradienty. Potrzebny `RuntimeError`. Zadanie: F2.6b. |
| K-345 | naprawione (F2.6b, `646f4e5` + 1) | `train/gradient_processor/gradient_processor.py:104–112` | Przy polityce „warn” jeden NaN lub inf trwale psuje `grad_norm_ema` i `grad_norm_var`, także po kolejnych poprawnych krokach. Starsze niż F2.6aN. Pomijać normę, która nie jest skończona. Zadanie: F2.6b. |
| K-346 | naprawione (`04e39dc`) | `train/trainer.py:84,121–129` | `train` wymaga `len(train_loader)`, więc `DataLoader(GeneratorDataset(...))` bez podanej długości zgłasza `TypeError` przed pierwszą partią. Koniec niepełnej grupy zależy też od tej długości. Na kopii sprawdzono przekazanie `None` do paska przy braku długości oraz krok po wyczerpaniu iteratora, jeśli zostały zebrane gradienty. Pięć partii z akumulacją 2 daje trzy kroki na epokę i poprawne średnie historii. Zadanie: F2.7N. |
| K-347 | naprawione (F2.8a, `c222580` + 1) | `train/trainer.py:161–208` | (Zakres rozszerzony w F2.7N-C.) Ten sam skutek daje wyjątek w funkcji straty i w hooku `on_batch_end`. Przerwanie między `backward` a `accumulate()`, np. Ctrl+C, zostawia gradient także przy akumulacji 1. Przy AMP zostaje włączone skalowanie straty. Sprawdzona próba: `except BaseException` wokół pętli partii czyści licznik, skalowanie i gradienty, potem zgłasza wyjątek dalej. Pierwotny opis: wyjątek loadera po `backward` w niepełnej grupie przerywa pętlę przed krokiem. Ponowne `train()` wykorzystuje pozostawione gradienty i licznik. Sonda CPU, waga 1, SGD z lr 0,125, akumulacja 2. Po pierwszej partii z gradientem 2 iterator zgłasza `RuntimeError`. Ponowienie na gradientach 2 i 6 daje dwa kroki i wagę 0 zamiast jednego kroku i wagi 0,5. Zadanie: F2.8a (Z-061). |
| K-348 | naprawione (F2.8a, `c222580` + 1) | `train/trainer.py:107–110`, `train/gradient_processor/gradient_processor.py:186` | Nieznana `nan_inf_policy` wpisana po utworzeniu `Trainer` zgłasza `ValueError` w `process`, przed wyzerowaniem licznika. `finally` w `_optimizer_step` czyści gradienty i skalowanie, ale nie licznik. Po poprawieniu opcji pierwsza grupa jest dzielona przez złą liczbę partii, bez komunikatu. Przy akumulacji 1, wadze 1, lr 0,125 i gradientach 2 i 6 waga wynosi 0,125 zamiast 0. Powstało w `04e39dc`, niezgodne z D-068. Zadanie: F2.8a. |
| K-349 | naprawione (F2.8a, `c222580` + 1) | `train/trainer.py:152–155,207–226` | Wyczerpany iterator jako `train_loader` zapisuje kolejne epoki ze stratą 0,0 i accuracy 0,0 oraz zwiększa `trained_epochs`. Przed K-346 był tu `TypeError`. Tak samo działa pusty loader. Epoka bez partii powinna zgłosić `ValueError`. Zadanie: F2.8a. |
| K-350 | otwarte | `core/tensor/ops.py:3184` (`_relu_impl`), `ops.py:1393` (`_extreme_reduction`: `max`, `min`) | Pochodna mnoży gradient przez maskę, więc inf · 0 = NaN w pozycjach, które nie biorą udziału w wyniku. `torch.relu`, `torch.max(x, dim)` i `torch.min(x, dim)` dają tam 0. `torch.amax` i `torch.amin` dają NaN, więc nie są tu wyrocznią (F2.9). Przy AMP i skali bliskiej przepełnieniu float16 `Trainer` odrzuca przez to kroki przyjmowane przez `GradScaler`, np. 19 z 400 losowych gradientów sieci Dense(relu) → Dense. Skala potem spada, więc trening trwa dalej. `clip`, `maximum`, `minimum`, `where` i `relu6` są poprawne. Sprawdzona próba dla ReLU: `xp.where(data > 0, grad_out, 0)` z zachowaniem typu. Zadanie: F3.2. |
| K-351 | otwarte | `nn/resblocks/preact_resblock.py:44`, `resnext_block.py:58`, `seres_block.py:60`, `core/tensor/utils.py:1455` (`RecurrentDropout`) | Wybierają float16 według samej flagi `MIXED_PRECISION`, także bez aktywnego `autocast`, wbrew D-062. `RecurrentDropout` potwierdzony: maska i współczynnik są w float16, więc 1/0,9 wynosi 1,1113. Bloki z lektury, bo ich forward zatrzymuje K-060. Zadanie: F3.15 (`RecurrentDropout`) i F3.17 (bloki). |
| K-352 | otwarte | `nn/optim/lr_finder/lr_finder.py:73,97` | `find()` ustawia `learning_rate` jako `float`, a `load_state_dict` czyta z niego `.dtype`, więc każde wywołanie kończy się `AttributeError` i nie przywraca ustawień optymalizatora. Przypisywać tablicę w `backend.DTYPE`. Zadanie: F3.24, razem z K-254. |
| K-353 | naprawione (F2.8a, `c222580` + 1) | `core/tensor/parameter.py:10`, `train/trainer.py:112–120` | Docstring `Parameter` mówi o FP16 „only with mixed precision” zamiast wewnątrz aktywnego `autocast` (D-062). `train` nie podaje, że przy AMP NaN/inf odrzuca grupę niezależnie od `nan_inf_policy`, także przy „zero” i „warn”. Zadanie: F2.8a. |
| K-354 | otwarte | `core/tensor/tensor.py` (`backward`) | Domknięcie `_backward` trzyma wynik operacji, a wynik trzyma domknięcie, więc cały graf zostaje w pamięci do odśmiecania. Na GPU pamięć małej CNN z partią 16 rosła ze 137 do 627 MiB w 6 krokach, a z partią 128 zajęła ok. 5,8 GB i trening stanął. Próba: po `_backpropagate(grad)` wyzerować `_prev` i `_backward` tensorów niebędących liśćmi, z 1047 testów padło 5 świadomych podwójnych przebiegów (D-070). Zadanie: F3.1. |
| K-355 | otwarte | `nn/layers/conv_nd.py`, `conv_transpose_nd.py`, `maxpool2d.py`, `averagepool2d.py`, `patch_embedding.py` | Rozmiar wyjścia jest liczony raz, przy inicjalizacji. Następne wejście o innym rozmiarze zgłasza `ValueError`. Wagi od rozmiaru nie zależą, więc powinno działać, jak w PyTorchu. Zadanie: F3.3, F3.4, F3.7, F3.9 (`PatchEmbedding`). |
| K-356 | otwarte | `nn/layers/conv_nd.py:106–114`, `maxpool2d.py`, `averagepool2d.py` | `padding="same"` przy stride > 1 zachowuje rozmiar zamiast go dzielić, dla jąder parzystych daje n − 1, a pooling liczy padding tylko z wysokości. Bloki ResNet z `strides=2` mają przez to niezgodne gałęzie. Kontrakt: D-071. Zadanie: F3.3, F3.4. |
| K-357 | otwarte | `nn/layers/maxpool2d.py`, `averagepool2d.py` | Kolumny z `im2col` mają układ `(C·k·k, pozycje·N)`, a warstwy robią `reshape(k·k, C, -1)`. Wynik miesza wartości różnych kanałów. Poprawnie `reshape(C, k·k, -1)` i redukcja po osi 1. Zadanie: F3.4. |
| K-358 | otwarte | `nn/layers/maxpool2d.py` | Dopełnia zerami zamiast −inf, więc dla ujemnych wartości na brzegu zwraca 0. Zadanie: F3.4. |
| K-359 | otwarte | `nn/layers/conv_nd.py:35` | Konwolucje odrzucają `activation=None` i obiekt wywoływalny, które `Dense` przyjmuje. Zadanie: F3.3. |
| K-360 | otwarte | `nn/layers/conv_transpose_nd.py:186–203` | Podklasy przekazują `bias` pozycyjnie w miejsce `dilation`, więc `bias=False` ustawia dylatację, a bias zostaje. Argumentu `dilation` w podklasach nie ma. Zadanie: F3.7. |
| K-361 | otwarte | `nn/layers/batchnorm.py` (`initialize`) | `output_shape = input_shape[1:]` gubi kanały. Zadanie: F3.5. |
| K-362 | otwarte | `nn/layers/batchnorm.py`, `batchnorm1d.py`, `batchnorm2d.py`, `batchnorm3d.py` | `running_var` zapisuje wariancję obciążoną, domyślny `epsilon` to 1e-3 zamiast 1e-5, a `zero_init` nie jest dostępne w podklasach. Kontrakt: D-073. Zadanie: F3.5. |
| K-363 | otwarte | `nn/layers/groupnorm.py:13–16` | Liczba kanałów pochodzi z `input_shape[1]`, czyli z wysokości, zamiast z `input_shape[0]` (jak K-293). Zadanie: F3.8. |
| K-364 | otwarte | `nn/layers/rmsnorm.py` | Forward sprawdza `self.b is None`, a warstwa nie ma `b`, więc tworzy wagę od nowa w każdym wywołaniu i niczego się nie uczy. Ignoruje też epsilon (NaN dla zer) i `normalize_shape` przy wyborze osi. Zadanie: F3.8. |
| K-365 | otwarte | `nn/layers/layernorm.py:13–16` | Domyślnie normalizuje po wszystkich osiach poza partią. Waga zależy od długości sekwencji, a pozycja t widzi przyszłe pozycje. Dotyczy też `PatchEmbedding`, `ConvPatchEmbedding`, `PatchMerging`, ViT i Swin. Kontrakt: D-073. Zadanie: F3.8. |
| K-366 | otwarte | `nn/layers/layernorm.py`, `groupnorm.py`, `instancenorm.py`, `rmsnorm.py`, `embedding.py`, `positional_encoding.py`, `class_encoding.py` | Brak `_apply_param_settings`, więc `frozen`, `decay_exempt`, `lr_scale` i inne ustawienia warstwy nie docierają do wag (częściowo z lektury). Zadanie: F3.8, F3.9. |
| K-367 | otwarte | `nn/layers/positional_encoding.py:12–14` | Nieznany tryb nie zgłasza błędu i wyłącza kodowanie. Sekwencja dłuższa niż `max_len` kończy się surowym błędem kształtu. Zadanie: F3.9. |
| K-368 | otwarte | `nn/layers/reshape.py:13`, `leaky_relu.py:16` | `initialize` przyjmuje tylko wejście (C, H, W). Dla (N, d) i (N, T, d) zgłasza `ValueError`. Zadanie: F3.9. |
| K-369 | otwarte | `nn/layers/recurrent_base.py:113` | Stan podany jawnie jest traktowany jak jeden tensor, więc `LSTM` nie przyjmuje `(h, c)`. Zadanie: F3.15. |
| K-370 | otwarte | `nn/layers/recurrent_base.py`, `convlstm.py` | `x_cache` i `h_cache` zostają w warstwie i trafiają do `state_dict`. Trzymają graf i pamięć poprzedniej partii. Zadanie: F3.15. |
| K-371 | otwarte | `core/tensor/utils.py` (`RecurrentDropout`) | `keep_prob=0` wyłącza dropout, a wartości < 0 i > 1 są przyjmowane bez błędu. Zadanie: F3.15. |
| K-372 | otwarte | `nn/layers/lstmcell.py`, `grucell.py` | Argument `activation` jest przyjmowany i ignorowany. Zadanie: F3.15. |
| K-373 | otwarte | `nn/loss/loss.py`, `nn/loss/__init__.py` | Docstringi nie opisują tego, co liczy kod (MAE z indeksami klas, KL z epsilonem, Triplet ze znormalizowanym kwadratem odległości), Dice, BCEDice i IoU nie mają docstringów, a `IoU` nie jest eksportowane. Zadanie: F3.16. |
| K-374 | otwarte | `nn/optim/optimizers/adan.py` | W pierwszym kroku różnica gradientów równa się całemu gradientowi zamiast 0, a drugi moment liczy się z g² zamiast (g + β2·Δg)² (β2 jako współczynnik zachowania). Zadanie: F3.21. |
| K-375 | otwarte | `nn/optim/optimizers/qhadam.py`, `qhadamw.py` | Brak korekty obciążenia momentów. Dla ν1 = ν2 = 1 wynik różni się od `Adam`. Zadanie: F3.21. |
| K-376 | otwarte | `nn/optim/optimizers/nadam.py` | Liczy uproszczoną wersję bez harmonogramu momentum, inną niż `torch.optim.NAdam`. Zadanie: F3.20. |
| K-377 | otwarte | `nn/optim/optimizers/adabound.py` | Korekta obciążenia i obcinanie kroku są w innej kolejności niż w oficjalnej implementacji. Zadanie: F3.20. |
| K-378 | otwarte | `nn/optim/optimizers/lion.py` | Do stanu trafia β2·(β1·m + (1 − β1)·g) zamiast β2·m + (1 − β2)·g. Zadanie: F3.21. |
| K-379 | otwarte | `nn/optim/optimizers/sophia.py` | Obcina hesjan (`min(h, ρ)`) zamiast kroku, więc krok dla małego h jest nieograniczony, a dla dużego h za duży. Zadanie: F3.22. |
| K-380 | otwarte | `nn/optim/optimizers/muon.py` | To wariant Adama z dzieleniem przez drugi moment. Nie ma ortogonalizacji, która definiuje Muon. Napisać od nowa (D-072). Zadanie: F3.22. |
| K-381 | otwarte | `nn/optim/optimizers/adafactor.py` | Stałe β2 zamiast zależnego od kroku i brak obcinania aktualizacji według RMS. Widoczne po K-222. Zadanie: F3.22. |
| K-382 | otwarte | `nn/optim/optimizers/shampoo.py` | Wykładnik −1/2 zamiast −1/(2k) (dla macierzy −1/4) i średnia krocząca zamiast sumy macierzy gradientów. Zadanie: F3.22. |
| K-383 | otwarte | `nn/optim/optimizers/radam.py`, `radamw.py`, `ranger.py`, `ranger21.py` | Próg rektyfikacji ρ_t > 4, a w `torch.optim.RAdam` ρ_t > 5. Zadanie: F3.20, F3.21. |
| K-384 | otwarte | `train/scheduler_manager/scheduler_manager.py:63–73`, `nn/optim/schedulers/cyclic_lr.py`, `reduce_lr_on_plateau.py`, `adas.py` | Manager zna tryby `epoch` i `batch`, a schedulery krokowe mają `step`, więc nigdy nie są wołane. `CyclicLR` i `ReduceLROnPlateau` nadpisują `mode` swoim argumentem, z tym samym skutkiem. `ReduceLROnPlateau` i `AdaS` nie dostają metryki, a `AdaS` przyjmuje numer epoki za stratę. Kontrakt: D-075. Zadanie: F3.23, F3.24. |
| K-385 | otwarte | `train/trainer.py:169` | `Trainer` podaje indeks partii w epoce, więc po naprawie K-384 `OneCycleLR` zaczynałby od nowa co epokę. Zadanie: F3.24. |
| K-386 | otwarte | `train/trainer.py:161`, `nn/optim/schedulers/` (rozgrzewki, `noam.py`) | Numer epoki 0 daje LR = 0, więc przez całą pierwszą epokę wagi się nie zmieniają. `Noam` w kroku 0 zgłasza `ZeroDivisionError`. Zadanie: F3.23, F3.24. |
| K-387 | otwarte | `nn/optim/schedulers/exponential_warmup.py`, `slanted_triangular_lr.py`, `flat_annealing.py`, `warm_cosine_annealing.py` | Po `max_epochs` postęp przekracza 1. Dwa pierwsze dają wtedy ujemny LR, a dwa następne znowu go zwiększają. Zadanie: F3.23. |
| K-388 | otwarte | `nn/optim/schedulers/tanh_decay.py` | Na końcu harmonogramu LR ma 50% wartości bazowej zamiast `min_value`. Zadanie: F3.23. |
| K-389 | otwarte | `nn/optim/schedulers/noam_warm_cosine.py` | Po rozgrzewce cosinus mnoży wartość, która dalej rośnie z numerem kroku, więc LR najpierw rośnie powyżej szczytu. Zadanie: F3.23. |
| K-390 | otwarte | `nn/optim/schedulers/onecycle_lr.py` | W drugiej fazie momentum spada, zamiast wracać do maksimum. Scheduler szuka atrybutu `momentum`, a optymalizatory mają `beta` lub `beta1`. Zadanie: F3.23. |
| K-391 | otwarte | `nn/optim/schedulers/adas.py` | Gorsza strata przed wyczerpaniem `patience` zgłasza `UnboundLocalError`. Zmiany liczą się zawsze od wartości początkowej, więc nie kumulują się. Zadanie: F3.23. |
| K-392 | otwarte | `nn/optim/schedulers/reduce_lr_on_plateau.py` | `cooldown` trwa o jedną epokę krócej niż w PyTorchu. Zadanie: F3.23. |
| K-393 | otwarte | `nn/optim/schedulers/gradual_warmup.py` | Przy domyślnym `multiplier=1` LR jest stały, choć docstring obiecuje rozgrzewkę do wartości bazowej. Zadanie: F3.23. |
| K-394 | otwarte | `nn/optim/lr_finder/lr_finder.py` | Model bez utworzonych wag nie odzyskuje stanu po `find()`, bo zapisany stan jest pusty. Zmieniony zostaje też `learning_rate`. Zadanie: F3.24. |
| K-395 | otwarte | `nn/regularizers/maxnorm.py` | `project` zwraca nowy tensor, nikt go nie woła i wagi się nie zmieniają. Zadanie: F3.25. |
| K-396 | otwarte | `nn/regularizers/group_lasso.py` | Klasa jest kopią `GradientHook` i nie liczy kary grupowej (z lektury). Zadanie: F3.25. |
| K-397 | otwarte | `nn/regularizers/fisher_logit_trace.py:19`, `sharpness_aware.py:26` | Konstruktory nie wołają `super().__init__`. `SharpnessAware` nie daje też gradientu. Zadanie: F3.25. |
| K-398 | otwarte | `nn/regularizers/activity.py`, `noise.py`, `contractive.py`, `activation_hook.py`, `fisher_logit_trace.py` | Czytają `layer.A`, którego żadna warstwa nie ustawia, więc kara jest zawsze równa 0, bez ostrzeżenia. Zadanie: F4 (D-077). |
| K-399 | otwarte | `nn/normalization/weightnorm.py:13–16` | Norma liczona jest wzdłuż osi `dim` zamiast po wszystkich pozostałych. Osobny parametr `v` nie dostaje gradientu, bo jego rolę pełni waga warstwy. Zadanie: F3.26. |
| K-400 | otwarte | `nn/normalization/spectralnorm.py`, `nn/layers/spectralnorm.py` | Dla wagi konwolucji `(G, out, in, *k)` wektor u ma kształt (1, 1). Warstwa-wrapper zgłasza `ValueError` przez niezgodny układ u i woła opakowaną warstwę dwa razy. Zadanie: F3.26. |
| K-401 | otwarte | `nn/resblocks/bottleneck_resblock.py`, `base_resblock.py` | `expansion` zostaje nadpisane na 1, więc blok nie rozszerza kanałów. `shortcut` nie ma normalizacji, inaczej niż w ResNet. Zadanie: F3.17. |
| K-402 | otwarte | `nn/inception/inception_v2_block.py`, `inception_resnet_block.py`, `inception_resnext_block.py` | Konstruktory podają bazie listę gałęzi i `norm_layer`, których ona nie przyjmuje (`TypeError`), i ustawiają atrybuty przed `super().__init__`. Zadanie: F3.18. |
| K-403 | otwarte | `nn/deepsupervision/auxiliary_classifier.py`, `deepsupervision.py` | `AuxiliaryClassifier` nie ma `__call__`, więc strata pomocnicza zgłasza błąd. Parametry głowic nie trafiają do optymalizatora, a `global_weight` jest ignorowane. Zadanie: F3.18. |
| K-404 | otwarte | `nn/transformer/decoder_block.py` | Warunek `if self.cross_attn:` sprawdza obiekt warstwy, który jest zawsze prawdą, więc `use_cross_attn=False` nie wyłącza uwagi krzyżowej. Zadanie: F3.11. |
| K-405 | otwarte | `nn/transformer/attention/causal_scaled_dot_product_attention.py` | Maska 4D dostaje dwa dodatkowe wymiary i wynik jest 6D. Widoczne po K-205, zatrzymuje GPT-2. Zadanie: F3.10. |
| K-406 | otwarte | `nn/transformer/utils/positional_encoding.py` (`get_alibi_bias`) | Nachylenia głowic nie są równe 2^(−8i/n), a kształt `(H, 1, T, T)` nie pasuje do wyników uwagi `(B, H, T, T)`. Zadanie: F3.10. |
| K-407 | otwarte | `nn/transformer/multihead_attention.py` (tryb `relative`) | Kod indeksuje `Parameter`, co zgłasza błąd, i przechowuje odchylenie dla pary pozycji absolutnych zamiast dla ich różnicy. Zadanie: F3.10. |
| K-408 | otwarte | `nn/transformer/attention/linear_attention.py` | Suma φ(K) w mianowniku jest liczona po złej osi i ma zły kształt. Zadanie: F3.10. |
| K-409 | otwarte | `nn/transformer/utils/positional_encoding.py` (`apply_rope`) | `xp.stack` na tensorach zgłasza błąd, a kształty cos i sin nie pasują do całego wymiaru głowicy. Zadanie: F3.10. |
| K-410 | otwarte | `nn/transformer/multihead_attention.py` | Rozmiar głowicy K i V to `d_model // n_kv_heads` zamiast `d_k`, więc GQA nie działa. Cache zapisuje K i V po powieleniu głowic i po RoPE. Zadanie: F3.10. |
| K-411 | otwarte | `nn/transformer/decoder_block.py` | Cache uwagi własnej trafia też do uwagi krzyżowej (z lektury). Zadanie: F3.11. |
| K-412 | otwarte | `nn/transformer/transformer.py` | Wynik przechodzi przez softmax, a `CrossEntropy` oczekuje logitów. Podwójny softmax spłaszcza gradient. Kontrakt: D-074. Zadanie: F3.11. |
| K-413 | otwarte | `nn/transformer/transformer.py`, `utils/masks.py` | Maska paddingu nie trafia do enkodera ani do uwagi krzyżowej, a maska źródła jest łączona z maską celu. `make_pad_mask(pad_idx=None)` zgłasza błąd na GPU. Zadanie: F3.11. |
| K-414 | otwarte | `nn/transformer/transformer.py` (`encoder`) | `return x, attn_list if return_attn else x` zawsze zwraca krotkę. Zadanie: F3.11. |
| K-415 | otwarte | `nn/transformer/vit.py` | `EncoderBlock` zwraca krotkę, którą następny blok dostaje jako wejście. Zadanie: F3.19. |
| K-416 | otwarte | `nn/transformer/swin_block.py`, `swin_transformer.py`, `attention/window_attention.py`, `utils/masks.py` | Kod używa metod PyTorcha, których `Tensor` nie ma (`permute`, `unsqueeze`, `roll(shifts=)`), ignoruje wyniki `reshape`, myli nazwy argumentów, przesuwa okna co etap zamiast co blok i nie używa `mlp_ratio`. Dalsze błędy mogą być zasłonięte. Zadanie: F3.19. |
| K-417 | otwarte | `train/models/nlp/gpt2.py` | `pad_idx` podawane pozycyjnie trafia do `tgt`, `generate` jest zawsze generatorem, a `concatenate(dim=)` zgłasza `TypeError`. Zadanie: F7. |

Dodatkowo ruff zgłasza 19× F841 (nieużywane zmienne) — część może ukrywać błędy (np. policzona wartość, której potem nie użyto). Przejrzeć przy testach danego modułu.

---

## 7. Backlog nowych funkcji (z `TODO.txt`)

Realizowane w F8 (chyba że punkt kontrolny przesunie je wcześniej):
`ops.expand_dims` (K-013, wcześniej — F1) · zapis/odczyt modelu (F4) ·
metryki w trainerze/bar/callbackach (F4) · FreezeManager w trainerze (F4) · `requires_grad=False` vs pomijanie
w optymalizatorze dla zamrożonych parametrów (F4) · optymalizacja `zero_grad()` · compute hooks · GradientChecker
(K-018) · DropConnect · Inception Score · Crop2D · CNN-LSTM 1/2/3D ·
Bidirectional RNN · zmiana `epsilon` → `eps` (zmiana API!) · łańcuchy Markowa i HMM (forward-backward, Viterbi,
Baum-Welch) · remapowanie etykiet w ML · własne kernele CUDA (D-026) · pochodne 2. rzędu (K-014) ·
kwantyzacja (odmrożenie).

---

## 8. Propozycje zmian planu (`Z-xxx`)

Zamknięte wpisy z F0–F1: `docs/archive/F0-F1.md`.
Ostatni numer: Z-063.

Agent dopisuje tu każdą sugestię zmiany planu z raportu (AGENTS.md §7), zamiast zostawiać ją tylko
w rozmowie, która zniknie po zamknięciu czatu. **Agent nie zmienia sam `docs/PLAN.md`** (poza zadaniem R
lub gdy prompt wprost każe). Otwarte propozycje rozpatruje punkt kontrolny R albo właściciel wcześniej —
propozycje oznaczone **pilne** (dotyczą następnego zadania) właściciel rozstrzyga przed kolejnym zadaniem.

Statusy: `otwarta` · `pilna` · `przyjęta → <co zmieniono w PLAN.md / AGENTS.md>` · `odrzucona — <powód>`.

| ID | Data | Zgłosił (zadanie, agent) | Propozycja i uzasadnienie | Status |
|---|---|---|---|---|
| Z-059 | 2026-12-14 | F2.6, Codex | W F6 dodać wspólne testy tabelaryczne dla loaderów używających `ArrayDataset` i `_maybe_shuffle`, z lokalnymi danymi i kontrolą par X/y na CPU i GPU. K-276 obejmuje wiele loaderów, a F2.6 sprawdza tylko MNIST. | przyjęta → F6 w PLAN.md |
| Z-052 | 2026-12-13 | F2.1N, Codex | W F4 ustalić zachowanie `state_dict()` dla cykli (K-302) i pokryć testem referencję dziecka do rodzica. `Stateful.to()` już obsługuje taki graf. | przyjęta → F4 w PLAN.md, zachowanie ustala D-065 |
| Z-053 | 2026-12-13 | F2.1N-C, Claude Code | Przed F2.2 dodać małą parę F2.1a (T) i F2.1aN (N): testy na osiem uszkodzeń z „Przeglądu F2.1N-C”, których dziś nic nie wykrywa, oraz K-303 i K-306–K-309. K-303 wyłącza uczenie po `summary()`, więc dotyczy ścieżki do M1. K-304 przypisać do F3 gr. 3 i 9 oraz F7, K-305 do F4. | przyjęta → F2.1a i F2.1aN (tabela F2 i prompty w PLAN.md), F3 gr. 3, 8 i 9, F4, F7 |
| Z-054 | 2026-12-13 | F2.2N, Codex | Rozważyć K-313 w F3 gr. 0 i sprawdzić backward potęgi o stałym całkowitym wykładniku dla ujemnej podstawy z `np.errstate(invalid="raise")`. Obliczenie zbędnej pochodnej po wykładniku przerywa wtedy backward przybliżonej GELU. | przyjęta → F3 gr. 0 w PLAN.md |
| Z-055 | 2026-12-13 | F2.2N-C, Claude Code | Przed F2.3 dodać małą parę F2.2a (T) i F2.2aN (N): testy na cztery uszkodzenia z „Przeglądu F2.2N-C”, których dziś nic nie wykrywa, oraz K-314–K-316. `Dense` używa wszystkich aktywacji, więc F2.3 powinno zacząć od poprawnych hooków. Przy okazji poprawić prompt F2.3N, który opisuje przyczynę K-060 naprawioną już w F2.2N. | przyjęta → F2.2a i F2.2aN (tabela F2 i prompty w PLAN.md), prompt F2.3N, F3 gr. 4 |
| Z-056 | 2026-12-13 | F2.3N, Codex | Dopisać K-325 do F3 gr. 0 i porównać wynik oraz gradient Dropout dla tensora CPU przy aktywnym GPU z zachowaniem `ops.dropout` z prawdopodobieństwem podanym jako skalar Pythona. | przyjęta → F2.3a i F2.3aN w PLAN.md, wcześniej niż F3 gr. 0 |
| Z-057 | 2026-12-13 | F2.3N-C, Claude Code | Przed F2.4 dodać małą parę F2.3a (T) i F2.3aN (N): testy na pięć uszkodzeń z „Przeglądu F2.3N-C”, których dziś nic nie wykrywa, test domyślnej `Dense` i `Dropout` na GPU w `autocast` oraz K-325–K-327. Wszystkie dotyczą tych samych dwóch plików, a `Dense` leży na ścieżce do M1. Uzupełnić K-269 w F3 gr. 10 o bias przy wspólnej wadze. | przyjęta → F2.3a i F2.3aN (tabela F2 i prompty w PLAN.md), F3 gr. 10 |
| Z-058 | 2026-12-13 | F2.5N-C, Claude Code | Przed F2.7 dodać małą parę F2.5a (T) i F2.5aN (N): testy na dwa uszkodzenia z „Przeglądu F2.5N-C”, których dziś nic nie wykrywa, zanik na GPU, ustawienia warstwy przy delegowaniu kroku oraz K-332 (cztery klasy podstawowe) i K-334. W F3 gr. 6 dopisać resztę K-332 i K-333 oraz poprawić opis K-270: cztery klasy mają własny zanik i skopiowanie poprawki z `AdamW` zastosowałoby go dwa razy. | przyjęta → F2.5a i F2.5aN (tabela F2 i prompty w PLAN.md), F3 gr. 6 |
| Z-060 | 2026-12-14 | F2.6aN-C, Claude Code | Przed F2.7 dodać jedno małe zadanie F2.6b (T+N): testy na dwa uszkodzenia z „Przeglądu F2.6aN-C”, których dziś nic nie wykrywa, oraz K-341–K-345. Wszystkie dotyczą `GradientProcessor` i `accuracy`. `gradient_options` można zmienić dopiero po utworzeniu `Trainer`, więc bez poprawki K-342 testy F2.7 nie sprawdzą polityki NaN/inf ani szumu. W F2.7 dopisać test opcji zmienionych po utworzeniu `Trainer`. | przyjęta → F2.6b (tabela F2 i prompt w PLAN.md), prompty F2.7 i F2.7N |
| Z-061 | 2026-12-14 | F2.7N, Codex | Po przeglądzie F2.7N-C dodać osobne zadanie T+N dla K-347. Przetestować ponowne `train()` po wyjątku w trakcie akumulacji na CPU i GPU z AMP. Przy przerwaniu grupy wyczyścić gradienty, licznik i stan skalowania bez kroku optymalizatora, zachowując pierwotny wyjątek. | zrealizowana → F2.8a (tabela F2 i prompt w PLAN.md), razem z K-348, K-349, K-353 i pięcioma lukami z „Przeglądu F2.7N-C” |
| Z-062 | 2026-12-14 | F2.7N-C, Claude Code | Dopisać do F3 błędy spoza `Trainer` znalezione w przeglądzie: K-350 do gr. 0, K-351 do gr. 4 i 9, K-352 do gr. 7. W prompcie F2.8 podać, że `--amp` wymaga `set_mixed_precision(True)`, bo bez tego AMP po cichu się nie włącza. | przyjęta → F3 gr. 0, 4, 7 i 9, prompt F2.8 w PLAN.md |
| Z-063 | 2026-12-14 | F2.9, Claude Code | Przenieść zamknięte wpisy F2 (weryfikacje, przeglądy, naprawione K) i prompty F2 do `docs/archive/F2.md`, tak jak zrobiono z F0–F1. STATUS.md ma ponad 1200 linii i agent czyta go na starcie każdego zadania. | otwarta |
