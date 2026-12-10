# STATUS — stan projektu LunarLearn

> Żywy dokument. **Agent czyta go na początku każdego zadania i aktualizuje na końcu** (AGENTS.md §7).
> Właściciel dopisuje tu decyzje. Szczegółowy plan i prompty: `docs/PLAN.md`.

Ostatnia aktualizacja: 2026-12-10 — F0.4, punkt kontrolny F0 (sonda importów, K-047–K-055, D-022–D-024, plan F1).

---

## 1. Gdzie jesteśmy

| | |
|---|---|
| Gałąź robocza | `rework` (od commita `d381ff3`) |
| Punkt powrotu | tag `pre-rework` = commit `d381ff3` na `main` |
| Bieżąca faza | **F1 — rdzeń** (F0 zakończona w F0.4) |
| Następne zadanie | F1.1-P — plan importów i cykli (Claude Code, plan mode) |
| Testy | `pytest`: 59 passed, 0 failed, 59 xfailed, 1 deselected (85,7 s, z czego ~75 s to `test_imports`). `pytest -m gpu`: 1 passed (F0.4). |
| Import biblioteki | Importują się pakiet główny i `lunarlearn.tokenizer`. 18 podpakietów zatrzymuje K-001, 40 zatrzymuje K-002. Za nimi stoją kolejne blokady K-047–K-052 (sonda F0.4). |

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

### Weryfikacja F0.2

- `pytest --collect-only` zbiera testy bez importowania LunarLearn. Strażnik AST wykrywa K-004.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` zgłasza 183 problemy w kodzie biblioteki.
- `pytest -m gpu` sprawdza przeniesienie wag z CuPy na CPU. Przy symulowanym braku CuPy marker `gpu` daje `skip`.
- `check_grad` zweryfikowano na tensorze testowym z tablicami NumPy i znaną pochodną. Uruchomienie na tensorach LunarLearn blokują K-001 i K-002.

### Weryfikacja F0.3

| Grupa | Wynik | Problemy potwierdzone testami |
|---|---|---|
| BPE | 6 passed, 8 xfailed | K-022, K-037–K-042 |
| Unigram | 6 passed, 5 xfailed | K-022, K-043, K-044 |
| Builder regex | 17 passed, 1 xfailed | K-045 |

- Pierwszy przebieg bez markerów dał 29 zaliczeń i 14 porażek. Cztery porażki K-022 zniknęły po udostępnieniu `re` w oddzielnym procesie diagnostycznym. Wszystkie potwierdzone porażki mają marker `xfail(strict=True)`.
- Builder sprawdza wszystkie 512 kombinacji flag logicznych dla grupowania cyfr `None`, `1` i `3`. Oddzielny test sprawdza dopasowania liter i cyfr spoza ASCII przez moduł `regex`.
- Pełne `pytest` zgłasza znane ostrzeżenie `SyntaxWarning` z K-036.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` zgłasza 183 problemy w kodzie biblioteki, tyle samo co w F0.2.

### Weryfikacja F0.3N

| Grupa | Wynik | Naprawione problemy |
|---|---|---|
| BPE | 14 passed | K-022, K-037–K-042 |
| Unigram | 11 passed | K-022, K-043, K-044 |
| Builder regex | 18 passed | K-045 |

- Przed zmianami `pytest tests/tokenizer --runxfail` odtworzył 14 porażek. Po naprawach wszystkie 43 przypadki przeszły z tą samą opcją. Usunięto 14 markerów przy zachowaniu asercji i danych testowych.
- Dodatkowe próby objęły zapis i odczyt wzorców Unicode, starszy format JSON, kolizje identyfikatorów w modelu bajtowym BPE i ponowny trening BPE. W starszych plikach BPE kolidujące identyfikatory tokenów specjalnych są przydzielane ponownie, a identyfikatory danych i scaleń są zachowywane. Przy braku zapisanego silnika wzorzec jest sprawdzany najpierw przez `re`.
- `ruff check lunarlearn/tokenizer tests/tokenizer` przechodzi. `ruff check lunarlearn tests` zgłasza 175 istniejących problemów poza tokenizerem (wcześniej 183 łącznie). `pytest` nadal zgłasza ostrzeżenie K-036.
- Wejście do F0.4. Identyfikatory K w markerach `xfail(strict=True)` i ręcznie wyliczone wyniki pozwoliły odtworzyć usterki oraz zweryfikować naprawy na tych samych asercjach. Niejasne było, czy otwarta sugestia Z-003 rozszerza zakres zadania N o K-036, który nie ma markera (Z-004).

### Punkt kontrolny F0.4

- **F0 spełnia kryteria:** `pip install -e ".[dev]"`, `pytest` (59 passed, 59 xfailed, 1 deselected),
  `pytest -m gpu` (1 passed), helpery przetestowane na NumPy, workflow T→N przećwiczony na tokenizerze
  (14 xfaili z F0.3 naprawionych w F0.3N; diff testów w F0.3N to wyłącznie zdjęte markery).
- **Nie zweryfikowano:** `check_grad` / `assert_close_torch` na prawdziwym `Tensor` (pierwsze użycie: F1.3a)
  i fixture `lunar` na żywym backendzie (F1.2).
- **Sonda importów** (kopia pakietu poza repo, poprawki warstwa po warstwie, import każdego podpakietu w osobnym
  procesie): po K-001/K-002 kolejno K-047 (tensor ↔ ops), K-048 + K-049 (amp), K-052 (matplotlib — 30 pakietów),
  K-050 (Module ↔ BaseLayer), K-051 (import z `__init__` własnego pakietu: `nn/layers/checkpoint_block.py:2`,
  `data/dataloader/dataloader.py:2`, …). Sondę przerwano na tej warstwie; dalsze blokady możliwe.
- **Markery `test_imports`** są przypięte do dokładnego komunikatu błędu (`_KNOWN_ERRORS`) — po naprawie warstwy
  test zmienia się w FAIL z następnym błędem. Rozwiązanie: D-023.
- **Czas testów:** ~75 z 86 s to `test_imports` (58 podprocesów po ~1,3 s). Gdy pakiety zaczną się importować
  w całości (z CuPy), szacunkowo 3–4 min > budżet 2 min → przyspieszenie w F1.1 (D-023).
- **K-004 w testach CPU:** fixture `lunar` woła `set_dtype("float64")`, ale `Tensor`/`ops` używają `DTYPE`
  skopiowanego przy imporcie (float32 z yaml) → testowy config float64 w F1.2.
- **Ruff** (`ruff check lunarlearn`, 175): F401 59 (35 w `core/engine/__init__.py`), F841 28, F821 23, B905 22,
  B904 19, B007 11, B006 6, invalid-syntax 4 (K-034), B009 2, F811 1 (K-024). Wszystkie F821 mają K i zadanie
  (K-011, K-012/K-055, K-021, K-023, K-026); `core/engine` (40 problemów) znika w F1.9. Bez osobnego zadania
  teraz — reguła w AGENTS.md §6, decyzja w F1.11 (Z-005).
- **Przydział agentów i effortu** w F0 się sprawdził (każde zadanie w jednym podejściu) — bez zmian.

### Kamienie milowe

| ID | Kryterium | Status |
|---|---|---|
| M0 | Wszystkie podpakiety się importują; rdzeń (ops + autograd) zgodny z PyTorchem; przełączanie CPU/GPU działa | ✗ |
| M1 | MLP na MNIST ≥ 97% test accuracy, na CPU i GPU, przez `Trainer` | ✗ |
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
| Backend CPU/GPU, config | `core/backend/` | Rdzeń | L4 | — | K-004, K-005, K-006, K-007, K-027, K-031, K-054; `context.py` naprawić i eksportować (D-014) |
| Tensor, Parameter, autograd | `core/tensor/tensor.py`, `parameter.py`, `utils.py` | Rdzeń | L4 | — | K-001, K-002, K-003, K-008, K-009, K-010, K-012, K-015, K-047, K-055 |
| Operacje (110 funkcji) | `core/tensor/ops.py` | Rdzeń | L4 | — | K-011, K-013 |
| Mixed precision | `amp/` | Rdzeń | L4 | — | K-020, K-048, K-049 |
| Stary silnik proceduralny | `core/engine/` | **Usunąć** | — | — | D-005, F1.9 |
| Module, kontenery, Stateful | `nn/*.py` | Rdzeń | L4 | — | K-002, K-050, K-051 |
| Aktywacje, inicjalizacje | `nn/activations/`, `nn/initializations/` | Rdzeń | L4 | — | |
| Warstwy | `nn/layers/` | Rdzeń | L4 | — | K-024, K-034; `conv2d.py`, `conv2d_transpose.py` → usunąć (D-006); `spectralnorm.py` → dokończyć jako wrapper (D-007) |
| Funkcje strat | `nn/loss/` | Rdzeń | L4 | — | YOLOLoss zależy od `train/models/detection/utils.py` |
| Optymalizatory (23) | `nn/optim/optimizers/` | Rdzeń | L4 | — | |
| Schedulery (22), LR finder | `nn/optim/schedulers/`, `lr_finder/` | Zostaje | L2 | — | K-016 |
| Regularyzatory | `nn/regularizers/` | Zostaje | L2 | — | jacobian, hessian_trace (i inne wymagające pochodnych 2. rzędu — do ustalenia w F3) **zamrożone** (D-008, K-014) |
| Reparametryzacje wag | `nn/normalization/` | Zostaje | L2 | — | K-015 |
| ResBlocki, Inception, DeepSupervision | `nn/resblocks/`, `nn/inception/`, `nn/deepsupervision/` | Zostaje | L3 | — | K-017 |
| Transformer, attention | `nn/transformer/` | Zostaje | L3 | — | K-013 (expand_dims, elu), K-035; brak `__init__.py` w `transformer/utils/` |
| GAN | `nn/gans/` | Zostaje | L3 | — | K-019 |
| Trainer | `train/trainer.py` | Rdzeń | L3 | — | K-028 |
| Callbacki, metryki, grad processor, scheduler manager, freeze manager | `train/callbacks/`, `metrics/`, `gradient_processor/`, `scheduler_manager/`, `freezemanager/`, `utils/` | Zostaje | L2 | — | K-018, K-023 |
| Finetuning (LoRA, adaptery…) | `train/finetuning/` | Zostaje | L3 | — | |
| Zoo: vision | `train/models/vision/` | Zostaje | L1 (ResNet: L3) | — | K-025, K-030, K-035 |
| Zoo: nlp | `train/models/nlp/` | Zostaje | L1 (GPT-2 mały: L3) | — | K-025 |
| Zoo: segmentation | `train/models/segmentation/` | Zostaje | L1 (U-Net: L3) | — | K-025 |
| Zoo: detection | `train/models/detection/` | Zostaje | L1 | — | K-030 (FasterRCNN nieeksportowany → eksportować, D-015) |
| Zoo: diffusion, hybrid | `train/models/diffusion/`, `hybrid/` | Zostaje | L1 (DDPM toy: L3) | — | |
| Skrypty treningowe | `train/models/detection/train_yolo.py`, `train/models/hybrid/train_clip.py`, `train/scripts/train_dino.py` | **Przenieść do `examples/`** | — | — | D-011, K-026 |
| DataLoader, splity, collate | `data/dataloader/` | Rdzeń | L3 | — | K-051, K-052 |
| Pobieranie zbiorów | `data/datasets/` | Zostaje | L2 | — | testy `network` |
| Augmentacje | `data/augmentation/` | Zostaje | L2 | — | |
| Generatory syntetyczne | `data/synthetic/` | Zostaje | L2 | — | K-030 (`train_test_split_interactions.py`) |
| Klasyczne ML | `ml/` (10 podpakietów) | Zostaje | L2 | — | K-019 (cluster) |
| Tokenizery | `tokenizer/` | Zostaje | L2 | L2 | Scalenia BPE i prawdopodobieństwa Unigram potwierdzone obliczeniami ręcznymi. Sprawdzono segmentację, zapis i odczyt oraz oba silniki regex. Otwarte K-036, K-046, K-053. |
| Logi, pasek postępu | `utils/` | Zostaje | L2 | — | K-020, K-052 |
| Kwantyzacja | `quantization/` | **Zamrożony** | — | — | D-009, K-021 |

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
| D-013 | 2026-12-09 | Domyślnie `mixed_precision: false` (yaml i `backend.py`) — mixed precision jest opt-in. Naprawa w F1.2 (K-007). |
| D-014 | 2026-12-09 | `core/backend/context.py` — **naprawić i eksportować** (z `lunarlearn.core`). Zachować istniejące klasy i nazwy (`gpu_scope`, `mixed_precision`, `precision_scope`, `precision_and_device`); naprawić: brak efektu (K-004), niepełne przywracanie stanu (`DTYPE`/`C_DTYPE`), ponowne ustawianie seeda / drukowanie / rozgrzewka GPU przy każdym wejściu w blok, `precision_scope` zmieniające nieużywane `GLOBAL_DTYPE`, K-027. Uproszczenia (np. usunięcie `precision_and_device` jako złożenia dwóch innych) — tylko jako propozycja w planie F1.8. Zadanie: F1.8. |
| D-015 | 2026-12-09 | Nieeksportowane modele **eksportować**: `FasterRCNN` (+ komponenty publiczne z `faster_rcnn.py`), `GoogLeNet`, `Swin`/`SwinTiny`/`SwinSmall`/`SwinBase`. Zadanie: F1.1 (eksporty). `data/synthetic/train_test_split_interactions.py` — nierozstrzygnięte, wróci w F6. |
| D-016 | 2026-12-09 | **Spójność ze stylem istniejącego kodu.** Naprawy i nowy kod mają wyglądać jak reszta projektu: naprawiać w miejscu, rozbudowywać istniejący szkielet (klasy bazowe, nazewnictwo, wzorce plików), a nie pisać od nowa. Zmiana stylu/struktury jest dozwolona tylko, gdy upraszcza kod, poprawia logikę lub wydajność — z uzasadnieniem. Szczegóły: AGENTS.md §6. |
| D-017 | 2026-12-09 | **Komentarze i teksty dla użytkownika po angielsku**: docstringi (widoczne w `help()` / IDE), komentarze w kodzie ułatwiające przeglądanie, komunikaty błędów, ostrzeżenia i `print`. Dokumenty planistyczne w `docs/` (STATUS, PLAN) zostają po polsku. Szczegóły: AGENTS.md §6. |
| D-018 | 2026-12-10 | **Podział pracy między agentami i przekazywanie planów.** Claude Code (Opus 5.5): planowanie zadań [PLAN] (etap P), punkty kontrolne R, diagnozy D, przeglądy C pracy Codexa. Codex (GPT 6.2 sol): zadania S, T, N, F i realizacja planów (etap E). Każde zadanie i gotowy prompt w PLAN.md ma podanego agenta i effort (medium / high / xhigh); domyślnie high, xhigh dla rdzenia, backendu/GPU, trudnych numerycznie backwardów, AMP, R i D; medium dla zadań mechanicznych. Plan zadania [PLAN] przechodzi między agentami jako plik `docs/plans/<ID>.md` (AGENTS.md §8, `docs/plans/README.md`). W rdzeniu autogradu testy (F1.3) i naprawę (F1.3N) robią różne modele. Szczegóły: PLAN.md §2. |
| D-019 | 2026-12-10 | **Nazwa pakietu: `lunarlearn`** (małe litery, PEP 8) — katalog, importy (`import lunarlearn`, `from lunarlearn.nn import …`), ścieżki i odwołania do modułów w kodzie i dokumentacji. **Nazwa projektu w tekście zostaje „LunarLearn”** (jak „PyTorch” / `torch`): proza w docs/ i docstringach, prefiks komunikatów `[LunarLearn]`. Nazwa dystrybucji w `pyproject.toml`: `lunarlearn`. Repo na GitHubie i folder projektu na dysku — bez zmian. Wdrożono w F0.0. |
| D-020 | 2026-12-10 | **Sugestie zmian planu zapisywane w repo.** Każdą sugestię zmiany planu z raportu agent dopisuje do STATUS.md §8 jako `Z-xxx` (z oznaczeniem „pilna”, gdy dotyczy następnego zadania). Agent nie zmienia sam PLAN.md; otwarte `Z` rozpatruje punkt kontrolny R lub właściciel. Raportu agenta nie wkleja się do kolejnego promptu — ciągłość zapewniają STATUS.md, commity i `docs/plans/`. Szczegóły: AGENTS.md §7, PLAN.md §2. |
| D-021 | 2026-12-10 | W F0.3N, zgodnie ze zleceniem właściciela, zmieniono nazwę `tokenizer/utlis.py` na `tokenizer/utils.py`. Wyszukanie `utlis` w repozytorium wskazało trzy importy, wszystkie w `lunarlearn/tokenizer/`. Funkcje nadal są dostępne przez `lunarlearn.tokenizer`. |
| D-022 | 2026-12-10 | **Efekty uboczne backendu (K-054).** Import biblioteki niczego nie drukuje (informacje o urządzeniu tylko na żądanie, np. `device_name()`; ostrzeżenia przez `warnings` tylko przy realnym problemie). `use_cpu()` / `use_gpu()` nie zmieniają ponownie seeda (spójnie z D-014). Seed z configu jest ustawiany raz, przy imporcie backendu; później tylko przez `set_seed()`. Zadanie: F1.2. |
| D-023 | 2026-12-10 | **Wyjątek od AGENTS.md §5 w F1.1.** Wykonawca planu F1.1 (typ N) może w `tests/test_imports.py` (1) przepinać wyłącznie tabele markerów (`_K00x_PACKAGES`, `_KNOWN_ERRORS`) na bieżącą blokadę importu z numerem K ze STATUS.md, bez zmiany asercji; (2) przyspieszyć test wg planu: domyślnie jeden podproces importujący wszystkie podpakiety i raportujący każdy z osobna, wariant „każdy pakiet w osobnym procesie” z markerem `slow`. Powód: markery są przypięte do dokładnego komunikatu błędu, a pełny import ~60 podpakietów w osobnych procesach przekroczy budżet 2 min. |
| D-024 | 2026-12-10 | **Python ≥ 3.10 zostaje** (`requires-python` bez zmian). K-034 naprawiane w F1.1 jawną krotką indeksów zamiast rozpakowania `*` w indeksie; zgodność składni sprawdza `ruff` z `target-version = "py310"`. |

### 4.1. Mapa `core/engine/engine.py` → odpowiedniki (do weryfikacji w F1.9)

| Funkcje w `engine.py` | Odpowiednik w nowej strukturze |
|---|---|
| `initialize_weights`, `initialize_layers`, `initialize_parameters` | `nn/initializations/`, leniwa inicjalizacja w warstwach |
| `activation`, `activation_derivative` | `nn/activations/` + autograd |
| `random_mini_batches`, `order_mini_batches` | `data/dataloader/` (`DataLoader`) |
| `learning_rate_decay` | `nn/optim/schedulers/` |
| `forward_propagation`, `backward_propagation`, `compute_loss`, `compute_loss_derivative`, `dW_regularization` | `Module.forward` + autograd + `nn/loss/` + `nn/regularizers/` |
| `n_correct_outputs`, `accuracy` | `train/utils/utils.py` (`accuracy`), `train/metrics/` |
| `print_epoch_info`, `add_history` | `utils/bar/`, `utils/loggers/history.py` |
| `zero_padding`, `conv2D_kernel_operation`, `create_mask_from_window`, `distribute_value`, `im2col*`, `col2im*`, `safe_batch_size` | `core/tensor/ops.py`, `core/tensor/utils.py` |
| `unscale_grads` | `amp/` (loss scaler) |
| `check_for_fusion`, `fuse` | sprawdzić w F1.9, czy fuzja softmax+CE / sigmoid+BCE istnieje w `nn/loss` / `ops` (np. `binary_cross_entropy_with_logits`) |
| `iou` | `train/models/detection/utils.py` (`box_iou`) |
| **`serialize_value`, `deserialize_value`, `load_from_config`, `object_from_config`** | **brak — przenieść do `utils/serialization.py`** (używane przez `amp/loss_scaler.py:21`, `utils/loggers/history.py:34`) |

### 4.2. Otwarte pytania do właściciela

Brak otwartych pytań. Nowe pytania agent dopisuje tutaj (kolejny numer Q-xxx), właściciel odpowiada wpisem D-xxx.

Rozstrzygnięte: Q-1 → D-007 · Q-2 → D-013 · Q-3 → D-014 · Q-4 → D-015.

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
- *(F1.1)* gdzie mieszka `Stateful` i jak importować bazowe klasy bez cykli.
- *(F1.8)* jak kod biblioteki ma pobierać `xp` / `DTYPE` / flagi backendu (wzorzec zamiast `xp = backend.xp`).

---

## 6. Znane problemy

Format: `K-xxx` — `plik:linia` — objaw — (podejrzana) przyczyna. Jeden wpis na **jedną przyczynę**, nie na test.
Status: `otwarte` / `naprawione (commit)` / `zamrożone`. Nowe wpisy dodawaj na końcu z kolejnym numerem.
Ścieżki względem `lunarlearn/`.

| ID | Status | Miejsce | Opis |
|---|---|---|---|
| K-001 | otwarte | `core/tensor/tensor.py:3,23`, `core/tensor/utils.py:4` | `from ops import …`, `from utils import …`, `import ops` — import bez kropki (nie działa w Pythonie 3). `ModuleNotFoundError: No module named 'ops'`. Zadanie: F1.1. |
| K-002 | otwarte | `core/tensor/tensor.py:2`, `core/tensor/parameter.py:3`, `nn/module.py:3`, `nn/layers/base_layer.py:2` | Cykl importów `core ↔ nn`: `core.tensor` importuje `Stateful` z pakietu `lunarlearn.nn`, co uruchamia całe `nn/__init__.py`. `ImportError: cannot import name 'Module' from partially initialized module`. 11 plików importuje `Stateful` z `lunarlearn.nn`. `nn/stateful.py` nie ma żadnych importów — może trafić do `core`. |
| K-003 | otwarte | `core/tensor/tensor.py` (klasa `Tensor`), np. `core/tensor/ops.py:620` | `Tensor` definiuje `__eq__` bez `__hash__` → Python ustawia `__hash__ = None` → `out._prev = {a, b}` rzuca `TypeError: unhashable type`. **Każda operacja na tensorach** padnie po naprawie importów. Też `visited = set()` w `backward`. |
| K-004 | otwarte | ~235 plików: `xp = backend.xp` na poziomie modułu; także `DTYPE`, `C_DTYPE`, `MIXED_PRECISION` | Wartość kopiowana w chwili importu. Ponieważ `from lunarlearn.core import use_gpu` importuje najpierw `ops.py` i resztę, `use_gpu()` / `set_dtype()` / `set_mixed_precision()` wywołane po imporcie **nie mają efektu** w tych modułach. Działało w starym płaskim układzie (`import lunarlearn.backend` nie ładował reszty). Wybór `device: gpu` w yaml działa (dzieje się przy imporcie backendu). Zweryfikowane na modelu zabawkowym. Dotyczy też CPU: `set_dtype("float64")` w fixture `lunar` nie zmienia domyślnego dtype `Tensor`/`ops` (float32 z yaml) — do F1.8 testy używają testowego configu float64 (F1.2). |
| K-005 | otwarte | `core/backend/config.py:6`, `parse_cli_args()` | Config szukany względem bieżącego katalogu roboczego (`lunar_config.yaml`), nie pakietu → „No config found”. Przy imporcie biblioteka parsuje `sys.argv` programu użytkownika (`parse_known_args`). |
| K-006 | otwarte | `core/backend/backend.py:55` | Czyta klucz `autograd_enable`, a yaml i CLI używają `autograd` → ustawienie ignorowane. |
| K-007 | otwarte | `lunar_config.yaml`, `core/backend/backend.py:51` | `mixed_precision` domyślnie `true` → zmienić na `false` (D-013), F1.2. |
| K-008 | otwarte | `core/tensor/ops.py:596-612` (`elementwise_op`), prawdopodobnie też inne op-y | Aliasowanie gradientów: `a.grad = grad_a`, gdzie `grad_a` może być **tą samą tablicą** co `out.grad` (np. `add`, gdy kształty równe — `unbroadcast` zwraca wejście). Późniejsze `a.grad += …` modyfikuje w miejscu gradient innego tensora. |
| K-009 | otwarte | `core/tensor/tensor.py:496` | `build_topo` rekurencyjne → `RecursionError` dla głębokich grafów (RNN na długich sekwencjach, głębokie sieci). |
| K-010 | podejrzenie | `core/tensor/ops.py:575` | `elementwise_op` liczy w typie promowanym, ale tworzy wynik z `dtype=a.dtype` → promocja typu tracona (np. int + float → int). Zweryfikować testem. |
| K-011 | otwarte | `core/tensor/ops.py:1990`, `:2513`, `:3720` | Niezdefiniowane nazwy (ruff F821): `out` (×2), `b` w `_dice_impl`. |
| K-012 | otwarte | `core/tensor/utils.py:156` | `backend.enable_grad` w `checkpoint` — w backendzie funkcja nazywa się `enabled_grad`. Zadanie: F1.2. (Część `:204` wydzielona w F0.4 jako K-055.) |
| K-013 | otwarte | różne | Brakujące op-y wołane jako `ops.*`: `expand_dims` (`nn/transformer/attention/causal_scaled_dot_product_attention.py:30`), `elu` (`nn/transformer/attention/linear_attention.py:15`), `stop_gradient` (`nn/regularizers/sharpness_aware.py:50`), `grad` (`nn/regularizers/jacobian.py:62`, → K-014); `im2col_grouped`, `im2col_transpose`, `col2im_transpose`, `im2col_transpose_grouped`, `col2im_transpose_grouped` — używane tylko w plikach do usunięcia (D-006). |
| K-014 | zamrożone | `nn/regularizers/jacobian.py:62`, `nn/regularizers/hessian_trace.py:67` | Autograd nie wspiera pochodnych 2. rzędu (`ops.grad`, `backend.BACKWARD_CREATE_GRAPH`). D-008. |
| K-015 | otwarte | `core/tensor/tensor.py:65`, `nn/normalization/spectralnorm.py:62` | Flaga `skip_grad` istnieje, ale autograd jej nie obsługuje (punkt z TODO). `SpectralNorm` z `normalization` na niej polega → gradient przez W/σ niepoprawny. |
| K-016 | otwarte | `nn/optim/schedulers/__init__.py:6` | `from cyclic_lr import CyclicLR` — brak kropki. |
| K-017 | otwarte | `nn/inception/__init__.py:2` | Import nieistniejącego `.inception_branch` / `InceptionBranch`. |
| K-018 | otwarte | `train/callbacks/__init__.py:7` | `__all__` zawiera `GradientChecker` (nie istnieje — to punkt z TODO); funkcja `gradient_check` jest importowana, ale nie ma jej w `__all__`. |
| K-019 | otwarte | `nn/gans/gan.py:3`, `ml/cluster/gaussian_mixture.py:3` | Moduł importuje z `__init__.py` własnego pakietu nazwy, które nie są jeszcze związane (kolejność w `__init__`). Szczególny przypadek K-051. |
| K-020 | otwarte | `amp/loss_scaler.py:21`, `utils/loggers/history.py:34` | `from lunarlearn.engine import serialize_value` — stara ścieżka. Rozwiązuje D-005 / F1.9. |
| K-021 | zamrożone | `quantization/quantized_model.py:8`, `quantization/quantization.py:24` | `super.__init__()` zamiast `super().__init__()`; niezdefiniowane `model`; `Tensor._activation_hooks` jako globalny hook. |
| K-022 | naprawione (`1a0ff40`) | `tokenizer/bpe.py`, `tokenizer/unigram.py`, `tokenizer/utils.py` | Dodano obsługę `re` podczas normalizacji i wczytywania modeli oraz zapis silnika wyrażenia. Poprawiono literówkę w nazwie modułu (D-021). |
| K-023 | otwarte | `train/metrics/utils.py:327`, `:477` | Niezdefiniowane `ops`, `box_iou`. |
| K-024 | otwarte | `nn/layers/base_layer.py:134`, `:250` | `get_submodule` zdefiniowane dwa razy — druga definicja nadpisuje pierwszą. |
| K-025 | otwarte | 18 plików w `train/models/**` (np. `vision/alexnet.py:104`, `nlp/gpt2.py:35`) | `if pretrained: self.load_state_dict(None)` — wywali się. D-010. |
| K-026 | otwarte | `train/models/hybrid/train_clip.py:45,55`, `train/scripts/train_dino.py` | Niezdefiniowane nazwy (`optimizer`; `ops`, `DINO`, `VisionTransformer`, `AdamW`, `multi_crop_loader`). Naprawa po przeniesieniu do `examples/` (F7). |
| K-027 | otwarte | `core/backend/context.py:97,103` | `backend.CUPY_AVAILABLE` (w backendzie jest `_CUPY_AVAILABLE`); moduł nieużywany. Naprawić i eksportować (D-014), F1.8. |
| K-028 | do weryfikacji | `train/trainer.py:1-7` | W snapshocie `d381ff3` importy przeniesiono z funkcji na górę modułu — wcześniej były lokalne, być może celowo (unikanie cykli). Sprawdzić w F1.1. |
| K-029 | naprawione (F0.1) | repo | Dodano `.gitignore` i `pyproject.toml`. Usunięto z indeksu 127 plików `.pyc` i trzy `.DS_Store`. Testy są osobnym zadaniem (F0.2). |
| K-030 | otwarte | `train/models/detection/faster_rcnn.py`, `vision/googlenet.py`, `vision/swin.py`, `data/synthetic/train_test_split_interactions.py` | Moduły nieeksportowane w `__init__.py`. Modele → eksportować (D-015), F1.1. `train_test_split_interactions.py` → F6. |
| K-031 | otwarte | `core/backend/backend.py:150-155` vs `:231-243` | `_set_default_dtype` przyjmuje `float16` jako główny dtype z configu, a `set_dtype` go odrzuca — niespójność. |
| K-032 | otwarte | `core/backend/backend.py:8` | Przykład w docstringu używa nieistniejącej ścieżki `lunarlearn.backend`. Moduł backendu jest w `lunarlearn.core.backend.backend`. Zadanie: F1.2. |
| K-033 | otwarte | `nn/layers/activation.py:16,21` | Docstring wskazuje `lunarlearn.activations.ACTIVATIONS`. Rejestr jest eksportowany z `lunarlearn.nn.activations`. Zadanie: F2.3 (N). |
| K-034 | otwarte | `nn/layers/conv_nd.py:173,194`, `nn/layers/conv_transpose_nd.py:153,176` | Rozpakowanie `*` bezpośrednio w indeksie powoduje `SyntaxError` na deklarowanym Pythonie 3.10. Składnia jest dostępna od 3.11 (PEP 646), co potwierdza Ruff z `target-version = "py310"`. |
| K-035 | otwarte | `nn/transformer/swin_transformer.py:12-13,23-24`, `train/models/vision/swin.py:12-13,24-25` | Domyślne `depths` i `num_heads` to listy zachowywane w atrybutach bez kopiowania. Zmiana listy w jednej instancji może zmienić konfigurację innych instancji utworzonych z wartościami domyślnymi. |
| K-036 | otwarte | `tokenizer/utils.py:52` | Docstring zawiera nieucieczone `\p{L}` i `\p{N}`. Kompilacja źródła przy imporcie na Pythonie 3.12 zgłasza `SyntaxWarning: invalid escape sequence '\p'`. |
| K-037 | naprawione (`1a0ff40`) | `tokenizer/bpe.py`, `_merge_once` | Sprawdzano granicę dla `i+1`, a odczytywano `ids[i+2]`. Poprawiono indeks drugiego symbolu i użyto wspólnego scalania w obu trybach. |
| K-038 | naprawione (`1a0ff40`) | `tokenizer/bpe.py`, `_train_heap` | Dwa liczniki uwzględniały każde scalenie, przez co pętla kończyła się za wcześnie. Rozmiar słownika śledzi teraz `next_id`. |
| K-039 | naprawione (`1a0ff40`) | `tokenizer/bpe.py`, `encode` | Warunek pętli wykluczał sekwencje zawierające pary. Kodowanie stosuje scalenia w kolejności treningu do wyczerpania pasujących par. |
| K-040 | naprawione (`1a0ff40`) | `tokenizer/bpe.py`, `_init_alphabet`, `decode`, `load` | Kolizje identyfikatorów usuwały bajty 0–3 i pierwsze symbole alfabetu. Identyfikatory specjalne nie pokrywają się z identyfikatorami danych także po wczytaniu starszego modelu. |
| K-041 | naprawione (`1a0ff40`) | `tokenizer/bpe.py`, `_tokens_to_ids` | Nieznany znak zgłaszał `KeyError` przy włączonych tokenach specjalnych. W tym trybie otrzymuje teraz identyfikator `<unk>`. |
| K-042 | naprawione (`1a0ff40`) | `tokenizer/bpe.py`, `encode`, `save`, `load` | Kodowanie pomijało flagę `add_special_tokens`. Flaga jest stosowana i zapisywana w pliku modelu. |
| K-043 | naprawione (`1a0ff40`) | `tokenizer/unigram.py`, `encode` | Obsługa nieznanego znaku dopiero przy odtwarzaniu ścieżki blokowała dalszą segmentację. Przejście Viterbiego uwzględnia teraz nieznany znak podczas obliczania ścieżki. |
| K-044 | naprawione (`1a0ff40`) | `tokenizer/unigram.py`, `_normalize_text` | Łączenie dopasowań regex wstawiało dodatkowe spacje. Dopasowania są łączone bez separatora. |
| K-045 | naprawione (`1a0ff40`) | `tokenizer/utils.py`, `build_regex` | `\s+` mogło pochłonąć znaki nowej linii po spacji lub tabulatorze. Przy `split_newlines=True` gałąź białych znaków pomija CR i LF. |
| K-046 | otwarte | `tokenizer/unigram.py:276` | `decode()` usuwa początkowe i końcowe białe znaki przez `.strip()`, także te zachowane przez pretokenizer. W dodatkowej próbie z `wordpunct` po treningu na `[" ala "]` cykl encode/decode zwraca `"ala"`. Zadanie: T+N w F3 (przed przykładem M3). |
| K-047 | otwarte | `core/tensor/tensor.py:3-23` ↔ `core/tensor/ops.py:2` | Cykl importów `tensor` ↔ `ops`: `tensor.py` importuje funkcje z `ops` na początku modułu, a `ops.py` importuje `Tensor` z `.tensor`. Po naprawie K-001/K-002 (sonda F0.4): `ImportError: cannot import name 'Tensor' from partially initialized module 'lunarlearn.core.tensor.tensor'`. Zadanie: F1.1. |
| K-048 | otwarte | `amp/loss_scaler.py:1,4` | `import lunarlearn.core as backend`, potem `xp = backend.xp` — pakiet `lunarlearn.core` nie ma atrybutu `xp` (backend to `lunarlearn.core.backend.backend`) → AttributeError przy imporcie amp. Zadanie: F1.1. |
| K-049 | otwarte | `core/tensor/ops.py:4`, `amp/amp.py:6-7`, `amp/loss_scaler.py:2` | Cykl core ↔ amp: `ops.py` importuje `dispatch_amp` z pakietu `lunarlearn.amp`, a moduły amp importują `Tensor` z `lunarlearn.core` i `DynamicLossScaler` z `lunarlearn.amp`. Zależnie od kolejności: `import lunarlearn.amp` jako pierwszy import kończy się `ImportError: cannot import name 'dispatch_amp' from partially initialized module 'lunarlearn.amp'` (sonda F0.4). Zadanie: F1.1. |
| K-050 | otwarte | `nn/module.py:3` ↔ `nn/layers/base_layer.py:2` | Cykl `Module` ↔ `BaseLayer`: każda klasa sprawdza drugą przez `isinstance` (`module.py:97-171`, `base_layer.py:241-297`) i importuje ją na początku modułu. `ImportError: cannot import name 'Module' from partially initialized module 'lunarlearn.nn.module'` (sonda F0.4). Zadanie: F1.1. |
| K-051 | otwarte | ~194 importy w ~170 plikach, najwięcej z `lunarlearn.nn.layers` (47), `train.metrics` (37), `nn.optim.optimizers` (23), `nn.optim.schedulers` (22), `nn` (20), `nn.regularizers` (19) | Import z `__init__.py` własnego (nadrzędnego) pakietu zamiast z modułu definiującego (AGENTS.md §6). Cykle zależne od kolejności w `__init__`; potwierdzone porażki w sondzie F0.4: `nn/layers/checkpoint_block.py:2` (`Sequential` z `lunarlearn.nn`), `data/dataloader/dataloader.py:2`, `data/dataloader/utils.py:5`. Wyszukanie: importy `from lunarlearn.<pakiet-przodek> import …` (analiza AST, z pominięciem `core/engine`). Zadanie: F1.1. |
| K-052 | otwarte | `utils/loggers/history.py:3`, `data/dataloader/utils.py:2` | Twarde importy zależności opcjonalnych na poziomie modułu: `matplotlib.pyplot` (niezainstalowany w środowisku → w sondzie F0.4 pada 30 podpakietów) i `cupy` (bez CuPy biblioteka się nie importuje). Zadanie: F1.1 (leniwe importy, AGENTS.md §6). |
| K-053 | otwarte | `tests/tokenizer/test_utlis.py` | Po zmianie nazwy modułu na `tokenizer/utils.py` (D-021) plik testów ma starą nazwę — narusza lustrzaną strukturę `tests/` (AGENTS.md §5 pkt 7). Zadanie: F1.9 (`git mv`, bez zmian treści). |
| K-054 | otwarte | `core/backend/backend.py:174-205`, `core/backend/config.py:12` | Efekty uboczne importu: backend drukuje `Using CPU (NumPy)` (przez `use_cpu()` w `_auto_select_device`), config drukuje komunikat o braku pliku; `use_cpu()` / `use_gpu()` przy każdym wywołaniu ponownie ustawiają seed globalnego RNG. D-022, zadanie: F1.2. |
| K-055 | otwarte | `core/tensor/utils.py:204` | `_scatter_add_flat` na ścieżce CuPy woła niezdefiniowane `scatter_add` (ruff F821; prawdopodobnie miało być `cupyx.scatter_add`). Ścieżka osiągalna tylko na GPU. Zadanie: F1.8. |

Dodatkowo ruff zgłasza 28× F841 (nieużywane zmienne) — część może ukrywać błędy (np. policzona wartość, której potem nie użyto). Przejrzeć przy testach danego modułu.

---

## 7. Backlog nowych funkcji (z `TODO.txt`)

Realizowane w F8 (chyba że punkt kontrolny przesunie je wcześniej):
`skip_grad` (K-015, możliwe wcześniej) · `ops.expand_dims` (K-013, wcześniej — F1) · zapis/odczyt modelu (F4) ·
metryki w trainerze/bar/callbackach (F4) · FreezeManager w trainerze (F4) · `requires_grad=False` vs pomijanie
w optymalizatorze dla zamrożonych parametrów (F4) · optymalizacja `zero_grad()` · compute hooks · GradientChecker
(K-018) · DropConnect · Inception Score · Crop2D · CNN-LSTM 1/2/3D ·
Bidirectional RNN · zmiana `epsilon` → `eps` (zmiana API!) · łańcuchy Markowa i HMM (forward-backward, Viterbi,
Baum-Welch) · remapowanie etykiet w ML · pochodne 2. rzędu (K-014) · kwantyzacja (odmrożenie).

---

## 8. Propozycje zmian planu (`Z-xxx`)

Agent dopisuje tu każdą sugestię zmiany planu z raportu (AGENTS.md §7), zamiast zostawiać ją tylko
w rozmowie, która zniknie po zamknięciu czatu. **Agent nie zmienia sam `docs/PLAN.md`** (poza zadaniem R
lub gdy prompt wprost każe). Otwarte propozycje rozpatruje punkt kontrolny R albo właściciel wcześniej —
propozycje oznaczone **pilne** (dotyczą następnego zadania) właściciel rozstrzyga przed kolejnym zadaniem.

Statusy: `otwarta` · `pilna` · `przyjęta → <co zmieniono w PLAN.md / AGENTS.md>` · `odrzucona — <powód>`.

| ID | Data | Zgłosił (zadanie, agent) | Propozycja i uzasadnienie | Status |
|---|---|---|---|---|
| Z-001 | 2026-12-10 | F0.0, Codex | Naprawić błędne ścieżki w docstringach (K-032, K-033) przy pracach nad backendem i warstwami, a nie w osobnym zadaniu. | przyjęta → K-032 dołączone do F1.2 (tabela i prompt F1.2 w §6), K-033 do F2.3 (N) |
| Z-002 | 2026-12-10 | F0.1, Codex | Uwzględnić K-034 w F1.1 i zweryfikować składnię pod Pythonem 3.10, ponieważ błąd blokuje import warstw na minimalnej deklarowanej wersji Pythona. | przyjęta → K-034 w tabeli i prompcie F1.1-P (PLAN.md §4, §6); Python ≥ 3.10 zostaje (D-024); weryfikacja przez `ruff` (`target-version = "py310"`) |
| Z-003 | 2026-12-10 | F0.1, Codex | Włączyć korektę docstringa K-036 do napraw tokenizera w F0.3N. | przyjęta ze zmianą → F0.3N było już zakończone; K-036 dołączone do F1.9 (tabela i prompt, pkt 6) razem z K-053; K-046 do szkicu F3 |
| Z-004 | 2026-12-10 | F0.3N, Codex | W F0.4 doprecyzować, kiedy propozycja z §8 rozszerza zakres zadania N. Zatwierdzone problemy bez markera `xfail` wpisywać wprost do promptu zadania. | przyjęta → reguła w AGENTS.md §5 pkt 9, PLAN.md §0 pkt 6 i szablonie §5.2: zakres N = K z markerów xfail + K wpisane do tabeli i promptu zadania |
| Z-005 | 2026-12-10 | F0.4, Claude Code | Problemy ruff w kodzie biblioteki (175): na razie bez osobnego zadania — 40 znika z `core/engine` w F1.9, F821/F811/invalid-syntax mają K i zadania, F841 może ukrywać błędy (nie poprawiać automatycznie), masowa edycja kolidowałaby z F1.8. Obowiązuje reguła z AGENTS.md §6 (nie zwiększać liczby problemów w zmienianych plikach). W F1.11 rozstrzygnąć, czy po F1.8/F1.9 zrobić zadanie S na B904, B905 i F401 poza `__init__`. | otwarta (F1.11) |
