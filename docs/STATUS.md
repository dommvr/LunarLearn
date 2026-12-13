# STATUS — stan projektu LunarLearn

> Żywy dokument. **Agent czyta go na początku każdego zadania i aktualizuje na końcu** (AGENTS.md §7).
> Właściciel dopisuje tu decyzje. Szczegółowy plan i prompty: `docs/PLAN.md`.

Ostatnia aktualizacja: 2026-12-13 — F1.11 zakończone. M0 osiągnięty, F2 rozpisana w PLAN.md. Następne zadanie to F2.1.

---

## 1. Gdzie jesteśmy

| | |
|---|---|
| Gałąź robocza | `rework`. F1.8 scalone z `rework-F1.8` w `e8eaf85`. |
| Punkt powrotu | tag `pre-rework` = commit `d381ff3` na `main` |
| Bieżąca faza | **F2 — pierwszy działający model** (F0 zakończona w F0.4, F1 w F1.11 z M0) |
| Następne zadanie | F2.1 — testy `Module`, kontenerów i `BaseLayer` (PLAN.md §6, „Faza F2”). Przeglądy F1.7dN-C i F1.7eN-C są opcjonalne. |
| Testy | F1.11: `pytest` — 3780 passed w 66 s, `pytest -m gpu` — 3813 passed, `slow` — 59 passed. 0 failed, 0 xfailed, 0 skipped. |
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

### Weryfikacja F1.1-E, sesja 1

- Szybki test zachował wynik wyjściowy 2 passed i 58 xfailed także w trybie `slow`. Czas pełnego
  `pytest` spadł po kroku 1 z 96,87 s do 8,93 s na tym samym stanowisku. Kolekcja samego
  `test_imports.py` nie importuje LunarLearn. W pełnej kolekcji pakiet ładują istniejące testy tokenizera.
- Po kroku 6 sam `test_imports` ma 10 passed i 50 xfailed (K-051). `core` i `amp` osobno przeszły
  próbę pierwszego importu w świeżym procesie. `ops.ones` potwierdziło ładowanie AMP przy wywołaniu.
- Dodawanie dwóch tensorów po odblokowaniu importów potwierdziło K-003 (`TypeError` przy tworzeniu
  zbioru rodziców tensora). Naprawa należy do F1.3a.
- `ruff check lunarlearn tests` nadal zgłasza 175 problemów, w tym 4 błędy składni K-034. W żadnym
  zmienionym pliku liczba problemów nie wzrosła. Pozostałe testy zachowały status z F0.4.

### Weryfikacja F1.1-E, sesja 2

- Kroki 7–12 dały kolejno 10/50, 15/45, 15/45, 15/45, 33/27 i 60/0 (passed/xfailed).
  Pakiety i komunikaty blokad zgadzały się z dodatkiem B. Po kroku 12 oba tryby `test_imports` dały po
  60 passed bez xfaili. Pełny `pytest` zmieścił się w budżecie 2 min, a pozostałe testy zachowały status.
- Po przepięciu 216 nazw w 185 instrukcjach w 162 plikach skrypt AST z dodatku A zgłasza 0 naruszeń D6.
  Próby wywołania `CheckpointBlock([])`, `split_dataset_by_indices` i `random_split` potwierdziły też działanie
  importów przeniesionych do funkcji.
- `ruff check lunarlearn tests` zgłasza 174 problemy (wcześniej 175), w tym 4 błędy składni K-034.
  Żaden zmieniony plik nie ma więcej problemów. `ruff check tests` przechodzi. Nie wykryto nowych K.

### Weryfikacja F1.1-E, sesja 3

- Jawne krotki indeksów w obu modułach konwolucji przechodzą analizę składni Pythona 3.10.
  Potwierdzono wszystkie eksporty z kroku 14, również przez `import *`. `Trainer` przeszedł siedem
  prób pierwszego importu lub importu po wskazanym pakiecie.
- Dwa testy AST przechodzą. Na kopii poza repozytorium strażnik wykrył przywrócony import
  `KMeans` z pakietu-przodka, niejednoznaczny re-eksport `make_classification` i cykl po przeniesieniu
  importu `LoRAParameter` na poziom modułu. Dodatek A planu znajduje 0 naruszeń.
- Szybki `pytest` dał 119 passed, 1 xfailed (K-004) i 0 failed w 31,41 s. Testy importów dały po
  60 passed w obu trybach. Tryb `slow` trwał 130,21 s. GPU dało 1 passed. Wystąpiły znane
  ostrzeżenia K-036 i ostrzeżenie CuPy o `CUDA_PATH`.
- `ruff check lunarlearn tests` zgłasza 169 problemów bez błędów składni. `ruff check tests` przechodzi.
  W żadnym ze 189 zmienionych plików Pythona liczba problemów nie wzrosła względem bazy planu `d28b3c1`.
  W sesji 3 nie wykryto nowych K.

### Weryfikacja F1.2

- Commit testowy `63dd3bb` odtwarza usterki oraz sprawdza fixture `lunar` na prawdziwym backendzie.
  Fixture jawnie ustawia seed NumPy na CPU. Nowe tensory mają float64 dzięki `tests/lunar_config.yaml`
  wczytanemu przed pierwszym importem biblioteki (K-004, F1.8).
- Na prawdziwym `Tensor` sprawdzono porównanie i konwersje z PyTorchem oraz `numeric_grad` dla
  funkcji kwadratowej. `check_grad` odtworzył K-003 przy mnożeniu i przy `backward()` na tensorze
  liściu. Test K-012 lokalnie zapewnia hashowalność tensora, żeby sprawdzić tryb autogradu i gradient
  przy rekalkulacji w `checkpoint`.
- Wszystkie 36 przypadków F1.2 przeszło po naprawie. Testy subprocess potwierdziły kolejność
  źródeł YAML, jawne nadpisania CLI, cichy import, pojedyncze ustawienie seeda NumPy i import
  60 pakietów przy zablokowanym CuPy. Przykład z docstringa backendu działa. Na GeForce GTX 1060
  potwierdzono start bez rozgrzewki oraz zachowanie obu strumieni RNG przy zmianie urządzenia.
- `ruff check tests` i lint obu zmienionych modułów backendu przechodzą. `ruff check lunarlearn tests`
  zgłasza 167 istniejących problemów (wcześniej 169). Pozostają ostrzeżenia K-036 i CuPy o `CUDA_PATH`.
- Nowe problemy poza zakresem naprawy: K-062 (CuPy przy braku urządzenia CUDA) i K-063 (konwersja
  nazwy ścieżki przez jawny parser CLI). Propozycja Z-006 dotyczy F1.8.

### Przegląd F1.2

- Przegląd krzyżowy (Claude Code) potwierdził naprawy F1.2. Na kopii repozytorium testy wykryły 18 z 21
  celowych uszkodzeń kodu. Pozostałe trzy były równoważne, nieosiągalne albo poza zakresem promptu.
- Naprawiono K-065 (błędny config ignorowany po cichu) razem z 23 nowymi przypadkami testów.
  Przed naprawą 17 z nich nie przechodziło. Doprecyzowano docstringi funkcji CLI.
- Nowe otwarte problemy: K-066 (ustawienia z CLI), K-067 (import na CPU uruchamia CUDA) i K-068
  (`detach` gubi dtype). Uzupełniono K-004 i K-062. Pytanie Q-6, propozycje Z-007 i Z-008.

### Weryfikacja F1.3a

- Przed naprawą próba z `--runxfail` dała 1 passed i 5 failed. K-003 blokował użycie `Tensor` jako klucza,
  budowę grafu dla `+` i `*`, próbę helperów na `sum(x * x)` i `checkpoint` z funkcją sześcienną.
  Każdy z pięciu przypadków zgłosił `TypeError: unhashable type: 'Tensor'` i otrzymał ścisły `xfail` K-003.
- Porównanie elementowe `==` zwróciło tensor o kształcie i wartościach zgodnych z PyTorchem.
  Osobna próba wykazała różnicę typu maski (K-069).
- Commit testowy `4833584` dał 176 passed, 0 failed i 6 xfailed (pięć K-003 i jeden K-004).
- Po dodaniu `Tensor.__hash__` klucze `set` i `dict` rozróżniają obiekty o identycznych wartościach.
  Dodawanie i mnożenie budują graf i dają gradienty zgodne z PyTorchem. Test K-012 sprawdza
  rekalkulację funkcji sześciennej w `checkpoint` i przywrócenie trybu autogradu (Z-007).
- `check_grad` i `assert_close_torch` przeszły na negacji rzeczywistych tensorów. Próba na `sum(x * x)`
  zachowuje asercje i ma ścisły `xfail` K-070. `promote_dtype` sprowadza dwa wejścia float64 do float16,
  przez co perturbacje ±1e-6 wokół −3 dają identyczny wynik `13.25` i zerowy gradient numeryczny.
  Sonda w osobnym procesie potwierdziła zgodność gradientów po zastąpieniu samej promocji przez
  `numpy.result_type`.
- `ruff check tests` przeszedł, a `ruff check lunarlearn tests` zgłosił 167 wcześniejszych problemów.

### Przegląd F1.3a

- Przegląd krzyżowy (Claude Code) potwierdził naprawę K-003. Na kopii repozytorium testy wykryły wszystkie
  osiem celowych uszkodzeń (hash, `==`, `_prev`, akumulacja gradientu, tryb autogradu w `checkpoint`).
- Naprawiono K-070 przed F1.3, bo psuł każdą operację dwuargumentową w float64 (D-030). Testy `+` i `*`
  używały wartości dokładnych w float16, więc go nie wykrywały. Dziesięć nowych lub zmienionych przypadków
  odtworzyło błąd przed naprawą (`297ae63`).
- Próbę na `sum(x * x)` podzielono na porównanie z PyTorchem i `check_grad`. Obie przechodzą.
- Uzupełniono K-008 i K-069. Nowe otwarte problemy: K-071 (kolejność `_prev`), K-072 (gradient `exp`, `log`,
  `sqrt`, `tanh`) i K-073 (gradient `sum` i `mean` tylko do odczytu). Pytanie Q-7 o typ masek.

### Weryfikacja F1.3

| Grupa | Passed | Xfailed | Problemy potwierdzone testami |
|---|---:|---:|---|
| Tensor i backward | 32 | 18 | K-004, K-008, K-009, K-068, K-071, K-073, K-075–K-079, K-081 |
| Operatory i maski | 8 | 17 | K-010, K-069, K-074 |
| Parameter | 7 | 3 | K-080, K-081, K-083 |
| Narzędzia tensora | 18 | 4 | K-009, K-068, K-082 |

- Bez markerów odtworzono 42 porażki. K-071 dał sześć różnych wyników bitowych w 32 próbach z ośmiu procesów.
  Test F1.3a używa `set(actual._prev)` przy sprawdzaniu rodziców, żeby akceptować także uporządkowaną kolekcję.
- Testy forward i backward porównują wyniki z PyTorchem. `check_grad` w float64 sprawdza broadcasting i
  rekalkulację `checkpoint` dla argumentu będącego wynikiem innej operacji. `Parameter` zweryfikowano na CPU
  bez AMP i z compute float16. K-015 (`skip_grad`) pozostaje w backlogu.
- Test `1 - mask` przyjmuje wynik liczbowy w int64 zgodnie z odczytaniem D-030 i D-031. PyTorch odrzuca
  bezpośrednie odejmowanie maski bool, więc wyrocznia rzutuje ją na `torch.result_type(1, mask)`.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` nadal zgłasza 167 istniejących problemów.

### Weryfikacja F1.3N

- Naprawiono wszystkie K z promptu i z markerów `xfail` testów F1.3 oprócz K-004 (F1.8). W testach usunięto
  tylko markery. Opisy commitów `b3d7872`, `0ed3399`, `ec6af1a` i `792a0dd` wyjaśniają matematykę.
- 1500 losowych grafów w float64 na CPU i 100 na GPU (bez operacji z K-086) dało te same gradienty i wywołania hooków co PyTorch
  (dwa przebiegi `backward`, `retain_grad`, `clone`, `detach`, `checkpoint`, broadcasting). Żadne dwa gradienty
  nie współdzieliły pamięci. Graf 100 000 operacji liczy się i zwalnia bez `RecursionError`.
- Typy wyników porównano z PyTorchem w 906 przypadkach. 30 różnic to NaN z 0/0 oraz działania, które PyTorch
  odrzuca (odejmowanie i potęgowanie bool, `mean` liczb całkowitych).
- `checkpoint` z parametrem spoza argumentów i `Parameter.to_compute()` sprawdzono na CPU, GPU i przy AMP.
- `ruff check lunarlearn tests`: 166 istniejących problemów (wcześniej 167).
- Na GPU nie działa jeszcze backward `mean`, `concatenate` i `transpose` (K-086).

### Weryfikacja F1.3N-C

- Przegląd pięciu commitów F1.3N potwierdził, że diff testów zawierał wyłącznie 31 zdjętych markerów
  `xfail`. Próby z PyTorchem i różnicami skończonymi potwierdziły akumulację, brak aliasowania,
  unbroadcast, hooki na zwykłym grafie oraz dwa przebiegi `backward` w grafie 20 000 operacji.
- Na polecenie właściciela wdrożono poprawki K-100–K-105 i dodano 18 przypadków regresyjnych.
  `checkpoint` przekazuje wkłady do zewnętrznego przebiegu, również dla argumentów nazwanych,
  domknięć, zagnieżdżonych checkpointów i parametrów inicjalizowanych leniwie. Zaktualizowano D-032
  i D-033 oraz opis pochodnej `clone` i reguły gradientu dla rzutowań zmiennoprzecinkowych.
- Bezpośrednie próby na CuPy potwierdziły hook mastera w checkpoint z AMP, kształt i gradient maski
  skalarnej, gradient `stack` oraz promocję typowanych operandów. `ruff check tests` przechodzi,
  a `ruff check lunarlearn tests` zgłasza 164 problemy (wcześniej 166).
- Potwierdzono K-089 i osobno odnotowano K-106, dotyczący RNG podczas rekalkulacji.
- Poprawki zacommitowano w `0890311`, już po F1.4N i F1.4N-C. Ich zawartość jest taka sama jak
  w drzewie roboczym, w którym F1.4N-C uruchomiło pełny zestaw (830 passed, 2 xfailed).

### Weryfikacja F1.4

- Rejestr obejmuje 111 funkcji zdefiniowanych publicznie w `ops.py`, w tym `unary_op`, `elementwise_op`
  i `dispatch_amp`. Grupa A ma 29 pozycji, B 35, C 14, D 33. `tanh` jest w A razem z pozostałymi
  przypadkami K-072. Normy i normalizacje zależne od redukcji są w B.
- Grupa A dała te same wyniki na CPU (NumPy 2.5.5) i GTX 1060 (CuPy 14.2.0) z wyrocznią
  PyTorch 2.15.0+cpu. Porównania gradientów w punktach gładkich obejmują różnice centralne w float64.
  Dla remisu w `maximum` i `minimum` test używa udokumentowanej reguły przekazania gradientu do
  lewego argumentu. Przypadek `clip` na granicach ma warunkowy `xfail` zależny od konwencji PyTorcha.

| Testy A na każdym backendzie | Passed | Failed | Xfailed | Problemy |
|---|---:|---:|---:|---|
| Forward, broadcasting, dtype | 246 | 0 | 16 | K-088, K-107 |
| Backward vs PyTorch | 98 | 0 | 42 | K-072, K-087, K-107, K-108 |
| Backward vs `check_grad` | 47 | 0 | 20 | K-072, K-087, K-107 |

- Szybki zestaw uruchomiono w drzewie z poprawkami F1.3N-C. `ruff check tests` przeszedł,
  a `ruff check lunarlearn tests` zgłosił 164 istniejące problemy w bibliotece.

### Weryfikacja F1.4N

- Commit `a7555ac` naprawia K-072, K-087, K-092, K-107, K-108 i część K-088 dotyczącą grupy A.
  Usunięto markery 78 przypadków. Testy grupy A (469 przypadków) przechodzą na CPU i GTX 1060.
  Przeszedł szybki zestaw wraz z testami autogradu F1.3 i rejestru. Grupy B–D mają obecnie
  tylko wpisy w rejestrze, a ich zestawy testów powstaną w F1.5–F1.7.
- Dodatkowe próby na CPU i GPU obejmowały mnożenie z tablicą lub skalarem NumPy po lewej (K-092),
  promocję typów całkowitych i bool, moduł liczby zespolonej, jednostronny `clip` i precyzję `erfc`
  dla dużych dodatnich argumentów. `erf` i `erfc` działają w NumPy przez funkcje z `math` oraz na GPU
  przez `cupyx.scipy.special` dostarczane z CuPy.
- Pełną weryfikację w drzewie roboczym wykonano razem z wcześniejszymi zmianami F1.3N-C.
  Sam commit sprawdzono w osobnym katalogu (752 passed, 0 failed, 2 xfailed).
  `ruff check tests` przechodzi, a `ruff check lunarlearn tests` zgłasza 164 istniejące problemy.
- Redukcje z K-088 pozostają w F1.5N. Znaleziono K-109 (gradienty zespolone poza zakresem naprawy).

### Przegląd F1.4N-C

- Przegląd (Claude Code) potwierdził naprawy K-072, K-087, K-092, K-107 i K-108. Diff testów F1.4N
  zawierał wyłącznie zdjęte markery `xfail` i pomocniki, które je budowały.
- Na polecenie właściciela wdrożono poprawki: K-110 (typ wyniku `clip`), K-111 (`power` z zerem),
  K-112 (remis w `maximum` i `minimum`, D-036). Wyrocznią remisu jest teraz `torch.maximum`
  i `torch.minimum`, a nie reguła z docstringu testowanego kodu.
- Dodano 60 przypadków: promocja int64 i bool dla wszystkich sześciu funkcji przestępnych,
  `clip` z jedną granicą, z granicami NumPy i tablicowymi oraz z wejściem całkowitym, rzeczywisty
  moduł zespolonego `abs`, backward przy mieszanych typach float, `power` z zerową podstawą
  i wykładnikiem oraz lewy operand NumPy (K-092). Na kodzie sprzed poprawek 8 z nich nie przechodzi.
- Skutek D-036 dla ReLU zapisano jako K-113. Rozszerzono opis K-109. Wydajność `erf` na CPU: Z-015.
- Poprawki są w commicie `ebba647`. Sam ten commit dał 812 passed i 2 xfailed. Razem z F1.3N-C
  (`0890311`) jest to 830 passed i 2 xfailed. `ruff check tests` przechodzi, liczba problemów
  w `ops.py` się nie zmieniła, a `ruff check lunarlearn tests` zgłasza 164 problemy.

### Weryfikacja F1.5

- Ten sam rejestr obejmuje 141 danych wejściowych dla 35 istniejących op-ów i oczekiwanego `expand_dims`.
  Testy sprawdzają float32 i float64, argumenty opcjonalne, kształty brzegowe oraz broadcasting, gdzie
  wynika z API. Gradienty porównują z PyTorchem i z `check_grad` w float64 w punktach gładkich.
  Remisy w redukcjach `max` i `min` porównują z `torch.amax` i `torch.amin`.
- Wyrocznia `renorm` traktuje `dim` jako oś redukcji zgodnie z docstringiem LunarLearn. W tym celu
  przekazuje do `torch.renorm` wiersze złożone z elementów tej osi. Testy przyjmują wariancję populacyjną,
  `std = sqrt(var + eps)`, `norm` dla `ord=2` jako `sqrt(sum(x²) + eps)` oraz udokumentowany dzielnik
  `||x||₂ + eps` w `l2_normalize`. Test `expand_dims` sprawdza też listę osi używaną przez transformer.

| Testy B | CPU passed / xfailed | GPU passed / xfailed | Problemy |
|---|---:|---:|---|
| Forward, dtype, wyniki indeksowe | 243 / 58 | 241 / 60 | K-013, K-088, K-090, K-114 (GPU), K-118, K-120, K-122, K-130, K-132 |
| Backward vs PyTorch | 168 / 99 | 130 / 137 | K-013, K-086 (GPU), K-089, K-090, K-114–K-117, K-119–K-129, K-131, K-133–K-135 |
| Backward vs `check_grad` | 83 / 46 | 64 / 65 | K-013, K-086 (GPU), K-090, K-114–K-115, K-117, K-119–K-129, K-131, K-133–K-134 |
| Razem | 494 / 203 | 435 / 262 | 0 failed, 0 XPASS na obu backendach |

- Bez markerów odtworzono 203 porażki na CPU i 262 na GTX 1060. Na GPU K-086 blokuje 57 z 697
  prób, w tym `var` i `std` przez `mean`. Żaden problem sam nie blokuje 30% zestawu.
  Nowe wpisy to K-114–K-136. K-136 potwierdza ręczny przykład, a testy dla tego przypadku blokuje
  wcześniej forward K-122. Z-016 dotyczy kolejności prac w F1.5N.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` zgłasza te same 164 problemy biblioteki.

### Weryfikacja F1.5N

- Commit `319330e` naprawia redukcje, normy, kształty i indeksowanie. Dodano `ops.expand_dims` z osiami
  względem rangi wyniku i backwardem odtwarzającym kształt wejścia. Każda część `split` przekazuje własny
  gradient do tensora źródłowego. `pad`, `slice`, `repeat` i `gather` sumują wkłady dla powtórzonych odczytów.
- Grupa B na obu backendach ma po 697 passed, 0 xfailed i 0 failed. Zdjęto 203 markery na CPU i 262 na GPU.
  Autograd F1.3, grupa A i rejestr na CPU dały razem 654 passed i 1 xfailed (K-004).
  Grupa A na GPU ma 519 passed. Grupy C i D mają specyfikacje w rejestrze, a ich zestawy wykonawcze powstaną
  w F1.6 i F1.7.
- `renorm` przechodzi porównania forwardu i backwardu z PyTorchem. W pierwotnej próbie różnic skończonych
  norma `[0.6, -0.8]` równała się limitowi 1. Dla tej samej projekcji autograd PyTorcha dawał 0,36159505,
  a różnica centralna 0,40433476. Po decyzji Q-9 próba różnic skończonych używa `[0.6, -0.9]`, powyżej
  limitu. Porównania forwardu i backwardu z PyTorchem nadal obejmują oryginalny wektor.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` zgłasza 161 problemów (wcześniej 164).
  Dodatkowe próby gradientów objęły szerokie odbicie, zmienną liczbę powtórzeń, `tile` z nowymi i pustymi
  osiami, ujemne i nakładające się cięcia `split` oraz akumulację powtórzonych indeksów w float16 na GPU.
- Potwierdzono K-137 i K-138 poza zakresem naprawy. Z-017 dotyczy ich dalszej weryfikacji.

### Przegląd F1.5N-C

- Przegląd (Claude Code) potwierdził naprawy z F1.5N. Porównał z PyTorchem ok. 150 przypadków spoza rejestru
  na CPU i GPU. Zestaw 697 testów grupy B był identyczny przed F1.5N i po nim.
- Na polecenie właściciela wdrożono poprawki w `f8d3632`: K-139 (zerowy gradient `repeat` i `gather` dla układu
  Fortran) i K-140 (oś skalara we wszystkich redukcjach, wspólny `_reduction_axis`). Backward `slice` używa
  `add.at` tylko wtedy, gdy indeks zawiera tablicę. Dla 2000×2000 skrócił się z 0,075 s do 0,044 s (pojedynczy pomiar).
- Rejestr grupy B ma teraz 174 przypadki. Doszły skalary, puste wejścia, kolejne rzędy normy, `pad` w trybach
  `wrap` i `symmetric`, nakładające się części `split`, lista powtórzeń w `repeat` i spłaszczone `gather`.
  Próg `renorm` (D-038) opisuje rejestr: `default` ma `smooth=False`, a różnice skończone sprawdza `clipping`.
- Nowe testy: backward wszystkich przypadków z wejściem w układzie Fortran oraz hooki aktywacji każdej
  różniczkowalnej operacji grupy. Test hooków ma 9 xfaili: K-084 (5 op-ów) i K-141 (4 op-y).
- Nowe otwarte: K-141 i K-142. Uzupełniono opisy K-084, K-137 i K-138. `ruff check tests` przechodzi,
  a `ruff check lunarlearn tests` nadal zgłasza 161 problemów.

### Weryfikacja F1.6

Rejestr zawiera 72 przypadki dla wszystkich 14 funkcji grupy C. Każdy ma forward i backward w float32
i float64, backward na wejściach w układzie Fortran oraz `check_grad` w float64. Osobno sprawdzono hook
`out * 0.7` każdej funkcji. W `ops.py` brak osobnych funkcji konwolucji i max-poolingu. Testy składają
operacje kolumnowe z mnożeniem macierzy, dodaniem biasu lub redukcją. Porównują je z `F.conv*d`,
`F.conv_transpose*d`, `F.max_pool*d` i `F.avg_pool*d` dla 1D–3D, bez uruchamiania warstw `nn`.
Remisy w max-poolingu sprawdza PyTorch (pierwsze maksimum), różnice skończone obejmują gładkie przypadki.

| Testy C | CPU passed / xfailed | GPU passed / xfailed | K z markerów |
|---|---:|---:|---|
| Forward i dtype | 124 / 20 | 104 / 40 | K-055 (GPU), K-151, K-153, K-155 (CPU), K-158 (GPU) |
| Backward vs PyTorch lub wzór | 66 / 78 | 38 / 106 | K-055 (GPU), K-143–K-153, K-156–K-158 |
| Backward w układzie Fortran | 33 / 39 | 19 / 53 | jak wyżej |
| Backward vs `check_grad` | 33 / 39 | 19 / 53 | jak wyżej |
| Hooki | 0 / 14 | 0 / 14 | K-011, K-084, K-141 |
| SVD, osobno wartości osobliwe i `retain_grad` | 2 / 3 | 2 / 3 | K-089, K-150 |
| Złożenia conv/pool, w tym `check_grad` | 61 / 16 | 17 / 60 | K-055 (GPU), K-151, K-152 (CPU) |
| Razem | 319 / 209 | 199 / 329 | 0 failed, 0 XPASS |

- Bez markerów odtworzono 209 porażek na CPU i 329 na GPU. Wszystkie 72 wyrocznie przeszły też
  `torch.autograd.gradcheck` w float64. Dla `diag(2, 0)` PyTorch 2.15.0+cpu zwraca zerowy gradient
  `torch.linalg.det`, choć pochodna po ostatnim elemencie wynosi 2. Tu wyrocznią jest `ad − bc`.
  SVD porównuje moduły i iloczyny zewnętrzne par wektorów. Strata do testu gradientu nie zależy od
  znaków ani od dowolnego dopełnienia bazy przy `full_matrices=True`.
- `F.unfold` i `F.fold` obsługują 2D. Dla 1D wyrocznia dodaje wymiar długości 1, dla 3D używa
  filtrów jednostkowych w konwolucji i jej transpozycji. W kolumnach LunarLearn najszybciej zmienia
  się indeks próbki. Wymiary kolumn to `(C * prod(kernel), prod(grid) * N)`.
- Najczęstsza przyczyna na GPU to K-055 (132 markery na 528 prób, dodatkowo zasłania trzy hooki).
  Żadna przyczyna nie przekracza 30% prób. W osobnym procesie diagnostycznym podstawienie
  `cupyx.scatter_add` pod brakującą nazwę dało 174 passed i 12 porażek K-152 w podzbiorze 186 prób
  kolumn i złożeń. CuPy ostrzega o wycofywaniu tej funkcji na rzecz `cupy.add.at`.
- Nowe K-143–K-162. K-154 zasłania brak wyniku K-153. K-159–K-162 i doprecyzowanie K-013 dotyczą
  ścieżek poza testami publicznych op-ów. Bez zmian API, decyzji właściciela ani nowych pytań.
  `ruff check tests` przechodzi, `ruff check lunarlearn tests` nadal zgłasza 161 problemów biblioteki.

### Weryfikacja F1.6N

- Commit `e17ea43` zamyka K-055, K-089 i K-143–K-158 oraz część K-011 dotyczącą `svd`.
  Opis commita zawiera wyprowadzenia gradientów, w tym dla konwolucji zwykłej i transponowanej,
  okien, poolingu i interpolacji. Bez decyzji właściciela. Zmiana przyjmowanych wartości
  `scale_factor` w `upsample`: D-039.
- Grupa C na CPU i GPU ma po 515 passed, 0 failed, 13 xfailed i 0 XPASS. Zdjęto 196 markerów
  na CPU i 316 na GPU. Zostały wyłącznie hooki aktywacji K-084 (12) i K-141 (1) na F1.7a.
  W `avg_pool2d` redukcja w obrębie kanału przechodzi także próbę `channels` z K-154.
- Autograd F1.3, rejestr i grupy A–C na CPU dały 2213 passed, 0 failed i 23 xfailed.
  Pełny szybki zestaw trwał 62,77 s. Dwa xfaile K-004 dotyczą typu domyślnego i aliasów backendu,
  pozostałe 22 to hooki grup B i C. Dla GPU użyto osobnego `CUPY_CACHE_DIR` w katalogu tymczasowym.
- Dodatkowe różnice skończone na CPU potwierdziły m.in. `dot` z wektorem i pustą osią, `einsum`
  z wieloma przekątnymi, trzema operandami i różnymi rangami wsadów, `det` dla osobliwej macierzy 1×1
  i mieszanego wsadu oraz osobno wkłady U i Vh dla pełnego SVD. Jak w PyTorchu, gradient pomija
  dowolne dopełnienie bazy. Próba z funkcją straty zależną od dopełnienia daje inną różnicę numeryczną.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` zgłasza 156 problemów biblioteki (było 161).
  Nowy K-163 dotyczy wsadów poza udokumentowanym zakresem `solve` (Z-022). K-159 i K-160 nadal
  wymagają oddzielnych prób dla ścieżek awaryjnych (Z-021). W F1.8 wystarczy zweryfikować K-055
  po zmianie dostępu do backendu (Z-020).

### Przegląd F1.6N-C

- Przegląd (Claude Code) potwierdził naprawy z F1.6N. Na CPU porównał z PyTorchem lub wzorem ok. 1800
  przypadków spoza rejestru, w tym konwolucje 1D–3D z `output_padding`, a na GPU mniejszy zestaw tych samych
  prób. Rozbieżności dały tylko `solve` dla wsadów (K-163) i `trace` (K-164). Kodu ani testów nie zmieniano.
- Luka w testach: przypadki okien 1D i 3D w rejestrze mają jedną próbkę (`tests/core/ops_registry.py:718`,
  `batch = 2 if dim == 2 else 1`), więc nie sprawdzają, że w kolumnach najszybciej zmienia się indeks próbki.
  W kopii poza repo zepsuto tę kolejność w `_im2col1d_vectorized` razem z `_col2im1d_vectorized`, a osobno
  w `_im2col3d_vectorized`. Za każdym razem `test_ops_c.py` dał 515 passed i 0 failed. Ten sam błąd w 2D daje
  42 failed. Przy `batch = 2` w każdym wymiarze poprawny kod nadal daje 515 passed, a zepsute `im2col` 1D i 3D
  razem 63 failed (Z-023).
- Rejestr nie ma też przypadku z `output_padding`: usunięcie przycinania `region` w `_im2col_transpose_grad`
  nie psuje żadnego testu. Próby przeglądu potwierdziły zgodność samego kodu z PyTorchem (Z-023).
- Sprostowanie opisu `e17ea43`: backward biliniowego `upsample` (K-157) nie uśredniał gradientów, tylko rzucał
  `TypeError` na argumentach `avg_pool2d`. Opis pomija też, że naprawa usunęła zależność interpolacji od SciPy.
- Nowe otwarte: K-164–K-167. `tests/core` na CPU: 2270 passed, 23 xfailed, 0 failed. `pytest tests/core -m gpu`:
  5 passed, w tym grupa C 515 passed i 13 xfailed. `ruff check lunarlearn tests` nadal zgłasza 156 problemów.

### Weryfikacja F1.6a

- Grupa C na CPU uzyskała 572 passed i 69 xfailed, na GPU 568 passed i 73 xfailed.
  Na obu urządzeniach 0 failed i 0 XPASS. Wszystkie 45 prób z `output_padding` przeszło.
- Wszystkie przypadki `_patches` mają dwie próbki, także `default` i `ties`. Trzy nowe przypadki
  transponowanej konwolucji sprawdzają `output_padding` w 1D–3D. Na ostatniej osi 3D krok i
  `output_padding` wynoszą 1, dylatacja 2, a padding 0. Wyrocznia `conv_transpose3d` korzysta
  z oryginalnej siatki wejściowej, bo odtworzenie jej z rozmiaru wyjścia dodałoby pozycję.
- W kopii poza repozytorium każdą zmianę sprawdzono osobno na CPU w `test_ops_c.py`.
  Zamiana `transpose(1, 2, 0)` na `transpose(1, 0, 2)` w `_im2col1d_vectorized` dała 48 failed,
  w `_im2col3d_vectorized` 27 failed. Pominięcie przycinania `region` w `_im2col_transpose_grad`
  dało 6 failed w 3D (gradient kolumn `(8,12)` zamiast `(8,8)`). Po przywróceniu pliku
  kopia dała ponownie 572 passed i 69 xfailed.
- Przed dodaniem nowych markerów odtworzono 56 porażek na CPU i 60 na GPU. Poniżej liczby
  `xfail(strict=True)` w grupie C. Dla pięciu nowych przypadków `solve` sprawdzono dodatkowo
  `torch.autograd.gradcheck` i zgodność gradientów z osobnymi rozwiązaniami dla każdej próbki.
  Cztery dodatkowe porażki na GPU dotyczą forwardu `shared-matrix` i `shared-rhs` dla obu dtype.

| Przypadki | CPU | GPU | Problem |
|---|---:|---:|---|
| `solve` dla wsadów i współdzielonych operandów | 24 | 28 | K-163 |
| `trace` dla macierzy prostokątnych i rang 3–4 | 10 | 10 | K-164 |
| `np.int64` osobno dla okna i kroku, trzy operacje w 1D–3D | 18 | 18 | K-165 |
| `avg_pool2d` z za dużym oknem, kroki 1 i 2, padding 0 i 1 | 4 | 4 | K-166 |
| Dotychczasowe hooki aktywacji | 13 | 13 | K-084, K-141 |

- W F1.6aN usunąć markery K-163–K-166 wraz z używanym tylko przez nie importem `OPS_DEVICE`.
  K-167 pozostaje do weryfikacji docstringa. Bez zmian kodu biblioteki, poziomów modułów i API.
  Bez nowych K, Q ani Z. `ruff check tests` przechodzi, `ruff check lunarlearn tests` nadal
  zgłasza 156 problemów w bibliotece.

### Weryfikacja F1.6aN

- Commit `f370f1e` zamyka K-163–K-167. W testach usunięto oznaczenia K-163–K-166 i używany
  wyłącznie przez nie import `OPS_DEVICE`. Wszystkie 56 przypadków na CPU i 60 na GPU przeszło.
  Grupa C na obu urządzeniach ma 628 passed, 0 failed i 13 xfailed (12 dla K-084, 1 dla K-141).
- Autograd F1.3, rejestr i grupy A–C na CPU dały 2326 passed, 0 failed i 23 xfailed.
  Pełny szybki zestaw trwał 64,06 s. Pozostałe 24 xfaile to K-004 (2) oraz hooki K-084 i K-141 (22).
  Wszystkie sześć testów GPU przeszło z osobnym `CUPY_CACHE_DIR` w katalogu tymczasowym.
- Poza rejestrem na CPU i GPU porównano z PyTorchem wynik i oba gradienty `solve` dla ośmiu
  układów kształtów, w tym z rozgłaszaniem obu argumentów po różnych osiach i niejednoznacznym
  kształtem prawej strony (D-040). Na GPU sprawdzono też puste i jednoelementowe wsady.
  Sprawdzono komunikaty `trace` dla rang 0, 1 i 4 oraz `avg_pool2d` dla okna przekraczającego
  tylko wysokość lub tylko szerokość obrazu z paddingiem.
- K-167 zweryfikowano przez `inspect.signature` i porównanie docstringa z nazwami siedmiu
  argumentów oraz ich wartościami domyślnymi. Dla N=2, C_in=4 i siatek `(3,)`, `(3,4)`, `(3,4,5)`
  na CPU i GPU uzyskano `(4,6)`, `(4,24)`, `(4,120)`. Dla jednej i dwóch grup potwierdzono
  też kolejność kolumn, w której indeks próbki zmienia się najszybciej.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` nadal zgłasza 156 problemów,
  w tym trzy dotychczasowe w zmienionych plikach. Bez nowych K, Q ani Z. Poziomy modułów bez zmian.

### Przegląd F1.6aN-C

- Przegląd (Claude Code) potwierdził naprawy K-163–K-167. Poza rejestrem wynik i oba gradienty `solve`
  zgadzają się z PyTorchem w ok. 2350 układach kształtów na CPU i 2060 na GPU (kilka osi wsadu, rozgłaszanie
  obu operandów, wektorowa i niejednoznaczna prawa strona). Także 792 kombinacje `avg_pool2d` na każdym
  urządzeniu oraz `trace` dla zmiennoprzecinkowych macierzy prostokątnych i pustych nie dały rozbieżności,
  a błędne rangi w `trace` dają `ValueError`. Typy całkowite opisują K-170 i K-171.
- W kopii poza repozytorium zepsuta kolejność próbek dała 50 failed (`_im2col1d_vectorized`)
  i 29 failed (`_im2col3d_vectorized`), a brak przycinania `region` 6 failed.
- Pięć innych zmian przechodziło jednak wszystkie testy: zamiana osi próbek w `_avg_pool2d_impl` (każdy przypadek
  miał jedną próbkę), niejednoznaczne `b` potraktowane jako macierz wbrew D-040, brak sumowania
  gradientu `a`, a osobno `b`, po osi o długości 1 oraz brak sprawdzenia szerokości okna.
- Commit `5fa5f52` zamyka tę lukę. Dodano przypadki `ambiguous-vector` i `broadcast-both` dla `solve`, `batch`
  dla `avg_pool2d` oraz obrazy, w których okno przekracza tylko jedną oś. Test komunikatu porównuje teraz
  całe liczby, bo wcześniej rozmiar 2 znajdował w samej nazwie `avg_pool2d`. Te same zmiany dają
  teraz odpowiednio 5, 5, 4, 4 i 4 failed, a pominięcie sprawdzenia wysokości 4 failed.
- Kodu biblioteki nie zmieniano. Grupa C na CPU i GPU ma 654 passed, 0 failed i 13 xfailed. `ruff check tests`
  przechodzi, `ruff check lunarlearn tests` nadal zgłasza 156 problemów.
- Nowe otwarte: K-168–K-172 (zachowania sprzed F1.6aN i nieaktualny docstring), Q-10 i Z-025.

### Weryfikacja F1.6b

| Nowe testy grupy C | Wynik na każdym urządzeniu (CPU i GPU) | Problem |
|---|---|---|
| Okno równe obrazowi lub za duże w `im2col` i `col2im` | 12 passed, 14 xfailed | K-168 |
| `groups` w czterech operacjach kolumnowych | 8 passed, 4 xfailed | K-169 |
| `trace` dla int32, uint8 i bool | 3 xfailed | K-170 |
| `solve` dla par całkowitych, bool i mieszanych z float32 | 2 passed, 6 xfailed | K-171 |

- Bez nowych markerów na CPU i GPU przeszły te same 22 przypadki i zawiodło tych samych 27.
  Tylko te 27 ma nowe `xfail(strict=True)`. K-168–K-171 pozostają otwarte do F1.6bN.
- Okna sprawdzono w 1D–3D, także dla każdej osi osobno i przy różnych dylatacjach na osiach.
  Komunikat ma podawać całe liczby dla rozmiarów efektywnego okna i obrazu. Wszystkie cztery
  operacje odrzucają zarówno `groups=0`, jak i `groups=np.int64(0)`.
- Obie sumy całkowite w `trace` przekraczają zakres wejścia. Dla bool wyrocznią jest suma
  przekątnej w PyTorchu. W `solve` obie kolejności int64 i float32 dają wynik float32
  i gradient argumentu zmiennoprzecinkowego zgodne z PyTorchem po promocji (D-030, D-033).
  Dla par bez typu zmiennoprzecinkowego test wymaga `TypeError` z typami obu wejść (D-041).
- Cała grupa C na CPU i GPU ma 676 passed, 0 failed i 40 xfailed. `ruff check tests` przechodzi.
  `ruff check lunarlearn tests` nadal zgłasza 156 problemów w bibliotece.
- K-172 pozostaje do weryfikacji docstringa w F1.6bN. Bez zmian kodu biblioteki, poziomów
  modułów i decyzji właściciela. Bez nowych K, Q ani Z.

### Weryfikacja F1.6bN

- Commit `8bb7b96` zamyka K-168 i K-170–K-172. W K-169 naprawiono cztery operacje,
  a walidacja w warstwach pozostaje na F3. W testach usunięto wyłącznie markery K-168–K-171.
  Wszystkie 27 wcześniej oznaczonych przypadków przeszło na CPU i GPU.
- Autograd F1.3, rejestr i grupy A–C na CPU dały 2401 passed, 0 failed i 23 xfailed.
  Pełny szybki zestaw trwał 71,43 s. Pozostałe 24 xfaile to K-004 (2) i hooki K-084 oraz K-141 (22).
  Wszystkie sześć testów GPU przeszło z osobnym `CUPY_CACHE_DIR` w katalogu tymczasowym.
  Grupa C na każdym urządzeniu ma 703 passed, 0 failed i 13 xfailed (12 dla K-084, 1 dla K-141).
- Poza rejestrem porównano na CPU i GPU wynik i gradient kolumn `col2im_transpose_gather`
  z `torch.nn.functional.conv_transpose1d/2d/3d` z wagami wybierającymi pojedyncze pozycje okna.
  Przypadki z dylatacją, paddingiem, `output_padding=1` i `groups=np.uint64(2)` przeszły
  również przy wyjściu mniejszym od efektywnego okna na pierwszej osi.
- K-172 sprawdzono z kodem `_solve_impl` i opisem `f370f1e`. Osie wsadu wyznacza
  `broadcast_shapes`, a po rozwiązaniu `A_i^T Z_i = G_i` funkcja `unbroadcast` sumuje
  `Z_i` dla współdzielonego B i `-Z_i X_i^T` dla współdzielonego A.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` nadal zgłasza 156 problemów,
  w tym trzy dotychczasowe w zmienionych plikach. Poziomy modułów bez zmian. Bez nowych K, Q ani Z.

### Weryfikacja F1.7

| Grupa testów | CPU passed / xfailed | GPU passed / xfailed | Problemy |
|---|---:|---:|---|
| Forward i dtype float32 / float64 | 124 / 60 | 124 / 60 | K-011, K-013, K-064, K-091, K-176–K-178, K-180–K-183 |
| Backward vs PyTorch lub wzór | 92 / 60 | 92 / 60 | K-011, K-013, K-064, K-113, K-176–K-183 |
| Backward w układzie Fortran | 46 / 30 | 46 / 30 | K-011, K-013, K-064, K-113, K-176–K-183 |
| Backward vs `check_grad` (float64) | 51 / 21 | 51 / 21 | K-011, K-013, K-064, K-176, K-179 |
| Hooki aktywacji | 2 / 21 | 2 / 21 | K-013, K-084, K-141 |
| Właściwości losowe | 8 / 16 | 14 / 10 | K-173–K-175, K-174 tylko na CPU |
| **Grupa D** | **323 / 208** | **329 / 202** | |

- Wspólny rejestr obejmuje 33 istniejące operacje D i oczekiwane API `elu` oraz `stop_gradient`.
  Test rejestru dopuszcza brak tych dwóch funkcji, ale sprawdza ich sygnatury po dodaniu.
  Ścisłe markery K-013 sprawdzają oczekiwany wynik i gradient ELU oraz odcięcie ścieżki gradientu.
- Testy operacji losowych sprawdzają seed backendu, kształt, dtype, zakres i statystyki. Dla backwardu
  dropout maska pochodzi z niezależnego losowania z ustalonym seedem. Różnice skończone używają tej samej
  maski dla każdej perturbacji. Tryby ewaluacji i `keep_prob=1` sprawdzają identyczność wartości i gradientu.
- Dla `triplet` wyrocznia korzysta z równoważności kwadratu odległości wektorów jednostkowych
  i `2 - 2*cosine_similarity`. Dla `focal` współczynnik `alpha` jest mnożnikiem straty, a modulacja
  działa przed redukcją. Dla jawnego `epsilon` w `log_softmax` test zachowuje obecny wzór forwardu.
  Dla małych norm w `cosine_similarity` wyrocznia różniczkuje jawny próg normy, bo
  `torch.nn.functional.cosine_similarity` nie przechodzi `torch.autograd.gradcheck` poniżej tego progu.
- K-011 blokuje też pełną weryfikację BCE+Dice po wartości i gradiencie. Osobna próba z podstawionymi
  poprawną składową BCE dla prawdopodobieństw i zerową składową Dice potwierdziła K-183 bez edycji biblioteki.
  Próbę K-180 odtworzono niezależnym obliczeniem z poprawną BCE, bo rzeczywisty wynik focal obciąża też K-064.
- Szybki zestaw CPU trwał 82,19 s. Wszystkie 7 testów GPU przeszło z osobnym `CUPY_CACHE_DIR`.
  Podproces grupy D trwał 24,63 s. `ruff check tests` przechodzi. `ruff check lunarlearn tests`
  zgłasza 156 dotychczasowych problemów w bibliotece. Nowe problemy K-173–K-183. Bez nowych Q ani Z.

### Weryfikacja F1.7N

- Commit `172044c` zamyka K-011, K-064, K-091 i K-173–K-183. W K-013 dodano
  `elu` i `stop_gradient`, a w K-113 poprawiono `ops.relu`. Zachowano argumenty i wartości
  domyślne dotychczasowych operacji. W testach usunięto wyłącznie xfaile naprawionych K.
- Pełny szybki zestaw CPU miał 3088 passed, 0 failed, 44 xfailed i 67 deselected w 88,58 s.
  Autograd F1.3, grupy A–D i rejestr miały 2912 passed, 0 failed i 43 xfailed.
  Wszystkie 7 testów GPU przeszło z osobnym `CUPY_CACHE_DIR`. W grupie D na każdym urządzeniu
  przeszło 511 przypadków, a 20 zachowało xfail na F1.7a (5 dla K-084 i 15 dla K-141).
- Dodatkowe próby CPU potwierdziły zgodność przestrzennego `cross_entropy` z PyTorchem dla
  każdej osi klas oraz gradientu `log_softmax` z jawnym `epsilon` przy remisie maksimum.
  Sprawdzono też pochodną ELU w zerze dla `alpha=0.4`, zachowanie typu i kopii w `stop_gradient`
  oraz zerowy gradient focal dla poprawnych logitów ±1000 przy `gamma=0.5`.
- `ruff check lunarlearn/core/tensor/ops.py tests` przechodzi. `ruff check lunarlearn tests`
  zgłasza 154 wcześniejsze problemy (o dwa mniej po usunięciu niezdefiniowanego `b`).
  Nowe wpisy K-184 i K-185 dotyczą istniejących przypadków granicznych float32. Propozycja Z-026.
  Bez nowych pytań do właściciela.

### Przegląd F1.7N-C

- Przegląd (Claude Code) potwierdził naprawy z F1.7N. Porównał z PyTorchem, wzorem lub różnicami skończonymi
  aktywacje dla |x| do 1000, ELU dla pięciu `alpha`, Huber dla dwóch `delta`, focal dla pięciu `gamma`
  i `cross_entropy` dla każdej osi klas w 3D i 4D.
- Na polecenie właściciela wdrożono poprawki w `4b7afc5`: K-184 i K-186–K-191 (D-044). K-186 to skutek F1.7N,
  pozostałe błędy są starsze.
- Siedem celowych błędów przechodziło wszystkie testy grupy D: pochodna ELU w zerze równa 1 dla `alpha != 1`,
  operacje losowe ignorujące seed backendu, brak podziału gradientu przy remisie w `log_softmax` z `epsilon`,
  focal bez ochrony przy zaniku BCE, zmieniona ścieżka wag w `multinomial`, zamiana osi zamiast przeniesienia osi
  klas w `cross_entropy` i `dropout(keep_prob=0)`. Testy z `4b7afc5` wykrywają je wszystkie.
- Sprostowanie opisu `172044c`. W K-011 niezdefiniowane było `b`, a nie `target`. W K-064 błędne były znak
  i gradient `1 + exp(-x)` zamiast `sigmoid(-x)`. W K-178 etykieta `target` waży składnik klasy dodatniej,
  a składnik ujemny waży `1 - target`. W K-181 stary wynik był podzielony przez `delta`, a w K-182 `epsilon`
  było ignorowane. Opis pomija też usunięcie `clip` z `cosine_similarity` (D-044).
- Testy w drzewie `4b7afc5`: CPU 3165 passed, 0 failed, 44 xfailed. `pytest -m gpu` 7 passed, w tym grupa D 588 passed
  i 20 xfailed. `ruff check lunarlearn tests` nadal zgłasza 154 problemy. Nowy otwarty: K-192.

### Wykonanie F1.7a

- `5290f56` wprowadza wspólne podpinanie grafu i naprawia grupy A–B. `a2be757` przenosi grupę C na ten
  wzorzec, a `0439c0d` domyka grupę D. Usunięto 42 markery `xfail` za K-084 i K-141. Podpisy
  publiczne i wzory backwardów porównano statycznie z drzewem sprzed zadania.
- Pełny szybki `pytest` po kolejnych partiach dał 3174, 3187 i 3207 passed oraz odpowiednio 35, 22 i 2
  xfailed, bez porażek. Oba pozostałe xfaile to K-004. `ruff check` jest czysty w zmienionych plikach,
  a wynik `ruff check lunarlearn tests` to 154 istniejące problemy.
- `pytest -m gpu -s` na GTX 1060 dał 7 passed. Podprocesy grup A–D zaliczyły odpowiednio 519, 1053, 716 i
  608 przypadków, a wszystkie 42 odblokowane przypadki hooków przeszły także na GPU.
- Skrypt spoza repozytorium potwierdził zebranie pierwszego tensora przez GC po 1000 mnożeniach w
  `no_grad()` oraz dla wejścia bez gradientu. Dodatkowe próby sprawdziły ścieżkę tożsamościową
  `dropout` z hookiem, aliasy wejść, przywracanie hooków po błędzie, gradient `checkpoint(var)`
  i zwolnienie wejść po operacjach `split`, `sort` i `svd` w `no_grad()`.
- Zamknięto K-084, K-093 i K-141. Osobna próba na GPU wykryła K-193 w dyspozytorze AMP. Zachowanie
  potwierdzono także na kodzie sprzed F1.7a. Propozycja uwzględnienia go w F1.10 jest w Z-027.

### Przegląd F1.7a-C

- Przegląd (Claude Code) nie znalazł poważnych błędów. Kod biblioteki i testy pozostały bez zmian.
- Porównano `11c9722` z kodem po F1.7a na wszystkich przypadkach rejestru: `float16`, `float32`, `float64`
  i `int64`, każdy z gradientem, w `no_grad()`, bez `requires_grad` i w `checkpoint`. 7904 uruchomienia dały
  bitowo te same wartości, gradienty, dtype i `grad_fn` albo ten sam wyjątek. Z AMP wymuszonym na CPU też nie ma różnic.
- Hook `out * 0.7` zgadza się z PyTorchem dla 19 op-ów z grup A–D. Hook `out * out` sprawdzono na każdym
  operandzie tensorowym każdego op-a, także w `checkpoint`. W złożeniach działa raz, na wyniku końcowym.
  Jedyna rozbieżność to `dropout` w `checkpoint` (K-106).
- W `no_grad()` i bez `requires_grad` żaden op nie trzyma wejść, także przy wyłączonym GC. Wyjątkiem jest
  `dropout` bez maski i bez hooków, który zwraca samo wejście.
- Uzupełnienie opisów commitów. `5290f56` nie podaje przyczyny wycieku pamięci (teraz w K-093). `0439c0d` pomija
  dodane docstringi siedmiu funkcji strat i `bbox_iou` oraz zmianę docstringu `dropout` (K-197).
- Testy: CPU 3207 passed, 0 failed, 2 xfailed. `pytest -m gpu` 7 passed. `ruff check lunarlearn tests` nadal
  zgłasza 154 problemy. Nowe otwarte: K-195 i K-196 (starsze niż F1.7a) oraz K-197. Propozycje: Z-029 i Z-030.

### Weryfikacja F1.7b

| Nowe przypadki | CPU passed / xfailed | GPU passed / xfailed | Problem |
|---|---:|---:|---|
| Wartość i gradient `sigmoid` oraz przepełnienie na CPU | 17 / 10 | 12 / 4 | K-185 |
| Etykiety graniczne w `nll_loss` i `cross_entropy` | 5 / 15 | 5 / 15 | K-192 |
| `Parameter` w `triplet`, `bbox_iou` i `iou_loss` | 0 / 14 | 0 / 14 | K-196 |

- Weryfikacja `sigmoid` używa wzorów w NumPy float64 z rzutowaniem na badany typ i `atol=0`.
  Gradient float32 dla x = 10 ma błąd względny ok. 4,6e-4. Dla x = 20 i 80 oraz dla x = 40 w float64
  gradient wynosi 0 na obu urządzeniach. Przypadki subnormalne i test przepełnienia są zbierane na CPU.
- Dla C = 3 etykieta −1 jest przyjmowana na CPU i GPU, a −100 i C dają `IndexError` na CPU i są
  przyjmowane na GPU. Test komunikatu wymaga, by poza zakresem podano też wartość błędnej etykiety.
- Każde z siedmiu wejść tensorowych ustawiono kolejno jako `Parameter`, z hookiem i bez. Obecnie każda taka
  próba dochodzi do `TypeError`. Próba CPU z tymczasowym rozpakowaniem parametrów i walidacją etykiet
  w pamięci potwierdziła 34 przypadki grup K-192 i K-196, w tym wartość wyniku i gradient po skalowaniu hookiem.
- Po usunięciu pustych `_HOOK_XFAIL` w grupach B–D kolekcja zachowała identyfikatory i kolejność wszystkich
  3276 wcześniejszych testów (3209 w domyślnym zestawie). Dodano 61 przypadków wyłącznie w grupie D.
- Pełny szybki zestaw CPU dał 3229 passed i 41 xfailed (39 nowych oraz 2 wcześniejsze K-004).
  Wszystkie 7 testów GPU przeszło na GTX 1060. Podproces grupy D miał 625 passed i 33 xfailed.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` zgłasza 154 wcześniejsze problemy.
  K-185, K-192 i K-196 pozostają otwarte do F1.7bN. Bez nowych K, Q ani Z.

### Weryfikacja F1.7bN

- Naprawy K-185, K-192, K-196, K-197 i uproszczenie warunku SVD są w `f54a3c1`. Z testów
  usunięto markery 39 przypadków na CPU i 33 na GPU. Identyfikatory wszystkich 3270 testów
  domyślnego zestawu i ich kolejność są takie same jak przed naprawą.
- Pełny szybki zestaw CPU dał 3268 passed, 0 failed, 2 xfailed (K-004) i 67 deselected.
  Osobny przebieg autogradu i grup A–D dał 3092 passed, 0 failed, 1 xfailed (K-004) i 4 deselected.
  `pytest -m gpu` na GTX 1060 dał 7 passed i 0 failed, w tym wszystkie podprocesy grup A–D.
- Dodatkowe próby CPU i GPU potwierdziły wynik dla pustych etykiet (NaN), wyłączenie grafu
  wyników SVD w `no_grad()` oraz zwrot wejścia przez `dropout` podczas ewaluacji i dla
  `keep_prob=1` bez hooków. Wzór sigmoidu sprawdzono też dla float16 i typów zespolonych.
- `ruff check` dla zmienionych plików przechodzi, a `ruff check lunarlearn tests` zgłasza
  154 wcześniejsze problemy. Nowy wyjątek opisuje D-046. Bez nowych K, Q ani Z.

### Weryfikacja F1.7c

- Grupa C porównuje forward i backward czterech publicznych operacji kolumnowych z PyTorchem.
  Wymuszony `MemoryError` sprawdza partie 1+1 i 2+1, a próby kontrolne ponawiają jedną pełną partię.
  Testy weryfikują rozmiar każdej próby osobno dla wszystkich grup kanałów. `im2col_transpose_flat`
  przestawia osie w obu kierunkach, więc test sprawdza wyrocznię oraz brak wywołań trzech jąder z fallbackiem.
- Przy jednej próbce `float32` trzy pomocniki `im2col` zwracają `float64`, a publiczny wynik zachowuje
  `float32` i jest zgodny z wyrocznią. Dobór rozmiaru partii z K-194 pozostaje w zakresie F1.8.
- Na CPU i GPU każdy z 178 nowych przypadków dał ten sam status. Zaliczenia to 87 przypadków,
  a strict xfail to 88 przypadków K-159 i 3 przypadki K-160.
- `pytest -m gpu` dał 7 passed i 0 failed, w tym 803 passed i 91 xfailed w podprocesie grupy C.
  Po przekroczeniu limitu 120 s w pierwszym przebiegu grupy C pełny zestaw GPU uruchomiono
  z `OMP_NUM_THREADS=1` i `MKL_NUM_THREADS=1`.
- Pełny szybki zestaw CPU dał 3355 passed, 0 failed, 93 xfailed i 67 deselected. `ruff check tests`
  przechodzi, a `ruff check lunarlearn tests` zgłasza 154 wcześniejsze problemy. Bez nowych K, Q ani Z.

### Weryfikacja F1.7cN

- Naprawy K-159 i K-160 są w `f1f23a2`. Uruchomienie z `--runxfail` dało 91 failed i 87 passed przed
  naprawą oraz 178 passed po niej. Z testów usunięto markery 88 przypadków K-159 i 3 przypadków K-160.
- Przy domyślnej konfiguracji float32 publiczny `im2col` zachowuje dokładne wartości float64 w 1D–3D,
  także gdy awaryjne przetwarzanie dzieli trzy próbki na partie 2+1.
- Pełny szybki zestaw CPU dał 3446 passed, 0 failed, 2 xfailed (K-004) i 67 deselected.
  Autograd F1.3, rejestr i grupy A–D na CPU dały 3270 passed, 0 failed, 1 xfailed (K-004) i 4 deselected.
- Pierwszy przebieg `pytest -m gpu` na GTX 1060 dał 6 passed i 1 failed. Podproces grupy D przekroczył
  limit 120 s. Bezpośredni przebieg D z tymczasowym `CUPY_CACHE_DIR` dał 658 passed w 111,61 s.
  Powtórzenie `pytest -m gpu` z tym samym cache oraz `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
  i `OPENBLAS_NUM_THREADS=1` dało 7 passed i 0 failed. Grupy A–D zaliczyły odpowiednio 519, 1053,
  894 i 658 przypadków. Podproces grupy D skorzystał z cache i zakończył się w 18,48 s.
- `ruff check tests` przechodzi, a `ruff check lunarlearn tests` zgłasza 154 wcześniejsze problemy,
  w tym jedno istniejące F841 w `utils.py`. K-194 pozostaje w F1.8 według Z-028. Bez nowych K, Q ani Z.

### Weryfikacja F1.7d

- Tuż przed zwróceniem wyniku ósmego kroku `weakref` wskazuje 8 żywych wyników w segmencie `checkpoint`
  i 1 w tej samej funkcji wywołanej w `no_grad()`. Przebieg z `--runxfail` potwierdził tę różnicę we
  wszystkich sześciu przypadkach (mnożenie, `var`, `clone`, `astype`, `matmul` z `Parameter.to_compute()`
  z domknięcia i zagnieżdżony `checkpoint`). Każdy pomiar ma marker `xfail(strict=True)` K-195.
- Osobne porównania z PyTorchem potwierdziły wartości i gradienty wszystkich sześciu łańcuchów, w tym
  gradient mastera parametru w `matmul`. Trzy testy ochronne sprawdzają odcięcie gradientu przez
  `detach` i rzutowanie na typ całkowity oraz gradienty i kolejność pierwszego użycia wejść z domknięcia
  w `_prev` (K-071). Cały `test_utils.py` dał 40 passed, 0 failed i 6 xfailed.
- Pełny szybki zestaw CPU dał 3455 passed, 0 failed, 8 xfailed (6 K-195 i 2 K-004) i 67 deselected.
- `ruff check tests` przechodzi, a `ruff check lunarlearn tests` zgłasza 154 wcześniejsze problemy.
  K-195 pozostaje otwarty do F1.7dN. Bez nowych K, Q ani Z.

### Weryfikacja F1.7dN

- Naprawa K-195 jest w `e97bbcb`. Przebieg testów `checkpoint` z `--runxfail` dał 6 failed i 19 passed
  przed zmianą oraz 25 passed po niej. Usunięto jeden marker `xfail` obejmujący sześć przypadków żywotności.
- `tracemalloc` dla 20 mnożeń tablicy float32 o rozmiarze 1 MB pokazał 21,03 MB szczytu przed zmianą
  i 3,01 MB po zmianie. Porównanie z `no_grad()` dało 3,01 MB, a zwykły forward z autogradem 21,04 MB.
  Dodatkowe próby potwierdziły wyjątki dla wyniku spoza `Tensor`, zmiany kształtu i zmiany wejść podczas rekalkulacji
  oraz przywrócenie trybu gradientów po wyjątku funkcji.
- Szybki `pytest` dał 3461 passed, 0 failed, 2 xfailed (K-004) i 67 deselected. Autograd F1.3,
  rejestr i grupy A–D na CPU dały 3299 passed, 0 failed, 1 xfailed (K-004) i 5 deselected.
  `pytest -m gpu` na GTX 1060 dał 7 passed, 0 failed i 3523 deselected, w tym przebiegi grup A–D.
  Użyto cache CuPy w `.pytest_cache/f17a-cupy` i ustawień `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` zgłasza 154 wcześniejsze problemy.
  Audyt ręcznego `_prev` potwierdził skutek K-096 w `checkpoint` i ujawnił K-198 w zamrożonej kwantyzacji.

### Uzgodnienie planu przed F1.8

- Na polecenie właściciela przyjęto zaległe propozycje (§8). Zmieniono tylko PLAN.md i STATUS.md, bez kodu i testów.
  Stan opisany w prompcie F1.8-P sprawdzono na `fef59ca` skryptami spoza repozytorium.
- Skan AST kopii stanu backendu z chwili importu: 235 aliasów `xp`, 163 `DTYPE`, po 24 `C_DTYPE` i `MIXED_PRECISION`,
  po 2 `SEED` i `SAFE_FACTOR`, 1 `USING`, 24 argumenty domyślne i kilka form pośrednich (K-004). Razem 246 plików.
  Strażnik widzi tylko aliasy `xp`, `DTYPE`, `C_DTYPE` i `MIXED_PRECISION`.
- Krok treningu `Dense` przeszedł na CPU i na GPU wybranym w configu dla `activation="tanh"`, `w_init="he"`,
  `bias=False` i `SGD.step` bez `zero_grad`. Ustawienia domyślne i `zero_grad` blokują K-060, K-095, K-096 i nowe K-199.
- `scatter` z powtórzonymi indeksami daje na GPU także zły forward: 20 z 20 prób z indeksem 400 × 4000
  różniło się od CPU (K-138). Prototypy napraw K-137 i K-138 zgadzały się z PyTorchem i z pętlą na CPU i GPU.

### Weryfikacja F1.7e

- Dodano 53 przypadki na CPU i 47 na GPU. `clip` sprawdza ręczny gradient dla obu granic skalarnych
  i tablicowych w float32 i float64 (D-034, Z-014).
- `logsumexp` sprawdzono względem PyTorcha z zachowaniem i usuwaniem osi. Na obu urządzeniach 14 przypadków
  z nieskończonościami lub pustą osią ma ścisły `xfail` (K-137). Propagacja NaN i gradient dla skończonych
  wyników przechodzą.
- `scatter` korzysta z pętli NumPy zapisującej w porządku C i zapamiętującej zwycięskie zapisy (D-047).
  Mały forward i gradient tablicy bazowej przechodzą na obu urządzeniach. Gradient źródła ma po 6 ścisłych
  `xfail` na CPU i GPU, a różnice skończone dają 6 dodatkowych `xfail` na CPU. Duży forward
  (indeks 400 × 4000 do tablicy 400 × 5) ma `xfail` tylko na GPU (K-138).
- Forward `concatenate(axis=None)` przechodzi w układach C i Fortran, także z hookiem. Trzy przypadki
  backwardu mają ścisły `xfail` na każdym urządzeniu (K-142). Z-017 obejmuje dalszą naprawę w F1.7eN.
- Pełny szybki zestaw dał 3485 passed, 31 xfailed i 67 deselected. `pytest -m gpu` na GTX 1060
  dał 7 passed i 3576 deselected. Grupa A w podprocesie GPU dała 523 passed, grupa B 1072 passed
  i 24 xfailed. W obu pełnych przebiegach było 0 failed.
- `ruff check tests` przechodzi. `ruff check lunarlearn tests` zgłasza 154 wcześniejsze problemy.

### Weryfikacja F1.7eN

- Commit `29d1892` naprawia K-137, K-138 i K-142 oraz aktualizuje ich docstringi. Z testów usunięto markery
  tych trzech K, obejmujące 29 przypadków na CPU i 24 w grupie B na GPU.
- `logsumexp` stosuje zerowe przesunięcie dla nieskończonego maksimum, NaN i pustej redukcji. Dla skończonych
  wyników testy gradientu przechodzą także wtedy, gdy wejście zawiera −inf.
- `scatter` zapisuje największy numer zapisu w każdym miejscu docelowym zgodnie z D-047. Ta sama tablica
  wyznacza wartości wyniku i przepływ gradientu. Dodatkowe próby na CPU i GPU objęły rozgłaszanie indeksu
  oraz źródła, pusty indeks, ujemne indeksy, zachowanie typu bazy i płaskie indeksowanie przez `dim=None`.
- `concatenate(axis=None)` dzieli gradient według liczby elementów i odtwarza kształty wejść. Przeszły
  przypadki z układem Fortran i hookiem aktywacji oraz osobna próba ze skalarem i pustym tensorem.
- Pełny szybki zestaw dał 3514 passed, 0 failed, 2 xfailed (K-004) i 67 deselected. Autograd F1.3,
  rejestr oraz grupy A–D na CPU dały 3338 passed, 0 failed, 1 xfailed (K-004) i 4 deselected.
  `pytest -m gpu` na GTX 1060 dał 7 passed, 0 failed i 3576 deselected. W podprocesach grup A–D
  przeszło odpowiednio 523, 1096, 894 i 658 przypadków.
- `ruff check lunarlearn/core/tensor/ops.py tests` przechodzi. `ruff check lunarlearn tests` zgłasza
  154 wcześniejsze problemy, tyle samo co przed zmianą.

### Weryfikacja F1.8-E, sesja 1

- Wykonano kroki 1–5 na `rework-F1.8`. Między bazą planu `c6dc042` a początkiem sesji `1e3672b` zmieniła się tylko dokumentacja.
  Sprawdzono CuPy 14.2.0 na jednej karcie CUDA. Użyto wspólnego `CUPY_CACHE_DIR=.pytest_cache/cupy` i jednego wątku dla OMP, MKL i OpenBLAS.

| Krok | `pytest` passed | `pytest -m gpu` passed | Co sprawdzono |
|---|---:|---:|---|
| 1 | 3514 | 7 | Stan bazowy zgodny z §2.1 planu. |
| 2 | 3522 | 10 | Rozpoznawanie i transfery tablic, błąd mieszania urządzeń, świeże procesy z `CUDA_VISIBLE_DEVICES=-1`. |
| 3 | 3522 | 14 | Import na CPU bez kontekstu CUDA i bez alokacji w puli. Pierwsze użycie GPU i kolejne przełączenia zgodne z `RandomState`. |
| 4 | 3533 | 15 | CLI, częściowe ustawienia i wycofanie zmian po błędzie. Dodatkowa próba z błędem `cupy.random.seed` potwierdziła zachowanie stanu NumPy i poprzedniego oczekującego seeda. |
| 5 | 3541 | 22 | Cztery konteksty, zagnieżdżanie i ponowne użycie, wyjątki, brak rozgrzewki, wydruku i resetowania generatorów. |

- W każdym przebiegu 0 failed, 2 xfailed na CPU (K-004), 0 skipped i 0 xfailed na GPU. Grupy A–D na GPU dały
  odpowiednio 523, 1096, 894 i 658 passed. `ruff check lunarlearn tests` za każdym razem zgłaszał te same
  154 problemy. Zmienione pliki Pythona i wszystkie testy są czyste.
- W kroku 6 w `tests/core/backend/test_config.py::test_apply_cli_settings` sprawdzić nowy `Tensor` zgodnie z krokiem 4.
  Do tego czasu test używa `backend.xp.zeros`. K-004 nadal dotyczy m.in. `Tensor` i `ops`. K-094 należy do kroku 8.
- K-201 i K-202 z §6 planu potwierdzono osobnymi próbami. K-203 i K-204 były już wpisane. K-206 dotyczy starego silnika.
  Bez nowych pytań do właściciela. Propozycje Z-033 i Z-034 poniżej.

### Przegląd F1.8-C, sesja 1

- Sprawdzono commity `44e9d65`, `abbf92b`, `aa2802d` i `2bdff8a` (kroki 1–5). Poważnych błędów nie znaleziono, kod trzyma się planu.
  Powtórzono `pytest` (3541 passed, 2 xfailed), `pytest -m gpu` (22 passed, 0 skipped) i ruff (154 problemy).
- Z 17 mutacji w kopii repo testy wykryły 14. Dwie niewykryte opisuje K-208. Trzecia, reset `C_DTYPE` przy przełączeniu
  na GPU, jest nieszkodliwa, bo setter dopuszcza tylko float16.
- Import modułów całego pakietu z `device: cpu` nie tworzy kontekstu CUDA, nie ustawia seeda CuPy i nie zajmuje jego puli pamięci.
- Uwagi: K-207 (luka w planie, Z-035) oraz drobne K-208–K-211 (Z-036). Przy rewizji planu doszło K-212. Kodu i testów nie zmieniano.
  Właściciel przyjął Z-035 i Z-036. Naprawy są w krokach 5a i 7 planu F1.8.

### Weryfikacja F1.8-E, sesja 2

- Wykonano kroki 5a, 6, 7 i 8 na `rework-F1.8` po rewizji `d3212bc`. CuPy 14.2.0 widzi jedną kartę CUDA.
  Ustawienia cache i wątków jak w sesji 1.

| Krok | `pytest` passed | xfailed | `pytest -m gpu` passed | Co sprawdzono |
|---|---:|---:|---:|---|
| Przed sesją | 3541 | 2 | 22 | Wyniki zgodne z końcem sesji 1. |
| 5a | 3542 | 2 | 27 | Stan po błędach konfiguracji i rozgrzewki, seed po powrocie na GPU. Test K-208 wykrył obie mutacje w pamięci procesu. |
| 6 | 3543 | 1 | 35 | Urządzenie tensora, CLI, odczyt stanu, niezgodne urządzenie gradientu. Zdjęto marker K-004 z testu domyślnego typu. |
| 7 | 3543 | 1 | 44 | Grupy A–D po przełączeniu, typy nowych tablic, urządzenie maski i indeksów, mieszanie urządzeń oraz K-207. |
| 8 | 3548 | 1 | 47 | Gradient po zmianie typu i CPU→GPU→CPU z niejednorodnym gradientem wejściowym, również w `checkpoint`. Wyrocznią był PyTorch na CPU. |

- Przed sesją i po każdym kroku 0 failed na obu urządzeniach, 0 skipped na GPU. Podprocesy A–D dały kolejno
  523, 1096, 894 i 658 passed. `ruff check lunarlearn tests` za każdym razem zgłosił 154 istniejące problemy.
  Jedynym pozostałym `xfail` jest strażnik K-004. W `core/tensor` skan z §2.2 znajduje tylko `SAFE_FACTOR`.
- Dodatkowa próba z rejestrem op-ów sprawdziła urządzenie wyników i gradientów w 475 przypadkach dla danych CPU
  przy backendzie GPU i 475 dla odwrotnej konfiguracji. Porównanie wartości float32 na obu urządzeniach pozostaje w kroku 11.
  W osobnej próbie `Parameter.to_compute()` z transferem w `checkpoint` dało w obu kierunkach gradient zgodny z PyTorchem.
- K-094 i K-207–K-212 zamknięte. Bez nowych K, Q ani Z. Z-035 i Z-036 wdrożone. K-194 pozostaje do kroku 9.

### Przegląd F1.8-C, sesja 2

- Sprawdzono commity `a992f8f`, `1001d3f`, `8c6db00` i `b77c0b3` (kroki 5a, 6–8). Powtórzono `pytest` (3548 passed, 1 xfailed),
  `pytest -m gpu` (47 passed, 0 skipped) i ruff (154 problemy). Kroki wykonano zgodnie z planem.
- Grupy A–D uruchomiono z danymi na innym urządzeniu niż backend: 3150 passed dla danych CPU i 3133 dla danych GPU.
  Po 38 porażek to funkcje tworzące, które zgodnie z planem używają bieżącego urządzenia.
- Uwagi: K-213 (regresja), K-215 i K-216 oraz luki w testach K-214 i K-217. Na polecenie właściciela dodano krok 8a (Z-037).
  Poprawki i testy z tego kroku sprawdzono w kopii repo: 3553 passed i 1 xfailed na CPU, 65 passed na GPU. Kodu i testów w repo nie zmieniano.

### Weryfikacja F1.8-E, sesja 3

- Wykonano kroki 8a i 9–12 na `rework-F1.8` po rewizji `f5459d9`. CuPy 14.2.0 wykryło jedną kartę CUDA.
  Dla OMP, MKL i OpenBLAS ustawiono po jednym wątku. Pierwszy przebieg używał nowego cache CuPy w katalogu tymczasowym,
  kolejne korzystały z `.pytest_cache/cupy`.

| Krok | `pytest` passed | `pytest -m gpu` passed | Co sprawdzono |
|---|---:|---:|---|
| Przed sesją | 3548 | 47 | Wyniki zgodne z końcem sesji 2. |
| 8a | 3553 | 65 | Jawne konwersje skalarów, surowe tablice CuPy w operacjach z CPU i precyzja `RecurrentDropout`. Cztery przypadki K-214 wykryły usunięcie transferu gradientu w pamięci procesu. |
| 9 | 3614 | 66 | Ponowienia w 1D–3D, układ kolumn, typ wyniku, pierwotny wyjątek i rzeczywisty limit puli CuPy. |
| 10 | 3614 | 66 | Wczytano starszy YAML z `safe_factor`. Wyszukiwanie w `lunarlearn` i `tests` znajduje wyłącznie `core/engine`. |
| 11 | 3614 | 3763 | Grupy A–D w tym samym procesie oraz 469 porównań float32 z danymi na innym urządzeniu niż backend, w obu kierunkach. |
| 12 | 3615 | 3765 | Walidacja przed przeniesieniem, cykle, współdzielone tablice, dane i gradienty bez przechodzenia po grafie oraz przeniesienie modelu i optymalizatora. |

- Przed sesją i w końcowej weryfikacji każdego kroku 0 failed na CPU i GPU, 0 skipped na GPU. Jedyny `xfail` na CPU
  to strażnik K-004 do kroku 16. `ruff check lunarlearn tests` za każdym razem zgłaszał te same 154 problemy.
  `ruff check tests lunarlearn/core/stateful.py` przechodzi.
- W kroku 9 pierwsza próba przydziału wyniku po obliczeniu pierwszej partii nie zmieściła się w limicie puli.
  Rezerwacja wyniku przed pętlą rozwiązała problem. Przy limicie o 30 MiB większym od zajętej pamięci w osobnej próbie
  wejście (16, 8, 64, 64) float32 wymagało zmniejszenia partii do 2. Wynik zgodny z oknami NumPy, limit przywrócony.
- Do kroku 10 włącznie `pytest -m gpu` raportował po jednym teście na podproces grupy. Po kroku 9 grupy A–D
  miały kolejno 523, 1096, 955 i 658 zaliczeń na GPU. Od kroku 11 te 3232 przypadki pojawiają się w głównym wyniku.
  `pytest tests/core --collect-only -q` przed krokiem 11 i po nim wybierał 3495 przypadków CPU. Dodatkowy przebieg
  grup A–D, `test_ops_devices.py` i `test_stateful.py` razem na CPU i GPU dał 6977 passed.
- `Dense(2, activation="tanh", w_init="he", bias=False)` i `Adam` po kroku na CPU przeniesiono na GPU, wykonano
  drugi krok i wrócono na CPU. Wagi oraz oba momenty zgodne z przebiegiem CPU w float64 przy `rtol=1e-10`, `atol=0`.
  Użyto `Parameter.zero_grad()`. K-060, K-095, K-096 i K-199 pozostają do F2.
- Zamknięto K-194 i K-213–K-217. Wdrożono Z-028 i Z-037. Bez nowych K, Q ani Z.

### Przegląd F1.8-C, sesja 3

- Sprawdzono commity `83f42b1`, `5ef31cb`, `2b8d2e8`, `d32c084` i `a127852` (kroki 8a, 9–12). Powtórzono `pytest` (3615 passed, 1 xfailed),
  `pytest -m gpu` (3765 passed, 0 skipped) i ruff (154 problemy). Kroki wykonano zgodnie z planem, poważnych uwag nie ma.
- `col2im2d` pod limitem puli CuPy, wejście (16, 8, 64, 64) float32: całość potrzebuje 193 MiB, partie po jednej próbce 23 MiB.
  Ponowienia kończą się sukcesem od 25 MiB, a nieudana próba nie zostawia w puli swoich tablic.
- Lista 3495 przypadków CPU jest taka sama przed krokiem 11 i po nim, trzy przypadki sigmoidu mają nowe nazwy.
  `optimizer.to("gpu")` po kroku na CPU przenosi cały stan 22 z 23 optymalizatorów. `AdaFactor` nie wykonuje kroku (K-222).
- Uwagi: K-218–K-221 i pusty nagłówek w `backend.py:47`. Na polecenie właściciela dodano krok 12a (Z-038) dla K-218, K-219 i nagłówka.
  Krok sprawdzono w kopii repo: 3621 passed i 1 xfailed na CPU, 3772 passed na GPU. Kodu i testów w repo nie zmieniano.

### Weryfikacja F1.8-E, sesja 4

- Na gałęzi `rework-F1.8` wykonano kroki 12a i 13–15. CuPy 14.2.0 wykryło jedną kartę CUDA. Przed sesją i po każdym kroku, w tym po każdej z sześciu paczek, uruchomiono pełne szybkie testy, `pytest -m gpu` i Ruff. Każdy przebieg miał 0 failed, a zestaw GPU także 0 skipped.

| Krok | `pytest` passed | `pytest -m gpu` passed | Pokrycie |
|---|---:|---:|---|
| Przed sesją | 3615 | 3765 | Wyniki zgodne z końcem sesji 3. |
| 12a | 3621 | 3772 | Transfer `namedtuple` i ścieżka awaryjna składania 1D–3D. Zmiany w pamięci procesu odtwarzające błędny typ lub moduł tablicowy wywołały odpowiednio 12 i 6 porażek w nowych przypadkach. |
| 13 | 3625 | 3772 | Trzy normy względem scikit-learn oraz konwersja listy do tablicy obrazu w typie backendu. |
| 14 | 3628 | 3774 | Leniwa inicjalizacja skalera AMP oraz akumulacja powtórzonych indeksów na CPU i GPU. |
| 15, każda paczka | 3628 | 3774 | Codemod zmienił 238 plików (65, 48, 47, 38, 35 i 5). Każde `--verify HEAD` zakończyło się bez wyjścia. Skan aliasów znajduje jedynie źródło stanu w backendzie i wyłączenia F1.9. |

- Jedyny `xfail` to strażnik K-004 do kroku 16. `ruff check lunarlearn tests` nadal zgłasza 154 wcześniejsze problemy. `ruff check tests` przechodzi.
- Domyślne typy `sample_noise` i `ConvLSTM.reset_state` sprawdzono przy zmianie float32 ↔ float64. `reset_state` sprawdzono jako metodę na prostym obiekcie stanu, ponieważ konstruktor `ConvLSTM` nadal trafia na znany K-060. Próby zapisu stanu i historii objęły tablice z obu urządzeń.
- Zamknięto K-200, K-218 i K-219 oraz wdrożono Z-038. Bez nowych K, Q ani Z.

### Weryfikacja F1.8-E, sesja 5

Na `rework-F1.8` wykonano kroki 16–19. Pełne przebiegi przed sesją i po każdym kroku obejmowały
testy operacji F1.4–F1.7e. CuPy 14.2.0 wykryło jedną kartę. W każdym przebiegu 0 failed i 0 skipped.

| Krok | `pytest` passed | xfailed | `pytest -m gpu` passed | Wynik |
|---|---:|---:|---:|---|
| Przed sesją | 3628 | 1 | 3774 | Jedyny `xfail` to strażnik K-004. |
| 16 | 3663 | 0 | 3774 | 34 fragmenty kodu i skan pakietu. Strażnik sprawdza istnienie wyłączeń do F1.9. |
| 17 | 3664 | 0 | 3775 | Po imporcie na CPU i `use_gpu()` warstwa `Dense(2, activation="tanh", w_init="he", bias=False)` wykonała krok SGD bez `zero_grad`. |
| 18 | 3664 | 0 | 3775 | YAML float32 i fixture float64. Pozostałe testy przeszły bez zmian. |
| 19 | 3664 | 0 | 3775 | Przykład w docstringu backendu pokazuje zmianę typu nowych tablic. Dodatkowo `pytest -m slow` dał 60 passed. |

- W kroku 17 wagi i gradienty na GPU były tablicami CuPy, a aktualizacja zmieniła wagi. Przy tych samych wagach
  początkowych predykcja, gradient i wynik aktualizacji w float32 zgadzały się z CPU, a na CPU z PyTorchem
  (`rtol=1e-4`, `atol=1e-5`). Na CPU sprawdzono też zmiany typu wag, kopii obliczeniowej i `sample_noise`.
- Po każdym kroku `ruff check lunarlearn tests` zgłaszał te same 154 problemy.
  `ruff check tests lunarlearn/core/backend/backend.py` przechodzi.
- K-004 zamknięte. Decyzje D-049–D-055 opisują wdrożony plan. Bez nowych K i Q. Pilne sugestie do F1.9
  to Z-040 i Z-041. Aktualizacja strony po zamknięciu K-004 pozostaje w Z-033. Potwierdzenie M0 należy do F1.11.

### Przegląd F1.8-C, całe zadanie

- Sprawdzono kroki 1–19 i kryterium ukończenia z §1 planu, najdokładniej sesje 4 i 5. Kryterium jest spełnione, poważnych uwag nie ma.
  Powtórzono `pytest` (3664 passed), `pytest -m gpu` (3775 passed, 0 skipped), `pytest -m slow` (60 passed) i ruff (154 problemy).
- Dodatek A z `--verify` nie zgłasza żadnego z 238 plików sześciu paczek. Po imporcie 382 modułów nie ma kopii stanu backendu
  w stałych, polach klas, argumentach domyślnych ani domknięciach poza wyłączeniami z D-055 i tablicami NF4 na hoście.
- Ten sam kod uruchomiono na CPU i po `use_gpu()`. Wyniki 22 optymalizatorów (bez `AdaFactor`, K-222), 21 schedulerów (bez K-226) i 13 aktywacji są zgodne.
  Warstwy, straty i metryki porównano tylko częściowo, bo wiele z nich nie działa jeszcze na CPU (np. K-060).
- Nowe błędy istniały przed F1.8. Tylko na GPU: K-223–K-225, odtworzone też na bazie `c6dc042` z `device: gpu` w YAML.
  Na CPU: K-226–K-229. Propozycje Z-042 i Z-043. Kodu i testów nie zmieniano.

### Audyt przed wznowieniem F1.9, punkt 1

- Sprawdzono wszystkie 36 definicji w `core/engine/engine.py` i dodatkowe nazwy eksportowane w `__init__.py`. Mapa jest w §4.1.
- Wstrzymano F1.9 przed usunięciem silnika. Jawne straty od logitów i autograd pokrywają obliczenia, a D-053 pokrywa cel ścieżki awaryjnej. Brakuje automatycznego wyboru fuzji po parze aktywacja–strata, dyspozycji po `fusion_type` i estymatora partii. Q-11 i pilna Z-044 dotyczą zakresu ich zastąpienia.
- Po zatrzymaniu właściciel przyjął Z-044 i Z-045 (D-056). Przed decyzją sprawdzono na CPU w float64 wszystkie sześć fuzji z `check_for_fusion`. Gradient względem logitów z autogradu zgadza się z wyprowadzonym ręcznie wzorem połączonej pochodnej (największa różnica 2e-16). Przy okazji znaleziono K-231.
- Przed zmianami kodu `pytest` dał 3664 passed, 3835 deselected, 0 failed i 0 xfailed w 117,48 s. Nadal występuje K-036. `ruff check lunarlearn tests --statistics` zgłosił wcześniejsze 154 problemy.
- Na CPU potwierdzono K-230 w docstringu `CrossEntropy` (Z-045). Otwarte problemy z promptu F1.9 czekają na wznowienie zadania.

### Weryfikacja F1.9 po wznowieniu

- Wykonano osiem punktów zadania w osobnych commitach. Usunięto `core/engine/` zgodnie z D-005 i D-056, a cztery pomocniki konfiguracji przeniesiono do `utils/serialization.py`. Pięć testów sprawdza JSON, w tym odtworzenie rekordu historii jako słownika i odtworzenie stanu skalera.
- Wyszukiwanie w źródłach pakietu i testach potwierdziło brak importerów `conv2d.py` i `conv2d_transpose.py`. Usunięto oba moduły i odpowiadające wyłączenia strażnika. Trzy skrypty treningowe przeniesiono do `examples/` z identyczną treścią. K-026 czeka na F7.
- Wszystkie 68 klas z argumentem `pretrained` zgłasza oczekiwany błąd z nazwą konkretnego modelu. Próby ścieżek `get_submodule` objęły korzeń, zwykłą nazwę i indeks listy. Tokenizer nadal zbiera i zalicza 43 przypadki. Import po usunięciu `__pycache__` przeszedł z `-W error::SyntaxWarning`.
- Strażnik zaliczył 43 przypadki i skan pakietu bez tymczasowych wyłączeń. Próba na przeniesionym `examples/train_dino.py` wykryła dwa wywołania `ops.l2_normalize` przy imporcie.
- `pytest` dał 3744 passed, 3834 deselected, 0 failed, 0 skipped i 0 xfailed w 84,15 s. Pozostało 55 ostrzeżeń dotyczących CUDA i obliczeń brzegowych z `log` oraz `power`. Ostrzeżenie K-036 zniknęło.
- `ruff check lunarlearn tests --statistics` zgłosił 96 istniejących problemów (poprzednio 154). Porównanie plików z `34039a3` potwierdziło brak nowych zgłoszeń Ruff.
- Zamknięto K-020, K-024, K-025, K-036, K-053 i K-206. Potwierdzono K-232, K-233 i K-234 poza zakresem. Z-047 dotyczy F3 i F7. Brak nowych pytań do właściciela.

### Weryfikacja F1.10, etap T

| Grupa na CPU i GPU | Passed | Strict xfail | Problemy |
|---|---:|---:|---|
| `tests/amp/test_amp.py` | 17 | 9 | K-193, K-235–K-237 |
| `tests/amp/test_loss_scaler.py` | 2 | 14 | K-238–K-243 |
| `tests/core/tensor/test_parameter.py` | 18 | 2 | K-244 |

- W tych plikach przed dodaniem markerów było 37 zaliczeń i 25 porażek. Żadna pojedyncza przyczyna nie przekracza 30% przypadków. Testy D-013 dla domyślnego YAML i braku klucza pozostają w `tests/core/backend/test_config.py`.
- Testy K-193 na CuPy sprawdzają typ argumentów funkcji wykonującej operację, wynik i gradient ze wzoru oraz zgodność z wywołaniem bez AMP. Powtórzone wejścia obejmują `add(x, x)` i `stack([x, x])`. Publiczne `astype` nie przenosi hooków.
- PyTorch 2.15.0+cpu udostępnia `torch.amp.GradScaler("cpu")`. Po kolejnych krokach przy skali początkowej 16, interwale 2 i inf/nan na pozycjach 2 i 6 zwrócił 16, 8, 8, 16, 16, 8, 8, 16, 16, 32. Na CPU skaler dynamiczny już odtwarza tę sekwencję.
- Szybki zestaw przeszedł z 8 strict xfail. Ruff dla testów przechodzi, dla całego repozytorium pozostaje 96 zgłoszeń. Ustawienia cache CuPy i wątków jak w F1.8. K-245 i Z-048 dotyczą integracji z `Trainer`.

### Weryfikacja F1.10, etap N

- Po commicie testów `c0f304d` przejrzano wyrocznie. Dla wariancji populacyjnej pochodna to 2(x − średnia)/n. Hook mnoży ją przez 3. Wartości są dokładnie reprezentowalne w float16. Dodatkowe porównanie z wyłączonym AMP dopuszcza błąd względny równy epsilon float16. Suma wkładów 1 i 2⁻¹² sprawdza akumulację w masterze float32. Skaler dynamiczny porównano po każdym kroku z PyTorchem na CPU.
- Przed zdjęciem markerów wszystkie 62 przypadki z tabeli przeszły z `--runxfail`. Po zdjęciu 25 markerów porównanie AST potwierdziło identyczne ciała funkcji i klas w trzech plikach. K-193 i K-235–K-244 zamyka drugi commit F1.10, bezpośrednio po `c0f304d`.
- Dodatkowa próba z SGD na CPU i GPU objęła dwa modele, odrzucenie kroku z inf, kolejny krok po wyzerowaniu gradientów oraz clipping w miejscu i przez zastąpienie tablicy. Dla wagi 1, gradientu 3, progu 2 i współczynnika uczenia 0,25 oba sposoby dały 0,5.
- Szybki zestaw trwał 94,85 s, GPU 116,51 s. `ruff check tests lunarlearn/amp lunarlearn/core/tensor/parameter.py` przechodzi. W całym projekcie 95 zgłoszeń wobec 96 przed zadaniem. Bez nowych Q. K-245 pozostaje otwarte do przydziału w F1.11.

### Przegląd F1.10-C

- Na `c558c05` `pytest` dał 3757 passed, a `pytest -m gpu` 3807 passed. Hooki sprawdzono dla 26 wyrażeń w float16 i float32, w tym dla powtórzonych wejść i operacji złożonych. Liczba wywołań, wyniki i gradienty z AMP i bez AMP są zgodne. Bez zastrzeżeń: wyrocznie i tolerancje, inf/nan i wzrost skali dla jednego modelu, `state_dict`, master w float32, float64 przy wyłączonym AMP.
- K-242 i K-243 są naprawione częściowo. Pozostałe przypadki mają numery K-248 i K-246. Nowe są też K-247 i K-249–K-253. Regresją z F1.10 jest tylko K-250. Przyczyny K-247, K-249, K-252 i K-253 istniały wcześniej.
- Luka w testach: `tests/amp` (42 testy na CPU i GPU) przechodzi także po zamianie `if index == STATE.loss_index` na `if True` oraz po usunięciu `return ready` po porównaniu tablic (`amp/amp.py:213–224`). Próby z dwoma modelami i podmianą tablicy opisane w etapie N nie trafiły do testów. Uzupełnia to F1.10a.
- Opis commita `c558c05` podaje K-242 i K-243 jako naprawione w całości i nie tłumaczy przyczyny K-235. Historii nie zmieniamy, obowiązują wpisy w §6.
- Prototyp poza repo (osobna aktualizacja skali, wyniki redukcji w float32) usunął K-246–K-250. Przy skali startowej 1024 i `cross_entropy` dla 4 próbek liczba pominiętych kroków spadła z 9 do 0 na 80. Z pełnego zestawu CPU i GPU (bez `slow` i `network`) przeszło 7556 testów. Padło 8, wszystkie w `tests/amp`, bo zapisują obecny kontrakt. Wymienia je prompt F1.10a.
- Skala 65536 może nadal dać inf, gdy |dL/da| ≥ 1 dla aktywacji float16, np. dla średniej z jednego elementu. Tak samo jest w PyTorchu i właśnie wtedy skala ma spaść.

### Weryfikacja F1.10a (T)

| Grupa na CPU i GPU | Passed | Strict xfail | Problemy |
|---|---:|---:|---|
| `tests/amp/test_amp.py` | 25 | 7 | K-246 (6), K-250 (1) |
| `tests/amp/test_loss_scaler.py` | 14 | 19 | K-247 (15), K-248 (1), K-249 (2), K-251 (1) |

- Z `--runxfail` te same 26 przypadków na 65 kończy się porażką. K-247 obejmuje brak `update()` i `amp.update_scale()` oraz brak `RuntimeError` przy ponownym odskalowaniu lub kroku przed aktualizacją. Bez skalowania oba wywołania można powtarzać. K-242 i K-243 pozostają częściowo naprawione.
- Dla 4 próbek i S = 65536 gradient mastera po podzieleniu przez S porównano z PyTorchem na CPU w float32 (rtol = ε float16, atol = 0). Na kopii poza repo jawne podniesienie precyzji wejść do float32 przed redukcją dało zgodność dla wszystkich 4 operacji i obu wariantów celu MSE. Bez tego surowy cel CuPy daje inf zamiast 90 000. Test skalowania straty float16 z negacji przechodzi.
- Dwa optymalizatory SGD i `torch.amp.GradScaler("cpu")` sprawdzają gradienty, pominięcie kroku z inf oraz wspólną skalę. Dla interwału 1 oba kroki mają użyć 16. Dopiero aktualizacja daje 32 po sukcesie lub 8 po inf w dowolnej kolejności kroków.
- Na kopii poza repo z `--runxfail` zasymulowano aktualizację po kroku i zapamiętanie odskalowania do końca iteracji. Próby kontrolne przeszły. Wszystkie 8 prób z błędem wykryło pominięcie lub powtórzenie dzielenia przed clippingiem (48 lub 0,1875 zamiast 3), po clippingu (0,125 zamiast 2 przy powtórzeniu) albo w drugiej ręcznej iteracji (−32 lub −0,125 zamiast −2).
- `ruff check tests` przechodzi. W `ruff check lunarlearn tests` pozostaje 95 zgłoszeń. Bez nowych K, Q i Z. D-058 i Z-049 pozostają podstawą F1.10aN.

### Weryfikacja F1.10aN (N)

- Wdrożono D-058 w `267fb8a`. Własna pętla AMP wywołuje `scale_loss(loss).backward()` dla każdej straty, opcjonalnie `unscale_grads(model)` przed przycięciem, potem `step_if_ready(optimizer, model)` dla każdego modelu i raz `update_scale()`, także po pominięciu kroku. Przy bezpośrednim użyciu skalera służy do tego `update()`.
- Dodano pięć wywołań aktualizacji w czterech plikach. W GAN kroki D i G są osobne. Kolejność w `Trainer` pozostaje bez zmian (K-245, Z-048). Poza zakresem są też K-252 i K-253.
- `tests/amp` na CPU i GPU z `--runxfail` przed naprawą dało 39 passed i 26 failed, po naprawie 65 passed. Porównanie z `9b8452a` po odjęciu 15 markerów K-246–K-251 wykazało identyczną treść obu plików testowych.
- Na GPU `cross_entropy` dla czterech próbek wykonało 80 z 80 kroków od S = 1024, osiągając 65536 po 30 krokach. Na CPU potwierdzono wspólną skalę przy akumulacji po wyłączeniu `autocast`, zwolnienie modeli po aktualizacji także po inf oraz zachowanie pól konfiguracji i checkpointu (D-057). Odtworzenie stanu pomija oczekujące wyniki kontroli gradientów.
- Pełny szybki zestaw trwał 91,70 s, GPU 103,72 s. `ruff check tests lunarlearn/amp` przechodzi. `ruff check lunarlearn tests` nadal zgłasza 95 problemów, w zmienionych plikach tylko wcześniejsze B905 w `gan.py:57`. Samo `ruff check` obejmuje też 16 zgłoszeń w `examples/` (111 łącznie).
- Poza zakresem potwierdzono na GPU K-254 i K-255. Propozycja Z-050, bez nowych pytań do właściciela.

### Przegląd F1.10aN-C

- Naprawy K-246–K-251 są poprawne i zgodne z D-058. Diff testów w `267fb8a` to wyłącznie usunięte markery xfail (porównanie AST). F1.10a zmieniło tylko 5 testów wymienionych w prompcie. Na kopii `267fb8a` `pytest` dał 3774 passed, a `pytest -m gpu` 3813 passed. Ruff zgłasza 95 problemów.
- Przywrócenie błędu na kopii za każdym razem wywraca `tests/amp`: zmiana skali w `unscale_grads` 5 testów, tożsamość tablic 3, zależność od `STATE.active` 2, redukcja w typie wejścia 7, strata bez hooków 1.
- Z `torch.amp.GradScaler("cpu")` porównano losowe sekwencje po 12 iteracji dla dwóch modeli (400 na CPU, 40 na GPU) z inf/nan, akumulacją, blokami `autocast(enabled=False)` i clippingiem w miejscu oraz przez podmianę. Wagi, skala i licznik są zgodne. Po aktualizacji nie zostaje stan ani referencja do modelu. `cross_entropy` dla 4 próbek wykonuje 80 z 80 kroków (na `c558c05` 71). Pola `state_dict` i konfiguracji bez zmian.
- Regresja z `267fb8a`: `loss_scaled` zeruje tylko `update_scale()`, więc iteracja przerwana po `scale_loss` zostawia skalowanie włączone także przy wyłączonym AMP. Dotyczy `LRFinder` (K-254) i `Trainer` po odrzuceniu kroku (K-245). Dla straty 3 i S = 1024 następne `scale_loss` daje 3072, na `c558c05` dawało 3.
- Luka w testach: `tests/amp` (65 testów) przechodzi także po każdej z tych zmian: brak skalowania kolejnej straty po `autocast(enabled=False)` (`amp/amp.py:179`), brak zerowania `loss_scaled` w `update_scale()` (`:248`), brak referencji do modelu (`:207`), brak czyszczenia `_found_inf` w `load_state_dict` (`amp/loss_scaler.py:193`), zapis `_found_inf` w `get_config` (`:36`) i usunięcie pięciu wywołań `update_scale()` w `Trainer`, `GAN`, `LRFinder` i `LogisticRegression`. Z-051.
- Te cztery klasy nie działają jeszcze bez obejść (K-060, K-095, K-231, K-257, K-258). Wywołania `update_scale()` sprawdzono na uproszczonych modelach z podmienionymi fragmentami, nie w pełnym treningu.
- Opis commita `267fb8a` nie podaje przy K-248, że drugie dzielenie wymagało też `scale_loss` drugiego modelu, a nie samej podmiany tablicy. Historii nie zmieniamy, obowiązuje wpis w §6.

### Weryfikacja F1.10b (T+N)

- Commit `28a7f32` dodaje sześć przypadków testowych na CPU. Wspólna skala przy akumulacji daje gradient 8, zgodnie z `torch.amp.GradScaler("cpu")`. Zestaw `tests/amp` na CPU dał 35 passed i 36 deselected, bez xfail.
- Na tymczasowej kopii poza repozytorium każda zmiana wywołała porażkę odpowiedniego nowego testu. Zależność tylko od `STATE.active` dała gradient 3,3125 zamiast 8. Brak wyzerowania `loss_scaled` dał stratę 80 zamiast 5. Brak referencji do modelu dał dwie porażki, dla wykonanego i pominiętego kroku. Pozostawienie `_found_inf` po `load_state_dict` zmniejszyło wczytaną skalę z 32 do 16. Zapis `_found_inf` w `get_config` zmienił konfigurację po wykryciu inf.
- K-259 zamknięto w commicie `F1.10b: Document AMP unscaling and interrupted iterations`. Porównanie AST potwierdziło, że w `amp/amp.py` zmieniły się wyłącznie dwa docstringi. Integracje z `Trainer`, `LRFinder`, `GAN` i `LogisticRegression` są przypisane odpowiednio do F2.7, F3 gr. 7, F7 i F5 (Z-051).
- `ruff check` zgłasza 111 wcześniejszych problemów, z czego 95 w `lunarlearn` i `tests`. Oba zmienione pliki Pythona przechodzą Ruff. Bez nowych K, Q i Z.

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

### Kamienie milowe

| ID | Kryterium | Status |
|---|---|---|
| M0 | Wszystkie podpakiety się importują; rdzeń (ops + autograd) zgodny z PyTorchem; przełączanie CPU/GPU działa | ✓ 2026-12-13 (F1.11, `68d34b8`) |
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
| Backend CPU/GPU, config | `core/backend/` | Rdzeń | L4 | L4 | Pomocniki, konteksty, CLI, stan generatorów i wycofanie zmian po błędach sprawdzone na CPU/GPU. Po `use_gpu()` predykcja, gradient i krok SGD w float32 zgadzają się z CPU. Wynik CPU potwierdzony w PyTorchu. Strażnik K-004 przechodzi. |
| Tensor, Parameter, autograd | `core/tensor/tensor.py`, `parameter.py`, `utils.py` | Rdzeń | L4 | L4 | Gradienty, hooki, kopie, maski i promocja typów sprawdzone na CPU. Transfery z gradientem i `checkpoint` zgodne z PyTorchem, także na CuPy. Sprawdzono wczytywanie danych i gradientów między urządzeniami oraz narzędzia konwolucji i interpolacji grupy C. F1.7dN potwierdza zwalnianie wyników pośrednich w `checkpoint` (K-195). Sprawdzono rzeczywisty brak pamięci w puli CuPy i ponowienia po `MemoryError` (K-194). Otwarte K-015 oraz K-099, K-106, K-109, K-220, K-221, K-253 (F3 gr. 0) i K-252 (F2.7). |
| Operacje (114 funkcji) | `core/tensor/ops.py` | Rdzeń | L4 | L4 | Grupy A–D przechodzą przypadki z rejestru na CPU i GPU, w tym hooki, krańce sigmoidu i zakres etykiet. Grupa C obejmuje ścieżki awaryjnego przetwarzania kolumn z F1.7c, a grupa A granice `clip` z F1.7e. Grupa B przechodzi przypadki brzegowe `logsumexp`, powtórzonych zapisów `scatter` i gradientów `concatenate(axis=None)`. Testy A–D działają po przełączeniu w jednym procesie. 469 przypadków float32 sprawdza urządzenie wyników i gradientów przy przeciwnym ustawieniu backendu. K-109 pozostaje poza tym pokryciem. |
| Mixed precision | `amp/` | Rdzeń | L4 | L4 | D-058 wdrożona. Redukcje i straty zachowują typ mastera. Potwierdzono gradienty na CPU i GPU, na CPU również wspólną skalę dwóch modeli względem `torch.amp.GradScaler`. F1.10b pokrywa akumulację, przerwanie iteracji, zwalnianie modeli oraz stan skalera. Integracja z `Trainer` czeka na K-245 i K-252 (F2.7). |
| Module, kontenery, Stateful | `nn/*.py`, `core/stateful.py` | Rdzeń | L4 | L1 | `Stateful.to` na `Module` przenosi stan w obu kierunkach z zachowaniem cykli i współdzielenia. Testy pozostałych metod i kontenerów w F2.1. K-260–K-264. |
| Aktywacje, inicjalizacje | `nn/activations/`, `nn/initializations/` | Rdzeń | L4 | L0 | K-096, K-113, K-201, K-202, K-265–K-267 (F2.2) |
| Warstwy | `nn/layers/` | Rdzeń | L4 | L0 | `Dense` z `tanh`, `he` i bez biasu przechodzi wznowienie treningu z Adamem i krok SGD po zmianie urządzenia. Predykcja i gradient w tym wariancie zgodne z PyTorchem i między CPU a GPU (L4 dla tego wariantu). K-013, K-060, K-061, K-098, K-161, K-162, K-169, K-199, K-268, K-269, K-291–K-296, K-299. `conv2d.py` i `conv2d_transpose.py` usunięto zgodnie z D-006. `spectralnorm.py` → dokończyć jako wrapper (D-007). |
| Funkcje strat | `nn/loss/` | Rdzeń | L4 | L0 | YOLOLoss zależy od `train/models/detection/utils.py`. Wartości i gradienty CrossEntropy, MSE i strat binarnych zgodne z PyTorchem w sondzie F1.11. K-230, K-231, K-287. |
| Optymalizatory (23) | `nn/optim/optimizers/` | Rdzeń | L4 | L0 | `Adam` ma test przeniesienia stanu po pierwszym kroku i zgodności drugiego kroku z CPU (L1 dla tego wariantu). Dla `SGD` sprawdzono jeden krok bez biasu na CPU i GPU względem wzoru `W − lr · grad` z gradientem PyTorcha. K-095, K-204, K-222, K-270–K-273, K-288, K-297 |
| Schedulery (22), LR finder | `nn/optim/schedulers/`, `lr_finder/` | Zostaje | L2 | L0 | K-226, K-254 |
| Regularyzatory | `nn/regularizers/` | Zostaje | L2 | L0 | jacobian, hessian_trace (i inne wymagające pochodnych 2. rzędu — do ustalenia w F3) **zamrożone** (D-008, K-014). K-298. |
| Reparametryzacje wag | `nn/normalization/` | Zostaje | L2 | L0 | K-015, K-097 |
| ResBlocki, Inception, DeepSupervision | `nn/resblocks/`, `nn/inception/`, `nn/deepsupervision/` | Zostaje | L3 | L0 | |
| Transformer, attention | `nn/transformer/` | Zostaje | L3 | L0 | F1.7N dodało `ops.elu` używane w linear attention. Otwarte K-035 i brak `__init__.py` w `transformer/utils/`. |
| GAN | `nn/gans/` | Zostaje | L3 | L0 | `sample_noise` używa aktualnego typu wag przy włączonym i wyłączonym AMP (L1 dla tego pomocnika). K-255 dotyczy kar gradientowych, K-256 zwracanych strat, K-231 konstruktora `GANLoss`. |
| Trainer | `train/trainer.py` | Rdzeń | L3 | L0 | Kolejność importów zweryfikowana w F1.1 (K-028). Otwarte K-245, K-252, K-257, K-282–K-285 (F2.7) i K-286 (F4). W sondzie F1.11, po tymczasowych poprawkach, przeucza partię na CPU i GPU. |
| Callbacki, metryki, grad processor, scheduler manager, freeze manager | `train/callbacks/`, `metrics/`, `gradient_processor/`, `scheduler_manager/`, `freezemanager/`, `utils/` | Zostaje | L2 | L0 | K-023 i K-286 (F4), K-258, K-279–K-281, K-289 (F2.6a) |
| Finetuning (LoRA, adaptery…) | `train/finetuning/` | Zostaje | L3 | L0 | |
| Zoo: vision | `train/models/vision/` | Zostaje | L1 (ResNet: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. Otwarte K-035, K-060, K-233. |
| Zoo: nlp | `train/models/nlp/` | Zostaje | L1 (GPT-2 mały: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. Otwarte K-232. |
| Zoo: segmentation | `train/models/segmentation/` | Zostaje | L1 (U-Net: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. |
| Zoo: detection | `train/models/detection/` | Zostaje | L1 | L0 | `FasterRCNN` i publiczne komponenty eksportowane od F1.1 (D-015) |
| Zoo: diffusion, hybrid | `train/models/diffusion/`, `hybrid/` | Zostaje | L1 (DDPM toy: L3) | L0 | |
| Skrypty treningowe | `examples/train_yolo.py`, `examples/train_clip.py`, `examples/train_dino.py` | Zostaje | — | — | Przeniesione zgodnie z D-011. K-026 otwarte. |
| DataLoader, splity, collate | `data/dataloader/` | Rdzeń | L3 | L0 | K-223, K-274, K-277, K-278 (F2.6), K-059 (F6) |
| Pobieranie zbiorów | `data/datasets/` | Zostaje | L2 | L0 | K-059, K-275, K-276, testy `network` |
| Augmentacje | `data/augmentation/` | Zostaje | L2 | L0 | Konwersja listy do tablicy obrazu używa typu backendu (L1 dla pomocnika). K-059. |
| Generatory syntetyczne | `data/synthetic/` | Zostaje | L2 | L0 | K-030 (`train_test_split_interactions.py`), K-225, K-227–K-229 |
| Klasyczne ML | `ml/` (10 podpakietów) | Zostaje | L2 | L0 | `Normalizer` zgodny ze scikit-learn dla `l1`, `l2` i `max`. Akumulacja wierszy z powtórzonymi indeksami sprawdzona na CPU i GPU. K-224. |
| Tokenizery | `tokenizer/` | Zostaje | L2 | L2 | Scalenia BPE i prawdopodobieństwa Unigram potwierdzone obliczeniami ręcznymi. Sprawdzono segmentację, zapis i odczyt oraz oba silniki regex. Otwarte K-046. |
| Logi, serializacja, pasek postępu | `utils/` | Zostaje | L2 | L0 | Zapis i odczyt przez JSON danych historii oraz konfiguracji i wartości zagnieżdżonych (L1 dla serializacji). Otwarte K-234, K-290. |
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
| D-060 | 2026-12-13 | **Autograd tylko dla liczb rzeczywistych** (odpowiedź na Q-8, K-109). Obliczenia w przód na liczbach zespolonych pozostają dozwolone. `requires_grad=True` dla tensora zespolonego i `backward` przez wynik zespolony zgłaszają czytelny błąd zamiast zwracać gradient bez sprzężenia. Biblioteka nie używa nigdzie autogradu zespolonego. Wdrożenie: F3 gr. 0. |
| D-061 | 2026-12-13 | **Moduły i wagi jak w PyTorchu** (K-260–K-266). `parameters()` i `train`/`eval` obejmują całe drzewo, także listy i Parameter wprost w Module, a wspólna waga pojawia się raz. Nazwy to ścieżki dla `get_submodule`, np. `0.W` w `Sequential`. `state_dict()` zwraca niezależną kopię, a stan wczytany do leniwej warstwy działa od pierwszego forwardu. Wagi mają układ `(out, in, *kernel)` i z niego wynika fan_in, a `gain` działa dla każdej inicjalizacji. Wdrożenie: F2.1N, F2.2N, konwolucje i komórki RNN w F3 gr. 1 i 4. |
| D-062 | 2026-12-13 | **`Parameter.to_compute()` rzutuje tylko wewnątrz aktywnego `autocast()`** (K-252), jak w PyTorchu. Samo `mixed_precision: true` bez `autocast` nie zmienia typu wag. Dotąd decydowała tylko flaga, więc wagi były w float16 mimo wyłączonego skalowania straty. Pięć testów, które zakładały stare zachowanie, dostosowuje F2.7. |
| D-063 | 2026-12-13 | **Zanik wag** (K-270, K-271, K-288). Optymalizator z argumentem `weight_decay` stosuje go bez ustawiania `enable_weight_decay`. Zanik liczy się od wag sprzed kroku: θ ← θ(1 − lr·wd) − lr·u, jak w publikacji o AdamW i w PyTorchu. Licznik kroków do korekcji obciążenia jest osobny dla każdego parametru. Wdrożenie: F2.5N, pozostałe optymalizatory w F3 gr. 6. |
| D-064 | 2026-12-13 | **Kontrakt pętli treningowej** (K-280, K-282–K-285, K-289). `GradientProcessor.accumulate()` liczy wykonane `backward`, a `process()` wywołuje się raz na krok, po odskalowaniu. Gradient jest średnią z faktycznej liczby partii, więc niepełna grupa na końcu epoki też daje poprawny krok. NaN/inf jest wykrywany przed clippingiem, a odrzucony krok zeruje gradienty. `evaluate` waży wyniki liczbą próbek i przywraca tryb modelu. `train(epochs=n)` oznacza łączną liczbę epok. Model nie musi przyjmować `return_activations`. Wdrożenie: F2.6aN i F2.7N. |

### 4.1. Mapa `core/engine/engine.py` → odpowiedniki (weryfikacja F1.9)

| Funkcje w `engine.py` | Odpowiednik w nowej strukturze lub wynik weryfikacji |
|---|---|
| `initialize_weights` | `nn/initializations/initializations.py`, `initialize_weights` oraz `get_initialization`. |
| `initialize_layers` | `Sequential.forward` wywołuje warstwy po kolei. Leniwą inicjalizację wykonują metody `forward` warstw, np. `Dense.forward` i `ConvND.forward`. |
| `initialize_parameters` | `initialize` w `Dense`, `ConvND`, `ConvTransposeND`, `BatchNorm`, klasach pooling i `Flatten`. `Module.parameters` zbiera parametry. |
| `activation` | `nn/activations/activations.py`, `get_activation(name)(x)`. |
| `activation_derivative` | `Tensor.backward(grad)` na wyniku aktywacji, np. `ops.sigmoid` lub `ops.softmax`. |
| `random_mini_batches` | `data/dataloader/dataloader.py`, `DataLoader(ArrayDataset(X, Y), batch_size=..., shuffle=True)` dla danych z próbkami na osi 0. |
| `order_mini_batches` | Ten sam `DataLoader` z `shuffle=False`. |
| `learning_rate_decay` | `SchedulerManager.step` i klasy `LinearWarmup`, `TimeBased`, `MultiStep`, `StepBased`, `FixedStep`, `ExponentialDecay`, `PolynomialDecay`, `CosineAnnealing`, `WarmRestartsCosineAnnealing` (K-226), `CyclicLR`, `ReduceLROnPlateau`. Scheduler wybiera konfiguracja treningu. |
| `n_correct_outputs` | `ops.sum(ops.argmax(Y, axis=0) == ops.argmax(Y_pred, axis=0))` zachowuje liczbę trafień dla dawnego układu osi. |
| `forward_propagation` | `Sequential.forward` i `Module.__call__` wykonują forward. Tensor ma rejestrację hooków przez `register_activation_hook`. |
| `compute_loss` | `Trainer.train` wywołuje `self.loss_fn` i dodaje `self.regularizer(self.model)`. Klasy strat to `MeanSquaredError`, `MeanAbsoluteError`, `Huber`, `BinaryCrossEntropy` i `CrossEntropy`. |
| `compute_loss_derivative` | `Tensor.backward()` na wyniku wybranej straty. Dla softmax + CE ścieżka od logitów prowadzi przez `ops.cross_entropy`. |
| `backward_propagation` | `Tensor.backward` propaguje gradient grafem i wywołuje hooki dodane przez `register_grad_hook`. |
| `dW_regularization` | `L1.loss`, `L2.loss`, `ElasticNet.loss` w `nn/regularizers/`. `Trainer.train` dodaje karę przed `backward()`. |
| `print_epoch_info` | `utils/bar/bar.py`, `bar.update` i `bar.finish` wywołane w `Trainer.train`. |
| `add_history` | `utils/loggers/history.py`, `History.add` wywołane w `Trainer.train`. |
| `zero_padding` | `ops.pad` ze stałą wartością 0. `ConvND.initialize` wylicza `same`, a `ConvND.forward` dopełnia NCHW przed pobraniem okien. |
| `conv2D_kernel_operation` | `ConvND.forward`, iloczyn `ops.matmul(W_g, X_col)` i dodanie biasu obliczają sumy po oknach. |
| `create_mask_from_window` | `window == ops.max(window)`. Tę samą maskę remisów liczy `_extreme_reduction` w kroku wstecznym `ops.max`. |
| `distribute_value` | `ops.mean(...).backward(dZ)` na oknie rozdziela `dZ` równomiernie. Bez grafu tę samą tablicę daje `ops.ones(shape) * (dZ / (H * W))`. |
| `safe_batch_size` | Świadomie bez następcy (D-056). Brak funkcji zwracającej rozmiar wyliczony z wolnej pamięci. Ścieżkę awaryjną zastępuje `core/tensor/utils.py`, `_halve_on_memory_error` (D-053). |
| `im2col_vectorized` | `core/tensor/utils.py`, `_im2col2d_vectorized`. |
| `im2col_safe_batch` | `core/tensor/utils.py`, `_im2col_batched`. |
| `im2col` | `core/tensor/utils.py`, `im2col` → `im2col2d` dla NCHW. |
| `col2im_vectorized` | `core/tensor/utils.py`, `_col2im2d_vectorized`. |
| `col2im_safe_batch` | `core/tensor/utils.py`, `_col2im_batched`. |
| `col2im` | `core/tensor/utils.py`, `col2im` → `col2im2d` dla NCHW. |
| `unscale_grads` | `amp/amp.py`, `unscale_grads` deleguje do `BaseLossScaler.unscale_grads` lub `DynamicLossScaler.unscale_grads`. |
| `check_for_fusion` | Świadomie bez następcy (D-056). Brak selektora, który rozpoznaje parę aktywacja–strata. `Trainer.train` wywołuje przekazaną stratę na wyjściu modelu. |
| `fuse` | Świadomie bez następcy (D-056). Brak dyspozytora po `fusion_type`. Dla `sigBCE` i `softCCE` są odpowiednio `ops.binary_cross_entropy_with_logits` i `ops.cross_entropy`, wywoływane na logitach. Dla `sigMSE`, `TanMSE` i `linMSE` gradient liczy `Tensor.backward` na `ops.mean_squared_error` po odpowiedniej aktywacji. `linMAE` odpowiada `ops.mean_absolute_error` i `Tensor.backward`. |
| `iou` | `train/models/detection/utils.py`, `box_iou_xyxy` dla par prostokątów, oraz `ops.bbox_iou`. |
| `serialize_value`, `deserialize_value`, `load_from_config`, `object_from_config` | Przeniesione do `utils/serialization.py` w F1.9 (D-005, K-020). |
| `accuracy` | `train/utils/utils.py`, `accuracy`. |

`core/engine/__init__.py` wymienia też pięć nazw bez definicji w `engine.py`. W `GradientProcessor.process` odpowiadają im `centralize` (`centralize_grads`), `clip_norm` (`clip_grads`), `clip_norm_per_layer` (`clip_grads_per_layer`) i `clip_value` (`clip_grads_value`). `process_grads` odpowiada całej metodzie `process`.

### 4.2. Otwarte pytania do właściciela

Brak.

Rozstrzygnięte: Q-1 → D-007 · Q-2 → D-013 · Q-3 → D-014 · Q-4 → D-015 · Q-5 → D-059 · Q-6 → D-028 · Q-7 → D-031 · Q-8 → D-060 · Q-9 → D-038 · Q-10 → D-041 · Q-11 → D-056 · Q-12 → D-058.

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
  - `Module.named_parameters`, `named_modules`, `get_submodule` i `set_submodule` importują
    `BaseLayer` z `nn.layers.base_layer`. `BaseLayer` importuje `Module` z `nn.module` na poziomie modułu.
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

Format: `K-xxx` — `plik:linia` — objaw — (podejrzana) przyczyna. Jeden wpis na **jedną przyczynę**, nie na test.
Status: `otwarte` / `naprawione (commit)` / `zamrożone`. Nowe wpisy dodawaj na końcu z kolejnym numerem.
Ścieżki względem `lunarlearn/`.

| ID | Status | Miejsce | Opis |
|---|---|---|---|
| K-001 | naprawione (`ef7f9ef`) | `core/tensor/tensor.py`, `core/tensor/utils.py` | `from ops import …`, `from utils import …` i `import ops` szukały modułów najwyższego poziomu. W kroku 4 F1.1 użyto jawnych importów względnych. |
| K-002 | naprawione (`a2cd977`) | `core/tensor/tensor.py:2`, `core/tensor/parameter.py:3`, `core/stateful.py` | Rdzeń importował `Stateful` przez `nn/__init__.py`, co tworzyło cykl `core ↔ nn`. W kroku 3 F1.1 przeniesiono klasę do `core.stateful` i zachowano re-eksport z `lunarlearn.nn`. |
| K-003 | naprawione (F1.3a) | `core/tensor/tensor.py:73`, `core/tensor/ops.py:632` | `Tensor` definiował `__eq__` bez `__hash__`, więc Python ustawiał `__hash__ = None`. Dodawanie odtwarzało `TypeError: unhashable type: 'Tensor'` w `out._prev = {a, b}`. `backward` też używa `visited = set()`. Dodano hash z `id(self)` (D-029). Regresje odtworzono w `4833584`. |
| K-004 | naprawione (F1.8, `fac425e`) | Kopie stanu backendu przy imporcie w 246 plikach | Kod objęty F1.8 czyta ustawienia w czasie wywołania (§5). Oba markery `xfail` usunięte. Testowy YAML ustawia float32, a `lunar` przełącza na float64. Od F1.9 strażnik sprawdza także pośrednie odczyty zgodnie z Z-043. |
| K-005 | naprawione (F1.2) | `core/backend/config.py` | Import wybiera pierwszy dostępny YAML w kolejności `LUNAR_CONFIG`, katalog roboczy, pakiet. Jawne `load_config()` scala YAML z nadpisaniami z CLI, a jawne `--config` wskazuje konkretny plik. Wynik `load_config()` nie jest stosowany w backendzie (K-066). |
| K-006 | naprawione (F1.2) | `core/backend/backend.py` | Backend czyta klucz `autograd` używany w YAML i CLI. |
| K-007 | naprawione (F1.2) | `lunar_config.yaml`, `core/backend/backend.py` | Domyślne `mixed_precision` to `false` w dostarczonym YAML i przy braku klucza (D-013). |
| K-008 | naprawione (`b3d7872`) | `core/tensor/ops.py:596-612` (`elementwise_op`), prawdopodobnie też inne op-y | Aliasowanie gradientów: `a.grad = grad_a`, gdzie `grad_a` może być **tą samą tablicą** co `out.grad` (np. `add`, gdy kształty równe — `unbroadcast` zwraca wejście). Późniejsze `a.grad += …` modyfikuje w miejscu gradient innego tensora. Potwierdzone w przeglądzie F1.3a: dla upstream `g` gradient `x + x + x` wynosi `4g` zamiast `3g`, a w `(a + b) + a` gradient `b` wynosi `2g` zamiast `g`. `x + x` daje dobry gradient `x`, ale podwaja zachowany gradient wyniku (`retain_grad`) i tablicę podaną do `backward`. Zadanie: F1.3 / F1.3N. Naprawa: `backward` sumuje wkłady poza tensorami i zapisuje prywatne kopie, więc naprawa obejmuje wszystkie op-y. |
| K-009 | naprawione (`b3d7872`) | `core/tensor/tensor.py:484-495`, `core/tensor/utils.py:96-103` | Rekurencyjne przejście grafu kończy się `RecursionError` w `backward` i `debug_topo` dla 5000 operacji. Potwierdzone w F1.3. Naprawa: `backward`, `trace_graph`, `debug_topo` i `visualize` przechodzą graf iteracyjnie. |
| K-010 | naprawione (`ec6af1a`) | `core/tensor/ops.py:583-587`, `core/tensor/tensor.py:136`, `core/tensor/utils.py:22` | `elementwise_op` liczy w typie promowanym i rzutuje wynik na `a.dtype`. `int32 + float32` daje `int32` i traci ułamki. `1 - mask` zwraca float64, bo `ensure_tensor` zamienia skalar `1` na domyślny typ zmiennoprzecinkowy przed promocją. Docelowy typ tej operacji w teście D-031 to int64. Potwierdzone w F1.3. Naprawa: wynik ma typ promowany, a `ensure_tensor(..., like=)` dobiera typ zwykłych liczb i tablic (D-032). |
| K-011 | naprawione (`172044c`) | `core/tensor/ops.py:3620–3624` | `_dice_impl` odwoływało się do niezdefiniowanego `b`, co powodowało `UnboundLocalError` w `dice` i `binary_cross_entropy_dice`. Operacja konwertuje teraz argument `target`. Niezdefiniowane `out` w `split` usunięto w `319330e`, a w `_svd_impl` w `e17ea43`. |
| K-012 | naprawione (F1.2) | `core/tensor/utils.py:156` | `checkpoint` używa `backend.enabled_grad()` przy rekalkulacji. Część `:204` wydzielono w F0.4 jako K-055. |
| K-013 | otwarte częściowo | różne | `expand_dims` dodano w `319330e`, a `elu` i `stop_gradient` w `172044c` (D-043). F1.9 usunęło pliki z D-006 i ich odwołania do brakujących operacji. Pozostają `grad` (`nn/regularizers/jacobian.py:62`, → K-014) oraz `ops.im2col_transpose` i `ops.col2im_transpose` w `nn/layers/conv_transpose_nd.py:154,165`. Grupa C udostępnia `im2col_transpose_flat` i `col2im_transpose_gather` z innymi nazwami argumentów. → F3. |
| K-014 | zamrożone | `nn/regularizers/jacobian.py:62`, `nn/regularizers/hessian_trace.py:67` | Autograd nie wspiera pochodnych 2. rzędu (`ops.grad`, `backend.BACKWARD_CREATE_GRAPH`). D-008. |
| K-015 | otwarte | `core/tensor/tensor.py:65`, `nn/normalization/spectralnorm.py:62` | Flaga `skip_grad` istnieje, ale autograd jej nie obsługuje (punkt z TODO). `SpectralNorm` z `normalization` na niej polega → gradient przez W/σ niepoprawny. Po F1.3N wynik `normalization` musi być policzony operacjami z grafu, bo gradient nie jest już przepisywany na `master` hookiem. Wywołanie `SpectralNorm` kończy się dziś `TypeError` w `xp.linalg.norm` (K-097). Zadanie: F3 gr. 8. |
| K-016 | naprawione (`1a06fd3`) | `nn/optim/schedulers/__init__.py:6` | Import `CyclicLR` szukał modułu najwyższego poziomu. Krok 11 używa importu względnego. |
| K-017 | naprawione (`714e6df`) | `nn/inception/__init__.py` | Import nieistniejącego `.inception_branch` blokował pakiet. Krok 10 usunął import i wpis `InceptionBranch` z `__all__`. |
| K-018 | naprawione (`d8ff62e`) | `train/callbacks/__init__.py:7` | Nieistniejący `GradientChecker` blokował `import *`. `__all__` eksportuje teraz funkcję `gradient_check`. Klasa pozostaje w backlogu. |
| K-019 | naprawione (`839930a`) | `nn/gans/gan.py:3`, `ml/cluster/gaussian_mixture.py:3` | Zależność od kolejności re-eksportów z `__init__.py`. Krok 8 skierował importy do modułów definiujących. |
| K-020 | naprawione (F1.9, pkt 1) | `amp/loss_scaler.py`, `utils/loggers/history.py` | Obie klasy korzystają z `utils/serialization.py`. Testy odtwarzają stan skalera i rekordy historii przez JSON. |
| K-021 | zamrożone | `quantization/quantized_model.py:8`, `quantization/quantization.py:24` | `super.__init__()` zamiast `super().__init__()`; niezdefiniowane `model`; `Tensor._activation_hooks` jako globalny hook. |
| K-022 | naprawione (`1a0ff40`) | `tokenizer/bpe.py`, `tokenizer/unigram.py`, `tokenizer/utils.py` | Dodano obsługę `re` podczas normalizacji i wczytywania modeli oraz zapis silnika wyrażenia. Poprawiono literówkę w nazwie modułu (D-021). |
| K-023 | otwarte | `train/metrics/utils.py:327`, `:477` | Niezdefiniowane `ops`, `box_iou`. Zadanie: F4 (metryki). |
| K-024 | naprawione (F1.9, pkt 5) | `nn/layers/base_layer.py` | Została dotychczas wywoływana wersja `get_submodule`. Adaptery i prompt tuning przekazują ścieżkę rodzica z `named_modules`, która może być pusta lub zawierać indeks. |
| K-025 | naprawione (F1.9, pkt 4) | `train/models/{nlp,segmentation,vision}/` | 18 konstruktorów bazowych kończy `pretrained=True` z `NotImplementedError` przed tworzeniem warstw. Test wszystkich 68 klas z tym argumentem sprawdza komunikat z nazwą konkretnego modelu (D-010). |
| K-026 | otwarte | `examples/train_clip.py:45,55`, `examples/train_dino.py` | Niezdefiniowane nazwy (`optimizer`; `ops`, `DINO`, `VisionTransformer`, `AdamW`, `multi_crop_loader`). Naprawa w F7. |
| K-027 | naprawione (F1.8-E, krok 5) | `core/backend/context.py:97,103` | `precision_and_device` odczytywało nieistniejące `backend.CUPY_AVAILABLE`. Cztery konteksty korzystają z setterów i wspólnego stosu stanu, z eksportem zgodnym z D-014. |
| K-028 | zweryfikowane (`2732acb`, `0585dc9`) | `train/trainer.py:1-7` | Importy na górze modułu są bezpieczne. `trainer` importuje się w świeżym procesie oraz po każdym z sześciu pakietów z kroku 15. Strażnik AST potwierdza brak cyklu przez `trainer`. W przeglądzie F1.1 każdy z 389 modułów zaimportowano jako pierwszy i nie wystąpił żaden błąd cyklu. |
| K-029 | naprawione (F0.1) | repo | Dodano `.gitignore` i `pyproject.toml`. Usunięto z indeksu 127 plików `.pyc` i trzy `.DS_Store`. Testy są osobnym zadaniem (F0.2). |
| K-030 | częściowo naprawione (`d8ff62e`) | `train/models/detection/__init__.py`, `train/models/vision/__init__.py`, `data/synthetic/train_test_split_interactions.py` | Wyeksportowano FasterRCNN z publicznymi komponentami, GoogLeNet i rodzinę Swin (D-015). Decyzja o eksporcie `train_test_split_interactions.py`: zadanie F6. |
| K-031 | naprawione (F1.2) | `core/backend/backend.py`, `core/backend/config.py` | Import używa tej samej walidacji dtype co `set_dtype()`. YAML, CLI i ustawienie runtime przyjmują `float32` i `float64` jako dtype główny. |
| K-032 | naprawione (F1.2) | `core/backend/backend.py:8` | Przykład w docstringu importuje `lunarlearn.core.backend.backend` i przechodzi doctest. |
| K-033 | otwarte | `nn/layers/activation.py:16,21` | Docstring wskazuje `lunarlearn.activations.ACTIVATIONS`. Rejestr jest eksportowany z `lunarlearn.nn.activations`. Zadanie: F2.3 (N). |
| K-034 | naprawione (`f43c179`) | `nn/layers/conv_nd.py:172,193`, `nn/layers/conv_transpose_nd.py:152,175` | Rozpakowanie `*` bezpośrednio w indeksie wymagało Pythona 3.11. Oba moduły używają teraz jawnej krotki indeksów zgodnej z Pythonem 3.10. |
| K-035 | otwarte | `nn/transformer/swin_transformer.py:12-13,23-24`, `train/models/vision/swin.py:12-13,24-25` | Domyślne `depths` i `num_heads` to listy zachowywane w atrybutach bez kopiowania. Zmiana listy w jednej instancji może zmienić konfigurację innych instancji utworzonych z wartościami domyślnymi. Zadanie: F3 gr. 10. |
| K-036 | naprawione (F1.9, pkt 6) | `tokenizer/utils.py:52` | Surowy docstring zachowuje zapis `\p{L}` i `\p{N}`. Import po usunięciu `__pycache__` przechodzi z `-W error::SyntaxWarning`. |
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
| K-047 | naprawione (`ef7f9ef`) | `core/tensor/tensor.py` ↔ `core/tensor/ops.py:2` | `ops.py` potrzebuje klasy `Tensor` w czasie importu. W kroku 4 F1.1 przeniesiono importy `ops` i `ensure_tensor` za definicję klasy, która używa ich w metodach. |
| K-048 | naprawione (`1cf67be`) | `amp/loss_scaler.py:1,4` | Alias `backend` wskazywał pakiet `lunarlearn.core`, który nie definiuje `xp`. W kroku 5 F1.1 skierowano import do `lunarlearn.core.backend.backend`. |
| K-049 | naprawione (`1cf67be`) | `core/tensor/ops.py:13`, `amp/amp.py:6-7`, `amp/loss_scaler.py:2` | `amp` importuje `Tensor` z `core`. W kroku 5 F1.1 przełożono import AMP w `ops` na czas wykonania operacji. `amp` i `core` przechodzą niezależne pierwsze importy. |
| K-050 | naprawione (`4a1c899`) | `nn/module.py:95,113,135,177`, `nn/layers/base_layer.py:3` | Obie klasy potrzebują drugiej przy sprawdzeniach `isinstance`. `BaseLayer` importuje `Module` z modułu definiującego, a cztery metody `Module` importują `BaseLayer` przy wywołaniu. Próby importu dochodzą do następnej blokady K-051. |
| K-051 | naprawione (`4e02385`, `839930a`) | Importy z pakietów-przodków w `lunarlearn/` | Importy z `__init__.py` zależały od kolejności re-eksportów. Krok 7 przeniósł importy `Sequential` i `SubsetDataset` do funkcji. Krok 8 przepiął pozostałe importy do modułów definiujących zgodnie z D6 planu F1.1, w tym niejednoznaczne `make_classification`. Dodatek A planu znajduje 0 naruszeń. |
| K-052 | naprawione (`8115d2c`) | `utils/loggers/history.py:127`, `data/dataloader/utils.py:3,33` | W kroku 2 F1.1 przeniesiono import `matplotlib.pyplot` do `History.plot()`. Brak CuPy obsługuje `try/except ImportError`; `_is_xp_array` działa też z samym NumPy. |
| K-053 | naprawione (F1.9, pkt 7) | `tests/tokenizer/test_utils.py` | Zmieniono nazwę bez zmian treści. Pusty `tests/tokenizer/__init__.py` pozwala zbierać testy razem z `tests/core/tensor/test_utils.py`. Nadal zbiera się 43 testy tokenizera i wszystkie przechodzą. |
| K-054 | naprawione (F1.2) | `core/backend/backend.py`, `core/backend/config.py` | Cichy import stosuje seed raz (D-022). Przełączanie zachowuje stan RNG. Start na GPU pomija rozgrzewkę, a jawna rozgrzewka używa tablic o stałych wartościach. |
| K-055 | naprawione (`e17ea43`) | `core/tensor/utils.py:248` | `_scatter_add_flat` na CuPy wołał niezdefiniowane `scatter_add`. Oba backendy używają `xp.add.at`, które sumuje wkłady pod powtarzającymi się indeksami. Obie odmiany `col2im` i backward `im2col` przeszły próby GPU także w złożeniach konwolucji i poolingu. |
| K-056 | naprawione (`3fb866e`) | `nn/layers/conv_nd.py`, `nn/layers/conv_transpose_nd.py` | `DTYPE = xp.DTYPE` blokowało import na CPU. Krok 9 czyta `backend.DTYPE` w miejscu użycia w obu metodach `forward`. |
| K-057 | naprawione (`8de285c`) | `nn/transformer/multihead_attention.py`, `train/finetuning/adapter.py:1` | Import `LoRAParameter` na poziomie modułu tworzył cykl `nn ↔ train`. Krok 12 importuje klasę z `train.finetuning.lora` w `MultiHeadAttention.forward`. |
| K-058 | naprawione (`8115d2c`) | `data/dataloader/datasets.py:346,436` | Import Pillow na poziomie modułu blokował pakiet przy braku biblioteki. W kroku 2 F1.1 przeniesiono go do `ImageDataset.__getitem__` i `CSVImageDataset.__getitem__` z komunikatem instalacji. Decyzja o zależności: Q-5. |
| K-059 | otwarte częściowo | `data/datasets/datasets.py:1086,1436`, `data/augmentation/utils.py:272` | Wczytywanie plików MAT używa SciPy, a synonimy wymagają NLTK i WordNet. Importy są leniwe. Zależności trafią do extra `data` (D-059). Zadanie: F6. Naprawy K-155, K-157 i K-158 w `e17ea43` usunęły zależność interpolacji od SciPy. |
| K-060 | otwarte | `nn/layers/dense.py:86`, `nn/layers/conv_nd.py:37`, `nn/layers/conv_transpose_nd.py:38` | Domyślne `w_init='auto'` rzuca `ValueError: Unsupported weight initialization 'auto'` przy tworzeniu warstwy. Walidacja w `__init__` sprawdza tylko `ALL_INITIALIZATIONS`, a wartość `auto` rozpoznaje dopiero funkcja w `nn/initializations/initializations.py:116`. Dotyczy `Dense`, `Conv1D`–`Conv3D` i ich wersji `Transpose`. Nie da się też utworzyć `ConvPatchEmbedding`, `ConvLSTMCell` i `ConvLSTM`, które nie przyjmują `w_init`. Z jawnym `w_init='he'` `Dense` i `Conv*` powstają poprawnie. Potwierdzone uruchomieniem (przegląd F1.1, `8de285c`). Zadanie: F2.3 (`Dense`), F3 (konwolucje); wcześniej może przeszkodzić w teście GPU modelu `Dense` w F1.8. F1.11: po naprawie walidacji `auto` nadal nie działa, bo `initialize_weights` (`initializations.py:162`) nie przekazuje `activation` do `get_initialization`. |
| K-061 | otwarte | `nn/layers/rnn.py:37`, `nn/layers/lstm.py:31`, `nn/layers/gru.py:49` | `RNN`, `LSTM` i `GRU` nie dają się utworzyć: `TypeError: RecurrentBase.__init__() got an unexpected keyword argument 'zero_bias'`. Przekazują `zero_bias`, `bias` (LSTM także `forget_bias`) do `RecurrentBase.__init__` (`recurrent_base.py:44`), które tych argumentów nie przyjmuje ani nie przekazuje do komórki. Same komórki (`RNNCell`, `LSTMCell`, `GRUCell`) powstają poprawnie. Potwierdzone uruchomieniem (przegląd F1.1, `8de285c`). Zadanie: F3 (warstwy rekurencyjne). |
| K-062 | naprawione (`44e9d65`) | `core/backend/backend.py:60,169` | Udany import CuPy wystarczał do wyboru GPU bez dostępnej karty. `gpu_available()` sprawdza `getDeviceCount()` i obsługuje `CUDARuntimeError`. Przy `CUDA_VISIBLE_DEVICES=-1` jawna próba przełączenia rzuca wyjątek przed zmianą stanu, a YAML z `device: gpu` powoduje ostrzeżenie i wybór CPU. |
| K-063 | naprawione (`aa2802d`) | `core/backend/config.py:99-107` | Dla `--config true` parser zamieniał nazwę pliku na wartość logiczną, co powodowało `TypeError` w `Path(True)`. Jako wartości logiczne interpretuje teraz tylko `mixed_precision` i `autograd`. Przetestowano pliki o nazwach `true` i `false`. |
| K-064 | naprawione (`172044c`) | `core/tensor/ops.py:3423–3447` | `log_sigmoid` zwraca `log1p(exp(-x))` zamiast `-softplus(-x)`. Gradient to `exp(out)` zamiast `sigmoid(-x)`. Dla `x = 0` wynik to 0,693 i gradient 2,0, a PyTorch daje -0,693 i 0,5. Dla `x = -1000` wykładnik przepełnia się zamiast dać skończony wynik −1000. F1.7 potwierdziło skutki na CPU i GPU także w `binary_cross_entropy_with_logits` i `focal`. Zastosowano stabilne `log_sigmoid(x) = -logaddexp(0, -x)` i pochodna `exp(-logaddexp(0, x))`. |
| K-065 | naprawione (przegląd F1.2) | `core/backend/config.py`, `core/backend/backend.py` | Błędna konfiguracja była po cichu ignorowana albo kończyła się nieczytelnym błędem. Nieistniejący plik z `LUNAR_CONFIG` zastępował inny config, a `device: cuda` i `device: gpu` bez CuPy dawały CPU. `mixed_precision: "false"` w cudzysłowie włączało mixed precision. Teraz ostrzeżenie lub wyjątek z nazwą pliku (D-027). |
| K-066 | naprawione (`aa2802d`) | `core/backend/config.py` (`load_config`) | Po F1.2 CLI zwracało ustawienia bez możliwości zastosowania ich w działającym backendzie. `apply_config(load_config())` stosuje je jawnie, z seedem na końcu. Od kroku 6 test CLI sprawdza urządzenie i typ przez `Tensor`. |
| K-067 | naprawione (`abbf92b`) | `core/backend/backend.py:193-202,293` | `cupy.random.seed()` podczas importu na CPU uruchamiało CUDA i zajmowało ok. 60 MiB pamięci. Teraz `_CUPY_SEED_PENDING` odkłada ustawienie seeda CuPy do pierwszego użycia GPU (D-028, D-049). |
| K-068 | naprawione (`792a0dd`) | `core/tensor/tensor.py:274` | `Tensor.detach()` gubi dtype, bo tworzy `Tensor` bez argumentu `dtype`. Przy domyślnym configu float64, int32 i float16 stają się float32. `checkpoint` korzysta z `detach`, więc też zmienia dtype wyniku. Test musi użyć dtype innego niż domyślny, bo testowy config float64 ukrywa błąd dla float64. Potwierdzone w przeglądzie F1.2. Zadanie: F1.3 / F1.3N. Naprawa: `detach` zachowuje dtype. |
| K-069 | naprawione (`ec6af1a`) | `core/tensor/ops.py:873-887`, `core/tensor/tensor.py:27-32` | `_eq_impl` opakowuje wynik `a.data == b.data` w `Tensor` bez jawnego `dtype`, więc maska przyjmuje domyślny typ backendu. Dla `[2., -3.] == [2., 4.]` na CPU z configiem testowym LunarLearn daje `float64`, PyTorch daje `torch.bool`, a docstring `eq` mówi o masce rzutowanej na typ całkowity. Dotyczy wszystkich porównań, operacji logicznych oraz `all` i `any`. Skutki: `x[x == 2.]` rzuca `IndexError`, a `where(x > 0., x, -x).backward()` rzuca `TypeError` na `~condition.data` (`ops.py:841`). Docelowo bool (D-031). Samo ustawienie `dtype=bool` nie wystarczy: wynik operacji dostaje typ lewego argumentu (K-010), więc `mask * x` i `mask - 1` zwróciłyby bool, a `mask.sum()` i `mask.mean()` dałyby `True` zamiast liczby. Naprawić razem z K-010 i poprawić docstringi „cast to int”. Zadanie: F1.3 / F1.3N. Naprawa: porównania, operacje logiczne, `all` i `any` zwracają bool. |
| K-070 | naprawione (`6fc83a8`) | `core/tensor/utils.py` (`promote_dtype`) | `promote_dtype` zwracało float16 dla dwóch wejść float64. Dotyczyło `elementwise_op`, `matmul`, `dot`, `concatenate`, `einsum` i `solve`, w forward i backward. W float64 `300.0 ** 2` dawało `inf`, w int32 `100001 + 0` dawało `-2147483648`, a `solve` rzucał `TypeError`. Gradient numeryczny `sum(x * x)` wychodził zero dla każdego elementu. Naprawa: D-030. |
| K-071 | naprawione (`b3d7872`) | `core/tensor/ops.py:1905,1972,2492`, `core/tensor/tensor.py` (`backward`) | `_prev` jest zbiorem, więc kolejność odwiedzania rodziców zależy od adresów w pamięci. Gradienty sumują się w różnej kolejności i różnią na ostatnich bitach mimo tego samego seeda: `stack` ośmiu gałęzi z `x` dał 6 różnych wyników w 10 procesach. Łamie to determinizm (AGENTS.md §5). Propozycja: krotka z `dict.fromkeys(...)`, która usuwa powtórzenia i zachowuje kolejność. Zadanie: F1.3 / F1.3N. Naprawa: `_prev` jest krotką bez powtórzeń. |
| K-072 | naprawione (`a7555ac`) | `core/tensor/ops.py:250,257,277,297,3140` | `unary_op` bierze `grad_fn(...)[0]`, ale `exp`, `log`, `sqrt` i `tanh` zwracają tablicę zamiast krotki. `[0]` wybiera pierwszy wiersz gradientu macierzy lub rzuca `IndexError` dla skalara. `log` z upstream równym 1 dla `[0.1, 0.2, 1.3]` daje skalar `10.0`, a PyTorch `[10, 5, 0.769]`. Potwierdzone dla wszystkich czterech operacji na CPU i GPU w F1.4. → F1.4N. |
| K-073 | naprawione (`b3d7872`) | `core/tensor/ops.py:1096,1199` | Backward `sum` i `mean` zapisuje w `a.grad` wynik `broadcast_to`, czyli widok tylko do odczytu. Następne `a.grad +=` rzuca `ValueError: output array is read-only`, np. dla `x.sum() + x.sum()`. Zadanie: F1.3 / F1.3N. Naprawa: sumowanie tworzy nową tablicę. |
| K-074 | naprawione (`ec6af1a`) | `core/tensor/ops.py:1052,1065` | `~x` rzuca `TypeError: logical_not() missing 1 required positional argument: 'b'`, bo `logical_not` wymaga zbędnego `b`, a `Tensor.__invert__` podaje jeden argument. Wywołanie z `b` też zawodzi, bo `_logical_not_impl` przyjmuje jeden. Bez poprawki nie da się zanegować maski. Zadanie: F1.3 / F1.3N. Naprawa: `logical_not` przyjmuje jeden argument. |
| K-075 | naprawione (`b3d7872`) | `core/tensor/tensor.py:470-481` | `backward(grad)` nie sprawdza kształtu argumentu. Dla wyniku `x * x` o kształcie `(2,)` przyjmuje gradient `(1,)` i rozgłasza go przez mnożenie, a PyTorch odrzuca taki argument. Naprawa: niezgodny kształt zgłasza `RuntimeError`. |
| K-076 | naprawione (`b3d7872`) | `core/tensor/tensor.py:481` | `backward` na liściu nadpisuje dotychczasowe `self.grad`. Dwa wywołania z gradientami 0,3 i 0,7 dają 0,7, a PyTorch akumuluje 1,0. Naprawa: `backward` na liściu dodaje do `self.grad`. |
| K-077 | naprawione (`792a0dd`) | `core/tensor/tensor.py:289-291` | `clone()` zwraca nowy liść i gubi połączenie z grafem. Po `(x * 0.7).clone().sum().backward()` oryginalny `x` ma `grad=None`, a PyTorch zwraca 0,7 na element. `checkpoint` zakłada odłączone repliki, a `Parameter.to_compute()` używa `clone` bez AMP. Naprawa: `clone` jest węzłem grafu, a `checkpoint` tworzy odłączone liście. |
| K-078 | naprawione (`b3d7872`) | `core/tensor/ops.py:607-629` | Hook gradientu działa po każdej kontrybucji na już zapisanym `a.grad`. Dla `x * x` hook skalujący uruchamia się dwukrotnie i ponownie skaluje pierwszy wkład. PyTorch wywołuje hook raz na sumie obu wkładów danego przebiegu `backward`. Naprawa: hook działa raz, na sumie wkładów. |
| K-079 | naprawione (`0ed3399`) | `core/tensor/ops.py:209-234` | `unary_op` podstawia tensor zwrócony przez hook aktywacji i nadpisuje na nim `_backward` oraz `_prev`. Hook `out * 0.7` na negacji zmienia forward, lecz pochodna wynosi −1 zamiast −0,7, bo graf mnożenia został zastąpiony. Naprawa: wspólny `_apply_activation_hooks` nie rusza grafu hooka. Pozostałe op-y: K-084. |
| K-080 | naprawione (`792a0dd`) | `core/tensor/parameter.py:133-153` | `_sync_grad` zastępuje gradient mastera gradientem bieżącej kopii compute. Dwa wywołania `to_compute()` i `backward()` z wkładami 0,3 i 0,7 zostawiają 0,7 zamiast 1,0. Naprawa: kopia compute jest węzłem grafu z rodzicem `master`, więc `backward` sumuje wkłady kopii. |
| K-081 | naprawione (`792a0dd`) | `core/tensor/tensor.py:56-61`, `core/tensor/parameter.py:67-75` | `load_state_dict` ignoruje jawne `grad=None` lub `master_grad=None` w zapisanym stanie. Wczytanie stanu bez gradientu do obiektu z istniejącym gradientem zostawia stary gradient. Naprawa: zapisane `None` czyści gradient. |
| K-082 | naprawione (`ec6af1a`) | `core/tensor/utils.py:13-23` | `ensure_tensor(values, dtype="int64")` najpierw rzutuje dane na domyślny float64. Wartość `2**53 + 1` zaokrągla się do `2**53` przed końcową konwersją na int64. Naprawa: dane od razu dostają docelowy typ. |
| K-083 | naprawione (`792a0dd`) | `core/tensor/parameter.py:109-120,143-149` | `_copy_hooks()` współdzieli listy hooków master i compute. Rejestracja jednego hooka aktywacji na parametrze po `to_compute()` dopisuje go do tej listy dwa razy. Każde `to_compute()` dokłada też następny `_sync_grad` do współdzielonej listy hooków gradientu. Naprawa: hook gradientu należy do mastera, a lista hooków aktywacji jest wspólna. |
| K-084 | naprawione (`5290f56`, `a2be757`, `0439c0d`) | `core/tensor/ops.py` (`_apply_activation_hooks`) | Operacje wywoływały hook przed ustawieniem `_backward` i `_prev`, więc tensor zwrócony przez hook tracił własny graf (jak w K-079). Przykładowo `det` używał przeskalowanego wyniku do obliczenia pochodnej i pomijał gradient na pierwotnym wyniku. W F1.7a operacje używają `_apply_activation_hooks` po podpięciu grafu. Wynik zwrócony przez hook zachowuje własną regułę pochodnej. |
| K-085 | naprawione (`792a0dd`) | `core/tensor/tensor.py` (`astype`) | `astype` ustawiał `_prev`, ale nie `_backward`, więc gradient ginął, także przy rzutowaniach AMP. `x.astype("float32")` ma teraz gradient taki jak `x`. Potrzebne do K-080. |
| K-086 | naprawione (`319330e`) | `core/tensor/ops.py:1183,1676,1819` | Backward `mean`, `transpose` z `axes` i `concatenate` nie działa na GPU. CuPy nie przyjmuje list ani krotek w `xp.prod`, `xp.argsort` i `xp.cumsum` (`AttributeError`, `TypeError`), a NumPy tak. F1.5 potwierdziło te przypadki i zależność `var` oraz `std` od backwardu `mean`. Rozmiary można obliczać w czystym Pythonie. → F1.5N. |
| K-087 | naprawione (`a7555ac`) | `core/tensor/ops.py:810,817` (`_where_impl`) | Backward `where` nie sprowadza gradientu do kształtu wejścia. Dla `a` o kształcie (2, 3) i `b` o kształcie (1, 3) gradient `b` ma (2, 3) zamiast (1, 3). F1.4 potwierdziło problem na CPU i GPU dla obu gałęzi oraz przy pustym wyniku. → F1.4N. |
| K-088 | naprawione (`319330e`) | `core/tensor/ops.py` | Rzutowanie wyniku na typ wejścia obcinało wyniki funkcji przestępnych w grupie A (naprawa `a7555ac`). `cumsum` maski dawało bool, a `argmax` i `argmin` zwracały indeksy w typie wejścia. F1.5N stosuje int64 dla sum skumulowanych bool i int oraz dla indeksów obu redukcji (D-037). |
| K-089 | naprawione (`319330e`, `e17ea43`) | `core/tensor/ops.py:1868,2320` (`_split_impl`, `_svd_impl`) | Wspólny `_backward` czytał `grad` każdego wyniku. Przy `retain_grad` wkłady liczyły się wielokrotnie, np. suma trzech części `split` dawała `[1, 2, 3]` zamiast `[1, 1, 1]`. Naprawa `split` w `319330e`, każdy wynik przekazuje tylko swój gradient. W `svd` przy zachowaniu gradientu S strata `0 * (sum(U) + sum(Vh)) + sum(S)` daje trzykrotność `U @ Vh` (F1.6). W `e17ea43` każdy wynik SVD również ma własny backward. |
| K-090 | naprawione (`319330e`) | `core/tensor/ops.py:373-426` (`_norm_impl`, `_l2_normalize_impl`) | `ops.norm` rzuca `TypeError`, bo podaje `Tensor` do `xp.sqrt`. Blokuje także `l2_normalize`. `norm` ignoruje `ord`, a backward nie odtwarza zredukowanych osi przy `keepdims=False` i dodaje `eps` ponownie w mianowniku. Dla wzoru `y = sqrt(sum(x²) + eps)` pochodna po `x` wynosi `x/y`. `l2_normalize` ma udokumentowaną postać `x / (||x||₂ + eps)`. → F1.5N. |
| K-091 | naprawione (`172044c`) | `core/tensor/ops.py:149–169` | `full_like` nie przekazuje `a` do implementacji i rzuca `TypeError`. `_full_like_impl` pomija też argument `dtype`. `full_like` przekazuje tensor źródłowy, a `full_like` i `full` tworzą dane bezpośrednio w żądanym typie. |
| K-092 | naprawione (`a7555ac`) | `core/tensor/tensor.py` (operatory) | `ndarray * Tensor` i `np.float64(2) * Tensor` zwracają tablicę NumPy typu object z osobnym tensorem na każdy element. NumPy sam rozkłada działanie, zanim zapyta `Tensor.__rmul__`. Zwykle wystarcza `__array_ufunc__ = None` w klasie. → F1.4N. |
| K-093 | naprawione (`5290f56`, `a2be757`, `0439c0d`) | `core/tensor/ops.py` (`_record_backward`) | Operacje zapisywały `_prev` i `_backward` także bez potrzeby liczenia gradientu, więc zatrzymywały cały łańcuch obliczeń. Przy `y = y * 1.0` w pętli `_prev` i domknięcie `_backward` każdego wyniku wskazywały jego wejście, więc ostatni `y` trzymał w pamięci wszystkie poprzednie, choć w `no_grad()` nikt nie policzy gradientu. F1.7a podpina graf tylko dla wyników wymagających gradientu. Skanowanie zależności checkpointu korzysta z samych krawędzi. `weakref` potwierdza zwolnienie wejścia po 1000 mnożeniach w `no_grad()` oraz bez `requires_grad`. |
| K-094 | naprawione (F1.8-E, krok 8) | `core/tensor/tensor.py` (`to`, `_copy`) | `to`, `cpu` i `cuda` tworzyły nowy liść. Teraz gradient wraca przez `_copy` na urządzenie i w typie źródła, również przy rekalkulacji `checkpoint`. Bez zmiany typu i urządzenia zwracane jest `self`. |
| K-095 | otwarte | `nn/optim/optimizers/base_optimizer.py:145,155`, `train/gradient_processor/gradient_processor.py:168,177` | `Parameter.grad` i `Parameter.data` nie mają settera. `optimizer.zero_grad()` i przycinanie gradientów rzucają `AttributeError`, a `param.data -= …` rzuca go już po zmianie wag. → F2.5. |
| K-096 | otwarte | `nn/activations/activations.py:28-31` (`linear`) | `linear` ustawia `_prev` ręcznie i nie podpina reguły gradientu. Od F1.7dN w forwardzie `checkpoint` pusta krotka `_checkpoint_inputs` odcina ścieżkę przez `linear`. Dla `checkpoint(linear, x)` i `checkpoint(lambda: linear(x) * 2)` wynik jest odłączony. Dla `checkpoint(lambda: linear(x) + y)`, gdy oba wejścia wymagają gradientu, rekalkulacja widzi dodatkowe wejście `x` w `_prev` i zgłasza `RuntimeError` o zmianie wejść. → F2.2. |
| K-097 | otwarte | `nn/normalization/weightnorm.py:13-14`, `spectralnorm.py:27-53` | `WeightNorm` nie da się utworzyć (`Tensor` nie ma `copy`, potem `ops.norm` dostaje `Parameter` i trafia na K-090). Wywołanie `SpectralNorm` rzuca `TypeError`, bo miesza tablice z tensorem `u`. Zadanie: F3 (reparametryzacje wag, z K-015). |
| K-098 | otwarte | `nn/layers/embedding.py:22` | Przy `padding_idx` hook gradientu używa składni JAX-a `g.at[...].set(0)`, której nie ma w NumPy ani CuPy (z lektury kodu). Zadanie: F3 (warstwy). |
| K-099 | otwarte | `core/tensor/tensor.py:457` (`visualize`) | Znak `↳` w trybie tekstowym rzuca `UnicodeEncodeError`, gdy wyjście używa kodowania Windows (cp1250, cp1252), np. po przekierowaniu do pliku. Zadanie: F3 gr. 0. |
| K-100 | naprawione (`0890311`) | `core/tensor/utils.py` (`checkpoint`), `core/tensor/tensor.py` (`_backpropagate`) | Zagnieżdżony `backward` wywoływał hooki tensorów współdzielonych z zewnętrznym grafem na osobnych wkładach. Dla `x=2` i `checkpoint(lambda v: v*x, 3*x) + 2*x` hook `g + 1` dawał 16 zamiast 15. Rekalkulacja oddaje wkłady na granicy grafu do jednego przebiegu, także przy argumentach nazwanych i parametrach z domknięcia. |
| K-101 | naprawione (`0890311`) | `core/tensor/utils.py` (`ensure_tensor`) | Zwężenie tablicy float64 `[-1.0001]` do float16 przed dodaniem `[1]` dawało zero. Wymuszenie dtype już w konstruktorze tablicy powodowało także `OverflowError` dla `int8 + 128`. Typowane operandy zachowują precyzję, a skalary Pythona w arytmetyce całkowitej przechodzą konwersję do stałej szerokości. |
| K-102 | naprawione (`0890311`) | `core/tensor/ops.py` (`_stack_impl`) | Backward `stack` dzielił gradient wzdłuż wstawionej osi, zachowując ją w każdym wkładzie. Dla wejścia `(2,)` gradient miał `(1, 2)`. Pobranie przekroju usuwa tę oś. |
| K-103 | naprawione (`0890311`) | `core/tensor/utils.py` (`normalize_index`) | Skalarne maski bool były zamieniane na indeksy 0 i 1. `True` wybiera teraz całe wejście w dodatkowym wymiarze, a `False` zwraca pusty wybór. |
| K-104 | naprawione (`0890311`) | `core/tensor/utils.py` (`checkpoint`) | Checkpoint nadawał `requires_grad=True` także wyjściom bool i całkowitym. Te wyniki są teraz odłączone i zachowują dtype. |
| K-105 | naprawione (`0890311`) | `core/tensor/parameter.py` (`load_state_dict`) | Flaga `requires_grad` z zapisu zmieniała tylko wrapper parametru. Odzyskuje ją również master, z którego powstają kolejne kopie compute. |
| K-106 | otwarte | `core/tensor/utils.py` (`checkpoint`) | Rekalkulacja nie odtwarza stanu RNG z forward. Dla `z * Tensor(np.random.random(3))` gradient powinien równać się mnożnikowi z forward, a dostaje świeże losowanie. Dotyczy m.in. bloków z dropout. Zadanie: F3 gr. 0, jak `preserve_rng_state=True` w PyTorchu. |
| K-107 | naprawione (`a7555ac`) | `core/tensor/ops.py:472,519` | `erf` i `erfc` wywołują `xp.erf` i `xp.erfc`, których nie udostępnia główna przestrzeń nazw NumPy 2.5.5 ani CuPy 14.2.0. Już forward rzuca `AttributeError`, np. dla `erf([0.3])`, więc test backward także jest zablokowany. → F1.4N. |
| K-108 | naprawione (`a7555ac`) | `core/tensor/ops.py:446` | `clip([-0.5, 0.2, 0.5], -0.5, 0.5)` przy upstream równym 1 zwraca gradient `[1, 1, 1]` na CPU i GPU, bo maska używa `>=` i `<=`. PyTorch 2.15.0+cpu daje `[0, 1, 0]`. Obie granice są punktami nieróżniczkowalnymi. → F1.4N (Z-013). |
| K-109 | otwarte | `core/tensor/ops.py` (`_exp_impl`, `_log_impl`, `_sqrt_impl`, `_tanh_impl`, `_multiply_impl` i inne) | Backward liczb zespolonych nie stosuje sprzężenia z konwencji PyTorcha (`grad * conj(f'(z))`). Dla `z=0.3+0.7j` oraz upstream 1 `exp` daje `1.0324+0.8696j`, a PyTorch `1.0324-0.8696j`. W przeglądzie F1.4N-C to samo wyszło dla `log`, `sqrt`, `tanh` i `multiply` (z `w=-0.4+0.2j` daje `-0.4+0.2j`, PyTorch `-0.4-0.2j`). To konwencja całego autogradu, nie jednej operacji. Według D-060 ma zgłaszać czytelny błąd. Zadanie: F3 gr. 0. |
| K-110 | naprawione (`ebba647`) | `core/tensor/ops.py:441` (`_clip_impl`) | Po `a7555ac` wynik `clip` miał typ zwrócony przez `xp.clip`. NumPy i CuPy promują go przy granicy `np.float64` albo tablicowej: float32 z granicą `np.float64(0.2)` dawał float64, PyTorch float32. Wejście int64 z granicami `np.float32` dawało float64 zamiast domyślnego float, bo warunek sprawdzał tylko `type(bound) is float`. Naprawa: typ wyniku wyznaczany jawnie (D-035). |
| K-111 | naprawione (`ebba647`) | `core/tensor/ops.py:704` (`_power_grads`) | Gradient `power` przy zerowej podstawie dawał `nan`: `b·a^(b−1)` przy `a = b = 0` to `0·∞`, a `a^b·log a` przy `a = 0` to `0·(−∞)`. Dla `power([0, 0, 2], [2, 0, 3])` LunarLearn dawał `[0, nan, 12]` i `[nan, -inf, 5.545]`, PyTorch `[0, 0, 12]` i `[0, 0, 5.545]`. Naprawa: gradient po `a` równy 0 tam, gdzie `b = 0`, po `b` tam, gdzie `a = 0` i `b ≥ 0`. Przy okazji: `elementwise_op` liczy obie pochodne dla każdego rodzica, więc `x**2` z `x ≤ 0` zgłasza `RuntimeWarning` z `log` (bez wpływu na wynik). |
| K-112 | naprawione (`ebba647`) | `core/tensor/ops.py:741` (`_extremum_grads`), `tests/core/test_ops_a.py` | Przy remisie `maximum` i `minimum` przekazywały cały gradient lewemu argumentowi, a PyTorch daje każdemu połowę. Test F1.4 sprawdzał tę regułę wyrocznią zbudowaną z docstringu testowanego kodu. Naprawa: D-036, test porównuje z `torch.maximum` i `torch.minimum`. |
| K-113 | otwarte częściowo | `nn/activations/activations.py:69,96`, `nn/layers/relu.py:54` | `ops.relu` stosuje od `172044c` maskę `x > 0` i daje pochodną 0 w zerze. ReLU i ReLU6 w aktywacjach oraz warstwa `ReLU` nadal korzystają z `maximum` lub `minimum`, więc dziedziczą remis z D-036 i dają pochodną 0,5 na granicach. PyTorch daje 0. → F2.2 (aktywacje) i F2.3 (warstwa `ReLU`). |
| K-114 | naprawione (`319330e`) | `core/tensor/ops.py:1066,1087` (`_sum_impl`) | `sum` skalara z `axis=0` powinno działać jak tożsamość z gradientem 1 (PyTorch, forward NumPy). Na CPU backward próbuje rozszerzyć gradient do rangi 1 i rozgłosić go do rangi 0. Na GPU już `xp.sum` odrzuca tę oś. |
| K-115 | naprawione (`319330e`) | `core/tensor/ops.py:1231,1280,1416` (`max`, `min`, `logsumexp`) | Backward `max` i `min` ponownie wstawia osie do wartości ekstremum przy `keepdims=True`. Maska ma nadmiarowe wymiary, a gradient ma zły kształt albo zgłasza błąd broadcastingu. `logsumexp` korzysta z `max(..., keepdims=True)`, także gdy jego własne `keepdims=False`. |
| K-116 | naprawione (`319330e`) | `core/tensor/ops.py:1231-1232,1280-1281` | Backward `max` i `min` przekazuje każdemu remisującemu elementowi cały gradient. Dla `max([1, 1, -1, -1])` i upstream 1 daje `[1, 1, 0, 0]`, a `torch.amax` dzieli przez liczbę remisów i daje `[0.5, 0.5, 0, 0]`. Analogicznie dla `min`. |
| K-117 | naprawione (`319330e`) | `core/tensor/ops.py:2631,2653` (`_normalize_impl`) | Gradient `x/(r+epsilon)` dla `r=||x||₂` używa trzeciej potęgi `r+epsilon` w członie zależnym od normy. W mianowniku powinno być `r*(r+epsilon)²`, bo `dr/dx=x/r`. Rozbieżność potwierdzają PyTorch i `check_grad` dla `epsilon=0.25`. |
| K-118 | naprawione (`319330e`) | `core/tensor/ops.py:2683` (`_normalize_absmax_impl`) | Przy wejściu float32 skala po `where` ma float64, bo zastępcza jedynka jest tworzona przez `Tensor(1.0)` w domyślnym dtype. Dzielenie promuje też wynik float32 do float64, nawet gdy gałąź z jedynką nie jest wybrana. |
| K-119 | naprawione (`319330e`) | `core/tensor/ops.py:2586`, `tests/core/test_ops_b.py` | Backward uwzględnia pochodną skali `maxnorm / norm` w obszarze przycinania. Dla `p=2` znika składowa radialna gradientu. Na CPU i GPU przechodzą porównania z PyTorchem i próba różnic skończonych z wektorem przesuniętym powyżej progu (D-038). |
| K-120 | naprawione (`319330e`) | `core/tensor/ops.py:1586-1592` (`_flatten_impl`) | Domyślne `flatten` dla skalara odrzuca zakres `0..-1` jako niepoprawny. PyTorch zwraca kształt `(1,)`, a backward odtwarza gradient skalarny. |
| K-121 | naprawione (`319330e`) | `core/tensor/ops.py:1676` (`_transpose_impl`) | Odwrotna permutacja jest liczona przed zamianą osi ujemnych na dodatnie. Dla `axes=(-1, 0, 1)` na tensorze rangi 3 CPU wyznacza `(0, 1, 2)` zamiast `(1, 2, 0)`. Na GPU tę próbę zasłania K-086. |
| K-122 | naprawione (`319330e`) | `core/tensor/ops.py:1746` (`_pad_impl`) | `pad` zawsze przekazuje `constant_values` do backendu, więc NumPy i CuPy odrzucają wywołania z `mode="reflect"` lub `"edge"`, nawet gdy podano tylko `mode`. To blokuje też ich testy backward (K-123, K-136). |
| K-123 | naprawione (`319330e`) | `core/tensor/ops.py:1766` (`_pad_impl`) | Przy budowaniu przekroju gradientu `slice(...)` odwołuje się do operacji `ops.slice` z tego samego modułu. Wywołanie próbuje indeksować tensor skalarny i rzuca `IndexError` przy backwardzie stałego paddingu. |
| K-124 | naprawione (`319330e`) | `core/tensor/ops.py:1977` (`_squeeze_impl`) | Wstawianie osi przez `list.insert(axis, 1)` stosuje indeks ujemny do już skróconego kształtu. Dla `squeeze(x, axis=-1)` i wejścia `(2, 3, 1)` gradient ma kształt `(2, 1, 3)`. |
| K-125 | naprawione (`319330e`) | `core/tensor/ops.py:2075` (`_slice_impl`) | Backward przypisuje gradient pod wybrane indeksy, przez co powtórzenie indeksu nadpisuje wcześniejszy wkład. Dla `x[:, [1, 1, 0]]` pozycja 1 ma dostać sumę dwóch wkładów (PyTorch i `check_grad`). |
| K-126 | naprawione (`319330e`) | `core/tensor/ops.py:2163` (`_roll_impl`) | Backward stosuje `-shift` do całej krotki. Przy `shift=(1, -2)` i `axis=(0, -1)` dostajemy `TypeError`. Odwrotny obrót wymaga zmiany znaku każdego przesunięcia. |
| K-127 | naprawione (`319330e`) | `core/tensor/ops.py:2455` (`_repeat_impl`) | Przy `axis=None` backward grupuje dane po długości pierwszej osi. Dla `repeat(x, 2)` z wejściem `(2, 3)` zwraca gradient `(2,)`. Grupowanie ma sumować po dwie kopie każdego z sześciu elementów i odtworzyć kształt `(2, 3)`. |
| K-128 | naprawione (`319330e`) | `core/tensor/ops.py:2457` (`_repeat_impl`) | `repeat(x, 0, axis=1)` daje poprawne puste wyjście, ale backward próbuje zbudować `arange` z krokiem 0. Gradient wejścia powinien zawierać same zera. |
| K-129 | naprawione (`319330e`) | `core/tensor/ops.py:2502` (`_tile_impl`) | Backward rozdziela kształt na `reps + a.shape`. Kopie są jednak przeplecione z odpowiadającymi im osiami wejścia. Dla `reps=(1, 2)` i `reps=(2,)` na macierzy sumowane są wkłady z różnych wierszy zamiast wkładów tego samego elementu. |
| K-130 | naprawione (`319330e`) | `core/tensor/ops.py:2761` (`_sort_impl`) | Sortowanie malejące zawsze odwraca ostatnią oś indeksów. Dla `dim=0` zmienia współrzędne kolumn zamiast odwrócić kolejność wierszy, więc zarówno wartości, jak i indeksy mogą być błędne. |
| K-131 | naprawione (`319330e`) | `core/tensor/ops.py:2764-2775` (`_sort_impl`) | Wartości zwracane przez `sort` są odłączone od grafu. Dla różnych wartości PyTorch kieruje upstream przez odwrotną permutację sortowania. `check_grad` na LunarLearn nie znajduje gradientu wejścia. Wyjście z indeksami pozostaje niedyferencjowalne. |
| K-132 | naprawione (`319330e`) | `core/tensor/ops.py:2797-2799` (`_searchsorted_impl`) | Docstring dopuszcza wielowymiarową uporządkowaną sekwencję traktowaną jako spłaszczona. Dane trafiają do `xp.searchsorted` bez spłaszczenia, np. dla `[[0, 1], [1, 2]]` i wartości 1 operacja zgłasza błąd zamiast zwrócić 1 dla `side="left"`. |
| K-133 | naprawione (`319330e`) | `core/tensor/ops.py:3066-3068` (`_gather_impl`) | Backward na obu backendach wywołuje nieistniejące `xp.indices_like`. Współrzędne trzeba zbudować z indeksu i wybranej osi, sumując ponowne odczyty oraz wkłady z osi rozgłoszonych. |
| K-134 | naprawione (`319330e`) | `core/tensor/ops.py:3121-3124` (`_scatter_impl`) | Gradient tensora bazowego kopiuje upstream również w nadpisanych pozycjach. Te pozycje nie zależą od danych bazowych i mają pochodną 0 (PyTorch i `check_grad`). |
| K-135 | naprawione (`319330e`) | `core/tensor/ops.py:3127-3131` (`_scatter_impl`) | Dla źródła rozgłoszonego z `(1, 2)` na `(2, 2)` jego gradient ma kształt `(2, 2)`. Potrzebna jest suma po rozgłoszonej osi, zweryfikowana przez `torch.scatter` na jawnym widoku `expand_as`. |
| K-136 | naprawione (`319330e`) | `core/tensor/ops.py:1766-1767` (`_pad_impl`) | Po zdjęciu blokad K-122 i K-123 samo wycięcie gradientu zgubi wkłady z brzegów `reflect` i `edge`. Odbicie `[2, 5, 7]` z obu stron daje `[5, 2, 5, 7, 5]`, więc upstream z jedynek daje wejściu `[1, 3, 1]`. Przypadki backward `reflect` i `edge` są już w rejestrze pod K-122. |
| K-137 | naprawione (`29d1892`) | `core/tensor/ops.py:1405` (`_logsumexp_impl`) | Odejmowanie nieskończonego maksimum dawało NaN, a maksimum pustej osi rzucało `ValueError`. F1.7eN używa przesunięcia 0, gdy maksimum jest nieskończone, NaN lub nie istnieje. Redukcja pustego zbioru daje `log(0) = -inf`. |
| K-138 | naprawione (`29d1892`) | `core/tensor/ops.py:2909` (`_scatter_impl`) | Powtórzone indeksy dawały gradient także nadpisanym zapisom, a na GPU `cupy.put_along_axis` mógł zwrócić wartość wcześniejszego zapisu. F1.7eN wyznacza zwycięzców przez `maximum.at` na numerach zapisów w kolejności C. Forward i backward korzystają z tych samych zwycięzców (D-047). |
| K-139 | naprawione (`f8d3632`) | `core/tensor/ops.py:2361,2933` (`_repeat_impl`, `_gather_impl`) | Backward `repeat(axis=None)` i `gather(dim=None)` sumował wkłady do `grad.reshape(-1)`. `zeros_like` zachowuje układ pamięci wejścia, a spłaszczenie tablicy w układzie Fortran (np. po `transpose`) zwraca kopię, więc gradient zostawał zerem bez błędu. `repeat(transpose(w), 2).sum()` dawało same zera zamiast dwójek. Gradient powstaje teraz w układzie C. |
| K-140 | naprawione (`f8d3632`) | `core/tensor/ops.py:1088` (`_reduction_axis`) | K-114 naprawiono tylko w `sum`, `max` i `min`. Dla skalara z `axis=0` lub `-1` `mean`, `var` i `std` rzucały `AxisError`, `cumsum` zwracał kształt `(1,)`, a na GPU wyjątek rzucały też `norm`, `normalize`, `argmax` i `argmin`. Wszystkie redukcje zamieniają teraz taką oś na `None`. |
| K-141 | naprawione (`5290f56`, `a2be757`, `0439c0d`) | `core/tensor/ops.py` (`_suppress_activation_hooks`) | Złożenia pozwalały hookowi zmieniać kroki pośrednie. Przykładowo `var` podawał do hooka średnią, różnicę i wynik, co zmieniało wzór oraz gradient. `cross_entropy` podawał macierz logarytmów prawdopodobieństw, a `dropout` wynik maskowania przed skalowaniem. F1.7a zawiesza hooki na czas obliczeń wewnątrz złożenia i wywołuje je raz na wyniku końcowym. |
| K-142 | naprawione (`29d1892`) | `core/tensor/ops.py:1748` (`_concatenate_impl`) | Backward `concatenate(axis=None)` indeksował kształt przez `None` i rzucał `TypeError`. F1.7eN dzieli płaski gradient według liczby elementów wejść, przywraca ich kształty i dokumentuje zachowanie `axis=None`. |
| K-143 | naprawione (`e17ea43`) | `core/tensor/ops.py:1464,1471` | Backward `matmul` używa wzoru macierzowego bez odtworzenia osi usuniętych przy mnożeniu wektorów. Dla dwóch wektorów przekazuje skalar do `matmul`, a dla wektora i macierzy brakuje iloczynu zewnętrznego. |
| K-144 | naprawione (`e17ea43`) | `core/tensor/ops.py:1464,1471` | W `matmul` na wsadach `.T` odwraca wszystkie osie zamiast dwóch ostatnich. Ponadto gradienty wspólnych operandów wymagają sumowania po osiach broadcastingu. Dla `(2,2,3) @ (1,3,2)` backward zgłasza błąd wymiarów. |
| K-145 | naprawione (`e17ea43`) | `core/tensor/ops.py:1526,1533` | `dot` mnoży gradient elementowo przez drugi operand jak dla pary wektorów. Iloczyn skalara i macierzy zwraca gradient skalara o kształcie macierzy, a dla macierzy i wyższych rang brakuje kontrakcji odpowiednich osi. |
| K-146 | naprawione (`e17ea43`) | `core/tensor/ops.py:2139,2183–2184` | `inv` i `det` transponują również oś wsadu. Dla trzech macierzy 2×2 backward `inv` rzuca wyjątek, a `det` daje `(2,2,3)` zamiast `(3,2,2)`. Czynnik skalarny każdej macierzy w `det` wymaga dwóch końcowych osi jednostkowych. |
| K-147 | naprawione (`e17ea43`) | `core/tensor/ops.py:2183` | Backward `det` wymaga odwrotności nawet dla macierzy osobliwej. Dla `diag(2,0)` CPU rzuca `LinAlgError`, GPU daje błędny gradient. Z rozwinięcia wyznacznika i różnic skończonych wynika gradient `diag(0,2)` (§1). |
| K-148 | naprawione (`e17ea43`) | `core/tensor/ops.py:2273–2276` | Backward `einsum` dopisuje numer operandu do równania, np. `ij,jk,0->ik`. Cyfra jest niedozwolona, a liczba wejść się nie zgadza. Przy zapisie niejawnym równanie pozostaje bez zmian. Dla pierwszego argumentu iloczynu macierzy potrzebne jest `ik,jk->ij`. |
| K-149 | naprawione (`e17ea43`) | `core/tensor/ops.py:2326–2330` | Backward `svd` pomija wkłady od U i Vh. Dla rozkładu z różnymi dodatnimi wartościami osobliwymi gradient samego S przechodzi, ale dodanie ważonych kwadratów elementów U i Vh daje wynik niezgodny z PyTorchem i różnicami skończonymi. |
| K-150 | naprawione (`e17ea43`) | `core/tensor/ops.py:2330` | Część od S w `svd` zakłada pojedynczy zredukowany rozkład. Dla macierzy 3×2 z `full_matrices=True` mnożenie obejmuje nadmiarową kolumnę U. Dla wsadu `diag(S.grad)` wyciąga przekątną z tablicy 2D. Potrzebne jest skalowanie k kolumn U przez k pochodnych każdego rozkładu. |
| K-151 | naprawione (`e17ea43`) | `core/tensor/utils.py:331,396,433,513,592` | Warianty 1D `im2col`, `col2im` i `col2im_transpose` wołają `int(kernel_size)`. Krotka `(3,)` z API op-ów i normalizacji w `nn/layers/conv_nd.py` powoduje `TypeError`, choć rozmiar 3 działa. |
| K-152 | naprawione (`e17ea43`) | `core/tensor/ops.py:2900`, `core/tensor/utils.py:1449` | Backward `col2im_transpose_gather` zawsze wywołuje pomocnik 2D. Kształt 1D lub 3D nie daje się rozpakować do czterech zmiennych. Forward na CPU odpowiada transponowanej konwolucji również w tych wymiarach. Na GPU zasłania to K-055. |
| K-153 | naprawione (`e17ea43`) | `core/tensor/ops.py:3559` | `_avg_pool2d_impl` kończy się po przypisaniu `grad_fn`, więc publiczna funkcja zwraca `None` dla każdego okna. Blokuje także obie kontrole gradientu i ujawnienie K-154. |
| K-154 | naprawione (`e17ea43`) | `core/tensor/ops.py:3555–3557` | `avg_pool2d` interpretuje wiersze jako (pozycja okna, kanał), a `im2col` grupuje je według kanału. W próbie `channels` odtworzenie redukcji przed K-153 daje w pierwszym oknie 1,2 i 1,3 zamiast 0,25 i 2,25. Weryfikacja po przywróceniu wyniku przez porównanie z `F.avg_pool2d`. |
| K-155 | naprawione (`e17ea43`) | `core/tensor/utils.py:1520–1523` | Biliniowy `upsample` przekazuje `align_corners` wprost jako `grid_mode` SciPy. Wyrównanie skrajnych środków wymaga odwrotnej konwencji, a dla półpikseli wartości brzegowych zamiast zer spoza obrazu. Oba warianty różnią się od `F.interpolate`. |
| K-156 | naprawione (`e17ea43`) | `core/tensor/ops.py:3604` | Backward `upsample(mode="nearest")` sumuje oś 3, po czym oś 5 już nie istnieje. `AxisError` także dla skali 1. Suma powinna obejmować obie osie powtórzeń w pierwotnym kształcie sześciowymiarowym. |
| K-157 | naprawione (`e17ea43`) | `core/tensor/ops.py:3607` | Backward biliniowego `upsample` woła `avg_pool2d` na tablicy z nieobsługiwanymi argumentami `kernel_size` i `stride`. Sama średnia też nie jest pochodną. Każdy punkt wyjścia wnosi do sąsiadów swój gradient z wagami interpolacji z forwardu. |
| K-158 | naprawione (`e17ea43`) | `core/tensor/utils.py:1515` | Biliniowy `upsample` na GPU kończy się `AttributeError`, bo CuPy nie udostępnia `cupy.ndimage`. W tym środowisku działa `cupyx.scipy.ndimage.zoom`, ale nadal trzeba uwzględnić konwencję współrzędnych K-155 i backward K-157. |
| K-159 | naprawione (`f1f23a2`) | `core/tensor/utils.py:322,339` (`_im2col_safe_batch`, `_slice_col_batch`) | Praca na ciągłych blokach kolumn mieszała próbki, ponieważ kolumna `p * m + n` należy do próbki `n` na pozycji `p`. Dla dwóch próbek o wartościach [0, 1] i [10, 11] poprawny układ to [0, 10, 1, 11]. W 1D–3D wspólne pomocniki łączą lub wycinają partie wzdłuż osi próbek w kształcie `(wiersze, pozycje, próbki)` i dopiero potem spłaszczają kolumny. |
| K-160 | naprawione (`f1f23a2`) | `core/tensor/utils.py:322` (`_im2col_safe_batch`) | Awaryjne `im2col` rzutowało wynik na globalny `DTYPE`. Przy konfiguracji float32 traciło precyzję wejść float64, a przy konfiguracji testowej wynik pomocnika dla wejścia float32 miał typ float64. Usunięcie rzutowania zachowuje typ wejścia i jego precyzję. |
| K-161 | otwarte | `nn/layers/conv_transpose_nd.py:119` | Z lektury warstwy wynika, że rozmiar wyjścia pomija dylatację. Efektywny rozmiar jądra to `dilation * (kernel - 1) + 1`. Przy jądrze 3 i dylatacji 2 brakuje dwóch pozycji. → F3. |
| K-162 | otwarte | `nn/layers/conv_nd.py:163,193`, `nn/layers/conv_transpose_nd.py:143,175` | Warstwy wpisują wyniki tensorowe grup do surowego bufora `xp.zeros`. Na CPU osobna próba przypisania tensora 4D do wycinka NumPy rzuca `ValueError`. Zapis samych danych utraciłby graf autogradu. Sprawdzić warstwy po K-060 i K-013. → F3. |
| K-163 | naprawione (`f370f1e`) | `core/tensor/ops.py:3803–3813,3852,3867` (`_solve_impl`) | Dla wsadu trzech macierzy 2×2 `A.T` ma kształt `(2,2,3)` i backward rzuca `LinAlgError`. `X_2d.T` też odwraca wszystkie osie. Brakuje sumowania gradientów współdzielonych operandów. Wsad wektorów `(3,2)` trafia do solvera jako macierz, a dla wspólnego wektora `X[:, 0]` wybiera złą oś. CuPy 14.2.0 odrzuca też w forwardzie macierze o różnych wymiarach wsadu, więc trzeba jawnie rozgłosić operandy. |
| K-164 | naprawione (`f370f1e`) | `core/tensor/ops.py:2235,2254` (`_trace_impl`) | `trace` przyjmuje wejścia rangi 3 i 4, bo `xp.trace` liczy ślad po dwóch pierwszych osiach. Dla `(2,2,2)` gradient ma kształt `(2,2)`. Dla macierzy `(2,3)` i `(3,2)` kwadratowe `xp.eye` daje gradient odpowiednio `(2,2)` i `(3,3)`. Właściciel przyjął zakres `torch.trace` — gradient w kształcie macierzy i `ValueError` dla każdej innej rangi. |
| K-165 | naprawione (`f370f1e`) | `core/tensor/utils.py:234` (`_to_tuple`) | Regresja z naprawy K-151. `im2col` i `col2im` w 1D odrzucają rozmiar okna będący liczbą całkowitą NumPy. `ops.im2col(x, np.int64(2), 1)` dla `x` o kształcie `(1,1,6)` dawało `(2,5)`, a teraz rzuca `ValueError`. Dla 2D, 3D i kroku było tak już wcześniej. F1.6a potwierdziło to też dla `col2im_transpose_gather` w 1D–3D. `_to_tuple` normalizuje teraz `int` i `np.integer` do liczb Pythona. |
| K-166 | naprawione (`f370f1e`) | `core/tensor/ops.py:3650` (`_avg_pool2d_impl`) | Okno większe niż obraz z paddingiem nie daje czytelnego błędu. Dla obrazu 2×2, okna 3 i kroku 2 `int(x / s)` zaokrągla do zera i pojawia się `cannot reshape array of size 0`. Przy kroku 1 wynik jest pusty, `(1,1,0,0)`. PyTorch zgłasza błąd w obu przypadkach. Wcześniej zasłaniało to K-153. F1.6a sprawdza `ValueError` z rozmiarami okna i obrazu po paddingu, także dla okna 5 i paddingu 1. |
| K-167 | naprawione (`f370f1e`) | `core/tensor/ops.py:2963` (`im2col_transpose_flat`) | Docstring opisuje tylko wejście 4D i nieistniejący argument `f`, a pomija `kernel_size`, `padding`, `dilation` i `groups`. Funkcja obsługuje 1D–3D. Weryfikacja przez porównanie z podpisem i docstringiem `col2im_transpose_gather`. |
| K-168 | naprawione (`8bb7b96`) | `core/tensor/utils.py:1323` (`im2col`), `:1354` (`col2im`) | Okno z dylatacją większe niż obraz nie daje błędu. Dla obrazu 6×6 z dwoma kanałami, okna 7 i kroku 1 lub 2 wynik jest pusty, `(98,0)`. Dla okna 9 CPU zwraca `(162,0)`, a GPU rzuca `'repeats' should not be negative`. `F.unfold` zgłasza błąd. To odpowiednik K-166 dla samego `im2col`. `col2im` dla obrazu 6×6 i okna 7 zwraca zera, nawet gdy dostanie niepuste kolumny `(98,2)`, a `F.fold` zgłasza błąd. Wspólny `_validate_window` sprawdza każdą oś przed wyborem wariantu 1D–3D (D-042). |
| K-169 | otwarte częściowo | `nn/layers/conv_nd.py:40`, `nn/layers/conv_transpose_nd.py:41` | W `8bb7b96` naprawiono `groups=np.int64(2)` w czterech operacjach kolumnowych (D-042). Pozostają `Conv1D`, `Conv2D` i `Conv2DTranspose`, które z `kernel_size=np.int64(3)` rzucają `ValueError` przez własne kopie `_to_tuple`. W F3 użyć wspólnego `_to_tuple` z `core/tensor/utils.py` (Z-025). |
| K-170 | naprawione (`8bb7b96`) | `core/tensor/ops.py:2241` (`_trace_impl`) | `trace` rzutuje wynik na typ wejścia. Dla macierzy 3×3 int32 wypełnionej `2**30` daje `-1073741824` zamiast `3221225472`. `torch.trace` i `ops.sum` zwracają dla int32 typ int64. Dla bool wynik to `True` zamiast liczby jedynek na przekątnej. Typ akumulatora i wyniku ustalony zgodnie z D-042. |
| K-171 | naprawione (`8bb7b96`) | `core/tensor/ops.py:3845` (`_solve_impl`) | `solve` dla wejść całkowitych rzutuje rozwiązanie na typ całkowity i po cichu ucina ułamki. Dla `[[2,1],[1,3]]` i `[1,2]` zwraca `[0,0]` zamiast `[0.2,0.6]`. `torch.linalg.solve` odrzuca takie wejście. Po `promote_dtype` typ całkowity lub bool powoduje `TypeError` z typami obu wejść (D-041). |
| K-172 | naprawione (`8bb7b96`) | `core/tensor/ops.py:3805` (`_solve_impl`) | Docstring opisywał tylko jeden układ `A x = b`. Uzupełniono opis wsadów, rozgłaszania i sumowania gradientów współdzielonych operandów według `f370f1e`. Zweryfikowano z kodem. |
| K-173 | naprawione (`172044c`) | `core/tensor/ops.py:212–230` | `xp.random.randn(shape, dtype=DTYPE)` nie pasuje do API backendów. NumPy odrzuca `dtype`, a CuPy interpretuje krotkę jako pojedynczy wymiar i rzuca `TypeError`. Testy statystyki N(0, 1), seeda i kształtu są zablokowane dla obu typów. Oba backendy losują przez `standard_normal(size=shape)`, po czym konstruktor tensora stosuje żądany dtype. |
| K-174 | naprawione (`172044c`) | `core/tensor/ops.py:232–251` | `np.random.uniform` odrzuca argument `dtype`, zatem funkcja nie losuje na CPU. Te same przypadki na CuPy zwracają prawidłowe kształty, typy i statystyki. `uniform` otrzymuje granice i kształt, a konstruktor tensora stosuje żądany dtype. |
| K-175 | naprawione (`172044c`) | `core/tensor/ops.py:3971–3995` | Funkcja przekazuje macierz wag `(B,V)` jako `p` do pojedynczego losowania, które przyjmuje jeden rozkład. NumPy zgłasza `'p' must be 1-dimensional`, CuPy zgłasza `Unsupported dtype object`. Wyrocznia sprawdza osobny rozkład w każdym wierszu, m.in. dla `[0.25, 0.75, 0]` i `[0, 0, 1]` oraz 4096 losowań ze zwracaniem. Każdy wiersz dostaje osobne losowanie, z wagami znormalizowanymi w float64. |
| K-176 | naprawione (`172044c`) | `core/tensor/ops.py:3488–3524` | Indeksowanie `[arange(N), target]` obsługuje macierz `(N,C)`, lecz dla dokumentowanego wejścia `(N,C,L)` nie dopasowuje indeksów wsadu i pozycji. Dla `(2,2,3)` oraz etykiet `(2,3)` forward rzuca błąd rozgłaszania na CPU i GPU. Backward powtarza to samo indeksowanie. Dotyczy też przestrzennego `cross_entropy`, które woła NLL po log-softmax. Selekcja i zapis gradientu działają względem osi klas, osobno dla każdej pozycji. Średnia dzieli przez liczbę etykiet. |
| K-177 | naprawione (`172044c`) | `core/tensor/ops.py:3539–3548` | `axis` steruje normalizacją, a NLL zawsze pobiera klasę z osi 1. Dla logitów `(3,2)`, `axis=0` i etykiet `[1,1]` wynik to 0,93751, a PyTorch po przeniesieniu osi klas daje 1,24876. Gradient pochodzi z niewłaściwych komórek. `cross_entropy` przestawia wskazaną oś klas na pozycję 1 przed NLL. |
| K-178 | naprawione (`172044c`) | `core/tensor/ops.py:3568–3579` | Dodatni składnik BCE jest ważony predykcją `a` zamiast etykietą `target`. Dla `a=0.25`, `target=1` daje `-0.25*log(0.25)` zamiast `-log(0.25)`. Porównanie wartości i gradientów z PyTorchem wykrywa błąd, a `check_grad` potwierdza pochodną błędnej funkcji. Składnik dodatniej klasy waży etykieta `target`. Granice float32 są osobnym problemem K-184. |
| K-179 | naprawione (`172044c`) | `core/tensor/ops.py:3365–3404` | Przy dodatnim jawnym `epsilon` mianownik zawiera `C*epsilon` po odjęciu maksimum `m`. Równoważny logarytm mianownika przed przesunięciem to `log(sum(exp(x)) + C*epsilon*exp(m))`. Backward pomija pochodną składnika zależnego od `m`, więc różni się od wyroczni i `check_grad` przy `epsilon=0.125`. Ten sam błąd dotyczy `cross_entropy`. Backward odejmuje wkład zależny od maksimum i dzieli go równo przy remisie. |
| K-180 | naprawione (`172044c`) | `core/tensor/ops.py:3699–3725` | Modulacja focal działa na uśrednionej BCE zamiast na poszczególnych składnikach. Dla logitów `[-2,2]`, etykiet `[1,1]`, `alpha=1`, `gamma=2` i poprawnej BCE modulacja średniej daje 0,51494, a średnia modulowanych składników 0,82594. K-064 obciąża też wynik, zanim dojdzie do redukcji. Wspólny pomocnik dostarcza elementy BCE z logitów. Focal moduluje każdy element przed średnią i stosuje granicę pochodnej przy zaniku BCE. |
| K-181 | naprawione (`172044c`) | `core/tensor/ops.py:3739–3753` | Funkcja liczy Smooth L1 z progiem `delta`, czyli Huber podzielony przez `delta`. Domyślny próg 1 ukrywa różnicę. Dla błędu i `delta` równych 0,5 obecna strata to 0,25, a Huber 0,125. Gradienty także różnią się czynnikiem `1 / delta`. Składnik kwadratowy to `e**2 / 2`, a liniowy to `delta * (abs(e) - delta / 2)`. |
| K-182 | naprawione (`172044c`) | `core/tensor/ops.py:3669–3685` | Operacja nie przekazuje `epsilon` do normalizacji i używa domyślnego dodatku 1e-8. Dla danych z normami poniżej 0,25 test przy `epsilon=0.25` daje stratę 1,24526 wobec 1,01507 przy zastosowaniu `max(norm, epsilon)` dla obu norm. Gradient sprawdzono względem różniczkowalnej formuły z progiem. Obie normy L2 mają dolny próg równy podanemu `epsilon`. |
| K-183 | naprawione (`172044c`) | `core/tensor/ops.py:3646–3654` | Składowa Dice stosuje sigmoidalną zamianę logitów na prawdopodobieństwa. Współdzielone wejście trafia do BCE dla prawdopodobieństw w postaci surowych logitów. Po odizolowaniu K-011 i K-178 dla logitu −2 i etykiety 1 składowa BCE daje 34,53878 zamiast stabilnego `softplus(2)` ≈ 2,12693. Składnik BCE przyjmuje logity, a Dice prawdopodobieństwa po sigmoidzie. |
| K-184 | naprawione (`4b7afc5`) | `core/tensor/ops.py:3603` | `binary_cross_entropy` w float32 zwracało `NaN` dla predykcji równej 1. Górna granica `1 - 1e-15` zaokrągla się do 1, więc składnik ujemnej klasy zawierał `0 * log(0)`. Sigmoid daje dokładnie 1 już dla logitu 17, zatem błąd dotyczył pewnych i poprawnych predykcji w domyślnym typie, także klasy `BinaryCrossEntropy` (`eps=1e-8`) i straty YOLO. `p` i `1 - p` są teraz przycinane osobno, co jest równoważne, bo `1 - clip(p, e, 1 - e) = clip(1 - p, e, 1 - e)`. |
| K-185 | naprawione (`f54a3c1`) | `core/tensor/ops.py:3024` (`_sigmoid_impl`) | `sigmoid` tracił dokładność na krańcach. (1) Gradient `sig * (1 - sig)` był zerem, gdy `sig` zaokrągli się do 1: w float32 już od x = 17, choć powinien wynosić 4,1e-8 (dla x = 20 2,06e-9). Dotyczy CPU i GPU. PyTorch w float32 dla x = 20 też daje 0, więc nie jest tu wyrocznią. (2) `sigmoid(-90)` w float32 na CPU ostrzegało o przepełnieniu `exp(90)` i zwracało 0 zamiast ok. 8,19e-40. Gradient też wynosił zero. F1.7bN liczy wartość i pochodną ze stabilnych wzorów z `exp(-abs(x))`. Na GPU CUDA nadal może zaokrąglać subnormalne wyniki `exp` do zera. Z-026. |
| K-186 | naprawione (`4b7afc5`) | `core/tensor/ops.py:3502` (`_nll_loss_impl`) | Skutek naprawy K-176. Etykiety o złym kształcie były rozgłaszane: dla wyników (3, 2) i etykiet (1,) forward uśredniał trzy wartości, a backward dzielił przez jedną etykietę. Gradient wynosił −1 zamiast −1/3 (różnice skończone). Inny kształt daje teraz `ValueError`, jak w PyTorchu. Dotyczy też `cross_entropy`. |
| K-187 | naprawione (`4b7afc5`) | `core/tensor/ops.py:3634` (`_binary_cross_entropy_logits_elements`) | `-target` na uint8 zawija się (−1 → 255), a na bool rzuca `TypeError`. Dla maski uint8 `binary_cross_entropy_with_logits` dawało −94,96 zamiast 0,633, a `focal` −1,2e134. Dotyczyło też `binary_cross_entropy_dice`. Minus stoi teraz przed sumą obu składników. |
| K-188 | naprawione (`4b7afc5`) | `core/tensor/ops.py:3277,3323,3375,3434,3502` | `sigmoid`, `softmax`, `log_softmax`, `log_sigmoid` i `nll_loss` rzutowały wynik na typ wejścia. `sigmoid([-2, 0, 1, 3])` w int64 dawało same zera, a bool rzucał `TypeError`. Ten sam błąd co K-072 i K-088 w innych grupach. Promocja według D-044. |
| K-189 | naprawione (`4b7afc5`) | `core/tensor/ops.py:4013` (`_multinomial_impl`) | Gdy suma dowolnego wiersza odbiegała od 1, cały wsad przechodził przez softmax. Dla `[[0, 1], [0.5, 0.3]]` pierwszy wiersz losował klasę 0 w 27% przypadków mimo wagi 0. Każdy wiersz jest teraz normalizowany osobno (D-044). |
| K-190 | naprawione (`4b7afc5`) | `core/tensor/ops.py:232` (`_random_uniform_impl`) | Rzutowanie próbek float64 na float32 mogło zaokrąglić je do wykluczonej granicy `high` (3 razy na 10⁸ losowań z [0, 1)). Takie próbki dostają największą wartość poniżej `high`. |
| K-191 | naprawione (`4b7afc5`) | `core/tensor/ops.py:3872` (`_dropout_impl`) | `dropout(keep_prob=0)` zwracał zera w domyślnym typie i bez gradientu, choć docstring wymaga (0, 1]. Wartości powyżej 1 były traktowane jak 1. Teraz `ValueError`, jak w warstwach. |
| K-192 | naprawione (`f54a3c1`) | `core/tensor/ops.py:3232` (`_nll_loss_impl`) | Przed walidacją indeks 5 przy dwóch klasach zawijał się na GPU do klasy 1 (CPU zgłaszał `IndexError`), a −1 oznaczało ostatnią klasę na obu urządzeniach. PyTorch odrzuca etykiety spoza [0, C), z wyjątkiem `ignore_index`. Kontrola na GPU wymaga synchronizacji przy każdym wywołaniu (ok. 0,5 ms na GTX 1060 dla 256 etykiet, całe `cross_entropy` ok. 1,3 ms). F1.7bN zgłasza `ValueError` na obu urządzeniach (D-046, Z-026). |
| K-193 | naprawione (F1.10 N) | `amp/amp.py:121` (`_cast_arg_to`) | Rzutowanie gubiło hook aktywacji. Teraz dyspozytor kopiuje hooki aktywacji na wewnętrzny tensor i współdzieli go między wystąpieniami tego samego wejścia. `neg([2])` z hookiem `out * 3` daje −6 i gradient −3. D-045 obejmuje też złożenia i sekwencje argumentów. |
| K-194 | naprawione (`5ef31cb`) | `core/tensor/utils.py` (`_halve_on_memory_error`) | Szacunek wolnej pamięci ponawiał pełną partię na CPU i zaniżał rozmiar transponowanych okien. Po `MemoryError` wspólny pomocnik zwalnia traceback i zmniejsza partię do połowy z zaokrągleniem w górę. Jeśli jedna próbka też się nie mieści, zgłasza pierwotny wyjątek. Inne błędy przechodzą bez ponowienia. Wynik jest alokowany przed pętlą (Z-028). |
| K-195 | naprawione (`e97bbcb`) | `core/tensor/utils.py:146` (`_checkpoint_forward`) | Krawędzie `_prev` trzymały obiekty Tensor, a każdy obiekt trzymał swoją tablicę. Wynik segmentu zachowywał przez to wszystkie wyniki pośrednie do końca forwardu. F1.7dN przenosi w forwardzie uporządkowaną krotkę różniczkowalnych wejść spoza segmentu. Dla 20 mnożeń tablicy 1 MB szczyt spadł z 21,03 MB do 3,01 MB. Z-030. |
| K-196 | naprawione (`f54a3c1`) | `core/tensor/ops.py:3578` (`_triplet_impl`), `:3614` (`_bbox_iou_impl`), `:3650` (`_iou_loss_impl`) | Funkcje odrzucały `Parameter` i zgłaszały `TypeError`, np. „'Parameter' object is not subscriptable”. `mean_squared_error` i `cross_entropy` go przyjmują. Tak samo przed F1.7a. F1.7bN wywołuje `ensure_tensor` na początku każdej funkcji, więc hooki parametru otrzymują wynik końcowy (Z-029). |
| K-197 | naprawione (`f54a3c1`) | `core/tensor/ops.py:3698` (`dropout`, docstring) | Po F1.7a docstring pomijał fakt, że bez maski i bez hooków funkcja zwraca ten sam obiekt, a z hookiem przekazuje mu kopię. Zmiana takiego wyniku w miejscu zmienia więc wejście. F1.7bN dopisuje „Without activation hooks, the input tensor itself is returned.” (Z-029). |
| K-198 | zamrożone | `quantization/utils.py:112` (`quantize_4bit`) | `fake_quantize_4bit` z włączonym gradientem trafia na `ops.argmin(diffs, dim=1)` i zgłasza `TypeError`, ponieważ `argmin` przyjmuje `axis`. Potwierdzone przed i po F1.7dN. W `no_grad()` `fake_quantize_4bit` zwraca wejście bezpośrednio, więc ręczne `_prev` z tej funkcji nie uczestniczy w forwardzie `checkpoint`. |
| K-199 | otwarte | `nn/layers/dense.py:112` (`initialize`) | Bias ma kształt `(nodes, 1)`, a wyjście `(N, nodes)`. Docstring podaje `(1, nodes)`. `Dense(3)` z 4 próbkami rzuca `ValueError` przy rozgłaszaniu, a z 3 próbkami bez błędu dodaje bias do próbek zamiast do jednostek. Potwierdzone na CPU i GPU na `fef59ca`. Zadanie: F2.3 (N). |
| K-200 | naprawione (`133fe88`) | `data/augmentation/utils.py`, `ml/preprocessing/normalization.py` | Konwersja dostaje typ backendu. Wcześniej dostawała moduł NumPy i odrzucała dane wejściowe. Sprawdzono listę w augmentacji oraz trzy tryby `Normalizer` względem scikit-learn. |
| K-201 | otwarte | `nn/initializations/initializations.py:15,56` | `calculate_fan_in_and_fan_out` i `Orthogonal` przekazują krotkę do `xp.prod`. Na GPU `He((3, 3, 2, 4))` i `Orthogonal((6, 4))` rzucają `AttributeError: 'tuple' object has no attribute 'prod'`. Potwierdzone z `device: gpu` w YAML. → F2.2. |
| K-202 | otwarte | `nn/initializations/initializations.py:60,67` | Dla szerokiej macierzy zredukowane QR daje za mało kolumn w Q. Na CPU `Orthogonal((4, 6))` próbuje zmienić kształt 16 elementów na (4, 6), co daje `ValueError`. Potwierdzone w F1.8-E. → F2.2. |
| K-203 | otwarte | `nn/layers/conv_nd.py:61`, `nn/layers/conv_transpose_nd.py:61` | `super().__init__()` jest wywołane po ustawieniu atrybutów, a `BaseLayer.__init__` zeruje m.in. `filters`, `kernel_size`, `strides`, `padding`, `activation` i `w_init`. Pierwszy forward `Conv1D`–`Conv3D` i ich wersji `Transpose` z `w_init="he"` rzuca `TypeError` (`None % int`). Z domyślnym `w_init="auto"` warstwa nie powstaje wcale (K-060). Potwierdzone na CPU na `7dc109a`. Zasłania K-013 i K-162. → F3 gr. 1. |
| K-204 | otwarte | `nn/optim/optimizers/base_optimizer.py:91-96` (`_get_lr`) | `lr *= lr_scale` zmienia w miejscu tablicę `self.learning_rate`. Dla `lr=0.1`, `lr_scale=0.5` i gradientu 1 kolejne kroki mają 0,05, 0,025 i 0,0125 zamiast stałych 0,05. `lr_scale` parametru lub warstwy zmienia więc na stałe krok całego optymalizatora. Potwierdzone na CPU na `7dc109a`. To pkt 4 z §6 planu F1.8, nie dopisywać drugi raz. → F2.5. |
| K-205 | otwarte | `nn/transformer/attention/causal_scaled_dot_product_attention.py:29` | `ops.ones(seq_len, seq_len)` przekazuje drugi wymiar jako `dtype`, więc forward rzuca `TypeError`. Potrzebne `ops.ones((seq_len, seq_len))`. Potwierdzone na CPU na `7dc109a`. → F3 gr. 10. |
| K-206 | zamknięte (F1.9, pkt 1) | `core/engine/engine.py:22,634,636` | Błędne odczyty `backend.SCALLING_FACTOR` zniknęły z usunięciem starego silnika (D-005, D-056). |
| K-207 | naprawione (F1.8-E, krok 7) | `core/tensor/ops.py` (`_dropout_impl`, `_multinomial_impl`) | Przy backendzie CPU i danych z GPU oba losowania stosują oczekujący seed CuPy. Dwukrotne `set_seed(42)` daje wyniki zgodne z `cupy.random.RandomState(42)`. Dane CPU zostawiają flagę ustawioną (D-051). |
| K-208 | naprawione (F1.8-E, krok 5a) | `tests/core/backend/test_config.py` | Test obu generatorów po błędach `scaling_factor` i `cupy.random.seed` wykrywa usunięcie `_np.random.set_state` i przeniesienie seeda przed walidację współczynnika. |
| K-209 | naprawione (F1.8-E, krok 5a) | `core/backend/backend.py` (`apply_config`) | `except BaseException` przywraca ustawienia i stan NumPy także po `KeyboardInterrupt` z `set_seed`, po czym przekazuje wyjątek dalej. |
| K-210 | naprawione (F1.8-E, krok 5a) | `core/backend/backend.py` (`use_gpu`) | Po błędzie `warmup_cupy()` wracają poprzednie `xp` i `USING`. Zastosowany seed CuPy pozostaje wykorzystany. Sprawdzono start na CPU i GPU. |
| K-211 | naprawione (F1.8-E, krok 5a) | `core/backend/config.py` (`load_config`) | Docstring wyjaśnia, że `apply_config(load_config())` stosuje również `device: gpu` z YAML i bez karty wymaga nadpisania przez `--device cpu`. |
| K-212 | naprawione (F1.8-E, krok 5a) | `core/backend/context.py` (`_BackendScope._restore`) | Po powrocie na GPU kontekst stosuje seed CuPy ustawiony w bloku CPU (D-051). |
| K-213 | naprawione (`83f42b1`) | `core/tensor/tensor.py`, `core/tensor/utils.py` | Rzutowanie przez `astype` obcinało skalary. Jawny typ przy tworzeniu tensora i w `ensure_tensor` daje `OverflowError` dla 300 jako uint8 i 2⁴⁰ jako int32 oraz `TypeError` dla 1+2j jako float64. Zawijanie w arytmetyce pozostaje przy typie wywnioskowanym z `like`. |
| K-214 | naprawione (`83f42b1`) | `tests/core/tensor/test_tensor.py` | Wcześniejszy test K-094 nie wykonywał obliczenia między transferami. Mnożenie na drugim urządzeniu wykrywa brak transferu gradientu w obu kierunkach, także w `checkpoint`. |
| K-215 | naprawione (`83f42b1`) | `core/tensor/utils.py` (`ensure_tensor`) | Surowa tablica CuPy w operacji z tensorem CPU zgłasza wspólny błąd D6. Przeniesienie przez `Tensor(array, device="cpu")` pozostaje jawne. Test obejmuje również oba kierunki dodawania. |
| K-216 | naprawione (`83f42b1`) | `core/tensor/ops.py` (`_clip_impl`) | Sprawdzenie urządzeń obu granic i wejścia daje komunikat D6 przed wywołaniem funkcji tablicowej. |
| K-217 | naprawione (`83f42b1`) | `tests/core/tensor/test_utils.py` | Test `RecurrentDropout` sprawdza typ maski i skali po ustawieniu float32 oraz po włączeniu mixed precision (float16). |
| K-218 | naprawione (`8843bc0`) | `tests/core/test_ops_c.py` (`test_folding_fallback_preserves_dtype_and_device`) | Nowe przypadki wywołują bezpośrednio pomocniki składania 1D–3D bez grupowania. Wymuszają pracę partiami i weryfikują typ float32 oraz urządzenie wyniku przy backendzie CPU w float64, z danymi z CPU i GPU. |
| K-219 | naprawione (`8843bc0`) | `core/stateful.py` (`_move`) | `Stateful.to` odtwarza `namedtuple` z zachowaniem typu i nazw pól. Test GPU potwierdza przeniesienie tablic i dostęp do obu pól. |
| K-220 | otwarte | `core/tensor/tensor.py:63` | `Tensor(np.int64(300), dtype="uint8")` daje 44, a `Tensor([300], dtype="uint8")` daje `[44]`. PyTorch w obu przypadkach zgłasza `RuntimeError`. To nie regresja, tak samo było przed F1.8. K-213 objęło tylko skalary Pythona, a plan zostawił listy bez zmian. Zadanie: F3 gr. 0. |
| K-221 | otwarte | `core/tensor/ops.py:2104` (`_slice_impl`) | Przy backendzie CPU `ops.slice(tablica_numpy, (indeks_na_gpu,))` zgłasza błąd D6, choć dane hosta powinny przejść na urządzenie tensora (D6 planu F1.8), jak w `add` i `gather`. `ensure_tensor(a)` nie uwzględnia urządzenia indeksów. Komunikat jest czytelny, a przypadek rzadki. Zadanie: F3 gr. 0. |
| K-222 | otwarte | `nn/optim/optimizers/adafactor.py:31` | `AdaFactor` z domyślnym `relative_step=True` czyta nieistniejące `self.learning_rate0` i w pierwszym kroku zgłasza `AttributeError`. Z `relative_step=False` krok się wykonuje. Potwierdzone na CPU na `a127852`. → F3 gr. 6. |
| K-223 | otwarte | `data/dataloader/utils.py:287` (`to_backend`) | `_is_xp_array` (l. 31) uznaje także tablice NumPy, więc `to_backend` zwraca je bez przeniesienia, a gałąź dla NumPy niżej jest nieosiągalna. Po `use_gpu()` `DataLoader(normalize=True)` zgłasza `TypeError: Unsupported type <class 'numpy.ndarray'>` (`dataloader.py:93`), a `to_tensor=False` zwraca partie NumPy. Domyślne ustawienia działają, bo `Tensor` przenosi dane hosta (D-052). Sprawdzona poprawka: `if backend.is_array(batch): out = backend.to_device(batch, backend.get_device())`. → F2.6. |
| K-224 | otwarte | `ml/cluster/kmeans.py:77` | CuPy nie obsługuje `random.choice(n, p=probs)` bez `size`, więc `KMeans` i `MiniBatchKMeans` zgłaszają na GPU `NotImplementedError`. Sprawdzona poprawka: `int(xp.random.choice(n_samples, size=1, p=probs)[0])`, która na CPU daje te same losowania. → F5. |
| K-225 | otwarte | `data/synthetic/utils.py:208,246`, `data/synthetic/make_shapes_detection_occluded.py:108-109` | `xp.clip` dostaje liczbę `float`, co w CuPy daje `AttributeError: 'float' object has no attribute 'clip'`. Na GPU nie działają `make_shapes_detection`, `make_shapes_detection_occluded`, `make_shapes_segmentation` i `make_bouncing_shapes_tracking`. W `utils.py` wystarczy przyciąć gotową tablicę ramki (sprawdzone), a w `occluded` użyć `min` i `max` na liczbach (niesprawdzone). → F6. |
| K-226 | otwarte | `nn/optim/schedulers/warm_restarts_cosine_annealing.py:8` | `super().__init(...)` zamiast `super().__init__(...)`, więc utworzenie `WarmRestartsCosineAnnealing` zgłasza `AttributeError`. → F3 gr. 7. |
| K-227 | otwarte | `data/synthetic/make_regression.py:39` | `_get_rng(xp, random_state)` przekazuje dwa argumenty do funkcji jednoargumentowej. `make_regression()` zgłasza `TypeError`. → F6. |
| K-228 | otwarte | `data/synthetic/utils.py:187` (`_triangle_mask`), wywołania w `make_shapes.py:108,131`, `make_bouncing_shapes.py:86`, `make_shapes_caption.py:67`, `make_attribute_binding.py:66` | Wywołania nie pasują do `_triangle_mask(yy, xx, cy, cx, size, theta, dtype)`, które zwraca parę (maska, wierzchołki). `make_shapes` pomija `dtype`, a `make_bouncing_shapes` podaje `r` (`TypeError`). `make_shapes_caption` i `make_attribute_binding` z kształtem `triangle` używają całej pary jako maski (`IndexError`). → F6. |
| K-229 | otwarte | `data/synthetic/make_sparse_classification.py:83` | `inf_sorted[pos]` jest liczone przed odrzuceniem `pos == n_informative`, więc na CPU `make_sparse_classification()` zgłasza `IndexError: index 50 is out of bounds`. Na GPU błąd się nie pojawia, bo CuPy nie zgłasza indeksów spoza zakresu. → F6. |
| K-230 | otwarte | `nn/loss/loss.py:62–83` (`CrossEntropy`) | Docstring obiecuje prawdopodobieństwa po softmax i etykiety one-hot. `forward` deleguje do `ops.cross_entropy`, które stosuje `log_softmax` do logitów i wymaga indeksów klas (D-044). Na CPU dla logitów `[[2, 0]]` oraz indeksu `[0]` wynik to ok. 0,126928. Podanie prawdopodobieństw podnosi wynik do ok. 0,383166, a etykieta `[[1, 0]]` zgłasza `ValueError` dla kształtu. Zadanie: F2.4N. |
| K-231 | otwarte | `nn/loss/loss.py:100–130` (`Focal`) | `Focal()` zgłasza `TypeError`, bo `__init__` woła `super().__init__(trainable=False)`, a `BaseLoss` nie ma konstruktora. Potwierdzone na CPU. Docstring obiecuje prawdopodobieństwa po softmax oraz indeksy klas lub one-hot, a `ops.focal` przyjmuje logity i etykiety z [0, 1] dla każdego elementu. Ten sam `TypeError` z konstruktora daje `GANLoss()` (`nn/gans/ganloss.py:14`), więc `GAN` nie da się utworzyć. Zadanie: F3 gr. 5. |
| K-232 | otwarte | `nn/transformer/transformer.py:66–80`, `nn/transformer/decoder_block.py:23` | `Transformer` wywołuje `DecoderBlock(cross_attn=...)`, którego argument nazywa się `use_cross_attn`. `GPT2Small(vocab_size=16)` kończy się `TypeError` na CPU. Zadanie: F3 gr. 10. |
| K-233 | otwarte | `train/models/vision/resnet.py:17–26,31` | `ResNet` ustawia `self.groups` po wywołaniach `_make_layer`, które już odczytują to pole. `ResNet18(stem=False)` kończy się `AttributeError` na CPU. Zadanie: F7. |
| K-234 | otwarte | `utils/serialization.py:22,29` | `serialize_value` pozostawia elementy zespolone zwrócone przez NumPy, których `json.dumps` nie obsługuje. Na CPU `json.dumps(serialize_value(np.array([1 + 2j])))` zwraca `TypeError`. Stara funkcja z `core/engine/engine.py` zachowywała się tak samo. Zadanie: F4 (zapis i odczyt). |
| K-235 | naprawione (F1.10 N) | `amp/amp.py:76` | Zagnieżdżony `autocast` wyłączał dyspozytor bloku zewnętrznego. Teraz przywraca ustawienia także po wyjątku. O skalowaniu straty po forwardzie decyduje blok zewnętrzny. |
| K-236 | naprawione (F1.10 N) | `amp/amp.py:157` | `var([-300, 300])` zwracało inf, bo mnożenie wewnątrz redukcji obniżało precyzję do float16. Dyspozytor zawiesza automatyczne rzutowanie na czas operacji w pełnej precyzji. Wynik float32 to 90000, gradient [−300, 300]. |
| K-237 | naprawione (F1.10 N) | `amp/amp.py:111–155` | Dyspozytor zmieniał też typy indeksów i masek. Rzutuje tylko wejścia zmiennoprzecinkowe i zachowuje całkowite wyniki redukcji. `gather` przyjmuje indeksy int64, suma maski zwraca int64, a średnia domyślny float (D-031, D-032). |
| K-238 | naprawione (F1.10 N) | `amp/loss_scaler.py:97` | Statyczny skaler zwracał `None`. Wspólna metoda obu skalerów zwraca `False` przy inf/nan i `True` po odskalowaniu. |
| K-239 | naprawione (F1.10 N) | `amp/loss_scaler.py:84` | `xp.sum(g.data)` dostawało na GPU `MemoryPointer`, a na CPU suma skończonych gradientów mogła się przepełnić. `isfinite` sprawdza każdy element na urządzeniu gradientu. |
| K-240 | naprawione (F1.10 N) | `amp/loss_scaler.py:74` | Współdzielony parametr mógł wystąpić kilka razy w `parameters(with_layer=True)`. Skaler dzieli każdą tablicę tylko raz, więc dla gradientu 12 i skali 4 daje 3 zamiast 0,75. |
| K-241 | naprawione (F1.10 N) | `amp/loss_scaler.py:157–185` | Dodano `DynamicLossScaler.state_dict` i `load_state_dict`. Wznowienie treningu zachowuje skalę, liczbę udanych kroków, interwał, mnożnik i granice. |
| K-242 | naprawione (`c558c05`, `267fb8a`) | `amp/amp.py:193–245` | `step_if_ready` korzysta z decyzji po jawnym odskalowaniu również po podmianie tablicy gradientu i obliczeniu straty drugiego modelu (K-248). Powtórzenie operacji przed aktualizacją skali zgłasza `RuntimeError`. K-245 dotyczy kolejności w `Trainer`. |
| K-243 | naprawione (`c558c05`, `267fb8a`) | `amp/loss_scaler.py:56`, `amp/amp.py:143–155` | Skaler podnosi precyzję straty float16 przed mnożeniem i zawiesza automatyczne rzutowanie. Redukcje zachowują typ mastera, więc przy S = 65536 gradient straty nie przepełnia się na rzutowaniu wyniku (K-246). |
| K-244 | naprawione (F1.10 N) | `core/tensor/parameter.py:23,144` | Pierwsza kopia `compute` bezwarunkowo używała float16. Konstruktor i `to_compute()` stosują teraz tę samą regułę, więc przy wyłączonym AMP zachowują 1 + 2⁻³⁰ w float64. |
| K-245 | otwarte | `train/trainer.py:115–124`, `train/gradient_processor/gradient_processor.py:137–193` | `Trainer` wywołuje `process` przed odskalowaniem. Przycięcie do 2 dla gradientu 3 i skali 16 dałoby 2/16 zamiast 2. Gdy `process` odrzuci inf/nan, nie dojdzie do `step_if_ready` i zmniejszenia skali. Od `267fb8a` odrzucony krok zostawia też włączone skalowanie: następne `scale_loss` przy wyłączonym AMP dało 3072 dla straty 3 (S = 1024). Odskalować przed `process`, a `update_scale()` wywołać także po odrzuceniu kroku. Zadanie: F2.7 (Z-048). |
| K-246 | naprawione (`267fb8a`) | `amp/amp.py:143–155`, `amp/loss_scaler.py:69–72` | Pochodna S = 65536 przechodziła przez rzutowanie straty do float16 (maksimum 65504), dając inf. `REDUCE_FP32` obejmuje teraz `nll_loss`, a wyniki zmiennoprzecinkowe zachowują typ mastera. Dla `cross_entropy` na 4 próbkach liczba pominiętych kroków spadła z 9 do 0 na 80. |
| K-247 | naprawione (`267fb8a`) | `amp/loss_scaler.py:200–210`, `amp/amp.py:225` | Zmiana skali przy odskalowaniu pierwszego modelu dawała drugiemu g·S/S′. Dopiero `update()` uwzględnia inf/nan z dowolnego modelu lub liczy jeden udany krok. Pusta aktualizacja zachowuje skalę i licznik. |
| K-248 | naprawione (`267fb8a`) | `amp/amp.py:213–228` | Podmiana tablicy przy przycięciu i kolejna strata powodowały drugie dzielenie (2/16 = 0,125). Do `update_scale()` stan przechowuje referencję do modelu, decyzję o kroku i informację o próbie kroku. |
| K-249 | naprawione (`267fb8a`) | `amp/amp.py:98–99,210,242` | Wyłączenie `autocast` po `backward` zostawiało gradient 3072 zamiast 3. Pierwsze skalowanie wyznacza wspólną skalę kolejnych strat i wymusza odskalowanie niezależnie od późniejszych bloków `autocast`. |
| K-250 | naprawione (`267fb8a`) | `amp/amp.py:111–119` | Wyznaczanie typu wyniku pomijało cele podane jako tablice. Po usunięciu rzutowania wyniku `MeanSquaredError` daje 90 000 w float32 zarówno dla celu CuPy, jak i `Tensor`. |
| K-251 | naprawione (`267fb8a`) | `amp/loss_scaler.py:70–72` | `scale_loss` korzysta z `_cast_arg_to`, więc hook aktywacji na stracie float16 działa raz i modyfikuje gradient. Publiczne `astype` bez zmian. |
| K-252 | otwarte | `core/tensor/parameter.py:144–148` | `to_compute()` patrzy tylko na `MIXED_PRECISION`. W bloku `autocast(enabled=False)`, np. `Trainer.train(train_amp=False)`, wagi są w float16, a strata nie jest skalowana, więc gradient 1e-8 staje się zerem. Z kodu wynika, że tak samo jest bez karty GPU. Przy domyślnym `mixed_precision: false` problem nie występuje. Kontrakt: D-062. Zadanie: F2.7. |
| K-253 | otwarte | `core/tensor/utils.py:221–223` | `checkpoint` nie odtwarza ustawień `autocast` przy ponownym liczeniu segmentu. Mnożenie liczone w przód w float16 powtarza się w float32, więc gradient odpowiada innym wartościom pośrednim. Zadanie: F3 gr. 0, razem z K-106. |
| K-254 | otwarte | `nn/optim/lr_finder/lr_finder.py:80–84` | `LRFinder.find` skaluje stratę przed `_check_loss`. Gdy odrzuci inf i przerwie pętlę przed krokiem, pozostaje aktywne skalowanie (regresja z `267fb8a`, na `c558c05` strata wraca bez zmian). Przy S = 16 następne `scale_loss` po `autocast(enabled=False)` zwróciło 48 dla straty 3. Sprawdzić stratę przed skalowaniem. Zadanie: F3 gr. 7 (Z-050). |
| K-255 | otwarte | `nn/gans/utils.py:81–87,95–99` | `r1_penalty` i `standard_penalty` liczą normę gradientu wejścia po skalowaniu pomocniczej straty bez dzielenia przez S. Na GPU dla D(x) = −x, x o kształcie (2, 1) i γ = 2 kara R1 wyniosła 1 bez AMP i 256 przy S = 16 (czynnik S²). Zadanie: F7 (Z-050). |
| K-256 | otwarte | `nn/gans/gan.py:80,94,102` | `GAN.step` zwraca `d_loss` i `g_loss` po `scale_loss`, czyli pomnożone przez S, np. 1328 przy S = 1024. Zapamiętać wartości przed skalowaniem. Błąd sprzed F1.10. Zadanie: F7. |
| K-257 | otwarte | `train/trainer.py:156` | `Trainer` nigdzie nie ustawia `self.scaler`, więc zapis historii na końcu pierwszej epoki zgłasza `AttributeError`. Użyć `amp.STATE.scaler`. Błąd sprzed F1.10. Zadanie: F2.7. |
| K-258 | otwarte | `train/trainer.py:37–39`, `train/gradient_processor/gradient_processor.py:114` | `Trainer` przekazuje domyślne `grad_noise_std=None`, a `_add_gradient_noise` porównuje je z 0. Pierwszy `process` zgłasza `TypeError`. `None` zastępuje też domyślne `grad_noise_decay` i `grad_ema_decay`, bo `options.get` zwraca istniejący klucz (`gradient_processor.py:24–25`). Błąd sprzed F1.10. Zadanie: F2.6aN (w F1.11 przeniesione z F2.7 razem z `GradientProcessor`). |
| K-259 | naprawione (F1.10b) | `amp/amp.py:185–202,241–250` | Docstringi opisują dwa warunki D-058. `unscale_grads` trzeba wywołać po ostatnim `backward` danego modelu, bo późniejsze `backward` dodaje gradient pomnożony przez S (3072 zamiast 3 dla S = 1024, tak samo w `GradScaler`). `update_scale` trzeba wywołać także po przerwaniu iteracji, żeby zakończyć skalowanie. Przy przerwaniu przed odskalowaniem skala i licznik pozostają bez zmian. |
| K-260 | otwarte | `nn/module.py:227–239`, `nn/layers/base_layer.py:161–179` | `train()` i `eval()` nie przechodzą przez listy ani dzieci warstw. Po `Sequential(...).eval()` warstwy zostają w trybie uczenia, więc Dropout działa podczas ewaluacji. To samo dotyczy `ModuleList`. Zadanie: F2.1N. |
| K-261 | otwarte | `nn/module.py:78–103`, `nn/container.py:53–66,114–118`, `nn/layers/base_layer.py:197–216` | Zbieranie parametrów jest niepełne. `Module` pomija Parameter wprost w atrybucie i warstwy w listach, `BaseLayer` pomija dzieci typu `Module`, `Sequential.named_parameters()` zwraca pustą listę, a `Sequential.parameters(with_layer=True)` zgłasza `TypeError`, choć używają go amp/ i `GradientProcessor`. Wspólna waga dwóch warstw jest zwracana dwa razy. Nazwy z `ModuleList` mają postać `mlblock0..W`. Zadanie: F2.1N. |
| K-262 | otwarte | `nn/module.py:54–58,262–350`, `nn/layers/base_layer.py:130–137` | `repr` modelu zgłasza `AttributeError`, bo `Module` nie ma `extra_repr` ani `count_parameters`. `summary()` czyta nieistniejące `_modules`. `BaseLayer.count_parameters` liczy tylko W i b. Zadanie: F2.1N. |
| K-263 | otwarte | `nn/layers/base_layer.py:79–97` | `load_state_dict` na warstwie bez wag zapisuje stan w `_pending_state`, ale nikt nie woła `apply_pending_state_if_any`. Pierwszy forward po cichu używa losowych wag. Zadanie: F2.1N. |
| K-264 | otwarte | `nn/module.py:17–34`, `core/tensor/parameter.py:50–72` | `state_dict()` zwraca żywe tablice, więc zapisany stan zmienia się razem z wagami. Listy warstw zapisuje jako te same obiekty i po `load_state_dict` dwa modele współdzielą warstwy. Zadanie: F2.1N. |
| K-265 | otwarte | `nn/initializations/initializations.py:4–20` | fan_in jest liczone z pierwszej osi, a `Dense` ma W w układzie (nodes, n_in), a konwolucje (G, out, in, *k). Dla `Dense(400)` i 100 wejść odchylenie He to 0,071 zamiast 0,141. Startowa strata sieci 784 → 256 → 10 wynosi 20,3 zamiast ok. 3,2. Układ według D-061. Zadanie: F2.2N, konwolucje w F3 gr. 1, komórki RNN `(n_in, hs)` w F3 gr. 4. |
| K-266 | otwarte | `nn/initializations/initializations.py:79–86,165` | Aliasy `he_uniform`, `xavier_normal` i `lecun_uniform` zgłaszają `TypeError` (`uniform` podane drugi raz), a `xavier_uniform` losuje z rozkładu normalnego. `auto` nie zna `relu6` ani None. `gain` działa tylko dla `orthogonal`. Zadanie: F2.2N. |
| K-267 | otwarte | `nn/activations/activations.py` (`sigmoid`, `swish`, `mish`, `softplus`, `elu`, `selu`) | Wzory składane z `exp` dają na krańcach 0 · inf. Gradient to NaN dla x poniżej ok. −89 w float32 i −710 w float64, a `softplus` daje inf już w wyniku. Gotowe `ops.sigmoid`, `ops.elu` i `ops.log_sigmoid` są stabilne. Zadanie: F2.2N. |
| K-268 | otwarte | `nn/layers/dense.py:143–144` | Leniwa inicjalizacja bierze liczbę cech z `shape[1]`. Wejście (N, T, n_in) zgłasza `ValueError`, choć `torch.nn.Linear` przyjmuje (*, n_in). Wejście 1D daje `IndexError`. Blokuje `PatchEmbedding`. Zadanie: F2.3N. |
| K-269 | otwarte | `nn/layers/dense.py:51,105,151`, `nn/transformer/transformer.py:81–82`, `train/models/nlp/bert.py:48` | Z `transpose_weight=True` warstwa tworzy W jako (nodes, n_in), a mnoży `A @ W`, więc własna inicjalizacja daje zły kształt. Transformer i BERT używają tej flagi z wagą embeddingu (vocab, d), która pasuje do `A @ W.T`. Zadanie: F2.3N (`Dense`), F3 gr. 10 (modele). |
| K-270 | otwarte | `nn/optim/optimizers/adamw.py`, także `adan.py`, `qhadamw.py`, `radamw.py`, `ranger21.py`, `rmsprop.py` | `AdamW(weight_decay=0.01)` nie stosuje zaniku, bo `enable_weight_decay` ma domyślnie False, a konstruktor go nie zmienia. Wynik jest taki jak z `Adam`. Zadanie: F2.5N (`AdamW`), F3 gr. 6 (pozostałe). |
| K-271 | otwarte | `nn/optim/optimizers/base_optimizer.py:100–145` i wywołania w 22 optymalizatorach | Zanik liczy się od już zaktualizowanych wag: (θ − lr·u)(1 − lr·wd) zamiast θ(1 − lr·wd) − lr·u. Różnica na krok to lr²·wd·u. Dla `lr=0.1` i `wd=0.5` po 5 krokach odchyłka od `torch.optim.AdamW` wynosi 0,019. Zadanie: F2.5N (cztery klasy), F3 gr. 6 (18 pozostałych). |
| K-272 | otwarte | `nn/optim/optimizers/base_optimizer.py:15–52` | `state_dict()` kopiuje głęboko słownik, którego kluczami są obiekty `Parameter`. Po wczytaniu klucze to inne obiekty, więc momenty przepadają, a licznik `t` zostaje. Klucze powinny być nazwami parametrów. Zadanie: F4 (zapis i odczyt). |
| K-273 | otwarte | `nn/optim/optimizers/base_optimizer.py:151–155` | `zero_grad(model.parameters(with_layer=True))` nic nie zeruje, bo pomija słowniki, które `step` przyjmuje. Zadanie: F2.5N. |
| K-274 | otwarte | `data/dataloader/utils.py:61–77` (`_to_tensor_tree`) | `Tensor(tablica)` bez typu rzutuje etykiety int64 na float, więc `CrossEntropy` zgłasza `IndexError`. Zadanie: F2.6N. |
| K-275 | otwarte | `data/datasets/datasets.py:952`, `data/datasets/utils.py:42–98` | Plik ma dwie definicje `_download` i `_download_from_mirrors`. Druga, aktywna, nie przyjmuje `expected_md5`, więc pierwsze pobranie MNIST zgłasza `TypeError`. Zadanie: F2.6N. |
| K-276 | otwarte | `data/datasets/datasets.py` (19 loaderów), `data/datasets/utils.py:111` | `as_dataset=True` przekazuje `ArrayDataset` nieistniejący argument `dtype` (`TypeError`). `shuffle=True` na GPU indeksuje tablicę NumPy permutacją CuPy (`TypeError`). Zadanie: F2.6N. |
| K-277 | otwarte | `data/dataloader/dataloader.py:15–60` | `batch_size=0` daje `ZeroDivisionError`, brakuje `drop_last`, a statystyki do normalizacji liczą się zawsze po osi 0 próbki, niezależnie od `channel_dim`. Zadanie: F2.6N. |
| K-278 | otwarte | `data/dataloader/dataloader.py:65,155` | Na GPU permutacja jest tablicą CuPy, a `int(i)` przenosi każdy indeks osobno (ok. 85 µs). Epoka 60 tys. próbek zajmuje ok. 5 s zamiast 0,2 s na CPU. Wynik jest poprawny. Zadanie: F2.6N. |
| K-279 | otwarte | `train/scheduler_manager/scheduler_manager.py:14,19–20,38,43` | `auto_register_all` woła nieistniejące `model.layers()` i czyta `layer.optimizer.scheduler`, gdy `optimizer` jest None. `Trainer` nie daje się utworzyć. Zadanie: F2.6aN. |
| K-280 | otwarte | `train/gradient_processor/gradient_processor.py:32–39,136,190–198`, `train/trainer.py:115–124` | `process` zeruje licznik akumulacji, zanim `Trainer` zapyta `step_ready()`. Dla `accumulation_steps` równego 2 lub 3 optymalizator nie wykonuje żadnego kroku. Clipping działa na każdej partii, przed uśrednieniem. Szum i wypis statystyk liczą partie zamiast kroków. Kontrakt: D-064. Zadanie: F2.6aN. |
| K-281 | otwarte | `train/utils/utils.py:27–37` (`accuracy`) | Etykiety one-hot jako `Tensor` zgłaszają `AttributeError` (`argmax`). Dla map (B, C, H, W) wynik jest dzielony przez B, więc idealna predykcja 4 × 4 daje 16 zamiast 1. Zadanie: F2.6aN. |
| K-282 | otwarte | `train/trainer.py:115–124` | Po odrzuceniu kroku przez NaN/inf gradienty nie są zerowane, więc NaN zostaje w nich na stałe. W próbie z 15 partiami, w tym 3 z NaN, wykonało się 0 kroków zamiast 12. Zadanie: F2.7N. |
| K-283 | otwarte | `train/trainer.py:181` (`evaluate`) | `evaluate` zostawia model w trybie `eval`. Po pierwszej walidacji kolejne epoki uczą się bez dropoutu. Dziś zasłania to K-260. Zadanie: F2.7N. |
| K-284 | otwarte | `train/trainer.py:97` | `train` zawsze przekazuje modelowi `return_activations` i `activations_mode`. Własny `Module` z `forward(self, x)` zgłasza `TypeError`. Zadanie: F2.7N. |
| K-285 | otwarte | `train/trainer.py:181–200` | `evaluate` uśrednia straty partii bez wag. Dla 20 próbek w partiach po 8 daje 2,171 zamiast 2,088. Zadanie: F2.7N. |
| K-286 | otwarte | `train/trainer.py:132–133,164–165`, `train/callbacks/` | `Trainer` woła `on_batch_end` i `on_epoch_end` z innymi argumentami, niż przyjmują `EarlyStopping` i `ModelCheckpoint`, które nie mają też `on_batch_end`. `stop_training` nikt nie czyta. Zadanie: F4. |
| K-287 | otwarte | `core/tensor/ops.py:3593` (`_binary_cross_entropy_logits_elements`) | Dla logitów (N, 1) i celów (N,) strata jest po cichu liczona na macierzy (N, N): 0,6475 zamiast 0,5142 dla 3 próbek. `binary_cross_entropy` zamienia taki cel na kolumnę, a PyTorch zgłasza błąd. Zadanie: F2.4N. |
| K-288 | otwarte | `nn/optim/optimizers/adam.py:41,63–64`, `adamw.py:19,36–37` i 15 innych z `self.t += 1` | Licznik kroków jest wspólny dla wszystkich parametrów. Parametr, który pierwszy gradient dostaje później, ma zaniżony krok. Po 2 pominiętych krokach odchyłka od `torch.optim.Adam` wynosi 0,065 przy `lr=0.1`. Zadanie: F2.5N (`Adam`, `AdamW`), F3 gr. 6 (pozostałe). |
| K-289 | otwarte | `train/gradient_processor/gradient_processor.py:148–190` | Kontrola NaN/inf następuje po clippingu. Z polityką "zero" norma inf daje współczynnik 0, więc gradient [inf, 3, 4] z `clip_norm=1` staje się [0, 0, 0] zamiast [0, 0,6, 0,8]. Zadanie: F2.6aN. |
| K-290 | otwarte | `utils/bar/bar.py:56,93–95` | `update` dzieli przez czas od początku epoki. `time.time()` ma na Windows krok ok. 15 ms, więc szybka pierwsza partia zgłasza `ZeroDivisionError` (1999 z 2000 prób). Bez znanej liczby partii średnie epoki są sumami. Zadanie: F2.6aN. |
| K-291 | otwarte | `nn/layers/maxpool2d.py:92–100` | Forward nie woła `initialize`, więc `n_H` i `n_W` są None i `MaxPool2D` zgłasza `TypeError`. Zadanie: F3 gr. 1. |
| K-292 | otwarte | `nn/layers/batchnorm.py:129` | `BatchNorm1D` dla wejścia (N, C) zgłasza błąd osi. `torch.nn.BatchNorm1d` przyjmuje (N, C) i (N, C, L). Zadanie: F3 gr. 2. |
| K-293 | otwarte | `nn/layers/instancenorm.py:15` | Liczba kanałów pochodzi z `input_shape[1]`, czyli z wysokości, zamiast z `input_shape[0]`. Zadanie: F3 gr. 2. |
| K-294 | otwarte | `nn/layers/embedding.py:20–26` | Dla indeksów (N, T) leniwa inicjalizacja czyta `input_shape[1]` i zgłasza `IndexError`. `padding_idx` nie ma wartości domyślnej. Zadanie: F3 gr. 3, razem z K-098. |
| K-295 | otwarte | `nn/layers/class_encoding.py:28` | Wywołanie `expand(batch, -1, -1)` nie pasuje do podpisu `Tensor.expand`, więc `ClassEncoding` zgłasza `TypeError`. Zadanie: F3 gr. 3. |
| K-296 | otwarte | `nn/layers/rnncell.py:44`, `lstmcell.py:45`, `grucell.py:42` | Komórki użyte samodzielnie nie inicjalizują wag w forwardzie i zgłaszają `AttributeError`. Zadanie: F3 gr. 4. |
| K-297 | otwarte | `nn/optim/optimizers/radamw.py` (koniec pliku) | `step` urywa się po policzeniu `v_hat`, więc `RAdamW` nigdy nie zmienia wag. Tak samo było w `pre-rework`. Zadanie: F3 gr. 6. |
| K-298 | otwarte | `nn/regularizers/l2.py:21`, `maxnorm.py:25` | `param ** 2` na `Parameter` zgłasza `TypeError`, bo `Parameter` nie ma operatorów. Potwierdzone dla `L2` i `ElasticNet`, dla `MaxNorm` z lektury. Zadanie: F3 gr. 8. |
| K-299 | otwarte | `nn/layers/conv_nd.py:191` | `Z.transpose(perm)` przekazuje krotkę do metody, która oczekuje osobnych osi (`TypeError`). Widoczne po obejściu K-060 i K-203. Dalej czeka K-162. Zadanie: F3 gr. 1. |

Dodatkowo ruff zgłasza 20× F841 (nieużywane zmienne) — część może ukrywać błędy (np. policzona wartość, której potem nie użyto). Przejrzeć przy testach danego modułu.

---

## 7. Backlog nowych funkcji (z `TODO.txt`)

Realizowane w F8 (chyba że punkt kontrolny przesunie je wcześniej):
`skip_grad` (K-015, możliwe wcześniej) · `ops.expand_dims` (K-013, wcześniej — F1) · zapis/odczyt modelu (F4) ·
metryki w trainerze/bar/callbackach (F4) · FreezeManager w trainerze (F4) · `requires_grad=False` vs pomijanie
w optymalizatorze dla zamrożonych parametrów (F4) · optymalizacja `zero_grad()` · compute hooks · GradientChecker
(K-018) · DropConnect · Inception Score · Crop2D · CNN-LSTM 1/2/3D ·
Bidirectional RNN · zmiana `epsilon` → `eps` (zmiana API!) · łańcuchy Markowa i HMM (forward-backward, Viterbi,
Baum-Welch) · remapowanie etykiet w ML · własne kernele CUDA (D-026) · pochodne 2. rzędu (K-014) ·
kwantyzacja (odmrożenie).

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
| Z-005 | 2026-12-10 | F0.4, Claude Code | Problemy ruff w kodzie biblioteki (175): na razie bez osobnego zadania — 40 znika z `core/engine` w F1.9, F821/F811/invalid-syntax mają K i zadania, F841 może ukrywać błędy (nie poprawiać automatycznie), masowa edycja kolidowałaby z F1.8. Obowiązuje reguła z AGENTS.md §6 (nie zwiększać liczby problemów w zmienianych plikach). W F1.11 rozstrzygnąć, czy po F1.8/F1.9 zrobić zadanie S na B904, B905 i F401 poza `__init__`. | przyjęta ze zmianą (F1.11) → bez osobnego zadania S. Zadanie N usuwa B904, B905 i F401 w plikach, które zmienia (AGENTS.md §6). 16 z 19 B904 jest w plikach z F2.1N, a B905 w 17 miejscach należy do modułów z F3–F7, gdzie `strict=` wymaga decyzji przy testach. Zero zgłoszeń to warunek F9 |
| Z-006 | 2026-12-11 | F1.2, Codex | Włączyć K-062 do F1.8 i sprawdzić zachowanie przy zainstalowanym CuPy bez dostępnego urządzenia CUDA. | przyjęta → F1.8, pkt 7 promptu F1.8-P (K-062), tabela F1 i F1.8-C |
| Z-007 | 2026-12-11 | przegląd F1.2, Claude Code | W F1.3a po naprawie K-003 usunąć `monkeypatch` z `Tensor.__hash__` w `test_checkpoint_reenables_grad_for_recomputation` (`tests/core/backend/test_backend.py`) i zastąpić funkcję tożsamościową nieliniową (np. `v * v * v`), porównując gradient z PyTorchem. Obecny test nie sprawdza odbudowy grafu. Ręczna próba dała poprawny gradient. | przyjęta → pkt 3 promptu F1.3a i tabela F1 w PLAN.md |
| Z-008 | 2026-12-11 | przegląd F1.2, Claude Code | Wpisać K-066 i K-067 do tabeli i promptu F1.8, a K-068 do F1.3 i F1.3N. Strażnika K-004 rozszerzyć w F1.8 o `SEED` i `SAFE_FACTOR`. | przyjęta → K-068 w promptach F1.3 i F1.3N, K-066, K-067 i strażnik K-004 w pkt 6, 9, 10 promptu F1.8-P; tabela F1 |
| Z-009 | 2026-12-11 | F1.3a, Codex | Uwzględnić K-069 i K-070 w F1.3 i F1.3N. Ustalić kontrakt typu maski porównania i sprawdzić zachowanie precyzji float64 w `elementwise_op` przy wyłączonym AMP. | przyjęta ze zmianą → K-070 naprawione w przeglądzie F1.3a, przed F1.3 (D-030); K-069 w promptach F1.3 i F1.3N, typ maski: D-031 |
| Z-010 | 2026-12-11 | F1.3, Codex | W F1.3N zaplanować osobne kroki dla przejścia grafu z akumulacją i dla hooków, weryfikując `checkpoint` oraz `Parameter.to_compute()` po zmianie `clone` (K-077), ponieważ dziś oba korzystają z odłączonej kopii. | przyjęta → wykonane w F1.3N: osobne commity dla przejścia grafu (`b3d7872`), hooków (`0ed3399`) i kopii (`792a0dd`) |
| Z-011 | 2026-12-11 | F1.3N, Claude Code | Rejestr op-ów w F1.4 zaprojektować tak, żeby te same przypadki dało się uruchomić na GPU (marker `gpu`, do F1.8 osobny proces z `device: gpu`). Backward trzech podstawowych op-ów nie działa na CuPy (K-086), a testy na CPU tego nie pokażą. | przyjęta → prompt F1.4 (PLAN.md §6): rejestr i testy także z markerem `gpu` |
| Z-012 | 2026-12-11 | F1.3N, Claude Code | Po F1.7N, a przed F1.8, dodać jedno zadanie N w `ops.py` na powtarzany kod: hooki aktywacji (K-084), `_accumulate_grad` oraz `_prev` i `_backward` tylko wtedy, gdy potrzebny jest gradient (K-093). To ta sama zmiana w ponad 50 miejscach, a wspólny pomocnik skróci każdy op o kilkanaście linii. Gotowe testy op-ów zabezpieczą zmianę. Jeśli właściciel ją przyjmie, K-084 i K-093 wypadają z F1.4N–F1.7N. | przyjęta → nowe zadanie F1.7a (tabela F1 i prompt w PLAN.md); K-084 i K-093 → F1.7a |
| Z-013 | 2026-12-11 | F1.4, Codex | Ustalić w F1.4N stałą konwencję gradientu `clip` dokładnie na granicach, gdzie pochodna nie istnieje. PyTorch 2.15 wybiera zero, a LunarLearn przekazuje pełny gradient (K-108). | przyjęta → F1.4N, gradient 0 na obu granicach (D-034) |
| Z-014 | 2026-12-11 | F1.4N, Codex | Zweryfikować granice `clip` ręczną wyrocznią z D-034 w osobnym zadaniu T, aby test konwencji LunarLearn był niezależny od wersji PyTorcha. | przyjęta → F1.7e, pkt 4 (PLAN.md) |
| Z-015 | 2026-12-11 | F1.4N-C, Claude Code | `erf` i `erfc` na CPU liczą `np.vectorize(math.erf)`, ok. 9× wolniej niż `tanh` (0,05 s na 262 tys. elementów). Dokładny GELU płaci to przy każdym forwardzie. Po rozstrzygnięciu Q-5 rozważyć opcjonalne `scipy.special.erf` z obecną implementacją jako fallbackiem. | odrzucona (F1.11) — `ops.erf` służy tylko `gelu(approximate=False)`, którego nic w pakiecie nie używa, a domyślny GELU liczy `tanh`. Na 1 mln elementów `erf` zajmuje 0,23 s, a wersja SciPy 0,06 s. Druga ścieżka obliczeń wymagałaby osobnych testów |
| Z-016 | 2026-12-12 | F1.5, Codex | Rozłożyć F1.5N na redukcje i normy, kształty oraz indeksowanie. W pierwszej części zacząć od K-086 i K-115, które blokują także operacje złożone. W części kształtów wpisać K-136 wprost do promptu, bo jego testy zatrzymują się dziś wcześniej na K-122. | nieaktualna (poprawki w F1.5N) |
| Z-017 | 2026-12-12 | F1.5N, Codex | Zaplanować osobne T→N dla K-137 i K-138. Sprawdzić nieskończoności w `logsumexp` oraz ustalić semantykę powtórzonych zapisów w `scatter` przed porównaniem gradientów CPU↔GPU. | przyjęta i wykonana w F1.7e i F1.7eN razem z K-142. Semantyka `scatter` zgodna z D-047. |
| Z-018 | 2026-12-12 | F1.5N-C, Claude Code | Dopisać K-141 do promptu F1.7a. Obecny prompt zakazuje zmian matematyki i zakłada jeden wzorzec dla wszystkich op-ów, a op-y złożone potrzebują wywołania hooków tylko na wyniku końcowym. Przy okazji usunąć xfaile K-084 i K-141 z testu hooków w `test_ops_b.py`. | przyjęta → prompty F1.7a i F1.7a-C oraz tabela F1 (PLAN.md) |
| Z-019 | 2026-12-12 | F1.5N-C, Claude Code | Do promptów F1.6 i F1.7 dodać test backwardu z wejściem w układzie Fortran i test hooków aktywacji, na wzór grupy B (§5). K-139 nie wykrył żaden test, bo wszystkie dane rejestru mają układ C. | przyjęta → prompty F1.6 i F1.7 (PLAN.md); K-084 i K-141 wyłączone z F1.6N i F1.7N |
| Z-020 | 2026-12-12 | F1.6, Codex | Uzgodnić opis F1.8 z zakresem F1.6N. K-055 ma już 132 markery GPU, więc naprawę zacząć od niego w F1.6N. Wprost uwzględnić też K-154, który zasłania K-153. Zostawić K-084 i K-141 na F1.7a. | przyjęta → naprawy w F1.6N; z F1.8 usunięto K-055 (PLAN.md) |
| Z-021 | 2026-12-12 | F1.6, Codex | Zaplanować T→N dla K-159 i K-160. Wymusić partie po jednej próbce i porównać obie ścieżki z tą samą wyrocznią dla 1D–3D, także dla float32. | wdrożona w F1.7c i F1.7cN |
| Z-022 | 2026-12-12 | F1.6N, Codex | Zaplanować T→N dla K-163. Ustalić zakres `solve` dla wsadów i sprawdzić macierzowe oraz wektorowe prawe strony, w tym współdzielone między macierzami. F1.6N-C: dołączyć K-164, bo `trace` ma ten sam problem z zakresem wejść. | przyjęta → F1.6a i F1.6aN (tabela F1 i prompty w PLAN.md); zakres `solve` i `trace` jak w PyTorchu |
| Z-023 | 2026-12-12 | F1.6N-C, Claude Code | W zadaniu T ustawić `batch = 2` dla wszystkich wymiarów w `_patches` (`tests/core/ops_registry.py:718`) i dodać po jednym przypadku transponowanej konwolucji z `output_padding` dla 1D–3D. Dziś zła kolejność próbek w kolumnach 1D i 3D przechodzi wszystkie testy. Zrobić przed Z-021 albo razem z nią, bo K-159 to ten sam rodzaj błędu. | przyjęta → F1.6a, pkt 1 i 2 promptu (PLAN.md); Z-021 pozostaje osobno |
| Z-024 | 2026-12-12 | F1.6N-C, Claude Code | Zaplanować małe T→N dla K-165, K-166 i K-167 (argumenty i dokumentacja operacji okienkowych), np. razem z Z-021. | przyjęta → F1.6a i F1.6aN, bez Z-021 |
| Z-025 | 2026-12-12 | F1.6aN-C, Claude Code | Zaplanować małe T→N dla K-168–K-172 w op-ach (walidacja okna w `im2col`, `groups` jako liczba NumPy, typy całkowite w `trace` i `solve`, docstring), np. razem z Z-021. K-171 wymaga odpowiedzi na Q-10. Część K-169 dotyczącą warstw zostawić na F3. Nie blokuje F1.7. | przyjęta → F1.6b i F1.6bN (tabela F1 i prompty w PLAN.md), bez Z-021; K-171 według D-041 |
| Z-026 | 2026-12-12 | F1.7N, Codex | Zaplanować T→N dla K-185: wartość i gradient sigmoidu float32 w obszarze liczb subnormalnych. F1.7N-C: K-184 już naprawione, dołączyć K-192 (zakres etykiet w `nll_loss`). Nie blokuje F1.7a. | wdrożona w F1.7b i F1.7bN |
| Z-027 | 2026-12-12 | F1.7a, Codex | Dopisać K-193 do F1.10. Sprawdzić wywołanie hooka i gradient po rzutowaniu wejścia przez AMP w operacji prostej i złożonej. | przyjęta → F1.10 i F1.10-C (tabela F1 i prompty w PLAN.md) |
| Z-028 | 2026-12-12 | planowanie F1.7c, Claude Code | Uprościć ścieżkę awaryjną z K-194: reagować tylko na brak pamięci (`MemoryError` i `OutOfMemoryError` z CuPy) i zmniejszać partię o połowę aż do jednej próbki zamiast szacować ją z wolnej pamięci. Zrobić po F1.7cN, np. w F1.8, które i tak zmienia dostęp do backendu w tym pliku. Nie blokuje innych zadań. | wdrożona w sesji 3 → kroki 9 i 10 planu F1.8, D-053 |
| Z-029 | 2026-12-12 | F1.7a-C, Claude Code | Dołączyć do F1.7b i F1.7bN drobne poprawki w tych samych plikach. F1.7b: test `Parameter` w `triplet`, `bbox_iou` i `iou_loss` (K-196) oraz usunięcie pustych słowników `_HOOK_XFAIL` i obsługującego je kodu z `test_ops_b.py`, `test_ops_c.py` i `test_ops_d.py`. F1.7bN: K-196, K-197 i zbędne `and backend.is_grad_enabled()` w `_svd_impl` (`ops.py:2275`), bo sprawdza to konstruktor `Tensor`. | wdrożona w F1.7b i F1.7bN, przegląd F1.7bN-C opcjonalny |
| Z-030 | 2026-12-12 | F1.7a-C, Claude Code | Zaplanować osobne T→N dla K-195. Test: `weakref` wyników pośrednich sprawdzany w trakcie forwardu `checkpoint`. Naprawa zmienia sposób szukania wejść zewnętrznych, więc trzeba powtórzyć próby domknięć, zagnieżdżeń i parametrów inicjalizowanych leniwie. Zrobić najpóźniej przed treningiem dużych modeli. Nie blokuje F1.7b ani F1.8. | wdrożona w F1.7d i F1.7dN |
| Z-031 | 2026-12-12 | strona T0, Claude Code | Zmienić F9 w PLAN.md: strona powstaje równolegle według `docs/website/README.md` (D-048), a F9 obejmuje podłączenie ostatnich danych i publikację. Dodać zadania S eksportujące sloty po F2.8, F3 gr. 11, F4, F5, F7 i F8 oraz miejsce na skrypty (propozycja: `examples/website/`). `operations.registry` i `checkpointing.memory` można przygotować już teraz. | przyjęta → tor W (W1–W9) i F9 w PLAN.md §4, prompt w §6; skrypty w `examples/website/` |
| Z-032 | 2026-12-12 | strona T0, Claude Code | Dopisać nowe K do zadań: K-204 do F2.5, K-203 do F3 gr. 1, K-205 do F3 gr. 10. W F2.5 sprawdzić też `SGDMomentum`: kod liczy `v = beta*v + (1-beta)*grad`, a `torch.optim.SGD` domyślnie `v = beta*v + grad`, więc bezpośrednie porównanie z wyrocznią nie przejdzie. | przyjęta → K-204 w F2.5 i prompcie F1.11, K-203 w F3 gr. 1, K-205 w F3 gr. 10; wyrocznia dla `SGDMomentum`: `torch.optim.SGD` z `lr * (1 - beta)` |
| Z-033 | 2026-12-12 | F1.8-E, Codex | Po zamknięciu K-004 zaktualizować w osobnej sesji opis przełączania CPU/GPU na stronie edukacyjnej. Wpisy w `docs/website/README.md:114` i `docs/website/pages/autograd.md:945` zakładają, że K-004 pozostaje otwarte. | wdrożona → `docs/website/README.md` i `docs/website/pages/autograd.md`; przykłady podstrony sprawdzone na `e8eaf85` |
| Z-034 | 2026-12-12 | F1.8-E, Codex | W F2.2 uwzględnić K-201 i K-202. Sprawdzić inicjalizację jąder konwolucji na GPU oraz kształt i ortogonalność wierszy lub kolumn dla obu orientacji macierzy prostokątnej. | przyjęta → F2.2 i prompt F1.11 (PLAN.md) |
| Z-035 | 2026-12-12 | F1.8-C, Claude Code | Przed sesją 2 uzupełnić krok 7 planu F1.8 (K-207): operacje losowe na danych z GPU stosują czekający seed CuPy przed losowaniem, także przy backendzie CPU. Test `gpu`: dwa razy `set_seed(42)` i `dropout` na tensorze GPU przy backendzie CPU dają tę samą maskę. Rozszerza D-028. | wdrożona w sesji 2 → D-051, D10 i krok 7 planu F1.8 |
| Z-036 | 2026-12-12 | F1.8-C, Claude Code | Dołączyć K-208–K-211 do F1.8 jako jeden mały commit, najlepiej na początku sesji 2. Dotyczą plików z sesji 1. Plan musi wymienić nowy test z K-208. | wdrożona w sesji 2 → krok 5a planu F1.8 (razem z K-212) |
| Z-037 | 2026-12-13 | F1.8-C, Claude Code | Dołączyć K-213–K-217 do F1.8 jako jeden mały commit na początku sesji 3. Dotyczą plików z sesji 2. | wdrożona w sesji 3 → krok 8a planu F1.8 |
| Z-038 | 2026-12-13 | F1.8-C, Claude Code | Dołączyć K-218, K-219 i usunięcie pustego nagłówka z `backend.py` do F1.8 jako jeden mały commit na początku sesji 4. Dotyczą plików z sesji 3. | wdrożona w sesji 4 → krok 12a planu F1.8 |
| Z-039 | 2026-12-13 | F1.8-C, Claude Code | W F1.11 przydzielić K-220 (skalary NumPy i listy spoza zakresu typu) i K-221 (`ops.slice` z tablicą hosta i indeksem na GPU), a K-222 (`AdaFactor`) dopisać do F3 gr. 6. Nie blokują F1.8. | przyjęta → K-220 i K-221 w prompcie F1.11, K-222 w F3 gr. 6 (PLAN.md) |
| Z-040 | 2026-12-13 | F1.8-E, Codex | W F1.9 w pkt 1–2 usunąć wraz z plikami odpowiednie wyłączenia w `tests/test_backend_guard.py`, a w pkt 3 po usunięciu `train/scripts/` zaktualizować `_PACKAGES` w `tests/test_imports.py`. Oba testy wymagają istnienia wymienionych ścieżek lub pakietów. | przyjęta → wykonana w F1.9, pkt 1–3 |
| Z-041 | 2026-12-13 | F1.8-E, Codex | W F1.9 pkt 7 przy zmianie nazwy z K-053 dodać `tests/tokenizer/__init__.py`. Bez niego `tests/tokenizer/test_utils.py` i `tests/core/tensor/test_utils.py` będą zbierane jako ten sam moduł `test_utils`, jak w kolizjach z kroków 13–14 F1.8. | przyjęta → wykonana w F1.9, pkt 7 |
| Z-042 | 2026-12-13 | F1.8-C, Claude Code | Przydzielić nowe K: K-223 do F2.6, przed treningiem na GPU w F2.8, K-226 do F3 gr. 7, a K-224, K-225 i K-227–K-229 do F5. W F2.6 sprawdzić `DataLoader` także z markerem `gpu`, z `normalize=True` i `to_tensor=False`. Nie blokują scalenia F1.8. | przyjęta → K-223 w F2.6 i prompcie F1.11, K-226 w F3 gr. 7, K-224 w F5. K-225 i K-227–K-229 w F6 zamiast F5, bo tam plan ma `data/synthetic` |
| Z-043 | 2026-12-13 | F1.8-C, Claude Code | Rozszerzyć strażnika `tests/test_backend_guard.py` o pośrednie odczyty przy imporcie: `MASK = ops.ones((3, 3))`, `DEV = get_device()` oraz `if is_gpu(): ...` po imporcie samej funkcji. Dziś takich miejsc w pakiecie nie ma, a krok 16 planu ich nie wymagał. Można to zrobić w zadaniu T. | przyjęta → wykonana w F1.9, pkt 8 |
| Z-044 | 2026-12-13 | F1.9, Codex | Doprecyzować warunek w pkt 1 F1.9. Uznanie jawnego wyboru straty z autogradem i ponawiania z D-053 pozwoli wznowić usuwanie starego silnika bez dodawania selektora fuzji ani estymatora. | przyjęta → D-056, prompt F1.9, pkt 1 (PLAN.md) |
| Z-045 | 2026-12-13 | F1.9, Codex | Przypisać K-230 do zadania o stratach i uzgodnić docstring `CrossEntropy` z kontraktem logitów i indeksów klas opisanym w D-044. | przyjęta → K-230 w F2.4 (tabela w §4) i prompcie F1.11 (PLAN.md) |
| Z-046 | 2026-12-13 | rozstrzygnięcie Q-11, Claude Code | Dopisać K-231 (`Focal` nie daje się utworzyć, docstring niezgodny z `ops.focal`) do F3 gr. 5, razem z testami tej straty. Nie blokuje F1.9. | przyjęta → F3 gr. 5 (PLAN.md) |
| Z-047 | 2026-12-13 | F1.9, Codex | Zaplanować K-232 w grupie transformerów F3 i K-233 w F7 przed testami treningu GPT-2 i ResNetu. Oba błędy są widoczne już przy konstruowaniu modeli. | przyjęta → K-232 w F3 gr. 10, K-233 w F7 (PLAN.md) |
| Z-048 | 2026-12-13 | F1.10, Codex | W F1.11 przypisać K-245 do F2.7. W teście `Trainer` z AMP sprawdzić, że po akumulacji odskalowanie poprzedza clipping i krok, a inf/nan obniża skalę i pomija aktualizację wag. | przyjęta → F2.7 (tabela F2 z uwagą) i prompt F1.11 |
| Z-049 | 2026-12-13 | F1.10-C, Claude Code | Dodać przed F1.11 parę F1.10a (T) i F1.10aN (N) na K-246–K-251 oraz lukę w testach logiki „dokładnie raz”. F2.7 testuje `Trainer` z AMP, więc skalowanie musi być wcześniej poprawne. K-252 i K-253 przypisać w F1.11. | przyjęta → F1.10a, F1.10aN i F1.10aN-C (tabela F1 i prompty w PLAN.md), K-252 i K-253 w prompcie F1.11. Q-12 rozstrzyga D-058 |
| Z-050 | 2026-12-13 | F1.10aN, Codex | W F3 gr. 7 dodać test stanu AMP po przerwaniu `LRFinder` (K-254), a w F7 sprawdzić niezależność kar gradientowych GAN od skali (K-255). | przyjęta → F3 gr. 7 i F7 |
| Z-051 | 2026-12-13 | F1.10aN-C, Claude Code | W F1.11 dodać małe zadanie T na pięć niewykrywanych zmian w `amp/` z „Przeglądu F1.10aN-C” oraz osobną poprawkę docstringów K-259 (typ N). Wywołania `update_scale()` w pakiecie sprawdzić w F2.7 (`Trainer`), F3 gr. 7 (`LRFinder`), F7 (`GAN`) i w testach `LogisticRegression`. Przypisać K-256 do F7, a K-257 i K-258 do F2.7. | przyjęta → F1.10b (tabela F1 i prompt w PLAN.md), F2.7, F3 gr. 7, F5, F7 i prompt F1.11 |
