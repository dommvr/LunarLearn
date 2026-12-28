# Strona LunarLearn: koncepcja i plan

Opis strony edukacyjnej i portfolio projektu LunarLearn. Na jego podstawie powstaje najpierw design,
potem sama strona. Tu nie ma kodu strony ani grafik.

| Plik | Zawartość |
|---|---|
| `README.md` | koncepcja, mapa strony, zasady wspólne, rejestr danych, sesje |
| `design-notes.md` | uwagi do wyglądu: co usunąć z makiet, czego unikać, czym strona ma się wyróżniać |
| `page-template.md` | szablon specyfikacji podstrony |
| `pages/<slug>.md` | specyfikacja jednej podstrony. Wzorzec: `pages/autograd.md`. Strona główna: `pages/home.md` |

Źródłem prawdy o stanie modułów pozostaje `docs/STATUS.md`. Kolumna „Stan” w §2 odpowiada mu na dzień 2026-12-25.

---

## 1. Koncepcja

**Cel:** na każdej podstronie czytelnik widzi mechanizm, zmienia parametr, obserwuje skutek i trafia
do pliku w repo, który to robi.

| Odbiorca | Co wie i czego chce | Ścieżka |
|---|---|---|
| **Główny:** osoba ucząca się | Zna Pythona i podstawy NumPy, używa gotowych bibliotek. Chce wiedzieć, co dzieje się w środku. | Home → Autograd → Neural network → Optimizers → wybrana architektura → Training → Testing |
| **Drugi:** rekruter lub inżynier | Ma 2–3 minuty na ocenę jakości i zakresu projektu. | Home (działająca wizualizacja) → Testing → Benchmarks → repo |

**Ustalenia właściciela** (1–3 z 2026-12-12, 4–6 z 2026-12-25):

1. Strona powstaje równolegle z biblioteką.
2. Wersja 1 obejmuje cały docelowy projekt, także funkcje, których nie ma jeszcze w kodzie (np. kernele CUDA).
   Ma być kompletna i czekać wyłącznie na prawdziwe dane.
3. Są dwie wersje językowe. Angielska jest główna, polska dostępna z przełącznika.
4. Strona pokazuje, jak od podstaw działa biblioteka deep learningu. Nie opowiada, jak powstawała ta biblioteka: bez błędów
   znalezionych po drodze, porównań „przed i po”, planów i kamieni milowych.
5. Strona nie wyświetla ID commitów.
6. Treść ma pierwszeństwo przed efektem, a jakość przed ilością. Zbędne napisy usuwamy (`design-notes.md`).

### Jak strona może być gotowa przed biblioteką

- **Treść i wizualizacje „liczone w przeglądarce” nie zależą od stanu biblioteki.** Można je zbudować od razu.
  Wartości kontrolne z LunarLearn potwierdzają później, że przeglądarka liczy to samo.
- **Wyniki z LunarLearn trafiają do nazwanych slotów** (§5). Podłączenie wyniku to podmiana pliku danych.
- **Pusty slot ma własny wygląd** i mówi, na co czeka. Nie pokazuje przykładowych liczb ani krzywych.
- **Podstrona o funkcji, której nie ma w bibliotece, mówi to w pierwszym akapicie** (§3.2). Nie ma do tego plakietek.

---

## 2. Mapa strony

**P** to kolejność budowy wewnątrz wersji 1: 1 = wizytówka i wzorce, 2 = główna ścieżka, 3 = uzupełnienie.
**Źródło:** B = liczone w przeglądarce, L = wygenerowane z LunarLearn, S = schemat.
**Prefiks** zaczyna identyfikatory wizualizacji, np. `AG-1`.
**Stan** jest informacją tylko dla nas, nie elementem strony: `verified`, `partly` (część modułów bez testów), `not verified`
(kod istnieje, ale nie ma testów) albo `planned`. W ostatniej kolumnie „—” oznacza, że podstrona nie czeka na dane z LunarLearn.

### Start

| P | Slug | Prefiks | Główna wizualizacja i interakcja | Źródło | Stan | Na co czekają dane |
|---|---|---|---|---|---|---|
| 1 | `/` (Home) | HO | Mała sieć (2–4–1, `tanh`) uczy się na żywo odróżniać dwa okręgi punktów. Pauza i krok pokazują fazy forward, strata, backward i aktualizacja. | B, L | — | W2, W3, W5, W9 |
| 3 | `getting-started` | GS | Instalacja i pierwszy gradient w trzech krokach | S | verified (CPU) | F9 |

### Foundations / Podstawy

| P | Slug | Prefiks | Główna wizualizacja i interakcja | Źródło | Stan | Na co czekają dane |
|---|---|---|---|---|---|---|
| 1 | `autograd` ★ | AG | Graf obliczeń: forward, potem backward krok po kroku. Suwaki wejść. | B | verified | — |
| 2 | `tensor` | TE | Kształty, rozgłaszanie i promocja typów. Wybór kształtów i dtype obu argumentów. | B | verified | — |
| 2 | `operations` | OP | Przeglądarka 116 operacji: wzór, kształty, reguła gradientu i jej kod. Filtr grup i wyszukiwarka. | B, L | verified | W1 |
| 2 | `numerical-stability` | NS | Sigmoid, softmax i logsumexp w wersji naiwnej i stabilnej. Suwak argumentu i wybór float16/32/64. | B | verified | — |
| 3 | `checkpointing` | CP | Tensory trzymane w pamięci w kolejnych chwilach. Długość segmentu zmienia pamięć i liczbę obliczeń. | B, L | verified | W1 |
| 3 | `second-order` | SO | Gradient gradientu i krzywizna powierzchni 2D | B | planned | F8 (K-014) |

### Neural networks / Sieci neuronowe

| P | Slug | Prefiks | Główna wizualizacja i interakcja | Źródło | Stan | Na co czekają dane |
|---|---|---|---|---|---|---|
| 1 | `neural-network` | NN | MLP na spirali i XOR. Liczba warstw, neuronów i aktywacja zmieniają granicę decyzji. | B, L | verified | W2 |
| 1 | `optimizers` | OT | Tor SGD, momentum i Adama na powierzchni straty. Suwaki lr, β₁, β₂ zmieniają tor i krzywą loss. | B, L | verified | W2, W3 |
| 2 | `activations-init` | AI | Rozkład aktywacji w kolejnych warstwach dla He, Xavier i LeCun. Wybór głębokości i aktywacji. | B | verified | — |
| 2 | `losses` | LO | Strata i jej gradient w funkcji predykcji. Progi Hubera i focal. | B | verified poza `YOLOLoss` | — |
| 2 | `schedulers` | SC | 22 harmonogramy lr na jednym wykresie. Wybór, rozgrzewka, liczba kroków. | B | verified | — |
| 2 | `normalization` | NO | Które osie tensora uśrednia Batch, Layer, Group, Instance i RMS norm. Tryb train i eval. | B | verified | — |
| 2 | `regularization` | RE | Dropout, L1/L2, DropPath, weight i spectral norm. Siła regularyzacji a wagi. | B | verified | — |
| 2 | `training` | TR | Droga jednego batcha: DataLoader → model → strata → backward → optymalizator → callback | S, L | verified | W4 |
| 3 | `data` | DA | Augmentacje i generatory syntetyczne. Suwaki parametrów, stały seed. | B, L | partly | F6, W6 |

### Architectures / Architektury

| P | Slug | Prefiks | Główna wizualizacja i interakcja | Źródło | Stan | Na co czekają dane |
|---|---|---|---|---|---|---|
| 1 | `cnn` | CN | Okno przesuwa się po obrazie. Stride, padding i dylatacja. Ten sam krok jako kolumna `im2col`. | B, L | verified | W3 |
| 1 | `tokenizer` | TK | BPE scala pary w tekście użytkownika. Unigram szuka najlepszego podziału (Viterbi). | B | verified | — |
| 1 | `attention` | AT | Macierz uwagi dla zdania. Maska, liczba głowic, skalowanie przez √d. | B, L | verified | W3 |
| 2 | `transformer` | TF | Blok krok po kroku. Kodowanie pozycji: sinusoidalne, rotary, ALiBi. Próbki małego GPT na poziomie znaków i modelu z tokenami BPE na TinyStories: co zmienia skala danych, tokenizacja i rozmiar modelu. | B, L | verified | W3, W8 |
| 2 | `rnn` | RN | Sieć rozwinięta w czasie, bramki LSTM i GRU, zanik gradientu z długością sekwencji | B | verified | — |
| 3 | `residual-inception` | RI | Przepływ gradientu przez głęboką sieć ze skrótami i bez | B, L | verified | W3 |
| 3 | `generative` | GE | Dyfuzja i GAN na punktach 2D. Suwak kroku odszumiania. | B, L | not verified | F7, W7 |
| 3 | `detection-segmentation` | DE | IoU i NMS na ramkach, które można przeciągać. Próg nakładania. | B, L | not verified | F7, W7 |
| 3 | `finetuning` | FT | LoRA: ranga a liczba wag i jakość przybliżenia macierzy | B, L | not verified | F7, W7 |
| 3 | `model-zoo` | MZ | Schematy rodzin modeli i liczba parametrów wobec publikacji | S, L | not verified | F7, W7 |

### Classical ML / Klasyczne ML

| P | Slug | Prefiks | Główna wizualizacja i interakcja | Źródło | Stan | Na co czekają dane |
|---|---|---|---|---|---|---|
| 2 | `ml-linear` | ML | Regresja liniowa, ridge, lasso, logistyczna i SVM. Suwak kary, margines. | B, L | verified | W5 |
| 2 | `ml-trees` | MT | Kolejne podziały drzewa, las i boosting. Głębokość i liczba drzew. | B, L | verified | W5 |
| 2 | `ml-clustering` | MC | k-means i GMM krok po kroku. Liczba grup i położenie startowe środków. | B, L | verified | W5 |
| 3 | `ml-pca` | MP | Obracana oś i wariancja rzutu, potem rozwiązanie PCA i LDA | B, L | verified | W5 |
| 3 | `ml-neighbors-bayes` | MN | Granice decyzji k-NN i naiwnego Bayesa. Suwak k. | B, L | verified | W5 |
| 3 | `ml-recommender` | MR | Macierz ocen jako iloczyn dwóch mniejszych. Liczba czynników. | B, L | verified | W5 |
| 3 | `ml-hmm` | MH | Forward-backward i Viterbi na kracie stanów | B | planned | F8 |

### Performance / Wydajność

| P | Slug | Prefiks | Główna wizualizacja i interakcja | Źródło | Stan | Na co czekają dane |
|---|---|---|---|---|---|---|
| 2 | `cpu-gpu` | CG | Gdzie leżą dane przed `use_gpu()` i po nim, kiedy są kopiowane | S, L | verified | W2 |
| 2 | `cuda-kernels` | CU | Osobne kernele CuPy → `cupy.fuse` → własny kernel. Rozmiar danych a czas. | S, L | planned (D-026) | F8, W8 |
| 2 | `benchmarks` | BE | Dokładność i czas wobec PyTorcha na CPU i GPU. Wybór modelu i urządzenia. | L | planned | W4, W9 |
| 3 | `mixed-precision` | MX | Zakres float16, przepełnienie i skalowanie straty. Suwak skali. | B, L | verified | W4 |
| 3 | `quantization` | QU | Siatka wartości 8 i 4 bitów, błąd zaokrąglenia | B, L | planned (D-009) | F8, W8 |

### Project / O projekcie

| P | Slug | Prefiks | Główna wizualizacja i interakcja | Źródło | Stan | Na co czekają dane |
|---|---|---|---|---|---|---|
| 1 | `testing` | TS | Czytelnik psuje regułę gradientu (np. gubi minus w dzieleniu) i widzi, które sprawdzenie to wykryje: różnice skończone, PyTorch czy kształt | B, L | verified | W9 |
| 3 | `architecture` | AR | Mapa modułów i dozwolone kierunki importów | S | verified | F9 |
| 3 | `glossary` | — | Słownik pojęć EN/PL z odnośnikami do podstron | — | — | — |
| 3 | `about` | — | Cel projektu, autor, linki | — | — | F9 |

**Później, poza wersją 1:** uruchamianie samej biblioteki w przeglądarce (Pyodide), konta i zapis postępu, komentarze.

---

## 3. Zasady treści

### 3.1. Języki

- Angielska wersja leży pod `/<slug>`, polska pod `/pl/<slug>`. Slugi, kotwice i ID wizualizacji są wspólne.
- Przełącznik języka zostaje na tej samej podstronie i zachowuje stan wizualizacji.
- Opis w `docs/website/` jest po polsku. Teksty na stronę stoją w specyfikacji obok siebie, blok EN i blok PL,
  i zmieniają się w tym samym commicie. Tekst polski nie musi być dosłownym tłumaczeniem, ale podaje te same fakty.
- Kod, komentarze w kodzie, nazwy operacji i wyniki programu są po angielsku w obu wersjach.
- Termin angielski bez przyjętego odpowiednika zostaje po angielsku. Przy pierwszym użyciu w PL wyjaśniamy go jednym zdaniem.
- W wizualizacjach i kodzie separatorem dziesiętnym jest kropka, w polskiej prozie przecinek.

| EN | PL |
|---|---|
| gradient, backward pass, forward pass | gradient, backward (przejście wstecz), forward (przejście w przód) |
| leaf tensor | liść grafu |
| computation graph | graf obliczeń |
| broadcasting | broadcasting (rozgłaszanie) |
| finite differences | różnice skończone |
| loss | strata |
| learning rate | learning rate (krok uczenia) |

### 3.2. Uczciwość danych

1. Specyfikacja podaje źródło każdej wizualizacji: **liczone w przeglądarce**, **wygenerowane z LunarLearn** albo **schemat**.
   Wybieramy prawdziwe obliczenia na małym problemie. Strona nie podpisuje źródła rutynowo. Robi to w dwóch przypadkach:
   przy pomiarze z LunarLearn podaje urządzenie, a przy rysunku, który wygląda jak wynik, a nim nie jest, pisze „schemat”.
2. Nie wymyślamy wyników, pomiarów ani API. Dotyczy to również makiet z etapu designu.
3. Brak zapisujemy jako `[BRAK: co | skąd to wziąć | zadanie z PLAN.md]`. Gdy PLAN.md nie ma takiego zadania,
   trzecia część brzmi „brak zadania”.
4. Wizualizacja liczona w przeglądarce nie jest wynikiem LunarLearn. Specyfikacja podaje wartości kontrolne
   policzone biblioteką, a test strony porównuje z nimi obliczenia przeglądarki.
5. Strona nie ma plakietek stanu biblioteki. Zweryfikowany moduł nie potrzebuje komentarza. W pozostałych przypadkach
   pierwszy akapit podstrony mówi to jednym zdaniem:

| Stan modułu w STATUS.md §3 | Co widzi czytelnik EN / PL |
|---|---|
| zweryfikowany (L2 lub wyżej) | nic |
| kod istnieje, poziom L0 lub L1 | „The results of this module have not been compared with a reference yet.” / „Wyników tego modułu nie porównano jeszcze z biblioteką odniesienia.” |
| kodu nie ma albo moduł jest zamrożony | „LunarLearn does not have this feature. The page shows how it works in general.” / „LunarLearn nie ma tej funkcji. Podstrona pokazuje, jak działa ona ogólnie.” |

6. Przykłady kodu mają w specyfikacji stan: „uruchomiony” z wynikiem albo „niezweryfikowany”. Niezweryfikowany
   przykład nie ma podanego wyniku, a tekst nie mówi, że funkcja działa. Strona nie wyświetla tego stanu.
7. Pomiar czasu podaje na stronie sprzęt, typ danych i rozmiar. Wstępne pomiary kerneli z PLAN.md §4 (F8) dotyczą
   uproszczonego kodu CuPy, a nie biblioteki, więc nie trafiają na stronę jako wyniki LunarLearn.
8. ID commitów nie trafiają ani na stronę, ani do specyfikacji. Specyfikacja podaje datę sprawdzenia. Commit zapisuje tylko
   plik slotu (§5, pole `source.commit`), żeby dało się odtworzyć dane.

### 3.3. Styl tekstu

- Najpierw pytanie lub problem, potem mechanizm, na końcu wzór. Wzór zawsze z przykładem liczbowym.
- Jeden akapit to jedna myśl. Bez zwrotów typu „to proste” i bez reklamy biblioteki.
- Odwołanie do repo podaje plik i symbol, np. `lunarlearn/core/tensor/tensor.py`, `Tensor.backward`.
  Numerów linii nie podajemy, bo się przesuwają.
- Piszemy o tym, jak mechanizm działa dzisiaj. Typowy błąd (np. brak `zero_grad()`) jest dobrą treścią, gdy czytelnik może go
  popełnić we własnym kodzie. Historia błędów tej biblioteki treścią nie jest.
- Każda informacja ma jedno miejsce na ekranie. Opis kroku nie powtarza podpisu z rysunku, a tekst nie powtarza opisu kroku.
- Nazwy ustawień i przycisków są w tekście takie same jak na kontrolkach w tym samym języku.

---

## 4. Zasady wspólne wizualizacji

### 4.1. Układ i sterowanie

**Nagłówek strony** zawiera logo LunarLearn, sześć grup z §2, logo GitHuba jako odnośnik do repo i przełącznik języka. Logo
GitHuba nie ma napisu ani strzałki, a jego nazwa dostępna to „GitHub repository” / „Repozytorium na GitHubie”.
Nad tytułem podstrony i nad nagłówkami sekcji nie ma ścieżki nawigacji, plakietek ani numerów. Spis sekcji też jest bez numerów.
Podstrona kończy się zdaniem z odnośnikami do następnych podstron, bez kafli.

**Wizualizacja** ma stałe części: tytuł z pytaniem, na które odpowiada, obszar rysunku, kontrolki, opis bieżącego kroku
i jeden odnośnik do kodu. Identyfikator (np. `AG-1`) zostaje w specyfikacji. Opis kroku znika z ekranu tam, gdzie powtarzałby to,
co już pokazuje rysunek. Specyfikacja mówi to wprost, a czytnik ekranu dostaje opis zawsze.

- **Pasek animacji:** odtwarzaj lub pauza, krok wstecz, krok w przód, początek, tempo 0,5× / 1× / 2×.
  Ikony „krok wstecz” i „początek” wyraźnie się różnią.
  Przy 1× krok trwa ok. 1,2 s. Nic nie uruchamia się samo, z wyjątkiem wizualizacji na Home.
- **Stan jest jeden.** Krok wstecz odtwarza poprzedni stan dokładnie, bo każdy krok wynika z parametrów i numeru kroku.
- **Zmiana parametru** przelicza całość natychmiast. Specyfikacja mówi, czy numer kroku zostaje, czy wraca na początek.
- **Reset** przywraca wartości domyślne z tabeli kontrolek.
- **Adres URL** przechowuje parametry i numer kroku. Skopiowany link odtwarza ten sam widok.
- **Losowość** ma jawny seed. Ten sam seed daje ten sam obraz.

### 4.2. Stany

| Stan | Zachowanie |
|---|---|
| Domyślny | Pokazuje krok 0 i zdanie, co kliknąć. Bez animacji strona też ma sens. |
| Pusty slot | Układ, osie, jednostki i legenda bez wartości. Napis: „Waiting for data: …” / „Czeka na dane: …” |
| Wartość nieskończona lub NaN | Pokazana jako `inf` lub `nan` z wyjaśnieniem. Nie jest ukrywana ani przycinana. |
| Brak JavaScript | Statyczny obraz ostatniego kroku i tabela z wartościami domyślnymi |

### 4.3. Wersja mobilna

- Poniżej 768 px jedna kolumna: rysunek, opis kroku, pasek animacji, kontrolki.
- Elementy dotykowe mają co najmniej 44 × 44 px. Żadna informacja nie wymaga najechania kursorem.
- Przewija się tylko strona, nie rysunek. Wyjątek (np. długa macierz) specyfikacja opisuje wprost.
- Pasek animacji pozostaje widoczny razem z rysunkiem.

### 4.4. Dostępność

Cel: WCAG 2.2, poziom AA.

- Całość działa z klawiatury w kolejności czytania. Na fokusie paska animacji: spacja = odtwarzaj lub pauza,
  strzałki = krok, Home = początek.
- Opis kroku jest tekstem w obszarze `aria-live="polite"`. Przy odtwarzaniu ciągłym czytnik dostaje tylko ostatni krok.
- Pod rysunkiem jest rozwijana tabela z tymi samymi danymi.
- Znaczenia nie niesie sam kolor. Zawsze towarzyszy mu podpis, kształt lub wzór.
- Przy `prefers-reduced-motion` kroki zmieniają się bez ruchu, a odtwarzanie automatyczne jest wyłączone.

### 4.5. Co zostaje dla designu

Design decyduje o kolorach, typografii, stylu linii, ikonach, odstępach i charakterze ruchu. Specyfikacja wiąże
w sprawie zawartości, kolejności, zachowania, zakresów, stanów i dostępności, a `design-notes.md` mówi, co z makiet usunąć
i jakich rozwiązań unikać. Makieta nie dodaje napisów, których nie ma w specyfikacji. Makiety używają wyłącznie wartości
kontrolnych ze specyfikacji albo widoku pustego slotu.

---

## 5. Dane z LunarLearn: sloty

Slot to miejsce na jeden zestaw danych, nazwane `<slug>.<nazwa>`. Strona czyta jeden plik JSON na slot.

```json
{
  "slot": "optimizers.mnist-loss",
  "schema_version": 1,
  "status": "missing",
  "waiting_for": {"en": "...", "pl": "...", "plan_task": "..."},
  "source": {"commit": null, "script": null, "date": null, "device": null, "dtype": null, "seed": null},
  "data": null
}
```

- `status` ma wartość `missing` albo `ready`. Slot `ready` ma wypełnione wszystkie pola `source`.
- `source` służy do odtworzenia danych. Strona pokazuje z niego najwyżej urządzenie i typ danych, nigdy commita.
- Format pola `data` opisuje specyfikacja podstrony: nazwy, kształty i jednostki.
- Dane powstają skryptem z repo, uruchomionym na commicie zapisanym w `source`. Ręcznie wpisanych wyników nie ma.
- Zmiana formatu podnosi `schema_version` i aktualizuje specyfikację w tym samym commicie.

### Rejestr slotów

Stan na dziś: wszystkie sloty mają status `missing`. Dane eksportują zadania W1–W9 z PLAN.md §4.
Ostatnia kolumna podaje zadanie, po którym dane można policzyć.

| Slot | Co | Skąd to wziąć | Zadanie z PLAN.md |
|---|---|---|---|
| `home.milestones` | wyniki M1–M4 z urządzeniem, precyzją i commitem; format w `pages/home.md` §9 | przykłady w `examples/`, STATUS.md §1 | W2 (M1), W3 (M2, M3), W5 (M4) |
| `operations.registry` | nazwa, grupa, kształty i reguła gradientu każdej operacji | eksport z `tests/core/ops_registry.py` i docstringów | W1, możliwe dziś |
| `testing.counts` | liczba testów według obszaru | wynik `pytest` przy wydaniu | F9 |
| `checkpointing.memory` | szczyt pamięci dla długości segmentów | pomiar na łańcuchu mnożeń, jak przy K-195 | W1, możliwe dziś |
| `neural-network.mnist-history` | strata i dokładność w epokach | `examples/01_mlp_mnist.py` | F2.8 |
| `optimizers.reference-paths` | tory optymalizatorów na powierzchni 2D | klasy z `nn/optim/optimizers/` | F2.5, F3.20–F3.22 |
| `optimizers.mnist-loss` | krzywe straty MLP dla kilku lr, ten sam seed | `Trainer` z przykładu M1 | F2.8 |
| `training.history` | zapis `History` z callbackami i metrykami | `Trainer` | F4 |
| `data.samples` | przykłady po augmentacji | `data/augmentation/` | F6 |
| `cnn.cifar10-history` | strata i dokładność małej CNN | `examples/02_cnn_cifar10.py` | F3.6 (M2) |
| `cnn.feature-maps` | filtry i mapy cech wytrenowanej CNN | ten sam model | F3.6 (M2) |
| `attention.trained-maps` | wagi uwagi wytrenowanego modelu | `examples/03_char_gpt.py` | F3.13 (M3) |
| `transformer.samples` | tekst generowany na kolejnych etapach treningu | `examples/03_char_gpt.py` | F3.13 (M3) |
| `transformer.story-samples` | historie z `generate` (top-p) dla kilku promptów, strata walidacji, liczba parametrów, słownik i czas treningu z urządzeniem | `examples/04_tiny_stories.py` (TinyStories, BPE) | F8 (D-227) |
| `residual-inception.gradient-norms` | norma gradientu według głębokości | ResBlocki i ich wersje bez skrótu | F3.17, F3.18 |
| `generative.ddpm-steps` | punkty 2D w krokach odszumiania | DDPM na danych 2D | F7 |
| `generative.gan-steps` | próbki generatora w trakcie treningu | GAN na mieszaninie gaussów | F7 |
| `detection-segmentation.reference` | wyniki IoU i NMS oraz maski U-Net | `train/models/detection/`, `segmentation/` | F7 |
| `finetuning.lora-history` | strata i liczba wag dla kilku rang | LoRA | F7 |
| `model-zoo.parameters` | liczba parametrów modeli | testy L1 modeli | F7 |
| `ml.reference` | wyniki estymatorów wobec scikit-learn | testy `ml/` | F5 (M4) |
| `cpu-gpu.timings` | czas epoki M1 na CPU i GPU | `examples/01_mlp_mnist.py` | F2.8 |
| `mixed-precision.scale-history` | skala straty i pominięte kroki | loss scaler w trenerze | F1.10, F4 |
| `cuda-kernels.timings` | czas forward i backward według rozmiaru | skrypt porównujący kernele z `examples/` | F8 |
| `quantization.error` | błąd i rozmiar modelu dla 8 i 4 bitów | `quantization/` po odmrożeniu | F8 |
| `benchmarks.table` | dokładność i czas wobec PyTorcha | benchmark CPU/GPU | F4, F9 |

---

## 6. Sesje i ich status

Trzy tory idą równolegle: treść (T), design (D) i budowa (B). Tor danych (L) rusza, gdy zadania biblioteki się kończą.

| Sesja | Zakres | Wymaga | Status |
|---|---|---|---|
| T0 | README, szablon, `autograd` | — | zrobiona 2026-12-12 |
| T1 | Home, `neural-network`, `optimizers` | T0 | Home zrobiona 2026-12-17. `neural-network`, `optimizers` do zrobienia |
| T2 | `tokenizer`, `attention`, `transformer` | T0 | do zrobienia |
| T3 | `cnn`, `rnn`, `residual-inception`, `testing` | T0 | do zrobienia |
| T4 | `tensor`, `operations`, `numerical-stability`, `checkpointing` | T0 | do zrobienia |
| T5 | `activations-init`, `losses`, `normalization`, `regularization`, `schedulers`, `training` | T1 | do zrobienia |
| T6 | siedem podstron `ml-*` | T0 | do zrobienia |
| T7 | `cpu-gpu`, `cuda-kernels`, `mixed-precision`, `benchmarks`, `second-order`, `quantization` | T0 | do zrobienia |
| T8 | `generative`, `detection-segmentation`, `finetuning`, `data`, `model-zoo` | T3 | do zrobienia |
| T9 | `getting-started`, `architecture`, `glossary`, `about`, przegląd spójności całości | T1–T8 | do zrobienia |
| D1 | system wizualny, wspólne części wizualizacji, makiety Home, `autograd`, `optimizers` | T1 | w toku. Pierwsze makiety `autograd` mają uwagi właściciela z 2026-12-25 (`design-notes.md`), czekają na poprawkę |
| D2… | makiety kolejnych grup | D1 i dana sesja T | do zrobienia |
| B1 | wybór technologii i repo, szkielet, języki, pasek animacji, sloty, `autograd` | D1 | do zrobienia |
| B2… | budowa kolejnych grup | B1 i dana sesja D | do zrobienia |
| L… | podłączanie slotów po zadaniach W1–W9 z PLAN.md | B1 i dane zadanie W | do zrobienia |

Sesja T, której zakres okaże się za duży, kończy na pełnej podstronie, a resztę przenosi do nowego wiersza.

**Stan specyfikacji podstrony:** `szkic` → `treść gotowa` → `design gotowy` → `zbudowana` → `dane kompletne`.

| Podstrona | Stan |
|---|---|
| `autograd` | treść gotowa |
| `/` (Home, `home.md`) | treść gotowa |
| pozostałe | brak specyfikacji |

### Prompt dla sesji T

```text
Sesja {T…} strony LunarLearn. Przeczytaj docs/website/README.md, docs/website/design-notes.md,
docs/website/page-template.md i wzorzec docs/website/pages/autograd.md, potem docs/STATUS.md (§1, §3, §6) dla modułów z zakresu.
Napisz specyfikacje: {slugi}. Zmieniaj tylko pliki w docs/website/.
- Zbadaj kod modułów. Przykłady uruchamiaj na kopii biblioteki z ostatniego commita poza repo.
- Pisz, jak mechanizm działa. Bez historii prac, naprawionych błędów, planów i ID commitów.
- Nie wymyślaj wyników ani API. Braki: [BRAK: co | skąd | zadanie z PLAN.md].
- Uzupełnij w README: mapę (§2), rejestr slotów (§5) i status sesji (§6).
- Nie uruchamiaj pytest ani ruff. Zacommituj wyłącznie docs/website/.
- Błędy znalezione w bibliotece i zmiany w STATUS.md tylko zaproponuj w odpowiedzi.
```

### Praca równoległa

W tym samym katalogu pracują inni agenci. Sesje strony zmieniają tylko `docs/website/`, nie przełączają gałęzi,
nie cofają i nie stashują cudzych zmian. Commit ogranicza ścieżka: `git commit -m "…" -- docs/website`.

---

## 7. Decyzje odłożone

| Decyzja | Kiedy | Rekomendacja |
|---|---|---|
| Technologia strony i miejsce jej kodu | B1 | Osobne repo. PLAN.md (F9) opisuje stronę jako osobny projekt, a jej zależności nie mają związku z biblioteką. |
| Gdzie leżą skrypty eksportujące sloty | rozstrzygnięte 2026-12-12 (Z-031) | W repo biblioteki: skrypty w `examples/website/`, wyniki w `examples/website/data/`. Zadania W1–W9 w PLAN.md. |
| Publikacja przed kompletem danych | po B2 | Możliwa w każdej chwili, bo puste sloty i pierwszy akapit podstrony mówią prawdę o stanie. |
| Publiczne linki do plików w repo | F9 | [BRAK: stałe adresy plików na GitHubie \| decyzja, czy linki prowadzą do gałęzi `main`, czy do tagu wydania \| F9] |
