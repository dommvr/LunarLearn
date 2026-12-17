# LunarLearn: a deep learning library you can read / LunarLearn: biblioteka deep learningu, którą można przeczytać

| | |
|---|---|
| Slug · prefiks | `/` (plik `home.md`; PL: `/pl/`) · `HO` |
| Stan specyfikacji | treść gotowa |
| Plakietka biblioteki | brak plakietki strony. Każda karta w `HO-3` ma plakietkę swojej podstrony. Moduły użyte w `HO-1` i `C1` są Verified. |
| Moduły i poziom | `nn/layers/dense.py` — L5 (`Dense`) · `nn/loss/` — L2 (`BinaryCrossEntropyWithLogits`) · `nn/optim/optimizers/` — L4 (`SGD`) · `nn/container.py` — L2 (`Sequential`) · `core/tensor/` — L4 |
| Commit bazowy | `2e16201`. Na nim uruchomiono `C1` i policzono wartości kontrolne `HO-1` (kopia biblioteki poza repo, CPU, Python 3.12, NumPy 2.5.5). |
| Przed · po | — · `autograd` (główna ścieżka), `testing` (szybka ocena) |

## 1. Cel

**Po lekturze czytelnik umie:**

- nazwać cztery fazy jednego kroku uczenia: forward, strata, backward, aktualizacja wag,
- odczytać z `HO-1`, która faza zmienia wagi, a która tylko je czyta,
- wskazać w `C1` wiersz, który odpowiada każdej fazie,
- wybrać pierwszą podstronę: `autograd` na głównej ścieżce albo `testing` przy szybkiej ocenie projektu,
- odróżnić na stronie wynik sprawdzony od planowanego (plakietki, puste sloty).

**Wymagana wiedza:** Python. Pojęcia deep learningu tłumaczą kolejne podstrony.

**Najważniejsza myśl:** cała biblioteka służy jednej pętli: forward, strata, backward, aktualizacja. Każda podstrona otwiera jeden jej element.

## 2. Układ podstrony

| Kolejność | Sekcja | Wizualizacja | Kod |
|---|---|---|---|
| S0 | Nagłówek: czym jest LunarLearn | `HO-1` (start automatyczny) | |
| S1 | Jeden krok uczenia, cztery fazy | `HO-1` (ten sam rysunek) | `C1` |
| S2 | Dokąd dalej | `HO-3` | |
| S3 | Co biblioteka potrafi dziś | `HO-2` | |
| S4 | Skąd wiadomo, że działa | | |
| S5 | Czym LunarLearn nie jest | | |
| S6 | Stopka | | |

Pierwszy ekran zawiera tytuł, dwa zdania wstępu S0, przyciski i `HO-1`, która już się uczy. Na szerokim ekranie `HO-1`
stoi obok tekstu S0 i S1 i pozostaje widoczna przy przewijaniu S1. Na telefonie stoi pod wstępem S0, przed S1.

Przyciski w S0: główny „Start with autograd” / „Zacznij od autogradu” prowadzi do `autograd`. Drugi rząd to szybka ocena
projektu (odbiorca drugi z README §1): „How it is tested” / „Jak jest testowana” → `testing`, „Benchmarks” / „Pomiary” →
`benchmarks`, „GitHub”.

`C1` jest domyślnie zwinięty pod S1 z podpisem „The same loop in LunarLearn” / „Ta sama pętla w LunarLearn”.
`HO-3` pokazuje domyślnie główną ścieżkę, a resztę podstron po rozwinięciu.

## 3. Treść

### S0. LunarLearn / LunarLearn

**EN**

A deep learning library written from scratch in Python, on NumPy for the CPU and CuPy for the GPU, with an API in the
style of PyTorch. This site opens it up. Every page shows one mechanism, lets you change it and points to the file
that does the work.

The network on this page is learning right now, in your browser. Pause it and go step by step.

**PL**

Biblioteka deep learningu napisana od zera w Pythonie, na NumPy dla CPU i CuPy dla GPU, z API w stylu PyTorcha. Ta strona
pokazuje ją od środka. Każda podstrona pokazuje jeden mechanizm, pozwala go zmieniać i wskazuje plik, który wykonuje pracę.

Sieć na tej stronie uczy się w tej chwili, w Twojej przeglądarce. Zatrzymaj ją i przejdź krok po kroku.

### S1. One training step, four phases / Jeden krok uczenia, cztery fazy

**EN**

The network has 2 inputs, 4 hidden neurons with `tanh` and 1 output. It sees 16 points: 8 on an inner circle and 8 on an
outer one. It has to tell them apart, and no straight line can do that.

Every training step has four phases:

1. **Forward.** Each point goes through the network and comes out as a probability that it lies inside.
2. **Loss.** One number says how wrong the network is on all 16 points together. At the start it is 0.7363, a bit worse
   than answering 50% for every point, which gives ln 2 ≈ 0.6931.
3. **Backward.** For every weight, `loss.backward()` computes how the loss would change if that weight moved a little.
   This number is the gradient. **Autograd** shows where it comes from.
4. **Update.** Every weight takes a small step against its gradient. With learning rate 0.5 the loss drops to 0.7260
   after the first step.

Only the last phase changes the weights. The first three only read them. After 164 steps all 16 points are on the right
side. After 300 steps the loss is 0.1188.

The same loop written with LunarLearn is below. The browser starts from its own simple random weights, so the printed
numbers are different. The phases are the same.

**PL**

Sieć ma 2 wejścia, 4 neurony ukryte z `tanh` i 1 wyjście. Widzi 16 punktów: 8 na wewnętrznym okręgu i 8 na zewnętrznym.
Ma je rozróżnić, a żadna prosta tego nie zrobi.

Każdy krok uczenia ma cztery fazy:

1. **Forward.** Każdy punkt przechodzi przez sieć i wychodzi jako prawdopodobieństwo, że leży w środku.
2. **Strata.** Jedna liczba mówi, jak bardzo sieć myli się na wszystkich 16 punktach razem. Na początku wynosi 0,7363,
   czyli trochę gorzej niż odpowiedź 50% dla każdego punktu, która daje ln 2 ≈ 0,6931.
3. **Backward.** Dla każdej wagi `loss.backward()` liczy, jak zmieniłaby się strata, gdyby ta waga przesunęła się odrobinę.
   Ta liczba to gradient. Skąd się bierze, pokazuje **Autograd**.
4. **Aktualizacja.** Każda waga robi mały krok przeciwnie do swojego gradientu. Przy kroku uczenia 0,5 strata po pierwszym
   kroku spada do 0,7260.

Wagi zmienia tylko ostatnia faza. Trzy pierwsze tylko je czytają. Po 164 krokach wszystkie 16 punktów leży po właściwej
stronie. Po 300 krokach strata wynosi 0,1188.

Poniżej ta sama pętla napisana w LunarLearn. Przeglądarka startuje z własnych, prostych wag losowych, więc wypisane liczby
są inne. Fazy są te same.

### S2. Where to go next / Dokąd dalej

**EN**

The main path follows the loop above. **Autograd** explains the backward phase. **Neural network** builds the model from
layers. **Optimizers** replaces the plain update with momentum and Adam. Then pick an architecture: CNN, tokenizer and
attention, or transformer. **Training** puts the loop into a reusable trainer, and **Testing** shows how every piece is
checked.

Each card has a badge. *Verified* means the code is compared with a reference in tests. *Not verified yet* means the code
exists but nobody has checked its results. *Planned* means the code is not written yet. The page says the same at the top.

**PL**

Główna ścieżka idzie za pętlą z góry strony. **Autograd** wyjaśnia fazę backward. **Neural network** składa model z warstw.
**Optimizers** zastępuje prostą aktualizację momentum i Adamem. Potem wybierz architekturę: CNN, tokenizer i attention albo
transformer. **Training** zamyka pętlę w trenerze wielokrotnego użytku, a **Testing** pokazuje, jak sprawdzany jest każdy element.

Każda karta ma plakietkę. *Zweryfikowane* oznacza, że testy porównują kod z wyrocznią. *Jeszcze niezweryfikowane* oznacza,
że kod istnieje, ale nikt nie sprawdził jego wyników. *Planowane* oznacza, że kodu jeszcze nie ma. Podstrona mówi to samo
na początku.

### S3. What the library can do today / Co biblioteka potrafi dziś

**EN**

The project measures progress with milestones: a model has to reach a stated result on real data. Each card shows the
goal. Once the result is exported from LunarLearn, the card shows it together with the device, the precision and the
commit. A card without data says what it is waiting for.

**PL**

Projekt mierzy postęp kamieniami milowymi: model musi osiągnąć ustalony wynik na prawdziwych danych. Każda karta pokazuje cel.
Gdy wynik zostanie wyeksportowany z LunarLearn, karta pokazuje go razem z urządzeniem, precyzją i commitem. Karta bez danych
mówi, na co czeka.

### S4. How do we know it works? / Skąd wiadomo, że działa?

**EN**

A wrong gradient does not crash. The model just learns worse, and it is hard to tell why. So every result in the library
is compared with something that does not share its code:

- finite differences in float64 for gradients,
- PyTorch on the CPU for operations, layers, losses and optimizers,
- scikit-learn for classical machine learning,
- hand calculations and formulas from papers where there is no reference library.

Code that has not been checked carries the badge *Not verified yet*, here and in the project status. The bugs found this
way are content too. **Testing** shows them with the values before and after the fix.

**PL**

Zły gradient nie kończy się błędem programu. Model po prostu uczy się gorzej i trudno powiedzieć dlaczego. Dlatego każdy wynik
biblioteki porównujemy z czymś, co nie korzysta z tego samego kodu:

- różnicami skończonymi w float64 dla gradientów,
- PyTorchem na CPU dla operacji, warstw, strat i optymalizatorów,
- scikit-learn dla klasycznego uczenia maszynowego,
- obliczeniami ręcznymi i wzorami z publikacji, gdy nie ma biblioteki odniesienia.

Kod, którego nikt nie sprawdził, ma plakietkę *Jeszcze niezweryfikowane*, tutaj i w opisie stanu projektu. Znalezione w ten
sposób błędy też są treścią. **Testing** pokazuje je z wartościami przed naprawą i po niej.

**Liczba testów (wspólna dla EN i PL).** Pod listą wiersz ze slotu `testing.counts`: „{n} tests, {passed} passed on
`{commit}`” / „{n} testów, {passed} zaliczonych na `{commit}`”. Gdy slot jest pusty: widok pustego slotu „Waiting for data:
test counts from the release run” / „Czeka na dane: liczba testów z przebiegu przy wydaniu” (README §4.2).

### S5. What LunarLearn is not / Czym LunarLearn nie jest

**EN**

- **Not a replacement for PyTorch.** Correct results and readable code come first. Speed comes after them.
- **Not finished.** Pages marked *Planned* describe features that are not in the code yet, such as custom CUDA kernels.
  They say so at the top and show no results.
- **No gradients of gradients yet.** The backward rules work on plain arrays. **Second-order** describes the plan.

**PL**

- **Nie zastępuje PyTorcha.** Najpierw poprawne wyniki i czytelny kod, dopiero potem szybkość.
- **Nie jest skończona.** Podstrony z plakietką *Planowane* opisują funkcje, których jeszcze nie ma w kodzie, np. własne
  kernele CUDA. Mówią to na początku i nie pokazują wyników.
- **Nie ma jeszcze gradientów gradientów.** Reguły backward działają na zwykłych tablicach. Plan opisuje **Second-order**.

### S6. Footer / Stopka

**EN / PL** (elementy wspólne)

- Odnośniki: About / O projekcie · Glossary / Słownik · Architecture / Architektura · GitHub.
- Przełącznik języka EN / PL (README §3.1).
- Wiersz „Library state on this site: LunarLearn `{commit}`” / „Stan biblioteki na tej stronie: LunarLearn `{commit}`”.
  `{commit}` to commit, z którego budowa strony wzięła plakietki i sloty.

## 4. Wzory

Pokazujemy je w rozwijanym bloku „The formula” / „Wzór” w S1.

### W1. Sieć z `HO-1` (S1)

$$h = \tanh(W_1 x + b_1), \qquad z = W_2 h + b_2, \qquad p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

`x` to punkt (2 liczby), `W_1` ma kształt `(H, 2)`, `W_2` kształt `(1, H)`, `H` to liczba neuronów ukrytych, `p` to
prawdopodobieństwo klasy „inside”. Przykład dla punktu `(0.5, 0)` w kroku 0 (wagi z §6): `h = [0.1264, 0.0274, 0.4369, 0.1124]`,
`z = -0.0332`, `p = 0.4917`.

### W2. Strata: binarna entropia krzyżowa (S1)

$$L = \frac{1}{N}\sum_{i=1}^{N} \Big[\max(z_i, 0) - y_i z_i + \log\big(1 + e^{-|z_i|}\big)\Big]$$

To ta sama wartość co `-y log p - (1-y) log(1-p)`, zapisana tak, żeby nie przepełnić `exp` dla dużych `|z|`. `N = 16`.
Gdy sieć odpowiada `p = 0.5` dla każdego punktu, `L = ln 2 ≈ 0.6931`. W kroku 0 `L = 0.7363`.

### W3. Gradient wyjścia i aktualizacja (S1)

$$\frac{\partial L}{\partial z_i} = \frac{\sigma(z_i) - y_i}{N}, \qquad w \leftarrow w - \eta\,\frac{\partial L}{\partial w}$$

Resztę gradientów daje reguła łańcuchowa (podstrona `autograd`), z `tanh'(a) = 1 - tanh(a)^2`. Przykład: w kroku 0 bias
drugiego neuronu ma gradient `-0.0774`. Przy `η = 0.5` zmienia się z `0` na `0.0387`.

## 5. Przykłady kodu

### C1. Ta sama pętla w LunarLearn

Stan: uruchomiony na `2e16201` (CPU, domyślny config float32, Python 3.12), dwa razy z tym samym wynikiem. Komentarze
`forward`, `backward` i `update` są na stronie podświetlane razem z fazą w `HO-1`.

```python
import numpy as np

from lunarlearn.core import Tensor, set_seed
from lunarlearn.nn import Sequential
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.loss import BinaryCrossEntropyWithLogits
from lunarlearn.nn.optim.optimizers import SGD

set_seed(0)

# 8 points on an inner circle (class 1) and 8 on an outer circle (class 0)
angles = np.arange(8) * np.pi / 4
inner = 0.5 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
outer = 1.25 * np.stack([np.cos(angles + np.pi / 8), np.sin(angles + np.pi / 8)], axis=1)
X = Tensor(np.concatenate([inner, outer]))
y = Tensor(np.array([1.0] * 8 + [0.0] * 8).reshape(-1, 1))

model = Sequential(Dense(4, activation="tanh"), Dense(1))
loss_fn = BinaryCrossEntropyWithLogits()
optimizer = SGD(learning_rate=0.5)

for step in range(301):
    logits = model(X)                      # forward
    loss = loss_fn(logits, y)
    if step % 100 == 0:
        accuracy = ((logits.data > 0) == (y.data > 0.5)).mean()
        print(f"step {step:3d}  loss {loss.item():.4f}  accuracy {accuracy:.2f}")
    if step == 300:
        break
    optimizer.zero_grad(model.parameters())
    loss.backward()                        # backward
    optimizer.step(model.parameters())     # update
```

```text
step   0  loss 0.7121  accuracy 0.50
step 100  loss 0.4447  accuracy 1.00
step 200  loss 0.1833  accuracy 1.00
step 300  loss 0.0995  accuracy 1.00
```

Wyniki różnią się od `HO-1`, bo `Dense` inicjalizuje wagi własnym rozkładem (`w_init="auto"`, dla `tanh` Xavier) i własnym
generatorem, a przeglądarka używa reguły z §6. Ta różnica jest opisana pod kodem: „Different starting weights than the
animation, same four phases.” / „Inne wagi startowe niż w animacji, te same cztery fazy.”

## 6. Wizualizacje

Wspólne sterowanie, stany, mobile i dostępność: README §4. Liczby pokazujemy z maksymalnie 4 cyframi po kropce, bez
końcowych zer. `-0` zapisujemy jako `0`.

### HO-1. Sieć, która uczy się na żywo

- **Pytanie:** What happens inside one training step? / Co dzieje się w jednym kroku uczenia?
- **Źródło danych:** liczone w przeglądarce w float64. Etykieta: „Computed in your browser. Checked against LunarLearn
  `2e16201`.” / „Liczone w przeglądarce. Sprawdzone z LunarLearn `2e16201`.” Algorytm: pełny batch 16 punktów, sieć z W1,
  strata W2, gradienty z reguły łańcuchowej (W3), aktualizacja `SGD` bez momentum. Ta sama sieć w LunarLearn to
  `Sequential(Dense(H, activation="tanh"), Dense(1))`, `BinaryCrossEntropyWithLogits` i `SGD(learning_rate=η)` w float64.

**Dane.** Dwa zbiory, oba po 16 punktów, bez losowania:

| Zbiór | Klasa 1 („inside” / „w środku”) | Klasa 0 („outside” / „na zewnątrz”) |
|---|---|---|
| Ring / Pierścień | `0.5 · (cos θ, sin θ)`, `θ = k·45°`, `k = 0…7` | `1.25 · (cos θ, sin θ)`, `θ = 22.5° + k·45°` |
| XOR | wokół `(0.75, 0.75)` i `(-0.75, -0.75)` | wokół `(-0.75, 0.75)` i `(0.75, -0.75)` |

W XOR każdy środek ma 4 punkty przesunięte o `(±0.25, 0)` i `(0, ±0.25)`. Kolejność punktów: Ring najpierw klasa 1 według `k`,
potem klasa 0. XOR według środków w kolejności z tabeli, w każdym `(+0.25, 0)`, `(-0.25, 0)`, `(0, +0.25)`, `(0, -0.25)`.
Dla XOR podpisy klas to „same sign” / „ten sam znak” i „different sign” / „różne znaki”.

**Wagi startowe.** Generator `mulberry32(seed)` w wersji JavaScript poniżej. Kolejne liczby `u` dają wagi `2u - 1`, czyli
rozkład jednostajny na `[-1, 1)`: najpierw `W_1` wierszami (neuron 1: waga `x₁`, waga `x₂`; neuron 2: …), potem `W_2`.
Biasy startują od 0. Skrypt kontrolny ma wersję Pythona z maską `0xFFFFFFFF`, a obie dają te same liczby.

```js
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
```

Dla `seed = 1` pierwsze trzy liczby to `0.6270739405881613`, `0.002735721180215478`, `0.5274470399599522`. Wagi startowe
dla `seed = 1` i `H = 4` (pełna precyzja w skrypcie kontrolnym):

| Neuron | `W_1[:, x₁]` | `W_1[:, x₂]` | `W_2` |
|---|---|---|---|
| 1 | 0.2541 | -0.9945 | -0.1484 |
| 2 | 0.0549 | 0.9621 | 0.9896 |
| 3 | 0.9368 | -0.4378 | -0.0895 |
| 4 | 0.2257 | 0.4415 | -0.0224 |

Ta reguła nie jest inicjalizacją LunarLearn. Strona jej używa, bo przeglądarka musi odtworzyć wagi co do bitu. Podpis pod
kontrolką ziarna mówi to wprost: „Simple uniform start, not LunarLearn's initializer.” / „Prosty start jednostajny, nie
inicjalizacja LunarLearn.”

**Co widać.** Trzy części, zawsze razem:

- **Płaszczyzna** (największa): obszar `[-1.75, 1.75]²`, 16 punktów, tło w kolorze `p` na siatce 64 × 64, linia `p = 0.5`
  podpisana „boundary” / „granica”. Klasy różnią się kształtem znacznika (koło i krzyżyk) i kolorem. Punkt po złej stronie
  granicy ma dodatkową obwódkę i podpis w tabeli danych. Punkt wybrany do śledzenia jest powiększony.
- **Sieć:** 2 wejścia, `H` neuronów ukrytych, 1 wyjście. Grubość krawędzi to `|w|`. Znak to styl linii: ciągła dla dodatniej,
  przerywana dla ujemnej, oraz kolor. W fazie backward krawędzie pokazują `|∂L/∂w|` w tej samej konwencji, z podpisem
  „showing gradients” / „widać gradienty”. W pauzie węzły pokazują wartości dla wybranego punktu: `x`, `h`, `p`.
- **Pasek wyniku:** numer kroku, strata, dokładność jako ułamek „16/16” oraz mały wykres straty od kroku 0 do bieżącego.
  Oś pozioma od 0 do 1000 kroków, oś pionowa od 0 do `max(0.8, największa strata do tej pory)`.

Nad częściami stoi linia faz: Forward · Loss / Strata · Backward · Update / Aktualizacja, z zaznaczoną bieżącą fazą.

**Kroki animacji.** Stan to `(ustawienia, t, faza)`, gdzie `t` to numer kroku uczenia, 0–1000. Przy odtwarzaniu każdy
kadr wykonuje całe kroki: 30 kroków na sekundę przy 1×, 15 przy 0,5×, 60 przy 2×, bez pokazywania faz. Przycisk krok w przód
w pauzie przechodzi o jedną fazę. Krok wstecz cofa o fazę i liczy stan od kroku 0 (1000 kroków to ok. 10⁶ działań).
Odtwarzanie zatrzymuje się w kroku 1000. Poniżej tabela dla ustawień domyślnych, `t = 0`, punkt śledzony `(0.5, 0)`.

| Krok | Co się zmienia | Opis kroku EN | Opis kroku PL |
|---|---|---|---|
| start | Losowe wagi, granica w złym miejscu, strata 0.7363, 8/16 | Random weights, so the boundary is a guess. Press Pause to go step by step. | Wagi są losowe, więc granica to zgadywanie. Naciśnij pauzę, żeby iść krok po kroku. |
| Forward | Punkty po kolei rozbłyskują, węzły pokazują `h` i `p` | Forward: every point goes through the network. Point (0.5, 0) gets p = 0.4917 of being inside. | Forward: każdy punkt przechodzi przez sieć. Punkt (0.5, 0) dostaje p = 0.4917, że jest w środku. |
| Loss / Strata | Pojawia się liczba straty | Loss: averaged over 16 points it is 0.7363. Answering 0.5 everywhere would give 0.6931. | Strata: średnio dla 16 punktów wynosi 0.7363. Odpowiedź 0.5 wszędzie dałaby 0.6931. |
| Backward | Krawędzie przechodzą na gradienty, od wyjścia do wejść | Backward: every weight gets a gradient. The largest is the bias of neuron 2: -0.0774. | Backward: każda waga dostaje gradient. Największy ma bias neuronu 2: -0.0774. |
| Update / Aktualizacja | Krawędzie wracają do wag, granica się przesuwa, punkt na wykresie straty | Update: each weight moves by -0.5 × its gradient. The loss falls from 0.7363 to 0.726. | Aktualizacja: każda waga przesuwa się o -0.5 × swój gradient. Strata spada z 0.7363 do 0.726. |

Dalsze kroki mają te same cztery fazy, a opisy powstają z szablonów i bieżących liczb. Szablon backward podaje wagę
o największym `|∂L/∂w|`. Opis na „start” po pierwszym uruchomieniu brzmi: „Step {t}. Press Pause to go step by step.” /
„Krok {t}. Naciśnij pauzę, żeby iść krok po kroku.”

**Kontrolki**

| Kontrolka EN / PL | Typ | Zakres, krok | Domyślnie |
|---|---|---|---|
| Data / Dane | wybór | Ring / Pierścień, XOR | Ring |
| Hidden neurons / Neurony ukryte | suwak z polem liczbowym | od 1 do 8, co 1 | 4 |
| Learning rate / Krok uczenia | suwak z listą wartości | 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5 | 0.5 |
| Seed / Ziarno | pole liczbowe i przycisk „New start” / „Nowy start” (ziarno + 1) | od 1 do 999 | 1 |
| Tracked point / Śledzony punkt | kliknięcie punktu na płaszczyźnie albo wybór z listy | 16 punktów | pierwszy punkt klasy 1 |

**Reakcja na zmiany.**

- Zmiana danych, liczby neuronów albo ziarna losuje wagi od nowa i wraca do kroku 0. Odtwarzanie, jeśli trwało, trwa dalej.
- Zmiana kroku uczenia zostawia `t` i przelicza historię od kroku 0 z nową wartością. Wykres straty rysuje się od nowa.
- Zmiana śledzonego punktu zmienia tylko wartości w węzłach i opis fazy forward.
- Reset przywraca wartości z tabeli kontrolek i krok 0, bez startu odtwarzania.

**Start automatyczny.** Tu jest jedyny wyjątek od README §4.1. `HO-1` rusza sama, gdy co najmniej połowa rysunku jest
widoczna, i staje, gdy znika z ekranu albo karta przeglądarki jest ukryta. Pierwsze naciśnięcie dowolnej kontrolki wyłącza
start automatyczny do przeładowania strony. Przy `prefers-reduced-motion` sieć nie rusza sama i pokazuje krok 0 z opisem
„Press Play to train the network.” / „Naciśnij odtwarzanie, żeby uczyć sieć.”

**Wartości kontrolne.** Policzone LunarLearn na `2e16201` w float64 (CPU) i niezależnie w JavaScript według algorytmu
powyżej. Największa różnica strat w 6 ustawieniach i 300 krokach wyniosła `3.3e-16`, a dokładności były identyczne.
Tolerancja testu strony: `1e-9` dla strat, wag i gradientów, równość dla dokładności.

| Dane | `H` | `η` | Strata w krokach 0 · 1 · 100 · 200 · 300 · 500 · 1000 | Pierwszy krok z 16/16 | 16/16 w kroku 1000 |
|---|---|---|---|---|---|
| Ring | 4 | 0.5 | 0.7363 · 0.726 · 0.5065 · 0.2513 · 0.1188 · 0.0516 · 0.0194 | 164 | tak |
| Ring | 1 | 0.5 | 0.6933 · 0.6932 · 0.6889 · 0.6439 · 0.6046 · 0.5724 · 0.5537 | nigdy | nie (11/16) |
| Ring | 2 | 0.5 | 0.7542 · 0.7426 · 0.5706 · 0.4134 · 0.3574 · 0.3192 · 0.3021 | nigdy | nie (14/16) |
| Ring | 8 | 0.5 | 0.727 · 0.7128 · 0.3057 · 0.1093 · 0.0562 · 0.0259 · 0.0103 | 73 | tak |
| Ring | 4 | 5 | 0.7363 · 0.6874 · 0.0622 · 0.0107 · 0.0058 · 0.003 · 0.0013 | 91 | tak |
| XOR | 2 | 0.5 | 0.7812 · 0.7614 · 0.2641 · 0.0621 · 0.0328 · 0.0165 · 0.0072 | 88 | tak |
| XOR | 4 | 0.5 | 0.7554 · 0.7401 · 0.1132 · 0.0248 · 0.013 · 0.0064 · 0.0028 | 53 | tak |
| Ring, `seed = 2` | 4 | 0.5 | 0.7386 · 0.7295 · 0.5401 · 0.1887 · 0.0913 · 0.0407 · 0.0157 | 118 | tak |

Wszystkie wiersze mają `seed = 1`, jeśli nie podano inaczej. Dla Ring, `H = 4`, `η = 0.05` strata w kroku 300 wynosi 0.6606,
a dokładność 11/16. Dla `η = 5` strata najpierw spada, a w kroku 12 skacze do 1.0359, największej wartości w przebiegu.

Krok 0, ustawienia domyślne, gradienty (4 cyfry): `∂L/∂W_2 = [-0.0734, 0.0716, -0.0351, 0.0373]`,
`∂L/∂b_1 = [0.0122, -0.0774, 0.0073, 0.0007]`, `∂L/∂W_1 = [[-0.0007, -0.0068], [-0.0064, 0.0475], [-0.0008, -0.0059], [0.0002, -0.0018]]`,
`∂L/∂b_2 = 0` (dokładnie: w LunarLearn `6.9e-18`, błąd zaokrąglenia). Po aktualizacji `b_1 = [-0.0061, 0.0387, -0.0037, -0.0004]`,
`W_2 = [-0.1117, 0.9538, -0.0719, -0.0411]`.

Prawdopodobieństwo `p` w wybranych miejscach płaszczyzny (ustawienia domyślne):

| Punkt | Krok 0 | Krok 300 |
|---|---|---|
| `(0, 0)` | 0.5 | 0.9907 |
| `(1.25, 0)` | 0.4856 | 0.6582 |
| `(0.75, 0.75)` | 0.6612 | 0.0858 |
| `(-1.5, -1.5)` | 0.2797 | 0.0043 |

Punkt `(1.25, 0)` nie należy do danych. Leży między punktami klasy 0, a sieć w kroku 300 wciąż daje mu 0.6582. Granica nie jest
okręgiem, tylko wielokątem z zaokrąglonymi rogami.

**Do wypróbowania** (podpowiedzi pod rysunkiem)

- EN: Set hidden neurons to 2. XOR is still solved, the ring is not. Why? / PL: Ustaw 2 neurony ukryte. XOR dalej się udaje,
  pierścień nie. Dlaczego?
  Odpowiedź po rozwinięciu: each `tanh` neuron adds one soft straight edge, and a closed boundary around the centre needs at
  least three. / każdy neuron `tanh` dodaje jedną miękką prostą krawędź, a zamknięta granica wokół środka potrzebuje co najmniej trzech.
- EN: Set the learning rate to 5 and watch the loss around step 12. / PL: Ustaw krok uczenia 5 i obserwuj stratę około kroku 12.
- EN: Pause at step 0 and click a point of the outer circle. Which phase changes its probability? / PL: Zatrzymaj w kroku 0
  i kliknij punkt zewnętrznego okręgu. Która faza zmienia jego prawdopodobieństwo?

**Stany skrajne.** Przy wagach startowych z biasami równymi 0 sieć jest funkcją nieparzystą, więc punkty symetryczne względem
`(0, 0)` mają `p` i `1 - p`. Dlatego w kroku 0 dokładność zawsze wynosi 8/16, a `p(0, 0) = 0.5`. Opis kroku start mówi wtedy:
„Exactly half is right: with zero biases, opposite points get opposite answers.” / „Dokładnie połowa jest dobrze: przy zerowych
biasach przeciwne punkty dostają przeciwne odpowiedzi.” W zakresach kontrolek strata nie osiąga `inf` ani `nan`, bo W2 nie
przepełnia `exp`. Gdy mimo to wyjdzie wartość nieskończona, odtwarzanie staje, a opis mówi „The loss became {inf|nan}. Lower
the learning rate.” / „Strata wynosi {inf|nan}. Zmniejsz krok uczenia.” Strata bliska 0 nie jest zaokrąglana do 0: poniżej
0.0001 pokazujemy zapis wykładniczy.

**Wersja mobilna.** Płaszczyzna na całą szerokość, pod nią pasek wyniku, opis fazy, pasek animacji. Sieć jest mniejsza i stoi
pod paskiem animacji. Wartości w węzłach widać po dotknięciu węzła. Kontrolki są w zwijanej sekcji „Settings” / „Ustawienia”.
Start automatyczny działa tak samo.

**Dostępność.** Kolejność fokusu: pasek animacji, kontrolki, śledzony punkt, węzły sieci. Przy odtwarzaniu obszar
`aria-live` dostaje opis najwyżej co 5 s: krok, stratę i dokładność. Tabela danych ma 16 wierszy: punkt, klasa, `p`, czy
po właściwej stronie, oraz drugą tabelę wag i gradientów bieżącego kroku. Opis alternatywny płaszczyzny powstaje z bieżących
wartości, np. „Step 300. 16 of 16 points on the correct side. Loss 0.1188.”

### HO-2. Kamienie milowe

- **Pytanie:** What can the library train today? / Co biblioteka umie dziś wytrenować?
- **Źródło danych:** wygenerowane z LunarLearn, slot `home.milestones`. Kryteria (cel kamienia) są treścią strony
  i pochodzą z `docs/STATUS.md` („Kamienie milowe”). Wyniki są wyłącznie w slocie.

**Co widać.** Cztery karty w rzędzie (M1–M4):

| ID | Cel EN | Cel PL | Podstrona |
|---|---|---|---|
| M1 | A multilayer perceptron reaches at least 97% test accuracy on MNIST, on CPU and GPU, through `Trainer`. | Perceptron wielowarstwowy osiąga co najmniej 97% dokładności testowej na MNIST, na CPU i GPU, przez `Trainer`. | `neural-network` |
| M2 | A small CNN reaches at least 70% test accuracy on CIFAR-10 on the GPU. | Mała CNN osiąga co najmniej 70% dokładności testowej na CIFAR-10 na GPU. | `cnn` |
| M3 | A small character-level GPT generates sensible text, for example in the style of Tiny Shakespeare. | Mały GPT na poziomie znaków generuje sensowny tekst, np. w stylu Tiny Shakespeare. | `transformer` |
| M4 | Every classical ML estimator matches scikit-learn. | Każdy estymator klasycznego ML zgadza się ze scikit-learn. | `ml-linear` |

Karta z danymi pokazuje: cel, znacznik „Reached” / „Osiągnięty” albo „Not reached yet” / „Jeszcze nieosiągnięty” (tekst
i ikona), wynik każdego wariantu (urządzenie, precyzja, wartość), datę, commit i komendę, którą odtworzy go czytelnik.
Karta bez danych pokazuje cel i widok pustego slotu: „Waiting for data: {waiting_for}” / „Czeka na dane: {waiting_for}”.
Pod kartami: „Results come from scripts in the repository, run on the given commit.” / „Wyniki pochodzą ze skryptów
w repozytorium, uruchomionych na podanym commicie.”

**Kroki animacji.** Brak. Statyczne karty.

**Kontrolki.** Brak. Karta jest odnośnikiem do podstrony z tabeli.

**Reakcja na zmiany.** Brak kontrolek. Podmiana pliku slotu zmienia karty przy następnej budowie strony.

**Wartości kontrolne.** Brak, bo wartości pochodzą ze slotu. Test strony sprawdza, że karta z `status: "reached"` ma wypełnione
wszystkie pola wariantu, a wartość spełnia kryterium (np. `test_accuracy ≥ 0.97` dla M1). Karta, której wynik nie spełnia
kryterium, nie może mieć statusu „reached”.

**Stany skrajne.** Slot `missing`: cztery karty pustego slotu. Slot `ready` z częścią kamieni (np. tylko M1 po W2): brakujące
karty pokazują pusty slot z własnym `waiting_for`. Kamień z wariantem, którego brak (np. M1 bez GPU), pokazuje tylko warianty
ze slotu i nie ma statusu „reached”.

**Wersja mobilna.** Karty jedna pod drugą.

**Dostępność.** Każda karta to nagłówek z ID i celem oraz lista wyników. Status jest tekstem, nie samym kolorem.

### HO-3. Mapa strony

- **Pytanie:** Where should I start? / Od czego zacząć?
- **Źródło danych:** schemat. Lista podstron, opisy i plakietki pochodzą z README §2 i pól „Plakietka biblioteki”
  w specyfikacjach podstron. Budowa strony czyta je z jednego pliku konfiguracji (sesja B1).

**Co widać.** Główna ścieżka jako ponumerowany ciąg kart: 1 Autograd → 2 Neural network → 3 Optimizers → 4 wybór architektury
(CNN, Tokenizer, Attention, Transformer) → 5 Training → 6 Testing. Karta ma tytuł, jedno zdanie z kolumny „Główna wizualizacja”
README §2, plakietkę i, gdy specyfikacja ma stan niższy niż „zbudowana”, napis „Coming soon” / „Wkrótce” bez odnośnika.
Po rozwinięciu „All pages” / „Wszystkie podstrony” widać pozostałe podstrony pogrupowane jak w README §2: Foundations / Podstawy,
Neural networks / Sieci neuronowe, Architectures / Architektury, Classical ML / Klasyczne ML, Performance / Wydajność,
Project / O projekcie.

**Kroki animacji.** Brak. Schemat statyczny.

**Kontrolki**

| Kontrolka EN / PL | Typ | Zakres, krok | Domyślnie |
|---|---|---|---|
| All pages / Wszystkie podstrony | przycisk rozwijania | zwinięte, rozwinięte | zwinięte |

**Reakcja na zmiany.** Rozwinięcie nie przewija strony.

**Wartości kontrolne.** Test strony porównuje plakietki na mapie z polem „Plakietka biblioteki” w specyfikacjach.

**Stany skrajne.** Podstrona z plakietką mieszaną (np. `losses`: „operacje verified, klasy not verified”) pokazuje plakietkę
niższą, czyli Not verified yet, a pełny opis w podpowiedzi i w tabeli dostępności.

**Wersja mobilna.** Ciąg głównej ścieżki pionowo, numery po lewej.

**Dostępność.** Główna ścieżka to lista numerowana `<ol>`, reszta to listy w sekcjach z nagłówkami. Plakietka jest tekstem.

## 7. Kod w repo

Ścieżki na commicie `2e16201`.

| Co tłumaczy podstrona | Plik | Symbol | Test |
|---|---|---|---|
| Warstwa w `HO-1` i `C1` | `lunarlearn/nn/layers/dense.py` | `Dense` | `tests/nn/layers/test_dense.py` · `test_dense_activation_matches_torch` |
| Łączenie warstw | `lunarlearn/nn/container.py` | `Sequential` | `tests/nn/layers/test_dense.py` · `test_flatten_dense_sequential_float32_matches_torch` |
| Strata W2 | `lunarlearn/nn/loss/loss.py`, `lunarlearn/core/tensor/ops.py` | `BinaryCrossEntropyWithLogits`, `binary_cross_entropy_with_logits` | `tests/nn/loss/test_loss.py` · `test_binary_loss_values_and_gradients_match_torch` |
| Faza backward | `lunarlearn/core/tensor/tensor.py` | `Tensor.backward` | zob. `autograd` §7 |
| Faza aktualizacji | `lunarlearn/nn/optim/optimizers/sgd.py`, `base_optimizer.py` | `SGD.step`, `BaseOptimizer.zero_grad` | `tests/nn/optim/test_optimizers.py` · `test_optimizer_five_steps_match_torch` |
| Powtarzalność `C1` | `lunarlearn/core/backend/backend.py` | `set_seed` | — |
| Kamienie milowe `HO-2` | `examples/01_mlp_mnist.py`, `examples/02_cnn_cifar10.py` | `main` | `tests/examples/test_mlp_mnist.py`, `tests/examples/test_cnn_cifar10.py` |

## 8. Ograniczenia i błędy

| Wpis | Znaczenie dla podstrony |
|---|---|
| M1, M2 (osiągnięte wg STATUS.md), M3, M4 (nieosiągnięte) | `HO-2` pokazuje wyniki dopiero ze slotu. Strona nie przepisuje liczb ze STATUS.md. |
| K-014 (zamrożone), D-008 | S5, brak gradientów gradientów |
| D-026 | S5, kernele CUDA są planowane |
| `C1` bez `Trainer` | Pętla jest napisana ręcznie, żeby było widać cztery fazy. `Trainer` (L3) pokazuje podstrona `training`. |

Sieć w `HO-1` jest nieparzysta przy zerowych biasach (stan skrajny opisany w §6). To cecha wybranej inicjalizacji, nie błąd.

## 9. Sloty i braki

**`home.milestones`** — jeden plik, wypełniany częściami: W2 (M1), W3 (M2, M3), W5 (M4). Format pola `data`:

```json
{
  "milestones": [
    {
      "id": "M1",
      "status": "reached",
      "date": "2026-12-14",
      "plan_task": "F2.8",
      "criterion": {"metric": "test_accuracy", "threshold": 0.97},
      "runs": [
        {"variant": "cpu", "device": "...", "dtype": "float32", "amp": false,
         "command": "python examples/01_mlp_mnist.py --device cpu",
         "commit": "...", "seed": 42, "epochs": 5, "value": 0.0}
      ]
    }
  ]
}
```

- `status`: `reached` albo `not_reached`. Kamień, którego jeszcze nie eksportowano, nie występuje w liście.
- `value` jest ułamkiem (0–1) dla `test_accuracy`. Strona pokazuje go w procentach z dwiema cyframi po przecinku.
- M3 nie ma progu liczbowego: `criterion` to `{"metric": "samples", "threshold": null}`, a `runs[].value` to krótka
  próbka tekstu. Kartę M3 pokazuje się z próbką i odnośnikiem do `transformer`. Ocena „sensowny” należy do właściciela,
  dlatego status ustawia skrypt tylko na podstawie decyzji zapisanej w STATUS.md.
- M4: `criterion` to `{"metric": "estimators_matching", "threshold": null}`, `value` to ułamek estymatorów zgodnych ze scikit-learn.
- Na wzór: STATUS.md podaje dla M1 97,79% (CPU), 97,90% (GPU), 97,89% (GPU + AMP), a dla M2 82,39% i 81,91% (AMP).
  Te liczby nie trafiają na stronę ręcznie. Eksport W2 i W3 ma je odtworzyć albo zastąpić nowym przebiegiem.

**`testing.counts`** — slot podstrony `testing` (W9). Home czyta z niego tylko liczbę testów i liczbę zaliczonych.

Braki:

- [BRAK: adres repozytorium na GitHubie dla przycisku i stopki | publiczna gałąź `main` po scaleniu z `rework` | F9]
- [BRAK: wyniki M1 w `home.milestones` | eksport z `examples/01_mlp_mnist.py` | W2]
- [BRAK: wyniki M2 i M3 w `home.milestones` | eksport z `examples/02_cnn_cifar10.py` i `examples/03_char_gpt.py` | W3]
- [BRAK: wynik M4 w `home.milestones` | testy `ml/` wobec scikit-learn | W5]
- [BRAK: liczba testów w S4 | przebieg `pytest` przy wydaniu | W9]
- [BRAK: skrypt kontrolny `HO-1` w repo | przenieść skrypt z sesji T1 do `examples/website/` | brak zadania]
- [BRAK: test strony porównujący `HO-1` z wartościami kontrolnymi | sesja B1 | brak zadania]
- [BRAK: licencja w stopce | decyzja właściciela, repo nie ma pliku licencji | F9]

## 10. Lista odbioru

- [x] Każdy przykład kodu ma stan, a uruchomione przykłady dają podany wynik na commicie bazowym.
- [x] Wartości kontrolne policzono biblioteką i potwierdzono wzorem lub drugą metodą.
- [x] Bloki EN i PL podają te same fakty.
- [x] Każda wizualizacja ma wszystkie pola z szablonu.
- [x] Pliki i symbole z §7 istnieją na commicie bazowym.
- [x] Stan modułów zgadza się ze STATUS.md, a braki mają trzy części.
- [x] README: mapa, rejestr slotów i status sesji są aktualne.
