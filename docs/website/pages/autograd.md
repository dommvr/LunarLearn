# Autograd: where gradients come from / Autograd: skąd biorą się gradienty

| | |
|---|---|
| Slug · prefiks | `autograd` · `AG` |
| Stan specyfikacji | treść gotowa |
| Stan biblioteki (tylko dla nas) | zweryfikowane |
| Moduły i poziom | `core/tensor/tensor.py`, `core/tensor/utils.py` — L4 (CPU i GPU) · `core/tensor/ops.py` — L4 (CPU i GPU) |
| Sprawdzone | 2026-12-25: przykłady, wyciągi z kodu i wartości kontrolne |
| Przed · po | `tensor` · `neural-network`, `optimizers`, `checkpointing` |

## 1. Cel

**Po lekturze czytelnik umie:**

- powiedzieć, co operacja zapisuje w swoim wyniku i po co,
- policzyć ręcznie gradient małego wyrażenia, idąc po grafie od końca,
- wyjaśnić, dlaczego gradienty się sumują i dlaczego kolejność odwiedzania węzłów ma znaczenie,
- przewidzieć kształt gradientu po broadcastingu,
- sprawdzić gradient różnicami skończonymi i dobrać do tego krok `h`.

**Wymagana wiedza** (pole wewnętrzne, bez ramki na stronie): pochodna funkcji jednej zmiennej i podstawy NumPy. Kształty
i broadcasting tłumaczy `tensor`, do którego odsyła S6.

**Najważniejsza myśl:** każda operacja zna tylko pochodną własnego kroku, a `backward()` składa te kroki od wyniku do wejść.

## 2. Układ podstrony

| Kolejność | Sekcja | Nazwa w spisie EN / PL | Wizualizacja | Kod |
|---|---|---|---|---|
| S0 | Pytanie, na które odpowiada gradient | Introduction / Wprowadzenie | | `C1` |
| S1 | Wynik pamięta, skąd się wziął | What a result keeps / Co pamięta wynik | | `C2` |
| S2 | Każdy krok zna tylko swoją pochodną | Local rules / Reguły lokalne | tabela reguł z podglądem kodu | `C3` |
| S3 | Backward: od wyniku do wejść | Backward pass / Przejście wstecz | `AG-1` (ustawienie „Shared input”) | |
| S4 | Użyte dwa razy, dodane dwa razy | Adding gradients / Suma gradientów | `AG-1` (ten sam rysunek) | |
| S5 | Dlaczego kolejność ma znaczenie | Visit order / Kolejność przejścia | `AG-1` (ustawienie „Two paths”) | `C4` |
| S6 | Broadcasting w przód, suma wstecz | Broadcasting / Broadcasting | `AG-3` | `C5` |
| S7 | Gdzie zostają gradienty | Stored gradients / Zapis gradientów | `AG-4` | `C6`, `C7` |
| S8 | Skąd wiemy, że wynik jest poprawny | Checking the result / Sprawdzanie wyniku | `AG-2` | `C8` |
| S9 | Czego ten autograd nie potrafi | Limits / Ograniczenia | | |

Identyfikatory `S…`, `C…`, `W…` i `AG-…` służą tylko specyfikacji. Nie pojawiają się w tekstach, nagłówkach ani kodzie na stronie.

Spis sekcji pokazuje same nazwy, bez numerów. Pierwszy ekran zawiera tytuł, wstęp S0, rysunek otwierający i `C1`.

**Rysunek otwierający** to nieruchomy graf wyrażenia z `C1`: liście `a` i `b`, potem `z`, `s` i `L`, z nazwami operacji i strzałkami od
wejść do wyniku. Od `a` biegną dwie krawędzie (do `z` i `s`), a od `z` jedna do `s`. Od `s` do `L` biegną dwie, bo `L = s * s`. Rysunek nie ma podpisu
ani liczb. Wartości i gradienty czytelnik odkrywa w `AG-1`, która ma ten sam układ węzłów. Wskazanie wiersza `z = …`, `s = …` albo `L = …`
w `C1` zaznacza węzeł. Na telefonie graf stoi między wstępem a `C1`. Opis alternatywny: „Computation graph: a and b are multiplied into z, a is added
to give s, and s times s gives L.” / „Graf obliczeń: a i b po pomnożeniu dają z, po dodaniu a powstaje s, a s razy s daje L.”

`C1` i `C2` są od razu widoczne, bez zwijanych pasków. Tabela reguł w S2 jest
rozwinięta. Porównanie z PyTorchem w S7 można zwinąć.

`AG-1` występuje raz i zostaje widoczna podczas czytania S3–S5. Na szerokim ekranie stoi obok tekstu, a początek S5 zmienia
w niej ustawienie na „Two paths”, o ile czytelnik sam nie zmieniał ustawień. Spis sekcji z boku ustępuje wtedy miejsca
rysunkowi. Nad tekstem zostaje sama nazwa „Computation graph” / „Graf obliczeń” i trzy paski bez numerów. Pasek jest odnośnikiem
do sekcji, a jego nazwa dostępna to tytuł tej sekcji. Spis wraca od S6. Na telefonie `AG-1` stoi nad S3, a S5 ma przycisk
„Show in the graph” / „Pokaż na grafie”.

## 3. Treść

### S0. Where gradients come from / Skąd biorą się gradienty

**EN**

Training a network comes down to one question, asked about every weight: if I nudge it a little, how much does
the loss change? That number is the gradient. A model has thousands or millions of weights, so asking one at
a time would take forever.

`loss.backward()` answers the question for all weights in a single pass. This page opens up that call in
LunarLearn and follows the numbers through it.

**PL**

Uczenie sieci sprowadza się do jednego pytania, zadawanego o każdą wagę: jeśli zmienię ją odrobinę, o ile zmieni się
strata? Ta liczba to gradient. Model ma tysiące albo miliony wag, więc sprawdzanie ich po kolei trwałoby bez końca.

`loss.backward()` odpowiada na to pytanie dla wszystkich wag w jednym przejściu. Ta strona pokazuje, co dzieje się
w środku tego wywołania w LunarLearn, i śledzi liczby krok po kroku.

### S1. A result remembers where it came from / Wynik pamięta, skąd się wziął

Trzy pola to zwykła lista, bez kart. `C2` stoi pod nią i pokazuje je na przykładzie `z = a * b`.

**EN**

An operation does two jobs. It computes a value, and it leaves notes for later. If any input needs a gradient,
the result stores:

- `grad_fn`: the name of the operation,
- `_prev`: the tensors it was computed from,
- `_backward`: a function that knows the derivative of this one step.

Follow `_prev` from the loss and you get a graph of the whole computation. Nobody builds it by hand. Writing
`z = a * b` is enough. Tensors you create yourself have no parents. They are the **leaves** of the graph.

If no input needs a gradient, nothing is stored, and the intermediate results can be freed right away.

**PL**

Operacja ma dwa zadania. Liczy wartość i zostawia notatki na później. Jeśli którekolwiek wejście potrzebuje gradientu,
wynik zapisuje:

- `grad_fn`: nazwę operacji,
- `_prev`: tensory, z których powstał,
- `_backward`: funkcję, która zna pochodną tego jednego kroku.

Idąc od straty po `_prev`, dostajemy graf całego obliczenia. Nikt nie buduje go ręcznie. Wystarczy napisać
`z = a * b`. Tensory utworzone przez użytkownika nie mają rodziców. To **liście** grafu.

Jeśli żadne wejście nie potrzebuje gradientu, nic nie jest zapisywane, a wyniki pośrednie można od razu zwolnić.

### S2. Each step knows only its own derivative / Każdy krok zna tylko swoją pochodną

**EN**

Take `z = a * b`. Move `a` by a tiny amount and `z` moves `b` times as much. So if we already know how the loss
reacts to `z`, we know how it reacts to `a`: multiply by `b`.

That is all the multiplication has to know. It receives the gradient of its output and returns the gradients of
its inputs. It never sees the rest of the network. Every operation in LunarLearn comes with a rule of this kind:

**PL**

Weźmy `z = a * b`. Gdy przesuniemy `a` o maleńką wartość, `z` przesunie się `b` razy bardziej. Jeśli więc wiemy już,
jak strata reaguje na `z`, to wiemy też, jak reaguje na `a`: trzeba pomnożyć przez `b`.

Mnożenie nie musi wiedzieć nic więcej. Dostaje gradient swojego wyniku i zwraca gradienty swoich wejść. Reszty sieci
nigdy nie widzi. Każda operacja w LunarLearn ma regułę tego rodzaju:

**Tabela reguł z podglądem kodu.** Nagłówki: Operation / Operacja · Forward / Forward · Gradient for `a` / Gradient dla `a` ·
Gradient for `b` / Gradient dla `b`. Operacja z jednym wejściem ma pustą ostatnią komórkę, a w `matmul` wejścia to `A` i `B`.
Podpis pod tabelą: „G - gradient of the output” / „G - gradient wyniku”.

| Operation | Forward | Gradient for `a` | Gradient for `b` |
|---|---|---|---|
| `add` | `a + b` | `G` | `G` |
| `subtract` | `a - b` | `G` | `-G` |
| `multiply` | `a * b` | `G * b` | `G * a` |
| `divide` | `a / b` | `G / b` | `-G * a / b**2` |
| `exp` | `exp(a)` | `G * exp(a)` | |
| `log` | `log(a)` | `G / a` | |
| `tanh` | `tanh(a)` | `G * (1 - tanh(a)**2)` | |
| `relu` | `max(0, a)` | EN: `G` where `a > 0`, otherwise `0` · PL: `G` gdy `a > 0`, w przeciwnym razie `0` | |
| `sum` | `sum(a)` | EN: `G` copied to every element · PL: `G` dla każdego elementu | |
| `matmul` | `A @ B` | `G @ B.T` | `A.T @ G` |

Pod tabelą stoi podgląd kodu wybranej operacji. Wyciągi dla wszystkich dziesięciu wierszy są w `C3`.

- Domyślnie wybrany jest wiersz `multiply`, bo o nim mówi tekst nad tabelą.
- Kliknięcie wiersza zaznacza go i od razu podmienia podgląd: symbol w nagłówku, kod i zawartość schowka po kopiowaniu.
- Nagłówek podglądu to plik i symbol, np. `lunarlearn/core/tensor/ops.py` · `_multiply_impl`, bez słów „Wyciąg z”. Obok jest ikona kopiowania.
- Podgląd ma stałą wysokość najdłuższego wyciągu (`matmul`), żeby tekst pod nim nie skakał.
- Tabela działa z klawiatury: strzałki góra i dół zmieniają wiersz. Wybrany wiersz ma `aria-selected`, a czytnik dostaje nazwę operacji.
- Na telefonie podgląd otwiera się bezpośrednio pod wybranym wierszem.
- Bez JavaScript pod tabelą stoją wszystkie wyciągi.

### S3. Backward: from the result to the inputs / Backward: od wyniku do wejść

**EN**

Now we connect the rules. The loss changes exactly as much as itself, so the walk starts with 1. From there we go
back through the graph. Each node takes the gradient it has collected, applies its own rule and hands the
result to its parents.

In the graph, `a = 2` and `b = -3`. The forward pass gives `z = -6`, `s = -4` and `L = 16`. Step backward and
watch 1 turn into the final gradients: `16` for `a` and `-16` for `b`.

Read the result as a prediction. Raise `a` by 0.001 and `L` grows by about 0.016.

**PL**

Teraz łączymy reguły. Strata zmienia się dokładnie tak jak ona sama, więc zaczynamy od 1. Potem cofamy się po grafie.
Każdy węzeł bierze gradient, który zebrał, stosuje własną regułę i przekazuje wynik rodzicom.

Na rysunku `a = 2` i `b = -3`. Przejście w przód daje `z = -6`, `s = -4` i `L = 16`. Przejdź wstecz krok po kroku
i zobacz, jak jedynka zamienia się w końcowe gradienty: `16` dla `a` i `-16` dla `b`.

Wynik można czytać jak prognozę. Gdy zwiększymy `a` o 0,001, `L` wzrośnie o około 0,016.

### S4. Used twice, added twice / Użyte dwa razy, dodane dwa razy

**EN**

Look at `a`. It feeds the multiplication, and it is added again right after. A change in `a` reaches the loss along
both routes, so both effects count. The multiplication sends 24, the addition sends -8, and the gradient of `a` is
their sum, 16.

The same happens in `s * s`. The tensor `s` is used twice by one operation, gets -4 for each use and ends up with -8.

This is why gradients are always **added** to what is already there and never overwritten. The sum is a new array every time.
Addition hands the same array to both of its inputs, so changing it in place would change two gradients at once.

**PL**

Spójrz na `a`. Trafia do mnożenia, a zaraz potem jest jeszcze raz dodawane. Zmiana `a` dociera do straty obiema drogami,
więc liczą się oba skutki. Mnożenie przysyła 24, dodawanie −8, a gradient `a` to ich suma, czyli 16.

To samo dzieje się w `s * s`. Jedna operacja używa tensora `s` dwa razy, za każde użycie przekazuje −4 i razem daje −8.

Dlatego gradienty zawsze się **dodaje** do tego, co już jest, a nigdy nie nadpisuje. Suma jest za każdym razem nową tablicą.
Dodawanie przekazuje obu wejściom tę samą tablicę, więc zmiana w miejscu zmieniłaby dwa gradienty naraz.

### S5. Why the order matters / Dlaczego kolejność ma znaczenie

**EN**

A node may pass its gradient on only when the sum is complete. If it goes too early, the contributions that arrive
later never reach its parents.

Switch the graph to **Two paths**: `s = a * b`, `t = s * s`, `L = s + t`. Here `s` gets 1 directly from `L` and
-12 through `t`. Visit nodes in the order you first reach them, and `s` leaves with just 1. The gradient of `a` comes
out as -3 instead of 33, and no error is raised.

LunarLearn lists the graph in **topological order**, parents before children, and then walks the list backwards.
Every node is reached only after everything that uses it.

**PL**

Węzeł może przekazać gradient dalej dopiero wtedy, gdy suma jest pełna. Jeśli zrobi to za wcześnie, wkłady, które
przyjdą później, nigdy nie dotrą do jego rodziców.

Przełącz graf na **Dwie drogi**: `s = a * b`, `t = s * s`, `L = s + t`. Tutaj `s` dostaje 1 wprost od `L`
i −12 przez `t`. Gdy odwiedzamy węzły w kolejności, w jakiej je spotykamy, `s` rusza dalej z samą jedynką. Gradient `a`
wychodzi wtedy −3 zamiast 33 i nie pojawia się żaden błąd.

LunarLearn układa graf w **porządku topologicznym**, czyli rodzice przed dziećmi, a potem idzie po tej liście od końca.
Do każdego węzła dochodzi dopiero po wszystkim, co z niego korzysta.

### S6. Broadcasting forward, summing backward / Broadcasting w przód, suma wstecz

Słowo „broadcasting” przy pierwszym użyciu w tekście jest odnośnikiem do `tensor`.

**EN**

Multiply a `(2, 3)` matrix by a vector of 3 numbers and NumPy behaves as if the vector were copied into both rows.
Forward, that saves you a loop. Backward, it means each number in the vector was used twice.

We already know the rule for that: used twice, added twice. The gradient first has the shape of the output, `(2, 3)`.
Summing over the copied axis gives 3 numbers again. In LunarLearn this is the job of `unbroadcast`.

A gradient always has the shape of the tensor it belongs to. When shapes disagree in your own code, a missing sum is
a likely reason.

**PL**

Gdy mnożymy macierz `(2, 3)` przez wektor 3 liczb, NumPy zachowuje się tak, jakby wektor był skopiowany do obu wierszy.
W przód oszczędza to pętli. Wstecz oznacza, że każda liczba wektora została użyta dwa razy.

Regułę już znamy: użyte dwa razy, dodane dwa razy. Gradient ma najpierw kształt wyniku, `(2, 3)`. Suma po skopiowanej
osi daje znowu 3 liczby. W LunarLearn robi to funkcja `unbroadcast`.

Gradient ma zawsze kształt tensora, do którego należy. Gdy we własnym kodzie kształty się nie zgadzają, częstym powodem
jest brakująca suma.

### S7. Where gradients stay / Gdzie zostają gradienty

**EN**

After `backward()`, only leaves keep their gradient in `.grad`. Intermediate results pass theirs on and forget it.
Call `retain_grad()` on one of them if you want to look inside.

`backward()` also releases the graph, because its notes are no longer needed. To walk the same graph again, pass
`retain_graph=True` to the first call.

Every pass adds to `.grad`. That is useful when you split a large batch into parts, because the gradient of a sum is the sum
of the gradients. In a training loop it is also a classic mistake: without `zero_grad()`, old gradients keep pushing the
weight. Compare the two runs below. One settles at the minimum, the other keeps swinging past it.

When you only need values, wrap the code in `no_grad()`. No graph is stored.

**PL**

Po `backward()` gradient zostaje w `.grad` tylko w liściach. Wyniki pośrednie przekazują swój dalej i go zapominają.
Jeśli chcesz zajrzeć do środka, wywołaj na takim wyniku `retain_grad()`.

`backward()` zwalnia też graf, bo jego notatki nie są już potrzebne. Jeśli chcesz przejść ten sam graf jeszcze raz, podaj
`retain_graph=True` w pierwszym wywołaniu.

Każde przejście dodaje do `.grad`. Przydaje się to, gdy duży batch dzielimy na części, bo gradient sumy jest sumą gradientów.
W pętli uczenia to także klasyczna pomyłka: bez `zero_grad()` stare gradienty dalej popychają wagę. Porównaj dwa przebiegi
poniżej. Jeden osiada w minimum, drugi wciąż przez nie przelatuje.

Gdy potrzebujesz samych wartości, otocz kod blokiem `no_grad()`. Graf nie jest wtedy zapisywany.

**Porównanie z PyTorchem (wspólna tabela, zwijana).** Tytuł: Differences from PyTorch / Różnice wobec PyTorcha.

| Situation / Sytuacja | LunarLearn | PyTorch |
|---|---|---|
| Type of `.grad` / typ `.grad` | NumPy or CuPy array / tablica NumPy lub CuPy | `torch.Tensor` |
| `backward()` when no input needs a gradient / gdy żadne wejście nie potrzebuje gradientu | does nothing / nic nie robi | `RuntimeError` |
| Complex tensor with `requires_grad=True` / tensor zespolony z `requires_grad=True` | `ValueError` | supported / obsługiwany |
| Import of `no_grad` / import `no_grad` | `lunarlearn.core.backend.backend` | `torch` |

### S8. How do we know it is right? / Skąd wiemy, że wynik jest poprawny?

**EN**

A wrong gradient rarely crashes. The model just learns worse, and it is hard to tell why. So every rule is checked
against something that does not share its code.

The first check needs no calculus. Nudge the input by `h` both ways, run the forward pass twice and divide the change
by `2h`. That is slow, with two runs per number, but it only relies on the forward pass.

Smaller `h` is not always better. Move the slider. Each step makes `h` 10 times smaller, and at first the error falls about
100 times. Then it climbs again: with a tiny `h` the two results share almost all their digits, and subtracting them leaves
mostly rounding error. The best `h` lies in between, and the chart marks the one LunarLearn's tests use. In float32 the best
error you can reach for this function is roughly a million times larger.

The second check is PyTorch. The same expression is computed in both libraries, and values and gradients are compared.

**PL**

Zły gradient rzadko kończy się błędem programu. Model po prostu uczy się gorzej i trudno powiedzieć dlaczego. Dlatego
każdą regułę sprawdzamy czymś, co nie korzysta z tego samego kodu.

Pierwsze sprawdzenie nie wymaga liczenia pochodnych. Przesuwamy wejście o `h` w obie strony, dwa razy liczymy wynik
i dzielimy różnicę przez `2h`. To wolne, bo każda liczba wymaga dwóch przebiegów, ale opiera się wyłącznie na przejściu
w przód.

Mniejsze `h` nie zawsze jest lepsze. Przesuń suwak. Każdy krok zmniejsza `h` 10 razy, a błąd z początku spada około 100 razy.
Potem znowu rośnie: przy maleńkim `h` oba wyniki mają prawie same wspólne cyfry i po odjęciu zostaje głównie błąd zaokrągleń.
Najlepsze `h` leży pośrodku, a wykres zaznacza to, którego używają testy LunarLearn. W float32 najmniejszy błąd, jaki da się
tu osiągnąć, jest mniej więcej milion razy większy.

Drugie sprawdzenie to PyTorch. To samo wyrażenie liczą obie biblioteki, a potem porównujemy wartości i gradienty.

### S9. What this autograd cannot do / Czego ten autograd nie potrafi

Ograniczenia to zwykła lista bez numerów. Zdanie „Next” / „Dalej” to akapit z dwoma odnośnikami, bez kafli i osobnego nagłówka.

**EN**

- **No gradients of gradients.** The backward rules work on plain arrays, so they leave no graph to differentiate again.
- **Real numbers only.** Complex tensors work in the forward pass, but asking for their gradient raises an error.

Next: see how these gradients train a model in **Neural network**, or how they turn into a step in **Optimizers**.

**PL**

- **Nie ma gradientów gradientów.** Reguły backward działają na zwykłych tablicach, więc nie zostawiają grafu, który można by
  zróżniczkować ponownie.
- **Tylko liczby rzeczywiste.** Tensory zespolone działają w przejściu w przód, ale żądanie ich gradientu kończy się błędem.

Dalej: zobacz, jak te gradienty uczą model, w **Sieci neuronowej**, albo jak zamieniają się w krok, w **Optymalizatorach**.

## 4. Wzory

Pokazujemy je w rozwijanych blokach „The formula” / „Wzór” przy podanych sekcjach.

### W1. Reguła łańcuchowa dla wielu użyć (S4)

$$\frac{\partial L}{\partial x} = \sum_{i} \frac{\partial L}{\partial u_i}\,\frac{\partial u_i}{\partial x}$$

`u_i` to wyniki wszystkich operacji, które użyły `x`. Przykład dla `a` z `AG-1`:
`(-8)·(-3) + (-8)·1 = 24 - 8 = 16`.

### W2. Gradient po broadcastingu (S6)

Dla `y_ij = x_ij · c_j` i gradientu wyniku `G`:

$$\frac{\partial L}{\partial c_j} = \sum_i G_{ij}\, x_{ij}$$

Sumujemy po osiach, wzdłuż których `c` zostało powielone. Przykład dla `G` z samych jedynek:
`[1+4, 2+5, 3+6] = [5, 7, 9]`.

### W3. Różnica centralna i jej błąd (S8)

$$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}, \qquad
\text{błąd} \approx \underbrace{\frac{h^2}{6}\,|f'''(x)|}_{\text{obcięcie}} +
\underbrace{\frac{\varepsilon\,|f(x)|}{h}}_{\text{zaokrąglenia}}$$

`ε` to względny błąd zaokrąglenia: ok. `1.1e-16` w float64 i `6e-8` w float32. Pierwszy składnik maleje z `h`,
drugi rośnie, gdy `h` maleje. Suma jest najmniejsza dla `h ≈ (3ε|f| / |f'''|)^(1/3)`. Dla `tanh` w `x = 0.5` daje to
ok. `6e-6` w float64 i `5e-3` w float32. W EN podpisy składników to „truncation” i „rounding”.

### W4. Spadek gradientowy z czyszczeniem i bez (S7)

Dla `L = w²`, gradientu `2w` i kroku `η`:

$$\text{z czyszczeniem: } w_{t+1} = (1 - 2\eta)\,w_t \qquad
\text{bez: } w_{t+1} = 2(1-\eta)\,w_t - w_{t-1}$$

Pierwszy ciąg dąży do 0 dla `0 < η < 1`. Drugi dla `0 < η < 2` oscyluje i nie zbiega. Przykład dla `w₀ = 3`
i `η = 0.1`: po pierwszym kroku oba dają `2.4`, po drugim `1.92` i `1.32`.

## 5. Przykłady kodu

Wszystkie sprawdzono 2026-12-25 na CPU, z domyślnym configiem (float32) i Pythonem 3.12. Każdy przykład działa samodzielnie.

Na stronie blok kodu ma tylko krótki tytuł, kod, wynik i ikonę kopiowania. Ikona stoi w prawym górnym rogu części z kodem,
nie nad wynikiem, bo kopiuje kod. Wynik jest osobnym blokiem i pojawia się raz, dokładnie tak, jak wypisał go program.
Strona nie pokazuje stanu przykładu, daty, commita ani oznaczenia `C…`.

### C1. Pierwszy gradient

Stan: uruchomiony.

```python
from lunarlearn.core import Tensor

a = Tensor(2.0, requires_grad=True)
b = Tensor(-3.0, requires_grad=True)

z = a * b
s = z + a
L = s * s

L.backward()
print(L.item(), a.grad, b.grad)
```

```text
16.0 16.0 -16.0
```

### C2. Co zapisuje wynik

Stan: uruchomiony.

```python
from lunarlearn.core import Tensor

a = Tensor(2.0, requires_grad=True)
b = Tensor(-3.0, requires_grad=True)
z = a * b

print(z.grad_fn)
print(z._prev == (a, b))
print(a.grad_fn, a._prev)  # a leaf has no parents
```

```text
multiply
True
None ()
```

### C3. Reguły gradientu dla tabeli z S2

Stan: wyciągi z `lunarlearn/core/tensor/ops.py`, zmienione tylko wcięcia i łamanie wierszy. Test strony porównuje je z plikiem
w repo po usunięciu białych znaków. `grad_out` i `grad` to `G` z tabeli.

`add` · `_add_impl`

```text
grad_fn=lambda grad_out, a_data, b_data: (grad_out, grad_out)
```

`subtract` · `_subtract_impl`

```text
grad_fn=lambda grad_out, a_data, b_data: (grad_out, -grad_out)
```

`multiply` · `_multiply_impl`

```text
grad_fn=lambda grad_out, a_data, b_data: (grad_out * b_data, grad_out * a_data)
```

`divide` · `_divide_impl`

```text
grad_fn=lambda grad_out, a_data, b_data: (grad_out / b_data, -grad_out * a_data / (b_data**2))
```

`exp` · `_exp_impl`

```text
grad_fn=lambda grad_out, a_data: grad_out * xp.exp(a_data)
```

`log` · `_log_impl`

```text
grad_fn=lambda grad_out, a_data: grad_out / a_data
```

`tanh` · `_tanh_impl`

```text
grad_fn=lambda grad_out, a_data: grad_out * (1 - xp.tanh(a_data) ** 2)
```

`relu` · `_relu_impl`

```text
grad_fn=lambda grad_out, data: xp.where(data > 0, grad_out, 0)
```

`sum` · `_sum_impl`

```text
grad = _restore_reduced_axes(grad_out, axis, keepdims)
a._accumulate_grad(xp.broadcast_to(grad, a.shape))
```

`matmul` · `_matmul_impl`

```text
if a.requires_grad:
    grad_a = grad @ right.swapaxes(-1, -2)
    a._accumulate_grad(unbroadcast(grad_a, left.shape).reshape(a.shape))
if b.requires_grad:
    grad_b = left.swapaxes(-1, -2) @ grad
    b._accumulate_grad(unbroadcast(grad_b, right.shape).reshape(b.shape))
```

### C4. Cały silnik w kilku wierszach

Stan: uruchomiony. Uproszczenie `Tensor._backpropagate`. Pomija hooki, `retain_grad`, `checkpoint`, zwalnianie grafu
i dopasowanie typów. Na stronie podpis: „Simplified from `Tensor._backpropagate`” / „Uproszczone z …”.

```python
import numpy as np
from lunarlearn.core import Tensor


def simple_backward(result):
    grads = {result: np.ones_like(result.data)}  # dL/dL = 1
    # Parents come before children, so the reversed list starts at the result.
    for t in reversed(result._topological_order(grad_only=True)):
        grad = grads.pop(t)  # complete: everything that uses t was visited earlier
        if t.is_leaf:
            t.grad = grad if t.grad is None else t.grad + grad
        for parent, contribution in t._parent_grads(grad):
            grads[parent] = grads.get(parent, 0) + contribution


a = Tensor(2.0, requires_grad=True)
b = Tensor(-3.0, requires_grad=True)
s = a * b
L = s + s * s

simple_backward(L)
print(a.grad, b.grad)

a.zero_grad()
b.zero_grad()
L.backward()
print(a.grad, b.grad)
```

```text
33.0 -22.0
33.0 -22.0
```

### C5. Gradient po broadcastingu

Stan: uruchomiony.

```python
from lunarlearn.core import Tensor

x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
c = Tensor([10.0, 20.0, 30.0], requires_grad=True)

(x * c).sum().backward()
print(x.grad)
print(c.grad)
```

```text
[[10. 20. 30.]
 [10. 20. 30.]]
[5. 7. 9.]
```

### C6. Liście, wyniki pośrednie i kolejne wywołania

Stan: uruchomiony.

```python
from lunarlearn.core import Tensor
from lunarlearn.core.backend.backend import no_grad

a = Tensor(2.0, requires_grad=True)
b = Tensor(-3.0, requires_grad=True)
z = a * b
s = (z + a).retain_grad()
L = s * s

L.backward(retain_graph=True)
print(a.grad, s.grad, z.grad)  # z was not retained

L.backward()
print(a.grad)  # added to the previous value

a.zero_grad()
print(a.grad)

with no_grad():
    y = a * b
print(y.requires_grad, y._prev)
```

```text
16.0 -8.0 None
32.0
None
False ()
```

### C7. Uczenie jednej wagi

Stan: uruchomiony.

```python
from lunarlearn.core import Tensor

w = Tensor(3.0, requires_grad=True, dtype="float64")
lr = 0.1

for step in range(30):
    w.zero_grad()  # without this line, w never settles
    loss = w * w
    loss.backward()
    w.data -= lr * w.grad

print(round(w.item(), 6))
```

```text
0.003714
```

### C8. Sprawdzenie gradientu różnicami skończonymi

Stan: uruchomiony z głównego katalogu repo, bo `check_grad` leży w testach, a nie w pakiecie.
Brak wyjątku oznacza zgodność.

```python
from lunarlearn.core import ops
from tests.helpers import check_grad

check_grad(lambda x, c: ops.tanh(x * c), [[[0.1, -0.4], [0.7, 1.2]], [0.5, -2.0]])
print("gradients match")
```

```text
gradients match
```

## 6. Wizualizacje

Wspólne sterowanie, stany, mobile i dostępność: README §4. Uwagi do wyglądu: `design-notes.md`. Wszystkie cztery wizualizacje są
**liczone w przeglądarce** w float64, jeśli nie napisano inaczej. Strona tego nie podpisuje, a w nagłówku wizualizacji stoi samo pytanie.

Liczby pokazujemy z maksymalnie 4 cyframi po kropce, bez końcowych zer. `-0` zapisujemy jako `0`.

### AG-1. Graf obliczeń

- **Pytanie:** How does one number become a gradient for every input? / Jak z jednej liczby powstaje gradient dla każdego wejścia?
- **Źródło danych:** liczone w przeglądarce. Przeglądarka buduje graf wybranego wyrażenia, stosuje reguły z tabeli S2
  i odwiedza węzły tak jak `Tensor._topological_order` i `Tensor._backpropagate`.

**Co widać.** Graf skierowany od lewej do prawej: liście po lewej, wynik po prawej. Każdy węzeł pokazuje:

- nazwę (`a`, `z`, `L`) i operację (`multiply`), a w liściu słowo „leaf” / „liść”,
- wartość z przejścia w przód,
- gradient zebrany w bieżącym przejściu. Dopóki suma jest niepełna, towarzyszy mu licznik wkładów, np. „1 of 2” / „1 z 2”,
- w liściu osobne pole `.grad`, wypełniane dopiero po odwiedzeniu węzła.

Kierunek przejścia („forward” / „w przód”, „backward” / „wstecz”) jest napisany raz, przy opisie kroku. Krawędź ma strzałkę zgodną z tym kierunkiem. W przejściu wstecz pokazuje wkład, np. `-8 × -3 = 24`.
Operacja z dwoma takimi samymi argumentami (`s * s`) ma dwie równoległe krawędzie. Pod grafem stoi wyrażenie w kodzie
z podświetlonym wierszem oraz lista „Visit order” / „Kolejność odwiedzania” z zaznaczonym bieżącym węzłem.

Gradienty węzłów pośrednich są wartościami przejścia. Podpis mówi, że w bibliotece `.grad` tych węzłów pozostaje `None`,
jeśli nie wywołano `retain_grad()`. Odnośnik do `Tensor.backward` jest jeden, pod rysunkiem.

**Ustawienia grafu**

| Ustawienie | Wyrażenie | Wejścia i wartości domyślne |
|---|---|---|
| Shared input / Wspólne wejście | `z = a * b`, `s = z + a`, `L = s * s` | `a = 2`, `b = -3` |
| Two paths / Dwie drogi | `s = a * b`, `t = s * s`, `L = s + t` | `a = 2`, `b = -3` |
| One neuron / Jeden neuron | `u = w * x`, `v = u + b`, `t = tanh(v)`, `d = t - y`, `L = d * d` | `w = 0.5`, `x = 1.5`, `b = -0.25`, `y = 1` |

**Kroki animacji** (ustawienie „Shared input”, wartości domyślne)

| Krok | Co się zmienia | Opis kroku EN | Opis kroku PL |
|---|---|---|---|
| 0 | Widoczne liście z wartościami, reszta grafu przygaszona | Two inputs. Press Next to compute the result. | Dwa wejścia. Naciśnij „Dalej”, żeby policzyć wynik. |
| 1 | Pojawia się `z = -6` | Multiply: 2 × -3 = -6. The result stores its parents, a and b. | Mnożenie: 2 × -3 = -6. Wynik zapisuje rodziców, a i b. |
| 2 | Pojawia się `s = -4` | Add a again: -6 + 2 = -4. | Dodajemy a jeszcze raz: -6 + 2 = -4. |
| 3 | Pojawia się `L = 16` | Square it: -4 × -4 = 16. The forward pass is done. | Podnosimy do kwadratu: -4 × -4 = 16. Koniec przejścia w przód. |
| 4 | Strzałki odwracają kierunek, `L` dostaje 1 | Start from the result. L changes exactly as much as itself, so its gradient is 1. | Zaczynamy od wyniku. L zmienia się tak samo jak L, więc gradient wynosi 1. |
| 5 | Dwie krawędzie z `L` do `s`, każda niesie -4 | s was used twice. Each use sends -4, so s gets -8. | s użyto dwa razy. Każde użycie daje -4, więc s dostaje -8. |
| 6 | `z` dostaje -8, `a` dostaje -8 i licznik „1 z 2” | Addition passes the gradient on unchanged. a has to wait for one more contribution. | Dodawanie przekazuje gradient bez zmian. a czeka jeszcze na jeden wkład. |
| 7 | `a`: -8 + 24 = 16, `b`: -16 | Multiplication swaps the inputs: a gets -8 × -3 = 24, b gets -8 × 2 = -16. | Mnożenie zamienia wejścia miejscami: a dostaje -8 × -3 = 24, b dostaje -8 × 2 = -16. |
| 8 | `b.grad = -16` | b is a leaf, so it keeps its gradient. | b jest liściem, więc zatrzymuje gradient. |
| 9 | `a.grad = 16` | a keeps the sum of both routes: 16. | a zatrzymuje sumę z obu dróg: 16. |

Pozostałe ustawienia mają tę samą budowę: krok 0, po jednym kroku na operację, start od 1, potem po jednym kroku na
odwiedzony węzeł. Opis kroku powstaje z szablonu reguły i bieżących liczb.

Kolejność odwiedzania (wartości domyślne): „Shared input” `L, s, z, b, a`; „Two paths” `L, t, s, b, a`;
„One neuron” `L, d, t, v, b, u, w`. Wejścia bez śledzenia nie są odwiedzane.

**Kontrolki**

| Kontrolka EN / PL | Typ | Zakres, krok | Domyślnie |
|---|---|---|---|
| Expression / Wyrażenie | wybór jednego z trzech | jak wyżej | Shared input |
| `a`, `b` (dwa pierwsze ustawienia) | suwak z polem liczbowym | od -3 do 3, co 0.5 | 2, -3 |
| `w`, `x`, `b` (One neuron) | suwak z polem liczbowym | od -3 do 3, co 0.25 | 0.5, 1.5, -0.25 |
| `y` (One neuron) | suwak z polem liczbowym | od -1 do 1, co 0.25 | 1 |
| Track gradient / Śledź gradient (przy każdym wejściu) | przełącznik | tak, nie | tak. Dla `x` i `y` nie |
| Visit order / Kolejność odwiedzania (tylko Two paths) | wybór | Topological (LunarLearn) / Topologiczna (LunarLearn) · First reached (wrong on purpose) / Pierwszy napotkany (celowo błędna) | Topological |

**Reakcja na zmiany.**

- Suwak przelicza wszystkie wartości i zostawia numer kroku. Czytelnik może stać na ostatnim kroku i obserwować gradienty.
- Zmiana wyrażenia, śledzenia lub kolejności buduje graf od nowa i wraca do kroku 0.
- Wejście bez śledzenia traci krawędzie w przejściu wstecz i ma `.grad = None`. Kolejność odwiedzania się skraca.
- „First reached” odwiedza każdy węzeł raz, w kolejności przeszukiwania wszerz od wyniku, z rodzicami w kolejności argumentów.
  Wkład, który przychodzi do odwiedzonego już węzła, jest przekreślony i podpisany „arrived too late” / „przyszedł za późno”.
  Wynik błędny i poprawny stoją obok siebie.

**Wartości kontrolne** (policzone LunarLearn w float64 i wzorem analitycznym, tolerancja `1e-9`)

| Ustawienie | Wejścia | Forward | Gradienty |
|---|---|---|---|
| Shared input | `a=2, b=-3` | `z=-6, s=-4, L=16` | `s=-8, z=-8, b=-16, a=16` |
| Shared input | `a=-1.5, b=2.5` | `z=-3.75, s=-5.25, L=27.5625` | `s=-10.5, z=-10.5, b=15.75, a=-36.75` |
| Shared input | `a=2, b=-1` | `z=-2, s=0, L=0` | wszystkie 0 oprócz `L=1` |
| Two paths | `a=2, b=-3` | `s=-6, t=36, L=30` | `t=1, s=-11, b=-22, a=33` |
| Two paths, First reached | `a=2, b=-3` | jak wyżej | `b=2, a=-3` (celowo błędne, bez odpowiednika w bibliotece) |
| One neuron | domyślne | `u=0.75, v=0.5, t=0.46211715726, d=-0.53788284274, L=0.28931795251` | `d=t=-1.07576568548, v=u=b=-0.84603348455, w=-1.26905022682` |

**Do wypróbowania** (podpowiedzi pod rysunkiem)

- EN: Set `b` to -1. Why do all gradients vanish? / PL: Ustaw `b` na -1. Dlaczego wszystkie gradienty znikają?
- EN: One neuron: set `w`, `x` and `b` to 3 and `y` to -1. The loss is almost 4, yet the gradient is nearly zero. /
  PL: Jeden neuron: ustaw `w`, `x` i `b` na 3, a `y` na -1. Strata wynosi prawie 4, a gradient jest bliski zera.
- EN: Two paths: switch the visit order and compare `a`. / PL: Dwie drogi: zmień kolejność odwiedzania i porównaj `a`.

**Stany skrajne.** Gdy żadne wejście nie jest śledzone, po kroku forward pojawia się komunikat „Nothing to do: no input tracks
gradients.” / „Nie ma nic do zrobienia: żadne wejście nie śledzi gradientu.” W LunarLearn `backward()` kończy się wtedy
bez błędu. W zakresach suwaków nie występują `inf` ani `nan`. Układ węzłów nie zmienia się przy zmianie wartości.

**Wersja mobilna.** Graf biegnie z góry na dół: liście na górze, wynik na dole. Węzeł pokazuje nazwę, wartość i gradient,
a operację i licznik wkładów po dotknięciu oraz w opisie kroku. Krawędzie pokazują tylko wkłady bieżącego kroku.
Suwaki są pod grafem, a kod i lista kolejności w zwijanej sekcji.

**Dostępność.** Kolejność fokusu: wyrażenie, wejścia, pasek animacji, węzły w kolejności topologicznej. Węzeł na fokusie
czyta np. „s, result of add, value -4, gradient -8, complete”. Kierunek przejścia wskazują strzałki i słowa
„forward” / „backward”. Tabela danych: węzeł, operacja, rodzice, wartość, wkłady, gradient, `.grad`.

### AG-2. Pochodna i różnice skończone

- **Pytanie:** Can we trust a gradient without trusting the code? / Czy można ufać gradientowi, nie ufając kodowi?
- **Źródło danych:** liczone w przeglądarce. W float32 wynik każdej operacji jest zaokrąglany (`Math.fround`).
  Wartością odniesienia jest pochodna analityczna w float64.

**Co widać.** Dwa wykresy obok siebie.

- **Lewy, funkcja:** krzywa `f` na przedziale od -4 do 4, punkt `x`, styczna o nachyleniu z reguły analitycznej oraz sieczna
  przez punkty użyte do różnicy. Pod nim trzy liczby: pochodna z reguły, oszacowanie, błąd bezwzględny.
- **Prawy, błąd:** oś pozioma `h` od `1` do `1e-15`, oś pionowa błąd bezwzględny, obie logarytmiczne. Punkty dla wszystkich
  16 wartości `h`, wyróżniony punkt bieżący oraz znacznik „LunarLearn tests: h = 1e-6, float64” / „Testy LunarLearn: h = 1e-6,
  float64”. To jedyne miejsce na stronie, które podaje tę wartość domyślną. Dwa podpisane obszary:
  „truncation” / „obcięcie” przy dużym `h` i „rounding” / „zaokrąglenia” przy małym.

**Kroki animacji.** Animacja przesuwa `h` od `1` do `1e-15`, krok k ma `h = 10^-k`. `AG-2` nie ma widocznego paska z opisem kroku:
to samo mówią tekst S8, trzy liczby pod wykresem i podpisy obszarów. Opisy z tabeli dostaje tylko czytnik ekranu.

| Krok | Co się zmienia | Opis kroku EN | Opis kroku PL |
|---|---|---|---|
| 0 | Sieczna wyraźnie odbiega od stycznej | h = 1. The two points are far apart, so the line misses the curve's slope. | h = 1. Punkty są daleko od siebie, więc prosta nie oddaje nachylenia krzywej. |
| 1–5 | Sieczna zbliża się do stycznej, błąd spada | Each step makes h 10 times smaller and the error about 100 times smaller. | Każdy krok zmniejsza h 10 razy, a błąd około 100 razy. |
| 6 | Punkt przy znaczniku testów | h = 1e-6. The error is the smallest of all 16 steps. | h = 1e-6. Błąd jest najmniejszy ze wszystkich 16 kroków. |
| 7–15 | Błąd nieregularnie rośnie | Both results now share almost all digits. The difference is mostly rounding error. | Oba wyniki mają teraz prawie same wspólne cyfry. Różnica to głównie błąd zaokrągleń. |

Opisy kroków 1–15 dotyczą ustawień domyślnych. Dla innych ustawień opis podaje `h`, oszacowanie i błąd oraz mówi,
czy błąd zmalał, czy wzrósł względem poprzedniego kroku.

**Kontrolki**

| Kontrolka EN / PL | Typ | Zakres, krok | Domyślnie |
|---|---|---|---|
| Function / Funkcja | wybór | `tanh`, `sigmoid`, `exp`, `x * x * x`, `relu` | `tanh` |
| Point `x` / Punkt `x` | suwak z polem liczbowym | od -3 do 3, co 0.1 | 0.5 |
| Step `h` / Krok `h` | suwak wykładnika | od `1` do `1e-15`, co rząd wielkości | `1` (krok 0) |
| Precision / Precyzja | wybór | float64, float32 | float64 |
| Formula / Wzór | wybór | Central / Centralny: `(f(x+h) - f(x-h)) / 2h` · Forward / W przód: `(f(x+h) - f(x)) / h` | Central |

**Reakcja na zmiany.** Każda zmiana przelicza oba wykresy. Krzywa błędu zależy od funkcji, `x`, precyzji i wzoru. Suwak `h`
przesuwa tylko wyróżniony punkt i sieczną, i jest tożsamy z numerem kroku. Zmiana precyzji lub wzoru zostawia poprzednią
krzywą błędu jako przygaszone tło, żeby można było porównać obie. Osie prawego wykresu są stałe: od `1e-17` do `10`.
Powód stałych osi: zmiany mają wyglądać tak samo duże w każdym ustawieniu.

**Wartości kontrolne**

Pochodne w `x = 0.5`, zgodne z `backward()` w LunarLearn w float64 (tolerancja `1e-12`): `tanh` 0.7864477329659274,
`sigmoid` 0.2350037122015945, `exp` 1.6487212707001282, `x * x * x` 0.75, `relu` 1.

Błąd dla `tanh`, `x = 0.5` (policzony w NumPy):

| `h` | float64, centralny | float64, w przód | float32, centralny |
|---|---|---|---|
| `1e-1` | 9.45e-04 | 3.71e-02 | 9.45e-04 |
| `1e-2` | 9.42e-06 | 3.64e-03 | 7.66e-06 |
| `1e-3` | 9.42e-08 | 3.64e-04 | 5.69e-06 |
| `1e-4` | 9.42e-10 | 3.63e-05 | 1.85e-04 |
| `1e-6` | 1.49e-12 | 3.63e-07 | 1.82e-02 |
| `1e-8` | 1.75e-09 | 1.75e-09 | 7.86e-01 |
| `1e-12` | 2.13e-05 | 2.13e-05 | 7.86e-01 |

Test porównuje z tolerancją 1% tylko wartości float64, w których przeważa obcięcie: centralny dla `h ≥ 1e-4` i w przód
dla `h ≥ 1e-6`. Pozostałe zależą od ostatnich bitów funkcji matematycznych przeglądarki, więc test sprawdza tylko, czy błąd
nie przekracza 10-krotności oszacowania z W3. Dla wzoru w przód obcięcie wynosi `h/2 · |f''(x)|`, a zaokrąglenia
`2ε|f(x)| / h`. W float32 dla `x = 0.5` i `h ≤ 1e-8` oszacowanie pochodnej wynosi dokładnie 0, bo `x + h` zaokrągla się do `x`.

**Do wypróbowania**

- EN: Choose `relu` and `x = 0`. The estimate says 0.5 for every `h`, the rule says 0. Which one is right? At a kink there
  is no derivative, and the library has to pick a value. Tests avoid such points. /
  PL: Wybierz `relu` i `x = 0`. Oszacowanie daje 0.5 dla każdego `h`, a reguła 0. Kto ma rację? W miejscu załamania pochodna
  nie istnieje i biblioteka musi wybrać wartość. Testy omijają takie punkty.
- EN: Switch to float32 and find the best `h`. / PL: Przełącz na float32 i znajdź najlepsze `h`.

**Stany skrajne.** Błąd równy dokładnie 0 (np. `relu` dla `x = 1`) trafia na dolną krawędź wykresu z podpisem „0”. Gdy sieczna
wychodzi poza lewy wykres, jest przycięta do jego granic. `exp(4)` ustala górny zakres osi dla `exp`, a każda funkcja ma własny,
stały zakres osi pionowej.

**Wersja mobilna.** Wykresy stoją jeden pod drugim, najpierw błąd, potem funkcja. Suwak `h` jest między nimi. Dotknięcie punktu
na wykresie błędu ustawia `h`.

**Dostępność.** Suwak `h` czyta wartość słownie, np. „1e-6, estimate 0.7864477330, error 1.5e-12”. Tabela danych ma 16 wierszy:
`h`, oszacowanie, błąd. Styczna i sieczna różnią się stylem linii i mają podpisy.

### AG-3. Broadcasting i suma wstecz

- **Pytanie:** Why does a gradient have to shrink back? / Dlaczego gradient musi się skurczyć?
- **Źródło danych:** liczone w przeglądarce. Algorytm odpowiada `elementwise_op` i `unbroadcast`.

**Co widać.** Trzy siatki liczb: lewy argument, prawy argument, wynik. Nad każdą stoi kształt. Kształty są też wypisane
jeden pod drugim, wyrównane do prawej, z zaznaczonymi osiami, które zostaną powielone. Kopie wartości mają inny wzór tła
niż oryginał i podpis „copy” / „kopia”. W przejściu wstecz w tym samym miejscu pojawia się siatka wkładów w kształcie
wyniku, a pod nią gradient w kształcie wejścia.

**Ustawienia kształtów**

| Ustawienie | Lewy argument `x` | Prawy argument `c` |
|---|---|---|
| `(2, 3)` and `(3,)` | `[[1, 2, 3], [4, 5, 6]]` | `[10, 20, 30]` |
| `(2, 3)` and `(2, 1)` | `[[1, 2, 3], [4, 5, 6]]` | `[[10], [20]]` |
| `(2, 3)` and `()` | `[[1, 2, 3], [4, 5, 6]]` | `10` |
| `(2, 1)` and `(1, 3)` | `[[1], [2]]` | `[[10, 20, 30]]` |

**Kroki animacji** (ustawienia domyślne)

| Krok | Co się zmienia | Opis kroku EN | Opis kroku PL |
|---|---|---|---|
| 0 | Kształty wyrównane do prawej | Compare shapes from the right. Missing axes count as 1. | Porównujemy kształty od prawej. Brakujące osie liczą się jako 1. |
| 1 | Wektor `c` powiela się na drugi wiersz | c is copied into 2 rows. No memory is used for that, it only looks this way. | c powiela się na 2 wiersze. Nie zajmuje to pamięci, tylko tak wygląda. |
| 2 | Wypełnia się siatka wyniku | Multiply cell by cell. | Mnożymy komórka po komórce. |
| 3 | Suma wyniku: `L = 460` | Add everything up: L = 460. | Sumujemy wszystko: L = 460. |
| 4 | Siatka jedynek w kształcie wyniku | Backward: the sum passes 1 to every cell. | Backward: suma przekazuje 1 każdej komórce. |
| 5 | Siatka wkładów `1 × x` w kształcie `(2, 3)` | Each cell sends c its contribution: 1 × x. The shape is still (2, 3). | Każda komórka wysyła do c swój wkład: 1 × x. Kształt to wciąż (2, 3). |
| 6 | Wiersze zsuwają się i sumują | Both rows came from the same numbers, so add them. | Oba wiersze pochodzą od tych samych liczb, więc je dodajemy. |
| 7 | `c.grad = [5, 7, 9]` | The gradient has the shape of c again: (3,). | Gradient ma znowu kształt c: (3,). |

**Kontrolki**

| Kontrolka EN / PL | Typ | Zakres, krok | Domyślnie |
|---|---|---|---|
| Shapes / Kształty | wybór | cztery ustawienia z tabeli | `(2, 3)` and `(3,)` |
| Operation / Operacja | wybór | `x * c`, `x + c` | `x * c` |
| Show gradient of / Pokaż gradient | wybór | `x`, `c` | `c` |

**Reakcja na zmiany.** Zmiana kształtów lub operacji wraca do kroku 0. Zmiana argumentu zostawia numer kroku i podmienia siatki
kroków 5–7. Dla argumentu, który nie był powielany, krok 6 mówi „Nothing was copied, so there is nothing to sum.” /
„Nic nie było powielane, więc nie ma czego sumować.” Dla `(2, 3)` i `()` krok 6 sumuje najpierw wiersze, potem kolumny,
bo `unbroadcast` usuwa dodatkowe osie po kolei. Przy `x + c` wkładem w kroku 5 jest samo 1, bez mnożenia.

**Wartości kontrolne** (policzone LunarLearn, dokładna równość)

| Kształty | Operacja | `L` | `x.grad` | `c.grad` |
|---|---|---|---|---|
| `(2, 3)`, `(3,)` | `*` | 460 | `[[10, 20, 30], [10, 20, 30]]` | `[5, 7, 9]` |
| `(2, 3)`, `(3,)` | `+` | 141 | same jedynki | `[2, 2, 2]` |
| `(2, 3)`, `(2, 1)` | `*` | 360 | `[[10, 10, 10], [20, 20, 20]]` | `[[6], [15]]` |
| `(2, 3)`, `(2, 1)` | `+` | 111 | same jedynki | `[[3], [3]]` |
| `(2, 3)`, `()` | `*` | 210 | same dziesiątki | `21` |
| `(2, 3)`, `()` | `+` | 81 | same jedynki | `6` |
| `(2, 1)`, `(1, 3)` | `*` | 180 | `[[60], [60]]` | `[[3, 3, 3]]` |
| `(2, 1)`, `(1, 3)` | `+` | 129 | `[[3], [3]]` | `[[2, 2, 2]]` |

**Do wypróbowania**

- EN: Switch to `x + c`. Why is every number in `c.grad` equal to the number of copies? /
  PL: Przełącz na `x + c`. Dlaczego każda liczba w `c.grad` jest równa liczbie kopii?

**Stany skrajne.** Brak. Wszystkie ustawienia są poprawnymi parami kształtów, a liczby są małe i całkowite.

**Wersja mobilna.** Siatki stoją jedna pod drugą. Widoczne są tylko te, których dotyczy krok: w przód argumenty i wynik,
wstecz wkłady i gradient. Siatka 2×3 mieści się na szerokości 320 px bez przewijania.

**Dostępność.** Każda siatka jest tabelą z nagłówkami wierszy i kolumn. Kopię oznacza wzór tła i słowo „copy” w tekście
komórki dla czytnika. Krok 6 czyta działanie, np. „1 + 4 = 5, 2 + 5 = 7, 3 + 6 = 9”.

### AG-4. Co się dzieje bez `zero_grad()`

- **Pytanie:** What if the old gradient stays? / Co się stanie, gdy stary gradient zostanie?
- **Źródło danych:** liczone w przeglądarce. Spadek gradientowy dla `L = w²` w dwóch wersjach pętli z `C7`.

**Co widać.** U góry dwie kolumny: „With zero_grad()” / „Z zero_grad()” i „Without” / „Bez”. Każda pokazuje działanie
`.grad = poprzedni + nowy` jako dwa odcinki jednego paska ze znakiem i liczbami oraz wagę `w`. Pod nimi wspólny wykres:
numer kroku od 0 do 30 na osi poziomej, `w` na pionowej, linia minimum `w = 0` i dwie serie rozróżnione stylem linii,
znacznikiem i podpisem na końcu.

**Kroki animacji.** Krok t to jedna iteracja pętli w obu wersjach. Wykres rysuje się do bieżącego kroku.

| Krok | Co się zmienia | Opis kroku EN | Opis kroku PL |
|---|---|---|---|
| 0 | Punkt startowy `w = 3` w obu seriach | Both runs start at w = 3. The minimum is at 0. | Oba przebiegi startują z w = 3. Minimum jest w 0. |
| 1 | Obie wagi: 2.4 | The first step is identical. There is no old gradient yet. | Pierwszy krok jest identyczny. Nie ma jeszcze starego gradientu. |
| 2 | 1.92 i 1.32, pasek „bez”: 6 + 4.8 | Without clearing, the old 6 is added to the new 4.8. The step is more than twice as long. | Bez czyszczenia stare 6 dodaje się do nowego 4.8. Krok jest ponad dwa razy dłuższy. |
| 3 | 1.536 i -0.024 | The run without clearing flies past the minimum. | Przebieg bez czyszczenia mija minimum. |
| 4–30 | Jedna seria zbliża się do 0, druga oscyluje | With clearing, w shrinks by 20% per step. Without it, w keeps swinging. | Z czyszczeniem w maleje o 20% na krok. Bez niego w cały czas się waha. |

Opisy podają liczby dla ustawień domyślnych i powstają z szablonu. Dla `lr > 0.5` opis kroku 1 mówi także, że wersja
z czyszczeniem przeskakuje na drugą stronę minimum.

**Kontrolki**

| Kontrolka EN / PL | Typ | Zakres, krok | Domyślnie |
|---|---|---|---|
| Learning rate / Krok uczenia | suwak z polem liczbowym | od 0.01 do 1, co 0.01 | 0.1 |
| Start `w` / Początkowe `w` | suwak z polem liczbowym | od -5 do 5, co 0.5 | 3 |

**Reakcja na zmiany.** Suwak przelicza oba przebiegi i zostawia numer kroku. Oś pionowa obejmuje obie serie przy bieżących
ustawieniach i jest symetryczna względem 0, żeby minimum zawsze leżało w środku.

**Wartości kontrolne** (policzone LunarLearn w float64, potwierdzone wzorem W4, tolerancja `1e-9` przed zaokrągleniem;
w tabeli 4 cyfry po kropce)

| `lr` | Wersja | `w` w krokach 0–5 | `.grad` w krokach 1–5 | `w` w kroku 30 |
|---|---|---|---|---|
| 0.1 | z `zero_grad()` | 3, 2.4, 1.92, 1.536, 1.2288, 0.983 | 6, 4.8, 3.84, 3.072, 2.4576 | 0.0037 |
| 0.1 | bez | 3, 2.4, 1.32, -0.024, -1.3632, -2.4298 | 6, 10.8, 13.44, 13.392, 10.6656 | 1.1441 |
| 0.5 | z `zero_grad()` | 3, 0, 0, 0, 0, 0 | 6, 0, 0, 0, 0 | 0 |
| 0.5 | bez | 3, 0, -3, -3, 0, 3 | 6, 6, 0, -6, -6 | 3 |
| 1 | z `zero_grad()` | 3, -3, 3, -3, 3, -3 | 6, -6, 6, -6, 6 | 3 |
| 1 | bez | 3, -3, -3, 3, 3, -3 | 6, 0, -6, 0, 6 | -3 |

**Do wypróbowania**

- EN: Set the learning rate to 0.5. Why does one run finish in a single step? / PL: Ustaw krok uczenia 0.5. Dlaczego jeden
  przebieg kończy się po jednym kroku?
- EN: Set it to 1. Now even the correct loop never settles. / PL: Ustaw 1. Teraz nawet poprawna pętla nie osiada.

**Stany skrajne.** Dla `w = 0` obie serie leżą na linii minimum, a opis mówi, że gradient wynosi 0. Dla `lr = 1` obie wersje
oscylują, co potwierdza wzór W4.

**Wersja mobilna.** Wykres na górze, pod nim dwie kolumny z samymi liczbami i krótszym paskiem. Podpisy serii są nad wykresem.

**Dostępność.** Tabela danych: krok, `w` i `.grad` dla obu wersji. Opis alternatywny wykresu, np. „With zero_grad the weight
falls from 3 to 0.0037 in 30 steps. Without it, the weight keeps oscillating.” powstaje z bieżących wartości.

## 7. Kod w repo

Ścieżki sprawdzone 2026-12-25. Na stronie odnośnik prowadzi do pliku i podaje symbol. Kolumna z testem jest dla nas.

| Co tłumaczy podstrona | Plik | Symbol | Test |
|---|---|---|---|
| Pola tensora: `grad_fn`, `_prev`, `_backward`, `is_leaf` | `lunarlearn/core/tensor/tensor.py` | `Tensor.__init__` | `tests/core/tensor/test_tensor.py` · `test_binary_operation_builds_graph_and_backpropagates` |
| Zapis reguły w wyniku | `lunarlearn/core/tensor/ops.py` | `_record_backward`, `_parents` | `tests/core/tensor/test_tensor.py` · `test_requires_grad_toggle_and_propagation` |
| Reguły lokalne | `lunarlearn/core/tensor/ops.py` | `elementwise_op`, `unary_op`, `_multiply_impl`, `_matmul_impl`, `_sum_impl` | `tests/core/test_ops_a.py` · `test_backward`, `test_backward_finite_differences` |
| Start i przebieg backward | `lunarlearn/core/tensor/tensor.py` | `Tensor.backward`, `Tensor._backpropagate`, `Tensor._parent_grads` | `tests/core/tensor/test_tensor.py` · `test_backward_accumulates_direct_and_indirect_paths` |
| Porządek topologiczny | `lunarlearn/core/tensor/tensor.py` | `Tensor._topological_order` | `tests/core/tensor/test_tensor.py` · `test_backward_through_5000_operations` |
| Sumowanie wkładów | `lunarlearn/core/tensor/tensor.py` | `Tensor._accumulate_grad` | `tests/core/tensor/test_tensor.py` · `test_backward_accumulates_shared_leaf_contributions` |
| Suma po broadcastingu | `lunarlearn/core/tensor/utils.py` | `unbroadcast` | `tests/core/tensor/test_utils.py` · `test_unbroadcast_matches_adjoint_of_torch_broadcast` |
| Zachowane gradienty i czyszczenie | `lunarlearn/core/tensor/tensor.py` | `Tensor.retain_grad`, `Tensor.zero_grad` | `tests/core/tensor/test_tensor.py` · `test_retain_grad_preserves_only_requested_intermediate_gradients`, `test_zero_grad_clears_accumulated_gradient` |
| Wyłączenie zapisu grafu | `lunarlearn/core/backend/backend.py` | `no_grad` | `tests/core/tensor/test_tensor.py` · `test_tensor_creation_obeys_no_grad` |
| Różnice skończone | `tests/helpers/__init__.py` | `numeric_grad`, `check_grad` | `tests/helpers/test_helpers.py` |

## 8. Ograniczenia

| Wpis w STATUS.md | Znaczenie dla podstrony |
|---|---|
| K-014 (zamrożone), D-008 | S9, brak pochodnych drugiego rzędu |
| D-060 | S9, autograd tylko dla liczb rzeczywistych. `requires_grad=True` dla tensora zespolonego daje `ValueError`, a `backward` przez wynik zespolony `RuntimeError`. |
| `Tensor.backward(retain_graph=False)` | S7 i `C6`. Drugie `backward()` na zwolnionym grafie daje `RuntimeError`, tak jak dla `s * s` w PyTorchu. |

Podstrona nie pokazuje przełączania na GPU, bo to temat `cpu-gpu`. Naprawione błędy biblioteki nie są treścią strony.

## 9. Sloty i braki

Podstrona nie używa slotów. Jest kompletna bez danych z LunarLearn.

- [BRAK: publiczne linki do plików z §7 | decyzja, czy linki prowadzą do gałęzi `main`, czy do tagu wydania | F9]
- [BRAK: opis gradientu gradientu i przykład `ops.grad` w S9 | nowa funkcja autogradu, potem podstrona `second-order` | F8]
- [BRAK: test strony porównujący `AG-1`–`AG-4` i wyciągi `C3` z biblioteką | sesja B1 | brak zadania]

## 10. Lista odbioru

- [x] Każdy przykład kodu ma stan, a uruchomione przykłady dają podany wynik.
- [x] Wartości kontrolne policzono biblioteką i potwierdzono wzorem lub drugą metodą.
- [x] Bloki EN i PL podają te same fakty.
- [x] Teksty na stronę nie zawierają commitów, historii prac ani identyfikatorów specyfikacji.
- [x] Każda wizualizacja ma wszystkie pola z szablonu.
- [x] Pliki i symbole z §7 istnieją w repo.
- [x] Stan modułów zgadza się ze STATUS.md, a braki mają trzy części.
- [x] README: mapa, rejestr slotów i status sesji są aktualne.
