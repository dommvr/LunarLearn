# Uwagi do wyglądu strony

Dla osoby lub agenta, który robi makiety i buduje stronę. Plik mówi, co usunąć, czego unikać i czym strona ma się wyróżniać.
Nie ustala kolorów, czcionek ani odstępów. Zawartość podstron opisują specyfikacje w `pages/`, a zasady wspólne `README.md`.

Uwagi z 2026-12-25 dotyczą makiet `autograd` (`pages/ag-prev/01`–`11`, pliki lokalne, poza repo). Obowiązują na każdej
podstronie i w obu językach, nawet jeśli element zaznaczono tylko na jednym obrazku.

## 1. Zasada nadrzędna

**Treść jest najważniejsza. Każdy inny napis musi zasłużyć na miejsce.** Czytelnik przychodzi zrozumieć mechanizm, więc na ekranie
zostaje to, co go tłumaczy, pozwala nim sterować albo prowadzi dalej.

Przy każdym elemencie pytamy:

1. Co czytelnik straci, gdy to zniknie? Jeśli nic, usuwamy.
2. Czy ta informacja jest już gdzieś na tym ekranie? Jeśli tak, zostaje w jednym miejscu, najbliżej rzeczy, której dotyczy.
3. Czy to informacja dla czytelnika, czy dla nas? Commity, identyfikatory, stan modułu i status testu są dla nas.

Mniej napisów nie oznacza mniej wyjaśnień. Usuwamy etykiety i powtórzenia, a nie akapity, które tłumaczą mechanizm.

## 2. Do zmiany: zaznaczone przez właściciela

Te punkty są wiążące.

| Obrazek | Element | Decyzja |
|---|---|---|
| 01 | „GitHub ↗” w nagłówku | Samo logo GitHuba jako odnośnik, bez napisu i strzałki. Nazwa dostępna: „GitHub repository” / „Repozytorium na GitHubie”. |
| 01, 04 | Ścieżka „Podstawy > Autograd” nad tytułem | Usunąć. Grupę wskazuje podświetlenie w menu. Na 04 zostaje samo „Graf obliczeń”. |
| 01 | Plakietka „Zweryfikowane” | Usunąć, razem z całym systemem plakietek (README §3.2). |
| 01 | Ramka „Wymagana wiedza” pod spisem | Usunąć. Do `tensor` prowadzi odnośnik w zdaniu, w którym czytelnik go potrzebuje. |
| 01–03 | „Uruchomiono na 7dc109a” i każdy inny ID commita | Usunąć. Strona nie wyświetla commitów. |
| 01 | Przycisk „Kopiuj” nad wynikiem | Przenieść do prawego górnego rogu części z kodem, bo kopiuje kod. Wystarczy sama ikona, jak na 03. |
| 02 | „AUTOGRAD / 01” nad nagłówkiem | Usunąć przy każdej sekcji. Sekcja zaczyna się od nagłówka. |
| 02 | Zwinięty czarny pasek „C2 / Co zapisuje wynik” | Usunąć pasek. Krótki kod jest od razu widoczny w takim samym bloku jak pierwszy przykład, bez oznaczenia „C2”. |
| 03 | „G oznacza gradient wyniku.” | „G - gradient wyniku”, w EN „G - gradient of the output”. |
| 03 | „Wyciąg z” i commit w nagłówku kodu | Zostaje plik i symbol: `lunarlearn/core/tensor/ops.py` · `_multiply_impl`. |
| 03 | Stały podgląd kodu `multiply` | Podgląd zmienia się razem z wybranym wierszem tabeli. Wyciągi i zachowanie: `pages/autograd.md`, S2 i `C3`. |
| 04 | Numery „03 04 05” pod paskami | Usunąć. Paski zostają jako odnośniki do trzech sekcji. |
| 04 | „Spis treści” w rogu | Usunąć. |
| 04 | „AG-1” przy tytule wizualizacji | Usunąć przy każdej wizualizacji. W nagłówku stoi samo pytanie. |
| 04 | „Liczone w przeglądarce. Sprawdzone z LunarLearn…” | Usunąć. Kiedy źródło jednak podajemy: README §3.2. |
| 09 | Pasek „h = 1e-6. Tej wartości używają testy LunarLearn.” | Usunąć. Domyślne `h` podaje tylko znacznik na wykresie. |
| 10 | Cała podstrona „Trzy błędy, które naprawdę tu były” | Usunąć, także ze spisu. Strona tłumaczy, jak działa biblioteka, a nie jak powstawała. |

## 3. Wynika z tych samych uwag

Na makietach jest więcej miejsc tego samego rodzaju. Te punkty są już wpisane do specyfikacji.

| Obrazek | Problem | Zmiana |
|---|---|---|
| 01 | Wynik programu stoi dwa razy: `16.0 16.0 -16.0` i lista z tymi samymi liczbami | Zostaje jeden wynik, taki jak wypisał program |
| 04–07 | Kierunek jest napisany dwa razy: „Wstecz ←” u góry i „backward” przy opisie kroku | Zostaje słowo przy opisie kroku. Kierunek pokazują też strzałki na grafie |
| 04 | `Tensor.backward ↗` jest pod tekstem („Kod w repo”) i w stopce rysunku | Zostaje odnośnik pod rysunkiem |
| 04–09 | „Początek” i „krok wstecz” mają tę samą ikonę | Dwie różne ikony |
| 02–10 | Kropka, przecinek i dwukropek wpadają w tło kodu, np. `z = a * b.` | Znak interpunkcyjny stoi poza tłem kodu. W kodzie kropka coś znaczy, więc tu myli |
| 06 | Tekst mówi „Two paths”, a kontrolka „Dwie drogi” | W tekście ta sama nazwa co na kontrolce |
| 02, 04 | „Graf obliczeń” to nazwa sekcji S1 w spisie i zarazem nazwa widoku S3–S5 | S1 nazywa się w spisie „Co pamięta wynik” / „What a result keeps” |
| 11 | „Plan przewiduje to na koniec projektu” | Usunięte, bo to plan prac, a nie działanie biblioteki |

## 4. Przyjęte propozycje

Nie były zaznaczone na obrazkach. Właściciel przyjął je 2026-12-25, więc są tak samo wiążące jak §2.

| Nr | Obrazek | Zmiana | Powód |
|---|---|---|---|
| P1 | 01–11 | Spis sekcji bez numerów 00–10, lista ograniczeń bez kółek 01–03 | Po usunięciu „AUTOGRAD / 01” te numery do niczego nie odsyłają. Numer zostaje tam, gdzie liczy się kolejność, np. „Krok 3 / 9”. |
| P2 | 01 | Zamiast powierzchni 3D graf wyrażenia z pierwszego przykładu (`z`, `s`, `L`) | Powierzchnia i zejście w dolinę pokazują optymalizator, a nie autograd. Graf od razu mówi, o czym jest podstrona. |
| P3 | 01–11 | Bez gwiazdek w logo i na rysunkach, bez kropkowanego tła pod grafem | Gwiazdki kojarzą się dziś z przyciskiem „AI”. Kropki udają obszar roboczy i zagęszczają rysunek. |
| P4 | 02 | Pola `grad_fn`, `_prev`, `_backward` jako zwykła lista zamiast trzech kart | Trzy krótkie definicje nie potrzebują ramek, a lista czyta się szybciej. |
| P5 | 03 | Gradient dla `a` i dla `b` w osobnych kolumnach | Kropka w `G · -G` wygląda jak mnożenie. |
| P6 | 11 | „Czytaj dalej” jako dwa odnośniki z jednym zdaniem zamiast dwóch dużych kafli | Kafle są najmocniejszym elementem ekranu, choć nie niosą treści. |

## 5. Czego unikać: rzeczy kojarzone z AI slopem

Każda z tych rzeczy bywa uzasadniona. Problem powstaje, gdy trafia na stronę z przyzwyczajenia i strona wygląda jak tysiąc innych.

### Układ i elementy

| Unikaj | Zamiast tego |
|---|---|
| Mała etykieta wersalikami nad każdym nagłówkiem („AUTOGRAD / 02”, „NA TEJ STRONIE”) | Sam nagłówek, napisany zwykłymi literami |
| Numery 01, 02, 03 przy rzeczach, które nie mają kolejności | Numer tylko przy krokach |
| Pigułki i plakietki przy tytułach: status, wersja, kategoria, „New” | Zdanie w tekście, jeśli to ważne dla czytelnika |
| Trzy równe karty w rzędzie, każda z tytułem i jednym zdaniem | Lista, tabela albo zwykły akapit |
| Karta w karcie, ramka wokół każdej grupy | Odstęp i wyrównanie. Ramka oznacza jedną rzecz: obszar, którym się steruje |
| Wszystko tak samo zaokrąglone i tak samo ważne | Jeden główny element na ekranie, reszta spokojna |
| Ten sam schemat każdej sekcji: nagłówek, dwa zdania, duża karta | Układ wynikający z treści. Czasem sam tekst, czasem rysunek na całą szerokość |
| Duże kafle „co dalej” i powtarzane przyciski zachęty | Zwykły odnośnik na końcu tekstu |

### Obraz i ruch

| Unikaj | Zamiast tego |
|---|---|
| Fioletowo-niebieskie gradienty, poświaty, rozmyte plamy, szkło | Spokojne tło. Kolor niesie znaczenie, np. kierunek przejścia albo wybrany element |
| Gwiazdki, iskry, mózgi, świecące sieci, robot | Rysunek mechanizmu z tej podstrony |
| Ozdobna grafika 3D na początku | Obiekt, na którym czytelnik będzie pracował |
| Ikona przy każdym napisie, emoji jako ikona | Ikona tylko tam, gdzie zastępuje słowo: kopiowanie, odtwarzanie, GitHub |
| Każde słowo techniczne w kolorowej pigułce, także zwykłe liczby | Wyróżnienie dla nazw i wyrażeń z kodu. Liczba w zdaniu zostaje zwykłą liczbą |
| Elementy wjeżdżające przy przewijaniu, pulsowanie, powiększanie kart po najechaniu | Ruch tylko wtedy, gdy pokazuje zmianę stanu, np. gradient przechodzący krawędzią |

### Tekst

| Unikaj | Zamiast tego |
|---|---|
| „Zanurz się”, „odkryj moc”, „bez wysiłku”; „dive in”, „unlock”, „seamless”, „powerful” | Powiedz, co się dzieje i z jaką liczbą |
| „To nie jest tylko X, to Y” / „It's not just X, it's Y” | Samo Y |
| Trójki przymiotników i trójki krótkich zdań dla rytmu | Tyle elementów, ile jest naprawdę |
| Zdanie, które zapowiada następne albo streszcza akapit | Od razu treść |
| Podpis, który opisuje to, co widać | Podpis, który mówi, na co zwrócić uwagę, albo brak podpisu |
| Informacja o tym, że strona jest rzetelna („sprawdzone”, „uruchomione”, „prawdziwe dane”) | Podstrona `testing`, na której można sprawdzić to samemu |
| Liczby na pokaz: liczba testów, warstw, plików | Liczba, z której czytelnik coś wywnioskuje |

## 6. Czym strona ma się wyróżniać

Wyróżnia ją to, co robi z treścią. Efekt, który utrudnia czytanie albo wydłuża drogę do rysunku, odpada.

- **Jeden przykład prowadzi przez całą podstronę.** W `autograd` to `a = 2`, `b = -3`. Czytelnik zna te liczby i widzi, co robi z nimi
  każda następna reguła. Nowy przykład pojawia się dopiero wtedy, gdy stary nie wystarcza.
- **Kod i rysunek są połączone.** Wybranie wiersza kodu zaznacza węzeł grafu i odwrotnie. Wybranie operacji w tabeli
  pokazuje jej prawdziwy kod z biblioteki. To główny wyróżnik strony: od rysunku do działającego kodu jest jeden ruch.
- **Najpierw przewidywanie, potem odpowiedź.** Pytania „Do wypróbowania” zachęcają, żeby zgadnąć wynik przed kliknięciem.
  Odpowiedź jest zwinięta.
- **Wolno zepsuć.** Zła kolejność odwiedzania, brak `zero_grad()` i za duży krok uczenia pokazują, po co jest dany element.
- **Każda podstrona ma własny główny obiekt.** Graf w `autograd`, przesuwane okno w `cnn`, macierz uwagi w `attention`. Wspólne są
  sterowanie i typografia, a pierwszy ekran zależy od tematu.
- **Puste miejsce jest dozwolone.** Krótka sekcja pozostaje krótka. Nie dokładamy karty ani grafiki, żeby wypełnić ekran.

Próba: gdyby zamienić nazwę LunarLearn na nazwę innej biblioteki albo aplikacji, czy ten ekran dalej by pasował? Jeśli tak,
za mało na nim samego mechanizmu.

## 7. Lista kontrolna makiety

- [ ] Nic z §2–§4 nie wróciło, także na podstronach, których właściciel jeszcze nie widział.
- [ ] Żadna informacja nie stoi na ekranie dwa razy.
- [ ] Nie ma commitów, identyfikatorów `S…`, `C…`, `AG-…`, statusów ani historii prac.
- [ ] Nad nagłówkami nie ma etykiet, ścieżek ani numerów.
- [ ] Na ekranie jest jeden główny element i widać go od razu.
- [ ] Wszystkie napisy pochodzą ze specyfikacji. Makieta niczego nie dopisuje.
- [ ] Wersje EN i PL mają te same elementy, a dłuższe polskie słowa mieszczą się bez skracania („wart.”, „bezwzgl.”).
- [ ] Usunięte napisy nie zabrały dostępności: ikony mają nazwy, a czytnik ekranu dostaje opis kroku (README §4.4).
- [ ] Przeszła próba z §6.
