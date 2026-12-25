# Szablon specyfikacji podstrony

Jak używać: skopiuj blok poniżej do `docs/website/pages/<slug>.md` i wypełnij. Wzorzec wypełnienia:
`pages/autograd.md`. Zasady wspólne (języki, sterowanie, mobile, dostępność, sloty) są w `README.md` §3–§5,
a uwagi do wyglądu w `design-notes.md`. W specyfikacji opisuj tylko to, co jest szczególne dla podstrony, oraz odstępstwa od zasad wspólnych.

Wskazówki w `<nawiasach>` usuń. Sekcji nie pomijaj. Jeśli nie ma treści, wpisz „Brak” i powód.

````markdown
# <Tytuł EN> / <Tytuł PL>

| | |
|---|---|
| Slug · prefiks | `<slug>` · `<XX>` |
| Stan specyfikacji | <szkic / treść gotowa / design gotowy / zbudowana / dane kompletne> |
| Stan biblioteki (tylko dla nas) | <zweryfikowane / niezweryfikowane / planowane> |
| Moduły i poziom | <`ścieżka` — L0–L5 ze STATUS.md §3> |
| Sprawdzone | <data, przykłady i wartości kontrolne z tego dnia. Bez ID commitów> |
| Przed · po | <podstrony, które warto przeczytać wcześniej i później> |

## 1. Cel

**Po lekturze czytelnik umie:** <3–5 umiejętności, które da się sprawdzić>

**Wymagana wiedza** (pole wewnętrzne, bez ramki na stronie): <co musi znać i która sekcja odsyła do podstrony, która to tłumaczy>

**Najważniejsza myśl:** <jedno zdanie>

## 2. Układ podstrony

| Kolejność | Sekcja | Nazwa w spisie EN / PL | Wizualizacja | Kod |
|---|---|---|---|---|
| S0 | <nagłówek i wstęp> | | | |
| S1 | | | `<XX-1>` | `C1` |

Identyfikatory `S…`, `C…`, `W…` i `<XX>-…` służą tylko specyfikacji. Nie pojawiają się na stronie.

<Co jest widoczne na pierwszym ekranie. Co można zwinąć.>

## 3. Treść

<Każda sekcja z §2 ma blok EN i blok PL z tymi samymi faktami. Zacznij od pytania lub problemu.
Pisz o tym, jak mechanizm działa. Bez historii prac, naprawionych błędów, planów i ID commitów.>

### S0. <Nagłówek EN> / <Nagłówek PL>

**EN**

<tekst>

**PL**

<tekst>

## 4. Wzory

<Każdy wzór: ID, zapis, znaczenie symboli, przykład liczbowy, sekcja, w której się pojawia.>

### W1. <nazwa>

## 5. Przykłady kodu

<Kod po angielsku, samodzielny, do skopiowania. Przy każdym stan (tylko dla nas): „uruchomiony” z wynikiem albo „niezweryfikowany”
bez wyniku. Przy wyciągu z repo podaj plik i symbol.>

### C1. <nazwa>

Stan: <…>

## 6. Wizualizacje

<Dla każdej wizualizacji wszystkie pola poniżej.>

### <XX-1>. <nazwa>

- **Pytanie:** <EN> / <PL>
- **Źródło danych:** <liczone w przeglądarce / wygenerowane z LunarLearn (slot) / schemat>
  <algorytm lub format danych>

**Co widać.** <elementy, układ, podpisy, jednostki osi>

**Kroki animacji**

| Krok | Co się zmienia | Opis kroku EN | Opis kroku PL |
|---|---|---|---|

**Kontrolki**

| Kontrolka EN / PL | Typ | Zakres, krok | Domyślnie |
|---|---|---|---|

**Reakcja na zmiany.** <co się przelicza, co dzieje się z numerem kroku, co z osiami>

**Wartości kontrolne.** <wejście → oczekiwany wynik, tolerancja, skąd pochodzi>

**Stany skrajne.** <zero, inf, NaN, wartości na końcach zakresu>

**Wersja mobilna.** <różnice wobec README §4.3>

**Dostępność.** <różnice wobec README §4.4: kolejność fokusu, tabela danych, opis alternatywny>

## 7. Kod w repo

| Co tłumaczy podstrona | Plik | Symbol | Test |
|---|---|---|---|

## 8. Ograniczenia

<Otwarte K i decyzje D, które wpływają na treść. Naprawione błędy nie są treścią strony. Bez sugerowania, że coś działa, jeśli nie jest sprawdzone.>

## 9. Sloty i braki

<Sloty: nazwa, format pola `data`, jednostki. Braki: [BRAK: co | skąd to wziąć | zadanie z PLAN.md].>

## 10. Lista odbioru

- [ ] Każdy przykład kodu ma stan, a uruchomione przykłady dają podany wynik.
- [ ] Wartości kontrolne policzono biblioteką i potwierdzono wzorem lub drugą metodą.
- [ ] Bloki EN i PL podają te same fakty.
- [ ] Teksty na stronę nie zawierają commitów, historii prac ani identyfikatorów specyfikacji.
- [ ] Żadna informacja nie pojawia się na ekranie dwa razy (`design-notes.md` §3).
- [ ] Każda wizualizacja ma wszystkie pola z §6.
- [ ] Pliki i symbole z §7 istnieją w repo.
- [ ] Stan modułów zgadza się ze STATUS.md, a braki mają trzy części.
- [ ] README: mapa, rejestr slotów i status sesji są aktualne.
````
