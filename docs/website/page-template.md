# Szablon specyfikacji podstrony

Jak używać: skopiuj blok poniżej do `docs/website/pages/<slug>.md` i wypełnij. Wzorzec wypełnienia:
`pages/autograd.md`. Zasady wspólne (języki, sterowanie, mobile, dostępność, sloty) są w `README.md` §3–§5.
W specyfikacji opisuj tylko to, co jest szczególne dla podstrony, oraz odstępstwa od zasad wspólnych.

Wskazówki w `<nawiasach>` usuń. Sekcji nie pomijaj. Jeśli nie ma treści, wpisz „Brak” i powód.

````markdown
# <Tytuł EN> / <Tytuł PL>

| | |
|---|---|
| Slug · prefiks | `<slug>` · `<XX>` |
| Stan specyfikacji | <szkic / treść gotowa / design gotowy / zbudowana / dane kompletne> |
| Plakietka biblioteki | <Verified / Not verified yet / Planned> |
| Moduły i poziom | <`ścieżka` — L0–L5 ze STATUS.md §3> |
| Commit bazowy | `<sha>` <na nim uruchomiono przykłady i policzono wartości kontrolne> |
| Przed · po | <podstrony, które warto przeczytać wcześniej i później> |

## 1. Cel

**Po lekturze czytelnik umie:** <3–5 umiejętności, które da się sprawdzić>

**Wymagana wiedza:** <co musi znać, z linkiem do podstrony, która to tłumaczy>

**Najważniejsza myśl:** <jedno zdanie>

## 2. Układ podstrony

| Kolejność | Sekcja | Wizualizacja | Kod |
|---|---|---|---|
| S0 | <nagłówek i wstęp> | | |
| S1 | | `<XX-1>` | `C1` |

<Co jest widoczne na pierwszym ekranie. Co można zwinąć.>

## 3. Treść

<Każda sekcja z §2 ma blok EN i blok PL z tymi samymi faktami. Zacznij od pytania lub problemu.>

### S0. <Nagłówek EN> / <Nagłówek PL>

**EN**

<tekst>

**PL**

<tekst>

## 4. Wzory

<Każdy wzór: ID, zapis, znaczenie symboli, przykład liczbowy, sekcja, w której się pojawia.>

### W1. <nazwa>

## 5. Przykłady kodu

<Kod po angielsku, samodzielny, do skopiowania. Przy każdym stan: „uruchomiony na `<sha>`” z wynikiem
albo „niezweryfikowany” bez wyniku. Wyciąg z repo oznacz jako wyciąg i podaj plik i symbol.>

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

## 8. Ograniczenia i błędy

<Otwarte K, decyzje D i naprawione błędy warte pokazania. Bez sugerowania, że coś działa, jeśli nie jest sprawdzone.>

## 9. Sloty i braki

<Sloty: nazwa, format pola `data`, jednostki. Braki: [BRAK: co | skąd to wziąć | zadanie z PLAN.md].>

## 10. Lista odbioru

- [ ] Każdy przykład kodu ma stan, a uruchomione przykłady dają podany wynik na commicie bazowym.
- [ ] Wartości kontrolne policzono biblioteką i potwierdzono wzorem lub drugą metodą.
- [ ] Bloki EN i PL podają te same fakty.
- [ ] Każda wizualizacja ma wszystkie pola z §6.
- [ ] Pliki i symbole z §7 istnieją na commicie bazowym.
- [ ] Stan modułów zgadza się ze STATUS.md, a braki mają trzy części.
- [ ] README: mapa, rejestr slotów i status sesji są aktualne.
````
