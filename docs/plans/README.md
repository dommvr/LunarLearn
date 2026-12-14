# docs/plans — plany zadań [PLAN]

Zadania architektoniczne (oznaczone w `docs/PLAN.md` jako **[PLAN]**) robimy w dwóch etapach,
zwykle różnymi agentami:

| Etap | Kto | Wynik |
|---|---|---|
| **P — planowanie** | Claude Code (Opus), plan mode, effort xhigh | zaakceptowany plik `docs/plans/<ID>.md` + commit |
| **E — realizacja** | Codex (effort podany przy każdej sesji w pliku planu) | kod, testy, commity; postęp odhaczony w pliku planu |

Rozmowa nie przechodzi między agentami — **przechodzi plik**. Dlatego plan musi być samowystarczalny:
agent realizujący nie widział rozmowy, w której plan powstał, i zna tylko to, co jest w pliku,
w `AGENTS.md` i w `docs/STATUS.md`.

## Cykl życia planu

```
 P (Claude Code, plan mode)          E (Codex, 1..n sesji)                 koniec
 ─────────────────────────           ─────────────────────                 ──────
 analiza → propozycja →              status „w realizacji” →               status „zrealizowany”,
 Twoja akceptacja →                  kroki po kolei, [x] + commit          §8 Wynik uzupełniony,
 zapis docs/plans/<ID>.md            po każdym kroku                       plik zostaje w repo
 (status „zaakceptowany”) → commit        │
                                          │ problem / punkt stopu
                                          ▼
                                     §7 Odstępstwa, status „wstrzymany” → rewizja planu (Claude Code,
                                     PLAN.md §5.7, wariant „rewizja”) → „zaakceptowany” → E dalej
```

Statusy: `zaakceptowany` → `w realizacji` → `zrealizowany`; awaryjnie `wstrzymany` (czeka na rewizję).

Plik planu zostaje w repo po zakończeniu — to zapis, *dlaczego* architektura wygląda tak, a nie inaczej
(materiał na stronę edukacyjną).

## Zasady pisania planu (dla agenta planującego)

1. **Samowystarczalny.** Wszystkie decyzje, nazwy, ścieżki plików i sygnatury są w pliku. Żadnych odwołań
   typu „jak ustaliliśmy wyżej”.
2. **Konkretny.** Nie „popraw importy w nn/”, tylko lista plików i rodzaj zmiany w każdym (albo jednoznaczna
   reguła + komenda, która znajdzie wszystkie miejsca, np. `grep -rn "xp = backend.xp" lunarlearn/nn`).
3. **Weryfikowalny.** Każdy krok ma komendę sprawdzającą i oczekiwany wynik (`pytest tests/... -x` → zielone).
4. **Podzielony na sesje.** Jedna sesja E = tyle, ile agent zrobi bez gubienia wątku (orientacyjnie
   diff < ~800 linii poza zmianami mechanicznymi). Przy każdej sesji: agent i effort (zasady: `docs/PLAN.md` §2).
5. **Z decyzjami i odrzuconymi wariantami** — krótko, dlaczego wybrany wariant wygrał (czytelność, poprawność,
   wydajność). Wykonawca traktuje te decyzje jak decyzje właściciela.
6. **Z punktami stopu** — warunki, w których wykonawca ma przerwać, zamiast improwizować.
7. **Bez pełnego kodu.** Fragmenty i sygnatury tylko tam, gdzie od nich zależy poprawność lub spójność
   (np. wzorzec dostępu do backendu, który ma się powtórzyć w 235 plikach).
8. Po polsku (jak reszta `docs/`); nazwy z kodu i fragmenty kodu — jak w kodzie (angielski).

## Szablon

Skopiuj poniższe do `docs/plans/<ID>.md` (np. `docs/plans/F1.8.md`).

````markdown
# <ID> — <tytuł zadania>

| | |
|---|---|
| Status | zaakceptowany |
| Zadanie | <ID> w docs/PLAN.md §4 |
| Plan przygotował | <agent, model, effort>, <data> |
| Baza | commit `<sha>` na `rework` (stan repo, na którym plan był robiony) |
| Dotyczy | K-xxx, D-xxx |

## 1. Cel i kryterium ukończenia

<Co ma działać po zakończeniu; jakie testy mają być zielone.>

## 2. Kontekst

<Co wykonawca musi wiedzieć: jak działa obecny kod w tym miejscu, co jest zepsute i dlaczego (plik:linia),
co ustalono w STATUS.md. Tylko to, co potrzebne do wykonania kroków.>

## 3. Decyzje projektowe

| # | Decyzja | Wybrany wariant | Odrzucone warianty i dlaczego |
|---|---|---|---|
| D1 | | | |

## 4. Kroki

### Sesja 1 — <nazwa> · <Codex | Claude Code> · <medium | high | xhigh>

- [ ] **Krok 1. <nazwa>**
  - Pliki: <ścieżki>
  - Zmiana: <co dokładnie>
  - Weryfikacja: `<komenda>` → <oczekiwany wynik>
  - Commit: `<ID>: <opis>`
- [ ] **Krok 2. …**

### Sesja 2 — … · … · …

- [ ] **Krok 3. …**

## 5. Punkty stopu

Wykonawca przerywa i zapisuje sytuację w §7, gdy:
- <np. zmiana wymaga ruszenia publicznego API spoza listy w §3>;
- <np. testy op-ów z F1.4–F1.7 przestają przechodzić i przyczyny nie widać w ciągu 2–3 podejść>;
- stan repo nie zgadza się z §2 (np. plik nie istnieje, funkcja ma inną sygnaturę).

## 6. Poza zakresem

<Czego nie robić, nawet jeśli kusi — z odesłaniem do zadania, w którym to będzie zrobione.>

## 7. Odstępstwa i pytania (wypełnia wykonawca)

| Krok | Co się stało / co zmieniono i dlaczego | Rozstrzygnięcie |
|---|---|---|

## 8. Wynik (wypełnia wykonawca na końcu)

- Commity: <sha — opis>
- Testy: <passed / failed / xfailed>
- Zamknięte K: …  Nowe K: …
````
