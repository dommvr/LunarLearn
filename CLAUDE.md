@AGENTS.md

## Dodatkowo dla Claude Code

- Zasady projektu są w `AGENTS.md` (zaimportowany wyżej) — obowiązują w całości.
- Zadania **[PLAN]** — etap P (AGENTS.md §8): pracuj w trybie planowania (plan mode). Po akceptacji
  (wyjście z plan mode) zapisz plan do `docs/plans/<ID>.md` wg `docs/plans/README.md`, zacommituj sam plik
  i **zakończ — nie implementuj**. Realizację (etap E) robi zwykle Codex w osobnej sesji. Wyjątek: właściciel
  wprost poleci implementację w tej sesji.
- Jeśli prompt to etap E (realizacja istniejącego planu) albo zwykłe zadanie T/N/F/S — nie używaj plan mode;
  dla F przedstaw projekt API w zwykłej rozmowie, jak mówi szablon.
- Jedna sesja = jedno zadanie (albo jeden etap / jedna sesja planu). Po zakończeniu właściciel zrobi `/clear`;
  ciągłość zapewniają `docs/STATUS.md`, `docs/plans/` i historia gita, nie pamięć rozmowy.
- Do przeglądu własnego diffu przed commitem możesz użyć `/code-review`.
- Nie uruchamiaj subagentów ani workflow, chyba że właściciel o to poprosi.
