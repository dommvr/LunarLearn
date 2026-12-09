@AGENTS.md

## Dodatkowo dla Claude Code

- Zasady projektu są w `AGENTS.md` (zaimportowany wyżej) — obowiązują w całości.
- Zadania oznaczone w `docs/PLAN.md` jako **[PLAN]** zaczynaj w trybie planowania (plan mode):
  najpierw przedstaw plan zmian i poczekaj na akceptację, dopiero potem edytuj pliki.
- Jedno zadanie = jedna sesja. Po zakończeniu zadania właściciel zrobi `/clear`; ciągłość zapewniają
  `docs/STATUS.md` i historia gita, nie pamięć rozmowy.
- Do przeglądu własnego diffu przed commitem możesz użyć `/code-review`.
- Nie uruchamiaj subagentów ani workflow, chyba że właściciel o to poprosi.
