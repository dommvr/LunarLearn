# PLAN — dokończenie i przetestowanie LunarLearn

> Dla właściciela projektu: co robić, w jakiej kolejności i jakim promptem.
> Zasady dla agentów: `AGENTS.md`. Stan i problemy: `docs/STATUS.md`.

---

## 0. Jak działa ten plan (i dlaczego się zmienia)

Projekt ma ~45 tys. linii, które nigdy nie były uruchomione w obecnej strukturze. Nie da się z góry
przewidzieć, ile błędów kryje się w każdym module — to pokażą dopiero testy. Dlatego plan jest **żywy**
i ma trzy poziomy o różnej stabilności:

| Poziom | Stabilność | Kto zmienia |
|---|---|---|
| **Fazy** (F0–F9) i **kamienie milowe** (M0–M5) | stałe; kolejność zmieniaj tylko z ważnego powodu | Ty |
| **Zadania** w fazie | szczegółowo rozpisane tylko dla bieżącej i następnej fazy; dalsze to szkic | agent proponuje w punkcie kontrolnym, Ty akceptujesz |
| **Prompty** | szablony (§5) + kolejka gotowych promptów (§6) dla faz rozpisanych szczegółowo | prompty następnej fazy dopisuje punkt kontrolny R |

### Kiedy zmieniać plan

Zmień plan (prompt **R — punkt kontrolny**, §5.5), gdy:

1. **Kończy się faza** — zawsze. Ostatnie zadanie każdej fazy to punkt kontrolny.
2. **Zadanie T ujawnia jedną przyczynę dla dużej części porażek** (np. > 30% testów pada z tego samego
   powodu) — przerwij, zrób najpierw celowaną naprawę tej przyczyny, potem wróć do testów.
3. **Agent dwa–trzy razy nie radzi sobie z tym samym** albo zgłasza problem architektoniczny —
   zrób diagnozę (prompt **D**, §5.6), podejmij decyzję, zapisz ją w STATUS.md (dziennik decyzji).
4. **Zadanie okazuje się za duże** — diff > ~800 linii (poza zmianami mechanicznymi) albo > ~15 plików,
   albo agent gubi wątek → podziel zadanie.
5. **Podejmujesz nową decyzję** (zakres, API, zamrożenie) → wpis D-xxx w STATUS.md + aktualizacja planu.
6. **Agent zgłasza propozycję zmiany planu** — zapisuje ją w STATUS.md §8 jako `Z-xxx` (AGENTS.md §7).
   Propozycje `pilne` (dotyczą następnego zadania) rozstrzygnij przed kolejnym zadaniem; pozostałe zbiera
   i rozpatruje punkt kontrolny R. **Przyjęta propozycja, która rozszerza zakres zadania (zwłaszcza N),
   działa dopiero po wpisaniu numerów K do tabeli w §4 i do promptu zadania w §6** — agent N naprawia tylko
   K z markerów `xfail` w swoim zakresie i K wymienione w prompcie (AGENTS.md §5 pkt 9).

Każda zmiana planu = commit `plan: <co i dlaczego>` + wpis w „Historii zmian planu” (§7).

---

## 1. Gałęzie i powrót do poprzedniego stanu

Stan na start:
- `main` — commit `d381ff3` (snapshot sprzed prac), oznaczony tagiem **`pre-rework`**.
- **`rework`** — gałąź robocza; tu trafiają wszystkie zmiany.

| Chcę… | Komenda |
|---|---|
| zobaczyć stan sprzed prac | `git switch --detach pre-rework` (powrót: `git switch rework`) |
| porzucić niezacommitowane zmiany bieżącego zadania | `git restore . && git clean -fd -n` (podgląd), potem `git clean -fd` |
| cofnąć jedno zakończone zadanie | `git revert <sha>` (bezpieczne, zostawia historię) |
| cofnąć `rework` do konkretnego commita | `git reset --hard <sha>` (**nieodwracalne dla późniejszych commitów** — najpierw `git branch backup-<data>`) |
| zacząć całkiem od nowa | `git switch main && git branch -m rework rework-old && git switch -c rework` |
| przenieść postęp na `main` (po M1 lub później) | `git switch main && git merge --no-ff rework` |

Ryzykowne zadania (oznaczone **[PLAN]**) możesz robić na gałęzi pomocniczej:
`git switch -c rework-F1.8` → po akceptacji `git switch rework && git merge --no-ff rework-F1.8`.

Push na GitHub (`origin`) — tylko gdy zechcesz; agent sam nie pushuje.

---

## 2. Cykl pracy nad jednym zadaniem

```
 ┌───────────────────────────────────────────────────────────────────────────┐
 │ 1. Nowa sesja agenta wskazanego przy zadaniu, z podanym effortem          │
 │    (Claude Code: /clear · Codex: nowy czat)                               │
 │ 2. Wklej następny prompt z kolejki §6 (idź po kolei, nic nie pomijaj)     │
 │ 3. Agent pracuje → raport (AGENTS.md §7) + commit na `rework`             │
 │ 4. TY: przeglądasz                                                        │
 │    • typ T: czytasz testy — czy sprawdzają to, co trzeba? (tu się uczysz) │
 │    • typ N: czytasz diff i opis commita — czy rozumiesz naprawę?          │
 │    • `git show --stat HEAD`: czy commit zawiera docs/STATUS.md; czy §1    │
 │      wskazuje następne zadanie, nowe problemy mają K, sugestie mają Z     │
 │    Poprawki tego samego zadania — w tym samym czacie.                     │
 │ 5. (opcjonalnie) przegląd krzyżowy drugim agentem — prompt „-C” (§6)      │
 │ 6. Rozstrzygasz pilne Z (STATUS §8), decyzje zapisujesz jako D-xxx        │
 │ 7. Akceptujesz → zamykasz czat → następne zadanie.                        │
 │    Odrzucasz → git revert / poprawka                                      │
 │ 8. Raz na fazę: punkt kontrolny (prompt R) → otwarte Z → zmiany planu     │
 └───────────────────────────────────────────────────────────────────────────┘
```

**Jedno zadanie = jeden nowy czat.** Raportu agenta nie wklejasz do następnego promptu — następny agent
czyta stan z repo: STATUS.md (stan, K, decyzje, Z), opisy commitów i `docs/plans/`. Jeśli czegoś z raportu
brakuje w STATUS.md, poproś o dopisanie w tym samym czacie, zanim go zamkniesz. Decyzję podjętą po
przeczytaniu raportu, która dotyczy kolejnego zadania, zapisz jako D-xxx w STATUS.md (sam albo
poleceniem w tym czacie), a w następnym prompcie wystarczy jedno zdanie z odesłaniem do niej.
Ten sam czat przez kilka zadań nie daje „pełnego kontekstu”: długa rozmowa jest automatycznie streszczana
(gubi szczegóły), a świeży kontekst jest warunkiem rozdzielenia T/N, przeglądu C i etapu E.

### Typy zadań

| Typ | Co robi agent | Czego NIE robi |
|---|---|---|
| **S** — setup / mechaniczne | infrastruktura, przenosiny, usuwanie wg decyzji | nie naprawia logiki biblioteki |
| **T** — testy | pisze testy z wyrocznią, rejestruje porażki jako `K-xxx` + `xfail(strict=True)` | **nie rusza kodu biblioteki** |
| **N** — naprawa | naprawia kod, aż testy przejdą | **nie rusza testów** (poza usunięciem xfail naprawionych K) |
| **F** — nowa funkcja | TDD: najpierw testy, potem implementacja (dwa commity) | nie wychodzi poza funkcję |
| **R** — punkt kontrolny | analizuje wyniki, proponuje zmiany planu | nie rusza kodu ani testów |
| **D** — diagnoza | ustala przyczynę problemu, proponuje warianty | nie naprawia |
| **P** — plan zadania [PLAN] | uzgadnia z Tobą plan, zapisuje go do `docs/plans/<ID>.md` | nie zmienia kodu ani testów, nie implementuje |
| **E** — realizacja planu | wykonuje wskazaną sesję z `docs/plans/<ID>.md`, odhacza kroki | nie projektuje od nowa; przy problemie zatrzymuje się |

### Zadania [PLAN]: plan przechodzi między agentami w pliku

Oznaczenie **[PLAN]** = zadanie architektoniczne. Robimy je w dwóch etapach (AGENTS.md §8, D-018):

1. **P** — Claude Code w trybie planowania (Shift+Tab → plan mode), prompt „P” (§6 albo szablon §5.7).
   Agent bada kod, przedstawia plan, Ty akceptujesz lub poprawiasz. Po akceptacji agent zapisuje plan do
   `docs/plans/<ID>.md` (format: `docs/plans/README.md`), commituje sam plik i kończy.
2. **Ty** czytasz `docs/plans/<ID>.md` — to, co jest w pliku, jest wiążące dla wykonawcy (a nie rozmowa).
   Duży plan jest podzielony na sesje; przy każdej sesji jest agent i effort.
3. **E** — Codex, prompt „E” (§6 albo szablon §5.8), **jedna sesja planu na jedną sesję agenta**. Agent
   odhacza kroki w pliku planu, więc kolejna sesja (nawet innym agentem) wie, gdzie skończyła poprzednia.
4. Jeśli E się zatrzyma (status planu `wstrzymany`, opis w §7 planu) → rewizja planu w Claude Code
   (§5.7, wariant „rewizja”) → E od miejsca, w którym stanęło.

**Dlaczego T i N są rozdzielone (i w osobnych sesjach):** agent, który pisze test i kod jednocześnie,
ma pokusę dopasować test do kodu. Rozdzielenie + Twój przegląd testów pomiędzy to główna ochrona
przed „zielonymi testami, które niczego nie sprawdzają”.

**Każde zadanie T ma bliźniacze zadanie N** o tym samym numerze z sufiksem `N` (np. F2.3 → F2.3N),
chyba że T nie znalazło żadnych problemów.

### Który agent i jaki effort

Każde zadanie w tabelach §4 i każdy gotowy prompt w §6 ma wskazanego agenta i effort
(linia **Agent · effort** nad promptem). Domyślne przypisanie według typu (D-018):

| Typ | Agent | Effort |
|---|---|---|
| P — plan zadania [PLAN] (także rewizja planu) | Claude Code (Opus), plan mode | xhigh |
| R — punkt kontrolny | Claude Code | xhigh |
| D — diagnoza | Claude Code | xhigh |
| C — przegląd krzyżowy | **inny agent niż autor zmian** (zwykle Claude Code) | high |
| E — realizacja planu | Codex | podany przy sesji w pliku planu |
| T, N, F | Codex | high |
| S — setup / mechaniczne | Codex | medium |

Effort: Claude Code — `medium` / `high` / `xhigh`; Codex — reasoning effort `medium` / `high` /
`extra high` (= xhigh). Ustaw go przed wklejeniem promptu.

Kiedy odejść od domyślnego effortu:
- **xhigh** — rdzeń autogradu (Tensor, backward, broadcasting, akumulacja gradientów), backend i GPU,
  backward conv/pool/im2col, attention, normalizacje z running stats, AMP (także `Trainer` z AMP), pochodne 2. rzędu;
  zadania, które projektują strukturę testów dla całej rodziny (rejestr op-ów w F1.4).
- **medium** — mechaniczne: eksporty, przenosiny plików, zamiana wzorca w paczce plików wg planu,
  testy tabelaryczne z gotowego rejestru, uzupełnianie docstringów.
- **Nie podnoś effortu w sesji, która utknęła** (2–3 nieudane podejścia). Przerwij ją, zrób diagnozę D
  (Claude Code, xhigh), a naprawę zleć w nowej sesji z wnioskami z diagnozy.
- **Rdzeń: testy i naprawa różnymi modelami.** F1.3 (testy autogradu) robi Codex, F1.3N (naprawa) —
  Claude Code. Jeden model mógłby powielić to samo błędne rozumienie wzoru w teście i w naprawie.
  W pozostałych parach T/N wystarczy przegląd krzyżowy C.
- **Przegląd krzyżowy (C)** po każdym zadaniu N i E w rdzeniu (F1) — zalecany; dalej według listy pod tabelą fazy.
- **Duże zadania dziel przed startem.** Zadanie T obejmujące więcej niż jedną rodzinę klas albo więcej niż ok. 8 znanych K
  podziel w punkcie kontrolnym. W F1 zadania F1.6, F1.7 i F1.10 trzeba było dzielić już po przeglądach.
- Agent nie jest sztywny: gdy skończy się limit jednego narzędzia, zadanie może wziąć drugi agent —
  zasady w AGENTS.md są wspólne. Wyjątek: etap P zostaw Claude Code (tryb planowania).

Zadania faz szkicowych (F3–F9) dostaną agenta i effort przy rozpisywaniu w punkcie kontrolnym (R).

---

## 3. Kamienie milowe

| ID | Kryterium | Faza |
|---|---|---|
| M0 | Wszystkie podpakiety się importują; ops + autograd zgodne z PyTorchem; `use_gpu()` po imporcie działa | koniec F1 |
| M1 | MLP na MNIST ≥ 97% test acc. przez `Trainer`, na CPU i GPU | koniec F2 |
| M2 | Mała CNN na CIFAR-10 ≥ 70% test acc. | F3 |
| M3 | Mały GPT na poziomie znaków generuje sensowny tekst | F3 |
| M4 | Estymatory `ml` zgodne ze scikit-learn | F5 |
| M5 | Portfolio-ready, `rework` → `main` | F9 |

Po M1 rozważ merge `rework` → `main` — od tego momentu biblioteka „działa” i warto mieć to na `main`.

---

## 4. Fazy i zadania

Ścieżki modułów względem `lunarlearn/`. Kolumna „Prompt” = §6: każde zadanie rozpisanej fazy ma tam wpis w kolejności wykonania,
kolumna „Agent · effort” — gdzie i z jakim effortem uruchomić zadanie (zasady: §2).

### F0 — Infrastruktura  *(szczegółowo)*

Cel: da się zainstalować pakiet i uruchomić `pytest`; workflow przećwiczony na małym module.

| ID | Typ | Zadanie | Kryterium ukończenia | Agent · effort | Prompt |
|---|---|---|---|---|---|
| F0.0 | S | Zmiana nazwy pakietu `LunarLearn` → `lunarlearn` (D-019): katalog, importy, ścieżki w dokumentacji; nazwa projektu w tekście zostaje „LunarLearn” | `git grep` nie znajduje odwołań do starej nazwy pakietu w kodzie ani w bieżących ścieżkach; `import lunarlearn.tokenizer` działa | Codex · medium | §6 |
| F0.1 | S | `.gitignore`, usunięcie śmieci z gita, `pyproject.toml`, środowisko conda `lunarlearn` | `pip install -e ".[dev]"` działa; `git ls-files` bez `__pycache__`/`.DS_Store` | Codex · medium | §6 |
| F0.2 | S | Szkielet testów: `conftest.py`, helpery (`check_grad`, `assert_close_torch`), markery, test importów, test-strażnik K-004 | `pytest` działa; helpery same przetestowane; testy importu = xfail z K-001/K-002 | Codex · high *(helpery to wyrocznia całego projektu)* | §6 |
| F0.3 | T | Pilotaż: testy `tokenizer/` | testy BPE, Unigram, budowania wzorca regex | Codex · high | §6 |
| F0.3N | N | Naprawa `tokenizer/` (K-022 i znalezione w F0.3) | testy zielone; tokenizer = L2 | Codex · high | §6 |
| F0.4 | R | Punkt kontrolny F0: czy workflow działa? poprawki w AGENTS.md; doprecyzowanie F1 | plan zaktualizowany | Claude Code · high *(mały punkt kontrolny)* | §6 |
### F1 — Rdzeń: importy, autograd, operacje, GPU  *(szczegółowo)*

Cel: **M0**. Najważniejsza i najtrudniejsza faza — wszystko inne stoi na rdzeniu.
Kolejność ma znaczenie: refaktor GPU (F1.8) robimy **po** napisaniu testów op-ów, żeby mechaniczna
zmiana 235 plików była pod siatką bezpieczeństwa testów.

| ID | Typ | Zadanie | Kryterium ukończenia | Agent · effort | Prompt |
|---|---|---|---|---|---|
| F1.1 | N [PLAN] | Importy: K-001, K-002, K-016, K-017, K-018, K-019, K-028, K-034, K-047–K-052; `Stateful` do `core`; reguła „import z modułu definiującego” w całym pakiecie (K-051, ~194 importy); leniwe zależności opcjonalne (K-052); eksport nieeksportowanych modeli (D-015, K-030); przyspieszenie `test_imports` (D-023) | `test_imports` zielony dla wszystkich podpakietów; `ruff` bez `invalid-syntax`; domyślny `pytest` < 2 min | P: Claude Code · xhigh<br>E: Codex · high *(sesja mechaniczna K-051: medium)* | §6 |
| F1.2 | T+N | Backend i config: K-005, K-006, K-007 (`mixed_precision` domyślnie `false`, D-013), K-012 (`enable_grad`), K-031, K-032 (docstring), K-054 (efekty uboczne importu, D-022); import bez CuPy; testowy config float64 w `conftest` | testy backendu zielone; fixture `lunar` sprawdzona na żywym backendzie | Codex · high | §6 |
| F1.3a | T+N | Odblokowanie autogradu: K-003 (`Tensor` bez `__hash__`); smoke test helperów `check_grad` / `assert_close_torch` na prawdziwych tensorach; test `checkpoint` (K-012) bez obejścia K-003 | testy zielone; operacje budują graf | Codex · high | §6 |
| F1.3 | T | Semantyka autogradu (Tensor, Parameter, backward, akumulacja, aliasowanie, no_grad, hooki, głęboki graf) | testy napisane, porażki → K | Codex · xhigh | §6 |
| F1.3N | N | Naprawa autogradu: K-008, K-009, K-010, K-068, K-069, K-071, K-073, K-074 + nowe z F1.3 | testy F1.3 zielone | **Claude Code** · xhigh *(inny model niż testy, §2)* | §6 |
| F1.4 | T | Rejestr specyfikacji op-ów + testy tabelaryczne: **grupa A** — elementwise, porównania, logiczne | testy + K | Codex · xhigh *(projekt rejestru dla 110 op-ów)* | §6 |
| F1.4N | N | Naprawa grupy A + K-072 | zielone | Codex · high | §6 |
| F1.5 | T | Op-y **grupa B** — redukcje, kształt, indeksowanie, slicing, konkatenacja | testy + K | Codex · high | §6 |
| F1.5N | N | Naprawa grupy B (+ dodać `expand_dims`, K-013) | zielone | Codex · high | §6 |
| F1.6 | T | Op-y **grupa C** — algebra liniowa, conv/pool/im2col/col2im, upsample | testy + K | Codex · xhigh | §6 |
| F1.6N | N | Naprawa grupy C | zielone | Codex · xhigh | §6 |
| F1.6a | T | Uzupełnienie testów grupy C (Z-022–Z-024): okna 1D–3D z dwiema próbkami, `output_padding`, `solve` dla wsadów (K-163), `trace` (K-164), rozmiar okna jako liczba NumPy (K-165), za duże okno w `avg_pool2d` (K-166) | testy + xfail K-163–K-166; zepsuta kolejność próbek w kolumnach 1D i 3D daje porażki | Codex · high | §6 |
| F1.6aN | N | Naprawa K-163–K-167 (K-167: docstring `im2col_transpose_flat`) | zielone | Codex · high | §6 |
| F1.6b | T | Walidacja i typy w grupie C (Z-025): za duże okno w `im2col` i `col2im` (K-168), `groups` jako liczba NumPy (K-169), typ wyniku `trace` (K-170), `solve` dla wejść całkowitych (K-171, D-041) | testy + xfail K-168–K-171 | Codex · high | §6 |
| F1.6bN | N | Naprawa K-168–K-172 w op-ach (K-172: docstring `_solve_impl`; warstwy z K-169 → F3) | zielone | Codex · high | §6 |
| F1.7 | T | Op-y **grupa D** — reszta: aktywacje i straty w `ops`, losowe, `elu`/`stop_gradient` (K-011, K-013) | testy + K | Codex · high | §6 |
| F1.7N | N | Naprawa grupy D | zielone | Codex · high | §6 |
| F1.7a | N | Wspólna mechanika autogradu w `ops.py` (Z-012): hooki aktywacji po zbudowaniu grafu (K-084) i tylko na wyniku końcowym op-ów złożonych (K-141), `_accumulate_grad`, graf tylko przy potrzebie gradientu (K-093) | testy F1.3–F1.7 zielone; w `ops.py` brak starego bloku hooków | Codex · high | §6 |
| F1.7b | T | Uzupełnienie testów grupy D (Z-026): wartość i gradient `sigmoid` na krańcach zakresu (K-185), etykiety spoza zakresu klas w `nll_loss` i `cross_entropy` (K-192). `Parameter` w `triplet`, `bbox_iou` i `iou_loss` (K-196) i usunięcie pustych `_HOOK_XFAIL` (Z-029). Po F1.7a-C | testy + xfail K-185, K-192 i K-196 | Codex · high | §6 |
| F1.7bN | N | Naprawa K-185, K-192, K-196 i K-197 | zielone na CPU i GPU | Codex · high | §6 |
| F1.7c | T | Ścieżki awaryjne operacji kolumnowych (Z-021): kolejność próbek przy dzieleniu na partie (K-159) i typ wyniku (K-160), 1D–3D | testy + xfail K-159 i K-160 | Codex · high | §6 |
| F1.7cN | N | Naprawa K-159 i K-160 | zielone na CPU i GPU | Codex · high | §6 |
| F1.7d | T | Pamięć w forwardzie `checkpoint` (Z-030): wyniki pośrednie nie mogą zostawać do końca segmentu (K-195), testy ochronne wykrywania wejść zewnętrznych | testy + xfail K-195 | Codex · high | §6 |
| F1.7dN | N | Naprawa K-195 | zielone na CPU i GPU | Codex · high | §6 |
| F1.7e | T | Uzupełnienie testów grup A i B (Z-014, Z-017): powtórzone indeksy w `scatter` (K-138, D-047), nieskończoności i pusta oś w `logsumexp` (K-137), `concatenate(axis=None)` (K-142), granice `clip` z wyrocznią ręczną (D-034) | testy + xfail K-137, K-138 i K-142 | Codex · high | §6 |
| F1.7eN | N | Naprawa K-137, K-138 i K-142 | zielone na CPU i GPU | Codex · high | §6 |
| F1.8 | N [PLAN] | **Przełączanie CPU/GPU w runtime** (K-004, K-027, K-062, K-063, K-066, K-067, K-094, K-194, K-200, D-014, D-028): nowy wzorzec dostępu do backendu, `Tensor.to()` w grafie, wykrywanie karty, mechaniczna zamiana w ~245 plikach, naprawa i eksport `core/backend/context.py`, ścieżka awaryjna przy braku pamięci (Z-028), testy `gpu` | strażnik K-004 zielony; testy `-m gpu` zielone; wszystkie op-y CPU≈GPU | P: Claude Code · xhigh<br>E: Codex · wg sesji planu *(rdzeń xhigh, paczki plików medium)* | §6 |
| F1.9 | S | Sprzątanie wg decyzji: usunięcie `core/engine` (serializacja → `utils/serialization.py`, K-020), `conv2d.py`, `conv2d_transpose.py`; skrypty → `examples/`; `pretrained` → błąd (K-025); K-024; K-036 (docstring); K-053 (nazwa pliku testów); strażnik K-004 bez wyłączeń i z pośrednimi odczytami (Z-040, Z-043) | testy zielone; brak martwych importów | Codex · medium | §6 |
| F1.10 | T+N | `amp/`: dispatch dtype, master/compute w `Parameter`, hooki aktywacji przy rzutowaniu wejścia (K-193), loss scalery (static/dynamic: backoff, growth, inf/nan) | testy zielone | Codex · xhigh | §6 |
| F1.10a | T | Uzupełnienie testów AMP po F1.10-C (Z-049): typ wyniku redukcji i strat (K-246, K-250), dwa modele ze wspólnym skalerem (K-247), odskalowanie dokładnie raz (K-248, K-249), hook na stracie (K-251). Kontrakt: D-058 | testy + xfail K-246–K-251 | Codex · high | §6 |
| F1.10aN | N | Naprawa K-246–K-251: osobne `update_scale()`, redukcje i straty w float32 | zielone na CPU i GPU | Codex · high | §6 |
| F1.10b | T+N | Testy ochronne stanu AMP po F1.10aN-C (Z-051): wspólna skala po `autocast(enabled=False)`, zamknięcie przerwanej iteracji, zwolnienie modelu, stan tymczasowy poza checkpointem i konfiguracją. Docstringi K-259. Kontrakt: D-058 | testy zielone bez xfail; każda z 5 zepsutych wersji `amp/` daje porażkę | Codex · medium | §6 |
| F1.11 | R | Punkt kontrolny F1 → potwierdzenie M0, rozpisanie F2 i F3 | plan zaktualizowany | Claude Code · xhigh | §6 |
Przegląd krzyżowy (C, Claude Code · high) zalecany po F1.2, F1.3a, F1.4N–F1.7N, F1.7a, F1.10, F1.10aN i po każdej sesji E w F1.1/F1.8
— gotowe prompty „-C” w §6.
Po F1.3N przegląd robi Codex (autorem naprawy jest Claude Code).

*Kolejność F1.1 → F1.2 → F1.3a (punkt kontrolny F0.4):* sonda importów na kopii pakietu pokazała, że za
K-001/K-002 stoją kolejne warstwy (K-047–K-052), więc F1.1 obejmuje wszystkie blokady importu. F1.2 ustawia
testowy config float64 przed importem biblioteki — inaczej `Tensor`/`ops` używałyby `DTYPE` skopiowanego przy
imporcie (float32, K-004) mimo `set_dtype("float64")` w fixture `lunar`. F1.3a usuwa K-003, który wysypuje każdą
operację — bez tego F1.3 zatrzymałoby się na regule „> 30% porażek z jednej przyczyny” (§0 pkt 2).

*Uwaga:* podział op-ów na grupy A–D jest wstępny. F1.4 tworzy rejestr wszystkich 110 op-ów — jeśli
po jego utworzeniu inny podział ma więcej sensu, agent go zaproponuje, a Ty zaktualizujesz tabelę.

### F2 — Pierwszy działający model  *(szczegółowo)*

Cel: **M1**. Minimalna ścieżka end-to-end, zanim zaczniemy szerokość. Sonda F1.11 uruchomiła każdy moduł tej fazy. Wszystkie K
w tabeli są potwierdzone, a kolejność wynika z tego, co blokuje kolejne zadania.

| ID | Typ | Zakres | Wyrocznia | Kryterium | Agent · effort |
|---|---|---|---|---|---|
| F2.1 | T | `nn/module.py`, `nn/container.py`, `nn/layers/base_layer.py`: zbieranie parametrów, `train/eval`, `state_dict`, leniwa inicjalizacja, kontenery (D-061) | `torch.nn.Module` i kontrakt | testy + xfail K-260–K-264 | Codex · high |
| F2.1N | N | Naprawa K-260–K-264 (K-095 zostaje dla F2.5N) | jw. | zielone; moduł = L2 | Codex · high |
| F2.2 | T | `nn/activations/`, `nn/initializations/`: wartości, gradienty, krańce, rozkłady, układ wag (D-061), jądra konwolucji także `gpu` | torch, wzory He/Xavier/LeCun/Orthogonal | testy + xfail K-096, K-113, K-201, K-202, K-265–K-267 | Codex · high |
| F2.2N | N | Naprawa K-096, K-113 (aktywacje), K-201, K-202, K-265, K-266, K-267 | jw. | zielone na CPU i GPU; L4 | Codex · high |
| F2.3 | T | `Dense`, `Dropout`, `Flatten`, `Activation`, `ReLU`, `Identity` | `torch.nn.Linear` z przekopiowanymi wagami, fwd+bwd | testy + xfail K-060, K-113, K-199, K-268, K-269 | Codex · high |
| F2.3N | N | Naprawa K-033 (docstring), K-060 (`Dense`), K-113 (`ReLU`), K-199, K-268, K-269 | jw. | zielone na CPU i GPU; L4 | Codex · high |
| F2.4 | T | Klasy strat: CrossEntropy (D-044), MSE, BCE, BCE z logitów | `torch.nn.functional` | testy + xfail K-287 | Codex · medium |
| F2.4N | N | Naprawa K-230 (docstring), K-287 | jw. | zielone; L2 | Codex · medium |
| F2.5 | T | `BaseOptimizer`, `SGD`, `SGDMomentum`, `Adam`, `AdamW`: kroki, zanik wag (D-063), `lr_scale`, `zero_grad` | `torch.optim`, 5 kroków; `SGDMomentum` — uwaga pod tabelą | testy + xfail K-095, K-204, K-270, K-271, K-273, K-288 | Codex · high |
| F2.5N | N | Naprawa K-095, K-204, K-270, K-271, K-273, K-288 (w czterech optymalizatorach z zakresu) | jw. | zielone na CPU i GPU; L4 | Codex · high |
| F2.6 | T | `DataLoader` (także `gpu`: `normalize=True` i `to_tensor=False`), `load_mnist` | właściwości; `network` dla pobierania | testy + xfail K-223, K-274–K-278 | Codex · medium |
| F2.6N | N | Naprawa K-223, K-274–K-278; `drop_last` | jw. | zielone na CPU i GPU; L2 | Codex · high |
| F2.6a | T | Części pętli treningowej: `GradientProcessor` (D-064), `SchedulerManager` bez schedulerów, `accuracy`, `History`, `bar` | pętla w PyTorchu, `clip_grad_*`, scikit-learn | testy + xfail K-258, K-279–K-281, K-289, K-290 | Codex · high |
| F2.6aN | N | Naprawa K-258, K-279, K-280, K-281, K-289, K-290 | jw. | zielone; L2 | Codex · high |
| F2.7 | T | `Trainer`: `train`, `evaluate`, akumulacja, AMP (uwaga pod tabelą), historia; kontrakt `to_compute()` (D-062) | ta sama pętla w PyTorchu, `torch.amp.GradScaler`; przeuczenie partii (`slow`) | testy + xfail K-245, K-252, K-257, K-282–K-285 | Codex · xhigh |
| F2.7N | N | Naprawa K-245, K-252, K-257, K-282–K-285 | jw. | zielone na CPU i GPU; Trainer = L3 | Codex · xhigh |
| F2.8 | S | `examples/01_mlp_mnist.py` — trening na CPU i po `use_gpu()`; czasy do STATUS.md | accuracy na zbiorze testowym | ≥ 97% na CPU i GPU → **M1** | Codex · medium |
| F2.9 | R | Punkt kontrolny F2 → potwierdzenie M1, rozpisanie F3 | | plan zaktualizowany | Claude Code · xhigh |

Przeglądy C (Claude Code · high, po F2.7N xhigh): zalecane po F2.1N, F2.2N, F2.3N, F2.5N, F2.6aN i F2.7N, opcjonalne po F2.4N i F2.6N.
Gotowe prompty są w §6.

*Uwaga do F2.5 (Z-032):* `SGDMomentum` liczy `v = beta*v + (1-beta)*grad`, a `torch.optim.SGD` `v = beta*v + grad`.
Przy stałym kroku wyniki są równe, gdy PyTorch dostanie `lr * (1 - beta)`. `dampening=beta` nie pasuje, bo PyTorch
pomija je w pierwszym kroku. Inny wzór to konwencja biblioteki, nie błąd, więc test nie zgłasza go jako K.
`SGD` zostaje bez momentum i nesterova: momentum ma osobna klasa, a wersję Nesterova można dodać w F8.

*Uwaga do F2.7 (Z-048, Z-051):* po ostatnim `backward` akumulacji `Trainer` najpierw odskalowuje gradienty, potem wywołuje
`process` (clipping), krok i `update_scale()`. Inf/nan pomija krok, obniża skalę i też kończy się `update_scale()`,
inaczej skalowanie zostaje włączone dla następnego treningu (K-245). Testy z markerem `gpu` mają padać po usunięciu
`update_scale()` z `Trainer`.

*Uwaga do F2.6a:* zadanie wydzielone z F2.7. W sondzie `Trainer` zatrzymywał się kolejno na ośmiu błędach, z których trzy
leżą w tych komponentach. Osobne testy pozwalają naprawić je bez mieszania z kolejnością kroków AMP.

Po F2.8: W2 (dane dla strony, niżej).

### F3 — Pełne `nn`  *(szkic — rozpisze punkt kontrolny F2)*

Każda grupa to T + N, w tej kolejności. Uwagi „sonda” pochodzą z F1.11: klasa została utworzona i uruchomiona (forward, a gdzie się dało
backward) na CPU. Transformera (gr. 10) i GPU sonda nie objęła.

0. **Domknięcie rdzenia** (przed `CheckpointBlock` i Transformerem): `checkpoint` odtwarza stan generatora losowego (K-106) i ustawienia
   `autocast` (K-253) przy ponownym liczeniu, jak `torch.utils.checkpoint` z `preserve_rng_state=True`; czytelny błąd dla gradientu
   liczb zespolonych (K-109, D-060); `Tensor(np.int64(300), dtype="uint8")` i listy spoza zakresu → błąd jak w PyTorchu (K-220);
   `ops.slice` z tablicą hosta i indeksem na GPU (K-221); `visualize` w konsoli cp1250 (K-099). Wyrocznia: PyTorch. Effort: xhigh
   dla K-106 i K-253, reszta medium, więc warto podzielić na dwie pary.
1. **Konwolucje i pooling:** `conv_nd`, `conv_transpose_nd`, `depthwise_separable`, MaxPool, AveragePool, global pooling
   (vs `torch.nn.functional.conv{1,2,3}d`, `conv_transpose*`, stride/padding/groups/dilation). Błędy zasłaniają się kolejno: K-060
   (`auto`), K-203 (zerowane atrybuty), K-299 (`transpose` z krotką), K-162 (zapis do bufora), K-013 (nazwy operacji). W N także K-161
   (rozmiar wyjścia z dylatacją), K-169 (wspólny `_to_tuple`), K-265 (fan bez osi `groups`), K-291 (`MaxPool2D`). Sonda: `AveragePool2D`
   i `GlobalAveragePool2D` działają.
2. **Normalizacje warstw:** BatchNorm 1/2/3D (running stats train/eval, zapis w `state_dict`), LayerNorm, GroupNorm, InstanceNorm, RMSNorm
   vs `torch.nn`. K-292 (`BatchNorm1D` dla (N, C)), K-293 (`InstanceNorm`). Sonda: BatchNorm 2D/3D, LayerNorm i RMSNorm wykonują forward
   i backward, wartości niesprawdzone. Effort: xhigh (running stats).
3. **Embedding i warstwy pomocnicze:** Embedding, positional encoding, patch embedding/merging, `ClassEncoding`, `Reshape`, `Concat`,
   `LambdaLayer`, `DropPath`, `CheckpointBlock` (po gr. 0). K-098 (hook w składni JAX-a), K-294 (`Embedding` dla (N, T)), K-295
   (`ClassEncoding`). `PatchEmbedding` blokuje K-268, który naprawia F2.3N. Sonda: positional encoding, DropPath, LambdaLayer
   i CheckpointBlock działają.
4. **Rekurencyjne:** RNN/LSTM/GRU (komórki i wrappery) vs torch — **uwaga na kolejność bramek przy kopiowaniu wag**; ConvLSTM po gr. 1.
   K-061 (wrappery nie powstają), K-296 (komórka użyta samodzielnie nie inicjalizuje wag), K-265 (układ wag `(n_in, hs)`).
5. **Pozostałe straty:** Focal, Huber, KL, Dice, Triplet (YOLOLoss → F7). K-231: `Focal` nie daje się utworzyć, a jej docstring nie
   zgadza się z `ops.focal`. Ten sam błąd konstruktora ma `GANLoss`, więc naprawić oba.
6. **Pozostałe 19 optymalizatorów** — wiersze w tabeli testów z F2.5; torch gdzie istnieje odpowiednik, inaczej wzór z publikacji.
   Wspólne błędy: K-271 (zanik po kroku, 18 plików), K-270 (zanik wyłączony mimo argumentu: Adan, QHAdamW, RAdamW, Ranger21, RMSProp),
   K-288 (wspólny licznik kroków). Osobne: K-222 (`AdaFactor`), K-297 (`RAdamW` urwany w połowie `step`). Sonda: pozostałe wykonują
   krok, wzory niesprawdzone. Do podziału na dwa zadania: pochodne Adama i reszta.
7. **22 schedulery + LR finder** (sekwencja LR vs `torch.optim.lr_scheduler` lub wzór). K-226: `WarmRestartsCosineAnnealing` nie daje się
   utworzyć. K-254: przerwany `LRFinder` zostawia włączone skalowanie AMP. Test z markerem `gpu`: po przerwaniu na inf `scale_loss` przy
   wyłączonym AMP nie zmienia straty. Drugi test ma padać po usunięciu `update_scale()` (Z-050, Z-051).
8. **Regularyzatory** (bez zamrożonych) + `nn/normalization/` (SpectralNorm, WeightNorm; K-097, wymaga decyzji co do K-015) + dokończenie
   warstwy-wrappera `nn/layers/spectralnorm.py` (typ F, D-007): `SpectralNorm(layer)` korzysta z `nn/normalization/spectralnorm.py`,
   wywołuje opakowaną warstwę raz; wyrocznia: `torch.nn.utils.spectral_norm`. K-298: `L2`, `ElasticNet` i `MaxNorm` liczą
   `param ** 2` na `Parameter`, który nie ma operatorów.
9. **ResBlocki, Inception, DeepSupervision** — kształty, przepływ gradientu, przeuczenie partii. Po gr. 1 i 2.
10. **Transformer:** kernele attention vs `torch.nn.functional.scaled_dot_product_attention`, MHA vs `torch.nn.MultiheadAttention`, maski,
    rotary, bloki encoder/decoder, ViT, Swin (K-035). W N także K-205 (forward causal attention rzuca `TypeError`), K-232 (`Transformer`
    podaje `DecoderBlock` nieistniejący argument `cross_attn`, więc GPT-2 nie daje się utworzyć) i K-269 (wspólna waga z embeddingiem).
    Do podziału: attention (xhigh), bloki i modele (high).
    Przed przykładem M3: tokenizer — T+N dla K-046 (Unigram `decode()` obcina białe znaki; cykl encode/decode).
11. **Przykłady:** `examples/02_cnn_cifar10.py` (**M2**), `examples/03_char_gpt.py` (**M3**). Potem W3 (dane dla strony, niżej).

Zależności: 0 → 3 i 10; 1 → 2, 4 (ConvLSTM) i 9; 3 → 10. Grupy 5–8 nie zależą od 1–4 i mogą iść wcześniej, gdyby któraś utknęła.

### F4 — Ekosystem treningu  *(szkic)*

Pełny `Trainer`: metryki (vs `sklearn.metrics` gdzie się da), callbacki (EarlyStopping, ModelCheckpoint),
FreezeManager (+ decyzja: `requires_grad=False` czy pomijanie w optymalizatorze), GradientProcessor,
SchedulerManager, GradsLogger, History (zapis/odczyt/wykres); **zapis i odczyt modelu + optymalizatora**
(punkt z TODO), wznowienie treningu; AMP w trenerze; benchmark CPU vs GPU. Opcjonalnie: GitHub Actions
uruchamiające szybkie testy na CPU.
K-023: niezdefiniowane `ops` i `box_iou` w metrykach. K-286: `Trainer` woła callbacki z innymi argumentami, niż one przyjmują,
a `stop_training` nikt nie czyta. Zapis i odczyt: K-272 (stan optymalizatora przepada, bo kluczami są kopie parametrów, więc klucze
powinny być nazwami z `named_parameters`), K-234 (liczby zespolone w `serialize_value`), brakujące i nadmiarowe klucze
oraz niezgodne kształty w `load_state_dict` → czytelny błąd, jak `strict=True` w PyTorchu.

### F5 — Klasyczne ML  *(szkic)*

Każdy podpakiet `ml/` (linear, tree, ensemble, svm, naive_bayes, neighbors, cluster, decomp, recommender,
preprocessing) jako para T/N; wyrocznia: scikit-learn na danych syntetycznych i iris/wine/diabetes
(z `sklearn.datasets`, w testach). Dla modeli losowych (las, k-means) porównuj jakość (accuracy, inertia)
z tolerancją, nie dokładne wartości. Punkty ML z TODO. → **M4**.
W `linear` test z markerem `gpu`: `LogisticRegression` z AMP, skala rośnie według reguły skalera, a usunięcie
`update_scale()` daje porażkę (Z-051).
K-224: `KMeans` i `MiniBatchKMeans` nie działają na GPU, więc w `cluster` potrzebny jest też test z markerem `gpu`.

### F6 — Dane  *(szkic)*

`data/dataloader` (collate, splity vs `sklearn.model_selection`), `data/datasets` (testy `network`,
checksumy, cache), `data/augmentation` (właściwości: kształty, zakresy, determinizm z seedem, odwracalność
gdzie ma sens), `data/synthetic` (kształty, seedy, porównanie z `sklearn.datasets.make_*` gdzie analogiczne).
W `data/synthetic` naprawić K-225 (generatory kształtów na GPU, test z markerem `gpu`) oraz K-227–K-229 (wyjątki na CPU).
K-030: zdecydować, czy wyeksportować `data/synthetic/train_test_split_interactions.py`. Reszta K-030 jest naprawiona w F1.1.
K-059 (D-059): extra `data` (Pillow, SciPy, NLTK) w `pyproject.toml`, importy dalej leniwe, a brak pakietu daje błąd z poleceniem
instalacji. Testy dla Olivetti, SVHN (`.mat`), `WordNetSynonyms`, `ImageDataset` i `CSVImageDataset`.
Może iść równolegle z F3–F5 (zależy tylko od rdzenia).

### F7 — Zoo modeli i rzeczy zaawansowane  *(szkic)*

Wszystkie modele: test L1 (forward na małym wejściu, kształt wyjścia, liczba parametrów vs publikacja,
gdzie ma sens). Po jednym na rodzinę do L3: ResNet, GPT-2 (mały), U-Net, DDPM (dane 2D), GAN (mieszanina
gaussów), LoRA (finetuning). Detekcja: box utils, NMS, YOLOLoss; FasterRCNN, GoogLeNet, Swin (eksportowane w F1.1, D-015) — L1.
Naprawa skryptów w `examples/` (K-026).
K-233: `ResNet` czyta `self.groups` przed ustawieniem i nie daje się utworzyć. Naprawić przed testami treningu ResNetu.
GAN z AMP (marker `gpu`): K-255 (kary gradientowe mają nie zależeć od S, porównanie z AMP i bez), K-256 (`GAN.step` zwraca
straty pomnożone przez S), aktualizacja skali po kroku D i po kroku G (Z-050, Z-051). Wymaga naprawy `GANLoss` z F3 gr. 5 (K-231).

### F8 — Nowe funkcje  *(szkic)*

Backlog z STATUS.md §7, każda funkcja jako zadanie F (TDD). Na końcu: pochodne 2. rzędu (K-014) →
odmrożenie regularyzatorów; kwantyzacja (odmrożenie, K-021).

**Własne kernele CUDA dla wybranych operacji [PLAN]** (D-026). P: Claude Code · xhigh, E: Codex · xhigh.
Wymaga F1.8 (przełączanie CPU/GPU) i benchmarku z F4.

- *Cel:* przyspieszenie na GPU i materiał edukacyjny o optymalizacji na najniższym poziomie. Publiczne API
  bez zmian, a czytelna wersja NumPy/CuPy zostaje jako wersja podstawowa i punkt odniesienia w testach.
- *Wybór operacji według pomiarów,* nie popularności. Pomiar wstępny na uproszczonym kodzie CuPy (2026-12-11,
  GTX 1060, float32, bez autogradu i bez kodu biblioteki): GELU ~7× szybciej, krok Adama 512×512 ~5× szybciej,
  ReLU bez zysku (to już jeden kernel CuPy), softmax 128×10 ~3× szybciej, ale 65536×64 ~6× wolniej (jeden wątek
  na wiersz). Zysk daje łączenie wielu kroków w jedno przejście. Przed kernelami sprawdź tańsze
  poprawki: zbędne kopie `astype` w `elementwise_op`, aktywacje składane z wielu op-ów w `nn/activations/`.
- *Zakres:* ReLU (najprostszy przykład), GELU (forward i backward, jeden węzeł autogradu), krok Adama,
  softmax (przykład, kiedy kernel szkodzi; w bibliotece tylko wersja szybsza od CuPy).
- *Do ustalenia w etapie P:* miejsce kodu (propozycja: `core/backend/kernels.py`), sposób wyboru wersji
  w op-ie, przełącznik, zachowanie przy AMP. Kernele kompilowane dopiero przy użyciu
  (`cupy.ElementwiseKernel`, w razie potrzeby `cupy.RawKernel`). Bez nowych zależności, a import bez CuPy ma działać.
- *Gotowe, gdy:* testy `gpu` porównują forward i backward każdego kernela z wersją podstawową i PyTorchem
  (float32 i float64), a `examples/` ma skrypt porównujący czasy CuPy → `cupy.fuse` → własny kernel.

### F9 — Portfolio  *(szkic)*

README (cel, architektura, przykład w stylu PyTorcha), dokumentacja API, przykłady/notebooki, tabela
wyników (dokładność i czas vs PyTorch), zmiana nazwy `epsilon`→`eps` jeśli wybrana, merge do `main`,
tag wersji.

Strona edukacyjna powstaje równolegle z biblioteką, jako osobny projekt według `docs/website/README.md` (D-048).
F9 obejmuje tylko jej domknięcie: W9, podłączenie ostatnich danych i publikację.

### W — Dane dla strony  *(tor równoległy)*

Zadania S, które eksportują wyniki LunarLearn do slotów strony (D-048, Z-031). Rejestr slotów i format JSON:
`docs/website/README.md` §5. Format pola `data` opisuje specyfikacja podstrony.
Żadne zadanie biblioteki na nie nie czeka i nie zmieniają one „Następnego zadania” w STATUS.md §1.

| ID | Kiedy | Sloty | Agent · effort |
|---|---|---|---|
| W1 | po sesji T4 strony, najlepiej po F1.8; biblioteka jest gotowa już dziś | `operations.registry`, `checkpointing.memory`; wspólny zapis slotu do JSON | Codex · medium |
| W2 | po F2.8 (M1); wymaga sesji T1 i T7 | `neural-network.mnist-history`, `optimizers.mnist-loss`, `optimizers.reference-paths` (`SGD`, `SGDMomentum`, `Adam`, `AdamW`), `cpu-gpu.timings`, `home.milestones` (M1) | Codex · medium |
| W3 | po F3 gr. 11 (M2, M3); wymaga sesji T1–T3 | `cnn.cifar10-history`, `cnn.feature-maps`, `attention.trained-maps`, `transformer.samples`, `residual-inception.gradient-norms`, `optimizers.reference-paths` (pozostałe), `home.milestones` (M2, M3) | Codex · medium |
| W4 | po F4; wymaga sesji T5 i T7 | `training.history`, `mixed-precision.scale-history`, `benchmarks.table` (pierwsza wersja) | Codex · medium |
| W5 | po F5 (M4); wymaga sesji T1 i T6 | `ml.reference`, `home.milestones` (M4) | Codex · medium |
| W6 | po F6; wymaga sesji T8 | `data.samples` | Codex · medium |
| W7 | po F7; wymaga sesji T8 | `generative.ddpm-steps`, `generative.gan-steps`, `detection-segmentation.reference`, `finetuning.lora-history`, `model-zoo.parameters` | Codex · medium |
| W8 | po F8; wymaga sesji T7 | `cuda-kernels.timings`, `quantization.error` | Codex · medium |
| W9 | w F9, przed publikacją; wymaga sesji T3 i T7 | `testing.counts`, `benchmarks.table` (wersja końcowa), przegląd wszystkich slotów | Codex · medium |

Miejsce: skrypty w `examples/website/`, wyniki w `examples/website/data/<slot>.json`. Prompt: §6, „Dane dla strony”.

---

## 5. Szablony promptów

Fragmenty w `{klamrach}` uzupełnij z tabeli zadań. Każdy prompt zaczyna się od odesłania do STATUS/PLAN —
`AGENTS.md` agent wczytuje sam (Codex natywnie, Claude Code przez `CLAUDE.md`).
Linia **Agent · effort** nad szablonem to wartość domyślna; jeśli tabela zadań w §4 podaje inną — wygrywa tabela.
Tej linii nie wklejasz do agenta — mówi Tobie, gdzie i z jakim effortem uruchomić prompt.

### 5.1. T — pisanie testów

**Agent · effort:** Codex · high

```text
Zadanie {ID} (typ T — tylko testy). Przeczytaj docs/STATUS.md i opis zadania {ID} w docs/PLAN.md.
Zakres: {moduły/pliki}. Wyrocznia: {torch / sklearn / gradient numeryczny / wzór}.

1. Przeczytaj kod z zakresu i ustal publiczne API do przetestowania.
2. Napisz testy w tests/ (struktura lustrzana do pakietu), porównujące z wyrocznią — nigdy z aktualnym
   wynikiem testowanego kodu. Pokryj: typowe przypadki, kształty brzegowe i broadcasting, wszystkie
   argumenty opcjonalne, backward (check_grad w float64 i/lub porównanie gradientów z torch).
   Dla rodzin obiektów użyj testów tabelarycznych (parametrize po rejestrze specyfikacji).
3. Uruchom testy. NIE zmieniaj kodu biblioteki.
4. Dla każdej porażki ustal przyczynę główną, czytając kod. Dopisz do docs/STATUS.md §6 wpis K-xxx
   (plik:linia, objaw, przyczyna) — jeden K na jedną przyczynę, nie na test — i oznacz testy
   @pytest.mark.xfail(strict=True, reason="K-xxx"). Zanim oznaczysz xfail, upewnij się niezależnie,
   że to kod, a nie test, jest błędny.
   4a. Kontrola czułości: na kopii pakietu poza repo zepsuj po kolei kilka kluczowych linii (znak, oś, stała, pominięty krok)
   i sprawdź, że testy padają. Zmiana, której żaden test nie wykrywa, oznacza brakujący test. Listę zmian podaj w raporcie.
5. Jeśli > ~30% testów pada z jednej nowej przyczyny — zatrzymaj się i zgłoś to, zamiast pisać dalej. Nie dotyczy to K
   wymienionych w prompcie: przypadki, które zasłaniają, sprawdź na kopii z tymczasową poprawką.
6. Zaktualizuj STATUS.md, zacommituj, raport wg AGENTS.md §7 + tabela: grupa testów → wynik → K-xxx.
```

### 5.2. N — naprawa

**Agent · effort:** Codex · high

```text
Zadanie {ID}N (typ N — naprawa). Przeczytaj docs/STATUS.md i opis zadania {ID} w docs/PLAN.md.
Napraw: {lista K-xxx | wszystkie xfaile w tests/...}. Zakres zmian: {pliki/katalogi}.

Zasady:
- Zakres = K z markerów xfail w testach z zakresu + K wymienione wyżej (AGENTS.md §5 pkt 9). Inne otwarte K
  (także z propozycji Z w STATUS.md §8) tylko odnotuj w raporcie.
- Nie modyfikuj testów; jedyny wyjątek to usunięcie markera xfail dla K, który naprawiłeś.
- Naprawiaj przyczynę, nie objaw: żadnych specjalnych przypadków pod test, try/except maskujących błąd,
  sztucznego clippingu. Jeśli ten sam błąd występuje w innych miejscach w zakresie — napraw go wszędzie.
- Jeśli naprawa wymaga zmian poza zakresem, zmiany publicznego API albo decyzji architektonicznej —
  zatrzymaj się i opisz warianty.
- Naprawiaj w miejscu, w stylu istniejącego kodu (AGENTS.md §6.1) — bez przepisywania od zera.
  Docstringi i komentarze po angielsku (AGENTS.md §6.2): uzupełnij je w kodzie, który naprawiasz.
- W opisie commita wyjaśnij dla każdego K: na czym polegał błąd, dlaczego dawał zły wynik
  (z matematyką, jeśli dotyczy), co zmieniłeś.
Na koniec: pełny szybki zestaw `pytest`, `ruff check`, STATUS.md (K → naprawione + sha, poziomy modułów),
commit, raport wg AGENTS.md §7.
```

### 5.3. F — nowa funkcja (TDD)

**Agent · effort:** Codex · high. Jeśli funkcja wymaga decyzji architektonicznej (nowy mechanizm w rdzeniu,
zmiana wielu rodzin klas) — oznacz ją [PLAN] i zrób jako P + E (§5.7, §5.8).

```text
Zadanie {ID} (typ F — nowa funkcja). Przeczytaj docs/STATUS.md i opis zadania w docs/PLAN.md.
Funkcja: {opis, oczekiwane API w stylu PyTorcha, gdzie ma mieszkać}.

1. Sprawdź, co już istnieje w repo (częściowa implementacja, klasa bazowa, pomocnik, podobna klasa
   w tej samej rodzinie) — nowa funkcja ma powstać na tym szkielecie (AGENTS.md §6.1).
   Przedstaw krótko projekt API (sygnatury, kształty, gdzie w pakiecie, na czym bazujesz) i poczekaj na akceptację.
2. Po akceptacji: napisz testy z wyrocznią ({torch/wzór/...}) → commit „{ID}: tests”.
3. Zaimplementuj czytelnie, w stylu sąsiednich plików, z angielskim docstringiem (wzór, kształty, przykład)
   i komentarzami (AGENTS.md §6.2) → testy zielone → commit „{ID}: implement”.
4. Eksport w __init__.py, STATUS.md, raport wg AGENTS.md §7.
```

### 5.4. C — przegląd krzyżowy (uruchom w drugim agencie)

**Agent · effort:** inny agent niż autor zmian (zwykle Claude Code) · high; xhigh dla rdzenia autogradu i F1.8.

```text
Zrób przegląd zmian {ostatniego commita | zakresu <sha>..HEAD} na gałęzi rework. Nie edytuj plików.
Kontekst: AGENTS.md, docs/STATUS.md, zadanie {ID} w docs/PLAN.md.
Sprawdź:
1. Czy testy porównują z niezależną wyrocznią, a nie z wynikiem testowanego kodu? Czy tolerancje są
   uzasadnione? Czy czegoś ważnego nie pominięto (backward, broadcasting, argumenty opcjonalne)?
2. Czy naprawy są poprawne matematycznie i usuwają przyczynę (a nie maskują: try/except, przypadki
   specjalne pod test, poluzowane tolerancje)?
3. Czy zmiany wychodzą poza zakres zadania albo zmieniają publiczne API bez wpisu w STATUS.md?
4. Czy opis commita poprawnie wyjaśnia błąd?
Wynik: lista uwag (poważne / drobne) z plik:linia i uzasadnieniem. Jeśli nie ma uwag — napisz to wprost.
```

### 5.5. R — punkt kontrolny / aktualizacja planu

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po {fazie Fx | zadaniu ID}. Typ R: nie edytuj kodu biblioteki ani testów.

1. Przeczytaj docs/STATUS.md, docs/PLAN.md i `git log` od ostatniego punktu kontrolnego.
   Uruchom `pytest -m "not network"` (oraz `pytest -m gpu`, jeśli CuPy jest dostępne) i zbierz statystyki:
   passed / failed / xfailed per obszar, czas domyślnego `pytest` (budżet < 2 min) oraz
   `ruff check lunarlearn --statistics` (trend vs poprzedni punkt kontrolny).
2. Oceń:
   - co osiągnięto vs kryteria fazy i kamienia milowego;
   - otwarte K: które blokują następną fazę, jakie wzorce błędów się powtarzają (kandydaci na jedno
     zadanie mechaniczne);
   - które zadania okazały się za duże/za małe, co poszło źle w workflow;
   - czy jakaś decyzja z STATUS.md wymaga rewizji; nowe pytania do mnie;
   - KAŻDĄ otwartą propozycję z STATUS.md §8 (`Z-xxx`, statusy `otwarta` i `pilna`): przyjąć, odrzucić
     czy zmodyfikować — z uzasadnieniem.
3. Zaproponuj zmiany w docs/PLAN.md (uwzględniając przyjęte `Z-xxx`):
   - zanim napiszesz prompty, zrób sondę następnej fazy: tymczasowymi skryptami poza repo utwórz i uruchom każdą klasę
     z jej zakresu i porównaj z wyrocznią. Znalezione błędy zapisz jako K i wpisz do promptów;
   - rozpisz szczegółowo zadania następnej fazy (ID, typ, zakres plików, wyrocznia, kryterium ukończenia,
     agent i effort wg zasad z §2) i dopisz do §6 sekcję tej fazy: gotowy prompt dla KAŻDEGO zadania w kolejności
     wykonania — T i N jako osobne wpisy, każdy z linią „Agent · effort”, zadania [PLAN] jako para P + E,
     gotowe prompty przeglądu `<ID>-C` (na bazie §5.4, pod konkretne zadanie, bez pól do uzupełnienia) tam, gdzie
     zalecane, a jako ostatni wpis fazy — prompt jej punktu kontrolnego R;
     zadania dodane lub zmienione w bieżącej fazie też muszą mieć wpis w §6 we właściwym miejscu;
   - oceń, czy przydział agentów i effortu się sprawdził (np. zadania high, które wymagały kilku podejść →
     xhigh; zadania xhigh, które były proste → high) i zaproponuj korektę zasad w §2;
   - popraw szkic dalszych faz; dodaj zadania wynikające z nowych K;
   - zaproponuj poprawki do AGENTS.md, jeśli agenci powtarzają ten sam błąd procesu.
4. Pokaż mi propozycję (podsumowanie, tabela Z-xxx → rekomendacja, pytania). Po mojej akceptacji wprowadź
   zmiany, dopisz wpis w PLAN.md §7 „Historia zmian planu”, zaktualizuj STATUS.md §1 i statusy w §8
   (`przyjęta → <co zmieniono>` / `odrzucona — <powód>`) i zacommituj: "plan: checkpoint {Fx}".
```

### 5.6. D — diagnoza

**Agent · effort:** Claude Code · xhigh

```text
Typ D — diagnoza, bez naprawiania. Przeczytaj docs/STATUS.md.
Problem: {objaw, test, komunikat błędu, K-xxx}.
Ustal przyczynę główną (możesz uruchamiać kod i pisać tymczasowe skrypty poza repo). Przedstaw:
przyczynę z plik:linia, zasięg (gdzie jeszcze występuje ten wzorzec), 1–3 warianty naprawy z wadami
i zaletami, rekomendację. Zapisz/uzupełnij wpis K-xxx w STATUS.md i zacommituj tylko STATUS.md.
```

### 5.7. P — plan zadania [PLAN] (etap planowania)

**Agent · effort:** Claude Code (Opus) w plan mode (Shift+Tab) · xhigh

```text
Zadanie {ID} — etap P (planowanie, [PLAN]). Pracujesz w trybie planowania: nie zmieniaj kodu ani testów.
Przeczytaj docs/STATUS.md ({K-xxx, D-xxx}), opis {ID} w docs/PLAN.md, AGENTS.md §8 i docs/plans/README.md.
Cel: {…}.
Plan ma zawierać: {lista oczekiwań z opisu zadania}.

1. Zbadaj kod. Możesz uruchamiać komendy tylko do odczytu (np. import w `python -c`, `pytest`, grep).
   Nie opieraj się wyłącznie na docs/arch/00-inventory.md — może być nieaktualny.
2. Przedstaw plan: decyzje z odrzuconymi wariantami, kroki, ryzyka, pytania do mnie. Poczekaj na akceptację.
3. Po akceptacji zapisz plan do docs/plans/{ID}.md wg szablonu z docs/plans/README.md (status: zaakceptowany,
   baza = bieżący sha). Plan musi być samowystarczalny — wykona go inny agent (Codex), który nie zna tej
   rozmowy. Podziel kroki na sesje i przy każdej sesji podaj agenta i effort (zasady: docs/PLAN.md §2).
4. Zacommituj tylko plik planu: "plan: {ID} implementation plan". Nie implementuj.
   Raport: podsumowanie planu w 5–10 punktach + lista sesji (numer, zakres, agent, effort).
```

**Wariant „rewizja”** — gdy etap E zatrzymał się (status planu `wstrzymany`). Agent · effort: jak wyżej.

```text
Zadanie {ID} — rewizja planu. Plan docs/plans/{ID}.md ma status „wstrzymany”, powód w §7 planu.
Przeczytaj plan, docs/STATUS.md i `git log` od commita bazowego planu; sprawdź stan kodu, na którym
wykonawca stanął. Nie zmieniaj kodu ani testów.
Zaproponuj poprawki planu (co zmienić i dlaczego) i poczekaj na akceptację. Po akceptacji nanieś je:
zachowaj odhaczone kroki, w §7 wpisz rozstrzygnięcie, zmienione kroki oznacz „(rew. {data})”,
status „zaakceptowany”. Commit tylko pliku planu: "plan: {ID} revision". Nie implementuj.
```

### 5.8. E — realizacja planu (etap wykonania)

**Agent · effort:** Codex · effort podany przy sesji w pliku planu (domyślnie high)

```text
Zadanie {ID} — etap E: realizacja zaakceptowanego planu, sesja {N} (kroki {od–do}).
Przeczytaj docs/STATUS.md, opis {ID} w docs/PLAN.md, AGENTS.md §8, docs/plans/README.md
i CAŁY plan docs/plans/{ID}.md. Wykonujesz tylko sesję {N}.

Zasady:
- Plan jest zaakceptowany i wiążący — nie projektuj od nowa. Decyzje z §3 planu traktuj jak decyzje właściciela.
- Najpierw sprawdź, czy stan repo zgadza się z planem: poprzednie sesje odhaczone, pliki i funkcje z §2
  planu istnieją, testy wymienione jako zielone są zielone. Jeśli nie — zatrzymaj się i zgłoś.
- Ustaw status planu „w realizacji” (jeśli jeszcze nie jest).
- Kroki wykonuj po kolei. Po każdym: weryfikacja podana w planie → odhaczenie [x] w pliku planu → commit
  z komunikatem z planu (plik planu w tym samym commicie).
- Drobne odstępstwa, które nie zmieniają decyzji z §3 (nazwa pomocniczej zmiennej, kolejność edycji,
  dodatkowy import) — wykonaj i zapisz w §7 planu.
- Punkt stopu z §5 planu, krok niewykonalny lub sprzeczny z kodem, weryfikacja nie przechodzi po 2–3
  podejściach → zatrzymaj się: w §7 planu opisz, co się stało i jakie widzisz warianty; status „wstrzymany”;
  commit tylko planu i STATUS.md; zgłoś. Nie obchodź problemu.
- Obowiązują wszystkie zasady AGENTS.md (zakres, testy §5, styl §6.1, angielskie komentarze i docstringi §6.2).
Na końcu sesji: pełny szybki `pytest`, `ruff check`, STATUS.md. Jeśli to ostatnia sesja planu — status
„zrealizowany” i uzupełniony §8 Wynik. Raport wg AGENTS.md §7 + które kroki zrobione i co jest następną sesją.
```

---

## 6. Gotowe prompty — kolejka zadań

**Idź po kolei od góry.** Ta sekcja to kompletna kolejka: każde zadanie z tabel §4 ma tu wpis w kolejności
wykonania — także naprawy N, punkty kontrolne R (ostatni wpis każdej fazy) i zalecane przeglądy C (wpisy `<ID>-C`).
Gdzie jesteś: STATUS.md §1 „Następne zadanie”. Zadanie bez wpisu tutaj = błąd planu — zgłoś go, zamiast
składać prompt samemu z szablonu.

Nad każdym promptem: **Agent · effort** — gdzie go uruchomić i z jakim effortem (tej linii nie wklejasz).
Zadania [PLAN] mają dwa prompty: **P** (Claude Code, plan mode) i **E** (Codex, po jednej sesji planu).
Każdy prompt = nowy czat (§2).
Przegląd `<ID>-C` uruchamiasz po zakończeniu zadania, w innym agencie niż autor zmian. Uwagi poważne → poprawka
w nowym czacie autora albo wpis K w STATUS.md.

Prompty dla kolejnej fazy dopisuje tu jej poprzedzający punkt kontrolny R (szablon §5.5); nowe zadanie dodane
między punktami kontrolnymi (decyzja właściciela, przyjęta propozycja Z) dostaje wpis w odpowiednim miejscu kolejki.

### Faza F0

#### F0.0 — zmiana nazwy pakietu na `lunarlearn`

**Agent · effort:** Codex · medium

```text
Zadanie F0.0 (typ S — mechaniczne). Przeczytaj docs/STATUS.md (D-019) i opis F0.0 w docs/PLAN.md.
Cel: pakiet importuje się jako `lunarlearn` (małe litery, PEP 8). Nazwa projektu w zwykłym tekście
zostaje „LunarLearn” — jak „PyTorch” / `torch`. Nie naprawiaj żadnej logiki, nie zmieniaj niczego poza nazwą.

Reguła: małe litery wszędzie, gdzie nazwa jest kodem albo ścieżką — katalog, `import`/`from`, ścieżki
(`lunarlearn/nn/...`), nazwy modułów w backtickach i w przykładach kodu (`lunarlearn.core.use_gpu`).
„LunarLearn” zostaje w prozie: nagłówki i opisy w docs/, zdania w docstringach („Core tensor object for
LunarLearn.”), prefiks komunikatów `[LunarLearn]`, opis argparse.

1. Sprawdź, że drzewo robocze jest czyste. Zmień nazwę katalogu dwuetapowo — Windows i git z
   core.ignorecase=true nie zauważą samej zmiany wielkości liter:
     git mv LunarLearn lunarlearn_tmp
     git mv lunarlearn_tmp lunarlearn
   Sprawdź `git status`: pliki mają być widoczne jako przeniesione (renamed), a katalog na dysku
   ma nazwę `lunarlearn`. Plik tekst.txt przenosi się razem z katalogiem — to jedyna dozwolona operacja
   na nim (nie czytaj go, nie edytuj, nie usuwaj).
2. Zamień importy w lunarlearn/ (pomijając tekst.txt i pliki .pyc): `from LunarLearn` → `from lunarlearn`,
   `import LunarLearn` → `import lunarlearn` (ok. 1070 linii w ~320 plikach). Zachowaj kodowanie i końce
   linii plików — diff ma zawierać tylko zmienione linie.
3. Pozostałe wystąpienia w lunarlearn/ (ok. 9: docstringi w core/backend/backend.py, core/tensor/tensor.py,
   core/engine/engine.py, nn/layers/activation.py, train/callbacks/gradient_check.py; komunikaty
   w core/backend/config.py) — rozstrzygnij wg reguły wyżej. Odwołania do modułów
   (np. `lunarlearn.activations.ACTIVATIONS`) → małe litery, nie poprawiaj przy tym ich treści
   (np. błędnej ścieżki `lunarlearn.backend` w backend.py:8 — zapisz ją jako K w STATUS.md).
4. Dokumentacja: AGENTS.md, CLAUDE.md, docs/STATUS.md, docs/PLAN.md, docs/plans/README.md — ścieżki,
   importy i komendy (np. `ruff check lunarlearn tests`, `lunarlearn/tekst.txt`) wg tej samej reguły.
   docs/arch/00-inventory.md to wygenerowany snapshot — nie przepisuj go; dopisz pod tytułem notkę:
   „Od zadania F0.0 pakiet nazywa się `lunarlearn`; ścieżki `LunarLearn/…` w tym dokumencie czytaj
   jako `lunarlearn/…`”. TODO.txt zostaw bez zmian.
5. Weryfikacja:
   - `git grep -nE "(from|import) LunarLearn|LunarLearn[./]" -- . ":!lunarlearn/tekst.txt" ":!docs/arch/00-inventory.md"`
     zwraca tylko pliki .pyc (zostaną usunięte z gita w F0.1) — każde inne trafienie wyjaśnij lub popraw;
   - `python -c "import lunarlearn.tokenizer"` działa (przed zmianą importował się tylko tokenizer —
     pozostałe podpakiety nadal mają się nie importować z dotychczasowych powodów K-001/K-002,
     ale komunikat błędu nie może dotyczyć nazwy `LunarLearn`);
   - `python -c "import LunarLearn"` → ModuleNotFoundError (stara nazwa zniknęła).
6. STATUS.md: §1 → następne zadanie F0.1; ewentualne nowe K. Jeden commit z samą zmianą nazwy
   „F0.0: rename package LunarLearn -> lunarlearn” (w opisie: dlaczego PEP 8, reguła proza vs kod,
   że stare zapisane pliki serializacji z `LunarLearn.` w `module` nie wczytają się — dziś żadnych nie ma).
   Raport wg AGENTS.md §7.
```

#### F0.1 — infrastruktura repo

**Agent · effort:** Codex · medium

```text
Zadanie F0.1 (typ S). Przeczytaj docs/STATUS.md i opis F0.1 w docs/PLAN.md. Nie zmieniaj kodu w lunarlearn/.

1. Utwórz .gitignore (Python: __pycache__/, *.pyc, *.egg-info/, build/, dist/, .pytest_cache/,
   .mypy_cache/, .ruff_cache/; .DS_Store; .claude/settings.local.json; katalog cache pobieranych zbiorów
   danych — sprawdź w lunarlearn/data/datasets/utils.py, gdzie jest zapisywany).
2. Usuń z indeksu gita śledzone śmieci (`git rm -r --cached` dla __pycache__, *.pyc, .DS_Store) —
   pliki na dysku mogą zostać. NIE usuwaj lunarlearn/tekst.txt.
3. Utwórz pyproject.toml (setuptools): nazwa `lunarlearn`, requires-python >= 3.10, pakiety z
   katalogu lunarlearn (z lunar_config.yaml jako package data), zależności: numpy, pyyaml.
   Extras: `gpu` = [cupy-cuda12x], `regex` = [regex], `dev` = [pytest, ruff, scikit-learn, torch, regex].
   Sekcja [tool.pytest.ini_options]: testpaths = ["tests"], markery slow/gpu/network,
   domyślnie `-m "not slow and not gpu and not network"`. Sekcja [tool.ruff] z rozsądnymi regułami (E9, F, B).
4. Utwórz środowisko: `conda create -n lunarlearn python=3.12 -y`, w nim `pip install -e ".[dev]"`.
   Torch w wersji CPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
   Sprawdź `nvidia-smi` i wersję CUDA; jeśli jest karta — zainstaluj właściwy wariant CuPy i sprawdź
   `python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"`. Wynik zapisz w STATUS.md.
5. Zaktualizuj AGENTS.md §4, jeśli komendy różnią się od opisanych. STATUS.md: K-029 → naprawione,
   §1 → następne zadanie F0.2. Commit „F0.1: …”. Raport wg AGENTS.md §7.
```

#### F0.2 — szkielet testów

**Agent · effort:** Codex · high — helpery (`check_grad`, `assert_close_torch`) są wyrocznią dla całego projektu.

```text
Zadanie F0.2 (typ S). Przeczytaj docs/STATUS.md i opis F0.2 w docs/PLAN.md. Nie zmieniaj kodu w lunarlearn/.
Biblioteka jeszcze się nie importuje (K-001, K-002) — wszystko, co importuje LunarLearn, rób leniwie
(wewnątrz fixture/testu), żeby samo zbieranie testów nie wybuchało.

1. tests/helpers/ (zwykły pakiet z __init__.py), niezależny od LunarLearn:
   - numeric_grad(f, *arrays, eps) — gradient metodą różnic centralnych na tablicach NumPy float64;
   - check_grad(fn, inputs, ...) — uruchamia fn na tensorach LunarLearn, robi backward z losowym
     gradientem wyjścia, porównuje z numeric_grad; czytelny komunikat różnicy (max abs/rel err, indeks);
   - assert_close_torch(ours, theirs, rtol, atol) — akceptuje Tensor LunarLearn / numpy / cupy / torch;
   - to_torch(...)/from_torch(...) do kopiowania wag między implementacjami.
   Domyślne tolerancje: float64 rtol=1e-6 atol=1e-8; float32 rtol=1e-4 atol=1e-5 — w jednym miejscu.
2. tests/helpers/test_helpers.py — przetestuj helpery na czystym NumPy (np. f(x)=sum(x**3), znany gradient),
   żeby helpery same były wiarygodne.
3. tests/conftest.py: fixture autouse ustawiające seed; fixture `lunar` (leniwy import + CPU + float64
   + mixed precision wyłączone + przywrócenie stanu backendu po teście); fixture `gpu` (skip, gdy brak CuPy).
   Zarejestruj automatyczny skip testów z markerem gpu, gdy CuPy niedostępne.
4. tests/test_imports.py — parametrize po wszystkich podpakietach (lista z docs/arch/00-inventory.md §3,
   bez core.engine) — każdy w osobnym procesie (subprocess), żeby błąd jednego nie psuł reszty.
   Obecne porażki oznacz xfail(strict=True) z odpowiednim K.
5. tests/test_backend_guard.py — test-strażnik: żaden plik w lunarlearn/ nie zawiera na poziomie modułu
   przypisań `xp = backend.xp`, `DTYPE = backend.DTYPE`, `C_DTYPE = backend.C_DTYPE`,
   `MIXED_PRECISION = backend.MIXED_PRECISION` (analiza AST). xfail(strict=True, reason="K-004").
6. Opisz API helperów w STATUS.md §5 (Konwencje). Commit, raport wg AGENTS.md §7.
```

#### F0.3 — pilotaż: testy tokenizera

**Agent · effort:** Codex · high

```text
Zadanie F0.3 (typ T — tylko testy). Przeczytaj docs/STATUS.md i opis F0.3 w docs/PLAN.md.
Zakres: lunarlearn/tokenizer/ (bpe.py, unigram.py, utlis.py). Ten pakiet nie zależy od reszty biblioteki.
Wyrocznia: małe przykłady policzone ręcznie (pokaż obliczenia w komentarzu testu) i właściwości.

Przetestuj m.in.: trening BPE na małym korpusie — kolejność pierwszych merge'y zgadza się z ręcznym
wyliczeniem; encode→decode zwraca tekst wejściowy; tokeny specjalne; nieznane znaki; determinizm;
Unigram — encode/decode, sensowność segmentacji (np. częste słowo = 1 token); builder wzorca regex
(wszystkie kombinacje flag dają poprawne wyrażenie, tryb `unicode=True` z modułem `regex`).
Postępuj wg szablonu T (docs/PLAN.md §5.1, punkty 3–6). Znane: K-022.
```

#### F0.3N — pilotaż: naprawa tokenizera

**Agent · effort:** Codex · high

```text
Zadanie F0.3N (typ N). Szablon: docs/PLAN.md §5.2.
Napraw: K-022 i wszystkie xfaile w tests/tokenizer/. Zakres zmian: lunarlearn/tokenizer/.
Literówkę w nazwie pliku utlis.py → utils.py popraw tylko, jeśli nic poza tokenizer/ go nie importuje
(sprawdź) — zanotuj w STATUS.md.
Po zakończeniu dopisz w raporcie 2–3 zdania: co w workflow T→N zadziałało, a co było niejasne
(to wejście do punktu kontrolnego F0.4).
```

#### F0.4 — punkt kontrolny F0 (R)

**Agent · effort:** Claude Code · high

```text
Punkt kontrolny po fazie F0 (zadanie F0.4). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów. Zakres historii: `git log 3855d8b..HEAD`.

Dodatkowo:
- oceń, czy F0 spełnia kryteria (pip install, pytest, helpery, workflow T→N przećwiczony na tokenizerze);
  wnioski z pilotażu: STATUS.md §1, „Weryfikacja F0.3N” → „Wejście do F0.4”;
- rozpatrz KAŻDĄ otwartą propozycję z STATUS.md §8. Dla Z-004 zaproponuj regułę: przyjęta propozycja Z,
  która rozszerza zakres zadania N, musi być wpisana (numery K) do tabeli i promptu tego zadania w PLAN.md —
  agent N naprawia tylko K z markerów xfail albo wymienione w prompcie;
- oceń otwarte K pod kątem F1 (np. K-034 — składnia Pythona 3.10 blokuje import warstw; 175 problemów ruff
  w kodzie biblioteki — czy to osobne zadanie mechaniczne) i stan importów (18 podpakietów stoi na K-001,
  40 na K-002);
- doprecyzuj zadania i gotowe prompty F1 w §6 (zwłaszcza F1.1-P i F1.2); każde nowe lub zmienione zadanie F1
  ma mieć wpis w §6 w kolejności wykonania.
Commit: "plan: checkpoint F0".
```

### Faza F1

#### F1.1 — importy i cykle [PLAN]

##### F1.1-P — plan

**Agent · effort:** Claude Code (Opus) w plan mode · xhigh

```text
Zadanie F1.1 — etap P (planowanie, [PLAN]; typ N). Pracujesz w trybie planowania: nie zmieniaj kodu ani testów.
Przeczytaj docs/STATUS.md (K-001, K-002, K-016–K-019, K-028, K-030, K-034, K-047–K-052, D-015, D-023, D-024),
docs/arch/00-inventory.md §1 i §4, opis F1.1 w docs/PLAN.md, AGENTS.md §6 i §8 oraz docs/plans/README.md.
Cel: wszystkie podpakiety LunarLearn importują się bez błędów (tests/test_imports.py zielony), także bez
zależności opcjonalnych (matplotlib, CuPy), a domyślny `pytest` mieści się w 2 min.

Stan wyjściowy (punkt kontrolny F0.4, sonda na kopii pakietu poza repo): za K-001/K-002 stoją kolejne warstwy
blokad — K-047 (cykl tensor ↔ ops), K-048 (alias `backend` w amp/loss_scaler.py), K-049 (cykl core ↔ amp),
K-050 (cykl Module ↔ BaseLayer przez isinstance), K-051 (~194 importy z __init__ własnego pakietu
w ~170 plikach), K-052 (twardy import matplotlib i cupy). Sondę możesz powtórzyć tą samą metodą: skopiuj
lunarlearn/ do katalogu tymczasowego, nanoś tam poprawki warstwa po warstwie i importuj każdy podpakiet
w osobnym procesie. Nie zmieniaj plików w repo. Zweryfikuj też tests/test_imports.py — inventory może być nieaktualne.

Przedstaw plan i poczekaj na akceptację. Plan ma zawierać:
- gdzie przeniesiesz Stateful (propozycja: lunarlearn/core/stateful.py) i jak zachowasz zgodność
  `from lunarlearn.nn import Stateful` (re-eksport);
- rozwiązanie każdego prawdziwego cyklu (K-047, K-049, K-050) z odrzuconymi wariantami (np. import na dole
  modułu, import leniwy w funkcji, przeniesienie wspólnej zależności niżej) — kryterium: czytelność
  dla strony edukacyjnej i brak zależności od kolejności importów;
- regułę importów z AGENTS.md §6 (moduł definiujący, nie __init__ własnego pakietu) zastosowaną mechanicznie
  do WSZYSTKICH ~194 miejsc (K-051, w tym K-019): reguła + komenda/skrypt AST, który je znajduje, 2–3 przykłady
  „przed → po”, osobna sesja z effortem medium. Importy `from lunarlearn.core import Tensor` spoza core
  (~190 plików) zostaw, chyba że uczestniczą w cyklu — uzasadnij;
- leniwe importy zależności opcjonalnych (K-052) wg AGENTS.md §6;
- K-034: zamiana rozpakowania `*` w indeksie na jawną krotkę (Python ≥ 3.10 zostaje, D-024); weryfikacja:
  `ruff check lunarlearn` bez `invalid-syntax`;
- jak rozwiążesz K-017 (nieistniejący InceptionBranch — usunięcie eksportu i wpis w STATUS.md)
  i K-018 (eksport gradient_check; klasa GradientChecker to przyszła funkcja z backlogu);
- jak sprawdzisz K-028 (importy w train/trainer.py);
- eksport nieeksportowanych modeli (D-015): FasterRCNN (+ publiczne komponenty z faster_rcnn.py),
  GoogLeNet, Swin/SwinTiny/SwinSmall/SwinBase — w __init__.py i __all__, tak jak ich sąsiedzi;
- obsługę markerów w tests/test_imports.py (D-023): xfaile są przypięte do dokładnego komunikatu błędu
  (`_KNOWN_ERRORS`), więc po naprawie jednej warstwy test zmienia się w FAIL z następnym błędem. Plan wskazuje,
  jak wykonawca przepina wyłącznie tabele `_K00x_PACKAGES` / `_KNOWN_ERRORS` na bieżącą blokadę (K z STATUS.md),
  bez zmiany asercji, tak by każda sesja kończyła się bez FAIL;
- przyspieszenie test_imports (D-023): domyślnie jeden podproces importujący wszystkie podpakiety i raportujący
  każdy z osobna; wariant „każdy pakiet w osobnym procesie” z markerem `slow`; zmierz czas domyślnego `pytest`;
- kolejność kroków tak, by po każdym kroku dało się uruchomić test_imports (które podpakiety zielenieją);
- punkt stopu: błąd, który wychodzi po odblokowaniu importu i wymaga naprawy logiki, a nie importu.

Ograniczenia dla wykonawcy, które mają się znaleźć w planie (§5–§6 szablonu): zmieniać tylko importy,
eksporty i przenosiny — bez naprawiania logiki; jedyne dozwolone zmiany testów to te z D-023; każdy nowy
błąd wykryty po odblokowaniu importów (np. AttributeError przy imporcie) zapisać jako K i naprawiać tylko
wtedy, gdy blokuje import.

Po akceptacji: zapisz plan do docs/plans/F1.1.md (sesje z agentem i effortem — wykonawca: Codex),
zacommituj sam plik "plan: F1.1 implementation plan". Nie implementuj.
```

##### F1.1-E — realizacja (powtórz dla każdej sesji planu)

**Agent · effort:** Codex · high (albo effort podany przy sesji w docs/plans/F1.1.md)

```text
Zadanie F1.1 — etap E: realizacja planu docs/plans/F1.1.md, sesja {N}. Szablon: docs/PLAN.md §5.8 — obowiązuje w całości.
Przypomnienie zakresu: tylko importy, eksporty i przenosiny, bez naprawiania logiki. Nowe błędy po odblokowaniu
importów → wpis K w STATUS.md; naprawiaj tylko, jeśli blokuje import. Zmiany w tests/test_imports.py — tylko
te, które plan dopuszcza na mocy D-023 (przepinanie tabel markerów, przyspieszenie testu); poza tym usuwasz
xfaile dla naprawionych K. W ostatniej sesji: uzupełnij STATUS.md §5 (konwencja importów, gdzie mieszka Stateful).
```

##### F1.1-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.1 (importy i cykle) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opis F1.1 w docs/PLAN.md oraz cały plan docs/plans/F1.1.md.
Zakres: commity z `git log --oneline --grep="^F1.1:"` (diff i opis każdego).

Sprawdź:
1. Testy. Czy `test_imports` i strażnik AST (D-025) wykryłyby przywrócony cykl albo import z `__init__` własnego
   pakietu? Czy zmiany w tests/test_imports.py mieszczą się w D-023?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Czy importy leniwe są tylko tam, gdzie przewiduje je plan, a brak zależności opcjonalnej daje czytelny błąd
   dopiero przy użyciu? Czy po przepięciu importów każda nazwa wskazuje ten sam obiekt co wcześniej?
3. Zakres. Czy to tylko importy, eksporty i przenosiny, bez zmian logiki? Czy zmiany nie wychodzą poza zadanie i nie
   zmieniają publicznego API bez wpisu w STATUS.md?
   Czy odstępstwa od planu są zapisane w jego §7?
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd i dlaczego wybrano takie rozwiązanie?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.2 — backend i config

**Agent · effort:** Codex · high

```text
Zadanie F1.2 (typ T+N: najpierw commit z testami, potem commit z naprawą). Przeczytaj docs/STATUS.md
(K-004, K-005, K-006, K-007, K-012, K-031, K-032, K-054, D-013, D-022) i opis F1.2 w docs/PLAN.md.
Zakres: lunarlearn/core/backend/ (backend.py, config.py), lunar_config.yaml, core/tensor/utils.py:156
(K-012), tests/conftest.py i nowe testy w tests/core/backend/.
Nie ruszaj jeszcze wzorca `xp = backend.xp` w innych plikach — to zadanie F1.8. `scatter_add` z
core/tensor/utils.py:204 to K-055 (F1.8) — nie w tym zadaniu.

0. Infrastruktura testów (część T, pierwszy commit):
   - fixture `lunar` i helpery z F0.2 nigdy nie działały na prawdziwym backendzie — uruchom je najpierw;
     błąd w fixture popraw i opisz w commicie;
   - testowy config: w tests/conftest.py, zanim cokolwiek zaimportuje lunarlearn, ustaw LUNAR_CONFIG na
     plik w tests/ (device cpu, dtype float64, mixed_precision false, seed 997). Powód: do F1.8 Tensor i ops
     używają DTYPE skopiowanego przy imporcie (K-004), więc `set_dtype("float64")` w fixture nie zmienia
     domyślnego dtype nowych tensorów. Dodaj test, że w sesji testowej `Tensor([1.0]).dtype` to float64.
     Strażnik K-004 zostaje xfail — on pilnuje właściwej naprawy w F1.8.
1. Testy: set_seed → powtarzalność; set_dtype (float32/float64, odrzucanie innych); no_grad/enabled_grad
   (zagnieżdżanie, przywracanie stanu po wyjątku); config: kolejność źródeł (zmienna LUNAR_CONFIG → plik
   w katalogu roboczym → domyślny plik w pakiecie), klucz `autograd`; import biblioteki nie parsuje sys.argv
   (np. uruchom import w subprocess z dziwnymi argumentami); spójność dtype z configu (K-031).
   Config jest wczytywany przy imporcie — warianty configu testuj w subprocess.
   D-022 / K-054: import nic nie drukuje (subprocess, puste stdout); use_cpu()/use_gpu() nie zmieniają
   stanu globalnego RNG NumPy (porównaj np.random.get_state przed i po); seed z configu ustawiany raz przy imporcie.
   Brak CuPy: w subprocess zablokuj moduł (`sys.modules["cupy"] = None`) → `import lunarlearn` i pakiety
   z tests/test_imports.py działają, gpu_available() == False, use_gpu() rzuca czytelny ImportError.
2. Naprawa (część N, drugi commit): wg testów. Parsowanie CLI zostaw jako jawnie wywoływaną funkcję.
   Domyślne mixed_precision zmień na false w lunar_config.yaml i backend.py (D-013) — z testem domyślnej
   wartości. K-032: popraw ścieżkę w docstringu backend.py (weryfikacja: przykład z docstringu działa).
Między commitami przeczytaj własne testy jak recenzent: czy porównują z wyrocznią, a nie z wynikiem kodu.
Raport wg AGENTS.md §7.
```

##### F1.2-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.2 (backend i config) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opis F1.2 w docs/PLAN.md (§4) i prompt F1.2 (§6).
Zakres: commity z `git log --oneline --grep="^F1.2:"` (diff i opis każdego).

Sprawdź:
1. Testy. Czy porównują z niezależną wyrocznią, a nie z wynikiem testowanego kodu, i czy tolerancje są uzasadnione?
   Czy warianty configu i efekty importu są sprawdzane w subprocess, a nie na już zaimportowanym module?
   Czy pokryto: kolejność źródeł configu, import bez CuPy, brak wydruków i parsowania sys.argv przy imporcie,
   zachowanie stanu RNG, przywracanie no_grad / enable_grad po wyjątku?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Czy ustawienia z configu rzeczywiście trafiają do backendu, a błędna konfiguracja jest zgłaszana (D-027)?
3. Zakres. Czy zmiany nie wychodzą poza zadanie i nie zmieniają publicznego API bez wpisu w STATUS.md?
   Wzorzec `xp = backend.xp` (K-004) i K-055 należą do F1.8 — nie powinny być ruszone.
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd i co zmieniono?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.3a — odblokowanie autogradu: K-003

**Agent · effort:** Codex · high

```text
Zadanie F1.3a (typ T+N: najpierw commit z testami, potem commit z naprawą). Przeczytaj docs/STATUS.md
(K-003, §5 Konwencje) i opis F1.3a w docs/PLAN.md. Szablony: §5.1 (testy), §5.2 (naprawa).
Zakres zmian w bibliotece: tylko to, co wymaga K-003 (core/tensor/tensor.py, ewentualnie parameter.py).
Napraw: K-003. Inne problemy, które wyjdą po drodze → nowe K (zostaną dla F1.3/F1.3N), nie naprawiaj ich.

Dlaczego osobno: Tensor definiuje __eq__ (porównanie elementowe), więc Python ustawia __hash__ = None,
a każda operacja buduje `out._prev = {a, b}` → TypeError. Bez tej poprawki testy F1.3 padłyby w ~100%
z jednej przyczyny.
1. Testy (tests/core/tensor/): Tensor da się umieścić w set/dict, a tożsamość decyduje o równości kluczy
   (jak w PyTorchu: hash z id obiektu); `a == b` nadal zwraca Tensor elementowy (vs torch); prosta operacja
   (`a + b`, `a * b`) buduje graf i backward daje gradient zgodny z torch.
2. Smoke test helperów na prawdziwych tensorach (pierwsze takie użycie): check_grad i assert_close_torch
   dla 1–2 prostych funkcji (np. sum(x * x)). Jeśli porażka wynika z błędu op-a, a nie helpera — K + xfail,
   a helper zweryfikuj na innej funkcji. Jeśli błędny jest helper — zatrzymaj się i zgłoś (to wyrocznia projektu).
3. Test K-012 (Z-007), w commicie testowym: w tests/core/backend/test_backend.py w teście
   `test_checkpoint_reenables_grad_for_recomputation` usuń `monkeypatch` z `Tensor.__hash__` i zastąp funkcję
   tożsamościową nieliniową (np. `v * v * v`), a gradient porównaj z torch. Zachowaj asercje trybu autogradu.
   Powód: obejście zasłania K-003, a tożsamość nie sprawdza odbudowy grafu. Do naprawy oznacz test xfail K-003.
4. Naprawa K-003 w stylu istniejącego kodu, z komentarzem „dlaczego” (to materiał edukacyjny).
Raport wg AGENTS.md §7.
```

##### F1.3a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.3a (odblokowanie autogradu, K-003) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opis F1.3a w docs/PLAN.md (§4) i prompt F1.3a (§6).
Zakres: commity z `git log --oneline --grep="^F1.3a:"` (diff i opis każdego).

Sprawdź:
1. Testy. Czy porównują z niezależną wyrocznią, a nie z wynikiem testowanego kodu, i czy tolerancje są uzasadnione?
   Czy test K-012 (`test_checkpoint_reenables_grad_for_recomputation`) działa bez obejścia `Tensor.__hash__`,
   używa funkcji nieliniowej i zachował asercje trybu autogradu (Z-007)? Czy K-069 i K-070 to błędy biblioteki,
   a nie testu albo helpera `check_grad`?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Czy hash opiera się na tożsamości obiektu także w `Parameter`, a `==` nadal porównuje elementowo?
   Czy operacje budują poprawny graf, gdy ten sam tensor występuje w nich dwa razy (x + x, x * x)?
3. Zakres. Czy zmieniono w bibliotece tylko to, czego wymaga K-003? Czy zmiany nie wychodzą poza zadanie i nie
   zmieniają publicznego API bez wpisu w STATUS.md?
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd, w tym dlaczego `__eq__` odbiera
   klasie `__hash__`?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.3 — testy semantyki autogradu

**Agent · effort:** Codex · xhigh

```text
Zadanie F1.3 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: lunarlearn/core/tensor/tensor.py, parameter.py, utils.py (topo-sort, unbroadcast, ensure_tensor).
Wyrocznia: PyTorch (te same obliczenia na torch.Tensor z requires_grad) + check_grad.
Znane: K-008, K-009, K-010, K-015, K-068, K-069, K-071, K-073, K-074. K-003 i K-070 naprawiono w F1.3a; domyślny dtype w testach to float64 dzięki
testowemu configowi z F1.2 (K-004 do F1.8) — testy zależne od set_dtype() po imporcie oznacz xfail K-004.

Przetestuj co najmniej: tworzenie tensora (skalar, lista, numpy, dtype, requires_grad przy no_grad);
Tensor jako klucz w set/dict (tożsamość); backward skalara i nieskalara z gradientem; akumulację, gdy
tensor użyty wielokrotnie (x+x, x*x, x+x+x, y=a+b; z=y+a, x.sum()+x.sum(); ten sam tensor w kilku gałęziach);
stałą kolejność akumulacji (K-071 — adresy zmieniają się między procesami, więc porównaj kilka procesów); brak aliasowania
(zmiana a.grad nie zmienia gradientu innego tensora); broadcasting w backward; detach, clone, retain_grad,
zero_grad; zachowanie dtype w detach i w wyniku `checkpoint` dla dtype innego niż domyślny (K-068 — testowy
config float64 ukrywa błąd dla float64, więc użyj np. float32 i int32); requires_grad_ i propagację requires_grad; hooki gradientu i aktywacji; graf o głębokości
5000 operacji (bez RecursionError); Parameter: master/compute, gradient trafia do master;
state_dict/load_state_dict; operatory Pythona (+, -, *, /, **, @, porównania, negacja, r-operatory); maski
z porównań w indeksowaniu i `where` (K-069), negacja maski `~` (K-074), typ bool masek oraz
wynik `mask * x`, `x * mask`, `1 - mask` i `mask.sum()` (D-031, porównaj typ i wartości z PyTorchem).
W testach wartości używaj liczb niedokładnych w float16 (np. 0.1), bo dokładne ukryły K-070.
```

#### F1.3N — naprawa autogradu

**Agent · effort:** **Claude Code** · xhigh — inny model niż autor testów F1.3 (§2).

```text
Zadanie F1.3N (typ N — naprawa). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-008, K-009, K-010, K-068, K-069, K-071, K-073, K-074 oraz wszystkie xfaile dodane w F1.3 (poza K-004 — to F1.8) (testy autogradu; lista K w STATUS.md §6
i w markerach xfail). Zakres zmian: lunarlearn/core/tensor/ (tensor.py, parameter.py, utils.py) oraz wspólny
mechanizm autogradu w ops.py (np. elementwise_op), jeśli tam leży przyczyna.

- Testy napisał inny agent. Jeśli uważasz, że test jest błędny — nie zmieniaj go: zatrzymaj się i pokaż dowód
  (wynik PyTorcha, wzór) — AGENTS.md §5.
- K-008 (aliasowanie gradientów) może dotyczyć wielu op-ów: napraw wspólny mechanizm; pojedyncze op-y, których
  nie obejmują testy F1.3, zapisz jako K z adnotacją „→ F1.4N–F1.7N”.
- K-069: maski mają typ bool (D-031). Napraw razem z K-010, bo inaczej `mask * x` zwróci bool. Sprawdź też redukcje
  (`sum`, `mean`) i miejsca w bibliotece, które liczą na maskach zwróconych przez `ops`.
- K-015 (skip_grad) to backlog — nie implementuj, chyba że wymagają tego testy F1.3.
- W opisie commita wyjaśnij matematykę każdej naprawy (to rdzeń — materiał na stronę edukacyjną).
```

##### F1.3N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** **Codex** · xhigh — autorem naprawy jest Claude Code.

```text
Przegląd krzyżowy zadania F1.3N (naprawa autogradu) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opisy F1.3 i F1.3N w docs/PLAN.md (§4) i prompt F1.3N (§6).
Zakres: commity z `git log --oneline --grep="^F1.3N:"` (diff i opis każdego).

Sprawdź:
1. Testy. Diff testów w F1.3N: wyłącznie usunięte markery xfail naprawionych K. Czy jakiś błąd autogradu
   nadal przechodzi niezauważony przez testy z F1.3?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Porównaj z PyTorchem i różnicami skończonymi: akumulację przy wielokrotnym użyciu tensora, brak aliasowania
   gradientów (K-008), unbroadcast, kolejność topologiczną w grafie z rozgałęzieniami, głęboki graf bez
   RecursionError, hooki, `detach` i `checkpoint` z dtype innym niż domyślny (K-068), master/compute w `Parameter`.
   Czy poprawka wspólnego mechanizmu nie psuje pojedynczych op-ów i nie zwalnia pamięci grafu za wcześnie?
3. Zakres. Czy naprawiono tylko K z promptu i z markerów xfail, a reszta trafiła do STATUS.md jako K?
   Czy zmiany nie wychodzą poza zadanie i nie zmieniają publicznego API bez wpisu w STATUS.md?
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd i czy matematyka naprawy jest
   poprawna (to materiał edukacyjny)?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.4 — testy operacji: rejestr + grupa A

**Agent · effort:** Codex · xhigh — projektuje rejestr i strukturę testów dla wszystkich 110 op-ów.

```text
Zadanie F1.4 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: lunarlearn/core/tensor/ops.py — grupa A: elementwise, porównania, logiczne.
Wyrocznia: PyTorch + check_grad (float64). Znane: K-072 (gradient exp, log, sqrt, tanh).

Najpierw utwórz tests/core/ops_registry.py — rejestr WSZYSTKICH publicznych funkcji z ops.py: nazwa,
grupa (A–D), odpowiednik w torch (lub None), generator wejść (małe kształty, w tym przypadki
z broadcastingiem), czy różniczkowalna, po których argumentach. Jeśli podział na grupy z planu jest
niewygodny — zapisz propozycję lepszego jako Z w STATUS.md §8.
Rejestr i testy mają dać się uruchomić także na GPU (CuPy) z markerem `gpu` (Z-011): te same przypadki, wejścia
przez `backend.xp`, wynik sprowadzony na CPU przed porównaniem. Do F1.8 (K-004) backend wybiera się przy imporcie,
więc wariant GPU uruchom w osobnym procesie z configiem `device: gpu` (wzór: testy innych configów, STATUS.md §5).
Część backwardów nie działa dziś na CuPy (K-086) — porażki GPU zapisuj jako K, jak na CPU.

Następnie testy grupy A w tests/core/ (nazwy plików ustal tak, by grupy B–D mogły iść tym samym wzorem
i zapisz konwencję w STATUS.md §5).
Dla każdej funkcji z grupy, parametryzowane po rejestrze: (1) forward vs torch, (2) backward vs torch
i vs check_grad, (3) broadcasting, (4) zachowanie dtype (float32 i float64), (5) argumenty opcjonalne
(axis, keepdims, …). Funkcje bez odpowiednika w torch: wzór/ręczny przykład + check_grad.
Porażki → K + xfail(strict=True) wg szablonu.
```

#### F1.4N — naprawa grupy A

**Agent · effort:** Codex · high

```text
Zadanie F1.4N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-072, wszystkie xfaile w testach grupy A (K wpisane w F1.4 — STATUS.md §6) oraz K z adnotacją „→ F1.4N”.
Zakres zmian: lunarlearn/core/tensor/ops.py (funkcje grupy A wg tests/core/ops_registry.py) i wspólne
pomocniki w core/tensor/. Jeśli przyczyna leży we wspólnym mechanizmie (np. elementwise_op, unbroadcast),
napraw ją raz i uruchom testy autogradu (F1.3) oraz wszystkich istniejących grup op-ów.
```

##### F1.4N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.4N (naprawa op-ów, grupa A: elementwise, porównania, logiczne) na gałęzi rework. Zmiany
napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opisy F1.4 i F1.4N w docs/PLAN.md (§4) i prompt F1.4N (§6).
Zakres: commity z `git log --oneline --grep="^F1.4N:"` (diff i opis każdego);
testy z `git log --oneline --grep="^F1.4:"`.

Sprawdź:
1. Testy. Diff testów w F1.4N: wyłącznie usunięte markery xfail naprawionych K. Przejrzyj też testy z F1.4:
   pisał je ten sam model co naprawę, więc mógł powtórzyć w nich ten sam błąd. Czy porównują z niezależną wyrocznią,
   a nie z wynikiem testowanego kodu, i czy tolerancje są uzasadnione?
   Czy pokryto backward, broadcasting po obu argumentach, float32 i float64 oraz argumenty opcjonalne?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Sprawdź zwłaszcza: sumowanie gradientu po osiach broadcastingu, punkty nieróżniczkowalne (abs w 0, remisy
   w maximum/minimum), brak gradientu w operacjach logicznych i porównaniach, zachowanie dtype.
   Czy ten sam błąd nie został w innych op-ach tej grupy? Czy zmiana wspólnego pomocnika nie psuje innych grup?
3. Zakres. Czy naprawiono tylko K z promptu i z markerów xfail, a reszta trafiła do STATUS.md jako K?
   Czy zmiany nie wychodzą poza zadanie i nie zmieniają publicznego API bez wpisu w STATUS.md?
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd i czy matematyka naprawy jest
   poprawna (to materiał edukacyjny)?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.5 — testy operacji: grupa B

**Agent · effort:** Codex · high

```text
Zadanie F1.5 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: lunarlearn/core/tensor/ops.py — grupa B: redukcje, kształt, indeksowanie, slicing, konkatenacja (przynależność wg tests/core/ops_registry.py).
Wyrocznia: PyTorch + check_grad (float64).
Używaj rejestru i konwencji testów z F1.4 (STATUS.md §5) — uzupełniaj rejestr, nie twórz równoległego.
Dla każdej funkcji z grupy, parametryzowane po rejestrze: (1) forward vs torch, (2) backward vs torch
i vs check_grad, (3) broadcasting, (4) zachowanie dtype (float32 i float64), (5) argumenty opcjonalne
(axis, keepdims, …). Funkcje bez odpowiednika w torch: wzór/ręczny przykład + check_grad.
Porażki → K + xfail(strict=True) wg szablonu.
Znane: K-013 (brak `expand_dims` — test oczekiwanego API, zgodnego z torch.unsqueeze / numpy.expand_dims, jako xfail).
```

#### F1.5N — naprawa grupy B

**Agent · effort:** Codex · high

```text
Zadanie F1.5N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: wszystkie xfaile w testach grupy B oraz K z adnotacją „→ F1.5N”. Dodaj brakujące `ops.expand_dims` (K-013)
w stylu sąsiednich op-ów (docstring Args/Returns, backward).
Zakres zmian: lunarlearn/core/tensor/ops.py (funkcje grupy B) i wspólne pomocniki w core/tensor/.
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów.
```

##### F1.5N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.5N (naprawa op-ów, grupa B: redukcje, kształt, indeksowanie, slicing, konkatenacja) na
gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opisy F1.5 i F1.5N w docs/PLAN.md (§4) i prompt F1.5N (§6).
Zakres: commity z `git log --oneline --grep="^F1.5N:"` (diff i opis każdego);
testy z `git log --oneline --grep="^F1.5:"`.

Sprawdź:
1. Testy. Diff testów w F1.5N: wyłącznie usunięte markery xfail naprawionych K. Przejrzyj też testy z F1.5:
   pisał je ten sam model co naprawę, więc mógł powtórzyć w nich ten sam błąd. Czy porównują z niezależną wyrocznią,
   a nie z wynikiem testowanego kodu, i czy tolerancje są uzasadnione?
   Czy pokryto backward, osie ujemne i krotki osi, keepdims, puste i jednoelementowe wymiary?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Sprawdź zwłaszcza: gradient max/min przy remisach, var/std (ddof), indeksowanie z powtórzonymi indeksami
   (gradienty muszą się sumować), podział gradientu w konkatenacji, `expand_dims` dla osi ujemnych (K-013).
   Czy ten sam błąd nie został w innych op-ach tej grupy? Czy zmiana wspólnego pomocnika nie psuje innych grup?
3. Zakres. Czy naprawiono tylko K z promptu i z markerów xfail, a reszta trafiła do STATUS.md jako K?
   Czy zmiany nie wychodzą poza zadanie i nie zmieniają publicznego API bez wpisu w STATUS.md?
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd i czy matematyka naprawy jest
   poprawna (to materiał edukacyjny)?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.6 — testy operacji: grupa C

**Agent · effort:** Codex · xhigh

```text
Zadanie F1.6 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: lunarlearn/core/tensor/ops.py — grupa C: algebra liniowa, conv/pool/im2col/col2im, upsample (przynależność wg tests/core/ops_registry.py).
Wyrocznia: PyTorch + check_grad (float64).
Używaj rejestru i konwencji testów z F1.4 (STATUS.md §5) — uzupełniaj rejestr, nie twórz równoległego.
Dla każdej funkcji z grupy, parametryzowane po rejestrze: (1) forward vs torch, (2) backward vs torch
i vs check_grad, (3) broadcasting, (4) zachowanie dtype (float32 i float64), (5) argumenty opcjonalne
(axis, keepdims, …). Funkcje bez odpowiednika w torch: wzór/ręczny przykład + check_grad.
Porażki → K + xfail(strict=True) wg szablonu.
Wyrocznie szczegółowo: matmul/linalg vs torch; conv vs torch.nn.functional.conv1d/2d/3d i conv_transpose*
(stride, padding, dilation, groups); pooling vs F.max_pool*/F.avg_pool*; im2col/col2im vs F.unfold/F.fold;
upsample vs F.interpolate. Backward conv/pool zawsze także przez check_grad na małych kształtach.
Dodatkowo dla każdej różniczkowalnej funkcji z grupy (wzór: tests/core/test_ops_b.py, STATUS.md §5):
(6) backward z wejściami w układzie Fortran (`test_backward_fortran_layout`, por. K-139);
(7) hook aktywacji `out * 0.7` zmienia wynik i gradient (`test_activation_hook_replaces_output`). Porażki hooków
to zwykle K-084 (stara pętla hooków) albo K-141 (op złożony z publicznych op-ów): xfail z tym numerem, bez nowego K.
```

#### F1.6N — naprawa grupy C

**Agent · effort:** Codex · xhigh

```text
Zadanie F1.6N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: wszystkie xfaile w testach grupy C oraz K z adnotacją „→ F1.6N”.
Nie naprawiaj K-084 ani K-141 i zostaw ich xfaile w teście hooków — obejmie je F1.7a.
Zakres zmian: lunarlearn/core/tensor/ops.py (funkcje grupy C) i wspólne pomocniki w core/tensor/.
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów. Backward conv/pool/im2col: w opisie commita wyprowadzenie gradientu.
```

##### F1.6N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.6N (naprawa op-ów, grupa C: algebra liniowa, conv/pool/im2col/col2im, upsample) na
gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opisy F1.6 i F1.6N w docs/PLAN.md (§4) i prompt F1.6N (§6).
Zakres: commity z `git log --oneline --grep="^F1.6N:"` (diff i opis każdego);
testy z `git log --oneline --grep="^F1.6:"`.

Sprawdź:
1. Testy. Diff testów w F1.6N: wyłącznie usunięte markery xfail naprawionych K. Przejrzyj też testy z F1.6:
   pisał je ten sam model co naprawę, więc mógł powtórzyć w nich ten sam błąd. Czy porównują z niezależną wyrocznią,
   a nie z wynikiem testowanego kodu, i czy tolerancje są uzasadnione?
   Czy pokryto backward przez check_grad oraz kombinacje stride, padding, dilation i groups?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Sprawdź wyprowadzenia gradientów, zwłaszcza: matmul dla 1D i wsadów z broadcastingiem, conv i conv_transpose
   z niesymetrycznymi parametrami, sumowanie nakładających się okien w col2im, remisy w max-poolingu,
   dzielnik w avg-poolingu z paddingiem, wyrównanie krawędzi w upsample.
   Czy ten sam błąd nie został w innych op-ach tej grupy? Czy zmiana wspólnego pomocnika nie psuje innych grup?
3. Zakres. Czy naprawiono tylko K z promptu i z markerów xfail, a reszta trafiła do STATUS.md jako K?
   Czy zmiany nie wychodzą poza zadanie i nie zmieniają publicznego API bez wpisu w STATUS.md?
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd i czy matematyka naprawy jest
   poprawna (to materiał edukacyjny)?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.6a — uzupełnienie testów grupy C

**Agent · effort:** Codex · high

```text
Zadanie F1.6a (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: tests/core/ops_registry.py i tests/core/test_ops_c.py, grupa C. Wyrocznia: PyTorch + check_grad (float64).
Przeczytaj w docs/STATUS.md „Przegląd F1.6N-C” (§1) i K-163–K-167. Propozycje przyjęte przez właściciela: Z-022, Z-023, Z-024.
Używaj istniejącego rejestru i testów grupy C (forward, backward, układ Fortran, check_grad, złożenia, CPU i GPU).

1. Z-023, kolejność próbek. W `_patches` ustaw `batch = 2` dla wszystkich wymiarów. Dziś przypadki 1D i 3D mają
   jedną próbkę, więc nie sprawdzają, że w kolumnach najszybciej zmienia się indeks próbki.
2. Z-023, `output_padding`. Dodaj po jednym przypadku transponowanej konwolucji 1D, 2D i 3D z niezerowym
   `output_padding`. Obraz wyjściowy ma być większy niż (grid - 1) * stride + dilation * (kernel - 1) + 1 - 2 * padding.
   Wyrocznia musi dostać ten sam rozmiar: przekaż `output_padding` do F.conv_transpose*d, także w gałęzi 3D
   funkcji `_patch_reference`. Przynajmniej w jednym przypadku weź output_padding >= stride (PyTorch pozwala na to,
   gdy output_padding < dilation), bo dopiero wtedy potrzebne jest przycinanie `region` w `_im2col_transpose_grad`.
3. K-163, `solve` jak torch.linalg.solve: wsad macierzy z macierzową i z wektorową prawą stroną, jedna macierz dla
   wsadu prawych stron i wsad macierzy ze wspólną prawą stroną. Gradient współdzielonego operandu sumuje się po wsadzie.
4. K-164, `trace` jak torch.trace: macierz prostokątna daje gradient o kształcie wejścia, a wejście o randze
   innej niż 2 zgłasza ValueError.
5. K-165: `im2col`, `col2im` i `col2im_transpose_gather` przyjmują rozmiar okna i krok typu np.int64 w 1D–3D.
   Wynik taki sam jak w wyroczni dla zwykłej liczby.
6. K-166: `avg_pool2d` zgłasza ValueError, gdy okno jest większe niż obraz z paddingiem (krok 1 i 2).
Oczekiwane porażki: K-163–K-166 → xfail(strict=True). Punkty 1 i 2 mają przejść od razu, bo kod przeszedł już takie próby
w przeglądzie. Porażka w nich oznacza nowy K albo błąd testu. K-167 to docstring, nie pisz do niego testu.

Weryfikacja punktów 1 i 2 na kopii repo poza repozytorium: zamiana `transpose(1, 2, 0)` na `transpose(1, 0, 2)`
w `_im2col1d_vectorized`, a osobno w `_im2col3d_vectorized`, oraz usunięcie przycinania `region` w `_im2col_transpose_grad`
muszą dać porażki. Podaj w raporcie ich liczbę. K-159 i K-160 (ścieżki awaryjne, Z-021) są poza zakresem.
```

#### F1.6aN — naprawa K-163–K-167

**Agent · effort:** Codex · high

```text
Zadanie F1.6aN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-163, K-164, K-165, K-166 i K-167 oraz wszystkie xfaile dodane w F1.6a.
Zakres zmian: lunarlearn/core/tensor/ops.py (`solve`, `trace`, `avg_pool2d`, `im2col_transpose_flat`)
i lunarlearn/core/tensor/utils.py (`_to_tuple`).
- K-163: `solve` obsługuje wsady i broadcasting jak torch.linalg.solve. Transponuj tylko dwie ostatnie osie, a wkłady
  współdzielonych operandów sumuj (wzór: `_matmul_impl`). W opisie commita wyprowadź gradient dla wsadu.
- K-164: `trace` przyjmuje tylko macierze, także prostokątne, jak torch.trace. Inna ranga → ValueError z kształtem wejścia.
- K-165: `_to_tuple` przyjmuje liczby całkowite NumPy.
- K-166: ValueError z rozmiarem okna i obrazu po uwzględnieniu paddingu.
- K-167: docstring w stylu `col2im_transpose_gather`. Nie ma testu: porównaj go z podpisem funkcji i kształtem wyniku dla 1D–3D.
Uaktualnij docstringi `solve` i `trace` (kształty, wyjątki). Nie naprawiaj K-084, K-141, K-159 ani K-160.
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów, także `pytest -m gpu`.
```

##### F1.6aN-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F1.6a (testy) i F1.6aN (naprawa K-163–K-167) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (K-163–K-167, „Przegląd F1.6N-C”) i prompty F1.6a i F1.6aN w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F1.6a:"` i `git log --oneline --grep="^F1.6aN:"`.

Sprawdź:
1. Testy. Czy diff testów w F1.6aN to wyłącznie usunięte markery xfail? Czy wszystkie przypadki okien mają po dwie próbki?
   Na kopii poza repo zepsuj kolejność próbek w `_im2col1d_vectorized` i `_im2col3d_vectorized` oraz usuń
   przycinanie `region` w `_im2col_transpose_grad`: za każdym razem testy muszą padać.
2. Naprawy. `solve` porównaj z torch.linalg.solve poza rejestrem: kilka osi wsadu, broadcasting obu operandów,
   wektorowa prawa strona, także gdy jej kształt pasuje i do wsadu wektorów, i do macierzy. Sprawdź `trace`
   dla macierzy prostokątnych i błędnych rang. Czy zmiana `_to_tuple` nie psuje innych op-ów?
3. Zakres. Czy naprawiono tylko K-163–K-167, a reszta trafiła do STATUS.md? Czy zmiany API są w dzienniku decyzji?
4. Opisy commitów. Czy matematyka gradientu `solve` dla wsadu jest poprawna?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F1.6b — walidacja i typy w grupie C

**Agent · effort:** Codex · high

```text
Zadanie F1.6b (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: tests/core/test_ops_c.py i w razie potrzeby tests/core/ops_registry.py, grupa C. Wyrocznia: PyTorch.
Przeczytaj w docs/STATUS.md „Przegląd F1.6aN-C” (§1), K-168–K-172, D-030, D-033 i D-041.
Używaj istniejących fixtures i pomocników grupy C, żeby testy działały na CPU i GPU.

1. K-168: `im2col` i `col2im` zgłaszają ValueError, gdy efektywne okno, dilation * (kernel - 1) + 1, jest większe niż
   obraz. Sprawdź 1D–3D, dylatację (okno 3, dylatacja 3, obraz 6) i okno przekraczające tylko jedną oś.
   Komunikat ma zawierać efektywny rozmiar okna i rozmiar obrazu. Porównuj całe liczby, jak w
   `test_avg_pool2d_rejects_oversized_window`. Okno równe obrazowi ma nadal działać.
2. K-169: `im2col`, `col2im`, `im2col_transpose_flat` i `col2im_transpose_gather` przyjmują groups=np.int64(2)
   i dają ten sam wynik co dla zwykłej liczby w wyroczni. groups=0 nadal daje ValueError.
   Warstw konwolucyjnych nie testuj (F3).
3. K-170: `trace` dla int32 i uint8 zwraca int64 jak torch.trace. Dodaj przypadek, w którym suma nie mieści się
   w typie wejścia. Dla bool (torch.trace go nie obsługuje) wynik to int64 z liczbą jedynek na przekątnej,
   jak w `ops.sum`. Typy zmiennoprzecinkowe bez zmian.
4. K-171 i D-041: `solve` rzuca TypeError z typami obu wejść, gdy oba są całkowite lub bool. Pary mieszane
   (int64 z float32, w obu kolejnościach) działają i zwracają float32.
Oczekiwane porażki: K-168–K-171 → xfail(strict=True), tylko dla przypadków, które dziś nie przechodzą na danym
urządzeniu. K-172 to docstring, nie pisz do niego testu. K-159 i K-160 (Z-021) są poza zakresem.
```

#### F1.6bN — naprawa K-168–K-172

**Agent · effort:** Codex · high

```text
Zadanie F1.6bN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-168, K-169 (tylko op-y), K-170, K-171 i K-172 oraz wszystkie xfaile dodane w F1.6b.
Zakres zmian: lunarlearn/core/tensor/utils.py (`im2col`, `col2im`, `im2col_transpose`, `col2im_transpose`)
i lunarlearn/core/tensor/ops.py (`trace`, `solve`).
- K-168: sprawdź okno w `im2col` i `col2im`, przed wyborem wariantu 1D–3D. Błąd zgłoszony głębiej
  przechwyciłoby `except Exception`, które uruchamia ścieżkę awaryjną. Jeden wspólny pomocnik dla obu funkcji.
  `im2col` liczy też gradienty pozostałych op-ów okienkowych, więc uruchom testy całej grupy C.
- K-169: `groups` przyjmuje int i np.integer. W STATUS.md zostaw K-169 jako otwarte częściowo (warstwy → F3).
- K-170: suma i wynik w int64 dla typów całkowitych i bool, jak w `ops.sum`.
- K-171: TypeError według D-041, sprawdzany na wspólnym typie z `promote_dtype`.
- K-172: opisz wsady, rozgłaszanie i sumowanie gradientów współdzielonych operandów (wzór w opisie `f370f1e`).
  Nie ma testu: porównaj docstring z kodem.
Uaktualnij publiczne docstringi (typy, wyjątki). Zmianę typu wyniku `trace` i nowe wyjątki okien wpisz do dziennika
decyzji. Nie naprawiaj K-084, K-141, K-159 ani K-160.
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów, także `pytest -m gpu`.
```

##### F1.6bN-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F1.6b (testy) i F1.6bN (naprawa K-168–K-172) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (K-168–K-172, D-041) i prompty F1.6b i F1.6bN w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F1.6b:"` i `git log --oneline --grep="^F1.6bN:"`.

Sprawdź:
1. Testy. Czy diff testów w F1.6bN to wyłącznie usunięte markery xfail? Na kopii poza repo usuń po kolei każde nowe
   sprawdzenie (każdą oś okna, dylatację, typy w `solve`, int64 w `trace`): za każdym razem testy muszą padać.
2. Naprawy. Czy walidacja okna nie odrzuca poprawnych wywołań, także w gradientach konwolucji transponowanych
   z `padding` i `output_padding`? Porównaj z PyTorchem poza rejestrem na CPU i GPU.
3. Zakres. Czy naprawiono tylko K-168–K-172, a warstwy z K-169 zostały w STATUS.md? Czy zmiany API są w dzienniku decyzji?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F1.7 — testy operacji: grupa D

**Agent · effort:** Codex · high

```text
Zadanie F1.7 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: lunarlearn/core/tensor/ops.py — grupa D: pozostałe — aktywacje i straty w ops, funkcje losowe, reszta (przynależność wg tests/core/ops_registry.py).
Wyrocznia: PyTorch + check_grad (float64).
Używaj rejestru i konwencji testów z F1.4 (STATUS.md §5) — uzupełniaj rejestr, nie twórz równoległego.
Dla każdej funkcji z grupy, parametryzowane po rejestrze: (1) forward vs torch, (2) backward vs torch
i vs check_grad, (3) broadcasting, (4) zachowanie dtype (float32 i float64), (5) argumenty opcjonalne
(axis, keepdims, …). Funkcje bez odpowiednika w torch: wzór/ręczny przykład + check_grad.
Porażki → K + xfail(strict=True) wg szablonu.
Znane: K-011 (niezdefiniowane nazwy), K-013 (brak `elu`, `stop_gradient` — testy oczekiwanego API jako xfail),
K-064 (`log_sigmoid`: zły znak i gradient).
Funkcje losowe: właściwości (kształt, dtype, determinizm przy stałym seedzie, statystyki rozkładu), nie torch.
Dodatkowo dla każdej różniczkowalnej funkcji z grupy (wzór: tests/core/test_ops_b.py, STATUS.md §5):
(6) backward z wejściami w układzie Fortran (`test_backward_fortran_layout`, por. K-139);
(7) hook aktywacji `out * 0.7` zmienia wynik i gradient (`test_activation_hook_replaces_output`). Porażki hooków
to zwykle K-084 (stara pętla hooków) albo K-141 (op złożony z publicznych op-ów): xfail z tym numerem, bez nowego K.
```

#### F1.7N — naprawa grupy D

**Agent · effort:** Codex · high

```text
Zadanie F1.7N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-011 i wszystkie xfaile w testach grupy D oraz K z adnotacją „→ F1.7N”. Dodaj brakujące `ops.elu`
i `ops.stop_gradient` (K-013) w stylu sąsiednich op-ów.
Nie naprawiaj K-084 ani K-141 i zostaw ich xfaile w teście hooków — obejmie je F1.7a.
Zakres zmian: lunarlearn/core/tensor/ops.py (funkcje grupy D) i wspólne pomocniki w core/tensor/.
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów.
```

##### F1.7N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.7N (naprawa op-ów, grupa D: aktywacje i straty w ops, losowe, pozostałe) na gałęzi
rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opisy F1.7 i F1.7N w docs/PLAN.md (§4) i prompt F1.7N (§6).
Zakres: commity z `git log --oneline --grep="^F1.7N:"` (diff i opis każdego);
testy z `git log --oneline --grep="^F1.7:"`.

Sprawdź:
1. Testy. Diff testów w F1.7N: wyłącznie usunięte markery xfail naprawionych K. Przejrzyj też testy z F1.7:
   pisał je ten sam model co naprawę, więc mógł powtórzyć w nich ten sam błąd. Czy porównują z niezależną wyrocznią,
   a nie z wynikiem testowanego kodu, i czy tolerancje są uzasadnione?
   Czy pokryto backward, argumenty opcjonalne i skrajne wartości, a funkcje losowe — właściwości i determinizm?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Sprawdź zwłaszcza: stabilność numeryczną dla dużych |x| (sigmoid, softmax, log-*), `log_sigmoid` (K-064),
   redukcję w stratach, `elu` w 0 i dla różnych alpha, `stop_gradient` odcinający graf, zgodność funkcji losowych
   z seedem backendu.
   Czy ten sam błąd nie został w innych op-ach tej grupy? Czy zmiana wspólnego pomocnika nie psuje innych grup?
3. Zakres. Czy naprawiono tylko K z promptu i z markerów xfail, a reszta trafiła do STATUS.md jako K?
   Czy zmiany nie wychodzą poza zadanie i nie zmieniają publicznego API bez wpisu w STATUS.md?
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd i czy matematyka naprawy jest
   poprawna (to materiał edukacyjny)?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.7a — wspólna mechanika autogradu w ops.py

**Agent · effort:** Codex · high — ta sama zmiana w ponad 50 op-ach, pod siatką testów F1.3–F1.7.

```text
Zadanie F1.7a (typ N — naprawa). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-084, K-093 i K-141 (STATUS.md §6) oraz K z adnotacją „→ F1.7a”. Zakres zmian: lunarlearn/core/tensor/ops.py
i wspólne pomocniki w core/tensor/. Propozycje przyjęte przez właściciela: Z-012 i Z-018.

Wzorzec jest w STATUS.md §5 („Gradienty i graf w operacjach”), a jego wzór to `elementwise_op` i `unary_op`
(poprawione w F1.3N). Pozostałe op-y powtarzają ten sam kod w starej postaci:
- hooki aktywacji wywoływane przed ustawieniem `_backward` i `_prev` (blok `for hook in getattr(...)`), przez co
  tensor zwrócony przez hook traci graf (K-084) → `return _apply_activation_hooks(out, ...)` na końcu op-a;
- `a.grad = …` / `a.grad += …` w `_backward` → `a._accumulate_grad(...)`;
- `_prev` jako zbiór → `_parents(...)`;
- `_prev` i `_backward` ustawiane także bez `requires_grad` i w `no_grad()`, przez co cały łańcuch obliczeń zostaje
  w pamięci (K-093) → podpinaj graf tylko wtedy, gdy wynik wymaga gradientu.
Op-y złożone (K-141: `var`, `std`, `logsumexp`, `normalize_absmax` i inne, które test hooków oznacza tym numerem)
wymagają osobnego kroku. Wołają publiczne op-y na swoim wejściu, więc jego hooki działają też na wynikach pośrednich.
Hook ma dostać tylko wynik końcowy, raz na wywołanie, a gradient ma nadal dochodzić do wejścia. Wybierz jedno
rozwiązanie dla wszystkich op-ów złożonych i opisz je w STATUS.md §5.
Jeśli wspólny pomocnik (np. funkcja podpinająca wynik do grafu) wyraźnie skraca op-y — wprowadź go w core/tensor/
i opisz w STATUS.md §5. Nie zmieniaj matematyki backwardów ani publicznych podpisów funkcji.
Op-y wielowynikowe (`split`, `svd`, K-089) zostaw w stanie z F1.5N/F1.6N, jeśli tam je naprawiono.

Weryfikacja: testy autogradu (F1.3) i wszystkich grup op-ów (F1.4–F1.7) zielone; jedyna zmiana testów to usunięte
markery xfail K-084 i K-141 (słownik `_HOOK_XFAIL` w test_ops_b.py i odpowiedniki w grupach C i D); w ops.py nie zostaje
blok `for hook in getattr`. K-093 nie ma testu — sprawdź skryptem poza repo: w `no_grad()` po `y = y * 1.0`
w pętli `weakref` do początkowego tensora jest martwy po `del` i `gc.collect()`.
Pracuj partiami (np. grupa po grupie, osobny commit na grupę) i po każdej uruchamiaj pełny szybki `pytest`.
```

##### F1.7a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.7a (wspólna mechanika autogradu w ops.py) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (§5 „Gradienty i graf w operacjach”, K-084, K-093, K-141, Z-012, Z-018) i prompt F1.7a w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F1.7a:"` (diff i opis każdego).

Sprawdź:
1. Testy. Diff testów: wyłącznie usunięte markery xfail naprawionych K.
2. Zmiana mechaniczna. Czy w żadnym op-ie nie zmieniła się matematyka forward/backward, dtype wyniku ani podpis?
   Czy hooki aktywacji wszędzie działają po zbudowaniu grafu, a wkłady trafiają przez `_accumulate_grad`?
   Czy op-y bez `requires_grad` i w `no_grad()` nie trzymają rodziców, a op-y z gradientem nadal budują graf?
   Sprawdź na kilku op-ach z każdej grupy: hook `out * 0.7` vs PyTorch, `weakref` w `no_grad()`.
   Czy w op-ach złożonych (K-141) hook wejścia działa raz, tylko na wyniku końcowym, i nie ginie przy tym gradient?
3. Zakres. Czy zmiany nie wychodzą poza ops.py i pomocniki w core/tensor/?
4. Opisy commitów: czy wyjaśniają, dlaczego kolejność hooka i grafu ma znaczenie i skąd brał się wyciek pamięci?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F1.7b — krańce sigmoidu i zakres etykiet

**Agent · effort:** Codex · high

```text
Zadanie F1.7b (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: tests/core/test_ops_d.py i w razie potrzeby tests/core/ops_registry.py, grupa D. Pkt 4 także test_ops_b.py
i test_ops_c.py.
Przeczytaj w docs/STATUS.md K-185, K-192, K-196, D-044, D-045 oraz „Przegląd F1.7N-C” i „Przegląd F1.7a-C” (§1).
Używaj istniejących fixtures i pomocników grupy D, żeby testy działały na CPU i GPU.

1. K-185, `sigmoid`. Wyrocznia: wzór policzony w NumPy float64 i rzutowany na badany typ: wartość 1 / (1 + exp(-x)),
   gradient exp(-|x|) / (1 + exp(-|x|))**2. PyTorch nie jest tu wyrocznią, bo w float32 też zwraca 0 dla
   sigmoid(-90) i dla gradientu w x = 20. Porównuj z atol=0 i jawnym rtol (np. 1e-5 dla float32): domyślne atol
   ukrywa tak małe wartości.
   - Gradient, CPU i GPU: float32 dla x = ±10, ±20, ±80 i float64 dla x = ±40.
   - Wartość, CPU i GPU: te same punkty.
   - Liczby subnormalne, tylko CPU: wartość w x = -90 i gradient w x = ±90 dla float32 (ok. 8,19e-40). CUDA
     zaokrągla subnormalne wyniki exp w float32 do zera, więc na GPU nie wymagaj niezerowego wyniku.
   - Brak ostrzeżeń o przepełnieniu na CPU dla x = ±90 i ±1000 (np. np.errstate(over="raise")).
2. K-192, `nll_loss` i `cross_entropy`: etykiety -1, -100 i C dają ValueError na CPU i GPU. Komunikat zawiera
   niepoprawną wartość i dozwolony zakres. Sprawdź wejście (N, C) i przestrzenne (N, C, L) z jedną złą etykietą
   wśród poprawnych, a w `cross_entropy` także oś klas inną niż 1. Skrajne poprawne etykiety 0 i C-1 nadal działają.
   Biblioteka nie ma `ignore_index`; nie dodawaj go i nie testuj.
3. K-196, `Parameter` jako wejście `triplet`, `bbox_iou` i `iou_loss`: kolejno na każdej pozycji tensorowej, pozostałe
   wejścia to zwykłe tensory. Wartość i gradient parametru porównaj z PyTorchem, jak w istniejących testach tych op-ów.
   Hook aktywacji `out * 0.7` na parametrze działa raz, na wyniku końcowym (D-045), a gradient go uwzględnia.
4. Porządek po F1.7a (Z-029): usuń puste słowniki `_HOOK_XFAIL` i obsługujący je kod z test_ops_b.py, test_ops_c.py
   i test_ops_d.py, także `_marks` w test_ops_c.py, jeśli nic innego go nie używa. Liczba i identyfikatory
   istniejących testów nie mogą się zmienić (porównaj `pytest --collect-only -q` przed zmianą i po niej).
Oczekiwane porażki: K-185, K-192 i K-196 → xfail(strict=True), tylko dla przypadków, które dziś nie przechodzą na danym
urządzeniu. Nie zmieniaj istniejących tolerancji.
```

#### F1.7bN — naprawa K-185, K-192, K-196 i K-197

**Agent · effort:** Codex · high

```text
Zadanie F1.7bN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-185, K-192, K-196 i K-197 oraz wszystkie xfaile dodane w F1.7b.
Zakres zmian: lunarlearn/core/tensor/ops.py (`sigmoid`, `nll_loss`, docstring `cross_entropy`, `triplet`, `bbox_iou`,
`iou_loss`, docstring `dropout`, `_svd_impl`).
- K-185: licz z z = exp(-|x|), które nigdy się nie przepełnia. Dla x >= 0 wynik to 1 / (1 + z), dla x < 0
  z / (1 + z). Gradient to z / (1 + z)**2 po obu stronach. Obecne sig * (1 - sig) traci cyfry dla dużych x > 0,
  bo sig zaokrągla się do 1 (w float32 gradient jest zerem już od x = 17, a powinien wynosić 4,1e-8).
  W opisie commita wyjaśnij tę utratę dokładności. Promocja typów całkowitych (D-044) bez zmian.
- K-192: sprawdź zakres w `nll_loss`, po kontroli kształtu, więc obejmie też `cross_entropy`. Jedna redukcja
  (np. any) i jedno odczytanie wyniku z GPU na wywołanie. Pusta tablica etykiet nie może powodować nowego błędu.
  Kontrola działa zawsze, bez przełącznika: poprawność jest ważniejsza niż ok. 0,5 ms na wywołanie na GPU.
- K-196: zamień wejścia przez `ensure_tensor` na początku `_triplet_impl`, `_bbox_iou_impl` i `_iou_loss_impl`, przed
  `_suppress_activation_hooks()`. `_apply_activation_hooks` pomija obiekty, które nie są tensorami, więc musi dostać
  zamienione wejścia. Inaczej hooki parametru przepadną bez błędu.
- K-197: w docstringu `dropout` dopisz „Without activation hooks, the input tensor itself is returned.” dla ewaluacji
  i keep_prob=1. Zachowanie bez zmian. Markera xfail nie ma, weryfikacja przez lekturę.
- `_svd_impl`: usuń zbędne `and backend.is_grad_enabled()` (Z-029), bo sprawdza to konstruktor `Tensor`.
  W `no_grad()` wyniki nadal mają `requires_grad=False`.
- Zachowaj wzorzec grafu i hooków z F1.7a (STATUS.md §5, D-045).
Uaktualnij docstringi (wyjątki, zakres etykiet). Nowy wyjątek wpisz do dziennika decyzji.
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów, także `pytest -m gpu`.
```

##### F1.7bN-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F1.7b (testy) i F1.7bN (naprawa K-185, K-192, K-196 i K-197) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (K-185, K-192, K-196, K-197, Z-029, D-044, D-045) i prompty F1.7b i F1.7bN w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F1.7b:"` i `git log --oneline --grep="^F1.7bN:"`.

Sprawdź:
1. Testy. Czy diff testów w F1.7bN to wyłącznie usunięte markery xfail? Czy małe gradienty są porównywane z atol=0?
   Na kopii poza repo przywróć po kolei stary wzór wartości, stary wzór gradientu oraz usuń dolną i górną granicę
   kontroli etykiet: za każdym razem testy muszą padać. Czy usunięcie `_HOOK_XFAIL` w F1.7b nie zmieniło listy
   istniejących testów?
2. Naprawy. Porównaj `sigmoid` ze wzorem w float64 na gęstej siatce dla float32 i float64, w tym x = 0, ±inf i NaN,
   oraz typy całkowite i bool. Czy `nll_loss` przyjmuje wszystkie poprawne etykiety, także uint8 i puste?
   Czy hooki i graf działają jak po F1.7a?
   Czy `triplet`, `bbox_iou` i `iou_loss` przyjmują `Parameter` na każdej pozycji, z gradientem i jednym wywołaniem hooka?
3. Zakres. Czy naprawiono tylko K-185, K-192, K-196, K-197 i warunek w `_svd_impl` (Z-029), a nowy wyjątek jest w dzienniku decyzji?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F1.7c — ścieżki awaryjne operacji kolumnowych

**Agent · effort:** Codex · high

```text
Zadanie F1.7c (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: tests/core/test_ops_c.py i w razie potrzeby tests/core/ops_registry.py, grupa C.
Przeczytaj w docs/STATUS.md K-159, K-160, K-194 i „Przegląd F1.6N-C” (§1).
Używaj istniejących fixtures i pomocników grupy C, żeby testy działały na CPU i GPU. Wyrocznia: `_patch_reference`
(PyTorch), a nie wynik ścieżki podstawowej.

`im2col`, `col2im` i ich warianty transponowane po wyjątku ścieżki `_*_vectorized` liczą wynik partiami próbek
w `_*_safe_batch`. W praktyce dzieje się to przy braku pamięci GPU, więc testy muszą wymusić tę ścieżkę.
Przez monkeypatch w lunarlearn.core.tensor.utils:
- `_safe_batch_size` zwraca ustalony rozmiar partii;
- `_im2col{1,2,3}d_vectorized`, `_col2im{1,2,3}d_vectorized` i `_col2im_transpose{1,2,3}d_vectorized` rzucają
  MemoryError, gdy dostaną więcej próbek, niż wynosi partia, a w pozostałych przypadkach wołają oryginał.
Sprawdź w teście, że ścieżka awaryjna rzeczywiście się uruchomiła.

1. K-159: forward i backward publicznych op-ów `im2col`, `col2im`, `im2col_transpose_flat` i `col2im_transpose_gather`
   dla 1D–3D. Partia 1 z przypadkami rejestru (dwie próbki) oraz partia 2 z trzema próbkami, czyli z niepełną ostatnią
   partią. Uwzględnij krok, dylatację, padding i groups=2. Wartości w próbkach muszą być różne.
2. K-160: `_im2col{1,2,3}d_safe_batch` zachowuje typ wejścia. W konfiguracji testowej (float64) podaj float32 i jedną
   próbkę, żeby oddzielić ten błąd od K-159. Sprawdź też, że wynik publicznego op-u ma typ wejścia.
Oczekiwane porażki: K-159 i K-160 → xfail(strict=True), tylko dla przypadków, które dziś nie przechodzą na danym
urządzeniu. Jedna próbka oraz partia obejmująca wszystkie próbki dają dziś poprawne wartości. Nie testuj doboru
rozmiaru partii (K-194).
```

#### F1.7cN — naprawa K-159 i K-160

**Agent · effort:** Codex · high

```text
Zadanie F1.7cN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-159 i K-160 oraz wszystkie xfaile dodane w F1.7c.
Zakres zmian: lunarlearn/core/tensor/utils.py (funkcje `_*_safe_batch`).
- K-159: kolumny mają kształt (wiersze, pozycje * m), a indeks próbki zmienia się najszybciej, czyli kolumna
  nr pozycja * m + próbka. Partia próbek nie jest więc ciągłym blokiem kolumn. Zachowaj osobną oś próbki:
  (wiersze, pozycje, m). `im2col` łączy partie wzdłuż tej osi i dopiero potem spłaszcza wynik, a `col2im`
  i `col2im_transpose` wycinają [:, :, start:end] i spłaszczają wycinek. Obie operacje zapisz w małych wspólnych
  pomocnikach używanych w 1D–3D zamiast powtarzać je w 9 funkcjach.
- K-160: usuń rzutowanie na DTYPE, wynik ma typ wejścia. Przy domyślnym configu float32 rzutowanie obcina precyzję
  wejść float64, choć publiczny op zwraca potem float64.
- Zachowaj nazwy `_safe_batch_size` i `_*_vectorized`, bo testy je podmieniają. Nie dodawaj nowych wystąpień DTYPE
  na poziomie modułu (K-004).
- Dobór rozmiaru partii i `except Exception` (K-194) zostaw bez zmian.
W opisie commita wyjaśnij układ kolumn na małym przykładzie.
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów, także `pytest -m gpu`.
```

##### F1.7cN-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F1.7c (testy) i F1.7cN (naprawa K-159 i K-160) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (K-159, K-160, K-194) i prompty F1.7c i F1.7cN w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F1.7c:"` i `git log --oneline --grep="^F1.7cN:"`.

Sprawdź:
1. Testy. Czy diff testów w F1.7cN to wyłącznie usunięte markery xfail? Czy ścieżka awaryjna rzeczywiście się uruchamia,
   także w backwardzie i dla każdej grupy przy groups=2? Na kopii poza repo przywróć stary podział osobno w `im2col`,
   `col2im` i `col2im_transpose`, dla każdego wymiaru: za każdym razem testy muszą padać.
2. Naprawy. Porównaj ścieżkę awaryjną z PyTorchem poza rejestrem, dla partii od 1 do m i różnych m, na CPU i GPU,
   w float32 i float64. Czy ścieżka podstawowa się nie zmieniła?
3. Zakres. Czy naprawiono tylko K-159 i K-160, a K-194 zostało w STATUS.md?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F1.7d — pamięć w forwardzie checkpoint

**Agent · effort:** Codex · high

```text
Zadanie F1.7d (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: tests/core/tensor/test_utils.py (testy `checkpoint`).
Przeczytaj w docs/STATUS.md K-195, K-100, K-106, D-045, §5 „Gradienty i graf w operacjach” i „Przegląd F1.7a-C” (§1).

`checkpoint` ma oszczędzać pamięć: w forwardzie wyniki pośrednie są zbędne, bo backward liczy je ponownie.
Dziś krawędzie `_prev` trzymają je wszystkie do końca segmentu (K-195).

1. K-195: funkcja z pętlą co najmniej 8 kroków zapisuje `weakref` do wyniku każdego kroku i przed zwróceniem wyniku
   liczy żywe. Wyrocznia: ta sama funkcja wywołana w `no_grad()` bez `checkpoint`; liczby mają być równe. Mierz tylko
   w forwardzie, bo rekalkulacja w backwardzie słusznie trzyma graf. Nie zapisuj w teście silnych referencji.
   Kroki: op prosty, złożony (np. `var`), `clone`, `astype`, `matmul` z `Parameter.to_compute()` z domknięcia
   i zagnieżdżony `checkpoint`. W każdym przypadku porównaj też gradienty z PyTorchem.
2. Testy ochronne, które przechodzą już dziś i mają przejść po naprawie (bez xfail):
   - ścieżka przecięta przez `detach` albo rzutowanie na typ całkowity nie daje gradientu, a pozostałe wejścia tak;
   - kilka wejść z domknięcia, część użyta wielokrotnie: wszystkie dostają gradient, a kolejność `_prev` wyniku
     odpowiada kolejności pierwszego użycia (K-071).
   Przypadków już pokrytych (argumenty nazwane, domknięcie, parametr leniwy, zagnieżdżenie) nie powtarzaj.
Oczekiwane porażki: tylko K-195 → xfail(strict=True). Gradienty są dziś poprawne, więc porównanie z PyTorchem
umieść w osobnym teście, żeby xfail go nie ukrył. Nie używaj `dropout` (K-106).
```

#### F1.7dN — naprawa K-195

**Agent · effort:** Codex · high

```text
Zadanie F1.7dN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-195 oraz wszystkie xfaile dodane w F1.7d.
Zakres zmian: lunarlearn/core/tensor/utils.py (`_checkpoint_forward`), tensor.py (`__init__`, `_copy`) i ops.py
(`_record_backward`).

Przyczyna: w forwardzie checkpointu (`no_grad()`) operacje zapisują `_prev`, żeby po zakończeniu fn znaleźć wejścia
zewnętrzne. Te krawędzie trzymają wszystkie wyniki pośrednie.
Kierunek naprawy (prototyp poza repo przeszedł cały szybki `pytest` i dał bitowo te same wyniki na całym rejestrze,
a szczyt dla 20 mnożeń tablicy 1 MB spadł z 21 do 3 MB): zamiast krawędzi każdy wynik bez gradientu niesie krotkę
wejść zewnętrznych, od których zależy.
- Wejście spoza bieżącego zakresu checkpointu z `requires_grad` dodaje siebie, a wynik z tego zakresu swoją krotkę.
  Suma bez powtórzeń, w kolejności operandów, daje tę samą kolejność co dzisiejsze przejście w głąb (K-071).
- Jeden wspólny pomocnik dla `_record_backward` i `_copy`. `_prev` i `_backward` zapisuj tylko przy `requires_grad`.
- Podczas rekalkulacji gradient jest włączony i graf istnieje, więc skanowanie `_prev` zostaje. Dla wyniku bez grafu
  użyj jego krotki.
- Zachowaj: odłączone wyniki bool i całkowite (K-104), parametry inicjalizowane leniwie (`Parameter.__init__` zeruje
  `_checkpoint_scope` mastera), zagnieżdżenia, hooki na sumie gradientów (K-100) i wyjątki `checkpoint`.
- Kod, który sam ustawia `_prev` poza tymi pomocnikami (`grep -rn "_prev = " lunarlearn`), np. aktywacja `linear`
  (K-096 → F2.2), nie przekaże krotki. Nie naprawiaj go tu, ale sprawdź i opisz skutek w STATUS.md.
W opisie commita wyjaśnij, dlaczego sama krawędź do wyniku wystarcza, żeby zatrzymać jego dane w pamięci.
Uaktualnij STATUS.md §5 („Gradienty i graf w operacjach”) i docstring `checkpoint`, jeśli opisują stary sposób.
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów, także `pytest -m gpu`.
```

##### F1.7dN-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F1.7d (testy) i F1.7dN (naprawa K-195) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (K-195, K-071, K-100, K-104, K-106, D-045) i prompty F1.7d i F1.7dN w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F1.7d:"` i `git log --oneline --grep="^F1.7dN:"`.

Sprawdź:
1. Testy. Czy diff testów w F1.7dN to wyłącznie usunięte markery xfail? Na kopii poza repo przywróć zapis krawędzi
   osobno w `_record_backward` i `_copy` oraz pomiń przekazywanie wejść: za każdym razem testy muszą padać.
2. Naprawa. Porównaj szczyt pamięci (`tracemalloc`) z `no_grad()` i bez `checkpoint`. Porównaj gradienty i kolejność
   wejść z wersją sprzed naprawy na losowych grafach z domknięciami, parametrami i zagnieżdżeniem, bez losowości (K-106).
   Czy wyniki nie trzymają wejść po zakończeniu `checkpoint` w `no_grad()`?
3. Zakres. Czy zmieniono tylko mechanikę `checkpoint`, a STATUS.md §5 opisuje nowy sposób?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F1.7e — powtórzone zapisy, nieskończoności i granice

**Agent · effort:** Codex · high

```text
Zadanie F1.7e (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: tests/core/test_ops_a.py (pkt 4), tests/core/test_ops_b.py (pkt 1–3) i w razie potrzeby tests/core/ops_registry.py.
Przeczytaj w docs/STATUS.md K-137, K-138, K-142, Z-014, Z-017, D-034, D-037 i D-047.
Używaj istniejących fixtures i pomocników grup A i B, żeby testy działały na CPU i GPU.

1. K-138, `scatter` z powtórzonymi indeksami. Kontrakt (D-047): wygrywa ostatni zapis w kolejności C tablicy `index`,
   na CPU i GPU. Gradient `src` trafia tylko do zapisu, który wygrał, a pozostałe dostają 0. Gradient `a` jest zerem
   w nadpisanych miejscach. PyTorch nie jest tu wyrocznią: jego dokumentacja zastrzega, że przy powtórzonych
   indeksach wynik jest niedeterministyczny, a gradient niepoprawny. Wyrocznia: pętla w NumPy, która zapisuje
   elementy po kolei i pamięta numer zwycięskiego zapisu. Na CPU sprawdź gradient także przez `check_grad`.
   - Przypadki: 1D `[0, 0]`; 2D po osi 0 i 1; indeks ujemny i dodatni wskazujące to samo miejsce; `src` rozgłaszane;
     ten sam `src` zapisany w kilku miejscach.
   - Forward dużej tablicy, np. `index` 400 × 4000 do 400 × 5. Na GPU małe przypadki przechodzą dziś przypadkiem, a duże
     dały zły wynik w 20 próbach na 20. Forward i gradient sprawdzaj w osobnych testach, bo na CPU forward jest poprawny.
2. K-137, `logsumexp`, wyrocznia PyTorch, tylko wartości: `[-inf, -inf]`, `[inf, 0]`, `[inf, inf]`, `[inf, -inf]`, `[nan, 0]`,
   macierz z wierszem samych -inf i wierszem skończonym oraz puste osie `(0, 3)` po osi 0 i `(3, 0)` po osi 1, z `keepdims`
   i bez. Gradient sprawdź tylko tam, gdzie wynik jest skończony, np. `[-inf, 0]` daje `[0, 1]`. Przy nieskończonym
   wyniku PyTorch zwraca w gradiencie NaN, więc go nie testuj.
3. K-142, `concatenate(axis=None)`: forward i backward dla tensorów o różnych kształtach i rangach, także w układzie
   Fortran i z hookiem aktywacji. Wyrocznia: `torch.cat` na wejściach spłaszczonych przez `flatten()`. Forward przechodzi już dziś.
4. Z-014, granice `clip`: gradient dokładnie na obu granicach równa się 0, a wewnątrz przedziału 1 (D-034). Wyrocznia:
   wartości wpisane ręcznie ze wzoru, bez PyTorcha, pomnożone przez niejednorodny gradient wejściowy. Granice
   jako skalary i tablice, float32 i float64. Przechodzi już dziś, więc bez xfail.
Oczekiwane porażki: K-137, K-138 i K-142 → xfail(strict=True), tylko dla przypadków, które dziś nie przechodzą na danym
urządzeniu. Nie zmieniaj istniejących przypadków ani tolerancji.
```

#### F1.7eN — naprawa K-137, K-138 i K-142

**Agent · effort:** Codex · high

```text
Zadanie F1.7eN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-137, K-138 i K-142 oraz wszystkie xfaile dodane w F1.7e.
Zakres zmian: lunarlearn/core/tensor/ops.py (`logsumexp`, `concatenate`, `scatter`).
- K-138 (D-047): ustal zwycięski zapis raz i użyj go w forwardzie i backwardzie. Sprawdzony kierunek (prototyp poza repo
  zgadzał się z pętlą na CPU i GPU): ponumeruj zapisy w kolejności C i w tablicy o kształcie `a`, wypełnionej -1, zapisz
  największy numer przez `xp.maximum.at`. Tam, gdzie numer jest nieujemny, wynik bierze odpowiedni element `src`,
  a w pozostałych miejscach `a`. Gradient `src` mnoż przez maskę zapisów, które wygrały, przed `unbroadcast`.
  Samo `put_along_axis` nie wystarcza, bo CuPy nie gwarantuje kolejności powtórzonych zapisów.
  Zachowaj rozgłaszanie `index` i `src`, pusty indeks, indeksy ujemne i typ wyniku.
- K-137: odejmuj maksimum tylko tam, gdzie jest skończone, a w pozostałych miejscach 0. Wtedy exp i log dają poprawne
  ±inf i NaN. Maksimum pustej osi nie istnieje, więc dla niej przyjmij przesunięcie 0: suma pustego zbioru
  to 0, a jej logarytm -inf. Wartości i gradienty dla skończonych wejść bez zmian.
- K-142: `axis=None` oznacza złączenie spłaszczonych wejść, jak w NumPy. Forward już tak działa. W backwardzie podziel
  gradient według liczby elementów i przywróć kształt każdego wejścia.
- Zachowaj wzorzec grafu i hooków z F1.7a (STATUS.md §5, D-045). Nie dodawaj nowych kopii stanu backendu na poziomie
  modułu ani w argumentach domyślnych (K-004).
Uaktualnij docstringi (`scatter`: ostatni zapis wygrywa, `concatenate`: `axis=None`, `logsumexp`: nieskończoności i pusta oś).
Po naprawie uruchom testy autogradu (F1.3) i wszystkich grup op-ów, także `pytest -m gpu`.
```

##### F1.7eN-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F1.7e (testy) i F1.7eN (naprawa K-137, K-138 i K-142) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (K-137, K-138, K-142, Z-014, Z-017, D-034, D-047) i prompty F1.7e i F1.7eN w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F1.7e:"` i `git log --oneline --grep="^F1.7eN:"`.

Sprawdź:
1. Testy. Czy diff testów w F1.7eN to wyłącznie usunięte markery xfail? Na kopii poza repo przywróć po kolei stary
   forward i stary gradient `scatter`, odejmowanie nieskończonego maksimum, stary podział w `concatenate` oraz gradient 1
   na granicach `clip`: za każdym razem testy muszą padać. Stary forward `scatter` sprawdź na GPU, bo na CPU jest poprawny.
2. Naprawy. Porównaj `scatter` z pętlą na losowych indeksach z powtórzeniami, rozgłaszaniem i indeksami ujemnymi,
   na CPU i GPU, w float32 i float64. Czy wyniki bez powtórzeń są bitowo takie same jak przed zmianą? Porównaj
   `logsumexp` z PyTorchem dla nieskończoności, NaN, pustych osi i krotek osi.
3. Zakres. Czy naprawiono tylko K-137, K-138 i K-142, a docstringi opisują nowe zachowanie?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F1.8 — przełączanie CPU/GPU w runtime [PLAN]

Rekomendacja: zrób to zadanie na gałęzi pomocniczej `rework-F1.8` (§1) — plan i wszystkie sesje E tam,
merge do `rework` po ostatniej sesji.

##### F1.8-P — plan

**Agent · effort:** Claude Code (Opus) w plan mode · xhigh

```text
Zadanie F1.8 — etap P (planowanie, [PLAN]; typ N). Pracujesz w trybie planowania: nie zmieniaj kodu ani testów.
Przeczytaj docs/STATUS.md (§5; K-004, K-027, K-062, K-063, K-066, K-067, K-094, K-194, K-200; D-002, D-005, D-006, D-009, D-014,
D-022, D-027, D-028, D-032, D-045), opis F1.8 w docs/PLAN.md, AGENTS.md §8 i docs/plans/README.md.
Testy op-ów z F1.4–F1.7e są siatką bezpieczeństwa — muszą być zielone przed i po; sprawdź ich stan na starcie,
także `pytest -m gpu`. Przy pustym cache CuPy podproces grupy może przekroczyć limit 120 s (F1.7c, F1.7cN): ustaw trwały
CUPY_CACHE_DIR oraz OMP_NUM_THREADS, MKL_NUM_THREADS i OPENBLAS_NUM_THREADS na 1, zamiast zmieniać test.

Cel (D-002): użytkownik robi `import lunarlearn...`, potem `use_gpu()`, potem tworzy model —
i wszystko liczy się na GPU. To samo dla set_dtype / set_mixed_precision.

Przedstaw plan i poczekaj na akceptację. Oczekuję w nim:
1. Wzorca dostępu do backendu w czasie wywołania, np.:
   - operacje na istniejących tensorach biorą moduł tablicowy z danych wejściowych
     (odpowiednik cupy.get_array_module), więc liczą tam, gdzie leżą dane — jak w PyTorchu;
   - funkcje tworzące nowe tablice (zeros, randn, inicjalizacja wag, buffory optymalizatora)
     czytają bieżący backend.xp / dtype w momencie wywołania;
   - flagi (DTYPE, C_DTYPE, MIXED_PRECISION) czytane przez backend w czasie wywołania, nie kopiowane.
   Aliasy `xp = backend.xp` to nie jedyne kopie stanu z chwili importu. Skan AST (2026-12-12) znalazł też:
   - 24 argumenty domyślne, np. `def zeros(shape, dtype=DTYPE)` (20 w core/tensor/ops.py, pozostałe w core/tensor/utils.py,
     nn/gans/utils.py, nn/layers/convlstm.py i core/engine); `dtype=backend.DTYPE` w podpisie miałoby ten sam błąd;
   - `compute_dtype`, `promote_dtype` i globalny `scaler` w amp/amp.py, `np.dtype(backend.DTYPE)` w data/dataloader/datasets.py
     i data/datasets/datasets.py oraz jeden alias `USING`;
   - wybór funkcji przez `if xp.__name__ == "cupy"` na poziomie modułu w ml/recommender/utils.py;
   - tablicę NF4_CODEBOOK w quantization/utils.py, tworzoną na urządzeniu z chwili importu.
   Plan ma objąć każdą z tych form. Powtórz skan, bo lista mogła się zmienić.
   Porównaj 1–2 warianty pod kątem czytelności (to kod edukacyjny) i wydajności.
2. Zachowania przy mieszaniu urządzeń (tensor CPU + tensor GPU) — czytelny błąd.
3. Tensor.to()/cpu()/cuda() i Module.to(device) (przeniesienie parametrów i stanu optymalizatora).
   K-094: `to` ma być częścią grafu jak `clone` i `astype` (D-032): gradient wraca na urządzenie i w typie źródła,
   także wewnątrz `checkpoint` (wspólny pomocnik z F1.7dN, §5). Wynik całkowity nie ma gradientu.
   Test: `(x * 2).to(...)` z backwardem, z PyTorchem jako wyrocznią, na CPU i między urządzeniami (`gpu`).
   Uzgodnij nazwy urządzeń: `to` zna dziś "cuda", a backend "gpu".
   `Parameter.data` i `Parameter.grad` nie mają settera (K-095 → F2.5), a `Module` i optymalizatory dostaną testy dopiero w F2.
   Jeśli przeniesienie stanu optymalizatora wymaga naprawy K-095, zaproponuj odłożenie tej części do F2.5.
4. Naprawy i eksportu core/backend/context.py (D-014): zachowaj istniejące klasy i nazwy, napraw
   błędy wymienione w D-014, oprzyj je na nowym wzorcu backendu i setterach z backend.py; testy:
   stan wewnątrz bloku, pełne przywrócenie stanu po wyjściu (także po wyjątku), brak resetu seeda.
   Ewentualne uproszczenia (np. usunięcie precision_and_device) — tylko jako propozycja do akceptacji.
5. Planu mechanicznej zamiany w ~245 plikach w paczkach (po katalogach), z testami po każdej paczce
   i osobnym commitem na paczkę. Wzorzec zamiany opisz w planie tak dokładnie (reguła + 2–3 przykłady
   „przed → po” + komenda grep znajdująca wszystkie miejsca), żeby paczki dało się robić z effortem medium.
   - K-200: data/augmentation/utils.py i ml/preprocessing/normalization.py mają `DTYPE = backend.xp` zamiast typu.
     To zmiana logiki, więc osobny commit z testem, a nie część paczki.
   - Moduły zamrożone (quantization/, nn/regularizers/jacobian.py i hessian_trace.py): dozwolona tylko mechaniczna zamiana.
   - core/engine, nn/layers/conv2d.py i conv2d_transpose.py znikają w F1.9 (D-005, D-006). Zaproponuj, czy je zamieniać,
     czy do F1.9 wyłączyć jawnie ze strażnika.
6. Testów końcowych:
   - strażnik K-004 (tests/test_backend_guard.py) rozszerzony o `SEED` i `SAFE_FACTOR` (Z-008) oraz o pozostałe formy z punktu 1,
     w tym argumenty domyślne; dozwolona zmiana testu. Strażnik i `test_tensor_default_dtype_follows_runtime_setting`
     (tests/core/tensor/test_tensor.py) zielone, po usunięciu ich markerów xfail K-004;
   - nowe testy `gpu`: use_gpu() po imporcie → wyniki op-ów są tablicami CuPy;
   - rejestr op-ów działa już na GPU, ale w podprocesach z `device: gpu` w configu (`run_gpu_suite` w
     tests/core/ops_checks.py, obejście K-004). Zdecyduj, czy po naprawie uruchamiać go w tym samym procesie po
     `use_gpu()`. Dozwolona zmiana testów: sposób uruchamiania, bez zmiany przypadków i tolerancji. Dodaj porównanie
     CPU vs GPU (float32);
   - prosty model Dense na GPU robi krok treningu: parametry i gradienty są na GPU, a wagi się zmieniają. Użyj
     `Dense(n, activation="tanh", w_init="he", bias=False)` i jednego `SGD.step` bez `zero_grad`: ten wariant działa już
     dziś na CPU i na GPU wybranym w configu. Ustawienia domyślne i `zero_grad` blokują do F2 K-060, K-095, K-096 i K-199;
     nie naprawiaj ich tutaj;
   - `pytest -m gpu`. Ostatni krok: STATUS.md §5 (obowiązujący wzorzec), AGENTS.md §6 (sekcja Backend) i docstring
     modułu backend.py, który dziś zaleca `xp = backend.xp`.
7. K-062 (Z-006): `gpu_available()` sprawdza, czy CUDA widzi kartę, a nie tylko, czy CuPy się importuje. Bez karty
   `use_gpu()` rzuca czytelny wyjątek i nie zmienia stanu, a `device: gpu` w configu daje ostrzeżenie i CPU,
   jak przy braku CuPy (D-027). Sprawdzaj kartę dopiero przy użyciu, żeby import z `device: cpu` nie uruchamiał CUDA
   (D-028). Test: świeży proces z `CUDA_VISIBLE_DEVICES=-1`. `getDeviceCount()` rzuca wtedy CUDARuntimeError.
   K-055 naprawiono w F1.6N (`e17ea43`), z pokryciem w testach grupy C na GPU. Nie planuj go ponownie (Z-020).
8. Testowy config float64 z F1.2 (LUNAR_CONFIG w tests/conftest.py) maskuje K-004 w testach CPU: po naprawie
   sprawdź, że fixture `lunar` z `set_dtype("float64")` wystarcza (testy przechodzą także z domyślnym configiem),
   i zdecyduj w planie, czy testowy config zostaje.
9. K-066: ustawienia z wiersza poleceń dają się jawnie zastosować w działającym backendzie (np. funkcja
   przyjmująca słownik z `load_config()` i wołająca settery z backend.py). Import nadal nie czyta sys.argv.
   Test: po zastosowaniu `--device`, `--dtype` i `--seed` nowe tensory mają właściwe urządzenie i dtype, a backend seed.
   K-063 w tym samym pliku: tylko opcje logiczne zamieniają "true" i "false" na bool, więc `--config true` to ścieżka.
10. K-067 według D-028 (seed CuPy przy pierwszym `use_gpu()`). Testy `gpu`: import z `device: cpu` nie woła
   CuPy RNG; pierwsze `use_gpu()` daje ciąg z bieżącego `SEED`, kolejne nie zmieniają stanu; `set_seed()` na CPU
   działa na GPU po najbliższym przełączeniu, a na GPU od razu. Dozwolona zmiana testu:
   `test_use_gpu_preserves_numpy_and_cupy_rng` sprawdza stan RNG przy drugim `use_gpu()`, nie przy pierwszym.
   Nową zmienną stanu dopisz do `_BACKEND_STATE` w tests/conftest.py.
11. K-194 (Z-028): ścieżka awaryjna `im2col*d`, `col2im*d` i `col2im_transpose*d` w core/tensor/utils.py.
   Reaguje tylko na `MemoryError` (obejmuje `OutOfMemoryError` z CuPy), inne wyjątki przechodzą bez ponawiania.
   Zmniejsza partię o połowę aż do jednej próbki, zamiast szacować ją z wolnej pamięci; jeśli jedna próbka też się
   nie mieści, zgłasza pierwotny błąd. Ponawiaj po wyjściu z bloku `except`, bo w jego trakcie traceback trzyma
   tablice nieudanej próby. Jeden wspólny pomocnik dla 1D–3D, układ kolumn z F1.7cN bez zmian.
   Testy: limit próbek wymuszony przez podmianę `_*_vectorized` (jak w F1.7c), brak ponowienia po `ValueError`,
   pierwotny błąd przy partii 1. Dozwolona zmiana testów z F1.7c: usunięcie podmiany `_safe_batch_size`, jeśli ta
   funkcja zniknie. Bez niej `SAFE_FACTOR` (config, `--safe_factor`, setter) nie ma zastosowania poza `core/engine`,
   usuwanym w F1.9: przedstaw do akceptacji, czy go usunąć, i uzgodnij to z punktem 6 (strażnik).

Podział na sesje (sugestia, popraw, jeśli trzeba): sesja 1 — wzorzec w rdzeniu (backend, Tensor, ops),
Tensor.to() z K-094, błąd mieszania urządzeń (Codex · xhigh); sesja 2 — context.py, K-062, K-063, K-066 i K-067 z testami,
K-194 w osobnym commicie (Codex · xhigh);
sesje 3..n — paczki mechanicznej zamiany (Codex · medium); ostatnia — testy gpu, strażnik, dokumentacja
(Codex · high).

Po akceptacji: zapisz plan do docs/plans/F1.8.md, zacommituj sam plik "plan: F1.8 implementation plan".
Nie implementuj.
```

##### F1.8-E — realizacja (powtórz dla każdej sesji planu)

**Agent · effort:** Codex · effort podany przy sesji w docs/plans/F1.8.md (rdzeń xhigh, paczki medium, końcowa high)

```text
Zadanie F1.8 — etap E: realizacja planu docs/plans/F1.8.md, sesja {N}. Szablon: docs/PLAN.md §5.8 — obowiązuje w całości.
Testy op-ów z F1.4–F1.7e muszą być zielone przed sesją i po każdym kroku. Testy `gpu` uruchamiaj
(`pytest -m gpu`), jeśli CuPy jest dostępne; jeśli nie — zgłoś to, zamiast je pomijać.
```

##### F1.8-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high (po sesjach rdzenia: xhigh)

Nowy czat po sesji E; prompt jest ten sam dla każdej sesji. Obowiązkowo po sesjach rdzenia i po ostatniej,
po paczkach mechanicznych — wyrywkowo.

```text
Przegląd krzyżowy zadania F1.8 (przełączanie CPU/GPU w runtime) na bieżącej gałęzi. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opis F1.8 w docs/PLAN.md (§4) oraz cały plan docs/plans/F1.8.md.
Zakres: ostatnia wykonana sesja planu. Ustal ją po odhaczonych krokach, a jej commity znajdź przez
`git log --oneline --grep="^F1.8:"`. Jeśli odhaczone są wszystkie sesje — sprawdź całe zadanie i kryterium ukończenia.

Sprawdź:
1. Testy. Czy porównują z niezależną wyrocznią, a nie z wynikiem testowanego kodu, i czy tolerancje są uzasadnione?
   Czy testy `gpu` naprawdę wykonują obliczenia na CuPy i porównują je z CPU? Uruchom `pytest` i, jeśli CuPy jest
   dostępne, `pytest -m gpu`; jeśli nie jest — napisz to w wyniku. Czy zmiany istniejących testów są dozwolone przez
   plan?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Czy kod trzyma się wzorca z planu i czyta xp, dtype i flagi w czasie wywołania? Komendą grep z planu poszukaj
   miejsc pominiętych w paczce. Szukaj też: `np.` na danych, które mogą leżeć na GPU, mieszania urządzeń bez
   czytelnego błędu, ukrytych transferów CPU↔GPU, wartości backendu w argumentach domyślnych, niepełnego przywracania stanu po
   wyjątku, odstępstw od D-028 (seed CuPy). Po kroku z K-194: czy ponowienie następuje tylko po `MemoryError`, a partia
   maleje aż do jednej próbki? Po kroku z K-094: czy gradient przechodzi przez `to()` między urządzeniami, także
   w `checkpoint`? Po kroku z K-062: czy bez karty `use_gpu()` zostawia stan CPU, a import z `device: cpu` nie uruchamia CUDA?
   W paczce mechanicznej przejrzyj dokładnie kilka losowych plików.
3. Zakres. Czy wykonano tylko kroki tej sesji, zgodnie z decyzjami z §3 planu, a odstępstwa są w jego §7?
   Czy w zmianach mechanicznych nie ukryła się zmiana logiki? Czy zmiany nie wychodzą poza zadanie i nie zmieniają
   publicznego API bez wpisu w STATUS.md?
4. Opisy commitów. Czy poprawnie wyjaśniają zmianę i jej powód? Czy plik planu jest odhaczony w tych samych commitach?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.9 — sprzątanie według decyzji

**Agent · effort:** Codex · medium

```text
Zadanie F1.9 (typ S), wznowienie. Przeczytaj docs/STATUS.md (D-005, D-006, D-007, D-010, D-011, D-055, D-056, §4.1,
K-020, K-024, K-025, K-036, K-053, Z-040, Z-041, Z-043) i opis F1.9 w docs/PLAN.md. Każdy punkt to osobny commit.

1. core/engine: mapa §4.1 jest zweryfikowana (`d500bd9`) i zaakceptowana (D-056), więc jej nie powtarzaj.
   check_for_fusion, fuse i safe_batch_size znikają bez następców. Nie dodawaj selektora fuzji ani estymatora partii.
   Przenieś serialize_value, deserialize_value, load_from_config, object_from_config do
   lunarlearn/utils/serialization.py (z testami round-trip), popraw importy w amp/loss_scaler.py
   i utils/loggers/history.py (K-020), usuń core/engine/. W tym samym commicie usuń core/engine z listy
   `_REMOVE_IN_F1_9` w tests/test_backend_guard.py, bo strażnik wymaga istnienia wymienionych ścieżek,
   a z komentarza nad `_PACKAGES` w tests/test_imports.py zdanie o core.engine. Potem zamknij K-020 i K-206 w STATUS.md.
2. Usuń nn/layers/conv2d.py i conv2d_transpose.py (D-006) — najpierw potwierdź grep-em, że nic ich nie
   importuje. NIE usuwaj nn/layers/spectralnorm.py — zostanie dokończona jako wrapper w F3 (D-007).
   W tym samym commicie usuń ze strażnika pustą już listę `_REMOVE_IN_F1_9` razem z kodem, który z niej korzysta.
3. Przenieś train/models/detection/train_yolo.py, train/models/hybrid/train_clip.py,
   train/scripts/train_dino.py do examples/ (D-011); usuń pusty train/scripts/. Nie naprawiaj ich (K-026).
   W tym samym commicie usuń "train.scripts" z `_PACKAGES` w tests/test_imports.py.
4. pretrained=True → `raise NotImplementedError("Pretrained weights are not available for <Model> yet.")`
   we wszystkich modelach (K-025, D-010); test parametryzowany po modelach z argumentem pretrained.
5. K-024 (podwójne get_submodule): ustal, która wersja jest właściwa (sprawdź użycia), zostaw jedną.
6. K-036: docstring w lunarlearn/tokenizer/utils.py:52 — usuń nieucieczone `\p` (surowy docstring albo `\\p`);
   weryfikacja: `python -W error::SyntaxWarning -c "import lunarlearn.tokenizer"` z usuniętym __pycache__
   i brak ostrzeżenia K-036 w `pytest`.
7. K-053: `git mv tests/tokenizer/test_utlis.py tests/tokenizer/test_utils.py` (moduł przemianowano w F0.3N,
   D-021) — bez zmian treści testów; liczba zebranych testów tokenizera bez zmian (43). Dodaj pusty
   tests/tokenizer/__init__.py. Bez niego nazwa koliduje z tests/core/tensor/test_utils.py i pytest przerywa zbieranie.
8. Strażnik (Z-043), po pkt 3: w tests/test_backend_guard.py zakaż przy imporcie także pośrednich odczytów backendu:
   wywołań `ops.<funkcja>(...)` oraz `get_device()`, `is_gpu()` i podobnych funkcji stanu importowanych po nazwie.
   Dodaj fragmenty wykrywane: `MASK = ops.ones((3, 3))`, `DEV = get_device()` i `if is_gpu(): ...`, a także przepuszczany:
   te same wywołania w ciele funkcji. Na `e8eaf85` jedyne takie miejsca są w train_dino.py, który przenosi pkt 3.
Zmiany testów wymienione w pkt 1–3, 7 i 8 są zatwierdzone.
Pełny `pytest`, STATUS.md, raport wg AGENTS.md §7.
```

#### F1.10 — amp: testy i naprawa

**Agent · effort:** Codex · xhigh

```text
Zadanie F1.10 (typ T+N: najpierw commit z testami, potem commit z naprawą). Przeczytaj docs/STATUS.md
(D-013 i K dotyczące amp / Parameter) oraz opis F1.10 w docs/PLAN.md. Szablony: §5.1 (testy), §5.2 (naprawa).
Zakres: lunarlearn/amp/, core/tensor/parameter.py (master/compute), ustawienia mixed precision w core/backend/.
Wyrocznia: wzory i właściwości; dla dynamicznego loss scalera — sekwencja wartości skali z torch.amp.GradScaler
(na CPU, jeśli zainstalowana wersja torch to wspiera; inaczej reguła z dokumentacji PyTorcha: backoff przy
inf/nan, wzrost co growth_interval kroków bez inf/nan).

Testy: dispatch dtype (które op-y liczą w niższej precyzji przy włączonym AMP; domyślnie AMP wyłączone, D-013);
Parameter: master w float32, compute w niższej precyzji, gradient trafia do master; static scaler: skalowanie
straty i odskalowanie gradientów; dynamic scaler: backoff, growth, pominięcie kroku przy inf/nan, stan
w state_dict / load_state_dict. Testy float16 na CuPy — z markerem gpu.
K-193 (Z-027): gdy AMP rzutuje wejście, `_cast_arg_to` podaje op-owi tensor bez hooków aktywacji. Test (gpu):
wejście z hookiem `out * 3` i gradientem, AMP włączone, porównanie z tym samym wywołaniem bez AMP (z tolerancją
float16). Hook ma zadziałać dokładnie raz, na wyniku końcowym (D-045), a gradient ma dojść do oryginalnego
wejścia w jego typie. Sprawdź: op prosty `neg` z wejściem float32 (liczy w float16), op złożony `var` z wejściem
float16 (liczy w float32) i float32 (bez rzutowania, hook też tylko raz), `add` z wejściami float32 i float16,
gdzie rzutowane jest jedno. W teście upewnij się, że rzutowanie rzeczywiście zaszło.
Napraw to w dyspozytorze AMP. Publiczne `astype` nadal nie przenosi hooków na swój wynik.
Między commitami przeczytaj własne testy jak recenzent: czy porównują z wyrocznią, a nie z wynikiem kodu.
```

##### F1.10-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F1.10 (amp: testy i naprawa) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md, opis F1.10 w docs/PLAN.md (§4) i prompt F1.10 (§6).
Zakres: commity z `git log --oneline --grep="^F1.10:"` (diff i opis każdego).

Sprawdź:
1. Testy. Czy porównują z niezależną wyrocznią, a nie z wynikiem testowanego kodu, i czy tolerancje są uzasadnione?
   Czy sekwencja skali dynamicznego scalera pochodzi z torch.amp.GradScaler albo z reguły w dokumentacji?
   Czy pokryto inf/nan, stan w state_dict / load_state_dict i domyślnie wyłączone AMP (D-013)?
2. Naprawy. Czy usuwają przyczynę, a nie maskują objaw (try/except, przypadki pod test, poluzowane tolerancje)?
   Sprawdź zwłaszcza: odskalowanie gradientów przed clippingiem i krokiem optymalizatora (dokładnie raz),
   pominięcie kroku przy inf/nan, backoff i growth co growth_interval dobrych kroków, master w float32
   i gradient trafiający do master, brak wpływu na wyniki float64 przy wyłączonym AMP. Hooki aktywacji (K-193):
   czy działają raz na wywołanie, także gdy to samo wejście podano dwa razy albo op złożony woła kolejne op-y przez AMP?
3. Zakres. Czy zmiany nie wychodzą poza zadanie i nie zmieniają publicznego API bez wpisu w STATUS.md?
   Nowe problemy spoza zakresu powinny trafić do STATUS.md jako K.
4. Opisy commitów. Czy dla każdego K poprawnie wyjaśniają, na czym polegał błąd i czy matematyka skalowania jest
   poprawna?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem (wzór, wynik PyTorcha albo
uruchomiony przykład) i proponowaną poprawką. Jeśli nie ma uwag — napisz to wprost.
```

#### F1.10a — amp: typ straty i odskalowanie dokładnie raz

**Agent · effort:** Codex · high

```text
Zadanie F1.10a (typ T — tylko testy). Szablon: docs/PLAN.md §5.1.
Zakres: tests/amp/test_amp.py i tests/amp/test_loss_scaler.py.
Przeczytaj w docs/STATUS.md „Przegląd F1.10-C”, K-242, K-243, K-246–K-251, D-045, D-057 i D-058.

Docelowy kontrakt (D-058):
- `unscale_grads(model)` i `step_if_ready(optimizer, model)` nie zmieniają skali. Zmienia ją `amp.update_scale()`,
  wywoływane raz po krokach wszystkich modeli. Na skalerze odpowiada mu `update()`: inf/nan w dowolnym modelu od
  ostatniej aktualizacji obniża skalę, w przeciwnym razie rośnie licznik dobrych kroków. Bez żadnego odskalowania
  od ostatniej aktualizacji skala i licznik się nie zmieniają. Skaler statyczny zostawia skalę bez zmian.
- Drugie `unscale_grads` albo drugi `step_if_ready` dla tego samego modelu przed `update_scale()` zgłasza RuntimeError,
  jeśli stratę przeskalowano. `unscale_grads` i potem jeden `step_if_ready` są poprawne. Bez skalowania nie ma ograniczeń.
- Operacje z REDUCE_FP32 i `nll_loss` zwracają typ mastera także dla wejść float16. Wyniki całkowite bez zmian.

1. K-246 (gpu): `mean`, `cross_entropy`, `nll_loss` i `mean_squared_error` na wejściu float16 z co najmniej 4 próbkami
   dają float32. Po `scale_loss` ze skalą 65536 gradient mastera podzielony przez S zgadza się z PyTorchem na CPU w float32,
   z tolerancją float16. Nie używaj jednego elementu: wtedy dL/da = 1 i inf w aktywacji float16 jest poprawne.
2. K-250 (gpu): `MeanSquaredError` z predykcją float16 i celem jako surowa tablica CuPy float32 oraz jako `Tensor`
   daje ten sam typ i wartość. Dobierz błąd tak, żeby strata przekraczała 65504, a wyrocznią był wzór.
3. K-247: dwa modele i wspólny skaler, obie straty przeskalowane i po `backward` przed pierwszym krokiem. Przypadki: wzrost
   skali oraz inf w pierwszym modelu. Wyrocznia: `torch.amp.GradScaler("cpu")` z dwoma optymalizatorami, gradienty
   i skala po `update`. Przypadek z inf sprawdź w obu kolejnościach kroków.
4. K-248: S = 16, gradient 3, clipping do 2 w miejscu i przez podmianę tablicy (`p.master.grad = ...`), między clippingiem
   a krokiem `scale_loss` i `backward` drugiego modelu. Optymalizator dostaje 2.
5. K-249: `autocast(enabled=False)` między `backward` a krokiem oraz między `backward` a `unscale_grads`. Optymalizator
   dostaje prawdziwy gradient. Przypadek bez skalowania (strata policzona z wyłączonym AMP) nie dzieli gradientu.
6. K-251: hook aktywacji na stracie float16 i float32 działa w `scale_loss` raz, a jego zmiana wyniku trafia do gradientu.
7. Kilka iteracji z ręcznym krokiem: `if amp.unscale_grads(model): optimizer.step(...)`, potem `update_scale()`. Każdy
   gradient jest podzielony raz. Osobno: pominięte `update_scale()` i powtórzone wywołania zgłaszają RuntimeError.

Zatwierdzone zmiany istniejących testów (zapisują stary kontrakt, pozostałych nie ruszaj):
- `test_dispatch_compute_and_return_types`: dla `sum` i `softmax` z float16 oczekiwany typ wyniku to float32;
- `test_dynamic_scale_sequence_and_unscale_with_previous_scale`,
  `test_dynamic_checkpoint_resumes_inside_growth_interval_and_respects_bounds` i
  `test_step_skips_invalid_updates_and_unscales_once`: dodaj aktualizację skali po odskalowaniu lub kroku.
  Oczekiwane wartości bez zmian;
- `test_scaling_half_loss_after_autocast_uses_float32`: `sum` zwróci float32, więc stratę float16 zbuduj przez negację
  i dostosuj znaki. Ten test ma przechodzić przed naprawą i po niej.
Oczekiwane porażki: K-246–K-251 → xfail(strict=True), tylko dla przypadków, które dziś nie przechodzą. Brak `update_scale`
przypisz do K-247. Na końcu sprawdź na kopii poza repo, że testy z pkt 4 i 7 padają, gdy odskalowanie wykona się dwa
razy albo wcale.
```

#### F1.10aN — naprawa K-246–K-251

**Agent · effort:** Codex · high

```text
Zadanie F1.10aN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-246, K-247, K-248, K-249, K-250 i K-251 oraz wszystkie xfaile dodane w F1.10a. Kontrakt: D-058
w STATUS.md i prompt F1.10a.
Zakres zmian: lunarlearn/amp/ oraz jedno wywołanie `amp.update_scale()` po kroku w miejscach używających `step_if_ready`:
train/trainer.py, nn/gans/gan.py (po kroku D i po kroku G), nn/optim/lr_finder/lr_finder.py, ml/linear/logistic_regression.py.
- K-247, K-248: skala zmienia się tylko w aktualizacji, więc wszystkie straty od poprzedniej aktualizacji mają to samo S.
  W `_AmpState` trzymaj jawny stan: czy przeskalowano stratę, które modele odskalowano (z decyzją) i które wykonały
  krok. Aktualizacja go czyści. Trzymaj referencję do modelu, bo samo `id()` może zostać użyte ponownie. `loss_index`,
  słabe referencje i porównywanie tablic stają się zbędne.
- K-249: o odskalowaniu decyduje to, że `scale_loss` przeskalowało stratę, a nie bieżące `STATE.active`. Po pierwszym
  przeskalowaniu kolejne straty przed aktualizacją też skaluj, żeby w jednym gradiencie nie mieszać różnych skal.
- K-246, K-250: wynik redukcji zostaje w typie mastera, a `nll_loss` przechodzi z `FP16_SAFE` do `REDUCE_FP32`.
  `_promote_dtype` i `_maybe_promote_output` stają się zbędne. Nie obniżaj `max_scale`.
- K-251: przenieś hooki tak jak `_cast_arg_to`. Publiczne `astype` bez zmian.
- `state_dict`, `get_config` i `from_config` zachowują pola (D-057). Stan między odskalowaniem a aktualizacją jest tymczasowy
  i nie może trafić do konfiguracji.
Nie naprawiaj K-245 (kolejność w `Trainer`, Z-048), K-252 ani K-253.
Uaktualnij docstringi: kolejność `scale_loss` → `backward` → `unscale_grads` (opcjonalnie) → `step_if_ready` → `update_scale`
oraz typ wyniku redukcji. W STATUS.md zamknij K-242 i K-243 w całości i potwierdź wdrożenie D-058.
W opisie commita wyjaśnij, dlaczego dzielenie przez S′ zamiast S daje g·S/S′ i skąd inf przy S = 65536.
Po naprawie uruchom pełny `pytest` i `pytest -m gpu`.
```

##### F1.10aN-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F1.10a (testy) i F1.10aN (naprawa K-246–K-251) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md („Przegląd F1.10-C”, K-242–K-253, D-057, D-058) i prompty F1.10a i F1.10aN w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F1.10a:"` i `git log --oneline --grep="^F1.10aN:"`.

Sprawdź:
1. Testy. Czy diff testów w F1.10aN to wyłącznie usunięte markery xfail, a F1.10a zmieniło tylko wymienione istniejące testy?
   Na kopii poza repo przywróć po kolei: zmianę skali w `unscale_grads`, rozpoznawanie po tożsamości tablic, zależność
   od `STATE.active`, wynik redukcji w typie wejścia i stratę bez przeniesionych hooków. Za każdym razem testy muszą padać.
2. Naprawy. Porównaj z `GradScaler` losowe sekwencje dla dwóch modeli z inf/nan, akumulacją i clippingiem (w miejscu
   i przez podmianę). Czy po aktualizacji nie zostaje stan ani referencja do modelu? Czy pominięte `update_scale()` daje
   czytelny błąd? Czy `cross_entropy` dla 4 próbek od skali 1024 nie gubi kroków w 80 iteracjach?
3. Zakres. Czy każde użycie `step_if_ready` w pakiecie ma aktualizację skali, a K-245, K-252 i K-253 pozostały otwarte?
   Czy zmiana API jest w STATUS.md, a format `state_dict` i konfiguracji się nie zmienił?
4. Opisy commitów. Czy matematyka skalowania jest poprawna?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F1.10b — amp: testy ochronne stanu i docstringi

**Agent · effort:** Codex · medium

```text
Zadanie F1.10b (typ T+N: najpierw commit z testami, potem commit z docstringami). Szablony: docs/PLAN.md §5.1 i §5.2.
Zakres: tests/amp/test_loss_scaler.py, potem docstringi w lunarlearn/amp/amp.py. Logiki nie zmieniaj.
Przeczytaj w docs/STATUS.md „Przegląd F1.10aN-C”, K-259, D-057, D-058 i Z-051.

Kod jest poprawny, ale pięć zepsutych wersji przechodzi dziś wszystkie testy. Nowe testy mają przejść od razu, bez xfail.
Jeśli któryś nie przechodzi, zapisz K w STATUS.md, oznacz xfail(strict=True) i zgłoś. Nie naprawiaj tego tutaj.
Użyj istniejących `_Model`, `_Optimizer` i `active_scaler`. Testy na CPU, bez markera gpu.
1. Wspólna skala (K-249): S = 16, strata 3p przeskalowana i po `backward`, potem strata 5p policzona w `autocast(enabled=False)`
   i przeskalowana. Po `unscale_grads` gradient to 8, tak samo w `torch.amp.GradScaler("cpu")`.
2. Przerwana iteracja: `scale_loss` i `backward` bez kroku, potem `update_scale()`. Skala i licznik bez zmian, a `scale_loss`
   po `autocast(enabled=False)` zwraca niezmienioną stratę.
3. Zwolnienie modelu: po `step_if_ready` i usunięciu modelu słaba referencja nadal na niego wskazuje, a po `update_scale()` już nie.
   Użyj `gc.collect()`. Przypadki: krok wykonany i krok pominięty przez inf.
4. `load_state_dict` po odskalowaniu z inf: następne `update()` nie zmienia wczytanego stanu (D-057).
5. Konfiguracja po odskalowaniu z inf jest taka sama jak przed nim, a `update()` na skalerze z `from_config` nie zmienia skali.

Sprawdź na kopii poza repo, że każda z tych zmian daje porażkę nowych testów:
- `scale_loss` sprawdza tylko `STATE.active`;
- `update_scale()` nie zeruje `loss_scaled`;
- `STATE.unscaled` nie przechowuje modelu;
- `load_state_dict` nie czyści `_found_inf`;
- `get_config` zapisuje `_found_inf`.

Drugi commit, K-259 (tylko docstringi, po angielsku):
- `unscale_grads`: wywołać po ostatnim `backward` danego modelu, bo późniejszy dodaje gradient pomnożony przez S;
- `update_scale`: wywołać także po przerwaniu iteracji. Wtedy skala i licznik się nie zmieniają, a skalowanie się kończy.
Wywołań `update_scale()` w `Trainer`, `LRFinder`, `GAN` i `LogisticRegression` tu nie testuj. Są w F2.7, F3 gr. 7, F7 i F5.
Na końcu uruchom `pytest`, `pytest tests/amp -m gpu` i `ruff check`, zamknij K-259 w STATUS.md i zaktualizuj §1.
```

#### F1.11 — punkt kontrolny F1 (R)

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po fazie F1 (zadanie F1.11). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów.

Dodatkowo:
- potwierdź M0 (§3): test_imports zielony, testy autogradu i op-ów zielone, strażnik K-004 zielony,
  `pytest -m gpu` zielony. Jeśli któreś kryterium nie jest spełnione — zaproponuj zadania domykające F1
  (z wpisami w §6), zamiast ogłaszać M0;
- rozpisz F2 (tabela w §4 jest wstępna) i dopisz do §6 sekcję „Faza F2” z gotowymi promptami dla KAŻDEGO
  zadania F2 w kolejności wykonania: T i N jako osobne wpisy, gotowe prompty przeglądów `<ID>-C`, na końcu punkt kontrolny F2.9;
- uszczegółów szkic F3 na tyle, by F2.9 mógł go rozpisać;
- rozstrzygnij Z-005: czy po F1.8 i F1.9 zrobić zadanie mechaniczne S na pozostałe problemy ruff
  (B904, B905, F401 poza __init__) — na podstawie `ruff check lunarlearn --statistics`;
- rozstrzygnij Z-015 (opcjonalne `scipy.special.erf`) razem z Q-5, bo zależy od zgody na SciPy;
- przypisz zadania otwartym K, które ich nie mają. Na 2026-12-13 to K-023, K-059 (czeka na Q-5), K-099, K-106,
  K-109 (czeka na Q-8), K-220 (skalary NumPy i listy spoza zakresu typu), K-221 (`ops.slice` z tablicą hosta
  i indeksem na GPU) K-234 (liczby zespolone w `serialize_value`), K-252 (`to_compute()` a `autocast(enabled=False)`)
  i K-253 (`checkpoint` bez ustawień `autocast`);
- w promptach F2.5 (T) i F2.5N wpisz wprost K-204 i uwagę o wzorze `SGDMomentum` spod tabeli F2 w §4;
- w prompcie F2.6 (T) wpisz testy `DataLoader` z markerem `gpu` dla `normalize=True` i `to_tensor=False`, a w F2.6N
  naprawę K-223. Trening na GPU w F2.8 ma iść po niej;
- w prompcie F2.2 (T) wpisz testy inicjalizacji z tabeli F2 (Z-034), a w promptach N wszystkie otwarte K, które STATUS.md §6
  kieruje do danego zadania. Na 2026-12-13: F2.2 — K-096, K-113 (aktywacje),
  K-201, K-202; F2.3 — K-033, K-060, K-113 (warstwa `ReLU`), K-199; F2.4 — K-230; F2.5 — K-095, K-204;
  F2.7 — K-245, K-257, K-258;
- w prompcie F2.7 (T) wpisz testy kolejności kroków przy AMP z uwagi pod tabelą F2 w §4 (Z-048, Z-051).
Commit: "plan: checkpoint F1".
```

### Faza F2

Wspólne dla promptów tej fazy:
- Wszystkie K wymienione w prompcie T są potwierdzone uruchomieniem (sonda F1.11). Nie uruchamiają punktu 5 szablonu §5.1
  („> ~30% porażek z jednej przyczyny”). Zatrzymaj się dopiero przy nowej przyczynie, której prompt nie wymienia.
- Kontrakty, których kod jeszcze nie spełnia, opisują decyzje D-061–D-064 w STATUS.md §4.
- Warstwy testowe do F2.3N: `Dense(n, activation="tanh", w_init="he", bias=False)` albo własna mała klasa. Domyślna `Dense`
  nie działa (K-060, K-096, K-199).
- Każde T kończy kontrola czułości (§5.1 pkt 4a). W raporcie i STATUS.md podaj listę zepsutych wersji i testów, które je wykryły.

#### F2.1 — Module, kontenery, BaseLayer (T)

**Agent · effort:** Codex · high

```text
Zadanie F2.1 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: lunarlearn/nn/module.py, nn/container.py, nn/layers/base_layer.py → tests/nn/test_module.py,
tests/nn/test_container.py, tests/nn/layers/test_base_layer.py.
Przeczytaj w docs/STATUS.md „Punkt kontrolny F1.11”, D-054, D-061, K-095 i K-260–K-264.
Wyrocznia: kontrakt D-061 oraz takie same drzewa zbudowane z torch.nn.Module, Sequential i ModuleList.

Modele testowe: zagnieżdżony Module z warstwą, własnym Parameter, listą warstw, ModuleList, Sequential w środku,
SharedBlock i warstwą, która ma dziecko typu Module.
1. `train()` i `eval()`: flaga `training` zmienia się w każdym elemencie drzewa, także w listach, ModuleList i dzieciach BaseLayer.
   Po `eval()` Dropout w Sequential zwraca wejście bez zmian (K-260).
2. `parameters()` i `named_parameters()` (K-261): komplet, w kolejności deklaracji, każdy Parameter raz (także wspólna waga dwóch
   warstw). Nazwy jak w PyTorchu: `0.W` w Sequential i ModuleList, `encoder.0.W` w zagnieżdżeniu, bez powtórzeń. Dla nazwy
   `a.b.W` wywołanie `get_submodule("a.b")` zwraca właściciela. `with_layer=True` daje słowniki {"param", "layer"}, gdzie
   `layer` to warstwa z tym parametrem, a None dla Parameter wprost w Module. Warstwa z `trainable=False` jest pomijana.
3. `modules()`, `named_modules()`, `get_submodule()`: każdy element raz, a nazwa z `named_modules()` prowadzi do tego samego obiektu.
   Nieistniejąca ścieżka daje czytelny błąd.
4. `state_dict()` i `load_state_dict()`:
   - po wczytaniu do drugiego modelu wyjścia są identyczne. Warianty: warstwy zainicjalizowane oraz leniwe, gdzie stan ma zadziałać
     przy pierwszym forwardzie (K-263);
   - stan jest niezależną kopią (K-264): krok na modelu nie zmienia wcześniejszego stanu, a modele nie mają wspólnych tablic ani warstw.
     Uwzględnij własny Module z listą warstw;
   - jeden test `gpu`: stan z modelu na GPU wczytany do modelu na CPU i odwrotnie.
5. `repr`, `count_parameters`, `summary` (K-262): działają dla Module, Sequential i BaseLayer, a liczba parametrów zgadza się z PyTorchem
   także dla warstwy z parametrami innymi niż W i b.
6. Sequential: kolejność warstw, `add`, `return_activations` w trzech trybach, dwie warstwy tej samej klasy w słowniku aktywacji.
   ModuleList: `append`, `extend`, `len`, indeksowanie, iteracja. `freeze()` i `unfreeze()` obejmują wszystkie parametry warstwy.
7. `set_param` przed inicjalizacją: ustawienia (np. `lr_scale`) trafiają do parametru po pierwszym forwardzie.
8. `Module.zero_grad()` → xfail K-095. Ten marker zdejmie dopiero F2.5N.

Nowe katalogi testów: jeśli nazwa pliku powtarza się w innym katalogu bez `__init__.py`, dodaj `__init__.py` (K-053).
Kontrola czułości, co najmniej: `eval()` bez przejścia po liście, zgubiony parametr w zagnieżdżonej liście, powtórzona wspólna waga,
`state_dict` zwracający żywą tablicę.
```

#### F2.1N — naprawa Module i kontenerów

**Agent · effort:** Codex · high

```text
Zadanie F2.1N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-260, K-261, K-262, K-263, K-264 i wszystkie xfaile dodane w F2.1 oprócz K-095 (zostaje dla F2.5N).
Kontrakt: D-061 w docs/STATUS.md i prompt F2.1.
Zakres zmian: lunarlearn/nn/module.py, nn/container.py, nn/layers/base_layer.py, core/tensor/parameter.py (tylko `state_dict`).
- K-260 i K-261 mają wspólną przyczynę: każda metoda sama przechodzi po atrybutach i pomija inne przypadki. Zrób jedno przejście po
  bezpośrednich dzieciach (atrybut, lista, krotka, ModuleList, Sequential) i oprzyj na nim `train`, `eval`, `named_parameters`
  i `named_modules`. Powtórzenia usuwaj po tożsamości obiektu. Publiczne nazwy metod bez zmian.
- `with_layer=True` ma działać też dla Sequential. Korzystają z tego amp/ i GradientProcessor.
- K-263: stan odłożony w `_pending_state` zastosuj zaraz po `initialize()`, przed pierwszym użyciem wag. Sprawdzona próba:
  opakowanie `initialize` podklas w `BaseLayer.__init_subclass__`. Nie dopisuj wywołania ręcznie w każdej warstwie.
- K-264: `state_dict()` kopiuje tablice, a listy warstw zapisuje przez ich `state_dict()`. Zapis na dysk, sprawdzanie brakujących
  kluczy i stan optymalizatora (K-272) zostają w F4.
- W zmienianych plikach usuń zgłoszenia B904, B905 i F401 (AGENTS.md §6, „Ruff”). To 16 z 19 B904 w pakiecie.
Sprawdź, że `Stateful.to`, tests/test_runtime_switch.py i tests/amp nadal przechodzą. Uruchom `pytest` i `pytest -m gpu`.
W opisie commita wyjaśnij, dlaczego wspólna waga zebrana dwa razy dostawałaby dwa kroki optymalizatora.
```

##### F2.1N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F2.1 (testy) i F2.1N (naprawa Module, kontenerów i BaseLayer) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (D-061, K-095, K-260–K-264) i prompty F2.1 i F2.1N w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F2.1:"` i `git log --oneline --grep="^F2.1N:"`.

Sprawdź:
1. Testy. Czy oczekiwane nazwy, kolejność i liczba parametrów pochodzą z PyTorcha lub kontraktu, a nie z wyniku kodu?
   Czy diff testów w F2.1N to wyłącznie usunięte markery xfail? Na kopii poza repo wprowadź po kolei cztery zmiany z kontroli
   czułości w prompcie F2.1 i dwie własne. Testy muszą padać.
2. Naprawy. Zbuduj drzewo, którego nie ma w testach: ModuleList w liście w BaseLayer w Module, ze wspólną wagą i SharedBlock.
   Porównaj nazwy i liczbę parametrów z odpowiednikiem w PyTorchu. Czy stan wczytany do leniwej warstwy działa też, gdy warstwę
   zainicjalizowano ręcznie przez `initialize()`, i czy drugi forward nie nadpisuje wag?
   Czy `state_dict()` nie kopiuje przypadkiem do modelu tablic użytkownika?
3. Zakres. Czy K-095 i K-272 pozostały otwarte? Czy przenoszenie modelu między CPU i GPU nadal działa?
   Czy liczba problemów ruff spadła, bez zmian w niezwiązanych plikach?
4. Opisy commitów. Czy wyjaśniają przyczynę każdego K?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F2.2 — aktywacje i inicjalizacje (T)

**Agent · effort:** Codex · high

```text
Zadanie F2.2 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: lunarlearn/nn/activations/, lunarlearn/nn/initializations/ → tests/nn/activations/test_activations.py,
tests/nn/initializations/test_initializations.py.
Przeczytaj w docs/STATUS.md D-036, D-043, D-061, K-096, K-113, K-201, K-202, K-265, K-266 i K-267.

Aktywacje — test tabelaryczny po całym `ACTIVATIONS` (razem z `relu6`, `linear` i kluczem "None"). Wyrocznia: PyTorch.
1. Wartość i gradient w float64 (PyTorch i `check_grad`) oraz w float32. `gelu` w obu wariantach `approximate`, `leaky_relu` i `elu`
   z niedomyślnym `alpha`, `softmax` i `log_softmax` z `axis` innym niż ostatnia.
2. Punkty niegładkie: `relu` w 0 i `relu6` w 0 oraz 6 mają pochodną 0, jak w PyTorchu (K-113).
3. Krańce: ±100 dla float32 i ±1000 dla float64. Wartości i gradienty skończone i równe PyTorchowi (K-267).
4. `linear`: gradient dochodzi do wejścia także wewnątrz `checkpoint` (K-096).
5. `get_activation`: nazwa, None, własna funkcja, nieznana nazwa i zły typ. `relu6` da się zaimportować z pakietu.
6. Wybrane przypadki także z markerem `gpu`. Użyj fixture `ops_backend` (STATUS.md §5).

Inicjalizacje — kontrakt D-061: pierwsza oś to wyjścia, druga wejścia, dalej jądro, czyli (out, in, *kernel).
7. `calculate_fan_in_and_fan_out` zgodne z `torch.nn.init._calculate_fan_in_and_fan_out` dla kształtów 2D–5D (K-265).
   Bierz kształty, w których fan_in różni się od fan_out, np. (400, 100) i (8, 3, 5, 7).
8. He, Xavier i LeCun, rozkład normalny i jednostajny: średnia, odchylenie i granice według wzorów, na tablicach o ≥ 20 tys.
   elementów. Tolerancja z błędu statystycznego (odchylenie std ma względny błąd ok. 1/sqrt(2n)), a nie dobrana do wyniku.
9. Orthogonal dla macierzy wysokiej, szerokiej i jądra 4D (Z-034, K-202): kształt, ortonormalność kolumn albo wierszy, `gain`.
10. Jądra konwolucji i Orthogonal także z markerem `gpu` (Z-034, K-201).
11. Aliasy: każda nazwa z `ALIASES` daje rozkład zgodny ze swoją nazwą, także z `uniform=` podanym przez `initialize_weights` (K-266).
    `auto` dla każdej aktywacji z `ACTIVATIONS`, także `relu6` i None. `gain` mnoży wagi dla każdej metody.
    Wielkość liter w nazwie nie ma znaczenia. Własna funkcja `init(shape)` działa.
12. `initialize_weights`: `bias=False`, `zero_bias`, `bias_value`, stały seed daje te same wagi, a typ to `backend.DTYPE`.

Grupa osi `groups` w konwolucjach i komórki RNN mają inny układ wag i należą do F3. Tu ich nie testuj.
Kontrola czułości, co najmniej: zamienione fan_in i fan_out, pochodna `relu6` w 6 równa 0,5, `xavier_uniform` z rozkładem normalnym.
```

#### F2.2N — naprawa aktywacji i inicjalizacji

**Agent · effort:** Codex · high

```text
Zadanie F2.2N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-096, K-113 (część dotycząca aktywacji), K-201, K-202, K-265, K-266, K-267 i wszystkie xfaile dodane w F2.2.
Kontrakt: D-061 w docs/STATUS.md i prompt F2.2.
Zakres zmian: lunarlearn/nn/activations/, lunarlearn/nn/initializations/.
- K-267, K-113, K-096: użyj gotowych, sprawdzonych operacji zamiast składania wzorów od nowa. Sprawdzone w sondzie (zgodne z PyTorchem
  w float32 i float64): `sigmoid`, `relu`, `elu`, `softmax` i `log_softmax` → `ops.*`, relu6 = `ops.clip(x, 0, 6)`,
  swish = `x * ops.sigmoid(x)`, softplus = `-ops.log_sigmoid(-x)`, mish = `x * ops.tanh(softplus(x))`,
  selu = `scale * ops.elu(x, alpha)`, `linear` zwraca wejście. Sygnatury funkcji bez zmian.
- K-265: układ (out, in, *kernel). Popraw docstring i sprawdź, kto woła `calculate_fan_in_and_fan_out`. Dziś przez
  `initialize_weights` podają (out, in) Dense, (G, out, in, *k) konwolucje, (n_in, hs) komórki RNN. Warstw nie zmieniaj: konwolucje
  i komórki dostaną poprawkę w F3 gr. 1 i 4. Zapisz to w K-265 jako naprawę częściową.
- K-266: aliasy mają ustalać rozkład niezależnie od domyślnego `uniform=False`. `gain` stosuj dla wszystkich metod.
- `xp.prod` na krotce (K-201) zastąp liczeniem na liczbach Pythona, bo kształt nie jest danymi z GPU.
- Wyeksportuj `relu6` w `nn/activations/__init__.py`.
W opisie commita pokaż na przykładzie Dense 784 → 256 → 10, jak zły fan_in podnosił startową stratę (sonda: 20,3 zamiast 3,2,
a dla zgadywania ln 10 ≈ 2,30), i dlaczego `0 * inf` w złożonym wzorze daje NaN.
Na końcu `pytest` i `pytest -m gpu`.
```

##### F2.2N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F2.2 (testy) i F2.2N (naprawa aktywacji i inicjalizacji) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (D-036, D-043, D-061, K-096, K-113, K-201, K-202, K-265–K-267) i prompty F2.2 i F2.2N w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F2.2:"` i `git log --oneline --grep="^F2.2N:"`.

Sprawdź:
1. Testy. Czy rejestr obejmuje wszystkie aktywacje z `ACTIVATIONS`, a tolerancje statystyk wynikają z liczby próbek?
   Czy testy odróżniają fan_in od fan_out i rozkład normalny od jednostajnego? Sprawdź to na zepsutej kopii.
   Czy diff testów w F2.2N to wyłącznie usunięte markery xfail?
2. Naprawy. Porównaj z PyTorchem wartości i gradienty na siatce punktów od −1000 do 1000 w float32 i float64, z ±0 i ±inf.
   Porównaj odchylenie wag z `torch.nn.init` dla kilku kształtów. Policz stratę startową sieci 784 → 256 → 10.
   Czy `linear` zwracające ten sam obiekt nie psuje hooków aktywacji i `checkpoint`?
3. Zakres. Czy warstwy konwolucyjne i RNN pozostały bez zmian, a K-113 i K-265 mają zapisaną pozostałą część?
4. Opisy commitów. Czy matematyka (fan_in, stabilność na krańcach) jest poprawna?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F2.3 — warstwy podstawowe (T)

**Agent · effort:** Codex · high

```text
Zadanie F2.3 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: nn/layers/dense.py, dropout.py, flatten.py, activation.py, relu.py, identity.py w lunarlearn/
→ tests/nn/layers/test_<moduł>.py.
Przeczytaj w docs/STATUS.md D-036, D-061, K-033, K-060, K-113, K-199, K-268 i K-269.
Wyrocznia: torch.nn.Linear z przekopiowanymi wagami (W ma układ (nodes, n_in), jak `weight`), torch.nn.functional dla reszty.
K-060 i K-199 blokują domyślną Dense. Testy domyślnej konfiguracji oznacz xfail, a pozostałe własności sprawdź na
`w_init="he"`, `bias=False`, żeby marker nie zasłaniał innych błędów.

Dense:
1. Forward i gradienty W, b i wejścia zgodne z torch.nn.Linear + aktywacja, dla wszystkich aktywacji z `ACTIVATIONS`.
2. Domyślne argumenty (`w_init="auto"`, `bias=True`) działają, a bias ma kształt (1, nodes) (K-060, K-199). Użyj innej liczby próbek
   niż `nodes` oraz równej, bo przy równej błąd nie rzuca wyjątku, tylko daje zły wynik.
3. Wejście z dodatkowymi osiami (N, T, n_in) i (N, H, W, n_in) jak w torch.nn.Linear (K-268). Wejście 1D → czytelny ValueError.
4. `transpose_weight=True`: W ma kształt (n_in, nodes), a wynik to A @ W + b (K-269). `weight_norm=True`: wzór policzony ręcznie.
5. `keep_prob < 1`: dropout działa tylko w trybie uczenia.
6. Leniwa inicjalizacja: po pierwszym forwardzie `input_shape`, `output_shape` i liczba parametrów są poprawne. `initialize()` ręcznie
   i przez forward daje te same wagi przy tym samym seedzie.
7. Walidacja w `__init__`: złe `nodes`, `gain`, `keep_prob`, nazwa aktywacji i inicjalizacji. Poprawne i dziś odrzucane:
   `activation=None`, `nodes=np.int64(3)`, własna funkcja jako `w_init` lub `activation`. Dla porażek dodaj nowe K.

Pozostałe:
8. Dropout: maska i skala 1/keep_prob przy stałym seedzie, średnia zachowana statystycznie, tożsamość w `eval()`, gradient równy masce.
   `Dropout(1.0)` jako tożsamość (dziś ValueError → nowe K).
9. Flatten dla 2D–5D, ReLU (K-113, pochodna 0 w zerze), Activation po nazwie i z własną funkcją, Identity: wynik, gradient, kształty.
10. Mały Sequential (Flatten → Dense → Dense) float32 na CPU i GPU (marker `gpu`): predykcja i gradienty zgodne z PyTorchem.
K-033 to docstring. Nie pisz dla niego testu, sprawdzi go F2.3N.
Kontrola czułości, co najmniej: bias o kształcie (nodes, 1), brak transpozycji W, dropout aktywny w `eval()`, brak skali 1/keep_prob.
```

#### F2.3N — naprawa warstw podstawowych

**Agent · effort:** Codex · high

```text
Zadanie F2.3N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-033, K-060 (część `Dense`), K-113 (warstwa `ReLU`), K-199, K-268, K-269 i wszystkie xfaile dodane w F2.3.
Kontrakt: prompt F2.3 i D-061 w docs/STATUS.md.
Zakres zmian: nn/layers/dense.py, dropout.py, flatten.py, activation.py, relu.py, identity.py oraz `initialize_weights`
w nn/initializations/initializations.py (wszystko w lunarlearn/).
- K-060 ma dwie przyczyny: walidacja w `Dense.__init__` nie zna `auto`, a `initialize_weights` nie przekazuje `activation` do
  `get_initialization`. Walidację oprzyj na `get_initialization`, żeby lista nazw była w jednym miejscu. Ta sama walidacja jest
  w konwolucjach, które naprawi F3 gr. 1. Zapisz w K-060, co zostaje.
- K-199: bias (1, nodes), czyli tak jak w docstringu i w warstwach rekurencyjnych.
- K-268: liczba cech wejścia to ostatnia oś, także przy leniwej inicjalizacji.
- K-269: popraw kształt W przy własnej inicjalizacji. Transformer i BERT używają tej flagi ze wspólną wagą o innym układzie. Tych
  modeli nie zmieniaj (F3 gr. 10), tylko zapisz w K-269, czego potrzebują.
- K-033: popraw ścieżkę w docstringu. Sprawdzenie: `lunarlearn.nn.activations.ACTIVATIONS` istnieje.
- Uzupełnij docstringi: kształty (*, n_in) → (*, nodes), znaczenie `keep_prob` (prawdopodobieństwo zachowania, odwrotnie niż `p` w PyTorchu).
Na końcu `pytest` i `pytest -m gpu`.
```

##### F2.3N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F2.3 (testy) i F2.3N (naprawa warstw podstawowych) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (D-061, K-033, K-060, K-113, K-199, K-268, K-269) i prompty F2.3 i F2.3N w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F2.3:"` i `git log --oneline --grep="^F2.3N:"`.

Sprawdź:
1. Testy. Czy wagi są kopiowane do PyTorcha, a wynik nie jest porównywany sam ze sobą? Czy są przypadki z liczbą próbek równą i różną
   od `nodes`? Na kopii poza repo wprowadź zmiany z kontroli czułości w prompcie F2.3. Testy muszą padać.
   Czy diff testów w F2.3N to wyłącznie usunięte markery xfail?
2. Naprawy. Porównaj z torch.nn.Linear losowe kształty wejścia 2D–5D w float32 i float64 na CPU i GPU. Wytrenuj kilka kroków
   domyślnej sieci `Dense(16, activation="relu") → Dense(3)` i sprawdź, że wszystkie parametry się zmieniają.
   Czy Dropout w AMP i na GPU zachowuje typ i skalę?
3. Zakres. Czy konwolucje, Transformer i BERT pozostały bez zmian, a K-060 i K-269 opisują pozostałą część?
   Czy publiczne argumenty warstw się nie zmieniły?
4. Opisy commitów. Czy wyjaśniają, dlaczego zły kształt biasu bywał niewidoczny?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F2.4 — straty podstawowe (T)

**Agent · effort:** Codex · medium

```text
Zadanie F2.4 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: klasy CrossEntropy, MeanSquaredError, BinaryCrossEntropy i BinaryCrossEntropyWithLogits w lunarlearn/nn/loss/loss.py
→ tests/nn/loss/test_loss.py. Pozostałe straty należą do F3 gr. 5.
Operacje pod spodem mają testy z F1.7. Tu sprawdzasz klasy: domyślne argumenty, kształty podawane przez użytkownika i gradient.
Przeczytaj w docs/STATUS.md D-044, D-046, D-058, K-230 i K-287. Wyrocznia: torch.nn.functional.

1. CrossEntropy: logity i indeksy klas (D-044), etykiety jako Tensor i tablica, klasy na innej osi (`axis=1` dla (N, C, H, W)), duże logity
   ±1000, etykieta spoza zakresu → ValueError. Domyślne `eps=1e-8` zmienia wynik o ok. 1,7e-8. Sprawdź, skąd się bierze,
   i porównuj z tolerancją wynikającą ze wzoru albo z `eps=0`.
2. MeanSquaredError: zwykłe kształty i gradient obu argumentów. Rozgłaszanie zostaje jak w PyTorchu.
3. BinaryCrossEntropy: prawdopodobieństwa wewnątrz (0, 1). Dla p równego 0 lub 1 biblioteka przycina do `eps`, a PyTorch ogranicza
   logarytm do −100. To konwencja, więc wartość oczekiwaną policz ze wzoru z docstringa.
4. Cele o kształcie (N,) przy predykcjach (N, 1), w obu stratach binarnych. Wynik ma być taki jak dla celów (N, 1) (K-287).
   BinaryCrossEntropyWithLogits po cichu liczy dziś stratę na macierzy (N, N). Użyj N > 1 i różnych etykiet.
5. Wyjście jest skalarem, `backward()` daje gradient równy PyTorchowi, a strata policzona w `no_grad` nie ma grafu.
K-230 to docstring. Nie pisz dla niego testu, sprawdzi go F2.4N.
Kontrola czułości, co najmniej: suma zamiast średniej, zła oś klas, rozgłoszenie (N, 1) z (N,).
```

#### F2.4N — naprawa strat podstawowych

**Agent · effort:** Codex · medium

```text
Zadanie F2.4N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-230, K-287 i wszystkie xfaile dodane w F2.4.
Zakres zmian: lunarlearn/nn/loss/loss.py oraz `binary_cross_entropy_with_logits` w lunarlearn/core/tensor/ops.py.
- K-287: cel 1D staje się kolumną, gdy predykcje mają więcej osi, tak jak w `_binary_cross_entropy_impl`. Uzupełnij docstring
  operacji. Sprawdź, czy `focal` i inne operacje używające `_binary_cross_entropy_logits_elements` nadal przechodzą testy.
- K-230: docstring CrossEntropy ma opisywać logity (bez końcowego softmax) i indeksy klas z [0, C), zgodnie z D-044, z krótkim
  przykładem. Sprawdzenie: przykład z docstringa uruchomiony ręcznie daje podany wynik.
- Dopisz docstringi pozostałym trzem klasom z zakresu: wzór, kształty, kiedy użyć wersji na logitach (D-056).
Na końcu `pytest` i `pytest -m gpu tests/core`.
```

##### F2.4N-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F2.4 (testy) i F2.4N (naprawa strat podstawowych) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (D-044, D-046, D-056, K-230, K-287) i prompty F2.4 i F2.4N w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F2.4:"` i `git log --oneline --grep="^F2.4N:"`.

Sprawdź:
1. Testy. Czy wyrocznią jest PyTorch albo wzór i czy tolerancja dla `eps` jest uzasadniona? Na zepsutej kopii zamień średnią na sumę
   i cofnij K-287. Testy muszą padać. Czy diff testów w F2.4N to wyłącznie usunięte markery xfail?
2. Naprawy. Porównaj z PyTorchem straty binarne dla (N,), (N, 1) i (N, C). Czy zmiana nie zepsuła rozgłaszania w `focal`?
3. Zakres. Czy pozostałe straty w loss.py są bez zmian?
4. Docstringi. Uruchom przykłady i porównaj z opisem.

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F2.5 — optymalizatory podstawowe (T)

**Agent · effort:** Codex · high

```text
Zadanie F2.5 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: base_optimizer.py, sgd.py, sgd_momentum.py, adam.py, adamw.py w lunarlearn/nn/optim/optimizers/
→ tests/nn/optim/test_optimizers.py, jako tabela, do której F3 gr. 6 dopisze pozostałe optymalizatory.
Przeczytaj w docs/STATUS.md D-063, K-095, K-204, K-270, K-271, K-273 i K-288.
Wyrocznia: torch.optim, te same wagi i gradienty, 5 kroków z innym gradientem w każdym kroku, float64.

Uwaga o `SGDMomentum` (Z-032): klasa liczy `v = beta*v + (1-beta)*grad`, a torch.optim.SGD `v = beta*v + grad`. Przy stałym kroku wyniki
są równe, gdy PyTorch dostanie `lr * (1 - beta)`. `dampening=beta` nie pasuje, bo PyTorch pomija je w pierwszym kroku. Inny wzór to
konwencja biblioteki, nie błąd, więc nie zgłaszaj go jako K. `SGD` nie ma momentum ani nesterova i to też nie jest błąd.

1. Wagi po każdym z 5 kroków: SGD, SGDMomentum, Adam (domyślne i inne beta, epsilon), AdamW z `weight_decay=0`.
2. Zanik wag (D-063): AdamW z `weight_decay=0.1` bez dodatkowych flag jak torch.optim.AdamW (K-270), z kolejnością: najpierw zanik starych
   wag, potem krok (K-271). Użyj dużych wartości (`lr=0.1`, `weight_decay=0.5`), bo różnica jest rzędu lr². SGD z `weight_decay` ustawionym
   na parametrze i `enable_weight_decay=True` jak torch.optim.SGD(weight_decay=...).
3. Parametr, który pierwszy gradient dostaje w 3. kroku, jak w torch.optim.Adam i AdamW (K-288).
4. Wybór kroku i zaniku: `base_lr`, `lr_scale`, `weight_decay`, `weight_decay_scale`, `decay_exempt` i `frozen` na parametrze i na warstwie,
   z priorytetem z docstringów. K-204 wprost: `lr=0.1`, `lr_scale=0.5`, gradient 1 → każdy krok zmienia wagę o 0,05, a
   `optimizer.learning_rate` zostaje 0,1. Drugi parametr bez skali nadal dostaje pełny krok.
5. Własny optymalizator parametru i warstwy: krok wykonuje on, a nie optymalizator główny.
6. `zero_grad` (K-095) dla listy parametrów i dla wyniku `parameters(with_layer=True)` (K-273). Po nim `grad` jest None.
   To samo dla `Module.zero_grad`, które ma już xfail z F2.1.
7. Parametr bez gradientu zostaje bez zmian. Krok nie zmienia gradientu ani nie podmienia tablicy wag (tożsamość `param.data`).
8. float32 na CPU i GPU (marker `gpu`): po 5 krokach te same wagi w granicach tolerancji.
Zapis i odczyt stanu optymalizatora (K-272) należy do F4.
Kontrola czułości, co najmniej: brak korekcji obciążenia w Adamie, zanik po kroku, `lr_scale` zmieniające `learning_rate`,
wspólny licznik kroków.
```

#### F2.5N — naprawa optymalizatorów podstawowych

**Agent · effort:** Codex · high

```text
Zadanie F2.5N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-095, K-204, K-270, K-271, K-273, K-288 i wszystkie xfaile dodane w F2.5, a także xfail K-095 w testach z F2.1.
Kontrakt: D-063 w docs/STATUS.md i prompt F2.5. Wzór `SGDMomentum` (`v = beta*v + (1-beta)*grad`) zostaje bez zmian (Z-032).
Zakres zmian: base_optimizer.py, sgd.py, sgd_momentum.py, adam.py, adamw.py w lunarlearn/nn/optim/optimizers/
oraz core/tensor/parameter.py (K-095).
- K-095: `Parameter.data` i `Parameter.grad` dostają settery, które zapisują do `master`. Jedna zmiana naprawia `zero_grad` optymalizatora
  i modułu, zanik wag oraz GradientProcessor. `grad` ma przyjmować None.
- K-204: licz nowy krok zamiast `*=` na tablicy `self.learning_rate`.
- K-271: wywołaj `_apply_weight_decay` przed krokiem w czterech klasach z zakresu. Pozostałe 18 ma ten sam błąd i dostanie poprawkę
  w F3 gr. 6 razem z testami. Zapisz je w K-271, tak samo jak resztę K-270 i K-288.
- K-270: optymalizator z argumentem `weight_decay` włącza zanik sam. `enable_weight_decay` zostaje jako wyłącznik.
- K-288: licznik kroków trzymaj w stanie parametru, jak PyTorch.
- K-273: `zero_grad` przyjmuje też słowniki z `parameters(with_layer=True)`, tak jak `_iter_params`.
W opisie commita wyprowadź różnicę lr²·wd·u z K-271 i wyjaśnij, dlaczego wspólny licznik zaniża pierwszy krok spóźnionego parametru.
Na końcu `pytest` i `pytest -m gpu`.
```

##### F2.5N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F2.5 (testy) i F2.5N (naprawa optymalizatorów podstawowych) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (D-063, K-095, K-204, K-270–K-273, K-288, Z-032) i prompty F2.5 i F2.5N w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F2.5:"` i `git log --oneline --grep="^F2.5N:"`.

Sprawdź:
1. Testy. Czy gradient zmienia się między krokami, a porównanie z torch.optim obejmuje każdy krok? Czy `SGDMomentum` porównano
   z `lr * (1 - beta)`? Na kopii poza repo wprowadź zmiany z kontroli czułości w prompcie F2.5. Testy muszą padać.
   Czy diff testów w F2.5N to wyłącznie usunięte markery xfail?
2. Naprawy. Porównaj z torch.optim 50 kroków z losowymi gradientami, zanikiem i parametrem, który czasem nie dostaje gradientu.
   Sprawdź to na CPU i GPU w float32. Czy settery `Parameter` zachowują tablicę `master` i współdzielenie wagi przez dwie warstwy?
   Czy `frozen` i `decay_exempt` nadal działają?
3. Zakres. Czy pozostałe 18 optymalizatorów jest bez zmian, a K-270, K-271 i K-288 opisują pozostałą część?
   Czy zmiana zachowania `AdamW` jest w STATUS.md (D-063)?
4. Opisy commitów. Czy wyprowadzenie kolejności zaniku i kroku jest poprawne?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F2.6 — DataLoader i MNIST (T)

**Agent · effort:** Codex · medium

```text
Zadanie F2.6 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: lunarlearn/data/dataloader/ (dataloader.py, datasets.py, utils.py, domyślny collate) oraz `load_mnist` i jego pomocniki
w lunarlearn/data/datasets/ → tests/data/dataloader/test_dataloader.py, tests/data/datasets/test_mnist.py.
Splity, pozostałe collate i inne zbiory należą do F6. Przeczytaj w docs/STATUS.md D-028, D-052, K-223 i K-274–K-278.
Wyrocznia: właściwości i dane przygotowane ręcznie, dla partii także torch.utils.data.DataLoader(shuffle=False).

DataLoader:
1. Każda próbka trafia do dokładnie jednej partii, X i y pozostają sparowane, ostatnia partia jest krótsza, `len()` zgadza się
   z liczbą partii. `shuffle=True` z `set_seed` daje tę samą kolejność po powtórzeniu seeda i inną w następnej epoce.
2. Typy (K-274): etykiety int64 pozostają int64, obrazy float32 pozostają float32. Partia działa wprost w `CrossEntropy`.
3. `drop_last=True` pomija niepełną partię i zmienia `len()`. `batch_size=0` i ujemne → czytelny ValueError (K-277).
4. `normalize=True`: wynik równy (x − mean) / std policzonemu w NumPy, dla danych NCHW i tabelarycznych (N, D), ze statystyk podanych,
   policzonych z datasetu i z `stats_from`. Etykiety bez zmian. Zgodność `channel_dim` partii i próbki (K-277).
5. `to_tensor=False`, własny `collate_fn`, próbki jako słownik, dataset iterowalny bez długości.
6. Marker `gpu` (K-223): po `use_gpu()` z `normalize=True` oraz osobno z `to_tensor=False` partie są tablicami CuPy o wartościach
   i typach jak na CPU. To samo dla domyślnych ustawień, gdzie wynik to Tensor na GPU.
7. K-278 to wydajność. Test: w jednej epoce na GPU indeksy są przenoszone na CPU raz, a nie osobno dla każdej próbki
   (np. dataset, który sprawdza, że dostaje `int`, i licznik transferów przez monkeypatch). Nie testuj czasu.

MNIST, bez sieci, na małych plikach IDX utworzonych w `tmp_path`:
8. Parser obrazów i etykiet, zły nagłówek, kształt (N, 1, 28, 28), zakres [0, 1] po `normalize`, etykiety int64.
9. `as_dataset=True` i `shuffle=True` z `random_state`, także na GPU (K-276). `subset` train, test i all.
10. Pobieranie (K-275): podmień funkcję sieciową. Ścieżka bez pliku w cache pobiera go, sprawdza MD5 i odrzuca zły plik, a druga próba
    korzysta z cache. Osobny test `network` pobiera prawdziwy zbiór do katalogu tymczasowego i sprawdza 60 000 i 10 000 próbek.
K-275 i K-276 dotyczą też innych zbiorów (wspólne pomocniki). Dla pozostałych zbiorów testów tu nie pisz (F6).
Kontrola czułości, co najmniej: rozparowane X i y, zgubiona ostatnia partia, etykiety rzutowane na float.
```

#### F2.6N — naprawa DataLoader i MNIST

**Agent · effort:** Codex · high

```text
Zadanie F2.6N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-223, K-274, K-275, K-276, K-277, K-278 i wszystkie xfaile dodane w F2.6.
Zakres zmian: lunarlearn/data/dataloader/ (dataloader.py, utils.py, w razie potrzeby datasets.py), lunarlearn/data/datasets/utils.py
i `load_mnist` z miejscami, które mają ten sam błąd, w data/datasets/datasets.py.
- K-223: sprawdzona poprawka: `if backend.is_array(batch): out = backend.to_device(batch, backend.get_device())`.
- K-274: `_to_tensor_tree` przekazuje typ tablicy do `Tensor`. Zmiana typu obrazów na `backend.DTYPE` nie należy do loadera.
- K-275: w data/datasets/utils.py są dwie definicje `_download` i dwie `_download_from_mirrors`, a aktywna jest druga.
  Zostaw jedną wersję obsługującą `expected_md5` i `timeout`, z pobieraniem do pliku tymczasowego i podmianą po sprawdzeniu sumy.
  Wcześniej sprawdź wszystkie wywołania obu wersji.
- K-276: `ArrayDataset` nie przyjmuje `dtype`. Popraw wywołania w 19 loaderach (ta sama zmiana) zamiast dodawać ignorowany argument.
  `_maybe_shuffle` działa na tablicach NumPy, więc permutacja też ma być z NumPy, niezależnie od backendu.
- K-277: `drop_last=False` jako nowy argument na końcu podpisu. Statystyki `compute_channel_mean_std` licz po osi odpowiadającej
  `channel_dim` partii.
- K-278: przenieś permutację na hosta raz na epokę. Kolejność przy danym seedzie na GPU ma zostać taka sama.
W STATUS.md podaj czas jednej epoki 60 tys. próbek (bs 128) przed zmianą i po niej, na CPU i GPU. Sonda: 0,2 s na CPU i ok. 5 s na GPU.
Na końcu `pytest`, `pytest -m gpu` i jednorazowo test `network` dla MNIST. Jeśli nie ma sieci, napisz to w raporcie.
```

##### F2.6N-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F2.6 (testy) i F2.6N (naprawa DataLoader i MNIST) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (D-028, D-052, K-223, K-274–K-278) i prompty F2.6 i F2.6N w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F2.6:"` i `git log --oneline --grep="^F2.6N:"`.

Sprawdź:
1. Testy. Czy wykrywają rozparowanie X i y oraz zmianę typu etykiet? Czy testy `gpu` sprawdzają tablice CuPy, a nie tylko brak wyjątku?
   Czy testy pobierania naprawdę nie używają sieci? Czy diff testów w F2.6N to wyłącznie usunięte markery xfail?
2. Naprawy. Przejdź z `DataLoader` epokę na CPU i GPU dla danych z `load_mnist`, jeśli są w cache, inaczej dla losowych.
   Sprawdź `normalize=True` z `channel_dim` innym niż domyślne i `drop_last` z datasetem iterowalnym.
   Czy przerwane pobieranie nie zostawia uszkodzonego pliku w cache?
3. Zakres. Czy zmiany w pozostałych loaderach ograniczają się do K-275 i K-276? Czy podpis `DataLoader` jest zgodny wstecz?
4. Opisy commitów. Czy wyjaśniają, dlaczego `int(i)` na tablicy CuPy jest kosztowne?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F2.6a — komponenty treningu (T)

**Agent · effort:** Codex · high

```text
Zadanie F2.6a (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: GradientProcessor, SchedulerManager bez schedulerów i `accuracy` w lunarlearn/train/, History i bar w lunarlearn/utils/
→ testy w odpowiadających katalogach tests/train/ i tests/utils/.
Te części są wydzielone z F2.7, żeby test pętli `Trainer` nie zatrzymywał się na ich błędach. Samego `Trainer` tu nie testuj.
Przeczytaj w docs/STATUS.md D-064, K-245, K-258, K-279, K-280, K-281, K-289 i K-290.

GradientProcessor — kontrakt D-064:
- `accumulate()` zapisuje jeden wykonany `backward`, a `accum_step` podaje ich liczbę od ostatniego kroku;
- `step_ready()` tylko odczytuje stan: True, gdy zebrano `accumulation_steps` partii;
- `process(model)` wywołuje się raz na krok, po odskalowaniu. Kolejność: dzielenie gradientów przez `accum_step`, kontrola NaN/inf,
  centralizacja, `clip_norm`, `clip_norm_per_layer`, `clip_value`, szum, statystyki. Na końcu `accum_step` wraca do 0, także gdy krok
  odrzucono. Zwraca True, jeśli można wykonać krok.
1. Akumulacja k = 1, 2, 3 oraz niepełna grupa: suma gradientów podzielona przez faktyczną liczbę partii. Wyrocznia: PyTorch ze stratą / k.
   Dziś dla k = 2 i 3 `step_ready()` po `process()` nigdy nie jest prawdą, więc nie ma żadnego kroku (K-280).
2. `clip_norm`, `clip_value` jak `torch.nn.utils.clip_grad_norm_` i `clip_grad_value_`. `clip_norm_per_layer` liczy normę osobno dla każdego
   parametru, jak `clip_grad_norm_([p])`. Centralizacja według wzoru z publikacji (Yong i in. 2020). Użyj kilku parametrów i clippingu,
   który działa, oraz takiego, który nie zmienia gradientu.
3. NaN i inf: "skip" → False, gradienty bez zmian. "zero" → złe elementy są zerem, a pozostałe są poprawnie przycięte (K-289: dziś
   inf przed clippingiem zeruje cały gradient). "warn" → True. Nieznana polityka → ValueError.
4. Wartości None w opcjach oznaczają ustawienia domyślne (K-258). Szum: przy stałym seedzie odchylenie `base * decay**t`, gdzie t to numer
   kroku optymalizatora, a nie partii. Bez szumu gradient się nie zmienia.
5. Gradienty float32 na CPU i GPU (marker `gpu`), typ i urządzenie bez zmian.

Pozostałe:
6. SchedulerManager dla Sequential, własnego Module i modelu z ModuleList, gdy nikt nie ma schedulera: powstaje i `step()` nic nie robi
   (K-279). Scheduler przypięty do optymalizatora, warstwy, parametru i optymalizatora warstwy jest rejestrowany raz. Użyj atrapy.
7. `accuracy` (K-281): indeksy klas i one-hot, jako Tensor i tablica, binarne (B, 1), mapy (B, C, H, W) z etykietami (B, H, W), gdzie wynik
   musi mieścić się w [0, 1] (dziś bywa 16). Wyrocznia: sklearn.metrics.accuracy_score na spłaszczonych etykietach.
8. bar (K-290): pierwsza aktualizacja przy niezmienionym zegarze nie rzuca ZeroDivisionError (podmień `time.time`), średnie epoki są
   poprawne także bez znanej liczby partii. Nie testuj wyglądu paska.
9. History: `add` w kilku epokach, zapis i odczyt JSON i CSV z wartościami z backendu (skalar CuPy, None).
Kontrola czułości, co najmniej: dzielenie przez `accumulation_steps` zamiast faktycznej liczby, clipping przed kontrolą inf,
dzielenie `accuracy` przez liczbę próbek zamiast elementów.
```

#### F2.6aN — naprawa komponentów treningu

**Agent · effort:** Codex · high

```text
Zadanie F2.6aN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-258, K-279, K-280, K-281, K-289, K-290 i wszystkie xfaile dodane w F2.6a. Kontrakt: D-064 i prompt F2.6a.
Zakres zmian: lunarlearn/train/gradient_processor/, train/scheduler_manager/, train/utils/utils.py, utils/bar/bar.py,
utils/loggers/history.py. W train/trainer.py tylko minimalne dopasowanie do nowego API, bez naprawy K-245 (F2.7N).
- K-280: licznik partii i licznik kroków to dwie różne rzeczy. Dziś `process` zwiększa i zeruje ten sam licznik, który potem sprawdza
  `step_ready`, a szum i wypis `[GradStats]` liczą go jak kroki. `[GradStats]` wypisuj co 50 kroków optymalizatora.
- K-289: kontrola NaN/inf przed clippingiem, bo norma z inf daje współczynnik 0, a inf * 0 = NaN.
- K-279: przejdź po `model.modules()` z F2.1N. Kolekcja `layers()` nie istnieje.
- K-258: None w opcjach zastępuj wartością domyślną w jednym miejscu.
- K-281: etykiety sprowadź do tablicy na urządzeniu predykcji i dziel przez liczbę etykiet.
- K-290: licz czas zegarem `time.perf_counter()` i zabezpiecz dzielenie. Bez znanej długości dziel przez liczbę wykonanych aktualizacji.
Docstringi GradientProcessor: kolejność kroków, znaczenie każdej opcji i polityk NaN/inf oraz to, że `clip_norm_per_layer` liczy normę
każdego parametru osobno. W opisie commita wyjaśnij, dlaczego (g₁ + … + g_k)/k odpowiada jednej dużej partii.
Na końcu `pytest` i `pytest -m gpu`.
```

##### F2.6aN-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F2.6a (testy) i F2.6aN (naprawa komponentów treningu) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (D-064, K-245, K-258, K-279–K-281, K-289, K-290) i prompty F2.6a i F2.6aN w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F2.6a:"` i `git log --oneline --grep="^F2.6aN:"`.

Sprawdź:
1. Testy. Czy akumulację i clipping porównano z PyTorchem, także dla niepełnej grupy? Na kopii poza repo wprowadź zmiany z kontroli
   czułości w prompcie F2.6a. Testy muszą padać. Czy diff testów w F2.6aN to wyłącznie usunięte markery xfail?
2. Naprawy. Połącz wszystkie opcje naraz (akumulacja 3, centralizacja, trzy rodzaje clippingu) i porównaj wynik z tym samym ciągiem
   operacji w PyTorchu. Sprawdź "zero" i "skip" z NaN, inf i −inf w różnych parametrach. Czy po odrzuconym kroku licznik wraca do 0?
   Czy SchedulerManager nie rejestruje dwa razy schedulera wspólnej warstwy?
3. Zakres. Czy zmiana w Trainer ogranicza się do nowego API, a K-245 pozostał otwarty? Czy D-064 opisuje zmianę API?
4. Opisy commitów. Czy wyjaśnienie akumulacji i przypadku inf * 0 jest poprawne?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F2.7 — Trainer (T)

**Agent · effort:** Codex · xhigh

```text
Zadanie F2.7 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: lunarlearn/train/trainer.py → tests/train/test_trainer.py oraz kontrakt `Parameter.to_compute()` (K-252, D-062).
Przeczytaj w docs/STATUS.md D-057, D-058, D-062, D-064, K-245, K-252, K-257, K-282, K-283, K-284, K-285 i Z-048, Z-051.
Poza zakresem (F4): callbacki (K-286), metryki, regularyzator, deep supervision, normalizacja, zapis stanu.
Wyrocznia: ta sama pętla napisana w PyTorchu z tymi samymi wagami i partiami (`shuffle=False`), dla AMP torch.amp.GradScaler("cpu").

K-257 przerywa dziś każde `train()` na końcu pierwszej epoki. Dlatego najpierw sprawdź testy na kopii pakietu poza repo z tymczasowymi
poprawkami K-257 i pozostałych K, a potem oznacz każdy test tym K, który naprawdę go blokuje (przy kilku wpisz wszystkie w `reason`).

1. Wagi po 2 epokach jak w PyTorchu (CPU, float64): SGD i Adam, akumulacja 1, 2 i 3 przy 7 partiach. Niepełna grupa na końcu epoki też daje
   krok, podzielony przez faktyczną liczbę partii. Osobno z `clip_norm` i `clip_value` ustawionymi w `gradient_options`.
2. Kolejność kroku przy AMP (marker `gpu`, K-245, Z-048): po ostatnim `backward` grupy `unscale_grads`, potem `process`, krok
   i `update_scale()` raz. Przy S = 16, gradiencie 3 i `clip_norm=2` optymalizator dostaje 2, a nie 2/16.
   Porównaj wagi i ciąg skali z pętlą GradScaler, także z akumulacją i `growth_interval` mniejszym niż liczba kroków.
3. Inf i NaN przy AMP (marker `gpu`): krok pominięty, skala obniżona, `update_scale()` wykonane, gradienty wyzerowane. Po `train()`, którego
   ostatni krok odrzucono, `scale_loss` przy wyłączonym AMP zwraca stratę bez zmian. Test ma padać po usunięciu `update_scale()`
   z Trainer, także na ścieżce odrzucenia (Z-051).
4. NaN bez AMP (K-282): 15 partii, w 3 z nich NaN w danych → 12 kroków i te same wagi, co w pętli pomijającej te partie.
   NaN w jednej partii grupy akumulacji odrzuca całą grupę, a następna liczy się od zera.
5. `train_amp=False` przy włączonym `MIXED_PRECISION` (marker `gpu`, K-252): wagi liczą się w float32, a gradient rzędu 1e-8 dochodzi
   do wag. Dla `to_compute()` według D-062: float16 tylko wewnątrz aktywnego `autocast()`.
6. `evaluate()`: strata i accuracy ważone liczbą próbek, równe wartości na całym zbiorze (20 próbek, partie po 8, K-285). Przywraca tryb
   modelu sprzed wywołania (K-283), także po wyjątku. Nie zmienia wag i nie zostawia grafu. Dropout działa w drugiej epoce
   z walidacją tak samo jak w pierwszej.
7. Model: Sequential i własny Module z `forward(self, x)` bez dodatkowych argumentów (K-284).
8. Historia: po każdej epoce epoch, loss, acc, val_loss, val_acc, lr, time i scale. `epochs` to łączna liczba epok, więc `train(epochs=2)`
   po `train(epochs=1)` wykonuje jedną, a powtórzone `train(epochs=1)` żadnej.
9. `register_hook`: cztery zdarzenia w dobrej kolejności i liczbie. Nieznane zdarzenie → ValueError.
10. Loader bez znanej długości (dataset iterowalny) trenuje i zapisuje poprawne średnie. Jeśli nie, dodaj nowe K.
11. Marker `slow`: domyślna sieć Dense(relu) → Dense przeucza jedną partię (strata < 0,05, accuracy 1,0) na CPU, a z markerem `gpu` na GPU
    z AMP i bez AMP.

Zatwierdzone zmiany istniejących testów (D-062, sprawdzone w F1.11 na pełnym zestawie: od starego zachowania zależy tylko te pięć). Utwórz parametr
i wywołaj `to_compute()` wewnątrz `amp.autocast()`. W przypadkach na CPU podmień `_AmpState.available` przez monkeypatch, żeby
test działał bez karty. Oczekiwane wartości bez zmian. Te testy mają przechodzić przed naprawą i po niej:
- tests/core/tensor/test_parameter.py: `test_amp_master_accumulates_half_gradients_in_float32`, `test_parameter_master_and_compute`,
  `test_parameter_compute_backward_populates_master_grad`;
- tests/amp/test_amp.py: `test_half_reduction_preserves_scaled_master_gradient`;
- tests/test_runtime_switch.py: `test_new_weights_and_noise_follow_runtime_precision` (tu wystarczy samo `to_compute()`).

Kontrola czułości, na kopii z poprawkami: clipping przed odskalowaniem, brak `update_scale()` po kroku i po odrzuceniu, brak zerowania
gradientów po odrzuceniu, pominięta niepełna grupa, średnia z partii bez wag, pozostawiony tryb `eval`.
```

#### F2.7N — naprawa Trainer

**Agent · effort:** Codex · xhigh

```text
Zadanie F2.7N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-245, K-252, K-257, K-282, K-283, K-284, K-285 i wszystkie xfaile dodane w F2.7. K-258 naprawiło F2.6aN. Jeśli w `Trainer`
został ślad po nim (domyślne None w `gradient_options`), usuń go. Kontrakt: D-058, D-062, D-064 i prompt F2.7.
Zakres zmian: lunarlearn/train/trainer.py i core/tensor/parameter.py (`_compute_copy`, docstring `to_compute`).
- Krok optymalizatora wydziel do jednej metody, bo wołają go pełna grupa w pętli i niepełna grupa po pętli:
  `unscale_grads` → (gradienty poprawne) `process` → krok, a na każdej ścieżce `update_scale()` i `zero_grad`.
- K-245: jeśli `unscale_grads` wykryje inf/nan, nie wołaj `process`, ale wyzeruj licznik akumulacji.
- K-252 (D-062): `_compute_copy` rzutuje tylko przy `STATE.enabled`, do `STATE.compute_dtype`. Import amp wewnątrz funkcji, jak
  w `dispatch_amp` (core/tensor/ops.py). Sonda: przy tej zmianie pada tylko pięć testów dostosowanych w F2.7.
- K-257: skala z `amp.STATE.scaler`.
- K-283: zapamiętaj tryb i przywróć go w `finally`.
- K-284: `return_activations` przekazuj tylko przy ustawionym `deep_supervision`.
- K-285: waż stratę liczbą próbek. W `train` średnia epoki zostaje średnią z partii, opisz to w docstringu.
- Callbacków nie naprawiaj (K-286, F4).
Uzupełnij docstringi `Trainer`, `train` i `evaluate` po angielsku: argumenty, łączna liczba epok, akumulacja, AMP, krótki przykład.
W opisie commita wyjaśnij, dlaczego clipping musi iść po odskalowaniu (2/16 zamiast 2) i dlaczego skala zmienia się także po odrzuconym kroku.
Na końcu `pytest`, `pytest -m gpu` i `pytest -m slow tests/train`. Trainer ma osiągnąć L3 w tabeli modułów.
```

##### F2.7N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadań F2.7 (testy) i F2.7N (naprawa Trainer) na gałęzi rework. Zmiany napisał inny agent.
Nie edytuj plików i nie commituj; możesz uruchamiać testy oraz tymczasowe skrypty poza repo.
Przeczytaj docs/STATUS.md (D-058, D-062, D-064, K-245, K-252, K-257, K-282–K-286) i prompty F2.7 i F2.7N w docs/PLAN.md (§6).
Zakres: commity z `git log --oneline --grep="^F2.7:"` i `git log --oneline --grep="^F2.7N:"`.

Sprawdź:
1. Testy. Czy wagi po treningu porównano z niezależną pętlą w PyTorchu? Czy zmiany istniejących testów ograniczają się do pięciu
   wymienionych w prompcie, bez zmiany oczekiwanych wartości? Na kopii poza repo wprowadź po kolei zmiany z kontroli czułości. Testy
   muszą padać, zwłaszcza po usunięciu `update_scale()` na ścieżce odrzucenia.
2. Naprawy. Napisz własną pętlę z GradScaler i porównaj losowe konfiguracje: akumulacja 1–4, różna liczba partii, clipping, inf w losowej
   partii, dwa kolejne `train()`. Sprawdź dropout po walidacji, wyjątek w trakcie epoki i ponowne uruchomienie po nim.
   Czy `to_compute()` poza `autocast` nie zmienia wyników w LRFinder, GAN i LogisticRegression?
3. Zakres. Czy callbacki, regularyzator i deep supervision pozostały bez zmian, a K-286 jest otwarty? Czy zmiana kontraktu
   `to_compute()` jest w STATUS.md (D-062)?
4. Opisy commitów. Czy matematyka skalowania i akumulacji jest poprawna?

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką.
Jeśli nie ma uwag — napisz to wprost.
```

#### F2.8 — przykład MLP na MNIST (M1)

**Agent · effort:** Codex · medium

```text
Zadanie F2.8 (typ S). Przeczytaj docs/STATUS.md (D-001, D-064, stan modułów) i opis F2.8 w docs/PLAN.md §4.
Nie zmieniaj kodu w lunarlearn/ ani istniejących testów. Zacznij dopiero, gdy F2.6N i F2.7N są zamknięte.

1. Napisz examples/01_mlp_mnist.py na publicznym API, jak dla nowego użytkownika biblioteki: `load_mnist`, `DataLoader`,
   `Sequential(Flatten(), Dense(256, activation="relu"), Dense(10))`, `CrossEntropy`, `Adam(1e-3)`, `Trainer`. Partia 128, stały seed, do 10 epok.
   Argumenty: `--device cpu|gpu`, `--epochs`, `--batch-size`, `--amp`. `use_gpu()` przed utworzeniem modelu. Docstring na początku pliku:
   cel, sposób uruchomienia, oczekiwany wynik. Komentarze i wypisywany tekst po angielsku (AGENTS.md §6.2).
2. Uruchom na CPU, na GPU i na GPU z `--amp`. Accuracy na zbiorze testowym ma wynieść co najmniej 97% w każdym wariancie.
   Zapisz w STATUS.md: accuracy, stratę, liczbę epok, średni czas epoki bez pierwszej i sprzęt. GPU może być wolniejsze, bo sieć jest mała.
   Napisz to wprost.
3. Dodaj test z markerami `slow` i `network`: skrypt z `--epochs 1` na CPU kończy się i osiąga co najmniej 90%. Pomiar ≥ 97% zostaje
   w STATUS.md.
4. Jeśli skrypt wymaga obejścia błędu biblioteki albo nie osiąga 97%, nie stosuj obejścia. Zapisz K, zatrzymaj się i zgłoś.
5. Przy ≥ 97% na CPU i GPU oznacz w STATUS.md M1 jako osiągnięty i ustaw następne zadanie na F2.9.
Na końcu `pytest`, `ruff check lunarlearn tests examples/01_mlp_mnist.py`, commit, raport wg AGENTS.md §7.
```

Po F2.8 można uruchomić W2 (prompt w „Dane dla strony”). F2.9 na nie nie czeka.

#### F2.9 — punkt kontrolny F2 (R)

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po fazie F2 (zadanie F2.9). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów.

Dodatkowo:
- potwierdź M1 (§3): uruchom examples/01_mlp_mnist.py na CPU i GPU i porównaj z wynikiem zapisanym w F2.8. Jeśli accuracy < 97% albo
  przykład wymaga obejścia, zaproponuj zadania domykające F2 zamiast ogłaszać M1;
- zaproponuj właścicielowi merge `rework` → `main` po M1 (§3). Sam go nie wykonuj;
- rozpisz F3 na podstawie szkicu z §4 (gr. 0–11): tabela w §4 i sekcja „Faza F3” w §6 z promptami T, N i `<ID>-C` dla każdego zadania,
  w kolejności wykonania, na końcu punkt kontrolny F3. Grupy 6, 7 i 10 podziel, jeśli jedno zadanie objęłoby więcej niż jedną rodzinę;
- przed pisaniem promptów wykonaj sondę każdej grupy F3: utwórz każdą klasę, zrób forward i backward i porównaj z PyTorchem. Wyniki szkicu
  (K-291–K-299) pochodzą z F1.11 i po F2 mogą wyglądać inaczej. Transformer w F1.11 nie był uruchamiany;
- wpisz do promptów wszystkie otwarte K, które STATUS.md §6 kieruje do F3, w tym pozostałe części K-060, K-113, K-265, K-269,
  K-270, K-271 i K-288;
- sprawdź wdrożenie D-060 (autograd tylko dla liczb rzeczywistych) w prompcie grupy 0;
- rozstrzygnij, czy po M1 potrzebny jest pomiar wydajności GPU przed F3 (czas epoki z F2.8, K-278);
- oceń regułę ruff z AGENTS.md §6 (Z-005): ile zgłoszeń B904, B905 i F401 ubyło w F2;
- oceń kontrolę czułości z §5.1: ile przeglądów C znalazło zepsute wersje, których testy nie wykryły.
Commit: "plan: checkpoint F2".
```

### Dalej

Prompty dla fazy F3 dopisze punkt kontrolny F2.9 (wpis wyżej). Jeśli doszedłeś tutaj, a sekcji „Faza F3”
nie ma — F2.9 nie został wykonany albo nie dokończył zadania.

### Dane dla strony (tor równoległy, poza kolejką)

Jeden prompt dla W1–W9. Termin i sloty podaje tabela „W — Dane dla strony” w §4. W miejsce `{n}` wstaw numer.

**Agent · effort:** Codex · medium

```text
Zadanie W{n} (typ S — dane dla strony). Przeczytaj docs/STATUS.md (D-048), tabelę „W — Dane dla strony” w docs/PLAN.md §4,
docs/website/README.md §5 i specyfikacje podstron, do których należą sloty W{n} (docs/website/pages/<slug>.md).
Nie zmieniaj kodu w lunarlearn/ ani testów.

1. Sprawdź, czy zadania z kolumny „Kiedy” są zakończone, a specyfikacja opisuje format pola `data` każdego slotu.
   Slot bez opisanego formatu pomiń i zgłoś. Nie wymyślaj formatu.
2. Skrypty napisz w examples/website/. Zapis slotu do JSON ma jedną wspólną funkcję. Jeśli już istnieje, użyj jej.
3. Skrypt korzysta z publicznego API i istniejących przykładów, ma stały seed i sam wypełnia pola `source`.
   Odmawia zapisu, gdy lunarlearn/ ma niezacommitowane zmiany, bo `source.commit` byłby nieprawdziwy.
4. Uruchom skrypty i zapisz wyniki w examples/website/data/<slot>.json. Nie wpisuj ani nie poprawiaj danych ręcznie.
   Pomiar czasu podaje sprzęt, typ danych i rozmiar.
5. Sprawdź każdy plik: poprawny JSON, status `ready`, komplet pól `source`, kształty i jednostki jak w specyfikacji.
   Porównaj dane z wartościami kontrolnymi ze specyfikacji, jeśli je podaje.
6. Błąd biblioteki zapisz jako K w STATUS.md i zostaw slot ze statusem `missing`. Nie obchodź błędu w skrypcie.
7. W docs/website/README.md §5 zaznacz w rejestrze gotowe sloty.
Na końcu: pytest, ruff check lunarlearn tests examples/website, STATUS.md (bez zmiany „Następnego zadania” w §1), raport wg AGENTS.md §7.
Commit: "W{n}: ...".
```

---

## 7. Historia zmian planu

| Data | Zmiana | Powód |
|---|---|---|
| 2026-12-09 | Utworzenie planu (F0–F9, prompty dla F0–F1). | Start przeróbki po analizie repo. |
| 2026-12-09 | Odpowiedzi na Q-1…Q-4 (D-007 zmienione, D-013–D-015) wpięte w F1.1, F1.2, F1.8, F1.9, F3, F7; zasady stylu i angielskich komentarzy (D-016, D-017) dodane do AGENTS.md §6.1–6.2 i szablonów N/F. | Decyzje właściciela. |
| 2026-12-10 | Podział ról między agentami i effort (D-018): §2 „Który agent i jaki effort”, kolumna „Agent · effort” w tabelach F0–F2, linia „Agent · effort” nad każdym szablonem i gotowym promptem. Zadania [PLAN] dzielone na etapy P (Claude Code) i E (Codex) z planem w pliku `docs/plans/<ID>.md`: nowe szablony §5.7–5.8, `docs/plans/README.md`, AGENTS.md §8, CLAUDE.md; prompty F1.1 i F1.8 rozbite na P + E. F1.3N przeniesione do Claude Code (inny model niż testy rdzenia). | Planowanie w Claude Code, kodowanie w Codexie; plan musi przechodzić między agentami bez pamięci rozmowy. |
| 2026-12-10 | Nowe zadanie F0.0 (przed F0.1): zmiana nazwy pakietu `LunarLearn` → `lunarlearn` (D-019), prompt §6.0. | Decyzja właściciela; zmiana najtańsza przed powstaniem `pyproject.toml` i testów. |
| 2026-12-10 | Sugestie zmian planu jako `Z-xxx` w STATUS.md §8 (D-020): AGENTS.md §7, §0 pkt 6, cykl pracy w §2 (kontrola STATUS po zadaniu, „jedno zadanie = jeden czat”, bez wklejania raportów), szablon R rozpatruje otwarte Z. | Sugestie z raportów ginęły razem z zamkniętym czatem; R nie czyta raportów, tylko repo. |
| 2026-12-10 | K-032 dołączone do F1.2, K-033 do F2.3 (Z-001). | Propozycja agenta z F0.0. |
| 2026-12-10 | §6 przebudowane w pełną kolejkę zadań: wpis dla każdego zadania F0–F1 w kolejności wykonania, w tym nowe prompty F0.4, F1.3N, F1.4N–F1.7N (osobne T i N), F1.10, F1.11 oraz linie zalecanych przeglądów C; nagłówki po ID zadania zamiast numerów 6.x; kolumna „Prompt” w tabelach → §6; szablon R dopisuje kolejkę następnej fazy łącznie z jej punktem kontrolnym. | F0.4 nie miał wpisu w §6 i łatwo go było pominąć, idąc po kolei po promptach. |
| 2026-12-10 | Punkt kontrolny F0 (F0.4): F1.1 rozszerzone o K-034 i K-047–K-052 (sonda importów), regułę importów w całym pakiecie, leniwe zależności opcjonalne i przyspieszenie `test_imports` (D-023, D-024); F1.2 rozszerzone o K-054 (D-022), import bez CuPy i testowy config float64; nowe zadanie F1.3a (K-003 + smoke test helperów) przed F1.3; K-003 zdjęte z F1.3N; K-055 do F1.8; K-036 i K-053 do F1.9; K-046 do szkicu F3; reguła zakresu zadania N (Z-004) w §0, §5.2 i AGENTS.md §5; reguły ruff i zależności opcjonalnych w AGENTS.md §6; `--basetemp` w AGENTS.md §4; szablon R zbiera czas `pytest` i statystyki ruff. | Wnioski z pilotażu T→N, otwarte Z-002–Z-004, sonda importów pokazała kolejne warstwy blokad za K-001/K-002. |
| 2026-12-11 | F8: nowe zadanie [PLAN] „własne kernele CUDA dla wybranych operacji” (D-026), po F1.8 i benchmarku z F4. K-064 (`log_sigmoid`) dopisane do promptu F1.7. | Decyzja właściciela; błąd znaleziony przy sprawdzaniu op-ów pod kernele. |
| 2026-12-11 | Po przeglądzie F1.2: do F1.3a dopisany test `checkpoint` bez obejścia K-003 (Z-007); K-068 do F1.3 i F1.3N, K-066 i K-067 (seed CuPy, D-028) oraz rozszerzenie strażnika K-004 do F1.8 (Z-008). | Decyzja właściciela. |
| 2026-12-11 | Linie „↳ Przegląd C” w §6 zastąpione gotowymi promptami `<ID>-C` pod konkretne zadanie; punkty kontrolne R dopisują takie prompty dla kolejnych faz. | Polecenie właściciela: prompt do wklejenia zamiast odesłania do szablonu. |
| 2026-12-11 | Po przeglądzie F1.3a: K-070 naprawione od razu (D-030, Z-009); K-069, K-071 i K-073 do F1.3 i F1.3N, K-072 do F1.4 i F1.4N; w F1.3 nowe przypadki wielokrotnego użycia tensora. | Polecenie właściciela: wprowadzić uwagi z przeglądu. K-070 zatrzymałby F1.3 na regule „> 30% porażek z jednej przyczyny”. |
| 2026-12-11 | Maski z porównań typu bool (D-031) wpięte w F1.3 i F1.3N razem z K-074 (`~x`). | Odpowiedź właściciela na Q-7. |
| 2026-12-11 | Po F1.3N: testy op-ów od F1.4 także na GPU (Z-011, prompt F1.4); nowe zadanie F1.7a — wspólna mechanika autogradu w `ops.py` (K-084, K-093) po F1.7N, przed F1.8 (Z-012). | Decyzja właściciela. K-086 widać tylko na GPU; ta sama poprawka w ponad 50 op-ach naraz zamiast w czterech zadaniach N. |
| 2026-12-12 | Nowe zadania F1.6a (T) i F1.6aN (N) przed F1.7: luki w testach grupy C oraz K-163–K-167, z promptami i przeglądem F1.6aN-C (Z-022, Z-023, Z-024). | Decyzja właściciela po przeglądzie F1.6N-C. Testy okien 1D i 3D nie wykrywały złej kolejności próbek. |
| 2026-12-12 | Nowe zadania F1.6b (T) i F1.6bN (N) przed F1.7: walidacja okien, `groups` oraz typy w `trace` i `solve` (K-168–K-172), z promptami i przeglądem F1.6bN-C (Z-025). | Decyzja właściciela po przeglądzie F1.6aN-C. `solve` dla wejść całkowitych rzuca `TypeError` (Q-10 → D-041). |
| 2026-12-12 | Nowe zadania F1.7b (T) i F1.7bN (N) po F1.7a-C, przed F1.8: krańce `sigmoid` i zakres etykiet w `nll_loss` (K-185, K-192), z promptami i przeglądem F1.7bN-C (Z-026). K-193 (hooki przy rzutowaniu przez AMP) dopisane do F1.10 i F1.10-C (Z-027). | Polecenie właściciela. Obie naprawy zmieniają `ops.py`, więc czekają na przegląd F1.7a i wyprzedzają mechaniczną zamianę w F1.8. K-193 leży w dyspozytorze AMP, którego testy powstają dopiero w F1.10. |
| 2026-12-12 | Nowe zadania F1.7c (T) i F1.7cN (N) po F1.7bN, przed F1.8: ścieżki awaryjne operacji kolumnowych (K-159, K-160), z promptami i przeglądem F1.7cN-C (Z-021). | Polecenie właściciela. Przy braku pamięci GPU operacje konwolucji po cichu mieszają próbki. F1.8 przerabia ten sam plik, więc testy tej ścieżki powinny powstać wcześniej. |
| 2026-12-12 | K-194 (ścieżka awaryjna przy braku pamięci) dopisane do F1.8, F1.8-P i F1.8-C (Z-028). | Polecenie właściciela. F1.8 i tak zmienia dostęp do backendu w `core/tensor/utils.py`, a testy tej ścieżki powstaną wcześniej w F1.7c. |
| 2026-12-12 | K-196 (`Parameter` w `triplet`, `bbox_iou` i `iou_loss`), K-197 (docstring `dropout`) i porządek po F1.7a dopisane do F1.7b, F1.7bN i F1.7bN-C (Z-029). | Decyzja właściciela po przeglądzie F1.7a-C. Drobne poprawki w plikach, które te zadania i tak zmieniają. |
| 2026-12-12 | Nowe zadania F1.7d (T) i F1.7dN (N) po F1.7cN, przed F1.8: szczyt pamięci w forwardzie `checkpoint` (K-195), z promptami i przeglądem F1.7dN-C (Z-030). | Decyzja właściciela. `checkpoint` nie oszczędza dziś pamięci wewnątrz segmentu. Naprawa zmienia te same pliki rdzenia co F1.8, więc łatwiej zrobić ją przed mechaniczną zamianą. |
| 2026-12-12 | Nowe zadania F1.7e (T) i F1.7eN (N) po F1.7dN, przed F1.8: powtórzone zapisy w `scatter`, `logsumexp`, `concatenate(axis=None)` i granice `clip` (K-137, K-138, K-142; Z-014, Z-017), z promptami i przeglądem F1.7eN-C. F1.8 uzgodnione z obecnym kodem (Z-006, Z-020): usunięte naprawione K-055, dodane K-062, K-063, K-094 i K-200, pozostałe formy kopiowania stanu backendu, wykonalny wariant testu `Dense` i zasady dla modułów zamrożonych oraz usuwanych w F1.9. Z-015 i K bez zadania dopisane do F1.11. | Polecenie właściciela: przyjąć zaległe propozycje i uzgodnić plan przed F1.8. |
| 2026-12-12 | Nowy tor W (W1–W9): eksport danych dla strony, z tabelą w §4 i wspólnym promptem w §6. F9 nie zawiera już budowy strony, tylko W9, ostatnie dane i publikację (D-048, Z-031). K-204 dopisane do F2.5 i promptu F1.11, K-203 do F3 gr. 1, K-205 do F3 gr. 10, a pod tabelą F2 wyrocznia dla `SGDMomentum` (Z-032). | Decyzja właściciela. Strona powstaje równolegle i czeka tylko na dane, a plan nie miał zadań, które je eksportują. |
| 2026-12-13 | K-220 i K-221 dopisane do promptu F1.11 jako K bez zadania, K-222 (`AdaFactor`) do F3 gr. 6 (Z-039). | Decyzja właściciela po przeglądzie F1.8-C sesji 3. K-220 i K-221 to rzadkie przypadki, a K-222 dotyczy optymalizatora spoza F2. Żaden nie blokuje F1.8. |
| 2026-12-13 | F1.9: usuwanie wyłączeń strażnika i `train.scripts` z `test_imports` razem z plikami, `tests/tokenizer/__init__.py` (Z-040, Z-041) i nowy pkt 8, czyli pośrednie odczyty backendu w strażniku (Z-043). K-223 do F2.6 i promptu F1.11, K-226 do F3 gr. 7, K-224 do F5, K-225 i K-227–K-229 do F6 (Z-042). | Decyzja właściciela po końcowym przeglądzie F1.8-C. Bez Z-040 i Z-041 testy przestałyby przechodzić w trakcie F1.9. F1.9 i tak zmienia strażnika. |
| 2026-12-13 | K-201 i K-202 z testami inicjalizacji na GPU i dla obu orientacji macierzy dopisane do F2.2 (Z-034). Prompt F1.11 wymienia otwarte K przypisane w STATUS.md do F2.2, F2.3 i F2.5. | Decyzja właściciela: przyjąć pozostałe otwarte propozycje przed F1.9. Zadanie N naprawia tylko K wpisane do planu (AGENTS.md §5 pkt 9), a K-060, K-095, K-096 i K-199 były tylko w STATUS.md. |
| 2026-12-13 | F1.9, pkt 1: mapa starego silnika przyjęta, bez następców dla `check_for_fusion`, `fuse` i `safe_batch_size` (D-056, Z-044). K-230 do F2.4 i promptu F1.11 (Z-045). | Decyzja właściciela w odpowiedzi na Q-11. Warunek z pkt 1 zatrzymywał zadanie na funkcjach, które nowa architektura zastępuje innym podejściem. |
| 2026-12-13 | K-231 (`Focal`) dopisane do F3 gr. 5 (Z-046). | Decyzja właściciela. Błąd dotyczy straty spoza F2 i nie blokuje F1.9. |
| 2026-12-13 | K-232 (`Transformer` i `DecoderBlock`) dopisane do F3 gr. 10, K-233 (`ResNet`) do F7 (Z-047). K-234 dopisane do promptu F1.11 jako K bez zadania. | Decyzja właściciela przed F1.10. Oba modele nie dają się utworzyć, więc naprawa musi wyprzedzić testy ich treningu. Żaden z tych błędów nie blokuje F1.10. |
| 2026-12-13 | Nowe zadania F1.10a (T) i F1.10aN (N) z przeglądem F1.10aN-C przed F1.11 (Z-049), na K-246–K-251. K-252 i K-253 dopisane do promptu F1.11. | Polecenie właściciela po F1.10-C. Skalowanie daje błędny gradient przy dwóch modelach, clippingu przez podmianę tablicy i `autocast(enabled=False)`, a przy skali 65536 gubi kroki. Zmianę zachowania API właściciel przyjął w odpowiedzi na Q-12 (D-058). |
| 2026-12-13 | Nowe zadanie F1.10b (T+N) przed F1.11: testy ochronne stanu AMP i docstringi K-259 (Z-051). K-245, K-257 i K-258 do F2.7 i promptu F1.11 (Z-048). K-254 do F3 gr. 7, K-255 i K-256 do F7 (Z-050), aktualizacja skali w `LogisticRegression` do F5. Do szkicu F3 dopisane też K-061, K-097, K-098, K-161 i K-169, które STATUS.md kierował do F3 bez wpisu w planie. K-113 (pochodna ReLU w zerze) przeniesione z F3 do F2.2 i F2.3, bo tam testowane są te klasy. Pozostała decyzja z K-030 dopisana do F6. | Polecenie właściciela po F1.10aN-C. Pięć zepsutych wersji `amp/` przechodziło wszystkie testy, a zadanie N naprawia tylko K wpisane do planu (AGENTS.md §5 pkt 9). |
| 2026-12-13 | Punkt kontrolny F1 (F1.11): M0 osiągnięty. F2 rozpisana na osobne T i N z promptami i przeglądami, z nowym F2.6a (komponenty treningu wydzielone z F2.7). Szkic F3 z wynikami sondy i nową grupą 0 (K-099, K-106, K-109, K-220, K-221, K-253). K-252 do F2.7, K-258 z F2.7 do F2.6a, K-023, K-234, K-272 i K-286 do F4, K-059 do F6. Szablon T: kontrola czułości i wyjątek od reguły 30% dla znanych K. Szablon R: sonda następnej fazy przed pisaniem promptów. Z-005: bez osobnego zadania na ruff, reguła w AGENTS.md §6. Z-015 odrzucona. | Sonda uruchomiła każdy moduł F2 i większość F3. Znalazła 40 nowych błędów (K-260–K-299), z czego 29 w ścieżce do M1. Przeglądy C w F1 cztery razy znalazły testy, które przechodziły na zepsutym kodzie. |
