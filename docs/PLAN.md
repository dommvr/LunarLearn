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
| F2.1a | T | Luki z przeglądu F2.1N-C (Z-053): niezależność stanu, tryb po `summary`, zliczanie, krotki; nowe K | `torch.nn` i kontrakt D-061 | testy + xfail K-303, K-306–K-309; osiem uszkodzeń z przeglądu daje porażkę | Codex · medium |
| F2.1aN | N | Naprawa K-303, K-306–K-309 | jw. | zielone na CPU i GPU | Codex · medium |
| F2.2 | T | `nn/activations/`, `nn/initializations/`: wartości, gradienty, krańce, rozkłady, układ wag (D-061), jądra konwolucji także `gpu` | torch, wzory He/Xavier/LeCun/Orthogonal | testy + xfail K-096, K-113, K-201, K-202, K-265–K-267 | Codex · high |
| F2.2N | N | Naprawa K-096, K-113 (aktywacje), K-201, K-202, K-265, K-266, K-267 | jw. | zielone na CPU i GPU; L4 | Codex · high |
| F2.2a | T | Luki z przeglądu F2.2N-C (Z-055): `uniform` w `initialize_weights`, losowość `Orthogonal`, domyślny bias; nowe K | torch, wzory i kontrakt D-045 | testy + xfail K-314–K-316; cztery uszkodzenia z przeglądu dają porażkę | Codex · medium |
| F2.2aN | N | Naprawa K-314–K-316 | jw. | zielone na CPU i GPU | Codex · medium |
| F2.3 | T | `Dense`, `Dropout`, `Flatten`, `Activation`, `ReLU`, `Identity` | `torch.nn.Linear` z przekopiowanymi wagami, fwd+bwd | testy + xfail K-060, K-113, K-199, K-268, K-269 | Codex · high |
| F2.3N | N | Naprawa K-033 (docstring), K-060 (`Dense`), K-113 (`ReLU`), K-199, K-268, K-269 | jw. | zielone na CPU i GPU; L4 | Codex · high |
| F2.3a | T | Luki z przeglądu F2.3N-C (Z-057): fan_in i `weight_norm` przy `transpose_weight`, `auto`, kształty, domyślna `Dense` i `Dropout` w `autocast`; nowe K | torch, wzory i kontrakt D-061 | testy + xfail K-325–K-327; pięć uszkodzeń z przeglądu daje porażkę | Codex · medium |
| F2.3aN | N | Naprawa K-325–K-327 | jw. | zielone na CPU i GPU | Codex · medium |
| F2.4 | T | Klasy strat: CrossEntropy (D-044), MSE, BCE, BCE z logitów | `torch.nn.functional` | testy + xfail K-287 | Codex · medium |
| F2.4N | N | Naprawa K-230 (docstring), K-287 | jw. | zielone; L2 | Codex · medium |
| F2.5 | T | `BaseOptimizer`, `SGD`, `SGDMomentum`, `Adam`, `AdamW`: kroki, zanik wag (D-063), `lr_scale`, `zero_grad` | `torch.optim`, 5 kroków; `SGDMomentum` — uwaga pod tabelą | testy + xfail K-095, K-204, K-270, K-271, K-273, K-288 | Codex · high |
| F2.5N | N | Naprawa K-095, K-204, K-270, K-271, K-273, K-288 (w czterech optymalizatorach z zakresu) | jw. | zielone na CPU i GPU; L4 | Codex · high |
| F2.5a | T | Luki z przeglądu F2.5N-C (Z-058): zanik ze zmienionym krokiem, domyślny zanik `AdamW`, zanik na GPU, ustawienia warstwy przy delegowaniu kroku; nowe K | `torch.optim`, 5 kroków | testy + xfail K-332; dwa uszkodzenia z przeglądu dają porażkę | Codex · medium |
| F2.5aN | N | Naprawa K-332 (w czterech optymalizatorach podstawowych) i K-334 | jw. | zielone na CPU i GPU | Codex · medium |
| F2.6 | T | `DataLoader` (także `gpu`: `normalize=True` i `to_tensor=False`), `load_mnist` | właściwości; `network` dla pobierania | testy + xfail K-223, K-274–K-278 | Codex · medium |
| F2.6N | N | Naprawa K-223, K-274–K-278; `drop_last` | jw. | zielone na CPU i GPU; L2 | Codex · high |
| F2.6a | T | Części pętli treningowej: `GradientProcessor` (D-064), `SchedulerManager` bez schedulerów, `accuracy`, `History`, `bar` | pętla w PyTorchu, `clip_grad_*`, scikit-learn | testy + xfail K-258, K-279–K-281, K-289, K-290 | Codex · high |
| F2.6aN | N | Naprawa K-258, K-279, K-280, K-281, K-289, K-290 | jw. | zielone; L2 | Codex · high |
| F2.6b | T+N | Luki z przeglądu F2.6aN-C (Z-060): gradienty po „skip”, `[GradStats]`, gradient 0-d, opcje zmienione po utworzeniu procesora, kształt etykiet w `accuracy`; potem naprawa K-341–K-345 | ręcznie policzone wartości i kontrakt D-064 | zielone na CPU i GPU; dwa uszkodzenia z przeglądu dają porażkę | Codex · medium |
| F2.7 | T | `Trainer`: `train`, `evaluate`, akumulacja, AMP (uwaga pod tabelą), historia; kontrakt `to_compute()` (D-062) | ta sama pętla w PyTorchu, `torch.amp.GradScaler`; przeuczenie partii (`slow`) | testy + xfail K-245, K-252, K-257, K-282–K-285 | Codex · xhigh |
| F2.7N | N | Naprawa K-245, K-252, K-257, K-282–K-285 | jw. | zielone na CPU i GPU; Trainer = L3 | Codex · xhigh |
| F2.8 | S | `examples/01_mlp_mnist.py` — trening na CPU i po `use_gpu()`; czasy do STATUS.md | accuracy na zbiorze testowym | ≥ 97% na CPU i GPU → **M1** | Codex · medium |
| F2.8a | T+N | Luki z przeglądu F2.7N-C (Z-061): strata w historii przy AMP, tryb każdego modułu, schedulery, przerwana epoka, pusta epoka; potem naprawa K-347–K-349 i K-353 | ręcznie policzone wartości i kontrakt D-064 | zielone na CPU i GPU; uszkodzenia z promptu dają porażkę | Codex · medium |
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
   `ops.slice` z tablicą hosta i indeksem na GPU (K-221); `visualize` w konsoli cp1250 (K-099); potęga o stałym całkowitym wykładniku
   i ujemnej podstawie bez zbędnego `log(x)` w backwardzie, sprawdzana z `np.errstate(invalid="raise")`, także przez `gelu` (K-313,
   Z-054); gradient `relu`, `max` i `min` dla nieskończonego gradientu wyniku równy 0 poza aktywnymi pozycjami, zamiast inf · 0 = NaN
   (K-350, Z-062). Wyrocznia: PyTorch. Effort: xhigh dla K-106 i K-253, reszta medium, więc warto podzielić na dwie pary.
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
   (`ClassEncoding`), K-304 (`ClassEncoding` gubi stan wczytany przed pierwszym forwardem). `PatchEmbedding` blokuje K-268, który naprawia F2.3N. Sonda: positional encoding, DropPath, LambdaLayer
   i CheckpointBlock działają.
4. **Rekurencyjne:** RNN/LSTM/GRU (komórki i wrappery) vs torch — **uwaga na kolejność bramek przy kopiowaniu wag**; ConvLSTM po gr. 1.
   K-061 (wrappery nie powstają), K-296 (komórka użyta samodzielnie nie inicjalizuje wag), K-265 (układ wag `(n_in, hs)`; od F2.2N
   odchylenie He i LeCun jest tu złe, więc test porównuje je ze wzorem dla `n_in` różnego od `hs`).
   K-351: `RecurrentDropout` tworzy maskę w float16 tylko w aktywnym `autocast` (D-062).
5. **Pozostałe straty:** Focal, Huber, KL, Dice, Triplet (YOLOLoss → F7). K-231: `Focal` nie daje się utworzyć, a jej docstring nie
   zgadza się z `ops.focal`. Ten sam błąd konstruktora ma `GANLoss`, więc naprawić oba.
6. **Pozostałe 19 optymalizatorów** — wiersze w tabeli testów z F2.5; torch gdzie istnieje odpowiednik, inaczej wzór z publikacji.
   Wspólne błędy: K-271 (zanik po kroku, 18 plików), K-288 (wspólny licznik kroków, 15 plików), K-332 (delegowanie kroku gubi warstwę,
   19 plików; wzór poprawki i testy z F2.5a i F2.5aN).
   K-270: `Adan`, `QHAdamW`, `Ranger21` i `RMSProp` mają własny zanik w `step`, który pomija wyłącznik, `decay_exempt` i ustawienia
   parametru i warstwy. Samo `enable_weight_decay = True` jak w `AdamW` zastosowałoby zanik dwa razy. Usunąć własny zanik, włączyć
   flagę w konstruktorze i wołać `_apply_weight_decay` przed krokiem. Test z zerowym gradientem: jeden krok daje θ(1 − lr·wd), a po
   wyłączeniu flagi waga się nie zmienia. `RAdamW` nie stosuje zaniku, bo `step` jest urwany (K-297).
   Osobne: K-222 (`AdaFactor`), K-297 (`RAdamW` urwany w połowie `step`), K-333 (`Ranger` i `Ranger21` nie zapisują wolnych wag;
   test co najmniej 2k kroków, z porównaniem wag po każdej synchronizacji). Sonda: pozostałe wykonują krok, wzory niesprawdzone.
   Do podziału na dwa zadania: pochodne Adama i reszta.
7. **22 schedulery + LR finder** (sekwencja LR vs `torch.optim.lr_scheduler` lub wzór). K-226: `WarmRestartsCosineAnnealing` nie daje się
   utworzyć. K-254: przerwany `LRFinder` zostawia włączone skalowanie AMP. Test z markerem `gpu`: po przerwaniu na inf `scale_loss` przy
   wyłączonym AMP nie zmienia straty. Drugi test ma padać po usunięciu `update_scale()` (Z-050, Z-051).
   K-352: `LRFinder.find()` kończy się `AttributeError` i nie przywraca optymalizatora. Test: po `find()` wagi i krok są takie jak przed.
8. **Regularyzatory** (bez zamrożonych) + `nn/normalization/` (SpectralNorm, WeightNorm; K-097 razem z kopiowaniem gradientu przy wczytywaniu
   stanu, wymaga decyzji co do K-015) + dokończenie
   warstwy-wrappera `nn/layers/spectralnorm.py` (typ F, D-007): `SpectralNorm(layer)` korzysta z `nn/normalization/spectralnorm.py`,
   wywołuje opakowaną warstwę raz; wyrocznia: `torch.nn.utils.spectral_norm`. K-298: `L2`, `ElasticNet` i `MaxNorm` liczą
   `param ** 2` na `Parameter`, który nie ma operatorów.
9. **ResBlocki, Inception, DeepSupervision** — kształty, przepływ gradientu, przeuczenie partii. Po gr. 1 i 2.
   K-304: `shortcut` powstaje w forwardzie, więc stan wczytany do leniwego bloku przepada. Test dla każdego bloku z `shortcut`.
   K-351: `PreActResBlock`, `ResNeXtBlock` i `SEResBlock` rzutują wynik według samej flagi. Test: bez `autocast` wynik zachowuje float32 (D-062).
10. **Transformer:** kernele attention vs `torch.nn.functional.scaled_dot_product_attention`, MHA vs `torch.nn.MultiheadAttention`, maski,
    rotary, bloki encoder/decoder, ViT, Swin (K-035). W N także K-205 (forward causal attention rzuca `TypeError`), K-232 (`Transformer`
    podaje `DecoderBlock` nieistniejący argument `cross_attn`, więc GPT-2 nie daje się utworzyć) i K-269 (wspólna waga z embeddingiem).
    Test K-269 sprawdza też, że projekcja ze wspólną wagą ma bias `(1, vocab)` i dostaje on gradient. Dziś `Dense` z wagą wstawioną ręcznie
    nie tworzy biasu, mimo `bias=True`.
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
oraz niezgodne kształty w `load_state_dict` → czytelny błąd, jak `strict=True` w PyTorchu, także dla warstwy z częścią wag
tworzoną leniwie (K-305). Nadmiarowy klucz wczytany do warstwy bez parametrów, np. `keep_prob` ze starego stanu `Dropout`, nie może
trafić do ponownego zapisu (K-328). K-302 (D-065): `state_dict()` pomija odwołanie do modułu, który jest właśnie zapisywany. Testy: dziecko
z referencją do rodzica (wprost, w liście, w `Sequential` i `ModuleList`), wczytanie do drugiego modelu daje te same wyjścia,
a jego referencje wskazują na jego własne moduły. Moduł współdzielony bez cyklu nadal zapisuje się pod każdą ścieżką.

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
W `data/datasets` dodać wspólne testy tabelaryczne pozostałych loaderów korzystających z `ArrayDataset` i `_maybe_shuffle` (Z-059, K-276).
Na lokalnych danych sprawdzić `as_dataset=True`, powtarzalność tasowania przy stałym `random_state` i zachowanie par X/y na CPU i GPU.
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
K-304: `RegNetBlock` gubi stan `shortcut` wczytany przed pierwszym forwardem.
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

Prompty faz F0 i F1: `docs/archive/F0-F1.md`.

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

#### F2.1a — luki w testach Module i nowe K (T)

**Agent · effort:** Codex · medium

```text
Zadanie F2.1a (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: tests/nn/test_module.py, tests/nn/test_container.py, tests/nn/layers/test_base_layer.py, tests/core/tensor/test_parameter.py.
Przeczytaj w docs/STATUS.md „Przegląd F2.1N-C”, D-061, K-303 i K-306–K-309. Wykorzystaj istniejące fixtures.
Wyrocznia: torch.nn i kontrakt D-061.

Część A. Kod jest tu poprawny, więc testy mają przejść od razu, bez xfail. Jeśli któryś nie przechodzi, zapisz K i zgłoś.
1. Niezależność stanu dla tablic innych niż Parameter (`BatchNorm.running_mean`, tablica wprost w Module): zmiana tablicy w modelu
   nie zmienia wcześniejszego `state_dict()`, a zmiana stanu po `load_state_dict` nie zmienia modelu.
2. Leniwa warstwa ze stanem odłożonym: zmiana słownika stanu po `load_state_dict`, a przed pierwszym forwardem, nie zmienia wag.
   `state_dict()` tej warstwy, jeszcze przed forwardem, wczytany do trzeciej warstwy daje wyjścia takie jak w źródle.
3. `summary(input_shape=...)` przywraca `training` każdego modułu. Ustaw wcześniej tryb mieszany: model uczy się, jedna warstwa w `eval`.
4. `count_parameters` liczy też warstwę z `trainable=False`, a `summary` zalicza ją i wagi z `frozen=True` do non-trainable.
5. Warstwy w krotce: nazwy parametrów jak w torch.nn.ModuleList, `eval()` i `get_submodule` je obejmują.

Część B. Potwierdzone błędy, xfail(strict=True) z numerem K.
6. K-303: `Parameter` utworzony w `no_grad()` ma `master.requires_grad` zgodne z argumentem, dla True i False, jak torch.nn.Parameter.
   Po `summary(input_shape=...)` na leniwym Sequential forward i backward dają gradient zgodny z PyTorchem.
7. K-306: stan z większą i z mniejszą liczbą warstw niż lista w Module → `ValueError` z nazwą atrybutu i obiema liczbami. Stan
   warstwy dla atrybutu o wartości None → `ValueError` z nazwą atrybutu. Lista liczb o innej długości nadal się wczytuje (bez xfail).
8. K-307: `repr` ModuleList i warstwy z dziećmi zawiera nazwy i klasy dzieci, także zagnieżdżonych.
9. K-308: `SharedBlock(Sequential(...))` powstaje, a nazwy parametrów (`block.0.W`) są jak w PyTorchu.
10. K-309: lista list w Module i w BaseLayer → nazwy parametrów jak w zagnieżdżonych torch.nn.ModuleList (`g.0.0.W`), a `modules()`
    i `eval()` obejmują te warstwy.
Nie testuj K-302, K-304 ani K-305. Są w F4, F3 i F7.

Kontrola czułości: osiem uszkodzeń z tabeli w „Przeglądzie F2.1N-C”. Każde musi dać porażkę.
```

#### F2.1aN — naprawa K-303 i K-306–K-309

**Agent · effort:** Codex · medium

```text
Zadanie F2.1aN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-303, K-306, K-307, K-308, K-309 i wszystkie xfaile dodane w F2.1a. Marker K-095 zostaje dla F2.5N.
Kontrakt: D-061 w docs/STATUS.md i prompt F2.1a.
Zakres zmian: lunarlearn/core/tensor/parameter.py (tylko `__init__`), nn/module.py, nn/container.py, nn/layers/base_layer.py.
- K-303: `master` ma zawsze dostać `requires_grad` z argumentu, także poza `checkpoint`. Sprawdzona próba:
  `self.master.requires_grad_(requires_grad)` bez warunku, a `_checkpoint_scope` zerowane jak dotąd.
- K-306: długość listy sprawdź przed zmianą jej elementów. Dotyczy tylko list i krotek z warstwami lub Parameter, zwykłe dane
  wczytują się jak dotąd. Kontrola wszystkich kluczy i kształtów oraz zachowanie Sequential i ModuleList zostają w F4.
- K-307: skorzystaj z przejścia po dzieciach, którego używa `Module.__repr__`. Warstwy bez dzieci wypisują się jak dotąd.
- K-308: blok bez atrybutu `trainable` traktuj jak uczący się, tak jak robi to `named_parameters`.
- K-309: rekurencja w `_named_members`, bez osobnej ścieżki w pozostałych metodach. Słowników nie obejmuj (PyTorch też ich nie zbiera).
Sprawdź, że testy `checkpoint`, `Stateful.to`, tests/test_runtime_switch.py i tests/amp nadal przechodzą. Uruchom `pytest` i `pytest -m gpu`.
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

#### F2.2a — luki w testach aktywacji i inicjalizacji (T)

**Agent · effort:** Codex · medium

```text
Zadanie F2.2a (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: tests/nn/activations/test_activations.py, tests/nn/initializations/test_initializations.py.
Przeczytaj w docs/STATUS.md „Przegląd F2.2N-C”, D-045, D-061 i K-314–K-316. Wykorzystaj istniejące tabele i fixture `ops_backend`.
Wyrocznia: PyTorch, wzory i kontrakt D-045.

Część A. Kod jest tu poprawny, więc testy mają przejść od razu, bez xfail. Jeśli któryś nie przechodzi, zapisz K i zgłoś.
1. `initialize_weights` z `uniform=True` i `uniform=False` dla `he`, `xavier`, `lecun` oraz `auto`: rozkład zgodny z flagą.
   Skorzystaj z `_assert_distribution`.
2. `Orthogonal` losuje, dla macierzy wysokiej i szerokiej: różne seedy dają różne wagi, ten sam seed te same. Na próbie ok. 2000
   macierzy średnia każdego elementu jest bliska 0. Element ma wariancję 1/max(wiersze, kolumny), z niej policz błąd standardowy
   i przyjmij 6 błędów. W próbie przeglądu poprawny kod dawał ok. 2, kod bez korekty znaków ok. 37.
3. Domyślny bias 0,01 także dla `leaky_relu` i `elu`, a 0 dla aktywacji spoza rodziny ReLU, np. `tanh`.

Część B. Potwierdzone błędy, xfail(strict=True) z numerem K. Przypadki, które dziś przechodzą, zostaw bez markera.
4. K-314: hook aktywacji na wejściu, dla każdej pozycji `_CASES` poza `linear` i "None". Hook wywołuje się raz i dostaje wynik
   aktywacji. Hook zwracający `out * 0.5` daje wynik i gradient równe PyTorchowi pomnożonemu przez 0,5.
   `linear` zwraca wejście i nie jest operacją, więc sam hooka nie wywołuje (bez xfail).
5. K-315: przy `DTYPE=float32` i `gain=np.sqrt(2)` wagi są float32, przez `initialize_weights` dla każdej metody i bezpośrednio
   przez `Orthogonal`.
6. K-316 (marker `gpu`): tensor na CPU przy włączonym GPU, dla całego `_CASES`. Wynik i gradient zostają na CPU i zgadzają się
   z PyTorchem.
K-313 nie testuj, jest w F3 gr. 0.

Kontrola czułości: cztery uszkodzenia z tabeli w „Przeglądzie F2.2N-C”. Każde musi dać porażkę.
```

#### F2.2aN — naprawa K-314–K-316

**Agent · effort:** Codex · medium

```text
Zadanie F2.2aN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-314, K-315, K-316 i wszystkie xfaile dodane w F2.2a. Marker K-095 zostaje dla F2.5N.
Kontrakt: D-045 w docs/STATUS.md i prompt F2.2a.
Zakres zmian: lunarlearn/nn/activations/activations.py, lunarlearn/nn/initializations/initializations.py.
Poniższe rozwiązania sprawdzono na kopii: testy próbne na CPU i GPU oraz cały szybki `pytest` przeszły.
- K-314: kroki pośrednie w `with _suppress_activation_hooks():`, potem `grad_fn` i na końcu `_apply_activation_hooks(out, x)`, tak jak
  w operacjach złożonych w `core/tensor/ops.py`. Obie funkcje importuj z `lunarlearn.core.tensor.ops`. Dotyczy `leaky_relu`, `swish`,
  `mish`, `gelu` (oba warianty), `softplus` i `selu`. W `relu6` zrób to samo, żeby hook widział `grad_fn = "relu6"`, a nie `"clip"`.
  Aktywacji, które od razu zwracają wynik jednej operacji z `ops`, nie zmieniaj.
- K-315: `float(gain)` w `initialize_weights` i w `Orthogonal`.
- K-316: usuń tworzenie `alpha` przez `backend.xp` i licz `x * alpha` ze skalarem Pythona.
Sprawdź, że tests/amp i testy `checkpoint` nadal przechodzą. Uruchom `pytest` i `pytest -m gpu`.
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
- K-060: walidacja w `Dense.__init__` nie zna `auto`. Drugą przyczynę, brak `activation` w `initialize_weights`, usunęło już F2.2N.
  Walidację oprzyj na `get_initialization`, żeby lista nazw była w jednym miejscu. Ta sama walidacja jest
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

#### F2.3a — luki w testach warstw podstawowych (T)

**Agent · effort:** Codex · medium

```text
Zadanie F2.3a (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: tests/nn/layers/test_dense.py, tests/nn/layers/test_dropout.py.
Przeczytaj w docs/STATUS.md „Przegląd F2.3N-C”, D-061, K-199 i K-325–K-327. Wykorzystaj istniejące pomocniki i fixture `ops_backend`.
Wyrocznia: PyTorch, wzory i kontrakt D-061. Wszystkie przypadki z części A i B sprawdzono próbnie poza repo.

Część A. Kod jest tu poprawny, więc testy mają przejść od razu, bez xfail. Jeśli któryś nie przechodzi, zapisz K i zgłoś.
1. `transpose_weight=True` a skala wag: przy tym samym seedzie W jest transpozycją W z układu domyślnego. Metody `he`, `lecun`,
   `xavier` i `auto`, n_in różne od `nodes`.
2. `weight_norm=True` razem z `transpose_weight=True`: normalizowany jest wektor wag każdej jednostki, czyli kolumna W. Wynik
   i gradienty względem wzoru w PyTorchu, jak w `test_dense_normalizes_each_output_weight_vector`. Wagom nadaj różne normy.
3. `w_init="auto"`: `relu` → He i bias 0,01; `tanh`, `None` i własna funkcja → Xavier i bias 0. Przy tym samym seedzie W jest
   równe W z jawnie podaną metodą.
4. `input_shape` i `output_shape` po pierwszym forwardzie dla wejść 2D–4D.
5. Marker `gpu`, float32 i `autocast`: domyślna `Dense(nodes, activation="relu")` z biasem, potem `Dropout(0.5)`. Wyniki obu są
   float16 na GPU, zachowane elementy są pomnożone przez 2, a parametry i ich gradienty zostają w float32. Stan AMP izoluj tak,
   jak fixture `amp` w tests/amp/test_amp.py. `autocast` działa dopiero po `set_mixed_precision(True)`, więc sprawdź typ wyniku.

Część B. Potwierdzone błędy, xfail(strict=True) z numerem K. Przypadki, które dziś przechodzą, zostaw bez markera.
6. K-325, warstwa `Dropout` w trybie uczenia:
   a) tensor CPU przy aktywnym GPU (marker `gpu`): wynik i gradient na CPU, równe masce pomnożonej przez 1 / keep_prob;
   b) poza `autocast` typ wyniku równy typowi wejścia: float16 przy `DTYPE=float32` i float32 przy `DTYPE=float64`;
   c) wczytanie `Dropout(0.8).state_dict()` do `Dropout(0.5)` nie zmienia `keep_prob`. To samo dla starego stanu, zbudowanego
      ręcznie z kluczem `keep_prob`.
7. K-326: stan `Dense` z biasem `(nodes, 1)` daje `ValueError`, po `initialize()` przy wczytaniu, a w leniwej warstwie najpóźniej
   przy pierwszym forwardzie. Użyj `nodes > 1`.
8. K-327: `keep_prob` i `gain` typu `np.float16`, `np.float32` i `np.float64` są przyjmowane przez `Dense`, a `keep_prob` także przez
   `Dropout`. `Dense` float32 w trybie uczenia zwraca wtedy float32.
Popraw komentarz w `test_dense_activation_matches_torch`: K-199 jest naprawione, a jawny bias sprawdza gradient niezależnie od alokacji.

Kontrola czułości: pięć uszkodzeń z tabeli w „Przeglądzie F2.3N-C”, przy własnej aktywacji osobno konstruktor i `initialize`.
Każde musi dać porażkę.
```

#### F2.3aN — naprawa K-325–K-327

**Agent · effort:** Codex · medium

```text
Zadanie F2.3aN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-325, K-326, K-327 i wszystkie xfaile dodane w F2.3a. Marker K-095 zostaje dla F2.5N.
Kontrakt: prompt F2.3a oraz D-061 w docs/STATUS.md.
Zakres zmian: lunarlearn/nn/layers/dense.py, lunarlearn/nn/layers/dropout.py.
Poniższe rozwiązania sprawdzono na kopii: testy próbne na CPU i GPU oraz cały szybki `pytest` przeszły.
- K-325: `self.keep_prob = float(keep_prob)` zamiast tablicy w `backend.DTYPE`. `keep_prob` przestaje trafiać do `state_dict`, tak jak
  w `Dense`. Klucz `keep_prob` ze starego stanu nie zmienia już warstwy, więc nie wymaga osobnej obsługi.
- K-326: usuń `Dense.load_state_dict`. Metoda z klasy bazowej zgłosi błąd kształtu. To zadanie pozwala usunąć ten kod.
- K-327: walidacja `keep_prob` i `gain` przez `numbers.Real`, zapis jako `float`.
W docstringu `Dropout` usuń nieaktualne informacje, jeśli zostaną. Wpisz do STATUS.md, że stan `Dropout` nie zawiera już `keep_prob`.
Uruchom `pytest` i `pytest -m gpu`.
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

#### F2.5a — luki w testach optymalizatorów podstawowych (T)

**Agent · effort:** Codex · medium

```text
Zadanie F2.5a (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F2” w §6.
Zakres: tests/nn/optim/test_optimizers.py. Wykorzystaj istniejące pomocniki (`_layer_parameter`, `_step_and_compare`) i tabelę.
Przeczytaj w docs/STATUS.md „Przegląd F2.5N-C”, D-063, K-332 i K-334.
Wyrocznia: torch.optim, 5 kroków z innym gradientem w każdym kroku. Przypadki z części A i B sprawdzono próbnie poza repo.

Część A. Kod jest tu poprawny, więc testy mają przejść od razu, bez xfail. Jeśli któryś nie przechodzi, zapisz K i zgłoś.
1. Dwa wiersze w `OPTIMIZER_CASES`: `AdamW()` bez argumentów jak `torch.optim.AdamW()` oraz `AdamW` z `lr=0.1` i `weight_decay=0.5`.
   Tabela uruchamia je też w float32 na CPU i GPU, więc powstaje pierwszy test zaniku na GPU.
2. Zanik liczony z efektywnego kroku: `AdamW(learning_rate=0.1, weight_decay=0.5)` z `base_lr=0.2` albo `lr_scale=0.5`, na parametrze
   i na warstwie. Wyrocznia dostaje wynikowy `lr` i ten sam zanik.

Część B. Delegowanie kroku (K-332). Własny `AdamW(learning_rate=0.1, weight_decay=0.5)` ma raz parametr, raz warstwa. Krok wywołuje
optymalizator główny każdej z klas `SGD`, `SGDMomentum`, `Adam` i `AdamW`, z innym `learning_rate`, dla `parameters(with_layer=True)`.
Delegowany krok ma stosować ustawienia warstwy z tym samym priorytetem co krok zwykły (docstringi `_get_lr` i `_apply_weight_decay`):
ustawienie parametru, potem warstwy, potem własnego optymalizatora. Dotyczy to też optymalizatora przypisanego do parametru.
3. xfail(strict=True) K-332: na warstwie osobno `decay_exempt`, `weight_decay`, `weight_decay_scale`, `lr_scale` i `base_lr`.
   Na próbie padło 40 z 40 przypadków.
4. Bez markera, bo dziś przechodzą: warstwa bez ustawień, `weight_decay` i `base_lr` jednocześnie na parametrze i warstwie (wygrywa
   parametr) oraz `frozen` na warstwie.
K-334 nie dostaje testu, bo format stanu ustali dopiero F4 (K-272). Próbę dla niego opisuje prompt F2.5aN.

Kontrola czułości, na kopii poza repo:
- `self.learning_rate` zamiast `lr` w ostatniej linii `_apply_weight_decay`;
- domyślne `weight_decay` w `AdamW` równe 0,1, 0,02 i 0;
- z tymczasową poprawką K-332: przywrócenie `step([param])` po kolei w każdej z czterech klas.
Każda zmiana musi dać porażkę.
```

#### F2.5aN — naprawa K-332 i K-334

**Agent · effort:** Codex · medium

```text
Zadanie F2.5aN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości.
Napraw: K-332 w czterech klasach z zakresu, K-334 i wszystkie xfaile dodane w F2.5a.
Kontrakt: prompt F2.5a oraz D-063 w docs/STATUS.md.
Zakres zmian: sgd.py, sgd_momentum.py, adam.py, adamw.py w lunarlearn/nn/optim/optimizers/.
Poniższe rozwiązania sprawdzono na kopii: testy próbne na CPU i GPU oraz cały szybki `pytest` przeszły.
- K-332: `custom_optim.step([{"param": param, "layer": layer}])` zamiast `step([param])`. Delegowanie się nie zapętla, bo wywołany
  optymalizator rozpoznaje siebie w `custom_optim is not self`. Pozostałe 19 klas ma ten sam błąd i dostanie poprawkę w F3 gr. 6
  razem z testami. Zostaw K-332 jako „otwarte częściowo” i zapisz w nim, co zostało.
- K-334: `"step": 0` przy tworzeniu stanu parametru i `state["step"] + 1` zamiast `state.get("step", 0) + 1`. Sprawdź próbą poza repo,
  że stan z momentami, ale bez `step`, zgłasza `KeyError` zamiast po cichu zaczynać korekcję od nowa.
W opisie commita wyjaśnij, dlaczego warstwa z `decay_exempt` i własnym `AdamW` dostawała zanik.
Uruchom `pytest` i `pytest -m gpu`.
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

#### F2.6b — luki i poprawki w komponentach treningu (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F2.6b (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Zakres testów: tests/train/gradient_processor/test_gradient_processor.py i tests/train/utils/test_accuracy.py.
Zakres naprawy: lunarlearn/train/gradient_processor/gradient_processor.py i lunarlearn/train/utils/utils.py. `Trainer` nie zmieniaj (F2.7N).
Przeczytaj w docs/STATUS.md „Przegląd F2.6aN-C”, D-064 i K-341–K-345. Użyj istniejących `_model` i `_process_one`.
Testy i poprawki z tego promptu sprawdzono próbnie poza repo.

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
Część A. Kod jest tu poprawny, więc testy mają przejść od razu, bez xfail. Jeśli któryś nie przechodzi, zapisz K i zgłoś.
1. „skip” po dwóch wywołaniach `accumulate()`, z inf w jednym z dwóch parametrów: `process` zwraca False, a oba gradienty są dokładnie
   takie jak przed wywołaniem, czyli zostają sumą, a nie średnią.
2. `[GradStats]` (`capsys`): w 100 przyjętych krokach, przeplatanych odrzuconymi, wypis pojawia się tylko w krokach 50 i 100.
Część B. xfail(strict=True) z numerem K:
3. K-341: gradient 0-d float32 i dwie partie. Osobno polityka „zero” z inf, `clip_norm`, `clip_norm_per_layer` i `clip_value`. Wynik jest
   tablicą backendu o kształcie () i typie float32, z poprawną wartością. Dodaj wariant z markerem `gpu`, bez xfail, bo tam błąd nie występuje.
4. K-342: opcja zmieniona w słowniku po utworzeniu procesora działa tak samo, jak podana od razu. Osobno `nan_inf_policy`, `grad_noise_std`,
   `grad_noise_decay` (przy włączonym szumie) i `grad_ema_decay`, z tym samym seedem. Dla EMA potrzebne są co najmniej dwa kroki.
   Nieznana polityka wpisana później → ValueError przy `process`.
5. K-343: `accuracy` z indeksami klas (B, 1) dla predykcji (B, C) oraz (B, 1, H, W) dla (B, C, H, W) → ValueError.
6. K-344: `process` bez `accumulate()` → RuntimeError.
7. K-345: polityka „warn”, kroki z normą 5, potem z NaN (osobno inf) i znowu z normą 5 → `grad_norm_ema` równe 5, `grad_norm_var` równe 0.

Kontrola czułości, na kopii poza repo. Każda zmiana musi dać porażkę:
- przypisanie średnich do `p.grad` przed `_detect_invalid`;
- wypis `[GradStats]` w każdym kroku;
- z tymczasowymi poprawkami: cofnięcie każdej z pięciu poprawek osobno.

COMMIT 2 — naprawa K-341–K-345. W testach usuń tylko markery xfail.
- K-341: `xp.asarray(p.grad / count)`, a w clippingu wartości `xp.clip(..., out=p.grad)`.
- K-342: czytaj wszystkie opcje w chwili użycia, jak `clip_norm`. `nan_inf_policy`, `noise_std`, `noise_decay` i `ema_decay` zostają
  dostępne jako atrybuty do odczytu (np. `property`), bo używają ich testy. Politykę sprawdzaj w konstruktorze i w `process`, zanim zmienisz
  licznik lub gradienty.
- K-343: przed porównaniem sprawdź, czy kształt etykiet jest równy kształtowi przewidzianych klas. W komunikacie podaj oba kształty.
- K-344: RuntimeError z podpowiedzią, żeby po każdym `backward()` wywołać `accumulate()`. Popraw opis wyniku False i sekcję `Raises`.
- K-345: pomiń aktualizację statystyk, gdy średnia norma nie jest skończona. Krok nadal jest przyjęty i liczony.
Wyjątek z K-344 i odczyt opcji z K-342 zmieniają publiczne zachowanie, więc zapisz je w dzienniku decyzji jako uzupełnienie D-064.
W opisie commita wyjaśnij, dlaczego dzielenie tablicy 0-d zmienia później typ gradientu i dlaczego (B,) == (B, 1) porównuje każdą parę.
Na końcu `pytest`, `pytest -m gpu` i `ruff check`.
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
   Opcje wpisane do `trainer.gradient_options` po utworzeniu `Trainer` działają, także `nan_inf_policy` i `grad_noise_std` (K-342).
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
Opisz też `gradient_options`: opcje zmienia się w istniejącym słowniku, bo procesor gradientów nie widzi nowego obiektu.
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
   Argumenty: `--device cpu|gpu`, `--epochs`, `--batch-size`, `--amp`. `use_gpu()` przed utworzeniem modelu.
   Dla `--amp` także `set_mixed_precision(True)`, bo bez tej flagi `train_amp=True` po cichu nic nie włącza. `--amp` z `--device cpu`
   odrzuć z czytelnym błędem. Bez `--amp` podaj `train_amp=False` i `eval_amp=False`. Docstring na początku pliku:
   cel, sposób uruchomienia, oczekiwany wynik. Komentarze i wypisywany tekst po angielsku (AGENTS.md §6.2).
2. Uruchom na CPU, na GPU i na GPU z `--amp`. Przy AMP sprawdź, że skala w historii jest inna niż początkowe 1024. Accuracy na zbiorze
   testowym ma wynieść co najmniej 97% w każdym wariancie. W próbie poza repo po 5 epokach wyszło 0,977, 0,979 i 0,978.
   Zapisz w STATUS.md: accuracy, stratę, liczbę epok, średni czas epoki bez pierwszej i sprzęt. GPU może być wolniejsze, bo sieć jest mała.
   Napisz to wprost.
3. Dodaj test z markerami `slow` i `network`: skrypt z `--epochs 1` na CPU kończy się i osiąga co najmniej 90%. Pomiar ≥ 97% zostaje
   w STATUS.md.
4. Jeśli skrypt wymaga obejścia błędu biblioteki albo nie osiąga 97%, nie stosuj obejścia. Zapisz K, zatrzymaj się i zgłoś.
5. Przy ≥ 97% na CPU i GPU oznacz w STATUS.md M1 jako osiągnięty i ustaw następne zadanie na F2.8a. K-347–K-353 są znane
   i nie przeszkadzają w tym przykładzie. Nie naprawiaj ich tutaj.
Na końcu `pytest`, `ruff check lunarlearn tests examples/01_mlp_mnist.py`, commit, raport wg AGENTS.md §7.
```

Po F2.8 można uruchomić W2 (prompt w „Dane dla strony”). F2.8a i F2.9 na nie nie czekają.

#### F2.8a — przerwany trening i luki w testach Trainer (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F2.8a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Zakres testów: tests/train/test_trainer.py. Istniejących testów nie zmieniaj.
Zakres naprawy: lunarlearn/train/trainer.py oraz docstring klasy w lunarlearn/core/tensor/parameter.py.
Przeczytaj w docs/STATUS.md „Przegląd F2.7N-C”, D-058, D-062, D-064, D-068 i K-347–K-349, K-353. Użyj istniejących `_linear`,
`_classifier`, `_loader` i `gpu_amp`. Testy i poprawki z tego promptu sprawdzono próbnie poza repo.

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
Część A. Kod jest tu poprawny, więc testy mają przejść od razu, bez xfail. Jeśli któryś nie przechodzi, zapisz K i zgłoś.
1. Strata w historii przy AMP (marker `gpu`): `_linear([2.0])` i S = 16 → loss równe 2, a nie 32.
2. `evaluate` przywraca tryb każdego modułu osobno: podmoduł ustawiony wcześniej w `eval` zostaje w `eval`, a reszta modelu w `train`.
3. `train()` po `model.eval()` uczy w trybie treningowym. Sprawdź tryb wszystkich modułów w hooku `on_batch_start`.
4. Schedulery (atrapy z `mode` "epoch" i "batch" zarejestrowane w `trainer.scheduler_manager`): przy dwóch epokach po trzy partie
   pierwszy dostaje kolejno 0, 1, a drugi 0, 1, 2, 0, 1, 2.
Część B. xfail(strict=True) z numerem K. Przypadek, który przechodzi już dziś, zostaje bez xfail (np. wyjątek w stracie przy akumulacji 1).
5. K-347: przerwanie epoki, na CPU i z markerem `gpu` z AMP, akumulacja 1 i 2. Osobno wyjątek loadera po pierwszej partii, wyjątek funkcji
   straty w drugiej partii, wyjątek w hooku `on_batch_end` i wyjątek w `grad_processor.accumulate` (przerwanie tuż po `backward`).
   Wyjątek dziedziczący po BaseException, jak Ctrl+C, też ma być sprawdzony. `train()` zgłasza pierwotny wyjątek, potem gradient jest None,
   licznik równy 0, `amp.STATE.loss_scaled` False, a `trained_epochs` się nie zmienia. Ponowne `train()` na gradientach 2 i 6 zmienia wagę
   o lr · 8 przy akumulacji 1 i o lr · 4 przy akumulacji 2.
6. K-348: ten sam test, gdy przyczyną jest `gradient_options["nan_inf_policy"] = "ignore"` (ValueError), poprawiona przed ponowieniem.
7. K-349: `train(iter(list(loader)), epochs=2)` → ValueError w drugiej epoce. W historii i `trained_epochs` zostaje jedna epoka.
   Osobno loader pusty od początku → ValueError i pusta historia.

Kontrola czułości, na kopii poza repo. Każda zmiana musi dać porażkę:
- cztery pierwsze uszkodzenia z tabeli w „Przeglądzie F2.7N-C” (przy schedulerze osobno wywołanie dla epok i dla partii);
- z tymczasowymi poprawkami: brak bloku `except`, `except Exception` zamiast `except BaseException`, brak `reset()` w metodzie
  czyszczącej i brak wyjątku z K-349.

COMMIT 2 — naprawa K-347, K-348, K-349 i K-353. W testach usuń tylko markery xfail.
- Czyszczenie grupy wydziel do jednej metody: `grad_processor.reset()`, `amp.update_scale()`, `optimizer.zero_grad(...)`. Wołaj ją na końcu
  `_optimizer_step` oraz w `except BaseException` wokół pętli partii i kroku niepełnej grupy, po czym zgłoś wyjątek dalej (K-347).
  Ten sam blok obejmuje wyjątek z `process` (K-348), więc `try/finally` w `_optimizer_step` nie jest już potrzebne.
  Przerwana grupa nie wykonuje kroku. Bez odskalowania `update_scale()` nie zmienia skali ani licznika wzrostu i tak ma zostać.
- K-349: ValueError po pętli, gdy epoka nie dała żadnej partii, przed walidacją. W komunikacie podpowiedz loader, który można przejść ponownie.
- K-353: docstring `Parameter` według D-062. W `train` dopisz, że przy AMP NaN/inf odrzuca grupę niezależnie od `nan_inf_policy`,
  że `train_loader` jest przechodzony raz na epokę oraz sekcję `Raises` dla pustej epoki.
Wyjątek z K-349 i czyszczenie po przerwaniu zmieniają publiczne zachowanie, więc zapisz je w dzienniku decyzji jako uzupełnienie D-064.
K-286, K-350, K-351 i K-352 zostają otwarte.
W opisie commita wyjaśnij, dlaczego licznik i gradienty trzeba czyścić razem (gradient 2 podzielony przez 2 partie zamiast 1).
Na końcu `pytest`, `pytest -m gpu`, `pytest -m slow tests/train` i `ruff check`. Ustaw następne zadanie na F2.9.
```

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
| 2026-12-13 | Zamknięta historia F0–F1 przeniesiona bez zmian do `docs/archive/F0-F1.md`: weryfikacje, naprawione K, rozpatrzone Z i prompty F0–F1. | Decyzja właściciela w F1.11. Agent czyta STATUS.md na starcie każdego zadania, a ok. 70% pliku dotyczyło spraw zamkniętych. |
| 2026-12-13 | Nowe zadania F2.1a (T) i F2.1aN (N) przed F2.2: osiem luk w testach z przeglądu F2.1N-C oraz K-303 i K-306–K-309 (Z-053). K-304 do F3 gr. 3 i 9 oraz F7, K-305 do F4, kopiowanie gradientu w `WeightNorm` (K-097) do F3 gr. 8. K-302 w F4 z ustalonym zachowaniem (D-065, Z-052). | Polecenie właściciela po F2.1N-C. `summary()` na leniwym modelu wyłącza jego uczenie, a osiem zepsutych wersji kodu przechodziło wszystkie testy. |
| 2026-12-13 | Nowe zadania F2.2a (T) i F2.2aN (N) przed F2.3: cztery luki w testach z przeglądu F2.2N-C oraz K-314–K-316 (Z-055). K-313 do F3 gr. 0 (Z-054). W F3 gr. 4 test skali wag RNN (K-265). Z promptu F2.3N usunięto przyczynę K-060 naprawioną w F2.2N. | Polecenie właściciela po F2.2N-C. Hooki aktywacji dają po cichu zły wynik dla `swish`, `mish` i `gelu`, a cztery zepsute wersje inicjalizacji przechodziły wszystkie testy. |
| 2026-12-13 | Nowe zadania F2.3a (T) i F2.3aN (N) przed F2.4: pięć luk w testach z przeglądu F2.3N-C oraz K-325–K-327 (Z-056, Z-057). K-325 trafia do F2.3aN, a nie do F3 gr. 0, jak proponowało Z-056. W F3 gr. 10 test biasu przy wspólnej wadze (K-269). | Polecenie właściciela po F2.3N-C. Pięć zepsutych wersji `Dense` przechodziło wszystkie testy warstw. K-325–K-327 dotyczą tych samych dwóch plików, a `Dense` i `Dropout` są potrzebne do M1. |
| 2026-12-13 | Nowe zadania F2.5a (T) i F2.5aN (N) przed F2.6: dwie luki w testach z przeglądu F2.5N-C, zanik na GPU oraz K-332 (cztery klasy podstawowe) i K-334 (Z-058). W F3 gr. 6 reszta K-332, K-333 i poprawiony opis K-270. K-328 do F4. | Polecenie właściciela po F2.5N-C. Delegowany krok gubi ustawienia warstwy, więc `AdamW` stosuje zanik mimo `decay_exempt`. Cztery klasy z K-270 mają już własny zanik i poprawka skopiowana z `AdamW` zastosowałaby go dwa razy. STATUS.md kierował K-328 do F4 bez wpisu w planie. |
| 2026-12-14 | F6 obejmuje wspólne testy loaderów na lokalnych danych na CPU i GPU (Z-059). | Decyzja właściciela po F2.6. K-276 dotyczy wielu zbiorów, a F2.6 sprawdza tylko MNIST. |
| 2026-12-14 | Nowe zadanie F2.6b (T+N) przed F2.7: dwie luki w testach z przeglądu F2.6aN-C oraz K-341–K-345 (Z-060). W F2.7 test opcji zmienionych po utworzeniu `Trainer`, w F2.7N opis `gradient_options`. | Polecenie właściciela po F2.6aN-C. Polityka NaN/inf i szum ustawione w `Trainer.gradient_options` są dziś po cichu ignorowane, a skalarny parametr traci typ przy akumulacji. Jedno zadanie zamiast pary, bo poprawki są małe i leżą w dwóch plikach. |
| 2026-12-14 | Nowe zadanie F2.8a (T+N) po F2.8, przed F2.9: pięć luk w testach z przeglądu F2.7N-C oraz K-347–K-349 i K-353 (Z-061). K-350 do F3 gr. 0, K-351 do gr. 4 i 9, K-352 do gr. 7 (Z-062). W prompcie F2.8 `set_mixed_precision(True)` dla `--amp` i wyniki próby. | Polecenie właściciela po F2.7N-C. Przerwany trening psuje następny, a wyczerpany iterator zapisuje zerową stratę. Żaden z tych błędów nie dotyczy przykładu MNIST, więc F2.8 idzie pierwsze, a F2.8a domyka `Trainer` przed punktem kontrolnym. |
