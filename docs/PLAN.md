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

**Zadania z dopiskiem „pod RTX 4090”** w linii „Agent · effort” uruchamiają treningi na zdalnym GPU (D-087, D-088, AGENTS.md §4.1).
Przed takim zadaniem utwórz nowy pod na Network Volume i zapisz jego ID i adres (D-090). Agent poda nie włącza ani nie zatrzymuje. Po raporcie zatrzymaj go albo usuń.
Kroki: `docs/REMOTE_GPU.md` §5.

### Typy zadań

| Typ | Co robi agent | Czego NIE robi |
|---|---|---|
| **C** — przegląd krzyżowy | sprawdza testy i naprawy innego agenta, dopisuje brakujące testy, które przechodzą (D-076) | nie rusza kodu biblioteki ani istniejących testów |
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
  Claude Code. Tak samo F3.1 i F3.1N oraz F3.2a i F3.2aN. Jeden model mógłby powielić to samo błędne rozumienie wzoru w teście i w naprawie.
  W pozostałych parach T/N wystarczy przegląd krzyżowy C.
- **Przegląd krzyżowy (C)** po każdym zadaniu N i E w rdzeniu (F1) — zalecany; dalej według tabeli fazy.
  Przegląd sam dopisuje brakujące testy, które przechodzą na obecnym kodzie (D-076, §5.4). W F2 sześć przeglądów znalazło 26 uszkodzeń niewykrywanych
  przez testy i każdy z nich wymagał osobnego zadania z testami.
- **Duże zadania dziel przed startem.** Zadanie T obejmujące więcej niż jedną rodzinę klas albo więcej niż ok. 8 znanych K
  podziel w punkcie kontrolnym. W F1 zadania F1.6, F1.7 i F1.10 trzeba było dzielić już po przeglądach.
- **Wspólny kontrakt rodziny ustala punkt kontrolny** (D-129). Format wejścia, układ jednostek wagi, format stanu i podobne reguły
  wspólne dla całej rodziny klas zapisuje R (albo decyzja właściciela) jako D przed zadaniem T. W F3 kontrakt `unit_axes` odkrywały kolejne
  przeglądy (D-110, D-111, D-114, D-120, D-122) i każdy dał zadanie „a”. W F4 zadania „a” wynikały głównie z przypadków brzegowych, których kontrakty nie obejmowały.
  Kontrakt rozstrzyga więc także: urządzenie danych i wyniku, `NaN` i inf, leniwe warstwy i brak `fit`, zapis i odczyt stanu, agregację partii oraz typ wyniku (Z-187, D-141).
- **T+N** (jedna sesja, dwa commity) sprawdza się przy poprawkach do ok. 6 K z gotową wyrocznią, zwykle po przeglądzie C. Przegląd C po takim
  zadaniu poza rdzeniem jest opcjonalny (D-129).
  Wyjątek: T+N, które zmienia rdzeń albo `Trainer`, ma przegląd zalecany. F4.8a miało opcjonalny, nikt go nie zrobił, a K-656 wyszedł dopiero w F4.11 (D-141).
- Agent nie jest sztywny: gdy skończy się limit jednego narzędzia, zadanie może wziąć drugi agent —
  zasady w AGENTS.md są wspólne. Wyjątek: etap P zostaw Claude Code (tryb planowania).

Zadania faz szkicowych (F8 i F9) dostaną agenta i effort przy rozpisywaniu w punkcie kontrolnym (R).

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

Merge `rework` → `main` po M1 wykonano w F2.9, po M3 w F3.14, a po F3 po F3.27 (`f2c9647`), wszystkie na polecenie właściciela (D-078). Merge po F4 wykonano po F5.2a-C (`ee7ed12`), żeby `main` nie dostał K-656 (D-141), a po F5 po F5.10 (`a1a0fe3`, D-175). Merge po F6 proponowany jest po F7.0a, bo naprawia ono K-887 (D-204). Następne merge proponuje punkt kontrolny
każdej fazy, a wykonuje je agent dopiero na polecenie właściciela. Praca dalej toczy się na `rework`.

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

### F3 — Pełne `nn`

Zadania w kolejności wykonania. „T, N” to dwie sesje i dwa osobne commity. „T+N” to jedna sesja i dwa commity. Po każdym zadaniu z testami i naprawą
jest przegląd C (prompt `<ID>N-C` albo `<ID>-C`), poza F3.12. K i Z opisuje STATUS.md §6 i §8, decyzje D-070–D-077 §4.

| ID | Typ | Zakres | Wyrocznia | K | Agent · effort |
|---|---|---|---|---|---|
| F3.1 | T, N | Rdzeń: zwalnianie grafu po `backward`, `checkpoint` z RNG i `autocast` | torch | K-106, K-253, K-354 | T: Codex · xhigh, N: Claude Code · xhigh, C: Codex · xhigh |
| F3.2 | T, N | Rdzeń: zakaz autogradu zespolonego (D-060), zakresy typów, promocja literału zespolonego, `visualize`, potęga, inf w `relu`/`max`/`min`, ustawienia backendu i ziarno w `checkpoint` | torch | K-099, K-109, K-220, K-221, K-313, K-350, K-420, K-422, K-424, K-427 | Codex · xhigh, C: Claude Code · high |
| F3.2a | T, N | Rdzeń: `no_grad()` w segmencie `checkpoint`, zwalnianie grafu po wyjątku w rekalkulacji, poprawki po F3.2N (hook zespolony, NaN w `max` i `min`, listy liczb zespolonych) | torch | K-423, K-425, K-428, K-429, K-430, K-431 | T: Codex · xhigh, N: Claude Code · xhigh, C: Codex · xhigh |
| F3.3 | T, N | `Conv1D`–`Conv3D` | torch | K-060, K-162, K-169, K-203, K-265, K-299, K-355, K-356, K-359 | Codex · xhigh, C: Claude Code · xhigh |
| F3.4 | T+N | MaxPool, AveragePool, GlobalAveragePool | torch | K-291, K-355, K-356, K-357, K-358 | Codex · high, C: Claude Code · high |
| F3.5 | T, N | BatchNorm 1D/2D/3D | torch | K-292, K-361, K-362 | Codex · xhigh, C: Claude Code · xhigh |
| F3.6 | S | `examples/02_cnn_cifar10.py` → **M2** (≥ 70%) | zbiór testowy | — | Codex · high |
| F3.7 | T, N | Konwolucje transponowane i depthwise separable | torch, sprzężenie | K-013, K-060, K-161, K-162, K-169, K-203, K-265, K-355, K-360, K-418, K-432, K-433, K-435, K-436, K-443 | Codex · high, C: Claude Code · high |
| F3.8 | T, N | LayerNorm, GroupNorm, InstanceNorm, RMSNorm, poprawki BatchNorm po F3.5N-C | torch | K-293, K-363, K-364, K-365, K-366, K-438–K-441 | Codex · high, C: Claude Code · high |
| F3.8a | T+N | Normalizacje w `autocast` ze statystykami w float32 (D-083), kontrola liczby cech i kanałów | torch w float32 | K-446, K-448 | Codex · high, C: Claude Code · high |
| F3.9 | T, N | Embedding, kodowanie pozycji, łatki, `ClassEncoding`, warstwy pomocnicze | torch, wzór | K-060, K-098, K-294, K-295, K-304, K-355, K-366, K-367, K-368, K-419, K-444, K-445, K-449 | Codex · high, C: Claude Code · high |
| F3.10 | T, N | Kernele attention i `MultiHeadAttention` (maski, RoPE, ALiBi, GQA, cache) | torch, publikacje | K-205, K-405–K-410 | Codex · xhigh, C: Claude Code · xhigh |
| F3.11 | T, N | `EncoderBlock`, `DecoderBlock`, `Transformer`, padding `Embedding` przy wspólnej wadze, uwaga krzyżowa bez pozycji | torch | K-232, K-269, K-404, K-411–K-414, K-453, K-454, K-466 | Codex · high, C: Claude Code · high |
| F3.12 | T+N | `Unigram.decode` | cykl encode/decode | K-046 | Codex · medium |
| F3.13 | S | `examples/03_char_gpt.py` → **M3** | strata walidacyjna, próbka tekstu | — | Codex · high · pod RTX 4090 |
| F3.14 | R | Krótki punkt kontrolny po M3 | | | Claude Code · high · pod RTX 4090 |
| F3.14a | T+N | Drobne poprawki po F3.9N-C i F3.10N-C: rozgrzewka `CheckpointBlock`, `output_shape` w `Reshape`, walidacja `PatchMerging`, `LinearAttention` w `autocast` i z maską paddingu, przycinanie odległości `rel_bias` | torch, licznik wywołań | K-455, K-456, K-457, K-465, K-467, K-468 | Codex · medium, C: Claude Code · high |
| F3.14b | T+N | Rdzeń: reguła wsteczna dostaje gradient jako argument, graf bez `backward` zwalnia się bez `gc` (D-091) | słabe referencje i pula CuPy przy wyłączonym `gc`, rejestr op-ów | K-421 | Codex · xhigh, C: Claude Code · xhigh |
| F3.14c | S | `scripts/remote_gpu.py` w Git Bash: ścieżka `known_hosts` bez cudzysłowów, test opcji przez `ssh -G` | `ssh -G` | K-472 | Codex · medium |
| F3.14d | T+N | Po przeglądzie F3.14a-C: rozgrzewka `CheckpointBlock` dla warstwy z własnymi leniwymi wagami i podwarstwą (MHA), walidacja `max_len` w `MultiHeadAttention`, `max_len` z `Transformer` przez bloki do MHA w trybie relative (D-095) | licznik wywołań, wynik przeliczenia równy forwardowi, kształt tabeli `rel_bias` | K-473, K-474 | Codex · medium |
| F3.15 | T, N | RNN, LSTM, GRU i komórki, `RecurrentDropout`, ConvLSTM | torch, wzór | K-060, K-061, K-265, K-296, K-351, K-369–K-372 | Codex · high, C: Claude Code · high |
| F3.15a | T+N | Po przeglądzie F3.15N-C: stan stateful poza `state_dict`, kontrola kształtu stanu, wagi do obliczeń raz na sekwencję, docstringi komórek (D-098) | torch, licznik wywołań | K-477, K-478, K-479 | Codex · high, C: Claude Code · high |
| F3.16 | T+N | Pozostałe straty i `GANLoss` | torch, wzór | K-231, K-373 | Codex · medium, C: Claude Code · high |
| F3.17 | T, N | ResBlocki | torch | K-304, K-351, K-401 | Codex · high, C: Claude Code · high |
| F3.17a | T+N | Po przeglądzie F3.17N-C: PreAct i Wide według publikacji, Bottleneck v1.5, konwolucje bez biasu przy normie, domyślne `bottleneck_ratio=2` w ResNeXt, walidacja konstruktorów (D-101) | torch, publikacje, liczba parametrów z torchvision | K-484–K-489 | Codex · high, C: Claude Code · high |
| F3.18 | T, N | Inception, DeepSupervision | torch | K-402, K-403, K-495–K-497 | Codex · high, C: Claude Code · high |
| F3.18a | T+N | Po przeglądzie F3.18N-C: Inception-ResNet i InceptionResNeXt z liniową 1×1 i skrótem tożsamościowym, konwolucje bez biasu przy normie, waga głowicy jako liczba, docstringi bloków (D-102) | torch, publikacje, liczba parametrów wzorem | K-498–K-501 | Codex · high, C: Claude Code · high |
| F3.19 | T, N | ViT, Swin, `WindowAttention` | torch, publikacje | K-035, K-415, K-416 | Codex · high, C: Claude Code · high |
| F3.19a | T+N | Po przeglądzie F3.19N-C: Swin bez przesunięcia przy siatce nie większej od okna, czytelny błąd siatki niepasującej do okna, ViT odrzuca obraz innego rozmiaru przy tabeli pozycji, inicjalizacja odchyleń względnych (D-105) | torch według kodu autorów Swin, publikacje | K-522, K-523, K-524, K-526 | Codex · high, C: Claude Code · high |
| F3.20 | T, N | AdaGrad, AdaDelta, RMSProp, LAMB, AdaBound, Nadam, RAdam, RAdamW | `torch.optim`, publikacje | K-270, K-271, K-288, K-297, K-332, K-376, K-377, K-383 | Codex · high, C: Claude Code · high |
| F3.21 | T, N | Adan, QHAdam, QHAdamW, Ranger, Ranger21, AdaNorm, Lion; granice AdaBound i zanik LAMB (D-108); warianty AdaNorm i Ranger21 (D-109) | publikacje | K-270, K-271, K-288, K-332, K-333, K-374, K-375, K-378, K-383, K-531–K-537 | Codex · high, C: Claude Code · high |
| F3.21a | T+N | Po przeglądzie F3.21N-C: jednostka parametru (`unit_axes`) dla centralizacji i norm loss w Ranger21, zamiana EMA po `zero_grad`, docstringi AdaNorm, Ranger21 i Adan z odstępstwami od kodu autorów (D-110) | kod autorów Ranger21 w układzie wag torch, wzór | K-538, K-539, K-540 | Codex · high, C: Claude Code · high |
| F3.22 | T, N | AdaFactor, Sophia, Shampoo, Muon; biasy i skale normalizacji jako wektory w jednostkach parametru dla Ranger21 i Muon (D-111) | `torch.optim`, publikacje, kod autorów Ranger21 na wektorze | K-222, K-271, K-288, K-332, K-379–K-382, K-541, K-542 | Codex · high, C: Claude Code · high |
| F3.22a | T+N | Po przeglądzie F3.22N-C: parametry LayerNorm i RMSNorm jako wektory, Shampoo warunkuje tylko osie dłuższe niż 1, `beta2=None` w AdaFactor (D-114, D-115) | kod autorów Ranger21 i `torch.optim.SGD` na wektorze, Shampoo (publikacja) na tensorze torch bez osi jednostkowych, `torch.optim.Adafactor`, wzór | K-543, K-544 | Codex · high, C: Claude Code · high |
| F3.23 | T, N | 22 schedulery: wzory | torch, wzór | K-226, K-384, K-386–K-393 | Codex · high, C: Claude Code · high |
| F3.24 | T, N | Schedulery w `Trainer`, `LRFinder` | pętla w torch | K-254, K-352, K-384–K-386, K-394, K-549–K-555 | Codex · high, C: Claude Code · xhigh |
| F3.24a | T+N | Po przeglądzie F3.24N-C: rozgrzewka `GradualWarmup` ze schedulerem z metryką w `Trainer` od epoki 0 (D-118), NaN jako pierwsza metryka `ReduceLROnPlateau`, walidacja `total_steps` w OneCycleLR i `warmup_epochs` w GradualWarmup | pętla w torch, `torch.optim.lr_scheduler.ReduceLROnPlateau` | K-560, K-561 | Codex · high, C: Claude Code · high |
| F3.25 | T, N | Regularyzatory wag, a także walidacja argumentów konstruktorów strat (D-100) | wzór w torch | K-298, K-395–K-397, K-482, K-564–K-566 | Codex · high, C: Claude Code · high |
| F3.25a | T+N | Po przeglądzie F3.25N-C: jednostki wag (`unit_axes`) w GroupLasso, Orthogonal, NuclearNorm, SpectralNorm i MaxNorm, domyślna oś MaxNorm (D-120), MaxNorm po zmianie urządzenia, kara w `autocast` na wagach głównych | wzór w torch na wagach w układzie torch, publikacje | K-567, K-568, K-569 | Codex · high, C: Claude Code · high |
| F3.25b | T+N | Po przeglądzie F3.25a-C: λ jako liczba w L1, L2, Orthogonal, NuclearNorm i SpectralNorm, KL na statystykach float16 w precyzji wag głównych, wektor bez `unit_axes` jako jedna jednostka (D-121), `loss(param)` wprost w `autocast` na wagach głównych | wzór w torch | K-570, K-571, K-572, K-573 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F3.26 | T, N | WeightNorm, SpectralNorm i warstwa-wrapper (D-007, D-077), a także para (h, c) w `initial_state` LSTM (D-099) | torch | K-015, K-097, K-399, K-400, K-480, K-575–K-577 | Codex · xhigh, C: Claude Code · xhigh |
| F3.26a | T+N | Po przeglądzie F3.26N-C: jednostka wagi w `WeightNorm` i `SpectralNorm` według `unit_axes` (D-122), `initialize(input_shape)` warstwy-wrappera, komunikat o parze (h, c) w LSTM | natywne `torch.nn.Conv*d`, `ConvTranspose*d` i `Linear` z `weight_norm` i `spectral_norm`, wzór w układzie jednostek | K-578, K-579, K-580 | Codex · high, C: Claude Code · high (opcjonalny) |
| F3.27 | R | Punkt kontrolny F3 → rozpisanie F4 | | | Claude Code · xhigh · pod RTX 4090 |

**Zależności:** F3.1 → F3.6, F3.9 (`CheckpointBlock`) i F3.13. F3.2 → F3.2a → F3.9. F3.3 → F3.4, F3.7, F3.9 (`ConvPatchEmbedding`), F3.15 (ConvLSTM), F3.17 i F3.18. F3.15 → F3.15a. F3.17 → F3.17a. F3.18 → F3.18a. F3.19 → F3.19a.
F3.5 → F3.6 i F3.17. F3.8 → F3.8a → F3.11 i F3.13. F3.14b → F3.15 (testy pamięci stanów) i F3.26 (iteracja potęgowa). F3.8 → F3.9–F3.11 i F3.19. F3.10 → F3.11 i F3.19. F3.20 → F3.21 → F3.21a → F3.22 → F3.22a. F3.23 → F3.24 → F3.24a. F3.25 → F3.25a → F3.25b. F3.26 → F3.26a. Zadania F3.16 i F3.20–F3.26 nie zależą
od warstw, więc mogą iść wcześniej, gdy inne zadanie utknie.

**Dlaczego ta kolejność:** M2 i M3 powstają w pierwszej połowie fazy. Rdzeń idzie pierwszy, bo bez zwalniania grafu CNN z partią 128 nie mieści się w 6 GB (K-354).

**Dawne numery grup** ze szkicu F3, używane w starszych wpisach STATUS.md, promptach F2 i historii: gr. 0 → F3.1 i F3.2 · gr. 1 → F3.3, F3.4 i F3.7 · gr. 2 → F3.5 i F3.8 ·
gr. 3 → F3.9 · gr. 4 → F3.15 · gr. 5 → F3.16 · gr. 6 → F3.20–F3.22 · gr. 7 → F3.23 i F3.24 · gr. 8 → F3.25 i F3.26 · gr. 9 → F3.17 i F3.18 ·
gr. 10 → F3.10–F3.12 i F3.19 · gr. 11 → F3.6 i F3.13.

Po F3.18 i F3.22: W3 (dane dla strony, niżej).

### F4 — Ekosystem treningu  *(szczegółowo)*

Zadania w kolejności wykonania. „T, N” to dwie sesje i dwa osobne commity, „T+N” jedna sesja i dwa commity, [PLAN] to etap P i sesje E z planem
w `docs/plans/F4.3.md`. Po każdym zadaniu jest przegląd C (prompt `<ID>N-C` albo `<ID>-C`). Wspólne kontrakty fazy ustalił punkt kontrolny F3 (D-129):
D-123 (zapis i odczyt stanu), D-124 (callbacki), D-125 (metryki), D-126 (zamrażanie) i D-127 (regularyzatory aktywacji), STATUS.md §4.
K-581–K-593 opisuje docs/archive/F4.md, a wyniki sondy STATUS.md („Punkt kontrolny F3”).

Ze szkicu F4 są już gotowe: AMP w `Trainer` (F2.7), `SchedulerManager` (F3.24) i `GradientProcessor` (F2.6). GitHub Actions przechodzą do F9 (D-128).

| ID | Typ | Zakres | Wyrocznia | K | Agent · effort |
|---|---|---|---|---|---|
| F4.0 | S | Archiwum F3 (Z-130): zamknięte wpisy F3 z STATUS.md i prompty F3 z PLAN.md §6 bez zmian do `docs/archive/F3.md` | wiersze przeniesione 1:1 (skrypt porównujący) | — | Codex · medium |
| F4.1 | T, N | Stan modułów: ścisłe `load_state_dict` (brakujące i nadmiarowe klucze, kształty z nazwą parametru, także w stanie odłożonym), cykle dziecko → rodzic, wspólna waga `Transformer`, warstwa z leniwą częścią wag, stary klucz `Dropout`. Z-128 w N | `torch.nn.Module.load_state_dict` (`strict`), wyjścia po odczycie | K-302, K-305, K-328, K-447, K-471, K-592 | T: Codex · high, N: Codex · xhigh, C: Claude Code · high |
| F4.1a | T+N | Po przeglądzie F4.1N-C: nadmiarowy klucz w warstwie, której forward nie wywołuje `initialize` (`ReLU`, `Flatten`, `Dropout`, zewnętrzne RNN, `CheckpointBlock`…), nie zostaje na zawsze w stanie odłożonym | `torch.nn.Module.load_state_dict` (`strict`) | K-594 | Codex · high, C: Claude Code · high (opcjonalny) |
| F4.2 | T+N | Stan kar złożonych, odczyt i CSV `History`, liczby zespolone w `serialize_value`, `GradsLogger` | wzór w torch, cykl zapis → odczyt, NumPy | K-234, K-574, K-588, K-595 (kary) | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.3 | [PLAN] | Zapis i wznowienie treningu: stan 23 optymalizatorów po nazwach parametrów, plik `.npz` (D-123), `Trainer.state_dict` (epoki, kroki, historia, schedulery, skaler AMP, RNG) | trening wznowiony = trening bez przerwy, `torch.optim` dla Adama i SGD z momentum | K-272, K-595 (optymalizator i scheduler) | P: Claude Code · xhigh, E: Codex · według planu, C: Claude Code · xhigh |
| F4.3a | T+N | Po przeglądzie F4.3-C: stan RNG z CPU wczytany w procesie na GPU od razu stosuje zaległe ziarno CuPy, więc tasowanie `DataLoader` i szum gradientu zależą tylko od pliku | `cupy.random.seed(SEED)` z pliku, dwa procesy docelowe z różnym wcześniejszym ziarnem | K-605 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.4 | T, N | Callbacki: protokół, `stop_training`, EarlyStopping, ModelCheckpoint, `gradient_check` | logika z D-124 odtworzona w teście, różnice skończone w float64 | K-286, K-589 | Codex · high, C: Claude Code · high |
| F4.4a | T+N | Po przeglądzie F4.4N-C: `NaN` nigdy nie jest najlepszym wynikiem w EarlyStopping i ModelCheckpoint, a `gradient_check` nie odrzuca poprawnych gradientów przez zaokrąglenia straty (D-132) | logika D-132 odtworzona w teście, gradienty z PyTorcha | K-609, K-610 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.4b | T+N | Po F4.4 (Z-142): `Sequential` i `ModuleList` zapisują i wczytują własne pola ustawień (`training`, w `ModuleList` także pola `BaseLayer`), stan bez tych pól wczytuje się jak dotąd (D-123) | `torch.nn.Sequential` i `ModuleList`: tryb po `load_state_dict` wynika z zapisu, D-123 pkt 1 | K-608 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.5 | T, N | Metryki klasyfikacji i regresji: `BaseMetric`, Accuracy, Precision, Recall, F1, TopK, AUROC, AUPRC, MSE, MAE, RMSE, R2 | `sklearn.metrics` | K-581–K-584, K-611–K-618 (N) | Codex · high, C: Claude Code · high |
| F4.6 | T, N | Pozostałe metryki: IoU, Dice, BoxIoU, mAP, Perplexity, BLEU, CorpusBLEU, ROUGE-L, SSIM, FID, Inception Score | sklearn, torch, scipy, wzory z publikacji | K-023, K-585–K-587, K-593 (zamknięte w F4.5N), K-619, K-620 (Z-146), K-621–K-624 (N, Z-147) | Codex · high, C: Claude Code · high |
| F4.6a | T+N | Po przeglądzie F4.6N-C (Z-148, Z-149): mAP przyjmuje tablice NumPy i CuPy oraz tensory, wektor AP jako `numpy.ndarray` na CPU, IoU równe progowi daje TP niezależnie od typu danych, CorpusBLEU przy remisie długości wybiera krótszą referencję | definicja VOC odtworzona w teście, reguła długości referencji z nltk i sacreBLEU | K-625–K-628 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.7 | F | Metryki w `Trainer`: historia, pasek postępu, `logs` callbacków, `evaluate` | sklearn na predykcjach z tych samych partii | — | Codex · high, C: Claude Code · high |
| F4.7a | T+N | Po F4.7 (Z-151): metryki F4.6 z samym `compute` zbierają statystyki wystarczające, więc `value()` po nierównych partiach równa się wynikowi na całym zbiorze (CorpusBLEU, CorpusRougeL obu wariantów, Perplexity, SSIM, FID, InceptionScore), także w `Trainer`. `InceptionScore.update` bez celów. Zakres BLEU, RougeL i BoxIoU (D-125) | `compute` na połączonych danych, torch (`cross_entropy`), scipy (`sqrtm`), wzory z publikacji | K-629, K-630 | Codex · high, C: Claude Code · high (opcjonalny) |
| F4.7b | T+N | Po F4.7a (Z-150, Z-152): SSIM liczy filtr Gaussa w module tablic obrazu, więc CuPy przy aktywnym CPU i NumPy przy aktywnym GPU dają wynik jak przy zgodnym urządzeniu. Test regresji mAP z wejściami NumPy przy aktywnym GPU | `scipy.ndimage.gaussian_filter` z testów F4.6 i F4.7a, wynik na CPU w float64 | K-631 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.7c | T+N | Po F4.7b (Z-154): InceptionScoreSplit liczy w module tablic logitów, więc CuPy i `Tensor` na GPU przy aktywnym CPU oraz NumPy przy aktywnym GPU dają w `compute` i `update`/`value` wynik jak przy zgodnym urządzeniu. Stan i wektor wyników podziałów na CPU (D-125) | Inception Score (Salimans i in., 2016) z `test_inception`, wynik na CPU w float64 | K-633 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.8 | T, N | Zamrażanie: `requires_grad` zgodne z masterem, `zero_grad`, polityki FreezeManager, FreezeManager jako callback | pętla torch z `requires_grad_(False)` | K-590, K-591, K-632 | T: Codex · high, N: Codex · xhigh, C: Claude Code · xhigh |
| F4.8a | T+N | Po przeglądzie F4.8N-C (Z-155, D-134): `Trainer` inicjalizuje leniwe warstwy przed `on_train_start` bez zmiany RNG i statystyk, więc FreezeManager działa od epoki 0. Wykrywanie NaN/Inf, przycinanie, szum i statystyki gradientów, sprawdzenie AMP i `LRFinder` pomijają zamrożone parametry. Granice kilku argumentów w jednym `add` i walidacja epok | pętla torch z `requires_grad_(False)` i `clip_grad_norm_`, odczyt D-134 odtworzony w teście | K-634, K-635, K-636 | Codex · high, C: Claude Code · high (opcjonalny) |
| F4.9 | T, N | Regularyzatory aktywacji (D-127) | kara w torch na wyjściu warstwy | K-398 | Codex · high, C: Claude Code · high |
| F4.9a | T+N | Po przeglądzie F4.9N-C (Z-157, D-136 pkt 1–2): kara aktywacji warstwy wewnątrz segmentu `checkpoint` daje `NotImplementedError` zamiast cichego pominięcia, a rekalkulacja nie dodaje kary. `LRFinder` odrzuca stare kary, dodaje kary partii do straty przed `_check_loss` i `scale_loss` i sprząta po przerwaniu | pętla torch ze stratą + karą na wyjściu warstwy, SGD z harmonogramem LR przeglądu | K-637, K-638 | Codex · high, C: Claude Code · high (opcjonalny) |
| F4.9b | T+N | Po przeglądzie F4.9N-C (Z-158, D-136 pkt 3–5): `ModuleList` liczy własną karę aktywacji przez `BaseLayer.__call__` i zapisuje jej stan, `FisherLogit` liczy na urządzeniu wyjścia, kara aktywacji jako `regularizer` warstwy albo parametru daje `TypeError` na starcie `Trainer.train` także bez globalnej kary wag | kara w torch na wyjściu kontenera, wzór λ·Σ p(1 − p) w float64, D-127 | K-639, K-642, K-643 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.9c | T+N | Po przeglądzie F4.9N-C (Z-159, D-136 pkt 6–7): drugi forward `Noise` w trybie `consistency` nie zbiera kar potomków i powtarza wywołanie z tymi samymi pozostałymi argumentami, a gdy nie da się go powtórzyć, zgłasza czytelny błąd | λ·mean((f(x + σε) − f(x))²) w torch z tym samym ε, σ = 0 daje karę 0 | K-640, K-641 | Codex · high, C: Claude Code · high (opcjonalny) |
| F4.10 | S | Pomiar AMP (Z-095) i benchmark CPU vs GPU, skrypt `scripts/benchmark.py` | profil CuPy, zdarzenia CUDA | — | Codex · high · pod RTX 4090 |
| F4.10a | T+N | Po F4.10 (Z-162 pkt 1, D-137 pkt 1): sumy z rozproszeniem (`add.at`) do bufora float16 liczą w typie mastera i rzutują raz na końcu: backward `slice` z tablicą indeksów (`Embedding` pod AMP), `gather`, `pad`, `repeat`, col2im (1D–3D i transpozycje), `_linear_resize`. 4096 razy gradient 1 na jednym wierszu daje 4096, a nie 2048 | suma w float64 (torch `index_add_`), `scripts/benchmark.py --ops embedding` przed i po | K-645 | Codex · high · pod RTX 4090 do pomiaru (bez poda GTX 1060), C: Claude Code · high (opcjonalny) |
| F4.10b | S+N | Po F4.10 (D-138): drobne przyspieszenia bez zmiany wyników. Wątki BLAS na podzie według limitu cgroup (Z-163), sześcian w GELU bez ogólnego `power` na CPU, kąty rotary i maska przyczynowa z bufora zamiast liczenia w każdym forwardzie | torch (`gelu(approximate="tanh")`, attention z rotary), wynik identyczny z obliczonym bez bufora, `scripts/benchmark.py` przed i po | — | Codex · high · pod RTX 4090 do pomiaru (bez poda GTX 1060 i CPU), C: Claude Code · high (opcjonalny) |
| F4.10c | T+N | Po F4.10b (K-646, D-138): krok `Trainer` bez synchronizacji na każdy parametr (jedna kontrola skończoności i jedna norma na krok w `GradientProcessor` i w skalerze AMP); rzutowania AMP zmierzone na krok, zbędne usunięte bez zmiany polityki `FP16_SAFE`; w docstringach AMP opis, kiedy daje zysk | torch (krok z AMP i bez, `GradScaler`), licznik odczytów na host, `scripts/benchmark.py --profile` | K-646 | Codex · xhigh · pod RTX 4090 (bez poda GTX 1060), C: Claude Code · high (zalecany) |
| F4.10c2 | T+N | Po F4.10c (Z-166, D-138): rdzeń nie kopiuje tablic bez potrzeby. `astype(..., copy=False)` na wejściach operacji, wyniki operacji opakowane w `Tensor` bez kopii (konstruktor publiczny i operacje zwracające widok nadal kopiują), backward `log_softmax` i `max`/`min` bez float64 | `shares_memory`, wyniki bitowo jak przed zmianą, torch (remisy w `max`), `scripts/benchmark.py` z `--casts` i `m3l` | — | Codex · xhigh · pod RTX 4090 (bez poda GTX 1060), C: Claude Code · high (zalecany) |
| F4.10d | T+N | Po F4.10c2 (D-138): im2col i col2im 1D–3D, grupowane i transponowane, jako pętla po przesunięciach jądra (wycinki z krokiem) zamiast tablic indeksów liczonych w każdym wywołaniu i `add.at` po każdym elemencie | torch `unfold`/`fold`, `conv1d`–`conv3d` i `conv_transpose1d`–`3d` z backwardem, `check_grad` w float64, `scripts/benchmark.py` | — | Codex · xhigh · pod RTX 4090 (bez poda GTX 1060), C: Claude Code · high (zalecany) |
| F4.10d2 | T+N | Po F4.10d (Z-171, Z-172, D-138): kopia tablicy po `transpose` na CPU po 8 próbek zamiast w kolejności wyniku (gradient w `reshape`, wynik `transpose`), bo przy kroku będącym potęgą dwójki próbki wypierają się nawzajem z cache. Porządki po F4.10d: usunięcie nieużywanego `_scatter_add_flat`, opisy ponawiania im2col i `CastCounter` | wyniki bitowo jak przed zmianą, torch, `scripts/benchmark.py --device cpu` | — | Codex · high · pod RTX 4090 (CPU poda; bez poda CPU lokalny), C: Claude Code · high (opcjonalny) |
| F4.10e | T+N | Po F4.10d2 (D-138): mniej kerneli w gorących miejscach. Krok `Adam` w miejscu z korekcją obciążenia jako liczbą Pythona, LayerNorm i BatchNorm z jednym węzłem autogradu i analitycznym backwardem. Osobno K-649 (Z-169): `slice`, `where`, `clip` i `repeat` kopiują tablicę indeksu, maski, granic i powtórzeń | torch (`Adam`, `layer_norm`, `BatchNorm1d`–`3d` z running stats), `check_grad` w float64, `scripts/benchmark.py`; K-649: gradient bez zmiany tablicy po forwardzie | — | Codex · xhigh · pod RTX 4090 (bez poda GTX 1060), C: Claude Code · high (zalecany) |
| F4.10f | T+N | Po F4.10e (Z-173, D-138): im2col i col2im 1D–3D przestawiają oś próbek raz na wywołanie, a nie w każdym przesunięciu jądra. im2col wycina okna z ciągłej kopii (C, …, N), col2im sumuje w takim buforze i przestawia osie na końcu. Na CPU usuwa to konflikt cache w pierwszym `MaxPool2D` (ok. 156 z 486 ms kroku M2) | wyniki bitowo jak przed zmianą, torch `unfold`/`fold`, `max_pool2d`, `conv1d`–`conv3d` i `conv_transpose1d`–`3d`, `scripts/benchmark.py` na CPU i GPU | — | Codex · high · pod RTX 4090 (CPU poda i GPU; bez poda CPU lokalny i GTX 1060), C: Claude Code · high (zalecany) |
| F4.10g | T+N | Po F4.10f (Z-175, Z-177, Z-178, Z-179, D-138): 13 optymalizatorów z dawnym wzorcem Adama (`AdaBound`, `AdamW`, `Adan`, `AdaNorm`, `LAMB`, `Nadam`, `QHAdam`, `QHAdamW`, `RAdam`, `RAdamW`, `Ranger`, `Ranger21`, `Shampoo`): bufory w miejscu, hiperparametry i korekcje jako liczby Pythona. Osobno K-650: `transpose`, `pad`, `flip`, `roll` i `tile` nie czytają w backwardzie listy użytkownika. Osobno K-651: `gather`, `scatter`, `nll_loss` i `cross_entropy` nie czytają w backwardzie tensora indeksu ani etykiet użytkownika. Osobno docstring `_col2im_batched` o pamięci col2im (Z-179) | torch (`AdamW`, `NAdam`, `RAdam`) i niezależne wzorce z testów optymalizatorów, stan po zapisie i odczycie, pomiar kroku każdej klasy | K-650, K-651, K-652 | Codex · high · pod RTX 4090 (bez poda GTX 1060), C: Claude Code · high (zalecany) |
| F4.11 | R | Punkt kontrolny F4 → rozpisanie F5 | | | Claude Code · xhigh |

**Zależności:** F4.0 przed F4.1 (krótszy STATUS.md dla wszystkich dalszych zadań). F4.1 → F4.1a → F4.2 → F4.3 (stan modułu, historii i kar w pliku). F4.3 → F4.3a → F4.4 (ModelCheckpoint wznawia przez stan RNG z F4.3), F4.4 → F4.4a → F4.7 (metryki trafiają do EarlyStopping i ModelCheckpoint), F4.4 → F4.8 (protokół callbacków).
F4.7 → F4.7a (wyniki metryk F4.6 w `Trainer`), F4.7a przed F4.8 (Z-151 pilna) i przed F4.11.
F4.7a → F4.7b (SSIM po F4.7a). F4.7b nie zależy od F4.8 i może iść w dowolnym momencie przed F4.11.
F4.7b → F4.7c (ten sam wzorzec urządzenia danych, testy obok testów F4.7b). F4.7c nie zależy od F4.8 ani F4.9 i może iść w dowolnym momencie przed F4.11.
F4.8 → F4.8a (FreezeManager i zamrażanie po F4.8N). F4.8a idzie przed F4.9 (Z-155 pilna) i przed F4.11.
F4.9 → F4.9a → F4.9b → F4.9c, wszystkie przed F4.11. Kolejno, bo zmieniają te same pliki (`nn/layers/base_layer.py`, `nn/container.py`), a F4.9c sprawdza `Noise`
także na `ModuleList` po F4.9b. Nie zależą od F4.10, więc mogą iść przed nim, gdy nie ma poda.
F4.4b zależy tylko od F4.1 i może iść w dowolnym momencie przed F4.11.
F4.5 → F4.6 (kontrakt `BaseMetric`) → F4.6a → F4.7 (mAP i CorpusBLEU w `Trainer`). F4.9 zależy tylko od F4.1 i może iść wcześniej, gdy inne zadanie utknie. F4.10 można uruchomić w dowolnym
momencie, gdy jest pod. F4.10 → F4.10a (K-645, D-137) → F4.10b → F4.10c → F4.10c2 (Z-166) → F4.10d → F4.10d2 (Z-171, Z-172) → F4.10e → F4.10f (Z-173) → F4.10g (Z-175, Z-177, Z-178, Z-179) (optymalizacje, D-138), wszystkie przed F4.11.
F4.10f jest zakończone i sprawdzone (F4.10f-C), a F4.10g pkt 6 opisuje w docstringu pamięć jego wersji col2im.
Kolejno, bo każde mierzy stan „przed” na kodzie po poprzednim, a F4.10d przepisuje col2im, które zmienia F4.10a. Bez poda zmiany, testy i pomiar idą na GTX 1060 i CPU,
a brakujące przebiegi RTX 4090 trafiają do STATUS.md.

**Kryterium ukończenia fazy:** model, optymalizator i trening zapisane do pliku i wczytane w nowym procesie dają ten sam dalszy trening na CPU i GPU.
Callbacki, metryki i FreezeManager działają w `Trainer`. K z tabeli są zamknięte. Callbacki, metryki, FreezeManager i logi mają w STATUS.md §3 co najmniej L2.

Pomiar AMP (Z-095) w F4.10: w F3.27 obecny i stary kod na tym samym podzie dały ten sam czas (±3%). Wolniejsze wyniki AMP względem F3.6 i F3.13 wynikały z hosta.
AMP wydłuża krok M3 o ok. 57% (49,95 wobec 31,91 ms) i epokę M2 o ok. 6% (13,3 wobec 12,5 s). Wynik pomiaru wybiera optymalizacje dla F8.
Wynik F4.10: ok. 80% spowolnienia M3 to sumy atomowe w float16 w backwardzie `Embedding` (K-645, F4.10a), reszta to narzut hosta. Optymalizacje z pomiaru: F4.10b–F4.10e (D-138, kolejność z D-137 pkt 2).

### F5 — Klasyczne ML

Zadania w kolejności wykonania. „T, N” to dwie sesje i dwa osobne commity, „T+N” jedna sesja i dwa commity. Kontrakt fazy to D-139 (`ml`), a K-656 naprawia się według D-140.
Zasady procesu z punktu kontrolnego F4: D-141. K-656–K-674 opisuje docs/archive/F5.md, a wyniki sondy STATUS.md („Punkt kontrolny F4”). Wyrocznia: scikit-learn na danych syntetycznych
i iris, wine, diabetes z `sklearn.datasets` (tylko w testach).

| ID | Typ | Zakres | Wyrocznia | K | Agent · effort |
|---|---|---|---|---|---|
| F5.0 | S | Archiwum F4: zamknięte wpisy F4 z STATUS.md i prompty F4 z PLAN.md §6 bez zmian do `docs/archive/F4.md`. Osobny commit: `pytest-xdist` w zależnościach `dev` (Z-186) | wiersze przeniesione 1:1 (skrypt porównujący), te same liczby testów z xdist i bez | — | Codex · medium |
| F5.1 | T+N | `core/tensor/ops.py`: hook etykiet w `nll_loss`, listy i tablice jako osie redukcji i przesunięcia `roll` (Z-181, Z-182) | ten sam wynik i gradient co dla krotki, torch | K-653, K-654, K-655, K-675 | wykonał Claude Code, C: Codex · high (razem z F5.1a) |
| F5.1a | T+N | `Tensor.var` i pozostałe metody `Tensor` wobec `ops`. Te same typy osi na CPU i GPU w `softmax`, `log_softmax`, `renorm`, `flip`, `squeeze`, `argmax`, `argmin` (Z-188, D-143) | `ops`, torch | K-676, K-677, K-678 | Claude Code · high, C: Codex · high (wspólny F5.1-C) |
| F5.1b | T+N | `core/tensor/ops.py`: `True` i `False` jako oś albo przesunięcie dają `TypeError`, oś jako tablica 0-d w `stack`, `sort`, `gather`, `tril`, `concatenate`, `repeat`, `flatten`, `split`, ułamkowe `repeats` (Z-190, D-145) | torch, ten sam wynik i gradient co dla liczby | K-681, K-682, K-683 | Claude Code · high, C: Codex · high |
| F5.2 | T+N | Zaległości F4 w `Trainer`: losowanie wag leniwych warstw, scheduler przypisany po utworzeniu `Trainer`, `GradientProcessor` z modelem na CPU i GPU, kara w zagnieżdżonym `checkpoint` (Z-160), przykład 02 (Z-183). Osobny commit: `Tensor.reshape`, `Tensor.transpose`, `Tensor.all` i `Tensor.any` (Z-189, D-144, D-146) oraz typy argumentów `expand_dims`, `unsqueeze` i `split` (Z-192, D-148). Osobny commit: liczby i tablice 0-d czytane w backwardzie oraz `True` w `tile`, `pad`, `transpose` i `upsample` (Z-193, D-149) | niezależność losowań, pętla torch, przebieg z jawną inicjalizacją | K-647, K-656, K-657, K-679, K-680, K-684, K-685, K-686, K-687, K-688 | Codex · xhigh, C: Claude Code · high (razem z zaległym F4.8a-C) |
| F5.2a | T+N | `Trainer`: scheduler przypisany w trakcie `train()` działa od najbliższej epoki, także na warstwach i parametrach głowic DeepSupervision. `core/tensor/ops.py`: `epsilon` jako tablica jednoelementowa w `log_softmax`, ułamkowe granice wycinka na GPU (Z-196, D-151) | wzory schedulerów, pętla torch, ten sam wynik na CPU i GPU | K-690, K-691, K-692, K-693 | Codex · high, C: Claude Code · high |
| F5.3 | T, N | Kontrakt D-139 w `ml/base.py` i `preprocessing` | `sklearn.preprocessing`, `sklearn.impute`, `sklearn.metrics` | K-658, K-659, K-660, K-697, K-698, K-699, K-700 | Codex · high, C: Claude Code · high |
| F5.4 | T, N | `linear`: pięć estymatorów, AMP w `LogisticRegression` (Z-051). Osobny commit w `ml/base.py`: średnia kolumn dla milionów próbek i model na innym urządzeniu (Z-199, Z-200, D-154). Drugi osobny commit: `score` i `fit_transform` w `ml/base.py` oraz skalery (Z-201, D-155) | `sklearn.linear_model`, `sklearn.preprocessing`, NumPy w float64 | K-426, K-661, K-662, K-663, K-701–K-708, K-711, K-712 (LogisticRegression), K-713, K-714 | Codex · high, C: Claude Code · high |
| F5.4a | T+N | `linear`: `eps` względne wobec skali cechy i precyzji typu, także dla kolumn liniowo zależnych (Z-205, D-158), `tol` niezależne od jednostek w Lasso i ElasticNet, strata LogisticRegression pod AMP w pełnej precyzji (Z-206, D-159) | `sklearn.linear_model` na danych bez skali, przebieg bez AMP | K-715, K-716, K-717, K-718 | Codex · high, bez osobnego C |
| F5.5 | T, N | `tree`: podziały, `sample_weight`, `max_features` na podział, predykcja bez pętli po próbkach | `sklearn.tree` | K-664, K-665, K-720, K-721 | Codex · high, C: Claude Code · high |
| F5.6 | T, N | `ensemble`: lasy, AdaBoost, gradient boosting | `sklearn.ensemble`, wzory SAMME i AdaBoost.R2 | K-666, K-667, K-668, K-669, K-722, K-723, K-724, K-726 | Codex · high, C: Claude Code · high |
| F5.7 | T, N | `svm`, `naive_bayes`, `neighbors`. Osobny commit w `ml/ensemble`: dokładność klasy 1 w GradientBoostingClassifier i stop SAMME w float32 (Z-212, D-165) | `sklearn.svm`, `sklearn.naive_bayes`, `sklearn.neighbors`, zamiana klas (K-727) | K-670, K-671 (KNN), K-710, K-712 (MultinomialNB), K-727, K-728, K-729 (Z-213, D-166) | Codex · high, C: Claude Code · high (opcjonalny) |
| F5.8 | T, N | `cluster`, `decomp` | `sklearn.cluster`, `sklearn.mixture`, `sklearn.decomposition`, `LinearDiscriminantAnalysis` | K-224, K-671 (`KMeans`), K-672, K-673, K-700 (średnie), K-730–K-732 | Codex · high, C: Claude Code · high |
| F5.9 | T+N | `recommender`: SGD na mini-partiach | pętla NumPy w float64 | K-674, K-705 (identyfikatory), K-709 | Codex · high, C: Claude Code · high (opcjonalny) |
| F5.10 | R (na początku T+N dla K-733–K-736 i Z-219) | Punkt kontrolny F5 i M4 → rozpisanie F6 | | K-733 (Z-216, D-169), K-734–K-736 (Z-217, D-170), domyślne `n_epochs=30` w `recommender` (Z-219, D-172) | Claude Code · xhigh |

**Zależności:** F5.0 pierwsze (krótszy STATUS.md i szybszy `pytest`). F5.1 → F5.1a (`_integers`, `_reduction_axis`) → wspólny przegląd F5.1-C. F5.1 i F5.2 nie zależą od siebie ani od `ml/`, ale idą przed nim, bo zamykają F4. F5.1a idzie przed F5.2, żeby `main` nie dostał niedziałającego `Tensor.var`. Po F5.2 i F5.2-C właściciel decyduje o merge
`rework` → `main` (D-141). F5.2a idzie przed F5.3, ale merge nie musi na nie czekać (D-151). F5.3 → wszystkie dalsze (wspólne kontrole wejścia i `_encode_labels`). F5.5 → F5.6 (`sample_weight` i `max_features` drzew). F5.4N → F5.5–F5.9 (poprawki `ml/base.py`: `_column_mean`, `_check_fitted`, `score`, `fit_transform`, D-154, D-155). F5.4a idzie po F5.4N-C (te same pliki) i przed F5.5, ale żadne zadanie od niej nie zależy (D-158). F5.7, F5.8 i F5.9 nie zależą od F5.5 i F5.6.

**Kryterium ukończenia fazy (M4):** każdy estymator z `ml/` ma testy wobec scikit-learn albo wzoru z publikacji i spełnia D-139 na CPU i GPU. K z tabeli są zamknięte, a `ml/` ma w STATUS.md §3
co najmniej L2. Domyślny `pytest` mieści się w 2 min.

### F6 — Dane

Zadania w kolejności wykonania. „T, N” to dwie sesje i dwa osobne commity, „T+N” jedna sesja i dwa commity. Kontrakt fazy to D-173 (`data/` i `tokenizer/`), a kontrolę wag w `ml/` opisuje D-174.
Wyniki sondy i pomiary opisuje STATUS.md („Punkt kontrolny F5”, K-737–K-762 w §6).

| ID | Typ | Zakres | Wyrocznia | K | Agent · effort |
|---|---|---|---|---|---|
| F6.0 | S | Archiwum F5: zamknięte wpisy F5 z STATUS.md i prompty F5 z PLAN.md §6 bez zmian do `docs/archive/F5.md` (Z-223) | wiersze przeniesione 1:1 (skrypt porównujący) | — | Codex · medium |
| F6.0a | F | Uzupełnienie zamkniętych faz (D-176): `ignore_index` i `label_smoothing` w `CrossEntropy`, `feature_importances_` w `ml/tree` i `ml/ensemble`, metryka `ConfusionMatrix`, `ops.sin` i `ops.cos`, `DBSCAN`, `MaxPool1D` i `AveragePool1D`. Osobny commit na każdą część | torch, scikit-learn, gradient numeryczny | — | Codex · high, C: Claude Code · high |
| F6.1 | T+N | `ml`: `fit` z nieskończonym stanem modelu daje ValueError (Z-220, D-174). Osobna para commitów: ważności cech drzewa regresji przy dużej średniej y w float32 (Z-225, D-177) | stan po `fit` sprawdzony w teście, scikit-learn dla przypadków poprawnych, niezmienność ważności przy przesunięciu y | K-719, K-763 | Codex · high, C: Claude Code · high |
| F6.1a | T+N | `ml`: złe wyniki mimo skończonego stanu i poprawki po F6.1 (Z-229, D-179): GaussianMixture z `max_iter=0`, LDA, KNN, LinearSVC, LinearRegression i Ridge dla skrajnych cech, LogisticRegression pod AMP i po wyjątku, MultinomialNB z `alpha=0` | scikit-learn w float64, przebieg w float64 | K-770–K-777 | Codex · high, bez osobnego C |
| F6.2 | T+N | `tokenizer`: EM w Unigram bez zaniku małych prawdopodobieństw, scalanie BPE wewnątrz kawałków wzorca, stan przed treningiem | suma po wszystkich segmentacjach, obliczenia ręczne, własna prosta pętla BPE | K-737–K-740, K-762 | Codex · high, C: Claude Code · high |
| F6.3 | T+N | `data/dataloader`: podziały i `compute_channel_mean_std` | `sklearn.model_selection`, NumPy w float64 | K-741–K-744, K-761 | Codex · high, C: Claude Code · high (opcjonalny) |
| F6.4 | T, N | `data/dataloader`: zbiory, collate, `DataLoader`, pobieranie całej partii naraz (Z-191). Osobny commit: extra `data` w `pyproject.toml` (D-059) | obliczenia ręczne, własne składanie partii w NumPy, własności | K-745–K-748, K-787–K-809 | Codex · high, C: Claude Code · high |
| F6.5 | T, N | `data/augmentation`: `base.py`, obrazy, `mixup_batch` i `cutmix_batch`, zdjęcia z dysku na GPU | torch (`grid_sample`, `conv2d`), wzory, własności | K-750–K-753, K-755 (obrazy), K-757, K-816–K-828 (Z-240, D-188) | Codex · high, C: Claude Code · high |
| F6.6 | T+N | `data/augmentation`: szeregi czasowe, tabele, tekst. Osobne commity w `image.py`: błędy z F6.5N-C (Z-241, D-189) | wzory, NumPy, własności | K-749, K-754, K-755 (szeregi i tabele), K-756, K-829–K-833, K-835–K-851 | Codex · high, C: Claude Code · high (opcjonalny) |
| F6.6a | F | Miękkie etykiety w kształcie logitów w `ops.cross_entropy` i `CrossEntropy`, żeby działały z mixup i cutmix (Z-242, D-189). Osobny commit: dwa nieużywane pomocniki w `data/augmentation/utils.py` (Z-244, D-193) | `torch.nn.functional.cross_entropy` | K-834 | Codex · high, C: Claude Code · high (opcjonalny) |
| F6.6b | T+N | `tokenizer`: tokeny specjalne w Unigram (Z-231, D-181), błędy z F6.2-C i szybsze kodowanie BPE (Z-232, Z-233, D-182). `data/dataloader`: napisy NumPy w `DictDataset` i błędy z F6.4N-C (Z-237, Z-238, D-185, D-187), szybsza zwykła ścieżka `DataLoader` (Z-239, D-187) | wyliczenie segmentacji, pętla BPE, partie sprzed zmiany, własności | K-780–K-784, K-810–K-815 | Codex · high, C: Claude Code · high (opcjonalny) |
| F6.7 | T, N | `data/synthetic`: 34 generatory i podział interakcji | definicja generatora, `sklearn.datasets.make_*` tam, gdzie jest odpowiednik, zgodność etykiet z danymi | K-030, K-225, K-227–K-229, K-758, K-759, K-853–K-865 | Codex · high, C: Claude Code · high |
| F6.7S | S | `scripts/devtools.py` — zatrzymanie procesów na Windows | test odmowy taskkill i rzeczywisty timeout w piaskownicy | K-872, Z-249 | Codex · high |
| F6.7a | T+N | `data/synthetic` — przypadki brzegowe i pamięć | rozkład warunkowy QA, geometria, piksele, wzory i walidacja | K-866–K-871, Z-247, Z-248 | Codex · high, C: Claude Code · high |
| F6.8 | T, N | `data/datasets`: loadery na lokalnych plikach, MD5, cache, adresy, formaty, `WordNetSynonyms` | małe pliki utworzone w teście, `sklearn.datasets` dla zbiorów z pakietu | K-059, K-442, K-760, Z-059, Z-077, w F6.8N także komunikaty Pillow (Z-251, D-200) i K-873–K-875 (Z-250) | Codex · high, C: Claude Code · high (opcjonalny) |
| F6.9 | R | Punkt kontrolny F6 → rozpisanie F7 | | | Claude Code · xhigh |

**Zależności:** F6.0 pierwsze (krótszy STATUS.md). F6.0a → F6.1 (te same estymatory `ml`, a test kompletności w F6.1 obejmuje `DBSCAN`). F6.1 → F6.1a (te same pliki, K-770 i K-771 dotyczą F6.1). F6.1a idzie przed F6.2 (D-179), ale F6.2 i dalsze zadania od niej nie zależą. F6.3 → F6.4 (te same pliki `utils.py`, statystyki w `DataLoader`). F6.4 → F6.5 (`ApplyToXY`, extra `data` z Pillow). F6.5 → F6.6 (losowanie na hoście w `data/augmentation/utils.py`). F6.6 → F6.6a (docstringi wszystkich funkcji mixup). F6.6b nie zależy od F6.6 ani F6.6a (D-190) i może iść wcześniej, np. gdy przeszkadza regresja K-811.
F6.7 i F6.8 nie zależą od F6.3–F6.6b.
Po F6.7N-C kolejność to F6.7S → F6.7a → F6.8. F6.7S zabezpiecza kontrolę czułości i pełne testy przed zawieszeniem (K-872).

**Kryterium ukończenia fazy:** każda publiczna klasa i funkcja z `data/` i `tokenizer/` ma test wobec wyroczni albo własności i spełnia D-173 na CPU i GPU. K z tabeli są zamknięte, a `data/` i `tokenizer/` mają w STATUS.md §3 co najmniej L2.
`pytest -n 4 --dist loadfile` mieści się w 2 min (D-175).

### F7 — Zoo modeli i rzeczy zaawansowane

Zadania w kolejności wykonania. „T, N” to dwie sesje i dwa osobne commity, „T+N” jedna sesja i dwa commity. Kontrakt fazy to D-203 (modele zoo, `generate`, zamrażanie, straty), a odpowiedzi właściciela i zasady procesu opisuje D-204.
Wyniki sondy, liczby parametrów i pomiary opisuje STATUS.md („Punkt kontrolny F6”, K-887–K-910 w §6). Wzorcowe liczby parametrów podają prompty w §6.

| ID | Typ | Zakres | Wyrocznia | K i Z | Agent · effort |
|---|---|---|---|---|---|
| F7.0 | S | Archiwum F6: zamknięte wpisy F6 z STATUS.md i prompty F6 z PLAN.md §6 bez zmian do `docs/archive/F6.md`. Osobny commit: najdłuższe testy z `tests/scripts` dostają marker `slow` (Z-252) | wiersze przeniesione 1:1 (skrypt porównujący), czas zestawu CPU | Z-252 | Codex · medium |
| F7.0a | T+N | `data/datasets`: 20 Newsgroups nie pobiera się przez zły MD5, sprawdzenie sum pozostałych dużych plików | suma pełnego pobrania, suma ze scikit-learn | K-887 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.1 | T+N | `Trainer`: kolejność schedulerów, ręczna rejestracja, głowica bez `modules()` (D-152) | wzory LR, przebieg bez zapisu stanu, pętla torch | K-694–K-696, Z-197 | Codex · xhigh, C: Claude Code · high |
| F7.2 | T+N | `Trainer`, `accuracy` i metryki: pominięte pozycje, oś klas na końcu, średnia ważona liczbą liczonych pozycji (D-176) | `torch` CrossEntropy na całej epoce naraz, scikit-learn | K-909 | Codex · high, C: Claude Code · high |
| F7.3 | F | EMA wag modelu jako callback w `train/callbacks/` (D-176) | `torch.optim.swa_utils.AveragedModel` | — | Codex · high, C: Claude Code · high |
| F7.4 | T+N | Wspólne części Transformera: `bias`, `RMSNorm`, SwiGLU, głowa bez dodatkowej warstwy, bias projekcji łatek, maska przyczynowa z bufora | torch, liczby parametrów, M3 bitowo bez zmian | K-888, K-908 (attention, łatki), K-525 (argument), Z-165 | Codex · xhigh, C: Claude Code · high |
| F7.5 | T+N | ResNet, ResNeXt, RegNet | liczby parametrów i kształty z torchvision, bloki wobec torch | K-233, K-304, K-490–K-494, K-907, Z-101 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.6 | F | `ceil_mode` w poolingu, `kernel_5x5` w Inception V1, GoogLeNet według torchvision (D-103) | torch, 6 624 904 parametrów | K-502–K-504, Z-104 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.7 | T+N | EfficientNet, ConvNeXt, MobileNetV2, VGG, AlexNet | liczby parametrów z torchvision, bloki wobec torch | K-546, K-906, K-908 (ConvNeXt), Z-118 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.8 | T+N | ViT-B/16, DeiT, Swin | liczby parametrów z torchvision i timm, blok wobec torch | K-035, K-525, K-527, K-528, K-908 (ViT, DeiT), K-910 (vision), Z-107, Z-108 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.9 | T, N | GPT-2, LLaMA, BERT, T5 i jedno wspólne `generate` | torch, liczby parametrów, generowanie bez cache | K-269, K-417, K-470, K-648, K-888–K-890, K-909 (wyjście), K-910 (`Embedding`), Z-087 | Codex · high, C: Claude Code · high |
| F7.10 | R | Krótki punkt kontrolny w środku fazy: ResNet-18 na CIFAR-10 i mały GPT-2 do L3, zaległe M2, M3 i pełne `pytest -m gpu`, pomiary Z-170 i Z-176 | progi L3 z promptu | Z-170, Z-176 | Claude Code · xhigh, pod RTX 4090 |
| F7.11 | T+N | U-Net i DeepLabV3+ | kształty, torch dla bloków, IoU na danych syntetycznych | K-901 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.12 | T+N | DDPM: harmonogram, średnia rozkładu a posteriori, próbkowanie, trening 2D z EMA | wzory z publikacji, rozkład próbek | K-902, K-903 | Codex · high, C: Claude Code · high |
| F7.13 | T, N | GAN: modele, `GAN.step`, EMA, AMP, kary drugiego rzędu jako `NotImplementedError` | pętla torch, mieszanina gaussów | K-255, K-256, K-894–K-897, Z-066 | Codex · high, C: Claude Code · high |
| F7.14 | T+N | Detekcja: ramki, NMS i cele na hoście, `YOLOLoss`, YOLOv3 | wzory, prosta pętla NMS, torch BCE z logitami | K-891, Z-191 | Codex · high, C: Claude Code · high |
| F7.15 | T, N | Faster R-CNN: kotwice, RPN, `RoIAlign` z gradientem, inferencja (trening w F8) | wzór RoIAlign, ręczne ramki, gradient numeryczny | K-892, K-893 | Codex · high, C: Claude Code · high |
| F7.16 | T, N | Finetuning: LoRA, BitFit, adaptery, prompty. Pomiar kroku z zamrożonym trzonem (D-126) | wzór LoRA, torch, niezmienność zamrożonych wag | K-898–K-900, Z-184 | Codex · high, C: Claude Code · high |
| F7.17 | T+N | CLIP, DINO, `ConvLSTMClassifier`, skrypty `examples/train_*.py` | torch, wzory z publikacji | K-026, K-904, K-905 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.18 | R | Punkt kontrolny F7 → rozpisanie F8 | | | Claude Code · xhigh, pod RTX 4090 |

**Zależności:** F7.0 pierwsze (krótszy STATUS.md i zapas czasu w zestawie CPU). F7.0a niezależne, po nim propozycja merge. F7.1 → F7.2 → F7.3 (ten sam `Trainer`), wszystkie przed zadaniami, które trenują przez `Trainer`.
F7.4 → F7.8 i F7.9 (wspólne bloki). F7.2 → F7.9 i F7.11 (padding, oś klas). F7.5 i F7.9 → F7.10 (modele trenowane na podzie). F7.3 → F7.12 i F7.13 (EMA). F7.11 → F7.12 (DDPM używa U-Net). F7.14 → F7.15 (NMS i kodowanie ramek). F7.8 → F7.17 (DINO i CLIP używają ViT).

**Kryterium ukończenia fazy:** każda publiczna klasa i funkcja z `lunarlearn.train.models`, `lunarlearn.train.finetuning` i `lunarlearn.nn.gans` tworzy się z domyślnymi argumentami albo z argumentami z docstringu, spełnia D-203 na CPU i GPU i ma test wobec wyroczni albo własności (co najmniej L1).
Liczba parametrów zgadza się z torchvision albo publikacją, a odstępstwo opisuje docstring. Do L3 dochodzą ResNet, mały GPT-2, U-Net, DDPM (dane 2D), GAN (mieszanina gaussów) i LoRA. K z tabeli są zamknięte.
`pytest -n 4 --dist loadfile` mieści się w 2 min (D-175).

### F8 — Nowe funkcje  *(szkic)*

Backlog z STATUS.md §7, każda funkcja jako zadanie F (TDD). Na początku dwukierunkowe RNN, LSTM i GRU (D-176), bo to największa luka w warstwach rekurencyjnych: wyrocznia `torch.nn.RNN`, `LSTM` i `GRU` z `bidirectional=True`, na szkielecie `RecurrentBase`. Na końcu: pochodne 2. rzędu (K-014) →
odmrożenie regularyzatorów, także `Contractive` (reszta K-398, D-127, podpis `activity_loss` z D-136 pkt 7: K-644, Z-161); kwantyzacja (odmrożenie, K-021).
Razem z D-008: pełna obsługa kar aktywacji wewnątrz segmentu `checkpoint` (D-136 pkt 1, wariant (b) z Z-157). Rekalkulacja dodaje gradient kary
do gradientu segmentu zamiast odkładać karę na listę, co wymaga zmiany `checkpoint`. Do tego czasu taka kara daje `NotImplementedError` (F4.9a).
Optymalizacje z pomiaru F4.10 (D-137 pkt 2, poz. 1–7) wykonują F4.10b–F4.10e jeszcze w F4 (D-138). W F8 zostaje D-126 (pomijanie gradientu zamrożonych wag,
M1–M3 nie mają zamrożonych parametrów, więc decyduje pomiar z F7, Z-184) oraz zadanie [PLAN] kerneli CUDA poniżej, z wyborem operacji według pomiaru po F4.10e. Każdy krok mierzy
`scripts/benchmark.py` przed i po: te same kształty, `--profile`, a na podzie `nsys`.
Do tego Z-180: `LAMB` i `AdaNorm` bez odczytu hosta na parametr. Warunki na normach (`w_norm > 0 and u_norm > 0`, `0 < norm < ema_norm`) to na RTX 4090 ok. 27% kroku przy 200 parametrach po 4k (6,6 z 26 ms i 6,5 z 24 ms, F4.10g).
Współczynnik liczyć na urządzeniu (`xp.where`), z tym samym wynikiem przy normie zero i na CPU. Zysk będzie mniejszy niż 27%, bo dochodzą małe kernele, a M1–M3 nie używają tych klas, więc o wdrożeniu decyduje pomiar kroku przed i po.
Do tego Z-211 (D-164): szybsze drzewa z `sample_weight` na GPU, `_find_best_split_block` w `ml/tree/base_decision_tree.py`. Dotyczy lasów z bootstrapem i AdaBoostClassifier. W RandomForestRegressor (GTX 1060, 300×10, `max_depth=6`)
węzeł kosztuje 2,67 ms z wagami wobec 1,93 ms przed F5.6N, gdy drzewa dostawały powielone próbki bez wag. Pomysł do sprawdzenia: wagi jako dodatkowy wiersz celów, żeby jedno wybranie według `order` i jedna suma skumulowana dały S i W razem.
Wyniki, remisy i kolejność losowań bez zmian. Blok `_BLOCK_SIZE` ma liczyć też ten wiersz. Zmierz `fit` na CPU i GPU, także dla większych danych. Zmiana zostaje według progów z AGENTS.md §6.1a, a bez zysku wystarczy zapis pomiaru.
Do tego Z-218 (D-171): losowanie k-means++ bez odczytu hosta, `_init_centers_kmeanspp` w `ml/cluster/kmeans.py`. Dziś każde centrum czyta hosta dwa razy (suma i `random.choice`). Zamiast tego suma skumulowana kwadratów odległości w float64 i `searchsorted(cdf, u·cdf[-1], side="right")`,
a przy sumie 0 równe prawdopodobieństwa przez `xp.where`. Próba na kopii: `fit` dla k = 50, 20 kroków, 2000×20, GTX 1060 115 → 82 ms, CPU bez zmian. Na CPU losowania zostają te same, na GPU przy tym samym ziarnie są inne (właściciel się zgodził, D-171).
Do tego Z-227 (D-177): `DBSCAN` na CPU, `_neighbor_blocks` w `ml/cluster/dbscan.py`. Każdy blok liczy (C²).sum od nowa, choć C się nie zmienia. Policzyć raz i podać do `_squared_distances` w `ml/base.py` jako argument opcjonalny.
Próba na kopii (i5-4460, float32): `fit` 8000×2 873 → 787 ms, 8000×20 629 → 537 ms, 4000×100 437 → 289 ms, GTX 1060 bez zmian, te same etykiety. Próg 20% z AGENTS.md §6.1a jest przekroczony tylko przy wielu cechach, a właściciel przyjął zmianę mimo to.
Przed optymalizacjami `core/` małe zadanie T+N dla K-764 (Z-226, D-177): gradient `mean` i `nll_loss` dla wejścia float16 z ponad 65 504 elementami poza `autocast` jest dziś zerem, bo liczba elementów staje się inf w float16. Dzielić w float32 (`_scatter_sum_dtype`), a wynik zostawić w typie wejścia.
Testy: 66 000 elementów, `mean`, `mean_squared_error`, `binary_cross_entropy`, `cross_entropy` i `nll_loss` wobec wzoru, CPU i `gpu`. Dla float32 i float64 wynik bitowo bez zmian i nie wolniej, bo z `mean` korzysta cała biblioteka.
W tym samym zadaniu, w osobnej parze commitów, K-852 (Z-245, D-194): `Tensor(x, dtype=x.dtype)` z danymi w obcej kolejności bajtów (np. `>f4` z pliku) zgłasza na GPU `ValueError`, więc zbiory z `to_tensor=True` też. `Tensor.__init__` ma zamieniać `dtype` na natywną kolejność bajtów, także na CPU, gdzie `Tensor` zostaje dziś w `>f4`.
Testy: `>f4`, `>i8` i `>c8` przez `Tensor` z `dtype` i bez oraz `ArrayDataset`, `PairedDataset` i `DictDataset` z `to_tensor=True` w `DataLoader`, CPU i `gpu`: wartości jak dla danych natywnych, a tablica użytkownika bez zmian. Dla typów natywnych tworzenie `Tensor` nie wolniejsze (`scripts/compare.py`), bo korzysta z niego cała biblioteka.
Jeśli wcześniej inne zadanie T+N albo N zmieni `core/tensor/tensor.py`, K-852 trafia do niego.
Osobne małe zadanie T+N dla skrajnych danych i przerwanego treningu po F6.1: K-766, K-767, K-769 (Z-228, D-178) i K-778 (Z-230, D-180), w dowolnym miejscu F8. Każdy numer to osobna para commitów. Wyniki na zwykłych danych bitowo bez zmian.
- K-766: `StandardScaler`, `Imputer`, `MinMaxScaler` i KNN w float32 kończą dziś `fit` z inf albo NaN dla cech bliskich końca zakresu (od ok. 3e37, `MinMaxScaler` od ok. 3e38). Średnią, która mieści się w zakresie, policzyć poprawnie (`_column_mean` w `ml/base.py`, `valid.mean()` w `imputer.py`), np. skalując kolumny potęgą dwójki, bo to nie zmienia zaokrągleń.
  Gdy wynik dalej się nie mieści, `ValueError` z `_check_finite_state` przed przypisaniem stanu. Przenieść te klasy w `tests/ml/test_nonfinite_state.py` z `WITHOUT_CHECK` do tabeli przypadków. Wyrocznia: scikit-learn w float64. Z `_column_mean` korzystają też `linear`, `cluster`, `decomp` i GaussianNB, więc zmierzyć ich `fit` przed i po.
- K-767: `GradientBoostingRegressor` z rozbieżnym treningiem (np. `learning_rate=1e3`) zgłasza dziś „y contains NaN, infinity…” z kontroli wejścia kolejnego drzewa. Komunikat ma wskazywać `learning_rate`, poprzedni model zostaje, bez nowego odczytu hosta na drzewo. `GradientBoostingClassifier` nie ma tego problemu (sprawdzone dla `learning_rate` od 1e3 do 1e38).
- K-769: FID na GPU, `_matrix_sqrt` w `train/metrics/utils.py`. Dla zerowej kowariancji `eigh` z cuSOLVER czyta niezainicjowaną pamięć. Przenieść `_eigh` z `ml/decomp/utils.py` do wspólnego miejsca poza `ml` i użyć w obu. FID wybiera `xp` według tablicy, a `_eigh` bierze dziś `backend.xp`, więc to też trzeba zmienić.
  Test musi sam zapełnić pamięć wartościami NaN, jak `test_constant_data_after_a_failed_computation`. Bez tego błąd nie wychodzi.
- K-778: `LogisticRegression` pod AMP. Wyjątek w środku kroku, np. z `optimizer.step`, omija `amp.update_scale()`, więc następny `fit` tego samego obiektu zgłasza `RuntimeError`. Zakończyć przerwany krok przez `amp.update_scale()`, gdy `fit` obsługuje wyjątek. Najpierw sprawdzić, czy nie zamyka to kroku AMP użytkownika, w którym wywołano `fit`. Test `gpu`: optymalizator, który zgłasza wyjątek w `step`, potem udany `fit` tego samego obiektu.

**Własne kernele CUDA dla wybranych operacji [PLAN]** (D-026). P: Claude Code · xhigh, E: Codex · xhigh.
Wymaga F1.8 (przełączanie CPU/GPU) i benchmarku z F4.

- *Cel:* przyspieszenie na GPU i materiał edukacyjny o optymalizacji na najniższym poziomie. Publiczne API
  bez zmian, a czytelna wersja NumPy/CuPy zostaje jako wersja podstawowa i punkt odniesienia w testach.
- *Wybór operacji według pomiarów,* nie popularności. Pomiar wstępny na uproszczonym kodzie CuPy (2026-12-11,
  GTX 1060, float32, bez autogradu i bez kodu biblioteki): GELU ~7× szybciej, krok Adama 512×512 ~5× szybciej,
  ReLU bez zysku (to już jeden kernel CuPy), softmax 128×10 ~3× szybciej, ale 65536×64 ~6× wolniej (jeden wątek
  na wiersz). Zysk daje łączenie wielu kroków w jedno przejście. Przed kernelami sprawdź tańsze
  poprawki: zbędne kopie `astype` w `elementwise_op`, aktywacje składane z wielu op-ów w `nn/activations/`.
  Pomiar F4.10 na kodzie biblioteki (RTX 4090, D-137): M3 zależy od hosta (kernele 12 z 30 ms kroku), M2 od im2col/col2im (15 z 20 ms kerneli).
  Kandydaci według udziału: col2im/im2col, krok Adama (21 kerneli na parametr), LayerNorm/BatchNorm, rotary. GELU nie występuje w M1–M3.
  Wersje bez własnych kerneli zrobiły F4.10b–F4.10g (D-138). Punktem odniesienia jest pomiar F4.11 (RTX 4090, `5ed66e7`): M2 10,12 ms, a M3 19,85 ms na krok bez AMP.
  Kolejność (Z-184, przyjęta w F4.11): 1) krok Adama jako jeden kernel, dziś 15 na parametr; optymalizator to ok. 14% kroku M2 i 16% M3 na hoście, więc to górna granica zysku; 2) LayerNorm i BatchNorm (ok. 17% kroku M2 i 9% M3 na hoście);
  3) im2col i col2im tylko dla dużych jąder. Zysk daje mniejsza liczba uruchomień, bo oba modele czekają głównie na hosta (kernele ok. 5 z 10 ms i 8 z 20 ms). ReLU i softmax zostają przykładami dydaktycznymi.
  Po F4.10d im2col i col2im to 1,3 z 5,5 ms kerneli M2, więc przy jądrze 3 zysk będzie mały. Kernel pomaga przy dużych jądrach (Z-170): F4.10d uruchamia jeden kernel
  na przesunięcie (ok. 7 µs hosta), np. jądro 11 na 1×3×32×32 to 0,84 ms wobec 0,18 ms przed F4.10d. Jeden kernel na całe im2col i jeden na col2im usuwa ten koszt.
  Tańsza opcja dla samego im2col to jedna kopia z widoku krokowego (`sliding_window_view`): 0,07 ms w tym przypadku, ale przy kształtach M2 z jądrem 3 jest wolniejsza
  od wycinków (0,19 wobec 0,13 ms), więc wymaga wyboru według rozmiaru jądra.
- *Zakres:* ReLU (najprostszy przykład), GELU (forward i backward, jeden węzeł autogradu), krok Adama,
  softmax (przykład, kiedy kernel szkodzi; w bibliotece tylko wersja szybsza od CuPy).
- *Do ustalenia w etapie P:* miejsce kodu (propozycja: `core/backend/kernels.py`), sposób wyboru wersji
  w op-ie, przełącznik, zachowanie przy AMP. Kernele kompilowane dopiero przy użyciu
  (`cupy.ElementwiseKernel`, w razie potrzeby `cupy.RawKernel`). Bez nowych zależności, a import bez CuPy ma działać.
- *Gotowe, gdy:* testy `gpu` porównują forward i backward każdego kernela z wersją podstawową i PyTorchem
  (float32 i float64), a `examples/` ma skrypt porównujący czasy CuPy → `cupy.fuse` → własny kernel.
Z fazy F7 (D-204): trening Faster R-CNN (dobór próbek RPN i głowicy, straty, `targets=`), który F7.15 zostawia jako `NotImplementedError`. Kary WGAN-GP i R1 w `nn/gans/utils.py` (K-894) po pochodnych 2. rzędu, razem z częścią K-255, której nie domknie F7.13.
O tym, czy D-126 (pomijanie gradientu zamrożonych wag) wchodzi do F8, decyduje pomiar z F7.16, a o kernelach im2col i normalizacjach pomiary z F7.10 (Z-170, Z-176).

### F9 — Portfolio  *(szkic)*

README (cel, architektura, przykład w stylu PyTorcha), dokumentacja API, przykłady/notebooki, tabela
wyników (dokładność i czas vs PyTorch), zmiana nazwy `epsilon`→`eps` jeśli wybrana, merge do `main`,
tag wersji. GitHub Actions z szybkimi testami CPU (D-128): przed publikacją, push wykonuje właściciel.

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
| W3 | po F3.22 (wymaga M2, M3, F3.18, F3.18a i F3.22); wymaga sesji T1–T3 (format 6 z 7 slotów, stan F3.14); status M3 według D-093; pod RTX 4090 | `cnn.cifar10-history`, `cnn.feature-maps`, `attention.trained-maps`, `transformer.samples`, `residual-inception.gradient-norms`, `optimizers.reference-paths` (pozostałe), `home.milestones` (M2, M3) | Codex · medium |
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
Zadanie {ID} (typ T — tylko testy). Kontekst: `python scripts/context.py status:1/intro plan:{ID} "plan:Faza F{n}/intro" plan:5.1 --refs`.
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
   4a. Kontrola czułości przez `python scripts/mutate.py uszkodzenia.toml` (plik poza repo, format w `--help`): kilka kluczowych linii (znak, oś, stała,
   pominięty krok). Gdy błędy mają jeszcze xfail, podaj tymczasowe poprawki przez `--patch`, a dla testów GPU dodaj `--gpu`.
   Wykryciem jest tylko `detected`. `NOT DETECTED` oznacza brakujący test. Listę zmian podaj w raporcie.
   Przy każdym uszkodzeniu wskaż w `tests` plik, który powinien je wykryć, a na górze listy cały katalog (AGENTS.md §4.2).
5. Jeśli > ~30% testów pada z jednej nowej przyczyny — zatrzymaj się i zgłoś to, zamiast pisać dalej. Nie dotyczy to K
   wymienionych w prompcie: przypadki, które zasłaniają, sprawdź na kopii z tymczasową poprawką.
6. `python scripts/check.py full` (raz, przed ostatnim commitem, AGENTS.md §4.2), STATUS.md, commit, raport wg AGENTS.md §7 + tabela: grupa testów → wynik → K-xxx.
```

### 5.2. N — naprawa

**Agent · effort:** Codex · high

```text
Zadanie {ID}N (typ N — naprawa). Kontekst: `python scripts/context.py status:1/intro plan:{ID}N "plan:Faza F{n}/intro" plan:5.2 --refs`.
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
- Po naprawie, w osobnym commicie: drobne optymalizacje kodu z zakresu według AGENTS.md §6.1a (D-147), z pomiarem przed i po
  przez `scripts/compare.py`. Liczy się tylko różnica oznaczona `clear` w dwóch zgodnych przebiegach.
Przed commitem pośrednim: `python scripts/check.py quick <testy z zakresu> --gpu`. Na koniec, raz: `python scripts/check.py full` (AGENTS.md §4.2), STATUS.md (K → naprawione + sha, poziomy modułów),
commit, raport wg AGENTS.md §7.
```

### 5.3. F — nowa funkcja (TDD)

**Agent · effort:** Codex · high. Jeśli funkcja wymaga decyzji architektonicznej (nowy mechanizm w rdzeniu,
zmiana wielu rodzin klas) — oznacz ją [PLAN] i zrób jako P + E (§5.7, §5.8).

```text
Zadanie {ID} (typ F — nowa funkcja). Kontekst: `python scripts/context.py status:1/intro plan:{ID} "plan:Faza F{n}/intro" plan:5.3 --refs`.
Funkcja: {opis, oczekiwane API w stylu PyTorcha, gdzie ma mieszkać}.

1. Sprawdź, co już istnieje w repo (częściowa implementacja, klasa bazowa, pomocnik, podobna klasa
   w tej samej rodzinie) — nowa funkcja ma powstać na tym szkielecie (AGENTS.md §6.1).
   Przedstaw krótko projekt API (sygnatury, kształty, gdzie w pakiecie, na czym bazujesz) i poczekaj na akceptację.
2. Po akceptacji: napisz testy z wyrocznią ({torch/wzór/...}) → commit „{ID}: tests”.
3. Zaimplementuj czytelnie, w stylu sąsiednich plików, z angielskim docstringiem (wzór, kształty, przykład)
   i komentarzami (AGENTS.md §6.2) → testy zielone → commit „{ID}: implement”.
   Potem drobne optymalizacje według AGENTS.md §6.1a (D-147), z pomiarem przez `scripts/compare.py`, w osobnym commicie.
4. Eksport w __init__.py, `python scripts/check.py full` raz, przed ostatnim commitem z kodem (AGENTS.md §4.2), STATUS.md, raport wg AGENTS.md §7.
```

### 5.4. C — przegląd krzyżowy (uruchom w drugim agencie)

**Agent · effort:** inny agent niż autor zmian (zwykle Claude Code) · high; xhigh dla rdzenia autogradu i F1.8.

```text
Zrób przegląd zmian {ostatniego commita | zakresu <sha>..HEAD} na gałęzi rework. Zmiany napisał inny agent.
Nie zmieniaj kodu biblioteki ani istniejących testów. Możesz uruchamiać testy i tymczasowe skrypty poza repo.
Kontekst: AGENTS.md i `python scripts/context.py status:1/intro plan:{ID} "plan:Faza F{n}/intro" plan:5.4 --refs`, a sekcja {ID} w STATUS.md przez `status:{ID}`.
Sprawdź:
1. Testy. Czy porównują z niezależną wyrocznią, a nie z wynikiem testowanego kodu? Czy tolerancje są uzasadnione? Czy czegoś ważnego
   nie pominięto (backward, broadcasting, argumenty opcjonalne)? Przez `scripts/mutate.py` wprowadź zmiany z kontroli czułości w prompcie T
   i kilka własnych. Każda musi mieć wynik `detected`. Czy diff testów w zadaniu N to wyłącznie usunięte markery xfail?
2. Naprawy. Czy są poprawne matematycznie i usuwają przyczynę (a nie maskują: try/except, przypadki specjalne pod test, poluzowane
   tolerancje)?
3. Zakres. Czy zmiany wychodzą poza zadanie albo zmieniają publiczne API bez wpisu w STATUS.md? Czy K naprawione częściowo mówią,
   co zostaje i w którym zadaniu?
4. Opis commita. Czy poprawnie wyjaśnia błąd i matematykę?
5. Optymalizacje (AGENTS.md §6.1a, D-147). Czy wynik jest ten sam co przed zmianą, także przy remisach, pustych grupach i stałym ziarnie? Czy kod jest dalej czytelny,
   pamięć nie rośnie ponad miarę, a pomiar z STATUS.md da się powtórzyć przez `scripts/compare.py` z wynikiem `clear`? Czy w zakresie został łatwy zysk, którego autor nie wymienił? Zgłoś go jako Z.

Dopisywanie testów (D-076). Jeśli zepsuta wersja przechodzi testy albo brakuje ważnego przypadku, dopisz brakujący test. Warunki:
- test przechodzi na obecnym kodzie i pada na uszkodzeniu, które ma wykrywać;
- istniejących testów nie zmieniasz i nie usuwasz;
- test, który pada na obecnym kodzie, oznacza nowy błąd. Nie commituj go, tylko zapisz K (plik:linia, objaw, przyczyna) i propozycję Z,
  do którego zadania trafi.
Po `python scripts/check.py full` (i pełnym `pytest -m gpu` na podzie, jeśli dotyczy) zrób commit z testami i krótkim wpisem „Przegląd {ID}” w STATUS.md: "{ID}-C: ...".
Bez nowych testów commit obejmuje tylko STATUS.md.

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką. Osobno dopisane testy i uszkodzenia,
które wykrywają. Jeśli nie ma uwag — napisz to wprost.
```

### 5.5. R — punkt kontrolny / aktualizacja planu

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po {fazie Fx | zadaniu ID}. Typ R: nie edytuj kodu biblioteki ani testów.

1. Przeczytaj docs/STATUS.md, docs/PLAN.md i `git log` od ostatniego punktu kontrolnego.
   Uruchom `python scripts/check.py full --sequential` (oraz pełne `pytest -m gpu` na podzie, jeśli jest) i zbierz statystyki:
   passed / failed / xfailed per obszar, czas zestawu „CPU” z tego trybu (budżet < 2 min, D-175; dwa tory naraz go zawyżają) oraz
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
     z jej zakresu i porównaj z wyrocznią. Znalezione błędy zapisz jako K i wpisz do promptów.
     Zmierz też miejsca do drobnej optymalizacji (AGENTS.md §6.1a) i wpisz je do promptów N, a chroniące je przypadki do promptów T;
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
Typ D — diagnoza, bez naprawiania. Kontekst: `python scripts/context.py status:1/intro K-xxx`.
Problem: {objaw, test, komunikat błędu, K-xxx}.
Ustal przyczynę główną (możesz uruchamiać kod i pisać tymczasowe skrypty poza repo). Przedstaw:
przyczynę z plik:linia, zasięg (gdzie jeszcze występuje ten wzorzec), 1–3 warianty naprawy z wadami
i zaletami, rekomendację. Zapisz/uzupełnij wpis K-xxx w STATUS.md i zacommituj tylko STATUS.md.
```

### 5.7. P — plan zadania [PLAN] (etap planowania)

**Agent · effort:** Claude Code (Opus) w plan mode (Shift+Tab) · xhigh

```text
Zadanie {ID} — etap P (planowanie, [PLAN]). Pracujesz w trybie planowania: nie zmieniaj kodu ani testów.
Kontekst: `python scripts/context.py status:1/intro plan:{ID} "plan:Faza F{n}/intro" plan:5.7 --refs K-xxx D-xxx`,
AGENTS.md §8 i docs/plans/README.md.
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
Kontekst: `python scripts/context.py status:1/intro plan:{ID} "plan:Faza F{n}/intro" plan:5.8 --refs`, AGENTS.md §8, docs/plans/README.md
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
Na końcu sesji: `python scripts/check.py full`, STATUS.md. Jeśli to ostatnia sesja planu — status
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
w nowym czacie autora albo wpis K w STATUS.md. Brakujące testy przegląd dopisuje sam (D-076).

Prompty dla kolejnej fazy dopisuje tu jej poprzedzający punkt kontrolny R (szablon §5.5); nowe zadanie dodane
między punktami kontrolnymi (decyzja właściciela, przyjęta propozycja Z) dostaje wpis w odpowiednim miejscu kolejki.

Prompty zamkniętych faz: F0 i F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`, F3 w `docs/archive/F3.md`, F4 w `docs/archive/F4.md`, F5 w `docs/archive/F5.md`.

### Faza F6

Wspólne dla promptów tej fazy:
- Kontrakt `data/` i `tokenizer/` to D-173 (STATUS.md §4), decyzja właściciela. Nie projektuj go od nowa. Jeśli kod lub test wymaga odstępstwa, zatrzymaj się i opisz warianty.
- K wymienione w promptach są potwierdzone uruchomieniem w sondzie F5.10 („Punkt kontrolny F5” w STATUS.md). Nie uruchamiają punktu 5 szablonu §5.1. Zatrzymaj się dopiero przy nowej przyczynie, której prompt nie wymienia.
- Moduły `data/` nie mają prawie testów, więc pojawią się dalsze błędy. W zadaniu T zapisz je jako K i oznacz xfail. W T+N drobny błąd tej samej klasy napraw od razu, a w STATUS.md dopisz K.
- Błędy często zasłaniają się kolejno. Zasłonięte przypadki sprawdź na kopii pakietu poza repo z tymczasową poprawką. W xfail podaj K, które zatrzymuje test jako pierwsze, a w komentarzu następne.
- Losowość na hoście (D-173 pkt 2). W `lunarlearn/data/` parametry losuje globalny generator NumPy (`np.random`), który ustawia `backend.set_seed` także na GPU, a `random_state` tworzy lokalny `np.random.RandomState`. Bez `xp.random`.
  Wyjątek: kolejność próbek w `DataLoader` zostaje z generatora backendu, bo od niej zależą zapisane wyniki M1–M3.
- Test losowej transformacji nie porównuje z wartością zwróconą przez kod. Sprawdza ją przez wymuszony parametr (np. `p=1` i zakres zwinięty do punktu), własność (kształt, zakres, odwracalność, niezmiennik) albo wyrocznię z tymi samymi parametrami.
  Statystyki wielu losowań porównuj z tolerancją z rozkładu i opisz ją w komentarzu.
- Każda publiczna klasa i funkcja ma też test `gpu` w float32: wynik jak na CPU, urządzenie wyniku według D-173, dane wejściowe niezmienione. Jedną tabelę przypadków uruchamiaj na obu urządzeniach zamiast pisać osobne testy.
- Testy nie łączą się z siecią i nie zapisują poza `tmp_path`. Test, który pobiera dane, ma marker `network`.
- `sklearn`, `torch` i `scipy.stats` tylko w testach. Małe dane. Nowe testy jednego zadania dodają do `pytest -n 4 --dist loadfile` najwyżej ok. 4 s, a przypadek dłuższy niż ok. 2 s oznacz `slow`.
- Każde T i T+N kończy kontrola czułości (§5.1 pkt 4a). Prompt podaje zmiany, które muszą dać porażkę. W raporcie i STATUS.md podaj listę zepsutych wersji i testów, które je wykryły.
- Zadanie T+N to jedna sesja i dwa commity z tym samym numerem: najpierw testy bez zmian w kodzie biblioteki, potem naprawa.
- Na końcu N i T+N uruchom raz `python scripts/check.py full` (CPU, wolne CPU, GPU i ruff). Przed commitami pośrednimi wystarczy `check.py quick` z `--gpu` dla zmienianych modułów (D-195, AGENTS.md §4.2). Uzupełnij angielskie docstringi zmienianych klas: cel, wzór, kształty, zakres wartości, typ i urządzenie wyniku, wyjątki.
- Optymalizacje (AGENTS.md §6.1a, D-147): osobny commit `<ID>: speed up …`. Czasy w promptach to pomiary z sondy (i5-4460, GTX 1060), a nie kryteria. Punkty bez czasu nie były mierzone, więc rozstrzyga je Twój pomiar.

#### F6.0 — archiwum F5 (S)

**Agent · effort:** Codex · medium

```text
Zadanie F6.0 (typ S — porządki, Z-223, D-175). Nie zmieniaj kodu biblioteki ani testów. Jeden commit.
Przenieś zamknięte wpisy F5 bez zmian do nowego pliku docs/archive/F5.md, tak jak zrobiło to F5.0 dla F4 (`git show fab322d --stat` i docs/archive/F4.md).
Agent czyta STATUS.md na starcie każdego zadania, a ma on ponad 2100 linii, z czego ponad połowa to zamknięta historia F5.

1. Układ docs/archive/F5.md jak w docs/archive/F4.md: tytuł „# Archiwum fazy F5”, wstęp (wpisy przeniesione bez zmian po punkcie kontrolnym F5.10; nie trzeba go czytać na starcie; zajrzyj, gdy prompt albo wpis odsyła do zamkniętego K, Z lub zadania z F5), potem cztery sekcje:
   - „## STATUS.md §1 — weryfikacje i przeglądy”: sekcje `###` z §1 od „F5.9 — `recommender`: SGD na mini-partiach” do „F5.0 — archiwum F4 i pytest-xdist”, w obecnej kolejności. W STATUS.md §1 zostają: tabela na górze, „Punkt kontrolny F5 (F5.10)”, „Punkt kontrolny F4 (F4.11)” i wszystko pod nim;
   - „## STATUS.md §6 — naprawione problemy”: nagłówek tabeli i wszystkie wiersze ze statusem `naprawione (…)`, `zamknięte` albo akceptowane na stałe (K-725). Wiersze `otwarte`, `częściowo naprawione` i `zamrożone` zostają;
   - „## STATUS.md §8 — rozpatrzone propozycje”: nagłówek tabeli i wiersze Z, których zadanie jest wykonane albo które odrzucono. Zostają Z, których status wskazuje zadanie jeszcze niewykonane (F6.x, szkice F7–F9, W), np. Z-165, Z-170, Z-176, Z-184, Z-191, Z-197, Z-218 i Z-220–Z-222. W razie wątpliwości wiersz zostaje;
   - „## PLAN.md §6 — prompty”: cała sekcja „### Faza F5” z PLAN.md §6, od nagłówka do linii przed „### Faza F6”.
2. Wpisy przenoś bajt w bajt. Dziennik decyzji (§4), tabele §3 i §4 w PLAN.md oraz §7 PLAN.md zostają.
3. Skróć wiersze „Następne zadanie” i „Testy” w tabeli STATUS.md §1 oraz linię „Ostatnia aktualizacja” do stanu bieżącego. Usuwaną z nich historię F5 przenieś dosłownie na początek pierwszej sekcji archiwum.
4. Odesłania: „Prompty zamkniętych faz” w PLAN.md §6 i „Zamknięte wpisy” w STATUS.md §6 i §8 (dopisz „F5 w `docs/archive/F5.md`”), AGENTS.md §2 (archiwa F0–F5). W pozostałej części STATUS.md i PLAN.md dopisz „(docs/archive/F5.md)” tylko tam, gdzie odesłanie przestało działać.
5. Weryfikacja przed commitem (skrypt w katalogu tymczasowym, poza repo): każda usunięta linia (`git diff`) występuje w docs/archive/F5.md tyle samo razy, poza zmienionymi odesłaniami i skróconymi wierszami z pkt 3; liczba linii otwierających i zamykających bloki kodu w PLAN.md i docs/archive/F5.md jest parzysta;
   nagłówki „### Faza F6”, „### Dalej” i §7 są na miejscu; `git diff --stat` pokazuje tylko AGENTS.md, docs/STATUS.md, docs/PLAN.md i docs/archive/F5.md. W raporcie podaj liczby linii STATUS.md i PLAN.md przed i po.
STATUS.md: krótka sekcja „### F6.0 — archiwum F5” nad „Punkt kontrolny F5 (F5.10)”, „Następne zadanie” → F6.0a, Z-223 → wdrożona. Uruchom `pytest -n 4 --dist loadfile` i `ruff check lunarlearn tests`.
Wynik ma być taki jak w F5.10 (16 143 passed, ruff 33), bo kod się nie zmienia.
Commit: "F6.0: archive closed F5 entries".
```

#### F6.0a — uzupełnienie zamkniętych faz (F)

**Agent · effort:** Codex · high

```text
Zadanie F6.0a (typ F — nowe funkcje, D-176). Szablon: docs/PLAN.md §5.3. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-072, D-139 i D-176.
API poniżej jest rozstrzygnięte przez właściciela, więc nie czekaj na akceptację projektu. Zatrzymaj się tylko wtedy, gdy kod wymaga odstępstwa.

Sześć niezależnych części, w tej kolejności, każda w osobnym commicie „F6.0a: …”. W każdej najpierw napisz testy i sprawdź, że padają, potem kod. Jeśli nie zdążysz ze wszystkim, skończ bieżącą część, zacommituj i wpisz w STATUS.md, które zostały.
Każda nowa nazwa: eksport w `__init__.py`, angielski docstring (wzór, kształty, wyjątki, przykład), test CPU w float64 i test `gpu` w float32. Istniejących testów nie zmieniaj, poza dopisaniem pozycji do rejestrów i tabel przypadków.

CZĘŚĆ 1 — `ignore_index` i `label_smoothing` (`core/tensor/ops.py`, `nn/loss/loss.py`). Dziś strata uśrednia wszystkie pozycje, więc model uczy się też przewidywać padding.
- `ops.nll_loss(log_probs, target, ignore_index=None)`, `ops.cross_entropy(a, target, axis=-1, epsilon=1e-15, ignore_index=None, label_smoothing=0.0)`, `CrossEntropy(axis=-1, eps=1e-8, ignore_index=None, label_smoothing=0.0)`.
- Wzór, m to zbiór pozycji z etykietą różną od `ignore_index`, a α to `label_smoothing`: L = 1/|m| · Σ_{i∈m} [ −(1 − α)·log p_i[y_i] − α/C · Σ_c log p_i[c] ].
- `ignore_index` to dowolna liczba całkowita, także ujemna (−100) i z zakresu [0, C). Domyślne None (inaczej niż −100 w torch) zostawia dzisiejszy błąd dla każdej etykiety spoza zakresu. Pozostałe etykiety dalej muszą być w [0, C).
- Wszystkie pozycje pominięte: strata NaN i gradient 0, jak w torch. Opisz to w docstringu. `label_smoothing` poza [0, 1] → ValueError.
- Ścieżka domyślna daje bitowo ten sam wynik i gradient co dziś i nie jest wolniejsza (zmierz na CPU i GPU), bo zależą od niej M1–M3 i LogisticRegression. Kontrola etykiet to dalej jeden odczyt hosta.
- Testy: `torch.nn.functional.cross_entropy` i `nll_loss` (wartość i gradient) dla (N, C), (N, C, H, W) i osi klas na końcu, z paddingiem, ze smoothingiem i z obiema opcjami naraz, `epsilon=0`. `check_grad`. Zmiana logitów na pominiętej pozycji nie zmienia straty.
  Pominięte etykiety w różnej liczbie na próbkę. `autocast` i hooki (`gpu`), tak jak w dotychczasowych testach straty.

CZĘŚĆ 2 — `feature_importances_` (`ml/tree`, `ml/ensemble`, osiem klas). Tablica (d,) w typie i na urządzeniu backendu, ustawiana w `fit`.
- Ważność cechy w drzewie to suma po węzłach dzielonych tą cechą: (W_węzła·I_węzła − W_lewy·I_lewy − W_prawy·I_prawy) / W_korzenia, potem podzielona przez sumę po cechach. I to Gini albo wariancja y. W węźle to `score − ‖S‖²/W` z docstringu `BaseDecisionTree`.
- Dwie pułapki. (a) DecisionTreeRegressor dzieli cele w każdym węźle przez inną potęgę dwójki (D-161), więc zysk trzeba pomnożyć przez kwadrat tej potęgi. (b) `score` jest już czytany jednym wspólnym odczytem hosta na węzeł: dołącz potrzebne wartości do niego, bez nowego odczytu.
  Zaokrąglenie może dać zysk minimalnie ujemny: ogranicz go do 0.
- Zespoły jak w scikit-learn 1.10.0. Lasy: średnia ważności znormalizowanych, tylko z drzew z podziałem, potem normalizacja. GradientBoosting: średnia ważności **przed** normalizacją (wzór wyżej bez ostatniego dzielenia), potem normalizacja, więc drzewo musi zachować obie wersje.
  AdaBoost: średnia ważona wagami `estimator_weights_`. Gdy żadne drzewo nie ma podziału, same zera.
- Testy: scikit-learn na danych bez remisów (dane losowe ciągłe i `min_samples_leaf=20`, bo w małych węzłach różne cechy dają ten sam podział także na takich danych, a scikit-learn wybiera wtedy losowo; sprawdzone na 300×5: błąd wzorów ok. 1e-16, a bez tego limitu 1e-3; pomocniki w tests/ml/tree/tree_checks.py i tests/ml/ensemble/ensemble_checks.py). Suma równa 1, y × 1e-20 i × 1e15 w float32 bez zmian ważności, `sample_weight`, sam korzeń, cecha stała ma 0.
  Losowanie w lasach różni się od scikit-learn, więc sprawdź je własnym uśrednieniem drzew z `estimators_` oraz wariantem `bootstrap=False, max_features=None`. Zmierz `fit` drzewa przed i po.

CZĘŚĆ 3 — `ConfusionMatrix(n_classes=None, normalize=None, threshold=0.5)` (`train/metrics/confusion_matrix.py`).
- Wiersze to klasy prawdziwe, kolumny przewidziane, jak w `sklearn.metrics.confusion_matrix`. `compute` i `value` zwracają tablicę NumPy (C, C): int64 bez normalizacji, float64 dla `normalize` równego "true", "pred" albo "all" (pusty wiersz lub kolumna daje 0).
- Wejście i walidacja jak w `F1_score` (etykiety, wyniki klas (N, C), wyniki binarne z progiem): użyj pomocników z `train/metrics/utils.py`. Macierze wieloetykietowe → ValueError. Partie sumują się także wtedy, gdy późniejsza ma więcej klas. Etykieta ≥ `n_classes` → ValueError.
- Zliczanie przez `bincount(C·y + y_pred)`, bez pętli po klasach. `Trainer` loguje tylko liczby, więc `Metric(ConfusionMatrix())` od razu daje ValueError z tym wyjaśnieniem, a nie dopiero po epoce.

CZĘŚĆ 4 — `ops.sin` i `ops.cos` (`core/tensor/ops.py`), obok `exp` i `log`, przez `_unary_op`. d sin(x) = cos(x), d cos(x) = −sin(x). Wejście całkowite i logiczne przechodzi na typ zmiennoprzecinkowy backendu.
W AMP lista `FP32_FORCE` (`amp/amp.py`), bo dla dużych argumentów float16 gubi fazę. Testy przez rejestr `tests/core/ops_registry.py` (wyrocznia `torch.sin`, `torch.cos`). Popraw liczbę operacji w STATUS.md §3.

CZĘŚĆ 5 — `DBSCAN(eps=0.5, min_samples=5)` (`ml/cluster/dbscan.py`), kontrakt D-139. `eps` to promień, jak w scikit-learn.
- Punkt rdzeniowy ma w odległości ≤ `eps` co najmniej `min_samples` punktów, licząc siebie. Klastry to spójne składowe punktów rdzeniowych. Punkt brzegowy należy do klastra o najniższym numerze spośród sąsiednich punktów rdzeniowych, a szum ma −1.
  Klastry są numerowane według najniższego indeksu punktu rdzeniowego. To daje te same etykiety co scikit-learn.
- Atrybuty: `labels_` (n,) int64, `core_sample_indices_`, `components_`. Nie ma `predict` (nowy punkt mógłby połączyć klastry), więc `fit_predict` zwraca `labels_`, a `predict` daje błąd z wyjaśnieniem.
- Odległości licz blokami przez `_squared_distances` na danych przesuniętych o średnią, tak żeby nigdy nie powstała cała macierz (n, n). Bez pętli Pythona po próbkach i z małą liczbą odczytów hosta. Opisz w docstringu dokładność w float32 na granicy `eps`.
- Testy: scikit-learn na `make_moons`, `make_circles` i `make_blobs` z szumem (z `sklearn.datasets`, bo `data/synthetic` nie jest jeszcze zweryfikowane), punkt brzegowy między dwoma klastrami, sam szum, jeden klaster, duplikaty, punkty dokładnie w odległości `eps`, dane + 1e4 w float32, wynik niezależny od rozmiaru bloku,
  `eps` ≤ 0 i `min_samples` < 1 → ValueError. Dopisz klasę do wspólnych tabel estymatorów w tests/ml, jeśli ich dotyczy.

CZĘŚĆ 6 — `MaxPool1D` i `AveragePool1D` (`nn/layers/maxpool1d.py`, `averagepool1d.py`), wejście (N, C, L) jak w `Conv1D`. Argumenty, `padding='same'`, walidacja i `output_shape` jak w `MaxPool2D` i `AveragePool2D`. Remisy w `MaxPool1D` dzielą gradient po równo, a w `AveragePool1D` zera z paddingu wchodzą do średniej, jak w 2D.
Okna składaj tą samą drogą, której używa `Conv1D` w `conv_nd.py`. Testy: `torch.nn.MaxPool1d` i `AvgPool1d` (wartość i gradient, bez remisów), remis ręcznie, `Sequential` z `Conv1D`, `state_dict`. Bez wersji 3D.

Kontrola czułości: mianownik liczony ze wszystkich pozycji, smoothing z α/(C − 1), smoothing liczony też na pominiętych pozycjach, zysk bez cofnięcia skali w węźle, GradientBoosting ze średnią ważności znormalizowanych, macierz pomyłek transponowana, zły znak w `cos`, `<` zamiast `≤` przy `eps`,
punkt brzegowy rozszerzający klaster, `min_samples` bez samego punktu, średnia 1D bez zer z paddingu.
Na końcu: `pytest -n 4 --dist loadfile`, `pytest -m "gpu and not slow"`, wolne testy CPU (AGENTS.md §7, bo zmienia się `core/` i `amp/`) i `ruff check lunarlearn tests`. Nowe testy razem dodają najwyżej ok. 8 s do szybkiego zestawu.
STATUS.md: sekcja „F6.0a” z tabelą części i commitów, „Następne zadanie” → F6.0a-C.
```

##### F6.0a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.0a na gałęzi rework: nowe funkcje w zamkniętych segmentach (D-176). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.0a. Zakres: commity z `git log --oneline --grep="^F6.0a:"`.

Oprócz punktów szablonu sprawdź:
1. `CrossEntropy`: ścieżka domyślna bitowo jak przed zadaniem i nie wolniejsza, losowe kombinacje `ignore_index`, `label_smoothing` i osi wobec torch, sekwencje różnej długości z paddingiem dają ten sam gradient co te same sekwencje bez paddingu przy tym samym mianowniku.
2. `feature_importances_`: losowe dane, wagi i jednostki y wobec scikit-learn, float32 i float64, liczba odczytów hosta na węzeł bez zmian.
3. `DBSCAN`: losowe dane i parametry wobec scikit-learn, także na GTX 1060, szczyt pamięci dla 20 tys. punktów.
4. `ConfusionMatrix`: suma, wiersze i kolumny zgodne z `Precision`, `Recall` i `Accuracy` na tych samych partiach.
Po przeglądzie „Następne zadanie” → F6.1.
```

#### F6.1 — nieskończony stan modelu po `fit` w `ml` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F6.1 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-139, D-156, D-159, D-167, D-174, D-177, K-719, K-763 i punkt „K-719” w „Punkt kontrolny F5”.
Dwa niezależne tematy, cztery commity: K-719 (commity 1 i 2) i K-763 (commity 3 i 4).
Zakres testów: tests/ml/ (wspólna tabela przypadków K-719 w nowym pliku tests/ml/test_nonfinite_state.py, testy K-763 w tests/ml/tree/test_tree_importances.py i tests/ml/ensemble/test_ensemble_importances.py). Zakres naprawy: lunarlearn/ml/.

Kontrakt (D-174): `fit` (i `partial_fit`), które kończy się nieskończonym stanem modelu (NaN albo inf w wagach, średnich, składowych, czynnikach), zgłasza `ValueError`. Komunikat podaje klasę, atrybut i radę: przeskaluj dane, zmniejsz `lr`, użyj float64.
Po błędzie świeży obiekt daje przy `predict` i `transform` RuntimeError jak przed `fit`. Obiekt dopasowany wcześniej zachowuje poprzedni model.
Wyjątek: GaussianNB z wariancją 0 daje NaN dopiero w prawdopodobieństwach, jak scikit-learn (D-167), i `fit` tego nie zgłasza. Średnia albo wariancja, która sama jest nieskończona, jest błędem także tam.

COMMIT 1 — testy K-719, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True, reason="K-719").
1. Cechy × 1e20 w float32, CPU i `gpu`: LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression, GaussianNB, PCA, IncrementalPCA, LDA, KMeans, MiniBatchKMeans, GaussianMixture. Dziś pierwsze siedem (na GPU także IncrementalPCA i LDA) kończy bez wyjątku, a trzy klastrowania dają
   niejasny `ValueError: probabilities contain NaN`. Każda ma dać ten sam rodzaj błędu z nazwą klasy. LDA na CPU daje dziś `LinAlgError`: też ValueError. NaN i inf w samych danych dalej zgłasza wspólna kontrola wejścia, z dotychczasowym komunikatem.
2. Rozbieżny trening na zwykłych danych: LogisticRegression (`lr=1e3`, cechy rzędu 100), LinearSVC i LinearSVR (`lr` > 2/`reg`), MatrixFactorization (`lr=0.1`, jedna partia 2000 ocen, oceny rzędu 300), BiasedMF (`lr=0.5`, oceny rzędu 300).
3. Drugi `fit`, który się nie udaje, po udanym pierwszym: predykcje takie same jak przed nim. Pierwszy nieudany: RuntimeError w `predict`.
4. Brak fałszywych błędów: GaussianNB z jedną próbką i z cechą stałą w klasie (D-167), cechy × 1e15 w float64 i cechy × 1e-20 w float32 dla klas, które dziś dają tam skończony stan. Listę ustal uruchomieniem.
5. Test pilnujący kompletności: każdy publiczny estymator z `lunarlearn.ml` jest w tabeli albo na jawnej liście wyjątków z powodem (np. drzewa, KNN, `DBSCAN` z F6.0a i skalery, których stan to wartości z danych).
Kontrola czułości: kontrola tylko pierwszego atrybutu, kontrola tylko NaN bez inf, kontrola po nadpisaniu poprzedniego modelu, pominięta w `partial_fit`, pominięty bias, wyjątek dla GaussianNB rozszerzony na średnie.

COMMIT 2 — naprawa K-719. Jedna funkcja w ml/base.py, np. `_check_finite_state(estimator, **arrays)`, wzorowana na `_check_finite`. Zbiera warunek ze wszystkich tablic w jedną wartość i robi jeden odczyt hosta na `fit`. Wołają ją klasy z tabeli na końcu `fit`, przed przypisaniem stanu.
Tam, gdzie trening zmienia wagi w miejscu, sprawdź wynik i przy błędzie przywróć poprzednie referencje. Nie sprawdzaj w pętli treningu. KMeans, MiniBatchKMeans i GaussianMixture muszą zgłosić błąd przed losowaniem centrów z nieskończonych odległości.
Zmierz `fit` LinearRegression i GaussianNB przed i po (1000 × 20, CPU i GTX 1060). Wpis w STATUS.md: tabela klasa → komunikat.

COMMIT 3 — testy K-763 (Z-225), bez zmian w kodzie biblioteki, xfail(strict=True, reason="K-763") tam, gdzie padają. W float32 `feature_importances_` drzewa regresji są niedokładne, gdy średnia y jest dużo większa od rozrzutu: 1e-2 przy średniej 1e6 i rozrzucie ok. 1.
Od y odejmowana jest średnia zaokrąglona do float32, więc zostaje reszta r. `_impurity_decrease` przyjmuje S = 0, a wynik podziału zawiera wspólny dla wszystkich podziałów składnik ‖S‖²/W = W·r². Podziały są więc poprawne, a ważności nie.
Wyrocznia to niezmienność: przesunięcie y o stałą nie zmienia ważności. Zaokrąglij y do wielokrotności 1/16, wtedy y i y + 1e6 są dokładne w float32. Dane bez remisów, `min_samples_leaf=20`.
Przypadki: DecisionTreeRegressor bez wag i z `sample_weight`, RandomForestRegressor z tym samym ziarnem (`backend.set_seed` i `np.random.seed`), średnia 1e5 i 1e6, CPU i `gpu`. Tolerancja 2e-6 jak w dotychczasowych testach float32. Dodatkowo ważności dla y bez przesunięcia wobec scikit-learn.
Bez AdaBoostRegressor i GradientBoosting: mają różnice do 2e-2, których ta poprawka nie usuwa. Prawdopodobnie przesunięcie zmienia w float32 same predykcje, a z nimi wagi próbek, reszty i kolejne drzewa (niesprawdzone).

COMMIT 4 — naprawa K-763 w `_summarize` (`ml/tree/decision_tree_regressor.py`). Policz `rest = mean(centered)` raz, użyj go w `value` i odejmij od `centered` przed skalowaniem. Bez nowego odczytu hosta. Popraw zdanie „S = 0 up to rounding” w docstringu `_impurity_decrease`, tak żeby mówiło, skąd to wynika.
Na kopii przegląd F6.0a-C zmierzył po poprawce najwyżej 6e-8, także z wagami i w lesie, na CPU i GTX 1060. Zmierz `fit` drzewa regresji przed i po (300 i 2000 próbek, CPU i GTX 1060).
Kontrola czułości: reszta odjęta tylko od `value`, reszta liczona bez wag.
```

##### F6.1-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.1 na gałęzi rework: nieskończony stan po `fit` w `ml` (K-719, D-174) i ważności cech drzewa regresji (K-763, D-177). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.1. Zakres: commity z `git log --oneline --grep="^F6.1:"`.

Oprócz punktów szablonu sprawdź:
1. Każdy estymator z `lunarlearn.ml` na cechach × 1e10, 1e15, 1e20 i 1e30 w float32 i float64, CPU i GTX 1060: `fit` daje skończony stan zgodny ze scikit-learn w float64 albo ValueError, nigdy po cichu złe wagi.
2. Fałszywe błędy: poprawne modele ze skrajnymi, ale skończonymi wagami.
3. Stan po nieudanym `fit` i `partial_fit`: poprzedni model, `score`, ponowny udany `fit`.
4. Koszt kontroli na GPU i liczbę odczytów hosta w `fit`.
5. K-763: `feature_importances_` drzewa i lasu regresji w float32 dla losowych przesunięć y do 3e6, wag i jednostek, wobec ważności zliczonych z gotowego drzewa w float64. Podziały i predykcje wobec stanu sprzed naprawy: różnice tylko z zaokrągleń i remisów.
Znane, zaplanowane w F8 (D-178), nie zgłaszaj ponownie: K-766, K-767 i K-769.
```

#### F6.1a — złe wyniki `ml` przy skończonym stanie, poprawki po F6.1 (T+N)

**Agent · effort:** Codex · high, bez osobnego C

```text
Zadanie F6.1a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-139, D-158, D-174, D-179, wpisy K-770–K-777 i „Przegląd F6.1-C”.
Zakres testów: tests/ml/ (przypadki K-770, K-771, K-773 i K-777 w tests/ml/test_nonfinite_state.py, reszta w plikach swoich klas). Zakres naprawy: lunarlearn/ml/. Bez K-766, K-767 i K-769 (F8, D-178).

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Każdy przypadek na CPU i `gpu`. Testy, które padają, oznacz xfail(strict=True) z numerem K. K-771 pada tylko na CPU, a K-776 w podanej skali tylko na GPU, więc xfail daj tylko tam.
1. K-770: `GaussianMixture(max_iter=0).fit` kończy się bez błędu, `lower_bound_` = −inf i `n_iter_` = 0, jak w scikit-learn, a `predict` działa.
2. K-771: LDA w float32, 3 cechy, cztery klasy o stałych cechach ±2^60 i różnych średnich: ValueError z nazwą klasy i atrybutu, a nie `LinAlgError` (to podklasa ValueError, więc sprawdź dokładny typ).
3. K-772: KNNClassifier i KNNRegressor w float32 dla cech × 1e19, 1e20 i 1e30 oraz × 1e-25: wynik jak w scikit-learn w float64.
4. K-773: LinearSVC w float32 dla cech × 1e20 i 1e30: ValueError. Dla 1e18 wagi jak w float64.
5. K-774: LinearRegression i Ridge (`alpha=0`) w float32 dla cech × 1e-21, 1e-22 i 1e-23: predykcje jak w scikit-learn w float64. Także jedna mała kolumna obok zwykłych. Ridge z `alpha=0.1` i małymi cechami: wynik jak dotąd.
6. K-775: LogisticRegression z mixed precision i cechami × 1e5: ValueError, który radzi przeskalować dane albo wyłączyć `use_amp`. Poprzedni model zostaje. Bez błędu: zwykłe dane z kilkoma pominiętymi pierwszymi krokami oraz `max_iter=0`.
7. K-776: MultinomialNB w float32, `alpha=0`, cecha nieobecna w jednej klasie, cechy × 1e28 i 1e30: `feature_log_prob_` jak w scikit-learn w float64.
8. K-777: LogisticRegression po udanym `fit`, potem `optim`, którego konstruktor zgłasza wyjątek: ten sam wyjątek, a `predict_proba`, `coef_` i `n_iter_` bez zmian. Nowy obiekt po takim błędzie daje RuntimeError w `predict`.

COMMIT 2 — naprawa. Poprawki K-770, K-771, K-773 i K-776 przegląd sprawdził na kopii.
- K-770: w kontroli końcowej pomiń `lower_bound_`, gdy nie było żadnego kroku EM.
- K-771: kontrolę końcową w lda.py przenieś przed `_eigh(Sb_tilde)` i dodaj do niej `Sb_tilde`. Liczba odczytów hosta bez zmian.
- K-772: w obliczaniu odległości podziel dane i zapytania przez wspólną potęgę dwójki bliską największej wartości (jak `_summarize` w drzewie regresji). Kolejność sąsiadów się nie zmienia, a w zwykłym zakresie zaokrąglenia zostają te same. Zapytanie może być większe niż dane uczące.
- K-773: do kontroli w linear_svc.py dodaj `X @ W + b`.
- K-774: kolumny, których ‖x_j‖² wychodzi poniżej zakresu liczb normalnych, pomnóż przed XᵀX przez potęgę dwójki, a wagę przeskaluj z powrotem. W Ridge tylko dla `alpha=0`, bo przeskalowana kara mogłaby wyjść poza zakres.
  Nie skaluj dużych kolumn i nie zgłaszaj błędu dla małych: dotychczasowe testy wymagają ValueError dla cech × 1e20 i skończonego wyniku dla 1e-20.
- K-775: policz wykonane kroki (`stepped`). Jeśli `max_iter` > 0, a nie wykonano żadnego, ValueError i poprzedni model.
- K-776: log(a) − log(b) zamiast log(a / b).
- K-777: przywracaj poprzedni model po każdym wyjątku w treningu, jak `IncrementalPCA.fit`.
Wyniki na zwykłych danych bitowo bez zmian, poza MultinomialNB (różnica zaokrągleń w tolerancji testów). Zmierz `fit` LinearRegression i LDA oraz `predict` KNN przed i po (1000 × 20, CPU i GTX 1060). Nie dodawaj odczytów hosta w pętlach treningu.
Kontrola czułości: cofnięcie każdej z ośmiu poprawek, skala KNN tylko z danych uczących, waga bez przeskalowania z powrotem (K-774), błąd także dla `max_iter=0` (K-775).
Zadanie zmienia LogisticRegression pod AMP, więc uruchom też wolne testy CPU. Po zadaniu „Następne zadanie” → F6.2.
```

#### F6.2 — `tokenizer`: Unigram i BPE (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F6.2 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-173 (pkt 8 i 10), K-737–K-740 i K-762.
Zakres testów: tests/tokenizer/. Zakres naprawy: lunarlearn/tokenizer/.

Kontrakt:
- Unigram. Krok E liczy oczekiwane liczności dokładnie dla każdej długości zdania: P(s) = Σ po segmentacjach Π p(kawałek), a E[c(w)] = Σ α_i·p(w)·β_j / P(s). Log-wiarygodność to log P(s), bez dodawania stałej. Zdanie bez żadnej segmentacji nie daje liczności.
- Trening Unigram na napisie dzieli go na zdania po `.`, `!`, `?` i na końcach linii, ale zachowuje znaki przestankowe przy zdaniu. `decode(encode(x))` odtwarza tekst z tymi znakami.
- BPE z `regex_pattern` liczy pary i scala tylko wewnątrz kawałków, w treningu i w `encode`, jak GPT-2 i `tiktoken`. Bez wzorca cały tekst to jeden kawałek, więc wynik się nie zmienia.
- BPE `characters` ze wzorcem startuje od znaków, a nie od całych słów (K-762), więc nieznane słowo złożone ze znanych znaków koduje się i dekoduje bez `<unk>`.
- `encode` przed treningiem albo `load` daje RuntimeError z radą. Dotyczy to Unigram i BPE `characters`. BPE `bytes` też wymaga `train` albo `load`, bo bez nich `decode` nie zna symboli.
- `type` spoza listy → ValueError. Nieznany znak bez tokenów specjalnych → ValueError ze znakiem i radą (`add_special_tokens=True`), a nie `KeyError`. Dotyczy obu klas: Unigram zwraca dziś po cichu numer 0.
- `train` nic nie drukuje. Nowy argument `UnigramTokenizer.train(..., verbose=False)` włącza dzisiejsze komunikaty.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K. Istniejących testów nie zmieniaj. Jeśli któryś przeczy kontraktowi, zatrzymaj się i opisz go.
1. K-737: `forward_backward` wobec wyliczenia wszystkich segmentacji w teście (`fractions` albo float64) dla zdań do ok. 12 znaków i kilku słowników. Zdanie 200 znaków: suma E[c(w)]·długość(w) = liczba znaków, a log-wiarygodność równa `forward_logprob`. Także zdanie, którego P(s) jest mniejsze od najmniejszej liczby float64.
2. EM: log-wiarygodność na stałym słowniku (bez przycinania) nie maleje między krokami, także dla długich zdań. Mały korpus długich zdań: po treningu jest wyższa niż przy jednakowych prawdopodobieństwach.
3. K-738: znaki `.`, `!` i `?` w słowniku, cykl encode/decode na tekście z wieloma zdaniami, lista zdań i napis dają ten sam zbiór znaków.
4. K-739: `merges` i `encode` wobec prostej pętli BPE napisanej w teście (lista kawałków, `Counter` par wewnątrz kawałków), oba typy, oba tryby (`naive`, `heap`), wzorce `wordpunct` i `gpt2`. Na danych bez remisów porównuj całe `merges`, a przy remisach liczności scalonych par.
   Żaden symbol po treningu nie przechodzi przez granicę kawałka. Bez wzorca wynik jest taki jak dotąd (porównanie z tą samą pętlą na jednym kawałku).
5. K-762: `characters` ze wzorcem, „the dog sat” po treningu na tekście bez „dog”, ale ze wszystkimi jego znakami, wraca z `decode` bez zmian.
6. K-740: błędy według kontraktu, brak wydruku (`capsys`), `verbose=True` drukuje.
7. Zapis i odczyt: te same `encode` i `decode` dla obu klas i obu silników wzorca, z tokenami specjalnymi i bez. Plik zapisany przed tym zadaniem wczytuje się bez błędu (plik o starym formacie zbuduj w teście).
Kontrola czułości: 1e-12 w mianowniku, 1e-12 w logarytmie, β liczone bez ostatniego znaku, liczenie par przez granicę tylko w treningu i tylko w `encode`, scalanie od najczęstszej pary zamiast najniższej rangi w `encode`, znaki przestankowe usuwane, `freq_threshold` pominięty w trybie `heap`.

COMMIT 2 — naprawa według kontraktu.
- Unigram: algorytm forward–backward w logarytmach albo ze skalowaniem. Obie wersje są poprawne, więc rozstrzyga czytelność i czas. Kopia w logarytmach dała w sondzie na Tiny Shakespeare (30 tys. znaków, słownik 500) log-wiarygodność −2,04 na znak zamiast −6,87. Powtórz ten pomiar i podaj czas przed i po.
- BPE: korpus jako lista kawałków. Kawałki się powtarzają, więc trzymaj licznik różnych kawałków i ich liczności. Upraszcza to też tryb `heap`, w którym liczności przelicza się dziś po każdym scaleniu na całym korpusie. Zmierz trening na ok. 100 tys. znaków przed i po. Wybór przy remisach ma zostać deterministyczny.
- Tokenizery z `regex_pattern` wytrenowane wcześniej trzeba wytrenować od nowa: opisz to w docstringu `load` i w STATUS.md.
```

##### F6.2-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.2 na gałęzi rework: `tokenizer` (K-737–K-740, K-762, D-173). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.2. Zakres: commity z `git log --oneline --grep="^F6.2:"`. K-780 (tekst `<eos>` jako token specjalny w Unigram) jest znane i zaplanowane w F6.6b (D-181, D-190).

Oprócz punktów szablonu sprawdź:
1. Unigram na losowych słownikach i zdaniach wobec własnego wyliczenia segmentacji, zdania 1–5000 znaków. Trening na kilku korpusach: log-wiarygodność na znak i liczba tokenów wobec wersji sprzed F6.2.
2. BPE wobec własnej pętli na losowych tekstach, wszystkie wzorce z `PRESETS`, znaki spoza ASCII, puste i jednoznakowe kawałki, tekst bez dopasowania wzorca.
3. Cykl encode/decode na dłuższym tekście z cudzysłowami, emoji i wieloma odstępami, dla wszystkich typów i wzorców zachowujących odstępy.
4. Czas treningu i kodowania dla 1 mln znaków.
5. `examples/` i `data/dataloader` korzystające z tokenizerów: czy dalej działają.
```

#### F6.3 — podziały danych i statystyki kanałów (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F6.3 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-173 (pkt 1–5), K-741–K-744 i K-761.
Zakres testów: tests/data/dataloader/test_split.py i test_utils.py (nowe). Zakres naprawy: lunarlearn/data/dataloader/split.py, utils.py i `_normalize_array` w dataloader.py.
Wyrocznia: `sklearn.model_selection` (`train_test_split`, KFold, StratifiedKFold, ShuffleSplit, StratifiedShuffleSplit), dla statystyk NumPy w float64.

Kontrakt (D-173): podziały zwracają indeksy NumPy int64, na CPU i GPU. `random_state` tworzy lokalny generator i nie zmienia globalnego. `None` losuje z globalnego generatora NumPy. Rozmiary i liczności klas są jak w scikit-learn, a same wylosowane indeksy nie muszą.
Zmienia to wyniki przy tym samym `random_state`. Jest to zaakceptowane.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. K-741: globalny stan `np.random` (i CuPy, `gpu`) po podziale z `random_state` taki sam jak przed. Ten sam `random_state` daje ten sam podział, a kolejne podziały ShuffleSplit są różne. `random_state=None` po `set_seed` jest powtarzalne. Obejmij wszystkie pięć klas i funkcji oraz `random_split`.
2. K-742 (`gpu`): indeksy są NumPy, `split_dataset_by_indices(ds, *train_test_split_indices(...))` i `random_split` działają na GPU, a tablicę CuPy i `Tensor` da się nimi indeksować.
3. Rozmiary wobec scikit-learn: `test_size` ułamek (test = sufit, trening = podłoga), liczba, `None`, `np.float32(0.2)`, `np.int64(5)`; `train_size` w ShuffleSplit także bez `test_size`; n = 2, 3, 61, 100. Ułamek poza (0, 1), za duża liczba i pusty zbiór → ValueError.
4. K-761: `shuffle=False` bierze do testu ostatnie próbki, jak scikit-learn (dziś pierwsze, co przy danych w czasie oznacza trening na przyszłości). `shuffle=False` razem ze `stratify` → ValueError. Podział warstwowy ma dokładnie żądany rozmiar: dziś 3 próbki z 10 klas dają 10, a `test_size=0.2` z 71 próbek 14 zamiast 15.
5. Podział warstwowy: liczności klas wobec scikit-learn na kilku rozkładach (przy remisie zaokrąglenia dowolna klasa, ale suma i różnica najwyżej 1). Klasa z jedną próbką, mniej próbek testowych albo treningowych niż klas, NaN w `stratify` → ValueError. Etykiety int, ujemne, `Tensor` i CuPy.
6. K-743: StratifiedKFold bez `shuffle` daje te same zbiory co scikit-learn, a z `shuffle` te same liczności na fold i klasę. 5 klas po 6 próbek w 4 foldach: rozmiary 8, 8, 7, 7. `n_splits` większe od liczności każdej klasy → ValueError. Większe od najmniejszej, ale nie od każdej → `UserWarning`.
7. Własności dla każdej klasy: trening i test rozłączne, w KFold i StratifiedKFold każda próbka w teście dokładnie raz, foldy walidacyjne rosnąco.
8. K-744: `compute_channel_mean_std` wobec NumPy w float64: N(1000, 1), 3000 próbek 3×8×8, float32 i uint8, `channel_dim` 0 i −1, `max_samples`, `get_x`, próbki różnych rozmiarów. Dziś odchylenie to 1,03; 1,71; 1,46 zamiast 1,00. NaN i inf → ValueError. Pusty zbiór → ValueError.
   `DataLoader(normalize=True)` w backendzie float64 zwraca float64 (dziś float32).
Kontrola czułości: ziarno globalnego generatora, `round` zamiast sufitu, test z początku, reszta klas zawsze w pierwszych foldach, wariancja z sum w float32, wariancja z n − 1, dzielenie przez liczbę próbek zamiast pikseli, ten sam podział w każdym kroku ShuffleSplit.

COMMIT 2 — naprawa. Jedna funkcja generatora dla `split.py` i `random_split`, jedna funkcja przydziału liczności klas (największe reszty). StratifiedKFold: przydziel klasę do foldów tak jak scikit-learn (posortowane etykiety, `y_order[i::n_splits]`). Wykonuj to w NumPy, bez pętli po próbkach.
Statystyki: średnia i wariancja łączone próbka po próbce w float64 na hoście, n = n₁ + n₂, δ = μ₂ − μ₁, M₂ = M₂₁ + M₂₂ + δ²·n₁n₂/n. Wynik jak dotąd na aktywnym urządzeniu, w typie backendu. Próbkę na GPU sprowadź do sum na jej urządzeniu, zamiast kopiować ją na host. Zmierz epokę liczenia statystyk dla 20 tys. × 3×32×32 przed i po.
Sygnatury i typy zwracane w docstringach i adnotacjach popraw na NumPy (dziś `backend.xp.ndarray` czytane przy imporcie). Na końcu uruchom też wolne testy CPU.
```

##### F6.3-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.3 na gałęzi rework: podziały i statystyki w `data/dataloader` (K-741–K-744, K-761, D-173). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.3. Zakres: commity z `git log --oneline --grep="^F6.3:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe n, rozkłady klas, `test_size` i `n_splits` (ok. 1000 konfiguracji) wobec scikit-learn: rozmiary, liczności, te same przypadki błędów.
2. Równomierność: czy każda próbka trafia do testu z tą samą częstością.
3. Statystyki na danych o skrajnych skalach (1e-6, 1e6), z dużym przesunięciem i na 100 tys. próbek.
4. Użycie indeksów z `DataLoader`, `SubsetDataset`, `ml` i `Tensor` na CPU i GTX 1060.
```

#### F6.4 — zbiory, collate i `DataLoader` (T)

**Agent · effort:** Codex · high

```text
Zadanie F6.4 (typ T — tylko testy, z jednym osobnym commitem w pyproject.toml). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-059, D-173 (pkt 1, 3, 6, 7 i 10), D-183, K-745–K-748, K-787 i Z-191.
Zakres: lunarlearn/data/dataloader/datasets.py, collate.py, dataloader.py i utils.py → tests/data/dataloader/ (nowe test_datasets.py i test_collate.py, dopisane przypadki w test_dataloader.py). `ImageDataset` i `CSVImageDataset` z transformacjami na GPU obejmuje F6.5.

COMMIT 1 — "F6.4: add the data extra": w pyproject.toml extra `data` = pillow, scipy, nltk (D-059, K-059), a w extra `dev` dodatkowo pillow. Zainstaluj pillow w lokalnym środowisku `lunarlearn`. Testy zdjęć zaczynaj od `pytest.importorskip("PIL")`, bo na podzie pillow pojawi się dopiero po następnym `setup`.

COMMIT 2 — testy:
1. Każda publiczna klasa zbioru z `lunarlearn.data.dataloader`: długość, pierwsza i ostatnia próbka, kształty, typy (tokeny int64, liczby zmiennoprzecinkowe w typie z danych), `to_tensor`, dane użytkownika bez zmian. Pliki (txt, csv, jsonl, foldery, zdjęcia) twórz w `tmp_path`.
   Brak pliku albo kolumny, pusty folder → czytelny błąd.
2. K-745: różne długości X i Y w ArrayDataset, kolumn w DictDataset, etykiet i tekstów w TextLabelDataset → ValueError w konstruktorze, z obiema długościami w komunikacie. Dziś błąd pojawia się dopiero przy odczycie próbki.
3. K-746: MixedDataset po `set_seed` daje tę samą sekwencję, `sampling_probs` zgodne z częstością (tolerancja z rozkładu dwumianowego), zerowe prawdopodobieństwo nigdy nie jest losowane, zła liczba, ujemne albo zerowa suma → ValueError.
4. K-747: TextFileDataset z `drop_last=False` obejmuje koniec tekstu: 23 tokeny przy `block_size=5` dają pięć okien, ostatnie z 3 tokenami. Ustal też wynik dla `next_token=True` i `stride` mniejszego od bloku: każdy token poza pierwszym jest celem co najmniej raz.
   `drop_last=True` bez zmian. PackedSequenceDataset sprawdź tą samą tabelą.
5. K-748: namedtuple przechodzi przez collate, `to_backend` i zamianę na `Tensor` jako ten sam typ. `SequenceDataset(truncate=False)` z za długim ciągiem → ValueError z długością i `max_len`. `normalize=True` ze strumieniem bez `mean` i `std` → ValueError, który mówi o statystykach.
   `CacheDataset(copy=True)` chroni cache przed zmianą tablicy w próbce, a docstring `copy=False` ostrzega. `ApplyToXY` importuje się z `lunarlearn.data.augmentation` i działa w AugmentedDataset na próbkach (x, y).
6. Collate: dict zachowuje kolejność kluczy pierwszej próbki (dziś `set`, więc kolejność zależy od przebiegu Pythona). Brakujący klucz, None w części próbek, napisy, skalary, tablice różnej długości, zagnieżdżenia. Każda funkcja `collate_*`: dopełnienie, maski, długości i przesunięcie etykiet wobec wyliczenia w teście.
7. DataLoader: partie wobec własnego składania w NumPy dla rozmiarów 1, 7, n i większych od n, `drop_last`, `shuffle` (każda próbka raz na epokę, ta sama kolejność po `set_seed`), strumień, własny `collate_fn`, `normalize` dla próbek, krotek i słowników, `channel_dim` 1 i −1.
   `gpu`: wynik na GPU, dane uint8 bez `normalize` zostają uint8.
   K-787 (D-183): próbki `Tensor` o równych kształtach domyślny collate składa w jeden `Tensor` z typem próbek, także etykiety i pola słownika, z `normalize` i bez. Przy różnych kształtach zostaje lista, a `normalize=True` normalizuje każdy jej element.
   Przypadki: próbki (x, y), słownik z `normalize_key`, sam obraz; `Tensor` i NumPy; równe i różne rozmiary; `channel_dim` 1 i −1; CPU i `gpu`. Próbka jako lista `[x, y]` to dalej dwa pola: normalizowane jest tylko x. Funkcje `collate_*` dalej zwracają `Tensor` jako listę, zgodnie ze swoimi docstringami.
8. Testy ochronne przed optymalizacją w F6.4N: ArrayDataset, SubsetDataset nad nim, `to_tensor=True`, tablice o typach uint8, int64, float16, float32 i float64, X bez cech (n,), Y skalarne i one-hot. Klasa użytkownika, która dziedziczy po ArrayDataset i zmienia `__getitem__`, dostaje wywołanie swojej metody dla każdej próbki.
   Zmiana `loader.mean` między epokami i przełączenie CPU/GPU między epokami działają.
Kontrola czułości: sprawdzanie długości pominięte dla jednej kolumny, `random` zamiast generatora NumPy, koniec tekstu gubiony, klucze w odwrotnej kolejności, maska dopełnienia odwrócona, etykiety LM bez przesunięcia, `drop_last` ignorowane w strumieniu, partia pobrana bez `__getitem__` podklasy, `mean` zapamiętane na stałe, normalizowany tylko pierwszy obraz z listy, lista obrazów wzięta za krotkę pól, oś kanałów partii użyta dla pojedynczego obrazu.
```

#### F6.4N — naprawa zbiorów, collate i `DataLoader`

**Agent · effort:** Codex · high

```text
Zadanie F6.4N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6.
Napraw: K-745–K-748 i K-787–K-809. Kontrakt: D-173, D-183, D-184 i prompt F6.4. Zakres zmian: lunarlearn/data/dataloader/ i lunarlearn/data/augmentation/__init__.py (eksport `ApplyToXY`).
Dwa commity naprawy, po każdym zielone testy i usunięte tylko markery naprawionych K:
  1. zbiory (`datasets.py`, `_pad_1d` i `_to_tensor_tree` w `utils.py`, eksport `ApplyToXY`): K-745–K-747, K-791–K-803, K-808 i część K-748 (za długi ciąg, `CacheDataset`, `ApplyToXY`);
  2. collate i `DataLoader`: K-787–K-790, K-804–K-807, K-809 i reszta K-748 (namedtuple we wszystkich trzech funkcjach, strumień bez statystyk). Testy namedtuple mają jeden wspólny marker, dlatego napraw je razem.
Wszystkie oczekiwane wyniki są osiągalne razem: w F6.4 na kopii poza repo z tymczasowymi poprawkami przeszły wszystkie testy z `tests/data` i `tests/train` (CPU i GTX 1060).
- Kontrole długości rób w konstruktorze jedną wspólną funkcją z `utils.py`, z obiema długościami w komunikacie. Przenieś na nią też PairedDataset (dziś `AssertionError`) i SequenceDataset.
- Decyzje D-184:
  - K-808: `size` w ImageDataset i CSVImageDataset to (H, W), a Pillow dostaje (W, H). Obie klasy nie mają docstringów, więc je napisz;
  - K-797: CSVTextDataset czyta pliki tylko z `text_root`, a brakujący plik daje FileNotFoundError. Bez `text_root` kolumna to zwykły tekst. Opisz to w docstringu;
  - K-790: próbki o różnej liczbie pól, także listy różnej długości w polu słownika, dają ValueError z liczbami pól;
  - K-798: brak kolumny daje ValueError z nazwą kolumny i listą kolumn pliku. JSONLTextDataset z tokenizerem i wierszem bez `text_key` też daje ValueError, a pełne wiersze zwraca `text_key=None`;
  - K-747: TextFileDataset kończy się krótszym oknem, a PackedSequenceDataset dalej cofa ostatni blok, żeby miał pełny rozmiar. Opisz różnicę w obu docstringach;
  - K-799: ImageDataset i TextFolderDataset bez żadnej próbki dają błąd z nazwą folderu. Pusty folder jednej klasy obok niepustych nie jest błędem.
- LazyDataset, ConcatDataset i MixedDataset oddają próbkę bazową bez rozpakowywania (K-791). Indeks spoza zakresu daje IndexError, a ujemny liczy się od końca (K-792).
- Etykietę one-hot twórz jedną wspólną funkcją, która odrzuca wartości spoza [0, liczba klas) (K-802).
- Statystyki dla słowników licz z pola `normalize_key` przez `get_x`, a słownik bez tego pola daje błąd (K-804).
- Namedtuple: `type(x)(*pola)`, gdy typ ma `_fields`, w jednej funkcji pomocniczej używanej przez `_collate`, `to_backend` i `_to_tensor_tree`.
- `_collate` dla słowników: kolejność kluczy pierwszej próbki, potem nowe klucze w kolejności pojawienia się.
- `_try_stack_np` i `_try_stack` łapią każdy wyjątek. Zawęź je do niezgodnych kształtów, żeby inne błędy były widoczne.
- Wspólny krok partii w `DataLoader.__iter__` (collate, przeniesienie, normalizacja, `Tensor`) jest w kodzie trzy razy. Zostaw jedną metodę.
- K-787 (D-183): `_collate` składa próbki `Tensor` o równych kształtach przez `ops.stack`, a przy różnych zostawia listę. W `DataLoader` lista w miejscu wejścia jest normalizowana element po elemencie, z osią kanałów próbki (`channel_dim - 1` dla dodatniego `channel_dim`).
  Po collate nie widać, czy lista to pola próbki, czy obrazy różnych rozmiarów, więc rozstrzyga typ pierwszej próbki: tablica albo `Tensor` nie ma pól. Taka naprawa przeszła na kopii poza repo (CPU i GTX 1060, także 1509 testów CPU z `tests/data`, `tests/train` i `tests/examples`).
- `compute_channel_mean_std` dla próbek CuPy zostaje bez zmian, choć dla małych obrazów kopia na host byłaby szybsza (Z-235, D-183).
- Kolejność próbek (`backend.xp.random.permutation`) zostaje bez zmian.
Optymalizacja (Z-191), osobny commit "F6.4N: speed up …":
  - cała partia jednym indeksowaniem, gdy zbiór to potrafi, a `collate_fn` jest domyślne: prywatna metoda zbioru (np. `_get_batch(indices)`) w ArrayDataset i SubsetDataset nad takim zbiorem. Metodę omijaj, gdy podklasa zmienia `__getitem__`. Wynik identyczny z obecnym co do wartości i typów.
    Pomiar z sondy, epoka 20 tys. × 3×32×32, partia 128: CPU 251 → 102 ms, GTX 1060 255 → 194 ms, z `normalize` 489 → 333 i 327 → 248 ms;
  - `mean` i `std` na urządzeniu zamieniaj raz, a ponownie tylko po zmianie wartości, urządzenia albo typu.
Zmierz też epokę MNIST z examples i partię 32, żeby mała partia nie straciła.
```

##### F6.4N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F6.4 (testy) i F6.4N (naprawa) na gałęzi rework: zbiory, collate i `DataLoader`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F6.4:"` i `git log --oneline --grep="^F6.4N:"`. K-810 (kolumna napisów NumPy w `DictDataset`) jest znane i zaplanowane w F6.6b (D-185, D-190).

Oprócz punktów szablonu sprawdź:
1. Partie przed i po F6.4N bitowo takie same dla losowych zbiorów, typów i rozmiarów partii, na CPU i GTX 1060. Krótki trening MLP z tym samym ziarnem daje te same wagi.
2. Szybka ścieżka: podklasy ArrayDataset, SubsetDataset nad SubsetDataset, AugmentedDataset i CacheDataset nad ArrayDataset, indeksy ujemne i NumPy.
3. Wszystkie `collate_*` na partiach z pustym ciągiem, jedną próbką i różnymi zestawami kluczy.
4. Pamięć: `DataLoader` nie trzyma poprzednich partii ani kopii całego zbioru na GPU.
5. K-787 (D-183): ten sam zbiór raz jako NumPy, raz jako `Tensor` daje takie same partie, z `normalize` i bez, także z własnym `collate_fn`, który zwraca listę.
6. D-184 i K-788–K-809: sześć decyzji wdrożonych i opisanych w docstringach. Sprawdź losowe próbki z None, brakującymi kluczami i zagnieżdżeniami w różnej kolejności: kolejność próbek nie zmienia zestawu kluczy ani typów pól.
```

#### F6.5 — augmentacja obrazów (T)

**Agent · effort:** Codex · high

```text
Zadanie F6.5 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-173 (pkt 1–4 i 9), K-750–K-753, K-755, K-757 i Z-191.
Zakres: lunarlearn/data/augmentation/base.py, image.py i pomocniki obrazów z utils.py, `ImageDataset` i `CSVImageDataset` z transformacjami → tests/data/augmentation/test_base.py, test_image.py i test_image_utils.py.

Kontrakt obrazów (D-173): wejście (C, H, W) z NumPy albo CuPy. uint8 jest zamieniane na [0, 1] przez dzielenie przez 255, inne typy całkowite i bool → ValueError. Wynik ma zawsze typ backendu, także gdy transformacja nie została wylosowana, żeby partia miała jeden typ i skalę.
Wynik jest na urządzeniu wejścia, niezależnie od aktywnego backendu. Wejście nie jest zmieniane.

1. Wspólna tabela wszystkich publicznych transformacji obrazu: kształt, typ, urządzenie, wejście bez zmian, `p=0` daje sam obraz po zamianie typu, powtarzalność po `set_seed`, te same wartości na CPU i GPU przy tym samym ziarnie (`gpu`), C = 1 i 3, obraz niekwadratowy.
   K-750: wynik dla uint8 równy wynikowi dla tego samego obrazu podzielonego przez 255. K-757 (`gpu`): próbka NumPy przy aktywnym GPU wraca jako NumPy, a tablica CuPy jako CuPy.
2. Geometria: `_grid_sample_chw`, `resize_chw` i `affine_chw` wobec torch (`grid_sample`, `interpolate(align_corners=True)`), `bilinear` i `nearest`, dopełnienie zerami i brzegiem. Transformacje z zakresem zwiniętym do punktu: obrót o 0 i 90°, przesunięcie o całe piksele, skala 1 i 2, ścinanie wobec macierzy z definicji.
   Dwa odbicia dają obraz wyjściowy. K-751 (`gpu`): RandomPerspective i `_homography_from_4pts`, która ma przenosić cztery punkty dokładnie na zadane miejsca.
3. RandomCropPadResize (K-753): wynik zawsze `out_size`. Obraz po dopełnieniu mniejszy od `out_size` jest najpierw skalowany tak, żeby wycinek się zmieścił (24×32 przy (40, 40) daje 40×40, dziś 32×40). Bez skalowania zostaje zwykły losowy wycinek z dopełnieniem. CenterCrop, FiveCrop i TenCrop: wycinki z definicji, a obraz za mały → ValueError.
4. Rozmycie (K-752): GaussianBlur i MotionBlur wobec `conv2d` z torch i dopełnienia `reflect`. Stały obraz pozostaje stały (dziś 0,49 w rogu). Jądro większe od obrazu nie daje błędu ani zmiany stałego obrazu: ustal dopełnienie w takim przypadku i opisz je. `MotionBlur(ksize)` parzyste albo < 1 → ValueError w konstruktorze.
5. Kolor i szum: jasność, kontrast, nasycenie, gamma, odwrócenie, solaryzacja, posteryzacja i wyrównanie histogramu wobec wzorów w NumPy. Zakres wyniku [0, 1]. Średnia i odchylenie szumu z tolerancją. RandomErasing, Cutout, GridMask, SaltPepperNoise i RandomChannelDropout: zmienione są tylko wylosowane piksele, a ich udział zgadza się z argumentem.
   Normalize wobec wzoru, także po przełączeniu urządzenia po utworzeniu obiektu.
6. NaN w obrazie float przechodzi przez transformację bez wyjątku. Transformacja, która zamienia wartości na indeksy (HistogramEqualize), zgłasza ValueError.
7. Mixup i cutmix (K-755): etykiety one-hot i ułamkowe wobec wzoru λ·y + (1 − λ)·y[perm], z λ z faktycznego pola w cutmix. Etykiety całkowite bez `num_classes` → ValueError, a z nowym argumentem `num_classes` wynik (N, K) z sumą 1. `alpha=0` nie zmienia danych, `alpha<0` → ValueError.
   Wejście `Tensor` daje `Tensor`, tablica tablicę. Wynik X w typie backendu, dla uint8 podzielony przez 255.
8. Compose, RandomApply, RandomChoice, ApplyToXY, ApplyToKey: kolejność, prawdopodobieństwo, krotki dłuższe niż 2 i słowniki. ImageDataset i CSVImageDataset z RandomAffine i ColorJitter na małych plikach PNG, CPU i `gpu` (K-757, dziś `TypeError`).
Kontrola czułości: brak dzielenia przez 255, typ wejścia zamiast typu backendu przy `p=0`, zamienione osie x i y w `affine_chw`, macierz odwrotna zamiast prostej, dopełnienie zerami w rozmyciu, λ sprzed przycięcia ramki w cutmix, inna permutacja dla X i Y, `xp.random` zamiast generatora hosta, zapis do wejścia w RandomErasing.
```

#### F6.5N — naprawa augmentacji obrazów

**Agent · effort:** Codex · high

```text
Zadanie F6.5N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6.
Napraw: K-750–K-753, K-755 w image.py, K-757 i K-816–K-828 (razem wszystkie K z xfaili F6.5). Kontrakt: D-173, D-188 i prompt F6.5. Przeczytaj też sekcję „F6.5” w docs/STATUS.md §1 i konwencję „Testy transformacji obrazu” w §5. Zakres zmian: lunarlearn/data/augmentation/base.py, image.py, utils.py oraz `ImageDataset` i `CSVImageDataset` w data/dataloader/datasets.py.
- Losowanie: `_rand`, `_randint`, `_choice` i `_permutation` z utils.py przestaw na `np.random` i używaj ich w całym `base.py` i `image.py` (z dodaną `_uniform`). Szum i pola przesunięć losuj w NumPy i przenoś na urządzenie obrazu. Te pomocniki są też w `tabular.py`, `time.py` i `text.py`, więc uruchom całe `tests/data/`.
- Urządzenie: moduł tablic bierz z wejścia (`backend.get_array_module(img)`), a nie z `backend.xp`. Wspólne przygotowanie obrazu (typ, skala, urządzenie) zostaje w `_as_float_img`. Pomocniki geometrii dostają już przygotowany obraz.
- Macierze 2×3 i homografię licz na hoście w zwykłych liczbach. `_homography_from_4pts` rozwiązuje układ 8×8 w NumPy w float64 (K-751).
- Normalize trzyma `mean` i `std` w NumPy, a przenosi je przy wywołaniu.
- Mixup i cutmix: wspólna kontrola etykiet w utils.py, bo F6.6 użyje jej w `timeseries_mixup_batch` i `tabular_mixup_batch`. `_one_hot_if_needed` już istnieje: wykorzystaj ją, ale liczby klas nie zgaduj z danych.
- K-816 to losowanie na hoście z punktu wyżej. Generator wołaj jako `np.random.uniform(...)` itd., bez importu nazw z `numpy.random`, bo testy podmieniają te funkcje w module.
- K-817: w `_grid_sample_chw` z dopełnieniem zerami każdy sąsiad spoza obrazu liczy się jako 0, jak w `grid_sample` z torch.
- K-818 (D-188): `scale` większe od 1 powiększa w RandomZoom i RandomAffine, czyli współrzędne wyjścia dzieli się przez `scale`.
- K-819: wycinek większy od obrazu → ValueError w `center_crop_chw`, CenterCrop, FiveCrop i TenCrop.
- K-820 i K-821: HistogramEqualize liczy przedział tak samo w histogramie i przy odczycie (`x·bins`, najwyżej `bins − 1`), a NaN → ValueError.
- K-822 (D-188): siatka GridMask jest okresowa na całym obrazie, razem z pasami uciętymi przez górny i lewy brzeg.
- K-823 (D-188): FakeJPEGArtifacts zaokrągla różnicę od średniej bloku, osobno w każdym kanale, więc granice bloków są widoczne.
- K-824 (D-188): Normalize z liczbą `mean` albo `std` inną niż 1 i niż liczba kanałów → ValueError.
- K-825 i K-827: `alpha < 0` → ValueError, a `alpha=0` w mixup zwraca X i Y bez mieszania, żeby NaN nie przechodził między próbkami.
- K-826: RandomPerspective dla obrazu o boku 1 działa bez błędu (na kopii wystarczyły rogi w odległości co najmniej 1).
- K-828 (D-188): `Posterize(bits < 1)` i `GaussianBlur` z dolnym końcem `sigma` ≤ 0 → ValueError w konstruktorze.
- Dopełnienie rozmycia (K-752) przy jądrze większym od obrazu: wielokrotne odbicie jak `np.pad(mode="reflect")`, a oś z jednym pikselem powtarza ten piksel.
- Docstringi: kierunek `scale`, znaczenie `ratio` i `block`, zakres [0, 1], miejsce Normalize (po transformacjach koloru, które przycinają do [0, 1]), a w RandomApply i RandomChoice uwaga, że obraz uint8, którego nie obejmie wylosowana transformacja, zostaje nieprzeskalowany.
Optymalizacja (Z-191). Losowanie na hoście jest częścią naprawy: jeden `float(xp.random.uniform())` kosztuje na GTX 1060 207 µs, a w NumPy 3 µs. Osobny commit "F6.5N: speed up …":
  - `_conv1d_h` i `_conv1d_v` mają pętlę po wszystkich kolumnach i wierszach. Sumuj po pozycjach jądra: Σ_k jądro[k]·obraz przesunięty o k, czyli 2r + 1 kroków zamiast W. Używa ich też ElasticTransform.
  - Zmierz na obrazie 3×32×32 i 3×224×224. Punkt odniesienia z sondy (CPU / GTX 1060, ms na obraz 3×32×32): RandomAffine 0,5 / 7,0, ColorJitter 0,15 / 2,7, GaussianBlur 0,9 / 11, ElasticTransform 2,0 / 24.
```

##### F6.5N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F6.5 (testy) i F6.5N (naprawa) na gałęzi rework: augmentacja obrazów. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F6.5:"` i `git log --oneline --grep="^F6.5N:"`.

Oprócz punktów szablonu sprawdź:
1. Obejrzyj wyniki: siatka jednego zdjęcia po każdej transformacji (zapis PNG poza repo). Kierunek obrotu i przesunięcia, brzegi, kolory.
2. Losowe parametry geometrii wobec torch, obrazy 1×1, 1×N i bardzo wydłużone.
3. Rozkłady: czy `p` i zakresy są zgodne z argumentami (10 tys. losowań), a kolejne transformacje w Compose losują niezależnie.
4. Wszystkie transformacje na float32 i float64, uint8, CPU i GTX 1060, przy aktywnym drugim urządzeniu.
5. Mixup i cutmix ze stratą CrossEntropy z miękkimi etykietami w krótkim treningu.
6. D-188: `scale=2` powiększa, siatka GridMask jest pełna przy brzegach, a bloki FakeJPEGArtifacts widać na obrazie. Udział usuniętych pikseli w GridMask i RandomErasing dla domyślnych argumentów, także na obrazach wydłużonych.
```

#### F6.6 — augmentacja szeregów, tabel i tekstu, poprawki obrazów (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F6.6 (typ T+N: najpierw commit z testami, potem commit z naprawą i „speed up”, a na końcu osobna para commitów dla K-829–K-833 w augmentacji obrazów). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-173 (pkt 1–4 i 9), D-189, K-749, K-754, K-755, K-756 i K-829–K-834, a także sekcję „Przegląd F6.5N-C”.
Zakres testów: tests/data/augmentation/test_time.py, test_tabular.py i test_text.py. Zakres naprawy: lunarlearn/data/augmentation/time.py, tabular.py, text.py i ich pomocniki w utils.py. Losowanie na hoście i kontrola etykiet mixup są już w utils.py po F6.5N. Tylko dla K-829–K-833: test_image.py, test_image_utils.py, image.py i utils.py w augmentacji. `tokenizer` i `data/dataloader` obejmuje F6.6b.
Jeśli testy samych tabel znajdą więcej niż ok. 6 nowych K, zrób tylko COMMIT 1 i zgłoś propozycję podziału naprawy. Commitów dla K-829–K-833 to nie dotyczy.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. Wspólna tabela transformacji (szereg (T,) i (C, T), wiersz (F,), tekst, numery tokenów): kształt, typ, urządzenie wejścia, wejście bez zmian, `p=0`, powtarzalność po `set_seed`, zgodność CPU i GPU, NaN przechodzi.
2. Szeregi. K-749: `_smooth1d` wobec średniej ruchomej z odbiciem policzonej w teście, długość T dla parzystego i nieparzystego `k`, także `k` > T. MagnitudeWarp i TimeWarp zachowują 64 punkty (dziś ValueError i 63). `sigma=0` nie zmienia danych.
   TimeShift, Permutation, TimeMask, WindowSlicing i FrequencyDropout: własności (te same wartości w innej kolejności, udział wyzerowanych punktów, usunięte pasmo w FFT).
3. Tabele. K-754: GaussianJitter i QuantizationNoise bez `feature_std` (i bez `step`) dla jednego wiersza → ValueError z radą, w konstruktorze. Z `feature_std`: odchylenie szumu σ·std każdej cechy, siatka kwantyzacji q·std.
   FeatureDropout, RandomImputationNoise, `bootstrap_resample`, `rare_category_*` i CategorySwapWithinClass wobec definicji.
4. SMOTE, Borderline-SMOTE i ADASYN: nowe próbki leżą na odcinkach między próbką klasy mniejszościowej a jednym z jej k sąsiadów (sprawdź geometrycznie), pierwsze n wierszy bez zmian, liczności i etykiety według `n_samples`, klasa z jedną próbką i `k` większe od liczności. NaN i inf w X → ValueError. Liczba próbek zagrożonych w Borderline i wagi w ADASYN wobec wzorów z publikacji.
5. K-755: `timeseries_mixup_batch` i `tabular_mixup_batch` jak w F6.5 pkt 7. W tabelach etykiety całkowite bez `num_classes` też dają ValueError, a regresję oznacza y w typie zmiennoprzecinkowym.
6. Tekst. K-756: `simple_word_detokenize(simple_word_tokenize(x))` odtwarza zwykłe zdania z apostrofami, nawiasami, cudzysłowami, łącznikami i liczbami („isn't”, „fast (really)”, „state-of-the-art”, „3.14”). Transformacja z `p=0` albo bez wylosowanej zmiany zwraca tekst bez zmian.
   Usuwanie, zamiana i wstawianie słów: liczby słów i zbiory słów. TokenDropoutIds i SpanMaskingIds: tokeny specjalne nietknięte, udział zamaskowanych. SynonymReplacement z własnym słownikiem.
Kontrola czułości: suma skumulowana bez zera na początku, odbicie z powtórzonym brzegiem, odchylenie jednego wiersza zamiast `feature_std`, SMOTE do losowej próbki zamiast sąsiada, λ poza [0, 1], sąsiedzi z klasy większościowej, synonimy zmieniające wielkość pierwszej litery, spacja przed nawiasem zamykającym.

COMMIT 2 — naprawa według D-173 i listy wyżej.
- `_smooth1d`: suma skumulowana z zerem na początku, c[i + k] − c[i], a dopełnienie k // 2 z lewej i k − 1 − k // 2 z prawej, więc wynik ma T wartości także dla parzystego `k`.
- Tekst: zamiast zgadywać odstępy, zachowuj je przy podziale na słowa. Nazwy publicznych funkcji zostają.
- Moduł tablic bierz z wejścia, a statystyki z konstruktora trzymaj w NumPy, jak Normalize po F6.5N.
Optymalizacja, osobny commit "F6.6: speed up …": SMOTE, Borderline-SMOTE i ADASYN mają pętlę po nowych próbkach z odczytem hosta. Wylosuj indeksy i λ naraz i policz wszystkie próbki jednym wyrażeniem. Liczności klas (`xp.sum(y == c)` w pętli) to `unique` z `return_counts`. Zmierz dla 2000 próbek i 20 cech.

K-829–K-833, osobna para commitów (testy, potem naprawa) w augmentacji obrazów, niezależna od pozostałych (Z-241, D-189). K-831–K-833 zmieniają wyniki przy tym samym ziarnie. Zapisz to w STATUS.md.
- K-829, `HistogramEqualize`: najpierw zmierz, dopiero potem decyduj (Z-243, D-192). Spowolnienie zmierzono w jednym procesie na wersję, a w 10 procesach się nie potwierdziło. Porównaj `72164d4` i `44b22f9` przez `scripts/compare.py --processes 10 --device cpu --device gpu`,
  zdjęcie (np. `china.jpg` z sklearn) i szum, 3×32×32, 3×224×224 i 3×400×400, dwa razy.
  Jeśli na CPU zdjęcie jest w obu przebiegach wolniejsze o ponad 3% z wynikiem `clear`, wróć do pętli po kanałach (`git show 72164d4:lunarlearn/data/augmentation/image.py`), z wynikiem bitowo bez zmian. Strata na GTX 1060 jest wtedy przyjęta (D-189).
  W przeciwnym razie nie zmieniaj kodu, a K-829 zamknij jako niepotwierdzone, z tabelą pomiaru w STATUS.md. Bez testu i xfail.
- K-830: `mode` spoza „bilinear” i „nearest” oraz `padding` spoza „zeros” i „border” → ValueError z nazwą, wartością i listą dozwolonych. Transformacje sprawdzają to w konstruktorze wspólnym pomocnikiem, a `_grid_sample_chw` przy wywołaniu, bo pomocników geometrii można użyć bez transformacji. Dotyczy wszystkich klas z tymi argumentami, także RandomCropPadResize i ElasticTransform.
- K-831, `GridMask`: wylosowany okres to najwyżej krótszy bok obrazu, d = min(d, H, W), więc na obrazie o bokach co najmniej 2 px i z `ratio` < 1 zawsze coś zostaje. Na obrazie o boku 1 pas ma szerokość int(1 · ratio) = 0, więc nic nie znika: opisz to w docstringu.
  Test: 8×128 i 16×16 z argumentami domyślnymi, 500 losowań, żaden obraz nie jest cały czarny. Dla obrazów, których krótszy bok jest nie mniejszy niż górny koniec `d`, wynik przy tym samym ziarnie bez zmian.
- K-832, `RandomErasing` i `Cutout`: logarytm `aspect` jednostajny, czyli exp(U(log r0, log r1)), jak w torchvision. Do 10 prób losowania pola i proporcji, aż prostokąt zmieści się w obrazie. Gdy żadna się nie zmieści, użyj ostatniej z uciętymi bokami, jak dziś (torchvision zwraca wtedy obraz bez zmian, a `p` ma u nas oznaczać prawdopodobieństwo zmiany).
  Końce `aspect` ≤ 0 → ValueError w konstruktorze. Testy: udział wysokich i szerokich prostokątów na obrazie kwadratowym po ok. 50% dla domyślnego `aspect` (0,3; 3,3), a boki każdego prostokąta zgodne z zakresem pola i proporcji do zaokrąglenia, gdy się mieści. Obraz 1×100 dalej działa.
- K-833, `ColorJitter`: mnożnik kontrastu i nasycenia z [max(0, 1 − c), 1 + c]. Dla c ≤ 1 wynik przy tym samym ziarnie bez zmian. Test: `contrast=1.5` i `saturation=1.5` na dolnym końcu dają średnią kanału i obraz szary. Popraw zakres w docstringu.
- K-834 (naprawia ją F6.6a): w docstringach `mixup_batch`, `cutmix_batch`, `timeseries_mixup_batch` i `tabular_mixup_batch` zamiast „straty, która przyjmuje miękkie etykiety” wskaż `KLDivergence` na prawdopodobieństwach z softmax: gradient jest ten sam co entropii krzyżowej.
- Kontrola czułości: każda z napraw K-830–K-833 cofnięta osobno, kontrola `mode` i `padding` osobno, `d` ograniczone tylko przez H, jedna próba zamiast 10, jednostajny `aspect` zamiast logarytmu, ograniczenie do 0 tylko w kontraście.
```

##### F6.6-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.6 na gałęzi rework: augmentacja szeregów, tabel i tekstu (K-749, K-754–K-756, D-173) oraz poprawki augmentacji obrazów (K-829–K-833, D-189). K-835–K-851 znalazło i naprawiło samo zadanie. Zachowania przyjęte w D-193 nie są błędami. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.6. Zakres: commity z `git log --oneline --grep="^F6.6:"`.

Oprócz punktów szablonu sprawdź:
1. SMOTE, Borderline-SMOTE i ADASYN na losowych danych: geometria nowych próbek, rozkład po sąsiadach i klasach, kilka klas mniejszościowych, etykiety ujemne.
2. Szeregi o długości 1, 2 i 1000, jeden i wiele kanałów, wszystkie parametry na granicach zakresu.
3. Podział i składanie tekstu na kilku akapitach prawdziwego tekstu, także z wierszami i wieloma odstępami.
4. Ta sama wartość na CPU i GTX 1060 przy tym samym ziarnie.
5. K-829–K-833: udział usuniętych pikseli w GridMask i RandomErasing oraz proporcje prostokątów na obrazach od 1×100 do 224×224 wobec tabeli z „Przegląd F6.5N-C”, pomiar K-829 przez `scripts/compare.py` i zgodność decyzji z regułą z promptu F6.6 (D-192), wyniki pozostałych transformacji przy tym samym ziarnie bitowo bez zmian.
```

#### F6.6a — miękkie etykiety w `CrossEntropy` (F)

**Agent · effort:** Codex · high

```text
Zadanie F6.6a (typ F — nowa funkcja, D-189). Szablon: docs/PLAN.md §5.3. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-176, D-189, K-834 i sekcję „F6.0a” (część 1).
API poniżej jest rozstrzygnięte przez właściciela, więc nie czekaj na akceptację projektu. Zatrzymaj się tylko wtedy, gdy kod wymaga odstępstwa.
Zakres: `ops.cross_entropy` (core/tensor/ops.py), `CrossEntropy` (nn/loss/loss.py), ich testy i docstringi funkcji mixup. `nll_loss` i metryki zostają bez zmian.

Dziś `CrossEntropy` przyjmuje tylko numery klas, więc wynik `mixup_batch` i `cutmix_batch` daje `ValueError: target must have shape (8,)`.
- Zmiennoprzecinkowy `target` w kształcie logitów (ta sama oś klas) to prawdopodobieństwa klas, jak w torch. Podpisy funkcji się nie zmieniają. Wzór, n to liczba pozycji, czyli rozmiar logitów bez osi klas: L = −1/n · Σ_i Σ_c y_ic · log p_ic. Z `label_smoothing` = α najpierw y' = (1 − α)·y + α/C.
- Wiersze y nie są sprawdzane ani normalizowane do sumy 1, jak w torch. Opisz to w docstringu. Nie dodawaj odczytu hosta.
- Całkowity `target` w kształcie logitów (one-hot int) → ValueError z radą, żeby zamienić go na typ zmiennoprzecinkowy. Zmiennoprzecinkowy `target` w innym kształcie → ValueError. `ignore_index` razem z prawdopodobieństwami → ValueError, bo nie ma numeru klasy do porównania.
- Gradient po logitach to (p − y')/n dla `epsilon=0`. Gradient po `target`, gdy ma `requires_grad=True`, jak w torch.
- Ścieżka z numerami klas daje bitowo ten sam wynik i gradient co dziś i nie jest wolniejsza (zmierz na CPU i GTX 1060), bo zależą od niej M1–M3.
- `accuracy` w `Trainer` już dziś bierze argmax z etykiet (N, C), więc jej nie zmieniaj. Dla mieszanych etykiet to zgodność z klasą o większym udziale: dopisz to do docstringa. Klasa `Accuracy` i pokrewne metryki dalej odrzucają ułamkowe etykiety.
- Testy: `torch.nn.functional.cross_entropy` (wartość i oba gradienty) dla (N, C), (N, C, H, W) z axis=1 i (N, T, C) z osią klas na końcu, z `label_smoothing` i bez, `epsilon=0`. One-hot float daje ten sam wynik co numery klas. `check_grad`. Wyjątki z listy wyżej. `autocast` i hooki (`gpu`), tak jak w dotychczasowych testach straty.
  Wynik `mixup_batch` i `cutmix_batch` przechodzi przez `CrossEntropy` i `Trainer` na CPU i GPU (jeden krok, wagi się zmieniają).
- W docstringach czterech funkcji mixup wskaż `CrossEntropy` zamiast obejścia z `KLDivergence` wpisanego w F6.6.
- Osobny commit „F6.6a: remove unused augmentation helpers” (Z-244, D-193): usuń `_linspace` i `_is_xp_array` z `lunarlearn/data/augmentation/utils.py`, bo nic ich nie używa. Przed usunięciem sprawdź to przez `git grep`.
  `_is_xp_array` w `lunarlearn/data/dataloader/utils.py` to osobna funkcja, która jest używana, więc zostaje. Argument `eps` w `GaussianJitter` też zostaje.
Kontrola czułości: dzielenie przez n·C, suma po złej osi, smoothing bez (1 − α), `ignore_index` przyjęty po cichu, całkowity one-hot przyjęty, brak gradientu po `target`.
Zadanie zmienia rdzeń, więc uruchom też wolne testy CPU (AGENTS.md §7).
```

##### F6.6a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.6a na gałęzi rework: miękkie etykiety w `CrossEntropy` (K-834, D-189). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.6a. Zakres: commity z `git log --oneline --grep="^F6.6a:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe kształty, osie, typy, `label_smoothing` i `epsilon` wobec torch, wartość i gradienty, CPU i GTX 1060.
2. Ścieżka z numerami klas bitowo jak przed zadaniem i nie wolniejsza.
3. Krótki trening z mixup i cutmix przez `Trainer`, na GTX 1060 także z AMP.
```

#### F6.6b — poprawki `tokenizer` i `DataLoader` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F6.6b (typ T+N, D-190). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-173 (pkt 7, 8 i 10), D-181, D-182, D-183, D-185, D-187, K-780–K-784 i K-810–K-815, a także sekcję „Przegląd F6.4N-C”.
Trzy pary commitów „F6.6b: …” (testy z xfail, potem naprawa): K-810–K-815, K-780, K-781–K-784. Do tego dwa osobne commity „speed up”: `DataLoader` po K-810–K-815 i BPE po K-781–K-784. Zacznij od K-810–K-815, bo K-811 to regresja. Obie części są niezależne: jeśli nie zdążysz, skończ bieżącą parę, zacommituj i wpisz w STATUS.md, co zostało.
Zakres: tests/tokenizer/ i lunarlearn/tokenizer/ oraz tests/data/dataloader/ i lunarlearn/data/dataloader/. Augmentację obejmuje F6.6.

K-810–K-815, osobna para commitów (testy, potem naprawa), niezależna od pozostałych (D-185, D-187). K-811 to regresja z F6.4N, więc ta para idzie jako pierwsza.
K-810:
- `DictDataset.__getitem__` zamienia skalary NumPy na tablice bez osi, a `np.str_` też jest skalarem NumPy. Pomiń napisy przy tej zamianie. Liczby zostają bez zmian: tablica bez osi albo `Tensor`.
- Testy z kolumną `np.array(["a", "b"])` i z wierszem, w którym jest `np.str_`, z `to_tensor` i bez: próbka zawiera napis, a partia z `DataLoader` listę napisów, tak jak dla kolumny podanej jako lista. Fixture `device`, bo na GPU błąd to dziś `ValueError: Unsupported dtype <U1`.
- Kontrola czułości: naprawa cofnięta oraz warunek, który pomija także liczby.
K-811 (`DataLoader._normalize_batch` i `_normalize_input`), `normalize=True` z własnym `collate_fn`:
- Lista z collate to osobne obrazy tylko wtedy, gdy próbki są tablicami albo `Tensor`, lista ma tyle elementów, ile próbek, a każdy element ma tyle osi, co jego próbka. W przeciwnym razie to lista pól i normalizowane jest tylko pierwsze.
- Wejście złożone z kilku gotowych partii, `((X1, X2), y)`, daje ValueError, także gdy N równa się liczbie kanałów. Lista osobnych obrazów `([x1, x2], y)` i listy liczb zamienione na tablice (`test_list_input_converted_by_a_custom_collate`) działają dalej.
- Testy: `[X, lengths]` dla N różnego od liczby kanałów, N równego liczbie kanałów i jednego kanału, próbki NumPy i `Tensor`, wynik taki jak dla krotki, `lengths` bez zmian. Fixture `device`.
- Sama liczba elementów i osi nie rozstrzyga każdego przypadku (dwa pola 1D z dwóch próbek 1D). Opisz regułę w docstringu `DataLoader` i zalecaj krotkę dla pól. Dopisz tam też ValueError dla próbek o różnej liczbie pól (D-184 pkt 3).
K-812–K-815:
- K-812: `collate_clip` zwraca `text`, `text_pos` i `text_neg`, gdy pole ma dowolna próbka, z None dla pozostałych. Zestaw kluczy nie zależy od kolejności próbek. Partia z samym `text` albo z samymi parami bez zmian. `track_ids` w `collate_tracking` zostaje z pierwszej próbki.
- K-813: `collate_pad_fields` pomija z próbek tylko te pola `attention_mask` i `lengths`, które samo tworzy. Pozostałe zwraca jako listę. Popraw zdanie docstringa o `Tensor` w pierwszej próbce.
- K-814: `boxes=[]` w `collate_detection` daje float32 (0, 4). Tablice (K, 4) bez zmian.
- K-815: `MixedDataset` z pustym zbiorem i dodatnią wagą (także domyślną) → ValueError w konstruktorze z numerem zbioru. Pusty zbiór z wagą 0 jest dozwolony.
- Kontrola czułości: każda naprawa cofnięta, a w K-811 osobno pominięta liczba elementów i pominięta liczba osi.

Przyspieszenie `DataLoader`, osobny commit "F6.6b: speed up …" po K-810–K-815 (Z-239, D-187). Zwykła ścieżka zwolniła w F6.4N na CPU o 10–12% (obrazy) i 56–72% (wektory 16).
- `_try_stack`: `a.shape` zamiast `np.shape(a)` dla tablic i moduł z pierwszej tablicy. Prototyp z F6.4N-C usuwa całą stratę dla obrazów i część dla wektorów. Resztę znajdź profilowaniem (`_read_batch`, `_make_batch`, `_collate`).
- `_get_batch` dla `DictDataset` z kolumn i `PairedDataset`, gdy wszystkie pola to tablice NumPy z liczbami. Warunki jak w `ArrayDataset`: podklasa z własnym `__getitem__`, napisy i obca kolejność bajtów idą zwykłą ścieżką. `DataLoader._read_batch` zakłada dziś krotkę (x, y), więc obsłuż też słownik i `normalize_key`.
- W strumieniu nie trzymaj listy próbek przez `yield`.
- Partie bitowo takie same jak przed zmianą (porównanie losowe poza repo, CPU i GTX 1060), a testy ochronne dla nowych `_get_batch` dopisz w commicie z testami do K-810–K-815.
- Pomiar (§6.1a) naprzemiennie w osobnych procesach, 20 tys. próbek. Czasy z F6.4N-C (i5-4460, przed F6.4N / teraz): `PairedDataset` z obrazami 3×32×32, partia 128: 243 / 273 ms, `DictDataset` z kolumn 299 / 329 ms, `PairedDataset` z wektorami 16: partia 128 36 / 56 ms, partia 8 114 / 196 ms.

K-780, pierwsza para commitów (testy, potem naprawa) w `tokenizer`. Tekst `<pad>`, `<unk>`, `<bos>` i `<eos>` w Unigram jest zwykłym tekstem, jak w BPE (D-181).
- Kontrakt przy `add_special_tokens=True`: te cztery napisy nie są kawałkami przy liczeniu podciągów (`_init_vocab`), w kroku E (`_forward`) ani w Viterbim (`encode`). Tekst `<eos>` dzieli się na inne kawałki, np. `<eos` i `>`, a numer tokenu specjalnego dają tylko `add_bos`, `add_eos` i nieznany znak.
  Przy `add_special_tokens=False` są zwykłymi kawałkami, a `add_bos` i `add_eos` nic nie dodają. Dziś dokładają zwykły kawałek `<eos>`, jeśli był w korpusie. Format pliku się nie zmienia, a stare pliki dalej się wczytują.
- Testy: `decode(encode(x)) == x` i brak numerów specjalnych w `encode(x)` dla „ab<eos>cd” po treningu (`vocab_size=200`, `max_iters=8`) na pięciu zdaniach „abcd xyz qrst” i jednym „<poems>” (dziś „abcd”), dla czterech napisów w korpusie i w tekście oraz po zapisie i odczycie.
  `forward_backward` wobec wyliczenia segmentacji, gdy zdanie zawiera `<eos>`: token specjalny nie dostaje liczności. Oba ustawienia `add_special_tokens`, z `add_bos` i `add_eos` i bez nich.
- Kontrola czułości: pominięcie warunku osobno w `_init_vocab`, `_forward` i `encode`, warunek działający także przy `add_special_tokens=False`, `add_eos` bez sprawdzenia tego ustawienia.

K-781–K-784, druga para commitów (testy, potem naprawa) po K-780 (D-182).
- K-781, `PRESETS["code"]`: identyfikator to `[^\W\d]\w*` zamiast `[A-Za-z_]\w*`, więc litery spoza ASCII nie giną. Tekst ASCII dzieli się tak jak dotąd. Test: połączone kawałki odtwarzają „x = "żółw 你好"”, a podział kodu w ASCII jest taki jak przy starym wyrażeniu wpisanym w teście.
- K-782, `_prepare_corpus`: zdania z napisu obcinaj przez `strip(" ")` zamiast `strip()`, a zdania z samych białych znaków dalej pomijaj. Tabulator z wcięcia trafia wtedy do słownika. Nie usuwaj obcinania całkiem: spacja po kropce dałaby kawałki z podwójnym znacznikiem („▁▁d”).
  Test: trening na „if a:\n\tb = 1. \tc. d” z `wordpunct` i `gpt2`, cykl dla „\tb = 1” i brak kawałków zaczynających się od „▁▁”. Popraw docstring `train`.
- K-783, `_normalize_text` w obu klasach: całe dopasowania z `finditer` (`m.group()`) zamiast `findall`. Test: wzorce `(\w)+|\s+` i `(\w+)|(\s+)`, silniki `re` i `regex`, trzy tokenizery, „ab cd” wraca bez zmian. Popraw też docstring `build_regex`, który odsyła do `findall()`.
- K-784, `save` niewytrenowanego modelu → RuntimeError z radą, w obu klasach. Sprawdzaj to przed otwarciem pliku, żeby błąd nie skasował starego modelu. Test obejmuje istniejący plik, który zostaje bez zmian. BPE wytrenowany na pustym tekście dalej się zapisuje i wczytuje.
- Modele BPE ze wzorcem `code` i Unigram trenowane na napisie ze wzorcem mogą po ponownym treningu dać inny wynik. Zapisz to w STATUS.md. Stare pliki dalej się wczytują, a wzorzec bierze się z pliku.
- Kontrola czułości: każda z czterech poprawek cofnięta osobno (K-783 i K-784 w każdej klasie osobno), brak obcinania spacji, sprawdzenie w `save` po otwarciu pliku.

Przyspieszenie BPE, osobny commit "F6.6b: speed up …" po K-781–K-784 (Z-232, D-182). `_encode_chunk` przegląda cały kawałek po każdym scaleniu, więc bez wzorca czas rośnie z długością tekstu razy liczba scaleń.
- Algorytm: kopiec par (numer scalenia, pozycja) i lista sąsiadów (`prev`, `next`). Zdejmij najmniejszy numer, a przy równych pozycję najbardziej z lewej. Pomiń wpis nieaktualny (symbol usunięty albo para się zmieniła), scal i dodaj dwie nowe pary z sąsiadami. Nowa para ma zawsze wyższy numer niż scalenie, które ją utworzyło, więc kolejność jest taka jak dotąd.
- Numery tokenów muszą być identyczne z obecnymi: oba typy, z wzorcem i bez, powtórzenia („aaaa”), jeden znak, pusty tekst, `<unk>`. Porównaj z wersją sprzed zmiany na losowych konfiguracjach poza repo.
- Pomiar (§6.1a) bez wzorca i z `gpt2`, 100 tys. i 1 mln znaków Tiny Shakespeare. Prototyp z F6.2-C (i5-4460, słownik 500): bez wzorca 100 tys. znaków 4,70 → 0,23 s, 1 mln 2,8 s, z `gpt2` 1 mln 0,49 → 0,37 s.
```

##### F6.6b-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.6b na gałęzi rework: `tokenizer` (K-780–K-784, przyspieszenie BPE, D-181, D-182) i `data/dataloader` (K-810–K-815, przyspieszenie `DataLoader`, D-185, D-187). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.6b. Zakres: commity z `git log --oneline --grep="^F6.6b:"`.

Oprócz punktów szablonu sprawdź:
1. K-780: cykl encode/decode w Unigram na losowych tekstach z napisami `<pad>`, `<unk>`, `<bos>` i `<eos>`, także sklejonymi i na początku zdania, dla kilku wzorców. Na tekście bez tych napisów model i numery jak przed zmianą.
2. K-781–K-784: cykl encode/decode na kodzie z wcięciami i literami spoza ASCII, własne wzorce z grupami, `save` niewytrenowanego modelu na istniejący plik.
3. Szybsze `encode` w BPE wobec wersji sprzed zmiany na losowych tekstach, wzorcach i słownikach, także z długimi powtórzeniami jednego znaku. Czas i pamięć dla 1 mln znaków.
4. K-810: `DictDataset` z kolumnami napisów, liczb i None, jako tablice NumPy i jako listy, daje te same partie na CPU i GTX 1060.
5. K-811–K-815: własny `collate_fn` zwracający listy i krotki o różnych układach, z `normalize` i bez, dla N równego i różnego od liczby kanałów. `collate_clip` i `collate_pad_fields` w każdej kolejności próbek.
6. Szybsza zwykła ścieżka `DataLoader`: partie bitowo jak przed zmianą, czas nie gorszy niż przed F6.4N (`28b2234`), podklasy `DictDataset` i `PairedDataset` z własnym `__getitem__`.
```

#### F6.7 — generatory danych syntetycznych (T)

**Agent · effort:** Codex · high

```text
Zadanie F6.7 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-173 (pkt 2 i 10), K-030, K-225, K-227–K-229, K-758 i K-759.
Zakres: lunarlearn/data/synthetic/ → tests/data/synthetic/ (test_contract.py, test_tabular.py, test_sequences.py, test_images.py).

1. Kontrakt, jedna tabela wszystkich 34 generatorów z małymi argumentami: kształty, typy (liczby zmiennoprzecinkowe w typie backendu albo podanym `dtype`, etykiety i tokeny int64), liczba próbek, ten sam wynik dla tego samego `random_state`, inny dla innego, globalny generator bez zmian. `random_state=None` oznacza ziarno `backend.SEED`, jak dotąd.
   `gpu`: tablice na GPU i **te same wartości co na CPU** przy tym samym ziarnie (dziś inne). Test pilnuje, że każdy generator z `__all__` jest w tabeli. Złe argumenty (n ≤ 0, wagi o złej długości, ujemne odchylenie) → ValueError.
   Pięć generatorów pada dziś na CPU, a osiem na GPU (K-225, K-227–K-229).
2. Tabele: `make_regression` i `make_sparse_regression`: y = X·w + b + szum przy zwróconych współczynnikach, właściwa liczba niezerowych. `make_classification`, `make_imbalanced_classification`, `make_gaussian_quantiles`, `make_sparse_classification`: liczności klas, udział zmienionych etykiet, separowalność (LogisticRegression ze scikit-learn).
   `make_xor`, `make_checkerboard`, `make_spirals`, `make_low_rank_subspace`, `make_outliers`, `make_varying_density_blobs`, `make_synthetic_ratings`: definicja (etykieta z położenia punktu, rząd macierzy, odchylenia na klaster). Gdzie `sklearn.datasets` ma odpowiednik, porównaj rozkłady (średnie, wariancje, liczności), a nie wartości.
3. Sekwencje: dodawanie, kopiowanie, odwracanie, sortowanie i nawiasy Dycka. Cel wyliczony w teście z wejścia, maski, przesunięcie etykiet, długości.
   K-759: w `make_synthetic_qa` odpowiedź wynika z kontekstu i jest jednoznaczna: „who” bez remisu na pierwszym albo ostatnim miejscu, „How many more” z odpowiedzią ≥ 0. Teraz 166 z 1200 pytań „Who has more” ma remis, a 263 z 3000 odpowiedzi „How many more” są ujemne. Test czyta kontekst wyrażeniem regularnym i sam liczy odpowiedź.
4. Obrazy: maska, ramka i etykieta zgodne z pikselami. Ramka detekcji obejmuje widoczne piksele obiektu z tolerancją 1 piksela, maska ma tyle klas, ile narysowano, a kształt na obrazie odpowiada etykiecie (pole i symetria).
   K-758: późniejszy kształt zasłania wcześniejszy, więc piksele każdej klasy maski mają jeden kolor. Teraz 57 z 60 obrazów z dużymi kształtami ma kolory zmieszane. K-228: kształt `triangle` we wszystkich generatorach, które go przyjmują. Ruch: pozycja klatki t wobec równania ruchu z odbiciem od ścian, te same numery obiektów w kolejnych klatkach.
   `make_moving_mnist` na małych cyfrach utworzonych w teście, bez pobierania.
5. K-030: `train_test_split_interactions` eksportowane z `lunarlearn.data.synthetic`. Trójki rozłączne i kompletne, podział w czasie bierze do testu najnowsze, rozmiar testu z zaokrągleniem w górę jak w F6.3, różne długości → ValueError.
Kontrola czułości: szum z wariancją zamiast odchylenia, etykieta przesunięta o 1, ramka z zamienionym x i y, maska rysowana w odwrotnej kolejności, cel sekwencji z wejścia przed odwróceniem, ziarno globalne, współczynniki zwrócone przed skalowaniem, test interakcji z najstarszych.
```

#### F6.7N — naprawa generatorów danych syntetycznych

**Agent · effort:** Codex · high

```text
Zadanie F6.7N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6.
Napraw: K-030, K-225, K-227–K-229, K-758, K-759 i K-853–K-865 (wszystkie mają xfaile). Przeczytaj w docs/STATUS.md te wpisy, sekcję „F6.7” i D-196. Kontrakt: D-173 i prompt F6.7. Zakres zmian: lunarlearn/data/synthetic/.
- Generatory liczą w NumPy: `_get_rng` zwraca `np.random.RandomState`, pomocniki używają `np`, a gotowe tablice przenosi na aktywne urządzenie jedna funkcja (`backend.to_device`). Wyniki na GPU przy tym samym ziarnie się zmienią, a na CPU mają zostać takie same, poza naprawianymi błędami. Sprawdź to porównaniem z wersją przed zmianą.
  Wyniki CPU zmieniają tylko K-758, K-759 oraz (D-196) K-855 (`flip_y` > 0), K-856 (nieparzyste `max_len`), K-858 (ruch po zderzeniu), K-859, K-860, K-862, K-863 (wąskie plamy), K-864 i K-865 (rozmiar testu). Generatory, które dziś się nie uruchamiają, nie mają z czym się porównać.
  Samo to usuwa K-225, K-853 i większość odczytów hosta. Pomiar z sondy (CPU / GTX 1060): `make_shapes_shortcut` (100 próbek) 37 / 1355 ms, `make_copy_task` (500) 11 / 666 ms, `make_bars_stripes` (200) 31 / 715 ms.
- K-227: `_get_rng(random_state)`. K-228: jeden sposób wywołania `_triangle_mask(yy, xx, cy, cx, size, theta, dtype)`, które zwraca (maska, wierzchołki). K-229: odrzuć `pos == n_informative` przed odczytem `inf_sorted[pos]`. Próbne poprawki tych trzech i K-225 działały w sondzie na CPU i GPU, a `make_regression` odtwarzało współczynniki do 1e-6.
- K-758: `_apply_color` nadpisuje piksele wewnątrz maski. Sprawdź wszystkie wywołania, także te, w których rozjaśnianie jest zamierzone (`_add_watermark` zostaje).
- K-759: przy „who” losuj liczebności, aż skrajna wartość będzie jedna (przy `max_count=0` ValueError). Przy „How many more” pytaj o osobę, która ma więcej, a różnica 0 jest dozwolona.
- K-030: eksport `train_test_split_interactions` w `__init__.py` i `__all__` oraz docstring. `_upsample_repeat` jest w utils.py zdefiniowane dwa razy: zostaw jedno.
- K-854: wspólne pomocniki sprawdzające argumenty w utils.py, ValueError z nazwą i wartością argumentu przed losowaniem. K-855: rysuj z etykiety sprzed szumu, kolejność losowań bez zmian.
- K-856: otwieraj nawias tylko wtedy, gdy zostaje miejsce na jego zamknięcie i EOS. Dla parzystych `max_len` wynik bez zmian. K-857: jedna osoba porównana ze sobą daje „0” albo „no”.
- K-858: prędkości wymieniają obiekty, które się zbliżają (`vn > 0`), a oddalające się są tylko rozsuwane. Odbicie od ściany zostaje: obiekt staje na ścianie i zawraca.
- K-859, K-860: w trackingu ramka kwadratu z połową boku r/√2, `triangle` rysowany jak w `make_bouncing_shapes` z ramką z wierzchołków, nieznany kształt to ValueError. K-861: nieznany kolor to ValueError.
- K-862: kolory obszarów dodaj do tekstury. K-863: `argmin` z d²/σ² zamiast `argmax` z exp.
- K-864 (D-196): zamień wzory `d` i `ad`, bo `h` i `v` też nazywają kierunek pasa. `d` biegnie z lewego górnego do prawego dolnego rogu.
- K-865: rozmiary z `_split_sizes` w data/dataloader/split.py, równe długości wszystkich kolumn i `timestamps`, części zostają na urządzeniu wejścia.
- Bez zmiany kodu, tylko zdanie w docstringu (D-196): czarny pas na dole i z prawej w tle `lowfreq` i teksturze `blobs`, gdy blok nie dzieli rozmiaru obrazu, jeden środek tłoku na cały zbiór w `make_shapes_detection_occluded`, możliwe całkowite zasłonięcie pierwszego kształtu w `make_shapes_caption`.
Optymalizacja (AGENTS.md §6.1a), osobny commit: pętle po próbkach w generatorach tabel i sekwencji, jeśli da się je zastąpić bez zmiany kolejności losowań. Generatory obrazów zostają przy pętli po obiektach.
```

##### F6.7N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F6.7 (testy) i F6.7N (naprawa) na gałęzi rework: `data/synthetic`. K-853–K-865 znalazły testy F6.7. Zachowania przyjęte w D-196 nie są błędami. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F6.7:"` i `git log --oneline --grep="^F6.7N:"`.

Oprócz punktów szablonu sprawdź:
1. Obejrzyj po kilka próbek każdego generatora obrazów z narysowaną maską, ramką i etykietą (zapis PNG poza repo).
2. Każdy generator z domyślnymi argumentami na CPU i GTX 1060: czas, te same wartości.
3. Własne sprawdzenie etykiet z danych (bez testów fazy) na 20 ziarnach i skrajnych argumentach: jeden kształt, kształt wielkości obrazu, bardzo mały obraz, jedna klasa.
4. Czy proste modele uczą się tych danych: MLP na XOR i spiralach, mała CNN na `make_shapes`.
```

#### F6.7S — zatrzymywanie procesów po przekroczeniu czasu (S)

**Agent · effort:** Codex · high

```text
Zadanie F6.7S (typ S, Z-249, D-198). Przeczytaj w STATUS.md K-872 i „Przegląd F6.7N-C”.
Zakres: scripts/devtools.py, tests/scripts/test_dev_tools.py. Sprawdź wywołania run_logged i kill_tree w skryptach. Bez zmian biblioteki.

Na Windows ogranicz czas samego taskkill i oczekiwania na zakończenie procesu. Obsłuż odmowę dostępu, brak programu, przekroczenie czasu i niezerowy kod wyjścia.
Jeśli własne dziecko nadal działa, zatrzymaj je przez uchwyt Popen. Uwzględnij samoczynne zakończenie w trakcie sprzątania. Gdy nie można potwierdzić zatrzymania całego drzewa, podaj PID i przyczynę. Zachowaj rozróżnienie TIMEOUT i detected, obsługę Ctrl+C oraz działanie na POSIX.
Najpierw dodaj testy z atrapami odmowy i zawieszenia taskkill, niekończącego się oczekiwania i wyścigu z końcem procesu. Testy muszą mieć własny limit i nie mogą zostawiać potomków. Zweryfikuj też istniejący test_mutate_stops_a_test_that_hangs w piaskownicy Windows i sprawdź, że jego dziecko zniknęło bez ręcznej interwencji.
Uruchom check.py quick tests/scripts i check.py full zgodnie z AGENTS.md §4.2. Zapisz wyniki w STATUS.md, zamknij K-872 po potwierdzeniu naprawy. Następne zadanie F6.7a.
```

#### F6.7a — przypadki brzegowe generatorów i pomiar pamięci (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F6.7a (T+N, Z-247 i Z-248). Szablony docs/PLAN.md §5.1 i §5.2 oraz wstęp „Faza F6” w §6. Przeczytaj w STATUS.md D-173, D-196, D-198, K-866–K-871 i „Przegląd F6.7N-C”.
Zakres: lunarlearn/data/synthetic/ i tests/data/synthetic/. Najpierw commit testów z xfailami, potem naprawa, na końcu ewentualny osobny commit optymalizacji.

1. K-866. Odrzuć niecałkowite max_count. W pytaniach „who” ogranicz ponowienia, potem losuj z rozkładu warunkowego z jednym zwycięzcą. Przy n osobach i maksimum m > 0 jest n·m^(n−1) układów z unikalnym maksimum. Minimum otrzymasz przez odbicie liczebności. Zachowaj przypadek jednej osoby. Sprawdź 40 osób i max_count=1 oraz małe przypadki przez wyliczenie układów. Test starej pętli ma przerywać po ograniczonej liczbie losowań także przed naprawą.
2. K-867. W obu detekcjach, segmentacji, make_shapes i make_shapes_shortcut przyjmuj tylko obiekty o niepustej masce przed zasłonięciem. Ogranicz próby. Jeśli nie da się narysować wymaganego obiektu, zgłoś ValueError z rozmiarem i skalą. Zachowaj zasady pomijania obiektów przy ograniczeniach IoU. Sprawdź piksele na 8×8 i przy skali 1, także bez tła, szumu, rozpraszaczy i znaku wodnego.
3. K-868. W obu generatorach ruchu uwzględnij ściany przy rozsuwaniu. Obsłuż zbieżne środki deterministycznie i odrzuć niemożliwą geometrię z wpisu K. Sprawdź ramki, zdarzenia i prędkości, w tym ziarno 2 z K-868. Zachowaj znak prędkości względnej z K-858 i zatrzymanie na ścianie.
4. K-869. Odrzuć duplikaty imion w QA oraz kolorów i kształtów w make_attribute_binding. Sprawdź znaczenie obu podpisów na RGB. Zachowaj channels=1 i opisz, że jasność oznacza stronę, więc nie da się odtworzyć nazwy koloru.
5. K-870. W make_classification sprawdź n_features i każdą liczność cech przed sumowaniem. Testuj ujemne składniki z shuffle=True i False, poprawne zera oraz wywołanie przez make_imbalanced_classification.
6. K-871. Wymagaj dodatnich skończonych σ. Dla małych dodatnich σ porównuj d/σ lub równoważne wielkości bez dodanej stałej zmieniającej zwycięzcę. Przy normalizacji obrazu unikaj zaniku wszystkich wartości, np. odejmując największy logarytm wyniku przed exp. Sprawdź maskę względem niezależnego wzoru w float64, obraz, remisy, return_image=False i zgodność CPU/GPU w float32.

Zachowaj D-196 i API. Dla tego samego ziarna porównaj wyniki sprzed naprawy i po niej, opisz różnice wynikające z K-866–K-871. Poza przypadkami wymagającymi naprawy zachowaj kolejność losowań i wyniki.
Kontrola czułości: brak limitu losowań (z bezpiecznikiem w teście), przyjęcie pustej maski, wypchnięcie za ścianę, pominięcie zbieżnych środków, przyjęcie duplikatów i ujemnego składnika, powrót stałej 1e-12 w wyborze klasy.
Z-248, po naprawie, AGENTS.md §6.1a. Zmierz pominięcie exp bez obrazu oraz exp dopiero po redukcji po plamach. W make_sparse_classification i make_sparse_regression sprawdź operacje w miejscu na własnej macierzy i astype(copy=False). Porównaj pamięć szczytową, zgodność bitową i czas na CPU i GTX 1060 (compare.py, dwa zgodne przebiegi). Zostaw tylko zmiany spełniające kryteria, odnotuj też odrzucone próby.
```

##### F6.7a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy F6.7a na rework. Zmiany napisał inny agent. Szablon docs/PLAN.md §5.4 w całości z D-076, wstęp „Faza F6”, prompt F6.7a i D-198. Zakres: git log --oneline --grep="^F6\.7a:".
Sprawdź rozkład warunkowy QA i ograniczenie prób, na 20 ziarnach piksele małych obiektów, ramki po zderzeniach i klasy dla bardzo małych σ. Porównaj zużycie pamięci i wyniki optymalizacji z wersją po naprawach. Zachowania D-196 zostają.
```

#### F6.8 — loadery zbiorów danych (T)

**Agent · effort:** Codex · high

```text
Zadanie F6.8 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-059, D-173 (pkt 2, 9 i 10), K-059, K-442, K-760, Z-059 i Z-077.
Zakres: lunarlearn/data/datasets/ i `WordNetSynonyms` z data/augmentation/utils.py → tests/data/datasets/ (test_download.py, test_loaders.py, test_network.py) i tests/data/augmentation/test_synonyms.py. Istniejący test_mnist.py zostaje i jest wzorem.

1. Tabela wszystkich loaderów z `_DATASETS` na małych plikach w prawdziwym formacie, utworzonych w `tmp_path` (csv, ARFF, gz, IDX, pickle CIFAR, MAT, tar, zip, jpg/png i XML dla Pets i VOC), z podmienionym `urlopen`. Test pada, gdy kod próbuje połączyć się z siecią.
   Sprawdź: `return_X_y`, `as_dataset=True`, opis i nazwy klas, typy, kształty, układ kanałów, wartości wobec danych zapisanych w teście, braki danych (`?`, puste pola), podziały `subset`. Test pilnuje, że każdy wpis z `_DATASETS` jest w tabeli.
2. Tasowanie (Z-059): ten sam `random_state` daje tę samą kolejność na CPU i GPU, pary X/y zostają razem, globalny generator się nie zmienia, także z `as_dataset=True`.
3. Pobieranie: pusty plik i odpowiedź 202 z pustą treścią → błąd, a w cache nic nie zostaje (K-760: dziś California zapisuje 0 bajtów i już nie pobiera ponownie). Błąd w połowie pobierania i zła suma nie zmieniają istniejącego pliku.
   Kolejny adres jest próbowany po błędzie poprzedniego, a ostatni błąd wymienia wszystkie. Przerwane rozpakowanie nie zostawia katalogu, który następne wywołanie uzna za gotowy.
4. K-442 (Z-077): uszkodzony cache CIFAR-10 i CIFAR-100 wymusza pobranie, a zła suma pobranego pliku daje RuntimeError przed rozpakowaniem.
5. K-760: Titanic czyta ARFF (nagłówek `@attribute`, dane po `@data`, wartości w apostrofach z przecinkiem w środku, `?`), Diabetes pliki rozdzielone odstępami, a Olivetti `.mat` z kluczem `faces` bez etykiet (wtedy klasy to numer // 10, po 10 zdjęć, jak w scikit-learn).
   Olivetti i Diabetes: układ i wartości wobec `sklearn.datasets` (Diabetes jest w pakiecie scikit-learn).
6. K-059: brak SciPy, Pillow albo NLTK (podmieniony import) → ImportError z poleceniem `pip install "lunarlearn[data]"`. Import `lunarlearn.data` działa bez nich. `WordNetSynonyms` z podstawionym modułem `nltk`, bez pobierania korpusu: synonimy, brak wyniku, brak korpusu → błąd z poleceniem pobrania.
7. `network` (nie wchodzą do domyślnych zestawów): mały test prawdziwego adresu dla Iris, Wine, Breast Cancer, Digits, Titanic, California, Diabetes, Olivetti i SMS Spam: kształt, liczba klas, kilka wartości wobec scikit-learn tam, gdzie zbiór jest w pakiecie. Uruchom je raz i zapisz wynik z datą w STATUS.md.
   Duże zbiory (CIFAR, SVHN, STL-10, IMDB, VOC, Pets, Goodbooks) sprawdź tylko nagłówkiem odpowiedzi (`HEAD` albo pierwszy kilobajt), bez pobierania.
Kontrola czułości: MD5 pominięte, plik zapisany przed sprawdzeniem, pusty plik uznany za cache, tasowanie X i y osobno, obraz (H, W, C) zamiast (C, H, W), kanały CIFAR w złej kolejności, transpozycja twarzy Olivetti pominięta, `?` jako 0.
```

#### F6.8N — naprawa loaderów i poprawki generatorów (K-873–K-875)

**Agent · effort:** Codex · high

```text
Zadanie F6.8N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6.
Napraw: K-059, K-442, K-760 i pozostałe K z xfaili F6.8. Kontrakt: D-173 i prompt F6.8. Zakres zmian obejmuje lunarlearn/data/datasets/, `WordNetSynonyms` w data/augmentation/utils.py oraz dwa komunikaty w data/dataloader/datasets.py (Z-251, D-200).
- K-059 (Pillow). W `ImageDataset.__getitem__` i `CSVImageDataset.__getitem__` (data/dataloader/datasets.py:446,582) zachowaj w ImportError polecenie `pip install pillow` i dopisz `pip install "lunarlearn[data]"`. Sprawdź oba warianty w tests/data/dataloader/test_datasets.py i tests/data/datasets/test_loaders.py. Pets i VOC zwracają ścieżki i mają nadal działać bez Pillow.
- `_download` odrzuca pusty plik przed `os.replace`. MD5 podawaj wszędzie tam, gdzie jest znane. Kontrolę cache robi tylko `_download`, więc usuń z loaderów własne `os.path.exists`. California i MNIST mają osobne pętle po adresach: użyj jednej.
- Adresy sprawdzone 2026-12-25: California `https://ndownloader.figshare.com/files/5976036`, Olivetti `https://ndownloader.figshare.com/files/5976027` (`.mat`), Titanic `https://api.openml.org/data/download/16826755/phpMYEkMl` (ARFF, 118 039 bajtów). Pobierz każdy raz, policz MD5, wpisz je do kodu i zanotuj w STATUS.md.
- Titanic: mały czytnik ARFF w utils.py z biblioteką `csv` (`quotechar="'"`). Diabetes: podział po odstępach.
- Rozpakowanie do katalogu tymczasowego obok celu, a potem `os.replace`, tak jak w `_download`. `tarfile.extractall(..., filter="data")` i kontrola ścieżek w zip, bo archiwum pochodzi z sieci.
- Nie wyłączaj sprawdzania certyfikatów. MovieLens na komputerze właściciela odrzuca certyfikat serwera: jeśli dalej tak jest, zostaw loader, daj czytelny błąd i opisz to w STATUS.md.
- Zmienna `MYML_DATA` i katalog cache zostają, bo używa ich pod (docs/REMOTE_GPU.md).
Na końcu uruchom też `pytest -m network` z zakresu zadania i podaj wynik. Zbiór, którego adres nie działa mimo prób, zapisz jako K z datą.

Osobno, po loaderach: K-873–K-875 (Z-250, D-199). To wyjątek od szablonu §5.2: najpierw commit z testami (xfail strict), potem commit z naprawą, oba z numerem F6.8N. Zakres: lunarlearn/data/synthetic/ i tests/data/synthetic/. Przeczytaj w STATUS.md D-196, D-199, K-867, K-868, K-873–K-875 i „Przegląd F6.7a-C”.
- K-873, przed losowaniem: w `make_bouncing_shapes` i `make_bouncing_shapes_tracking` sprawdź oba końce `radius_range` (dodatnie, skończone). Górny koniec może wynosić najwyżej (frame_size−1)/2 dla jednego obiektu, a gdy największa dozwolona liczba obiektów to co najmniej 2, najwyżej (frame_size−1)/(2+√2), bo tyle mieści się po przekątnej. ValueError podaje frame_size, radius_range i największy dozwolony promień. Wynik nie może zależeć od ziarna ani liczby sekwencji.
  Skutek: `frame_size=32` z domyślnym `radius_range=(5, 10)` zawsze daje błąd (granica ok. 9,08). Opisz to w docstringach.
- K-873, scalenie: jeśli powiększony obiekt nie mieści się sam albo w parze z którymś z pozostałych, pomiń scalenie. Zostaje zwykłe zderzenie (oba obiekty, zdarzenie 1), symulacja trwa dalej. Losowanie dla `merge_prob` wykonaj jak dotąd, żeby nie przesunąć następnych. Opisz to w docstringu.
- K-874: trójkąt, którego wierzchołki po zaokrągleniu są równe, ma pustą maskę, więc generatory ponowią próbę albo zgłoszą dotychczasowy ValueError. Sprawdź pięć generatorów z K-867 w float32 (skala 1e-8) i float64 (1e-17), wiele ziaren.
- K-875: `make_shapes_caption` ponawia pustą maskę przed zasłonięciem, najwyżej 100 prób, potem ValueError z rozmiarem i skalą, jak w K-867. Pełne zasłonięcie pierwszego kształtu zostaje (D-196).
- Poza tymi przypadkami wyniki przy tym samym ziarnie bez zmian: porównaj ziarna 0–19 sprzed naprawy i po niej, także ze scaleniami, które się mieszczą.
- Kontrola czułości: sprawdzanie promieni dopiero po losowaniu, granica pary pominięta, błąd zamiast pominięcia scalenia, scalenie bez sprawdzenia pary, brak warunku na równe wierzchołki, przyjęcie pustej maski w podpisach.
Pełna kontrola raz, po obu częściach.
```

##### F6.8N-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F6.8 (testy) i F6.8N (naprawa) na gałęzi rework: `data/datasets` i poprawki K-873–K-875 w `data/synthetic`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F6.8:"` i `git log --oneline --grep="^F6.8N:"`.

Oprócz punktów szablonu sprawdź:
1. Małe zbiory pobrane od zera do pustego katalogu: wartości wobec scikit-learn, drugie wywołanie bez sieci.
2. Przerwania: wyjątek w trakcie pobierania, rozpakowania i zapisu, dwa procesy naraz.
3. Archiwum ze ścieżką `../` i z dowiązaniem.
4. Zgodność formatów z plikami, których testy nie pobierają (CIFAR, SVHN, STL-10): porównaj z opisem na stronie zbioru.
5. K-059 (D-200). Sprawdź oba polecenia instalacji w błędach ImageDataset i CSVImageDataset oraz niezależność Pets i VOC od Pillow.
6. K-873–K-875 (D-199): błąd promienia niezależny od ziarna, pominięte scalenia, małe trójkąty i puste kształty w podpisach, a poza tym te same wyniki przy tym samym ziarnie.
```

#### F6.9 — punkt kontrolny F6 (R)

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po fazie F6 (zadanie F6.9). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów.

Dodatkowo:
- sprawdź kryterium fazy F6 (§4): każda publiczna klasa i funkcja z `lunarlearn.data` i `lunarlearn.tokenizer` uruchomiona na CPU i GPU własnym skryptem poza repo, wynik wobec wyroczni albo własności jako tabela. Protokół sondy opisuje „Punkt kontrolny F5” w STATUS.md;
- sprawdź, czy K-030, K-059, K-225, K-227–K-229, K-442, K-719, K-737–K-762, K-763, K-770–K-777, K-779–K-784, K-787–K-851 i K-853–K-875 są zamknięte, a D-173–D-175, D-177 pkt 1, D-179, D-181–D-185, D-187–D-190, D-193, D-196, D-198, D-199 i część F6 z D-176 (wszystkie sześć części F6.0a) wdrożone i opisane;
- jeden przebieg od danych do modelu na CPU i GPU: zbiór ze zdjęciami z dysku, augmentacja, `DataLoader`, mixup, krótki trening małej CNN, oraz tekst, BPE, `PackedSequenceDataset` i mały GPT. Porównaj czas epoki z pomiarami z „Punkt kontrolny F5” (Z-191);
- sprawdź wynik zmian ziarna: czy przykłady M1–M3 w `examples/` dalej osiągają progi (M1 lokalnie, M2 i M3 tylko, jeśli jest pod);
- oceń, czy kontrakt D-173 ograniczył liczbę zadań „a”, i czy opcjonalne przeglądy C były potrzebne;
- sprawdź czasy z `python scripts/check.py full --sequential` (zestaw „CPU”: limit 2 min, D-175) i zwykłego `pytest`;
- rozpisz F7 (zoo modeli) na podstawie szkicu z §4: tabela i sekcja „Faza F7” w §6 z promptami T, N i `<ID>-C`, zadania [PLAN] jako P + E, na końcu punkt kontrolny F7. Pierwsze zadanie to schedulery w `Trainer` (K-694–K-696, D-152). F7 jest duża, więc zaproponuj też dodatkowy krótki punkt kontrolny w środku fazy.
  Najpierw zaproponuj wspólny kontrakt zoo według D-129 z listą przypadków z §2 (D-141), a przed promptami wykonaj sondę: utwórz każdy model, zrób forward, backward i jeden krok na CPU i GPU, policz parametry wobec torchvision albo publikacji. Zmierz `nms_xyxy` i `build_targets_per_scale` (Z-191);
- ustal z właścicielem, które przebiegi F7 wymagają poda z RTX 4090 (AGENTS.md §4.1), i dopisz to do linii „Agent · effort”;
- zaproponuj następny merge `rework` → `main` po F6. Sam go nie wykonuj;
- przypomnij właścicielowi o W6 (`data.samples`) oraz o niewykonanych W4 i W5, jeśli dalej czekają.
Commit po akceptacji: "plan: checkpoint F6".
```

### Faza F7

Wspólne dla promptów tej fazy:
- Kontrakt zoo, `generate`, zamrażania i strat to D-203, a odpowiedzi właściciela D-204 (STATUS.md §4). Nie projektuj go od nowa. Jeśli kod lub test wymaga odstępstwa, zatrzymaj się i opisz warianty.
- K wymienione w promptach są potwierdzone uruchomieniem w sondzie F6.9 („Punkt kontrolny F6” w STATUS.md). Nie uruchamiają punktu 5 szablonu §5.1. Zatrzymaj się dopiero przy nowej przyczynie, której prompt nie wymienia.
- Błędy w zoo zasłaniają się kolejno: model najpierw się nie tworzy, potem nie przechodzi forwardu, a dopiero potem widać złe wartości. Zasłonięte przypadki sprawdź na kopii pakietu poza repo z tymczasową poprawką. W xfail podaj K, które zatrzymuje test jako pierwsze, a w komentarzu następne.
- Moduły F7 nie mają prawie testów, więc pojawią się dalsze błędy. W zadaniu T zapisz je jako K i oznacz xfail. W T+N drobny błąd tej samej klasy napraw od razu, a w STATUS.md dopisz K.
- Każdy model ma wspólny zestaw testów: konstrukcja z domyślnymi argumentami i z argumentami małymi, forward na CPU (float64) i `gpu` (float32) z tym samym wynikiem po wczytaniu tych samych wag, backward z niezerowym gradientem każdego parametru, jeden krok optymalizatora,
  zapis po dwóch krokach i odczyt do nowego modelu przed pierwszym forwardem (bitowo ten sam wynik w `eval()`), `ValueError` dla złych argumentów. Pomocnik do tego zestawu pisze pierwsze zadanie, które go potrzebuje (F7.5), w `tests/train/models/`, a następne go używają.
- Wzorcowe liczby parametrów podają prompty i pochodzą z torchvision, timm albo publikacji. Nie ma ich w środowisku (torchvision i timm nie są zależnościami i ich nie dodawaj). Nie wpisuj liczby policzonej przez testowany kod.
- Komputer właściciela ma 8 GB RAM i GTX 1060 6 GB. Modeli od ok. 100 mln parametrów nie twórz w testach: ich liczbę parametrów licz wzorem z konfiguracji klasy, a wzór sprawdź na małym wariancie. Obraz 224×224 tylko w testach `slow`, w pozostałych najmniejszy rozmiar, który model przyjmuje.
- Nowe testy jednego zadania dodają do `pytest -n 4 --dist loadfile` najwyżej ok. 3 s, a przypadek dłuższy niż ok. 2 s oznacz `slow`. Zestaw jest przy limicie 2 min (F6.9: 122 s).
- Trening L3 ma stałe ziarno, próg z promptu i marker `slow`. Najwyżej ok. 60 s na CPU albo GTX 1060. Próg z kilku ziaren podaj w komentarzu.
- `sklearn` i `torch` tylko w testach. Testy nie łączą się z siecią.
- Każde T i T+N kończy kontrola czułości (§5.1 pkt 4a). Prompt podaje zmiany, które muszą dać porażkę. W raporcie i STATUS.md podaj listę zepsutych wersji i testów, które je wykryły.
- Zadanie T+N to jedna sesja i dwa commity z tym samym numerem: najpierw testy bez zmian w kodzie biblioteki, potem naprawa.
- Na końcu N i T+N uruchom raz `python scripts/check.py full` (AGENTS.md §4.2). Zmiana w `Trainer` wymaga pełnej kontroli przed każdym commitem z kodem biblioteki. Uzupełnij angielskie docstringi zmienianych klas: wzór, kształty, wyjątki, publikacja i odstępstwa od niej.
- Optymalizacje (AGENTS.md §6.1a, D-147): osobny commit `<ID>: speed up …`. Czasy w promptach to pomiary z sondy (i5-4460, GTX 1060), a nie kryteria.
- Pod RTX 4090 mają tylko F7.10 i F7.18 (D-204). Pozostałe zadania liczą na GTX 1060.

#### F7.0 — archiwum F6 i wolne testy skryptów (S)

**Agent · effort:** Codex · medium

```text
Zadanie F7.0 (typ S — porządki, Z-252, D-204). Nie zmieniaj kodu biblioteki. Dwa commity.

COMMIT 1 — archiwum. Przenieś zamknięte wpisy F6 bez zmian do nowego pliku docs/archive/F6.md, tak jak zrobiło to F6.0 dla F5 (`git log --oneline --grep="^F6.0:"` i docs/archive/F5.md).
Agent czyta STATUS.md na starcie każdego zadania, a ma on ponad 2200 linii, z czego ponad połowa to zamknięta historia F6.
1. Układ docs/archive/F6.md jak w docs/archive/F5.md: tytuł „# Archiwum fazy F6”, wstęp (wpisy przeniesione bez zmian po punkcie kontrolnym F6.9; nie trzeba go czytać na starcie; zajrzyj, gdy prompt albo wpis odsyła do zamkniętego K, Z lub zadania z F6), potem cztery sekcje:
   - „## STATUS.md §1 — weryfikacje i przeglądy”: sekcje `###` z §1 od „F6.8N — pobieranie zbiorów i geometria kształtów” do „F6.0 — archiwum F5”, w obecnej kolejności. W STATUS.md §1 zostają: tabela na górze, „Punkt kontrolny F6 (F6.9)”, „Punkt kontrolny F5 (F5.10)” i wszystko pod nim, poza sekcjami zadań F6. Wpisy F6 z „Wcześniejsze wyniki testów” też przenieś, zostaw wynik F6.8N;
   - „## STATUS.md §6 — naprawione problemy”: nagłówek tabeli i wszystkie wiersze ze statusem `naprawione (…)`, `naprawione w …` albo `zamknięte`. Wiersze `otwarte`, `częściowo naprawione` i `zamrożone` zostają (także K-885 i K-886);
   - „## STATUS.md §8 — rozpatrzone propozycje”: nagłówek tabeli i wiersze Z, których zadanie jest wykonane albo które odrzucono. Zostają Z, których status wskazuje zadanie jeszcze niewykonane (F7.x, szkice F8 i F9, W). W razie wątpliwości wiersz zostaje;
   - „## PLAN.md §6 — prompty”: cała sekcja „### Faza F6” z PLAN.md §6, od nagłówka do linii przed „### Faza F7”.
2. Wpisy przenoś bajt w bajt. Dziennik decyzji (§4), tabele §3 i §4 w PLAN.md oraz §7 PLAN.md zostają.
3. Skróć wiersze „Następne zadanie” i „Testy” w tabeli STATUS.md §1 oraz linię „Ostatnia aktualizacja” do stanu bieżącego. Usuwaną z nich historię F6 przenieś dosłownie na początek pierwszej sekcji archiwum.
4. Odesłania: „Prompty zamkniętych faz” w PLAN.md §6 i „Zamknięte wpisy” w STATUS.md §6 i §8 (dopisz „F6 w `docs/archive/F6.md`”), AGENTS.md §2 (archiwa F0–F6). W pozostałej części STATUS.md i PLAN.md dopisz „(docs/archive/F6.md)” tylko tam, gdzie odesłanie przestało działać.
5. Weryfikacja przed commitem (skrypt w katalogu tymczasowym, poza repo): każda usunięta linia (`git diff`) występuje w docs/archive/F6.md tyle samo razy, poza zmienionymi odesłaniami i skróconymi wierszami z pkt 3; liczba linii otwierających i zamykających bloki kodu w PLAN.md i docs/archive/F6.md jest parzysta;
   nagłówki „### Faza F7”, „### Dalej” i §7 są na miejscu; `python scripts/context.py plan:F7.1 --refs` działa; `git diff --stat` pokazuje tylko AGENTS.md, docs/STATUS.md, docs/PLAN.md i docs/archive/F6.md. W raporcie podaj liczby linii STATUS.md i PLAN.md przed i po.
Commit: "F7.0: archive closed F6 entries".

COMMIT 2 — zestaw CPU. Testy z tests/scripts zajmują ok. 29 s z ok. 280 s czasu procesora szybkiego zestawu, w tym tests/scripts/test_dev_tools.py ok. 24 s, a zestaw trwa 122 s przy limicie 120 s (D-175).
1. Zmierz `pytest tests/scripts --durations=0` i oznacz `slow` testy dłuższe niż ok. 1 s, które uruchamiają podprocesy. Nie zmieniaj ich treści. W szybkim zestawie zostaje co najmniej jeden test każdego skryptu.
2. Sprawdź, że `python scripts/check.py quick tests/scripts --slow` uruchamia je wszystkie (AGENTS.md §4.2, D-202) i że wolne testy CPU w `check.py full` też je obejmują.
3. Podaj czas `pytest -n 4 --dist loadfile` przed i po, bez innych programów w tle.
STATUS.md: krótka sekcja „### F7.0 — archiwum F6” nad „Punkt kontrolny F6 (F6.9)”, „Następne zadanie” → F7.0a, Z-252 → wdrożona. Uruchom `python scripts/check.py quick tests/scripts --slow` i `pytest -n 4 --dist loadfile`.
Suma testów szybkich i wolnych ma być taka jak w F6.9 (20 180 szybkich i 88 wolnych), bo żaden test nie znika.
Commit: "F7.0: mark slow script tests".
```

#### F7.0a — 20 Newsgroups i sumy dużych plików (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.0a (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-173 (pkt 9), D-201, K-885–K-887 i „Punkt kontrolny F6”.
Zakres testów: tests/data/datasets/. Zakres naprawy: lunarlearn/data/datasets/datasets.py (i utils.py, jeśli trzeba).

COMMIT 1 — testy.
1. K-887. `load_20newsgroups` oczekuje MD5 `29714461dfff5039a5d7f0b295e7d2c2`, a oficjalny plik 20news-bydate.tar.gz (14 464 277 bajtów) ma MD5 `d6e9e45cb8cb77ec5276dfa6dfc14318` i SHA-256 `8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610`.
   Ta druga suma jest zapisana w scikit-learn (`sklearn/datasets/_twenty_newsgroups.py`, `ARCHIVE.checksum`), więc to ona jest wyrocznią. Test bez sieci: suma podana `_download` przez loader zgadza się z plikiem, którego SHA-256 podaje scikit-learn (zapisz oba skróty w teście z komentarzem o źródle).
2. Test `network`: pełne pobranie do pustego katalogu, 11 314 tekstów i 20 klas w części treningowej, 7532 w testowej, etykiety w kolejności alfabetycznej klas, drugie wywołanie bez sieci.
3. Test bez sieci dla wszystkich loaderów: każda suma w kodzie to 32 znaki szesnastkowe, a każdy duży plik ma w STATUS.md albo w komentarzu informację, czy sprawdzono ją pełnym pobraniem (AGENTS.md §6).

COMMIT 2 — naprawa.
- Suma z pkt 1. Adresy przez `_download_from_mirrors`: najpierw kopia scikit-learn `https://ndownloader.figshare.com/files/5975967`, potem `https://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz` (w F6.9 przekraczał limit czasu, a http odpowiadał).
- Sumy niesprawdzone pełnym pobraniem: CIFAR-100, SVHN train i extra, STL-10, zdjęcia Pets, VOC (trainval i test). Pobierz po kolei te, które mają najwyżej ok. 500 MB, do katalogu tymczasowego poza repo, policz MD5 i usuń plik. Dla większych porównaj sumę ze źródłem niezależnym (torchvision, strona zbioru) i zapisz to źródło.
  Zgodność albo jej brak zanotuj w tabeli w STATUS.md. Złą sumę popraw od razu i dopisz K.
- Pierwszy odczyt 20 Newsgroups trwa ok. 43 s. Sprawdź, czy to rozpakowanie 18 846 plików, i zapisz pomiar. Nie zmieniaj formatu cache.
Kontrola czułości: stara suma, zamienione sumy dwóch plików, etykiety w kolejności katalogów systemu zamiast alfabetycznej, pominięta część testowa.
Po zadaniu przypomnij właścicielowi o merge `rework` → `main` (D-204). Sam go nie wykonuj.
```

##### F7.0a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.0a na gałęzi rework: sumy i adresy zbiorów. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.0a.
Zakres: commity z `git log --oneline --grep="^F7.0a:"`.

Oprócz punktów szablonu sprawdź:
1. Pobranie 20 Newsgroups od zera i drugie wywołanie bez sieci.
2. Tabelę sum w STATUS.md: przy każdej jest źródło, a co najmniej jedną dużą sumę policz sam z pełnego pobrania.
```

#### F7.1 — schedulery w `Trainer` (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F7.1 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-152, K-694–K-696 i Z-197.
Zakres testów: tests/train/test_trainer_schedulers.py i tests/train/scheduler_manager/. Zakres naprawy: lunarlearn/train/trainer.py (`_sync_schedulers`, `_owned_schedulers`), lunarlearn/train/scheduler_manager/scheduler_manager.py i docstring `AuxiliaryClassifier`.

COMMIT 1 — testy.
1. K-694. Dwa schedulery jednego atrybutu u różnych właścicieli, przypisane w różnych hookach (`optimizer.scheduler` w `on_epoch_end`, `layer.scheduler` w następnym `on_epoch_start`). LR ze wzoru w każdej epoce i wagi bitowo takie same z `ModelCheckpoint` i bez niego.
2. K-695. `scheduler_manager.register(s)` przed przypisaniem `s` do właściciela i po nim, z synchronizacją pomiędzy i bez niej, potem odłączenie od właściciela: `s` działa dalej. Scheduler podmieniony u właściciela znika, także po `auto_register_all()` wywołanym przez użytkownika.
3. K-696. Głowica jako funkcja, np. `AuxiliaryClassifier(0, lambda x: layer(x), loss)`: `train()` i `state_dict()` działają, a strata i gradienty modelu są jak w pętli torch.
4. Każdy scheduler robi najwyżej jeden krok na epokę albo na partię, także wtedy, gdy ma dwóch właścicieli i ręczną rejestrację. Wznowienie ze stanu daje te same LR.

COMMIT 2 — naprawa.
- K-694: lista po każdej synchronizacji to schedulery właścicieli w stałej kolejności, a po nich ręczne w kolejności rejestracji. Nie zależy od zapisu stanu.
- K-695: ręczna rejestracja jest zapamiętana osobno, także gdy `s` ma już właściciela. `auto_register_all()` na menedżerze `Trainer` nie oznacza schedulerów jako ręczne.
- K-696: głowica bez `modules()` jest pomijana przy zbieraniu schedulerów. Docstring mówi, że `Trainer` nie widzi parametrów ani schedulerów warstw wewnątrz takiej funkcji.
Poprawkę bez `auto_register_all()` sprawdzono na kopii w F5.2a-C. Nazwy, sygnatury i format zapisanego stanu się nie zmieniają. Przebiegi M1–M3 mają jednego właściciela, więc ich LR zostaje bitowo ten sam: dodaj porównanie krótkiego przebiegu z wersją sprzed zmiany.
Kontrola czułości: lista w kolejności rejestracji, ręczne przed właścicielami, `register` bez zapamiętania, `auto_register_all()` oznaczające ręczne, brak usunięcia podmienionego schedulera, dwa kroki na epokę, wyjątek dla głowicy bez `modules()`.
Pełna kontrola przed każdym commitem z kodem biblioteki.
```

##### F7.1-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.1 na gałęzi rework: schedulery w `Trainer`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.1.
Zakres: commity z `git log --oneline --grep="^F7.1:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe sekwencje zdarzeń (przypisanie, podmiana, odłączenie, `register`, `auto_register_all`, zapis i odczyt stanu, przerwanie wyjątkiem) na 200 ziarnach: LR z zapisem stanu i bez niego takie same.
2. `ReduceLROnPlateau`, AdaS i scheduler krokowy razem w jednym przebiegu.
3. Stary zapis stanu sprzed F7.1 wczytuje się bez zmian.
```

#### F7.2 — pominięte pozycje w `Trainer`, `accuracy` i metrykach (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.2 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-176, D-203 (pkt 1 i 7) i K-909.
Zakres testów: tests/train/utils/, tests/train/test_trainer.py, test_trainer_metrics.py, tests/train/metrics/. Zakres naprawy: lunarlearn/train/utils/utils.py (`accuracy`), lunarlearn/train/trainer.py, lunarlearn/train/metrics/ (tylko obsługa pominiętych etykiet i osi klas).

Problem. `CrossEntropy(ignore_index=…)` uśrednia po liczonych pozycjach, ale `Trainer` waży stratę partii liczbą próbek (`evaluate`, pasek postępu), a `accuracy` liczy pominięte pozycje jako błędy. `accuracy` wymaga też osi klas 1, więc logity (N, T, V) z etykietami (N, T) kończą się błędem.

Rozstrzygnięte:
- Źródłem ustawień jest strata: `Trainer` czyta `ignore_index` i `axis` z `loss_fn`, gdy je ma (`CrossEntropy`), i podaje je do `accuracy` i do metryk. Nowe argumenty `accuracy(..., axis=1, ignore_index=None)` mają wartości domyślne z dzisiejszym zachowaniem.
- Waga partii to liczba liczonych pozycji. Bez `ignore_index` waga zostaje liczbą próbek, więc historia M1–M3 jest bitowo bez zmian. Partia bez liczonych pozycji (strata NaN według D-176) ma wagę 0 i nie psuje średniej epoki, a krok optymalizatora dalej działa według reguł z `Trainer` dla gradientu 0.
- Epoka bez żadnej liczonej pozycji daje stratę i dokładność NaN.
- Metryki klasyfikacji dostają tylko liczone pozycje, spłaszczone do (M, C) i (M,). `ConfusionMatrix`, `F1_score` i pozostałe klasy nie zmieniają podpisów.
- Liczba liczonych pozycji to jeden odczyt hosta na partię, razem ze stratą. Bez `ignore_index` nie ma nowego odczytu.

COMMIT 1 — testy. Strata i dokładność epoki wobec jednego `torch.nn.CrossEntropy(ignore_index=…)` policzonego na całej epoce naraz, z różnym paddingiem w partiach i ostatnią partią krótszą. Kształty (N, C), (N, C, H, W), (N, T, V) z `axis=-1`. `ignore_index` −100 i z zakresu klas.
Akumulacja gradientu, `evaluate` z metrykami i bez, partia w całości pominięta, `DeepSupervision` z głowicami, etykiety miękkie z mixup bez zmian. Marker `gpu` w float32 i z AMP. Porównanie krótkiego treningu bez `ignore_index` z wersją sprzed zmiany (bitowo).
Akumulacja: dziś gradient grupy to średnia średnich z partii. Udokumentuj to w docstringu i sprawdź testem, nie zmieniaj reguły.
Kontrola czułości: waga równa liczbie próbek, pominięte liczone jako błąd, pominięte liczone jako trafienie, oś 1 na sztywno, NaN dodany do średniej, metryka na wszystkich pozycjach.

COMMIT 2 — naprawa. Pełna kontrola przed commitem (`Trainer`). Zmierz krok M1 i M3 przed i po przez `scripts/compare.py`: bez `ignore_index` nie może być wolniejszy.
```

##### F7.2-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.2 na gałęzi rework: `Trainer`, `accuracy` i metryki z pominiętymi pozycjami. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.2.
Zakres: commity z `git log --oneline --grep="^F7.2:"`.

Oprócz punktów szablonu sprawdź:
1. Trening małego `Transformer` na tekstach różnej długości z paddingiem z `collate_*`: historia wobec ręcznej pętli i torch.
2. Segmentacja z pikselami bez etykiety (255) i partia, w której wszystkie piksele są pominięte.
3. Własna funkcja straty bez `ignore_index` i `axis`, oraz strata z atrybutem o tej samej nazwie i innym znaczeniu.
4. Historia M1 (kilka partii) bitowo taka jak przed F7.2.
```

#### F7.3 — EMA wag modelu jako callback (F)

**Agent · effort:** Codex · high

```text
Zadanie F7.3 (typ F — nowa funkcja). Szablon: docs/PLAN.md §5.3. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-124, D-176 i D-203 (pkt 4).
API poniżej jest rozstrzygnięte przez właściciela (D-204), więc nie czekaj na akceptację projektu. Zatrzymaj się tylko wtedy, gdy kod wymaga odstępstwa.

`ModelEMA(decay=0.999, use_for_eval=True)` w `lunarlearn/train/callbacks/model_ema.py`, dziedziczy po `Callback`, eksport w `train/callbacks/__init__.py`.
- Po każdym kroku optymalizatora: w_ema = d·w_ema + (1 − d)·w. Licznik to `trainer.trained_steps`, a nie liczba partii: przy `accumulation_steps` > 1 i przy kroku odrzuconym przez AMP średnia się nie zmienia. Pierwszy krok kopiuje wagi, jak `AveragedModel`.
- Średnie obejmują unikatowe parametry (wspólna waga raz), także zamrożone. Bufory (statystyki BatchNorm) są kopiowane z modelu, a nie uśredniane, jak w `AveragedModel(use_buffers=False)` z buforami modelu używanego do walidacji.
- `use_for_eval=True`: na czas walidacji w `Trainer.train` wagi modelu zastępuje średnia, a potem wracają wagi treningowe, bitowo, także po wyjątku i Ctrl+C. `ReduceLROnPlateau`, `EarlyStopping` i `ModelCheckpoint` widzą więc wynik średnich wag.
- Poza `Trainer`: `ema.update(model)`, menedżer kontekstu `ema.average_weights(model)` do próbkowania i `ema.copy_to(model)`. Z tych metod korzystają F7.12 i F7.13.
- Model leniwy przed pierwszym forwardem: `update` i `average_weights` dają `RuntimeError` z radą, żeby wykonać jeden forward (D-203 pkt 4). W `Trainer` problem nie występuje, bo warstwy inicjalizuje `_initialize_lazy_layers`.
- Stan: `state_dict` i `load_state_dict` w formacie używanym przez `lunarlearn.save` i `load`. Sprawdź, czy `Trainer.state_dict` pomija callbacki (dziś tak): wtedy zapis EMA jest osobnym plikiem i docstring pokazuje, jak wznowić trening. Formatu stanu `Trainer` nie zmieniaj.
- Zapis z `ModelCheckpoint` w `on_epoch_end` zawiera wagi treningowe, nie średnie. `Ranger21(use_ema=True)` ma własną średnią: razem działają niezależnie, docstring odradza używanie obu.
- `decay` poza [0, 1) → ValueError.
Jeśli `Callback` nie ma zdarzenia przed walidacją i po niej, dodaj je do bazy i do `Trainer` (`on_validation_start`, `on_validation_end`). Istniejące callbacki użytkownika bez tych metod muszą dalej działać.

Testy: `torch.optim.swa_utils.AveragedModel` z `get_ema_multi_avg_fn(d)` po 30 krokach SGD i Adama, model z BatchNorm, wspólna waga, `accumulation_steps=3`, krok odrzucony przez AMP (`gpu`), walidacja na średnich i powrót wag, wyjątek w walidacji, zapis i wznowienie wobec ciągłego przebiegu, zmiana urządzenia, float32 na GPU.
Kontrola czułości: aktualizacja co partię, zamienione d i 1 − d, brak kopii przy pierwszym kroku, wagi nieprzywrócone po wyjątku, wspólna waga uśredniona dwa razy, średnia zapisana jako referencja do wag modelu, bufory pominięte.
Koszt: jedna operacja na parametr bez odczytu hosta. Zmierz krok M1 z callbackiem i bez niego. Pełna kontrola przed commitem, który zmienia `Trainer`.
```

##### F7.3-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.3 na gałęzi rework: `ModelEMA`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.3.
Zakres: commity z `git log --oneline --grep="^F7.3:"`.

Oprócz punktów szablonu sprawdź:
1. 100 kroków z losowymi odrzuceniami AMP i akumulacją wobec `AveragedModel` na CPU i GTX 1060.
2. Razem z `ModelCheckpoint(save_best_only=True)`, `EarlyStopping` i `ReduceLROnPlateau`: co jest zapisane i co było mierzone.
3. Pamięć GPU po wielu epokach (podmiana wag nie zostawia kopii) i powrót wag po Ctrl+C w walidacji.
4. Optymalizatory, które trzymają referencję do `master.data`: po podmianie i powrocie krok jest taki jak bez EMA.
```

#### F7.4 — wspólne części Transformera (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F7.4 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-106, D-203, D-204, K-525, K-888, K-908 i Z-165.
Zakres testów: tests/nn/transformer/ i tests/nn/layers/ (łatki). Zakres naprawy: lunarlearn/nn/transformer/ (MultiHeadAttention, FeedForward, bloki, Transformer, ViT, Swin, kernel przyczynowy) oraz lunarlearn/nn/layers/patch_embedding.py i conv_patch_embedding.py.
Wszystkie nowe argumenty są słownikowe, na końcu podpisu, z domyślną wartością dającą bitowo dzisiejszy wynik, stan i losowania wag. M3 (`examples/03_char_gpt.py`) nie może się zmienić.

1. `bias=False` w `MultiHeadAttention`, `EncoderBlock`, `DecoderBlock`, `Transformer` i `VisionTransformer`: przy True biasy Q, K, V i wyjścia, jak `torch.nn.MultiheadAttention(bias=True)` (K-908). Także z GQA, cache i uwagą krzyżową.
2. K-888. Bloki i `Transformer` tworzą normę przez `norm(axis=-1)` albo `norm()`, a `RMSNorm` wymaga `normalize_shape`. Jeden prywatny pomocnik tworzy normę dla `d_model`; `norm` zostaje klasą, `LayerNorm` jak dziś.
3. `ff_activation="swiglu"` w `FeedForward`: (swish(x·W1) ⊙ x·W3)·W2 bez biasów (Shazeer 2020, LLaMA). `ff_dim` to szerokość W1 i W3. Istniejące aktywacje bez zmian.
4. Wyjście `Transformer`: `use_output_head=True` zostaje (norma i dodatkowa warstwa Dense). Nowe `final_norm=False` (sama norma przed projekcją, jak w GPT-2 i LLaMA), `output_bias=True` i `tie_weights=True`. `final_norm` razem z `use_output_head` → ValueError. `tie_weights=False` daje osobną macierz projekcji, także przy zapisie i odczycie przed pierwszym forwardem.
5. Łatki (K-525): `bias` w `PatchEmbedding` i `ConvPatchEmbedding` (domyślnie jak dziś, False). `norm=True` już mają. `VisionTransformer` dostaje `patch_bias=False` i `patch_norm=True`, a `SwinTransformer` `patch_bias=False`. Wartości domyślne modeli zoo zmieniają dopiero F7.8 i F7.9.
6. Z-165: `CausalScaledDotProductAttention` bierze maskę z bufora `make_causal_mask` zamiast budować `ops.tril(ops.ones((T, S)), k=start_pos)` w każdej warstwie. Dla dowolnych T, S i `start_pos` to wycinek `make_causal_mask(max(S, start_pos + T))[..., start_pos:start_pos + T, :S]`. Maska jest wspólna, więc kernel jej nie modyfikuje.

COMMIT 1 — testy. Wyrocznia torch: `MultiheadAttention(bias=True)`, `TransformerEncoderLayer` (pre i post norm), własny blok torch z `RMSNorm` i SwiGLU: forward, gradienty każdego parametru, 5 kroków SGD. Liczby parametrów małych konfiguracji ze wzoru.
Maska: wynik i gradient dla T = S, T ≠ S i `start_pos` > 0 (cache) na CPU i GPU, dwa kolejne forwardy różnej długości, `autocast`. Krok po kroku z cache wobec pełnego forwardu dla każdego nowego argumentu. Zapis i odczyt do nowego modelu przed pierwszym forwardem.
Domyślne argumenty: wagi, wynik i stan bitowo jak przed zmianą, przy tym samym ziarnie (porównaj z kopią HEAD).
Kontrola czułości: bias tylko w Q, bias dodany przed podziałem na głowy w złej osi, SwiGLU z zamienionymi W1 i W3 przy asymetrycznej aktywacji, brak ostatniej normy, wycinek maski bez `start_pos`, maska zmieniona w miejscu, projekcja związana mimo `tie_weights=False`, dodatkowe losowanie przy domyślnych argumentach.

COMMIT 2 — naprawa. Zmierz krok małego dekodera z kernelem przyczynowym przed i po (Z-165) przez `scripts/compare.py` na CPU i GTX 1060 i wpisz tabelę do STATUS.md.
```

##### F7.4-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.4 na gałęzi rework: wspólne części Transformera. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.4.
Zakres: commity z `git log --oneline --grep="^F7.4:"`.

Oprócz punktów szablonu sprawdź:
1. 300 losowych konfiguracji (bias, norma, pozycja normy, GQA, tryb pozycji, cache, uwaga krzyżowa, SwiGLU) wobec własnej referencji torch na CPU i GTX 1060, także w `autocast`.
2. Brak przecieku przyszłości z kernelem przyczynowym i cache.
3. M3: kilka partii `examples/03_char_gpt.py` bitowo jak przed F7.4 na CPU.
4. Czy bufor maski nie rośnie bez ograniczeń i czy działa po zmianie urządzenia i typu.
```

#### F7.5 — ResNet, ResNeXt i RegNet (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.5 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-101, D-203, K-233, K-304, K-490–K-494 i K-907.
Zakres testów: tests/train/models/ (wspólny pomocnik i test_resnet.py, test_regnet.py), tests/nn/resblocks/ (K-494). Zakres naprawy: lunarlearn/train/models/vision/resnet.py, regnet.py i lunarlearn/nn/resblocks/base_resblock.py (tylko K-494).

COMMIT 1 — testy.
1. Pomocnik wspólnego zestawu z wstępu fazy (konstrukcja, CPU i GPU, gradienty, krok, zapis i odczyt).
2. ResNet: liczba parametrów dla 1000 klas ResNet-18 11 689 512, ResNet-34 21 797 672, ResNet-50 25 557 032, ResNeXt-50 32×4d 25 028 904. Szerokości etapów ResNeXt (128, 256, 512, 1024 w 32 grupach, wyjścia 256–2048) i kształty map po każdym etapie dla wejścia 224×224 (`slow`) i 64×64.
   `stem=False` dla małych obrazów. `zero_init_residual`: zerowa jest skala ostatniej normy gałęzi (`norm2` w Basic, `norm3` w Bottleneck i ResNeXt), domyślnie wyłączone jak w torchvision.
3. Cały mały ResNet (Basic i Bottleneck, po jednym bloku na etap, szerokość 8) wobec tego samego modelu złożonego w torch z tymi samymi wagami: wynik, gradienty, statystyki BatchNorm po 3 krokach SGD.
4. RegNetY-16GF według torchvision (`regnet_y_16gf`): głębokości 2, 4, 11, 1, szerokości 224, 448, 1232, 3024, szerokość grupy 112, łodyga 32, blok 1×1 → 3×3 w grupach → SE → 1×1 bez zwężenia, SE po drugiej konwolucji z redukcją liczoną od szerokości wejścia bloku (0,25), konwolucje bez biasu przy normie.
   83 590 140 parametrów (wzorem albo `slow`), a mały wariant wobec torch. K-304: stan skrótu wczytany przed pierwszym forwardem.
5. K-494: `BasicResBlock(np.int64(8))` działa, `True` i 8.0 dają ValueError.

COMMIT 2 — naprawa.
- K-490: `Sequential` albo lista w `ModuleList`. K-233: `groups` przed `_make_layer`. K-491: zerowanie `norm3`, gdy istnieje, inaczej `norm2`, przez ustawienie skali, a nie flagi `zero_init`. K-492: łodyga bez biasu. K-493: etapy ResNeXt z `filters` 256·2^i przy `bottleneck_ratio=2`.
- K-907: `strides = strides[i]` nadpisuje listę, `self.filters` i `self.strides` nie istnieją, brak grup. Pozostałe odstępstwa z pkt 4. Skrót buduj w `initialize`, jak ResBlocki po F3.17N (K-304).
- Sonda F6.9 na kopii: po obejściu K-233, K-490 i K-491 ResNet-18, 34 i 50 mają dokładnie 64 parametry za dużo (K-492), a reszta się zgadza.
Kontrola czułości: bias łodygi, zerowanie `norm2` w Bottleneck, stride w złej konwolucji Bottleneck, skrót bez normy, ratio 4 w ResNeXt, SE przed drugą konwolucją, redukcja SE od wyjścia, pominięty stan skrótu.
```

##### F7.5-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.5 na gałęzi rework: ResNet, ResNeXt, RegNet. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.5.
Zakres: commity z `git log --oneline --grep="^F7.5:"`.

Oprócz punktów szablonu sprawdź:
1. Własny ResNet i RegNet w torch według kodu torchvision (z publikacji i pamięci, bez instalowania): nazwy i kształty wszystkich parametrów w kolejności, nie tylko suma.
2. 10 kroków SGD na GTX 1060 z `autocast` i bez.
3. Czy wspólny pomocnik testów naprawdę pada, gdy jeden parametr nie dostaje gradientu albo stan nie zostaje wczytany.
```

#### F7.6 — `ceil_mode` i GoogLeNet (F)

**Agent · effort:** Codex · high

```text
Zadanie F7.6 (typ F). Szablon: docs/PLAN.md §5.3. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-102, D-103, D-176, K-502–K-504 i Z-104.
API jest rozstrzygnięte w D-103, więc nie czekaj na akceptację projektu. Zakres: lunarlearn/nn/layers/ (cztery warstwy poolingu 1D i 2D i ich pomocniki), lunarlearn/nn/inception/, lunarlearn/train/models/vision/googlenet.py.

Trzy części, każda jako para commitów (testy, kod):
1. `ceil_mode=False` w `MaxPool1D`, `MaxPool2D`, `AveragePool1D` i `AveragePool2D`. Liczba wyjść to ceil((n + 2p − k)/s) + 1, a ostatnie okno musi zaczynać się w wejściu albo w lewym paddingu. Wyrocznia torch: wynik i gradient dla różnych n, k, s i paddingu.
   `AveragePool*` z paddingiem i niepełnym ostatnim oknem dzieli jak torch przy `count_include_pad=True` (pozycje poza paddingiem się nie liczą). `padding="same"` razem z `ceil_mode=True` → ValueError. Domyślna ścieżka bitowo bez zmian i nie wolniejsza (M2).
2. `InceptionV1Block(kernel_5x5=5)`: rozmiar jądra drugiej konwolucji gałęzi 5×5, padding "same". Docstring opisuje wartość 3 jako odstępstwo torchvision. K-504: docstring `InceptionV2Block` mówi, że max pool w gałęzi pool to odstępstwo od average pooling z Inception-v3 i torchvision.
3. GoogLeNet według `torchvision.models.googlenet` 0.20.1 z `aux_logits=False`: łodyga bez biasu przy normie (K-502, `ConvBlock` z `bias=None` jak `InceptionV1Block`), gałąź „5×5” z jądrem 3×3, BatchNorm2D z `epsilon=1e-3`, max pool 3×3/2 i przed etapem 5 2×2/2, oba z `ceil_mode=True` bez paddingu, `keep_prob=0.8`, bez głowic pomocniczych.
   Test: 6 624 904 parametrów (1000 klas), kształty map po każdym poolingu dla 224×224 (`slow`): 56, 28, 14, 7. Wspólny zestaw z F7.5 na małym obrazie. Mały wariant albo sama łodyga i jeden etap wobec torch z tymi samymi wagami.
Kontrola czułości: floor zamiast ceil, okno zaczynające się w prawym paddingu, dzielenie przez pełne k² w niepełnym oknie, gradient bez obciętego okna, jądro 5 w GoogLeNet, `epsilon` domyślny, bias w łodydze.
```

##### F7.6-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.6 na gałęzi rework: `ceil_mode`, Inception V1 i GoogLeNet. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.6.
Zakres: commity z `git log --oneline --grep="^F7.6:"`.

Oprócz punktów szablonu sprawdź:
1. 500 losowych konfiguracji poolingu (n, k, s, p, `ceil_mode`, wymiar) wobec torch na CPU i GTX 1060, wynik i gradient, także remisy w max pool.
2. Krok M2 przed i po (`scripts/compare.py`).
3. `output_shape` warstw zgodny z rzeczywistym wynikiem przy `ceil_mode=True`.
```

#### F7.7 — EfficientNet, ConvNeXt, MobileNetV2, VGG i AlexNet (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.7 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-111, D-203, K-546, K-906, K-908, K-910 i Z-118.
Zakres testów: tests/train/models/. Zakres naprawy: lunarlearn/train/models/vision/efficientnet.py, convnext.py, mobilenet.py, vgg.py, alexnet.py.

COMMIT 1 — testy. Wspólny zestaw z F7.5 dla każdego modelu i liczba parametrów dla 1000 klas (torchvision):
- EfficientNet B0 5 288 548, B1 7 794 184, B2 9 109 994, B3 12 233 232, B4 19 341 616, B5 30 389 784, B6 43 040 704, B7 66 347 960.
- ConvNeXt T 28 589 128, S 50 223 688, B 88 591 464, L 197 767 336.
- MobileNetV2 1,0 3 504 872, 0,5 1 968 680 (sonda: już zgodne).
- VGG-11 132 863 336, 13 133 047 848, 16 138 357 544, 19 143 667 240 przy wejściu 224×224. Głowa Dense zależy od rozmiaru obrazu, więc na małym obrazie licz wzorem.
- AlexNet 60 965 224. To oryginał z dwiema grupami (Krizhevsky 2012), a nie wariant torchvision (61 100 840). Sonda: zgodne. Docstring ma to opisywać.
Małe warianty EfficientNet w jednym teście, większe wzorem albo `slow`. Bloki `MBConv`, `SEBlock` i `ConvNeXtBlock` wobec tych samych bloków w torch z tymi samymi wagami: wynik, gradienty.
K-546: `gamma` ma `unit_axes == ()`, także po wczytaniu `state_dict` do nowego bloku. Ranger21 z `use_gc=True` zmienia ją przy stałym gradiencie, a Muon daje krok `torch.optim.SGD` z Nesterovem na wektorze (C,), jak `test_muon_vectors`.

COMMIT 2 — naprawa.
- K-906: redukcja SE liczona od kanałów wejścia bloku, a nie od kanałów po rozszerzeniu, konwolucje łodygi i głowy bez biasu przed BN. Próbna poprawka na kopii dała dokładne liczby dla B0–B3. `MobileNetV2`: domyślne `dropout_keep=0.2` oznacza zachowanie 20%, ma być 0,8 (dropout 0,2 z publikacji).
- K-908: bias w łodydze i konwolucji depthwise ConvNeXt (sprawdzone na kopii: T i S dokładne).
- K-546: `unit_axes = ()` (D-111). K-910: `assert` → ValueError, domyślne listy → krotki, docstringi z publikacją.
Kontrola czułości: redukcja SE od rozszerzonych kanałów, bias przed BN, brak skrótu przy stride 1, stochastic depth w `eval()`, `gamma` bez `unit_axes`, zamienione `dropout_keep`, kolejność etapów ConvNeXt 3, 3, 9, 3.
```

##### F7.7-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.7 na gałęzi rework: EfficientNet, ConvNeXt, MobileNetV2, VGG, AlexNet. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.7.
Zakres: commity z `git log --oneline --grep="^F7.7:"`.

Oprócz punktów szablonu sprawdź:
1. Kształty wszystkich parametrów EfficientNet-B0 i ConvNeXt-T w kolejności, z własnej definicji w torch, a nie tylko suma.
2. Prawdopodobieństwa stochastic depth i dropout w kolejnych blokach wobec publikacji.
3. Kilka kroków każdego modelu na małych obrazach na GTX 1060 z `autocast`: strata spada, brak NaN.
```

#### F7.8 — ViT, DeiT i Swin (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.8 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-106, D-107, D-203, D-204, K-035, K-525, K-527, K-528, K-908, K-910, Z-107 i Z-108. Wymaga F7.4.
Zakres testów: tests/train/models/, tests/nn/transformer/ (Swin). Zakres naprawy: lunarlearn/train/models/vision/vit_b16.py, deit.py, swin.py i lunarlearn/nn/transformer/swin_transformer.py (tylko K-528).

COMMIT 1 — testy. Wspólny zestaw z F7.5 oraz:
1. Liczba parametrów dla 224×224 i 1000 klas: ViT-B/16 i DeiT-B 86 567 656, DeiT-B z tokenem destylacji 87 338 192, DeiT-Ti 5 717 416, DeiT-S 22 050 664 (timm), Swin-T 28 288 354, Swin-S 49 606 258, Swin-B 87 768 224 (torchvision). DeiT-Ti i Swin-T przez utworzenie, większe wzorem albo `slow`.
2. Mały ViT wobec torch z tymi samymi wagami: norma przed gałęziami i jedna na końcu, biasy w attention i projekcji łatek, bez normy po łatkach, GELU, token klasy. Wynik i gradienty.
   Wynik modeli zoo: dziś `VIT_B16` i `DeiT` zwracają krotkę (logity, None). Bez destylacji mają zwracać same logity (D-203 pkt 1). Z tokenem destylacji w treningu para (logity klasy, logity destylacji), a w `eval()` ich średnia (Touvron i in. 2021). `VisionTransformer` dalej zwraca parę.
3. Swin: K-528. `SwinTransformer(patch_size=2, embed_dim=8, depths=(2, 2), num_heads=(2, 4), window_size=4)` na 8×8 i 12×12 (wymagana wielokrotność 16) oraz `SwinTiny()` na 192×192 (wielokrotność 224) dają ValueError z rozmiarem obrazu, etapem, siatką, oknem, wielokrotnością i najbliższymi poprawnymi rozmiarami.
   `SwinTiny()` działa bez argumentów (K-527), forward na 224×224 (`slow`, ok. 2,5 s na CPU w float32).

COMMIT 2 — naprawa.
- K-908: w ViT i DeiT `bias=True`, `patch_bias=True`, bez normy po łatkach i `norm_position="pre"`. Swin z `patch_bias=True`.
- Z destylacją `VisionTransformer` ma dwie końcowe normy (`cls_head` i `dist_head`), a DeiT jedną wspólną, stąd 2·d_model parametrów za dużo. Jeśli wspólna norma zmieniłaby format stanu bez destylacji, zatrzymaj się i opisz warianty.
- K-527: `patch_size=4` domyślnie. K-035: krotki. K-910: ValueError zamiast `assert`, docstringi z publikacją. Dalsze argumenty `**kwargs` przechodzą do `VisionTransformer`.
- K-528: kontrola na początku `SwinTransformer.forward`. Każdy bok musi być wielokrotnością `patch_size·window_size·2^(etapy−1)`. Błąd w `SwinBlock.forward` zostaje dla bezpośredniego użycia bloku.
Kontrola czułości: norma po gałęzi, brak ostatniej normy, brak biasu łatek, dodatkowa norma łatek, token klasy na końcu, wielokrotność bez 2^(etapy−1), kontrola tylko wysokości obrazu.
```

##### F7.8-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.8 na gałęzi rework: ViT, DeiT, Swin. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.8.
Zakres: commity z `git log --oneline --grep="^F7.8:"`.

Oprócz punktów szablonu sprawdź:
1. Kształty parametrów DeiT-Ti i Swin-T w kolejności wobec własnej definicji w torch.
2. Obrazy prostokątne i skrajne rozmiary w Swin: komunikat podaje rozmiary, które rzeczywiście działają.
3. Trening DeiT-Ti na `make_shapes` (kilkadziesiąt kroków, GTX 1060): strata spada, także z `autocast` i tokenem destylacji.
```

#### F7.9 — GPT-2, LLaMA, BERT, T5 i `generate` (T)

**Agent · effort:** Codex · high

```text
Zadanie F7.9 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203 (pkt 1, 2, 6), D-204, K-269, K-417, K-470, K-648, K-888–K-890, K-909, K-910 i Z-087. Wymaga F7.2 i F7.4.
Zakres: lunarlearn/train/models/nlp/ i błąd typu w lunarlearn/nn/layers/embedding.py (K-910) → tests/train/models/test_nlp.py, test_generate.py, tests/nn/layers/.

1. Wspólny zestaw z F7.5 dla GPT2, LLaMA, BERT i T5 w małych konfiguracjach. Domyślny wynik GPT2, LLaMA i T5 to same logity (N, T, V), a krotka `(logits, attn, cache)` tylko przy `use_cache=True` albo `return_attn=True`.
   BERT: obie głowy → słownik `mlm_logits` i `nsp_logits`, jedna głowa → same jej logity, bez głów albo `return_hidden=True` → stany ukryte (N, T, d_model).
2. Liczba parametrów: GPT-2 124 439 808, Medium 354 823 168, Large 774 030 080, XL 1 557 611 200, LLaMA-7B 6 738 415 616, BERT-base 109 482 240 z segmentami i poolerem. Wzorem z konfiguracji klasy, a wzór sprawdź na małym modelu. Bez embeddingu segmentów BERT ma mniej o 2·d_model: odstępstwo opisuje docstring.
3. Mały GPT-2 (norma przed gałęziami i końcowa, wspólna waga bez biasu wyjścia, biasy w attention), LLaMA (RMSNorm, SwiGLU, RoPE, GQA, osobna projekcja bez biasu) i BERT (MLM ze wspólną wagą embeddingu, K-269) wobec tych samych modeli w torch: wynik, gradienty, 5 kroków Adama.
4. Własności: brak przecieku przyszłości w GPT2, LLaMA i dekoderze T5, padding nie zmienia pozostałych pozycji, trening przez `Trainer` z `CrossEntropy(axis=-1, ignore_index=pad)` (F7.2).
5. `generate(input_ids, max_new_tokens=50, temperature=1.0, top_k=None, top_p=1.0, do_sample=False, eos_id=None, pad_idx=None, use_cache=True, stream=False)`, w T5 dodatkowo `decoder_start_id=0`, wspólne dla modeli:
   - wynik int64 `Tensor` (N, T + nowe), w T5 (N, 1 + nowe). `stream=True` zwraca generator kolejnych tokenów (N, 1), a zwykłe wywołanie nie jest generatorem.
   - z cache i bez cache te same tokeny, a do modelu z cache trafiają tylko nowe tokeny (policz długości wejść). Zgodność z naiwną pętlą pełnych forwardów, zachłannie i z próbkowaniem przy tym samym ziarnie.
   - losowanie na hoście z generatora NumPy: te same tokeny na CPU i GPU dla tych samych logitów. Rozkład top-k i top-p wobec wyliczenia ręcznego (najmniejszy zbiór o sumie ≥ p, zawsze co najmniej jeden token), częstości 20 tys. losowań w granicach błędu.
   - `eos_id`: wiersz zakończony dostaje dalej `pad_idx` (albo `eos_id`), a pętla kończy się, gdy skończą wszystkie. Prompty różnej długości z paddingiem z lewej strony.
   - tryb `train`/`eval` wraca także po wyjątku i przerwanym generatorze, bez grafu gradientu. Przekroczenie `max_len` → ValueError przed pętlą. `temperature` ≤ 0, `top_p` poza (0, 1], `top_k` < 1 → ValueError.
6. Trening L3 (`slow`): mały GPT-2 na sekwencjach z `make_copy_task`, dokładność ≥ 0,95 na nowych danych, potem `generate` odtwarza cel.
7. K-910: `Embedding` z tablicą NumPy albo CuPy daje czytelny błąd z radą `Tensor(ids, dtype=int64)` albo ją przyjmuje, jak inne warstwy: ustal z sąsiednich plików.
Kontrola czułości: cała sekwencja przy cache, pozycje od 0 przy cache, suma top-p ostro większa, sortowanie rosnące, tokeny po `eos`, brak powrotu trybu, projekcja BERT z kopią wagi, dodatkowa warstwa Dense w głowie LLaMA, biasy w LLaMA, norma po gałęzi w GPT-2.
```

#### F7.9N — naprawa modeli NLP i `generate` (N)

**Agent · effort:** Codex · high

```text
Zadanie F7.9N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6.
Napraw: K-269, K-417, K-470, K-648, K-888 (część LLaMA), K-889, K-890, K-909 (wyjście modeli), K-910 (`Embedding`) i pozostałe K z xfaili F7.9. Kontrakt: D-203 i prompt F7.9. Zakres zmian: lunarlearn/train/models/nlp/ i komunikat w lunarlearn/nn/layers/embedding.py:58.
- Jedna implementacja `generate` w prywatnym module `train/models/nlp/_generation.py`, której używają GPT2, LLaMA i T5. Wzorem jest generowanie z cache w `examples/03_char_gpt.py`. Próbkowanie na tablicy hosta w NumPy: jeden odczyt logitów ostatniej pozycji na krok, bez `Tensor.__setitem__` (K-648).
- `pad_idx`, `cache` i `use_cache` podawane po nazwie (K-417). GPT-2: `norm_position="pre"`, `final_norm=True`, `output_bias=False`, `bias=True`. LLaMA: `norm=RMSNorm`, `ff_activation="swiglu"`, `final_norm=True`, `tie_weights=False`, `output_bias=False`, bez dodatkowej warstwy głowy (argumenty z F7.4).
- BERT (K-269, K-889): stany ukryte bierz z `Transformer.encoder`, bez projekcji na słownik. Projekcja MLM liczy h @ W.T z tym samym parametrem embeddingu, z własnym biasem, także po zapisie i odczycie przed pierwszym forwardem.
- T5 (K-890): `BaseLayer.__call__` wymaga pozycyjnego wejścia. `generate`: `int64` na wejściu dekodera, trzy wartości z `Transformer.decoder`, projekcja jak w `Transformer.forward`, enkoder liczony raz. `T53B` i `T511B` mają w publikacji 32 i 128 głów po 128 wymiarów, czego `MultiHeadAttention` nie obsługuje: docstring opisuje to odstępstwo.
- Zmiana domyślnego wyniku z krotki na logity to zmiana publicznego API (D-203): opisz ją w docstringach i sprawdź użycia w `examples/`.
Optymalizacja (AGENTS.md §6.1a), osobny commit: zmierz `generate` 200 tokenów małego GPT-2 z cache na CPU i GTX 1060 i liczbę odczytów hosta na krok (ma być jeden).
```

##### F7.9N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F7.9 (testy) i F7.9N (naprawa) na gałęzi rework: modele NLP i `generate`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F7.9:"` i `git log --oneline --grep="^F7.9N:"`.

Oprócz punktów szablonu sprawdź:
1. 200 losowych konfiguracji `generate` (długość promptu, partia z paddingiem, eos, top-k, top-p, temperatura) z cache i bez cache wobec własnej naiwnej pętli, na CPU i GTX 1060.
2. Kształty parametrów GPT-2 i LLaMA w kolejności wobec własnej definicji w torch.
3. Trening GPT-2 na tekście z BPE przez `Trainer` z paddingiem: strata walidacji wobec ręcznego obliczenia.
4. Pamięć przy długim generowaniu (cache nie trzyma grafu).
```

#### F7.10 — krótki punkt kontrolny w środku F7 (R)

**Agent · effort:** Claude Code · xhigh, pod RTX 4090

```text
Krótki punkt kontrolny w środku fazy F7 (zadanie F7.10). Szablon: docs/PLAN.md §5.5, tylko punkty 1, 2 i 4, bez rozpisywania nowej fazy.
Typ R: nie edytuj kodu biblioteki ani testów. Skrypty treningowe trzymaj poza repo. Pod RTX 4090 tworzy i zatrzymuje właściciel (AGENTS.md §4.1, D-090). Bez poda zrób część lokalną i zgłoś brakujące przebiegi.

1. Na podzie: pełne `pytest -m gpu` (ostatni raz F5.1), przykłady M2 (≥ 70%) i M3 z AMP i bez, przez `start`. Porównaj z wynikami z tabeli kamieni milowych w STATUS.md.
2. ResNet-18 (`stem=False`) na CIFAR-10: odbicie i przesunięcie do 4 pikseli, SGD z momentum, cosine, AMP, najwyżej 15 epok. Próg L3: ≥ 88% test accuracy. Mała CNN z M2 osiąga 82%.
3. Mały GPT-2 z `train/models/nlp` na Tiny Shakespeare na poziomie znaków, rozmiar jak w M3, przez `Trainer`, z `ModelEMA` i bez niego. Próg L3: strata walidacji ≤ 1,60 (M3 ma 1,52). Potem `generate` z top-p i próbka tekstu do oceny właściciela.
4. Pomiary. Z-170: im2col i col2im dla jąder 7×7 (łodyga ResNet i GoogLeNet na 224×224, konwolucje depthwise ConvNeXt), udział w kroku. Z-176: udział `RMSNorm` w kroku LLaMA (`scripts/benchmark.py --profile`). Przy udziale od ok. 10% zaproponuj zadanie, a `GroupNorm` i `InstanceNorm` przez `_affine_normalize`.
5. Oceń F7.0–F7.9: czy D-203 ograniczył zadania „a”, które K doszły, czas zestawu CPU, czy przydział agentów i effortu się sprawdził. Popraw prompty F7.11–F7.18, jeśli wynik tego wymaga, i zaproponuj to właścicielowi przed commitem.
STATUS.md: poziomy ResNet i GPT-2, tabela wyników z urządzeniem i wersją kodu, czasy na podzie (od–do, UTC).
Commit po akceptacji: "plan: checkpoint F7 mid-phase".
```

#### F7.11 — U-Net i DeepLabV3+ (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.11 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203 (pkt 1–3) i K-901. Wymaga F7.2.
Zakres testów: tests/train/models/test_segmentation.py. Zakres naprawy: lunarlearn/train/models/segmentation/.

Rozstrzygnięte (D-203): wynik to surowe logity (N, K, H, W) w rozmiarze wejścia, bez końcowej aktywacji. Argument `final_activation` zostaje, domyślnie None. `num_classes=1` daje jeden kanał do `BinaryCrossEntropy` z logitami.
Softmax po klasach to oś 1. Dziś `get_activation("softmax")` liczy po ostatniej osi, czyli po szerokości obrazu.

COMMIT 1 — testy.
1. Wspólny zestaw z F7.5 dla `UNet` (bilinear i transposed) i `DeepLabV3Plus`, z domyślnymi argumentami i małymi.
2. U-Net (Ronneberger i in. 2015, z normą i paddingiem): szerokości enkodera f, 2f, 4f, …, środek f·2^depth, dekoder malejąco f·2^(depth−1), …, f. Kształty map na każdym poziomie, liczba parametrów małej konfiguracji ze wzoru, cały mały model wobec torch z tymi samymi wagami (wynik i gradienty).
   Wejście niepodzielne przez 2^depth → ValueError z najbliższymi poprawnymi rozmiarami.
3. DeepLabV3+ (Chen i in. 2018): ASPP z rozstępami, gałąź obrazu, cechy niskiego poziomu w rozdzielczości 1/4 i zmniejszone do 48 kanałów (skalowane w dół w małych konfiguracjach), powiększanie do rozmiaru cech i wejścia także dla rozmiarów niepodzielnych. Bloki wobec torch.
4. Trening L3 U-Net (`slow`): `make_shapes_segmentation`, `CrossEntropy`, kilkaset kroków. Średnie IoU klas na nowych danych ≥ 0,80. Osobno krótki trening z pikselami 255 i `ignore_index=255` przez `Trainer`.

COMMIT 2 — naprawa K-901: `kernel_size=3, padding=1` w `DoubleConv`, stride w poolingu, jedna lista w `ModuleList`, nieistniejące `self.concat`, kolejność szerokości dekodera, wartości domyślne argumentów, konwolucje bez biasu przed normą, brak automatycznej aktywacji na końcu, `ops.upsample` z dokładnym rozmiarem zamiast dzielenia całkowitego.
Po tych poprawkach oba modele trenowały w sondzie na CPU i GPU. Literówkę w prywatnym atrybucie `bootleneck` popraw, bo żaden zapisany stan jeszcze nie istnieje (model się nie tworzył).
Kontrola czułości: dekoder rosnąco, skrót z sąsiedniego poziomu, sklejenie po złej osi, brak normy, softmax po szerokości, powiększanie 2× zamiast do rozmiaru cech, ASPP z jednym rozstępem.
Jeśli U-Net jest wolny na GPU, zmierz `ops.upsample` i sklejanie i zapisz wynik. Zmiany w `core/` tylko jako Z.
```

##### F7.11-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.11 na gałęzi rework: U-Net i DeepLabV3+. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.11.
Zakres: commity z `git log --oneline --grep="^F7.11:"`.

Oprócz punktów szablonu sprawdź:
1. Obrazy prostokątne i nieparzyste, `depth` 1–4, jeden kanał i trzy.
2. Zgodność przesunięć: maska z U-Net wytrenowanego na `make_shapes_segmentation` pokrywa kształt bez przesunięcia o piksel (obejrzyj kilka PNG poza repo).
3. Trening z `autocast` na GTX 1060 i z `num_classes=1`.
```

#### F7.12 — DDPM (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.12 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203, K-902 i K-903. Wymaga F7.3 i F7.11.
Zakres testów: tests/train/models/test_ddpm.py. Zakres naprawy: lunarlearn/train/models/diffusion/ddpm.py.

COMMIT 1 — testy.
1. `DiffusionSchedule`: β, ᾱ i wariancja a posteriori β̃_t = β_t(1 − ᾱ_{t−1})/(1 − ᾱ_t) policzone w teście w float64, dla T = 1, 50 i 1000, także w float32 na GPU. `q_sample` dla (N, 2), (N, C, H, W) i różnych t w partii, t jako `Tensor` i tablica.
2. `p_mean_variance`: średnia 1/√α_t · (x_t − β_t/√(1 − ᾱ_t)·ε) (Ho i in. 2020, równ. 11). Druga, niezależna wyrocznia: średnia a posteriori q(x_{t−1} | x_t, x_0) z równ. 7 dla x_0 odtworzonego z ε. Obie muszą dać to samo.
   Przy t = 0 wynik bez szumu dla tych wierszy partii, które mają t = 0, także gdy partia ma różne t.
3. Próbkowanie bez grafu gradientu, w `eval()`, z powrotem trybu. To samo ziarno daje te same próbki. Dokładny model ε dla rozkładu normalnego (wzór zamknięty) daje próbki o właściwej średniej i wariancji (tolerancja z liczby próbek).
4. `UNetEpsPredictor` i `TimeChannel`: wspólny zestaw z F7.5, wynik w kształcie wejścia, kanał czasu bez wpływu wartości z innych wierszy partii. Strata DDPM: skalar, wzór MSE na szumie, losowanie t z całego zakresu 0..T−1.
5. Trening L3 (`slow`): dane 2D (osiem gaussów albo dwa księżyce) i mały MLP z embeddingiem czasu zbudowany w teście z publicznych warstw, z `ModelEMA`. Odległość energetyczna próbek od nowych danych ≤ 2× odległość między dwoma zbiorami prawdziwych danych albo próg z kilku ziaren, podany w komentarzu. Średnie wagi nie gorsze niż bieżące.

COMMIT 2 — naprawa.
- K-902: `_gather` indeksuje tablicą całkowitą, a współczynniki dostają kształt (N, 1, …, 1) przez jeden pomocnik zamiast `locals()`.
- K-903: współczynniki średniej. Dziś przy T = 50 i t = 7 czynnik przy x_t to 0,76035 zamiast 1,00147, a przy ε 0,24336 zamiast 0,02678. Wariancja jest poprawna.
- `sample` w `no_grad()`, w `eval()`, na urządzeniu modelu. Model podany przez użytkownika może być dowolnym modułem f(x, t), więc działa też z danymi 2D.
Kontrola czułości: ᾱ_t zamiast ᾱ_{t−1}, brak pierwiastka, szum dodany przy t = 0, warunek `(t == 0).all()` dla mieszanej partii, stary wzór średniej, t przesunięte o 1, wariancja zamiast odchylenia, EMA niewłączone w próbkowaniu.
```

##### F7.12-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.12 na gałęzi rework: DDPM. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.12.
Zakres: commity z `git log --oneline --grep="^F7.12:"`.

Oprócz punktów szablonu sprawdź:
1. Własna implementacja próbkowania w NumPy z tym samym szumem: ta sama trajektoria przez wszystkie kroki, float64.
2. Trening 2D na trzech innych ziarnach i drugim rozkładzie: obejrzyj wykres próbek poza repo.
3. Krótki trening `UNetEpsPredictor` na `make_shapes` 16×16 na GTX 1060: strata spada, próbki bez NaN, pamięć nie rośnie w próbkowaniu.
```

#### F7.13 — GAN (T)

**Agent · effort:** Codex · high

```text
Zadanie F7.13 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-008, D-127, D-203 (pkt 4 i 7), D-204, K-255, K-256, K-894–K-897 i Z-050, Z-051, Z-066 (ostatnie trzy w docs/archive).
Zakres: lunarlearn/nn/gans/ (`GAN`, `Generator`, `Discriminator`, `sample_noise`, kary) → tests/nn/gans/. Istniejące testy `GANLoss` zostają.

1. `Generator()` i `Discriminator()` z domyślnymi argumentami (K-896): kształty jak w DCGAN (Radford i in. 2016), szerokości dyskryminatora rosną (base, 2·base, 4·base, 8·base), konwolucje bez biasu przed normą, wartości generatora w (−1, 1). Wspólny zestaw z F7.5.
2. `GAN.step` wobec pętli torch z tymi samymi wagami, szumem i optymalizatorem, dla vanilla, hinge, lsgan i wasserstein, `d_steps` 1 i 3: wagi D i G po 5 krokach. Krok D nie zostawia gradientu w G, a krok G nie zmienia D.
3. K-256: zwracane `d_loss` i `g_loss` to straty bez skali AMP. Marker `gpu`: te same wartości z AMP i bez (w tolerancji), skala aktualizowana po kroku D i po kroku G, krok odrzucony przy inf nie zmienia wag ani EMA.
4. Próbki do kroku D powstają w `no_grad()` (Z-066): po kroku nie ma grafu G, a użycie puli CuPy po kolejnych krokach jest stałe przy wyłączonym `gc`. Statystyki BatchNorm w G aktualizują się jak przed zmianą.
5. EMA (K-897): przez `ModelEMA` z F7.3. Po n krokach średnia jak w `AveragedModel`. Generator leniwy: średnia powstaje po pierwszym forwardzie, a nie jako pusta kopia. `generate(use_ema=True)` używa średniej, przywraca tryb i nie tworzy grafu. `to_img=True` daje wartości i typ z docstringu.
6. Kary drugiego rzędu (D-204, K-894): `GAN(gamma_gp > 0)` oraz `standard_penalty`, `r1_penalty` i `gradient_penalty` przy włączonych gradientach dają `NotImplementedError` z radą użycia `SpectralNorm` i odesłaniem do F8. Domyślne `gamma_gp` to 0,0.
   W `no_grad()` funkcje zwracają samą wartość kary do pomiaru: wzór dla liniowego D w 2D i dla obrazów (K-895), niezależna od skali AMP (K-255), dane wejściowe i ich `requires_grad` bez zmian.
7. Trening L3 (`slow`): mieszanina 8 gaussów na okręgu, małe MLP, D z `SpectralNorm`. Próg: co najmniej 7 z 8 modów ma ≥ 2% próbek, a ≥ 70% próbek leży w odległości 4σ od najbliższego środka. Sprawdź trzy ziarna.
Kontrola czułości: brak `no_grad`/`detach` w kroku D, zamienione etykiety, jedna aktualizacja skali, strata pomnożona przez S, EMA na wagach D, EMA z pustej kopii, stałe filtry w D, norma kary po całej partii zamiast po próbkach.
```

#### F7.13N — naprawa GAN (N)

**Agent · effort:** Codex · high

```text
Zadanie F7.13N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6.
Napraw: K-255, K-256, K-894–K-897 i pozostałe K z xfaili F7.13. Kontrakt: D-203, D-204 i prompt F7.13. Zakres zmian: lunarlearn/nn/gans/.
- K-256: zapamiętaj stratę przed `scale_loss` i odczytaj obie jednym odczytem hosta na końcu kroku. Kroki bez `item()` w środku pętli `d_steps`.
- K-894: kary potrzebują gradientu gradientu (K-014, D-008), a dziś ich `requires_grad` jest False, więc D ich nie widzi. `NotImplementedError` jak w `Contractive` (D-127). Kod wzoru zostaje dla wartości w `no_grad()` i dla F8.
  Jeśli liczenie gradientu wejścia wewnątrz `no_grad()` wymagałoby zmiany w `core/`, zatrzymaj się: wtedy funkcje zawsze dają `NotImplementedError`, a K-255 i K-895 przechodzą do F8.
- K-895: ε o kształcie (N, 1, …, 1) dla dowolnej liczby wymiarów.
- K-896: `BatchNorm2D()` po konwolucjach i `BatchNorm1D()` po Dense, `bias=False` przed normą.
- K-897: `ModelEMA` zamiast `copy.deepcopy` i pętli po `p.master.data`. Nazwy `use_ema`, `ema_decay` i `G_ema` zostają, `G_ema` jest None do pierwszego kroku.
- Zmiana domyślnego `gamma_gp` z 10,0 na 0,0 to zmiana API. Dziś przy stratach innych niż wasserstein ten argument był po cichu pomijany. Opisz ją w docstringu i w „Dzienniku decyzji” jako wykonanie D-204.
```

##### F7.13N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F7.13 (testy) i F7.13N (naprawa) na gałęzi rework: GAN. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F7.13:"` i `git log --oneline --grep="^F7.13N:"`.

Oprócz punktów szablonu sprawdź:
1. 20 kroków DCGAN na `make_shapes` 32×32 na GTX 1060 z AMP i bez: straty, skala, pamięć.
2. Modele z BatchNorm, SpectralNorm i Dropout w G i D: tryby `train` i `eval` w kroku i w `generate`.
3. Żadna droga nie daje cichej kary bez gradientu (własna pętla użytkownika z `gradient_penalty`).
4. Zapis i odczyt G, D, optymalizatorów i EMA: wznowiony przebieg jak ciągły.
```

#### F7.14 — detekcja: ramki, NMS, `YOLOLoss` i YOLOv3 (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.14 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-147, D-203 (pkt 7), K-891 i Z-191.
Zakres testów: tests/train/models/test_detection_utils.py, test_yolo.py, tests/nn/loss/test_yolo_loss.py. Zakres naprawy: lunarlearn/train/models/detection/utils.py (`yolo_decode`, `wh_iou`, `build_targets_per_scale`, `box_iou_xyxy`, `nms_xyxy`), yolo.py i `YOLOLoss` w lunarlearn/nn/loss/loss.py:468. Pomocniki Faster R-CNN zostają dla F7.15.

COMMIT 1 — testy.
1. `box_iou_xyxy` i `wh_iou`: obliczenia na ułamkach dla ramek całkowitych, ramki rozłączne, zawarte, stykające się i zdegenerowane. NaN → ValueError.
2. `nms_xyxy` wobec prostej pętli w Pythonie z definicji, 200 losowych zestawów z powtórzonymi wynikami. Przy remisie pierwsza zostaje ramka o większym indeksie, jak dziś. Próg dokładnie równy IoU nie usuwa ramki. Pusty zbiór, jedna ramka. Wynik na urządzeniu wejścia, te same indeksy na CPU i GPU.
3. `build_targets_per_scale` i `yolo_decode`: ręcznie policzone przypadki, `yolo_decode` odwraca cele, ramka na granicy komórki i obrazu, dwa obiekty w tej samej komórce i kotwicy, obraz bez obiektów. Te same wartości na CPU i GPU.
4. `YOLOLoss` (K-891): skalar, także bez obiektów. Składniki: IoU uśrednione po dodatnich kotwicach, obiektowość i klasy jako `torch.nn.functional.binary_cross_entropy_with_logits`. Gradient przy logitach ±200 skończony i niezerowy tam, gdzie predykcja jest zła. `check_grad`. Wagi `lambda_*`. Kilka skal naraz.
5. YOLOv3: wspólny zestaw z F7.5, liczba parametrów dla COCO (80 klas) 61 949 149 (wzorem albo `slow`), kształty trzech skal dla wejścia 416×416 ze wzoru i małego obrazu.
6. Trening (`slow`): mała sieć z tych bloków przeucza 16 obrazów z `make_shapes_detection`: średnie IoU trafionych ramek ≥ 0,7 po NMS.

COMMIT 2 — naprawa K-891: strata z logitów, średnia IoU, wynik skalarny i bez ręcznego `grad_fn`. Decyzje o kształcie wejścia i nazwy argumentów zostają.

COMMIT 3 — optymalizacja (Z-191, D-203 pkt 7). `nms_xyxy` i `build_targets_per_scale` czytają host kilka razy na ramkę. Jedno przeniesienie na początku, obliczenia w NumPy wektorowo po pozostałych ramkach, wynik z powrotem na urządzenie. Wynik bez zmian, także przy remisach.
Pomiar z sondy (float32, mediana, CPU / GTX 1060): NMS 200 ramek 7,6 / 219 ms → 4,5 / 5,0 ms, 2000 ramek 93 / 1706 → 56 / 55 ms, cele 8×12 ramek 7,1 / 188 → 5,8 / 17 ms.
Kontrola czułości: IoU bez części wspólnej ograniczonej do zera, `<` zamiast `≤` w NMS, odwrócona kolejność remisów, cele przesunięte o komórkę, BCE na prawdopodobieństwach, brak średniej IoU, brak wagi pustych komórek, klasy liczone na wszystkich kotwicach.
```

##### F7.14-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.14 na gałęzi rework: ramki, NMS, `YOLOLoss`, YOLOv3. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.14.
Zakres: commity z `git log --oneline --grep="^F7.14:"`.

Oprócz punktów szablonu sprawdź:
1. NMS i cele wobec wersji sprzed optymalizacji na 500 losowych zestawach, z remisami, w float32 i float64, na CPU i GTX 1060.
2. `YOLOLoss` wobec własnej implementacji w torch na losowych danych i z `autocast`.
3. Trening na innym ziarnie: obejrzyj kilka obrazów z ramkami (PNG poza repo).
4. Czy `YOLOLoss` działa z `Trainer` i `DataLoader` z listami ramek różnej długości, a jeśli nie, czy docstring to mówi.
```

#### F7.15 — Faster R-CNN (T)

**Agent · effort:** Codex · high

```text
Zadanie F7.15 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-015, D-203 (pkt 7), D-204, K-892 i K-893. Wymaga F7.14.
Zakres: lunarlearn/train/models/detection/faster_rcnn.py i jego pomocniki w utils.py (`_generate_anchors`, `_encode_boxes`, `_decode_boxes`, `_clip_boxes_to_image`, `_filter_small_boxes`, `_rcnn_inference`) → tests/train/models/test_faster_rcnn.py.
Zakres modelu (D-204): działająca inferencja i `RoIAlign` z gradientem. Trening całego modelu jest w F8: `targets=` daje `NotImplementedError` z tym wyjaśnieniem. `_match_proposals_targets` i `_rcnn_loss` nie są testowane.

1. Kotwice: wartości ręcznie dla małej siatki, liczba H·W·A, kolejność (H, W, A), środki i proporcje boków przy stałym polu.
2. `_encode_boxes` i `_decode_boxes` odwracają się, wzory z Ren i in. 2015. `_clip_boxes_to_image` i `_filter_small_boxes` ręcznie. Skrajne delty nie dają inf.
3. RPN (K-893): predykcja komórki (h, w) i kotwicy a trafia do właściwej kotwicy. Test: mapa zer z jedną wyróżnioną komórką i kanałem daje propozycję dokładnie w miejscu tej kotwicy, dla każdej pary (a, komórka) na małej siatce H ≠ W. Potem limit przed NMS i po NMS, mniej kotwic niż limit.
4. `RoIAlign` (He i in. 2017): interpolacja dwuliniowa z punktami próbkowania i średnią w kubełku. Wyrocznia: własna prosta implementacja z definicji w teście i `torch.nn.functional.grid_sample` dla jednego punktu w kubełku. Funkcja liniowa na mapie cech daje dokładne wartości.
   Gradient do cech przez `check_grad`, ramki ułamkowe, na brzegu i częściowo poza mapą, zero ramek w jednym obrazie partii.
5. `FasterRCNN` w `eval()`: konstrukcja z małym trzonem, wynik w formacie z docstringu (ramki, klasy, wyniki), z klasą tła pominiętą, progiem wyniku, NMS osobno dla klas i `max_detections`. Partia z obrazem bez detekcji. CPU i GPU te same wykrycia.
6. Wspólny zestaw z F7.5 dla głowic i `RegionProposalNetwork`.
Kontrola czułości: zamienione osie kotwic i siatki, proporcja odwrócona, delta szerokości bez logarytmu, przesunięcie o pół piksela w `RoIAlign`, najbliższy sąsiad, brak gradientu, tło uznane za klasę, NMS wspólny dla klas.
```

#### F7.15N — naprawa Faster R-CNN (N)

**Agent · effort:** Codex · high

```text
Zadanie F7.15N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6.
Napraw: K-892, K-893 i pozostałe K z xfaili F7.15. Kontrakt: D-203, D-204 i prompt F7.15. Zakres zmian: lunarlearn/train/models/detection/faster_rcnn.py i pomocniki Faster R-CNN w utils.py.
- K-892: pomocniki to funkcje modułu, więc bez pozostawionego `self`, a `FasterRCNN` i RPN je importują i podają wszystkie argumenty `_generate_anchors`.
- K-893: (N, 4A, H, W) → (N, A, 4, H, W) → (N, H, W, A, 4) → (N, H·W·A, 4), a obiektowość (N, A, H, W) → (N, H, W, A) → (N, H·W·A), zgodnie z kolejnością kotwic. Komentarze z kształtami.
- `RoIAlign` z operacji `Tensor` (indeksowanie i wagi dwuliniowe), wektorowo po wszystkich ramkach partii, bez pętli po ramkach i kubełkach. Uważaj na pamięć: 1000 ramek × 7×7 × 256 kanałów w float32 to 50 MB na punkt próbkowania. Licz blokami, jeśli trzeba.
- `targets=` → `NotImplementedError` (F8). Placeholder straty RPN usuń, a kod `_match_proposals_targets` i `_rcnn_loss` zostaw dla F8 (bez `self`), z komentarzem, że nie jest zweryfikowany.
- NMS i wybór najlepszych ramek na hoście, jak w F7.14.
Zmierz inferencję z 300 propozycjami na CPU i GTX 1060 przed i po optymalizacji `RoIAlign`.
```

##### F7.15N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F7.15 (testy) i F7.15N (naprawa) na gałęzi rework: Faster R-CNN. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F7.15:"` i `git log --oneline --grep="^F7.15N:"`.

Oprócz punktów szablonu sprawdź:
1. `RoIAlign` na 200 losowych mapach i ramkach wobec własnej pętli, wynik i gradient, float32 na GTX 1060.
2. Ustaw wagi RPN i głowicy ręcznie tak, żeby model wskazał znany prostokąt na obrazie, i sprawdź ramkę wyjściową w pikselach.
3. Pamięć i czas dla obrazu 512×512 i 1000 propozycji.
4. Czy docstringi jasno mówią, czego model jeszcze nie robi (trening, F8).
```

#### F7.16 — finetuning: LoRA, BitFit, adaptery, prompty (T)

**Agent · effort:** Codex · high

```text
Zadanie F7.16 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-081, D-126, D-203 (pkt 4 i 5), D-204, K-898–K-900 i Z-184.
Zakres: lunarlearn/train/finetuning/ → tests/train/finetuning/. `Head` i `add_head` (puste) usuwa F7.16N, więc ich nie testuj.

1. Wspólne dla `apply_lora`, `apply_bitfit`, `add_adapter` i `add_prompt`:
   - model leniwy przed pierwszym forwardem → `RuntimeError` z radą, żeby wykonać jeden forward (K-899). Dziś nic nie jest zamrożone i wszystkie parametry się uczą;
   - zamrażanie przez `frozen` (D-126), a nie `requires_grad=False`. Po 5 krokach Adama z `weight_decay` przez `Trainer` zamrożone wagi są bitowo te same, a uczą się tylko te z listy metody. Zmień zapisane kopie wag, a nie widoki tej samej pamięci;
   - wynik modelu w `eval()` tuż po zastosowaniu metody bitowo jak przed nią (LoRA, BitFit, adapter);
   - `named_parameters`, `parameters(with_layer=True)`, `state_dict` i odczyt do nowego modelu po tej samej metodzie: ten sam wynik. Drugie zastosowanie metody na tym samym modelu → ValueError;
   - `target_modules` bez trafień → ValueError z listą nazw. Modele: MLP, mały GPT-2, BERT i ViT.
2. LoRA (Hu i in. 2021): W + (α/r)·B·A, B = 0 i A losowe na starcie, wobec tego samego w torch: wynik, gradienty A i B, 5 kroków SGD. Oba układy wag `Dense` i wspólna waga embeddingu.
   K-900: dropout LoRA działa na wejście gałęzi, tylko w treningu. Dziś działa też w `eval()` (błąd po odczycie 0,44 zamiast 0). Rank ≤ 0 albo większy niż mniejszy wymiar → ValueError. Scalenie wag, jeśli API je ma.
3. BitFit: uczą się tylko biasy, także w normach, jeśli nazywają się `b`. Model bez biasów → ValueError.
4. Adapter (Houlsby i in. 2019, K-898): wokół attention zwracającej krotkę i `FeedForward`, projekcja w górę zerowa na starcie, argumenty (maska, cache) przechodzą do warstwy.
5. Prompt (K-898): m uczonych wektorów przed embeddingami każdego wiersza partii, wynik (N, m + T, V) albo z odciętym prefiksem według docstringu, maska paddingu i maska przyczynowa z prefiksem, pozycje. Ustal zachowanie z docstringu i publikacji (Lester i in. 2021) i zapisz je w STATUS.md.
6. Trening L3 (`slow`): mały model wytrenowany na zadaniu A, potem LoRA na zadaniu B: dokładność na B ≥ 0,95 poziomu pełnego finetuningu przy ≤ 15% uczonych parametrów, a wagi bazowe bez zmian.
Kontrola czułości: B losowe na starcie, brak α/r, dropout w `eval()`, zamrożenie przez `requires_grad`, pominięte zamrożenie norm, LoRA na leniwym modelu po cichu, prefiks w jednym wierszu partii, adapter bez skrótu.
```

#### F7.16N — naprawa finetuningu i pomiar D-126 (N)

**Agent · effort:** Codex · high

```text
Zadanie F7.16N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6.
Napraw: K-898–K-900 i pozostałe K z xfaili F7.16. Kontrakt: D-203, D-204 i prompt F7.16. Zakres zmian: lunarlearn/train/finetuning/.
- Jeden pomocnik sprawdza, że model ma już wagi, i zamraża przez `Module.freeze()`. Wymiana warstw przez istniejące `get_submodule` i `setattr`.
- K-900: warstwa zna tryb (`training`), a `ops.dropout` dostaje go jawnie. `named_parameters` i `parameters` mają podpis jak w `Module`. Układ mnożenia według układu wagi warstwy (`transpose_weight`).
- K-898: adapter rozpakowuje krotkę attention i zwraca ją w tym samym kształcie, `up` ma wagi i bias równe zero. `add_prompt` iteruje po `named_parameters()` jako parach, a prefiks jest powielany na partię.
- Usuń `Head` i `add_head` razem z `head.py` i eksportem (D-204). To puste klasy bez działania, więc nikt nie mógł ich używać.
- Parametry nie mogą losować inaczej na CPU i GPU niż reszta biblioteki: użyj inicjalizatorów z `nn/initializations`.
Pomiar D-126 (Z-184), bez zmiany kodu: krok treningu z zamrożonym trzonem i LoRA dla małego GPT-2 i ResNet-18 (głowica uczona) przez `scripts/benchmark.py --profile` na CPU i GTX 1060. Podaj udział backwardu przypadający na zamrożone wagi: czas kroku dziś wobec kroku na kopii,
w której zamrożone wagi mają `requires_grad=False`. Tabelę i rekomendację dla F8 zapisz w STATUS.md.
```

##### F7.16N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F7.16 (testy) i F7.16N (naprawa) na gałęzi rework: finetuning. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F7.16:"` i `git log --oneline --grep="^F7.16N:"`.

Oprócz punktów szablonu sprawdź:
1. Każda metoda na GPT-2, LLaMA (GQA, osobna projekcja), BERT, ViT i ResNet: lista uczonych parametrów wypisana i zgodna z publikacją.
2. AMP, `checkpoint`, akumulacja, `ModelEMA` i `ModelCheckpoint` z modelem po LoRA.
3. `FreezeManager` razem z metodami finetuningu: odmrożenie nie uszkadza stanu optymalizatora.
4. Powtórz pomiar D-126 na jednym modelu i oceń rekomendację.
```

#### F7.17 — CLIP, DINO, ConvLSTM i skrypty `examples/` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.17 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-011, D-203, K-026, K-904 i K-905. Wymaga F7.8.
Zakres testów: tests/train/models/test_hybrid.py, test_dino.py, tests/examples (jeśli jest). Zakres naprawy: lunarlearn/train/models/hybrid/, lunarlearn/train/models/vision/dino.py, examples/train_clip.py, train_dino.py, train_yolo.py.

COMMIT 1 — testy.
1. CLIP (Radford i in. 2021): wspólny zestaw z F7.5, embeddingi o normie 1, logity obu kierunków transponowane względem siebie, uczona skala w postaci logarytmu z ograniczeniem do 100. `CLIPLoss` (K-904) wobec torch: średnia dwóch `cross_entropy`, wartość i gradient. Partia 1 i trening na 8 parach: dopasowanie 100%.
2. DINO (Caron i in. 2021, K-905): `img_size` i `patch_size` w konstruktorze, wynik backbone jako tensor, nauczyciel na starcie równy uczniowi i zamrożony (`frozen`), także głowica. Model leniwy: nauczyciel powstaje po pierwszym forwardzie, a `update_teacher` przed nim daje `RuntimeError` (D-203 pkt 4).
   `update_teacher`: m·θ_t + (1 − m)·θ_s dla trzonu i głowicy, wobec `ModelEMA`. Osobne temperatury ucznia (0,1) i nauczyciela (0,04), centrowanie z własnym momentem, gradient tylko do ucznia. Strata na dwóch widokach i multi-crop wobec własnego wzoru w torch.
   Głowica: MLP, normalizacja l2, potem ostatnia warstwa z `weight_norm`, jak w publikacji. Dziś jest `LayerNorm` i normalizacja po ostatniej warstwie.
3. `ConvLSTMClassifier`: wspólny zestaw, `return_sequences=True` zwraca logity każdego kroku (N, T, K) (dziś mimo tego argumentu tylko ostatni krok), lista jąder o złej długości → ValueError. Krótki trening na `make_bouncing_shapes` albo prostszych sekwencjach (`slow`).
4. K-026: każdy skrypt `examples/train_*.py` działa z `--epochs 1` na małych danych syntetycznych bez sieci, w teście `slow` przez podproces.

COMMIT 2 — naprawa. `CLIPLoss`: konstruktor `BaseLoss` nie ma `trainable`, jak K-231. Skrypty przepisz na publiczne API (`Trainer` albo krótka pętla), styl `examples/01_mlp_mnist.py`, z argumentami `--device`, `--epochs` i danymi z `data/synthetic`.
Kontrola czułości: jeden kierunek w `CLIPLoss`, brak normalizacji, nauczyciel z innymi wagami, gradient do nauczyciela, zamienione temperatury, brak centrowania, widok porównany sam ze sobą, ostatni krok zamiast sekwencji.
```

##### F7.17-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.17 na gałęzi rework: CLIP, DINO, ConvLSTM i skrypty. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.17.
Zakres: commity z `git log --oneline --grep="^F7.17:"`.

Oprócz punktów szablonu sprawdź:
1. DINO przez 200 kroków na `make_shapes`: entropia wyjść nauczyciela nie spada do zera i nie rośnie do log K (brak zapadnięcia).
2. Uruchom trzy skrypty na CPU i GTX 1060.
3. Zapis i odczyt modelu DINO w połowie treningu: nauczyciel i środek wracają.
```

#### F7.18 — punkt kontrolny F7 (R)

**Agent · effort:** Claude Code · xhigh, pod RTX 4090

```text
Punkt kontrolny po fazie F7 (zadanie F7.18). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów. Pod RTX 4090 tworzy i zatrzymuje właściciel (AGENTS.md §4.1, D-090).

Dodatkowo:
- sprawdź kryterium fazy F7 (§4) i D-203: każda publiczna klasa i funkcja z `lunarlearn.train.models`, `lunarlearn.train.finetuning` i `lunarlearn.nn.gans` uruchomiona na CPU i GPU własnym skryptem poza repo, wynik jako tabela (konstrukcja, forward, gradienty, krok, zapis i odczyt, liczba parametrów). Protokół sondy opisuje „Punkt kontrolny F6” w STATUS.md;
- sprawdź, czy K-026, K-035, K-233, K-255, K-256, K-269, K-304, K-417, K-470, K-490–K-494, K-502–K-504, K-525, K-527, K-528, K-546, K-648, K-694–K-696, K-887–K-910 i nowe K z F7 są zamknięte albo mają zadanie w F8, a D-103, D-106, D-107, D-152, część F7 z D-176, D-203 i D-204 wdrożone i opisane;
- na podzie: pełne `pytest -m gpu`, M2 i M3 oraz modele L3 (ResNet-18, mały GPT-2, U-Net, DDPM 2D, GAN, LoRA) na innym ziarnie niż w testach;
- oceń, czy kontrakt D-203 i krótki punkt kontrolny F7.10 ograniczyły liczbę zadań „a”, i które opcjonalne przeglądy C pominięto;
- sprawdź czasy z `python scripts/check.py full --sequential` (zestaw „CPU”: limit 2 min, D-175) i zwykłego `pytest`;
- rozstrzygnij na podstawie pomiarów z F7.10 i F7.16N: D-126, Z-170, Z-176, zakres [PLAN] kerneli CUDA (Z-184);
- rozpisz F8 (nowe funkcje) na podstawie szkicu z §4 i backlogu z STATUS.md §7: tabela i sekcja „Faza F8” w §6 z promptami T, N, F i `<ID>-C`, zadania [PLAN] jako P + E, na końcu punkt kontrolny F8. Zaproponuj podział, jeśli faza wychodzi większa niż ok. 20 zadań.
  Pierwsze małe zadania to T+N dla rdzenia (K-764, K-852) i dwukierunkowe RNN. Pochodne 2. rzędu ([PLAN]) idą przed odmrożeniem regularyzatorów, karami GAN (K-894) i treningiem Faster R-CNN tylko wtedy, gdy one ich potrzebują (Faster R-CNN nie potrzebuje);
- ustal z właścicielem, które przebiegi F8 wymagają poda z RTX 4090, i dopisz to do linii „Agent · effort”;
- zaproponuj następny merge `rework` → `main` po F7. Sam go nie wykonuj;
- przypomnij właścicielowi o zadaniach W, które dalej czekają (W1–W7), i o sesjach strony, od których zależą.
Commit po akceptacji: "plan: checkpoint F7".
```

### Dalej

Prompty dla fazy F8 dopisze punkt kontrolny F7.18 (wpis wyżej). Jeśli doszedłeś tutaj, a sekcji „Faza F8”
nie ma — F7.18 nie został wykonany albo nie dokończył zadania.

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
| 2026-12-14 | Punkt kontrolny F2 (F2.9): M1 potwierdzony. Szkic F3 (gr. 0–11) zastąpiony zadaniami F3.1–F3.27 z promptami T, N i C. M2 i M3 w pierwszej połowie fazy, dodatkowy krótki punkt kontrolny F3.14 po M3. K-398 do F4, K-417 do F7, W3 po F3.22. Szablon C pozwala dopisywać testy (D-076). | Akceptacja właściciela. Sonda F2.9 znalazła 64 nowe K (K-354–K-417), z których K-354 blokował M2 na GPU. Każdy z sześciu przeglądów C w F2 kończył się dodatkowym zadaniem, w dużej części po to, żeby dopisać testy. |
| 2026-12-14 | Zamknięta historia F2 przeniesiona bez zmian do `docs/archive/F2.md` (Z-063): weryfikacje, 82 naprawione K, rozpatrzone Z i prompty. Prompty F3.7 dostały regułę „same” dla konwolucji transponowanych (D-079, K-418). | Decyzja właściciela po F2.9. Agent czyta STATUS.md na starcie każdego zadania. |
| 2026-12-14 | K-420 w F3.2 i F3.2N (zakres rozszerzony o `checkpoint` w `core/tensor/utils.py`), K-419 w F3.9 i F3.9N (Z-065). K-421: `GAN.step` w F7, decyzja o cyklu w `ops.py` w F3.14 (Z-066). | Polecenie właściciela po F3.1N. Próby poza repo znalazły trzy starsze problemy: ustawienia backendu nieodtwarzane w `checkpoint`, zły gradient pierwszego kroku z leniwymi wagami na CPU i graf bez `backward` czekający na `gc`. |
| 2026-12-14 | K-422 i K-424 w F3.2 i F3.2N, których zakres obejmuje teraz też obsługę ziarna w `core/backend/backend.py` (Z-067). Nowa para F3.2a (T) i F3.2aN (N) po F3.2 dla K-423 i K-425 (Z-068). K-426 w szkicu F5 (Z-069). | Polecenie właściciela po F3.1N-C. Przegląd znalazł cztery błędy `checkpoint` i regresję w `LogisticRegression`. F3.2a idzie od razu po F3.2, a nie dopiero przed F3.9, bo dotyczy tego samego kodu. Osobne zadanie, bo F3.2 ma już dziewięć K. |
| 2026-12-14 | F3.2 i F3.2N: effort high → xhigh. Przegląd C bez zmian. | Polecenie właściciela. Po Z-065 i Z-067 trzy z dziewięciu K dotyczą `checkpoint` i stanu backendu, a dla rdzenia autogradu i backendu §2 zaleca xhigh. |
| 2026-12-14 | K-427 w F3.2N i F3.2N-C, zakres F3.2N rozszerzony o `_operand_dtype` w `core/tensor/utils.py` (Z-070). | Polecenie właściciela po F3.2. Literał `1j` przy rzeczywistym tensorze zgłasza `TypeError` już w przód, więc przykład z D-060 nie dochodzi do `backward`. Test już istnieje, więc osobne zadanie T nie jest potrzebne. |
| 2026-12-14 | K-428–K-431 w F3.2a, F3.2aN i F3.2aN-C (Z-071). Zakres F3.2aN obejmuje teraz też `_extreme_reduction` w `ops.py`. | Polecenie właściciela po F3.2N-C. K-429 to regresja po naprawie K-350, a pozostałe problemy dotyczą plików, które F3.2aN i tak zmienia. K-431 wystarczy opisać w docstringu, bo błąd i tak dociera do użytkownika. |
| 2026-12-14 | Siedem brakujących testów w prompcie F3.2aN-C (Z-072). | Polecenie właściciela po F3.2aN. Zadanie N nie zmienia testów, a przegląd może je dopisać (D-076), więc osobne zadanie T nie jest potrzebne. |
| 2026-12-15 | K-432 (walidacja argumentów przestrzennych) w F3.7, F3.7N i F3.7N-C (Z-073). | Decyzja właściciela po F3.3. `Conv2DTranspose` przyjmuje te same niepoprawne kroki i jądra co `Conv2D`, a F3.3N naprawia tylko `conv_nd.py`. |
| 2026-12-15 | K-433 (`bool` w `filters` i `groups`) w F3.7, F3.7N i F3.7N-C (Z-074). Zakres F3.7N obejmuje też kontrolę `filters` w `conv_nd.py` i `_normalize_groups` w `core/tensor/utils.py`. | Decyzja właściciela po F3.3N-C. Ta sama walidacja co K-432, a `_normalize_groups` jest wspólny dla warstw i operacji kolumnowych. |
| 2026-12-15 | K-435 (walidacja argumentów poolingu) w F3.7, F3.7N i F3.7N-C, K-436 (docstringi poolingu) w F3.7N i F3.7N-C (Z-075). Zakres F3.7N obejmuje też trzy pliki poolingu. | Decyzja właściciela po F3.4-C. Ta sama walidacja przez `_to_tuple` co K-432 i K-433, a poprawka docstringów jest mała i dotyczy tych samych plików. |
| 2026-12-15 | K-438–K-441 (BatchNorm: stan backendu z konstrukcji, pusta partia, liczba wymiarów, docstringi) w F3.8, F3.8N i F3.8N-C. Zakres F3.8N obejmuje też pliki BatchNorm. W prompcie F3.6 wybór urządzenia przed budową modelu (Z-076). | Decyzja właściciela po F3.5N-C. Cztery normalizacje z F3.8 mają ten sam wzorzec `epsilon`, a F3.6 trenuje BatchNorm2D na GPU. `frozen` zostaje jak w PyTorchu (D-081). |
| 2026-12-15 | K-442 (MD5 w `load_cifar10` i `load_cifar100`) w szkicu F6 (Z-077). | Decyzja właściciela po F3.6. Błąd nie blokuje F3, bo poprawne archiwum przechodzi kontrolę, a F6 i tak testuje cache i sumy kontrolne zbiorów. |
| 2026-12-15 | K-443 (nieaktualne `output_shape` w `DepthwiseSeparableConv2DTranspose`) w F3.7, F3.7N i F3.7N-C (Z-078). | Decyzja właściciela po F3.7. Plik warstwy separowalnej jest już w zakresie F3.7N, a testy F3.7 sprawdzają `output_shape` za blokadami K-203 i K-060. |
| 2026-12-15 | K-444 (warstwa separowalna bez `output_shape` po samym `initialize` i z walidacją dopiero w forwardzie) i K-445 (komunikaty poolingu z wartością w krotce) w F3.9, F3.9N i F3.9N-C (Z-079). Zakres F3.9N obejmuje też `depthwise_separable_conv2d_transpose.py`, `maxpool2d.py` i `averagepool2d.py`. | Decyzja właściciela po F3.7N-C. Oba problemy są drobne i dotyczą tego samego wzorca co K-355 w F3.9: kształt i walidacja warstw pomocniczych. |
| 2026-12-15 | K-449 (hooki aktywacji wejścia gubione przez rzutowanie normalizacji w `autocast`) w F3.9, F3.9N i F3.9N-C (Z-082). Zakres F3.9N obejmuje też pięć plików normalizacji. | Decyzja właściciela po F3.8a-C. Poprawka to jedna linia w każdej klasie, a F3.9N i tak rozszerza zakres o drobne poprawki spoza warstw pomocniczych (Z-079). |
| 2026-12-15 | K-453 (hook paddingu `Embedding` na parametrze zeruje udział wspólnej projekcji) i K-454 (brak walidacji argumentów `Embedding`) w F3.11, F3.11N i F3.11N-C (Z-083). Zakres F3.11N obejmuje też `nn/layers/embedding.py`. | Decyzja właściciela po F3.9N-C. F3.11 pkt 8 wymaga sumy udziałów wspólnej wagi jak w torch, czego obecny hook nie pozwala spełnić przy `padding_idx`. |
| 2026-12-15 | Nowe zadanie F3.14a (T+N, bez przeglądu C) dla K-455, K-456 i K-457 (Z-084), po punkcie kontrolnym F3.14. | Decyzja właściciela po F3.9N-C. Trzy drobne problemy warstw pomocniczych, bez wpływu na M3. F3.14 jako R nie zmienia kodu. |
| 2026-12-15 | K-466 (pozycje w uwadze krzyżowej przy dekodowaniu) w F3.11, F3.11N i F3.11N-C (Z-085, D-085). Zakres F3.11N obejmuje też `nn/transformer/multihead_attention.py`. | Decyzja właściciela po F3.10N-C (Q-21, wariant zalecany). Bez zmiany w MHA zgodności token po tokenie z F3.11 pkt 3 nie da się uzyskać dla rotary, alibi i relative. |
| 2026-12-15 | K-465 (`LinearAttention` w `autocast`), K-467 (maska `LinearAttention`) i K-468 (przycinanie odległości `rel_bias`, `max_len` w MHA) w F3.14a (Z-086, D-086). Zakres F3.14a obejmuje też `linear_attention.py`, `scaled_dot_product_attention.py`, `multihead_attention.py` i trzy pliki testów uwagi. Nowy zalecany przegląd F3.14a-C. | Decyzja właściciela po F3.10N-C (Q-22, wariant zalecany). Problemy nie blokują F3.11–F3.13, bo `Transformer` i bloki domyślnie używają `ScaledDotProductAttention` bez trybu relative. Zadanie zmienia numerykę uwagi w `autocast`, semantykę `rel_bias` i API MHA, więc wyjątek „bez przeglądu C” z Z-084 przestał obowiązywać. |
| 2026-12-16 | Zdalne GPU (D-087): `scripts/remote_gpu.py`, `docs/REMOTE_GPU.md`, AGENTS.md §4.1. F3.13 i F3.14 mają dopisek „pod RTX 4090”. Pełne treningi M3 i powtórka M2 idą na pod, a GTX 1060 daje pomiar porównawczy. F3.14 ocenia podział i wskazuje kolejne zadania dla poda. Notka o podzie w §2. | Polecenie właściciela przed F3.13. GTX 1060 nie ma Tensor Cores, więc AMP nic na niej nie przyspiesza (F3.6), a pełny trening M3 trwa na niej ok. 25 minut na wariant. |
| 2026-12-16 | Agent włącza i wyłącza pod przez MCP RunPod (D-088, zmienia D-087). Skrypt ma komendy `pod --id/--address` i `check --wait`. AGENTS.md §4.1 dostał procedurę włączania i wyłączania oraz granice MCP, a `docs/REMOTE_GPU.md` nowe prompty konfiguracji. W F3.13 i F3.14 właściciel nie uruchamia już poda, a F3.14 ocenia, czy agenci go wyłączali. | Polecenie właściciela. Pod po każdym wznowieniu ma nowy adres, a ręczne włączanie i wyłączanie wymagało obecności właściciela przy każdym zadaniu. |
| 2026-12-17 | Pod tworzy i zatrzymuje właściciel (D-090, zmienia D-088 i D-089). Przed F3.13, F3.14 i każdym zadaniem z dopiskiem „pod RTX 4090” powstaje nowy pod na Network Volume `77rwos9kxi` (EU-RO-1) ze środowiskiem. Agent tylko odczytuje stan i adres przez MCP, a poda nie włącza ani nie zatrzymuje. Notka w §2 i linie „Agent · effort” F3.13 i F3.14. | Decyzja właściciela po ponownej weryfikacji poda (Z-092). Zatrzymanego poda nie da się ponownie uruchomić, także z Network Volume, bo karty hosta szybko zajmuje ktoś inny. |
| 2026-12-17 | Punkt kontrolny F3.14 (M3): M2 i M3 potwierdzone z zapisanych pomiarów RTX 4090. Nowe zadania F3.14b (T+N, reguła wsteczna dostaje gradient jako argument, K-421, D-091) z przeglądem F3.14b-C i F3.14c (S, K-472). F3.14a dostał kontrakt `Reshape` (D-092). Wstęp „Faza F3”, F3.15, F3.19, F3.26N i szkic F7 uwzględniają K-421. F3.27 i W3 mają dopisek „pod RTX 4090”, W3 status M3 według D-093. Szkic F4: K-471 i pomiar AMP (Z-087, Z-095), szkic F7: K-470. AGENTS.md §4.1: lokalnie `pytest -m "gpu and not slow"`, pełne `-m gpu` na podzie (D-094). | Pomiar F3.14: forward poza `no_grad()` trzymał 0,5–1,3 GiB na partię do `gc`, a pełne `pytest -m gpu` trwało 685 s na GTX 1060 i 107 s na RTX 4090. Właściciel przyjął wszystkie rekomendacje. |
| 2026-12-18 | Przegląd F3.14a-C: nowe zadanie F3.14d (T+N, K-473 i K-474, D-095) po F3.14c w tabeli F3 i §6, bez przeglądu C. Na polecenie właściciela F3.14d obejmuje też przekazanie `max_len` z `Transformer` przez `EncoderBlock` i `DecoderBlock` do MHA. | Właściciel przyjął Z-096. Naprawa K-455 pomija rozgrzewkę bloku, w którym leniwe wagi ma tylko MHA, więc pierwszy krok z dropoutem daje zły gradient. |
| 2026-12-18 | Przegląd F3.15N-C: nowe zadanie F3.15a (T+N, K-477–K-479, D-098) po F3.15N-C, a przed F3.16 w tabeli F3 i §6 (kolejność numeracji), z przeglądem F3.15a-C. | Właściciel przyjął Z-097 z rekomendacją: zmiana partii przy zapisanym stanie daje błąd zamiast cichego zerowania. Stan stateful trafiał do `state_dict`, a graf sekwencji trzymał kopię wag w każdym kroku. |
| 2026-12-18 | Przegląd F3.15a-C: K-480 (para (h, c) w `initial_state` LSTM, D-099) dopisane do F3.26 (pkt 8), F3.26N i F3.26N-C, a zakres F3.26N rozszerzony o `nn/layers/recurrent_base.py`. | Właściciel przyjął Z-098 z rekomendacją. W F3 nie ma już innego zadania z warstwami rekurencyjnymi, a poprawka jest mała i nie blokuje F3.16. |
| 2026-12-19 | Przegląd F3.16-C: K-482 (walidacja argumentów konstruktorów strat, D-100) dopisane do F3.25 (pkt 8), F3.25N i F3.25N-C, a zakres F3.25N rozszerzony o konstruktory i docstringi w `nn/loss/loss.py`. | Właściciel przyjął Z-099. `nn/loss/loss.py` nie należy do żadnego innego zadania F3, a poprawka jest mała i nie blokuje F3.17. |
| 2026-12-19 | Przegląd F3.17N-C: nowe zadanie F3.17a (T+N, K-484–K-489, D-101) po F3.17N-C, a przed F3.18 w tabeli F3 i §6 (kolejność numeracji), z przeglądem F3.17a-C. Zależność F3.17 → F3.17a. | Właściciel przyjął Q-23 z rekomendacją i Z-100. PreAct i Wide odbiegały od publikacji, biasy przed normą i domyślna szerokość ResNeXt psuły liczbę parametrów względem torchvision, a F7 testuje liczbę parametrów i wczytanie wag. |
| 2026-12-19 | Przegląd F3.17a-C: zadanie N dla `train/models/vision/resnet.py` (K-233, K-490–K-493) i K-494 (walidacja ResBlocków) w szkicu F7, przed testem L1 ResNetu. | Właściciel przyjął Z-101. Pięć błędów jednego pliku, trzy blokują konstruktor po kolei, a K-493 po D-101 buduje po cichu zły ResNeXt-50. K-494 dotyczy tych samych bloków i jest drobne. |
| 2026-12-19 | F3.18: K-495–K-497 (opcje gałęzi Inception, projekcja skrótu, rejestracja harmonogramów głowic w `Trainer`) wprost w tabeli F3, F3.18N i F3.18N-C (pkt 5). Zakres F3.18N obejmuje rejestrację harmonogramów w `train/trainer.py` bez zmian w `train/scheduler_manager/`. | Właściciel przyjął Z-102. Markery F3.18 wskazują tylko K-402 i K-403, a zasłonięte błędy blokują zaświecenie xfaili (AGENTS.md §5 pkt 9). |
| 2026-12-19 | Przegląd F3.18N-C: nowe zadanie F3.18a (T+N, K-498–K-501, D-102) po F3.18N-C, a przed F3.19 w tabeli F3 i §6 (kolejność numeracji), z przeglądem F3.18a-C. Zależność F3.18 → F3.18a, W3 wymaga też F3.18a. | Właściciel przyjął Q-24 z rekomendacją i Z-103. Inception-ResNet bez liniowej 1×1 ma nieujemne residuum, a blok trafia do danych strony w W3 (`residual-inception.gradient-norms`). Biasy przed normą psują liczbę parametrów GoogLeNet w F7. |
| 2026-12-19 | Przegląd F3.18a-C: zadanie N dla `train/models/vision/googlenet.py` (K-502, K-503) i K-504 (docstring V2) w szkicu F7, przed testem L1 GoogLeNet. Model według torchvision (D-103), z `kernel_5x5` w `InceptionV1Block` i `ceil_mode` w `MaxPool2D` i `AveragePool2D`. | Właściciel przyjął Z-104 i wybrał wariant torchvision, żeby dało się wczytać wagi. Model ma 381 248 parametrów więcej niż torchvision: 320 biasów łodygi przed BN i gałąź 5×5, którą torchvision buduje jako 3×3. Bez `ceil_mode` okna poolingu zaczynają się od −1 zamiast od 0. |
| 2026-12-19 | Przegląd F3.19N-C: nowe zadanie F3.19a (T+N, K-522–K-524, K-526, D-105) po F3.19N-C, a przed F3.20 w tabeli F3 i §6, z przeglądem F3.19a-C. Zależność F3.19 → F3.19a. Zadanie N dla `train/models/vision/swin.py` (K-035, K-525, K-527, D-106) w szkicu F7 w miejscu zdania o K-035 i K-416. | Właściciel przyjął Z-106, Z-107 oraz Q-25 i Q-26 z rekomendacjami. Swin przesuwał okna przy siatce równej oknu (etap 4 Swin-T przy 224), a ViT po cichu obcinał tabelę pozycji dla innego rozmiaru obrazu. Liczba parametrów Swin w F7 wymaga biasu łatek. |
| 2026-12-19 | Przegląd F3.19a-C: K-528 (błąd siatki Swin bez rozmiaru obrazu) w zadaniu N dla Swin w szkicu F7, z zakresem rozszerzonym o `nn/transformer/swin_transformer.py` (D-107). | Właściciel przyjął Z-108 z rekomendacją. Błąd z `SwinBlock` podaje siatkę etapu, której użytkownik nie zna, a Swin-T przy 192×192 zgłasza siatkę 48×48 zamiast wymaganej wielokrotności 224. |
| 2026-12-19 | Przegląd F3.21N-C: nowe zadanie F3.21a (T+N, K-538–K-540, D-110) po F3.21N-C, a przed F3.22 w tabeli F3 i §6, z przeglądem F3.21a-C. Zależność F3.21 → F3.21a → F3.22. Prompt F3.22 dostał D-110 dla Muon na wagach splotu, a F3.22N-C pkt 3 kształt wag `ConvND`. | Właściciel przyjął Q-29 (a) i Z-112. GC i norm loss w Ranger21 liczą jednostkę z kształtu, a wagi splotu (G, Cout_g, Cin_g, *k) i `Dense` transponowany tego nie spełniają. Ten sam pomocnik potrzebny Muonowi w F3.22. Zadanie obejmuje też K-538 (Z-111) i docstringi (K-540). |
| 2026-12-19 | Przegląd F3.21a-C: K-541 (biasy i skale normalizacji jako wektory, D-111) dołączone do F3.22 w tabeli F3, F3.22, F3.22N i F3.22N-C (pkt 5). Zakres F3.22 i F3.22N rozszerzony o ranger21.py, base_optimizer.py i oznaczenia biasów i skal w warstwach. Muon widzi jako macierz jednostka × reszta także oznaczone wagi 2D. F3.26 pkt 1 i F3.26N oznaczają g z `WeightNorm` jako wektor. | Właściciel przyjął Q-30 (a) z rekomendacją oraz Z-113 i Z-114, małe zadanie dołączone do F3.22. GC Ranger21 zeruje gradient biasu splotu (F, 1) i centruje biasy `Dense` oraz skale normalizacji, a Muon potraktowałby bias (1, out) jak macierz. Obie klasy korzystają z tego samego pomocnika. |
| 2026-12-19 | F3.22: krok wektorowy Muona (D-112) i K-542 (zerowy gradient macierzy w AdaFactor) wprost w tabeli F3 i prompcie F3.22N. Prompt F3.22N opisuje ścieżkę wektorową i docstring `Muon`. | Właściciel przyjął Q-31 z rekomendacją i Z-115. `torch.optim.Muon` przyjmuje tylko macierze, a testy F3.22 sprawdzały wektory roboczo pędem SGD z Nesterovem. K-542 i tak należał do F3.22N przez xfail. |
| 2026-12-20 | Przegląd F3.22N-C: nowe zadanie F3.22a (T+N, K-543, K-544, D-114, D-115) po F3.22N-C, a przed F3.23 w tabeli F3 i §6, z przeglądem F3.22a-C. Zależność F3.22 → F3.22a. | Właściciel przyjął Q-32 (a) z rekomendacją oraz Z-116 i Z-117. `LayerNorm` z osią bez ostatniej ma parametry z osiami długości 1, więc GC Ranger21 zeruje ich gradient (ConvNeXt), a Muon traktuje je jak macierz. Shampoo liczy osie długości 1 do rzędu tensora, więc biasy i skale dostają inny kierunek niż wektor. AdaFactor rozpoznawał domyślne `beta2` porównaniem z 0.999. |
| 2026-12-20 | Przegląd F3.22a-C: zadanie T+N dla ConvNeXt z K-546 (Z-118) w szkicu F7, przed testem L1. | Właściciel przyjął Z-118. LayerScale `gamma` (1, C, 1, 1) w `ConvNeXtBlock` nie ma oznaczenia wektora, więc GC Ranger21 odejmuje średnią gradientu po kanałach, a Muon normalizuje krok jak dla macierzy (1, C). Ten sam objaw co K-541 i K-543, ale w pliku zoo, który dostanie testy dopiero w F7. |
| 2026-12-20 | Przegląd F3.23N-C: K-549–K-555 dołączone do F3.24 w tabeli F3, F3.24 (pkt 8 i kontrola czułości), F3.24N (zakres rozszerzony o `nn/optim/schedulers/`) i F3.24N-C (pkt 4). | Właściciel przyjął Z-119 w wariancie z F3.24/F3.24N, Z-120 i Q-33 (a) (D-116). `GradualWarmup` gubi stan `after_scheduler` przy wznowieniu, przy wspólnym celu i mnożniku > 1 spada do bazowej, a schedulerom z metryką podaje numer epoki. `OneCycleLR` nadpisuje `RMSProp.beta`, a skalary `np.float32` znikają ze stanu. Do tego zanik przy rozgrzewce równej całości i walidacja argumentów. K-551 łączy się ze znacznikiem metryki z F3.24N, więc jedno zadanie zamiast osobnego F3.23a. |
| 2026-12-20 | Przegląd F3.24N-C: nowe zadanie F3.24a (T+N, K-560, K-561, D-118) po F3.24N-C, a przed F3.25 w tabeli F3 i §6, z przeglądem F3.24a-C. Zależność F3.24 → F3.24a. | Właściciel przyjął Q-35 (a) z rekomendacją i Z-122 (D-118). `GradualWarmup` z ReduceLROnPlateau albo AdaS dostaje w `Trainer` tylko stratę po epoce, więc epoka 0 trenuje bez rozgrzewki, a całość jest przesunięta o epokę. `ReduceLROnPlateau` zapisuje NaN z pierwszej epoki jako najlepszą metrykę i potem tnie LR mimo poprawy. Przy okazji walidacja `total_steps` i `warmup_epochs`. |
| 2026-12-20 | F3.25: K-564–K-566 dopisane do F3.25 w tabeli F3, F3.25N (K-397, K-564, K-565, K-566) i F3.25N-C (pkt 5). | Właściciel przyjął Z-123. Testy F3.25 wykryły, że `InformationBottleneck` na modelu dostaje pojedynczy parametr zamiast pary, globalna kara obejmuje biasy i wagi z `decay_exempt`, a `CompositeRegularizer` nalicza lokalną karę raz na składnik i ignoruje własny `combine_mode`. Różniczkowanie `SharpnessAware` wymaga drugiego rzędu, więc zostaje zamrożone (D-008). |
| 2026-12-20 | Przegląd F3.25N-C: nowe zadanie F3.25a (T+N, K-567–K-569, D-120) po F3.25N-C, a przed F3.26 w tabeli F3 i §6, z przeglądem F3.25a-C. Zależność F3.25 → F3.25a. | Właściciel przyjął Z-124 i rekomendowany wariant (a) Q-36 (D-120). Kary GroupLasso, Orthogonal, NuclearNorm i SpectralNorm oraz domyślny MaxNorm na wagach `Conv*` biorą oś grup za jednostkę. MaxNorm zgłasza błąd po zmianie urządzenia. Kara w `autocast` traci precyzję w float16. |
| 2026-12-20 | Przegląd F3.25a-C: nowe zadanie F3.25b (T+N, K-570–K-573, D-121) po F3.25a-C, a przed F3.26 w tabeli F3 i §6, z opcjonalnym przeglądem F3.25b-C. Zależność F3.25a → F3.25b. | Właściciel przyjął Z-125 i rekomendowany wariant (a) Q-37 (D-121). Kary L1, L2, Orthogonal, NuclearNorm i SpectralNorm zapisują λ w dtype backendu z konstruktora, KL na statystykach float16 traci λ = 1e-8, a `loss(param)` wprost w `autocast` liczy w float16. Goły wektor bez `unit_axes` był w regularyzatorach zbiorem jednostek po jednym elemencie, a w optymalizatorach jedną jednostką. |
| 2026-12-20 | F3.25b: K-574 dopisane do szkicu F4 (zapis i odczyt) oraz do listy K w prompcie F3.27. | Właściciel przyjął Z-126. `BaseRegularizer.state_dict` zapisuje tylko bezpośrednie skalary i tablice, więc stan ElasticNet i kar złożonych gubi λ składowych. Format zagnieżdżonego stanu należy do zapisu i odczytu w F4. |
| 2026-12-20 | F3.26: K-575–K-577 dopisane do tabeli F3, F3.26N i F3.26N-C (pkt 6). Zakres F3.26N obejmuje minimalną zmianę w `nn/layers/base_layer.py` (`_apply_param_settings`) dla K-576. | Właściciel przyjął Z-127. Testy F3.26 wykryły odczyt u ze stanu GPU na CPU (K-575), zmianę u po `eval()` przy normalizacji podpiętej przez `set_param`, która nie zna trybu warstwy (K-576), i g z `WeightNorm` bez ustawień wagi, przez co zamrożona waga nadal zmienia skalę (K-577). K-576 i K-577 zasłania dziś K-097. |
| 2026-12-20 | Przegląd F3.26N-C: nowe zadanie F3.26a (T+N, K-578–K-580, D-122) po F3.26N-C, a przed F3.27 w tabeli F3 i §6, z opcjonalnym przeglądem F3.26a-C. Zależność F3.26 → F3.26a. F3.27 obejmuje zmiany z F3.26a. | Właściciel przyjął Q-38 (a) z rekomendacją (D-122) i Z-129. Domyślne `dim=0` na splocie (G, out, in, *k) dzieliło przez normę Frobeniusa i dawało jedną skalę na cały splot. Przy grupach jednostka różniła się od torch `Conv2d(groups)` i od regularyzatorów (D-120). `initialize` wrappera przyjmował `Parameter` zamiast kształtu wejścia. |
| 2026-12-20 | Punkt kontrolny F3 (F3.27): szkic F4 zastąpiony tabelą F4.1–F4.11 (§4) i sekcją „Faza F4” w §6 z promptami T, N, T+N, F, [PLAN] F4.3 (P, E, C), przeglądami C, pomiarem S na podzie i punktem kontrolnym F4.11. Z-128 w F4.1N. Kontrakty fazy D-123–D-127, GitHub Actions do F9 (D-128). §2: zasada wspólnego kontraktu przed T i opcjonalny C po T+N (D-129). Szkic F8: `Contractive` i kolejność optymalizacji z F4.10. Merge po F3 zaproponowany. | Właściciel przyjął propozycję punktu kontrolnego i Q-39–Q-44 z rekomendacjami. M2 i M3 potwierdzone na `a82dff3` (RTX 4090), K-421 zamknięte w pomiarze. Sonda F4 dała K-581–K-593. W F3 kontrakt `unit_axes` odkrywany po kawałku dał pięć zadań „a”. |
| 2026-12-20 | Merge `rework` → `main` po F3 (`f2c9647`, D-078). Nowe zadanie F4.0 (S, Codex · medium) przed F4.1 w tabeli F4 i §6: zamknięte wpisy F3 z STATUS.md i prompty F3 do `docs/archive/F3.md`. | Właściciel polecił merge i przyjął Z-130. STATUS.md ma ok. 3800 linii, z czego ok. 3000 to zamknięta historia F3, a agent czyta go na starcie każdego zadania. |
| 2026-12-20 | Przegląd F4.1N-C: nowe zadanie F4.1a (T+N, K-594) po F4.1N-C, a przed F4.2 w tabeli F4 i §6, z opcjonalnym przeglądem F4.1a-C. Zależność F4.1 → F4.1a → F4.2. K-595 dopisane do F4.2 (kary: test, naprawa, kontrola czułości, pkt 3 F4.2-C) i do F4.3-P (optymalizator i scheduler). | Właściciel przyjął Z-132 i Z-133. Warstwy, których forward nie wywołuje `initialize`, odkładają nadmiarowe tablice na zawsze, więc `strict=True` ich nie zgłasza (K-594). Stan obiektów przypiętych do parametru i warstwy jest wczytywany dopiero w fazie zapisu, więc `ValueError` z K-574 zmieniłby model częściowo (K-595). |
| 2026-12-21 | Przegląd F4.3-C sesji 4: nowe zadanie F4.3a (T+N, K-605) po F4.3-C, a przed F4.4 w tabeli F4 i §6, z opcjonalnym przeglądem F4.3a-C. Zależność F4.3 → F4.3a → F4.4. W F4.4 (pkt 3 i 4) i F4.4N skutek D13 dla EarlyStopping i ModelCheckpoint na GPU. | Właściciel przyjął Z-139 i Z-140. Stan RNG z CPU wczytany w procesie na GPU zostawia zaległe ziarno CuPy, więc tasowanie i szum gradientu zależą od procesu docelowego (K-605). `Trainer.state_dict()` na GPU ustawia nowe ziarno przy każdym wywołaniu. |
| 2026-12-21 | Przegląd F4.4N-C: nowe zadanie F4.4a (T+N, K-609, K-610) po F4.4N-C, a przed F4.5 w tabeli F4 i §6, z opcjonalnym przeglądem F4.4a-C. Zależność F4.4 → F4.4a → F4.7. | Właściciel przyjął Z-143 i Z-144 (D-132). `NaN` w pierwszej epoce zostaje najlepszym wynikiem, więc EarlyStopping przywraca zły model, a ModelCheckpoint przestaje zapisywać. Domyślna tolerancja `gradient_check` jest mniejsza niż błąd zaokrągleń przy małych gradientach. |
| 2026-12-21 | F4.5: K-611–K-618 dopisane do F4.5 w tabeli F4 i do promptu F4.5N (lista K, błędy zasłonięte, przebieg z `--runxfail` po naprawie formatów wejść) oraz do listy K w F4.11. | Właściciel przyjął Z-145. Testy F4.5 wykryły osiem błędów poza K-581–K-584: `.data` na tablicy, brak `trapz` w NumPy 2, trapezy zamiast average precision, RMSE i R² liczone po wszystkich wyjściach, krotka z CuPy, `backend.xp` dla tensorów CPU, brak progu dla binarnych (N,) i rangi remisów w AUROC. Część z nich zasłaniają inne. |
| 2026-12-21 | Z-142: nowe zadanie F4.4b (T+N, K-608) po F4.4a w tabeli F4 i §6, z opcjonalnym przeglądem F4.4b-C. Zależy tylko od F4.1, dowolnie przed F4.11. K-608 w liście K F4.11. | Właściciel zlecił agentowi decyzję w sprawie Z-142; agent przyjął propozycję. `Sequential` i `ModuleList` jako jedyne moduły nie zapisują własnego `training` (a `ModuleList` także pól `BaseLayer`), więc po odczycie tryb kontenera różni się od trybu dzieci, wbrew D-123 pkt 1. Naprawa to jedna metoda w `nn/container.py`, a odczyt starszych stanów bez tych pól już zapewnia D-123. |
| 2026-12-22 | Przegląd F4.5N-C: K-619 i K-620 dopisane do F4.6 w tabeli F4, F4.6 (zakres o basemetric.py i pomocniki klasyfikacji, pkt 8–9, kontrola czułości), F4.6N (lista K, zakres i sposób naprawy), F4.6N-C (pkt 4) i listy K w F4.11. | Właściciel przyjął Z-146. Regresja sumuje w typie wejścia, więc `float16` daje `inf`, a cele spoza zakresu klas giną bez błędu, także etykiety w `Tensor` bez `dtype`. F4.6N i tak zmienia `utils.py`, więc osobne zadanie byłoby zbędne. |
| 2026-12-22 | F4.6: K-621–K-624 dopisane do F4.6 w tabeli F4, F4.6N (lista K, sposób naprawy, mAP po K-023 i K-622 z `--runxfail`, promocja typów całkowitych przy K-619), F4.6N-C (pkt 4–5) i listy K w F4.11. K-593 oznaczone jako zamknięte. | Właściciel przyjął Z-147. Testy F4.6 wykryły cztery błędy masek: liczba klas z etykiet zamiast z logitów, `.data` na tablicach, wektor klas na GPU i średnią wyników partii zamiast sumy liczników. mAP zależy od obsługi tablic w `_box_iou`, a proponowane w K-619 `result_type(dtype, float32)` zdegradowałoby małe typy całkowite do `float32`. |
| 2026-12-22 | Przegląd F4.6N-C: nowe zadanie F4.6a (T+N, K-625–K-628) po F4.6N-C, a przed F4.7 w tabeli F4 i §6, z opcjonalnym przeglądem F4.6a-C. Zależność F4.6 → F4.6a → F4.7. K-625–K-628 w liście K F4.11. | Właściciel przyjął Z-149, która rozszerza zadanie z Z-148. mAP odrzuca tablice NumPy i CuPy (K-625), zwraca wektor AP na GPU (K-626) i zależy od typu danych przy IoU równym progowi (K-627). CorpusBLEU zależy od kolejności referencji przy remisie długości (K-628). F4.7 przekaże mAP i CorpusBLEU do `Trainer`, więc naprawa idzie przed nim. |
| 2026-12-22 | F4.7 i przegląd F4.7-C: nowe zadanie F4.7a (T+N, K-629, K-630) po F4.7-C, a przed F4.8 w tabeli F4 i §6, z opcjonalnym przeglądem F4.7a-C. Zależność F4.7 → F4.7a. K-629 i K-630 w liście K F4.11. | Właściciel przyjął Z-151. CorpusBLEU, oba CorpusRougeL, Perplexity, SSIM i FID mają tylko `compute`, więc po partiach dają średnią wyników partii zamiast wyniku na całości (K-629), także w historii `Trainer`. `InceptionScore.update` wymaga celów, których `compute` nie przyjmuje (K-630). Zadanie ustala też zakres BLEU i RougeL dla zdań i BoxIoU bez skalara. |
| 2026-12-22 | F4.8: K-632 dopisane do F4.8 w tabeli F4, F4.8N (lista K, mapa celów z `named_modules` i `named_parameters`), F4.8N-C (pkt 4) i listy K w F4.11. | Właściciel przyjął Z-153. `FreezeManager._get_target` szuka celu przez `getattr`, więc nazwy `0` i `0.W` z `Sequential` dają `AttributeError`, a nieznana nazwa też `AttributeError` zamiast `KeyError` z listą celów. Testy F4.8 mają już xfail K-632, więc zadanie się nie powiększa. |
| 2026-12-22 | F4.6a i F4.7a: nowe zadanie F4.7b (T+N, K-631) z opcjonalnym przeglądem F4.7b-C, po F4.7a-C w tabeli F4 i §6. Zależność F4.7a → F4.7b, niezależne od F4.8, przed F4.11. K-631 w liście K F4.11. | Właściciel przyjął zaległe Z-150 i Z-152. SSIM liczy filtr Gaussa w `backend.xp`, więc dane na innym urządzeniu niż aktywny backend dają TypeError (K-631). Test regresji mAP z Z-150 miał trafić do opcjonalnego przeglądu F4.6a-C, którego nie wykonano. Oba dotyczą urządzenia danych w metrykach, więc idą razem w jednym krótkim zadaniu. |
| 2026-12-22 | F4.7b: nowe zadanie F4.7c (T+N, K-633) z opcjonalnym przeglądem F4.7c-C, po F4.7b-C w tabeli F4 i §6. Zależność F4.7b → F4.7c, niezależne od F4.8 i F4.9, przed F4.11. K-633 w liście K F4.11. | Właściciel przyjął Z-154. InceptionScoreSplit liczy wynik i łączy partie w `backend.xp`, więc logity na innym urządzeniu niż aktywny backend dają TypeError albo wektor wyników na niewłaściwym urządzeniu (K-633). Naprawa powtarza wzorzec SSIM z F4.7b: moduł z logitów, stan i wektor wyników podziałów na CPU (D-125). |
| 2026-12-22 | Przegląd F4.8N-C: nowe zadanie F4.8a (T+N, K-634–K-636) z opcjonalnym przeglądem F4.8a-C, po F4.8N-C, a przed F4.9 w tabeli F4 i §6. Zależność F4.8 → F4.8a. K-634–K-636 i D-134 w liście F4.11. | Właściciel przyjął pilną Z-155 z wariantami (a), zapisanymi jako D-134. W modelu z leniwymi warstwami FreezeManager nie działa w epoce 0 (K-634). Przetwarzanie gradientów widzi gradienty zamrożonych parametrów, więc `clip_norm` i wykrywanie NaN odbiegają od torch z `requires_grad=False` (K-635). Kilka argumentów w jednym `add` ma złe pierwszeństwo i brak walidacji (K-636). |
| 2026-12-22 | Przegląd F4.9N-C: nowe zadania F4.9a (T+N, K-637, K-638), F4.9b (T+N, K-639, K-642, K-643) i F4.9c (T+N, K-640, K-641), każde z opcjonalnym przeglądem C, po F4.9N-C w tabeli F4 i §6. Zależność F4.9 → F4.9a → F4.9b → F4.9c, przed F4.11, niezależnie od F4.10. K-637–K-643 i D-136 w liście F4.11. Szkic F8: pełna obsługa kar aktywacji w `checkpoint` razem z D-008. | Właściciel przyjął Z-157 (wariant (a) dla K-637), Z-158 i Z-159, zapisane jako D-136. Kara aktywacji wewnątrz `checkpoint` ginie po cichu, a `LRFinder` jej nie liczy (K-637, K-638). `ModuleList` omija `BaseLayer.__call__`, `FisherLogit` tworzy jedynkę na aktywnym urządzeniu, a kara aktywacji jako `regularizer` przechodzi bez błędu bez globalnej kary wag (K-639, K-642, K-643). Drugi forward `Noise` dubluje kary potomków i gubi pozostałe argumenty (K-640, K-641). Trzy zadania zamiast jednego, bo tak proponowały Z, a każde dotyczy innej ścieżki kodu. |
| 2026-12-23 | F4.10: nowe zadanie F4.10a (T+N, K-645, D-137 pkt 1) z opcjonalnym przeglądem F4.10a-C po F4.10, a przed F4.11 w tabeli F4 i §6. Zależność F4.10 → F4.10a. Szkic F8: kolejność optymalizacji z D-137 pkt 2, uwaga z pomiaru w [PLAN] kerneli CUDA. F4.11: K-645 i D-137 w liście, sprawdzenie kolejności zamiast jej wyboru. | Właściciel przyjął Z-162 (D-137). Pomiar F4.10 pokazał, że ok. 80% spowolnienia M3 z AMP to sumy atomowe float16 w backwardzie `Embedding`, a reszta to narzut hosta. K-645 to mała zmiana w `ops`/`utils` i błąd dokładności, więc idzie przed F4.11 jak seria F4.9a–c. |
| 2026-12-23 | Optymalizacje z pomiaru F4.10: nowe zadania F4.10b (S+N: wątki BLAS na podzie, Z-163, sześcian w `power`, bufor rotary i maski), F4.10c (T+N: K-646 i rzutowania AMP, opis zysku z AMP, model `m3l` w benchmarku), F4.10d (T+N: im2col i col2im bez tablic indeksów) i F4.10e (T+N: Adam w miejscu, LayerNorm i BatchNorm z jednym węzłem), ze wspólnymi zasadami i przeglądami C, po F4.10a, a przed F4.11. Szkic F8: zostają D-126 i [PLAN] kerneli CUDA. F4.11: K-646, D-138 i porównanie pomiaru po F4.10e. | Polecenie właściciela: prompty do zmian przyspieszających AMP i pracę bez AMP, zebrane w kilka zadań (D-138). Małe zmiany są razem w F4.10b, a zmiany w rdzeniu (im2col, normalizacje) mają osobne zadania z testami ochronnymi i przeglądem. |
| 2026-12-23 | F4.10b: Z-165 w szkicu F7, przy zadaniu zoo NLP (maska przyczynowa `CausalScaledDotProductAttention` z bufora F4.10b). | Właściciel przyjął Z-165. Kernel używany przez GPT-2 i LLaMA nadal buduje maskę w każdej warstwie i każdym forwardzie. M1–M3 go nie używają, więc zmiana nie wpływa na F4.10c–F4.10e i może poczekać na testy zoo. |
| 2026-12-23 | F4.10c: nowe zadanie F4.10c2 (T+N, Z-166) z zalecanym przeglądem F4.10c2-C po F4.10c, a przed F4.10d w tabeli F4 i §6. Zależność F4.10c → F4.10c2 → F4.10d. D-138 z uzupełnieniem w liście F4.11. | Właściciel przyjął Z-166. Kopie tablic bez zmiany typu to do 17% kroku M3 i do 30% kroku `m3l` (górna granica), także bez AMP. Idzie przed F4.10d, bo zmienia punkt odniesienia pomiarów F4.10d i F4.10e. Operacje zwracające widok zostają przy kopii, bo współdzielenie pamięci z wejściem zmienia zachowanie. |
| 2026-12-23 | F4.10e: nowy pkt 3 (K-649, Z-169) w tabeli F4, prompcie i przeglądzie F4.10e-C: `slice`, `where`, `clip` i `repeat` kopiują tablicę indeksu, maski, granic i powtórzeń. K-649 na liście F4.11. | Właściciel przyjął Z-169. Zmiana tablicy użytkownika przed `backward` daje dziś zły gradient bez ostrzeżenia. To mała naprawa w rdzeniu, więc ma osobny commit i osobny pomiar. |
| 2026-12-23 | F4.10d: nowe zadanie F4.10d2 (T+N, Z-171, Z-172) z opcjonalnym przeglądem F4.10d2-C po F4.10d, a przed F4.10e w tabeli F4 i §6. Z-170 w szkicu F8 ([PLAN] kerneli CUDA) i w szkicu F7. F4.10e mierzy M3 w osobnym procesie. D-138 z uzupełnieniami w liście F4.11. | Właściciel przyjął Z-170, Z-171 i Z-172. Kopia gradientu po `transpose` to 122 ze 133 ms backwardu pierwszej warstwy Conv2D na CPU poda. F4.10d2 idzie przed F4.10e, bo zmienia punkt odniesienia M2 na CPU, a F4.10e jest już duże. Duże jądra nie występują w M1–M3, więc Z-170 czeka na zoo i kernele CUDA. |
| 2026-12-23 | F4.10d2: nowe zadanie F4.10f (T+N, Z-173) z zalecanym przeglądem F4.10f-C po F4.10e, a przed F4.11 w tabeli F4 i §6. Wspólne zasady optymalizacji obejmują F4.10f. F4.11 porównuje pomiar po F4.10f. Z-174 odrzucona, bez zmian w planie. | Właściciel przyjął Z-173 i odrzucił Z-174. im2col i col2im to połowa kroku M2 na CPU po F4.10d2, a najdroższe wywołanie (im2col w pierwszym `MaxPool2D`) ma ten sam konflikt cache co Z-171. F4.10f idzie po F4.10e, bo nie zmienia tych samych plików ani wyników, a F4.10e skraca krok także na GPU. |
| 2026-12-23 | F4.10e: nowe zadanie F4.10g (T+N, Z-175, Z-177, K-650) z zalecanym przeglądem F4.10g-C po F4.10f, a przed F4.11 w tabeli F4 i §6. Z-176 w szkicu F7. Wspólne zasady optymalizacji obejmują F4.10g. F4.11 porównuje pomiar po F4.10g i sprawdza K-650. | Właściciel przyjął Z-175, Z-176 i Z-177 zgodnie z rekomendacjami. `AdamW` jest na GPU 2,5× wolniejszy od `Adam` po F4.10e, a `Ranger21` ponad 6×, bo hiperparametry są tablicami na GPU. K-650 to mała naprawa tego samego typu co K-649, więc idzie w tym samym zadaniu, w osobnym commicie. `GroupNorm`, `InstanceNorm` i `RMSNorm` nie występują w M1–M3, więc czekają na mierzony model zoo. |
| 2026-12-23 | F4.10e-C: nowy pkt 5 (K-651, Z-178) w F4.10g i w przeglądzie F4.10g-C, w tabeli F4 i §6. K-651 i Z-178 na liście F4.11. | Właściciel przyjął Z-178. Zmiana tensora etykiet przed `backward` daje dziś zły gradient bez ostrzeżenia. To ten sam mechanizm co K-649 i K-650, więc naprawa idzie w tym samym zadaniu, w osobnym commicie. |
| 2026-12-23 | F4.10f-C: nowy pkt 6 (docstring `_col2im_batched`, Z-179) w F4.10g i w przeglądzie F4.10g-C, w tabeli F4 i §6. Z-179 na liście F4.11. | Właściciel przyjął Z-179. col2im po F4.10f potrzebuje ok. 2× pamięci obrazu zamiast 1×, a docstring tego nie mówi. To jedno zdanie bez zmiany działania, więc nie wymaga osobnego zadania. |
| 2026-12-24 | F4.10g: Z-181 (K-653, K-654) w szkicu F5 i w prompcie F4.11, Z-180 (odczyty norm w `LAMB` i `AdaNorm`) w szkicu F8. K-652 w tabeli F4 i na liście F4.11. | Właściciel przyjął Z-180 i Z-181 zgodnie z rekomendacjami. K-653 i K-654 nie psują wyników ani gradientów, więc nie blokują F4.11. Odczyty norm to ok. 27% kroku obu klas na GPU, ale M1–M3 ich nie używają, więc zmiana czeka na optymalizacje GPU w F8. |
| 2026-12-24 | F4.10g-C: K-655 (Z-182) dołączone do Z-181 w szkicu F5 i w prompcie F4.11. | Właściciel przyjął Z-182. Pozostałość K-650: na GPU `max`, `min` i `norm(±inf)` z listą osi i `keepdims=True` dają zły gradient bez ostrzeżenia, gdy lista zmieni się przed `backward`. Naprawia to ta sama zmiana co K-654. Przypadek jest rzadki, więc nie blokuje F4.11. |
| 2026-12-24 | Punkt kontrolny F4 (F4.11): szkic F5 zastąpiony tabelą F5.0–F5.10 (§4) i sekcją „Faza F5” w §6 z promptami S, T, N, T+N, przeglądami C i punktem kontrolnym F5.10. Z-181 i Z-182 w F5.1, Z-160, Z-167 i Z-183 z K-656 i K-657 w F5.2, Z-186 w F5.0. §2: szerszy kontrakt przed T i zalecany C po T+N w rdzeniu i `Trainer`. §5.4 i §5.5: wolne testy CPU. Szkic F7: pomiar D-126. Szkic F8: kolejność kerneli CUDA (Z-184). Merge po F4 po F5.2. | Właściciel przyjął propozycję punktu kontrolnego ze wszystkimi rekomendacjami (D-139–D-141). Kryterium F4 spełnione. Sonda `ml/` dała K-658–K-674, a wolne testy CPU, nieuruchamiane w całości od F3.27, wykryły K-656 z F4.8a. |
| 2026-12-24 | F5.1: nowe zadanie F5.1a (T+N, Z-188, K-676, K-677) w tabeli F5 i §6, przed F5.2. F5.1-C obejmuje F5.1 i F5.1a, a wykonuje go Codex. F5.10 sprawdza K-653–K-677 i D-139–D-143. | Właściciel przyjął Z-188 zgodnie z rekomendacją. `Tensor.var` to publiczna metoda, która zawsze zgłasza błąd, więc naprawa idzie przed merge po F5.2. K-677 naprawia ta sama zamiana osi co w F5.1. F5.1 wykonał Claude Code zamiast Codexa, więc przegląd przechodzi do drugiego agenta. |
| 2026-12-24 | F5.1a: Z-189 (K-679, K-680) w F5.2 jako osobny commit 3, w tabeli F5 i w promptach F5.2 i F5.2-C. K-678 w tabeli F5 i w prompcie F5.1-C. F5.10 sprawdza K-653–K-680 i D-139–D-144. | Właściciel przyjął Z-189 zgodnie z rekomendacją. `x.reshape(np.int64(6), 1)` daje zły kształt bez błędu, więc naprawa idzie przed merge po F5.2. Zmiana jest za mała na osobne zadanie. |
| 2026-12-24 | F5.1-C: nowe zadanie F5.1b (T+N, Z-190, K-681–K-683) z przeglądem F5.1b-C w tabeli F5 i §6, przed F5.2. F5.10 sprawdza K-653–K-683 i D-139–D-145. | Właściciel przyjął Z-190 jako osobne zadanie. `x.sum(True)` daje na CPU zły wynik zamiast błędu od F5.1, więc naprawa idzie przed merge po F5.2, a F5.2 ma już pięć K i trzy commity. |
| 2026-12-24 | F5.1-C: `Tensor.transpose` z krotką albo listą (Q-54, D-146) w commicie 3 zadania F5.2, w tabeli F5 i w promptach F5.2 i F5.2-C. F5.10 sprawdza D-139–D-146. | Właściciel przyjął Q-54 (a) z rekomendacją. Zmiana to kilka linii w tym samym pliku co `reshape`. |
| 2026-12-24 | Optymalizacja przy okazji zadania (D-147): AGENTS.md §6.1a, odesłania w szablonach §5.2–§5.5 i we wstępie „Faza F5”. Prompty F5.3N, F5.4N, F5.5N, F5.6N, F5.7N, F5.8N i F5.9 wskazują miejsca zmierzone w próbie, a F5.4, F5.5, F5.7 i F5.8 dostały przypadki, które je chronią. F5.4N: Lasso i ElasticNet z macierzą XᵀX na hoście zamiast aktualizacji residuum. F5.10 ocenia regułę. | Polecenie właściciela: każda poprawiana lub dodawana klasa ma być też przyspieszona, gdy nie wymaga to dużych zmian. Pętle w `ml/` uruchamiają na GPU kernele i odczyty hosta dla każdej cechy, próbki lub klastra. F5.1b i F5.2 bez zmian, bo dotyczą rdzenia i `Trainer`, mierzonych w F4.10. |
| 2026-12-24 | F5.1b: Z-192 (K-684, K-685) w commicie 3 zadania F5.2, w tabeli F5 i w promptach F5.2 i F5.2-C. F5.10 sprawdza K-653–K-685 i D-139–D-148. | Właściciel przyjął Z-192 zgodnie z rekomendacją. To ta sama klasa błędu co K-682 i K-683, naprawa to po jednej linii w `ops.py`, a commit 3 i tak dotyczy typów osi. |
| 2026-12-24 | F5.1b-C: Z-193 (K-686, K-687, K-688) jako commit 4 zadania F5.2, w tabeli F5 i w promptach F5.2 i F5.2-C. F5.10 sprawdza K-653–K-688 i D-139–D-149. | Właściciel przyjął Z-193 ze wszystkimi trzema K. K-686 i K-687 dają zły gradient bez błędu. Osobny commit, bo dotyczy innych operacji i innej przyczyny niż commit 3. |
| 2026-12-24 | F5.2: Z-194 (K-689) i Z-195 (K-690) przyjęte, D-150. K-690 w szkicu F8 z zasadą, że trafia do pierwszego wcześniejszego zadania zmieniającego `ops.py`, a F5.10 tego pilnuje. Prompt F5.2-C wymienia oba K jako znane. | Właściciel przyjął obie propozycje zgodnie z rekomendacją. K-689 to skutek D-134 i D-140, więc nie ma zadania. K-690 nie jest pilne, bo dotyczy tylko argumentu, który na CPU daje błąd, a żadne zadanie F5 nie zmienia `ops.py`. |
| 2026-12-24 | F5.2-C: nowe zadanie F5.2a (T+N, Z-196, K-690–K-693) z przeglądem F5.2a-C w tabeli F5 i §6, przed F5.3. K-690 przeniesione ze szkicu F8. F5.10 sprawdza K-653–K-693 i D-139–D-151. | Właściciel przyjął Z-196 zgodnie z rekomendacją. K-692 to skutek uboczny F5.2: LR zależy od `ModelCheckpoint`. F5.2a zmienia `ops.py`, więc według D-150 przejmuje K-690. Merge `rework` → `main` nie musi czekać na to zadanie. |
| 2026-12-24 | F5.2a-C: Z-197 (K-694–K-696) jako pierwsze zadanie w szkicu F7, T+N. F5.10 pilnuje, czy nie powinno trafić wcześniej do zadania F6. | Właściciel przyjął Z-197 zgodnie z rekomendacją (D-152). Problemy są rzadkie i nie dotyczą `ml/` ani danych, a zadania F7 trenują przez `Trainer`. Prompt powstanie razem z promptami F7. |
| 2026-12-24 | F5.3: Z-198 i Q-55. K-697–K-700 w tabeli F5 i w promptach F5.3N i F5.3N-C. K-700 także w F5.8 i F5.8N, a wspólna średnia kolumn w zasadach fazy F5. F5.3N zaczyna się od małego commita z testami dwóch zachowań `LabelEncoder`. F5.10 sprawdza też K-697–K-700 i D-153. | Właściciel przyjął Z-198 i rekomendacje Q-55 (D-153). K-700 daje po cichu złe wyniki w float32 na CPU, a to samo `mean(axis=0)` mają `cluster` i `decomp`. Dwa nowe zachowania `LabelEncoder` nie mają testów z F5.3, a osobne zadanie T byłoby dla nich za małe. |
| 2026-12-24 | F5.3N: Z-199 (K-701) i Z-200 (K-702). Oba w tabeli F5 i jako pierwszy, osobny commit w F5.4 i F5.4N, z zakresem poszerzonym o `ml/base.py`. F5.8 zależy od F5.4N. Zasada urządzenia modelu w zasadach fazy F5. F5.3N-C wymienia oba K jako znane, a F5.10 sprawdza też K-701, K-702 i D-154. | Właściciel przyjął obie propozycje (D-154). `_column_mean` i `_check_fitted` będą używane przez wszystkie rodziny, więc poprawka idzie przed nimi. Osobne zadanie dla dwóch krótkich funkcji byłoby za małe. |
| 2026-12-24 | F5.3N-C: Z-201, Z-202 i Z-203. K-703–K-708 i K-711 jako drugi osobny commit w F5.4 i F5.4N, K-712 w F5.4 i F5.7, K-710 w F5.7, K-709 i identyfikatory z K-705 w F5.9. Zasady D-156 w zasadach fazy F5 i w promptach F5.4–F5.9. Porównanie kontenerów na GPU dla modeli losowych (Z-203) w F5.6. F5.5–F5.9 zależą od F5.4N. F5.10 sprawdza też K-703–K-712, D-155 i D-156. | Właściciel przyjął wszystkie trzy propozycje (D-155, D-156). K-703 daje po cichu złe wyniki na GPU, a `ml/base.py` używają wszystkie dalsze rodziny. Poprawki skalerów sprawdzono na kopii przed wpisaniem do promptu: prosta wersja z Z-201 psuła dokładność w float32, więc prompt podaje zmienioną. |
| 2026-12-24 | F5.4: Z-204 (K-713 i K-714) w tabeli F5 i w prompcie F5.4N: centrowanie w LinearRegression i Ridge, wspólna funkcja centrowania dla czterech klas, nowy optymalizator w każdym `fit`. F5.4N-C dopisuje test K-714, a F5.10 sprawdza też K-713, K-714 i D-157. | Właściciel przyjął Z-204 zgodnie z rekomendacją (D-157). K-713 daje po cichu złe predykcje w float32, a Lasso i ElasticNet i tak dostają centrowanie w tym samym zadaniu. |
| 2026-12-24 | F5.4N: nowe zadanie F5.4a (T+N, Z-205, K-715, K-716) w tabeli F5 i §6, po F5.4N-C i przed F5.5, bez osobnego C. F5.4N-C dostaje dwa brakujące testy (K-714, `tol` po kroku odrzuconym przez AMP) i poprawkę dwóch docstringów w testach. F5.10 sprawdza też K-715, K-716 i D-158. | Właściciel przyjął Z-205 i polecił dopisać brakujące testy (D-158). Wzór z Z-205 sprawdzono na kopii przed wpisaniem do promptu: psuł Ridge z małym `alpha`, a `eps` okazało się też za małe dla kolumn liniowo zależnych (K-716), więc prompt podaje zmienioną wersję. |
| 2026-12-24 | F5.4N-C: Z-206. K-717 i K-718 w tabeli F5 i w prompcie F5.4a (kontrakt, testy, kontrola czułości), effort high zamiast medium. K-719 i sprawdzenie K-717, K-718 i D-159 w F5.10. | Właściciel przyjął Z-206 (D-159). Oba błędy przerywają trening za wcześnie bez ostrzeżenia i leżą w plikach, które F5.4a i tak zmienia. Domyślne `tol=1e-5` zmierzono przed wpisaniem do promptu. |
| 2026-12-24 | F5.5: Z-207. K-720, K-721, rozpoznawanie czystego węzła i dalsze szukanie cechy przy `max_features` w tabeli F5 i w prompcie F5.5N, test tej ostatniej reguły w F5.5N-C. F5.10 sprawdza też K-720, K-721 i D-160. | Właściciel przyjął Z-207 (D-160). Oba nowe błędy leżą w kodzie, który F5.5N i tak zmienia, a reguła dla `max_features` nie była rozstrzygnięta. |
| 2026-12-24 | F5.5N: Z-208. K-722 w tabeli F5, test w prompcie F5.6 (pkt 8), naprawa jako osobny commit w F5.6N, sprawdzenie K-722 i D-161 w F5.10. Do naprawy w F5.6N dopisane też K-702 w `ml/ensemble/`, które prompt dotąd tylko opisywał. | Właściciel przyjął Z-208 (D-161). F5.6N i tak zmienia `ml/tree`. Wzór sprawdzono na kopii przed wpisaniem do promptu. |
| 2026-12-25 | F5.5N-C: Z-209. K-723 i K-724 w tabeli F5, testy w prompcie F5.6 (pkt 9), naprawa jako osobny commit w F5.6N, razem ze zdaniem o remisach w docstringu. F5.10 sprawdza też K-723, K-724 i D-162. K-725 akceptowane, bez zadania. | Właściciel przyjął Z-209 (D-162). F5.6N i tak zmienia `ml/tree`, a lasy przekazują drzewom `max_features`. Naprawę sprawdzono na kopii przed wpisaniem do promptu. |
| 2026-12-25 | F5.6: Z-210. K-726 w tabeli F5 i w prompcie F5.6N, tam też bootstrap lasów przez `sample_weight` i opis wzoru `predict_proba` w AdaBoostClassifier. Test liczenia różnych próbek w F5.6N-C, sprawdzenie K-726 i D-163 w F5.10. | Właściciel przyjął Z-210 (D-163). K-726 daje absurdalne predykcje i leży w kodzie, który F5.6N i tak zmienia. Bootstrap przez wagi zmierzono na kopii: R² na diabetes jak w scikit-learn. |
| 2026-12-25 | F5.6N: Z-211 w szkicu F8: szybsze drzewa z `sample_weight` na GPU. | Właściciel przyjął Z-211 (D-164). Wyniki są poprawne, a koszt dotyczy tylko czasu `fit` na GPU, więc nie blokuje F5. |
| 2026-12-25 | F5.6N-C: Z-212. K-727 i K-728 w tabeli F5, testy w prompcie F5.7 (pkt 4), naprawa jako osobny commit w F5.7N, sprawdzenie w F5.7N-C i F5.10. | Właściciel przyjął Z-212 (D-165). Obie poprawki to kilka linii, sprawdzone na kopii na CPU i GTX 1060. Test K-727 to zamiana klas, bo porównanie z pętlą w float64, podane w Z-212, na zwykłych danych testowych nie wykrywa błędu. |
| 2026-12-25 | F5.7: Z-213. K-729 w tabeli F5 i w prompcie F5.7N, tam też `eps` GaussianNB tylko w wariancjach. Sprawdzenie w F5.7N-C (pkt 5) i F5.10. | Właściciel przyjął Z-213 (D-166). BernoulliNB w float32 z `alpha=0` może dać NaN. Testy są już w F5.7, a obie poprawki sprawdzono na kopii na CPU i GTX 1060. |
| 2026-12-25 | F5.7N: ValueError w BernoulliNB dla cech spoza [0, 1] przy `binarize=None`, razem z testem. F5.7N-C oznaczone jako nieplanowane. | Właściciel nie planuje F5.7N-C i zostawił agentowi ocenę, czy błąd jest potrzebny. Bez obcinania p takie dane dawałyby po cichu NaN (D-166). |
| 2026-12-25 | F5.7N: Z-214. W prompcie F5.10 wyjątek przy K-719: NaN w GaussianNB z wariancją 0 jest akceptowany. Bez nowego zadania. | Właściciel przyjął Z-214 (D-167). scikit-learn działa tak samo, a opisuje to docstring. Bez wpisu sonda F5.10 zgłosiłaby to jako nowy błąd. |
| 2026-12-25 | F5.8: Z-215. K-730–K-732 w tabeli F5 i w prompcie F5.8N, tam też K-700 w GaussianMixture, średnia w IncrementalPCA i czytanie parametrów w `score_samples`. Sprawdzenie w F5.8N-C (pkt 5) i F5.10. | Właściciel przyjął Z-215 (D-168). Testy są już w F5.8, a poprawki sprawdzono na kopii na CPU i GTX 1060. |
| 2026-12-25 | F5.8N: Z-216. K-733 w tabeli F5 i na początku promptu F5.10 jako T+N, czyli wyjątek od typu R. W F5.8N-C K-733 jako znane i test zapasowej ścieżki GaussianMixture. | Właściciel przyjął Z-216 i wskazał F5.10 (D-169). Naprawa jest mała, a idzie przed sondą, żeby punkt kontrolny zmierzył stan po niej. |
| 2026-12-25 | F5.8N-C: Z-217 i Z-218. K-734–K-736 w tabeli F5 i na początku promptu F5.10 razem z K-733, z nową postacią LDA (skalowanie cech i pomijanie kierunków) i testami. Test zapasowej ścieżki GaussianMixture usunięty z promptu, bo już jest. Z-218 w szkicu F8. | Właściciel przyjął obie propozycje (D-170, D-171). K-733 i K-734 naprawia ta sama zmiana w LDA. Przy wpisywaniu sprawdzono próg na wine i breast_cancer: bez skalowania cech psułby float32. |
| 2026-12-25 | F5.9: Z-219. Domyślne `n_epochs=30` w `recommender` w tabeli F5 i na początku promptu F5.10 jako osobny commit z testem, czyli kolejny wyjątek od typu R. W F5.9-C jako znane. F5.10 sprawdza też D-172. | Właściciel przyjął Z-219 i wskazał F5.10 (D-172). Zmiana jest mała, a idzie przed sondą, żeby punkt kontrolny zmierzył stan po niej. |
| 2026-12-25 | Punkt kontrolny F5 (F5.10): szkic F6 zastąpiony tabelą F6.0–F6.9 (§4) i sekcją „Faza F6” w §6 z promptami S, T, N, T+N, przeglądami C i punktem kontrolnym F6.9. K-719 w F6.1, K-737–K-762 i starsze K danych w F6.2–F6.8. Część F6 z Z-191 w F6.4N, F6.5N i F6.7N, część F7 w szkicu F7. Extra `data` w F6.4, bo testy zdjęć potrzebują Pillow wcześniej niż loadery. §5.5: limit czasu dla `pytest -n 4 --dist loadfile`. | Właściciel przyjął propozycję punktu kontrolnego ze wszystkimi rekomendacjami (D-173–D-175). M4 osiągnięte. Sonda `data/` i `tokenizer/` znalazła 26 nowych K, w tym K-761 i K-762 przy pisaniu promptów. Zadania `core`, `amp` i `Trainer` nie są w F6 potrzebne, więc K-694–K-696 zostają w F7. |
| 2026-12-25 | Nowe F6.0a (F) i F6.0a-C w tabeli F6 i w §6, między F6.0 a F6.1: `ignore_index` i `label_smoothing`, `feature_importances_`, `ConfusionMatrix`, `sin` i `cos`, `DBSCAN`, pooling 1D. W szkicu F7 EMA wag jako callback, padding w `Trainer` i `ceil_mode` w poolingu 1D. W szkicu F8 dwukierunkowe RNN na początku. | Polecenie właściciela po przeglądzie braków w zakończonych segmentach (D-176). Zaległości zamkniętych faz idą przed F6.1, a reszta do faz, które jej potrzebują. |
| 2026-12-25 | F6.0a-C: Z-225–Z-227. K-763 w tabeli F6 i w prompcie F6.1 jako osobna para commitów, punkt w F6.1-C i na liście F6.9. W szkicu F8: K-764 jako małe T+N przed optymalizacjami `core/` i szybszy `DBSCAN` obok Z-218. | Właściciel przyjął wszystkie trzy propozycje (D-177). F6.1 i tak zmienia `ml/`, a K-764 i `DBSCAN` nie są pilne: float16 poza `autocast` nie jest używany w bibliotece, a zysk jest tylko na CPU. |
| 2026-12-25 | F6.1: Z-228. W szkicu F8 małe zadanie T+N dla K-766, K-767 i K-769, a w F6.1-C te trzy numery jako znane. | Właściciel przyjął Z-228 (D-178). Błędy dotyczą tylko skrajnych danych, więc nie blokują F6. |
| 2026-12-25 | F6.1-C: Z-229. Nowe F6.1a (T+N) w tabeli F6 i w §6, przed F6.2: K-770–K-777. | Właściciel przyjął Z-229 w pełnym zakresie (D-179). K-770 to regresja z F6.1, a pozostałe błędy są w tych samych plikach `ml/`. |
| 2026-12-25 | F6.1a: Z-230. K-778 w szkicu F8, w małym zadaniu T+N z K-766, K-767 i K-769. | Właściciel przyjął Z-230 (D-180). Błąd wymaga wyjątku w środku kroku pod AMP, a nowy obiekt trenuje poprawnie, więc nie blokuje F6. |
| 2026-12-25 | F6.2: Z-231. K-780 w tabeli F6 i w prompcie F6.6 jako osobna para commitów, punkt w F6.6-C, znane w F6.2-C i na liście F6.9. | Właściciel przyjął Z-231 i wskazał F6.6 (D-181). Błąd dotyczy tylko tekstu z napisami tokenów specjalnych, więc nie blokuje F6.3–F6.5. |
| 2026-12-25 | F6.2-C: Z-232 i Z-233. K-781–K-784 (para commitów) i szybsze kodowanie BPE (osobny commit) w tabeli F6 i w prompcie F6.6, punkty w F6.6-C i na liście F6.9. | Właściciel przyjął obie propozycje i wskazał F6.6 (D-182). Błędy są drobne i dotyczą tych samych plików co K-780. |
| 2026-12-25 | F6.3: Z-234 i Z-235. K-787 w tabeli F6 i w promptach F6.4, F6.4N i F6.4N-C oraz na liście F6.9. W F6.4N zapis, że `compute_channel_mean_std` dla próbek CuPy zostaje bez zmian. | Właściciel przyjął obie propozycje zgodnie z rekomendacją (D-183). K-787 dotyczy plików, które i tak obejmuje F6.4, a `normalize=True` po cichu nic wtedy nie robi. |
| 2026-12-25 | F6.4: Z-236. K-788–K-809 w tabeli F6, w promptach F6.4N i F6.4N-C oraz na liście F6.9. Naprawa F6.4N podzielona na dwa commity: zbiory oraz collate z `DataLoader`. | Właściciel przyjął wszystkie sześć zachowań zgodnie z rekomendacją (D-184). Testy F6.4 znalazły 22 nowe przyczyny w tych samych plikach. |
| 2026-12-25 | F6.4N: Z-237. K-810 w tabeli F6 i w prompcie F6.6 jako osobna para commitów, punkt w F6.6-C, znane w F6.4N-C i na liście F6.9. | Właściciel przyjął Z-237 (D-185). Naprawa to jeden warunek i nie blokuje F6.5. |
| 2026-12-25 | F6.4N-C: Z-238 i Z-239. K-811–K-815 dołączone do pary commitów dla K-810 i szybsza zwykła ścieżka `DataLoader` (osobny commit) w tabeli F6 i w prompcie F6.6, punkty w F6.6-C i na liście F6.9. | Właściciel przyjął obie propozycje i wskazał F6.6 (D-187). K-811 to regresja z F6.4N z prostym obejściem (krotka zamiast listy), więc nie blokuje F6.5. |
| 2026-12-25 | F6.5: Z-240. K-816–K-828 w tabeli F6 i w prompcie F6.5N z opisem oczekiwanych napraw, punkt w F6.5N-C i na liście F6.9. | Właściciel przyjął Z-240 (D-188). Te K mają markery xfail z F6.5, więc były już w zakresie F6.5N. Prompt podaje teraz decyzje, których kontrakt D-173 nie rozstrzygał. |
| 2026-12-26 | F6.5N-C: Z-241 i Z-242. K-829–K-833 jako osobna para commitów w prompcie F6.6, punkt w F6.6-C. Nowe F6.6a (F, miękkie etykiety w `CrossEntropy`, K-834) z F6.6a-C w tabeli F6 i w §6, między F6.6 a F6.7. Lista F6.9. | Właściciel przyjął obie propozycje (D-189). K-834 zmienia rdzeń, więc jest osobnym zadaniem, a do tego czasu działa obejście z `KLDivergence`. |
| 2026-12-26 | F6.6 podzielone na F6.6 (augmentacja szeregów, tabel i tekstu, K-829–K-833) i F6.6b (`tokenizer` i `DataLoader`: K-780–K-784, K-810–K-815, oba przyspieszenia) z F6.6b-C. Kolejność: F6.6, F6.6a, F6.6b, F6.7. Treść napraw bez zmian. | Polecenie właściciela (D-190). F6.6 urosło po przeglądach do pięciu niezależnych grup commitów, za dużo na jedną sesję. |
| 2026-12-26 | Szablony §5 korzystają ze skryptów `context.py`, `check.py`, `mutate.py` i `compare.py`, tak samo wstęp fazy F6 i prompt F6.9. Prompt F6.6 i F6.6-C: K-829 najpierw zmierzyć w wielu procesach, kod cofnąć tylko przy potwierdzonym spowolnieniu. Zakres kontroli bez zmian, a wolne testy CPU uruchamia teraz każde zadanie, bo obok testów GPU nie wydłużają kontroli. | Właściciel przyjął propozycje i Z-243 (D-192). |
| 2026-12-26 | F6.6: Z-244. K-835–K-851 w tabeli F6, w F6.6-C i na liście F6.9. Usunięcie dwóch nieużywanych pomocników augmentacji jako osobny commit w F6.6a. | Właściciel przyjął Z-244 (D-193). Propozycja wskazywała F6.9, ale zadanie R nie edytuje kodu, a F6.6a i tak zmienia pliki augmentacji. |
| 2026-12-26 | F6.6b: Z-245. K-852 w szkicu F8 jako osobna para commitów w małym T+N dla K-764. | Właściciel przyjął Z-245 (D-194). To najbliższe zaplanowane T+N, które zmienia rdzeń, a błąd jest drobny i ma obejście. |
| 2026-12-26 | Pełna kontrola raz na zadanie, na końcu, zamiast przed każdym commitem z kodem (szablony §5.1–§5.3, wstęp fazy F6). Pomiar szybkości wymaga dwóch zgodnych przebiegów. | Właściciel przyjął wnioski z F6.6–F6.6b (D-195): osiem pełnych kontroli w F6.6b dało ok. 34 min bezczynnego czekania. |
| 2026-12-26 | F6.7: Z-246. K-853–K-865 w tabeli F6, w F6.7N-C, na liście F6.9 i w prompcie F6.7N, razem z listą napraw, które zmieniają wyniki CPU przy tym samym ziarnie. `d` i `ad` w `make_bars_stripes` zamienione. Trzy drobne cechy obrazów tylko opisane w docstringach. | Właściciel przyjął Z-246 zgodnie z rekomendacją (D-196). |
| 2026-12-26 | Szablon §5.1: przy każdym uszkodzeniu wskazany plik testów, a cały katalog tylko dla niewykrytych. | Właściciel przyjął wnioski z F6.7 (D-197): kontrola czułości 166 uszkodzeń trwała 20,5 min. |
| 2026-12-26 | F6.7N-C — F6.7S (Z-249) przed F6.7a (Z-247, Z-248), przegląd F6.7a-C i uzupełnienie F6.9. | Właściciel przyjął rekomendacje (D-198). Skrypty są potrzebne już w F6.7a, a oba pomiary dotyczą generatorów. |
| 2026-12-26 | F6.7a-C: Z-250. K-873–K-875 w F6.8N jako osobna para commitów (testy, naprawa), punkt w F6.8N-C i uzupełnienie F6.9. | Właściciel przyjął rekomendowany wariant (D-199). |
| 2026-12-26 | F6.8N i przegląd F6.8N-C obejmują dwa komunikaty o braku Pillow (K-059). | Właściciel przyjął Z-251 (D-200). Oba polecenia instalacji pozostają dostępne. |
| 2026-12-26 | F6.9 — F7 rozpisana na F7.0–F7.18 zamiast szkicu: tabela, zależności, kryterium i prompty z przeglądami C. Krótki punkt kontrolny F7.10 w środku fazy. Do szkicu F8 dopisane trening Faster R-CNN i kary WGAN-GP i R1. Merge po F6 proponowany po F7.0a. | Punkt kontrolny F6. Sonda zoo znalazła K-888–K-910, a kontrakt D-203 rozstrzyga wyjścia modeli, liczby parametrów, `generate`, zamrażanie i straty przed testami (D-129, D-141). Właściciel przyjął wszystkie rekomendacje (D-204). |
