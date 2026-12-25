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

Zadania faz szkicowych (F7–F9) dostaną agenta i effort przy rozpisywaniu w punkcie kontrolnym (R).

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

Merge `rework` → `main` po M1 wykonano w F2.9, po M3 w F3.14, a po F3 po F3.27 (`f2c9647`), wszystkie na polecenie właściciela (D-078). Merge po F4 wykonano po F5.2a-C (`ee7ed12`), żeby `main` nie dostał K-656 (D-141), a po F5 po F5.10 (`a1a0fe3`, D-175). Następne merge proponuje punkt kontrolny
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
Zasady procesu z punktu kontrolnego F4: D-141. K-656–K-674 i wyniki sondy opisuje STATUS.md („Punkt kontrolny F4”, §6). Wyrocznia: scikit-learn na danych syntetycznych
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
| F6.1 | T+N | `ml`: `fit` z nieskończonym stanem modelu daje ValueError (Z-220, D-174) | stan po `fit` sprawdzony w teście, scikit-learn dla przypadków poprawnych | K-719 | Codex · high, C: Claude Code · high |
| F6.2 | T+N | `tokenizer`: EM w Unigram bez zaniku małych prawdopodobieństw, scalanie BPE wewnątrz kawałków wzorca, stan przed treningiem | suma po wszystkich segmentacjach, obliczenia ręczne, własna prosta pętla BPE | K-737–K-740, K-762 | Codex · high, C: Claude Code · high |
| F6.3 | T+N | `data/dataloader`: podziały i `compute_channel_mean_std` | `sklearn.model_selection`, NumPy w float64 | K-741–K-744, K-761 | Codex · high, C: Claude Code · high (opcjonalny) |
| F6.4 | T, N | `data/dataloader`: zbiory, collate, `DataLoader`, pobieranie całej partii naraz (Z-191). Osobny commit: extra `data` w `pyproject.toml` (D-059) | obliczenia ręczne, własne składanie partii w NumPy, własności | K-745–K-748 | Codex · high, C: Claude Code · high |
| F6.5 | T, N | `data/augmentation`: `base.py`, obrazy, `mixup_batch` i `cutmix_batch`, zdjęcia z dysku na GPU | torch (`grid_sample`, `conv2d`), wzory, własności | K-750–K-753, K-755 (obrazy), K-757 | Codex · high, C: Claude Code · high |
| F6.6 | T+N | `data/augmentation`: szeregi czasowe, tabele, tekst | wzory, NumPy, własności | K-749, K-754, K-755 (szeregi i tabele), K-756 | Codex · high, C: Claude Code · high (opcjonalny) |
| F6.7 | T, N | `data/synthetic`: 34 generatory i podział interakcji | definicja generatora, `sklearn.datasets.make_*` tam, gdzie jest odpowiednik, zgodność etykiet z danymi | K-030, K-225, K-227–K-229, K-758, K-759 | Codex · high, C: Claude Code · high |
| F6.8 | T, N | `data/datasets`: loadery na lokalnych plikach, MD5, cache, adresy, formaty, `WordNetSynonyms` | małe pliki utworzone w teście, `sklearn.datasets` dla zbiorów z pakietu | K-059, K-442, K-760, Z-059, Z-077 | Codex · high, C: Claude Code · high (opcjonalny) |
| F6.9 | R | Punkt kontrolny F6 → rozpisanie F7 | | | Claude Code · xhigh |

**Zależności:** F6.0 pierwsze (krótszy STATUS.md). F6.0a → F6.1 (te same estymatory `ml`, a test kompletności w F6.1 obejmuje `DBSCAN`). F6.1 i F6.2 nie zależą od siebie ani od dalszych zadań. F6.3 → F6.4 (te same pliki `utils.py`, statystyki w `DataLoader`). F6.4 → F6.5 (`ApplyToXY`, extra `data` z Pillow). F6.5 → F6.6 (losowanie na hoście w `data/augmentation/utils.py`).
F6.7 i F6.8 nie zależą od F6.3–F6.6.

**Kryterium ukończenia fazy:** każda publiczna klasa i funkcja z `data/` i `tokenizer/` ma test wobec wyroczni albo własności i spełnia D-173 na CPU i GPU. K z tabeli są zamknięte, a `data/` i `tokenizer/` mają w STATUS.md §3 co najmniej L2.
`pytest -n 4 --dist loadfile` mieści się w 2 min (D-175).

### F7 — Zoo modeli i rzeczy zaawansowane  *(szkic)*

Schedulery w `Trainer` (Z-197, D-152): pierwsze zadanie fazy, T+N, przed każdym zadaniem F7, które trenuje przez `Trainer`. Zakres: `train/trainer.py` (`_sync_schedulers`), `train/scheduler_manager/scheduler_manager.py`
i docstring `AuxiliaryClassifier`. K-694: lista schedulerów po każdej synchronizacji to schedulery właścicieli w stałej kolejności, a po nich ręczne, więc nie zależy od zapisu stanu. K-695: `scheduler_manager.register(s)` zapamiętuje ręczną rejestrację także wtedy,
gdy `s` ma już właściciela, więc `s` działa dalej po odłączeniu od niego. `auto_register_all()` wołane przez użytkownika na menedżerze `Trainer` nie oznacza schedulerów jako ręczne. K-696: głowica bez `modules()`, np. funkcja, jest pomijana przy zbieraniu schedulerów i trenuje jak przed F5.2a.
Docstring mówi, że `Trainer` nie widzi warstw wewnątrz takiej funkcji: ani ich parametrów, ani schedulerów.
Testy: dwa schedulery jednego atrybutu u różnych właścicieli, przypisane w różnych hookach, LR ze wzoru i wagi bitowo takie same z `ModelCheckpoint` i bez niego; `register` przed przypisaniem i po nim, z synchronizacją pomiędzy i bez niej, potem odłączenie od właściciela;
podmieniony scheduler znika także po `auto_register_all()`; głowica jako funkcja wobec pętli torch, także `state_dict()`. Każdy scheduler dalej robi najwyżej jeden krok na epokę. Poprawkę bez `auto_register_all()` sprawdzono na kopii w F5.2a-C. Przegląd C: zalecany.
Jeśli wcześniej inne zadanie zmieni `trainer.py` albo `scheduler_manager.py`, K-694–K-696 trafiają do niego.

Wszystkie modele: test L1 (forward na małym wejściu, kształt wyjścia, liczba parametrów vs publikacja,
gdzie ma sens). Po jednym na rodzinę do L3: ResNet, GPT-2 (mały), U-Net, DDPM (dane 2D), GAN (mieszanina
gaussów), LoRA (finetuning). Detekcja: box utils, NMS, YOLOLoss; FasterRCNN, GoogLeNet, Swin (eksportowane w F1.1, D-015) — L1.
Naprawa skryptów w `examples/` (K-026).
EMA wag modelu jako callback (D-176): zadanie F w `train/callbacks/`, przed treningiem DDPM, bo jakość próbek mocno od niej zależy. Dziś średnią wag ma tylko `Ranger21`. Po każdym kroku optymalizatora (nie po każdej partii przy `accumulation_steps` > 1, licznik to `trained_steps`)
w_ema = d·w_ema + (1 − d)·w. Średnie zastępują wagi na czas walidacji i próbkowania, a potem wracają wagi treningowe. Do ustalenia przy rozpisaniu: bufory BatchNorm, zapis stanu razem z `ModelCheckpoint` i współpraca z `Ranger21`. Wyrocznia: `torch.optim.swa_utils.AveragedModel` z `get_ema_multi_avg_fn`.
Padding w `Trainer` (D-176, po F6.0a): zoo NLP i segmentacja trenują z `CrossEntropy(ignore_index=…)`. `Trainer` waży stratę partii liczbą próbek, a `accuracy` liczy pominięte pozycje jako błędy, więc dokładność jest zaniżona, a przy nierównym paddingu strata epoki nie jest średnią po liczonych pozycjach.
Przy rozpisaniu F7 wybrać rozwiązanie (np. średnia ważona liczbą liczonych pozycji i maska w `accuracy`), przed treningiem T5, BERT i segmentacji z pikselami bez etykiety.
Gdy model używa jąder od ok. 7×7 (np. GoogLeNet, pierwsza warstwa ResNet), zmierz im2col i col2im na jego kształtach (Z-170). Na GPU każde przesunięcie jądra to osobny kernel,
więc przy małej partii są wolniejsze niż przed F4.10d. Rozwiązanie opisuje [PLAN] kerneli CUDA w F8.
K-233: `ResNet` czyta `self.groups` przed ustawieniem i nie daje się utworzyć. Naprawić przed testami treningu ResNetu.
ResNet (Z-101): przed testem L1 jedno zadanie N dla `train/models/vision/resnet.py` z K-233 i K-490–K-493: `ModuleList` z argumentami
pozycyjnymi w łodydze i głowie (K-490), `zero_init()` wywołane na fladze i zerowanie `norm2` zamiast `norm3` w Bottleneck (K-491), bias konwolucji
łodygi przed BN (K-492), etapy `ResNeXt50` z `filters` 64·2^i zamiast 256·2^i przy `bottleneck_ratio=2` (K-493). Test: konstrukcja i forward
`ResNet18`, `ResNet50`, `ResNeXt50`, liczba parametrów 11 689 512, 25 557 032 i 25 028 904 (torchvision) oraz szerokości etapów ResNeXt.
W tym samym zadaniu K-494: walidacja ResBlocków (`nn/resblocks/base_resblock.py`) przyjmuje `numbers.Integral`, jak `Conv2D` i `Dense`.
GoogLeNet (Z-104, D-103): przed testem L1 jedno zadanie N dla `train/models/vision/googlenet.py` z K-502 i K-503. Model według torchvision
(`googlenet(aux_logits=False)`, 0.20.1): łodyga bez biasu przy normie (K-502, `ConvBlock` z `bias=None` jak `InceptionV1Block`), gałąź „5×5” z jądrem 3×3,
BatchNorm2D z `epsilon=1e-3`, max pool 3×3/2 i przed etapem 5 2×2/2, oba z `ceil_mode=True` bez paddingu, `keep_prob=0.8`, bez głowic pomocniczych.
Zmiany API z D-103: `InceptionV1Block(kernel_5x5=5)` (zoo podaje 3) oraz `ceil_mode=False` w `MaxPool2D` i `AveragePool2D` jak w PyTorch, a dla spójności także w `MaxPool1D` i `AveragePool1D` z F6.0a (D-176).
W tym samym zadaniu K-504: docstring `InceptionV2Block` podaje max pool jako odstępstwo od average pooling z Inception-v3 i torchvision.
Test: `ceil_mode` wobec torch (wynik i gradient, różne n, k, s i padding, `AveragePool2D` z paddingiem), `kernel_5x5=3` wobec torch, konstrukcja
i forward GoogLeNet, liczba parametrów 6 624 904 (1000 klas), kształty map po każdym poolingu jak w torchvision dla wejścia 224×224.
K-304: `RegNetBlock` gubi stan `shortcut` wczytany przed pierwszym forwardem.
Maska przyczynowa w kernelu GPT-2 i LLaMA (Z-165): przy zadaniu zoo NLP `CausalScaledDotProductAttention`
(`nn/transformer/attention/causal_scaled_dot_product_attention.py:16`) bierze maskę z bufora F4.10b zamiast budować `ops.tril(ops.ones((T, S)), k=start_pos)`
w każdej warstwie i każdym forwardzie. Dla dowolnych T, S i `start_pos` jest to wycinek `make_causal_mask(max(S, start_pos + T))[..., start_pos:start_pos + T, :S]`.
Maska jest wspólna, więc kernel jej nie modyfikuje. Test: wynik i gradient bez zmian dla T = S, T ≠ S i `start_pos` > 0 (cache KV), na CPU i GPU.
Pomiar kroku małego GPT-2 przed i po, bo M1–M3 tego kernela nie używają.
Odczyty hosta w detekcji (Z-191): `nms_xyxy` i `build_targets_per_scale` (`train/models/detection/utils.py`) czytają host kilka razy na ramkę, a wystarczy jedno przeniesienie na początku. Zrobić w zadaniu detekcji (D-147), z pomiarem przed i po na CPU i GPU.
Bez pomiaru F5.10, tylko z lektury kodu. Wynik ma zostać ten sam, także przy równych wynikach ramek.
Normalizacje jako jeden węzeł (Z-176): gdy mierzony model zoo używa `GroupNorm`, `InstanceNorm` albo `RMSNorm` (dziś `RMSNorm` w `train/models/nlp/llama.py`),
zmierz ich udział w kroku (`scripts/benchmark.py --profile`). Przy udziale od ok. 10% zrób zadanie T+N: `GroupNorm` i `InstanceNorm` przez prywatne `_affine_normalize`
(`nn/layers/_normalization.py`, F4.10e), a `RMSNorm` z własnym wzorem, bo nie odejmuje średniej. Testy ochronne jak dla LayerNorm w F4.10e (hooki, `autocast`, `checkpoint`, kary).
Pomijanie gradientu zamrożonych wag (D-126, Z-184): przy finetuningu i LoRA zmierz krok z zamrożonym trzonem (`scripts/benchmark.py --profile`) i udział backwardu przypadający na zamrożone wagi.
Dopiero ten wynik decyduje, czy D-126 wchodzi do F8, bo M1–M3 nie mają zamrożonych parametrów.
GAN z AMP (marker `gpu`): K-255 (kary gradientowe mają nie zależeć od S, porównanie z AMP i bez), K-256 (`GAN.step` zwraca
straty pomnożone przez S), aktualizacja skali po kroku D i po kroku G (Z-050, Z-051). Wymaga naprawy `GANLoss` z F3.16 (K-231).
K-421: `GAN.step` liczy próbki dla dyskryminatora w `no_grad()` zamiast `detach()`. Po F3.14b graf generatora z kroku D zwalnia się sam, ale `no_grad()`
go nie buduje. To samo w karze gradientowej (`nn/gans/utils.py:76`, `interp.detach()`). Test `gpu`: stałe użycie puli CuPy po kolejnych krokach przy wyłączonym `gc`.
K-417: `GPT2` podaje `pad_idx` pozycyjnie jako `tgt`, a `generate` zawsze zwraca generator i używa `concatenate(dim=)`.
K-470 (Z-087): `generate` w GPT2, LLaMA i T5 przy cache podaje całą sekwencję zamiast nowych tokenów, a T5 potrzebuje projekcji. Wzorem jest
generowanie z cache w `examples/03_char_gpt.py`. K-269: BERT ma używać wspólnej wagi
tak jak `Transformer` po F3.11.
Swin (Z-107, D-106): po F3.19a, przed testem L1, jedno zadanie N dla `train/models/vision/swin.py`. Zoo owija `nn.transformer.SwinTransformer`,
więc poprawki F3.19N i F3.19a już ma. Zostają: krotki zamiast list w domyślnych `depths` i `num_heads` (K-035, dziś bez skutków, bo `SwinTransformer` kopiuje),
`patch_size=4` domyślnie w `SwinTiny`, `SwinSmall`, `SwinBase` i docstringi (K-527), bias projekcji łatek (K-525). Przy rozpisaniu F7 (F3.27) rozstrzygnąć,
czy `ConvPatchEmbedding` i `PatchEmbedding` dostają argument `bias` przekazywany przez `SwinTransformer` i `VisionTransformer`, czy bias na stałe.
Test: konstrukcja i forward `SwinTiny()` na 224×224 (ok. 2,5 s na CPU w float32), liczba parametrów 28 288 354, 49 606 258 i 87 768 224
(Swin-T, Swin-S, Swin-B według torchvision, 1000 klas).
W tym samym zadaniu K-528 (Z-108, D-107), z zakresem rozszerzonym o `nn/transformer/swin_transformer.py`: `SwinTransformer.forward` sprawdza rozmiar
obrazu przed łatkami. Każdy bok musi być wielokrotnością `patch_size·window_size·2^(etapy−1)`, bo każdy etap potrzebuje całych okien. `ValueError` podaje
rozmiar obrazu, pierwszy etap z niepasującą siatką, siatkę, okno, wymaganą wielokrotność i najbliższe poprawne rozmiary. Błąd w `SwinBlock.forward`
zostaje dla bezpośredniego użycia bloku. Test: `SwinTransformer(patch_size=2, embed_dim=8, depths=(2, 2), num_heads=(2, 4), window_size=4)` na 8×8
i 12×12 (wielokrotność 16) oraz `SwinTiny()` na 192×192 (wielokrotność 224) dają `ValueError` z rozmiarem obrazu i wielokrotnością.
ConvNeXt (Z-118): przed testem L1 jedno zadanie T+N dla `train/models/vision/convnext.py` z K-546. LayerScale `gamma` (1, C, 1, 1) dostaje
`unit_axes = ()` (D-111), bo u autorów ConvNeXt ma kształt (C,). Test: `gamma` ma `unit_axes == ()` także po `state_dict` wczytanym do nowego bloku,
Ranger21 z `use_gc=True` zmienia ją przy stałym gradiencie, a Muon daje krok `torch.optim.SGD` z Nesterovem na wektorze (C,), jak `test_muon_vectors`.
Jeśli wcześniej inne zadanie zmieni `convnext.py`, K-546 trafia do niego.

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
- Po naprawie, w osobnym commicie: drobne optymalizacje kodu z zakresu według AGENTS.md §6.1a (D-147), z pomiarem przed i po.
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
   Potem drobne optymalizacje według AGENTS.md §6.1a (D-147), z pomiarem, w osobnym commicie.
4. Eksport w __init__.py, STATUS.md, raport wg AGENTS.md §7.
```

### 5.4. C — przegląd krzyżowy (uruchom w drugim agencie)

**Agent · effort:** inny agent niż autor zmian (zwykle Claude Code) · high; xhigh dla rdzenia autogradu i F1.8.

```text
Zrób przegląd zmian {ostatniego commita | zakresu <sha>..HEAD} na gałęzi rework. Zmiany napisał inny agent.
Nie zmieniaj kodu biblioteki ani istniejących testów. Możesz uruchamiać testy i tymczasowe skrypty poza repo.
Kontekst: AGENTS.md, docs/STATUS.md, zadanie {ID} w docs/PLAN.md.
Sprawdź:
1. Testy. Czy porównują z niezależną wyrocznią, a nie z wynikiem testowanego kodu? Czy tolerancje są uzasadnione? Czy czegoś ważnego
   nie pominięto (backward, broadcasting, argumenty opcjonalne)? Na kopii poza repo wprowadź zmiany z kontroli czułości w prompcie T
   i kilka własnych. Każda musi dać porażkę. Czy diff testów w zadaniu N to wyłącznie usunięte markery xfail?
2. Naprawy. Czy są poprawne matematycznie i usuwają przyczynę (a nie maskują: try/except, przypadki specjalne pod test, poluzowane
   tolerancje)?
3. Zakres. Czy zmiany wychodzą poza zadanie albo zmieniają publiczne API bez wpisu w STATUS.md? Czy K naprawione częściowo mówią,
   co zostaje i w którym zadaniu?
4. Opis commita. Czy poprawnie wyjaśnia błąd i matematykę?
5. Optymalizacje (AGENTS.md §6.1a, D-147). Czy wynik jest ten sam co przed zmianą, także przy remisach, pustych grupach i stałym ziarnie? Czy kod jest dalej czytelny,
   pamięć nie rośnie ponad miarę, a pomiar z STATUS.md da się powtórzyć? Czy w zakresie został łatwy zysk, którego autor nie wymienił? Zgłoś go jako Z.

Dopisywanie testów (D-076). Jeśli zepsuta wersja przechodzi testy albo brakuje ważnego przypadku, dopisz brakujący test. Warunki:
- test przechodzi na obecnym kodzie i pada na uszkodzeniu, które ma wykrywać;
- istniejących testów nie zmieniasz i nie usuwasz;
- test, który pada na obecnym kodzie, oznacza nowy błąd. Nie commituj go, tylko zapisz K (plik:linia, objaw, przyczyna) i propozycję Z,
  do którego zadania trafi.
Po `pytest`, `pytest -m "slow and not gpu and not network"` (i `pytest -m gpu`, jeśli dotyczy) zrób commit z testami i krótkim wpisem „Przegląd {ID}” w STATUS.md: "{ID}-C: ...".
Bez nowych testów commit obejmuje tylko STATUS.md.

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką. Osobno dopisane testy i uszkodzenia,
które wykrywają. Jeśli nie ma uwag — napisz to wprost.
```

### 5.5. R — punkt kontrolny / aktualizacja planu

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po {fazie Fx | zadaniu ID}. Typ R: nie edytuj kodu biblioteki ani testów.

1. Przeczytaj docs/STATUS.md, docs/PLAN.md i `git log` od ostatniego punktu kontrolnego.
   Uruchom `pytest`, `pytest -m "slow and not gpu and not network"` (oraz `pytest -m gpu`, jeśli CuPy jest dostępne) i zbierz statystyki:
   passed / failed / xfailed per obszar, czas `pytest -n 4 --dist loadfile` (budżet < 2 min, D-175) oraz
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
w nowym czacie autora albo wpis K w STATUS.md. Brakujące testy przegląd dopisuje sam (D-076).

Prompty dla kolejnej fazy dopisuje tu jej poprzedzający punkt kontrolny R (szablon §5.5); nowe zadanie dodane
między punktami kontrolnymi (decyzja właściciela, przyjęta propozycja Z) dostaje wpis w odpowiednim miejscu kolejki.

Prompty zamkniętych faz: F0 i F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`, F3 w `docs/archive/F3.md`, F4 w `docs/archive/F4.md`.

### Faza F5

Wspólne dla promptów tej fazy:
- Kontrakt `ml/` to D-139 (STATUS.md §4), decyzja właściciela. Nie projektuj go od nowa. Jeśli kod lub test wymaga odstępstwa, zatrzymaj się i opisz warianty.
- Sonda F4.11 uruchomiła każdy estymator na CPU (float64 i float32) i GTX 1060 (float32) i porównała go ze scikit-learn 1.10.0 („Punkt kontrolny F4” w STATUS.md). K wymienione w promptach
  są potwierdzone uruchomieniem. Nie uruchamiają punktu 5 szablonu §5.1. Zatrzymaj się dopiero przy nowej przyczynie, której prompt nie wymienia.
- Błędy często zasłaniają się kolejno. Zasłonięte przypadki sprawdź na kopii pakietu poza repo z tymczasową poprawką. W xfail podaj K, które zatrzymuje test jako pierwsze, a w komentarzu następne.
- Wyrocznię licz w float64. Model z jednym minimum (Ridge, Lasso, PCA, naiwny Bayes, drzewo bez remisów) porównuj wartością. Model losowy albo iteracyjny z przybliżonym optimum porównuj jakością
  z tolerancją: accuracy, R², inertia, wartość funkcji celu. Tolerancję uzasadnij w komentarzu.
- Remisy w drzewach: scikit-learn miesza cechy, więc przy równym zysku może wybrać inną. Używaj danych bez remisów albo porównuj nieczystość podziału, a nie numer cechy.
- `tests/ml/` odzwierciedla `lunarlearn/ml/`. `sklearn` importuj tylko w testach. Dane małe (do ok. 300 próbek), a przypadek dłuższy niż ok. 2 s oznacz `slow`.
  Nowe testy zadania T mają dodać do domyślnego `pytest` najwyżej ok. 5 s.
- Średnie kolumn w `ml/` licz wspólną funkcją z `ml/base.py` (`_column_mean`, F5.3N, K-700, a od F5.4N także dla milionów próbek, K-701, D-154). Na CPU w float32 zwykłe `mean(axis=0)` traci dokładność przy wielu próbkach z dużym przesunięciem.
- Model użyty na innym urządzeniu niż w `fit` daje RuntimeError (K-702, D-154). W `predict` i `transform` podaj do `_check_fitted` atrybut z `fit`, który jest tablicą, `Tensor` albo `Parameter`, bo liczba cech nie mówi, gdzie jest model.
- Uzupełnienie kontraktu (D-156). Drugi `fit` daje to samo co nowy obiekt (`check_refit`), a model nie dzieli pamięci z danymi użytkownika (`check_model_owns_data`). `_check_X` może zwrócić tablicę użytkownika, więc dane, które model przechowuje, skopiuj.
  Jedna klasa w y: ValueError w `linear`, `svm`, boostingu i LDA, a drzewa, lasy, naiwny Bayes i KNN ją przyjmują.
- Każda klasa ma też test `gpu` w float32: dane i wyniki na GPU, wynik jak na CPU w tolerancji. Na GPU drzewa czytają hosta na węzeł, więc bierz do ok. 60 próbek.
- Każde T kończy kontrola czułości (§5.1 pkt 4a). Prompt podaje zmiany, które muszą dać porażkę. W raporcie i STATUS.md podaj listę zepsutych wersji i testów, które je wykryły.
- Na końcu N uruchom `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wolne testy CPU uruchamiaj według AGENTS.md §7 (D-141).
  Uzupełnij angielskie docstringi naprawianych klas: cel z wzorem, kształty, atrybuty, wyjątki. Zmianę publicznego API dopisz do D-139.
- Zadanie T+N to jedna sesja i dwa commity z tym samym numerem: najpierw testy bez zmian w kodzie biblioteki, potem naprawa.
- Optymalizacje (AGENTS.md §6.1a, D-147): N i T+N w `ml/` kończy osobny commit `<ID>: speed up …`, jeśli prompt albo Twój przegląd kodu wskazuje takie miejsce. Punkty „Optymalizacja” w promptach N
  zmierzono poza repo (float32, CPU i GTX 1060, zwykle 2000 próbek i 10–20 cech). Podane czasy to orientacyjne wyniki próby (przed → po), a nie kryteria. Punkty bez czasu nie były mierzone, więc rozstrzyga je Twój pomiar.

#### F5.0 — archiwum F4 i `pytest-xdist` (S)

**Agent · effort:** Codex · medium

```text
Zadanie F5.0 (typ S — porządki i środowisko testów). Nie zmieniaj kodu biblioteki ani testów. Dwa commity.

COMMIT 1 — archiwum F4. Przenieś zamknięte wpisy F4 bez zmian do nowego pliku docs/archive/F4.md, tak jak zrobiło to F4.0 dla F3 (`git log --oneline --grep="^F4.0:"`).
Agent czyta STATUS.md na starcie każdego zadania, a ma on ok. 3000 linii, z czego ok. 2000 to zamknięta historia F4. PLAN.md ma ok. 1800 linii promptów F4.
1. Przeczytaj wstęp i nagłówki `##` w docs/archive/F3.md. docs/archive/F4.md ma ten sam układ: tytuł „# Archiwum fazy F4”, wstęp (wpisy przeniesione bez zmian po punkcie kontrolnym F4.11;
   nie trzeba go czytać na starcie; zajrzyj, gdy prompt albo wpis odsyła do zamkniętego K, Z lub zadania z F4), potem cztery sekcje:
   - „## STATUS.md §1 — weryfikacje i przeglądy”: wszystkie sekcje `###` z §1 od pierwszej sekcji F4.10g do „F4.0 — archiwum F3”, w obecnej kolejności. W STATUS.md §1 zostają: tabela na górze,
     „Punkt kontrolny F4 (F4.11)”, „Punkt kontrolny F3 (F3.27)” i wszystko pod nim;
   - „## STATUS.md §6 — naprawione problemy”: nagłówek tabeli i wszystkie wiersze ze statusem `naprawione (…)` albo `zamknięte`. Wiersze `otwarte`, `częściowo naprawione` i `zamrożone` zostają;
   - „## STATUS.md §8 — rozpatrzone propozycje”: nagłówek tabeli i wiersze Z o statusie innym niż `otwarta`, których zadanie jest wykonane albo które odrzucono. Zostają Z, których status wskazuje
     zadanie jeszcze niewykonane (F5.x, szkice F6–F9, W), np. Z-160, Z-167, Z-170, Z-176, Z-180–Z-187. W razie wątpliwości wiersz zostaje;
   - „## PLAN.md §6 — prompty”: cała sekcja „### Faza F4” z PLAN.md §6, od nagłówka do linii przed „### Faza F5”.
2. Wpisy przenoś bajt w bajt. Dziennik decyzji (§4), tabele §3 i §4 w PLAN.md oraz §7 PLAN.md zostają.
3. Skróć wiersze „Następne zadanie” i „Testy” w tabeli STATUS.md §1 oraz linię „Ostatnia aktualizacja” do stanu bieżącego. Usuwaną z nich historię F4 przenieś dosłownie na początek pierwszej sekcji archiwum.
4. Odesłania: „Prompty zamkniętych faz” w PLAN.md §6 i „Zamknięte wpisy” w STATUS.md §6 i §8 (dopisz „F4 w `docs/archive/F4.md`”), AGENTS.md §2 (archiwa F0–F4). W pozostałej części STATUS.md i PLAN.md
   dopisz „(docs/archive/F4.md)” tylko tam, gdzie odesłanie przestało działać. Prompt F5.2-C odsyła do promptu F4.8a: sprawdź, że wskazuje archiwum.
5. Weryfikacja przed commitem (skrypt w katalogu tymczasowym, poza repo): każda usunięta linia (`git diff`) występuje w docs/archive/F4.md tyle samo razy, poza zmienionymi odesłaniami i skróconymi wierszami z pkt 3;
   liczba linii z ``` w PLAN.md i docs/archive/F4.md jest parzysta; nagłówki „### Faza F5”, „### Dalej” i §7 są na miejscu; `git diff --stat` pokazuje tylko AGENTS.md, docs/STATUS.md, docs/PLAN.md i docs/archive/F4.md.
   W raporcie podaj liczby linii STATUS.md i PLAN.md przed i po.
Commit: "F5.0: archive closed F4 entries".

COMMIT 2 — `pytest-xdist` (Z-186, D-141). Domyślny `pytest` trwa ok. 114 s przy limicie 120 s, a F5 doda kilkaset testów.
1. Dopisz `pytest-xdist` do extra `dev` w pyproject.toml i zainstaluj go w lokalnym środowisku `lunarlearn`. Nie dodawaj `-n` do `addopts`: bez pakietu (np. na podzie do następnego `setup`) `pytest` przestałby działać.
2. Zmierz domyślny zestaw: `pytest` oraz `pytest -n 4` z domyślnym `--dist` i z `--dist loadfile`, każdy po 2 razy, z `OPENBLAS_NUM_THREADS=1` i bez, na komputerze bez innych obciążeń.
   Liczby passed i xfailed mają być takie same jak bez xdist. Testy, które padają tylko z xdist (wspólny plik, kolejność, stan globalny), zapisz jako K. Nie zmieniaj ich.
3. Dopisz wybrane polecenie do AGENTS.md §4 i §7 (jako polecenie do pełnego przebiegu na CPU; `pytest` bez xdist zostaje poprawny) i do STATUS.md. Testów `gpu` nie zrównolegla się w ten sposób bez pomiaru: jedna karta ma 6 GB.
   Jeśli xdist nie skraca przebiegu co najmniej o jedną trzecią, nie dopisuj go do AGENTS.md. Podaj pomiary i zaproponuj Z.
Commit: "F5.0: add pytest-xdist to the dev extra".

STATUS.md: krótka sekcja „### F5.0 — archiwum F4 i pytest-xdist” nad „Punkt kontrolny F4 (F4.11)”, „Następne zadanie” → F5.1, Z-186 → wynik pomiaru. Uruchom `pytest` i `ruff check lunarlearn tests`.
Wynik ma być taki jak w F4.11 (11 346 passed, 2 xfailed, ruff 42), bo kod się nie zmienia.
```

#### F5.1 — osie jako listy i tablice oraz hook etykiet w `nll_loss` (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F5.1 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md K-650, K-653, K-654, K-655, Z-181 i Z-182.
Zakres testów: tests/core/ (testy redukcji i `roll` z rejestru operacji, tests/core/test_ops_memory.py). Zakres naprawy: lunarlearn/core/tensor/ops.py.

K-653: `_nll_loss_impl` woła `_apply_activation_hooks(out, log_probs)` bez `target`. Test już jest (`test_index_tensor_hook_runs_once`, xfail dla `nll_loss`).
K-654 (GPU): `sum`, `mean`, `max`, `min`, `var`, `std` z listą osi i `roll` z tablicą CuPy jako przesunięciem przechodzą forward, a `backward` zgłasza TypeError. NumPy odrzuca listę osi od razu.
K-655 (GPU): `max`, `min` i `norm` z `ord=±inf` przy `keepdims=True` czytają listę osi w backwardzie (`_count_ties`), więc jej zmiana przed `backward` daje zły gradient bez ostrzeżenia.

Kontrakt: lista, krotka i jednowymiarowa tablica liczb całkowitych (NumPy, CuPy) działają jako osie redukcji i jako `shift` w `roll` tak samo jak krotka, na CPU i GPU. Operacja zamienia argument na krotkę liczb Pythona na początku
forwardu, w jednym miejscu (`_reduction_axis`). Element, który nie jest liczbą całkowitą, i powtórzona oś dają czytelny TypeError albo ValueError w forwardzie. Krotki, liczby i `None` bez zmian.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. Tabela: każda redukcja z argumentem `axis` (także `norm`, `logsumexp` i inne przechodzące przez `_reduction_axis`; ustal listę z kodu) × lista, tablica NumPy, tablica CuPy (`gpu`) × `keepdims`: wynik i gradient równe
   przypadkowi z krotką, a krotka zgodna z torch. Osie ujemne i pojedyncza oś w liście.
2. `roll`: `shift` i `axis` jako lista, tablica NumPy i CuPy, wobec `torch.roll`.
3. K-655: zmiana listy osi między forwardem a `backward` nie zmienia gradientu (wzorzec `test_changed_sequence_keeps_the_gradient`): `max`, `min`, `norm` z `ord=±inf`, `keepdims=True` i `False`, dane z remisami, CPU i `gpu`.
4. Błędne argumenty: ułamek, napis, powtórzona oś i oś poza zakresem dają błąd w forwardzie, tak samo na CPU i GPU.
Kontrola czułości: zamiana na krotkę dopiero po forwardzie, zamiana tylko dla listy (bez tablicy), pominięta w `_extreme_reduction`, pominięta w `_vector_norm_grad`, `roll` bez zamiany `shift`, hook `target` wołany dwa razy.

COMMIT 2 — naprawa według kontraktu. Koszt na krotkę 4 liczb ma zostać rzędu mikrosekund, bez odczytu hosta dla krotek i liczb. Odczyt tablicy CuPy to synchronizacja: opisz ją w komentarzu. Docstringi redukcji wymieniają przyjmowane typy osi.
Na końcu `pytest`, `pytest -m "slow and not gpu and not network"`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Jeśli jest pod, także pełne `pytest -m gpu` (AGENTS.md §4.1).
```

#### F5.1a — `Tensor.var` i typy osi w pozostałych operacjach (T+N)

**Agent · effort:** Claude Code · high

```text
Zadanie F5.1a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md sekcję „F5.1”, D-142, D-143, K-676, K-677 i Z-188.
Zakres testów: tests/core/ (tests/core/test_ops_b.py, tests/core/test_ops_memory.py i testy klasy Tensor). Zakres naprawy: lunarlearn/core/tensor/ops.py i lunarlearn/core/tensor/tensor.py.

K-676: `Tensor.var` przekazuje `eps=eps`, a `ops.var` nie ma takiego argumentu, więc każde `x.var()` zgłasza TypeError.
K-677: urządzenia przyjmują inne typy osi. `softmax`, `log_softmax` i `renorm` z listą działają tylko na GPU, `flip` z listą tylko na CPU, `squeeze` odrzuca listę na obu, a `argmax` i `argmin` z krotką działają tylko na GPU.

Kontrakt (D-143):
- `Tensor.var(axis=None, keepdims=False)`, bez `eps`. Wynik i gradient jak `ops.var`. `Tensor.std` zachowuje `eps`.
- `softmax`, `log_softmax`, `renorm` (`dim`), `flip` i `squeeze` przyjmują liczbę, listę, krotkę i jednowymiarową tablicę liczb całkowitych (NumPy, CuPy) tak samo na CPU i GPU, przez `_reduction_axis` albo `_integers` z F5.1. Nie dodawaj drugiego pomocnika.
- `argmax` i `argmin` przyjmują jedną oś albo None. Krotka, lista i tablica jednowymiarowa dają czytelny TypeError w forwardzie na CPU i GPU, jak `cumsum`.
- Element, który nie jest liczbą całkowitą, daje TypeError, a powtórzona oś i oś poza zakresem ValueError, w forwardzie. Liczby, None i krotki, które działały na obu urządzeniach, bez zmian, także dla tensora 0-d.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. Tabela metod `Tensor`, które wołają `ops` (ustal listę z tensor.py): wynik i gradient równe funkcji z `ops`, z wartościami domyślnymi i z każdym argumentem opcjonalnym. `var` także wobec `torch.var(correction=0)`.
2. Typy osi z kontraktu × CPU i `gpu`: wynik i gradient równe przypadkowi z krotką, a krotka zgodna z torch albo ze wzorem. Rozszerz tabele z F5.1 (`_device_kinds`, `_wrong_cases`) zamiast pisać nowe.
3. Zmiana listy albo tablicy 0-d między forwardem a `backward` nie zmienia gradientu. Usuń ograniczenia urządzeń z `_sequence_cases` (`_CUPY_ONLY`, `flip`) i popraw komentarz.
4. Błędne argumenty i kilka osi w `argmax` i `argmin`: ten sam typ błędu na CPU i GPU.
Kontrola czułości: `var` bez `axis` albo bez `keepdims`, zamiana osi pominięta osobno w każdej z siedmiu operacji, surowa oś w backwardzie `log_softmax` (`_count_ties`), `renorm` i `flip`, `argmax` przyjmujący krotkę jednoelementową.

COMMIT 2 — naprawa według kontraktu. Uzupełnij docstringi: typy osi i wyjątki jak w redukcjach po F5.1, a w `flip` opisany argument to `axis`, nie `axes`. Usunięcie `eps` z `Tensor.var` opisz w D-143.
Na końcu `pytest`, `pytest -m "slow and not gpu and not network"` (znany błąd: K-656), `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Jeśli jest pod, także pełne `pytest -m gpu` (AGENTS.md §4.1), którego F5.1 nie uruchomiło.
```

##### F5.1-C — przegląd krzyżowy F5.1 i F5.1a (zalecany)

**Agent · effort:** Codex · high

```text
Przegląd krzyżowy zadań F5.1 i F5.1a na gałęzi rework: osie jako listy i tablice, `roll`, hook etykiet w `nll_loss` i metody `Tensor` (K-653, K-654, K-655, K-675, K-676, K-677, K-678, D-142, D-143). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompty F5.1 i F5.1a. Zakres: commity z `git log --oneline --grep="^F5.1:"` i `git log --oneline --grep="^F5.1a:"`.

Oprócz punktów szablonu sprawdź:
1. Pozostałe operacje rdzenia, które przyjmują oś, kształt albo przesunięcie i czytają argument w backwardzie: czy lista i tablica działają albo dają błąd w forwardzie, na CPU i GPU.
2. Losowe osie i kształty (także `keepdims`, osie ujemne, tensor 0-d) wobec torch, wynik i gradient.
3. Hooki aktywacji `target` w `nll_loss` i `cross_entropy`: liczba wywołań, także z `checkpoint` i pod `no_grad()`.
4. Diff testów w commitach naprawy: tylko zdjęte markery xfail.
5. Metody `Tensor` z argumentami pozycyjnymi i nazwanymi wobec `ops`, także na tensorze 0-d, pod `no_grad()` i w `autocast`. K-679 (`reshape`) i K-680 (`all`, `any`) są znane i naprawia je F5.2, więc ich nie zgłaszaj ponownie.
```

#### F5.1b — pojedyncza oś, `True` i `False` jako oś, ułamkowe powtórzenia (T+N)

**Agent · effort:** Claude Code · high

```text
Zadanie F5.1b (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md sekcję „Przegląd F5.1-C”, D-142, D-143, D-145, K-681, K-682, K-683 i Z-190.
Zakres testów: tests/core/ (test_ops_b.py, test_ops_memory.py, tensor/test_tensor_operators.py). Zakres naprawy: lunarlearn/core/tensor/ops.py.

K-682: `_integers` przyjmuje `True` i `False`, bo `operator.index(True)` zwraca 1. `x.sum(True)` po cichu redukuje oś 1. Na CPU to skutek F5.1, wcześniej NumPy zgłaszał TypeError.
K-681: `stack`, `sort`, `gather`, `tril` (`k`), `concatenate` i `repeat` czytają oś w backwardzie bez zamiany na liczbę. Tablica 0-d zmieniona przed `backward` daje zły gradient albo błąd dopiero w `backward`, a na GPU część typów pada tam także bez zmiany.
`flatten` i `split` zmieniają tablicę użytkownika (`+=`, `%=`).
K-683: `repeat` po cichu obcina ułamkowe liczby powtórzeń.

Kontrakt (D-145):
- `True` i `False` (Python), także w liście i krotce, dają TypeError z nazwą argumentu we wszystkich operacjach, które wołają `_integers`, oraz w operacjach z następnego punktu i w `scatter`. Tablice bool i `np.bool_` są już odrzucane.
- `axis` w `stack`, `concatenate`, `repeat` i `split`, `dim` w `sort` i `gather`, `k` w `tril` oraz `start_dim` i `end_dim` w `flatten` to jedna liczba całkowita: Pythona, NumPy albo tablica 0-d (NumPy, CuPy), tak samo na CPU i GPU.
  Zamiana na liczbę Pythona następuje na początku forwardu. Krotka, lista, tablica jednowymiarowa, ułamek (także 0.0) i napis dają TypeError w forwardzie. `None` działa tam, gdzie działało (`concatenate`, `repeat`, `gather`).
- Zamianę robi `_integers`. Sprawdzenie, że oś jest jedna, ma być w jednym miejscu, wspólnym z `argmax` i `argmin`.
- `repeats` w `repeat`: element, który nie jest liczbą całkowitą, daje TypeError na CPU i GPU. Reguła kopiowania z K-649 zostaje: jedna kopia listy albo tablicy z gradientem i żadnej bez (`test_repeats_are_copied_only_for_backward`).
- Nazwy, sygnatury i wyniki dla liczb Pythona bez zmian. `x.transpose((1, 0))` nie należy do zadania, naprawia je F5.2 (D-146).

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. K-682: `True`, `[True, False]` i `(True, False)` w `_WRONG_AXES` i `_WRONG_SHIFTS`, dla każdej operacji z tych tabel i dla `argmax`, `argmin`, `cumsum`. Dodaj też metody `Tensor`: `x.sum(True)` i `x.max(True)`.
2. K-681: osiem operacji × liczba NumPy, tablica NumPy 0-d i CuPy 0-d (`gpu`), oś dodatnia i ujemna: wynik i gradient równe przypadkowi z liczbą Pythona, a on zgodny z torch. Zmiana tablicy między forwardem a `backward` nie zmienia gradientu
   (rozszerz `_NUMBERS`), a operacja nie zmienia tablicy użytkownika. Błędne typy z kontraktu dają TypeError w forwardzie, a oś poza zakresem błąd w forwardzie, tak samo na CPU i GPU.
3. K-683: `1.5`, `[1.5, 2.7]`, tablica float i bool dają TypeError.
4. `test_method_matches_the_operation` nie porównuje kształtów, a `assert_array_equal` rozgłasza `()` wobec `(1, 1, 1)`. Dopisz porównanie kształtu wyniku i gradientu.
Kontrola czułości: przyjęte `True` (osobno liczba i element listy), zamiana pominięta osobno w każdej z ośmiu operacji, surowa oś w backwardzie `stack`, `sort`, `gather` i `tril`, jedna oś przyjmująca krotkę jednoelementową, `repeats` bez kontroli typu.

COMMIT 2 — naprawa według kontraktu. Uzupełnij docstringi: przyjmowane typy i wyjątki, jak po F5.1a. Wdrożenie dopisz do D-145.
Na końcu `pytest -n 4 --dist loadfile`, `pytest -m "slow and not gpu and not network"` (znany błąd: K-656), `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Jeśli jest pod, także pełne `pytest -m gpu` (AGENTS.md §4.1), którego nie uruchomiono od F5.1.
```

##### F5.1b-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Codex · high

```text
Przegląd krzyżowy zadania F5.1b na gałęzi rework: pojedyncza oś, `True` i `False` jako oś, ułamkowe `repeats` (K-681, K-682, K-683, D-145). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompt F5.1b. Zakres: commity z `git log --oneline --grep="^F5.1b:"`.

Oprócz punktów szablonu sprawdź:
1. Każda operacja w `ops.py`, która czyta oś, kształt, przesunięcie albo liczbę w backwardzie, na CPU i GPU: liczba NumPy, tablica 0-d zmieniona przed `backward`, `True`. Wynik w tabeli operacja → zachowanie.
2. Losowe osie i kształty ośmiu operacji wobec torch, wynik i gradient, także `gather` i `concatenate` z `None`.
3. Wywołania tych operacji w `lunarlearn/` (warstwy, transformery, `ml`): żadne nie podaje typu, który teraz jest odrzucany.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F5.2 — zaległości F4 w `Trainer` (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F5.2 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md D-134, D-136, D-140, D-144, D-145, D-146, D-148, D-149, sekcję „Przegląd F5.1b-C”, K-647, K-656, K-657, K-679, K-680, K-684, K-685, K-686, K-687, K-688, Z-160, Z-167, Z-183, Z-189, Z-192 i Z-193.
Zakres testów: tests/train/ (test_trainer.py, test_freezemanager.py, gradient_processor), tests/nn/deepsupervision/test_deepsupervision.py, testy `checkpoint` z F4.9a, tests/examples/test_cnn_cifar10.py, a dla commitów 3 i 4 tests/core/tensor/test_tensor_operators.py, tests/core/test_ops_b.py i tests/core/test_ops_memory.py.
Zakres naprawy: lunarlearn/train/trainer.py, lunarlearn/train/gradient_processor/gradient_processor.py, examples/02_cnn_cifar10.py, a dla commita 3 lunarlearn/core/tensor/tensor.py i lunarlearn/core/tensor/ops.py (tylko `_expand_dims_impl`, `_split_impl` i docstringi `expand_dims`, `unsqueeze`, `split`).
Dla commita 4 lunarlearn/core/tensor/ops.py (operacje wymienione w K-686, K-687 i K-688 oraz ich docstringi) i `upsample` w lunarlearn/core/tensor/utils.py.

K-656: `Trainer._initialize_lazy_layers` tworzy wagi leniwych warstw, a potem przywraca stan RNG sprzed ich utworzenia. Następne losowania powtarzają te same liczby: wagi pierwszej głowicy DeepSupervision są przeskalowaną kopią
wag pierwszej warstwy (korelacja 1,0). Skutek uboczny: wolny test `test_overfit_batch` pada od F4.8a (`39c6053`), bo zmienił się punkt startu.
K-657: `Trainer` rejestruje `optimizer.scheduler` tylko w konstruktorze. Scheduler przypisany później jest po cichu ignorowany, a LR się nie zmienia.
K-647: `GradientProcessor` używa modułu bieżącego backendu zamiast modułu gradientu, więc model z parametrami na CPU i GPU pada przy `accumulation_steps > 1` (TypeError) i przy szumie gradientu.
Z-183: przykład 02 rejestruje CosineAnnealing przez `trainer.scheduler_manager.register(...)`, bez właściciela, więc `ModelCheckpoint` i `Trainer.state_dict` zgłaszają ValueError.
K-679: `Tensor.reshape` rozpoznaje liczby przez `isinstance(shape[0], int)`, więc `x.reshape(np.int64(6), 1)` po cichu zwraca kształt (6,) zamiast (6, 1).
K-680: `Tensor.all` i `Tensor.any` przyjmują listę i tablicę osi tylko na GPU.
K-684: `expand_dims(x, True)` i `unsqueeze(x, True)` działają jak oś 1, a tablica jednowymiarowa i tablica CuPy 0-d dają TypeError, choć lista działa.
K-685: `split(x, 2.7)` po cichu daje 2 części, a `split(x, True)` jedną.
K-686: `norm` (`ord`), `renorm` (`p`), `log_softmax` (`epsilon`), `elu` (`alpha`) i `focal` (`gamma`) czytają liczbę jeszcze raz w backwardzie. Tablica 0-d zmieniona przed `backward` daje zły gradient bez błędu.
K-687: tablice 0-d w liście albo krotce `repeats` i jako granice `x[a:b]` zostają własnością użytkownika. Ich zmiana przed `backward` daje zły gradient bez błędu albo błąd w `backward`.
K-688: `True` w `tile`, `pad`, `transpose` i `upsample` działa różnie na CPU i GPU, a część błędów pada dopiero w `backward`.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. K-656 (D-140), CPU i `gpu`: model `Sequential` z leniwymi warstwami i dwiema głowicami DeepSupervision. Po `on_train_start` i pierwszym kroku z LR 0 żadna para macierzy wag (po odjęciu średniej i podzieleniu przez odchylenie, wspólny początek
   spłaszczonych tablic) nie jest równa. Liczby pierwszego `Dropout` i tasowania nie powtarzają liczb użytych do wag. Dwa przebiegi z tym samym ziarnem dają bitowo te same wagi, a z różnymi ziarnami różne.
   `test_preview_preserves_shuffle` i pozostałe testy podglądu z F4.8a zostają bez zmian i muszą przechodzić.
2. `test_overfit_batch`: właściciel zgodził się zmienić ten test (D-140), bo zależy od ziarna. W próbie F4.11 na 6 ziarnach próg 0,15 przechodziło 4–5, tak samo przed F4.8a. Uodpornij go przygotowaniem (szersze warstwy, więcej kroków albo inny LR),
   a nie progiem: próg 0,15 zostaje. W raporcie podaj wynik dla co najmniej 10 ziaren przed zmianą i po niej, na obecnym kodzie i na kopii z poprawką K-656. Wszystkie mają przechodzić.
3. K-657: `optimizer.scheduler` przypisany po `Trainer(...)`, a przed `train()`, daje te same LR co przypisany wcześniej. To samo dla schedulera warstwy i parametru. Podmiana schedulera między dwoma `train()`: działa tylko nowy.
   Ten sam scheduler nie robi dwóch kroków na epokę. Zapis stanu i wznowienie z takim schedulerem działają.
4. K-647 (`gpu`): model z jedną warstwą na CPU i drugą na GPU, `accumulation_steps=2` i `grad_noise_std > 0`: gradient po `process` równy średniej liczonej w teście, na urządzeniu parametru. Szum: tylko dtype, urządzenie i niezerowa zmiana.
5. Z-160: kara ustawiona między forwardem a `backward` na warstwie w zagnieżdżonym `checkpoint` (`checkpoint(lambda t: checkpoint(layer, t) * 2, x)`) nie daje błędu ani kary po `backward`, a gradient jest jak bez niej.
   Ta sama kara ustawiona przed forwardem daje NotImplementedError w forwardzie (D-136).
6. Przykład 02 z `ModelCheckpoint` na danych sztucznych (jak w obecnym teście przykładu): zapis działa, a LR w historii jest taki jak przed zmianą przykładu.
Kontrola czułości: przywrócenie RNG przed tworzeniem wag bez osobnego ziarna, stałe ziarno wag niezależne od `set_seed`, brak przywrócenia RNG po podglądzie, scheduler rejestrowany dwa razy, stary scheduler nadal aktywny po podmianie,
średnia liczona modułem bieżącego backendu, `_recomputing_checkpoint()` zwracające False przy zagnieżdżeniu.

COMMIT 2 — naprawa.
- K-656 według D-140: po pobraniu partii podglądu wylosuj z bieżącego strumienia jedno ziarno pochodne, ustaw je na czas forwardu tworzącego wagi, a potem przywróć pełny stan RNG (NumPy, `SEED` i stan CuPy) jak dotąd. Sprawdź na GPU, że odczyt stanu
  (`_rng_state` ustawia nowe ziarno CuPy, D13 planu F4.3) nie zmienia wyniku między przebiegami. Opisz to w docstringu `train`. Na kopii z taką zmianą przeszło 1088 szybkich testów CPU `tests/train`, `deepsupervision` i `LRFinder` (F4.11).
- K-657: `train()` na początku synchronizuje schedulery optymalizatora, warstw i parametrów z ich właścicielami. Schedulery dodane ręcznie przez `scheduler_manager.register` zostają.
- K-647: moduł tablic z gradientu każdego parametru (`backend.get_array_module(p.grad)`) w średniej, szumie i statystykach normy.
- Przykład 02: `optimizer.scheduler = CosineAnnealing(...)` przed utworzeniem `Trainer`. Sprawdź tak samo przykłady 01 i 03.

COMMIT 3 — metody `Tensor` (Z-189, D-144, D-146) i typy argumentów `expand_dims`, `unsqueeze` i `split` (Z-192, D-148), testy i naprawa razem. Najpierw napisz testy i sprawdź, że na kodzie sprzed naprawy padają. Wynik podaj w raporcie.
- K-679: dopisz do tabeli `_method_cases` wywołania `reshape` z liczbami NumPy, także na pierwszym albo tylko na dalszym miejscu, i `reshape()` tensora 0-d. Wynik i gradient jak `ops.reshape` z krotką.
  Naprawa: jeden argument przekaż do `ops.reshape` bez zmian, a kilka argumentów jako krotkę.
- K-680, CPU i `gpu`: `all` i `any` z liczbą, listą, krotką, tablicą NumPy i CuPy, z `keepdims` i bez, wobec `np.all` i `np.any` z krotką. Błędne osie dają TypeError albo ValueError jak w D-142. Naprawa: `ops._reduction_axis`, bez drugiego pomocnika.
- D-146: `x.transpose((1, 2, 0))` i `x.transpose([1, 2, 0])` działają jak `x.transpose(1, 2, 0)`. Dopisz do `_method_cases` krotkę, listę, osie ujemne i `transpose(())` tensora 0-d. Wynik i gradient jak `ops.transpose` z krotką, a ona wobec `torch.permute`.
  `x.transpose()` dalej odwraca kolejność osi, a `x.transpose(0)` tensora 1-D działa jak dotąd. Zła liczba osi, powtórzona oś i dwie krotki dają błąd w forwardzie. Naprawa: jeden argument, który jest krotką albo listą, przekaż do `ops.transpose` bez rozpakowania.
- K-684, CPU i `gpu`: `expand_dims` i `unsqueeze` z liczbą NumPy, tablicą 0-d, listą, krotką i tablicą jednowymiarową (NumPy, CuPy), oś dodatnia i ujemna: wynik i gradient jak z liczbą albo krotką Pythona, a ta wobec `torch.unsqueeze`.
  `True`, `False`, `[True, False]`, ułamek (także 0.0) i napis dają TypeError z nazwą `axis`. Typy osi możesz dopisać do `_INTEGER_CALLS`. Tabele `_WRONG_AXES` i `_NUMBER_OPS` nie pasują wprost: oś jest liczona w kształcie wyniku,
  więc 3 i -4 są dla trzech wymiarów poprawne, a krotka jest dozwolona. Naprawa: `_integers(axis, "axis")` w `_expand_dims_impl` zamiast zamiany listy na krotkę.
- K-685, CPU i `gpu`: `sections` jako ułamek, `True`, napis, lista z ułamkiem albo `True`, tablica float i bool daje TypeError z nazwą `sections` (wartości jak w `_WRONG_REPEATS`). Liczba, lista, krotka i jednowymiarowa tablica NumPy liczb całkowitych działają jak dotąd (tablica NumPy 0-d tylko na CPU, a CuPy daje TypeError: tego nie zmieniaj),
  wobec `torch.tensor_split`. Naprawa: `_check_integers(sections, "sections")` w `_split_impl`.
Kontrola czułości: pominięte `_integers` w `_expand_dims_impl`, pominięte `_check_integers` w `_split_impl`, powrót do `isinstance(shape[0], int)`, pominięta zamiana osi osobno w `all` i `any`, `transpose` bez obsługi krotki i bez obsługi listy. Uzupełnij docstringi czterech metod i trzech operacji.

COMMIT 4 — liczby i tablice 0-d czytane w backwardzie, `True` w czterech operacjach (Z-193, D-149), testy i naprawa razem, po commicie 3. Najpierw napisz testy i sprawdź, że na kodzie sprzed naprawy padają. Wynik podaj w raporcie.
- K-686, CPU i `gpu`: pięć argumentów jako liczba Pythona, liczba NumPy i tablica 0-d (NumPy, CuPy): wynik i gradient jak z liczbą Pythona, a ta wobec torch albo gradientu numerycznego. Zmiana tablicy przed `backward` nie zmienia gradientu (dopisz do `_NUMBERS`
  albo osobnej tabeli: wartości 0 i 1 z tego testu nie pasują do każdego argumentu). `norm` i `renorm` sprawdź dla przejść między 1, 2, 3 i `inf`, a `log_softmax` dla `epsilon` większego od zera zmienionego na 0, bo backward ma dla nich osobne gałęzie.
  `alpha` w `elu` i `gamma` w `focal` jako tablica z wymiarami (np. jedna wartość na kolumnę) działają dziś i mają działać dalej, także po zmianie tablicy przed `backward`.
  Naprawa: na początku forwardu tablica 0-d → liczba Pythona (`.item()`), w jednym pomocniku. Tablicę z wymiarami skopiuj tylko wtedy, gdy powstaje gradient. Nie używaj `_integer`: te liczby mogą być ułamkami.
- K-687 (a), CPU i `gpu`: `repeats` jako lista i krotka z tablicami 0-d. Zamiana dwóch wartości miejscami (ta sama suma) i zmiana sumy przed `backward` nie zmieniają gradientu. Typy przyjmowane w forwardzie zostają takie same z gradientem i bez niego.
  Reguła K-649 zostaje: `test_repeats_are_copied_only_for_backward` wymaga dokładnie jednego `.copy()` listy z gradientem i żadnego bez, a testów nie zmieniasz.
- K-687 (b), CPU i `gpu`: granice i krok `slice` jako tablice 0-d (NumPy, CuPy), także wewnątrz krotki indeksów. Przesunięcie obu granic o 1 przed `backward` nie zmienia gradientu. Naprawa w `_slice_index`: tablicę zamień na liczbę Pythona, a pozostałych granic nie ruszaj.
- K-688, CPU i `gpu`: `True` i `False` jako `reps` w `tile`, `pad_width` w `pad` i `axes` w `transpose`, także jako element listy, krotki, listy zagnieżdżonej w `pad` i jako tablica bool, dają TypeError w forwardzie z nazwą argumentu. `True` jako `scale_factor` w `upsample` daje ValueError, jak już teraz `np.True_` i `2.0`.
  `tile` z tablicą CuPy 0-d nie może padać dopiero w `backward`. Typy, które dziś działają na danym urządzeniu, zostają: `pad_width` jako liczba, para, lista zagnieżdżona i tablica NumPy, `reps` jako liczba, krotka, lista, `range` i tablica NumPy, `axes` jako krotka, lista, tablica NumPy, osie ujemne i `None`.
  Uwaga: `_check_integers` nie schodzi w listy zagnieżdżone, więc w `pad` sprawdź każdy poziom. Metody `Tensor.transpose` i `Tensor.reshape` z commita 3 działają bez zmian.
Kontrola czułości: pominięta zamiana osobno w każdym z pięciu argumentów K-686, brak kopii `alpha` i `gamma` jako tablicy z wymiarami, płytka kopia listy `repeats`, krotka `repeats` bez zamiany, pominięta zamiana początku, końca i kroku wycinka (osobno), pominięta kontrola `True` osobno w czterech operacjach i w liście zagnieżdżonej `pad`.
Zmierz `x[1:]`, `transpose`, `pad` i `elu` na małym tensorze przed i po (CPU), bo te operacje woła prawie każdy model. Wynik zapisz w STATUS.md. Uzupełnij docstringi zmienionych operacji.
Na końcu `pytest`, `pytest -m "slow and not gpu and not network"` (0 failed, F4.11: 1 failed), `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests examples`. Wdrożenie dopisz do D-134, D-140 i D-149.
W raporcie przypomnij właścicielowi, że po F5.2-C może polecić merge `rework` → `main` (D-141).
```

##### F5.2-C — przegląd krzyżowy (zalecany, razem z zaległym F4.8a-C)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F5.2 na gałęzi rework: losowanie wag, schedulery, `GradientProcessor` i przykład 02 (K-647, K-656, K-657, Z-160, Z-183, D-140), metody `Tensor.reshape`, `transpose`, `all` i `any` (K-679, K-680, D-144, D-146), typy argumentów `expand_dims`, `unsqueeze` i `split` (K-684, K-685, D-148), liczby i tablice 0-d czytane w backwardzie oraz `True` w `tile`, `pad`, `transpose` i `upsample` (K-686, K-687, K-688, D-149), oraz zaległy przegląd F4.8a (K-634–K-636, D-134). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6, prompt F5.2 i prompt F4.8a (docs/archive/F4.md).
Zakres: commity z `git log --oneline --grep="^F5.2:"` i `git log --oneline --grep="^F4.8a:"`.

Oprócz punktów szablonu sprawdź:
1. Podgląd pierwszej partii z `DataLoader` z tasowaniem, augmentacją i `drop_last`, z generatorem i z modelem zawierającym BatchNorm, Dropout i `CheckpointBlock`: kolejność partii, statystyki i liczba kroków jak przy modelu
   zainicjalizowanym jawnie, na CPU i GPU. Wagi, maski i tasowanie nie powtarzają tych samych liczb.
2. Wznowienie z pliku po epoce 1 na CPU i GPU: wagi jak w przebiegu bez przerwy (kryterium F4, wynik F4.11 w STATUS.md).
3. Losowe harmonogramy zamrażania z `clip_norm`, `centralize`, szumem i AMP wobec pętli torch z `requires_grad_(False)`. Losowe zestawy granic polityk wobec odczytu D-134, także kilka polityk na tym samym celu.
4. Schedulery: optymalizator, warstwa, parametr, głowica DeepSupervision i ręczna rejestracja naraz, dwa kolejne `train()`, zapis i odczyt.
5. `test_overfit_batch` na własnych 10 ziarnach. Próg 0,15 bez zmian.
6. Uruchom `pytest -m "slow and not gpu and not network"`. Diff testów w commicie naprawy: tylko zdjęte markery xfail. Wyjątek to commity 3 i 4 (metody `Tensor` i operacje z `ops.py`), które mają testy i naprawę razem: sprawdź, że te testy padają na kodzie sprzed nich.
7. Powtórz tabelę operacja → zachowanie z sekcji „Przegląd F5.1b-C” w STATUS.md: liczba NumPy, tablica 0-d zmieniona przed `backward` i `True`, na CPU i GPU. Żaden wiersz nie może dawać złego gradientu bez błędu.
Znane i rozstrzygnięte w D-150, nie zgłaszaj ponownie: na CPU dwa leniwe modele trenowane po kolei bez żadnego losowania mają te same wagi (K-689, zachowanie zamierzone), a na GPU ułamkowa granica wycinka jest obcinana (K-690, szkic F8 w §4).
Na końcu napisz właścicielowi, czy stan `rework` nadaje się do merge do `main` (D-141). Sam nie wykonuj merge.
```

#### F5.2a — schedulery w trakcie `train()`, `epsilon` i granice wycinka (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F5.2a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md sekcję „Przegląd F5.2-C i F4.8a-C”, D-140, D-149, D-150, D-151, K-690, K-691, K-692, K-693 i Z-196.
Zakres testów: tests/train/test_trainer_schedulers.py, tests/nn/deepsupervision/test_deepsupervision.py, tests/core/test_ops_memory.py.
Zakres naprawy: lunarlearn/train/trainer.py, lunarlearn/train/scheduler_manager/scheduler_manager.py, a w lunarlearn/core/tensor/ops.py tylko `_log_softmax_impl`, `_slice_index` i docstringi `log_softmax`, `cross_entropy` i `slice`.

K-692: scheduler przypisany w `on_train_start` albo `on_epoch_start` jest ignorowany do końca `train()`, ale `state_dict()` go rejestruje. LR zależy więc od tego, czy działa `ModelCheckpoint`.
K-693: scheduler na warstwie albo parametrze wewnątrz głowicy DeepSupervision jest po cichu ignorowany, bo menedżer zbiera z głowic tylko `AuxiliaryClassifier.scheduler`.
K-691: `epsilon` w `log_softmax` (i w `cross_entropy`) jako tablica jednoelementowa z wymiarem, np. `(1,)`, jest czytany drugi raz w backwardzie. Zmiana na 0 przed `backward` daje zły gradient bez błędu.
K-690: na GPU ułamkowa granica wycinka jest obcinana: `x[1.7:]` działa jak `x[1:]`, a na CPU daje TypeError.

Kontrakt (D-151):
- `Trainer` synchronizuje schedulery w każdej epoce po hookach i callbackach `on_epoch_start`, a przed krokiem schedulerów. Scheduler przypisany albo podmieniony w `on_train_start` lub `on_epoch_start` działa od tej epoki, a przypisany później (np. w `on_batch_end` albo `on_epoch_end`) od następnej.
  Zapis stanu nie zmienia przebiegu treningu. Synchronizacja w konstruktorze, na początku `train()` i w `state_dict()` zostaje. Schedulery dodane przez `scheduler_manager.register` zostają, a każdy scheduler robi najwyżej jeden krok na epokę.
- Schedulery warstw i parametrów głowic działają tak samo jak w głównym modelu, także zapis i odczyt.
- `epsilon` jako tablica z wymiarami jest kopiowany tylko wtedy, gdy powstaje gradient. Przyjmowane typy bez zmian.
- Granice i krok wycinka: ułamek (`1.7`, `1.0`, `np.float64`) i `np.True_` dają TypeError na GPU, jak na CPU. Liczby całkowite Pythona i NumPy, `None`, `True` i `False` Pythona oraz tablice 0-d bez zmian.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. K-692: optymalizator, warstwa i parametr × przypisanie w `on_train_start`, `on_epoch_start` i `on_epoch_end` × z `ModelCheckpoint` i bez niego: LR każdej epoki wyliczone ze wzoru schedulera i takie same w obu przebiegach. Także parametr leniwej warstwy w `on_train_start`,
   podmiana schedulera w trakcie `train()` (stary przestaje działać), ręczna rejestracja i scheduler kroku (`mode="step"`). Wznowienie z pliku zapisanego po takiej epoce daje wagi bitowo jak przebieg bez przerwy.
2. K-693: scheduler na warstwie i na parametrze głowicy: `lr_scale` w każdej epoce ze wzoru, wagi głowicy jak w pętli torch z tym samym LR, zapis i odczyt. Głowica współdzielona z drugą głowicą nie robi dwóch kroków na epokę.
3. K-691, CPU i `gpu`: `epsilon` kształtu `(1,)` i `(1, 1)` w `log_softmax` i `cross_entropy`, zmieniony z dodatniego na 0 i z 0 na dodatni przed `backward`: gradient jak z liczbą Pythona, a ten wobec torch.
4. K-690, CPU i `gpu`: `start`, `stop` i `step` jako `1.7`, `1.0`, `np.float64(1.7)` i `np.True_` dają TypeError, także wewnątrz krotki indeksów. Typy z kontraktu, które działają, dają wynik i gradient jak `x[a:b]` z liczbami Pythona.
Kontrola czułości: brak synchronizacji w epoce, synchronizacja przed hookami `on_epoch_start` zamiast po nich, scheduler zarejestrowany dwa razy, głowice bez warstw, głowice bez parametrów, `epsilon` bez kopii, kontrola granic pominięta osobno w `start`, `stop` i `step`.

COMMIT 2 — naprawa według kontraktu.
- K-692: `self._sync_schedulers()` po `self._run_hooks("on_epoch_start", ...)`. Sprawdzone na kopii w F5.2-C (1097 szybkich testów CPU `tests/train`, `deepsupervision` i `examples` przeszło).
- K-693: `auto_register_deep_supervision` zbiera schedulery warstw i parametrów głowic tak jak metody dla modelu, bez kopiowania pętli.
- K-691: `_own_coefficient(epsilon, _tracks_grad(a))`. Sprawdzone na kopii w F5.2-C.
- K-690: kontrola typu granic w `_slice_index`, wspólna dla liczb i tablic. Zmierz `x[1:]` i `x[:, 1:3]` na małym tensorze przed i po (CPU), bo kontrola działa przy każdym wycinku. Wynik zapisz w STATUS.md.
- Docstring `Trainer.train`: od której epoki działa scheduler przypisany w trakcie treningu oraz to, że na GPU podgląd partii (leniwe warstwy) nadaje CuPy nowe ziarno, więc kolejność partii różni się od modelu zainicjalizowanego jawnie po tym samym `set_seed()`.
  Docstring `state_dict` opisuje zachowanie z K-692: popraw go.
Na końcu `pytest -n 4 --dist loadfile`, `pytest -m "slow and not gpu and not network"`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Jeśli jest pod, także pełne `pytest -m gpu` (AGENTS.md §4.1), którego nie uruchomiono od F5.1. Wdrożenie dopisz do D-150 i D-151.
```

##### F5.2a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F5.2a na gałęzi rework: schedulery przypisane w trakcie `train()` i wewnątrz głowic, `epsilon` w `log_softmax`, granice wycinka (K-690, K-691, K-692, K-693, D-150, D-151). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompt F5.2a. Zakres: commity z `git log --oneline --grep="^F5.2a:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe przypisania, podmiany i usunięcia schedulerów (optymalizator, warstwa, parametr, głowica, warstwa i parametr głowicy, ręczna rejestracja) w każdym hooku, w 2–3 kolejnych `train()`: każdy scheduler robi krok w tych epokach, które wynikają z D-151. LR i wagi są bitowo takie same z `ModelCheckpoint` i bez niego.
2. Zapis i wznowienie w nowym procesie z takimi schedulerami, CPU i GPU.
3. Każda granica wycinka z kontraktu na CPU i GPU, także z krokiem ujemnym, `None`, elipsą i indeksem tablicowym obok wycinka. Wywołania w `lunarlearn/`: żadne nie podaje typu, który teraz jest odrzucany.
4. Powtórz pomiar `x[1:]` i `x[:, 1:3]`. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F5.3 — kontrakt `ml` i `preprocessing` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.3 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/base.py i ml/preprocessing/ → tests/ml/test_base.py, tests/ml/contract_checks.py (wspólne sprawdzenia dla całej fazy) i tests/ml/preprocessing/ (pliki jak w pakiecie, istniejący test_normalization.py zostaje).
Wyrocznia: `sklearn.preprocessing`, `sklearn.impute.SimpleImputer`, `sklearn.metrics` (`accuracy_score`, `r2_score`). Przeczytaj w docs/STATUS.md D-139, K-658, K-659 i K-660.

1. Kontrakt D-139 jako rejestr w tests/ml/contract_checks.py: wpis = klasa, argumenty, dane X i y, zadanie (regresja, klasyfikacja, klastry, transformacja). Jeden zestaw sprawdzeń dla każdego wpisu:
   a) ten sam wynik dla `Tensor`, tablicy NumPy i listy, a na GPU (`gpu`) także dla tablicy CuPy; wynik to `Tensor` na aktywnym backendzie, bez grafu, także gdy X ma `requires_grad=True`;
   b) X o kształcie (n,) działa jak (n, 1), y o kształcie (n, 1) jak (n,), a y (n, 2), różna liczba próbek, X trójwymiarowe, puste X, zła liczba cech w `predict` lub `transform` oraz NaN i inf dają ValueError;
   c) `predict` i `transform` przed `fit` dają RuntimeError; `Tensor` albo tablica CuPy na innym urządzeniu niż aktywny backend daje RuntimeError z podpowiedzią (`gpu`);
   d) klasyfikator: etykiety {0, 1}, {−1, 1}, {2, 5, 9} typu int32 i int64 oraz całkowite float: `classes_` posortowane, predykcje w typie etykiet (całkowite float → int64), etykiety ułamkowe → ValueError;
   e) `score` zwraca `float` Pythona równy `accuracy_score` albo `r2_score`; `fit_predict(X, y)` ignoruje y; numery klastrów są int64; `fit` nie zmienia danych wejściowych i zwraca `self`.
   W F5.3 rejestr obejmuje `preprocessing`. Następne zadania T dopisują swoje rodziny. Dla mixinów z base.py użyj w tests/ml/test_base.py małych klas testowych (stała predykcja), żeby testy nie zależały od estymatorów z dalszych zadań.
2. Skalery (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler): wszystkie argumenty, `inverse_transform`, atrybuty wobec scikit-learn. Stała kolumna: skala 1, a nowe dane przesunięte o 1 dają wynik jak w scikit-learn (K-660: dziś 1e6).
   Float32 z danymi przesuniętymi o 1e4.
3. Imputer: `mean`, `median`, `most_frequent`, `constant`, kolumna bez braków, kolumna z samymi brakami, `fit_transform` (K-660: brak metody).
4. OneHotEncoder i LabelEncoder: kategorie ujemne i z przerwami. Nieznana wartość poniżej, między i powyżej znanych daje ValueError (K-660: 3 → 5 po cichu, 99 → IndexError na CPU). LabelEncoder zwraca kody int64, a `inverse_transform` odtwarza etykiety.
5. PolynomialFeatures (stopnie 1–3, `include_bias`, `interaction_only`, kolejność kolumn jak w scikit-learn), Normalizer (wiersz zerowy) i Binarizer (wartość równa progowi).
Kontrola czułości: spłaszczanie y (n, 2), pominięte sprawdzenie liczby cech, `score` zwracający krotkę, skala stałej kolumny 1e-6, `searchsorted` bez sprawdzenia nieznanych, mediana bez pominięcia NaN, odwrócona kolejność kolumn w PolynomialFeatures,
`fit` zapisujący do tablicy użytkownika.
```

#### F5.3N — naprawa kontraktu `ml` i `preprocessing`

**Agent · effort:** Codex · high

```text
Zadanie F5.3N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-660, K-697, K-698, K-699 i K-700 oraz K-658 i K-659 w ml/base.py i ml/preprocessing/, razem ze wszystkimi xfailami z F5.3. Kontrakt: D-139, D-153 i prompt F5.3.
Zakres zmian: lunarlearn/ml/base.py i ml/preprocessing/. Przeczytaj też w docs/STATUS.md „F5.3” w §1 (uwagi dla F5.3N).
- Wyjątek od zasady „N nie rusza testów” (D-153): pierwszy commit `F5.3N:` dodaje tylko testy dwóch przyjętych zachowań LabelEncoder, z xfail strict i numerem K. Naprawa zdejmuje markery.
  (a) Ułamkowe etykiety w `fit` i `transform` dają ValueError (K-658). (b) `fit_transform` równa się `fit(y).transform(y)` (K-660): usuń `skip` z wpisu LabelEncoder w tests/ml/contract_checks.py.
- W ml/base.py powstają prywatne funkcje używane potem przez wszystkie rodziny: sprawdzenie X, sprawdzenie pary X i y, sprawdzenie dopasowania i liczby cech oraz `_encode_labels` (dziś pięć kopii w `*/utils.py`).
  Konwersja przez `ensure_tensor`, typ przez `backend.DTYPE` odczytany w funkcji (K-004). Jedno sprawdzenie skończoności na `fit` i na `predict` to jeden odczyt hosta: opisz to w komentarzu.
- `ClassifierMixin.score` i `RegressorMixin.score` zwracają `float`. `ClusterMixin.fit_predict(X, y=None)` ignoruje y.
- Kopie `_encode_labels` w `*/utils.py` zostaw. Usuwa je zadanie N danej rodziny, gdy przechodzi na wspólną wersję.
- Preprocessing: skala 1 dla stałej kolumny (rozpoznanej tak, by błąd zaokrągleń w float32 nie dawał małej skali), `fit_transform` w Imputer przez `TransformMixin`, ValueError dla nieznanej kategorii bez wyjścia poza tablicę, także na GPU.
  LabelEncoder też dostaje `fit_transform` z `TransformMixin`, a ułamkowe etykiety odrzuca przez wspólną `_encode_labels`. Normalizer i Binarizer zgłaszają RuntimeError przed `fit`, a `fit` zapamiętuje liczbę cech (D-153).
- K-700: jedna prywatna funkcja w ml/base.py liczy średnią kolumn w dwóch krokach, m0 + (X − m0).mean(axis=0), i użyje jej też F5.8N. W komentarzu wyjaśnij, skąd błąd: NumPy sumuje po osi 0 kolejno, bez sumowania parami.
  Wariancję licz z danych wyśrodkowanych. Sprawdź skryptem poza repo 200 tys. próbek N(1e4, 1) w float32 na CPU i GPU (dziś na CPU średnia myli się o 11,7, a skala wynosi 11,8 zamiast 1,0).
- K-697: `data_range_` i `max_abs_` opisują dane, więc zero zostaje zerem, a jedynka zastępuje tylko dzielnik. K-698: dzielnik 1 tylko dla normy zerowej z dokładnością do zaokrągleń, bez progu 1e-6. K-699: ValueError dla `feature_range` z min ≥ max i dla ułamkowego `degree`.
- Optymalizacja, osobny commit: PolynomialFeatures liczy każdy jednomian jako wcześniejszy jednomian razy jedna kolumna (`comb[:-1]` i `comb[-1]`) zamiast macierzy (n, d) na każdą cechę wyjściową
  (stopień 3, 10 cech: CPU 30 → 5 ms, GPU 242 → 14 ms). `powers_` i kolejność kolumn bez zmian. Imputer w `transform` wypełnia braki jednym `xp.where` (GPU 5,7 → 0,2 ms).
K-658 i K-659 zostają `częściowo naprawione` z listą rodzin, które przejdą na kontrakt w F5.4–F5.9.
```

##### F5.3N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F5.3 (testy) i F5.3N (naprawa) na gałęzi rework: kontrakt D-139 i `ml/preprocessing`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F5.3:"` i `git log --oneline --grep="^F5.3N:"`.

Oprócz punktów szablonu sprawdź:
1. Czy wspólne funkcje wystarczą wszystkim rodzinom z F5.4–F5.9 (etykiety klasyfikatorów, pary użytkownik–przedmiot w `recommender`, `partial_fit` w IncrementalPCA, LogisticRegression z grafem). Braki w kontrakcie zgłoś teraz jako propozycję zmiany D-139.
2. Losowe dane (skale 1e-3–1e6, float32 i float64, stałe kolumny, duże przesunięcia) wobec scikit-learn, także `inverse_transform`. K-700: float32 z 200 tys. próbek i przesunięciem 1e4 na CPU i GPU.
3. Liczba odczytów hosta w `fit` i `transform` na GPU.
4. Komunikaty błędów: podają wartość, oczekiwany kształt i sposób naprawy (AGENTS.md §6.2).
Znane i zaplanowane w F5.4N (D-154): K-701 (średnia dla milionów próbek w float32 na CPU) i K-702 (model na innym urządzeniu niż aktywny backend).
```

#### F5.4 — `linear` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.4 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/linear/ → tests/ml/linear/ i wpisy w tests/ml/contract_checks.py. Punkty 0 i 0a dotyczą lunarlearn/ml/base.py i ml/preprocessing/ → tests/ml/.
Wyrocznia: `sklearn.linear_model` (LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression). Przeczytaj w docs/STATUS.md D-139, D-154, D-155, D-156, K-426, K-661, K-662, K-663, K-701–K-708, K-711, K-712 i Z-051.

0. Osobny, pierwszy commit `F5.4:` dla ml/base.py (D-154), z xfail strict:
   a) K-701: StandardScaler w float32, 2 mln próbek N(1e4, 1) i 200 tys. próbek stałej kolumny 10000,1. `mean_` wobec NumPy w float64 z tolerancją jednej jednostki ostatniego miejsca przy 1e4 (2^-10), na CPU i GPU (`gpu`).
      Dziś na CPU błąd to 3,5 i 0,013, a na GPU testy przechodzą. Dla 2 mln próbek wystarczą 2 kolumny. Przypadek powyżej ok. 2 s oznacz `slow`.
   b) K-702: nowe sprawdzenie `gpu` w contract_checks.py: model po `fit` na CPU i użyty po `use_gpu()` oraz odwrotnie, z danymi jako lista. RuntimeError z podpowiedzią (`use_cpu()` albo `use_gpu()`, albo ponowny `fit`).
      Normalizer, Binarizer i PolynomialFeatures mają `skip` z powodem w komentarzu: ich stan to liczby Pythona, więc działają na obu urządzeniach. Osobny mały test sprawdza, że dają tam poprawny wynik.
      W tests/ml/test_contract_checks.py uzupełnij klasy wzorcowe i dodaj uszkodzoną klasę dla tego sprawdzenia.
0a. Drugi osobny commit `F5.4:` dla ml/base.py i ml/preprocessing/ (D-155), z xfail strict:
   a) K-703 (`gpu`): RobustScaler z X (n, 1) i (n,) wobec scikit-learn, n = 1, 2, 7, 50 i 1000, dwa `quantile_range`, stała kolumna. Dziś skala jest losowa, więc sprawdź, że xfail strict nie przechodzi przypadkiem: kilka przypadków w jednym teście. Na CPU ten sam test przechodzi.
      Przegląd `xp.percentile` w `lunarlearn/`: dziś używa go tylko RobustScaler.
   b) K-704: `scale_` StandardScaler w float32 dla 2 mln próbek N(0, 1) i N(1e4, 1) wobec NumPy w float64, błąd względny do 1e-6 (dziś na CPU 7e-4 i 1e-3, na GPU do 3e-6). Użyj tych samych danych co w punkcie 0 a), żeby nie tworzyć ich dwa razy.
   c) K-705: w float32 `score` i `fit_predict` przekazują do `predict` X z listy i tablicy NumPy bez zaokrąglenia 2^24 + 1 (mała klasa testowa, która zapamiętuje X).
   d) K-706: `fit_transform(X, y)` przekazuje y do `fit`, który go przyjmuje, a `fit_transform(X)` i `fit_transform(X, y=y)` działają jak dziś.
   e) K-707: StandardScaler w float32 dla danych rzędu 1e30, 1e20, 1e-22 i 1e-30 wobec scikit-learn w float64 na danych bez skali. K-711: `feature_range` z inf albo NaN oraz etykiety float od 2^63 dają ValueError,
      a komunikaty o złym `feature_range`, `quantile_range`, `norm` i `strategy` zawierają otrzymaną wartość.
   K-708 to tylko docstring, bez testu.
1. LinearRegression i RidgeRegression: `coef_`, `intercept_` i predykcje w float64, z biasem i bez, X (n,), diabetes i dane syntetyczne, kilka `alpha`. K-661: Ridge z domyślnym biasem pada na `I[0, 0] = 0`. Bias bez kary.
   Float32 z cechami przesuniętymi o 1e3: predykcje jak w float64 w tolerancji.
2. LassoRegression i ElasticNetRegression (K-661, K-662): cel jak w scikit-learn, 1/(2n)·‖y − Xw − b‖² + alpha·‖w‖₁, a dla ElasticNet alpha·(l1_ratio·‖w‖₁ + (1 − l1_ratio)/2·‖w‖²). Cechy nieśrodkowane (bias inny niż średnia y), bez biasu,
   zerowa kolumna, więcej cech niż próbek (porównaj predykcje i wartość celu), `alpha` od prawie 0 do wartości zerującej wszystkie wagi, `l1_ratio` 0, 0,5 i 1 (Lasso). Dokładne zera i warunki optymalności z podgradientu.
   K-662 jest zasłonięte przez K-661: sprawdź je na kopii z tymczasową poprawką.
3. LogisticRegression (K-663): cel jak w scikit-learn, średnia entropia + ‖W‖²/(2nC), bias bez kary. Dla dwóch klas współczynnik kary jest dwa razy większy, ‖W‖²/(nC), bo softmax z dwiema kolumnami i W = [−w/2, w/2] ma ‖W‖² = ‖w‖²/2;
   F4.11 potwierdziło to z `sklearn.linear_model.LogisticRegression` do 2e-8. Porównuj prawdopodobieństwa po zbieżności, dla 2 i 3 klas, kilku C i bez biasu. Cechy standaryzuj, a gdy trzeba, dobierz `optim` i `max_iter`.
   `tol` (nowy argument, D-139): zatrzymanie przed `max_iter` i atrybut `n_iter_`. Etykiety {2, 5} i {−1, 1} z rejestru kontraktu.
   K-712: `fit` wywołany w `backend.no_grad()` daje te same wagi co poza nim (dziś zostają zera, bez błędu). Jedna klasa w y: ValueError (D-156, dziś przechodzi), oznacz K-712.
4. K-426: co najmniej dwie iteracje dla wektora z `requires_grad=True` i dla macierzy obliczonej z innego tensora, na CPU i GPU (`gpu`). Gradient danych wejściowych zostaje `None`.
5. Z-051 (`gpu`): LogisticRegression z AMP. Skala rośnie według reguły skalera, a wynik po treningu jest jak bez AMP w tolerancji. Usunięcie `update_scale()` daje porażkę.
Kontrola czułości: średnia kolumn w jednym kroku (też na kopii `X.T`), `_check_fitted` bez sprawdzenia urządzenia, `percentile` z dwoma kwantylami naraz, wariancja sumowana po osi 0, kwantyle zaokrąglone do float32 przed odjęciem, X w `score` w typie backendu, y pominięte w `fit_transform`, `fit` bez włączonych gradientów, kara na biasie, `alpha` bez n, `alpha/2` zamiast `alpha`, brak centrowania X, zamienione człony l1 i l2, brak mnożnika 2 dla dwóch klas, cechy z grafem, brak `update_scale()`, `tol` porównany z wartością straty zamiast ze zmianą.
```

#### F5.4N — naprawa `linear`

**Agent · effort:** Codex · high

```text
Zadanie F5.4N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-426, K-661, K-662, K-663, K-701–K-708, K-711, K-712 w LogisticRegression, K-713, K-714, a K-658 i K-659 w ml/linear/, razem ze wszystkimi xfailami z F5.4. Kontrakt: D-139, D-154, D-155, D-156, D-157 i prompt F5.4. Przeczytaj w docs/STATUS.md „F5.4” w §1 (uwagi dla F5.4N). Zakres zmian: lunarlearn/ml/linear/, lunarlearn/ml/base.py i lunarlearn/ml/preprocessing/, w dwóch ostatnich tylko punkty poniżej.
- Osobny, pierwszy commit `F5.4N:` w ml/base.py (D-154):
  - K-701, `_column_mean`: oba kroki na kopii `X.T`, C = X.T.copy(), m0 = C.mean(axis=1), C −= m0[:, None], wynik m0 + C.mean(axis=1). Kolumna leży wtedy ciągle w pamięci i NumPy sumuje parami, więc błąd nie rośnie z liczbą próbek.
    Drugi krok zostaje: bez niego stała kolumna myli się o 2 jednostki ostatniego miejsca na CPU (200 tys.) i 84 na GPU (2 mln), a z nim błąd nie przekracza 0,5. Kopia zajmuje tyle pamięci co dziś X − m0. Odejmuj w miejscu tylko od kopii, nigdy od danych użytkownika.
    Zmierzone (obecnie → po): CPU 200 tys. × 20 17 → 32 ms, 2 mln × 4 82 → 31 ms, GTX 1060 4,0 → 1,7 i 9,8 → 2,5 ms. Wolniejszy przypadek na CPU jest przyjęty, bo to naprawa, a nie optymalizacja. Popraw docstring.
  - K-702, `_check_fitted`: jeśli atrybut z `fit` jest tablicą, `Tensor` albo `Parameter`, porównaj jego urządzenie z `backend.get_device()`. Różne: RuntimeError z nazwą klasy, oboma urządzeniami i podpowiedzią. Inne typy stanu nie mają urządzenia. Bez odczytu hosta.
- Drugi osobny commit `F5.4N:` w ml/base.py i ml/preprocessing/ (D-155). Wzory sprawdzone na kopii poza repo: wszystkie testy `tests/ml` przechodzą na CPU i GTX 1060.
  - K-703, RobustScaler: jedno `S = xp.sort(X, axis=0)` i własna interpolacja: pozycja p = q/100·(n − 1), wiersze ⌊p⌋ i ⌊p⌋ + 1. Kwantyle licz z różnic wobec mediany, `(S[i] − mediana)`, bo zaokrąglenie samych kwantyli do float32 psuje IQR przy dużym przesunięciu
    (`test_float32_with_offset[RobustScaler-2000]` wtedy pada). Medianę licz tak samo, względem S[0]. W komentarzu opisz błąd CuPy. Zmierzone `fit` 200 tys. × 20: CPU 202 → 101 ms, GTX 1060 45 → 22 ms.
  - K-704 i K-707, StandardScaler: wariancja na kopii C = X.T.copy(), jak w `_column_mean`: C −= średnia, C /= największy moduł kolumny (1 dla zera), e = C.mean(axis=1), var = (C²).mean(axis=1) − e², a odchylenie = moduł · sqrt(var).
    Dzielenie przed kwadratem zapobiega inf i zeru w float32. Największy moduł to max(max − średnia, średnia − min), a min i max są już potrzebne do rozpoznania stałej kolumny. Drugi krok średniej jest tu zbędny, bo wartości są małe.
    Zmierzone razem z K-701, `fit` 200 tys. × 20: CPU 60 → 79 ms, GTX 1060 13,5 → 9,0 ms, błąd skali dla 2 mln próbek 1e-3 → 6e-8. Wolniejszy przypadek na CPU jest przyjęty, bo to naprawa.
  - K-705: `_to_tensor(X)` zamiast `ensure_tensor(X)` w obu `score` i w `fit_predict`. Resztę K-705 (identyfikatory w `recommender`) robi F5.9.
  - K-706: `fit_transform(X, y=None, **fit_params)`, y trafia do `fit` tylko wtedy, gdy nie jest None. Klasy, których `fit` nie zna y, zgłaszają wtedy TypeError Pythona.
  - K-711: skończony `feature_range`, wartości w komunikatach, a w `_whole_numbers` etykiety o module od 2^63 dają ValueError w tym samym odczycie hosta co ułamki. K-708: docstring OneHotEncoder mówi, że kategorie ułamkowe trzeba podawać w tym samym typie w `fit` i `transform`.
  - `_check_same_length` dostaje nazwę argumentu (domyślnie „y”), bo F5.5 użyje jej dla `sample_weight`.
- `Tensor` nie ma przypisania do elementu (celowo, jak w K-648). W Ridge kara to alpha·I bez wyjątku dla biasu, bo po centrowaniu (K-713) układ nie zawiera biasu. Pętle współrzędnych w Lasso i ElasticNet prowadź na tablicach i opakuj wynik w `Tensor` na końcu.
- K-713, LinearRegression i Ridge (D-157): z biasem centruj X i y przez `_column_mean`, rozwiąż równania normalne dla wyśrodkowanych danych bez kolumny jedynek, a na końcu bias = średnia y − średnia x · w.
  Równania normalne zostają, bo pokazują wzór. W komentarzu wyjaśnij, skąd błąd: przy cechach przesuniętych o 1e3 XᵀX ma wartości rzędu n·1e6, a jego zaokrąglenia w float32 przekraczają wariancję cech. Próba na kopii: błąd predykcji 4,9 → 3e-4.
  Bez biasu danych nie wolno centrować. Opisz w docstringu obu klas ograniczenie: `fit_intercept=False`, float32 i cechy o średniej dużo większej od odchylenia dają niedokładne wagi, więc użyj biasu, wyśrodkuj dane albo ustaw float64. Nie zmieniaj solvera na `lstsq`.
  Centrowanie wydziel do jednej prywatnej funkcji dla LinearRegression, Ridge, Lasso i ElasticNet.
- Lasso i ElasticNet: centruj X i y, bias licz na końcu. Policz raz G = XᵀX i q = Xᵀy na aktywnym backendzie, przenieś je na host i prowadź pętlę współrzędnych w NumPy w float64: X_jᵀr bez cechy j to q_j − G_j·w + G_jj·w_j.
  Jedna współrzędna kosztuje wtedy O(d) zamiast O(n·d), a na GPU pętla nie uruchamia żadnego kernela. Jeden przebieg w próbie: CPU 0,64 → 0,18 ms, GPU 13,2 → 0,7 ms. Aktualizacja residuum na GPU nic nie dawała (13,6 ms),
  bo czas zajmuje uruchamianie kernela na współrzędną. Float64 na hoście służy szybkości małych kroków i nie zastępuje centrowania (D-139 pkt 7). Pamięć (d, d) opisz w docstringu. To część naprawy, bo pętla i tak powstaje od nowa.
- LogisticRegression: `classes_` i kodowanie etykiet ze wspólnej funkcji, dane odłączone od grafu przed zmianą kształtu, pętla w `backend.enabled_grad()` (K-712), ValueError dla jednej klasy, skala C i `tol` według D-139. `W` i `b` zostają parametrami optymalizatora, a `coef_` o kształcie (K, d) i `intercept_` (K,)
  opisz w docstringu, także dla dwóch klas, gdzie scikit-learn ma jeden wiersz.
- K-714, LogisticRegression: każdy `fit` zaczyna z nowym optymalizatorem `optim(lr)`, zapisanym w `self.optimizer`, bo dotychczasowy trzyma bufory i parametry z poprzednich dopasowań. Testu nie ma: sprawdź skryptem poza repo, że po dwóch `fit` z Adam `len(model.optimizer.state)` wynosi 2, a nie 4.
Zmiana skali `alpha` i `C` zmienia wyniki przy tych samych argumentach: opisz ją w docstringach i dopisz wdrożenie do D-139. Znajdź w repo użycia tych klas (examples/, docs/website) i zapisz w STATUS.md te, których dotyczy.
```

##### F5.4N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F5.4 (testy) i F5.4N (naprawa) na gałęzi rework: `ml/linear`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F5.4:"` i `git log --oneline --grep="^F5.4N:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe problemy (n < d, kolumny skorelowane, różne skale, float32) wobec scikit-learn: predykcje i wartość funkcji celu.
2. LogisticRegression z różnymi optymalizatorami, `use_amp=False` przy włączonym AMP i ponowne `fit` na tym samym obiekcie (stan optymalizatora z poprzedniego dopasowania). Brakujące testy opisuje punkt 5.
3. Pamięć: `fit` nie trzyma grafu ani danych po zakończeniu.
4. Test AMP pada po usunięciu `update_scale()` na kopii (Z-051).
5. Dopisz dwa brakujące testy do tests/ml/linear/test_logistic_regression.py. F5.4N sprawdziło te zachowania tylko skryptem. Każdy test uruchom też na kopii z podanym uszkodzeniem: musi tam padać.
   a) K-714: po dwóch `fit` z Adam `model.optimizer.state` ma dokładnie dwa klucze, bieżące `model.W` i `model.b`, a `model.optimizer` to inny obiekt niż po pierwszym `fit`. Drugi `fit` także z inną liczbą cech. Uszkodzenie: `fit` bez `self.optimizer = self.optim(self.lr)`.
   b) `tol` po kroku odrzuconym przez AMP (`gpu`, fixture `amp`): skala początkowa tak duża, że pierwsze kroki dają nieskończone gradienty (w próbie 2^24), i dodatnie `tol`. Odrzucony krok nie zmienia wag, więc następna strata jest taka sama, ale trening ma trwać dalej:
      kilka pierwszych kroków jest odrzuconych (skala spadła), `n_iter_` jest większe od ich liczby, a wagi nie są zerami. Uszkodzenie: `previous = value` niezależnie od `stepped`.
6. Popraw dwa nieaktualne docstringi w testach, tylko tekst, bez zmian w asercjach i danych (wyjątek od AGENTS.md §5 pkt 11 przyjęty w D-158): `_tensors` w test_logistic_regression.py („Labels in arrays and lists fail today because of K-663”)
   i nagłówek test_lasso_regression.py („K-661 stops every fit. Behind it, K-662 …”).
Znane i zaplanowane w F5.4a (D-158): K-715 (`eps` bezwzględne dla cech o małej jednostce) i K-716 (NaN albo `LinAlgError` dla kolumn liniowo zależnych).
```

#### F5.4a — `eps` i `tol` w `linear` niezależne od jednostek, strata pod AMP (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F5.4a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md „F5.4N” i „Przegląd F5.4N-C” w §1, D-139, D-157, D-158, D-159 i K-715–K-718.
Zakres: tests/ml/linear/ (trzy pliki), potem lunarlearn/ml/linear/ (`linear_regression.py`, `ridge_regression.py`, `utils.py`, `logistic_regression.py` oraz `tol` i docstringi `eps` i `tol` w Lasso i ElasticNet).

K-715: `eps=1e-12` jest bezwzględne, więc dla cech o małej jednostce działa jak dodatkowa kara L2. Cechy rzędu 1e-7 dają wagi za małe o 51%, bez ostrzeżenia.
K-716: dla kolumn liniowo zależnych `eps` ginie w zaokrągleniu XᵀX i układ zostaje osobliwy: NaN na GPU bez ostrzeżenia, `LinAlgError` na CPU, a czasem skończone, ale złe predykcje. Dotyczy LinearRegression i Ridge z `alpha=0`.
K-717: `tol` w Lasso i ElasticNet jest bezwzględne w jednostkach wag, więc dla cech o dużej jednostce albo y o małej pętla kończy się po kilku obiegach, bez ostrzeżenia (cechy rzędu 1e4: R² 0,83 zamiast 0,97).
K-718 (AMP): LogisticRegression dodaje entropię i karę w float16. Mała poprawa straty wygląda jak 0 i `tol` kończy trening za wcześnie, a gradient 65536 przepełnia float16, więc krok przy tej skali jest odrzucany.

Kontrakt (D-158, D-159):
- LinearRegression i Ridge: do przekątnej XᵀX dochodzi kara p_j = max(alpha, δ·(XᵀX)_jj), δ = max(eps, 10·eps_typu), gdzie eps_typu to `xp.finfo(dtype).eps`, a alpha = 0 w LinearRegression. Dla zerowej kolumny zamiast (XᵀX)_jj weź 1.
  Maksimum zamiast sumy: `alpha` większe od δ·(XᵀX)_jj zostaje dokładnie takie, jakie podał użytkownik. Z sumą pada `test_ridge_matches_sklearn[wide-0.001-no-bias]`.
- Lasso i ElasticNet: mianownik (XᵀX)_jj·(1 + eps) + l2, a dla zerowego mianownika 1 (waga wychodzi wtedy 0).
- Argument `eps` w `fit` i jego wartość domyślna zostają, zmienia się znaczenie: względne wobec ‖x_j‖². Opisz to w docstringach.
- `tol` w Lasso i ElasticNet: koniec, gdy max_j |Δw_j|·‖x_j‖ ≤ tol·‖y‖, dla X i y po centrowaniu, czyli gdy żadna waga nie zmieniła predykcji w obiegu o więcej niż ułamek `tol` normy y. Nierówność `≤`, bo dla stałego y obie strony są zerem.
  Domyślne `tol` zmień z 1e-4 na 1e-5. Zmierzone na 40 zbiorach o jednostkach 1e-4–1e4: błąd predykcji (największy, względem odchylenia y) 2,5e-4 w float64 i 1,2e-4 w float32, a przy 1e-4 do 2e-3 (scikit-learn z domyślnym `tol` do 1,7e-3). Opisz nowe znaczenie w docstringach.
- LogisticRegression: `cross_entropy(...)` i `(W ** 2).sum()` licz w `autocast`, jak dziś (redukcje dają tam float32), a sumę `entropy + l2 * norm` w `with amp.autocast(enabled=False):`. `scale_loss`, `backward` i reszta kroku zostają poza tym blokiem. Nie zmieniaj listy `FP16_SAFE` w `amp/`. `tol` tej klasy się nie zmienia.

COMMIT 1 — testy, bez zmian w kodzie biblioteki, xfail(strict=True) z właściwym K. Wyrocznia: scikit-learn w float64 na danych bez jednostki. Bez biasu i z biasem model jest niezmienniczy: dla X·u wagi to w/u, w Ridge z alpha·u², a w Lasso z alpha·u.
1. K-715: cztery klasy, jednostki 1e7, 1e-5, 1e-7 i 1e-12, także inna jednostka w każdej kolumnie, float64 i float32, CPU i `gpu`: predykcje i wagi razy jednostka.
2. K-716: LinearRegression i Ridge(alpha=0): zduplikowana kolumna, suma dwóch kolumn, kolumna zerowa i stała, więcej cech niż próbek, float32 i float64, CPU i `gpu`, różne jednostki kolumn. Wagi nie są jednoznaczne, więc porównuj predykcje na danych treningowych i sprawdź, że są skończone.
   Błąd jest losowy (dziś pada 30–42 z 60 zbiorów w float32 i 5–19 w float64), więc w jednym teście sprawdź kilkanaście zbiorów, żeby xfail strict nie przeszedł przypadkiem.
3. K-717: Lasso i ElasticNet z **domyślnym** `tol`, skorelowane cechy, jednostki X 1e-4, 1, 1e4 i 1e6 oraz osobno y razy 1e-4 i 1e4, `alpha` przeskalowane razem z danymi (w Lasso alpha·u_x·u_y; ElasticNet z l2 nie jest niezmienniczy przy samej zmianie `alpha`, więc wyrocznię policz na tych samych danych w tej samej jednostce).
   Predykcje w tolerancji 1e-3 odchylenia y wobec scikit-learn z `tol=1e-13`, float64 i float32. Stałe y: wagi 0, bez NaN. xfail tylko tam, gdzie test dziś pada (duża jednostka X, mała y).
4. K-718 (`gpu`, fixture `amp`): (a) 3 klasy, 200 próbek, 5 standaryzowanych cech, lr=0,1, `max_iter=300`, domyślne `tol`: bez AMP cel spada jeszcze o ponad 1e-5 na krok, więc z AMP `n_iter_` też ma wynosić 300, a cel na końcu zgadzać się z przebiegiem bez AMP w tolerancji. Dziś stop po 160–270 krokach, zależnie od danych.
   (b) skala początkowa 65536 na tych samych danych: żaden krok nie jest odrzucony (`good_steps` = `n_iter_`, skala bez zmian). Dziś krok jest odrzucany.
5. Ochrona: silnie skorelowane kolumny (0,99) w float32 dalej zgodne z wyrocznią, a Ridge z `alpha=1e-3` i cechami rzędu 1e3 bez zmian.
Kontrola czułości: `eps` bezwzględne, suma zamiast maksimum, δ bez `eps_typu`, δ = 1000·eps_typu, zerowa kolumna bez zastępczej 1, l2 pomnożone przez (1 + eps) razem z alpha, `tol` bez ‖x_j‖, `tol` bez ‖y‖, `<` zamiast `≤` przy stałym y (samo `max_iter` obiegów, więc sprawdź liczbę obiegów albo zapisz, że wynik jest ten sam), suma straty z powrotem w `autocast`.

COMMIT 2 — naprawa według kontraktu. Karę przekątnej wydziel do jednej prywatnej funkcji w `utils.py` dla LinearRegression i Ridge. W komentarzu wyjaśnij: zaokrąglenia XᵀX mają rozmiar eps_typu·(XᵀX)_jj, więc mniejsza kara w nich ginie.
Sprawdzone na kopii w F5.4N (CPU i GTX 1060, po 60 zbiorów każdego rodzaju): bez NaN i `LinAlgError`, błąd predykcji do 3e-5 w float32 i 2e-11 w float64, a 493 testy `linear` i kontraktu przechodzą. Mnożnik 1 zostawia błąd 3,0 na GPU, a 100 daje w float32 dla kolumn skorelowanych 2e-4 zamiast 3e-5.
Obie poprawki K-717 i K-718 sprawdzono na kopii w F5.4N-C: testy `test_lasso_regression.py` (CPU i GTX 1060) i testy AMP w `test_logistic_regression.py` przechodzą, skala utrzymuje 65536. W komentarzu przy sumie straty wyjaśnij oba skutki float16: krok 2,4e-4 dla wartości 0,25–0,5 i maksimum 65504.
Po naprawie pod AMP zostaje szum z logitów w float16 (ok. 1e-5–2e-5 na krok), więc bardzo mała poprawa dalej może wyglądać jak zbieżność. Opisz to w docstringu `tol`.
Bez osobnego commita z optymalizacją: zmiany to kilka operacji.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-139, D-158 i D-159.
```

#### F5.5 — `tree` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.5 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/tree/ → tests/ml/tree/ i wpisy w tests/ml/contract_checks.py. Wyrocznia: `sklearn.tree`. Przeczytaj w docs/STATUS.md D-139, D-156, K-664 i K-665.

1. DecisionTreeClassifier i DecisionTreeRegressor: `max_depth` 1–5 i None, `min_samples_split`, `min_samples_leaf`: predykcje i prawdopodobieństwa jak w scikit-learn na danych bez remisów, iris i diabetes (w remisach porównaj nieczystość liści).
   Próg to środek między sąsiednimi wartościami. Jedna klasa, stałe cechy, jedna próbka.
2. K-664: podział o zerowym zysku jest przyjmowany, gdy węzeł nie jest czysty (XOR: accuracy 1,0, dziś 0,5), w obu klasach. Węzeł czysty nie jest dzielony.
3. K-665: regresor w float32 z y przesuniętym o 1e4 daje te same podziały co w float64, a błąd predykcji jest rzędu precyzji float32 (dziś 2,2).
4. Nowe argumenty z D-139, testy z xfail(strict=True, reason="K-666") dla `max_features` i "K-668" dla `sample_weight`:
   - `fit(X, y, sample_weight=None)`: całkowite wagi równoważne powtórzeniu próbek, wagi ułamkowe wobec scikit-learn, waga 0 usuwa próbkę z podziałów, ujemne wagi, NaN i inf, zły kształt, zła długość i suma 0 dają ValueError, a komunikat wymienia `sample_weight`;
   - `max_features=None` (None, liczba, ułamek, "sqrt", "log2", jak `_resolve_max_features`): cechy losowane w każdym węźle osobno. Test właściwości: przy `max_features=1` jedno głębokie drzewo używa więcej niż jednej cechy,
     z tym samym ziarnem wynik jest ten sam, a przy None nie zużywa liczb losowych.
5. Kształty i typy liści, predykcja dla 5000 próbek (`slow`, jeśli trwa ponad 2 s), GPU na małych danych.
6. Remisy (ochrona optymalizacji w F5.5N): przy dwóch identycznych kolumnach drzewo wybiera pierwszą, a przy równym zysku w jednej kolumnie najniższy próg, tak samo na CPU i GPU. To reguła biblioteki, bo scikit-learn miesza cechy.
   Drzewo o różnej głębokości gałęzi, drzewo z samym korzeniem i predykcja jednej próbki.
Kontrola czułości: `<` zamiast `<=` przy progu, próg równy wartości zamiast środka, odrzucony podział o zerowym zysku, `min_samples_leaf` o jeden za małe, nieważona liczność przy wagach, cechy losowane raz na drzewo, wariancja jako E[y²] − E[y]² bez centrowania,
przy remisie wybrana ostatnia cecha.
```

#### F5.5N — naprawa `tree`

**Agent · effort:** Codex · high

```text
Zadanie F5.5N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-664, K-665, K-720, K-721, a K-658, K-659 i K-702 w ml/tree/, razem ze wszystkimi xfailami z F5.5, także tymi z K-666 i K-668 (nowe argumenty drzew). Kontrakt: D-139, D-156, D-160 i prompt F5.5. Przeczytaj też „Uwagi dla F5.5N” we wpisie F5.5 w docs/STATUS.md §1.
Zakres zmian: lunarlearn/ml/tree/ i przeniesienie `_resolve_max_features` z ml/ensemble/utils.py do ml/tree/utils.py (import w `ensemble` bez zmiany zachowania).
- Dodaj `sample_weight` do `fit` i `max_features=None` do konstruktora obu drzew. Bez wag i z `max_features=None` wyniki zostają takie jak dziś (poza K-664 i K-665). `min_samples_split` i `min_samples_leaf` liczą próbki, a nie wagi, jak w scikit-learn.
  Wagi sprawdza jedna prywatna funkcja w ml/tree/utils.py dla obu drzew (D-156): `_check_column(sample_weight, "sample_weight")` i `_check_same_length` z nazwą argumentu, potem wartości nieujemne i suma > 0.
- Nieczystość regresora licz z y odjętym o średnią węzła (z wagami: o średnią ważoną). Warunek stopu to czysty węzeł, nie brak zysku. Czysty węzeł ma wszystkie wartości y równe (D-160): wariancja się do tego nie nadaje,
  bo średnia stałego y jest zaokrąglona, a próg taki jak 2,2e-16 w scikit-learn zatrzymałby y o małej jednostce.
- K-720: gdy środek zaokrąglony do typu X jest równy większej z sąsiednich wartości, progiem jest mniejsza z nich. Kontrolę pustego dziecka zostaw.
- K-721: buduj drzewo z własnym stosem węzłów zamiast rekurencji. Bez rekurencji puste dziecko oznaczałoby nieskończoną pętlę, więc taki węzeł zostaje liściem.
- `max_features` (D-160): wylosuj w węźle kolejność cech (jedna permutacja) i oceń pierwsze m. Jeśli żadna nie daje dozwolonego podziału, np. wszystkie są stałe w węźle, sprawdzaj następne w tej kolejności aż do pierwszej, która go daje.
  Węzeł zostaje liściem dopiero, gdy nie daje go żadna cecha. Przy m równym liczbie cech niczego nie losuj i zachowaj kolejność kolumn. Test tej reguły dopisze F5.5N-C, sprawdź ją skryptem poza repo.
- `value` liści i `_TreeNode` zostają, bo F5.6 zmienia w nich wartości liści.
- Optymalizacja predykcji, osobny commit: zamiast pętli po próbkach wszystkie próbki schodzą naraz o jeden poziom. Drzewo zapisz jako płaskie tablice (cecha, próg, lewe i prawe dziecko, liść wskazuje na siebie), a krok to jedno
  `idx = where(X[rows, feature[idx]] <= threshold[idx], left[idx], right[idx])`. Maska na węzeł uruchamiałaby kernele dla każdego węzła. W próbie (głębokość 6): CPU 3,4 → 0,3 ms, GPU 5569 → 3,5 ms, wynik identyczny.
  Przejście umieść w prywatnej metodzie, która zwraca numer liścia każdej próbki, bo F5.6N użyje jej do kroku Newtona. Wartości liści odczytuj przy predykcji, a nie z kopii z `fit`.
- Optymalizacja podziału, osobny commit: jedno sortowanie i sumy skumulowane dla wszystkich (albo wylosowanych) cech naraz zamiast pętli po cechach, i jeden odczyt hosta na węzeł zamiast kilku na cechę.
  W próbie dla regresora: CPU 6,8 → 5,0 ms przy 2000 próbkach i 4,1 → 0,24 ms przy 60, GPU 61 → 2,1 ms. Remis jak dziś: najpierw najlepszy próg w każdej kolumnie, potem pierwsza najlepsza kolumna (`argmin` po spłaszczonej tablicy (n − 1, d) wybrałby inaczej).
  Klasyfikator tworzy tablicę (n, d, K), więc zmierz pamięć i przy dużych danych dziel cechy na bloki.
- Zmierz `fit` i `predict` (5000×20 CPU, 300×10 GTX 1060) przed i po każdym z tych commitów.
K-666 i K-668 zostają otwarte dla F5.6: w tym zadaniu zdejmujesz tylko ich xfaile z testów drzew.
```

##### F5.5N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F5.5 (testy) i F5.5N (naprawa) na gałęzi rework: `ml/tree`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F5.5:"` i `git log --oneline --grep="^F5.5N:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe dane z powtórzonymi wartościami cech i losowymi wagami wobec scikit-learn: nieczystość każdego poziomu i predykcje poza remisami.
2. Wartości sąsiednie w float32, dla których środek zaokrągla się do jednej z nich: podział nie może dać pustego dziecka ani nieskończonej rekurencji. Głębokie drzewo na posortowanych danych wobec limitu rekurencji Pythona.
3. `max_features` a cechy stałe w węźle (D-160): gdy żadna wylosowana cecha nie daje podziału, drzewo szuka dalej wśród pozostałych. Dopisz test, np. jedna użyteczna cecha i siedem stałych przy `max_features=1`: każde ziarno daje pełne drzewo.
4. Czas `fit` i `predict` na CPU i GTX 1060 wobec pomiaru w commicie.
```

#### F5.6 — `ensemble` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.6 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/ensemble/ → tests/ml/ensemble/ i wpisy w tests/ml/contract_checks.py, a dla K-722 (pkt 8), K-723 i K-724 (pkt 9) testy w tests/ml/tree/.
Wyrocznia: `sklearn.ensemble`, SAMME (Zhu i in. 2009), AdaBoost.R2 (Drucker 1997), gradient boosting (Friedman 2001). Przeczytaj w docs/STATUS.md D-139, D-155, D-156, D-161, D-162, K-666–K-669 i K-722–K-724.

1. RandomForestClassifier i RandomForestRegressor (K-666): klasa, której brakuje w próbie bootstrap (rzadka klasa, wiele ziaren), nie psuje `predict_proba`, a `classes_` obejmuje wszystkie klasy z y. Cechy losowane na podział.
   `bootstrap=False` z `max_features=None` daje pojedyncze drzewo. Domyślne `max_features`: "sqrt" w klasyfikatorze i 1.0 w regresorze. Jakość na wine i diabetes (podział trening/test, średnia z kilku ziaren) nie gorsza niż w scikit-learn o więcej niż tolerancja.
2. GradientBoostingRegressor: dokładnie jak w scikit-learn (sonda: 9e-16). GradientBoostingClassifier (K-667): liść to krok Newtona, suma r podzielona przez sumę p(1 − p), prawdopodobieństwa jak w scikit-learn do 1e-9 (próbna poprawka w F4.11: 4e-16)
   dla 1, 10 i 50 rund, z `learning_rate` i `max_depth`. Klasyfikator jest dwuklasowy: trzy klasy dają czytelny ValueError.
3. AdaBoostClassifier (K-668): SAMME na drzewach z `sample_weight`, bez losowania. Predykcje, `estimator_weights_` i `estimator_errors_` jak w scikit-learn z `DecisionTreeClassifier(max_depth=1)` na danych bez remisów, dla 2 i 5 klas.
   F4.11 potwierdziło zgodność wszystkich predykcji własnej pętli SAMME ze scikit-learn. Stop przy błędzie ≥ 1 − 1/K bez dodania złego drzewa, przy błędzie 0 koniec po tym drzewie.
4. AdaBoostRegressor (K-669): ważona mediana predykcji drzew i `learning_rate` w wykładniku wag próbek: beta^((1 − L)·learning_rate). Wzór sprawdź testem na podstawionych drzewach o zadanych predykcjach (mediana ręcznie, także przy jednym dominującym drzewie),
   a jakość na diabetes wobec scikit-learn z tolerancją.
5. Determinizm przy stałym ziarnie, dwa kolejne `fit` na tym samym obiekcie, `n_estimators=1`.
6. Kontrakt modeli losowych na GPU (Z-203, D-155). `check_gpu_input_containers` porównuje dziś z wynikiem na CPU, a na GPU losowania są inne. Zmień je tak, żeby tablica CuPy, tablica NumPy i lista dawały ten sam wynik co `Tensor` na GPU. To dozwolona zmiana istniejącego testu.
   Zgodność CPU z GPU zostaje w `check_gpu_matches_cpu`, które model losowy pomija przez `skip` z powodem w komentarzu. Dodaj uszkodzoną klasę do tests/ml/test_contract_checks.py: źle czyta tylko tablice CuPy.
7. Jedna klasa w y (D-156): lasy ją przyjmują, AdaBoostClassifier i GradientBoostingClassifier dają ValueError.
8. Jednostka y w DecisionTreeRegressor (K-722, D-161), float32, CPU i GPU, bez wag i z wagami: y pomnożone przez 2^-83 i 2^83 (ok. 1e-25 i 1e25) daje te same cechy i progi pełnego drzewa co y, a wartości węzłów różnią się tylko tym czynnikiem.
   Potęga dwójki nie zmienia cyfr y, więc podziały mają być identyczne także przy remisach. Dziś xfail K-722.
9. Argumenty drzew (D-162), testy w tests/ml/tree/test_weights_and_max_features.py:
   - K-723: klasyfikator nauczony na klasach 0, 1, 2 i drugi `fit` z dwiema innymi klasami, przerwany ValueError (raz ujemna waga, raz `max_features="half"`). `classes_`, `predict` i `predict_proba` zostają takie jak przed nim, na CPU i GPU. Dziś xfail K-723. Regresor już to spełnia: ten sam test bez xfaila.
   - K-724, oba drzewa: `np.int64(2)` i `np.float32(0.5)` dają przy tym samym ziarnie to samo drzewo co 2 i 0.5, a 0 i -3 dają ValueError z nazwą `max_features`. Dziś xfail K-724.
Kontrola czułości: cele węzła bez skalowania, średnia residuów w liściu zamiast kroku Newtona, stop przy 0,5, brak składnika log(K − 1), wagi bez normalizacji, średnia zamiast mediany, `learning_rate` pominięty w wagach próbek, `classes_` z pierwszego drzewa,
cechy losowane na drzewo, `searchsorted` na etykietach z przerwami.
```

#### F5.6N — naprawa `ensemble`

**Agent · effort:** Codex · high

```text
Zadanie F5.6N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-666, K-667, K-668, K-669, K-722, K-723, K-724, K-726, a K-658, K-659 i K-702 w ml/ensemble/, razem ze wszystkimi xfailami z F5.6. Kontrakt: D-139, D-156, D-161, D-162, D-163 i prompt F5.6. Przeczytaj w docs/STATUS.md „Uwagi dla F5.6N” (sekcja F5.6). Zakres zmian: lunarlearn/ml/ensemble/ i, tylko dla wartości liści i K-722–K-724, ml/tree/.
- K-722 (D-161), osobny commit: w `DecisionTreeRegressor._summarize` podziel wycentrowane cele węzła przez potęgę dwójki, `_, exponent = xp.frexp(xp.abs(centered).max())` i `centered = xp.ldexp(centered, -exponent)`, dopiero po policzeniu wartości węzła i przed mnożeniem przez wagi.
  Wspólny czynnik nie zmienia kolejności ocen podziałów, a potęga dwójki nie zaokrągla, więc remisy zostają. Dzielenie przez samo maksimum zaokrąglałoby cele. Zmierz `fit` regresora na CPU i GTX 1060.
- K-723 i K-724 (D-162), osobny commit przed zmianami w `ensemble`. K-723: oba drzewa sprawdzają `sample_weight` i `max_features` przed przypisaniem pierwszego atrybutu, a `_build_tree` dostaje gotowe wartości, więc nic nie jest sprawdzane dwa razy.
  K-724: `_resolve_max_features` przyjmuje też `np.integer` i `np.floating`, a liczba całkowita poniżej 1 daje ValueError z nazwą argumentu i wartością. Lasy używają tej samej funkcji, więc zmiana obejmuje też je. Wzór sprawdzony na kopii w F5.5N-C.
  W tym samym commicie jedno zdanie w docstringu `BaseDecisionTree`: remis to równe wyniki po zaokrągleniu, więc drzewa w float32 i float64 mogą się w remisie różnić.
- Etykiety koduj raz w zespole. Drzewa uczą się na kodach.
- Bootstrap w lasach (D-163): wylosuj n numerów próbek ze zwracaniem, policz powtórzenia (`xp.bincount(rows, minlength=n)`) i podaj je drzewu jako `sample_weight` razem z całym X i y, bez kopiowania wierszy. `min_samples_split` i `min_samples_leaf` liczą wtedy różne próbki, jak w scikit-learn.
  Każde drzewo zna wszystkie klasy, więc kolumny `predict_proba` drzew są zgodne bez rozkładania według `classes_` (K-666). Przy `bootstrap=False` wag nie podawaj. Opisz to w docstringach lasów i zmierz `fit` na CPU i GTX 1060.
- Lasy przekazują `max_features` do drzew (F5.5N) zamiast wycinać kolumny. Atrybut `features_` traci sens: usuń go i zapisz to w D-139.
- GradientBoostingClassifier: po dopasowaniu drzewa do residuów zamień wartości liści na krok Newtona. Zabezpiecz sumę p(1 − p) bliską 0 jak scikit-learn (liść 0). Numer liścia każdej próbki daje prywatna metoda drzewa z F5.5N.
- AdaBoostClassifier: `sample_weight` zamiast losowania. AdaBoostRegressor: losowanie z wagami zostaje (AdaBoost.R2), predykcja to ważona mediana liczona na tablicach, bez pętli po próbkach.
  K-726 (D-163): drzewa ze średnią stratą ≥ 0,5 nie dodawaj i zakończ pętlę. Jeśli to pierwsze drzewo, zostaw je z wagą 1, żeby model mógł przewidywać.
- `AdaBoostClassifier.predict_proba` (D-163): wzór zostaje, softmax sum wag drzew głosujących na klasę. Opisz go w docstringu: wynika z Zhu i in. (2009), a scikit-learn dzieli sumy przez łączną wagę drzew, więc jego prawdopodobieństwa są bliższe równym, przy tych samych predykcjach.
- `_check_fitted` rozpoznaje tylko None, a `estimators_` przed `fit` to pusta lista: ustaw w konstruktorze None (D-156). Lista drzew nie mówi, na którym urządzeniu jest model (K-702), więc zgłaszają to drzewa. Jeśli zespół omija publiczne `predict` drzewa, sprawdź urządzenie tablicy pierwszego drzewa.
- Wzory SAMME, AdaBoost.R2 i kroku Newtona podaj w docstringach i komentarzach. To materiał edukacyjny.
- Optymalizacja, osobny commit: `Tensor` z danymi treningowymi utwórz raz przed pętlą rund, bo konstruktor kopiuje tablicę w każdej rundzie. W boostingu predykcja na danych treningowych to wartości liści pod numerami z `fit`, więc jedno przejście
  drzewa wystarcza na krok Newtona i aktualizację F. Zmierz `fit` i `predict` (100 drzew na CPU, 10 na GTX 1060).
```

##### F5.6N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F5.6 (testy) i F5.6N (naprawa) na gałęzi rework: `ml/ensemble`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F5.6:"` i `git log --oneline --grep="^F5.6N:"`.

Oprócz punktów szablonu sprawdź:
1. Wzory wobec publikacji i scikit-learn: SAMME, AdaBoost.R2 (kolejność aktualizacji wag i warunków stopu), krok Newtona dla log-loss.
2. Losowe problemy z niezrównoważonymi klasami, etykietami z przerwami i różnym `learning_rate`. Idealne pierwsze drzewo i bardzo słabe drzewa.
3. Czy testy jakości mają zapas na inne ziarna: uruchom je na kopii dla 10 ziaren.
4. Czas `fit` 100 drzew na CPU i 10 drzew na GTX 1060 przed i po.
5. D-163: dopisz test, że `min_samples_leaf` i `min_samples_split` w lasach liczą różne próbki, a nie powtórzenia z próby bootstrap. Testy z F5.6 przechodzą w obu wersjach, więc tego nie sprawdzają.
```

#### F5.7 — `svm`, `naive_bayes` i `neighbors` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.7 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/svm/, ml/naive_bayes/, ml/neighbors/ → tests/ml/svm/, tests/ml/naive_bayes/, tests/ml/neighbors/ i wpisy w tests/ml/contract_checks.py, a dla K-727 i K-728 (pkt 4) testy w tests/ml/ensemble/.
Wyrocznia: `sklearn.naive_bayes`, `sklearn.neighbors`, `sklearn.svm.SVC(kernel="linear")` i `SVR(kernel="linear")`. Przeczytaj w docs/STATUS.md D-139, D-156, D-165, K-670, K-671, K-710, K-712, K-727 i K-728.

1. GaussianNB, BernoulliNB, MultinomialNB: prawdopodobieństwa i atrybuty jak w scikit-learn (iris, wine, dane zliczeń), różne `alpha`, `binarize=None`, rzadka klasa.
   K-670: argument `eps` GaussianNB działa jak `var_smoothing`, czyli dodaje eps·max(wariancja cech) (wine: dziś różnica prawdopodobieństw 4,8e-3). Float32 z cechami przesuniętymi o 1000: prawdopodobieństwa skończone i jak w float64 w tolerancji (dziś NaN).
   MultinomialNB z ujemnymi cechami w `fit` i `predict`: ValueError jak w scikit-learn (K-712, dziś NaN).
   MultinomialNB z `alpha=0`: wyniki skończone, jak w scikit-learn z `force_alpha=False` (dziś NaN).
2. KNNClassifier i KNNRegressor: k = 1, 5 i n, sąsiedzi i predykcje jak w scikit-learn bez remisów odległości, remis głosów (najmniejsza klasa). K-671: float32 z danymi przesuniętymi o 1e4 daje tych samych sąsiadów co float64.
   `n_neighbors` większe niż liczba próbek i niedodatnie: ValueError. Różna liczba próbek X i y na GPU: ValueError (dziś przechodzi po cichu).
   K-710: `check_model_owns_data` z rejestru pada, bo model trzyma tablicę użytkownika.
3. LinearSVC i LinearSVR: wartość celu po treningu najwyżej 1% powyżej optimum scikit-learn (sonda: 0,4% i 0,03%), predykcje, `decision_function` (znak, kształt dla 2 i 3 klas), bez biasu, wpływ `reg` i `eps`, epoki bez żadnej próbki w marginesie (działa tylko kara). Dla 3 klas każdy wiersz `coef_` równy modelowi dwuklasowemu tej klasy przeciw reszcie. Jedna klasa w y: ValueError (D-156). Cel i odpowiednik `C` = 1/(n·reg) wyprowadź w komentarzu z docstringu klasy.
4. Dwa testy w tests/ml/ensemble/ (D-165), osobny commit, CPU i GPU. Oba przepisy sprawdzono na kopii: w float32 dziś padają, z naprawą przechodzą, a w float64 przechodzą już dziś (xfail tylko dla float32).
   - K-727, test_gradient_boosting.py: zamiana klas (y → 1 − y) zamienia kolumny `predict_proba`. Dane `data((0.3, 0.7), seed=3)`, 20 rund, `learning_rate=1`, `max_depth=2`, `min_samples_leaf=5`, punkty uczące i `new_points()`.
     Największa różnica w float32: dziś 1,0, z naprawą 8e-8, więc `atol=1e-6`. Użyj tych danych: na większości innych zbiorów z `data` różnica jest mała także bez naprawy, bo potrzebny jest liść z p bliskim 1. Dlatego też nie wystarcza porównanie z pętlą w float64.
   - K-728, test_adaboost.py: `test_repeated_tree_is_a_guess` także w float32 (dodanie parametru to dozwolona zmiana istniejącego testu). Dziś dwa drzewa zamiast jednego dla n = 12, 13, 14, 16, 20, 21 i 22 na CPU oraz 10, 16 i 18 na GTX 1060.
Kontrola czułości: `eps` bezwzględne, prawdopodobieństwa a priori jednakowe, wariancja z n − 1, brak składnika log(1 − p) w BernoulliNB, odległości bez centrowania, k + 1 sąsiadów, kara na biasie SVM, strata zawiasowa bez marginesu 1.
```

#### F5.7N — naprawa `svm`, `naive_bayes` i `neighbors`

**Agent · effort:** Codex · high

```text
Zadanie F5.7N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-670, K-671 i K-710 w ml/neighbors/, K-712 w MultinomialNB, K-729 w BernoulliNB, K-727 i K-728 w ml/ensemble/, a K-658 i K-659 w tych trzech rodzinach, razem ze wszystkimi xfailami z F5.7. Kontrakt: D-139, D-156, D-165, D-166 i prompt F5.7. Przeczytaj też „Uwagi dla F5.7N” w docs/STATUS.md (sekcja F5.7).
Zakres zmian: lunarlearn/ml/svm/, ml/naive_bayes/, ml/neighbors/, dla K-727 i K-728 gradient_boosting_classifier.py i adaboost_classifier.py w ml/ensemble/, oraz wspólna prywatna funkcja kwadratów odległości w ml/ (użyje jej też F5.8N).
- K-727 i K-728 (D-165), osobny commit przed pozostałymi zmianami. Obie poprawki sprawdzono na kopii: testy `ensemble` przechodzą na CPU i GTX 1060.
  K-727: licz p = sigmoid(F) i q = sigmoid(−F) zamiast 1 − p. Residuum to q dla klasy 1 i −p dla klasy 0, a krzywizna p·q. W komentarzu wyjaśnij, że 1 − p traci cyfry, gdy p jest bliskie 1. Zmierz `fit` na CPU i GTX 1060, bo dochodzi drugi sigmoid.
  K-728: zapas w warunku stopu to max(`eps`, 4·eps typu backendu), bo `eps` = 1e-12 jest mniejsze niż zaokrąglenie w float32. Znaczenie i wartość domyślna argumentu `eps` zostają.
- Odległości: odejmij od obu zbiorów średnią danych uczących przed wzorem ‖x‖² + ‖c‖² − 2x·c. Wzór zostaje, bo nie tworzy tablicy (n, m, d). W komentarzu wyjaśnij utratę cyfr.
- K-710: KNN kopiuje X i y w `fit`. Jeśli przechowuje dane już wyśrodkowane, to jest ta kopia, więc nie rób drugiej.
- GaussianNB: wariancje z danych odjętych o średnią klasy, a gęstość z (x − średnia)². Nazwa argumentu `eps` zostaje, docstring opisuje nowe znaczenie (jak `var_smoothing`).
  `eps` zmienia tylko wariancje: usuń je z logarytmu P(k) w `_joint_log_likelihood` (D-166). Pilnują tego przypadki z `eps=1e-2`.
- K-729, BernoulliNB (D-166): licz log(1 − p) z liczby zer, log((n_c − liczba jedynek + alpha) / (n_c + 2·alpha)), bez różnicy 1 − p. Dolna granica `alpha` to 1e-10, jak w MultinomialNB,
  a obcinanie p do [eps, 1 − eps] jest wtedy zbędne. Argument `eps` zostaje. W komentarzu wyjaśnij, że w float32 1 − 1e-9 = 1, więc log(1 − p) = −∞. Sprawdzone na kopii na CPU i GTX 1060.
  Wzór zakłada cechy w [0, 1]. Przy `binarize=None` wartość spoza tego zakresu w `fit`, `predict` i `predict_proba` ma dać ValueError z nazwą argumentu `binarize`, bo bez obcinania p wychodzi log liczby ujemnej, czyli NaN.
  Kontrola tylko dla `binarize=None`, bo to drugi odczyt hosta. Opisz ją w docstringu. Dopisz do test_naive_bayes.py test tego ValueError na CPU i GPU, także że ułamki w [0, 1] są przyjmowane.
  To jedyny nowy test w tym zadaniu, dozwolony wyjątek od AGENTS.md §5 pkt 2 (D-166).
- MultinomialNB: dolna granica `alpha` 1e-10, jak w scikit-learn z `force_alpha=False`. Kontrola ujemnych cech to drugi odczyt hosta: opisz to w komentarzu.
- Optymalizacja, osobny commit: LinearSVC i LinearSVR mnożą gradient przez maskę marginesu zamiast wycinać wiersze i pytać `xp.any(mask)` w każdej epoce (100 epok LinearSVC: CPU 19,7 → 5,8 ms, GPU 207 → 44 ms).
  LinearSVC uczy wszystkie klasy naraz z W (d, K) i etykietami ±1 (n, K) zamiast pętli po klasach (5 klas, już z maską: CPU 22 → 12 ms, GPU 235 → 53 ms).
  KNN wybiera sąsiadów z kwadratów odległości, bo pierwiastek nie zmienia kolejności.
```

##### F5.7N-C — przegląd krzyżowy (opcjonalny, właściciel go nie planuje, D-166)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F5.7 (testy) i F5.7N (naprawa) na gałęzi rework: `ml/svm`, `ml/naive_bayes` i `ml/neighbors`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F5.7:"` i `git log --oneline --grep="^F5.7N:"`.

Oprócz punktów szablonu sprawdź:
1. Float32 z przesunięciami 1e2–1e5 i skalami 1e-3–1e3 wobec float64: sąsiedzi, prawdopodobieństwa, najmniejsza bezpieczna separacja. Granicę opisuje docstring.
2. LinearSVC i LinearSVR na danych o różnych skalach: czy domyślne `lr` i `n_epochs` zbiegają i co mówi o tym docstring.
3. Pamięć tablicy odległości na GPU dla 10 000 × 10 000.
4. K-727 i K-728 (D-165): zamiana klas w GradientBoostingClassifier w float32 na innych danych i liczba drzew AdaBoostClassifier w float32 wobec float64.
5. K-729 (D-166): BernoulliNB w float32 wobec float64 dla `alpha` od 0 do 1 i cech obecnych u wszystkich lub u żadnej próbki klasy, a przy `binarize=None` także cechy poza [0, 1].
```

#### F5.8 — `cluster` i `decomp` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.8 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/cluster/ i ml/decomp/ → tests/ml/cluster/, tests/ml/decomp/ i wpisy w tests/ml/contract_checks.py.
Wyrocznia: `sklearn.cluster`, `sklearn.mixture.GaussianMixture`, `sklearn.decomposition`, `sklearn.discriminant_analysis.LinearDiscriminantAnalysis`. Przeczytaj w docs/STATUS.md D-139, D-153–D-156, K-224, K-671–K-673 i K-700.

1. KMeans i MiniBatchKMeans: inertia nie gorsza niż w scikit-learn o więcej niż tolerancja (iris, kule gaussowskie), `init` "random" i "k-means++", pusty klaster (też dwa naraz, a w MiniBatchKMeans klaster bez próbek w partii zachowuje centrum), `n_clusters` = 1 i n, więcej klastrów niż próbek → ValueError.
   Niezmiennik: `inertia_` równa sumie kwadratów odległości od przypisanych centrów policzonej w teście w float64. K-671: to samo w float32 z danymi przesuniętymi o 1e3 i 1e4 (dziś 57,0 zamiast 81,85, a przy 1e4 wartość ujemna).
2. K-224 (`gpu`): KMeans, MiniBatchKMeans i GaussianMixture kończą `fit` na GPU, a wynik ma jakość jak na CPU. `init="random"` też.
3. GaussianMixture: `score_samples` wobec scikit-learn przy tych samych parametrach (podstaw parametry w teście) i średnia log-wiarygodność po `fit` z tolerancją. Wagi sumują się do 1, log-wiarygodność nie maleje między iteracjami, `reg_covar` przy zdegenerowanym klastrze.
4. PCA i IncrementalPCA: składowe, `explained_variance_`, `explained_variance_ratio_`, `whiten`, `inverse_transform`, `n_components` od 1 do min(n, d), partie różnej długości w `partial_fit`.
   `partial_fit` (D-156): liczbę cech ustala pierwsza partia, inna w następnej i pusta partia dają ValueError (dziś pusta jest pomijana). Po jednej próbce `transform` daje RuntimeError z informacją o zbyt małej liczbie próbek (dziś „not fitted”).
   `fit` po `partial_fit` zaczyna od nowa, także z inną liczbą cech.
   K-673: znak składowych jak w scikit-learn (`svd_flip`, największa co do modułu waga każdej składowej jest dodatnia), więc wyniki porównuj ze znakiem.
5. LDA (K-672): kowariancja dzielona przez n, jak w scikit-learn 1.10 (dziś n − K, skala rzutu sqrt(147/150) na iris). Prawdopodobieństwa, `explained_variance_ratio_`, rzut z dokładnością do znaku wobec `solver="eigen"`.
   Dla d < K − 1 `n_components_` = min(K − 1, d) i tyle kolumn ma rzut (dziś 2 i 1). `n_components` większe od granicy: ValueError jak w scikit-learn. Jedna klasa w y: ValueError. `fit_transform(X, y)` równa się `fit(X, y).transform(X)` (K-706, naprawione w F5.4N). `reg_cov` ustaw w porównaniach na 0 albo porównaj z tolerancją z tego wynikającą.
6. K-700: PCA, IncrementalPCA, LDA, KMeans i MiniBatchKMeans w float32 z danymi przesuniętymi o 1e4 i co najmniej 2000 próbek: średnie, centra i wyniki wobec float64. Wyrocznią dla średniej jest NumPy w float64, a tolerancją zaokrąglenie float32 przy 1e4 (ok. 1e-3).
   W `preprocessing` ten rozmiar wystarcza, żeby zwykłe `mean(axis=0)` nie przeszło (`test_float32_with_offset`). Sprawdź to też tutaj w kontroli czułości, a jeśli błąd się nie ujawnia, zwiększ liczbę próbek.
Kontrola czułości: zwykłe `mean(axis=0)` w float32, inertia ze wzoru bez centrowania, k-means++ z prawdopodobieństwem ∝ odległości zamiast kwadratu, `n_init` wybierający ostatni wynik, brak `reg_covar`, wariancja PCA z n zamiast n − 1, brak ustalenia znaku, kowariancja LDA z n − K,
średnia w IncrementalPCA bez korekty na nową partię.
```

#### F5.8N — naprawa `cluster` i `decomp`

**Agent · effort:** Codex · high

```text
Zadanie F5.8N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-224, K-671 w ml/cluster/, K-672, K-673, K-730–K-732, a K-700, K-658, K-659 i K-702 w obu rodzinach, razem ze wszystkimi xfailami z F5.8. Kontrakt: D-139, D-154, D-156, D-168 i prompt F5.8. Przeczytaj też „Uwagi dla F5.8N” w STATUS.md §1 (F5.8). Zakres zmian: lunarlearn/ml/cluster/ i ml/decomp/.
- K-224: `xp.random.choice(n, size=1, p=probs)[0]`, co na CPU daje te same losowania. Dotyczy to każdego miejsca w `cluster`, także inicjalizacji GaussianMixture. Prawdopodobieństwa sumuj w typie, którego wymaga NumPy (tolerancja sumy w float32).
- KMeans i MiniBatchKMeans: centrowanie danych raz na `fit`, wspólna funkcja odległości z F5.7N (jeśli F5.7N jeszcze nie było, utwórz ją tutaj). Inertię licz z różnic x − centrum przypisanego klastra.
- PCA i IncrementalPCA: jedna wspólna funkcja ustalania znaku.
- IncrementalPCA: `partial_fit` woła `_check_X(X, self.n_features_)`, a w pierwszej partii `n_features_` to None. `fit` musi więc zerować także `n_features_` (D-156).
- K-700: średnie w `pca.py`, `incremental_pca.py`, `lda.py`, `kmeans.py`, `mini_batch_kmeans.py` i `gaussian_mixture.py` licz wspólną funkcją `_column_mean` z ml/base.py (F5.3N, F5.4N) albo z danych już wyśrodkowanych. Dotyczy to też sum klastrów i klas z punktów „Optymalizacja” poniżej.
  GaussianMixture: wyśrodkuj X raz w `fit`, a na końcu dodaj średnią do `means_`. IncrementalPCA: μ + (μ_partii − μ)·m/(n + m), bo sumy n·μ rzędu 1e8 tracą cyfry także na GPU.
- K-730 (D-168): KMeans i MiniBatchKMeans kończą, gdy przesunięcie centrów ≤ `tol`·√(średnia wariancja cech). Policz ten próg raz na `fit` i opisz go w obu docstringach.
- K-731 (D-168): `reg_covar` dodawaj do kowariancji tylko w kroku M, a nie przy liczeniu gęstości. `score_samples` i `predict_proba` czytają `weights_`, `means_` i `covariances_` przy każdym wywołaniu, bo test je podstawia. Nie zapamiętuj więc rozkładu Cholesky'ego w `fit`.
- K-732 (D-168): LDA liczy wyniki klas z X i średnich klas wyśrodkowanych tą samą średnią, w `fit` i w predykcji. `coef_` i `intercept_` nadal mają pasować do niewyśrodkowanego X (z dokładnością do stałej wspólnej dla klas).
- LDA: dzielnik n, `n_components_` = min(K − 1, d). Zmień docstring i opisz różnicę wobec nieobciążonej kowariancji n − K.
- Optymalizacja, osobny commit na rodzinę:
  - KMeans i MiniBatchKMeans: sumy klastrów jednym mnożeniem macierzy przypisań (k, n) przez X zamiast maski na klaster (50 klastrów: CPU 1,9 → 0,33 ms, GPU 81 → 1,7 ms). Liczności odczytaj na host raz na iterację,
    a pętla obejmuje tylko puste klastry, rosnąco, więc losowania zostają te same. W KMeans ‖x‖² nie zmienia się między iteracjami, więc policz je raz na `fit`.
  - GaussianMixture: jeden rozkład Cholesky'ego Σ = LLᵀ dla wszystkich składowych zamiast `slogdet` i `solve` w pętli: log|Σ| = 2·Σ log L_ii, a odległość Mahalanobisa to ‖L⁻¹(x − μ)‖² (8 składowych: CPU 3,7 → 1,9 ms, GPU 20,9 → 1,4 ms).
    Macierz, która nie jest dodatnio określona, w NumPy daje `LinAlgError`, a w CuPy po cichu NaN. Zachowaj obecną ścieżkę z większą regularyzacją dla samej wadliwej składowej na obu urządzeniach. Tablica (k, n, d) może być duża: zmierz pamięć.
  - LDA: średnie klas, kowariancja wewnątrz klas, bias i rozproszenie między klasami bez pętli po klasach (średnie i kowariancja, 5 klas: CPU 0,45 → 0,18 ms, GPU 12,4 → 0,9 ms).
  - PCA zostaje przy SVD: `eigh` kowariancji jest szybsze, ale w float32 traci dokładność małych składowych.
```

##### F5.8N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F5.8 (testy) i F5.8N (naprawa) na gałęzi rework: `ml/cluster` i `ml/decomp`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F5.8:"` i `git log --oneline --grep="^F5.8N:"`.

Oprócz punktów szablonu sprawdź:
1. Testy jakości KMeans, MiniBatchKMeans i GaussianMixture na 10 innych ziarnach, na CPU i GTX 1060.
2. Float32 z przesunięciami 1e2–1e5: inertia, przypisania, log-wiarygodność, składowe PCA.
3. IncrementalPCA na losowych podziałach na partie wobec PCA na całości, z `n_components` mniejszym od liczby cech.
4. LDA z cechami współliniowymi i z klasą o jednej próbce.
5. K-730–K-732 (D-168): KMeans i MiniBatchKMeans na danych × 1e-5 i × 1e5 (ta sama jakość, liczba kroków), gęstość GaussianMixture wobec scikit-learn dla `reg_covar` od 0 do 0,1, prawdopodobieństwa LDA w float32 z przesunięciem do 1e5.
6. Znane, nie zgłaszaj ponownie: K-733 (granica 1e-12 w `whiten` i LDA), naprawa w F5.10 (D-169). Ścieżki GaussianMixture z większą regularyzacją nie obejmuje żaden test: dopisz go (D-076).
```

#### F5.9 — `recommender`: SGD na mini-partiach (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F5.9 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md D-139, D-156, K-658, K-659, K-674, K-705 i K-709.
Zakres testów: tests/ml/recommender/ (istniejący test_recommender_utils.py zostaje) i wpisy w tests/ml/contract_checks.py. Zakres naprawy: lunarlearn/ml/recommender/.
Wyrocznia: pętla SGD w NumPy w float64 napisana w teście, te same czynniki początkowe i kolejność próbek.

K-674: MatrixFactorization i BiasedMF robią na epokę jeden krok z sumą gradientów wszystkich ocen. Docstring opisuje SGD, `shuffle` nie ma wpływu, a przy 5000 ocen i domyślnym LR trening się rozbiega (inf, NaN).

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. Nowy argument `batch_size=64` (D-139). Czynniki i biasy po 1 i 3 epokach wobec pętli NumPy dla `batch_size` 1, 7 i n, `shuffle=False`, z karą i bez. Reguła kroku: suma gradientów ocen w partii (także gdy użytkownik lub przedmiot powtarza się w partii),
   kara na każdą ocenę jak dotąd. Jeśli reguła z kodu jest inna, zapisz ją w teście i zatrzymaj się tylko wtedy, gdy przeczy docstringowi.
2. `shuffle=True`: wynik zależy od ziarna i jest powtarzalny, każda ocena użyta raz na epokę.
3. Zbieżność na danych syntetycznych z macierzy niskiego rzędu (5000 ocen, domyślny LR): skończone wartości, RMSE na danych odłożonych wyraźnie niższe niż przewidywanie średniej. Oznacz `slow`, jeśli trwa ponad 2 s.
4. Kontrakt: X (n, 2) z identyfikatorami całkowitymi, identyfikatory ułamkowe, ujemne i spoza zakresu → ValueError, X (n,) → ValueError (`check_vector_X` w `skip` z powodem), przycięcie do `min_rating` i `max_rating`, `score` = R². `batch_size` niedodatni albo ułamkowy → ValueError.
   K-705: w float32 `predict` i `score` małego modelu dla identyfikatora 2^24 + 1 z tablicy NumPy i listy dają ValueError, a komunikat podaje 16777217, nie zaokrąglone 16777216. Model z tyloma użytkownikami zająłby gigabajty, więc go nie twórz.
   K-709: drugi `fit` daje to samo co nowy obiekt (`check_refit`), także gdy nowe dane mają więcej użytkowników. `n_users=None` i `n_items=None` z konstruktora zostają None, a wywnioskowane liczby trafiają do `n_users_` i `n_items_`.
5. `gpu`: ten sam przebieg na GPU z `shuffle=False` jak na CPU w tolerancji float32.
Kontrola czułości: krok raz na epokę, średnia zamiast sumy, nadpisanie zamiast sumowania przy powtórzonych indeksach, czynniki przedmiotu liczone z już zmienionych czynników użytkownika, ostatnia niepełna partia pominięta, `shuffle` bez wpływu.

COMMIT 2 — naprawa według D-139, D-156 i pkt 1, w tym K-705 i K-709.
Identyfikatory sprawdza jedna funkcja w ml/recommender/utils.py zbudowana z `_to_tensor` i `_whole_numbers`: (n, 2), int64, bez przejścia przez typ backendu. `_check_X` się tu nie nadaje. Granice sprawdź jednym odczytem hosta. Wspólną pętlę partii obu klas trzymaj w ml/recommender/utils.py, jeśli upraszcza to kod. Docstringi: wzór celu i kroku, znaczenie `batch_size` i wpływ na stabilność.
Pętlę piszesz od nowa, więc od razu w szybkiej postaci (AGENTS.md §6.1a): permutacja i jedno przestawienie danych raz na epokę, partie jako wycinki, bez odczytów hosta w pętli partii.
Na końcu `pytest`, `pytest -m "slow and not gpu and not network"`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Jeśli po F5.4–F5.9 żadna rodzina nie łamie kontraktu, zamknij K-658 i K-659.
```

##### F5.9-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F5.9 na gałęzi rework: `ml/recommender` (K-674, D-139). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompt F5.9. Zakres: commity z `git log --oneline --grep="^F5.9:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe konfiguracje (`batch_size`, `reg`, liczba czynników) wobec własnej pętli NumPy, z powtórzonymi parami użytkownik–przedmiot.
2. Stabilność przy domyślnych argumentach dla 1000–20 000 ocen i czas epoki na CPU i GTX 1060.
3. Cały rejestr tests/ml/contract_checks.py: czy obejmuje każdy publiczny estymator z `lunarlearn.ml`.
4. Znane, nie zgłaszaj ponownie: domyślne 10 epok to za mało (Z-219), zmiana na 30 w F5.10 (D-172).
```

#### F5.10 — punkt kontrolny F5 (R)

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po fazie F5 (zadanie F5.10). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów. Jedyny wyjątek to K-733–K-736 i Z-219 poniżej.

Najpierw, przed sondą, K-733 (Z-216, D-169) i K-734–K-736 (Z-217, D-170) jako T+N w dwóch commitach: testy z xfail, potem naprawa. Zakres: `ml/decomp/`, `tests/ml/decomp/` i dwa docstringi w `ml/cluster/`. Test zapasowej ścieżki GaussianMixture jest już z F5.8N-C.
- PCA, K-733: dolna granica wariancji 1e-12 w `whiten` (`transform` i `inverse_transform`) ma być względna wobec największej wariancji. Punkt wyjścia, niesprawdzony: ε²·λ_max (SVD), ε z typu backendu. Sprawdź na kopii.
  Dane stałe (λ_max = 0) dają po `whiten` dalej 0, a nie NaN.
- LDA, K-734 i K-733: zamiast `inv` i granicy 1e-12 jeden rozkład własny przeskalowanej kowariancji. Kowariancja (już z `reg_cov`) to D·R·D, D = odchylenia cech (1 dla zera), a R ma jedynki na przekątnej. R = Q·diag(λ)·Qᵀ, F = D⁻¹·Q·diag(1/√λ),
  a kierunki z λ ≤ d·ε·λ_max pomijasz (0 zamiast 1/√λ), jak `solver="svd"` w scikit-learn. Wtedy W = (M·F)·Fᵀ, b = −½·‖M·F‖² + log P(k), a rzut to F razy wektory własne Fᵀ·S_b·F. Sprawdzone na kopii (CPU i GTX 1060).
  **Nie pomijaj skalowania:** próg na samej kowariancji wycina w float32 prawdziwe cechy o małej wariancji (wine: accuracy 0,966 zamiast 1,0).
- IncrementalPCA, K-735: średnią licz dla danych minus średnia pierwszej partii (prywatny atrybut, zerowany w `_reset`), a `mean_` to suma obu. Sprawdzone na kopii. K-736: wartości własne obetnij do 0 przed `explained_variance_` i udziałami (niesprawdzone).
- Testy PCA wobec scikit-learn: iris × 1e-7, × 1 i × 1e5 z `whiten=True` (też `inverse_transform`), float64 i float32, CPU i GPU, oraz dane stałe.
- Testy LDA wobec `solver="svd"`, prawdopodobieństwa i rzut, float64 i float32, CPU i GPU: iris × 1e-7, × 1 i × 1e5, iris z cechą powtórzoną, stałą i zależną liniowo, wine i breast_cancer (cechy o bardzo różnych skalach), wszystko z `reg_cov=0`.
  Z domyślnym `reg_cov` iris i wine z cechami zależnymi liniowo.
- Testy IncrementalPCA: float32, 12 tys. próbek przy 1e4, średnia przesuwa się w trakcie o 3, partie po 4: błąd średniej do 1 ulp, wariancje wobec float64 (CPU i GPU, na GPU w razie potrzeby mniej próbek). Dane o rzędzie mniejszym od d: `explained_variance_` ≥ 0.
- `reg_cov` w LDA zostaje bezwzględne. Opisz w docstringu, że dla danych w małych jednostkach trzeba je zmniejszyć albo przeskalować dane, oraz że kierunki bez wariancji wewnątrz klas są pomijane.
- Docstringi w `ml/cluster/` (bez zmian w kodzie): pusty klaster w KMeans przechodzi do losowej próbki, a `batch_size` w MiniBatchKMeans jest przycinane do liczby próbek.
- Osobny, trzeci commit, Z-219 (D-172): domyślne `n_epochs=30` zamiast 10 w MatrixFactorization i BiasedMF (`ml/recommender/`), razem z docstringiem. To zmiana wartości domyślnej, a nie błąd, więc bez K i bez xfail: test i zmiana idą w jednym commicie.
  Test w `tests/ml/recommender/test_matrix_factorization.py`, CPU, float32, obie klasy: wszystkie argumenty domyślne, 1000 ocen z macierzy rzędu 3 (20 × 60, średnia 3, szum 0,1), RMSE na odłożonych ocenach najwyżej 0,6 błędu przewidywania średniej.
  Pomiar na 20 ziarnach (obie klasy, 200 odłożonych ocen): 10 epok 0,95–1,19, 20 epok 0,41–0,79, 30 epok 0,11–0,40, więc próg 0,6 odróżnia 30 epok od 10, ale nie od 20. Test ma padać przy 10 epokach. Istniejących testów nie zmieniaj: na kopii z 30 epokami przechodzą wszystkie testy `recommender` i kontraktu obu klas (CPU i GTX 1060).
- Po naprawie `pytest`, `pytest -m "gpu and not slow"` i `ruff check`. Dopiero na tym stanie wykonaj sondę.

Dodatkowo:
- sprawdź kryterium fazy F5 i M4 (§4): uruchom każdy publiczny estymator `lunarlearn.ml` na CPU (float64 i float32) i GPU i porównaj ze scikit-learn własnym skryptem poza repo, bez kopiowania testów fazy.
  `recommender` nie ma odpowiednika w scikit-learn, więc porównaj go z własną pętlą SGD w NumPy. Protokół sondy F4.11 opisuje STATUS.md („Punkt kontrolny F4”). Wynik zapisz jako tabelę klasa → różnica;
- sprawdź, czy K-224, K-426, K-647, K-653–K-693, K-697–K-718, K-720–K-724 i K-726–K-736 są zamknięte (K-725 jest akceptowane, D-162), a D-139–D-151, D-153–D-163, D-165–D-170 i D-172 wdrożone i opisane. K-694–K-696 czekają na pierwsze zadanie F7 (D-152): jeśli któreś zadanie F6 zmienia `Trainer` albo `SchedulerManager`, przenieś je do niego;
- K-719 (D-159): sprawdź w sondzie, które klasy `ml/` kończą `fit` nieskończonymi wagami albo NaN bez wyjątku (cechy rzędu 1e20 w float32, rozbieżny trening, także `recommender` przy zbyt dużym `lr` albo `batch_size`), i zaproponuj jedną wspólną regułę (ValueError albo ostrzeżenie) oraz zadanie, które ją wdroży.
  Wyjątek: GaussianNB z wariancją 0 daje NaN jak scikit-learn i tak zostaje (D-167). Nie zgłaszaj tego jako błędu;
- oceń regułę D-147 (AGENTS.md §6.1a): zysk i koszt optymalizacji w F5 na podstawie tabel w STATUS.md i liczby błędów z przeglądów C. Kandydatów dla F6 i F7 podaje Z-191: zmierz tych z F6 w sondzie i wpisz do promptów, a tych z F7 dopisz do szkicu w §4;
- sprawdź, czy merge `rework` → `main` po F5.2 został wykonany (D-141). Zaproponuj następny merge po F5. Sam go nie wykonuj;
- sprawdź czas domyślnego `pytest` (limit 2 min, z xdist i bez), `pytest -m "slow and not gpu and not network"` i `pytest -m "gpu and not slow"`;
- rozpisz F6 (dane) na podstawie szkicu z §4: tabela i sekcja „Faza F6” w §6 z promptami T, N i `<ID>-C`, na końcu punkt kontrolny F6. Najpierw zaproponuj wspólne kontrakty według D-129 z listą przypadków z §2 (D-141),
  a przed promptami wykonaj sondę `data/` i `tokenizer/`;
- oceń, czy kontrakt D-139 ograniczył liczbę zadań „a” wobec F4, i czy opcjonalne przeglądy C były potrzebne;
- przypomnij właścicielowi o W5 (dane `ml` dla strony) i o niewykonanym W4, jeśli dalej czeka.
Commit po akceptacji: "plan: checkpoint F5". Commity K-733–K-736 i Z-219 z początku zadania mają format "F5.10: …" i powstają wcześniej.
```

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
- Na końcu N i T+N uruchom `pytest -n 4 --dist loadfile`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wolne testy CPU według AGENTS.md §7. Uzupełnij angielskie docstringi zmienianych klas: cel, wzór, kształty, zakres wartości, typ i urządzenie wyniku, wyjątki.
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
Zadanie F6.1 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-139, D-156, D-159, D-167, D-174, K-719 i punkt „K-719” w „Punkt kontrolny F5”.
Zakres testów: tests/ml/ (wspólna tabela przypadków w nowym pliku tests/ml/test_nonfinite_state.py). Zakres naprawy: lunarlearn/ml/.

Kontrakt (D-174): `fit` (i `partial_fit`), które kończy się nieskończonym stanem modelu (NaN albo inf w wagach, średnich, składowych, czynnikach), zgłasza `ValueError`. Komunikat podaje klasę, atrybut i radę: przeskaluj dane, zmniejsz `lr`, użyj float64.
Po błędzie świeży obiekt daje przy `predict` i `transform` RuntimeError jak przed `fit`. Obiekt dopasowany wcześniej zachowuje poprzedni model.
Wyjątek: GaussianNB z wariancją 0 daje NaN dopiero w prawdopodobieństwach, jak scikit-learn (D-167), i `fit` tego nie zgłasza. Średnia albo wariancja, która sama jest nieskończona, jest błędem także tam.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True, reason="K-719").
1. Cechy × 1e20 w float32, CPU i `gpu`: LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression, GaussianNB, PCA, IncrementalPCA, LDA, KMeans, MiniBatchKMeans, GaussianMixture. Dziś pierwsze siedem (na GPU także IncrementalPCA i LDA) kończy bez wyjątku, a trzy klastrowania dają
   niejasny `ValueError: probabilities contain NaN`. Każda ma dać ten sam rodzaj błędu z nazwą klasy. LDA na CPU daje dziś `LinAlgError`: też ValueError. NaN i inf w samych danych dalej zgłasza wspólna kontrola wejścia, z dotychczasowym komunikatem.
2. Rozbieżny trening na zwykłych danych: LogisticRegression (`lr=1e3`, cechy rzędu 100), LinearSVC i LinearSVR (`lr` > 2/`reg`), MatrixFactorization (`lr=0.1`, jedna partia 2000 ocen, oceny rzędu 300), BiasedMF (`lr=0.5`, oceny rzędu 300).
3. Drugi `fit`, który się nie udaje, po udanym pierwszym: predykcje takie same jak przed nim. Pierwszy nieudany: RuntimeError w `predict`.
4. Brak fałszywych błędów: GaussianNB z jedną próbką i z cechą stałą w klasie (D-167), cechy × 1e15 w float64 i cechy × 1e-20 w float32 dla klas, które dziś dają tam skończony stan. Listę ustal uruchomieniem.
5. Test pilnujący kompletności: każdy publiczny estymator z `lunarlearn.ml` jest w tabeli albo na jawnej liście wyjątków z powodem (np. drzewa, KNN, `DBSCAN` z F6.0a i skalery, których stan to wartości z danych).
Kontrola czułości: kontrola tylko pierwszego atrybutu, kontrola tylko NaN bez inf, kontrola po nadpisaniu poprzedniego modelu, pominięta w `partial_fit`, pominięty bias, wyjątek dla GaussianNB rozszerzony na średnie.

COMMIT 2 — naprawa. Jedna funkcja w ml/base.py, np. `_check_finite_state(estimator, **arrays)`, wzorowana na `_check_finite`. Zbiera warunek ze wszystkich tablic w jedną wartość i robi jeden odczyt hosta na `fit`. Wołają ją klasy z tabeli na końcu `fit`, przed przypisaniem stanu.
Tam, gdzie trening zmienia wagi w miejscu, sprawdź wynik i przy błędzie przywróć poprzednie referencje. Nie sprawdzaj w pętli treningu. KMeans, MiniBatchKMeans i GaussianMixture muszą zgłosić błąd przed losowaniem centrów z nieskończonych odległości.
Zmierz `fit` LinearRegression i GaussianNB przed i po (1000 × 20, CPU i GTX 1060). Wpis w STATUS.md: tabela klasa → komunikat.
```

##### F6.1-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.1 na gałęzi rework: nieskończony stan po `fit` w `ml` (K-719, D-174). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.1. Zakres: commity z `git log --oneline --grep="^F6.1:"`.

Oprócz punktów szablonu sprawdź:
1. Każdy estymator z `lunarlearn.ml` na cechach × 1e10, 1e15, 1e20 i 1e30 w float32 i float64, CPU i GTX 1060: `fit` daje skończony stan zgodny ze scikit-learn w float64 albo ValueError, nigdy po cichu złe wagi.
2. Fałszywe błędy: poprawne modele ze skrajnymi, ale skończonymi wagami.
3. Stan po nieudanym `fit` i `partial_fit`: poprzedni model, `score`, ponowny udany `fit`.
4. Koszt kontroli na GPU i liczbę odczytów hosta w `fit`.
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
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.2. Zakres: commity z `git log --oneline --grep="^F6.2:"`.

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
Zadanie F6.4 (typ T — tylko testy, z jednym osobnym commitem w pyproject.toml). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-059, D-173 (pkt 1, 3, 6, 7 i 10), K-745–K-748 i Z-191.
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
8. Testy ochronne przed optymalizacją w F6.4N: ArrayDataset, SubsetDataset nad nim, `to_tensor=True`, tablice o typach uint8, int64, float16, float32 i float64, X bez cech (n,), Y skalarne i one-hot. Klasa użytkownika, która dziedziczy po ArrayDataset i zmienia `__getitem__`, dostaje wywołanie swojej metody dla każdej próbki.
   Zmiana `loader.mean` między epokami i przełączenie CPU/GPU między epokami działają.
Kontrola czułości: sprawdzanie długości pominięte dla jednej kolumny, `random` zamiast generatora NumPy, koniec tekstu gubiony, klucze w odwrotnej kolejności, maska dopełnienia odwrócona, etykiety LM bez przesunięcia, `drop_last` ignorowane w strumieniu, partia pobrana bez `__getitem__` podklasy, `mean` zapamiętane na stałe.
```

#### F6.4N — naprawa zbiorów, collate i `DataLoader`

**Agent · effort:** Codex · high

```text
Zadanie F6.4N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6.
Napraw: K-745–K-748 i pozostałe K z xfaili F6.4. Kontrakt: D-173 i prompt F6.4. Zakres zmian: lunarlearn/data/dataloader/ i lunarlearn/data/augmentation/__init__.py (eksport `ApplyToXY`).
- Kontrole długości rób w konstruktorze jedną wspólną funkcją z `utils.py`. PairedDataset już to sprawdza, więc przenieś go na nią.
- Namedtuple: `type(x)(*pola)`, gdy typ ma `_fields`, w jednej funkcji pomocniczej używanej przez `_collate`, `to_backend` i `_to_tensor_tree`.
- `_collate` dla słowników: kolejność kluczy pierwszej próbki, potem nowe klucze w kolejności pojawienia się.
- `_try_stack_np` i `_try_stack` łapią każdy wyjątek. Zawęź je do niezgodnych kształtów, żeby inne błędy były widoczne.
- Wspólny krok partii w `DataLoader.__iter__` (collate, przeniesienie, normalizacja, `Tensor`) jest w kodzie trzy razy. Zostaw jedną metodę.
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
Zakres: commity z `git log --oneline --grep="^F6.4:"` i `git log --oneline --grep="^F6.4N:"`.

Oprócz punktów szablonu sprawdź:
1. Partie przed i po F6.4N bitowo takie same dla losowych zbiorów, typów i rozmiarów partii, na CPU i GTX 1060. Krótki trening MLP z tym samym ziarnem daje te same wagi.
2. Szybka ścieżka: podklasy ArrayDataset, SubsetDataset nad SubsetDataset, AugmentedDataset i CacheDataset nad ArrayDataset, indeksy ujemne i NumPy.
3. Wszystkie `collate_*` na partiach z pustym ciągiem, jedną próbką i różnymi zestawami kluczy.
4. Pamięć: `DataLoader` nie trzyma poprzednich partii ani kopii całego zbioru na GPU.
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
Napraw: K-750–K-753, K-755 w image.py, K-757 i pozostałe K z xfaili F6.5. Kontrakt: D-173 i prompt F6.5. Zakres zmian: lunarlearn/data/augmentation/base.py, image.py, utils.py oraz `ImageDataset` i `CSVImageDataset` w data/dataloader/datasets.py.
- Losowanie: `_rand`, `_randint`, `_choice` i `_permutation` z utils.py przestaw na `np.random` i używaj ich w całym `base.py` i `image.py` (z dodaną `_uniform`). Szum i pola przesunięć losuj w NumPy i przenoś na urządzenie obrazu. Te pomocniki są też w `tabular.py`, `time.py` i `text.py`, więc uruchom całe `tests/data/`.
- Urządzenie: moduł tablic bierz z wejścia (`backend.get_array_module(img)`), a nie z `backend.xp`. Wspólne przygotowanie obrazu (typ, skala, urządzenie) zostaje w `_as_float_img`. Pomocniki geometrii dostają już przygotowany obraz.
- Macierze 2×3 i homografię licz na hoście w zwykłych liczbach. `_homography_from_4pts` rozwiązuje układ 8×8 w NumPy w float64 (K-751).
- Normalize trzyma `mean` i `std` w NumPy, a przenosi je przy wywołaniu.
- Mixup i cutmix: wspólna kontrola etykiet w utils.py, bo F6.6 użyje jej w `timeseries_mixup_batch` i `tabular_mixup_batch`. `_one_hot_if_needed` już istnieje: wykorzystaj ją, ale liczby klas nie zgaduj z danych.
- Docstringi: zakres [0, 1], miejsce Normalize (po transformacjach koloru, które przycinają do [0, 1]), a w RandomApply i RandomChoice uwaga, że obraz uint8, którego nie obejmie wylosowana transformacja, zostaje nieprzeskalowany.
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
```

#### F6.6 — augmentacja szeregów, tabel i tekstu (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F6.6 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F6” w §6 oraz w docs/STATUS.md D-173 (pkt 1–4 i 9), K-749, K-754, K-755 i K-756.
Zakres testów: tests/data/augmentation/test_time.py, test_tabular.py i test_text.py. Zakres naprawy: lunarlearn/data/augmentation/time.py, tabular.py, text.py i ich pomocniki w utils.py. Losowanie na hoście i kontrola etykiet mixup są już w utils.py po F6.5N.
Jeśli testy samych tabel znajdą więcej niż ok. 6 nowych K, zrób tylko COMMIT 1 i zgłoś propozycję podziału naprawy.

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
```

##### F6.6-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F6.6 na gałęzi rework: augmentacja szeregów, tabel i tekstu (K-749, K-754–K-756, D-173). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompt F6.6. Zakres: commity z `git log --oneline --grep="^F6.6:"`.

Oprócz punktów szablonu sprawdź:
1. SMOTE, Borderline-SMOTE i ADASYN na losowych danych: geometria nowych próbek, rozkład po sąsiadach i klasach, kilka klas mniejszościowych, etykiety ujemne.
2. Szeregi o długości 1, 2 i 1000, jeden i wiele kanałów, wszystkie parametry na granicach zakresu.
3. Podział i składanie tekstu na kilku akapitach prawdziwego tekstu, także z wierszami i wieloma odstępami.
4. Ta sama wartość na CPU i GTX 1060 przy tym samym ziarnie.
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
Napraw: K-030, K-225, K-227–K-229, K-758, K-759 i pozostałe K z xfaili F6.7. Kontrakt: D-173 i prompt F6.7. Zakres zmian: lunarlearn/data/synthetic/.
- Generatory liczą w NumPy: `_get_rng` zwraca `np.random.RandomState`, pomocniki używają `np`, a gotowe tablice przenosi na aktywne urządzenie jedna funkcja (`backend.to_device`). Wyniki na GPU przy tym samym ziarnie się zmienią, a na CPU mają zostać takie same, poza naprawianymi błędami. Sprawdź to porównaniem z wersją przed zmianą.
  Samo to usuwa K-225 i większość odczytów hosta. Pomiar z sondy (CPU / GTX 1060): `make_shapes_shortcut` (100 próbek) 37 / 1355 ms, `make_copy_task` (500) 11 / 666 ms, `make_bars_stripes` (200) 31 / 715 ms.
- K-227: `_get_rng(random_state)`. K-228: jeden sposób wywołania `_triangle_mask(yy, xx, cy, cx, size, theta, dtype)`, które zwraca (maska, wierzchołki). K-229: odrzuć `pos == n_informative` przed odczytem `inf_sorted[pos]`. Próbne poprawki tych trzech i K-225 działały w sondzie na CPU i GPU, a `make_regression` odtwarzało współczynniki do 1e-6.
- K-758: `_apply_color` nadpisuje piksele wewnątrz maski. Sprawdź wszystkie wywołania, także te, w których rozjaśnianie jest zamierzone (`_add_watermark` zostaje).
- K-759: przy „who” losuj liczebności, aż skrajna wartość będzie jedna (przy `max_count=0` ValueError). Przy „How many more” pytaj o osobę, która ma więcej, a różnica 0 jest dozwolona.
- K-030: eksport `train_test_split_interactions` w `__init__.py` i `__all__` oraz docstring. `_upsample_repeat` jest w utils.py zdefiniowane dwa razy: zostaw jedno.
Optymalizacja (AGENTS.md §6.1a), osobny commit: pętle po próbkach w generatorach tabel i sekwencji, jeśli da się je zastąpić bez zmiany kolejności losowań. Generatory obrazów zostają przy pętli po obiektach.
```

##### F6.7N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F6.7 (testy) i F6.7N (naprawa) na gałęzi rework: `data/synthetic`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F6.7:"` i `git log --oneline --grep="^F6.7N:"`.

Oprócz punktów szablonu sprawdź:
1. Obejrzyj po kilka próbek każdego generatora obrazów z narysowaną maską, ramką i etykietą (zapis PNG poza repo).
2. Każdy generator z domyślnymi argumentami na CPU i GTX 1060: czas, te same wartości.
3. Własne sprawdzenie etykiet z danych (bez testów fazy) na 20 ziarnach i skrajnych argumentach: jeden kształt, kształt wielkości obrazu, bardzo mały obraz, jedna klasa.
4. Czy proste modele uczą się tych danych: MLP na XOR i spiralach, mała CNN na `make_shapes`.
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

#### F6.8N — naprawa loaderów

**Agent · effort:** Codex · high

```text
Zadanie F6.8N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F6” w §6.
Napraw: K-059, K-442, K-760 i pozostałe K z xfaili F6.8. Kontrakt: D-173 i prompt F6.8. Zakres zmian: lunarlearn/data/datasets/ i `WordNetSynonyms` w data/augmentation/utils.py.
- `_download` odrzuca pusty plik przed `os.replace`. MD5 podawaj wszędzie tam, gdzie jest znane. Kontrolę cache robi tylko `_download`, więc usuń z loaderów własne `os.path.exists`. California i MNIST mają osobne pętle po adresach: użyj jednej.
- Adresy sprawdzone 2026-12-25: California `https://ndownloader.figshare.com/files/5976036`, Olivetti `https://ndownloader.figshare.com/files/5976027` (`.mat`), Titanic `https://api.openml.org/data/download/16826755/phpMYEkMl` (ARFF, 118 039 bajtów). Pobierz każdy raz, policz MD5, wpisz je do kodu i zanotuj w STATUS.md.
- Titanic: mały czytnik ARFF w utils.py z biblioteką `csv` (`quotechar="'"`). Diabetes: podział po odstępach.
- Rozpakowanie do katalogu tymczasowego obok celu, a potem `os.replace`, tak jak w `_download`. `tarfile.extractall(..., filter="data")` i kontrola ścieżek w zip, bo archiwum pochodzi z sieci.
- Nie wyłączaj sprawdzania certyfikatów. MovieLens na komputerze właściciela odrzuca certyfikat serwera: jeśli dalej tak jest, zostaw loader, daj czytelny błąd i opisz to w STATUS.md.
- Zmienna `MYML_DATA` i katalog cache zostają, bo używa ich pod (docs/REMOTE_GPU.md).
Na końcu uruchom też `pytest -m network` z zakresu zadania i podaj wynik. Zbiór, którego adres nie działa mimo prób, zapisz jako K z datą.
```

##### F6.8N-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F6.8 (testy) i F6.8N (naprawa) na gałęzi rework: `data/datasets`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F6” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F6.8:"` i `git log --oneline --grep="^F6.8N:"`.

Oprócz punktów szablonu sprawdź:
1. Małe zbiory pobrane od zera do pustego katalogu: wartości wobec scikit-learn, drugie wywołanie bez sieci.
2. Przerwania: wyjątek w trakcie pobierania, rozpakowania i zapisu, dwa procesy naraz.
3. Archiwum ze ścieżką `../` i z dowiązaniem.
4. Zgodność formatów z plikami, których testy nie pobierają (CIFAR, SVHN, STL-10): porównaj z opisem na stronie zbioru.
```

#### F6.9 — punkt kontrolny F6 (R)

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po fazie F6 (zadanie F6.9). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów.

Dodatkowo:
- sprawdź kryterium fazy F6 (§4): każda publiczna klasa i funkcja z `lunarlearn.data` i `lunarlearn.tokenizer` uruchomiona na CPU i GPU własnym skryptem poza repo, wynik wobec wyroczni albo własności jako tabela. Protokół sondy opisuje „Punkt kontrolny F5” w STATUS.md;
- sprawdź, czy K-030, K-059, K-225, K-227–K-229, K-442, K-719 i K-737–K-762 są zamknięte, a D-173–D-175 i część F6 z D-176 (wszystkie sześć części F6.0a) wdrożone i opisane;
- jeden przebieg od danych do modelu na CPU i GPU: zbiór ze zdjęciami z dysku, augmentacja, `DataLoader`, mixup, krótki trening małej CNN, oraz tekst, BPE, `PackedSequenceDataset` i mały GPT. Porównaj czas epoki z pomiarami z „Punkt kontrolny F5” (Z-191);
- sprawdź wynik zmian ziarna: czy przykłady M1–M3 w `examples/` dalej osiągają progi (M1 lokalnie, M2 i M3 tylko, jeśli jest pod);
- oceń, czy kontrakt D-173 ograniczył liczbę zadań „a”, i czy opcjonalne przeglądy C były potrzebne;
- sprawdź czas `pytest -n 4 --dist loadfile` (limit 2 min, D-175), zwykłego `pytest`, wolnych testów CPU i `pytest -m "gpu and not slow"`;
- rozpisz F7 (zoo modeli) na podstawie szkicu z §4: tabela i sekcja „Faza F7” w §6 z promptami T, N i `<ID>-C`, zadania [PLAN] jako P + E, na końcu punkt kontrolny F7. Pierwsze zadanie to schedulery w `Trainer` (K-694–K-696, D-152). F7 jest duża, więc zaproponuj też dodatkowy krótki punkt kontrolny w środku fazy.
  Najpierw zaproponuj wspólny kontrakt zoo według D-129 z listą przypadków z §2 (D-141), a przed promptami wykonaj sondę: utwórz każdy model, zrób forward, backward i jeden krok na CPU i GPU, policz parametry wobec torchvision albo publikacji. Zmierz `nms_xyxy` i `build_targets_per_scale` (Z-191);
- ustal z właścicielem, które przebiegi F7 wymagają poda z RTX 4090 (AGENTS.md §4.1), i dopisz to do linii „Agent · effort”;
- zaproponuj następny merge `rework` → `main` po F6. Sam go nie wykonuj;
- przypomnij właścicielowi o W6 (`data.samples`) oraz o niewykonanych W4 i W5, jeśli dalej czekają.
Commit po akceptacji: "plan: checkpoint F6".
```

### Dalej

Prompty dla fazy F7 dopisze punkt kontrolny F6.9 (wpis wyżej). Jeśli doszedłeś tutaj, a sekcji „Faza F7”
nie ma — F6.9 nie został wykonany albo nie dokończył zadania.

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
