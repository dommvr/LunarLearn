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
| **Fazy** (F0–F10) i **kamienie milowe** (M0–M5) | stałe; kolejność zmieniaj tylko z ważnego powodu | Ty |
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

Zadania faz szkicowych (F9 i F10) dostaną agenta i effort przy rozpisywaniu w punkcie kontrolnym (R).

---

## 3. Kamienie milowe

| ID | Kryterium | Faza |
|---|---|---|
| M0 | Wszystkie podpakiety się importują; ops + autograd zgodne z PyTorchem; `use_gpu()` po imporcie działa | koniec F1 |
| M1 | MLP na MNIST ≥ 97% test acc. przez `Trainer`, na CPU i GPU | koniec F2 |
| M2 | Mała CNN na CIFAR-10 ≥ 70% test acc. | F3 |
| M3 | Mały GPT na poziomie znaków generuje sensowny tekst | F3 |
| M4 | Estymatory `ml` zgodne ze scikit-learn | F5 |
| M5 | Portfolio-ready, `rework` → `main` | F10 |

Merge `rework` → `main` po M1 wykonano w F2.9, po M3 w F3.14, a po F3 po F3.27 (`f2c9647`), wszystkie na polecenie właściciela (D-078). Merge po F4 wykonano po F5.2a-C (`ee7ed12`), żeby `main` nie dostał K-656 (D-141), a po F5 po F5.10 (`a1a0fe3`, D-175). Merge po F6 wykonano po F7.0a (`5a23668`), bo naprawia ono K-887 (D-204). Merge po F7 proponuje F7.18 po commicie „plan: checkpoint F7” (D-249). Następne merge proponuje punkt kontrolny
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
Wyniki sondy i pomiary opisuje STATUS.md („Punkt kontrolny F5”), a K-737–K-762 docs/archive/F6.md.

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
| F7.2 | T+N | `Trainer`, `accuracy` i metryki: pominięte pozycje, oś klas na końcu, średnia ważona liczbą liczonych pozycji (D-176). Osobne commity: głowica-funkcja poza zapisywanym stanem (D-206), scheduler usunięty z listy traci ręczną rejestrację (D-207) | `torch` CrossEntropy na całej epoce naraz, scikit-learn, przebieg bez przerwy | K-909, K-914, K-915, Z-254, Z-255 | Codex · high, C: Claude Code · high |
| F7.2a | T+N | `IoU` i `DiceCoefficient` w `Trainer(metrics=…)` po spłaszczeniu pikseli (regresja z F7.2) i `ignore_index` straty jako zwykła liczba (D-209) | scikit-learn, `torch` CrossEntropy | K-916, K-917, Z-256, Z-257 | Codex · medium |
| F7.3 | F | EMA wag modelu jako callback w `train/callbacks/` (D-176) | `torch.optim.swa_utils.AveragedModel` | — | Codex · high, C: Claude Code · high |
| F7.3a | T+N | `ModelEMA`: poprawna średnia na GPU, wektor `u` ze `SpectralNorm`, błąd z nazwą leniwej warstwy, szybsza aktualizacja na CPU (D-211) | `torch.optim.swa_utils.AveragedModel` | K-918–K-921, Z-258, Z-259 | Codex · medium |
| F7.4 | T+N | Wspólne części Transformera: `bias`, `RMSNorm`, SwiGLU, głowa bez dodatkowej warstwy, bias projekcji łatek, maska przyczynowa z bufora | torch, liczby parametrów, M3 bitowo bez zmian | K-888, K-908 (attention, łatki), K-525 (argument), Z-165 | Codex · xhigh, C: Claude Code · high |
| F7.5 | T+N | ResNet, ResNeXt, RegNet | liczby parametrów i kształty z torchvision, bloki wobec torch | K-233, K-304, K-490–K-494, K-907, Z-101 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.5a | T+N | Wczytany bufor zachowuje typ modelu (`Module.load_state_dict`, D-215) | `torch` `load_state_dict` | K-927, Z-263 | Codex · medium |
| F7.6 | F | `ceil_mode` w poolingu, `kernel_5x5` w Inception V1, GoogLeNet według torchvision (D-103) | torch, 6 624 904 parametrów | K-502–K-504, Z-104 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.7 | T+N | EfficientNet, ConvNeXt, MobileNetV2, VGG, AlexNet | liczby parametrów z torchvision, bloki wobec torch | K-546, K-906, K-908 (ConvNeXt), Z-118 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.8 | T+N | ViT-B/16, DeiT, Swin | liczby parametrów z torchvision i timm, blok wobec torch | K-035, K-525, K-527, K-528, K-908 (ViT, DeiT), K-910 (vision), K-922, K-924, Z-107, Z-108, Z-260 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.9 | T, N | GPT-2, LLaMA, BERT, T5 i jedno wspólne `generate` | torch, liczby parametrów, generowanie bez cache | K-269, K-417, K-470, K-648, K-888–K-890, K-909 (wyjście), K-910 (`Embedding`), K-926, Z-087, Z-262 | Codex · high, C: Claude Code · high |
| F7.10 | R | Krótki punkt kontrolny w środku fazy: ResNet-18 na CIFAR-10 i mały GPT-2 do L3, zaległe M2, M3 i pełne `pytest -m gpu`, pomiary Z-170 i Z-176 | progi L3 z promptu | Z-170, Z-176 | Claude Code · xhigh, pod RTX 4090 |
| F7.10a | N | Optymalizacje, każda w osobnym commicie: konwolucje grupowe bez pętli po grupach, `RMSNorm`, `GroupNorm` i `InstanceNorm` jako jeden węzeł, krok dekodowania w `Transformer` i kopiowanie prefiksu w `generate` (D-224–D-226) | istniejące testy, dekodowanie bitowo bez zmian, `compare.py` | Z-267, Z-271–Z-273 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.10b | T+N | Poprawność modeli językowych: `Transformer` i BERT bez nieużywanych warstw (`ModelEMA`), wspólna waga BERT przy odczycie stanu, walidacja argumentów `generate` i długości źródła T5 (D-225, D-226) | `AveragedModel`, konflikt kopii, zgodność z int, M3 bitowo bez zmian | K-935–K-938, Z-269, Z-270, Z-274 | Codex · high |
| F7.10c | T+N | `GaussianNB`: zerowa wariancja stałej cechy na każdej karcie. Osobny commit: marker `slow` dla testów ponad ok. 2 s (limit D-175) | własność z docstringu, czas zestawu CPU | K-939, Z-275 | Codex · medium |
| F7.10d | S | Szybki zestaw CPU: kolekcja bez wykluczonych testów GPU i start bez `torch._dynamo` (D-229) | identyczna lista wybranych testów, mediana czasu z co najmniej 3 przebiegów | Z-279 | Codex · medium |
| F7.11 | T+N | U-Net i DeepLabV3+ | kształty, torch dla bloków, IoU na danych syntetycznych | K-901 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.12 | T+N | DDPM: harmonogram, średnia rozkładu a posteriori, próbkowanie, trening 2D z EMA | wzory z publikacji, rozkład próbek | K-902, K-903 | Codex · high, C: Claude Code · high |
| F7.12a | T+N | DDPM: test L3, który wykrywa brak skupisk, kontrola zakresu t, eksport `DiffusionSchedule` i `UNetEpsPredictor` (D-232) | dokładny predyktor mieszaniny, równomierny pierścień jako próba negatywna | K-944, K-945, Z-282, Z-283 | Codex · medium |
| F7.13 | T, N | GAN: modele, `GAN.step`, EMA, AMP, kary drugiego rzędu jako `NotImplementedError` | pętla torch, mieszanina gaussów | K-255, K-256, K-894–K-897, Z-066 | Codex · high, C: Claude Code · high |
| F7.13a | T+N | GAN: kary aktywacji w `GAN.step`, `truncation` i `distribution` w `generate` (D-234), pomiar kary bez wpisu na listę kar aktywacji, błędy zamiast cichego kroku, opis wznowienia (D-235) | pętla torch z karą, `sample_noise` z tym samym ziarnem, przebieg bez pomiaru | K-951–K-954, Z-284, Z-285 | Codex · medium |
| F7.13b | T+N | Kary aktywacji w precyzji głównej przy AMP, pomiar i ewentualne przyspieszenie `Module.named_modules()` (D-236) | przebieg bez AMP, `compare.py` | K-955, Z-286 | Codex · medium |
| F7.13c | T+N | Szybsze `Module.named_parameters()` i `parameters()`, wywoływane 3 razy w każdej partii `Trainer` (D-237) | dotychczasowe przejście na losowych grafach, torch (kolejność i nazwy), `compare.py` | Z-287 | Codex · medium |
| F7.14 | T+N | Detekcja: ramki, NMS i cele na hoście, `YOLOLoss`, YOLOv3 | wzory, prosta pętla NMS, torch BCE z logitami | K-891, Z-191 | Codex · high, C: Claude Code · high |
| F7.14a | T+N | `YOLOLoss` w precyzji głównej, skończone i niezerowe gradienty skrajnych ramek, cele z `Tensor`, NaN w wynikach NMS (D-240) | torch na ramkach nieprzyciętych, float32 bez `autocast`, gradient numeryczny | K-961–K-965, Z-288 | Codex · high |
| F7.15 | T, N | Faster R-CNN: kotwice, RPN, `RoIAlign` z gradientem, inferencja (trening w F8) | wzór RoIAlign, ręczne ramki, gradient numeryczny | K-892, K-893 | Codex · high, C: Claude Code · high |
| F7.15a | T+N | Faster R-CNN: `RoIAlign` zgodny z kotwicami, bez ramek o zerowym polu, położenia próbek w precyzji głównej, przycinanie do W i H (D-242) | funkcja liniowa położenia, `grid_sample`, ręczne ramki, float32 bez `autocast` | K-970–K-974, Z-289 | Codex · high |
| F7.16 | T, N | Finetuning: LoRA, BitFit, adaptery, prompty. Pomiar kroku z zamrożonym trzonem (D-126) | wzór LoRA, torch, niezmienność zamrożonych wag | K-898–K-900, K-923, K-925, K-975–K-981, Z-184, Z-290 | Codex · high, C: Claude Code · high |
| F7.16a | T+N | Finetuning: LoRA na zwykłych macierzach `W` w modelach z normami i splotami, `generate` z promptem, docstringi odstępstw od publikacji (D-247) | lista macierzy 2D z modelu, pętla zachłanna przez forward wrappera, publikacje | K-982, K-983, Z-292, Z-293 | Codex · high |
| F7.17 | T+N | CLIP, DINO, `ConvLSTMClassifier`, skrypty `examples/train_*.py` | torch, wzory z publikacji | K-026, K-904, K-905, K-931, Z-265 | Codex · high, C: Claude Code · high (opcjonalny) |
| F7.18 | R | Punkt kontrolny F7 → rozpisanie F8 | | | Claude Code · xhigh, pod RTX 4090 |

**Zależności:** F7.0 pierwsze (krótszy STATUS.md i zapas czasu w zestawie CPU). F7.0a niezależne, po nim propozycja merge. F7.1 → F7.2 → F7.2a → F7.3 → F7.3a (`Trainer` i `ModelEMA`), wszystkie przed zadaniami, które trenują przez `Trainer`.
F7.4 → F7.8 i F7.9 (wspólne bloki). F7.2 → F7.9 i F7.11 (padding, oś klas). F7.2a → F7.11 (IoU w `Trainer`). F7.5 → F7.5a → F7.6 (wspólny zestaw testów zoo bez obejścia K-927). F7.5 i F7.9 → F7.10 (modele trenowane na podzie). F7.10 → F7.10a → F7.10b (ten sam plik `transformer.py`). F7.10a najlepiej przed F7.11 (szybsze sploty grupowe i normalizacje w treningach). F7.14 → F7.14a → F7.15 (ten sam plik `detection/utils.py`). F7.10b → F7.16 (kontrola leniwego modelu). F7.10c jest niezależne, a czas zestawu mierzy po F7.10a i F7.10b. F7.10c → F7.10d, które nie blokuje F7.11. F7.3a → F7.10, F7.12 i F7.13 (EMA na GPU). F7.11 → F7.12 (DDPM używa U-Net). F7.12 → F7.12a, które nie blokuje F7.13, ale musi być przed F7.18 (trening DDPM na innym ziarnie) i W7. F7.13N → F7.13N-C → F7.13a (ten sam plik `gan.py`) → F7.13b (kary aktywacji, pomiar kroku GAN). F7.13b nie blokuje F7.14, ale musi być przed F7.18 (treningi z AMP). F7.13b → F7.13c (ten sam plik `module.py`), które nie blokuje F7.14, ale musi być przed F7.16 (pomiar kroku z zamrożonym trzonem). F7.14 → F7.15 (NMS i kodowanie ramek). F7.15N-C → F7.15a, które nie blokuje F7.16, ale musi być przed F7.18 i treningiem Faster R-CNN w F8. F7.8 → F7.17 (DINO i CLIP używają ViT).

**Kryterium ukończenia fazy:** każda publiczna klasa i funkcja z `lunarlearn.train.models`, `lunarlearn.train.finetuning` i `lunarlearn.nn.gans` tworzy się z domyślnymi argumentami albo z argumentami z docstringu, spełnia D-203 na CPU i GPU i ma test wobec wyroczni albo własności (co najmniej L1).
Liczba parametrów zgadza się z torchvision albo publikacją, a odstępstwo opisuje docstring. Do L3 dochodzą ResNet, mały GPT-2, U-Net, DDPM (dane 2D), GAN (mieszanina gaussów) i LoRA. K z tabeli są zamknięte.
`pytest -n 4 --dist loadfile` mieści się w 120 s (mediana, D-230).

### F8 — Rdzeń, wydajność i pochodne 2. rzędu

Zadania w kolejności wykonania, rozpisane w punkcie kontrolnym F7.18 (D-249). „T, N” to dwie sesje i dwa osobne commity, „T+N” jedna sesja i dwa commity. Funkcje z backlogu, które nie wymagają zmian w rdzeniu, przeszły do F9 (Z-297).
Wyniki F7.18 (sonda D-203, pomiary na podzie, czas zestawu CPU) opisuje STATUS.md („Punkt kontrolny F7 (F7.18)”). Pod RTX 4090 mają tylko F8.7 E, F8.14 i F8.15 (D-249). Pozostałe zadania liczą na GTX 1060.

| ID | Typ | Zakres | Wyrocznia | K i Z | Agent · effort |
|---|---|---|---|---|---|
| F8.0 | S | Archiwum F7. Osobne commity: marker `slow` dla testów dłuższych niż ok. 1,5 s (Z-296), model procesora hosta i `nproc` w `remote_gpu.py check` (Z-294) | wiersze przeniesione 1:1, czas zestawu CPU, test skryptu | Z-294, Z-296 | Codex · medium |
| F8.1 | T+N | Rdzeń: gradient `mean` i strat dla float16 z ponad 65 504 elementami, `Tensor` z obcą kolejnością bajtów, wczytany gradient i rzutowanie w `load_state_dict` `Parameter` i `Tensor` (D-215), docelowy rozmiar w `ops.upsample` | wzór, torch (`interpolate`, `load_state_dict`), gradient numeryczny, `compare.py` | K-764, K-852, K-928, K-929, Z-226, Z-245, Z-264, Z-281 | Codex · xhigh, C: Claude Code · high |
| F8.2 | F | Dwukierunkowe `RNN`, `LSTM` i `GRU` (D-176) | `torch.nn.RNN`, `LSTM`, `GRU` z `bidirectional=True` | — | Codex · high, C: Claude Code · high |
| F8.3 | T+N | Zamrożona waga poza grafem: krótszy backward z zamrożonym trzonem (D-246) | gradient numeryczny, torch z `requires_grad_(False)`, `compare.py` | Z-291 | Codex · xhigh, C: Claude Code · high |
| F8.4 | T+N | Historia LR w `Trainer`, ramki NumPy w `RoIAlign` na GPU, linia bazowa testu L3 DDPM, skrajne dane w `ml`, FID na GPU, przerwany `fit` pod AMP | wzory LR, przebieg na CPU, scikit-learn w float64, własności | K-766, K-767, K-769, K-778, K-994, K-995, Z-228, Z-230, Z-295 | Codex · high, C: Claude Code · high |
| F8.5 | N | Optymalizacje, każda w osobnym commicie: `LAMB` i `AdaNorm` bez odczytu hosta, drzewa z `sample_weight` na GPU, k-means++ bez odczytu hosta, `DBSCAN` na CPU | istniejące testy, `compare.py` | Z-180, Z-211, Z-218, Z-227 | Codex · high, C: Claude Code · high (opcjonalny) |
| F8.6 | T+N | Loadery tekstu: 20 Newsgroups (i IMDB, jeśli zysk podobny) czytane z archiwum, kolejność plików niezależna od systemu | teksty, etykiety i podział jak przed zmianą, odwrócone `os.listdir` | K-913, Z-253 | Codex · high |
| F8.7 | [PLAN] P + E | Kernele CUDA: krok Adama, LayerNorm i BatchNorm, im2col i col2im dla 3×3 i depthwise, ReLU, GELU i softmax jako przykłady (D-026) | wersja CuPy, torch, `scripts/benchmark.py`, `nsys` | Z-170, Z-184, Z-278 | P: Claude Code · xhigh; E: Codex · xhigh, pod RTX 4090; C: Claude Code · xhigh po każdej sesji |
| F8.8 | F | Trening Faster R-CNN: `targets=`, dobór próbek RPN i głowicy, straty, L3 na syntetycznych kształtach (D-204) | wzory z publikacji, ręczne ramki, pętla torch dla strat | — | Codex · high, C: Claude Code · high |
| F8.9 | T+N | Kary aktywacji wewnątrz segmentu `checkpoint` (D-136 pkt 1, wariant (b)) | przebieg bez `checkpoint` | Z-157 | Codex · xhigh, C: Claude Code · high |
| F8.10 | [PLAN] P + E | Pochodne 2. rzędu: `create_graph` w backward i gradient gradientu (D-008) | `torch.autograd.grad(create_graph=True)`, różnice skończone gradientu w float64 | K-014 | P: Claude Code · xhigh; E: Codex · xhigh; C: Claude Code · xhigh |
| F8.11 | T+N | Odmrożenie regularyzatorów `Jacobian`, `HessianTrace` i `Contractive` (D-127, D-136 pkt 7) | `torch.autograd.functional` (`jacobian`, `hvp`), dokładny ślad wobec estymatora Hutchinsona | K-014 (reszta), K-644, Z-161 | Codex · high, C: Claude Code · high (opcjonalny) |
| F8.12 | T+N | Kary WGAN-GP i R1 z gradientem wag dyskryminatora | pętla torch z `create_graph=True`, mieszanina gaussów | K-894 | Codex · high, C: Claude Code · high |
| F8.13 | T, N | Kwantyzacja: odmrożenie (D-009) | wzór fake quantization, `torch.fake_quantize_per_tensor_affine`, STE | K-021, K-198, K-475 | Codex · high, C: Claude Code · high (opcjonalny) |
| F8.14 | F | Przykład `examples/04_tiny_stories.py` i loader `load_tiny_stories` (D-227) | strata walidacji, próbki ocenione przez właściciela | Z-277 | Codex · high, pod RTX 4090 |
| F8.15 | R | Punkt kontrolny F8 → rozpisanie F9 | | | Claude Code · xhigh, pod RTX 4090 |

**Zależności:** F8.0 pierwsze (krótszy STATUS.md i zestaw CPU w limicie). F8.1 → F8.3 (oba zmieniają rdzeń, F8.3 po małym T+N). F8.2, F8.4, F8.5 i F8.6 nie zależą od siebie ani od F8.3, ale idą przed F8.7, żeby punkt odniesienia kerneli mierzył kod po wszystkich zmianach `core/` poza pochodnymi. F8.3 → F8.7 E (krok z zamrożonym trzonem bez backwardu trzonu). Etap P zadania F8.7 może powstać wcześniej.
F8.8 wymaga F7.15a (wykonane) i nie potrzebuje pochodnych 2. rzędu. F8.9 → F8.10 (oba zmieniają `checkpoint` i backward). F8.10 → F8.11 i F8.12. F8.13 jest niezależne, ale po F8.10, bo reguła STE w `fake_quantize_4bit` korzysta z silnika backward. F8.7 i F8.10 → F8.14 (najcięższy trening przykładów na kodzie po kernelach). F8.15 ostatnie.

**Kryterium ukończenia fazy:** K z tabeli są zamknięte. Pochodne 2. rzędu zgadzają się z `torch.autograd.grad(create_graph=True)` dla operacji z zakresu planu F8.10, a `Jacobian`, `HessianTrace`, `Contractive`, WGAN-GP i R1 nie zgłaszają `NotImplementedError` i mają test wobec wyroczni.
Każdy kernel CUDA ma test forwardu i backwardu wobec wersji podstawowej i PyTorcha, a w bibliotece zostaje tylko z zyskiem według planu F8.7. Faster R-CNN i TinyStories osiągają L3. M2 i M3 nie są wolniejsze niż w F7.18 na podzie z tym samym procesorem hosta (Z-294).
`pytest -n 4 --dist loadfile` mieści się w 120 s (mediana, D-230).

**Opis zadań.**

**F8.0 — archiwum F7 i czas zestawu CPU** (Z-294, Z-296). Mediana trzech przebiegów `pytest -n 4 --dist loadfile` w F7.18 to 122,85 s przy limicie 120 s. Sonda bezczynności pokazała równe obciążenie procesów (na końcu 3,2–5,6 s bezczynności każdego), więc podział długich plików nic nie da.
Marker `slow` dostaje ok. 15 testów dłuższych niż ok. 1,5 s, a w szybkim zestawie zostaje co najmniej jeden przypadek każdego testu (ok. 10 s zysku). `remote_gpu.py check` wypisuje model procesora hosta i `nproc`, bo pod z F7.18 (AMD EPYC 7352, 2,3 GHz) liczy kroki zależne od hosta 2,2–2,5× wolniej niż wcześniejsze (Ryzen 9 7950X).

**F8.1 — małe T+N dla rdzenia**, przed pozostałymi zmianami `core/`. Najpierw K-764 (Z-226, D-177): gradient `mean` i `nll_loss` dla wejścia float16 z ponad 65 504 elementami poza `autocast` jest dziś zerem, bo liczba elementów staje się inf w float16. Dzielić w float32 (`_scatter_sum_dtype`), a wynik zostawić w typie wejścia.
Testy: 66 000 elementów, `mean`, `mean_squared_error`, `binary_cross_entropy`, `cross_entropy` i `nll_loss` wobec wzoru, CPU i `gpu`. Dla float32 i float64 wynik bitowo bez zmian i nie wolniej, bo z `mean` korzysta cała biblioteka.
W tym samym zadaniu, w osobnej parze commitów, K-852 (Z-245, D-194): `Tensor(x, dtype=x.dtype)` z danymi w obcej kolejności bajtów (np. `>f4` z pliku) zgłasza na GPU `ValueError`, więc zbiory z `to_tensor=True` też. `Tensor.__init__` ma zamieniać `dtype` na natywną kolejność bajtów, także na CPU, gdzie `Tensor` zostaje dziś w `>f4`.
Testy: `>f4`, `>i8` i `>c8` przez `Tensor` z `dtype` i bez oraz `ArrayDataset`, `PairedDataset` i `DictDataset` z `to_tensor=True` w `DataLoader`, CPU i `gpu`: wartości jak dla danych natywnych, a tablica użytkownika bez zmian. Dla typów natywnych tworzenie `Tensor` nie wolniejsze (`scripts/compare.py`), bo korzysta z niego cała biblioteka.
W kolejnej parze commitów K-928 i K-929 (Z-264, D-216), czyli reguła D-215 dla `Parameter` i `Tensor`. Wczytany gradient ma być niezależną kopią w typie i na urządzeniu wagi. Rzutowanie danych i gradientu tylko „same_kind”, w przeciwnym razie `ValueError` ze ścieżką i oboma typami przed zapisem czegokolwiek. Dziś `W.grad` zostaje w float64 w modelu float32, a `Tensor` bez śledzenia gradientu po cichu obcina ułamki i część urojoną.
Testy: float64 ↔ float32 wobec PyTorcha, atomowość przy `strict=True` i `strict=False`, bezpośrednie `load_state_dict` obu klas i przez `Module`, CPU i `gpu`.

W ostatniej parze commitów docelowy rozmiar w `ops.upsample` (Z-281, D-231): opcjonalne `size=(H, W)` na końcu podpisu. Dziś jeden całkowity mnożnik obu osi (D-039) nie wystarcza np. do 3×4 → 7×9, więc `_resize` w `train/models/segmentation/deeplab.py` interpoluje po osiach samo.
- Kontrakt: `size` to dwie dodatnie liczby całkowite (`True` odrzucone, jak w `scale_factor`), działa dla `nearest` i `bilinear` z oboma `align_corners`, także przy zmniejszaniu i dla wymiaru 1. Podanie `size` razem z `scale_factor` daje `ValueError`, jak w PyTorchu. Żeby to wykryć, domyślne `scale_factor` zmienia się z 2 na `None`, a bez obu argumentów mnożnik dalej wynosi 2.
- Wzory dla osi o długości n → m: `bilinear` z `align_corners=True` bierze pozycję i·(n − 1)/(m − 1), a dla m = 1 pozycję 0. Z `align_corners=False` (i + 0,5)·n/m − 0,5 z obcięciem do [0, n − 1]. `nearest` bierze indeks floor(i·n/m), a backward sumuje gradienty powtórzonych indeksów. Rozbuduj `_linear_resize` i `upsample` w `core/tensor/utils.py`, bez drugiej implementacji.
- Testy: wynik i gradient wobec `torch.nn.functional.interpolate` i gradient numeryczny, CPU i `gpu`: 3×4 → 7×9, zmniejszanie, ten sam rozmiar, wymiar 1 na wejściu i na wyjściu, błędne `size`, AMP. Dla `scale_factor` wynik i gradient bitowo bez zmian i nie wolniej (`scripts/compare.py`).
- Potem osobny commit: jedno wywołanie `ops.upsample(x, size=..., mode="bilinear")` zamiast interpolacji w `_resize`. Istniejące testy `tests/train/models/test_segmentation.py` przechodzą bez zmian.

**F8.2 — dwukierunkowe RNN, LSTM i GRU** (D-176). To największa luka w warstwach rekurencyjnych. Zadanie F na szkielecie `RecurrentBase` (`nn/layers/recurrent_base.py`), z wyrocznią `torch.nn.RNN`, `LSTM` i `GRU` z `bidirectional=True`.
Projekt API (argument `bidirectional` w istniejących klasach albo opakowanie warstwy) agent przedstawia według szablonu §5.3. Warunki: wyjścia obu kierunków sklejone na osi cech jak w PyTorchu, `return_sequences`, stan początkowy obu kierunków, `recurrent_keep_prob`, a `stateful` z czytelnym błędem albo opisane w docstringu.

**F8.3 — pomijanie gradientu zamrożonych wag** (Z-291, D-246). Zadanie T+N w rdzeniu, po F8.1. Rozwija odrzucony w D-126 wariant „szybciej, bo nie liczy gradientu wag”.
Pomiar F7.16N (STATUS.md, sekcja F7.16N, kopia z `requires_grad=False` na zamrożonych wagach): krok GPT-2 z LoRA krótszy o 22,4% na i5-4460 i 18,2% na GTX 1060, ResNet-18 z uczoną głowicą o 59,1% i 44,5%, bo znika prawie cały backward trzonu.
- Kontrakt D-126 zostaje: jedynym mechanizmem zamrażania jest `frozen`, `requires_grad` nadal czyta i ustawia `master.requires_grad`, `Module.freeze()` i `FreezeManager` go nie zmieniają, format stanu bez zmian, `zero_grad` czyści gradient także zamrożonych wag.
  Zmienia się tylko to, że zamrożona waga nie wchodzi do grafu, więc jej `grad` zostaje `None` albo wyzerowany. D-126 dopuszcza liczenie takiego gradientu, ale go nie wymaga.
- Kierunek do sprawdzenia (uzupełnienie agenta przy wpisywaniu, D-246): `Parameter.to_compute()` dla `frozen` zwraca kopię bez śledzenia gradientu, a flaga jest czytana przy każdym forwardzie, więc odmrożenie działa od następnego kroku.
  Najpierw ustal, czy warstwy używają wag tylko przez `to_compute()`, czy też przez `master` albo bezpośrednio (np. normalizacje, `SpectralNorm`, wagi rekurencyjne, `Embedding`), i czy `frozen` ustawione na warstwie, które czyta `amp/loss_scaler.py`, różni się od flag parametrów.
  Jeśli rozwiązanie wymaga zmian w wielu rodzinach warstw albo w samym autogradzie, zatrzymaj się i zaproponuj [PLAN].
- Gradient po aktywacjach ma dalej docierać do wcześniejszych uczonych parametrów (czynniki LoRA, adaptery, prompty) i do wejścia z `requires_grad=True`. Graf trzonu znika tylko wtedy, gdy nic przed nim nie wymaga gradientu.
  LoRA: W bazowe zamrożone, A i B ze śledzeniem w sumie W + (α/r)·BA. Wspólna waga (powiązany embedding i głowica, K-976) ma jedną flagę.
- Testy: CPU i `gpu`, gradient numeryczny i PyTorch (`requires_grad_(False)` na tych samych wagach). Gradient wejścia i uczonych parametrów bitowo albo w tolerancji jak przed zmianą, `grad` zamrożonych wag bez wartości po kroku,
  odmrożenie przez `Module.unfreeze()` i `FreezeManager` (krok po odmrożeniu jak w PyTorchu, bez gradientu z okresu zamrożenia), aliasy, AMP z `LossScaler`, `checkpoint`, zapis i odczyt stanu.
  Istniejące testy, które wymagają policzonego gradientu zamrożonej wagi (np. dzielenie przez skalę „także zamrożonych” w `tests/amp/test_loss_scaler.py`), wypisz przed zmianą kodu i poczekaj na decyzję właściciela (AGENTS.md §5 pkt 1).
- Pomiar przed i po: model z F7.16N (GPT-2 z LoRA, ResNet-18 z uczoną głowicą) oraz M2 i M3 bez zamrożonych wag, które nie mogą zwolnić o ponad 3% (`scripts/compare.py`, CPU i GTX 1060). Pełna kontrola przed każdym commitem z kodem (zmiana w `core/`).

**F8.4 — drobne błędy z F6 i F7.** Zadanie T+N, każdy numer to osobna para commitów. Wyniki na zwykłych danych bitowo bez zmian.
- K-994 (F7.18): `Trainer` zapisuje w historii `optimizer.learning_rate`, czyli tablicę 0-wymiarową, przez referencję (`train/trainer.py:603` i `add` w `utils/loggers/history.py`). Zmiana w miejscu, np. `opt.learning_rate *= 0.5` w hooku, przepisuje wszystkie wcześniejsze wpisy.
  Odtworzone w F7.18: 0,0125, 0,0125, 0,0125 zamiast 0,1, 0,05, 0,025. Stąd `lr: 0.0` w historii treningów ResNet-18 z rozgrzewką w F7.10 i F7.18. Historia ma dostać wartość z chwili wpisu. Schedulery (`setattr`) i skala AMP (liczba) tego problemu nie mają. Zmiana w `Trainer`, więc pełna kontrola przed każdym commitem z kodem.
- K-995 (F7.18): `RoIAlign` (`train/models/detection/faster_rcnn.py:145`) na GPU z ramkami podanymi jako tablica NumPy zgłasza `TypeError` z wnętrza CuPy. Ma przenieść ramki na urządzenie wejścia albo zgłosić czytelny błąd. Wybór uzasadnij zachowaniem reszty modułu detekcji (cele na hoście, wynik na urządzeniu wejścia, D-203).
- Z-295 (F7.18, zmiana istniejącego testu za zgodą właściciela, D-249): `test_eight_gaussians` w `tests/train/models/test_ddpm.py` porównuje energię próbek EMA z podwojoną linią bazową z pięciu par po 512 punktów danych. W F7.18 ziarno 2026 na GPU nie spełniło tylko tego warunku (0,131 i 0,132 przy progu 0,114, w float32 i w float64),
  bo linia bazowa wyszła wyjątkowo niska. Warunki skupisk przeszły, a 7 innych ziaren na GPU i 2 ziarna na CPU spełniają wszystkie warunki. Linię bazową uśrednij po większej próbie, żeby jej rozrzut między ziarnami był mały wobec progu. Próg 2·linia bazowa zostaje. Podaj rozrzut linii bazowej przed i po na tych samych ziarnach.
Dalej skrajne dane i przerwany trening: K-766, K-767, K-769 (Z-228, D-178) i K-778 (Z-230, D-180).
- K-766: `StandardScaler`, `Imputer`, `MinMaxScaler` i KNN w float32 kończą dziś `fit` z inf albo NaN dla cech bliskich końca zakresu (od ok. 3e37, `MinMaxScaler` od ok. 3e38). Średnią, która mieści się w zakresie, policzyć poprawnie (`_column_mean` w `ml/base.py`, `valid.mean()` w `imputer.py`), np. skalując kolumny potęgą dwójki, bo to nie zmienia zaokrągleń.
  Gdy wynik dalej się nie mieści, `ValueError` z `_check_finite_state` przed przypisaniem stanu. Przenieść te klasy w `tests/ml/test_nonfinite_state.py` z `WITHOUT_CHECK` do tabeli przypadków. Wyrocznia: scikit-learn w float64. Z `_column_mean` korzystają też `linear`, `cluster`, `decomp` i GaussianNB, więc zmierzyć ich `fit` przed i po.
- K-767: `GradientBoostingRegressor` z rozbieżnym treningiem (np. `learning_rate=1e3`) zgłasza dziś „y contains NaN, infinity…” z kontroli wejścia kolejnego drzewa. Komunikat ma wskazywać `learning_rate`, poprzedni model zostaje, bez nowego odczytu hosta na drzewo. `GradientBoostingClassifier` nie ma tego problemu (sprawdzone dla `learning_rate` od 1e3 do 1e38).
- K-769: FID na GPU, `_matrix_sqrt` w `train/metrics/utils.py`. Dla zerowej kowariancji `eigh` z cuSOLVER czyta niezainicjowaną pamięć. Przenieść `_eigh` z `ml/decomp/utils.py` do wspólnego miejsca poza `ml` i użyć w obu. FID wybiera `xp` według tablicy, a `_eigh` bierze dziś `backend.xp`, więc to też trzeba zmienić.
  Test musi sam zapełnić pamięć wartościami NaN, jak `test_constant_data_after_a_failed_computation`. Bez tego błąd nie wychodzi.
- K-778: `LogisticRegression` pod AMP. Wyjątek w środku kroku, np. z `optimizer.step`, omija `amp.update_scale()`, więc następny `fit` tego samego obiektu zgłasza `RuntimeError`. Zakończyć przerwany krok przez `amp.update_scale()`, gdy `fit` obsługuje wyjątek. Najpierw sprawdzić, czy nie zamyka to kroku AMP użytkownika, w którym wywołano `fit`. Test `gpu`: optymalizator, który zgłasza wyjątek w `step`, potem udany `fit` tego samego obiektu.

**F8.5 — optymalizacje poza rdzeniem.** Zadanie N, każda zmiana w osobnym commicie `F8.5: speed up …` z pomiarem według AGENTS.md §6.1a. Z-180: `LAMB` i `AdaNorm` bez odczytu hosta na parametr. Warunki na normach (`w_norm > 0 and u_norm > 0`, `0 < norm < ema_norm`) to na RTX 4090 ok. 27% kroku przy 200 parametrach po 4k (6,6 z 26 ms i 6,5 z 24 ms, F4.10g).
Współczynnik liczyć na urządzeniu (`xp.where`), z tym samym wynikiem przy normie zero i na CPU. Zysk będzie mniejszy niż 27%, bo dochodzą małe kernele, a M1–M3 nie używają tych klas, więc o wdrożeniu decyduje pomiar kroku przed i po.
Do tego Z-211 (D-164): szybsze drzewa z `sample_weight` na GPU, `_find_best_split_block` w `ml/tree/base_decision_tree.py`. Dotyczy lasów z bootstrapem i AdaBoostClassifier. W RandomForestRegressor (GTX 1060, 300×10, `max_depth=6`)
węzeł kosztuje 2,67 ms z wagami wobec 1,93 ms przed F5.6N, gdy drzewa dostawały powielone próbki bez wag. Pomysł do sprawdzenia: wagi jako dodatkowy wiersz celów, żeby jedno wybranie według `order` i jedna suma skumulowana dały S i W razem.
Wyniki, remisy i kolejność losowań bez zmian. Blok `_BLOCK_SIZE` ma liczyć też ten wiersz. Zmierz `fit` na CPU i GPU, także dla większych danych. Zmiana zostaje według progów z AGENTS.md §6.1a, a bez zysku wystarczy zapis pomiaru.
Do tego Z-218 (D-171): losowanie k-means++ bez odczytu hosta, `_init_centers_kmeanspp` w `ml/cluster/kmeans.py`. Dziś każde centrum czyta hosta dwa razy (suma i `random.choice`). Zamiast tego suma skumulowana kwadratów odległości w float64 i `searchsorted(cdf, u·cdf[-1], side="right")`,
a przy sumie 0 równe prawdopodobieństwa przez `xp.where`. Próba na kopii: `fit` dla k = 50, 20 kroków, 2000×20, GTX 1060 115 → 82 ms, CPU bez zmian. Na CPU losowania zostają te same, na GPU przy tym samym ziarnie są inne (właściciel się zgodził, D-171).
Do tego Z-227 (D-177): `DBSCAN` na CPU, `_neighbor_blocks` w `ml/cluster/dbscan.py`. Każdy blok liczy (C²).sum od nowa, choć C się nie zmienia. Policzyć raz i podać do `_squared_distances` w `ml/base.py` jako argument opcjonalny.
Próba na kopii (i5-4460, float32): `fit` 8000×2 873 → 787 ms, 8000×20 629 → 537 ms, 4000×100 437 → 289 ms, GTX 1060 bez zmian, te same etykiety. Próg 20% z AGENTS.md §6.1a jest przekroczony tylko przy wielu cechach, a właściciel przyjął zmianę mimo to.

**F8.6 — loadery tekstu** (Z-253, D-205). Małe zadanie T+N: `load_20newsgroups` czyta teksty prosto z archiwum zamiast rozpakowywać 18 846 plików. Dekompresja całości trwa 1,3 s, a pierwsze wywołanie z rozpakowaniem ok. 130 s (i5-4460, Windows, STATUS.md, sekcja F7.0a).
Zmienia to format cache i `TwentyNewsgroupsDataset`, które czyta dziś pliki z katalogu (publiczna klasa z argumentem `root_dir`). W zadaniu najpierw ustal: co z istniejącym katalogiem `raw`, czy klasa nadal przyjmuje katalog i ile pamięci zajmują teksty trzymane w całości. Teksty, etykiety i podział mają zostać te same.
IMDB (50 000 plików, `load_imdb_reviews`) najpierw zmierz. Zmień go tak samo tylko wtedy, gdy zysk jest podobny. W tym samym zadaniu K-913: kolejność plików niezależna od systemu (`sorted`), sprawdzona przy odwróconym `os.listdir`, dla obu zbiorów.

**F8.7 — własne kernele CUDA dla wybranych operacji [PLAN]** (D-026, Z-184, Z-278). P: Claude Code · xhigh, E: Codex · xhigh na podzie RTX 4090 (pomiary i `nsys`).
Wymaga F1.8 (przełączanie CPU/GPU) i benchmarku z F4. Każdy krok mierzy `scripts/benchmark.py` przed i po: te same kształty, `--profile`, a na podzie `nsys`.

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
- *Pomiar F7.18* (RTX 4090, `64f0c3d`, host AMD EPYC 7352, 224×224, krok bez AMP i z AMP): ConvNeXt-T z partią 8 205 i 216 ms (przed F7.10a 7338 ms), im2col i col2im depthwise 7×7 to 16,8% kroku. MobileNetV2 z partią 16 149 i 171 ms, 3×3 7,4% i 1×1 4,3%.
  ResNeXt-50 z partią 16 163 i 182 ms, ok. 11%. ResNet-18 z partią 32 68 i 77 ms, 3×3 16,9%, łodyga 7×7 1,2%. M2 22,6 ms i M3 51,6 ms na krok bez AMP, ale host tego poda jest 2,2–2,5× wolniejszy niż w F4.11, więc punkt odniesienia mierzy etap E na swoim podzie przed zmianami.
- *Zakres (Z-184, rozstrzygnięty w F7.18, D-249), w tej kolejności:* 1) krok Adama i AdamW jako jeden kernel; 2) LayerNorm i BatchNorm, forward i backward; 3) im2col i col2im dla jąder 3×3 i konwolucji depthwise, a w nich Z-278: jeden węzeł łączący im2col z podziałem na grupy bez kopii kolumn
  (pojedyncza warstwa depthwise 7×7 zajmuje dziś 190 MB zamiast 76 MB); 4) ReLU, GELU (forward i backward, jeden węzeł autogradu) i softmax jako przykłady dydaktyczne, softmax w bibliotece tylko w wersji szybszej od CuPy. Łodyga 7×7 bez kernela (1,2% kroku ResNet-18).
  Kernel zostaje w bibliotece tylko z zyskiem według progów AGENTS.md §6.1a. Bez zysku zostaje jako przykład w `examples/`.
- *Do ustalenia w etapie P:* miejsce kodu (propozycja: `core/backend/kernels.py`), sposób wyboru wersji
  w op-ie, przełącznik, zachowanie przy AMP. Kernele kompilowane dopiero przy użyciu
  (`cupy.ElementwiseKernel`, w razie potrzeby `cupy.RawKernel`). Bez nowych zależności, a import bez CuPy ma działać.
- *Gotowe, gdy:* testy `gpu` porównują forward i backward każdego kernela z wersją podstawową i PyTorchem
  (float32 i float64), a `examples/` ma skrypt porównujący czasy CuPy → `cupy.fuse` → własny kernel.

**F8.8 — trening Faster R-CNN** (D-204). Z fazy F7: trening Faster R-CNN (dobór próbek RPN i głowicy, straty, `targets=`), który F7.15 zostawia jako `NotImplementedError`. Wymaga F7.15a (wykonane). Strata głowicy na wylosowanych ramkach (128 na obraz w publikacji), bo gradient `RoIAlign` z 1000 ramek i `sampling_ratio=2` zajmuje prawie 3 GB (F7.15N-C).
Nie potrzebuje pochodnych 2. rzędu. L3: trening na `make_shapes_detection` z progiem mAP ustalonym w zadaniu na kilku ziarnach, najwyżej ok. 60 s na CPU albo GTX 1060 w teście `slow`.

**F8.9 — kary aktywacji wewnątrz `checkpoint`** (D-136 pkt 1, wariant (b) z Z-157). Pełna obsługa kar aktywacji wewnątrz segmentu `checkpoint`. Rekalkulacja dodaje gradient kary do gradientu segmentu zamiast odkładać karę na listę, co wymaga zmiany `checkpoint`. Do tego czasu taka kara daje `NotImplementedError` (F4.9a).
Kara jest funkcją aktywacji segmentu, więc jej gradient to zwykły backward i zadanie nie potrzebuje pochodnych 2. rzędu (D-249). Idzie przed F8.10, bo oba zmieniają `checkpoint` i backward.

**F8.10 — pochodne 2. rzędu [PLAN]** (K-014, D-008). P: Claude Code · xhigh, E: Codex · xhigh. Reguły backward liczą dziś na surowych tablicach `xp`, więc gradient nie ma grafu i nie da się go różniczkować. `HessianTrace` ustawia nieistniejące `backend.BACKWARD_CREATE_GRAPH`, a `Jacobian` i kary GAN zgłaszają `NotImplementedError`.
- *Cel:* `backward(create_graph=True)` i funkcja w stylu `torch.autograd.grad(outputs, inputs, grad_outputs, create_graph)`, które budują graf gradientu z operacji `Tensor`. Bez `create_graph` backward działa jak dziś: bitowo ten sam wynik i nie wolniej, bo korzysta z niego cała biblioteka.
- *Do ustalenia w etapie P:* które reguły backward dostają wersję na operacjach `Tensor` (co najmniej operacje potrzebne w F8.11 i F8.12: MLP i małe sieci splotowe z typowymi aktywacjami i normalizacjami), czytelny błąd dla pozostałych, zachowanie z AMP i `LossScaler`, `checkpoint`, hookami gradientu i `no_grad`, pamięć grafu, testy tabelaryczne po rejestrze operacji.
- *Gotowe, gdy:* gradient gradientu (iloczyn Hessianu z wektorem, gradient normy gradientu) zgadza się z `torch.autograd.grad(create_graph=True)` i różnicami skończonymi w float64 dla operacji z zakresu, na CPU i `gpu`, a M1–M3 są bitowo bez zmian i nie wolniejsze (`scripts/compare.py`).

**F8.11 — odmrożenie regularyzatorów** po F8.10: `Jacobian`, `HessianTrace` i `Contractive` (reszta K-398, D-127, podpis `activity_loss` z D-136 pkt 7: K-644, Z-161). Wyrocznia: `torch.autograd.functional.jacobian` i `hvp`, a estymator Hutchinsona przy stałym ziarnie wobec dokładnego śladu na małym modelu.

**F8.12 — kary WGAN-GP i R1** w `nn/gans/utils.py` (K-894) po F8.10. Dziś przy włączonym gradiencie zgłaszają `NotImplementedError` (D-204). Wyrocznia: pętla torch z `create_graph=True` i trening GAN z karą na mieszaninie gaussów. Z AMP norma gradientu wejścia jest liczona po odskalowaniu (K-255, F7.13N).

**F8.13 — kwantyzacja: odmrożenie** (D-009, K-021, K-198, K-475). `quantization/` (ok. 270 linii) jest zamrożone od F0. Zadanie T, N: najpierw testy fake quantization (8 i 4 bity, STE) wobec wzoru i `torch.fake_quantize_per_tensor_affine`, potem naprawa. Dane dla slotu `quantization.error` eksportuje W8.

**F8.14 — przykład `examples/04_tiny_stories.py`: mały model językowy, który pisze spójne zdania** (Z-277, D-227). Zadanie F, Codex · high, pod RTX 4090. Po F8.7 i F8.10, przed punktem kontrolnym F8, bo trening jest najcięższym przebiegiem przykładów.
M3 i GPT-2 z F7.10 piszą na Tiny Shakespeare poprawne słowa i układ dialogu, ale zdania bez sensu: 0,8 mln parametrów, znaki zamiast tokenów, 128 znaków kontekstu i ok. 1 MB archaicznego tekstu. TinyStories (Eldan i Li 2023, arXiv:2305.07759) to krótkie bajki ze słownictwem 3–4-latka, napisane przez GPT-3.5 i GPT-4.
Według publikacji modele poniżej 10 mln parametrów piszą na nich płynne i spójne historie. Przykład pokazuje na stronie, że ta sama biblioteka po zmianie danych, tokenizacji i rozmiaru daje sensowny tekst.
- Dane: nowy loader `load_tiny_stories` w `data/datasets/datasets.py` na wzór `load_tiny_shakespeare` (cache, `download`, okna, `return_text`), z Hugging Face `roneneldan/TinyStories`, wersja GPT-4: `TinyStoriesV2-GPT4-train.txt` (2 227 753 162 B) i `TinyStoriesV2-GPT4-valid.txt` (22 502 601 B). Historie rozdziela `<|endoftext|>`.
  Suma pliku walidacyjnego sprawdzona w F7.10 pełnym pobraniem: MD5 `8caebaf671ccbaaafe769409ef7f63c7`, SHA-256 `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d` (zgodna z oid LFS na Hugging Face). Sumy pliku treningowego nikt nie sprawdził: pobierz go w całości na podzie i policz ją z pliku (D-204).
  Rozważ argument ograniczający liczbę historii, żeby test, CPU i szybki przebieg nie wymagały 2,2 GB. Testy z pobieraniem mają marker `network`.
- Tokenizacja: `BPETokenizer` z podziałem `get_regex("gpt2")`, `lowercase=False`, słownik ok. 2–4 tys. tokenów, trening `mode="heap"` na fragmencie danych. Pomiar w F7.10 (i5-4460, Tiny Shakespeare, słownik 2048): 300 tys. znaków to 0,4 s treningu i 0,17 s kodowania, ok. 3 znaki na token.
  Bez wzorca regex cały tekst jest jednym kawałkiem i trening na 1 MB nie skończył się w 100 s, więc wzorzec jest konieczny. Zmierz kodowanie całego pliku treningowego i zapisz tokeny w cache, jeśli trwa długo. Zapisz tokenizer obok modelu (`save`, `load`).
- Model: `LLaMA` albo `GPT2` z `train/models/nlp`, rozmiar między wzorcami llama2.c (Karpathy, tinyllamas): 260K (dim 64, 5 warstw, 8 głów, 4 KV, kontekst 512, strata walidacji 1,297) i 15M (dim 288, 6 warstw, 6 głów, kontekst 256, 1,072). Strat nie porównuj wprost, bo zależą od słownika.
  Wybierz rozmiar według pomiaru czasu kroku na RTX 4090, tak żeby trening trwał najwyżej ok. 30 min. Trening przez `Trainer`, AdamW, rozgrzewka i cosine, AMP, `ModelEMA` z `decay` dopasowanym do liczby kroków (D-226).
- Wynik: strata walidacji i próbki z `generate` (top-p) dla kilku promptów z `Evaluation prompts.yaml` z tego samego repozytorium. Próg L3 ustal z właścicielem przed treningiem (np. 10 próbek, w których właściciel uznaje co najmniej 8 za spójne). W STATUS.md urządzenie, wersja kodu, czas i próbki.
- Skrypt w stylu `examples/03_char_gpt.py`: argumenty `--device`, `--steps`, `--amp`, `--prompt`, `--max-stories`. Szybki test `slow` przez podproces na małym wycinku danych zapisanym w teście, bez sieci. Dane dla strony: slot `transformer.story-samples` (docs/website/README.md §5), eksportuje go W8. Zadanie zapisuje próbki w STATUS.md, a sam JSON slotu tworzy W8.

**F8.15 — punkt kontrolny F8** (R, pod RTX 4090): pełne `pytest -m gpu`, M2 i M3, L3 nowych treningów (Faster R-CNN, TinyStories, kary GAN), pomiar kerneli na tym samym typie hosta co punkt odniesienia F8.7, rozpisanie F9.

T5 według publikacji (Z-268, D-224): **odłożone, nie rozpisywać jako zadania**, dopóki właściciel nie zdecyduje o wczytywaniu gotowych wag T5 (dziś `pretrained=True` zgłasza błąd, D-010). Zakres: względne pozycje w kubełkach, ReLU, RMSNorm, norma końcowa obu stosów, głowa bez dodatkowej Dense i `d_kv` niezależne od d_model w `MultiHeadAttention` (T5-3B i 11B). Do tego czasu odstępstwa opisuje docstring `T5`.

### F9 — Nowe warstwy i ML  *(szkic)*

Funkcje z backlogu STATUS.md §7, które nie zależą od rdzenia F8 (Z-297, D-249). Każda jako zadanie F (TDD) albo T+N. Rozpisze je punkt kontrolny F8.15.
- `DropConnect`: maska na wagach zamiast na aktywacjach. Wyrocznia: ta sama maska z tym samym ziarnem w NumPy.
- `Crop2D`: wycinek przestrzenny jako warstwa. Wyrocznia: wycinek NumPy i gradient numeryczny.
- ConvLSTM 1D i 3D na wzór `ConvLSTM` i `ConvLSTMCell` (dziś tylko 2D, F7.17).
- Klasa `GradientChecker` (K-018): publiczny odpowiednik pomocnika testów `check_grad` dla użytkownika biblioteki.
- Hooki obliczeń (compute hooks) i szybsze `zero_grad()`.
- Łańcuchy Markowa i HMM w `ml`: forward-backward, Viterbi, Baum-Welch. Wyrocznia: pełne wyliczenie po wszystkich ścieżkach na małych przykładach.
- Zmiana `epsilon` → `eps` (zmiana publicznego API, decyzja właściciela przed zadaniem).

Remapowanie etykiet w `ml` (`_encode_labels`) i Inception Score (`train/metrics/inception_score.py`) już istnieją, więc nie wchodzą do F9.

### F10 — Portfolio  *(szkic)*

README (cel, architektura, przykład w stylu PyTorcha), dokumentacja API, przykłady/notebooki, tabela
wyników (dokładność i czas vs PyTorch), merge do `main`,
tag wersji. GitHub Actions z szybkimi testami CPU (D-128): przed publikacją, push wykonuje właściciel.

Strona edukacyjna powstaje równolegle z biblioteką, jako osobny projekt według `docs/website/README.md` (D-048).
F10 obejmuje tylko jej domknięcie: W9, podłączenie ostatnich danych i publikację.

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
| W8 | po F8; wymaga sesji T7, a dla `transformer.story-samples` sesji T2 | `cuda-kernels.timings`, `quantization.error`, `transformer.story-samples` (przykład TinyStories, D-227) | Codex · medium |
| W9 | w F10, przed publikacją; wymaga sesji T3 i T7 | `testing.counts`, `benchmarks.table` (wersja końcowa), przegląd wszystkich slotów | Codex · medium |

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
   passed / failed / xfailed per obszar, czas zestawu „CPU” z tego trybu (budżet 120 s, mediana wg D-230; dwa tory naraz go zawyżają) oraz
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

Prompty zamkniętych faz: F0 i F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`, F3 w `docs/archive/F3.md`, F4 w `docs/archive/F4.md`, F5 w `docs/archive/F5.md`, F6 w `docs/archive/F6.md`.

### Faza F7

Wspólne dla promptów tej fazy:
- Kontrakt zoo, `generate`, zamrażania i strat to D-203, a odpowiedzi właściciela D-204 (STATUS.md §4). Nie projektuj go od nowa. Jeśli kod lub test wymaga odstępstwa, zatrzymaj się i opisz warianty.
- K wymienione w promptach są potwierdzone uruchomieniem w sondzie F6.9 („Punkt kontrolny F6” w STATUS.md). Nie uruchamiają punktu 5 szablonu §5.1. Zatrzymaj się dopiero przy nowej przyczynie, której prompt nie wymienia.
- Błędy w zoo zasłaniają się kolejno: model najpierw się nie tworzy, potem nie przechodzi forwardu, a dopiero potem widać złe wartości. Zasłonięte przypadki sprawdź na kopii pakietu poza repo z tymczasową poprawką. W xfail podaj K, które zatrzymuje test jako pierwsze, a w komentarzu następne.
- Moduły F7 nie mają prawie testów, więc pojawią się dalsze błędy. W zadaniu T zapisz je jako K i oznacz xfail. W T+N drobny błąd tej samej klasy napraw od razu, a w STATUS.md dopisz K.
- Każdy model ma wspólny zestaw testów: konstrukcja z domyślnymi argumentami i z argumentami małymi, forward na CPU (float64) i `gpu` (float32) z tym samym wynikiem po wczytaniu tych samych wag, backward z niezerowym gradientem każdego parametru, jeden krok optymalizatora,
  zapis po dwóch krokach i odczyt do nowego modelu przed pierwszym forwardem (bitowo ten sam wynik w `eval()`), `ValueError` dla złych argumentów. Pomocnik do tego zestawu pisze pierwsze zadanie, które go potrzebuje (F7.5), w `tests/train/models/`, a następne go używają.
- Przegląd C robi zawsze inny agent niż ten, który napisał zmiany. Autora pokazuje stopka commita (`git log --format="%h %s %(trailers:key=Co-Authored-By)"`). Commity bez stopki pisał dotąd Codex. Jeśli autorem jesteś Ty, zatrzymaj się i zgłoś to właścicielowi.
- Wzorcowe liczby parametrów podają prompty i pochodzą z torchvision, timm albo publikacji. Nie ma ich w środowisku (torchvision i timm nie są zależnościami i ich nie dodawaj). Nie wpisuj liczby policzonej przez testowany kod.
- Komputer właściciela ma 8 GB RAM i GTX 1060 6 GB. Modeli od ok. 100 mln parametrów nie twórz w testach: ich liczbę parametrów licz wzorem z konfiguracji klasy, a wzór sprawdź na małym wariancie. Obraz 224×224 tylko w testach `slow`, w pozostałych najmniejszy rozmiar, który model przyjmuje.
- Nowe testy jednego zadania dodają do `pytest -n 4 --dist loadfile` najwyżej ok. 3 s, a przypadek dłuższy niż ok. 2 s oznacz `slow`. Limit zestawu to 120 s jako mediana trzech osobnych przebiegów (D-230). Po F7.10d mediana wynosi 116,71 s, więc zapas to ok. 3 s na całą resztę fazy. Limitu nie mierz w zwykłym zadaniu ani w przeglądzie C, robi to F7.18. Wystarczy pilnować obu progów z początku tego punktu.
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
Zadanie F7.2 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-176, D-203 (pkt 1 i 7), D-206, D-207, K-909, K-914 i K-915.
Zakres testów: tests/train/utils/, tests/train/test_trainer.py, test_trainer_metrics.py, tests/train/metrics/, a dla K-914 i K-915 tests/nn/deepsupervision/, tests/train/test_trainer_schedulers.py i tests/train/scheduler_manager/. Zakres naprawy: lunarlearn/train/utils/utils.py (`accuracy`), lunarlearn/train/trainer.py, lunarlearn/train/metrics/ (tylko obsługa pominiętych etykiet i osi klas), dla K-914 lunarlearn/nn/deepsupervision/auxiliary_classifier.py, a dla K-915 lunarlearn/train/scheduler_manager/scheduler_manager.py.

Problem. `CrossEntropy(ignore_index=…)` uśrednia po liczonych pozycjach, ale `Trainer` waży stratę partii liczbą próbek (`evaluate`, pasek postępu), a `accuracy` liczy pominięte pozycje jako błędy. `accuracy` wymaga też osi klas 1, więc logity (N, T, V) z etykietami (N, T) kończą się błędem.

Rozstrzygnięte:
- Źródłem ustawień jest strata: `Trainer` czyta `ignore_index` i `axis` z `loss_fn`, gdy je ma (`CrossEntropy`), i podaje je do `accuracy` i do metryk. Nowe argumenty `accuracy(..., axis=1, ignore_index=None)` mają wartości domyślne z dzisiejszym zachowaniem.
- Waga partii to liczba liczonych pozycji. Bez `ignore_index` waga zostaje liczbą próbek, więc historia M1–M3 jest bitowo bez zmian. Partia bez liczonych pozycji (strata NaN według D-176) ma wagę 0 i nie psuje średniej epoki, a krok optymalizatora dalej działa według reguł z `Trainer` dla gradientu 0.
- Epoka bez żadnej liczonej pozycji daje stratę i dokładność NaN.
- Metryki klasyfikacji dostają tylko liczone pozycje, spłaszczone do (M, C) i (M,). `ConfusionMatrix`, `F1_score` i pozostałe klasy nie zmieniają podpisów.
- Liczba liczonych pozycji to jeden odczyt hosta na partię, razem ze stratą. Bez `ignore_index` nie ma nowego odczytu.
- K-914 (D-206): `AuxiliaryClassifier._named_state_items` pomija głowicę bez `modules()`, tak jak `loss_fn`. Użytkownik podaje tę samą funkcję przy wznowieniu, a wag warstw wewnątrz niej stan nie zawiera. Stan głowic będących modułami lub listą warstw zostaje bez zmian.
- K-915 (D-207): scheduler, którego nie ma na liście `scheduler_manager.schedulers`, traci ręczną rejestrację w chwili ponownego dodania, a nie dopiero przy synchronizacji. Ponowne `register()` daje mu więc ostatnie miejsce wśród ręcznych, a `auto_register_all()` nie przywraca rejestracji.
  Poprawka sprawdzona na kopii w F7.1-C: `_add` usuwa wpis z `_manual`, gdy dodaje scheduler do listy, `register` woła `_add` przed zapamiętaniem, a `_set_owned` buduje listę bez `_add`. Nazwy, sygnatury, kolejność z D-152 i format stanu bez zmian.

COMMIT 1 — testy. Strata i dokładność epoki wobec jednego `torch.nn.CrossEntropy(ignore_index=…)` policzonego na całej epoce naraz, z różnym paddingiem w partiach i ostatnią partią krótszą. Kształty (N, C), (N, C, H, W), (N, T, V) z `axis=-1`. `ignore_index` −100 i z zakresu klas.
Akumulacja gradientu, `evaluate` z metrykami i bez, partia w całości pominięta, `DeepSupervision` z głowicami, etykiety miękkie z mixup bez zmian. Marker `gpu` w float32 i z AMP. Porównanie krótkiego treningu bez `ignore_index` z wersją sprzed zmiany (bitowo).
Akumulacja: dziś gradient grupy to średnia średnich z partii. Udokumentuj to w docstringu i sprawdź testem, nie zmieniaj reguły.
K-914, głowica jako funkcja i jako metoda (`layer.forward`): `lunarlearn.save()`, `ModelCheckpoint` i odczyt z pliku do nowego `Trainer` dają wagi modelu bitowo takie jak przebieg bez przerwy. Po wczytaniu, z pliku i z pamięci, nowy obiekt ma dalej własną funkcję. Klucze stanu głowicy-modułu są takie jak dotąd.
K-915, oba przypadki z wpisu w STATUS.md (ponowne `register(A)` i `auto_register_all()` po usunięciu A z listy, potem odłączenie od właścicieli): LR ze wzoru, takie same z zapisem stanu między usunięciem a dodaniem i bez niego. Scheduler, który ma właściciela, wraca na listę po synchronizacji mimo usunięcia, ale nie jest już ręczny.
Kontrola czułości: waga równa liczbie próbek, pominięte liczone jako błąd, pominięte liczone jako trafienie, oś 1 na sztywno, NaN dodany do średniej, metryka na wszystkich pozycjach, głowica-funkcja w stanie, głowica-moduł pominięta w stanie, ponowne `register()` na starym miejscu, `auto_register_all()` przywracające ręczną rejestrację, synchronizacja gubiąca ręczną rejestrację schedulera z właścicielem.

COMMIT 2 — naprawa K-914. Popraw docstring `AuxiliaryClassifier` (dziś mówi, że `lunarlearn.save()` odrzuca funkcję) i komentarz z K-914 w `test_function_head`. Wystarczy `check.py quick` na testach z zakresu.

COMMIT 3 — naprawa K-915. Docstring `SchedulerManager`: usunięcie z listy zatrzymuje scheduler bez właściciela, a ten z właścicielem trzeba od niego odłączyć. Wystarczy `check.py quick tests/train tests/nn/deepsupervision --gpu`.

COMMIT 4 — naprawa K-909. Popraw też w docstringu `Trainer.train` kolejność schedulerów: brakuje optymalizatorów warstw (po warstwach) i parametrów (po parametrach). Pełna kontrola przed commitem (`Trainer`). Zmierz krok M1 i M3 przed i po przez `scripts/compare.py`: bez `ignore_index` nie może być wolniejszy.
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
5. K-914: zapis i odczyt z pliku przy głowicach mieszanych (funkcja i moduł). Zapis z głowicą-modułem sprzed F7.2 wczytuje się bez zmian.
6. K-915: losowe zdarzenia jak w F7.1-C, także z usuwaniem z listy i ponownym dodaniem przed synchronizacją. LR z zapisem stanu i bez niego takie same.
```

#### F7.2a — metryki masek w `Trainer` i `ignore_index` straty (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F7.2a (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-208, D-209, K-916, K-917 i „Przegląd F7.2-C”.
Zakres testów: tests/train/test_trainer_metrics.py, tests/train/metrics/test_segmentation.py, tests/nn/loss/. Zakres naprawy: lunarlearn/train/metrics/ (`_MaskMetric` w utils.py, docstringi `IoU` i `DiceCoefficient`) i lunarlearn/nn/loss/loss.py (`CrossEntropy.__init__`). `core/`, `amp/` i `Trainer` bez zmian.

Problem. Od F7.2 `Trainer` podaje metrykom klasyfikacji piksele spłaszczone do (M, C) i (M,). `IoU` i `DiceCoefficient` przyjmują tylko mapy, więc dają `ValueError`, także bez `ignore_index` (K-916).
`CrossEntropy(ignore_index=np.array(1))` pomija etykietę 1 w stracie, ale `Trainer` nie uznaje tablicy za liczbę całkowitą i liczy w historii wszystkie pozycje (K-917 b).

Rozstrzygnięte (D-209):
- `_MaskMetric._statistics` przyjmuje też wiersze (M, C) z etykietami (M,) i traktuje je jak piksele: (M, C) → (M, C, 1, 1), (M,) → (M, 1, 1). Reszta liczenia bez zmian, a mapy i maski binarne działają jak dotąd. `Trainer` dalej spłaszcza piksele, także dla `transform` użytkownika.
- `CrossEntropy.__init__` zapisuje `ops._integer(ignore_index, "ignore_index")`, tego samego pomocnika używa już strata w rdzeniu. Nie `operator.index`, bo przyjmuje `True` jako 1. Zły typ daje więc `TypeError` już przy tworzeniu straty, a nie dopiero przy forwardzie.
- K-917 (a) zostaje: całkowite `axis` i `ignore_index` własnej straty są ustawieniami (D-208).
Obie zmiany sprawdzone na kopii: tests/train, tests/nn/loss, tests/core/test_class_losses.py i test_soft_labels.py przechodzą.

COMMIT 1 — testy.
1. `IoU` i `DiceCoefficient` przez `Trainer.train` z walidacją i przez `evaluate(return_dict=True)`: logity (N, K, H, W), etykiety (N, H, W), average micro, macro i weighted, wobec `jaccard_score` i `f1_score` ze sklearn na liczonych pikselach. Bez `ignore_index` i z 255, partia w całości pominięta, ostatnia partia krótsza, klasa nieobecna w partii. Jeden przypadek `gpu` w float32.
2. Bezpośrednie `update` z (M, C) i (M,) daje to samo co te same dane jako mapa. Niezgodna długość wierszy i etykiet → `ValueError`.
3. `CrossEntropy(ignore_index=np.array(1))` i `np.int64(1)`: atrybut jest liczbą `int`, a strata i dokładność w historii są takie jak dla 1. `1.5`, `True` i `np.array([1])` → `TypeError` przy tworzeniu.
Kontrola czułości: klasy z etykiet zamiast z kolumn, oś 0 zamiast 1 przy rozszerzaniu, piksele 255 liczone jako błąd, wiersze liczone jako maska binarna, `ignore_index` zapisany bez zamiany, `operator.index` zamiast `ops._integer`.

COMMIT 2 — naprawa K-916 i K-917 (b). Uzupełnij docstringi `IoU` i `DiceCoefficient` o kształt (M, C) i (M,), a `CrossEntropy` o `TypeError`. Pełna kontrola raz, na końcu.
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

#### F7.3a — `ModelEMA` na GPU i drobne poprawki (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F7.3a (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203 (pkt 4), D-210, D-211, K-918–K-921, Z-259 i „Przegląd F7.3-C”.
Zakres testów: tests/train/test_model_ema.py. Zakres naprawy: lunarlearn/train/callbacks/model_ema.py. `core/`, `amp/`, `Trainer` i `nn/normalization/` bez zmian.

Problem. Na GPU `cupy.fuse` liczy `1 - decay`, wyrażenie z samych skalarów, w float16, a `decay * previous` w pełnej precyzji. Współczynniki nie sumują się do 1: przy 0,999 średnia stałej wagi 1 zbiega do 0,977, a przy 0,9999 maleje do zera (K-918).

Rozstrzygnięte (D-211):
- K-918: `1 - self.decay` liczy Python, a `_blend(previous, current, decay, rest)` zwraca `decay * previous + rest * current`. Komentarz wyjaśnia, dlaczego `rest` jest osobnym argumentem. Dalej jedno wywołanie kernela na parametr, bez odczytu hosta. Sprawdzone na kopii: 100 kroków z AMP zgadza się z `AveragedModel` do 3,6e-7.
- K-919: `u` ze `SpectralNorm` jest buforem: kopiowany przy `update`, podmieniany i przywracany w `average_weights`, wpisywany przez `copy_to` i obecny w stanie. Nazwa bufora wynika ze ścieżki parametru.
- K-920: częściowo leniwy model dalej daje `RuntimeError` (D-203 pkt 4), bo pominięcie warstwy po cichu dałoby niepełną średnią. Komunikat podaje ścieżkę niezainicjalizowanej warstwy i radę: wykonać forward, który jej używa, zainicjalizować ją ręcznie albo usunąć z modelu.
- K-921: docstring `average_weights` mówi, że wewnątrz bloku nie wolno przenosić modelu przez `to()`. Zachowanie bez zmian.

COMMIT 1 — testy.
1. `gpu`, float32 i float64: stała waga 1 zostaje równa 1 po 50 aktualizacjach przy `decay` 0,99, 0,999 i 0,9999. Dziś w float32 wychodzi 0,9911, 0,9989 i 0,9951.
2. `gpu`, float32: 30 zmieniających się wag wobec `AveragedModel` z `get_ema_multi_avg_fn(0.999)`. Zmiany mają być na tyle duże, żeby błąd współczynnika przekraczał tolerancję. Ten sam test na CPU.
3. `SpectralNorm`: po `copy_to` do drugiego modelu i po zapisie i odczycie EMA wyjście w `eval()` jest takie jak w źródle z zainstalowaną średnią. `average_weights` przywraca `u` bitowo, także po forwardzie w trybie treningu wewnątrz bloku.
4. Model z nieużywaną leniwą warstwą: `RuntimeError` zawiera jej ścieżkę.
5. Waga 0-wymiarowa (jak `logit_scale` w CLIP): kilka aktualizacji, zapis, odczyt i dalsze aktualizacje dają wartość ze wzoru.
Kontrola czułości: `1 - decay` z powrotem w kernelu, `rest` rzutowane na float16, `u` pominięty w `update`, w `copy_to` i w stanie (osobne próby), `u` nieprzywrócony, komunikat bez ścieżki.

COMMIT 2 — naprawa K-918–K-921. Usuń markery xfail. K-921 sprawdź przez odczyt docstringu.

COMMIT 3 — `F7.3a: speed up …` (Z-259, AGENTS.md §6.1a). Na CPU aktualizacja w miejscu: `average *= d`, potem `average += (1 - d) * w`. Orientacyjnie 0,348 → 0,221 ms na 200 tys. wag. GPU zostaje przy jednym kernelu na parametr.
Pilnuj, żeby średnia nie dzieliła tablicy z modelem ani z oddanym stanem (sprawdza to `test_state_is_independent`). Pomiar przez `scripts/compare.py` na CPU i GPU, dwa zgodne przebiegi `clear`. Bez zysku co najmniej ok. 20% cofnij zmianę i zapisz to jednym zdaniem.
Zmierz też ponownie krok M1 z EMA i bez niej na GTX 1060, bo wynik z F7.3 (+9,9%) dotyczy błędnego kernela.

`Trainer` się nie zmienia, więc pełna kontrola raz, na końcu.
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

#### F7.5a — typ wczytanych buforów (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F7.5a (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-123, D-215, K-927 i Z-263.
Zakres testów: tests/nn/test_module_state.py i tests/train/models/zoo_checks.py (tylko usunięcie obejścia). Zakres naprawy: lunarlearn/nn/module.py (`_StateLoad.restore`). `amp/`, `Trainer` i warstwy bez zmian.

Problem. `_StateLoad.restore` wstawia kopię wczytanej tablicy, więc bufor (np. `running_mean` w BatchNorm) dostaje typ ze stanu, a parametr zachowuje typ modelu. Model float32 po wczytaniu stanu float64 liczy w `eval()` w float64. PyTorch kopiuje wartości do istniejącego bufora i zachowuje jego typ.

Rozstrzygnięte (D-215):
- Wczytana tablica jest rzutowana na typ istniejącego bufora i zostaje niezależną kopią na jego urządzeniu.
- Rzutowanie tylko „same_kind”: float64 ↔ float32 i int → float działa. Zespolone → rzeczywiste i float → int dają `ValueError` ze ścieżką i oboma typami, przed zapisem czegokolwiek (atomowo, jak błąd kształtu). PyTorch po cichu obciąłby wartości, tu wybieramy błąd.
- CuPy nie obsługuje `astype(..., casting=...)`. Najpierw `np.can_cast(state.dtype, current.dtype, "same_kind")`, potem zwykłe `astype(current.dtype, copy=True)`.
Sprawdzone na kopii `633ef89`: tests/nn/test_module_state.py i tests/train przechodzą na CPU, a ich testy stanu i zoo na GPU, także bez obejścia w `zoo_checks.py`.

COMMIT 1 — testy.
1. `BatchNorm2D` float64 → float32 i float32 → float64, stan wczytany przed pierwszym forwardem i po nim, CPU i `gpu`: typ `running_mean`, `running_var` i wyniku w `eval()` jak w modelu docelowym, wartości jak w torch po `load_state_dict` tego samego stanu. Ten sam typ: wartości bitowo zgodne.
2. Stan z CPU float64 wczytany do modelu na GPU w float32 i odwrotnie (`gpu`).
3. Bufor nie dzieli tablicy ze stanem także przy zgodnych typach: zmiana jednego nie zmienia drugiego.
4. Bufor zespolony i, w małej warstwie testowej, float wczytany do licznika int: `ValueError` ze ścieżką, a wagi i bufory modelu bez zmian, przy `strict=True` i `strict=False`. Stan int do bufora float działa.
5. Usuń `_single_precision` i komentarz z K-927 z tests/train/models/zoo_checks.py. Testy `test_cpu_and_gpu` w test_resnet.py i test_regnet.py dostają wtedy xfail K-927.
Kontrola czułości: brak rzutowania, rzutowanie na `backend.DTYPE` zamiast typu bufora, brak kopii przy zgodnych typach, brak kontroli rodzaju typu, kontrola dopiero przy zapisie, pominięte przeniesienie na urządzenie. Jeśli któraś próba nie zmienia zachowania, wyjaśnij dlaczego.

COMMIT 2 — naprawa K-927. Usuń markery xfail. Uzupełnij docstring `load_state_dict` (bufory i parametry zachowują typ i urządzenie modelu, nowy `ValueError`).

To zmiana w rdzeniu modułów: na końcu pełna kontrola. Optymalizacji nie szukaj, wczytanie stanu nie jest w pętli treningu.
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
Zadanie F7.8 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-106, D-107, D-203, D-204, K-035, K-525, K-527, K-528, K-908, K-910, K-922, K-924, Z-107, Z-108 i D-213. Wymaga F7.4.
Zakres testów: tests/train/models/, tests/nn/transformer/ (Swin), tests/nn/regularizers/ (K-922). Zakres naprawy: lunarlearn/train/models/vision/vit_b16.py, deit.py, swin.py, lunarlearn/nn/transformer/swin_transformer.py (K-528 i K-924), swin_block.py (tylko K-924)
i lunarlearn/nn/regularizers/base_regularizer.py (tylko K-922).

COMMIT 1 — testy. Wspólny zestaw z F7.5 oraz:
1. Liczba parametrów dla 224×224 i 1000 klas: ViT-B/16 i DeiT-B 86 567 656, DeiT-B z tokenem destylacji 87 338 192, DeiT-Ti 5 717 416, DeiT-S 22 050 664 (timm), Swin-T 28 288 354, Swin-S 49 606 258, Swin-B 87 768 224 (torchvision). DeiT-Ti i Swin-T przez utworzenie, większe wzorem albo `slow`.
2. Mały ViT wobec torch z tymi samymi wagami: norma przed gałęziami i jedna na końcu, biasy w attention i projekcji łatek, bez normy po łatkach, GELU, token klasy. Wynik i gradienty.
   Wynik modeli zoo: dziś `VIT_B16` i `DeiT` zwracają krotkę (logity, None). Bez destylacji mają zwracać same logity (D-203 pkt 1). Z tokenem destylacji w treningu para (logity klasy, logity destylacji), a w `eval()` ich średnia (Touvron i in. 2021). `VisionTransformer` dalej zwraca parę.
3. Swin: K-528. `SwinTransformer(patch_size=2, embed_dim=8, depths=(2, 2), num_heads=(2, 4), window_size=4)` na 8×8 i 12×12 (wymagana wielokrotność 16) oraz `SwinTiny()` na 192×192 (wielokrotność 224) dają ValueError z rozmiarem obrazu, etapem, siatką, oknem, wielokrotnością i najbliższymi poprawnymi rozmiarami.
   `SwinTiny()` działa bez argumentów (K-527), forward na 224×224 (`slow`, ok. 2,5 s na CPU w float32).
4. K-922: globalna kara L1 i L2 na `MultiHeadAttention(bias=True)` z niezerowymi biasami liczy tylko Wq, Wk, Wv i Wo (wartość i gradient wobec torch), jak `test_recurrent_biases`. To samo dla małego ViT: bez biasów attention, łatek i Dense.
5. K-924: `SwinTransformer(norm_layer=RMSNorm)` z dwoma etapami: forward, niezerowy gradient każdej skali i odczyt do nowego modelu. Szerokość normy rośnie z etapem. `norm_layer=None` i własna klasa normy działają jak dziś.

COMMIT 2 — naprawa.
- K-908: w ViT i DeiT `bias=True`, `patch_bias=True`, bez normy po łatkach i `norm_position="pre"`. Swin z `patch_bias=True`.
- Z destylacją `VisionTransformer` ma dwie końcowe normy (`cls_head` i `dist_head`), a DeiT jedną wspólną, stąd 2·d_model parametrów za dużo. Jeśli wspólna norma zmieniłaby format stanu bez destylacji, zatrzymaj się i opisz warianty.
- K-527: `patch_size=4` domyślnie. K-035: krotki. K-910: ValueError zamiast `assert`, docstringi z publikacją. Dalsze argumenty `**kwargs` przechodzą do `VisionTransformer`.
- K-528: kontrola na początku `SwinTransformer.forward`. Każdy bok musi być wielokrotnością `patch_size·window_size·2^(etapy−1)`. Błąd w `SwinBlock.forward` zostaje dla bezpośredniego użycia bloku.
- K-922 (Z-260): dopisz `bq`, `bk` i `bv` do nazw biasów w `BaseRegularizer._regularizers` i do docstringu `__call__`. `bo` już tam jest.
- K-924 (Z-261): `SwinBlock` i `SwinTransformer` tworzą `RMSNorm` przez `_make_norm` z F7.4, z szerokością swojego etapu. Domyślny Swin bitowo bez zmian. `_make_norm` podaje innym klasom `axis=-1`, a Swin dziś tworzy normę bez argumentów: klasa normy bez argumentu `axis` ma działać dalej.
Kontrola czułości: norma po gałęzi, brak ostatniej normy, brak biasu łatek, dodatkowa norma łatek, token klasy na końcu, wielokrotność bez 2^(etapy−1), kontrola tylko wysokości obrazu, brak `bk` na liście biasów, szerokość normy z pierwszego etapu.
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
Zadanie F7.9 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203 (pkt 1, 2, 6), D-204, K-269, K-417, K-470, K-648, K-888–K-890, K-909, K-910, K-926, Z-087, Z-262 i D-213. Wymaga F7.2 i F7.4.
Zakres: lunarlearn/train/models/nlp/, błąd typu w lunarlearn/nn/layers/embedding.py (K-910) i uwaga krzyżowa w `DecoderBlock` (K-926) → tests/train/models/test_nlp.py, test_generate.py, tests/nn/layers/, tests/nn/transformer/.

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
8. K-926: `Transformer` z dwoma stosami i `attention=CausalScaledDotProductAttention`. Uwaga krzyżowa widzi całe źródło (oprócz paddingu): wynik i gradienty `DecoderBlock` wobec torch, zmiana ostatniego tokenu źródła zmienia logity pierwszej pozycji celu, a dekodowanie z cache po 1 i po 3 tokeny daje wynik pełnego forwardu. Uwaga własna dekodera zostaje przyczynowa.
9. Z-262: `CausalScaledDotProductAttention` z cache wobec torch dla kroku po jednym tokenie i po kilka, z paddingiem w kluczach i bez, na CPU i GPU. Te testy przechodzą już dziś i chronią optymalizację z F7.9N.
Kontrola czułości: cała sekwencja przy cache, pozycje od 0 przy cache, suma top-p ostro większa, sortowanie rosnące, tokeny po `eos`, brak powrotu trybu, projekcja BERT z kopią wagi, dodatkowa warstwa Dense w głowie LLaMA, biasy w LLaMA, norma po gałęzi w GPT-2, a na dzisiejszym kernelu: brak maski przyczynowej dla kilku tokenów naraz i pominięty padding przy jednym tokenie.
```

#### F7.9N — naprawa modeli NLP i `generate` (N)

**Agent · effort:** Codex · high

```text
Zadanie F7.9N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6.
Napraw: K-269, K-417, K-470, K-648, K-888 (część LLaMA), K-889, K-890, K-909 (wyjście modeli), K-910 (`Embedding`), K-926, K-932–K-934 i pozostałe K z xfaili F7.9. Kontrakt: D-203, D-213, D-221, D-222 i prompt F7.9. Zakres zmian: lunarlearn/train/models/nlp/, przyjmowanie tablic w lunarlearn/nn/layers/embedding.py, lunarlearn/nn/transformer/decoder_block.py (K-926)
i lunarlearn/nn/transformer/attention/causal_scaled_dot_product_attention.py (Z-262).
- Jedna implementacja `generate` w prywatnym module `train/models/nlp/_generation.py`, której używają GPT2, LLaMA i T5. Wzorem jest generowanie z cache w `examples/03_char_gpt.py`. Próbkowanie na tablicy hosta w NumPy: jeden odczyt logitów ostatniej pozycji na krok, bez `Tensor.__setitem__` (K-648).
- `pad_idx`, `cache` i `use_cache` podawane po nazwie (K-417). GPT-2 (K-932): `norm_position="pre"`, `final_norm=True`, `output_bias=False`, `bias=True`. LLaMA: `norm=RMSNorm`, `ff_activation="swiglu"`, `final_norm=True`, `tie_weights=False`, `output_bias=False`, bez dodatkowej warstwy głowy (argumenty z F7.4).
- BERT (K-269, K-889): stany ukryte bierz z `Transformer.encoder`, bez projekcji na słownik. Projekcja MLM liczy h @ W.T z tym samym parametrem embeddingu, z własnym biasem, także po zapisie i odczycie przed pierwszym forwardem.
- Architektura BERT (K-933, D-222) według Devlina i in. (2019): `norm_position="post"`, `bias=True`, LayerNorm po sumie embeddingów tokenów i pozycji, bez dodatkowej normy końcowej, tanh zamiast GELU w poolerze (pierwsza Dense głowy NSP). Docstring opisuje brak embeddingu segmentów (2·d_model parametrów mniej).
- K-934: zero warstw i `ff_dim=0` dają `ValueError` z nazwą argumentu.
- K-910: `Embedding` przyjmuje tablicę NumPy albo CuPy z numerami całkowitymi, jak `Dense` i `LayerNorm`, z tym samym wynikiem, gradientem i kontrolą zakresu co dla `Tensor`.
- T5 (K-890): `BaseLayer.__call__` wymaga pozycyjnego wejścia. `generate`: `int64` na wejściu dekodera, trzy wartości z `Transformer.decoder`, projekcja jak w `Transformer.forward`, enkoder liczony raz. `T53B` i `T511B` mają w publikacji 32 i 128 głów po 128 wymiarów, czego `MultiHeadAttention` nie obsługuje: docstring opisuje to odstępstwo.
- K-926: gdy `attention` jest `CausalScaledDotProductAttention` albo jej podklasą, `DecoderBlock` tworzy `cross_attn` ze zwykłym `ScaledDotProductAttention`. Maska przyczynowa dotyczy tylko pozycji celu, a źródło jest znane w całości (Vaswani i in. 2017). Opisz to w docstringu `DecoderBlock` i `Transformer`. Inne kernele bez zmian.
- Zmiana domyślnego wyniku z krotki na logity to zmiana publicznego API (D-203): opisz ją w docstringach i sprawdź użycia w `examples/`.
Optymalizacja (AGENTS.md §6.1a), osobny commit: zmierz `generate` 200 tokenów małego GPT-2 z cache na CPU i GTX 1060 i liczbę odczytów hosta na krok (ma być jeden).
Z-262, osobny commit `F7.9N: speed up …`: `CausalScaledDotProductAttention` nie tworzy maski przyczynowej, gdy S ≤ start_pos + 1, bo każde zapytanie widzi wtedy wszystkie klucze. Maska paddingu dalej działa. Zmierz przez `scripts/compare.py` 8 tokenów po prefiksie 1024 w samym `MultiHeadAttention`
(F7.4-C, i5-4460: 9 ms przed F7.4, 40 ms po) i krok całego `Transformer`, na CPU i GTX 1060. Wyniki bitowo bez zmian.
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

#### F7.10a — szybsze konwolucje grupowe, normalizacje i dekodowanie (N)

**Agent · effort:** Codex · high

```text
Zadanie F7.10a (typ N, sama optymalizacja). Szablon: docs/PLAN.md §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-224–D-226, Z-267, Z-271–Z-273 i sekcje „Punkt kontrolny F7.10”, F7.9N oraz „Przegląd F7.9 i F7.9N”. Wymaga F7.10.
Cztery niezależne części w podanej kolejności, każda w osobnym commicie `F7.10a: speed up …`. Testów i publicznego API nie zmieniaj.
Każdą część zmierz osobno przez `scripts/compare.py` na CPU i GTX 1060 w dwóch zgodnych przebiegach (AGENTS.md §6.1a), z przypadkami po 1–50 ms. Część bez zysku cofnij i zapisz to jednym zdaniem. Jeśli część wymaga większych zmian, niż opisano, zapisz Z i przejdź do następnej.
Pełna kontrola raz, na końcu zadania.

CZĘŚĆ 1 — konwolucje grupowe, lunarlearn/nn/layers/conv_nd.py (`ConvND.forward`).
Problem: pętla po grupach robi osobne im2col, mnożenie i transpozycję dla każdej grupy. W ConvNeXt-T to 6624 wywołania im2col na krok i 7,6 s na krok na RTX 4090.
Prototyp z F7.10 (wynik i gradienty zgodne do 1,1e-14 w float64):
1. jedno `ops.im2col` całego wejścia z `groups=1`: (C_in·K, P·N), kanał zmienia się najwolniej, K to liczba pól jądra, P liczba pozycji;
2. `reshape` do (G, C_in/G·K, P·N) i jedno wsadowe `ops.matmul` z wagą (G, C_out/G, C_in/G·K);
3. `reshape` do (C_out, *out_spatial, N), bias i jedna transpozycja do (N, C_out, *out_spatial).
Wyniki z F7.10 na RTX 4090: ConvNeXt-T 7570 → 90 ms, MobileNetV2 3214 → 72 ms, ResNeXt-50 259 → 99 ms. Dla `groups=1` wynik i czas zostają bez zmian. Sprawdź też 1D i 3D, rozstęp, AMP, brak biasu i `groups` równe liczbie kanałów z kilkoma filtrami na kanał.
Pamięć: szczyt puli CuPy przed i po dla ConvNeXt-T (małe wejście) nie może wzrosnąć.

CZĘŚĆ 2 — normalizacje, lunarlearn/nn/layers/rmsnorm.py, groupnorm.py, instancenorm.py i w razie potrzeby _normalization.py.
1. `RMSNorm` jako jeden węzeł z własnym backwardem. Dla r = sqrt(mean(x²) + ε) i y = γ·x/r: grad_x = (γ·g − x/r · mean(γ·g·x/r))/r, grad_γ to suma g·x/r po pozostałych osiach. Komentarz wyprowadza ten wzór.
2. `GroupNorm` i `InstanceNorm` przez istniejące `_affine_normalize` na wejściu po `reshape`, jak `LayerNorm`.
Wyniki z F7.10, forward i backward warstwy na RTX 4090: `RMSNorm` szybszy o 32–51%, `GroupNorm` i `InstanceNorm` o 22–51%. Gradientu prototypu `RMSNorm` nikt nie porównał, więc sprawdź go z gradientem numerycznym i torch. Zachowaj typy w AMP: statystyki float16 liczone w float32.

CZĘŚĆ 3 — krok dekodowania, lunarlearn/nn/transformer/transformer.py (`decoder`, `forward`), lunarlearn/nn/layers/positional_encoding.py i maska w kroku `T5.generate` (lunarlearn/train/models/nlp/t5.py).
Problem. Z-262 usunęła zbędną maskę z kernela przyczynowego, ale krok całego `Transformer` nie przyspieszył (F7.9N, 2 warstwy, prefiks 1024: ok. 6,7 ms na i5-4460 i 15 ms na GTX 1060).
(a) `Transformer.forward` tworzy w każdym kroku maskę (L, L), chociaż przy jednym nowym tokenie wybrany z niej wiersz ma same jedynki. To samo robi `step` w `T5.generate`.
(b) `Transformer.decoder` tworzy zerowy tensor (1, L, D) i dodaje do niego całą tablicę pozycji, żeby odczytać T ostatnich wierszy.

Najpierw zmierz profilem udział (a) i (b) w kroku, na CPU i GTX 1060. Część bez zysku z AGENTS.md §6.1a pomiń i zapisz to jednym zdaniem.
1. Przy jednym nowym tokenie (T = 1) nie twórz maski przyczynowej. Zostaje sama maska paddingu, a bez paddingu `None`. Maska paddingu w cache i maska uwagi krzyżowej bez zmian. Przy T > 1 bez zmian.
2. Pozycje [prefix, prefix + T) odczytaj bezpośrednio z tablicy (`learnable` i `sinusoidal`), bez tensora o długości L. Zachowaj `ValueError` po przekroczeniu `max_len`, typ wyniku, AMP, gradient wyuczonych pozycji i leniwe tworzenie wag po wczytaniu stanu.
Wyniki bitowo bez zmian: z paddingiem i bez, T = 1 i T > 1, wszystkie tryby pozycji, kernele zwykły, przyczynowy, lokalny i liniowy, CPU i GTX 1060. Jeśli któryś przypadek się różni, zatrzymaj się i opisz różnicę.
Pomiar przez `scripts/compare.py` w dwóch zgodnych przebiegach: krok po jednym tokenie przy prefiksie 128 i 1024, z paddingiem i bez, oraz `generate` małego GPT-2 (kilkanaście tokenów, żeby przypadek trwał najwyżej ok. 50 ms na CPU).

CZĘŚĆ 4 — kopiowanie prefiksu (Z-271), lunarlearn/train/models/nlp/_generation.py.
Osobno zmierz dla GPT-2 i LLaMA z cache koszt tworzenia tensora całego prefiksu przed wycięciem nowego tokenu. Po pierwszym kroku spróbuj wyciąć nowy token na hoście przed utworzeniem tensora. Zachowaj pełny prompt w pierwszym kroku, pełne ID w T5 do maski i pełne sekwencje bez cache.
Sprawdź liczbę przesyłanych ID oraz bitową zgodność tokenów, także z lewym paddingiem, EOS, stream=True i próbkowaniem przy stałym ziarnie. Porównaj z wersją po części 3 na CPU i GTX 1060 przez scripts/compare.py. Zostaw zmianę tylko przy zysku według AGENTS.md §6.1a, w przeciwnym razie zapisz wynik pomiaru.
```

##### F7.10a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F7.10a na gałęzi rework: konwolucje grupowe, normalizacje i dekodowanie. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F7” w §6 i prompt F7.10a.
Zakres: commity z `git log --oneline --grep="^F7.10a:"`.

Oprócz punktów szablonu sprawdź:
1. 200 losowych konfiguracji `ConvND` 1D–3D (grupy, rozstęp, krok, padding) wobec torch, wynik i gradienty, float64 na CPU i float32 na GTX 1060.
2. Trzy normalizacje z AMP i bez wobec torch, także przy wartościach bliskich zera i dużych.
3. Czas i szczyt pamięci MobileNetV2 i ConvNeXt na małych obrazach przed i po zmianie.
4. Dekodowanie po jednym tokenie i po kilku wobec pełnego forwardu: losowe długości prefiksu, padding i tryby pozycji.
```

#### F7.10b — poprawność modeli językowych: `ModelEMA`, wczytywanie BERT, walidacja `generate` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.10b (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203, D-211, D-223, D-225, D-226, K-935–K-938, Z-269, Z-270, Z-274 i „Punkt kontrolny F7.10”. Wymaga F7.10a.
Zakres testów: tests/nn/transformer/, tests/train/models/test_nlp.py, tests/train/models/test_generate.py, tests/train/test_model_ema.py.
Zakres naprawy: lunarlearn/nn/transformer/transformer.py i decoder_block.py, lunarlearn/train/models/nlp/bert.py, _generation.py i t5.py, docstring w lunarlearn/train/callbacks/model_ema.py. Publiczne podpisy i ogólny mechanizm odczytu stanu bez zmian.
Trzy niezależne części, A → B → C. Commity: jeden z testami wszystkich części (xfail z numerem K), potem po jednym z naprawą każdej części. Kontrola czułości i pełna kontrola raz, na końcu.

CZĘŚĆ A — nieużywane warstwy (K-938).
Problem. `ModelEMA` zgłasza `RuntimeError: ModelEMA found an uninitialized layer` dla GPT-2, LLaMA, BERT i każdego `Transformer(decoder_only=True)` albo `encoder_only=True`. Model tworzy leniwe warstwy, których forward nigdy nie używa:
`enc_pos_encoding` oraz `cross_attn` i `norm2` każdego bloku przy `decoder_only`, `dec_pos_encoding` przy `encoder_only`, a w BERT także `transformer.linear`.
Rozstrzygnięte: `ModelEMA` zostaje bez zmian (D-211 pkt 3), bo słusznie zatrzymuje się na nieutworzonej warstwie. Naprawiamy modele.

Testy:
1. Po jednym forwardzie żadna warstwa modelu nie czeka na inicjalizację (`_awaiting_initialization`): GPT-2, LLaMA, BERT z głową MLM i bez, T5, ViT, Swin oraz `Transformer` w trzech trybach, ze wszystkimi `pos_mode`, normami i `use_cross_attn` w `DecoderBlock`.
2. Dwa kroki `Trainer` z `ModelEMA` dla GPT-2, LLaMA i BERT: średnia jak w `torch.optim.swa_utils.AveragedModel` w float64, walidacja na średnich wagach, po niej wagi treningowe bitowo jak przed nią.
3. Stan zapisany przed zmianą wczytuje się do modelu po zmianie, przed pierwszym forwardem i po nim. Najpierw sprawdź, czy taki stan zawiera klucze usuniętych warstw. Jeśli zawiera, zatrzymaj się i opisz warianty.

Naprawa. Nie twórz warstw, których dany tryb nie użyje, i zostaw atrybut równy `None`. BERT przestaje tworzyć nieużywaną głowę `transformer.linear` albo ustawia ją na `None`. Sprawdź wszystkie miejsca, które czytają te atrybuty (`_plan_load`, zoo, przykłady).
Wynik, nazwy pozostałych parametrów i losowanie wag zostają bitowo bez zmian. Sprawdź to na 20 krokach treningu małego modelu z examples/03_char_gpt.py przed i po.
Docstring `ModelEMA`: średnia pamięta ok. 1/(1 − decay) kroków, a wagi początkowe mają po n krokach udział decay^n. Reguła: 1/(1 − decay) najwyżej ok. 1/10 liczby kroków, np. 0,99 dla 2000 kroków. W F7.10 domyślne 0,999 dało po 2000 kroków stratę 1,690 wobec 1,561 bez średniej. Domyślnej wartości nie zmieniaj i nie dodawaj argumentów.

CZĘŚĆ B — wspólna waga BERT przy odczycie stanu (K-935). Wzoruj się na `Transformer._plan_load` i kontrakcie `Module.load_state_dict`.
1. Porównaj odczyt przed pierwszym forwardem i po nim, dla strict=True i False. W pełnym stanie zmień tylko mlm_head.3.W.master_data[0,0] o 1. Sprzeczne kopie mają dać ValueError z obiema ścieżkami przed zmianą modelu. Sprawdź też konflikt ustawień wspólnego parametru.
2. Przy zgodnych kopiach sprawdź logity po odczycie i tożsamość W. Dla stanu częściowego sprawdź brakujące klucze w obu trybach i odtworzenie wspólnej wagi przy strict=False z samej projekcji albo samego embeddingu. Uwzględnij BERT bez głowy MLM.
3. W BERT._plan_load użyj plan.check_copy dla przyszłych powiązań embeddingu i projekcji MLM. Zachowaj leniwe tworzenie parametrów i osobny bias projekcji.

CZĘŚĆ C — walidacja `generate` i długości źródła T5 (K-936, K-937).
1. K-936. Porównaj GPT-2, LLaMA i T5 dla całkowitych skalarów NumPy i zwykłych int, także przy stream=True. Przy V=19 i tym samym ziarnie próbkowanie z top_k=np.uint8(3) daje te same tokeny co z 3. Przy max_len=24 i max_new_tokens=np.int8(127) wymagaj ValueError przed pierwszym forwardem. Sprawdź też poprawną długość graniczną. Po walidacji typów zamień max_new_tokens i niepuste top_k na int przed arytmetyką. Nadal odrzucaj bool i liczby zmiennoprzecinkowe.
2. K-937. Sprawdź długość źródła T5 osobno od limitu 1 + max_new_tokens dekodera. Źródło o długości max_len jest poprawne, dłuższe o jeden daje ValueError przed budową maski i wywołaniem enkodera, także dla zera nowych tokenów i w trybie strumieniowym. Sprawdź, że odrzucone wywołanie nie inicjalizuje embeddingu.

Kontrola czułości na kopii z naprawą:
- A: przywrócenie każdej z nieużywanych warstw osobno, brak `norm2` albo `cross_attn` w zwykłym dekoderze, `None` w złym trybie;
- B: pominięcie kontroli konfliktu, zignorowanie jedynej kopii z MLM i zastąpienie wspólnego parametru kopią.
- C: osobne usunięcie każdej konwersji, odłożenie walidacji źródła do pierwszego kroku i odrzucenie źródła o długości dokładnie max_len.
```

#### F7.10c — zerowa wariancja w `GaussianNB` i czas zestawu CPU (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F7.10c (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj w docs/STATUS.md K-939, Z-275, D-175, D-226 i „Punkt kontrolny F7.10”.
Zakres: tests/ml/test_nonfinite_state.py, lunarlearn/ml/naive_bayes/gaussian_nb.py (`fit`), a w ostatnim commicie tylko markery w testach.

COMMIT 1 — testy. Docstring obiecuje wariancję 0 dla cechy stałej w klasie przy `eps=0`. Obecny test używa jednego zestawu liczb i pada tylko na RTX 4090. Dodaj test na wielu losowych stałych i licznościach klas (np. 300 zbiorów, stałe ziarno), CPU i `gpu`, float32 i float64.
Na obecnym kodzie wariancja jest niezerowa w ok. połowie zbiorów także na CPU i GTX 1060, więc test jest odtwarzalny bez poda. Istniejący test zostaje.
COMMIT 2 — naprawa K-939. Po `shift = Y.T @ centered / n_k` dodaj drugie przejście: `shift += Y.T @ (centered - shift[codes]) / n_k`. Średnia klasy zaokrągla się o 1 ulp, a drugie przejście liczy średnią reszt i usuwa ten błąd, jak `_column_mean`. W F7.10 dało 0 w 300 z 300 zbiorów na CPU, GTX 1060 i RTX 4090.
Sprawdź zgodność ze scikit-learn i brak nowych niezerowych wariancji. Zmierz koszt `fit`.
COMMIT 3 — `F7.10c: mark long tests as slow`. Zestaw CPU trwa 138,6 s przy limicie 120 s (`pytest -n 4 --dist loadfile`, i5-4460). 28 testów trwa ponad 2 s i zajmuje razem 116 s procesora, najwięcej w `test_config`, `test_imports`, `test_tensor`, `test_optimizers`, `test_swin`, `test_trainer_schedulers`, `test_resnet` i `test_googlenet`.
Zmierz `--durations=60` i oznacz `slow` testy ponad ok. 2 s (AGENTS.md §5 pkt 6). Nie usuwaj i nie skracaj testów. W szybkim zestawie zostaje choć jeden test każdej funkcji, której dotyczą, a strażnicy importów i backendu zostają szybcy. Wynik poniżej 120 s w dwóch przebiegach bez innych zadań.
Jeśli to nie wystarczy, zapisz Z z dalszymi pomysłami. W STATUS.md podaj czas zestawu szybkiego i wolnego przed i po oraz listę oznaczonych testów.
```

#### F7.10d — start i kolekcja szybkiego zestawu CPU (S)

**Agent · effort:** Codex · medium

```text
Zadanie F7.10d (typ S, tylko testy i ich konfiguracja). Przeczytaj w docs/STATUS.md D-229, Z-279, D-175 i sekcję „F7.10c”. Bez poda.
Zakres: tests/conftest.py, pomocnicy testów i pyproject.toml. Nie zmieniaj kodu biblioteki, asercji, tolerancji, przypadków ani ich identyfikatorów.

Zestaw `pytest -n 4 --dist loadfile` trwa 125–142 s na i5-4460. Testy zajmują 350–403 s procesora, czyli 88–101 s zegara. Pozostałe ok. 36–44 s to start, kolekcja i nierówny koniec.

NAJPIERW pomiar: czas samej kolekcji (ok. 17 s w jednym procesie), profil kolekcji i czas importów. Zapisz, co naprawdę kosztuje, zanim cokolwiek zmienisz.
COMMIT 1 — kolekcja. Każdy z 4 procesów zbiera 34 tys. testów, a marker odrzuca z nich 13 tys. Sprawdź, ile daje nietworzenie wariantów `gpu`, gdy wyrażenie `-m` je wyklucza.
Dowód: lista wybranych testów (`--collect-only -q`) jest identyczna przed i po dla: domyślnego `-m`, `-m gpu`, `-m "gpu and not slow"`, `-m "slow and not gpu and not network"` i `-m ""`. Przy wątpliwym wyrażeniu zbieraj wszystko. Cicho pominięty test jest gorszy niż wolna kolekcja.
COMMIT 2 — `torch._dynamo`. Pierwszy optymalizator torch ładuje 836 modułów, ok. 4–7 s w każdym procesie. Sprawdź, czy da się tego uniknąć w testach bez zmiany wyników wyroczni.
Nie zmieniaj wersji torch ani jego plików. Jeśli wymaga to podmiany wewnętrznych funkcji torch, która mogłaby zmienić wyrocznię, zrezygnuj i opisz to.
Zmianę, która nie daje zysku ponad rozrzut, cofnij i zapisz to jednym zdaniem.

Pomiar: wersje na przemian, co najmniej 3 przebiegi każdej, bez innych zadań. Rozrzut jednego kodu sięga 16 s, więc podaj wszystkie czasy, medianę i sumę czasu testów. Przed pomiarem poproś właściciela o zamknięcie ciężkich programów w tle.
Cel: mediana poniżej 120 s. Do czasu tego zadania obowiązuje limit 150 s (D-229). Na koniec zaproponuj właścicielowi stały limit w Z. Jeśli cel nieosiągnięty, oceń tam także podział długich plików testów i limit liczony jako suma czasu testów.
Na koniec `python scripts/check.py full` (raz), STATUS.md, raport wg AGENTS.md §7.
```

#### F7.11 — U-Net i DeepLabV3+ (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.11 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203 (pkt 1–3) i K-901. Wymaga F7.2 i F7.2a.
Zakres testów: tests/train/models/test_segmentation.py. Zakres naprawy: lunarlearn/train/models/segmentation/.

Rozstrzygnięte (D-203): wynik to surowe logity (N, K, H, W) w rozmiarze wejścia, bez końcowej aktywacji. Argument `final_activation` zostaje, domyślnie None. `num_classes=1` daje jeden kanał do `BinaryCrossEntropy` z logitami.
Softmax po klasach to oś 1. Dziś `get_activation("softmax")` liczy po ostatniej osi, czyli po szerokości obrazu.

COMMIT 1 — testy.
1. Wspólny zestaw z F7.5 dla `UNet` (bilinear i transposed) i `DeepLabV3Plus`, z domyślnymi argumentami i małymi.
2. U-Net (Ronneberger i in. 2015, z normą i paddingiem): szerokości enkodera f, 2f, 4f, …, środek f·2^depth, dekoder malejąco f·2^(depth−1), …, f. Kształty map na każdym poziomie, liczba parametrów małej konfiguracji ze wzoru, cały mały model wobec torch z tymi samymi wagami (wynik i gradienty).
   Wejście niepodzielne przez 2^depth → ValueError z najbliższymi poprawnymi rozmiarami.
3. DeepLabV3+ (Chen i in. 2018): ASPP z rozstępami, gałąź obrazu, cechy niskiego poziomu w rozdzielczości 1/4 i zmniejszone do 48 kanałów (skalowane w dół w małych konfiguracjach), powiększanie do rozmiaru cech i wejścia także dla rozmiarów niepodzielnych. Bloki wobec torch.
4. Trening L3 U-Net (`slow`): `make_shapes_segmentation`, `CrossEntropy`, kilkaset kroków. Średnie IoU klas na nowych danych ≥ 0,80. Osobno krótki trening z pikselami 255 i `ignore_index=255` przez `Trainer`, z metryką `IoU` (F7.2a).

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
Zadanie F7.12 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203, K-902 i K-903. Wymaga F7.3a i F7.11.
Zakres testów: tests/train/models/test_ddpm.py. Zakres naprawy: lunarlearn/train/models/diffusion/ddpm.py.

COMMIT 1 — testy.
1. `DiffusionSchedule`: β, ᾱ i wariancja a posteriori β̃_t = β_t(1 − ᾱ_{t−1})/(1 − ᾱ_t) policzone w teście w float64, dla T = 1, 50 i 1000, także w float32 na GPU. `q_sample` dla (N, 2), (N, C, H, W) i różnych t w partii, t jako `Tensor` i tablica.
2. `p_mean_variance`: średnia 1/√α_t · (x_t − β_t/√(1 − ᾱ_t)·ε) (Ho i in. 2020, równ. 11). Druga, niezależna wyrocznia: średnia a posteriori q(x_{t−1} | x_t, x_0) z równ. 7 dla x_0 odtworzonego z ε. Obie muszą dać to samo.
   Przy t = 0 wynik bez szumu dla tych wierszy partii, które mają t = 0, także gdy partia ma różne t.
3. Próbkowanie bez grafu gradientu, w `eval()`, z powrotem trybu. To samo ziarno daje te same próbki. Dokładny model ε dla rozkładu normalnego (wzór zamknięty) daje próbki o właściwej średniej i wariancji (tolerancja z liczby próbek).
4. `UNetEpsPredictor` i `TimeChannel`: wspólny zestaw z F7.5, wynik w kształcie wejścia, kanał czasu bez wpływu wartości z innych wierszy partii. Strata DDPM: skalar, wzór MSE na szumie, losowanie t z całego zakresu 0..T−1.
5. Trening L3 (`slow`): dane 2D (osiem gaussów albo dwa księżyce) i mały MLP z embeddingiem czasu zbudowany w teście z publicznych warstw, z `ModelEMA`. Podaj `decay` jawnie, 1/(1 − decay) najwyżej ok. 1/10 liczby kroków (np. 0,99 dla 2000), bo przy domyślnym 0,999 średnia zawiera jeszcze wagi początkowe (F7.10). Odległość energetyczna próbek od nowych danych ≤ 2× odległość między dwoma zbiorami prawdziwych danych albo próg z kilku ziaren, podany w komentarzu. Średnie wagi nie gorsze niż bieżące.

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

#### F7.12a — test skupisk i zakres t w DDPM (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F7.12a (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203, D-232, K-944, K-945, Z-282, Z-283 i „Przegląd F7.12”.
Zakres testów: tests/train/models/test_ddpm.py. Zakres naprawy: lunarlearn/train/models/diffusion/ddpm.py i __init__.py w tym katalogu. Właściciel zgodził się na zmianę `_TimeMLP` i `test_eight_gaussians` (D-232). Pozostałe istniejące testy bez zmian.

Problem. `test_eight_gaussians` przechodzi, choć próbki tworzą ciągły pierścień zamiast ośmiu skupisk. Biblioteka jest poprawna: dokładny predyktor ε daje skupiska, a ten sam MLP w torch taki sam pierścień. Za słaby jest model, a odległość energetyczna tego nie widzi.

COMMIT 1 — testy.
1. `_TimeMLP`: liniowa projekcja punktu na 64, potem trzy warstwy `Dense(64, activation="relu")`. Embedding czasu o szerokości 64 dodawany do wejścia każdej z tych trzech warstw. Wyjście `Dense(2)`. Dane, harmonogram, partia 128, 2000 kroków, Adam 0,003 i EMA 0,99 bez zmian.
2. Kryteria na 2000 próbkach ze średnich wag: co najmniej 75% w odległości do 3σ (0,36) od najbliższego środka i najwyżej 35% o kącie bliższym środkowi przerwy między modami niż środkowi modu.
   Pomiary z F7.12-C, ziarna 42 i 7: 83% i 82% oraz 22% i 25%. Równomierny pierścień: 61% i 50%. Prawdziwe dane: 99% i 2,5%.
3. Odległość energetyczna zostaje z progiem 2×, ale wartość odniesienia to średnia z co najmniej pięciu par prawdziwych zbiorów (jedna para waha się od 0,046 do 0,128). Warunek „średnie wagi nie gorsze niż bieżące” zostaje.
4. Sprawdź trzy ziarna i wpisz ich wyniki w komentarzu przy progach. Jeśli któreś nie spełnia kryteriów, nie luzuj progów, tylko zatrzymaj się i opisz pomiary. Test najwyżej ok. 30 s na CPU, marker `slow`.
5. Szybki test samych kryteriów: równomierny pierścień z szumem 0,12 ich nie spełnia, a nowe prawdziwe dane spełniają.
6. K-945 (xfail): t = −1, t = T i ułamkowe t w partii dają `ValueError` z wartością i zakresem [0, T) w `q_sample`, `p_mean_variance` i `p_sample`, na CPU i `gpu`, dla tablicy i `Tensor`. Całkowite wartości w typie float dalej działają, bo `Tensor([0, 7])` jest zmiennoprzecinkowy.
7. `from lunarlearn.train.models.diffusion import DDPM, DiffusionSchedule, UNetEpsPredictor` działa, a nazwy są w `__all__`.

COMMIT 2 — naprawa K-945 i eksport.
- Kontrola tylko w publicznych metodach `DiffusionSchedule`. Na GPU wymaga odczytu hosta, więc `DDPM.forward` i `DDPM.sample`, które same tworzą poprawne t, mają ją pomijać (np. przez wspólny kod wewnętrzny bez kontroli). Jeden odczyt na wywołanie publicznej metody, także w `p_sample`, które liczy średnią przez `p_mean_variance`.
- `test_reverse_noise` podmienia `p_mean_variance` na instancji i woła `p_sample`. Ma przechodzić bez zmian.
- Próbki i strata przy tym samym ziarnie bitowo bez zmian. Sprawdź `sample` i `DDPM.forward` przez `scripts/compare.py` na CPU i GPU: bez spowolnienia.
- Uzupełnij `Raises` w docstringach trzech metod.
Kontrola czułości: kontrola tylko górnej granicy, tylko dolnej, `<= T` zamiast `< T`, brak kontroli ułamków, brak kontroli w jednej z metod, pominięty embedding czasu w `_TimeMLP` (musi go wykryć nowy test L3, uruchom go osobno na kopii, bo `mutate.py` pomija `slow`).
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
5. EMA (K-897): przez `ModelEMA` z F7.3. Po n krokach średnia jak w `AveragedModel`. Generator leniwy: średnia powstaje po pierwszym forwardzie, a nie jako pusta kopia. W testach treningu podaj `decay` dopasowany do liczby kroków, jak w F7.12 pkt 5. `generate(use_ema=True)` używa średniej, przywraca tryb i nie tworzy grafu. `to_img=True` daje wartości i typ z docstringu.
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

#### F7.13a — kary aktywacji i `truncation` w GAN (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F7.13a (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-127, D-135, D-203, D-234, D-235, K-951–K-954, Z-284, Z-285 oraz sekcje „F7.13N” i „Przegląd F7.13 i F7.13N”.
Zakres testów: tests/nn/gans/. Zakres naprawy: lunarlearn/nn/gans/gan.py i kary w lunarlearn/nn/gans/utils.py. Istniejące testy bez zmian. Bez zmian w `sample_noise`, `core/` i `amp/`.

COMMIT 1 — testy.
1. K-951: warstwa z `activity_regularizer` w D, osobno w G. Wagi D i G po 3 krokach SGD jak w pętli torch, która dodaje karę do straty, dla `d_steps` 1 i 3.
   Kara D liczy się z obu forwardów kroku D (dane prawdziwe i próbki). Krok G dodaje tylko karę G: kara D z tego kroku nie zmienia wag G ani D.
2. Po każdym `step` listy kar G i D są puste. Kara z forwardu wykonanego przed `step` nie wchodzi do straty. Lista jest pusta także po wyjątku w środku kroku.
3. `d_loss` i `g_loss` to same straty GAN bez kar, tak jak `Trainer` raportuje stratę przed regularyzacją. Marker `gpu`: wagi z karą po kroku z AMP jak bez AMP (w tolerancji), czyli kara jest dodana przed `scale_loss`.
4. K-952: `generate(truncation=0.5)` daje te same próbki co G w `eval()` na szumie `truncated_normal` z tym samym ziarnem i `truncation`. Przy `truncation=1.0` i domyślnym rozkładzie próbki są bitowo jak dotąd.
   `generate(distribution="uniform")` używa rozkładu jednostajnego, a nieznana nazwa daje `ValueError` i przywraca tryb G.
5. K-953: D w `train` z warstwą, która ma `activity_regularizer`. Forward D, potem `r1_penalty` albo `standard_penalty` w `no_grad()`, a na końcu `pop_activity_penalties()` i `backward`: jedna kara, wartość straty i gradienty wag takie same jak w przebiegu bez pomiaru.
6. K-954: `GAN.step` w `no_grad()` daje `RuntimeError` przed pierwszym forwardem, więc wagi, bufory, tryby i `G_ema` są bez zmian. `standard_penalty` i `gradient_penalty(mode="standard")` z `fake=None` w `no_grad()` dają `ValueError` z nazwą argumentu.
   Przy włączonych gradientach dalej `NotImplementedError`, także bez `fake`.

COMMIT 2 — naprawa.
- `GAN.step`: na początku każdej aktualizacji D i aktualizacji G odrzuć zaległe kary obu sieci, po forwardzie dodaj do straty kary uczonej sieci przez `pop_activity_penalties()`, a drugiej odrzuć. Wzór: `Trainer` (D-135). Stratę do zwrócenia zapamiętaj przed dodaniem kar. Bez odczytu hosta w pętli `d_steps` (K-256).
- `generate`: nowy argument `distribution="normal"` na końcu podpisu, żeby nie zmienić argumentów pozycyjnych. Dla "normal" i `truncation` < 1 użyj "truncated_normal". Zmiana próbek przy tym samym ziarnie dla `truncation` < 1 jest zaakceptowana (D-234).
- Docstringi `step` i `generate`: kary aktywacji, nowy argument i to, że `truncation` nie działa dla "uniform".
- `_input_gradient`: forward i `backward` w `_activity_penalties_paused()` z `nn/layers/base_layer.py` (K-953, sprawdzone na kopii). Import z modułu definiującego nie może utworzyć cyklu.
- Docstringi kar: wynik jest stałą, więc dodany do straty nie zmienia gradientów D. Nie da się tego wykryć w funkcji kary.
- Docstring `GAN`: przykład zapisu i odczytu G, D, obu optymalizatorów, `G_ema` i skalera AMP, jak w `ModelEMA`. Kolejność jak w `test_resume`: leniwe sieci potrzebują jednego forwardu przed stanem optymalizatorów, a `G_ema` trzeba wczytać ręcznie. Bez `GAN.state_dict()` i innego nowego API (D-235).
Kontrola czułości: brak odrzucenia kar D w kroku G, kara tylko z jednego forwardu D, kara dodana po `scale_loss`, strata zwracana razem z karą, brak czyszczenia przed krokiem, `truncation` dalej pomijane, pomiar kary bez wstrzymania kar aktywacji, brak kontroli `no_grad()` w `step` i brak kontroli `fake`.
```

#### F7.13b — kary aktywacji w AMP i koszt przechodzenia modułów (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F7.13b (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-127, D-136, D-147, D-236, K-955, Z-286 i sekcję „F7.13a”.
Zakres testów: tests/nn/regularizers/ i testy `Module` w tests/nn/. Zakres naprawy: lunarlearn/nn/regularizers/ (kary aktywacji), a w optymalizacji także lunarlearn/nn/module.py. Istniejące testy bez zmian. Bez zmian w `core/`, `amp/`, `Trainer` i `nn/gans/`.

COMMIT 1 — testy (marker `gpu`, AMP).
1. K-955: `Activity` (l1 i l2), `Noise` (oba tryby), `FisherLogit` (mean i sum) i `ActivationHook` z funkcją z docstringu przy skali S = 65536. Gradienty wag po podzieleniu przez S są skończone i zgodne w tolerancji z przebiegiem bez AMP.
   Dane i sieć dobierz tak, żeby bez kary gradienty przy tej skali były skończone. Szum w `Noise` musi być ten sam w obu przebiegach.
2. Kara nie przepełnia się dla wyjścia float16 o wartościach powyżej 256 (A² > 65504). To dziś działa i ma działać dalej, więc bez xfail.
3. `Noise(mode="consistency")`: drugi forward warstwy liczy w tej samej precyzji co pierwszy (float16 pod `autocast`). Też bez xfail.
4. Kolejność i ścieżki `named_modules()`: współdzielony moduł raz, zagnieżdżone listy i krotki, cykl w liście, moduł dodany po pierwszym wywołaniu. Dopisz tylko przypadki, których obecne testy nie obejmują.

COMMIT 2 — naprawa K-955.
- Mnożenie przez `lam` w precyzji głównej. Samo wyłączenie `autocast`, jak przy `loss` w `BaseRegularizer`, nie wystarczy: wyjście zostałoby w float16, więc A² i średnia mogłyby się przepełnić. Najpierw rzutuj wyjście na precyzję główną.
- W `Noise` drugi forward zostaje w `autocast`, a w precyzji głównej liczony jest dopiero wzór kary.
- `ActivationHook`: funkcja użytkownika też dostaje wyjście w precyzji głównej. Opisz to w docstringu.
- Bez zmiany wzorów, publicznego API i wyników bez AMP (bitowo).

COMMIT 3 — `F7.13b: speed up …`, tylko jeśli pomiar to uzasadni (AGENTS.md §6.1a).
- `Module.named_modules()`: `pop_activity_penalties()` przechodzi całe drzewo, 1,1 ms dla obu sieci DCGAN i ok. 6–7% małego kroku `GAN.step` na CPU. Zachowaj kolejność, ścieżki i kontrolę powtórzeń. Bez pamięci podręcznej drzewa: warstwy powstają leniwie, a moduły można podmienić.
- `compare.py`: samo `named_modules()` na DCGAN i małym GPT, krok `GAN.step` z F7.13a i partia `Trainer` z małym MLP. Próg 20% dotyczy samego przejścia, a pełne kroki nie mogą zwolnić o ponad 3%. Bez zysku cofnij zmianę i zapisz to jednym zdaniem.
Kontrola czułości: `lam` dalej w float16 (każda klasa osobno), wzór liczony w float16 po wyłączeniu `autocast`, drugi forward `Noise` w precyzji głównej, a po optymalizacji: brak kontroli powtórzeń, zła ścieżka i pominięta zagnieżdżona lista.
```

#### F7.13c — szybsze `named_parameters()` (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F7.13c (typ T+N, małe, sama optymalizacja). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-147, D-237, Z-287 i sekcję „F7.13b”.
Zakres testów: testy `Module` w tests/nn/. Zakres zmian: lunarlearn/nn/module.py. Istniejące testy bez zmian. Bez zmian w `core/`, `amp/`, `Trainer`, optymalizatorach, `nn/normalization/` i `train/finetuning/`.
Punkt wyjścia (i5-4460, `d610502`, float32): `parameters()` trwa 0,91 ms dla obu sieci DCGAN, 1,40 ms dla GPT-2 z 4 blokami i 0,12 ms dla MLP z 3 warstw. `Trainer` przechodzi drzewo 3 razy na partię (`zero_grad`, skaler, optymalizator).

COMMIT 1 — testy, które przechodzą na obecnym kodzie (bez xfail). Dopisz tylko przypadki, których obecne testy nie obejmują.
1. Kolejność i nazwy `named_parameters()`: zagnieżdżone listy i krotki, cykl w liście, dziecko trzymające listę, w której samo leży, `prefix`, parametr i moduł dodane po pierwszym wywołaniu.
2. Współdzielony parametr raz, pod pierwszą ścieżką. Współdzielony moduł raz.
3. Moduł z `trainable=False` pomija siebie i swoje dzieci w `parameters()`, ale nie w `count_parameters()`. Moduł osiągalny też przez inną, trenowaną warstwę dalej wchodzi do wyniku.
4. Dodatkowe wagi normalizacji parametru (`WeightNorm`: nazwa z `.norm`) i właściwa warstwa w `with_layer=True`.

COMMIT 2 — `F7.13c: speed up named_parameters()`, tylko jeśli pomiar to uzasadni (AGENTS.md §6.1a).
- Przyspiesz `_named_parameter_members()`, z którego korzystają `named_parameters()`, `parameters()`, `count_parameters()`, `summary()`, `ModelEMA` i optymalizatory. Wzór: `_collect_modules()` i `_collect_members()` z F7.13b, czyli jedna lista zamiast generatorów i pomijanie zwykłych atrybutów jednym `isinstance`.
- Funkcje modułu, nie zagnieżdżone: wzajemne odwołania trzymałyby model w pamięci do przebiegu GC. Sprawdź to przy wyłączonym GC.
- Jeśli da się to zrobić czytelnie, użyj jednego przejścia dla modułów i parametrów zamiast dwóch podobnych par funkcji. Uważaj na różnicę: `named_modules()` nie patrzy na `trainable`.
- Zachowaj kolejność, nazwy, kontrolę powtórzeń i wywołanie `member.named_parameters(prefix=...)` na każdym parametrze, bo dokłada wagi normalizacji.
- Bez pamięci podręcznej drzewa i bez zmiany publicznego API. Mniejszej liczby przejść na partię nie rób tutaj: to zmiana w `Trainer` i `amp/`, więc najwyżej propozycja Z.
- Sonda poza repo: wynik jak ze starego kodu na losowych grafach z cyklami, współdzieleniem, `trainable=False` i `WeightNorm`.
- `compare.py`: samo `parameters()` i `named_modules()` na DCGAN i małym GPT, krok `GAN.step` i partia `Trainer` z małym MLP, jak w F7.13b, dwa przebiegi na CPU i GPU. Próg 20% dotyczy samego `parameters()`. Pełne kroki i `named_modules()` nie mogą zwolnić o ponad 3%. Bez zysku cofnij zmianę i zapisz to jednym zdaniem.
Kontrola czułości: brak kontroli powtórzeń parametru i modułu, zła ścieżka, pominięta zagnieżdżona lista i krotka, brak kontroli cyklu, pominięte `trainable`, `trainable` sprawdzane także w `count_parameters()`, pominięte wagi normalizacji, zła warstwa w `with_layer`.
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

#### F7.14a — `YOLOLoss` w AMP, skrajne ramki i dane z `DataLoader` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.14a (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203 (pkt 7), D-236, D-239, D-240, K-961–K-965, Z-288 i „Przegląd F7.14”. Wymaga F7.14.
Zakres testów: tests/nn/loss/test_yolo_loss.py, tests/train/models/test_detection_utils.py. Zakres naprawy: `YOLOLoss` w lunarlearn/nn/loss/loss.py oraz `_decode_logits`, `yolo_decode`, `build_targets_per_scale` i `nms_xyxy` w lunarlearn/train/models/detection/utils.py.
Istniejące testy bez zmian. Bez zmian w `core/`, `amp/` i `Trainer`. Pomocniki Faster R-CNN zostają dla F7.15, a `examples/train_yolo.py` dla F7.17.

COMMIT 1 — testy (xfail z numerem K).
1. K-961 (`gpu`): w `autocast` cztery składniki straty mają typ float32, a wartości i gradient względem map float16 są takie jak dla tych samych logitów w float32 bez `autocast` (tolerancja uzasadniona zapisem gradientu w float16, w sondzie ok. 3e-4).
   Obraz 416×416, trzy skale, małe i duże ramki. Skale 1024 i 65536 przez `amp.scale_loss`: gradient skończony. Strata ponad 65504 nie jest `inf`.
2. K-962: logit rozmiaru 90 w float32 i 720 w float64, w komórce z obiektem i bez obiektu, na CPU i GPU: strata i gradient skończone. Poniżej ograniczenia ramki z `yolo_decode` bez zmian.
3. K-964: strata wobec własnego wzoru w torch na ramkach nieprzyciętych, dla predykcji wychodzących poza każdy brzeg. Przypadek z przeglądu (cel 4×4 w obrazie 8×8, kotwica 4×4, logarytm rozmiaru 2) ma niezerowy gradient, który zmniejsza ramkę. Ramki w całości w obrazie dają tę samą stratę co dotąd.
   `yolo_decode` nadal przycina do obrazu. `check_grad` dla ramki częściowo poza obrazem.
4. K-963: `DataLoader` z domyślnym łączeniem i próbkami o różnej liczbie ramek (także 0) oraz o równej liczbie (wtedy jeden `Tensor`). `build_targets_per_scale` daje te same cele co dla tablic, na CPU i GPU.
   Krótka pętla z `collate_fn` z docstringu wykonuje krok i zmniejsza stratę.
5. K-965: NaN w `scores` → `ValueError` na CPU i GPU. `inf` jest dalej dozwolone.

COMMIT 2 — naprawa.
- K-961: rzutowanie map do precyzji głównej i liczenie z wyłączonym `autocast`, jak dla kar aktywacji (D-236, `BaseRegularizer`). Rzutowanie musi zostać w grafie.
- K-962: górne ograniczenie logarytmu rozmiaru do log(1000/16), jak w dekodowaniu ramek torchvision, we wspólnym `_decode_logits`. Komentarz: powyżej ograniczenia gradient rozmiaru jest zerem, ale skończonym.
- K-964: strata używa ramek nieprzyciętych, a przycinanie zostaje tylko w `yolo_decode`. Cele dalej są przycięte do obrazu. Dla obiektu zapisanego z ramką wychodzącą poza obraz IoU nie osiągnie więc 1. Napisz to w docstringu i podaj, że adnotacje powinny leżeć w obrazie.
- K-963: `build_targets_per_scale` przyjmuje listę tablic, listę `Tensor` albo jeden `Tensor` (B, N, 5). Docstring `YOLOLoss`: strata zwraca krotkę, więc nie działa z `Trainer`, potrzebna jest własna pętla. Pokaż krótki przykład z `collate_fn`.
- K-965: `ValueError` w `nms_xyxy` i wpis w `Raises`.
Po naprawie uruchom test L3 `test_overfit_shapes` na ziarnach danych 17, 18 i 19 i podaj średnie IoU w STATUS.md. Progu nie zmieniaj: jeśli ziarno 17 spadnie poniżej 0,7, zatrzymaj się i opisz pomiary.
Pomiar `compare.py` tylko dla kontroli: `nms_xyxy` i `build_targets_per_scale` nie mogą zwolnić o ponad 3%.
Kontrola czułości: brak rzutowania, brak wyłączenia `autocast`, rzutowanie poza grafem, brak ograniczenia logarytmu, ograniczenie tylko szerokości, strata z ramek przyciętych, `yolo_decode` bez przycinania, `Tensor` (B, N, 5) potraktowany jako jeden obraz, brak kontroli NaN w `scores`.
```

#### F7.15 — Faster R-CNN (T)

**Agent · effort:** Codex · high

```text
Zadanie F7.15 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-015, D-203 (pkt 7), D-204, K-892 i K-893. Wymaga F7.14a.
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

#### F7.15a — Faster R-CNN: położenie próbek, puste ramki i przycinanie (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.15a (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-203 (pkt 7), D-204, D-241, D-242, K-970–K-974, Z-289 i „Przegląd F7.15 i F7.15N”. Wymaga F7.15N-C.
Zakres testów: tests/train/models/test_faster_rcnn.py. Zakres naprawy: lunarlearn/train/models/detection/faster_rcnn.py oraz `_clip_boxes_to_image`, `_filter_small_boxes` i `_rcnn_inference` w utils.py.
Bez zmian w `core/`, `amp/`, `Trainer`, kodzie YOLO i `nms_xyxy`. `_match_proposals_targets` i `_rcnn_loss` zostają niezweryfikowane do F8.

D-242 zmienia dwie konwencje, więc wolno zmienić oczekiwane wartości tylko w tych istniejących testach (sonda F7.15N-C pokazała, że tylko one padają po naprawie):
- K-970: `test_roi_linear`, `test_roi_grid_sample`, `test_roi_bins`, `test_roi_gpu`, `test_roi_blocks` (pomocnik `roi_reference`). `test_roi_gradient` i `test_known_rectangle` przechodzą bez zmian.
- K-974: `test_clip`, `test_class_selection`, `test_rpn_clips_to_each_image`, `test_final_boxes_clip_to_each_image`.
Nowe wartości wyprowadź ręcznie z definicji, nie z wyniku kodu. Jeśli po naprawie padnie inny test, zatrzymaj się i opisz przyczynę.

COMMIT 1 — testy (xfail z numerem K, także na zmienionych testach).
1. K-970: środek komórki i leży w pikselach w (i + 0,5)·krok, tak samo dla kotwic i `RoIAlign`. Test łączący oba miejsca: mapa cech równa współrzędnym środków komórek (z `_generate_anchors`), pula z ramki wewnątrz mapy daje dokładnie położenia środków kubełków w pikselach, osobno x i y, dla skali 1, 1/8 i 1/16.
   Ramka dokładnie na kwadracie 3×3 komórki daje w puli 3×3 same jedynki. Brzeg: próbki poza środkami skrajnych komórek powielają skrajną wartość, jak dotąd.
2. K-971: kotwice częściowo i całkowicie poza obrazem, partia z obrazami różnej wielkości, domyślne `min_box_size=0`: żadna propozycja ani wykrycie nie ma zerowego boku, na CPU i GPU. Zerowa szerokość i zerowa wysokość osobno. Puste ramki nie zajmują miejsc w `pre_nms_topk`, `post_nms_topk` i `max_detections`.
   Ramka z propozycji o dodatnim polu, którą dopiero delty głowicy przesuwają poza obraz, też znika. Obraz, w którym odpadają wszystkie, daje pusty wynik w zwykłym formacie.
3. K-972 (`gpu`): w `autocast` z `set_mixed_precision(True)` pula z cech float16 równa się puli z tych samych cech zapisanych w float32, z tolerancją wynikającą z zapisu wag i wyniku w float16. Mapa 64×64, krok 16, ramki do 1024 px. Typ wyniku i gradientu bez zmian. Sonda: dziś błąd do 0,09 przy średniej wartości 0,3.
4. K-974: ramka większa od obrazu daje [0, 0, W, H], a obiekt przy prawym i dolnym brzegu odzyskuje dokładną ramkę (przypadek [72, 40, 96, 64] w obrazie 64×96 z przeglądu, detektor `rectangle_detector`). Ta sama ramka przycięta przez `yolo_decode` ma te same współrzędne.

COMMIT 2 — naprawa.
- K-970: w `RoIAlign._sample` położenie w komórkach to ramka·`spatial_scale` − 0,5 (`aligned=True` w torchvision). Komentarz z wyprowadzeniem: środek komórki i to (i + 0,5)·krok. Zmień też opis „integer pixel centers” w docstringu. Kotwice bez zmian.
- K-971: warunek dodatniej szerokości i wysokości niezależnie od `min_box_size`, w jednym miejscu dla RPN i etapu końcowego. Na końcu po przycięciu, a przed NMS. Komentarz: puste ramki mają IoU = 0, więc NMS ich nie usunie.
- K-972: ramki i położenia w precyzji głównej, a na typ cech rzutowane dopiero ułamkowe wagi. Pilnuj, żeby wynik nie zmienił typu.
- K-974: przycinanie do W i H.
- K-973: docstringi `FasterRCNN`, `RegionProposalNetwork` i `RoIAlign` mówią wprost, że trening całego modelu nie jest jeszcze zaimplementowany i że gradient nie przechodzi przez wybór propozycji i wykryć ani do współrzędnych ramek. `FasterRCNN` podaje stałe progi (wynik 0,05, NMS 0,5, najwyżej 100 wykryć) i układ współrzędnych: ramki xyxy w pikselach od 0 do W i H.
  Docstring opisuje klasę dla użytkownika, więc bez numerów faz i zadań.
Pomiar `compare.py` tylko dla kontroli: `RoIAlign` z 300 ramkami i cały model nie mogą zwolnić o ponad 3% na CPU ani GTX 1060. Mniej pustych propozycji zmienia liczbę ramek w całym modelu, więc mierz go na wejściu, które daje tę samą liczbę przed i po.
Kontrola czułości: brak −0,5, −0,5 przed skalowaniem, −0,5 tylko w jednej osi, brak filtra w RPN, brak filtra na końcu, filtr tylko szerokości, filtr po limicie propozycji, położenia w typie cech, wynik w innym typie niż cechy, przycinanie do W−1 tylko w jednej osi.
W STATUS.md zamknij K-970–K-974 i popraw w sekcji F7.15 zdanie o konwencji całkowitych środków (odsyłacz do D-242).
```

#### F7.16 — finetuning: LoRA, BitFit, adaptery, prompty (T)

**Agent · effort:** Codex · high

```text
Zadanie F7.16 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-081, D-126, D-203 (pkt 4 i 5), D-204, D-213, K-898–K-900, K-923, K-925, K-938 i Z-184. Wymaga F7.10b.
Zakres: lunarlearn/train/finetuning/ → tests/train/finetuning/. `Head` i `add_head` (puste) usuwa F7.16N, więc ich nie testuj.

1. Wspólne dla `apply_lora`, `apply_bitfit`, `add_adapter` i `add_prompt`:
   - model leniwy przed pierwszym forwardem → `RuntimeError` z radą, żeby wykonać jeden forward (K-899). Dziś nic nie jest zamrożone i wszystkie parametry się uczą. Po jednym forwardzie metoda działa na każdym modelu z listy niżej, bo od F7.10b GPT-2 i BERT nie mają warstw, które na zawsze zostają leniwe (K-938);
   - zamrażanie przez `frozen` (D-126), a nie `requires_grad=False`. Po 5 krokach Adama z `weight_decay` przez `Trainer` zamrożone wagi są bitowo te same, a uczą się tylko te z listy metody. Zmień zapisane kopie wag, a nie widoki tej samej pamięci;
   - wynik modelu w `eval()` tuż po zastosowaniu metody bitowo jak przed nią (LoRA, BitFit, adapter);
   - `named_parameters`, `parameters(with_layer=True)`, `state_dict` i odczyt do nowego modelu po tej samej metodzie: ten sam wynik. Drugie zastosowanie metody na tym samym modelu → ValueError;
   - `target_modules` bez trafień → ValueError z listą nazw. Modele: MLP, mały GPT-2, BERT i ViT.
2. LoRA (Hu i in. 2021): W + (α/r)·B·A, B = 0 i A losowe na starcie, wobec tego samego w torch: wynik, gradienty A i B, 5 kroków SGD. Oba układy wag `Dense` i wspólna waga embeddingu.
   K-900: dropout LoRA działa na wejście gałęzi, tylko w treningu. Dziś działa też w `eval()` (błąd po odczycie 0,44 zamiast 0). Rank ≤ 0 albo większy niż mniejszy wymiar → ValueError. Scalenie wag, jeśli API je ma.
   K-923: dla niezerowego B `forward(x)` jest równy `x @ to_compute()` w układzie attention (x·W) i odpowiednio w układzie `Dense`. Sprawdź też `MultiHeadAttention` z GQA (`Wk` i `Wv` niekwadratowe, dziś ValueError), z biasem i bez. Przy B = 0 i kwadratowych wagach błędu nie widać.
3. BitFit: uczą się tylko biasy: `b` (także w normach) oraz `bq`, `bk`, `bv` i `bo` w attention (K-925, dziś zamrożone), a także biasy warstw rekurencyjnych. Model bez biasów → ValueError.
4. Adapter (Houlsby i in. 2019, K-898): wokół attention zwracającej krotkę i `FeedForward`, projekcja w górę zerowa na starcie, argumenty (maska, cache) przechodzą do warstwy.
5. Prompt (K-898): m uczonych wektorów przed embeddingami każdego wiersza partii, wynik (N, m + T, V) albo z odciętym prefiksem według docstringu, maska paddingu i maska przyczynowa z prefiksem, pozycje. Ustal zachowanie z docstringu i publikacji (Lester i in. 2021) i zapisz je w STATUS.md.
6. Trening L3 (`slow`): mały model wytrenowany na zadaniu A, potem LoRA na zadaniu B: dokładność na B ≥ 0,95 poziomu pełnego finetuningu przy ≤ 15% uczonych parametrów, a wagi bazowe bez zmian.
Kontrola czułości: B losowe na starcie, brak α/r, dropout w `eval()`, zamrożenie przez `requires_grad`, pominięte zamrożenie norm, LoRA na leniwym modelu po cichu, prefiks w jednym wierszu partii, adapter bez skrótu, transponowane B·A w attention, BitFit bez `bk`.
```

#### F7.16N — naprawa finetuningu i pomiar D-126 (N)

**Agent · effort:** Codex · high

```text
Zadanie F7.16N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F7” w §6.
Napraw: K-898–K-900, K-923, K-925 i K-975–K-981 (xfaile F7.16). Kontrakt: D-203, D-204, D-213, D-243, D-244, prompt F7.16 i sekcja „F7.16” w docs/STATUS.md.
Zakres zmian: lunarlearn/train/finetuning/ oraz, tylko dla K-980, `forward` w lunarlearn/nn/layers/dense.py (D-244).
- Jeden pomocnik sprawdza, że model ma już wagi, i zamraża przez `Module.freeze()`. Wymiana warstw przez istniejące `get_submodule` i `setattr`.
- K-900: warstwa zna tryb (`training`), a `ops.dropout` dostaje go jawnie. `named_parameters` i `parameters` mają podpis jak w `Module`. Układ mnożenia według układu wagi warstwy (`transpose_weight`).
- K-923: dla wagi W o kształcie (wejście, wyjście) w attention poprawka to `(x @ B) @ A`, z B (wejście, r) i A (r, wyjście), zgodnie z `to_compute`. Losowe jest A, a B zerowe.
- K-980 (D-244): `Dense.forward` rozpoznaje wagę LoRA tak jak `MultiHeadAttention.forward` (import wewnątrz funkcji, bo `train.finetuning` zależy od `nn`) i tylko przy aktywnym dropoucie LoRA (`training` i `keep_prob < 1`) przekazuje jej wejście.
  Wynik to iloczyn z wagą bazową plus gałąź BA na wejściu po dropoucie, w obu układach `transpose_weight`. Potem bias, aktywacja i dropout warstwy jak dotąd. Bez aktywnego dropoutu LoRA i dla zwykłego `Parameter` zostaje obecna ścieżka z `to_compute()`, z wynikiem bitowo jak przed zmianą. API i stan `Dense` bez zmian.
  `weight_norm` normalizuje sumę W + (α/r)·BA, więc gałęzi nie da się wtedy policzyć osobno: LoRA z `keep_prob < 1` na takiej warstwie daje `ValueError`, a nie ciche pominięcie dropoutu. Zmierz `Dense` bez LoRA przez `compare.py` (CPU i GTX 1060): nie może zwolnić o ponad 3%.
- K-925: BitFit rozpoznaje biasy po tych samych nazwach co `BaseRegularizer`. Jeśli wspólna lista wymaga zmiany w `nn/regularizers/base_regularizer.py`, zrób ją bez zmiany działania kar.
- K-898: adapter rozpakowuje krotkę attention i zwraca ją w tym samym kształcie, `up` ma wagi i bias równe zero. `add_prompt` iteruje po `named_parameters()` jako parach, a prefiks jest powielany na partię.
- Usuń `Head` i `add_head` razem z `head.py` i eksportem (D-204). To puste klasy bez działania, więc nikt nie mógł ich używać.
- Parametry nie mogą losować inaczej na CPU i GPU niż reszta biblioteki: użyj inicjalizatorów z `nn/initializations`.
Pomiar D-126 (Z-184), bez zmiany kodu: krok treningu z zamrożonym trzonem i LoRA dla małego GPT-2 i ResNet-18 (głowica uczona) na CPU i GTX 1060. `scripts/benchmark.py --profile` obsługuje tylko M2 i M3, więc użyj własnego skryptu poza repo, z synchronizacją GPU przed każdym odczytem czasu. Podaj udział backwardu przypadający na zamrożone wagi: czas kroku dziś wobec kroku na kopii,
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

#### F7.16a — finetuning: LoRA na `W`, `generate` z promptem i docstringi (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.16a (typ T+N, małe). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-126, D-203 (pkt 4–6), D-243–D-245, D-247, K-982, K-983, Z-292, Z-293 i „Przegląd F7.16 i F7.16N”. Wymaga F7.16N-C.
Zakres testów: tests/train/finetuning/. Zakres naprawy: lunarlearn/train/finetuning/. Bez zmian w `nn/`, `core/`, `amp/`, `Trainer`, `FreezeManager` i modelach zoo.
Nie zmieniaj inicjalizacji czynników LoRA ani wyników przy tym samym ziarnie (D-247 pkt 3).

COMMIT 1 — testy (xfail z numerem K). Możesz przy tym usunąć nieaktualne komentarze o K w `test_finetuning.py:81` i `:144` oraz `test_lora.py:175`.
1. K-982: `apply_lora(..., target_attributes=["W"])` na GPT-2, LLaMA (GQA), BERT, ViT i ResNet-18 (małe rozmiary jak w „Przeglądzie F7.16 i F7.16N”, ResNet na 32×32) po jednym forwardzie.
   Wyrocznia: przed nałożeniem wypisz z `named_parameters()` parametry o nazwie kończącej się na `W` z dokładnie dwiema osiami, bez powtórzeń tego samego obiektu. Czynniki A i B powstają dokładnie dla nich (wspólna waga embeddingu i głowicy ma jedną parę). Wektory w normach i tensory splotów zostają zwykłymi zamrożonymi parametrami.
   W `eval()` wynik bitowo jak przed nałożeniem, a po jednym kroku Adama zmieniają się tylko A i B. Nazwy bez żadnej macierzy 2D (np. tylko normy) → ValueError z listą nazw. `LoRAParameter` zbudowany wprost na wektorze nadal daje ValueError.
2. K-983: `model = add_prompt(GPT2 albo LLaMA, 2, d)` ma `generate` z podpisem jak w `_DecoderLM.generate`. Wynik zachłanny (N, T + nowe), bez miejsc promptu, z `use_cache=True` i `False` równy pętli: argmax ostatniego logitu z `model(tokens)` (forward wrappera, sprawdzony w `test_positions_and_masks`), dopisanie tokenu, powtórzenie.
   Zmiana P zmienia wynik (ten sam test z innym P). T + n_tokens + max_new_tokens > max_len → ValueError. `model.model.generate(...)` i `model.model(ids)` bez wrappera → RuntimeError z radą, żeby użyć modelu zwróconego przez `add_prompt`. BERT po `add_prompt` działa jak dotąd.
3. Docstringi (D-247 pkt 2 i 3) nie mają testów.

COMMIT 2 — naprawa.
- K-982: `apply_lora` pomija dopasowane po nazwie parametry, które nie są macierzą 2D, a ValueError zgłasza tylko wtedy, gdy nie trafi żadna macierz. Bez dopasowania po ścieżkach modułów.
- K-983: `_PromptedModel.generate` używa `_check_ids` i `_generate` z `train/models/nlp/_generation.py` z własnym krokiem. Wywołanie bez cache dostaje miejsca na prompt jak `forward`, wywołanie z cache przechodzi bez zmian, a wynik nie zawiera miejsc promptu. Limit `max_len` obejmuje n_tokens.
  Wrapper oznacza każde swoje wywołanie, także z cache, a `_MaskedPrompt` wywołany poza wrapperem zgłasza RuntimeError zamiast cicho pomijać prompt. Jeśli `_generate` wymaga do tego zmiany poza `train/finetuning/`, zatrzymaj się i opisz warianty.
- Docstringi (Z-292, Z-293, D-247): `apply_lora`, `apply_bitfit`, `add_adapter` i `add_prompt` mówią, że głowica zadania zostaje zamrożona, choć BitFit, Houlsby i VPT ją uczą, i jak ją odmrozić (`model.<głowica>.unfreeze()`). Adapter mówi, że Houlsby uczy też LayerNorm, a tu wariant jest równoległy (D-243).
  `add_prompt` mówi, że w BERT pozycja 0 (głowica NSP, pooling CLS) to pierwszy wektor promptu, jak w PEFT, a w ViT prompt stoi za tokenami specjalnymi. `apply_lora` i metody zamrażające mówią, że `FreezeManager` z `freeze_until` albo `unfreeze_at` na module po metodzie odmraża także wagi bazowe.
  `LoRAParameter` opisuje role czynników: w układzie (wyjście, wejście) losowy A działa na wejście, a zerowy B daje wyjście jak u Hu i in.; w układzie (wejście, wyjście), czyli w attention i `Dense(transpose_weight=True)`, zerowy B działa na wejście, a losowy A daje wyjście. Wynik na starcie i rząd poprawki są te same.
Kontrola czułości: brak pominięcia wektorów i splotów, pominięta jedna z macierzy 2D, osobna para dla wspólnej wagi, prompt pominięty w pierwszym kroku `generate`, prompt wstawiany drugi raz w kroku z cache, limit `max_len` bez n_tokens, miejsca promptu w wyniku `generate`, ciche wywołanie `_MaskedPrompt` poza wrapperem.
```

#### F7.17 — CLIP, DINO, ConvLSTM i skrypty `examples/` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F7.17 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F7” w §6 oraz w docs/STATUS.md D-011, D-203, D-219, D-220, K-026, K-904, K-905, K-931 i Z-265. Wymaga F7.8.
Zakres testów: tests/train/models/test_hybrid.py, test_dino.py, tests/examples (jeśli jest). Zakres naprawy: lunarlearn/train/models/hybrid/, lunarlearn/train/models/vision/dino.py, examples/train_clip.py, train_dino.py, train_yolo.py.

COMMIT 1 — testy.
1. CLIP (Radford i in. 2021): wspólny zestaw z F7.5, embeddingi o normie 1, logity obu kierunków transponowane względem siebie, uczona skala w postaci logarytmu z ograniczeniem do 100. `CLIPLoss` (K-904) wobec torch: średnia dwóch `cross_entropy`, wartość i gradient. Partia 1 i trening na 8 parach: dopasowanie 100%.
2. DINO (Caron i in. 2021, K-905): `img_size` i `patch_size` w konstruktorze, wynik backbone jako tensor, nauczyciel na starcie równy uczniowi i zamrożony (`frozen`), także głowica. Model leniwy: nauczyciel powstaje po pierwszym forwardzie, a `update_teacher` przed nim daje `RuntimeError` (D-203 pkt 4).
   `update_teacher`: m·θ_t + (1 − m)·θ_s dla trzonu i głowicy, wobec `ModelEMA`. Osobne temperatury ucznia (0,1) i nauczyciela (0,04), centrowanie z własnym momentem, gradient tylko do ucznia. Strata na dwóch widokach i multi-crop wobec własnego wzoru w torch.
   Głowica: MLP, normalizacja l2, potem ostatnia warstwa z `weight_norm`, jak w publikacji. Dziś jest `LayerNorm` i normalizacja po ostatniej warstwie.
3. `ConvLSTMClassifier`: wspólny zestaw, `return_sequences=True` zwraca logity każdego kroku (N, T, K) (dziś mimo tego argumentu tylko ostatni krok), lista jąder o złej długości → ValueError. Krótki trening na `make_bouncing_shapes` albo prostszych sekwencjach (`slow`).
4. K-026: każdy skrypt `examples/train_*.py` działa z `--epochs 1` na małych danych syntetycznych bez sieci, w teście `slow` przez podproces.
5. K-931 (Z-265): sprawdź enkoder obrazu używany przez `examples/train_clip.py` na dwóch różnych obrazach. W `eval()` wynik ma kształt (2, D), a każdy wiersz odpowiada wynikowi dla tego obrazu podanego osobno. Przy dwóch obrazach rozpakowanie tensora jako pary po cichu gubi drugi wiersz.

COMMIT 2 — naprawa. `CLIPLoss`: konstruktor `BaseLoss` nie ma `trainable`, jak K-231. Skrypty przepisz na publiczne API (`Trainer` albo krótka pętla), styl `examples/01_mlp_mnist.py`, z argumentami `--device`, `--epochs` i danymi z `data/synthetic`.
W `examples/train_clip.py` użyj bezpośrednio tensora cech z `VIT_B16(use_output_head=False)`, bez rozpakowywania go jako pary (K-931, D-219).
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

Kolejność (polecenie właściciela): zacznij od pomiaru czasu zestawu CPU, opisanego niżej, na wolnym komputerze. Przed nim wolno tylko odczytać stan poda przez MCP i uruchomić `remote_gpu.py check`.
Nie uruchamiaj wcześniej `run`, `start`, `setup` ani sond. Po pomiarze i ewentualnych powtórkach napisz właścicielowi krótko, że pomiar CPU się skończył i może korzystać z komputera.
Potem przejdź do przebiegów na podzie i reszty zadania. Pełnej kontroli nie powtarzaj: `check.py full` z F7.17 przeszedł na tym samym kodzie (`a990acd`, potwierdź to w STATUS.md).

Dodatkowo:
- sprawdź kryterium fazy F7 (§4) i D-203: każda publiczna klasa i funkcja z `lunarlearn.train.models`, `lunarlearn.train.finetuning` i `lunarlearn.nn.gans` uruchomiona na CPU i GPU własnym skryptem poza repo, wynik jako tabela (konstrukcja, forward, gradienty, krok, zapis i odczyt, liczba parametrów). Protokół sondy opisuje „Punkt kontrolny F6” w STATUS.md;
- sprawdź, czy K-026, K-035, K-233, K-255, K-256, K-269, K-304, K-417, K-470, K-490–K-494, K-502–K-504, K-525, K-527, K-528, K-546, K-648, K-694–K-696, K-887–K-910 i nowe K z F7 (K-911 i dalsze, w tym K-938 i K-939) są zamknięte albo mają zadanie w F8, a D-103, D-106, D-107, D-152, część F7 z D-176, D-203 i D-204 wdrożone i opisane;
- na podzie: pełne `pytest -m gpu`, M2 i M3 oraz modele L3 (ResNet-18, mały GPT-2, U-Net, DDPM 2D, GAN, LoRA) na innym ziarnie niż w testach. Najpierw `setup`, jeśli brakuje pakietu z extra `dev` (Z-276).
  Zestaw GPU można podzielić na rozłączne katalogi i uruchomić obok siebie (w F7.10 cztery części w ok. 5 min). Pomiary czasu rób na wolnej karcie. ResNet-18 trenuj z 2 epokami rozgrzewki i cosine co krok (F7.10: 91,86%, bez rozgrzewki 88,66% i 90,19%);
- oceń, czy kontrakt D-203 i krótki punkt kontrolny F7.10 ograniczyły liczbę zadań „a”, i które opcjonalne przeglądy C pominięto;
- sprawdź czasy zestawu CPU `pytest -n 4 --dist loadfile` (limit 120 s, D-230) i zwykłego `pytest`, oba na wolnym komputerze, zamiast `check.py full --sequential`. Gdy zestaw CPU przekroczy 120 s, powtórz go osobno dwa razy bez innych obciążeń i oceń medianę.
  Jeśli mediana przekracza limit, zmierz bezczynność czterech procesów na końcu przebiegu i dopiero na tej podstawie zaproponuj podział długich plików (`test_config`, `test_generate`, `test_ops_b`). Podział zmienia ID testów. Sumę czasów testów podaj tylko diagnostycznie;
- rozstrzygnij na podstawie pomiarów z F7.10 zakres [PLAN] kerneli CUDA (Z-184). Pomijanie gradientu zamrożonych wag jest już w szkicu F8 (Z-291, D-246), rozpisz je jako zadanie T+N. Z F7.10: łodyga 7×7 to poniżej 1% kroku, a im2col i col2im 3×3 od 5% do 17%. Zmierz ponownie modele z konwolucją grupową po F7.10a;
- rozpisz F8 (nowe funkcje) na podstawie szkicu z §4 i backlogu z STATUS.md §7: tabela i sekcja „Faza F8” w §6 z promptami T, N, F i `<ID>-C`, zadania [PLAN] jako P + E, na końcu punkt kontrolny F8. Zaproponuj podział, jeśli faza wychodzi większa niż ok. 20 zadań.
  Pierwsze małe zadania to T+N dla rdzenia (K-764, K-852, K-928, K-929 i `size` w `ops.upsample`, Z-281) i dwukierunkowe RNN. Pochodne 2. rzędu ([PLAN]) idą przed odmrożeniem regularyzatorów, karami GAN (K-894) i treningiem Faster R-CNN tylko wtedy, gdy one ich potrzebują (Faster R-CNN nie potrzebuje);
- ustal z właścicielem, które przebiegi F8 wymagają poda z RTX 4090, i dopisz to do linii „Agent · effort”;
- zaproponuj następny merge `rework` → `main` po F7. Sam go nie wykonuj;
- przypomnij właścicielowi o zadaniach W, które dalej czekają (W1–W7), i o sesjach strony, od których zależą.
Commit po akceptacji: "plan: checkpoint F7".
```

### Faza F8

Wspólne dla promptów tej fazy:
- Zakres, kontrakt i testy każdego zadania opisuje jego akapit w §4 („F8 — Rdzeń, wydajność i pochodne 2. rzędu”, część „Opis zadań”). Prompt go nie powtarza, tylko dodaje kolejność commitów i kontrolę czułości. Akapit z §4 obowiązuje w całości.
- Wyniki F7.18 (sonda D-203, pomiary na podzie, czas zestawu CPU) opisuje STATUS.md („Punkt kontrolny F7 (F7.18)”). Kontrakt D-203 obowiązuje dalej dla modeli zoo, `generate` i zamrażania. Nie projektuj go od nowa.
- K wymienione w promptach są potwierdzone uruchomieniem w zadaniu, które je zapisało. Nie uruchamiają punktu 5 szablonu §5.1. Zatrzymaj się dopiero przy nowej przyczynie, której prompt nie wymienia.
- Zmiana w `core/`, `amp/` albo `Trainer`: pełna kontrola przed każdym commitem z kodem biblioteki (AGENTS.md §4.2) i wolne testy CPU w raporcie (AGENTS.md §7). M1–M3 przy tym samym ziarnie na CPU zostają bitowo bez zmian, chyba że prompt mówi inaczej. Czas mierz przez `scripts/compare.py` na CPU i GTX 1060.
- Nowe testy jednego zadania dodają do `pytest -n 4 --dist loadfile` najwyżej ok. 3 s, a przypadek dłuższy niż ok. 1,5 s oznacz `slow` (Z-296). Limit zestawu to 120 s jako mediana trzech osobnych przebiegów (D-230). Mierzą go tylko F8.0 i F8.15.
- Trening L3 ma stałe ziarno, próg z promptu albo ustalony na kilku ziarnach (podaj je w komentarzu), marker `slow` i trwa najwyżej ok. 60 s na CPU albo GTX 1060.
- Każde T i T+N kończy kontrola czułości (§5.1 pkt 4a, `scripts/mutate.py`). Prompt podaje zmiany, które muszą dać porażkę. W raporcie i STATUS.md podaj listę zepsutych wersji i testów, które je wykryły.
- Zadanie T+N to jedna sesja i co najmniej dwa commity z tym samym numerem: najpierw testy bez zmian w kodzie biblioteki, potem naprawa. Optymalizacje idą osobnym commitem `<ID>: speed up …` (AGENTS.md §6.1a).
- Przegląd C robi zawsze inny agent niż ten, który napisał zmiany. Autora pokazuje stopka commita (`git log --format="%h %s %(trailers:key=Co-Authored-By)"`). Commity bez stopki pisał dotąd Codex. Jeśli autorem jesteś Ty, zatrzymaj się i zgłoś to właścicielowi (w F7 tę regułę złamano raz, F7.13N i F7.13N-C).
- Pod RTX 4090 mają tylko F8.7 E, F8.14 i F8.15 (D-249). Przy każdym czasie z poda podaj w STATUS.md model procesora hosta z `remote_gpu.py check` (Z-294), bo kroki zależne od hosta różnią się między podami nawet 2,5×.
- `sklearn` i `torch` tylko w testach. Testy nie łączą się z siecią poza markerem `network`.
- Uzupełnij angielskie docstringi zmienianych klas i funkcji: wzór, kształty, wyjątki, publikacja i odstępstwa od niej.

#### F8.0 — archiwum F7, wolne testy i procesor poda (S)

**Agent · effort:** Codex · medium

```text
Zadanie F8.0 (typ S — porządki, Z-294, Z-296, D-249). Nie zmieniaj kodu biblioteki. Trzy commity.
Przeczytaj opis F8.0 w docs/PLAN.md §4 i w docs/STATUS.md sekcję „Punkt kontrolny F7 (F7.18)”.

COMMIT 1 — archiwum. Przenieś zamknięte wpisy F7 bez zmian do nowego pliku docs/archive/F7.md, tak jak zrobiło to F7.0 dla F6 (`git log --oneline --grep="^F7.0:"` i docs/archive/F6.md).
1. Układ docs/archive/F7.md jak w docs/archive/F6.md: tytuł „# Archiwum fazy F7”, wstęp (wpisy przeniesione bez zmian po punkcie kontrolnym F7.18; nie trzeba go czytać na starcie; zajrzyj, gdy prompt albo wpis odsyła do zamkniętego K, Z lub zadania z F7), potem cztery sekcje:
   - „## STATUS.md §1 — weryfikacje i przeglądy”: sekcje `###` z §1 od „F7.17 — CLIP, DINO, ConvLSTM i skrypty treningowe” do „F7.0 — archiwum F6”, w obecnej kolejności, poza „Punkt kontrolny F7.10”. W STATUS.md §1 zostają: tabela na górze, „Punkt kontrolny F7 (F7.18)”, „Punkt kontrolny F7.10” (pomiary dla F8.7), „Punkt kontrolny F6 (F6.9)” i wszystko pod nim. Wpisy F7 z „Wcześniejsze wyniki testów” też przenieś, zostaw wynik F7.17;
   - „## STATUS.md §6 — naprawione problemy”: nagłówek tabeli i wszystkie wiersze ze statusem `naprawione (…)`, `naprawione w …` albo `zamknięte`. Wiersze `otwarte`, `częściowo naprawione` i `zamrożone` zostają;
   - „## STATUS.md §8 — rozpatrzone propozycje”: nagłówek tabeli i wiersze Z, których zadanie jest wykonane albo które odrzucono. Zostają Z, których status wskazuje zadanie jeszcze niewykonane (F8.x, szkice F9 i F10, W). W razie wątpliwości wiersz zostaje;
   - „## PLAN.md §6 — prompty”: cała sekcja „### Faza F7” z PLAN.md §6, od nagłówka do linii przed „### Faza F8”.
2. Wpisy przenoś bajt w bajt. Dziennik decyzji (§4), tabele §3 i §4 w PLAN.md oraz §7 PLAN.md zostają.
3. Skróć wiersze „Następne zadanie” i „Testy” w tabeli STATUS.md §1 oraz linię „Ostatnia aktualizacja” do stanu bieżącego. Usuwaną z nich historię F7 przenieś dosłownie na początek pierwszej sekcji archiwum.
4. Odesłania: „Prompty zamkniętych faz” w PLAN.md §6 i „Zamknięte wpisy” w STATUS.md §6 i §8 (dopisz „F7 w `docs/archive/F7.md`”), AGENTS.md §2 (archiwa F0–F7). W pozostałej części STATUS.md i PLAN.md dopisz „(docs/archive/F7.md)” tylko tam, gdzie odesłanie przestało działać.
5. Weryfikacja przed commitem (skrypt w katalogu tymczasowym, poza repo): każda usunięta linia (`git diff`) występuje w docs/archive/F7.md tyle samo razy, poza zmienionymi odesłaniami i skróconymi wierszami z pkt 3; liczba linii otwierających i zamykających bloki kodu w PLAN.md i docs/archive/F7.md jest parzysta;
   nagłówki „### Faza F8”, „### Dalej” i §7 są na miejscu; `python scripts/context.py plan:F8.1 --refs` działa; `git diff --stat` pokazuje tylko AGENTS.md, docs/STATUS.md, docs/PLAN.md i docs/archive/F7.md. W raporcie podaj liczby linii STATUS.md i PLAN.md przed i po.
Commit: "F8.0: archive closed F7 entries".

COMMIT 2 — zestaw CPU (Z-296). W F7.18 mediana trzech przebiegów `pytest -n 4 --dist loadfile` wyniosła 122,85 s przy limicie 120 s (D-230). Procesy są obciążone równo, więc podział plików nic nie da.
1. Zmierz `pytest --durations=0 -p no:randomly` na szybkim zestawie (jeden proces) i oznacz `slow` testy dłuższe niż ok. 1,5 s. Nie zmieniaj ich treści. Z testu sparametryzowanego w szybkim zestawie zostaje co najmniej jeden najtańszy przypadek, a z każdego pliku co najmniej jeden test.
   Koszt pierwszego importu (np. setup `test_imports` ok. 13 s, pierwszy przypadek optymalizatorów ok. 6 s) to nie czas testu: takich przypadków nie oznaczaj, tylko zapisz w STATUS.md.
   Lista z F7.18 (i5-4460) jako punkt wyjścia: `test_gradient_hook_result[cpu-none-checkpoint]` 4,58 s, `test_thaw_matches_torch[False-cpu-SGD]` 4,44 s, `test_checkpoint_statistics[True]` 4,11 s, `test_optional_imports` w `tests/data/datasets/test_loaders.py` 3,51 s.
2. Sprawdź, że wolne testy CPU w `check.py full` i `check.py quick … --slow` je obejmują.
3. Podaj medianę trzech przebiegów `pytest -n 4 --dist loadfile` przed i po, bez innych programów w tle. Cel: wyraźnie poniżej 120 s (ok. 10 s zysku). Suma testów szybkich i wolnych zostaje taka sama.
Commit: "F8.0: mark slow tests over 1.5 s".

COMMIT 3 — procesor poda (Z-294). Pod z F7.18 miał AMD EPYC 7352 (2,3 GHz, `nproc` 13), a wcześniejsze Ryzen 9 7950X, więc kroki zależne od hosta były 2,2–2,5× wolniejsze, choć karta ta sama.
1. `python scripts/remote_gpu.py check` wypisuje model procesora hosta (`model name` z `/proc/cpuinfo` albo `lscpu`) i `nproc` obok GPU i wersji. Brak tej informacji nie zmienia kodu wyjścia.
2. Test w tests/scripts na wzór istniejących testów `check` (bez prawdziwego SSH).
3. docs/REMOTE_GPU.md i AGENTS.md §4.1 („Zapis wyników”): przy każdym czasie z GPU podaj też model procesora hosta.
Uruchom `python scripts/check.py quick tests/scripts --slow` (D-202).
Commit: "F8.0: print the pod host CPU in remote_gpu check".

STATUS.md: krótka sekcja „### F8.0 — archiwum F7” nad „Punkt kontrolny F7 (F7.18)”, „Następne zadanie” → F8.1, Z-294 i Z-296 → wdrożone.
```

#### F8.1 — rdzeń: float16, kolejność bajtów, wczytany gradient, rozmiar w `upsample` (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F8.1 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.1 w §4 oraz w docs/STATUS.md K-764, K-852, K-928, K-929, Z-226, Z-245, Z-264, Z-281, D-039, D-177, D-194, D-215, D-216 i D-231.
Zakres testów: tests/core/ (pliki operacji, `Tensor`, `Parameter`, `load_state_dict`), tests/data/dataloader/ i tests/train/models/test_segmentation.py. Zakres naprawy: lunarlearn/core/tensor/ (ops.py, tensor.py, parameter.py, utils.py) i `_resize` w lunarlearn/train/models/segmentation/deeplab.py.

Cztery pary commitów (testy, potem naprawa) w tej kolejności, każda według swojego akapitu w §4:
1. K-764: gradient `mean` i strat dla float16 z ponad 65 504 elementami poza `autocast`.
2. K-852: `Tensor` z danymi w obcej kolejności bajtów.
3. K-928 i K-929: wczytany gradient i rzutowanie „same_kind” w `load_state_dict` `Parameter` i `Tensor` (D-215).
4. Z-281: opcjonalne `size=(H, W)` w `ops.upsample`, potem osobny commit z jednym wywołaniem `ops.upsample` w `_resize` (istniejące testy segmentacji bez zmian).
Każda para kończy się pełną kontrolą przed commitem naprawy (zmiana w `core/`). Dla float32 i float64 oraz dla `scale_factor` wynik bitowo bez zmian i nie wolniej (`scripts/compare.py`, CPU i GTX 1060).

Kontrola czułości:
- K-764: dzielenie przez liczbę elementów w float16, wynik zostawiony w float32, poprawka tylko w `mean` bez strat;
- K-852: zamiana kolejności bajtów tylko na GPU, zmieniona tablica użytkownika, pominięty `DictDataset`;
- K-928 i K-929: gradient jako widok zamiast kopii, gradient w typie źródła, rzutowanie „unsafe”, zapis części stanu przed błędem przy `strict=False`;
- Z-281: wzór `align_corners=True` dla m = 1 bez wyjątku, (i + 0,5)·n/m bez −0,5, `nearest` z zaokrągleniem zamiast floor, backward `nearest` bez sumowania powtórzeń, `size` razem z `scale_factor` bez błędu, `True` przyjęte jako rozmiar.
```

##### F8.1-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.1 na gałęzi rework: rdzeń (float16, kolejność bajtów, `load_state_dict`, `upsample`). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.1 w §4 i prompt F8.1.
Zakres: commity z `git log --oneline --grep="^F8.1:"`.

Oprócz punktów szablonu sprawdź:
1. `upsample` z `size` na losowych kształtach (n, m od 1 do 9, obie osie, oba tryby, oba `align_corners`) wobec `torch.nn.functional.interpolate`, wynik i gradient, CPU i `gpu`, także pod AMP.
2. `load_state_dict` z losową mieszanką typów (float16, float32, float64, zespolone, całkowite) i urządzeń: dozwolone rzutowania działają, niedozwolone nie zmieniają niczego.
3. Czas `mean`, tworzenia `Tensor` i `upsample` ze `scale_factor` przed i po (`scripts/compare.py`), bo korzysta z nich cała biblioteka.
```

#### F8.2 — dwukierunkowe RNN, LSTM i GRU (F)

**Agent · effort:** Codex · high

```text
Zadanie F8.2 (typ F — nowa funkcja, TDD). Szablon: docs/PLAN.md §5.3 — obowiązuje w całości, razem z projektem API przedstawionym w rozmowie przed kodem.
Przeczytaj też wstęp „Faza F8” w §6, opis F8.2 w §4, w docs/STATUS.md D-176 oraz kod lunarlearn/nn/layers/recurrent_base.py, rnn.py, lstm.py, gru.py i tests/nn/layers/test_recurrent.py.
Zakres: lunarlearn/nn/layers/ (warstwy rekurencyjne), eksport w `__init__.py`, tests/nn/layers/.

1. Projekt API: argument `bidirectional=False` w `RNN`, `LSTM` i `GRU` albo opakowanie warstwy. Podaj warianty z wadami i zaletami, zgodność z zapisem stanu (D-123), z `stateful`, `recurrent_keep_prob`, maską lub długościami sekwencji (jeśli warstwy je obsługują) i z `ConvLSTM`. Poczekaj na akceptację.
2. Testy wobec `torch.nn.RNN`, `LSTM` i `GRU` z `bidirectional=True` i `batch_first=True`, po przepisaniu wag obu kierunków (`weight_ih_l0_reverse` itd.): wyjście z `return_sequences=True` i `False`, stany końcowe obu kierunków, gradient wejścia i każdego parametru, stan początkowy obu kierunków, CPU float64 i `gpu` float32, jeden przypadek z AMP.
   Dodatkowo: zapis i odczyt stanu, `Trainer` na małym zadaniu sekwencyjnym, w którym kierunek wsteczny jest potrzebny (np. klasa zależna od pierwszego elementu przy `return_sequences=False`), z progiem ustalonym na kilku ziarnach.
3. Implementacja na szkielecie `RecurrentBase`, bez drugiej pętli po czasie, jeśli da się użyć tej samej komórki na odwróconej sekwencji. Docstringi: kształty wyjścia (2·hidden_size na osi cech), kolejność stanów, odstępstwa od PyTorcha.
Kontrola czułości: kierunek wsteczny bez odwrócenia wyjścia z powrotem, zamienione połówki wyjścia, wspólne wagi obu kierunków, stan początkowy podany tylko jednemu kierunkowi, `return_sequences=False` biorące ostatni krok kierunku wstecznego zamiast pierwszego.
```

##### F8.2-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.2 na gałęzi rework: dwukierunkowe RNN, LSTM i GRU. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.2 w §4 i prompt F8.2.
Zakres: commity z `git log --oneline --grep="^F8.2:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe konfiguracje (typ komórki, długość 1–7, `return_sequences`, stan początkowy, `bias`, `recurrent_keep_prob=1`) wobec torch, wynik i gradienty, CPU i `gpu`.
2. Dwukierunkowa warstwa w `Sequential` z kolejną warstwą rekurencyjną i z `checkpoint`.
3. Stan zapisany przed F8.2 (warstwa jednokierunkowa) wczytuje się bez zmian.
```

#### F8.3 — pomijanie gradientu zamrożonych wag (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F8.3 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.3 w §4 oraz w docs/STATUS.md D-126, D-246, Z-291, K-976 i pomiar „Koszt gradientów zamrożonych wag” w sekcji F7.16N (docs/archive/F7.md po F8.0).
Zakres testów: tests/core/, tests/nn/, tests/amp/, tests/train/finetuning/, tests/train/test_freezemanager.py. Zakres naprawy: lunarlearn/core/tensor/parameter.py i miejsca, w których warstwy czytają wagi poza `to_compute()`.

1. Zanim napiszesz testy, ustal według akapitu w §4, czy warstwy używają wag tylko przez `to_compute()`. Wypisz wyjątki (normalizacje, `SpectralNorm`, wagi rekurencyjne, `Embedding`, inne). Jeśli rozwiązanie wymaga zmian w wielu rodzinach warstw albo w samym autogradzie, zatrzymaj się i zaproponuj [PLAN].
2. Wypisz istniejące testy, które wymagają policzonego gradientu zamrożonej wagi (np. `tests/amp/test_loss_scaler.py`), i poczekaj na decyzję właściciela przed zmianą kodu (AGENTS.md §5 pkt 1).
COMMIT 1 — testy według akapitu w §4. COMMIT 2 — naprawa. Potem osobny commit z pomiarem, jeśli naprawa zostawia coś do przyspieszenia.
Pomiar przed i po według akapitu w §4: GPT-2 z LoRA i ResNet-18 z uczoną głowicą (oczekiwany zysk ok. 18–59%), M2 i M3 bez zamrożonych wag najwyżej 3% wolniej. Tabela z urządzeniem i wersją kodu w STATUS.md.
Kontrola czułości: flaga `frozen` czytana raz przy tworzeniu zamiast przy każdym forwardzie, zamrożona waga dalej w grafie, gradient nie dociera do czynników LoRA przed trzonem, wspólna waga z dwiema flagami, `zero_grad` pomijające zamrożone wagi, krok po odmrożeniu z gradientem z okresu zamrożenia.
Pełna kontrola przed każdym commitem z kodem biblioteki.
```

##### F8.3-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.3 na gałęzi rework: pomijanie gradientu zamrożonych wag. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.3 w §4 i prompt F8.3.
Zakres: commity z `git log --oneline --grep="^F8.3:"`.

Oprócz punktów szablonu sprawdź:
1. Każdy model zoo z D-203 z zamrożonym trzonem i uczoną głowicą: gradient głowicy jak przed zmianą, zamrożone wagi bez gradientu, krok jak w PyTorchu z `requires_grad_(False)` dla ResNet-18 i GPT-2 z LoRA.
2. Losowe sekwencje zamrażania i odmrażania (`Module.freeze`, `FreezeManager`, `frozen` na parametrze) z AMP i `checkpoint`: wagi po każdym kroku jak w pętli torch.
3. Kontrakt D-126: `requires_grad` i format stanu bez zmian, `ModelEMA` i wrappery finetuningu działają jak przed zmianą.
```

#### F8.4 — historia LR, `RoIAlign`, test DDPM i skrajne dane (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F8.4 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.4 w §4 oraz w docs/STATUS.md K-766, K-767, K-769, K-778, K-994, K-995, Z-228, Z-230, Z-295, D-178, D-180 i D-249.
Każdy numer to osobna para commitów (testy, potem naprawa), w kolejności: K-994, K-995, Z-295, K-766, K-767, K-769, K-778. Wyniki na zwykłych danych bitowo bez zmian.
- K-994: test zmienia `optimizer.learning_rate` w miejscu w hooku i porównuje historię ze wzorem (0,1, 0,05, 0,025). Zmiana w `Trainer`: pełna kontrola przed commitem naprawy.
- K-995: ramki NumPy, CuPy i `Tensor` w `RoIAlign` i `FasterRCNN` na `gpu`; wynik jak dla ramek na urządzeniu wejścia albo czytelny błąd, według wyboru uzasadnionego w STATUS.md.
- Z-295: zmiana istniejącego testu `test_eight_gaussians` za zgodą właściciela (D-249). Nie zmieniaj progów skupisk ani mnożnika 2. W STATUS.md tabela linii bazowej i energii EMA przed i po na ziarnach 2026–2030, 42, 7 i 123, CPU i GTX 1060 (skryptem poza repo; w teście zostaje jedno ziarno).
- K-766, K-767, K-769, K-778: według akapitu w §4. Z `_column_mean` korzystają też `linear`, `cluster`, `decomp` i GaussianNB, więc zmierz ich `fit` przed i po.
Kontrola czułości: historia z referencją do tablicy, ramki przeniesione tylko w `RoIAlign` bez `FasterRCNN`, linia bazowa z jednej pary, średnia bez skalowania kolumn, komunikat bez `learning_rate`, `_eigh` z `backend.xp`, `fit` bez `amp.update_scale()` po wyjątku, `update_scale()` zamykające krok AMP użytkownika.
```

##### F8.4-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.4 na gałęzi rework: historia LR w `Trainer`, `RoIAlign`, test DDPM i skrajne dane w `ml`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.4 w §4 i prompt F8.4.
Zakres: commity z `git log --oneline --grep="^F8.4:"`.

Oprócz punktów szablonu sprawdź:
1. Historię `Trainer` z każdym rodzajem schedulera, z `LRFinder`, z zapisem i odczytem stanu oraz ze zmianą LR w miejscu w hooku: wartości jak ze wzoru.
2. Nowy warunek energii DDPM: czy przepuściłby model, który nie nauczył się rozkładu (np. predyktor szumu równy zero), na tych samych ziarnach.
3. Cechy w float32 od 1e30 do 3,4e38 dla wszystkich estymatorów z `_column_mean` wobec scikit-learn w float64.
```

#### F8.5 — optymalizacje poza rdzeniem (N)

**Agent · effort:** Codex · high

```text
Zadanie F8.5 (typ N — optymalizacje, AGENTS.md §6.1a). Szablon: docs/PLAN.md §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.5 w §4 oraz w docs/STATUS.md Z-180, Z-211, Z-218, Z-227, D-164, D-171 i D-177.
Cztery osobne commity `F8.5: speed up …`, każdy z pomiarem przed i po (`scripts/compare.py`, CPU i GTX 1060, dwa zgodne przebiegi, D-195):
1. Z-180: `LAMB` i `AdaNorm` bez odczytu hosta na parametr (współczynnik przez `xp.where`, ten sam wynik przy normie zero i na CPU).
2. Z-211: `_find_best_split_block` z `sample_weight` na GPU (wagi jako dodatkowy wiersz celów). Wyniki, remisy i kolejność losowań bez zmian.
3. Z-218: k-means++ bez odczytu hosta (`searchsorted` na sumie skumulowanej w float64). Na CPU te same losowania, na GPU inne przy tym samym ziarnie (D-171).
4. Z-227: `DBSCAN` liczy (C²).sum raz i podaje ją do `_squared_distances` jako argument opcjonalny. Te same etykiety.
Zmiana zostaje według progów z AGENTS.md §6.1a (Z-227 przyjęta mimo progu, D-177). Bez zysku cofnij ją i zapisz pomiar jednym zdaniem. Istniejące testy przechodzą bez zmian.
```

##### F8.5-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.5 na gałęzi rework: optymalizacje `LAMB`, `AdaNorm`, drzew, k-means++ i `DBSCAN`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.5 w §4 i prompt F8.5.
Zakres: commity z `git log --oneline --grep="^F8.5:"`.

Oprócz punktów szablonu sprawdź:
1. Zgodność wyników przed i po na losowych danych (normy zero w `LAMB` i `AdaNorm`, remisy w drzewach, wszystkie punkty w jednym miejscu w k-means++, punkty szumu w `DBSCAN`), CPU i `gpu`.
2. Pomiary w STATUS.md: urządzenie, wersja kodu, dwa zgodne przebiegi.
```

#### F8.6 — loadery tekstu: archiwum i kolejność plików (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F8.6 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.6 w §4 oraz w docs/STATUS.md K-913, Z-253, D-205 i sekcję F7.0a (docs/archive/F7.md po F8.0).
Zakres testów: tests/data/datasets/. Zakres naprawy: lunarlearn/data/datasets/datasets.py (i utils.py, jeśli trzeba).

1. Najpierw ustal według akapitu w §4: co z istniejącym katalogiem `raw`, czy `TwentyNewsgroupsDataset` nadal przyjmuje katalog i ile pamięci zajmują teksty trzymane w całości. Jeśli zmiana wymaga zmiany publicznego podpisu klasy, przedstaw warianty i poczekaj na decyzję właściciela (AGENTS.md §6).
COMMIT 1 — testy bez sieci na małym archiwum tar.gz tworzonym w teście: teksty, etykiety i podział jak przy czytaniu z katalogu, kolejność niezależna od `os.listdir` (odwrócona lista przez `monkeypatch`), istniejący cache w starym formacie. Test `network` z pełnym pobraniem zostaje.
COMMIT 2 — naprawa: 20 Newsgroups czytane z archiwum, `sorted` w obu loaderach (K-913). IMDB zmień tak samo tylko przy podobnym zysku. Pomiar pierwszego wywołania przed i po (dziś ok. 130 s z rozpakowaniem, i5-4460).
Kontrola czułości: kolejność z `os.listdir`, pominięta część testowa, etykiety według kolejności w archiwum zamiast alfabetycznej, ignorowany stary cache.
```

#### F8.7 — własne kernele CUDA [PLAN]

Plan powstaje w `docs/plans/F8.7.md`. Sesje E wykonuje Codex z effortem z pliku planu, na podzie RTX 4090. Po każdej sesji przegląd F8.7-C.

##### F8.7-P — plan

**Agent · effort:** Claude Code (Opus) w plan mode · xhigh

```text
Zadanie F8.7 — etap P (planowanie, [PLAN]). Pracujesz w trybie planowania: nie zmieniaj kodu ani testów.
Szablon: docs/PLAN.md §5.7. Przeczytaj docs/STATUS.md (D-026, D-137, D-138, D-249; Z-170, Z-176, Z-184, Z-278; „Punkt kontrolny F7 (F7.18)”, „Punkt kontrolny F7.10”, „Punkt kontrolny F4”), opis F8.7 w docs/PLAN.md §4, wstęp „Faza F8” w §6, AGENTS.md §8 i docs/plans/README.md.
Cel: szybszy krok M2, M3 i modeli z konwolucjami na GPU dzięki kilku własnym kernelom, z czytelną wersją CuPy jako wersją podstawową i punktem odniesienia w testach, oraz materiał edukacyjny o optymalizacji na najniższym poziomie.

Plan ma zawierać:
- Zakres i kolejność z §4 (Z-184, rozstrzygnięte w F7.18): 1) krok Adama i AdamW; 2) LayerNorm i BatchNorm, forward i backward; 3) im2col i col2im dla 3×3 i depthwise razem z Z-278 (bez kopii kolumn przy podziale na grupy); 4) ReLU, GELU i softmax jako przykłady. Łodyga 7×7 bez kernela.
- Miejsce kodu (propozycja: `core/backend/kernels.py`), sposób wyboru wersji w op-ie i przełącznik (globalny i w testach), zachowanie przy AMP i dla float16, float32, float64, kompilacja przy pierwszym użyciu (`cupy.ElementwiseKernel`, `cupy.RawKernel`), import bez CuPy, cache kerneli (`CUPY_CACHE_DIR`, AGENTS.md §4.2).
- Testy `gpu`: forward i backward każdego kernela wobec wersji podstawowej i PyTorcha (float32 i float64, kształty brzegowe, niewyrównane rozmiary), przełącznik wyłączony daje bitowo dawny wynik, M2 i M3 z kernelami w progach kamieni milowych.
- Pomiar: punkt odniesienia mierzony na początku pierwszej sesji E na podzie (model procesora hosta z `check`, Z-294), `scripts/benchmark.py --profile` i `nsys` przed i po każdym kernelu, reguła pozostawienia kernela według AGENTS.md §6.1a, a bez zysku przeniesienie do `examples/`.
- Skrypt w `examples/` porównujący czasy CuPy → `cupy.fuse` → własny kernel (dane dla slotu `cuda-kernels.timings`, który eksportuje W8).
Podział na sesje (sugestia, popraw, jeśli trzeba): sesja 1 — infrastruktura, przełącznik i krok Adama; sesja 2 — LayerNorm i BatchNorm; sesja 3 — im2col i col2im z Z-278; sesja 4 — ReLU, GELU, softmax i skrypt w `examples/`. Każda sesja E: Codex · xhigh, pod RTX 4090.
Po akceptacji: zapisz plan do docs/plans/F8.7.md, zacommituj sam plik "plan: F8.7 implementation plan". Nie implementuj.
```

##### F8.7-E — realizacja (powtórz dla każdej sesji planu)

**Agent · effort:** Codex · effort podany przy sesji w docs/plans/F8.7.md, pod RTX 4090

```text
Zadanie F8.7 — etap E: realizacja planu docs/plans/F8.7.md, sesja {N}. Szablon: docs/PLAN.md §5.8 — obowiązuje w całości. Przeczytaj też wstęp „Faza F8” w §6 i AGENTS.md §4.1.
Pod tworzy i zatrzymuje właściciel (D-090). Przed przebiegami odczytaj stan poda przez MCP i uruchom `python scripts/remote_gpu.py check --wait 300`. Bez poda zrób część lokalną (GTX 1060) i zgłoś brakujące przebiegi.
Na podzie uruchom pełne `pytest -m gpu` na końcu sesji, a pomiary rób na wolnej karcie. W STATUS.md przy każdym czasie: karta, model procesora hosta, wersja kodu z `log`.
```

##### F8.7-C — przegląd krzyżowy (zalecany po każdej sesji)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadania F8.7 (kernele CUDA) na gałęzi rework. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj wstęp „Faza F8” w §6, opis F8.7 w §4 i cały plan docs/plans/F8.7.md. Zakres: ostatnia wykonana sesja planu. Ustal ją po odhaczonych krokach,
a jej commity znajdź przez `git log --oneline --grep="^F8.7:"`. Jeśli odhaczone są wszystkie sesje — sprawdź całe zadanie i kryterium ukończenia.

Oprócz punktów szablonu sprawdź:
1. Kernele na losowych kształtach (także rozmiary niepodzielne przez rozmiar bloku, puste osie, wartości skrajne i NaN) wobec wersji podstawowej, forward i backward, float16, float32 i float64.
2. Przełącznik: wyłączony daje bitowo dawny wynik, import bez CuPy działa, kernele kompilują się dopiero przy użyciu.
3. Pomiary w STATUS.md: ta sama karta i ten sam procesor hosta przed i po, kernel bez zysku nie został w bibliotece.
4. Czy zmiany wychodzą poza plan i czy odstępstwa są zapisane w §7 planu.
```

#### F8.8 — trening Faster R-CNN (F)

**Agent · effort:** Codex · high

```text
Zadanie F8.8 (typ F — nowa funkcja, TDD). Szablon: docs/PLAN.md §5.3 — obowiązuje w całości, razem z projektem API przedstawionym w rozmowie przed kodem.
Przeczytaj też wstęp „Faza F8” w §6, opis F8.8 w §4, w docs/STATUS.md D-203, D-204, D-242 oraz sekcje F7.15, F7.15N, F7.15N-C i F7.15a (docs/archive/F7.md po F8.0).
Zakres: lunarlearn/train/models/detection/ (faster_rcnn.py, utils.py), tests/train/models/test_faster_rcnn.py.

1. Projekt API: `FasterRCNN(images, targets=...)` zwraca słownik strat (RPN: klasyfikacja i regresja, głowica: klasyfikacja i regresja) jak w publikacji i torchvision. Format `targets`, dobór próbek (RPN 256 kotwic na obraz, połowa pozytywnych; głowica 128 ramek, 25% pozytywnych), progi IoU, wagi strat, zachowanie w `eval()`. Poczekaj na akceptację.
2. Testy: dobór próbek na ręcznych ramkach (liczby i proporcje, ziarno), cele regresji wobec wzoru kodowania ramek z F7.14, straty wobec pętli torch (smooth L1 i entropia krzyżowa na tych samych próbkach), gradient do wszystkich uczonych parametrów, AMP, `gpu`.
3. L3: trening na `make_shapes_detection` przez `Trainer` albo prostą pętlę, próg mAP ustalony na kilku ziarnach, test `slow` najwyżej ok. 60 s na CPU albo GTX 1060. Pamięć głowicy przy 128 ramkach zamiast 1000 (F7.15N-C) zapisz w STATUS.md.
Kontrola czułości: próbki bez ograniczenia liczby pozytywnych, cele regresji z zamienionymi osiami, strata regresji liczona też dla negatywnych, brak przycięcia propozycji do obrazu, gradient głowicy przez dobór próbek.
```

##### F8.8-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.8 na gałęzi rework: trening Faster R-CNN. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.8 w §4 i prompt F8.8.
Zakres: commity z `git log --oneline --grep="^F8.8:"`.

Oprócz punktów szablonu sprawdź:
1. Obrazy bez obiektów, z jednym obiektem i z obiektami nakładającymi się, ramki na krawędzi: straty skończone, dobór próbek zgodny z opisem.
2. Trening L3 na innym ziarnie niż w teście, CPU i `gpu`.
3. Inferencja po treningu: wynik na urządzeniu wejścia, cele na hoście (D-203).
```

#### F8.9 — kary aktywacji wewnątrz `checkpoint` (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F8.9 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.9 w §4 oraz w docs/STATUS.md D-127, D-136 (pkt 1 i 6) i Z-157.
Zakres testów: tests/nn/regularizers/, tests/core/ (checkpoint). Zakres naprawy: `checkpoint` w lunarlearn/core/tensor/utils.py i `BaseLayer.__call__` w lunarlearn/nn/layers/base_layer.py.

COMMIT 1 — testy: warstwa z `activity_regularizer` wewnątrz segmentu `checkpoint` daje tę samą stratę i te same gradienty co przebieg bez `checkpoint` (CPU float64 i `gpu`, AMP, zagnieżdżone segmenty, kilka kar w jednym segmencie, `CheckpointBlock`). Kara liczy się raz na krok. Dzisiejszy `NotImplementedError` znika.
COMMIT 2 — naprawa według wariantu (b): rekalkulacja segmentu dodaje gradient kary do gradientu segmentu zamiast odkładać karę na listę. Zachowanie bez kar i bez `checkpoint` bitowo bez zmian.
Kontrola czułości: kara dodana dwa razy (forward i rekalkulacja), kara pominięta w rekalkulacji, gradient kary bez skali AMP, kara z segmentu zewnętrznego liczona też w wewnętrznym.
Pełna kontrola przed każdym commitem z kodem biblioteki.
```

##### F8.9-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.9 na gałęzi rework: kary aktywacji wewnątrz `checkpoint`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.9 w §4 i prompt F8.9.
Zakres: commity z `git log --oneline --grep="^F8.9:"`.

Oprócz punktów szablonu sprawdź:
1. Każdy regularyzator aktywacji z `nn/regularizers/` wewnątrz segmentu: wynik jak bez `checkpoint`.
2. `Trainer`, `LRFinder` i `GAN.step` z karą wewnątrz segmentu: strata w historii zawiera karę raz.
3. Pamięć `checkpoint` z karą nie rośnie o aktywacje segmentu.
```

#### F8.10 — pochodne 2. rzędu [PLAN]

Plan powstaje w `docs/plans/F8.10.md`. Sesje E wykonuje Codex z effortem z pliku planu. Po każdej sesji przegląd F8.10-C.

##### F8.10-P — plan

**Agent · effort:** Claude Code (Opus) w plan mode · xhigh

```text
Zadanie F8.10 — etap P (planowanie, [PLAN]). Pracujesz w trybie planowania: nie zmieniaj kodu ani testów.
Szablon: docs/PLAN.md §5.7. Przeczytaj docs/STATUS.md (D-008, D-127, D-136, D-204; K-014, K-644, K-894), opis F8.10, F8.11 i F8.12 w docs/PLAN.md §4, wstęp „Faza F8” w §6, AGENTS.md §8 i docs/plans/README.md.
Cel: `backward(create_graph=True)` i funkcja w stylu `torch.autograd.grad`, które budują graf gradientu, tak żeby F8.11 (regularyzatory) i F8.12 (kary GAN) mogły różniczkować gradient. Bez `create_graph` backward działa bitowo jak dziś i nie wolniej.

Plan ma zawierać:
- Publiczne API (nazwy, argumenty `create_graph`, `retain_graph`, `grad_outputs`, `allow_unused`) i miejsce kodu. Odrzucone warianty z uzasadnieniem.
- Sposób, w jaki reguła backward buduje graf: wersja reguły na operacjach `Tensor` obok wersji na tablicach albo jedna reguła z przełącznikiem. Wpływ na czytelność i na 110 operacji z rejestru. Zakres operacji w tym zadaniu (co najmniej potrzebne w F8.11 i F8.12) i czytelny błąd dla pozostałych.
- Zachowanie z AMP i `LossScaler` (odskalowanie gradientu przed różniczkowaniem), `checkpoint`, hookami gradientu, `no_grad`, akumulacją gradientów, `frozen` (F8.3) i GPU. Pamięć grafu gradientu.
- Testy tabelaryczne po rejestrze operacji: gradient gradientu wobec `torch.autograd.grad(create_graph=True)` i różnic skończonych gradientu w float64, CPU i `gpu`; iloczyn Hessianu z wektorem i gradient normy gradientu na MLP i małej sieci splotowej; M1–M3 bitowo bez zmian i czas przez `scripts/compare.py`.
- Punkty stopu: zmiana, która wymaga przepisania większości reguł albo zwalnia zwykły backward ponad 3%.
Podział na sesje (sugestia, popraw, jeśli trzeba): sesja 1 — silnik, API i operacje elementarne, macierzowe i redukcje (Codex · xhigh); sesja 2 — aktywacje, straty, konwolucje i normalizacje potrzebne w F8.11 i F8.12 (Codex · xhigh); sesja 3 — AMP, `checkpoint`, hooki i pomiar (Codex · xhigh).
Po akceptacji: zapisz plan do docs/plans/F8.10.md, zacommituj sam plik "plan: F8.10 implementation plan". Nie implementuj.
```

##### F8.10-E — realizacja (powtórz dla każdej sesji planu)

**Agent · effort:** Codex · effort podany przy sesji w docs/plans/F8.10.md

```text
Zadanie F8.10 — etap E: realizacja planu docs/plans/F8.10.md, sesja {N}. Szablon: docs/PLAN.md §5.8 — obowiązuje w całości. Przeczytaj też wstęp „Faza F8” w §6.
Zmiana w `core/`: pełna kontrola przed każdym commitem z kodem biblioteki i wolne testy CPU w raporcie. Uruchamiaj `pytest -m "gpu and not slow"` i testy `slow` z `gpu` z zakresu sesji.
```

##### F8.10-C — przegląd krzyżowy (zalecany po każdej sesji)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadania F8.10 (pochodne 2. rzędu) na gałęzi rework. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj wstęp „Faza F8” w §6, opis F8.10 w §4 i cały plan docs/plans/F8.10.md. Zakres: ostatnia wykonana sesja planu. Ustal ją po odhaczonych krokach,
a jej commity znajdź przez `git log --oneline --grep="^F8.10:"`. Jeśli odhaczone są wszystkie sesje — sprawdź całe zadanie i kryterium ukończenia.

Oprócz punktów szablonu sprawdź:
1. Losowe grafy z operacji z zakresu: gradient gradientu wobec torch i różnic skończonych w float64, CPU i `gpu`, także trzeci rząd na jednym przykładzie.
2. Zwykły backward bez `create_graph`: bitowo ten sam wynik i czas M1–M3 (`scripts/compare.py`).
3. Operacja spoza zakresu z `create_graph=True` daje czytelny błąd zamiast cichego zera.
4. Czy zmiany wychodzą poza plan i czy odstępstwa są zapisane w §7 planu.
```

#### F8.11 — odmrożenie regularyzatorów `Jacobian`, `HessianTrace` i `Contractive` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F8.11 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.11 w §4, plan docs/plans/F8.10.md oraz w docs/STATUS.md D-008, D-127, D-136 (pkt 7), K-014, K-398, K-644 i Z-161.
Zakres testów: tests/nn/regularizers/. Zakres naprawy: lunarlearn/nn/regularizers/jacobian.py, hessian_trace.py i contractive.py. Moduły przestają być zamrożone: zaktualizuj listę w STATUS.md.

COMMIT 1 — testy: kara i jej gradient po wagach wobec `torch.autograd.functional.jacobian` i `hvp` na małym MLP i małej sieci splotowej (CPU float64, `gpu` float32); estymator Hutchinsona przy stałym ziarnie wobec dokładnego śladu w tolerancji wynikającej z liczby próbek; `Contractive` z podpisem `activity_loss(output, inputs, layer, *args, **kwargs)` (K-644) na warstwie wywołanej z dodatkowymi argumentami; `Trainer` z każdą karą, z AMP.
COMMIT 2 — naprawa przez API z F8.10. Usuń odwołanie do nieistniejącego `backend.BACKWARD_CREATE_GRAPH`.
Kontrola czułości: kara bez gradientu po wagach, ślad bez dzielenia przez liczbę próbek, jakobian względem złego wejścia, `Contractive` z dawnym podpisem.
```

##### F8.11-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.11 na gałęzi rework: regularyzatory `Jacobian`, `HessianTrace` i `Contractive`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.11 w §4 i prompt F8.11.
Zakres: commity z `git log --oneline --grep="^F8.11:"`.

Oprócz punktów szablonu sprawdź:
1. Każda kara wewnątrz `checkpoint` (F8.9) i z AMP: wynik jak bez nich.
2. Wzory w docstringach wobec publikacji (Rifai i in. 2011 dla `Contractive`, Hutchinson dla śladu).
```

#### F8.12 — kary WGAN-GP i R1 (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F8.12 (typ T+N). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.12 w §4, plan docs/plans/F8.10.md oraz w docs/STATUS.md K-255, K-894, D-204 i sekcje F7.13N i F7.13a (docs/archive/F7.md po F8.0).
Zakres testów: tests/nn/gans/. Zakres naprawy: lunarlearn/nn/gans/utils.py i gan.py.

COMMIT 1 — testy: `gradient_penalty` (WGAN-GP i R1), `r1_penalty` i `standard_penalty` dają gradient wag dyskryminatora równy pętli torch z `create_graph=True` (CPU float64, `gpu` float32, AMP z S ≠ 1 bez czynnika S²); `GAN.step` z karą wobec pętli torch przez kilka kroków; trening z karą na mieszaninie gaussów (próg jak w teście L3 GAN). Dzisiejszy `NotImplementedError` znika.
COMMIT 2 — naprawa przez API z F8.10. Poza trybem wasserstein `gamma_gp` nadal pomijane albo czytelny błąd, według docstringu.
Kontrola czułości: kara bez gradientu wag D, interpolacja WGAN-GP z tym samym ε dla całej partii, norma gradientu przed odskalowaniem AMP, kara R1 na próbkach fałszywych.
```

##### F8.12-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F8.12 na gałęzi rework: kary WGAN-GP i R1. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.12 w §4 i prompt F8.12.
Zakres: commity z `git log --oneline --grep="^F8.12:"`.

Oprócz punktów szablonu sprawdź:
1. Wszystkie straty GAN z każdą karą, z AMP i bez, wobec pętli torch.
2. Wznowienie treningu z karą ze stanu (G, D, oba optymalizatory, `G_ema`): wynik jak bez przerwy.
```

#### F8.13 — kwantyzacja: testy (T)

**Agent · effort:** Codex · high

```text
Zadanie F8.13 (typ T — pisanie testów, bez zmian w kodzie biblioteki). Szablon: docs/PLAN.md §5.1. Przeczytaj też wstęp „Faza F8” w §6, opis F8.13 w §4 oraz w docs/STATUS.md D-009, K-021, K-198 i K-475.
Zakres: tests/quantization/ (nowy katalog, nazwy plików według AGENTS.md §5 pkt 7). Moduł lunarlearn/quantization/ przestaje być zamrożony: zaktualizuj listę w STATUS.md.

1. Fake quantization 8-bitowa wobec wzoru i `torch.fake_quantize_per_tensor_affine` (skala, punkt zerowy, zaokrąglenie, przycięcie), gradient STE (1 w zakresie, 0 poza nim) wobec torch.
2. `fake_quantize_4bit` i `quantize_4bit`: wartości wobec wzoru, gradient STE z włączonym gradientem (K-198, K-475).
3. `QuantizedModel` i funkcje z `quantization.py`: konstrukcja, forward na CPU i `gpu`, zapis i odczyt stanu, krok optymalizatora z kwantyzacją wag (K-021).
Znane K oznacz `xfail(strict=True, reason="K-0xx")`. Nowe błędy zapisz jako K i oznacz tak samo.
Kontrola czułości (na kopii pakietu poza repo, po tymczasowej naprawie K): zaokrąglenie zamiast obcięcia do zakresu, gradient STE równy 1 także poza zakresem, punkt zerowy bez zaokrąglenia.
```

#### F8.13N — kwantyzacja: naprawa (N)

**Agent · effort:** Codex · high

```text
Zadanie F8.13N (typ N — naprawa, bez zmian w testach poza usunięciem markerów xfail naprawionych K). Szablon: docs/PLAN.md §5.2. Przeczytaj też wstęp „Faza F8” w §6, opis F8.13 w §4 i wpis F8.13 w docs/STATUS.md.
Zakres: K z markerów xfail w tests/quantization/ (co najmniej K-021, K-198, K-475). Zakres naprawy: lunarlearn/quantization/.
Reguła STE ma dopisywać gradient do gradientu wejścia jak reszta silnika backward (K-475). Uzupełnij angielskie docstringi modułu: wzory, zakresy, odstępstwa od PyTorcha.
```

##### F8.13-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F8.13 i F8.13N na gałęzi rework: kwantyzacja. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F8” w §6, opis F8.13 w §4 i prompty F8.13 i F8.13N.
Zakres: commity z `git log --oneline --grep="^F8.13"`.

Oprócz punktów szablonu sprawdź:
1. Fake quantization na losowych tensorach i zakresach wobec torch, wynik i gradient, CPU i `gpu`.
2. Trening małego MLP z kwantyzacją wag: strata maleje, a błąd kwantyzacji zgadza się ze wzorem (dane dla slotu `quantization.error`).
```

#### F8.14 — przykład TinyStories (F)

**Agent · effort:** Codex · high, pod RTX 4090

```text
Zadanie F8.14 (typ F — nowa funkcja, TDD). Szablon: docs/PLAN.md §5.3 — obowiązuje w całości. Przeczytaj też wstęp „Faza F8” w §6, opis F8.14 w §4 (obowiązuje w całości), w docs/STATUS.md D-204, D-226, D-227 i Z-277 oraz AGENTS.md §4.1.
Pod tworzy i zatrzymuje właściciel (D-090). Przed przebiegami odczytaj stan poda przez MCP i uruchom `python scripts/remote_gpu.py check --wait 300`. Trening ponad ok. 5 min uruchamiaj przez `start`.

1. Loader `load_tiny_stories` z testami bez sieci na małym pliku zapisanym w teście i testem `network`. Sumę pliku treningowego policz z pełnego pobrania na podzie (D-204).
2. Tokenizer BPE według §4, z pomiarem treningu i kodowania. Rozmiar modelu wybierz według pomiaru czasu kroku na RTX 4090 tak, żeby trening trwał najwyżej ok. 30 min.
3. Przed treningiem ustal z właścicielem próg L3 (np. 10 próbek, z których co najmniej 8 uznaje za spójne). Potem trening, strata walidacji i próbki z `generate` (top-p) dla promptów z `Evaluation prompts.yaml`.
4. Skrypt `examples/04_tiny_stories.py` w stylu `examples/03_char_gpt.py` i szybki test `slow` przez podproces na małym wycinku danych zapisanym w teście, bez sieci.
STATUS.md: urządzenie, model procesora hosta, wersja kodu, czas, strata i próbki. JSON slotu `transformer.story-samples` tworzy W8, nie to zadanie.
```

#### F8.15 — punkt kontrolny F8 (R)

**Agent · effort:** Claude Code · xhigh, pod RTX 4090

```text
Punkt kontrolny po fazie F8 (zadanie F8.15). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów. Pod RTX 4090 tworzy i zatrzymuje właściciel (AGENTS.md §4.1, D-090).

Kolejność (jak w F7.18): zacznij od pomiaru czasu zestawu CPU na wolnym komputerze. Przed nim wolno tylko odczytać stan poda przez MCP i uruchomić `remote_gpu.py check`.
Po pomiarze napisz właścicielowi krótko, że pomiar CPU się skończył i może korzystać z komputera. Pełnej kontroli nie powtarzaj, jeśli ostatnia przeszła na tym samym kodzie (potwierdź to w STATUS.md).

Dodatkowo:
- sprawdź kryterium fazy F8 (§4): pochodne 2. rzędu wobec torch na losowych grafach z operacji z zakresu planu F8.10, regularyzatory i kary GAN bez `NotImplementedError`, kernele CUDA z zyskiem według planu F8.7, Faster R-CNN i TinyStories na poziomie L3;
- sprawdź, czy K-014, K-021, K-198, K-475, K-644, K-764, K-766, K-767, K-769, K-778, K-852, K-894, K-913, K-928, K-929, K-994, K-995 i nowe K z F8 są zamknięte albo mają zadanie w F9, a D-008, D-009, D-026, D-136 pkt 1, D-176 (dwukierunkowe RNN), D-246 i D-249 wdrożone i opisane;
- na podzie: pełne `pytest -m gpu`, M2 i M3 z kernelami i bez nich, trening Faster R-CNN i ResNet-18 na innym ziarnie niż w testach, czas kroku modeli z F7.18 (ConvNeXt-T, MobileNetV2, ResNeXt-50, ResNet-18). Czasy porównuj tylko na podzie z tym samym procesorem hosta (Z-294), inaczej powtórz punkt odniesienia na kodzie z F7.18;
- sprawdź czasy zestawu CPU `pytest -n 4 --dist loadfile` (limit 120 s, D-230) i zwykłego `pytest`, oba na wolnym komputerze. Gdy zestaw przekroczy 120 s, powtórz go osobno dwa razy i oceń medianę;
- oceń, które opcjonalne przeglądy C pominięto i czy przydział agentów i effortu się sprawdził, zwłaszcza w zadaniach [PLAN] F8.7 i F8.10;
- rozpisz F9 (nowe warstwy i ML) na podstawie szkicu z §4 i backlogu z STATUS.md §7: tabela i sekcja „Faza F9” w §6 z promptami, na końcu punkt kontrolny F9. Zmiana `epsilon` → `eps` wymaga decyzji właściciela przed rozpisaniem;
- ustal z właścicielem, które przebiegi F9 wymagają poda z RTX 4090, i dopisz to do linii „Agent · effort”;
- zaproponuj następny merge `rework` → `main` po F8. Sam go nie wykonuj;
- przypomnij właścicielowi o zadaniach W, które dalej czekają (W1–W8), i o sesjach strony, od których zależą.
Commit po akceptacji: "plan: checkpoint F8".
```

### Dalej

Prompty dla fazy F9 dopisze punkt kontrolny F8.15 (wpis wyżej). Jeśli doszedłeś tutaj, a sekcji „Faza F9”
nie ma — F8.15 nie został wykonany albo nie dokończył zadania.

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
| 2026-12-26 | F7.0a: Z-253. W szkicu F8 małe T+N dla loaderów tekstu: 20 Newsgroups czytane z archiwum, pomiar IMDB i K-913. | Właściciel przyjął Z-253 (D-205). Loader działa poprawnie, a wolne jest tylko pierwsze wywołanie, więc nie blokuje F7. |
| 2026-12-26 | F7.2-C: Z-256 i Z-257. Nowe F7.2a (T+N) między F7.2 a F7.3: `IoU` i `DiceCoefficient` w `Trainer`, `ignore_index` straty jako `int`. Zależność i metryka `IoU` w prompcie F7.11. | Właściciel przyjął obie propozycje (D-209). K-916 to regresja z F7.2, a F7.11 trenuje segmentację przez `Trainer`. |
| 2026-12-27 | F7.3-C: Z-258 i Z-259. Nowe F7.3a (T+N) między F7.3 a F7.4: poprawna średnia `ModelEMA` na GPU, `u` ze `SpectralNorm`, komunikat i docstring, szybsza aktualizacja na CPU. Zależności F7.10, F7.12 i F7.13 od F7.3a. | Właściciel przyjął obie propozycje (D-211). K-918 daje na GPU złą średnią przy domyślnym `decay`, a F7.10 trenuje GPT-2 z `ModelEMA` na podzie. |
| 2026-12-27 | F7.4-C: Z-260–Z-262. F7.8: K-922 (biasy attention poza karą) i K-924 (Swin z `RMSNorm`). F7.9 i F7.9N: K-926 (zwykły kernel w uwadze krzyżowej) i szybsze dekodowanie kernelem przyczynowym. F7.16 i F7.16N: K-923 (LoRA w attention) i K-925 (BitFit). Bez nowych zadań i zmian kolejności. | Właściciel przyjął propozycje przeglądu F7.4-C (D-213). |
| 2026-12-27 | F7.5: Z-263. Nowe F7.5a (T+N) między F7.5 a F7.6: wczytany bufor zachowuje typ modelu (K-927). | Właściciel przyjął Z-263 (D-215). Błąd nie zmienia wartości, ale wspólny zestaw testów zoo ma obejście, którego lepiej nie przenosić na kolejne modele. |
| 2026-12-27 | F7.5a: Z-264. K-928 i K-929 w szkicu F8 jako osobna para commitów w małym T+N dla K-764 i K-852. Bez zmian w F7. | Właściciel przyjął Z-264 (D-216). Oba błędy są drobne i dotyczą rdzenia, a F7.6 ich nie potrzebuje. |
| 2026-12-27 | F7.17 obejmuje naprawę K-931 w `examples/train_clip.py` i test zachowania obu wierszy partii dwóch obrazów. | Właściciel przyjął Z-265 (D-220). Po F7.8 enkoder ViT bez destylacji zwraca tensor. |
| 2026-12-27 | F7.9N: Z-267 i Z-268. Nowe F7.10a (N) po F7.10: krok dekodowania w `Transformer` bez zbędnej maski i pełnej tablicy pozycji. T5 według publikacji zapisane w szkicu F8 jako odłożone. | Właściciel przyjął rekomendacje (D-224). Optymalizacja nie blokuje F7.10, a pełne T5 jest potrzebne dopiero do gotowych wag. |
| 2026-12-27 | F7.9N-C. Dodano pomiar kopiowania prefiksu do F7.10a (Z-271) i dwa zadania T+N po nim. F7.10b obejmuje BERT (Z-269), F7.10c walidację `generate` (Z-270). | Właściciel przyjął Z-269–Z-271 (D-225). Kolejność do F7.10 bez zmian. |
| 2026-12-27 | F7.10, punkt kontrolny w środku F7. Przyjęte Z-272–Z-276. Małe zadania po F7.10 połączone w trzy: F7.10a (optymalizacje: dawne F7.10a, konwolucje grupowe, normalizacje), F7.10b (modele językowe: dawne F7.10b i F7.10c oraz K-938), F7.10c (K-939 i czas zestawu CPU). Poprawione prompty F7.12, F7.13, F7.16, F7.16N i F7.18 oraz wstęp fazy. | Decyzja właściciela (D-226): mniej osobnych sesji. Trening GPT-2 wykazał, że `ModelEMA` nie działa z modelami o jednym stosie, a pomiary, że konwolucje grupowe są nawet 84× wolniejsze, niż mogą być. |
| 2026-12-27 | Szkic F8: przykład `examples/04_tiny_stories.py` (zadanie F, pod RTX 4090) z loaderem TinyStories i tokenizacją BPE. | Właściciel poprosił o przykład modelu, który pisze sensowne zdania (D-227). Próbki z F7.10 mają poprawne słowa i układ, ale zdania bez sensu. |
| 2026-12-27 | Slot strony `transformer.story-samples` z przykładu TinyStories, eksport w W8. | Polecenie właściciela (D-227). |
| 2026-12-27 | Nowe F7.10d (S): kolekcja i start szybkiego zestawu CPU. Limit czasu 150 s do końca tego zadania. | Właściciel przyjął Z-279 (D-229). Markery `slow` z F7.10c nie wystarczyły, bo ok. 36–44 s przebiegu to koszt poza testami. |
| 2026-12-27 | Stały limit szybkiego zestawu CPU: 120 s jako mediana trzech osobnych przebiegów. Poprawione kryterium i wstęp F7, szablon punktu kontrolnego (§5.5) i prompt F7.18, który ocenia też podział długich plików testów. | Właściciel przyjął Z-280 (D-230). Ten sam kod trwa od 113,67 do 147,79 s, więc pojedynczy przebieg nie rozstrzyga. |
| 2026-12-27 | F7.11: Z-281. `size=(H, W)` w `ops.upsample` w szkicu F8 jako osobna para commitów w małym T+N dla rdzenia, z uproszczeniem `_resize` w `deeplab.py`. Dopisek w prompcie F7.18. Bez zmian w F7. | Właściciel przyjął Z-281 (D-231). Zmiana dotyczy rdzenia, a DeepLab działa z lokalną interpolacją i żadne zadanie F7 jej nie potrzebuje. |
| 2026-12-27 | F7.12-C: Z-282 i Z-283. Nowe F7.12a (T+N) między F7.12 a F7.13: test L3 DDPM ze skupiskami (K-944), kontrola zakresu t (K-945) i eksport klas dyfuzji. Zależność F7.18 i W7 od F7.12a. | Właściciel przyjął obie propozycje (D-232). Dotychczasowy test przechodzi także na pierścieniu bez skupisk, a F7.18 i strona korzystają z tego treningu. |
| 2026-12-27 | F7.13N: Z-284. Nowe F7.13a (T+N) między F7.13N-C a F7.14: kary aktywacji w `GAN.step` (K-951), `truncation` i `distribution` w `generate` (K-952). Zależność F7.18 od F7.13a. | Właściciel przyjął Z-284 (D-234). Oba argumenty są dziś po cichu pomijane, a lista kar rośnie w każdym kroku. |
| 2026-12-27 | F7.13N-C: Z-285. F7.13a rozszerzone o K-953 i K-954, docstring kar i przykład wznowienia `GAN`. Zakres naprawy obejmuje też kary w `nn/gans/utils.py`. | Właściciel przyjął Z-285 (D-235). Te same pliki i testy co K-951 i K-952, więc osobne zadanie nie jest potrzebne. |
| 2026-12-27 | F7.13a: Z-286. Nowe F7.13b (T+N) między F7.13a a F7.14: kary aktywacji w precyzji głównej (K-955) i pomiar `Module.named_modules()`. Zależność F7.18 od F7.13b. | Właściciel przyjął Z-286 (D-236). Przy największej skali AMP kara daje NaN i skaler pomija krok, a zbieranie kar spowalnia mały krok GAN o 6–7%. |
| 2026-12-27 | F7.13b: Z-287. Nowe F7.13c (T+N) między F7.13b a F7.14: szybsze `named_parameters()` i `parameters()`. Zależność F7.16 od F7.13c. | Właściciel przyjął Z-287 (D-237). `Trainer` przechodzi drzewo parametrów 3 razy na partię, a F7.16 mierzy krok z zamrożonym trzonem. |
| 2026-12-27 | F7.14-C: Z-288. Nowe F7.14a (T+N) między F7.14 a F7.15: `YOLOLoss` w precyzji głównej (K-961), skrajne i przycięte ramki (K-962, K-964), `Tensor` z `DataLoader` i opis pracy bez `Trainer` (K-963), NaN w wynikach NMS (K-965). F7.15 wymaga F7.14a. | Właściciel przyjął Z-288 (D-240). Skrajne ramki dają NaN albo zerowy gradient, a F7.15 zmienia ten sam plik. |
| 2026-12-27 | F7.15N-C: Z-289. Nowe F7.15a (T+N) między F7.15N a F7.16: `RoIAlign` zgodny z kotwicami (K-970), bez pustych ramek (K-971), położenia próbek poza float16 (K-972), docstringi (K-973), przycinanie do W i H (K-974). Trening Faster R-CNN w F8 wymaga F7.15a. | Właściciel przyjął Z-289 (D-242), także zmianę oczekiwanych wartości w wymienionych testach F7.15. Błędne położenie próbek i puste ramki psułyby trening w F8. |
| 2026-12-28 | F7.16: Z-290. Zakres F7.16N obejmuje też `forward` w `nn/layers/dense.py`, tylko dla dropoutu LoRA (K-980), oraz K-975–K-981 z xfaili F7.16. Bez nowych zadań i zmian kolejności. | Właściciel przyjął Z-290 (D-244). `Dense` używa scalonej wagi z `to_compute()`, które nie zna wejścia, więc bez zmiany warstwy dropout gałęzi BA nie może działać. |
| 2026-12-28 | F7.16N: Z-291. W szkicu F8 zadanie T+N w rdzeniu: pomijanie gradientu zamrożonych wag z zachowaniem kontraktu D-126, po małym T+N dla rdzenia. Prompt F7.18 rozpisuje je zamiast rozstrzygać D-126. F7 bez zmian. | Właściciel przyjął Z-291 (D-246). Pomiar F7.16N: krok krótszy o 18–22% dla GPT-2 z LoRA i o 44–59% dla ResNet-18 z uczoną głowicą. |
| 2026-12-28 | F7.16N-C: Z-292 i Z-293. Nowe F7.16a (T+N) między F7.16N-C a F7.17: LoRA na macierzach `W` w modelach z normami i splotami (K-982), `generate` w modelu po `add_prompt` i błąd zamiast cichego pominięcia promptu (K-983), docstringi odstępstw od publikacji i ról czynników LoRA. | Właściciel przyjął rekomendacje Z-292 i Z-293 (wariant 1, D-247). LoRA na `W` pada dziś na każdym modelu zoo, a `generate` po cichu pomija prompt. |
| 2026-12-28 | F7.18: rozpisana faza F8 „Rdzeń, wydajność i pochodne 2. rzędu” (F8.0–F8.15) w tabeli §4 i §6, z opisami zadań ze szkicu F8. Funkcje z backlogu, które nie wymagają rdzenia, w nowej fazie szkicowej F9 „Nowe warstwy i ML”, portfolio jako F10 (M5 i W9 też w F10). Zakres [PLAN] kerneli CUDA rozstrzygnięty (Z-184, Z-278 w F8.7). Pod RTX 4090 tylko dla F8.7 E, F8.14 i F8.15. Nowe Z-294–Z-297 wpisane do F8.0, F8.4 i podziału faz. Merge `rework` → `main` po F7 zaproponowany. | Punkt kontrolny F7, właściciel przyjął wszystkie rekomendacje (D-249). Szkic F8 miał ok. 22 wpisy z funkcjami z backlogu, więc podzielono go według zależności od rdzenia. Zestaw CPU przekroczył limit (mediana 122,85 s), a sonda bezczynności wykluczyła podział plików, stąd marker `slow` w F8.0. |
