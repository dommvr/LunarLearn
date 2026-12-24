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

Zadania faz szkicowych (F6–F9) dostaną agenta i effort przy rozpisywaniu w punkcie kontrolnym (R).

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

Merge `rework` → `main` po M1 wykonano w F2.9, po M3 w F3.14, a po F3 po F3.27 (`f2c9647`), wszystkie na polecenie właściciela (D-078). Merge po F4 jest przewidziane po F5.2 i F5.2-C, żeby `main` nie dostał K-656 (D-141). Następne merge proponuje punkt kontrolny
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
K-581–K-593 i wyniki sondy opisuje STATUS.md („Punkt kontrolny F3”, §6).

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
| F5.1 | T+N | `core/tensor/ops.py`: hook etykiet w `nll_loss`, listy i tablice jako osie redukcji i przesunięcia `roll` (Z-181, Z-182) | ten sam wynik i gradient co dla krotki, torch | K-653, K-654, K-655 | Codex · xhigh, C: Claude Code · high |
| F5.2 | T+N | Zaległości F4 w `Trainer`: losowanie wag leniwych warstw, scheduler przypisany po utworzeniu `Trainer`, `GradientProcessor` z modelem na CPU i GPU, kara w zagnieżdżonym `checkpoint` (Z-160), przykład 02 (Z-183) | niezależność losowań, pętla torch, przebieg z jawną inicjalizacją | K-647, K-656, K-657 | Codex · xhigh, C: Claude Code · high (razem z zaległym F4.8a-C) |
| F5.3 | T, N | Kontrakt D-139 w `ml/base.py` i `preprocessing` | `sklearn.preprocessing`, `sklearn.impute`, `sklearn.metrics` | K-658, K-659, K-660 | Codex · high, C: Claude Code · high |
| F5.4 | T, N | `linear`: pięć estymatorów, AMP w `LogisticRegression` (Z-051) | `sklearn.linear_model` | K-426, K-661, K-662, K-663 | Codex · high, C: Claude Code · high |
| F5.5 | T, N | `tree`: podziały, `sample_weight`, `max_features` na podział, predykcja bez pętli po próbkach | `sklearn.tree` | K-664, K-665 | Codex · high, C: Claude Code · high |
| F5.6 | T, N | `ensemble`: lasy, AdaBoost, gradient boosting | `sklearn.ensemble`, wzory SAMME i AdaBoost.R2 | K-666, K-667, K-668, K-669 | Codex · high, C: Claude Code · high |
| F5.7 | T, N | `svm`, `naive_bayes`, `neighbors` | `sklearn.svm`, `sklearn.naive_bayes`, `sklearn.neighbors` | K-670, K-671 (KNN) | Codex · high, C: Claude Code · high (opcjonalny) |
| F5.8 | T, N | `cluster`, `decomp` | `sklearn.cluster`, `sklearn.mixture`, `sklearn.decomposition`, `LinearDiscriminantAnalysis` | K-224, K-671 (`KMeans`), K-672, K-673 | Codex · high, C: Claude Code · high |
| F5.9 | T+N | `recommender`: SGD na mini-partiach | pętla NumPy w float64 | K-674 | Codex · high, C: Claude Code · high (opcjonalny) |
| F5.10 | R | Punkt kontrolny F5 i M4 → rozpisanie F6 | | | Claude Code · xhigh |

**Zależności:** F5.0 pierwsze (krótszy STATUS.md i szybszy `pytest`). F5.1 i F5.2 nie zależą od siebie ani od `ml/`, ale idą przed nim, bo zamykają F4. Po F5.2 i F5.2-C właściciel decyduje o merge
`rework` → `main` (D-141). F5.3 → wszystkie dalsze (wspólne kontrole wejścia i `_encode_labels`). F5.5 → F5.6 (`sample_weight` i `max_features` drzew). F5.4, F5.7, F5.8 i F5.9 zależą tylko od F5.3.

**Kryterium ukończenia fazy (M4):** każdy estymator z `ml/` ma testy wobec scikit-learn albo wzoru z publikacji i spełnia D-139 na CPU i GPU. K z tabeli są zamknięte, a `ml/` ma w STATUS.md §3
co najmniej L2. Domyślny `pytest` mieści się w 2 min.

### F6 — Dane  *(szkic)*

`data/dataloader` (collate, splity vs `sklearn.model_selection`), `data/datasets` (testy `network`,
checksumy, cache), `data/augmentation` (właściwości: kształty, zakresy, determinizm z seedem, odwracalność
gdzie ma sens), `data/synthetic` (kształty, seedy, porównanie z `sklearn.datasets.make_*` gdzie analogiczne).
W `data/datasets` dodać wspólne testy tabelaryczne pozostałych loaderów korzystających z `ArrayDataset` i `_maybe_shuffle` (Z-059, K-276).
Na lokalnych danych sprawdzić `as_dataset=True`, powtarzalność tasowania przy stałym `random_state` i zachowanie par X/y na CPU i GPU.
K-442: `load_cifar10` i `load_cifar100` przy niezgodnym MD5 wołają `_download` bez `expected_md5`, więc uszkodzony plik w cache zostaje.
Przekazać oczekiwane MD5. Testy lokalne (bez sieci, `urlopen` podmienione): uszkodzony cache wymusza pobranie, a niepoprawna suma pobranego
pliku daje `RuntimeError` przed rozpakowaniem i nie nadpisuje cache (Z-077).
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
Zmiany API z D-103: `InceptionV1Block(kernel_5x5=5)` (zoo podaje 3) oraz `ceil_mode=False` w `MaxPool2D` i `AveragePool2D` jak w PyTorch.
W tym samym zadaniu K-504: docstring `InceptionV2Block` podaje max pool jako odstępstwo od average pooling z Inception-v3 i torchvision.
Test: `ceil_mode` wobec torch (wynik i gradient, różne n, k, s i padding, `AveragePool2D` z paddingiem), `kernel_5x5=3` wobec torch, konstrukcja
i forward GoogLeNet, liczba parametrów 6 624 904 (1000 klas), kształty map po każdym poolingu jak w torchvision dla wejścia 224×224.
K-304: `RegNetBlock` gubi stan `shortcut` wczytany przed pierwszym forwardem.
Maska przyczynowa w kernelu GPT-2 i LLaMA (Z-165): przy zadaniu zoo NLP `CausalScaledDotProductAttention`
(`nn/transformer/attention/causal_scaled_dot_product_attention.py:16`) bierze maskę z bufora F4.10b zamiast budować `ops.tril(ops.ones((T, S)), k=start_pos)`
w każdej warstwie i każdym forwardzie. Dla dowolnych T, S i `start_pos` jest to wycinek `make_causal_mask(max(S, start_pos + T))[..., start_pos:start_pos + T, :S]`.
Maska jest wspólna, więc kernel jej nie modyfikuje. Test: wynik i gradient bez zmian dla T = S, T ≠ S i `start_pos` > 0 (cache KV), na CPU i GPU.
Pomiar kroku małego GPT-2 przed i po, bo M1–M3 tego kernela nie używają.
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

Backlog z STATUS.md §7, każda funkcja jako zadanie F (TDD). Na końcu: pochodne 2. rzędu (K-014) →
odmrożenie regularyzatorów, także `Contractive` (reszta K-398, D-127, podpis `activity_loss` z D-136 pkt 7: K-644, Z-161); kwantyzacja (odmrożenie, K-021).
Razem z D-008: pełna obsługa kar aktywacji wewnątrz segmentu `checkpoint` (D-136 pkt 1, wariant (b) z Z-157). Rekalkulacja dodaje gradient kary
do gradientu segmentu zamiast odkładać karę na listę, co wymaga zmiany `checkpoint`. Do tego czasu taka kara daje `NotImplementedError` (F4.9a).
Optymalizacje z pomiaru F4.10 (D-137 pkt 2, poz. 1–7) wykonują F4.10b–F4.10e jeszcze w F4 (D-138). W F8 zostaje D-126 (pomijanie gradientu zamrożonych wag,
M1–M3 nie mają zamrożonych parametrów, więc decyduje pomiar z F7, Z-184) oraz zadanie [PLAN] kerneli CUDA poniżej, z wyborem operacji według pomiaru po F4.10e. Każdy krok mierzy
`scripts/benchmark.py` przed i po: te same kształty, `--profile`, a na podzie `nsys`.
Do tego Z-180: `LAMB` i `AdaNorm` bez odczytu hosta na parametr. Warunki na normach (`w_norm > 0 and u_norm > 0`, `0 < norm < ema_norm`) to na RTX 4090 ok. 27% kroku przy 200 parametrach po 4k (6,6 z 26 ms i 6,5 z 24 ms, F4.10g).
Współczynnik liczyć na urządzeniu (`xp.where`), z tym samym wynikiem przy normie zero i na CPU. Zysk będzie mniejszy niż 27%, bo dochodzą małe kernele, a M1–M3 nie używają tych klas, więc o wdrożeniu decyduje pomiar kroku przed i po.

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
w nowym czacie autora albo wpis K w STATUS.md. Brakujące testy przegląd dopisuje sam (D-076).

Prompty dla kolejnej fazy dopisuje tu jej poprzedzający punkt kontrolny R (szablon §5.5); nowe zadanie dodane
między punktami kontrolnymi (decyzja właściciela, przyjęta propozycja Z) dostaje wpis w odpowiednim miejscu kolejki.

Prompty zamkniętych faz: F0 i F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`, F3 w `docs/archive/F3.md`.

### Faza F4

Wspólne dla promptów tej fazy:
- Kontrakty fazy są decyzjami właściciela: D-123 (zapis i odczyt stanu), D-124 (callbacki), D-125 (metryki), D-126 (zamrażanie), D-127 (regularyzatory aktywacji),
  STATUS.md §4. Nie projektuj ich od nowa. Jeśli kod lub test wymaga odstępstwa, zatrzymaj się i opisz warianty.
- Sonda F3.27 uruchomiła każdą część F4 na CPU i GTX 1060 i porównała ją z wyrocznią („Punkt kontrolny F3” w STATUS.md). K wymienione w promptach są potwierdzone
  uruchomieniem, chyba że wpis mówi „z lektury”. Nie uruchamiają punktu 5 szablonu §5.1. Zatrzymaj się dopiero przy nowej przyczynie, której prompt nie wymienia.
- Błędy często zasłaniają się kolejno. Zasłonięte przypadki sprawdź na kopii pakietu poza repo z tymczasową poprawką. W xfail podaj K, które
  zatrzymuje test jako pierwsze, a w komentarzu następne.
- Domyślny `pytest` ma zostać poniżej 2 min (po F3.27 ok. 91 s). Testy tabelaryczne po 23 optymalizatorach, 22 schedulerach i 26 metrykach: małe kształty, 2–3 kroki.
  Przypadek dłuższy niż ok. 2 s oznacz `slow`. Pliki w testach zapisuj tylko w `tmp_path`.
- Testy `gpu` w float32: wynik jak na CPU, a dane i stan po odczycie na urządzeniu obiektu docelowego. Testy pamięci i słabych referencji sprawdzaj po `backward`
  albo w `no_grad()` (D-091).
- Każde T kończy kontrola czułości (§5.1 pkt 4a). Prompt podaje zmiany, które muszą dać porażkę. W raporcie i STATUS.md podaj listę
  zepsutych wersji i testów, które je wykryły.
- Na końcu N uruchom `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`, a także testy `slow` z `gpu` ze swojego zakresu (D-094).
  Uzupełnij angielskie docstringi naprawianych klas. Nowe zachowanie publicznego API dopisz do decyzji, którą wdrażasz.
- Zadanie T+N to jedna sesja i dwa commity z tym samym numerem: najpierw testy bez zmian w kodzie biblioteki, potem naprawa.

#### F4.0 — archiwum F3 (S)

**Agent · effort:** Codex · medium

```text
Zadanie F4.0 (typ S — porządki w dokumentacji). Z-130. Nie zmieniaj kodu biblioteki, testów ani skryptów.

Po merge po F3 (`f2c9647`, D-078) przenieś zamknięte wpisy F3 bez zmian do nowego pliku docs/archive/F3.md, tak jak commit 8e6d5fe
zrobił to dla F2 (Z-063). Agent czyta STATUS.md na starcie każdego zadania. Ma on ok. 3800 linii, z czego ok. 3000 to zamknięta historia F3.
PLAN.md ma ok. 2500 linii promptów F3.

1. Przeczytaj docs/archive/F2.md (wstęp i nagłówki `##`) oraz `git show 8e6d5fe --stat`. docs/archive/F3.md ma ten sam układ:
   tytuł „# Archiwum fazy F3”, wstęp (wpisy przeniesione bez zmian po punkcie kontrolnym F3.27, Z-130; nie trzeba go czytać na starcie;
   zajrzyj, gdy prompt albo wpis odsyła do zamkniętego K, Z lub zadania z F3), potem cztery sekcje:
   - „## STATUS.md §1 — weryfikacje i przeglądy”: wszystkie sekcje `###` z §1 od „F3.26a — …” do „F3.1 — testy zwalniania grafu i checkpointingu”,
     w obecnej kolejności, także F3.6 (M2), F3.13 (M3) i F3.14a–F3.14d. W STATUS.md §1 zostają: tabela na górze, „Punkt kontrolny F3 (F3.27)”,
     „Punkt kontrolny F3.14” (K-421, D-091), „Środowisko F0.1”, „Środowisko zdalnego GPU”, „Punkt kontrolny F1.11”, „Punkt kontrolny F2.9”
     i „Kamienie milowe”;
   - „## STATUS.md §6 — naprawione problemy”: nagłówek tabeli i wszystkie wiersze ze statusem `naprawione (…)` albo `zamknięte`, w obecnej
     kolejności. Wiersze `otwarte`, `częściowo naprawione` i `zamrożone` zostają;
   - „## STATUS.md §8 — rozpatrzone propozycje”: nagłówek tabeli i wiersze Z o statusie innym niż `otwarta`, których zadanie jest już wykonane
     albo które odrzucono. Zostają w STATUS.md: `otwarta`, Z-130 i Z, których status wskazuje zadanie jeszcze niewykonane (F4.x, szkice F5–F9, W),
     np. Z-081, Z-087, Z-095, Z-126, Z-128. W razie wątpliwości wiersz zostaje;
   - „## PLAN.md §6 — prompty”: cała sekcja „### Faza F3” z PLAN.md §6, od nagłówka do linii przed „### Faza F4”.
2. Wpisy przenoś bajt w bajt: bez redakcji, skracania i zmiany numerów. Dziennik decyzji (§4), tabele §3 i §4 w PLAN.md oraz §7 PLAN.md zostają.
3. Zaktualizuj odesłania:
   - „Prompty zamkniętych faz” w PLAN.md §6 oraz „Zamknięte wpisy” w STATUS.md §6 i §8: dopisz „F3 w `docs/archive/F3.md`”;
   - AGENTS.md §2: punkt o `docs/archive/F0-F1.md` i `docs/archive/F2.md` obejmuje też `docs/archive/F3.md` (F0–F3);
   - odesłania w pozostałej części STATUS.md i PLAN.md do przeniesionych sekcji (np. kamienie milowe M2 i M3 → F3.6 i F3.13, wpisy K
     z „patrz Przegląd F3.xN-C”). Wyszukaj je, np. `grep -n "Przegląd F3\|„F3\." docs/STATUS.md docs/PLAN.md`, i dopisz „(docs/archive/F3.md)”
     tylko tam, gdzie odesłanie przestało działać.
4. Weryfikacja przed commitem (skrypt w katalogu tymczasowym, poza repo):
   - każda usunięta z STATUS.md i PLAN.md linia (`git diff`) występuje w docs/archive/F3.md tyle samo razy; jedyne linie bez pary to wstęp
     archiwum, nagłówki `##` i zmienione odesłania z pkt 3;
   - w PLAN.md i docs/archive/F3.md liczba linii z ``` jest parzysta; nagłówki „### Faza F4”, „### Dalej” i §7 są na miejscu;
   - `git diff --stat` pokazuje tylko AGENTS.md, docs/STATUS.md, docs/PLAN.md i docs/archive/F3.md.
   Podaj w raporcie liczby linii STATUS.md i PLAN.md przed i po.
5. STATUS.md: w §1 krótka sekcja „### F4.0 — archiwum F3” (2–4 linie: co przeniesiono, liczby linii przed i po) nad „Punkt kontrolny F3 (F3.27)”,
   „Następne zadanie” → F4.1, Z-130 → `wykonana (F4.0)`. Uruchom `pytest` i `ruff check lunarlearn tests` (AGENTS.md §7); wynik ma być
   taki jak w F3.27 (7556 passed, ruff 56), bo kod się nie zmienia.
6. Commit: "F4.0: archive closed F3 entries" z uzasadnieniem (Z-130, długość STATUS.md czytanego na starcie każdego zadania).
```

#### F4.1 — stan modułów: ścisły odczyt, cykle i kształty (T)

**Agent · effort:** Codex · high

```text
Zadanie F4.1 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Zakres: zapis i odczyt stanu modułów — lunarlearn/nn/module.py, nn/container.py, nn/layers/base_layer.py, core/tensor/parameter.py i core/tensor/tensor.py
(`load_state_dict`) oraz wspólna waga w nn/transformer/transformer.py → tests/nn/test_module_state.py (nowy), tests/core/tensor/test_parameter.py
i tests/core/tensor/test_tensor.py.
Wyrocznia: `torch.nn.Module.load_state_dict` (`strict=True` i `strict=False`) na odpowiadających modelach, wyjścia modelu po odczycie, D-065 i D-123.
Przeczytaj w docs/STATUS.md D-065, D-123, K-302, K-305, K-328, K-447, K-471 i K-592 oraz „Punkt kontrolny F3”.

1. K-592 (D-123): brakujący parametr (`b` w `Dense`), brakujący bufor (`running_var` w BatchNorm), brakująca warstwa w `Sequential` i `ModuleList`, nadmiarowy klucz
   parametru, pola ustawień i całej warstwy dają przy `strict=True` `KeyError` z pełnymi ścieżkami wszystkich różnic naraz (np. `0.b`, `3`).
   Brak pola ustawień (`training`, `lr_scale`, `frozen`, …) zostawia wartość bieżącą bez błędu. `strict=False` wczytuje część wspólną i zwraca
   `(missing_keys, unexpected_keys)`. Torch wczytuje wtedy te same parametry odpowiadającego modelu. Udany odczyt zwraca dwie puste listy.
   Po błędzie wagi, bufory i ustawienia modelu są bez zmian. `_type` innej klasy daje błąd ze ścieżką.
2. K-447: niezgodny kształt daje `ValueError` z nazwą parametru i oboma kształtami, także przy `strict=False` (jak torch): stara waga LayerNorm (1, 3, 4)
   przy nowej (4,), stan (4,) przy wadze (3, 4) (dziś cicho rozgłaszany), bias `Dense` (1,) przy (3,) i `master_grad` innego kształtu.
   Stan odłożony do pierwszego forwardu: ten sam błąd przy inicjalizacji, z nazwą parametru. `Tensor.load_state_dict` i `Parameter.load_state_dict` wprost: ten sam komunikat.
3. K-305: warstwa z jednym parametrem z `__init__` i drugim tworzonym leniwie (zdefiniuj ją w teście) wczytuje stan obu przed pierwszym forwardem
   i daje wyjście modelu źródłowego.
4. K-328: stary stan `Dropout` z `keep_prob` przy `strict=True` daje `KeyError`. Przy `strict=False` klucz trafia do `unexpected_keys` i nie wraca w ponownym
   `state_dict()` ani przed `initialize()`, ani po nim.
5. K-302 (D-065): dziecko z referencją do rodzica (wprost, w liście, w `Sequential` i `ModuleList`): `state_dict()` bez `RecursionError`. Wczytanie do drugiego
   modelu daje te same wyjścia, a jego referencje wskazują na jego własne moduły. Moduł współdzielony bez cyklu nadal zapisuje się pod każdą ścieżką.
6. K-471 (D-123): stan `Transformer` ze wspólną wagą, w którym kopie pod `enc_embedding`, `dec_embedding` i `linear` się różnią, daje `ValueError` z obiema ścieżkami,
   tak samo dla świeżego i dla już uruchomionego modelu. Spójne kopie wczytują się jak dziś.
7. Cykl zapis → odczyt modeli z F3: CNN z przykładu 02, mały `Transformer` decoder-only jak w przykładzie 03, LSTM, BatchNorm z wartościami bieżącymi i `WeightNorm`
   na `Dense`. Nowy, niezainicjalizowany model daje te same wyjścia od pierwszego forwardu, na CPU i z markerem `gpu` (stan z GPU do modelu na CPU i odwrotnie).
Kontrola czułości: odczyt bez kontroli brakujących kluczy, bez kontroli nadmiarowych i bez porównania kształtów (każde osobno), kontrola kształtu tylko dla `master_data`,
błąd przy pierwszej różnicy zamiast listy wszystkich, zapis przed kontrolą (model zmieniony po błędzie), wyłączone pamiętanie odwiedzonych modułów,
wybór pierwszej kopii wspólnej wagi bez porównania.
```

#### F4.1N — naprawa stanu modułów

**Agent · effort:** Codex · xhigh

```text
Zadanie F4.1N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Napraw: K-302, K-305, K-328, K-447, K-471 i K-592 oraz wszystkie xfaile dodane w F4.1. Kontrakt: D-065, D-123 i prompt F4.1.
Zakres zmian: lunarlearn/nn/module.py, nn/container.py, nn/layers/base_layer.py, core/tensor/parameter.py, core/tensor/tensor.py, nn/transformer/transformer.py
oraz klasy z własnym `load_state_dict`, które trzeba dopasować do `strict` (wypisz je w opisie commita).
- Najpierw jedno przejście kontrolne po całym stanie (brakujące i nadmiarowe ścieżki, kształty, `_type`, spójność kopii wspólnej wagi), dopiero potem zapis.
- Odwiedzone moduły pamiętaj po `id`, jak `parameters()`, `repr` i `Stateful.to()` (D-065).
- K-305: warstwa, której część wag powstaje leniwie, nie uchodzi za zainicjalizowaną, dopóki nie ma wszystkich wag. Stan odłożony sprawdzaj przy inicjalizacji.
- K-447: kształt sprawdzaj przed przypisaniem w `Tensor.load_state_dict` i `Parameter.load_state_dict` (dane, gradient, master), komunikat z nazwą parametru
  przekazaną przez moduł.
- Z-128: usuń nieużywaną inicjalizację `self.skip_grad = False` w `Tensor.__init__` (core/tensor/tensor.py:182). Przedtem `grep skip_grad` w `lunarlearn/`
  (poza `tekst.txt`), `tests/` i `examples/`. Jeśli coś ją czyta, zostaw i opisz to w raporcie.
- Argument `strict` i zwracana para list to zmiana publicznego API: opisz ją w docstringu `Module.load_state_dict` i dopisz wdrożenie do D-123.
Jeśli istniejący test F1–F3 wczytuje stan z brakującym albo nadmiarowym kluczem i pada przez `strict=True`, nie zmieniaj go: zatrzymaj się i opisz przypadek.
```

##### F4.1N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F4.1 (testy) i F4.1N (naprawa) na gałęzi rework: ścisły odczyt stanu modułów. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F4.1:"` i `git log --oneline --grep="^F4.1N:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe modele z warstw F3 (konwolucje, normalizacje, rekurencyjne, uwaga, ResBlocki, wrappery `WeightNorm` i `SpectralNorm`): usunięcie albo dodanie losowego klucza
   i zmiana losowego kształtu zawsze dają błąd ze ścieżką, a model zostaje bez zmian.
2. `strict=False` wczytuje te same parametry co torch na odpowiadających modelach `Sequential`.
3. Stan odłożony: wczytanie przed pierwszym forwardem, potem forward z innym rozmiarem partii i, gdzie ma to sens, inną długością sekwencji.
4. Czy coś w bibliotece (LRFinder, `CheckpointBlock`, `SharedBlock`, `Stateful.to`, wrappery normalizacji) polegało na cichym przyjmowaniu kluczy?
5. Z-128: `skip_grad` usunięte tylko w `Tensor.__init__`, a wynik `grep` jest w raporcie F4.1N.
```

#### F4.1a — nadmiarowe klucze w warstwach bez własnej inicjalizacji (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F4.1a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6
oraz w docs/STATUS.md D-123, K-328, K-594 i „Przegląd F4.1N-C”.
Zakres testów: tests/nn/test_module_state.py. Zakres naprawy: lunarlearn/nn/layers/base_layer.py. Inne pliki biblioteki tylko wtedy, gdy bez nich nie da się
spełnić kontraktu. Wtedy wypisz je w opisie commita.

K-594: warstwa, której klasa definiuje `initialize`, ale forward go nie wywołuje, na zawsze ma `_awaiting_initialization()`. Nadmiarowy klucz z tablicą albo
stanem modułu trafia wtedy do `_pending_state`. Przy `strict=True` nie ma błędu, przy `strict=False` klucza brak w `unexpected_keys`, a każdy `state_dict()`
zapisuje go ponownie.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K-594.
1. Warstwy: `ReLU`, `Flatten`, `Activation`, `Dropout`, `PositionalEncoding` (sinusoidalne i rotary w małym `Transformer`), `ScaledDotProductAttention`
   (dziecko `MultiHeadAttention`), `CheckpointBlock`, `RNN`, `GRU`, `LSTM` i `ConvLSTM`, każda w modelu z warstwą `Dense`, żeby ścieżka miała prefiks.
   Po forwardzie dopisz pod ścieżką warstwy klucz z tablicą i osobno klucz ze stanem modułu (`Dense(2).state_dict()` po forwardzie):
   - `strict=True` daje `KeyError` z pełną ścieżką, a model zostaje bez zmian;
   - `strict=False` zwraca klucz w `unexpected_keys`, a ani ponowny `state_dict()`, ani `state_dict()` po kolejnym forwardzie go nie zawiera.
2. Ten sam stan wczytany przed pierwszym forwardem (D-123: stan odłożony jest sprawdzany przy inicjalizacji):
   - `strict=True` daje `KeyError` z pełną ścieżką najpóźniej przy pierwszym forwardzie, model zostaje bez zmian, a ponowny forward znów daje błąd;
   - `strict=False` nie zostawia klucza w `state_dict()` po pierwszym forwardzie, a wyjście jest takie jak w modelu źródłowym.
3. Bez regresji: leniwe `Dense`, `_Affine` (K-305) i `LSTM` wczytane przed pierwszym forwardem nadal dostają odłożone wagi. Dla wszystkich warstw modeli z pkt 1
   `is_initialized()` po forwardzie daje to samo co dziś, bo korzysta z niej LRFinder.
Ograniczenie D-123: w warstwie, która jeszcze nigdy nie działała (np. `cross_attn` dekodera bez cross-attention), nadmiarowej tablicy nie da się odróżnić
od przyszłej wagi, więc zostaje odłożona. Opisz to w docstringu, nie testuj jako błędu.
Kontrola czułości: odłożenie każdego nieznanego klucza w warstwie bez wag (dzisiejszy kod), kontrola stanu odłożonego tylko w `initialize`, kontrola bez
prefiksu ścieżki z modelu, ponowny zapis odłożonego klucza po forwardzie.

COMMIT 2 — naprawa.
- Warstwa przestaje czekać na inicjalizację po pierwszym udanym forwardzie albo `initialize`. Stan odłożony, którego do tego momentu nikt nie użył, jest wtedy
  sprawdzany jak przy inicjalizacji (`strict` z odczytu, ścieżka z modelu). Po błędzie model zostaje bez zmian, a stan odłożony pozostaje do kolejnej próby.
- Wybierz miejsce w `BaseLayer` (np. `__call__`), które nie wymaga zmian w `forward` poszczególnych warstw. Jeśli trzeba zmienić forward wielu warstw albo kontrakt
  D-123, zatrzymaj się i opisz warianty.
- Uzupełnij docstringi `BaseLayer.is_initialized` i `apply_pending_state_if_any`. Wdrożenie dopisz do D-123.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`.
```

##### F4.1a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.1a na gałęzi rework: nadmiarowe klucze w warstwach bez własnej inicjalizacji (K-594). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.1a. Zakres: commity z `git log --oneline --grep="^F4.1a:"`.

Oprócz punktów szablonu sprawdź:
1. Powtórz sondę losowych mutacji stanu z przeglądu F4.1N-C (30 modeli z warstw F3, oba tryby, model przed pierwszym forwardem i po nim).
   Nie może zostać żaden przypadek K-594.
2. `strict=False` wobec torch na modelach `Sequential` z warstwami bez wag: te same `unexpected_keys`.
3. LRFinder, `CheckpointBlock` i stanowe RNN po zmianie: ten sam przebieg i ten sam stan co przed nią.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.2 — stan kar złożonych, `History`, serializacja i `GradsLogger` (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.2 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F4” w §6 i w docs/STATUS.md D-123, K-234, K-574, K-588, K-595 i „Przegląd F4.1N-C”.
Zakres testów: tests/nn/regularizers/test_regularizers.py, tests/utils/loggers/test_history.py, tests/utils/loggers/test_grads_logger.py (nowy)
i tests/utils/test_serialization.py.
Zakres naprawy: lunarlearn/nn/regularizers/base_regularizer.py (oraz `state_dict` kar złożonych, jeśli mają własne), utils/loggers/history.py,
utils/loggers/grads_logger.py i utils/serialization.py, a dla K-595 nn/module.py (`_StateLoad`) i core/tensor/parameter.py tylko w zakresie kontroli stanu kary.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K.
1. K-574 (Z-126): stan ElasticNet i kompozytu L1 + (L2 + GroupLasso) z λ = 0,17 i 0,34 wczytany do kar o tych samych składowych z λ = 0,01 i 0,02 odtwarza λ
   i wartość kary (wzór w torch). Stan prostej kary (L1, L2, GroupLasso) zachowuje dotychczasowy płaski format. Inna struktura składowych daje `ValueError`
   ze ścieżką składowej (D-123).
   K-595: ta sama niezgodność przy karze przypiętej do `1.W` i przy regularyzatorze warstwy 1 w `Sequential(Dense(3), Dense(2))`, ze zmienioną wagą `0.W`
   w tym samym stanie, daje `ValueError` ze ścieżką kary, a cały model, także `0.W`, zostaje bez zmian. Oznacz xfail z K-574, a w komentarzu dopisz K-595.
2. K-588: `History.to_csv`, gdy późniejszy rekord ma nowy klucz (`val_loss` od epoki 2, `scale` tylko z AMP): kolumny to suma kluczy w kolejności pierwszego
   wystąpienia, a brak wartości to puste pole. Odczyt przez moduł `csv` z biblioteki standardowej.
3. Odczyt historii: nowe metody klasy `History.from_json(path)` i `History.from_csv(path)` odtwarzają rekordy z `to_json` i `to_csv` (liczby jako float,
   puste pola jako None), także historię `Trainer` po dwóch `train()` z walidacją w drugim. `get_config` i `from_config` dalej dają ten sam wynik.
4. `History.plot` bez matplotlib daje `ImportError` z poleceniem instalacji. Z atrapą `matplotlib.pyplot` w `sys.modules` (monkeypatch) rysuje podane klucze,
   pomija klucze bez danych, a `save` woła `savefig` ze ścieżką. Nie instaluj matplotlib.
5. K-234: `serialize_value` → `json.dumps` → `json.loads` → `deserialize_value` odtwarza liczbę zespoloną, tablicę zespoloną (CPU i `gpu`), skalary NumPy
   (`np.float32`, `np.int64`, `np.bool_`) oraz zagnieżdżone listy i słowniki. Tablice wracają jako listy, jak dziś.
6. `GradsLogger.add` po kilku krokach treningu małego modelu (CPU i `gpu`): statystyki na parametr i globalne (średnia, odchylenie, norma, stosunek grad/waga)
   równe policzonym w NumPy z `param.grad` i wag, w trybach `epoch` i `batch` z `grad_log_every`. `to_json` i `to_csv` w `tmp_path`, autozapis synchroniczny
   i asynchroniczny (poczekaj na wątek).
Kontrola czułości: λ składowej pominięte w stanie, kontrola struktury kary dopiero w fazie zapisu (model zmieniony po błędzie), kolumny CSV z pierwszego rekordu, pole puste zapisane jako 0, część urojona odrzucona, statystyka gradientu
z poprzedniego kroku, norma zamiast średniej.

COMMIT 2 — naprawa.
- K-574: `BaseRegularizer.state_dict` i `load_state_dict` zapisują składowe kar złożonych jako stan zagnieżdżony pod nazwami składowych. Prosta kara zostaje
  w płaskim formacie, a stary płaski stan kary złożonej (sam `combine_mode`) wczytuje się bez błędu.
- K-595: stan kary przypiętej do parametru albo warstwy jest sprawdzany w fazie kontroli `_StateLoad`, przed zapisem (np. `_plan_load` jak w `WeightNorm`
  i `SpectralNorm`), a zapisywany dopiero w fazie zapisu. Optymalizator i scheduler parametru należą do F4.3.
- K-588 i odczyt historii: kolumny CSV jako suma kluczy. `from_json` i `from_csv` korzystają z `from_config` tam, gdzie się da.
- K-234: liczba zespolona jako słownik ze znacznikiem (np. `{"__complex__": [re, im]}`), odtwarzany w `deserialize_value`.
- `GradsLogger`: popraw tylko to, co wykażą testy, i zapisz to w opisie commita.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Nowe metody `History` dopisz do D-123.
```

##### F4.2-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.2 na gałęzi rework: stan kar złożonych, `History`, serializacja i `GradsLogger`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.2. Zakres: commity z `git log --oneline --grep="^F4.2:"`.

Oprócz punktów szablonu sprawdź:
1. Stan losowych kompozytów kar (zagnieżdżenie 1–3, każda prosta kara, KL) po zapisie i odczycie do kary z innymi λ: wartość i gradient kary jak w źródle.
2. Historia z losowymi brakami kluczy w cyklu JSON i CSV oraz historia z AMP (`scale`) i walidacją tylko w części epok.
3. Błąd w stanie kary dowolnej warstwy losowego modelu nie zmienia modelu (K-595), w obu trybach `strict`.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.3 — zapis i wznowienie treningu [PLAN]

Plan powstaje w `docs/plans/F4.3.md`. Sesje E wykonuje Codex z effortem z pliku planu. Po każdej sesji przegląd F4.3-C.

##### F4.3-P — plan

**Agent · effort:** Claude Code (Opus) w plan mode · xhigh

```text
Zadanie F4.3 — etap P (planowanie, [PLAN]). Pracujesz w trybie planowania: nie zmieniaj kodu ani testów.
Szablon: docs/PLAN.md §5.7. Przeczytaj docs/STATUS.md (D-058, D-064, D-069, D-075, D-123, D-124; K-272, K-595; „Punkt kontrolny F3”, wpisy F4.1, F4.1N, przegląd F4.1N-C i F4.2),
opis F4.3 w docs/PLAN.md §4, wstęp „Faza F4” w §6, AGENTS.md §8 i docs/plans/README.md.
Cel: trening zapisany do pliku po dowolnej epoce i wczytany w nowym procesie daje te same wagi, historię, LR i skalę AMP co trening bez przerwy.

Plan ma zawierać:
- K-272: stan wszystkich 23 optymalizatorów z kluczami z `named_parameters()` modelu (D-123). Także stan zagnieżdżony (wolne wagi Lookahead w Ranger i Ranger21, EMA,
  prekondycjonery Shampoo, estymaty Sophii, `AdaBound.initial_lr`), optymalizator przypięty do parametru i do warstwy (`Parameter.optimizer`) oraz scheduler optymalizatora.
  Dziś `state_dict()` głęboko kopiuje słownik z kluczami `Parameter`. Wybierz, skąd optymalizator zna nazwy (np. argument `model` albo nazwy w deskryptorach
  `parameters(with_layer=True)`), i podaj odrzucone warianty.
- Format pliku według D-123: jeden `.npz` bez pickle, tablice pod ścieżkami, struktura i skalary w JSON. Publiczne funkcje zapisu i odczytu (np. `lunarlearn.save(obj, path)`
  i `lunarlearn.load(path)` albo metody) i miejsce kodu (np. `utils/checkpoint.py`). Zapis z GPU, odczyt na CPU i odwrotnie.
- `Trainer.state_dict()` i `load_state_dict()`: model, optymalizator, `SchedulerManager`, `trained_epochs`, `trained_steps` (D-075), historia (`get_config` z F4.2),
  skaler AMP (`amp.STATE.scaler`), stan RNG NumPy i CuPy (wzorzec w `core/tensor/utils.py`, `checkpoint`) i opcje gradientów. Wznowienie między epokami jest wymagane.
  Rozstrzygnij z uzasadnieniem, czy potrzebne jest wznowienie w środku epoki.
- Testy: tabelarycznie po 23 optymalizatorach: k kroków, zapis, nowe obiekty, odczyt i dalsze kroki równe przebiegowi bez przerwy (CPU float64 dokładnie, `gpu` float32
  w tolerancji, zapis na GPU i odczyt na CPU). `Trainer` z każdym rodzajem schedulera, z AMP (skala i licznik), z akumulacją i z `Dropout` (RNG), jeden przypadek w nowym
  procesie (`subprocess`). Adam i SGD z momentum także wobec `torch.optim` po `load_state_dict`. Domyślny `pytest` poniżej 2 min.
- Stan niezgodny z modelem (inne nazwy, inne kształty momentów, brak optymalizatora) daje błąd ze ścieżką według D-123 i nie zmienia obiektów.
  K-595: stan optymalizatora i schedulera przypiętych do parametru albo warstwy jest sprawdzany w fazie kontroli `_StateLoad`, przed zapisem modelu.
Podział na sesje (sugestia, popraw, jeśli trzeba): sesja 1 — stan optymalizatorów po nazwach (K-272) z testami (Codex · xhigh); sesja 2 — plik zapisu i odczytu (Codex · high);
sesja 3 — `Trainer.state_dict` i wznowienie z AMP i RNG (Codex · xhigh).
Po akceptacji: zapisz plan do docs/plans/F4.3.md, zacommituj sam plik "plan: F4.3 implementation plan". Nie implementuj.
```

##### F4.3-E — realizacja (powtórz dla każdej sesji planu)

**Agent · effort:** Codex · effort podany przy sesji w docs/plans/F4.3.md

```text
Zadanie F4.3 — etap E: realizacja planu docs/plans/F4.3.md, sesja {N}. Szablon: docs/PLAN.md §5.8 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Testy z F4.1 i F4.2 muszą być zielone przed sesją i po każdym kroku. Uruchamiaj `pytest -m "gpu and not slow"` i testy `slow` z `gpu` z zakresu sesji.
```

##### F4.3-C — przegląd krzyżowy (zalecany po każdej sesji)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadania F4.3 (zapis i wznowienie treningu) na gałęzi rework. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj wstęp „Faza F4” w §6, opis F4.3 w §4 i cały plan docs/plans/F4.3.md. Zakres: ostatnia wykonana sesja planu. Ustal ją po odhaczonych krokach,
a jej commity znajdź przez `git log --oneline --grep="^F4.3:"`. Jeśli odhaczone są wszystkie sesje — sprawdź całe zadanie i kryterium ukończenia.

Oprócz punktów szablonu sprawdź:
1. Losowe konfiguracje: optymalizator × scheduler × AMP × akumulacja × `Dropout`, zapis po losowej epoce, odczyt w nowym procesie i dalszy trening równy przebiegowi
   bez przerwy, na CPU, na GPU i między urządzeniami.
2. Plik: odczyt działa z `allow_pickle=False`, dane nie zawierają obiektów Pythona, typy tablic (float16, float32, float64, zespolone, całkowite) są zachowane.
3. Stan niezgodny z modelem (inna architektura, inna kolejność warstw, brak optymalizatora) daje błąd ze ścieżką i nie zmienia obiektów.
4. Czy zmiany wychodzą poza plan i czy odstępstwa są zapisane w §7 planu.
```

#### F4.3a — zaległe ziarno CuPy po odczycie stanu RNG na GPU (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.3a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6,
D13 w docs/plans/F4.3.md oraz w docs/STATUS.md D-123, K-605 i „Przegląd F4.3-C — sesja 4 i całe zadanie”.
Zakres testów: tests/train/test_trainer_state.py i tests/core/backend/ (dopisane funkcje). Zakres naprawy: lunarlearn/core/backend/backend.py (`_set_rng_state`).

K-605: plik zapisany na CPU ma w `rng` wartości `cupy_seed_pending=True` i `cupy_seed=None`. `_set_rng_state` w procesie, który już działa na GPU, ustawia tylko
`SEED` i flagę. Zaległe ziarno stosują Dropout i funkcje losujące (`ops.py:3935`, `4084`), ale nie tasowanie `DataLoader` (`dataloader.py:95`) ani szum
gradientu (`gradient_processor.py:198`). Pierwsze tasowanie i szum po odczycie zależą więc od wcześniejszego stanu CuPy procesu docelowego, a nie od pliku.
`set_seed` na GPU stosuje ziarno od razu (`backend.py:381–382`).

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K-605.
1. `gpu`, poziom backendu: stan z `backend.use_cpu()`, `set_seed(123)` i `_rng_state()`. Potem `use_gpu(warmup=False)`, `set_seed(p)` dla p = 5 i 6 oraz kilka
   losowań CuPy. Po `_set_rng_state(state)` permutacja z `DataLoader(..., shuffle=True)._get_indices()` i `backend.xp.random.normal` są równe dla obu p i równe
   losowaniom po `cupy.random.seed(123)` (wyrocznia). `_CUPY_SEED_PENDING` jest po odczycie False.
2. `gpu`, trener: przypadek z tasowaniem i szumem gradientu (`_build` z tests/train/test_trainer_state.py). Plik zapisany na CPU (float32) wczytany do dwóch trenerów
   na GPU zbudowanych z różnym ziarnem. Po jednej dalszej epoce wagi, stan optymalizatora i historia bez czasu są w obu bitowo równe.
3. Bez regresji (CPU): odczyt na CPU zostawia `cupy_seed_pending=True` i nie uruchamia CUDA, a `backend._rng_state()` po odczycie równa się stanowi z pliku.
   Stan zapisany na GPU (`cupy_seed` nie jest None) działa jak dotąd (`test_gpu_resume`).
Kontrola czułości: obecny kod, zastosowanie ziarna przed ustawieniem `SEED` z pliku, ziarno stosowane także na CPU (start CUDA), flaga zostawiona jako True.

COMMIT 2 — naprawa.
- W `_set_rng_state`, po ustawieniu `SEED` i flagi, przy `is_gpu()` wywołaj `_apply_pending_seed()`, tak jak `set_seed`. Na CPU flaga zostaje zaległa.
- Nie zmieniaj `DataLoader` ani `GradientProcessor`. Poprawka w miejscach losowania wymagałaby wywołania w każdym miejscu, które losuje z `backend.xp.random`.
- Uzupełnij docstring `_set_rng_state` i `Trainer.load_state_dict` (zdanie o ziarnie CuPy) oraz dopisz wdrożenie do D-123.
Na końcu `pytest`, `pytest -m "gpu and not slow"`, testy `slow` z `gpu` z tests/train/test_trainer_state.py i `ruff check lunarlearn tests`.
```

##### F4.3a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.3a na gałęzi rework: zaległe ziarno CuPy po odczycie stanu RNG na GPU (K-605). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.3a. Zakres: commity z `git log --oneline --grep="^F4.3a:"`.

Oprócz punktów szablonu sprawdź:
1. Sonda z przeglądu F4.3-C (`probe_pending.py`): stan z CPU w dwóch procesach na GPU z różnym ziarnem daje to samo tasowanie, szum i maskę Dropout.
2. Losowe wznowienia CPU → GPU z tasowaniem i szumem w nowym procesie: dwa procesy docelowe dają ten sam wynik.
3. Odczyt na CPU nie uruchamia CUDA, a wznowienia CPU, GPU i GPU → CPU dają wyniki jak przed zmianą.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.4 — callbacki (T)

**Agent · effort:** Codex · high

```text
Zadanie F4.4 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Zakres: lunarlearn/train/trainer.py (wywołania hooków i callbacków, `stop_training`) i train/callbacks/ (`Callback`, EarlyStopping, ModelCheckpoint, gradient_check)
→ tests/train/test_callbacks.py (nowy) i tests/train/test_trainer.py (nowe testy hooków).
Wyrocznia: logika z D-124 odtworzona w teście na zadanej sekwencji metryk, wagi zapamiętane w teście, różnice skończone w float64 (`tests/helpers`) dla `gradient_check`.
Przeczytaj w docs/STATUS.md D-123, D-124, K-286 i K-589.

1. K-286 (D-124): callback rejestrujący wywołania dostaje zdarzenia w kolejności `on_train_start`, dla każdej epoki `on_epoch_start`, (`on_batch_start`, `on_batch_end`) × liczba
   partii i `on_epoch_end`, a na końcu `on_train_end`. Pierwszy argument to `trainer`. `logs` w `on_epoch_end` to rekord epoki z historii (`loss`, `acc`, `val_loss`,
   `val_acc`, `lr`), a w `on_batch_end` `epoch`, `batch`, `loss` i `acc`. Hooki z `register_hook` dostają te same argumenty, przed callbackami. Także z akumulacją,
   z walidacją i bez oraz przy dwóch kolejnych `train()`.
2. `stop_training`: callback ustawiający flagę w `on_epoch_end` epoki 2 kończy trening po tej epoce: 3 rekordy w historii, `trained_epochs == 3`, `on_train_end` wywołane.
   Ustawienie w `on_batch_end` kończy trening po bieżącej epoce. Następne `train()` startuje z wyzerowaną flagą.
3. EarlyStopping: tabela sekwencji `val_loss` i `val_acc` (mode min i max, patience 0–2, min_delta 0 i > 0, poprawa = wynik lepszy od najlepszego o więcej niż `min_delta`):
   epoka zatrzymania według D-124. `restore_best_weights=True`: wagi po `train()` równe wagom z najlepszej epoki (zapamiętanym w teście), także gdy trening skończył się
   bez zatrzymania. `False`: wagi ostatniej epoki. Brak monitorowanej metryki: ostrzeżenie i brak zatrzymania. Zły `mode`: `ValueError`.
   `gpu` z `Dropout` (Z-140): EarlyStopping, który nie zatrzymał treningu, przy `restore_best_weights=False` daje wagi równe przebiegowi bez callbacku.
   `Trainer.state_dict()` na GPU ustawia nowe ziarno CuPy (D13), więc kopia stanu trenera zamiast `model.state_dict()` zmieniłaby maski.
4. ModelCheckpoint (zapis z F4.3): plik w `tmp_path`, `save_best_only=True` zapisuje tylko przy poprawie, `False` co `period` epok. Brak metryki przy `save_best_only`:
   ostrzeżenie i brak zapisu. Odczyt pliku funkcją z F4.3 daje model z wyjściami z tej epoki. Jeśli ModelCheckpoint zapisuje stan trenera, test `gpu`
   z losowaniem porównuje z przebiegiem z tym samym callbackiem, a nie z przebiegiem bez niego (D13, Z-140).
5. K-589 (D-124): `gradient_check(model, X, y, loss_fn, epsilon=1e-5, tolerance=1e-7, num_checks=10)` na modelu `Dense` i `Conv2D` w float64 zwraca `True`.
   Z regułą wsteczną jednej operacji zmienioną przez monkeypatch (gradient × 1,1) zwraca `False`. Po sprawdzeniu wagi, gradienty i tryb modelu są jak przed.
Kontrola czułości: callback wołany przed hookiem albo bez `trainer`, `logs` z poprzedniej epoki, flaga sprawdzana przed `on_epoch_end`, flaga niezerowana w `train()`,
`patience` liczone od 1, poprawa bez `min_delta`, przywrócenie wag tylko przy zatrzymaniu, zapis w każdej epoce mimo `save_best_only`, różnica jednostronna
w `gradient_check`, wagi nieprzywrócone po sprawdzeniu.
```

#### F4.4N — naprawa callbacków

**Agent · effort:** Codex · high

```text
Zadanie F4.4N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Napraw: K-286 i K-589 oraz wszystkie xfaile dodane w F4.4. Kontrakt: D-123, D-124 i prompt F4.4.
Zakres zmian: lunarlearn/train/trainer.py, train/callbacks/ (nowy plik `callback.py` z klasą `Callback`, eksport w `train/callbacks/__init__.py`), early_stopping.py,
model_checkpoint.py i gradient_check.py.
- `Trainer` woła hooki i callbacki w tych samych miejscach i z tymi samymi argumentami. Dodaj zdarzenia `on_train_start` i `on_train_end` także dla hooków.
  Dodatkowe klucze w argumentach hooków nie mogą zepsuć istniejących testów hooków. Jeśli psują, zatrzymaj się i opisz przypadek.
- `trainer.stop_training` sprawdzaj po `on_epoch_end`, zeruj na początku `train()`. Zatrzymanie kończy `train()` jak po ostatniej epoce.
- EarlyStopping i ModelCheckpoint dziedziczą po `Callback`. Najlepszy stan trzymaj jako kopię `model.state_dict()` w pamięci, nie `trainer.state_dict()`, które
  na GPU ustawia nowe ziarno CuPy przy każdym wywołaniu (D13, Z-140). ModelCheckpoint zapisuje funkcją z F4.3, a statyczne `ModelCheckpoint.load` zastąp
  odczytem z F4.3 albo usuń, opisując to w D-124. Jeśli zapisuje stan trenera, opisz w docstringu skutek D13 dla strumienia losowań na GPU.
- `gradient_check` na obecnym API: parametry z `named_parameters()`, różnice centralne na wagach głównych, przywrócenie wag, gradientów i trybu.
Zmiana sygnatur callbacków i `gradient_check` to zmiana publicznego API: dopisz wdrożenie do D-124.
```

##### F4.4N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F4.4 (testy) i F4.4N (naprawa) na gałęzi rework: callbacki. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F4.4:"` i `git log --oneline --grep="^F4.4N:"`.

Oprócz punktów szablonu sprawdź:
1. Kolejność i argumenty zdarzeń przy wyjątku w środku epoki (D-069): które zdarzenia się wykonują i czy `on_train_end` jest opisane w docstringu.
2. EarlyStopping i ModelCheckpoint na losowych sekwencjach metryk wobec własnej implementacji logiki D-124, z AMP i odrzuconymi krokami (marker `gpu`).
3. Pamięć: kopia najlepszego stanu w EarlyStopping nie trzyma grafu ani gradientów (wzorzec F3.14b przy wyłączonym `gc`).
4. Przykłady w `examples/` i testy hooków działają bez zmian.
```

#### F4.4a — `NaN` w callbackach i próg zaokrągleń w `gradient_check` (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.4a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6
oraz w docs/STATUS.md D-124, D-132, K-609, K-610 i „Przegląd F4.4N-C”.
Zakres testów: tests/train/test_callbacks.py (dopisane funkcje). Zakres naprawy: lunarlearn/train/callbacks/ (early_stopping.py, model_checkpoint.py, gradient_check.py
i docstring w callback.py) oraz docstring `Trainer.train` w train/trainer.py.

K-609: pierwsza metryka równa `NaN` zostaje najlepszą, a każde porównanie z `NaN` daje fałsz. EarlyStopping zatrzymuje trening mimo poprawy i przywraca wagi z epoki `NaN`,
a ModelCheckpoint nie zapisuje już żadnej epoki. Wystarczy jedna odrzucona partia z `NaN` w pierwszej epoce, gdy callback monitoruje `loss`.
K-610: zaokrąglenia straty dają różnicy centralnej błąd bezwzględny rzędu eps * |L| / epsilon, więc przy gradientach rzędu 1e-6 błąd względny przekracza 1e-7,
a `gradient_check` zwraca `False` dla poprawnego modelu.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K-609 albo K-610.
1. EarlyStopping (D-132): sekwencje z `NaN` na początku, w środku, na końcu i wszędzie, mode min i max, patience 1 i 2, `restore_best_weights` True i False.
   Wyrocznia: logika D-132 odtworzona w teście. Epoka zatrzymania i wagi po `train()` równe wagom zapamiętanym w teście. Przy samych `NaN` trening kończy się
   po `patience` epokach z wagami ostatniej epoki. Nieskończoność pozostaje zwykłą wartością: po `inf` w mode min każdy skończony wynik jest poprawą.
2. ModelCheckpoint z `save_best_only=True`: te same sekwencje, lista epok z zapisem. Epoka z `NaN` nigdy nie zapisuje pliku, a przy samych `NaN` plik nie powstaje.
   `save_best_only=False` zapisuje co `period` epok także przy `NaN`.
3. Prawdziwy trening: partia z `NaN` tylko w pierwszej epoce (krok odrzucony przez `nan_inf_policy="skip"`), `monitor="loss"`. `loss` pierwszego rekordu to `NaN`,
   a po treningu wagi są z najlepszej skończonej epoki.
4. `gradient_check` z domyślnymi argumentami: małe MLP z `tanh` i `CrossEntropy` w float64, na których obecny kod zwraca `False`, daje `True`. Najpierw potwierdź
   gradienty przez PyTorch (`assert_close_torch`). Ziarno `np.random` ustaw tuż przed wywołaniem, bo elementy wag są losowane, albo weź `num_checks` na tyle duże,
   żeby wynik nie zależał od losowania. Ten sam model z backward straty × 1,1 daje `False`. Model w float32 dalej daje `False` (próg liczony z eps float64).
Kontrola czułości: obecny kod, `NaN` pomijany bez zwiększania licznika, `NaN` liczony jako poprawa, licznik zerowany po `NaN`, zapis pliku przy `NaN`, `inf` traktowane
jak `NaN`, próg bez |L|, próg 1000 razy większy, próg z eps typu parametru.

COMMIT 2 — naprawa (D-132).
- EarlyStopping: `NaN` nigdy nie jest poprawą i zwiększa licznik. `best` i `best_weights` zostają `None`, dopóki nie pojawi się wynik inny niż `NaN`.
- ModelCheckpoint: przy `save_best_only=True` `NaN` nie zmienia `best` i nie zapisuje pliku.
- `gradient_check`: element przechodzi, gdy błąd względny mieści się w `tolerance` albo |g_num - g_anal| <= 10 * eps * max(1, |L|) / epsilon. L to strata z pierwszego
  forwardu, a eps zawsze z float64. Wynik nieskończony lub `NaN` dalej daje `False`. Domyślne argumenty i sygnatura bez zmian. W komentarzu wyjaśnij, skąd bierze się próg.
- Docstringi: `Callback.on_train_end` i `Trainer.train` (po wyjątku nie ma `on_epoch_end` przerwanej epoki ani `on_train_end`), EarlyStopping (`NaN`, brak przywrócenia
  po wyjątku, wagi w `best_weights`), ModelCheckpoint (`NaN`, `best` trwa między `train()`, ale nie trafia do pliku, więc po wznowieniu w nowym procesie pierwszy zapis
  zastępuje poprzedni plik), `gradient_check` (próg zaokrągleń, gradient `X` nie jest przywracany).
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-132.
```

##### F4.4a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.4a na gałęzi rework: `NaN` w EarlyStopping i ModelCheckpoint oraz próg zaokrągleń w `gradient_check` (K-609, K-610). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6, D-132 i prompt F4.4a. Zakres: commity z `git log --oneline --grep="^F4.4a:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe sekwencje metryk z `NaN` i `inf` wobec własnej implementacji D-124 i D-132, także na GPU z AMP i partią z przepełnieniem w pierwszej epoce, `monitor="loss"`.
2. `gradient_check` na co najmniej 100 losowych modelach (`Dense`, `Conv2D`, kilka strat): zero fałszywych `False`, a backward × 1,1 zawsze `False`.
3. Próg nie ukrywa błędów przy małej i dużej stracie, a zachowanie dla float32 się nie zmieniło.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.4b — tryb i pola ustawień kontenerów w stanie (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.4b (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6
oraz w docs/STATUS.md D-123, K-608, Z-142 i wpis „F4.4N — callbacki i gradient_check”.
Zakres testów: tests/nn/test_module_state.py (dopisane funkcje). Zakres naprawy: lunarlearn/nn/container.py.

K-608: `Sequential._named_state_items` i `ModuleList._named_state_items` zwracają tylko dzieci, więc stan kontenera nie ma pola `training`, a `ModuleList`
(podklasa `BaseLayer`) gubi też `lr_scale`, `base_lr`, `frozen`, `weight_decay`, `weight_decay_scale` i `decay_exempt`. Każdy inny moduł zapisuje własne pola
z `_state_fields` (D-123 pkt 1). Po zapisie w trybie train, `eval()` i `load_state_dict` tryby to [False, True]: dzieci wracają do train, kontener zostaje w eval.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K-608.
1. `Sequential(Dense, Dropout)` i `ModuleList([Dense, Dropout])`, także zagnieżdżone (kontener w kontenerze): `state_dict()` zawiera `training` kontenera.
   Zapis w train, `eval()`, `load_state_dict` → wszystkie `module.training` w `modules()` są True; zapis w eval, `train()`, odczyt → wszystkie False.
   Wyrocznia: `torch.nn.Sequential` i `torch.nn.ModuleList` nie zapisują trybu, więc oczekiwany tryb wynika z D-123 (pole ustawień w stanie, wartość z zapisu).
2. To samo przez plik `.npz` (`utils/state_file.py`: `save` i `load`, D-123 pkt 2) oraz przez `Trainer.state_dict` / `load_state_dict` z modelem `Sequential`.
3. `ModuleList`: pola `BaseLayer` (np. `lr_scale=0.5`, `frozen=True`) wracają po odczycie do nowego obiektu z wartościami domyślnymi.
4. Zgodność wstecz (D-123 pkt 1): stan bez `training` kontenera (usuń klucz ze `state_dict()`) wczytuje się przy `strict=True` bez błędu, `missing_keys` i
   `unexpected_keys` są puste, a tryb kontenera zostaje bieżący. To samo dla pól `BaseLayer` w `ModuleList`.
5. Nadmiarowy klucz w stanie kontenera (np. `"x"`) przy `strict=True` dalej daje `KeyError` ze ścieżką, przy `strict=False` trafia do `unexpected_keys`.
Kontrola czułości: obecny kod, zapis `training` bez odczytu, odczyt pola bez zapisu, brak `training` w stanie traktowany jako błąd przy `strict=True`.

COMMIT 2 — naprawa (D-123 pkt 1).
- `_named_state_items` obu kontenerów zwraca dzieci i własne pola z `_state_fields` o wartości różnej od `None`, jak `BaseLayer._named_state_items`. Metadane
  (`num_layers`, `num_modules`) bez zmian. Nie ruszaj zachowywania trybów w `gradient_check` i `Trainer` (D-124): jest poprawne także po naprawie.
- Sprawdź, że zapis `Sequential` nie powtarza pól dzieci ani nie zmienia ścieżek parametrów (`0.W` itd.), a stany zapisane przed naprawą wczytują się bez zmian.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-123.
```

##### F4.4b-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.4b na gałęzi rework: pola ustawień `Sequential` i `ModuleList` w stanie (K-608). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.4b. Zakres: commity z `git log --oneline --grep="^F4.4b:"`.

Oprócz punktów szablonu sprawdź:
1. Inne moduły z własnym `_named_state_items` (`AuxiliaryClassifier`, `_RecurrentLayer`, LoRA) i podklasy kontenerów: czy zapisują własne pola ustawień.
2. Modele zoo zbudowane z kontenerów (np. `Transformer`, ResNet): zapis w train, `eval()`, odczyt, tryby wszystkich modułów.
```

#### F4.5 — metryki klasyfikacji i regresji (T)

**Agent · effort:** Codex · high

```text
Zadanie F4.5 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Zakres: lunarlearn/train/metrics/basemetric.py, accuracy.py, precision.py, recall.py, f1_score.py, top_k_accuracy.py, auroc.py, auprc.py, mse.py, mae.py, rmse.py,
r2_score.py i pomocniki klasyfikacji w utils.py → tests/train/metrics/test_classification.py i tests/train/metrics/test_regression.py (nowe).
Wyrocznia: `sklearn.metrics` (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score z `zero_division=0`, top_k_accuracy_score,
roc_auc_score, average_precision_score, mean_squared_error, mean_absolute_error, root_mean_squared_error, r2_score) na tych samych danych.
Przeczytaj w docs/STATUS.md D-125, K-581, K-582, K-583 i K-584.

1. K-582: etykiety wieloklasowe `(N,)` (Accuracy, Precision, Recall, F1): micro, macro, weighted i wartości klas jak sklearn z `average` = micro, macro, weighted
   i None. Accuracy: micro = `accuracy_score`, macro = `balanced_accuracy_score`, wartości klas = trafność w klasie.
2. K-583: wyniki i prawdopodobieństwa `(N, C)` z etykietami `(N,)` (argmax), binarne `(N,)` i `(N, 1)` z progiem `threshold`, multilabel `(N, C)` z celami `(N, C)`.
   AUROC i AUPRC: binarne, multilabel (micro, macro, weighted) i wieloklasowe z etykietami `(N,)` jak sklearn na `label_binarize`. Jeśli docstring AUPRC
   obiecuje inną definicję niż `average_precision_score`, porównaj ze wzorem z docstringu i zapisz rozbieżność jako K.
3. K-584: F1 macro i weighted to średnie F1 klas, a nie F1 ze średnich P i R. Przypadek, w którym oba sposoby się różnią.
4. K-581 (D-125): `value()` po `update()` na partiach różnej wielkości równa się metryce sklearn na połączonych danych, dla każdej metryki (także MSE, RMSE i R2).
   `__init__` woła `reset()`, więc `update` działa od razu. `compute` i `__call__` nie zmieniają stanu. Wyniki to liczby Pythona, wartości klas — `numpy.ndarray` na CPU.
   Klasa, której nie było w pierwszej partii, pojawia się w wartościach klas. Klasa bez próbek daje 0,0 bez ostrzeżenia.
5. TopKAccuracy (k = 1, 2, 3) i regresja: wyjścia `(N,)` i `(N, D)` (`multioutput="uniform_average"`).
6. Wejścia jako `Tensor` i jako tablica NumPy. Marker `gpu`: dane CuPy i `Tensor` na GPU dają te same liczby, a tensory CPU przy aktywnym GPU nie zmieniają wyniku.
Kontrola czułości: średnia partii zamiast metryki na wszystkich próbkach, F1 ze średnich P i R, brak argmax, próg `>=` zamiast `>`, wagi z liczby predykcji zamiast celów,
`zero_division=1`, liczba klas z pierwszej partii.
```

#### F4.5N — naprawa metryk klasyfikacji i regresji

**Agent · effort:** Codex · high

```text
Zadanie F4.5N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Napraw: K-581, K-582, K-583 i K-584 oraz K-611–K-618 (wpisy w STATUS.md §6), czyli wszystkie xfaile dodane w F4.5. Kontrakt: D-125 i prompt F4.5.
Przeczytaj w docs/STATUS.md wpis „F4.5 — testy klasyfikacji i regresji”: część błędów zasłaniają inne (K-617 przez K-582, K-613 przez K-612,
RMSE w K-614 przez K-581), więc K-617 naprawiasz też wtedy, gdy przed naprawą K-582 żaden test go nie pokazuje.
Zakres zmian: lunarlearn/train/metrics/basemetric.py, accuracy.py, precision.py, recall.py, f1_score.py, top_k_accuracy.py, auroc.py, auprc.py, mse.py, mae.py, rmse.py,
r2_score.py i utils.py (pomocniki klasyfikacji).
- `BaseMetric` zbiera statystyki wystarczające (liczniki TP, FP i FN na klasę, sumy błędów i liczbę próbek, a dla AUROC i AUPRC wyniki i etykiety), a `value()` liczy z nich
  metrykę. Krotka `(micro, macro, weighted, per_class)` zostaje.
- Tablice wybieraj przez `backend.get_array_module(...)` (AGENTS.md §6), a nie `backend.xp`.
- Liczbę klas ustalaj z szerokości wyników albo z największej etykiety we wszystkich partiach (stan klas rośnie, gdy pojawi się nowa klasa).
W docstringach podaj obsługiwane formaty wejścia i definicje średnich (sklearn).
Po naprawie formatów wejść (K-611, K-582, K-583, K-616) uruchom testy metryk z `--runxfail` (CPU i `gpu and not slow`), żeby ujawnić wtórne błędy,
zanim usuniesz markery. Wtórny błąd z zakresu K-581–K-584 i K-611–K-618 naprawiasz w tym zadaniu, inny zapisujesz jako nowe K.
```

##### F4.5N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F4.5 (testy) i F4.5N (naprawa) na gałęzi rework: metryki klasyfikacji i regresji. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F4.5:"` i `git log --oneline --grep="^F4.5N:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe dane (liczba klas 2–7, klasy bez próbek, partie 1–64, ostatnia niepełna) wobec sklearn dla każdej metryki i każdego formatu wejścia z D-125, na CPU i GPU.
2. Remisy wyników w AUROC i AUPRC oraz wyniki stałe.
3. Czy stan metryki nie trzyma `Tensor` z grafem ani tablic GPU dłużej, niż trzeba.
```

#### F4.6 — pozostałe metryki (T)

**Agent · effort:** Codex · high

```text
Zadanie F4.6 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Zakres: lunarlearn/train/metrics/iou.py, dice_coefficient.py, box_iou.py, mean_average_precision.py, perplexity.py, bleu.py, corpus_bleu.py, rouge_l.py, corpus_rouge_l.py,
corpus_rouge_l_multi_ref.py, ssim.py, fid.py, inception_score.py, inception_score_split.py i ich pomocniki w utils.py → tests/train/metrics/test_segmentation.py,
test_text.py i test_image.py (nowe). Dla K-619 i K-620 (Z-146) także basemetric.py i pomocniki klasyfikacji w utils.py → nowe testy na końcu
tests/train/metrics/test_regression.py i test_classification.py (istniejących testów nie zmieniaj).
Wyrocznia: `sklearn.metrics.jaccard_score` i `f1_score` na spłaszczonych maskach, `torch.nn.functional.cross_entropy` (perplexity = exp straty), `scipy.linalg.sqrtm`
(FID), `scipy.ndimage.gaussian_filter` (SSIM według Wang i in., 2004, okno gaussowskie z docstringu), obliczenia ręczne według publikacji: BLEU (Papineni i in., 2002,
kara za długość i wygładzanie z docstringu), ROUGE-L (Lin, 2004, przez LCS), AP i mAP (definicja i interpolacja z docstringu), Inception Score (Salimans i in., 2016, z logitów).
Przeczytaj w docs/STATUS.md D-125, K-023, K-585, K-586, K-587, K-593, K-619, K-620 i „Przegląd F4.5N-C”.

1. IoU, Dice i BoxIoU: wartości jak wyrocznia, także pusta maska i pudełka rozłączne, CPU i `gpu`.
2. K-593: mAP na 2–3 obrazach z ręcznie policzonym AP (różne progi IoU, fałszywe trafienia, brak predykcji dla klasy) oraz `update`/`value` po obrazach (D-125).
3. K-585: Perplexity z logitów `(N, T, V)` i `(N, V)` z celami całkowitymi, z `ignore_index`, jeśli docstring go podaje. Dziś `IndexError` przez indeksy float z `ops.arange`.
4. K-586: BLEU i CorpusBLEU na listach tokenów `str` (przykład z docstringu CorpusBLEU), `int`, tablicach i `Tensor` całkowitych: wartości jak wzór. ROUGE-L, CorpusRougeL
   i wariant z wieloma referencjami na tych samych formatach.
5. K-587: FID dla losowych statystyk (D = 2, 8, 32) wobec `||μ1 − μ2||² + Tr(Σ1 + Σ2 − 2·sqrtm(Σ1·Σ2))` ze scipy. Dziś 3,3815 zamiast 3,3692 przez pierwiastek
   z symetryzowanego iloczynu i dodane eps.
6. K-023: InceptionScoreSplit (dziś `NameError` dla `ops`) i pomocnik z `box_iou` w utils.py (dziś niezdefiniowany): wartości jak wzór. InceptionScore przyjmuje logity
   zgodnie z docstringiem.
7. SSIM: obrazy identyczne (1,0), zaszumione i przesunięte, kanały i rozmiary z docstringu, wobec niezależnej implementacji w NumPy i scipy.
8. K-619: MSE, MAE, RMSE i R² dla predykcji i celów `float16` (cele N(0, 300²), błąd N(0, 50²), N = 1000, także w kilku partiach) wobec sklearn na danych
   zamienionych na float64: wynik skończony, tolerancja jak dla float32. Typ mieszany `float16` z `float32` już działa i zostaje bez xfail.
9. K-620: `ValueError` dla celów pojedynczej etykiety spoza `[0, C)` w Accuracy, Precision, Recall i F1: etykiety ujemne, cel ≥ C przy wynikach (N, C)
   (np. `eye(3)` z celami 0, 1, 5), cel spoza {0, 1} przy wynikach binarnych (N,) i (N, 1), w tym etykiety w `Tensor` bez `dtype`
   (`Accuracy()(Tensor([0, 2, 1, 2]), Tensor([0, 2, 2, 1]))`). Komunikat podpowiada `dtype=int` dla etykiet. To samo dla AUROC i AUPRC z celami (N,) ≥ C
   oraz `ValueError` dla wyników `NaN` (jak sklearn). Poprawne wejścia z D-125 nadal dają wyniki jak sklearn.
Kontrola czułości: IoU bez części wspólnej klasy tła (jeśli docstring tak definiuje), AP bez interpolacji, brak kary za długość w BLEU, liczenie n-gramów z nakładaniem
w referencji, LCS zamiast długości LCS, pierwiastek z symetryzowanego iloczynu w FID, KL w odwrotnej kolejności w IS, okno jednorodne w SSIM.
Dla pkt 8–9 (na kopii z tymczasową poprawką): sumy regresji w typie wejścia, sprawdzanie tylko górnej granicy klas (bez ujemnych), brak sprawdzenia celów w gałęzi binarnej.
```

#### F4.6N — naprawa pozostałych metryk

**Agent · effort:** Codex · high

```text
Zadanie F4.6N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Napraw: K-023, K-585, K-586, K-587, K-619–K-624 oraz wszystkie xfaile dodane w F4.6. Kontrakt: D-125 i prompt F4.6.
K-593 jest już zamknięte (F4.5N, `42baeeb`), xfaile mAP wynikają z K-023 i K-622 (Z-147). Przeczytaj w docs/STATUS.md K-621–K-624 i sekcję „F4.6”.
Zakres zmian: pliki metryk z zakresu F4.6 i ich pomocniki w lunarlearn/train/metrics/utils.py, a dla K-619, K-620 i K-624 także basemetric.py
i pomocniki klasyfikacji w utils.py (`_counts`, `_ranking_arrays`, `_curve_counts`).
- K-585: indeksy całkowite (`xp.arange` na tablicach albo `ops.arange` z typem całkowitym), wynik w float.
- K-586: n-gramy jako krotki tokenów bez rzutowania na `int`. `Tensor` i tablice zamień na listy przed liczeniem.
- K-587: pierwiastek z Σ1·Σ2 jako `sqrtm` iloczynu niesymetrycznego. W NumPy i CuPy przez `sqrt(Σ1)·Σ2·sqrt(Σ1)` (symetryczny, PSD) i ślad, bez dodawania eps
  do wartości własnych. Wzór opisz w komentarzu.
- K-023: zdefiniuj albo zaimportuj brakujące nazwy z modułów definiujących.
- K-619: `_RegressionMetric` sumuje co najmniej w `float32` (`xp.result_type(dtype, xp.float32)` w gałęzi zmiennoprzecinkowej). Wejścia float32 i float64 liczą się
  jak dotąd. Zachowaj obecną promocję wejść całkowitych i `bool` do `float64` (Z-147): samo `result_type(dtype, float32)` dałoby dla `int8`, `int16` i `uint8` tylko `float32`.
- K-620: walidacja celów w `_counts` i `_ranking_arrays` (zakres `[0, C)`, w gałęzi binarnej {0, 1}) oraz `NaN` w wynikach rankingu, z czytelnym `ValueError`.
  Zachowanie poprawnych wejść z D-125 bez zmian. Dopisz walidację do docstringów metryk.
- K-621: dla logitów IoU i Dice biorą liczbę klas C z szerokości logitów, nie z największej zaobserwowanej etykiety. Puste klasy końcowe wchodzą do wektora i średniej macro.
- K-622: IoU, Dice i `_box_iou` rozpakowują `.data` tylko z `Tensor`, a backend dobierają z danych (`backend.get_array_module`, D-125). Tablice NumPy i CuPy przechodzą bez zmian.
- K-623: wektor wyników klas zwracany jako `numpy.ndarray` na CPU (`backend.to_device(..., "cpu")`), także dla wejść z GPU.
- K-624: IoU i Dice sumują liczniki klas (część wspólna, suma, liczba pikseli) po partiach i redukują dopiero w `value` (wzorzec `_BatchMetric` z basemetric.py, jak metryki klasyfikacji z F4.5N, D-125),
  zamiast średniej wyników partii.
- mAP (Z-147): po K-023 i K-622 testy mAP z F4.6 przechodzą. Uruchom je też z `--runxfail` przed usunięciem markerów, żeby ujawnić wtórne błędy, i sprawdź sondą
  mAP z pudełkami jako `numpy.ndarray`, `Tensor` oraz na GPU (CuPy). Błąd spoza listy zapisz jako K.
Usuń przy okazji B905 i F821 w zmienianych plikach (AGENTS.md §6).
```

##### F4.6N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F4.6 (testy) i F4.6N (naprawa) na gałęzi rework: metryki segmentacji, detekcji, tekstu, obrazu i generatywne. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F4.6:"` i `git log --oneline --grep="^F4.6N:"`.

Oprócz punktów szablonu sprawdź:
1. FID przy macierzach kowariancji prawie osobliwych (D > liczba próbek) i na GPU w float32: stabilność wobec scipy.
2. BLEU i ROUGE-L na losowych zdaniach wobec niezależnej implementacji wzoru, w tym zdania krótsze od n.
3. mAP z losowymi pudełkami wobec niezależnej implementacji definicji z docstringu.
4. K-619 i K-620: walidacja nie odrzuca poprawnych wejść z D-125. Powtórz losową sondę klasyfikacji i regresji z przeglądu F4.5N-C (CPU i GPU) oraz `float16`.
   Regresja dla wejść `int8`, `int16`, `uint8` i `bool` liczy się w `float64` (Z-147).
5. K-621–K-624: IoU i Dice na losowych maskach w kilku partiach (puste klasy końcowe, partia 1, ostatnia niepełna) wobec sklearn na całości, wejścia jako `Tensor`,
   `numpy.ndarray` i CuPy, wektor klas jako `numpy.ndarray` na CPU.
```

#### F4.6a — mAP na tablicach, IoU na progu i remis referencji w CorpusBLEU (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.6a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6
oraz w docs/STATUS.md D-125, K-625–K-628, Z-148, Z-149, „Przegląd F4.6N-C” i „F4.6N”.
Zakres testów: tests/train/metrics/test_segmentation.py i test_text.py (dopisane funkcje). Zakres naprawy: lunarlearn/train/metrics/utils.py
(`_box_iou`, `_mean_average_precision`), mean_average_precision.py, box_iou.py (docstring) i corpus_bleu.py.

K-625: `_mean_average_precision` rozpakowuje `.data` także z tablic i bierze `backend.xp` zamiast backendu danych. Pudełka NumPy lub CuPy przy reszcie w `Tensor`
dają `TypeError` (indeksowanie memoryview lub MemoryPointer). Same tablice NumPy dają mAP 0 zamiast 1, a CuPy `AttributeError` przy sumowaniu bool.
K-626: dla `Tensor` na GPU `compute` i `value` zwracają wektor AP jako CuPy, także pusty `value()` przed `update`. D-125 wymaga `numpy.ndarray` na CPU.
K-627: `_box_iou` dzieli przez `union + eps`, a mAP woła go z domyślnym eps. IoU równe progowi (8/16 przy 0,5) daje FP w float64 i TP w float32, więc mAP zależy
od urządzenia: jedno takie pudełko daje mAP@0,5 równe 0 na CPU i 1 na GPU.
K-628: CorpusBLEU przy remisie odległości długości bierze pierwszą referencję z listy. Kandydat [1, 2, 3, 4] z referencjami długości 5 i 3 daje 0,7788 albo 1,0
zależnie od kolejności. nltk (`closest_ref_length`) i sacreBLEU biorą przy remisie krótszą.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K pierwszego błędu (w komentarzu następne).
1. K-625: przypadek z `test_map` (te same wartości AP) z pudełkami jako `numpy.ndarray` i resztą w `Tensor` oraz ze wszystkimi wejściami jako NumPy, `compute`
   i `update`/`value` po obrazach. W `gpu` to samo z CuPy i z `Tensor` na GPU. Obraz bez predykcji i bez GT (puste tablice (0, 4)) nie zmienia wyniku.
2. K-626: wektor AP to `numpy.ndarray` z `compute`, z `value()` po `update`, przed pierwszym `update` i po `reset`, także dla wejść z GPU (`gpu`).
3. K-627: pudełko [0, 0, 2, 4] wobec GT [0, 0, 4, 4] (IoU dokładnie 0,5) przy progu 0,5 daje TP na CPU w float64 i na GPU w float32; `BoxIoU` daje dla tej pary 0,5
   z tolerancją 1e-15. Losowe zestawy pudełek o współrzędnych całkowitych (1–3 klasy, 1–3 obrazy, remisy wyników, progi 0,3, 0,5, 0,75), co najmniej 50, na CPU i `gpu`,
   wobec niezależnej definicji w teście: VOC z docstringu, predykcje malejąco po wyniku (stabilnie), dopasowanie do GT o największym IoU, a gdy to GT jest już
   dopasowane, predykcja jest FP; AP to pole pod obwiednią precyzji (all-point); mAP to średnia po klasach z GT. Dodaj przypadek, w którym VOC różni się od COCO:
   dwa GT z równym IoU 0,818 z predykcją, pierwsze zajęte przez predykcję o wyższym wyniku, oczekiwane AP 0,5.
4. K-628: przykład z opisu w obu kolejnościach referencji daje 1,0. Losowe korpusy z remisami długości wobec wzoru z regułą krótszej referencji.
Kontrola czułości: obecny kod, eps z powrotem w mianowniku IoU, rozpakowanie `.data` z tablic w mAP, wektor AP bez przeniesienia na CPU, dopasowanie do najlepszego
wolnego GT (COCO) zamiast VOC, przy remisie dłuższa referencja.

COMMIT 2 — naprawa (D-125).
- K-625: w `_mean_average_precision` rozpakowuj `.data` tylko z `Tensor` (jeden pomocnik dla wszystkich list), backend wybieraj z danych (`backend.get_array_module`).
- K-626: wektor AP zwracany jako `numpy.ndarray` na CPU (`backend.to_device(..., "cpu")`), także pusty `value()`.
- K-627: `_box_iou` zwraca `inter / union`, a dla `union == 0` zero, bez eps w mianowniku. Argument eps zostaje dla zgodności, opisz to w docstringu `BoxIoU` i `_box_iou`.
  Próg zostaje włącznie (`>=`, „at iou_threshold”).
- K-628: klucz wyboru referencji `(abs(len(r) - pred_len), len(r))`, w komentarzu reguła remisu i źródło.
- Docstring `MeanAveragePrecision`: reguła dopasowania VOC jak w pkt 3 (zamiast „match unused boxes”), wykluczenie klas bez GT, wektor AP jako `numpy.ndarray`.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-125.
```

##### F4.6a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.6a na gałęzi rework: mAP na tablicach i na GPU, IoU równe progowi i remis referencji w CorpusBLEU (K-625–K-628). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.6a. Zakres: commity z `git log --oneline --grep="^F4.6a:"`.

Oprócz punktów szablonu sprawdź:
1. mAP na co najmniej 300 losowych zestawach (współrzędne całkowite i zmiennoprzecinkowe, remisy wyników) wobec niezależnej definicji VOC, na CPU i GPU,
   wejścia `Tensor`, NumPy, CuPy i mieszane, `compute` oraz `update`/`value`. Wynik nie zależy od urządzenia.
2. CorpusBLEU na losowych korpusach z remisami długości wobec reguły nltk i sacreBLEU, wynik niezależny od kolejności referencji.
3. `BoxIoU` dla pudełek zdegenerowanych (zerowe pole) zwraca 0 bez ostrzeżeń.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.7 — metryki w `Trainer` (F)

**Agent · effort:** Codex · high

```text
Zadanie F4.7 (typ F — nowa funkcja). Szablon: docs/PLAN.md §5.3 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6 i w docs/STATUS.md D-124 i D-125.
Funkcja: metryki w `Trainer` (backlog STATUS.md §7: „metryki w trainerze/bar/callbackach”). Użytkownik podaje obiekty metryk z F4.5 i F4.6. `Trainer` liczy je w każdej
epoce na danych treningowych i walidacyjnych przez `reset`, `update` i `value` (D-125), zapisuje w historii (klucze `<nazwa>` i `val_<nazwa>`), pokazuje na pasku postępu
i przekazuje w `logs` callbacków (D-124), więc EarlyStopping może monitorować np. `val_f1`. Metryka wektorowa wybiera logowaną wartość (np. `average="macro"`).
`evaluate` zwraca dziś `(loss, acc)`. Zachowaj to, a metryki udostępnij bez łamania API. Obecne `acc` zostaje. Przedstaw sposób podania metryk (argument konstruktora
albo metoda, jak `regularization`) i wynik `evaluate` w projekcie API.
Wyrocznia: sklearn na predykcjach zebranych w teście z tych samych partii (wartość epoki to metryka na wszystkich próbkach, nie średnia partii). Historia i `logs`
mają te same liczby, także przy akumulacji, z AMP (marker `gpu`) i przy dwóch `train()`. Wznowienie z F4.3 zachowuje historię metryk.
```

##### F4.7-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.7 na gałęzi rework: metryki w `Trainer`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.7. Zakres: commity z `git log --oneline --grep="^F4.7:"`.

Oprócz punktów szablonu sprawdź:
1. Wartości metryk w historii wobec sklearn dla losowych modeli i partii różnej wielkości (ostatnia niepełna), z walidacją i bez.
2. Metryki liczone bez grafu (`no_grad()` albo tablice, wzorzec F3.14b) i zerowane na początku każdej epoki.
3. EarlyStopping i ModelCheckpoint monitorujące metrykę z F4.7.
4. Zgodność z projektem API przyjętym w sesji F4.7 i jego zapis w STATUS.md.
```

#### F4.7a — agregacja metryk F4.6 po partiach (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F4.7a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6
oraz w docs/STATUS.md D-125, D-133, K-629, K-630, Z-151, „F4.7 — metryki w Trainer” i „Przegląd F4.7-C”.
Zakres testów: tests/train/metrics/test_text.py, test_image.py, test_segmentation.py i tests/train/test_trainer_metrics.py (dopisane funkcje).
Zakres naprawy: lunarlearn/train/metrics/corpus_bleu.py, corpus_rouge_l.py, corpus_rouge_l_multi_ref.py, perplexity.py, ssim.py, fid.py, inception_score.py,
box_iou.py, utils.py (pomocniki FID), basemetric.py (tylko docstring) oraz docstringi bleu.py, rouge_l.py i metric.py.

K-629: metryki z samym `compute` dziedziczą z `BaseMetric.update` średnią wyników partii, a D-125 wymaga, by `value()` po wielu `update()` równało się metryce
na połączonych danych. CorpusBLEU(max_n=1) dla 1 pełnego trafienia i 3 zdań z połową trafień daje 0,75 zamiast 0,625. Na partiach 2+3 Perplexity daje 5,19453
zamiast 4,72759, a FID 2 zamiast 2,64. To samo trafia do historii `Trainer` (F4.7).
K-630: `InceptionScore.compute(preds)` nie przyjmuje celów, a odziedziczone `update(preds, targets)` przekazuje oba argumenty, więc `update(Tensor (2, 2), None)` zgłasza
TypeError. `Trainer` zawsze woła `update(preds, targets)`.

Reguła dla każdej metryki (rozszerzenie D-125): `update` zbiera statystyki wystarczające na CPU w float64 (wzorzec `_BatchMetric`: `_statistics`, `_merge`, `_result`
w `basemetric.py`), `compute` to `_result(_statistics(...))` dla jednej partii, a `value()` po dowolnym podziale danych na partie równa się `compute` na całości
(tolerancja jak w testach F4.6). Przed pierwszym `update` i po `reset` `value()` daje 0,0. Wyniki to liczby Pythona.
- CorpusBLEU: na rząd n suma przyciętych i wszystkich n-gramów oraz suma długości kandydatów i wybranych referencji. BLEU i kara za zwięzłość liczone raz z sum.
- CorpusRougeL i CorpusRougeLMultiRef: suma wyników ROUGE-L zdań (w MultiRef najlepsza referencja) i liczba zdań. Wynik to średnia po wszystkich zdaniach, nie po partiach.
- Perplexity: suma `w · nll` i suma wag `w` po wszystkich tokenach (bez maski w = 1). Wynik `exp(suma w · nll / suma w)`, a dla sumy wag 0 wartość 1,0 (zerowa strata).
  Ten sam wzór w `compute` (dziś z eps w mianowniku przy masce; zmiana rzędu 1e-12 względnie).
- SSIM: suma mapy SSIM i liczba jej elementów. Wynik to średnia mapy po wszystkich elementach wszystkich partii (przy obrazach jednej wielkości równa SSIM partii połączonej).
- FID: osobno dla `preds` i `targets` liczba próbek, średnia i macierz sum kwadratów odchyleń `M2`. Łączenie wzorem Chana:
  `n = na + nb`, `delta = mean_b − mean_a`, `mean = mean_a + delta · nb / n`, `M2 = M2_a + M2_b + outer(delta, delta) · na · nb / n`. Kowariancja `M2 / (n − 1 + eps)`
  jak w `_activation_stats`, reszta wzoru bez zmian. Mniej niż 2 próbki w którymś zbiorze przy `value()` daje ValueError jak dziś. Nie przechowuj całych cech.
- InceptionScore (K-630): `update(preds, targets=None, **kwargs)` ignoruje cele. Statystyki: liczba próbek n, suma `p(y|x)` (C,) i suma `Σ_c p log p` po próbkach
  (`log p` z `log_softmax`, jak dziś). Wynik `exp(S / n − Σ_c p̄_c log(p̄_c + eps))`, gdzie `p̄` to średnia `p(y|x)` ze wszystkich próbek. Przyjmuj `Tensor` i tablice
  z backendem danych (`backend.get_array_module`), nie `backend.xp`.
- BLEU i RougeL (zdania): bez zmian w obliczeniach. Jedno `update` to jedna para zdań, a `value()` to średnia wyników zdań. Opisz to w docstringu i wskaż wersje
  korpusowe do całych zbiorów.
- BoxIoU: wynik to macierz (N, M) bez naturalnego skalara. `update` i `value` zgłaszają TypeError z komunikatem, by użyć `compute` albo MeanAveragePrecision.
  `compute` i `__call__` bez zmian.
- `BaseMetric`: w docstringu, że domyślne `update` bez `_statistics` uśrednia wyniki wywołań z równą wagą, więc metryka użytkownika, która chce wyniku na całości,
  definiuje `_statistics`, `_merge` i `_result`. Dopisz też, że `reset` przypisuje nowe obiekty stanu, a nie czyści ich w miejscu (`Trainer` kopiuje metrykę płytko,
  uwaga z „Przegląd F4.7-C”). W docstringu `Metric` usuń ostrzeżenie o CorpusBLEU, Perplexity i FID.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K pierwszego błędu (w komentarzu następne).
1. K-629, metryki osobno: dla CorpusBLEU, obu CorpusRougeL, Perplexity (z maską i bez, logity (N, V) i (N, T, V)), SSIM i FID co najmniej 20 losowych zbiorów
   na metrykę, podzielonych na 2–4 nierówne partie (także partia z jedną próbką tam, gdzie to możliwe; w FID każda partia ≥ 1 próbka, całość ≥ 2), porównane z wyrocznią
   na całości: dla CorpusBLEU i ROUGE-L wzór z testów F4.6 (Counter, LCS), dla Perplexity `exp(torch.nn.functional.cross_entropy(..., reduction="sum") / liczba tokenów)`
   z wagami maski, dla FID `scipy.linalg.sqrtm` na cechach połączonych, dla SSIM średnia mapy z wyroczni testu SSIM w F4.6. Także przykłady liczbowe z K-629.
   `value()` po `reset` i przed `update` daje 0,0. Wynik nie zależy od kolejności partii.
2. FID numerycznie: cechy z dużą średnią (np. 1e3 + szum o odchyleniu 1) w 5 partiach dają ten sam wynik co `compute` na całości (błąd względny < 1e-8). Wykrywa
   sumy `Σx` i `Σxxᵀ` zamiast wzoru Chana.
3. K-630: `InceptionScore().update(logits, None)` i `update(logits)` działają, `value()` po partiach równa się `compute` na całości i wzorowi z publikacji (Salimans i in., 2016)
   liczonemu w teście w NumPy. Wejście NumPy przy aktywnym CPU i, w `gpu`, CuPy oraz `Tensor` na GPU (wynik jak na CPU w float32).
4. BLEU i RougeL: `value()` po k wywołaniach `update` z parami zdań równa się średniej k wyników `compute`. BoxIoU: `update` i `value` zgłaszają TypeError, `compute` bez zmian.
5. Trainer (tests/train/test_trainer_metrics.py): model klasyfikacji z partiami 4+4+1 i walidacją 4+2, metryki `Metric(Perplexity())` (wyrocznia: `exp` średniej
   `cross_entropy` na kopiach wejść straty), `Metric(InceptionScore())` oraz `Metric(FID(), transform=...)` z transformacją `(preds, one_hot(targets))`. Historia
   i `evaluate(return_dict=True)` wobec wyroczni na połączonych partiach. CorpusBLEU przez transformację z tokenami zależnymi od próbki (różne trafienia w różnych partiach).
Kontrola czułości: obecny kod, CorpusBLEU z karą za zwięzłość liczoną w każdej partii, ROUGE-L ważony partiami zamiast zdań, Perplexity ważona wierszami zamiast sumy maski,
FID bez członu `outer(delta, delta)` w łączeniu, InceptionScore z `p̄` z bieżącej partii, SSIM jako średnia wyników partii.

COMMIT 2 — naprawa według reguł wyżej. Zachowaj nazwy klas, argumenty konstruktorów i podpisy `compute`. Uzupełnij angielskie docstringi poprawianych klas
(wzór, kształty, sposób łączenia partii). Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-125.
```

##### F4.7a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.7a na gałęzi rework: agregacja metryk F4.6 po partiach i update w InceptionScore (K-629, K-630). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.7a. Zakres: commity z `git log --oneline --grep="^F4.7a:"`.

Oprócz punktów szablonu sprawdź:
1. Każdą metrykę z zakresu na co najmniej 100 losowych podziałach na partie (także jednoelementowe) wobec wyroczni na całości, na CPU i GPU.
2. Łączenie FID wzorem Chana przy dużej średniej cech i przy D > N oraz brak przechowywania całych cech w stanie.
3. Te metryki w `Trainer` (historia, `evaluate(return_dict=True)`) przy nierównych partiach.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.7b — urządzenie danych w SSIM i mAP (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.7b (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6
oraz w docs/STATUS.md D-125, K-631, Z-150, Z-152 i „F4.7a — agregacja metryk po partiach”.
Zakres testów: tests/train/metrics/test_image.py i test_segmentation.py (dopisane funkcje). Zakres naprawy: lunarlearn/train/metrics/utils.py
(`_gaussian_kernel`, `_gaussian_filter`) i, jeśli to konieczne, ssim.py.

K-631: `_gaussian_kernel` i `_gaussian_filter` biorą `backend.xp` zamiast modułu tablic obrazu. SSIM dla (3, 1, 6, 6) i kernel_size=3 z CuPy przy aktywnym CPU
albo NumPy przy aktywnym GPU zgłasza TypeError, a przy zgodnym urządzeniu daje 0,6404315356813268.
Z-150: F4.6a naprawiło wybór backendu w `_mean_average_precision` (K-625), ale testy sprawdzają tylko CuPy przy aktywnym CPU (`test_map_uses_input_device`).
Powrót do `backend.xp` przy wejściach NumPy i aktywnym GPU nie zostałby wykryty.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True, reason="K-631").
1. K-631 (marker `gpu`): SSIM z `compute` oraz `update`/`value` po 2 nierównych partiach, (a) obrazy CuPy przy aktywnym CPU, (b) obrazy NumPy przy aktywnym GPU,
   (c) `Tensor` na GPU przy aktywnym CPU. Wynik równy SSIM na CPU w float64 z tych samych danych (tolerancja jak w testach SSIM F4.7a), stan metryki na CPU (D-125).
   Także przykład liczbowy z K-631 i kilka losowych rozmiarów, kanałów oraz `kernel_size`/`sigma` z `test_ssim`.
2. Z-150 (marker `gpu`, test regresji, przechodzi na obecnym kodzie): mAP z wszystkimi wejściami jako `numpy.ndarray` przy aktywnym GPU, jedno idealne trafienie,
   `compute` i `update`/`value` dają 1,0, a wektor AP to `numpy.ndarray`.
3. Przejrzyj pozostałe użycia `backend.xp` w `lunarlearn/train/metrics/` na danych wejściowych (np. `_inception_score_split`). Błąd potwierdzony sondą zapisz jako nowy K
   z propozycją Z, nie dopisuj go do tego zadania.
Kontrola czułości: obecny kod (pkt 1), `backend.xp` z powrotem w `_mean_average_precision` (pkt 2), jądro Gaussa w module obrazu, ale filtr w `backend.xp`, i odwrotnie.

COMMIT 2 — naprawa. Moduł tablic wybieraj z obrazu (`backend.get_array_module`) i przekazuj go do `_gaussian_kernel` (jądro na urządzeniu obrazu, ten sam dtype
co dziś). Zachowaj podpisy pomocników zgodne wstecz (moduł jako argument opcjonalny albo jądro z argumentu). Komentarz i docstring po angielsku.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-125.
```

##### F4.7b-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.7b na gałęzi rework: urządzenie danych w SSIM i test regresji mAP (K-631, Z-150). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.7b. Zakres: commity z `git log --oneline --grep="^F4.7b:"`.

Oprócz punktów szablonu sprawdź:
1. Każdą metrykę z `lunarlearn/train/metrics/` przy danych na innym urządzeniu niż aktywny backend (CuPy przy CPU, NumPy przy GPU, `Tensor` na GPU przy CPU):
   wynik jak przy zgodnym urządzeniu, stan na CPU (D-125).
2. SSIM na co najmniej 50 losowych zestawach wobec `scipy.ndimage.gaussian_filter` na CPU i GPU.
3. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.7c — urządzenie danych w InceptionScoreSplit (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.7c (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6,
prompt F4.7b oraz w docs/STATUS.md D-125, K-633, Z-154 i „F4.7b — urządzenie danych w SSIM i mAP”.
Zakres testów: tests/train/metrics/test_image.py (dopisane funkcje). Zakres naprawy: lunarlearn/train/metrics/inception_score_split.py
i `_inception_score_split` w lunarlearn/train/metrics/utils.py.

K-633: `_inception_score_split` i konkatenacja w `InceptionScoreSplit.value` biorą `backend.xp` zamiast modułu tablic logitów. InceptionScoreSplit(2)
dla `Tensor([[0, 1], [1, 0]] * 2)` na CPU przy aktywnym GPU zgłasza TypeError w `compute` i po `update` w `value`. Odwrotny kierunek (CuPy przy aktywnym CPU)
daje średnią 1,11733234 i odchylenie 0, ale typ zwracanego wektora zależy od aktywnego backendu, a pusty stan zwraca `backend.xp.array([])`.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True, reason="K-633").
1. K-633 (marker `gpu`): InceptionScoreSplit z `compute` oraz `update`/`value` po 2 nierównych partiach, (a) logity CuPy przy aktywnym CPU, (b) logity NumPy
   i `Tensor` na CPU przy aktywnym GPU, (c) `Tensor` na GPU przy aktywnym CPU. Średnia, odchylenie i wyniki podziałów równe `_inception` z `test_inception`
   na CPU w float64 (tolerancja jak w `test_inception`). Także przykład liczbowy z K-633 (średnia 1,11733234, odchylenie 0) i liczby podziałów z `test_inception`.
2. Typy wyników (D-125, jak wektor AP w mAP po F4.6a): średnia i odchylenie to liczby Pythona, wektor wyników podziałów to `numpy.ndarray` na CPU w float32
   o kształcie `(num_splits,)`, w `compute`, w `value` i w pustym stanie (przed `update` i po `reset`, rozmiar 0), na CPU i przy aktywnym GPU.
3. Partie z różnych urządzeń w jednym stanie (np. pierwsza CuPy, druga NumPy, przy obu ustawieniach backendu): `value` jak na połączonych danych.
Kontrola czułości: obecny kod (pkt 1–3), `backend.xp` z powrotem tylko w `_inception_score_split`, i osobno tylko w konkatenacji `value`.

COMMIT 2 — naprawa. W `compute` i `_inception_score_split` moduł tablic wybieraj z logitów (`backend.get_array_module`), jak SSIM po F4.7b. `update` zapisuje
odłączone logity na CPU (`backend.to_device(..., "cpu")`, stan na CPU zgodnie z D-125), więc `value` łączy partie w NumPy niezależnie od ich urządzenia.
Wektor wyników podziałów zwracaj jako `numpy.ndarray` float32 na CPU, także w pustym stanie. Zachowaj podpisy publiczne i `num_splits`, `eps`.
Docstringi i komentarze po angielsku. Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-125.
```

##### F4.7c-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.7c na gałęzi rework: urządzenie danych w InceptionScoreSplit (K-633, Z-154). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.7c. Zakres: commity z `git log --oneline --grep="^F4.7c:"`.

Oprócz punktów szablonu sprawdź:
1. InceptionScoreSplit na co najmniej 50 losowych zestawach (rozmiary, klasy, liczba podziałów, nierówne partie z resztą próbek) wobec wzoru na CPU i GPU.
2. InceptionScoreSplit w `Trainer` (D-133, pierwszy wynik w historii) z modelem na GPU: wynik jak na CPU.
3. Pozostałe użycia `backend.xp` na danych wejściowych w `lunarlearn/train/metrics/`: błąd potwierdzony sondą zapisz jako K z propozycją Z.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.8 — zamrażanie i FreezeManager (T)

**Agent · effort:** Codex · high

```text
Zadanie F4.8 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Zakres: lunarlearn/core/tensor/parameter.py (`requires_grad`), nn/optim/optimizers/base_optimizer.py i nn/module.py (`zero_grad`, `freeze`, `unfreeze`),
train/freezemanager/freezemanager.py i train/trainer.py → tests/train/test_freezemanager.py (nowy), tests/core/tensor/test_parameter.py i tests/nn/optim/test_optimizers.py.
Wyrocznia: pętla torch, w której parametry zamrożone mają `requires_grad=False` w tych samych epokach (wagi i stan optymalizatora po treningu), D-081 i D-126.
Przeczytaj w docs/STATUS.md D-081, D-124, D-126, K-590 i K-591.

1. K-591: `Parameter.requires_grad = False` ustawia `master.requires_grad`, a odczyt zwraca stan mastera. Po `backward` gradient takiego parametru nie powstaje.
   `zero_grad` optymalizatora i `Module` czyści gradient każdego parametru, także zamrożonego i z `requires_grad=False`.
2. Trening z modułem zamrożonym w epokach 0–1 i odmrożonym od epoki 2, z SGD, SGDMomentum, Adam i AdamW: wagi po 4 epokach jak w torch. Dziś gradient z okresu
   zamrożenia kumuluje się i trafia do pierwszego kroku po odmrożeniu (sonda F3.27: norma 2,38 zamiast 1,22). Momenty i liczniki optymalizatora zamrożonych parametrów
   nie zmieniają się w czasie zamrożenia, jak w torch.
3. K-590: polityki `freeze_until=k` (zamrożone w epokach < k, odmrożone od k), `unfreeze_at=k`, `freeze_from=k` i dwie polityki naraz. Cel po nazwie modułu i parametru
   (`named_modules`, `named_parameters`). Nieistniejąca nazwa daje `KeyError` z listą dostępnych. `step()` bez numeru epoki daje `TypeError`.
4. D-124 i D-126: `FreezeManager` przekazany przez `trainer.register_callbacks([...])` stosuje polityki w `on_epoch_start`: stan `frozen` w każdej epoce i wagi jak w pkt 2.
   Polityka wynika z numeru epoki, więc wznowienie z F4.3 bez stanu FreezeManagera daje te same wagi.
5. D-081: BatchNorm zamrożony przez FreezeManager aktualizuje wartości bieżące w trybie treningu, a `W` i `b` stoją. Zanik wag (AdamW, `weight_decay`) pomija zamrożone.
6. Marker `gpu`: pkt 2 w float32.
Kontrola czułości: `requires_grad` ustawiane tylko na obiekcie `Parameter`, `zero_grad` pomijające zamrożone, `freeze_until` bez odmrożenia, porównanie `<=` zamiast `<`,
polityka stosowana w `on_epoch_end` zamiast `on_epoch_start`, krok optymalizatora na zamrożonym parametrze.
```

#### F4.8N — naprawa zamrażania

**Agent · effort:** Codex · xhigh

```text
Zadanie F4.8N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Napraw: K-590, K-591 i K-632 oraz wszystkie xfaile dodane w F4.8. Kontrakt: D-081, D-124, D-126 i prompt F4.8.
Zakres zmian: lunarlearn/core/tensor/parameter.py, nn/optim/optimizers/base_optimizer.py, nn/module.py, train/freezemanager/freezemanager.py
i, jeśli to konieczne, train/trainer.py.
- `Parameter.requires_grad` jako właściwość delegująca do `master.requires_grad`. Zapis stanu zostaje w tym samym formacie.
- `zero_grad` czyści gradient wszystkich parametrów z listy, niezależnie od `requires_grad` i `frozen`.
- `FreezeManager` dziedziczy po `Callback` z F4.4, ustawia `frozen` jak `Module.freeze()`, nie zmienia `requires_grad`. Komunikat `print` zastąp mechanizmem,
  którego używa reszta `train/` (albo usuń, jeśli nie ma odpowiednika), i opisz to w commicie.
- K-632 (Z-153): cel wyszukuj w mapie nazw zbudowanej z `named_modules()` i `named_parameters()` modelu, zamiast przechodzić po nazwie przez `getattr`.
  Dzięki temu działają też indeksy `Sequential` i `ModuleList` (`0`, `0.W`). Nieznana nazwa daje `KeyError` z listą dostępnych celów.
`Parameter` należy do rdzenia: po zmianie uruchom też `pytest tests/core -m "gpu and not slow"`. Wdrożenie dopisz do D-126.
```

##### F4.8N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadań F4.8 (testy) i F4.8N (naprawa) na gałęzi rework: zamrażanie i FreezeManager. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F4.8:"` i `git log --oneline --grep="^F4.8N:"`.

Oprócz punktów szablonu sprawdź:
1. Właściwość `requires_grad` w całym rdzeniu: `checkpoint`, `no_grad()`, kopie i `Stateful.to()`, `Parameter.load_state_dict`, normalizacje wag (g w `WeightNorm`, D-122)
   i `autocast` (kopia do obliczeń).
2. Losowe harmonogramy zamrażania z każdym optymalizatorem z F3.20–F3.22 wobec pętli torch albo niezależnej pętli według D-126, na CPU i GPU.
3. Regularyzatory, LRFinder i GradsLogger przy parametrach zamrożonych i z `requires_grad=False`.
4. K-632: każda nazwa z `named_modules()` i `named_parameters()` modelu z `Sequential`, `ModuleList` i zagnieżdżonych modułów jest celem FreezeManagera
   i zamraża dokładnie te parametry, które ma pod sobą.
```

#### F4.8a — zamrażanie: leniwe warstwy, przetwarzanie gradientów i granice polityk (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F4.8a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6,
prompty F4.8 i F4.8N oraz w docs/STATUS.md D-081, D-123, D-124, D-126, D-134, K-634, K-635, K-636, Z-155 i „Przegląd F4.8N-C — zamrażanie i FreezeManager”.
Kontrakt: D-134 (uzupełnienie D-126). Nie projektuj go od nowa.
Zakres testów: tests/train/test_freezemanager.py, tests/train/gradient_processor/test_gradient_processor.py, tests/amp/test_loss_scaler.py,
tests/nn/optim/test_lr_finder.py (dopisane funkcje). Zakres naprawy: lunarlearn/train/trainer.py, train/gradient_processor/gradient_processor.py,
amp/loss_scaler.py (i amp/amp.py, jeśli to konieczne), nn/optim/lr_finder/lr_finder.py, train/freezemanager/freezemanager.py.

K-634: model bez `initialize` (np. `Dense(3)` jak w examples/) z `add("body", freeze_until=2)` trenuje `body` w epoce 0, a `add("body.W", freeze_until=2)` daje w epoce 0
KeyError, bo parametry powstają dopiero w pierwszym forwardzie. K-635: przy `clip_norm=0.05` i zamrożonym `body` (SGD, LR 0,5) `head.W` różni się od pętli torch
o 1,1e-2, a NaN/Inf w gradiencie zamrożonej warstwy odrzuca krok. K-636: `add("l", unfreeze_at=2, freeze_from=4)` nie zamraża od epoki 4.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True, reason=...) z K, które zatrzymuje test jako pierwsze.
1. K-634: model z leniwymi warstwami, FreezeManager z celem `body` i osobno `body.W` (`freeze_until=2`), 4 epoki w Trainer, SGD i AdamW: stan `frozen` w każdej epoce
   i wagi po każdej partii jak w pętli torch (wagi początkowe odczytane w `on_train_start`). DataLoader z `shuffle=True`: kolejność partii taka jak dla tego samego modelu
   zainicjalizowanego jawnie przed `train()` przy tym samym stanie RNG. Inicjalizacja w trybie eval: BatchNorm bez zmiany `running_mean` i `running_var`, Dropout bez losowania,
   tryby modułów przywrócone. Model zainicjalizowany i wznowienie z NPZ od epoki 2 (wzorzec `test_resume_at_thaw_without_callback_state`): wagi bitowo jak w treningu ciągłym.
   Iterator jednorazowy (`iter(loader) is loader`) nie traci pierwszej partii (liczba kroków jak dotąd).
2. K-635: `clip_norm` z `body` zamrożonym przez FreezeManager i przez `freeze()` warstwy (`layer.frozen`): wagi jak w torch z `requires_grad_(False)` i `clip_grad_norm_`.
   NaN w gradiencie zamrożonej warstwy przy `nan_inf_policy` "skip" i "zero" oraz w ścieżce AMP (marker `gpu`): krok niezamrożonych parametrów wykonany jak w torch.
   `centralize`, `clip_norm_per_layer`, `clip_value` i szum (`grad_noise_std` > 0) nie zmieniają gradientu zamrożonego parametru do `zero_grad`.
   `LRFinder` z zamrożoną warstwą, której gradient rośnie: `_check_grad` liczy normę tylko z niezamrożonych parametrów (wartość wobec normy liczonej w teście).
3. K-636 (tabela): każda kombinacja 1–3 argumentów `add` z epokami 0–4 wobec odczytu D-134 pkt 3 odtworzonego w teście. Stan w epokach 0–6 albo ValueError w `add`
   dla sprzecznych granic. `add` bez epok, z epoką ujemną, ułamkową, `bool` albo napisem: ValueError lub TypeError zgodnie z D-134. `numpy.integer` przechodzi.
Kontrola czułości: podgląd bez przywrócenia RNG, podgląd w trybie treningu, podgląd także dla zainicjalizowanego modelu, filtr zamrożenia tylko na parametrze (bez warstwy),
filtr tylko w `clip_norm` (bez wykrywania NaN), granice w kolejności argumentów zamiast największej przekroczonej, brak ValueError dla `unfreeze_at` < `freeze_until`.

COMMIT 2 — naprawa według D-134.
- `Trainer.train`: gdy model ma niezainicjalizowane warstwy, przed `on_train_start` zapisz stan RNG (`backend._rng_state()`), pobierz pierwszą partię z osobnego
  `iter(train_loader)` i wykonaj forward w `no_grad()` w trybie eval, jak `LRFinder._initialize`. Potem przywróć tryby modułów i stan RNG (`backend._set_rng_state`).
  Iteratora jednorazowego nie podglądaj. Opisz to w docstringu `train`.
- Przetwarzanie gradientów pomija parametry, których optymalizator nie zaktualizuje: `frozen` parametru albo warstwy z `parameters(with_layer=True)`, jak w
  `BaseOptimizer._iter_params`. Dotyczy to `GradientProcessor.process` (NaN/Inf, centralizacja, oba przycinania, wartość, szum, statystyki), decyzji o kroku w `loss_scaler`
  i `LRFinder._check_grad`. Odskalowanie AMP dzieli dalej wszystkie gradienty. Wspólny filtr w jednym miejscu, bez kopii logiki w każdym pliku.
- `FreezeManager.add` sprawdza argumenty i zapisuje granice, a `step` stosuje w każdej polityce granicę z największym k ≤ epoka (D-134 pkt 3).
Zachowaj podpisy publiczne. Docstringi po angielsku. Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-134.
```

##### F4.8a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.8a na gałęzi rework: leniwe warstwy, przetwarzanie gradientów i granice polityk FreezeManagera (K-634–K-636, Z-155, D-134).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.8a. Zakres: commity z `git log --oneline --grep="^F4.8a:"`.

Oprócz punktów szablonu sprawdź:
1. Podgląd pierwszej partii z `DataLoader` z tasowaniem, augmentacją i `drop_last`, z generatorem i z modelem zawierającym BatchNorm, Dropout i `CheckpointBlock`:
   kolejność partii, statystyki i liczba kroków jak przy modelu zainicjalizowanym jawnie, na CPU i GPU.
2. Losowe harmonogramy zamrażania z `clip_norm`, `centralize`, szumem i AMP wobec pętli torch z `requires_grad_(False)`.
3. Granice polityk: losowe zestawy argumentów wobec odczytu D-134, także kilka polityk na tym samym celu.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.9 — regularyzatory aktywacji (T)

**Agent · effort:** Codex · high

```text
Zadanie F4.9 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Zakres: lunarlearn/nn/regularizers/activity.py, noise.py, activation_hook.py, fisher_logit_trace.py i contractive.py, nn/layers/base_layer.py (wywołanie warstwy),
nn/module.py i train/trainer.py → tests/nn/regularizers/test_activity_regularizers.py (nowy).
Wyrocznia: kara liczona w torch na wyjściu odpowiadającej warstwy i wagi po krokach SGD przy stracie z karą, D-008 i D-127.
Przeczytaj w docs/STATUS.md D-008, D-077, D-091, D-127 i K-398.

1. K-398 (D-127): `Activity` w trybach `l1` i `l2` jako `activity_regularizer` warstwy `Dense` i `Conv2D`: wagi po 3 krokach SGD w `Trainer` jak w pętli torch
   ze stratą + karą na wyjściu tej warstwy. Także z akumulacją (kara z każdej mikropartii) i z AMP (marker `gpu`).
2. W `no_grad()`, w trybie ewaluacji i w `Trainer.evaluate` kara nie powstaje (strata `evaluate` jak bez kary). Po kroku lista kar oczekujących jest pusta.
   Przy wyłączonym `gc` wyjście warstwy znika po `backward` (`weakref`, wzorzec F3.14b), a forward bez `backward` nie zostawia grafu.
3. `ActivationHook(func)`: wynik `func` na wyjściu warstwy jak w torch.
4. `Noise`: tryb `additive` według docstringu (λ·mean(|A + szum|)), tryb `consistency` = λ·mean((f(x + σε) − f(x))²) z tym samym ε (stały seed). Kara zależy od wag:
   gradient wag ≠ 0 i równy torch.
5. `FisherLogit` przypięty do warstwy z prawdopodobieństwami (softmax albo sigmoid): λ·Σ p(1 − p) z redukcją z docstringu, jak w torch.
6. `Contractive` w treningu daje `NotImplementedError` z informacją o pochodnych drugiego rzędu (D-008, F8).
7. Kara wag `regularizer` na tej samej warstwie działa dalej i sumuje się z karą aktywacji.
Kontrola czułości: kara z wyjścia innej warstwy, kara liczona też w ewaluacji, lista kar nieczyszczona (podwójna kara w następnym kroku), `consistency` bez drugiego
forwardu, kara poza stratą skalowaną w AMP.
```

#### F4.9N — naprawa regularyzatorów aktywacji

**Agent · effort:** Codex · high

```text
Zadanie F4.9N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Napraw: K-398 oraz wszystkie xfaile dodane w F4.9. Kontrakt: D-008, D-127 i prompt F4.9.
Zakres zmian: lunarlearn/nn/regularizers/activity.py, noise.py, activation_hook.py, fisher_logit_trace.py, contractive.py, base_regularizer.py (tylko wspólny interfejs),
nn/layers/base_layer.py, nn/module.py i train/trainer.py.
- Karę licz w jednym miejscu wywołania warstwy, zaraz po forwardzie, tylko w trybie treningu z włączonym gradientem. Wyjścia nie przechowuj.
- `Module` zbiera i czyści kary oczekujące. `Trainer` dodaje ich sumę do straty przed `backward` na tej samej ścieżce co globalny regularyzator (AMP, akumulacja).
- Regularyzatory dostają wyjście warstwy (i dla `Noise` wejście), a nie czytają `layer.A`. `Contractive` zgłasza `NotImplementedError` i trafia na listę zamrożonych
  modułów w STATUS.md (D-008).
Nowy atrybut `activity_regularizer` to zmiana publicznego API: opisz go w docstringu `BaseLayer` i dopisz wdrożenie do D-127.
```

##### F4.9N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F4.9 (testy) i F4.9N (naprawa) na gałęzi rework: regularyzatory aktywacji. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F4.9:"` i `git log --oneline --grep="^F4.9N:"`.

Oprócz punktów szablonu sprawdź:
1. Kara w modelach złożonych: warstwa wewnątrz `Sequential`, `CheckpointBlock` (rekalkulacja nie może dodać kary drugi raz), `SharedBlock` i wrapper `SpectralNorm`.
2. Pamięć przy wyłączonym `gc` po 20 krokach na GPU: stałe użycie puli CuPy (wzorzec F3.14b).
3. `LRFinder` i `evaluate` przy warstwach z karą aktywacji.
```

#### F4.9a — kary aktywacji w `checkpoint` i w `LRFinder` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F4.9a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6,
prompty F4.9, F4.9N i F4.9N-C oraz w docs/STATUS.md D-008, D-127, D-135, D-136 (pkt 1–2), K-637, K-638, Z-157 i „Przegląd F4.9N-C — regularyzatory aktywacji”.
Kontrakt: D-136 pkt 1–2. Nie projektuj go od nowa.
Zakres testów: tests/nn/regularizers/test_activity_regularizers.py, tests/nn/optim/test_lr_finder.py (dopisane funkcje).
Zakres naprawy: lunarlearn/nn/layers/base_layer.py (wywołanie warstwy), nn/optim/lr_finder/lr_finder.py, docstringi `CheckpointBlock`
(nn/layers/checkpoint_block.py) i `checkpoint` (core/tensor/utils.py) bez zmian w ich logice.

K-637: przy zerowej stracie głównej i karze 0,5·mean(|A|) na `Dense` wewnątrz `CheckpointBlock` gradient W jest zerowy (w `Sequential` maks. |∂L/∂W| ≠ 0),
bo pierwszy przebieg `checkpoint` działa bez gradientu, a rekalkulacja zostawia jedną spóźnioną karę. `Noise` w bloku na GPU przerywa rekalkulację RuntimeError
z zapisu RNG. K-638: `LRFinder._sweep` nie zbiera kar, więc przy zerowej stracie głównej historia zawiera same zera, a na kopii modelu zostaje kara z każdego kroku.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True, reason=...) z K, które zatrzymuje test jako pierwsze.
1. K-637: `Activity` (`l1`, `l2`), `Noise` (oba tryby) i `ActivationHook` jako `activity_regularizer` warstwy wewnątrz `CheckpointBlock`, także zagnieżdżonej
   w `Sequential` w bloku, i w bezpośrednim `checkpoint(fn, x)`. Forward w trybie treningu z gradientem daje `NotImplementedError` z D-136 pkt 1 (klasa warstwy,
   odesłanie do F8, obejście). Lista kar oczekujących pusta, wagi bez zmian, także w `Trainer` (błąd w pierwszej partii, `_clear_group` jak przy innym wyjątku).
   Marker `gpu`: `Noise` na GPU daje ten sam `NotImplementedError` zamiast RuntimeError z zapisu RNG.
2. Bez zmian zachowania: kara na samym `CheckpointBlock` (wyjście bloku) jak w torch; warstwa z karą w bloku w trybie eval, w jawnym `no_grad()` i w `Trainer.evaluate`
   bez błędu i bez kary; pierwszy forward bloku z leniwymi warstwami (`_warm_up` w eval i `no_grad`) bez błędu. Rekalkulacja nie dodaje kary: kara ustawiona
   na warstwie w bloku między forwardem a `backward` nie zostawia po `backward` kary oczekującej, a gradient jest jak bez niej.
3. K-638: `LRFinder` (`find`) z warstwą z `Activity` (`l2`) przy zerowej stracie głównej i β = 0: w każdym kroku historia `loss` równa stracie z karą z pętli torch
   (SGD, ten sam harmonogram LR, wagi początkowe skopiowane). Kara z jawnego forwardu oryginału w trybie treningu przed `find` nie trafia do pierwszej straty.
   Po `find` i po każdym przerwaniu przeglądu (rozbieżna strata w `_check_loss`, gradient w `_check_grad`, wyjątek w `loss_fn`) oryginał i kopia nie mają kar
   oczekujących. Marker `gpu`: z AMP kara wchodzi do straty przed `scale_loss` (historia jak bez AMP w tolerancji wag AMP z F4.9).
Kontrola czułości: brak kontroli przebiegu `checkpoint` bez gradientu (powrót do cichego pominięcia), kontrola tylko w rekalkulacji, błąd także w eval albo w jawnym
`no_grad()`, kara dodana w rekalkulacji, kara w LRFinder po `_check_loss`, kara po `scale_loss`, brak odrzucenia kar przed forwardem, brak sprzątania po przerwaniu.

COMMIT 2 — naprawa według D-136 pkt 1–2.
- `BaseLayer.__call__`: warstwa z `activity_regularizer` w trybie treningu w przebiegu `checkpoint` bez gradientu (`backend._CHECKPOINT_NO_GRAD`) zgłasza
  `NotImplementedError` przed swoim forwardem. W rekalkulacji (`_checkpoint_scope` z `recomputing=True`) kara nie powstaje. Jawne `no_grad()` użytkownika
  i tryb eval działają jak dotąd.
- `LRFinder._sweep`: przed forwardem odrzuć kary oczekujące modelu kopii (`pop_activity_penalties()`), po stracie dodaj sumę kar partii przed `_check_loss`
  i `scale_loss`, tak jak `Trainer`. Przy przerwaniu i wyjątku odrzuć kary w `finally`. Opisz to w docstringu `find`.
- Docstringi `CheckpointBlock` i `checkpoint`: kara aktywacji wewnątrz segmentu jest nieobsługiwana do F8 (D-008), kara na samym bloku działa.
Zachowaj podpisy publiczne. Docstringi po angielsku. Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-136.
```

##### F4.9a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.9a na gałęzi rework: kary aktywacji w `checkpoint` i w `LRFinder` (K-637, K-638, Z-157, D-136 pkt 1–2).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.9a. Zakres: commity z `git log --oneline --grep="^F4.9a:"`.

Oprócz punktów szablonu sprawdź:
1. Zagnieżdżone segmenty `checkpoint`, `CheckpointBlock` w `SharedBlock` i `SpectralNorm`, AMP i akumulację: błąd pojawia się tylko tam, gdzie kara by zginęła.
2. `LRFinder` z `with_amp`, `check_grad` i modelem z leniwymi warstwami wobec pętli torch, na CPU i GPU.
3. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.9b — kara własna `ModuleList`, urządzenie `FisherLogit` i rola kary w `regularizer` (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.9b (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6,
prompty F4.9, F4.9N, F4.9N-C i F4.4b oraz w docs/STATUS.md D-123, D-127, D-134, D-136 (pkt 3–5), K-639, K-642, K-643, Z-158 i „Przegląd F4.9N-C — regularyzatory aktywacji”.
Kontrakt: D-136 pkt 3–5. Nie projektuj go od nowa.
Zakres testów: tests/nn/regularizers/test_activity_regularizers.py, tests/nn/test_container.py (dopisane funkcje).
Zakres naprawy: lunarlearn/nn/container.py (`ModuleList`), nn/regularizers/fisher_logit_trace.py, nn/regularizers/base_regularizer.py (wspólny pomocnik kontroli roli),
train/trainer.py (wywołanie kontroli).

K-639: `ModuleList` ma własne `__call__`, które omija `BaseLayer.__call__`, a `_named_state_items` pomija konfigurację kary. Dla wyjścia [[2, 2]] i `Activity(0.5, 'l2')`
na liście brak kary (wzór daje 2) i brak klucza w stanie. K-642: jedynka w `FisherLogit` powstaje na aktywnym urządzeniu, więc prawdopodobieństwa CPU przy aktywnym GPU
i odwrotnie dają RuntimeError o dwóch urządzeniach. K-643: `layer.regularizer = Activity()` bez globalnej kary wag przechodzi po cichu (zerowy gradient przy zerowej stracie głównej).

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True, reason=...) z K, które zatrzymuje test jako pierwsze.
1. K-639: `Activity` (`l1`, `l2`) jako `activity_regularizer` samej `ModuleList` (także obok kar dzieci): kara i wagi po 3 krokach SGD w `Trainer` jak w torch
   (kara na wyjściu listy + kary dzieci, każda raz). Dodatkowe argumenty wywołania trafiają do każdego dziecka jak dotąd. Stan: klucz kary listy w `state_dict`,
   cykl zapis → odczyt (także plik NPZ) odtwarza λ i tryb, stan bez tego klucza wczytuje się jak dotąd (D-123). Testy stanu `ModuleList` z F4.1, F4.1a i F4.4b przechodzą bez zmian.
2. K-642: `FisherLogit` (`mean`, `sum`) na prawdopodobieństwach CPU przy aktywnym GPU i CuPy przy aktywnym CPU (marker `gpu`): kara i gradient wobec wzoru
   λ·Σ p(1 − p) w float64, wynik na urządzeniu wejścia. Na CPU także float16 i float32 (dtype kary jak wyjście).
3. K-643: kara aktywacji (`Activity`, `Noise`, `ActivationHook`, `FisherLogit`) jako `regularizer` warstwy albo parametru, bez globalnej kary wag: `Trainer.train` zgłasza
   `TypeError` z podpowiedzią z D-127 przed pierwszym krokiem, także przy leniwych warstwach (po inicjalizacji D-134) i z karą na parametrze zagnieżdżonego modułu.
   Wagi i stan RNG bez zmian. Kara wag w `regularizer` i kara aktywacji w `activity_regularizer` działają jak dotąd.
Kontrola czułości: `ModuleList.__call__` bez kary, stan listy bez kary, jedynka na aktywnym urządzeniu, kontrola roli tylko przy globalnej karze, kontrola tylko warstwy
(bez parametru), kontrola przed inicjalizacją leniwych warstw.

COMMIT 2 — naprawa według D-136 pkt 3–5.
- `ModuleList`: usuń własne `__call__`, żeby działało `BaseLayer.__call__` (kara, stan odłożony). `_named_state_items` zwraca też regularyzatory warstwy ze stanem
  (`regularizer`, `activity_regularizer`) jak `BaseLayer._named_state_items`, bez `_activity_penalties`.
- `FisherLogit.activity_loss`: jedynka na urządzeniu i w dtype wyjścia (np. `1.0 - output`).
- `base_regularizer.py`: jeden pomocnik, który przechodzi `parameters(with_layer=True)` modelu i zgłasza `TypeError` (komunikat `_misuse_message()`), gdy kara aktywacji
  jest `regularizer` warstwy albo parametru. `Trainer.train` wywołuje go po inicjalizacji leniwych warstw, a przed `on_train_start`, niezależnie od globalnej kary.
Zachowaj podpisy publiczne. Docstringi po angielsku. Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-136.
```

##### F4.9b-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.9b na gałęzi rework: kara własna `ModuleList`, urządzenie `FisherLogit` i rola kary w `regularizer` (K-639, K-642, K-643, Z-158, D-136 pkt 3–5).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.9b. Zakres: commity z `git log --oneline --grep="^F4.9b:"`.

Oprócz punktów szablonu sprawdź:
1. `ModuleList` w modelach z `named_modules`, FreezeManagerem (cele po indeksach, K-632), `CheckpointBlock` i stanem odłożonym przed pierwszym forwardem (F4.1a).
2. Inne kontenery i wrappery z własnym `__call__`, które omijają `BaseLayer.__call__` (szukaj w `nn/`): zapisz jako K, nie naprawiaj.
3. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.9c — drugi forward `Noise` w trybie `consistency` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F4.9c (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6,
prompty F4.9, F4.9N, F4.9N-C, F4.9a i F4.9b oraz w docs/STATUS.md D-127, D-135, D-136 (pkt 6–7), K-640, K-641, Z-159 i „Przegląd F4.9N-C — regularyzatory aktywacji”.
Kontrakt: D-136 pkt 6–7. Nie projektuj go od nowa.
Zakres testów: tests/nn/regularizers/test_activity_regularizers.py (dopisane funkcje).
Zakres naprawy: lunarlearn/nn/regularizers/noise.py, nn/regularizers/base_regularizer.py (interfejs `activity_loss`), activity.py, activation_hook.py
i fisher_logit_trace.py (tylko podpis `activity_loss`), nn/layers/base_layer.py (wywołanie warstwy).

K-640: drugi forward `Noise` na wrapperze uruchamia `__call__` potomka i dopisuje jego karę. `SharedBlock(Dense)`, W = diag(2, 1), x = [[1, 2]], σ = 0, `Activity(0.5, 'l2')`
na dziecku daje kary [0, 2, 2] i gradient W [[2, 4], [2, 4]] zamiast [[1, 2], [1, 2]]. Także w `SpectralNorm`. K-641: drugi forward powtarza tylko pierwszy argument.
`RNN(1, bias=False)`, obie wagi 1, x = 0, `initial_state` = 1, λ = 1, σ = 0 daje tanh²(1) zamiast 0, bo drugi przebieg zaczyna od stanu 0.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True, reason=...) z K, które zatrzymuje test jako pierwsze.
1. K-640: `Noise(mode='consistency')` na `SharedBlock`, `SpectralNorm` i `ModuleList` (po F4.9b) z `Activity` na dziecku. Przy σ = 0 kara `Noise` wynosi 0, a lista kar
   i gradient W są jak bez `Noise` (wartości ze wzoru w teście). Przy σ > 0 kara i wagi po 3 krokach SGD w `Trainer` wobec torch z tym samym ε (stały seed),
   kara dziecka liczona raz, z pierwszego przebiegu. Gradient płynie przez oba przebiegi.
2. K-641: `RNN` z jawnym `initial_state` i warstwa z argumentem nazwanym: przy σ = 0 kara 0, przy σ > 0 wartość wobec torch z tymi samymi argumentami w obu przebiegach.
   Wywołanie, którego nie da się powtórzyć (wyjście inne niż `Tensor`, inny kształt wyjścia drugiego przebiegu): błąd z D-136 pkt 7 z nazwą warstwy i podpowiedzią
   trybu `additive`. Lista kar pusta po błędzie.
3. Bez zmian zachowania: `Activity`, `ActivationHook`, `FisherLogit` i `Noise(mode='additive')` jak w testach F4.9, także na warstwach z dodatkowymi argumentami.
   Własna podklasa `ActivityRegularizer` z podpisem `activity_loss(self, output, inputs, layer)` działa na warstwie wywołanej bez dodatkowych argumentów.
Kontrola czułości: wyłączenie zbierania kar na stałe (a nie tylko na czas drugiego forwardu), wyłączenie także dla pierwszego przebiegu, brak przywrócenia po wyjątku
w drugim forwardzie, drugi forward bez pozostałych argumentów, drugi forward w `no_grad()`.

COMMIT 2 — naprawa według D-136 pkt 6–7.
- `BaseLayer.__call__` przekazuje do `activity_loss` pozostałe argumenty wywołania (`*args`, `**kwargs`) tylko wtedy, gdy są. `Activity`, `ActivationHook` i `FisherLogit`
  je przyjmują i pomijają.
- `Noise`: drugi forward z tymi samymi pozostałymi argumentami, z gradientem, w zasięgu, który na czas tego forwardu wyłącza zbieranie kar w `BaseLayer.__call__`
  (zmienna kontekstu w base_layer.py, przywracana w `finally`). Kontrola wyjścia drugiego przebiegu według D-136 pkt 7. Uzupełnij docstring (efekty uboczne drugiego przebiegu
  bez zmian: BatchNorm i iteracja potęgowa jak dotąd).
Rozszerzenie podpisu `activity_loss` to zmiana publicznego API: opisz ją w docstringu `ActivityRegularizer`. Docstringi po angielsku.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wdrożenie dopisz do D-136.
```

##### F4.9c-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.9c na gałęzi rework: drugi forward `Noise` w trybie `consistency` (K-640, K-641, Z-159, D-136 pkt 6–7).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.9c. Zakres: commity z `git log --oneline --grep="^F4.9c:"`.

Oprócz punktów szablonu sprawdź:
1. `Noise` na warstwach z dziećmi z karami (`Sequential` w `SharedBlock`, zagnieżdżone wrappery), z AMP i akumulacją, na CPU i GPU.
2. Zasięg wyłączenia zbierania kar przy wyjątku, w wątkach i przy zagnieżdżonym `Noise` (kara `Noise` na dziecku warstwy z `Noise`).
3. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.10 — pomiar AMP i benchmark CPU vs GPU (S)

**Agent · effort:** Codex · high · **pod RTX 4090** (pod tworzy i zatrzymuje właściciel, `docs/REMOTE_GPU.md` §5, D-090)

```text
Zadanie F4.10 (typ S — pomiar i skrypt, bez zmian w kodzie biblioteki i istniejących testach). Przeczytaj docs/STATUS.md (Z-095, D-094, „Punkt kontrolny F3”),
AGENTS.md §4.1 i opis F4.10 w docs/PLAN.md §4. Przebiegi na podzie przez `python scripts/remote_gpu.py start` (nazwy `F4.10-<wariant>`).

1. Skrypt `scripts/benchmark.py` (nowy, czysty dla ruff): czas kroku treningu MLP (M1), CNN (M2) i GPT (M3) w float32 z AMP i bez, oraz forward i backward wybranych op-ów
   (matmul, conv2d przez im2col, softmax, LayerNorm, GELU, krok Adama) dla kilku rozmiarów, na CPU i GPU. Rozgrzewka, synchronizacja (`synchronize()`), mediana z powtórzeń,
   wynik w JSON z urządzeniem i wersją kodu. Tryb `--quick` na CPU poniżej 5 s z testem w tests/scripts/.
2. Z-095, profil AMP na RTX 4090: udział mnożeń macierzy, im2col/col2im, normalizacji, konwersji typów (`astype`), kontroli gradientów w `amp/loss_scaler.py`
   i synchronizacji w kroku M2 i M3 (`cupyx.profiler.benchmark`, `cupy.cuda.Event`, `nsys`, jeśli jest na podzie; nic nie instaluj). Czy GEMM float16 na kształtach M3
   jest szybszy od float32 (Tensor Cores)? W F3.27 na jednym podzie AMP wydłużał krok M3 o ok. 57%, a epokę M2 o ok. 6%.
3. Benchmark CPU podu vs RTX 4090 (i GTX 1060 lokalnie, zapis osobno, AGENTS.md §4.1).
4. STATUS.md: tabele z urządzeniem i wersją kodu, lista przyczyn spowolnienia AMP według zmierzonego udziału czasu i propozycja kolejności optymalizacji dla F8 jako Z.
Na końcu `pytest` i `ruff check lunarlearn tests scripts`. Poda nie zatrzymuj, w raporcie podaj czasy przebiegów (UTC) i stan poda z MCP.
```

#### F4.10a — sumy z rozproszeniem w typie mastera (T+N)

**Agent · effort:** Codex · high · **pod RTX 4090** do pomiaru po naprawie (bez poda pomiar na GTX 1060, a brakujące przebiegi zapisz w STATUS.md)

```text
Zadanie F4.10a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F4” w §6,
prompt F4.10 oraz w docs/STATUS.md D-137, K-645, Z-162 i sekcję „F4.10 — pomiar AMP (Z-095) i benchmark CPU vs GPU”.
Kontrakt: D-137 pkt 1. Nie projektuj go od nowa.
Zakres testów: nowy plik tests/core/tensor/test_scatter_add_precision.py (albo dopisane funkcje w istniejącym pliku testów tych op-ów) i tests/amp/test_amp.py.
Zakres naprawy: lunarlearn/core/tensor/ops.py (backward `slice`, `gather`, `pad`, `repeat`), lunarlearn/core/tensor/utils.py (`_scatter_add_flat`,
`_linear_resize`), ewentualnie jeden wspólny pomocnik w core/tensor/utils.py.

K-645: pod AMP `Embedding` indeksuje tablicę float16, a backward `slice` sumuje gradienty powtarzających się ID przez `xp.add.at` na buforze float16.
Tak samo col2im pod AMP. Operacje atomowe float16 na tych samych adresach się kolejkują: backward `Embedding` 65×128 dla ID 64×128 o częstościach tekstu
trwa 11,15 ms wobec 0,052 ms w float32 (RTX 4090), ok. 80% spowolnienia M3 z AMP. Suma tysięcy składników w float16 traci też dokładność: od 2048
dodanie 1 zaokrągla się z powrotem do 2048.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True, reason="K-645").
1. Na CPU w float16 (NumPy `add.at` też sumuje w float16): `W[x]` dla `W` (4, 8) w float16 z `requires_grad`, x z 4096 powtórzeniami ID 1 i 3 innymi ID,
   backward z gradientem 1: wiersz 1 gradientu = 4096 (dokładnie), pozostałe wiersze jak suma w float64 z torch `index_add_` po rzutowaniu na float16.
   To samo dla `gather` (oś 0 i `dim=None`), `pad` w trybie z sumowaniem (`reflect`, `symmetric` albo ten, który używa `add.at`), `repeat` i col2im
   (`ops.col2im` 2D dla okien nakładających się co najmniej 2048 razy albo mniejszy przypadek z wartościami, na których float16 zaokrągla sumę częściową).
   Wynik ma dtype float16 jak dziś. Bufor float32 i float64: wynik jak dziś (bez nowego rzutowania).
2. Marker `gpu`: te same przypadki na CuPy, oraz `Embedding` pod `autocast` ze stratą skalowaną przez `amp.scale_loss`: gradient W (master float32)
   równy sumie w float64 w tolerancji jednego zaokrąglenia float16 wyniku, także przy skali 65536 bez przepełnienia tam, gdzie suma mieści się w float16.
3. Bez zmian: kolejność sumowania nie wpływa na wynik w float32 (dotychczasowe testy `slice`, `gather`, `pad`, `repeat`, im2col przechodzą bez zmian).
Kontrola czułości: suma w float16 tylko w jednym z miejsc z zakresu, rzutowanie po każdym składniku zamiast na końcu, bufor pomocniczy dla float32 z innym dtype wyniku,
pominięcie transpozycji col2im.

COMMIT 2 — naprawa według D-137 pkt 1.
- Każda suma z rozproszeniem do bufora float16 (`backend.C_DTYPE`) liczy w `backend.DTYPE` i rzutuje wynik raz, na końcu, na dtype bufora.
  Dla float32 i float64 kod działa jak dziś. Polityka AMP (`FP16_SAFE`), dtype gradientów i publiczne API bez zmian.
- Komentarz przy pomocniku wyjaśnia oba powody: dokładność (2048 + 1 = 2048 w float16) i szybkość (operacje atomowe float16 na tych samych adresach).
Pomiar: `python scripts/benchmark.py --device gpu --suite ops --ops embedding conv2d_im2col` i `--suite models --models m2 m3` przed i po naprawie (pod: przez `start`,
nazwy `F4.10a-<wariant>`; bez poda GTX 1060 z zastrzeżeniem o zegarze z STATUS.md „F4.10”). Oczekiwanie: backward `Embedding` z AMP blisko float32, krok M3 z AMP ok. 35 ms
na RTX 4090. Wyniki z urządzeniem i wersją kodu w STATUS.md. Na końcu `pytest`, `pytest -m "gpu and not slow"`, na podzie pełne `pytest -m gpu`,
i `ruff check lunarlearn tests scripts`. Wdrożenie dopisz do D-137.
```

##### F4.10a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10a na gałęzi rework: sumy z rozproszeniem w typie mastera (K-645, Z-162, D-137 pkt 1).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F4” w §6 i prompt F4.10a. Zakres: commity z `git log --oneline --grep="^F4.10a:"`.

Oprócz punktów szablonu sprawdź:
1. Wszystkie wywołania `add.at` i `_scatter_add_flat` w `lunarlearn/core/` (`grep`), także 1D i 3D oraz transpozycje: żadne nie sumuje już w float16.
2. Bufor float16 poza AMP (jawny dtype float16) i tablice nieciągłe (`reshape(-1)` jako widok w `gather`): wynik trafia do właściwego bufora.
3. Pomiar z `scripts/benchmark.py` w STATUS.md: urządzenie, wersja kodu, M3 z AMP i bez.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### Optymalizacje F4.10b–F4.10e — wspólne zasady (D-138)

Osiem zadań (F4.10b, F4.10c, F4.10c2, F4.10d, F4.10d2, F4.10e, F4.10f, F4.10g) wprowadza zmiany z pomiaru F4.10 (D-137 pkt 2, STATUS.md „F4.10 — pomiar AMP”), F4.10c (Z-166), F4.10d (Z-171, Z-172), F4.10d2 (Z-173), F4.10e (Z-175, Z-177, Z-178) i F4.10f-C (Z-179). Każdy prompt zaczyna się od przeczytania tych zasad.
- **Cel:** krótszy krok treningu przy tych samych wynikach i tym samym publicznym API. Nowa wersja ma być co najmniej tak czytelna jak stara. Komentarz w kodzie
  wyjaśnia matematykę i to, dlaczego tak jest szybciej, bo to materiał na stronę. Bez własnych kerneli (`ElementwiseKernel`, `RawKernel`, `cupy.fuse`):
  to zadanie [PLAN] w F8 (D-026).
- **Commit 1, testy ochronne:** testy z wyrocznią (torch, `check_grad` w float64) dla każdej zmienianej ścieżki, także dla przypadków brzegowych kodu,
  który zmienisz. Przechodzą na obecnym kodzie. Najpierw sprawdź, co już jest w testach, i dopisz tylko brakujące. Kontrola czułości jak w §5.1 pkt 4a,
  z listą zepsutych wersji podaną w prompcie. Test, który pada na obecnym kodzie, to nowy błąd: zapisz K i oznacz test `xfail(strict=True)` (AGENTS.md §5 pkt 8).
  Żadnych asercji czasu w testach. Wyjątek to test K-646 w F4.10c, który liczy odczyty na host, a nie czas.
- **Commity 2+, zmiany:** jeden punkt promptu = jeden commit `<ID>: …`, żeby każdą zmianę dało się zmierzyć i wycofać osobno. Testy bez zmian,
  poza zdjęciem markera xfail naprawionego K.
- **Pomiar:** przed pierwszą zmianą i po ostatniej, z tymi samymi argumentami: `python scripts/benchmark.py --device gpu --suite models --amp both`,
  op-y z zakresu (`--suite ops --ops …`) i `--profile m2|m3` dla kategorii. Na podzie przez `start`, nazwy `<ID>-before` i `<ID>-after`, a gdy prompt tego wymaga,
  także CPU poda. Bez poda pomiar na GTX 1060 (z zastrzeżeniem o zegarze, STATUS.md „F4.10”) i na CPU lokalnym. W STATUS.md tabela przed/po z urządzeniem
  i wersją kodu. Liczby oczekiwane w promptach to szacunki z F4.10, a nie kryteria.
- **Punkt stopu:** jeśli któryś model jest wolniejszy o ponad 3% (mediana, to samo urządzenie), albo zmiana wymaga innego wyniku testu, innego dtype obliczeń
  pod AMP lub zmiany publicznego API, zatrzymaj się i opisz warianty. Mniejszy zysk niż szacunek to nie błąd, tylko zapis w STATUS.md.
- **Koniec:** `pytest`, `pytest -m "gpu and not slow"`, na podzie pełne `pytest -m gpu` i `ruff check lunarlearn tests scripts`. Wdrożenie dopisz do D-138.

#### F4.10b — drobne przyspieszenia: wątki BLAS, sześcian w GELU, bufor rotary i maski (S+N)

**Agent · effort:** Codex · high · **pod RTX 4090** do pomiaru (bez poda GTX 1060 i CPU lokalny)

```text
Zadanie F4.10b (S+N: trzy małe zmiany w jednej sesji, commit na punkt). Przeczytaj „Optymalizacje F4.10b–F4.10e — wspólne zasady” w docs/PLAN.md §6,
wstęp „Faza F4”, a w docs/STATUS.md D-138, Z-163 i sekcję „F4.10 — pomiar AMP (Z-095) i benchmark CPU vs GPU”. Przebiegi na podzie: AGENTS.md §4.1.

1. Wątki BLAS na podzie (Z-163, typ S). CPU poda ma limit cgroup 13,6 CPU, a OpenBLAS widzi 32 i startuje 32 wątki: krok M3 na CPU trwa 4481 ms,
   a z `OPENBLAS_NUM_THREADS=12` 665 ms (M2 1721 → 1180 ms). W `scripts/remote_gpu.py` (`env_prelude`) ustaw `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`
   i `MKL_NUM_THREADS` na liczbę CPU z limitu cgroup, zaokrągloną w dół i nie mniejszą niż 1 (v2: `/sys/fs/cgroup/cpu.max`, v1: `cpu.cfs_quota_us`/`cpu.cfs_period_us`).
   Rób to tylko wtedy, gdy zmienna nie jest już ustawiona, a limit istnieje. Bez zmian w `scripts/remote_gpu_setup.sh`. Test w tests/scripts/test_remote_gpu.py
   dla obu wersji cgroup, braku limitu i zmiennej ustawionej wcześniej (ścieżki cgroup podstawione w teście). Opis w docs/REMOTE_GPU.md.
   Pomiar: `--device cpu --suite models` na podzie bez ręcznego ustawiania wątków ma dać wynik bliski `F4.10-cpu12`.
2. Sześcian w GELU (N). `nn/activations/activations.py:231` liczy `x ** 3` przez ogólne `power`. Na CPU forward GELU 64×128×512 trwa 197 ms wobec 21,7 ms backwardu.
   Pod AMP `power` jest w FP32_FORCE, więc sześcian liczy się dziś w float32. Zwykłe `x * x * x` poszłoby przez `multiply` z FP16_SAFE i przepełniało się w float16
   od |x| ≈ 40, a w backwardzie dawało 0 · inf = NaN. Zachowaj dtype obliczeń pod AMP. Proponowany sposób: w `_power_impl` (core/tensor/ops.py) dla skalarnego,
   nieśledzonego wykładnika 2 albo 3 licz forward mnożeniem tablic, z komentarzem, czemu ogólna potęga NumPy jest wolna. Nazwa op-u i polityka AMP się nie zmieniają.
   Inny sposób wybierz tylko z uzasadnieniem w commicie. Testy: GELU (`approximate=True`) wobec torch i `check_grad`, `power` z wykładnikami 2, 3 i 2.5,
   ujemne podstawy, zero, wykładnik jako tensor śledzony (ścieżka bez zmian), pod AMP dtype wyniku i brak przepełnienia dla |x| = 100.
3. Bufor rotary i maski (N). `_rotate_pairs` (nn/transformer/utils/positional_encoding.py:12–16) w każdym wywołaniu liczy pozycje, częstotliwości, `cos` i `sin`,
   czyli dwa razy na warstwę attention w każdym kroku. `make_causal_mask` (nn/transformer/utils/masks.py:16) w każdym forwardzie buduje `tril(ones)`.
   Trzymaj te tablice w małym, ograniczonym buforze. Klucz zawiera wszystko, od czego zależy wynik: `start_pos`, długość, wymiar, dtype, moduł tablic
   i urządzenie CuPy. Stan backendu czytaj w chwili wywołania (AGENTS.md §6, `tests/test_backend_guard.py`). Tablic z bufora nikt nie może modyfikować w miejscu:
   sprawdź wywołujących (`merge_masks`, operacje na masce w attention). Testy: wynik identyczny jak bez bufora po zmianie CPU ↔ GPU i float32 ↔ float64,
   z `start_pos` > 0 (cache KV), dla dwóch długości w jednym procesie, a także rozmiar bufora ograniczony. Pomiar: kategoria attention w `--profile m3`
   (F4.10: 6,9 ms hosta i 3,0 ms kerneli na krok).
Kontrola czułości: limit cgroup bez zaokrąglenia w dół, nadpisana zmienna ustawiona wcześniej; wykładnik 3 liczony jako `a * a`; klucz bufora bez dtype,
bez urządzenia albo bez `start_pos`.
Pomiar: na podzie `--suite models --amp both` i `--suite ops --ops gelu` przed i po, na CPU poda (punkt 1) i lokalnie na CPU (punkt 2).
```

##### F4.10b-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10b na gałęzi rework: wątki BLAS na podzie, sześcian w `power` i bufor rotary oraz maski (D-138, Z-163).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wspólne zasady optymalizacji i prompt F4.10b. Zakres: commity z `git log --oneline --grep="^F4.10b:"`.

Oprócz punktów szablonu sprawdź:
1. Bufor nie zwraca tablicy z innego urządzenia ani dtype i nikt nie modyfikuje jej w miejscu (także `ScaledDotProductAttention` z maską i z cache KV).
2. `power` pod AMP liczy w tym samym dtype co przed zmianą, a backward dla wykładnika 2 i 3 jest bez zmian.
3. Preludium `remote_gpu.py` działa także bez katalogu cgroup i nie nadpisuje zmiennych ustawionych przez użytkownika.
4. Pomiar przed/po w STATUS.md: urządzenie, wersja kodu.
```

#### F4.10c — synchronizacje w kroku i rzutowania AMP (T+N)

**Agent · effort:** Codex · xhigh · **pod RTX 4090** (bez poda GTX 1060, a brakujące przebiegi zapisz w STATUS.md)

```text
Zadanie F4.10c (typ T+N, optymalizacja). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj „Optymalizacje F4.10b–F4.10e — wspólne zasady” w §6,
wstęp „Faza F4”, a w docs/STATUS.md D-138, D-137, K-646, D-124, D-125 i sekcję „F4.10 — pomiar AMP (Z-095) i benchmark CPU vs GPU”.
Zakres: lunarlearn/train/gradient_processor/gradient_processor.py, lunarlearn/amp/loss_scaler.py, lunarlearn/amp/amp.py, lunarlearn/core/tensor/parameter.py,
miejsca rzutowań w warstwach, które wskaże pomiar, docstringi AMP oraz scripts/benchmark.py i tests/scripts/test_benchmark.py (punkt 3).

1. K-646, synchronizacje. Każdy krok `Trainer` robi dwa odczyty na host na parametr w `GradientProcessor.process`: `_detect_invalid` (`isfinite(g).all()`
   osobno dla każdego gradientu) i `_update_grad_norm_stats` (`float(...)` na parametr). Z AMP `check_if_safe` dokłada jeden odczyt na parametr.
   W M3 to 104 kopie GPU→host na krok bez AMP i 154 z AMP. Każda zatrzymuje hosta, aż GPU skończy pracę, więc host i GPU nie pracują równolegle,
   a M3 jest ograniczony przez hosta (12 ms kerneli w ok. 30 ms kroku).
   - Testy (commit 1): liczba odczytów na host na krok nie zależy od liczby parametrów (model z 2 i z 20 warstwami `Dense`, `Trainer` z domyślnym
     `GradientProcessor`; na GPU także ze skalerem AMP). Sposób liczenia wybierz sam, np. jeden wewnętrzny pomocnik odczytu, który test podmienia.
     Test pada na obecnym kodzie, więc dostaje `xfail(strict=True, reason="K-646")`. Zachowanie bez zmian: `nan_inf_policy` `zero`, `skip` i `warn`
     przy NaN w jednym z wielu gradientów, pominięcie kroku i zmniejszenie skali w skalerze, wartość statystyki normy jak dziś. Dziś to suma norm
     parametrów, a nie norma globalna. Jeśli uważasz to za błąd, zapisz K, ale nie zmieniaj tej wartości. Parametry na CPU i GPU w jednym modelu,
     o ile dziś działają.
   - Naprawa: redukcja na urządzeniu i jeden odczyt na kontrolę, np. `xp.stack([xp.isfinite(g).all() for g in grads]).all()`, i tak samo dla normy.
     Gradienty grupuj według modułu tablic. Wspólna kontrola dla skalera i `GradientProcessor` jest dozwolona tylko wtedy, gdy obie sprawdzają te same tablice
     w tym samym stanie. Skaler sprawdza gradienty niezamrożonych parametrów przed uśrednieniem, a `GradientProcessor` po uśrednieniu, więc w razie
     wątpliwości zostaw dwie kontrole po jednym odczycie. Odczyty na partię (`loss.data.item()`, `accuracy`, kontrola ID w `Embedding`) zostają bez zmian
     (logi D-124 i D-125). Oczekiwanie: kilka kopii GPU→host na krok M3 zamiast 104/154 (`nsys`, `cuda_api_trace`).
2. Rzutowania AMP. Z AMP liczba wywołań `astype`/`to_compute` rośnie w M3 z 51 do 980 na krok (+355 uruchomień kerneli), a w M2 z 20 do 520.
   - Najpierw pomiar: dla M2 i M3 z AMP lista rzutowań na krok (op wywołujący, dtype przed i po, kształt, liczba), np. nowa opcja `--casts` w `scripts/benchmark.py`.
     Wynik i wnioski w STATUS.md.
   - Usuń rzutowania, które nie zmieniają dtype obliczeń żadnego op-u: ta sama waga rzutowana więcej niż raz w jednym forwardzie, rzutowanie tensora już
     rzutowanego, rzutowanie i od razu powrót bez op-u pomiędzy, stałe tworzone w każdym wywołaniu tylko po to, żeby je rzutować. Sprawdź, czy każda waga
     jest rzutowana raz na krok (D-137 pkt 2 poz. 6). Jeśli tak, zapisz to i nie zmieniaj `to_compute`.
   - Zmiana dtype, w którym op liczy pod AMP (przeniesienie op-u między `FP16_SAFE`, `FP32_FORCE` i `REDUCE_FP32` albo zamiana `divide` na `multiply` w warstwie),
     to decyzja właściciela. Zapisz ją tylko jako Z ze zmierzonym zyskiem.
   - Testy (commit 1): wyniki z AMP wobec torch `autocast` + `GradScaler` dla M1–M3 w małych kształtach (kilka kroków, tolerancje jak w tests/amp) oraz dtype
     wyjść i gradientów kluczowych op-ów pod `autocast`. Przechodzą przed zmianą i po niej.
3. Kiedy AMP daje zysk. Docstringi `autocast`, `amp.scale_loss` i argumentu AMP w `Trainer` mówią krótko, że AMP przyspiesza na GPU z Tensor Cores
   (Volta, sm_70 i nowsze), gdy GEMM są duże i mają wymiary podzielne przez 8. Na Pascalu (np. GTX 1060) jest wolniejszy, a przy małych modelach zysk zjada narzut hosta.
   W `scripts/benchmark.py` dodaj model `m3l`, tylko na żądanie (`--models m3l`, poza domyślną listą): GPT o wymiarach podzielnych przez 64 i słowniku dopełnionym
   do 128, np. d_model 512, ff 2048, 4 warstwy, kontekst 256. Ma pokazać, przy jakim rozmiarze AMP wygrywa. Test `--quick` dla `m3l` w tests/scripts/test_benchmark.py.
Kontrola czułości: kontrola skończoności pomijająca ostatni gradient, norma liczona bez rzutowania na `backend.DTYPE`, odczyt na host przeniesiony z powrotem
do pętli po parametrach, skaler sprawdzający gradienty po `unscale`.
Pomiar: przed i po, `--suite models --amp both`, `--profile m3` i `--profile m2`, `nsys` z liczbą kopii GPU→host, a także `--models m3l --amp both` po punkcie 3.
```

##### F4.10c-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10c na gałęzi rework: synchronizacje w kroku i rzutowania AMP (K-646, D-138).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wspólne zasady optymalizacji i prompt F4.10c. Zakres: commity z `git log --oneline --grep="^F4.10c:"`.

Oprócz punktów szablonu sprawdź:
1. Semantyka `nan_inf_policy`, pominięcia kroku i zmiany skali bez zmian, także przy akumulacji gradientów, zamrożonych parametrach (D-126) i parametrach współdzielonych.
2. Żadne usunięte rzutowanie nie zmienia dtype obliczeń op-u pod AMP (porównaj dtype wejść op-ów przed i po, np. przez `dispatch_amp`).
3. Licznik odczytów w teście K-646 pada, gdy odczyt wraca do pętli po parametrach.
4. Pomiar w STATUS.md: urządzenie, wersja kodu, kopie GPU→host przed i po.
```

#### F4.10c2 — zbędne kopie tablic w rdzeniu (T+N)

**Agent · effort:** Codex · xhigh · **pod RTX 4090** (bez poda GTX 1060, a brakujące przebiegi zapisz w STATUS.md)

```text
Zadanie F4.10c2 (typ T+N, optymalizacja). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj „Optymalizacje F4.10b–F4.10e — wspólne zasady” w §6,
wstęp „Faza F4”, a w docs/STATUS.md D-138 (z uzupełnieniem Z-166), Z-166 i sekcję „F4.10c” (listę rzutowań i tabelę wariantów A–D).
Zakres: lunarlearn/core/tensor/ops.py i lunarlearn/core/tensor/tensor.py oraz testy w tests/core. Warstw, optymalizatorów i polityki AMP nie zmieniaj.

W kroku M3 z AMP rdzeń robi 847 kopii tablic bez zmiany typu, bez AMP też robi ich setki. Są z dwóch źródeł: `astype(dtype)` kopiuje także wtedy,
gdy typ się zgadza, a `Tensor.__init__` kopiuje każdy wynik operacji, choć operacja właśnie utworzyła nową tablicę.
Kod po F4.10c wobec wariantu C (samo `copy=False` w ops.py) i D (C i konstruktor bez kopii), RTX 4090, ms bez AMP / z AMP: M3 27,96 / 32,15 → C 26,21 / 30,24 → D 23,15 / 26,99,
m3l 125,36 / 92,34 → C 108,42 / 80,75 → D 90,95 / 64,74. D to górna granica: pomija też kopie z pkt 2b, a jego poprawności nie sprawdzano.

1. Wejścia operacji (jeden commit). `astype(dtype, copy=False)` w forwardzie `_unary_op`, `elementwise_op`, `where`, `matmul` i `dot`.
   Funkcja `op` przekazana do `elementwise_op` albo `elementwise_unary_op` może zwrócić swoje wejście (np. `lambda x: x`) albo zmienić je w miejscu.
   Pierwszy przypadek chroni kopia w konstruktorze, dopóki pkt 2 jej nie pominie. Drugi sprawdź w wywołaniach w repo i opisz w docstringu, że `op` nie może zmieniać wejścia.
2. Wyniki operacji (jeden commit). Prywatny pomocnik (np. `Tensor._from_result(array, ...)`) tworzy tensor bez kopiowania tablicy, której dtype już się zgadza.
   Pola, flaga `requires_grad` i rejestracja w `_checkpoint_scope` mają być takie same jak w konstruktorze, najlepiej przez wspólny kod.
   a) Używaj go tylko tam, gdzie operacja tworzy nową tablicę (arytmetyka, `matmul`, redukcje, `concatenate`, `where`, softmax, im2col). Dotyczy to też `Tensor._copy`,
      które dostaje gotową kopię (`clone`, `astype`, `to`). Uwaga na `astype(copy=False)` i przenoszenie na to samo urządzenie: zwracają wejście bez kopii.
   b) Operacje, które mogą zwrócić widok albo samo wejście, zostają przy kopii: `reshape`, `flatten`, `transpose`, `squeeze`, `expand_dims`, `slice`, `split`, `flip`,
      `broadcast_to`, `op` zwracające wejście. Dla każdego wywołania `Tensor(...)` w ops.py ustal, do której grupy należy. W razie wątpliwości zostaw kopię.
      Zmierz osobno, ile dałoby pominięcie kopii także tutaj (kopia kodu poza repo, wariant obok „po”). Wynik zapisz jako Z, bez wdrażania:
      tensor współdzielący pamięć z wejściem to zmiana zachowania i decyduje o niej właściciel.
   c) Publiczny `Tensor(data)` i `detach()` nadal kopiują. Kontrakt konstruktora („Values to copy”) zostaje.
   d) Backward niektórych operacji trzyma w domknięciu tę samą tablicę `data` (np. `exp`, `log_softmax`, `max`). Po zmianie jest to tablica wyniku, więc
      `out.data[...] = ...` między forwardem a backwardem zepsuje gradient. Sprawdź w `lunarlearn/` wszystkie zmiany tensorów w miejscu (`.data[...] =`, `.data +=`, `-=`,
      `out=`), także w hookach aktywacji. Jeśli któraś dotyczy wyniku operacji, a nie liścia, zatrzymaj się i opisz przypadek. Jeśli nie, opisz tę zasadę
      w docstringu `Tensor` i w STATUS.md §5.
3. Backward `log_softmax` i `max`/`min` bez float64 (jeden commit). Liczba remisów ma dtype int64, więc float32 / int64 liczy się w float64 i dopiero potem wraca
   do float32. Rzutuj liczbę remisów na dtype gradientu. Dla float16 dziel w `backend.DTYPE` i rzutuj raz na końcu, bo float16 nie reprezentuje
   dokładnie liczb powyżej 2048. Sprawdź, czy ten sam wzorzec jest w innych backwardach w ops.py.
Testy (commit 1, przechodzą na obecnym kodzie, dopisz brakujące):
- własność pamięci: dla każdej operacji z rejestru w tests/core wynik nie współdzieli pamięci z żadnym wejściem (`shares_memory`), także gdy wejście ma już docelowy dtype,
  oraz dla `op` zwracającego wejście, `clone`, `detach`, `astype` i `to` na to samo urządzenie. CPU, a na GPU float32 i AMP;
- `Tensor(array)` nie współdzieli pamięci z tablicą użytkownika, a zmiana tablicy po utworzeniu tensora go nie zmienia;
- operacja nie zmienia danych wejścia, także gdy to samo wejście występuje dwa razy (`x * x`, `x @ x.T`);
- zmiana wag w miejscu między krokami (`param.data -= ...`) nie zmienia wcześniejszych wyników ani zachowanego `y.data`;
- `checkpoint`, `no_grad`, `retain_grad` i hooki aktywacji na wynikach operacji, bez zmian;
- backward `max`, `min` i `log_softmax` przy remisach wobec torch i wzoru, w float32, float64 i na GPU w float16 (`max`).
Kontrola czułości: wynik `reshape`, `transpose` i `slice` bez kopii, `op` zwracające wejście bez kopii, konstruktor `Tensor(array)` bez kopii, `clone` bez kopii,
pomocnik bez rejestracji w `_checkpoint_scope`, pomocnik gubiący `dtype`, liczba remisów bez uwzględnienia osi.
Pomiar: przed i po, `--suite models --amp both`, `--models m3l --amp both`, `--profile m3`, `--casts --models m2 m3` (liczba kopii bez zmiany typu), pula pamięci,
a także CPU poda (`--device cpu --suite models`). Podaj zysk po pkt 1 i po pkt 2 osobno. Punkt odniesienia dla F4.10d i F4.10e to wynik po tym zadaniu.
Punkt stopu, oprócz wspólnych: zmiana wymaga współdzielenia pamięci z wejściem albo psuje bitową zgodność wyników w pkt 1 i 2 (pkt 3 może zmienić ostatni bit).
```

##### F4.10c2-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10c2 na gałęzi rework: zbędne kopie tablic w rdzeniu (Z-166, D-138).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wspólne zasady optymalizacji i prompt F4.10c2. Zakres: commity z `git log --oneline --grep="^F4.10c2:"`.

Oprócz punktów szablonu sprawdź:
1. Każde wywołanie pomocnika bez kopii dostaje nową tablicę, a nie widok ani wejście, także dla kształtów brzegowych (0-d, puste, rozmiar 1), tego samego dtype i tego samego urządzenia.
2. Żadna zmiana w miejscu w `lunarlearn/` (optymalizatory, `SpectralNorm`, `HessianTrace`, `load_state_dict`, `train/callbacks/gradient_check.py`) nie trafia w tablicę używaną przez backward albo przez inny tensor.
3. Tensor z pomocnika ma te same pola co z konstruktora i działa w `checkpoint`, `no_grad` i hookach.
4. Wyniki i gradienty M1–M3 po kilku krokach są bitowo takie same przed pkt 1 i po pkt 2 (CPU, float32 i float64).
5. Pomiar w STATUS.md: urządzenie, wersja kodu, zysk po pkt 1 i 2 osobno, wariant z widokami zapisany jako Z.
```

#### F4.10d — im2col i col2im bez tablic indeksów (T+N)

**Agent · effort:** Codex · xhigh · **pod RTX 4090** (bez poda GTX 1060, a brakujące przebiegi zapisz w STATUS.md)

```text
Zadanie F4.10d (typ T+N, optymalizacja). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj „Optymalizacje F4.10b–F4.10e — wspólne zasady” w §6,
wstęp „Faza F4”, prompt F4.10a, a w docs/STATUS.md D-138, D-137 pkt 1 i sekcję „F4.10 — pomiar AMP (Z-095) i benchmark CPU vs GPU”.
Zakres: lunarlearn/core/tensor/utils.py (`_im2col*_vectorized`, `_col2im*_vectorized` 1D–3D, wersje grupowane i transponowane) oraz testy
w tests/core/test_ops_c.py, tests/nn/layers/test_conv.py i tests/nn/layers/test_conv_transpose.py.

Dziś każde wywołanie od nowa buduje tablice indeksów (i, j, k) w int64 i rzutuje je na int32 (core/tensor/utils.py:859–872, 941–972), a col2im sumuje
wszystkie elementy przez `_scatter_add_flat` po płaskich indeksach. W kroku M2 to ok. 12,5 ms z 20 ms kerneli (RTX 4090), a backward Conv2D jest 2–6× dłuższy
od forwardu (na CPU 136 wobec 21 ms).

Nowy schemat (2D; 1D i 3D analogicznie, z kL albo kD·kH·kW przesunięciami):
- im2col: dla każdego przesunięcia jądra (ki, kj) jeden wycinek z krokiem
  `X[:, :, ki*dH : ki*dH + sH*(out_H - 1) + 1 : sH, kj*dW : kj*dW + sW*(out_W - 1) + 1 : sW]` o kształcie (m, C, out_H, out_W), wpisany w bufor
  (C, kH, kW, out_H, out_W, m), a potem reshape do (C*kH*kW, out_H*out_W*m). Układ wierszy i kolumn ma zostać jak dziś (próbka ostatnia w kolumnie),
  bo zależą od niego warstwy i `_im2col_batched`.
- col2im: bufor zerowy (m, C, H, W) i dla każdego przesunięcia `out[:, :, wycinek_h, wycinek_w] += kolumny tego przesunięcia`. Przy stałym przesunięciu
  różne pozycje wyjścia trafiają w różne piksele wejścia, więc jedno dodanie wycinka nie ma kolizji. Nakładanie się okien obsługują kolejne przesunięcia
  (kH·kW dodań), bez operacji atomowych i bez tablic indeksów. To jest główna myśl, która ma się znaleźć w komentarzu.
- Bufor float16 sumuje w `backend.DTYPE` i rzutuje raz na końcu (D-137 pkt 1, jak po F4.10a).
- Wersje transponowane (`_im2col_transpose*`, `_col2im_transpose*`) przepisz tym samym schematem, z obecną semantyką `padding` i `output_shape`.
  Zostają `_im2col_batched`, `_col2im_batched` i `_halve_on_memory_error`. `_scatter_add_flat` zostaje dla `gather`, `slice` i innych.
Testy (commit 1, dopisz brakujące): `unfold`/`fold` z torch (2D, po przestawieniu układu) oraz forward i backward `Conv1D`–`Conv3D` i transponowanych wobec torch.
Przypadki: krok większy od jądra, dylatacja, jądro i krok niekwadratowe, jądro równe wejściu, wejście niepokryte w całości (reszta z dzielenia),
groups 1, 2 i 4, partia 1, ścieżka partiami `_halve_on_memory_error` (wymuszona mała partia), float64 na CPU i float32 na GPU oraz AMP na GPU.
Kontrola czułości: koniec wycinka przesunięty o jeden, krok wycinka bez dylatacji, pominięte jedno przesunięcie, `=` zamiast `+=` w col2im,
zamienione ki i kj (widać tylko przy jądrze niekwadratowym).
Pomiar: przed i po `--suite ops --ops conv2d_im2col`, `--suite models --models m2 --amp both` i `--profile m2`, na podzie i na CPU poda.
Szacunek: kernele im2col/col2im w M2 spadają z ok. 15 ms, a krok M2 z ok. 30,6 ms do ok. 18–20 ms (RTX 4090).
```

##### F4.10d-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10d na gałęzi rework: im2col i col2im bez tablic indeksów (D-138).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wspólne zasady optymalizacji i prompt F4.10d. Zakres: commity z `git log --oneline --grep="^F4.10d:"`.

Oprócz punktów szablonu sprawdź:
1. Wszystkie wywołania im2col/col2im w `lunarlearn/` (`grep`: warstwy Conv, pooling, ConvLSTM, transponowane, grupowane) dostają ten sam układ kolumn co przed zmianą.
2. Przypadki brzegowe: dylatacja razem z krokiem większym od jądra, `output_padding` lub `output_shape` w transponowanych, wejście 1×1.
3. Bufor float16 pod AMP sumuje w typie mastera (D-137 pkt 1) i nie zostawia wyniku w złym dtype.
4. Pomiar w STATUS.md: urządzenie, wersja kodu, M2 przed i po, z AMP i bez.
```

#### F4.10d2 — kopie po `transpose` na CPU i porządki po F4.10d (T+N)

**Agent · effort:** Codex · high · **pod RTX 4090** do pomiaru na CPU poda (bez poda CPU lokalny, a brakujące przebiegi zapisz w STATUS.md)

```text
Zadanie F4.10d2 (typ T+N, optymalizacja). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj „Optymalizacje F4.10b–F4.10e — wspólne zasady” w §6,
wstęp „Faza F4”, a w docs/STATUS.md D-138, Z-168, Z-171, Z-172 i sekcję „F4.10d — im2col i col2im bez tablic indeksów”.
Zakres: lunarlearn/core/tensor/ops.py (tylko `_reshape_impl` i `_transpose_impl`), lunarlearn/core/tensor/utils.py (pomocnik kopii, `_scatter_add_flat`,
komentarz przy `_im2col_batched`), docstring `CastCounter` w scripts/benchmark.py. Publiczne API bez zmian.

1. Z-171. W Conv2D gradient (N, C, H, W) po `transpose` jest widokiem (C, H, W, N), a `reshape` kopiuje go w kolejności wyniku: najszybciej zmienia się próbka,
   więc kolejne odczyty są odległe o C·H·W elementów. Gdy ten krok to potęga dwójki, adresy wszystkich próbek trafiają do tych samych zbiorów cache i wypierają się nawzajem.
   Pomiar na CPU poda, (128, 32, 32, 32) float32, krok 128 KiB: 124,4 ms, a z 33 kanałami 14,7 ms. Kopia po 8 próbek (`out[..., i:i+8] = a[..., i:i+8]`): 2,1 ms.
   Lokalny CPU: 63,3 → 12,9 ms. Blok 16 na podzie już nie pomaga przy tym kształcie (79,0 ms). `ascontiguousarray`, `copy(order="C")` i przypisanie całej tablicy
   nic nie dają, bo NumPy wybiera tę samą kolejność.
   - Prywatny pomocnik w utils.py zwraca ciągłą kopię widoku blokami po ostatniej osi. Działa tylko dla tablic NumPy, które nie są ciągłe i mają na ostatniej osi krok większy
     niż na pozostałych. W innych przypadkach i na GPU zostaje dotychczasowa ścieżka. Rozmiar bloku to nazwana stała, a komentarz wyjaśnia, skąd się bierze (liczba dróg cache).
   - Użyj go w backwardzie `reshape`. Kierunek odwrotny, wynik `transpose` (C, H, W, N) → (N, C, H, W) w forwardzie, zapisuje z tym samym krokiem (kopia tam i z powrotem:
     130,7 ms). Zmierz go osobno i zastosuj ten sam pomysł tylko wtedy, gdy krok M2 na CPU poda jest krótszy o co najmniej 5%.
   - Zmierz też, czy bloki skracają im2col i col2im na CPU (247 z 613 ms kroku M2). Tego nie wdrażaj, zapisz wynik jako Z.
   - Kontrakt Z-168 zostaje: wynik `reshape` i `transpose` nie współdzieli pamięci z wejściem. Kopii nie rób dwa razy.
   Punkt stopu: jeśli krok M2 na CPU poda nie skróci się o co najmniej 5%, wycofaj pkt 1 i opisz pomiar. Czytelność jest ważniejsza niż mały zysk.
2. Z-172, osobny commit.
   - Usuń `_scatter_add_flat`: po F4.10d nic go nie woła (`grep` w `lunarlearn/`, `tests/`, `scripts/`). `_scatter_sum_dtype` zostaje, używają go `ops.py` i utils.py.
   - `_im2col_batched` i `_halve_on_memory_error` zostają jako zabezpieczenie, razem z testami. Popraw komentarz: im2col potrzebuje teraz tylko pamięci swojego wyniku,
     więc ponowienie partiami pomaga tylko wtedy, gdy między próbami zwolni się pamięć.
   - Docstring `CastCounter`: usuń zdanie o rzutowaniach arytmetyki indeksów im2col, których już nie ma.
Testy (commit 1, dopisz brakujące, przechodzą na obecnym kodzie): `reshape` po `transpose` oraz `transpose` po `reshape`, forward i backward wobec torch, dla ostatniej osi krótszej
niż blok, równej, o jeden dłuższej i niepodzielnej przez blok, osi długości 0 i 1, tablicy 1D i 0-d, układu F, widoku z ujemnym krokiem, float16/32/64 i int64;
wynik nie współdzieli pamięci z wejściem (wzór: `test_ops_memory.py`). Do tego równość bitowa ze starym kodem na losowych przypadkach (skrypt poza repo).
Kontrola czułości: ostatni niepełny blok pominięty, blok zaczynający się o jeden za daleko, kopia bez zmiany kolejności osi, pomocnik zwraca widok, pomocnik gubi dtype.
Pomiar: przed i po `--device cpu --suite ops --ops conv2d_im2col`, `--device cpu --suite models --models m2 m3` i `--device cpu --profile m2` na CPU poda (przebiegi na przemian,
co najmniej 3 rundy). Na GPU tylko `--suite models --models m2 --amp both`, że nic się nie zmieniło. M3 mierz w osobnym procesie.
```

##### F4.10d2-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10d2 na gałęzi rework: kopie po `transpose` na CPU i porządki po F4.10d (Z-171, Z-172, D-138).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wspólne zasady optymalizacji i prompt F4.10d2. Zakres: commity z `git log --oneline --grep="^F4.10d2:"`.

Oprócz punktów szablonu sprawdź:
1. Pomocnik kopii: ostatni niepełny blok, oś długości 0, układ F i ujemne kroki. Na GPU i dla tablic ciągłych działa dotychczasowa ścieżka.
2. Wynik `reshape` i `transpose` nie współdzieli pamięci z wejściem (Z-168), a kopia nie powstaje dwa razy.
3. Po usunięciu `_scatter_add_flat` nic się do niego nie odwołuje.
4. Pomiar w STATUS.md: urządzenie, wersja kodu, przebiegi na przemian, M2 na CPU przed i po.
```

#### F4.10e — krok Adama w miejscu, LayerNorm i BatchNorm z jednym węzłem, K-649 (T+N)

**Agent · effort:** Codex · xhigh · **pod RTX 4090** (bez poda GTX 1060, a brakujące przebiegi zapisz w STATUS.md)

```text
Zadanie F4.10e (typ T+N, optymalizacja). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj „Optymalizacje F4.10b–F4.10e — wspólne zasady” w §6,
wstęp „Faza F4”, a w docs/STATUS.md D-138, D-123 (stan optymalizatora w pliku), D-126, D-127, K-649, Z-169 i sekcję „F4.10 — pomiar AMP (Z-095) i benchmark CPU vs GPU”.
Zakres: lunarlearn/nn/optim/optimizers/adam.py, lunarlearn/nn/layers/layernorm.py, lunarlearn/nn/layers/batchnorm.py (i batchnorm1d–3d, jeśli trzeba),
ewentualnie jeden prywatny pomocnik obok warstw normalizacji. W lunarlearn/core/tensor/ops.py tylko pkt 3. Bez nowego publicznego op-u w `ops`.

1. Adam (adam.py:77–85). Jeden krok to ok. 21 kerneli i 88 µs na parametr na GPU (M3: 4,4 ms z 30 ms kroku, 1050 kerneli). `xp.power(self.beta1, step)` tworzy
   na GPU tablice zamiast liczby, a `m_hat` i `v_hat` to pełne tablice tymczasowe. Nowa wersja: korekcje obciążenia jako liczby Pythona (`1 - self.beta1 ** step`),
   `m` i `v` aktualizowane w miejscu (`*=`, `+=` albo `out=`), a aktualizacja `data -= (lr / bc1) * m / (xp.sqrt(v) / math.sqrt(bc2) + eps)`. To algebraicznie ten sam wzór
   co dziś i w torch, z `eps` dodanym po pierwiastku z `v_hat`. Kolejność `_apply_weight_decay` i wszystkie warianty obecne w klasie bez zmian. Stan nie może
   współdzielić pamięci z gradientem ani z innym parametrem. Zmień tylko `Adam` (M2 i M3), a optymalizatory z tym samym wzorcem wypisz w STATUS.md jako Z
   (jedno zadanie mechaniczne).
   Testy: ≥ 5 kroków wobec torch (korekcja obciążenia), weight decay, lr zmieniane przez scheduler, zapis i odczyt stanu w połowie treningu (format D-123 bez zmian),
   parametr współdzielony, parametr zamrożony (D-126), GPU float32, gradient zmieniony w miejscu po kroku nie zmienia stanu.
2. LayerNorm i BatchNorm. Forward składa się dziś z wielu op-ów (mean, var, sqrt, dzielenie, odejmowanie, mnożenie), więc w grafie jest wiele węzłów,
   a każdy ma własny backward i kernele: LayerNorm to w M3 5,7 ms hosta na krok, a normalizacja 1,6 ms kerneli w M3 i 1,9 ms w M2. Nowa wersja: jeden węzeł
   autogradu (`ops._record_backward`, backward na tablicach jak w `ops`). Forward liczy `mean`, `inv_std` i `x̂`. Backward dla n elementów normalizowanych razem, z g = dy·W:
   dx = inv_std · (g − mean(g) − x̂ · mean(g · x̂)), dW = Σ dy · x̂, db = Σ dy po osiach nienormalizowanych.
   BatchNorm w treningu: ten sam wzór ze średnią po (N, wymiary przestrzenne) dla każdego kanału. Aktualizacja running stats bez zmian (momentum, konwencja wariancji
   jak dziś). W ewaluacji afiniczna normalizacja ze statystykami.
   Zachowaj: obliczenia LayerNorm w float32 pod `autocast` (layernorm.py:87–92), hooki aktywacji, kary wag i aktywacji (D-127), `to_compute`, rekalkulację w `checkpoint`,
   stan modułu, wszystkie obecne konfiguracje osi i `epsilon` pod pierwiastkiem. Pochodne drugiego rzędu i tak nie działają (K-014), więc nic tu nie tracimy.
   Testy: torch `layer_norm` i `BatchNorm1d`–`3d` (forward, dx, dW, db, running stats po kilku krokach, train i eval), `check_grad` w float64 dla każdej konfiguracji osi,
   AMP na GPU, kara aktywacji na wyjściu normalizacji i warstwa w `checkpoint`.
3. K-649 (Z-169, naprawa, osobny commit). Backward `slice`, `where`, `clip` i `repeat` czyta tablicę indeksu, maski, granic albo powtórzeń użytkownika bez kopii,
   więc jej zmiana między forwardem a `backward` daje zły gradient bez ostrzeżenia. Skopiuj ją w forwardzie, gdy wynik śledzi gradient, tak jak `_index_tensor`
   w `gather`. Dotyczy tablic NumPy i CuPy, list tablic w indeksie `slice` oraz tensorów jako indeksu i maski. Nie kopiuj, gdy kopię i tak zrobiła konwersja
   (inny dtype albo urządzenie), dla liczb i zwykłych wycinków ani bez gradientu. `checkpoint` liczy segment od nowa w backwardzie, więc z założenia czyta tablice
   ponownie: tego nie zmieniaj, zapisz to jednym zdaniem w docstringu `checkpoint`.
   Testy (w commicie 1 z `xfail(strict=True, reason="K-649")`): gradient po zmianie tablicy po forwardzie jest taki sam jak bez zmiany, dla każdej z czterech operacji
   (wzór: `test_index_array_is_copied` w tests/core/test_ops_memory.py); indeks całkowity i logiczny, krotka z tablicą i wycinkiem, tablica i tensor, CPU i GPU.
   `Embedding` używa `slice` z tablicą ID w każdym kroku M3, więc koszt tej zmiany podaj osobno.
Kontrola czułości: korekcja obciążenia z krokiem o jeden za mało, `eps` pod pierwiastkiem w Adamie, brak członu `x̂ · mean(g · x̂)`, średnia po złej osi
w BatchNorm, running stats aktualizowane w ewaluacji, brak kopii tablicy osobno w `slice`, `where`, `clip` i `repeat`.
Pomiar: przed i po `--suite ops --ops layernorm adam_step`, `--suite models --amp both`, `--profile m3` i `--profile m2`. M3 mierz w osobnym procesie (`--models m3`):
po M2 w tym samym procesie wynik różnił się o 2–2,5% bez zmiany kodu M3 (STATUS.md „F4.10d”).
```

##### F4.10e-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10e na gałęzi rework: krok Adama w miejscu, LayerNorm i BatchNorm z jednym węzłem autogradu (D-138).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wspólne zasady optymalizacji i prompt F4.10e. Zakres: commity z `git log --oneline --grep="^F4.10e:"`.

Oprócz punktów szablonu sprawdź:
1. Adam: stan po `load_state_dict` nie współdzieli tablic z plikiem ani z innym parametrem, a aktualizacja w miejscu nie zmienia tablic przekazanych przez użytkownika.
2. Wyprowadź wzór backwardu LayerNorm i BatchNorm sam i porównaj z kodem. Sprawdź konfiguracje osi LayerNorm, BatchNorm z partią 1 (wyjątek lub zachowanie jak dziś)
   i `momentum`.
3. Hooki aktywacji, kary D-127 i `checkpoint` działają na wyjściu normalizacji jak przed zmianą.
4. K-649: `slice`, `where`, `clip` i `repeat` nie czytają w backwardzie tablicy użytkownika, a bez gradientu nie robią zbędnej kopii.
5. Pomiar w STATUS.md: urządzenie, wersja kodu, kernele Adama i normalizacji na krok przed i po, koszt pkt 3 osobno.
```

#### F4.10f — jedna transpozycja w im2col i col2im (T+N)

**Agent · effort:** Codex · high · **pod RTX 4090** do pomiaru na CPU poda i na GPU (bez poda CPU lokalny i GTX 1060, a brakujące przebiegi zapisz w STATUS.md)

```text
Zadanie F4.10f (typ T+N, optymalizacja). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj „Optymalizacje F4.10b–F4.10e — wspólne zasady” w §6 (obowiązują też tutaj),
wstęp „Faza F4”, a w docs/STATUS.md D-138, D-137 pkt 1, Z-168, Z-173 oraz sekcje „F4.10d — im2col i col2im bez tablic indeksów” i „F4.10d2”.
Zakres: lunarlearn/core/tensor/utils.py: `_im2col1d_vectorized`–`_im2col3d_vectorized`, `_col2im1d_vectorized`–`_col2im3d_vectorized`,
`_col2im_transpose1d_vectorized`–`_col2im_transpose3d_vectorized` i docstring `_im2col_batched`. `_im2col_transpose*` nie mają pętli po przesunięciach i zostają bez zmian.
Publiczne API, układ kolumn i układ pamięci wyników bez zmian.

Problem: kolumny trzymają próbkę na ostatniej osi, a obrazy na pierwszej, więc każdy z kH·kW wycinków osobno przestawia oś próbek. W kroku M2 na CPU poda im2col i col2im
to ok. 254 z 497 ms, a ok. 156 ms z tego to jedno wywołanie: im2col w pierwszym `MaxPool2D` (128×32×32×32, okno 2, krok 2). Pooling nie ma paddingu, więc próbki leżą
co 128 KiB i wypierają się nawzajem z cache, jak w Z-171. Konwolucje z paddingiem (34×34) tego konfliktu nie mają, ale też tracą na wielokrotnym przestawianiu osi.

Prototyp w samym NumPy, CPU poda, float32, ms, dziś / jedna transpozycja (wyniki równe co do bitu):
- im2col: okno 2, 128×32×32×32: 134,0 / 6,0; okno 2, 128×64×16×16: 46,6 / 1,1; jądro 3, 128×32×34×34: 34,0 / 24,8; jądro 3, 128×48×18×18: 8,6 / 7,8;
- col2im: jądro 3, 128×32×34×34: 70,0 / 21,2; jądro 3, 128×48×18×18: 23,4 / 7,1; okno 2, 128×32×32×32: 7,6 / 13,6, czyli wolniej, bo okna się nie nakładają
  i są tylko 4 wycinki.
Kroku M2 z tą zmianą nie zmierzono. Na lokalnym CPU zysk jest mniejszy, a okno 2 przy 33 kanałach trochę zwalnia (19,3 → 24,6 ms).

1. im2col: przed pętlą `X` w kolejności (C, …, N) przez `_pack_sample_last(X.transpose(...))`, a w pętli zwykłe wycinki tej tablicy. Na GPU pomocnik oddaje widok bez kopii,
   więc jego ścieżka się nie zmienia i nie potrzebuje osobnej gałęzi. Na CPU dochodzi tablica wielkości wejścia: popraw docstring `_im2col_batched`,
   który mówi, że im2col potrzebuje tylko pamięci wyniku.
2. col2im i transpozycje, osobny commit: suma w buforze (C, …, N), a po pętli jedno przestawienie osi razem z rzutowaniem, np. `astype(cols.dtype, order="C")`.
   Bufor float16 nadal sumuje w `backend.DTYPE` i rzutuje raz (D-137 pkt 1). Kolejność dodawania po (ki, kj) zostaje, więc wynik jest ten sam co do bitu.
   Na GPU to jeden dodatkowy kernel na wywołanie, a dodawania czytają i piszą ciągłe obszary: zmierz, czy M2 nie zwalnia.
- Jedna ścieżka dla wszystkich jąder i obu urządzeń. Nie dodawaj wyboru wariantu według rozmiaru okna. Jeśli wolniejszy col2im w poolingu zjada zysk, opisz to jako Z.
- Komentarz przy pętli wyjaśnia, dlaczego osie przestawia się raz (konflikt adresów i ciągły odczyt), i odsyła do `_pack_sample_last`.
Punkt stopu, osobno dla pkt 1 i pkt 2: jeśli krok M2 na CPU poda nie skróci się o co najmniej 5% albo któryś model na GPU zwolni o ponad 3%, wycofaj ten punkt i opisz pomiar.
Testy (commit 1): najpierw sprawdź, co pokrywają `test_window_edges`, `test_cropped_windows`, `test_patch_arrays_keep_their_dtype` i testy poolingu, i dopisz tylko brakujące.
Potrzebne: 1D–3D, forward i backward wobec torch, liczba próbek 1, 7, 8, 9 i 20 (granice bloku pomocnika), okno 2 z krokiem 2 bez paddingu, jądro 3 z nakładaniem, dylatacja,
grupy, wejście w układzie F i po `transpose`, float16/32/64, wynik ciągły w układzie C i niewspółdzielący pamięci z wejściem (także jądro 1 z krokiem 1 i partia 1).
Do tego równość bitowa ze starym kodem na losowych oknach na CPU (skrypt poza repo, jak w F4.10d) i trening małej sieci z `MaxPool2D` przez kilka kroków.
Kontrola czułości: wycinek na złej osi po przestawieniu, zamienione osie przestrzenne, oś próbek nieprzywrócona w col2im, wynik w układzie innym niż C, suma w float16,
wynik zostaje w typie mastera, `=` zamiast `+=`, pominięte przesunięcie.
Pomiar: przebiegi na przemian, co najmniej 3 rundy, zysk po pkt 1 i po pkt 2 osobno. CPU poda: `--suite ops --ops conv2d_im2col`, `--suite models --models m2`, `--profile m2`
i osobno im2col oraz col2im na kształtach z prototypu. GPU: `--suite models --models m2 --amp both`, `--suite ops --ops conv2d_im2col` i pula pamięci M2.
M3 nie używa im2col: sprawdź go raz, w osobnym procesie.
```

##### F4.10f-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10f na gałęzi rework: jedna transpozycja w im2col i col2im (Z-173, D-138).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wspólne zasady optymalizacji i prompt F4.10f. Zakres: commity z `git log --oneline --grep="^F4.10f:"`.

Oprócz punktów szablonu sprawdź:
1. Kolejność osi w 1D, 2D i 3D, także dla nierównych wymiarów, kroków i dylatacji oraz w transpozycjach po obcięciu brzegu.
2. Wynik jest ciągły w układzie C, ma typ wejścia i nie współdzieli z nim pamięci. float16 sumuje w typie mastera i zaokrągla raz.
3. Ponawianie po `MemoryError` (CPU i limit puli CuPy) działa, a docstring `_im2col_batched` zgadza się z kodem.
4. Pomiar w STATUS.md: urządzenie, wersja kodu, przebiegi na przemian, M2 na CPU i GPU, zysk pkt 1 i pkt 2 osobno.
```

#### F4.10g — pozostałe optymalizatory jak Adam oraz kopie list i tensorów indeksu w operacjach, K-650, K-651 (T+N)

**Agent · effort:** Codex · high · **pod RTX 4090** (bez poda GTX 1060, a brakujące przebiegi zapisz w STATUS.md)

```text
Zadanie F4.10g (typ T+N, optymalizacja). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj „Optymalizacje F4.10b–F4.10e — wspólne zasady” w §6 (obowiązują też tutaj),
wstęp „Faza F4”, a w docs/STATUS.md D-138, D-123 (stan optymalizatora w pliku), K-649, K-650, K-651, Z-175, Z-177, Z-178, Z-179 i sekcje „F4.10e”, „Przegląd F4.10e-C” oraz „Przegląd F4.10f-C”.
Zakres: lunarlearn/nn/optim/optimizers/: adabound.py, adamw.py, adan.py, adanorm.py, lamb.py, nadam.py, qhadam.py, qhadamw.py, radam.py, radamw.py, ranger.py, ranger21.py, shampoo.py.
W lunarlearn/core/tensor/ops.py tylko pkt 4 i 5, a w lunarlearn/core/tensor/utils.py tylko docstring z pkt 6. Wzór kodu: `Adam` w adam.py po F4.10e. `base_optimizer.py`, pozostałe optymalizatory i format stanu bez zmian.

Problem: hiperparametry są tablicami 0-d, więc na GPU `xp.power(self.beta1, step)` i `1 - self.beta1` to kernele, a `m`, `v`, `m_hat` i `v_hat` to za każdym razem nowe tablice.
Warunki na tablicach 0-d (`wd == 0.0` w `_get_weight_decay`, `rho_t > 5`) dodatkowo czytają wynik na host i czekają na GPU.
Krok dla 50 parametrów 128×128, GTX 1060, ms (`ec69ae4`): Adam 19,8 (po F4.10e), AdamW 50,6, AdaBound 45,7, Adan 53,9, AdaNorm 52,2, LAMB 64,2, Nadam 48,5, QHAdam 39,9,
QHAdamW 70,1, RAdam 65,6, RAdamW 96,6, Ranger 68,4, Ranger21 132,3, Shampoo z `graft="adam"` 59,6.

1. AdamW, QHAdam, QHAdamW, AdaBound, AdaNorm, LAMB, Adan i Nadam.
   - Hiperparametry z konstruktora (bety, `epsilon`, `weight_decay`, `nu1`, `gamma`, `final_lr`, `rms_beta`, `momentum_decay` itd.) jako `float(...)`. Korekcje obciążenia jako liczby Pythona.
   - `m`, `v` i pozostałe bufory zmieniane w miejscu. `param.grad` nigdy nie jest zmieniany: w AdaNorm `sample` bywa tą samą tablicą co `grad`.
   - Zachowaj kolejność działań, od której zależy wynik: weight decay przed krokiem (w LAMB wewnątrz trust ratio), `epsilon` po pierwiastku z `v_hat`, a w AdaBound po pierwiastku z `v`
     bez korekcji i obie korekcje przed przycięciem. Bufory pojedynczych liczb (`ema_norm`, `mu_product`) zostają tablicami 0-d, bo są w zapisanym stanie.
   - Odczytów hosta z samych wzorów (normy w LAMB i AdaNorm) nie zmieniaj. Jeśli dominują w pomiarze, opisz je jako Z.
2. RAdam, RAdamW, Ranger i Ranger21, osobny commit. `rho_t` i `r_t` jako liczby Pythona, więc warunek `rho_t > 5` nie czyta już GPU.
   Wynik w float32 się zmieni i ma się zmienić: `rho_t` to dziś różnica dużych liczb w float32. Błąd kroku RAdama względem torch w float64 to 1,8e-3 w kroku 6 i 9,3e-4 w kroku 7,
   a do kroku 5 ok. 5e-7. Z liczbami Pythona (sprawdzone na CPU) to 2,4e-5 w kroku 6 i mniej w dalszych: zostaje zaokrąglenie wagi float32 przy kroku rzędu 0,003. Wyrocznią jest torch, a nie stary kod. Kolejność weight decay względem lookahead i norm loss bez zmian.
   `Ranger21.swap_weights_with_ema` zamienia tablice wagi i EMA miejscami, więc sprawdź, że aktualizacja EMA w miejscu nie zmienia wagi.
3. Shampoo: tylko gałąź `graft="adam"` i hiperparametry, osobny commit. `graft_step` dla `graft="sgd"` to `param.grad`, więc nie zmieniaj go w miejscu.
4. K-650 (Z-177, naprawa, osobny commit). Backward `transpose`, `pad`, `flip`, `roll` i `tile` czyta listę albo tablicę użytkownika (osie, szerokości, przesunięcia, powtórzenia).
   Zamień ją na własną krotkę albo kopię na początku operacji, razem z zagnieżdżonymi listami w `pad`. Dopuszczalne typy argumentów i komunikaty błędów bez zmian.
   Sprawdź tak samo pozostałe operacje z argumentem będącym listą (np. `split`, `expand`, `squeeze`, `expand_dims`). Te z tym samym błędem należą do K-650: dopisz je do wpisu i napraw tutaj.
5. K-651 (Z-178, naprawa, osobny commit). `_index_tensor` kopiuje tablicę indeksu, ale tensor zwraca bez kopii, więc backward `gather`, `scatter` (gradient `src`) i `nll_loss` czyta dane tensora użytkownika.
   Zmiana `target.data[...]` między forwardem a `backward` daje zły gradient bez ostrzeżenia. `cross_entropy` i warstwa `CrossEntropy` wołają `nll_loss`, więc naprawia je ta sama kopia, bez drugiej w `_cross_entropy_impl`.
   Gdy indeks jest tensorem, a wynik śledzi gradient (`_tracks_grad`), skopiuj jego tablicę przez `_own_argument` i użyj kopii w forwardzie i backwardzie. Nie podmieniaj samego tensora, bo jego hooki aktywacji
   nadal mają działać. Tablicy nie kopiuj drugi raz, a bez gradientu nie kopiuj wcale: w `gather` decyduje `a`, w `scatter` `src`, w `nll_loss` `log_probs`. Walidacja, komunikaty błędów i dtype indeksu bez zmian. Popraw też zdanie
   o odporności tych operacji we wpisie K-649.
6. Z-179 (docstring, osobny commit, bez zmiany działania kodu). W `_col2im_batched` (core/tensor/utils.py) dopisz po angielsku, ile pamięci potrzebuje col2im po F4.10f, w stylu docstringu `_im2col_batched`:
   suma w układzie (C, …, N) i przestawiony wynik istnieją naraz, czyli ok. 2× obraz. Ponowienie partiami rezerwuje cały wynik oraz kolumny, sumę i wynik jednej partii, więc może się zmieścić także wtedy,
   gdy pamięć się nie zwolniła (inaczej niż im2col na GPU). Nowych testów nie trzeba: ponawianie przy limicie puli sprawdza `test_folding_retries_under_cupy_memory_limit`.
Testy (commit 1): `test_optimizers.py` ma dla każdej z 13 klas wzorzec z torch albo niezależną implementację (`_DEFAULTS`, `_CUSTOM_CASES`, `_STRUCTURED_CASES`), a `test_optimizer_state.py` stan i wznowienie.
Dopisz tylko brakujące, tabelarycznie po klasach, według testów Adama z F4.10e (`test_adam_state_does_not_share_memory`, `test_adam_snapshot_is_not_changed_by_later_steps`, `test_adam_shared_parameter_matches_torch`):
bufory nie współdzielą pamięci z gradientem, wagą, innym parametrem ani wcześniejszym `state_dict()`; gradient po kroku jest bez zmian; stan zapisany starym kodem (hiperparametry jako tablice 0-d) daje się wczytać
i kontynuować; `OneCycleLR` zmieniający `beta1` daje ten sam wynik co wzorzec. RAdam, RAdamW, Ranger i Ranger21 w float32: 12 kroków z domyślną `beta2` wobec wzorca w float64, z tolerancją
wynikającą z float32. Ten test pada na obecnym kodzie, więc zapisz nowy K i oznacz test `xfail(strict=True)`; naprawia go pkt 2.
K-650 z `xfail(strict=True, reason="K-650")`: gradient po zmianie listy po forwardzie jak bez zmiany (wzór: `test_changed_list_keeps_the_gradient` w tests/core/test_ops_memory.py).
K-651 z `xfail(strict=True, reason="K-651")`: to samo dla indeksu i etykiet jako tensor w `gather`, `scatter`, `nll_loss`, `cross_entropy` i warstwie `CrossEntropy`, CPU i GPU (wzór: `test_index_array_is_copied`, który zostaje bez zmian).
Po naprawie, w osobnym commicie z testami nowego kodu: jedna kopia z gradientem i żadna bez niego, a hook aktywacji na tensorze indeksu nadal działa raz.
Kontrola czułości: korekcja z krokiem o jeden za mało (osobno `beta1` i `beta2`), `epsilon` pod pierwiastkiem, gradient zmieniony w miejscu, bufor współdzielony ze snapshotem, weight decay po kroku,
próg `rho_t` 4 zamiast 5, zamienione bety, brak własnej kopii osobno w każdej operacji z pkt 4 i 5, kopia indeksu także bez gradientu.
Pomiar: krok każdej z 13 klas przed i po, 200 parametrów po 4k i 1 parametr 1M, float32, na przemian, co najmniej 3 rundy, GPU i CPU (skrypt poza repo według `time_adam` ze `scripts/benchmark.py`).
Modele M1–M3 używają tylko Adama, więc `--suite models --models m2 m3 --amp both` (M3 w osobnym procesie) sprawdza same pkt 4 i 5 (pkt 5 to jedna kopia etykiet na krok). W `benchmark.py` pomiar Adama włącza `--ops adam`, a nie `adam_step`.
```

##### F4.10g-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F4.10g na gałęzi rework: 13 optymalizatorów w miejscu, K-650 i K-651 (Z-175, Z-177, Z-178, Z-179, D-138).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wspólne zasady optymalizacji i prompt F4.10g. Zakres: commity z `git log --oneline --grep="^F4.10g:"`.

Oprócz punktów szablonu sprawdź:
1. Każda z 13 klas: wzór zgodny z docstringiem i publikacją, te same miejsca `epsilon`, weight decay i przycięcia co przed zmianą. Żaden krok nie zmienia `param.grad`.
2. Stan: `state_dict()` zrobiony przed krokiem nie zmienia się po kroku, stan zapisany starym kodem się wczytuje, a `swap_weights_with_ema` działa po krokach w miejscu.
3. RAdam, RAdamW, Ranger i Ranger21 w float32 zgadzają się z torch także w krokach 5–8 (przejście przez próg `rho_t`).
4. K-650: żadna operacja z argumentem będącym listą nie czyta jej w backwardzie, a krotki, liczby, `None` i tablice NumPy działają jak przed zmianą.
5. K-651: `gather`, `scatter`, `nll_loss`, `cross_entropy` i warstwa `CrossEntropy` nie czytają w backwardzie tensora użytkownika. Kopia jest jedna, tylko z gradientem, a hooki aktywacji tensora indeksu działają jak przed zmianą.
6. Z-179: docstring `_col2im_batched` zgadza się z kodem i z pomiarem z sekcji „Przegląd F4.10f-C”, a w utils.py nie zmieniło się nic poza nim.
7. Pomiar w STATUS.md: urządzenie, wersja kodu, każda klasa przed i po, przebiegi na przemian.
```

#### F4.11 — punkt kontrolny F4 (R)

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po fazie F4 (zadanie F4.11). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów.

Dodatkowo:
- sprawdź kryterium fazy F4 (§4): uruchom przykład 02 przez 2 epoki z `ModelCheckpoint`, `EarlyStopping` i metryką z F4.7, przerwij po epoce 1 i wznów z pliku
  w nowym procesie (lokalnie, GTX 1060 albo CPU, bez poda); wynik porównaj z przebiegiem bez przerwy;
- sprawdź, czy K-023, K-234, K-272, K-286, K-302, K-305, K-328, K-398, K-447, K-471, K-574, K-581–K-593, K-608, K-611–K-643, K-645, K-646 i K-649–K-652 są zamknięte, a D-123–D-127, D-134, D-136, D-137 pkt 1 i D-138 (z uzupełnieniami Z-166, Z-171, Z-172, Z-173, Z-175, Z-177, Z-178 i Z-179) wdrożone i opisane. K-653, K-654 i K-655 mogą zostać otwarte (Z-181, Z-182, F5);
- rozpisz F5 (klasyczne ML) na podstawie szkicu z §4: tabela i sekcja „Faza F5” w §6 z promptami T, N i `<ID>-C`, na końcu punkt kontrolny F5. Przed promptami
  wykonaj sondę każdego podpakietu `ml/` wobec scikit-learn (także K-224 i K-426). Umieść też Z-181 i Z-182 (K-653, K-654 i K-655) według szkicu F5: w pierwszym zadaniu, które zmienia `core/tensor/ops.py`, albo jako małe zadanie T+N na początku F5;
- oceń zadanie [PLAN] F4.3 (podział na sesje, przeglądy po sesjach) i zasadę wspólnego kontraktu przed T (D-129);
- porównaj pomiar po F4.10g z F4.10 (tabele w STATUS.md; `scripts/benchmark.py --device gpu --suite models --amp both`, jeśli jest pod) i zaproponuj Z dla dalszych
  optymalizacji: [PLAN] kerneli CUDA w F8 (wybór operacji), D-126;
- sprawdź czas `pytest` (limit 2 min) i `pytest -m "gpu and not slow"`;
- zaproponuj merge `rework` → `main` po F4. Sam go nie wykonuj.
Commit po akceptacji: "plan: checkpoint F4".
```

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
- Każda klasa ma też test `gpu` w float32: dane i wyniki na GPU, wynik jak na CPU w tolerancji. Na GPU drzewa czytają hosta na węzeł, więc bierz do ok. 60 próbek.
- Każde T kończy kontrola czułości (§5.1 pkt 4a). Prompt podaje zmiany, które muszą dać porażkę. W raporcie i STATUS.md podaj listę zepsutych wersji i testów, które je wykryły.
- Na końcu N uruchom `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Wolne testy CPU uruchamiaj według AGENTS.md §7 (D-141).
  Uzupełnij angielskie docstringi naprawianych klas: cel z wzorem, kształty, atrybuty, wyjątki. Zmianę publicznego API dopisz do D-139.
- Zadanie T+N to jedna sesja i dwa commity z tym samym numerem: najpierw testy bez zmian w kodzie biblioteki, potem naprawa.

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

##### F5.1-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F5.1 na gałęzi rework: osie jako listy i tablice, `roll` i hook etykiet w `nll_loss` (K-653, K-654, K-655). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompt F5.1. Zakres: commity z `git log --oneline --grep="^F5.1:"`.

Oprócz punktów szablonu sprawdź:
1. Pozostałe operacje rdzenia, które przyjmują oś, kształt albo przesunięcie i czytają argument w backwardzie: czy lista i tablica działają albo dają błąd w forwardzie, na CPU i GPU.
2. Losowe osie i kształty (także `keepdims`, osie ujemne, tensor 0-d) wobec torch, wynik i gradient.
3. Hooki aktywacji `target` w `nll_loss` i `cross_entropy`: liczba wywołań, także z `checkpoint` i pod `no_grad()`.
4. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F5.2 — zaległości F4 w `Trainer` (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F5.2 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md D-134, D-136, D-140, K-647, K-656, K-657, Z-160, Z-167 i Z-183.
Zakres testów: tests/train/ (test_trainer.py, test_freezemanager.py, gradient_processor), tests/nn/deepsupervision/test_deepsupervision.py, testy `checkpoint` z F4.9a, tests/examples/test_cnn_cifar10.py.
Zakres naprawy: lunarlearn/train/trainer.py, lunarlearn/train/gradient_processor/gradient_processor.py, examples/02_cnn_cifar10.py.

K-656: `Trainer._initialize_lazy_layers` tworzy wagi leniwych warstw, a potem przywraca stan RNG sprzed ich utworzenia. Następne losowania powtarzają te same liczby: wagi pierwszej głowicy DeepSupervision są przeskalowaną kopią
wag pierwszej warstwy (korelacja 1,0). Skutek uboczny: wolny test `test_overfit_batch` pada od F4.8a (`39c6053`), bo zmienił się punkt startu.
K-657: `Trainer` rejestruje `optimizer.scheduler` tylko w konstruktorze. Scheduler przypisany później jest po cichu ignorowany, a LR się nie zmienia.
K-647: `GradientProcessor` używa modułu bieżącego backendu zamiast modułu gradientu, więc model z parametrami na CPU i GPU pada przy `accumulation_steps > 1` (TypeError) i przy szumie gradientu.
Z-183: przykład 02 rejestruje CosineAnnealing przez `trainer.scheduler_manager.register(...)`, bez właściciela, więc `ModelCheckpoint` i `Trainer.state_dict` zgłaszają ValueError.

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
Na końcu `pytest`, `pytest -m "slow and not gpu and not network"` (0 failed, F4.11: 1 failed), `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests examples`. Wdrożenie dopisz do D-134 i D-140.
W raporcie przypomnij właścicielowi, że po F5.2-C może polecić merge `rework` → `main` (D-141).
```

##### F5.2-C — przegląd krzyżowy (zalecany, razem z zaległym F4.8a-C)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F5.2 na gałęzi rework: losowanie wag, schedulery, `GradientProcessor` i przykład 02 (K-647, K-656, K-657, Z-160, Z-183, D-140), oraz zaległy przegląd F4.8a (K-634–K-636, D-134). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6, prompt F5.2 i prompt F4.8a (docs/archive/F4.md).
Zakres: commity z `git log --oneline --grep="^F5.2:"` i `git log --oneline --grep="^F4.8a:"`.

Oprócz punktów szablonu sprawdź:
1. Podgląd pierwszej partii z `DataLoader` z tasowaniem, augmentacją i `drop_last`, z generatorem i z modelem zawierającym BatchNorm, Dropout i `CheckpointBlock`: kolejność partii, statystyki i liczba kroków jak przy modelu
   zainicjalizowanym jawnie, na CPU i GPU. Wagi, maski i tasowanie nie powtarzają tych samych liczb.
2. Wznowienie z pliku po epoce 1 na CPU i GPU: wagi jak w przebiegu bez przerwy (kryterium F4, wynik F4.11 w STATUS.md).
3. Losowe harmonogramy zamrażania z `clip_norm`, `centralize`, szumem i AMP wobec pętli torch z `requires_grad_(False)`. Losowe zestawy granic polityk wobec odczytu D-134, także kilka polityk na tym samym celu.
4. Schedulery: optymalizator, warstwa, parametr, głowica DeepSupervision i ręczna rejestracja naraz, dwa kolejne `train()`, zapis i odczyt.
5. `test_overfit_batch` na własnych 10 ziarnach. Próg 0,15 bez zmian.
6. Uruchom `pytest -m "slow and not gpu and not network"`. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
Na końcu napisz właścicielowi, czy stan `rework` nadaje się do merge do `main` (D-141). Sam nie wykonuj merge.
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
Napraw: K-660 oraz K-658 i K-659 w ml/base.py i ml/preprocessing/, razem ze wszystkimi xfailami z F5.3. Kontrakt: D-139 i prompt F5.3.
Zakres zmian: lunarlearn/ml/base.py i ml/preprocessing/.
- W ml/base.py powstają prywatne funkcje używane potem przez wszystkie rodziny: sprawdzenie X, sprawdzenie pary X i y, sprawdzenie dopasowania i liczby cech oraz `_encode_labels` (dziś pięć kopii w `*/utils.py`).
  Konwersja przez `ensure_tensor`, typ przez `backend.DTYPE` odczytany w funkcji (K-004). Jedno sprawdzenie skończoności na `fit` i na `predict` to jeden odczyt hosta: opisz to w komentarzu.
- `ClassifierMixin.score` i `RegressorMixin.score` zwracają `float`. `ClusterMixin.fit_predict(X, y=None)` ignoruje y.
- Kopie `_encode_labels` w `*/utils.py` zostaw. Usuwa je zadanie N danej rodziny, gdy przechodzi na wspólną wersję.
- Preprocessing: skala 1 dla stałej kolumny (rozpoznanej tak, by błąd zaokrągleń w float32 nie dawał małej skali), `fit_transform` w Imputer przez `TransformMixin`, ValueError dla nieznanej kategorii bez wyjścia poza tablicę, także na GPU.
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
2. Losowe dane (skale 1e-3–1e6, float32 i float64, stałe kolumny, duże przesunięcia) wobec scikit-learn, także `inverse_transform`.
3. Liczba odczytów hosta w `fit` i `transform` na GPU.
4. Komunikaty błędów: podają wartość, oczekiwany kształt i sposób naprawy (AGENTS.md §6.2).
```

#### F5.4 — `linear` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.4 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/linear/ → tests/ml/linear/ i wpisy w tests/ml/contract_checks.py.
Wyrocznia: `sklearn.linear_model` (LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression). Przeczytaj w docs/STATUS.md D-139, K-426, K-661, K-662, K-663 i Z-051.

1. LinearRegression i RidgeRegression: `coef_`, `intercept_` i predykcje w float64, z biasem i bez, X (n,), diabetes i dane syntetyczne, kilka `alpha`. K-661: Ridge z domyślnym biasem pada na `I[0, 0] = 0`. Bias bez kary.
   Float32 z cechami przesuniętymi o 1e3: predykcje jak w float64 w tolerancji.
2. LassoRegression i ElasticNetRegression (K-661, K-662): cel jak w scikit-learn, 1/(2n)·‖y − Xw − b‖² + alpha·‖w‖₁, a dla ElasticNet alpha·(l1_ratio·‖w‖₁ + (1 − l1_ratio)/2·‖w‖²). Cechy nieśrodkowane (bias inny niż średnia y), bez biasu,
   zerowa kolumna, `alpha` od prawie 0 do wartości zerującej wszystkie wagi, `l1_ratio` 0, 0,5 i 1 (Lasso). Dokładne zera i warunki optymalności z podgradientu.
   K-662 jest zasłonięte przez K-661: sprawdź je na kopii z tymczasową poprawką.
3. LogisticRegression (K-663): cel jak w scikit-learn, średnia entropia + ‖W‖²/(2nC), bias bez kary. Dla dwóch klas współczynnik kary jest dwa razy większy, ‖W‖²/(nC), bo softmax z dwiema kolumnami i W = [−w/2, w/2] ma ‖W‖² = ‖w‖²/2;
   F4.11 potwierdziło to z `sklearn.linear_model.LogisticRegression` do 2e-8. Porównuj prawdopodobieństwa po zbieżności, dla 2 i 3 klas, kilku C i bez biasu. Cechy standaryzuj, a gdy trzeba, dobierz `optim` i `max_iter`.
   `tol` (nowy argument, D-139): zatrzymanie przed `max_iter` i atrybut `n_iter_`. Etykiety {2, 5} i {−1, 1} z rejestru kontraktu.
4. K-426: co najmniej dwie iteracje dla wektora z `requires_grad=True` i dla macierzy obliczonej z innego tensora, na CPU i GPU (`gpu`). Gradient danych wejściowych zostaje `None`.
5. Z-051 (`gpu`): LogisticRegression z AMP. Skala rośnie według reguły skalera, a wynik po treningu jest jak bez AMP w tolerancji. Usunięcie `update_scale()` daje porażkę.
Kontrola czułości: kara na biasie, `alpha` bez n, `alpha/2` zamiast `alpha`, brak centrowania X, zamienione człony l1 i l2, brak mnożnika 2 dla dwóch klas, cechy z grafem, brak `update_scale()`, `tol` porównany z wartością straty zamiast ze zmianą.
```

#### F5.4N — naprawa `linear`

**Agent · effort:** Codex · high

```text
Zadanie F5.4N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-426, K-661, K-662, K-663, a K-658 i K-659 w ml/linear/, razem ze wszystkimi xfailami z F5.4. Kontrakt: D-139 i prompt F5.4. Zakres zmian: lunarlearn/ml/linear/.
- `Tensor` nie ma przypisania do elementu (celowo, jak w K-648). W Ridge zbuduj diagonalę kary bez przypisania, a pętle współrzędnych w Lasso i ElasticNet prowadź na tablicach `xp` i opakuj wynik w `Tensor` na końcu.
- Lasso i ElasticNet: centruj X i y, bias licz na końcu. Residuum aktualizuj po każdej współrzędnej zamiast liczyć X·w od nowa. Na GPU ogranicz odczyty hosta do warunku stopu raz na przebieg.
- LogisticRegression: `classes_` i kodowanie etykiet ze wspólnej funkcji, dane odłączone od grafu przed zmianą kształtu, skala C i `tol` według D-139. `W` i `b` zostają parametrami optymalizatora, a `coef_` o kształcie (K, d) i `intercept_` (K,)
  opisz w docstringu, także dla dwóch klas, gdzie scikit-learn ma jeden wiersz.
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
2. LogisticRegression z różnymi optymalizatorami, `use_amp=False` przy włączonym AMP i ponowne `fit` na tym samym obiekcie (stan optymalizatora z poprzedniego dopasowania).
3. Pamięć: `fit` nie trzyma grafu ani danych po zakończeniu.
4. Test AMP pada po usunięciu `update_scale()` na kopii (Z-051).
```

#### F5.5 — `tree` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.5 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/tree/ → tests/ml/tree/ i wpisy w tests/ml/contract_checks.py. Wyrocznia: `sklearn.tree`. Przeczytaj w docs/STATUS.md D-139, K-664 i K-665.

1. DecisionTreeClassifier i DecisionTreeRegressor: `max_depth` 1–5 i None, `min_samples_split`, `min_samples_leaf`: predykcje i prawdopodobieństwa jak w scikit-learn na danych bez remisów, iris i diabetes (w remisach porównaj nieczystość liści).
   Próg to środek między sąsiednimi wartościami. Jedna klasa, stałe cechy, jedna próbka.
2. K-664: podział o zerowym zysku jest przyjmowany, gdy węzeł nie jest czysty (XOR: accuracy 1,0, dziś 0,5), w obu klasach. Węzeł czysty nie jest dzielony.
3. K-665: regresor w float32 z y przesuniętym o 1e4 daje te same podziały co w float64, a błąd predykcji jest rzędu precyzji float32 (dziś 2,2).
4. Nowe argumenty z D-139, testy z xfail(strict=True, reason="K-666") dla `max_features` i "K-668" dla `sample_weight`:
   - `fit(X, y, sample_weight=None)`: całkowite wagi równoważne powtórzeniu próbek, wagi ułamkowe wobec scikit-learn, waga 0 usuwa próbkę z podziałów, ujemne wagi, zły kształt i suma 0 dają ValueError;
   - `max_features=None` (None, liczba, ułamek, "sqrt", "log2", jak `_resolve_max_features`): cechy losowane w każdym węźle osobno. Test właściwości: przy `max_features=1` jedno głębokie drzewo używa więcej niż jednej cechy,
     z tym samym ziarnem wynik jest ten sam, a przy None nie zużywa liczb losowych.
5. Kształty i typy liści, predykcja dla 5000 próbek (`slow`, jeśli trwa ponad 2 s), GPU na małych danych.
Kontrola czułości: `<` zamiast `<=` przy progu, próg równy wartości zamiast środka, odrzucony podział o zerowym zysku, `min_samples_leaf` o jeden za małe, nieważona liczność przy wagach, cechy losowane raz na drzewo, wariancja jako E[y²] − E[y]² bez centrowania.
```

#### F5.5N — naprawa `tree`

**Agent · effort:** Codex · high

```text
Zadanie F5.5N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-664, K-665, a K-658 i K-659 w ml/tree/, razem ze wszystkimi xfailami z F5.5, także tymi z K-666 i K-668 (nowe argumenty drzew). Kontrakt: D-139 i prompt F5.5.
Zakres zmian: lunarlearn/ml/tree/ i przeniesienie `_resolve_max_features` z ml/ensemble/utils.py do ml/tree/utils.py (import w `ensemble` bez zmiany zachowania).
- Dodaj `sample_weight` do `fit` i `max_features=None` do konstruktora obu drzew. Bez wag i z `max_features=None` wyniki zostają takie jak dziś (poza K-664 i K-665). `min_samples_split` i `min_samples_leaf` liczą próbki, a nie wagi, jak w scikit-learn.
- Nieczystość regresora licz z y odjętym o średnią węzła. Warunek stopu to czysty węzeł, nie brak zysku.
- Predykcja: zamiast pętli po próbkach przechodź drzewo grupami próbek (maska na węzeł). Kod ma zostać czytelny, a wynik ten sam. Zmierz `fit` i `predict` (5000×20 CPU, 300×10 GTX 1060) przed i po.
- `value` liści i `_TreeNode` zostają, bo F5.6 zmienia w nich wartości liści.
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
3. `max_features` a cechy stałe w węźle: scikit-learn szuka dalej, gdy żadna wylosowana cecha nie daje podziału.
4. Czas `fit` i `predict` na CPU i GTX 1060 wobec pomiaru w commicie.
```

#### F5.6 — `ensemble` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.6 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/ensemble/ → tests/ml/ensemble/ i wpisy w tests/ml/contract_checks.py.
Wyrocznia: `sklearn.ensemble`, SAMME (Zhu i in. 2009), AdaBoost.R2 (Drucker 1997), gradient boosting (Friedman 2001). Przeczytaj w docs/STATUS.md D-139 i K-666–K-669.

1. RandomForestClassifier i RandomForestRegressor (K-666): klasa, której brakuje w próbie bootstrap (rzadka klasa, wiele ziaren), nie psuje `predict_proba`, a `classes_` obejmuje wszystkie klasy z y. Cechy losowane na podział.
   `bootstrap=False` z `max_features=None` daje pojedyncze drzewo. Domyślne `max_features`: "sqrt" w klasyfikatorze i 1.0 w regresorze. Jakość na wine i diabetes (podział trening/test, średnia z kilku ziaren) nie gorsza niż w scikit-learn o więcej niż tolerancja.
2. GradientBoostingRegressor: dokładnie jak w scikit-learn (sonda: 9e-16). GradientBoostingClassifier (K-667): liść to krok Newtona, suma r podzielona przez sumę p(1 − p), prawdopodobieństwa jak w scikit-learn do 1e-9 (próbna poprawka w F4.11: 4e-16)
   dla 1, 10 i 50 rund, z `learning_rate` i `max_depth`. Klasyfikator jest dwuklasowy: trzy klasy dają czytelny ValueError.
3. AdaBoostClassifier (K-668): SAMME na drzewach z `sample_weight`, bez losowania. Predykcje, `estimator_weights_` i `estimator_errors_` jak w scikit-learn z `DecisionTreeClassifier(max_depth=1)` na danych bez remisów, dla 2 i 5 klas.
   F4.11 potwierdziło zgodność wszystkich predykcji własnej pętli SAMME ze scikit-learn. Stop przy błędzie ≥ 1 − 1/K bez dodania złego drzewa, przy błędzie 0 koniec po tym drzewie.
4. AdaBoostRegressor (K-669): ważona mediana predykcji drzew i `learning_rate` w wykładniku wag próbek: beta^((1 − L)·learning_rate). Wzór sprawdź testem na podstawionych drzewach o zadanych predykcjach (mediana ręcznie, także przy jednym dominującym drzewie),
   a jakość na diabetes wobec scikit-learn z tolerancją.
5. Determinizm przy stałym ziarnie, dwa kolejne `fit` na tym samym obiekcie, `n_estimators=1`.
Kontrola czułości: średnia residuów w liściu zamiast kroku Newtona, stop przy 0,5, brak składnika log(K − 1), wagi bez normalizacji, średnia zamiast mediany, `learning_rate` pominięty w wagach próbek, `classes_` z pierwszego drzewa,
cechy losowane na drzewo, `searchsorted` na etykietach z przerwami.
```

#### F5.6N — naprawa `ensemble`

**Agent · effort:** Codex · high

```text
Zadanie F5.6N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-666, K-667, K-668, K-669, a K-658 i K-659 w ml/ensemble/, razem ze wszystkimi xfailami z F5.6. Kontrakt: D-139 i prompt F5.6. Zakres zmian: lunarlearn/ml/ensemble/ i, tylko dla wartości liści, ml/tree/.
- Etykiety koduj raz w zespole. Drzewa uczą się na kodach, a prawdopodobieństwa drzewa rozkładaj na kolumny zespołu według `classes_` drzewa.
- Lasy przekazują `max_features` do drzew (F5.5N) zamiast wycinać kolumny. Atrybut `features_` traci sens: usuń go i zapisz to w D-139.
- GradientBoostingClassifier: po dopasowaniu drzewa do residuów zamień wartości liści na krok Newtona. Zabezpiecz sumę p(1 − p) bliską 0 jak scikit-learn (liść 0). Potrzebny jest numer liścia każdej próbki: dodaj w `tree` jedną prywatną metodę.
- AdaBoostClassifier: `sample_weight` zamiast losowania. AdaBoostRegressor: losowanie z wagami zostaje (AdaBoost.R2), predykcja to ważona mediana liczona na tablicach, bez pętli po próbkach.
- Wzory SAMME, AdaBoost.R2 i kroku Newtona podaj w docstringach i komentarzach. To materiał edukacyjny.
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
```

#### F5.7 — `svm`, `naive_bayes` i `neighbors` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.7 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/svm/, ml/naive_bayes/, ml/neighbors/ → tests/ml/svm/, tests/ml/naive_bayes/, tests/ml/neighbors/ i wpisy w tests/ml/contract_checks.py.
Wyrocznia: `sklearn.naive_bayes`, `sklearn.neighbors`, `sklearn.svm.SVC(kernel="linear")` i `SVR(kernel="linear")`. Przeczytaj w docs/STATUS.md D-139, K-670 i K-671.

1. GaussianNB, BernoulliNB, MultinomialNB: prawdopodobieństwa i atrybuty jak w scikit-learn (iris, wine, dane zliczeń), różne `alpha`, `binarize=None`, rzadka klasa.
   K-670: argument `eps` GaussianNB działa jak `var_smoothing`, czyli dodaje eps·max(wariancja cech) (wine: dziś różnica prawdopodobieństw 4,8e-3). Float32 z cechami przesuniętymi o 1000: prawdopodobieństwa skończone i jak w float64 w tolerancji (dziś NaN).
   MultinomialNB z `alpha=0`: wyniki skończone, jak w scikit-learn z `force_alpha=False` (dziś NaN).
2. KNNClassifier i KNNRegressor: k = 1, 5 i n, sąsiedzi i predykcje jak w scikit-learn bez remisów odległości, remis głosów (najmniejsza klasa). K-671: float32 z danymi przesuniętymi o 1e4 daje tych samych sąsiadów co float64.
   `n_neighbors` większe niż liczba próbek i niedodatnie: ValueError. Różna liczba próbek X i y na GPU: ValueError (dziś przechodzi po cichu).
3. LinearSVC i LinearSVR: wartość celu po treningu najwyżej 1% powyżej optimum scikit-learn (sonda: 0,4% i 0,03%), predykcje, `decision_function` (znak, kształt dla 2 i 3 klas), bez biasu, wpływ `reg` i `eps`. Cel i odpowiednik `C` = 1/(n·reg) wyprowadź w komentarzu z docstringu klasy.
Kontrola czułości: `eps` bezwzględne, prawdopodobieństwa a priori jednakowe, wariancja z n − 1, brak składnika log(1 − p) w BernoulliNB, odległości bez centrowania, k + 1 sąsiadów, kara na biasie SVM, strata zawiasowa bez marginesu 1.
```

#### F5.7N — naprawa `svm`, `naive_bayes` i `neighbors`

**Agent · effort:** Codex · high

```text
Zadanie F5.7N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-670, K-671 w ml/neighbors/, a K-658 i K-659 w tych trzech rodzinach, razem ze wszystkimi xfailami z F5.7. Kontrakt: D-139 i prompt F5.7.
Zakres zmian: lunarlearn/ml/svm/, ml/naive_bayes/, ml/neighbors/ i wspólna prywatna funkcja kwadratów odległości w ml/ (użyje jej też F5.8N).
- Odległości: odejmij od obu zbiorów średnią danych uczących przed wzorem ‖x‖² + ‖c‖² − 2x·c. Wzór zostaje, bo nie tworzy tablicy (n, m, d). W komentarzu wyjaśnij utratę cyfr.
- GaussianNB: wariancje z danych odjętych o średnią klasy, a gęstość z (x − średnia)². Nazwa argumentu `eps` zostaje, docstring opisuje nowe znaczenie (jak `var_smoothing`).
- MultinomialNB: dolna granica `alpha` 1e-10, jak w scikit-learn z `force_alpha=False`.
```

##### F5.7N-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F5.7 (testy) i F5.7N (naprawa) na gałęzi rework: `ml/svm`, `ml/naive_bayes` i `ml/neighbors`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076). Przeczytaj też wstęp „Faza F5” w §6 i prompty tego zadania.
Zakres: commity z `git log --oneline --grep="^F5.7:"` i `git log --oneline --grep="^F5.7N:"`.

Oprócz punktów szablonu sprawdź:
1. Float32 z przesunięciami 1e2–1e5 i skalami 1e-3–1e3 wobec float64: sąsiedzi, prawdopodobieństwa, najmniejsza bezpieczna separacja. Granicę opisuje docstring.
2. LinearSVC i LinearSVR na danych o różnych skalach: czy domyślne `lr` i `n_epochs` zbiegają i co mówi o tym docstring.
3. Pamięć tablicy odległości na GPU dla 10 000 × 10 000.
```

#### F5.8 — `cluster` i `decomp` (T)

**Agent · effort:** Codex · high

```text
Zadanie F5.8 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Zakres: lunarlearn/ml/cluster/ i ml/decomp/ → tests/ml/cluster/, tests/ml/decomp/ i wpisy w tests/ml/contract_checks.py.
Wyrocznia: `sklearn.cluster`, `sklearn.mixture.GaussianMixture`, `sklearn.decomposition`, `sklearn.discriminant_analysis.LinearDiscriminantAnalysis`. Przeczytaj w docs/STATUS.md D-139, K-224 i K-671–K-673.

1. KMeans i MiniBatchKMeans: inertia nie gorsza niż w scikit-learn o więcej niż tolerancja (iris, kule gaussowskie), `init` "random" i "k-means++", pusty klaster, `n_clusters` = 1 i n, więcej klastrów niż próbek → ValueError.
   Niezmiennik: `inertia_` równa sumie kwadratów odległości od przypisanych centrów policzonej w teście w float64. K-671: to samo w float32 z danymi przesuniętymi o 1e3 i 1e4 (dziś 57,0 zamiast 81,85, a przy 1e4 wartość ujemna).
2. K-224 (`gpu`): KMeans, MiniBatchKMeans i GaussianMixture kończą `fit` na GPU, a wynik ma jakość jak na CPU. `init="random"` też.
3. GaussianMixture: `score_samples` wobec scikit-learn przy tych samych parametrach (podstaw parametry w teście) i średnia log-wiarygodność po `fit` z tolerancją. Wagi sumują się do 1, log-wiarygodność nie maleje między iteracjami, `reg_covar` przy zdegenerowanym klastrze.
4. PCA i IncrementalPCA: składowe, `explained_variance_`, `explained_variance_ratio_`, `whiten`, `inverse_transform`, `n_components` od 1 do min(n, d), partie różnej długości w `partial_fit`.
   K-673: znak składowych jak w scikit-learn (`svd_flip`, największa co do modułu waga każdej składowej jest dodatnia), więc wyniki porównuj ze znakiem.
5. LDA (K-672): kowariancja dzielona przez n, jak w scikit-learn 1.10 (dziś n − K, skala rzutu sqrt(147/150) na iris). Prawdopodobieństwa, `explained_variance_ratio_`, rzut z dokładnością do znaku wobec `solver="eigen"`.
   Dla d < K − 1 `n_components_` = min(K − 1, d) i tyle kolumn ma rzut (dziś 2 i 1). `n_components` większe od granicy: ValueError jak w scikit-learn. `reg_cov` ustaw w porównaniach na 0 albo porównaj z tolerancją z tego wynikającą.
Kontrola czułości: inertia ze wzoru bez centrowania, k-means++ z prawdopodobieństwem ∝ odległości zamiast kwadratu, `n_init` wybierający ostatni wynik, brak `reg_covar`, wariancja PCA z n zamiast n − 1, brak ustalenia znaku, kowariancja LDA z n − K,
średnia w IncrementalPCA bez korekty na nową partię.
```

#### F5.8N — naprawa `cluster` i `decomp`

**Agent · effort:** Codex · high

```text
Zadanie F5.8N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F5” w §6.
Napraw: K-224, K-671 w ml/cluster/, K-672, K-673, a K-658 i K-659 w obu rodzinach, razem ze wszystkimi xfailami z F5.8. Kontrakt: D-139 i prompt F5.8. Zakres zmian: lunarlearn/ml/cluster/ i ml/decomp/.
- K-224: `xp.random.choice(n, size=1, p=probs)[0]`, co na CPU daje te same losowania. Dotyczy to każdego miejsca w `cluster`, także inicjalizacji GaussianMixture. Prawdopodobieństwa sumuj w typie, którego wymaga NumPy (tolerancja sumy w float32).
- KMeans i MiniBatchKMeans: centrowanie danych raz na `fit`, wspólna funkcja odległości z F5.7N (jeśli F5.7N jeszcze nie było, utwórz ją tutaj). Inertię licz z różnic x − centrum przypisanego klastra.
- PCA i IncrementalPCA: jedna wspólna funkcja ustalania znaku.
- LDA: dzielnik n, `n_components_` = min(K − 1, d). Zmień docstring i opisz różnicę wobec nieobciążonej kowariancji n − K.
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
```

#### F5.9 — `recommender`: SGD na mini-partiach (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F5.9 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2. Przeczytaj też wstęp „Faza F5” w §6 oraz w docs/STATUS.md D-139, K-658, K-659 i K-674.
Zakres testów: tests/ml/recommender/ (istniejący test_recommender_utils.py zostaje) i wpisy w tests/ml/contract_checks.py. Zakres naprawy: lunarlearn/ml/recommender/.
Wyrocznia: pętla SGD w NumPy w float64 napisana w teście, te same czynniki początkowe i kolejność próbek.

K-674: MatrixFactorization i BiasedMF robią na epokę jeden krok z sumą gradientów wszystkich ocen. Docstring opisuje SGD, `shuffle` nie ma wpływu, a przy 5000 ocen i domyślnym LR trening się rozbiega (inf, NaN).

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają, oznacz xfail(strict=True) z właściwym K.
1. Nowy argument `batch_size=64` (D-139). Czynniki i biasy po 1 i 3 epokach wobec pętli NumPy dla `batch_size` 1, 7 i n, `shuffle=False`, z karą i bez. Reguła kroku: suma gradientów ocen w partii (także gdy użytkownik lub przedmiot powtarza się w partii),
   kara na każdą ocenę jak dotąd. Jeśli reguła z kodu jest inna, zapisz ją w teście i zatrzymaj się tylko wtedy, gdy przeczy docstringowi.
2. `shuffle=True`: wynik zależy od ziarna i jest powtarzalny, każda ocena użyta raz na epokę.
3. Zbieżność na danych syntetycznych z macierzy niskiego rzędu (5000 ocen, domyślny LR): skończone wartości, RMSE na danych odłożonych wyraźnie niższe niż przewidywanie średniej. Oznacz `slow`, jeśli trwa ponad 2 s.
4. Kontrakt: X (n, 2) z identyfikatorami całkowitymi, identyfikatory ułamkowe, ujemne i spoza zakresu → ValueError, przycięcie do `min_rating` i `max_rating`, `score` = R². `batch_size` niedodatni albo ułamkowy → ValueError.
5. `gpu`: ten sam przebieg na GPU z `shuffle=False` jak na CPU w tolerancji float32.
Kontrola czułości: krok raz na epokę, średnia zamiast sumy, nadpisanie zamiast sumowania przy powtórzonych indeksach, czynniki przedmiotu liczone z już zmienionych czynników użytkownika, ostatnia niepełna partia pominięta, `shuffle` bez wpływu.

COMMIT 2 — naprawa według D-139 i pkt 1. Wspólną pętlę partii obu klas trzymaj w ml/recommender/utils.py, jeśli upraszcza to kod. Docstringi: wzór celu i kroku, znaczenie `batch_size` i wpływ na stabilność.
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
```

#### F5.10 — punkt kontrolny F5 (R)

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po fazie F5 (zadanie F5.10). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów.

Dodatkowo:
- sprawdź kryterium fazy F5 i M4 (§4): uruchom każdy publiczny estymator `lunarlearn.ml` na CPU (float64 i float32) i GPU i porównaj ze scikit-learn własnym skryptem poza repo, bez kopiowania testów fazy.
  Protokół sondy F4.11 opisuje STATUS.md („Punkt kontrolny F4”). Wynik zapisz jako tabelę klasa → różnica;
- sprawdź, czy K-224, K-426, K-647, K-653–K-674 są zamknięte, a D-139, D-140 i D-141 wdrożone i opisane;
- sprawdź, czy merge `rework` → `main` po F5.2 został wykonany (D-141). Zaproponuj następny merge po F5. Sam go nie wykonuj;
- sprawdź czas domyślnego `pytest` (limit 2 min, z xdist i bez), `pytest -m "slow and not gpu and not network"` i `pytest -m "gpu and not slow"`;
- rozpisz F6 (dane) na podstawie szkicu z §4: tabela i sekcja „Faza F6” w §6 z promptami T, N i `<ID>-C`, na końcu punkt kontrolny F6. Najpierw zaproponuj wspólne kontrakty według D-129 z listą przypadków z §2 (D-141),
  a przed promptami wykonaj sondę `data/` i `tokenizer/`;
- oceń, czy kontrakt D-139 ograniczył liczbę zadań „a” wobec F4, i czy opcjonalne przeglądy C były potrzebne;
- przypomnij właścicielowi o W5 (dane `ml` dla strony) i o niewykonanym W4, jeśli dalej czeka.
Commit po akceptacji: "plan: checkpoint F5".
```

### Dalej

Prompty dla fazy F6 dopisze punkt kontrolny F5.10 (wpis wyżej). Jeśli doszedłeś tutaj, a sekcji „Faza F6”
nie ma — F5.10 nie został wykonany albo nie dokończył zadania.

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
