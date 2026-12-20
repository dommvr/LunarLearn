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
  przeglądy (D-110, D-111, D-114, D-120, D-122) i każdy dał zadanie „a”.
- **T+N** (jedna sesja, dwa commity) sprawdza się przy poprawkach do ok. 6 K z gotową wyrocznią, zwykle po przeglądzie C. Przegląd C po takim
  zadaniu poza rdzeniem jest opcjonalny (D-129).
- Agent nie jest sztywny: gdy skończy się limit jednego narzędzia, zadanie może wziąć drugi agent —
  zasady w AGENTS.md są wspólne. Wyjątek: etap P zostaw Claude Code (tryb planowania).

Zadania faz szkicowych (F5–F9) dostaną agenta i effort przy rozpisywaniu w punkcie kontrolnym (R).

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

Merge `rework` → `main` po M1 wykonano w F2.9, po M3 w F3.14, a po F3 po F3.27 (`f2c9647`), wszystkie na polecenie właściciela (D-078). Następne merge proponuje punkt kontrolny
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
| F4.2 | T+N | Stan kar złożonych, odczyt i CSV `History`, liczby zespolone w `serialize_value`, `GradsLogger` | wzór w torch, cykl zapis → odczyt, NumPy | K-234, K-574, K-588 | Codex · medium, C: Claude Code · high (opcjonalny) |
| F4.3 | [PLAN] | Zapis i wznowienie treningu: stan 23 optymalizatorów po nazwach parametrów, plik `.npz` (D-123), `Trainer.state_dict` (epoki, kroki, historia, schedulery, skaler AMP, RNG) | trening wznowiony = trening bez przerwy, `torch.optim` dla Adama i SGD z momentum | K-272 | P: Claude Code · xhigh, E: Codex · według planu, C: Claude Code · xhigh |
| F4.4 | T, N | Callbacki: protokół, `stop_training`, EarlyStopping, ModelCheckpoint, `gradient_check` | logika z D-124 odtworzona w teście, różnice skończone w float64 | K-286, K-589 | Codex · high, C: Claude Code · high |
| F4.5 | T, N | Metryki klasyfikacji i regresji: `BaseMetric`, Accuracy, Precision, Recall, F1, TopK, AUROC, AUPRC, MSE, MAE, RMSE, R2 | `sklearn.metrics` | K-581–K-584 | Codex · high, C: Claude Code · high |
| F4.6 | T, N | Pozostałe metryki: IoU, Dice, BoxIoU, mAP, Perplexity, BLEU, CorpusBLEU, ROUGE-L, SSIM, FID, Inception Score | sklearn, torch, scipy, wzory z publikacji | K-023, K-585–K-587, K-593 | Codex · high, C: Claude Code · high |
| F4.7 | F | Metryki w `Trainer`: historia, pasek postępu, `logs` callbacków, `evaluate` | sklearn na predykcjach z tych samych partii | — | Codex · high, C: Claude Code · high |
| F4.8 | T, N | Zamrażanie: `requires_grad` zgodne z masterem, `zero_grad`, polityki FreezeManager, FreezeManager jako callback | pętla torch z `requires_grad_(False)` | K-590, K-591 | T: Codex · high, N: Codex · xhigh, C: Claude Code · xhigh |
| F4.9 | T, N | Regularyzatory aktywacji (D-127) | kara w torch na wyjściu warstwy | K-398 | Codex · high, C: Claude Code · high |
| F4.10 | S | Pomiar AMP (Z-095) i benchmark CPU vs GPU, skrypt `scripts/benchmark.py` | profil CuPy, zdarzenia CUDA | — | Codex · high · pod RTX 4090 |
| F4.11 | R | Punkt kontrolny F4 → rozpisanie F5 | | | Claude Code · xhigh |

**Zależności:** F4.0 przed F4.1 (krótszy STATUS.md dla wszystkich dalszych zadań). F4.1 → F4.2 → F4.3 (stan modułu, historii i kar w pliku). F4.3 → F4.4 (ModelCheckpoint), F4.4 → F4.7 i F4.8 (protokół callbacków).
F4.5 → F4.6 (kontrakt `BaseMetric`) → F4.7. F4.9 zależy tylko od F4.1 i może iść wcześniej, gdy inne zadanie utknie. F4.10 można uruchomić w dowolnym
momencie, gdy jest pod.

**Kryterium ukończenia fazy:** model, optymalizator i trening zapisane do pliku i wczytane w nowym procesie dają ten sam dalszy trening na CPU i GPU.
Callbacki, metryki i FreezeManager działają w `Trainer`. K z tabeli są zamknięte. Callbacki, metryki, FreezeManager i logi mają w STATUS.md §3 co najmniej L2.

Pomiar AMP (Z-095) w F4.10: w F3.27 obecny i stary kod na tym samym podzie dały ten sam czas (±3%). Wolniejsze wyniki AMP względem F3.6 i F3.13 wynikały z hosta.
AMP wydłuża krok M3 o ok. 57% (49,95 wobec 31,91 ms) i epokę M2 o ok. 6% (13,3 wobec 12,5 s). Wynik pomiaru wybiera optymalizacje dla F8.

### F5 — Klasyczne ML  *(szkic)*

Każdy podpakiet `ml/` (linear, tree, ensemble, svm, naive_bayes, neighbors, cluster, decomp, recommender,
preprocessing) jako para T/N; wyrocznia: scikit-learn na danych syntetycznych i iris/wine/diabetes
(z `sklearn.datasets`, w testach). Dla modeli losowych (las, k-means) porównuj jakość (accuracy, inertia)
z tolerancją, nie dokładne wartości. Punkty ML z TODO. → **M4**.
W `linear` test z markerem `gpu`: `LogisticRegression` z AMP, skala rośnie według reguły skalera, a usunięcie
`update_scale()` daje porażkę (Z-051).
K-426 w `linear`: `LogisticRegression.fit` zmienia kształt cech przed pętlą, więc druga iteracja wpada na zwolniony graf. Odłączyć cechy przed zmianą kształtu.
Test: co najmniej dwie iteracje dla wektora z `requires_grad=True` i dla macierzy obliczonej z innego tensora, na CPU i GPU (marker `gpu`).
K-224: `KMeans` i `MiniBatchKMeans` nie działają na GPU, więc w `cluster` potrzebny jest też test z markerem `gpu`.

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
odmrożenie regularyzatorów, także `Contractive` (reszta K-398, D-127); kwantyzacja (odmrożenie, K-021).
Kolejność optymalizacji (w tym wyłączanie gradientu wag zamrożonych, D-126) wybiera pomiar F4.10.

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
Po `pytest` (i `pytest -m gpu`, jeśli dotyczy) zrób commit z testami i krótkim wpisem „Przegląd {ID}” w STATUS.md: "{ID}-C: ...".
Bez nowych testów commit obejmuje tylko STATUS.md.

Wynik: lista uwag, najpierw poważne, potem drobne; każda z plik:linia, uzasadnieniem i proponowaną poprawką. Osobno dopisane testy i uszkodzenia,
które wykrywają. Jeśli nie ma uwag — napisz to wprost.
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
w nowym czacie autora albo wpis K w STATUS.md. Brakujące testy przegląd dopisuje sam (D-076).

Prompty dla kolejnej fazy dopisuje tu jej poprzedzający punkt kontrolny R (szablon §5.5); nowe zadanie dodane
między punktami kontrolnymi (decyzja właściciela, przyjęta propozycja Z) dostaje wpis w odpowiednim miejscu kolejki.

Prompty zamkniętych faz: F0 i F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`.

### Faza F3

Wspólne dla promptów tej fazy:
- Sonda F2.9 utworzyła i uruchomiła każdą klasę z F3 i porównała ją z PyTorchem. K wymienione w promptach T są potwierdzone uruchomieniem,
  chyba że wpis w STATUS.md mówi „z lektury”. Nie uruchamiają punktu 5 szablonu §5.1 („> ~30% porażek z jednej przyczyny”). Zatrzymaj się
  dopiero przy nowej przyczynie, której prompt nie wymienia.
- Błędy często zasłaniają się kolejno. Zasłonięte przypadki sprawdź na kopii pakietu poza repo z tymczasową poprawką. W xfail podaj K, które
  zatrzymuje test jako pierwsze, a w komentarzu następne.
- Kontrakty, których kod jeszcze nie spełnia, opisują decyzje D-060–D-063, D-070–D-077, D-079 i D-081 w STATUS.md §4.
- K-421 (D-091): do F3.14b graf, na którym nikt nie wywoła `backward`, czeka na `gc` (0,5–1,3 GiB na partię w M2 i M3). Testy pamięci i słabych referencji
  sprawdzaj po `backward` albo w `no_grad()`. Kod biblioteki liczy wartości pomocnicze (statystyki, iteracje, próbki) w `no_grad()` albo na tablicach,
  a nie operacjami z grafu zakończonymi `detach`.
- K, których nie ma w STATUS.md §6, są naprawione. Ich opisy znajdziesz po numerze w docs/archive/.
- Minimum dla każdej warstwy z wagami, o ile prompt nie mówi inaczej:
  1. forward oraz gradienty wejścia i wszystkich parametrów w float64 zgodne z wyrocznią, z tymi samymi wagami;
  2. drugie wywołanie z inną liczbą próbek, a gdzie ma to sens, także z innym rozmiarem przestrzennym lub inną długością sekwencji;
  3. `state_dict()` wczytany do nowej, jeszcze niezainicjalizowanej warstwy daje ten sam wynik od pierwszego forwardu;
  4. ustawienia warstwy (`frozen`, `decay_exempt`, `lr_scale`) docierają do jej parametrów, jak w `Dense`;
  5. test z markerem `gpu` w float32: forward i gradienty jak na CPU, a wagi i wynik na GPU.
- Każde T kończy kontrola czułości (§5.1 pkt 4a). Prompt podaje zmiany, które muszą dać porażkę. W raporcie i STATUS.md podaj listę
  zepsutych wersji i testów, które je wykryły.
- Na końcu N uruchom `pytest`, `pytest -m gpu` i `ruff check lunarlearn tests`. Uzupełnij angielskie docstringi naprawianych klas.
- Zadanie T+N to jedna sesja i dwa commity z tym samym numerem: najpierw testy bez zmian w kodzie biblioteki, potem naprawa.

#### F3.1 — zwalnianie grafu i `checkpoint` (T)

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.1 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: `Tensor.backward` (lunarlearn/core/tensor/tensor.py) i `checkpoint` (core/tensor/utils.py) → tests/core/tensor/test_graph_release.py
i tests/core/tensor/test_utils.py. Wyrocznia: PyTorch (`backward`, `torch.utils.checkpoint` z `use_reentrant=False`).
Przeczytaj w docs/STATUS.md „Punkt kontrolny F2.9”, D-054, D-070, K-106, K-195, K-253 i K-354.

1. K-354, zwalnianie grafu (D-070). Po `loss.backward()` wyniki pośrednie mają zniknąć od razu, przy wyłączonym `gc` (`gc.disable()`
   w teście, przywrócone w `finally`), nawet gdy `loss` nadal istnieje. Sprawdź `weakref` na tensorach pośrednich w łańcuchu,
   w rozgałęzieniu, w sieci `Dense` i w modelu z `CheckpointBlock`. Liście, `Parameter`, wynik `loss` i ich `grad` zostają.
2. Drugi `backward` na zwolnionym grafie → `RuntimeError` z podpowiedzią o `retain_graph=True`, także gdy dwie straty mają wspólną część
   grafu. Z `retain_graph=True` drugi przebieg działa i sumuje gradienty w liściach, jak w PyTorchu. `backward` na samym liściu działa
   dowolną liczbę razy.
3. Test z markerem `gpu`: 20 kroków małej sieci przy wyłączonym `gc`. `cupy.get_default_memory_pool().used_bytes()` po kroku 3
   i po kroku 20 jest takie samo.
4. K-106: segment z losowaniem (`Dropout`, `ops.dropout`, `xp.random` wprost) daje z `checkpoint` i bez niego te same gradienty przy tym
   samym seedzie, na CPU i GPU. Ponowne liczenie nie zmienia stanu generatora widocznego po `backward`, jak `preserve_rng_state=True`.
5. K-253: forward w `autocast` i `backward` poza nim oraz odwrotnie. Gradienty są takie jak bez `checkpoint`, a segment liczony ponownie ma
   ten sam typ obliczeń co w przód. Osobno `autocast(enabled=False)` zagnieżdżony w segmencie. Dodaj wariant z markerem `gpu`.
6. Pięć istniejących przypadków `test_checkpoint_joins_gradient_contributions_before_hooks` woła `backward` dwa razy na jednym grafie.
   Dodaj w nich `retain_graph=True` przy pierwszym wywołaniu i xfail K-354. To jedyna dozwolona zmiana istniejących testów.

Kontrola czułości, na kopii z próbną poprawką (opis w K-354): zwalnianie tylko `_prev`; zwalnianie tylko `_backward`; ignorowane `retain_graph`;
brak błędu przy drugim przebiegu; odtworzenie RNG bez przywrócenia stanu po segmencie; odtworzenie samej flagi `enabled`, bez typu obliczeń.
```

#### F3.1N — naprawa zwalniania grafu i `checkpoint`

**Agent · effort:** Claude Code · xhigh

```text
Zadanie F3.1N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-106, K-253 i K-354 oraz wszystkie xfaile dodane w F3.1. Kontrakt: D-070 i prompt F3.1.
Zakres zmian: lunarlearn/core/tensor/tensor.py i core/tensor/utils.py. Wywołania `backward` w innych modułach tylko wtedy, gdy ten sam graf
jest tam naprawdę przechodzony dwa razy (sprawdź nn/gans, lr_finder, ml i train).
- K-354: domknięcie `_backward` trzyma `out`, a `out._backward` trzyma domknięcie, więc każdy wynik tworzy cykl i czeka na `gc`.
  `backward(grad=None, retain_graph=False)` po przejściu zeruje `_prev` i `_backward` każdego tensora, który nie jest liściem. Próba F2.9
  robiła to po `_backpropagate(grad)` na tensorach z `_topological_order(grad_only=False)` i padło tylko pięć przypadków poprawionych
  w F3.1. Zwolniony tensor musi pamiętać, że miał graf, żeby drugi przebieg zgłosił błąd, a nie po cichu nic nie zrobił.
- K-106: zapamiętaj stan generatorów przed segmentem (pomocniki stanu są w core/backend), odtwórz go na czas ponownego liczenia
  i przywróć w `finally`. Dodaj argument `preserve_rng_state=True`.
- K-253: zapamiętaj `enabled` i `compute_dtype` ze stanu `autocast` i użyj ich przy ponownym liczeniu, także gdy `backward` jest poza nim.
Nie dodawaj `gc.collect()` ani słabych referencji do wyników, które użytkownik może jeszcze potrzebować.
W opisie commita wyjaśnij cykl referencji i podaj zmierzone zużycie pamięci GPU przed i po (mała sieć, kilka kroków, wyłączony `gc`).
```

##### F3.1N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Codex · xhigh

```text
Przegląd krzyżowy zadań F3.1 (testy) i F3.1N (naprawa) na gałęzi rework: zwalnianie grafu po `backward`, `checkpoint` z RNG i autocast. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.1:"` i `git log --oneline --grep="^F3.1N:"`.

Oprócz punktów szablonu sprawdź:
1. Zbuduj losowe grafy (rozgałęzienia, wspólne podgrafy, hooki, `detach`, `no_grad`, `stop_gradient`) i porównaj gradienty z PyTorchem,
   z `retain_graph` i bez. Czy wszystkie tensory pośrednie znikają przy wyłączonym `gc`? Czy wyjątek w hooku zostawia spójny stan?
2. Zagnieżdżony `checkpoint` z dropoutem, dwa segmenty obok siebie i segment, który sam przełącza `autocast`. Czy stan generatora
   po `backward` jest taki sam jak bez `checkpoint`? Sprawdź CPU i GPU.
3. Czy GAN, LRFinder, akumulacja gradientów w `Trainer` i modele z `ml` nadal działają, skoro graf znika po pierwszym `backward`?
4. Uruchom examples/01_mlp_mnist.py na GPU i porównaj czas epoki z wynikiem F2.9 w STATUS.md.
```

#### F3.2 — przypadki brzegowe rdzenia (T)

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.2 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: core/tensor/tensor.py, parameter.py i ops.py oraz `checkpoint` z utils.py → istniejące pliki w tests/core/tensor/. Wyrocznia: PyTorch.
Przeczytaj w docs/STATUS.md D-060, K-099, K-109, K-220, K-221, K-313, K-350, K-420, K-422 i K-424.

1. K-109 (D-060): czytelny błąd zamiast gradientu liczb zespolonych. `Tensor(..., dtype="complex64", requires_grad=True)`, `requires_grad_()`
   i przypisanie `requires_grad = True` na tensorze zespolonym → `ValueError`. `backward` przez wynik zespolony → `RuntimeError`, także gdy
   zespolony jest tylko wynik pośredni: `ops.abs(x * 1j).sum().backward()` dla x > 0 daje dziś −1 zamiast 1. `Parameter` z danych
   zespolonych → `ValueError` (dziś po cichu rzutuje je na typ rzeczywisty). Obliczenia w przód bez gradientu działają jak dotąd:
   `exp`, `log`, `sqrt`, `tanh`, `multiply`, `abs`.
2. K-220: `Tensor(np.int64(300), dtype="uint8")`, `Tensor([300], dtype="uint8")`, −1 dla uint8 i lista zagnieżdżona → błąd jak w PyTorchu.
   Tablica NumPy z jawnym `dtype` zachowuje się jak `astype`, bez błędu.
3. K-221, marker `gpu`: `ops.slice` z tablicą hosta i indeksem na GPU działa i daje wynik na GPU, jak `gather`.
4. K-099: `visualize` w trybie tekstowym przy wyjściu w kodowaniu cp1250 i cp1252 nie zgłasza błędu, a w UTF-8 daje czytelne drzewo.
5. K-313: `x ** 3` i `x ** 2` dla ujemnych podstaw oraz `gelu` z ujemnym wejściem w `np.errstate(invalid="raise", divide="raise")`,
   z gradientem jak w PyTorchu. Gradient po wykładniku nadal działa, gdy wykładnik jest tensorem wymagającym gradientu.
6. K-350: `relu`, `max` i `min` z nieskończonym gradientem wyniku dają 0 w pozycjach nieaktywnych. Dla redukcji wyrocznią jest
   `torch.max(x, dim)` i `torch.min(x, dim)` bez remisów, bo `torch.amax` i `torch.amin` też dają tam NaN. Przypadki: float32 i float16,
   osie, `keepdims`. Remisy przy skończonym gradiencie zachowują obecny kontrakt.
7. K-420: `checkpoint` z forwardem wewnątrz `precision_scope("float64")`, `mixed_precision()` razem z `autocast()` albo `gpu_scope()` (marker `gpu`)
   i `backward` poza zakresem oraz odwrotnie. Segment tworzy w środku tablicę przez `backend.xp` i tensor z domyślnym typem. Typy, urządzenie
   i gradienty przy ponownym liczeniu są takie jak w przód. Po `backward`, także po wyjątku w segmencie, ustawienia backendu są takie jak przed nim.
8. K-422, marker `gpu`: segment pierwszy raz używa GPU dopiero w środku, gdy ziarno ustawione na CPU jeszcze czeka. Przypadki: tensor GPU z domknięcia
   (przykład z wpisu), transfer na GPU w segmencie i segment, który sam wchodzi w `gpu_scope`. Gradient jest pochodną wyniku z forwardu, a kolejne
   losowania GPU są takie jak w tym samym programie bez `checkpoint`. Segment, który używa tylko CPU, nie uruchamia CUDA i nie zużywa ziarna
   (test bez markera, z podstawionym dostępem do generatora CuPy).
9. K-424: segment, który sam woła `set_seed`, a między forwardem i `backward` użytkownik ustawia inne ziarno. Po `backward`, także po wyjątku
   w rekalkulacji, `backend.SEED` i dalsze losowania NumPy są takie jak bez `checkpoint`. Z markerem `gpu` to samo dla CuPy: ziarno ustawione na CPU
   i użyte dopiero po `backward` oraz ziarno zastosowane już na GPU.

Kontrola czułości: błąd tylko w konstruktorze, bez wyników pośrednich; zakres sprawdzany tylko dla skalarów; stary wzór z `log(x)`;
maska mnożona przez gradient osobno w `relu`, `max` i `min`; znak `↳` wypisywany zawsze; w `checkpoint` odtworzone samo urządzenie bez typów,
odtworzone typy bez `MIXED_PRECISION` i brak przywrócenia ustawień po rekalkulacji; zapis losowań włączany tylko dla jawnych argumentów; ziarno
stosowane na GPU na początku każdego segmentu; przywrócone `SEED` bez `_CUPY_SEED_PENDING` i odwrotnie; ziarno nieprzywracane po wyjątku.
```

#### F3.2N — naprawa przypadków brzegowych rdzenia

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.2N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-099, K-109, K-220, K-221, K-313, K-350, K-420, K-422, K-424 i K-427 oraz wszystkie xfaile dodane w F3.2. Kontrakt: D-060 i prompt F3.2.
Zakres zmian: lunarlearn/core/tensor/tensor.py, parameter.py, ops.py, `checkpoint` i `_operand_dtype` w utils.py oraz obsługa ziarna w core/backend/backend.py
(`set_seed`, `_apply_pending_seed`).
- K-109: sprawdzaj typ w jednym miejscu dla ustawiania `requires_grad` i w jednym miejscu dla `backward`, a nie w każdej operacji. Wynik
  operacji na rzeczywistym tensorze z gradientem może być zespolony. Błąd pojawia się dopiero przy `backward`.
- K-427: w `_operand_dtype` liczba zespolona przy rzeczywistym tensorze dostaje typ zespolony o jego precyzji: float16 i float32 → complex64,
  float64 → complex128, typy całkowite i bool → według `backend.DTYPE`. Tak robi PyTorch, poza float16, dla którego NumPy nie ma complex32.
  Jawne `dtype` nadal zgłasza `TypeError` dla 1+2j jako float64 (K-213). Uzupełnij docstring. `x * 1j` z gradientem kończy się potem błędem K-109.
- K-220: użyj tej samej kontroli zakresu co dla skalarów Pythona (K-213, docs/archive/F0-F1.md).
- K-221: urządzenie ustal z tensora i indeksów, jak `gather`.
- K-099: użyj znaków ASCII, gdy kodowanie wyjścia nie zna `↳`.
- K-313: stały wykładnik nie potrzebuje pochodnej po wykładniku, więc nie licz `log(x)`.
- K-350: `xp.where(maska, grad, 0)` zamiast mnożenia przez maskę, z zachowaniem typu. Podział gradientu przy remisach zostaje bez zmian.
- K-420: zapamiętaj w forwardzie te same ustawienia co `_BackendScope` (core/backend/context.py) i użyj ich przy ponownym liczeniu, obok
  `_replay_rng` i `_replay_autocast`. Przywróć je w `finally`. Przełączenie nie może zużyć ani zgubić ziarna oczekującego na GPU (`_CUPY_SEED_PENDING`).
- K-422: zacznij zapis losowań przy pierwszym użyciu GPU w segmencie, a nie na podstawie argumentów. Przejścia na GPU przechodzą przez
  `_apply_pending_seed`. Segment liczony tylko na CPU nadal nie uruchamia CUDA. Popraw opis zapisu losowań w docstringu `checkpoint`.
- K-424: na czas rekalkulacji zachowaj `SEED` i `_CUPY_SEED_PENDING`, a potem przywróć je w `finally`. Gdy oczekujące ziarno trafiło w tym czasie
  do globalnego generatora GPU, nie oznaczaj go ponownie jako oczekującego.
K-423 i K-425 naprawia F3.2aN. Tu ich nie ruszaj.
W opisie commita wyjaśnij, dlaczego inf · 0 = NaN odrzucało poprawne kroki AMP i dlaczego gradient zespolony bez sprzężenia jest błędny.
```

##### F3.2N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.2 (testy) i F3.2N (naprawa) na gałęzi rework: przypadki brzegowe rdzenia i zakaz autogradu zespolonego. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.2:"` i `git log --oneline --grep="^F3.2N:"`.

Oprócz punktów szablonu sprawdź:
1. Czy istnieje droga do gradientu zespolonego, której błąd nie obejmuje: `astype`, `to`, `concatenate` z tensorem zespolonym,
   `Parameter.data = ...`, `load_state_dict`?
2. Porównaj z PyTorchem `relu`, `max` i `min` dla losowych gradientów z inf w float16 i float32, na CPU i GPU. Powtórz próbę z K-350.
3. Czy `power` z całkowitym, ułamkowym i tensorowym wykładnikiem daje gradienty jak PyTorch, także dla podstawy 0?
4. Czy kontrola zakresu typów całkowitych nie spowalnia wyraźnie tworzenia dużych tensorów z list?
5. `checkpoint` zagnieżdżony i segment, który sam wchodzi w `gpu_scope` lub `precision_scope`: czy ustawienia po `backward` i po wyjątku są takie jak przed nim?
6. K-422 i K-424: losowe programy z `set_seed`, `use_cpu`, `use_gpu` i dropoutem w segmencie, przed nim i przed `backward`. Czy gradienty i wszystkie dalsze
   losowania są takie jak bez `checkpoint`, także gdy GPU pierwszy raz używa dopiero segment zagnieżdżony? Czy segment CPU nadal nie uruchamia CUDA?
7. K-427: porównaj z PyTorchem typy i wartości `x * 1j`, `1j * x`, `x + 1j`, `x / 1j` i `x ** 1j` dla x typu float32, float64, int64, bool i complex64,
   na CPU i GPU. Dla float16 oczekiwany jest complex64. Czy typy wyników dla zwykłych liczb, np. `0.5 * x` i `1 - maska`, się nie zmieniły,
   a jawne rzutowanie liczby zespolonej na float nadal zgłasza `TypeError`?
```

#### F3.2a — granice grafu i sprzątanie w `checkpoint` (T)

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.2a (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: `checkpoint` z core/tensor/utils.py i `_record_checkpoint_inputs` z core/tensor/tensor.py → tests/core/tensor/test_utils.py
i tests/core/tensor/test_graph_release.py. Punkty 5–7: `_backpropagate` i konstruktor z tensor.py, `max` i `min` z ops.py
→ tests/core/tensor/test_tensor.py i test_tensor_operators.py. Wyrocznia: PyTorch (`torch.utils.checkpoint` z `use_reentrant=False`).
Przeczytaj w docs/STATUS.md „Przegląd F3.1N-C” i „Przegląd F3.2N-C”, D-054, D-060, D-070, K-195, K-213, K-350, K-354, K-423, K-425 i K-428–K-431.

1. K-423, przykład z wpisu: `u = x * x`, x = 3, y = 4, segment liczy `c = 2 * u` w `no_grad()` i zwraca `c * y` poza nim. Po `backward` y ma
   gradient 18, x nie ma żadnego, a osobne `u.sum().backward()` nadal działa i daje 6. Na CPU i GPU.
2. K-423, pozostałe warianty, każdy z gradientami wszystkich wejść jak w PyTorchu:
   - u użyte w segmencie dwa razy, raz w `no_grad()` i raz poza nim (gradient tylko z drugiej drogi);
   - `Parameter` czytany tylko w `no_grad()`;
   - `enabled_grad()` wewnątrz `no_grad()`;
   - `no_grad()` w segmencie zagnieżdżonym w drugim `checkpoint`;
   - cały segment w `no_grad()`: wynik nie wymaga gradientu.
   Wejścia odcięte nie należą do `_prev` wyniku, jak w `test_checkpoint_respects_cut_gradient_paths`.
3. K-425: przy wyłączonym `gc` (fixture `without_gc`) słabe referencje do wyników pośrednich rekalkulacji wygasają po wyjątku. Przypadki:
   hook aktywacji rzucający tylko przy włączonym autogradzie, wyjątek w samym segmencie po kilku operacjach, zmiana kształtu z (1,) na ()
   i inny zbiór wejść przy rekalkulacji. Każdy także w segmencie zagnieżdżonym, na CPU i GPU. Wyjątek dociera do użytkownika bez zmian.
   Ślad wyjątku trzyma ramki segmentu, więc przed sprawdzeniem referencji usuń go razem z `excinfo`.
4. Po takim wyjątku: tryb gradientów, `autocast` i generatory są takie jak przed `backward`. Graf, którego ten przebieg nie obejmuje, np. druga strata
   z tego samego x, nadal działa. Z `retain_graph=True` następny przebieg, już bez wyjątku, daje gradient jak w PyTorchu.
5. K-428: hook gradientu zwracający tablicę zespoloną → `RuntimeError`, jak w PyTorchu. Przypadki: hook na liściu, na wyniku pośrednim, na `Parameter`
   i na tensorze wewnątrz segmentu `checkpoint`, na CPU i GPU. x nie dostaje gradientu. Hooki zwracające `None` lub tablicę rzeczywistą działają jak dotąd.
6. K-429: `max` i `min` dla wycinka z jednym NaN dają gradient jak `torch.max/min(x, dim)`, czyli całość w pozycji NaN. Przypadki: float32 i float16,
   `axis` z `keepdims` i bez, `axis=None`, wycinki z NaN i bez NaN w jednym tensorze, także nieskończony gradient wyniku. Na CPU i GPU.
   Kilka NaN w wycinku dzieli gradient po równo, jak remisy (PyTorch wybiera pierwszy, więc tu nie jest wyrocznią).
7. K-430: lista, krotka i lista zagnieżdżona z liczbą zespoloną Pythona → `TypeError` dla `dtype` float32, float64 i int64, jak skalar (K-213)
   i PyTorch. Tak samo bez `dtype`, bo domyślny typ LunarLearn jest rzeczywisty (PyTorch tworzy wtedy tensor zespolony,
   więc tu nie jest wyrocznią). Z `dtype="complex64"` działa. Jawne rzutowanie tablicy NumPy nadal
   tylko ostrzega, a `x * [1j, 2]` nadal daje wynik zespolony (K-427).
K-431 dotyczy samego docstringu, więc nie ma tu testu.

Kontrola czułości, na kopii z próbną poprawką (opisy w K-423 i K-425): zależności odcięte tylko w pierwszym przebiegu; odcięte tylko przy rekalkulacji;
każde wejście użyte w `no_grad()` pominięte, także gdy jest używane poza nim; sprzątanie bez wyjątku z `fn`; sprzątanie bez walidacji wyniku;
sprzątanie, które przechodzi przez wejścia segmentu i zwalnia graf zewnętrzny; typ wyniku hooka sprawdzany tylko na liściach albo tylko poza segmentem;
NaN rozpoznany tylko w `max` albo tylko w `min`; pełny gradient dla każdego z kilku NaN; listy zespolone odrzucane tylko dla typów całkowitych
albo tylko dla list niezagnieżdżonych.
```

#### F3.2aN — naprawa granic grafu i sprzątania w `checkpoint`

**Agent · effort:** Claude Code · xhigh

```text
Zadanie F3.2aN (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-423, K-425, K-428, K-429, K-430 i K-431 oraz wszystkie xfaile dodane w F3.2a. Kontrakt: D-060, D-070 i prompt F3.2a.
Zakres zmian: lunarlearn/core/tensor/utils.py, core/tensor/tensor.py i `_extreme_reduction` w core/tensor/ops.py,
a `no_grad` i `enabled_grad` w core/backend/backend.py tylko wtedy, gdy bez tego nie da się odróżnić obu źródeł wyłączenia gradientów.
- K-423: w pierwszym przebiegu gradienty wyłącza sam `checkpoint`, więc `_record_checkpoint_inputs` zapisuje zależności mimo wyłączonego autogradu.
  Nie odróżnia tego od `no_grad()` użytkownika. Wynik utworzony w `no_grad()` użytkownika ma nie mieć wejść zewnętrznych w obu przebiegach.
  Oba przebiegi muszą dawać ten sam zbiór wejść, inaczej `checkpoint` zgłosi własny błąd o różnych wejściach.
- K-425: obejmij sprzątaniem wywołanie `fn` i sprawdzanie wyniku, nie tylko `_backpropagate`. Gdy `fn` zgłosi wyjątek, `re_out` nie istnieje,
  więc węzły segmentu trzeba śledzić wcześniej. Śledzenie nie może przedłużać życia wyników pośrednich w pierwszym przebiegu (K-195).
  Nie zwalniaj wejść segmentu ani grafów spoza niego.
- K-428: sprawdź wynik każdego hooka w pętli hooków w `_backpropagate`, zanim trafi do `grad` liścia albo do `_parent_grads`.
- K-429: pozycja NaN jest ekstremum, gdy wynik wycinka jest NaN: `(a == e) | (isnan(a) & isnan(e))`. Próba w F3.2N-C dała wynik jak `torch.max`
  i przeszła `tests/core` na CPU. Podział gradientu przy remisach i `where` z K-350 zostają bez zmian. Dane całkowite i bool działają jak dotąd.
- K-430: odrzuć listy i krotki z liczbami zespolonymi przy typie rzeczywistym w konstruktorze, obok kontroli zakresu z K-220. Uzupełnij `Raises`.
- K-431: opisz w docstringu `checkpoint`, że wynik zespolony wewnątrz segmentu wykrywa dopiero rekalkulacja, więc inne liście mogą już mieć
  gradient z przerwanego przebiegu. Nie dodawaj śledzenia typów w forwardzie.
Nie dodawaj `gc.collect()`.
K-423 i K-425 oraz K-428–K-431 to dwa tematy, więc zrób dwa commity.
W opisie commita wyjaśnij, dlaczego fałszywa zależność zwalniała cudzy graf, choć gradienty w tym przebiegu były poprawne, a w drugim, dlaczego
NaN == NaN = fałsz zerowało gradient.
```

##### F3.2aN-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Codex · xhigh

```text
Przegląd krzyżowy zadań F3.2a (testy) i F3.2aN (naprawa) na gałęzi rework: `no_grad()` w segmencie `checkpoint` i sprzątanie po wyjątku. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.2a:"` i `git log --oneline --grep="^F3.2aN:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe segmenty z `no_grad`, `enabled_grad`, `detach`, zagnieżdżonym `checkpoint` i wejściami z domknięcia. Czy gradienty i graf poza segmentem
   po `backward` są jak w PyTorchu, na CPU i GPU?
2. Wyjątek w losowym miejscu rekalkulacji przy wyłączonym `gc`. Czy znikają wszystkie wyniki pośrednie, a stan backendu, `autocast`, ziarno
   i generatory są takie jak przed przebiegiem (także po zmianach z F3.2N)?
3. Czy pierwszy przebieg nadal zwalnia wyniki pośrednie na bieżąco (K-195) i czy czas kroku MLP z `CheckpointBlock` się nie zmienił?
4. K-428–K-430: losowe tensory z NaN, ±∞ i remisami w `max` i `min` względem PyTorcha (float16, float32, CPU i GPU). Czy próba z K-350 nadal daje
   te same decyzje AMP? Czy hook zespolony jest odrzucany także w `checkpoint` i na `Parameter`? Czy czas tworzenia tensorów z dużych list się nie zmienił?
5. Z-072: dopisz testy dla siedmiu uszkodzeń, które dotychczasowe testy przepuszczają. Programy poniżej przechodzą na obecnym kodzie i padają
   na swoim uszkodzeniu (sprawdzone na CPU). Wejście segmentu to v = x * x, x = 3, y = 4 z domknięcia. Wyrocznia: PyTorch. Gdzie ma to sens, także na GPU.
   - `_record_checkpoint_inputs` pomija rodziców, którzy mają graf z `enabled_grad()`. W `enabled_grad()` `h = v * 2`, poza nim wynik `h * y`:
     gradienty x i y to 48 i 18. Drugi program: `h = v * 2`, w `enabled_grad()` `r = h * y`, wynik `r * 3`: 144 i 54.
   - `_record_checkpoint_inputs` nie zapisuje wejść w `enabled_grad()` albo `checkpoint` zagnieżdżony w `enabled_grad()` nie jest w pierwszym przebiegu
     liczony wprost. Oba wykrywa: `h = v * 2`, w `enabled_grad()` `r = checkpoint(lambda t: t * t, h)`, wynik `r * y`: 1728 i 324.
   - `_CheckpointScope` pierwszego przebiegu nie dopisuje tensorów do rekalkulacji wokół niego. Segment zagnieżdżony w drugim `checkpoint` liczy
     w `enabled_grad()` `h = v * 2` i `r = h * v`. Przy wyłączonym `gc` słabe referencje do h i r z `backward` wygasają po `backward`.
     Pomiń referencje z pierwszego przebiegu zewnętrznego segmentu, bo ten graf czeka na `gc` (K-421).
   - Rekalkulacja trzyma mocne referencje. Segment liczy w `no_grad()` `t = v * 2`, a potem `t = t * 3`. Słaba referencja do pierwszego t
     wygasa jeszcze przed końcem segmentu, także przy rekalkulacji.
   - Sprawdzany jest tylko wynik ostatniego hooka gradientu. Pierwszy hook zwraca `g * 1j`, drugi `abs(g)`: `RuntimeError`.
   - Lista zespolona jest odrzucana także dla bool. `Tensor([1j, 0], dtype="bool")` daje `[True, False]`.
```

#### F3.3 — konwolucje `Conv1D`–`Conv3D` (T)

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.3 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/layers/conv_nd.py → tests/nn/layers/test_conv.py. Wyrocznia: `torch.nn.functional.conv1d/2d/3d` z tymi samymi wagami,
a dla `padding="same"` jawny `F.pad` i konwolucja bez paddingu.
Przeczytaj w docs/STATUS.md D-061, D-071, K-060, K-162, K-169, K-203, K-265, K-299, K-355, K-356 i K-359.
Dziś żadna konwolucja nie powstaje z domyślnymi argumentami. Kolejność zasłaniania: K-060 → K-203 → K-299 → K-162. Po tymczasowej poprawce
tych czterech wartości i gradienty w sondzie F2.9 zgadzały się z PyTorchem w 1D, 2D i 3D.

1. Tabela przypadków dla 1D, 2D i 3D: `strides`, `padding` (0, liczba, krotka), `dilation`, `groups` (także depthwise), jądro i wejście
   niekwadratowe, jądro 1, `bias=False`. Forward i gradienty wejścia, wag i biasu.
2. K-356 (D-071), `padding="same"`: rozmiar ⌈n/stride⌉ dla stride 1, 2 i 3, jąder parzystych i nieparzystych oraz `dilation=2`.
   Łączny padding `dilation·(k−1)`, po lewej `total // 2`, po prawej reszta. Dla stride 1 to samo daje `torch` z `padding="same"`.
3. K-355: ta sama warstwa dla 16×16, potem 20×24 i z powrotem. Wynik jak w PyTorchu, a `output_shape` odpowiada ostatniemu wejściu.
4. K-359: `activation=None`, obiekt wywoływalny i nazwa dają ten sam wynik co osobna aktywacja po konwolucji. Błędna nazwa → `ValueError`.
5. K-060 i K-265: `w_init` równe `auto`, `he` i `xavier` dla `groups` 1 i 4. Odchylenie wag zgodne ze wzorem dla fan_in = (C_in/groups)·∏k,
   z wagą na tyle dużą, żeby tolerancja 10% była pewna.
6. K-169: `kernel_size`, `strides`, `padding` i `dilation` jako `np.int64` i krotki. Niepoprawne wartości → `ValueError` z podaną wartością.
7. K-203: `filters`, `kernel_size`, `strides`, `padding`, `activation` i `w_init` po utworzeniu warstwy mają podane wartości.
8. Marker `slow`: `Conv2D` → ReLU → `Flatten` → `Dense` przeucza jedną partię. Marker `gpu`: ta sama sieć w `autocast`, parametry w float32.

Kontrola czułości: odwrócone osie jądra, rozmiar bez dylatacji, padding po złej stronie dla jądra parzystego, ⌊n/stride⌋ zamiast ⌈n/stride⌉,
zamienione grupy, fan_in bez dzielenia przez `groups`, gradient biasu bez sumy po przestrzeni, rozmiar zapamiętany z pierwszego wejścia.
```

#### F3.3N — naprawa konwolucji `Conv1D`–`Conv3D`

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.3N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-299 i K-359 w całości, a K-060, K-162, K-169, K-203, K-265, K-355 i K-356 w części dotyczącej conv_nd.py, oraz wszystkie xfaile
dodane w F3.3. Kontrakt: D-061, D-071 i prompt F3.3.
Zakres zmian: lunarlearn/nn/layers/conv_nd.py i wspólny pomocnik w core/tensor/utils.py. Konwolucje transponowane (F3.7) i pooling (F3.4) zostaw,
ale pomocnik napisz tak, żeby mogły go użyć.
- K-060: sprawdzaj `w_init` przez `get_initialization`, jak `Dense`.
- K-203: `super().__init__()` przed ustawieniem atrybutów.
- K-299: `ops.transpose(Z, perm)` zamiast metody z krotką.
- K-162: wyniki grup połącz `ops.concatenate`. Zapis do bufora `xp.zeros` gubi graf.
- K-355 i K-356: rozmiar wyjścia i padding licz w forwardzie z bieżącego wejścia, osobno dla każdej osi.
- K-265: do inicjalizacji przekaż kształt wag jednej grupy, `(out, in, *k)`.
- K-169: użyj `_to_tuple` z core/tensor/utils.py i usuń lokalną kopię.
- K-359: aktywację rozwiąż tak jak `Dense`.
W opisie commita wyprowadź rozmiar ⌈n/s⌉ z paddingu d·(k−1) i wyjaśnij, dlaczego fan_in dzieli się przez `groups`.
W K naprawionych częściowo zapisz, co zostaje na F3.4, F3.7, F3.9 i F3.15.
```

##### F3.3N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadań F3.3 (testy) i F3.3N (naprawa) na gałęzi rework: warstwy `Conv1D`–`Conv3D`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.3:"` i `git log --oneline --grep="^F3.3N:"`.

Oprócz punktów szablonu sprawdź:
1. Porównaj z PyTorchem 200 losowych konfiguracji (wymiar, stride, padding, dylatacja, grupy, parzystość jądra, rozmiary niekwadratowe),
   forward i gradienty, na CPU w float64 i na GPU w float32.
2. Czy ta sama warstwa użyta dla dwóch rozmiarów w jednym grafie daje poprawne gradienty obu wywołań?
3. Czy wagi `auto` dają podobną wariancję wyjścia kolejnych warstw w głębokiej sieci dla `groups` 1 i 8?
4. Czy zmiany w core/tensor/utils.py nie zmieniły operacji kolumnowych, a konwolucje transponowane i pooling pozostały bez zmian?
```

#### F3.4 — pooling (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.4 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6.
Zakres testów: tests/nn/layers/test_pooling.py. Zakres naprawy: lunarlearn/nn/layers/maxpool2d.py, averagepool2d.py i global_averagepool2d.py.
Przeczytaj w docs/STATUS.md D-071, K-291 i K-355–K-358. Zapis F1.11 „AveragePool2D działa” dotyczył tylko kształtu wyniku.
Wyrocznia: `F.max_pool2d`, `F.avg_pool2d` (`count_include_pad=True`), `F.adaptive_avg_pool2d(x, 1)`.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. K-291 zasłania pozostałe błędy `MaxPool2D`.
1. K-291 i K-357: obie warstwy dla wejścia (2, 3, 6, 8), okno 2 i 3, stride 1, 2 i 3. Każda próbka i każdy kanał mają inne wartości, bo zły
   `reshape` miesza kanały i dla stałych danych daje poprawny wynik. Forward i gradient wejścia, dla maksimum bez remisów.
2. K-358: `MaxPool2D` z paddingiem dla samych ujemnych wartości. Dopełnienie zerami zwraca dziś 0 na brzegu zamiast maksimum okna.
   `AveragePool2D` wlicza dopełnione zera do średniej.
3. K-356 (D-071): `padding="same"` daje ⌈n/stride⌉ dla H ≠ W, okna parzystego i stride 1–3. Wyrocznia: jawny `F.pad` (−inf dla maksimum).
4. K-355: kolejne wejścia o różnych rozmiarach. `padding` większy niż połowa okna → `ValueError`, jak w PyTorchu.
5. Marker `slow`: `Conv2D` → `MaxPool2D` → `Conv2D` → `GlobalAveragePool2D` → `Dense` przeucza jedną partię. Marker `gpu`: forward i gradienty.
Kontrola czułości: stary `reshape`, zamienione H i W, padding zerem w maksimum, średnia bez dopełnionych pól, zapamiętany rozmiar wyjścia.

COMMIT 2 — naprawa K-291, K-357 i K-358 oraz reszty K-355 i K-356 w poolingu. W testach usuń tylko markery xfail.
- Kolumny z `im2col` mają układ `(C·k·k, pozycje·N)`, więc potrzebny jest `reshape(C, k·k, -1)` i redukcja po osi 1, a potem powrót
  do `(N, C, H, W)`.
- `MaxPool2D` dopełnia −inf i zachowuje typ wejścia, także float16.
- Rozmiar i padding „same” licz w forwardzie wspólnym pomocnikiem z F3.3.
W opisie commita pokaż na małym przykładzie, jak stary `reshape` mieszał wartości z różnych kanałów.
```

##### F3.4-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.4 (testy i naprawa w dwóch commitach) na gałęzi rework: `MaxPool2D`, `AveragePool2D` i `GlobalAveragePool2D`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.4:"`.

Oprócz punktów szablonu sprawdź:
1. Porównaj z PyTorchem losowe okna, stride, padding i rozmiary H ≠ W, forward i gradient, na CPU i GPU. Osobno remisy w `MaxPool2D`:
   jak biblioteka dzieli gradient i czy docstring to mówi?
2. Czy float16 w `autocast` na GPU nie daje NaN w gradiencie przy dopełnieniu −inf?
3. Czy w sieci z dwoma poolingami wagi pierwszej konwolucji dostają gradient jak w PyTorchu?
```

#### F3.5 — BatchNorm 1D, 2D i 3D (T)

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.5 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/layers/batchnorm.py i batchnorm1d/2d/3d.py → tests/nn/layers/test_batchnorm.py.
Wyrocznia: `torch.nn.BatchNorm1d/2d/3d`. Biblioteka liczy `running = momentum·running + (1 − momentum)·batch`, więc w torch podaj `1 − momentum`.
Przeczytaj w docs/STATUS.md D-073, K-292, K-361 i K-362.

1. Trening: forward i gradienty wejścia, `W` i `b` dla (N, C), (N, C, L), (N, C, H, W) i (N, C, D, H, W), przy różnych wartościach w kanałach.
   K-292: dziś `BatchNorm1D` nie przyjmuje (N, C).
2. K-362 (D-073): po 5 krokach z różnymi partiami `running_mean` i `running_var` jak w PyTorchu. Wartości bieżące używają wariancji
   nieobciążonej (n/(n−1)), a forward obciążonej. Domyślne `epsilon=1e-5`.
3. Ewaluacja: wynik z wartości bieżących, gradienty przez `W`, `b` i wejście, wartości bieżące bez zmian. Przełączanie train → eval → train.
4. K-361: `output_shape` zawiera kanały, a `summary()` podaje poprawny kształt.
5. K-362: `zero_init=True` dostępne w `BatchNorm1D`–`BatchNorm3D` ustawia `W` na 0.
6. `running_mean` i `running_var` są w `state_dict`, nie są parametrami i nie dostają gradientu. Stan z treningu wczytany do nowej warstwy
   daje w ewaluacji ten sam wynik. Przeniesienie CPU ↔ GPU zachowuje wartości bieżące.
7. Marker `gpu` z `autocast`: wartości bieżące w float32, a wynik zgodny z wersją bez AMP w granicach tolerancji float16.
8. Marker `slow`: `Conv2D` → `BatchNorm2D` → ReLU → `Flatten` → `Dense` przeucza jedną partię.

Kontrola czułości: wariancja obciążona w wartościach bieżących, nieobciążona w forwardzie, odwrócone momentum, aktualizacja w ewaluacji,
brak gradientu przez średnią partii i osobno przez wariancję, redukcja po złych osiach.
```

#### F3.5N — naprawa BatchNorm

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.5N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-292, K-361 i K-362 oraz wszystkie xfaile dodane w F3.5. Kontrakt: D-073 i prompt F3.5.
Zakres zmian: lunarlearn/nn/layers/batchnorm.py i batchnorm1d/2d/3d.py.
- K-292: osie redukcji i kształt parametrów wyznacz z liczby wymiarów wejścia. `BatchNorm1D` przyjmuje (N, C) i (N, C, L).
- K-361: `output_shape = input_shape`.
- K-362: do `running_var` wpisuj wariancję razy n/(n−1), gdzie n to liczba wartości na kanał. Dla n = 1 w treningu zgłoś `ValueError`,
  jak PyTorch. Domyślny `epsilon` zmień na 1e-5, a `zero_init` przekaż z podklas.
Nowe wartości domyślne zmieniają wyniki, więc dopisz sha wdrożenia do D-073.
W opisie commita wyjaśnij, dlaczego forward używa wariancji obciążonej, a wartości bieżące nieobciążonej.
```

##### F3.5N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadań F3.5 (testy) i F3.5N (naprawa) na gałęzi rework: BatchNorm 1D, 2D i 3D. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.5:"` i `git log --oneline --grep="^F3.5N:"`.

Oprócz punktów szablonu sprawdź:
1. Trenuj tę samą małą sieć z BatchNorm w PyTorchu i LunarLearn przez 50 kroków z tych samych wag. Porównaj wagi, wartości bieżące i wynik
   w ewaluacji, na CPU i GPU.
2. Sprawdź małe N, stałe kanały (wariancja 0) i zamrożoną warstwę. Czy `frozen` wpływa na wartości bieżące tak, jak mówi docstring?
3. Czy dwa modele wczytane z jednego stanu nie dzielą tablic wartości bieżących?
4. Czy akumulacja gradientów w `Trainer` aktualizuje wartości bieżące raz na partię, jak w PyTorchu?
```

#### F3.6 — `examples/02_cnn_cifar10.py` (M2)

**Agent · effort:** Codex · high

```text
Zadanie F3.6 (typ S — przykład). Przeczytaj docs/STATUS.md (M2 w „Kamieniach milowych”, „Punkt kontrolny F2.9”), wstęp „Faza F3”
w docs/PLAN.md §6 i examples/01_mlp_mnist.py. Nie zmieniaj kodu w lunarlearn/ ani istniejących testów.

1. Napisz examples/02_cnn_cifar10.py w stylu pierwszego przykładu: `--device`, `--epochs`, `--batch-size`, `--amp`, stały seed, `Trainer`,
   angielski docstring. Model: 4–6 razy `Conv2D` + `BatchNorm2D` + ReLU, dwa lub trzy `MaxPool2D`, `GlobalAveragePool2D` i `Dense(10)`.
   Wejście znormalizuj średnią i odchyleniem kanałów zbioru treningowego.
2. Cel M2: ≥ 70% na pełnym zbiorze testowym, na GPU, w najwyżej 15 epok. Pomiar F2.9 na GTX 1060 6 GB: sieć z 5 konwolucjami po 32 filtry
   i partią 128 potrzebuje ok. 150–170 s na epokę i 3,3 GiB. Uruchom bez AMP i z AMP. Na CPU sprawdź tylko, że trening startuje.
3. Dodaj test w tests/examples/ z markerami `slow`, `network` i `gpu`: jedna epoka, accuracy ≥ 35%.
4. Zapisz w STATUS.md komendy, accuracy, czas epoki, szczyt pamięci i skalę AMP. Zaktualizuj M2 i poziomy modułów.
Wybierz urządzenie i typ przed budową modelu, jak w examples/01_mlp_mnist.py. BatchNorm2D utworzony na CPU pada po `use_gpu()` (K-438, naprawa w F3.8N).
Jeśli po trzech próbach wynik jest poniżej 70% albo przykład wymaga obejścia błędu biblioteki, zapisz K, nie omijaj błędu w skrypcie i zgłoś.
Commit: "F3.6: Train a CIFAR-10 CNN with Trainer".
```

#### F3.7 — konwolucje transponowane (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.7 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/layers/conv_transpose_nd.py i depthwise_separable_conv2d_transpose.py → tests/nn/layers/test_conv_transpose.py.
Dla K-433 także nowe testy w tests/nn/layers/test_conv.py i tests/core/test_ops_c.py, dla K-435 w tests/nn/layers/test_pooling.py.
Wyrocznia: `torch.nn.functional.conv_transpose1d/2d/3d`. Przestawienie wag między układem warstwy i PyTorcha opisz w teście.
Przeczytaj w docs/STATUS.md D-061, D-071, D-079, K-013, K-060, K-161, K-162, K-169, K-203, K-265, K-355, K-360, K-418, K-432, K-433 i K-435. Wzorem są testy F3.3.

1. Tabela dla 1D, 2D i 3D: `strides`, `padding`, `dilation`, `groups`, jądro i wejście niekwadratowe, `bias=False`. Forward i gradienty
   wejścia, wag i biasu. K-360: dziś `Conv2DTranspose(..., bias=False)` ustawia `dilation`, a podklasy nie mają argumentu `dilation`.
2. K-161: rozmiar wyjścia `(n − 1)·s − 2p + d·(k − 1) + 1`.
3. K-418 (D-079): `padding="same"` daje n·stride dla stride 1, 2 i 3, jąder parzystych i nieparzystych, `dilation=2` i jądra mniejszego niż stride.
   Wyrocznia: `conv_transpose` z `padding=0` i potrzebnym `output_padding`, a potem wycinek o długości n·s od pozycji d·(k − 1) // 2. Dziś jądro 3
   i stride 2 dają 4 → 7 zamiast 8.
4. Skala wag dla `auto`, `he` i `groups` (K-265), `np.int64` i krotki (K-169), zachowane atrybuty (K-203), różne rozmiary wejścia (K-355).
   Walidacja (K-432), jak w testach F3.3 dla `Conv2D`: zerowe, ujemne i ułamkowe `kernel_size`, `strides` i `dilation` oraz ujemny `padding`
   dają `ValueError` z podaną wartością. Dziś `Conv2DTranspose` przyjmuje m.in. `strides=0` i `kernel_size=(2, 1.5)`. Przypadki `dilation`
   w podklasach odsłania dopiero K-360, więc oznacz je xfailem K-360.
   K-433: `filters=True` i `groups=True` dają `ValueError` w transponowanych i w `Conv1D`–`Conv3D` (nowy test w test_conv.py, istniejących
   nie zmieniaj). `groups=True` w czterech operacjach kolumnowych z `test_patch_groups` daje `ValueError` (nowy test obok niego).
   K-435: w `MaxPool2D` i `AveragePool2D` `True` jako `pool_size`, `strides` i `padding` daje `ValueError` z nazwą argumentu i wartością,
   a `np.int64` przechodzi i daje ten sam wynik co `int` (nowe testy w test_pooling.py, istniejących nie zmieniaj).
5. `DepthwiseSeparableConv2DTranspose`: forward i gradienty jak dwa kolejne wywołania `conv_transpose2d`, grupowe i z jądrem 1×1.
6. Sprzężenie, niezależnie od PyTorcha: ⟨conv(x), y⟩ = ⟨x, conv_transpose(y)⟩ dla tych samych wag i bez biasu,
   także gdy obie warstwy mają `padding="same"`, a rozmiar x dzieli się przez stride.
Kontrola czułości: rozmiar bez dylatacji, `bias` podany jako `dilation`, zamienione osie in i out, padding odjęty raz zamiast dwa razy,
zamienione grupy, wycinek „same” przesunięty o jedną pozycję, brak odrzucenia `strides=0` i ułamkowego jądra,
`bool` przyjęty w `filters` i osobno w `_normalize_groups`, `bool` przyjęty jako okno poolingu, `np.int64` odrzucony w poolingu.
```

#### F3.7N — naprawa konwolucji transponowanych

**Agent · effort:** Codex · high

```text
Zadanie F3.7N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-161, K-360, K-418, K-432, K-433, K-435, K-436 i K-443 oraz części K-013, K-060, K-162, K-169, K-203, K-265 i K-355 dotyczące plików z zakresu, a także wszystkie xfaile
dodane w F3.7. Zakres zmian: lunarlearn/nn/layers/conv_transpose_nd.py i depthwise_separable_conv2d_transpose.py. Wzorem jest conv_nd.py po F3.3.
Dla K-433 także kontrola `filters` w conv_nd.py i `_normalize_groups` w core/tensor/utils.py. Dla K-435 i K-436 także
lunarlearn/nn/layers/maxpool2d.py, averagepool2d.py i global_averagepool2d.py.
- K-013: operacje nazywają się `im2col_transpose_flat` i `col2im_transpose_gather` i mają inne nazwy argumentów. Sprawdź ich docstringi.
- K-360: podklasy przekazują argumenty po nazwie i przyjmują `dilation` przed `bias`, jak `Conv2D`.
- K-418 (D-079): lewe i prawe obcięcie licz osobno. Prawe może być ujemne i wtedy oznacza dopełnienie zerami. Dodaj w docstringu wzór na rozmiar.
- K-432: przed konwersją sprawdź całkowitość i zakres (jądro, krok i dylatacja dodatnie, padding nieujemny), jak `conv_nd.py` po F3.3N.
  Komunikat `ValueError` podaje nazwę argumentu i otrzymaną wartość. Jeśli F3.3N dodało wspólny pomocnik, użyj go.
- K-433: odrzucaj `bool` w `filters` i `groups`, jak `_to_tuple` w argumentach przestrzennych. `_normalize_groups` sprawdza też `groups`
  operacji kolumnowych (D-042), więc `np.int64` musi nadal przechodzić.
- K-435: walidacja w `MaxPool2D` i `AveragePool2D` przez `_to_tuple(..., name=, minimum=)` jak w conv_nd.py. Zachowaj górną granicę
  paddingu ⌊k/2⌋ (K-434) i `'same'`. `pool_size`, `strides` i `padding` po walidacji pozostają liczbami, jak dziś.
- K-436: docstringi trzech klas poolingu w NumPy-style jak w conv_nd.py: wzór maksimum lub średniej, kształty wejścia i wyjścia, atrybuty
  (`n_C`, `n_H`, `n_W`, `pad`, `output_shape`), uwaga, że remisy w `MaxPool2D` dzielą gradient po równo, a PyTorch wysyła go do jednego maksimum.
- K-265: wagi mają układ `(G, in, out, *k)`. Fan policz dla jednej grupy i opisz przyjętą konwencję w docstringu.
- K-443: `DepthwiseSeparableConv2DTranspose` ustawia `output_shape` po każdym forwardzie na kształt wyniku etapu pointwise
  (bez wymiaru partii), także po zmianie rozmiaru wejścia. Sprawdzają to `test_transpose_separable` i `test_transpose_lazy_state_and_resize`
  po usunięciu xfaili K-203 i K-060.
W K-013 zostaje tylko `grad` (K-014). Pozostałe K zamknij albo zapisz, co zostaje na F3.9 i F3.15.
```

##### F3.7N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.7 (testy) i F3.7N (naprawa) na gałęzi rework: konwolucje transponowane. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.7:"` i `git log --oneline --grep="^F3.7N:"`.

Oprócz punktów szablonu sprawdź:
1. 200 losowych konfiguracji 1D–3D względem PyTorcha, forward i gradienty, na CPU i GPU. Sprawdź też tożsamość sprzężenia z konwolucją.
2. Czy `padding="same"` spełnia D-079, także dla stride 2 i 3, jąder parzystych i jądra mniejszego niż stride, a docstring to opisuje?
3. Czy wariancja wyjścia przy `w_init="auto"` jest rozsądna dla stride 1 i 2 oraz `groups` > 1?
4. Czy wspólne pomocniki z F3.3 pozostały zgodne z testami konwolucji? Czy walidacja K-432 obejmuje też `dilation` i transponowane 1D i 3D?
   Czy `bool` w `filters` i `groups` odrzucają wszystkie konwolucje i operacje kolumnowe, a `np.int64` nadal przechodzi (K-433)?
5. Czy pooling waliduje argumenty jak konwolucje (K-435), nadal przechodzi `test_pooling.py` z GPU i slow, a docstringi spełniają K-436?
6. Czy `output_shape` warstwy separowalnej zgadza się z kształtem wyniku po pierwszym i kolejnych wywołaniach, także przy zmianie
   rozmiaru wejścia, z `bias=False` i z `norm_layer` (K-443)?
```

#### F3.8 — LayerNorm, GroupNorm, InstanceNorm, RMSNorm (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.8 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/layers/layernorm.py, groupnorm.py, instancenorm.py i rmsnorm.py → tests/nn/layers/test_normalization.py.
Wyrocznia: `torch.nn.LayerNorm`, `GroupNorm`, `InstanceNorm1d/2d/3d(affine=True)` i `RMSNorm`, z tym samym epsilon podanym jawnie.
Przeczytaj w docs/STATUS.md D-073, D-081, K-293, K-363–K-366 i K-438–K-441.

1. K-365 (D-073): `LayerNorm()` normalizuje ostatnią oś. Dla (N, T, d) waga ma kształt (d,), a wynik w pozycji t nie zależy od innych pozycji.
   Dziś średnia po T i d miesza pozycje. Sprawdź też `axis` podany jawnie, w tym krotkę osi, i zmianę T w drugim wywołaniu.
2. K-293 i K-363: `GroupNorm` i `InstanceNorm` dla (N, C, L), (N, C, H, W) i (N, C, D, H, W), gdzie C jest różne od H. Waga ma C elementów.
   Liczba grup, która nie dzieli C → `ValueError`. `GroupNorm(C)` daje to samo co `InstanceNorm`.
3. K-364: `RMSNorm` z `normalize_shape` równym (d,) i (H, W): osie wynikają z kształtu. Waga zmieniona po pierwszym forwardzie zostaje
   w następnym. Dziś każdy forward tworzy ją od nowa. Epsilon jest uwzględniony, a wejście z samych zer daje 0, bez NaN także w gradiencie.
4. K-366: ustawienia warstwy docierają do `W` i `b` we wszystkich czterech klasach.
5. Forward i gradienty wejścia, `W` i `b` w float64. Marker `gpu`: float32 i `autocast`.
6. BatchNorm1D–3D (dopisz do tests/nn/layers/test_batchnorm.py, istniejących testów nie zmieniaj):
   - K-438: warstwa utworzona na CPU, forward po `use_gpu()` w treningu i ewaluacji (marker `gpu`), wynik i statystyki na GPU. Warstwa utworzona
     w float64 i użyta po `set_dtype("float32")` daje wynik i gradienty float32. To samo dla czterech klas z zakresu.
   - K-439: trening na pustej partii (0, C) i (0, C, H, W) daje pusty wynik i zostawia statystyki bez zmian, jak PyTorch.
   - K-440: zła liczba wymiarów → `ValueError` jak w PyTorchu (BatchNorm1D: 2 lub 3, BatchNorm2D: 4, BatchNorm3D: 5). Zła wartość `momentum`
     i `epsilon` → `ValueError` z tą wartością w treści, a `np.float32(0.9)` jest przyjmowane.
   - D-081: `frozen` na warstwie, `set_param(..., frozen=True)` i `Module.freeze()` nie zatrzymują wartości bieżących w treningu,
     jak PyTorch z `requires_grad=False`. `eval()` je zatrzymuje.
Kontrola czułości: wariancja nieobciążona, epsilon poza pierwiastkiem, średnia po osi partii, kanały z `input_shape[1]`, waga tworzona
w każdym forwardzie, normalizacja po wszystkich osiach poza partią. Dla BatchNorm: aktualizacja statystyk przy n = 0, brak kontroli liczby wymiarów,
`frozen` zatrzymujący statystyki.
```

#### F3.8N — naprawa pozostałych normalizacji

**Agent · effort:** Codex · high

```text
Zadanie F3.8N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-293, K-363, K-364 i K-365 oraz część K-366 dotyczącą czterech klas z zakresu, K-438–K-441, a także wszystkie xfaile dodane w F3.8.
Kontrakt: D-073 i D-081.
Zakres zmian: lunarlearn/nn/layers/layernorm.py, groupnorm.py, instancenorm.py, rmsnorm.py, batchnorm.py i batchnorm1d/2d/3d.py.
- K-365: domyślne `axis=-1`. Kształt wag wynika z osi, więc nie zależy od T. Z `LayerNorm()` korzystają `PatchEmbedding`, `PatchMerging`,
  `ConvPatchEmbedding`, bloki Transformera i ViT. Nie zmieniaj ich teraz, tylko sprawdź, że nowa wartość domyślna do nich pasuje.
- K-364: inicjalizuj tylko, gdy `W is None`, a nie gdy brakuje `b`, której ta warstwa nie ma.
- K-366: wołaj `_apply_param_settings` na końcu `initialize`, jak `Dense`.
- K-438: przechowuj `momentum` i `epsilon` jako `float`, nie tablice backendu z chwili konstrukcji. Dotyczy BatchNorm i czterech klas z zakresu.
- K-439: dla n = 0 pomiń aktualizację statystyk. K-440: sprawdzaj liczbę wymiarów z `ndim`, a komunikaty podają wartość.
- K-441 (D-081): docstringi BatchNorm mówią, że `frozen` blokuje tylko `W` i `b`, a do zamrożenia statystyk służy `eval()`. Wartości bieżące
  nie są parametrami. `momentum=0.9` odpowiada `momentum=0.1` w PyTorchu.
W opisie commita wyjaśnij, dlaczego normalizacja po całej sekwencji jest błędem w modelu przyczynowym: pozycja t widzi przyszłość.
Dopisz sha wdrożenia do D-073.
```

##### F3.8N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.8 (testy) i F3.8N (naprawa) na gałęzi rework: LayerNorm, GroupNorm, InstanceNorm i RMSNorm. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.8:"` i `git log --oneline --grep="^F3.8N:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe kształty i osie względem PyTorcha, forward i gradienty, na CPU i GPU. Sprawdź T = 1, C = 1, stałe wejście i małe wartości w float16.
2. Czy wynik `LayerNorm` w pozycji t zostaje bez zmian po zmianie pozycji t + 1?
3. Czy stan zapisany przy starej domyślnej osi daje czytelny błąd kształtu, zamiast po cichu się rozgłosić?
4. Czy warstwy korzystające z `LayerNorm()` działają z nową wartością domyślną?
5. BatchNorm (K-438–K-441): model zbudowany na CPU trenuje po `use_gpu()` i po zmianie typu, stan zapisany przed zmianą `momentum` i `epsilon`
   na `float` daje się wczytać, a testy BatchNorm z F3.5 i F3.5N-C przechodzą bez zmian.
```

#### F3.8a — normalizacje w `autocast` i kontrola liczby cech (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.8a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6.
Zakres testów: tests/nn/layers/test_normalization.py i test_batchnorm.py. Zakres naprawy: lunarlearn/nn/layers/layernorm.py, groupnorm.py,
instancenorm.py, rmsnorm.py i batchnorm.py. Nie zmieniaj lunarlearn/amp/ (D-083).
Przeczytaj w docs/STATUS.md D-083, K-446, K-448 i „Przegląd F3.8N-C”.
Wyrocznia: moduły `torch.nn` w float32 na tych samych wejściach i gradientach wyjścia zaokrąglonych do float16, jak `_check(..., mixed=True)`.
`autocast` działa tylko z CuPy, więc testy K-446 mają marker `gpu`.

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. K-446 wstecz: pięć normalizacji w `autocast` (BatchNorm1D w treningu), wejście N(0, s²) z s = 10⁻³, 512 wartości na jedną statystykę,
   gradient wyjścia N(0, 1). Gradient wejścia jest skończony i zgodny z wyrocznią. Dziś jest NaN, bo `var + epsilon` wraca do float16.
2. K-446 wprzód: s = 300 dla LayerNorm, GroupNorm, InstanceNorm i BatchNorm1D, s = 100 dla RMSNorm. Dziś wynik to zera.
3. D-083: w `autocast` wynik ma typ `backend.DTYPE`, gradient wejścia ma typ wejścia, a wartości bieżące BatchNorm zostają float32.
4. K-448: po pierwszym wywołaniu zmiana liczby cech (LayerNorm z `axis=-1`, RMSNorm) albo kanałów (GroupNorm, InstanceNorm) daje `ValueError`
   z oboma rozmiarami, także zmiana na 1. PyTorch też zgłasza błąd. Zmiana N, T i rozmiarów przestrzennych nadal działa.
Kontrola czułości: `+ epsilon` w float16, `Z * Z` w RMSNorm w float16, wynik rzutowany z powrotem do float16, statystyki BatchNorm w float16,
kontrola rozmiaru pomijająca rozmiar 1.

COMMIT 2 — naprawa K-446 i K-448. W testach usuń tylko markery xfail.
- D-083: w `autocast` normalizacja rzutuje wejście na `backend.DTYPE` i bez rzutowania do float16 liczy średnią, wariancję, `+ epsilon`,
  pierwiastek, normalizację oraz W i b, np. w `amp.autocast(enabled=False)`. Sprawdź, że zagnieżdżone wyłączenie nie zmienia skalowania straty
  po wyjściu z bloku. Bez `autocast` wynik i typy zostają bez zmian. Ewaluacja BatchNorm też liczy w `backend.DTYPE`.
- K-448: przed forwardem porównaj rozmiar wybranych osi z kształtem `W` i zgłoś `ValueError` z oboma kształtami, jak konwolucje po F3.7N-C.
- Docstringi pięciu klas mówią, w jakim typie liczą w `autocast`.
W opisie commita wyjaśnij, dlaczego gradient węzła `var + epsilon` przekracza 65504, gdy σ² ≈ ε, i dlaczego PyTorch liczy `layer_norm` w float32.
```

##### F3.8a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.8a (testy i naprawa w dwóch commitach) na gałęzi rework: normalizacje w `autocast` i kontrola liczby cech. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6, D-083 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.8a:"`.

Oprócz punktów szablonu sprawdź:
1. Na GPU w `autocast` przemiataj s od 10⁻⁴ do 10³ i liczbę wartości na statystykę od 8 do 1024 dla pięciu klas. Wynik i gradienty x, W, b
   mają być skończone i zgodne z PyTorchem w float32.
2. Czy kilka kroków treningu z `autocast` i skalowaniem straty (Dense → LayerNorm → Dense oraz Conv2D → BatchNorm2D → Dense) nie pomija kroków
   przez inf i zachowuje skalę straty po wyjściu z normalizacji?
3. Czy testy normalizacji z F3.5, F3.8 i F3.8N-C przechodzą bez zmian, a poza `autocast` wynik i typy są takie jak przed zmianą?
```

#### F3.9 — Embedding i warstwy pomocnicze (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.9 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: w lunarlearn/nn/layers/ pliki embedding.py, positional_encoding.py, class_encoding.py, patch_embedding.py, conv_patch_embedding.py,
patch_merging.py, reshape.py, concat.py, lambda_layer.py, droppath.py, checkpoint_block.py i leaky_relu.py
→ tests/nn/layers/test_embedding.py i test_utility_layers.py.
Dla K-444 także nowe testy w tests/nn/layers/test_conv_transpose.py, dla K-445 w tests/nn/layers/test_pooling.py, a dla K-449
w tests/nn/layers/test_normalization.py i test_batchnorm.py (istniejących nie zmieniaj).
Wyrocznia: `torch.nn.Embedding(padding_idx=...)`, `F.conv2d` dla podziału na łatki, wzór sinusoidalny z „Attention Is All You Need”, `F.leaky_relu`.
Przeczytaj w docs/STATUS.md D-054, D-083, K-060, K-098, K-294, K-295, K-304, K-355, K-366–K-368, K-419, K-444, K-445, K-449
i „Przegląd F3.8a-C”.

1. K-294 i K-098: `Embedding(vocab, d)` bez `padding_idx` i z nim, indeksy (N, T) i (N,). Gradient wiersza `padding_idx` jest zerem,
   a powtórzony indeks sumuje gradienty. Indeks spoza zakresu → czytelny błąd. `keep_prob` działa jak w `Dropout`.
2. K-367: `PositionalEncoding` sinusoidalne i uczone, T mniejsze i równe `max_len`. T > `max_len` → `ValueError` z obiema liczbami. Nieznany
   tryb → `ValueError` z listą trybów. Tryby `rotary`, `alibi` i `relative` zwracają wejście bez zmian, bo obsługuje je `MultiHeadAttention`.
3. K-295 i K-304: `ClassEncoding` z destylacją i bez niej, partie różnej wielkości, gradient tokenu równy sumie po partii. Stan wczytany przed
   pierwszym forwardem nie może zniknąć.
4. K-355: `PatchEmbedding` i `ConvPatchEmbedding` dla dwóch rozmiarów obrazu, porównane z konwolucją o `stride = kernel = patch`. Rozmiar
   niepodzielny przez łatkę → `ValueError`. `PatchMerging`: połączenie czterech sąsiednich łatek według publikacji o Swin.
5. K-368: `Reshape` i `LeakyReLU` dla wejść 2D, 3D i 4D, `Reshape(-1)`. `Concat` po osi kanałów, `LambdaLayer` z gradientem.
6. `DropPath`: w treningu zeruje całe próbki z prawdopodobieństwem 1 − keep_prob, a pozostałe dzieli przez keep_prob. W ewaluacji tożsamość.
7. `CheckpointBlock` z utworzonymi wcześniej wagami: wynik i gradienty jak bez niego, także z `Dropout` przy tym samym seedzie (F3.1). `BatchNorm`
   w środku aktualizuje wartości bieżące dwa razy, tak samo jak `torch.utils.checkpoint`.
   K-419: pierwszy krok bloku `[Dense, Dropout, Dense, Dropout]` z leniwymi wagami, na CPU i GPU. Gradient musi być pochodną wyniku, który zwrócił
   ten sam forward. Odtwórz maski i policz go niezależnie w PyTorchu. Nie porównuj tego kroku z modelem bez `CheckpointBlock`, bo utworzenie
   wag przed segmentem zmienia kolejność losowań. PyTorch z `LazyLinear` ma ten sam błąd, więc nie jest tu wyrocznią.
8. K-366: ustawienia warstwy docierają do wag `Embedding`, `PositionalEncoding` i `ClassEncoding`.
9. K-444: `DepthwiseSeparableConv2DTranspose` po samym `initialize((C, H, W))` ma `output_shape` równy kształtowi wyniku pierwszego forwardu
   bez partii, także z „same” i krokiem 2. `filters=True`, `strides=0` i `kernel_size=1.5` dają `ValueError` już w konstruktorze.
   K-445: w `MaxPool2D` i `AveragePool2D` komunikat `ValueError` podaje wartość bez opakowania w krotkę (`True` jako `pool_size` → „got True”,
   nie „(True,)”), a `padding="valid"` daje komunikat wspominający „same”.
10. K-449 (marker `gpu`): hook aktywacji zarejestrowany na wejściu LayerNorm, GroupNorm, InstanceNorm, RMSNorm i BatchNorm (trening i ewaluacja)
   w `autocast` wywołuje się dla tych samych operacji co bez `autocast`, np. w LayerNorm `mean`, `var` i `subtract`. Hook zwracający
   `out * 0.5` zmienia wynik i gradient wejścia tak samo jak bez `autocast`. Wynik nadal ma typ `backend.DTYPE` (D-083).
Kontrola czułości: gradient paddingu bez zerowania, zamienione sinus i cosinus, zły wykładnik w kodowaniu pozycji, zamienione H i W łatek, maska
`DropPath` losowana dla każdego elementu, brak dzielenia przez `keep_prob`, liczba łatek zapamiętana z pierwszego wejścia, wagi bloku tworzone
dopiero wewnątrz `checkpoint`, `output_shape` warstwy separowalnej liczony bez kroku, komunikat poolingu z wartością w krotce,
hooki przeniesione na wynik rzutowania tylko w czterech z pięciu normalizacji.
```

#### F3.9N — naprawa Embedding i warstw pomocniczych

**Agent · effort:** Codex · high

```text
Zadanie F3.9N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-098, K-294, K-295, K-367, K-368, K-419, K-444, K-445 i K-449 oraz części K-060 (`ConvPatchEmbedding`), K-304 (`ClassEncoding`),
K-355 (`PatchEmbedding`) i K-366 dotyczące plików z zakresu,
a także wszystkie xfaile dodane w F3.9. Zakres zmian: pliki warstw wymienione w prompcie F3.9, dla K-444 i K-445 także
lunarlearn/nn/layers/depthwise_separable_conv2d_transpose.py, maxpool2d.py i averagepool2d.py, a dla K-449 layernorm.py, groupnorm.py,
instancenorm.py, rmsnorm.py i batchnorm.py. Nie zmieniaj lunarlearn/amp/ (D-083).
- K-294: rozmiar wag zależy tylko od `vocab_size` i `emb_dim`, więc inicjalizacja nie czyta `input_shape[1]`. `padding_idx=None` domyślnie.
- K-098: wyzeruj wiersz na kopii gradientu zamiast składni JAX-a `g.at[...]`.
- K-295: `Tensor.expand(shape)` przyjmuje jeden argument, pełny kształt.
- K-304: `initialize` zamiast `_initialize`, żeby odłożony stan został zastosowany.
- K-355: liczbę łatek licz z bieżącego wejścia.
- K-366: `_apply_param_settings` na końcu `initialize`.
- K-419: utwórz wagi bloku, zanim `CheckpointBlock` wejdzie do `checkpoint`. Najprościej jednym przejściem bloku w `no_grad()`, gdy któraś jego warstwa
  nie ma jeszcze wag. To przejście nie może zmienić wartości bieżących BatchNorm ani trybu bloku. Samo `checkpoint(fn)` nie zna warstw w `fn`,
  więc opisz tam ograniczenie w docstringu (core/tensor/utils.py, tylko docstring).
Opisz w docstringu `CheckpointBlock` podwójną aktualizację wartości bieżących BatchNorm.
- K-444: w `initialize` warstwy separowalnej zainicjalizuj etap depthwise i ustaw `output_shape = (filters, *depthwise.out_spatial)`.
  Argumenty sprawdzaj w konstruktorze jak `conv_transpose_nd.py` (`filters`, `_to_tuple` z `name=` i `minimum=`). Forward nadal ustawia kształt po etapie pointwise.
- K-445: komunikat walidacji poolingu podaje wartość, którą przekazał użytkownik, a dla błędnego `padding` wspomina „same”.
  Zachowaj odrzucanie `bool`, przyjmowanie `np.int64`, górną granicę ⌊k/2⌋ i skalary `int` po walidacji (K-435).
- K-449: w `forward` pięciu normalizacji przenieś `_activation_hooks` wejścia na wynik `Z.astype(backend.DTYPE, copy=False)`,
  jak `amp._cast_arg_to` (kopia listy). Ścieżka bez `autocast` zostaje bez zmian.
```

##### F3.9N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.9 (testy) i F3.9N (naprawa) na gałęzi rework: Embedding, kodowanie pozycji i warstwy pomocnicze. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.9:"` i `git log --oneline --grep="^F3.9N:"`.

Oprócz punktów szablonu sprawdź:
1. `Embedding` i uczone kodowanie pozycji: 20 kroków SGD i Adam względem PyTorcha, z paddingiem i powtórzonymi indeksami, na CPU i GPU.
2. Czy wiersz `padding_idx` zachowuje się przy zaniku wag tak jak w PyTorchu?
3. Czy inna długość sekwencji lub inny rozmiar obrazu w drugim wywołaniu nie zmienia wag?
4. Czy `DropPath` i `CheckpointBlock` dają powtarzalne wyniki przy stałym seedzie na GPU?
5. K-419: czy pierwszy krok `CheckpointBlock` jest poprawny także dla zagnieżdżonych bloków, po wczytaniu `state_dict` i gdy tylko część warstw ma wagi?
6. K-444 i K-445: czy `output_shape` warstwy separowalnej po samym `initialize` zgadza się z pierwszym forwardem dla paddingu 0, 1 i „same”
   oraz kroków 1–3? Czy komunikaty poolingu podają wartość użytkownika, a `test_pooling.py` i `test_conv_transpose.py` przechodzą z GPU?
7. K-449: czy hooki wejścia normalizacji w `autocast` działają jak bez niego, także wewnątrz `checkpoint`, a testy z F3.8a i F3.8a-C
   w `test_normalization.py` i `test_batchnorm.py` przechodzą z GPU bez zmian?
```

#### F3.10 — kernele attention i `MultiHeadAttention` (T)

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.10 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/transformer/attention/ (bez window_attention.py), multihead_attention.py i utils/positional_encoding.py
→ tests/nn/transformer/test_attention.py, test_multihead_attention.py i test_positional_bias.py.
Wyrocznia: `F.scaled_dot_product_attention` i `torch.nn.MultiheadAttention`, a dla RoPE, ALiBi, GQA i uwagi liniowej wzory z publikacji w torch.
Przeczytaj w docs/STATUS.md K-205 i K-405–K-410. W sondzie F2.9 z PyTorchem zgadzały się `ScaledDotProductAttention`, `FlashAttentionLike`,
`LocalAttention` oraz `MultiHeadAttention` z uwagą własną, krzyżową, maską przyczynową i cache. Te testy mają przejść bez xfail.

1. Kernele: forward i gradienty Q, K, V. Maski w kształtach (T, S), (B, 1, 1, S) i (B, H, T, S), wiersz w całości zasłonięty. Wagi uwagi
   sumują się do 1. Dropout wag działa tylko w treningu.
2. K-205 i K-405: `CausalScaledDotProductAttention` z wejściem (B, H, T, d), samo i razem z maską paddingu. Wynik jest 4D, a pozycja t
   nie zależy od t + 1.
3. K-406, ALiBi: nachylenia głowic `2^(−8i/n)` dla i = 1…n (dla n = 8: 1/2, 1/4, …, 1/256), kształt rozgłaszany do (B, H, T, S). Dla n
   niebędącego potęgą dwójki przyjmij przepis z publikacji.
4. K-407, tryb `relative`: uczone odchylenie zależy od i − j. Pary pozycji o tej samej różnicy dostają tę samą wartość, a gradient dociera
   do parametru.
5. K-408: `LinearAttention` z φ(x) = elu(x) + 1 według wzoru φ(Q)·(φ(K)ᵀV) / (φ(Q)·Σφ(K)), także dla T ≠ S.
6. K-409, RoPE: porównanie z obrotem na liczbach zespolonych w torch. Iloczyn Q·K zależy tylko od różnicy pozycji, a pozycja 0 nie zmienia
   wektora. Przy generowaniu z cache pozycje rosną dalej.
7. K-410, GQA: `n_kv_heads` równe 1, 2 i `num_heads`. Głowica K i V ma rozmiar `d_model // num_heads`. Generowanie z cache daje to samo co
   pełny forward dla każdego `pos_mode` i każdej liczby głowic.
8. Gradienty wszystkich projekcji, `state_dict`, dwie długości sekwencji i marker `gpu` z `autocast`.
Kontrola czułości: brak dzielenia przez √d, maska po softmaxie, zamienione osie głowic i czasu, RoPE tylko dla Q, cache zapisany po powieleniu
głowic, nachylenia od i = 0, mianownik uwagi liniowej sumowany po cechach, maska przyczynowa przesunięta o jeden.
```

#### F3.10N — naprawa attention i `MultiHeadAttention`

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.10N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-205 i K-405–K-410 oraz wszystkie xfaile dodane w F3.10. Wzory: prompt F3.10.
Zakres zmian: lunarlearn/nn/transformer/attention/ (bez window_attention.py), multihead_attention.py i utils/positional_encoding.py.
- K-205: `ops.ones((T, S))`.
- K-405: maska przyczynowa ma kształt rozgłaszany do (B, H, T, S) i łączy się z maską użytkownika przez `merge_masks`.
- K-406 i K-407: odchylenia dodawaj do wyników przed softmaxem, w jednym miejscu dla kerneli, które je obsługują.
- K-408: mianownik to iloczyn φ(Q) i sumy φ(K) po czasie.
- K-409: obrót licz operacjami z grafu na parach cech, bez `xp.stack` na tensorach.
- K-410: `d_kv = d_k`. Do cache zapisuj K i V przed powieleniem głowic. Pozycje nowych tokenów w RoPE muszą uwzględniać długość cache.
Nie zmieniaj `WindowAttention` (F3.19) ani bloków (F3.11). W opisie commita wyprowadź, dlaczego iloczyn po RoPE zależy tylko od różnicy pozycji.
```

##### F3.10N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadań F3.10 (testy) i F3.10N (naprawa) na gałęzi rework: kernele attention i `MultiHeadAttention`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.10:"` i `git log --oneline --grep="^F3.10N:"`.

Oprócz punktów szablonu sprawdź:
1. Napisz małą referencję MHA w torch z GQA, RoPE, ALiBi i odchyleniem względnym. Porównaj losowe konfiguracje, forward i gradienty, na CPU i GPU.
2. Generowanie token po tokenie z cache kontra pełny forward: wszystkie tryby pozycji, partia większa niż 1, kilka długości sekwencji.
3. Szukaj przecieku przyszłości: zmień token t + 1 i sprawdź pozycje ≤ t dla każdego kernela przyczynowego, także w float16.
4. Czy wiersz w całości zasłonięty nie daje NaN w gradiencie całej partii?
```

#### F3.11 — `EncoderBlock`, `DecoderBlock`, `Transformer` (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.11 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/transformer/encoder_block.py, decoder_block.py, feedforward.py, transformer.py i utils/masks.py
→ tests/nn/transformer/test_blocks.py, test_transformer.py i test_masks.py.
Wyrocznia: `torch.nn.TransformerEncoderLayer` i `TransformerDecoderLayer` (`norm_first` True i False) oraz mały Transformer złożony w torch
z tych samych wag.
Przeczytaj w docs/STATUS.md D-061, D-074, D-084, D-085, K-232, K-269, K-404, K-411–K-414, K-453, K-454, K-466, „Przegląd F3.9N-C”
i „Przegląd F3.10N-C”.
Dla K-453 i K-454 także nowe testy w tests/nn/layers/test_embedding.py (istniejących nie zmieniaj).

1. Bloki: forward i gradienty wszystkich parametrów dla `pre` i `post`, z maską i bez niej, także `res_scale` różne od 1. `EncoderBlock` zgadzał
   się z PyTorchem już w sondzie.
2. K-404: `DecoderBlock(use_cross_attn=False)` nie liczy uwagi krzyżowej i nie wymaga kontekstu.
3. K-411: uwaga własna i krzyżowa mają w cache osobne wpisy. Wynik token po tokenie równy pełnemu forwardowi, gdy kontekst ma inną długość niż cel.
4. K-232: `Transformer` powstaje i działa w trzech odmianach: enkoder z dekoderem, `encoder_only` i `decoder_only`.
5. K-412 (D-074): wynik to logity. `CrossEntropy` na nich daje na starcie stratę bliską ln(vocab).
6. K-413: maska paddingu źródła działa w enkoderze i w uwadze krzyżowej, a maska celu tylko w uwadze własnej dekodera. Zmiana tokenów paddingu nie
   zmienia wyników na pozostałych pozycjach. `padding_idx=None` oznacza brak maski i działa na CPU i GPU.
7. K-414: `encoder(...)` zwraca tensor, a krotkę tylko przy `return_attn=True`.
8. K-269 (D-061): projekcja wyjściowa używa tego samego obiektu `Parameter` (vocab, d) co embedding i ma bias `(1, vocab)`, który dostaje
   gradient. Gradient wspólnej wagi to suma udziałów embeddingu i projekcji, jak w torch. `parameters()` podaje ją raz.
9. `enc_share_weights=True` ma jeden zestaw wag bloków. Stan wczytany do nowego modelu daje ten sam wynik.
10. Marker `slow`: `Transformer(decoder_only=True)` przeucza krótki tekst. Marker `gpu`: ten sam model w `autocast`.
11. K-453: `Embedding` z `padding_idx` i ta sama waga użyta drugi raz, np. `ops.matmul(emb(ids), W)` po transpozycji oraz `Transformer`
   z `padding_idx`. Gradient wiersza paddingu równy sumie udziału projekcji i zera z wyszukiwania, jak `nn.Embedding(padding_idx=...)`
   ze wspólną wagą w torch, na CPU i GPU. Bez drugiego użycia wiersz paddingu nadal ma gradient zero.
   K-454: `padding_idx=True` i `padding_idx=vocab_size` → `ValueError` już w konstruktorze. `padding_idx=-1` działa jak w torch (ostatni wiersz).
12. K-466 (D-085): `MultiHeadAttention` z `context` nie stosuje `pos_mode` rotary, alibi ani relative. Wynik uwagi krzyżowej nie zmienia się
   po przełączeniu trybu pozycji ani po przesunięciu pozycji zapytań. `DecoderBlock` z rotary, alibi i relative (osobno) i kontekstem innej
   długości niż cel daje token po tokenie z cache ten sam wynik co pełny forward. Cache uwagi krzyżowej nie rośnie w kolejnych krokach.
Kontrola czułości: normalizacja po złej stronie skrótu, wspólny cache, maska źródła użyta dla celu, softmax w wyjściu, kopia wagi zamiast
współdzielenia, brak biasu projekcji, pominięte `res_scale`, hook paddingu na parametrze zamiast na wyniku wyszukiwania, RoPE lub ALiBi
w uwadze krzyżowej, kontekst doklejany do cache w każdym kroku.
```

#### F3.11N — naprawa bloków i `Transformer`

**Agent · effort:** Codex · high

```text
Zadanie F3.11N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-232, K-269 (część `Transformer`), K-404, K-411–K-414, K-453, K-454 i K-466 oraz wszystkie xfaile dodane w F3.11. Kontrakt: D-061,
D-074, D-085 i prompt F3.11. Zakres zmian: lunarlearn/nn/transformer/encoder_block.py, decoder_block.py, feedforward.py, transformer.py
i utils/masks.py, dla K-453 i K-454 lunarlearn/nn/layers/embedding.py, a dla K-466 lunarlearn/nn/transformer/multihead_attention.py. nn/layers/dense.py tylko wtedy, gdy współdzielenia wagi nie da się zrobić inaczej. train/models/nlp/ (K-269 w BERT i K-417) zostaje dla F7.
- K-232 i K-404: argument nazywa się `use_cross_attn`. Sprawdzaj flagę, a nie obiekt uwagi, bo obiekt jest zawsze prawdą.
- K-269: `Dense` tworzy parametry tylko przy `W is None`, więc ręcznie wstawiona waga zostawia `b` i kształty puste. Projekcja dostaje gotową
  wagę (vocab, d) w układzie domyślnym, a bias i kształty powstają normalnie. Współdzielenie działa także, gdy embedding inicjalizuje się
  dopiero w pierwszym forwardzie i gdy stan wczytano wcześniej.
- K-411: cache z osobnymi wpisami dla uwagi własnej i krzyżowej.
- K-412: usuń softmax z wyjścia i napisz w docstringu, że wynik to logity.
- K-413: zbuduj osobno maskę źródła, maskę celu i maskę krzyżową.
- K-453: zeruj gradient na wyniku wyszukiwania dla pozycji z `x == padding_idx` (np. hook gradientu na tensorze wyniku), a nie hookiem na `W`.
  Wynik forwardu bez zmian, także gdy wiersz paddingu jest niezerowy.
- K-454: sprawdzaj `vocab_size`, `emb_dim` i `padding_idx` w konstruktorze, z wartością w komunikacie. `bool` odrzucaj.
- K-466 (D-085): przy podanym `context` MHA pomija obrót RoPE i odchylenia ALiBi oraz relative. Uwaga własna działa bez zmian (testy F3.10
  i F3.10N-C mają przejść). Cache uwagi krzyżowej, jeśli powstaje, trzyma K i V kontekstu raz i nie jest doklejany. Opisz to w docstringu.
Dopisz sha wdrożenia do D-074. W opisie commita pokaż, dlaczego softmax przed `CrossEntropy` spłaszcza gradient.
```

##### F3.11N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.11 (testy) i F3.11N (naprawa) na gałęzi rework: bloki Transformera i klasa `Transformer`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.11:"` i `git log --oneline --grep="^F3.11N:"`.

Oprócz punktów szablonu sprawdź:
1. Zbuduj w torch ten sam mały model enkoder–dekoder z paddingiem i wspólną wagą. Porównaj stratę i gradienty wszystkich parametrów, a potem
   20 kroków Adama.
2. Sprawdź współdzielenie wagi po wczytaniu stanu do nowego modelu, także przed pierwszym forwardem, i po przeniesieniu na GPU.
3. Generowanie z cache w partii z różnymi długościami i paddingiem, dla wszystkich trzech odmian modelu.
4. Jeśli zmieniono `Dense`: czy testy F2.3 przechodzą, a zwykłe użycie warstwy działa tak samo?
5. K-453: 20 kroków SGD i AdamW modelu ze wspólną wagą i paddingiem względem torch, także z zanikiem wag. Czy testy `Embedding` z F3.9
   i F3.9N-C przechodzą bez zmian na CPU i GPU?
6. K-466 (D-085): dekoder z rotary, alibi i relative generuje token po tokenie to samo co pełny forward, a testy F3.10 i F3.10N-C
   przechodzą bez zmian. Czy zmiana w MHA nie dotyka uwagi własnej?
```

#### F3.12 — `Unigram.decode` zachowuje białe znaki (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F3.12 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6.
Zakres testów: tests/tokenizer/. Zakres naprawy: lunarlearn/tokenizer/unigram.py. Przeczytaj w docs/STATUS.md K-046.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Cykl `decode(encode(tekst)) == tekst` dla tekstów ze spacjami na początku i na końcu,
podwójnymi spacjami, tabulatorem i znakiem nowej linii, dla każdego pretokenizera, który zachowuje białe znaki. Dla pozostałych wpisz wynik
z ich opisu. Osobno tekst pusty i same odstępy. Sprawdź też `BPE`. Kontrola czułości: `.strip()`, `.lstrip()` i `.rstrip()` w `decode`.
COMMIT 2 — naprawa K-046: usuń `.strip()` i usuwaj tylko to, co dodał sam tokenizer.
Zmiana jest mała, więc to zadanie nie ma przeglądu C.
```

#### F3.13 — `examples/03_char_gpt.py` (M3)

**Agent · effort:** Codex · high · **pod RTX 4090** (pod tworzy i zatrzymuje właściciel, `docs/REMOTE_GPU.md` §5, D-090)

```text
Zadanie F3.13 (typ S — przykład). Przeczytaj docs/STATUS.md (M3 w „Kamieniach milowych”, „Punkt kontrolny F2.9”, D-074, D-087, D-090), wstęp „Faza F3”
w docs/PLAN.md §6, AGENTS.md §4.1 i examples/02_cnn_cifar10.py. Nie zmieniaj kodu w lunarlearn/ ani istniejących testów.
Pełne treningi uruchamiasz na zdalnym GPU RTX 4090 (`python scripts/remote_gpu.py`), gdy przykład działa lokalnie na kilku krokach.
Pod utworzyłem i go zatrzymam. Nie włączaj go i nie zatrzymuj (D-090, AGENTS.md §4.1).

1. Napisz examples/03_char_gpt.py: GPT na poziomie znaków na Tiny Shakespeare, zbudowany z `Transformer(decoder_only=True)`. Argumenty `--device`,
   `--steps`, `--batch-size`, `--amp`, `--prompt`, stały seed, angielski docstring. Dane pobierz raz do katalogu danych biblioteki. Podział 90/10.
2. Użyj `Trainer`, jeśli kształty na to pozwalają, np. po spłaszczeniu logitów (B, T, vocab) w małym `Module` w przykładzie. W przeciwnym razie napisz
   krótką pętlę i zapisz w raporcie, czego brakuje w `Trainer`.
3. Generowanie z temperaturą, top-k i cache napisz w przykładzie. `GPT2.generate` z train/models ma błąd K-417 i należy do F7.
4. Cel M3: strata walidacyjna ≤ 1,9 oraz próbka 500 znaków z angielskimi słowami i układem dialogu. Pomiar F2.9 na GTX 1060: d = 128, 4 warstwy,
   T = 128 i partia 64 to 739 ms na krok i 3,1 GiB, czyli ok. 25 minut na 2000 kroków. Pełne przebiegi bez AMP i z AMP uruchom na podzie
   przez `start` (nazwy `F3.13-noamp` i `F3.13-amp`). Lokalnie na GTX 1060 zmierz ok. 50 kroków obu wariantów (czas na krok, pamięć) do porównania.
   Szczytową pamięć GPU mierz w procesie przykładu (np. pula pamięci CuPy). `nvidia-smi` na podzie wolno użyć tylko jako dodatkowej informacji.
   Jeśli pod jest niedostępny (AGENTS.md §4.1), pełne przebiegi wykonaj na GTX 1060 w tle i zapisz brak pomiaru na RTX 4090.
5. Dodaj test w tests/examples/ z markerami `slow`, `network` i `gpu`: 50 kroków, strata spada wyraźnie poniżej ln(vocab).
   Uruchom go lokalnie i na podzie (`run`).
6. Zapisz w STATUS.md komendy, stratę, próbkę tekstu, czas i pamięć, przy każdym wyniku z kartą i wersją kodu (AGENTS.md §4.1).
   Porównaj czas kroku i zysk z AMP na obu kartach. Zaktualizuj M3 i poziomy modułów. Przed końcem `status` nie pokazuje działających zadań.
Jeśli przykład wymaga obejścia błędu biblioteki albo po trzech próbach nie osiąga celu, zapisz K i zgłoś.
Commit: "F3.13: Train a character-level GPT on Tiny Shakespeare".
```

#### F3.14 — krótki punkt kontrolny po M3 (R)

**Agent · effort:** Claude Code · high · **pod RTX 4090** (pod tworzy i zatrzymuje właściciel, `docs/REMOTE_GPU.md` §5, D-090)

```text
Krótki punkt kontrolny po F3.13 (zadanie F3.14). Szablon: docs/PLAN.md §5.5, ale bez rozpisywania nowej fazy: prompty F3.15–F3.27 już istnieją.
Typ R: nie edytuj kodu biblioteki ani testów. Zdalne GPU: AGENTS.md §4.1.

1. Potwierdź M2 i M3 na podstawie zapisanych pomiarów z RTX 4090: docs/STATUS.md „F3.6 — Powtórka na RTX 4090” (kod `b1a9a7e`)
   i „F3.13” (kod `15eaec5 + uncommitted changes`, zacommitowany jako `7dd7901`). Sprawdź `git diff --stat b1a9a7e HEAD -- lunarlearn`
   i `git diff --stat 7dd7901 HEAD -- lunarlearn examples`. Jeśli kod się nie zmienił, nie powtarzaj pełnych treningów, tylko porównaj
   zapisane wyniki z GTX 1060 i kryteriami M2/M3. Jeśli się zmienił, uruchom zmienione przykłady na podzie (`start`) i porównaj.
   Przebiegi potrzebne do pkt 6 (K-421) możesz skrócić do tylu kroków, ile wymaga pomiar.
   Jeśli któryś przykład nie spełnia kryterium, zaproponuj zadania domykające.
2. Uruchom `pytest` i `pytest -m gpu` lokalnie, `pytest -m gpu` także na podzie, oraz `ruff check lunarlearn --statistics`. Sprawdź, czy domyślny `pytest`
   mieści się w 2 minutach. Oceń, czy podział z D-087 (szybkie testy GPU lokalnie, treningi na podzie) się sprawdza, a z raportów
   F3.13 i tego zadania: ile godzin przebiegi zajęły na podzie i czy agenci przestrzegali D-090 (bez włączania i zatrzymywania poda).
3. Czy prompty F3.15–F3.26 są aktualne po zmianach z F3.1–F3.13 (nazwy plików, pomocniki, kontrakty, otwarte K i Z)? Zaproponuj poprawki,
   w tym listę zadań, które powinny dostać dopisek „pod RTX 4090” (treningi, AMP, pomiary wydajności; D-087).
4. Oceń D-076: ile testów dopisały przeglądy C i ile osobnych zadań dzięki temu nie powstało.
5. Zaproponuj merge `rework` → `main` po M3, ale sam go nie wykonuj. Sprawdź, czy W3 ma dane, których potrzebuje.
6. K-421 (Z-066): graf bez `backward` czeka na `gc`, bo reguły w `ops.py` czytają `out.grad`. Zmierz w treningu z M2 i M3, czy to realny problem, i przedstaw
   właścicielowi wybór: osobne zadanie mechaniczne (reguła dostaje gradient jako argument) albo pozostawienie zasady „ewaluacja w `no_grad()`”.
Commit po akceptacji: "plan: checkpoint F3 (M3)".
```

#### F3.14a — drobne poprawki warstw pomocniczych (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F3.14a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-455, K-456, K-457, K-465, K-467, K-468, D-086 oraz „Przegląd F3.9N-C”
i „Przegląd F3.10N-C”.
Zakres testów: tests/nn/layers/test_utility_layers.py i test_embedding.py, tests/nn/transformer/test_attention.py, test_multihead_attention.py
i test_positional_bias.py (istniejących nie zmieniaj).
Zakres naprawy: lunarlearn/nn/layers/checkpoint_block.py, reshape.py i patch_merging.py, lunarlearn/nn/transformer/attention/linear_attention.py
i scaled_dot_product_attention.py oraz lunarlearn/nn/transformer/multihead_attention.py.

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. K-455: `CheckpointBlock` z `ModuleList` bez wag (np. `LambdaLayer` z licznikiem wywołań) i z zagnieżdżonym `CheckpointBlock` bez wag. Od drugiego
   kroku forward bloku wywołuje warstwy raz. Pierwszy krok bloku z leniwą warstwą nadal jest poprawny (testy F3.9 i F3.9N-C).
2. K-456 (D-092): cel `Reshape` obejmuje oś partii, jak dziś i w testach F3.9. Gdy pierwszy element celu to −1, a pozostałe są stałe, `output_shape`
   po `initialize` to cel bez pierwszego elementu, np. `Reshape(-1, 3, 4).initialize((12,))` → (3, 4), zgodny z kształtem wyniku dla partii 1 i 5.
   W pozostałych przypadkach (`Reshape(-1)`, stała pierwsza oś) `output_shape` wynosi `None`.
3. K-457: `PatchMerging` z L ≠ H · W → `ValueError` z L, H i W.
4. K-465 (marker `gpu`, `autocast`): `LinearAttention` z jedną w pełni zasłoniętą próbką oraz `feature_map="relu"` bez maski przy φ(q) = 0 dla
   części zapytań. Gradienty Q, K i V skończone, wynik i gradient wierszy z zerowym mianownikiem równe zeru. `MultiHeadAttention(attention=
   LinearAttention)` z zasłoniętą próbką: skończone `Wq.grad`, `Wk.grad` i `Wv.grad`, zgodne z przebiegiem bez `autocast` (tolerancja float16).
5. K-467: `MultiHeadAttention(attention=LinearAttention)` z maską z `make_pad_mask` (B, 1, 1, S) daje ten sam wynik i gradienty co z maską
   (B, S). Maska zależna od zapytań lub głowic → `ValueError` z kształtem maski, bo uwaga liniowa maskuje tylko klucze.
6. K-468 (D-086): kernel po `initialize(3, 3)` na sekwencji długości 6. Tabela obejmuje odległości do ±2, a |i − j| ≥ 3 dostaje wartość brzegową dla swojego
   znaku, a gradient tych par sumuje się w komórce brzegowej. Wyrocznia w torch z `clamp`. `MultiHeadAttention(..., pos_mode="relative",
   max_len=8)`: pierwsze wywołanie długości 3 tworzy tabelę (H, 15), a stan wczytany do nowej warstwy daje ten sam wynik.
Kontrola czułości: rozgrzewka dla kontenerów bez wag, `output_shape` liczony z samego wejścia, `assert` zamiast `ValueError`, iloraz uwagi
liniowej bez zabezpieczenia zerowego mianownika, maska paddingu rozwinięta w złej osi, zero zamiast wartości brzegowej, pominięte `max_len`.
COMMIT 2 — naprawa. K-455: w warunku rozgrzewki bierz tylko warstwy liściowe (bez podwarstw `BaseLayer`). K-456 według D-092, z docstringiem opisującym oba przypadki `output_shape`.
K-457: `ValueError` przed `reshape`. Uzupełnij angielskie docstringi `DropPath` (komunikat z wartością `keep_prob`) i `PatchMerging`.
K-465: przy mianowniku równym zeru wynik zero bez dzielenia przez niego, np. `where(d > 0, n / where(d > 0, d + 1e-6, 1), 0)`. Sam iloraz
w float32 nie wystarczy, jeśli gradient rzędu 10⁶ wraca potem do float16. Dla dodatniego mianownika wzór z `+ 1e-6` bez zmian (testy F3.10).
K-467: maskę rozgłaszaną do (B, 1, 1, S) lub (B, S) sprowadź do (B, 1, S, 1) dla kluczy. K-468 (D-086): indeks `c + clip(i − j, −c, c)` zamiast
dopełniania zerami. `MultiHeadAttention` dostaje argument `max_len=None` przekazywany do `initialize` kernela w trybie relative,
a `None` zostawia zakres z pierwszego wywołania. Uzupełnij docstringi `LinearAttention`, `ScaledDotProductAttention` i `MultiHeadAttention`.
```

##### F3.14a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.14a (testy i naprawa w dwóch commitach) na gałęzi rework: drobne poprawki warstw pomocniczych, `LinearAttention`
i przycinanie odległości `rel_bias`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6, D-086 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.14a:"`.

Oprócz punktów szablonu sprawdź:
1. K-465: na GPU w `autocast` losowe konfiguracje `LinearAttention` (`elu`, `relu`, tożsamość; zasłonięte próbki i zapytania z φ(q) = 0)
   oraz `MultiHeadAttention` z tym kernelem. Gradienty skończone i zgodne z wyrocznią w torch w float32 w tolerancji float16. Czy dla
   dodatniego mianownika wynik w float64 jest taki jak przed zmianą (testy F3.10)?
2. K-468 (D-086): porównaj tryb relative z referencją w torch z `clamp` dla sekwencji dłuższych niż tabela, z cache i bez, także uwagę krzyżową
   według D-085. Gradient komórek brzegowych to suma wszystkich dalszych par. `max_len` w MHA przechodzi przez `state_dict` i leniwe tworzenie.
3. K-467: maski (B, S), (B, 1, 1, S) i (B, 1, S) w `LinearAttention` dają ten sam wynik. Czy maski zależne od zapytań lub głowic dają
   czytelny `ValueError`?
4. Czy testy F3.9, F3.9N-C, F3.10 i F3.10N-C przechodzą bez zmian na CPU i GPU?
```

#### F3.14b — reguła wsteczna dostaje gradient jako argument (T+N)

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.14b (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-421, D-091, D-070 oraz „Punkt kontrolny F3.14” (pomiar).
Zakres testów: tests/core/tensor/test_graph_release.py (istniejących testów nie zmieniaj). Zakres naprawy: lunarlearn/core/tensor/ops.py, tensor.py
i utils.py (`checkpoint`). `quantization/` jest zamrożone, nie zmieniaj go.
Dziś reguła wsteczna to domknięcie, które czyta `out.grad`, a `out` trzyma to domknięcie w `_backward`. Cykl przerywa tylko `backward` (`_release_graph`),
więc graf bez `backward` czeka na `gc`. Po zmianie domknięcie nie trzyma `out` i graf znika razem z ostatnią referencją do wyniku, jak w PyTorchu.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Każdy test wyłącza `gc` i przywraca go w `finally`. Przypadki padające dziś: xfail(strict=True, reason="K-421").
1. Tabela po rejestrze op-ów (tests/core/ops_registry.py): dla każdej operacji z gradientem forward na wejściach z `requires_grad=True`, bez `backward`,
   potem `del` wyniku. Słabe referencje do wyniku i do tensorów pośrednich wygasają.
2. `model(x).detach()` dla dwóch warstw `Dense`, graf z `enabled_grad()` w pierwszym przebiegu `checkpoint` i forward w `autocast` (marker `gpu`).
3. Marker `gpu`: `cupy.get_default_memory_pool().used_bytes()` po 5 forwardach bez `backward` wraca do poziomu sprzed nich (wagi i wejście zostają).
4. Regresje: `backward`, `retain_graph=True` z drugim `backward`, hooki gradientu i zwalnianie grafu po `backward` działają jak w testach F3.1 i F3.2a.
Kontrola czułości: jedna reguła (np. `add`) znowu trzyma `out` w domknięciu → test tabeli pada dla tej operacji; reguła, która trzyma wynik jako tensor
zamiast tablicy; `_parent_grads` nie przekazuje gradientu; `retain_graph=True` zwalnia graf.
COMMIT 2 — naprawa, mechaniczna w ok. 52 regułach (48 w ops.py, 3 w tensor.py, 1 w utils.py).
- `Tensor._parent_grads` woła `self._backward(grad)`. Reguła ma postać `def _backward(grad_out)` i nie odwołuje się do `out`. Rodzicom nadal dopisuje
  wkład w `p.grad`, jak dziś, chyba że zwracanie wkładów okaże się prostsze. Wybór opisz w docstringu `_parent_grads`.
- Reguły, które potrzebują wyniku (`exp`, `sigmoid`, `tanh`, `sqrt`, `softmax` i podobne), zapisują w domknięciu tablicę `out.data` w zmiennej lokalnej,
  a nie tensor. Tablica nie wskazuje na tensor, więc cyklu nie ma.
- `_release_graph` zostaje: po `backward` nadal od razu zwalnia wyniki pośrednie i chroni przed drugim przejściem. Zaktualizuj jego docstring o cykl.
- Usuń xfail K-421. `GAN.step` i `nn/gans/utils.py:76` zostają dla F7.
- Diff ponad ~800 linii poza zamianą mechaniczną albo reguła, której nie da się przepisać bez zmiany wyniku → zatrzymaj się i opisz.
W opisie commita wyjaśnij, czemu licznik referencji nie zwalniał cyklu, podaj pomiar z F3.14 i porównaj z `backward(ctx, grad_output)` w PyTorchu.
Na koniec `pytest`, `pytest -m "gpu and not slow"` (D-094) i `ruff check`.
```

##### F3.14b-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadania F3.14b (testy i naprawa w dwóch commitach) na gałęzi rework: reguły wsteczne z gradientem jako argumentem (D-091, K-421).
Zmiany napisał inny agent. Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompt F3.14b. Zakres: commity z `git log --oneline --grep="^F3.14b:"`.

Oprócz punktów szablonu sprawdź:
1. Czy żadna reguła w ops.py, tensor.py i utils.py nie trzyma `out` (także pośrednio, np. przez metodę związaną albo `functools.partial`)? Wyszukaj
   automatycznie i potwierdź testem tabeli.
2. Czy diff jest wyłącznie mechaniczny: te same wzory i kolejność obliczeń co przed zmianą? Porównaj gradienty rejestru op-ów przed i po w float64 (równość).
3. Powtórz pomiar z „Punktu kontrolnego F3.14” lokalnie na GPU (krótko): forward + strata M2 i M3 bez `no_grad()` przy wyłączonym `gc` nie zwiększa puli.
4. Czy `checkpoint`, hooki, `retain_graph` i AMP działają na CPU i GPU bez zmian (pełne `pytest` i `pytest -m "gpu and not slow"`)?
```

#### F3.14c — `remote_gpu.py` w Git Bash (S)

**Agent · effort:** Codex · medium

```text
Zadanie F3.14c (typ S — infrastruktura). Przeczytaj docs/STATUS.md (K-472, D-089, D-090, „Środowisko zdalnego GPU”), AGENTS.md §4.1 i docs/REMOTE_GPU.md §6.
Nie zmieniaj kodu w lunarlearn/ ani istniejących testów. Pod nie jest potrzebny. Jeśli właściciel go podał, wolno tylko `pod`, `check` i `status` (D-090).
1. K-472: `ssh_command` (scripts/remote_gpu.py:117) podaje `UserKnownHostsFile="…"` w cudzysłowach, które klient ssh z Gita odrzuca
   („invalid quotes”). Wybierz zapis działający w Windows OpenSSH i w ssh z Gita, także dla ścieżki ze spacją.
2. Test bez sieci w tests/scripts/test_remote_gpu.py: opcje z `ssh_command` przechodzą przez `ssh -G` (parsowanie bez połączenia) dla każdego klienta
   dostępnego na stanowisku. Brak klienta → `skip` z nazwą klienta. Stan skryptu (adres, ID) bierz z katalogu tymczasowego, nie z prawdziwego.
3. Sprawdź `ssh -G` z obu powłok (Git Bash i PowerShell), a gdy pod działa, także `python scripts/remote_gpu.py check`.
4. Gdy skrypt działa w Git Bash, złagodź w AGENTS.md §4.1 zdanie o PowerShellu i zapisz to w dzienniku decyzji jako zmianę pkt 1 D-089.
Na koniec `pytest` i `ruff check scripts tests/scripts`. Commit: "F3.14c: ...".
```

#### F3.14d — rozgrzewka `CheckpointBlock` i `max_len` w MHA i blokach (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F3.14d (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-455, K-473, K-474, D-086, D-095 oraz „Przegląd F3.14a-C”.
Zakres testów: tests/nn/layers/test_utility_layers.py, tests/nn/transformer/test_multihead_attention.py, test_blocks.py i test_transformer.py
(istniejących nie zmieniaj). Zakres naprawy: lunarlearn/nn/layers/checkpoint_block.py oraz w lunarlearn/nn/transformer/ multihead_attention.py,
encoder_block.py, decoder_block.py i transformer.py. `vit.py` nie zmieniaj (F3.19).

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. K-473: własna warstwa `BaseLayer` (`trainable=True`) owija `MultiHeadAttention(8, 2, keep_prob=0.5)`, zwraca pierwszy element jej wyniku
   i zapisuje wynik każdego wywołania. `CheckpointBlock` z tą warstwą w trybie treningu, trzy kroki forward + backward. W pierwszym kroku wynik
   przeliczenia w backward równa się wynikowi forwardu (te same maski dropoutu), a od drugiego kroku forward bloku wywołuje owijkę raz.
   Testy F3.9, F3.9N-C i F3.14a dla `CheckpointBlock` (leniwy, zagnieżdżony, bez wag) nadal przechodzą.
2. K-474: `MultiHeadAttention(12, 3, pos_mode="relative", max_len=v)` dla v = 0, −1 i 2.5 → `ValueError` z wartością już w konstruktorze.
   `max_len=None` i dodatnia liczba całkowita, także `np.int64`, działają jak w testach F3.14a.
3. `max_len` w blokach (D-095): `EncoderBlock(..., pos_mode="relative", max_len=6)` i `DecoderBlock(...)` z tym samym argumentem po pierwszym
   wywołaniu długości 2 mają w MHA uwagi własnej tabelę (H, 11). Uwaga krzyżowa `DecoderBlock` nie tworzy tabeli (D-085). `max_len=None` zostawia
   zakres z pierwszego wywołania (testy F3.11). `Transformer(..., pos_mode="relative", max_len=8)` w wariantach decoder-only i encoder-decoder:
   po wywołaniu długości 3 każda tabela uwagi własnej ma kształt (H, 15), a stan wczytany do nowego modelu daje ten sam wynik dla długości 3 i 8.
Kontrola czułości: rozgrzewka znowu tylko dla liści, rozgrzewka w każdym kroku, flaga rozgrzewki ustawiona już w `__init__`,
walidacja przepuszczająca 0, brak sprawdzenia typu (2.5), blok bez przekazania `max_len` do MHA, `DecoderBlock` przekazujący `max_len`
tylko do uwagi krzyżowej, `Transformer` bez przekazania `max_len` do bloków.
COMMIT 2 — naprawa. K-473: rozgrzewka tylko przy pierwszym forwardzie bloku (flaga w instancji), z warunkiem z F3.9N bez wymogu liścia:
`BaseLayer` z `trainable=True`, bez parametrów i bez `output_shape`. Po pierwszym forwardzie wagi istnieją, więc kontenery bez wag nie wymuszają
dalszych rozgrzewek. Popraw notatkę w docstringu `CheckpointBlock`. K-474: `ValueError` w `__init__`, gdy `max_len` nie jest `None` ani dodatnią
liczbą całkowitą, np. `ValueError(f"max_len must be a positive integer or None, got {max_len}")`, oraz opis w docstringu.
Usuń pustą linię między `keep_prob` i `max_len` w docstringu MHA. Bloki: `max_len=None` jako ostatni argument `EncoderBlock` i `DecoderBlock`
(kolejność argumentów pozycyjnych bez zmian), przekazywany do MHA uwagi własnej. `Transformer` przekazuje swoje `max_len` do bloków nazwanym
argumentem, więc w trybie relative tabela obejmuje odległości do ±(max_len − 1). Uzupełnij docstringi trzech klas. Zmiana publicznego API
jest przyjęta w D-095. Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`.
```

#### F3.15 — warstwy rekurencyjne (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.15 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/layers/rnncell.py, lstmcell.py, grucell.py, recurrent_base.py, rnn.py, lstm.py, gru.py, convlstm_cell.py i convlstm.py oraz
`RecurrentDropout` z core/tensor/utils.py → tests/nn/layers/test_recurrent.py i test_convlstm.py.
Wyrocznia: `torch.nn.RNN`, `LSTM` i ich komórki. Uważaj na kolejność bramek przy kopiowaniu wag. GRU biblioteki różni się od PyTorcha: reset działa
przed mnożeniem przez wagę, a bramka z ma odwrotne znaczenie. Wyrocznią dla GRU i ConvLSTM jest wzór z docstringa zapisany w torch.
Przeczytaj w docs/STATUS.md D-061, D-062, K-060, K-061, K-265, K-296, K-351 i K-369–K-372. Po odsłonięciu komórki, sekwencje i tryb stateful
zgadzały się w sondzie F2.9 z wyrocznią.

1. K-296: komórka użyta samodzielnie inicjalizuje wagi w pierwszym forwardzie.
2. K-061: `RNN`, `LSTM` i `GRU` powstają z domyślnymi argumentami, także z `bias=False` i `forget_bias`.
3. Sekwencja (N, T, d): wyjścia i gradienty wszystkich parametrów oraz wejścia po 6 krokach, jedna i dwie warstwy, jeśli klasa to obsługuje.
4. K-369: stan początkowy podany jawnie, dla `LSTM` jako `(h, c)`, i zwracany stan końcowy. Podział sekwencji na dwie części ze stanem przekazanym
   dalej daje ten sam wynik co jedno wywołanie. Tryb stateful i jego reset.
5. K-370: po forwardzie `state_dict()` nie zawiera pamięci wejść i stanów, a warstwa nie trzyma tensorów z poprzedniej partii (`weakref`, bez `gc`).
   Sprawdzaj po `backward` albo w `no_grad()`, żeby wynik nie zależał od K-421 (wstęp „Faza F3”).
6. K-371 i K-351: `RecurrentDropout` ma jedną maskę na całą sekwencję. `keep_prob` spoza (0, 1] → `ValueError`. Maska i współczynnik są w float16
   tylko w aktywnym `autocast` (D-062).
7. K-372: `activation` w `LSTMCell` i `GRUCell` ma wpływ na wynik albo argument nie istnieje. Przyjmij docstring jako kontrakt.
8. K-265: odchylenie He i LeCun macierzy wejściowej zgodne ze wzorem dla `n_in` wyraźnie różnego od `hs`.
9. `ConvLSTMCell` i `ConvLSTM` powstają z domyślnym inicjalizatorem (K-060), wartości i gradienty jak wzór, jądro 3 i dwa rozmiary obrazu.
10. Marker `slow`: zadanie z pamięcią, np. suma dwóch oznaczonych elementów sekwencji, strata wyraźnie spada dla LSTM i GRU. Marker `gpu`:
    forward, gradienty i `autocast`.
Kontrola czułości: zamienione bramki LSTM, brak biasu zapominania, stan z poprzedniej partii, ucięty gradient przez c, maska losowana w każdym kroku,
zły układ wag w fanie.
```

#### F3.15N — naprawa warstw rekurencyjnych

**Agent · effort:** Codex · high

```text
Zadanie F3.15N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-061, K-296, K-369, K-370, K-371 i K-372 oraz resztę K-060 (ConvLSTM), K-265 (komórki) i K-351 (`RecurrentDropout`), a także wszystkie
xfaile dodane w F3.15. Zakres zmian: pliki z promptu F3.15.
- K-061: klasy przekazują `bias` i `forget_bias` do swojej komórki, a nie do `RecurrentBase`.
- K-296: `initialize` w forwardzie komórki, gdy brak wag.
- K-265: macierz wejściowa ma układ `(n_in, hs)`, a inicjalizator oczekuje `(out, in)`. Zainicjalizuj `(hs, n_in)` i transponuj, jak `Dense`.
- K-369: stan `LSTM` to para, więc `RecurrentBase` nie może zakładać jednego tensora.
- K-370: nie trzymaj `x_cache` i `h_cache` poza forwardem.
- K-351: o typie maski decyduje aktywny `autocast`, a nie flaga.
W opisie commita wyjaśnij różnicę między GRU biblioteki i PyTorcha, bo czytelnik będzie porównywał wagi.
```

##### F3.15N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.15 (testy) i F3.15N (naprawa) na gałęzi rework: warstwy rekurencyjne i ConvLSTM. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.15:"` i `git log --oneline --grep="^F3.15N:"`.

Oprócz punktów szablonu sprawdź:
1. Porównaj z PyTorchem RNN i LSTM, a GRU ze wzorem, dla losowych rozmiarów i 20 kroków czasu. Potem 20 kroków Adama, na CPU i GPU.
2. Sprawdź tryb stateful między partiami o różnej wielkości, po `eval()` i po wczytaniu stanu.
3. Czy pamięć GPU nie rośnie po kolejnych krokach długiej sekwencji?
4. Czy docstring GRU opisuje wzór, który naprawdę liczy kod?
```

#### F3.15a — stan warstw rekurencyjnych i kopie wag (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.15a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-477, K-478, K-479, D-061, D-062, D-098 oraz „Przegląd F3.15N-C”.
Zakres testów: tests/nn/layers/test_recurrent.py i test_convlstm.py (istniejących nie zmieniaj). Zakres naprawy: w lunarlearn/nn/layers/
recurrent_base.py, rnncell.py, lstmcell.py, grucell.py, rnn.py, lstm.py, gru.py, convlstm.py i convlstm_cell.py. `conv_nd.py`, `base_layer.py`
i `core/tensor/parameter.py` nie zmieniaj.

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. K-477: RNN, LSTM, GRU i ConvLSTM ze `stateful=True` po forwardzie: `state_dict()` nie zawiera `h_state` ani `c_state`. Stan warstwy, która
   pracowała z partią 2, wczytany do używanej warstwy stateful z partią 5 nie zgłasza błędu i nie zmienia jej zapisanego stanu: następny forward
   z partią 5 kontynuuje jej własny stan (wyrocznia torch). Starszy stan z kluczem `h_state` (zbuduj go ręcznie) wczytany do świeżej warstwy
   nie zostaje w `_pending_state` i nie wraca w kolejnym `state_dict()`.
2. K-478: zapisany stan partii 1 przy wejściu partii 3 oraz partii 2 przy 3, także po `reset_state(2)`, a także jawny `initial_state` o złej partii
   albo szerokości (dla LSTM osobno zły h i zły c) → `ValueError` z oboma kształtami. ConvLSTM: zmiana partii albo H, W przy zapisanym stanie
   → `ValueError`. Bez `stateful` zmiana partii między wywołaniami działa jak dziś.
3. K-479: w jednym forwardzie `RNN`, `LSTM` i `GRU` (T = 6, także z `return_state` i `recurrent_keep_prob`) `Parameter.to_compute` jest wołane
   raz na parametr (licznik przez `monkeypatch`), również na GPU w `autocast` (marker `gpu`). Zmiana wag między dwoma forwardami (krok `Adam`)
   daje wynik jak torch z nowymi wagami. Komórka użyta samodzielnie (`cell(x, state)`) daje ten sam wynik co dziś.
Kontrola czułości: `h_state` znowu w `state_dict`, stan odłożony do `_pending_state`, brak kontroli kształtu, kontrola tylko h w LSTM, kontrola
pominięta dla jawnego stanu, ConvLSTM bez kontroli H i W, `to_compute` w każdym kroku, wagi do obliczeń zapamiętane między forwardami.

COMMIT 2 — naprawa.
- K-477: `RecurrentBase` i `ConvLSTM` pomijają `h_state` i `c_state` przy zapisie i wczytaniu stanu (np. nadpisane `_named_state_items`
  albo `state_dict` i `load_state_dict`). Zapisany stan zeruje tylko `reset_state()`. Opisz to w docstringach (D-098).
- K-478: kontrola w `forward` przed pętlą. Stan (h, a w LSTM także c) ma kształt (batch, hidden_size), w ConvLSTM (B, hidden_channels, H, W).
  Komunikat podaje oczekiwany i otrzymany kształt, a przy stanie zapisanym wskazuje `reset_state()`, np. `ValueError(f"stored state has shape
  {got}, but the input needs {expected}; call reset_state() before changing the batch size")`. Warstwa nie zeruje stanu sama (D-098).
- K-479: komórki RNN, LSTM i GRU liczą wagi do obliczeń (`to_compute`) w jednej metodzie i mają wewnętrzny krok, który je przyjmuje.
  `forward` komórki woła obie, a `RecurrentBase.forward` liczy wagi raz przed pętlą, po leniwej inicjalizacji komórki. Publiczne podpisy
  bez zmian. ConvLSTM zostaje przy kopii w każdym kroku (D-098).
- Docstringi: wzory `RNNCell` i `GRUCell` z dwoma biasami (`bxh + bhh`, `bz_ih + bz_hh` itd.) i nazwami parametrów, w GRU uwaga, że PyTorch
  liczy `r * (h @ Uh + b_hh)` i waży przez z poprzedni stan. Docstring klasy `ConvLSTMCell` oraz wzór z kolejnością bramek i, f, o, g w `ConvLSTM`.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`.
```

##### F3.15a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.15a (testy i naprawa w dwóch commitach) na gałęzi rework: stan warstw rekurencyjnych i kopie wag. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.15a:"`.

Oprócz punktów szablonu sprawdź:
1. Pamięć GPU trzymaną przez graf na krok dla LSTM 256 → 256, N = 8, T = 50 i 100, z `autocast` i bez. Przed naprawą 2,26 MB na krok („Przegląd F3.15N-C”).
2. Zgodność z torch dla 20 kroków czasu i 20 kroków Adama na CPU i GPU, jak w F3.15N-C, oraz testy `slow` uczenia LSTM i GRU.
3. Czy stan stateful zostaje poza `state_dict` także w `Sequential` z warstwą rekurencyjną i czy taki model wczytuje się przy innej partii.
4. Czy komunikaty błędów kształtu podają oba kształty i wskazują `reset_state()`?
```

#### F3.16 — pozostałe straty i `GANLoss` (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F3.16 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6.
Zakres testów: tests/nn/loss/test_loss.py i tests/nn/gans/test_ganloss.py. Zakres naprawy: lunarlearn/nn/loss/loss.py, nn/loss/__init__.py
i nn/gans/ganloss.py. `YOLOLoss` należy do F7, a kary gradientowe i `GAN.step` (K-255, K-256) też.
Przeczytaj w docs/STATUS.md K-231 i K-373. Wartości Huber, KL, MAE, Cosine, Dice i BCEDice zgadzały się w sondzie F2.9 z wyrocznią.
Wyrocznia: `F.huber_loss`, `F.kl_div`, `F.l1_loss`, `F.cosine_embedding_loss` lub `F.cosine_similarity`, `F.triplet_margin_loss`, a dla Focal, Dice,
IoU i strat GAN wzory z publikacji w torch.

COMMIT 1 — testy. Dla każdej straty: wartość, gradient predykcji, wszystkie argumenty konstruktora i redukcje, partia o wielkości 1, przypadki
brzegowe (próg Hubera, zerowy wektor w Cosine, pusta maska w Dice, skrajne logity w Focal). K-231: `Focal()` i `GANLoss()` dziś nie powstają.
`GANLoss` we wszystkich trybach osobno dla generatora i dyskryminatora. Dodaj stratę trójkową z parą identycznych embeddingów: gradient bez NaN.
K-373: `IoU` importuje się z `lunarlearn.nn.loss`. Marker `gpu`: każda strata w `autocast` zwraca float32.
Kontrola czułości: suma zamiast średniej, zły próg Hubera, zamienione argumenty KL, brak marginesu, gamma pominięta w gradiencie, zamienione etykiety w GAN.

COMMIT 2 — naprawa K-231 i K-373.
- K-231: `BaseLoss` nie ma konstruktora z `trainable`, więc wywołaj `super().__init__()` bez argumentów.
- K-373: popraw docstringi (MAE, KL, Triplet, Focal) tak, żeby opisywały to, co liczy kod i potwierdziły testy. Dopisz brakujące docstringi
  i eksport `IoU`.
```

##### F3.16-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.16 (testy i naprawa w dwóch commitach) na gałęzi rework: pozostałe straty i `GANLoss`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.16:"`.

Oprócz punktów szablonu sprawdź:
1. Porównaj losowe wejścia z PyTorchem lub wzorem dla każdej straty, wartość i gradient, w tym float16 na GPU i skrajne logity.
2. Czy docstringi podają wzory, które naprawdę liczy kod: znormalizowana odległość w Triplet, epsilon w KL, postać celów w Focal?
3. Czy żadna ze strat nie daje NaN dla jednej próbki, pustej klasy i identycznych wektorów?
```

#### F3.17 — ResBlocki (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.17 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/resblocks/ → tests/nn/resblocks/test_resblocks.py. Wyrocznia: bloki złożone z tych samych warstw torch i tych samych wag, według
publikacji: ResNet v1 (Basic, Bottleneck), v2 (PreAct), ResNeXt, SE-ResNet, Wide ResNet.
Przeczytaj w docs/STATUS.md D-062, D-071, K-304, K-351 i K-401.

1. Każdy blok: forward i gradienty wszystkich parametrów dla `strides` 1 i 2, z równą i różną liczbą kanałów, w treningu i ewaluacji.
2. K-401: `BottleneckResBlock(filters, expansion=4)` zwraca `filters·4` kanałów. `shortcut` z konwolucją 1×1 ma normalizację, jak w ResNet.
3. K-304: dla każdego bloku ze `shortcut` stan wczytany przed pierwszym forwardem zostaje zastosowany także w `shortcut`.
4. K-351: bez aktywnego `autocast` wynik i obliczenia zachowują float32 przy włączonej fladze `MIXED_PRECISION` (D-062).
5. `norm_layer=None` i inna normalizacja (GroupNorm), `activation` podana nazwą i jako obiekt, `use_shortcut=False`.
6. Marker `slow`: mała sieć z dwoma blokami przeucza jedną partię. Marker `gpu`: forward, gradienty i `autocast`.
Kontrola czułości: stride w złej konwolucji, aktywacja przed dodaniem skrótu, brak normy w `shortcut`, zła liczba grup w ResNeXt, sigmoid SE pominięty,
kolejność warstw PreAct.
```

#### F3.17N — naprawa ResBlocków

**Agent · effort:** Codex · high

```text
Zadanie F3.17N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-401 oraz części K-304 i K-351 dotyczące nn/resblocks/, a także wszystkie xfaile dodane w F3.17. Zakres zmian: lunarlearn/nn/resblocks/.
- K-401: nie nadpisuj `expansion` po konstruktorze bazowym. `shortcut` to konwolucja 1×1 i normalizacja.
- K-304: po utworzeniu `shortcut` zastosuj odłożony stan (`apply_pending_state_if_any`), jednakowo w całej rodzinie. `RegNetBlock` naprawi F7.
- K-351: o typie obliczeń decyduje aktywny `autocast`. Najprościej usunąć ręczne rzutowanie i zostawić je operacjom.
W opisie commita wyjaśnij, dlaczego brak normy w skrócie zmienia skalę sumy.
```

##### F3.17N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.17 (testy) i F3.17N (naprawa) na gałęzi rework: ResBlocki. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.17:"` i `git log --oneline --grep="^F3.17N:"`.

Oprócz punktów szablonu sprawdź:
1. Zbuduj w torch każdy blok i porównaj 10 kroków SGD z tych samych wag, w treningu i ewaluacji, także na GPU.
2. Czy liczba parametrów bloków zgadza się z publikacjami i torchvision (ResNet-18 i ResNet-50 w przeliczeniu na blok)?
3. Czy wczytanie stanu przed pierwszym forwardem działa także w `Sequential` z kilkoma blokami?
```

#### F3.17a — ResBlocki według publikacji (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.17a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-483–K-489, D-062, D-101 oraz „Przegląd F3.17N-C”.
Zakres testów: tests/nn/resblocks/test_resblocks.py. D-101 pozwala zmienić w nim wyrocznię `_reference` i pomocnika `_check` tylko tam, gdzie
zmienia się forma bloku (PreAct, Wide, Bottleneck, bias konwolucji), oraz liczbę norm w `test_restore_sequential`. Pozostałych asercji nie zmieniaj.
Zakres naprawy: lunarlearn/nn/resblocks/. `train/models/vision/` nie zmieniaj (F7).

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. K-484: PreAct z projekcją. Skrót to konwolucja 1×1 bez normy na relu(norm1(x)), a skrót tożsamościowy dostaje x (He i in. 2016, dodatek).
   Przy `norm_layer=None` projekcja dostaje act(x). Bez aktywacji po sumie.
2. K-485: WideResBlock jak WRN (Zagoruyko i Komodakis 2016, funkcja `block` w kodzie referencyjnym): norm-act-conv dwa razy, projekcja 1×1
   bez normy na wyjściu pierwszej normy i aktywacji, skrót tożsamościowy na x, bez aktywacji po sumie.
3. K-489: Bottleneck ze stride w 3×3, jak torchvision v1.5. ResNeXt bez zmian (stride w grupowanej 3×3).
4. K-486: przy podanej normie konwolucje bloku i projekcji nie mają biasu (`b is None`), a przy `norm_layer=None` mają.
5. Liczba parametrów (`count_parameters()` po pierwszym forwardzie) równa wartościom z torchvision i publikacji, liczonym w teście wzorem:
   ResNet-18 `layer1[0]` 73 984 i `layer2[0]` 230 144, ResNet-50 `layer1[0]` 75 008, `layer1[1]` 70 400 i `layer4[0]` 6 039 552,
   ResNeXt-50 32×4d `layer1[0]` (64 → 256) 63 488 z domyślnym `bottleneck_ratio`, PreAct (64 → 128, stride 2) 229 760, WRN-28-10 `conv2[0]`
   (16 → 160) 256 352, SE (C = 64, r = 16, z biasami `Dense`) 74 564. Całe ResNet-18 i ResNet-50 złożone z bloków, z łodygą i `fc`
   liczonymi wzorem: 11 689 512 i 25 557 032 (torchvision).
6. K-487: `ResNeXtBlock(256)` ma szerokość wewnętrzną 128, a `ResNeXtBlock(64)` działa z domyślnym `groups=32`.
7. K-488: `ValueError` w konstruktorze dla `filters`, `strides`, `expansion`, `widen_factor`, `bottleneck_ratio` i `reduction` < 1 albo innego
   typu niż int, dla `filters // reduction` = 0 w SE i dla szerokości wewnętrznej ResNeXt niepodzielnej przez `groups`. Przy `use_shortcut=False`
   blok nie ma parametrów projekcji, a wszystkie jego parametry dostają gradient.
Kontrola czułości: projekcja PreAct na surowym x, norma w projekcji PreAct albo Wide, Wide z post-activation, aktywacja po sumie w Wide, stride
Bottleneck w pierwszej 1×1, bias przy normie, brak biasu bez normy, `bottleneck_ratio=4`, brak walidacji `reduction`, projekcja przy `use_shortcut=False`.

COMMIT 2 — naprawa.
- K-484, K-485: PreAct i Wide liczą relu(norm1(x)) raz i podają to projekcji (bez normy) i pierwszej konwolucji. Bloki post-activation (Basic,
  Bottleneck, ResNeXt, SE) zostają przy projekcji z normą. Wspólne `_make_shortcut` dostaje parametr albo atrybut klasy, który wyłącza normę,
  zamiast kopii w każdej klasie. Wide nie dostaje argumentu dropoutu (D-101). Docstringi z wzorem bloku i źródłem.
- K-489: stride w `conv2` (3×3), docstring „ResNet v1.5 (torchvision)”.
- K-486: konwolucje bloku i projekcji mają `bias=norm_layer is None`.
- K-487: domyślne `bottleneck_ratio=2` (zmiana API według D-101), docstring z przykładem ResNeXt-50 32×4d.
- K-488: walidacja w `__init__` z czytelnym `ValueError`. Projekcji nie buduj, gdy `use_shortcut` jest fałszywe.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`.
```

##### F3.17a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.17a (testy i naprawa w dwóch commitach) na gałęzi rework: ResBlocki według publikacji (D-101). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.17a:"`.

Oprócz punktów szablonu sprawdź:
1. Czy zmiany w `_reference` i `_check` z commita testów ograniczają się do form zmienionych przez D-101, a reszta asercji została?
2. 10 kroków SGD względem niezależnych modułów torch dla sześciu bloków, w treningu i ewaluacji, na CPU i GPU, jak w „Przegląd F3.17N-C”.
3. Liczbę parametrów całych ResNet-18, ResNet-50 i ResNeXt-50 32×4d złożonych z bloków wobec torchvision (11 689 512, 25 557 032, 25 028 904).
4. Czy `train/models/vision/resnet.py` korzysta z bloków zgodnie z nowymi domyślnymi wartościami? Rozbieżności zapisz jako K dla F7, nie naprawiaj.
```

#### F3.18 — Inception i DeepSupervision (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.18 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/inception/ i nn/deepsupervision/ → tests/nn/inception/test_inception.py i tests/nn/deepsupervision/test_deepsupervision.py.
Wyrocznia: gałęzie złożone w torch z tych samych wag i połączone `torch.cat` oraz ręcznie policzona suma strat pomocniczych.
Przeczytaj w docs/STATUS.md D-061, K-402 i K-403.

1. `Inception` i `InceptionV1Block`: forward, gradienty każdej gałęzi, liczba kanałów wyjścia, `padding="same"` dla różnych jąder.
2. K-402: `InceptionV2Block`, `InceptionResNetBlock` i `InceptionResNeXtBlock` powstają z domyślnymi argumentami. Forward i gradienty jak w torch,
   także projekcja i skala skrótu.
3. K-403, `DeepSupervision`: wywołanie działa, strata = `global_weight`·Σ waga·strata głowicy, osobno dla poziomu podanego nazwą i indeksem.
   Parametry głowic trafiają do optymalizatora i zmieniają się w treningu. Harmonogram wagi działa.
4. `DeepSupervision` w `Trainer`: parametry modelu i głowic po dwóch krokach jak w niezależnej pętli w torch, także z akumulacją i clippingiem.
   Dziś `Trainer` nie zna parametrów głowic.
5. `state_dict` i `train`/`eval` obejmują głowice. Marker `slow`: przeuczenie partii. Marker `gpu`: forward i gradienty.
Kontrola czułości: pominięta gałąź, zła oś łączenia, pominięte `global_weight`, waga głowicy użyta dwa razy, głowica w trybie ewaluacji.
```

#### F3.18N — naprawa Inception i DeepSupervision

**Agent · effort:** Codex · high

```text
Zadanie F3.18N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-402, K-403 i K-495–K-497 oraz wszystkie xfaile dodane w F3.18. Markery xfail wskazują tylko pierwsze błędy K-402 i K-403.
K-495–K-497 F3.18 znalazło za nimi na kopii poza repo (Z-102). Bez nich xfaile się nie zaświecą.
Zakres zmian: lunarlearn/nn/inception/, nn/deepsupervision/ i train/trainer.py (tylko obsługa głowic i rejestracja ich harmonogramów).
train/scheduler_manager/ bez zmian.
- K-402: `Inception.__init__` przyjmuje gałęzie jako `*branches`. Wywołaj `super().__init__()` przed ustawieniem atrybutów.
- K-495: `InceptionV2Block`, `InceptionResNetBlock` i `InceptionResNeXtBlock` przekazują do `_make_conv_layers` `norm_layer` i `activation`
  z konstruktora (domyślnie BatchNorm2D i ReLU, jak `InceptionV1Block`).
- K-496: `InceptionResNetBlock` i `InceptionResNeXtBlock` przy innej liczbie kanałów wejścia i wyjścia rzutują skrót konwolucją 1×1, przy zgodnej
  skrót to x. Wynik: activation(skrót + scale·cat(gałęzie)), jak wyrocznia F3.18.
- K-403: `AuxiliaryClassifier` i `DeepSupervision` mają dziedziczyć po `Module`, wtedy głowice mają `parameters()`, `state_dict` i tryby. `Trainer`
  przekazuje do optymalizatora parametry modelu i głowic. Zastosuj `global_weight`.
- K-497: `deep_supervision` przypisuje się po konstruktorze `Trainer`, a ten zbiera harmonogramy w konstruktorze. `Trainer` rejestruje harmonogram
  każdej głowicy i `global_scheduler` po przypisaniu `deep_supervision` (np. na początku `train`) przez `SchedulerManager.register`, który pomija
  już zarejestrowane obiekty. Test: `test_trainer_schedules` (waga głowicy 0,125, `global_weight` 0,2 po dwóch epokach).
Jeśli rejestracja wymaga zmiany `SchedulerManager`, zatrzymaj się i opisz warianty.
```

##### F3.18N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.18 (testy) i F3.18N (naprawa) na gałęzi rework: Inception i DeepSupervision. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.18:"` i `git log --oneline --grep="^F3.18N:"`.

Oprócz punktów szablonu sprawdź:
1. Porównaj z torch trening modelu z dwiema głowicami przez 10 kroków, z AMP na GPU i bez.
2. Czy głowica użyta także w modelu głównym jest aktualizowana raz?
3. Czy `Trainer` bez `deep_supervision` działa dokładnie tak jak przed zmianą?
4. Czy liczby kanałów i kolejność warstw w blokach zgadzają się z publikacjami, a odstępstwa opisuje docstring?
5. K-495–K-497 (Z-102): opcje gałęzi i projekcja skrótu we wszystkich trzech blokach, harmonogramy głowic i `global_scheduler` rejestrowane raz,
   także przy kolejnym `train`, oraz `train/scheduler_manager/` bez zmian.
```

#### F3.18a — Inception według publikacji (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.18a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-496, K-498–K-501, D-061, D-101, D-102 oraz „Przegląd F3.18N-C”.
Zakres testów: tests/nn/inception/test_inception.py i tests/nn/deepsupervision/test_deepsupervision.py. D-102 pozwala zmienić w test_inception.py
wyrocznię `_reference` tylko dla formy bloków rezydualnych i domyślnego biasu oraz dodać `norm_layer=None` w `test_settings`. Pozostałych asercji
nie zmieniaj. Zakres naprawy: lunarlearn/nn/inception/ i nn/deepsupervision/auxiliary_classifier.py. `train/models/vision/` nie zmieniaj (F7).

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. K-499 (D-102 a): `InceptionResNetBlock` i `InceptionResNeXtBlock` liczą activation(x + scale·expand(cat(gałęzie))), gdzie expand to konwolucja
   1×1 z biasem, bez normy i aktywacji, z sumy szerokości gałęzi do C wejścia (Szegedy i in. 2017, Inception-ResNet-A). Wyjście ma C wejścia,
   także gdy suma szerokości jest inna (np. C = 3 i C = suma). Parametry bloku to dokładnie gałęzie i expand, bez projekcji skrótu.
   Forward i gradienty wszystkich parametrów jak w torch, dwa rozmiary partii i przestrzeni. Przy zerowych wagach expand, ujemnym biasie
   i `activation=None` wynik jest mniejszy od x (residuum może być ujemne).
2. Stan: `state_dict()` bloku rezydualnego po pierwszym forwardzie wczytany do nowego bloku przed jego pierwszym forwardem daje ten sam wynik.
   `count_parameters()` po pierwszym forwardzie równa się wzorowi.
3. K-500 (D-102 b): we wszystkich czterech blokach przy podanej normie konwolucje gałęzi nie mają biasu (`b is None`), a przy `norm_layer=None` mają.
   `InceptionV1Block` z jawnym `bias=True` przy normie ma bias, a z `bias=False` bez normy go nie ma. expand zawsze ma bias.
4. Liczba parametrów `InceptionV1Block(64, 96, 128, 16, 32, 32)` (GoogLeNet 3a) dla 192 kanałów wejścia, liczona w teście wzorem: 164 064
   z BatchNorm2D i 163 696 przy `norm_layer=None`. Wyjście ma 256 kanałów.
5. K-501 (D-102 c): `AuxiliaryClassifier` zbudowany w float64 na CPU, użyty po `set_dtype("float32")`, daje stratę float32. Test z markerem `gpu`:
   zbudowany na CPU, użyty po `use_gpu()`, daje stratę na GPU w float32. `FixedStep` na atrybucie `weight` działa jak dotąd.
Kontrola czułości: aktywacja albo norma w expand, skala przed expand (inny wynik przez bias), projekcja skrótu zostawiona obok expand, bias przy normie,
`bias=None` w V1 traktowane jak True, waga głowicy jako tablica z typem z konstrukcji.

COMMIT 2 — naprawa.
- K-499: `_ResidualInception` tworzy expand w `initialize(input_shape)` przy pierwszym forwardzie (Conv2D(C wejścia, 1), bez normy i aktywacji).
  Wrapper `initialize` z `BaseLayer` stosuje stan wczytany wcześniej. Atrybut `shortcut` i projekcja znikają. Gałęzie bez zmian.
- K-500: konwolucje gałęzi `bias=norm_layer is None`. `InceptionV1Block(bias=None)` jako domyślna wartość oznacza tę regułę (zmiana API, D-102).
- K-501: `self.weight = float(weight)`.
- K-498: docstringi `Inception`, czterech bloków i `_ResidualInception` w formacie NumPy-style (`Parameters`, `Attributes`) z wzorem, kształtami,
  źródłem (GoogLeNet 2015, „Rethinking the Inception Architecture” 2016, Inception-v4/Inception-ResNet 2017) i odstępstwami: BatchNorm domyślnie w V1,
  pary 1×3/3×1 i 1×5/5×1 oraz max pool w V2, gałąź 5×5 w Inception-ResNet, InceptionResNeXt bez publikacji, podzielność szerokości 3×3 przez `cardinality`.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`.
```

##### F3.18a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.18a (testy i naprawa w dwóch commitach) na gałęzi rework: Inception według publikacji (D-102). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.18a:"`.

Oprócz punktów szablonu sprawdź:
1. Czy zmiany w `_reference` i `test_settings` z commita testów ograniczają się do form zmienionych przez D-102, a reszta asercji została?
2. Inception-ResNet-A z Inception-ResNet-v2 (Szegedy i in. 2017, rys. 16) złożony w torch z tych samych wag, z gałęzią 1×1 → 5×5 bloku w miejscu 1×1 → 3×3 → 3×3:
   wynik, gradienty i 10 kroków SGD, w treningu i ewaluacji, na CPU i GPU.
3. Liczbę parametrów całego GoogLeNet z `train/models/vision/googlenet.py` po zmianie biasu. Rozbieżności z torchvision zapisz jako K dla F7, nie naprawiaj.
4. Czy docstringi opisują wszystkie odstępstwa od publikacji wymienione w D-102 i K-498?
```

#### F3.19 — ViT, Swin, WindowAttention (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.19 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/transformer/vit.py, swin_block.py, swin_transformer.py, attention/window_attention.py i pomocniki okien w utils/
→ tests/nn/transformer/test_vit.py i test_swin.py. `PatchMerging` jako warstwę sprawdziło F3.9, tu tylko w składzie Swin.
Wyrocznia: małe modele złożone w torch z tych samych wag według publikacji o ViT i Swin.
Przeczytaj w docs/STATUS.md D-061, D-073, K-035, K-415 i K-416 (K-366 dla kodowań pozycji i łatek naprawiło F3.9N).

1. K-415: `VisionTransformer` z dwoma blokami. Forward, gradienty, token klasy, destylacja, dwa rozmiary partii, wczytanie stanu.
2. Pomocniki: podział na okna i złożenie z powrotem dają wejście. Indeks pozycji względnych w oknie M×M ma wartości 0…(2M−1)²−1, zgodne ze wzorem.
   Maska przesuniętego okna oddziela regiony, które nie sąsiadowały przed przesunięciem.
3. K-416, `WindowAttention`: forward i gradienty jak referencja, z odchyleniem względnym i maską.
4. K-416, `SwinBlock`: przesunięcie 0 i M//2. Dla zerowych wag uwagi blok jest tożsamością z MLP. `shift_size` zmienia się co blok, a nie co etap,
   `mlp_ratio` ma wpływ na rozmiar MLP.
5. `SwinTransformer` z dwoma małymi etapami: kształty po każdym etapie, forward i gradienty.
6. K-035: zmiana listy `depths` lub `num_heads` w jednej instancji nie zmienia domyślnych wartości następnej.
7. Marker `slow`: mały ViT i mały Swin przeuczają jedną partię. Marker `gpu`: forward, gradienty i `autocast`.
Swin zawiera błędy, które zasłaniają następne. Doprowadź tymczasową kopię do zgodności z referencją, a każdy znaleziony błąd zapisz jako osobne K.
Kontrola czułości: brak odwrotnego przesunięcia, maska pominięta, zła transpozycja przy składaniu okien, transponowany indeks względny, brak kodowania pozycji w ViT.
```

#### F3.19N — naprawa ViT i Swin

**Agent · effort:** Codex · high

```text
Zadanie F3.19N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-035 w nn/transformer/swin_transformer.py, K-415, K-416 i K dopisane w F3.19 oraz wszystkie xfaile dodane w F3.19.
Zakres zmian: lunarlearn/nn/transformer/vit.py, swin_block.py, swin_transformer.py, attention/window_attention.py i utils/. Modele w train/models/vision/
(druga część K-035) zostają dla F7.
- K-415: `EncoderBlock` zwraca krotkę, więc zwykła lista modułów nie wystarczy. Przejdź po blokach jak w `Transformer.encoder`.
- K-416: kod używa metod PyTorcha, których `Tensor` nie ma (`permute`, `unsqueeze`, `roll(shifts=)`), i ignoruje wyniki `reshape`. Użyj operacji z `ops`,
  w stylu naprawionego `MultiHeadAttention` z F3.10.
- K-035: domyślne krotki albo `None` i kopia w konstruktorze.
Jeśli naprawa Swin wymaga przebudowy klas, zatrzymaj się po ViT i `WindowAttention` i zgłoś podział zadania.
```

##### F3.19N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.19 (testy) i F3.19N (naprawa) na gałęzi rework: ViT, Swin i WindowAttention. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.19:"` i `git log --oneline --grep="^F3.19N:"`.

Oprócz punktów szablonu sprawdź:
1. Napisz niezależną referencję Swin w torch (dwa etapy, okno 4) i porównaj forward oraz gradienty wszystkich parametrów, na CPU i GPU.
2. Czy maska przesuniętego okna zgadza się z referencją dla H ≠ W?
3. Czy ViT działa dla dwóch rozmiarów obrazu, a jeśli nie, to czy błąd jest czytelny?
4. Czy te same pomocniki w train/models/vision/swin.py mają te same błędy? Zapisz je dla F7.
```

#### F3.19a — rozmiar wejścia w ViT i Swin (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.19a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-521–K-524, K-526, D-104, D-105 oraz „Przegląd F3.19N-C”.
Zakres testów: tests/nn/transformer/test_swin.py i test_vit.py. D-105 pozwala zmienić w `test_vit` tylko drugie wywołanie (dziś obraz 4×4 przy
`img_size=6` we wszystkich trybach) zgodnie z pkt 3. Pozostałych asercji nie zmieniaj. Zakres naprawy: lunarlearn/nn/transformer/swin_block.py,
swin_transformer.py, vit.py i attention/window_attention.py. `train/models/vision/` nie zmieniaj (F7, D-106).

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. K-522 (D-105 b): blok z `shift_size > 0` nie przesuwa okien i nie używa maski, gdy min(H, W) <= window_size, jak `SwinTransformerBlock`
   w microsoft/Swin-Transformer. Atrybut `shift_size` się nie zmienia. `SwinTransformer(patch_size=2, embed_dim=8, depths=(2, 2), num_heads=(2, 4),
   window_size=4, mlp_ratio=1.5, n_classes=3)` na obrazach 16×16 i 16×32 (siatki 8×8 → 4×4 i 8×16 → 4×8): wynik, gradient wejścia i gradienty
   wszystkich parametrów jak w referencji `_window_block` z przeglądu, z przesunięciem 2 w etapie 1 i 0 w obu blokach etapu 2, partie 2 i 1, CPU i GPU.
   Ten sam `SwinBlock(8, 2, 4, 2)` na siatce 4×8 daje wynik bloku bez przesunięcia.
2. K-523 (D-105 b): siatka etapu, której bok nie dzieli się przez okno albo jest od niego mniejszy, daje `ValueError` z siatką i `window_size`
   zamiast błędu NumPy: obraz 12×12 przy łatce 2 i oknie 4 (siatka 6×6) oraz 8×8 przy oknie 4 (etap 2 ma siatkę 2×2). `SwinBlock` z L ≠ H·W
   też daje `ValueError`.
3. K-524 (D-105 a): `VisionTransformer` w trybach `learnable` i `sinusoidal` dla obrazu innego niż `img_size`×`img_size` (4×4, 6×4 i 8×8 przy
   `img_size=6`) daje `ValueError` z rozmiarem obrazu i `img_size`. Tryby `none`, `rotary` i `alibi` dla obrazów 4×4 i 8×8 dają wynik i gradienty
   jak `_reference`. W `test_vit` drugie wywołanie dla trybów z tabelą ma ten sam bok 6 i inną liczbę próbek, a dla pozostałych bok 4.
4. K-526 (D-105 c): `relative_bias_table` po inicjalizacji `WindowAttention(64, 8, 7)` ma średnią bliską 0 i odchylenie standardowe w przedziale
   (0,018; 0,022) przy stałym seedzie.
Kontrola czułości: przesunięcie zostawione przy min(H, W) == window_size, przesunięcie zerowane osobno dla każdej osi (wariant torchvision),
kontrola podzielności usunięta, kontrola rozmiaru ViT tylko dla `learnable`, tabela odchyleń z N(0, 1).

COMMIT 2 — naprawa.
- K-522: `SwinBlock.forward` liczy przesunięcie w miejscu użycia: 0, gdy min(H, W) <= window_size, w przeciwnym razie `shift_size`.
  Okno się nie zmienia (tabela odchyleń ma rozmiar okna, a wagi zostają po zmianie rozdzielczości, K-521).
- K-523: `SwinBlock.forward` sprawdza L == H·W oraz H % window_size == 0 i W % window_size == 0. Komunikat podaje siatkę, okno i radę (rozmiar
  obrazu, przy którym każdy etap ma całe okna).
- K-524: `VisionTransformer` zapisuje `img_size` i `pos_mode`. Dla `learnable` i `sinusoidal` sprawdza rozmiar obrazu przed łatkami.
- K-526: `relative_bias_table` z N(0, 0,02²). Oryginalne `trunc_normal_(std=.02)` ma granice ±2, które przy tym odchyleniu nic nie obcinają.
- Docstringi `SwinBlock`, `SwinTransformer` i `VisionTransformer` (NumPy-style): reguła przesunięcia, wymagania wobec siatki, rozmiar obrazu ViT
  zależny od trybu pozycji, źródło (Liu i in. 2021 i kod autorów, Dosovitskiy i in. 2021 §3.2).
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`.
```

##### F3.19a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.19a (testy i naprawa w dwóch commitach) na gałęzi rework: rozmiar wejścia w ViT i Swin (D-105). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.19a:"`.

Oprócz punktów szablonu sprawdź:
1. Czy zmiana `test_vit` ogranicza się do drugiego wywołania według D-105, a reszta asercji została?
2. Niezależna referencja Swin w torch według kodu microsoft/Swin-Transformer (reguła min(H, W) <= window_size): obrazy, w których siatka któregoś
   etapu równa się oknu na jednej i na obu osiach, oraz siatki większe od okna. Wynik i gradienty wszystkich parametrów na CPU i GPU.
3. Czy komunikaty błędów Swin i ViT podają rozmiary i radę, a tryby ViT bez tabeli pozycji działają dla innych rozmiarów obrazu?
```

#### F3.20 — optymalizatory: AdaGrad, AdaDelta, RMSProp, LAMB, AdaBound, NAdam, RAdam, RAdamW (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.20 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: adagrad.py, adadelta.py, rmsprop.py, lamb.py, adabound.py, nadam.py, radam.py i radamw.py w lunarlearn/nn/optim/optimizers/
→ tests/nn/optim/test_optimizers.py. Przeczytaj w docs/STATUS.md D-063, D-072, K-270, K-271, K-288, K-297, K-332, K-376, K-377 i K-383.
Wyrocznia: `torch.optim.Adagrad`, `Adadelta`, `RMSprop`, `NAdam`, `RAdam` (`decoupled_weight_decay=True` dla `RAdamW`), a dla `AdaBound` i `LAMB`
oficjalna implementacja i publikacja przepisane do torch w tests/helpers.
Wspólne kryteria każdego optymalizatora, jako kolejne wiersze tabel z F2.5 i F2.5a:
- 6 kroków z gradientem zmieniającym się między krokami, porównanie po każdym kroku, parametr 1D i 2D;
- K-271: zanik liczony od wag sprzed kroku. Zerowy gradient i jeden krok dają θ(1 − lr·wd), a po wyłączeniu flagi waga się nie zmienia.
  Testuj tylko klasy z argumentem `weight_decay` i klasy bazowe z `enable_weight_decay=True`;
- K-288: parametr, który pomija co drugi krok, ma własny licznik i poprawną korektę;
- K-332: delegowanie do optymalizatora parametru i warstwy zachowuje `decay_exempt`, `weight_decay` i `lr_scale`;
- marker `gpu`: 5 kroków w float32 jak na CPU. W sondzie F2.9 tych klas na GPU nie sprawdzono.

Osobno:
- K-376: `Nadam` liczy wersję Rudera. Wyrocznią jest `torch.optim.NAdam` z μ_t = β1·(1 − 0,5·0,96^(t·0,004)).
- K-383: próg rektyfikacji w PyTorchu to ρ_t > 5. Przypadek z krokami, w których ρ_t leży między 4 a 5.
- K-377: `AdaBound` najpierw liczy krok z korektą, a potem obcina lr/√v do granic zależnych od t.
- K-297: `RAdamW` dziś nie zmienia wag. K-270: `RMSProp` ma własny zanik w `step`, pomijający wyłącznik i ustawienia warstwy.
Kontrola czułości: zanik po kroku, wspólny licznik, próg 4, pominięta korekta β2, zamieniona kolejność obcinania, epsilon pod pierwiastkiem
w złym miejscu, delegowanie bez warstwy.
```

#### F3.20N — naprawa pierwszej grupy optymalizatorów

**Agent · effort:** Codex · high

```text
Zadanie F3.20N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-297, K-376, K-377 i część K-383 (`RAdam`, `RAdamW`) oraz części K-270 (`RMSProp`), K-271, K-288 i K-332 dotyczące ośmiu klas z zakresu,
a także wszystkie xfaile dodane w F3.20. Kontrakt: D-063, D-072 i prompt F3.20. Wzorem są `adam.py` i `adamw.py`.
- K-270: usuń własny zanik z `step`, włącz flagę w konstruktorze i wołaj `_apply_weight_decay` przed krokiem. Samo włączenie flagi, jak
  w `AdamW`, zastosowałoby zanik dwa razy.
- K-297: dokończ `step`. Zanik `RAdamW` też idzie przez `_apply_weight_decay`.
- K-376: `Nadam` dostaje argument `momentum_decay=4e-3` i iloczyn μ w stanie parametru.
- K-332: przekazuj `{"param": param, "layer": layer}`.
Zmiany wyników odnotuj w D-072. W opisie commita wyprowadź próg ρ_t i różnicę między obiema wersjami NAdam.
```

##### F3.20N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.20 (testy) i F3.20N (naprawa) na gałęzi rework: AdaGrad, AdaDelta, RMSProp, LAMB, AdaBound, Nadam, RAdam i RAdamW. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.20:"` i `git log --oneline --grep="^F3.20N:"`.

Oprócz punktów szablonu sprawdź:
1. 50 losowych kroków względem torch.optim lub oficjalnej implementacji, z zanikiem i opuszczanymi krokami, na CPU i GPU.
2. Przeczytaj oficjalne implementacje AdaBound i LAMB. Czy referencja w testach jest z nimi zgodna, a nie z kodem biblioteki?
3. Czy `frozen`, `decay_exempt` i ustawienia warstwy działają we wszystkich ośmiu klasach?
```

#### F3.21 — optymalizatory: Adan, QHAdam, QHAdamW, Ranger, Ranger21, AdaNorm, Lion oraz AdaBound i LAMB (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.21 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: adan.py, qhadam.py, qhadamw.py, ranger.py, ranger21.py, adanorm.py i lion.py w lunarlearn/nn/optim/optimizers/
→ tests/nn/optim/test_optimizers.py. Dodatkowo (D-108) adabound.py tylko dla K-531 i lamb.py tylko dla K-532, a wyrocznie w tests/helpers/optimizers.py.
Przeczytaj w docs/STATUS.md D-063, D-072, D-108, K-270, K-271, K-288, K-332, K-333, K-374, K-375, K-378, K-383, K-531 i K-532
oraz wpis „Przegląd F3.20N-C”.
Wyrocznia: publikacja i oficjalna implementacja przepisane do torch w tests/helpers. W docstringu referencji podaj źródło i konwencję β, bo publikacja
o Adan zapisuje β odwrotnie niż kod.
Wspólne kryteria każdego optymalizatora, jako kolejne wiersze tabel z F2.5 i F2.5a:
- 6 kroków z gradientem zmieniającym się między krokami, porównanie po każdym kroku, parametr 1D i 2D;
- K-271: zanik liczony od wag sprzed kroku. Zerowy gradient i jeden krok dają θ(1 − lr·wd), a po wyłączeniu flagi waga się nie zmienia.
  Testuj tylko klasy z argumentem `weight_decay` i klasy bazowe z `enable_weight_decay=True`;
- K-288: parametr, który pomija co drugi krok, ma własny licznik i poprawną korektę;
- K-332: delegowanie do optymalizatora parametru i warstwy zachowuje `decay_exempt`, `weight_decay` i `lr_scale`;
- marker `gpu`: 5 kroków w float32 jak na CPU. W sondzie F2.9 tych klas na GPU nie sprawdzono.

Osobno:
- K-374, `Adan`: w pierwszym kroku różnica gradientów wynosi 0. Drugi moment liczy się z g + β2·Δg, gdzie β2 = 0,92 to współczynnik zachowania
  (w zapisie publikacji 1 − β2 z β2 = 0,08).
- K-375, `QHAdam(W)`: oba momenty mają korektę obciążenia przed zmieszaniem z gradientem przez ν1 i ν2. Dla ν1 = ν2 = 1 wynik równy `Adam`.
- K-378, `Lion`: krok to sign(β1·m + (1 − β1)·g), a stan to m = β2·m + (1 − β2)·g.
- K-333, `Ranger` i `Ranger21`: co najmniej 2k kroków, wagi po każdej synchronizacji równe wolnym wagom. `Ranger` to `RAdam` z Lookahead,
  więc oba elementy sprawdź też osobno. Próg ρ_t > 5 (K-383).
- `Ranger21` i `AdaNorm` porównaj najpierw z publikacją. Sonda F2.9 ich wzorów nie oceniła, więc różnice zapisz jako nowe K. Jeśli docstring
  celowo opisuje wersję uproszczoną, testuj docstring i zadaj właścicielowi pytanie Q.
- K-270: `Adan`, `QHAdamW` i `Ranger21` mają własny zanik w `step`.
- K-531, `AdaBound` (D-108): zmiana `learning_rate` w połowie przebiegu, tak jak robi to scheduler (`set_new_value`). Wyrocznią jest kod autorów
  (Luolc/AdaBound) z granicami z `final_lr · lr / base_lr`. Osobno `lr_scale` albo `base_lr` warstwy przy stałym lr optymalizatora: granice się nie zmieniają.
- K-532, `LAMB` (D-108): wyrocznia TFA z zanikiem. u' = u + wd·θ przed ilorazem norm, θ ← θ − lr·‖θ‖/‖u'‖·u' (1 przy zerowej normie), licznik
  lokalny. Współczynnik z parametru, warstwy i `weight_decay_scale`, `decay_exempt` i wyłączona flaga dają krok bez zaniku. Zaktualizuj docstring
  `LAMBReference`: licznik lokalny zamiast globalnego `iterations` (D-063). Testy LAMB z zanikiem `test_adaptive_decay_uses_old_weights[LAMB]`
  (F3.20) i `test_adaptive_frozen_steps_leave_no_state[*-LAMB]` (F3.20N-C) sprawdzają D-063. Przepisz ich oczekiwania na D-108, oznacz je xfail
  K-532 i opisz zmianę w raporcie z powołaniem na D-108. Pozostałe klasy w tych testach zostają bez zmian.
Kontrola czułości: Δg w pierwszym kroku, odwrotne β, brak korekty, stan Lion z β1, synchronizacja o krok za późno, wolne wagi niezapisane, próg 4,
granice AdaBound bez skalowania, granice skalowane przez lr z `lr_scale` warstwy, zanik LAMB poza ilorazem norm, zanik LAMB pomijający `decay_exempt`.
```

#### F3.21N — naprawa drugiej grupy optymalizatorów

**Agent · effort:** Codex · high

```text
Zadanie F3.21N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-333, K-374, K-375, K-378 i K-531–K-537, resztę K-383 oraz części K-270, K-271, K-288 i K-332 dotyczące siedmiu klas z zakresu, K dopisane
w F3.21 i wszystkie xfaile dodane w F3.21. Kontrakt: D-063, D-072, D-108, D-109 i prompt F3.21. Wzorem są klasy naprawione w F3.20.
- K-531: `AdaBound` zapamiętuje w konstruktorze `initial_lr` i liczy granice z `final_lr · learning_rate / initial_lr`. lr z `_get_lr` (z ustawieniami
  warstwy) zostaje w kroku, ale nie zmienia granic.
- K-532: w `BaseOptimizer` wydziel `_get_weight_decay(param, layer)`, który zwraca efektywny współczynnik (0 przy wyłączonej fladze, `decay_exempt`,
  `frozen`) bez zmiany wag. `_apply_weight_decay` korzysta z niego i działa jak dotąd. `LAMB` dodaje wd·θ do u przed normami, a `_apply_weight_decay`
  nie woła. Docstring `LAMB` opisuje wzór i źródło (publikacja, alg. 2; TFA).
- K-333: `data[...] = state["slow"]`. Przypisanie kopii do zmiennej lokalnej nie zmienia parametru.
- K-374: zapamiętaj pierwszy gradient jako poprzedni, zanim policzysz różnicę.
- K-270: usuń własny zanik z `step`, jak w `RMSProp`.
- K-533, `AdaNorm` (D-109): AdamNorm z publikacji (alg. 2) w obu trybach `use_plus`. e = γ·e + (1 − γ)·‖g‖₂ z γ = `rms_beta` i e₀ = 0, norma
  z całego tensora, bez ε. Gdy 0 < ‖g‖₂ < e, pierwszy moment dostaje g·e/‖g‖₂, w przeciwnym razie g. Drugi moment z g². `use_plus` zostaje
  w podpisie i nie zmienia wyniku. Kontraktem jest `AdaNormReference`.
- K-534–K-537, `Ranger21` (D-109): podzbiór z dotychczasowym API, kontraktem jest `RangerReference`. Rdzeń RAdam jak `RAdam` (ε po korekcie
  jak w D-072, przed rektyfikacją sam m̂) albo Adam według `use_radam`. Norm loss jak w kodzie autorów, na jednostkę, z λ = 1e−4, zamiast dzielenia
  kroku przez globalną normę wag. K-534 dotyczy też `Ranger`.
- Docstringi `AdaNorm` i `Ranger21` w stylu `RAdam` (Args/Attributes) ze źródłem (publikacja, kod autorów), wzorem i konwencją β. `AdaNorm` mówi,
  że publikacja nie definiuje `use_plus` i że flaga nie zmienia wyniku. `Ranger21` wymienia realizowane składniki (zanik D-063, centralizacja,
  zwykłe obcinanie, rdzeń Adam/RAdam, norm loss, Lookahead, EMA) i brakujące względem publikacji (m.in. PNM, AGC, stabilizowany zanik,
  harmonogram rozgrzewki i wygaszania lr). To zamyka K-537. Pełnego Ranger21 nie implementuj (D-109).
Sprawdź też, czy EMA w `Ranger21` po zmianie liczy się od wag po synchronizacji, a `swap_weights_with_ema` działa po poprawce K-095.
Zmiany wyników odnotuj w D-072. W opisie commita wyjaśnij, dlaczego pierwszy krok Adan bez poprawki traktuje cały gradient jako zmianę.
```

##### F3.21N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.21 (testy) i F3.21N (naprawa) na gałęzi rework: Adan, QHAdam(W), Ranger, Ranger21, AdaNorm i Lion. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.21:"` i `git log --oneline --grep="^F3.21N:"`.

Oprócz punktów szablonu sprawdź:
1. 50 losowych kroków względem oficjalnych implementacji przepisanych niezależnie od testów, na CPU i GPU, z zanikiem i opuszczanymi krokami.
2. Czy konwencja β w Adan zgadza się z kodem autorów, a docstring mówi, co oznacza każda β?
3. Czy Lookahead działa poprawnie, gdy parametr pomija kroki, i po wczytaniu stanu?
4. AdaBound (K-531) i LAMB (K-532) według D-108: 50 kroków ze zmianą lr przez scheduler i z zanikiem warstwy względem kodu autorów i TFA.
   Czy `_get_weight_decay` nie zmienił zaniku pozostałych klas?
5. AdaNorm i Ranger21 według D-109: 50 kroków AdaNorm w obu trybach `use_plus` względem kodu autorów (shivram1987/AdaNorm) i Ranger21 z każdą
   kombinacją flag względem podzbioru kodu lessw2020/Ranger21. Czy docstringi podają źródła i wszystkie odstępstwa od publikacji?
```

#### F3.21a — jednostka parametru w optymalizatorach, EMA Ranger21 i docstringi (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.21a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-538–K-540, D-063, D-109, D-110 oraz „Przegląd F3.21N-C”.
Zakres testów: tests/nn/optim/test_optimizers.py, tests/helpers/optimizers.py (`RangerReference`) i testy warstw, które dostają `unit_axes`
(tests/nn/layers/). Zakres naprawy: lunarlearn/core/tensor/parameter.py (tylko nowy atrybut), nn/optim/optimizers/base_optimizer.py, ranger21.py,
adanorm.py i adan.py (w dwóch ostatnich tylko docstringi) oraz warstwy z pkt 1.

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. D-110, `unit_axes`: `Dense` (0,), `Dense(transpose_weight=True)` (1,), `ConvND` (0, 1) dla 1D–3D, także z `groups` > 1, `ConvTransposeND` (0, 2).
   Bias i parametry 1D bez oznaczenia. Atrybut zostaje po `to("gpu")` i `to("cpu")` oraz po wczytaniu `state_dict()` do niezainicjalizowanej warstwy.
   Sprawdź układ pozostałych wag co najmniej 2D w nn/ (komórki rekurencyjne, ConvLSTM, `MultiHeadAttention`, `Embedding`, łatki, depthwise separable).
   Gdy jednostka nie leży na osi 0, dopisz oczekiwane `unit_axes` do testu tej warstwy. Listę warstw z układami wag zapisz w STATUS.md.
2. K-539, `Ranger21`: centralizacja i norm loss redukują po osiach spoza jednostki (D-110). `RangerReference` dostaje osie jednostki, przenosi je
   na przód i liczy GC oraz normę jak kod autorów (lessw2020/Ranger21, `centralize_gradient`, `unit_norm`). 6 kroków z `Conv2D` (groups 1 i 2),
   `Conv2DTranspose` i `Dense(transpose_weight=True)` w modelu: wagi i EMA jak wyrocznia, a po GC średnia gradientu każdego filtra wynosi 0.
   Parametr 3D bez oznaczenia redukuje osie 1 i 2 (D-110, odstępstwo od `unit_norm` autorów, który dla 3D bierze tylko oś 1).
3. K-538: `swap_weights_with_ema` po `zero_grad()` zamienia wagi każdego parametru z EMA, podanego jako `Parameter` i jako deskryptor warstwy.
   Drugie wywołanie przywraca wagi treningowe. Parametr `frozen` z EMA też się zamienia (D-110). Parametr bez stanu i `use_ema=False` zostają bez zmian.
4. K-540 bez testu (docstringi).
Kontrola czułości: GC po osiach 1…n−1 dla `ConvND`, norm loss po osi 1 dla każdego ndim, `unit_axes` gubione przy `to`, `Dense` transponowany bez
oznaczenia, zamiana EMA tylko dla parametrów z gradientem albo bez zamrożonych.

COMMIT 2 — naprawa.
- D-110: `Parameter.unit_axes = None` w konstruktorze. Warstwy z pkt 1 ustawiają go w `initialize`. `BaseOptimizer._unit_reduce_axes(param)` zwraca
  None dla ndim ≤ 1, osie spoza `unit_axes` dla oznaczonego parametru, a bez oznaczenia osie 1…n−1. Docstring z przykładami układów.
- K-539: `Ranger21._centralize_grad` i norm loss korzystają z pomocnika. Docstring mówi, co jest jednostką.
- K-538: `swap_weights_with_ema` wybiera parametry ze stanem EMA z tych samych deskryptorów co `step`, bez wymagania gradientu i niezależnie od `frozen`.
- K-540: docstringi `AdaNorm`, `Ranger21` i `Adan` wymieniają odstępstwa od kodu autorów według wpisu K-540. `Ranger21` mówi też, że rdzeń RAdam,
  EMA wag i zwykłe obcinanie to dodatki spoza Ranger21.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`.
```

##### F3.21a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.21a (testy i naprawa w dwóch commitach) na gałęzi rework: jednostka parametru w optymalizatorach, EMA Ranger21
i docstringi (D-110). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.21a:"`.

Oprócz punktów szablonu sprawdź:
1. 50 losowych kroków Ranger21 z `Conv2D` (groups 1 i 2), `Conv2DTranspose` i `Dense` w obu układach względem kodu autorów zastosowanego do wag
   przeniesionych do układu torch ((out, in, *k) i (out, in)), z każdą kombinacją `use_gc` i `use_norm_loss`, na CPU i GPU.
2. Czy `unit_axes` przeżywa `to`, `state_dict`, delegowanie do optymalizatora warstwy i `CheckpointBlock`, a parametry bez oznaczenia liczą się jak przed zadaniem?
3. Czy lista warstw w STATUS.md obejmuje każdy parametr co najmniej 2D w nn/?
4. Czy docstringi AdaNorm, Ranger21 i Adan wymieniają wszystkie odstępstwa z K-540, a zamiana EMA działa po `zero_grad` i dla zamrożonych parametrów?
```

#### F3.22 — optymalizatory: AdaFactor, Sophia, Shampoo, Muon (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.22 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: adafactor.py, sophia.py, shampoo.py i muon.py w lunarlearn/nn/optim/optimizers/ → tests/nn/optim/test_optimizers.py,
a dla K-541 także ranger21.py i oznaczenia warstw → tests/nn/optim/test_optimizers.py i tests/nn/layers/test_unit_axes.py.
Przeczytaj w docs/STATUS.md D-063, D-072, D-110, D-111, K-222, K-271, K-288, K-332, K-379–K-382, K-541 i „Przegląd F3.21a-C”.
Wyrocznia: `torch.optim.Adafactor` i `torch.optim.Muon`, a dla `Sophia` i `Shampoo` publikacje przepisane do torch w tests/helpers.
Wspólne kryteria każdego optymalizatora, jako kolejne wiersze tabel z F2.5 i F2.5a:
- 6 kroków z gradientem zmieniającym się między krokami, porównanie po każdym kroku, parametr 1D i 2D;
- K-271: zanik liczony od wag sprzed kroku. Zerowy gradient i jeden krok dają θ(1 − lr·wd), a po wyłączeniu flagi waga się nie zmienia.
  Testuj tylko klasy z argumentem `weight_decay` i klasy bazowe z `enable_weight_decay=True`;
- K-288: parametr, który pomija co drugi krok, ma własny licznik i poprawną korektę;
- K-332: delegowanie do optymalizatora parametru i warstwy zachowuje `decay_exempt`, `weight_decay` i `lr_scale`;
- marker `gpu`: 5 kroków w float32 jak na CPU. W sondzie F2.9 tych klas na GPU nie sprawdzono.

Osobno:
- K-222 i K-381, `AdaFactor`: domyślne argumenty działają. β2 zależy od kroku (1 − t^(−0,8)), aktualizacja jest obcinana według RMS, parametr 2D
  ma stan w postaci wiersza i kolumny, a 1D pełny. Porównaj z `torch.optim.Adafactor` dla ustawień, które oba mają. `relative_step=True`
  sprawdź ze wzorem z publikacji.
- K-379, `Sophia`: obcinany jest krok, a nie hesjan: θ ← θ − lr·clip(m / max(h, ε), ±ρ). Przypadki po obu stronach progu.
- K-382, `Shampoo`: macierze G·Gᵀ sumują się bez zapominania, a wykładnik to −1/(2k) dla tensora o k wymiarach, czyli −1/4 dla macierzy.
- K-380, `Muon`: pęd, ortogonalizacja Newtona–Schulza i krok jak w `torch.optim.Muon`. Wartości osobliwe aktualizacji są bliskie 1. Parametr 1D → zachowanie
  opisane w docstringu (PyTorch przyjmuje tylko 2D), tak samo parametr oznaczony jako wektor (D-111), np. bias `Dense` (1, out) i bias `Conv2D` (F, 1).
  Każdy inny parametr co najmniej 2D jako macierz jednostka × reszta według `BaseOptimizer._unit_reduce_axes` (D-110, D-111): wagi `ConvND`
  i `ConvTransposeND`, a także 2D z jednostką na osi 1 (`Dense(transpose_weight=True)`), bo `torch.optim.Muon` skaluje lr przez √max(1, A/B)
  z kształtu macierzy. Wyrocznia `torch.optim.Muon` na tej macierzy.
- K-541 (D-111), `Ranger21`: biasy `Conv2D`, `Conv2DTranspose`, `Dense` i komórek rekurencyjnych oraz skale i przesunięcia BatchNorm, GroupNorm i InstanceNorm jak kod autorów
  na wektorze torch: GC pominięte, norm loss z jednej normy całego tensora. 6 kroków `RangerReference` z tymi parametrami jako wektorami 1D w torch. Bias `Conv2D`
  zmienia się przy `use_gc=True`. `unit_axes == ()` dla tych parametrów, także po `to` i po `state_dict` wczytanym do niezainicjalizowanej warstwy
  (rozszerz `_check_layout` w test_unit_axes.py bez zmiany istniejących przypadków). Parametr 1D i nieoznaczony parametr 2D liczą się jak dotąd.
Marker `slow`: każda z czterech klas zmniejsza stratę na prostej regresji.
Kontrola czułości: hesjan obcięty zamiast kroku, wykładnik −1/2, EMA zamiast sumy, brak obcinania RMS, o jedną iterację mniej w Newtonie–Schulzu,
zamienione wiersze i kolumny, Muon na transponowanym `Dense` bez przeniesienia jednostki na przód, GC biasu splotu zerujące gradient, centrowanie biasu `Dense`,
pusta krotka `unit_axes` traktowana jak zwykłe osie.
```

#### F3.22N — naprawa trzeciej grupy optymalizatorów

**Agent · effort:** Codex · high

```text
Zadanie F3.22N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-222, K-379–K-382, K-541 i K-542 oraz pozostałe części K-271, K-288 i K-332, a także wszystkie xfaile dodane w F3.22.
Kontrakt: D-063, D-072, D-110, D-111, D-112 i prompt F3.22. Po tym zadaniu K-270, K-271, K-288 i K-332 mają być zamknięte.
- `Muon` napisz od nowa (D-072). Argumenty ustaw jak w `torch.optim.Muon` (`momentum`, `nesterov`, `ns_steps`, zanik), w nazewnictwie biblioteki.
  Stare argumenty `beta2` i `damping` znikają. Zmianę API zapisz w dzienniku decyzji.
  Wektory (ndim ≤ 1 i `unit_axes == ()`) dostają krok D-112: pęd SGD z Nesterovem jak `torch.optim.SGD`, bez Newtona–Schulza i skalowania lr.
  Docstring `Muon` opisuje obie ścieżki, różnicę bufora (z tłumieniem dla macierzy, bez tłumienia dla wektorów) i odstępstwo od zalecanego AdamW dla wektorów.
- `Shampoo`: pierwiastek macierzy licz przez rozkład własny macierzy symetrycznej w float64 lub float32, także wewnątrz `autocast`.
- `AdaFactor`: zachowaj rozróżnienie `relative_step`.
- K-541 (D-111): `BaseOptimizer._unit_reduce_axes` zwraca None dla `unit_axes == ()` (docstring z przykładem biasu). Warstwy oznaczają biasy i skale jako wektory:
  conv_nd.py, conv_transpose_nd.py, dense.py, rnncell.py, grucell.py, lstmcell.py, batchnorm.py, groupnorm.py i instancenorm.py w nn/layers/. Format zapisu bez zmian.
  Docstring `Ranger21` mówi, że wektory to także parametry oznaczone `()`, i że filtr `Conv1D` (w torch 3D) ma normę z całego filtra, a nie tylko po osi wejścia.
W opisie commita wyjaśnij, dlaczego ortogonalna aktualizacja ma wartości osobliwe bliskie 1 i co daje obcinanie kroku w Sophii.
```

##### F3.22N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.22 (testy) i F3.22N (naprawa) na gałęzi rework: AdaFactor, Sophia, Shampoo i Muon. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.22:"` i `git log --oneline --grep="^F3.22N:"`.

Oprócz punktów szablonu sprawdź:
1. 50 losowych kroków względem torch.optim (`Adafactor`, `Muon`) i niezależnie napisanych wzorów (`Sophia`, `Shampoo`), na CPU i GPU.
2. Czy macierze źle uwarunkowane i zerowy gradient nie dają NaN w `Shampoo` i `Muon`?
3. Wagi `ConvND` mają kształt (G, Cout_g, Cin_g, *k). Czy każda z czterech klas obsługuje je zgodnie z docstringiem, a Muon według D-110?
4. Czy po tym zadaniu żaden z 23 optymalizatorów nie ma starej kolejności zaniku, wspólnego licznika ani delegowania bez warstwy?
5. K-541 (D-111): czy 50 losowych kroków Ranger21 z biasami i skalami (`Conv2D`, `Dense`, komórki rekurencyjne, BatchNorm, GroupNorm) zgadza się z kodem autorów
   na wektorach torch, czy każdy bias i skala w nn/ mają oznaczenie wektora, a Muon dla transponowanego `Dense` skaluje lr jak `torch.optim.Muon` dla (out, in)?
```

#### F3.22a — wektory LayerNorm i RMSNorm, osie Shampoo i `beta2` AdaFactor (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.22a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md K-543, K-544, D-110–D-115 oraz „Przegląd F3.22N-C”.
Zakres testów: tests/nn/optim/test_optimizers.py, tests/helpers/optimizers.py (`ShampooReference`) i tests/nn/layers/test_unit_axes.py.
Zakres naprawy: lunarlearn/nn/layers/layernorm.py i rmsnorm.py, nn/optim/optimizers/shampoo.py i adafactor.py.

COMMIT 1 — testy, bez zmian w kodzie biblioteki.
1. K-543 (D-114): W i b `LayerNorm` mają `unit_axes == ()` dla `axis=-1`, `axis=1` na wejściu (C, H, W) i (T, d), `axis=(1, 2)` i `axis=None`, a W `RMSNorm`
   dla `normalize_shape` 1D i 3D. Oznaczenie zostaje po `to` i po `state_dict` wczytanym do niezainicjalizowanej warstwy (nowe wiersze `_VECTOR_LAYOUTS`
   w test_unit_axes.py, istniejące przypadki bez zmian).
2. K-543: 6 kroków `RangerReference` z parametrami `LayerNorm(axis=1)` o kształtach (C, 1, 1) i (T, 1) oraz `RMSNorm` spłaszczonymi do wektora torch
   (nowe wiersze `test_ranger21_vectors`). Skala `LayerNorm(axis=1)` zmienia się przy `use_gc=True` i stałym gradiencie. Muon na W `LayerNorm(axis=1)`
   jak `torch.optim.SGD`, czyli ścieżka wektorowa D-112 (nowy wiersz `test_muon_vectors`).
3. K-544 (D-114): Shampoo jak `ShampooReference` na tym samym tensorze po `squeeze` osi długości 1: wagi `Conv2D` z G=1, bias `Conv2D` (F, 1), bias `Dense`
   (1, out), skala BatchNorm2D (1, C, 1, 1) i parametr (3, 1, 4), po 6 kroków z graftem sgd i adam oraz `update_freq` 1 i 2. Parametr złożony z samych osi
   długości 1, np. (1, 1), oraz skalar dostają sam krok graftu, bez NaN także przy zerowym gradiencie. Test `gpu`: parametry (1, C, 1, 1) i (3, 1, 4)
   w float32 jak na CPU.
4. Z-117 (D-115): `AdaFactor()` ma `beta2=None` i pełny harmonogram 1 − t^(−0,8), jak `torch.optim.Adafactor`. Jawne `beta2` ogranicza go z góry:
   `beta2=0.5` przez 4 kroki według wzoru, a `beta2=0.999` po kroku 5623 daje β2 = 0,999, czyli inny wynik niż wartość domyślna (licznik parametru
   ustawiony w stanie przed krokiem albo pętla z markerem `slow`).
Kontrola czułości: brak oznaczenia W albo b `LayerNorm`, brak oznaczenia `RMSNorm`, Shampoo z k = ndim, Shampoo pomijający osie długości 1 tylko w wykładniku
albo tylko w warunkowaniu, `beta2=0.999` traktowane jak brak ograniczenia.

COMMIT 2 — naprawa.
- D-114: `LayerNorm` i `RMSNorm` ustawiają `unit_axes = ()` w `initialize`, a ich docstringi o tym mówią. Format zapisu bez zmian.
- D-114: Shampoo warunkuje tylko osie o długości > 1, k to ich liczba, wykładnik −1/(2k). Bez takich osi krok to sam graft, z dotychczasowym zabezpieczeniem
  zerowej normy. Docstring opisuje regułę na przykładzie biasu (F, 1) i wag `ConvND` z G=1.
- D-115: `AdaFactor(..., beta2=None, ...)`. None oznacza pełny harmonogram, liczba ogranicza go z góry, bez porównania z 0.999. Docstring opisuje oba
  przypadki. Zmianę domyślnej wartości opisuje D-115 w dzienniku decyzji.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`.
```

##### F3.22a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.22a (testy i naprawa w dwóch commitach) na gałęzi rework: wektory LayerNorm i RMSNorm, osie Shampoo i `beta2` AdaFactor
(D-114, D-115). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.22a:"`.

Oprócz punktów szablonu sprawdź:
1. 50 losowych kroków Ranger21 i Muona z parametrami `LayerNorm` (osie 1, (1, 2), −1 i None) i `RMSNorm` względem kodu autorów Ranger21 i `torch.optim.SGD`
   na wektorach torch, na CPU i GPU.
2. 50 losowych kroków Shampoo z wagami `Conv2D` (G 1 i 2), biasami, skalami normalizacji i parametrami z osiami długości 1 w różnych miejscach względem Shampoo
   napisanego niezależnie na tensorze bez tych osi, na CPU i GPU. Czy parametr bez osi dłuższych niż 1 i zerowy gradient nie dają NaN?
3. Czy blok ConvNeXt (`train/models/vision/convnext.py`) z Ranger21 i `use_gc=True` zmienia skale i przesunięcia `LayerNorm` w kilku krokach na jednej partii?
   Jeśli model się nie buduje, zapisz K zamiast naprawy.
4. Czy `AdaFactor` z domyślnym `beta2` daje te same wyniki co przed zadaniem, a każda jawna wartość ogranicza harmonogram?
```

#### F3.23 — 22 schedulery: wzory (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.23 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/optim/schedulers/ → tests/nn/optim/test_schedulers.py, jako tabela: klasa, argumenty, wyrocznia, liczba kroków.
Współpraca z `Trainer` i `LRFinder` należy do F3.24. Schedulery wołaj wprost, z numerem kroku liczonym od 0.
Wyrocznia: `torch.optim.lr_scheduler` (`CosineAnnealingLR`, `CosineAnnealingWarmRestarts`, `CyclicLR`, `OneCycleLR`, `ExponentialLR`, `StepLR`, `MultiStepLR`,
`PolynomialLR`, `ReduceLROnPlateau`), w pozostałych przypadkach wzór z publikacji lub docstringa.
Przeczytaj w docs/STATUS.md D-075, K-226, K-384 i K-386–K-393. Zgodne w sondzie: CosineAnnealing, ExponentialDecay, StepBased, MultiStep, PolynomialDecay,
CyclicLR (trzy tryby), TimeBased i FixedStep.

1. Cała sekwencja wartości dla każdej klasy, także poza końcem harmonogramu. K-387: po `max_epochs` wartość zostaje na minimum, zamiast rosnąć lub być ujemna.
2. K-386 (D-075): w kroku 0 każda rozgrzewka daje wartość większą od 0: (krok + 1)/długość rozgrzewki, czyli pełna wartość w ostatnim kroku rozgrzewki.
   `Noam` i `NoamWarmCosine` używają krok + 1, bo wzór z publikacji liczy kroki od 1.
3. K-226: `WarmRestartsCosineAnnealing` powstaje, a restarty wypadają tam gdzie w PyTorchu, także z mnożnikiem 2.
4. K-388: `TanhDecay` na końcu osiąga `min_value`. K-389: `NoamWarmCosine` po rozgrzewce tylko maleje i zaczyna od wartości szczytowej.
5. K-390: `OneCycleLR` zmienia też momentum, odwrotnie do LR, w obu fazach. Działa z optymalizatorem, który ma `momentum`, i z takim, który ma `beta` lub `beta1`.
6. K-391, `AdaS`: pierwsza gorsza strata nie zgłasza błędu, a zmiana liczona jest od bieżącej wartości. K-392: `cooldown` w `ReduceLROnPlateau` jak w PyTorchu.
7. K-393: `GradualWarmup(multiplier=1)` rozgrzewa od małej wartości do bazowej, a dla mnożnika > 1 od bazowej do pomnożonej. `after_scheduler` przejmuje potem.
8. K-384: argument `mode` w `CyclicLR` i `ReduceLROnPlateau` nie może zmieniać `BaseScheduler.mode` (`epoch` lub `step`).
9. `state_dict` w połowie harmonogramu wczytany do nowego schedulera daje dalszy ciąg tej samej sekwencji. Schedulery działają też na atrybucie innym niż LR.
Kontrola czułości: przesunięcie o krok, rozgrzewka od zera, brak ograniczenia za końcem, zamienione minimum i maksimum, odwrotne momentum, cooldown o 1 krótszy.
```

#### F3.23N — naprawa schedulerów

**Agent · effort:** Codex · high

```text
Zadanie F3.23N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-226, K-387–K-393 oraz części K-384 (nadpisane `mode`) i K-386 (wzory rozgrzewki), a także wszystkie xfaile dodane w F3.23.
Kontrakt: D-075 i prompt F3.23. Zakres zmian: lunarlearn/nn/optim/schedulers/.
- K-384: tryb cyklu i kierunek metryki zapisz w osobnych atrybutach. Nazwy argumentów konstruktora zostają.
- K-387: ogranicz postęp do 1 w każdej klasie, która go liczy, także gdy sonda nie wymieniła tej klasy.
- K-391: licz od `get_value()`, a brak zmiany zostawia wartość.
Jeśli ten sam fragment rozgrzewki powtarza się w kilku plikach, dodaj pomocnik w `BaseScheduler`.
```

##### F3.23N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.23 (testy) i F3.23N (naprawa) na gałęzi rework: wzory 22 schedulerów. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.23:"` i `git log --oneline --grep="^F3.23N:"`.

Oprócz punktów szablonu sprawdź:
1. Narysuj lub wypisz sekwencje wszystkich klas dla kilku konfiguracji i porównaj z niezależnie napisanymi wzorami. Szukaj skoków i wartości ≤ 0.
2. Sprawdź skrajne argumenty: rozgrzewka 0, rozgrzewka równa całości, `max_epochs=1`, `min_value` większe od bazowej.
3. Czy wznowienie ze stanu działa także dla `GradualWarmup` z `after_scheduler` i dla `ReduceLROnPlateau`?
```

#### F3.24 — schedulery w `Trainer` i `LRFinder` (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.24 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/train/scheduler_manager/, train/trainer.py (wywołania schedulerów) i nn/optim/lr_finder/ → tests/train/scheduler_manager/,
tests/train/test_trainer_schedulers.py i tests/nn/optim/test_lr_finder.py. K-549–K-555 (pkt 8): nn/optim/schedulers/ → tests/nn/optim/test_schedulers.py.
Wyrocznia: niezależna pętla w PyTorchu z tym samym schedulerem oraz stan modelu i optymalizatora zapisany przed `find()`.
Przeczytaj w docs/STATUS.md D-058, D-064, D-075, D-116, K-254, K-352, K-384–K-386, K-394 i K-549–K-555 oraz „Przegląd F3.23N-C”.

1. K-384 i K-385 (D-075): schedulery z trybem `step` dostają globalny numer wykonanego kroku optymalizatora, liczony od 0 przez wszystkie epoki i przez kolejne
   wywołania `train()`. Przy akumulacji jest jeden krok na grupę, a odrzucony krok nie zwiększa numeru. `OneCycleLR` i `Noam` w trzech epokach jak w torch.
   Stary tryb `batch` z testów F2.6a działa jak `step`.
2. Schedulery z trybem `epoch` dostają numer epoki od 0. `LinearWarmup` w pierwszej epoce zmienia wagi (K-386: dziś LR wynosi wtedy 0).
3. K-384: `ReduceLROnPlateau` i `AdaS` dostają na końcu epoki stratę walidacyjną, a bez walidacji treningową. Epoka, w której LR maleje, jak w torch.
4. Wagi po treningu z każdym rodzajem schedulera jak w niezależnej pętli. Osobno scheduler przypięty do warstwy, parametru i do `keep_prob` warstwy `DropPath`.
5. K-352 i K-394: po `LRFinder.find()` wagi, stan optymalizatora, `learning_rate` (wartość i typ), tryb modelu i wartości bieżące BatchNorm są takie jak przed,
   także dla modelu, który przed `find()` nie miał jeszcze wag.
6. K-254, marker `gpu`: po przerwaniu na inf `scale_loss` przy wyłączonym AMP nie zmienia straty. Drugi test ma padać po usunięciu `update_scale()`.
7. Wynik `find()`: rosnąca siatka LR, strata wygładzona według wzoru, przerwanie po przekroczeniu progu.
8. Schedulery wołane wprost, jak w F3.23 (przegląd F3.23N-C, Z-119, Z-120):
   - K-549: `GradualWarmup` z `after_scheduler` wznowiony ze `state_dict` w fazie po rozgrzewce daje dalszy ciąg sekwencji, przy wspólnym i osobnym celu.
   - K-550 (D-116): przy mnożniku 3 i wspólnym celu `after_scheduler` startuje od bazowej razy mnożnik, bez skoku w dół.
   - K-551: `after_scheduler=ReduceLROnPlateau` dostaje metrykę, a nie numer epoki, albo konstruktor zgłasza `ValueError`. Test opisuje wariant wybrany w F3.24N,
     więc do naprawy oznacz go xfail i sprawdzaj samą sekwencję LR z metryką jak w torch.
   - K-552: `OneCycleLR` nie zmienia `RMSProp.beta`, a nadal zmienia momentum SGDMomentum, Muon i Adam.
   - K-553: `ReduceLROnPlateau` i `AdaS` z metryką `np.float32` wznowione ze `state_dict` w każdym kroku dają tę samą sekwencję co bez przerwy.
   - K-554: rozgrzewka (część płaska, `cut_epoch`) równa całości daje minimum w indeksie `max_epochs`, a dłuższa od całości `ValueError`.
   - K-555: `ValueError` dla `warmup_steps=0` w Noam i NoamWarmCosine, `milestone <= 0` i `multiplier` < 1 w WarmRestartsCosineAnnealing, `pct_start` poza [0, 1]
     w OneCycleLR i `multiplier` < 1 w GradualWarmup. Test nieskończonej pętli uruchamiaj z limitem czasu albo tylko na konstruktorze.
Kontrola czułości: numer partii zamiast kroku, zerowanie numeru w nowej epoce, metryka z poprzedniej epoki, licznik rosnący przy odrzuconym kroku, brak przywrócenia
jednego elementu stanu w `LRFinder` (każdy osobno). Do pkt 8: stan `after_scheduler` pominięty w `state_dict`, przekazanie bez zmiany `initial_value`,
momentum zapisane w `beta` RMSProp, `best` zapisywane tylko dla `float`.
```

#### F3.24N — naprawa schedulerów w `Trainer` i `LRFinder`

**Agent · effort:** Codex · high

```text
Zadanie F3.24N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-254, K-352, K-385, K-394 i K-549–K-555 oraz resztę K-384 i K-386, a także wszystkie xfaile dodane w F3.24.
Kontrakt: D-058, D-064, D-075, D-116 i prompt F3.24.
Zakres zmian: lunarlearn/train/scheduler_manager/, train/trainer.py, nn/optim/lr_finder/, jeden znacznik w klasach schedulerów, które potrzebują metryki,
oraz dla K-549–K-555 nn/optim/schedulers/ (gradual_warmup.py, onecycle_lr.py, base_scheduler.py i walidacja argumentów w klasach z K-555).
- K-385: numer kroku trzymaj w `Trainer` obok `trained_epochs` i ustaw LR przed pierwszą partią grupy.
- K-384: `SchedulerManager` rozpoznaje `step` (i `batch` jako dawną nazwę), a metrykę przekazuje tylko klasom, które ją deklarują.
- K-254: sprawdź stratę przed skalowaniem i zakończ skalowanie na każdej ścieżce.
- K-352: `learning_rate` to tablica w `backend.DTYPE`, a nie `float`.
- K-394: leniwy model zainicjalizuj jednym forwardem w `no_grad` przed zapisaniem stanu albo po `find()` przywróć stan niezainicjalizowany. Wybierz wariant,
  w którym następny trening zaczyna od tych samych wag co bez `find()`, i opisz go w docstringu.
- K-549: `GradualWarmup.state_dict()` i `load_state_dict()` zawierają zagnieżdżony stan `after_scheduler`.
- K-550 (D-116): przy przekazaniu ustaw `after_scheduler.initial_value` na `initial_value * multiplier`.
- K-551: `GradualWarmup` przekazuje metrykę do `after_scheduler`, który jej potrzebuje, i deklaruje wtedy ten sam znacznik metryki. Jeśli to nie pasuje
  do `SchedulerManager`, zgłoś `ValueError` w konstruktorze. Wybrany wariant opisz w docstringu.
- K-552: momentum zmieniaj tylko w atrybucie, który jest momentum. `RMSProp.beta` zostaje bez zmian.
- K-553: `state_dict` zapisuje skalary NumPy (`np.generic`) jak liczby Pythona.
- K-554: `_decay_progress` zwraca 1 dla `end <= start`, a rozgrzewka dłuższa od całości zgłasza `ValueError` w konstruktorze.
- K-555: `ValueError` z wartością i zakresem, jak w warstwach.
- Q-34 (D-117, Z-121): poza zdjęciem markerów xfail wolno zmienić w testach tylko jedno. W `tests/train/test_trainer.py` (`test_scheduler_indices`, F2.6a)
  oczekiwanie dla schedulera `batch` zmień z `[(0,), (1,), (2,)] * 2` na `[(0,), (1,), (2,), (3,), (4,), (5,)]`. Asercja epok `[(0,), (1,)]` zostaje.
  Zrób to w osobnym commicie `F3.24N: …` z uzasadnieniem z D-075. Test używa `Mock`, który ma każdy atrybut. Znacznik metryki sprawdzaj więc tak,
  żeby `Mock(mode="epoch")` nie dostał metryki, np. przez porównanie `is True`.
Nowe zachowanie `Trainer` dopisz do D-075.
```

##### F3.24N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadań F3.24 (testy) i F3.24N (naprawa) na gałęzi rework: schedulery w `Trainer` i `LRFinder`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.24:"` i `git log --oneline --grep="^F3.24N:"`.

Oprócz punktów szablonu sprawdź:
1. Porównaj z torch losowe konfiguracje: scheduler krokowy i epokowy naraz, akumulacja 1–4, AMP z odrzuconymi krokami, dwa kolejne `train()`.
2. Przerwij trening wyjątkiem i uruchom ponownie. Czy numer kroku i LR są zgodne z liczbą wykonanych kroków (D-069)?
3. `LRFinder` na modelu z BatchNorm, Dropout i optymalizatorem przypiętym do warstwy: czy cały stan wraca?
4. K-549–K-555: `GradualWarmup` z każdym rodzajem `after_scheduler` (formuła, `ReduceLROnPlateau`, `AdaS`) w treningu i po wznowieniu, `OneCycleLR` z każdym
   optymalizatorem, który ma `momentum`, `beta` albo `beta1`, oraz skrajne argumenty z przeglądu F3.23N-C.
5. Diff testów w F3.24N: tylko zdjęte markery xfail i zmiana oczekiwania dla `batch` w `test_scheduler_indices` (D-117). Asercja epok bez zmian.
```

#### F3.24a — `GradualWarmup` z metryką w `Trainer` i NaN w `ReduceLROnPlateau` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.24a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md D-075, D-116, D-118, K-560, K-561 oraz „Przegląd F3.24N-C”.
Zakres testów: tests/nn/optim/test_schedulers.py i tests/train/test_trainer_schedulers.py.
Zakres naprawy: lunarlearn/nn/optim/schedulers/gradual_warmup.py, reduce_lr_on_plateau.py i onecycle_lr.py. `SchedulerManager` i `Trainer` bez zmian,
chyba że naprawa bez nich jest niemożliwa (wtedy opisz powód w commicie).

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K.
1. K-560 (D-118), `Trainer`: `GradualWarmup(W=2, after_scheduler=ReduceLROnPlateau)` i osobno z `AdaS`, mnożnik 1 i 3, z walidacją i bez. LR użyty w każdej epoce
   (hook `on_batch_start` w partii 0) i wagi po 5 epokach jak w niezależnej pętli torch: epoka 0 z wartością (0+1)/W, epoka W−1 ze szczytem, od epoki W wartości
   `torch.optim.lr_scheduler.ReduceLROnPlateau` startującego od szczytu i karmionego stratami epok W−1, W, … AdaS z `factor_up=1` i `patience=1`
   odpowiada torch z `patience=0` (jak w `test_end_of_epoch_metric`). Także dwa kolejne `train()` z podziałem w trakcie rozgrzewki i po niej.
2. D-118: zmień oczekiwania w `test_gradual_plateau_metrics` (F3.24) i `test_gradual_metric_resume_from_peak` (F3.24N-C) na nową semantykę: konstruktor ustawia
   wartość epoki 0, a `step(loss)` po epoce e ustawia wartość epoki e+1. Wyrocznia i wznowienie w każdym kroku zostają, zmienia się tylko przesunięcie sekwencji.
   Inne asercje tych testów bez zmian. Wznowienie: nowy `GradualWarmup` na celu z bieżącą wartością, potem `load_state_dict`; wartość celu po wczytaniu
   ma być taka jak przed zapisem, także przy osobnym celu `after_scheduler`.
3. K-561: `ReduceLROnPlateau` z metrykami NaN, 1,0, 0,9, 0,8, 0,7, 0,6 w trybie min oraz NaN i rosnącymi w trybie max, `patience` 0 i 1: sekwencja jak torch
   (`threshold_mode="abs"`). `Trainer` bez walidacji, pierwsza epoka z partią NaN odrzuconą przez `nan_inf_policy="skip"`: LR w kolejnych epokach jak torch.
   Wznowienie ze `state_dict` przed pierwszym krokiem i po nim daje tę samą sekwencję.
4. Z-122: `ValueError` dla `total_steps` 0 i −1 w OneCycleLR oraz `warmup_epochs=-1` w GradualWarmup (nowe wiersze `test_invalid_constructor`).
   `warmup_epochs=0` i `total_steps=1` nadal działają.
Kontrola czułości: wartość epoki 0 nieustawiona w konstruktorze, `step(loss)` bez przesunięcia indeksu, pierwsza strata po rozgrzewce pominięta albo podana
o epokę wcześniej, `load_state_dict` bez przywrócenia wartości celu, `best` startujące od pierwszej metryki, ten sam znak ±inf w trybach min i max.

COMMIT 2 — naprawa.
- K-560 (D-118): w trybie metryki konstruktor `GradualWarmup` ustawia wartość epoki 0, a `step(loss)` po epoce e ustawia wartość epoki e+1. Straty epok 0…W−2
  są pomijane. Po epoce W−1 (pierwsza epoka ze szczytem) następuje przekazanie z D-116 i ta strata trafia do `after_scheduler`, który ustala wartość epoki W.
  Tryb bez metryki (`step(epoch)` na początku epoki) bez zmian. `load_state_dict` przywraca wartość celu dla zapisanego stanu. Docstring opisuje kolejność
  wywołań w `Trainer` i przy ręcznej pętli.
- K-561: `best` startuje od `inf` w trybie min i `-inf` w trybie max, jak torch. Pierwsze wywołanie przechodzi zwykłą ścieżką, NaN liczy się jako epoka bez poprawy.
  Stary zapis ze `best=None` wczytuje się poprawnie.
- Z-122: walidacja `total_steps >= 1` w OneCycleLR i `warmup_epochs >= 0` w GradualWarmup, komunikat z wartością i zakresem.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Nowe zachowanie dopisz do D-118.
```

##### F3.24a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.24a na gałęzi rework: `GradualWarmup` z metryką w `Trainer` i NaN w `ReduceLROnPlateau`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompt F3.24a. Zakres: commity z `git log --oneline --grep="^F3.24a:"`.

Oprócz punktów szablonu sprawdź:
1. LR w każdej epoce `Trainer` dla `GradualWarmup` z ReduceLROnPlateau, AdaS i CosineAnnealing, W ∈ {1, 2, 3}, mnożnik 1 i 3, wspólny i osobny cel, z walidacją
   i bez, przerwanie wyjątkiem i dwa kolejne `train()`. Epoka 0 zawsze z wartością rozgrzewki.
2. Diff testów: w istniejących testach tylko zdjęte markery xfail i przesunięcie oczekiwań w dwóch testach z D-118.
3. Wznowienie ze `state_dict` w każdym kroku przy obu trybach `GradualWarmup` oraz wczytanie starego stanu `ReduceLROnPlateau` z `best=None`.
```

#### F3.25 — regularyzatory wag (T)

**Agent · effort:** Codex · high

```text
Zadanie F3.25 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/regularizers/: l1.py, l2.py, elasticnet.py, orthogonal.py, nuclearnorm.py, spectralnorm.py, maxnorm.py, group_lasso.py, gradient_hook.py,
composite.py, information_bottleneck.py, sharpness_aware.py i base_regularizer.py → tests/nn/regularizers/test_regularizers.py,
a dla pkt 8 lunarlearn/nn/loss/loss.py → tests/nn/loss/test_loss.py (istniejących testów nie zmieniaj).
Poza zakresem: `Jacobian` i `HessianTrace` (D-008) oraz `Activity`, `Noise`, `Contractive`, `ActivationHook` i `FisherLogit`, które czekają na K-398 w F4.
Wyrocznia: wzór z docstringa w torch, wartość i gradient. Dla `NuclearNorm` `torch.linalg.matrix_norm(ord="nuc")`.
Przeczytaj w docs/STATUS.md K-298, K-395–K-398, K-482 i D-100. W sondzie po obejściu K-298 zgodne były L1, L2, ElasticNet, Orthogonal, NuclearNorm i SpectralNorm.

1. K-298: wartość i gradient każdej kary dla `Parameter` 2D i wagi konwolucji 4D, osobno przez `loss(param)` i wywołanie na modelu.
2. Które parametry obejmuje wywołanie na modelu: bias, wagi z `decay_exempt`, wspólna waga (raz), regularyzator warstwy i modelu z `combine_mode`.
3. K-395: `MaxNorm` po kroku optymalizatora w `Trainer` ogranicza normę wzdłuż podanej osi, a wagi poniżej progu zostawia bez zmian.
4. K-396: `GroupLasso` liczy Σ√|g|·‖W_g‖₂ po grupach (wiersze lub filtry). Podaj w teście przyjęty wzór i źródło. Gradient dla zerowej grupy bez NaN.
5. K-397: `SharpnessAware` powstaje i daje gradient. Porównaj ze wzorem z docstringa. Jeśli wzór wymaga drugiej pochodnej, zgłoś to i zostaw klasę zamrożoną (D-008).
6. `CompositeRegularizer` i operator `+`: suma kar, zagnieżdżenie. Dodawanie nie zmienia składników.
7. Trening z regularyzatorem w `Trainer`: wagi po 3 krokach jak w torch, także z akumulacją i AMP (marker `gpu`).
8. K-482 (D-100), niezależne od regularyzatorów: konstruktory strat zgłaszają `ValueError` z nazwą argumentu, wartością i zakresem dla `Huber(delta <= 0)`,
   `Focal(alpha <= 0)`, `Focal(gamma < 0)`, `Dice(smooth < 0)`, `KLDivergence(eps <= 0 lub eps >= 0.5)`, `CosineSimilarity(eps <= 0)`, `IoU(eps <= 0)`,
   `Triplet(margin <= 0)` i `Triplet(eps < 0)`, także dla NaN. Granice `gamma = 0`, `smooth = 0` i Triplet `eps = 0` działają, a wartości domyślne się nie zmieniają.
   `Dice(smooth=0)` z pustą maską i zerową predykcją daje NaN, co opisuje docstring.
Kontrola czułości: brak czynnika λ, norma bez pierwiastka, WWᵀ zamiast WᵀW, pominięta część kary w Composite, MaxNorm zwracający nową tablicę, bias w karze,
`gamma <= 0` zamiast `gamma < 0` w Focal, warunek `delta < 0` zamiast `not delta > 0` w Huber (przepuszcza 0 i NaN).
```

#### F3.25N — naprawa regularyzatorów wag

**Agent · effort:** Codex · high

```text
Zadanie F3.25N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-298, K-395, K-396, K-397, K-482 i K-564–K-566 oraz wszystkie xfaile dodane w F3.25 (Z-123). Zakres zmian: pliki z promptu F3.25 i fisher_logit_trace.py (tylko konstruktor),
a w train/trainer.py tylko wywołanie rzutowania po kroku. Dla K-482 tylko konstruktory i docstringi w nn/loss/loss.py.
- K-298: pracuj na `param.to_compute()` albo na operacjach z `ops`, jak `L1`.
- K-395: rzutowanie zapisuje wynik w miejscu do wag (`data[...]`) po kroku optymalizatora. `Trainer` woła je dla regularyzatorów, które je mają.
- K-396: zachowaj nazwę klasy i zastąp kopię `GradientHook` prawdziwą karą. Zmianę konstruktora zapisz w dzienniku decyzji.
- K-397: `super().__init__()` w obu klasach. Różniczkowanie kary `SharpnessAware` zostaje zamrożone (D-008): pochodna λ‖∇L‖² po wagach to 2λ H(L)∇L,
  więc wymaga drugiego rzędu. Naprawa obejmuje tylko inicjalizację i `state_dict`, wartość kary sprawdza `test_sharpness_value`, a gradientu kary nie dopisuj.
- K-564: wywołanie `InformationBottleneck` na modelu pobiera parę `mu`, `logvar` z modelu, jak opisuje docstring, i przekazuje ją do `loss(mu, logvar)`.
  Model bez tej pary zgłasza czytelny błąd. Dalej obowiązuje K-298.
- K-565: globalna kara w `BaseRegularizer.__call__` pomija biasy i parametry z `decay_exempt` (parametru albo warstwy, jak `_get_weight_decay` w optymalizatorach).
  Kryterium rozpoznania biasu opisz w docstringu i w opisie commita. Lokalny regularyzator warstwy albo parametru nadal działa według `combine_mode`.
- K-566 (Z-123): `CompositeRegularizer` na modelu przechodzi po parametrach raz. Kara globalna to suma `loss(p)` składników, a lokalną karę warstwy
  albo parametru dolicza się raz dla całej kompozycji, według `combine_mode` kompozytu. `combine_mode` składników nie ma znaczenia w kompozycie,
  co opisuje docstring. Dodawanie i zagnieżdżanie nadal nie zmienia składników.
- K-482 (D-100): walidacja w `__init__` strat jak w warstwach, warunki zapisane tak, żeby NaN nie przechodził (`not delta > 0`). Docstringi podają zakresy.
K-398 zostaje otwarte dla F4.
```

##### F3.25N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadań F3.25 (testy) i F3.25N (naprawa) na gałęzi rework: regularyzatory wag. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.25:"` i `git log --oneline --grep="^F3.25N:"`.

Oprócz punktów szablonu sprawdź:
1. Porównaj z torch wartości i gradienty dla losowych kształtów 2D i 4D oraz trening z karą przez 10 kroków, na CPU i GPU.
2. Czy `MaxNorm` działa po odrzuconym kroku AMP i z `decay_exempt`, a wagi wspólne rzutuje raz?
3. Czy kara liczona w `autocast` nie traci precyzji dla małych λ?
4. K-482: czy każda granica z D-100 zgłasza czytelny `ValueError`, a wartości dopuszczalne na granicy (`gamma = 0`, `smooth = 0`) dalej działają?
5. K-564–K-566 (Z-123): lokalna kara warstwy i parametru liczona raz w kompozycji z dwoma i trzema składnikami, także zagnieżdżonej, w obu `combine_mode`.
   Bias i `decay_exempt` poza karą globalną, także w kompozycji i przy wadze wspólnej. `InformationBottleneck` na modelu i w kompozycji.
   Różniczkowanie `SharpnessAware` nadal zamrożone (D-008).
```

#### F3.25a — jednostki wag w regularyzatorach, MaxNorm na GPU i kara w `autocast` (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.25a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md D-110, D-119, D-120, K-567, K-568, K-569 oraz „Przegląd F3.25N-C”.
Zakres testów: tests/nn/regularizers/test_regularizers.py (istniejących testów nie zmieniaj).
Zakres naprawy: lunarlearn/nn/regularizers/: base_regularizer.py, group_lasso.py, orthogonal.py, nuclearnorm.py, spectralnorm.py, maxnorm.py, composite.py
i information_bottleneck.py. Warstwy, `Parameter`, optymalizatory i `Trainer` bez zmian, chyba że naprawa bez nich jest niemożliwa (wtedy opisz powód w commicie).

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K.
1. K-567 (D-120): GroupLasso, Orthogonal, NuclearNorm i SpectralNorm (`n_iter=32`) na wagach prawdziwych warstw: `Conv1D`, `Conv2D` i `Conv3D` z groups 1 i 2,
   `Conv2DTranspose` z groups 1 i 2 oraz `Dense` i `Dense(transpose_weight=True)`. Wartość i gradient w float64 przez `loss(layer.W)` i wywołanie na modelu,
   jak w `test_penalty`. Wyrocznia: wzór z docstringa w torch na macierzy (liczba jednostek, reszta), z wagą przełożoną do układu torch: `ConvND` (G, F/G, C/G, *k)
   → `reshape(F, C/G, *k)`, `ConvTransposeND` (G, C/G, F/G, *k) → jednostka to filtr wyjściowy (oś F/G w każdej grupie). Goły `Parameter` bez `unit_axes` nadal
   jak dziś (oś 0, istniejący `test_penalty`).
2. D-120, MaxNorm: domyślna oś na warstwie `Dense` ogranicza wiersz (wagi wchodzące do neuronu), na `Conv2D` i `Conv2DTranspose` normę filtra. Rzut po kroku w `Trainer`
   jak w torch (`w / max(1, ‖w‖ / c)` po jednostce). Jawne `axis` (0, 1 i krotka) działa jak dotąd. Wektor z `unit_axes=()` w karze lokalnej: norma całego wektora.
3. K-568, marker `gpu`: MaxNorm utworzony przy backendzie CPU, potem `use_gpu`, `project` na wagach CuPy daje wynik jak na CPU, wagi zostają na GPU. To samo dla
   pozostałych kar z pkt 1 (wartość i gradient).
4. K-569, marker `gpu`: L1, L2, ElasticNet, GroupLasso, Orthogonal i NuclearNorm z λ = 1e-4, 1e-6 i 1e-8 wywołane na modelu wewnątrz `autocast` (float32, wagi ~0,05):
   wynik w float32, wartość i gradient względem float64 jak bez `autocast` (tolerancja float32). Także kompozyt z InformationBottleneck.
Kontrola czułości: reshape po osi 0 zamiast po jednostkach, oś jednostki zamiast osi redukcji w MaxNorm, pominięte grupy przy groups=2, kolejność osi transponowanej
konwolucji (C/G zamiast F/G), `max_norm` jako tablica z konstruktora, kara liczona na kopii float16.

COMMIT 2 — naprawa.
- K-567 (D-120): wspólny pomocnik w base_regularizer.py zwraca macierz (jednostki, reszta) z `param.unit_axes` tak jak `BaseOptimizer._unit_reduce_axes` (D-110):
  osie jednostki na początek, potem spłaszczenie. `unit_axes=None` → oś 0 jak dziś, `unit_axes=()` → jedna jednostka. Używają go GroupLasso, Orthogonal, NuclearNorm
  i SpectralNorm. MaxNorm: `axis=None` jako wartość domyślna, norma po osiach spoza `unit_axes`, jawne `axis` bez zmian. Docstringi opisują jednostkę i przykład dla
  `Dense` i `Conv2D`. Zmianę wartości domyślnej dopisz do D-120.
- K-568: MaxNorm porównuje i skaluje z progiem na urządzeniu i w dtype wag (liczba albo tablica z `get_array_module(data)`), bez stanu backendu z konstruktora.
- K-569: kara liczona na wagach głównych także w `autocast` (np. `amp._suspend_casting()` w `__call__` regularyzatora, kompozytu i InformationBottleneck), w jednym
  miejscu, bez kopiowania w każdej klasie. Jeśli `loss(param)` wywołane wprost w `autocast` wymaga osobnej zmiany w każdej klasie, ogranicz naprawę do `__call__`
  i opisz to w docstringu `loss` oraz w commicie.
Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Uzupełnij angielskie docstringi zmienionych klas.
```

##### F3.25a-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.25a na gałęzi rework: jednostki wag w regularyzatorach, MaxNorm na GPU i kara w `autocast`. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompt F3.25a. Zakres: commity z `git log --oneline --grep="^F3.25a:"`.

Oprócz punktów szablonu sprawdź:
1. Kary i MaxNorm na wagach `Conv1D`–`Conv3D`, transponowanych i `Dense` (także `transpose_weight`), groups 1, 2 i 4, losowe kształty, wartość i gradient z torch
   na CPU i GPU, oraz trening 10 kroków w `Trainer` z MaxNorm i GroupLasso na sieci z `Conv2D`.
2. Wagi rekurencyjne (`unit_axes=(1,)`) i parametry normalizacji (`unit_axes=()`) w karze lokalnej: jednostka zgodna z D-110 i D-120.
3. MaxNorm i pozostałe kary utworzone przed `use_gpu` oraz kara w `autocast` przy małych λ, także w kompozycie i przy wywołaniu `loss(param)` wprost.
4. Diff testów w naprawie: wyłącznie zdjęte markery xfail.
```

#### F3.25b — dtype λ, KL i `loss` w precyzji wag głównych, jednostka wektora (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F3.25b (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md D-110, D-111, D-120, D-121, K-570–K-573 oraz „Przegląd F3.25a-C”.
Zakres testów: tests/nn/regularizers/test_regularizers.py (istniejących testów nie zmieniaj). Jeśli istniejący test oczekuje dla gołego wektora 1D osi 0,
przerwij i zgłoś: D-121 zmienia to oczekiwanie.
Zakres naprawy: lunarlearn/nn/regularizers/: base_regularizer.py, l1.py, l2.py, elasticnet.py, orthogonal.py, nuclearnorm.py, spectralnorm.py, maxnorm.py,
group_lasso.py (tylko docstring), information_bottleneck.py i composite.py (tylko docstring). `amp`, warstwy, `Parameter`, optymalizatory i `Trainer` bez zmian.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K.
1. K-570, marker `gpu`: L1, L2, ElasticNet, Orthogonal, NuclearNorm, SpectralNorm i L1 + (L2 + GroupLasso) utworzone przy backendzie CPU w float64, potem `use_gpu`
   i `set_dtype("float32")`. Wywołanie na modelu z wagą `Dense` zwraca wynik float32 na GPU, wartość i gradient jak w torch (tolerancja float32).
   `state_dict` i `load_state_dict` zachowują λ.
2. K-571, marker `gpu`: `mu` i `logvar` float16 (wyjście kodera `Dense` w `autocast`). `InformationBottleneck` z λ = 1e-4 i 1e-8, sam i w kompozycie z L2,
   wywołany na modelu w `autocast` i poza nim oraz przez `loss(mu, logvar)`: wynik float32, wartość w jednostkach λ jak w torch float64 na tych samych statystykach
   (wartości float16 zamienione na float64). Gradient po `mu` i `logvar` sprawdź dla λ = 1e-4. Przy λ = 1e-8 gradient aktywacji float16 wymaga skalowania straty,
   co jest poza zakresem.
3. D-121 (K-572): goły `Parameter` 1D bez `unit_axes`. Domyślny `MaxNorm(2)` na [3, 4] daje [1.2, 1.6], GroupLasso λ√n‖w‖, Orthogonal liczy macierz (1, n),
   NuclearNorm i SpectralNorm λ‖w‖. Wartość i gradient z torch. Parametr co najmniej 2D bez oznaczenia działa jak dotąd (oś 0 to jednostka), a jawne `axis=0`
   w MaxNorm na wektorze daje normę całego wektora.
4. K-573, marker `gpu`: `loss(W)` wywołane wprost w `autocast` dla L1, L2, ElasticNet, GroupLasso, Orthogonal, NuclearNorm, SpectralNorm i kompozytu,
   λ = 1e-4, 1e-6 i 1e-8: wynik float32, wartość i gradient w jednostkach λ jak w `test_autocast_penalty`. Stan `autocast` jest przywrócony po wywołaniu,
   także po wyjątku w `loss`.
Kontrola czułości: λ jako tablica `backend.DTYPE` z konstruktora, KL bez rzutowania statystyk, ndim ≤ 1 bez oznaczenia jako oś 0, `loss` jednej podklasy bez
wyłączenia rzutowania, stan `autocast` nieprzywrócony po wyjątku.

COMMIT 2 — naprawa.
- K-570: konstruktory zapisują λ jako liczbę Pythona (`float(lam)`), jak GroupLasso. Bez stanu backendu z konstruktora (AGENTS.md §6).
- K-571: `InformationBottleneck.loss` rzutuje `mu` i `logvar` o precyzji niższej niż `backend.DTYPE` na `backend.DTYPE` przez `Tensor.astype`, który zachowuje graf.
  Obejmuje to także wywołanie na modelu i w kompozycie.
- D-121 (K-572): `_unit_axes` w base_regularizer.py dla ndim ≤ 1 i `unit_axes=None` zwraca jedną jednostkę `()`, jak `BaseOptimizer._unit_reduce_axes`.
  Docstringi MaxNorm i BaseRegularizer: oś 0 bez oznaczenia to jednostka, a redukcja idzie po pozostałych osiach. Wektor bez oznaczenia to jedna jednostka.
  `axis=0` przywraca dawną redukcję.
- K-573: `loss` każdej podklasy liczy się z wyłączonym rzutowaniem (`amp._suspend_casting()`), w jednym miejscu w base_regularizer.py
  (np. `__init_subclass__` owijający `loss`), bez osobnej zmiany w każdej klasie. `__call__` zostaje bez zmian. Owijanie obejmuje też klasy zamrożone (D-008)
  i czekające na K-398. Ich plików nie zmieniaj, a wpływ na nie (tylko precyzja) opisz w commicie. Docstringi `loss` mówią, że kara liczy się na wagach
  głównych także w `autocast`. Usuń zdania „Direct calls inherit autocast”.
Zmiany zachowania dopisz do D-121. Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Uzupełnij angielskie docstringi zmienionych klas.
```

##### F3.25b-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.25b na gałęzi rework: dtype λ, KL i `loss` w precyzji wag głównych, jednostka wektora (D-121). Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompt F3.25b. Zakres: commity z `git log --oneline --grep="^F3.25b:"`.

Oprócz punktów szablonu sprawdź:
1. Kary utworzone przed `use_gpu` i `set_dtype` w obu kierunkach (float64 → float32 i float32 → float64) oraz trening w `Trainer` z AMP i karą: strata w dtype wag głównych.
2. Model z koderem i `InformationBottleneck` (λ = 1e-8) w `Trainer` z AMP i skalowaniem straty: wagi kodera po kilku krokach jak w pętli torch.
3. D-121: goły wektor i skalar dla wszystkich kar i MaxNorm z torch. Wyniki na wagach warstw (`Dense`, `Conv*`, rekurencyjnych, normalizacji) bez zmian względem F3.25a.
4. `loss(param)` wprost w `autocast` dla wszystkich klas z zakresu, także w zagnieżdżonym kompozycie. Stan `autocast` po wyjątku. Klasy zamrożone działają jak przed zmianą
   poza precyzją.
5. Diff testów w naprawie: wyłącznie zdjęte markery xfail.
```

#### F3.26 — WeightNorm i SpectralNorm (T)

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.26 (typ T — tylko testy). Szablon: docs/PLAN.md §5.1 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Zakres: lunarlearn/nn/normalization/weightnorm.py i spectralnorm.py oraz nn/layers/spectralnorm.py → tests/nn/normalization/test_reparametrization.py
i tests/nn/layers/test_spectralnorm.py, a dla pkt 8 lunarlearn/nn/layers/recurrent_base.py → tests/nn/layers/test_recurrent.py (istniejących testów nie zmieniaj).
Wyrocznia: `torch.nn.utils.parametrizations.weight_norm` i `spectral_norm`.
Przeczytaj w docs/STATUS.md D-007, D-077, D-099, K-015, K-097, K-399, K-400 i K-480.

1. K-097 i K-399, `WeightNorm`: w = g·v/‖v‖ z normą po wszystkich osiach poza `dim`. `Dense` i `Conv2D`: wynik i gradienty g oraz v jak w torch.
   Waga warstwy pełni rolę v, więc osobny parametr v nie powinien istnieć, a `parameters()` podaje v i g raz. Wiersz z samych zer nie daje NaN.
   D-111 (Z-114): v zachowuje `unit_axes` wagi warstwy (`Dense(transpose_weight=True)` (1,), `Conv2D` (0, 1)), a g ma `unit_axes == ()`.
2. K-015 i K-097, `SpectralNorm`: W/σ, gdzie σ = uᵀWv, a u i v są stałymi. Po tej samej liczbie iteracji i z tym samym u wynik i gradient W jak w torch.
   Dla gradientu G względem W/σ ma wyjść (G − ⟨G, W/σ⟩·u·vᵀ)/σ. Porównaj go też z gradientem numerycznym.
3. K-400: waga konwolucji `(G, out, in, *k)` spłaszczona do (out, reszta). σ po wielu iteracjach równa największej wartości osobliwej z `torch.linalg.svdvals`.
4. W treningu u zmienia się raz na forward, w ewaluacji zostaje. u jest w `state_dict`, nie jest parametrem i przenosi się CPU ↔ GPU.
5. K-400 i D-007, warstwa `SpectralNorm(Dense(64))` i `SpectralNorm(Conv2D(...))`: opakowana warstwa liczona raz na forward (licznik wywołań), także przy
   leniwej inicjalizacji. Parametry, stan i tryby opakowanej warstwy są widoczne przez opakowanie.
6. K-097: dwa modele wczytane z jednego stanu nie dzielą tablic ani gradientów.
7. Trening przez 5 kroków jak w torch. Marker `gpu`: to samo w float32 i w `autocast`.
8. K-480 (D-099), niezależne od normalizacji: `LSTM(4)` z `initial_state` jako jeden tensor (N, 4) dla N = 2 i N = 3, a także krotka z jednym albo trzema
   tensorami → `ValueError`, którego komunikat mówi, że LSTM oczekuje pary (h, c). Para o złym kształcie h albo c → komunikat nazywa ten element i podaje
   oba kształty. RNN i GRU z jednym tensorem działają jak dziś.
Kontrola czułości: norma po osi `dim` zamiast po pozostałych, σ bez gradientu, u aktualizowane w ewaluacji, zamienione u i v, waga spłaszczona po złej osi, podwójny forward,
LSTM bez kontroli pary, komunikat LSTM bez nazwy h lub c.
```

#### F3.26N — naprawa WeightNorm i SpectralNorm

**Agent · effort:** Codex · xhigh

```text
Zadanie F3.26N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F3” w §6.
Napraw: K-015, K-097, K-399, K-400, K-480 i K-575–K-577 oraz wszystkie xfaile dodane w F3.26. Kontrakt: D-007, D-077, D-099 i prompt F3.26.
K-576 i K-577 są dziś zasłonięte przez K-097: po naprawie K-097 sprawdź je wprost (wpisy K w STATUS.md i sekcja F3.26 w STATUS.md).
Zakres zmian: lunarlearn/nn/normalization/ i nn/layers/spectralnorm.py, a w core/tensor/ tylko miejsce, w którym warstwa pobiera znormalizowaną wagę.
Dla K-576 także minimalna zmiana w nn/layers/base_layer.py (`_apply_param_settings`, Z-127). Dla K-480 tylko nn/layers/recurrent_base.py.
- K-015 (D-077): nie implementuj `skip_grad`. W/σ licz operacjami z grafu. Iterację potęgową dla u i v licz w `no_grad()` albo na tablicach, tak żeby u i v
  były stałymi bez grafu, a nie operacjami z grafu zakończonymi `detach` (wstęp „Faza F3”, K-421; tak robi dziś `nn/layers/spectralnorm.py:28,35`).
  Usuń użycie flagi w `SpectralNorm`.
- K-399: usuń osobny parametr v. W wagi warstwy pozostaje kierunek, a g jest nowym parametrem oznaczonym jako wektor (`unit_axes = ()`, D-111).
- K-400: warstwa-wrapper korzysta z `nn/normalization/spectralnorm.py`, bez drugiej implementacji iteracji potęgowej (D-007).
- `load_state_dict` kopiuje dane i gradienty na urządzenie modelu. K-575: u wczytuj na urządzenie docelowego u, a nie przez xp bieżącego backendu
  (stan z GPU wczytany do modelu na CPU).
- K-576 (Z-127): u zmienia się tylko w trybie treningu warstwy, także gdy normalizację podpięto przez `set_param` bez wrappera. Sama flaga autograd
  nie rozróżnia treningu i ewaluacji: `eval()` z aktywnym grafem też nie zmienia u. W `BaseLayer._apply_param_settings` wolno tylko przekazać
  normalizacji właściciela (warstwę) albo równoważny dostęp do jej bieżącego trybu. Nie zmieniaj przy tym innych ustawień ani API `set_param`.
- K-577: g tworzony przez `WeightNorm` dziedziczy ustawienia wagi z `set_param` (`frozen`, `decay_exempt`, `lr_scale`), tak żeby zamrożenie
  wagi zamrażało też skalę. `unit_axes` g zostaje `()` (D-111).
Jeśli potrzebna jest większa zmiana w `Parameter` niż jeden punkt pobrania wagi, zatrzymaj się i opisz warianty.
- K-480 (D-099): `RecurrentBase.forward` sprawdza przed rozpakowaniem, że stan LSTM to para (h, c), i zgłasza `ValueError` z tą informacją.
  `_check_state_shape` dostaje nazwę elementu (h albo c), która trafia do komunikatu.
W opisie commita wyprowadź gradient W/σ(W) i pokaż, który składnik ginie po odłączeniu σ.
```

##### F3.26N-C — przegląd krzyżowy (zalecany)

**Agent · effort:** Claude Code · xhigh

```text
Przegląd krzyżowy zadań F3.26 (testy) i F3.26N (naprawa) na gałęzi rework: WeightNorm, SpectralNorm i warstwa-wrapper. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompty tego zadania. Zakres: commity z `git log --oneline --grep="^F3.26:"` i `git log --oneline --grep="^F3.26N:"`.

Oprócz punktów szablonu sprawdź:
1. Porównaj z torch losowe warstwy (`Dense`, `Conv1D`–`Conv3D`, grupy), wynik, gradienty i 20 kroków treningu, na CPU i GPU.
2. Czy zanik wag, `frozen`, `state_dict` i współdzielenie wag działają po nałożeniu normalizacji?
3. Czy forward w `no_grad` i w `eval()` nie zmienia u, a dwa forwardy w jednym grafie dają poprawny gradient?
4. Czy flaga `skip_grad` nie jest już nigdzie używana? Jeśli została w rdzeniu, zgłoś ją do usunięcia.
5. K-480: czy komunikaty LSTM o parze (h, c) i o kształcie h lub c są jasne, a RNN i GRU działają bez zmian?
6. K-575–K-577 (Z-127): czy stan u z GPU wczytuje się do modelu na CPU i odwrotnie? Czy SpectralNorm podpięty przez `set_param`, bez wrappera,
   nie zmienia u po `eval()`, także z aktywnym grafem? Czy g z `WeightNorm` ma `frozen`, `decay_exempt` i `lr_scale` wagi, a zamrożona waga
   nie zmienia skali w kroku optymalizatora? Czy zmiana w `nn/layers/base_layer.py` jest minimalna i nie zmienia innych ustawień `set_param`?
```

#### F3.26a — jednostka wagi w normalizacjach, `initialize` wrappera, komunikat LSTM (T+N)

**Agent · effort:** Codex · high

```text
Zadanie F3.26a (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F3” w §6 i w docs/STATUS.md D-007, D-110, D-111, D-120, D-122, K-578–K-580 oraz „Przegląd F3.26N-C”.
Zakres testów: tests/nn/normalization/test_reparametrization.py, tests/nn/layers/test_spectralnorm.py i tests/nn/layers/test_recurrent.py.
Istniejących testów nie zmieniaj, z dwoma wyjątkami:
(1) D-122 zmienia wyrocznię wrappera na splocie grupowym. W `test_wrapper_against_torch` i `test_wrapper_five_steps` (przypadek conv) przestaw ją na układ
    jednostek i oznacz te przypadki xfail(strict=True) z K-578.
(2) Usuń nieaktualne komentarze o K-097 i K-400 przy zdjętych xfail (test_reparametrization.py, test_spectralnorm.py).
Testy z jawnym `dim` (int) zostają bez zmian, bo jawne `dim` działa jak dotąd.
Zakres naprawy: lunarlearn/nn/normalization/weightnorm.py i spectralnorm.py, nn/layers/spectralnorm.py, nn/layers/recurrent_base.py (tylko komunikat K-580).
`Parameter`, `BaseLayer`, `CheckpointBlock`, regularyzatory i optymalizatory bez zmian.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K.
1. K-578 (D-122): `set_param("W", normalization=cls)` bez `dim`, dla `WeightNorm` i `SpectralNorm`, na następujących warstwach: `Dense` z `transpose_weight`
   i bez, `Conv1D`–`Conv3D` oraz `Conv1DTranspose`–`Conv3DTranspose`, każda z groups 1 i 2. Wyrocznia:
   - `Dense`: natywny `nn.Linear`;
   - `ConvND`: natywny `nn.Conv{1,2,3}d(groups=G)` z wagą `W.flatten(0, 1)` oraz `weight_norm` albo `spectral_norm` z dim=0;
   - `ConvTransposeND`: wzór na wadze w układzie jednostek (G·out/G wierszy), a przy groups 1 także natywny `ConvTranspose*d`
     z `weight_norm(dim=1)` i `spectral_norm(dim=1)`;
   - u przekazuj do torch tak jak w istniejących testach.
   Porównaj wynik oraz gradienty x, W, g i b, a także u po 2 krokach SGD. g ma osie jednostek, a na pozostałych osiach rozmiar 1 (`Conv2D`: (G, out/G, 1, 1, 1)),
   i `unit_axes == ()`. Długość u to liczba jednostek. Wrapper `SpectralNorm(layer)` daje ten sam wynik co `set_param` bez `dim`.
   Goły `Parameter` 2D z `unit_axes=None` dostaje oś 0 jak dziś. Z `unit_axes=()` cały tensor jest jedną jednostką: g ma kształt (1, …, 1), a σ = ‖w‖.
   Krotka `dim` działa jak `unit_axes` o tych osiach. `dim` spoza zakresu albo powtórzona oś daje `ValueError`.
   Marker `gpu`: `Conv2D` z groups 2 dla obu klas w float32.
2. K-579: `SpectralNorm(Dense(3)).initialize((4,))` i `CheckpointBlock(SpectralNorm(Dense(3))).initialize((4,))` tworzą W z normalizacją bez forwardu.
   Następny forward daje ten sam wynik i to samo u co warstwa zainicjalizowana leniwie z tym samym stanem. `output_shape` wrappera jest równe `output_shape`
   warstwy po `initialize` i po forwardzie. Wrapper nadal wywołuje warstwę raz na forward.
3. K-580: komunikat o parze LSTM podaje otrzymany typ oraz kształt (tensor) albo długość (krotka, lista).
Kontrola czułości: domyślne `dim=0`, tylko ostatnia oś jednostki (dawne `dim=None`), oś grup za osią out w wierszach macierzy, g bez jedynek na osiach redukcji,
`initialize` wrappera bez delegacji, `output_shape` bez kopiowania, komunikat LSTM bez otrzymanej wartości.

COMMIT 2 — naprawa.
- K-578 (D-122): `WeightNorm(param, dim=None, epsilon=1e-8)` i `SpectralNorm(param, dim=None, n_iter=1, epsilon=1e-12)`. `dim=None` oznacza osie
  `param.unit_axes` (`None` → (0,), `()` → jedna jednostka). Jawne `dim` może być liczbą albo krotką liczb i wskazuje te osie.
  `WeightNorm` redukuje po pozostałych osiach z `keepdims`. `SpectralNorm` przestawia osie jednostek na początek i spłaszcza wagę do (liczba jednostek, reszta),
  jak `_unit_matrix` w nn/regularizers/base_regularizer.py (D-120). Nie importuj z regularyzatorów, jeśli powstaje cykl. Wtedy wystarczy mały pomocnik lokalny.
  Iteracja potęgowa zostaje tylko w nn/normalization/spectralnorm.py (D-007). Wrapper nie podaje `dim`. Docstringi opisują jednostki i układ splotów
  oraz różnicę względem torch dla grupowych splotów transponowanych.
- K-579: `SpectralNorm.initialize(input_shape)` deleguje do `self.layer.initialize(input_shape)`, a normalizację podpina `set_param` z konstruktora wrappera.
  Podpięcie do gotowej W przenieś do metody prywatnej. `output_shape` wrappera bierz z warstwy. Konstruktor bez zmian.
- K-580: np. `LSTM initial_state must be a pair (h, c) of hidden and cell states, got Tensor of shape (2, 4)`.
Zmiany zachowania dopisz do D-122. Na końcu `pytest`, `pytest -m "gpu and not slow"` i `ruff check lunarlearn tests`. Uzupełnij angielskie docstringi zmienionych klas.
```

##### F3.26a-C — przegląd krzyżowy (opcjonalny)

**Agent · effort:** Claude Code · high

```text
Przegląd krzyżowy zadania F3.26a na gałęzi rework: jednostka wagi w normalizacjach (D-122), `initialize` wrappera, komunikat LSTM. Zmiany napisał inny agent.
Szablon: docs/PLAN.md §5.4 — obowiązuje w całości, razem z dopisywaniem testów (D-076).
Przeczytaj też wstęp „Faza F3” w §6 i prompt F3.26a. Zakres: commity z `git log --oneline --grep="^F3.26a:"`.

Oprócz punktów szablonu sprawdź:
1. Losowe `Dense`, `Conv1D`–`Conv3D` i `Conv1DTranspose`–`Conv3DTranspose` z groups 1, 2 i 4, bez `dim`. Wynik, gradienty i 20 kroków SGD porównaj z natywnym torch
   (zwykłe sploty i `Dense`) albo z wyrocznią w układzie jednostek (sploty transponowane), na CPU i GPU. Regularyzator i normalizacja SpectralNorm muszą dawać
   na tej samej wadze ten sam σ po zbieżności.
2. Jawne `dim` (int) daje wynik sprzed zmiany, a `unit_axes` None i () działają jak w D-122.
3. `initialize(input_shape)` wrappera: wywołanie wprost, w `CheckpointBlock` i po `load_state_dict` do leniwej warstwy. Jeden forward warstwy na wywołanie wrappera.
4. Diff testów. W commicie testów dozwolone są tylko zmiana wyroczni wrappera dla splotu grupowego i komentarze opisane w prompcie. W naprawie wyłącznie zdjęte markery xfail.
```

#### F3.27 — punkt kontrolny F3 (R)

**Agent · effort:** Claude Code · xhigh · **pod RTX 4090** (pod tworzy i zatrzymuje właściciel, `docs/REMOTE_GPU.md` §5, D-090)

```text
Punkt kontrolny po fazie F3 (zadanie F3.27). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów.

Dodatkowo:
- potwierdź M2 i M3 na aktualnym kodzie, bo F3.14b i F3.15–F3.26a zmieniały rdzeń, `Trainer`, schedulery i optymalizatory. Pełne treningi uruchom na podzie
  (`start`, AGENTS.md §4.1) i porównaj z wynikami RTX 4090 z F3.6 i F3.13. Powtórz pomiar K-421 z „Punktu kontrolnego F3.14” w STATUS.md;
- rozpisz F4 na podstawie szkicu z §4: tabela i sekcja „Faza F4” w §6 z promptami T, N i `<ID>-C`, na końcu punkt kontrolny F4;
- przed pisaniem promptów wykonaj sondę każdej części F4: callbacki, metryki, History, zapis i odczyt, FreezeManager. Wpisz do promptów wszystkie
  otwarte K, które STATUS.md §6 kieruje do F4, w tym K-023, K-272, K-286, K-302, K-305, K-328, K-398 i K-574;
- usunięcie nieużywanego `self.skip_grad = False` z `core/tensor/tensor.py` (Z-128) dopisz do promptu pierwszego zadania F4, które zmienia ten plik;
- sprawdź, czy K-013, K-060, K-162, K-169, K-203, K-265, K-269, K-270, K-271, K-288, K-304, K-332, K-351, K-355 i K-366 są zamknięte, a pozostałe
  części mają zadanie;
- oceń D-076 (testy dopisywane w przeglądach C), zadania T+N i podział optymalizatorów na trzy grupy;
- sprawdź czas `pytest` (limit 2 min), `pytest -m "gpu and not slow"` lokalnie i pełnego `pytest -m gpu` na podzie (D-094);
- zaproponuj merge `rework` → `main` po F3. Sam go nie wykonuj.
Commit po akceptacji: "plan: checkpoint F3".
```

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

#### F4.2 — stan kar złożonych, `History`, serializacja i `GradsLogger` (T+N)

**Agent · effort:** Codex · medium

```text
Zadanie F4.2 (typ T+N: najpierw commit z testami, potem commit z naprawą). Szablony: docs/PLAN.md §5.1 i §5.2.
Przeczytaj też wstęp „Faza F4” w §6 i w docs/STATUS.md D-123, K-234, K-574 i K-588.
Zakres testów: tests/nn/regularizers/test_regularizers.py, tests/utils/loggers/test_history.py, tests/utils/loggers/test_grads_logger.py (nowy)
i tests/utils/test_serialization.py.
Zakres naprawy: lunarlearn/nn/regularizers/base_regularizer.py (oraz `state_dict` kar złożonych, jeśli mają własne), utils/loggers/history.py,
utils/loggers/grads_logger.py i utils/serialization.py.

COMMIT 1 — testy, bez zmian w kodzie biblioteki. Testy, które padają na obecnym kodzie, oznacz xfail(strict=True) z K.
1. K-574 (Z-126): stan ElasticNet i kompozytu L1 + (L2 + GroupLasso) z λ = 0,17 i 0,34 wczytany do kar o tych samych składowych z λ = 0,01 i 0,02 odtwarza λ
   i wartość kary (wzór w torch). Stan prostej kary (L1, L2, GroupLasso) zachowuje dotychczasowy płaski format. Inna struktura składowych daje `ValueError`
   ze ścieżką składowej (D-123).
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
Kontrola czułości: λ składowej pominięte w stanie, kolumny CSV z pierwszego rekordu, pole puste zapisane jako 0, część urojona odrzucona, statystyka gradientu
z poprzedniego kroku, norma zamiast średniej.

COMMIT 2 — naprawa.
- K-574: `BaseRegularizer.state_dict` i `load_state_dict` zapisują składowe kar złożonych jako stan zagnieżdżony pod nazwami składowych. Prosta kara zostaje
  w płaskim formacie, a stary płaski stan kary złożonej (sam `combine_mode`) wczytuje się bez błędu.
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
3. Diff testów w commicie naprawy: tylko zdjęte markery xfail.
```

#### F4.3 — zapis i wznowienie treningu [PLAN]

Plan powstaje w `docs/plans/F4.3.md`. Sesje E wykonuje Codex z effortem z pliku planu. Po każdej sesji przegląd F4.3-C.

##### F4.3-P — plan

**Agent · effort:** Claude Code (Opus) w plan mode · xhigh

```text
Zadanie F4.3 — etap P (planowanie, [PLAN]). Pracujesz w trybie planowania: nie zmieniaj kodu ani testów.
Szablon: docs/PLAN.md §5.7. Przeczytaj docs/STATUS.md (D-058, D-064, D-069, D-075, D-123, D-124; K-272; „Punkt kontrolny F3”, wpisy F4.1, F4.1N i F4.2),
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
4. ModelCheckpoint (zapis z F4.3): plik w `tmp_path`, `save_best_only=True` zapisuje tylko przy poprawie, `False` co `period` epok. Brak metryki przy `save_best_only`:
   ostrzeżenie i brak zapisu. Odczyt pliku funkcją z F4.3 daje model z wyjściami z tej epoki.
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
- EarlyStopping i ModelCheckpoint dziedziczą po `Callback`. Najlepszy stan trzymaj jako kopię `model.state_dict()` w pamięci. ModelCheckpoint zapisuje funkcją z F4.3,
  a statyczne `ModelCheckpoint.load` zastąp odczytem z F4.3 albo usuń, opisując to w D-124.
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
Napraw: K-581, K-582, K-583 i K-584 oraz wszystkie xfaile dodane w F4.5. Kontrakt: D-125 i prompt F4.5.
Zakres zmian: lunarlearn/train/metrics/basemetric.py, accuracy.py, precision.py, recall.py, f1_score.py, top_k_accuracy.py, auroc.py, auprc.py, mse.py, mae.py, rmse.py,
r2_score.py i utils.py (pomocniki klasyfikacji).
- `BaseMetric` zbiera statystyki wystarczające (liczniki TP, FP i FN na klasę, sumy błędów i liczbę próbek, a dla AUROC i AUPRC wyniki i etykiety), a `value()` liczy z nich
  metrykę. Krotka `(micro, macro, weighted, per_class)` zostaje.
- Tablice wybieraj przez `backend.get_array_module(...)` (AGENTS.md §6), a nie `backend.xp`.
- Liczbę klas ustalaj z szerokości wyników albo z największej etykiety we wszystkich partiach (stan klas rośnie, gdy pojawi się nowa klasa).
W docstringach podaj obsługiwane formaty wejścia i definicje średnich (sklearn).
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
test_text.py i test_image.py (nowe).
Wyrocznia: `sklearn.metrics.jaccard_score` i `f1_score` na spłaszczonych maskach, `torch.nn.functional.cross_entropy` (perplexity = exp straty), `scipy.linalg.sqrtm`
(FID), `scipy.ndimage.gaussian_filter` (SSIM według Wang i in., 2004, okno gaussowskie z docstringu), obliczenia ręczne według publikacji: BLEU (Papineni i in., 2002,
kara za długość i wygładzanie z docstringu), ROUGE-L (Lin, 2004, przez LCS), AP i mAP (definicja i interpolacja z docstringu), Inception Score (Salimans i in., 2016, z logitów).
Przeczytaj w docs/STATUS.md D-125, K-023, K-585, K-586, K-587 i K-593.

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
Kontrola czułości: IoU bez części wspólnej klasy tła (jeśli docstring tak definiuje), AP bez interpolacji, brak kary za długość w BLEU, liczenie n-gramów z nakładaniem
w referencji, LCS zamiast długości LCS, pierwiastek z symetryzowanego iloczynu w FID, KL w odwrotnej kolejności w IS, okno jednorodne w SSIM.
```

#### F4.6N — naprawa pozostałych metryk

**Agent · effort:** Codex · high

```text
Zadanie F4.6N (typ N). Szablon: docs/PLAN.md §5.2 — obowiązuje w całości. Przeczytaj też wstęp „Faza F4” w §6.
Napraw: K-023, K-585, K-586, K-587 i K-593 oraz wszystkie xfaile dodane w F4.6. Kontrakt: D-125 i prompt F4.6.
Zakres zmian: pliki metryk z zakresu F4.6 i ich pomocniki w lunarlearn/train/metrics/utils.py.
- K-585: indeksy całkowite (`xp.arange` na tablicach albo `ops.arange` z typem całkowitym), wynik w float.
- K-586: n-gramy jako krotki tokenów bez rzutowania na `int`. `Tensor` i tablice zamień na listy przed liczeniem.
- K-587: pierwiastek z Σ1·Σ2 jako `sqrtm` iloczynu niesymetrycznego. W NumPy i CuPy przez `sqrt(Σ1)·Σ2·sqrt(Σ1)` (symetryczny, PSD) i ślad, bez dodawania eps
  do wartości własnych. Wzór opisz w komentarzu.
- K-023: zdefiniuj albo zaimportuj brakujące nazwy z modułów definiujących.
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
Napraw: K-590 i K-591 oraz wszystkie xfaile dodane w F4.8. Kontrakt: D-081, D-124, D-126 i prompt F4.8.
Zakres zmian: lunarlearn/core/tensor/parameter.py, nn/optim/optimizers/base_optimizer.py, nn/module.py, train/freezemanager/freezemanager.py
i, jeśli to konieczne, train/trainer.py.
- `Parameter.requires_grad` jako właściwość delegująca do `master.requires_grad`. Zapis stanu zostaje w tym samym formacie.
- `zero_grad` czyści gradient wszystkich parametrów z listy, niezależnie od `requires_grad` i `frozen`.
- `FreezeManager` dziedziczy po `Callback` z F4.4, ustawia `frozen` jak `Module.freeze()`, nie zmienia `requires_grad`. Komunikat `print` zastąp mechanizmem,
  którego używa reszta `train/` (albo usuń, jeśli nie ma odpowiednika), i opisz to w commicie.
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

#### F4.11 — punkt kontrolny F4 (R)

**Agent · effort:** Claude Code · xhigh

```text
Punkt kontrolny po fazie F4 (zadanie F4.11). Szablon: docs/PLAN.md §5.5 — obowiązuje w całości.
Typ R: nie edytuj kodu biblioteki ani testów.

Dodatkowo:
- sprawdź kryterium fazy F4 (§4): uruchom przykład 02 przez 2 epoki z `ModelCheckpoint`, `EarlyStopping` i metryką z F4.7, przerwij po epoce 1 i wznów z pliku
  w nowym procesie (lokalnie, GTX 1060 albo CPU, bez poda); wynik porównaj z przebiegiem bez przerwy;
- sprawdź, czy K-023, K-234, K-272, K-286, K-302, K-305, K-328, K-398, K-447, K-471, K-574 i K-581–K-593 są zamknięte, a D-123–D-127 wdrożone i opisane;
- rozpisz F5 (klasyczne ML) na podstawie szkicu z §4: tabela i sekcja „Faza F5” w §6 z promptami T, N i `<ID>-C`, na końcu punkt kontrolny F5. Przed promptami
  wykonaj sondę każdego podpakietu `ml/` wobec scikit-learn (także K-224 i K-426);
- oceń zadanie [PLAN] F4.3 (podział na sesje, przeglądy po sesjach) i zasadę wspólnego kontraktu przed T (D-129);
- na podstawie F4.10 zaproponuj kolejność optymalizacji w F8;
- sprawdź czas `pytest` (limit 2 min) i `pytest -m "gpu and not slow"`;
- zaproponuj merge `rework` → `main` po F4. Sam go nie wykonuj.
Commit po akceptacji: "plan: checkpoint F4".
```

### Dalej

Prompty dla fazy F5 dopisze punkt kontrolny F4.11 (wpis wyżej). Jeśli doszedłeś tutaj, a sekcji „Faza F5”
nie ma — F4.11 nie został wykonany albo nie dokończył zadania.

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
