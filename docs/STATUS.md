# STATUS — stan projektu LunarLearn

> Żywy dokument. **Agent czyta go na początku każdego zadania i aktualizuje na końcu** (AGENTS.md §7).
> Właściciel dopisuje tu decyzje. Szczegółowy plan i prompty: `docs/PLAN.md`.

Ostatnia aktualizacja: 2026-12-24 — punkt kontrolny F4.11: kryterium F4 spełnione (wznowienie bitowo zgodne), sonda `ml/` (K-658–K-674), błędy `Trainer` K-656 i K-657, rozpisana F5 (D-139–D-141). Wcześniej przegląd F4.10g-C: optymalizatory, K-651, K-652, docstring i pomiar bez błędów, 2 nowe testy (16 przypadków). K-650 niepełne: na GPU `max`, `min` i `norm(±inf)` z listą osi i `keepdims=True` nadal czytają listę w backwardzie (nowe K-655). Z-182 przyjęta: K-655 naprawia F5 razem z K-654. Wcześniej F4.10g: 13 optymalizatorów aktualizuje bufory w miejscu z korekcjami jako liczbami Pythona (Z-175), krok dla 200 parametrów na RTX 4090 krótszy o 13–65%. K-650, K-651 i K-652 naprawione, docstring `_col2im_batched` opisuje pamięć (Z-179). M2 i M3 bez zmian w granicach rozrzutu. Nowe K-653 i K-654. Z-180 i Z-181 przyjęte: odczyty norm w LAMB i AdaNorm w F8, K-653 i K-654 w F5. Wcześniej przegląd F4.10f-C: bez błędów w zmianach F4.10f, 2 nowe testy (11 przypadków), nieopisany koszt pamięci col2im. Z-179 przyjęta: opisuje go F4.10g pkt 6. Wcześniej F4.10f: im2col i col2im przestawiają oś próbek raz na wywołanie (Z-173), krok M2 na CPU poda 485 → 295 ms (−39%), na GPU bez zmian, wyniki identyczne co do bitu. Wcześniej przegląd F4.10e-C: bez błędów w zmianach F4.10e, 2 nowe testy (38 przypadków), nowe K-651 (starsze niż F4.10e: `gather`, `scatter`, `nll_loss` i `cross_entropy` czytają w backwardzie tensor indeksu bez kopii). Z-178 przyjęta: K-651 naprawia F4.10g pkt 5. Wcześniej F4.10e: Adam aktualizuje momenty w miejscu, LayerNorm i BatchNorm to jeden węzeł autogradu, a `slice`, `where`, `clip` i `repeat` kopiują tablice użytkownika (K-649 naprawione). Na RTX 4090 krok M2 13,59 → 10,25 ms, M3 23,54 → 19,70 ms, z AMP 15,36 → 12,02 i 27,40 → 23,62 ms. Nowe K-650. Z-175–Z-177 przyjęte: nowe zadanie F4.10g po F4.10f, a GroupNorm, InstanceNorm i RMSNorm w F7. Wcześniej F4.10d2: backward `reshape` kopiuje na CPU transponowany gradient blokami po 8 próbek (Z-171), krok M2 na CPU poda 623 → 497 ms (−20%), wyniki identyczne co do bitu. `_scatter_add_flat` usunięte (Z-172). Z-173 przyjęta: nowe zadanie F4.10f po F4.10e. Z-174 odrzucona. Wcześniej F4.10d: im2col i col2im 1D–3D oraz transpozycje jako wycinki z krokiem zamiast tablic indeksów (D-138). Krok M2 na RTX 4090 27,8 → 13,9 ms, z AMP 29,6 → 15,7 ms, na CPU poda 1103 → 656 ms. Z-170–Z-172 przyjęte: nowe zadanie F4.10d2 przed F4.10e, duże jądra w F8. Wcześniej przegląd F4.10c2-C: bez błędów w zmianach F4.10c2, 6 nowych testów (69 przypadków), nowe K-649 (starsze niż F4.10c2) i Z-169. Wcześniej F4.10c2: operacje nie kopiują wejść o właściwym typie ani własnych wyników, a liczba remisów nie wymusza float64 (Z-166 zrealizowana). Krok M3 na RTX 4090 krótszy o 15% / 14% (bez AMP / z AMP), `m3l` o 25% / 26%. Nowe Z-168 (kopie widoków) i K-648 (`generate`). Wcześniej przegląd F4.10c-C: bez błędów w zmianach F4.10c, 5 nowych testów, nowe K-647 (starsze niż F4.10c) i Z-167. Wcześniej F4.10c: kontrola gradientów i normy z jednym odczytem hosta (K-646 naprawione, kopie GPU→host w kroku M3 z AMP 154 → 7), pomiar rzutowań AMP, model `m3l` (AMP 1,36× szybciej), nowe pilne Z-166. Wcześniej F4.10b: wątki BLAS na podzie według limitu cgroup (Z-163, krok M3 na CPU poda 4951 → 631 ms), `x ** 2` i `x ** 3` mnożeniem na CPU, bufor kątów rotary i maski przyczynowej, nowe Z-165. Wcześniej F4.10a: sumy z rozproszeniem do buforów float16 w typie mastera (K-645 naprawione, D-137 pkt 1), krok M3 z AMP 47,6 → 34,4 ms na RTX 4090, nowe Z-164. Wcześniej D-138: optymalizacje z pomiaru F4.10 jako zadania F4.10b–F4.10e przed F4.11 (Z-163 przyjęta, K-646 w F4.10c). Przyjęta Z-162 (D-137): nowe zadanie F4.10a (K-645). Wcześniej F4.10, pomiar AMP (Z-095) i `scripts/benchmark.py`, nowe K-645, K-646, Z-162, Z-163.

---

## 1. Gdzie jesteśmy

| | |
|---|---|
| Gałąź robocza | `rework`. F1.8 scalone z `rework-F1.8` w `e8eaf85`. |
| Punkt powrotu | tag `pre-rework` = commit `d381ff3`, stan `main` sprzed prac. Od F2.9 `main` zawiera `rework` (D-078). Po M3 scalono ponownie na polecenie właściciela: `8a5f45a` (2026-12-18, stan `8f27b83`). Po F3: `f2c9647` (2026-12-20, stan `84ab48d`). |
| Bieżąca faza | **F5 — klasyczne ML** (F0 zakończona w F0.4, F1 w F1.11 z M0, F2 w F2.9 z M1, F3 w F3.27 z M2 i M3, F4 w F4.11) |
| Następne zadanie | **F5.0** (archiwum F4 i `pytest-xdist`), potem **F5.1** i **F5.2** z zalecanymi przeglądami. Po F5.2-C właściciel decyduje o merge `rework` → `main` (D-141). Przeglądy F4.10d-C, F4.10d2-C, F4.10b-C, F4.10a-C, F4.9c-C, F4.9b-C, F4.9a-C, F4.7c-C i F4.7b-C pominięte (D-141), a F4.8a-C połączony z F5.2-C. Poprzednio: **F4.10d-C** (zalecany przegląd), opcjonalnie **F4.10d2-C**, potem **F4.11** (punkt kontrolny F4). F4.10g zakończone i sprawdzone w F4.10g-C (K-650 poza K-655, K-651, K-652, Z-175, Z-177, Z-178, Z-179), jego wynik (`b8452cc`) to punkt odniesienia pomiaru w F4.11. F4.10f zakończone i sprawdzone w F4.10f-C (Z-173). F4.10e zakończone i sprawdzone w F4.10e-C (K-649). F4.10d i F4.10d2 zakończone (Z-171, Z-172). F4.10c2 zakończone i sprawdzone w F4.10c2-C (Z-166), jego wynik to punkt odniesienia pomiarów F4.10d i F4.10e. Z-168 rozstrzygnięta: operacje zwracające widok nadal kopiują. F4.10c zakończone i sprawdzone w F4.10c-C (K-646). Opcjonalnie **F4.10b-C** i **F4.10a-C**. F4.10b zakończone (Z-163). F4.10a zakończone (K-645). F4.10 zakończone, Z-162 przyjęta (D-137). Seria F4.9–F4.9c zamknięta. Opcjonalnie **F4.9c-C** (drugi forward `Noise`), **F4.9b-C**, **F4.9a-C**, **F4.8a-C**, **F4.7b-C** i **F4.7c-C**. K-644 (podpis `Contractive`) zostaje do odmrożenia w F8 (Z-161, przyjęta). |
| Zdalne GPU | RTX 4090 na RunPod przez `scripts/remote_gpu.py`. **Pod tworzy przed zadaniem i zatrzymuje po nim właściciel (D-090).** Agent go nie włącza ani nie zatrzymuje, a przez MCP tylko odczytuje stan i adres (AGENTS.md §4.1). **Zweryfikowane 2026-12-17** (Claude Code) na podzie `a73neha00eocfh` z Network Volume `77rwos9kxi` (EU-RO-1): środowisko zainstalowane na wolumenie (nowy pod nie potrzebuje `setup`), `pytest -m gpu` 4196 passed (1747 s przy pustym cache kerneli; 104 s z cache kerneli na wolumenie, Z-093 zrealizowana), `pytest` 5897 passed, `start`/`status`/`log`/`stop` działają. Skrypt działa w PowerShellu i Git Bash (D-096). F3.27 (2026-12-20, Claude Code): pod `p4rmp0q6ggjqmq` na tym samym wolumenie, `pytest -m gpu` 4521 passed (185,83 s), treningi M2 i M3 przez `start`. F4.10 (2026-12-22, Claude Code): pod `ebr0g4wk4on3kc` na tym samym wolumenie, `nsys` 2026.1 dostępny, CPU poda ma limit 13,6 CPU przy 32 widocznych (Z-163). F4.10a i F4.10b (2026-12-23, Claude Code): ten sam pod. Od F4.10b skrypt sam ogranicza wątki BLAS (na tym podzie do 13). F4.10e (2026-12-23, Claude Code): nowy pod `5zgp8epy64hiki` na tym samym wolumenie. F4.10g (2026-12-24, Claude Code): nowy pod `lpnbteyf51jz3g` na tym samym wolumenie. Codex: konfiguracja z `docs/REMOTE_GPU.md` §4.2 wykonana, Codex pracuje na podzie (F3.13, potwierdził właściciel 2026-12-18). Zob. „Środowisko zdalnego GPU (D-087, D-088)”. |
| Testy | F4.11, `5ed66e7 (clean)`. CPU `pytest` 11 346 passed, 2 xfailed (K-653), 113,69 s. CPU `slow and not gpu and not network` 83 passed, **1 failed** (`test_overfit_batch`, K-656). GTX 1060 `gpu and not slow` w dwóch częściach równolegle 5776 + 1156 = 6932 passed, 2 xfailed, ok. 2 min. Pełne `pytest -m gpu` na RTX 4090 niepowtórzone (pod `EXITED`). Ruff `lunarlearn` 42. Poprzednio: F4.10g-C, `66d86e1 + uncommitted changes` (tylko nowe testy). Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 5688 + 3879 + 1779 = 11 346 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 5776 + 1176 = 6952 passed (`F4.10gC-core`, `F4.10gC-rest`, start 02:38:16 UTC, ok. 2 min). GTX 1060: nowe testy i skrypty przeglądu, bo pełny zestaw przeszedł na podzie. 0 failed, 2 xfailed na CPU i 2 na GPU (K-653). Ruff `lunarlearn tests scripts` 42 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10g, `b8452cc (clean)`. Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 5678 + 3875 + 1779 = 11 332 passed, GTX 1060 `gpu and not slow` w dwóch częściach 5766 + 1154 = 6920 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 5766 + 1174 = 6940 passed (02:09:34–02:11:15 UTC). 0 failed, 2 xfailed na CPU i 2 na GPU (K-653). Ruff `lunarlearn tests scripts` 42 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10f-C, `45a8e50 + uncommitted changes` (tylko nowe testy). Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 5588 + 3731 + 1779 = 11 098 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 6398 + 370 = 6768 passed (18:38:13–18:39:15 UTC). GTX 1060: tylko nowe testy, bo pełny zestaw przeszedł na podzie. 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 42 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10f, `cc90f1e (clean)`. Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 5593 + 3731 + 1765 = 11 089 passed, GTX 1060 `gpu and not slow` 6737 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 5658 + 1099 = 6757 passed (18:12:24–18:13:38 UTC). 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 42 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10e-C, `a679fa2 + uncommitted changes` (tylko nowe testy). Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 5156 + 3721 + 1779 = 10 656 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 5235 + 1089 = 6324 passed (17:51:34–17:52:38 UTC). GTX 1060: tylko nowy test GPU i kontrola czułości, bo pełny zestaw przeszedł na podzie. 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 42 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10e, `c487136 (clean)`. Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 5169 + 3685 + 1765 = 10 619 passed, GTX 1060 `gpu and not slow` 6303 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 5234 + 1089 = 6323 passed (17:21:14–17:22:19 UTC). 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 42 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10d2, `b9a4134 (clean)`. Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 5138 + 3519 + 1765 = 10 422 passed, GTX 1060 `gpu and not slow` 5194 + 1038 = 6232 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 5194 + 1058 = 6252 passed (04:11:14–04:12:16 UTC). 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 42 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10d, `bc93f51 (clean)`. Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 4785 + 3519 + 1779 = 10 083 passed, GTX 1060 `gpu and not slow` 4854 + 1039 = 5893 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 4854 + 1059 = 5913 passed (03:43:19–03:44:38 UTC). 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 42 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10c2-C, `8a17943 + uncommitted changes` (tylko nowe testy). Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 4651 + 3510 + 1779 = 9940 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 4720 + 1044 = 5764 passed (03:11:39–03:13:02 UTC). GTX 1060: `test_ops_memory.py` 667 passed, reszty lokalnie nie powtarzano, bo pełny zestaw przeszedł na podzie. 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 43 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10c2, `a51faf1 (clean)`. Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 4635 + 3510 + 1726 = 9871 passed, GTX 1060 `gpu and not slow` 4772 + 903 = 5675 passed. RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 4651 + 1044 = 5695 passed (02:46:15–02:48:07 UTC). 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 43 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10c-C, `9382c63 + uncommitted changes` (tylko nowe testy). Lokalnie: CPU `pytest` w trzech częściach równolegle 3990 + 3510 + 1779 = 9279 passed, GTX 1060 `gpu and not slow` 4053 + 1024 = 5077 passed. RTX 4090, RunPod, pełne `pytest -m gpu` 4053 + 1044 = 5097 passed (01:48:35–01:50:04 UTC). 0 failed, 0 xfailed. `ruff check lunarlearn tests`: 43, bez zmian od `aa1504f`. Wcześniej F4.10c, `2d9c310 (clean)`. Lokalnie: CPU `pytest` w trzech rozłącznych częściach równolegle 3990 + 3510 + 1771 = 9271 passed (65 s), GTX 1060 `gpu and not slow` w dwóch częściach 4053 + 1019 = 5072 passed (109 s). RTX 4090, RunPod, pełne `pytest -m gpu` w dwóch częściach równolegle 4053 + 1039 = 5092 passed (63 s i 74 s, od 01:16:09 UTC). Wszędzie 0 failed, 0 xfailed. Późniejszy `38ae961` zmienia tylko docstring `scripts/benchmark.py` (`tests/scripts/test_benchmark.py`: 5 passed). Ruff `lunarlearn tests scripts` 43 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10b, `03c4772 (clean)`. Lokalnie cztery rozłączne części równolegle, po jednym wątku BLAS: CPU `pytest` 4025 + 5184 = 9209 passed (78,35 s i 110,43 s), GTX 1060 `gpu and not slow` 4101 + 851 = 4952 passed (120,44 s i 91,51 s). RTX 4090, RunPod, pełne `pytest -m gpu` 4972 passed (120,34 s, 00:44:13–00:46:17 UTC, `eefb973 (clean)`; `03c4772` zmienia tylko `tests/amp/test_amp.py`, powtórzone na `03c4772`: 48 passed). Wszędzie 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 43 wcześniejsze zgłoszenia, bez nowych. Poprzednio: F4.10a, `865e4df + uncommitted changes` (naprawa K-645). CPU `pytest` w dwóch rozłącznych częściach uruchomionych równolegle: 3962 + 5184 = 9146 passed (58,30 s i 87,34 s, jeden wątek BLAS, równolegle z testami GPU). GTX 1060 `gpu and not slow` 4895 passed (155,42 s). RTX 4090, RunPod, pełne `pytest -m gpu` 4915 passed (112,05 s, 00:29:24–00:31:19 UTC). Wszędzie 0 failed, 0 xfailed. Ruff `lunarlearn tests scripts` 43 wcześniejsze zgłoszenia, zmienione pliki bez nowych. Poprzednio: F4.10, `22298b1 + uncommitted changes` (nowy skrypt i jego test). CPU `pytest` 9046 passed (105,27 s), RTX 4090, RunPod, pełne `pytest -m gpu` 4814 passed (138,81 s, 23:22:12–23:24:36 UTC). Oba 0 failed, 0 xfailed. Kod biblioteki bez zmian, więc lokalne `gpu and not slow` pominięte. Ruff `lunarlearn tests scripts` 43 wcześniejsze zgłoszenia, `scripts` i `tests/scripts` czyste. Poprzednio: F4.9c, `8119c3b + uncommitted changes`. CPU `pytest` 9044 passed (124,37 s), GTX 1060 `gpu and not slow` 4794 passed (163,68 s), kolejno. Oba 0 failed, 0 xfailed. Brak `slow` i AMP w zakresie, pod niepotrzebny. Ruff 43 wcześniejsze zgłoszenia, zmienione pliki czyste. Poprzednio: F4.9b, `a390364 + uncommitted changes`, CPU 9013 passed (162,22 s), GTX 1060 4794 passed (431,44 s). Poprzednio: F4.9a, `568712a + uncommitted changes`. CPU `pytest` 8966 passed (130,45 s), GTX 1060 `gpu and not slow` 4790 passed (364,79 s, osobny CUPY_CACHE_DIR), uruchomione równolegle. Oba 0 failed, 0 xfailed. Brak `slow` w zakresie. Pełne `pytest -m gpu` (AMP) wymaga nowego poda, `p4rmp0q6ggjqmq` w MCP ma stan EXITED (D-090). Ruff 43 wcześniejsze zgłoszenia, zmienione pliki bez nowych (w `core/tensor/utils.py` wcześniejsze F841 w linii 856). Poprzednio: przegląd F4.9N-C, `417cd3f + uncommitted changes`. CPU `pytest` 8902 passed (158,06 s), GTX 1060 `gpu and not slow` 4785 passed (389,27 s, osobny CUPY_CACHE_DIR), równolegle z kontrolą czułości. Plik F4.9 osobno 45 passed (36 CPU i 9 GTX 1060, 16,17 s). Wszędzie 0 failed, 0 xfailed. Brak `slow` w zakresie. Pełne `pytest -m gpu` (AMP) wymaga nowego poda, `p4rmp0q6ggjqmq` w MCP ma stan EXITED (D-090). Ruff 43 wcześniejsze zgłoszenia, zmieniony plik testowy czysty. Poprzednio: F4.9N, `abae8b3 + uncommitted changes`. CPU `pytest` 8892 passed (127,88 s, równolegle z GPU). GTX 1060 `gpu and not slow` 4784 passed (394,16 s, osobny CUPY_CACHE_DIR). Oba 0 failed, 0 xfailed. Plik F4.9 osobno: CPU 26 passed, GTX 1060 `-m gpu` 8 passed (AMP). W zakresie brak testów `slow` z `gpu`. Ruff 43 wcześniejsze zgłoszenia (było 44), dziewięć zmienionych plików Python czystych. Pełne `pytest -m gpu` (AMP) nie było uruchomione: zadanie bez poda. Poprzednio: F4.9, `39c6053 + uncommitted changes` (tylko nowy plik testów). CPU `pytest` 8868 passed, 24 xfailed (113,55 s). GTX 1060 nowy plik `gpu and not slow` 8 xfailed (12,42 s). 0 failed. Ruff 44 wcześniejsze zgłoszenia, nowy plik czysty. Poprzednio: F4.8a, `5665738 + uncommitted changes`. Równolegle CPU `pytest` 8866 passed (152,07 s), GTX 1060 `gpu and not slow` 4776 passed (198,48 s). GTX 1060 `gpu and slow` w zakresie 2 passed (10,47 s). Wszędzie 0 failed, 0 xfailed. Ruff 44 wcześniejsze zgłoszenia, dziesięć zmienionych plików Python czystych. Przegląd F4.8N-C, `c6e2246 + uncommitted changes` (tylko nowe testy). Równolegle CPU `pytest` 8617 passed (120,89 s), GTX 1060 `gpu and not slow` 4774 passed (424,18 s, osobny CUPY_CACHE_DIR). Oba 0 failed, 0 xfailed. Ruff: dwa zmienione pliki testów czyste. F4.7c, `a527e9b + uncommitted changes`. Równolegle CPU `pytest` 8568 passed (119,71 s), GTX 1060 `gpu and not slow` 4728 passed (374,07 s, osobny CUPY_CACHE_DIR). Oba 0 failed, 0 xfailed. Ruff 44 wcześniejsze zgłoszenia, trzy zmienione pliki Python czyste. F4.7b, `3a560bf + uncommitted changes`. Równolegle CPU `pytest` 8567 passed (119,88 s), GTX 1060 `gpu and not slow` 4701 passed (149,71 s). Oba 0 failed, 0 xfailed. Ruff 44 wcześniejsze zgłoszenia, trzy zmienione pliki Python czyste. F4.8N, `6b83d0c + uncommitted changes` (kod z `5addb64`). CPU `pytest` 8567 passed (118,49 s osobno, 150,67 s równolegle z GPU). GTX 1060 `gpu and not slow` 4691 passed (158,55 s), osobno `tests/core -m "gpu and not slow"` 3915 passed (122,03 s) i `gpu and slow` w zakresie 2 passed (15,07 s). Wszędzie 0 failed, 0 xfailed. Ruff 44 wcześniejsze zgłoszenia, siedem zmienionych plików Python czystych. F4.8, `45ebf10 + uncommitted changes`. CPU `pytest` 8546 passed, 21 xfailed (110,15 s). GTX 1060 F4.8 4 passed, 4 xfailed. Oba 0 failed. Ruff 44 wcześniejsze zgłoszenia, zmienione pliki czyste. F4.7a, `d333983 + uncommitted changes`. CPU `pytest` 8531 passed (135,71 s), GTX 1060 `gpu and not slow` 4683 passed (368,06 s, osobny CUPY_CACHE_DIR), równolegle. Oba 0 failed, 0 xfailed. Ruff 44 wcześniejsze zgłoszenia (było 47), 17 zmienionych plików Python czystych. Przegląd F4.7-C, `a4308a9 + uncommitted changes` (dopisany test). CPU `pytest` 8505 passed (92,13 s), GTX 1060 `gpu and not slow` 4681 passed (114,67 s), równolegle. 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: przegląd bez poda, nowy test tylko CPU, test AMP pliku przeszedł na GTX 1060. Ruff 47 wcześniejszych zgłoszeń, zmieniony test czysty. F4.7, `ec97245 + uncommitted changes`. CPU 8502 passed (133,28 s), GTX 1060 gpu and not slow 4681 passed (365,01 s, osobny CUPY_CACHE_DIR). 0 failed i 0 xfailed. Ruff 47 wcześniejszych zgłoszeń, pięć zmienionych plików Python czystych. F4.6a, `c943b46 + uncommitted changes`. CPU `pytest` 8487 passed (137,66 s), GTX 1060 `gpu and not slow` 4680 passed (154,31 s), równolegle. Oba 0 failed, 0 xfailed. Ruff 47 wcześniejszych zgłoszeń, sześć zmienionych plików czystych. Przegląd F4.6N-C, `e095f6e + uncommitted changes` (dopisane testy). CPU `pytest` 8470 passed (112,80 s), GTX 1060 `gpu and not slow` 4665 passed (143,56 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 47 wcześniejszych zgłoszeń, zmienione testy czyste. F4.6N, `ffc945c + uncommitted changes`. CPU pytest 8450 passed (136,28 s), GTX 1060 `gpu and not slow` 4658 passed (171,22 s), równolegle. Oba 0 failed i 0 xfailed. Ruff 47 wcześniejszych zgłoszeń (było 51), 22 zmienione pliki Python czyste. F4.6, `9169622 + uncommitted changes`. CPU pytest 8375 passed, 75 xfailed (117,51 s). GTX 1060 `tests/train/metrics -m gpu` 58 passed, 7 xfailed (10,10 s). Oba 0 failed. Ruff 51 wcześniejszych zgłoszeń, zmienione testy czyste. Przegląd F4.5N-C, `2640ef6 + uncommitted changes` (dopisane testy). CPU `pytest` 8325 passed (91,81 s), GTX 1060 `gpu and not slow` 4641 passed (338,27 s, osobny CUPY_CACHE_DIR). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 51 wcześniejszych zgłoszeń, zmienione testy czyste. F4.5N, `ceb11b3 + uncommitted changes`. CPU pytest 8298 passed (132,73 s), GTX 1060 `gpu and not slow` 4627 passed (157,29 s), równolegle. Oba 0 failed, 0 xfailed. Ruff 51 wcześniejszych zgłoszeń (było 53). F4.4b, `1344d87 + uncommitted changes`. CPU pytest 8208 passed, 90 xfailed (108,00 s). GTX 1060 `gpu and not slow` 4599 passed, 28 xfailed (114,97 s). Oba 0 failed, xfail tylko z F4.5. Ruff 53 wcześniejsze zgłoszenia, zmienione pliki czyste. F4.5, `b31adc8 + uncommitted changes`. CPU pytest 8184 passed, 90 xfailed (117,09 s). GTX 1060 `tests/train/metrics -m gpu` 6 passed, 28 xfailed (10,47 s). Oba 0 failed. Ruff 53 wcześniejsze zgłoszenia, oba nowe pliki czyste. F4.4a, `5223d13 + uncommitted changes`. CPU pytest 8172 passed (109,38 s), GTX 1060 `gpu and not slow` 4593 passed (135,89 s), GTX 1060 `gpu and slow` w zakresie 2 passed (9,25 s). Wszędzie 0 failed, 0 xfailed. Ruff 53 wcześniejsze zgłoszenia, zmienione pliki czyste. Przegląd F4.4N-C, `f793773 + uncommitted changes` (dopisane testy). CPU `pytest` w dwóch równoległych częściach 8112 passed (3846 + 4266, 52 s i 72 s). GTX 1060 `gpu and not slow` 4593 passed (151,15 s), `gpu and slow` w zakresie 2 passed (8,41 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` (AMP) nie było uruchomione: pod `p4rmp0q6ggjqmq` ma w MCP stan EXITED (D-090). Ruff 53 wcześniejsze zgłoszenia, zmieniony test czysty. F4.4N, `af8e0ab + uncommitted changes` (kod z `1543ab5`). CPU `pytest` 8098 passed (118,02 s osobno, 146,08 s równolegle z GPU), GTX 1060 `gpu and not slow` 4588 passed (173,41 s). GTX 1060 `gpu and slow` w zakresie 2 passed (14,23 s). Wszędzie 0 failed i 0 xfailed. Ruff 53 zgłoszenia (było 55), osiem zmienionych plików Python czystych. F4.4, `e559d42 + uncommitted changes`. CPU pytest 8062 passed, 36 xfailed (105,90 s). GTX 1060 test_callbacks.py -m gpu 2 xfailed (7,35 s). Oba 0 failed. Ruff 55 wcześniejszych zgłoszeń, oba zmienione pliki Python czyste. F4.3a, `2d050f6 + uncommitted changes`. CPU `pytest` 8060 passed (112,59 s), GTX 1060 `gpu and not slow` 4586 passed (143,12 s), w tym `test_gpu_resume`. W `tests/train/test_trainer_state.py` brak `gpu and slow` (55 deselected), jedyny slow na CPU 1 passed (9,33 s). Wszędzie 0 failed, 0 xfailed. Ruff 55 wcześniejszych zgłoszeń, cztery zmienione pliki czyste. Przegląd F4.3-C sesji 4, `49f02aa + uncommitted changes` (dopisane testy). CPU `pytest` 8059 passed (101,19 s). GTX 1060 `gpu and not slow` 4584 passed (132,14 s). Slow z `tests/train/test_trainer_state.py` i `tests/nn/deepsupervision` na CPU 2 passed (11,72 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` (AMP) nie było uruchomione: pod `p4rmp0q6ggjqmq` ma w MCP stan EXITED (D-090). Ruff 55 wcześniejszych zgłoszeń, zmieniony test czysty. F4.3-E, koniec sesji 4, `8c067b7 + uncommitted changes` (testy z `a02f642`). CPU `pytest` 8050 passed (95,35 s). GTX 1060 `gpu and not slow` 4584 passed (128,47 s). Slow w zakresie 10 CPU (19,36 s) i 6 GTX 1060 (17,45 s). Wszędzie 0 failed i 0 xfailed. Ruff 55 wcześniejszych zgłoszeń, 11 zmienionych plików Python bez uwag. F4.3-E, sesja 4 do kroku 9, `63671bc (clean)`. CPU 8011 passed (92,61 s). GTX 1060 `gpu and not slow` 4578 passed (115,41 s). Slow w zakresie 15 passed (18,01 s), w tym 6 na GTX 1060, osobno 6 passed (13,12 s). Wszędzie 0 failed, 0 xfailed. Ruff 55 wcześniejszych zgłoszeń, zmienione pliki czyste. Przegląd F4.3-C sesji 3, `3fe5262 + uncommitted changes` (dopisane testy). CPU `pytest` 7990 passed (94,15 s). GTX 1060 `gpu and not slow` 4577 passed (125,44 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: sesja bez poda i bez AMP, nowe testy są tylko CPU. Ruff 55 wcześniejszych zgłoszeń, zmienione testy czyste. F4.3-E, sesja 3, `51dfa93 + uncommitted changes`. CPU `pytest` 7983 passed (108,75 s), GTX 1060 `gpu and not slow` 4577 passed (132,59 s). Dodatkowe slow 25 passed (11 CPU, 14 GTX 1060, 12,43 s, normalizacja, optymalizatory i `test_overfit_one_batch`). 0 failed, 0 xfailed. Ruff 55 wcześniejszych zgłoszeń, zmienione pliki czyste. Przegląd F4.3-C sesji 2, `adfc3d5 + uncommitted changes` (dopisane testy). CPU `pytest` 7961 passed (95,54 s). GTX 1060 `gpu and not slow` 4569 passed (107,88 s, na `adfc3d5 (clean)`; nowe testy są tylko CPU). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: sesja bez poda i bez AMP. Ruff 55 wcześniejszych zgłoszeń, zmienione testy czyste. F4.3-E, sesja 2, `f264d6b + uncommitted changes`. CPU `pytest` 7928 passed (88,88 s), GTX 1060 `gpu and not slow` 4569 passed (110,67 s). 0 failed, 0 xfailed. Ruff 55 wcześniejszych zgłoszeń, zmienione pliki czyste. Przegląd F4.3-C sesji 1, `1185824 + uncommitted changes` (dopisane testy). CPU `pytest` 7830 passed (86,47 s), GTX 1060 `gpu and not slow` 4567 passed (107,58 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: sesja bez poda i bez AMP. Nowe testy są tylko CPU. Ruff 55 wcześniejszych zgłoszeń, zmieniony test czysty. F4.3-E, sesja 1, `c0b463c + uncommitted changes`. CPU `pytest` 7824 passed (109,23 s), GTX 1060 `gpu and not slow` 4567 passed (127,04 s). W obu 0 failed i 0 xfailed. Ruff 55 wcześniejszych zgłoszeń, zmienione pliki czyste. F4.2, `4edbf71 + uncommitted changes`. CPU `pytest` 7773 passed (93,35 s), GTX 1060 `gpu and not slow` 4514 passed (118,07 s). Oba 0 failed i 0 xfailed. W zakresie brak slow GPU. Ruff 55 wcześniejszych zgłoszeń (było 56), zmienione pliki czyste. F4.1a, `83b1821 + uncommitted changes`. CPU `pytest` 7740 passed (104,96 s), GTX 1060 `gpu and not slow` 4511 passed (131,34 s). Oba 0 failed, 0 xfailed. Brak slow GPU w pliku zakresu. Ruff 56 wcześniejszych zgłoszeń, oba zmienione pliki Python czyste. Przegląd F4.1N-C, `13995c9 + uncommitted changes` (dopisane testy). CPU `pytest` 7629 passed (93,35 s), 0 failed, 0 xfailed. GTX 1060 `gpu and not slow` w plikach zakresu 55 passed (12,61 s, przed dopisaniem testów; nowe testy są tylko CPU). Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP. Ruff 56 wcześniejszych zgłoszeń, zmieniony test czysty. F4.1N, `d42946a + uncommitted changes` (kod z `b96e601`). CPU 7618 passed (108,95 s), GTX 1060 `gpu and not slow` 4511 passed (104,12 s), `gpu and slow` w zakresie 16 passed (9,94 s). Wszędzie 0 failed i 0 xfailed. Ruff 56 wcześniejszych zgłoszeń. F3.27, `a82dff3 (clean)`. CPU `pytest` 7556 passed (90,79 s), `slow and not gpu and not network` 83 passed (107,32 s), GTX 1060 `gpu and not slow` 4501 passed (109,22 s), RTX 4090, RunPod, pełne `pytest -m gpu` 4521 passed (185,83 s). Wszędzie 0 failed, 0 xfailed. Ruff 56. F3.26a, `f995548 + uncommitted changes`. CPU `pytest` 7556 passed (100,51 s), GTX 1060 `gpu and not slow` 4501 passed (116,14 s). Trzy pliki razem z `slow` i `gpu` na CPU i GTX 1060 297 passed (24,23 s). Wszędzie 0 failed, 0 xfailed. Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Przegląd F3.26N-C, `cea3c78 + uncommitted changes` (dopisane testy). CPU `pytest` 7488 passed (80,41 s). GTX 1060 `gpu and not slow` 4499 passed (101,09 s). Trzy pliki z zakresu razem z `slow` i `gpu` 227 passed (17,20 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` (zakres z `autocast`) nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). Ruff 56 wcześniejszych zgłoszeń, zmienione testy czyste. F3.26N, `f8c4b97 + uncommitted changes` (kod z `9c27d51`). CPU `pytest` 7481 passed (107,32 s), GTX 1060 `gpu and not slow` 4498 passed (312,45 s). Dodatkowo `slow` z trzech plików 26 passed (10 CPU, 16 GTX 1060, razem 20,99 s). Wszędzie 0 failed i 0 xfailed. Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Pełne `-m gpu` wymaga nowego poda (`j3c526au4kieo1` w MCP `EXITED`, D-090). F3.26, `e573852 + uncommitted changes`. CPU `pytest` 7441 passed, 40 xfailed (99,59 s). GTX 1060 `gpu and not slow` 4488 passed, 10 xfailed (319,25 s). Dodatkowo F3.26 `slow` 8 xfailed na CPU i 16 xfailed na GTX 1060. Wszędzie 0 failed. Ruff 56 wcześniejszych zgłoszeń, trzy pliki testowe czyste. Pełne `-m gpu` wymaga nowego poda (MCP `j3c526au4kieo1` EXITED, D-090). F3.25b, `32cdbe7 + uncommitted changes`. CPU `pytest` 7433 passed (104,81 s), GTX 1060 `gpu and not slow` 4487 passed (339,91 s). W obu 0 failed i 0 xfailed. Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Pełne `-m gpu` wymaga nowego poda (MCP: `j3c526au4kieo1` EXITED, D-090). W zakresie brak slow GPU. Przegląd F3.25a-C, `2d6ff44 + uncommitted changes` (dopisany test). CPU `pytest` 7422 passed (96,12 s), GTX 1060 `gpu and not slow` 4437 passed (120,84 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). W zakresie brak `slow` z `gpu`. Ruff 56 wcześniejszych zgłoszeń, zmieniony test czysty. F3.25a, `2e4e80d + uncommitted changes`. CPU `pytest` 7422 passed (103,95 s), GTX 1060 `gpu and not slow` 4435 passed (342,66 s). Oba 0 failed, 0 xfailed. Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Pełne `pytest -m gpu` wymaga nowego poda (`j3c526au4kieo1` w MCP `EXITED`, D-090). W zakresie brak slow GPU. Przegląd F3.25N-C, `c95d691 + uncommitted changes` (dopisane testy). CPU `pytest` 7336 passed (94,20 s), GTX 1060 `gpu and not slow` 4388 passed (116,95 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). W zakresie brak `slow` z `gpu`. Ruff 57 wcześniejszych zgłoszeń, zmieniony test czysty. F3.25N, `2fede1f + uncommitted changes`. CPU 7325 passed (112,18 s), GTX 1060 `gpu and not slow` 4387 passed (384,18 s). Po uzupełnieniu KL w kompozycji na GTX 1060 oba pliki F3.25 mają 11 passed (12,55 s). 0 failed, 0 xfailed. Ruff 57 wcześniejszych zgłoszeń. F3.25, `8b23b16 + uncommitted changes`. CPU `pytest` 7264 passed, 61 xfailed (116,39 s). GTX 1060 `gpu and not slow` 4387 passed (410,75 s), po ostatnich zmianach w obu plikach GPU 11 passed. W obu 0 failed. Pełne `-m gpu` wymaga nowego poda (`j3c526au4kieo1` w MCP `EXITED`, D-090), brak slow GPU w zakresie. Ruff 57 wcześniejszych zgłoszeń, zmienione testy czyste. Przegląd F3.24a-C, `1202170 + uncommitted changes` (dopisany test). CPU `pytest` 7193 passed (104,09 s), GTX 1060 `gpu and not slow` 4385 passed (134,05 s). 0 failed, 0 xfailed. Ruff 57 wcześniejszych zgłoszeń, zmieniony test czysty. F3.24a, `7e8f34e + uncommitted changes`. CPU `pytest` 7191 passed (161,74 s), GTX 1060 `gpu and not slow` 4385 passed (196,71 s). W obu 0 failed i 0 xfailed. Ruff 57 wcześniejszych zgłoszeń, pięć zmienionych plików Python czystych. Przegląd F3.24N-C, `447882c + uncommitted changes` (dopisane testy). CPU `pytest` 7144 passed (89,42 s), GTX 1060 `gpu and not slow` 4385 passed (112,04 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). Ruff 57 wcześniejszych zgłoszeń, zmienione testy czyste. F3.24N, `a55123f` CPU 7139 passed (140,66 s). GTX 1060 `01f5a51 + uncommitted changes` 4384 passed (`gpu and not slow`), `a55123f + uncommitted changes` (tylko katalogi pytest) 26 szybkich i 2 slow z zakresu. Łącznie 0 failed i 0 xfailed. Ruff 57 wcześniejszych zgłoszeń w `lunarlearn tests`, zmienione pliki czyste. F3.24, `41ef74e + uncommitted changes`. CPU 7094 passed, 45 xfailed (108,86 s), GTX 1060 `gpu and not slow` 4383 passed, 1 xfailed (391,32 s). W obu 0 failed. Ruff 57 wcześniejszych zgłoszeń, cztery zmienione pliki testów czyste. Przegląd F3.23N-C, `b8e33f3 + uncommitted changes` (dopisane testy). CPU `pytest` 7085 passed (81,88 s), GTX 1060 `gpu and not slow` 4382 passed (100,77 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, schedulery nie mają testów `gpu`. Ruff 57 wcześniejszych problemów, zmieniony test czysty. F3.23N, `5fb4ebc + uncommitted changes` (naprawy z `5f403fc`). CPU `pytest` 7082 passed (126,54 s), GTX 1060 `gpu and not slow` 4382 passed (153,14 s). W obu 0 failed, 0 xfailed. Ruff 57 wcześniejszych zgłoszeń, zmienione pliki czyste. F3.23, CPU 7038 passed, 44 xfailed (111,66 s), GTX 1060 na `083341d (clean)` przed dodaniem testów CPU 4382 passed, 0 xfailed (127,77 s). Wszędzie 0 failed. Ruff 58 wcześniejszych problemów, nowy plik czysty. Przegląd F3.22a-C, `19efb10 + uncommitted changes` (dopisany test). CPU `pytest` 7008 passed (112,42 s), GTX 1060 `gpu and not slow` 4382 passed (132,59 s), CPU `slow` obu plików testów 4 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 58 wcześniejszych problemów, zmieniony test czysty. F3.22a, `b68a8f6 + uncommitted changes`. CPU `pytest` 7007 passed (110,16 s), GTX 1060 `gpu and not slow` 4382 passed (137,59 s), CPU slow w zakresie 4 passed (7,19 s). Wszędzie 0 failed i 0 xfailed. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.22N-C, `a436f1a + uncommitted changes` (dopisane testy). CPU `pytest` 6964 passed (101,32 s), GTX 1060 `gpu and not slow` 4373 passed (118,72 s). 0 failed, 0 xfailed. Oba pliki testów razem ze `slow` na CPU 553 passed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 58 wcześniejszych problemów, zmieniony test czysty. F3.22N, `d497e47 + uncommitted changes` (kod z `8187149`). CPU `pytest` 6960 passed (121,07 s), GTX 1060 `gpu and not slow` 4373 passed (353,09 s), slow CPU w zakresie 4 passed. Wszędzie 0 failed, 0 xfailed. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. F3.22, `cb98207 + uncommitted changes`. CPU 6862 passed, 98 xfailed (98,14 s), GTX 1060 `gpu and not slow` 4346 passed, 27 xfailed (314,54 s). CPU `slow` w zakresie 3 passed, 1 xfailed. Wszędzie 0 failed. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.21a-C, `e86ce64 + uncommitted changes` (dopisany test). CPU `pytest` 6854 passed (84,01 s), GTX 1060 `gpu and not slow` 4346 passed (104,01 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 58 wcześniejszych problemów, zmieniony test czysty. F3.21a, `dcb998c + uncommitted changes`. CPU `pytest` 6853 passed (92,56 s), GTX 1060 `gpu and not slow` 4346 passed (316,75 s, osobny CUPY_CACHE_DIR). 0 failed, 0 xfailed. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.21N-C, `b20dd37 + uncommitted changes` (dopisane testy). CPU `pytest` 6825 passed (80,90 s), GTX 1060 `gpu and not slow` 4328 passed (122,88 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 58 wcześniejszych problemów, zmieniony test czysty. F3.21N, `710c759 + uncommitted changes` (kod z `3682ee5`). CPU `pytest` 6822 passed (102,21 s), GTX 1060 `gpu and not slow` 4328 passed (218,04 s). 0 failed, 0 xfailed. Bez poda, brak slow GPU w zakresie. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. F3.21, `b663e3f + uncommitted changes`. CPU `pytest` 6692 passed, 130 xfailed (150,78 s). GTX 1060 `gpu and not slow` 4314 passed, 14 xfailed (180,88 s). 0 failed. Bez poda, brak slow GPU w zakresie. Ruff 60 wcześniejszych problemów, oba zmienione pliki Python czyste. Przegląd F3.20N-C, `f6d7279 + uncommitted changes` (dopisane testy). CPU `pytest` 6677 passed (96,35 s), GTX 1060 `gpu and not slow` 4314 passed (132,81 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 60 wcześniejszych problemów, zmieniony test czysty. F3.20N, `b5ef2e6 + uncommitted changes` (kod z `db7e63d`). CPU `pytest` 6645 passed (135,99 s), GTX 1060 `gpu and not slow` 4314 passed (400,87 s). 0 failed, 0 xfailed. Ruff 60 wcześniejszych problemów, zmienione pliki czyste. F3.20, `891a5db + uncommitted changes`. CPU `pytest` 6569 passed, 76 xfailed (128,87 s). GTX 1060 `gpu and not slow` 4305 passed, 9 xfailed (383,84 s). 0 failed. Ruff 64 wcześniejsze problemy, oba pliki testowe czyste. Zadanie bez poda, w zakresie brak `slow` z `gpu`. Przegląd F3.19a-C, `d8d314d + uncommitted changes` (dopisany test). CPU `pytest` 6543 passed (78,97 s), GTX 1060 `gpu and not slow` 4297 passed (97,74 s), CPU `slow` ViT i Swin 2 passed (7,65 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 64 wcześniejsze problemy, zmieniony test czysty. F3.19a, `af1f682 + uncommitted changes`. CPU `pytest` 6542 passed (97,06 s), GTX 1060 `gpu and not slow` 4296 passed (273,39 s), CPU `slow` ViT i Swin 2 passed (13,77 s). 0 failed, 0 xfailed. Ruff 64 wcześniejsze problemy, zmienione pliki czyste. Przegląd F3.19N-C, `811561d + uncommitted changes` (dopisany test). CPU `pytest` 6524 passed (77,11 s), GTX 1060 `gpu and not slow` 4290 passed (91,51 s), CPU `slow` F3.19 2 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` (zakres z autocast) nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). W zakresie nie ma testów `slow` z `gpu`. Ruff 64 wcześniejsze problemy, zmieniony test czysty. F3.19N, `8f48810 + uncommitted changes`. CPU `pytest` 6523 passed (111,58 s). GTX 1060 `gpu and not slow` 4289 passed (340,41 s). CPU `slow` F3.19 2 passed (10,82 s). 0 failed, 0 xfailed. Ruff 64 wcześniejsze problemy (było 66), zmienione pliki czyste. F3.19, `77a1d4e + uncommitted changes`. CPU `pytest` 6496 passed, 27 xfailed (93,43 s). GTX 1060 `gpu and not slow` 4274 passed, 15 xfailed (261,08 s). CPU `slow` F3.19 2 xfailed. Łącznie 0 failed. Ruff 66 wcześniejszych problemów, oba nowe pliki czyste. Przegląd F3.18a-C, `21165ac (clean)`. CPU `pytest` 6491 passed (83,03 s), GTX 1060 `gpu and not slow` 4274 passed (95,01 s), CPU `slow` obu plików 2 passed (10,07 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmienione pliki czyste. F3.18a, `46cc874 + uncommitted changes`. CPU `pytest` 6491 passed (103,92 s), GTX 1060 `gpu and not slow` 4274 passed (123,01 s), CPU `slow` obu plików 2 passed (17,36 s). 0 failed, 0 xfailed. Ruff 66 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.18N-C, `42f803b + uncommitted changes` (dopisane testy). CPU `pytest` 6472 passed (88,90 s), GTX 1060 `gpu and not slow` 4273 passed (117,06 s), CPU `slow` F3.18 2 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` (zadanie dotyczy AMP) nie było uruchomione, bo pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). Nowy test AMP przeszedł na GTX 1060, a w zakresie nie ma testów `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmieniony test czysty. F3.18N, `12d8cb3 (clean)`. CPU przed commitem 6470 passed (117,83 s), GTX 1060 `gpu and not slow` 4271 passed (122,00 s), CPU `slow` F3.18 2 passed. 0 failed, 0 xfailed. Ruff 66 wcześniejszych problemów, zmienione pliki czyste. F3.18, `11d3afd + uncommitted changes`. CPU 6448 passed, 0 failed, 22 xfailed (97,14 s). GTX 1060, `gpu and not slow` 4267 passed, 0 failed, 4 xfailed (313,10 s). CPU `slow` F3.18 1 passed, 1 xfailed. Ruff 66 wcześniejszych problemów, oba nowe pliki czyste. Przegląd F3.17a-C, `cc58ac4 + uncommitted changes` (dopisany test). CPU `pytest` 6437 passed (81,38 s), GTX 1060 `gpu and not slow` 4263 passed (102,42 s), `slow` z `tests/nn/resblocks/` na CPU 1 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmieniony test czysty. F3.17a, `7f08760 + uncommitted changes`. CPU `pytest` 6434 passed (98,99 s), GTX 1060 `gpu and not slow` 4263 passed (122,35 s), CPU `slow` ResBlocków 1 passed. 0 failed, 0 xfailed. Ruff 66 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.17N-C, `14a172d + uncommitted changes` (dopisany test). CPU `pytest` 6313 passed (96,22 s), GTX 1060 `gpu and not slow` 4263 passed (112,82 s), `slow` z `tests/nn/resblocks/` na CPU 1 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmieniony test czysty. F3.17N, `c71cba6 + uncommitted changes` (kod z `5257bef`). CPU `pytest` 6311 passed (103,05 s), GTX 1060 `gpu and not slow` 4263 passed (122,46 s). 0 failed, 0 xfailed. Ruff 66 wcześniejszych zgłoszeń, zmienione pliki czyste. F3.17, `53ae1ac + uncommitted changes`. CPU `pytest` 6257 passed, 54 xfailed (91,89 s), GTX 1060 `gpu and not slow` 4262 passed, 1 xfailed (108,73 s). 0 failed. Ruff 66 wcześniejszych problemów, nowy plik czysty. Pełne `pytest -m gpu` wymaga nowego poda (`j3c526au4kieo1` w MCP `EXITED`, D-090). W zakresie brak `slow` z `gpu`. Przegląd F3.16-C, `73cf3c0 + uncommitted changes` (dopisany test). CPU `pytest` 6217 passed (67,92 s), GTX 1060 `gpu and not slow` 4245 passed (107,47 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmieniony test czysty. F3.16, `eb14d5e + uncommitted changes`. CPU `pytest` 6216 passed (93,94 s), GTX 1060 `gpu and not slow` 4245 passed (297,88 s). 0 failed, 0 xfailed. Oba pliki F3.16 razem 103 passed (90 CPU i 13 GPU). Pełny przebieg GPU wymaga nowego poda, bo `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). W zakresie brak testów slow z gpu. Ruff 66 wcześniejszych problemów (było 67), zmienione pliki czyste. Przegląd F3.15a-C, `94f9eaa + uncommitted changes` (dopisane testy). CPU `pytest` 6151 passed (82,41 s), GTX 1060 `gpu and not slow` 4232 passed (109,85 s), `slow` z `test_recurrent.py` i `test_convlstm.py` na CPU 2 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 67 wcześniejszych problemów, zmienione testy czyste. F3.15a, `2d6cee9 + uncommitted changes`. CPU `pytest` 6145 passed (142,10 s), testy slow obu plików na CPU 2 passed (10,97 s). GTX 1060 `gpu and not slow` 4232 passed (434,50 s). 0 failed, 0 xfailed. Ruff 67 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.15N-C, `3b1be28 + uncommitted changes` (dopisane testy). CPU `pytest` 6101 passed (98,80 s), GTX 1060 `gpu and not slow` 4226 passed (333,89 s), `slow` z `test_recurrent.py` i `test_convlstm.py` na CPU 2 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 67 wcześniejszych problemów, zmienione testy czyste. F3.15N (`6f5fbd4`), CPU 6084 passed (144,90 s), GTX 1060 `gpu and not slow` 4226 passed (310,83 s), 0 failed, 0 xfailed. Ruff 67 wcześniejszych problemów. F3.15, `ea80d84 + uncommitted changes`. CPU `pytest` 6046 passed, 38 xfailed (87,63 s). GTX 1060 `gpu and not slow` 4212 passed, 14 xfailed (114,47 s). 0 failed. Ruff 67 wcześniejszych problemów, nowe pliki czyste. F3.14d, `d1f4ec8 + uncommitted changes`. CPU `pytest` 6024 passed (137,73 s), GTX 1060 `gpu and not slow` 4199 passed (170,33 s), 0 failed, 0 xfailed. Ruff 67 wcześniejszych problemów w `lunarlearn tests`, zmienione pliki czyste. F3.14c, CPU `pytest` 6009 passed, 0 failed, 0 xfailed (110,59 s), `ruff check scripts tests/scripts` bez uwag. Przegląd F3.14b-C, `8d1b28f + uncommitted changes` (dopisany test). CPU 6005 passed (95,24 s). GTX 1060, `gpu and not slow` na `8d1b28f (clean)` 4199 passed (115,74 s), testy GPU z `test_graph_release.py` po dopisaniu 23 passed. Łącznie 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), w zakresie brak testów `slow` na GPU. Ruff 67 dotychczasowych problemów w `lunarlearn tests`, 83 w całym repo z przykładami (K-026). |

### Punkt kontrolny F4 (F4.11)

Stan na `5ed66e7 (clean)`. Kodu ani testów nie zmieniono. Właściciel przyjął propozycję ze wszystkimi rekomendacjami (D-139–D-141).

- **Kryterium F4 spełnione.** Przykład 02 z `ModelCheckpoint`, `EarlyStopping`, makro-F1 i CosineAnnealing, 2 epoki. Proces zabity po epoce 1, wznowienie z pliku w nowym procesie z innym ziarnem.
  GTX 1060, pełny CIFAR-10: wagi po epoce 1 i 2 oraz historia bitowo identyczne z przebiegiem bez przerwy, `val_acc` 0,7526, `val_loss` 0,714689. CPU, 640 obrazów: wagi po obu epokach także bitowo identyczne.
  Stan callbacków nie jest w pliku (D-124), więc `EarlyStopping` po wznowieniu liczy od nowa. W próbie na CPU przywrócił przez to inne wagi końcowe niż w przebiegu bez przerwy.
  Pułapka: numer epoki w zdarzeniach callbacków liczy się od 0, a w historii od 1.
- **K i D z promptu F4.11.** Wszystkie wymienione K zamknięte, wszystkie wymienione D wdrożone i opisane. Otwarte: K-647, K-653, K-654, K-655 (F5.1 i F5.2).
- **Testy.** Wyniki w tabeli wyżej. Domyślny `pytest` ma ok. 6 s zapasu do limitu 2 min (F3.27: 7556 testów w 90,79 s). Najdłuższe: import pakietu 8,6 s, sekwencja skalera 3,9 s, determinizm akumulacji 3,5 s. → F5.0 (Z-186).
  Ruff `lunarlearn` 42 (F3.27: 56).
- **Pomiar** (RTX 4090, RunPod, pod `lpnbteyf51jz3g`, `F4.11-models`, `5ed66e7 (clean)`, `--suite models --amp both`), ms na krok bez AMP / z AMP:

| Model | F4.10 (`22298b1`) | F4.11 | Zmiana |
|---|---|---|---|
| M1 | 1,94 / 2,31 | 1,619 / 1,945 | −17% / −16% |
| M2 | 30,57 / 33,08 | 10,123 / 11,785 | −67% / −64% |
| M3 | 30,27 / 47,01 | 19,852 / 23,570 | −34% / −50% |

  Narzut AMP: M2 16% (było 8% przy kroku trzy razy dłuższym), M3 19% (było 55%). Kernele to ok. 4,9 ms w M2 i 8,0 ms w M3 (pomiar F4.10e), więc oba modele czekają głównie na hosta. Wnioski dla F8: Z-184.
  Pod przeszedł w `EXITED` po benchmarku (ok. 03:03 UTC), agent go nie zatrzymywał. Pełne `pytest -m gpu` i testy `slow` z `gpu` nie były powtórzone. Ostatnie pełne: F4.10g-C, 6952 passed na tym samym kodzie biblioteki.
- **K-656** wykryły wolne testy CPU, których w całości nie uruchamiano od F3.27. Bisekcja na kopiach commitów: `5665738` przechodzi, `39c6053` (F4.8a) pada. Test `test_overfit_batch` zależy przy tym od ziarna: na 6 ziarnach próg przechodzi 4–5 przebiegów
  na kodzie sprzed F4.8a i po nim. Dwa warianty naprawy sprawdzono na kopii (D-140).
- **Sonda `ml/`** (skrypt poza repo, CPU float64 i float32, GTX 1060 float32, scikit-learn 1.10.0). Zgodne w zwykłych przypadkach: LinearRegression, Ridge bez biasu, drzewa (różnice tylko przy remisach cech), GradientBoostingRegressor (9e-16), BernoulliNB, MultinomialNB,
  GaussianNB na iris, KNN, inertia KMeans i MiniBatchKMeans na CPU, log-wiarygodność GaussianMixture na CPU, PCA i IncrementalPCA z dokładnością do znaku, skalery, PolynomialFeatures, Binarizer, Normalizer, Imputer, OneHotEncoder. Cel LinearSVC 0,4% i LinearSVR 0,03% powyżej optimum.
  Błędy: K-658–K-674, potwierdzone K-224 i K-426. Próbne poprawki na kopii: Ridge 3e-13, Lasso 5e-11, ElasticNet 5e-10, GradientBoostingClassifier z krokiem Newtona 4e-16, XOR w obu drzewach 100%.
  Sprawdzone przed D-139: cel LogisticRegression ze skalą 1/(2nC) zgadza się ze scikit-learn do 3e-7 dla 3 klas, a dla 2 klas dopiero z karą dwa razy większą (2e-8, bez niej różnica prawdopodobieństw 0,08). SAMME na drzewach z `sample_weight` daje te same predykcje co scikit-learn.
- **Wydajność drzew:** 5000×20 na CPU `fit` 0,53 s i `predict` 0,02 s. Na GPU odczyty hosta na próbkę i na węzeł są wolne (F5.5N).
- **Proces.** Podział F4.3 na 4 sesje z przeglądem po każdej się sprawdził: przeglądy znalazły K-599–K-603 i K-605, zwykle zanim oparła się na nich następna sesja. Kontrakty przed T (D-129) zostają i są szersze (D-141), bo większość zadań „a” w F4
  dotyczyła przypadków brzegowych: urządzenia danych, `NaN`, leniwych warstw, zapisu stanu i agregacji partii.

### F4.10g — 13 optymalizatorów jak Adam, kopie list i tensorów indeksu (Z-175, Z-177, Z-178, Z-179, D-138)

Commity: testy i xfail (`ca4deaa`), osiem optymalizatorów (`3d5cb74`), rodzina RAdam (`edbc68c`), Shampoo (`3fdb0d0`), K-650 (`ccc2ef8`), K-651 (`b12736e`), docstring (`842bb59`), testy nowego kodu (`b1d16af`), krok klas QH w miejscu (`b8452cc`). `base_optimizer.py` i układ stanu bez zmian.
1. **Osiem optymalizatorów** (AdamW, AdaBound, Adan, AdaNorm, LAMB, Nadam, QHAdam, QHAdamW): bufory zmieniane w miejscu, a hiperparametry, korekcje i weight decay są liczbami Pythona. QHAdam i QHAdamW budują w miejscu także sam krok, bo inaczej na CPU zostawało kilka tablic pomocniczych naraz (niżej).
2. **RAdam, RAdamW, Ranger, Ranger21:** `rho_t` i `r_t` to liczby Pythona, czyli float64 (K-652). EMA w Ranger21 też w miejscu.
3. **Shampoo:** tak samo przeszczep `graft="adam"`. Przy `graft="sgd"` krok to sama tablica gradientu, więc się jej nie zmienia.
4. **K-650:** `_own_sequence` kopiuje listy, krotki z listami i tablice w `transpose`, `pad`, `flip`, `roll`, `tile`, `im2col`, `col2im`, `col2im_transpose_gather`, `softmax`, `log_softmax`, `normalize`, `l2_normalize` i `renorm`. Typ zostaje, więc NumPy i CuPy przyjmują te same argumenty co wcześniej. Koszt ok. 2,5 µs na krotkę 4 liczb.
5. **K-651:** `_index_tensor` zwraca tensor bez zmian i osobno kopię jego wartości, gdy wynik śledzi gradient. `cross_entropy` nie konwertuje już etykiet, więc kopia jest jedna.
6. **Z-179:** docstring `_col2im_batched` opisuje pamięć (ok. 2× obraz).

**Widoczne zmiany.** Hiperparametry tych klas są typu `float`, a nie tablicami 0-d, także `weight_decay` w `state_dict`. Wagi po krokach różnią się na poziomie zaokrągleń. Wyjątkiem jest float32 w rodzinie RAdam, gdzie wynik jest celowo dokładniejszy.

**Pomiar optymalizatorów** (krok, mediana z median z 3 rund na przemian, ms; `F4.10g-gpu2`, 02:03:44–02:07:30 UTC; przed: `ca4deaa (clean)`, kod biblioteki sprzed zadania; po: `b8452cc (clean)`; float32; skrypt poza repo). Rozrzut między rundami na GPU do ok. 3%. Adam jest punktem kontrolnym.

| Krok, ms | RTX 4090, 200 × 4k | RTX 4090, 1 × 1M | CPU poda, 200 × 4k | CPU poda, 1 × 1M |
|---|---|---|---|---|
| Adam (kontrolny) | 12,9 → 12,8 (−1%) | 0,083 → 0,084 (0%) | 2,05 → 2,04 (0%) | 1,06 → 1,07 (+1%) |
| AdamW | 27,5 → 15,7 (−43%) | 0,154 → 0,097 (−37%) | 3,07 → 2,43 (−21%) | 1,86 → 1,24 (−33%) |
| AdaBound | 29,1 → 16,3 (−44%) | 0,155 → 0,100 (−35%) | 3,00 → 2,34 (−22%) | 1,32 → 1,13 (−14%) |
| Adan | 33,1 → 21,0 (−37%) | 0,174 → 0,139 (−20%) | 4,15 → 3,47 (−16%) | 7,40 → 3,37 (−54%) |
| AdaNorm | 30,4 → 24,3 (−20%) | 0,167 → 0,140 (−16%) | 2,90 → 2,65 (−9%) | 1,70 → 1,14 (−33%) |
| LAMB | 32,9 → 25,9 (−21%) | 0,174 → 0,138 (−21%) | 3,14 → 2,57 (−18%) | 2,03 → 1,43 (−30%) |
| Nadam | 31,8 → 19,8 (−38%) | 0,172 → 0,114 (−34%) | 3,88 → 2,91 (−25%) | 4,98 → 1,46 (−71%) |
| QHAdam | 26,0 → 16,2 (−38%) | 0,147 → 0,111 (−24%) | 3,54 → 2,68 (−24%) | 6,26 → 1,95 (−69%) |
| QHAdamW | 35,5 → 19,0 (−47%) | 0,191 → 0,124 (−35%) | 4,08 → 3,04 (−26%) | 5,93 → 5,23 (−12%) |
| RAdam | 34,5 → 12,4 (−64%) | 0,184 → 0,078 (−57%) | 2,65 → 1,97 (−26%) | 3,16 → 1,16 (−63%) |
| RAdamW | 43,5 → 15,3 (−65%) | 0,231 → 0,092 (−60%) | 3,18 → 2,33 (−27%) | 3,46 → 1,32 (−62%) |
| Ranger | 34,3 → 12,6 (−63%) | 0,189 → 0,083 (−56%) | 2,77 → 2,14 (−23%) | 1,95 → 1,28 (−34%) |
| Ranger21 | 66,6 → 34,6 (−48%) | 0,356 → 0,194 (−45%) | 7,03 → 6,18 (−12%) | 4,40 → 2,85 (−35%) |
| Shampoo | 40,3 → 35,2 (−13%) | 0,364 → 0,353 (−3%) | 10,0 → 9,67 (−3%) | 23,0 → 21,7 (−6%) |

- **Alokator na CPU.** Przed `b8452cc` QHAdam i QHAdamW były przy 1M wolne (5,34 i 6,14 ms, QHAdamW o 3,6% wolniej niż przed zadaniem). Kilka tablic po 4 MB żyło naraz, glibc oddawał je systemowi i krok mapował strony od nowa (QHAdam: ok. 3000 błędów stron na krok, 0 w prototypie kroku w miejscu). Zmiana w `b8452cc` daje wagi identyczne co do bitu (14 konfiguracji, float32 i float64).
  Czas QHAdamW nadal zależy od stanu sterty: 5,2 ms w pomiarze wszystkich klas, a w procesie, który zaczyna od klas QH, 2,7 ms już przed `b8452cc`.
- **Shampoo na CPU przy 1M** nie zależy od wzoru przeszczepu: czas idzie za liczbą błędów stron (23,1–25,6 ms przy 2,9–6,7 tys.). W pierwszym pomiarze wyszło +8%, w drugim −6%, czyli rozrzut.

**M2 i M3, RTX 4090** (tu działają tylko pkt 4 i 5; bez AMP / z AMP, w nawiasie zmiana):

| Krok, ms | przed | po |
|---|---|---|
| M2, 3 rundy (`F4.10g-gpu`, 01:54:39–01:58:58 UTC, po: `b1d16af (clean)`) | 10,20 / 11,87 | 10,24 / 11,99 (+0,4% / +1,1%) |
| M3, 3 rundy (`F4.10g-gpu`) | 19,60 / 23,42 | 19,96 / 23,64 (+1,8% / +0,9%) |
| M3, 6 rund (`F4.10g-gpu2`, po: `b8452cc (clean)`) | 19,84 / 23,62 | 19,72 / 23,59 (−0,6% / −0,2%) |

Żaden model nie przekroczył progu 3%. Dłuższy pomiar M3 nie potwierdził +1,8% z pierwszego, więc to rozrzut.

**Odczyty hosta w LAMB i AdaNorm** (RTX 4090, 200 × 4k, `b8452cc`, 02:12:13–02:12:56 UTC, dwa przebiegi, ms). Wariant bez odczytów pomija tylko warunek na normach, wariant bez norm także ich liczenie.

| | teraz | bez odczytów | bez norm | AdamW |
|---|---|---|---|---|
| LAMB | 26,0 / 25,4 | 19,2 / 18,8 | 13,8 / 13,6 | 15,7 / 15,4 |
| AdaNorm | 24,3 / 23,7 | 17,6 / 17,4 | 14,2 / 14,0 | jw. |

Odczyty warunków to ok. 27% kroku i ponad połowa kosztu norm. Zgodnie z zakresem zadania zostają, propozycja: Z-180.

**Stary i nowy kod.** Wagi po 200 krokach (3 konfiguracje na klasę, CPU): float64 do 0,83 eps, float32 do 2,33 eps. 528 wywołań `gather`, `scatter`, `nll_loss` i `cross_entropy` z nietypowymi indeksami (CPU i GPU): te same wyniki i komunikaty błędów.

**Testy.** W `test_optimizers.py` tabela 13 klas wobec PyTorcha i niezależnych wzorów: bufory bez wspólnej pamięci, snapshot niezmieniony przez następne kroki, wznowienie ze starszego snapshotu, parametr wspólny, `OneCycleLR`. Do tego AdaBound z `gamma=0`, QHAdam z zerowymi `nu`, Ranger21 po zamianie EMA i dokładność w float32 (K-652).
W `test_ops_memory.py`: zmiana listy, tablicy albo tensora po forwardzie, kopia indeksu tylko dla backwardu i hooki tensora indeksu.

**Kontrola czułości** (kopia poza repo): 145 uszkodzeń, wszystkie wykryte (kopie z CuPy na GTX 1060, reszta na CPU). Porażki dotychczasowych / nowych testów, zakres po klasach albo operacjach:

| Uszkodzenie | dotychczasowe / nowe |
|---|---|
| korekcja z krokiem o jeden za mało, `beta1` (Nadam: iloczyn `mu`) | 5–53 / 0–13 (LAMB 5/0: stosunek norm znosi skalę) |
| to samo, `beta2` (w Adanie też `beta3`) | 7–53 / 10–13 |
| `epsilon` pod pierwiastkiem | 2–17 / 10–16 |
| gradient zmieniony w miejscu | 8–53 / 8–16 |
| weight decay po kroku (LAMB: poza stosunkiem norm) | 1–30 / 0–13 |
| zamienione bety | 10–53 / 10–14 |
| próg `rho_t` 4 zamiast 5 (4 klasy) | 6–23 / 11–13 |
| `rho_t` w float32 (4 klasy) | **0** / 1 |
| bufor wspólny ze snapshotem / z wczytanym stanem | 1/26, 3/26 |
| wagi `slow`, EMA albo `prev_grad` bez kopii | 1–38 / 2–13 |
| AdaBound z `gamma=0` bez górnej granicy | **0** / 2 |
| K-650: brak kopii, osobno w każdej operacji z pkt 4 (`normalize` i `l2_normalize` mają wspólny kod), w listach zagnieżdżonych i w tablicach | **0** / 2–10 |
| K-651: brak kopii w `gather`, `scatter`, `nll_loss` | 1–2 / 10–20 |
| K-651: kopia także bez gradientu; druga kopia w `cross_entropy`; podmieniony tensor (hooki) | **0** / 1–12 |

- **Poza zakresem.** K-653: hook na tensorze etykiet nie działa w `nll_loss`. K-654: na GPU redukcje z listą osi i `roll` z tablicą CuPy kończą się `TypeError` dopiero w `backward`. Tablica 0-d jako `axis` redukcji, `cumsum`, `concatenate` i `stack` nie jest kopiowana, ale dokumentacja mówi tam o liczbie albo krotce.
- Nowe: K-653, K-654, Z-180, Z-181 (nie są pilne; przyjęte 2026-12-24: Z-180 → F8, Z-181 → F5). Pod `lpnbteyf51jz3g` działa nadal (`RUNNING`), bez zadań w tle. Agent go nie włączał ani nie zatrzymywał. Wyniki JSON: `/workspace/runs/F4.10g-gpu/out` i `/workspace/runs/F4.10g-gpu2/out`.

### Przegląd F4.10g-C — 13 optymalizatorów w miejscu, K-650, K-651, K-652, Z-179

**Autorem i recenzentem był Claude Code** (osobne sesje, model recenzenta: Claude Opus 5.6).
Zakres: `ca4deaa`–`e6c779b`. Wynik: jedna uwaga, K-650 jest naprawione niepełnie (pkt 4, K-655). Poza tym bez błędów. Kod biblioteki i istniejące testy bez zmian.
1. **Wzory.** W każdej z 13 klas `epsilon`, weight decay i przycięcie są w tych samych miejscach co przed zmianą i zgadzają się z docstringiem. Stary i nowy kod (`ca4deaa` wobec `66d86e1`, skrypt poza repo, 31 konfiguracji, 25 kroków, parametry 0-d, puste i 4D, zerowe i brakujące gradienty, `lr_scale`, decay parametru):
   różnica wag do 0,9 eps w float64 i 1,8 eps w float32, na CPU i GTX 1060. Żaden krok nie zmienił `param.grad`.
2. **Stan.** `state_dict` robi `deepcopy`, a wczytanie kopiuje każdy bufor. Stary `weight_decay` (tablica 0-d) wraca jako liczba. `swap_weights_with_ema` zamienia dwie różne tablice, więc EMA w miejscu nie rusza wagi. Chronią to testy z F4.10g.
3. **K-652.** RAdam i RAdamW wobec torch, a Ranger i Ranger21 wobec wzorca opartego na torch (float64), macierz 20×30, `beta2` 0,999, 0,99 i 0,9, CPU i GTX 1060: względny błąd kroku w float32 to najwyżej 4e-7 przed progiem `rho_t` (kroki 4–5) i 2e-5 po nim (kroki 6–9). Drugi wynik to zaokrąglenie wagi.
4. **K-650.** Przejrzane wszystkie argumenty czytane w `_backward` w `lunarlearn/`. **Luka: `max`, `min` i `norm` z `ord=±inf`** przy `keepdims=True` na GPU: lista osi albo tablica NumPy zmieniona przed `backward` daje zły gradient bez ostrzeżenia (`_count_ties` czyta `axis`). Tak samo przed F4.10g.
   Wpis K-654 podawał, że redukcje z listą osi zawsze zgłaszają błąd. To prawda tylko bez `keepdims=True`. Na CPU NumPy odrzuca listę. Pozostałe operacje z K-650 są poprawne.
5. **K-651.** 843 wywołania (`gather`, `scatter`, `nll_loss`, `cross_entropy`, warstwa `CrossEntropy` i operacje z K-650; krotki, listy, liczby, `None`, tablice, tensory, błędne argumenty) na CPU i GTX 1060: te same wyniki, gradienty i komunikaty co w starym kodzie. Pod `autocast` zmiana etykiet po forwardzie też nie zmienia gradientu.
6. **Z-179.** Docstring zgadza się z kodem i z pomiarem z F4.10f-C. W `utils.py` zmienił się tylko on.
7. **Pomiar.** Tabela 13 klas oraz wiersze M2 i M3 przeliczone z JSON-ów na podzie: zgodne. Kolejność „przed” i „po” zmienia się między rundami. Pliki `src` obu wersji mają sumy MD5 zgodne z gitem (4 pliki). Tabeli odczytów hosta w LAMB i AdaNorm nie sprawdzano.
8. **Commity i testy.** Opisy poprawnie tłumaczą błędy i matematykę, poza `Fixes: K-650` (pkt 4). W commitach napraw diff testów to tylko usunięte markery `xfail`. Wyrocznią są torch i niezależne wzory. Testy K-650 i K-651 porównują gradient z przebiegiem bez zmiany argumentu.

**Kontrola czułości** (kopia poza repo, CPU): 45 własnych uszkodzeń, 40 wykryły dotychczasowe testy, 3 przechodziły i mają teraz testy. Dwa zostają bez testu. Usunięta kontrola urządzeń w `_cross_entropy_impl` nie zmienia wyniku testów także na GTX 1060, bo tę samą robi `nll_loss`.
`_own_sequence` zwracające krotkę zamiast listy sprawiłoby, że CPU przyjmuje listę osi. To właśnie ma rozstrzygnąć Z-181, więc test utrwalałby zachowanie do zmiany.

| Nowy test | Wykrywane uszkodzenie |
|---|---|
| `test_step_only_reads_an_unprocessed_gradient` (Ranger21 bez centralizacji i przycięcia, Shampoo z `graft="sgd"`; wobec wzorców, CPU i GPU) | krok zmienia `param.grad` w miejscu, 2 uszkodzenia |
| `test_index_array_must_have_an_integer_dtype` (5 operacji, float64 i bool, CPU i GPU) | kopia tablicy indeksu rzutowana na int64, czyli 1,5 albo `True` jako indeks 1 |

- Nowe: K-655 i Z-182 (nie jest pilna; przyjęta 2026-12-24 → F5, razem z Z-181). Testy: patrz §1. Pod `lpnbteyf51jz3g` działa nadal (`RUNNING`), bez zadań w tle z tej sesji. Agent go nie włączał ani nie zatrzymywał.

### Przegląd F4.10e-C — Adam w miejscu, normalizacje jako jeden węzeł, K-649

**Autorem i recenzentem był Claude Code** (osobne sesje, model recenzenta: Claude Opus 5.6).
Zakres: `d3d8587`–`ec69ae4`. Wynik: w zmianach F4.10e nie znaleziono błędów. Kod biblioteki i istniejące testy bez zmian. Nowe K-651 jest starsze niż F4.10e.
1. **Adam.** `load_state_dict` kopiuje każdy bufor (`_copy_like`), a `state_dict` robi `deepcopy`, więc aktualizacja w miejscu nie zmienia pliku, snapshotu ani innego parametru. Tablica podana do `Parameter(...)` i tablica gradientu zostają bez zmian.
   Tablica przypisana przez `param.data = arr` jest wagą, więc krok ją zmienia, tak samo jak przed F4.10e. `OneCycleLR` ustawia `beta1` jako float, co pasuje do nowych pól.
2. **Wzór normalizacji** wyprowadzony niezależnie zgadza się z kodem i docstringiem. Z s = 1/√(v+ε), ∂v/∂z_j = 2(z_j−μ)/n i ∂s/∂z_j = −s²·x̂_j/n wychodzi dL/dz = s·(g − mean(g) − x̂·mean(g·x̂)), także gdy W różni się w obrębie grupy.
3. **Stary i nowy kod** (`d3d8587` wobec `a679fa2`, CPU, skrypt poza repo, 102 przypadki: dtype wejścia i wag, partie 0 i 1, `momentum`, hooki, `checkpoint`, typy argumentów `slice`, `where`, `clip` i `repeat`). BatchNorm z jedną wartością na kanał nadal zgłasza `ValueError`, a partia 0 działa. Różnice:
   - Hook aktywacji na **`W` lub `b`** normalizacji też dostaje teraz wynik warstwy. Hook na `W` działał wcześniej na `W·x̂`, przed dodaniem `b`. Sekcja F4.10e wymienia tylko hook na wejściu. W `lunarlearn/` nikt takiego hooka nie rejestruje.
   - Wejście float16 poza `autocast`: statystyki liczą się w szerszym typie wag, a nie we float16, więc wynik jest dokładniejszy.
   - `m` i `v` Adama zostają w `backend.DTYPE`, także gdy waga albo gradient ma float64 (możliwe tylko po zmianie `set_dtype` po utworzeniu parametru). Stary kod przechodził wtedy na float64. Taki sam typ daje odczyt stanu z pliku.
4. **K-649.** Cztery operacje nie czytają już tablicy użytkownika, a bez gradientu nie kopiują. Zdanie z wpisu K-649, że `gather`, `scatter`, `nll_loss` i `cross_entropy` są odporne, jest prawdziwe tylko dla tablic, nie dla tensorów (K-651).
5. **Pomiar.** Krok M1–M3, pule, `Embedding` i rozbicie zysku przeliczone z plików JSON na podzie, a liczby i czasy kerneli z CSV `nsys`: zgodne z tabelami F4.10e. Urządzenie i wersja kodu są podane, koszt K-649 osobno (0,25 ms bez AMP, 0,27 ms z AMP). Drobna uwaga: w `F4.10e-alternate` warianty „sam Adam”
   i „bez K-649” to częściowo cofnięte kopie drzewa, a ich pliki JSON mają etykiety `c5fd35a (clean)` i `6e670ec (clean)`.

**Testy F4.10e** porównują z PyTorchem i `check_grad`. Testy K-649 porównują gradient z przebiegiem bez zmiany tablicy, więc oczekiwana wartość nie zależy od błędu. W commicie naprawy diff testów to tylko usunięte markery `xfail`.

**Kontrola czułości** (kopia poza repo): 48 uszkodzeń. 45 wykryły dotychczasowe testy (w tym 3 tylko na GPU i 1 w `test_optimizer_state.py`), 3 przechodziły i mają teraz testy. Poza tym trzy zmiany nie są uszkodzeniami, które warto testować: jedna nie zmienia wyniku,
`backend.xp` zamiast modułu wagi w Adamie dotyczy tylko wag na innym urządzeniu niż bieżące, a typ statystyk pominięty w ewaluacji zmienia tylko dtype wyniku przy statystykach szerszych niż wagi.

| Nowy test | Wykrywane uszkodzenie |
|---|---|
| `test_norm_operand_hook_matches_torch` (36 przypadków: wejście, `W`, `b`; zwykły przebieg i `checkpoint`; gradienty wobec torch) | hooki tylko z wejścia; hooki bez `b` |
| `test_repeats_are_copied_only_for_backward` (CPU i GPU) | `repeat` kopiuje także bez gradientu |

- Nowe: K-651 i Z-178 (nie są pilne; Z-178 przyjęta 2026-12-23 → F4.10g pkt 5). Testy: patrz §1. Pod `5zgp8epy64hiki` działa nadal (`RUNNING`), bez zadań w tle. Agent go nie włączał ani nie zatrzymywał.

### Przegląd F4.10f-C — jedna transpozycja w im2col i col2im (Z-173)

**Autorem i recenzentem był Claude Code** (osobne sesje, model recenzenta: Claude Opus 5.6).
Zakres: `42e4b58`–`45a8e50`. Wynik: w zmianach F4.10f nie znaleziono błędów, wyniki są poprawne. Jedna uwaga o nieopisanym koszcie pamięci (pkt 3, Z-179). Kod biblioteki i istniejące testy bez zmian.
1. **Osie.** Losowe wywołania im2col, col2im i transpozycji (skrypt poza repo; 1D–3D, nierówne wymiary, jądra, kroki, dylatacje i padding, partie 1–20, grupy 1 i 2, trzy typy, układy C i F) porównane ze starym kodem (`e496c65`) co do bitu
   i z niezależną wyrocznią, która liczy pozycję każdego elementu z definicji: 121 741 na CPU i 18 311 na GTX 1060, bez różnic. Autor nie sprawdzał równości bitowej na GPU.
2. **Wynik** jest w układzie C, ma typ wejścia i nie współdzieli z nim pamięci, a wejście się nie zmienia (te same wywołania). float16 sumuje w typie mastera i zaokrągla raz, co chroni `test_scatter_add_precision.py`.
3. **Pamięć i ponawianie.** Docstring `_im2col_batched` zgadza się z pomiarem (`tracemalloc`, wejście 8 MiB, okno 2: pierwsza próba 16,0 MiB, partie po 8 z 32 próbek 12,0 MiB; jądro 3: 75,6 i 86,5 MiB, czyli „can be less” jest trafne).
   **Uwaga: col2im i transpozycje bez zmiany typu potrzebują teraz ok. 2× pamięci obrazu zamiast 1×**, na CPU i GPU, bo suma i przestawiony wynik istnieją naraz. Sekcja F4.10f i commit `cc90f1e` wymieniają tylko dodatkowy kernel.
   Pod AMP (float16) dwie tablice były już wcześniej. Na GTX 1060 z limitem puli 1,3–1,8× obrazu ponawianie partiami daje poprawny wynik, a przy 1,05× kończy się `OutOfMemoryError`. Stary kod mieścił się w każdym z tych limitów za pierwszym razem.
   W M2 pula rośnie tylko o 2,2 MiB (669,7 → 671,9), więc zmiana nie wymaga cofnięcia.
4. **Pomiar.** Tabele F4.10f przeliczone z JSON-ów na podzie: krok M1–M3, pule i `conv2d_im2col` się zgadzają, a z pomiaru im2col/col2im osobno sprawdzono rundę 1. Wersje kodu to `42e4b58`, `7554300` i `cc90f1e` (`(clean)`, suma MD5 `utils.py` zgodna z gitem), przebiegi na przemian w 3 rundach, zysk pkt 1 i pkt 2 podany osobno.
   Drobna uwaga: w każdej rundzie kolejność wariantów była ta sama. Różnice na CPU (−32% i −10%) są dużo większe niż rozrzut, więc nie zmienia to wniosku.
5. **Drobne.** Komentarz przy `_SAMPLE_BLOCKS` w `test_ops_c.py` mówi, że przypadki mają różne kroki i dylatacje na każdej osi. Dotyczy to tylko przypadków `dilated`, ale to wystarcza do wykrycia zamiany osi.

**Kontrola czułości** (kopia poza repo, CPU poda i RTX 4090): 68 uszkodzeń: zamiana osi kroku, dylatacji i paddingu, pominięte obcięcie brzegu, `empty` zamiast `zeros`, układ, typ i znak sumy, granice bloku w `_pack_sample_last`, ponawianie.
64 wykryły dotychczasowe testy, 2 przechodziły i mają teraz testy. Dwa pozostałe nie zmieniają wyniku: kopia całego wejścia albo zatrzymane kawałki kolumn przy ponawianiu na GPU tylko zwiększają zużycie pamięci.

| Nowy test | Co chroni |
|---|---|
| `test_patch_fallback_keeps_float16` (9 przypadków: im2col, col2im i transpozycja, 1D–3D, 9 próbek w partiach 5 i 3; wobec torch bez tolerancji) | `im2col` ponawiane partiami zwraca typ mastera zamiast float16 (dotąd niewykrywane) |
| `test_folding_retries_under_cupy_memory_limit` (GPU, col2im i transpozycja) | ponawianie na prawdziwym limicie puli, bez sztucznego błędu; pada, gdy ponawianie trzyma wyniki wcześniejszych partii (dotąd niewykrywane) albo traceback z tablicami. Dotąd prawdziwy limit sprawdzał tylko test im2col |

- Nowe: Z-179 (nie jest pilna; przyjęta 2026-12-23 → F4.10g pkt 6). Nowych K nie ma. Testy: patrz §1. Pod `5zgp8epy64hiki` działa nadal (`RUNNING`), bez zadań w tle. Agent go nie włączał ani nie zatrzymywał.

### F4.10f — jedna transpozycja w im2col i col2im (Z-173, D-138)

Commity: testy (`42e4b58`), im2col (`7554300`), col2im i transpozycje (`cc90f1e`). Publiczne API, układ kolumn i układ pamięci wyników bez zmian.
1. **im2col.** `X` jest przed pętlą przestawiany do (C, …, N) przez `_pack_sample_last`, a pętla kopiuje zwykłe wycinki. Na GPU pomocnik oddaje widok, więc kernele są te same. Na CPU dochodzi tablica wielkości wejścia.
   Docstring `_im2col_batched` mówi teraz, że na CPU ponowienie partiami może potrzebować mniej pamięci niż pierwsza próba, a na GPU nadal pomaga tylko, gdy zwolni się pamięć.
2. **col2im i transpozycje.** Suma powstaje w buforze (C, …, N), a po pętli jedno `transpose(…).astype(cols.dtype, order="C")` przestawia osie i rzutuje. Kolejność dodawania i sumowanie float16 w typie mastera bez zmian. Na GPU to jeden kernel więcej na wywołanie.
- `_im2col_transpose*` bez zmian. Żaden punkt nie trafił na punkt stopu.

**Pomiar** (przebiegi na przemian, 3 rundy, mediana z median, ms; przed: `42e4b58 (clean)`, kod biblioteki jak `e496c65`; pkt 1: `7554300 (clean)`; pkt 1 i 2: `cc90f1e (clean)`; `F4.10f-cpu`, 18:06:51–18:10:04 UTC, i `F4.10f-gpu`, 18:10:04–18:11:53 UTC).

| CPU poda (Ryzen 9 7950X, 13 wątków BLAS) | przed | po pkt 1 | po pkt 1 i 2 |
|---|---|---|---|
| **Krok M2** | 485,4 (483–491) | 329,5 (327–333), −32% | **295,1** (279–296), −39% (−10% wobec pkt 1) |
| `--profile m2` (jeden przebieg): im2col i col2im / cały krok | 237,5 / 467,8 | 102,2 / 328,7 | 63,8 / 292,2 |
| Conv2D 128×3→32, 32×32, forward / backward | 7,31 / 14,3 | 6,83 / 14,4 | 6,86 / 10,3 |
| Conv2D 128×32→48, 16×16 | 13,2 / 54,3 | 10,9 / 54,6 | 11,4 / 44,0 |
| Conv2D 128×96→128, 4×4 | 2,44 / 6,49 | 2,20 / 6,49 | 2,22 / 2,95 |

| im2col / col2im, CPU poda, float32 | przed | po pkt 1 i 2 |
|---|---|---|
| okno 2, krok 2, 128×32×32×32 | 128,8 / 9,57 | 6,24 / **13,4** |
| okno 2, krok 2, 128×64×16×16 | 55,8 / 3,38 | 1,07 / 2,79 |
| okno 2, krok 2, 128×33×32×32 | 14,2 / 7,96 | 2,67 / 6,86 |
| jądro 3, 128×32×34×34 | 32,5 / 66,1 | 21,9 / 22,1 |
| jądro 3, 128×48×18×18 | 8,61 / 22,9 | 7,62 / 6,55 |

| RTX 4090, RunPod, bez AMP / z AMP | przed | po pkt 1 | po pkt 1 i 2 |
|---|---|---|---|
| Krok M2 | 10,16 / 11,94 | 10,06 / 11,81 | 10,21 / 11,93 |
| Pula M2, MiB | 669,7 | 669,7 | 671,9 |
| Conv2D 128×3→32, backward | 0,245 / 0,277 | 0,244 / 0,271 | 0,250 / 0,276 |
| Conv2D 128×32→48, backward | 0,332 / 0,287 | 0,331 / 0,286 | 0,249 / 0,271 |
| Conv2D 128×96→128, backward | 0,246 / 0,270 | 0,240 / 0,264 | 0,250 / 0,269 |
| Krok M1 (jeden przebieg) | 1,639 / 1,980 | — | 1,635 / 1,973 |
| Krok M3 (jeden przebieg, osobny proces) | 19,96 / 23,87 | — | 19,70 / 23,68 |

- **col2im w pierwszym poolingu jest wolniejszy** (ok. 7–11 → 13,4 ms, w trzech rundach), jak w prototypie. Nie zjada zysku: cały krok M2 i tak skraca się po pkt 2 o 34 ms. Bloki po 8 próbek w końcowym przestawieniu osi nie pomagają
  (sam NumPy, CPU poda: 3,0 ms w każdym wariancie), więc nie ma propozycji Z.

**Równość ze starym kodem** (skrypty poza repo, CPU): 246 tys. losowych wywołań im2col, col2im i transpozycji na kodzie końcowym (1D–3D, partie 1–20, grupy 1, 2, 4, trzy typy, cztery układy pamięci) i 258 tys. po samym pkt 1 identycznych co do bitu, z tym samym dtype i układem C.
Trening małej sieci (Conv2D z grupami i dylatacją, dwa `MaxPool2D`, `AveragePool2D`, transpozycja, Adam, 10 kroków) w float32 i float64: gradienty i wagi identyczne co do bitu. Na GPU równości bitowej nie sprawdzano, są tylko testy wobec torch.

**Testy** (433 na CPU i tyle samo na GPU, przechodzą na starym kodzie): `test_windows_of_sample_blocks` (1D–3D, partie 1, 7, 8, 9 i 20, trzy typy, forward i backward wobec torch) i `test_patch_array_layouts` (cztery układy pamięci wejścia, jądro 1 i 2, wynik ciągły w C i w osobnej pamięci)
w `test_ops_c.py` oraz `test_pool_batch_sizes` w `test_pooling.py`. Małe liczby całkowite sumują się dokładnie w każdym typie, więc pierwsze dwa porównują bez tolerancji.

**Kontrola czułości** (kopia poza repo, CPU; porażki dotychczasowych / nowych testów; bez uszkodzenia 0).

| Uszkodzenie | 1D | 2D | 3D |
|---|---|---|---|
| im2col: wycinek na złej osi | 147/69 | 271/87 | 96/77 |
| im2col: zamienione osie przestrzenne | — | 265/87 | 96/77 |
| im2col: pominięte przesunięcie | 125/73 | 238/83 | 85/73 |
| oś próbek nieprzywrócona, col2im / transpozycja | 60/40, 43/28 | 129/48, 60/28 | 41/40, 28/28 |
| zamienione osie przestrzenne, col2im / transpozycja | — | 177/72, 74/47 | 33/62, 11/47 |
| wynik w układzie innym niż C, col2im / transpozycja | **0**/8, **0**/8 | **0**/8, **0**/8 | **0**/8, **0**/8 |
| suma w float16, col2im / transpozycja | 2/0, 2/0 | 2/0, 1/0 | 1/0, 1/0 |
| wynik zostaje w typie mastera, col2im / transpozycja | 1/16, 1/16 | 1/16, 1/16 | 1/16, 1/16 |
| `=` zamiast `+=`, col2im / transpozycja | 63/26, 45/26 | 116/36, 56/26 | 21/26, 21/26 |
| pominięte przesunięcie, col2im / transpozycja | 84/62, 55/47 | 181/72, 74/47 | 57/62, 37/47 |
| `_pack_sample_last` gubi ostatni niepełny blok | razem 29/82 | | |

- Nowych K i Z nie ma. Pod `5zgp8epy64hiki` działa nadal (`RUNNING`), bez zadań w tle. Agent go nie włączał ani nie zatrzymywał. Wyniki JSON: `/workspace/runs/F4.10f-{cpu,gpu}/out`, wersje kodu: `/workspace/runs/F4.10f-src-{before,im2col,col2im}`.

### F4.10e — Adam w miejscu, normalizacje jako jeden węzeł, kopie argumentów (K-649, D-138)

Commity: testy i xfail K-649 (`d3d8587`), Adam (`6993e0c`), LayerNorm i BatchNorm (`71fe91f`), K-649 (`fe0b155`), testy nowego kodu (`6e670ec`), sumy gradientów wag normalizacji oś po osi (`c487136`).
1. **Adam.** `m` i `v` są zmieniane w miejscu, korekcje `1 - beta**t` to liczby Pythona, a krok to `lr / bc1 * m / (sqrt(v) / sqrt(bc2) + eps)`. Kerneli na parametr jest 15 zamiast 21. Format stanu i kolejność weight decay bez zmian.
2. **LayerNorm i BatchNorm** (też 1D–3D) wołają prywatne `_affine_normalize` (`nn/layers/_normalization.py`): jeden węzeł z backwardem policzonym ręcznie, bez nowego op-u w `ops`. BatchNorm w ewaluacji podaje stałe statystyki, więc gradient nie ma członów średniej i wariancji.
   Obliczenia w float32 pod `autocast`, statystyki bieżące oraz przypadki partii 0 i 1 bez zmian.
3. **K-649.** `slice`, `where`, `clip` i `repeat` kopiują tablicę albo listę użytkownika, gdy wynik śledzi gradient. Bez gradientu kopii nie ma. Docstring `checkpoint` mówi, że tablice czytane przez `fn` są przy ponownym liczeniu czytane jeszcze raz.

**Widoczne zmiany zachowania:**
- `beta1`, `beta2` i `epsilon` w `Adam` są liczbami Pythona, a nie tablicami 0-d.
- Hook aktywacji na wejściu LayerNorm lub BatchNorm działa raz, na wyniku warstwy. Wcześniej działał na wynikach operacji pośrednich (średnia, wariancja, różnica).
- W float32 `m` i `v` Adama różnią się od starych o najwyżej ok. 113 eps, bo bety nie są już zaokrąglane do float32. Wagi różnią się o 1–2 eps.

**Równość ze starym kodem** (skrypt poza repo, CPU, 900 losowych wywołań na warstwę i 200 kroków Adama; na `6e670ec`, przed zmianą kolejności sumowania w `c487136`): forward obu warstw i statystyki bieżące identyczne co do bitu, `m` i `v` w float64 identyczne, gradienty W i b w granicach ok. 10 eps.
Gradient wejścia nie jest identyczny co do bitu. Jego błąd float32 względem float64 jest taki sam jak w starym kodzie (mediana dla grup po 128 wartości 9,0e-8 wobec 9,2e-8).

**Pomiar, RTX 4090, RunPod** (przebiegi na przemian, 3 rundy, mediana z median, ms; przed: `c5fd35a (clean)`, po: `c487136 (clean)`; `F4.10e-final`, 17:19:19–17:20:43 UTC; M3 w osobnym procesie).

| | bez AMP, przed → po | z AMP, przed → po |
|---|---|---|
| Krok M1 | 1,753 → 1,632 (−7%) | 2,093 → 1,980 (−5%) |
| **Krok M2** | 13,59 → **10,25** (−25%) | 15,36 → **12,02** (−22%) |
| **Krok M3** | 23,54 → **19,70** (−16%) | 27,40 → **23,62** (−14%) |
| Pula M2 / M3, MiB | 832 → 680 / 1397 → 1264 | tak samo |
| LayerNorm 64×128×128, forward / backward | 0,270 → 0,134 / 0,346 → 0,168 | 0,278 → 0,141 / 0,350 → 0,169 |
| LayerNorm 8192×512, forward / backward | 0,295 → 0,177 / 0,488 → 0,322 | 0,308 → 0,179 / 0,490 → 0,323 |
| Krok Adama: 1×1M / 50×16k / 200×4k | 0,106 → 0,085 / 4,30 → 2,82 / 16,96 → 11,29 | — |
| Profil hosta, normalizacje: M2 / M3 | 4,67 → 1,72 / 4,37 → 1,85 | 4,78 → 1,77 / 4,63 → 1,88 |
| Profil hosta, optymalizator: M2 / M3 | 2,05 → 1,40 / 4,68 → 3,25 | 2,06 → 1,41 / 4,69 → 3,26 |

| Kernele na krok (`nsys`, bez AMP), ms / liczba | M2, przed → po | M3, przed → po |
|---|---|---|
| razem | 5,51 / 1273 → 4,86 / 937 | 8,77 / 2539 → 8,02 / 2060 |
| normalizacje (bez redukcji CUB, które `nsys` liczy osobno) | 1,29 / 342 → 0,98 / 180 | 0,94 / 304 → 0,69 / 184 |
| Adam | 0,49 / 420 → 0,34 / 300 | 1,25 / 1050 → 0,87 / 750 |

| CPU poda, 13 wątków BLAS, ms (`F4.10e-cpu-final`, 17:22:54–17:24:27 UTC) | przed | po |
|---|---|---|
| Krok M2 | 520,7 (518–537) | 505,0 (476–508) |
| Krok M3 | 550,0 (512–550) | 527,9 (488–534) |
| LayerNorm 64×128×128, forward / backward | 3,09 / 5,31 | 1,14 / 1,61 |
| LayerNorm 8192×512, forward / backward | 9,96 / 23,9 | 6,00 / 10,9 |
| Krok Adama: 1×1M / 50×16k / 200×4k | 1,41 / 1,30 / 2,50 | 0,97 / 1,07 / 2,04 |

- **Rozbicie zysku w M3** (`F4.10e-alternate`, `6e670ec (clean)`, 17:10:53–17:13:26 UTC, bez AMP / z AMP): przed 23,68 / 27,48, sam Adam 22,29 / 26,39, razem z normalizacjami 19,41 / 23,21, razem z K-649 19,66 / 23,48 ms.
- **Koszt K-649:** ok. 0,25 ms na krok M3 (1,3%), blisko rozrzutu między rundami. Forward `Embedding` 0,121 → 0,127 ms, z AMP 0,126 → 0,133 ms.
- **Sumowanie po kilku osiach w CuPy.** Pierwsza wersja (`71fe91f`) sumowała gradienty W i b po osiach (0, 1) jednym wywołaniem. Trafia ono do ogólnego kernela: 75 µs dla 64×128×128, a oś po osi 18 µs (256×128×512: 273 i 32 µs).
  Kernele normalizacji w M3 trwały przez to 1,64 ms zamiast 0,94 ms, choć krok się nie wydłużył, bo ogranicza go host. `c487136` używa istniejącego `unbroadcast`, który sumuje oś po osi.

**Testy.** Wyrocznią jest PyTorch (także stan Adama i weight decay z harmonogramem) oraz `check_grad`. Pliki: `test_optimizers.py`, `test_normalization.py`, `test_batchnorm.py`, `test_ops_memory.py`. Testy z `d3d8587` przechodzą na starym kodzie, poza xfailami K-649, których markery usunęła naprawa.

**Kontrola czułości** (kopia poza repo, CPU; porażki dotychczasowych / nowych testów; bez uszkodzenia 0).

| Uszkodzenie | Porażki |
|---|---|
| Adam: krok o jeden za mało w obu korekcjach / tylko w `bc2` | 16/11, 16/11 |
| Adam: eps pod pierwiastkiem / `bc2` bez pierwiastka | 13/8, 16/11 |
| Adam: weight decay po kroku | 1/2 |
| Adam: gradient zmieniony w miejscu / `m` to tablica gradientu | 16/11, 16/11 |
| Adam: wczytany stan współdzieli bufory ze snapshotem | **0**/2 |
| normalizacja: brak członu x̂·mean(g·x̂) / brak mean(g) | 24/69, 24/71 |
| normalizacja: eps poza pierwiastkiem | 41/133 |
| normalizacja: wzór dla stałych statystyk w treningu / wzór treningowy w ewaluacji | 24/71, 6/24 |
| normalizacja: gradient z góry / x̂ zmienione w miejscu | 24/95, 24/65 |
| normalizacja: gradienty W i b bez sumowania po osiach | 24/104 |
| normalizacja: hooki pominięte / dtype tylko z wejścia | **0**/12, **0**/6 |
| LayerNorm: waga mastera zamiast `to_compute` / tylko pierwsza oś | **0**/4, 4/29 |
| BatchNorm: średnia tylko po partii / tylko po osiach przestrzennych | 41/45, 41/45 |
| BatchNorm: statystyki zmieniane w ewaluacji / ewaluacja na statystykach partii | 19/28, 15/34 |
| BatchNorm: bez korekty Bessela / zamienione wagi momentum | 21/0, 25/0 |
| brak kopii w `slice` / `where` / `clip` / `repeat` | **0**/17, **0**/7, **0**/3, **0**/4 |
| `slice` kopiuje także bez gradientu | **0**/1 |

- Nowe: K-650, Z-175, Z-176, Z-177 (przyjęte 2026-12-23: Z-175 i Z-177 → F4.10g, Z-176 → F7). Pod `5zgp8epy64hiki` działa nadal (`RUNNING`), bez zadań w tle. Agent go nie włączał ani nie zatrzymywał.
  Wyniki: `/workspace/runs/F4.10e-{before,alternate,after,cpu,final,cpu-final}`. `F4.10e-after` i `F4.10e-cpu` dotyczą kodu sprzed `c487136`.

### F4.10d2 — kopie po `transpose` na CPU i porządki po F4.10d (Z-171, Z-172, D-138)

Commity: testy (`58101a3`), pkt 1 (`097dc2b`), pkt 2 (`b9a4134`). Publiczne API i wyniki bez zmian.
1. **Z-171.** `_pack_sample_last` (`core/tensor/utils.py`) kopiuje widok do układu C blokami po `_COPY_BLOCK = 8` elementów ostatniej osi. Używa go backward `reshape`. Działa tylko dla tablic NumPy, które nie są ciągłe w układzie C
   i mają na ostatniej osi największy krok (co do modułu, osie długości 1 pominięte). W innych przypadkach i na GPU zwraca wejście, czyli działa dotychczasowa ścieżka.
2. **Forward `transpose` bez zmian.** Założenie promptu się nie potwierdziło: konstruktor `Tensor` kopiuje przez `astype` z `order="K"`, więc wynik zachowuje układ źródła, a kopia (128, 32, 32, 32) trwa 0,47 ms. Bloki nie mają tam czego skracać
   (kopia C 3,17 ms, kopia C blokami 3,16 ms). Koszt przechodzi na operacje, które czytają ten układ (`np.pad`: 4,9 ms wobec 1,0 ms dla układu C). Wariant z wynikiem `transpose` w układzie C skraca krok M2 o dalsze 3,8–4,8%, poniżej progu 5%, więc nie jest wdrożony (Z-174).
3. **Z-172.** `_scatter_add_flat` usunięte. Docstring `_im2col_batched` mówi, że ponowienie pomaga tylko wtedy, gdy między próbami zwolni się pamięć. `CastCounter` bez zdania o arytmetyce indeksów.

**Pomiar** (przebiegi na przemian, 3 rundy, mediana z median, ms; przed: `e4f388f (clean)`, kod biblioteki jak `bc93f51`, po: `b9a4134 (clean)`; `F4.10d2-alternate`, 04:06:20–04:10:20 UTC, i `F4.10d2-gpu`, od 04:10:44 UTC; każdy model w osobnym procesie).

| | przed | po |
|---|---|---|
| **Krok M2, CPU poda** (Ryzen 9 7950X, 13 wątków BLAS) | 623,0 (615–648) | **497,3** (497–534), −20% |
| Krok M3, CPU poda | 543,0 | 540,2 |
| `--profile m2`, CPU poda: conv (pad, reshape, transpose) / im2col i col2im | 134,1 / 263,3 | 29,6 / 254,0 |
| Conv2D 128×3→32, 32×32, CPU poda, forward / backward | 7,94 / 130,1 | 7,83 / **14,9** |
| Conv2D 128×32→48, 16×16, CPU poda | 13,3 / 59,5 | 13,3 / 55,2 |
| Conv2D 128×96→128, 4×4, CPU poda | 2,76 / 7,71 | 2,61 / 6,69 |
| Krok M2, RTX 4090, RunPod, bez AMP / z AMP | 13,66 / 15,47 | 13,72 / 15,47 |

| Kopia gradientu, float32, ms | CPU poda: zwykła / 4 / 8 / 16 | CPU lokalny: zwykła / 4 / 8 / 16 |
|---|---|---|
| (128, 32, 32, 32) | 136,7 / 3,3 / **2,1** / 60,7 | 68,5 / 26,1 / 15,7 / 10,4 |
| (128, 33, 32, 32) | 14,8 / 3,4 / 1,9 / 3,4 | 16,2 / 24,9 / 15,4 / 11,2 |
| (128, 128, 4, 4) | 0,99 / 0,19 / 0,12 / 0,19 | 0,70 / 1,21 / 0,81 / 0,51 |

- **Koszt uboczny.** Długa ostatnia oś przy bardzo małej reszcie tablicy jest wolniejsza, bo każdy blok to osobne wywołanie NumPy: macierz (10000, 10) po transpozycji 0,03 → 0,34 ms (CPU poda). Modele M1–M3 takich gradientów nie mają. Warunku na rozmiar nie dodano dla czytelności.
- **Układ pamięci.** Gdy `reshape` nie musi kopiować (np. nie zmienia kształtu), stary kod przekazywał transponowany widok, a nowy oddaje jedną kopię w układzie C. Wartości są te same.
- **im2col i col2im: bloki nie pomagają w konwolucji z paddingiem** (CPU poda, bez bloków / po 8 / po 16: im2col 128×32×34×34 34,0 / 40,4 / 37,2 ms, col2im 70,0 / 70,5 / 70,5 ms). W poolingu bez paddingu pomagają: im2col z oknem 2 na 128×32×32×32
  134,0 → 2,8 ms, bo zachodzi tam ten sam konflikt cache co w Z-171, i to jedno wywołanie zajmuje ok. 156 ms kroku M2. W obu przypadkach skraca im2col jedna transpozycja na całość zamiast jednej na przesunięcie jądra, zob. Z-173 i F4.10f.

**Równość ze starym kodem** (skrypt poza repo, 4000 losowych ciągów `transpose` i `reshape`, float16/32/64, ujemne kroki, osie długości 0): 12 000 wyników i gradientów identycznych co do bitu (CPU).

**Testy** (339 na CPU i tyle samo na GPU; przechodzą na starym kodzie): `test_reshape_and_transpose_of_samples`, `test_reshape_and_transpose_integers`, `test_reshape_gradient_layouts` (13 układów pamięci), `test_reshape_and_transpose_scalars` w `test_ops_b.py`
i `test_layouts_do_not_share_memory` w `test_ops_memory.py`.

**Kontrola czułości** (kopia poza repo, CPU; porażki dotychczasowych / nowych testów; bez uszkodzenia 0).

| Uszkodzenie | Porażki |
|---|---|
| ostatni niepełny blok pominięty | **0**/78 |
| blok zaczyna się o jeden za daleko | **0**/102 |
| blok o jeden za krótki | **0**/72 |
| kopia w kolejności pamięci, bez zmiany kolejności osi | **0**/99 |
| pomocnik gubi dtype | **0**/60 |
| wynik `reshape` / `transpose` jest widokiem | 4/50, 6/50 |
| pomocnik zwraca widok | 0/0, równoważne: `reshape` i tak kopiuje taki widok, zmienia się tylko czas |

- Nowe: Z-173 (przyjęta → F4.10f) i Z-174 (odrzucona). Nowych K nie ma. Pod `ebr0g4wk4on3kc` działa nadal (`RUNNING`), bez zadań w tle. Przebiegi agenta 03:59–04:12 UTC i krótkie odczyty wyników później. Agent go nie włączał ani nie zatrzymywał.
  Wyniki JSON: `/workspace/runs/F4.10d2-alternate/out` i `/workspace/runs/F4.10d2-gpu/out`. `F4.10d2-probe*` to próba wariantów na niezacommitowanym kodzie.

### F4.10d — im2col i col2im bez tablic indeksów (D-138)

Commity: testy (`d46341d`), test limitu pamięci (`ddcedef`), im2col (`5220d29`), col2im (`5ab9b6f`), transpozycje (`bc93f51`). Publiczne API, układ kolumn, polityka AMP i warstwy bez zmian.
1. **im2col.** Przy stałym przesunięciu jądra wszystkie okna czytają regularną siatkę pikseli, czyli jeden wycinek z krokiem (`_window_slice`). kL, kH·kW albo kD·kH·kW kopii wypełnia bufor wyniku.
2. **col2im.** Przy stałym przesunięciu różne okna piszą w różne piksele, więc jedno dodanie do wycinka nie ma kolizji, a nakładanie okien sumują kolejne przesunięcia. Bez `add.at`. float16 sumuje w `backend.DTYPE` i rzutuje raz (D-137 pkt 1).
   Dodawanie idzie przez widok (`region += …`), bo `total[...] += x` kopiowałoby jeszcze wycinek na samego siebie.
3. **Transpozycje.** `_cropped_slices` podaje wycinek siatki i wycinek wyjścia, które zostają po odcięciu brzegu, zamiast maski logicznej. `_im2col_transpose*` bez zmian: to samo przestawienie osi, nigdy nie używało indeksów.
- Wersje grupowane, `_im2col_batched`, `_col2im_batched` i `_halve_on_memory_error` bez zmian. `_scatter_add_flat` zostało zgodnie z promptem, ale **nic go już nie woła** (`slice`, `gather`, `pad` i `repeat` używają `_scatter_sum_dtype`), zob. Z-172.

**Zmiana istniejącego testu (zgoda właściciela, 2026-12-23).** `test_im2col_retries_under_cupy_memory_limit` zakładał, że partia 16 nie mieści się w 30 MiB. Stary kod mieścił ją dopiero przy 40 MiB, nowy przy 17 MiB, czyli w rozmiarze wyniku.
Opakowanie w teście trzyma teraz 1 MiB na próbkę podczas liczenia. Limit i asercje bez zmian. Test przechodzi na starym i nowym kodzie, a pada bez ponawiania i przy trzymaniu tablic nieudanej próby, jak oryginał.

**Równość ze starym kodem** (`2ad32ce`, własny skrypt, losowe okna 1D–3D, grupy 1, 2, 4, trzy typy, układ C i F, wyniki i gradienty): CPU 5600 tablic identycznych co do bitu. GTX 1060: z 2000 tablic różni się 71, tylko w col2im i transpozycji, najwyżej o 1e-6,
bo stary kod sumował operacjami atomowymi w nieustalonej kolejności. Trening małej sieci (Conv2D, grupy, dylatacja, transpozycja, pooling, Adam, 8 kroków) na CPU w float32 i float64: straty, gradienty i wagi identyczne co do bitu.

**Pomiar** (`F4.10d-before`, `2ad32ce (clean)`, 03:21:03–03:23:25 UTC; `F4.10d-after`, `bc93f51 (clean)`, 03:41:07–03:42:53 UTC; ten sam pod, RTX 4090, RunPod, i jego CPU; mediana, ms).

| | bez AMP przed | bez AMP po | AMP przed | AMP po |
|---|---|---|---|---|
| **Krok M2, RTX 4090** | 27,82 | **13,87** (−50%) | 29,52 | **15,66** (−47%) |
| Krok M1 / M3, RTX 4090 | 1,77 / 23,69 | 1,77 / 23,95 | 2,13 / 27,44 | 2,17 / 28,12 |
| Pula pamięci po M2, MiB | 1640 | 832 | 1640 | 832 |
| Kernele GPU na krok M2 (`nsys`): razem / im2col i col2im | 18,85 / 14,72 | 5,50 / **1,28** | 18,86 / 15,03 | 5,30 / 1,26 |
| Uruchomienia kerneli na krok M2: razem / im2col i col2im | 1735 / 585 | 1273 / 123 | 1886 / 609 | 1408 / 131 |
| Czas hosta w im2col i col2im (`--profile m2`) | 5,20 | 1,24 | 5,30 | 1,32 |
| **Krok M2, CPU poda** | 1102,7 | **655,6** (−41%) | — | — |
| Czas im2col i col2im w kroku M2, CPU poda | 716,7 | 247,1 | — | — |

| Conv2D, forward / backward | RTX 4090 przed | RTX 4090 po | RTX 4090 AMP przed | RTX 4090 AMP po | CPU poda przed | CPU poda po |
|---|---|---|---|---|---|---|
| 128×3→32, 32×32 | 0,649 / 1,202 | 0,470 / 0,243 | 0,666 / 1,212 | 0,491 / 0,270 | 7,41 / 176,3 | 8,60 / 126,3 |
| 128×32→48, 16×16 | 0,660 / 4,276 | 0,348 / 0,328 | 0,601 / 4,299 | 0,358 / 0,284 | 13,5 / 166,7 | 13,3 / 59,2 |
| 128×96→128, 4×4 | 0,469 / 0,571 | 0,278 / 0,241 | 0,497 / 0,565 | 0,311 / 0,265 | 2,92 / 27,4 | 2,56 / 7,34 |

- Zysk jest większy niż szacunek z promptu (18–20 ms). Backward Conv2D na GPU jest teraz krótszy od forwardu. Największa kategoria hosta w M2 to normalizacje (4,4 ms), czyli F4.10e.
- **M3 nie zwolnił.** M3 mierzony po M2 w tym samym procesie wychodził po zmianie o 2–2,5% wolniej (`F4.10d-alternate`, 3 rundy na przemian), choć nie woła im2col ani col2im. W osobnych procesach (`F4.10d-alternate-m3`, 4 rundy) mediany to
  23,65 → 23,52 i z AMP 27,64 → 27,48 ms. Najpewniej to skutek stanu puli pamięci po M2 (nie rozbite dalej). Dla F4.10e: M3 mierz w osobnym procesie.
- **Duże jądra na małych obrazach są na GPU wolniejsze.** Każde przesunięcie to osobne uruchomienie kernela, ok. 7 µs hosta, a stary kod miał ich stałą liczbę. RTX 4090, im2col / col2im, ms: obraz 1×3×32×32, jądro 3: 0,185 / 0,301 → 0,070 / 0,076,
  jądro 7: 0,183 / 0,305 → 0,342 / 0,362, jądro 11: 0,184 / 0,307 → 0,840 / 0,878; obraz 2×4×16³, jądro 5³: 0,288 / 0,686 → 0,826 / 0,842. Przy partii 32×16×32×32 i jądrze 11 im2col 0,630 → 0,754, ale col2im 13,5 → 0,78. Z-170.
- Backward 128×3→32 na CPU spada najmniej, bo 122 ze 133 ms to `reshape` gradientu po `transpose` w `core/tensor/ops.py`, poza zakresem zadania (Z-171). Sam `col2im` trwa tam 3,5 ms.

**Testy.** Dopisane: `test_window_edges` (48 przypadków na urządzenie), `test_cropped_windows` (14), `test_patch_arrays_keep_their_dtype` (72) w `tests/core/test_ops_c.py`, 6 przypadków `Conv1D`–`Conv3D` i 3 transpozycji wobec torch
oraz 6 testów AMP na GPU porównujących wyniki i gradienty z torch (dotąd AMP sprawdzało tylko skończoność). Wszystkie przechodzą na starym kodzie.

**Kontrola czułości** (kopie poza repo, testy CPU: `test_ops_c.py`, `test_conv.py`, `test_conv_transpose.py`, `test_scatter_add_precision.py` z zakresu; wcześniejsze / nowe testy; bez uszkodzenia 0 porażek).

| Uszkodzenie | Porażki 1D | 2D | 3D |
|---|---|---|---|
| koniec wycinka −1 / +krok / krok zawsze 1 (wspólny pomocnik) | razem 408/69, 378/54, 248/42 | | |
| bez dylatacji, im2col (osie kolejno) | 30/7 | H 30/7, W 2/10 | D 2/6, H 1/7, W 37/7 |
| bez dylatacji, col2im | 20/5 | H 25/5, W 7/8 | D 2/4, H 1/5, W 20/4 |
| bez dylatacji, transpozycja | 10/2 | H 11/2, W **0/2** | D **0/2**, H **0/2**, W 16/3 |
| pominięte przesunięcie, im2col / col2im / transpozycja | 63/24, 48/18, 35/5 | 95/27, 72/22, 39/3 | 44/17, 31/14, 24/3 |
| `=` zamiast `+=`, col2im / transpozycja | 43/5, 33/0 | 48/4, 26/1 | 8/4, 13/1 |
| zamienione ki i kj, im2col / col2im / transpozycja | — | 73/21, 48/14, 27/7 | 6/13, 6/10, 2/3 |
| suma w float16, col2im / transpozycja | 2/0, 2/0 | 2/0, 1/0 | 1/0, 1/0 |
| wynik col2im / transpozycji zostaje w typie mastera | **0/1**, **0/1** | **0/1**, **0/1** | **0/1**, **0/1** |
| obcięcie: pierwszy indeks w dół / ostatni +1 / ostatni −1 / siatka od 0 | razem 49/8, 99/10, 88/11, 55/10 | | |
| pusty wycinek po obcięciu nieobsłużony | **0/2** | | |
| transpozycja bez `padding` na jednej osi | 32/4 | 16/5 | 15/3 |
| im2col 2D: próbka przed pozycjami / zamienione kroki H i W | — | 67/9, 57/18 | — |
| test limitu pamięci (GTX 1060): brak ponawiania / tablice nieudanej próby żywe | — | pada, pada | — |

- Nowe: Z-170, Z-171, Z-172 (żadna nie jest pilna; przyjęte 2026-12-23: Z-171 i Z-172 → F4.10d2, Z-170 → F8 i F7). Nowych K nie ma. Pod `ebr0g4wk4on3kc` działa nadal (`RUNNING`), bez zadań w tle. Przebiegi agenta 03:21–03:48 UTC. Agent go nie włączał ani nie zatrzymywał.
  Wyniki JSON i `nsys`: `/workspace/runs/F4.10d-{before,after}/src/`. `F4.10d-probe` to próba na niezacommitowanym kodzie, nie do cytowania.

### Przegląd F4.10c2-C — zbędne kopie tablic w rdzeniu (Z-166)

**Autorem i recenzentem był Claude Code** (osobne sesje, model recenzenta: Claude Opus 5.6). Właściciel zgodził się na to odstępstwo od §5.4, bo Codex był niedostępny.
Zakres: `4f67420`–`c2b7bd4`. Wynik: w zmianach F4.10c2 nie znaleziono błędów. Kod biblioteki i istniejące testy bez zmian. Nowe K-649 jest starsze niż F4.10c2.
1. **Podział wywołań `Tensor(...)`** zrobiony na `70bd16d` przed otwarciem diffu zgadza się z użyciem `_from_result`. Własny skrypt (operacje z rejestru i 353 wywołania brzegowe na 14 kształtach: 0-d, puste, osie długości 1; układ C, F i z krokiem;
   `axis=()`, `clip(None, None)`, jądro 1, `repeat` i `tile` ×1) sprawdził `shares_memory` wyniku z wejściami, tablicami użytkownika, innymi wynikami i gradientami: CPU 94 878 przypadków, GTX 1060 32 700. Współdzielenia nie ma.
2. **Stary i nowy kod** (`70bd16d` wobec `5727544`) na tych samych przypadkach: bajty wyników i gradientów, dtype, pola, flagi układu, wyjątki i ostrzeżenia. CPU: bez różnic poza `einsum("ii->i")` na macierzy (0, 3), gdzie NumPy zwraca niezainicjowaną pamięć w obu wersjach.
   GPU: 9 różnic, wszystkie w operacjach z sumami atomowymi (`pad`, `avg_pool2d`, `col2im_transpose_gather`), oraz jeden błąd zapisu cache kerneli CuPy w starym kodzie, wywołany równoległymi procesami skryptu (powtórzony osobno: wynik i gradient zgodne).
3. **Trening M1–M3** własnym skryptem (CPU, 1 wątek BLAS, 8 / 6 / 6 kroków, mniejsze M2 i M3): strata, wyjścia, wszystkie gradienty i wagi po każdym kroku są bitowo takie same w `70bd16d`, `17c1322` i `5727544`, w float32 i float64.
4. **Zmiany w miejscu.** Oprócz przeglądu kodu uruchomiono cały zestaw CPU na kopii, w której wyniki operacji, wejścia `op` i wkłady gradientów są tylko do odczytu. Biblioteka nigdzie do nich nie pisze. Padł tylko test, który celowo zmienia klon,
   i test wersji kodu w `benchmark.py` (kopia bez gita). Zapisany gradient liścia jest zawsze nową tablicą (`xp.array` w `_backpropagate`).
5. **Remisy.** Gradient `max`, `min`, norm ±∞ i `log_softmax` wyprowadzony osobno i porównany z kodem (1806 przypadków, CPU i GTX 1060, float16/32/64, osie, `keepdims`, 2500 i 5000 remisów), a w float32 i float64 bez `log_softmax` także z torch. Zgodny, dtype bez zmian.
   Pkt 3 zmienił 53 przypadki, najwyżej o 1,1e-7 względnie.
6. **`a51faf1`** niczego nie luzuje: te same asercje na wejściu, które od początku ma właściwy kształt. Wszystkie testy F4.10c2 przechodzą na `70bd16d`.
7. **Pomiar.** Tabele zgadzają się z plikami na podzie (RTX 4090, `70bd16d (clean)` i `5727544 (clean)`, zysk po pkt 1 i 2 osobno). Pomiaru nie powtórzono. Uwaga: M3 na CPU poda 654,9 → 527,7 ms (−19%) pochodzi z pojedynczych przebiegów.
   Przebiegi na przemian (`F4.10c2-variants2`) dają 611–626 → 560–570 ms, czyli ok. −9%. Dla F4.10d i F4.10e na CPU przyjmij tę drugą liczbę.
8. **Dopisane testy** (`tests/core/test_ops_memory.py`, 69 przypadków CPU i 69 GPU): okna o jednym elemencie w 1D–3D z grupami, brak zbędnej kopii wejścia i wyniku, kopia tablicy indeksów w `gather`, `scatter`, `nll_loss` i `cross_entropy`,
   niezależność wyników `svd`, remisy norm ±∞ w float16, brak float64 w backwardzie remisów. Na `70bd16d` padają tylko te, które pilnują samej optymalizacji. **Testy okien są ochroną dla F4.10d**, bo szybsze jądro może zwrócić widok wejścia.

**Kontrola czułości** (kopie poza repo, liczby porażek w `test_ops_memory.py` na CPU). Wszystkie uszkodzenia z promptu F4.10c2 wykrywały już testy autora.

| Uszkodzenie | Testy F4.10c2 / nowe |
|---|---|
| z promptu: `reshape` / `transpose` / `slice` / `op` jedno- i dwuargumentowe bez kopii | 4/0, 6/0, 6/0, 8/0, 4/0 |
| z promptu: konstruktor / `clone` bez kopii / brak rejestracji w `checkpoint` / zgubiony dtype / remisy bez osi | 92/13, 40/0, 12/0, 2/0, 44/8 |
| `_index_tensor` bez kopii (**nowy test**) | 0/4 |
| `svd` bez kopii (**nowy test**) | 0/3 |
| kopia każdego wyniku / kopia wejścia `op` jedno- / dwuargumentowego wraca (**nowy test**) | 0/2, 0/2, 0/2 |
| liczba remisów w int64 / w float16 w normie (**nowy test**) | 0/4, 0/7 |
| widok przy jądrze 1: `im2col` 2D–3D / `col2im` / `col2im_transpose_gather` (**nowy test**) | 0/8, 0/12, 0/12 |
| `im2col_transpose_flat` przez `_from_result` | 2/6 |
| kwadrat w miejscu / `scatter` bez kopii bazy / remisy `max` w float16 | 2/0, 2/0, 4/0 |
| `concatenate` jednego tensora / `max` po osi długości 1 zwraca widok | 2/0, 2/0 |
| wspólna lista hooków / skalar NumPy zamiast tablicy | 130/69, 22/0 |
| brak zaległego ziarna CuPy | tylko GPU: 4/0 |
| gradient liścia bez kopii / akumulacja `+=` | wykrywa `tests/core/tensor`: 1, 2 |
| `utils.im2col_transpose` zwraca widok także z grupami | 0/0, nie łamie kontraktu: operacja i tak kopiuje w konstruktorze |

- Nowe: K-649 i Z-169 (nie są pilne; Z-169 przyjęta, F4.10e pkt 3). Testy: patrz §1. Pod `ebr0g4wk4on3kc` działa nadal (`RUNNING`), bez zadań w tle. Agent go nie włączał ani nie zatrzymywał.

### F4.10c2 — zbędne kopie tablic w rdzeniu (Z-166, D-138)

Commity: testy (`4f67420`), pkt 1 (`986bce9`), test ziarna CuPy (`b6ceb15`), pkt 2 (`17c1322`), pkt 3 (`5727544`), poprawka testów (`a51faf1`). Publiczne API, polityka AMP, warstwy i optymalizatory bez zmian.
1. **Wejścia.** `_unary_op`, `elementwise_op`, `where`, `matmul` i `dot` rzutują przez `astype(dtype, copy=False)`. Callbacki w repo tylko czytają wejścia, a docstring `op` mówi, że nie wolno ich zmieniać.
2. **Wyniki.** Prywatny `Tensor._from_result` opakowuje nową tablicę bez kopii. Pola i rejestrację w `_checkpoint_scope` ustawia `_init_fields`, wspólne z konstruktorem. Zaległe ziarno CuPy jest stosowane jak w konstruktorze.
   `clone`, `astype` i `to` kopiują tylko wtedy, gdy konwersja zwróciła tablicę tego samego tensora.
   - **Kopię zachowują** operacje, które mogą zwrócić widok: `reshape`, `flatten`, `transpose`, `squeeze`, `expand_dims`, `slice`, `split`, `flip`, `expand`. Spoza listy w prompcie także `einsum` (np. `ii->i`) i `im2col_transpose_flat` (widok przy partii 1).
     Tak samo `svd` (backward każdego wyniku czyta też pozostałe), publiczne `unary_op` i `elementwise_op` (callback może zwrócić wejście), konstruktor i `detach()`.
   - **Zmiany w miejscu.** Żadna zmiana w `lunarlearn/` nie dotyczy wyniku operacji: obejmują liście, bufory, gradienty i świeże tablice. Zasada jest w docstringu `Tensor` i w §5.
3. **float64.** `_count_ties` zwraca liczbę remisów w typie gradientu. float16 dzieli w `backend.DTYPE` i jest rzutowany raz na końcu. Ten sam wzorzec był w normie nieskończonej. float64 zostaje tylko w `renorm` i `multinomial`, celowo.

**Równość bitowa** (kod przed `70bd16d`, 19 760 przypadków rejestru operacji: CPU, GTX 1060 bez AMP i z AMP, cztery typy, układ C i F). Po każdym z trzech punktów na CPU 0 różnic, także w treningach M1–M3 w float32 i float64.
Na GPU różni się 9–15 przypadków z sumami atomowymi (`pad`, `im2col`, `col2im`, `upsample`, `avg_pool2d`, `col2im_transpose_gather`) oraz treningi M2 i M3 w float32 bez AMP. Dwa przebiegi starego kodu różnią się w tych samych miejscach.
M1 w float32 na CPU zależy od liczby wątków BLAS, więc porównanie wymaga tego samego ustawienia.

**Pomiar** (`F4.10c2-variants2`, `5727544 (clean)`, RTX 4090, RunPod, 02:31:02–02:41:18 UTC; kopie kodu na przemian, mediana z 3 rund, ms bez AMP / z AMP).

| Wariant | M1 | M2 | M3 | m3l | pula M3 / m3l, MiB |
|---|---|---|---|---|---|
| przed (`70bd16d`) | 1,87 / 2,27 | 29,59 / 31,47 | 27,87 / 32,02 | 125,03 / 92,19 | 1665 / 11288 |
| po pkt 1 | 1,86 / 2,24 | 29,01 / 30,80 | 26,10 / 30,41 | 108,31 / 80,62 | 1665 / 11288 |
| po pkt 2 | 1,78 / 2,13 | 27,97 / 29,64 | 23,75 / 27,74 | 93,80 / 67,89 | 1658 / 11269 |
| **po pkt 3 (punkt odniesienia F4.10d i F4.10e)** | 1,76 / 2,14 | 27,83 / 29,59 | 23,76 / 27,55 | **93,75 / 67,93** | 1658 / 11269 |
| niewdrożony, odrzucony: także widoki bez kopii (Z-168) | 1,72 / 2,08 | 27,48 / 29,13 | 23,00 / 26,84 | 90,98 / 64,79 | 1531 / 9696 |

| Zysk | M1 | M2 | M3 | m3l |
|---|---|---|---|---|
| pkt 1 | −0,4% / −1,5% | −2,0% / −2,1% | −6,3% / −5,0% | −13,4% / −12,5% |
| pkt 2 wobec pkt 1 | −4,5% / −5,1% | −3,6% / −3,8% | −9,0% / −8,8% | −13,4% / −15,8% |
| pkt 3 wobec pkt 2 | w granicach szumu (do 0,7%) | jak obok | jak obok | jak obok |
| razem | −5,6% / −5,9% | −5,9% / −6,0% | −14,8% / −13,9% | −25,0% / −26,3% |

- Osobne przebiegi `F4.10c2-before` (`70bd16d (clean)`, 02:03:59–02:05:42 UTC) i `F4.10c2-after` (`5727544 (clean)`, 02:28:38–02:30:17 UTC): M3 28,36 / 32,67 → 24,06 / 27,95 ms, m3l 125,04 / 92,01 → 93,53 / 67,90 ms.
  AMP przyspiesza teraz m3l 1,38 raza. Kopie bez zmiany typu na krok z AMP: M3 847 → 135, M2 363 → 78. Około połowy pozostałych (M3 71, M2 40) to operacje zwracające widok (Z-168). Rzutowania: M3 149 → 148, M2 79 → 75 (znikły te z float64).
- Profil M3 z AMP (ms): normalizacje 6,11 → 4,75, uwaga 5,91 → 4,84, `matmul` 3,73 → 2,93, rzutowania 2,47 → 1,96, optymalizator 4,64 → 4,72.
- **CPU poda** (te same przebiegi): M2 1147,5 → 1069,3 ms, M3 654,9 → 527,7 ms. M1 zależy od przebiegu. Pomiar po 10 kroków pokazał 2,0 → 2,5 ms, więc powtórzono go po 12 × 300 kroków na przemian
  (`F4.10c2-cpu-m1`, 02:41:40–02:44:18 UTC): 2,431 → 2,433 ms. Lokalnie tak samo 5,93 → 5,66 ms. Żaden model nie zwolnił o ponad 3%.

**Znalezione po drodze.** Pierwsza wersja pkt 2 pomijała zaległe ziarno: po `set_seed` na CPU operacja na tensorze GPU nie ustawiała ziarna CuPy, więc późniejszy `cupy.random` od niego nie zależał. Testy tego nie wykrywały. Test dodano przed wdrożeniem pkt 2.

**Kontrola czułości** (kopie poza repo, `tests/core/test_ops_memory.py`; CPU 592 i GTX 1060 598 passed bez uszkodzenia; „–” = nie uruchamiano).

| Uszkodzenie | Porażki CPU / GPU | Wykrywa |
|---|---|---|
| `reshape` / `transpose` / `slice` bez kopii | 4/4, 6/6, 6/6 | współdzielenie z wejściem |
| `flatten`, `squeeze`, `expand_dims`, `flip`, `expand`, `split` / `einsum` bez kopii | po 2–4/– (`flatten` 4/4), 6/6 | jak wyżej |
| `im2col_transpose_flat` bez kopii | 2/2 | przypadek z partią 1 (**po poprawce testu**) |
| `op` zwracające wejście bez kopii: `unary_op` / `elementwise_op` | 8/8, 4/– | callbacki |
| konstruktor bez kopii / `clone` i `astype` bez kopii / `detach` bez kopii | 92/92, 8/8, 10/– | kopie i konstruktor |
| pomocnik bez rejestracji w `_checkpoint_scope` | 10/11 | `checkpoint` wobec torch |
| pomocnik gubi `dtype`: tablica / skalar NumPy | 2/3, 1/– | dtype wyniku |
| pomocnik z `requires_grad=True` / bez zaległego ziarna | 2/–, 0/4 | pola tensora, ziarno (tylko GPU) |
| liczba remisów bez osi / remisy float16 liczone w float16 | 44/44, 4/4 | remisy wobec torch i wzoru |
| gradient `max` niepodzielony przez liczbę remisów | 28/– | jak wyżej |
| `svd` bez kopii | 0/– | niewykryte, patrz niżej |

- Test tożsamości dla `im2col_transpose_flat`, `im2col`, `upsample`, `flatten` i `min` zmieniał kształt wewnątrz badanej funkcji, a to robi kopię. Dlatego nie widział widoku wejścia. Poprawiony w `a51faf1`, przechodzi też na kodzie sprzed zadania.
- `svd` bez kopii nie łamie żadnej obietnicy API: wyniki nie współdzielą pamięci, a zmiana wyniku przed `backward` jest i tak zabroniona. Kopia zostaje z ostrożności.
- Pod `ebr0g4wk4on3kc` działa nadal (`RUNNING`), bez zadań w tle. Agent go nie włączał ani nie zatrzymywał. Wyniki JSON: `/workspace/runs/F4.10c2-{before,after}/src/{models,m3l,profile_m3,casts,cpu}.json`.

### Przegląd F4.10c-C — odczyty hosta raz na krok i rzutowania AMP (K-646)

**Autorem i recenzentem był Claude Code** (osobne sesje, model recenzenta: Claude Opus 5.6). Właściciel zgodził się na to odstępstwo od §5.4, bo Codex był niedostępny.
Zakres: `f966231`–`01d11de`. Wynik: zmiany F4.10c nie zawierają błędów. Kod biblioteki i istniejące testy bez zmian.
1. **Kod przed (`aa1504f`) i po (`9382c63`)** na tych samych danych i seedach, porównanie bajtów, CPU i GTX 1060, 4056 przypadków:
   - `GradientProcessor` (3000): trzy polityki, NaN i ±Inf w pierwszym, środkowym i ostatnim parametrze, akumulacja 1 i 3, 8 zestawów opcji, parametr współdzielony, zamrożony z NaN i bez gradientu,
     nieskończona norma przy skończonych gradientach, parametry na CPU i GPU. Skalery (480). Treningi `Trainer` MLP, CNN i GPT (576): także z AMP, zamrożonymi wagami i NaN/Inf wstawionym do sumy gradientów.
   - 4024 przypadki są identyczne: wagi, skala, pominięte kroki, statystyki i komunikaty. W 3 różni się tylko zapis bitowy NaN (`fmin` i mnożenie przez 1 dają `0x7fffffff` zamiast `0x7fc00000`), więc zdanie
     „bitowo takie same” w F4.10c nie obejmuje bitów NaN. 29 to GPT na GPU bez AMP: wagi różnią się o najwyżej 1,5e-6, a stary kod porównany ze sobą różni się w 27 przypadkach o 8e-7
     (niedeterministyczna kolejność sum atomowych). Skala, kroki i pominięcia są tam identyczne.
2. **Rzutowania.** Dtype i kształty wejść oraz wyjść 2499 wywołań `dispatch_amp` (MLP, CNN, GPT z AMP, GTX 1060) i liczba rzutowań zmieniających typ są takie same przed i po.
   Ubyło tylko kopii bez zmiany typu (`copy=False` w normie).
3. **Licznik odczytów** pada osobno dla pętli w kontroli `GradientProcessor`, w normach, w `clip_norm_per_layer` i w skalerze. Skaler sprawdzał dotąd tylko test GPU, teraz także test na CPU.
4. **Pomiar.** Tabele F4.10c zgadzają się z plikami `nsys` i JSON na podzie (RTX 4090, `aa1504f (clean)` i `2d9c310 (clean)`, 20 kroków): M3 104 → 6 i 154 → 7 kopii GPU→host, M2 43 → 5 i 63 → 6.
   Docstringi zgadzają się z pomiarem: małe M1–M3 z AMP wolniejsze o 7–20%, m3l szybszy 1,36×, GTX 1060 wolniejszy (F4.10). Pomiaru nie powtórzono. Wielokrotności 8 nie były mierzone osobno.
5. **Dopisane testy** (`test_gradient_processor.py`, `test_loss_scaler.py`): suma norm w float64, nieskończona norma przy skończonych gradientach, norma łączna NaN przy `warn`,
   jeden odczyt samego skalera, kolejność `_read_scalars`.

**Kontrola czułości** (kopie poza repo, CPU i GTX 1060). Z 25 uszkodzeń testy F4.10c nie wykrywały 4 (oznaczone „nowy test”). Teraz wykryte są wszystkie.

| Uszkodzenie | Porażki CPU / GPU |
|---|---|
| z promptu: kontrola pomija ostatni gradient / norma bez `backend.DTYPE` / skaler sprawdza po `unscale` | 39/20, 2/2, 15/15 |
| z promptu: pętla odczytów w kontroli / w normach / w `clip_norm_per_layer` / w skalerze (z nowym testem) | 3/6, 3/6, 0/2, 2/3 |
| pętla odczytów w `_all_finite` | 3/6 |
| kontrola wykrywa tylko NaN / przepełniona suma kwadratów udaje Inf | 51/37, 5/5 |
| nieskończona norma łączna odrzuca krok (z nowym testem) | 5/1 |
| suma łączna w float32 (**nowy test**) | 1/1 |
| NaN w normie łącznej skaluje wszystkie gradienty (**nowy test**) | 1/0 |
| nieskończona norma nie obcina (**nowy test**) | 1/1 |
| `_read_scalars` zmienia kolejność (**nowy test**) | 1/1 |
| skaler / `GradientProcessor` obejmuje zamrożone | 0/2, 8/0 |
| wspólna tablica dzielona dwa razy / późniejszy model kasuje `_found_inf` / `unscale` mimo Inf | 1/0, 1/0, 14/14 |
| statystyka z norm sprzed obcięcia / brak ochrony pustej listy | 8/0, 1/0 |
| `zero` naprawia tylko pierwszy / `skip` zapisuje średnie / brak kontroli przy akumulacji | 9/9, 1/0, 4/1 |

- Test M1–M3 wobec torch wykrywa błąd `unscale` 1%, a nie wykrywa 0,2% (tolerancja jednego kroku float16 to 2e-3). Dokładne dzielenie sprawdzają testy skalera, więc to nie jest luka.
- Nowe: K-647 (jest też w kodzie sprzed F4.10c) i Z-167. Pod `ebr0g4wk4on3kc` działa nadal (`RUNNING`), bez zadań w tle. Agent go nie włączał ani nie zatrzymywał.

### F4.10c — odczyty hosta raz na krok, pomiar rzutowań AMP, `m3l` (K-646, D-138)

Commity: testy (`f966231`), K-646 (`c61939b`), `benchmark.py --casts` (`28bd0db`), docstringi AMP i model `m3l` (`2d9c310`), poprawka opisu ID w benchmarku (`38ae961`, Z-164).
1. **K-646.** `_all_finite` i `_read_scalars` w `amp/loss_scaler.py` składają wyniki 0-d w jedną tablicę na urządzenie i czytają ją raz. Korzystają z nich `check_if_safe`,
   `_detect_invalid`, statystyki norm i `clip_norm`. `clip_norm_per_layer` liczy współczynnik na GPU (`fmin`) i nic nie czyta. Kontrola skalera i kontrola `GradientProcessor` zostają osobne,
   bo pierwsza działa przed `unscale`, a druga po nim. Wyniki są bitowo takie same jak w starym kodzie (480 przypadków: CPU i GPU, float32 i float64, 8 zestawów opcji, NaN i Inf).
   Statystyka normy to nadal średnia norm parametrów, a nie norma łączna. Tak mówi jej opis, więc nie ma nowego K.
2. **Rzutowania AMP: bez zmian w bibliotece.** Pomiar nie wskazał rzutowania, którego usunięcie coś daje (niżej).
3. **Opis i benchmark.** `autocast`, `scale_loss` i `train_amp` mówią, kiedy AMP się opłaca. `m3l` (GPT d512, 8 głowic, 4 warstwy, kontekst 256, batch 64) uruchamia się tylko na żądanie: `--models m3l`.

**Pomiar** (`F4.10c-before`, `aa1504f (clean)`, od 00:53:12 UTC; `F4.10c-after`, `2d9c310 (clean)`, od 01:12:24 UTC; ten sam pod, RTX 4090, RunPod; mediana kroku, ms).

| Krok | bez AMP przed → po | z AMP przed → po | AMP wobec braku AMP po zmianie |
|---|---|---|---|
| M1 | 1,903 → 1,911 | 2,307 → 2,299 | +20% |
| M2 | 30,31 → 29,68 (−2,1%) | 32,50 → 31,65 (−2,6%) | +7% |
| M3 | 29,34 → 28,22 (−3,8%) | 33,86 → 32,43 (−4,2%) | +15% |
| m3l | — → 125,13 | — → **91,95** | **−27%** (1,36× szybciej) |

| Na krok (`nsys`, 20 kroków), bez AMP / z AMP | przed | po |
|---|---|---|
| Kopie GPU→host, M3 | 104 / 154 | **6 / 7** |
| Kopie GPU→host, M2 | 43 / 63 | **5 / 6** |
| Kernele M3 | 3308 / 3665 (11,96 / 11,52 ms) | 3210 / 3568 (11,85 / 11,41 ms) |
| Kernele M2 | 2033 / 2208 (20,03 / 20,25 ms) | 1995 / 2171 (20,01 / 20,20 ms) |

Doszły 2–3 małe kopie host→GPU na krok. Zysk jest mniejszy niż spadek liczby kopii, bo host i tak czeka raz na koniec backwardu. W profilu `check_if_safe` spada z 1,72 do 1,32 ms (M3)
i z 10,9 do 10,3 ms (M2); reszta to właśnie to czekanie.

**Rzutowania w kroku z AMP** (`--casts`, `F4.10c-after`):

| | zmiana typu float | w tym powtórzone | kopie bez zmiany typu |
|---|---|---|---|
| M2 | 79 | 0 | 363 |
| M3, m3l | 149 | 14 | **847** |

- Każda waga jest rzutowana raz na forward. Wyjątek to wspólna tablica `Embedding` i `Dense` w GPT (dwa razy). `to_compute` zostaje bez zmian, bo bufor nie widziałby zmiany wag w miejscu.
- Powtórzone 14 to 6 wejść Q/K/V, 7 `add` na połączeniach resztkowych i ta tablica. Nie ma rzutowań tam i z powrotem bez operacji pomiędzy, poza backwardem `Embedding`, którego wymaga D-137.
- Najwięcej jest kopii bez zmiany typu. Robią je `astype(dtype)` w `ops.py` i `Tensor.__init__`, także bez AMP. To dotyczy całego rdzenia, więc trafiło do Z-166.

**Warianty** (kopie kodu na podzie, na przemian; M2 i M3 `F4.10c-variants`, 2 rundy, od 01:07:25 UTC; m3l `F4.10c-variants-m3l`, 3 rundy, od 01:18:08 UTC). Mediana ms bez AMP / z AMP, średnia z rund:

| Wariant | M2 | M3 | m3l |
|---|---|---|---|
| A: kod po K-646 | 29,59 / 31,48 | 27,96 / 32,15 | 125,36 / 92,34 |
| B: wspólny wynik powtórzonych rzutowań | 29,75 / 31,81 | 28,27 / 32,47 | 125,34 / 91,70 |
| C: `astype(..., copy=False)` w `ops.py` | 29,03 / 30,98 | 26,21 / 30,24 | 108,42 / 80,75 |
| D: C i `Tensor.__init__` bez kopii | 27,75 / 29,39 | 23,15 / 26,99 | **90,95 / 64,74** |

- **B** nie daje zysku w M2 i M3, a w m3l z AMP poniżej 1%. Wymaga dodatkowego stanu na tensorach, więc nie został wdrożony.
- **C i D** są poza zakresem zadania. D pokazuje górną granicę zysku. Nie sprawdzano, czy tensory współdzielące pamięć dają poprawne wyniki. Pula w m3l spada z 11288 do 9704 MiB.
- **Polityka:** `max` i `min` w `FP16_SAFE` nie przyspieszają M2 z AMP (31,52 / 31,62 / 31,65 → 31,70 / 31,50 / 31,35 ms), więc nie ma propozycji zmiany.

**Testy AMP wobec torch** (`tests/amp/test_amp_training.py`): małe M1–M3 wobec `torch.autocast` i `GradScaler`, dtype wyników i gradientów operacji oraz warstw. Test M3 używa GELU, a każdy krok wyroczni
startuje z wag LunarLearn. W wersji z ReLU wejście bliskie zera zmieniało znak po zaokrągleniu do float16 (−0,0012 i +0,0010), a strata różniła się o 0,3%. W float32 zgodność wynosiła 1e-7, więc to nie błąd biblioteki.

**Kontrola czułości** (kopie poza repo, CPU i GTX 1060; bez uszkodzenia 400 passed):

| Uszkodzenie | Porażki |
|---|---|
| kontrola skończoności pomija ostatni / pierwszy gradient | 59 / 61 |
| skończoność sumy zamiast każdego gradientu | 2 |
| odczyt hosta z powrotem w pętli: skończoność / normy / obcinanie na parametr | 9 / 9 / 3 |
| norma bez rzutowania na `backend.DTYPE` | 4 |
| kontrola skalera po `unscale` | 30 |
| pominięte wartości z CPU / norma łączna zamiast średniej | 122 / 39 |
| `minimum` zamiast `fmin` / obcinanie może powiększyć gradient | 1 / 5 |
| wagi w float32 pod AMP / rzutowanie bez gradientu / jeden węzeł rzutowania na wszystkie użycia | 10 / 72 / 3 |
| softmax w float16 / ReLU w float32 / `multiply` w float32 | 3 / 3 / 5 |

- Nowe: Z-166 (przyjęta, F4.10c2). Z-164 zrealizowana. Pod `ebr0g4wk4on3kc` działał od początku, agent go nie włączał ani nie zatrzymywał (D-090). Na koniec bez działających zadań.
  Wyniki JSON: `/workspace/runs/F4.10c-{before,after}/src/{models,profile_m2,profile_m3}.json`, w `after` także `m3l.json` i `casts.json`.

### F4.10b — wątki BLAS, sześcian w `power`, bufor rotary i maski (D-138)

Pięć commitów: testy ochronne, trzy zmiany (po jednej na punkt) i uzupełnienie testu AMP po kontroli czułości.
1. **Wątki BLAS (Z-163).** `blas_threads()` w `scripts/remote_gpu.py` dokleja do preludium odczyt limitu cgroup (v2 i v1) i ustawia trzy zmienne na limit zaokrąglony w dół, co najmniej 1.
   Na podzie (v1, 1360000/100000) daje to 13. Ustawionych zmiennych nie nadpisuje. Opis w `docs/REMOTE_GPU.md` §6.
2. **`x ** 2` i `x ** 3`.** `_power_impl` liczy forward mnożeniem, gdy wykładnik jest skalarem bez śledzenia **na CPU**. Na GPU zostaje `power`: to jeden tani kernel, a wykładnik jest tam
   już tensorem 0-d (`Tensor.__pow__`), więc jego odczyt synchronizowałby hosta przy każdym wywołaniu. AMP działa tylko na GPU, więc jego dtype obliczeń się nie zmienia.
3. **Bufor.** `_rotary_angles` (16 wpisów) i `_causal_mask` (4 wpisy) to `functools.lru_cache` z kluczem: moduł tablic, numer urządzenia CUDA (`backend._device_id`), pozycja startowa, długość, wymiar, dtype.
   Tablice są wspólne, więc w NumPy tylko do odczytu (także wynik `make_causal_mask`; przed zmianą trzeba go skopiować). CuPy nie ma takiej flagi. Żaden wywołujący do nich nie pisze
   (`merge_masks`, `Transformer`, kernele attention), co sprawdzają pełne przebiegi modelu na CPU i GPU.

**Pomiar** (`F4.10b-before`, `f1f9775 (clean)`, od 00:35:50 UTC; `F4.10b-after`, `eefb973 (clean)`, od 00:42:37 UTC; ten sam pod, RTX 4090, RunPod; mediana, ms).

| Krok | GPU bez AMP przed → po | GPU z AMP przed → po | CPU poda przed (32 wątki) → po (13 wątków) | `F4.10-cpu12` |
|---|---|---|---|---|
| M1 | 1,913 → 1,909 | 2,291 → 2,309 | 3,198 → 2,694 | 2,45 |
| M2 | 30,18 → 30,40 | 32,24 → 32,43 | 1718 → **1157** | 1180 |
| M3 | 29,78 → 29,11 (−2,3%) | 34,35 → 33,92 (−1,3%) | 4951 → **631** | 665 |

| GELU 64×128×512, forward / backward | przed | po |
|---|---|---|
| CPU poda | 198,0 / 26,3 | **26,6** / 25,9 |
| CPU lokalny (i5 Haswell, 4 wątki; dwa przebiegi na przemian) | 270, 258 / 191, 188 | **194, 184** / 193, 193 |
| RTX 4090 bez AMP | 0,549 / 0,513 | 0,546 / 0,512 |
| RTX 4090 z AMP | 0,663 / 0,468 | 0,661 / 0,467 |

Sam sześcian na lokalnym CPU (float32, 4M elementów): 104 → 19 ms. Reszta forwardu GELU to `tanh` i mnożenia. Zmiany M1 i M2 na GPU poniżej 1% to szum, bo ich kod się nie zmienił.

| Attention w kroku M3 (RTX 4090) | przed | po |
|---|---|---|
| Czas hosta (`--profile m3`), bez AMP / z AMP | 6,56 / 6,64 ms | 6,02 / 6,02 ms |
| Kernele bez AMP (`nsys`, 20 kroków) | 612 kerneli, 3,00 ms | 532 kernele, 2,88 ms |
| Wszystkie kernele kroku | 3391, 12,08 ms | 3308, 11,96 ms |

Zysk z bufora jest mały: 83 kernele i ok. 0,6 ms hosta na krok. W attention zostaje 340 kopii `cupy_copy__float32_float32` na krok (reshape po transpozycji, wycinki, `stack`), które bufor nie rusza.

**Kontrola czułości** (kopie repo poza repo, testy CPU i GTX 1060 z zakresu; bez uszkodzenia 53, 486 i 13 passed):

| Uszkodzenie | Porażki |
|---|---|
| limit cgroup zaokrąglony w górę / nadpisane zmienne / bez minimum 1 | 5 / 2 / 1 (`test_blas_threads_follow_cgroup_limit`) |
| wykładnik 3 jako `a * a` | 20 (m.in. `test_power_constant_exponent_matches_torch` 8) |
| skrót także dla 2,5 / dla wykładnika o kształcie (1, 1, 1) | 7 / 8 |
| GELU przez `x * x * x` (float16 pod AMP) | **0**, po poprawce testu 2 (`test_gelu_saturates_without_overflow`) |
| klucz rotary bez `start_pos` / długości / wymiaru / dtype | 3 / 20 / 12 / 2 |
| klucz rotary bez modułu i urządzenia / bez numeru urządzenia | 1 / 1 (`test_cached_arrays_are_shared_bounded_and_read_only`) |
| klucz maski bez dtype / bez modułu i urządzenia / bez numeru urządzenia | 2 / 2 / 1 |
| bufor bez ograniczenia / maska do zapisu | 1 / 1 |

Pierwsza wersja testu GELU pod AMP (|x| ≤ 100) nie wykrywała sześcianu w float16: `tanh(inf)` = 1 ukrywa przepełnienie. NaN w backwardzie (0 · inf) powstaje dopiero od |x| = 256, gdy przepełnia się x².
Test ma teraz także ±300 (`03c4772`).

- Nowe: Z-165. Pod `ebr0g4wk4on3kc` działał od początku, agent go nie włączał ani nie zatrzymywał (D-090). Przebiegi 00:35:50–00:48:17 UTC, na koniec bez działających zadań.
  Wyniki JSON: `/workspace/runs/F4.10b-{before,after}/src/{models,ops,profile,cpu,cpu_ops}.json`.

### F4.10a — sumy z rozproszeniem w typie mastera (K-645)

D-137 pkt 1 wdrożone. `_scatter_sum_dtype` w `core/tensor/utils.py` wybiera dtype sumowania: `backend.DTYPE` dla bufora `backend.C_DTYPE` (float16), w innych przypadkach dtype bufora.
Używają go backward `slice` z tablicą indeksów, `gather`, `pad` i `repeat`, `_scatter_add_flat` (col2im 1D–3D i transpozycje) oraz backward `_linear_resize`. Wynik wraca do float16 raz.
`pad` rzutuje dopiero po zsumowaniu wszystkich osi. Backward bilinearnego `upsample` składa się z dwóch wywołań `_linear_resize`, więc zaokrągla raz na oś.

**Pomiar** (`F4.10a-before`, `eb25eda (clean)`, od 00:20:50 UTC; `F4.10a-after`, `03cea6b + uncommitted changes`, od 00:23:32 UTC; ten sam pod, RTX 4090, RunPod, mediana, ms).
Biblioteka w `after` jest taka jak w commicie naprawy. Po tym pomiarze zmienił się tylko test AMP.

| | bez AMP przed | bez AMP po | AMP przed | AMP po |
|---|---|---|---|---|
| Embedding backward, ID tekst | 0,052 | 0,052 | **10,87** | **0,073** |
| Embedding backward, ID jednostajne | 0,050 | 0,052 | 0,294 | 0,073 |
| Conv2D 128×3→32, 32×32, backward | 1,21 | 1,20 | 1,32 | 1,21 |
| Conv2D 128×32→48, 16×16, backward | 4,28 | 4,28 | 4,51 | 4,30 |
| Conv2D 128×96→128, 4×4, backward | 0,574 | 0,569 | 0,668 | 0,567 |
| Krok M2 | 30,54 | 30,23 | 33,14 (+9%) | 32,38 (+7%) |
| Krok M3 | 30,08 | 29,90 | **47,64** (+58%) | **34,42** (+15%) |

M3 z AMP jest nadal o 15% wolniejszy niż bez AMP. Zostaje narzut hosta z F4.10 pkt 2–3 (rzutowania i kontrola gradientów), czyli F4.10c. GTX 1060 nie był mierzony, bo pod działał.

**Testy.** `tests/core/tensor/test_scatter_add_precision.py` (100 przypadków CPU, 99 GPU) i `test_embedding_gradient_sums_repeated_ids_in_master_precision` w `tests/amp/test_amp.py` (2, GPU).
Wyrocznia: suma w float64 z torch (`index_add_`, `conv_transpose`, `interpolate`) zaokrąglona raz do float16. Składniki są w każdym przypadku równe, więc wynik nie zależy od kolejności
operacji atomowych. Test bilinearny jest wyjątkiem i ma tolerancję 2⁻¹¹. Przed naprawą 49 przypadków miało xfail K-645 (24 CPU, 25 GPU).
**Poprawka testu (`865e4df`).** Pierwsza wersja testu AMP z `03cea6b` liczyła stratę wewnątrz `autocast`. `multiply` w float16 dostawał skalę 65536 jako `inf`, więc test padał z innej przyczyny niż K-645,
a xfail to ukrył. Wyszło to po naprawie. Strata jest teraz liczona w float32 poza `autocast`, asercje bez zmian. Na starym kodzie wiersz 1 ma 16384 zamiast 28672.

**Kontrola czułości** (kopie pakietu poza repo, testy CPU nowego pliku; bez uszkodzenia 100 passed):

| Uszkodzenie | Porażki |
|---|---|
| suma w float16 tylko w `slice` / `gather` / `repeat` / `pad` | 4 / 2 / 2 / 5 |
| suma w float16 w `_scatter_add_flat` / `_linear_resize` | 9 / 2 |
| suma w float16 tylko w `_col2im{1,2,3}d_vectorized` | 2 / 2 / 1 |
| suma w float16 tylko w `_col2im_transpose{1,2,3}d_vectorized` | 2 / 1 / 1 |
| rzutowanie po każdym składniku w `_scatter_add_flat` | 9 |
| `pad` rzutuje po każdej osi | 1 (`test_half_pad_rounds_once_after_all_axes`) |
| każdy bufor sumowany w `backend.DTYPE` / w float64 | 31 / 24 (`test_full_precision_*`) |
| `_linear_resize` bez rzutowania z powrotem | 2 |
| `slice`, `gather`, `repeat`, `pad` bez rzutowania z powrotem | 0, zmiana równoważna: `Tensor._parent_grads` rzutuje każdy wkład na dtype tensora (`core/tensor/tensor.py:783`) |

- Nowe: Z-164. Pod `ebr0g4wk4on3kc` działał od początku, agent go nie włączał ani nie zatrzymywał (D-090). Przebiegi 00:20:50–00:31:19 UTC, `F4.10a-pytest-gpu` zatrzymany po ok. minucie (stara wersja testu AMP).
  Wyniki JSON: `/workspace/runs/F4.10a-before/src/{ops,models}.json` i `/workspace/runs/F4.10a-after/src/{ops,models}.json`.

### F4.10 — pomiar AMP (Z-095) i benchmark CPU vs GPU

Kod biblioteki bez zmian. Nowe są `scripts/benchmark.py` i `tests/scripts/test_benchmark.py`. Pomiary na `22298b1 + uncommitted changes` (tylko te dwa pliki, nieśledzone).
Pod `ebr0g4wk4on3kc` (RTX 4090, EU-RO-1, wolumen `77rwos9kxi`, utworzony przez właściciela o 22:36:13 UTC 2026-12-22). Przebiegi na podzie 22:57:59–23:24:36 UTC (`F4.10-gpu`,
`F4.10-m3long`, `F4.10-gpu2`, `F4.10-cpu`, `F4.10-cpu12`, `F4.10-pytest-gpu` oraz krótkie sondy przez `run`). Lokalnie GTX 1060 i CPU 22:58–23:21 UTC.

**Skrypt.** `python scripts/benchmark.py [--device cpu|gpu] [--suite models|ops] [--amp off|on|both] [--profile m2|m3 [--nvtx]] [--tokens text|uniform] [--quick] [--output plik.json]`.
Mierzy krok `Trainer` dla M1–M3 na danych syntetycznych w kształtach przykładów 01–03 (dane już na urządzeniu, bez wczytywania), forward i backward op-ów
(matmul, Conv2D przez im2col, softmax, LayerNorm, GELU, Embedding), krok Adama oraz na GPU czysty GEMM CuPy float32/float16 i rzutowanie (`cupyx.profiler.benchmark`).
Rozgrzewka, `synchronize()` przed odczytem zegara, mediana i średnia. Na GPU także czas ze zdarzeń CUDA. W JSON zapisuje urządzenie, wersje, limit CPU z cgroup i wersję kodu
(`git` albo `.remote_source` kopii z `remote_gpu.py`). `--profile` rozlicza wyłączny czas hosta kroku na kategorie, owijając funkcje biblioteki. Owijanie jest tylko w skrypcie
i znika po pomiarze. Z `--nvtx` każda kategoria jest też zakresem NVTX, a mierzone kroki są zakresem przechwytywania `nsys`:
`nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -o m3 python scripts/benchmark.py --device gpu --profile m3 --amp on --nvtx --steps 20`,
potem `nsys stats -r cuda_gpu_kern_sum:nvtx-name:base,cuda_api_trace,nvtx_pushpop_trace -f csv`. `--quick` (CPU) trwa ok. 1 s, a test sprawdza też `elapsed_s < 5`. Pole `cpu.quota_cpus` i opis w docstringu dodano po przebiegach na podzie,
a logika pomiaru się nie zmieniła.

**Rozbieżność F3.27 wyjaśniona: spowolnienie AMP w M3 zależy od danych.** Na losowych tokenach z rozkładu jednostajnego AMP wydłuża krok M3 tylko o 16% (30,1 → 34,9 ms),
a przykład 03 na tym samym podzie o 52% (30,79 → 46,68 ms, 300 kroków). Sondy wykluczyły leniwą inicjalizację w `autocast`, świeży proces, partie z NumPy,
hook LR i długość przebiegu. Różnicę daje rozkład znaków: z tokenami z rozkładu Zipfa (s = 0,85: 15,6% i 8,6% pozycji dla dwóch najczęstszych, w Tiny Shakespeare
spacja 15,0% i „e” 9,3%) benchmark daje 30,27 → 47,01 ms (+55%), jak F3.27 (+57%). Dlatego `--tokens text` jest domyślne.

**Krok treningu** (mediana, ms; M1 partia 128, M2 partia 128 na 3×32×32, M3 partia 64 × 128 znaków, tokeny `text`). GPU: 30 kroków po 5 rozgrzewki, CPU: 10 po 2.

| Model | RTX 4090, RunPod, bez AMP | RTX 4090, AMP | GTX 1060, bez AMP | GTX 1060, AMP | CPU poda (7950X, limit 13,6 CPU), BLAS 12 wątków | CPU poda, BLAS domyślnie (32) | CPU lokalny (i5 Haswell, 4 wątki) |
|---|---|---|---|---|---|---|---|
| M1 (MLP) | 1,94 | 2,31 (+19%) | 10,48 | 12,75 | 2,45 | 3,19 | 11,00 |
| M2 (CNN) | 30,57 | 33,08 (+8%) | 228,7 | 875,9 (+283%) | 1180 | 1721 | 3509 |
| M3 (GPT) | 30,27 | 47,01 (+55%) | 197,9 | 699,3 (+253%) | 665 | 4481 | 3220 |

RTX 4090: `F4.10-gpu2` (23:08:41 UTC), M3 z `--tokens uniform` 30,12 / 34,92 ms. M3 przez 300 kroków (`F4.10-m3long`, tokeny jednostajne): mediana 29,80 / 34,60 ms, średnia 30,25 / 35,01 ms,
więc wartości odstające (`gc`, wzrost puli) nie zmieniają wyniku. GTX 1060 (sterownik 560.94, CuPy 14.2.0): każdy model w osobnym procesie, 23:18:55–23:21:09 UTC.
**Czasy GTX 1060 są niestabilne:** mediana zegara SM 759 MHz (maks. 1961 MHz), powód obniżenia „idle”. Sterownik nie podnosi zegara, gdy karta czeka na hosta.
M3 bez AMP dał 198, 209 i 626 ms w trzech procesach, a GEMM 4096³ float32 44,6–124 ms. Porównuj kierunek, nie procenty. CPU poda: cgroup daje 13,6 CPU
(`cpu.cfs_quota_us` 1360000), a OpenBLAS uruchamia 32 wątki. Z `OPENBLAS_NUM_THREADS=12` M3 jest 6,7× szybszy (`F4.10-cpu12`, 23:14:36 UTC; domyślnie `F4.10-cpu`, 23:11:10 UTC), zob. Z-163.
CPU lokalny: 23:01:16 UTC, M3 z tokenami jednostajnymi (na CPU rozkład nie ma znaczenia, bo nie ma float16).

**Op-y, forward / backward** (mediana, ms, 20 powtórzeń GPU, 10 CPU; CPU poda z 12 wątkami). Czas ze zdarzeń CUDA ≈ czas ścienny we wszystkich przypadkach:
małe op-y czekają na hosta, a kernelowy czas GPU daje dopiero `nsys`.

| Op, rozmiar | RTX 4090 | RTX 4090 AMP | GTX 1060 | GTX 1060 AMP | CPU poda | CPU lokalny |
|---|---|---|---|---|---|---|
| matmul 2048³ | 0,417 / 0,818 | 0,260 / 0,311 | 6,55 / 11,8 | 6,83 / 12,1 | 15,0 / 25,3 | 72,9 / 126 |
| matmul 8192×128×512 (FFN M3) | 0,088 / 0,172 | 0,101 / 0,082 | 0,95 / 1,34 | 1,15 / 1,49 | 2,78 / 2,73 | 13,0 / 11,3 |
| Conv2D 128×32→48, 16×16 (M2) | 0,758 / 4,27 | 0,720 / 4,52 | 8,79 / 31,9 | 7,16 / 37,6 | 20,9 / 136 | 63,1 / 451 |
| Conv2D 128×96→128, 4×4 (M2) | 0,510 / 0,575 | 0,558 / 0,685 | 3,09 / 6,84 | 4,42 / 27,7 | 3,46 / 19,9 | 35,8 / 169 |
| softmax 64×4×128×128 | 0,115 / 0,090 | 0,117 / 0,090 | 5,96 / 6,51 | 6,32 / 6,28 | 7,67 / 5,45 | 39,1 / 30,6 |
| LayerNorm 64×128×128 | 0,479 / 0,354 | 0,485 / 0,358 | 7,38 / 5,92 | 7,38 / 6,15 | 3,73 / 3,48 | 31,0 / 28,5 |
| GELU 64×128×512 | 0,517 / 0,493 | 0,625 / 0,444 | 33,5 / 29,1 | 34,0 / 29,2 | **197** / 21,7 | 225 / 157 |
| Embedding 65×128, ID 64×128, tekst | 0,130 / 0,052 | 0,160 / **11,15** | 1,46 / 0,84 | 1,60 / **22,6** | 0,204 / 6,34 | — |
| Embedding, ID jednostajne | 0,127 / 0,050 | 0,138 / 0,303 | 1,45 / 0,81 | 1,40 / 1,69 | 0,207 / 6,35 | — |
| Adam, 1 × 1M / 50 × 16k / 200 × 4k | 0,105 / 4,44 / 17,7 | — | 4,86 / 26,8 / 108 | — | 1,43 / 1,41 / 2,57 | 24,5 / 6,69 / 10,6 |

Pełne wyniki (także softmax 1024², LayerNorm 8192×512, GELU 1024², matmul 512³ i batched 256×(128×32×128), Conv2D 128×3→32) są w JSON przebiegów,
na podzie w `/workspace/runs/F4.10-gpu2/gpu.json` i `/workspace/runs/F4.10-cpu12/cpu12.json`. Wyniki lokalne nie są w repo, odtworzy je skrypt.

**Tensor Cores działają.** Czysty GEMM CuPy (RTX 4090, mediana czasu GPU, float32 bez TF32 wobec float16): QKV 8192×128×128 0,0174 / 0,0123 ms (1,41×),
FFN 8192×128×512 0,0330 / 0,0183 ms (1,80×), 8192×512×128 1,85×, logity 8192×128×65 1,26×, Conv2D M2 48×288×32768 1,93×, 4096³ 2,43 / 0,817 ms (2,97×, 56,6 → 168 TFLOPS).
W kroku M3 kernele GEMM skracają się z 3,10 do 1,60 ms (`nsys`). To tylko ok. 10% kroku, więc zysk nie pokrywa kosztów AMP. GTX 1060 (sm_61, bez Tensor Cores
i z wolnym float16): 4096³ 0,97×, kształty M3 1,3–2,5× (mniej bajtów), a na M2 1,09×.

**Profil kroku z AMP (RTX 4090, `nsys` 2026.1, 20 kroków).** Pod `nsys` krok jest dłuższy (M3 42,1 / 62,0 ms, M2 36,4 / 40,0 ms). Czas kerneli GPU na krok:

| | M3 bez AMP | M3 AMP | M2 bez AMP | M2 AMP |
|---|---|---|---|---|
| Kernele razem / liczba na krok | 12,08 ms / 3391 | 24,53 ms / 3746 | 20,03 ms / 2033 | 20,96 ms / 2184 |
| Embedding (`cupy_scatter_add`, backward) | 0,10 ms | **13,57 ms** (1 kernel) | — | — |
| im2col/col2im | — | — | 14,87 ms (594 kernele) | 15,93 ms (`scatter_add` 0,56 → 1,73 ms) |
| matmul | 3,10 ms | 1,60 ms | 0,99 ms | 0,44 ms |
| Attention (rotary, maska, reshape) | 3,00 ms | 2,72 ms | — | — |
| Normalizacja | 1,61 ms | 1,54 ms | 1,86 ms | 1,85 ms |
| Optymalizator (Adam) | 1,25 ms / 1050 kerneli | 1,19 ms | 0,46 ms / 420 | 0,46 ms |
| `astype`, `to_compute` | 0,12 ms | 0,68 ms | 0,05 ms | 0,30 ms |
| Kopie GPU→host (synchronizacje) na krok | 104 | 154 | 57 | 77 |

M3 bez AMP jest ograniczony przez hosta: kernele zajmują 12,1 ms z ok. 30 ms kroku. M2 częściowo przez GPU: 20 z 30,6 ms. W M2 ok. 12,5 ms kerneli im2col/col2im to arytmetyka
indeksów int64 (`add`, `remainder`, `multiply`, kopie int64↔int32), liczona od nowa w każdym wywołaniu (`core/tensor/utils.py:859–872, 941–972`).
Czas hosta na kategorie (`--profile`, bez `nsys`; M3 bez AMP / z AMP): attention 6,9 / 6,8 ms, LayerNorm 5,7 / 6,1 ms, Adam 4,8 / 4,8 ms, matmul 3,5 / 3,8 ms,
backward reszty op-ów 2,6 / 3,2 ms, `astype`/`to_compute` 1,2 / 2,5 ms (51 / 980 wywołań na krok), skaler: `check_if_safe` — / 14,2 ms (głównie czekanie na backward) i `unscale` — / 0,6 ms.
Synchronizacje przypisane do kategorii przez połączenie śladu API CUDA ze śladem NVTX: w każdym kroku, także bez AMP, `GradientProcessor.process` robi dwie na parametr
(`_detect_invalid` i `_update_grad_norm_stats`, 100 w M3, 40 w M2). Z AMP `check_if_safe` dokłada jedną na parametr (50 i 20). Reszta to `loss.item()`, `accuracy`, sprawdzanie ID w `Embedding` (M3)
i 14 w forwardzie Conv2D i poolingu (M2, nie rozbite dalej). K-646.

**Przyczyny spowolnienia AMP według zmierzonego udziału** (RTX 4090; M3 +16,7 ms, M2 +2,5 ms na krok bez profilera):
1. **Sumowanie gradientu z rozproszeniem w float16 (K-645).** Backward `W[x]` w `Embedding` sumuje gradienty powtarzających się ID przez `cupy.add.at` na tablicy float16.
   Operacje atomowe na tych samych wierszach się kolejkują: 13,6 ms na krok M3, ok. 80% spowolnienia. Mikropomiar `add.at` (64×128 ID, wiersze po 128): float32 0,018–0,028 ms,
   float16 0,28 ms dla ID jednostajnych, 9,49 ms dla prawdziwego tekstu i 18,6 ms dla Zipfa s = 1. W M2 to samo w `col2im`: +1,17 ms. Na GTX 1060 (sm_61, bez natywnego atomicAdd
   dla float16) M2 z AMP jest 3,8× wolniejszy.
2. **Rzutowania na brzegach op-ów float16.** `astype`/`to_compute` z 51 do 980 wywołań na krok M3 (+1,3 ms hosta, +0,56 ms kerneli) i z 20 do 520 w M2 (+1,15 ms hosta).
   Razem +355 uruchomień kerneli na krok M3 przy ok. 2,2 µs samego API na uruchomienie.
3. **Kontrola gradientów w skalerze.** `check_if_safe` to jedna synchronizacja na parametr (50 w M3, 20 w M2), która dubluje `_detect_invalid` z `GradientProcessor`.
   Do tego `unscale` to 50 kerneli i 0,6 ms hosta. Na tokenach jednostajnych (bez punktu 1) AMP kosztuje M3 +4,8 ms, a punkty 2 i 3 wyjaśniają z tego ok. 3 ms.
4. **Zysk z Tensor Cores:** −1,5 ms kerneli GEMM w M3 i −0,55 ms w M2. Za mały, bo GEMM to ok. 10% kroku M3 i 5% M2.
Wniosek dla Z-095: AMP na RTX 4090 przegrywa nie przez GEMM, tylko przez (1) sumy atomowe w float16 i (2) narzut hosta. Bez K-645 krok M3 z AMP to ok. 34,9 ms (+15%,
zmierzone na tokenach jednostajnych), a z tego ok. 3 ms to punkty 2–3. Przyspieszenie z AMP wymaga najpierw zmniejszenia narzutu hosta (Z-162).

**Inne obserwacje.** Adam na GPU kosztuje ok. 88 µs na parametr niezależnie od rozmiaru (21 kerneli na parametr, M3: 4,4 ms z 30 ms). Na CPU poda 50 parametrów po 16k to 1,4 ms.
Backward Conv2D jest 2–6× dłuższy od forwardu przez `col2im` (`add.at` na indeksach każdego elementu). GELU na CPU: forward 197 ms wobec backwardu 21,7 ms (4M elementów), bo `x ** 3`
(`nn/activations/activations.py:231`) idzie przez ogólne `power`. Na GPU forward i backward są równe. Pełne `pytest -m gpu` na podzie: zob. „Testy” w §1.

- Nowe: K-645, K-646, Z-162 (przyjęta 2026-12-23 → D-137, zadanie F4.10a), Z-163. Z-095 zrealizowana.
- Pod na koniec (MCP `get-pod`, ok. 23:26 UTC): `RUNNING`, uptime 3000 s, GPU 0%, `restarts` 0, bez działających zadań. Agent go nie włączał ani nie zatrzymywał (D-090).
  Na wolumenie zostały `/workspace/runs/F4.10-*` z JSON, CSV i raportami `nsys` (`*.nsys-rep`, do otwarcia w Nsight Systems).

### F4.9c — drugi forward `Noise` w trybie `consistency` (K-640, K-641, D-136 pkt 6–7)

Testy `8119c3b`, naprawa w kolejnym commicie. K-640 i K-641 zamknięte zgodnie z D-136 pkt 6–7. Usunięto z testów tylko 6 markerów xfail
(2 K-640, 4 K-641, w tym 2 w `pytest.param`), czyli 21 przypadków (9 K-640, 12 K-641). Wszystkie przechodzą na CPU. Na kopii `HEAD` sprzed naprawy
143 passed i 21 xfailed (bez XPASS). Wdrożenie opisuje D-136. Poziomy modułów bez zmian. Nowe K-644 (Z-161). Pod RTX 4090 niepotrzebny.

#### Testy (sekcja 11 w `tests/nn/regularizers/test_activity_regularizers.py`, 31 przypadków)

| Grupa | Wyrocznia | Na kodzie sprzed naprawy |
|---|---|---|
| `Noise` na `SharedBlock`, `SpectralNorm`, `ModuleList` z `Activity` na dziecku, σ = 0 (3) | wzór w torch: kara 2, dW = [[1, 2], [1, 2]], w `SpectralNorm` u = e₁ i σ = W₀₀; zbieranie wraca w następnym wywołaniu | xfail K-640 |
| To samo, σ > 0, 3 kroki SGD w `Trainer`, strata `ce` i zerowa (6) | pętla torch z tym samym ε, w `SpectralNorm` bliźniak iteracji potęgowej w torch (u aktualizowane w obu przebiegach) | xfail K-640 |
| `RNN` z `initial_state` pozycyjnie, nazwanym i przez `SharedBlock`, σ = 0 (3) | wyjście tanh(1), kara 0 | xfail K-641 |
| To samo, σ > 0 (3) | kara i gradienty Wxh, Whh wobec pętli torch z tym samym stanem w obu przebiegach | xfail K-641 |
| Wywołanie niepowtarzalne: `return_state=True`, krotka, węższe wyjście (3), oraz kontrola wyjścia pierwszego przebiegu (1) | `TypeError` / `ValueError` z nazwą warstwy i `additive`, lista kar pusta, brak drugiego forwardu przy krotce | xfail K-641 |
| Zbieranie po nieudanym drugim przebiegu: wyjątek w forwardzie, kształt, krotka (3) | następna warstwa i ta sama warstwa dodają po jednej karze | `forward` przechodzi, 2 xfail K-641 |
| `Activity`, `ActivationHook`, `FisherLogit`, `Noise(additive)` na `RNN` z `initial_state` (8) | kara i gradienty wobec torch | przechodzą |
| Podklasa z podpisem `activity_loss(output, inputs, layer)` w `Trainer` (1) | pętla torch, kara λ·mean(A²)·mean(x²), `layer` to warstwa | przechodzi |

Kontrola czułości (kopia poza repo z naprawą, po jednym uszkodzeniu, wykryte przypadki sekcji 11):
- wyłączenie zbierania na stałe (bez przywrócenia w `finally`) → 30 porażek, w tym wszystkie testy wrapperów, `RNN` i „bez zmian zachowania”;
- wyłączenie także dla pierwszego przebiegu warstwy z `Noise` → 9 (testy wrapperów);
- brak przywrócenia po wyjątku w drugim forwardzie → 12 (`test_penalty_collection_resumes_after_failed_second_pass` i kolejne testy w procesie);
- drugi forward bez pozostałych argumentów → 6 (testy `RNN` z `initial_state`);
- drugi forward w `no_grad()` → 9 (testy σ > 0 wrapperów i `RNN`);
- drugi forward bez wstrzymania kar → 9 (testy wrapperów); brak kontroli kształtu → 2;
- brak kontroli wyjścia pierwszego przebiegu → początkowo niewykryte (błąd padał w drugim przebiegu), dopisano
  `test_noise_checks_first_output_before_second_pass` przed commitem testów, wykrywa 1.

#### Naprawa

- `base_layer.py`: zmienna kontekstu `_collecting_penalties` (domyślnie True) i prywatny menedżer `_activity_penalties_paused()`, który ustawia ją na False
  i przywraca w `finally` (token `ContextVar`, więc lokalnie dla wątku). `BaseLayer.__call__` zbiera karę tylko przy True i woła
  `activity_loss(out, x, self, *args, **kwargs)`. Przy braku dodatkowych argumentów to dokładnie dotychczasowe wywołanie trzech argumentów.
- `Noise.activity_loss(output, inputs, layer, *args, **kwargs)`: w trybie `consistency` sprawdza, że wyjście pierwszego przebiegu jest `Tensor`
  (`TypeError`), potem `layer.forward(x + ε, *args, **kwargs)` z gradientem w `_activity_penalties_paused()`, potem `Tensor` i kształt wyjścia drugiego
  przebiegu (`TypeError`, `ValueError`). Komunikaty podają klasę warstwy, przebieg i `Noise(mode='additive')`. Docstring opisuje argumenty, wstrzymanie kar
  i pozostałe efekty uboczne (dropout, BatchNorm, iteracja potęgowa) bez zmian.
- `Activity`, `ActivationHook`, `FisherLogit` i `ActivityRegularizer` przyjmują i pomijają `*args, **kwargs`. Docstringi `BaseRegularizer.activity_loss`,
  `ActivityRegularizer` (zmiana API, zgodność starych podklas) i `BaseLayer.activity_regularizer`.
- Poza zakresem: zamrożony `Contractive` ma nadal podpis trzech argumentów, więc na warstwie wywołanej z dodatkowymi argumentami zgłasza `TypeError`
  o argumentach zamiast `NotImplementedError` (K-644). Trening i tak się przerywa.

### F4.9b — kara własna `ModuleList`, urządzenie `FisherLogit` i rola kary w `regularizer` (K-639, K-642, K-643, D-136 pkt 3–5)

Testy `a390364`, naprawa w kolejnym commicie. K-639, K-642 i K-643 zamknięte zgodnie z D-136 pkt 3–5. Usunięto z testów tylko 8 markerów xfail
(6 K-639, w tym 2 w `pytest.param`, 1 K-642, 1 K-643), czyli 44 przypadki (16 K-639, 4 K-642 na GTX 1060, 24 K-643). Wszystkie przechodzą na CPU i GTX 1060.
Wdrożenie opisuje D-136. Poziomy modułów bez zmian, bez nowych K. Pod RTX 4090 niepotrzebny (brak AMP i `slow` w zakresie).

#### Naprawa

- `ModuleList`: usunięte własne `__call__`, więc działa `BaseLayer.__call__` (kara własna, kontrola `checkpoint`, stan odłożony). `_named_state_items`
  zwraca `regularizer` i `activity_regularizer` różne od None (bez `_activity_penalties`). `_plan_load` pomija klucze kar, których nie ma w stanie,
  więc stan sprzed D-136 wczytuje się przy `strict=True` z pustymi `missing_keys` i bieżącymi karami. Odstępstwo bez zmiany decyzji: w `BaseLayer`
  brak klucza kary to `missing_keys`, w `ModuleList` nie, bo żaden wcześniejszy stan listy go nie miał („jak dotąd”, D-123). Stan z karą do listy bez kary
  daje `unexpected_keys`, jak w `BaseLayer`.
- `FisherLogit.activity_loss`: `1.0 - output` zamiast `Tensor(1.0)` na aktywnym urządzeniu. Skalar przyjmuje urządzenie i dtype wyjścia.
- `base_regularizer._check_penalty_roles(model)`: przechodzi `named_parameters(with_layer=True)` i zgłasza `TypeError` z `_misuse_message()` oraz ścieżką
  parametru, gdy `ActivityRegularizer` jest `regularizer` parametru albo jego warstwy. `Trainer.train` woła go po `_initialize_lazy_layers`, przed
  `on_train_start`, dla zakresu treningu (model i DeepSupervision). Docstring `train` (opis i `Raises`).
- Ograniczenia z kontraktu (przejście po parametrach): kontrola nie widzi warstw bez parametrów i warstw `trainable=False` (ich `regularizer` i tak nie działa)
  oraz leniwych warstw przy iteratorze jednorazowym, który nie jest podglądany (D-134). Wtedy kara z `set_param` zgłasza `TypeError` dopiero w globalnej
  karze wag, a bez niej przechodzi po cichu, jak dotąd. Kara aktywacji wewnątrz `CompositeRegularizer` w `regularizer` też nie jest wykrywana na starcie
  (z globalną karą `TypeError` daje `Activity.loss`). Do rozważenia w F4.9b-C.

#### Testy

Na `bb3936d + uncommitted changes` (tylko testy) CPU i GTX 1060: oba pliki 134 passed, 44 xfailed. Przyczyny sprawdzone z `--runxfail`.
Po naprawie oba pliki z `test_module_state.py` (testy stanu `ModuleList` z F4.1, F4.1a i F4.4b bez zmian): 454 passed (CPU i GTX 1060).

| Grupa testów | Wynik przed naprawą | K |
|---|---|---|
| `test_module_list_activity_matches_torch` (`l1`, `l2` × sama lista / z karą dziecka × lista / w `Sequential`, 3 kroki SGD) | 8 xfailed (inne wagi) | K-639 |
| `test_module_list_activity_penalty_on_own_output` (wyjście [[2, 2]], kara 2), `..._penalty_keeps_extra_arguments_for_every_child` | 2 xfailed (brak kary) | K-639 |
| `test_module_list_state_restores_own_penalties` (lista / w `Sequential` × słownik / plik NPZ) | 4 xfailed (`KeyError`) | K-639 |
| `test_module_list_state_without_own_penalty_loads_as_before` (brak jednego klucza; brak obu) | 2 xfailed, 1 passed | K-639 |
| `test_fisher_logit_on_input_device` (`mean`, `sum` × CPU przy GPU / CuPy przy CPU, GTX 1060) | 4 xfailed (RuntimeError) | K-642 |
| `test_fisher_logit_keeps_output_dtype` (float16, float32) | 4 passed | — |
| `test_output_penalty_as_weight_penalty_raises_at_train_start` (4 kary × warstwa / parametr / parametr zagnieżdżony, gotowe i leniwe) | 24 xfailed (DID NOT RAISE) | K-643 |
| `test_weight_penalties_and_activity_penalty_keep_their_roles` (bez i z globalną karą) | 2 passed | — |

- Wyrocznie. K-639: pętla `torch.optim.SGD` z karą na wyjściu listy (wyjście głowicy) i karą dziecka, float64, rtol 1e-10. Stan: λ i tryb z zapisu,
  te same obiekty kar. K-642: λ·Σ p(1 − p) w torch float64, kara i gradient na urządzeniu wejścia. K-643: komunikat z D-127, brak `on_train_start`
  i kroków, stan RNG NumPy bez zmian, wagi bez zmian (leniwe: jak przy jawnej inicjalizacji z tego samego stanu RNG).
- Kontrola czułości na kopii poza repo z naprawą, każde uszkodzenie osobno (pliki obu testów i `test_module_state.py`, CPU i GTX 1060):

| Uszkodzenie | Testy, które je wykryły |
|---|---|
| `ModuleList.__call__` bez kary (przywrócone) | 10: `test_module_list_activity_matches_torch` (8), `..._penalty_on_own_output`, `..._keeps_extra_arguments_for_every_child` |
| Stan listy bez kar | 6: `test_module_list_state_restores_own_penalties` (4), `..._without_own_penalty_loads_as_before` (2) |
| Brak klucza kary jako błąd przy `strict=True` | 3: `..._without_own_penalty_loads_as_before` |
| Jedynka na aktywnym urządzeniu (`Tensor(1.0)`) | 4: `test_fisher_logit_on_input_device` (GTX 1060) |
| Jedynka w float64 na urządzeniu wyjścia | 4: `test_fisher_logit_keeps_output_dtype` |
| Kontrola roli tylko przy globalnej karze | 24: `test_output_penalty_as_weight_penalty_raises_at_train_start` |
| Kontrola tylko warstwy (bez parametru) | 16: jak wyżej, warianty z parametrem |
| Kontrola przed inicjalizacją leniwych warstw | 12: jak wyżej, warianty leniwe |

### F4.9a — kary aktywacji w `checkpoint` i w `LRFinder` (K-637, K-638, D-136 pkt 1–2)

Testy `568712a`, naprawa w kolejnym commicie. K-637 i K-638 zamknięte zgodnie z D-136 pkt 1–2. Usunięto z testów tylko 9 markerów xfail
(6 K-637, 3 K-638). Wszystkie 47 przypadków xfail przechodzą (42 CPU, 5 GTX 1060). Wdrożenie opisuje D-136. Poziomy modułów bez zmian, bez nowych K.
Pod `p4rmp0q6ggjqmq` w MCP ma stan EXITED, więc AMP w `LRFinder` sprawdzono tylko na GTX 1060 (`test_activity_penalty_in_history_amp`).
Pełne `pytest -m gpu` na RTX 4090 do uruchomienia przy F4.10 albo następnym zadaniu z podem.

#### Naprawa

- `BaseLayer.__call__`: warstwa z `activity_regularizer` w trybie treningu zgłasza `NotImplementedError` przed forwardem, gdy działa
  w przebiegu `checkpoint` bez gradientu (`backend._CHECKPOINT_NO_GRAD`). Komunikat podaje klasę warstwy, F8 (D-008) i obejście
  (kara na samym `CheckpointBlock` albo warstwa bez checkpointu). Nowy pomocnik `_recomputing_checkpoint()` (bieżący `_checkpoint_scope`
  z `recomputing=True`) wyłącza karę w rekalkulacji. Jawne `no_grad()` ustawia `_CHECKPOINT_NO_GRAD = False`, a tryb eval odpada na `self.training`,
  więc oba działają jak dotąd.
- Odstępstwo bez zmiany decyzji: forward zagnieżdżonego `checkpoint` wewnątrz rekalkulacji zewnętrznego segmentu też ma `_CHECKPOINT_NO_GRAD`.
  Sonda poza testami: kara ustawiona między forwardem a `backward` na warstwie w `checkpoint(lambda t: checkpoint(layer, t) * 2, x)`
  dawała `NotImplementedError` w `backward`, choć według D-136 w rekalkulacji kara nie powstaje. Taki forward dzieli z rekalkulacją listę
  `_CheckpointScope._tensors` (zakres zewnętrznego forwardu ma `None`), więc pomocnik uznaje go za część rekalkulacji. Po poprawce `backward`
  działa bez kary. Ten sam układ z karą ustawioną przed forwardem nadal zgłasza błąd w forwardzie. Brak testu w repo, bo w N nie dodajemy testów.
  Proponuję dopisać go w F4.9a-C (D-076).
- `LRFinder._sweep`: przed forwardem `model.pop_activity_penalties()` na kopii (odrzuca też karę skopiowaną z oryginału), po stracie suma kar
  partii przed `_check_loss` i `amp.scale_loss`, jak w `Trainer`. Pętla w `try/finally`, które odrzuca kary po przerwaniu i wyjątku.
  Kar oryginału `LRFinder` nie rusza (jawny forward użytkownika zostawia na nim karę, jak dotąd). Opis w docstringu `find`.
- Docstringi `BaseLayer` (atrybut `activity_regularizer`), `CheckpointBlock` (Notes) i `checkpoint` (opis i `Raises`) bez zmian w logice
  `checkpoint_block.py` i `core/tensor/utils.py`.

#### Testy przed naprawą

Commit testów bez zmian w bibliotece. Na `754219b + uncommitted changes` (tylko testy) CPU: oba pliki 72 passed, 42 xfailed (13,12 s),
GTX 1060 `-m gpu`: 12 passed, 5 xfailed (13,04 s). Na kopii z próbną realizacją D-136 pkt 1–2 z `--runxfail`: CPU 114 passed, GTX 1060 17 passed.
Bez nowych K i Q. Kontrakt D-136 pkt 1–2 bez odstępstw.

| Grupa testów | Wynik przed naprawą | K |
|---|---|---|
| `test_penalty_inside_checkpoint_raises` (Activity l1/l2, Noise additive/consistency, ActivationHook × CheckpointBlock, blok z `Sequential`, `checkpoint(fn, x)`), `..._raises_before_lazy_forward` | 16 xfailed (DID NOT RAISE) | K-637 |
| `test_penalty_inside_checkpoint_stops_first_trainer_batch` (wcześniejsza warstwa z karą, `gc` wyłączony) | 6 xfailed | K-637 |
| `test_recomputation_adds_no_penalty` (kara ustawiona między forwardem a `backward`) | 15 xfailed (jedna spóźniona kara) | K-637 |
| `test_noise_inside_checkpoint_raises_on_gpu`, `test_noise_set_before_gpu_recomputation_adds_no_penalty` (GTX 1060) | 4 xfailed (RuntimeError z zapisu RNG) | K-637 |
| `test_penalty_inside_checkpoint_skipped_without_training_gradient` (eval, `no_grad`), `test_evaluate_with_penalty_inside_checkpoint`, `test_lazy_checkpoint_block_first_forward` | 22 passed | — |
| `test_activity_penalty_in_history` (z jawnym forwardem przed `find` i bez), `test_interrupted_sweep_discards_penalties` (`_check_loss`, `_check_grad`, wyjątek w `loss_fn`) | 5 xfailed (historia z samych zer, kary na kopii) | K-638 |
| `test_activity_penalty_in_history_amp` (GTX 1060) | 1 xfailed | K-638 |

- Wyrocznie. K-637: komunikat z D-136 pkt 1 (klasa warstwy, „F8”, `CheckpointBlock` jako obejście), wagi i lista kar bez zmian, wyjście i gradienty
  jak w torch bez kary (float64, rtol 1e-10). K-638: pętla `torch.optim.SGD` na 0,5·mean(tanh(xWᵀ + b)²) z siatką `np.geomspace(0.25, 4, 4)`,
  historia przy β = 0 z rtol 1e-10, z AMP w tolerancji wag AMP z F4.9 (rtol 1e-3, atol 2e-4). Kopię modelu przeglądu test odczytuje przez
  `monkeypatch` na `LRFinder._sweep`.
- Kontrola czułości na kopii poza repo z próbną realizacją, każde uszkodzenie osobno (CPU, a trzy ostatnie na GTX 1060):

| Uszkodzenie | Testy, które je wykryły |
|---|---|
| Brak kontroli przebiegu `checkpoint` bez gradientu (ciche pominięcie) | 22: `test_penalty_inside_checkpoint_raises*`, `..._stops_first_trainer_batch` |
| Kontrola tylko w rekalkulacji | 37: jak wyżej + `test_recomputation_adds_no_penalty` (15) |
| Błąd także w eval | 10: `..._skipped_without_training_gradient[*-eval-*]`, `test_lazy_checkpoint_block_first_forward[eval]` |
| Błąd także w jawnym `no_grad()` | 11: `..._skipped_without_training_gradient[*-no_grad-*]`, `test_lazy_checkpoint_block_first_forward[no_grad]`, `test_no_penalty_without_training_gradient[no_grad]` |
| Kara dodana w rekalkulacji | 15 `test_recomputation_adds_no_penalty`; GPU 2 `test_noise_set_before_gpu_recomputation_adds_no_penalty` |
| Kara w LRFinder po `_check_loss` | `test_activity_penalty_in_history` (2) |
| Brak odrzucenia kar przed forwardem | `test_activity_penalty_in_history[True]` |
| Brak sprzątania w `finally` | `test_interrupted_sweep_discards_penalties[error]` (po `_check_loss` i `_check_grad` kary są już zebrane) |
| Kara po `scale_loss` (GTX 1060) | `test_activity_penalty_in_history_amp` (wzgl. różnica do 0,99) |
| Brak kontroli, Noise na GPU | `test_noise_inside_checkpoint_raises_on_gpu` (2) |

### Przegląd F4.9N-C — regularyzatory aktywacji (F4.9 i F4.9N)

Zakres `abae8b3` i `417cd3f`. W N usunięto z testów tylko 10 markerów K-398. Wzory, gradienty i SGD w zwykłej ścieżce
są zgodne z niezależną pętlą torch. Tolerancje CPU float64 (rtol 1e-10, atol 1e-12) i wag AMP (1e-3, 2e-4) uzasadnione.
Zmiany API zapisane w D-127 i D-135, zakres plików zgodny. Commit N poprawnie wyjaśnia zerowy gradient
w dawnym `Noise`. Opis odczytu `layer.A` jest nieścisły w przypadku `Contractive` (czytał `dA_dX`) i pierwszej próby `ActivationHook`
(wołał `func(layer)`). `Contractive` zamrożony do F8. Przegląd nie zmienia biblioteki ani wcześniejszych testów.

- CPU, K-637. Przy zerowej stracie głównej i karze 0,5·mean(|A|) w Dense maks. |∂L/∂W| wynosi 0,07786287 w Sequential
  i SharedBlock, a wewnątrz CheckpointBlock 0. Po rekalkulacji zostaje jedna spóźniona kara. Kara na wyjściu samego bloku działa.
  GTX 1060 (`417cd3f + uncommitted changes`), Activity daje 0 kar przed i 1 po backward, Noise przerywa rekalkulację (K-637).
- CPU, K-638. Przez 10 kroków `LRFinder.find` z zerową stratą główną i β=0 historia zawiera same zera, wagi kopii się nie zmieniają,
  na kopii pozostaje 10 kar, na oryginale 0. Pierwsza kara L2 ze wzoru wynosi 0,15710573. Z-157, rekomendacja (a).
- D-076, 11 nowych przypadków w `tests/nn/regularizers/test_activity_regularizers.py`. Podano uszkodzenia sprawdzane oddzielnie
  na kopiach poza repo. Nowe testy wykrywają 13 uszkodzeń, które przechodziły wcześniejsze testy F4.9.
  * `test_shared_block_collects_each_call_once` wykrywa zwrot tylko ostatniej kary wspólnej warstwy i stałą +1 w ActivationHook.
  * `test_spectral_norm_child_penalty_uses_normalized_weight` wykrywa obejście wywołania dziecka przez `layer.forward`.
    Wzorzec torch dla diag(3, 1) i u=e₁ sprawdza też pochodną σ względem W.
  * `test_checkpoint_output_and_head_penalties_in_trainer` wykrywa pominięcie kary bloku i dodanie tylko pierwszej kary do straty.
  * `test_pending_penalty_is_transient_during_state_save_and_evaluation` wykrywa zapis listy kar w stanie. Ewaluacja zwraca
    entropię krzyżową jak torch, pozostawia poprzednią karę treningową i nie dodaje własnej.
  * `test_aborted_batch_clears_earlier_layer_penalty` wykrywa brak sprzątania po wyjątku w kolejnej warstwie.
  * `test_activity_and_weight_penalties_reject_wrong_role` wykrywa trzy ciche zera zamiast TypeError (globalna, lokalna przy globalnej, aktywacji).
  * `test_activity_gpu_memory_plateaus` wykrywa zachowanie wyjść GPU. Osobny pomiar Trainer z wyłączonym gc
    (GTX 1060, `417cd3f + uncommitted changes`) dał 10 240 B `pool.used_bytes()` po każdym z 20 kroków.
  * `test_noise_and_fisher_penalty_values_in_module_order` wykrywa +1 w Noise i FisherLogit, niewidoczne w gradientach.
- Powtórzone uszkodzenia wykryte przez testy F4.9. Wejście zamiast wyjścia i nieczyszczona lista → `test_activity_matches_torch`
  (po 23 porażki CPU w pliku). Kara w eval albo bez gradientu → `test_no_penalty_without_training_gradient`. Brak odrzucenia
  starej kary → `test_training_forward_without_backward_is_discarded`. Brak drugiego forwardu → oba warianty consistency
  w `test_noise_matches_torch`. Suma zamiast średniej → `test_fisher_logit_matches_torch`. Dodanie po scale_loss →
  8 porażek w `test_activity_matches_torch_amp` (GTX 1060, kopia `417cd3f` z jednym uszkodzeniem).
- Otwarte K-637–K-643. Sondy ujawniające błędy pozostają poza repo (D-076). Poziomy bez zmian.

### F4.9N — kary aktywacji w wywołaniu warstwy (K-398, D-127, D-135)

K-398 naprawione. Wszystkie 32 przypadki `xfail` z F4.9 przechodzą (24 CPU i 8 `gpu` z AMP na GTX 1060). Wdrożenie opisuje D-127.

- `BaseLayer.__call__` po forwardzie, w trybie treningu i przy `backend.is_grad_enabled()`, woła `activity_regularizer.activity_loss(output, x, layer)`
  i dopisuje skalarną karę do prywatnej listy `_activity_penalties` warstwy. Lista nie należy do stanu (`_named_state_items` ją pomija), wyjście nie jest przechowywane.
- `Module.pop_activity_penalties()` zwraca kary całego drzewa modułów w kolejności przejścia i czyści listy. `Trainer` wywołuje ją przed forwardem każdej partii
  (odrzuca kary bez `backward`, D-135), po globalnym regularyzatorze dodaje ich sumę do straty przed `amp.scale_loss` oraz czyści listy po wyjątku w pętli partii.
  Strata w historii, jak przy globalnym regularyzatorze, nie zawiera kar.
- Wspólny interfejs w `base_regularizer.py`: `BaseRegularizer.activity_loss` dla kar wag zgłasza `TypeError` (np. `L2` w `activity_regularizer`). Nowa klasa bazowa
  `ActivityRegularizer` (bez eksportu w `__init__.py`) dla `Activity`, `Noise`, `ActivationHook`, `FisherLogit` i `Contractive`: `loss(param)` i `__call__(model)`
  zgłaszają `TypeError` z podpowiedzią zamiast cichego zera (dawniej `layer.regularizer = Activity()` i `Trainer.regularization(Activity())` dawały 0).
- `Noise`: tryb `additive` λ·mean(|A + ε|), ε o kształcie wyjścia. Tryb `consistency` λ·mean((f(x + ε) − f(x))²), ε o kształcie wejścia, drugi przebieg
  przez `layer.forward` (tylko pierwszy argument pozycyjny, powtarza efekty uboczne forwardu, np. maskę dropout). Szum z `xp.random.normal` modułu tablic danych.
- `Activity` i `Noise` sprawdzają `mode` w `__init__` (`ValueError`). `FisherLogit` stracił argument `attr` (odczyt atrybutu warstwy nie ma już sensu, D-127).
  `ActivationHook` woła tylko `func(A)`, bez dawnej próby `func(layer)` z łapaniem `TypeError`.
- `Contractive` zgłasza w treningu `NotImplementedError` (pochodne drugiego rzędu, D-008, K-014). Moduł trafia do listy zamrożonych w §3.
- Sonda poza testami (CPU): `state_dict` z oczekującą karą jej nie zawiera, `activity_regularizer` zapisuje się i wczytuje jak `regularizer`, `deepcopy` kopiuje listę.
  Nowe problemy poza zakresem: K-637 (`CheckpointBlock`) i K-638 (`LRFinder`), propozycja Z-157.

### F4.9 — testy regularyzatorów aktywacji (D-127, D-135)

Tylko testy, nowy plik `tests/nn/regularizers/test_activity_regularizers.py`. Kod biblioteki bez zmian. K-398 otwarte do F4.9N, bez nowych K i Q.
Na `39c6053 + uncommitted changes` plik daje na CPU 2 passed i 24 xfailed, a na GTX 1060 8 xfailed (AMP). Wszystkie xfail to K-398:
atrybut `activity_regularizer` nie istnieje, więc nic nie liczy kary. Na kopii poza repo z próbną realizacją D-127 i D-135
(kara w `BaseLayer.__call__`, zbieranie w `Module`, odrzucanie i dodawanie w `Trainer` przed `scale_loss`, metody regularyzatorów
dostające wyjście, wejście i warstwę) cały plik z `--runxfail` dał 34 passed (26 CPU i 8 GTX 1060).

- Wyrocznia: pętla `torch.optim.SGD` na tych samych wagach, strata główna plus kara z wyjścia warstwy (po aktywacji). W akumulacji
  każda mikropartia wnosi (strata + kara)/k. Model: `Dense(4, tanh)` albo `Conv2D(2, 2, tanh)` + `Flatten`, potem `Dense(3)`.
  Kara na warstwie ukrytej, więc kara z wyjścia innej warstwy daje inne wagi. CPU float64 z tolerancją 1e-10. AMP na GPU: wagi z tolerancją
  `atol=2e-4`, `rtol=1e-3`, jak w `test_regularizers`, λ = 0,5, więc kara poza stratą skalowaną (podzielona przez S = 16) wyraźnie odbiega.
- Lista kar oczekujących nie ma nazwy w API (D-135). Testy sprawdzają zachowanie: `ActivationHook` z funkcją, która trzyma tylko `weakref`
  do wyjścia i kary. Przy wyłączonym `gc` wyjście warstwy znika po `backward` każdej partii, a kary wcześniejszych partii po kroku.
  Forward treningowy przed `train` (np. jawna inicjalizacja) nie trafia do straty pierwszej partii i znika przed jej końcem.
- `Noise`: ε z `xp.random.normal(0, σ, size)` po `np.random.seed`, jak w obecnym `noise.py`. Pętla `Trainer` z `shuffle=False` nie losuje
  nic więcej (sprawdzone stanem RNG). Tryb `additive` ma szum o kształcie wyjścia, a `consistency` o kształcie wejścia warstwy i liczy drugi forward.
  Wariant ze stratą główną 0 sprawdza, że sama kara daje gradient wag ≠ 0 i równy torch.
- `FisherLogit` na `Dense(3, softmax)` i `Dense(1, sigmoid)`, `reduce` `mean` i `sum`. Strata główna to średnia p·c ze stałymi wagami klas.
- Kara wag warstwy działa tylko przez globalny regularyzator `Trainer` (uwaga (3) z przeglądu F3.25, `docs/archive/F3.md`). Test pkt 7 ustawia więc
  `trainer.regularization(L2(0.0))` i warstwę ukrytą bez biasu (w trybie override kara warstwy obejmuje też bias).
- Przy pierwszym teście w procesie rozgrzewka torch trwa ok. 4 s, każdy następny przypadek ok. 0,02 s. Brak testów `slow`.

Kontrola czułości na kopii z próbną realizacją, CPU i GTX 1060, każda zmiana osobno.

| Uszkodzenie | Testy, które je wykryły |
|---|---|
| Kara z wejścia warstwy (wyjścia poprzedniej) | wszystkie testy treningu (31 przypadków) |
| Kara także w trybie eval | `test_no_penalty_without_training_gradient[eval]` |
| Kara także bez gradientu | `test_no_penalty_without_training_gradient[no_grad]` |
| Kara w każdym forwardzie (także `evaluate`) | `test_validation_and_evaluate_exclude_penalty`, `test_no_penalty_without_training_gradient`, `test_contractive_raises_in_training`, `test_activation_hook_matches_torch` |
| Lista kar nieczyszczona (podwójna kara) | wszystkie testy treningu (31 przypadków), w tym `test_penalties_released_after_each_backward` |
| Brak odrzucenia kary z forwardu bez `backward` | `test_training_forward_without_backward_is_discarded` |
| `consistency` bez drugiego forwardu (kara λ·mean(szum²)) | `test_noise_matches_torch[consistency-*]` |
| Szum pominięty w `additive` | `test_noise_matches_torch[additive-*]` |
| Kara dodana po `scale_loss` (AMP) | `test_activity_matches_torch_amp` (8 przypadków) |
| Kara aktywacji zamiast kary wag | `test_weight_and_activity_penalties_add` |
| `l2` jako suma zamiast średniej | `test_activity_matches_torch`, `test_activity_matches_torch_amp`, `test_weight_and_activity_penalties_add` |
| `FisherLogit` z `reduce="mean"` jako suma | `test_fisher_logit_matches_torch[*-mean]` |

### F4.8a — inicjalizacja, gradienty i polityki zamrażania

Testy `5665738`, naprawa w kolejnym commicie. K-634–K-636 zamknięte zgodnie z D-134.
SGD i AdamW zgadzają się z pętlą torch po każdej partii dla leniwych celów `body` i `body.W`.
Sprawdzono tasowanie, eval z BatchNorm i Dropout, zachowanie pierwszej partii iteratora jednorazowego,
bitową zgodność po wznowieniu z NPZ od epoki 2 i wszystkie 215 niepustych kombinacji granic z epokami 0–4.
`Module.freeze()` ustawia flagi istniejących parametrów, więc test przycinania sprawdza osobno także `layer.frozen`.
Pod `p4rmp0q6ggjqmq` w MCP ma stan EXITED. Pełne `pytest -m gpu` dla AMP wymaga nowego poda (D-090).
Poziomy modułów bez zmian. Brak nowych K.

#### Testy przed naprawą

Na `8b5dfe2 + uncommitted changes` CPU `pytest` 8680 passed, 186 xfailed, 0 failed (120,55 s).
Cztery pliki zadania razem na CPU i GTX 1060 (`-m "not slow"`) 211 passed, 188 xfailed, 0 failed.
K-634 daje 6 xfail, K-635 daje 14 (w tym 2 AMP), K-636 daje 168. Ruff 44 wcześniejsze zgłoszenia, zmienione pliki czyste.
Na kopii poza repo z próbną naprawą D-134 te same cztery pliki z `--runxfail` dały 399 passed.
Osobna próba `tests/train/test_trainer.py::test_dropout_after_validation` wykazała pięć wywołań zamiast czterech przez podgląd w eval. Q-47 rozstrzygnięte w D-134.
Przed naprawą kod biblioteki w repo pozostawał bez zmian.

Kontrola czułości na kopii, CPU, każda zmiana osobno.

| Uszkodzenie | Test, który je wykrył |
|---|---|
| Brak przywrócenia RNG | `test_preview_preserves_shuffle` |
| Podgląd w trybie treningu | `test_preview_eval_and_modes` |
| Podgląd także po inicjalizacji | `test_initialized_resume_skips_preview` |
| Filtr pomija flagę warstwy | `test_clip_frozen_body_matches_torch[layer_flag]` |
| Wykrywanie NaN/Inf bez filtra mimo filtrowania przy przycinaniu | `test_frozen_nonfinite_does_not_affect_step` |
| Kolejność argumentów zamiast najpóźniejszej granicy | `test_combined_boundaries` (50 przypadków) |
| Brak błędu dla unfreeze_at przed freeze_until | `test_combined_boundaries` (20 przypadków) |

### Przegląd F4.8N-C — zamrażanie i FreezeManager

Zakres: `f1e28f9`, `5addb64`, `39861e6`. Kodu biblioteki nie zmieniono. Naprawy zgodne z D-126 i usuwają przyczyny. `requires_grad` jest właściwością mastera,
a `zero_grad` czyści każdy parametr z listy. FreezeManager jest callbackiem i stosuje polityki w `on_epoch_start` według numeru epoki. Cele pochodzą z mapy
`named_modules()` i `named_parameters()`. Diff testów w F4.8N to wyłącznie usunięte xfail. Wyrocznia F4.8 jest niezależna: pętla torch z `requires_grad=False`
w tych samych epokach, wagi i stan po każdej partii, tolerancje domyślne. Opisy commitów poprawnie podają przyczynę i rachunek: 0,1·(2+3+1) zamiast 0,1·1.

Sondy poza repo, `c6e2246 (clean)`, CPU float64 i GTX 1060 float32:
- **`requires_grad` w rdzeniu.** Sprawdzone przypadki:
  - `checkpoint` z W bez śledzenia: brak `W.grad`, gradienty b i x jak w torch, po ponownym włączeniu gradient wraca;
  - leniwa inicjalizacja w `checkpoint`;
  - Parameter utworzony w `no_grad()` śledzi gradient, setter działa;
  - `deepcopy` parametru i modułu daje niezależne flagi;
  - `Module.to()` CPU↔GPU zachowuje flagę, a `requires_grad` nie trafia do `vars`;
  - `load_state_dict` ze słownika i z NPZ ustawia `bool`, który steruje `backward`;
  - g w WeightNorm dziedziczy śledzenie przy tworzeniu, gradienty W i g są obecne zgodnie z flagą;
  - `autocast` float16 na GPU: kopia obliczeniowa dziedziczy flagę, gradient mastera ma float32.

  CPU 27/27, GPU 35/35.
- **Losowe harmonogramy, optymalizatory.** 47 konfiguracji wszystkich 23 optymalizatorów z F3.20–F3.22 (kolumny `OPTIMIZER_CASES`, `_ADAPTIVE_CASES`,
  `_CUSTOM_CASES`, `_STRUCTURED_CASES` i Muon), 4 ziarna po 8 kroków. Zamrożenie losowo na parametrze albo warstwie. Porównanie z torch (gradient `None` dla zamrożonych)
  i z drugą instancją, która dostaje tylko niezamrożone parametry (D-126). 0 rozbieżności na CPU i GTX 1060.
- **Losowe polityki w Trainer.** 8 optymalizatorów z odpowiednikiem w torch × 6 ziaren, 1–3 polityki na losowych celach (także `""`), 5 epok, niezależny odczyt D-126.
  Stan `frozen` w każdej epoce i wagi po każdej partii jak w torch. 0 rozbieżności na CPU i GTX 1060.
- **K-632.** Sequential z ModuleList, zagnieżdżony Module z Sequential i ModuleList, parametr modułu i WeightNorm. Wszystkie 32 nazwy są celami i zamrażają dokładnie
  parametry o tej ścieżce lub jej przedłużeniu (`0.W` także `0.W.norm.g`). Przy `freeze_until=1` odmrożenie w epoce 1.
- **Regularyzatory, LRFinder, GradsLogger.** L2 i MaxNorm w Trainer, z `body` zamrożonym przez FreezeManager i z `requires_grad=False`: `body` bez zmian, `head` jak w torch
  (różnica do 7e-9 w obu wariantach). Kary wag i projekcja pomijają zamrożone parametry (`nn/regularizers/base_regularizer.py:154`). GradsLogger zapisuje gradienty
  zamrożonych parametrów (istnieją według D-126) i pomija parametry bez gradientu. LRFinder kopiuje model głęboko, ale `_check_grad` liczy normę także z gradientów
  zamrożonych (K-635).
- **Przycinanie gradientu.** `clip_norm=0.05`, SGD: przy zamrożonym `body` `head.W` różni się od torch o 1,1e-2, a przy `requires_grad=False` zgadza się (4,7e-12). K-635.
- **Leniwe warstwy.** W modelu bez `initialize` (domyślnie w `examples/`) przy `add("body", freeze_until=2)` `body` trenuje się w epoce 0,
  a przy `add("body.W", freeze_until=2)` w epoce 0 pada `KeyError`. K-634.
- **Kilka argumentów w jednym `add`.** `unfreeze_at=2, freeze_from=4` nie zamraża od epoki 4, a `freeze_until=4, unfreeze_at=2` ignoruje `unfreeze_at`. Brak walidacji
  epok. K-636.

Kontrola czułości na kopii pakietu, CPU, każda zmiana osobno. Uruchomione pliki: `test_freezemanager`, `test_parameter`, `test_optimizers`, `test_stateful`,
`test_reparametrization` i `test_trainer_state`. Sprawdzono 7 zmian z promptu F4.8 (`zero_grad` w dwóch miejscach) i 14 własnych. Dotychczasowe testy nie wykrywały 5 z nich.
Po dopisaniu testów wszystkie zostały wykryte.

| Uszkodzenie | Wykrył |
|---|---|
| `requires_grad` zapisywane tylko w Parameter | `test_requires_grad_reads_master`, `test_requires_grad_controls_backward`, `test_loading_parameter_state_updates_master_and_future_compute` |
| `zero_grad` optymalizatora pomija zamrożone | `test_zero_grad_after_freeze`, `test_thaw_matches_torch`, `test_existing_moments_pause` i 2 inne |
| `Module.zero_grad` pomija zamrożone | `test_zero_grad_after_freeze` |
| `freeze_until` bez odmrożenia | `test_policy_boundaries`, `test_thaw_matches_torch`, `test_two_policies_by_name`, `test_resume_at_thaw_without_callback_state` |
| `<=` zamiast `<` | `test_policy_boundaries`, `test_first_update_excludes_frozen_gradients` i 3 inne |
| polityka w `on_epoch_end` | `test_thaw_matches_torch`, `test_resume_at_thaw_without_callback_state` |
| krok na zamrożonym parametrze | 8 testów, m.in. `test_frozen_parameters_skip_both_the_update_and_weight_decay` |
| FreezeManager zmienia też `requires_grad` | `test_freeze_preserves_tracking`, `test_thaw_matches_torch` |
| cele tylko z `named_modules` | `test_sequential_names`, `test_two_policies_by_name`, `test_unknown_name_lists_available_targets` |
| `unfreeze_at` lub `freeze_from` z `>` (dwie zmiany) | `test_policy_boundaries` i inne |
| odczyt stanu pomija `requires_grad` | `test_loading_parameter_state_updates_master_and_future_compute` |
| konstruktor nie ustawia flagi w `no_grad()` | `test_parameter_master_respects_requires_grad_inside_no_grad`, `test_bad_checkpoint_is_atomic` |
| `step()` bez epoki jak epoka 0 | `test_step_requires_epoch` |
| Lion pomija filtr zamrożenia | `test_adaptive_frozen_steps_leave_no_state`, `test_random_freeze_schedule` (nowy) |
| zamrożenie pomijane tylko przed utworzeniem stanu | `test_existing_moments_pause`, `test_random_freeze_schedule` (nowy) |
| Shampoo pomija filtr zamrożenia | `test_random_freeze_schedule` (nowy) |
| cel-parametr bez g z WeightNorm | `test_every_named_target_freezes_its_subtree` (nowy) |
| bez pustej nazwy modelu | `test_every_named_target_freezes_its_subtree`, `test_random_policies_follow_registration_order` (nowe) |
| polityki w odwrotnej kolejności | `test_random_policies_follow_registration_order` (nowy) |
| odmrożenie po `freeze_until` sprawdzane przed `freeze_from` | `test_freeze_until_then_freeze_from_in_one_policy` (nowy) |

Dopisane testy:
- `tests/nn/optim/test_optimizers.py::test_random_freeze_schedule`, 46 konfiguracji na CPU i z markerem `gpu`. 7 kroków, losowe zamrożenie na parametrze albo warstwie.
  Porównanie z torch (gradient `None`) i z drugą instancją bez zamrożonych parametrów, która dla Muon jest jedyną wyrocznią. Dane zamrożonych bez zmian,
  stan bitowo równy, `zero_grad` czyści wszystko.
- `tests/train/test_freezemanager.py`:
  - `test_every_named_target_freezes_its_subtree`: wszystkie nazwy zagnieżdżonego modelu;
  - `test_random_policies_follow_registration_order`: 40 losowych zestawów polityk wobec niezależnego odczytu D-126;
  - `test_freeze_until_then_freeze_from_in_one_policy`.

Uwagi drobne, bez K:
- `nn/normalization/weightnorm.py:55` — g kopiuje `requires_grad` W tylko przy tworzeniu. Późniejsza zmiana flagi W nie dociera do g, a w torch `weight_g` zawsze śledzi gradient.
  Zamiana na stałe `requires_grad=True` nie daje porażki. To zgodne z D-126, bo zamrażanie nie używa `requires_grad`, a cel `X.W` zamraża też `X.W.norm.g`.
- `train/freezemanager/freezemanager.py:73` — `KeyError` wypisuje wszystkie cele. W dużym modelu to setki nazw. Można skrócić listę przy okazji Z-155.

Bez zmian decyzji, poziomów modułów i pytań. Nowe K-634–K-636 i pilna Z-155. Właściciel przyjął Z-155 (D-134, zadanie F4.8a).

### F4.7c — urządzenie danych w InceptionScoreSplit

Etap T, CPU i GTX 1060, `80b1751 + uncommitted changes`. Na starym kodzie 4 passed, 24 xfailed (K-633), 0 failed.
W `test_split_uses_input_device` zawodzi 9 przypadków compute i 12 value, w `test_split_result_types` aktywne GPU,
w `test_split_mixed_batches` oba backendy. Po próbnej poprawce na kopii poza repo 28 passed.
Powrót do backend.xp tylko w _inception_score_split wykrywają wszystkie trzy testy (14 porażek),
tylko w konkatenacji value również wszystkie trzy (8 porażek, bez compute).

Etap N, CPU i GTX 1060, `a527e9b + uncommitted changes`. Wszystkie 28 nowych przypadków przechodzi.
Sonda argumentu log_softmax potwierdziła urządzenie logitów dla compute i CPU po połączeniu partii CuPy i NumPy.
Dla K-633 w float32 średnia wynosi 1,11733246 na CPU i 1,11733234 na GPU (rtol 1e-6), odchylenie 0.
Obie mutacje na kopii końcowej poprawki dały te same liczby porażek. Osobny CUPY_CACHE_DIR, bez poda.
W pliku brak testów slow. Bez zmian podpisów publicznych, nowych K, Q i Z.

### F4.7b — urządzenie danych w SSIM i mAP

Etap T, GTX 1060, `d8aca3d + uncommitted changes`. Nowe testy 1 passed, 9 xfailed (K-631), 0 failed.
`test_ssim_uses_input_device` porównuje compute i partie 1+2 z CPU i wzorem SciPy w float64.
K-631 nie podaje pikseli. Zastępcza rampa i jej przyciemniona kopia odtwarzają 0,6404315356813268 według SciPy.
Kontrola czułości na kopii poza repo z --runxfail:
- SSIM na starym kodzie i z samym filtrem poprawionym daje 9 porażek. Przy poprawionym tylko jądrze zawodzą 3 warianty NumPy.
- `test_map_numpy_with_active_gpu` wykrywa powrót do backend.xp w _mean_average_precision (TypeError).
- Sonda BLEU dla identycznych tokenów przy obu rozbieżnościach daje 1,0. InceptionScoreSplit ma K-633 (Z-154).

Etap N, CPU i GTX 1060, `3a560bf + uncommitted changes`. Oba pomocniki używają modułu obrazu.
Sonda potwierdziła zgodność dwuargumentowego wywołania _gaussian_kernel, sumę wag 1 oraz float64 na obu urządzeniach.
Dla rampy z testu przy obu ustawieniach backendu NumPy daje 0,6404315356765045, CuPy 0,640431535676509.
W obu plikach brak testów slow. Bez zmian publicznego API i nowych pytań.

### F4.8N — zamrażanie i gradienty (D-081, D-124, D-126)

Naprawy w `5addb64`. Usunięte xfaile F4.8 obejmowały 21 przypadków CPU i 4 GPU.
Wagi i stan SGD, SGDMomentum, Adam i AdamW po każdej partii zgadzają się z PyTorchem
na CPU i GTX 1060 (`6b83d0c + uncommitted changes`). Pierwszy krok SGD po odmrożeniu zmienia b o −0,1.
BatchNorm aktualizuje statystyki przy stałych wagach. Na CPU wznowienie AdamW z NPZ od epoki 2
z nowym callbackiem daje bitowo te same wagi co trening ciągły. Trainer już przekazuje numer epoki do callbacków.

Dodatkowa sonda CPU sprawdziła wszystkie 11 nazw w Sequential z ModuleList, w tym cały model i `0.1.W`,
przy powtórzonych i pominiętych epokach. Zbiór zamrożonych parametrów zgodny ze ścieżkami,
`requires_grad` bez zmian, brak wydruków. Odczyt stanu Parameter przywraca obie flagi.
Parameter, Module, optymalizatory i Trainer pozostają na L4. Z-153 zrealizowana. Bez nowych K, Q ani Z.

### F4.8 — testy zamrażania

Tylko testy. D-081, D-124 i D-126 bez zmian. K-590, K-591 i K-632 otwarte do F4.8N. Bez nowych Q.
CPU F4.8 15 passed i 21 xfailed. GTX 1060 float32, `45ebf10 + uncommitted changes`, 4 passed i 4 xfailed.
Na kopii poza repo po tymczasowym usunięciu trzech przyczyn wszystkie 44 przypadki przeszły z `--runxfail`
(36 CPU i 8 GTX 1060, `45ebf10 + uncommitted changes` z poprawkami na kopii).

- Ręczne freeze/unfreeze w Trainer daje wagi i stan zgodne z PyTorchem po każdej partii przez 4 epoki.
  SGDMomentum używa średniej wykładniczej, więc bufor i LR w porównaniu uwzględniają czynnik 1 − β.
  Osobny przebieg zamraża po pierwszej epoce i sprawdza istniejące momenty i lokalne liczniki.
- BatchNorm aktualizuje obie statystyki przy stałych W i b. Module.zero_grad czyści także wyłączone parametry.
  Jawne unfreeze_at obok freeze_until ujawnia K-591 mimo K-590. Przy gradientach 2, 3 i 1 oraz LR 0,1
  pierwszy krok zmniejsza b o 0,6 zamiast o 0,1.
- Brak on_train_start zasłania K-591. Po poprawkach na kopii nowy callback przy wznowieniu z NPZ od epoki 2
  daje bitowo te same wagi AdamW co ciągły trening.

Kontrola czułości na tej samej kopii, CPU, każda zmiana osobno.

| Zmiana | Testy wykrywające |
|---|---|
| Zapis requires_grad wyłącznie w Parameter | test_requires_grad_controls_backward |
| Pominięcie frozen w zero_grad optymalizatora lub Module (dwie zmiany) | test_zero_grad_after_freeze |
| Brak odmrożenia po freeze_until | test_policy_boundaries, test_resume_at_thaw_without_callback_state |
| Porównanie <= zamiast < | test_policy_boundaries |
| Polityka w on_epoch_end | test_thaw_matches_torch z callbackiem |
| Krok na zamrożonym parametrze | test_thaw_matches_torch, test_existing_moments_pause |

### F4.7a — agregacja metryk po partiach

Etap T, `782240e + uncommitted changes`, CPU i GTX 1060, cztery pliki. 149 passed, 25 xfailed (20 K-629 z BoxIoU, 5 K-630), 0 failed.
Na pierwotnym kodzie 25 porażek. Po próbnej naprawie poza repo 31 passed z --runxfail w wybranym zakresie.
Po 24 losowe zestawy na wariant, partie w obu kolejnościach. Wyrocznie Counter, LCS, PyTorch, scipy.linalg.sqrtm,
scipy.ndimage.gaussian_filter i wzór Salimansa. Trainer z kopiami wejść straty, 4+4+1 i walidacja 4+2.
Kontrola czułości na kopii poza repo (CPU, 11 porażek, 2 przypadki bez maski poprawne):
- `test_corpus_batches` wykrył średnią kar za zwięzłość partii i średnią wyników partii w obu ROUGE-L.
- `test_perplexity_batches` wykrył ważenie wierszami zamiast sumą maski dla obu kształtów.
- `test_image_batches` i `test_fid_large_mean` wykryły brak poprawki Chana, a `test_image_batches` i `test_ssim_variable_sizes` średnią SSIM partii.
- `test_inception_batches` wykrył marginalny rozkład klas z ostatniej partii.

Etap N, testy `d333983`, naprawa w kolejnym commicie. W testach zdjęto wyłącznie xfail.
Sondy `d333983 + uncommitted changes`, CPU i GTX 1060. FID, InceptionScore i Perplexity dla CuPy przy aktywnym CPU
i NumPy przy aktywnym GPU po podziale 1+5+3 zgodne z CPU float32 (rtol 1e-6), stan na CPU. SSIM z różnym urządzeniem danych i backendu ma K-631 (Z-152).
W przykładzie z `test_fid_large_mean` liczenie kowariancji z surowych momentów dało błąd względny FID 1,60e-6 przy tolerancji 1e-8.
Brak nowych Q.

### Przegląd F4.7-C — metryki w Trainer

Zakres: `ec97245`, `a4308a9`. Kodu biblioteki nie zmieniono. Implementacja zgodna z D-133 i promptem F4.7: osobna kopia metryki i `reset` na każdy przebieg
(epoka treningu, walidacja, każde `evaluate`), `update` w `no_grad()` na odłączonych predykcjach, `value` po ostatniej partii, te same liczby w historii, `on_epoch_end`
i na pasku, `evaluate` domyślnie `(loss, acc)`. Wyrocznia testów (sklearn na kopiach wejść straty) jest niezależna, tolerancja 1e-12 uzasadniona (te same liczby w float64).
Opisy commitów krótko, ale poprawnie podają przyczynę (F1 z połączonych liczników, nie ze średniej partii). Zakres bez nadmiarowych zmian, API zapisane w D-133.

Sondy poza repo, `a4308a9 (clean)`, CPU float64:
- **Wartości wobec sklearn.** 40 losowych konfiguracji: 5–39 próbek treningowych i 3–24 walidacyjnych, partie 2–8 z niepełną ostatnią, tasowanie, akumulacja 1–3,
  Dense–ReLU–Dropout, SGD i Adam, połowa bez walidacji, 3 epoki w jednym `train()`. F1 macro i weighted, Recall micro, Accuracy macro (balanced), Auroc macro, TopK(2),
  a co czwarta konfiguracja regresja (MSE, R2). 0 rozbieżności dla nazw i `val_` (bez walidacji `None`). Auroc macro przy klasie bez próbek różni się od sklearn
  na podzbiorze klas obecnych, bo klasa bez pozytywów ma AUC 0,0 (D-125, zero dla niezdefiniowanego ilorazu). Wobec Auroc na połączonych danych 0 rozbieżności.
- **Callbacki.** EarlyStopping(`val_f1`, max, `restore_best_weights`) przywraca model, którego `evaluate(...)["f1"]` równa się najlepszemu `val_f1`. ModelCheckpoint po metryce
  treningowej `f1` bez walidacji zapisuje najlepszą epokę, historia z `val_f1 = None` przechodzi przez `save`/`load` i CSV. EarlyStopping po `val_f1` bez walidacji
  ostrzega i nie zatrzymuje (D-124).
- **Izolacja i graf.** Ten sam obiekt F1 pod dwiema nazwami (macro i micro) z `evaluate(return_dict=True)` w `on_batch_end` daje te same liczby co dwa osobne obiekty.
  Obiekt podany przez użytkownika zostaje nietknięty. Tensory zapisane w stanie `InceptionScoreSplit` mają `requires_grad=False` i puste `_prev`.
  Loader bez `len` działa, `InceptionScoreSplit` i TopK zwracają liczby Pythona.

Kontrola czułości na kopii pakietu: 11 uszkodzeń. Dotychczasowe testy nie wykrywały 5, bo walidacja w `test_epoch_metrics` jest zdegenerowana (wszystkie `val_*` = 0,0),
etykiety `arange(n) % 3` mają równe liczności (weighted = macro), a każde `train()` ma jedną epokę. Po dopisaniu testu wykryte wszystkie.

| Uszkodzenie | Wykrył |
|---|---|
| jeden akumulator na całe `train()`, bez zerowania między epokami | `test_epoch_metrics_random_batches` (nowy) |
| bez kopii, wspólny obiekt metryki dla treningu i `evaluate` | `test_epoch_metrics_random_batches` (nowy) |
| weighted odczytywane jako macro | `test_epoch_metrics_random_batches` (nowy) |
| `evaluate` pomija niepełną ostatnią partię | `test_epoch_metrics_random_batches` (nowy) |
| kopia bez `reset`, stary stan szablonu przechodzi do epoki | `test_epoch_metrics_random_batches` (nowy) |
| bez `no_grad()` w `update`; bez `detach` | `test_epoch_metrics` |
| `update` tylko przy kroku optymalizatora | `test_epoch_metrics[2]` |
| pasek bez pól `val_` | `test_epoch_metrics` |
| `val_` z przebiegu treningowego | `test_epoch_metrics` i nowy test |
| zawsze pierwszy element krotki | `test_epoch_metrics` i nowy test |

Dopisany test `test_epoch_metrics_random_batches` (3 ziarna): 4 nierówno liczne klasy, partie 5+5+5+5+3 i walidacja 5+5+3, model Dense–ReLU–Dense z Adamem, 3 epoki w jednym
`train()`, jeden obiekt F1 pod nazwami macro i weighted z nieaktualnym stanem przed treningiem, `evaluate` w `on_batch_end`. Historia i końcowe `evaluate(return_dict=True)`
wobec sklearn (tolerancja 1e-12).

Uwagi drobne, bez K:
- `train/metrics/metric.py:72` — `copy` jest płytka. Metryki biblioteki w `reset` przypisują nowe listy i tablice, więc kopie są niezależne. Metryka użytkownika, która
  w `reset` czyści kontener w miejscu (`self.items.clear()`), dzieliłaby stan z szablonem i z kopią `evaluate`. Propozycja: zdanie w docstringu `Metric` albo `BaseMetric.reset`
  („reset musi przypisać nowe obiekty stanu”), przy okazji Z-151.
- `test_special_metric_inputs` z CorpusBLEU daje to samo przy średniej partii i na całym korpusie (wszystkie zdania identyczne), więc nie wykrywa K-629. Właściwy test należy do Z-151.

### F4.7 — metryki w Trainer

Testy `ec97245`, implementacja w następnym commicie. D-133 uzupełnia D-124 i D-125. Historia F4.3 przyjmuje dodatkowe liczby bez zmiany formatu.
Wyrocznia sklearn na kopiach wejść straty z tych samych partii (4+4+1 i walidacja 4+2), F1 macro i micro, Precision weighted, TopK(k=1).
Sprawdzone dwa train(), akumulacja 1 i 2, AMP, brak walidacji, odłączenie grafu, pasek, logs, EarlyStopping i wznowienie z ModelCheckpoint po val_f1.
Transformacje do mAP i CorpusBLEU sprawdzone na prostych przykładach. Sonda CPU na 10 ziarnach potwierdziła izolację evaluate z on_batch_end
i dwóch redukcji tego samego obiektu F1. GTX 1060, `ec97245 + uncommitted changes`, 16 nowych przypadków łącznie z CPU, dodatkowo 2 slow GPU trenera (27,88 s).
Pełne `pytest -m gpu` wymaga nowego poda. MCP dla `p4rmp0q6ggjqmq` zwraca EXITED. Bez zmian AMP.
Kontrola czułości na tymczasowej kopii metric.py poza repo. `test_epoch_metrics` z akumulacją 2 wykrył każde z trzech uszkodzeń
(reset przed każdą partią, zawsze micro zamiast wybranej redukcji, przekazanie predykcji bez detach).
Pozostały K-629 i K-630 (Z-151, osobne T+N zaakceptowane przez właściciela). Bez nowych Q.

### F4.6a — mAP, BoxIoU i CorpusBLEU

Etap T, `c9d8bc6 + uncommitted changes`, oba pliki na CPU i GTX 1060 razem 84 passed, 21 xfailed, 0 failed.
Na pierwotnym kodzie 21 porażek w nowych przypadkach. K-625 (9), K-626 (6), K-627 (4), K-628 (2).
Na kopii poza repo po samej poprawce K-625 w testach wejść 6 passed na CPU, 7 porażek na GTX 1060 z powodu K-626.
Wyrocznia VOC liczy pola zbiorami komórek jednostkowych i sumuje maksymalne precyzje od kolejnych TP (60 zestawów na urządzenie).
CorpusBLEU porównano ze wzorem dla 50 korpusów z remisami długości.

Etap N, `c943b46 + uncommitted changes`, CPU i GTX 1060. Oba pliki 105 passed (11,61 s), w tym 32 nowe przypadki.
W zakresie brak slow z gpu. Pełne `-m gpu` wymaga nowego poda (MCP `p4rmp0q6ggjqmq` EXITED). Bez nowych K i Q.
Naprawa w drugim commicie F4.6a bezpośrednio po `c943b46`. W testach usunięto tylko markery xfail.

Kontrola czułości na kopii poza repo na tej samej wersji i urządzeniach.

| Uszkodzenie | Testy, które je wykryły |
|---|---|
| eps w mianowniku IoU | `test_box_iou_exact` (oba), `test_map_inclusive_threshold` i `test_map_random_voc` (CPU) |
| .data także dla tablic | `test_map_inputs` (8 przypadków) |
| brak przeniesienia AP na CPU | `test_map_vector_on_cpu` (GPU, compute i updated) |
| najlepsze wolne GT zamiast VOC | `test_map_voc_duplicate` (oba) |
| dłuższa referencja przy remisie | `test_corpus_bleu_length_tie` (obie kolejności) i `test_corpus_bleu_random_ties` |
| dodatkowo backend.xp zamiast backendu danych | Sonda NumPy przy aktywnym GPU daje TypeError w xp.any zamiast AP [1]. Odwrotny układ z `test_map_uses_input_device` przepuszcza tę mutację (Z-150). |

### Przegląd F4.6N-C — metryki segmentacji, detekcji, tekstu i obrazu

Zakres: `e103868`, `63b43bb`, `e095f6e`. Kodu biblioteki nie zmieniono. Testy F4.6 porównują z niezależnymi wyroczniami (sklearn, torch, scipy, obliczenia ręczne),
tolerancje są uzasadnione. Diff testów w F4.6N to wyłącznie usunięte markery xfail. Naprawy usuwają przyczyny: liczniki TP, FP i FN masek sumowane po partiach (D-125),
C z szerokości logitów, `.data` tylko z `Tensor`, ślad pierwiastka przez symetryczną macierz `sqrt(R) G sqrt(R)`, promocja `float16` do `float32` i typów całkowitych do `float64`,
walidacja celów i `NaN`. Opisy commitów poprawnie podają matematykę. Zmiany mieszczą się w zakresie.

Sondy poza repo, `e095f6e (clean)`, CPU i GTX 1060 (float32):
- **FID przy D > N** (N od 3 do 40, D od 8 do 64, 18 zestawów). Wobec referencji `mpmath` z 50 cyframi, `tr sqrt` z wartości własnych `R·G`, błąd względny do 2,4e-8 na CPU
  i 8,8e-9 na GPU, tyle co `scipy.linalg.sqrtm` (część urojona do 4e-7). Wejścia float32 na GPU liczone w float64.
- **BLEU, CorpusBLEU, ROUGE-L, CorpusRougeL i wariant z wieloma referencjami.** 400 losowych prób (słowniki 3–10, n od 1 do 4, zdania 0–8 tokenów, także krótsze od n),
  tokeny `str`, `int`, tablice i `Tensor`. 7904 porównania z niezależnym wzorem (Counter, LCS rekurencyjnie), 0 rozbieżności. Wyjątek: remis długości referencji (K-628).
- **mAP**: 300 losowych zestawów (1–3 klasy, 1–3 obrazy, remisy wyników) wobec niezależnej definicji VOC (all-point, obwiednia precyzji), `compute` i `update`/`value` po obrazach.
  GPU 0 rozbieżności. CPU (float64) 46 rozbieżności, wszystkie z IoU równego progowi (K-627). Po wyzerowaniu eps w IoU 0 rozbieżności.
- **Klasyfikacja i regresja** (powtórzenie sondy F4.5N-C po K-619 i K-620). 2–7 klas, N 1–199, partie 1–64 z niepełną ostatnią, wyniki zaokrąglone do 0,1, wszystkie formaty D-125
  (także cele `Tensor` bez `dtype` dla wyników (N, C)), `update`/`value` i `__call__`. CPU 1770 porównań, GPU 708 (NumPy, CuPy, `Tensor`), 0 rozbieżności i 0 odrzuconych poprawnych wejść.
  `float16` w wynikach i celach, wyniki `bool` w rankingu działają. Regresja 640 porównań na urządzenie: sumy `float64` dla `int8`, `int16`, `uint8` i `bool`, `float32` dla `float16`.
- **IoU i Dice**: 120 losowych zestawów (logity z pustymi klasami końcowymi, multilabel, binarne, partie od 1 z niepełną ostatnią), `Tensor`, NumPy i CuPy wobec sklearn na całości.
  480 porównań na urządzenie, 0 rozbieżności, wektor klas zawsze `numpy.ndarray`.
- **GPU poza testami**: Perplexity (`Tensor` i CuPy) jak torch, BLEU, CorpusBLEU, ROUGE-L, IS i SSIM zwracają liczby Pythona.

Kontrola czułości na kopii pakietu: 41 uszkodzeń (16 z promptu F4.6 i 25 własnych). Dotychczasowe testy nie wykrywały 7, po dopisaniu testów wykryte wszystkie.
Dopisane testy (zielone na obecnym kodzie, 27 przypadków, w tym 7 `gpu`):

| Test | Wykrywane uszkodzenia |
|---|---|
| `test_invalid_target_values` (klasyfikacja i ranking) | cele niecałkowite akceptowane, brak walidacji celów multilabel w decyzjach i w rankingu |
| `test_soft_mask_targets` (CPU i gpu) | cele float masek progowane progiem predykcji zamiast 0,5 (docstring) |
| `test_fid_rank_deficient` (CPU i gpu) | brak obcięcia ujemnych wartości własnych w `_matrix_sqrt` albo w śladzie (`NaN` przy D > N) |
| `test_random_sentences` | n-gramy bez kolejności tokenów (BLEU), losowe zdania krótsze od n wobec wzoru |

Nowe błędy: K-627 (mAP zależy od typu przy IoU równym progowi), K-628 (CorpusBLEU zależy od kolejności referencji). Propozycja Z-149. Testy na te błędy nie są zacommitowane.

Drobne uwagi bez K:
- `mean_average_precision.py:10–16`: docstring mówi „match unused boxes”, co brzmi jak COCO (najlepsze wolne pudełko). Kod robi VOC: pudełko o największym IoU, a gdy jest już
  dopasowane, predykcja to FP. Przykład: dwa pudełka GT z równym IoU 0,818, pierwsze zajęte, kod daje AP 0,5, wariant COCO 1,0. Doprecyzować docstring w zadaniu Z-148.
- `utils.py:101–106`: etykiety masek spoza `[0, C)` (np. 255 jako „ignore” w VOC, ujemne) liczą się bez błędu jako FP klasy przewidzianej, bez FN. Tak samo liczy sklearn
  z `labels=range(C)`, ale klasyfikacja od K-620 zgłasza `ValueError`. D-125 tego nie rozstrzyga. Do decyzji przy F4.7 albo F8: walidacja albo `ignore_index`.
- `utils.py:114`: maski całkowite w predykcji liczą tylko wartość 1 (`p == 1`), a w celach każdą niezerową (`t != 0`). Zachowanie sprzed F4.6N, docstring opisuje tylko maski float.
- `corpus_bleu.py:91`: zerowa liczba trafień przy niezerowej liczbie n-gramów daje `log(0)` z ostrzeżeniem NumPy. Wynik 0,0 jest poprawny.
- `RougeL`, `CorpusRougeL`, `CorpusRougeLMultiRef`, `SSIM` i `InceptionScore` nie mają docstringów (AGENTS.md §6.2). Do uzupełnienia w F9.

### F4.6N — naprawa metryk (D-125, Z-146 i Z-147)

Kod `63b43bb`. Zamknięte K-023, K-585–K-587, K-619–K-624. K-593 pozostaje zamknięte. W testach usunięto tylko markery xfail.
Przed ich usunięciem `--runxfail` dało 4 passed dla mAP i 254 passed dla całego katalogu metryk na CPU.
Po usunięciu, `63b43bb + uncommitted changes` (katalogi tymczasowe pytest), CPU i GTX 1060 razem 319 passed (19,77 s).
W zakresie nie ma testów slow z gpu. Bez poda. Na GTX 1060 użyto zapisywalnego CUPY_CACHE_DIR.

- IoU i Dice współdzielą liczniki TP, FP i FN z redukcjami klasyfikacji. IoU ma mianownik TP + FP + FN, Dice 2 TP + FP + FN.
  Dla logitów zostaje pełne C. Regresja podnosi float16 do float32 przed odejmowaniem i potęgowaniem.
- Perplexity indeksuje wiersze liczbami całkowitymi, BLEU zachowuje tokeny w krotkach. FID liczy ślad przez wartości własne
  symetrycznej macierzy sqrt(R) G sqrt(R), bez przesunięcia widma. IS Split importuje ops, mAP wywołuje _box_iou.
- Sondy CPU i GTX 1060, `ffc945c + uncommitted changes`. IoU i Dice dla C = 1 i 4 w partiach 1, 4, 2 zgodne ze sklearn.
  FID float32 dla (64, 8) i (10, 32) wobec scipy.linalg.sqrtm, błąd bezwzględny poniżej 7e-7.
  MSE zachowuje sumy float64 dla int8, int16, uint8 i bool, float32 dla float16.
- Sonda mAP dla jednej idealnej detekcji i dwóch klas. Tensor w compute i update/value daje mAP ≈ 1 i AP [1, 0].
  Surowe tablice ujawniły dodatkowe K-625, a typ wektora AP na GPU K-626. Poza zakresem napraw, propozycja Z-148.
  Bez nowych pytań do właściciela.

### F4.6 — testy pozostałych metryk i Z-146

Bez zmian biblioteki, wcześniejszych testów, decyzji i pytań. Następne F4.6N, pilna Z-147. Wyniki nowych przypadków (passed / xfailed, 0 failed).
GPU w tej sekcji to GTX 1060, `9169622 + uncommitted changes`, osobny CUPY_CACHE_DIR.

| Grupa | CPU | GPU | Przyczyny xfail |
|---|---|---|---|
| Maski i BoxIoU | 10 / 7 | 10 / 7 | K-621–K-624 |
| mAP | 0 / 4 | — | K-023, K-593 już naprawione |
| Tekst | 18 / 8 | — | K-585, K-586 |
| Obraz | 10 / 6 | — | K-587, K-023 |
| Regresja | 8 / 8 | — | K-619 |
| Klasyfikacja | 4 / 42 | — | K-620 |

- VOC po sortowaniu ma FP, TP, TP i powtórzenie. Dla IoU 0,5 obwiednia podnosi pierwszą precyzję z 1/2 do 2/3.
  Przy 0,75 zostaje jedno trafienie z AP 1/4. Klasa z celem bez predykcji obniża mAP o połowę, klasa bez celu nie wchodzi do średniej.
  K-023 w mAP wymaga także prawidłowej obsługi surowych tablic przez `_box_iou` (K-622). Samo dodanie podkreślenia nie wystarczy.
- Perplexity ma `mask`, brak udokumentowanego `ignore_index`. SSIM bez docstringu, testy NCHW z domyślnym oknem 11, σ = 1,5 i zerami poza obrazem
  oraz RGB z oknem 5, σ = 0,8. BLEU wygładza zerową precyzję, CorpusBLEU przy braku n-gramów danego rzędu używa eps.
- Kopia poza repo z tymczasowymi poprawkami, `--runxfail` na wszystkich metrykach CPU i GPU razem 319 passed (11,07 s).
  Promocję w K-619 stosować do typu zmiennoprzecinkowego po rozpoznaniu wejść całkowitych. Bezwarunkowe dodanie float32 do result_type
  zmienia uint8 na float32 i psuje `test_regression_unsigned` dla RMSE i R². W K-620 podpowiedź `dtype=int` dotyczy także rankingu.
- Kontrola czułości na kopiach poza repo, osobne przebiegi CPU z `--runxfail`. Wszystkie poniższe uszkodzenia wykryte.

| Uszkodzenie | Test |
|---|---|
| Wyzerowanie przecięcia tła w IoU | `test_masks` (logits, absent) |
| AP bez obwiedni precyzji | `test_map` (0,5, obie ścieżki) |
| Brak kary długości lub ponowne użycie tego samego wystąpienia w referencji | `test_bleu` |
| Suma liczności po referencjach, ponowne użycie trafień lub pominięcie nakładających się bigramów | `test_corpus_clipping` |
| Zwracanie sekwencji LCS zamiast długości | `test_rouge_l` (12 przypadków) |
| Symetryzacja iloczynu kowariancji bez eps | `test_fid` |
| Odwrotny KL w IS i osobno w IS Split | `test_inception` |
| Jednorodne okno SSIM | `test_ssim` (szum i przesunięcie) |
| Sumy w float16 | `test_half_regression` |
| Tylko górna granica klas | `test_negative_label_target`, `test_invalid_class` (negative) |
| Brak walidacji binarnej | `test_invalid_class` (binary, column, implicit) |

### Przegląd F4.5N-C — metryki klasyfikacji i regresji

Zakres: `0b1f61c`, `42baeeb`, `2640ef6`. Kodu biblioteki nie zmieniono. Naprawy są poprawne matematycznie i zgodne z D-125: statystyki wystarczające
(TP, FP i FN z rozszerzaniem klas, sumy po kolumnach, R² ze scalaniem sum odchyleń wzorem Chana), progi po grupach remisów w AUROC i average precision.
Diff testów w F4.5N to wyłącznie usunięte markery xfail (i nieużywany pomocnik `_xfail`). Opis commita poprawnie podaje przyczyny i wzory. Zmiany mieszczą się w zakresie.

Sondy poza repo, `2640ef6 (clean)`:
- **Losowe dane wobec sklearn.** 2–7 klas, klasy bez próbek w celach i predykcjach, N 1–199, partie 1–64 z niepełną ostatnią, wyniki bez remisów, zaokrąglone
  do 0,1 i stałe. Wszystkie formaty D-125 dla Accuracy, Precision, Recall, F1 (`update`/`value` i `__call__`), TopK (k = 1–3), AUROC i AUPRC (binarne, (N, 1),
  wieloklasowe z etykietami, multilabel) oraz MSE, MAE, RMSE i R² dla (N,) i (N, D). Klasa bez próbek w rankingu porównana z konwencją 0,0 z D-125.
  CPU: NumPy 150 prób, `Tensor` 60, tensory CPU przy aktywnym GPU 60. GTX 1060 (float32): CuPy 60, `Tensor` na GPU 60. Brak rozbieżności.
- **Stan.** Po `update` z `Tensor` GPU z grafem stan każdej z 11 metryk zawiera tylko `numpy.ndarray` i liczby Pythona, a po `del` i `gc.collect()` wejście nie żyje (słaba referencja).
  Ranking trzyma kopie wyników, więc zmiana bufora wejścia po `update` nie zmienia wyniku.
- **Nowe błędy:** K-619 (`float16` w regresji daje `inf`) i K-620 (cele spoza zakresu klas giną bez błędu, także etykiety w `Tensor` bez `dtype`). Propozycja Z-146.

Kontrola czułości na kopii pakietu: 29 uszkodzeń (7 z promptu F4.5 i 22 własne), po dopisaniu testów wykryte wszystkie.
Dotychczasowe testy nie wykrywały 9 z nich (8 na CPU, 1 na GPU). Dopisane testy (27 przypadków CPU i 14 GPU, zielone na obecnym kodzie):

| Test | Wykrywane uszkodzenia |
|---|---|
| `test_absent_target_class` | Accuracy macro po wszystkich klasach zamiast obecnych w celach (balanced accuracy) |
| `test_top_k_ties` (CPU i gpu) | remis rozstrzygany na rzecz mniejszego indeksu (sklearn i docstring: większy) |
| `test_ranking_undefined_class` | klasa bez próbek w AUROC daje 0,5 zamiast 0,0 (D-125) |
| `test_ranking_snapshot` | ranking bez kopii wejścia (widok na bufor użytkownika) |
| `test_classification_state_on_cpu`, `test_regression_state_on_cpu` (gpu) | stan na GPU (sumy regresji bez `to_device`, liczniki klas jako CuPy) |
| `test_r2_constant_targets` | R² stałej kolumny celu zawsze 0 (sklearn: 1,0 przy dokładnej predykcji) |
| `test_regression_unsigned` | brak promocji typów całkowitych bez znaku przed odejmowaniem |
| `test_update_result_and_empty_value` (klasyfikacja i regresja) | `update` zwraca wynik narastający zamiast wyniku partii, `value()` przed pierwszym `update` inne niż 0,0 |

Drobne uwagi bez K:
- Docstringi klas metryk są jednym zwięzłym akapitem, bez sekcji argumentów i zwracanych wartości (AGENTS.md §6.2). AUROC i AUPRC nie podają wzoru, `BaseMetric`
  nie opisuje haków `_statistics`, `_merge` i `_result`. Do uzupełnienia przy F4.6N albo F9.
- `basemetric.py:56`: `_statistics = None` stoi w środku klasy, między `update` a `_merge`. Dla czytelnika strony lepiej przenieść atrybut na początek klasy.
- Pusta partia w gałęzi etykiet daje niejasny `ValueError` z `labels.max()` (`utils.py:27`). W praktyce DataLoader nie tworzy pustych partii.

### F4.5N — metryki klasyfikacji i regresji (D-125, Z-145)

- Kod `42baeeb`. BaseMetric wywołuje reset przy tworzeniu. Metryki decyzji łączą TP, FP i FN z rozszerzaniem klas,
  TopK trafienia i liczność, regresja sumy po kolumnach (R² także średnią i sumę kwadratów odchyleń z poprawką między partiami).
  Ranking przechowuje kopie wyników i celów na CPU. Grupy remisów wyznaczają progi dla AUROC i average precision.
- Wszystkie próby na GTX 1060 i CPU z `ceb11b3 + uncommitted changes`. Po naprawie wejść, przed zdjęciem markerów,
  `--runxfail` w tests/train/metrics dał CPU 76 passed / 26 failed, GPU 28 / 6. Pozostały K-581, K-612–K-615 i K-618.
  Na GPU AP 7/24 zamiast 5/6. Po poprawkach CPU 102 passed, na GPU cofnięto wymuszenie float64 dla wejść float32
  (zaokrąglenia MAE i RMSE), następnie GPU 34 passed. W testach usunięto tylko xfail. W zakresie brak slow GPU.
- Dodatkowa sonda NumPy i CuPy ze sklearn (seed 451, 2–7 klas, remisy, partie 1/10/24/2) zgodna dla decyzji,
  rankingu, TopK (k=2 dla C>2) i regresji wielowyjściowej. K-593 do sprawdzenia w F4.6, po inicjalizacji BaseMetric
  pierwszy update MeanAveragePrecision na pustych listach daje count=1. Bez zmian w tej klasie.
- Ruff w utils.py nadal wskazuje K-023 (ops i box_iou), do F4.6. Dwa zip mają jawne strict=False zgodnie z Z-005.
  Bez nowych K, Q ani Z.

### F4.4b — stan kontenerów (D-123, K-608, Z-142)

Etap N. Wszystkie 24 nowe przypadki przeszły. Na GTX 1060 (`1344d87 + uncommitted changes`)
przerwano pierwszy przebieg przy 98% i próbę diagnostyczną w metrykach F4.5 po zatrzymaniu postępu.
Z osobnym CUPY_CACHE_DIR metryki dały 6 passed, 28 xfailed (22,97 s), a pełny szybki przebieg GPU
zakończył się poprawnie (wyniki w tabeli). W pliku zakresu nie ma testów slow GPU.

`ModuleList` przy odczycie uwzględnia też pola domyślnie równe None (`base_lr`, `weight_decay`).
Kontenery zachowują liczniki i numeryczne ścieżki dzieci. Próba z plikiem NPZ zapisanym na kodzie
`1344d87` przed naprawą (Sequential → ModuleList → Dense i Dropout) przy strict=True odtworzyła wagi
i tryby dzieci, zachowała eval obu kontenerów i bieżące base_lr, zwróciła dwie puste listy.
Bez zmian D-124, nowych K, Q ani Z. Następne zadanie pozostaje F4.5N.

Etap T (`1344d87`) na CPU. W `test_module_state.py` 240 passed, 20 xfailed strict (K-608), 0 failed.
Z 24 nowych przypadków przechodzą odczyt starego stanu i obsługa nadmiarowego klucza (po 2).
Kontrola czułości na kopii poza repo z tymczasową poprawką dała 24 passed bez markerów.

| Wariant | Testy z prefiksem `test_container_` | Porażki |
|---|---|---|
| Kod sprzed naprawy | mode_round_trip, trainer_mode, sequential_paths, layer_settings | 20 |
| Zapis training bez odczytu | mode_round_trip, trainer_mode | 18 |
| Odczyt training bez zapisu | mode_round_trip, trainer_mode, sequential_paths | 19 |
| Obowiązkowe training przy strict=True | legacy_state | 2 |

### F4.5 — testy klasyfikacji i regresji (D-125)

- Wyrocznia sklearn na tych samych danych. Dla binarnych decyzji z celami (N,) sprawdzamy obie klasy, dla binarnego rankingu jeden wynik klasy dodatniej.
  Multilabel Accuracy liczy zgodność elementów, średnią kolumn i średnią ważoną liczbą dodatnich celów. Docstring `_binary_auprc` mówi o average precision.
- CPU w zakresie klasyfikacja 11 passed / 67 xfailed, regresja 1 / 23. GTX 1060 (`b31adc8 + uncommitted changes`) odpowiednio 4 / 18 i 2 / 10.
  Pierwszy przebieg bez markerów zatrzymany po powtórzeniu z osobnym CUPY_CACHE_DIR. K-581 obejmuje również wyniki Tensor w MAE i RMSE
  oraz brak rozszerzenia wektora klas po naprawie K-582. K-583 obejmuje też Accuracy (broadcasting), płaskie wyniki rankingowe i brak argmax.
- Kopia poza repo, tymczasowe poprawki i `--runxfail` na CPU 102 passed. Po samej zamianie trapz na trapezoid nadal K-613.
  Po rozpakowaniu Tensor MSE i MAE zgodne, RMSE nadal K-614. Po poprawieniu max pozostają K-617 oraz błąd dodawania wektorów (2,) i (4,).
- Kontrola czułości na kopii (część wad już obecna w bibliotece). Średnią partii wykryły `test_regression_batches[MSE]`, `test_batches[Accuracy]`
  i `test_top_k[batches-2]`. W `test_classification` F1 ze średnich P i R wykrył F1_score-multilabel, brak argmax Precision-scores,
  próg >= i wagi z predykcji Accuracy-multilabel. Wartość 1 przy zerowym mianowniku wykrył `test_missing_class[Accuracy]`,
  stałą liczbę klas z pierwszej partii `test_new_class[Accuracy]`.
- Bez zmian biblioteki, decyzji i pytań. Nowe K-611–K-618, pilna Z-145.

### F4.4a — metryki NaN i dokładność gradient_check (D-132)

Etap N. Usunięto tylko markery xfail K-609 i K-610. CPU `test_callbacks.py` 106 passed.
Docstringi opisują skutki wyjątku, czas życia best i best_weights, próg zaokrągleń oraz gradient X.
Bez nowych K, Q ani Z.

Etap T, CPU, `809912b + uncommitted changes`. W `test_callbacks.py` 83 passed, 23 xfailed (K-609 × 21, K-610 × 2), 0 failed.
Z 60 nowych przypadków 37 przechodzi przed naprawą. Na kopii poza repo z tymczasową poprawką przechodzą wszystkie.
Wyrocznia porównuje wynik z każdym wcześniejszym wynikiem poza NaN. Dla MLP tanh z CrossEntropy (eps=0)
PyTorch potwierdza stratę i gradienty wszystkich parametrów przed wywołaniem gradient_check.

| Test | Wykryte uszkodzenia (liczba porażek) |
|---|---|
| `test_early_stopping_nan` | stary kod (16), pominięcie NaN (24), NaN jako poprawa (28), reset licznika przy NaN (24), inf jak NaN (4) |
| `test_checkpoint_nan` | stary kod (4), zapis przy NaN (8), inf jak NaN (2) |
| `test_nan_loss_after_skipped_batch` | stary kod przy odrzuceniu pierwszej partii (1) |
| `test_gradient_check_roundoff` | stary kod (2), próg bez wartości bezwzględnej straty (1 przy L ≈ 5000) |
| `test_gradient_check_wrong_backward` | próg × 1000 (1 przy skali straty 1e-7) |
| `test_gradient_check_float32` | eps typu parametru (1) |

### Przegląd F4.4N-C — callbacki i gradient_check

Zakres: `af8e0ab`, `1543ab5`, `f793773`. Kodu biblioteki nie zmieniono. Zdarzenia, zatrzymanie, EarlyStopping i ModelCheckpoint są zgodne z D-124,
z wyjątkiem metryki `NaN` (K-609). `gradient_check` liczy poprawne różnice centralne, ale przy domyślnej tolerancji odrzuca część poprawnych modeli (K-610).
Diff testów w F4.4N to wyłącznie usunięte markery xfail. Wyrocznie są niezależne, a opis commita poprawnie podaje przyczyny i wzór.

Sondy poza repo, `f793773 (clean)`:
- **Losowe sekwencje** wobec własnej implementacji D-124 (oba tryby, `patience` 0–3, `min_delta`, brakująca metryka, akumulacja 1–3, obie kolejności callbacków,
  metryki zadane albo z treningu, `BatchNorm` i Adam). CPU 374 przebiegi bez różnic. GTX 1060 z AMP 102 przebiegi.
  W 86 przebiegach (108 odrzuconych grup) różnic nie było, a 16 z metryką `NaN` pominięto w porównaniu (K-609).
- **Wyjątek w epoce (D-069).** Po błędzie w hooku, loaderze albo walidacji nie ma `on_epoch_end` tej epoki ani `on_train_end`. Historia i `trained_epochs`
  obejmują tylko ukończone epoki, a następne `train()` zaczyna od `on_train_start`. Wyjątek w `on_epoch_end` zostawia tę epokę jako ukończoną.
- **Pamięć przy wyłączonym `gc`**, CPU i GTX 1060 z AMP, akumulacja 1–3. Żaden wynik ani strata nie przeżywa `train()`. Najlepszy stan nie zawiera obiektów `Tensor`,
  gradientów ani widoków i nie dzieli pamięci z wagami.
- **Przykłady.** `01_mlp_mnist.py` (2 epoki) i `03_char_gpt.py` (30 kroków) na CPU dają te same wyniki na `e559d42` i `f793773`.
  Na GTX 1060 z AMP kończą się `02_cnn_cifar10.py` (1 epoka) i `03_char_gpt.py` (30 kroków). Dotychczasowe testy hooków przechodzą.

Kontrola czułości na kopii pakietu: 32 uszkodzenia, po dopisaniu testów wykryte wszystkie. Dotychczasowe testy nie wykrywały 16 z nich (15 na CPU, 1 na GPU).
Dopisane testy w `tests/train/test_callbacks.py` (14 przypadków CPU i 5 GPU, zielone na obecnym kodzie):

| Test | Wykrywane uszkodzenia |
|---|---|
| `test_exception_skips_end_events` | `on_train_end` albo `on_epoch_end` po wyjątku |
| `test_early_stopping_restarts_for_each_train` | brak resetu w `on_train_start`, `stopped_epoch` liczone od 1 |
| `test_best_state_has_buffers_but_no_graph` | przywrócenie wag bez statystyk `BatchNorm`, wyniki partii trzymane przez trenera |
| `test_checkpoint_resumes_training` | zapis samego modelu zamiast stanu trenera, `ModelCheckpoint.load` bez wag albo z liczbą kroków |
| `test_best_snapshot_keeps_dropout_stream` (gpu) | `trainer.state_dict()` w EarlyStopping (D13) |
| `test_callbacks_with_rejected_amp_steps` (gpu) | bez osobnego uszkodzenia: zatrzymanie, przywrócenie i zapis przy odrzuconych krokach AMP |
| `test_gradient_check_restores_mixed_modes` | brak `eval()`, jeden tryb dla wszystkich modułów, waga nieprzywrócona po wyjątku |
| `test_gradient_check_skips_untracked_parameters` | sprawdzanie parametru z `requires_grad=False` |
| `test_gradient_check_rejects_invalid_options`, `test_checkpoint_rejects_invalid_period` | brak walidacji argumentów |

Tabela F4.4 przypisuje wykrycie zapisu stanu trenera testowi `test_dropout_early_stopping`. Na obecnym kodzie to nieprawda: test ma `restore_best_weights=False`,
więc nie dochodzi do kopii stanu. Lukę zamyka `test_best_snapshot_keeps_dropout_stream`.

Drobne uwagi bez K (docstringi do uzupełnienia w F4.4a):
- `callback.py:24–25` i `Trainer.train` nie mówią, że po wyjątku `on_train_end` nie jest wywoływane. EarlyStopping nie przywraca wtedy wag (zostają w `best_weights`).
- `model_checkpoint.py:33,47`: `best` nie jest zerowane między `train()` ani zapisywane w pliku. Po wznowieniu w nowym procesie pierwsza epoka nadpisuje lepszy plik.
- `gradient_check.py:39` zostawia gradient w `X`, jeśli `X` ma `requires_grad=True`. D-124 wymaga przywrócenia tylko stanu modelu.

### F4.4N — callbacki i gradient_check (D-124)

Naprawy `1543ab5`. Usunięto tylko markery xfail F4.4 (36 przypadków CPU i 2 GPU).
Dotychczasowe hooki przeszły z dodatkowymi polami rekordu epoki. Osobne próby CPU potwierdziły
odczyt przez ModelCheckpoint.load oraz odtworzenie wag, gradientów i różnych trybów modułów
po wyjątku w różnicach centralnych. Tryby są zachowywane osobno ze względu na otwarte K-608 (Z-142).
Bez nowych K, Q ani Z.

### F4.4 — testy callbacków (D-124)

40 nowych przypadków. Na CPU poprawnie odrzucane są dwa błędne mode. K-286 zatrzymuje 6 przypadków trenera,
1 klasy bazowej, 16 EarlyStopping, 4 bez metryki, 5 ModelCheckpoint oraz 2 GPU. K-589 zatrzymuje 4 przypadki
Dense i Conv2D (poprawny gradient i backward średniej × 1,1, kontrola przez numeric_grad). Wszystkie xfail są strict.
Zgodnie z test_hook_order i zatrzymaniem po epoce 2 indeks w zdarzeniach zaczyna się od 0, w historii od 1.
Pozostałe pola on_epoch_end muszą być identyczne z rekordem. Bez zmian decyzji i pytań.

Kopia poza repo, CPU i GTX 1060, `e559d42 + uncommitted changes` z tymczasową implementacją D-124.
Przy zapisie trenera 40 passed z --runxfail, przy zapisie samego modelu 7 passed z selekcji checkpoint.
Sam odczyt stanu po eval nie przywrócił trybu kontenera (K-608). Po zachowaniu trybów osobno kontrola czułości wykryła każdą zmianę.

| Uszkodzenie | Test | Liczba porażek |
|---|---|---|
| Callback przed hookiem / bez trenera / poprzedni rekord | test_callback_events | 4 / 4 / 4 |
| Sprawdzenie flagi przed końcem epoki / brak resetu | test_callback_stop_training | 2 / 2 |
| Licznik od 1 / pominięte min_delta / przywrócenie tylko przy zatrzymaniu | test_early_stopping | 4 / 7 / 2 |
| Zapis zawsze mimo save_best_only | test_checkpoint | 2 |
| Różnica jednostronna / pozostawiona perturbacja wagi | test_gradient_check | 2 / 4 |
| Zapis stanu trenera przy poprawie w EarlyStopping (D13) | test_dropout_early_stopping | 1 |

### F4.3a — zaległe ziarno CuPy (K-605)

T, CPU i GTX 1060, `d460a2e + uncommitted changes`. Kontrola czułości na kopii poza repo.
Na obecnym kodzie i przy zastosowaniu ziarna przed odtworzeniem `SEED` zawodzą `test_cpu_rng_restore_on_gpu`
(permutacja i szum względem CuPy z ziarnem 123) oraz `test_cpu_checkpoint_resumes_shuffle_and_noise_on_gpu`
(dwa wznowienia z ziarnami 5 i 6). Wywołanie `_apply_pending_seed` także na CPU wykrywa
`test_cpu_rng_restore_defers_cupy`, a pozostawienie flagi True na GPU wykrywa `test_cpu_rng_restore_on_gpu`.
Przed naprawą 1 passed i 2 xfailed (strict, K-605). Na kopii z poprawką wszystkie trzy przechodzą.

### Przegląd F4.3-C — sesja 4 i całe zadanie (zapis i wznowienie treningu)

Wszystkie sesje planu są odhaczone, więc przegląd objął sesję 4 (`d0e1cf1`, `b034347`, `63671bc`, `84591e0`, `8c067b7`, `a02f642`, `49f02aa`)
i kryterium ukończenia z §1 planu. Kodu biblioteki nie zmieniono. `Trainer.state_dict` i `load_state_dict` są zgodne z D9 i D12–D15.
Jeden `_StateLoad` sprawdza model, optymalizator, głowice, karę, liczniki, historię, opcje, `GradientProcessor`, skaler i RNG przed pierwszym zapisem.
Flagę epoki zeruje `finally` po `history.add`, więc `on_epoch_end` może zapisywać. K-600, K-603 i K-604 są naprawione zgodnie z D16–D18.
Odstępstwa (`_checked_rng_state`, `_training_scope`, `_plan_training_state`, `_checked_history`, 12 próbek po 3, globalne L2) są w §7 planu.
Zmiany nie wychodzą poza plan. Kontrola wartości `gradient_options` i skalera jest szersza niż D15, ale się z nim zgadza.
Opisy commitów podają przyczynę K-604 i powód kontroli przed zapisem. Kryterium §1 jest spełnione na CPU i GTX 1060. Wyjątkiem jest wznowienie CPU → GPU
z tasowaniem albo szumem gradientu (K-605). Pełnego `pytest -m gpu` na RTX 4090 nadal brak: pod `p4rmp0q6ggjqmq` ma w MCP stan EXITED (D-090).

Sondy poza repo, `49f02aa (clean)`. Każde wznowienie szło w nowym procesie przez `lunarlearn.save` i `lunarlearn.load`, a każdy plik czytał `np.load(allow_pickle=False)`
bez wpisów `object`:
- **Losowe konfiguracje.** Do wyboru 26 wariantów 23 optymalizatorów (Ranger21 z EMA i bez, Shampoo w obu `graft`, Sophia G i H) i 11 wariantów schedulera:
  brak, epokowy, Noam, OneCycleLR, ReduceLROnPlateau, GradualWarmup z metrycznym, `lr_scale` warstwy i parametru, AdaS, `keep_prob` cosinusowy i metryczny.
  Do tego `Dropout`, tasowanie, akumulacja 1–3 przy 3 lub 4 partiach, clipping, szum, L2 i AMP z przepełnieniem przed zapisem. Zapis po losowej epoce 1–3 z 4.
  CPU float64: 99/99 bitowo równe przebiegowi bez przerwy, także stan optymalizatora po nazwach, historia, liczniki i skaler.
  GTX 1060 float32 (wzorzec: przebieg, który zapisał i trenował dalej, D13): 45/45 w tolerancji, około połowy z AMP. GPU → CPU 25/25 i CPU → GPU 25/25 bez `Dropout`,
  tasowania i szumu. Stan po odczycie leży na urządzeniu celu.
- **Plik.** Stan trenera z GPU z AMP (Shampoo, Sophia H) i drzewo z tablicami NumPy i CuPy float16, float32, float64, complex64, complex128, int8–int64,
  uint8, uint32, uint64 i bool (także 0-d i skalary NumPy) wracają z typem i wartością, a po odczycie nie ma tablic CuPy.
- **Stan niezgodny z trenerem przez plik.** Inna szerokość, zamienione i dodatkowe warstwy, brak lub nadmiar optymalizatora warstwy, inna klasa optymalizatora
  (także SGD wobec Adama), brak lub nadmiar głowic, brak lub nadmiar kary, brak `global_scheduler`, leniwy model bez forwardu, obcy `_type` i stan samego modelu
  dają błąd ze ścieżką (`model.0.W.master_data`, `model.0`, `model.0.optimizer`, `optimizer._type`, `deep_supervision`, `regularizer`, `optimizer.state.0.W`
  z podpowiedzią o forwardzie). Trener i stan RNG zostają bez zmian. `global_scheduler` głowic wznawia się dokładnie.
- **CPU → GPU z losowaniem CuPy (K-605).** Plik z CPU ma `cupy_seed_pending=True`. Po odczycie w procesie już na GPU pierwsze tasowanie zależy
  od wcześniejszego ziarna procesu docelowego (dwa procesy z ziarnem 5 i 6 dały różne permutacje), a maska `Dropout` jest równa.

Kontrola czułości na kopii pakietu (`tests/train/test_trainer_state.py`, `tests/nn/deepsupervision`, `tests/train/gradient_processor`, `tests/core/backend`,
`tests/test_backend_guard.py`; GPU na GTX 1060). Wykryte przez testy sesji 14/19: nieprzywrócona historia przy `None`, pominięte głowice, pominięta kara,
kontrola RNG dopiero w zapisie, ignorowany nadmiarowy klucz opcji, nieprzywrócone EMA albo wariancja normy, flaga epoki niezerowana po wyjątku albo nieustawiana,
brak kontroli schedulera bez właściciela, brak kontroli wartości skalera, nieprzywrócony skaler (CPU w nowym procesie i GPU z AMP), brak ponownego
ziarna CuPy przy zapisie i jego pominięcie przy odczycie (GPU). Przed przeglądem niewykryte: (1) `SEED` i flaga zaległego ziarna nieprzywrócone przez
`_set_rng_state`, (2) brak kontroli wartości `gradient_options`, (3) brak kontroli `_type` trenera, (4) historia dzieli rekordy ze słownikiem stanu
(bez `deepcopy`), (5) brak kontroli `trained_epochs` i `trained_steps`. Dopisane testy (commit `F4.3-C`), na obecnym kodzie zielone:
- `test_bad_training_field_is_atomic` (`_type`, ujemne i ułamkowe epoki, logiczne kroki, `accumulation_steps=0`, tekst w `clip_norm`, liczba w `centralize`) wykrywa (2), (3) i (5);
- `test_load_restores_rng_snapshot` wykrywa (1);
- `test_loaded_history_does_not_share_the_snapshot` wykrywa (4).

Drobne uwagi bez K:
- `Trainer.state_dict()` po użyciu CuPy losuje i ustawia nowe ziarno przy każdym wywołaniu, także do samego podglądu stanu (D13, docstring). Sonda przeglądu
  wpadła w to przy sprawdzaniu urządzeń po odczycie (21/25 różnic na GPU do czasu poprawki sondy). Dotyczy ModelCheckpoint i EarlyStopping w F4.4 (Z-140).
- Brak `global_scheduler` w celu daje komunikat „initialize the module first” (`nn/module.py:182`, F4.1N), a chodzi o brak schedulera. Błąd i atomowość są poprawne.
- Zły `nan_inf_policy` w pliku zgłasza konstruktor `GradientProcessor` bez prefiksu `gradient_options.`. Trener zostaje bez zmian.
- Commit `49f02aa` ma w tytule K bez K-604 (nazwa z kroku 12 planu), a w `Fixes` K-604 jest.

### F4.3-E — sesja 4 zakończona po rewizji P

- Rewizja `d4290f8`, K-604 `84591e0`, Trainer `8c067b7`, testy `a02f642`. Wspólne F4.1 i F4.2 (CPU i GTX 1060, także slow) po 661 passed przed wznowieniem (`5f8ebf9 (clean)`) i po krokach 9a, 10, 11 i 12 (odpowiednio `d4290f8`, `84591e0`, `8c067b7`, `a02f642` + uncommitted changes).
- Krok 9a 17 CPU, krok 10 230 CPU. Krok 11 38 szybkich CPU, 1 slow w nowym procesie CPU i 6 GPU na GTX 1060 (`8c067b7 + uncommitted changes`). CPU float64 dokładnie, GPU float32 w tolerancji, historia bez czasu. Pełne wyniki w tabeli §1. Zapisany pod `p4rmp0q6ggjqmq` ma w MCP stan EXITED. Do pełnego `pytest -m gpu` na RTX 4090 potrzebny jest nowy pod (D-090). Nie uruchamiano zadań zdalnych.
- Kontrola czułości na kopiach poza repo. Usunięcie filtra loss_fn wykrył `test_auxiliary_checkpoint_keeps_destination_loss`. W `test_cpu_resume` brak RNG wykrył shuffle, brak trained_steps wykrył step, brak optimizer_steps i podmianę słownika opcji wykrył noise, brak historii wykrył metric. Przedwczesny zapis modelu wykrył `test_bad_checkpoint_is_atomic[moment]`. Na GTX 1060 (`8c067b7 + uncommitted changes`, osobne kopie) `test_gpu_resume[amp]` wykrył brak odtworzenia skalera, a `test_gpu_resume[shuffle]` brak ponownego ziarna CuPy.

### F4.3-E — sesja 4 do punktu stopu po kroku 9

- GTX 1060, testy F4.1 i F4.2 razem z CPU i slow, bez sieci. Przed sesją `84d469c (clean)` 643 passed, po 8a `84d469c + uncommitted changes` 643, po 8b `d0e1cf1 + uncommitted changes` 661, po 9 `b034347 + uncommitted changes` 661.
- 8a `d0e1cf1` (K-600). Optymalizatory, trener i warstwy 1939 CPU, optymalizatory i trener 131 szybkich na GTX 1060 (`84d469c + uncommitted changes`). Na kopii poza repo wymuszenie tablicy dla każdego celu wykrył `test_keep_prob_strict_resume`.
- 8b `b034347` (K-603). NN i core 7084 CPU, moduł 16 szybkich na GTX 1060 (`d0e1cf1 + uncommitted changes`). Na kopii `test_invalid_setting_is_atomic` wykrył konwersję dopiero przy zapisie, pominięcie kontroli samodzielnego parametru, ścieżkę `setting` i brak kontroli rodzaju dtype.
- 9 `63671bc`. Backend, strażnik i GradientProcessor 180 CPU. Dodatkowa próba NPZ na CPU i GTX 1060 (`63671bc (clean)`, osobny cache CuPy) odtworzyła identyczne losowania, licznik i statystyki z typem EMA float32. Nowe `GradientProcessor.state_dict()` i `load_state_dict(state)` zachowują optimizer_steps, grad_norm_ema i grad_norm_var.
- Punkt stopu §5 przed implementacją Trainera. K-604 wymaga rewizji P. Pełne `-m gpu` na RTX 4090 wymaga nowego poda, zapisany `p4rmp0q6ggjqmq` ma w MCP stan EXITED. Brak zdalnych przebiegów.

### Przegląd F4.3-C — sesja 3 (pola ustawień, samodzielny parametr i plik NPZ)

Przegląd `3bc2302`, `cbc0ff8`, `51dfa93` i `3fe5262` (kroki 6a–8 planu). Kodu biblioteki nie zmieniono. Naprawy K-601 i K-602 są zgodne z D17 i Z-135.
Samodzielny parametr sprawdza normalizację, regularyzator, optymalizator i scheduler w jednym `_StateLoad` przed zapisem. Tablica 0-d pola ustawień
przyjmuje postać bieżącej wartości. Scheduler odrzuca ułamkowe i logiczne liczniki. Żadne pole całkowite schedulera nie zmienia typu w treningu.
Plik spełnia D10 i D11. Odstępstwa (leniwy eksport `loggers`, nazwy zastępcze dla `file` i `allow_pickle`, odczyt po pełnej nazwie wpisu ZIP)
są w §7 planu. Zmiany nie wychodzą poza plan. Opisy commitów wyjaśniają przyczynę K-601 i K-602. `Trainer`, AMP w treningu i akumulacja należą do sesji 4.

Sondy poza repo, `3fe5262 (clean)`, CPU i GTX 1060:
- **Losowe konfiguracje przez plik.** Sonda z przeglądu sesji 2. Zapis przez `lunarlearn.save` i odczyt przez `lunarlearn.load` w nowym procesie, oba
  z kontrolą braku tablic `object`. Plik zawiera też stan RNG NumPy (krotka) i skalera AMP. CPU float64: 40/40 bitowo równe przebiegowi bez przerwy.
  GPU float32: 15/15 w tolerancji. Między urządzeniami bez tasowania i `Dropout`, ale z harmonogramami `lr_scale`: GPU → CPU 20/20 i CPU → GPU 20/20,
  bez awarii (K-602 naprawione) i bez różnic wartości. W 10 przebiegach różni się tylko reprezentacja pól 0-d schedulera (`float` wobec tablicy float32),
  jak w przeglądzie sesji 2. Harmonogram `keep_prob` (K-600) i `Trainer` z AMP i akumulacją sprawdzi sesja 4.
- **Plik.** Tablice CuPy float16, float32, float64, complex64, complex128, int8–int64, uint8, uint64 i bool, tablice 0-d, transponowane, Fortran i puste,
  skalary NumPy (także `np.str_` i NaN), `-0.0`, liczby większe niż int64, Unicode, pusty klucz i słowniki z kluczem tagu obok innych kluczy wracają
  z typem i kształtem. `np.load(allow_pickle=False)` czyta wszystkie wpisy. Namedtuple wraca jako zwykła krotka (D11 nie przewiduje namedtuple, a stan
  biblioteki ich nie zawiera).
- **Stan niezgodny z modelem przez plik.** Inna szerokość, zamienione warstwy, dodatkowa warstwa, brak przypiętego optymalizatora, inna klasa
  optymalizatora, brak schedulera i zły kształt momentu dają błąd ze ścieżką (`0.W.master_data`, `state.0.W.m`, `1`, `1.W.optimizer`, `_type`, `scheduler`).
  Każde nieudane wywołanie zostawia model i optymalizator bez zmian.
- **Pola ustawień.** Tablica 0-d w stanie przy bieżącej tablicy n-d albo tekst 0-d przy bieżącej tablicy dają w samodzielnym i modułowym odczycie
  parametru błąd dopiero w fazie zapisu, z nadpisanym `0.W` i ścieżką `'setting'` (K-603).

Kontrola czułości na kopii pakietu (`tests/utils`, `test_module_state.py`, `test_parameter.py`, `test_scheduler_state.py`, `test_optimizer_state.py`,
`tests/nn/regularizers`, `tests/nn/normalization`; GPU na GTX 1060). Wykryte przez testy sesji 26/29 (21 na CPU, 5 tylko na GPU): normalizacja i regularyzator samodzielnego parametru
w fazie zapisu, wyłączona kontrola liczby całkowitej i `bool`, brak obsługi kolizji nazw, odczyt po skróconej nazwie, plik tymczasowy po błędzie, zapis
w miejscu, liczba zespolona jako lista, tagi zastrzeżone, `version`, `format`, tablica `object`, skalar jako tablica 0-d i odwrotnie, klucz inny niż `str`,
zapis z pickle, skalar NumPy jako liczba Pythona, krotka jako lista, rzutowanie kopii na float64, brak wpisu tablicy. Tylko na GPU: brak konwersji pola
ustawień parametru i warstwy, brak rzutowania typu i urządzenia pola, pole skalarne zostawione jako tablica. Przed przeglądem niewykryte
w domyślnym `pytest`: (1)–(4) te same uszkodzenia pól ustawień na CPU, bo K-602 sprawdza tylko test `gpu`; (5) samodzielny odczyt uruchamia kontrolę
tylko przy `optimizer` lub `scheduler` w stanie; (6) kara w stanie parametru bez kary jest pomijana; (7) `load` z `allow_pickle=True`.
Dopisane testy (commit `F4.3-C`):
- `test_zero_dim_setting_takes_destination_form` (CPU, pole liczbowe i tablicowe) wykrywa (1)–(4);
- `test_standalone_penalty_without_other_attachments` (regularyzator i normalizacja, kara nieprzypięta i uszkodzona) wykrywa (5) i (6);
- `test_load_rejects_pickled_entries` wykrywa (7).

Drobne uwagi bez K:
- Na Linuksie (pod) `NamedTemporaryFile` tworzy plik z prawami 0600, a `os.replace` je zachowuje, więc plik stanu jest czytelny tylko dla właściciela
  (`torch.save` daje 0644). Na Windows bez znaczenia.
- `_StateLoad.fields`: bieżąca tablica 0-d pola ustawień warstwy i `float` w stanie dają tablicę (`restore`), a w parametrze `float` (`_restore_setting`).
  Obie postacie działają w kroku optymalizatora.

### F4.3-E — stan w pliku NPZ, sesja 3

Kroki 6a–6b (`3bc2302`, `cbc0ff8`) wdrażają Z-135. Samodzielny parametr sprawdza wszystkie przypięte obiekty przed zapisem,
a pola ustawień zapisane jako tablice 0-d przyjmują postać wartości docelowej. Scheduler odrzuca ułamkowe i logiczne liczniki.
Kroki 7–8 (`51dfa93` i testy) wdrażają D-123 pkt 2. Zapis do pliku tymczasowego i `os.replace` chronią poprzedni plik.
Przy kluczach `x` i `x.npy` odczyt używa pełnych nazw wpisów ZIP. Tryb ewaluacji w CNN sprawdzono na warstwach,
bo `Sequential` zapisuje dzieci i ich liczbę. Adam, Shampoo i Ranger21 po odczycie i trzech kolejnych krokach mają na CPU
identyczne wagi i stan jak bez przerwy. K-601 i K-602 naprawione, formalne zamknięcie w kroku 12. Brak nowych K, Q i Z.

**Weryfikacja** (CPU i GTX 1060, 0 failed i 0 xfailed w końcowych przebiegach)
- F4.1 i F4.2 z §4 planu, razem z GPU i slow, przed sesją `1fd4d97 (clean)` 608 passed.
- 6a, `1fd4d97 + uncommitted changes` 608 passed, dodatkowo szybkie `tests/nn tests/core` 7053 passed.
- 6b, `3bc2302 + uncommitted changes` z testami schedulera 717 passed. Zapis nowego kernela CuPy wymagał dostępu do cache poza piaskownicą.
- 7, `cbc0ff8 + uncommitted changes` 616 passed, testy importów 61 passed. Sam import lunarlearn udostępnia save/load bez importu core.
- 8, `51dfa93 + uncommitted changes` 636 passed, w tym 20 testów pliku (18 CPU, 2 GPU). W samym zakresie brak slow GPU.
  Pełne szybkie przebiegi i dodatkowe slow w tabeli powyżej.

**Kontrola czułości na kopii poza repo** (GTX 1060 i CPU, wersje jak przy krokach 6b i 8). Wykryte 9/9.
- `test_lr_scale_resume` wykrył osobno brak konwersji ustawienia parametru i warstwy (GPU → CPU).
- `test_standalone_penalty_atomicity[regularizer]` wykrył sprawdzanie kary dopiero przy zapisie.
- `test_scheduler_epoch_requires_integer[1.5]` wykrył brak kontroli liczby całkowitej.
- `test_tree` wykrył osobno zapis z włączonym pickle, skalar NumPy jako float i krotkę jako listę.
- `test_device_transfer[cpu]` wykrył rzutowanie float32 na float64 przy kopiowaniu z GPU.
- `test_atomic_replace` wykrył pominięcie `os.replace`.

### Przegląd F4.3-C — sesja 2 (przypięty optymalizator i schedulery)

Przegląd `eaf6a35`, `f264d6b` i `adfc3d5` (kroki 4–6 planu). Kodu biblioteki nie zmieniono. Naprawy są zgodne z D7 i D8. Scheduler jest sprawdzany
w fazie kontroli `_StateLoad`: klasa, klucze względem bieżącego `state_dict()`, liczby, kształty i rekurencyjnie `after_scheduler`. Tak samo
sprawdzany jest optymalizator przypięty do warstwy (`owner=module`) i do parametru (`Parameter._plan_attachments`). Tablice schedulera
dostają urządzenie i typ bieżącej wartości (K-599). Odstępstwa (uzupełnienie `best` w kontroli, wspólny `_plan_attachments`) są w §7 planu.
Zmiany nie wychodzą poza plan. Opisy commitów wyjaśniają przyczynę K-595 i K-599. Plik, `Trainer`, AMP i akumulacja należą do sesji 3–4.

Sondy poza repo, `adfc3d5 (clean)`, CPU i GTX 1060:
- **Losowe konfiguracje.** Zapis i odczyt w osobnych procesach. Losowane: optymalizator globalny (26 wariantów rejestru
  `test_optimizer_state.py`), optymalizator warstwy z własnym schedulerem, optymalizator parametru, scheduler optymalizatora (22 klasy oraz
  `GradualWarmup` z CosineAnnealing, ReduceLROnPlateau albo AdaS w środku), schedulery `lr_scale` warstwy i parametru, `Dropout` i tasowanie.
  Kroki przez `SchedulerManager` w kolejności `Trainer`, zapis po losowej epoce 1–3 z 4. CPU float64: 40/40 bitowo równe przebiegowi bez przerwy.
  GPU float32: 15/15 w tolerancji (`cupy.random.seed` przy zapisie i odczycie). Między urządzeniami bez tasowania i `Dropout` (NumPy i cuRAND
  losują inaczej): bez harmonogramów `lr_scale` 24/24, a z nimi 16/16 bez różnic wartości. Różni się tylko reprezentacja pól pochodnych schedulera
  (`min_value`, `after_scheduler.initial_value`): NumPy daje skalar `np.float32`, który `state_dict` zapisuje jako `float`, a CuPy tablicę 0-d.
  Pierwsza seria ze schedulerem metrycznym na `lr_scale` dała awarię GPU → CPU (K-602). Każda konfiguracja z harmonogramem `keep_prob` dała `KeyError` (K-600).
- **Stan niezgodny z modelem.** Optymalizator albo scheduler warstwy i parametru obecny tylko w stanie albo tylko w modelu daje przy `strict=True`
  `KeyError` ze ścieżką (`1.optimizer`, `1.scheduler`, `1.W.optimizer`), a przy `strict=False` zwraca ją w `missing` lub `unexpected`.
  Zamienione warstwy dają `ValueError` ze ścieżką `state.0.W.m`. Scheduler obecny tylko w stanie albo tylko w optymalizatorze daje `KeyError`.
  Wspólny scheduler dwóch parametrów z różnymi kopiami daje „Conflicting shared state” z obiema ścieżkami. Obiekty się nie zmieniają.
  `GradualWarmup` z ReduceLROnPlateau w środku po zapisie w rozgrzewce i po niej (epoki 1, 2, 3, 5) jest bitowo równy przebiegowi bez przerwy.
- **Zawartość stanu (punkt 2, przed sesją 3).** `model.state_dict()` i `optimizer.state_dict(model)` z 26 optymalizatorami × 30 schedulerami
  (globalny, przy warstwie i przy parametrze) na CPU i GPU zawierają tylko liście z D11. Są to `None`, `bool`, `int`, `float`, `str`, listy,
  słowniki o kluczach `str`, tablice float32 i float64 oraz skalary `np.float64`. Nie ma obiektów ani tablic `object`, więc sesja 3 nie trafi
  tu na punkt stopu.
- **Samodzielny parametr.** Zły `regularizer` obok poprawnego `optimizer` albo `scheduler` daje błąd po ich zapisie (K-601).

Kontrola czułości na kopii pakietu (testy z zakresu oraz `test_schedulers.py`, `test_optimizer_state.py` i `test_parameter.py`, GPU na GTX 1060).
Wykryte przez testy sesji: odczyt optymalizatora warstwy i przypiętych do parametru w fazie zapisu, pominięcie `owner`, brak `check_copy` ustawień
i schedulera, pomijanie nieznanych kluczy schedulera, brak `current_value` w zapisie i w odczycie, brak transferu tablic (tylko GPU), wyłączona
kontrola kształtu i `_type`, scheduler parametru poza planem, zagnieżdżony i globalny scheduler wczytany w fazie zapisu, brak `optimizer` i `scheduler`
w kluczach wymaganych parametru (15/19). Przed przeglądem niewykryte: (1) tablice schedulera bez rzutowania na typ celu, (2) samodzielny
`Parameter.load_state_dict` po cichu pomija `optimizer` lub `scheduler`, gdy parametr ich nie ma, (3) tekst przyjęty w polu `bool` schedulera
oraz (4) pominięcie `after_value` w `GradualWarmup`. (4) jest niewykrywalne, bo zagnieżdżony scheduler ustawia ten sam cel własnym `current_value`.
Dopisane testy (commit `F4.3-C`):
- `test_scheduler_arrays_take_destination_dtype` (22 klasy, stan float64 do schedulera float32) wykrywa (1) w 29 przypadkach;
- `test_standalone_parameter_rejects_unattached_state` (optymalizator i scheduler) wykrywa (2);
- `test_scheduler_flag_rejects_text` (`finished` GradualWarmup) wykrywa (3).
Sonda losowa na kopii wykryła pominięcie `owner` (9/12). Brak `current_value` w odczycie przeszedł 12/12, bo przy celach z sondy pole jest
nadmiarowe: `learning_rate` odtwarzają ustawienia optymalizatora, a `lr_scale` `_state_fields`. Wykrywa to `test_metric_target_resume`.

Drobne uwagi bez K:
- `BaseScheduler._checked_value` przyjmuje dowolną liczbę rzeczywistą w polu całkowitym (`epoch=1.5`, `milestone=2.5`). Optymalizator sprawdza liczniki
  przez `_counter`. Propozycja w Z-135.
- D2 nie zapisuje momentum, bo OneCycleLR ustawia je przed każdym krokiem. To zachodzi w kolejności `Trainer` (scheduler krokowy przed aktualizacją,
  `trainer.py:184–185`). W pętli ręcznej z kolejnością PyTorcha (`scheduler.step()` po `optimizer.step()`) pierwszy krok po wznowieniu używa momentum
  z konstruktora. Warto to dopisać w docstringu `OneCycleLR`.

### F4.3-E — stan przypiętych optymalizatorów i schedulerów, sesja 2

Kroki 4–6. `eaf6a35` sprawdza klasę, pola i kształty schedulera, również wewnątrz GradualWarmup, i przenosi
tablice przed zapisem (K-599, Z-134). `f264d6b` dołącza stan optymalizatora i schedulera warstwy lub parametru
do kontroli całego modelu (K-595). Samodzielny parametr nadal przyjmuje stan częściowy. Testy obejmują
oba tryby strict, wznowienie Adama przy parametrze, warstwie i dwóch warstwach ze wspólnym optymalizatorem,
konflikty kopii, wszystkie 22 schedulery i przeniesienie stanu Adama z CosineAnnealing w obie strony bez
wstępnej konwersji. Poziomy bez zmian. Brak nowych K, Q i Z. Formalne zamknięcie K w kroku 12.

**Weryfikacja** (GTX 1060, 0 failed i 0 xfailed poza celowymi uszkodzeniami)
- Przed sesją `296b84f (clean)` F4.1 i F4.2 z §4 planu 574 passed na CPU i GPU razem, łącznie ze slow.
- Krok 4, `296b84f + uncommitted changes`, te same testy oraz `tests/nn/optim` i `tests/train` 1686 passed.
- Krok 5, `eaf6a35 + uncommitted changes`, szybkie `tests/nn tests/core tests/utils` 6953 passed oraz
  pozostałe 123 przypadki F4.1 i F4.2 (slow lub GPU) passed.
- Krok 6, `f264d6b + uncommitted changes`, F4.1 i F4.2 oraz nowy plik schedulerów 674 passed (CPU i GPU).
  Zmienione pliki mają 274 przypadki CPU i 12 GPU (osobne `-m gpu` 12 passed). W samym zakresie brak slow GPU.
  Dodatkowy przebieg slow 7 passed (4 CPU optymalizatorów oraz `test_overfit_one_batch` na CPU i GTX 1060 bez AMP i na GTX 1060 z AMP).

**Kontrola czułości** poza repo (`f264d6b + uncommitted changes`, GPU na GTX 1060). Wykryto 6/6 uszkodzeń.
- `test_attached_validation` wykrył odczyt optymalizatora dopiero przy zapisie, również w dodatkowym wariancie
  z poprawną ścieżką błędu, ale nadpisaniem `0.W` w obu trybach strict.
- `test_attached_adam_resume[layer]` wykrył brak właściciela, a `test_shared_optimizer_conflict` brak `check_copy` ustawień.
- `test_scheduler_validation` wykrył pomijanie nieznanych kluczy we wszystkich 30 wariantach.
- `test_metric_target_resume` wykrył brak `current_value` dla obu schedulerów metrycznych i obu rodzajów celu.
- `test_scheduler_device_resume` wykrył brak transferu tablic w obie strony CPU ↔ GPU.

### Przegląd F4.3-C — sesja 1 (stan optymalizatorów po nazwach)

Przegląd `341cdf9`, `c0b463c` i `1185824` (kroki 1–3 planu). Kodu biblioteki nie zmieniono. Krok 1 przenosi inicjalizację bez zmiany wzorów.
Jedyna różnica to wybór `xp` z urządzenia parametru zamiast `backend.xp`, opisana w §7 planu. Odstępstwa kroków 2 i 3 (podpowiedź w `_StateLoad.finish`,
skalar NumPy dla wzorca 0-d, dodatkowy test CPU → GPU) też są w §7. Zmiany nie wychodzą poza plan. Opisy commitów wyjaśniają przyczynę K-272.
Punkty promptu dotyczące pliku, `Trainer`, AMP i `Dropout` należą do sesji 3–4. Sprawdzono je tylko na poziomie optymalizatora.

Sondy poza repo, `1185824 (clean)`, CPU i GTX 1060:
- **Pola poza `state`.** Dla 23 klas (oraz Ranger21 bez EMA, Shampoo z `graft="adam"`, Sophia H) `step()` zmienia tylko `t` i `step_counter`.
  Oba są w `_saved_fields`.
- **Losowe konfiguracje.** Losowano optymalizator (`k` Lookahead 2–4, `update_freq` Shampoo 1–3, tryby Sophii i EMA) × scheduler w `optimizer.scheduler`
  (brak, CosineAnnealing, OneCycleLR, CyclicLR, ExponentialDecay, WarmRestartsCosineAnnealing, krokowane jak w `Trainer`) × `lr_scale` warstwy
  × 1–6 kroków przed zapisem i 1–5 po nim. CPU float64: 300/300 bitowo równe przebiegowi bez przerwy. Nowy proces (stan przez `.npz` z koderem
  poza repo, odczyt z `allow_pickle=False`): 25/25 bitowo równe. GPU → GPU i CPU → GPU (float32): po 80/80 w tolerancji. GPU → CPU ze stanem
  przekazanym bez `cupy.asnumpy`: 31/80 porażek, wszystkie z CosineAnnealing albo ExponentialDecay. Scheduler zostawia `initial_value` jako `cupy.ndarray`
  (K-599). Optymalizator przenosi swoje tablice poprawnie.
- **Stan niezgodny z modelem.** Zamienione warstwy dają `ValueError` ze ścieżką `state.0.W.m` i oboma kształtami. Model zagnieżdżony daje `KeyError`
  z wszystkimi nieznanymi ścieżkami. Inna klasa oraz SGD ↔ Adam dają `ValueError` dla `_type`. W żadnym przypadku stan modelu ani optymalizatora
  się nie zmienia. Dodatkowa warstwa w modelu docelowym nie daje błędu (D5: parametr bez wpisu traci stan). Tę niezgodność wykrywa odczyt modelu.
- **Optymalizator przypięty.** Przy parametrze stan wczytuje się poprawnie. Optymalizator warstwy z niepustymi buforami daje przy `model.load_state_dict`
  `ValueError` („Parameter state requires a model”) w fazie zapisu, a `0.W` jest już nadpisane. Przed sesją 1 taki odczyt kończył się bez błędu z odłączonym
  stanem (K-272). To nadal K-595, naprawa w kroku 5 sesji 2.

Kontrola czułości na kopii pakietu (`tests/nn/optim/test_optimizer_state.py`). Wykryte: zachowanie stanu parametru bez wpisu, zakres bez warstw
nietrenowalnych, pominięcie `t`, wyzerowanie `prev_grad` Adana, `step` parametru i skalarnego `h` Sophii, uzupełnianie brakujących buforów wzorcem,
pomijanie nieznanych nazw oraz brak rzutowania typu (tylko GTX 1060). Przed przeglądem niewykryte: (1) odczyt nadpisujący wolne wagi Lookahead bieżącymi
wagami w Ranger i Ranger21, bo zapis po 3 krokach przy `k=3` wypada na synchronizacji, gdy `slow` równa się wagom; (2) pominięcie schedulera w zapisie
i (3) w odczycie, bo żaden test nie ma `optimizer.scheduler`. Dopisane testy (commit `F4.3-C`):
- `test_resume_between_lookahead_syncs` (Ranger, Ranger21 z EMA i bez niej, `k=2`, zapis między synchronizacjami) wykrywa (1);
- `test_resume_with_attached_scheduler` (Adam z CosineAnnealing, OneCycleLR i ReduceLROnPlateau, nowy optymalizator z innym `learning_rate`)
  wykrywa (2) we wszystkich trzech wariantach, a (3) w wariantach epokowym i metrycznym.

Uwaga dla sesji 3 (D11): `np.float64` dziedziczy po `float`. Koder musi sprawdzać skalar NumPy przed `float`, inaczej `ema_norm` AdaNorm na CPU
wraca jako `float`, a `_load_entry` go odrzuca („Expected a real array”). Tak zawiódł pierwszy koder sondy. Test 1 kroku 8 (skalary NumPy z typem) to wykryje.

### F4.3-E — stan optymalizatorów po nazwach, sesja 1

Kroki 1–3. `341cdf9` wydziela inicjalizację w 22 klasach ze stanem. `c0b463c` wiąże momenty, liczniki i pozostałe
bufory z parametrami nowego modelu (K-272). SGD nie ma buforów. Testy w `tests/nn/optim/test_optimizer_state.py`
porównują 3 kroki + odczyt + 3 kroki z 6 krokami bez zapisu dla 23 klas, w tym po dwa warianty Ranger21,
Shampoo i Sophii. Wagi i stan są identyczne na CPU float64, a GPU → GPU i GPU → CPU mieszczą się w tolerancjach
float32. Po odczycie Adam i SGDMomentum zgadzają się też z `torch.optim`. K-595 pozostaje w sesji 2.
Do tego czasu odczyt optymalizatora warstwy z niepustymi buforami wymaga przekazania właściciela, którego
`_StateLoad.restore` jeszcze nie przekazuje. Scheduler nadal jest wczytywany w fazie zapisu. Brak nowych K, Q i Z.

**Weryfikacja** (lokalne GPU to GTX 1060, wszędzie 0 failed i 0 xfailed poza celowymi uszkodzeniami)
- F4.1 i F4.2 z §4 planu, CPU i GPU razem (`-m "not network"`), po 574 passed przed sesją (`7ffdac6 (clean)`)
  i po każdym kroku (kolejno `7ffdac6 + uncommitted changes`, `341cdf9 + uncommitted changes`, `c0b463c + uncommitted changes`).
- Krok 1, `tests/nn/optim` i `tests/core/test_stateful.py` 691 passed. Krok 2, `tests/nn` i `tests/core` 6865 passed.
- Krok 3, `c0b463c + uncommitted changes`, nowy plik 51 passed na CPU i 53 na GTX 1060.
  `slow` optymalizatorów na CPU 4 passed (4,57 s). W samym `nn/optim` brak `slow` z `gpu`, dodatkowo na GTX 1060
  `test_overfit_one_batch` z Adamem bez AMP i z AMP 2 passed (7,39 s). Pełne szybkie przebiegi w tabeli powyżej, po jednym wątku OpenBLAS, MKL i OpenMP.

**Kontrola czułości** na kopii poza repo (`c0b463c + uncommitted changes`), wykryto 8/8 uszkodzeń
- `test_resume_matches_uninterrupted[Ranger]` wykrył osobno brak zapisu `step_counter` i brak `slow` w `_init_state`.
- `test_adabound_uses_original_rate_after_schedule` wykrył brak zapisu `initial_lr`.
- `test_snapshot_and_loaded_arrays_are_independent` wykrył brak kopii tablic przy zapisie i osobno przy odczycie.
- `test_load_moves_buffers_to_parameter_device` wykrył pominięcie transferu na GTX 1060.
- `test_invalid_state_is_atomic` wykrył brak kontroli kształtu `state.1.b.m` i osobno zmianę LR przed odrzuceniem nadmiarowego pola.

### F4.2 — stan kar, historia, serializacja i gradienty

Testy `4edbf71`, naprawa w kolejnym commicie F4.2. K-574 i część K-595 dotycząca kar zamknięte.
`_StateLoad` sprawdza karę i wyłącza ją z późniejszego odczytu parametru, więc nie wymagało to edycji Parameter.
Optymalizator i scheduler parametru nadal wymagają kontroli w F4.3. K-234, K-588 i nowe K-596–K-598 naprawione.
W GradsLogger licznik obejmuje tylko partie z gradientem danego parametru. Globalny stosunek to średnia
stosunków po parametrach i partiach z gradientem. Brak nowych Q i Z.

Dodatkowa sonda CPU po naprawie potwierdziła odczyt 40 losowych kompozytów (także odrzucenie skróconej listy)
i 30 historii JSON i CSV z losowymi brakami metryk, w tym pustej historii.

**Przed naprawą**

Cztery pliki bez slow, CPU i GTX 1060 razem (`5b80bcf + uncommitted changes`) 327 passed, 20 xfailed, 0 failed.
Na kopii poza repo z tymczasowymi poprawkami kontrola czułości wykryła wszystkie zmiany.
- `test_nested_penalty_state` wykrył pominięcie λ składowej.
- `test_penalty_load_is_atomic` wykrył walidację w fazie zapisu dla parametru i warstwy (12/12 elementów 0.W zmienionych).
- `test_csv_new_columns` wykrył nagłówek z pierwszego rekordu i zero zamiast pustego pola.
- `test_complex_scalar` wykrył utratę części urojonej.
- `test_gradient_statistics` wykrył gradient poprzedniego kroku i normę zamiast średniej.

K-574 zasłania K-595 w obu trybach strict. Testy odczytu historii obejmują dwa wywołania train i walidację w drugim.
Dla trzech partii stosunek norm parametru w epoce jest trzykrotnie zawyżony na CPU i GTX 1060
(`5b80bcf + uncommitted changes`), pozostałe 10 z 12 statystyk zgadza się z NumPy.

### F4.1a — odłożone klucze po pierwszym forwardzie

Testy `83b1821` w `tests/nn/test_module_state.py` na CPU dały 96 passed, 80 xfailed (K-594), 0 failed.
Oba tryby używanego `dec_pos_encoding` w Transformerze już wywoływały `initialize` i przeszły wszystkie 16 przypadków.
12 testów flag `is_initialized()` i 3 testy wag Dense, _Affine i LSTM również przeszły.

Kontrola czułości na kopii poza repo. Z próbną poprawką przeszło 111 nowych przypadków.
`test_extra_forward_state` wykrył odkładanie każdego obcego klucza jak przed naprawą (80 porażek),
sprawdzanie tylko w `initialize` (40 przed forwardem), brak prefiksu (24 przed forwardem w trybie ścisłym)
i ponowny zapis klucza po forwardzie (24 przed forwardem w trybie częściowym).

Po naprawie w `BaseLayer` ścisły odczyt zgłasza pełną ścieżkę, a przy błędzie odłożonym kolejna próba
zgłasza ten sam błąd bez zmiany `state_dict()`. Częściowy odczyt po forwardzie raportuje nadmiarowe klucze.
Po odczycie przed forwardem stan po pierwszym wywołaniu nie zawiera tych kluczy, a wynik odpowiada źródłu.
Poziomy bez zmian. Brak nowych K, Q i Z. K-595 pozostaje poza zakresem.

### Przegląd F4.1N-C — odczyt stanu modułów

Przegląd `d42946a`, `b96e601` i `13995c9`. Kodu biblioteki nie zmieniono. Diff testów F4.1N to zdjęte markery xfail i sześć zmian Z-131
przyjętych przez właściciela. Naprawy usuwają przyczyny, a opis commita wymienia klasy z własnym odczytem. Z-128: diff usuwa tylko przypisanie
w `Tensor.__init__`, `grep skip_grad` w lunarlearn, tests i examples nic nie zwraca, a wynik jest w raporcie F4.1N.

Sondy CPU poza repo, `13995c9 (clean)`:
- **Losowe mutacje stanu.** 30 modeli z warstw F3: konwolucje 1D–3D i transponowane, normalizacje, RNN, GRU, LSTM, ConvLSTM, MHA, bloki enkodera
  i dekodera, GPT, ViT, 6 ResBlocków, WeightNorm, SpectralNorm, CheckpointBlock, SharedBlock. 12 ziaren × 8 zmian (usunięcie albo dodanie klucza,
  zmiana kształtu) × oba tryby. Błąd zawsze ma ścieżkę, a model zostaje bez zmian, poza K-594 (54 przypadki). Zmiana jednej kopii współdzielonej wagi
  daje „Conflicting shared state” z obiema ścieżkami (D-123), ale bez kształtów.
- **`strict=False` wobec torch.** 180 losowych częściowych stanów `Sequential` (Conv2d, BatchNorm1d i 2d, LayerNorm, Linear, Embedding). Wartości wszystkich
  wag i buforów oraz brakujące klucze są zgodne. Nadmiarowe klucze są zgodne poza 24 przypadkami K-594 (ReLU, Flatten).
- **Stan odłożony.** 30 modeli wczytanych przed pierwszym forwardem w obu trybach, potem partie 5 i 1, a dla sekwencji długości 6 i 2. Wyjścia i stan
  jak w źródle. Błędny kształt w stanie odłożonym daje błąd ze ścieżką przy pierwszym forwardzie, model zostaje bez zmian, a kolejny forward znów daje błąd.
- **Zależności (pkt 4).** LRFinder kopiuje model przez `deepcopy` i używa `is_initialized()`, która po forwardzie zwraca dla wszystkich warstw 30 modeli
  to samo co przed F4.1N. CheckpointBlock, SharedBlock i `Stateful.to` nie wołają `load_state_dict`. Żadna podklasa `Module` nie nadpisuje
  `state_dict` ani `load_state_dict`. Stan regularyzatora, optymalizatora i schedulera parametru jest wczytywany dopiero w fazie zapisu (K-595).

Kontrola czułości na kopii pakietu, 10 plików testów stanu. Na 30 uszkodzeń 10 pochodzi z promptu F4.1 i wszystkie zostały wykryte. Przed przeglądem
nie wykryto 14: brak raportu brakujących i nadmiarowych kluczy wewnątrz stanu parametru, brak ponownego zapisu stanu odłożonego, brak wycofania wag
po nieudanej inicjalizacji, brak kontroli kluczy odłożonych przy `strict=True`, ścieżka bez prefiksu modelu w odłożonym błędzie, brak łączenia dwóch
częściowych odczytów, `is_initialized` bez flagi K-305, po dwa dla kluczy i atomowości WeightNorm i SpectralNorm, pominięcie jedynej kopii wspólnej W
przy `strict=False` oraz pozostawienie `c_state` w LSTM. 11 dopisanych przypadków w `tests/nn/test_module_state.py` wykrywa wszystkie 14.

Drobne: w `tests/nn/test_module_state.py:171–175` i `:244–248` zostały po zdjęciu xfail komentarze „K-592 masks …” i `pytest.param(True)` bez markerów.
Można je usunąć przy następnej zmianie pliku.

### F4.1N — odczyt stanu modułów

W `b96e601` naprawiono K-302, K-305, K-328, K-447, K-471 i K-592. Przechodzą wszystkie 52 przypadki po zdjęciu markerów F4.1.
Wersja do weryfikacji `d42946a + uncommitted changes`. Pełny szybki CPU 7618 passed (108,95 s). GTX 1060
`gpu and not slow` 4511 passed (104,12 s), `gpu and slow` w zakresie 16 passed (9,94 s). Wszędzie 0 failed i 0 xfailed.
Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Wyszukanie `skip_grad` w lunarlearn (bez tekst.txt), tests i examples
przed zmianą znalazło tylko przypisanie w `Tensor.__init__` (tensor.py:182), po usunięciu brak trafień (Z-128).

Kontrola kluczy, typów, kształtów i kopii wspólnej wagi poprzedza zapis. Walidacja odłożonych wag przy inicjalizacji
używa ścieżki z modelu. Dodatkowe próby na CPU potwierdziły brak częściowego zapisu po błędzie kształtu skali WeightNorm,
jej gradientu i wektora SpectralNorm w obu trybach oraz ponowny błąd przy próbie inicjalizacji Dense bez W albo b.

Przy `strict=False` Transformer wykorzystuje także jedyną dostępną kopię wspólnej wagi. Sonda CPU sprawdziła
trzy ścieżki × usunięcie pozostałych wag lub całych warstw × model przed pierwszym wywołaniem i po nim.
W 12/12 przypadków sprawdzono ścieżki różnic, brak zapisu przy `strict=True`, tożsamość W i wyjście przy `strict=False`.
Osobno potwierdzono wczytanie samego `linear.W` do świeżego modelu. Pełny stan po samym `encoder()` nie zawiera
jeszcze parametrów projekcji. `test_shared_encoder` wykrył błędne wymaganie `linear.W` w takiej sytuacji. Po poprawce
test przechodzi bez zmian, a sonda CPU potwierdziła również późniejsze utworzenie i związanie wagi projekcji.

Pierwszy przebieg CPU przed Z-131 dał 7612 passed, 6 failed, 0 xfailed. Właściciel zaakceptował Z-131 (Q-45)
po zatrzymaniu na `KeyError`. Tylko sześć poniższych przypadków F2–F3 używa teraz `strict=False`.
Asercje pozostały bez zmian. Warianty pełnego stanu nadal używają `strict=True`.

| Test | Przyczyna |
|---|---|
| F2.1a `tests/nn/test_module.py:330` (BatchNorm) | Przekazuje tylko `running_mean`. Brakuje `W`, `b`, `running_var`. |
| F2.3a `tests/nn/layers/test_dropout.py:110` (legacy) | Nadmiarowe `keep_prob` poza stanem Dropout (D-066). |
| F3.15a `tests/nn/layers/test_recurrent.py:523` (RNN, LSTM, GRU) i `test_convlstm.py:168` (ConvLSTM) | Po pominięciu `h_state` i `c_state` zgodnie z D-098 brakuje `cell`. |

### F4.1 — testy stanu modułów

Dodano 62 przypadki CPU i 10 GPU w `tests/nn/test_module_state.py`, `tests/core/tensor/test_parameter.py` i `test_tensor.py`.
Poziomy w §3 bez zmian (Module L2). Bez zmian biblioteki, nowych K, decyzji, pytań i propozycji Z.

Weryfikacja `27409af + uncommitted changes`. CPU `pytest` 7566 passed, 0 failed, 52 xfailed (104,39 s osobno,
125,66 s równolegle z GPU). GTX 1060 `pytest -m "gpu and not slow"` 4511 passed, 0 failed, 0 xfailed
(393,32 s, osobny cache CuPy). Ruff 56 wcześniejszych zgłoszeń, trzy pliki testowe czyste.

| Grupa | Wynik nowych testów | Problem |
|---|---|---|
| Klucze, ustawienia, typ dziecka, pełne ścieżki, brak częściowego zapisu, wynik odczytu | 1 passed, 15 xfailed | K-592 |
| Kształty danych i gradientów, także odłożone, oraz bezpośredni odczyt Tensor i Parameter | 24 xfailed | 16 K-447, 8 K-592 zasłania K-447 |
| Warstwa z częścią wag w konstruktorze i stary Dropout | 3 xfailed | K-305, K-328, K-592 zasłania K-328 |
| Cykle i współdzielenie bez cyklu | 1 passed, 4 xfailed | K-302 |
| Trzy kopie wspólnej W Transformera przed pierwszym wywołaniem i po nim | 2 passed, 6 xfailed | K-471 |
| Pierwszy forward CNN z 02, dekodera jak w 03, LSTM, BatchNorm i Dense z WeightNorm oraz backward Dense wobec torch | 6 passed CPU, 10 passed CPU ↔ GTX 1060 | — |

PyTorch raportuje liście warstwy (np. `2.weight`, `2.bias`), a D-123 wymaga klucza całej brakującej warstwy (`2`).
Bias Dense ma w kodzie kształt (1, 3), w torch (3,). Test ładuje (1,) do obu, a także wprost do Parameter i Tensor (3,).
Przy `strict=False` brak argumentu w sygnaturze wywołuje TypeError przed kontrolą danych. Na kopii pakietu poza repo z tymczasową
obsługą kontraktu wszystkie 62 przypadki CPU przeszły z `--runxfail`.

Kontrola czułości na tej kopii, każda zmiana osobno (8/8 wykrytych)

- Pominięcie brakujących kluczy wykrył `test_default_strict[b]`, nadmiarowych `test_default_strict[extra]`.
- Brak porównania kształtów wykrył `test_shape_mismatch` dla broadcast, a kontrolę tylko master_data wariant gradient.
- Tylko pierwszą różnicę oraz zapis przed kontrolą wykrył `test_all_key_differences[True-seq]` (brak ścieżek i zmieniona 0.W).
- Wyłączenie pamiętania odwiedzonych modułów wykrył `test_parent_cycle[direct]` (RecursionError).
- Wybór pierwszej kopii W bez porównania wykrył `test_tied_weight[linear-False]`.

### F4.0 — archiwum F3

Do `docs/archive/F3.md` przeniesiono weryfikacje i przeglądy F3, 248 zamkniętych problemów, 54 rozpatrzone propozycje oraz prompty F3 (Z-130).
STATUS.md skrócono z 3839 do 793 linii, a PLAN.md z 4040 do 1514 linii.

### Punkt kontrolny F3 (F3.27)

Stan na `a82dff3 (clean)`. Kodu ani testów nie zmieniono. Właściciel przyjął propozycję oraz rekomendacje Q-39–Q-44 (D-123–D-128) i zasady D-129.

- **M2 i M3 potwierdzone na aktualnym kodzie** (RTX 4090, RunPod, pod `p4rmp0q6ggjqmq`, `a82dff3 (clean)`, przykłady 02 i 03 bez zmian argumentów):

| Wariant | F3.6 / F3.13 (`b1a9a7e` / `7dd7901`, pod `j3c526au4kieo1`) | F3.27 |
|---|---|---|
| M2 bez AMP | 81,98%, strata 0,576944, średnia epok 2–8 12,501 s, VRAM 1 → 2413 MiB | 82,42%, 0,564036, epoka 1 15,7 s, średnia 2–8 12,374 s, 1 → 2018 MiB (17:21:04–17:22:58 UTC) |
| M2 z AMP | 81,93%, 0,566157, 13,264 s, 1 → 1824 MiB, skala 65536 | 81,77%, 0,574768, epoka 1 16,4 s, średnia 14,174 s, 1 → 1824 MiB, skala 65536 na koniec każdej epoki, 22 przepełnienia 65536 → 32768 (17:24:14–17:26:23) |
| M3 bez AMP | 1,517552, 30,90 ms/krok, 1,348 GiB | 1,522509, 32,16 ms, 1,348 GiB, trening 65,6 s (17:27:14–17:28:37) |
| M3 z AMP | 1,527485, 45,90 ms, 1,023 GiB | 1,516683, 50,48 ms, 1,023 GiB, trening 102,4 s (17:29:17–17:31:13) |

  Progi 70% i 1,9 spełnione. Próbki mają imiona postaci (ROMEO, BRUTUS, RICHMOND, KING RICHARD II) i układ dialogu (D-093).
- **Czasy zależą od hosta, nie od kodu.** Zadanie `F3.27-ab` (17:41:08–17:49:47 UTC, dwie rundy) uruchomiło na tym samym podzie stary kod (kopie
  `/workspace/runs/F3.6-4090-amp/src` i `F3.13-amp/src`) i `a82dff3`. GPT, 300 kroków, bez AMP: 31,82 i 31,17 ms wobec 38,14 (pierwsze uruchomienie,
  kompilacja nowych kerneli) i 31,91 ms. Z AMP: 48,18 i 49,14 ms wobec 49,66 i 49,95 ms. CNN, druga epoka, bez AMP: 13,4 i 12,8 s wobec 12,9 i 12,5 s.
  Z AMP: 14,2 i 14,8 s wobec 13,3 i 13,3 s. Zmiany F3.14b–F3.26a nie spowolniły treningu, a stary kod na tym hoście też jest wolniejszy niż w F3.6 i F3.13.
  Na tym podzie AMP wydłuża krok M3 o ok. 57%, a epokę M2 o ok. 6% (Z-095, F4.10).
- **Strata M3.** Po 50 krokach 3,343288 (RTX 4090) i 3,343289 (GTX 1060) wobec 3,343323 i 3,343311 w F3.13. To zmiana kodu o ok. 3·10⁻⁵, taka sama na obu kartach
  (bez bisekcji, m.in. `nn/loss/loss.py`, uwaga i F3.14b). Po 300 krokach ten sam kod na tym samym GPU różni się między przebiegami o ±0,005,
  więc różnice po 2000 krokach to szum.
- **K-421 zmierzone ponownie** (RTX 4090, RunPod, `a82dff3 (clean)`, zadanie `F3.27-k421`, 17:36:51–17:37:10 UTC). Sondę odtworzono według protokołu F3.14,
  bo `/workspace/tmp/f314` był pusty. Kopia: `/workspace/tmp/f327/k421_probe.py`.

| | CNN (M2) | CNN + AMP | GPT (M3) | GPT + AMP |
|---|---|---|---|---|
| Krok treningu i `Trainer.evaluate`: przyrost | 0 | 0 | 0 | 0 |
| Forward + strata bez `no_grad()`: graf trzymanej partii | 674 MiB | 533,5 MiB | 1298,3 MiB | 952,1 MiB |
| Ten sam graf po `del`, przy wyłączonym `gc` | 0 | 0 | 0 | 0 |
| Szczyt w 40 partiach przy włączonym `gc` (F3.14) | +674 MiB (+9,5 GiB) | +533,5 MiB (+9,2 GiB) | +1298,3 MiB (+22,2 GiB) | +952,1 MiB (+15,3 GiB) |

  Graf bez `backward` zwalnia się przez licznik referencji (po `del` `gc` nie ma nic do zebrania). GTX 1060 (3 partie) daje te same liczby.
- **Testy** (`a82dff3 (clean)`): `pytest` 7556 passed, 0 failed, 0 xfailed, 90,79 s (F3.14: 5897 w 85 s). Najdłuższe: import pakietu 8,2 s, sekwencja skalera 4,8 s,
  determinizm akumulacji 3,5 s. `slow and not gpu and not network` 83 passed (107,32 s). GTX 1060 `gpu and not slow` 4501 passed (109,22 s).
  RTX 4090, RunPod, pełne `pytest -m gpu` 4521 passed, 185,83 s (17:31:34–17:34:45 UTC; F3.14: 4197 w 107 s, cache kerneli na wolumenie). Najdłuższe testy GPU
  to przykłady 02 (22 s) i 03 (14 s). Ruff `lunarlearn` i `lunarlearn tests` 56 (F3.14: 67): B905 18, F841 13, F401 10, B007 7, B006 4, F821 3, B904 1.
  Całe repo 72 (przykłady, K-026).
- **K z promptu F3.27 (docs/archive/F3.md).** Zamknięte: K-162, K-169, K-203, K-265, K-270, K-271, K-288, K-332, K-351, K-355 i K-366. K-060 zamknięte dla inicjalizatorów, zoo w F7 (L1).
  K-269 (BERT) i K-304 (`RegNetBlock`) mają miejsce w szkicu F7. K-013 zamknięte: zostało tylko `grad` w `jacobian.py:62`, czyli K-014 (zamrożone, F8).
- **Sonda F4** (skrypt poza repo, CPU i GTX 1060 z tymi samymi wynikami): 38 przypadków zgodnych, 27 niezgodnych. Zgodne: Precision multilabel, IoU
  (`jaccard_score` micro i macro), MSE, MAE, RMSE, R2 i TopK wobec sklearn, BoxIoU wobec obliczeń ręcznych, History w JSON, CSV bez nowych kluczy i `get_config`,
  stan skalera AMP i schedulerów. `state_dict` modelu zawiera tylko proste typy i `ndarray`, więc zapis bez pickle jest możliwy. Model i stan optymalizatora nie dają się
  zapisać przez pickle (lambda w `Tensor.__init__`). Niezgodne: nowe K-581–K-593 i potwierdzone K-023, K-234, K-272 (Adam wznowiony ze `state_dict` różni się
  o 0,092 na CPU i 0,078 na GPU, SGD dokładnie), K-286, K-302, K-328, K-398, K-447 i K-574.
- **Ocena procesu.** Od F3.14 (`211daf2..a82dff3`, 122 commity) 22 przeglądy C dopisały 48 funkcji testowych (ok. 950 linii). Żadne zadanie T nie powstało tylko
  z powodu luk w testach, ale prawie każdy przegląd znalazł nowe K i dał zadanie „a” (F3.14d, F3.15a, F3.17a, F3.18a, F3.19a, F3.21a, F3.22a, F3.24a, F3.25a,
  F3.25b, F3.26a). D-076 zostaje. Zadania T+N (17 w F3) nie dawały więcej poprawek niż pary T, N. Podział optymalizatorów na trzy grupy się sprawdził: F3.20 bez poprawek,
  a poprawki F3.21a i F3.22a wynikały ze wspólnego kontraktu `unit_axes` (D-110, D-111, D-114), nie z rozmiaru grup. Stąd D-129. Od F3.14 było 32 commity `plan:`.
- **Merge po F3** zaproponowany (D-078). `rework` ma 120 commitów ponad `main`, a `main` od `8f27b83` zawiera tylko commity scalające, więc `git merge --no-ff rework`
  na `main` przejdzie bez konfliktów. Wykonany na polecenie właściciela: `f2c9647` (2026-12-20, stan `84ab48d`), bez konfliktów i bez pusha.
- **Pod.** `p4rmp0q6ggjqmq` (RTX 4090, EU-RO-1, wolumen `77rwos9kxi`) utworzony przez właściciela o 17:05:14 UTC, `restarts: 0`. Agent go nie włączał ani nie zatrzymywał
  (D-090). Przebiegi 17:21:04–17:50:09 UTC. Na koniec pod `RUNNING`, bez działających zadań, GPU bezczynne, pozostawiony właścicielowi. Na wolumenie zostały pliki
  `/workspace/tmp/f327/` (sonda K-421 i kopie starego kodu `old6`, `old13`).
- **Git Bash.** Argument z `/workspace/...` w `remote_gpu.py run` wymaga `MSYS_NO_PATHCONV=1`, a wywołanie w pętli `while read` — `< /dev/null`, bo SSH czyta wejście pętli.
  Dopisane w AGENTS.md §4.1.
- Nowe: D-123–D-129, K-581–K-593, Z-130 (przyjęta → F4.0). Q-39–Q-44 rozstrzygnięte.

### Punkt kontrolny F3.14

Stan na `211daf2 (clean)`. Kodu ani testów nie zmieniono. Właściciel przyjął wszystkie rekomendacje (D-091–D-094).

- **M2 i M3 potwierdzone bez powtarzania treningów.** `git diff --stat b1a9a7e HEAD -- lunarlearn` i `git diff --stat 7dd7901 HEAD -- lunarlearn examples` są puste
  (od `b1a9a7e` w `examples` doszedł tylko `03_char_gpt.py`). M2: 82,39% / 81,91% na GTX 1060 (`fb6ee9b`) i 81,98% / 81,93% na RTX 4090, RunPod (`b1a9a7e`),
  próg 70%. M3: strata walidacyjna 1,517552 / 1,527485 na RTX 4090, RunPod (`15eaec5 + uncommitted changes`, zacommitowane bez zmian jako `7dd7901`), próg 1,9.
  Na GTX 1060 zapisano tylko 50 kroków (3,343311, zgodne z RTX do ok. 10⁻⁵). Próbki mają imiona postaci i układ dialogu. Właściciel uznał je za sensowny tekst (D-093).
- **Testy.** `pytest` 5897 passed w 85 s (limit 2 min). `pytest -m gpu` 4197 passed: GTX 1060 685 s, RTX 4090, RunPod 107 s (22:30:52–22:32:45 UTC).
  Lokalnie ok. 9 z 11 minut zajmują dwa testy treningowe `slow`. Stąd D-094: lokalnie `pytest -m "gpu and not slow"`, pełne `-m gpu` na podzie.
  Ruff: 67 (F2.9: 70) — F841 18, B905 18, F401 12, B007 9, B006 6, F821 3, B904 1. Zasada Z-005 działa dalej.
- **Pod.** `j3c526au4kieo1` (RTX 4090, EU-RO-1, wolumen `77rwos9kxi`) utworzony przez właściciela o 20:36:41 UTC, `restarts: 0`, `startedAt` = `createdAt`.
  Agenci F3.6 (powtórka), F3.13 i F3.14 nie włączali ani nie zatrzymywali poda (D-090). Przebiegi wieczoru zajęły ok. 20 min (F3.6 4,4 min, F3.13 ok. 7,5 min
  z testami, F3.14 22:30:52–22:35:40 UTC), a pod działał ok. 2,2 h (ok. 2 USD przy 0,89 USD/h). Większość kosztu to czas bezczynności: pod warto zatrzymać zaraz po raporcie.
  Na koniec F3.14 pod `RUNNING`, bez działających zadań, pozostawiony właścicielowi.
- **K-421 zmierzone** (RTX 4090, RunPod, `211daf2 (clean)`, sonda poza repo, losowe dane w kształtach przykładów, 30 kroków `Trainer`, `gc` wyłączony):

| | CNN (M2) | CNN + AMP | GPT (M3) | GPT + AMP |
|---|---|---|---|---|
| Krok treningu: przyrost puli i liczby tensorów na krok | 0 | 0 | 0 | 0 |
| `Trainer.evaluate` (`no_grad`) | 0 | 0 | 0 | 0 |
| Forward + strata bez `no_grad()`, na partię | 604 MiB | 463 MiB | 1301 MiB | 953 MiB |
| To samo przy włączonym `gc`, szczyt w 40 partiach | +9,5 GiB | +9,2 GiB | +22,2 GiB | +15,3 GiB |

  Trening i przykłady nie są dotknięte. Forward poza `no_grad()` zostawia graf na 10–20 partii, bo `gc` zbiera go dopiero w starszych pokoleniach
  (93–305 przebiegów pokolenia 0, 8–27 pokolenia 1). Na GTX 1060 (6 GB) wystarczy kilka partii do braku pamięci. `gc.collect()` zwalnia całość, więc jedyną
  przyczyną jest cykl `out` ↔ `_backward`. Decyzja: D-091 (zadanie F3.14b).
- **Prompty F3.15–F3.26 (docs/archive/F3.md).** Wszystkie wymienione pliki istnieją, a cytowane K są otwarte poza K-366 (naprawione w F3.9N, usunięte z F3.19) i K-095 (tło w F3.21N).
  Poprawki wynikają z K-421: wstęp „Faza F3”, F3.15 pkt 5 (test słabych referencji po `backward` albo w `no_grad()`), F3.26N (iteracja potęgowa w `no_grad()`
  albo na tablicach, nie przez `detach`; wzorzec jest już w `nn/layers/spectralnorm.py:28,35`), szkic F7 (`nn/gans/utils.py:76`).
  Dopisek „pod RTX 4090”: F3.27, W3 i pomiar AMP z Z-095 (F4). Zadania F3.15–F3.26 nie potrzebują poda.
- **D-076.** W F2 sześć przeglądów znalazło 26 niewykrywanych uszkodzeń i dało zadania F2.1a, F2.2a, F2.3a, F2.5a (oraz F2.6a i F2.8a).
  W F3 dwanaście przeglądów (F3.1N-C–F3.11N-C) dopisało 45 funkcji testowych (ok. 830 linii) i żadne nie wymagało zadania na luki w testach.
  Oszczędność: ok. 10 zadań T. Zadania F3.2a, F3.8a i F3.14a wynikły z nowych K, zgodnie z D-076. Zasada zostaje.
- **Merge po M3.** Na polecenie właściciela (D-078) `git merge --no-ff rework` na `main` dał `8a5f45a` (2026-12-18) bez konfliktów. `main` ma stan `8f27b83`.
- **W3 nie jest gotowe.** Specyfikacje podstron istnieją tylko dla `home` i `autograd`, więc format 6 z 7 slotów W3 nie jest opisany (sesje T1–T3 strony).
  W1 i W2 jeszcze nie ruszyły. Biblioteka daje potrzebne dane (`Trainer.history`, mapy uwagi z `MultiHeadAttention`), a `home.milestones` dla M3 ma decyzję D-093.
  W3 wymaga poda (treningi M2 i M3).
- **Z-087, Z-094, Z-095** rozpatrzone (§8). Nowych K i Z brak.
- Zdalne GPU, Codex: właściciel potwierdził (2026-12-18), że konfiguracja z `docs/REMOTE_GPU.md` §4.2 jest wykonana, a Codex pracuje na podzie (F3.13). Wiersz „Zdalne GPU” w §1 zaktualizowany.

### Środowisko F0.1

- Conda `lunarlearn`, Python 3.12.16. Zainstalowano `lunarlearn` 0.1.0 przez `pip install -e ".[dev]"`
  i PyTorch 2.15.0+cpu z indeksu CPU. Sprawdzono import tokenizera spoza repozytorium i obliczenie na CPU w PyTorchu.
- Wheel zawiera `lunarlearn/lunar_config.yaml` i moduły z podpakietu `nn/transformer/utils/`.
- `nvidia-smi` wykrył NVIDIA GeForce GTX 1060 6GB, sterownik 560.94 i obsługę CUDA 12.6.
- CuPy 14.2.0 zainstalowano poleceniem `pip install "cupy-cuda12x[ctk]" "cuda-toolkit[nvjitlink]==12.6.2"`.
  `cupy.cuda.runtime.getDeviceCount()` zwróciło `1`. Na koncie właściciela sprawdzono kompilację kernela
  przez NVRTC 12.6 i mnożenie macierzy przez cuBLAS z domyślnym cache. CuPy zgłasza ostrzeżenie o braku `CUDA_PATH`.
- `pip check` potwierdził spójność zainstalowanych zależności.
- `pytest` zebrał 0 testów (kod wyjścia 5). Na tymczasowych testach sprawdzono domyślny filtr i każdą z trzech opcji `-m`.
- `ruff check lunarlearn` (Ruff 0.17.6) zgłosił 183 problemy w istniejącym kodzie, w tym 4 błędy składni dla Pythona 3.10 (K-034).

### Środowisko zdalnego GPU (D-087, D-088)

- `scripts/remote_gpu.py` i `scripts/remote_gpu_setup.sh` dodano po F3.12. Skrypt sprawdzono na symulowanym hoście,
  w którym Git Bash zastępował SSH: `sync` (483 pliki, 0,9 MB, bez `lunarlearn/tekst.txt`, końce linii LF w `.sh`), `run`
  z przekazaniem kodu wyjścia, `start` z kopią kodu (import `lunarlearn` z `runs/<nazwa>/src`), `status`, `log`,
  powtórzona i niepoprawna nazwa zadania oraz komunikat przy braku hosta (kod 255). `stop` zabija grupę procesów przez
  `setsid`, którego Git Bash nie ma, więc tę ścieżkę sprawdzi dopiero prawdziwy pod. `check` i `setup` nie były uruchomione na podzie.
- D-088 dodało `pod --id/--address` i `check --wait`. Sprawdzono walidację ID, hosta i portu, zapis `.remote_gpu/state.json`,
  czyszczenie `known_hosts` przy nowym adresie, nadpisanie `HostName` i `Port` w prawdziwym `ssh` (próba połączenia
  z 203.0.113.1:22114 bez wpisu w `~/.ssh/config`) oraz `check --wait 15` zakończone kodem 255 po ok. 20 s.
  Serwera MCP RunPod nie dodano ani nie sprawdzono.
- **Weryfikacja na prawdziwym podzie i z MCP — 2026-12-17, Claude Code (`docs/REMOTE_GPU.md` §4.1), kod `fd985d0 (clean)`.**
  - Pod `6qo9ni4jghet2o` (`lunarlearn-gpu`): RTX 4090, Secure Cloud, US-TX-3, 0,89 $/h, obraz
    `runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404`, `/workspace` 30 GB.
    `check`: sterownik 595.112.07 (CUDA 13.2 według RunPod), 24564 MiB, Python 3.12.16, CuPy 14.2.0 (CUDA runtime 12090),
    compute capability 8.9, mnożenie float16 poprawne, PyTorch 2.16.0+cpu.
  - `setup` za pierwszym razem kończy się kodem 0 po ok. 11 min (01:24–01:35 UTC). Potem `check` daje kod 0.
  - **RTX 4090, RunPod:** `pytest -m gpu -q`: 4196 passed, 0 failed, 518,24 s (z `sync` 529 s).
    `pytest -q`: 5897 passed, 0 failed, 98,43 s (z `sync` 108 s). Lokalny wynik F3.12 (GTX 1060) to 5897 passed w szybkim
    zestawie i 4195 passed, 1 failed w zestawie GPU w piaskownicy. Na podzie wszystkie testy GPU przechodzą, więc nie ma nowych K
    z numeryki Tensor Cores.
  - Zadania w tle: `start S-remote-smoke` → `exit 0`, `log` pokazuje `source: fd985d0 (clean)` i `b'NVIDIA GeForce RTX 4090'`.
    `start S-remote-stop -- sleep 600` → `running`. `ps` pokazało `bash -c` i `sleep 600` w tej samej grupie procesów (PGID 6153).
    Po `stop` `status` pokazuje `stopped`, a `ps aux` nie zawiera `sleep 600`. Ścieżka `setsid` i `kill -- -PGID` działa.
  - **Czas od startu poda do udanego `check` nie został zmierzony.** Właściciel włączył pod o 01:03:41 UTC przed sesją. Agent zatrzymał go
    przez MCP o ok. 01:47 UTC, a dwa ponowne starty (01:47 i 01:49) zwróciły 400 „There are not enough free GPUs on the host machine
    to start this pod”. Zatrzymany pod z dyskiem wolumenu jest przypięty do hosta, zob. Z-091. Pomiar zrobi pierwsze zadanie, któremu start się uda.
  - Git Bash: skrypt nie łączy się, bo `ssh` z Gita (msys, OpenSSH 9.7p1) odrzuca opcję `UserKnownHostsFile="…"` (K-472).
    Z PowerShella (Windows OpenSSH 9.5p1) działa. Ograniczenie do PowerShella zniesiono w F3.14c (D-096).
- **Nowy pod na Network Volume — 2026-12-17, Claude Code, kod `ba17788 (clean)`.** Właściciel utworzył nowy pod, bo stary nie dostał GPU (Z-091).
  - Pod `a73neha00eocfh` (`lunarlearn-gpu`): RTX 4090, Secure Cloud, **EU-RO-1**, 0,89 $/h, ten sam obraz, `/workspace` na Network Volume
    `77rwos9kxi` (w `get-pod`: `mounts.network[]`), container disk 50 GB. Środowisko przetrwa usunięcie poda: nowy pod na tym wolumenie
    nie potrzebuje `setup`. **Zapisane ID poda: `a73neha00eocfh`.**
  - `check`: sterownik **595.112.13** (CUDA 13.2 według RunPod), 24564 MiB, Python 3.12.16, **CuPy 14.3.0** (CUDA runtime 12090),
    compute capability 8.9, mnożenie float16 poprawne, PyTorch 2.16.0+cpu.
  - Pod włączył właściciel o 14:23:24 UTC (bez `stopAt`). Pierwszy `check` o 14:31:15 UTC dał kod 3 (pusty wolumen). `setup` trwał 743 s
    (14:31–14:43 UTC) i zakończył się kodem 0. `check` o 14:44 UTC dał kod 0.
  - **RTX 4090, RunPod (EU-RO-1, Network Volume):** `pytest -m gpu -q`: 4196 passed, 0 failed, 1747,42 s (z `sync` 1758 s).
    `pytest -q`: 5897 passed, 0 failed, 110,37 s (z `sync` 122 s). Liczby jak na poprzednim podzie, brak nowych K.
    Zestaw GPU trwał ponad 3 razy dłużej niż na podzie `6qo9ni4jghet2o` (518 s), zob. Z-093.
  - Zadania w tle: `start S-remote-smoke` → `exit 0`, `log` pokazuje `source: ba17788 (clean)` i `b'NVIDIA GeForce RTX 4090'`.
    `start S-remote-stop -- sleep 600` → `running`, `bash -c` i `sleep 600` w grupie PGID 2911. Po `stop` `status` pokazuje `stopped`,
    a `ps aux` nie zawiera `sleep 600`.
  - Agent zatrzymał pod przez MCP o 15:16:40 UTC (`status: EXITED`). Start ze `stopAt` 2026-12-17T16:17:00Z o 15:16:46 UTC zwrócił
    400 „There are not enough free GPUs on the host machine to start this pod.” Network Volume nie zwalnia poda z przypięcia do hosta (Z-092).
    **Czas od startu poda do udanego `check` i działanie `stopAt` dalej nie są zmierzone.** Pod na koniec sesji: `EXITED`.
- **Z-093 — pomiar, 2026-12-17, Claude Code, kod `4b35776 (clean)`, RTX 4090, RunPod.** Pod `j3c526au4kieo1` (`lunarlearn-gpu`),
  Secure Cloud, **EU-RO-1**, 0,89 $/h, Network Volume `77rwos9kxi` jako `/workspace`, container disk 50 GB, utworzony przez właściciela
  o 20:36:41 UTC. `check` o 20:40:46 UTC: kod 0, sterownik 595.112.13, CuPy 14.3.0, Python 3.12.16. `setup` nie był potrzebny.
  - **Host:** AMD Ryzen 9 7950X (16 rdzeni / 32 wątki, `nproc` 32; RunPod przydziela podowi 8 vCPU), 187 GB RAM, NUMA 1.
    PCIe: maks. Gen4 x16, bieżąco x16 (generacja 1 w spoczynku, oszczędzanie energii). `/workspace`: FUSE `mfs#euro-4.runpod.net:9421`
    (MooseFS); `/` i `/root`: overlay 50 GB.
  - **System plików** (`dd`, pętla bash):

    | | `/workspace` (MooseFS) | `/root` (dysk kontenera) |
    |---|---|---|
    | zapis 1 GB (`conv=fdatasync`) | 0,96 s (1,1 GB/s) | 1,08 s (1,0 GB/s) |
    | odczyt 1 GB / `iflag=direct` | 1,11 s / 1,05 s | 0,05 s / 0,14 s (z cache stron) |
    | utworzenie 2000 plików 4 KB (`cp` w pętli) | 22,8 s | 2,9 s |
    | `stat` 2000 plików | 3,5 s | 2,4 s |
    | odczyt 2000 plików (`cat`) | 2,81 s | 0,06 s |
    | usunięcie | 1,08 s | 0,08 s |

    Duże pliki: przepustowość podobna. Małe pliki: ok. 10 ms na utworzenie i 1,4 ms na odczyt na MooseFS, kilkadziesiąt razy wolniej.
  - **Import:** `python -c "import cupy, lunarlearn"` 1,9 s (z `/tmp`), `-X importtime`: `cupy` 1,63 s (w tym `numpy` 0,48 s).
    Raz na proces pytest, więc nie tłumaczy różnicy. `/workspace/miniforge3` 11 GB; w `site-packages` `cupy` 500 MB, `nvidia` 1,6 GB
    (2443 nagłówki `.h/.cuh/.hpp`, które NVRTC czyta przy każdej kompilacji kernela). Cache `/workspace/cache/cupy`: 872 pliki `.cubin`, 9,3 MB,
    wszystkie z przebiegu 1747 s (14:44–15:13 UTC).
  - **Podzbiór `python -m pytest tests/core/test_ops_a.py -m gpu -q`** (523 testy), każdy wariant zimny (nowy pusty katalog cache) i ciepły,
    20:45–20:57 UTC. Każdy przebieg tworzy 252 kernele. Czasy z pytest:

    | Wariant | Zimny | Ciepły | passed/failed |
    |---|---|---|---|
    | A: `CUPY_CACHE_DIR` na `/workspace/cache/…`, kod w `/workspace/LunarLearn` | 143,4 s | 16,6 s; powtórka 12,1 s | 523/0 |
    | B: `CUPY_CACHE_DIR=/root/…`, kod jak w A | 144,1 s | 11,0 s | 523/0 |
    | C: jak B, kod w `/root/LunarLearn-test` (import `lunarlearn` stamtąd sprawdzony) | 142,4 s | 10,7 s | 523/0 |
    | D (dodatkowy, tylko pomiar): jak B + kopia `cupy`, `cupy_backends`, `nvidia` z `site-packages` na `/root` przez `PYTHONPATH` | **38,4 s** | 9,9 s | 523/0 |

    Położenie cache i kodu nie zmienia zimnego czasu (±1%). Ciepły B jest o 33% krótszy od pierwszego ciepłego A, ale tylko o 9% od powtórki A
    (12,1 s), więc różnica to szum rzędu kilku sekund. Kopia pakietów (23 s) skraca zimny przebieg o 73%.
    Mikropomiar: 40 różnych `ElementwiseKernel` z pustym cache na `/root`: mediana **0,53 s** na kernel z pakietami na `/workspace`
    i **0,085 s** z kopią na `/root` (dwie serie: 21,6 s i 20,7 s wobec 3,3 s i 3,6 s).
  - **Pełny zestaw `start S-z093-gpu -- pytest -m gpu -q`** (20:57:35–20:59:22 UTC, `source: 4b35776 (clean)`), setup bez zmian,
    cache `/workspace/cache/cupy` ciepły (872 kernele, żaden nowy): **4196 passed, 0 failed, 103,74 s**, wobec 1747 s z pustym cache.
  - **Wniosek.** Ok. 94% z 1747 s (1643 s) to praca, której ciepły cache kerneli nie powtarza, czyli kompilacja kerneli CuPy. Kompilacja na tym podzie
    jest wolna, bo NVRTC czyta nagłówki CUDA i CuPy z `site-packages` na MooseFS: 0,53 s zamiast 0,085 s na kernel (6×). Położenie
    `CUPY_CACHE_DIR` i kopii repo nie ma znaczenia, import pakietów daje ok. 2 s, host (7950X, PCIe Gen4 x16) nie jest wolny.
    Na podzie `6qo9ni4jghet2o` (518 s) conda leżała na lokalnym dysku wolumenu, więc ta sama kompilacja była szybsza; nie da się już tego
    zmierzyć bezpośrednio. 104 s ciepłe + kompilacja 3,7–6× szybsza niż 1643 s daje 380–550 s, czyli zgodnie z 518 s.
  - **Setup bez zmian.** B nie daje 30% (zimny −0,5%, ciepły −9% względem powtórki). Do tego cache na wolumenie przeżywa poda: kolejne pody
    zaczynają z ciepłym cache (zestaw GPU ok. 104 s), a cache na dysku kontenera byłby zimny na początku każdego zadania (D-090).
    Szybszą zimną kompilację daje kopia pakietów na dysk kontenera (wariant D), zob. Z-094.
  - **Uwaga dla agentów:** czas `pytest -m gpu` zależy od stanu cache kerneli (zimny 1747 s, ciepły 104 s na tym samym wolumenie). Przy
    porównaniach czasów podawaj, czy cache był ciepły. W PowerShellu 5.1 `run -- bash -c $skrypt` gubi cudzysłowy `"` w skrypcie
    (błąd składni bash); skrypty przekazywane tak pisz bez `"` albo z apostrofami.
  - Pod na koniec sesji (MCP `get-pod`, ok. 21:03 UTC): `RUNNING`, uptime 1511 s, bez zadań w tle tej sesji. Pod zostaje włączony (D-090).
- **Narzędzia MCP `runpod`** (serwer `https://mcp.runpod.io/`, OAuth, w Claude Code prefiks `mcp__runpod__`):
  - Stan i adres poda: `get-pod` (argument `id`). Pola: `status` (`RUNNING`, `EXITED`, …), `actions` (dozwolone teraz akcje),
    `runtime.ports[]` z wpisem `{"ip", "private": 22, "public", "type": "tcp"}`. IP i port do `pod --address` to `ip`
    i `public` wpisu z `private: 22` i `type: "tcp"`. To samo podaje `ssh.direct.host` i `ssh.direct.port`.
    Po zatrzymaniu `runtime` i `ssh.direct` mają wartość `null`. Lista: `list-pods`.
  - Start i stop: **jedno narzędzie `pod-action`** z argumentami `id` i `body: {"action": "start" | "stop"}`. Obsługuje też
    `restart` i `terminate`. Przy `start` opcjonalne pole `body.stopAt` (ISO 8601) ustawia automatyczne zatrzymanie (Z-090).
    Odpowiedź zawiera zaktualizowany pod. Brak GPU przy starcie: błąd 400 „There are not enough free GPUs on the host machine…”.
  - **Claude Code (`.claude/settings.local.json`, lokalnie, poza gitem):** allow dla 83 narzędzi tylko do odczytu
    (`get-*`, `list-*`, `describe-tool`, `endpoint-health`, `lookup-concept`, `search-*`, `read-guide`, `stream-*`), bez `get-secret`.
    **Od D-090 `pod-action` jest w deny** (agent nie włącza ani nie zatrzymuje poda). Hook `PreToolUse` dla `pod-action`
    (`.remote_gpu/pod_action_guard.py`, ignorowany przez git) został jako druga warstwa: przepuszcza tylko `start` i `stop`,
    blokuje `restart`, `terminate` i każde wejście, którego nie umie odczytać (kod 2). Bez reguły (pytanie): `get-secret`, `read_journal`.
    **Deny (64):** `pod-action` (D-090); `exec-pod`; `create-`, `update-`, `delete-pod`, `delete-queued-pod`; `create-`, `update-`, `delete-cluster`;
    `create-`, `update-`, `delete-` dla `network-volume`, `global-volume`, `external-volume` (+ `update-external-volume-authentication`),
    `template`, `endpoint`, `secret`, `registry`, `tag`, `cost-center`, `organization-group`, `organization-role`;
    `set-endpoint-gpus`, `deploy-hub-repo`, `run-endpoint`, `runsync-endpoint`, `cancel-job`, `retry-job`, `purge-endpoint-queue`,
    `update-ssh-keys`, `attach-`/`detach-tag-resource`, `attach-`/`detach-cost-center-resource`, `create-`/`revoke-delegation`,
    `add-`/`remove-organization-group-member`, `create-`/`delete-organization-invite`, `update-`/`delete-organization-user`,
    `set_ai_feedback_consent`. Codex: do uzupełnienia w zadaniu `docs/REMOTE_GPU.md` §4.2.

### Punkt kontrolny F1.11

Stan na `68d34b8`. Kodu ani testów nie zmieniono.

- **M0 osiągnięty.** Wszystkie 59 podpakietów się importuje, operacje i autograd zgadzają się z PyTorchem, strażnik K-004 przechodzi,
  a `use_gpu()` działa po imporcie. Poza M0 zostają znane przypadki brzegowe rdzenia: K-099, K-106, K-109, K-220, K-221 i K-253
  (F3 gr. 0) oraz K-252 (F2.7). Nie blokują F2.

| Przebieg | Wynik | Czas |
|---|---|---|
| `pytest` | 3780 passed, 3872 deselected, 0 failed, 0 xfailed, 0 skipped | 66 s (limit 2 min) |
| `pytest -m gpu` | 3813 passed, 0 skipped (GTX 1060, CuPy 14.2.0) | 85 s |
| `pytest -m "slow and not gpu and not network"` | 59 passed | 85 s |
| `ruff check lunarlearn` | 95 problemów (F0.4: 175): F841 20, B904 19, B905 19, F401 15, B007 11, B006 6, F821 3, B009 2 | |

Testy według obszaru w domyślnym przebiegu: operacje 3255 (A 523, B 1102, C 961, D 669), tensor i autograd 162, backend 85, pretrained 68,
importy 59, strażnik 43, tokenizer 43, AMP 35, helpery 14, reszta 16.

- **Wnioski o procesie.**
  - Przeglądy C cztery razy znalazły testy, które przechodziły na zepsutym kodzie (układ Fortran w K-139, okna 1D i 3D w Z-023, AMP w Z-049
    i Z-051). Każdy taki przypadek kosztował dodatkową parę zadań. Szablon T wymaga teraz kontroli czułości.
  - F1.6, F1.7 i F1.10 były za duże i rosły po przeglądach. F2.7 podzielono z góry na F2.6a i F2.7.
  - Przydział agentów i effortu się sprawdził. Medium wystarczało dla S, docstringów i testów tabelarycznych z gotowego rejestru.
    Dla `Trainer` z AMP ustawiono xhigh.
  - F841 (20) nadal nie poprawiać automatycznie. Przejrzeć przy testach danego modułu.
- **Sonda F2 i F3** (skrypty poza repo) utworzyła i uruchomiła każdą klasę z zakresu F2 i większość warstw, optymalizatorów i regularyzatorów
  z F3. Dała K-260–K-299, z czego 29 dotyczy ścieżki do M1. Z tymczasowymi poprawkami `Trainer` przeucza jedną partię na CPU i GPU
  (strata 0,0066, accuracy 1,0), więc sama architektura jest poprawna.
  - Zgodne z PyTorchem już dziś: `CrossEntropy`, MSE, obie straty binarne dla zgodnych kształtów, kroki `SGD`, `SGDMomentum`, `Adam`
    i `AdamW` bez zaniku wag.
  - Epoka MLP 784 → 256 → 10, partia 128, na danych losowych: 4,1 s na CPU i 11,4 s na GPU. Ok. 5 s zabiera loader (K-278).
- **Nie sprawdzono:** Transformera i modeli z `train/models/` (F3 gr. 10, F7), warstw F3 na GPU oraz wartości liczbowych normalizacji
  i pozostałych optymalizatorów.

### Punkt kontrolny F2.9

Stan na `c132837`. Kodu ani testów nie zmieniono.

- **M1 potwierdzony.** `examples/01_mlp_mnist.py`, 5 epok, partia 128, bez obejść:

| Wariant | Accuracy | Czas epoki po rozgrzewce | F2.8 |
|---|---|---|---|
| CPU | 97,79% | 4,275 s | 4,414 s |
| GPU | 97,90% | 6,757 s | 5,466 s |
| GPU + AMP | 97,89% | 8,382 s | 6,719 s |

| Przebieg | Wynik | Czas |
|---|---|---|
| `pytest` | 4618 passed | 89 s (limit 2 min) |
| `pytest -m gpu` | 3899 passed | 239 s (F1.11: 85 s) |
| `pytest -m "slow and not gpu and not network"` | 60 passed | 97 s |
| `pytest -m network` | 2 passed | 21 s |
| `ruff check lunarlearn` | 70 problemów (F1.11: 95): F841 19, B905 18, F401 13, B007 9, B006 6, F821 3, B904 2 | |

Zebrane testy według obszaru, ze wszystkimi markerami: rdzeń 7283, `train` 216, inicjalizacje 174, aktywacje 174, katalog główny 165, warstwy 148,
optymalizatory 137, AMP 71, dane 61, moduły i kontenery 46, tokenizer 43, straty 25, helpery 15, `utils` 13, `ml` 7, przykłady 1.

- **Wnioski o procesie.**
  - Kontrola czułości działa, ale nie wystarcza. Każdy z sześciu wykonanych przeglądów C znalazł uszkodzenia, których testy nie wykrywały:
    F2.1 8, F2.2 4, F2.3 5, F2.5 2, F2.6a 2, F2.7 5, razem 26. Każdy kończył się dodatkowym zadaniem lub parą zadań. Od F3 przegląd sam dopisuje testy (D-076).
  - Reguła ruff z Z-005 zostaje. B904 spadło z 19 do 2, F401 z 15 do 13, B905 z 19 do 18. Resztę usuną zadania N w swoich plikach.
  - Z-052–Z-062 są przyjęte lub zrealizowane. Otwartych propozycji z F2 nie ma.
  - Osobny pomiar wydajności GPU przed F3 jest zbędny (D-077). Ograniczeniem jest pamięć, a tę naprawia F3.1.
- **Sonda F3** (skrypty poza repo) utworzyła i uruchomiła każdą klasę z zakresu F3 i porównała ją z PyTorchem lub wzorem. Dała K-354–K-417.
  - Najważniejszy jest K-354: graf po `backward` czeka na odśmiecanie. Na GPU pamięć rosła ze 137 do 627 MiB w 6 krokach małej CNN, a trening z partią 128
    zajął ok. 5,8 GB i stanął.
  - Na kopii ze zwalnianiem grafu: CNN z 5 konwolucjami po 32 filtry i partią 128 potrzebuje 385–435 ms na krok (ok. 150–170 s na epokę CIFAR-10) i 3,3 GiB.
    GPT (d = 128, 4 warstwy, T = 128, partia 64, 816 tys. parametrów) potrzebuje 739 ms na krok i 3,1 GiB. M2 i M3 są osiągalne na GTX 1060.
  - Po tymczasowym odsłonięciu z wyrocznią zgadzają się: konwolucje i konwolucje transponowane 1D–3D, BatchNorm, LayerNorm, GroupNorm i InstanceNorm (wartości), komórki
    i sekwencje RNN, LSTM i GRU, ConvLSTM, kernele SDPA, FlashAttentionLike i LocalAttention, MHA z cache, EncoderBlock, Huber, KL, MAE, Cosine, Dice, BCEDice i Focal,
    AdaDelta, AdaGrad, RMSProp i LAMB, 8 schedulerów oraz regularyzatory L1, L2, ElasticNet, Orthogonal, Nuclear i Spectral. Te testy w F3 mają przejść bez nowych napraw.
- **Nie sprawdzono:** 19 optymalizatorów i regularyzatorów na GPU, klas F3 w AMP, dalszych błędów Swin, wzorów `Ranger21` i `AdaNorm` z publikacjami, accuracy CNN dla M2 i jakości
  tekstu dla M3.

**Dawne numery grup F3** („F3 gr. N”) we wpisach sprzed F2.9: gr. 0 → F3.1, F3.2 · gr. 1 → F3.3, F3.4, F3.7 · gr. 2 → F3.5, F3.8 · gr. 3 → F3.9 · gr. 4 → F3.15 · gr. 5 → F3.16 ·
gr. 6 → F3.20–F3.22 · gr. 7 → F3.23, F3.24 · gr. 8 → F3.25, F3.26 · gr. 9 → F3.17, F3.18 · gr. 10 → F3.10–F3.12, F3.19 · gr. 11 → F3.6, F3.13.

### Kamienie milowe

| ID | Kryterium | Status |
|---|---|---|
| M0 | Wszystkie podpakiety się importują; rdzeń (ops + autograd) zgodny z PyTorchem; przełączanie CPU/GPU działa | ✓ 2026-12-13 (F1.11, `68d34b8`) |
| M1 | MLP na MNIST ≥ 97% test accuracy, na CPU i GPU, przez `Trainer` | ✓ 2026-12-14 (F2.8), potwierdzony w F2.9 |
| M2 | Mała CNN na CIFAR-10 ≥ 70% test accuracy (GPU) | ✓ F3.6 (docs/archive/F3.md), 8 epok, bez AMP / z AMP. GTX 1060 (`fb6ee9b`) 82,39% / 81,91%. RTX 4090, RunPod (`b1a9a7e (clean)`) 81,98% / 81,93%. Potwierdzony w F3.27 (RTX 4090, RunPod, `a82dff3 (clean)`): 82,42% / 81,77% |
| M3 | Mały GPT na poziomie znaków generuje sensowny tekst (np. Tiny Shakespeare) | ✓ F3.13 (docs/archive/F3.md), Tiny Shakespeare, strata 1,517552 bez AMP i 1,527485 z AMP (RTX 4090, RunPod, `15eaec5 + uncommitted changes`, zacommitowane jako `7dd7901`). Potwierdzony w F3.14, próbki uznane za sensowne (D-093). Potwierdzony w F3.27 (RTX 4090, RunPod, `a82dff3 (clean)`): 1,522509 / 1,516683 |
| M4 | Wszystkie estymatory `ml` zgodne ze scikit-learn | ✗ |
| M5 | Portfolio-ready: README, przykłady, benchmarki, `rework` zmergowany do `main` | ✗ |

---

## 2. Poziomy ukończenia

| Poziom | Znaczenie |
|---|---|
| — | nic nie zweryfikowano |
| L0 | moduł się importuje |
| L1 | forward / podstawowe wywołanie działa, kształty poprawne (test) |
| L2 | wyniki (forward **i** backward) zgodne z wyrocznią: PyTorch / sklearn / gradient numeryczny / wzór |
| L3 | trenuje: przeucza mały batch lub zbiega na prostym zadaniu (test `slow`) |
| L4 | L2/L3 potwierdzone także na GPU (CuPy), zgodność CPU↔GPU |
| L5 | udokumentowany (docstringi + przykład) |

Status modułu: **Rdzeń** (musi działać, cel L4) · **Zostaje** · **Zamrożony** (nie ruszać do odwołania) · **Usunąć**.

---

## 3. Moduły

| Obszar | Ścieżka | Status | Cel | Teraz | Uwagi / problemy |
|---|---|---|---|---|---|
| Backend CPU/GPU, config | `core/backend/` | Rdzeń | L4 | L4 | Pomocniki, konteksty, CLI, stan generatorów i wycofanie zmian po błędach sprawdzone na CPU/GPU. Po `use_gpu()` predykcja, gradient i krok SGD w float32 zgadzają się z CPU. Wynik CPU potwierdzony w PyTorchu. Strażnik K-004 przechodzi. F3.2N potwierdziło obsługę oczekującego ziarna w `checkpoint` na CPU i GPU. F4.3a potwierdza zgodność pierwszej permutacji i szumu po odczycie stanu z CPU z CuPy (K-605). |
| Tensor, Parameter, autograd | `core/tensor/tensor.py`, `parameter.py`, `utils.py` | Rdzeń | L4 | L4 | F4.1N sprawdza kształty danych i gradientów przed zapisem (K-447). Gradienty, hooki, kopie, maski i promocja typów sprawdzone na CPU. Transfery z gradientem i `checkpoint` zgodne z PyTorchem, także na CuPy. Sprawdzono wczytywanie danych i gradientów między urządzeniami oraz narzędzia konwolucji i interpolacji grupy C. F1.7dN potwierdza zwalnianie wyników pośrednich w `checkpoint` (K-195). Sprawdzono rzeczywisty brak pamięci w puli CuPy i ponowienia po `MemoryError` (K-194). F3.1N potwierdziło zwalnianie grafu po `backward` oraz odtwarzanie losowań i `autocast` w `checkpoint` na CPU i GPU. F3.2N zamknęło K-099, K-109, K-220, K-221, K-420, K-422, K-424 i K-427. F3.2aN zamknęło K-423, K-425, K-428, K-430 i K-431. F3.9N zamknęło K-419. F3.14b zamknęło K-421 w rdzeniu (D-091). F3.26N zamknęło K-015. `Parameter.to_compute` normalizuje wagę przed rzutowaniem w `autocast`. F2.7N potwierdziło D-062 (K-252). F4.8N potwierdza wspólne `requires_grad` parametru i mastera (K-591). |
| Operacje (114 funkcji) | `core/tensor/ops.py` | Rdzeń | L4 | L4 | Grupy A–D przechodzą przypadki z rejestru na CPU i GPU, w tym hooki, krańce sigmoidu i zakres etykiet. Grupa C obejmuje ścieżki awaryjnego przetwarzania kolumn z F1.7c, a grupa A granice `clip` z F1.7e. Grupa B przechodzi przypadki brzegowe `logsumexp`, powtórzonych zapisów `scatter` i gradientów `concatenate(axis=None)`. Testy A–D działają po przełączeniu w jednym procesie. 469 przypadków float32 sprawdza urządzenie wyników i gradientów przy przeciwnym ustawieniu backendu. F3.2N zamknęło K-109, K-221, K-313 i K-350, a F3.2aN K-429. F3.14b potwierdziło zwalnianie grafu bez `backward` dla wszystkich 89 operacji z gradientem. |
| Mixed precision | `amp/` | Rdzeń | L4 | L4 | D-058 wdrożona. Redukcje i straty zachowują typ mastera. Potwierdzono gradienty na CPU i GPU, na CPU również wspólną skalę dwóch modeli względem `torch.amp.GradScaler`. F1.10b pokrywa akumulację, przerwanie iteracji, zwalnianie modeli oraz stan skalera. F2.7N potwierdziło integrację z `Trainer`, w tym odskalowanie przed clippingiem i aktualizację skali po odrzuceniu kroku. F4.10c: kontrola skończoności z jednym odczytem na urządzenie, trening małych M1–M3 zgodny z `torch.autocast` i `GradScaler` (GPU). |
| Module, kontenery, Stateful | `nn/*.py`, `nn/layers/base_layer.py`, `core/stateful.py` | Rdzeń | L4 | L4 | Zgodność forwardu i gradientów `Sequential` z PyTorchem. F2.1N potwierdziło przejście po drzewie, unikatowe parametry, inspekcję, niezależne kopie stanu i wczytanie leniwych wag przed pierwszym forwardem. Sprawdzono wczytanie stanu CPU ↔ GPU i zachowanie cykli oraz współdzielenia przez `Stateful.to`. F2.1a pokrywa kopie zwykłych tablic, ponowny zapis stanu odłożonego, tryby po `summary`, liczniki i krotki. F2.1aN potwierdza gradienty po `summary`, inspekcję dzieci warstw, `SharedBlock` dla zwykłego `Module`, przejście po zagnieżdżonych sekwencjach i walidację ich długości przy wczytywaniu stanu. F2.5N potwierdziło czyszczenie gradientu przez `Module.zero_grad` (K-095). F4.1N potwierdziło ścisły i częściowy odczyt, cykle, stan odłożony oraz wspólne wagi (D-065, D-123). Pierwszy forward pięciu modeli po przeniesieniu stanu CPU ↔ GTX 1060 zgadza się z modelem źródłowym. F4.1a zamyka K-594 dla warstw po pierwszym wywołaniu. F4.4b potwierdza odtworzenie ustawień kontenerów i zgodność ze starszymi stanami (K-608). Otwarte K-304 (RegNetBlock, F7). |
| Aktywacje, inicjalizacje | `nn/activations/`, `nn/initializations/` | Rdzeń | L4 | L4 | F2.2N potwierdziło wartości i gradienty aktywacji oraz rozkłady i ortogonalność wag na CPU i w przypadkach GPU z F2.2. F2.2a sprawdza flagę `uniform`, losowość `Orthogonal` i domyślny bias. F2.2aN potwierdziło pojedyncze wywołanie hooków na wyniku końcowym, zachowanie float32 przy skalowaniu wag i działanie `leaky_relu` na CPU przy aktywnym GPU. F3.3N potwierdziło inicjalizację `Conv1D`–`Conv3D`, F3.7N konwolucji transponowanych. F3.9 i F3.15 potwierdziły obsługę auto w embeddingach i ConvLSTM. F3.15N potwierdziło fan wejść komórek RNN, LSTM i GRU. F3.2N potwierdziło gradient przybliżonego GELU po naprawie `power` (K-313). |
| Warstwy | `nn/layers/` | Rdzeń | L4 | L5 (`Conv2D`, `BatchNorm2D`, `ReLU`, `MaxPool2D`, `GlobalAveragePool2D`, `Dense` w przykładzie F3.6 oraz `Embedding` i `LayerNorm` w F3.13), L4 (pozostałe podstawowe, `Conv1D`–`Conv3D`, `Conv1DTranspose`–`Conv3DTranspose`, `DepthwiseSeparableConv2DTranspose`, pooling, BatchNorm1D–3D, GroupNorm, InstanceNorm i RMSNorm, PositionalEncoding, ClassEncoding, PatchEmbedding, ConvPatchEmbedding, PatchMerging, CheckpointBlock, ConvLSTMCell, ConvLSTM, RNNCell, LSTMCell, GRUCell, RNN, LSTM, GRU i SpectralNorm), L2 (Reshape, LeakyReLU, Concat, LambdaLayer, DropPath), L0 (pozostałe) | F3.22a potwierdziło oznaczenia wektorów LayerNorm i RMSNorm (D-114). F2.3N potwierdziło na CPU i GPU wartości oraz gradienty `Dense`, `Dropout`, `Flatten`, `Activation`, `ReLU` i `Identity` w przypadkach opisanych w docs/archive/F2.md. `Dense` z `tanh`, `he` i bez biasu przechodzi wznowienie treningu z Adamem i krok SGD po zmianie urządzenia. Przegląd F2.3N-C potwierdził te wyniki. F2.3a potwierdziło inicjalizację `auto`, skalę i normalizację przy transpozycji wag, metadane kształtu oraz `Dense` i `Dropout` na GPU w `autocast`. F2.3aN zamknęło K-325–K-327. F4.1N odrzuca nadmiarowe `keep_prob` przy ścisłym odczycie i pomija je przy częściowym (K-328). F3.3N potwierdziło wyniki i gradienty `Conv1D`–`Conv3D` na CPU i GPU, a dla `Conv2D` również trening na jednej partii i `autocast`. F3.4 potwierdziło wyniki i gradienty trzech warstw poolingu na CPU i GPU. F3.5N potwierdziło BatchNorm1D–3D na CPU i GPU, w tym statystyki bieżące i gradienty. Przegląd F3.5N-C potwierdził 50 kroków treningu zgodnych z PyTorchem i akumulację w `Trainer`. F3.7N potwierdziło wyniki i gradienty Transpose oraz warstwy separowalnej na CPU i GPU. F3.8N potwierdziło wartości i gradienty czterech normalizacji na CPU i GPU, w tym autocast, oraz poprawki BatchNorm (K-438–K-441). Przegląd F3.8N-C potwierdził 600 losowych konfiguracji z PyTorchem i trening BatchNorm po zmianie urządzenia i typu. F3.8a potwierdziło na GPU poprawność normalizacji przy małych i dużych wariancjach w `autocast` oraz na CPU kontrolę rozmiarów cech i kanałów (K-446, K-448). Przegląd F3.8a-C potwierdził na GPU 462 konfiguracje skali i liczby wartości oraz trening z `autocast` bez pomijanych kroków. F3.9 potwierdziło dodatkowo CheckpointBlock z gotowymi wagami na CPU i GPU. F3.9N potwierdziło też pierwszy krok z leniwymi wagami oraz embeddingi. F3.11N sprawdziło gradient paddingu przy wiązaniu wag na CPU i GPU. F3.14a potwierdziło rozgrzewkę kontenerów, kontrakt Reshape i walidację PatchMerging. Przegląd F3.14a-C znalazł regresję rozgrzewki dla bloku z samą leniwą MHA (K-473, naprawione w F3.14d). F3.15N potwierdziło wyniki i gradienty warstw rekurencyjnych, w tym w autocast na GPU, oraz trening LSTM i GRU na CPU. Przegląd F3.15N-C potwierdził 20 kroków i 20 kroków Adama wobec torch na CPU i GPU. F3.15a zamknęło K-477–K-479 (stan poza checkpointem, kontrola kształtu i jedna kopia wag na sekwencję w RNN, LSTM i GRU). Przegląd F3.15a-C potwierdził spadek pamięci grafu LSTM 256 → 256 z 2,38 do 0,31 MB na krok i zgodność z torch po 20 krokach Adama na CPU i GPU. F3.26N sprawdza parę (h, c) i kształty obu stanów LSTM (K-480). Wrapper SpectralNorm wywołuje Dense i Conv2D raz, także przy leniwej inicjalizacji. Wynik, gradienty i pięć kroków SGD zgodne z torch na CPU i GPU, także w `autocast` na GPU (K-400, D-007). F3.26a potwierdza inicjalizację wrappera także w CheckpointBlock, zgodność z `set_param` oraz komunikaty o błędnym stanie LSTM. Większość dziś nie powstaje lub nie przechodzi forwardu, a wartości po odsłonięciu opisuje „Punkt kontrolny F2.9”. Notatka z F1.11, że `AveragePool2D` działa, dotyczyła tylko kształtu. Wartości naprawiono w F3.4 (K-357). `conv2d.py` i `conv2d_transpose.py` usunięto zgodnie z D-006. |
| Funkcje strat | `nn/loss/` | Rdzeń | L4 | L2 poza `YOLOLoss` (L0) | F2.4–F2.4N potwierdziły wartości i gradienty `CrossEntropy`, `MeanSquaredError` i obu strat binarnych na CPU, w tym dla predykcji `(N, 1)` i celów `(N,)` w obu stratach binarnych. Zaktualizowano docstringi czterech klas. `YOLOLoss` zależy od `train/models/detection/utils.py` (F7). F3.16 potwierdziło pozostałe straty i eksport `IoU`. Przegląd F3.16-C potwierdził losowe wejścia względem torch na CPU (float64) i GTX 1060 (float16 w `autocast`), także skrajne logity. F3.25 potwierdza wartości domyślne i dopuszczalne zera. F3.25N zamyka K-482 według D-100. |
| Optymalizatory (23) | `nn/optim/optimizers/` | Rdzeń | L4 | L4 | F3.22a zamyka K-543–K-545 (D-114 i D-115). Przegląd F3.22a-C potwierdził Ranger21 i Muona na parametrach `LayerNorm` i `RMSNorm` oraz Shampoo z osiami długości 1 przez 50 losowych kroków względem wektorów torch i niezależnego Shampoo, na CPU i GTX 1060. Przegląd F3.22N-C potwierdził AdaFactor, Sophię, Shampoo i Muona przez 50 losowych kroków względem torch.optim i niezależnych wzorów oraz Ranger21 na 27 biasach i skalach względem kodu autorów na wektorach, na CPU i GTX 1060 (przed naprawą K-543 i K-544). F3.22N potwierdziło cztery ostatnie klasy i obsługę wektorów D-111 w Ranger21 i Muonie. F3.21a potwierdziło jednostki wag i zamianę EMA po zero_grad. Przegląd F3.21a-C potwierdził jednostki Ranger21 przez 50 losowych kroków względem kodu autorów w układzie torch na CPU i GTX 1060. Przegląd F3.21N-C potwierdził siedem klas F3.21 oraz AdaBound i LAMB przez 50 losowych kroków względem kodu autorów na CPU i GTX 1060. F3.21N potwierdziło 6 kroków CPU i 5 GPU dla siedmiu klas oraz poprawki D-108 i D-109. F3.20N potwierdziło osiem klas względem wyroczni przez 6 kroków CPU i 5 GPU, w tym zanik, delegowanie i pomijanie gradientów na CPU. F2.5–F2.5N potwierdziły pięć kroków `SGD`, `SGDMomentum`, `Adam` i `AdamW` względem PyTorcha na CPU i GPU, priorytet ustawień, kolejność zaniku oraz korekcję momentów po opóźnionym gradiencie. `Adam` przechodzi też test kontynuacji treningu po przeniesieniu stanu na GPU. Przegląd F2.5N-C potwierdził te wyniki przez 50 losowych kroków. F2.5a potwierdziło zanik `AdamW` na CPU i GPU oraz zanik po zmianie efektywnego kroku na CPU. F2.5aN potwierdziło zachowanie ustawień warstwy przy delegowaniu w czterech podstawowych klasach (K-332) i zgłaszanie braku licznika w stanie `Adam` i `AdamW` (K-334). F3.22N zamyka K-271, K-288 i K-332 dla wszystkich klas. F4.3-E, sesja 1 potwierdza wznowienie wszystkich 23 klas po nazwach na CPU i GPU (K-272, D-123). Sesja 2 potwierdza odczyt stanu przypiętego i współdzielonego Adama. L4 potwierdzone także dla odczytu stanu Adama przez plik trenera w obu kierunkach CPU ↔ GPU. |
| Schedulery (22), LR finder | `nn/optim/schedulers/`, `lr_finder/` | Zostaje | L2 | L2, L4 dla transferu CosineAnnealing i AdaS | F3.24a potwierdza D-118, wznowienie obu celów i obsługę pierwszego NaN, przegląd F3.24a-C także LR w `Trainer` dla W 0–3 z ReduceLROnPlateau, AdaS i CosineAnnealing, przerwanie wyjątkiem i stary zapis bez `best`. F3.23N i F3.24N potwierdzają wzory i wznowienie, w tym zagnieżdżony harmonogram i metryki NumPy. LRFinder ma testy siatki, EMA, progów, przywracania stanu oraz AMP na GPU. F4.3-E, sesja 2 potwierdza kontrolę stanu i wznowienie 22 klas oraz transfer CosineAnnealing między CPU i GPU (K-595, K-599). F4.3 krok 8a zachowuje skalary Pythona (K-600, D-130). |
| Regularyzatory | `nn/regularizers/` | Zostaje | L2 | L2 dla kar wag i InformationBottleneck | F3.25–F3.25N potwierdzają wartości i gradienty kar wag i KL, MaxNorm po kroku, kompozycje i stan SharpnessAware. F3.25a potwierdza jednostki Dense i Conv na CPU, zmianę CPU → GPU oraz wywołania na modelu w autocast (K-567–K-569, D-120). Przegląd F3.25a-C potwierdził kary i MaxNorm na `Conv1D`–`Conv3D`, transponowanych i `Dense` (groups 1, 2, 4) z torch na CPU i GTX 1060 oraz trening 10 kroków z Conv2D. F3.25b potwierdza zmianę dtype, KL z wyjść float16, jednostkę wektora i bezpośrednie loss w autocast (D-121). F4.2 potwierdza odtworzenie λ, wartości i gradientów kar złożonych oraz kontrolę struktury przed zapisem. Jacobian, HessianTrace i różniczkowanie SharpnessAware zamrożone (D-008). F4.9N zamyka K-398 (D-127, D-135): `Activity` jako `activity_regularizer` L4 (wagi po krokach SGD w `Trainer` jak w torch na CPU w float64, z akumulacją, i na GTX 1060 z AMP), `Noise`, `ActivationHook` i `FisherLogit` L2 (CPU). `Contractive` zamrożony do F8. F4.9N-C potwierdza kary wewnątrz Sequential, SharedBlock i SpectralNorm oraz na wyjściu CheckpointBlock. F4.9a, F4.9b i F4.9c zamykają K-637–K-643 (D-136). `Noise` w trybie `consistency` powtarza wywołanie z pozostałymi argumentami bez ponownych kar potomków. Otwarte K-644 (`Contractive`, zamrożony). |
| Reparametryzacje wag | `nn/normalization/` | Zostaje | L2 | L4 | F3.26N (`9c27d51`). WeightNorm i SpectralNorm zgodne z PyTorchem dla obu układów Dense i grupowego Conv2D. Pięć kroków SGD na CPU i GPU, także `autocast` na GPU. Gradient W/σ potwierdzony różnicami centralnymi, σ splotu przez SVD. Sprawdzono stan i gradienty między urządzeniami. Przegląd F3.26N-C: 20 kroków SGD na losowych `Dense` i `Conv1D`–`Conv3D` z grupami, z zanikiem i dwoma forwardami w grafie, zgodne z torch na CPU i GTX 1060 w układzie kontraktu. F3.26a (D-122) potwierdza jednostki Dense i splotów 1D–3D w obu kierunkach z 1 i 2 grupami oraz grupowego Conv2D w float32 na GPU. |
| ResBlocki | `nn/resblocks/` | Zostaje | L3 | L2/L4, Basic także L3 | F3.17N (`5257bef`), sześć bloków zgodnych z PyTorchem na CPU i GPU, dwa Basic przeuczają partię na CPU. Przegląd F3.17N-C potwierdził 10 kroków SGD w treningu i ewaluacji (CPU, GTX 1060), liczbę parametrów Basic i Bottleneck względem torchvision (bez biasów konwolucji) i wczytanie stanu w `Sequential`. F3.17a zamknęło K-484–K-489 (D-101), sprawdzono też liczby parametrów dziewięciu bloków i obu ResNetów. Przegląd F3.17a-C: 10 kroków SGD w treningu i ewaluacji (CPU, GTX 1060), całe ResNet-18, ResNet-50 i ResNeXt-50 32×4d z bloków zgodne z torchvision. Otwarte drobne K-494. |
| Inception, DeepSupervision | `nn/inception/`, `nn/deepsupervision/` | Zostaje | L3 | L2/L4, V1 i DeepSupervision także L3 | F3.18N. Forward i gradienty jak w torch na CPU i GPU, przeuczenie partii na CPU. F3.18a (D-102) potwierdza gradienty z expand, stan, liczbę parametrów i typ straty po zmianie urządzenia. |
| Transformer, attention | `nn/transformer/` | Zostaje | L3 | L5 (`Transformer` w trybie decoder-only, F3.13), L4 (kernele F3.10 i `MultiHeadAttention`), L4 (FeedForward, EncoderBlock, DecoderBlock, maski sekwencji i pozostałe tryby Transformer), L4 (ViT, SwinBlock, SwinTransformer i WindowAttention), L0 (pozostałe) | F3.10N potwierdziło działanie na CPU i GPU, w tym GQA, cache i tryby pozycji. Przegląd F3.10N-C potwierdził 700 losowych konfiguracji MHA z referencją torch (CPU, GPU, `autocast`), 3600 kroków dekodowania z cache i brak przecieku przyszłości także w float16. F3.11N potwierdziło trzy warianty modelu z PyTorchem i dekoder GPU w `autocast`. F3.14a zamknęło K-465, K-467 i K-468. Przegląd F3.14a-C potwierdził to w 1500 konfiguracjach kernela i 500 MHA w `autocast` na GTX 1060 oraz w 60 konfiguracjach trybu relative z cache i uwagą krzyżową na CPU i GPU. F3.14d potwierdziło zakres tabel i odtworzenie stanu w trybie relative (D-095). F3.19 potwierdziło indeks pozycji względnych. F3.19N potwierdziło ViT i Swin z PyTorchem na CPU i GPU, w tym gradienty, wczytanie stanu i autocast. Przegląd F3.19N-C potwierdził Swin z oknem 4 i dwoma etapami wobec niezależnej referencji (także H ≠ W) i maskę w 256 przypadkach. F3.19a potwierdziło regułę przesunięcia na siatkach 4×4 i 4×8, walidację siatek, rozmiary ViT zależne od trybu pozycji i skalę odchyleń względnych (D-105). Pozostaje brak `__init__.py` w `transformer/utils/`. |
| GAN | `nn/gans/` | Zostaje | L3 | L2 (`GANLoss`), L0 (GAN) | `sample_noise` używa aktualnego typu wag przy włączonym i wyłączonym AMP (L1 dla tego pomocnika). K-255 dotyczy kar gradientowych, K-256 zwracanych strat (F7). F3.16 potwierdziło cztery tryby D i G. |
| Trainer | `train/trainer.py` | Rdzeń | L3 | L4 | F3.18N potwierdziło wspólne kroki SGD i harmonogramy głowic na CPU. F3.13 potwierdziło trening GPT i walidację po spłaszczeniu osi partii i czasu. F2.7N potwierdziło zgodność z PyTorchem, historię, akumulację, obsługę NaN/inf i walidację. Model przeucza jedną partię na CPU i na GPU z AMP i bez AMP. F2.8 potwierdziło zbieżność na pełnym MNIST we wszystkich trzech wariantach (M1). F2.8a potwierdziło ponowienie po przerwaniu na CPU i GPU z AMP oraz odrzucanie pustych epok. F3.6 potwierdziło zbieżność CNN na CIFAR-10 na GPU z AMP i bez AMP. F3.24N potwierdza D-075 z akumulacją, odrzucaniem i wznowieniem treningu, przegląd F3.24N-C także losowe konfiguracje, AMP z odrzuceniami i przerwanie wyjątkiem. F3.24a potwierdza LR i wagi z rozgrzewką i metryką w dwóch kolejnych train(). F4.4N potwierdza kolejność hooków i callbacków oraz zatrzymanie po epoce (D-124). F4.3 potwierdza wznowienie między epokami na CPU, GTX 1060 (w tym AMP), CPU ↔ GPU i w nowym procesie CPU. F4.7 potwierdza metryki w historii, pasku, evaluate i callbackach, także z AMP (D-133). Poziom bez zmian. F4.3a potwierdza bitowo zgodne wznowienia CPU → GPU z tasowaniem i szumem gradientu. F4.7a potwierdza wyniki całego zbioru w historii i evaluate na CPU. |
| Callbacki, metryki, grad processor, scheduler manager, freeze manager | `train/callbacks/`, `metrics/`, `gradient_processor/`, `scheduler_manager/`, `freezemanager/`, `utils/` | Zostaje | L2 | L2 częściowo | F3.24N potwierdza obsługę step, batch i metryk przez SchedulerManager (L2). F2.6b rozszerza testy GradientProcessor i accuracy (K-341–K-345). F2.6aN potwierdza GradientProcessor, rejestrację i wywołania SchedulerManager na atrapach oraz accuracy. Callbacki L2 po F4.4N (D-124), w tym gradient_check na Dense i Conv2D w float64 oraz Dropout na GPU. Przegląd F4.4N-C potwierdza losowe sekwencje metryk, także z AMP i odrzuconymi krokami. F4.4a potwierdza D-132 na CPU (NaN, nieskończoności, małe gradienty i skala straty), poziom L2 bez zmian. Po F4.5N klasyfikacja i regresja L4 (11 metryk, D-125). Po F4.6N IoU, Dice i BoxIoU L4. BLEU, CorpusBLEU, ROUGE-L, Perplexity, SSIM, FID i oba Inception Score L2. Po F4.6a mAP L4 dla Tensor i tablic NumPy/CuPy, CorpusBLEU L2 z regułą krótszej referencji. Przegląd F4.6N-C potwierdza te poziomy losowymi sondami na CPU i GTX 1060. F4.7 wykryło ograniczenia update/value części metryk F4.6 (K-629 i K-630). F4.7a zamyka oba problemy, InceptionScore L4, pozostałe poziomy bez zmian. F4.7b potwierdza SSIM L2 i mAP L4 także przy innym aktywnym backendzie. Po F4.7c InceptionScoreSplit L4 (K-633, D-125), także dla partii z różnych urządzeń. FreezeManager L4 po F4.8N i F4.8a (D-134). Zamrażanie i odmrażanie przez callback zgodne z PyTorchem na CPU i GTX 1060 dla SGD, SGDMomentum, Adam i AdamW (D-126). |
| Finetuning (LoRA, adaptery…) | `train/finetuning/` | Zostaje | L3 | L0 | |
| Zoo: vision | `train/models/vision/` | Zostaje | L1 (ResNet: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. Otwarte K-035, K-233, K-490–K-493 (ResNet, przegląd F3.17a-C, Z-101). K-502 i K-503 (GoogLeNet, przegląd F3.18a-C, Z-104). K-546 (ConvNeXt, przegląd F3.22a-C, Z-118). K-060 zamknięte dla inicjalizatorów, zoo czeka na weryfikację. |
| Zoo: nlp | `train/models/nlp/` | Zostaje | L1 (GPT-2 mały: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. Otwarte K-269 (BERT) i K-417. |
| Zoo: segmentation | `train/models/segmentation/` | Zostaje | L1 (U-Net: L3) | L0 | `pretrained=True` zgłasza błąd zgodnie z D-010. |
| Zoo: detection | `train/models/detection/` | Zostaje | L1 | L0 | `FasterRCNN` i publiczne komponenty eksportowane od F1.1 (D-015) |
| Zoo: diffusion, hybrid | `train/models/diffusion/`, `hybrid/` | Zostaje | L1 (DDPM toy: L3) | L0 | |
| Skrypty treningowe | `examples/train_yolo.py`, `examples/train_clip.py`, `examples/train_dino.py` | Zostaje | — | — | Przeniesione zgodnie z D-011. K-026 otwarte. |
| DataLoader, splity, collate | `data/dataloader/` | Rdzeń | L3 | L2 częściowo | F2.6N potwierdziło partie, typy, shuffle, normalizację, drop_last i domyślny collate. Splity i pozostałe collate L0 (F6, K-059). |
| Pobieranie zbiorów | `data/datasets/` | Zostaje | L2 | L2 częściowo | MNIST z lokalnych IDX i z sieci, cache MD5, shuffle oraz as_dataset na CPU i GPU. `load_cifar10` L1 (F3.6, oba splity w `ArrayDataset`, K-442). `load_tiny_shakespeare(return_text=True)` L1 (F3.13, pobranie i odczyt z cache). Pozostałe zbiory L0 (F6, Z-059). |
| Augmentacje | `data/augmentation/` | Zostaje | L2 | L0 | Konwersja listy do tablicy obrazu używa typu backendu (L1 dla pomocnika). K-059. |
| Generatory syntetyczne | `data/synthetic/` | Zostaje | L2 | L0 | K-030 (`train_test_split_interactions.py`), K-225, K-227–K-229 |
| Klasyczne ML | `ml/` (10 podpakietów) | Zostaje | L2 | L0 | `Normalizer` zgodny ze scikit-learn dla `l1`, `l2` i `max`. Akumulacja wierszy z powtórzonymi indeksami sprawdzona na CPU i GPU. Sonda F4.11 wobec scikit-learn („Punkt kontrolny F4” w §1): zwykłe przypadki większości klas zgodne, bez testów w repo. Otwarte w F5: K-224, K-426, K-658–K-674, kontrakt D-139. |
| Tokenizery | `tokenizer/` | Zostaje | L2 | L2 | Scalenia BPE i prawdopodobieństwa Unigram potwierdzone obliczeniami ręcznymi. Sprawdzono segmentację, zapis i odczyt, oba silniki regex oraz białe znaki w cyklu encode/decode (F3.12). |
| Logi, serializacja, pasek postępu | `utils/` | Zostaje | L2 | L2 częściowo | F2.6aN potwierdza History (CSV i JSON na CPU i GPU) oraz bar dla znanej i nieznanej długości. F4.2 potwierdza odczyt History i wykresy z atrapą, GradsLogger oraz zespolone wartości JSON na CPU i GTX 1060 (`4edbf71 + uncommitted changes`). Serializacja obiektów L1. Plik stanu NPZ L4 (F4.3-E, sesja 3, CPU i GTX 1060, `51dfa93 + uncommitted changes`). |
| Kwantyzacja | `quantization/` | **Zamrożony** | — | L0 | D-009, K-021, K-198, K-475 |
| Regularyzatory drugiego rzędu | `nn/regularizers/jacobian.py`, `hessian_trace.py`, `contractive.py` | **Zamrożony** | — | L0 | D-008 (F8), K-014, K-644 (Z-161). `Contractive` od F4.9N zgłasza w treningu `NotImplementedError` (D-127). |

---

## 4. Dziennik decyzji właściciela

| ID | Data | Decyzja |
|---|---|---|
| D-001 | 2026-12-09 | Cel: edukacja + portfolio. Biblioteka ma realnie działać (wytrenować użyteczny model), ale nie konkuruje z PyTorchem. Czytelność > wydajność. Później powstanie strona edukacyjna oparta na tym kodzie. |
| D-002 | 2026-12-09 | Przełączanie CPU/GPU **musi działać w runtime**: użytkownik importuje bibliotekę, woła `use_gpu()`, tworzy model → model liczy na GPU. Właściciel ma kartę NVIDIA. (Naprawa: K-004, zadanie F1.8.) |
| D-003 | 2026-12-09 | Wyrocznie w testach: PyTorch (CPU) i scikit-learn — **tylko jako zależności testowe**. |
| D-004 | 2026-12-09 | Agenci: Codex i Claude Code zamiennie. Źródło instrukcji: `AGENTS.md`; `CLAUDE.md` go importuje. |
| D-005 | 2026-12-09 | `core/engine/` — usunąć. Funkcje bez odpowiednika (`serialize_value`, `deserialize_value`, `load_from_config`, `object_from_config`) przenieść do `lunarlearn/utils/serialization.py`. Mapa odpowiedników niżej (§4.1). |
| D-006 | 2026-12-09 | Konwolucje: dwa osobne pliki — `nn/layers/conv_nd.py` (Conv1D/2D/3D) i `nn/layers/conv_transpose_nd.py` (Conv1D/2D/3DTranspose). **Oba już istnieją** i obsługują `groups` i `dilation`. Usunąć samodzielne `conv2d.py` i `conv2d_transpose.py` (nic ich nie importuje; jedyne użycia brakujących op-ów `im2col_grouped` itd. — K-013 — znikną razem z nimi). |
| D-007 | 2026-12-09 | SpectralNorm (zmienione po Q-1): **trzy role, bez duplikacji logiki.** (1) `nn/normalization/spectralnorm.py` — reparametryzacja `Parameter` (iteracja potęgowa, σ) — jedyne miejsce z tą matematyką. (2) `nn/layers/spectralnorm.py` — **zostaje i zostanie dokończona jako warstwa-wrapper** (punkt z TODO): `SpectralNorm(Dense(64))` normalizuje wagi opakowanej warstwy, korzystając z (1); musi wywoływać opakowaną warstwę raz (obecnie woła ją 2×). Zadanie w F3 (grupa 8), zależne od K-015. (3) `nn/regularizers/spectralnorm.py` — kara λ·σ(W) dodawana do straty; inne pojęcie, nie duplikat — zostaje. |
| D-008 | 2026-12-09 | Pochodne drugiego rzędu — na sam koniec (F8). Do tego czasu regularyzatory, które ich wymagają, są zamrożone. |
| D-009 | 2026-12-09 | `quantization/` zamrożone. |
| D-010 | 2026-12-09 | `pretrained=True` w modelach → czytelny błąd (`NotImplementedError` z komunikatem, że wag nie ma). Decyzja o usunięciu argumentu — później. |
| D-011 | 2026-12-09 | Skrypty treningowe (`train_yolo.py`, `train_clip.py`, `train_dino.py`) → katalog `examples/`. |
| D-012 | 2026-12-09 | Praca na gałęzi `rework`; `main` nietknięty do czasu świadomego merge'a; tag `pre-rework` jako punkt powrotu. |
| D-013 | 2026-12-09 | Domyślnie `mixed_precision: false` (yaml i `backend.py`) — mixed precision jest opt-in. Wdrożono i sprawdzono w F1.2 (K-007). |
| D-014 | 2026-12-09 | `core/backend/context.py` — **naprawić i eksportować** (z `lunarlearn.core`). Zachować istniejące klasy i nazwy (`gpu_scope`, `mixed_precision`, `precision_scope`, `precision_and_device`); naprawić: brak efektu (K-004), niepełne przywracanie stanu (`DTYPE`/`C_DTYPE`), ponowne ustawianie seeda / drukowanie / rozgrzewka GPU przy każdym wejściu w blok, `precision_scope` zmieniające nieużywane `GLOBAL_DTYPE`, K-027. Uproszczenia (np. usunięcie `precision_and_device` jako złożenia dwóch innych) — tylko jako propozycja w planie F1.8. Zadanie: F1.8. |
| D-015 | 2026-12-09 | Nieeksportowane modele **eksportować**: `FasterRCNN` (+ komponenty publiczne z `faster_rcnn.py`), `GoogLeNet`, `Swin`/`SwinTiny`/`SwinSmall`/`SwinBase`. Wdrożono w F1.1 (`d8ff62e`). `data/synthetic/train_test_split_interactions.py` — nierozstrzygnięte, wróci w F6. |
| D-016 | 2026-12-09 | **Spójność ze stylem istniejącego kodu.** Naprawy i nowy kod mają wyglądać jak reszta projektu: naprawiać w miejscu, rozbudowywać istniejący szkielet (klasy bazowe, nazewnictwo, wzorce plików), a nie pisać od nowa. Zmiana stylu/struktury jest dozwolona tylko, gdy upraszcza kod, poprawia logikę lub wydajność — z uzasadnieniem. Szczegóły: AGENTS.md §6. |
| D-017 | 2026-12-09 | **Komentarze i teksty dla użytkownika po angielsku**: docstringi (widoczne w `help()` / IDE), komentarze w kodzie ułatwiające przeglądanie, komunikaty błędów, ostrzeżenia i `print`. Dokumenty planistyczne w `docs/` (STATUS, PLAN) zostają po polsku. Szczegóły: AGENTS.md §6. |
| D-018 | 2026-12-10 | **Podział pracy między agentami i przekazywanie planów.** Claude Code (Opus 5.5): planowanie zadań [PLAN] (etap P), punkty kontrolne R, diagnozy D, przeglądy C pracy Codexa. Codex (GPT 6.2 sol): zadania S, T, N, F i realizacja planów (etap E). Każde zadanie i gotowy prompt w PLAN.md ma podanego agenta i effort (medium / high / xhigh); domyślnie high, xhigh dla rdzenia, backendu/GPU, trudnych numerycznie backwardów, AMP, R i D; medium dla zadań mechanicznych. Plan zadania [PLAN] przechodzi między agentami jako plik `docs/plans/<ID>.md` (AGENTS.md §8, `docs/plans/README.md`). W rdzeniu autogradu testy (F1.3) i naprawę (F1.3N) robią różne modele. Szczegóły: PLAN.md §2. |
| D-019 | 2026-12-10 | **Nazwa pakietu: `lunarlearn`** (małe litery, PEP 8) — katalog, importy (`import lunarlearn`, `from lunarlearn.nn import …`), ścieżki i odwołania do modułów w kodzie i dokumentacji. **Nazwa projektu w tekście zostaje „LunarLearn”** (jak „PyTorch” / `torch`): proza w docs/ i docstringach, prefiks komunikatów `[LunarLearn]`. Nazwa dystrybucji w `pyproject.toml`: `lunarlearn`. Repo na GitHubie i folder projektu na dysku — bez zmian. Wdrożono w F0.0. |
| D-020 | 2026-12-10 | **Sugestie zmian planu zapisywane w repo.** Każdą sugestię zmiany planu z raportu agent dopisuje do STATUS.md §8 jako `Z-xxx` (z oznaczeniem „pilna”, gdy dotyczy następnego zadania). Agent nie zmienia sam PLAN.md; otwarte `Z` rozpatruje punkt kontrolny R lub właściciel. Raportu agenta nie wkleja się do kolejnego promptu — ciągłość zapewniają STATUS.md, commity i `docs/plans/`. Szczegóły: AGENTS.md §7, PLAN.md §2. |
| D-021 | 2026-12-10 | W F0.3N, zgodnie ze zleceniem właściciela, zmieniono nazwę `tokenizer/utlis.py` na `tokenizer/utils.py`. Wyszukanie `utlis` w repozytorium wskazało trzy importy, wszystkie w `lunarlearn/tokenizer/`. Funkcje nadal są dostępne przez `lunarlearn.tokenizer`. |
| D-022 | 2026-12-10 | **Efekty uboczne backendu (K-054).** Import biblioteki niczego nie drukuje (informacje o urządzeniu tylko na żądanie, np. `device_name()`; ostrzeżenia przez `warnings` tylko przy realnym problemie). `use_cpu()` / `use_gpu()` nie zmieniają ponownie seeda (spójnie z D-014). Seed z configu jest ustawiany raz, przy imporcie backendu; później tylko przez `set_seed()`. Zadanie: F1.2. Seed CuPy doprecyzowuje D-028. |
| D-023 | 2026-12-10 | **Wyjątek od AGENTS.md §5 w F1.1.** Wykonawca planu F1.1 (typ N) może w `tests/test_imports.py` (1) przepinać wyłącznie tabele markerów (`_K00x_PACKAGES`, `_KNOWN_ERRORS`) na bieżącą blokadę importu z numerem K ze STATUS.md, bez zmiany asercji; (2) przyspieszyć test wg planu: domyślnie jeden podproces importujący wszystkie podpakiety i raportujący każdy z osobna, wariant „każdy pakiet w osobnym procesie” z markerem `slow`. Powód: markery są przypięte do dokładnego komunikatu błędu, a pełny import ~60 podpakietów w osobnych procesach przekroczy budżet 2 min. |
| D-024 | 2026-12-10 | **Python ≥ 3.10 zostaje** (`requires-python` bez zmian). K-034 naprawiane w F1.1 jawną krotką indeksów zamiast rozpakowania `*` w indeksie; zgodność składni sprawdza `ruff` z `target-version = "py310"`. |
| D-025 | 2026-12-11 | **Strażnik reguł importów** (decyzja właściciela przy akceptacji planu F1.1, D13). Wdrożono w `tests/test_import_rules.py` (`0585dc9`). Test AST sprawdza importowanie nazw z modułów definiujących także wtedy, gdy nazwa jest jednocześnie podmodułem i re-eksportem z pakietu-przodka. W grafie importów wykonywanych przy ładowaniu modułu (także w ciałach klas) jedyną wieloelementową silnie spójną składową tworzą `core.tensor.tensor`, `core.tensor.ops`, `core.tensor.utils`, `core.tensor.parameter` (D2). |
| D-026 | 2026-12-11 | **Własne kernele CUDA dla wybranych operacji** — w F8 jako zadanie [PLAN], po F1.8 i benchmarku z F4. Cel: wydajność na GPU i materiał edukacyjny. Operacje wybieramy według pomiarów, a czytelna wersja NumPy/CuPy zostaje. Szczegóły: PLAN.md §4, F8. |
| D-027 | 2026-12-11 | **Błędna konfiguracja jest zgłaszana** (właściciel przyjął uwagi z przeglądu F1.2). Ostrzeżenie: `LUNAR_CONFIG` wskazuje nieistniejący plik albo `device: gpu` bez CuPy. Wyjątek: `load_yaml_config(path)` i `--config` z nieistniejącym plikiem (`FileNotFoundError`, wcześniej pusty słownik) oraz błędne `device`, `seed`, `mixed_precision`, `autograd` lub YAML niebędący mapą (`ValueError`). Wdrożono w K-065. |
| D-028 | 2026-12-11 | **Seed CuPy przy pierwszym `use_gpu()`** (odpowiedź na Q-6, doprecyzowuje D-022). Import z `device: cpu` ustawia tylko seed NumPy i nie uruchamia CUDA. Pierwsze `use_gpu()` ustawia seed CuPy z bieżącego `SEED`, chyba że wcześniej wywołano `set_seed()` na GPU. Kolejne przełączenia nie zmieniają stanu RNG. `set_seed()` na GPU działa na oba generatory od razu, a na CPU ustawia NumPy, a CuPy przy najbliższym `use_gpu()`. Import z `device: gpu` ustawia oba. Zadanie: F1.8 (K-067). |
| D-029 | 2026-12-11 | **Hash tensora według tożsamości.** `Tensor.__hash__` zwraca `id(self)` jak w PyTorchu. Zbiory rodziców i odwiedzonych węzłów autogradu rozróżniają obiekty o takich samych wartościach. `Tensor.__eq__` wykonuje porównanie elementowe. Zadanie F1.3a (K-003). |
| D-030 | 2026-12-11 | **Promocja typów jak w PyTorchu.** Publiczne `promote_dtype` zwraca wspólny typ argumentów, a typy całkowite i bool nie poszerzają zmiennoprzecinkowych (int32 + float32 daje float32, a nie float64 jak w NumPy). Wcześniej zwracało tylko float32 lub float16. Wynik dla pary float16 i float32 się nie zmienił. Zmienia to typ wyniku `concatenate` i `einsum` oraz dokładność `+`, `*`, `matmul`, `dot` i `solve` w float64. Przegląd F1.3a (K-070). |
| D-031 | 2026-12-11 | **Maski są typu bool, jak w PyTorchu** (odpowiedź na Q-7). Porównania, operacje logiczne oraz `all` i `any` zwracają `Tensor` bool bez gradientu. Arytmetyka na masce stosuje D-030 (`mask * x` ma typ `x`), a `sum` maski liczy `True` w int64. Wdrożenie: F1.3N (K-069 razem z K-010). |
| D-032 | 2026-12-11 | **Zachowanie API po F1.3N i F1.3N-C.** (1) `clone` i zmiennoprzecinkowe `astype` są częścią grafu. `clone` jest tożsamością, a po rzutowaniu zmiennoprzecinkowym gradient przechodzi w typie źródła zgodnie z konwencją autogradu. `detach` odłącza kopię. Całkowite i boolowskie wyniki `astype` oraz `checkpoint` nie mają gradientu. (2) Publiczne `ensure_tensor(obj, dtype=None, like=None)` z `like` zachowuje dtype tablic NumPy/CuPy i skalarów NumPy, jeśli nie podano `dtype`. Zwykłe skalary i listy przyjmują typ tensora lub promują rodzaj wartości, np. `1 - mask` daje int64. Skalar całkowity w arytmetyce z tensorem całkowitym jest konwertowany w jego szerokości. (3) `sum` liczb całkowitych i masek daje int64. Dzielenie całkowite oraz `mean` masek i liczb całkowitych zwracają domyślny float. Obsługa takich wejść przez `mean` jest konwencją LunarLearn. (4) `ops.logical_not(a)` ma jeden argument. (5) Hook gradientu działa raz na przebieg `backward`, na sumie wkładów, także z rekalkulacji `checkpoint` i z różnych kopii compute. (6) `backward(grad)` sprawdza kształt `grad` i rzuca `RuntimeError`. |
| D-033 | 2026-12-11 | **Promocja w poszczególnych operacjach.** F1.3N zastosowało wspólny typ wyniku również w `where`, `stack`, `matmul`, `dot` i `solve`. `matmul`, `dot` i `solve` akceptują w LunarLearn mieszane typy i stosują promocję D-030. To rozszerzenie kontraktu tych operacji względem PyTorcha, którego standardowe wywołania wymagają zgodnych typów wejściowych. |
| D-034 | 2026-12-11 | **Gradient `clip`.** Dla wartości wewnątrz przedziału pochodna wynosi 1, a poza nim 0. Na obu granicach przyjmujemy 0 zgodnie z konwencją PyTorcha 2.15 (K-108, Z-013). |
| D-035 | 2026-12-11 | **Typ wyniku w grupie A.** `exp`, `log`, `sqrt`, `tanh`, `erf` i `erfc` promują typy całkowite i bool do domyślnego typu zmiennoprzecinkowego. `clip` zachowuje typ wejścia zmiennoprzecinkowego niezależnie od typu granic (skalar NumPy i tablica nie podnoszą float32 do float64, jak skalar w PyTorchu), a wejście całkowite lub bool z granicą ułamkową daje domyślny float (K-110). `abs` zwraca rzeczywisty moduł liczb zespolonych. `Tensor` przekazuje arytmetykę z tablicą NumPy po lewej do operatorów odbitych. Do jawnych wywołań zamiast ufunc NumPy służą operacje LunarLearn. |
| D-036 | 2026-12-11 | **Remis w `maximum` i `minimum` jak w PyTorchu** (decyzja właściciela po przeglądzie F1.4N-C). Gradient trafia do wybranego argumentu, a przy `a == b` każdy argument dostaje połowę. Wcześniej cały gradient dostawał lewy argument, więc pochodna ReLU w zerze zależała od kolejności argumentów. Spójne z D-034 (`clip`). Skutek dla ReLU: K-113 (K-112). |
| D-037 | 2026-12-12 | **Redukcje i kształty grupy B.** `cumsum` dla bool i int oraz `argmax` i `argmin` zwracają int64. Redukcje `max` i `min` dzielą gradient równo pomiędzy remisy jak `torch.amax` i `torch.amin`. `expand_dims(a, axis)` przyjmuje liczbę, krotkę lub listę osi określonych względem rangi wyjścia. `norm` liczy normę wektorową i przy `ord=2` dodaje `eps` pod pierwiastkiem. `normalize` i `l2_normalize` dodają `eps` do normy. Wdrożenie F1.5N. |
| D-038 | 2026-12-12 | **Weryfikacja `renorm` na progu przycinania (Q-9).** Właściciel zatwierdził przesunięcie wektora z progu wyłącznie w próbie różnic skończonych. Oryginalny punkt pozostaje w porównaniach z PyTorchem. |
| D-039 | 2026-12-12 | **`upsample` wymaga dodatniego całkowitego `scale_factor`** (zmiana z F1.6N, `e17ea43`, dopisana w F1.6N-C, bez osobnej decyzji właściciela). Inne wartości dają `ValueError`. Wcześniej forward biliniowy na CPU przyjmował też 1.5 i 2.0, ale wartości były błędne (K-155), a backward nie działał (K-157). Adnotacja typu od początku podawała `int`. |
| D-040 | 2026-12-12 | **Kształty w grupie C** (Z-022 i Z-024, F1.6aN, `f370f1e`). Jak w `torch.linalg.solve`, `b` o kształcie `(n,)` jest wspólnym wektorem, a dokładne dopasowanie do `a.shape[:-1]` oznacza wsad wektorów, także gdy `b` jest kwadratowe. Dla macierzy rozgłaszane są osie wsadu. `trace` przyjmuje wyłącznie macierze, również prostokątne. Inna ranga oraz zbyt duże okno `avg_pool2d` dają `ValueError`. Rozmiary okien i kroki normalizowane przez `_to_tuple` mogą być liczbami całkowitymi NumPy. Podpisy funkcji pozostały bez zmian. |
| D-041 | 2026-12-12 | **`solve` odrzuca układy bez typu zmiennoprzecinkowego** (odpowiedź na Q-10, dotyczy K-171). Gdy wspólny typ `a` i `b` według D-030 jest całkowity lub bool, `solve` rzuca `TypeError` z typami obu wejść, podobnie jak PyTorch odrzuca takie wywołanie. Mieszane pary, np. int64 z float32, działają nadal zgodnie z D-033. Wdrożono w F1.6bN (`8bb7b96`). |
| D-042 | 2026-12-12 | **Typ śladu i walidacja okien w grupie C** (F1.6bN, `8bb7b96`). Dla macierzy całkowitych i bool `trace` sumuje przekątną i zwraca skalar w `int64`, jak `sum`. `im2col` i `col2im` zgłaszają `ValueError` z oboma rozmiarami, gdy na dowolnej osi `dilation * (kernel_size - 1) + 1` przekracza rozmiar obrazu. Równość jest dozwolona. Cztery operacje kolumnowe przyjmują dodatnie `groups` typu `int` i `np.integer`. Podpisy funkcji bez zmian. |
| D-043 | 2026-12-12 | **Zachowanie operacji w F1.7N** (`172044c`). `ops.elu(a, alpha=1.0)` przyjmuje pochodną `alpha` w zerze, a `ops.stop_gradient(a)` korzysta z kopii `Tensor.detach()` z D-032. `nll_loss` oczekuje osi klas na pozycji 1, a `cross_entropy` korzysta z podanej osi klas. Jawne `epsilon` w `log_softmax` zostaje dodane do każdego przesuniętego wykładnika. `multinomial` losuje ze zwracaniem osobno w każdym wierszu i stosuje istniejącą ścieżkę softmax, gdy sumy wierszy odbiegają od 1. |
| D-044 | 2026-12-12 | **Zachowanie strat i operacji losowych po F1.7N i F1.7N-C** (wdrożone na polecenie właściciela po przeglądzie, `4b7afc5`). (1) `multinomial` dzieli każdy wiersz nieujemnych wag przez jego sumę, jak `torch.multinomial`, a ujemne, nieskończone lub zerowe wagi dają `ValueError`. Logity trzeba najpierw przepuścić przez `softmax`. Zastępuje to ścieżkę softmax z D-043. (2) `nll_loss` i `cross_entropy` wymagają etykiet o kształcie wyników bez osi klas. (3) `dropout` rzuca `ValueError` dla `keep_prob` spoza (0, 1], także w ewaluacji. (4) `sigmoid`, `softmax`, `log_softmax`, `log_sigmoid` i `nll_loss` promują typy całkowite i bool do domyślnego typu zmiennoprzecinkowego (jak D-035). (5) Straty binarne przyjmują etykiety bool i całkowite. (6) Zmiany z F1.7N nieopisane w D-043: `huber` ma skalę `delta * (abs(e) - delta / 2)`, `binary_cross_entropy_dice` przyjmuje logity, `epsilon` w `cosine_similarity` jest dolnym progiem każdej normy, a wynik nie jest przycinany do [-1, 1] (strata może wynieść ok. -4e-16), `relu` maski bool zwraca bool. |
| D-045 | 2026-12-12 | **Hooki i graf operacji (F1.7a).** Hook aktywacji otrzymuje wynik po podpięciu grafu. Złożenie wywołuje hooki każdego odrębnego wejścia tensorowego raz na wyniku końcowym. Ścieżka `dropout` bez maski i z hookiem podaje mu różniczkowalną kopię dla wejścia float lub complex, żeby hook mógł wykonać operację na wyniku bez ponownego wywołania tego samego hooka. |
| D-046 | 2026-12-12 | **Zakres etykiet klas (F1.7bN, `f54a3c1`).** `nll_loss` i `cross_entropy` zgłaszają `ValueError` z błędną etykietą i dozwolonym zakresem [0, C). Po kontroli kształtu `nll_loss` zawsze waliduje zakres dla niepustych etykiet. Na GPU sprawdzenie wykonuje jedną redukcję i jeden odczyt skalara. |
| D-047 | 2026-12-12 | **Powtórzone indeksy w `scatter`** (propozycja Claude Code przy przyjęciu Z-017, dotyczy K-138). Wygrywa ostatni zapis w kolejności C rozgłoszonych indeksów, na CPU i GPU. Gradient `src` trafia tylko do zapisu, który wygrał, a pozostałe zapisy dostają 0. PyTorch nie gwarantuje wyniku ani poprawnego gradientu w takim przypadku. Testy: F1.7e. Wdrożenie: F1.7eN (`29d1892`). |
| D-048 | 2026-12-12 | **Strona edukacyjna powstaje równolegle z biblioteką.** Wersja 1 obejmuje cały docelowy projekt, także funkcje, których nie ma jeszcze w kodzie (np. kernele CUDA). Angielska wersja jest główna, polska dostępna z przełącznika. Wyniki z LunarLearn trafiają do nazwanych slotów, a pusty slot mówi, na co czeka. Specyfikacja i status sesji: `docs/website/README.md`. Zmienia to kolejność z F9, gdzie strona była projektem po bibliotece. |
| D-049 | 2026-12-12 | **Urządzenia i seed** (F1.8, D5, D6, D9 i D10). Pomocniki backendu przyjmują `cpu`, `gpu` i alias `cuda`. Tablice z różnych urządzeń w jednej operacji dają `RuntimeError`. Przeniesienie jest jawne. Brak CuPy przy `use_gpu()` daje `ImportError`, brak karty daje `RuntimeError`. Przy starcie z YAML w obu przypadkach pozostaje CPU z ostrzeżeniem. D-028 obejmuje także pierwszy transfer na GPU przed `use_gpu()`. |
| D-050 | 2026-12-12 | **Konfiguracja i konteksty** (F1.8, D11 i D12). Z `lunarlearn.core` eksportowane są `apply_config`, `gpu_scope`, `mixed_precision`, `precision_scope` oraz `precision_and_device`. CLI działa po `apply_config(load_config())`. Brak klucza zachowuje wcześniejszą wartość. Błąd cofa zmiany. Konteksty przywracają urządzenie, typy i flagę mixed precision także po wyjątku. Domyślna precyzja dopuszcza float32 i float64. |
| D-051 | 2026-12-12 | **Czekający seed CuPy** (F1.8, Z-035, rozszerza D-028 i D-049). Oprócz `use_gpu()` i transferu na GPU stosuje go operacja losowa na danych z GPU, także przy backendzie CPU. To samo dotyczy powrotu na GPU przy wyjściu z kontekstu (K-212). Operacje na danych z CPU nie uruchamiają CUDA. |
| D-052 | 2026-12-13 | **Urządzenie tensora i gradientów** (F1.8, D1–D7). `Tensor(..., device=None)` zachowuje urządzenie tensora i tablicy CuPy, a dane hosta umieszcza na bieżącym urządzeniu. `Tensor.device` odczytuje urządzenie danych. `ensure_tensor(..., device=None)` z `like` korzysta z jego urządzenia. Operacje liczą na urządzeniu wejść, także po przełączeniu backendu, a funkcje tworzące bez wejść odczytują bieżące ustawienia. `backward` wymaga gradientu na urządzeniu wyniku. `to`, `cpu` i `cuda` zachowują graf dla kopii zmiennoprzecinkowych, gradient wraca na urządzenie i w typie źródła. Kopie całkowite i bool są odłączone. Brak zmiany zwraca `self`. |
| D-053 | 2026-12-13 | **Pamięć operacji kolumnowych** (F1.8, D13 i D14). Po `MemoryError` operacja zmniejsza partię o połowę, aż do jednej próbki. Usunięto `set_safety_factor` z publicznego API, `SAFE_FACTOR`, opcję `--safe_factor` i klucz z domyślnego YAML. W starszych plikach YAML `safe_factor` jest ignorowany. Stary silnik pozostaje do F1.9. |
| D-054 | 2026-12-13 | **Przenoszenie modelu** (F1.8, D8). `Stateful.to(device)` działa w miejscu i zwraca `self`. Przenosi stan modelu, w tym tablice, dane i gradienty tensorów, bez przechodzenia po grafie. Optymalizator przenosi się przez `optimizer.to(device)`. Przed tworzeniem leniwych wag na GPU trzeba też wywołać `use_gpu()`. Osobne `Tensor.to` zachowuje zasady D-052. |
| D-055 | 2026-12-13 | **Kontrola odczytów backendu** (F1.8, D15–D17). Testy operacji przełączają urządzenie w procesie pytest. Testowy YAML izoluje testy od ustawień użytkownika i zaczyna od float32, a fixture `lunar` ustawia float64. F1.9 usunęło `core/engine/`, dwa stare moduły konwolucji i ich wyłączenia. Strażnik wykrywa też pośrednie odczyty opisane w Z-043. |
| D-056 | 2026-12-13 | **Usunięcie starego silnika bez selektora fuzji i estymatora partii** (odpowiedź na Q-11, Z-044, uzupełnia D-005). Użytkownik wybiera stratę jawnie, jak w PyTorchu. Dla sigmoid + BCE i softmax + CE są to `BinaryCrossEntropyWithLogits` i `CrossEntropy`, podawane na logitach bez końcowej aktywacji. Pozostałe pary liczy zwykła strata po aktywacji, a połączony gradient wynika z reguły łańcuchowej w autogradzie. `safe_batch_size` zastępuje ponawianie z D-053. `check_for_fusion`, `fuse` i `safe_batch_size` znikają bez następców w API. |
| D-057 | 2026-12-13 | **Stan skalera dynamicznego** (F1.10, K-241). `DynamicLossScaler.state_dict()` zapisuje stan między krokami optymalizatora. `load_state_dict(state)` odtwarza w tym samym obiekcie bieżącą skalę, `temp_scale`, mnożnik, granice, interwał i licznik poprawnych kroków. Istniejące `get_config` i `from_config` zachowują swój format. |
| D-058 | 2026-12-13 | **Osobna aktualizacja skali i redukcje w float32** (odpowiedź na Q-12, K-246–K-250). Obie zmiany są zgodne z PyTorchem. (1) `unscale_grads` i `step_if_ready` nie zmieniają skali. Zmienia ją `amp.update_scale()` (na skalerze `update()`), wywoływane raz po krokach wszystkich modeli. Własna pętla treningowa z AMP musi je dodać. Powtórzone odskalowanie lub krok tego samego modelu przed aktualizacją zgłasza `RuntimeError`, jeśli stratę przeskalowano. (2) Operacje z `REDUCE_FP32` i `nll_loss` zwracają typ mastera (domyślnie float32) także dla wejść float16, mimo większego zużycia pamięci. Wyniki całkowite bez zmian. Wdrożono w F1.10aN (`267fb8a`), potwierdzono na CPU i GPU. |
| D-059 | 2026-12-13 | **Extra `data` dla zbiorów danych** (odpowiedź na Q-5, K-059). `pyproject.toml` dostanie extra `data` = Pillow, SciPy, NLTK. Importy zostają leniwe, a brak pakietu daje błąd z poleceniem instalacji. Rdzeń, w tym `erf`, nie używa SciPy (Z-015). Wdrożenie: F6. |
| D-060 | 2026-12-13 | **Autograd tylko dla liczb rzeczywistych** (odpowiedź na Q-8, K-109). Obliczenia w przód na liczbach zespolonych pozostają dozwolone. `requires_grad=True` dla tensora zespolonego i `backward` przez wynik zespolony zgłaszają czytelny błąd zamiast zwracać gradient bez sprzężenia. Biblioteka nie używa nigdzie autogradu zespolonego. Wdrożono w F3.2N (`f5166ef`). |
| D-061 | 2026-12-13 | **Moduły i wagi jak w PyTorchu** (K-260–K-266). `parameters()` i `train`/`eval` obejmują całe drzewo, także listy i Parameter wprost w Module, a wspólna waga pojawia się raz. Nazwy to ścieżki dla `get_submodule`, np. `0.W` w `Sequential`. `state_dict()` zwraca niezależną kopię, a stan wczytany do leniwej warstwy działa od pierwszego forwardu. Wagi mają układ `(out, in, *kernel)` i z niego wynika fan_in, a `gain` działa dla każdej inicjalizacji. Wdrożenie drzewa modułów i stanu: F2.1N (`7a20f74`) i F2.1aN (`fe772b2`). Inicjalizacje wdrożono w F2.2N (`07f318c`). F2.3N (`f71e81f`) inicjalizuje `Dense` w układzie (out, in) i transponuje wynik do zapisu wyłącznie dla `transpose_weight=True`. F3.3N (`43794ed`) inicjalizuje `Conv1D`–`Conv3D` osobno dla każdej grupy. F3.7N (`68a9255`) liczy fan dla jednej grupy również w Transpose przed zamianą osi kanałów. F3.15N (`6f5fbd4`) inicjalizuje wejścia komórek w układzie (hs, n_in) przed transpozycją. |
| D-062 | 2026-12-13 | **`Parameter.to_compute()` rzutuje tylko wewnątrz aktywnego `autocast()`** (K-252), jak w PyTorchu. Samo `mixed_precision: true` bez `autocast` nie zmienia typu wag. Dotąd decydowała tylko flaga, więc wagi były w float16 mimo wyłączonego skalowania straty. Pięć testów, które zakładały stare zachowanie, dostosowano w F2.7. Wdrożono w F2.7N (`04e39dc`). |
| D-063 | 2026-12-13 | **Zanik wag** (K-270, K-271, K-288). Optymalizator z argumentem `weight_decay` stosuje go bez ustawiania `enable_weight_decay`. Zanik liczy się od wag sprzed kroku: θ ← θ(1 − lr·wd) − lr·u, jak w publikacji o AdamW i w PyTorchu. Licznik kroków do korekcji obciążenia jest osobny dla każdego parametru. Wdrożenie: F2.5N, pozostałe optymalizatory w F3.20N–F3.22N. |
| D-064 | 2026-12-13 | **Kontrakt pętli treningowej** (K-280, K-282–K-285, K-289). `GradientProcessor.accumulate()` liczy wykonane `backward`, a `process()` wywołuje się raz na krok, po odskalowaniu. Gradient jest średnią z faktycznej liczby partii, więc niepełna grupa na końcu epoki też daje poprawny krok. NaN/inf jest wykrywany przed clippingiem, a odrzucony krok zeruje gradienty. `evaluate` waży wyniki liczbą próbek i przywraca tryb modelu. `train(epochs=n)` oznacza łączną liczbę epok. Model nie musi przyjmować `return_activations`. Wdrożono w F2.6aN i F2.7N (`04e39dc`). |
| D-065 | 2026-12-13 | **Cykle w `state_dict()`** (K-302, Z-052). Odwołanie do modułu, który jest właśnie zapisywany (np. `child.parent`), jest pomijane zamiast kończyć się `RecursionError`. Nic nie przepada, bo stan tego modułu jest już w wyniku, a `load_state_dict` zostawia brakujący atrybut bez zmian. Moduł współdzielony bez cyklu nadal zapisuje się pod każdą ścieżką. To świadoma różnica: PyTorch zgłasza tu `RecursionError`. Tak samo cykle obsługują już `parameters()`, `repr` i `Stateful.to()`. Wdrożenie w F4.1N. |
| D-066 | 2026-12-13 | **Konfiguracja `Dropout` poza stanem warstwy** (F2.3aN, K-325). `keep_prob` jest skalarem Pythona ustawianym przy tworzeniu warstwy. Nowy stan `Dropout` nie zawiera `keep_prob`, a klucz ze starego stanu nie zmienia ustawienia warstwy. |
| D-067 | 2026-12-14 | **DataLoader (F2.6N)**. Ostatni argument `drop_last=False` pozwala pomijać niepełną partię. Konwersja na tensor zachowuje typy obrazów i etykiet. Loader losuje kolejność na aktywnym backendzie, a funkcje wczytujące zbiory na hoście używają NumPy. |
| D-068 | 2026-12-14 | **Uzupełnienie D-064 (F2.6b, K-342, K-344)**. `GradientProcessor` odczytuje opcje ze słownika w chwili użycia. `nan_inf_policy`, `noise_std`, `noise_decay` i `ema_decay` pozostają dostępne do odczytu. Konstruktor i `process()` odrzucają nieznaną politykę przez `ValueError` przed zmianą stanu grupy. Po każdym `backward()` trzeba wywołać `accumulate()`. Bez zarejestrowanej partii `process()` zgłasza `RuntimeError`. Tylko „skip” zwraca False i pozostawia sumy gradientów do wyzerowania przez pętlę. |
| D-069 | 2026-12-14 | **Uzupełnienie D-064 (F2.8a, K-347–K-349)**. Po wyjątku w pętli partii lub przy kroku niepełnej grupy `train()` odrzuca oczekujące gradienty, zeruje licznik, kończy skalowanie AMP i zgłasza pierwotny wyjątek. Wykonane kroki pozostają w mocy. Bez odskalowania skala i licznik wzrostu pozostają bez zmian. Każda epoka wymaga nowego przejścia po `train_loader`. Brak partii powoduje `ValueError` przed walidacją. Pusta ani przerwana epoka nie trafia do historii i nie zwiększa `trained_epochs`. |
| D-070 | 2026-12-14 | **`backward()` zwalnia graf** (odpowiedź na Q-13, K-354), jak w PyTorchu. Po przejściu wyniki pośrednie tracą powiązania z grafem i znikają od razu, a nie dopiero przy `gc`. `retain_graph=True` zachowuje graf. Drugi `backward` na zwolnionym grafie zgłasza `RuntimeError`. Próba na kopii: z 1047 testów padło 5, bo świadomie wołają `backward` dwa razy. Wdrożono w F3.1N (`3930b3f`). Graf jest zwalniany także po wyjątku w trakcie przebiegu. |
| D-071 | 2026-12-14 | **`padding="same"` daje ⌈n/stride⌉** (odpowiedź na Q-14, K-356) w konwolucjach i poolingu. Łączny padding to `dilation·(k−1)`, po lewej `total // 2`, po prawej reszta. Dla stride 1 to dokładnie PyTorch. PyTorch nie pozwala na „same” przy stride > 1, więc tu przyjęto rozszerzenie tej samej reguły. Dla nieparzystych jąder bez dylatacji daje zwykłe `k // 2`. Wdrożono dla `Conv1D`–`Conv3D` w F3.3N (`43794ed`). W poolingu wdrożono w F3.4. Konwolucje transponowane opisuje D-079. |
| D-072 | 2026-12-14 | **Optymalizatory zgodne z `torch.optim`** (odpowiedź na Q-15, K-374–K-383), a gdy odpowiednika nie ma, z publikacją i oficjalną implementacją. `Muon` zostanie napisany od nowa, bo obecny nie ortogonalizuje aktualizacji (wyrocznia `torch.optim.Muon`). Wzór `SGDMomentum` zostaje (Z-032). F3.20N (`db7e63d`) zmienia wyniki. `Nadam` przyjmuje nowy końcowy argument `momentum_decay=4e-3` i koryguje gradient oraz moment iloczynami μ do t i t+1. `AdaBound` obcina skorygowany krok przed mnożeniem przez m. `LAMB` liczy iloraz norm bez dodatkowego ε, przy zerowej normie używa 1. `RAdamW` aktualizuje wagi, a oba warianty RAdam rektyfikują dopiero dla ρ_t > 5 z czynnikiem √(1−β₂ᵗ)/(√v + ε). Wszystkie osiem klas zachowuje ustawienia warstwy przy delegowaniu i liczy zanik od starych wag, także `RMSProp` stosuje go tylko raz. Korekta momentów używa liczników parametru (D-063). F3.21N (`3682ee5`) zmienia wyniki siedmiu klas. Adan zaczyna od Δg=0 i uśrednia (g+β₂Δg)², QHAdam(W) miesza skorygowane momenty, Lion zapamiętuje średnią z β₂. Oba Rangery używają powyższego RAdam i synchronizują wagi w miejscu według lokalnego licznika. Ranger21 może też użyć Adama, stosuje norm loss na jednostkę i EMA po synchronizacji. AdaNorm realizuje AdamNorm niezależnie od use_plus (D-109). Siedem klas zachowuje kontekst warstwy i stosuje zanik raz przed krokiem. Granice AdaBound podążają za lr optymalizatora, a LAMB włącza zanik do kierunku przed liczeniem norm (wyjątek od D-063, D-108). F3.22N (`8187149`) kończy naprawy, zob. D-113. |
| D-073 | 2026-12-14 | **Domyślne ustawienia normalizacji jak w PyTorchu** (odpowiedź na Q-16, K-362, K-365). `LayerNorm()` normalizuje ostatnią oś (`axis=-1`), więc waga nie zależy od długości sekwencji, a pozycja nie widzi przyszłości. BatchNorm zapisuje w `running_var` wariancję nieobciążoną i ma `epsilon=1e-5`. Wdrożenie: F3.5N (`933afd6`, BatchNorm) i F3.8N (`558fdab`, LayerNorm). |
| D-074 | 2026-12-14 | **`Transformer` zwraca logity** (odpowiedź na Q-17, K-412) zamiast wyniku softmaxu, zgodnie z D-056. Wdrożenie: F3.11N (`6fa6b57`). |
| D-075 | 2026-12-14 | **Schedulery w treningu** (odpowiedź na Q-18, K-384–K-386). `Trainer` podaje schedulerom krokowym globalny numer wykonanego kroku optymalizatora, a epokowym numer epoki, oba od 0. Rozgrzewka zaczyna od wartości większej od 0. `ReduceLROnPlateau` i `AdaS` dostają na końcu epoki stratę walidacyjną, a bez walidacji treningową. W F3.24N (`e4bce68`) `Trainer.trained_steps` liczy udane aktualizacje przez wszystkie epoki i wywołania `train()`. Przed pierwszym forwardem każdej grupy akumulacji (także niepełnej) `step` i dawny `batch` dostają ten licznik. Po odrzuceniu następna grupa dostaje ten sam indeks. Zwykłe schedulery epokowe działają na początku epoki. Po walidacji `SchedulerManager.step(metric=...)` przekazuje stratę tylko przy `requires_metric is True` (także w GradualWarmup), bez walidacji średnią stratę partii z historii. |
| D-076 | 2026-12-14 | **Przegląd C dopisuje testy** (odpowiedź na Q-19). Przegląd może sam dodać brakujący test, jeśli przechodzi on na obecnym kodzie i pada na uszkodzeniu, które ma wykrywać. Robi to w osobnym commicie `<ID>-C`, bez zmian w kodzie biblioteki i w istniejących testach. Nowy błąd nadal trafia do K i osobnego zadania. Zasada: AGENTS.md §5 pkt 11, szablon PLAN.md §5.4. |
| D-077 | 2026-12-14 | **Ustalenia do planu F3.** (1) K-015: `SpectralNorm` liczy W/σ operacjami z grafu, a u i v są odłączone, więc `skip_grad` nie będzie implementowane. (2) Regularyzatory czytające `layer.A` (K-398) przechodzą do F4. (3) Osobnego pomiaru wydajności GPU przed F3 nie będzie. (4) Reguła ruff Z-005 zostaje bez zmian. |
| D-078 | 2026-12-14 | **Merge `rework` → `main` po M1** wykonany w F2.9 na polecenie właściciela, jako commit merge, bez pusha. Reguła „nigdy nie commituj na `main`” z AGENTS.md obowiązuje dalej. Każdy następny merge wymaga osobnego polecenia. |
| D-079 | 2026-12-14 | **`padding="same"` w konwolucjach transponowanych daje n·stride** (odpowiedź na Q-20, K-418), więc dekoder wraca do rozmiaru enkodera. Warstwa jest sprzężeniem konwolucji „same” z D-071: z pełnego wyniku o długości (n − 1)·s + d·(k − 1) + 1 odrzuca d·(k − 1) // 2 pozycji po lewej i zostawia następne n·s. Gdy po prawej brakuje pozycji, wynik uzupełniają zera przed dodaniem biasu, jak `output_padding` w PyTorchu. PyTorch nie ma tego trybu. Wdrożono w F3.7N (`68a9255`). |
| D-080 | 2026-12-14 | **Zgoda na zmianę testu w F3.1N.** `test_module_moves_shared_state_and_cycles_without_following_graph` (`tests/core/test_stateful.py:35`) sprawdza `_prev` po `backward`, więc woła go z `retain_graph=True`. Asercje bez zmian. Test ma marker `gpu`, dlatego nie wykryły go próba F2.9 ani F3.1. |
| D-081 | 2026-12-15 | **`frozen` w BatchNorm jak w PyTorchu** (odpowiedź na Z-076, K-441). `frozen` i `freeze()` blokują tylko zmianę `W` i `b`. Wartości bieżące aktualizują się w każdym forwardzie w trybie treningu, jak w PyTorchu przy `requires_grad=False`. Do ich zamrożenia służy `eval()`. Docstring to opisuje, a test sprawdza. Wdrożenie: F3.8 i F3.8N. |
| D-082 | 2026-12-15 | **Dylatacja przed biasem w Conv1DTranspose–Conv3DTranspose** (polecenie F3.7N, K-360). Tak jak w Conv2D po `groups` występują `dilation=1` i `bias=True`. Dotychczasowy ostatni argument pozycyjny `bias` należy podać po nazwie. |
| D-083 | 2026-12-15 | **Normalizacje w `autocast` liczą w float32** (odpowiedź na Z-080, K-446). LayerNorm, GroupNorm, InstanceNorm, RMSNorm i BatchNorm rzutują wejście na `backend.DTYPE` i liczą statystyki, `+ epsilon`, pierwiastek i przekształcenie afiniczne bez rzutowania do float16, jak `layer_norm` i `group_norm` w PyTorchu. Wynik ma typ `backend.DTYPE`, gradient wejścia typ wejścia. Polityka `amp` (`add` w FP16_SAFE) zostaje bez zmian. Wdrożenie: F3.8a. |
| D-084 | 2026-12-15 | **Embedding** (polecenie F3.9N, K-294). Argument `padding_idx` jest opcjonalny i domyślnie ma wartość `None`. Dotychczasowe wywołania z indeksem pozostają poprawne. |
| D-085 | 2026-12-15 | **Uwaga krzyżowa bez pozycji** (odpowiedź na Q-21, K-466). `MultiHeadAttention` z `context` nie stosuje `pos_mode` rotary, alibi ani relative. Pozycje działają tylko w uwadze własnej, jak w T5 i w publikacjach RoPE i ALiBi. Dekoder liczy uwagę krzyżową w każdym kroku bez cache albo z cache K i V kontekstu zapisanym raz. Wdrożenie: F3.11N (`6fa6b57`). |
| D-086 | 2026-12-15 | **Odległości poza tabelą `rel_bias` przycinane** (odpowiedź na Q-22, K-468). W trybie relative odległość i − j jest przycinana do ±(max_len − 1), więc dalsze pary dostają wartość brzegową tabeli dla swojego znaku, jak u Shaw et al. (2018). `MultiHeadAttention` przyjmuje opcjonalne `max_len` dla tego trybu, a `None` zostawia zakres z pierwszego wywołania. Wdrożenie: F3.14a. |
| D-087 | 2026-12-16 | **Zdalne GPU: RTX 4090 na RunPod jako runner** (polecenie właściciela przed F3.13). Agenci pracują lokalnie. `scripts/remote_gpu.py` kopiuje drzewo robocze na pod przez SSH (alias `lunarlearn-gpu`) i uruchamia tam komendy, także w tle (`start`/`status`/`log`/`stop`). Środowisko poda instaluje `scripts/remote_gpu_setup.sh` (Miniforge, Python 3.12, PyTorch CPU, CuPy z bibliotekami CUDA 12.6 z pip, `CUPY_TF32=0`), wszystko na trwałym `/workspace`. Pod tworzy, uruchamia i zatrzymuje tylko właściciel. Agent nie instaluje na nim niczego poza `setup` i nie przenosi tam kluczy. Poda wymagają prompty z dopiskiem „pod RTX 4090”, a także treningi, pomiary AMP i wydajności oraz przebiegi dłuższe niż ~10 min na GTX 1060. Szybkie `pytest -m gpu` dalej działa lokalnie, a wyniki z GPU mają oznaczenie karty. Zasady: AGENTS.md §4.1. Kroki właściciela: `docs/REMOTE_GPU.md`. |
| D-088 | 2026-12-16 | **Agent włącza i wyłącza pod przez MCP RunPod** (polecenie właściciela, zmienia D-087 w części „pod uruchamia i zatrzymuje tylko właściciel”). Claude Code i Codex mają hostowany serwer MCP `runpod` (`https://mcp.runpod.io/`, logowanie OAuth, bez pluginu ze skillami). Agent działa tylko na podzie o ID zapisanym przez właściciela (`python scripts/remote_gpu.py pod`). Pod włącza dopiero przed przebiegami, odczytuje IP i port zmapowany na 22/tcp i zapisuje je przez `pod --address`. Gdy zadania w tle się skończą albo nastąpi przerwa ≥ 30 min, zatrzymuje poda (stop, nigdy terminate). Pod, który działał już przed startem agenta, zostaje włączony. Wolno: odczyt i start/stop tego poda. Nie wolno: tworzyć, usuwać ani zmieniać podów, wolumenów, szablonów, endpointów, sekretów i ustawień konta. `exec-pod` jest zablokowany, bo komendy idą przez skrypt. Te granice wymuszają też reguły deny i allowlisty w konfiguracji obu agentów (`docs/REMOTE_GPU.md` §4). Raport podaje okres pracy poda i jego stan końcowy. Zasady: AGENTS.md §4.1. |
| D-089 | 2026-12-17 | **Zdalne GPU po pierwszej weryfikacji** (właściciel przyjął Z-089, Z-090 i Z-091 w wariancie z podem włączonym między przebiegami, zmienia D-088 w części „przerwa ≥ 30 min”). (1) Claude Code uruchamia `scripts/remote_gpu.py` w narzędziu PowerShell, nie Bash (K-472). Naprawa skryptu to osobne małe zadanie S. (2) Agent włącza pod przez `pod-action` z `body.stopAt`: teraz + łączny przewidywany czas przebiegów sesji + ≥ 1 h zapasu. RunPod zatrzyma pod sam, gdy sesja się przerwie. Agent nie przedłuża `stopAt` (`update-pod` zablokowany). (3) W trakcie sesji pod zostaje włączony między przebiegami, także podczas dłuższej pracy nad kodem, bo zatrzymany pod jest przypięty do hosta, a ponowny start może nie dostać GPU. Agent zatrzymuje go po ostatnim przebiegu sesji. Network Volume nie wprowadzamy. Raport podaje okres pracy poda, `stopAt` i stan końcowy. Zasady: AGENTS.md §4.1, `docs/REMOTE_GPU.md` §8. |
| D-090 | 2026-12-17 | **Pod tworzy i zatrzymuje właściciel** (właściciel przyjął Z-092 i Z-093; zmienia D-088 i pkt 2–3 D-089, pkt 1 D-089 zostaje). Zatrzymanego poda nie da się ponownie uruchomić, także z Network Volume. (1) Przed każdym zadaniem z dopiskiem „pod RTX 4090” właściciel tworzy nowy pod na Network Volume `77rwos9kxi` (EU-RO-1) ze środowiskiem i zapisuje jego ID i adres (`pod --id`, `pod --address`, opcjonalnie `~/.ssh/config`). (2) Agent nie włącza, nie zatrzymuje i nie restartuje poda. Przez MCP tylko odczytuje stan i adres (`get-pod`), a adres różny od zapisanego może zapisać przez `pod --address`. Jeśli pod nie działa, agent robi resztę lokalnie i zgłasza potrzebę nowego poda. `stopAt` nie jest używane. (3) Po zadaniu pod zostaje włączony, a zatrzymuje go albo usuwa właściciel. Raport agenta podaje czasy przebiegów, zadania w tle i stan poda. (4) W Claude Code `pod-action` jest w deny. (5) Z-093: osobne małe zadanie S zmierzy wpływ sieciowego `/workspace` na czas testów GPU. Zasady: AGENTS.md §4.1, `docs/REMOTE_GPU.md` §5 i §8. |
| D-091 | 2026-12-17 | **Graf bez `backward` zwalnia się bez `gc`** (punkt kontrolny F3.14, K-421, Z-066). Reguła wsteczna operacji dostaje gradient wyniku jako argument (`_backward(grad)`) zamiast czytać `out.grad`, więc domknięcie nie trzyma `out` i nie ma cyklu `out` ↔ `_backward`. Graf, którego nikt nie przepuści przez `backward`, znika razem z ostatnią referencją do wyniku, jak w PyTorchu. Pomiar F3.14: forward poza `no_grad()` trzymał 0,5–1,3 GiB na partię aż do `gc`. Wdrożono w F3.14b. Ewaluację i obliczenia pomocnicze (statystyki, iteracje, próbki) nadal warto wykonywać w `no_grad()`, aby nie budować zbędnego grafu. |
| D-092 | 2026-12-17 | **Kontrakt `Reshape`** (punkt kontrolny F3.14, K-456). Cel obejmuje oś partii, jak dziś w docstringu i testach F3.9 (`A_prev.reshape(*shape)`). `output_shape` po `initialize(input_shape)` to cel bez pierwszego elementu, z wyliczonym −1, gdy pierwszy element celu to −1, a pozostałe są stałe, np. `Reshape(-1, 3, 4).initialize((12,))` → (3, 4). W pozostałych przypadkach (np. `Reshape(-1)`, który łączy oś partii, albo stała pierwsza oś) `output_shape` wynosi `None`, a docstring to opisuje. Wariant jak w Kerasie (cel bez osi partii) odrzucony, bo zmienia API i istniejące testy. Wdrożenie: F3.14a. |
| D-093 | 2026-12-17 | **M3 osiągnięty** (punkt kontrolny F3.14). Właściciel uznaje próbki z F3.13 (RTX 4090, RunPod, bez AMP i z AMP, prompt `ROMEO:`) za sensowny tekst. Eksport `home.milestones` (W3) ustawia dla M3 `status: reached` na podstawie tej decyzji (`docs/website/pages/home.md` §9). |
| D-094 | 2026-12-17 | **Podział testów GPU** (punkt kontrolny F3.14, doprecyzowuje D-087). Lokalnie na GTX 1060 agent uruchamia `pytest -m "gpu and not slow"` (ok. 2 min). Pełne `pytest -m gpu`, z testami treningowymi `slow`, idzie na pod (107 s na RTX 4090 wobec 685 s lokalnie). Zadanie bez poda uruchamia lokalnie także `slow and gpu` tylko w swoim zakresie. Zasady: AGENTS.md §4.1. |
| D-095 | 2026-12-18 | **Regresja rozgrzewki `CheckpointBlock` i walidacja `max_len`** (właściciel przyjął Z-096 zgodnie z rekomendacją, przegląd F3.14a-C). Nowe małe zadanie F3.14d (T+N, Codex · medium) po F3.14c naprawia K-473 i K-474. `CheckpointBlock` rozgrzewa leniwe wagi tylko przy pierwszym forwardzie bloku (flaga), z warunkiem z F3.9N bez wymogu liścia. `MultiHeadAttention` odrzuca `max_len`, które nie jest `None` ani dodatnią liczbą całkowitą. Na polecenie właściciela F3.14d obejmuje też przekazanie `max_len` z `Transformer` do MHA: `EncoderBlock` i `DecoderBlock` dostają `max_len=None` jako ostatni argument i przekazują go do MHA uwagi własnej, a `Transformer` przekazuje swoje `max_len` (domyślnie 512) do bloków. W trybie relative tabela obejmuje wtedy odległości do ±(max_len − 1) zamiast zakresu z pierwszego wywołania. To zmiana publicznego API bloków. `ViT` zostaje bez zmian (F3.19). |
| D-096 | 2026-12-18 | **PowerShell i Git Bash** (F3.14c, zmienia pkt 1 D-089). Po naprawie K-472 Claude Code może uruchamiać `scripts/remote_gpu.py` w obu powłokach. Zasady obsługi poda z D-090 pozostają bez zmian. |
| D-097 | 2026-12-18 | **RecurrentDropout bez autocast** (F3.15N, K-351, D-062). Właściciel zezwolił na zmianę oczekiwanego typu w `tests/core/tensor/test_utils.py`. Przy float32 oba ustawienia flagi mixed_precision dają maskę i skalę float32 poza autocast. |
| D-098 | 2026-12-18 | **Stan warstw rekurencyjnych i kopie wag** (właściciel przyjął Z-097 zgodnie z rekomendacją, przegląd F3.15N-C). Nowe zadanie F3.15a (T+N, Codex · high, przegląd C: Claude Code · high) przed F3.16, zgodnie z kolejnością numeracji, naprawia K-477–K-479. (1) Stan stateful (`h_state`, `c_state`) nie należy do `state_dict()` i nie jest wczytywany, jak w Keras i PyTorch. Zeruje go tylko `reset_state()`. (2) Zapisany albo jawny stan o kształcie innym, niż wymaga wejście, daje `ValueError` z oboma kształtami i wskazaniem `reset_state()`. Warstwa nie zeruje stanu sama, bo ciche zerowanie ukrywa pomyłkę. (3) RNN, LSTM i GRU liczą wagi do obliczeń raz na sekwencję, publiczne podpisy bez zmian. ConvLSTM zostaje przy kopii w każdym kroku: wagi to 0,3% pamięci kroku (3 → 32 kanały, partia 8, 32 × 32, GTX 1060), a zmiana wymagałaby `conv_nd.py`. Zmiana zawartości `state_dict` warstw rekurencyjnych dotyczy publicznego API. |
| D-099 | 2026-12-18 | **Para (h, c) w `initial_state` LSTM** (właściciel przyjął Z-098 zgodnie z rekomendacją, przegląd F3.15a-C). K-480 trafia do F3.26 i F3.26N, bo w F3 nie ma już zadania z warstwami rekurencyjnymi. `LSTM` sprawdza przed rozpakowaniem, że stan to para, i zgłasza `ValueError` z tą informacją. Komunikat o złym kształcie stanu LSTM nazywa element (h albo c) i podaje oba kształty. RNN i GRU bez zmian. |
| D-100 | 2026-12-19 | **Walidacja argumentów konstruktorów strat** (właściciel przyjął Z-099, przegląd F3.16-C). K-482 trafia do F3.25 (pkt 8) i F3.25N, bo `nn/loss/loss.py` nie należy do innego zadania F3. `ValueError` z nazwą, wartością i zakresem, także dla NaN: `Huber` `delta > 0`, `Focal` `alpha > 0` i `gamma >= 0`, `Dice` `smooth >= 0` (przy 0 docstring opisuje NaN dla pustej maski i zerowej predykcji), `KLDivergence` `0 < eps < 0.5`, `CosineSimilarity` i `IoU` `eps > 0`, `Triplet` `margin > 0` (jak `F.triplet_margin_with_distance_loss`) i `eps >= 0`. Wartości domyślne bez zmian. |
| D-101 | 2026-12-19 | **ResBlocki według publikacji** (właściciel przyjął Q-23 z rekomendacją i Z-100, przegląd F3.17N-C). (a) PreAct: projekcja 1×1 bez normy na relu(norm1(x)), skrót tożsamościowy na x (He i in. 2016, K-484). (b) Wide: blok pre-activation jak WRN (Zagoruyko i Komodakis 2016), projekcja 1×1 bez normy na wejściu po pierwszej normie i aktywacji, bez aktywacji po sumie i bez nowego argumentu dropoutu (K-485). Bloki post-activation (Basic, Bottleneck, ResNeXt, SE) zostają przy projekcji z normą (K-401). (c) ResNeXt: domyślne `bottleneck_ratio=2`, jak ResNeXt-50 32×4d (K-487, zmiana domyślnej wartości API). (d) Bottleneck: ResNet v1.5 ze stride w 3×3, jak torchvision, z którego pochodzą publiczne wagi. Odwraca wybór v1 z F3.17N (K-483 → K-489). Ponadto konwolucje bloków i projekcji mają `bias=norm_layer is None`, jak w implementacjach referencyjnych (K-486), a konstruktory walidują argumenty (K-488). F3.17a może zmienić w `tests/nn/resblocks/test_resblocks.py` wyrocznię `_reference` i pomocnika `_check` tylko dla tych form oraz liczbę norm w `test_restore_sequential`. Wdrożono w F3.17a (testy `7f08760`). |
| D-102 | 2026-12-19 | **Bloki Inception według publikacji** (właściciel przyjął Q-24 z rekomendacją i Z-103, przegląd F3.18N-C). (a) `InceptionResNetBlock` i `InceptionResNeXtBlock` jak Inception-ResNet-A (Szegedy i in. 2017, rys. 10 i 16): po złączeniu gałęzi liniowa konwolucja 1×1 `expand` (z biasem, bez normy i aktywacji) z sumy szerokości gałęzi do liczby kanałów wejścia, skrót zawsze tożsamościowy, wynik `activation(x + scale·expand(cat(gałęzie)))`. Blok zachowuje liczbę kanałów, a residuum może być ujemne (K-499). `expand` powstaje w `initialize(input_shape)` przy pierwszym forwardzie, więc stan wczytany wcześniej trafia do niej przez mechanizm `BaseLayer`. Projekcja skrótu z F3.18N (`shortcut`, K-496) znika. To zmiana zachowania i stanu API. Gałęzie bez zmian: gałąź 5×5 w InceptionResNet zostaje, odstępstwo opisuje docstring. (b) Konwolucje gałęzi we wszystkich czterech blokach mają domyślnie `bias=norm_layer is None`, jak D-101 i `BasicConv2d` w torchvision (K-500). `InceptionV1Block` dostaje domyślne `bias=None` oznaczające tę regułę, a jawne True i False działają jak dotąd. To zmiana domyślnej wartości API. `train/models/vision/googlenet.py` przejmuje ją bez zmian kodu (L1 w F7). (c) `AuxiliaryClassifier.weight` to liczba Pythona, jak `DeepSupervision.global_weight` (K-501). (d) Docstringi Inception i czterech bloków w formacie NumPy-style, ze źródłem i odstępstwami (K-498). F3.18a może zmienić w `tests/nn/inception/test_inception.py` wyrocznię `_reference` tylko dla formy bloków rezydualnych i domyślnego biasu oraz dodać `norm_layer=None` w `test_settings` (przy normie `b` nie istnieje), jak F3.17a. Wdrożono w F3.18a (testy `46cc874`). |
| D-103 | 2026-12-19 | **GoogLeNet w zoo według torchvision** (właściciel przyjął Z-104 i wybrał wariant z K-503, przegląd F3.18a-C). `train/models/vision/googlenet.py` odpowiada `torchvision.models.googlenet` (0.20.1) z `aux_logits=False`, żeby dało się wczytać jego wagi: gałąź „5×5” bloków Inception z jądrem 3×3, konwolucje łodygi bez biasu przy normie (K-502), BatchNorm2D z `epsilon=1e-3`, max pool łodygi i między etapami 3×3/2 z `ceil_mode=True` bez paddingu, pool przed etapem 5 2×2/2 z `ceil_mode=True`, dropout 0,2 (`keep_prob=0.8`), bez głowic pomocniczych. Liczba parametrów 6 624 904 dla 1000 klas. `pretrained=True` dalej zgłasza błąd (D-010), więc bez `transform_input`. Dwie zmiany API potrzebne do tego wariantu: (a) `InceptionV1Block` dostaje argument słownikowy `kernel_5x5=5` (rozmiar jądra drugiej konwolucji gałęzi 5×5; domyślnie jak w publikacji, zoo podaje 3, padding `"same"` bez zmian), docstring opisuje go jako odstępstwo torchvision; (b) `MaxPool2D` i `AveragePool2D` dostają `ceil_mode=False` jak w PyTorch: liczba wyjść ceil((n + 2p − k)/s) + 1, przy czym ostatnie okno musi zaczynać się w wejściu lub w lewym paddingu, testowane wyrocznią torch (wynik i gradient, także `AveragePool2D` z paddingiem). Domyślne wartości nie zmieniają dotychczasowego zachowania. Zadanie: N dla GoogLeNet w szkicu F7 (Z-104). |
| D-104 | 2026-12-19 | **ViT i Swin (F3.19N).** Właściciel zatwierdził rozszerzenie zakresu o `nn/layers/positional_encoding.py` dla K-514 (Z-105) oraz opcjonalny ostatni argument `mlp_ratio=4.0` konstruktora `SwinBlock` (K-516). Szerokość MLP to `int(dim * mlp_ratio)`. Domyślne `depths` i `num_heads` w `SwinTransformer` to krotki kopiowane do list na instancję (K-035). |
| D-105 | 2026-12-19 | **Rozmiar wejścia w ViT i Swin** (właściciel przyjął Q-25 i Q-26 z rekomendacjami i Z-106, przegląd F3.19N-C). (a) `VisionTransformer` w trybach `learnable` i `sinusoidal` zgłasza `ValueError` z rozmiarem obrazu i `img_size`, gdy obraz nie ma rozmiaru `img_size`×`img_size`. Tryby `none`, `rotary`, `alibi` i `relative` przyjmują każdy rozmiar podzielny przez łatkę. Interpolacja tabeli pozycji w 2D (ViT §3.2) to ewentualna funkcja F8. W F3.19a zadanie T może zmienić drugie wywołanie w `test_vit` (obraz 4×4 przy `img_size=6`). (b) `SwinBlock` jak kod microsoft/Swin-Transformer: gdy min(H, W) <= `window_size`, blok nie przesuwa okien (atrybut `shift_size` bez zmian, okno bez zmian). Siatka niepodzielna przez okno albo od niego mniejsza daje czytelny `ValueError`, bez zmniejszania okna i bez dopełniania jak w torchvision. (c) `relative_bias_table` z N(0, 0,02²) jak w oryginale. Zadanie F3.19a (T+N) z przeglądem F3.19a-C, przed F3.20. |
| D-106 | 2026-12-19 | **Swin w zoo** (właściciel przyjął Z-107, przegląd F3.19N-C). W F7, po F3.19a i przed testem L1, jedno zadanie N dla `train/models/vision/swin.py`: krotki w domyślnych `depths` i `num_heads` (K-035), domyślne `patch_size=4` i docstringi (K-527), bias projekcji łatek (K-525, sposób do rozstrzygnięcia przy rozpisaniu F7 w F3.27). Test liczby parametrów: 28 288 354, 49 606 258 i 87 768 224 (Swin-T, S, B według torchvision). |
| D-107 | 2026-12-19 | **Rozmiar obrazu w Swin** (właściciel przyjął Z-108, przegląd F3.19a-C). K-528 trafia do zadania N dla Swin w F7 (D-106), którego zakres obejmuje też `nn/transformer/swin_transformer.py`. `SwinTransformer.forward` sprawdza obraz przed łatkami: każdy bok jest wielokrotnością `patch_size·window_size·2^(etapy−1)`. `ValueError` podaje rozmiar obrazu, etap, siatkę, okno, wymaganą wielokrotność i najbliższe poprawne rozmiary. Błąd w `SwinBlock.forward` zostaje dla bezpośredniego użycia bloku. |
| D-108 | 2026-12-19 | **Zanik w LAMB i granice AdaBound** (właściciel przyjął Q-27 (b) i Z-109, przegląd F3.20N-C). (a) `LAMB` stosuje zanik jak publikacja (alg. 2) i TFA: u' = u + wd·θ przed ilorazem norm, θ ← θ − lr·‖θ‖/‖u'‖·u', iloraz 1 przy zerowej normie. To wyjątek od D-063 dla tej jednej klasy. Współczynnik (parametr > warstwa > optymalizator, `weight_decay_scale`), `decay_exempt`, `frozen` i flagę `enable_weight_decay` rozstrzyga nowy pomocnik `BaseOptimizer._get_weight_decay(param, layer)`, którego używa też `_apply_weight_decay` bez zmiany zachowania. Licznik kroków zostaje lokalny (D-063), inaczej niż globalne `iterations` w TFA. (b) `AdaBound` liczy granice z `final_lr · learning_rate / initial_lr` jak kod autorów, gdzie `initial_lr` to lr optymalizatora z konstruktora. `lr_scale` i `base_lr` warstwy granic nie zmieniają. Wdrożenie: F3.21 i F3.21N (K-531, K-532). |
| D-109 | 2026-12-19 | **Warianty AdaNorm i Ranger21** (właściciel przyjął Q-28 z rekomendacją i Z-110, F3.21). (a) `AdaNorm` realizuje AdamNorm (Dubey i in., arXiv:2210.06364, alg. 2; kod shivram1987/AdaNorm) w obu trybach `use_plus`: e = γ·e + (1 − γ)·‖g‖₂ z γ = `rms_beta` i e₀ = 0, norma z całego tensora parametru, bez ε. Gdy 0 < ‖g‖₂ < e, pierwszy moment dostaje g·e/‖g‖₂, w przeciwnym razie g. Drugi moment z g², ε tylko w mianowniku kroku, `bias_correction` bez zmian. Publikacja nie definiuje `use_plus`: argument zostaje w podpisie (publiczne API), nie zmienia wyniku, a docstring to mówi. (b) `Ranger21` to jawnie udokumentowany podzbiór Ranger21 (Wright i Demeure, arXiv:2106.13731; kod lessw2020/Ranger21) z dotychczasowym API: zanik według D-063, centralizacja gradientu (`use_gc`), zwykłe obcinanie (`clip_value`, `clip_norm`) zamiast AGC, rdzeń RAdam (jak `RAdam`, D-072) albo Adam według `use_radam`, norm loss jak w kodzie autorów (na jednostkę, λ = 1e−4), Lookahead (`k`, `alpha`) i EMA wag (`ema_decay`, `swap_weights_with_ema`). Kontraktem są `AdaNormReference` i `RangerReference` z F3.21. Docstring `Ranger21` wymienia też, czego klasa nie realizuje: m.in. PNM, AGC, stabilizowany zanik, harmonogram rozgrzewki i wygaszania lr. (c) Pełny Ranger21 nie wchodzi do planu. Jeśli będzie potrzebny, powstanie osobne zadanie F na polecenie właściciela. Wdrożenie: F3.21N (K-533–K-537), przegląd F3.21N-C pkt 5. |
| D-110 | 2026-12-19 | **Jednostka parametru w optymalizatorach** (właściciel przyjął Q-29 (a) z rekomendacją i Z-112, przegląd F3.21N-C). `Parameter` dostaje atrybut `unit_axes`: krotkę osi, które wskazują jedną jednostkę (neuron albo filtr wyjściowy), domyślnie None. Ustawia go warstwa w `initialize`: `Dense` (0,), a przy `transpose_weight` (1,), `ConvND` (0, 1) dla (G, Cout_g, Cin_g, *k), `ConvTransposeND` (0, 2) dla (G, Cin_g, Cout_g, *k). Inne warstwy oznaczają wagi, gdy jednostka nie leży na osi 0. `BaseOptimizer._unit_reduce_axes(param)` zwraca osie redukcji: None dla ndim ≤ 1, osie spoza `unit_axes` dla parametru oznaczonego, a bez oznaczenia osie 1…n−1 jak `centralize_gradient` autorów Ranger21 (`unit_norm` autorów dla 3D bierze tylko oś 1, świadome odstępstwo opisane w docstringu). `Ranger21` liczy według tych osi centralizację i norm loss (K-539). `swap_weights_with_ema` zamienia każdy parametr ze stanem EMA, bez wymagania gradientu i niezależnie od `frozen` (K-538, Z-111). Docstringi AdaNorm, Ranger21 i Adan wymieniają odstępstwa od kodu autorów (K-540). F3.22 używa pomocnika do widoku macierzowego (jednostka × reszta) w `Muon` dla wag o więcej niż dwóch osiach. F3.21a wdrożone. Muon korzysta z pomocnika od F3.22N. |
| D-111 | 2026-12-19 | **Biasy i skale jako wektory w jednostkach parametru** (właściciel przyjął Q-30 (a) z rekomendacją, Z-113 i Z-114, przegląd F3.21a-C). `unit_axes = ()` oznacza parametr-wektor: cały tensor to jedna jednostka. `BaseOptimizer._unit_reduce_axes` zwraca dla niego None, tak jak dla ndim ≤ 1. Potrzebna jest jawna gałąź, bo pusta krotka osi zerowałaby gradient w GC. Tak oznaczają warstwy: biasy `ConvND` i `ConvTransposeND` (F, 1), `Dense` (1, out), `RNNCell`, `GRUCell` i `LSTMCell` (1, out) oraz skale i przesunięcia BatchNorm, GroupNorm i InstanceNorm (1, C, …) i (1, C). `Ranger21` pomija dla nich GC, a norm loss liczy jedną normę całego tensora, jak kod autorów na wektorze torch (K-541). `Muon` traktuje je jak parametry 1D. Każdy inny parametr co najmniej 2D `Muon` widzi jako macierz jednostka × reszta według `_unit_reduce_axes`, także wagi 2D z jednostką na osi 1 (transponowany `Dense`, komórki rekurencyjne, MHA), bo `torch.optim.Muon` skaluje lr przez √max(1, A/B) z kształtu macierzy. Parametry bez oznaczenia liczą się jak w D-110. Format zapisu bez zmian. Wdrożenie: F3.22 i F3.22N. W F3.26 (Z-114) waga warstwy pełni rolę v i zachowuje swoje `unit_axes`, a nowy parametr g jest oznaczony jako wektor. |
| D-112 | 2026-12-19 | **Krok wektorowy w Muonie** (właściciel przyjął Q-31 z rekomendacją i Z-115, F3.22). Parametry, dla których `BaseOptimizer._unit_reduce_axes` zwraca None (ndim ≤ 1 oraz `unit_axes == ()` według D-111), `Muon` aktualizuje pędem SGD z Nesterovem, bez ortogonalizacji Newtona–Schulza i bez skalowania lr przez √max(1, A/B). Ten sam stan i argumenty `momentum` i `nesterov` jak dla macierzy, ale bufor jak w `torch.optim.SGD` bez tłumienia: b ← μ·b + g, u = g + μ·b z Nesterovem, a bez niego u = b. Krok θ ← θ(1 − lr·wd) − lr·u, czyli zanik D-063 z `decay_exempt` i `lr_scale`. Macierze mają bufor jak `torch.optim.Muon`: b ← μ·b + (1 − μ)·g, u = (1 − μ)·g + μ·b. Dla tego samego μ krok wektora jest więc 1/(1 − μ) razy większy niż przy buforze z tłumieniem. Wektor ma ten sam kształt co parametr i nie jest spłaszczany. Wyrocznia: `torch.optim.SGD(momentum, nesterov)` na spłaszczonym parametrze, jak w `test_muon_vectors`. Kod autorów (KellerJordan/Muon) i torch zalecają dla wektorów osobny AdamW. Tu wybrano prosty krok w jednej klasie, a docstring `Muon` ma opisać to odstępstwo i wskazać, że biasy można przekazać innemu optymalizatorowi przez `param.optimizer`. Wdrożono w F3.22N (`8187149`). |
| D-113 | 2026-12-19 | **API Muona i harmonogram AdaFactor** (F3.22N, `8187149`, D-072, D-112). Zgodnie z poleceniem właściciela `Muon(learning_rate=0.001, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, epsilon=1e-7)`. Zamiast beta1 jest momentum, usunięto beta2 i damping. Przy migracji wywołań pozycyjnych sprawdzić kolejność argumentów. Newton–Schulz działa w precyzji wag głównych. AdaFactor zachowuje podpis i relative_step. Przyjęto, że dotychczasowe domyślne beta2=0.999 oznacza pełny harmonogram 1−t^(−0,8), a inna wartość ogranicza go z góry. Część o `beta2` w AdaFactor zastępuje D-115 (F3.22a). |
| D-114 | 2026-12-20 | **Wektory normalizacji i osie Shampoo** (właściciel przyjął Q-32 (a) z rekomendacją i Z-116, przegląd F3.22N-C). (a) `LayerNorm` (W, b) i `RMSNorm` (W) oznaczają parametry jako wektory (`unit_axes = ()`, D-111) dla każdego `axis` i `normalize_shape`. Ranger21 pomija dla nich GC i liczy jedną normę, Muon używa kroku wektorowego D-112. Dla `LayerNorm(axis=None)` z wagą (T, d) to odstępstwo od kodu autorów Ranger21 na tensorze torch, który stosuje tam GC. Tabele `rel_bias` i `relative_bias_table`, tokeny `ClassEncoding` i `PositionalEncoding.P` zostają bez oznaczenia, bo w torch też mają co najmniej 2 osie. (b) `Shampoo` warunkuje tylko osie o długości > 1: k to ich liczba, a wykładnik −1/(2k), jak publikacja na tensorze torch bez osi jednostkowych. Bias (F, 1) i skala (1, C, 1, 1) to wtedy wektor (k = 1), wagi `Conv2D` z G=1 mają k = 4. Parametr bez takich osi dostaje sam krok graftu. Doprecyzowanie względem Q-32: parametr oznaczony `()` z kilkoma osiami dłuższymi niż 1 (np. `LayerNorm(axis=None)`, `RMSNorm` 3D) zachowuje warunkowanie po każdej z nich, bo jedna macierz Grama całego tensora miałaby rozmiar (∏n)². Wdrożono w F3.22a (K-543, K-544). |
| D-115 | 2026-12-20 | **`beta2` w AdaFactor** (właściciel przyjął Z-117, przegląd F3.22N-C). `AdaFactor(learning_rate=1e-3, beta2=None, epsilon=1e-8, relative_step=True)`. None oznacza pełny harmonogram 1 − t^(−0,8) jak `torch.optim.Adafactor`, liczba ogranicza go z góry (min). Zastępuje strażnika `beta2 != 0.999` z D-113. Zmiana publicznego API: wyniki przy domyślnych argumentach bez zmian, ale jawne `beta2=0.999` od F3.22a ogranicza harmonogram. Wdrożono w F3.22a (K-545). |
| D-116 | 2026-12-20 | **Przekazanie w `GradualWarmup`** (właściciel przyjął Q-33 (a) z rekomendacją oraz Z-119 i Z-120, przegląd F3.23N-C). Przy przekazaniu po rozgrzewce `GradualWarmup` ustawia `after_scheduler.initial_value` na `initial_value * multiplier`, jak `GradualWarmupScheduler` (ildoonet) z `base_lrs`, więc `after_scheduler` na wspólnym celu startuje od szczytu rozgrzewki. Przy mnożniku 1 bez zmian. Wartość trafia do zagnieżdżonego stanu `after_scheduler` w `state_dict` (K-549). Wdrożono w F3.24N (`e4bce68`, K-550). |
| D-117 | 2026-12-20 | **Zgoda na zmianę testu w F3.24N** (właściciel przyjął Q-34 z rekomendacją Z-121, F3.24). `test_scheduler_indices` (`tests/train/test_trainer.py:521`, F2.6a) wymaga, by scheduler `batch` dostał 0, 1, 2 w każdej z dwóch epok. To wyklucza D-075, według którego `batch` jest dawną nazwą `step` i dostaje globalny numer kroku. F3.24N zmienia oczekiwanie na 0–5 w osobnym commicie. Asercja epok `[(0,), (1,)]` zostaje bez zmian. |
| D-118 | 2026-12-20 | **`GradualWarmup` ze schedulerem z metryką** (właściciel przyjął Q-35 (a) z rekomendacją oraz Z-122, przegląd F3.24N-C, K-560). Jak `GradualWarmupScheduler` (ildoonet): w trybie metryki konstruktor ustawia wartość epoki 0, a `step(loss)` wołane po epoce e ustawia wartość epoki e+1. Straty epok 0…W−2 są pomijane. Po epoce W−1 (pierwszej ze szczytem) następuje przekazanie z D-116 i jej strata trafia do `after_scheduler`, który ustala wartość epoki W. Tryb bez metryki bez zmian. Zgoda na zmianę oczekiwań w `test_gradual_plateau_metrics` (F3.24) i `test_gradual_metric_resume_from_peak` (F3.24N-C) o jedno wywołanie, bez zmiany wyroczni. Razem z K-561 (`best` od ±inf w ReduceLROnPlateau, jak torch) i walidacją `total_steps` w OneCycleLR oraz `warmup_epochs` w GradualWarmup w zadaniu F3.24a. Wdrożono w F3.24a. Dla W=0 już epoka 0 korzysta ze szczytu i jej strata trafia do zagnieżdżonego schedulera. Stan trybu metryki zapisuje i przywraca wartości obu celów (`current_value`, `after_value`). Pierwsze NaN liczy się jako brak poprawy, a brak pola `best` lub `best=None` przy wczytaniu oznacza +∞ dla min i −∞ dla max. Wymagane `total_steps >= 1` i `warmup_epochs >= 0`. |
| D-119 | 2026-12-20 | **GroupLasso** (F3.25N, K-396, polecenie właściciela). Konstruktor `GroupLasso(lam=1e-4, combine_mode="override")` zastępuje `GroupLasso(func, combine_mode="override")`. Jeden wiersz lub filtr wyjściowy stanowi grupę g. Kara wynosi λ Σ√(liczba elementów g) ‖W_g‖₂, z zerowym subgradientem dla grupy zerowej. Własne funkcje przyjmuje GradientHook. |
| D-120 | 2026-12-20 | **Jednostka wagi w regularyzatorach i domyślna oś MaxNorm** (właściciel przyjął Q-36 (a) z rekomendacją i Z-124, przegląd F3.25N-C, K-567). Kary po jednostkach (GroupLasso, Orthogonal, NuclearNorm, SpectralNorm) dzielą wagę na macierz (jednostki, reszta) według `param.unit_axes` (D-110), tak jak `BaseOptimizer._unit_reduce_axes`. `unit_axes=None` → oś 0 jak dotąd, `unit_axes=()` → jedna jednostka. `MaxNorm(max_norm=3.0, axis=None)`: domyślnie norma po osiach spoza `unit_axes`, czyli wektor wag wchodzących do jednostki (Srivastava i in., 2014, §5.1). Dla `Dense` (out, in) to oś 1, dla `ConvND` osie (2, …), dla `ConvTransposeND` (1, 3, …). Jawne `axis` działa jak dotąd. Zmiana wartości domyślnej publicznego API (było `axis=0`, jak w Keras przy jądrze (in, out)). Wdrożone w F3.25a. Aby zachować poprzednią redukcję, podaj jawnie `axis=0`. |
| D-121 | 2026-12-20 | **Wektor bez `unit_axes` jako jedna jednostka w regularyzatorach** (właściciel przyjął Q-37 (a) z rekomendacją i Z-125, przegląd F3.25a-C, K-572). Parametr o ndim ≤ 1 bez oznaczenia to w regularyzatorach jedna jednostka, jak w `BaseOptimizer._unit_reduce_axes` (D-110, D-111). Zmienia D-120 tylko dla ndim ≤ 1: domyślny MaxNorm liczy normę całego wektora (jak dawne `axis=0`), GroupLasso daje λ√n‖w‖ zamiast λΣ|wᵢ|, Orthogonal liczy macierz (1, n) zamiast (n, 1). NuclearNorm i SpectralNorm bez zmian (λ‖w‖). Parametry co najmniej 2D bez oznaczenia zostają przy osi 0 jako jednostce. Żadna warstwa biblioteki nie ma takich wektorów, a globalna kara pomija biasy. Dotyczy gołych `Parameter`. Wdrożone w F3.25b. L1, L2, Orthogonal, NuclearNorm i SpectralNorm zapisują λ jako float Pythona, więc zmiana backendu po konstrukcji nie podnosi precyzji kary. Każda implementacja `loss` w podklasie zawiesza automatyczne rzutowanie także przy bezpośrednim wywołaniu i odtwarza stan po wyjątku. Kary wag używają wag głównych. KL promuje każdą statystykę poniżej `backend.DTYPE` przez `Tensor.astype`, zachowując graf i wyższą precyzję wejść. Skalowanie gradientów aktywacji pozostaje po stronie treningu. |
| D-122 | 2026-12-20 | **Jednostka wagi w `WeightNorm` i `SpectralNorm`** (właściciel przyjął Q-38 (a) z rekomendacją i Z-129, przegląd F3.26N-C, K-578). Domyślne `dim=None` w obu klasach i we wrapperze oznacza osie `param.unit_axes` (D-110), jak w regularyzatorach (D-120) i optymalizatorach. `unit_axes=None` → oś 0, `unit_axes=()` → cały tensor jako jedna jednostka. `WeightNorm` ma jedną skalę g na jednostkę: osie jednostek zostają, a na pozostałych osiach g ma rozmiar 1 (`unit_axes` g = (), D-111). `SpectralNorm` liczy σ macierzy (liczba jednostek, reszta). Dla `Dense` to oś 0, dla transponowanego oś 1, dla `ConvND` osie (0, 1), czyli G·(out/G) wierszy jak w torch `Conv2d(groups)`. Dla `ConvTransposeND` osie (0, 2), czyli G·out/G wierszy. Torch bierze tam przy grupach tylko oś out/G. Jawne `dim` (int jak dotąd albo krotka) wskazuje osie jednostek. Zmiana publicznego API: domyślne `dim=0` zmienia się na `None`, a dawne `dim=None` w `SpectralNorm` (ostatnia oś jednostki) obejmuje teraz wszystkie osie jednostek. Zapisany stan u dla splotów sprzed zmiany ma inną długość. Format zapisu bez zmian. Przy tej samej decyzji zapisano też zmiany z F3.26N: `WeightNorm` nie ma atrybutu `v` (waga warstwy jest kierunkiem, K-399), a `named_parameters` podaje tylko `….norm.g`. Wrapper `SpectralNorm.initialize` przyjmuje kształt wejścia jak każda warstwa (K-579). Wdrożono w F3.26a. Jawne osie ujemne są przeliczane przed kontrolą powtórzeń. Powtórzenie osi lub wyjście poza zakres daje `ValueError`. Dawny domyślny układ g i u odtwarza jawne `dim=0`. Dla stanów dawnego wrappera użyj `set_param` z jawną ostatnią osią jednostki. Wrapper przekazuje kształt wejścia do warstwy i kopiuje jej `output_shape` po inicjalizacji i po każdym forwardzie. Komunikat LSTM podaje typ oraz kształt tensora albo długość krotki lub listy (K-580). |
| D-123 | 2026-12-20 | **Zapis i odczyt stanu** (odpowiedź na Q-39, punkt kontrolny F3, K-272, K-447, K-471, K-592). (1) `Module.load_state_dict(state, strict=True)`: brakujące i nadmiarowe klucze parametrów, buforów, pól ustawień i wpisów kontenerów dają `KeyError` z pełnymi ścieżkami wszystkich różnic, jak `strict=True` w PyTorchu. Brak pola ustawień (`training`, `lr_scale`, `frozen` i inne z `_state_fields`) zostawia wartość bieżącą bez błędu. `strict=False` wczytuje część wspólną. Oba tryby zwracają `(missing_keys, unexpected_keys)` ze ścieżkami z kropkami. Niezgodny kształt zawsze daje `ValueError` z nazwą parametru i oboma kształtami, także dla stanu odłożonego do leniwej inicjalizacji (sprawdzany przy niej). Kontrola całego stanu poprzedza zapis, więc błąd nie zmienia modelu. `_type` innej klasy to błąd. Moduł współdzielony zapisuje się pod każdą ścieżką (D-065), a różne kopie przy odczycie dają `ValueError` z obiema ścieżkami. (2) Plik: jeden `.npz` bez pickle (odczyt z `allow_pickle=False`). Tablice leżą pod ścieżkami z kropkami, a struktura i skalary jako JSON w tym samym pliku. Tablice są zapisywane z CPU z zachowaniem typu (także zespolonego), a odczyt przenosi je na urządzenie obiektu docelowego. Odrzucony wariant: pickle jak `torch.save` (wykonuje kod przy odczycie, a `Tensor` z lambdą się nie pikluje). (3) Stan optymalizatora ma klucze z `named_parameters()` modelu, więc wczytuje się do nowego modelu i nowego optymalizatora. Sygnatury zapisu i odczytu, `Trainer.state_dict` i sposób przekazania nazw do optymalizatora ustala etap P zadania F4.3. F4.1N wdrożyło pkt 1 w `Module.load_state_dict(state, strict=True)` i podklasach. Oba tryby zwracają parę list zamiast `None`. Właściciel przyjął wyjątek Z-131 (Q-45) dla sześciu częściowych odczytów w testach F2–F3. F4.1a zamyka okno odkładania stanu po udanym `initialize` lub pierwszym udanym wywołaniu warstwy. Niewykorzystany stan jest wtedy sprawdzany w trybie i pod ścieżką z odczytu. W nieużytej warstwie (np. `cross_attn`) tablica pozostaje odłożona, bo może być przyszłą wagą. F4.2 dodaje `History.from_json(path)` i `History.from_csv(path)`. Liczby wracają jako float, null i puste pola CSV jako None. JSON zachowuje klucze rekordu, CSV ma wszystkie kolumny w kolejności pierwszego wystąpienia. Wykres pomija puste serie i zachowuje braki w epokach. `serialize_value` zapisuje liczbę zespoloną jako `{"__complex__": [re, im]}`. Stan kar prostych pozostaje płaski, składowe mają `_type` pod `l1`, `l2` albo na liście `regularizers`. Stary stan z samym `combine_mode` zachowuje składowe celu. Niezgodność struktury daje ValueError ze ścieżką przed zmianą modelu w obu trybach. F4.3-E, sesja 1 wdraża pkt 3. `optimizer.state_dict(model=None)` i `optimizer.load_state_dict(state, model=None)` wymagają modelu dla niepustych buforów. Stan zawiera `_type`, ustawienia i liczniki, opcjonalny scheduler oraz bufory według nazw parametrów (także w warstwach nietrenowalnych). Przed odczytem leniwy model wymaga forwardu. Odczyt zastępuje stan tylko w obrębie podanego modelu. Sesja 2 sprawdza przypięty stan przed zapisem. Scheduler zapisuje `_type`, a metryczny też `current_value`. Samodzielny odczyt jest ścisły, w module obowiązuje jego tryb strict. ReduceLROnPlateau dopuszcza brak `best` lub None. Sesja 3 wdraża pkt 2. `lunarlearn.save(obj, path)` zapisuje słownik albo wynik bezargumentowego `state_dict()` pod dokładną ścieżką. `lunarlearn.load(path)` zwraca słownik z tablicami NumPy na CPU. Samodzielny parametr sprawdza też normalizację i karę przed zapisem. Liczniki schedulerów wymagają liczb całkowitych. F4.3 kończy pkt 2–3. Plik NPZ v1 ma wpis JSON `__lunarlearn__`. `Trainer.state_dict()` i `trainer.load_state_dict(state)` działają między epokami, także w on_epoch_end po dopisaniu historii. W trakcie epoki zgłaszają RuntimeError (D12). Stan obejmuje model, optymalizator i schedulery właścicieli, liczniki epok i kroków, historię, opcje i stan GradientProcessor, skaler AMP, RNG oraz opcjonalne DeepSupervision i regularizer. Architektura, funkcje strat i callbacki pochodzą z kodu. Przed odczytem wykonać forward także w leniwych głowicach. Po odczycie `train(loader, epochs=n)` liczy epoki łącznie. D13 zachowuje pełny stan NumPy i zaległe ziarno. Po użyciu CuPy zapis losuje i ustawia nowe ziarno CuPy. Wznowienie powtarza dalszy ciąg po zapisie, który może się różnić od treningu bez zapisu. F4.3a uzupełnia D13. Przy odczycie stanu z zaległym ziarnem aktywny backend GPU od razu ustawia generator CuPy na zapisane `SEED` i zeruje flagę. Na CPU ziarno czeka na pierwsze użycie GPU bez uruchamiania CUDA. F4.4b uzupełnia pkt 1. `Sequential` i `ModuleList` zapisują własne `training`, a `ModuleList` także pozostałe ustawienia `BaseLayer` różne od None. Odczyt rozpoznaje również ustawienia o bieżącej wartości None. Brak pola w starszym stanie zachowuje wartość bieżącą także przy strict=True. |
| D-124 | 2026-12-20 | **Protokół callbacków** (odpowiedź na Q-40, K-286, K-589). Klasa bazowa `Callback` (`train/callbacks/callback.py`) ma puste metody `on_train_start`, `on_epoch_start`, `on_batch_start`, `on_batch_end`, `on_epoch_end` i `on_train_end` o sygnaturze hooków `(trainer, **logs)`. `Trainer` woła hooki z `register_hook` i callbacki w tych samych miejscach, z tymi samymi argumentami, najpierw hooki. Zdarzenia `on_train_start` i `on_train_end` dostają też hooki. `on_epoch_end` dostaje rekord epoki z historii (`epoch`, `loss`, `acc`, `val_loss`, `val_acc`, `lr` i inne), a `on_batch_end` `epoch`, `batch`, `loss` i `acc`. Zatrzymanie: callback ustawia `trainer.stop_training = True`, a `Trainer` sprawdza flagę po `on_epoch_end` i kończy `train()` jak po ostatniej epoce (z `on_train_end`). `train()` zeruje flagę na starcie. `EarlyStopping`: poprawa to wynik lepszy od najlepszego o więcej niż `min_delta`, zatrzymanie po `patience` epokach bez poprawy (jak w Keras). Najlepszy stan to kopia `model.state_dict()` w pamięci, a `restore_best_weights=True` wczytuje ją w `on_train_end`, także bez zatrzymania. Brak metryki daje ostrzeżenie i brak zatrzymania. `ModelCheckpoint` zapisuje funkcją z F4.3: przy `save_best_only=True` tylko przy poprawie, inaczej co `period` epok. Brak metryki przy `save_best_only` daje ostrzeżenie i brak zapisu. `gradient_check(model, X, y, loss_fn, epsilon=1e-5, tolerance=1e-7, num_checks=10)` sprawdza losowe elementy parametrów z `named_parameters()` różnicami centralnymi na wagach głównych, zwraca `True` albo `False` i przywraca wagi, gradienty i tryb modelu. Odrzucony wariant: konwencja Keras (`on_epoch_begin(epoch, logs)`, `self.model`) obok hooków. To zmiana publicznego API klas, które dziś nie działają z `Trainer`. Wdrożone w F4.4N (`1543ab5`). Eksport `Callback` z `train.callbacks`. Hooki i callbacki przyjmują `(trainer, **logs)`, indeks epoki od 0, w historii od 1. EarlyStopping resetuje licznik i najlepszy stan na początku train(). ModelCheckpoint zapisuje pełny stan trenera przez save (skutek D13 na GPU). `ModelCheckpoint.load(filepath, model)` przez load z F4.3 przywraca sam model i zwraca liczbę ukończonych epok. Wznowienie przez `trainer.load_state_dict(lunarlearn.load(filepath))`. Callbacki nie są częścią pliku. `gradient_check` wymaga teraz loss_fn jako czwartego argumentu i działa w eval. |
| D-125 | 2026-12-20 | **Kontrakt metryk** (odpowiedź na Q-41, K-581–K-584). `BaseMetric.__init__` woła `reset()`. `update(preds, targets)` zbiera statystyki wystarczające (liczniki TP, FP i FN na klasę, sumy błędów i liczbę próbek, a dla metryk rankingowych wyniki i etykiety), więc `value()` po wielu `update()` równa się metryce na połączonych danych, jak `sklearn.metrics` na całości, a nie średniej partii. `compute` i `__call__` liczą jedną partię bez zmiany stanu. Wejścia: `Tensor` albo tablica NumPy lub CuPy, CPU i GPU (`backend.get_array_module`). Klasyfikacja: etykiety całkowite `(N,)`, wyniki lub prawdopodobieństwa `(N, C)` przez argmax, binarne `(N,)` i `(N, 1)` z progiem `threshold`, multilabel `(N, C)` z celami `(N, C)` (jak dziś). Liczba klas wynika z szerokości wyników albo z największej etykiety we wszystkich partiach. Wyniki to liczby Pythona, a wartości klas to `numpy.ndarray` na CPU. Krotka `(micro, macro, weighted, per_class)` zostaje, a każda wartość odpowiada `average` = micro, macro, weighted i None w sklearn (F1 macro to średnia F1 klas). Dzielenie przez zero daje 0,0 bez ostrzeżenia (`zero_division=0`). Metryki tekstowe przyjmują tokeny dowolnego typu hashowalnego oraz tablice i `Tensor` liczb całkowitych. Wdrożenie: F4.5–F4.7. F4.5N zachowuje wynik bieżącej partii z update i 0,0 przed pierwszym update. Accuracy macro dla pojedynczej etykiety uwzględnia klasy obecne w celach (balanced accuracy). Dla multilabel Accuracy micro oznacza zgodność elementów. Binarne decyzje dla prawdopodobieństw zwracają dwie klasy, ranking jedną dodatnią. AUPRC to average precision. F4.6N: nieprawidłowe cele klasyfikacji (ujemne, niecałkowite, poza szerokością wyników lub inne niż 0/1 dla danych binarnych i multilabel) oraz NaN w wynikach rankingu powodują ValueError. IoU i Dice liczą macro po wszystkich kanałach logitów, a dla masek binarnych oceniają pierwszy plan. F4.6a przyjmuje w mAP tablice i tensory na urządzeniu danych. Wektor AP zawsze trafia na CPU jako numpy.ndarray, także w pustym stanie. VOC wybiera pierwsze GT o największym IoU w klasie i obrazie. Zajęte GT oznacza FP. Próg jest włącznie, klasy bez GT nie wchodzą do średniej. BoxIoU ignoruje eps i zwraca zero przy zerowej sumie pól unii. CorpusBLEU przy remisie odległości długości wybiera krótszą referencję. F4.7a zbiera na CPU statystyki w float64. CorpusBLEU liczy precyzje i karę z sum korpusu, oba CorpusRougeL uśredniają wyniki zdań, Perplexity zwraca exp średniej ważonej strat tokenów (1,0 dla zerowej sumy wag), SSIM uśrednia elementy map. Od F4.7b SSIM wybiera moduł tablic z obrazu do utworzenia jądra Gaussa i obu splotów, niezależnie od aktywnego backendu. Test mAP potwierdza również wejścia NumPy przy aktywnym GPU. FID łączy liczności, średnie i M2 wzorem Chana dla obu zbiorów. Dla partii z pojedynczą próbką update zapisuje stan i zwraca 0,0. Po aktualizacji value wymaga co najmniej dwóch próbek w każdym zbiorze (ValueError). Od F4.7c InceptionScoreSplit liczy compute na urządzeniu logitów. Update zapisuje odłączone tablice na CPU, a value łączy je w NumPy przed podziałem. Średnia i odchylenie standardowe to liczby float Pythona, wektor wyników to numpy.ndarray float32 na CPU, także pusty przed update i po reset. InceptionScore ignoruje opcjonalne cele, wyznacza rozkład klas ze wszystkich próbek. BLEU i RougeL przyjmują parę zdań w update i uśredniają wywołania. BoxIoU zwraca macierz przez compute lub wywołanie obiektu, update i value zgłaszają TypeError. Przy płytkiej kopii w Trainer reset musi przypisywać nowe obiekty stanu. |
| D-126 | 2026-12-20 | **Zamrażanie** (odpowiedź na Q-42, K-590, K-591, backlog „`requires_grad=False` vs pomijanie w optymalizatorze”). Jedynym mechanizmem zamrażania jest `frozen` (D-081): optymalizator i zanik wag pomijają parametr, a gradient może się liczyć. `zero_grad` optymalizatora i `Module` czyści gradient każdego parametru, także zamrożonego i z `requires_grad=False`, więc po odmrożeniu krok nie używa gradientu z okresu zamrożenia. `Parameter.requires_grad` to właściwość czytająca i ustawiająca `master.requires_grad` (jedno źródło prawdy, jak w PyTorchu). Format stanu się nie zmienia. `FreezeManager` ustawia `frozen` jak `Module.freeze()` i nie zmienia `requires_grad`. `freeze_until=k` zamraża w epokach < k i odmraża od k, `unfreeze_at=k` odmraża od k, `freeze_from=k` zamraża od k. `FreezeManager` dziedziczy po `Callback` (D-124) i stosuje polityki w `on_epoch_start` według numeru epoki. Odrzucony wariant: zamrażanie przez `requires_grad=False` (szybsze, bo nie liczy gradientu wag) to optymalizacja do F8. Wdrożone w F4.8N (`5addb64`, testy F4.8). `step` wymaga numeru epoki od 0, brak numeru daje `TypeError`. Callback stosuje polityki w kolejności rejestracji, bez wydruków i zapisu własnego stanu. Po wznowieniu należy zarejestrować te same polityki. Cele pochodzą z `named_modules()` i `named_parameters()`, łącznie z pustą nazwą modelu i indeksami kontenerów. Nieznana nazwa przy wykonaniu daje `KeyError` z listą celów (K-632, Z-153). |
| D-127 | 2026-12-20 | **Regularyzatory aktywacji** (odpowiedź na Q-43, K-398, D-077). Warstwa ma atrybut `activity_regularizer` (domyślnie `None`), oddzielny od kary wag `regularizer`. Gdy jest ustawiony, a warstwa działa w trybie treningu z włączonym gradientem, kara powstaje w jednym miejscu wywołania warstwy, zaraz po forwardzie, z jej wyjścia i trafia na listę kar oczekujących. Wyjście nie jest przechowywane (K-354, K-421). `Module` zbiera i czyści te kary, a `Trainer` dodaje ich sumę do straty przed `backward` na ścieżce globalnego regularyzatora (AMP, akumulacja). W `no_grad()`, w trybie ewaluacji i w `evaluate` kara nie powstaje. `Activity`, `Noise` i `ActivationHook` dostają wyjście warstwy zamiast czytać `layer.A`. `Noise` w trybie `consistency` liczy λ·mean((f(x + σε) − f(x))²) drugim forwardem warstwy, bo dziś kara nie zależy od wag. `FisherLogit` działa na wyjściu warstwy, do której go przypięto (prawdopodobieństwa). `Contractive` wymaga jakobianu wyjścia względem wejścia, więc zostaje zamrożony z D-008 do F8 (z K-014) i w treningu zgłasza `NotImplementedError`. Wdrożenie: F4.9N (testy F4.9). **Wdrożone w F4.9N:** nowy publiczny atrybut `BaseLayer.activity_regularizer` (opisany w docstringu `BaseLayer`). Kara powstaje w `BaseLayer.__call__` jako `activity_regularizer.activity_loss(output, x, layer)` (wspólny interfejs `BaseRegularizer.activity_loss`, klasa bazowa `ActivityRegularizer` w `base_regularizer.py`) i trafia do prywatnej listy warstwy `_activity_penalties`, której nie ma w stanie. Publiczna metoda `Module.pop_activity_penalties()` zwraca i czyści kary drzewa modułów, także w własnej pętli treningowej. Kary wyjść użyte jako kara wag lub globalna (`layer.regularizer`, `Trainer.regularization`) zgłaszają `TypeError`, a kara wag jako `activity_regularizer` też `TypeError`. `FisherLogit` nie ma już argumentu `attr`, a `ActivationHook` woła tylko `func(A)`. |
| D-128 | 2026-12-20 | **GitHub Actions w F9** (odpowiedź na Q-44). CI z szybkimi testami CPU przechodzi do F9, przed publikacją. Push wykonuje właściciel, agent nie pushuje. F4 jest bez CI. |
| D-129 | 2026-12-20 | **Zasady planu po F3** (punkt kontrolny F3). (1) Wspólny kontrakt dla całej rodziny klas (format wejścia, układ jednostek wagi, format stanu) ustala punkt kontrolny albo decyzja właściciela jako D przed zadaniem T, a nie kolejne przeglądy. W F3 kontrakt `unit_axes` (D-110, D-111, D-114, D-120, D-122) dał pięć zadań „a”. (2) T+N stosujemy przy poprawkach do ok. 6 K z gotową wyrocznią. Przegląd C po T+N poza rdzeniem jest opcjonalny. (3) D-076 zostaje bez zmian. (4) Merge `rework` → `main` proponuje punkt kontrolny każdej fazy, a agent wykonuje go tylko na polecenie właściciela (D-078). Zapisane w PLAN.md §2 i §3. |
| D-130 | 2026-12-21 | **Cel schedulera typu skalar** (Z-136, K-600, przegląd F4.3-C sesji 2). `BaseScheduler.set_new_value` zostawia liczbę Pythona, gdy bieżąca wartość celu nie jest tablicą (np. `Dropout.keep_prob`, `lr_scale`). Cel tablicowy (`learning_rate` optymalizatora) dalej dostaje tablicę 0-d typu `backend.DTYPE`. Pole warstwy spoza `_state_fields` nie trafia więc do jej stanu, a D-066 zostaje bez zmian. Odrzucone: pola sterowane schedulerem w `_state_fields` (zmienia D-066) i pomijanie celu schedulera w `_named_state_items`. Wdrożenie: F4.3, sesja 4, krok 8a (`docs/plans/F4.3.md`, D16). Wdrożone w `d0e1cf1`. |
| D-131 | 2026-12-21 | **Funkcja straty głowicy pomocniczej** (Q-46, Z-138, K-604). Właściciel przyjął wariant (a). `AuxiliaryClassifier` pomija `loss_fn` przy zapisie i kontroli kluczy. Przy wznowieniu trzeba przekazać tę samą funkcję w konstruktorze. Odczyt zachowuje obiekt celu. |
| D-132 | 2026-12-21 | **Uzupełnienie D-124** (Z-143, Z-144, K-609, K-610, przegląd F4.4N-C). (1) Metryka `NaN` nigdy nie jest poprawą, jak w Keras. W EarlyStopping zwiększa licznik epok bez poprawy, a najlepszy wynik i kopia wag powstają dopiero przy wyniku innym niż `NaN`. Przy samych `NaN` trening kończy się po `patience` epokach z bieżącymi wagami. ModelCheckpoint z `save_best_only=True` nie zapisuje wtedy pliku. `inf` pozostaje zwykłą wartością. (2) `gradient_check` przyjmuje element, gdy błąd względny mieści się w `tolerance` albo różnica bezwzględna nie przekracza poziomu zaokrągleń `10 * eps * max(1, abs(L)) / epsilon` z eps float64. Argumenty domyślne bez zmian. Sonda wzoru: 530 losowych poprawnych modeli bez fałszywego `False` (obecny kod: 6), backward straty × 1,1 zawsze `False`. Odrzucony wariant: `tolerance=1e-5`. Wdrożone w F4.4a (testy `5223d13`, naprawa w następnym commicie). EarlyStopping liczy NaN jako brak poprawy od pierwszej epoki. ModelCheckpoint ignoruje NaN tylko w trybie poprawy. gradient_check wylicza próg raz z pierwszej straty i eps float64, odrzuca NaN i nieskończoności w stracie lub błędzie porównania. Sygnatury i wartości domyślne bez zmian. |
| D-133 | 2026-12-22 | **Metryki w Trainer (F4.7, zaakceptowane API).** `Trainer(model, optimizer, loss_fn, metrics=None)` przyjmuje słownik nazw i obiektów BaseMetric lub `train.metrics.Metric(metric, average=None, transform=None)`. Dla krotki klas wymagane micro, macro lub weighted. mAP i InceptionScoreSplit logują pierwszy wynik. Transformacja dostaje odłączone predykcje i cele, zwraca krotkę argumentów update. Osobna kopia i reset na każdy przebieg, update bez grafu co partię, value na końcu. Nazwy pól historii, argumentów callbacków i prefiks val_ zastrzeżone. Historia, on_epoch_end i podsumowanie paska pokazują nazwę i val_nazwę (bez walidacji None, pominięte na pasku). acc i on_batch_end bez zmian. `evaluate(data_loader, enable_amp=True, *, return_dict=False)` domyślnie zwraca (loss, acc), z True słownik loss, acc i metryk bez prefiksu. Po wznowieniu podać konfigurację ponownie, historia zostaje w pliku. Agregacja zależy od value() metryki, F4.7a wdraża Z-151. |
| D-134 | 2026-12-22 | **Uzupełnienie D-126** (Z-155, K-634–K-636, przegląd F4.8N-C). Właściciel przyjął Z-155 z wariantami (a). (1) **Leniwe warstwy.** Gdy model ma niezainicjalizowane warstwy, `Trainer.train` przed `on_train_start` zapisuje stan RNG, pobiera pierwszą partię z osobnego `iter(train_loader)` i wykonuje forward w `no_grad()` w trybie eval, jak `LRFinder._initialize`. Potem przywraca tryby modułów i stan RNG, więc kolejność partii jest taka jak dla modelu zainicjalizowanego jawnie przy tym samym stanie RNG, a BatchNorm nie zmienia statystyk. Model zainicjalizowany, także po wznowieniu, nie jest podglądany. Iterator jednorazowy (`iter(loader) is loader`) też nie, i zostaje przy inicjalizacji w pierwszym forwardzie (docstring `train`). FreezeManager działa więc od epoki 0, a cele-parametry istnieją przed pierwszym `on_epoch_start`. (2) **Przetwarzanie gradientów widzi tylko parametry, które optymalizator zaktualizuje**, jak torch przy `requires_grad=False`. `GradientProcessor.process` (NaN/Inf, centralizacja, `clip_norm`, `clip_norm_per_layer`, `clip_value`, szum, statystyki), decyzja o kroku w skalerze AMP i `LRFinder._check_grad` pomijają parametry z `frozen` na parametrze albo warstwie, z tym samym filtrem co `BaseOptimizer._iter_params`. Gradient zamrożonego parametru zostaje nietknięty do `zero_grad`. Odskalowanie AMP dzieli dalej wszystkie gradienty. (3) **Granice w jednej polityce.** Każdy argument `add` to granica: `freeze_until=k` zamraża od początku i odmraża od k, `unfreeze_at=k` odmraża od k, `freeze_from=k` zamraża od k. W epoce e działa granica z największym k ≤ e. Przed pierwszą granicą polityka z `freeze_until` zamraża, a inne nie zmieniają stanu. Kolejność kilku polityk bez zmian (D-126). Sprzeczne granice dają `ValueError` w `add`: `unfreeze_at` albo `freeze_from` mniejsze od `freeze_until` oraz zamrożenie i odmrożenie od tej samej epoki (`freeze_from` równe `unfreeze_at` albo `freeze_until`). `freeze_until=k` z `unfreeze_at=k` jest dozwolone. (4) **Walidacja.** `add` wymaga co najmniej jednej epoki. Epoka to liczba całkowita ≥ 0 (także `numpy.integer`, bez `bool`). Inny typ daje `TypeError`, a wartość ujemna `ValueError`. Zmiana publicznego zachowania `Trainer.train` i `FreezeManager.add`. Właściciel zatwierdził wyjątek Q-47 (Z-156). Test Dropout po walidacji jawnie inicjalizuje obie warstwy przed obserwacją, zachowując wszystkie asercje. Wdrożone w F4.8a (testy `5665738`, naprawa w kolejnym commicie). Trainer rozpoznaje oczekujące warstwy przez `_awaiting_initialization()` i przywraca tryby oraz RNG w `finally` (CuPy według D-123 pkt D13). Przy iteratorze jednorazowym cele callbacków wymagające wag trzeba zainicjalizować jawnie. Wspólny filtr `amp.loss_scaler._parameters_with_grad` obsługuje GradientProcessor, LRFinder i skaler. Na bezpiecznym kroku AMP odskalowuje wszystkie gradienty, także zamrożone. FreezeManager sprawdza granice w add i zapisuje je malejąco. Sygnatury bez zmian. |
| D-135 | 2026-12-22 | **Uzupełnienie D-127: kary oczekujące** (pytania w sesji F4.9, odpowiedź właściciela). (1) Forward w trybie treningu z gradientem bez `backward` (np. jawna inicjalizacja przed `train`) zostawia karę oczekującą, a z nią graf wyjścia warstwy. `Trainer` przed forwardem każdej partii odrzuca kary oczekujące z wcześniejszych forwardów, więc nie trafiają do straty pierwszej partii i znikają najpóźniej w niej. W `no_grad()`, w trybie eval i w `evaluate` kary ani grafu nie ma wcale. (2) Lista kar i metoda zbierająca w `Module` nie mają ustalonej nazwy. Testy F4.9 sprawdzają tylko zachowanie (wagi jak torch, `weakref` przy wyłączonym `gc`). Nazwę wybiera agent F4.9N i dopisuje ją do D-127 przy wdrożeniu. Wdrożenie: F4.9N. **Wdrożone w F4.9N:** `Module.pop_activity_penalties()` i lista warstwy `_activity_penalties` (D-127). |
| D-136 | 2026-12-22 | **Uzupełnienie D-127: kary aktywacji w ścieżkach pomocniczych** (Z-157–Z-159, K-637–K-643, przegląd F4.9N-C). Właściciel przyjął Z-157 z wariantem (a) oraz Z-158 i Z-159. (1) **`checkpoint`.** Warstwa z `activity_regularizer` w trybie treningu w przebiegu `checkpoint` bez gradientu (`backend._CHECKPOINT_NO_GRAD`) zgłasza w `BaseLayer.__call__` `NotImplementedError` przed swoim forwardem: kara wewnątrz segmentu jest nieobsługiwana do F8 (D-008), obejście to kara na samym `CheckpointBlock` albo blok bez `checkpoint`. W rekalkulacji kara nie powstaje. Jawne `no_grad()` użytkownika, tryb eval i rozgrzewka `CheckpointBlock` działają jak dotąd. Pełna obsługa (wariant (b): rekalkulacja dodaje gradient kary do gradientu segmentu) w F8 razem z D-008. (2) **`LRFinder`.** `_sweep` przed forwardem odrzuca kary oczekujące kopii modelu, po stracie dodaje sumę kar partii przed `_check_loss` i `scale_loss`, jak `Trainer`, a przy przerwaniu i wyjątku odrzuca kary. Historia `loss` przeglądu zawiera więc karę. (3) **`ModuleList`** korzysta z `BaseLayer.__call__` (bez własnego `__call__`) i zapisuje regularyzatory warstwy ze stanem (`regularizer`, `activity_regularizer`) jak `BaseLayer`. Stan bez tych kluczy wczytuje się jak dotąd (D-123). (4) **`FisherLogit`** tworzy jedynkę na urządzeniu i w dtype wyjścia. (5) **Rola kary.** Kara aktywacji jako `regularizer` warstwy albo parametru daje `TypeError` (komunikat z D-127) na starcie `Trainer.train`, po inicjalizacji leniwych warstw (D-134), a przed `on_train_start`, także bez globalnej kary wag. Wspólny pomocnik w `base_regularizer.py`. (6) **Drugi forward `Noise`** (`consistency`) działa z gradientem, ale na jego czas `BaseLayer.__call__` nie zbiera kar (zmienna kontekstu przywracana w `finally`), więc kary potomków liczą się raz, z pierwszego przebiegu. Inne efekty uboczne drugiego przebiegu (BatchNorm, iteracja potęgowa) bez zmian. (7) **Pozostałe argumenty.** `BaseLayer.__call__` przekazuje do `activity_loss(output, inputs, layer, *args, **kwargs)` pozostałe argumenty wywołania tylko wtedy, gdy są, a `Noise` powtarza z nimi drugi forward. Gdy wywołania nie da się powtórzyć, zgłasza błąd z nazwą warstwy i podpowiedzią trybu `additive`: `TypeError` dla wyjścia innego niż `Tensor`, `ValueError` dla innego kształtu wyjścia drugiego przebiegu. Rozszerzenie podpisu `activity_loss` to zmiana publicznego API, a podklasy z podpisem trzech argumentów działają dalej na warstwach wywołanych bez dodatkowych argumentów. Wdrożenie: F4.9a (pkt 1–2), F4.9b (pkt 3–5), F4.9c (pkt 6–7). **Wdrożone w F4.9a (pkt 1–2):** `BaseLayer.__call__` zgłasza `NotImplementedError` (klasa warstwy, F8, obejście) przed forwardem warstwy z `activity_regularizer` w trybie treningu, gdy `backend._CHECKPOINT_NO_GRAD` i nie trwa rekalkulacja. Prywatny pomocnik `_recomputing_checkpoint()` w `base_layer.py` wyłącza karę w rekalkulacji, także w forwardzie `checkpoint` zagnieżdżonego w rekalkulacji (dzieli z nią `_CheckpointScope._tensors`). `LRFinder._sweep` odrzuca kary kopii przed forwardem, dodaje sumę kar przed `_check_loss` i `amp.scale_loss`, a w `finally` odrzuca kary przerwanego kroku. Kary oryginału zostają bez zmian. Opisane w docstringach `BaseLayer`, `CheckpointBlock`, `checkpoint` i `LRFinder.find`. Podpisy publiczne bez zmian. **Wdrożone w F4.9b (pkt 3–5):** `ModuleList` bez własnego `__call__`, więc jego `activity_regularizer` liczy karę z wyjścia listy w `BaseLayer.__call__`, a dodatkowe argumenty trafiają do każdego dziecka jak dotąd. Stan listy zawiera `regularizer` i `activity_regularizer` różne od None. Brak tych kluczy w stanie (stan sprzed D-136) zostawia bieżące kary bez błędu także przy `strict=True`. `FisherLogit` liczy `1.0 - output` na urządzeniu i w dtype wyjścia. Prywatny pomocnik `_check_penalty_roles(model)` w `base_regularizer.py` przechodzi `named_parameters(with_layer=True)` i zgłasza `TypeError` (komunikat `_misuse_message()` i ścieżka parametru). `Trainer.train` woła go po inicjalizacji leniwych warstw, a przed `on_train_start`, także bez globalnej kary. Kontrola nie obejmuje warstw bez parametrów, leniwych warstw przy iteratorze jednorazowym ani kar wewnątrz `CompositeRegularizer`. Opisane w docstringach `ModuleList`, `FisherLogit.activity_loss` i `Trainer.train`. Podpisy publiczne bez zmian. **Wdrożone w F4.9c (pkt 6–7):** prywatna zmienna kontekstu `_collecting_penalties` i menedżer `_activity_penalties_paused()` w `base_layer.py` (przywracanie w `finally`, lokalnie dla wątku). `BaseLayer.__call__` nie zbiera kar w tym zasięgu i woła `activity_loss(out, x, self, *args, **kwargs)`, co bez dodatkowych argumentów jest dotychczasowym wywołaniem. Zmiana publicznego API: podpis `activity_loss(output, inputs, layer, *args, **kwargs)` w `BaseRegularizer`, `ActivityRegularizer`, `Activity`, `ActivationHook`, `FisherLogit` i `Noise` (opisany w docstringu `ActivityRegularizer`). `Noise` (`consistency`) woła `layer.forward(x + ε, *args, **kwargs)` z gradientem w tym zasięgu. `TypeError`, gdy wyjście pierwszego albo drugiego przebiegu nie jest `Tensor` (pierwsze sprawdzane przed drugim forwardem), `ValueError` przy innym kształcie. Komunikat podaje klasę warstwy i `Noise(mode='additive')`. Zamrożony `Contractive` zachowuje podpis trzech argumentów (K-644). |
| D-137 | 2026-12-23 | **Kolejność optymalizacji F8 i sumy z rozproszeniem w float16** (Z-162, K-645, K-646, pomiar F4.10). Właściciel przyjął Z-162. (1) **K-645 przed F8, w zadaniu F4.10a (T+N, przed F4.11).** Każda suma z rozproszeniem (`xp.add.at`, `_scatter_add_flat`) do bufora float16 (`backend.C_DTYPE`) liczy w typie mastera (`backend.DTYPE`) i rzutuje wynik raz, na końcu, na dtype bufora. Dotyczy backwardu `slice` z tablicą indeksów (`Embedding` pod AMP), `gather`, `pad`, `repeat`, col2im (1D–3D i transpozycje) i `_linear_resize`. Bufory float32 i float64, polityka AMP (`FP16_SAFE`), dtype gradientów i publiczne API bez zmian. Powody: dokładność (w float16 2048 + 1 = 2048) i szybkość (operacje atomowe float16 na tych samych adresach, 11,15 wobec 0,052 ms dla backwardu `Embedding` M3). (2) **Kolejność w F8** (szkic F8 w PLAN.md): K-646 (jedna kontrola skończoności gradientów na urządzeniu) → im2col/col2im (buforowane indeksy, `col2im` bez `add.at` po elementach) → Adam łączony → LayerNorm/BatchNorm łączone → attention (rotary, maska, reshape) → rzutowania AMP raz na krok → GELU na CPU bez `x ** 3` → D-126 na końcu. Każdy krok mierzy `scripts/benchmark.py` przed i po. [PLAN] kerneli CUDA (D-026) wybiera operacje według tego pomiaru. **Wdrożenie pkt 1 (F4.10a, K-645):** pomocnik `_scatter_sum_dtype` w `core/tensor/utils.py`. `pad` rzutuje raz po wszystkich osiach, bilinearny `upsample` raz na oś. RTX 4090: backward `Embedding` z AMP 10,87 → 0,073 ms, krok M3 z AMP 47,64 → 34,42 ms, bez AMP bez zmian. |
| D-138 | 2026-12-23 | **Optymalizacje z pomiaru F4.10 jeszcze w F4** (polecenie właściciela: prompty do zmian przyspieszających AMP i pracę bez AMP, zebrane w kilka zadań). Zmienia miejsce z D-137 pkt 2: pozycje 1–7 wykonują F4.10b–F4.10e po F4.10a, a przed F4.11. W F8 zostają D-126 i [PLAN] kerneli CUDA (D-026), z wyborem operacji według pomiaru po F4.10e. (1) **F4.10b** (S+N): wątki BLAS na podzie według limitu cgroup w preludium `remote_gpu.py` (Z-163), sześcian w `power` mnożeniem tablic przy tym samym dtype obliczeń pod AMP, bufor kątów rotary i maski przyczynowej z kluczem obejmującym dtype i urządzenie. (2) **F4.10c** (T+N): K-646, czyli jeden odczyt na host na kontrolę zamiast odczytu na parametr; pomiar łańcucha rzutowań AMP i usunięcie tych, które nie zmieniają dtype obliczeń żadnego op-u; docstringi o tym, kiedy AMP daje zysk; model `m3l` w benchmarku. (3) **F4.10d** (T+N): im2col i col2im 1D–3D, grupowane i transponowane, jako pętla po przesunięciach jądra (wycinki z krokiem), bez tablic indeksów i `add.at`. (4) **F4.10e** (T+N): Adam w miejscu z korekcją obciążenia jako liczbą Pythona, LayerNorm i BatchNorm z jednym węzłem autogradu i analitycznym backwardem. **Zasady wspólne** (PLAN.md §6, „Optymalizacje F4.10b–F4.10e”): wyniki i publiczne API bez zmian; bez własnych kerneli (`ElementwiseKernel`, `RawKernel`, `cupy.fuse`); testy ochronne z wyrocznią przed zmianą, jeden punkt = jeden commit; pomiar `scripts/benchmark.py` przed i po. Stop, gdy któryś model jest wolniejszy o ponad 3% albo zmiana wymaga innego dtype obliczeń pod AMP. Zmiana polityki AMP (`FP16_SAFE`, `FP32_FORCE`) pozostaje decyzją właściciela (Z z pomiarem). **Wdrożenie pkt 1 (F4.10b):** wątki BLAS w preludium `remote_gpu.py`; skrót dla wykładnika 2 i 3 w `power` tylko na CPU, bo na GPU odczyt wykładnika synchronizuje hosta; `lru_cache` dla kątów rotary (16) i maski (4), a wynik `make_causal_mask` jest wspólny i w NumPy tylko do odczytu. Krok M3 na CPU poda 4951 → 631 ms, na RTX 4090 29,78 → 29,11 ms bez AMP i 34,35 → 33,92 ms z AMP. **Wdrożenie pkt 2 (F4.10c):** `_all_finite` i `_read_scalars` czytają wyniki wszystkich parametrów jednym odczytem na urządzenie; kontrola skalera (przed `unscale`) i `GradientProcessor` (po nim) zostają osobne. Kopie GPU→host w kroku M3 z 104/154 na 6/7 (bez AMP / z AMP), krok 29,34 → 28,22 i 33,86 → 32,43 ms. Rzutowania AMP bez zmian: każda waga jest rzutowana raz na forward (wspólna tablica GPT dwa razy), a współdzielenie powtórzonych rzutowań daje poniżej 1%. Polityka AMP bez zmian. `m3l` z AMP jest 1,36× szybszy (125,1 → 92,0 ms). **Uzupełnienie (Z-166, przyjęta 2026-12-23):** zadanie **F4.10c2** przed F4.10d usuwa kopie tablic bez zmiany typu w `ops.py` i przy tworzeniu wyników operacji oraz liczenie w float64 w backwardzie `log_softmax` i `max`/`min`. Publiczny `Tensor(data)` i `detach()` nadal kopiują. Operacje zwracające widok (`reshape`, `transpose`, `slice` i podobne) też zostają przy kopii, a zysk z jej pominięcia ma być zmierzony i zapisany jako Z. **Wdrożenie (F4.10c2):** `astype(..., copy=False)` dla wejść, `Tensor._from_result` dla nowych tablic i `_count_ties` w typie gradientu. Wyniki na CPU identyczne co do bitu. RTX 4090, bez AMP / z AMP: M3 27,87 → 23,76 i 32,02 → 27,55 ms, m3l 125,03 → 93,75 i 92,19 → 67,93 ms. Kopię zachowują też `einsum`, `im2col_transpose_flat` i `svd`. Zmierzony wariant bez kopii widoków: Z-168. **Decyzja (Z-168, 2026-12-23):** operacje zwracające widok (`reshape`, `transpose`, `slice` i podobne) nadal kopiują, więc tensory nie współdzielą pamięci. Zysk 1–5% czasu i 14% puli w m3l nie uzasadnia współdzielenia bez kontroli wersji tablic. Do tematu wrócić, gdy zabraknie VRAM, i wtedy z kontrolą wersji (wariant b). **Wdrożenie pkt 3 (F4.10d):** jeden wycinek z krokiem na przesunięcie jądra w im2col, col2im i transpozycjach 1D–3D, bez tablic indeksów i `add.at`. Wyniki na CPU identyczne co do bitu. RTX 4090, bez AMP / z AMP: M2 27,82 → 13,87 i 29,52 → 15,66 ms, CPU poda 1103 → 656 ms. Duże jądra na małych obrazach są na GPU wolniejsze (Z-170). **Uzupełnienie (Z-170–Z-172, przyjęte 2026-12-23):** zadanie **F4.10d2** przed F4.10e kopiuje na CPU tablice po `transpose` blokami po 8 próbek i usuwa nieużywane `_scatter_add_flat`. Ponawianie im2col partiami zostaje jako zabezpieczenie. Duże jądra czekają na kernele CUDA w F8. **Wdrożenie (F4.10d2):** bloki po 8 próbek w backwardzie `reshape` (`_pack_sample_last`), krok M2 na CPU poda 623 → 497 ms, GPU bez zmian. Forward `transpose` bez zmian, bo zachowuje układ źródła, a wariant z układem C daje poniżej progu 5% (Z-174, odrzucona). **Uzupełnienie (Z-173, przyjęta 2026-12-23):** zadanie **F4.10f** po F4.10e, a przed F4.11: im2col i col2im przestawiają oś próbek raz na wywołanie, a nie w każdym przesunięciu jądra. **Wdrożenie pkt 4 (F4.10e):** Adam zmienia `m` i `v` w miejscu, a korekcje, bety i epsilon są liczbami Pythona. LayerNorm i BatchNorm to jeden węzeł autogradu (prywatne `_affine_normalize`), więc hook na wejściu warstwy działa raz, na jej wyniku. `slice`, `where`, `clip` i `repeat` kopiują tablice użytkownika, gdy wynik śledzi gradient (K-649, koszt ok. 1,3% kroku M3). RTX 4090, bez AMP / z AMP: M2 13,59 → 10,25 i 15,36 → 12,02 ms, M3 23,54 → 19,70 i 27,40 → 23,62 ms. **Uzupełnienie (Z-175–Z-177, przyjęte 2026-12-23):** zadanie **F4.10g** po F4.10f, a przed F4.11, przenosi wzorzec Adama na 13 optymalizatorów i naprawia K-650. GroupNorm, InstanceNorm i RMSNorm jako jeden węzeł czekają w F7 na mierzony model, który ich używa. **Uzupełnienie (Z-178, przyjęta 2026-12-23):** F4.10g naprawia też K-651 (kopia tensora indeksu i etykiet w `gather`, `scatter` i `nll_loss`, gdy wynik śledzi gradient). **Wdrożenie (F4.10f):** im2col wycina okna z jednej kopii (C, …, N), a col2im i transpozycje sumują w takim buforze i przestawiają oś próbek raz, po pętli. Krok M2 na CPU poda 485 → 295 ms, na RTX 4090 bez zmian (10,16 → 10,21 ms, z AMP 11,94 → 11,93 ms). **Uzupełnienie (Z-179, przyjęta 2026-12-23):** F4.10g opisuje też w docstringu `_col2im_batched` pamięć col2im po F4.10f (ok. 2× obraz), bez zmiany działania kodu. **Wdrożenie (F4.10g):** 13 optymalizatorów zmienia bufory w miejscu, a hiperparametry i korekcje są liczbami Pythona (`rho_t` w float64, K-652). Krok dla 200 parametrów po 4k na RTX 4090 krótszy o 13–65% (AdamW 27,5 → 15,7 ms, RAdamW 43,5 → 15,3 ms). Operacje kopiują listy i tablice argumentów (K-650), a wartości tensora indeksu tylko dla backwardu (K-651). M2 i M3 bez zmian w granicach rozrzutu. Odczyty norm w LAMB i AdaNorm zostają (Z-180). **Uzupełnienie (Z-180, przyjęta 2026-12-24):** te odczyty usuwa F8, jeśli pomiar pokaże zysk. |
| D-139 | 2026-12-24 | **Kontrakt `lunarlearn.ml`** (punkt kontrolny F4, Q-48–Q-50, K-658–K-674). (1) **Wejście.** `Tensor`, tablica NumPy albo CuPy lub lista. X (n, d), a (n,) działa jak (n, 1). y (n,) albo (n, 1). ValueError dla y (n, k > 1), różnej liczby próbek, pustych danych, złej liczby cech w `predict` i `transform` oraz NaN i inf (NaN przyjmuje tylko `Imputer`). RuntimeError przed `fit` oraz dla `Tensor` albo tablicy CuPy na innym urządzeniu niż aktywny backend. Sprawdzenia i `_encode_labels` są raz, w `ml/base.py`. Dane są stałymi estymatora: `fit` odłącza je od grafu i nie zmienia, a wynik to `Tensor` bez grafu. (2) **Etykiety.** Klasy to dowolne liczby całkowite, `classes_` jest posortowane, a predykcje mają typ etykiet (całkowite float → int64, ułamkowe → ValueError). Numery klastrów i kody `LabelEncoder` są int64. (3) **`score`** zwraca `float`: accuracy albo R². `fit_predict(X, y=None)` ignoruje y. (4) **Definicje i nazwy atrybutów jak w scikit-learn.** Lasso i ElasticNet: cel z 1/(2n). LogisticRegression: średnia entropia + ‖W‖²/(2nC), a dla dwóch klas ‖W‖²/(nC), bo softmax z dwiema kolumnami liczy połowę kary modelu binarnego; nowy argument `tol` i atrybut `n_iter_`. GaussianNB: `eps` mnoży największą wariancję cech, jak `var_smoothing`. LDA: kowariancja / n, `n_components_` ≤ min(K − 1, d). PCA: znak według `svd_flip`. StandardScaler: skala 1 dla stałej kolumny. Zbyt duże `n_neighbors` i `n_components`: ValueError. (5) **Drzewa i zespoły.** Podział o zerowym zysku jest dozwolony. Drzewa dostają `fit(..., sample_weight=None)` i `max_features=None` losowane na podział. RandomForestRegressor ma domyślnie `max_features=1.0`. AdaBoostClassifier to SAMME na wagach, bez losowania, ze stopem przy 1 − 1/K. AdaBoostRegressor to AdaBoost.R2 z ważoną medianą. GradientBoostingClassifier ma liście z krokiem Newtona. (6) **Rekomendacje:** SGD na mini-partiach, nowy argument `batch_size=64`. (7) **Dokładność w float32** daje centrowanie danych, nie wymuszony float64. (8) **Modele losowe** używają `set_seed`, a testy porównują jakość z tolerancją. Zmienia to wyniki przy tych samych `alpha`, `C` i `eps`. Typ kontenera atrybutów (Tensor w `linear`, tablica w pozostałych) zostaje. Wdrożenie: F5.3–F5.9. |
| D-140 | 2026-12-24 | **Losowanie wag leniwych warstw** (Q-51, K-656, uzupełnienie D-134 pkt 1). Właściciel przyjął wariant (a). `Trainer` po pobraniu partii podglądu losuje z bieżącego strumienia ziarno pochodne, tworzy z niego wagi i przywraca stan RNG jak dotąd. Kolejność partii zostaje jak w modelu zainicjalizowanym, a wagi nie powtarzają liczb używanych potem przez głowice pomocnicze, `Dropout` i tasowanie. Wagi przy danym ziarnie będą inne niż dziś. `test_overfit_batch` zależy od ziarna, więc F5.2 może zmienić jego przygotowanie, ale nie próg 0,15. Odrzucony wariant (b): cofnięcie RNG przed utworzeniem wag, bo zmienia kolejność partii i łamie `test_preview_preserves_shuffle`. Wdrożenie: F5.2. |
| D-141 | 2026-12-24 | **Zasady procesu po F4** (punkt kontrolny F4, Q-52, Q-53, Z-185–Z-187). (1) Wolne testy CPU (`pytest -m "slow and not gpu and not network"`, ok. 2 min) uruchamia każde zadanie N i T+N, które zmienia rdzeń albo `Trainer`, i każdy przegląd C. (2) `pytest-xdist` wchodzi do zależności `dev` (F5.0), a limit 2 min domyślnego zestawu zostaje. (3) Kontrakt z D-129 rozstrzyga też urządzenie danych i wyniku, `NaN` i inf, leniwe warstwy i brak `fit`, zapis stanu, agregację partii i typ wyniku. (4) Przegląd C po T+N w rdzeniu i `Trainer` jest zalecany, nie opcjonalny. (5) Zaległe przeglądy F4 pominięte, bo kod z F4.10d przepisało potem F4.10f, sprawdzone w F4.10f-C, a pozostałe były opcjonalne. Wyjątek: F4.8a-C razem z F5.2-C. (6) Merge `rework` → `main` po F5.2 i F5.2-C, na osobne polecenie właściciela (D-078). `main` ma treść `84ab48d`, więc konfliktów nie będzie. |

### 4.2. Otwarte pytania do właściciela

Brak.

Rozstrzygnięte: Q-1 → D-007 · Q-2 → D-013 · Q-3 → D-014 · Q-4 → D-015 · Q-5 → D-059 · Q-6 → D-028 · Q-7 → D-031 · Q-8 → D-060 · Q-9 → D-038 · Q-10 → D-041 · Q-11 → D-056 · Q-12 → D-058 ·
Q-13 → D-070 · Q-14 → D-071 · Q-15 → D-072 · Q-16 → D-073 · Q-17 → D-074 · Q-18 → D-075 · Q-19 → D-076 · Q-20 → D-079 · Q-21 → D-085 · Q-22 → D-086 · Q-23 → D-101 · Q-24 → D-102 · Q-25 → D-105 · Q-26 → D-105 · Q-27 → D-108 · Q-28 → D-109 · Q-29 → D-110 · Q-30 → D-111 · Q-31 → D-112 · Q-32 → D-114 · Q-33 → D-116 · Q-34 → D-117 · Q-35 → D-118 · Q-36 → D-120 · Q-37 → D-121 · Q-38 → D-122 · Q-39 → D-123 · Q-40 → D-124 · Q-41 → D-125 ·
Q-42 → D-126 · Q-43 → D-127 · Q-44 → D-128 · Q-45 → D-123 (Z-131) · Q-46 → D-131 (Z-138) · Q-47 → D-134 (Z-156) ·
Q-48 (definicje `ml`), Q-49 (`sample_weight` i `max_features` drzew), Q-50 (`batch_size` rekomendacji) → D-139 · Q-51 (K-656) → D-140 · Q-52 (`pytest-xdist`), Q-53 (termin merge) → D-141.


---

## 5. Konwencje (uzupełniane w trakcie)

Ustalane w zadaniach F0–F1; agent dopisuje tu wzorce, które obowiązują w całym kodzie.

- Helpery importujemy z `tests.helpers`. Tolerancje są wspólne: float64 `rtol=1e-6`, `atol=1e-8`,
  float32 `rtol=1e-4`, `atol=1e-5`.
  - `numeric_grad(f, *arrays, eps=1e-6)` liczy różnice centralne dla skalarnej funkcji `f`.
    Zwraca krotkę gradientów NumPy float64 o kształtach wejść.
  - `check_grad(fn, inputs, *, eps=1e-6, rtol=None, atol=None, seed=0)` leniwie importuje `Tensor`.
    `fn(*inputs)` ma zwracać jeden tensor. Helper porównuje `backward(v)` dla ustalonego losowego
    `v` z różnicami centralnymi skalara `sum(fn(*inputs) * v)` w float64. Komunikat podaje wejście,
    maksymalne błędy bezwzględny i względny oraz ich indeksy. Funkcje sprawdzane numerycznie muszą być deterministyczne.
  - `assert_close_torch(ours, theirs, rtol=None, atol=None)` porównuje kształty i wartości Tensorów
    LunarLearn, NumPy, CuPy lub PyTorcha po sprowadzeniu na CPU. Używa tolerancji float32, gdy co
    najmniej jedna strona jest float32, a w pozostałych przypadkach tolerancji float64.
  - `to_torch(value, *, dtype=None, device="cpu", requires_grad=False)` zwraca niezależną kopię
    w PyTorchu. `from_torch(tensor)` zwraca odłączoną kopię NumPy na CPU do przypisania wag lub
    utworzenia tensora LunarLearn.
- Fixture `lunar` zwraca `lunarlearn.core`, ustawia CPU, float64, włącza autograd, wyłącza
  mixed precision i przywraca stan backendu oraz generatora NumPy po teście. Fixture autouse
  ustawia seed dla `random`, NumPy i PyTorcha na CPU. Fixture `gpu` zwraca CuPy z ustawionym seedem.
  Testy oznaczone `gpu` są pomijane, gdy CuPy lub urządzenie CUDA są niedostępne.
- `tests/conftest.py` wskazuje `tests/lunar_config.yaml` przez `LUNAR_CONFIG` przed importem pakietu.
  YAML ustawia float32. Dopiero fixture `lunar` przełącza na float64, co ujawnia kopie typu z chwili importu.
  Testy innych konfiguracji uruchamiają świeży proces z własnym katalogiem roboczym i środowiskiem.
- **Kierunek zależności podczas importu (D5 planu F1.1).** `core.backend` jest najniższą warstwą.
  Wyżej są kolejno `core`, `amp`, `nn`, a nad nimi `train` i `quantization`. `utils` i `data`
  zależą od `core`, a `ml` korzysta z `core`, `amp`, `nn` i `train`. Importy na poziomie modułu
  prowadź od warstw wyższych do niższych. Jeśli niższa warstwa
  potrzebuje wyższej dopiero przy wywołaniu, umieść import w funkcji lub metodzie i skomentuj cykl,
  któremu to zapobiega. Ten sam wzorzec służy do rozplątywania cykli między sąsiednimi modułami.
  - `core.tensor.ops.dispatch_amp` importuje dyspozytor z `amp.amp`.
  - `BaseLayer` dziedziczy po `Module`, który nie importuje warstw. Kontenery importują klasy bazowe
    z modułów, w których są zdefiniowane.
  - `CheckpointBlock.__init__` importuje `Sequential` z `nn.container`, a
    `MultiHeadAttention.forward` importuje `LoRAParameter` z `train.finetuning.lora`.
  - `split_dataset_by_indices` i `random_split` w `data.dataloader.utils` importują
    `SubsetDataset` z `data.dataloader.datasets`. `YOLOLoss.forward` importuje `yolo_decode`
    z `train.models.detection.utils`.
- **Import z modułu definiującego (D6 i D7).** Wewnątrz pakietu importuj symbole z modułu,
  który je definiuje, np. `from lunarlearn.nn.layers.base_layer import BaseLayer`. Dotyczy to
  importów z własnego pakietu i jego przodków, także w formie względnej. Import podmodułu, np.
  `from . import ops`, jest dozwolony. Gdy pakiet eksportuje obiekt o nazwie podmodułu, wskaż wprost
  moduł definiujący obiekt. Spoza pakietu można korzystać z jego publicznego API, np.
  `from lunarlearn.core import Tensor`. Importy z pakietów-przodków i cykle na poziomie modułu
  sprawdza `tests/test_import_rules.py` (D-025).
- **`Stateful`** jest zdefiniowany w `lunarlearn.core.stateful`. W kodzie biblioteki importuj go stamtąd.
  Publiczny import `from lunarlearn.nn import Stateful` korzysta z re-eksportu dla zgodności.
- **Kolejność importu tensorów (D2).** `core/tensor/__init__.py` musi najpierw zaimportować `Tensor`
  z `.tensor`. Dopiero po definicji klasy w `tensor.py` wczytywane są `.ops` i `ensure_tensor` z `.utils`,
  używane w metodach klasy. `ops`, `utils` i `parameter` potrzebują zdefiniowanego już `Tensor`.
  Te cztery moduły tworzą jedyny dozwolony cykl importów na poziomie modułu.
- **Zależności opcjonalne (D8).** Importuj je przy wywołaniu funkcji, która ich potrzebuje.
  `History.plot()` ładuje matplotlib, a metody `__getitem__` klas `ImageDataset` i `CSVImageDataset`
  ładują Pillow. Przechwycony `ImportError` wskazuje użytkownikowi, co zainstalować. W często
  wywoływanych ścieżkach można obsłużyć brak biblioteki raz przy imporcie modułu. W
  `data.dataloader.utils` przy braku CuPy `cp = None`, więc rozpoznawanie tablic działa z samym NumPy.
- **Gradienty i graf w operacjach (F1.3N, F1.7a, F1.7dN).** Wzorem są `elementwise_op` i `unary_op` w `core/tensor/ops.py`.
  - `_backward(grad_out)` dostaje gradient bieżącego przejścia. Nie przechwytuj wyniku w domknięciu (D-091).
    Jeśli reguła potrzebuje wartości wyniku, zapisz wcześniej `out_data = out.data`. Dla każdego rodzica reguła woła `p._accumulate_grad(wkład)`. Wkład ma kształt rodzica
    (`unbroadcast`) i może współdzielić pamięć z innymi. Nie modyfikuj `p.grad` w miejscu. Typ wkładu dopasowuje silnik.
  - `_record_backward(out, _backward, a, b)` podpina regułę i krawędzie `_prev`, gdy `out.requires_grad`.
    Krawędzie zapisuje przez `_parents(a, b)` bez powtórzeń, w stałej kolejności (K-071).
  - W forwardzie `checkpoint` operacje i różniczkowalne kopie korzystają z `_record_checkpoint_inputs`.
    Operand z bieżącego zakresu wnosi swoją krotkę `_checkpoint_inputs`. Operand spoza zakresu wnosi siebie,
    jeśli wymaga gradientu. Powtórzenia są usuwane w kolejności pierwszego użycia (K-071). Wyniki pośrednie
    mogą zostać zwolnione, gdy obliczenia przestają ich używać (K-195). Rekalkulacja sprawdza granicę segmentu
    przez `_prev` z grafu autogradu. Dla wyniku bez grafu `_external_inputs` odczytuje jego krotkę.
  - Wynik utworzony w `no_grad()` użytkownika jest stałą i nie zapisuje wejść w żadnym przebiegu (K-423). `no_grad()` i `enabled_grad()`
    przechodzą przez `backend._grad_mode`. Tylko `checkpoint` podaje `by_checkpoint=True`. Nie ustawiaj `AUTOGRAD_ENABLED` bezpośrednio w segmencie.
  - `_CheckpointScope` oznacza jeden przebieg segmentu. Przy rekalkulacji trzyma słabe referencje do wszystkich nowych tensorów
    i zwalnia ich graf także po wyjątku (K-425). Tensor zapamiętany przez segment w trakcie rekalkulacji nie ma więc po `backward` grafu.
  - Po podpięciu grafu operacja zwraca `_apply_activation_hooks(out, a, b)` (K-079 i K-084).
    Hooki gradientu wywołuje `Tensor.backward`.
    Stan po F1.7a: op-y proste nie wywołują hooków `target` w `nll_loss`, `condition` w `where`
    ani `sorted_sequence` w `searchsorted`. `gather` i `scatter` wywołują hooki `index`, a złożenia
    (np. `cross_entropy`) hooki `target`. Porównania, operacje logiczne i `*_like` nie wywołują hooków.
  - `backward()` po przejściu zwalnia graf (`_release_graph`, D-070): tensory z `_prev` tracą krawędzie i regułę oraz dostają `_graph_released`.
    Następny przebieg przez taki tensor zgłasza `RuntimeError`, zanim zmieni gradienty. Kod, który przechodzi ten sam graf drugi raz
    lub czyta `_prev` po `backward`, podaje `retain_graph=True`. Przebieg bez `backward` (np. ewaluacja) wykonuj w `no_grad()`,
    aby uniknąć kosztu budowania grafu. Graf bez `backward` zwalnia się wraz z ostatnią referencją do wyniku (D-091).
  - `checkpoint` powtarza przy rekalkulacji losowania z `np.random` i `cupy.random` oraz `enabled` i `compute_dtype` z `autocast`.
    Prywatny graf rekalkulacji zwalnia sam. Losuj przez globalne `xp.random`. Osobne obiekty generatorów nie są odtwarzane.
    Ograniczenie przy leniwych wagach opisuje K-419, a wykrywanie typu zespolonego dopiero przy rekalkulacji docstring (K-431).
  - Operacja złożona oblicza kroki pośrednie w `with _suppress_activation_hooks():`. Kontekst zawiesza
    wyłącznie hooki aktywacji, także w zagnieżdżonych operacjach złożonych. Po wyjściu z bloku złożenie
    wywołuje `_apply_activation_hooks(out, ...)` dla swoich pierwotnych wejść. Autograd śledzi
    obliczenia pośrednie zgodnie z bieżącym trybem gradientów, a operacje hooka korzystają z gotowego grafu.
  - Argumenty, które nie są tensorami, zamienia `ensure_tensor(b, like=a)`. Wynik ma typ promowany (D-030), a nie `a.dtype`.
- **Testy operacji (F1.4).** `tests/core/ops_registry.py` przechowuje `OpSpec` i generatory `InputCase`.
  Kolejne grupy używają `tests/core/test_ops_b.py`, `test_ops_c.py` i `test_ops_d.py`, na wzór `test_ops_a.py`.
  Tablice NumPy w danych reprezentują argumenty tensorowe. `grad_args` zawiera ich indeksy pozycyjne,
  również dla argumentów zawierających sekwencje tensorów. Sygnaturę wyroczni dopasowuje test grupy.
  Przypadki w punktach nieróżniczkowalnych mają `smooth=False` i są sprawdzane bez różnic skończonych.
  Markery `xfail` należą do konkretnych testów lub parametrów w pliku grupy i podają numer K.
  Każdy op ma też być sprawdzony z wejściem w układzie Fortran (jak po `transpose`) i z hookiem aktywacji,
  na wzór `test_backward_fortran_layout` i `test_activation_hook_replaces_output` z grupy B.
- **Zapis przez spłaszczony gradient.** `xp.zeros_like(a)` zachowuje układ pamięci `a`, a `reshape(-1)` tablicy
  w układzie Fortran zwraca kopię. Jeśli backward sumuje do spłaszczonej tablicy, utwórz ją z `order="C"` (K-139).
- **Testy operacji na GPU (F1.8, krok 11).** `pytest -m gpu tests/core/test_ops_a.py` uruchamia przypadki
  grupy A w procesie pytest. Fixture `ops_backend` z `tests/core/ops_checks.py` korzysta z `lunar` i ma parametry
  `cpu` oraz `gpu` z markerem `gpu`. Ustawia float64, włącza autograd, wyłącza AMP i po teście przywraca stan.
  Przypadki tylko dla CPU mają `@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)`.
  `tests/core/test_ops_devices.py` sprawdza też zgodność float32 po przełączeniu backendu na drugie urządzenie.
- **Backend w czasie wywołania (F1.8, D1–D3).** Importuj moduł przez `import lunarlearn.core.backend.backend as backend`.
  - W `core/tensor/ops.py` wybieraj moduł na podstawie wejść. Przykład dla dwóch tensorów po konwersji
    przez `ensure_tensor` pokazuje sam forward. Jawne urządzenie zachowuje też położenie wyniku redukcji skalarnej.

    ```python
    xp = _array_module(a, b)
    data = xp.matmul(a.data, b.data)
    out = Tensor._from_result(data)
    ```

  - **Własność tablicy (F4.10c2).** Tensor nigdy nie współdzieli pamięci z danymi użytkownika ani z wejściem operacji. Nową tablicę opakuj przez `Tensor._from_result(data, dtype)`, bez kopii.
    Jeśli `data` może być wejściem albo jego widokiem (`reshape`, `transpose`, wycinek, `broadcast_to`, `einsum`), użyj konstruktora `Tensor(...)`, który kopiuje. W razie wątpliwości też. Nową operację dopisz do `tests/core/test_ops_memory.py`.
  - **Argumenty czytane w backwardzie (F4.10e).** Tablicę indeksu, maski, granic albo powtórzeń skopiuj przez `_own_argument`, gdy wynik śledzi gradient (`_tracks_grad`). Inaczej jej późniejsza zmiana psuje gradient bez ostrzeżenia (K-649).
    Listę albo tablicę osi, szerokości i kształtów kopiuj przez `_own_sequence` (K-650), a indeks lub etykiety, które mogą być tensorem, bierz z `_index_tensor(index, source, tracked)` (K-651).
  - **Optymalizatory (F4.10e, F4.10g).** Bufory stanu zmieniaj w miejscu, a hiperparametry i korekcje trzymaj jako liczby Pythona. Nie zmieniaj w miejscu tablicy gradientu ani nie zapisuj jej w stanie.
  - **Sumy po kilku początkowych osiach (F4.10e).** Na GPU sumuj oś po osi (`unbroadcast`), a nie jednym `sum(axis=(0, 1))`, które trafia do wolnego ogólnego kernela.
  - **Bez zmian w miejscu na wynikach (F4.10c2).** Backward może czytać tablicę samego wyniku (`softmax`, `log_softmax`, `norm`, `solve`). `out.data[...] = ...` między forwardem a `backward`, także w hooku aktywacji, daje zły gradient bez ostrzeżenia.
    W miejscu zmieniaj tylko liście (wagi, po `backward`), bufory i gradienty.

  - Dla surowych tablic i gradientów używaj `backend.get_array_module(*arrays)`. Funkcje `*_like` korzystają
    z urządzenia wejścia. Dane hosta w operacji z tensorem przekazuj przez `ensure_tensor(value, device=a.device)`.
    Transfer między tensorami z różnych urządzeń wymaga jawnego `Tensor.to(device)`.
  - W funkcjach tworzących bez tensora wejściowego i w pozostałym kodzie pobieraj `xp` wewnątrz funkcji.
    Odczytuj `backend.DTYPE`, `backend.C_DTYPE` i flagi bezpośrednio w miejscu użycia.

    ```python
    def zeros(shape, dtype=None):
        xp = backend.xp
        dtype = backend.DTYPE if dtype is None else dtype
        return xp.zeros(shape, dtype=dtype)
    ```

  - `tests/test_backend_guard.py` sprawdza kod wykonywany przy imporcie, w tym ciała klas, dekoratory i wartości
    domyślne. Zakazuje odczytów `backend.*`, importu nazw stanu, tworzenia `Tensor` lub `Parameter`, wywołań
    `ops.*` oraz wywołań zaimportowanych funkcji odczytujących stan, np. `get_device()` i `is_gpu()`.
    Wyjątkami są adnotacje, `no_grad`, `enabled_grad` i moduł definiujący backend.

---

## 6. Znane problemy

Zamknięte wpisy: F0–F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`, F3 w `docs/archive/F3.md`.

Format: `K-xxx` — `plik:linia` — objaw — (podejrzana) przyczyna. Jeden wpis na **jedną przyczynę**, nie na test.
Status: `otwarte` / `naprawione (commit)` / `zamrożone`. Nowe wpisy dodawaj na końcu z kolejnym numerem.
Ścieżki względem `lunarlearn/`.

| ID | Status | Miejsce | Opis |
|---|---|---|---|
| K-014 | zamrożone | `nn/regularizers/jacobian.py:62`, `nn/regularizers/hessian_trace.py:67` | Autograd nie wspiera pochodnych 2. rzędu (`ops.grad`, `backend.BACKWARD_CREATE_GRAPH`). D-008. |
| K-021 | zamrożone | `quantization/quantized_model.py:8`, `quantization/quantization.py:24` | `super.__init__()` zamiast `super().__init__()`; niezdefiniowane `model`; `Tensor._activation_hooks` jako globalny hook. |
| K-023 | naprawione (F4.6N, `63b43bb`) | `train/metrics/utils.py:319`, `:471` | Niezdefiniowane `ops`, `box_iou`. Sonda F3.27: `InceptionScoreSplit` kończy się `NameError`. Zadanie: F4.6. |
| K-026 | otwarte | `examples/train_clip.py:45,55`, `examples/train_dino.py` | Niezdefiniowane nazwy (`optimizer`; `ops`, `DINO`, `VisionTransformer`, `AdamW`, `multi_crop_loader`). Naprawa w F7. |
| K-030 | częściowo naprawione (`d8ff62e`) | `train/models/detection/__init__.py`, `train/models/vision/__init__.py`, `data/synthetic/train_test_split_interactions.py` | Wyeksportowano FasterRCNN z publicznymi komponentami, GoogLeNet i rodzinę Swin (D-015). Decyzja o eksporcie `train_test_split_interactions.py`: zadanie F6. |
| K-035 | częściowo naprawione (`a3632fd`) | `train/models/vision/swin.py:12-13,24-25` | F3.19N usunęło współdzielenie list depths i num_heads w `nn/transformer/swin_transformer.py`. Zoo nadal ma listy jako domyślne argumenty, ale przekazuje je do `SwinTransformer`, który je kopiuje. Przegląd F3.19N-C (docs/archive/F3.md): zmiana `Swin().swin.depths` nie zmienia następnej instancji. W F7 zostaje tylko zamiana na krotki (styl, D-106). |
| K-059 | otwarte częściowo | `data/datasets/datasets.py:1086,1436`, `data/augmentation/utils.py:272` | Wczytywanie plików MAT używa SciPy, a synonimy wymagają NLTK i WordNet. Importy są leniwe. Zależności trafią do extra `data` (D-059). Zadanie: F6. Naprawy K-155, K-157 i K-158 w `e17ea43` usunęły zależność interpolacji od SciPy. |
| K-198 | zamrożone | `quantization/utils.py:112` (`quantize_4bit`) | `fake_quantize_4bit` z włączonym gradientem trafia na `ops.argmin(diffs, dim=1)` i zgłasza `TypeError`, ponieważ `argmin` przyjmuje `axis`. Potwierdzone przed i po F1.7dN. W `no_grad()` `fake_quantize_4bit` zwraca wejście bezpośrednio, więc ręczne `_prev` z tej funkcji nie uczestniczy w forwardzie `checkpoint`. |
| K-224 | otwarte → F5.8 | `ml/cluster/kmeans.py:77` | CuPy nie obsługuje `random.choice(n, p=probs)` bez `size`, więc `KMeans` i `MiniBatchKMeans` zgłaszają na GPU `NotImplementedError`. Sprawdzona poprawka: `int(xp.random.choice(n_samples, size=1, p=probs)[0])`, która na CPU daje te same losowania. → F5. F4.11, GTX 1060: tak samo pada `GaussianMixture`, które startuje od `KMeans`. |
| K-225 | otwarte | `data/synthetic/utils.py:208,246`, `data/synthetic/make_shapes_detection_occluded.py:108-109` | `xp.clip` dostaje liczbę `float`, co w CuPy daje `AttributeError: 'float' object has no attribute 'clip'`. Na GPU nie działają `make_shapes_detection`, `make_shapes_detection_occluded`, `make_shapes_segmentation` i `make_bouncing_shapes_tracking`. W `utils.py` wystarczy przyciąć gotową tablicę ramki (sprawdzone), a w `occluded` użyć `min` i `max` na liczbach (niesprawdzone). → F6. |
| K-227 | otwarte | `data/synthetic/make_regression.py:39` | `_get_rng(xp, random_state)` przekazuje dwa argumenty do funkcji jednoargumentowej. `make_regression()` zgłasza `TypeError`. → F6. |
| K-228 | otwarte | `data/synthetic/utils.py:187` (`_triangle_mask`), wywołania w `make_shapes.py:108,131`, `make_bouncing_shapes.py:86`, `make_shapes_caption.py:67`, `make_attribute_binding.py:66` | Wywołania nie pasują do `_triangle_mask(yy, xx, cy, cx, size, theta, dtype)`, które zwraca parę (maska, wierzchołki). `make_shapes` pomija `dtype`, a `make_bouncing_shapes` podaje `r` (`TypeError`). `make_shapes_caption` i `make_attribute_binding` z kształtem `triangle` używają całej pary jako maski (`IndexError`). → F6. |
| K-229 | otwarte | `data/synthetic/make_sparse_classification.py:83` | `inf_sorted[pos]` jest liczone przed odrzuceniem `pos == n_informative`, więc na CPU `make_sparse_classification()` zgłasza `IndexError: index 50 is out of bounds`. Na GPU błąd się nie pojawia, bo CuPy nie zgłasza indeksów spoza zakresu. → F6. |
| K-233 | otwarte | `train/models/vision/resnet.py:17–26,31` | `ResNet` ustawia `self.groups` po wywołaniach `_make_layer`, które już odczytują to pole. `ResNet18(stem=False)` kończy się `AttributeError` na CPU. Zadanie: F7. |
| K-234 | naprawione (F4.2) | `utils/serialization.py:22,29` | `serialize_value` pozostawia elementy zespolone zwrócone przez NumPy, których `json.dumps` nie obsługuje. Na CPU `json.dumps(serialize_value(np.array([1 + 2j])))` zwraca `TypeError`. Stara funkcja z `core/engine/engine.py` zachowywała się tak samo. Zadanie: F4.2 (D-123). |
| K-255 | otwarte | `nn/gans/utils.py:81–87,95–99` | `r1_penalty` i `standard_penalty` liczą normę gradientu wejścia po skalowaniu pomocniczej straty bez dzielenia przez S. Na GPU dla D(x) = −x, x o kształcie (2, 1) i γ = 2 kara R1 wyniosła 1 bez AMP i 256 przy S = 16 (czynnik S²). Zadanie: F7 (Z-050). |
| K-256 | otwarte | `nn/gans/gan.py:80,94,102` | `GAN.step` zwraca `d_loss` i `g_loss` po `scale_loss`, czyli pomnożone przez S, np. 1328 przy S = 1024. Zapamiętać wartości przed skalowaniem. Błąd sprzed F1.10. Zadanie: F7. |
| K-269 | otwarte częściowo | `nn/transformer/transformer.py`, `train/models/nlp/bert.py:48,66–67` | F2.3N (`f71e81f`) poprawiło układ wag Dense. F3.11N (`6fa6b57`) wiąże W (vocab, d) z projekcją Transformera po utworzeniu biasu i kształtów. W F7 pozostaje BERT. Powinien liczyć A @ W.T z tym samym parametrem embeddingu w układzie domyślnym. Wstawienie W przed inicjalizacją pomija bias i kształty. |
| K-272 | naprawione dla optymalizatorów (`c0b463c`) i LRFinder (`a55123f`) | `nn/optim/optimizers/base_optimizer.py:15–52` | `state_dict()` kopiuje głęboko słownik, którego kluczami są obiekty `Parameter`. Po wczytaniu klucze to inne obiekty, więc stan traci powiązanie z parametrami, w tym momenty i liczniki aktualizacji. Klucze powinny być nazwami parametrów. Przegląd F3.21N-C (docs/archive/F3.md): także wczytanie do tej samej instancji gubi stan. W `Ranger` i `Ranger21` wolne wagi Lookahead, EMA i liczniki startują od nowa (po 4 krokach z k=3 różnica 0,16 względem przebiegu bez przerwy). `AdaBound.initial_lr` nie trafia do stanu (jak `base_lrs` u autorów). F3.24N kopiuje model i optymalizator razem na czas próby. Ogólny zapis i odczyt pozostają w F4. Sonda F3.27: Adam wznowiony ze `state_dict` różni się od przebiegu bez przerwy o 0,092 (CPU) i 0,078 (GPU), SGD dokładnie. Sesja 1 F4.3 potwierdza odtworzenie stanu po nazwach. Plik i wznowienie trenera sprawdzą sesje 3–4. |
| K-286 | naprawione (`1543ab5`) | `train/trainer.py:59–64,248–254,326–332,387–390,429–433`, `train/callbacks/` | `Trainer` woła `on_batch_end` i `on_epoch_end` z innymi argumentami, niż przyjmują `EarlyStopping` i `ModelCheckpoint`, które nie mają też `on_batch_end`. `stop_training` nikt nie czyta. Brak klasy Callback i hooków początku i końca treningu, niepełny rekord epoki. Zadanie: F4.4N (D-124). |
| K-302 | naprawione (`b96e601`) | `nn/module.py:9–14,103–107` | `state_dict()` dla pary modułów, w której dziecko ma atrybut wskazujący na rodzica, kończy się `RecursionError`. Potwierdzone przed i po F2.1N. Przejście do zapisu nie pamięta odwiedzonych modułów. Zadanie: F4.1, zachowanie według D-065. |
| K-304 | otwarte częściowo | `train/models/vision/regnet.py:52` | F3.9N (`5431ac4`) przywraca odłożony stan ClassEncoding. F3.17N (`5257bef`) stosuje odłożony stan zaraz po utworzeniu skrótu we wszystkich sześciu blokach. Pozostaje RegNetBlock (F7). |
| K-305 | naprawione (`b96e601`) | `nn/layers/base_layer.py:120–127` | Warstwa z jednym Parameter z `__init__` i drugim tworzonym leniwie uchodzi za zainicjalizowaną, więc `load_state_dict` po cichu odrzuca stan drugiego. W repo nie ma dziś takiej klasy. Zadanie: F4.1 (D-123), razem z K-592. |
| K-328 | naprawione (`b96e601`) | `nn/layers/base_layer.py:107,129–130` | `BaseLayer` odkłada nadmiarowe klucze wczytane do warstwy bez parametrów. Po wczytaniu starego stanu `Dropout` ponowny zapis przed `initialize()` zachowuje odłożony klucz `keep_prob`. Próba z wartością 0,8 w stanie i 0,5 w konstruktorze potwierdziła ustawienie 0,5 oraz zniknięcie odłożonego klucza po `initialize()`. Zadanie: F4.1 (D-123, nadmiarowy klucz). |
| K-398 | naprawione (F4.9N, `417cd3f`) | `nn/regularizers/activity.py`, `noise.py`, `contractive.py`, `activation_hook.py`, `fisher_logit_trace.py` | Brak `layer.A` (w `Contractive` brak `dA_dX`) powodował ciche zero. `ActivationHook` najpierw próbował `func(layer)`. Sonda F3.27: `Activity` zwraca 0. Tryb `consistency` w `Noise` liczy λ·mean(szum²), więc nawet przy ustawionym `A` kara nie zależy od wag. `Contractive` wymaga jakobianu (D-008). Zadanie: F4.9 (D-127), `Contractive` do F8. F4.9: 32 przypadki `xfail` w `tests/nn/regularizers/test_activity_regularizers.py` (24 CPU, 8 `gpu`), naprawa F4.9N (D-135). |
| K-417 | otwarte | `train/models/nlp/gpt2.py` | `pad_idx` podawane pozycyjnie trafia do `tgt`, `generate` jest zawsze generatorem, a `concatenate(dim=)` zgłasza `TypeError`. Zadanie: F7. |
| K-426 | otwarte → F5.4 | `ml/linear/logistic_regression.py:29–32,49–58` | Regresja po `3930b3f`. Dla X = [−2, −1, 1, 2] z `requires_grad=True`, etykiet [0, 0, 1, 1] i `max_iter=2` druga iteracja `fit` wpada na zwolniony graf `reshape` utworzony przed pętlą. Tak samo dla macierzy cech będącej wynikiem operacji z gradientem. CPU i GPU, bez AMP, na `f323e7f` oba przypadki kończą trening. Traktować cechy jako stałe dane estymatora i odłączyć je przed zmianą kształtu (Z-069). Zadanie: F5. |
| K-442 | otwarte | `data/datasets/datasets.py:1301–1304`, `:1379–1381`, `data/datasets/utils.py:43–50` | Przy niezgodnym MD5 `load_cifar10` wywołuje `_download(url, tgz)` bez `expected_md5`. Pomocnik uznaje każdy niepusty plik za poprawny i nie sprawdza też nowego pobrania. Sonda F3.6 (docs/archive/F3.md) na tymczasowym pliku z treścią `b'bad'` potwierdziła powrót bez próby pobrania. Ten sam wzorzec ma `load_cifar100` (`datasets.py:1379–1381`). Przekazać oczekiwane MD5 do pomocnika (F6, Z-077). |
| K-447 | naprawione (`b96e601`) | `core/tensor/parameter.py:98`, `core/tensor/tensor.py:205` | Przegląd F3.8N-C (docs/archive/F3.md). `load_state_dict` przypisuje dane przez `data[...] = …`, więc zapisany kształt rozgłasza się do bieżącego. Stan `LayerNorm()` z wagą (4,) wczytany do `LayerNorm(axis=None)` z wagą (3, 4) daje 3 kopie wiersza bez błędu. Bias `Dense` z kształtu (1,) wypełnia wszystkie 3 elementy. Niezgodny kształt daje `ValueError` NumPy bez nazwy parametru, np. stara waga LayerNorm (1, 3, 4) przy nowej (4,). `master_grad` jest kopiowany bez kontroli kształtu. PyTorch zgłasza „size mismatch for weight” z oboma kształtami. Zadanie: F4.1 (D-123, Z-081). |
| K-470 | otwarte | `train/models/nlp/gpt2.py:71`, `train/models/nlp/llama.py:63`, `train/models/nlp/t5.py:56-61` | Przegląd F3.11N-C (docs/archive/F3.md). `generate` podaje w każdym kroku całą sekwencję razem z cache. `Transformer.forward` traktuje wejście jako nowe tokeny po prefiksie z cache, więc prefiks się dubluje, pozycje przesuwają, a po kilku krokach przekroczony jest `max_len`. Błąd był też przed F3.11N (cache doklejał całą sekwencję). `T5.generate` rozpakowuje dwie wartości z `Transformer.decoder`, który zwraca trzy, i traktuje stany ukryte jako logity. Poprawka: przy cache podawać tylko nowe tokeny, w T5 dodać projekcję. Zadanie: F7, razem z K-417. |
| K-471 | naprawione (`b96e601`) | `nn/transformer/transformer.py:220-223`, `nn/layers/base_layer.py:116-135` | Przegląd F3.11N-C (docs/archive/F3.md). Stan `Transformer` zapisuje wspólną W pod `enc_embedding`, `dec_embedding` i `linear` (zgodnie z F4/D-065: moduł współdzielony pod każdą ścieżką). Gdy kopie się różnią, świeży model bierze W z `enc_embedding`, a zainicjalizowany z `linear`, bo wczytuje kolejno do tego samego parametru. Sprawdzone: stan z `linear.W + 1` daje różne modele zależnie od tego, czy model był już uruchomiony. Dotyczy tylko niespójnego stanu, np. ręcznie zmienionego. Zadanie: F4.1 (D-123: różne kopie dają `ValueError` z obiema ścieżkami). |
| K-475 | zamrożone | `quantization/utils.py:187–191` (`fake_quantize_4bit`) | K-198 zasłania osobny błąd reguły STE. Reguła zwraca gradient, ale nie dopisuje go do gradientu wejścia. Przed F3.14b silnik wywołałby ją bez wymaganego argumentu. Po F3.14b dostaje argument, ale `_parent_grads` odczytuje wkłady z rodziców. W izolacji oryginalna reguła na krawędzi z jednym rodzicem przy gradiencie 1 pozostawia `x.grad` równe `None` zamiast 1. Do uwzględnienia po odmrożeniu (D-009). |
| K-490 | otwarte | `train/models/vision/resnet.py:12–15,21–23` | Przegląd F3.17a-C (docs/archive/F3.md). Łodyga i głowa `ResNet` podają moduły do `ModuleList` pozycyjnie, a `ModuleList.__init__(modules=None)` (`nn/container.py:10`) przyjmuje jedną listę. `ResNet18()`, `ResNet50()` i `ResNeXt50()` z domyślnym `stem=True` kończą się `TypeError: ModuleList.__init__() takes from 1 to 2 positional arguments but 5 were given` (CPU, `cc58ac4`), zanim dojdą do K-233. Poprawka: `Sequential(...)` albo `ModuleList([...])`. Zadanie: F7. |
| K-491 | otwarte | `train/models/vision/resnet.py:38–43` | Przegląd F3.17a-C (docs/archive/F3.md). `_zero_init_residual` wywołuje `m.norm2.zero_init()`, a `zero_init` w BatchNorm to flaga konstruktora (`nn/layers/batchnorm.py:74`), więc konstruktor kończy się `TypeError: 'bool' object is not callable`. Ponadto `hasattr(m, "norm2")` jest prawdziwe także dla Bottleneck i ResNeXt (mają `norm2`), więc gałąź `norm3` nigdy się nie wykona. Torchvision zeruje ostatnią normę gałęzi (`bn2` w Basic, `bn3` w Bottleneck) i tylko przy `zero_init_residual=True` (domyślnie False). Bez normy (`norm2 is None`) wywołanie też padnie. Zadanie: F7 (decyzja o domyślnym zerowaniu przy teście L1). |
| K-492 | otwarte | `train/models/vision/resnet.py:12` | Przegląd F3.17a-C (docs/archive/F3.md). Konwolucja 7×7 łodygi ma bias przed BN, wbrew D-101 (K-486) i torchvision (`bias=False`). Po obejściu K-233, K-490 i K-491 w sondzie: ResNet-18 11 689 576 i ResNet-50 25 557 096 parametrów, o 64 więcej niż torchvision (11 689 512, 25 557 032). Bloki i głowa są zgodne. Poprawka: `Conv2D(64, 7, strides=2, padding=3, bias=False)`. Zadanie: F7. |
| K-493 | otwarte | `train/models/vision/resnet.py:18–21,30–35,74` | Przegląd F3.17a-C (docs/archive/F3.md), skutek D-101 (c). `ResNeXt50` buduje etapy z `filters` 64, 128, 256, 512 jak dla Basic/Bottleneck, a w `ResNeXtBlock` `filters` to liczba kanałów wyjściowych. Przy nowym domyślnym `bottleneck_ratio=2` powstają szerokości 32, 64, 128, 256 w 32 grupach (32×1d … 32×8d) i wyjście 512 kanałów: 1 971 400 parametrów zamiast 25 028 904 (sonda po obejściu K-233, K-490, K-491). Przed D-101 (ratio 4) model padał w pierwszym forwardzie (16 kanałów na 32 grupy), teraz działa po cichu ze złą architekturą. Poprawka: etapy ResNeXt z `filters` 256·2^i (`ResNeXtBlock(256)` to pierwszy etap ResNeXt-50 32×4d, docstring bloku). Bloki złożone tak w sondzie dają dokładnie 25 028 904. Zadanie: F7. |
| K-494 | otwarte | `nn/resblocks/base_resblock.py:28–31` | Przegląd F3.17a-C (docs/archive/F3.md), drobne. `_positive_int` sprawdza `isinstance(value, int)`, więc odrzuca liczby całkowite NumPy: `BasicResBlock(np.int64(8))` → `ValueError: filters must be a positive integer, got np.int64(8)`, a `Conv2D(np.int64(8), 3)` i `Dense(np.int64(8))` działają (`numbers.Integral`, `nn/layers/conv_nd.py:67`, `dense.py:62`). Odstępstwo od stylu rodziny (AGENTS.md §6.1). Poprawka: `isinstance(value, Integral)` przy zachowanym wykluczeniu `bool`, test z `np.int64`. Zadanie: F7, razem z K-490–K-493 (Z-101). |
| K-502 | otwarte | `train/models/vision/googlenet.py:15,49–68` | Przegląd F3.18a-C (docs/archive/F3.md). `ConvBlock` ma domyślne `bias=True` i nie wiąże go z `norm_layer`, więc konwolucje łodygi `conv1`, `conv2a` i `conv2b` mają 320 biasów przed BN (64 + 64 + 192), wbrew D-102 (b) i torchvision (`BasicConv2d`, `bias=False`). Jak K-492 w ResNecie. Po D-102 bloki Inception nie mają już biasów przy normie, więc to jedyne zbędne biasy modelu. Poprawka: `bias=None` w `ConvBlock` oznaczające `norm_layer is None`, jak `InceptionV1Block`. Zadanie: F7, zadanie N dla GoogLeNet (Z-104). |
| K-503 | otwarte | `train/models/vision/googlenet.py:71–146` | Przegląd F3.18a-C (docs/archive/F3.md). Liczba parametrów różni się od torchvision 0.20.1: z BatchNorm2D 7 006 152 wobec 6 624 904 (`aux_logits=False`), bez normy 6 998 552. Różnicę 381 248 wyjaśniają K-502 (320) i gałąź „5×5”: zoo buduje 5×5 jak GoogLeNet (Szegedy i in. 2015, tab. 1), a torchvision 3×3 („known bug”, zachowany dla zgodności wag), 595 200 − 214 272 = 380 928 wag w dziewięciu blokach. Wagi torchvision nie dadzą się więc wczytać do `InceptionV1Block`. Inne różnice bez wpływu na liczbę parametrów, ważne przy wczytaniu wag: BN `eps=1e-3` (tu 1e-5), max pool z `ceil_mode=True` bez paddingu (tu `padding=1`, inne okna przy tym samym kształcie), ostatni pool 2×2 (tu 3×3), domyślne głowice pomocnicze (13 004 888 parametrów), dropout 0,2 (tu `keep_prob=0.6` jak w publikacji), `transform_input`. Właściciel wybrał wariant torchvision (D-103): jądro 3×3 przez `kernel_5x5` w `InceptionV1Block`, `ceil_mode` w poolingu, 6 624 904 parametrów. Zadanie: F7, zadanie N dla GoogLeNet (Z-104). |
| K-504 | otwarte | `nn/inception/inception_v2_block.py:6–13` | Przegląd F3.18a-C (docs/archive/F3.md), drobne (AGENTS.md §6.2). Docstring `InceptionV2Block` mówi „Pooling defaults to max pooling”, ale nie podaje, że to odstępstwo: Inception-v3 i torchvision (`InceptionA`–`InceptionE`) używają w gałęzi pool average pooling (K-498, D-102 d). Poprawka: jedno zdanie w docstringu. Zadanie: F7, zadanie N dla GoogLeNet razem z K-502 i K-503 (Z-104). |
| K-525 | otwarte (F7) | `nn/layers/conv_patch_embedding.py:29`, `nn/layers/patch_embedding.py:31` | Projekcja łatek nie ma biasu. W ViT (Dosovitskiy i in.) i w oryginalnym Swin projekcja łatek ma bias. `SwinTiny(4)` ma 28 288 258 parametrów, a oryginał 28 288 354 (różnica 96 = bias przy C=96). Liczby z referencji torch z przeglądu F3.19N-C (docs/archive/F3.md) zgodne z torchvision: Swin-T 28 288 354, Swin-S 49 606 258, Swin-B 87 768 224. Bez tego test liczby parametrów L1 w F7 się nie zgodzi. Zadanie F7 (D-106). |
| K-527 | otwarte (drobne, F7) | `train/models/vision/swin.py:40,51,62` | `SwinTiny`, `SwinSmall` i `SwinBase` wymagają pozycyjnego `patch_size` bez wartości domyślnej, więc `SwinTiny()` zgłasza `TypeError`, choć wszystkie warianty publikacji mają łatkę 4. Klasy zoo nie mają docstringów. Zadanie F7 (D-106). |
| K-528 | otwarte (drobne, F7) | `nn/transformer/swin_block.py:63–65` (błąd), `swin_transformer.py:103–125` (miejsce kontroli) | Błąd siatki niepasującej do okna podaje siatkę i okno, ale nie etap, rozmiar obrazu ani warunek. Obraz 8×8 przy łatce 2, oknie 4 i dwóch etapach daje `Cannot tile grid 2x2 with window_size=4. Choose an image size that fits whole windows at every stage.`, a Swin-T przy 192×192 `Cannot tile grid 48x48 with window_size=7…`. Prompt F3.19a (docs/archive/F3.md) chciał w radzie rozmiaru obrazu, przy którym każdy etap ma całe okna. `SwinBlock` nie zna łatki ani liczby etapów. `SwinTransformer` może sprawdzić obraz przed łatkami: każdy bok musi być wielokrotnością `patch_size·window_size·2^(etapy−1)` (16 w teście, 224 dla Swin-T), i podać najbliższe poprawne rozmiary. Wartości i gradienty poprawne. Przegląd F3.19a-C (docs/archive/F3.md). Zadanie N dla Swin w F7, z zakresem rozszerzonym o `swin_transformer.py` (Z-108, D-107). |
| K-546 | otwarte (F7, Z-118) | `train/models/vision/convnext.py:43–44` | Przegląd F3.22a-C (docs/archive/F3.md), sonda CPU. LayerScale `gamma` w `ConvNeXtBlock` ma kształt (1, C, 1, 1) i nie ma oznaczenia (`unit_axes is None`), więc `_unit_reduce_axes` zwraca osie (1, 2, 3). GC w `Ranger21` odejmuje średnią gradientu po kanałach: przy stałym gradiencie `gamma` się nie zmienia (sonda: gradient 1, krok 0). `Muon` traktuje ją jak macierz (1, C) i normalizuje kierunek: gradient [1, 2, 3, 4] przy lr 0,1 daje krok [0,013; 0,025; 0,038; 0,051] zamiast [0,1; 0,2; 0,3; 0,4] dla SGD. W ConvNeXt autorów `gamma` ma kształt (C,), czyli jest wektorem. Ten sam objaw co K-541 i K-543. Poprawka: `self.gamma.unit_axes = ()` (D-111). Z-118. |
| K-574 | naprawione (F4.2) | `nn/regularizers/base_regularizer.py:63–75` | F3.25b (docs/archive/F3.md), sonda CPU. `state_dict` zapisuje bezpośrednie skalary i tablice. Dla ElasticNet i L1 + (L2 + GroupLasso) zwraca jedynie `combine_mode`. Po wczytaniu stanu z λ = 0,17 i 0,34 do kar z 0,01 i 0,02 pozostają współczynniki docelowe. Poszczególne składowe zachowują λ przy osobnym zapisie. Problem niezależny od dtype K-570. Z-126 przyjęta. Zadanie: F4.2. |
| K-581 | naprawione (F4.5N, `42baeeb`) | `train/metrics/basemetric.py:7–8,17–48`, `train/metrics/mse.py:10` | Punkt kontrolny F3, sonda CPU i GTX 1060. `BaseMetric.__init__` nie woła `reset()`, więc `update` przed `reset` kończy się `AttributeError`. `update` sumuje wyniki partii, a `value()` dzieli przez liczbę partii, więc przy partiach różnej wielkości wynik różni się od metryki na wszystkich próbkach (MSE 0,06815 wobec 0,05992 w sklearn). `MSE` zwraca `Tensor` zamiast liczby. Zadanie: F4.5 (D-125). |
| K-582 | naprawione (F4.5N, `42baeeb`) | `train/metrics/accuracy.py:50`, `train/metrics/utils.py:29,67,104,141` | Sonda F3.27. `xp.max(preds.max(), targets.max())` traktuje drugi argument jako oś, więc Accuracy, Precision, Recall i F1 dla etykiet wieloklasowych `(N,)` dają `AxisError` na CPU i `TypeError` na GPU. Liczba klas to większa z dwóch liczb + 1. Zadanie: F4.5. |
| K-583 | naprawione (F4.5N, `42baeeb`) | `train/metrics/utils.py:11–13`, `train/metrics/auroc.py:16–22`, `train/metrics/auprc.py:22` | Sonda F3.27. Dla wyników `(N, C)` pomocniki zakładają cele `(N, C)` (`C = targets.shape[1]`), więc prawdopodobieństwa wieloklasowe z etykietami `(N,)` dają `IndexError`. AUROC i AUPRC tak samo dla `(N, 1)` i `(N, C)` z etykietami `(N,)`. Zadanie: F4.5 (D-125). |
| K-584 | naprawione (F4.5N, `42baeeb`) | `train/metrics/f1_score.py:19–20` | Sonda F3.27. F1 macro i weighted są liczone jako F1 z uśrednionych P i R, a nie jako średnia F1 klas. Multilabel: różnica ze sklearn 0,0019 (macro) i 0,0020 (weighted), wartości klas zgodne. Zadanie: F4.5. |
| K-585 | naprawione (F4.6N, `63b43bb`) | `train/metrics/perplexity.py:33` | Sonda F3.27. `ops.arange` daje indeksy float, więc wybór logitu celu kończy się `IndexError` (`core/tensor/ops.py:2115`). Zadanie: F4.6. |
| K-586 | naprawione (F4.6N, `63b43bb`) | `train/metrics/utils.py:188–193` | Sonda F3.27. `_count_ngrams` rzutuje tokeny na `int`, więc BLEU i CorpusBLEU padają dla `Tensor` i dla tokenów `str` (przykład z docstringu CorpusBLEU, `int('the')`). Na listach liczb wynik zgadza się ze wzorem (0,537285). Zadanie: F4.6. |
| K-587 | naprawione (F4.6N, `63b43bb`) | `train/metrics/utils.py:257–271`, `train/metrics/fid.py` | Sonda F3.27. `_matrix_sqrt` symetryzuje niesymetryczny iloczyn Σ1·Σ2 i dodaje eps do wartości własnych, więc FID wynosi 3,381483 wobec 3,369237 ze `scipy.linalg.sqrtm`. Zadanie: F4.6. |
| K-588 | naprawione (F4.2) | `utils/loggers/history.py:107` | Sonda F3.27. `to_csv` bierze kolumny z pierwszego rekordu, więc rekord z nowym kluczem (np. `val_loss` od epoki 2, `scale` z AMP) kończy się błędem `csv.DictWriter`. Zadanie: F4.2. |
| K-589 | naprawione (`1543ab5`) | `train/callbacks/gradient_check.py:4,19–47` | Sonda F3.27. `gradient_check` używa starego API (`model.forward(X, y)`, `model.backward()`, `model.layers`, `layer.dW`), więc z obecnym `Module` kończy się `AttributeError`. F4.4 z Sequential i loss_fn trafia na ValueError przy model.forward(X, y) albo podwójne epsilon. Zadanie: F4.4N (D-124). |
| K-590 | naprawione (`5addb64`) | `train/freezemanager/freezemanager.py:56–84` | Sonda F3.27. `freeze_until=k` zamraża w epokach < k, ale od epoki k nic nie odmraża, bo odmrożenie obsługuje tylko gałąź `unfreeze_at`. Parametr zostaje zamrożony do końca. `step(epoch=None)` porównuje `None` z liczbą. F4.8 potwierdza też brak TypeError dla step() bez polityk i brak protokołu Callback (trainer.py:278, AttributeError przy on_train_start). Zadanie F4.8N (D-126). |
| K-591 | naprawione (`5addb64`) | `core/tensor/parameter.py:51`, `nn/optim/optimizers/base_optimizer.py:346`, `train/freezemanager/freezemanager.py:52–54` | Sonda F3.27. `Parameter.requires_grad` to zwykły atrybut, który nie dociera do `master`, a `zero_grad` pomija parametry z `requires_grad=False`. FreezeManager ustawia oba, więc gradient zamrożonych wag nadal powstaje i się kumuluje (norma 2,38 po dwóch partiach wobec 1,22 po jednej, na GPU 1,10 wobec 0,557), a pierwszy krok po odmrożeniu go używa. Potwierdzone w F4.8, naprawa F4.8N (D-126). |
| K-592 | naprawione (`b96e601`) | `nn/layers/base_layer.py:116–135`, `nn/module.py:134`, `nn/container.py:21,94` | Sonda F3.27. `load_state_dict` po cichu przyjmuje brakujące klucze (stan `Dense` bez `b`, `Sequential` bez warstwy 2) i nadmiarowe (warstwa `3` w stanie modelu z trzema warstwami) i zwraca `None`. Zadanie: F4.1 (D-123). |
| K-593 | naprawione (F4.5N, `42baeeb`), potwierdzone F4.6 | `train/metrics/mean_average_precision.py:61`, `basemetric.py:86` | Sonda F3.27 wykazała brak count. Konstruktor BaseMetric woła już reset, więc update działa. Po tymczasowej poprawce K-023 i K-622 na kopii value po jednym i dwóch obrazach zgodne z AP. |
| K-594 | naprawione (F4.1a) | `nn/layers/base_layer.py:100–101,130–146` | Przegląd F4.1N-C. Warstwa, której klasa definiuje `initialize`, ale forward go nie wywołuje, na zawsze ma `_awaiting_initialization()`. Dotyczy `ReLU`, `Flatten`, `Activation`, `Dropout`, `PositionalEncoding`, `ScaledDotProductAttention`, `CheckpointBlock`, zewnętrznych `RNN`, `GRU`, `LSTM` i `ConvLSTM` oraz nieużywanych podwarstw (np. `cross_attn` dekodera bez cross-attention). Nadmiarowy klucz z tablicą albo stanem modułu trafia wtedy do `_pending_state`. `strict=True` zwraca `([], [])`, `strict=False` nie wpisuje go do `unexpected_keys`, nic go nie sprawdza, a każdy `state_dict()` zapisuje go ponownie (objaw K-328 dla tablic). Przykład: `Sequential(Dense(3), ReLU())` po forwardzie i `state["1"]["zz"] = np.zeros(2)`. Skalar, słownik bez `_type` i stan `Parameter` dają poprawnie `KeyError`. Sonda dała 54 przypadki na 30 modelach F3 i 24 w porównaniu z torch, innych rozbieżności nie znalazła. F4.1a (Z-132) potwierdziło błąd poza używanym PositionalEncoding. Nieużywane podwarstwy pozostają objęte ograniczeniem D-123. |
| K-595 | naprawione (F4.2, `eaf6a35`, `f264d6b`) | `nn/module.py:149,170`, `core/tensor/parameter.py:117–127` | Przegląd F4.1N-C. `_StateLoad` przekazuje stan obiektów `Stateful` dołączonych do parametru albo warstwy (regularyzator, optymalizator, scheduler) do ich `load_state_dict` dopiero w fazie zapisu, bez wcześniejszej kontroli. Wyjątek z takiego odczytu zostawia model częściowo zmieniony, wbrew D-123. Przykład: `Sequential(Dense(3), Dense(2))` z `SGD` przy `1.W` i stan z `0.W` = 42 oraz `learning_rate = "not a number"`. Odczyt daje `ValueError` NumPy, a `0.W` jest już nadpisane. Te `load_state_dict` po cichu pomijają też nieznane klucze (`if hasattr`). Dziś wymaga to zepsutego stanu, ale `ValueError` z K-574 dla innej struktury kary złożonej (F4.2) trafi w to samo miejsce. Zadanie: F4.2 (kary, Z-133), optymalizator i scheduler F4.3. |
| K-596 | naprawione (F4.2) | `utils/loggers/history.py:5` | F4.2. Brak metod odczytu from_json i from_csv dla eksportowanych rekordów. |
| K-597 | naprawione (F4.2) | `utils/loggers/grads_logger.py:85,199` | F4.2. W epoce logger sumuje stosunki norm gradientu i wagi parametru bez dzielenia przez liczbę próbek tego stosunku. Globalnie zwraca średnią. |
| K-598 | naprawione (F4.2) | `utils/loggers/history.py:150` | F4.2. Wykres dla historii z walidacją od drugiej epoki wywołuje float(None) i zgłasza TypeError także dla całkiem pustej serii. |
| K-599 | naprawione (`eaf6a35`) | `nn/optim/schedulers/base_scheduler.py:44–48` | Przegląd F4.3-C sesji 1. `BaseScheduler.load_state_dict` przypisuje tablice ze stanu bez przeniesienia na urządzenie celu. Stan Adama z `CosineAnnealing` w `optimizer.scheduler` zapisany na GPU i wczytany do optymalizatora na CPU bez `cupy.asnumpy` ma po odczycie `learning_rate` i bufory w NumPy, ale `scheduler.initial_value` w `cupy.ndarray`. Pierwszy `scheduler.step` daje `TypeError: Implicit conversion to a NumPy array is not allowed` (`base_scheduler.py:78`). W losowej sondzie 31/80 przypadków GPU → CPU, wszystkie z CosineAnnealing albo ExponentialDecay. Plik z sesji 3 zwraca tablice NumPy, więc w drodze przez plik problem nie wystąpi. Dotyczy jednak odczytu stanu w pamięci. Naprawa według D8 („tablice trafiają na urządzenie bieżącej wartości”). Zadanie: F4.3, sesja 2, krok 4 (Z-134). |
| K-600 | naprawione (`d0e1cf1`) | `nn/optim/schedulers/base_scheduler.py:152–155`, `nn/layers/base_layer.py:108–111` | Przegląd F4.3-C sesji 2. Scheduler pola warstwy spoza `_state_fields`, np. `Dropout.keep_prob` (D-066: ustawienie poza stanem), zapisuje wartość przez `set_new_value` jako tablicę 0-d. `BaseLayer._named_state_items` dopisuje do stanu każdą tablicę, więc po pierwszym kroku schedulera `model.state_dict()` zawiera `1.keep_prob`. Świeży model ma `keep_prob` typu `float`, a `load_state_dict(strict=True)` daje `KeyError: Unexpected keys: ['1.keep_prob']`. `strict=False` zgłasza ten klucz i zostawia wartość z konstruktora do następnego kroku schedulera. Wznowienie `Trainer` (D15, zawsze `strict=True`) z harmonogramem `keep_prob` jest więc niemożliwe. `lr_scale` działa, bo jest w `_state_fields`. Błąd wynika z F4.1 (ścisły odczyt) i D-066, sesje 1–2 F4.3 go nie wprowadziły. W pierwszej serii losowej sondy F4.3-C każda konfiguracja z harmonogramem `keep_prob` dała ten błąd. Warianty: (a) `set_new_value` zostawia skalar Pythona, gdy bieżąca wartość celu nie jest tablicą; (b) pola sterowane schedulerem w `_state_fields` warstwy (zmienia D-066); (c) `_named_state_items` pomija pole, które jest celem schedulera warstwy. Zadanie: F4.3, sesja 4, krok 8a, wariant (a) (Z-136, D-130). |
| K-601 | naprawione (`3bc2302`) | `core/tensor/parameter.py:115–127,149–152` | Przegląd F4.3-C sesji 2. Samodzielny `Parameter.load_state_dict` sprawdza regularyzator i normalizację dopiero w `_apply_state_dict`. Stan z poprawnym `master_data` i złym `regularizer` (np. `{"bogus": 1}`) daje `ValueError` już po nadpisaniu `master_data` (od F4.2). Od `f264d6b` zmieniony jest wtedy także stan przypiętego optymalizatora i schedulera, bo krok 5 planu wczytuje je w `plan.finish()` przed `_apply_state_dict`. Odczyt przez `Module.load_state_dict` (`_StateLoad.tensor`) sprawdza wszystko przed zapisem. Naprawa: w samodzielnym odczycie dołączyć `regularizer._plan_load` i `normalization._plan_load` do tego samego `_StateLoad`, jak w `_StateLoad.tensor`, a `_apply_state_dict` wywołać bez tych kluczy. Zadanie: F4.3, sesja 3, kroki 6a i 6b (Z-135). |
| K-602 | naprawione (`3bc2302`) | `core/tensor/parameter.py:155–157`, `nn/module.py:215` | Przegląd F4.3-C sesji 2. Scheduler `lr_scale` parametru albo warstwy (podobnie `base_lr` i `weight_decay`, pola `_state_fields`) zapisuje wartość jako tablicę 0-d na urządzeniu `backend.xp`. Odczyt stanu na innym urządzeniu przywraca to pole bez przeniesienia. `Parameter._apply_state_dict` robi `setattr`, a `_StateLoad.restore` przy bieżącej wartości `float` zwraca kopię tablicy ze stanu. Pierwszy krok optymalizatora daje `TypeError: Unsupported type <class 'numpy.ndarray'>` (`base_optimizer.py:283`, `lr * scale`): 8/8 przypadków (parametr i warstwa, AdaS i ExponentialDecay, GPU → CPU i CPU → GPU), gdy krok następuje przed kolejnym krokiem schedulera. W kolejności `Trainer` harmonogram epokowy i krokowy nadpisuje pole przed krokiem, a metryczny nie. Tak zawiodła konfiguracja losowej sondy z Sophią i AdaS na `0.W.lr_scale` (GPU → CPU). Plik z sesji 3 zwraca NumPy, więc odczyt CPU → GPU przez plik też trafi w ten błąd. Naprawa jak K-599: tablica 0-d pola ustawień przyjmuje postać bieżącej wartości (urządzenie i typ tablicy albo liczba Pythona, D17 planu). Zadanie: F4.3, sesja 3, kroki 6a i 6b (Z-135). |
| K-603 | naprawione (`b034347`) | `core/tensor/parameter.py:14–21,172`, `nn/module.py:129` | Przegląd F4.3-C sesji 3. `_restore_setting` (D17) sprawdza kształt i rzutuje typ pola ustawień dopiero w `Parameter._apply_state_dict`, czyli w fazie zapisu. Tablica 0-d w stanie przy bieżącej tablicy n-d (np. `lr_scale` o kształcie wag) daje `ValueError: Cannot load 'setting': expected shape (2,), got ()` po nadpisaniu `master_data`: w `Module.load_state_dict` wag wcześniejszych parametrów (np. `0.W`), a w samodzielnym odczycie wag tego parametru. To samo daje tekst 0-d przy bieżącej tablicy (`astype`). W warstwie (`_StateLoad.fields`) kontrola jest w fazie sprawdzania, ale komunikat też ma ścieżkę `'setting'` zamiast `1.lr_scale` (D-123). Przed `3bc2302` pole było przypisywane bez kontroli, więc błąd nie występował, a wartość zostawała z urządzenia zapisu. Przypadek rzadki: stan i model różnią się postacią pola. Naprawa: konwersja pól ustawień parametru w `_StateLoad.tensor` (i w samodzielnym odczycie) przed zapisem, z pełną ścieżką w komunikacie, a `_apply_state_dict` dostaje gotowe wartości (jak w `BaseScheduler._plan_load`). Zadanie: F4.3, sesja 4, krok 8b (Z-137). |
| K-604 | naprawione (`84591e0`) | `nn/deepsupervision/auxiliary_classifier.py:20`, `nn/module.py:266–267`, `utils/state_file.py:55` | `loss_fn` trafia do stanu głowicy jako żywy obiekt. Zapis NPZ zgłasza TypeError dla CrossEntropy. Reprodukcja w §7 planu F4.3. D-131, ścisły odczyt i test 11.7 przechodzą. |
| K-605 | naprawione (F4.3a) | `core/backend/backend.py:354–361`, `data/dataloader/dataloader.py:95`, `train/gradient_processor/gradient_processor.py:198` | Przegląd F4.3-C sesji 4. Plik zapisany na CPU ma `cupy_seed_pending=True` i `cupy_seed=None`. `_set_rng_state` w procesie już na GPU ustawia tylko flagę. `set_seed` na GPU stosuje ziarno od razu (`backend.py:381–382`). Zaległe ziarno stosują Dropout i funkcje losujące (`ops.py:3935`, `4084`), ale nie tasowanie `DataLoader` ani szum gradientu, które losują z `backend.xp.random`. Pierwsze tasowanie i szum po odczycie zależą więc od wcześniejszego stanu CuPy procesu docelowego, a nie od pliku. Reprodukcja: dwa procesy na GPU z ziarnem 5 i 6 wczytują ten sam stan z CPU i dają różne permutacje przy równej masce Dropout. F4.3a wywołuje `_apply_pending_seed()` na GPU po odtworzeniu ziarna i flagi (Z-139). |
| K-606 | naprawione (`1543ab5`) | `train/callbacks/early_stopping.py:26–49` | Za K-286. Stare API bez metryki milczy. Przy poprawie woła model.save na pliku pkl, odczyt tylko przy zatrzymaniu, on_train_end nie przywraca wag. Sonda na Mock z brakiem val_loss i wynikami 2, 3 dała tylko save i zero ostrzeżeń. D-124 wymaga kopii stanu modelu w pamięci i przywrócenia także po pełnym treningu. F4.4N (Z-141). |
| K-607 | naprawione (`1543ab5`) | `train/callbacks/model_checkpoint.py:24–46` | Za K-286. Warunek zapisu pomija save_best_only, łączy poprawę i period przez OR, bez metryki zapisuje bez ostrzeżenia, wywołuje model.save. Mock z brakiem val_loss i wynikami 2, 3 daje trzy zapisy w trybie domyślnym, a przy False i period=2 dwa zamiast jednego. F4.4N (D-124, Z-141). |
| K-608 | naprawione (F4.4b) | `nn/container.py:15–19,82–86` | Poza F4.4. Sequential i ModuleList w _named_state_items zwracają tylko dzieci. Stan kontenera z Dense ma klucze _type, licznik i 0. Po zapisie w train, eval() i load_state_dict tryby to [False, True]. W F4.4N gradient_check musi niezależnie odtworzyć tryby wszystkich modułów (Z-142). ModuleList gubi też pola BaseLayer (lr_scale, frozen i inne). Zadanie F4.4b. |
| K-609 | naprawione (F4.4a, commit po `5223d13`) | `train/callbacks/early_stopping.py:52`, `train/callbacks/model_checkpoint.py:47` | Przegląd F4.4N-C. Pierwsza metryka równa `NaN` zostaje najlepszą, a każde późniejsze porównanie z `NaN` daje fałsz. EarlyStopping zatrzymuje trening po `patience` epokach mimo poprawy i przywraca model z epoki `NaN`, a ModelCheckpoint nie zapisuje już żadnej epoki. Sekwencja `val_loss` `NaN, 3, 2, 1, …` z `patience=2` kończy trening po 3 epokach z jednym zapisem (epoka 0). Zdarza się w zwykłym treningu: partia z `NaN` albo przepełnieniem float16 w pierwszej epoce, której krok trener poprawnie odrzuca, daje `loss = NaN` w rekordzie (sonda: straty `NaN, 0.599, 0.553`, stop). `NaN` w dalszej epoce działa poprawnie jako brak poprawy. W Keras, na którym wzoruje się D-124, `NaN` nigdy nie jest poprawą. Zadanie: F4.4a (D-132, Z-143). |
| K-610 | naprawione (F4.4a, commit po `5223d13`) | `train/callbacks/gradient_check.py:57–60` | Przegląd F4.4N-C. Przy domyślnych `epsilon=1e-5` i `tolerance=1e-7` (D-124) sprawdzenie odrzuca część poprawnych modeli w float64. Zaokrąglenia straty dają błąd bezwzględny różnicy rzędu `eps * abs(L) / epsilon` (zmierzone do 2,8e-10 przy L = 10 i 5e-11 przy L = 2,4), więc dla gradientów rzędu 1e-6 błąd względny przekracza 1e-7. `False` dostały 2 z 60 MLP z ReLU i 3 z 60 z tanh i `CrossEntropy`, po 0 z 60 przy `tolerance=1e-5`. Wszystkie gradienty tych modeli są poprawne. Zadanie: F4.4a (D-132, Z-144). |
| K-611 | naprawione (F4.5N, `42baeeb`) | `train/metrics/accuracy.py:14–15`, `utils.py:8–9`, `auroc.py:13`, `auprc.py:13`, `top_k_accuracy.py:13`, `r2_score.py:14` | F4.5. Bezwarunkowe .data na tablicy daje memoryview (NumPy) lub MemoryPointer (CuPy). Brak dtype, ndim, indeksowania lub arytmetyki. Dotyczy też Precision, Recall i F1. |
| K-612 | naprawione (F4.5N, `42baeeb`) | `train/metrics/utils.py:203` | F4.5. NumPy 2.5.5 nie ma trapz, więc Auprc zgłasza AttributeError. Sama zmiana nazwy odsłania K-613. |
| K-613 | naprawione (F4.5N, `42baeeb`) | `train/metrics/utils.py:186–203` | F4.5. Trapezy pomijają pierwszy przyrost recall i interpolują precyzję. Docstring obiecuje average precision. Dla wyników 0,9 / 0,7 / 0,5 / 0,1 i celów 1 / 0 / 1 / 0 wychodzi 7/24 zamiast 5/6. Sumować precyzję razy przyrost recall po całych grupach remisów (test Auprc-scores). |
| K-614 | naprawione (F4.5N, `42baeeb`) | `train/metrics/rmse.py:10`, `r2_score.py:17–19` | F4.5. Redukcja po wszystkich elementach przed pierwiastkiem lub obliczeniem R² miesza wyjścia. R² 0,88372 zamiast 0,065. Sklearn uniform_average liczy metrykę osobno w kolumnach i uśrednia wyniki. RMSE zasłonięte przez K-581. |
| K-615 | naprawione (F4.5N, `42baeeb`) | `train/metrics/accuracy.py:41`, `precision.py:42`, `recall.py:42`, `f1_score.py:23`, `auroc.py:35`, `auprc.py:36` | F4.5. Na GPU czwarta wartość krotki pozostaje tablicą CuPy, D-125 wymaga numpy.ndarray na CPU. |
| K-616 | naprawione (F4.5N, `42baeeb`) | `train/metrics/top_k_accuracy.py:12–20`, `auroc.py:12–22`, `auprc.py:12–22`, `utils.py:157–187` | F4.5. Przy aktywnym GPU użycie backend.xp dla tensorów CPU prowadzi do TypeError w operacjach CuPy na NumPy. |
| K-617 | naprawione (F4.5N, `42baeeb`) | `train/metrics/accuracy.py:44–50`, `utils.py:26–33,64–71,101–108,138–145` | F4.5. K-582 zasłania porównanie płaskich prawdopodobieństw bezpośrednio z etykietami. Po poprawieniu max nadal brak progu > threshold dla binarnych (N,). |
| K-618 | naprawione (F4.5N, `42baeeb`) | `train/metrics/utils.py:158–174` | F4.5. AUROC przypisuje kolejne rangi remisom zamiast ich średniej. Dla stałych wyników i etykiet 0,0,1,1 zwraca prawie 1 zamiast 0,5. |
| K-619 | naprawione (F4.6N, `63b43bb`) | `train/metrics/basemetric.py:107–113` | Przegląd F4.5N-C. Regresja sumuje w typie wejścia, więc dla `float16` w obu argumentach suma kwadratów przekracza 65504. Cele N(0, 300²) i błąd N(0, 50²), N = 1000: MSE `inf` i R² `nan`, wzór na tych samych danych w float64 daje 2613,6 i 0,9695. Typ mieszany (`float16` z `float32`) liczy się w `float32` i jest poprawny. Naprawa: sumować co najmniej w `float32` (`xp.result_type(dtype, xp.float32)`), test `float16` wobec wzoru w float64. Zadanie: F4.6 (Z-146). |
| K-620 | naprawione (F4.6N, `63b43bb`) | `train/metrics/utils.py:18–30`, `utils.py:155–165` | Przegląd F4.5N-C. Cele pojedynczej etykiety spoza zakresu klas giną bez błędu. Wyniki `eye(3)` z celami 0, 1, 5 dają Accuracy micro 1,0, a `accuracy_score` na argmax daje 2/3, bo próbka z etykietą 5 nie wchodzi do żadnego mianownika. Ta sama przyczyna przy etykietach w `Tensor` bez `dtype`: `Tensor` zamienia liczby całkowite na `float32`, wynik (N,) float trafia do gałęzi binarnej z progiem (D-125), a cele 2 giną. `Accuracy()(Tensor([0, 2, 1, 2]), Tensor([0, 2, 2, 1]))` daje 1,0 zamiast 0,5. Naprawa: `ValueError` dla celów spoza `[0, C)`, z podpowiedzią `dtype=int` dla etykiet. Z lektury i sondy: AUROC przy wyniku `NaN` daje 1,0 bez błędu, a sklearn zgłasza `ValueError`. Zadanie: F4.6 (Z-146). |
| K-621 | naprawione (F4.6N, `63b43bb`) | `train/metrics/iou.py:45`, `dice_coefficient.py:48` | F4.6. Dla logitów C wyznaczane z największej zaobserwowanej etykiety pomija końcowe puste klasy. Przy C=4 i etykietach 0–2 wektor ma 3 elementy, IoU macro 0,5 wobec 0,375 w sklearn. Użyć szerokości logitów. F4.6N. |
| K-622 | naprawione (F4.6N, `63b43bb`) | `train/metrics/iou.py:29–30`, `dice_coefficient.py:33–34`, `utils.py:351–354` | F4.6. IoU, Dice i BoxIoU rozpakowują też tablice przez .data. NumPy daje memoryview, CuPy MemoryPointer, a dalsze operacje wymagają tablicy. W mAP po K-023 do pomocnika trafiają właśnie tablice. Rozpakowywać tylko Tensor i dobierać backend z danych (D-125). F4.6N. |
| K-623 | naprawione (F4.6N, `63b43bb`) | `train/metrics/iou.py:66,110`, `dice_coefficient.py:77,129` | F4.6. Wektor klas zostaje na GPU jako CuPy. D-125 wymaga numpy.ndarray na CPU. Dla wejść tablicowych błąd zasłania K-622. F4.6N. |
| K-624 | naprawione (F4.6N, `63b43bb`) | `train/metrics/basemetric.py:35–54,70–73`, `iou.py:7`, `dice_coefficient.py:7` | F4.6. Maski korzystają z domyślnej średniej wyników partii. Przy jednym trafieniu w pierwszej i trzech pominięciach w drugiej obie metryki dają 0,5. Na całości IoU = 1/4, Dice = 2/5. Sumować liczniki klas przed redukcją (D-125). F4.6N. |
| K-625 | naprawione (F4.6a, commit po `c943b46`) | `train/metrics/utils.py:455–460,477–481,497–500` | F4.6N. _mean_average_precision rozpakowuje .data przed _box_iou także z tablic. Przy pudełkach NumPy lub CuPy i pozostałych wejściach Tensor występuje TypeError podczas indeksowania memoryview lub MemoryPointer. Gdy wszystkie dane są tablicami, NumPy daje mAP 0 zamiast 1, CuPy zgłasza AttributeError przy sumowaniu bool. Dobierać backend z danych i rozpakowywać tylko Tensor. Zadanie: F4.6a (Z-148, Z-149). |
| K-626 | naprawione (F4.6a, commit po `c943b46`) | `train/metrics/utils.py:557`, `train/metrics/mean_average_precision.py:98–101` | F4.6N. Dla Tensor na GPU compute i value mAP zwracają wektor AP jako cupy.ndarray, także pusty stan value tworzy wektor na aktywnym backendzie. D-125 wymaga numpy.ndarray na CPU. Zadanie: F4.6a (Z-148, Z-149). |
| K-627 | naprawione (F4.6a, commit po `c943b46`) | `train/metrics/utils.py:423`, `:518`, `:523` | Przegląd F4.6N-C. `_box_iou` dzieli przez `union + eps`, a mAP wywołuje go z domyślnym eps 1e-12, nie z eps metryki. IoU dokładnie równe progowi (np. 8/16 przy 0,5, częste przy całkowitych współrzędnych) w float64 spada tuż pod próg i daje FP, a w float32 na GPU eps znika i daje TP. Jedno pudełko z IoU 0,5 daje mAP@0,5 równe 0 na CPU i 1 na GPU. W sondzie 46 z 300 losowych zestawów na CPU różni się od definicji VOC. Naprawa: przy dopasowaniu porównywać `inter >= iou_threshold * union` albo liczyć IoU jako `inter / union` z zerem dla pustej sumy. Zadanie: F4.6a (Z-148, Z-149). |
| K-628 | naprawione (F4.6a, commit po `c943b46`) | `train/metrics/corpus_bleu.py:55` | Przegląd F4.6N-C. Przy remisie odległości długości wybierana jest pierwsza referencja z listy, więc wynik zależy od kolejności referencji. Kandydat z 4 tokenami i referencje długości 5 i 3 dają 0,7788 albo 1,0. nltk (`closest_ref_length`) i sacreBLEU wybierają przy remisie krótszą referencję. Naprawa: klucz `(abs(len(r) - pred_len), len(r))`, test z obiema kolejnościami. Zadanie: F4.6a (Z-148, Z-149). |
| K-629 | naprawione (F4.7a, commit po `d333983`) | `train/metrics/basemetric.py:35–54,61–76` | Metryki z samym compute dziedziczą średnią partii. CPU CorpusBLEU(max_n=1) dla 1 pełnego trafienia i 3 zdań z połową trafień daje 0,75 zamiast 0,625. Na partiach 2+3 Perplexity daje 5,19453 zamiast 4,72759, FID 2 zamiast 2,64. W obu sondach wejścia to dwa wiersze [0,0] i trzy [0,2], cele zerowe. Dotyczy też wyników w Trainer. Z-151, F4.7a. |
| K-630 | naprawione (F4.7a, commit po `d333983`) | `train/metrics/inception_score.py:12`, `basemetric.py:27,37` | InceptionScore.compute przyjmuje tylko preds, odziedziczone update wymaga też targets i przekazuje oba argumenty. update(Tensor o kształcie (2,2), None) zgłasza TypeError. Z-151, F4.7a. |
| K-631 | naprawione (F4.7b, commit po `3a560bf`) | `train/metrics/utils.py:332,340` | F4.7a, sonda SSIM dla (3,1,6,6), kernel_size=3. _gaussian_kernel i _gaussian_filter używają backend.xp. CuPy przy aktywnym CPU i NumPy przy aktywnym GPU dają TypeError. Przy zgodnym urządzeniu oba wyniki 0,6404315356813268. Zakres utils.py w F4.7a obejmował tylko FID. Z-152, F4.7b. |
| K-632 | naprawione (`5addb64`) | `train/freezemanager/freezemanager.py:37–45` | F4.8. _get_target przechodzi przez getattr. Dla Sequential nazwy 0 i 0.W z named_modules i named_parameters dają AttributeError. Nieznana nazwa również daje AttributeError zamiast KeyError z listą celów. F4.8N, Z-153. |
| K-633 | naprawione (F4.7c, commit po `a527e9b`) | `train/metrics/utils.py:368,377`, `train/metrics/inception_score_split.py:40–46` | F4.7b, GTX 1060, `d8aca3d + uncommitted changes`. InceptionScoreSplit(2) dla Tensor([[0,1],[1,0]] * 2) na CPU przy aktywnym GPU zgłasza TypeError w compute i po update w value. _inception_score_split i konkatenacja wybierają backend.xp. Odwrotny kierunek daje średnią 1,11733234 i odchylenie 0. Z-154, F4.7c. |
| K-634 | naprawione (F4.8a, commit po `5665738`) | `train/freezemanager/freezemanager.py:49–51,68–74`, `train/trainer.py:357–364` | Przegląd F4.8N-C. Trainer nie inicjalizuje leniwych warstw przed `on_epoch_start`, a FreezeManager buduje mapę celów z parametrów, które już istnieją. W modelu bez `initialize` (np. `Dense(3)`, jak w `examples/`) `add("body", freeze_until=2)` w epoce 0 nie zamraża niczego. Parametry powstają w pierwszym forwardzie z `frozen=False`, więc `body.W` zmienia się w epoce 0 (CPU, SGD). `add("body.W", freeze_until=2)` daje w epoce 0 `KeyError` (cele `''`, `body`, `head`). Tak samo `Module.freeze()` przed pierwszym forwardem nic nie robi. Z-155, F4.8a (D-134). |
| K-635 | naprawione (F4.8a, commit po `5665738`) | `train/gradient_processor/gradient_processor.py:229`, `amp/loss_scaler.py:79–84`, `nn/optim/lr_finder/lr_finder.py:69–72` | Przegląd F4.8N-C. Według D-126 zamrożony parametr ma gradient. GradientProcessor bierze go do wykrywania NaN/Inf, `clip_norm` i statystyk norm, a torch przy `requires_grad=False` go nie widzi. CPU, Trainer, SGD z LR 0,5, `clip_norm=0.05`, `body` zamrożone przez FreezeManager: `head.W` różni się od pętli torch z `clip_grad_norm_` o 1,1e-2. Przy `requires_grad=False` różnica wynosi 4,7e-12. Z lektury: NaN/Inf w gradiencie zamrożonej warstwy odrzuca krok (`nan_inf_policy="skip"` i sprawdzenie AMP w `_iter_grads`), a `LRFinder._check_grad` liczy normę także z gradientów zamrożonych. Stan sprzed F4.8 (dotyczy też `Module.freeze()`, D-081). Z-155, F4.8a (D-134). |
| K-636 | naprawione (F4.8a, commit po `5665738`) | `train/freezemanager/freezemanager.py:25–43,76–83` | Przegląd F4.8N-C. W jednym `add` łańcuch `elif` daje `unfreeze_at` pierwszeństwo przed późniejszym `freeze_from`. `add("l", unfreeze_at=2, freeze_from=4)` nie zamraża od epoki 4, choć D-126 mówi „`freeze_from=k` zamraża od k”. `freeze_until=4, unfreeze_at=2` zamraża epoki 2–3 wbrew `unfreeze_at`. Dwa osobne `add` działają zgodnie z kolejnością rejestracji. `add` nie sprawdza argumentów: polityka bez epok niczego nie robi, a epoki ujemne i ułamkowe przechodzą. Z-155, F4.8a (D-134). |
| K-637 | naprawione (F4.9a, commit po `568712a`) | `nn/layers/base_layer.py:241`, `nn/layers/checkpoint_block.py:45`, `core/tensor/utils.py:417` | F4.9N, sonda CPU. Kara aktywacji warstwy wewnątrz `CheckpointBlock` nie trafia do straty: pierwszy przebieg `checkpoint` działa bez gradientu (`_grad_mode(False, by_checkpoint=True)`), więc kara nie powstaje. Rekalkulacja w `backward` ma gradient i tryb treningu, więc zostawia karę oczekującą z grafem do początku następnej partii (`Trainer` ją odrzuca, D-135). F4.9N-C potwierdza na CPU i GTX 1060 (`417cd3f + uncommitted changes`). Dodatkowo Noise na GPU rzuca RuntimeError z `core/tensor/utils.py:199`, bo w zapisie RNG brakuje losowania `cupy.random.normal`. Z-157. |
| K-638 | naprawione (F4.9a, commit po `568712a`) | `nn/optim/lr_finder/lr_finder.py:113–125` | F4.9N, sonda CPU. Pętla `LRFinder._sweep` nie wywołuje `pop_activity_penalties()`. Kara aktywacji nie wchodzi do straty przeszukiwania LR, a kary z grafami zbierają się na kopii modelu przez cały przegląd (10 kroków → 10 kar oczekujących), aż kopia zniknie. F4.9N-C potwierdza pominięcie gradientu i 10 zaległych kar. Z-157. |
| K-639 | naprawione (F4.9b, commit po `a390364`) | `nn/container.py:22–28,45–46` | F4.9N-C, CPU. ModuleList dziedziczy activity_regularizer, ale własne `__call__` omija BaseLayer, a `_named_state_items` pomija konfigurację kary. Dla wyjścia [[2,2]] i Activity(0.5, 'l2') brak kary zamiast 2 i brak klucza w stanie. Dotyczy samego kontenera, dzieci liczą kary. Z-158. |
| K-640 | naprawione (F4.9c, commit po `8119c3b`) | `nn/regularizers/noise.py:67`, `nn/container.py:75–76`, `nn/layers/spectralnorm.py:54` | F4.9N-C, CPU. Drugi forward Noise na wrapperze ponownie uruchamia `__call__` potomka i dopisuje jego karę. SharedBlock(Dense), W=diag(2,1), x=[[1,2]], σ=0, Activity(0.5, 'l2') na dziecku daje kary [0,2,2]. Gradient W to [[2,4],[2,4]] zamiast [[1,2],[1,2]]. Także w SpectralNorm. Efekty uboczne drugiego przebiegu są opisane, dublowanie kary zmienia cel treningu. Z-159. |
| K-641 | naprawione (F4.9c, commit po `8119c3b`) | `nn/layers/base_layer.py:233–241`, `nn/regularizers/noise.py:67` | F4.9N-C, CPU. Noise consistency powtarza tylko pierwszy argument, co opisano w docstringu, ale bez kontroli pozostałych. RNN(1, bias=False), obie wagi 1, x=0, initial_state=1, λ=1, σ=0 daje tanh²(1)=0,58002566 zamiast 0, bo drugi przebieg zaczyna od stanu 0. Z-159. |
| K-642 | naprawione (F4.9b, commit po `a390364`) | `nn/regularizers/fisher_logit_trace.py:35–36` | F4.9N-C, GTX 1060 (`417cd3f + uncommitted changes`). Jedynka powstaje na aktywnym urządzeniu. Prawdopodobieństwa CPU przy aktywnym GPU i odwrotnie powodują RuntimeError o dwóch urządzeniach. Dla `p=[[0.5, 0.5]]` i λ=1 wyrażenie z `1-p` daje 0,5 na urządzeniu p w obu kierunkach. Z-158. |
| K-643 | naprawione (F4.9b, commit po `a390364`) | `train/trainer.py:443–444`, `nn/regularizers/base_regularizer.py:144–163` | F4.9N-C, CPU. Stare przypisanie layer.regularizer = Activity() bez globalnego regularyzatora nadal przechodzi bez TypeError zapisanego w D-127. Przy zerowej stracie głównej gradient W jest zerowy. Sprawdzenie działa dopiero po wejściu w globalną karę wag. Z-158. |
| K-644 | otwarte, do F8 (Z-161) | `nn/regularizers/contractive.py:24` | F4.9c, CPU. Od D-136 pkt 7 `BaseLayer.__call__` przekazuje do `activity_loss` pozostałe argumenty wywołania. Zamrożony `Contractive` (D-008) ma podpis `activity_loss(output, inputs, layer)`, więc na warstwie wywołanej z dodatkowymi argumentami (np. `RNN(2)(x, initial_state=h0)`) zgłasza `TypeError: ... unexpected keyword argument 'initial_state'` zamiast `NotImplementedError` o pochodnych drugiego rzędu. Trening przerywa się w obu przypadkach, różni się tylko komunikat. Bez argumentów działa jak dotąd. Z-161 (przyjęta, wariant (b)): naprawa przy odmrożeniu `Contractive` w F8 (D-008). |
| K-645 | naprawione (F4.10a, commit po `865e4df`) | `amp/amp.py:41`, `nn/layers/embedding.py:65–66`, `core/tensor/ops.py:2131`, `core/tensor/utils.py:524–527,972` | F4.10, RTX 4090 i GTX 1060. Pod AMP `slice` jest w `FP16_SAFE`, więc `Embedding` indeksuje tablicę float16 (`W.to_compute()[x]`), a backward `slice` sumuje gradienty powtarzających się ID przez `xp.add.at` na buforze float16. Tak samo `col2im` (`_scatter_add_flat`) pod AMP sumuje okna w float16. Operacje atomowe float16 na tych samych adresach się kolejkują: backward `Embedding` 65×128 dla 64×128 ID o częstościach tekstu trwa 11,15 ms wobec 0,052 ms w float32 (RTX 4090) i 22,6 wobec 0,84 ms (GTX 1060, sm_61 bez natywnego atomicAdd float16). Daje to ok. 80% spowolnienia kroku M3 z AMP (30,27 → 47,01 ms, 13,6 ms kernela `cupy_scatter_add` na krok), a w M2 +1,17 ms (`col2im`). Prawdopodobnie traci też dokładność: ok. 1200 składników na wiersz (spacja, 15% pozycji) sumowanych w float16. Tego nie zmierzono. Naprawa: sumować w typie mastera (bufor float32, potem rzutowanie) albo liczyć indeksowanie tablicą indeksów poza float16. Z-162 pkt 1, D-137 pkt 1. |
| K-646 | naprawione (F4.10c, `c61939b`) | `train/gradient_processor/gradient_processor.py:130,155,230,275`, `amp/loss_scaler.py:105–109` | F4.10, RTX 4090 (`nsys`, ślad API CUDA i NVTX). Każdy krok `Trainer` robi po dwie synchronizacje hosta na parametr, także bez żadnej opcji `GradientProcessor`: `_detect_invalid` (`bool` z `isfinite(g).all()`) i `_update_grad_norm_stats` (`float` normy, potrzebny tylko do wydruku co 50 kroków). Pod AMP `check_if_safe` sprawdza te same gradienty jeszcze raz, po jednej synchronizacji na parametr. M3 (50 parametrów): 101 kopii GPU→host na krok bez AMP i 151 z AMP, M2 (20 parametrów): 41 i 61. Każda zatrzymuje kolejkę kerneli, a GPU czeka potem na hosta. Naprawa: jedna kontrola skończoności wszystkich gradientów na urządzeniu (np. suma flag), wspólna dla skalera i `GradientProcessor`, i normy liczone tylko wtedy, gdy są potrzebne. Z-162 pkt 2, D-137 pkt 2. |
| K-647 | otwarte → F5.2 (Z-167) | `train/gradient_processor/gradient_processor.py:233,200` | Przegląd F4.10c-C, GTX 1060, tak samo na `aa1504f`. Model z parametrami na CPU i GPU przechodzi przez `process` tylko bez akumulacji i bez szumu. Z `accumulation_steps=2` `xp.asarray(p.grad / count)` z modułem bieżącego backendu (NumPy) dostaje tablicę CuPy i rzuca `TypeError: Implicit conversion to a NumPy array is not allowed`. Z `grad_noise_std` szum NumPy jest dodawany do gradientu CuPy: `TypeError: Unsupported type`. Model na jednym urządzeniu, zgodnym z backendem, działa. Przyczyna: `backend.xp` zamiast modułu gradientu (D1–D3). |
| K-648 | otwarte | `train/models/nlp/gpt2.py:79`, `train/models/nlp/llama.py:71–74` | F4.10c2, przegląd zmian w miejscu. Próbkowanie top-p w `generate` przypisuje do tensora (`sorted_probs[mask] = 0`, `filtered[~mask] = -xp.inf`), a `Tensor` nie ma `__setitem__`, więc zgłasza `TypeError`. Poprawka: `ops.where`, zgodnie z zasadą z §5, że wyników nie zmienia się w miejscu. `Tensor.__setitem__` nie dodawać. Zadanie: F7, razem z K-417 i K-470. |
| K-649 | naprawione (F4.10e, `fe0b155`) | `core/tensor/ops.py:60,63` (`slice`), `:1030` (`where`), `:641` (`clip`), `:2565` (`repeat`) | Przegląd F4.10c2-C, tak samo na `70bd16d`. Backward tych operacji czyta tablicę indeksu, maski, granic albo powtórzeń użytkownika bez kopii. Zmiana tej tablicy między forwardem a `backward` daje zły gradient bez ostrzeżenia: `x=[1,2,3]`, `i=np.array([0,1])`, `y=x[i]`, `i[:]=2`, `y.sum().backward()` daje `[0,0,2]` zamiast `[1,1,0]`. Dla `slice` i `where` sprawdzone też z tensorem jako indeksem i na GPU. `gather`, `scatter`, `nll_loss` i `cross_entropy` kopiowały wtedy indeks podany jako tablica, ale nie jako tensor. Na zmianę tensora są odporne dopiero od F4.10g (K-651). Dotyczy kodu, który używa ponownie bufora maski albo indeksów. W `lunarlearn/` takiego miejsca nie znaleziono. PyTorch dla indeksu będącego tensorem zgłasza w takiej sytuacji błąd (licznik wersji). |
| K-650 | naprawione (F4.10g, `ccc2ef8`), poza `max`, `min` i `norm(±inf)` → K-655 | `core/tensor/ops.py:1809` (`transpose`), `:1877` (`pad`), `:2198` (`flip`), `:2231` (`roll`), `:2604` (`tile`) | F4.10e, sprawdzone na CPU. Ten sam mechanizm co K-649: backward czyta listę osi, szerokości, przesunięć albo powtórzeń użytkownika bez kopii. Zmiana tej listy między forwardem a `backward` daje zły gradient bez ostrzeżenia. Argumenty podane jako krotki albo liczby są bezpieczne. Starsze niż F4.10e. **F4.10g (sprawdzone wszystkie operacje, CPU i GTX 1060):** ten sam błąd mają `im2col`, `col2im` i `col2im_transpose_gather` (jądro, krok, dylatacja, padding i kształt wejścia jako listy), a na GPU także `softmax`, `log_softmax`, `normalize`, `l2_normalize` i `renorm` (CuPy przyjmuje tam listę osi, NumPy ją odrzuca). `split`, `expand`, `reshape`, `squeeze`, `expand_dims`, `unsqueeze`, `repeat` i `im2col_transpose_flat` nie czytają listy w backwardzie. |
| K-651 | naprawione (F4.10g, `b12736e`) | `core/tensor/ops.py:45–48` (`_index_tensor`), odczyt w backwardzie: `:3101,3107` (`gather`), `:3185` (`scatter`, gradient `src`), `:3548` (`nll_loss`, a przez nią `cross_entropy` i warstwa `CrossEntropy`) | Przegląd F4.10e-C, CPU i GTX 1060, starsze niż F4.10e. Ten sam mechanizm co K-649, ale dla indeksu albo etykiet podanych jako **tensor**: `_index_tensor` kopiuje tablicę, a tensor zwraca bez kopii. Zmiana `target.data[...]` między forwardem a `backward` daje zły gradient bez ostrzeżenia. Tablice są bezpieczne (`test_index_array_is_copied`). Dotyczy kodu, który wypełnia ponownie bufor etykiet przed `backward`. PyTorch zgłasza wtedy błąd. |
| K-652 | naprawione (F4.10g, `edbc68c`) | `nn/optim/optimizers/radam.py` (`rho_t`), tak samo `radamw.py`, `ranger.py`, `ranger21.py` | F4.10g, CPU i GTX 1060. `rho_t = rho_inf − 2t·beta2^t/(1−beta2^t)` jest liczone na tablicach 0-d float32 i przy `beta2=0.999` odejmuje dwie liczby bliskie 2000, a wynik w kroku 6 to ok. 6. Błąd kroku względem torch w float64 to 1,8e-3 w kroku 6 i 9,3e-4 w kroku 7 (do kroku 5 ok. 5e-7). W float64 wynik jest poprawny. Test: `test_rectified_step_is_accurate_in_float32`. |
| K-653 | otwarte → F5.1 (Z-181) | `core/tensor/ops.py:3606` (`_nll_loss_impl`) | F4.10g, CPU i GTX 1060, starsze niż F4.10g. Hook aktywacji na tensorze `target` nie działa w `nll_loss`, bo `_apply_activation_hooks(out, log_probs)` pomija etykiety. `gather`, `scatter` i pozostałe straty wołają hooki obu tensorów. Wynik i gradient są poprawne. Test: `test_index_tensor_hook_runs_once`, przypadek `nll_loss` (xfail). |
| K-654 | otwarte → F5.1 (Z-181) | `core/tensor/ops.py`: `sum` (`:1361`), `mean` (`:1438`), `max`, `min`, `var`, `std`, `roll` (`:2279`) | F4.10g, tylko GPU (GTX 1060), starsze niż F4.10g. CuPy przyjmuje w forwardzie listę osi (`axis=[0, 1]`), a `backward` tych redukcji zgłasza `TypeError`. NumPy odrzuca listę od razu. Tak samo `roll` z przesunięciami w tablicy CuPy (`shift=cp.array([1, 2])`). Błąd jest jawny, poza `max` i `min` z `keepdims=True` (K-655). Krotki działają. Testu jeszcze nie ma. |
| K-655 | otwarte → F5.1 (Z-182) | `core/tensor/ops.py:1469` (`_extreme_reduction`: `max`, `min`), `:614` (`_vector_norm_grad`: `norm` z `ord=±inf`) | Przegląd F4.10g-C, tylko GPU (GTX 1060), starsze niż F4.10g (tak samo na `ca4deaa`). Pozostałość K-650. Z `keepdims=True` lista osi (`axis=[0]`) albo tablica NumPy działa w forwardzie i w backwardzie, a `_count_ties(ties, axis, …)` czyta ją w backwardzie bez kopii. Zmiana listy przed `backward` liczy remisy wzdłuż innej osi i daje zły gradient bez ostrzeżenia, np. `v=[0]; y=ops.max(x, axis=v, keepdims=True); v[0]=1; y.sum().backward()`, gdy `x` ma remisy. Krotki i liczby są bezpieczne, NumPy na CPU odrzuca listę. Testu nie ma, bo padałby na obecnym kodzie. |
| K-656 | otwarte → F5.2 (D-140) | `train/trainer.py:312–333` (`_initialize_lazy_layers`) | F4.11, CPU, od `39c6053` (F4.8a). Podgląd partii tworzy wagi leniwych warstw, a potem przywraca stan RNG sprzed ich utworzenia, więc następne losowania powtarzają te same liczby. Wagi pierwszej głowicy DeepSupervision są przeskalowaną kopią wag pierwszej warstwy (korelacja 1,0, wcześniej 0,52). Gradienty są poprawne. Skutek uboczny: wolny `tests/nn/deepsupervision/test_deepsupervision.py::test_overfit_batch` pada (0,258 przy progu 0,15). Szybkie testy tego nie wykrywają. |
| K-657 | otwarte → F5.2 | `train/trainer.py:70–71` | F4.11. `Trainer` rejestruje `optimizer.scheduler` tylko w konstruktorze. Scheduler przypisany później jest ignorowany bez ostrzeżenia, a LR się nie zmienia. |
| K-658 | otwarte → F5.3–F5.9 (D-139) | `ml/base.py:33–53`, etykiety w `predict` klasyfikatorów i klastrów, `ml/preprocessing/features.py:176` | F4.11, scikit-learn 1.10.0. `ClassifierMixin.score` przekazuje etykiety float jako wyniki do `Accuracy`: ValueError dla 3 klas i dla etykiet −1/1, a w pozostałych przypadkach krotka (micro, macro, weighted, per_class) zamiast liczby. `ClusterMixin.fit_predict(X, y)` woła `fit(X, y)` i daje TypeError. Predykcje, numery klastrów i kody `LabelEncoder` są typu float. |
| K-659 | otwarte → F5.3–F5.9 (D-139) | cały `ml/`, m.in. `ml/naive_bayes/bernoulli_nb.py:59`, `ml/neighbors/base_kneightbors.py:23`, `ml/tree/decision_tree_regressor.py:207` | F4.11, scikit-learn 1.10.0. Brak wspólnej kontroli wejścia. Tablice NumPy i listy padają w `preprocessing` i `BernoulliNB`. y (n, 2) jest po cichu spłaszczane w `DecisionTreeRegressor` i `KNNRegressor`, co daje złe predykcje. Różna liczba próbek X i y przechodzi w `KNNRegressor`, a gdzie indziej daje niejasny błąd. Tak samo niejasne są: zła liczba cech, `predict` przed `fit` w `linear` i dane na CPU przy aktywnym GPU (błąd CuPy). |
| K-660 | otwarte → F5.3 | `ml/preprocessing/scaling.py:54`, `imputer.py:7`, `features.py:176,249–256` | F4.11, scikit-learn 1.10.0. Skala stałej kolumny w `StandardScaler` to 1e-6 zamiast 1, więc nowa wartość większa o 1 daje 1e6. `Imputer` nie ma `fit_transform`. `OneHotEncoder` porównuje nieznane kategorie po `searchsorted` bez granicy: na CPU 99 daje IndexError, a wartość między znanymi jest po cichu kodowana (3 → 5). `LabelEncoder` nie sprawdza nieznanych etykiet. |
| K-661 | otwarte → F5.4 | `ml/linear/ridge_regression.py:38`, `lasso_regression.py:59`, `elsaticnet_regression.py:62` | F4.11. Przypisanie do elementu `Tensor` (`I[0, 0] = 0`, `w[j] = w_j`), którego `Tensor` nie obsługuje (wzorzec K-648). Ridge pada z domyślnym biasem, a Lasso i ElasticNet zawsze (TypeError). |
| K-662 | otwarte → F5.4 (D-139), zasłonięte przez K-661 | `ml/linear/lasso_regression.py:31,52`, tak samo `elsaticnet_regression.py` | F4.11, scikit-learn 1.10.0. Bias to średnia y bez centrowania X, więc dla nieśrodkowanych cech wynik jest zły. Cel nie ma czynnika 1/(2n), więc `alpha` ma inną skalę niż w scikit-learn. Próbna poprawka na kopii: zgodność do 5e-10. |
| K-663 | otwarte → F5.4 (D-139) | `ml/linear/logistic_regression.py:37,47` | F4.11, scikit-learn 1.10.0. Liczba klas to max(y) + 1, brak `classes_`: etykiety {2, 5} dają 6 kolumn, −1/1 ValueError, a y typu float IndexError. Kara (1/C)·‖W‖² jest 2n razy silniejsza niż w scikit-learn (iris 0,847 wobec 0,973). Brak `tol`. |
| K-664 | otwarte → F5.5 (D-139) | `ml/tree/decision_tree_classifier.py` (`best_impurity >= parent_impurity`), `decision_tree_regressor.py:157` | F4.11, scikit-learn 1.10.0. Podział o zerowym zysku jest odrzucany, choć węzeł nie jest czysty. XOR daje accuracy 0,5 zamiast 1,0. scikit-learn taki podział przyjmuje. |
| K-665 | otwarte → F5.5 | `ml/tree/decision_tree_regressor.py:39,65,103–104` | F4.11. Wariancja jako E[y²] − E[y]² traci cyfry w float32. Dla y przesuniętego o 1e4 błąd predykcji to 2,2. Centrować y w węźle. |
| K-666 | otwarte → F5.6 (`max_features` drzew w F5.5, D-139) | `ml/ensemble/random_forest_classifier.py:88,139`, `random_forest_regressor.py:37` | F4.11, scikit-learn 1.10.0. Klasa, której brakuje w próbie bootstrap, daje błąd kształtu w `predict_proba`, a `classes_` pochodzi z pierwszego drzewa. Cechy są losowane raz na drzewo zamiast na podział. Regresor ma domyślnie `max_features="sqrt"` zamiast 1.0 (R² 0,30 wobec 0,36). |
| K-667 | otwarte → F5.6 (D-139) | `ml/ensemble/gradient_boosting_classifier.py:105` | F4.11, scikit-learn 1.10.0. Liść to średnia residuów zamiast kroku Newtona Σr/Σp(1 − p). Po 10 rundach accuracy 0,61 wobec 0,91. Próbna poprawka: zgodność prawdopodobieństw 4e-16. |
| K-668 | otwarte → F5.6 (`sample_weight` drzew w F5.5, D-139) | `ml/ensemble/adaboost_classifier.py:136` | F4.11, scikit-learn 1.10.0. Stop przy błędzie ≥ 0,5 zamiast 1 − 1/K i dopiero po dodaniu złego drzewa. Przy 5 klasach jedna runda, accuracy 0,29 wobec 0,53. Losowanie prób zamiast wag, bo drzewa nie mają `sample_weight`. |
| K-669 | otwarte → F5.6 (D-139) | `ml/ensemble/adaboost_regressor.py:121,158` | F4.11, wobec AdaBoost.R2 (Drucker 1997). Predykcja to średnia ważona zamiast ważonej mediany, a `learning_rate` nie wchodzi do aktualizacji wag próbek. |
| K-670 | otwarte → F5.7 (D-139) | `ml/naive_bayes/gaussian_nb.py:93`, `multinomial_nb.py:61` | F4.11, scikit-learn 1.10.0. `eps` w GaussianNB jest bezwzględne zamiast mnożone przez największą wariancję (wine: różnica prawdopodobieństw 4,8e-3). Float32 z cechami przesuniętymi o 1000 daje NaN. `MultinomialNB(alpha=0)` daje NaN. |
| K-671 | otwarte → F5.7 (KNN), F5.8 (KMeans) | `ml/neighbors/base_kneightbors.py:61–66`, `ml/cluster/kmeans.py:97–99`, `mini_batch_kmeans.py:73–74` | F4.11, CPU, float32. ‖x‖² + ‖c‖² − 2x·c traci cyfry dla danych daleko od zera. Iris + 1000: `inertia_` KMeans 57,0, a prawdziwa 81,85 (optimum 78,85). Iris + 10 000: `inertia_` −6912, prawdziwa 712,6. KNN przy przesunięciu 1e4 wybiera złych sąsiadów. |
| K-672 | otwarte → F5.8 (D-139) | `ml/decomp/lda.py:100,153` | F4.11, scikit-learn 1.10.0. Kowariancja dzielona przez n − K, a scikit-learn dzieli przez n (skala rzutu na iris sqrt(147/150)). Gdy cech jest mniej niż K − 1, `n_components_` = 2, a rzut ma jedną kolumnę. |
| K-673 | otwarte → F5.8 (D-139) | `ml/decomp/pca.py:55`, `incremental_pca.py` | F4.11, scikit-learn 1.10.0. Znak składowych zależy od implementacji SVD, więc CPU i GPU mogą dać przeciwne osie. scikit-learn ustala go przez `svd_flip`. |
| K-674 | otwarte → F5.9 (D-139) | `ml/recommender/matrix_factorization.py:124`, `biased_mf.py:144` | F4.11. Jeden krok z sumą gradientów wszystkich ocen na epokę, choć docstring mówi o SGD. `shuffle` nie ma wpływu. Przy 5000 ocen i domyślnym LR trening się rozbiega (inf, NaN). SGD z partiami 1–512 w NumPy zbiega przy LR 0,01. |

Dodatkowo ruff zgłasza 13× F841 (nieużywane zmienne, stan F3.27) — część może ukrywać błędy (np. policzona wartość, której potem nie użyto). Przejrzeć przy testach danego modułu.

---

## 7. Backlog nowych funkcji (z `TODO.txt`)

Realizowane w F8 (chyba że punkt kontrolny przesunie je wcześniej):
`ops.expand_dims` (K-013, wcześniej — F1) · zapis/odczyt modelu (F4) ·
FreezeManager w trainerze (F4) · `requires_grad=False` vs pomijanie
w optymalizatorze dla zamrożonych parametrów (F4) · optymalizacja `zero_grad()` · compute hooks · GradientChecker
(K-018) · DropConnect · Inception Score · Crop2D · CNN-LSTM 1/2/3D ·
Bidirectional RNN · zmiana `epsilon` → `eps` (zmiana API!) · łańcuchy Markowa i HMM (forward-backward, Viterbi,
Baum-Welch) · remapowanie etykiet w ML · własne kernele CUDA (D-026) · pochodne 2. rzędu (K-014) ·
kwantyzacja (odmrożenie).

---

## 8. Propozycje zmian planu (`Z-xxx`)

Zamknięte wpisy: F0–F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`, F3 w `docs/archive/F3.md`.
Ostatni numer: Z-187.

Agent dopisuje tu każdą sugestię zmiany planu z raportu (AGENTS.md §7), zamiast zostawiać ją tylko
w rozmowie, która zniknie po zamknięciu czatu. **Agent nie zmienia sam `docs/PLAN.md`** (poza zadaniem R
lub gdy prompt wprost każe). Otwarte propozycje rozpatruje punkt kontrolny R albo właściciel wcześniej —
propozycje oznaczone **pilne** (dotyczą następnego zadania) właściciel rozstrzyga przed kolejnym zadaniem.

Statusy: `otwarta` · `pilna` · `przyjęta → <co zmieniono w PLAN.md / AGENTS.md>` · `odrzucona — <powód>`.

| ID | Data | Zgłosił (zadanie, agent) | Propozycja i uzasadnienie | Status |
|---|---|---|---|---|
| Z-066 | 2026-12-14 | F3.1N, Claude Code | K-421: w `GAN.step` liczyć próbki dla dyskryminatora w `no_grad()` zamiast `detach()` (mała zmiana, przy testach GAN w F7). Usunięcie samego cyklu wymagałoby, żeby reguły w `ops.py` dostawały gradient jako argument zamiast czytać `out.grad`. To zmiana mechaniczna w całym `ops.py`, do decyzji w F3.14. | przyjęta → `GAN.step` w szkicu F7, cykl usunięty w F3.14b (D-091) |
| Z-069 | 2026-12-14 | F3.1N-C, Codex | W F5 przy `ml/linear` uwzględnić K-426. Sprawdzić dwie iteracje regresji logistycznej dla wektora wymagającego gradientu i macierzy obliczonej z innego tensora, także na GPU. | przyjęta → szkic F5 w PLAN.md |
| Z-077 | 2026-12-15 | F3.6, Codex | W F6 objąć K-442 testami lokalnymi CIFAR-10 dla uszkodzonego cache i niepoprawnej sumy pobranego pliku przed rozpakowaniem. | przyjęta → K-442 w szkicu F6 (PLAN.md), razem z tym samym wzorcem w `load_cifar100` |
| Z-081 | 2026-12-15 | F3.8N-C, Claude Code | Dopisać K-447 do szkicu F4, do punktu „niezgodne kształty w `load_state_dict` → czytelny błąd”. Kontrola powinna objąć `Parameter.load_state_dict` i `Tensor.load_state_dict` (dane i gradient) oraz stan odłożony do pierwszego forwardu. Test: stara waga LayerNorm (1, 3, 4) przy nowej (4,) i stan (4,) przy wadze (3, 4) dają `ValueError` z nazwą parametru i oboma kształtami. | przyjęta → K-447 w szkicu F4 (PLAN.md); F3.27: F4.1 i F4.1N |
| Z-087 | 2026-12-16 | F3.11N-C, Claude Code | W punkcie kontrolnym F3.14 dopisać K-470 do szkicu F7 obok K-417 (generowanie GPT2, LLaMA i T5 ma przy cache podawać tylko nowe tokeny, T5 potrzebuje projekcji) i K-471 do szkicu F4 (zapis i odczyt, niespójne kopie wspólnej wagi). Nie blokuje F3.12 ani F3.13, bo przykład F3.13 pisze generowanie sam, a docstring `Transformer.forward` opisuje kontrakt cache. | przyjęta → K-470 w szkicu F7 obok K-417, K-471 w szkicu F4 (zapis i odczyt) (PLAN.md, F3.14); F3.27: F4.1 i F4.1N |
| Z-095 | 2026-12-17 | zadanie S, powtórka F3.6 | Na RTX 4090, RunPod (`b1a9a7e (clean)`) AMP wydłuża średnią epok 2–8 z 12,501 do 13,264 s mimo spadku szczytu VRAM o 589 MiB. Proponuję osobny pomiar S po rozgrzewce. Porównać w obu wariantach czas mnożeń macierzy, im2col/col2im, BatchNorm i konwersji typów oraz synchronizacji przy kontroli gradientów. Sprawdzić wykorzystanie Tensor Cores, zanim wybierzemy optymalizację. | przyjęta ze zmianą → zadanie S w szkicu F4 (pod RTX 4090, przed kernelami F8): profil AMP dla M2 i M3, bo w F3.13 AMP wydłużył też krok GPT o 48% na RTX 4090 i 28% na GTX 1060 (F3.14); F3.27: zadanie F4.10 (S, pod RTX 4090); F4.10: zrealizowana, przyczyny w STATUS.md „F4.10”, K-645, K-646, Z-162 |
| Z-101 | 2026-12-19 | F3.17a-C, Claude Code | W F7 przed testem L1 ResNetu jedno zadanie N dla `train/models/vision/resnet.py`: K-233, K-490, K-491, K-492 i K-493 (pięć błędów jednego pliku, trzy z nich blokują konstruktor po kolei). Test: konstrukcja i forward `ResNet18`, `ResNet50`, `ResNeXt50`, liczba parametrów 11 689 512, 25 557 032 i 25 028 904 (torchvision) oraz szerokości etapów ResNeXt. K-494 (drobne) dołączyć do tego zadania albo do najbliższego N w `nn/resblocks/`. Nie blokuje F3.18. | przyjęta → zadanie N dla ResNetu z K-233, K-490–K-494 w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-104 | 2026-12-19 | F3.18a-C, Claude Code | W F7 przed testem L1 GoogLeNet jedno zadanie N dla `train/models/vision/googlenet.py`, jak Z-101 dla ResNetu: K-502 (bias łodygi przy BN) i decyzja z K-503, czy model ma odpowiadać publikacji (gałąź 5×5, 7 005 832 parametrów z BN bez biasów łodygi, 1000 klas, bez głowic pomocniczych) czy torchvision (3×3, `eps=1e-3`, pooling z `ceil_mode`, 6 624 904, wczytanie wag). Przy okazji K-504 (zdanie w docstringu V2). Test: konstrukcja, forward, liczba parametrów wzorem. Nie blokuje F3.19 ani W3. | przyjęta, wariant torchvision (D-103) → zadanie N dla GoogLeNet z K-502–K-504 w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-107 | 2026-12-19 | F3.19N-C, Claude Code | W F7 przed testem L1 Swin jedno zadanie N dla `train/models/vision/swin.py`, jak Z-101 i Z-104: K-525 (bias projekcji łatek, do decyzji: argument `bias` w `ConvPatchEmbedding` i `PatchEmbedding` albo bias na stałe), K-527 (domyślne `patch_size=4`, docstringi), krotki zamiast list (K-035). Test: konstrukcja i forward `SwinTiny` na 224×224 (2,5 s na CPU w float32), liczba parametrów 28 288 354, 49 606 258 i 87 768 224 (torchvision). Dopiero po K-522, bo etap 4 Swin-T ma siatkę równą oknu. | przyjęta (D-106) → zadanie N dla `train/models/vision/swin.py` z K-035, K-525 i K-527 w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-108 | 2026-12-19 | F3.19a-C, Claude Code | K-528 (komunikat Swin bez rozmiaru obrazu) dołączyć do zadania N Swin w F7 (D-106) z rozszerzeniem zakresu o `nn/transformer/swin_transformer.py`: kontrola rozmiaru obrazu w `SwinTransformer.forward` przed łatkami, z etapem, siatką i warunkiem wielokrotności `patch_size·window_size·2^(etapy−1)`. Błąd w `SwinBlock` zostaje dla bezpośredniego użycia bloku. Alternatywa: zamknąć K-528 jako akceptowane. | przyjęta (D-107) → K-528 w zadaniu N dla Swin w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-118 | 2026-12-20 | F3.22a-C, Claude Code | K-546 dopisać do zadania ConvNeXt w F7 (przed testem L1) albo do najbliższego T+N, które zmienia `train/models/vision/convnext.py`. Test: `gamma` ma `unit_axes == ()`, Ranger21 z `use_gc=True` zmienia ją przy stałym gradiencie, a Muon daje krok `torch.optim.SGD` na wektorze (C,). | przyjęta → zadanie T+N dla ConvNeXt z K-546 w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-126 | 2026-12-20 | F3.25b, Codex | Przy zapisie stanu w F4 ustalić format zagnieżdżonych kar (K-574). Przetestować odtworzenie λ i wyniku ElasticNet oraz kompozytu o tych samych składowych z innymi wartościami początkowymi i zgodność z płaskimi stanami. | zrealizowana w F4.2 |
| Z-128 | 2026-12-20 | F3.26N, Codex | Przy kolejnej zmianie rdzenia usunąć nieużywaną inicjalizację `self.skip_grad = False` w `core/tensor/tensor.py:182`. Po K-015 w plikach Python zostało tylko to przypisanie. D-077 wyklucza implementację flagi. | przyjęta → szkic F4 w §4 (pierwsze zadanie F4 zmieniające `core/tensor/tensor.py`) i prompt F3.27 w PLAN.md (docs/archive/F3.md), na polecenie właściciela; F3.27: prompt F4.1N. Wykonana w F4.1N |
| Z-130 | 2026-12-20 | F3.27, Claude Code | Po merge po F3 przenieść zamknięte wpisy F3 z STATUS.md (ok. 3000 z 3800 linii: weryfikacje, przeglądy, naprawione K, rozpatrzone Z) i prompty F3 z PLAN.md §6 (ok. 2500 linii) do `docs/archive/F3.md`, jak Z-063 dla F2. Agent czyta STATUS.md na starcie każdego zadania. Zadanie S (Codex · medium) przed F4.1 albo przy pierwszej przerwie. | wykonana (F4.0) |
| Z-131 | 2026-12-20 | F4.1N, Codex | Zezwolić na wyjątek od zakazu zmian testów w N dla sześciu przypadków F2–F3 z §1. Jawne `strict=False` zachowa sprawdzenie kopiowania tablic i ignorowania starych pól bez zmiany asercji ani domyślnego trybu D-123. | przyjęta przez właściciela i wykonana w F4.1N (Q-45, D-123) |
| Z-132 | 2026-12-20 | Przegląd F4.1N-C, Claude Code | Przed F4.2 dodać krótkie zadanie F4.1a (T+N, Codex · medium) na K-594. Warstwa przestaje czekać na inicjalizację po pierwszym udanym forwardzie (albo `initialize`), a stan odłożony, którego nikt nie użył, jest wtedy sprawdzany jak przy inicjalizacji. Test: dla warstw z K-594, przed forwardem i po nim, nadmiarowa tablica przy `strict=True` daje `KeyError` ze ścieżką (najpóźniej przy pierwszym forwardzie), przy `strict=False` trafia do `unexpected_keys`, a ponowny `state_dict()` jej nie zawiera. Kontrola czułości: odłożenie każdego nieznanego klucza w warstwie bez wag. | zrealizowana w F4.1a, przegląd F4.1a-C opcjonalny |
| Z-133 | 2026-12-20 | Przegląd F4.1N-C, Claude Code | W prompcie F4.2 dopisać K-595. Strukturę kary złożonej i stan regularyzatora dołączonego do parametru albo warstwy trzeba sprawdzać w fazie kontroli `_StateLoad`, przed zapisem, np. przez `_plan_load` jak w `WeightNorm`. Test: niezgodna struktura kary przy `1.W` i przy warstwie 1 daje `ValueError` ze ścieżką, a `0.W` zostaje bez zmian. Optymalizator i scheduler parametru należą do F4.3 (D-123 pkt 3). | kary zrealizowane w F4.2, kontrola optymalizatora i schedulera w sesji 2 F4.3 |
| Z-134 | 2026-12-20 | Przegląd F4.3-C sesji 1, Claude Code | Sesja 2 F4.3 obejmuje też K-599. Przeniesienie tablic schedulera na urządzenie bieżącej wartości (D8) wejdzie do `_apply_state_dict` w kroku 4. Do testów kroku 6 dopisać przypadek `gpu`: Adam z `CosineAnnealing` w `optimizer.scheduler`, stan zapisany na GPU i wczytany bez `cupy.asnumpy` do optymalizatora na CPU, oraz odwrotnie. Po odczycie `initial_value` leży na urządzeniu celu, a dalsze kroki są równe przebiegowi bez przerwy w tolerancji float32. Plan tego nie wymienia, a obecne testy wymagają tylko stanu po `cupy.asnumpy`. | przyjęta (właściciel, 2026-12-21) → `docs/plans/F4.3.md`: K-599 w kroku 4, test 5 w kroku 6, kryterium §1, krok 12 i wpis w §7 Zrealizowana w sesji 2. |
| Z-135 | 2026-12-21 | Przegląd F4.3-C sesji 2, Claude Code | Na początku sesji 3 F4.3 dodać krok 6a (N, Codex · high) na K-602 i K-601. K-602: pola ustawień parametru i warstwy (`lr_scale`, `base_lr`, `weight_decay`) trafiają przy odczycie na urządzenie właściciela. Test `gpu` w obu kierunkach z AdaS i ExponentialDecay na `lr_scale` parametru i warstwy, krok optymalizatora tuż po odczycie, także ze stanem po `cupy.asnumpy` (tak jak z pliku). K-601: samodzielny `Parameter.load_state_dict` sprawdza regularyzator i normalizację przed zapisem. Test: zły `regularizer` obok poprawnego `master_data` i `optimizer` nie zmienia niczego. Przy okazji `BaseScheduler._checked_value` może wymagać liczby całkowitej w polu całkowitym (dziś przyjmuje `epoch=1.5`), jak `_counter` w optymalizatorze. Bez K-602 odczyt CPU → GPU przez plik (krok 8 test 5, krok 11 test 5) zawiedzie z harmonogramem `lr_scale`. | przyjęta (właściciel, 2026-12-21) → `docs/plans/F4.3.md`: D17, kroki 6a i 6b na początku sesji 3, test 5 kroku 11, kryterium §1, krok 12 i wpis w §7 |
| Z-136 | 2026-12-21 | Przegląd F4.3-C sesji 2, Claude Code | K-600 wymaga decyzji właściciela przed sesją 4 F4.3: wariant (a), (b) albo (c) z wpisu K. Po decyzji rewizja planu (etap P) dopisuje naprawę do sesji 4 i do testu 1 kroku 11 przypadek `Trainer` z harmonogramem `keep_prob` `Dropout` (CosineAnnealing i ReduceLROnPlateau). Rekomendacja: (a), bo nie zmienia D-066 ani stanu żadnej warstwy. Trzeba w nim sprawdzić testy F3.23–F3.24 z celem `float` i wynik ReduceLROnPlateau w float32 (iloczyn liczony wtedy w float64). | przyjęta, wariant (a) (właściciel, 2026-12-21, D-130) → `docs/plans/F4.3.md`: D16, krok 8a na początku sesji 4, test 1 kroku 11, kryterium §1, punkt stopu, krok 12 i wpis w §7 |
| Z-137 | 2026-12-21 | Przegląd F4.3-C sesji 3, Claude Code | K-603 do sesji 4 F4.3 jako drobna poprawka obok kroku 8a (ten sam obszar: postać pól sterowanych schedulerem). Konwersję pól ustawień parametru z D17 przenieść do fazy kontroli (`_StateLoad.tensor` i samodzielny `Parameter.load_state_dict`), a `_restore_setting` dostaje ścieżkę pola. Test: stan z `0.W` = 42 i `1.W.lr_scale` 0-d przy bieżącej tablicy (2,) w `1.W` daje `ValueError` ze ścieżką `1.W.lr_scale`, a `0.W` jest bez zmian (oba tryby `strict` i samodzielny parametr). Alternatywa: zostawić do F4.11, bo przypadek wymaga różnej postaci pola w stanie i w modelu. | przyjęta (właściciel, 2026-12-21) → `docs/plans/F4.3.md`: uzupełnienie D17, krok 8b w sesji 4, kryterium §1, krok 12 i wpis w §7 |
| Z-138 | 2026-12-21 | F4.3-E sesja 4, Codex | Przed krokiem 10 dopisać do planu obsługę K-604. Zalecam wyłączenie loss_fn ze stanu AuxiliaryClassifier oraz test ścisłego odczytu przez NPZ z zachowaniem funkcji docelowej i wznowieniem schedulera głowicy. | przyjęta i wdrożona → D-131, F4.3 kroki 9a i 11 |
| Z-139 | 2026-12-21 | Przegląd F4.3-C sesji 4, Claude Code | Przed F4.4 krótkie zadanie F4.3a (T+N, Codex · medium) na K-605. W `_set_rng_state` przy aktywnym GPU zastosować zaległe ziarno od razu, jak `set_seed`. Test `gpu`: stan z CPU wczytany do dwóch trenerów na GPU z różnym wcześniejszym ziarnem daje to samo pierwsze tasowanie `DataLoader` i ten sam szum gradientu. Kontrola czułości: obecny kod. Alternatywa: dopisać K-605 do F4.4N, bo ModelCheckpoint i tak wznawia przez ten kod. | przyjęta (właściciel, 2026-12-21) → PLAN.md: zadanie F4.3a (T+N) i F4.3a-C w §4 i §6, zależność F4.3 → F4.3a → F4.4. Zrealizowana w F4.3a. |
| Z-140 | 2026-12-21 | Przegląd F4.3-C sesji 4, Claude Code | W prompcie F4.4 dopisać skutek D13. `Trainer.state_dict()` na GPU ustawia nowe ziarno CuPy przy każdym wywołaniu. ModelCheckpoint zapisujący stan trenera co epokę zmienia więc strumień losowań wobec przebiegu bez callbacku, a test GPU porównuje z przebiegiem z tym samym callbackiem. EarlyStopping trzyma najlepszy stan przez `model.state_dict()`, nie `trainer.state_dict()`. | przyjęta (właściciel, 2026-12-21) → PLAN.md: F4.4 pkt 3 i 4, F4.4N |
| Z-141 | 2026-12-21 | F4.4, Codex | W F4.4N jawnie uwzględnić K-606 i K-607. Są już objęte D-124, ale pierwszy błąd w testach to K-286. | zrealizowana w F4.4N w ramach D-124 |
| Z-142 | 2026-12-21 | F4.4, Codex | Oddzielnie sprawdzić zapis własnego trybu Sequential i ModuleList (K-608) z odczytem starszych stanów bez pola training. | przyjęta (decyzję właściciel zlecił agentowi, 2026-12-21) → PLAN.md: zadanie F4.4b (T+N) i F4.4b-C w §4 i §6, K-608 w liście K F4.11. Naprawa obejmuje też pola `BaseLayer` w `ModuleList`. Wykonana w F4.4b. |
| Z-143 | 2026-12-21 | Przegląd F4.4N-C, Claude Code | Krótkie zadanie F4.4a (T+N, Codex · medium) na K-609, najlepiej przed F4.7. `NaN` liczy się jako brak poprawy w obu klasach i nigdy nie zostaje najlepszym wynikiem. Gdy wszystkie wyniki to `NaN`, EarlyStopping zatrzymuje po `patience` epokach i zostawia bieżące wagi, a ModelCheckpoint nie zapisuje pliku. Test: sekwencje z `NaN` na początku, w środku i wszędzie, oba tryby. Przy okazji uzupełnić docstringi z drobnych uwag przeglądu. | zrealizowana w F4.4a (D-132) |
| Z-144 | 2026-12-21 | Przegląd F4.4N-C, Claude Code | W F4.4a dodać K-610: `gradient_check` przyjmuje też różnicę mniejszą niż poziom zaokrągleń, np. `10 * eps * max(1, abs(L)) / epsilon`. Domyślne argumenty z D-124 zostają. Tańszy wariant: `tolerance=1e-5` domyślnie, co zmienia D-124. Test: modele z K-610 dają `True`, gradient × 1,1 nadal `False`. | zrealizowana w F4.4a (D-132) |
| Z-145 | 2026-12-21 | F4.5, Codex | W F4.5N uwzględnić wszystkie K-611–K-618, także K-617 zasłonięte przez K-582. Sprawdzić z --runxfail po naprawie formatów wejść, żeby ujawnić wtórne błędy. | przyjęta (właściciel, 2026-12-21) → PLAN.md: F4.5 w tabeli F4, prompt F4.5N (K-611–K-618, przebieg z `--runxfail`), lista K w F4.11. Zrealizowana w F4.5N. |
| Z-146 | 2026-12-22 | Przegląd F4.5N-C, Claude Code | Dopisać K-619 i K-620 do F4.6 (xfail) i F4.6N (naprawa), bo F4.6N i tak zmienia `utils.py` i korzysta z `BaseMetric`. Testy: MSE, RMSE, MAE i R² dla `float16` wobec wzoru w float64; `ValueError` dla celów spoza `[0, C)` w gałęzi etykiet, argmax i binarnej (także etykiety w `Tensor` bez `dtype`); `NaN` w AUROC i AUPRC daje `ValueError`. Wariant: osobne krótkie zadanie F4.5a (T+N, Codex · medium) przed F4.7. | przyjęta (właściciel, 2026-12-22) → PLAN.md: F4.6 w tabeli F4, prompty F4.6 (pkt 8–9), F4.6N, F4.6N-C (pkt 4), lista K w F4.11. Zrealizowana w F4.6N. |
| Z-147 | 2026-12-22 | F4.6, Codex | W F4.6N uwzględnić K-621–K-624 i sprawdzić mAP po naprawie obsługi tablic w BoxIoU. Przy K-619 zachować promocję typów całkowitych do float64. K-593 już zamknięte. | przyjęta (właściciel, 2026-12-22) → PLAN.md: F4.6 w tabeli F4, prompt F4.6N (K-621–K-624, mAP po K-023 i K-622 z `--runxfail`, promocja typów całkowitych do `float64` przy K-619), F4.6N-C (pkt 4–5), lista K w F4.11. Zrealizowana w F4.6N. |
| Z-148 | 2026-12-22 | F4.6N, Codex | Przed integracją mAP w F4.7 dodać krótkie T+N dla K-625 i K-626. Sprawdzić na CPU i GPU pudełka jako tablice z resztą w Tensor oraz cały zestaw jako tablice, compute i update/value, typ wektora po reset. | przyjęta (właściciel, 2026-12-22, razem z Z-149) → PLAN.md: zadanie F4.6a (T+N) z przeglądem F4.6a-C, tabela F4, zależności, lista K w F4.11. Zrealizowana w F4.6a. |
| Z-149 | 2026-12-22 | Przegląd F4.6N-C, Claude Code | Dopisać K-627 i K-628 do krótkiego T+N z Z-148 (K-625, K-626), przed F4.7. Testy: pudełko z IoU równym progowi daje TP na CPU i GPU, mAP z losowymi pudełkami całkowitymi wobec definicji VOC, CorpusBLEU niezależny od kolejności referencji przy remisie długości. Przy okazji doprecyzować docstring dopasowania VOC w mAP. | przyjęta (właściciel, 2026-12-22) → PLAN.md: zadanie F4.6a (T+N, K-625–K-628) po F4.6N-C, przed F4.7, z opcjonalnym przeglądem F4.6a-C; tabela F4, zależności, lista K w F4.11. Zrealizowana w F4.6a. |
| Z-150 | 2026-12-22 | F4.6a, Codex | W F4.6a-C dopisać test mAP z wejściami NumPy przy aktywnym backendzie GPU (jedno idealne trafienie). Wykrywa powrót do backend.xp w _mean_average_precision, którego nie wykrywa CuPy przy aktywnym CPU. | przyjęta (właściciel, 2026-12-22) → PLAN.md: test regresji w F4.7b (pkt 2, kontrola czułości), bo opcjonalny przegląd F4.6a-C nie został wykonany. Wdrożona w F4.7b. |
| Z-151 | 2026-12-22 | F4.7, Codex | Osobne T+N przed F4.7-C dla K-629 i K-630. Zbadać nierówne partie wobec całego korpusu lub zbioru dla CorpusBLEU, CorpusRougeL obu wariantów, Perplexity, SSIM, FID i InceptionScore, także przez Trainer. Doprecyzować zakres dla zdań BLEU i RougeL oraz macierzy BoxIoU bez naturalnego skalara. | przyjęta (właściciel, 2026-12-22) → PLAN.md: zadanie F4.7a (T+N, K-629, K-630) po F4.7-C, przed F4.8, z opcjonalnym przeglądem F4.7a-C; tabela F4, zależności, lista K w F4.11. Wdrożona w F4.7a. |
| Z-152 | 2026-12-22 | F4.7a, Codex | Osobne T+N dla K-631. Sprawdzić SSIM po zmianie aktywnego urządzenia w obie strony i przekazać moduł tablic obrazu do obu pomocników filtru Gaussa. | przyjęta (właściciel, 2026-12-22) → PLAN.md: zadanie F4.7b (T+N, K-631) z opcjonalnym przeglądem F4.7b-C, tabela F4, zależności, lista K w F4.11. Wdrożona w F4.7b. |
| Z-153 | 2026-12-22 | F4.8, Codex | W F4.8N uwzględnić K-632 przy obsłudze nazw. Zbudować mapę celów z named_modules i named_parameters także dla indeksów Sequential. Obejmuje to już zakres xfail F4.8. | przyjęta (właściciel, 2026-12-22) → PLAN.md: K-632 w F4.8 w tabeli F4, prompt F4.8N (lista K, mapa celów), F4.8N-C (pkt 4), lista K w F4.11. Zrealizowana w F4.8N (`5addb64`). |
| Z-154 | 2026-12-22 | F4.7b, Codex | Osobne T+N dla K-633. Sprawdzić InceptionScoreSplit w obu kierunkach zmiany backendu oraz dobrać moduł z logitów w compute i value, zachowując urządzenie przy łączeniu partii. | przyjęta (właściciel, 2026-12-22) → PLAN.md: zadanie F4.7c (T+N, K-633) z opcjonalnym przeglądem F4.7c-C, tabela F4, zależności, lista K w F4.11. Stan i wektor wyników podziałów na CPU (D-125). Wdrożona w F4.7c. |
| Z-155 | 2026-12-22 | Przegląd F4.8N-C, Claude Code | Krótkie T+N „F4.8a” dla K-634–K-636 przed F4.9, bo K-634 po cichu pomija politykę w pierwszej epoce w domyślnym użyciu (leniwe warstwy). Warianty do decyzji właściciela. K-634: (a) Trainer inicjalizuje leniwe warstwy na pierwszej partii przed `on_train_start`, jak `LRFinder._initialize` (`no_grad`, tryb eval, bez zmiany statystyk BatchNorm), (b) FreezeManager zgłasza czytelny błąd, gdy cel ma niezainicjalizowane warstwy, a docstring wymaga inicjalizacji przed treningiem. Rekomendacja (a). K-635: (a) GradientProcessor, sprawdzenie AMP i `LRFinder._check_grad` pomijają parametry, których optymalizator nie zaktualizuje (filtr `frozen` parametru i warstwy jak w `_iter_params`), co odpowiada torch z `requires_grad=False`, (b) zostawić i opisać w D-126. Rekomendacja (a). K-636: (a) w jednej polityce wygrywa ostatnia przekroczona granica, a sprzeczne granice (zamrożenie i odmrożenie od tej samej epoki, `unfreeze_at` < `freeze_until`) dają `ValueError` w `add`, (b) `ValueError` dla każdej kombinacji poza `freeze_until` z `unfreeze_at` lub `freeze_from` ≥ k. W obu wariantach `add` wymaga co najmniej jednej epoki, a epoki są liczbami całkowitymi ≥ 0. Testy: model bez `initialize` z FreezeManagerem w Trainer wobec pętli torch, `clip_norm` i NaN w zamrożonej warstwie wobec torch z `requires_grad=False`, tabela kombinacji argumentów `add`. | przyjęta (właściciel, 2026-12-22) z wariantami (a) → D-134, zrealizowana w F4.8a; PLAN.md: zadanie F4.8a (T+N, K-634–K-636) z opcjonalnym przeglądem F4.8a-C po F4.8N-C, przed F4.9, tabela F4, zależności, lista K i D w F4.11. |
| Z-156 | 2026-12-22 | F4.8a, Codex | Zezwolić na wyjątek w T dla test_dropout_after_validation (Q-47). Można zainicjalizować model przed rejestracją obserwatora i zachować wszystkie asercje. Podgląd osobno sprawdza nowy test_preview_eval_and_modes. | przyjęta przez właściciela i wykonana w F4.8a (Q-47, D-134) |
| Z-157 | 2026-12-22 | F4.9N, Claude Code | W przeglądzie F4.9N-C (pkt 1 i 3 promptu) rozstrzygnąć K-637 i K-638, potem krótkie T+N. K-638: `LRFinder._sweep` odrzuca kary przed forwardem i dodaje ich sumę do straty przed `scale_loss`, jak `Trainer` (jedna linia w każdym miejscu). K-637, warianty: (a) `BaseLayer` zgłasza `NotImplementedError`, gdy kara aktywacji miałaby powstać w przebiegu `checkpoint` bez gradientu (`backend._CHECKPOINT_NO_GRAD`), i pomija rekalkulację; (b) pełna obsługa: rekalkulacja dodaje karę do gradientu zamiast do listy, co wymaga zmiany `checkpoint` (decyzja architektoniczna). Rekomendacja (a) teraz, (b) w F8 razem z D-008. F4.9N-C potwierdza oba błędy i rekomenduje (a) w T+N przed F4.11. Zachować działanie kary na samym bloku, w eval i w jawnym no_grad. W LRFinder dodać sumę przed `_check_loss` i skalowaniem, sprawdzić też przerwanie przeglądu. | przyjęta, wariant (a) (właściciel, 2026-12-22) → D-136 pkt 1–2; PLAN.md: zadanie F4.9a (T+N, K-637, K-638) z opcjonalnym przeglądem F4.9a-C, tabela F4, zależności, lista K i D w F4.11, wariant (b) w szkicu F8 z D-008, zrealizowana w F4.9a |
| Z-158 | 2026-12-22 | Przegląd F4.9N-C, Codex | T+N przed F4.11 dla K-639, K-642 i K-643. ModuleList powinien korzystać z `BaseLayer.__call__` i uwzględniać własny activity_regularizer w stanie. W FisherLogit użyć `1 - output` albo `device=output.device` i sprawdzić oba kierunki zmiany backendu. Przy użyciu kary aktywacji w layer.regularizer zgłosić TypeError z podpowiedzią także bez globalnej kary wag. | przyjęta (właściciel, 2026-12-22) → D-136 pkt 3–5; PLAN.md: zadanie F4.9b (T+N, K-639, K-642, K-643) z opcjonalnym przeglądem F4.9b-C, tabela F4, zależności, lista K i D w F4.11 |
| Z-159 | 2026-12-22 | Przegląd F4.9N-C, Codex | Osobne T+N przed F4.11 dla Noise consistency (K-640, K-641). Proponuję wyłączyć zbieranie kar potomków tylko na czas pomocniczego forwardu, zachowując gradient, i przekazać identyczne pozostałe argumenty. Jeżeli nie da się powtórzyć wywołania, zgłosić czytelny błąd. Sprawdzić σ=0 na SharedBlock z karą dziecka i na RNN z jawnym stanem, a także σ>0 wobec torch. | przyjęta (właściciel, 2026-12-22) → D-136 pkt 6–7; PLAN.md: zadanie F4.9c (T+N, K-640, K-641) z opcjonalnym przeglądem F4.9c-C po F4.9b, tabela F4, zależności, lista K i D w F4.11 |
| Z-160 | 2026-12-22 | F4.9a, Claude Code | W F4.9a-C (D-076) dopisać test: kara ustawiona między forwardem a `backward` na warstwie w `checkpoint` zagnieżdżonym w `checkpoint` (np. `checkpoint(lambda t: checkpoint(layer, t) * 2, x)`) nie daje błędu ani kary po `backward`, a gradient jest jak bez niej; ta sama kara ustawiona przed forwardem daje `NotImplementedError` w forwardzie. F4.9a obsłużyło ten przypadek w `_recomputing_checkpoint()` (sekcja F4.9a w §1), ale testy z commitu T go nie obejmują. | przyjęta (właściciel, 2026-12-24, F4.11) → F5.2 pkt 5 |
| Z-161 | 2026-12-22 | F4.9c, Claude Code | K-644: dopisać `*args, **kwargs` do `Contractive.activity_loss` (jedna linia, moduł zamrożony do F8, D-008), żeby na warstwach z dodatkowymi argumentami zgłaszał swój `NotImplementedError`. Warianty: (a) wyjątek od zamrożenia w małym zadaniu N przed F4.11 albo przy punkcie kontrolnym, (b) zostawić do F8, gdzie `Contractive` i tak dostanie nową implementację. Rekomendacja (b), chyba że F4.11 i tak dotyka zamrożonych modułów. | przyjęta, wariant (b) (właściciel, 2026-12-22): `Contractive` zostaje zamrożony, K-644 naprawić przy odmrożeniu w F8; PLAN.md: K-644 w szkicu F8 |
| Z-162 | 2026-12-22 | F4.10, Claude Code | Dla F4.11 (punkt „kolejność optymalizacji w F8”). Kolejność optymalizacji dla F8 według zmierzonego udziału czasu (RTX 4090, kroki M2 30,6 ms i M3 30,3 ms bez AMP). (1) K-645: sumy z rozproszeniem pod AMP w typie mastera; M3 z AMP −13 ms (47 → ok. 34 ms). Mała zmiana w `ops`/`amp`, nie kernel, więc proponuję T+N przed F8 (np. F4.12 albo pierwsze zadanie F8), bo AMP dziś spowalnia trening. (2) K-646: jedna kontrola skończoności na urządzeniu zamiast 2–3 synchronizacji na parametr; M3 101–151 → 1–2 kopie na krok. (3) im2col/col2im: indeksy buforowane dla (kształt, kernel, krok, dylatacja), a `col2im` jako suma po kH·kW przesunięciach zamiast `add.at` po indeksach każdego elementu (albo kernel CUDA z D-026); M2: 14,9 z 20 ms kerneli, w tym 12,5 ms arytmetyki indeksów, i 5,2 ms hosta. (4) Adam łączony (jeden `ElementwiseKernel` na parametr albo wiele tensorów naraz): dziś 21 kerneli i ok. 88 µs na parametr, M3 4,8 ms hosta, M2 2,1 ms. (5) LayerNorm/BatchNorm łączone (`ReductionKernel`): M3 5,7 ms hosta i 536 kerneli, M2 5,8 ms i 516. (6) Attention: rotary, maska przyczynowa i reshape z buforowaniem (M3 6,9 ms hosta, 612 kerneli). (7) Rzutowania AMP: wagi w float16 raz na krok zamiast przy każdym użyciu (M3 980 `astype`/`to_compute` na krok). (8) CPU: GELU bez `x ** 3` (forward 9× dłuższy od backwardu). (9) D-126 (pomijanie gradientu zamrożonych wag): M1–M3 nie mają zamrożonych parametrów, więc na końcu, tylko dla fine-tuningu. Pomiar po każdym kroku: `scripts/benchmark.py` (te same kształty, `--profile`, `nsys`). | przyjęta → D-137; PLAN.md: zadanie F4.10a (T+N, K-645) z F4.10a-C przed F4.11 w tabeli F4 i §6, kolejność pkt 2–9 w szkicu F8, uwaga z pomiaru w [PLAN] kerneli CUDA, F4.11 z K-645 i D-137 |
| Z-163 | 2026-12-22 | F4.10, Claude Code | CPU poda: cgroup daje 13,6 CPU (`cpu.cfs_quota_us` 1360000), a `nproc` i OpenBLAS widzą 32. Z domyślnymi 32 wątkami BLAS krok M3 na CPU trwa 4481 ms, z `OPENBLAS_NUM_THREADS=12` 665 ms (M2 1721 → 1180 ms). Zadanie S: `remote_gpu.py`/`remote_gpu_setup.sh` ustawiają `OPENBLAS_NUM_THREADS` i `OMP_NUM_THREADS` według limitu cgroup w preludium środowiska. Dotyczy też szybkiego `pytest` na podzie. | zrealizowana w F4.10b pkt 1 (D-138): preludium `remote_gpu.py`, bez zmian w `remote_gpu_setup.sh` |
| Z-164 | 2026-12-23 | F4.10a, Claude Code | Docstring `scripts/benchmark.py` (opis `--tokens text`) mówi, że pod AMP backward `Embedding` sumuje w float16 i jest dużo wolniejszy. Po naprawie K-645 to nieaktualne: ID tekstowe i jednostajne dają ten sam czas (0,073 ms). Skrypt był poza zakresem F4.10a. Proponuję poprawić ten opis w F4.10c, które i tak dodaje do skryptu model `m3l`. | zrealizowana w F4.10c (`38ae961`) |
| Z-165 | 2026-12-23 | F4.10b, Claude Code | `CausalScaledDotProductAttention` (`nn/transformer/attention/causal_scaled_dot_product_attention.py:16`, używany przez GPT-2 i LLaMA) nadal w każdej warstwie i każdym forwardzie buduje `ops.tril(ops.ones((T, S)), k=start_pos)`. Bufor z F4.10b obejmuje tylko `make_causal_mask`. Maska (T, S) to ostatnie T wierszy maski (S, S), gdy S = start_pos + T, więc wystarczy wycinek z `make_causal_mask`. M1–M3 tego kernela nie używają, dlatego zysk nie jest zmierzony. Proponuję zrobić to razem z zadaniem zoo NLP (F7), nie wcześniej. | przyjęta 2026-12-23 → szkic F7 w PLAN.md, przy zadaniu zoo NLP |
| Z-166 | 2026-12-23 | F4.10c, Claude Code | Zbędne kopie tablic w rdzeniu, przed F4.10d (np. T+N „F4.10c2”), bo zmieniają punkt odniesienia F4.10d i F4.10e. Krok M3 z AMP robi 847 kopii bez zmiany typu. (1) `astype(dtype, copy=False)` w `ops.py`: `elementwise_op`, `_unary_op`, `where`, `matmul`, `dot`. Wynik tych operacji jest nową tablicą, ale trzeba sprawdzić operacje jednoargumentowe, które mogą zwrócić widok wejścia. Pomiar na RTX 4090, bez AMP / z AMP: M3 −6% / −6%, m3l −14% / −13%. (2) `Tensor.__init__` bez kopii dla wyników operacji. Razem z (1): M3 −17% / −16%, m3l −27% / −30% (92,3 → 64,7 ms), pula 11288 → 9704 MiB. To górna granica: tensor współdzieliłby pamięć z tablicą źródłową, więc zmiana w miejscu mogłaby zepsuć dane użytkownika albo wartości zapisane do backwardu. Proponuję zostawić kopię w publicznym konstruktorze (jak `torch.tensor`), a pominąć ją tylko dla wyników operacji, z testami współdzielenia pamięci. (3) Przy okazji: backward `log_softmax` i `max` dzieli float32 przez liczbę remisów w int64, więc liczy w float64 i dopiero potem wraca do float32. Wynik jest poprawny, koszt nie był mierzony osobno. Rekomendacja: (1) i (2) w jednym zadaniu, dwa commity, (3) jako drobny trzeci punkt. | przyjęta (właściciel, 2026-12-23) → D-138 (uzupełnienie); PLAN.md: zadanie F4.10c2 (T+N) z zalecanym przeglądem F4.10c2-C przed F4.10d, tabela F4, zależności, F4.11; **zrealizowana w F4.10c2** (`986bce9`, `17c1322`, `5727544`) |
| Z-167 | 2026-12-23 | F4.10c-C, Claude Code | K-647: w `GradientProcessor` brać `backend.get_array_module(p.grad)` dla każdego parametru w średniej i w szumie. Dotyczy tylko modeli rozłożonych na CPU i GPU, więc nie jest pilne. Proponuję dołączyć do F4.10e (ten sam obszar kroku treningu) z testem akumulacji i szumu na obu urządzeniach albo zapisać w docstringu, że taki model nie jest obsługiwany. | przyjęta (właściciel, 2026-12-24, F4.11), wariant z naprawą → F5.2 (K-647) |
| Z-168 | 2026-12-23 | F4.10c2, Claude Code | Kopie w operacjach zwracających widok (`reshape`, `flatten`, `transpose`, `squeeze`, `expand_dims`, `slice`, `split`, `flip`, `expand`, `im2col_transpose_flat`). Zmierzony wariant bez nich, RTX 4090, wobec kodu po F4.10c2, bez AMP / z AMP: M1 −2,3% / −2,9%, M2 −1,3% / −1,5%, M3 −3,2% / −2,6%, m3l −2,9% / −4,6%. Pula w m3l spada z 11269 do 9696 MiB (−14%), w M2 i M3 z 1658 do 1531 MiB. Na CPU poda M3 541 wobec 560–570 ms, ale M2 wolniej: 1188 wobec 1085–1090 ms (po 2 przebiegi). Cena: `y = x.reshape(...)` współdzieliłby pamięć z `x`, jak w PyTorchu. Zmiana wagi w miejscu zmieniałaby wtedy wcześniejsze wyniki i tablice zapisane do backwardu, a PyTorch wykrywa to licznikiem wersji i zgłasza błąd, czego tu nie ma. Ostatnie bity mogą się też zmienić, np. gdy NumPy wybierze `syrk` dla `x @ x.T` na wspólnej pamięci. Warianty: (a) zostawić kopie, (b) pominąć je i dodać kontrolę wersji tablic, (c) pominąć je tylko z zapisem w docstringu. Rekomendacja: (a). Zysk czasu jest mały, a brak współdzielenia łatwo wyjaśnić na stronie. Wrócić do (b), gdy zabraknie VRAM. | rozstrzygnięta (właściciel, 2026-12-23): wariant (a), kopie zostają → D-138 (uzupełnienie). Bez zmian w kodzie i w PLAN.md |
| Z-169 | 2026-12-23 | F4.10c2-C, Claude Code | K-649: skopiować tablicę indeksu, maski, granic i powtórzeń w `slice`, `where`, `clip` i `repeat`, gdy wynik śledzi gradient, tak jak robi to `_index_tensor`. Test: zmiana tablicy po forwardzie nie zmienia gradientu (wzór: `test_index_array_is_copied`). Koszt to jedna mała kopia na wywołanie, a zwykłe wycinki i liczby całkowite jej nie potrzebują. Nie jest pilne: wyniki F4.10d i F4.10e od tego nie zależą. Proponuję dołączyć do F4.10e albo rozstrzygnąć w F4.11, wariant minimalny to zdanie w docstringu `Tensor`. | zrealizowana w F4.10e pkt 3 (`fe0b155`), pełny wariant z kopią |
| Z-170 | 2026-12-23 | F4.10d, Claude Code | im2col i col2im uruchamiają na GPU jeden kernel na przesunięcie jądra (ok. 7 µs hosta), więc duże jądra na małych obrazach są wolniejsze niż przed F4.10d (jądro 11 na 1×3×32×32: im2col 0,184 → 0,840 ms). im2col można zrobić jedną kopią z widoku krokowego (`sliding_window_view`, potem `transpose` i `ascontiguousarray`). Zmierzone na RTX 4090, wycinki / jeden widok: jądro 11 na 1×3×32×32 0,833 / 0,072 ms, jądro 7 na 32×16×32×32 0,318 / 0,175 ms, ale kształty M2 z jądrem 3 są wolniejsze: 0,130 / 0,191, 0,069 / 0,120, 0,067 / 0,093 ms. col2im tak się nie da, bo okna się nakładają. Proponuję wrócić do tego przy [PLAN] kerneli CUDA w F8 (jeden kernel na całe im2col i col2im) albo gdy zoo modeli (F7) użyje jąder od ok. 7×7. | przyjęta (właściciel, 2026-12-23) → szkic F8 w PLAN.md ([PLAN] kerneli CUDA) i uwaga w szkicu F7 |
| Z-171 | 2026-12-23 | F4.10d, Claude Code | CPU: backward `reshape` po `transpose` kopiuje nieciągły gradient w kolejności wyniku, co przy dużej partii jest bardzo wolne. W Conv2D 128×3→32, 32×32 (CPU poda) to 122 ze 133 ms backwardu: gradient (N, C, H, W) po transpozycji do (C, H, W, N) trafia do `reshape(C, -1)`. W kroku M2 dotyczy to kategorii „conv (pad, reshape, transpose)” (137 z 613 ms). **Przyczyna (sprawdzona po F4.10d, sam NumPy, CPU poda):** kolejne próbki leżą co 128 KiB, a przy kroku będącym potęgą dwójki trafiają w te same zbiory cache i wypierają się nawzajem. (128, 32, 32, 32): 124,4 ms, z 33 kanałami 14,7 ms. Pierwotny pomysł, kopia przypisaniem albo `ascontiguousarray` przed `reshape`, nic nie daje (128,9 ms). Kopia po 8 próbek skraca to do 2,1 ms (lokalnie 63,3 → 12,9 ms), a blok 16 na podzie nie pomaga (79,0 ms). Wynik bez zmian. | przyjęta (właściciel, 2026-12-23) → F4.10d2 pkt 1; **zrealizowana** (`097dc2b`) |
| Z-172 | 2026-12-23 | F4.10d, Claude Code | Porządki po F4.10d. (1) `_scatter_add_flat` (`core/tensor/utils.py`) nie ma już żadnego wywołania. Prompt kazał je zostawić dla `gather` i `slice`, ale one używają `_scatter_sum_dtype`. Do usunięcia. (2) `_im2col_batched` ponawia partiami, ale im2col potrzebuje teraz tylko pamięci wyniku, a ponowienie rezerwuje cały wynik i jeszcze kolumny partii. Skoro cała partia się nie zmieściła, partie też się nie zmieszczą, chyba że zmieni się stan pamięci. Można usunąć ten pomocnik i jego testy albo zostawić jako zabezpieczenie. (3) Docstring `CastCounter` w `scripts/benchmark.py` mówi o rzutowaniach arytmetyki indeksów im2col, których już nie ma. Proponuję małe zadanie S albo punkt w F4.11. | przyjęta (właściciel, 2026-12-23) → F4.10d2 pkt 2: `_scatter_add_flat` do usunięcia, docstring `CastCounter` do poprawy, a ponawianie im2col zostaje jako zabezpieczenie z poprawionym komentarzem; **zrealizowana** (`b9a4134`) |
| Z-173 | 2026-12-23 | F4.10d2, Claude Code | im2col i col2im: jedna transpozycja na całość zamiast jednej na przesunięcie jądra. Teraz każdy z kH·kW wycinków osobno przestawia oś próbek. im2col może najpierw skopiować X do (C, H, W, N) (`_pack_sample_last`) i wycinać z ciągłej tablicy, a col2im sumować w buforze (C, H, W, N) i przestawić osie raz na końcu. **Rozbicie kroku M2 na CPU poda (`d56b5fe`, 6 kroków):** z ok. 280 ms w im2col i col2im aż 156 ms to jedno wywołanie, im2col w pierwszym `MaxPool2D` (128×32×32×32, okno 2). Pooling nie ma paddingu, więc krok próbki to 128 KiB i zachodzi ten sam konflikt cache co w Z-171. Prototyp w samym NumPy, CPU poda, teraz / jedna transpozycja, ms: okno 2 im2col 134,0 / 6,0 (128×32×32×32) i 46,6 / 1,1 (128×64×16×16), col2im 7,6 / 13,6 (wolniej) i 3,4 / 2,7; jądro 3 im2col 34,0 / 24,8 (128×32×34×34) i 8,6 / 7,8 (128×48×18×18), col2im 70,0 / 21,2 i 23,4 / 7,1. Wyniki prototypu równe co do bitu. Bloki po 8 próbek w każdym wycinku pomagają tylko w poolingu (134,0 → 2,8 ms), a w konwolucji z paddingiem spowalniają im2col (34,0 → 40,4 ms). Kroku M2 z tą zmianą ani wpływu na GPU nie zmierzono. Cena: dodatkowa tablica wielkości wejścia w im2col na CPU. | przyjęta (właściciel, 2026-12-23) → **F4.10f** (T+N) z zalecanym przeglądem F4.10f-C, po F4.10e, a przed F4.11; **zrealizowana** (`7554300`, `cc90f1e`) |
| Z-174 | 2026-12-23 | F4.10d2, Claude Code | Wynik `transpose` w układzie C zamiast w układzie źródła (`order="K"` w konstruktorze `Tensor`). Kopia jest droższa (3,2 wobec 0,5 ms dla 128×32×32×32), ale następne operacje czytają ciągłą tablicę. Krok M2 na CPU poda, 3 rundy na przemian: 527,7 → 507,8, 503,4 → 479,2, 493,6 → 472,9 ms (−3,8 do −4,8%), poniżej progu 5% z promptu. Zmienia układ pamięci wyników, więc sumy w kolejnych operacjach mogą różnić się ostatnimi bitami. Rekomendacja: nie wdrażać. | odrzucona (właściciel, 2026-12-23): zysk poniżej progu 5%, a zmieniłby się układ pamięci wyników. `transpose` zostaje bez zmian |
| Z-175 | 2026-12-23 | F4.10e, Claude Code | Optymalizatory z tym samym wzorcem co dawny Adam: `xp.power(self.beta, step)` na tablicy 0-d i nowe tablice zamiast zmian w miejscu. Jedno zadanie mechaniczne (N) dla: `AdaBound`, `AdamW`, `Adan`, `AdaNorm`, `LAMB`, `Nadam`, `QHAdam`, `QHAdamW`, `RAdam`, `RAdamW`, `Ranger`, `Ranger21` i `Shampoo`. Wzór: `adam.py` po F4.10e. Zysk zmierzony tylko dla Adama: krok dla 200 parametrów po 4k na RTX 4090 16,96 → 11,29 ms. Przed zmianą trzeba sprawdzić, czy testy porównują stan z PyTorchem albo z niezależną implementacją. Rekomendacja: przyjąć, najpierw `AdamW`, bo jest najczęściej używany. **Pomiar po F4.10e** (GTX 1060, `ec69ae4`, krok dla 50 parametrów 128×128, ms): Adam 19,8, AdamW 50,6, AdaBound 45,7, Adan 53,9, AdaNorm 52,2, LAMB 64,2, Nadam 48,5, QHAdam 39,9, QHAdamW 70,1, RAdam 65,6, RAdamW 96,6, Ranger 68,4, Ranger21 132,3, Shampoo 59,6. `weight_decay` i `rho_t` jako tablice 0-d wymuszają też odczyt hosta. **Dokładność:** `rho_t` liczone w float32 daje w RAdamie błąd kroku względem torch 1,8e-3 w kroku 6 i 9,3e-4 w kroku 7 (CPU, wcześniej ok. 5e-7). Z liczbami Pythona w kroku 6 zostaje 2,4e-5, czyli zaokrąglenie wagi. Wzory `rho_t` w RAdamW, Rangerze i Ranger21 są takie same. | przyjęta (właściciel, 2026-12-23) → F4.10g pkt 1–3, zrealizowana (2026-12-24) |
| Z-176 | 2026-12-23 | F4.10e, Claude Code | `GroupNorm`, `InstanceNorm` i `RMSNorm` nadal składają normalizację z osobnych operacji. Dwie pierwsze mogą użyć `_affine_normalize`, a `RMSNorm` nie odejmuje średniej, więc potrzebuje własnego wzoru. Zysku nie zmierzono, a modele M1–M3 tych warstw nie używają. Rekomendacja: odłożyć do chwili, gdy użyje ich mierzony model. | przyjęta zgodnie z rekomendacją (właściciel, 2026-12-23): odłożona, szkic F7 |
| Z-177 | 2026-12-23 | F4.10e, Claude Code | K-650: zamienić listy osi, szerokości, przesunięć i powtórzeń na krotki na początku `transpose`, `pad`, `flip`, `roll` i `tile`, z testami według wzoru `test_changed_list_keeps_the_gradient`. Bez kopii na GPU, więc koszt powinien być pomijalny. Rekomendacja: dołączyć do zadania z Z-175 albo rozstrzygnąć w F4.11. | przyjęta (właściciel, 2026-12-23) → F4.10g pkt 4, zrealizowana (2026-12-24) |
| Z-178 | 2026-12-23 | F4.10e-C, Claude Code | K-651: skopiować dane tensora indeksu w `gather`, `scatter` i `nll_loss`, gdy wynik śledzi gradient (`_own_argument`). Skopiować samą tablicę do backwardu, a nie podmieniać tensora, bo jego hooki aktywacji nadal mają działać. `cross_entropy` woła `nll_loss`, więc wystarczy jedna kopia. Test: `test_index_array_is_copied` także z tensorem. Koszt w M1–M3 to jedna mała kopia etykiet na krok. Rekomendacja: dołączyć do F4.10g obok pkt 4 (K-650, ten sam mechanizm i podobny wzór testu). | przyjęta (właściciel, 2026-12-23) → F4.10g pkt 5, zrealizowana (2026-12-24) |
| Z-179 | 2026-12-23 | F4.10f-C, Claude Code | Opisać w docstringu `_col2im_batched` (`core/tensor/utils.py:640`) pamięć col2im po F4.10f: suma w układzie (C, …, N) i przestawiony wynik istnieją naraz, czyli ok. 2× obraz, a ponowienie partiami potrzebuje pełnego wyniku i mniejszych tablic jednej partii, więc może się zmieścić także bez zwolnienia pamięci. Bez zmiany działania kodu. Rekomendacja: krótki dopisek przy okazji następnego zadania. Cofanie F4.10f pkt 2 nie ma sensu: pula M2 rośnie o 0,3%, a krok na CPU skraca się o 10%. | przyjęta (właściciel, 2026-12-23) → F4.10g pkt 6, zrealizowana (2026-12-24) |
| Z-180 | 2026-12-24 | F4.10g, Claude Code | Odczyty hosta z warunków na normach w `LAMB` (`w_norm > 0 and u_norm > 0`) i `AdaNorm` (`0 < norm < ema_norm`), osobno dla każdego parametru. Na RTX 4090 przy 200 parametrach to ok. 6,6 z 26 ms i 6,5 z 24 ms, czyli ok. 27% kroku. Można policzyć współczynnik na urządzeniu (`xp.where`) bez odczytu. Zysk będzie mniejszy niż 27%, bo dochodzi kilka małych kerneli. W modelach M1–M3 żaden z tych optymalizatorów nie jest używany. Rekomendacja: odłożyć do F8, razem z innymi optymalizacjami GPU. | przyjęta zgodnie z rekomendacją (właściciel, 2026-12-24) → szkic F8 w PLAN.md |
| Z-181 | 2026-12-24 | F4.10g, Claude Code | Małe zadanie T+N: K-653 (dodać `target` do `_apply_activation_hooks` w `_nll_loss_impl`, xfail już jest) i K-654 (na GPU lista osi w redukcjach i tablica CuPy w `roll`: zamienić na krotkę albo odrzucić z czytelnym błędem, tak samo na CPU i GPU). Nie psuje wyników, więc nie blokuje F4.11. Rekomendacja: rozstrzygnąć w F4.11 i dołączyć do pierwszego zadania F5, które zmienia `ops.py`. | przyjęta zgodnie z rekomendacją (właściciel, 2026-12-24) → F5.1 |
| Z-182 | 2026-12-24 | F4.10g-C, Claude Code | K-655 dołączyć do Z-181 (szkic F5), bo naprawia je to samo co K-654: wspólna zamiana listy albo tablicy osi na krotkę w `_reduction_axis`, przez którą przechodzą wszystkie te redukcje (albo czytelny błąd w forwardzie, tak samo na CPU i GPU). Test według `test_changed_sequence_keeps_the_gradient`, na GPU, `max`, `min` i `norm` z `ord=±inf`, `keepdims=True`, dane z remisami. Uzasadnienie Z-181 w PLAN.md („K-653 i K-654 nie psują wyników ani gradientów”) nie obejmuje K-655. Błąd wymaga listy zamiast krotki, GPU i zmiany listy przed `backward`, a w `lunarlearn/` listy osi trzeba dopiero podać z zewnątrz, więc nie blokuje F4.11. Rekomendacja: przyjąć, dopisać K-655 do szkicu F5 i do listy otwartych K w prompcie F4.11. | przyjęta zgodnie z rekomendacją (właściciel, 2026-12-24) → F5.1 |
| Z-183 | 2026-12-24 | F4.11, Claude Code | Przykład 02 rejestruje CosineAnnealing przez `scheduler_manager.register` bez właściciela, więc `ModelCheckpoint` i `Trainer.state_dict` zgłaszają ValueError. Ustawiać `optimizer.scheduler` przed utworzeniem `Trainer`. | przyjęta (właściciel, 2026-12-24, F4.11) → F5.2 |
| Z-184 | 2026-12-24 | F4.11, Claude Code | Dalsze optymalizacje GPU po pomiarze F4.11. [PLAN] kerneli CUDA zaczyna od kroku Adama jako jednego kernela (optymalizator to ok. 14% kroku M2 i 16% M3), potem LayerNorm i BatchNorm, a im2col i col2im tylko dla dużych jąder. ReLU i softmax jako przykłady dydaktyczne. D-126 najpierw zmierzyć w F7 przy finetuningu, bo M1–M3 nie mają zamrożonych wag. | przyjęta (właściciel, 2026-12-24, F4.11) → szkice F7 i F8 |
| Z-185 | 2026-12-24 | F4.11, Claude Code | Wolne testy CPU uruchamiać przy zmianach rdzenia i `Trainer` oraz w każdym C. K-656 był niewykryty od F4.8a (2026-12-22), bo zadania uruchamiały tylko domyślny zestaw i wolne testy ze swojego zakresu. | przyjęta (właściciel, 2026-12-24, F4.11) → AGENTS.md §7, PLAN.md §5.4 i §5.5 (D-141) |
| Z-186 | 2026-12-24 | F4.11, Claude Code | Domyślny `pytest` trwa 113,7 s przy limicie 120 s, a F5 doda testy. Dodać `pytest-xdist` do extra `dev` i zostawić limit. Zysk do zmierzenia. | przyjęta (właściciel, 2026-12-24, F4.11) → F5.0 (D-141) |
| Z-187 | 2026-12-24 | F4.11, Claude Code | Kontrakt przed T (D-129) ma rozstrzygać także przypadki brzegowe: urządzenie danych, `NaN`, leniwe warstwy, zapis stanu i agregację partii. | przyjęta (właściciel, 2026-12-24, F4.11) → PLAN.md §2 (D-141) |
