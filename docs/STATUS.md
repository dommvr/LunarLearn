# STATUS — stan projektu LunarLearn

> Żywy dokument. **Agent czyta go na początku każdego zadania i aktualizuje na końcu** (AGENTS.md §7).
> Właściciel dopisuje tu decyzje. Szczegółowy plan i prompty: `docs/PLAN.md`.

Ostatnia aktualizacja: 2026-12-20 — F3.27 (punkt kontrolny F3). M2 i M3 potwierdzone, rozpisano F4 (D-123–D-129, K-581–K-593).

---

## 1. Gdzie jesteśmy

| | |
|---|---|
| Gałąź robocza | `rework`. F1.8 scalone z `rework-F1.8` w `e8eaf85`. |
| Punkt powrotu | tag `pre-rework` = commit `d381ff3`, stan `main` sprzed prac. Od F2.9 `main` zawiera `rework` (D-078). Po M3 scalono ponownie na polecenie właściciela: `8a5f45a` (2026-12-18, stan `8f27b83`). Po F3: `f2c9647` (2026-12-20, stan `84ab48d`). |
| Bieżąca faza | **F4 — ekosystem treningu** (F0 zakończona w F0.4, F1 w F1.11 z M0, F2 w F2.9 z M1, F3 w F3.27 z M2 i M3) |
| Następne zadanie | **F4.0** (archiwum F3, Z-130, Codex · medium), potem **F4.1** (testy ścisłego odczytu stanu modułów, Codex · high). |
| Zdalne GPU | RTX 4090 na RunPod przez `scripts/remote_gpu.py`. **Pod tworzy przed zadaniem i zatrzymuje po nim właściciel (D-090).** Agent go nie włącza ani nie zatrzymuje, a przez MCP tylko odczytuje stan i adres (AGENTS.md §4.1). **Zweryfikowane 2026-12-17** (Claude Code) na podzie `a73neha00eocfh` z Network Volume `77rwos9kxi` (EU-RO-1): środowisko zainstalowane na wolumenie (nowy pod nie potrzebuje `setup`), `pytest -m gpu` 4196 passed (1747 s przy pustym cache kerneli; 104 s z cache kerneli na wolumenie, Z-093 zrealizowana), `pytest` 5897 passed, `start`/`status`/`log`/`stop` działają. Skrypt działa w PowerShellu i Git Bash (D-096). F3.27 (2026-12-20, Claude Code): pod `p4rmp0q6ggjqmq` na tym samym wolumenie, `pytest -m gpu` 4521 passed (185,83 s), treningi M2 i M3 przez `start`. Codex: konfiguracja z `docs/REMOTE_GPU.md` §4.2 wykonana, Codex pracuje na podzie (F3.13, potwierdził właściciel 2026-12-18). Zob. „Środowisko zdalnego GPU (D-087, D-088)”. |
| Testy | F3.27, `a82dff3 (clean)`. CPU `pytest` 7556 passed (90,79 s), `slow and not gpu and not network` 83 passed (107,32 s), GTX 1060 `gpu and not slow` 4501 passed (109,22 s), RTX 4090, RunPod, pełne `pytest -m gpu` 4521 passed (185,83 s). Wszędzie 0 failed, 0 xfailed. Ruff 56. F3.26a, `f995548 + uncommitted changes`. CPU `pytest` 7556 passed (100,51 s), GTX 1060 `gpu and not slow` 4501 passed (116,14 s). Trzy pliki razem z `slow` i `gpu` na CPU i GTX 1060 297 passed (24,23 s). Wszędzie 0 failed, 0 xfailed. Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Przegląd F3.26N-C, `cea3c78 + uncommitted changes` (dopisane testy). CPU `pytest` 7488 passed (80,41 s). GTX 1060 `gpu and not slow` 4499 passed (101,09 s). Trzy pliki z zakresu razem z `slow` i `gpu` 227 passed (17,20 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` (zakres z `autocast`) nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). Ruff 56 wcześniejszych zgłoszeń, zmienione testy czyste. F3.26N, `f8c4b97 + uncommitted changes` (kod z `9c27d51`). CPU `pytest` 7481 passed (107,32 s), GTX 1060 `gpu and not slow` 4498 passed (312,45 s). Dodatkowo `slow` z trzech plików 26 passed (10 CPU, 16 GTX 1060, razem 20,99 s). Wszędzie 0 failed i 0 xfailed. Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Pełne `-m gpu` wymaga nowego poda (`j3c526au4kieo1` w MCP `EXITED`, D-090). F3.26, `e573852 + uncommitted changes`. CPU `pytest` 7441 passed, 40 xfailed (99,59 s). GTX 1060 `gpu and not slow` 4488 passed, 10 xfailed (319,25 s). Dodatkowo F3.26 `slow` 8 xfailed na CPU i 16 xfailed na GTX 1060. Wszędzie 0 failed. Ruff 56 wcześniejszych zgłoszeń, trzy pliki testowe czyste. Pełne `-m gpu` wymaga nowego poda (MCP `j3c526au4kieo1` EXITED, D-090). F3.25b, `32cdbe7 + uncommitted changes`. CPU `pytest` 7433 passed (104,81 s), GTX 1060 `gpu and not slow` 4487 passed (339,91 s). W obu 0 failed i 0 xfailed. Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Pełne `-m gpu` wymaga nowego poda (MCP: `j3c526au4kieo1` EXITED, D-090). W zakresie brak slow GPU. Przegląd F3.25a-C, `2d6ff44 + uncommitted changes` (dopisany test). CPU `pytest` 7422 passed (96,12 s), GTX 1060 `gpu and not slow` 4437 passed (120,84 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). W zakresie brak `slow` z `gpu`. Ruff 56 wcześniejszych zgłoszeń, zmieniony test czysty. F3.25a, `2e4e80d + uncommitted changes`. CPU `pytest` 7422 passed (103,95 s), GTX 1060 `gpu and not slow` 4435 passed (342,66 s). Oba 0 failed, 0 xfailed. Ruff 56 wcześniejszych zgłoszeń, zmienione pliki czyste. Pełne `pytest -m gpu` wymaga nowego poda (`j3c526au4kieo1` w MCP `EXITED`, D-090). W zakresie brak slow GPU. Przegląd F3.25N-C, `c95d691 + uncommitted changes` (dopisane testy). CPU `pytest` 7336 passed (94,20 s), GTX 1060 `gpu and not slow` 4388 passed (116,95 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). W zakresie brak `slow` z `gpu`. Ruff 57 wcześniejszych zgłoszeń, zmieniony test czysty. F3.25N, `2fede1f + uncommitted changes`. CPU 7325 passed (112,18 s), GTX 1060 `gpu and not slow` 4387 passed (384,18 s). Po uzupełnieniu KL w kompozycji na GTX 1060 oba pliki F3.25 mają 11 passed (12,55 s). 0 failed, 0 xfailed. Ruff 57 wcześniejszych zgłoszeń. F3.25, `8b23b16 + uncommitted changes`. CPU `pytest` 7264 passed, 61 xfailed (116,39 s). GTX 1060 `gpu and not slow` 4387 passed (410,75 s), po ostatnich zmianach w obu plikach GPU 11 passed. W obu 0 failed. Pełne `-m gpu` wymaga nowego poda (`j3c526au4kieo1` w MCP `EXITED`, D-090), brak slow GPU w zakresie. Ruff 57 wcześniejszych zgłoszeń, zmienione testy czyste. Przegląd F3.24a-C, `1202170 + uncommitted changes` (dopisany test). CPU `pytest` 7193 passed (104,09 s), GTX 1060 `gpu and not slow` 4385 passed (134,05 s). 0 failed, 0 xfailed. Ruff 57 wcześniejszych zgłoszeń, zmieniony test czysty. F3.24a, `7e8f34e + uncommitted changes`. CPU `pytest` 7191 passed (161,74 s), GTX 1060 `gpu and not slow` 4385 passed (196,71 s). W obu 0 failed i 0 xfailed. Ruff 57 wcześniejszych zgłoszeń, pięć zmienionych plików Python czystych. Przegląd F3.24N-C, `447882c + uncommitted changes` (dopisane testy). CPU `pytest` 7144 passed (89,42 s), GTX 1060 `gpu and not slow` 4385 passed (112,04 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). Ruff 57 wcześniejszych zgłoszeń, zmienione testy czyste. F3.24N, `a55123f` CPU 7139 passed (140,66 s). GTX 1060 `01f5a51 + uncommitted changes` 4384 passed (`gpu and not slow`), `a55123f + uncommitted changes` (tylko katalogi pytest) 26 szybkich i 2 slow z zakresu. Łącznie 0 failed i 0 xfailed. Ruff 57 wcześniejszych zgłoszeń w `lunarlearn tests`, zmienione pliki czyste. F3.24, `41ef74e + uncommitted changes`. CPU 7094 passed, 45 xfailed (108,86 s), GTX 1060 `gpu and not slow` 4383 passed, 1 xfailed (391,32 s). W obu 0 failed. Ruff 57 wcześniejszych zgłoszeń, cztery zmienione pliki testów czyste. Przegląd F3.23N-C, `b8e33f3 + uncommitted changes` (dopisane testy). CPU `pytest` 7085 passed (81,88 s), GTX 1060 `gpu and not slow` 4382 passed (100,77 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, schedulery nie mają testów `gpu`. Ruff 57 wcześniejszych problemów, zmieniony test czysty. F3.23N, `5fb4ebc + uncommitted changes` (naprawy z `5f403fc`). CPU `pytest` 7082 passed (126,54 s), GTX 1060 `gpu and not slow` 4382 passed (153,14 s). W obu 0 failed, 0 xfailed. Ruff 57 wcześniejszych zgłoszeń, zmienione pliki czyste. F3.23, CPU 7038 passed, 44 xfailed (111,66 s), GTX 1060 na `083341d (clean)` przed dodaniem testów CPU 4382 passed, 0 xfailed (127,77 s). Wszędzie 0 failed. Ruff 58 wcześniejszych problemów, nowy plik czysty. Przegląd F3.22a-C, `19efb10 + uncommitted changes` (dopisany test). CPU `pytest` 7008 passed (112,42 s), GTX 1060 `gpu and not slow` 4382 passed (132,59 s), CPU `slow` obu plików testów 4 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 58 wcześniejszych problemów, zmieniony test czysty. F3.22a, `b68a8f6 + uncommitted changes`. CPU `pytest` 7007 passed (110,16 s), GTX 1060 `gpu and not slow` 4382 passed (137,59 s), CPU slow w zakresie 4 passed (7,19 s). Wszędzie 0 failed i 0 xfailed. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.22N-C, `a436f1a + uncommitted changes` (dopisane testy). CPU `pytest` 6964 passed (101,32 s), GTX 1060 `gpu and not slow` 4373 passed (118,72 s). 0 failed, 0 xfailed. Oba pliki testów razem ze `slow` na CPU 553 passed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 58 wcześniejszych problemów, zmieniony test czysty. F3.22N, `d497e47 + uncommitted changes` (kod z `8187149`). CPU `pytest` 6960 passed (121,07 s), GTX 1060 `gpu and not slow` 4373 passed (353,09 s), slow CPU w zakresie 4 passed. Wszędzie 0 failed, 0 xfailed. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. F3.22, `cb98207 + uncommitted changes`. CPU 6862 passed, 98 xfailed (98,14 s), GTX 1060 `gpu and not slow` 4346 passed, 27 xfailed (314,54 s). CPU `slow` w zakresie 3 passed, 1 xfailed. Wszędzie 0 failed. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.21a-C, `e86ce64 + uncommitted changes` (dopisany test). CPU `pytest` 6854 passed (84,01 s), GTX 1060 `gpu and not slow` 4346 passed (104,01 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 58 wcześniejszych problemów, zmieniony test czysty. F3.21a, `dcb998c + uncommitted changes`. CPU `pytest` 6853 passed (92,56 s), GTX 1060 `gpu and not slow` 4346 passed (316,75 s, osobny CUPY_CACHE_DIR). 0 failed, 0 xfailed. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.21N-C, `b20dd37 + uncommitted changes` (dopisane testy). CPU `pytest` 6825 passed (80,90 s), GTX 1060 `gpu and not slow` 4328 passed (122,88 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 58 wcześniejszych problemów, zmieniony test czysty. F3.21N, `710c759 + uncommitted changes` (kod z `3682ee5`). CPU `pytest` 6822 passed (102,21 s), GTX 1060 `gpu and not slow` 4328 passed (218,04 s). 0 failed, 0 xfailed. Bez poda, brak slow GPU w zakresie. Ruff 58 wcześniejszych problemów, zmienione pliki czyste. F3.21, `b663e3f + uncommitted changes`. CPU `pytest` 6692 passed, 130 xfailed (150,78 s). GTX 1060 `gpu and not slow` 4314 passed, 14 xfailed (180,88 s). 0 failed. Bez poda, brak slow GPU w zakresie. Ruff 60 wcześniejszych problemów, oba zmienione pliki Python czyste. Przegląd F3.20N-C, `f6d7279 + uncommitted changes` (dopisane testy). CPU `pytest` 6677 passed (96,35 s), GTX 1060 `gpu and not slow` 4314 passed (132,81 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 60 wcześniejszych problemów, zmieniony test czysty. F3.20N, `b5ef2e6 + uncommitted changes` (kod z `db7e63d`). CPU `pytest` 6645 passed (135,99 s), GTX 1060 `gpu and not slow` 4314 passed (400,87 s). 0 failed, 0 xfailed. Ruff 60 wcześniejszych problemów, zmienione pliki czyste. F3.20, `891a5db + uncommitted changes`. CPU `pytest` 6569 passed, 76 xfailed (128,87 s). GTX 1060 `gpu and not slow` 4305 passed, 9 xfailed (383,84 s). 0 failed. Ruff 64 wcześniejsze problemy, oba pliki testowe czyste. Zadanie bez poda, w zakresie brak `slow` z `gpu`. Przegląd F3.19a-C, `d8d314d + uncommitted changes` (dopisany test). CPU `pytest` 6543 passed (78,97 s), GTX 1060 `gpu and not slow` 4297 passed (97,74 s), CPU `slow` ViT i Swin 2 passed (7,65 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 64 wcześniejsze problemy, zmieniony test czysty. F3.19a, `af1f682 + uncommitted changes`. CPU `pytest` 6542 passed (97,06 s), GTX 1060 `gpu and not slow` 4296 passed (273,39 s), CPU `slow` ViT i Swin 2 passed (13,77 s). 0 failed, 0 xfailed. Ruff 64 wcześniejsze problemy, zmienione pliki czyste. Przegląd F3.19N-C, `811561d + uncommitted changes` (dopisany test). CPU `pytest` 6524 passed (77,11 s), GTX 1060 `gpu and not slow` 4290 passed (91,51 s), CPU `slow` F3.19 2 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` (zakres z autocast) nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). W zakresie nie ma testów `slow` z `gpu`. Ruff 64 wcześniejsze problemy, zmieniony test czysty. F3.19N, `8f48810 + uncommitted changes`. CPU `pytest` 6523 passed (111,58 s). GTX 1060 `gpu and not slow` 4289 passed (340,41 s). CPU `slow` F3.19 2 passed (10,82 s). 0 failed, 0 xfailed. Ruff 64 wcześniejsze problemy (było 66), zmienione pliki czyste. F3.19, `77a1d4e + uncommitted changes`. CPU `pytest` 6496 passed, 27 xfailed (93,43 s). GTX 1060 `gpu and not slow` 4274 passed, 15 xfailed (261,08 s). CPU `slow` F3.19 2 xfailed. Łącznie 0 failed. Ruff 66 wcześniejszych problemów, oba nowe pliki czyste. Przegląd F3.18a-C, `21165ac (clean)`. CPU `pytest` 6491 passed (83,03 s), GTX 1060 `gpu and not slow` 4274 passed (95,01 s), CPU `slow` obu plików 2 passed (10,07 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne: zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmienione pliki czyste. F3.18a, `46cc874 + uncommitted changes`. CPU `pytest` 6491 passed (103,92 s), GTX 1060 `gpu and not slow` 4274 passed (123,01 s), CPU `slow` obu plików 2 passed (17,36 s). 0 failed, 0 xfailed. Ruff 66 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.18N-C, `42f803b + uncommitted changes` (dopisane testy). CPU `pytest` 6472 passed (88,90 s), GTX 1060 `gpu and not slow` 4273 passed (117,06 s), CPU `slow` F3.18 2 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` (zadanie dotyczy AMP) nie było uruchomione, bo pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). Nowy test AMP przeszedł na GTX 1060, a w zakresie nie ma testów `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmieniony test czysty. F3.18N, `12d8cb3 (clean)`. CPU przed commitem 6470 passed (117,83 s), GTX 1060 `gpu and not slow` 4271 passed (122,00 s), CPU `slow` F3.18 2 passed. 0 failed, 0 xfailed. Ruff 66 wcześniejszych problemów, zmienione pliki czyste. F3.18, `11d3afd + uncommitted changes`. CPU 6448 passed, 0 failed, 22 xfailed (97,14 s). GTX 1060, `gpu and not slow` 4267 passed, 0 failed, 4 xfailed (313,10 s). CPU `slow` F3.18 1 passed, 1 xfailed. Ruff 66 wcześniejszych problemów, oba nowe pliki czyste. Przegląd F3.17a-C, `cc58ac4 + uncommitted changes` (dopisany test). CPU `pytest` 6437 passed (81,38 s), GTX 1060 `gpu and not slow` 4263 passed (102,42 s), `slow` z `tests/nn/resblocks/` na CPU 1 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmieniony test czysty. F3.17a, `7f08760 + uncommitted changes`. CPU `pytest` 6434 passed (98,99 s), GTX 1060 `gpu and not slow` 4263 passed (122,35 s), CPU `slow` ResBlocków 1 passed. 0 failed, 0 xfailed. Ruff 66 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.17N-C, `14a172d + uncommitted changes` (dopisany test). CPU `pytest` 6313 passed (96,22 s), GTX 1060 `gpu and not slow` 4263 passed (112,82 s), `slow` z `tests/nn/resblocks/` na CPU 1 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmieniony test czysty. F3.17N, `c71cba6 + uncommitted changes` (kod z `5257bef`). CPU `pytest` 6311 passed (103,05 s), GTX 1060 `gpu and not slow` 4263 passed (122,46 s). 0 failed, 0 xfailed. Ruff 66 wcześniejszych zgłoszeń, zmienione pliki czyste. F3.17, `53ae1ac + uncommitted changes`. CPU `pytest` 6257 passed, 54 xfailed (91,89 s), GTX 1060 `gpu and not slow` 4262 passed, 1 xfailed (108,73 s). 0 failed. Ruff 66 wcześniejszych problemów, nowy plik czysty. Pełne `pytest -m gpu` wymaga nowego poda (`j3c526au4kieo1` w MCP `EXITED`, D-090). W zakresie brak `slow` z `gpu`. Przegląd F3.16-C, `73cf3c0 + uncommitted changes` (dopisany test). CPU `pytest` 6217 passed (67,92 s), GTX 1060 `gpu and not slow` 4245 passed (107,47 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 66 wcześniejszych problemów, zmieniony test czysty. F3.16, `eb14d5e + uncommitted changes`. CPU `pytest` 6216 passed (93,94 s), GTX 1060 `gpu and not slow` 4245 passed (297,88 s). 0 failed, 0 xfailed. Oba pliki F3.16 razem 103 passed (90 CPU i 13 GPU). Pełny przebieg GPU wymaga nowego poda, bo `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). W zakresie brak testów slow z gpu. Ruff 66 wcześniejszych problemów (było 67), zmienione pliki czyste. Przegląd F3.15a-C, `94f9eaa + uncommitted changes` (dopisane testy). CPU `pytest` 6151 passed (82,41 s), GTX 1060 `gpu and not slow` 4232 passed (109,85 s), `slow` z `test_recurrent.py` i `test_convlstm.py` na CPU 2 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 67 wcześniejszych problemów, zmienione testy czyste. F3.15a, `2d6cee9 + uncommitted changes`. CPU `pytest` 6145 passed (142,10 s), testy slow obu plików na CPU 2 passed (10,97 s). GTX 1060 `gpu and not slow` 4232 passed (434,50 s). 0 failed, 0 xfailed. Ruff 67 wcześniejszych problemów, zmienione pliki czyste. Przegląd F3.15N-C, `3b1be28 + uncommitted changes` (dopisane testy). CPU `pytest` 6101 passed (98,80 s), GTX 1060 `gpu and not slow` 4226 passed (333,89 s), `slow` z `test_recurrent.py` i `test_convlstm.py` na CPU 2 passed. 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), a w zakresie nie ma testów `slow` z `gpu`. Ruff 67 wcześniejszych problemów, zmienione testy czyste. F3.15N (`6f5fbd4`), CPU 6084 passed (144,90 s), GTX 1060 `gpu and not slow` 4226 passed (310,83 s), 0 failed, 0 xfailed. Ruff 67 wcześniejszych problemów. F3.15, `ea80d84 + uncommitted changes`. CPU `pytest` 6046 passed, 38 xfailed (87,63 s). GTX 1060 `gpu and not slow` 4212 passed, 14 xfailed (114,47 s). 0 failed. Ruff 67 wcześniejszych problemów, nowe pliki czyste. F3.14d, `d1f4ec8 + uncommitted changes`. CPU `pytest` 6024 passed (137,73 s), GTX 1060 `gpu and not slow` 4199 passed (170,33 s), 0 failed, 0 xfailed. Ruff 67 wcześniejszych problemów w `lunarlearn tests`, zmienione pliki czyste. F3.14c, CPU `pytest` 6009 passed, 0 failed, 0 xfailed (110,59 s), `ruff check scripts tests/scripts` bez uwag. Przegląd F3.14b-C, `8d1b28f + uncommitted changes` (dopisany test). CPU 6005 passed (95,24 s). GTX 1060, `gpu and not slow` na `8d1b28f (clean)` 4199 passed (115,74 s), testy GPU z `test_graph_release.py` po dopisaniu 23 passed. Łącznie 0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090), w zakresie brak testów `slow` na GPU. Ruff 67 dotychczasowych problemów w `lunarlearn tests`, 83 w całym repo z przykładami (K-026). |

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
- **K z promptu F3.27.** Zamknięte: K-162, K-169, K-203, K-265, K-270, K-271, K-288, K-332, K-351, K-355 i K-366. K-060 zamknięte dla inicjalizatorów, zoo w F7 (L1).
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

### F3.26a — jednostki wag, inicjalizacja wrappera i stan LSTM

Testy `f995548`, następnie naprawa K-578–K-580. Obie normalizacje rozstrzygają osie wspólną funkcją w `weightnorm.py`.
Iteracja potęgowa pozostała w reparametryzacji. Wrapper deleguje inicjalizację także w CheckpointBlock.
LSTM podaje typ oraz kształt albo długość błędnego stanu. Poziomy modułów bez zmian. Brak nowych K, Q i Z.

Testy przed naprawą (`664c902 + uncommitted changes`, CPU i GTX 1060, trzy pliki ze `slow` i `gpu`) 231 passed, 66 xfailed, 0 failed (18,27 s).
K-578 obejmuje 60 przypadków, K-579 i K-580 po 3. Dwa kroki SGD z natywnymi warstwami torch, dla splotów transponowanych także wzór po filtrach.
Na kopii poza repo z tymczasową poprawką przeszło 77 wybranych przypadków (CPU i GTX 1060, ta sama baza).
Kontrola czułości na tej kopii, CPU, każda zmiana osobno, bez xfail. `test_unit_sgd` wykrył domyślne `dim=0` (16 porażek),
tylko ostatnią oś jednostki (6), oś grup po osi wyjść (6) i g bez jedynek na osiach redukcji (17).
`test_wrapper_initialize` wykrył brak delegacji (2), `test_wrapper_output_shape` brak kopiowania kształtu (1),
`test_lstm_received_state` brak informacji o otrzymanym stanie (3).

### Przegląd F3.26N-C — F3.26 i F3.26N

Sprawdzono `3ce11be` (testy), `9c27d51` (naprawa) i `1f23af4` (STATUS). Naprawy K-015, K-097, K-399, K-400, K-480 i K-575–K-577 są poprawne
i usuwają przyczyny: σ = uᵀMv i W/σ w grafie, iteracja potęgowa na tablicach, jedna normalizacja w `Parameter.to_compute` przed rzutowaniem,
g jako osobny wektor z ustawieniami W, u wczytywane na urządzenie bufora. Bez przypadków specjalnych pod test. Zmiana w `base_layer.py` to dwie linie
po pętli ustawień. Woła `_bind_layer` tylko wtedy, gdy `set_param` zawiera `normalization`, a obiekt ma tę metodę. Innych ustawień nie zmienia.
Diff testów w naprawie zawiera wyłącznie zdjęte markery xfail (definicje `_BROKEN`, `_AXIS`, `_WRAPPER` i `marks=` w `pytest.param`).
Opis commita poprawnie wyprowadza ∇W = (G − ⟨G, Y⟩uvᵀ)/σ i podaje składnik tracony po odłączeniu σ. Uwagi poważne: brak, ale K-578 daje
po cichu zły wynik przy domyślnym użyciu na splotach. Średnie: **K-578** (domyślne `dim` i jednostka splotu grupowego, Q-38), **K-579** (`initialize` wrappera).
Drobne: **K-580** (komunikat o parze LSTM bez otrzymanej wartości). Z-129 (pilna). Dopisano 8 przypadków (D-076).

- **Torch, losowe warstwy** (pkt 1, sonda poza repo, `cea3c78 (clean)`). `Dense` z `transpose_weight` i bez oraz `Conv1D`–`Conv3D` z groups 1 i 2, losowe C, F, k,
  stride, padding i `n_iter` 1–3. `WeightNorm` i `SpectralNorm` przez `set_param` oraz wrapper, po 4 seedy, razem 48 przypadków. Wyrocznia: torch `weight_norm`
  i `spectral_norm` na wadze w układzie kontraktu F3.26 (oś `dim` na początek, SpectralNorm na Mᵀ jak w testach). Po każdym z 20 kroków SGD z MSE
  zgodne wynik, strata, gradienty x, b, W i g, u oraz nowe wagi: CPU float64 48/48 do 1e-9, GTX 1060 float32 48/48 do 2e-4. Wrapper na `Conv2DTranspose`
  (G = 1 i 2, 300 iteracji) zgodny z natywnym `torch.nn.ConvTranspose2d` + `spectral_norm` do 9e-16.
- **Jednostka splotu** (K-578, sonda CPU). Waga `ConvND` ma oś grup także przy groups = 1. Domyślne `dim=0` z `set_param` daje dla `Conv2D(4, (3, 3))`
  u długości 1 i σ = ‖W‖_F = 1,917 zamiast największej wartości osobliwej 1,307. `WeightNorm` daje jedną skalę (1, 1, 1, 1, 1) zamiast czterech. Przy `dim=1`
  i groups = 2 filtr o w obu grupach dzieli g i wiersz macierzy. Natywny torch `Conv2d(groups=2)` ma g (4, 1, 1, 1) wobec (1, 2, 1, 1, 1), a σ 1,602 wobec 1,728.
  Kontrakt F3.26 pkt 3 („(out, reszta)”) tak to określał, więc to nie błąd naprawy. Regularyzator `SpectralNorm` dzieli jednak tę samą wagę na (G·out, reszta) (D-120).
- **Zanik, `frozen`, stan, współdzielenie** (pkt 2). `WeightNorm` z `SGD` i zanikiem 0,3 przez 10 kroków zgodny z torch `SGD(weight_decay=0.3)` na g i v do 4e-16.
  `frozen` z `set_param` w obu kolejnościach i `freeze()` zamrażają g. Krok SGD zostawia W i g, a zmienia b. Bezpośrednie `W.frozen = True` po utworzeniu g
  już go nie zmienia: ustawienia g są kopią z chwili podpięcia. `set_param` po `initialize` w ogóle nie działa (wcześniejsze zachowanie, bez K).
  `state_dict` do nowej leniwej warstwy zachowuje u, a `eval()` po wczytaniu go nie zmienia. Waga współdzielona przez dwie warstwy daje W i g w `parameters()` raz.
  SpectralNorm pyta wtedy o tryb tylko warstwy, która podpięła normalizację.
- **u w `no_grad` i `eval()`, dwa forwardy** (pkt 3). u zostaje w `no_grad()` w treningu, w `eval()` z grafem i w `eval()` + `no_grad()`, przez `set_param` i przez
  wrapper. Zmienia się dopiero w forwardzie treningowym z gradientem. Dwa wywołania `Dense(4)` w jednym grafie: wynik i gradient W jak w torch, dla WeightNorm
  do 4e-16, dla SpectralNorm do 1,3e-15. `checkpoint` z SpectralNorm zmienia u raz (forward w `no_grad`, przeliczenie w backward), a gradient jest taki sam
  jak bez niego. W `eval()` σ różni się od torch, który bierze zapisane u i v bez iteracji, a LunarLearn robi `n_iter` tymczasowych kroków od u.
  Po 3 krokach wyszło 1,3769923 wobec 1,3769450 w torch, przy prawdziwej wartości 1,3769933. Oba wyniki są deterministyczne, kontrakt mówi tylko o u, więc bez K.
- **`skip_grad`** (pkt 4). W pakiecie, testach i przykładach zostało tylko `self.skip_grad = False` w `core/tensor/tensor.py:182`. Usunięcie jest już
  w Z-128 (przyjęta, pierwsze zadanie F4 zmieniające `tensor.py`), więc bez nowego wpisu.
- **K-480** (pkt 5). Komunikat o złym kształcie jest jasny: `initial_state h has shape (3, 5), but the input needs (3, 4); provide a matching initial_state`,
  a dla stanu zapisanego `stored state c …; call reset_state() …`. Komunikat o parze nie podaje otrzymanej wartości, czyli typu albo długości (K-580). RNN i GRU
  bez zmian: dotychczasowe testy F3.15–F3.15a przechodzą, `name=None` daje stary komunikat.
- **K-575–K-577** (pkt 6). Wczytanie u CPU → GPU → CPU obejmuje `test_load_across_devices` (GTX 1060). Mutacja `backend.xp.asarray` daje porażkę.
  SpectralNorm z `set_param` zostawia u po `eval()` z grafem (`test_power_iteration_train_eval`). Wrapper na gotowej warstwie wiąże ją osobno
  (`nn/layers/spectralnorm.py:38–41`), czego nic nie sprawdzało (dopisany test). g ma `frozen`, `decay_exempt` i `lr_scale` W, a krok optymalizatora
  przy zamrożonej W nie zmienia skali (dopisany test).
- **Wrapper a `initialize`** (K-579). `SpectralNorm.initialize(weight)` przyjmuje `Parameter`, a nie kształt wejścia jak `BaseLayer.initialize`.
  `SpectralNorm(Dense(3)).initialize((4,))` i `CheckpointBlock(SpectralNorm(Dense(3))).initialize((4,))` zgłaszają `AttributeError: 'tuple' object has no attribute 'shape'`.
  Leniwy forward działa, także w `CheckpointBlock`.
- **Kontrola czułości** (kopia `cea3c78` poza repo z dopisanymi testami, trzy pliki z zakresu, CPU bez `gpu` i GTX 1060 z `gpu` razem ze `slow`, każda zmiana osobno).
  Z promptu T: norma po `dim` (7 CPU, 9 GPU), σ bez gradientu (13 i 15), u zmieniane w `eval` (2), Mᵀ zamiast M w σ (31), spłaszczenie bez przestawienia osi (7),
  podwójny forward we wrapperze (9), LSTM bez kontroli pary (4), komunikat bez nazwy h (1), c nazwane h (1). Własne: u zmieniane w `no_grad` (2, tylko dopisany test),
  `_bind_layer` WeightNorm bez dziedziczenia (1, tylko dopisany test), g bez `frozen` (3), g bez `lr_scale` (1), brak `epsilon` w WeightNorm (1), brak powiązania
  w `base_layer` (3), g bez `unit_axes=()` (3), wczytanie g z dzieleniem gradientu (1), u przez `backend.xp` (1 na GPU).
  **Niewykryte przed dopisaniem:** u zmieniane w `no_grad`, `_bind_layer` bez dziedziczenia, wrapper na gotowej warstwie bez powiązania (eval zmieniał u)
  i normalizacja liczona po rzutowaniu na float16 (testy AMP mają tolerancję 5e-3). Wszystkie wykrywają dopisane testy. Mutant równoważny: wspólny bufor u
  jako stała σ (`left.T` kopiuje u w chwili forwardu).
- **Dopisane testy.** `tests/nn/normalization/test_reparametrization.py`: `test_two_forwards_one_graph` (WeightNorm i SpectralNorm, dwa wywołania w jednym grafie
  względem torch), `test_frozen_weight_keeps_scale` (obie kolejności `set_param`, krok SGD), `test_no_grad_keeps_u` (`set_param` i wrapper),
  `test_autocast_master_precision` (`gpu`: σ ≈ 3e4·√64 poza zakresem float16, wynik float16 jak w torch). `tests/nn/layers/test_spectralnorm.py`:
  `test_wrapped_initialized_power_iteration` (wrapper na gotowej warstwie, trening i ewaluacja).
- **Drobne bez K.** (1) Komentarze w testach o K-097 i K-400 (`test_reparametrization.py:22–23, 260, 267`, `test_spectralnorm.py:88`) są nieaktualne
  po zdjęciu xfail. Agent N nie mógł ich zmienić, posprząta je następne T w tych plikach. (2) `SpectralNorm(param)` podpięty ręcznie, bez warstwy, nie zna trybu
  i zmienia u przy każdym forwardzie z gradientem. Docstring mówi ogólnie, że ewaluacja nie zmienia u. (3) Nowa opcja `dim=None` w `SpectralNorm`
  i zniknięcie `v` z `WeightNorm` (K-399) zmieniają publiczne API bez wpisu D. Przy rozstrzygnięciu Q-38 warto to zapisać razem.
- Sondy z `cea3c78 (clean)`, GTX 1060. Nowe K-578–K-580, Q-38 (→ D-122), Z-129 (przyjęta → F3.26a).

### F3.26N — naprawa normalizacji wag i walidacji stanu LSTM (`9c27d51`)

Wszystkie 83 przypadki F3.26 przeszły razem na CPU i GTX 1060 (`9c27d51 + uncommitted changes`, zmieniony tylko STATUS.md, 12,31 s).
W testach usunięto oznaczenia xfail dla 74 przypadków. Bez nowych K, decyzji i pytań. Z-127 zrealizowana, Z-128 przyjęta (szkic F4 i prompt F3.27).

- K-097, K-399, K-577. W jest kierunkiem. Skala g ma `unit_axes=()`, a jej stan i gradient wczytuje `Parameter.load_state_dict`.
  Na kopii po odblokowaniu K-097 g miało (False, False, 1.0) przy W z (True, True, 0.25). Po naprawie g dziedziczy
  `frozen`, `decay_exempt` i `lr_scale`, również gdy `normalization` podano jako pierwsze w `set_param`. W obu kolejnościach
  krok SGD przy niezerowym gradiencie g zostawił W i g bez zmian, a bias zmienił o 0,2.
- K-015, K-400, K-576. Wrapper podpina tę samą normalizację do leniwej lub gotowej W. Iteracja na tablicach
  używa macierzy (out, reszta). W grafie pozostają σ = uᵀWv i W/σ. `Parameter.to_compute` stosuje normalizację
  w precyzji wag głównych przed rzutowaniem. Po odsłonięciu K-097 na kopii `Dense.eval()` zmieniało u o maks. 0,5103.
  Po naprawie u pozostaje identyczne w `eval()` z grafem i w `no_grad()`. Dwa wywołania przed jednym `backward()`
  dały maksymalny błąd gradientu W względem wzoru 1,42e-14 bez wrappera i 7,11e-15 z wrapperem (CPU float64).
- K-575. Dodatkowa próba obu normalizacji (GTX 1060, `f8c4b97 + uncommitted changes`) potwierdziła odtworzenie
  stanu CPU ↔ GPU również z aktywnym backendem źródła, w tym zerowanie wcześniejszego gradientu przez zapisane `None`.
- K-480. LSTM sprawdza parę (h, c) przed rozpakowaniem. Błąd kształtu wskazuje h lub c oraz kształt zastany i oczekiwany.
  RNN i GRU nadal przyjmują jeden tensor. Poza zakresem pozostają K-305, K-328, K-447 i K-471 (odczyt stanu, F4).

### F3.26 — testy normalizacji wag i stanu początkowego LSTM (T)

Dodano 83 przypadki. Bez zmian w bibliotece, wcześniejszych testach i poziomach modułów.
Wyniki poniżej obejmują `slow` i GPU (GTX 1060, `e573852 + uncommitted changes`). Pierwsze błędy
w ścisłych xfail to K-097 (36), K-400 (31), K-480 (6) i K-575 (1). Brak nowych decyzji i pytań.

| Zakres | passed | xfailed | K, także zasłonięte |
|---|---:|---:|---|
| WeightNorm | 0 | 25 | K-097, K-399, K-577 |
| SpectralNorm na parametrze | 3 | 24 | K-097, K-015, K-400, K-575, K-576 |
| SpectralNorm jako warstwa | 2 | 19 | K-400, po delegacji także problemy reparametryzacji |
| LSTM | 0 | 6 | K-480 |
| RNN i GRU | 4 | 0 | — |

- PyTorch CPU, te same wagi i gradienty wejścia, wag oraz biasu. Dla WeightNorm skala g po sprawdzeniu
  inicjalizacji jest mnożona przez różne współczynniki, w tym ujemny. Dla splotu grupa i numer filtra
  są osobnymi osiami do chwili wywołania `conv2d`. SpectralNorm widzi macierz M = (out, reszta).
  PyTorch 2.15 aktualizuje najpierw lewy wektor, więc test przekazuje Mᵀ i zapisuje początkowe u
  jako prawy wektor torch. Każdy odczyt wagi torch wykonuje dokładnie jedną serię iteracji.
  Różnice centralne dla ⟨G, W/(uᵀWv)⟩ trzymają oba wektory stałe. Sprawdzono także SVD dla 1 i 2 grup.
- Pięć kroków SGD z MSE na zmiennych kształtach, po każdym porównanie wyniku, straty, gradientów i nowych wag.
  CPU float64 względem torch float64, GPU float32 i GPU autocast względem torch float32. Stan ładowany leniwie i bezpośrednio
  do zainicjalizowanych warstw, żeby dodatkowa kopia odroczonego stanu nie zasłoniła aliasu gradientu.
- Na kopii pakietu poza repo z tymczasowymi poprawkami wszystkie 83 przypadki przeszły z `--runxfail`
  (CPU i GTX 1060, `e573852 + uncommitted changes`, osobny cache CuPy). Kopia przekazywała właściciela
  normalizacji w `BaseLayer._apply_param_settings` na potrzeby sprawdzenia `eval()` (Z-127).
- Kontrola czułości na tej kopii, każde uszkodzenie osobno. Redukcja po `dim` → `test_forward_backward`
  (3 układy WeightNorm). Odłączenie σ oraz zamiana u z v → `test_spectral_gradient` (2×2 i 2×3,
  dla zamiany przy 2×2 błąd wartości do 0,829). Aktualizacja u w ewaluacji → `test_power_iteration_train_eval`
  i `test_wrapped_power_iteration`. Spłaszczenie bez przeniesienia osi out → `test_conv_singular_value[2]`
  (72/72 elementy błędne, dla jednej grupy błąd niewidoczny). Podwójne wywołanie → `test_one_forward`
  (4 przypadki). Rozpakowanie bez kontroli pary → `test_lstm_requires_pair` (4). Brak nazwy h/c →
  `test_lstm_names_bad_state` (2). Dodatkowo współdzielenie gradientu g → `test_independent_loads`,
  wczytywanie u przez `xp.array` → `test_load_across_devices` (GTX 1060, ta sama wersja kopii).

### F3.25b — naprawa

Zamknięte K-570–K-573. D-121 opisuje zmiany zachowania. Wszystkie 61 nowych przypadków przechodzi.
`BaseRegularizer.__init_subclass__` dekoruje tylko nowe implementacje `loss` przez `amp._suspend_casting()`.
Dotyczy też metod `loss` z D-008 i K-398, wyłącznie w zakresie precyzji. Metody `__call__` bez zmian.
Sonda CPU dla KL przy backendzie float32 potwierdza wynik float32 dla float16 i float32 oraz float64 dla float64,
gradienty obu statystyk wracają w dtype wejść. Zapis całych kar złożonych to osobny problem K-574 i Z-126.
Poziom L2 bez zmian. Bez nowych Q.

### F3.25b — testy (`32cdbe7`)

Na `8937bb9 + uncommitted changes` (CPU i GTX 1060) cały `test_regularizers.py` bez slow ma 255 passed, 47 xfailed, 0 failed.
Nowe przypadki przed naprawą (14 passed, 47 strict xfailed):
- K-570, `test_penalty_switch_precision` 7 xfailed (wynik float64), `test_strength_state` 6 passed dla klas przechowujących λ.
- K-571, `test_half_latent_statistics` 12 xfailed. Torch float64 dostaje rzeczywiste wyjścia float16 Dense. Dla λ = 1e-4 gradient uwzględnia
  zaokrąglenie do float16, dla 1e-8 sprawdzamy tylko wartość. Wywołanie bezpośrednie w autocast wymaga też K-573.
- K-572, `test_unmarked_units` i `test_unmarked_max_norm` 8 passed, 3 xfailed (wektor w GroupLasso, Orthogonal i domyślnym MaxNorm).
- K-573, `test_direct_autocast_penalty` 24 xfailed i `test_loss_exception_restores_autocast` 1 xfailed (rzutowanie aktywne wewnątrz funkcji).
- Kontrola czułości na kopii poza repo (CPU i GTX 1060, `8937bb9 + uncommitted changes` z tymczasową naprawą, 61 passed).
  Osobno przywrócono λ jako tablicę w L1 (switch_precision 3 porażki), pominięto promocję KL (half_latent_statistics 12),
  przywrócono oś 0 wektora (unmarked 3), pominięto ochronę L2.loss (direct_autocast_penalty 3) i odtwarzanie stanu
  po wyjątku (loss_exception_restores_autocast 1). Bez nowych K, Q i Z.

### Przegląd F3.25a-C — F3.25a

Sprawdzono `2e4e80d` (testy) i `2d6ff44` (naprawa). Naprawy K-567–K-569 są poprawne i usuwają przyczyny: wspólny `_unit_matrix` przestawia osie jednostki
na początek (D-110, D-120), `MaxNorm` liczy próg na urządzeniu i w dtype wagi, a `__call__` wyłącza rzutowanie raz dla całej kary, kompozytu i KL. Bez przypadków
specjalnych pod test. Zakres zgodny z promptem: zmienione tylko pliki `nn/regularizers/` z listy i STATUS.md. Zmianę domyślnej osi `MaxNorm` opisuje D-120.
Opisy commitów poprawnie podają przyczyny, choć krótko (bez wzoru jednostki). Uwag poważnych brak. Drobne: **K-570** (λ jako tablica `backend.DTYPE`
z konstruktora), **K-571** (KL na statystykach float16, wcześniejsze), **K-572** (docstring domyślnej osi `MaxNorm` i wektor bez oznaczenia), Q-37 (rozstrzygnięte w D-121), Z-125 (przyjęta, F3.25b).
Dopisany jeden test.

- **Diff testów w naprawie** (`git show 2d6ff44 -- tests/`). Wyłącznie zdjęte markery xfail (także w `pytest.param`, który został bez `marks`).
- **Warstwy z torch** (pkt 1, sonda poza repo, `2d6ff44 (clean)`). `Conv1D`–`Conv3D` i `Conv1DTranspose`–`Conv3DTranspose` z groups 1, 2 i 4 oraz `Dense`
  z `transpose_weight` i bez, losowe C, F, k i rozmiar, trzy seedy. Układ wyroczni sprawdzony forwardem warstwy względem `F.conv*` i `F.conv_transpose*`
  z `w.flatten(0, 1)`. GroupLasso, Orthogonal, NuclearNorm, SpectralNorm (`n_iter=64`), L1 i L2 przez `loss(W)` i na modelu: CPU float64 do 2,5e-9 (SpectralNorm,
  iteracja potęgowa), reszta do 1e-9; GTX 1060 float32 do 2,7e-7 (po 720 przypadków). Domyślny `MaxNorm` na tych samych wagach jak `w / max(1, ‖w‖/c)` po jednostce:
  CPU 1e-12, GTX 1060 1e-5 (po 60). Trening 10 kroków w `Trainer`: Conv2D (groups 1 i 2, padding 1), ReLU, Flatten, Dense z biasami, SGD, akumulacja 1 i 2,
  GroupLasso + MaxNorm, normy startowe powyżej progu. Wagi i biasy zgodne z pętlą torch (kara na obu W, rzut po kroku): CPU 1e-10, GTX 1060 float32 1e-5.
  AMP 3e-3 w 3 z 4 wariantów. W wariancie groups 1 i akumulacji 1 różnica 0,014–0,02 jest taka sama przy λ = 0 (szum float16 w splocie z ReLU), więc bez K.
- **Wagi rekurencyjne i wektory** (pkt 2). `RNN`, `LSTM`, `GRU` i `MultiHeadAttention` (`unit_axes=(1,)`): lokalny GroupLasso i MaxNorm na W.T, zgodne z torch
  do 1e-12. `LayerNorm`, `RMSNorm`, `BatchNorm2D` i `GroupNorm` (`unit_axes=()`): jedna grupa i norma całego tensora. Zgodne z D-110, D-111 i D-120.
  W warstwach bez oznaczenia są tylko parametry co najmniej 2D (`Embedding.W`, tokeny klas, pozycje, tablice biasów attention), oś 0 to dla nich wiersz.
- **Urządzenie i `autocast`** (pkt 3, GTX 1060). `MaxNorm` utworzony w float64 na CPU rzutuje po `use_gpu` i `set_dtype("float32")` wagi Dense i Conv2D
  (domyślna oś, `axis=1` i `(1,)`): wynik jak w torch, wagi zostają CuPy float32. Pozostałe kary dają wtedy poprawną wartość i gradient float32, ale L1, L2,
  ElasticNet, Orthogonal, NuclearNorm, SpectralNorm i kompozyt zwracają wartość float64 (K-570). Wywołanie na modelu w `autocast` przy λ = 1e-4, 1e-6 i 1e-8
  dla L1, L2, ElasticNet, GroupLasso, Orthogonal, NuclearNorm, SpectralNorm i L1 + (L2 + GroupLasso): wynik float32, błąd względny wartości i gradientu
  do 4,5e-7. `loss(W)` wprost w `autocast` zostaje w float16 (udokumentowane w docstringach): λ = 1e-6 do 34% (SpectralNorm), λ = 1e-8 100%.
  KL na `mu`, `logvar` z forwardu `Dense` w `autocast` (float16) wychodzi w float16 w `autocast` i poza nim: λ = 1e-4 8e-4, λ = 1e-8 100%. Tak samo
  na `2e4e80d` przed naprawą, więc to nie regresja (K-571).
- **Kontrola czułości** (kopia `2d6ff44` poza repo, cały `test_regularizers.py` CPU i GTX 1060, każda zmiana osobno). Wykryte: reshape po osi 0 (69 porażek),
  oś jednostki zamiast osi redukcji w MaxNorm (4), pominięta oś grup (34), C/G zamiast F/G w transponowanej (17), próg jako tablica z konstruktora (1),
  brak `_suspend_casting` (21), brak transpozycji w `_unit_matrix` (24), `()` traktowane jak `(0,)` (2), kompozyt omijający `__call__` bazy (3),
  `if self.axis` zamiast `is not None` (1), liczba wierszy z pierwszej osi jednostki (64). **Niewykryte:** sam `InformationBottleneck` z `__call__`
  bez `_suspend_casting` (test `autocast` sprawdzał KL tylko w kompozycie). Wykrywa go dopisany test (2 porażki). Mutant równoważny: próg bez dtype wagi
  (skala float64 zapisana do wag float32).
- **Dopisany test** (`tests/nn/regularizers/test_regularizers.py`). `test_autocast_information_bottleneck` (`gpu`, λ = 1e-4 i 1e-8): sam IB w `autocast`,
  wynik float32, wartość i gradienty `mu`, `logvar` w jednostkach λ jak w torch float64.
- **Drobne.** (1) Prompt pozwalał ograniczyć naprawę do `__call__`, jeśli `loss(param)` wymagałby zmiany w każdej klasie. Jedno miejsce wystarczy
  (np. `__init_subclass__` w `BaseRegularizer` owijający `loss` w `_suspend_casting`), ale docstringi to opisują, więc bez K. Docstringi L1, L2 i ElasticNet
  (poza zakresem naprawy) tego nie mówią. (2) Orthogonal na splocie liczy teraz macierz Grama reszty (C/G·k²)², a nie filtrów (F²). To wynika ze wzoru
  WᵀW z F3.25 i z D-120, a nie z tej zmiany.
- Sondy z `2d6ff44 (clean)`. Testy i ruff jak w §1. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090).
  Nowe K-570–K-573 (K-573 wydzielone z uwagi drobnej (1) przy przyjęciu Z-125), Q-37, Z-125.

### F3.25a — jednostki wag, urządzenie i precyzja kar

- N, bez zmian w warstwach, Parameter, optymalizatorach i Trainer. K-567, wspólny widok macierzowy według D-120 i domyślne
  `MaxNorm(axis=None)`. K-568, próg liczbowy zamieniany na tablicę urządzenia i typu wagi przy projekcji.
  K-569, `BaseRegularizer.__call__` wyłącza rzutowanie na czas liczenia całej kary, również kompozytu i KL.
  Bezpośrednie `loss(...)` pozostaje w kontekście wywołującego, bo podklasy definiują własne metody, w tym L1, L2 i ElasticNet poza zakresem.
  Sonda GTX 1060 (`2e4e80d + uncommitted changes`) potwierdziła wartość i oba gradienty KL dla parametrów mu i logvar
  przy λ = 1e-8 osobno i w kompozycie oraz przywrócenie autocast po wyjątku. Bez nowych K, Q ani Z.
- T (`2e4e80d`), `7b5c749 + uncommitted changes`, CPU i GTX 1060. Cały `test_regularizers.py` 145 passed, 94 xfailed, 0 failed.
  K-567 obejmuje 68 porównań z torch na warstwach, trzy rzuty po SGD w Trainer i lokalny GroupLasso dla wektora.
  K-568 to MaxNorm utworzony na CPU, K-569 to 21 kar w autocast. Bez autocast wszystkie 21 przechodzi.
- Kopia poza repo z tymczasową poprawką, ta sama wersja i urządzenia, `--runxfail` 239 passed.
  Kontrola czułości osobno. `test_layer_units` wykrył reshape po osi 0 (16 porażek Conv1D), pominięcie grupy (8 Conv2D)
  i zamianę C/G z F/G (16 Conv2DTranspose). `test_default_max_norm_step` wykrył redukcję po osiach jednostki (3),
  `test_max_norm_switch_device` próg jako tablicę z konstruktora (1), a `test_autocast_penalty` kopię float16 (21).

### Przegląd F3.25N-C — F3.25 i F3.25N

Sprawdzono `dcc7320` (testy) oraz `452c213` i `c95d691` (naprawa, dokumentacja). Naprawy K-298, K-395–K-397, K-482 i K-564–K-566 są poprawne
dla wag `Dense` i gołych `Parameter`. Usuwają przyczyny, bez przypadków specjalnych pod test. Zakres zgodny z promptem F3.25N, w `trainer.py` dodano tylko wywołanie rzutowania.
Zmianę konstruktora `GroupLasso` opisuje D-119. Opisy commitów poprawnie wyjaśniają przyczyny, dla K-565 podają kryterium biasu.
**Uwagi poważne: K-567** (kary po osi 0 i `MaxNorm(axis=0)` na prawdziwych wagach `Conv*`, w których oś 0 to grupy) oraz **Q-36** (domyślna oś `MaxNorm`
przy układzie (out, in) w `Dense`, rozstrzygnięte w D-120). Mniej poważne: **K-568** (`MaxNorm` po zmianie urządzenia) i **K-569** (kara w `autocast` w float16). Z-124 (pilna).
Dopisane siedem testów (12 przypadków).

- **Diff testów w F3.25N** (`git show 452c213 -- tests/`). Wyłącznie zdjęte markery xfail (także w `pytest.param`) i dwie zmienne, które je przechowywały.
- **Losowe kształty z torch** (pkt 1, sonda poza repo, `c95d691 (clean)`). L1, L2, ElasticNet, Orthogonal, NuclearNorm, GroupLasso i L1 + (L2 + GroupLasso),
  kształty (5, 7), (7, 5), (3, 4, 2, 2), (4, 2, 3, 3), (1, 6), (6, 1, 1, 1), trzy seedy, `loss(param)` i wywołanie na modelu. Wartość i gradient zgodne:
  CPU float64 do 1e-10, GTX 1060 float32 do 2e-5 (po 252 przypadki). Trening 10 kroków w `Trainer` (Dense, ReLU, Dense z biasami, SGD, akumulacja 1 i 2)
  z L2, ElasticNet, GroupLasso, L1 + Orthogonal, `MaxNorm(axis=1)` oraz L2 + MaxNorm. Wagi i biasy zgodne z pętlą torch (kara tylko na W, rzut po kroku):
  CPU 1e-10, GTX 1060 float32 1e-5, AMP 3e-3 (po 12 przypadków).
- **MaxNorm** (pkt 2). Po kroku odrzuconym przez przepełnienie AMP (skala 2^100, GTX 1060) i przez NaN przy `nan_inf_policy="skip"` (CPU) wagi bez zmian.
  Globalny MaxNorm pomija bias i wagi z `decay_exempt` parametru albo warstwy. Lokalny MaxNorm warstwy rzutuje także je. Waga wspólna jest rzutowana raz
  (jeden wpis w `named_parameters`), kompozyt z MaxNorm rzutuje. Utworzony przed `use_gpu` zgłasza błąd na wagach GPU (K-568). Na prawdziwej warstwie
  `Conv2D` domyślna oś 0 przycina pojedyncze elementy (K-567).
- **Precyzja w `autocast`** (pkt 3). `Trainer` dodaje karę poza `autocast` (`trainer.py:206–208`), więc liczy ją w dtype wag głównych. Trening AMP jak wyżej.
  Kara wywołana wewnątrz `autocast` (GTX 1060, float32, wagi ~0,05, (16, 8)) wychodzi w float16 (K-569). Błąd względny wartości i gradientu:
  λ = 1e-4: do 1,4e-3, λ = 1e-6: 0,3–12%, λ = 1e-8: 100% (zero). Torch w `autocast` liczy tę samą karę w float32.
- **K-482** (pkt 4). Wszystkie dziewięć granic z D-100 zgłasza `ValueError` w formie `Expected eps > 0, got nan` (nazwa, zakres, wartość), także dla NaN.
  `gamma = 0`, `smooth = 0` i Triplet `eps = 0` działają (testy F3.25). Drobne: komunikat nie podaje klasy (`eps` w czterech stratach).
  `Huber(delta=inf)` i `Focal(gamma=inf)` przechodzą. D-100 tego nie obejmuje, więc bez K.
- **K-564–K-566** (pkt 5, sonda). Kara lokalna warstwy, parametru i obu naraz liczona raz w kompozytach z dwoma i trzema składnikami, z zagnieżdżeniem
  przez konstruktor i `+`, w obu `combine_mode` (24 przypadki). W override parametr ma pierwszeństwo przed warstwą. Bias i `decay_exempt` poza karą globalną
  także w kompozycie L1 + L2 + GroupLasso. Reguła biasu sprawdzona na `Dense`, `Conv2D`, `Conv2DTranspose`, `RNN`, `LSTM`, `GRU`, `LayerNorm`, `BatchNorm1D`,
  `GroupNorm`, `FeedForward` i `ConvLSTM`. Wszystkie biasy są pominięte, wszystkie wagi objęte. O wadze wspólnej z `decay_exempt` tylko w jednej z dwóch warstw decyduje
  pierwszy właściciel w kolejności modelu. Tak samo działa `_get_weight_decay`, więc bez K. `InformationBottleneck` na modelu i w kompozycie
  L2 + (IB + GroupLasso) z lokalnym L1: wartość i gradienty W, mu i logvar zgodne z torch w obu trybach. `SharpnessAware` liczy karę z tablic `grad`
  bez grafu, docstring mówi, że różniczkowanie nie jest wspierane (D-008).
- **Kontrola czułości** (kopia `c95d691` poza repo, oba pliki testów z zakresu, każda zmiana osobno). Wykryte już przez testy F3.25: rzut przez przypisanie
  nowej tablicy, +1e-8 w normie MaxNorm, `eps=1e-8` w normie GroupLasso, zły znak logvar w KL, Triplet `eps > 0`, Focal `alpha >= 0`, KL `eps <= 0.5`.
  **Niewykryte przez testy F3.25:** pominięcie `decay_exempt` warstwy, rozpoznawanie biasu tylko przez `layer.b`, pominięcie `frozen` warstwy,
  w override warstwa przed parametrem, rzut obejmujący bias i wagi wyłączone, kompozyt bez `project`, kompozyt bez członu KL, KL w `CompositeRegularizer.loss`,
  rzut po odrzuconym kroku. Wszystkie wykrywają dopisane testy. Mutant równoważny: `>=` zamiast `>` w MaxNorm (przy normie równej progowi skala wynosi 1).
- **Dopisane testy** (`tests/nn/regularizers/test_regularizers.py`). `test_layer_exclusion` (`decay_exempt` i `frozen` warstwy), `test_recurrent_biases`
  (RNN, LSTM, GRU, nazwy wag bramek), `test_local_precedence_nested` (parametr i warstwa naraz w zagnieżdżonym kompozycie, oba tryby),
  `test_max_norm_composite_scope` (L1 + MaxNorm w `Trainer`: rzut tylko wagi globalnej, bias i warstwa wyłączona z krokiem SGD z torch),
  `test_max_norm_after_skipped_step` (CPU, NaN), `test_max_norm_after_amp_overflow` (`gpu`), `test_information_bottleneck_in_composite` (oba tryby).
- **Drobne.** (1) Sam `InformationBottleneck` jako kara globalna pomija lokalne kary warstw nawet w trybie additive, a w kompozycie je dolicza.
  Docstring mówi tylko, że KL nie zależy od kar lokalnych. (2) `InformationBottleneck` jako regularyzator warstwy lub parametru kończy się
  `TypeError: loss() missing ... 'logvar'` zamiast czytelnego błędu. (3) Bez kary globalnej w `Trainer` (`trainer.py:115,207`) lokalne regularyzatory
  i MaxNorm warstw nie działają, czego nie mówi docstring `regularization`. To zachowanie było już przed F3.25. (4) `relative_bias_table` i `rel_bias` (Swin) są objęte karą globalną,
  zgodnie z obecną regułą biasu. (5) `test_penalty` sprawdza 4D na gołym `Parameter` w układzie torch, dlatego nie wykrył K-567.
- Sondy z `c95d691 (clean)`. CPU `pytest` `c95d691 + uncommitted changes` 7336 passed (94,20 s), GTX 1060 `gpu and not slow` 4388 passed (116,95 s).
  0 failed, 0 xfailed. Pełne `pytest -m gpu` nie było uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). Ruff 57 wcześniejszych zgłoszeń,
  zmieniony test czysty. Nowe K-567–K-569, Q-36, Z-124 (pilna).

### F3.25N — regularyzatory wag i konstruktory strat (N)

Kod `452c213`. Wszystkie 61 przypadków z xfail w F3.25 przechodzi. W testach usunięto tylko oznaczenia xfail.

- K-298 i K-564. L2 (także w ElasticNet) i KL używają operacji z grafu. InformationBottleneck wymaga pary mu i logvar. W kompozycji składnik KL jest liczony raz z modelu, poza sumą po wagach.
- K-395, K-565 i K-566. Jedno przejście po unikalnych parametrach na wywołanie kary. Przy override pierwszeństwo ma parametr, potem warstwa, potem kompozyt. W additive każdy poziom wchodzi raz. Globalnie pomijamy decay_exempt parametru lub warstwy oraz bias rozpoznany po tożsamości z layer.b albo nazwie końcowej b, bias lub polu biasu RNN, LSTM i GRU. Wymiar nie rozstrzyga. Po udanym kroku Trainer stosuje ten sam wybór do rzutowania MaxNorm w miejscu na danych wag.
- K-396 według D-119. K-397 przywraca inicjalizację stanu FisherLogit i SharpnessAware. Pochodna 2λ H(L)∇L pozostaje zamrożona (D-008). K-398 otwarte do F4.
- K-482 według D-100. Siedem konstruktorów odrzuca wartości poza zakresem, także NaN. Dice opisuje 0/0 dla zerowego wygładzania.
- Sondy CPU potwierdziły odtworzenie stanu obu klas, ValueError przy braku logvar, wyłączenie warstwy, lokalną karę biasu oraz lokalne i złożone rzutowanie. Sonda CPU i GTX 1060 (`2fede1f + uncommitted changes`, kod `452c213`) potwierdziła wartość i gradienty mu i logvar dla L2 + (InformationBottleneck + GroupLasso) oraz rzutowanie z zerowym wierszem.
- Szybki zestaw GPU na GTX 1060 (`2fede1f + uncommitted changes`) rozpoczęty przed uzupełnieniem KL w kompozycji, końcowy kod sprawdzony pełnym szybkim CPU i ponownie na GPU dla obu plików. Pod `j3c526au4kieo1` ma w MCP stan EXITED. Pełne `pytest -m gpu` wymaga nowego poda (D-090), w zakresie brak slow GPU. W zmienionych plikach tylko wcześniejsze B007 w fisher_logit_trace.py poza konstruktorem.
- Z-123 zrealizowana. Brak nowych K, Q i Z.

### F3.25 — regularyzatory wag i konstruktory strat (T)

Nowe testy na `8b23b16 + uncommitted changes`. Wyrocznia PyTorch CPU w float64, w treningu trzy kroki SGD z L1, z akumulacją i bez niej.
Dla GroupLasso przyjęto `lam` jak w L1 i grupy po osi 0 (wiersz lub filtr), λ Σ√|g| ‖W_g‖₂ według [Group Lasso](https://group-lasso.readthedocs.io/en/latest/maths.html).
Dla InformationBottleneck para `mu`, `logvar` pochodzi z modelu zgodnie z docstringiem. Bias i `decay_exempt` wyłączone z globalnej kary wag.

| Grupa | CPU passed / xfailed | K |
|---|---|---|
| Kary na Parameter i modelu, w tym zerowa grupa | 30 / 20 | K-298, K-396 |
| InformationBottleneck, także broadcasting | 1 / 4 | K-298, K-564 |
| Wybór wag, współdzielenie i combine_mode | 6 / 6 | K-565, K-566 |
| Zagnieżdżenie Composite, operatory, stan i GradientHook po backward | 15 / 0 | — |
| SharpnessAware | 4 / 1 | K-397 |
| MaxNorm | 0 / 3 | K-298, K-395 |
| Trainer z L1 | 2 / 0 | także 2 passed AMP, GTX 1060, `8b23b16 + uncommitted changes` |
| D-100, w tym docstring Dice | 13 / 27 | K-482 |

**D-008.** SharpnessAware poprawnie liczy λ‖∇L‖² po backward. Pochodna tej kary po wagach wynosi 2λ H(L)∇L.
Nawet przy `detach=False` gradient zapisany jako tablica nie ma grafu. Różniczkowanie kary zamrożone, w F3.25N pozostaje inicjalizacja stanu.
Przy K-395 sprawdzić też dokładność rzutu. Dodanie 1e−8 do każdej normy zaniża normę wag po rzucie, wystarczy dzielić przez max(1, norma / limit).

**Czułość.** Na kopii poza repo po tymczasowym usunięciu przyczyn wszystkich xfail oba pliki CPU z `--runxfail` dały 192 passed.
Każdą mutację wprowadzono osobno. Brak λ w L1 wykrył `test_penalty[l1]` (6), norma grupy bez pierwiastka — `test_penalty[group]` i `test_zero_group` (8),
WWᵀ zamiast WᵀW — `test_penalty[orthogonal]` (6, prostokątna macierz rozróżnia wartości), brak składnika — `test_nested_composite` (12),
zwrot nowej tablicy — `test_max_norm_step` i `test_max_norm_in_place` (3), bias w karze — `test_bias` (1),
odrzucenie gamma = 0 — `test_zero_gamma_or_smooth[Focal]` (1), `delta < 0` — `test_loss_domain` (2, zero i NaN).
Bez zmian API, nowych decyzji i pytań. Z-123 dotyczy F3.25N (przyjęta, PLAN.md).

### Przegląd F3.24a-C — F3.24a

Sprawdzono `7e8f34e` (testy) i `1202170` (naprawa). Naprawy K-560–K-563 są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test.
Zakres zgodny z promptem: zmienione tylko `gradual_warmup.py`, `reduce_lr_on_plateau.py` i `onecycle_lr.py`, `Trainer` i `SchedulerManager` bez zmian.
Publiczne API bez zmian podpisów, nowe klucze stanu `current_value` i `after_value` opisuje D-118. Opisy commitów poprawnie wyjaśniają przyczyny.
**Bez uwag poważnych.** Dopisany jeden test (2 przypadki).

- **Diff testów** (pkt 2). W `1202170` wyłącznie zdjęte markery xfail (także w `pytest.param`). W `7e8f34e` w istniejących testach: `test_gradual_plateau_metrics`
  przesunięty o jedno wywołanie (wartość z konstruktora, wyrocznia od `i >= 1`). `test_gradual_metric_resume_from_peak` przesunięty tak samo (`losses[1:]`),
  a dodatkowo wznowienie także przed pierwszym i po ostatnim kroku oraz asercje wartości obu celów po wczytaniu. To wymaga prompt F3.24a (pkt 2), wyrocznia bez zmian.
- **LR w każdej epoce `Trainer`** (pkt 1, sonda poza repo, `1202170 (clean)`, CPU float64, 1152 konfiguracje). `GradualWarmup` z ReduceLROnPlateau, AdaS
  (`factor_up=1`, `patience=1`) i CosineAnnealing, W 0–3, mnożnik 1 i 3, wspólny i osobny cel, z walidacją i bez. Jedno `train()`, podział na dwa `train()`
  po każdej epoce 1–5 i `KeyboardInterrupt` w partii 1 każdej epoki, potem drugie `train()`. LR w partii 0 każdego przebiegu epoki i wagi po 6 epokach
  zgodne z niezależną pętlą torch (`ReduceLROnPlateau` od szczytu, karmiony metrykami od epoki W−1; przerwana epoka zaczyna się od nowa z tym samym LR).
  Epoka 0 zawsze z wartością rozgrzewki. Ta sama sonda na kodzie `7e8f34e` dla W 1–3: 528 z 864 przypadków pada, wszystkie w trybie metryki.
- **Wznowienie ze `state_dict`** (pkt 3, sonda, 497 przypadków). Oba tryby (`after_scheduler` ReduceLROnPlateau z `patience` 0 i 1 z `cooldown`, AdaS,
  CosineAnnealing, brak), W 0–3, mnożnik 1 i 3, wspólny i osobny cel, wznowienie przed każdym z 10 kroków i po ostatnim, nowy cel z wartością bazową, bieżącą
  albo przypadkową, stan przez `dict` i `pickle`. Wartości obu celów po każdym kroku jak bez przerwy, w trybie metryki także zaraz po wczytaniu. Stary stan
  ReduceLROnPlateau z `best=None` i bez klucza `best` w obu trybach i z `cooldown` 0 i 1: sekwencja, `num_bad_epochs` i `best` jak torch. `state_dict` trzyma
  referencję do tablicy celu, ale biblioteka nigdzie nie zmienia LR w miejscu, więc zapis się nie zmienia.
- **Kontrola czułości** (kopia `1202170` poza repo, oba pliki testów z zakresu, każda zmiana osobno, w nawiasie liczba porażek). Z promptu T: brak wartości
  epoki 0 w konstruktorze (30), indeks od −1 (29), przekazanie o wywołanie później, czyli pominięta strata ze szczytu (24), o wywołanie wcześniej (25), brak
  przywrócenia głównego celu (2) i osobnego celu (2), `best` od pierwszej metryki (18), +∞ w obu trybach (9), zamienione znaki (39). Własne: W=0 bez mnożnika (1),
  brak wartości z konstruktora przy W=0 (1), konstruktor z wartością epoki 1 (29), stan głównego celu liczony ze wzoru rozgrzewki zamiast odczytu (4), brak szczytu
  na osobnym celu (2), `load_state_dict` zawsze zerujący `best` (5), bez obsługi starego stanu (4), walidacja `total_steps >= 0` (1) i `> 1` (1),
  `warmup_epochs >= 1` (1) i bez walidacji (1). **Nie wykryte:** reset `best` tylko przy jawnym `best=None`. Prawdziwy stary zapis nie ma klucza `best`, bo
  `BaseScheduler.state_dict` pomija `None`, a test używał jawnego `None`. Mutant równoważny: przywrócenie głównego celu przed zagnieżdżonym (przy wspólnym celu
  obie wartości są równe, przy osobnym cele są rozłączne).
- **Dopisany test.** `tests/nn/optim/test_schedulers.py::test_plateau_legacy_state_without_best` (tryb min i max): stan bez klucza `best` wczytany do
  schedulera z innym trybem i ustawionym `best`, potem NaN i dalsze metryki względem torch. Wykrywa reset tylko przy jawnym `None` (2) i brak obsługi starego stanu (2).
- **Drobne.** (1) Stan `GradualWarmup` w trybie metryki zapisany przed F3.24a (indeks od −1, bez `current_value`) wczyta się z przesunięciem o epokę. Zapis stanu
  treningu to dopiero F4 (K-272), więc bez K. (2) Nadal aktualne z przeglądu F3.24N-C: historia `lr` przy schedulerze z metryką zapisuje LR następnej epoki.
  (3) `OneCycleLR(total_steps=1)` daje 0,01 = 0,4/4/10, tak samo jak torch, a torch też zgłasza `ValueError` dla 0 i −1.
- CPU `pytest` `1202170 + uncommitted changes` (dopisany test) 7193 passed (104,09 s). GTX 1060 `gpu and not slow` 4385 passed (134,05 s). 0 failed, 0 xfailed. Pełne `pytest -m gpu` niepotrzebne:
  zadanie bez poda i bez AMP, schedulery nie mają testów `gpu`. Ruff 57 wcześniejszych zgłoszeń w `lunarlearn tests`, zmieniony test czysty. Bez nowych K, Q i Z.

### F3.24a — rozgrzewka z metryką i pierwsze NaN

Testy `7e8f34e` w dwóch plikach dały 117 passed i 51 xfailed (K-560 × 30, K-561 × 18, K-562 × 2, K-563 × 1).
Po naprawie 168 passed. Zmiany w testach w drugim commicie ograniczone do zdjęcia markerów. Bez zmian w Trainer i SchedulerManager.
Pętla torch potwierdza LR pierwszej partii, metryki po przekazaniu i wagi po pięciu epokach, także z podziałem po 1 lub 3 epokach.
Kontrola czułości na kopii poza repo, każda zmiana osobno (liczba porażek w nawiasie).

- `test_gradual_epoch_rates` wykrył brak ustawienia LR w konstruktorze, start indeksu od −1, pominięcie straty ze szczytu i przekazanie metryki o epokę za wcześnie (po 24).
- `test_gradual_metric_resume_from_peak` wykrył brak przywrócenia wartości głównego celu i osobnego celu zagnieżdżonego (po 2).
- `test_plateau_first_nan` wykrył przypisanie pierwszej metryki do best (16) oraz wspólny znak nieskończoności w obu trybach (po 8 dla +∞ i −∞).

### Przegląd F3.24N-C — F3.24 i F3.24N

Sprawdzono `98e6d2a` (testy) oraz `01f5a51`, `e4bce68`, `a55123f` i `447882c` (naprawa, STATUS). Naprawy K-254, K-352, K-384, K-385, K-394 i K-549–K-559
są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test. Zakres zgodny z promptem F3.24N, publiczne API rozszerzone tylko addytywnie
(`Trainer.trained_steps`, `SchedulerManager.step(metric=...)`, `requires_metric`), opisane w D-075. Opisy commitów poprawnie wyjaśniają przyczyny.
**Uwagi poważne: K-560** (`GradualWarmup` z metryką w `Trainer` trenuje epokę 0 bez rozgrzewki, Q-35, Z-122 pilna). Mniej poważna: **K-561** (NaN jako
pierwsza metryka ReduceLROnPlateau). Dopisane trzy testy (7 przypadków).

- **Diff testów w F3.24N** (pkt 5). `git diff 98e6d2a 447882c -- tests/`: wyłącznie zdjęte markery xfail (także w `pytest.param`) i jedna linia
  w `test_scheduler_indices` (`batch` 0–5, D-117). Asercja epok `[(0,), (1,)]` bez zmian.
- **Losowe konfiguracje z torch** (pkt 1, sondy poza repo, `447882c (clean)`). CPU float64, 120 konfiguracji: OneCycleLR albo Noam na `learning_rate`
  i jednocześnie CosineAnnealing na `lr_scale` warstwy, akumulacja 1–4, 7–21 próbek (krótkie grupy), 0–1 grup odrzuconych przez NaN, dwa kolejne `train()`.
  Wagi zgodne z niezależną pętlą torch do 1e-10. AMP na GTX 1060 (float32, 16 przebiegów, akumulacja 1–4, skala startowa 2^17, więc część grup odrzucona):
  indeks schedulera zawsze równy liczbie wcześniejszych `optimizer.step`, a LR przy każdym kroku zgodny z `torch.optim.lr_scheduler.OneCycleLR` w tym indeksie.
- **Przerwanie wyjątkiem** (pkt 2). `KeyboardInterrupt` w `on_batch_start` i `on_batch_end` w każdej partii epoki 1, akumulacja 1–3, potem drugie `train()`.
  `trained_steps`, indeksy Noam, LR i wagi zgodne z pętlą torch, w której wykonane grupy zostają, a przerwana epoka zaczyna się od nowa (D-069). Wyjątek w
  `on_batch_end` ostatniej partii odrzuca krótką grupę, bo jej krok następuje po pętli (zgodnie z D-069).
- **LRFinder** (pkt 3). Model `Dense`, `BatchNorm1D`, `Dropout`, `Dense` z Adamem przypiętym do warstwy i RMSProp przypiętym do parametru, główny SGDMomentum
  po dwóch krokach, w trybie train i eval. Po `find()` identyczne: wagi, gradienty, statystyki BN, tryby, stany i liczniki wszystkich trzech optymalizatorów,
  typy i dtype LR. Model leniwy: brak stanu optymalizatorów, tryby zachowane. Globalny generator NumPy przesuwa się (Dropout w próbie, a dla leniwego modelu
  także inicjalizacja). Próba nie zmienia LR optymalizatorów przypiętych do warstwy i parametru (zachowanie sprzed F3.24N).
- **K-549–K-555** (pkt 4). `GradualWarmup` bez `after_scheduler`, z CosineAnnealing, ReduceLROnPlateau i AdaS, mnożnik 1 i 3, wspólny i osobny cel,
  wznowienie ze `state_dict` po każdym z 9 kroków: sekwencje identyczne jak bez przerwy. W `Trainer` z CosineAnnealing i bez `after_scheduler` LR epok
  0,0625, 0,125, …, poprawnie. Z ReduceLROnPlateau i AdaS przesunięcie o epokę (K-560). OneCycleLR ze wszystkimi 23 optymalizatorami: zmienia `momentum`
  (Muon), `beta` (SGDMomentum, Shampoo) albo `beta1` (pozostałe z `beta1`), a `RMSProp.beta`, `AdaDelta.rho` i `beta2` bez zmian. Krok float32 zostaje
  w float32. Skrajne argumenty jak w przeglądzie F3.23N-C: rozgrzewka 0 i równa całości, `max_epochs=1`, `min_value` > bazowej. Bez wartości ≤ 0
  poza minimum 0. Rozgrzewka równa całości daje minimum w `max_epochs` (K-554), dłuższa `ValueError`.
- **Kontrola czułości** (kopia `447882c` poza repo, pięć plików testów z zakresu łącznie z `gpu` na GTX 1060, każda zmiana osobno, w nawiasie liczba porażek).
  Z promptu T: numer partii zamiast kroku (6), zerowanie licznika w nowej epoce (4), metryka z poprzedniej epoki (4), licznik rosnący przy odrzuceniu (2),
  LRFinder kopiujący tylko model (6) albo tylko optymalizator (4), inicjalizacja bez przywrócenia trybów (1), w trybie train (1), bez inicjalizacji (1),
  bez `update_scale` w `finally` (1), stan `after_scheduler` pominięty w `state_dict` (4), przekazanie bez zmiany `initial_value` (3), momentum w `RMSProp.beta` (1),
  `best` tylko dla `float` (2). Własne: LR ustawiany w ostatniej partii grupy (5), licznik zerowany w każdym `train()` (3), strata treningowa mimo walidacji (2),
  znacznik metryki sprawdzany prawdziwością zamiast `is True` (4), pominięty alias `batch` (7), skorygowana EMA w akumulatorze (3), indeks epoki dla schedulera
  z metryką (1), brak przekazania znacznika metryki (1), ignorowany zagnieżdżony `load_state_dict` (4), `max(1, ·)` w `_decay_progress` (5), SGDMomentum bez
  cyklu `beta` (3), brak walidacji Noam (1) i `pct_start` (2). **Nie wykryte:** osobne `deepcopy` modelu i optymalizatora (momenty tracą powiązanie
  z parametrami próby, lokalna część K-272), sprawdzanie normy gradientu przed odskalowaniem (K-558), brak `set_new_value(peak)` przy przekazaniu (ważne dla
  schedulera z metryką na osobnym celu), próba bez `model.train()`. Mutanty równoważne: LR próby jako `float` (oryginał nietknięty, K-352 dotyczyło dawnego
  `load_state_dict`), `best_loss` aktualizowane przed porównaniem z progiem (dla progu ≥ 1 i dodatnich strat ten sam wynik), sprawdzenie straty po `backward`
  (te same wyniki, tylko zbędny backward).
- **Dopisane testy.** `tests/nn/optim/test_lr_finder.py`: `test_trial_continues_adam_moments` (Adam po jednym kroku, druga strata próby względem
  `torch.optim.Adam` kontynuującego te same momenty, wykrywa osobne `deepcopy`) i `test_gradient_threshold_after_unscale` (marker `gpu`, AMP ze skalą
  podwajaną po każdym kroku, stały gradient, próg 1,5, wykrywa normę przed odskalowaniem). `tests/nn/optim/test_schedulers.py`:
  `test_gradual_metric_resume_from_peak` (ReduceLROnPlateau i AdaS, mnożnik 3, wspólny i osobny cel, wznowienie w każdym kroku, względem torch
  ReduceLROnPlateau startującego od szczytu, wykrywa brak `set_new_value(peak)` na osobnym celu oraz metrykowe warianty pominiętego stanu, indeksu epoki
  i znacznika). Przy wariancie (a) z Q-35 oczekiwania tego testu przesuną się o jedno wywołanie, tak jak w `test_gradual_plateau_metrics`.
- **Drobne.** (1) Historia `lr` przy schedulerze z metryką zapisuje LR po cięciu, czyli dla następnej epoki (`trainer.py:245–255`), a przy pozostałych LR
  ostatniej grupy. (2) `AdaS(mode="step")` w `Trainer` dostaje stratę tylko po epoce, więc `mode` nic nie zmienia (`adas.py:15`, docstring). (3) Docstring
  `LRFinder.find` nie mówi, że próba działa w trybie train i przesuwa globalny generator (Dropout), ani że LR optymalizatorów przypiętych do warstw się nie zmienia.
  Próbę w trybie train dodało F3.24N i żaden test jej nie pilnuje. (4) Brak walidacji `total_steps` ≤ 0 w OneCycleLR (stała wartość szczytowa, torch zgłasza
  `ValueError`) i ujemnego `warmup_epochs` w GradualWarmup (działa jak 0). Poza listą K-555, dopisane do Z-122. (5) `max_epochs=0` w CosineAnnealing,
  PolynomialDecay i CosinePowerAnnealing daje `ZeroDivisionError`, jak torch (już w przeglądzie F3.23N-C).
- CPU `pytest` `447882c + uncommitted changes` (dopisane testy) 7144 passed (89,42 s). GTX 1060 `gpu and not slow` 4385 passed (112,04 s). 0 failed, 0 xfailed.
  Ruff 57 wcześniejszych zgłoszeń w `lunarlearn tests`, oba zmienione pliki testów czyste. Pełne `pytest -m gpu` (zakres dotyczy AMP w LRFinder) nie było
  uruchomione: pod `j3c526au4kieo1` ma w MCP stan `EXITED` (D-090). Nowe K-560, K-561, Q-35, Z-122 (pilna).

### F3.24N — naprawa schedulerów w Trainer i LRFinder

- `01f5a51` zmienia wyłącznie oczekiwane indeksy `batch` (D-117). Porównanie pięciu plików z `8bb4a9b` po usunięciu markerów i zastosowaniu D-117 potwierdza brak innych zmian testów. Wszystkie 46 przypadków xfail z F3.24 przechodzi.
- `e4bce68` zamyka K-384, K-385 i K-549–K-555. K-386 naprawiono już w F3.23N. D-075 opisuje licznik i metryki. `GradualWarmup` z metryką liczy epoki od zera przez `step(loss)` i przekazuje dopiero straty po rozgrzewce. Zapisuje stan wewnętrzny i przekazuje szczyt zgodnie z D-116. `OneCycleLR` zmienia `beta` tylko w SGDMomentum i Shampoo. Stan zachowuje skalary NumPy. Pusta faza zaniku daje minimum, błędne długości i proporcje zgłaszają ValueError.
- `a55123f` zamyka K-254, K-352, K-394, K-556–K-559 i lokalną część K-272. Leniwe warstwy zachowują początkowe wagi z jednego forwardu w eval i no_grad. Próba na wspólnej kopii modelu i optymalizatora wymaga dodatkowej pamięci. Sonda CPU z Adamem przypiętym do parametru potwierdziła zachowanie wag, gradientów, momentów, licznika i trybu również po wyjątku. LR jest tablicą backendu. Historia zawiera EMA po korekcie obciążenia. Finder sprawdza stratę przed skalowaniem i normę po odskalowaniu, a każdą skalowaną próbę kończy w finally.
- CPU `a55123f`, szybki `pytest` 7139 passed (140,66 s). GTX 1060 `01f5a51 + uncommitted changes`, `gpu and not slow` 4384 passed (446,50 s), start przed ostatnią zmianą kopiowania w finderze. GTX 1060 `a55123f + uncommitted changes` (tylko katalogi tymczasowe pytest), ponownie cały zakres 26 szybkich (28,87 s) i 2 slow (11,58 s) passed. Na tej samej wersji i GTX 1060 sonda potwierdziła zakończenie skalowania po wyjątkach w backward i kroku optymalizatora oraz przy odrzuceniu gradientu. Wszystkie przebiegi bez failed i xfailed. `ruff check lunarlearn tests` 57 wcześniejszych zgłoszeń, `ruff check` 73 w całym repo, wszystkie 21 zmienionych plików Pythona czyste.
- Pod `j3c526au4kieo1` ma w MCP stan `EXITED`. Bez przebiegów zdalnych i zadań w tle. Pełne `pytest -m gpu` wymaga nowego poda (D-090). Bez nowych K, Q ani Z.

### F3.24 — schedulery w Trainer i LRFinder (T)

Dodano 56 przypadków. Kod biblioteki i PLAN bez zmian. 10 passed, 46 xfailed (strict), 0 failed.

- SchedulerManager 1/1 (passed/xfail), K-384. Trainer 4/9, K-384 i K-385. Tryb `step` jest pomijany, `batch` dostaje indeks partii.
  Na kopii po włączeniu `step` konieczny jest też globalny licznik. Pętla torch sprawdza aktualizacje wag i biasu po akumulacji z krótką grupą,
  odrzuceniu NaN, 3 epokach w dwóch wywołaniach, zmianach LR po metryce oraz zmianach `lr_scale` i `keep_prob`.
  Dla AdaS `factor_up=1`, patience 1 odpowiada patience 0 w torch. K-386 potwierdzony jako naprawiony przez F3.23N również w Trainer.
- LRFinder CPU 4/8, GTX 1060 1/1 (`41ef74e + uncommitted changes`). Domyślny LR ujawnia K-352. Skalar NumPy z dtype odsłania K-254
  (48 zamiast 3 po inf), K-394, K-272 (Adam po jednym kroku) i K-556–K-559. W F3.24N zachować powiązania stanu z żywymi parametrami
  lokalnie w finderze. Ogólna serializacja optymalizatorów pozostaje w F4. Dla modelu leniwego porównujemy pierwszy forward po próbie
  z modelem kontrolnym z tego samego stanu RNG, co dopuszcza oba warianty z PLAN.
- Wywołania bezpośrednie 0/27, K-549–K-555. K-551 sprawdza wariant `step(loss)` od początku rozgrzewki. Przy wyborze odrzucenia
  w konstruktorze potrzebna będzie zgoda właściciela na zmianę testu. RMSProp uzupełnia istniejące porównania momentum trzech optymalizatorów.
  Nie wywoływano `step` dla błędnych okresów restartu.
- Kontrola czułości na kopii poza repo, CPU i GTX 1060 (`41ef74e + uncommitted changes` z tymczasowymi poprawkami).
  Cztery pliki z `--runxfail` 139 passed, osobno 22/22 mutacje wykryte. `global_steps` wykrywa indeks partii, reset w epoce i w train,
  `rejected_group_reuses_index` zwiększenie licznika mimo odrzucenia, `end_of_epoch_metric` poprzednią metrykę.
  `restore_model` wykrywa osobno pozostawienie wagi, średniej i wariancji BatchNorm, trybu train, wartości LR, typu LR i licznika t,
  `restore_adam_moments` osobno m, v i step, `lazy_next_forward` brak inicjalizacji przed migawką, `scale_update_per_step` brak update_scale.
  `gradual_resume_after_decay` wykrywa pominięcie stanu potomnego, `gradual_shared_peak` brak zmiany initial_value,
  `one_cycle_rmsprop_decay` zapis momentum do beta, `float32_metric_resume` utratę skalarów NumPy w obu klasach.
- Pod `j3c526au4kieo1` ma stan EXITED według MCP. Brak przebiegów i zadań w tle na podzie. Pełne `pytest -m gpu` dla AMP
  wymaga nowego poda właściciela. W zakresie brak testów slow z gpu.

### Przegląd F3.23N-C — F3.23 i F3.23N

Sprawdzono `5fb4ebc` (testy) oraz `5f403fc` i `b8e33f3` (naprawa, STATUS). Naprawy K-226, K-387–K-393, K-547 i K-548 oraz części K-384 i K-386 są poprawne
i usuwają przyczyny, bez przypadków specjalnych pod test. Diff testów w N to wyłącznie zdjęte markery xfail: po usunięciu markerów tekst przed i po jest identyczny,
asercje i tolerancje bez zmian. Kod zmieniono tylko w `nn/optim/schedulers/`. Publiczne API: argumenty konstruktorów bez zmian, nowe atrybuty `cycle_mode`
i `metric_mode` (K-384). Poza schedulerami nikt nie czytał dawnego `mode` tych klas. Opisy commitów poprawnie wyjaśniają przyczyny i wzory. Nowe K-549–K-555,
Q-33, Z-119 (pilna) i Z-120. Dopisane dwa testy (3 przypadki). Właściciel przyjął Z-119 (wariant z F3.24 i F3.24N), Z-120 i Q-33 (a) (D-116). Wzory 22 klas bez uwag poważnych. Uwagi poważne dotyczą `GradualWarmup` z `after_scheduler` (pkt 3).

- **Sekwencje** (pkt 1, sonda poza repo, `b8e33f3 (clean)`, CPU float64). Wzory napisane od nowa (ULMFiT eq. 3, Vaswani i in. 5.3, tanh z normalizacją,
  expm1, (i+1)/W) oraz PyTorch CPU: `CosineAnnealingLR`, `ExponentialLR`, `StepLR`, `MultiStepLR` z kamieniem 0, `CyclicLR` w trzech trybach z krokiem 1–4,
  `CosineAnnealingWarmRestarts` z T_0 ∈ {1, 5} i T_mult ∈ {1, 2, 3}, `OneCycleLR` (LR i momentum) dla (N, pct) = (10; 0,25), (7; 0,5), (2; 0,3) i (1; 0,3).
  Długości T = 1, 5 i 13, minimum 0 i > 0, rozgrzewki 0, 1, 2 i T, α tanh 0; 0,5 i 5 z `reverse`, `flat_fraction` i `cut_frac` 0 i 1, Noam d ∈ {64, 512},
  W ∈ {1, 10}, `max_steps` ∈ {W, W+1, 25}. 153 porównania zgodne do 1e-10 (dla W ≥ T wyrocznia przyjęła obecne zachowanie, zob. K-554). Wartości ≤ 0 tylko
  przy minimum 0 (domyślne `min_value=0`, jak `eta_min=0` w torch). Skoki tylko na restartach i przy W ≥ T.
- **Skrajne argumenty** (pkt 2). Rozgrzewka 0: LinearWarmup, ExponentialWarmup, WarmCosineAnnealing i GradualWarmup zaczynają od szczytu, bez dzielenia przez 0.
  Noam i NoamWarmCosine z `warmup_steps=0` zgłaszają `ZeroDivisionError` (K-555). Rozgrzewka równa całości (W = T = 5): w indeksie 5 wartość bazowa, minimum
  dopiero w 6, a docstringi obiecują minimum „at and after max_epochs” (K-554). `max_epochs=1`: bazowa w 0, minimum od 1 (LinearWarmup z W=1 dopiero od 2, K-554).
  OneCycleLR z `total_steps=1` daje minimum jak torch. `max_epochs=0` daje `ZeroDivisionError` (torch też). `min_value` większe od bazowej: krzywe rosną
  do `min_value`, bez wartości ≤ 0. ReduceLROnPlateau nie zmienia wtedy wartości (warunek `new < old`), AdaS przy „spadku” podnosi ją do `min_value`.
  Brak walidacji, ale nie błąd wzoru.
- **Wznowienie** (pkt 3). ReduceLROnPlateau (cooldown 2, patience 1) wznowiony po każdym z 14 kroków i AdaS po każdym z 10 dają tę samą sekwencję co bez przerwy.
  Wyjątek: metryka typu `np.float32` nie trafia do `state_dict`, więc po wznowieniu `best=None` i cięcie przesuwa się o epokę (K-553). GradualWarmup
  z `after_scheduler`: stan schedulera po rozgrzewce nie trafia do `state_dict`, a nowy `after_scheduler` na odtworzonym celu bierze bieżącą wartość jako
  `initial_value`. Po wznowieniu w epoce 5 kosinus daje 0,1430 zamiast 0,1525, przy wspólnym i osobnym celu, z mnożnikiem 1 i 3 (K-549). Przy wspólnym celu
  i mnożniku 3 wartość spada przy przekazaniu z 0,6 do 0,2 (K-550, Q-33). `after_scheduler=ReduceLROnPlateau` dostaje numer epoki jako metrykę i tnie LR co epokę (K-551).
- **OneCycleLR** (poza punktami promptu). `_set_momentum` szuka kolejno `momentum`, `beta` i `beta1`, a `RMSProp.beta` to zanik średniej kwadratów gradientu.
  Konstruktor zmienia 0,99 na 0,95, a potem wartość krąży w 0,85–0,95 (K-552).
- **Kontrola czułości** (kopia `b8e33f3` poza repo, `test_schedulers.py`, CPU, każda zmiana osobno, w nawiasie liczba porażek). Z promptu T: rozgrzewka od zera (14),
  postęp zaniku bez ograniczenia (19), CosineAnnealing bez ograniczenia (2), StepBased przesunięty o krok (4), zamienione min i max restartów (4), odwrotne momentum (3),
  cooldown o 1 krótszy (2). Własne, wykryte: restarty bez mnożnika (2), szczyt OneCycle bez −1 (5), liniowe fazy OneCycle (5), OneCycle bez ograniczenia ogona (6),
  momentum tylko pod nazwą `momentum` (2), `>=` przy patience (5), ReduceLROnPlateau bez `min_value` (4), zły znak progu w trybie min (3), brak ustawienia cooldown (3),
  AdaS od `initial_value` (3), AdaS z `<=` przy patience (3), bez `max_value` (2), bez `min_value` (2), bez zerowania licznika (2), GradualWarmup zawsze od zera (2),
  przesunięty indeks `after_scheduler` (2), Noam z t=i+2 (2), NoamWarmCosine z podwójnym (2) i rosnącym szczytem (3), tanh bez normalizacji (4), `reverse` pominięte (2),
  ExponentialWarmup liniowy (4), LinearWarmup od zera zamiast od minimum (2), granica FlatAnnealing i SlantedTriangularLR o 1 dalej (2 i 2), przesunięte triangular2
  i exp_range (2 i 2), MultiStep z `>` (2), PolynomialDecay bez ograniczenia (2), przesunięte FixedStep i TimeBased (2 i 2), CosinePower bez potęgi (2),
  `load_state_dict` bez działania (21), `cycle_mode` nadpisujące `mode` (1). **Nie wykryto:** progu pominiętego w trybie `max` ReduceLROnPlateau i szczytu
  OneCycle zaokrąglonego w dół albo do najbliższej liczby całkowitej (w teście szczyt 0,4·10 − 1 = 3 jest całkowity). Mutanty równoważne: MultiStep bez sortowania
  (liczba przekroczonych kamieni nie zależy od kolejności) i `initial_value` usunięte z jawnej części `state_dict` (zapisuje je i tak pętla po `__dict__`).
- **Dopisane testy** w `tests/nn/optim/test_schedulers.py`. `test_one_cycle_fractional_peak`: (N, pct) = (17; 0,3) i (11; 0,55), szczyty 4,1 i 5,05,
  LR i `beta` SGDMomentum względem `torch.optim.lr_scheduler.OneCycleLR` przez N+2 kroków. `test_plateau_max_threshold`: tryb max, próg bezwzględny 0,015,
  metryki rosnące o mniej niż próg, względem torch. Oba przechodzą na obecnym kodzie i wykrywają trzy niewykryte uszkodzenia (szczyt `int` 2, szczyt `round` 2, próg 1).
- **Drobne.** (1) W LinearWarmup, ExponentialWarmup i WarmCosineAnnealing szczyt trwa dwa kroki (W−1 z (i+1)/W i W z postępem zaniku 0), a w NoamWarmCosine
  jeden (zanik liczony od t = i+1). Zgodne z D-075 i wyrocznią F3.23, ale niespójne w rodzinie. (2) `AdaS.step` w czasie oczekiwania zwraca `None`, a przy braku
  straty wartość. Docstring opisuje tylko drugi przypadek. (3) OneCycleLR zapisuje momentum jako `float`, a optymalizatory trzymają `xp.array` w `backend.DTYPE`
  (ten sam temat co K-352 dla `learning_rate`). (4) ReduceLROnPlateau tnie przy `new < old`, torch przy różnicy > 1e-8. Różnica tylko przy wartościach rzędu 1e-8.
  (5) WarmRestartsCosineAnnealing liczy cykl pętlą O(i/T_0), torch logarytmem. Przy kroku na partię i T_0 = 1 to milion obrotów pętli w kroku 10⁶.
  Zadanie bez poda i bez AMP, schedulery nie mają testów `gpu`.

### F3.23N — wzory schedulerów (`5f403fc`)

- Wszystkie 74 przypadki F3.23 przeszły na CPU. W testach usunięto wyłącznie markery 44 przypadków xfail. Sekwencje 22 klas, wznowienie i inny atrybut mają poziom L2.
- K-226 i K-547 zamknięte po naprawie konstruktora i amplitudy restartów. K-387–K-393 i K-548 zamknięte. Wspólne pomocniki w BaseScheduler liczą (i+1)/W i ograniczają postęp zaniku do 1. Noam liczy t=i+1, NoamWarmCosine zachowuje stały szczyt. TanhDecay ma normalizację z F3.23 i liniową granicę dla α=0. OneCycleLR stosuje odwrotne momentum w obu fazach. AdaS zachowuje bieżącą wartość podczas oczekiwania, a ReduceLROnPlateau pomija pełny cooldown przy liczeniu złych epok.
- Dodatkowa sonda CPU float32 potwierdziła LR i momentum OneCycleLR względem PyTorcha dla (N, pct_start) = (17, 0,3), (11, 0,55), (3, 0,3), (25, 0,8), także w kroku 1 000 000. Dla W=1 sprawdzono początek i koniec LinearWarmup, ExponentialWarmup, WarmCosineAnnealing i GradualWarmup.
- K-384 i K-386 częściowo zamknięte zgodnie z D-075. F3.24 sprawdzi integrację z Trainer i SchedulerManager, w tym K-385, oraz LRFinder (K-254, K-352, K-394). Bez nowych K, D, Q i Z. Zadanie bez poda i bez AMP, w zakresie brak testów slow z gpu.

### F3.23 — testy 22 schedulerów

- `tests/nn/optim/test_schedulers.py`, CPU float64, 30 wierszy tabeli. PyTorch CPU lub wzory, kroki od 0, drugi przebieg na atrybucie `temperature` z odtworzeniem celu i stanu schedulera w połowie. Każda z dwóch grup po 13 passed i 17 xfailed. Osobne przypadki 4 passed i 10 xfailed. Razem 30 passed, 0 failed, 44 xfailed (strict). Bez zmian w bibliotece. Trainer i LRFinder w F3.24.
- F3.23N obejmuje K-226, część K-384 i K-386, K-387–K-393 oraz nowe K-547 i K-548. Na kopii poza repo po samej poprawce konstruktora potwierdzono K-547. Po tymczasowych poprawkach wszystkich przyczyn `--runxfail` 74 passed. Poziom całej rodziny bez awansu do napraw. Bez nowych D, Q i Z, zakres F3.23N już obejmuje xfaile.
- Założenia wyroczni do F3.23N. Dla TanhDecay docstring nie ustala normalizacji, więc przyjęto f=(1−tanh(α(2p−1))/tanh(α))/2 dla p ograniczonego do 1, w trybie reverse 1−f. NoamWarmCosine używa t=i+1 także dla cosinusa, ze szczytem przy t=warmup_steps. SlantedTriangularLR ma własny dodatni początek według ULMFiT. GradualWarmup dla mnożnika >1 interpoluje od bazowej przez (i+1)/W. Osobny after_scheduler startuje od własnej wartości szczytowej z lokalnym krokiem 0.
- Czułość na kopii z poprawkami, każde uszkodzenie osobno. `test_sequence` i `test_resume_other_attribute` wykryły StepBased przesunięty o 1 (także oba `test_gradual_handoff`), LinearWarmup od zera, CosineAnnealing bez ograniczenia, zamianę min/max w obu wariantach restartów oraz cooldown krótszy o 1 (także `test_plateau_resume_during_cooldown`). Odwrócone momentum wykrył `test_one_cycle_momentum` dla Muon, SGDMomentum i Adam.

### Przegląd F3.22a-C — F3.22a

Sprawdzono `b68a8f6` (testy) i `19efb10` (naprawa). Naprawy K-543, K-544 i K-545 są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test.
Diff testów w N to wyłącznie zdjęte markery xfail (asercje i tolerancje bez zmian). Zmiana `_LAYOUTS += _VECTOR_LAYOUTS` w commicie T nie usuwa żadnego
przypadku (kolekcja 638 → 690, wszystkie dawne identyfikatory zostają). Kod zmieniono tylko w czterech plikach z zakresu. Publiczne API: domyślne `beta2=None`
w AdaFactor (D-115). Opisy commitów poprawnie wyjaśniają przyczyny. Nowe K-546 i Z-118. Dopisany jeden test. Uwag poważnych w zakresie zadania brak. Właściciel przyjął Z-118 (szkic F7 w PLAN.md).

- **Ranger21 i Muon** (pkt 1, sonda poza repo, `19efb10 (clean)`). 5 ziaren × 8 układów × 50 kroków: `LayerNorm` z osiami 1 (wejście 4D i 3D), (1, 2), −1 i None
  oraz `RMSNorm` 1D, 2D i 3D, wszystkie z `unit_axes == ()`. Losowe lr, β, zanik, k i α Lookahead, obcinanie wartości i normy, RAdam albo Adam, norm loss, EMA,
  20% kroków bez gradientu, co 13. krok gradient zerowy. Wyrocznie: `RangerReference` (kod autorów dla 1D) i `torch.optim.SGD` z ręcznym zanikiem na spłaszczonych
  wektorach torch float64, Nesterov losowo. CPU float64: Ranger21 2,2e-15 (wagi) i 2,0e-15 (EMA), Muon 2,2e-15. GTX 1060 float32: 1,3e-6, 8,1e-7 i 8,0e-7.
- **Shampoo** (pkt 2). Niezależna implementacja NumPy (publikacja, alg. 2, potęga ułamkowa `scipy.linalg.fractional_matrix_power`) na tensorze bez osi długości 1.
  17 kształtów × 5 ziaren × 50 kroków: wagi `Conv2D` z G=1 (1, 4, 3, 2, 2) i G=2, bias splotu (4, 1), wagi i bias `Dense`, skala i przesunięcie BatchNorm2D,
  `LayerNorm(axis=1)` (4, 1, 1), `LayerNorm(axis=(1, 2))` (4, 3, 1), `RMSNorm` 3D, (3, 1, 4), (1, 4, 1, 3), (5, 1, 1, 1), (1, 1, 6), (1, 1), (1,) i ().
  Losowe lr, ε 1e-4…1e-1, `update_freq` 1–4, graft, β i β2. CPU float64 ≤ 3,4e-10 (wektory przy uwarunkowaniu Grama do ok. 1e8, eigh wobec scipy), macierze i tensory
  ≤ 6e-11. CPU float32 ≤ 3,7e-4 i GTX 1060 float32 ≤ 3,6e-4, ten sam rząd, więc to zaokrąglenia eigh. NaN: kształty (), (1,), (1, 1), (1, 1, 1, 1), (3, 1, 4) i (4, 1),
  oba grafty, ε 1e-12 i 1e-4, `update_freq` 1 i 3, 6 kroków z zerowym gradientem (poza jednym), CPU i GTX 1060: zawsze wynik skończony.
- **ConvNeXt** (pkt 3, CPU float64). `ConvNeXtBlock(dim=4)` i `ConvNeXt` z `depths=(1, 1, 1, 1)`, `dims=(4, 4, 4, 4)` budują się. Po 3–4 krokach Ranger21 (`use_gc=True`)
  na jednej partii skale i przesunięcia każdej `LayerNorm` (4, 1, 1) zmieniają się (3e-6…2e-2). Poza zakresem: LayerScale `gamma` (1, C, 1, 1) jest nieoznaczona (K-546).
- **AdaFactor** (pkt 4). Kod z `0296a75` (sprzed zadania) i obecny przy domyślnych argumentach przez 7000 kroków, kształty (3,), (4, 3) i (2, 3, 2), `relative_step`
  True i False: różnica dokładnie 0 na CPU float64 i GTX 1060 float32 (wagi i stan). Limity 0; 0,3; 0,5; 0,9; 0,99; 0,999; 0,9995 i 1 przez 12000 kroków względem
  v_t = r·v + (1 − r)·g² z r = min(1 − t^(−0,8), β2): CPU ≤ 2,2e-16, GTX 1060 ≤ 1,8e-5 (akumulacja float32 przy β2 = 0,999).
- **Kontrola czułości** (kopia `19efb10` poza repo, oba pliki testów razem ze `slow`, CPU, każda zmiana osobno, w nawiasie liczba porażek). Z promptu T: brak oznaczenia
  W `LayerNorm` (9), b `LayerNorm` (7), `RMSNorm` (3), Shampoo z k = ndim (24), osie jednostkowe pominięte tylko w wykładniku (24) albo tylko w warunkowaniu (20),
  0,999 jak brak limitu (1). Własne, wykryte: k=0 przez znormalizowany gradient (8), k=0 jako znak gradientu razy norma graftu (8), k=0 z Adamem bez korekty (4),
  rozwinięcie Grama po indeksie zamiast osi (8), warunkowanie po indeksie (16), pierwiastek z transponowaną bazą (22), graft pominięty dla k=1 (17), domyślne 0,999
  z nowym warunkiem (2), limit przez max (2), `LayerNorm` z jednostką (0,) (9), oznaczenie `RMSNorm` tylko dla 1D (2), `LayerNorm` tylko dla `axis=-1` (8).
  **Nie wykryto:** limitu pominiętego dla macierzy rozkładanych i limitu tylko na średnich wierszy (testy limitu używały wektorów).
- **Dopisany test** w `tests/nn/optim/test_optimizers.py`: `test_adafactor_capped_matrix_schedule`. Macierz 2×3 (`_WEIGHTS`), `beta2=0.5`, 4 kroki względem wzoru
  (Shazeer i Stern, alg. 4) dla średnich wierszy i kolumn oraz kroku. Limit działa od t=3. Przechodzi na obecnym kodzie i wykrywa oba niewykryte uszkodzenia (2/2).
- **Drobne.** (1) Docstring `LayerNorm` mówi, że Ranger21 i Muon traktują W i b jak wektor, ale nie wspomina, że Shampoo warunkuje osobno każdą oś dłuższą niż 1
  (D-114, np. b z `axis=(1, 2)`). (2) Komentarz `test_unit_axes.py:38` („while vector metadata is missing”) jest nieaktualny od F3.22N. (3) Stan Shampoo ma teraz
  macierze tylko dla osi dłuższych niż 1, więc stan zapisany przed F3.22a nie pasuje (odtwarzanie stanu optymalizatora to K-272, F4). (4) AdaFactor nie sprawdza
  zakresu `beta2` (np. 1,5 albo −1), a `torch.optim.Adafactor` zgłasza błąd dla złego `beta2_decay`. (5) Opis commita naprawy mógłby dodać, że średnia po osiach
  długości 1 to sam element, więc g − mean(g) = 0. Zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`.

### F3.22a — wektory normalizacji, Shampoo i AdaFactor

- T, `0296a75 + uncommitted changes`, oba pliki testów bez slow, CPU i GTX 1060 razem 635 passed, 51 strict xfailed, 0 failed. K-543 obejmuje 14 przypadków metadanych i 5 testów Ranger21 i Muona, K-544 ma 30 przypadków Shampoo, K-545 ma 2 przypadki AdaFactor. Limit 0,5 działa już przed naprawą.
- N po `b68a8f6`. LayerNorm (W i b) i RMSNorm (W) nadają `unit_axes = ()` w initialize bez zmian formatu zapisu. Sprawdzone po odtworzeniu i przeniesieniu między urządzeniami. Ranger21 i Muon zgodne przez 6 kroków z wektorami torch, skala LayerNorm(axis=1) zmienia się przy stałym gradiencie z GC.
- Shampoo liczy k i macierze Grama tylko dla osi dłuższych niż 1. Sześć kroków względem ShampooReference po squeeze, oba grafty i częstotliwości 1 i 2. Dla k=0 zostaje pełny krok graftu, także pęd Adama przy g=0. AdaFactor rozróżnia brak limitu i 0,999 w kroku 10000 (D-115).
- Kontrola czułości na kopiach poza repo, CPU. Brak oznaczenia W LayerNorm wykryły `test_unit_axes_lazy_restore`, `test_ranger21_vectors` i `test_muon_vectors` (ln-channel). Brak oznaczenia b LayerNorm (ln-channel) i W RMSNorm (rms-3d) wykryły dwa pierwsze. `test_shampoo_squeezed` (middle, po 4 porażki) wykrył k = ndim z warunkowaniem wszystkich osi oraz pominięcie osi jednostkowych tylko w wykładniku albo tylko w warunkowaniu. `test_adafactor_explicit_legacy_cap` wykrył traktowanie 0,999 jak None. Brak nowych Q i Z.

### Przegląd F3.22N-C — F3.22 i F3.22N

Sprawdzono `1ac53b0`, `0ee174a` i `a436f1a` (testy) oraz `8187149` i `d452f43` (naprawa, STATUS). Naprawy K-222, K-271, K-288, K-332, K-379–K-382, K-541 i K-542
są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test. Jedyny strażnik wartości to `beta2 != 0.999` w AdaFactor (D-113, niżej). Diff testów w N
to wyłącznie zdjęte markery xfail, asercje i tolerancje bez zmian. Późniejsze commity F3.22 zmieniają tylko komentarze. Kod zmieniono tylko w plikach z zakresu.
Publiczne API: nowy podpis `Muon` i znaczenie `beta2` w AdaFactor (D-113), `Sophia` zgłasza `ValueError` dla nieznanego `mode`. W repo nie ma innych wywołań
tych klas. Opis commita wyjaśnia wartości osobliwe (czynnik polarny UVᵀ) i obcinanie kroku Sophii. Nowe K-543, K-544, Q-32, Z-116 i Z-117. Dopisane trzy testy.

- **50 losowych kroków** (pkt 1, sonda poza repo, `a436f1a (clean)`). 5 ziaren × 50 kroków, losowe lr, β, ε, ρ, `update_freq`, graft, `relative_step`,
  ograniczenie β2 i tryb G/H. Parametry (3,), (4, 5), (6, 2) i (2, 3, 4), każdy opuszcza ok. 30% kroków, co 13. krok gradient zerowy, skale gradientu 1e-3…10.
  Kontekst warstwy z `lr_scale`, własnym `weight_decay` albo `decay_exempt`, `frozen` w krokach 10–14, `enable_weight_decay` losowo. Wyrocznie:
  `torch.optim.Adafactor` (1D i 2D, krok względny, grupy z lr i wd) oraz wzory numpy (krok stały, ograniczenie β2, 3D). Sophia i Shampoo z wzorów numpy
  napisanych od nowa, Shampoo z `scipy.linalg.fractional_matrix_power`. `torch.optim.Muon` z Newtonem–Schulzem podmienionym na float64 (ten sam kod bez bfloat16)
  na macierzach w układzie torch: szeroka i wysoka, nieoznaczone 3D, `Conv2D` i `Conv2DTranspose` z G=2, `Dense` w obu układach. Wektory (1D, biasy `Dense`,
  `Conv2D` i transponowanego `Dense`) przez `torch.optim.SGD` z ręcznym zanikiem. CPU float64, maks. względna różnica: AdaFactor 2,1e-15, Sophia 1,5e-15,
  Muon 2,1e-15 (macierze) i 2,4e-15 (wektory), Shampoo 4,2e-11 (eigh wobec potęgi ułamkowej scipy przy uwarunkowaniu do ok. 1e8). GTX 1060 float32:
  AdaFactor ≤ 7,2e-7, Sophia 8,0e-7, Muon 6,3e-7, Shampoo 1,8e-4. Biblioteka na CPU w float32 daje ten sam rząd (Shampoo 1,0e-4), więc to zaokrąglenia eigh.
- **NaN** (pkt 2). Shampoo (graft adam i sgd, `update_freq` 1 i 3, domyślne ε=1e-12) i Muon. Gradient 5×4 zerowy, rzędu 1, o uwarunkowaniu 1e8 i losowy,
  w skalach 1e-30…1e15, 6 kroków z zerowym gradientem w kroku 4. CPU float64, CPU float32 i GTX 1060: zawsze wynik skończony. Przy gradiencie rzędu 1
  i ε=1e-12 kierunek float32 ma cos 0,9997 z dokładnym, bo zaokrąglone wartości własne obcina podłoga `max(λ, ε)`. Duże wagi tylko przy grafcie SGD
  i gradiencie ≥ 1e6, zgodnie ze wzorem.
- **Wagi `ConvND`** (pkt 3). AdaFactor rozkłada tylko macierze, wagi 5D mają pełny drugi moment, jak mówi docstring (torch rozkłada dwie ostatnie osie).
  Sophia działa elementowo. Muon według D-110 (sonda wyżej, G=2, splot i splot transponowany). Shampoo, zgodnie z docstringiem, warunkuje każdą z k osi
  przechowywanego tensora, także osie długości 1: G=1 w `ConvND`, oś 1 biasu (F, 1), skale (1, C, 1, 1). Dla wag `Conv2D` G=1 wykładnik zmienia się
  z −1/8 na −1/10 przy prawie tym samym kierunku (cos ≥ 0,9996 wobec Shampoo na wagach torch (Cout, Cin, kh, kw)). Dla wektorów kierunek odbiega
  od Shampoo na wektorze torch: bias (F, 1) cos 0,95, skala BatchNorm2D 0,84 (K-544).
- **23 optymalizatory** (pkt 4). Każda klasa deleguje z deskryptorem `{"param", "layer"}`. Zanik przed krokiem w 22 klasach, LAMB w kierunku (D-108).
  Żadna klasa nie używa `self.t` w korekcji ani w harmonogramie: AdaFactor i Shampoo liczą kroki parametru, Sophia i Muon nie mają korekcji.
- **K-541** (pkt 5). Wyrocznia numpy z semantyką kodu autorów dla 1D (bez GC, `unit_norm` z jedną normą) na spłaszczonych parametrach, jak w przeglądzie
  F3.21a-C. 27 biasów i skal z `Conv2D`, `Conv2DTranspose`, `Dense`, `RNNCell`, `GRUCell`, `LSTMCell`, BatchNorm (4D i 2D), GroupNorm i InstanceNorm,
  `lr_scale` i `weight_decay` warstwy, 20% kroków bez gradientu, RAdam i Adam, norm loss, obcinanie, Lookahead i EMA. 5 × 50 kroków: CPU float64 ≤ 2,3e-15
  (wagi i EMA), GTX 1060 float32 ≤ 1,2e-6. Wszystkie biasy i skale z listy D-111 mają `unit_axes == ()`. Poza D-111 bez oznaczenia zostają `LayerNorm` (W, b),
  `RMSNorm` W, tabele `rel_bias` i `relative_bias_table`, tokeny `ClassEncoding` i uczona `PositionalEncoding.P`. Tabele i tokeny mają w torch te same
  2 albo 3 osie, więc GC jest zgodne z kodem autorów. `LayerNorm` z osią bez ostatniej ma jednak osie długości 1 i powtarza objaw K-541 (K-543).
  Muon na transponowanym `Dense` (3 → 6) skaluje lr przez √2 jak `torch.optim.Muon` dla (6, 3) (sonda i `test_muon_matrix[dense-transposed]`).
- **Kontrola czułości** (kopia poza repo z `git archive`, oba pliki testów razem ze `slow`, CPU, każda zmiana osobno, w nawiasie liczba testów, które padły).
  Z promptu T: hesjan obcięty zamiast kroku (5), wykładnik −1/2 (5), EMA zamiast sumy (5), brak obcinania RMS (3), jedna iteracja NS mniej (12), zamienione
  osie średnich wierszy i kolumn (3), transponowany `Dense` bez przeniesienia jednostki (4), brak oznaczenia biasu splotu (10) i biasu `Dense` (4), () jak zwykłe
  osie (13). Własne, wykryte: bufor z tłumieniem dla wektorów Muona (3), skala lr √(B/A) (11), zanik Muona po kroku (1), wektory bez Nesterova (3), globalny t
  w AdaFactor (1), zanik AdaFactor z krokiem względnym (1), odświeżanie Shampoo według globalnego t (1), graft Adam bez korekty (3), suma zamiast średniej
  w Sophii H (1), zanik Sophii po kroku (1), brak oznaczeń LSTM (2), GroupNorm (2) i biasu splotu transponowanego (7), delegowanie Shampoo bez warstwy (6),
  brak zabezpieczenia zerowej macierzy w AdaFactor (3), brak podłogi normy w NS (2), Gram bez εI (5), zmieniony współczynnik NS (11). **Nie wykryto:** zaniku
  Muona z lr przeskalowanym przez √max(1, A/B) (testy zaniku mają macierze kwadratowe albo wd=0), podłogi RMS 1e-6 zamiast 1e-3 w kroku względnym (wagi
  w testach mają RMS > 1e-3), Shampoo bez podłogi wartości własnych (testy mają ε ≥ 0,01) i pominiętego ograniczenia `beta2` w AdaFactor (Z-117).
- **Dopisane testy** w `tests/nn/optim/test_optimizers.py` (CPU, 4 przypadki). `test_muon_decay_uses_unadjusted_rate`: macierz (6, 3) i (3, 6) z jednostką
  na osi 1. Różnica kroku z zanikiem i bez to lr·wd·θ, jak `param.mul_(1 - lr*wd)` w `torch.optim.Muon`, choć krok ma skalę √2.
  `test_adafactor_relative_step_zero_weights`: wagi zerowe 2×3 i 3 przez 4 kroki jak `torch.optim.Adafactor` (podłoga eps2 = 1e-3).
  `test_shampoo_rank_one_default_epsilon`: gradient s·uvᵀ z domyślnym ε=1e-12, krok to dokładnie lr·G. Każdy przechodzi na obecnym kodzie i wykrywa jedno
  z trzech pierwszych niewykrytych uszkodzeń (3/3). Test podłogi RMS wykrywa też zamianę osi średnich.
- **Drobne.** (1) AdaFactor rozpoznaje dawny domyślny argument przez `self.beta2 != 0.999` (`adafactor.py:66`, D-113): jawne `beta2=0.999` nie ogranicza
  harmonogramu, każda inna wartość tak. Żaden test tego nie sprawdza (Z-117). (2) Nieaktualne komentarze w testach o zasłanianiu przez K-222 i K-380
  (`_STRUCTURED_CASES`, `test_adaptive_zero_gradient_decay`, `test_structured_decay_uses_old_weights`). (3) `self.t` w AdaFactor, Sophii, Shampoo i Muonie
  jest liczone i zapisywane w stanie, ale nieużywane. (4) Opis commita nie mówi, że współczynniki NS (3,4445; −4,775; 2,0315) celowo nie zbiegają do 1,
  tylko dają wartości osobliwe ok. 0,5–1,5 (stąd przedział 0,65–1,35 w teście). (5) „Ostatni numer” w §8 wskazywał Z-114 (poprawione). Zadanie bez poda
  i bez AMP, w zakresie brak `slow` z `gpu`.

### F3.22N — naprawa ostatnich czterech optymalizatorów

- Kod i zdjęcie markerów w `8187149`. W testach zmieniono wyłącznie oznaczenia xfail (126 przypadków). Wszystkie 23 optymalizatory L4. K-270 zamknięte wcześniej, K-271, K-288 i K-332 zamknięte dla wszystkich klas. Cztery klasy zachowują warstwę przy delegowaniu i stosują zanik od starych wag. K-272 (odtwarzanie stanu optymalizatora) pozostaje na F4.
- AdaFactor (K-222, K-381, K-542) używa lokalnego t, obcina RMS kierunku do 1 i zabezpiecza oba dzielenia dla zerowego gradientu. Względny krok to min(lr, 1/√t)·max(0,001, RMS(w)), stały to lr. Sophia (K-379) obcina iloraz m/max(h, ε) do ±ρ. Shampoo (K-382) sumuje iloczyny od εI, co update_freq aktualizacji parametru oblicza potęgi −1/(2k) przez eigh i używa lokalnego t w korekcji Adama.
- Muon (K-380, D-112, D-113) ortogonalizuje kierunek z tłumionego pędu na macierzy jednostka × reszta. Wektory dostają pęd SGD bez tłumienia. K-541 zamknięte w dziewięciu warstwach i wspólnym pomocniku Ranger21 i Muona, bez zmian formatu zapisu.
- Dodatkowe sondy na CPU float64. Po 7000 krokach AdaFactor maksymalny błąd bezwzględny drugiego momentu względem wzoru poniżej 4e-16. Muon na skalarze i wektorze (1, 3) bez Nesterova zgodny z SGD z oddzielnym zanikiem. Muon na trzech układach wag z zanikiem i lr_scale warstwy, z Nesterovem i bez, po 50 kroków (300 porównań z wielomianem na wartościach osobliwych), maksymalny błąd bezwzględny 5,33e-15.
- GTX 1060, `d497e47 + uncommitted changes` (kod z `8187149`). Przy aktywnym autocast obie macierze odwrotnych pierwiastków Shampoo pozostały float32 i były zgodne z NumPy float64 (atol=2e-5). Pierwszy wąski przebieg GPU przerwany po braku postępu. Z osobnym CUPY_CACHE_DIR w obu plikach 85 GPU i 4 slow CPU passed (15,44 s). Pełne `pytest -m gpu` wymaga nowego poda, bo `j3c526au4kieo1` ma w MCP stan EXITED. W zakresie brak slow GPU. Bez nowych K, Q i Z.

### F3.22 — testy AdaFactor, Sophia, Shampoo, Muon i wektorów D-111

- T bez zmian biblioteki, API ani decyzji. F3.22 pozostaje L0 do napraw. W obu plikach testów razem z GPU i slow 508 passed, 126 strict xfailed. Pierwsze przyczyny z raportu pytest to K-222 (7), K-271 (3), K-288 (1), K-332 (24), K-379 (7), K-380 (19), K-381 (3), K-382 (7), K-541 (54), K-542 (1).
- `tests/nn/optim/test_optimizers.py` i `tests/helpers/optimizers.py`. [AdaFactor](https://arxiv.org/pdf/1804.04235) ze względnym krokiem min(lr, 1/√t) jak torch.optim.Adafactor, bez niego stały lr. K-222 zasłania K-381 i K-542. Przy domyślnym harmonogramie β₂=1−t^(−0,8). [Sophia](https://arxiv.org/pdf/2305.14342) równanie 6 po przeskalowaniu, G z g² dla próbki, H ze średniej g² jak w API biblioteki. [Shampoo](https://arxiv.org/pdf/1802.09568) alg. 2 z εI, odświeżanie co update_freq lokalnych kroków, do pierwszego odświeżenia I. Długość kroku z SGD albo torch.optim.Adam. `test_shampoo_local_adam_graft` izoluje K-288 przed pierwszym odświeżeniem. Po korekcie wzorów sprawdzić K-271 także w Muon i lokalne kroki w AdaFactor.
- torch.optim.Muon 2.15.0+cpu liczy Newtona–Schulza w bfloat16. Porównanie pojedynczego kroku w normie (12% z uwagi na bfloat16) uzupełnia ścisłe porównanie po każdym kroku ze wzorem na wartościach osobliwych w pełnej precyzji. Macierze według D-111, osobno ścieżka wektorowa Q-31. K-380 zasłania K-541 dla biasów. `test_unit_axes.py` sprawdza oznaczenia wektorów osobno, żeby stare wiersze wag pozostały aktywne. W LSTM pamiętać o bi…bg i ubi…ubg. RangerReference dostaje spłaszczone parametry. Dodatkowe próby izolują GC i norm loss.
- Kopia poza repo z tymczasowymi poprawkami, oba pliki z `--runxfail` 634 passed łącznie z GPU i slow. GTX 1060, `cb98207 + uncommitted changes`, osobny CUPY_CACHE_DIR po przerwaniu próby bez postępu. Bez poda, brak slow GPU w zakresie.
- Kontrola czułości na tej kopii 10/10. `test_sophia_clips_direction` wykrył obcinanie hesjanu, `test_shampoo_tensor_roots` wykładnik −1/2 oraz EMA zamiast sumy, `test_adafactor_rms_clip` brak obcinania RMS, `test_adafactor_second_moments` zamianę wierszy i kolumn. `test_muon_matrix` wykrył jedną iterację mniej i brak przeniesienia jednostki transponowanego Dense na przód. `test_ranger21_conv_bias_moves` wykrył zerowanie gradientu biasu splotu przez GC, `test_ranger21_vectors[dense]` centrowanie biasu Dense, `test_vector_reduction_axes` potraktowanie () jako zwykłych osi.

### Przegląd F3.21a-C — F3.21a

Sprawdzono `dcb998c` (testy) i `e86ce64` (naprawa). Naprawy K-538–K-540 są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test. Diff testów w N to wyłącznie
zdjęte markery xfail. Kod zmieniono tylko w plikach z zakresu: `Parameter` (sam atrybut), BaseOptimizer, Ranger21, docstringi AdaNorm i Adan oraz siedem warstw z pkt 1.
Publiczne API: atrybut `Parameter.unit_axes` (D-110). Reszta to metody prywatne (`_unit_reduce_axes`, `_parameter_entries`, `_centralize_grad(param)`). Opisy commitów
poprawnie wyjaśniają przyczynę. Nowe K-541, Q-30 (→ D-111), Z-113 i Z-114 (przyjęte). Dopisany jeden test.

- **50 losowych kroków** (pkt 1, sonda poza repo, `e86ce64 (clean)`). Wyrocznia w numpy float64 przepisana z lessw2020/Ranger21 (`centralize_gradient`, `unit_norm`,
  norm loss 2·1e-4·(1 − 1/(‖w‖ + ε))) z zanikiem D-063, rdzeniem RAdam albo Adam (D-072), zwykłym obcinaniem, Lookahead z licznikiem parametru i EMA. Wyrocznia nie czyta
  `unit_axes`, tylko dostaje wagi i gradienty w układzie torch: `ConvND` jako (G·Cout_g, Cin_g, *k), `ConvTransposeND` tak samo po zamianie osi 1 i 2, `Dense` (out, in),
  a transponowany po `.T`. Conv2D (G 1 i 2), Conv2DTranspose (G 1 i 2), Dense w obu układach, każda z 4 kombinacji `use_gc` × `use_norm_loss`. 5 ziaren × 50 kroków z losowymi lr,
  β, ε, wd, k, α, `ema_decay`, `use_radam` i obcinaniem, ok. 20% kroków bez gradientu. CPU float64: maks. względna różnica wag i EMA ≤ 6,6e-16. GTX 1060 float32: ≤ 1,5e-6.
  Ta sama sonda z jednostką z samego kształtu (stan sprzed zadania) daje 3e-5 (sam norm loss) do 8e-2 (GC) we wszystkich wariantach poza `Dense` (out, in).
- **Trwałość `unit_axes`** (pkt 2). Osie są takie jak w zwykłym modelu po `to` (test GPU), po `deepcopy`, po `state_dict` wczytanym do niezainicjalizowanego modelu z pierwszym
  forwardem i w `CheckpointBlock` (leniwa inicjalizacja przez rozgrzewkę). 5 kroków modelu z `CheckpointBlock` i bez niego daje te same wagi. Delegowanie do `layer.optimizer`
  (optymalizator globalny z innym lr i bez GC) daje te same wagi co bezpośredni krok. Nieoznaczone parametry 1D i 2D, także (1, 4) i (4, 1), po 7 krokach są bit w bit jak
  `ranger21.py` z `0acf700`. Dla nieoznaczonych 3D i 4D zmienia się tylko norm loss (5e-5), zgodnie z D-110.
- **Lista warstw** (pkt 3). Obejmuje każde `Parameter(` w `nn/layers` i `nn/transformer`. Brakuje `nn/normalization/weightnorm.py`: `v` ma układ owijanej wagi, a `g` kształt
  normy. Klasa jest dziś niesprawna (K-097, F3.26), Z-114. Lista nazywa biasy i skale normalizacji wektorami, ale w bibliotece mają co najmniej 2 osie: bias splotu (F, 1),
  bias `Dense` i komórek rekurencyjnych (1, out), skale Batch/Group/InstanceNorm (1, C, 1, …) albo (1, C). Bez oznaczenia trafiają do GC i norm loss jak macierze (K-541).
- **Docstringi i zamiana EMA** (pkt 4). Wszystkie odstępstwa z K-540 są opisane. AdaNorm: stałe γ = 0,95, sprzężony L2, ε dodawane do v w miejscu. Adan: `no_prox=True`,
  licznik parametru zamiast `group['step']`. Ranger21: RAdam, EMA i obcinanie jako dodatki, brak softplus i normalizacji gradientu, globalny licznik Lookahead z `lookahead_mergetime=5`.
  Zamiana po `zero_grad` działa dla parametru, deskryptora i parametru `frozen`. Zamrożonej warstwy nie sprawdzał żaden test, dopisany niżej.
- **Nowy błąd K-541** (sprzed zadania). Pod GC bias splotu (F, 1) dostaje gradient dokładnie 0 (średnia po osi długości 1), więc przy domyślnym `use_gc=True` się nie uczy.
  Bias `Dense` i skale normalizacji są centrowane między neuronami albo kanałami. Kod autorów dostaje te parametry jako wektory torch i GC pomija. Szczegóły w §6, decyzja Q-30.
- **Kontrola czułości** (kopia poza repo, oba pliki testów bez slow, CPU i GTX 1060, każda zmiana osobno). Wykryte wszystkie zmiany z promptu T: GC po osiach 1…n−1, norm loss po osi 1,
  utrata osi przy `to` (tylko testy GPU), `Dense` transponowany bez oznaczenia, zamiana tylko z gradientem i bez zamrożonych. Wykryte też 13 z 14 własnych: `ConvTransposeND` (0, 1),
  `ConvND` (0,), brak oznaczenia U w GRU i LSTM, `Whh` w RNN i `Wo` w MHA, nieoznaczone redukowane tylko po osi 1, domyślna jednostka na ostatniej osi, centrowanie wektorów,
  zamiana tylko dla gołych parametrów, norma bez pierwiastka, domyślne `unit_axes = (0,)` w `Parameter`, zamiana bez zapisu wag treningowych. **Nie wykryto:** zamiany EMA,
  która pomija parametry zamrożonej warstwy.
- **Dopisany test** `test_ranger21_swap_with_frozen_layer` (`tests/nn/optim/test_optimizers.py`, CPU). Krok, `zero_grad`, `layer.frozen = True`, zamiana z deskryptorami warstwy
  i powrót. Przechodzi na obecnym kodzie i wykrywa pomijanie zamrożonej warstwy, wymaganie gradientu oraz zamianę bez zapisu wag treningowych.
- **Drobne.** (1) Docstring Ranger21 opisuje odstępstwo dla 3D tylko przy wagach nieoznaczonych. Filtr `Conv1D` w układzie torch też jest 3D (out, in, k), a `unit_norm` autorów
  liczy wtedy normę tylko po `in`, biblioteka po całym filtrze. (2) Gdy `unit_axes` obejmuje wszystkie osie, `_unit_reduce_axes` zwraca pustą krotkę i GC zeruje gradient
  (g − mean po () = 0). Żadna warstwa tak dziś nie oznacza, ale to ważne przy Q-30. (3) Zamiana w optymalizatorze globalnym pomija parametry delegowane do `layer.optimizer`,
  bo ich EMA jest w optymalizatorze warstwy. Zgodne z D-110, docstring tego nie mówi. (4) Test leniwego odtworzenia wywołuje `initialize` jawnie. Ścieżkę przez pierwszy
  forward sprawdziła tylko sonda.

### F3.21a — jednostki wag i zamiana EMA (D-110)

- T (`dcb998c`). Oba pliki `test_unit_axes.py` i `test_optimizers.py` bez slow, CPU i GTX 1060 razem na `0acf700 + uncommitted changes`. 452 passed, 0 failed, 44 xfailed. K-539 obejmuje 37 przypadków oznaczeń oraz 5 porównań z torch przez 6 kroków, K-538 dwie zamiany po zero_grad. Dwa przypadki bez EMA przechodzą. K-540 z lektury.
- Układy wag w nn. Dense (out, in) ma (0,), transponowany (in, out) ma (1,). ConvND (G, Cout_g, Cin_g, *k) ma (0, 1), ConvTransposeND (G, Cin_g, Cout_g, *k) ma (0, 2). ConvLSTMCell.gate_conv i ConvPatchEmbedding.proj korzystają z Conv2D, PatchEmbedding.projection i PatchMerging.reduction z Dense, DepthwiseSeparableConv2DTranspose z Conv2DTranspose i Conv2D. WindowAttention używa Dense.
- RNNCell (Wxh, Whh), GRUCell i LSTMCell (W i U bramek) oraz MultiHeadAttention (Wq, Wk, Wv, Wo) mnożą x @ W, więc wyjścia leżą na osi 1 także dla kwadratowych macierzy. Embedding (słownik, wymiar) i PositionalEncoding (pozycja, wymiar) mają wiersze na osi 0. Bez oznaczenia pozostają biasy (także względne), wektory, pojedyncze tokeny ClassEncoding (1, 1, d) i skale elementowe normalizacji (Batch/Group/InstanceNorm (1, C, 1, …), LayerNorm i RMSNorm według normalizowanych wymiarów). Skale nie są filtrami ani macierzami projekcji.
- Kontrola na kopii poza repo (`0acf700 + uncommitted changes`, CPU i GTX 1060). Po tymczasowej poprawce 46 nowych przypadków passed. GC po 1…n−1 wykrył `test_ranger21_unit_axes[grouped]`, normę tylko po 1 wszystkie 5 wariantów tego testu. Utratę osi przy to wykrył `test_unit_axes_device_round_trip` dla obu Dense, brak oznaczenia transpozycji `test_unit_axes_lazy_restore[dense-transposed]`. Wymaganie gradientu oraz osobno pomijanie frozen wykryły oba warianty wejścia `test_ranger21_swap_after_zero_grad` z EMA.
- N. Warstwy odtwarzają `Parameter.unit_axes` przy inicjalizacji, format zapisu bez zmian. GC i norma korzystają z `BaseOptimizer._unit_reduce_axes`. Norma to pierwiastek z sumy kwadratów, także dla więcej niż dwóch osi. Zamiana EMA wspólnie ze step rozpakowuje deskryptory, a tylko step filtruje według gradientu i frozen. Opisy AdaNorm, Adan i Ranger21 porównano z K-540. K-272 (stan optymalizatora) nadal w F4. Bez nowych K, Q ani Z.
- Dodatkowa sonda float32 na GTX 1060 (`dcb998c + uncommitted changes`). Wagi i EMA zgodne z RangerReference po każdym z 6 kroków dla Conv2D (G=1 i 2), Conv2DTranspose (G=2), transponowanego Dense i nieoznaczonego parametru 3D.

### Przegląd F3.21N-C — F3.21 i F3.21N

Sprawdzono `431ca8e` (testy), `3682ee5` (naprawa) i `b20dd37` (STATUS). Naprawy K-333, K-374, K-375, K-378, K-383, K-531–K-537 i części K-270, K-271, K-288, K-332
są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test. Diff testów w N to wyłącznie usunięte markery xfail i ich pomocniki (`_known`, `_FORMULA`,
`_DECAY`, `_FROZEN`, `_factories`), asercje i tolerancje bez zmian. Kod zmieniono tylko w dziesięciu plikach z zakresu. Publiczne podpisy bez zmian, doszedł atrybut
`AdaBound.initial_lr` i prywatny `_get_weight_decay`. Opis commita poprawnie wyjaśnia pierwszy krok Adan (g₁ − 0 = g₁). Nowe K-539, K-540, Q-29 (→ D-110) i Z-112 (przyjęta).
Dopisane trzy testy.

- **50 losowych kroków** (pkt 1, 4 i 5, sonda poza repo, `b20dd37 (clean)`). Wyrocznie w numpy float64 przepisane z kodu autorów, nie z `tests/helpers`:
  sail-sg/Adan (`_single_tensor_adan`, `no_prox=True`), qhoptim QHAdam(W) (wagi `beta_weight`), google/automl Lion, shivram1987/AdaNorm `CIFAR10/AdamNorm.py`,
  Ranger lessw2020 (RAdam z progiem 5 i Lookahead z licznikiem parametru), podzbiór lessw2020/Ranger21 (GC, zanik, norm loss z `unit_norm`, rdzeń Adam bez PNM
  i softplus albo RAdam jak torch), Luolc/AdaBound, TFA LAMB. 5 ziaren × 50 kroków, losowe lr, β, ε (1e-8…1e-2) i wd (0…0,2). Cztery parametry o kształtach
  (3,), (4, 5), (2, 3, 4) i (2, 3, 2, 2), każdy opuszcza ok. 30% kroków. Warstwy z `lr_scale` 0,5, `decay_exempt`, własnym `weight_decay` i `frozen` w krokach 10–19.
  Gradienty w skalach 1e-3…10. AdaBound i LAMB ze zmianą lr przez `BaseScheduler.set_new_value` w krokach 15, 30 i 40. AdaNorm w obu trybach `use_plus`, z korektą
  i bez, z γ 0,95 i losowym. Ranger21 we wszystkich 32 kombinacjach `use_gc`, `use_radam`, `use_norm_loss`, `use_ema` i `use_clip` (losowe `clip_value` i `clip_norm`
  albo None), porównanie wag i EMA. CPU float64: maks. względna różnica ≤ 2,7e-15 we wszystkich klasach i kombinacjach. GTX 1060 float32: ≤ 1,8e-6, tyle samo
  co biblioteka na CPU w float32, więc to zaokrąglenia.
- **Różnice względem kodu autorów zgodne z decyzjami.** Liczniki lokalne zamiast `group['step']` w Adan i globalnego `lookahead_step` (`mergetime` 5) w Ranger21.
  Zanik D-063 zamiast proksymalnego w Adan (domyślne `no_prox=False`: θ/(1 + lr·wd) po kroku), stabilizowanego w Ranger21 i sprzężonego L2 w AdamNorm.
  AdamNorm autorów dodaje ε do v w miejscu w każdym kroku (`exp_avg_var.add_(eps)`), więc v ma podłogę ok. ε/(1−β₂). Wyrocznia z tym zachowaniem różni się
  o 0,15–0,24 względnie. D-109 przyjęło ε tylko w mianowniku, a z tą wersją wynik jest zgodny. Docstringi tych różnic nie opisują (K-540).
- **β w Adan** (pkt 2). Konwencja zgodna z kodem autorów: β zachowania, domyślnie 0,98, 0,92 i 0,99 (w publikacji 0,02, 0,08 i 0,01). Docstring opisuje
  każdą β (gradient, różnica, kwadrat) i odwrotny zapis publikacji. Pierwsza różnica 0, jak `neg_pre_grad = −g₁` u autorów.
- **Lookahead** (pkt 3). Przy pomijanych krokach i `frozen` synchronizuje według licznika parametru, jak oryginalny Ranger (`state['step'] % k`), sonda zgodna.
  Po `load_state_dict` stan ginie, także przy wczytaniu do tej samej instancji (K-272, F4): wolne wagi, EMA, momenty i liczniki startują od nowa.
  Po 4 krokach z k=3 różnica 0,16 względem przebiegu bez przerwy (Ranger i Ranger21). Dopisano do K-272.
- **`_get_weight_decay`** (pkt 4). Ta sama logika co dawne `_apply_weight_decay`, kolejność sprawdzeń nie zmienia wyniku. Pełny `pytest` przechodzi,
  a pominięcie `weight_decay_scale` warstwy wykrywa 12 testów, w tym AdamW i delegowanie SGD.
- **Docstringi** (pkt 5). AdaNorm i Ranger21 podają publikację, kod autorów, wzór i konwencję β. AdaNorm mówi, że `use_plus` nie zmienia wyniku. Ranger21 wymienia brak
  PNM, AGC, stabilizowanego zaniku i harmonogramu lr. Nie mówi, że RAdam, EMA wag i zwykłe obcinanie to dodatki spoza Ranger21, ani że autorzy domyślnie
  stosują softplus mianownika i normalizację gradientu. Różnice AdamNorm i Adan opisane wyżej (K-540).
- **Nowy błąd K-539.** GC i norm loss w Ranger21 wyznaczają jednostkę z samego kształtu (osie 1…n−1 i oś 1). Dla `Dense` (out, in) to neuron. Wagi `ConvND` mają
  kształt (G, Cout_g, Cin_g, *k): przy G=1 GC odejmuje jedną średnią z całego tensora (po GC średnie filtrów od −1,67 do 1,36 zamiast 0), a norm loss
  liczy normę po filtrach wyjściowych. Dla tensora 4D `unit_norm` autorów daje różnicę 3–7e-5 po 50 krokach. Q-29 → D-110, zadanie F3.21a.
- **Kontrola czułości** (kopia poza repo, CPU, `test_optimizers.py`, każda zmiana osobno; w nawiasie liczba testów, które padły). Wykryte: Lookahead z globalnym
  licznikiem (Ranger 3, Ranger21 3), norm loss po osi 0 (3) i z lr optymalizatora zamiast lr parametru (2), GC po osi 0 (7), EMA przed synchronizacją (1),
  warunek AdaNorm ze starą średnią normy (3), norma AdaNorm z wierszy (1), proksymalny zanik Adan (6), zanik Lion po kroku (3), granice AdaBound z lr warstwy (2),
  LAMB bez warstwy w zaniku (5), `_get_weight_decay` bez `weight_decay_scale` warstwy (12), Adam w Ranger21 bez korekty v (4), pominięte `clip_norm` (1),
  zamienione ν₂ w QHAdam (8). **Nie wykryto:** pierwszego `prev_grad` Adan bez kopii (aliasuje bufor gradientu), obcinania przed centralizacją w Ranger21 (testy
  z GC mają |g| < `clip_value` = 1) i norm loss bez ε (różnica tylko przy zerowej normie jednostki).
- **Dopisane testy** w `tests/nn/optim/test_optimizers.py` (CPU, 3 przypadki). `test_adan_previous_gradient_survives_buffer_reuse`: gradient zmieniany w miejscu
  między krokami (backward zapisuje pierwszy wkład bez kopii, `Tensor._accumulate_grad`), 5 kroków jak `AdanReference`. `test_ranger21_centralizes_before_clipping`:
  GC z `clip_value` 0,3 i `clip_norm` 0,4, 6 kroków jak `RangerReference`. `test_ranger21_norm_loss_keeps_zero_units`: zerowy wiersz wag i zerowy bias z norm loss,
  wynik skończony i jak wyrocznia. Każdy przechodzi na obecnym kodzie i wykrywa swoje uszkodzenie (3/3).
- **Drobne.** `Ranger.step_counter` i `Ranger21.step_counter` po naprawie nie są używane ani zapisywane w stanie. `_get_weight_decay` ma jednozdaniowy docstring
  bez Args i Returns. Zadanie bez poda i bez AMP, w zakresie brak `slow` z `gpu`.

### F3.21N — naprawa optymalizatorów (`3682ee5`)

- Siedem klas F3.21, AdaBound, LAMB i wspólne rozstrzyganie zaniku w BaseOptimizer. D-063, D-072, D-108 i D-109. Bez zmian publicznych podpisów. Zdjęte oznaczenia xfail dla 130 przypadków CPU i 14 GPU, bez zmian asercji i tolerancji. Plik optymalizatorów na CPU 407 passed.
- Ranger21 liczy EMA od wag po synchronizacjach w krokach 2 i 4. Test zamiany w obie strony przechodzi z EMA i bez niej (K-095). Dodatkowa próba CPU z k=2, lr=0,1, α=0,5 i ema_decay=0,5 potwierdziła zamianę 1,9 ↔ 1,925 po synchronizacji, po wyzerowaniu gradientów wykryła K-538 (Z-111). Adan zachowuje poprzedni gradient także przy ponownym użyciu bufora (1 → 3, d₂ = 2·(1−β₂)).

### F3.21 — testy optymalizatorów

- `tests/nn/optim/test_optimizers.py`, wyrocznie torch CPU w `tests/helpers/optimizers.py`. [Adan](https://github.com/sail-sg/Adan/blob/main/adan.py) z β zachowania (0,92 w kodzie odpowiada 0,08 w publikacji), [QHAdam](https://facebookresearch.github.io/qhoptim/_modules/qhoptim/pyt/qhadam.html), [Lion](https://github.com/google/automl/blob/master/lion/lion_pytorch.py), [AdamNorm](https://arxiv.org/pdf/2210.06364) alg. 2, `torch.optim.RAdam` + [Lookahead](https://arxiv.org/abs/1907.08610). Dla [Ranger21](https://arxiv.org/pdf/2106.13731) porównano też [kod autorów](https://github.com/lessw2020/Ranger21/blob/main/ranger21/ranger21.py). Obie klasy AdaNorm i Ranger21 nie mają docstringu. Założenia testów w Q-28 (przyjęte jako D-109). Bez zmian decyzji i kodu biblioteki.
- D-108 zastępuje D-063 w zaniku LAMB. Zmienione oczekiwania tylko dla LAMB w `test_adaptive_decay_uses_old_weights`, obu wierszach `test_adaptive_frozen_steps_leave_no_state` i dodatkowo `test_adaptive_zero_gradient_decay[LAMB-True]` (przy g=0, wd>0 i niezerowych wagach iloraz norm skraca wd, wynik 0,9θ przy lr=0,1). Wszystkie cztery strict xfail K-532. Wyrocznia zachowuje lokalny licznik. AdaBound ma osobny test zmiany LR przez BaseScheduler i stałych granic przy ustawieniach warstwy.
- Wyniki wierszy nowych lub zmienionych (passed/xfailed). CPU 6 kroków 0/14, gradient co drugi krok 0/7, lr warstwy 0/14 (K-374, K-375, K-378, K-383, K-333, K-288, K-533, K-535). Zanik przy g=0 11/4, zanik z konstruktora przy ustawieniach warstwy 0/6 (K-270, K-532). Stare wagi 0/8, frozen 0/16 (również K-271, K-288, K-532). Delegowanie 0/42 (K-332). Adan, QHAdam(W), Lion i AdaNorm osobno 0/7 (K-374, K-375, K-378, K-533). Oba Rangery osobno 3/8 (K-333, K-383, K-534–K-536). AdaBound 2/1 (K-531), LAMB 3/3 (K-532). GTX 1060, `b663e3f + uncommitted changes`, 5 kroków float32 0/14 jak dla 6 kroków CPU.
- Na kopii poza repo po tymczasowych poprawkach `--runxfail` całego pliku 407 passed CPU i 40 passed GTX 1060 (`b663e3f + uncommitted changes`, osobny katalog CUPY_CACHE_DIR w TEMP po zastoju przy zapisie cache). Po korekcie wzorów sprawdzić liczniki K-288 i kolejność zaniku K-271. W Ranger21 K-535 zasłania K-536, a próg K-383 zasłania K-534 i zapis Lookahead K-333. Osobne próby z pierwszym niezerowym gradientem w t=1,5,6, synchronizacje w t=2,4 i porównanie EMA po każdym kroku.
- Kontrola czułości na tej kopii (17 pojedynczych zmian, wszystkie wykryte). `test_adan_first_difference_is_zero` wykrył Δg₁=g₁, `test_adan_second_moment_uses_extrapolated_gradient` odwrotne β₂. `test_qhadam_unit_nus_match_adam` wykrył pominięcie każdej korekty osobno w obu klasach. `test_lion_stores_beta2_momentum` wykrył stan z β₁. Dla obu Rangerów `test_ranger_lookahead_and_ema` wykrył przesunięcie synchronizacji o krok i brak zapisu wolnych wag, `test_ranger_radam_core` próg 4. `test_adabound_scheduler_bounds` wykrył brak skalowania i skalowanie przez lr warstwy z lr_scale. `test_lamb_decay_inside_trust_ratio` wykrył zanik poza ilorazem i pominięcie decay_exempt warstwy.

### Przegląd F3.20N-C — F3.20 i F3.20N

Sprawdzono `b5ef2e6` (testy), `db7e63d` (naprawa) i `f6d7279` (STATUS). Naprawy K-297, K-376, K-377, K-529, K-530 i części K-270, K-271, K-288, K-332, K-383
są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test. Wzory zgadzają się z `torch.optim` (Adagrad, Adadelta, RMSprop, NAdam, RAdam)
i z kodem autorów AdaBound. Diff testów w N to wyłącznie usunięte markery xfail i nieużywany już pomocnik `_known`, asercje i tolerancje bez zmian.
Zmiany kodu dotyczą tylko ośmiu plików z zakresu. Nowy argument `Nadam(momentum_decay=4e-3)` i zanik `RMSProp` włączony w konstruktorze opisuje D-072.
Opis commita poprawnie wyprowadza ρ_t (ρ_∞ = 2/(1−β₂) − 1, wariancja skończona dla ρ_t > 4, PyTorch > 5) i różnicę obu wersji NAdam. Nowe K-531, K-532, Q-27
(→ D-108), Z-109 (przyjęta). Dopisane dwa testy.

- **50 losowych kroków** (pkt 1, sonda poza repo, `f6d7279 (clean)`). Każda klasa, 5 ziaren × 50 kroków, losowe lr, β, ε (1e-8…1e-2), `momentum_decay`,
  `final_lr` i `gamma`. Cztery parametry o różnych kształtach, każdy opuszcza ok. 30% kroków, jeden z `lr_scale` 0,5, jeden z `decay_exempt`, jeden
  `frozen` w krokach 10–19. Zanik oddzielny od starych wag (D-063), dla RAdamW przez `torch.optim.RAdam(decoupled_weight_decay=True)`. Gradienty
  w skalach 1e-3…10, więc granice AdaBound obcinają z obu stron. Wyrocznie: `torch.optim`, a dla AdaBound i LAMB własne przepisanie kodu autorów
  (nie pomocników z `tests/helpers`). CPU float64 (torch float64): maks. względna różnica 9e-14 lub mniej dla wszystkich ośmiu klas. GTX 1060 float32
  (torch float32): 6e-6 (AdaGrad) … 4,6e-4 (RMSProp przy ε=1e-8), te same wartości co biblioteka na CPU w float32, więc to zaokrąglenia, nie błąd GPU.
- **Oficjalne AdaBound i LAMB** (pkt 2, przeczytane: `Luolc/AdaBound/adabound/adabound.py`, `tensorflow_addons/optimizers/lamb.py`). `AdaBoundReference`
  zgadza się z kodem autorów przy stałym lr: korekta √(1−β₂ᵗ)/(1−β₁ᵗ) w kroku, obcinanie lr·…/(√v + ε) i mnożenie przez nieskorygowane m. Autorzy skalują
  jednak granice przez `final_lr · lr / base_lr`, więc idą one za schedulerem, a biblioteka tego nie robi (K-531). Zanik w AdaBound autorów to L2 w gradiencie,
  w bibliotece oddzielny (D-063). `LAMBReference` odtwarza TFA bez zaniku: korekta momentów, ε poza pierwiastkiem, iloraz ‖θ‖/‖u‖ z 1 przy zerowej normie.
  Dwie różnice wynikają z D-063 i nie są opisane w docstringu pomocnika. TFA liczy potęgi β z globalnego `iterations`, a biblioteka i pomocnik z licznika parametru.
  TFA dodaje wd·θ do u **przed** ilorazem norm, więc zanik też jest skalowany przez ‖θ‖/‖u + wd·θ‖. Biblioteka odejmuje lr·wd·θ osobno. Siła zaniku
  różni się więc o czynnik rzędu ilorazu norm (Q-27). Testy nie kopiują wyniku biblioteki, ale w części z zanikiem sprawdzają D-063, a nie TFA.
- **`frozen`, `decay_exempt` i ustawienia warstwy** (pkt 3). Działają we wszystkich ośmiu klasach. Sonda wyżej i dopisane testy sprawdzają `frozen` na parametrze
  i warstwie, `lr_scale`, `base_lr`, `decay_exempt` oraz `weight_decay` warstwy. Wcześniej testy obejmowały je tylko przy delegowaniu (`test_adaptive_delegation`)
  i w zaniku (`test_adaptive_decay_uses_old_weights`, RMSProp). `frozen` i lr warstwy bez delegowania nie były sprawdzane w żadnej z ośmiu klas.
- **Kontrola czułości** (kopia poza repo, CPU, `test_optimizers.py` bez gpu, każda zmiana osobno). Zmiany z promptu T wykryte: zanik po kroku (AdaGrad,
  RAdamW), wspólny licznik (RAdam, Nadam), próg 4 (RAdam, RAdamW), brak korekty β₂ (AdaBound, LAMB), obcinanie przed korektą (AdaBound),
  ε pod pierwiastkiem (AdaGrad, RMSProp), delegowanie bez warstwy (Nadam, AdaDelta). Własne, wykryte: μ_{t+1} liczone dla t i iloczyn μ z μ_{t+1}
  (Nadam), zanik RMSProp bez warstwy, wyłączony w konstruktorze albo podwójny, RAdamW z własnym zanikiem pomijającym flagę, Edx2 AdaDelta aktualizowane
  przed krokiem, norma wag LAMB po zaniku, ε w ilorazie LAMB, granice AdaBound z globalnego `t`, RAdam bez √(1−β₂ᵗ) i RAdamW z ε po korekcie.
  **Nie wykryto:** `frozen` pominiętego w pętli klasy (wszystkie osiem) i `lr = self._get_lr(param)` bez warstwy (wszystkie osiem), bo poza delegowaniem
  żaden test nie ustawia `frozen` ani lr warstwy (dopisane testy).
- **Dopisane testy** w `tests/nn/optim/test_optimizers.py` (CPU, 32 przypadki). `test_adaptive_layer_learning_rate`: `lr_scale` 0,5 i `base_lr` 0,2 warstwy,
  6 kroków jak wyrocznia z lr 0,05 i 0,2. `test_adaptive_frozen_steps_leave_no_state`: parametr albo warstwa `frozen` przez 2 kroki z gradientem (wagi i tablica
  bez zmian), potem 4 kroki z zanikiem warstwy jak wyrocznia startująca od pierwszego kroku po odmrożeniu, więc zamrożone kroki nie przesuwają licznika.
  Wykrywają obie niewykryte mutacje we wszystkich ośmiu klasach (16/16).
- **Drobne.** Wyrocznia `torch.optim.NAdam` trzyma `mu_product` w float32, gdy domyślny dtype torch to float32 (tak jest w testach). Przy 6 krokach różnica ok. 1e-7
  mieści się w rtol 1e-6 dla float64, ale po 50 krokach dochodzi do 1e-6. Dłuższe porównania NAdam wymagają `torch.set_default_dtype(torch.float64)`.
  `LAMB.step` porównuje normy w `if`, co na GPU synchronizuje urządzenie raz na parametr, bez wpływu na wynik. Zadanie bez poda i bez AMP.

### F3.20N — naprawa ośmiu optymalizatorów (`db7e63d`)

- Zgodnie z D-063 i D-072 naprawiono K-297, K-376, K-377, K-529, K-530 i części K-270, K-271, K-288, K-332 i K-383. Zdjęto oznaczenia xfail z 76 przypadków CPU i 9 GPU bez zmian asercji ani tolerancji.
- Cały `tests/nn/optim/test_optimizers.py` na CPU i GTX 1060 (`b5ef2e6 + uncommitted changes`) 256 passed. Po braku postępu pierwszego przebiegu powtórzono z osobnym cache CuPy i jednym wątkiem OMP/MKL, zatrzymano poprzedni proces. Dodatkowo na tej samej wersji i GTX 1060 wykonano po 6 kroków float32 dla wszystkich 5 konfiguracji RAdam i RAdamW z tabel F3.20. Wszystkie zgodne z PyTorchem także po przekroczeniu progu. Zadanie bez poda, w zakresie brak `slow` z `gpu`.
- Ruff 64 → 60 po usunięciu czterech F841 w RAdamW. Bez nowych K, Q ani Z. K-272 (odczyt stanu) pozostaje w F4.

### F3.20 — testy ośmiu optymalizatorów

- `tests/nn/optim/test_optimizers.py` i `tests/helpers/optimizers.py`. Wyrocznie CPU z `torch.optim`, dla AdaBound [publikacja](https://arxiv.org/abs/1902.09843) i [kod autorów](https://github.com/Luolc/AdaBound/blob/master/adabound/adabound.py), dla LAMB [publikacja](https://arxiv.org/abs/1904.00962) i [TensorFlow Addons](https://github.com/tensorflow/addons/blob/master/tensorflow_addons/optimizers/lamb.py). Zanik oddzielny według D-063. Dla LAMB norma wag w ilorazie też pochodzi sprzed kroku.
- Nowe testy (passed / xfailed). CPU 6 kroków na wektorze i macierzy 8/9 (K-297, K-376, K-377, K-383, K-529), dodatkowe przypadki zerowej normy LAMB, epsilonu RAdam i `momentum_decay` Nadam 1/2 (K-530, K-376), gradient co drugi krok 3/5 (K-288, K-376, K-297), zerowy gradient 14/2 (K-270, K-297), zanik starych wag 0/8 (K-271, K-270, K-297, K-376), ustawienia RMSProp 0/2 (K-270), delegowanie 0/48 (K-332). GTX 1060, `891a5db + uncommitted changes`, 5 kroków float32 8/9 (te same K co 6 kroków CPU).
- Na kopii poza repo po tymczasowych poprawkach cały plik z `--runxfail` na CPU i GTX 1060 (`891a5db + uncommitted changes`) 256 passed. K-297 zasłania licznik, próg i wzór kroku RAdamW, K-376 zasłania licznik i kolejność zaniku Nadam. W RAdam po K-383 sprawdzić K-530. F3.20N obejmuje oba nowe K przez markery. Bez zmian decyzji, pytań i propozycji Z.
- Kontrola czułości na tej kopii, każda zmiana osobno. `test_adaptive_decay_uses_old_weights` wykrył zanik po kroku AdaGrad. `test_adaptive_alternating_gradient` wykrył wspólny licznik w LAMB, AdaBound, Nadam, RAdam i RAdamW. `test_adaptive_six_steps` wykrył próg 4 w RAdam, brak korekty β₂ i obcinanie przed korektą w AdaBound, ε pod pierwiastkiem w AdaGrad oraz dodatkowe ε w normie LAMB. `test_adaptive_delegation` wykrył pominięcie warstwy w AdaGrad. `test_radam_epsilon_before_second_moment_correction` wykrył ε po korekcie v.

### Przegląd F3.19a-C — F3.19a

Sprawdzono `af1f682` (testy) i `d8d314d` (naprawa i STATUS). Naprawy K-522, K-523, K-524 i K-526 są poprawne i usuwają przyczyny, bez przypadków
specjalnych pod test. `SwinBlock.forward` liczy przesunięcie w miejscu użycia (0 przy min(H, W) <= okno), maska i oba `roll` używają tej wartości,
atrybut `shift_size` i okno się nie zmieniają. Kontrole L == H·W i całych okien stoją przed reshape. ViT sprawdza (h, w) przed łatkami tylko dla
`learnable` i `sinusoidal`, tabela odchyleń to 0,02·N(0, 1). Zmiana `test_vit` w commicie testów to wyłącznie drugie wywołanie według D-105 (bok 6 dla
trybów z tabelą, 4 dla pozostałych), reszta asercji bez zmian. Diff testów w naprawie to wyłącznie usunięte markery xfail (także `pytest.param` bez
markerów). Zmiany kodu w czterech plikach z zakresu, `utils/` i `train/models/vision/` bez zmian, bez zmian publicznego API poza nowymi atrybutami
`img_size` i `pos_mode` ViT. Opisy commitów krótkie, ale poprawne (maska rozłącza sąsiadów, gdy okno obejmuje krótszy bok; początek tabeli przypisuje
łatki do złych wierszy). Nowe K-528, Z-108 (przyjęta, D-107). Dopisany jeden test.

- **Niezależna referencja Swin w torch** (pkt 2, sonda poza repo, `d8d314d (clean)`). `nn.Module` według kodu microsoft/Swin-Transformer v1:
  w `SwinTransformerBlock` reguła `if min(input_resolution) <= window_size: shift_size = 0; window_size = min(input_resolution)`, maska z wycinków,
  `window_partition`/`window_reverse` przez `view`/`permute`, indeks względny jak w oryginale, PatchMerging x0–x3, końcowa norma, średnia, głowa.
  Projekcja łatek bez biasu (K-525) i GELU tanh (jak biblioteka). Wagi skopiowane z modelu, mapa obejmuje każdy parametr (33–120). Porównano wynik,
  gradient wejścia i gradienty wszystkich parametrów, partie 2 i 1. Przypadki: okno 4, dwa etapy, obrazy 16×16, 16×32 i 32×16 (etap 2 równy oknu na
  obu osiach, na H, na W), 32×32 i 32×64 (siatki większe od okna); okno 4, jeden etap, 8×8 i 8×16 (etap 1 równy oknu); okno 3 (przesunięcie 1), łatka 1,
  12×12, 6×12 i 12×6; okno 2, trzy etapy, 16×32 (ostatni etap 2×4); Swin-T w małej szerokości (okno 7, cztery etapy, 224×224, etap 4 7×7, partia 1).
  Maks. różnica CPU float64 3,1e-15, GTX 1060 float32 (torch float64) 3,9e-6. Atrybuty `shift_size` zostają `[0, M//2]` także tam, gdzie referencja
  ma `[0, 0]`. Referencja bez reguły różni się od biblioteki o 0,73 (16×16) i 0,27 (16×32), więc rozróżnia regułę.
- **Komunikaty i tryby ViT** (pkt 3). ViT: `Got image 8x8 for img_size=6 and pos_mode='learnable'. Resize the image to 6x6 before patch embedding.`,
  także 4×6, 10×4 i 7×7 w obu trybach z tabelą. Tryby `none`, `rotary`, `alibi` i `relative` liczą 6×6, 8×8, 4×6 i 10×4 (`relative` po pierwszym
  wywołaniu przycina odległości do tabeli, kontrakt F3.10), obraz niepodzielny przez łatkę daje błąd `PatchEmbedding`. Swin: `Got 31 tokens for grid 4x8
  with window_size=4. Provide one token per grid cell.` i `Cannot tile grid 6x6 with window_size=4. Choose an image size that fits whole windows at every
  stage.` Rada ogólna, bez etapu i rozmiaru obrazu (K-528, drobne).
- **Kontrola czułości** (kopia poza repo, CPU, szybkie testy obu plików, każda zmiana osobno). Zmiany z promptu T wykryte: przesunięcie zostawione
  przy min(H, W) == M (`test_window_four[8-8]`, `[8-16]`, `test_shift_on_short_grid`), zerowanie osobno dla każdej osi (`test_window_four[8-16]`,
  `test_shift_on_short_grid`), brak kontroli podzielności (`test_incomplete_windows` ×3), kontrola ViT tylko dla `learnable` (`test_fixed_position_grid`
  sinusoidal ×3), tabela z N(0, 1) (`test_relative_bias_initialization`). Własne, wykryte: reguła na max(H, W), reguła nadpisująca `shift_size`,
  wyłączony tylko `roll` przy zostawionej masce, brak kontroli L == H·W (`test_grid_token_count`), kontrola ViT tylko wysokości (`[6-4]`), kontrola
  ViT we wszystkich trybach (`test_vit` i `test_variable_position_grid`), tabela z U(0; 0,02). **Nie wykryto:** reguły sprawdzającej tylko H
  (`H <= window_size`), bo testy mają siatki 4×4, 4×8 i 8×8, a żadnej 8×4 (dopisany test). Reguła `min(H, W) < 2·M` jest równoważna przy siatkach
  podzielnych przez okno.
- **Dopisany test** `test_shift_on_narrow_grid` w `tests/nn/transformer/test_swin.py` (CPU i GPU). `SwinBlock(8, 2, 4, 2)` na siatce 8×4 jak
  referencja `_window_block` bez przesunięcia, partie 2 i 1, `shift_size` zostaje 2. Wykrywa regułę tylko na H, przesunięcie przy równości i zerowanie
  osobno dla osi. Na GTX 1060 przechodzi.
- **Drobne.** K-528 (rada w błędzie siatki Swin bez rozmiaru obrazu), Z-108. Opis naprawy nie wspomina, że `trunc_normal_(std=.02)` oryginału z granicami
  ±2 niczego nie obcina, więc N(0; 0,02²) jest mu równoważne; test sprawdza średnią i odchylenie, co wystarcza. Zadanie bez poda i bez AMP.

### F3.19a — rozmiar wejścia w ViT i Swin (D-105)

- Testy `af1f682`. Naprawa w commicie zawierającym ten wpis (`git log -1 --format=%h --grep="^F3.19a: Fix"`). K-522, K-523 — blok sprawdza długość i siatkę przed reshape, wyłącza przesunięcie i maskę na obu osiach przy krótszym boku równym oknu. Zachowuje konfigurację i wagi przy zmianie siatki. K-524 — ViT sprawdza rozmiar przed podziałem na łatki dla learnable i sinusoidal. K-526 — tabela odchyleń z N(0, 0,02²). Bez zmian w zoo (K-525, K-527 w F7). Poziom L4 bez zmian. Brak nowych K, Q i Z.

- Oba pliki bez slow, CPU i GTX 1060, `e4ffcd4 + uncommitted changes` — 55 passed, 18 xfailed (K-522 ×6, K-523 ×5, K-524 ×6, K-526 ×1), 0 failed. Ruff czysty w obu plikach. Na kopii poza repo po próbnych poprawkach 51 passed na CPU.
- Kontrola czułości na tej kopii, CPU, każda zmiana osobno. Przesunięcie przy równości wykryły `test_window_four` i `test_shift_on_short_grid` (3 porażki), zerowanie osobno dla każdej osi wykryły te same testy na siatce 4×8 (2). Usunięcie walidacji podzielności wykrył `test_incomplete_windows` (4), sprawdzanie tylko learnable wykrył `test_fixed_position_grid` (3 sinusoidal), a N(0, 1) wykrył `test_relative_bias_initialization` (1).

### Przegląd F3.19N-C — F3.19 i F3.19N

Sprawdzono `629cb13` (testy), `a3632fd` (naprawa) i `811561d` (STATUS). Naprawy K-415, K-416, K-505–K-521 i K-514 są poprawne i usuwają przyczyny,
bez przypadków specjalnych pod test. Diff testów w N to wyłącznie usunięte markery xfail (także `pytest.param` bez markerów). Zmiany kodu mieszczą się
w zakresie z D-104 (`positional_encoding.py`, `mlp_ratio` w `SwinBlock`, krotki w `SwinTransformer`), `train/models/vision/` bez zmian.
Opisy commitów wyjaśniają przyczyny (krotka z `EncoderBlock`, permutacje zamiast zamian osi, oś obrazów i okien w masce, siatka z obrazu).
Nowe K-522–K-527, Q-25, Q-26, Z-106, Z-107. Dopisany jeden test.

- **Niezależna referencja Swin w torch** (pkt 1, sonda poza repo, `811561d (clean)`). `nn.Module` według kodu microsoft/Swin-Transformer v1:
  `window_partition`/`window_reverse` przez `view`/`permute`, indeks względny i maska z wycinków jak w oryginale, `torch.roll`, PatchMerging x0–x3,
  końcowa norma, średnia po tokenach, głowa. Dwa etapy (2, 2), okno 4, C=8, głowy (2, 4), `mlp_ratio` 1,5, łatka 2, partie 2 i 1. Wagi skopiowane
  z modelu, mapa obejmuje każdy parametr. Porównano wynik, gradient wejścia i gradienty wszystkich 62 parametrów. Obrazy 32×32, 32×64 i 64×32
  (siatki 16×16 → 8×8, 16×32 → 8×16, 32×16 → 16×8): maks. różnica CPU float64 4,2e-15, GTX 1060 float32 (torch float64) 5,0e-7.
  Obrazy 16×16 i 16×32 (siatka etapu 2 4×4 i 4×8, krótszy bok równy oknu): zgodność tylko z referencją bez reguły oryginału, z regułą różnica 0,22–0,29 (K-522).
  Liczba parametrów referencji Swin-T/S/B (z biasem łatek) 28 288 354, 49 606 258, 87 768 224, jak torchvision.
- **Maska dla H ≠ W** (pkt 2). `get_shifted_window_mask` równa masce z oryginalnego kodu w 256 przypadkach: okna 2, 3, 4, 5 i 7, każde przesunięcie
  1…M−1, siatki a·M × b·M dla a, b = 1…4. Testy F3.19 sprawdzają maskę 2M×3M i blok na siatkach 4×6 i 6×4.
- **ViT dla dwóch rozmiarów obrazu** (pkt 3). Działa dla mniejszych i prostokątnych obrazów (`test_vit` sprawdza bok 6 i 4), ale w trybach z tabelą
  pozycji bierze jej początek, więc pozycje 2D się nie zgadzają. Większy obraz: `ValueError: Sequence length 17 exceeds max_len=10`, bez rozmiaru obrazu.
  Obraz niepodzielny przez łatkę: czytelny błąd z `PatchEmbedding`. Tryb `none` działa dla każdego rozmiaru. K-524, Q-25.
- **Zoo `train/models/vision/swin.py`** (pkt 4). Nie ma własnych pomocników, owija `nn.transformer.SwinTransformer`, więc dziedziczy poprawki F3.19N.
  `SwinTiny(4)` liczy forward 224×224 (2,5 s na CPU, float32). Listy domyślne nie przechodzą już między instancjami (K-035 zaktualizowane).
  Do F7: K-522 (etap 4 Swin-T przesuwa okna przy siatce 7×7 i oknie 7), K-525 (brak biasu łatek, 96 parametrów mniej), K-527 (`patch_size` wymagany). Z-107.
- **Kontrola czułości** (kopia poza repo, CPU, szybkie testy obu plików, każda zmiana osobno). Zmiany z promptu T wykryte: brak odwrotnego przesunięcia
  (`test_swin_block[cpu-1]`, `test_swin`, `test_new_grid`), pominięta maska (`test_window_attention[cpu-True]` i 4 inne, na GPU też), zła transpozycja
  przy składaniu (`test_windows`), transponowany indeks (`test_relative_index`, `test_window_attention`), ViT bez kodowania pozycji (`test_vit`
  learnable i sinusoidal). Własne, wykryte: przesunięcie w przeciwną stronę, zamienione osie obrazów i okien przy masce, zła oś głów odchylenia, brak skali
  1/√d, maska H×H, siatka łatek z samego H (`test_new_grid`), przesunięcie co etap, residuum MLP od wejścia bloku, maska −1 zamiast −100, region maski
  od wiersza wcześniej (`test_shift_mask`), ViT bez ostatniego bloku, ViT z innym tokenem klasy, tabela bez ustawień (K-509). Brak rzutowania sinusoid
  (K-514) wykrywa tylko GPU (`test_vit[gpu-…-sinusoidal]`). **Nie wykryto:** przesunięcia 1 i M−1 zamiast M//2, bo testy używają tylko okna 2, gdzie
  wszystkie dają 1 (dopisany test). Zaokrąglenia siatki w dół po scaleniu (H//2 zamiast ⌈H/2⌉): mutacja prawie równoważna, bo nieparzysta siatka przed
  kolejnym etapem wymaga, by ⌈M·a/2⌉ dzieliło się przez M, co zachodzi tylko dla okna 1. Test na nieparzystą siatkę ma sens dopiero po Q-26.
- **Dopisany test** `test_window_four` w `tests/nn/transformer/test_swin.py` (CPU i GPU, ok. 1,3 s). Model z dwoma przesuniętymi etapami, okno 4, obraz
  32×64 (siatki 16×32 i 8×16, obie większe od okna, więc wynik nie zależy od Q-26), referencja `_window_block` dla dowolnego okna przez wycinanie okien
  z siatki. Wykrywa przesunięcie 1 i M−1 zamiast M//2, odwrotny kierunek przesunięcia, maskę H×H i siatkę z samego H. Na GTX 1060 przechodzi.
- **Drobne.** Odchylenia względne startują z N(0, 1) zamiast std 0,02 (K-526). GELU w MLP to przybliżenie tanh biblioteki, a oryginał używa dokładnego
  GELU. Referencje w testach i przeglądzie też używają tanh, więc to zgodne z biblioteką odstępstwo od publikacji, bez K. `test_defaults` zależy od zmiany
  atrybutów i przywraca je w `finally`, czytelność słaba, działanie poprawne.

### F3.19N — naprawa ViT i Swin (`a3632fd`)

- K-415 i K-514. ViT rozpakowuje wynik każdego bloku, również przy współdzieleniu wag. Sinusoidy zachowują precyzję obliczeń do chwili rzutowania na typ wejścia przed dodaniem (D-104).
- K-035 w `nn/transformer/`, K-416, K-505–K-513 i K-515–K-521. Wspólny podział okien dla masek i tokenów, maska rozgłaszana po obrazach i głowach, przesunięcie co drugi blok. Siatka z obu wymiarów bieżącego obrazu, wagi zachowane po zmianie rozdzielczości. Średnia po tokenach. Sonda CPU dla okien 3×3 i obrazów 12×24 oraz 24×12 potwierdziła zachowanie tych samych 60 parametrów i niezależność od zmian list wywołującego. Bez przebudowy klas. K-035 w zoo pozostaje w F7.
- Wszystkie 44 przypadki z xfail przeszły. F3.19 obejmuje 34 przypadki CPU (w tym dwa treningi) i 15 na GTX 1060 (`8f48810 + uncommitted changes`, także autocast). W testach usunięto tylko markery. Bez nowych K, Q i Z.
- Przerwano wstępną próbę wybranych testów bez postępu. Zestaw GPU używał osobnego CUPY_CACHE_DIR i OMP_NUM_THREADS=MKL_NUM_THREADS=1. Pod `j3c526au4kieo1` w MCP `EXITED`. Pełne `pytest -m gpu` wymaga nowego poda. W zakresie brak `slow` z `gpu`.

### F3.19 — testy ViT i Swin

- Dwa pliki w `tests/nn/transformer/`, bez zmian w bibliotece i PLAN.md. Wyrocznia CPU torch z tymi samymi wagami, osobne gradienty wejścia i każdego parametru, dwie partie i stan od pierwszego wywołania. Wspólne wagi ViT mają jeden gradient. Okna w referencji powstają przez wycinanie fragmentów siatki, maska przez porównanie przekroczeń granic obrazu.
- Oryginał przed markerami 5 passed, 44 failed. Po oznaczeniu pierwszych przyczyn 5 passed, 44 xfailed (27 szybkie CPU, 2 slow CPU, 15 GPU). Przechodzą ustawienia tokenów i cztery indeksy. K-035 potwierdzone osobno dla obu list po odblokowaniu konstruktora. K-515–K-520 rozbijają znane K-416. Nowe przyczyny K-505–K-514 i K-521. Bez nowych D i Q.
- Kopia poza repo, wersja bazowa `77a1d4e + uncommitted changes` z lokalnymi poprawkami K, `--runxfail` 49 passed (34 CPU z oboma treningami, 15 GTX 1060 z autocast). Poprawki mieszczą się w istniejących klasach. Po K-415 potrzebne jeszcze K-514 (Z-105). W Swin najpierw naprawić pomocniki i uwagę, następnie blok, na końcu konstruktor, siatkę, konfigurację i redukcję modelu. Na kopii test_new_grid wykrył osobno K-510 na pierwszym obrazie i K-521 na drugim. Testy przyjmują, że własna klasa normy trafia do bloków, a None wyłącza końcową normalizację.
- Kontrola czułości na tej samej kopii, każda zmiana osobno, CPU. Brak odwrotnego przesunięcia wykrył `test_swin_block[cpu-1]`, pominiętą maskę `test_window_attention[cpu-True]`, złą transpozycję składania `test_windows[2]`, transponowany indeks `test_relative_index[3]`. Pominięcie pozycji wykrył `test_vit` (sinusoidal i learnable, także po obliczeniu i odrzuceniu kodowania).
- Pod `j3c526au4kieo1` w MCP EXITED. Pełne `pytest -m gpu` wymaga nowego poda. W zakresie brak slow z gpu. Na GTX 1060 użyto osobnego CUPY_CACHE_DIR i OMP_NUM_THREADS=MKL_NUM_THREADS=1 po przerwaniu pierwszej próby na kopii bez tych ustawień.

### Przegląd F3.18a-C — F3.18a

Sprawdzono `46cc874` (testy) i `21165ac` (naprawa i STATUS). Naprawy K-498–K-501 są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test.
`_ResidualInception` liczy activation(x + scale·expand(cat(gałęzie))), `expand` to Conv2D(C, 1) z biasem, bez normy i aktywacji, tworzona w `initialize`
(wrapper `BaseLayer` stosuje stan wczytany wcześniej). Gałęzie mają `bias=norm_layer is None`, V1 `bias=None` oznacza tę regułę, `AuxiliaryClassifier.weight`
to `float`. Diff testów w N to wyłącznie usunięty marker K-501 i fixture z dynamicznymi xfailami. Zmiany kodu mieszczą się w `nn/inception/`
i `auxiliary_classifier.py`, `train/models/vision/` bez zmian, zmiany API ma D-102. Zadanie bez poda i bez AMP, GPU na GTX 1060. Nowe K-502–K-504 i Z-104. Właściciel przyjął Z-104 z wariantem torchvision (D-103, szkic F7 w PLAN.md).
Bez nowych testów: jedyna niewykryta mutacja jest równoważna.

- **`_reference` i `test_settings` w T** (pkt 1). `_check` bez zmian. `_reference` zmienia tylko dwie formy z D-102: domyślny bias gałęzi
  (`cls is Inception or norm_layer is None`, jawne `bias` z opcji V1 przechodzi bez zmian) oraz residuum (`x + scale·conv(out, block.expand)`
  zamiast projekcji skrótu). Asercje `w.shape`, `(layer.b is not None) == bias`, liczba gałęzi, kolejność Conv/BN i pełny zbiór parametrów zostały.
  `test_settings` dostało tylko `norm_layer=None` dla bloków (nie dla `Inception`), asercje bez zmian. Pozostałe zmiany to nowe testy.
- **Inception-ResNet-A wobec torch, 10 kroków SGD** (pkt 2; `21165ac (clean)`, sonda poza repo). Niezależny `nn.Module` według Szegedy i in. 2017,
  rys. 16: gałęzie `BasicConv` (Conv bez biasu → BN → ReLU) 1×1, 1×1 → 3×3 i 1×1 → 5×5 w miejscu 1×1 → 3×3 → 3×3, złączenie, liniowa 1×1 z biasem
  do C, skala 0,17, skrót tożsamościowy, ReLU. `InceptionResNetBlock(4, 4, 6, 3, 5, scale=0.17)` na wejściu (4, 12, 5, 6), te same wagi, losowe γ, β,
  bufory BN i bias `expand`, SGD lr 0,5, MSE. Po każdym kroku wynik, gradient wejścia, gradienty i wartości wszystkich parametrów, `running_mean`/`running_var`.
  Zbiór parametrów i `count_parameters()` równe torch. Maks. różnica: CPU float64 w treningu i ewaluacji 4,4e-16, GTX 1060 float32 (torch float64)
  3,3e-7 w treningu i 2,3e-7 w ewaluacji. Wagi zmieniły się o 0,08. Stan przez `Sequential` (wczytanie przed forwardem, ponowny `state_dict()` przed
  forwardem, wczytanie do bloku po forwardzie) dla obu bloków rezydualnych daje różnicę 0,0.
- **GoogLeNet z `train/models/vision/googlenet.py`** (pkt 3, CPU, wejście 64×64, 1000 klas). Model tworzy się i liczy forward. Z BatchNorm2D 7 006 152 parametrów,
  bez normy 6 998 552. torchvision 0.20.1 (`aux_logits=False`) 6 624 904, z głowicami pomocniczymi 13 004 888. Różnicę 381 248 wyjaśniają w całości
  320 biasów konwolucji łodygi przed BN (K-502) i 380 928 wag dziewięciu gałęzi „5×5”, które torchvision buduje jako 3×3 (K-503): 595 200 − 595 200·9/25.
  Bloki Inception po D-102 nie mają biasów przy normie (0 biasów poza łodygą).
- **Docstringi a D-102 i K-498** (pkt 4). Opisane: BatchNorm domyślnie w V1, pary 1×3/3×1 i 1×5/5×1 zamiast par 7-szerokich z rys. 6, gałąź 5×5 w Inception-ResNet,
  InceptionResNeXt bez publikacji, podzielność obu szerokości 3×3 przez `cardinality`, liniowa `expand` z biasem tworzona przy pierwszym użyciu,
  skala po `expand` razem z biasem, reguła biasu przy normie we wszystkich blokach i `bias=None` w V1, źródła (2015 tab. 1, 2016 rys. 6, 2017 rys. 10 i 16).
  Format NumPy-style. Brakuje jednego: docstring V2 mówi „Pooling defaults to max pooling”, ale nie podaje, że to odstępstwo, bo Inception-v3 i torchvision
  używają w tej gałęzi average pooling (K-504, drobne).
- **Kontrola czułości** (kopia poza repo, CPU, oba pliki z `slow`, każda zmiana osobno). Zmiany z promptu T wykryte: ReLU w `expand` (`test_branches`,
  `test_negative_residual` i inne), BN w `expand`, skala przed `expand`, projekcja skrótu obok `expand` (`test_branches`, `test_negative_residual`,
  `test_residual_width_and_count`), bias przy normie w V2 i Inception-ResNet (`test_branch_bias`, `test_branches`), `bias=None` w V1 jak True
  (`test_v1_bias`, `test_googlenet_3a`, `test_branch_bias`), waga głowicy jako tablica (`test_head_after_backend_change`). Własne, wykryte: `expand` bez biasu,
  `expand` na szerokość ostatniej osi, brak aktywacji po sumie, skala na skrócie, stała skala 0,1, `expand` tworzona w `forward` z pominięciem `initialize`
  (`test_restore`), `expand` tworzona przy każdym wywołaniu (`test_negative_residual`), odwrócona reguła biasu w V1, jawne `bias` V1 ignorowane (`test_v1_bias`),
  bias w gałęzi 1×1 ResNeXt przy normie, waga głowicy obcięta do jednego miejsca po przecinku, 0,35 → 0,3 (`test_weighted_losses`, `test_shared_head` i inne).
  **Nie wykryto:** `expand` utworzonej w trybie ewaluacji bez `eval()`. Mutacja jest równoważna, bo Conv2D nie zależy od trybu, a `train()`/`eval()` bloku
  i tak ustawiają tryb `expand`. Testu nie dopisano.
- **Drobne.** Fixture z dynamicznymi xfailami w T (jak w F3.17a) była niewidoczna przy kolekcji. Usunięta w N, więc bez skutków. Nieaktualny komentarz
  „K-402 masks…” i `pytest.param` bez markerów w `BLOCKS` zostały z F3.18 (historia, bez zmian w przeglądzie). Opisy commitów wyjaśniają przyczyny
  (nieujemne residuum po ReLU, projekcja zmieniała szerokość, BN znosi stały bias, promocja typu przez tablicę wagi).

### F3.18a — Inception według publikacji (D-102)

- T na `514691a + uncommitted changes`, CPU i GTX 1060 razem z `slow` w obu plikach. 43 passed, 24 strict xfailed, 0 failed.
  K-500 (16) przesłania K-499 przy normie w wyroczni, K-499 (6) dotyczy braku expand, K-501 (2) daje stratę float64 na obu urządzeniach.
  Wyrocznia zmienia tylko bias i residuum. W `test_settings` bloki dostały `norm_layer=None`, żeby zachować asercje dla b.
- Czułość na kopii poza repo, CPU. ReLU na wyjściu expand wykrywa `test_branches`, skalę przed expand przy biasie −2
  wykrywa `test_negative_residual`, a dodatkową projekcję skrótu `test_residual_width_and_count`. Bias przed BN w V2 wykrywa
  `test_branch_bias`, traktowanie `bias=None` jak True w V1 wykrywa `test_v1_bias`, tablicę float64 wagi głowicy wykrywa `test_head_after_backend_change`.

- Po poprawkach na kopii 67 passed (CPU i GTX 1060, `514691a + uncommitted changes` z tymczasową naprawą).
- N po `46cc874`. Zmiana API i stanu według D-102. Skrót jest tożsamościowy, a `expand` przywraca C kanałów także przy równych szerokościach.
  Wrapper `BaseLayer.initialize` przekazuje stan do nowej konwolucji. Gałęzie domyślnie mają bias tylko bez normy, V1 przyjmuje `bias=None`.
  GoogLeNet 3a ma 163 328 wag jąder i 368 biasów albo 736 parametrów BN, razem 163 696 albo 164 064. Wyjście ma 256 kanałów.
  Waga głowicy jest liczbą Pythona, `FixedStep` działa nadal. Sprawdzono sekcje i argumenty sześciu docstringów przez AST.
  Poziomy modułów bez zmian. Brak nowych K, Q i Z.

### Przegląd F3.18N-C — F3.18 i F3.18N

Sprawdzono `c063013` (testy), `12d8cb3` (naprawa) i `42f803b` (STATUS). Naprawy K-402, K-403 i K-495–K-497 są poprawne i usuwają przyczyny,
bez przypadków specjalnych pod test. Diff testów w N to wyłącznie usunięte markery xfail (komentarze „K-402 masks…” i „K-403 masks…” zostały jako historia).
Zmiany kodu mieszczą się w `nn/inception/`, `nn/deepsupervision/` i obsłudze głowic w `train/trainer.py`. `train/scheduler_manager/` bez zmian od F2.6aN.
Publiczne API bez zmian: `Inception(*branches)` miało już taki podpis, a `DeepSupervision.__call__` zastąpiło `Module.__call__`, które robi to samo.
Pod `j3c526au4kieo1` ma w MCP stan `EXITED`, więc GPU i AMP tylko na GTX 1060. Nowe K-498–K-501, Q-24 i Z-103. Dopisano 3 testy (4 przypadki, D-076). Właściciel przyjął Q-24 z rekomendacją i Z-103 (D-102, zadanie F3.18a).

- **10 kroków treningu z dwiema głowicami względem torch** (`42f803b (clean)`, sonda poza repo). Model `Dense` 6 → 4 → 4 → 3 (tanh), głowice na
  `"early"` i na indeksie 1, wagi 0,25 i 0,75, `global_weight` 0,6, SGD lr 0,1. Partie po 8 próbek, osobno akumulacja 1 i akumulacja 3 z `clip_norm=0,05`.
  Wyrocznia: torch float64. Maks. różnica wag: CPU float64 1,1e-16, GTX 1060 float32 1,4e-7, GTX 1060 z AMP 5,4e-5 (float16, 2^-11 ≈ 4,9e-4 względnie).
  Przy AMP głowice liczą się poza `autocast`: wejście float16 z aktywacji, `Dense` głowicy w float32 (wagi master). Skalowanie i odskalowanie
  obejmuje głowice. Odstępstwo od typowej pętli torch z głowicami w `autocast` kosztuje tylko szybkość, nie poprawność (drobne, bez K).
- **Głowica wspólna z modelem** (pkt 2). `final` jest zarazem ostatnią warstwą i głowicą na `"early"`. `ModuleList([model, ds]).parameters()` zawiera ją raz
  (8 zamiast 10 tensorów). Gradient z obu użyć sumuje się w jednym kroku, clipping liczy normę z tej wagi raz. Zgodne z torch na CPU, GPU i GPU z AMP (jak wyżej).
- **`Trainer` bez `deep_supervision`** (pkt 3). Z lektury `modules is self.model`, więc każde wywołanie jest takie jak przed zmianą. Sonda poza repo z `trainer.py`
  z `11d3afd` i obecnym (Dense + Dropout, Adam, akumulacja 3, clipping, walidacja, 2 epoki): wagi, straty partii i historia (z `scale`)
  **identyczne bit w bit** na CPU float64, GTX 1060 float32 i GTX 1060 z AMP.
- **Harmonogramy** (pkt 5). Trzy kolejne `train(epochs=1, 2, 3)`: w `SchedulerManager` stale 2 harmonogramy, wagi 0,5 → 0,25 → 0,1667 i 0,8 → 0,2667 → 0,16
  (`FixedStep`). Duplikat nie zmieniłby tych wartości, bo `FixedStep.step(epoch)` liczy wagę z numeru epoki. Dlatego dopisano test z rejestratorem kroków.
- **Bloki a publikacje** (pkt 4). V1 jest zgodny z GoogLeNet (Szegedy i in. 2015, tab. 1): kolejność argumentów jak kolumny tabeli, kolejność łączenia
  1×1, 3×3, 5×5, pool, max pool 3×3/1, ReLU po każdej konwolucji. Domyślny BatchNorm (jak BN-Inception i torchvision) to odstępstwo. Kolejność conv → BN → ReLU
  jak `BasicConv2d` w torchvision. V2 to uproszczony moduł z „Rethinking” (Szegedy i in. 2016, rys. 6): pary 1×n → n×1 w dobrej kolejności, ale n = 3 i 5
  zamiast n = 7 z podwójną gałęzią, a domyślny pool to max (torchvision: avg). Inception-ResNet odbiega od Inception-ResNet-A (Szegedy i in. 2017, rys. 10 i 16):
  gałąź 5×5 zamiast dwóch 3×3, brak liniowej konwolucji 1×1 po złączeniu. Przez to residuum po ReLU jest nieujemne (K-499). InceptionResNeXt nie ma publikacji.
  Żaden docstring nie podaje źródła ani odstępstw, V1 nie ma docstringu, a format nie jest NumPy-style jak w warstwach (K-498). Konwolucje przed BN mają bias (K-500).
- **Kontrola czułości** (kopia poza repo, CPU, każda zmiana osobno). Zmiany z promptu T wykryte: pominięta gałąź (`test_branches`, `test_options_and_projection`,
  `test_settings`), zła oś (`test_branches`, `test_restore` i inne), brak `global_weight` (`test_weighted_losses`, `test_two_steps`), waga głowicy dwa razy
  (`test_weighted_losses`, `test_auxiliary_forward`, `test_head_schedule`, `test_two_steps`), głowica w ewaluacji (`test_modes`, `test_two_steps`).
  Własne, wykryte: projekcja zawsze (`test_branches`), skala na skrócie, brak aktywacji po sumie (`test_branches`, `test_options_and_projection`),
  brak `apply_pending_state_if_any` (`test_restore`), gałąź pool V2 bez aktywacji, `modules = self.model`, brak rejestracji `global_scheduler`
  (`test_trainer_schedules`), `zero_grad` tylko modelu, clipping osobno dla modelu i głowic, `self.model.train()` zamiast `modules.train()`, odcięta strata głowic.
  **Nie wykryto:** rejestracji bez pomijania duplikatów przy kolejnym `train`, osobnego kroku optymalizatora dla modelu i głowic (wspólna głowica dwa razy),
  odskalowania AMP tylko dla modelu.
- **Dopisane testy (D-076)** w `tests/nn/deepsupervision/test_deepsupervision.py`. `test_shared_head`: głowica wspólna z modelem, clipping, trzy kroki
  wobec torch. `test_schedules_step_once_across_calls`: rejestrator kroków dla głowicy i `global_scheduler` po `train(epochs=1)` i `train(epochs=3)`
  dostaje epoki [0, 1, 2]. `test_gpu_training[False|True]` (marker `gpu`): 10 partii, akumulacja 2, bez AMP i z AMP, wobec torch float64. Tolerancja AMP 1e-3:
  float16 ma błąd względny 2^-11, a pięć kroków SGD z lr 0,1 przy gradientach poniżej 1 daje najwyżej ok. 2,5e-4. Na GTX 1060 zmierzono 5e-5.
  Wykrywają odpowiednio: podwójny krok wspólnej głowicy (`test_shared_head`, `test_gpu_training[True]`), duplikaty harmonogramów i brak rejestracji
  `global_scheduler`, odskalowanie samego modelu (`test_gpu_training[True]`). Przechodzą na obecnym kodzie.
- **Drobne.** K-501: `AuxiliaryClassifier.weight` to tablica `xp.array(weight, dtype=backend.DTYPE)` z konstruktora (kod sprzed F3.18N). `Regularizer` w `Trainer`
  dostaje tylko `self.model`, więc nie obejmuje głowic. To zachowanie sprzed zmiany, a `weight_decay` optymalizatora obejmuje głowice. Projekcja skrótu
  powstaje dopiero w pierwszym forwardzie, więc przed nim nie da się jej skonfigurować (`set_param`, `freeze`, K-499). Opisy commitów wyjaśniają przyczyny poprawnie.

### F3.18N — naprawa Inception i DeepSupervision (`12d8cb3`)

- Zamknięto K-402, K-403 i K-495–K-497 (Z-102). Usunięto markery dla 27 przypadków. F3.18 łącznie 35 passed na CPU i 8 passed na GTX 1060 (`12d8cb3 (clean)`).
- V2 i oba bloki rezydualne przekazują opcje do każdej gałęzi. Wspólny forward obu bloków rezydualnych rzutuje skrót konwolucją 1×1 tylko przy zmianie liczby kanałów. Projekcja odtwarza stan przed pierwszym użyciem.
- Trainer przetwarza gradienty modelu i głowic razem, także dla ostatniej niepełnej grupy. Dwa kroki SGD zgodne z torch również z clippingiem. Dodatkowa sonda CPU z osobnymi wywołaniami `train(epochs=1)` i `train(epochs=2)` potwierdziła dwa harmonogramy bez duplikatów i wagi 0,125 oraz 0,2. SchedulerManager bez zmian.
- Pod `j3c526au4kieo1` w MCP `EXITED`. Pełne `pytest -m gpu` wymaga nowego poda, w zakresie brak `slow` z `gpu`. Na GTX 1060 testy ukończone poza sandboxem z osobnym `--basetemp` (w sandboxie CuPy czekało przy tworzeniu pliku cache, domyślny katalog tymczasowy pytest poza sandboxem dawał błędy uprawnień). Bez nowych K, D, Q i Z.

### F3.18 — testy Inception i DeepSupervision

CPU i GTX 1060, `11d3afd + uncommitted changes`, łącznie 16 passed, 27 xfailed, 0 failed. Bez zmian biblioteki. Właściciel przyjął Z-102 (F3.18N w PLAN.md).
- Inception i V1 przeszły 11 przypadków, w tym 2 GPU i przeuczenie partii V1 na CPU. V2 i oba bloki rezydualne mają 15 ścisłych xfail K-402 (w tym 3 GPU). Wyrocznia buduje gałęzie w PyTorch z tych samych wag, sprawdza jądra, grupy, kanały, wynik i gradienty. Dla różnych szerokości przyjęto `activation(conv1x1(x) + scale * cat(branches))`, dla zgodnych skrót to samo x. Po poprawie konstruktora trzeba też przekazać opcje gałęzi i zapewnić projekcję (K-495, K-496).
- DeepSupervision ma 5 passed (bezpośredni `AuxiliaryClassifier.forward` na CPU i GPU, harmonogram głowicy przez SchedulerManager) i 12 ścisłych xfail K-403, w tym 1 GPU i przeuczenie partii na CPU. Straty szczegółowe zawierają wagę głowicy, globalna mnoży sumę. Po dodaniu samego dziedziczenia na kopii suma wyniosła 1,637227 zamiast 0,982336 przy wadze 0,6. Po uwzględnieniu wagi bez zmian w Trainerze nadal zawiodły trzy porównania SGD i harmonogram (K-497). Torch liczy dwa kroki, także dla grup 2+1 ze wspólnym clippingiem modelu i głowic.
- Na kopii poza repo po tymczasowym uwzględnieniu wszystkich pięciu K `--runxfail` dało 43 passed (CPU i GTX 1060, `11d3afd + uncommitted changes` z poprawkami sondy). Rejestracja harmonogramu głowicy działa po dziedziczeniu z Module.
- Kontrola czułości na tej kopii, każda zmiana osobno. `test_branches[InceptionV1Block]` wykrył pominięcie gałęzi pool (9 zamiast 10 kanałów), `test_branches[Inception]` oś 3 zamiast 1. Wszystkie trzy warianty `test_weighted_losses` wykryły pominięcie `global_weight` oraz podwójne zastosowanie wagi głowicy. `test_modes` wykrył wymuszenie `head.eval()` w forwardzie.

### Przegląd F3.17a-C — F3.17a

Sprawdzono `7f08760` (testy) i `cc58ac4` (naprawa i STATUS). Naprawy K-484–K-489 są poprawne i usuwają przyczyny, bez przypadków specjalnych pod test.
PreAct i Wide liczą P_1(x) = act(norm1(x)) raz, projekcja 1×1 bez normy i bez biasu dostaje P_1(x), tożsamość x. Wide dziedziczy po PreAct
(`_normalize_projection = False`). Bottleneck próbkuje w 3×3 (v1.5), ResNeXt ma `bottleneck_ratio=2`, biasy tylko bez normy, walidacja w konstruktorach.
Diff testów w N to wyłącznie usunięcie fixture z dynamicznymi xfailami. Zmiany kodu mieszczą się w `nn/resblocks/`, zmiana API (`bottleneck_ratio`) ma D-101.
Pod `j3c526au4kieo1` ma w MCP stan `EXITED`, więc GPU tylko na GTX 1060. Nowe K-490–K-494 i Z-101. Dopisano 1 test (3 przypadki, D-076). Właściciel przyjął Z-101 (szkic F7 w PLAN.md).

- **Zmiany `_reference` i `_check` w T.** `_check` bez zmian. `_reference` zmienia tylko formy z D-101: bias konwolucji zależny od normy (K-486),
  PreAct i Wide w jednej gałęzi z projekcją bez normy na P_1(x) (K-484, K-485), stride Bottleneck w 3×3 (K-489). Asercja normy projekcji
  dla bloków post-activation została, nowa asercja `layers == [projection]` dla PreAct i Wide. `test_restore_sequential` 17 → 16 norm (dozwolone).
  Poza listą D-101: `test_settings` dostało `norm_layer=None`, bo przy normie `conv1.b` nie istnieje. Asercje bez zmian, wpis w STATUS F3.17a jest.
- **10 kroków SGD względem torch** (`cc58ac4 (clean)`, sonda poza repo). Niezależne `nn.Module` według publikacji (Basic, SE, Bottleneck v1.5,
  ResNeXt, PreAct v2, WRN), te same wagi, losowe γ i β BN, SGD lr 0,1, MSE. Skrót tożsamościowy (8 → 8) i projekcja (4 → 8, stride 2), trening
  i ewaluacja (statystyki rozgrzane). Po każdym kroku wynik, wszystkie wagi i `running_mean`/`running_var`, brak biasów tam, gdzie torch ich nie ma.
  CPU float64: 24 konfiguracje, maks. 3,6e-15. GTX 1060 float32 (torch CPU float32): 24 konfiguracje, maks. 1,9e-6.
- **Całe sieci z bloków** (CPU, łodyga bez biasu i `fc` wzorem). ResNet-18 11 689 512, ResNet-50 25 557 032, ResNeXt-50 32×4d z domyślnymi
  argumentami (`ResNeXtBlock(256·2^i)`) 25 028 904 — zgodne z torchvision.
- **`train/models/vision/resnet.py` (F7).** Żaden model nie daje się utworzyć: `ModuleList` z argumentami pozycyjnymi (K-490), potem K-233,
  potem `zero_init()` na fladze (K-491). Po obejściu tych trzech w sondzie ResNet-18 i ResNet-50 mają o 64 parametry więcej przez bias łodygi (K-492),
  a ResNeXt50 przy nowym `bottleneck_ratio=2` buduje po cichu 32×1d … 32×8d z wyjściem 512 kanałów, 1 971 400 parametrów (K-493).
  Szerokości Basic i Bottleneck w zoo są zgodne z nowymi blokami. Z-101.
- **Kontrola czułości** (kopia poza repo, CPU). Zmiany z promptu T wykryte: projekcja PreAct na x (`test_residual`, `test_no_norm`,
  `test_group_projection`), norma w projekcji PreAct/Wide (`test_block_count`, `test_residual`), stride Bottleneck w 1×1 i brak stride w 3×3
  (`test_residual`, `test_no_norm`, `test_restore`), bias przy normie (`test_conv_bias`, `test_resnet_count` i inne), brak biasu bez normy, ratio 4
  (`test_resnext_defaults`, `test_block_count`), brak walidacji `reduction`, projekcja przy `use_shortcut=False` (`test_disabled_shortcut`).
  Własne, wykryte: tożsamość dostaje P_1(x), projekcja na norm1(x) bez aktywacji, aktywacja po sumie PreAct, bias projekcji zawsze i nigdy,
  bias `conv3` zawsze, aktywacja P_1 tylko przy normie, stride PreAct w `conv2`, podzielność `filters` zamiast szerokości, `value < 0`,
  `bool` przyjmowany, brak walidacji `widen_factor` i `groups`. **Nie wykryto** odrzucania poprawnych wartości granicznych: `reduction == filters`
  w SE, szerokość wewnętrzna 1 w ResNeXt, `expansion=1` w Bottleneck.
- **Dopisany test (D-076).** `test_smallest_valid_width`: `SEResBlock(4, reduction=4)` (warstwa ukryta 1), `ResNeXtBlock(2, groups=1,
  bottleneck_ratio=2)` (szerokość 1), `BottleneckResBlock(3, expansion=1)`. Forward, kształt i szerokość warstwy. Wykrywa trzy powyższe zmiany,
  przechodzi na obecnym kodzie.
- **Drobne.** K-494: walidacja odrzuca `np.int64`, choć `Conv2D` i `Dense` przyjmują `numbers.Integral`. Fixture z dynamicznymi xfailami w T
  była niewidoczna przy kolekcji (`--collect-only`, `-m`); usunięta w N, więc bez skutków. Opisy commitów są zwięzłe, ale wyjaśniają przyczyny
  (centrowanie BN znosi bias, projekcja na surowym x zmienia sumę). `WideResBlock` jest teraz podklasą `PreActResBlock` (`isinstance` prawdziwe),
  poza `nn/resblocks/` nikt tego nie sprawdza.

### F3.17a — ResBlocki według publikacji (D-101)

- Testy `7f08760`, przed naprawą na CPU i GTX 1060 (`79c1f3a + uncommitted changes`) bez slow 92 passed, 143 xfailed,
  0 failed. Na kopii poza repo z tymczasową poprawką 235 passed. K-486 zasłania m.in. K-489 przy BN.
  W `test_settings` ustawiono `norm_layer=None`, żeby nadal sprawdzać obie asercje, w tym ustawienia biasu.
- Kontrola czułości na kopii (CPU). `test_residual` wykrył projekcję PreAct na x, Wide post-activation i aktywację
  po sumie Wide. `test_block_count` wykrył normę projekcji PreAct, `test_no_norm` stride w pierwszej 1×1 Bottleneck,
  `test_conv_bias` bias przy normie i jego brak bez normy, `test_resnext_defaults` ratio 4,
  `test_positive_integer` brak walidacji reduction. `test_disabled_shortcut` po wzmocnieniu wykrył samo utworzenie
  projekcji przed inicjalizacją wag. Wszystkie 6 przypadków bez skrótu przeszło na poprawionej kopii.
- PreAct i Wide mają wspólny forward. Projekcja 1×1 bez normy i pierwsza konwolucja dostają tę samą aktywację,
  skrót tożsamościowy dostaje x. Pozostałe bloki zachowują normę projekcji. Bez skrótu nie powstaje projekcja.
  Wszystkie bloki sprawdzają argumenty w konstruktorze i używają biasów konwolucji tylko bez normalizacji.
- Bottleneck v1.5 próbkuje w 3×3. ResNeXt domyślnie dzieli szerokość przez 2 (zmiana API, D-101).
  Dziewięć liczebności bloków wynika ze wzorów, ResNet-18 ma 11 689 512, ResNet-50 ma 25 557 032 parametrów.
  Modele w `train/models/vision/` pozostają na F7. Brak nowych K, Q i Z.

### Przegląd F3.17N-C — F3.17 i F3.17N

Sprawdzono `c71cba6` (testy), `5257bef` (naprawa) i `14a172d` (STATUS). Naprawy K-401, K-483, K-304 (część ResBlocków) i K-351 są poprawne
i usuwają przyczyny. W N z testów usunięto wyłącznie markery `xfail` (zostały puste `pytest.param(X)` i nieaktualny komentarz o K-483
w `test_resblocks.py:129`, kosmetyka). Zmiany kodu mieszczą się w `nn/resblocks/`, API bez zmian (doszedł atrybut klasy `expansion = 1`).
Opis commita N wyjaśnia, dlaczego projekcja bez normy zmienia skalę sumy. Pod `j3c526au4kieo1` ma w MCP stan `EXITED`, więc GPU tylko na GTX 1060.
Nowe K-484–K-488, Q-23 i Z-100. Dopisano 1 test (2 przypadki, D-076). Właściciel przyjął Q-23 i Z-100 (D-101, K-489, zadanie F3.17a).

- **10 kroków SGD względem torch** (`14a172d (clean)`, sonda poza repo). Niezależne `nn.Module` dla sześciu bloków, te same wagi i dane,
  SGD lr 0,1, strata MSE. Skrót tożsamościowy (8 → 8) i projekcja (4 → 8, stride 2), trening i ewaluacja (statystyki BN rozgrzane przed
  kopiowaniem). Po każdym kroku porównano wynik, wszystkie wagi i `running_mean`/`running_var`. CPU float64: 24 konfiguracje, maks. różnica 5,3e-15.
  GTX 1060 float32 (torch CPU float32): 24 konfiguracje, maks. 1,4e-6.
- **Liczba parametrów** (CPU, ta sama wersja). Po odjęciu biasów konwolucji Basic i Bottleneck zgadzają się co do parametru z torchvision
  (ResNet-18 `layer1[0]` 73 984, `layer2[0]` 230 144; ResNet-50 `layer1[0]` 75 008, `layer1[1]` 70 400, `layer4[0]` 6 039 552). Całe sieci
  złożone z bloków (z łodygą i `fc` liczonymi wzorem) dają dokładnie ResNet-18 11 689 512, ResNet-50 25 557 032 i ResNeXt-50 32x4d
  25 028 904 (to ostatnie tylko z `bottleneck_ratio=2`). Biasy konwolucji przed normą dodają 4 736 i 26 496 parametrów (K-486).
  ResNeXt z domyślnym `bottleneck_ratio=4` ma w `layer1[0]` 39 296 zamiast 63 488 (K-487). SE (C = 64, r = 16) zgodny z publikacją.
  PreAct i Wide mają o 256 i 608 więcej niż w publikacjach przez normę w projekcji i inny układ bloku (K-484, K-485).
- **Stan przed pierwszym forwardem w `Sequential`** (CPU float64 i GTX 1060 float32). Sześć bloków, w tym zagnieżdżony `Sequential`,
  cztery projekcje, BatchNorm2D i GroupNorm. Stan zapisany w trybie treningu, wczytany bezpośrednio, po `pickle` i po ponownym zapisie
  z klonu bez forwardu. Pierwszy forward w eval i w treningu daje ten sam wynik, gradienty wejścia i wag, statystyki i tryb wszystkich modułów.
- **Kontrola czułości** (kopia poza repo, CPU). Sześć zmian z promptu T wykrywają `test_residual`, `test_no_norm`, `test_group_projection`
  i pokrewne. Wykryto też 14 z 15 własnych zmian: brak `apply_pending_state_if_any` (`test_restore`), brak synchronizacji trybu i `train()`
  zamiast `eval()` w skrócie (`test_residual`), stride Bottleneck w 3×3 (v1.5), reset `expansion`, rzutowanie SE według flagi, norma skrótu
  tylko dla klas, SE z liniowym `fc1` i bramką po dodaniu, ResNeXt bez końcowej aktywacji, PreAct bez funkcji łączenia, skrót bez stride,
  Bottleneck bez ReLU przed `conv3` i stride Wide w drugiej konwolucji.
  **Nie wykryto** synchronizacji trybu przed `apply_pending_state_if_any`. Wtedy stan zapisany w treningu przywraca `training=True`
  w projekcji klona przełączonego na eval, a BN skrótu liczy statystyki partii. `test_restore` zapisuje stan dopiero po `eval()`.
- **Dopisany test (D-076).** `test_restore_sequential[False/True]`: `Sequential` sześciu bloków (projekcje w Basic, ResNeXt i Wide,
  tożsamość w pozostałych), stan zapisany w treningu, przełączenie trybu przed pierwszym forwardem klona. Porównuje wynik, wagi,
  17 par statystyk BN i tryb modułów. Wykrywa powyższą zmianę, a także brak `apply_pending_state_if_any`, brak synchronizacji, `train()`
  w skrócie, skrót bez stride i brak normy w skrócie. Przechodzi na obecnym kodzie.
- **Drobne.** `test_gpu` sprawdza tylko ewaluację. Trening na GPU pokrywa sonda SGD, więc nie dopisano testu. Wybór ResNet v1 (stride
  w pierwszej 1×1, K-483) jest zgodny z promptem, ale odbiega od torchvision v1.5 (stride w 3×3), z którego pochodzą publiczne wagi. Nie ma wpisu D (Q-23).

### F3.17N — naprawa ResBlocków (`5257bef`)

- K-401. Wszystkie bloki przekazują fabrykę normalizacji do projekcji 1×1. Bez normalizacji wariancja skrótu
  zależała od wag i wejścia, co zmieniało skalę sumy z gałęzią główną. Bottleneck zachowuje podane `expansion`.
- K-483. Bottleneck zmniejsza rozdzielczość w pierwszej 1×1 zgodnie z ResNet v1.
- K-304. Wspólne `_make_shortcut` stosuje odłożony stan i tryb bloku przed pierwszym użyciem skrótu.
  Pozostaje RegNetBlock w F7. K-351 zamknięte zgodnie z D-062. PreAct, ResNeXt i SE pozostawiają rzutowanie operacjom.
- Przed naprawą CPU `--runxfail` dało 54 failed i 40 passed. Po zdjęciu markerów F3.17 wszystkie 113 przypadków
  przeszło (95 CPU z testem slow, 18 GPU). GTX 1060, `c71cba6 + uncommitted changes`. Dodatkowo na tej samej wersji
  i karcie sześć projekcji z BatchNorm w eval przy stride 2 przeszło porównanie wyniku i gradientów z torch w float32.
- Pełne `pytest -m gpu` wymaga nowego poda. MCP zwróciło `EXITED` dla `j3c526au4kieo1`. W zakresie brak slow z gpu.
  Bez zmian API, nowych K, D, Q i Z.

### F3.17 — testy ResBlocków

`tests/nn/resblocks/test_resblocks.py`, CPU i GTX 1060 (`53ae1ac + uncommitted changes`) razem 58 passed, 55 xfailed, 0 failed.
- `test_residual` porównuje z PyTorch wynik oraz gradienty wejścia i wszystkich wag przy dwóch rozmiarach danych.
  Bez projekcji 12 passed. Z projekcją 36 xfailed (K-401, za nim K-483 dla Bottleneck ze stride 2).
  Wide to poszerzony B(3,3) z aktywacją po dodaniu jak w publicznym bloku. PreAct nie ma aktywacji po dodaniu.
- Opcje, kształty, atrybut i ustawienia parametrów dały 25 passed i 9 xfailed (6 projekcji z GroupNorm i 2 atrybuty K-401, 1 K-483).
  `use_shortcut` ustawiamy na instancji, bo konstruktory klas pochodnych nie przyjmują tego argumentu.
- Pierwsze wywołanie po wczytaniu stanu daje 6 xfailed (K-304). Flaga bez autocast daje 3 passed i 3 xfailed (K-351).
- GPU z autocast i bez oraz projekcje dały 17 passed i 1 xfailed (K-483). CPU `slow` z dwoma BasicResBlock dał 1 passed.
- Na kopii poza repo po tymczasowym uwzględnieniu K-304, K-351, K-401 i K-483 wszystkie 113 passed z `--runxfail`
  (CPU i GTX 1060, `53ae1ac + uncommitted changes`). Nowy shortcut musi odziedziczyć tryb eval także przy pierwszym wywołaniu.

Kontrola czułości na tej kopii wykryła sześć niezależnych zmian.
- `test_no_norm[BasicResBlock]` wykrył przeniesienie stride z pierwszej konwolucji do drugiej.
- `test_residual` dla Basic przy 8 kanałach wykrył aktywację przed dodaniem skrótu, a przy 4 brak normy w projekcji.
- `test_residual` dla ResNeXt wykrył jedną grupę zamiast dwóch, dla SE pominięty sigmoid, a dla PreAct aktywację przed pierwszą normą.

### Przegląd F3.16-C — F3.16

Sprawdzono `eb14d5e` (testy) i `73cf3c0` (naprawa). Naprawy K-231 (konstruktor bez `trainable`), K-373 (docstringi, eksport `IoU`) i K-481
(`dispatch_amp("gan_loss", ...)` dla całej funkcji celu) są poprawne i usuwają przyczyny. W N z testów usunięto wyłącznie markery `xfail`
(w `test_loss_autocast` przez zamianę `pytest.param(Focal, marks=…)` na `Focal`). K-481 było w komentarzu przy `xfail` K-231, zgodnie ze wstępem F3,
więc mieściło się w zakresie N. Zmiany są w plikach z promptu. Eksport `IoU` wymagał prompt. Opisy commitów wyjaśniają przyczyny.
Docstringi podają wzory, które liczy kod. Triplet: `(x + eps) / (||x + eps|| + 1e-8)` i kwadraty odległości (zgodne z `normalize`).
KL: `log(t + eps)` i obcięcie predykcji do [eps, 1 − eps], suma po osi 1, średnia po reszcie. Focal: logity, etykiety z [0, 1] dla każdego elementu
i `alpha` jako wspólna waga (a nie `alpha_t` z publikacji). Nowe K-482 (drobne) i Z-099. Dopisano 1 test (D-076).
Pod `j3c526au4kieo1` miał w MCP stan `EXITED`, więc GPU tylko na GTX 1060.

- **Losowe wejścia, CPU float64** (`73cf3c0 (clean)`, sonda poza repo, 300 losowań kształtów (1–5, 1–6) i skal 0,1–100, wszystkie argumenty konstruktora).
  Wartość i gradienty **wszystkich** wejść (także celów) względem torch. Huber, MAE, KL, Triplet, Dice, BCEDice, IoU i GAN (LSGAN, hinge,
  Wasserstein) ≤ 1,4e-14. Vanilla GAN i Focal dały 5e-10 i 4e-9, ale to wina wyroczni: `F.softplus` ma próg 20, a BCE w torchu traci cyfry
  przy dużych logitach. Z `logaddexp` i stabilnym BCE ≤ 1e-15. Cosine: wartość zgodna, gradient różny tylko dla wektora o normie w (0, eps).
  Torch robi `clamp_min_` normy pod `NoGradGuard`, więc liczy gradient tak, jakby obcięcia nie było. Różnice skończone potwierdzają wynik biblioteki.
- **float16 na GTX 1060 w `autocast`** (`73cf3c0 (clean)`, 150 losowań na stratę i tryb GAN, wejścia float16, torch float64 na tych samych
  zaokrąglonych wejściach). Wynik zawsze float32, gradient float16, błąd względny ≤ 4,8e-4. Skrajne logity ±60000, ±30 i 0 (Focal, BCEDice,
  wszystkie tryby GAN) dają te same wartości i gradienty co CPU float64.
- **NaN** (CPU float64 i GPU float16): brak dla jednej próbki, pustej maski (Dice, BCEDice, Focal), identycznych wektorów (Cosine, Triplet,
  Huber, MAE, KL z one-hot, IoU), dwóch zerowych wektorów w Cosine i zdegenerowanych pudełek w IoU. NaN pojawia się tylko przy niepoprawnych
  argumentach konstruktora (K-482).
- **Kontrola czułości** (kopia poza repo, oba pliki, CPU i GPU). Sześć zmian z promptu T wykrywają `test_huber_threshold`, `test_kl`, `test_triplet`
  z `test_triplet_identical_embeddings`, `test_focal` i `test_gan_loss` z `test_gan_autocast`. Wykryto też 21 własnych zmian: część liniowa Hubera
  `delta·(|e| − delta)`, KL bez eps w `log(t)`, KL z sumą po osi 0, KL ze średnią po wszystkich elementach, Cosine z `norm + eps`, Cosine z sumą,
  Triplet bez przesunięcia eps, z odległością bez kwadratu i z eps zawsze 1e-8, Focal bez `alpha` i z gamma = 2 w przód, BCEDice z Dice na logitach,
  IoU bez odjęcia przecięcia i bez eps, hinge G ze złym znakiem i z marginesem 0,5, Wasserstein D ze złym znakiem, LSGAN G z celem 0, G w vanilla
  zależne od `d_real`, GAN bez `dispatch_amp` (K-481, wykrywa `test_gan_autocast`) i brak `IoU` w `__all__`.
  Nie wykryto gradientu Cosine liczonego jak w torchu (obcięta norma odłączona od grafu). Istniejące testy używają tylko wektora zerowego i wektora
  o normie powyżej eps.
- **Dopisany test** `test_cosine_gradient_below_norm_floor` (`tests/nn/loss/test_loss.py`). `check_grad` (float64, różnice skończone) dla predykcji i celów
  z normą w (0, eps), eps = 0,1. Przechodzi na `73cf3c0`, pada na `a / (length + (where(length >= eps, length, eps) - length).detach())`.
- **Uwagi drobne, bez K.** (1) `GANLoss(None, fake)[0]` w Wasserstein zwraca liczbę `0`, a w pozostałych trybach `Tensor` z samym składnikiem fake.
  Docstring to opisuje, a `GAN` używa przy `None` tylko straty G (`gan.py:93`), ale zachowanie jest niespójne. Prostsze byłoby `None` albo błąd
  dla D bez `d_real` (do rozważenia w F7 przy K-256). Nie dopisano testu, żeby nie utrwalać tej niespójności.
  (2) `"gan_loss"` nie ma wpisu w `REDUCE_FP32` (`amp/amp.py:60`). Precyzję daje gałąź „nieznana operacja → float32”, więc działa, ale jawny wpis
  byłby czytelniejszy (przy najbliższym zadaniu z AMP). (3) Opis commita testów mówi „Strict failures expose…”, a nie wspomina, że K-481 odkryto
  na kopii z poprawionymi konstruktorami. Mówi o tym STATUS.md.

### F3.16 — naprawa strat

K-231 zamknięte przez usunięcie argumentu `trainable` w Focal i GANLoss. K-373 zamknięte przez uzupełnienie
docstringów i publicznego eksportu `IoU` w `lunarlearn.nn.loss` (rozszerzenie API z promptu).
K-481 zamknięte przez `dispatch_amp("gan_loss", ...)` dla całej funkcji celu. Domyślna polityka zachowuje
precyzję główną bez ponownego rzutowania sumy, różnicy i negacji na float16. W testach zdjęto tylko markery.
Na GTX 1060 (`eb14d5e + uncommitted changes`) dodatkowa sonda na losowych wejściach float16 (7, 2)
potwierdziła wartości i gradienty D i G w autocast dla wszystkich czterech trybów względem torch na CPU.
Bez nowych Q ani Z. K-255, K-256 i YOLOLoss pozostają w F7.

### F3.16 — testy strat

Oba pliki razem na CPU i GTX 1060 (`7338cdc + uncommitted changes`) dały 62 passed, 41 xfailed
(40 K-231, 1 K-373), 0 failed. Na kopii poza repo po poprawieniu konstruktorów i eksportu
pozostały cztery porażki K-481. Po objęciu całego celu GAN przez `dispatch_amp` na kopii 103 passed.
Triplet ma kwadraty odległości po normalizacji, dlatego wyrocznią jest
`F.triplet_margin_with_distance_loss` oraz `F.triplet_margin_loss` przy trzech równych wektorach.
KL sprawdza `F.kl_div` z poprawką na log(t + eps). IoU zwraca wektor strat.

Kontrola czułości na kopii poza repo wykryła wszystkie sześć zmian.
- `test_huber_threshold` wykrył sumę zamiast średniej i próg delta/2 (po 4 porażki).
- `test_kl` wykrył zamianę predykcji z celem (4).
- `test_triplet` i `test_triplet_identical_embeddings` wykryły brak marginesu (5).
- `test_focal` wykrył usunięcie składnika z gamma z pochodnej modulacji (4).
- `test_gan_loss` wykrył zamianę etykiet w vanilla i dla D w LSGAN (14).

### Przegląd F3.15a-C — F3.15a

Sprawdzono `2d6cee9` (testy) i `94f9eaa` (naprawa). Naprawy K-477, K-478 i K-479 są poprawne i usuwają przyczyny. W N z testów usunięto wyłącznie markery
`xfail` (w `test_conv_checkpoint_batches` przez zamianę `pytest.param(True, marks=…)` na `True`). Zmiany mieszczą się w plikach z promptu, a zmianę
zawartości `state_dict` opisuje D-098. Docstringi zawierają wzory z dwoma biasami i nazwami parametrów, uwagę o GRU w PyTorchu oraz kolejność i, f, o, g
w ConvLSTM. Opisy commitów wyjaśniają przyczyny. Opis commita testów ma niezręczne „reject no valid weight transfer”, a opis naprawy nie wspomina,
że ConvLSTM nadal robi kopię wag w każdym kroku (D-098). Nowe K-480 (drobne) i propozycja Z-098. Dopisano 6 przypadków (D-076).
Pod `j3c526au4kieo1` miał w MCP stan `EXITED`, więc GPU tylko na GTX 1060.

- **Punkt 1, pamięć GPU** (GTX 1060, float32, `used_bytes()` puli CuPy po rozgrzewce, LSTM 256 → 256, N = 8, `return_sequences=True`, sonda poza repo).
  Pamięć grafu przed `backward` na `2d6cee9` (kod sprzed naprawy) i `94f9eaa`:

  | | T = 50 | T = 100 |
  |---|---|---|
  | bez `autocast`, przed | 118,74 MB (2,375 MB/krok) | 239,58 MB (2,396 MB/krok) |
  | bez `autocast`, po | 15,58 MB (0,312 MB/krok) | 31,15 MB (0,311 MB/krok) |
  | `autocast`, przed | 63,48 MB (1,270 MB/krok) | 127,99 MB (1,280 MB/krok) |
  | `autocast`, po | 11,90 MB (0,238 MB/krok) | 23,78 MB (0,238 MB/krok) |

  Wagi zajmują 2,11 MB. Po naprawie graf trzyma jedną kopię wag na sekwencję, a koszt kroku nie zależy od T (bramki i stany).
  Po `backward` zostają tylko gradienty (2,3–2,9 MB), a po `del` 0 MB.
- **Punkt 2, torch** (sonda poza repo, `94f9eaa (clean)`). RNN (tanh i relu), LSTM i GRU, z biasem i bez, po 3 losowe rozmiary (n_in, hs, N od 2 do 16), T = 20,
  `return_sequences=True`. Wyrocznia: wzory w torch float64 z wagami z komórki. Potem 20 kroków `Adam(0.01)` wobec `torch.optim.Adam`. Maksymalny błąd względny
  (wynik i gradienty po 1. kroku / wagi po 20. kroku / wynik po 20. kroku): CPU i GTX 1060 float64 ≤ 1,2e-15 / 5,5e-15 / 6,9e-15, GTX 1060 float32
  ≤ 4,4e-7 / 1,0e-6 / 9,1e-6, CPU float32 ≤ 5,1e-7 / 1,1e-6 / 2,6e-6 poza jedną konfiguracją RNN z relu (n_in = 4, hs = 12, N = 12), gdzie wagi po 20 krokach
  różnią się o 0,19. Kod sprzed naprawy daje identyczne liczby, więc to nie regresja. Przyczyną jest chaotyczny trening: gradienty rosną do 1e6, a w 9. kroku
  znak jednego wejścia relu zależy od szumu float32. Torch float32 w tej konfiguracji trafia akurat po tej samej stronie co float64 (4,5e-7), ale w samym
  float64 zaburzenie wag startowych o 1e-6 daje w 1 z 8 losowań tę samą różnicę 0,19. Testy `slow` uczenia LSTM i GRU przechodzą (CPU, 2 passed).
- **Punkt 3, `Sequential`.** RNN, LSTM i GRU ze `stateful=True` w `Sequential(…, Dense(2))` i we własnym `Module` oraz ConvLSTM w `Sequential` po forwardzie
  z partią 2: rekurencyjnie brak `h_state` i `c_state` w `state_dict()`. Wczytanie do modelu używanego z partią 5 nie zgłasza błędu, przenosi wagi
  i zostawia jego stan bez zmian. Świeży model po wczytaniu działa z partią 7, a jego `state_dict()` też nie ma stanu. Stary checkpoint z `0.h_state`
  nie trafia do `_pending_state` ani do kolejnego `state_dict()`. `Sequential` i `Module` wczytują dzieci przez ich `load_state_dict`, więc filtr działa
  na każdym poziomie.
- **Punkt 4, komunikaty.** Podają oba kształty, np. `stored state has shape (2, 4), but the input needs (3, 4); call reset_state() before changing the input shape`,
  a dla jawnego stanu `initial_state has shape (3, 1), but the input needs (3, 4); provide a matching initial_state`. ConvLSTM podaje pełne
  (B, C, H, W). Przy LSTM komunikat nie mówi, czy chodzi o h, czy o c (drobne). Pojedynczy tensor zamiast pary w `initial_state` LSTM daje
  `too many values to unpack` (K-480).
- **Kontrola czułości** (kopie `94f9eaa` poza repo, oba pliki testów, CPU i GTX 1060, bez `slow`). Z promptu T wykryte wszystkie: `h_state` w `state_dict`
  (4 porażki), stary stan w `_pending_state` (4), brak kontroli kształtu (26), tylko h w LSTM (3), pominięty jawny stan (12), ConvLSTM bez H i W (5),
  `to_compute` w każdym kroku (12), wagi zapamiętane między forwardami (21). Własne wykryte: komunikat bez `reset_state()` (14), bez otrzymanego kształtu (26),
  odłączone wagi sekwencji (30), wczytanie zeruje stan odbiorcy (4), filtr wczytania pomija też `cell` (9). **Niewykryte przed dopisaniem:**
  brak `finally` (po wyjątku w środku sekwencji komórka zostaje z tymczasowymi wagami i samodzielne wywołanie po kroku Adama używa starych wag),
  kontrola zapisanego stanu mimo jawnego `initial_state` (stan z partii 2 blokuje wywołanie z jawnym stanem partii 3). Niewykryte i bez testu, bo mało warte:
  ConvLSTM sprawdza tylko h (c ma zawsze ten sam kształt co h, chyba że użytkownik podmieni je ręcznie), jawny stan opisany jako „stored state”.
- **Dopisane testy (D-076)** w `test_recurrent.py`, przechodzą na `94f9eaa` i padają na wymienionym uszkodzeniu:
  `test_explicit_state_new_batch` (3, kontrola zapisanego stanu mimo jawnego), `test_compute_after_error` (3, brak `finally`).

### F3.15a — naprawa (`94f9eaa`)

- K-477, D-098. RNN, LSTM, GRU i ConvLSTM pomijają stan bieżącej sekwencji przy zapisie i odrzucają stare
  klucze przed odłożeniem wag do `_pending_state`. Wczytanie wag zachowuje stan odbiorcy. Zeruje go `reset_state()`.
- K-478. Przed pętlą warstwa sprawdza h i ewentualne c. Błąd zawiera oba kształty i przy stanie zapisanym wskazuje `reset_state()`.
- K-479. RNN, LSTM i GRU po inicjalizacji komórki przygotowują wagi raz na sekwencję. Komórka wywołuje
  `_step` z gotowymi wagami, a samodzielnie przygotowuje je w każdym forwardzie. `finally` usuwa tymczasową
  krotkę także po wyjątku. Zachowano wywołanie `cell.forward` obserwowane przez `test_batch_lifetime`.
  ConvLSTM nadal przygotowuje wagi co krok (D-098). Uzupełniono wzory i docstringi. Poziom L4 bez zmian.
- Kontrola czułości na kopii poza repo, CPU, liczby porażek w wybranych testach:
  - zapis h_state: `test_stateful_checkpoint` i `test_conv_checkpoint_batches` (4),
  - odkładanie starego stanu: `test_legacy_state` i `test_conv_legacy_state` (4),
  - wyłączenie kontroli kształtu: `test_stored_shape`, `test_conv_stored_shape` i `test_initial_shape` (26),
  - tylko h w LSTM (3) i pominięcie jawnego stanu (12): `test_initial_shape`,
  - pominięcie H i W: `test_conv_stored_shape` (2),
  - przygotowanie wag w każdym kroku: `test_compute_once` (6),
  - pozostawienie wag na następny forward: `test_compute_after_adam` (3).
- Sonda CPU: wczytanie starych kluczy do używanych warstw zachowało stan. Wymuszony wyjątek w `_step`
  RNN, LSTM i GRU nie pozostawił tymczasowych wag ani nie zmienił stanu. Kolejny forward działał.
- Z-097 zrealizowana. Bez nowych K, Q ani Z. Przebiegi lokalne z OMP_NUM_THREADS=1, MKL_NUM_THREADS=1
  i tymczasowym CUPY_CACHE_DIR. Wcześniejszy powielony przebieg przed naprawą bez tych ustawień przerwano.

### F3.15a — testy (`2d6cee9`)

Nowe przypadki na `79d4ad3 + uncommitted changes` przed naprawą (CPU i GTX 1060, bez slow): 4 passed, 46 xfailed, 0 failed.
K-477 (8) obejmuje zapis, kontynuację stanu odbiorcy i stare klucze, K-478 (26) rozmiar partii, szerokość i wymiary map,
K-479 (12) liczbę wywołań na parametr w sześciu krokach, w tym 6 w autocast na GPU. Już przechodzą zmiana partii ConvLSTM
bez stateful i trzy porównania z torch po Adamie oraz dla samodzielnej komórki.

### Przegląd F3.15N-C — F3.15 i F3.15N

Sprawdzono `d30114a` (testy), `6f5fbd4` (naprawa) i `3b1be28` (STATUS). Naprawy są poprawne i usuwają przyczyny K-061, K-265, K-296, K-369–K-372.
W N z testów usunięto wyłącznie markery `xfail`, a jedyna zmiana asercji to zatwierdzona przez właściciela zmiana typu w `test_utils.py` (D-097).
Zmiany mieszczą się w plikach z promptu. Opisy commitów poprawnie wyjaśniają fan (K-265) i różnicę GRU wobec PyTorcha. Nowe K-477, K-478 i K-479 oraz propozycja Z-097.
Dopisano 17 przypadków (D-076). Pod `j3c526au4kieo1` miał w MCP stan `EXITED`, więc GPU tylko na GTX 1060.

- **Punkt 1, 20 kroków i Adam** (sonda poza repo, `3b1be28 (clean)`). Dla RNN (tanh i relu), LSTM i GRU po 3 losowe rozmiary (n_in, hs, N od 2 do 16),
  T = 20, `return_sequences=True`, `zero_bias=False`, z biasem i bez. Wyrocznie: `torch.nn.RNN` i `LSTM` z wagami z komórki (LSTM w kolejności i,f,g,o), GRU ze wzoru
  w torch. Potem 20 kroków `Adam(0.01)` wobec `torch.optim.Adam` na tych samych liściach. Maksymalne różnice dla wyniku, gradientów wejścia i wag
  po 1. kroku oraz wag i wyniku po 20. kroku: CPU float64 i GTX 1060 float64 ≤ 3e-15 (poza RNN relu: 1,9e-9), GTX 1060 float32 ≤ 2,7e-5,
  CPU float32 do 6,0. Duże wartości dotyczą tylko RNN z relu, gdzie |y| rośnie do 7,2e3, a |dW| do 1,5e7, czyli błąd względny ok. 5e-7. Po 20 krokach Adama wagi różnią się o ≤ 1,2e-6 (float32).
- **Punkt 2, stateful.** Po `eval()` warstwa kontynuuje zapisany stan bez dropoutu (zgodne z wyrocznią). Zmiana wielkości partii jest błędem (K-478):
  z 2 na 3 kończy się błędem rozgłaszania NumPy, a z 1 na 3 stan próbki 0 cicho rozgłasza się na wszystkie próbki (RNN, LSTM, GRU). W ConvLSTM każda zmiana partii
  lub rozmiaru obrazu daje błąd `concatenate`. Po forwardzie w trybie stateful `state_dict()` zawiera `h_state` (i `c_state` w ConvLSTM), wbrew pkt 5 promptu F3.15 (K-477).
  Wczytanie takiego stanu do świeżej warstwy odkłada go do `_pending_state`, którego warstwa bez własnych parametrów nigdy nie stosuje. Do używanej warstwy
  z inną partią kończy się `ValueError: could not broadcast` w `Tensor.load_state_dict`. Przy tej samej partii wczytanie kontynuuje zapisany stan.
- **Punkt 3, pamięć GPU** (GTX 1060, float32, `used_bytes()` puli CuPy). Brak wzrostu między krokami: 8 kroków treningu przy T = 300 (RNN 0,71 MB, LSTM 1,66 MB, GRU 1,54 MB stale),
  40 porcji TBPTT po 25 kroków w trybie stateful i 24 porcje ConvLSTM. Inferencja w `no_grad()` przy T = 100 i 1000 nie zostawia niczego, a graf bez `backward`
  zwalnia się po `del` przy wyłączonym `gc`. W obrębie jednej sekwencji graf trzyma jednak w każdym kroku pełną kopię wag (K-479). LSTM 256 → 256, N = 8:
  2,26 MB na krok przy 2,01 MB wag i ok. 0,09 MB bramek i stanów, w `autocast` 1,4–1,6 MB na krok. `to_compute` wywołuje się T × liczba parametrów razy (LSTM, T = 20: 320).
- **Punkt 4, docstring GRU.** Wzór zgadza się z kodem: reset przed `@ Uh`, z waży kandydata. Docstring pisze jednak jeden bias `bz`, `br`, `bh`,
  a kod dodaje dwa (`bz_ih + bz_hh` itd.). Brak nazw parametrów i uwagi, że PyTorch liczy `r * (h @ Uh + b_hh)` i waży przez z poprzedni stan.
  Podobnie `RNNCell` (jeden `b` zamiast `bxh + bhh`). `ConvLSTMCell` nie ma docstringu klasy, a `ConvLSTM` nie podaje wzoru ani kolejności bramek i,f,o,g. Do Z-097.
- **Kontrola czułości** (kopia `3b1be28` poza repo, oba pliki testów i `test_utils.py`, CPU i GTX 1060, bez `slow`). Z promptu T wykryte wszystkie:
  zamiana i z f (14 porażek), brak biasu zapominania (3), ucięty gradient przez c (11), nowa maska w kroku (`test_sequence_mask`), fan z `(n_in, hs)` (21)
  i brak transpozycji w GRU (`test_input_fan`, 2), stan z poprzedniej partii bez `stateful` (`test_stateless_batches`, 2). Własne wykryte: z w GRU waży
  poprzedni stan (15), reset po projekcji jak w torch (15), bramki ConvLSTM i,f,g,o (11), LSTM ignoruje activation, brak `bhh` w RNN (7), `reset_state(n)` z c = 1 (8),
  brak skali 1/p (4), brak dropoutu w ConvLSTM i w gałęzi RNN/GRU. **Niewykryte przed dopisaniem:** stan stateful z grafem w RNN, LSTM, GRU i ConvLSTM, odłączony
  zwracany stan, dropout także na c w LSTM, dropout aktywny w `eval()` (warstwy i ConvLSTM), zapisany stan wygrywa z jawnym `initial_state`.
- **Dopisane testy (D-076)**, wszystkie przechodzą na `3b1be28` i padają na wymienionym uszkodzeniu:
  `test_recurrent.py::test_returned_state_gradient` (3, odłączony zwracany stan; gradient wejścia, stanu początkowego i wag wobec torch tylko przez stan końcowy, także c),
  `test_dropout_masks_hidden_only` (3, dropout na c), `test_eval_disables_dropout` (3, dropout w eval), `test_explicit_state_overrides_stored` (3),
  `test_stateful_truncates_graph` (3, stan z grafem: gradient nie dociera do poprzedniej partii, a gradienty drugiej partii jak w torch ze stałym stanem),
  `test_convlstm.py::test_conv_eval_disables_dropout` i `test_conv_stateful_truncates_graph` (po 1).
- **Drobne.** (1) `LSTMCell.forget_bias` przechowuje połowę argumentu, więc `LSTMCell(4, forget_bias=2).forget_bias == 1`. Wynik jest poprawny, atrybut myli.
  (2) `hs.append(h.astype(backend.DTYPE))` w `return_sequences` nie zmienia typu: w `autocast` wynik i tak jest float16, jak przy samym ostatnim kroku.
  (3) Stan zapisany w trybie stateful w `autocast` jest float16. Bez K.

### F3.15N — naprawa warstw rekurencyjnych (`6f5fbd4`)

- RNN, LSTM i GRU oraz ich komórki i ConvLSTM na L4. Komórki inicjalizują wagi przy pierwszym użyciu.
  W GRU i LSTM aktywacja dotyczy kandydata. GRU liczy `(r * h) @ Uh` i waży kandydata przez z.
  W PyTorchu reset działa po projekcji, a z waży poprzedni stan.
- `y, final = layer(x, initial_state=state, return_state=True)` zachowuje gradient. Stan LSTM to (h, c).
  Sonda CPU float64 dla wszystkich trzech warstw dała maksymalną różnicę gradientu wejścia 0 po podziale 6 kroków
  na 2 + 4. Stan zapisany przez `stateful` jest odłączony. Usunięto pamięć wejść i kroków także w ConvLSTM.
- Na `d30114a + uncommitted changes` (kod z `6f5fbd4`) testy F3.15 dały 89 passed (22,16 s), w tym 27 na GTX 1060 i oba
  treningi sumy na CPU. K-060 potwierdzone ponownie bez zmian inicjalizatora. Po zgodzie właściciela
  na korektę starego testu (D-097) pełny szybki CPU 6084 passed, GTX 1060 `gpu and not slow` 4226 passed (310,83 s).
  Łącznie zdjęto xfail z 54 przypadków. Ruff bez wzrostu, w zmienionych plikach pozostało wcześniejsze
  F841 w utils.py poza RecurrentDropout.
- Po zatrzymaniu przebiegów bez postępu w autocast testy uruchomiono kolejno z CUPY_CACHE_DIR w katalogu
  tymczasowym sesji i OMP_NUM_THREADS=1, MKL_NUM_THREADS=1. Pod `j3c526au4kieo1` ma w MCP stan EXITED.
  Pełne `pytest -m gpu` wymaga nowego poda. Brak nowych K, Q i Z. W K-351 pozostają bloki z F3.17.

### F3.15 — testy warstw rekurencyjnych

`test_recurrent.py` i `test_convlstm.py`, bez zmian w bibliotece. Na `ea80d84 + uncommitted changes`
(CPU i GTX 1060) 35 passed, 54 xfailed strict, 0 failed. CPU szybkie 22/38, CPU slow 0/2, GPU 13/14 (passed/xfailed).
Na kopii poza repo (`ea80d84 + uncommitted changes` z tymczasowymi poprawkami) z `--runxfail` 89 passed,
w tym 27 na GTX 1060 i oba treningi sumy dwóch oznaczonych liczb na CPU.
Pod `j3c526au4kieo1` ma w MCP stan `EXITED`. Do pełnego `pytest -m gpu` potrzebny nowy pod (D-090).
Lokalnie przy braku zapisu w domyślnym cache CuPy pomogło ustawienie CUPY_CACHE_DIR na katalog tymczasowy sesji.

| Grupa | passed | xfailed | Pierwsza przyczyna |
|---|---:|---:|---|
| Komórki i bias zapominania | 14 | 11 | K-296 (3), K-265 (6), K-372 (2) |
| Konstruktory, sekwencje, odtworzenie, stateful, AMP i slow | 0 | 30 | K-061 F3.15N — Warstwy tworzą komórki ze swoimi opcjami biasu. |
| RecurrentBase, stany jawne, niezależne partie, pamięć i maska | 3 | 5 | K-369 (3), K-370 (2) |
| RecurrentDropout | 4 | 6 | K-371 (3), K-351 (3) |
| ConvLSTMCell i ConvLSTM | 14 | 2 | K-370, domyślne auto działa (K-060) |

- API ma jedną warstwę. Wyrocznią dla RNN i LSTM jest torch.nn z kolejnością i,f,g,o przy pakowaniu LSTM.
  W GRU reset poprzedza mnożenie przez Uh, a z waży nowego kandydata. ConvLSTM dzieli wynik conv2d na i,f,o,g.
- Po K-061 wychodzi K-296 (brak inicjalizacji), potem dla LSTM K-369. Dla jawnego stanu testy wywołują
  bezpośrednio zainicjalizowane RecurrentBase. Przyjęta konwencja testów to
  `y, final = layer(x, initial_state=state, return_state=True)`. Domyślnie pozostaje sam wynik.
  Stan ma kształt (N, hs), dla LSTM para (h, c), także w reset_state(batch_size).
- K-265 dla 256 wejść i 64 wyjść, He z gain 1,5 daje odchylenie 0,2644 zamiast 0,1326.
  K-351 dotyczy także chwili po wyjściu z autocast. O rzutowaniu decyduje `amp.STATE.enabled`,
  bo `active` może nadal oznaczać skalowanie straty.
- Kontrola czułości na oddzielnych wariantach kopii. Zamiana i z f w aktualizacji c psuje wyjście
  `test_sequence[cpu-options2-LSTM]`, odcięcie gradientu przez c psuje gradient wejścia w tym samym teście.
  Zerowanie biasu zapominania wykrywają `test_forget_bias` i `test_sequence_forget_bias`.
  Stan z poprzedniej partii wykrywa `test_stateless_batches` dla RNN i GRU. Nową maskę w każdym kroku
  wykrywa `test_fixed_mask[True-0.5]`. Odwrócony fan wykrywa sześć przypadków `test_input_fan`.
- Brak nowych K, decyzji właściciela, Q i Z. F3.15N obejmuje wszystkie powyższe xfail.

### F3.14d — rozgrzewka MHA i zakres pozycji względnych

- T na `a669af5 + uncommitted changes`, cztery pliki CPU. 130 passed, 12 xfailed.
  K-473 × 1 (46 z 64 wartości różniło się w pierwszym backward), K-474 × 4, K-476 × 7.
  W commicie testowym `d1f4ec8` przypadki D-095 omyłkowo oznaczono zajętym numerem K-475 (kwantyzacja).
- N wdraża D-095 także dla współdzielonego enkodera. Stan z niezerowymi tabelami daje identyczne
  wyniki dla długości 3 i 8. Poziomy modułów bez zmian. Bez nowych Q ani Z.
- Kontrola czułości na kopii poza repo wykryła 8/8 zmian.
  `test_checkpoint_lazy_mha` wykrył warunek tylko dla liści i flagę pomijającą pierwszy krok.
  Oba warianty `test_weightless_checkpoint` wykryły powtarzanie rozgrzewki.
  `test_invalid_relative_max_len` wykrył przepuszczenie 0 i brak kontroli typu (2.5).
  `test_block_relative_max_len` wykrył pominięcie argumentu w enkoderze i przekazanie go
  tylko do uwagi krzyżowej w dekoderze. Wszystkie trzy warianty `test_transformer_relative_max_len`
  wykryły pominięcie argumentu przy tworzeniu bloków.

### F3.14c — opcje SSH w PowerShellu i Git Bash

Przed poprawką test dla klienta Gita i ścieżki bez spacji odtworzył `invalid quotes` (255).
Po poprawce `ssh -G -F none` w PowerShellu i Git Bash dało po 4 passed (Windows OpenSSH 9.5p1
i Git OpenSSH 9.7p1, katalog bez spacji oraz z dwiema kolejnymi spacjami). Test sprawdza adres,
port i pełną ścieżkę `known_hosts` na stanie tymczasowym. Pod `j3c526au4kieo1` miał stan `EXITED`
w MCP, więc nie uruchamiano `check`. Bez nowych K, Q ani Z. Poziomy modułów bez zmian.

### Przegląd F3.14b-C — F3.14b

Sprawdzono `655aafa` (testy) i `8d1b28f` (naprawa). Naprawa jest poprawna i mechaniczna, usuwa przyczynę K-421 (cykl `out` ↔ `_backward`).
W N z testów usunięto wyłącznie markery `xfail` K-421. Zmiany obejmują tylko `ops.py`, `tensor.py`, `utils.py`, test z zakresu i STATUS.md.
Docstringi `_parent_grads` i `_release_graph` opisują wybór (wkłady nadal dopisywane do `p.grad`) i cykl. Opis commita wyjaśnia, czemu licznik
referencji nie zwalniał cyklu, podaje pomiar F3.14 i porównuje z `backward(ctx, grad_output)` w PyTorchu. Nowych K i Z brak. Dopisano 1 test (2 przypadki, D-076).

- **Punkt 1, `out` w regułach.** Analiza `symtable` wolnych zmiennych wszystkich funkcji zagnieżdżonych w trzech plikach: przed naprawą 47 reguł w `ops.py`
  przechwytywało `out` (`sort` — `values_tensor`), po naprawie żadna. Jedyna inna zmiana zbioru wolnych zmiennych to tablica `out_data` w `inv`, `det` i `softmax`.
  Reguła kopii w `tensor.py` trzyma tylko źródło (`self`), `checkpoint` kształt `output_shape`. Wszystkie 48 funkcji z regułami w `ops.py` jest w rejestrze.
  Kontrola dynamiczna: wtyczka pytest poza repo podmienia `Tensor.__setattr__` i przy każdym przypisaniu `_backward` szuka wyniku wśród obiektów osiągalnych
  z reguły (komórki domknięć, `functools.partial`, metody związane, wartości domyślne, kontenery). Na `8d1b28f (clean)`: `pytest` 6003 passed,
  220 751 reguł bez naruszeń; GTX 1060 `gpu and not slow` 4199 passed, 152 712 reguł bez naruszeń. Na `655aafa` ta sama wtyczka zgłasza naruszenia.
  Test tabeli przechodzi dla wszystkich 89 operacji.
- **Punkt 2, wzory bez zmian.** Ten sam skrypt na kopiach `655aafa` i `8d1b28f`, CPU float64, stałe ziarno, losowe projekcje wszystkich wyników:
  404 przypadki rejestru (89 operacji), 423 tablice forward i 526 gradientów wejść są bitowo identyczne, wyjątków brak. Diff `ops.py` to wyłącznie
  `out.grad` → `grad_out`, usunięte przypisania `grad_out = out.grad` i `out.data` → `out_data`. W bibliotece nie ma operacji in-place na wynikach
  z regułami `inv`, `det` i `softmax`, więc zapisana tablica daje to samo co dawne `out.data`.
- **Punkt 3, pomiar puli** (GTX 1060, sonda poza repo, modele z `02_cnn_cifar10.py` i `03_char_gpt.py`, losowe dane, partie 128 i 64, float32,
  rozgrzewka z `backward` i `gc.collect()`, potem `gc` wyłączony, forward + `CrossEntropy` bez `no_grad()` i `del`). Na `8d1b28f (clean)` przyrost
  `used_bytes()` po każdej z 5 partii wynosi 0 B dla CNN, CNN + AMP, GPT i GPT + AMP. Na `655aafa` po 1 i 2 partiach: CNN 672,5 / 1346,4 MiB,
  CNN + AMP 532,0 / 1064,6 MiB, GPT 1298,2 / 2599,4 MiB, GPT + AMP 952,0 / 1905,5 MiB (F3.14, RTX 4090: 604, 463, 1301, 953 MiB na partię).
- **Punkt 4.** `checkpoint`, hooki, `retain_graph` i AMP: wyniki w wierszu „Testy” w §1, 0 failed. Pełne `-m gpu` czeka na nowy pod; w zakresie nie ma testów `slow`.
- **Kontrola czułości** (kopia `8d1b28f` poza repo, `test_graph_release.py`, CPU). Wykryto 14/14 uszkodzeń. Z promptu: `out` w regule `elementwise_op`
  (29 porażek, m.in. `[add]`), `softmax` trzyma tensor wyniku (`[softmax]`), `_parent_grads` przekazuje `None` (31), `retain_graph=True` zwalnia graf (12).
  Własne: `out` przez `functools.partial` w `sum` (`[sum]` i 6 strat), metoda związana `out.numpy` w `inv` (`[inv]`), `out_cp.shape` w `checkpoint`
  i `out` w regule kopii (`test_checkpoint_releases_outer_graph_without_backward`), przekazanie zapisanego `self.grad` (`test_backward_passes_hook_gradient_and_releases_graph`),
  brak przywracania gradientów rodziców (31), `out` w regułach `split`, `svd` i `sort` (warianty tabeli) oraz w `_unary_op` (22).
  Nie wykryto: cyklu na samym wyniku tworzonego tylko przy `retain_graph=True` (wynik w liście na sobie albo w domknięciu własnego hooka).
- **Dopisany test (D-076).** `test_graph_release.py::test_retained_graph_released_with_result[plain|checkpoint]`: po `backward(retain_graph=True)`
  graf zostaje, dopóki żyje wynik (gradient jak w torch z `checkpoint`), a po `del` wyniku słabe referencje wygasają przy wyłączonym `gc`.
  Przechodzi na `8d1b28f`, pada na `655aafa` (K-421) i na obu uszkodzeniach wyżej, których pełne `pytest` poza nim nie wykrywa.
- **Drobne.** (1) Prompt mówił o 3 regułach w `tensor.py`. Reguła jest jedna (kopia), dwie pozostałe zmiany to puste reguły domyślne. (2) Reguła `tile` trzyma
  tablicę wyniku `data` tylko po to, żeby odczytać `data.ndim` (`ops.py:2563`). To nie cykl i tak było przed zmianą, ale `grad_out.ndim` wystarczy. Bez K.
  (3) Przy jednym uszkodzeniu pełnego `pytest` padł też `test_tensor.py::test_visualize_shared_subgraph[utf-8]`, który nie woła `backward`. To przypadkowy
  skutek uboczny zepsutego kodu; na czystym kodzie test przechodzi w każdym przebiegu.

### F3.14b — naprawa K-421 (D-091)

- `Tensor._parent_grads` przekazuje regule gradient bieżącego przejścia. Nadal sumuje wkłady dla powtarzanych operandów przez
  `p._accumulate_grad` i przywraca wcześniejsze gradienty rodziców w `finally`. Nie nadpisuje już `self.grad`.
  Po `backward` nadal obowiązuje D-070. Bez `backward` wystarcza usunięcie ostatniej referencji do wyniku.
- Kontrola zmiennych domknięć w skompilowanym kodzie objęła 48 reguł operacji, kopię tensora i `checkpoint`.
  Żadna nie przechwytuje `out`, `values_tensor` ani `out_cp`. `inv`, `det` i `softmax` przechowują tablicę, `checkpoint` kształt.
  `exp`, `sqrt` i `tanh` nadal liczą pochodne z wejścia, a `sigmoid` zachowuje stabilny wzór z `z` i mianownikiem.
- Porównanie CPU float64 ze stałym ziarnem i tymi samymi projekcjami wyników. Wszystkie 526 gradientów wejść
  z 404 przypadków rejestru (89 operacji) było bitowo identycznych na kopii `655aafa` i po naprawie.
  W osobnej próbie po naprawie wygasło wszystkich 1029 słabych referencji do węzłów tych grafów przy wyłączonym `gc`.
- GTX 1060, `655aafa + uncommitted changes`, wyłączony `gc`. W osobnej próbie jak w teście puli po każdym z 5 forwardów
  zajęte było 4608 B. Powtórzono pomiar dla dwóch warstw `Dense(1024)` bez aktywacji, partii 512 i float32.
  Po rozgrzewce w `no_grad()` wykonano 5 wywołań z `detach()`, za każdym razem usuwając wynik.
  Na kopii `655aafa` pula wzrosła o 112,03 MiB, po naprawie przyrost wyniósł 0 B.
- `GAN.step` i `nn/gans/utils.py:76` pozostają w F7. Zamrożona kwantyzacja bez zmian (K-475). Bez nowych Q ani Z.

### F3.14b — testy czasu życia grafu (`655aafa`)

Przed naprawą (`9e87ee5 + uncommitted changes`, CPU i GTX 1060) w `test_graph_release.py` 52 passed, 95 xfailed (strict, K-421).
Przy wyłączonym `gc` słabe referencje pozostawały żywe. W `add`, `softmax`, `clone` i `checkpoint` potwierdzono bezpośrednią referencję do wyniku w domknięciu.

| Nowe przypadki | Przed naprawą | Przyczyna |
|---|---|---|
| Pierwszy przypadek każdej operacji z gradientem w `OPS`, także wszystkie wyniki `split`, `sort` i `svd` | 89 xfailed | K-421 |
| Dwie warstwy Dense z `detach()`, pierwszy przebieg `checkpoint` z `enabled_grad()` na CPU i GPU, porzucony wynik `checkpoint` z `clone` | 4 xfailed | K-421 |
| GPU, `autocast` i pula po 5 forwardach (osobny pomiar 4608 → 30 720 B) | 2 xfailed | K-421 |
| Dwa przejścia z różnymi gradientami, hook, akumulacja jak w PyTorchu, zwolnienie po drugim przejściu | 1 passed | — |

Kontrola czułości na kopii poza repo z tymczasową naprawą (CPU i GTX 1060, `9e87ee5 + uncommitted changes`, `--runxfail` 147 passed).
Każda zmiana osobno spowodowała porażkę. Odczyt `out.requires_grad` w regule `elementwise_op` wykrył
`test_op_releases_graph_without_backward[add]`, odczyt `out.data` zamiast zapisanej tablicy wykrył wariant `[softmax]`.
`test_backward_passes_hook_gradient_and_releases_graph` wykrył wywołanie `_backward()` bez gradientu oraz zwolnienie grafu mimo `retain_graph=True`.

### Przegląd F3.14a-C — F3.14a

Sprawdzono `43e7779` i `2b11830`. Naprawy K-456, K-457, K-465, K-467 i K-468 są poprawne matematycznie i usuwają przyczyny. Naprawa K-455 wprowadziła regresję (K-473).
W N z testów usunięto wyłącznie markery `xfail`, a T zmieniło w istniejących testach tylko import (`ModuleList`). Zmiany obejmują pliki z zakresu
i docstring `DropPath`, o który prosił prompt. `max_len` jest ostatnim argumentem MHA, zgodnie z D-086. Opisy commitów poprawnie wyjaśniają przyczyny.
Nowe K-473 i K-474, propozycja Z-096. Dopisano 2 przypadki (D-076). Pod `j3c526au4kieo1` miał w MCP stan `EXITED`, więc wszystkie przebiegi GPU
zrobiono na GTX 1060 na `2b11830 (clean)`, a nowy test na `2b11830 + uncommitted changes`.

- **K-465** (punkt 1). Sonda poza repo uruchamia `LinearAttention` w `autocast` na GPU i porównuje z wyrocznią w torch (float32, wzór n/(d + 10⁻⁶)).
  Kernel: mapy elu, relu i identity (identity z dodatnimi cechami), B i H od 1 do 3, T i S od 1 do 8, maski kluczy z całą próbką zasłoniętą
  i zapytania relu z φ(q) = 0. MHA z tym kernelem: GQA i zasłonięta próbka. W 1500 konfiguracjach kernela i 500 MHA wyniki i gradienty są skończone.
  Największy błąd względem skali składników (gradient przy odciętym mianowniku) wynosi 1,9·10⁻² dla kernela i 2,4·10⁻² dla MHA z mapą identity,
  w granicach float16. Na kodzie sprzed naprawy NaN daje 371 z 600 konfiguracji kernela i 149 z 200 konfiguracji MHA. Dla niezerowych mianowników
  stary i nowy kod dają wyniki identyczne bit w bit: 240 konfiguracji (960 tablic) w float64 na CPU i w `autocast` na GPU. Przy bardzo małym,
  ale niezerowym mianowniku (φ(q) = 10⁻⁵ w float16) gradient Q wynosi 592 i jest skończony.
- **K-468** (punkt 2). Sonda porównuje MHA w trybie relative z referencją w torch z `clamp` przy tych samych wagach. 60 konfiguracji: H 1, 2 i 4
  z dzielnikami jako `n_kv_heads`, tabela dla m od 1 do 4. Przypadki: (a) jawne `max_len` i sekwencje dłuższe niż tabela; (b) zakres z krótkiego
  pierwszego wywołania, potem dłuższe; (c) dekodowanie fragmentami po 1–2 tokeny z cache i maską przyczynową, gdzie wynik i gradienty x, W i tabeli
  równają się pełnemu forwardowi; (d) uwaga krzyżowa z kontekstem dłuższym niż tabela, która nie tworzy tabeli i daje wynik jak bez odchylenia (D-085);
  (e) `LocalAttention`. Największy błąd: 1,5·10⁻¹⁴ na CPU w float64 i 2,5·10⁻⁶ na GPU w float32. Tabela jednokomórkowa (m = 1) przesuwa cały wiersz
  softmaxu, więc jej gradient wynosi dokładnie 0. Porównano go względem skali dWq. Stan z `max_len=8` wczytany do nowej MHA z `max_len` None, 2, 8
  i 20 daje tabelę (3, 15) i ten sam wynik dla długości 3 i 11, bo szerokość z zapisu wygrywa z argumentem.
- **K-467** (punkt 3). Maski (B, S) i (B, 1, 1, S) jako float, bool i `Tensor` oraz wspólne (S,), (1, S) i (1, 1, 1, S) dają wynik i gradienty
  jak wyrocznia (10⁻¹²). Maski (B, 1, T, S), (B, H, 1, S), (1, 1, T, S), (B, H, T, S), (T, S) przy T ≠ B i (B, S + 1) dają `ValueError`
  z kształtem. Maska (B, 1, S) też daje `ValueError`. Według rozgłaszania to (1, B, 1, S), czyli oś głowic, a SDPA też jej nie przyjmuje,
  więc to spójne. Dwuwymiarowa maska oznacza w `LinearAttention` (B, S), a w SDPA (T, S). Maska przyczynowa (T, S) przy T = B przechodzi więc
  jako maska kluczy. Kształtów nie da się rozróżnić, a docstring opisuje 2D jako (B, S), więc bez K.
- **Punkt 4.** Testy F3.9, F3.9N-C, F3.10 i F3.10N-C są bez zmian i przechodzą: pięć plików z zakresu 218 passed (CPU i GPU), `pytest` 5908 passed na `2b11830 (clean)` i 5910 passed (71 s) z dopisanym testem,
  GTX 1060 `gpu and not slow` 4196 passed (93 s). Łącznie 0 failed, 0 xfailed.
- **K-473, regresja naprawy K-455.** Warunek „tylko liście” pomija warstwę, która ma własne leniwe wagi i podwarstwę `BaseLayer`. Skan AST
  repo znajduje dwie takie klasy: `MultiHeadAttention` (kernel `attention`) i `WindowAttention`. Tę drugą ratują leniwe liście `Dense`. Blok, w którym
  leniwe wagi ma tylko MHA, nie robi rozgrzewki. Wynik przeliczenia w backward różni się wtedy od wyniku forwardu. Test padałby na obecnym kodzie,
  więc go nie zacommitowano.
- **Drobne.** (1) `max_len` ≤ 0 kończy się błędem NumPy (K-474). (2) `Transformer(max_len=512)` i bloki nie przekazują `max_len` do MHA
  w trybie relative (F3.14d, D-095). (3) W docstringu MHA pusta linia między `keep_prob` i `max_len` (`multihead_attention.py:27`).
  (4) Prompt proponował `where(d > 0, …)`, a wdrożono `d != 0`, żeby ujemne mianowniki mapy identity zachowały wzór F3.10. Zapisano to przy K-465,
  a teraz pilnuje tego test.

**Kontrola czułości na kopii poza repo** (pięć plików z zakresu, CPU i GPU). Z 13 własnych uszkodzeń wykryto 9: usunięcie `+1e-6`
(`test_linear_attention`), przyjęcie masek zależnych od głowic (`test_linear_rejects_non_key_mask`), przycięcie tylko z jednej strony i węższe przycięcie
(`test_relative_clipped_distances`), `max_len + 1` (`test_relative_max_len`), szerokość tabeli bez zapisu (`test_lazy_state_longer_table`),
rozgrzewka w każdym kroku (`test_weightless_checkpoint`), brak rozgrzewki (`test_lazy_checkpoint`, `test_nested_lazy_checkpoint`) i `Reshape(-1)` z `()`
(`test_reshape_output_shape`). Przeszły: (1) zerowanie wierszy z mianownikiem poniżej 10⁻³ i (2) warunek `d > 0`. Oba wykrywa dopisany test.
(3) Przyjęcie (B, 1, S) jako maski kluczy to inna konwencja, a nie błąd. (4) Jedna zmiana okazała się równoważna kodowi.

**Dopisany test (D-076).** `test_attention.py::test_linear_nonzero_denominators` z dwoma przypadkami: relu z mianownikami ok. 2–3,5·10⁻⁴ i identity
z ujemnymi mianownikami. Wynik i gradienty porównuje ze wzorem Eq. 4 w torch w float64. Przechodzi na `2b11830` i na kernelu sprzed naprawy.
Wykrywa próg `d > 1e-3` (oba przypadki), warunek `d > 0` (identity) i usunięcie `+1e-6`.

### F3.14a — testy i naprawa

- T na `e8f0eef + uncommitted changes`: pięć plików na CPU 175 passed, 11 xfailed (K-455–457, K-467–468).
  GTX 1060, `e8f0eef + uncommitted changes`: trzy nowe przypadki AMP z `--runxfail` odtwarzają K-465.
  Commit `43e7779` zawiera 14 przypadków ze ścisłym xfail. W N usunięto tylko te markery z testów.
- Kontrola czułości na kopii poza repo (`43e7779 + uncommitted changes`, AMP na GTX 1060), 7/7 wykrytych zmian.
  Rozgrzewkę kontenerów wykrywa `test_weightless_checkpoint`, rozmiar z samego wejścia `test_reshape_output_shape`,
  a `assert` zamiast wyjątku `test_patch_merging_length`. Iloraz bez ochrony wykrywają `test_linear_zero_denominator`
  i `test_linear_projection_gradients`, złą oś maski `test_linear_pad_mask`, dopełnienie tabeli zerami
  `test_relative_clipped_distances`, pominięcie `max_len` w MHA `test_relative_max_len`.
- Dodatkowa sonda CPU potwierdziła osiem kształtów maski kluczy, stały rozmiar tabeli przy `max_len=None`
  (długości 3 → 6) oraz wartość błędnego `keep_prob` w komunikacie DropPath. Poziomy modułów bez zmian.
- RunPod `j3c526au4kieo1` przeszedł kontrolę SSH, przed testami SSH zwróciło 255, MCP pokazał EXITED.
  Bez zadań w tle tej sesji. Pełne `pytest -m gpu` wymaga nowego poda (D-090, D-094). W pięciu plikach brak testów slow.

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
- **Prompty F3.15–F3.26.** Wszystkie wymienione pliki istnieją, a cytowane K są otwarte poza K-366 (naprawione w F3.9N, usunięte z F3.19) i K-095 (tło w F3.21N).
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

### F3.13 — znakowy GPT na Tiny Shakespeare (M3)

`examples/03_char_gpt.py` korzysta z `load_tiny_shakespeare(return_text=True)` (cache biblioteki), słownika 65 znaków i podziału tekstu 90/10 przed utworzeniem okien.
Seed 42, losowe okna treningowe, T = 128, partia 64, `Transformer(decoder_only=True)`, d = 128, 4 głowy, 4 bloki, FFN 512, RoPE.
`Trainer` dostaje logity (B·T, 65) i cele (B·T,), Adam z rozgrzewką przez 20 kroków do 0,0015 i liniowym spadkiem w drugiej połowie.
Walidacja w float32 liczy średnią CrossEntropy po każdej parze kolejnych znaków w ostatnich 10% tekstu, włącznie z krótką końcówką.
Generowanie w przykładzie używa temperatury 0,8, top-k = 10 i cache KV. Po 128 znakach odbudowuje cache z ostatnich 64. Bez zmian biblioteki i obejść, K-417 pozostaje w F7.

Wszystkie wyniki GPU poniżej dotyczą `15eaec5 + uncommitted changes` (F3.13). Czas treningu obejmuje rozgrzewkę, średnia kroku pomija pierwsze 5 kroków i uwzględnia synchronizację GPU.
Pamięć to maksimum `cupy.get_default_memory_pool().total_bytes()` po krokach treningu w procesie przykładu, łącznie z wolnymi blokami puli. Pomiar nie obejmuje kontekstu CUDA ani alokacji poza pulą.

| Karta | Kroki | AMP | Strata walidacyjna | Trening | ms/krok | GiB |
|---|---:|---|---:|---:|---:|---:|
| GTX 1060 | 50 | nie | 3,343311 | 30,4 s | 623,31 | 1,348 |
| GTX 1060 | 50 | tak | 3,343293 | 40,0 s | 798,59 | 1,021 |
| RTX 4090, RunPod | 50 (test) | nie | 3,343323 | 33,5 s | 30,09 | 1,348 |
| RTX 4090, RunPod | 2000 | nie | **1,517552** | 63,1 s | 30,90 | 1,348 |
| RTX 4090, RunPod | 2000 | tak | **1,527485** | 97,4 s | 45,90 | 1,023 |

AMP zmniejszyło rezerwację puli o 24,3% na GTX i 24,1% na RTX, ale wydłużyło krok odpowiednio o 28,1% i 48,5%.
Porównując 50 kroków GTX z 2000 na RTX po rozgrzewce, RTX wykonuje krok ok. 20,2× szybciej bez AMP i 17,4× szybciej z AMP.
Na RTX pierwszy krok testu 50 kroków trwał 32 s. Wyniki dotyczą tej konfiguracji, a pomiar GTX bez AMP częściowo pokrywał się z testami CPU.

Komendy z katalogu repozytorium (17.12.2026 UTC, pod `j3c526au4kieo1`, RTX 4090, RunPod):

```text
python scripts/remote_gpu.py check --wait 300
python examples/03_char_gpt.py --device gpu --steps 3 --batch-size 4
python examples/03_char_gpt.py --device gpu --steps 50
python examples/03_char_gpt.py --device gpu --steps 50 --amp
python -m pytest -q -s -m "slow and network and gpu" tests/examples/test_char_gpt.py
python scripts/remote_gpu.py run -- python -m pytest -q -s -m "slow and network and gpu" tests/examples/test_char_gpt.py
python scripts/remote_gpu.py start F3.13-noamp -- python examples/03_char_gpt.py --device gpu
python scripts/remote_gpu.py start F3.13-amp -- python examples/03_char_gpt.py --device gpu --amp
python scripts/remote_gpu.py log F3.13-noamp --tail 45
python scripts/remote_gpu.py log F3.13-amp --tail 45
python scripts/remote_gpu.py status
```

- GTX 1060, próba 3 kroków z partią 4 przed uproszczeniem odczytu logitów podczas generowania: walidacja 4,188815, 19,2 s, 216,89 ms/krok po 2 krokach rozgrzewki, 0,101 GiB.
- `tests/examples/test_char_gpt.py` po 50 krokach wymaga straty poniżej ln(65) − 0,5 ≈ 3,6744. GTX 1060 i RTX 4090, RunPod po 1 passed, 0 failed, 0 xfailed (97,69 i 61,18 s, zdalnie ok. 22:12–22:13).
- RTX 4090, RunPod, `F3.13-noamp` 22:13:56–22:15:12, `F3.13-amp` 22:15:42–22:17:32, oba exit 0. Łącznie 186 s (0,052 h) z walidacją i generowaniem. Czasy według `started` i mtime `exit_code`.
- Dodatkowa kontrola na CPU potwierdziła kolejność celów walidacji z krótką końcówką, 500 znaków po długim prompcie i zgodność logitów dla pozycji 128 z cache i bez (maks. różnica 1,09·10⁻⁶).
- Szybkie testy `python -m pytest -q`: 5897 passed (112,67 s). `python -m pytest -q -m "gpu and not slow and not network"` na GTX 1060 i `python scripts/remote_gpu.py run --no-sync -- python -m pytest -q -m "gpu and not slow and not network"` na RTX 4090, RunPod: po 4193 passed (130,65 i 63,81 s, zdalnie ok. 22:17:40–22:18:50). Wszędzie 0 failed, 0 xfailed.
- `ruff check lunarlearn tests --statistics`: 67 istniejących problemów. `ruff check examples/03_char_gpt.py tests/examples/test_char_gpt.py` czysty.
- O 22:19 UTC `status` bez działających zadań, MCP `RUNNING`. Pod pozostawiony właścicielowi (D-090). Bez nowych K, Q ani Z.

RTX 4090, RunPod, bez AMP, prompt `ROMEO:\n` i 500 nowych znaków:

```text
ROMEO:
I will not stay, he would I am the nurse
That I had, the wise and mocks of your high.

LEONTES:
At thou hast meet in the plate.

LEONTES:
Well, sir, in painted forget thee by discover:
And he met the condation of the gods of treachery,
What sentence with thine, both orgess are touch
And was to the provost. By a tribunes stands,
And frame in the honour of the gentleman harm;
For thou shouldst, and my wife may go.

CLARENCE:
Will you are nothing defend; and his face?

GREGORY:
To him in the matter
```

RTX 4090, RunPod, AMP, ten sam prompt i 500 nowych znaków:

```text
ROMEO:
The truth is not do stand fled on his brother,
I am a brave him and patient by the bitter
In burnt to make at as home and free day;
And, whose words be now her dier souls
To close the complexions of my beward:
And that hath he, will the pinch of his prison,
Or woe marking, and thy tears wounded by thine.

DUCHESS OF YORK:
I will go has were a pressent for a mirit,
That hast not so fairer combined of cousin,
To rive thing to your human to the sorrow.
Welcome the proclaim'd with a good word.

LUCI
```

### F3.12 — białe znaki w Unigram i BPE

- `tests/tokenizer/test_whitespace.py` sprawdza 9 presetów, własne wzorce z `build_regex` i brak wzorca.
  Domyślny Unigram scala odstępy i pomija skrajne, BPE bez wzorca zachowuje je w obu trybach.
  Przy wyłączonych `keep_whitespace` i `leading_space` pozostają same słowa.
- Przed naprawą 324 nowe przypadki przeszły, a 66 ujawniło K-046 (ścisły xfail).
  Na kopii poza repo po usunięciu tylko pierwszego znacznika przeszło 390/390.
  W `test_unigram_boundary_whitespace` dopisanie `.strip()` dało 66 porażek,
  `.lstrip()` i `.rstrip()` po 55 (odpowiednio m.in. `" ala"` i `"ala "`).
- Testy w `3f8e398` — pełny szybki zestaw 5831 passed, 0 failed, 66 xfailed.
  Po naprawie K-046 usunięto marker xfail. W `tests/tokenizer/` przeszły wszystkie 433 przypadki.

### Przegląd F3.11N-C — F3.11 i F3.11N

Sprawdzono `d1a700a`, `6fa6b57` i `5e3ec84`. Naprawy są poprawne matematycznie i usuwają przyczyny, bez obejść. W N z testów usunięto wyłącznie markery
`xfail` (zostały nieaktualne komentarze o kolejności K w `test_transformer.py:77,147,181,201,237` i `test_blocks.py:184` oraz `pytest.param` bez markerów).
Zmiany obejmują tylko pliki z zakresu. `Dense` bez zmian, więc pkt 4 nie dotyczy (F2.3 przechodzi w pełnym `pytest`). Opis commita poprawnie wyprowadza
K-412: dL/dz = (diag(p) − ppᵀ)(softmax(p) − y), co przy jednostajnym p daje (softmax(p) − y)/V. Nowe K-470 i K-471 (poza zakresem), propozycja Z-087.
Dopisano 8 przypadków (D-076).

- **Model enkoder–dekoder kontra torch** (pkt 1 i 5). Niezależny model z `nn.TransformerEncoderLayer` i `nn.TransformerDecoderLayer` (2 + 2 warstwy,
  `norm_first` True i False), `F.embedding(padding_idx=0)` i `F.linear` z tym samym W, prawy padding źródła i celu, także `encoder_only` i `decoder_only`.
  Strata, gradienty wszystkich parametrów i parametry po każdym z 20 kroków: Adam, SGD, SGD z zanikiem 0,1 (w torch sprzężony, tu odłączony, dla SGD
  bez momentu to ten sam krok) i AdamW z zanikiem 0,05. CPU float64: 24/24 konfiguracji do 2·10⁻¹². GPU float32: 24/24 do 6·10⁻⁵. Wiersz paddingu W
  zgadza się z torch, czyli projekcja go uczy, a wyszukiwanie nie.
- **Wspólna waga po wczytaniu stanu i przeniesieniu** (pkt 2). 45 sprawdzeń dla trzech odmian: stan wczytany do świeżego modelu przed pierwszym forwardem,
  do modelu już zainicjalizowanego, świeży model ze stanem przeniesiony `to("gpu")` przed forwardem, zainicjalizowany model przeniesiony na GPU oraz stan
  z GPU wczytany do świeżego modelu na CPU. Za każdym razem `linear.W is enc_embedding.W`, bias (1, V) leży na właściwym urządzeniu, `parameters()`
  podaje W raz, a po kolejnych krokach Adama tablica wyszukiwania jest tą samą tablicą co projekcja.
- **Cache w partii z paddingiem** (pkt 3 i 6). Dekoder i enkoder–dekoder, 6 trybów pozycji, `pre` i `post`, GQA 4/4, 4/2 i 4/1, dwie warstwy dekodera,
  partia 3 z lewym, prawym i środkowym paddingiem celu oraz paddingiem źródła. Podziały po tokenie, 2+1+3, 3+3 i 1+4+1, a także zachłanne generowanie
  6 tokenów z promptów różnej długości z lewym paddingiem. 3074 porównania z pełnym forwardem na CPU (10⁻⁹) i GPU (2·10⁻⁴), bez rozbieżności.
  Cache uwagi krzyżowej to ten sam obiekt we wszystkich krokach i ma długość źródła. `encoder_only` z `use_cache=True` zwraca `None` i ten sam wynik.
- **Uwaga własna po zmianie MHA** (pkt 6). Obecna MHA i wersja sprzed `6fa6b57` z tymi samymi wagami: 4 kernele × 5 trybów (z losowym `rel_bias`)
  × GQA 4/4, 4/2 i 4/1 × z maską i bez × podziały cache 5, 2+3 i po tokenie. Wynik oraz gradienty x, Wq, Wk, Wv, Wo i `rel_bias` są identyczne bit w bit
  na CPU (360 konfiguracji). Na GPU różnica wynosi najwyżej 1,5·10⁻⁵. Testy F3.9, F3.9N-C, F3.10 i F3.10N-C przechodzą bez zmian na CPU i GPU.
- **Kontrola czułości** na kopii poza repo. Wykryto 11/11 zmian z promptu T, w tym osobno samo ALiBi i relative w uwadze krzyżowej. Wykryto też 12 z 16
  własnych zmian: pominięte lub przesunięte o jeden pozycje w cache (`test_model_cache`), brak maski krzyżowej lub maski enkodera (`test_padding_isolation`,
  `test_transformer`), ujemny `padding_idx` bez normalizacji i `True` jako indeks (`test_embedding.py`), wiązanie W bez inicjalizacji `Dense`, `pad_idx`
  nie z embeddingu, RoPE zapytań bez przesunięcia, `encoder` zawsze zwracający krotkę oraz `if self.cross_attn`. Przeżyły trzy uszkodzenia: zapomniana
  maska paddingu prefiksu, brak maski przyczynowej po prefiksie i maska paddingu zapisana tylko z pierwszego kawałka. Dotychczasowe testy cache modelu
  podają pojedyncze tokeny bez paddingu. Czwarta przeżyła zmiana (cache krzyżowy zwracany jako `None`, czyli K i V kontekstu liczone w każdym kroku)
  jest dozwolona przez D-085.
- **Dopisany test** `test_transformer.py::test_model_cache_padded_chunks` (dekoder i enkoder–dekoder × learnable i rotary × CPU i GPU, 8 przypadków).
  Partia 2 z lewym i środkowym paddingiem celu oraz paddingiem źródła, kawałki 2+1+3, porównanie z pełnym forwardem i długość cache. Wykrywa wszystkie
  trzy przeżyłe uszkodzenia (po 4 porażki na CPU).
- **Uwagi drobne, bez K.** (1) Enkoder–dekoder przy dekodowaniu z cache liczy enkoder od nowa w każdym kroku, choć uwaga krzyżowa bierze K i V z cache
  (`transformer.py:191-193`). Wynik jest poprawny, koszt rośnie o jeden przebieg enkodera na krok. Do rozważenia przy generowaniu T5 w F7.
  (2) Pierwszy forward tworzy losową macierz (V, d) w `Dense` tylko po to, by ją zastąpić wspólną W (`transformer.py:222`). To jednorazowy koszt
  i przesunięcie generatora, a komentarz wyjaśnia powód. (3) Kosmetyka testów opisana wyżej.

### F3.11N — bloki, Transformer i Embedding (`6fa6b57`)

- Usunięto wyłącznie markery `xfail` z F3.11. Przechodzą też testy uwagi F3.10 i F3.10N-C oraz przeuczenie tekstu na CPU.
- Wspólny parametr W trafia do projekcji po inicjalizacji `Dense` i odtworzeniu stanu. Bez zmian w `Dense` i w sygnaturach wywołań.
  Maska dekodera może być parą masek uwagi własnej i krzyżowej. Cache warstwy ma klucze `self` i `cross`.
  Przy paddingu pierwsza warstwa przechowuje też maskę kluczy prefiksu dla całego stosu.
- Dodatkowa sonda CPU float64 dla sześciu trybów pozycji, dwóch warstw dekodera i GQA (2/1).
  Fragmenty długości 2, 1 i 2 z paddingiem dały logity pełnego przebiegu (atol i rtol 1e-10).
  Klucze kontekstu zachowały tożsamość. Po wczytaniu stanu z niezerowym biasem pierwszy wynik i współdzielenie W były poprawne.
  Konstruktor `GPT2Small(vocab_size=16)` działa. K-269 w BERT i K-417 zostają w F7. Bez nowych K, Q ani Z.

### F3.11 — testy bloków i Transformer

93 nowe przypadki. Bez zmian w bibliotece, decyzjach, Q i Z. Następne F3.11N obejmuje także K-469 ukryte za K-232.
Wyniki poniżej dotyczą tylko nowych przypadków (passed / xfailed). Wszystkie xfail są ścisłe i podają pierwszą przeszkodę.

| Grupa | CPU szybkie | GPU | slow | Przyczyny |
|---|---|---|---|---|
| Bloki i FeedForward | 21 / 9 | 17 / 0 | — | K-404, K-411, K-466 |
| Maski sekwencji | 3 / 0 | 2 / 1 | — | K-413 (`None` na GPU) |
| Transformer | 3 / 14 | 0 / 7 | 0 / 1 | K-232, K-269, K-413, K-414, dalej K-404, K-411, K-412, K-453, K-469 |
| Embedding | 2 / 9 | 2 / 2 | — | K-453, K-454 |

- PyTorch CPU z tymi samymi wagami, `norm_first` w obu wariantach, mnożenie gałęzi przed dodaniem skrótu,
  gradienty wejścia, pamięci i parametrów. Model referencyjny rozdziela wkłady wyszukiwania i projekcji do gradientu W.
  `padding_idx=-1` działa dla samego wyszukiwania, a z projekcją ujawnia K-453. Maski przesuwanych okien pozostają w F3.19 (K-416).
- Na kopii poza repo po tymczasowym usunięciu znanych przeszkód test modelu z cache wykrył K-469.
  Po uwzględnieniu długości prefiksu wszystkie cztery pliki z `--runxfail`, GPU i slow dały 150 passed,
  w tym przeuczenie tekstu i `autocast`. W repo te dwa testy zatrzymuje konstruktor (K-232).
- Kontrola czułości na kopii, wykryto 11/11 pojedynczych zmian. `test_block` wykrył normalizację po złej stronie
  skrótu i pominięcie `res_scale`. `test_decoder_cache` wykrył wspólny cache i ponowne doklejanie kontekstu (12 zamiast 6).
  `test_padding_isolation` wykrył użycie maski źródła dla celu, `test_initial_logits` softmax na wyjściu,
  `test_transformer` kopię W i brak biasu, `test_padding_contributions` hook na parametrze,
  a `test_cross_positions` osobno RoPE i ALiBi w uwadze krzyżowej.

### Przegląd F3.10N-C — F3.10 i F3.10N

Sprawdzono `5099bb3`, `d2d3bfc` i `f5f74d5`. Naprawy są poprawne matematycznie i usuwają przyczyny. W N z testów usunięto wyłącznie markery `xfail`
(zostały nieaktualne komentarze o K w `test_attention.py:47`, `test_positional_bias.py:44,65` i nad `test_cache` oraz `pytest.param` bez markerów).
Opis commita poprawnie wyprowadza, że iloczyn po RoPE zależy tylko od j − i. Zmiany obejmują tylko 7 plików z zakresu, publiczne sygnatury
bez zmian. Nowe K-465–K-467, pytania Q-21 i Q-22 (rozstrzygnięte, D-085 i D-086), propozycje Z-085 (przyjęta, F3.11) i Z-086 (przyjęta, F3.14a). Dopisano 14 przypadków (D-076).

- **Referencja MHA w torch** (punkt 1). Niezależna implementacja: projekcje, GQA przez `F.scaled_dot_product_attention(enable_gqa=True)`,
  RoPE na liczbach zespolonych, nachylenia ALiBi z oryginalnego `get_slopes` Press et al., odchylenie względne `table[h, c + i − j]` (0 poza
  tabelą). Losowe konfiguracje: 4 kernele, tryby none, sinusoidal, rotary, alibi i relative, H ∈ {1, 2, 3, 4, 6, 8} z każdym dzielnikiem jako
  `n_kv_heads`, d_k ∈ {2, 4, 6}, B 1–3, T 1–7, uwaga krzyżowa z S 1–8, maski (T, S), (B, 1, 1, S) z całą próbką zasłoniętą i (B, H, T, S).
  Wynik, wagi i gradienty x, kontekstu, Wq/Wk/Wv/Wo i `rel_bias`: CPU float64 300/300 do 5·10⁻¹², GPU float32 200/200, GPU `autocast`
  (wynik float16) 200 konfiguracji w granicach float16. Największy błąd względem normy wyniósł tam 1,2·10⁻³ (dWk, GQA 8/1). Większe błędy
  względne wystąpiły tylko przy gradiencie wyroczni ≈10⁻¹⁴.
- **Cache kontra pełny forward** (punkt 2). 4 kernele × 6 trybów × `n_kv_heads` 1, 2 i 4 × długości 1, 4 i 7 × podziały (po tokenie, 3+1+3,
  2+5, 4+2+1 i inne), B = 3, z lewym paddingiem jednej próbki i bez niego. W 3600 krokach wynik, wagi i kształt cache są zgodne na CPU (10⁻⁹)
  i GPU (10⁻⁴).
- **Przeciek przyszłości** (punkt 3). Zmiana tokenów późniejszych niż t (×10) dla kernela przyczynowego oraz SDPA, Flash i Local z maską
  trójkątną, w trybach None, alibi i relative, z paddingiem i bez. W MHA także rotary oraz GQA 4/1 i 4/4. Wynik na pozycjach ≤ t jest
  identyczny bit w bit, a gradient K, V i x na pozycjach > t dokładnie zerowy. Po 680 sprawdzeń na CPU float64, CPU float16 (tensory float16),
  GPU float32 i GPU `autocast`, bez przecieków. Sonda wykrywa maskę przesuniętą o jeden (170 przecieków).
- **Wiersz w całości zasłonięty** (punkt 4). MHA z 4 kernelami, trybami none, rotary, alibi i relative oraz GQA 4/1 i 4/4: pusty wiersz jednej
  głowicy, cała próbka zasłonięta, pierwszy klucz zasłonięty przy kernelu przyczynowym. Gradienty x, projekcji i `rel_bias` są skończone,
  gradient pozostałych próbek równy liczonemu dla nich osobno, a zasłonięta próbka ma gradient zero. 289 sprawdzeń na CPU, GPU i w `autocast`.
  Wyjątek: `LinearAttention` w `autocast` (K-465). Usunięcie `where(mask.any(...))` w `_attend` niczego nie zmienia, bo backward `where`
  zatrzymuje NaN z softmaxu. To zabezpieczenie forwardu, nie warunek poprawności.
- **Uwaga krzyżowa przy dekodowaniu** (K-466). Pełny forward uwagi krzyżowej w trybach rotary, alibi i relative liczy pozycje zapytań od 0.
  Zapytanie dekodowane samo znów dostaje pozycję 0, a cache podany z `context` dokleja kontekst ponownie. F3.11 pkt 3 wymaga zgodności token
  po tokenie, a zakres F3.11N nie obejmuje MHA (Q-21, Z-085).
- **Drobne.** `MultiHeadAttention(attention=LinearAttention)` z maską z `make_pad_mask` kończy się `ValueError` (K-467). W trybie relative
  zakres tabeli ustala pierwsze wywołanie, a dalsze odległości dostają 0. Publikacje przycinają odległość (Q-22 → D-086, K-468).

**Kontrola czułości na kopii poza repo.** 39 uszkodzeń, każde osobno, `tests/nn/transformer` z GPU. Wykryto wszystkie 8 zmian z promptu T w 9 wariantach (RoPE
tylko dla Q osobno: w MHA `test_decoding_positions[rotary]`, w `apply_rope` `test_rope_complex` i `test_rope_translation`). Z 30 własnych
wykryto 23: Q od 0 i K od prefiksu w RoPE, cache po obrocie, ALiBi i relative bez przesunięcia, pominięta ścieżka z przesunięciem w MHA
(`test_cache`), powielanie głowic przez `concatenate` zamiast `repeat` (`test_grouped_projections[2]`), puste wiersze bez zerowania
(`test_sdpa[*-empty]`), węższe okno i prawa granica od T (`test_local_cross_attention`), brak ustawień i `trainable` (`test_relative_parameter`,
`test_relative_trainable`, `test_parameter_settings`), `d_kv` od liczby głowic KV, dropout w ewaluacji, skala jako tablica float64
(`test_gpu_score_dtype`), znak i nieparzyste nachylenia ALiBi, połówki zamiast par i zła podstawa częstotliwości RoPE, utrata maski użytkownika
w kernelu przyczynowym, ignorowana maska w `LinearAttention`, bias wycinany w złych osiach w `LocalAttention`. Przeszły: (1) trójkąt przyczynowy
bez przesunięcia o cache, (2) okno lokalne bez przesunięcia, (3) szerokość zapisanej tabeli `rel_bias` pominięta przy krótszym pierwszym
wywołaniu, (4) Flash bez odjęcia maksimum. Wszystkie cztery wykrywają dopisane testy. (5) Brak `where(mask.any)` jest równoważny, a (6) znak
j − i i (7) środek tabeli przesunięty o 1 to tylko inna spójna konwencja układu tabeli. Trzy dodatkowe uszkodzenia urządzenia (NumPy zamiast
`xp` w RoPE, ALiBi i relative) przechodzą testy i sondę cache na GPU, bo `ensure_tensor` przenosi dane na urządzenie. Nie są błędami.

**Dopisane testy (D-076).** `test_multihead_attention.py::test_cache_chunks` (12 przypadków: Causal, Local z oknem 1 i Flash × none, rotary,
alibi i relative, GQA 4/2, B = 3, fragmenty 2+1+3, wynik i wagi względem pełnego forwardu) wykrywa (1) i (2). `test_lazy_state_longer_table`
(stan po sekwencji długości 7 wczytany do nowej warstwy, pierwsze wywołanie długości 4) wykrywa (3). `test_attention.py::test_flash_large_scores`
(logity rzędu 10³, wyrocznia SDPA, gradienty Q, K i V) wykrywa (4).

### F3.10N — naprawy uwagi i MultiHeadAttention (`d2d3bfc`)

Wszystkie 87 przypadków F3.10 przechodzi (84 CPU, 3 GPU), w tym 64 wcześniejsze xfaile.
W testach usunięto tylko markery. Bez zmian w `WindowAttention`, blokach i publicznych sygnaturach.
K-205, K-405–K-410 i K-458–K-464 zamknięte. Bez nowych K, D, Q i Z.

- Przy dekodowaniu Q zaczyna od długości prefiksu, a całe K od zera. Dotyczy to RoPE, ALiBi,
  różnic i−j, trójkąta przyczynowego i okna lokalnego. Bez cache obie sekwencje zaczynają od zera także dla T ≠ S.
- `rel_bias` ma kształt `(H, 2 * max_len - 1)`. Zakres ustala `initialize(n_heads, max_len)`, pierwszy forward
  lub wczytany stan. Dalsze odległości otrzymują zero, co pozwala zachować obiekt parametru i stan optymalizatora.
  Aby uczyć wszystkie odległości, przy zmiennych długościach ustaw `max_len` przed treningiem.
- Dodatkowe próby CPU i GPU porównały cztery kernele z SDPA (T=6, S=3, całkowicie zasłonięta próbka,
  puste okna lokalne, gradienty Q/K/V). Po wczytaniu stanu dekodowanie przyczynowe fragmentami 1+3+3
  zgadzało się z pełnym przebiegiem dla GQA 6/2 z RoPE, ALiBi i niezerowym `rel_bias`. Cache porównano z projekcjami.
- Zgodność CPU i GPU w float32 w 13 konfiguracjach GQA 6/2 (cztery kernele × trzy tryby pozycji oraz
  uwaga liniowa z RoPE) objęła wyniki, dostępne wagi uwagi i gradienty wejścia oraz parametrów.
  GPU uruchomiono z osobnym `CUPY_CACHE_DIR` i `OMP_NUM_THREADS=1`.
- W piaskownicy GPU dało 4160 passed i 1 failed. Odczyt archiwum CIFAR-10 w profilu użytkownika zwracał
  `PermissionError`. Poza piaskownicą sam test przykładu przeszedł z dokładnością 63,95% po jednej epoce.

### F3.10 — testy uwagi i MultiHeadAttention

T na rework. Bez zmian biblioteki i PLAN.md. Razem z GPU 23 passed, 0 failed, 64 xfailed.
Każdy xfail jest ścisły i wskazuje pierwszą przeszkodę. Na kopii poza repo po tymczasowym usunięciu przyczyn
`--runxfail` dało 87 passed na CPU i GPU. GPU z osobnym CUPY_CACHE_DIR i OMP_NUM_THREADS=1.

| Grupa | passed | xfailed | K |
|---|---:|---:|---|
| Kernele, maski, dropout, Q/K/V | 13 | 20 | K-205, K-405, K-408, K-458–K-460 |
| MHA, projekcje, GQA, stan, cache (CPU) | 8 | 19 | K-406, K-407, K-409–K-410, K-461 |
| MHA GPU, float32 i autocast | 2 | 1 | K-464 |
| Pozycje, rel_bias, dekodowanie dwóch tokenów po prefiksie | 0 | 24 | K-406, K-407, K-409, K-461–K-463 |

SDPA i torch.nn.MultiheadAttention potwierdzają zwykłą uwagę własną, krzyżową, przyczynową z maską i cache.
Po samej poprawce K-205 padding 4D daje (2,1,2,3,5,4) zamiast (2,3,5,4) przez K-405.
W K-408 kod już sumuje po czasie, ale (B,H,1,d) wymaga transpozycji do (B,H,d,1).
Dla K-406 test prostokątnego biasu bez cache liczy obie pozycje od 0, przy dekodowaniu Q zaczyna od długości prefiksu.
LocalAttention: po K-406 wycinać dwie ostatnie osie biasu (wiersz 43). W K-407 osobno sprawdzić K-461 i K-463.
Dla K-410 testy porównują wszystkie sześć trybów z pełnym przebiegiem, w tym niezerowe uczone odchylenia.
Dla K-409 i K-406 dodatkowo porównują dekodowanie z obliczeniem w torch bez cache.

Kontrola czułości na kopii z tymczasowymi poprawkami, każda zmiana osobno, 8/8 wykrytych:

| Zmiana | Test, który upadł |
|---|---|
| Bez dzielenia przez √d | `test_sdpa[None-ScaledDotProductAttention]` |
| Maska dopiero po softmaxie | `test_sdpa[matrix-ScaledDotProductAttention]` |
| Zamiana czasu i głowic przez pominięcie transpozycji | `test_mha[self]` |
| RoPE tylko dla Q | `test_rope_complex[0]` |
| Cache po powieleniu głowic | `test_cache[none-2]` |
| ALiBi od i=0 | `test_alibi_slopes[8-3-3]` |
| Suma mianownika po cechach | `test_linear_attention[3-6-elu]` |
| Maska przyczynowa z k=1 | `test_causal_prefix` |

Bez nowych D, Q i Z. F3.10N już obejmuje wszystkie xfaile. Poziom całego modułu pozostaje L0 do napraw.

### Przegląd F3.9N-C — F3.9 i F3.9N

Sprawdzono `35e4f69`, `5431ac4` i `dc44474`. Naprawy są poprawne i usuwają przyczyny. W N z testów usunięto wyłącznie markery `xfail`
(zostały dwa nieaktualne komentarze o zasłoniętych K). Opisy commitów poprawnie wyjaśniają błędy, także przesunięcie masek dropout przy
rekalkulacji (dy/dx = maska dla y = maska · x). D-084 (opcjonalny `padding_idx`) wynika wprost z promptu F3.9N. Bez zmian w `amp/`.
Nowe K-453–K-457, propozycje Z-083 (przyjęta, F3.11) i Z-084 (przyjęta, F3.14a). Dopisano 2 przypadki (D-076).

- **Trening względem PyTorcha** (punkty 1–3). `Embedding(7, 5, padding_idx=2)` i uczone `PositionalEncoding(5, 8)`, 20 kroków SGD, Adam i AdamW,
  SGD z zanikiem wag 0,3 i AdamW z 0,3. Każdy krok ma padding i powtórzony indeks, a długość sekwencji zmienia się 3 → 8 → 5 → 1 i partia 2 ↔ 3.
  Wyrocznia `nn.Embedding(padding_idx=2)` i `nn.Parameter` z tymi samymi wagami. Wagi po każdym kroku zgodne do 10⁻¹⁰ (CPU, float64) i 2·10⁻⁵
  (GPU, float32) we wszystkich 20 konfiguracjach (także z wierszem paddingu ustawionym na niezerowy). Wiersz paddingu zachowuje się jak
  w PyTorchu: zerowy zostaje zerem, niezerowy maleje tylko przez zanik wag (SGD o 1,17, AdamW o 0,667, tak samo w torch). Kształty wag
  się nie zmieniają. Ponowne losowanie wag przy kolejnym wywołaniu Embedding, PositionalEncoding i ClassEncoding wykrywają istniejące testy.
- **Wiązanie wag** (K-453). Hook paddingu jest zarejestrowany na parametrze, więc zeruje też gradient wiersza paddingu z innych użyć tej
  samej wagi. `ops.matmul(emb(ids), W.T)` daje w LunarLearn gradient wiersza 0 równy zeru, a w PyTorchu [0,733; −0,202; −0,646].
  `Transformer` wiąże `linear.W` z `enc_embedding.W` (`transformer.py:82`), a F3.11 pkt 8 wymaga sumy obu udziałów jak w torch.
- **K-419** (punkt 5). Sonda zapisuje maski z wyników `Dropout` i `DropPath` i liczy w PyTorchu pochodną zwróconego wyniku. Zgodne na CPU
  i GPU po 5 ziaren: blok leniwy, zagnieżdżony `CheckpointBlock`, blok z częścią wag gotową, stan wczytany do nowego leniwego bloku (płaskiego
  i zagnieżdżonego; wagi równe źródłu). Na pakiecie z `35e4f69` na CPU wszystkie te warianty dają błąd gradientu 8–25. Tryby warstw
  po rozgrzewce przywrócone, BatchNorm zgodny z `torch.utils.checkpoint`.
- **Powtarzalność na GPU** (punkt 4). `DropPath` sam i `CheckpointBlock` (płaski i zagnieżdżony, leniwy i gotowy) z `DropPath`
  i `Dropout` dają przy tym samym ziarnie identyczne wyniki i gradienty bit w bit, na CPU i GPU.
- **K-444 i K-445** (punkt 6). `DepthwiseSeparableConv2DTranspose`: jądra 3, (2, 3) i 1, kroki 1, 2, 3 i (1, 3), padding 0, 1, „same” i (1, 0),
  dwa rozmiary wejścia. We wszystkich 96 konfiguracjach na CPU i GPU `output_shape` po samym `initialize` równa się kształtowi pierwszego
  forwardu i rozmiarowi `F.conv_transpose2d` (dla paddingu liczbowego). Drugi rozmiar wejścia nie zmienia wag. Komunikaty `MaxPool2D`
  i `AveragePool2D` podają wartość użytkownika (`True`, `(2, 2)`, `2.0`, `'valid'`), `np.int64` jest przyjmowane i zamieniane na `int`.
  Oba pliki testów przechodzą z GPU.
- **K-449** (punkt 7). Hook `out * 0.5` na wejściu LayerNorm, GroupNorm, InstanceNorm, RMSNorm i BatchNorm2D (trening i ewaluacja), GPU:
  w `autocast`, w `checkpoint(layer, x)` i w `CheckpointBlock` liczba wywołań w forwardzie jest jak bez `autocast` (3, 1, 3, 2, 3 i 1),
  rekalkulacja wywołuje je ponownie, a wynik i gradient wejścia są zgodne z przebiegiem bez `autocast` i bez `checkpoint` (dx do 4·10⁻⁴
  względnie, float16). Testy F3.8a i F3.8a-C są niezmienione i przechodzą z GPU.
- **Rozgrzewka przy każdym kroku** (K-455). Warunek w `CheckpointBlock` traktuje jak leniwą warstwę każdy `BaseLayer` z `trainable=True` bez
  parametrów i `output_shape`. `ModuleList` i zagnieżdżony `CheckpointBlock` bez wag spełniają go zawsze, więc blok robi dodatkowy forward
  w `no_grad()` w każdym kroku (sonda z licznikiem wywołań: 2 zamiast 1). Poprawność bez zmian.
- **Drobne.** `Embedding(6, 4, padding_idx=True)` zeruje całą tabelę i gradient wszystkich wierszy na obu urządzeniach, a `padding_idx=6` pada
  dopiero przy pierwszym forwardzie surowym `IndexError` (K-454). `Reshape(-1, 3, 4).initialize((12,))` ustawia `output_shape == (12,)`,
  choć wynik ma próbki (3, 4); `test_reshape` nie sprawdza tej wartości (K-456). `PatchMerging` sprawdza długość przez `assert` (K-457).
  `DropPath` nie ma docstringu, a komunikat „keep_prob must be in (0, 1].” nie podaje wartości (§6.2, poza zakresem N).

**Kontrola czułości na kopii poza repo.** 29 uszkodzeń, każde osobno, odpowiednie pliki testów z GPU. Wszystkie 15 z promptu T wykryto: brak
zerowania gradientu paddingu (`test_lookup`, `test_padding_grid_gradient`), zamiana sin i cos oraz wykładnik bez czynnika 2 (`test_positions`),
zamiana H i W łatek oraz siatka zapamiętana z pierwszego obrazu (`test_patches`), maska na element i brak dzielenia (`test_drop_path`), brak
rozgrzewki przed `checkpoint` (`test_lazy_checkpoint`), kształt bez kroku (`test_separable_initialize_shape`), krotka w komunikacie
(`test_pool_message`), pominięte przeniesienie hooków osobno w każdej z pięciu normalizacji (`test_autocast_input_hook`,
`test_batchnorm_autocast_input_hook`). Z 14 własnych 12 wykryto: `all` zamiast `any` w warunku rozgrzewki, brak przywrócenia trybów,
rozgrzewka w trybie treningu (`test_checkpoint_statistics`), dopuszczone ujemne indeksy, ponowna inicjalizacja przy każdym wywołaniu
w Embedding, PositionalEncoding i ClassEncoding, `>=` w limicie `max_len`, brak ustawień w Embedding, brak ustawień depthwise
(`test_transpose_parameter_settings`), padding pominięty w etapie depthwise, brak górnej granicy paddingu poolingu. Przeszły: szukanie leniwych
warstw tylko na najwyższym poziomie bloku oraz zły `output_shape` w `Reshape` (sama wartość jest błędna, K-456, więc bez testu).

**Dopisane testy (D-076).** `test_utility_layers.py::test_nested_lazy_checkpoint` (CPU i GPU): blok `[Dense gotowy, Dropout,
Sequential(Dense leniwy, Dropout)]`, gradient pierwszego kroku równy pochodnej zwróconego wyniku przy odczytanych maskach. Wykrywa szukanie
leniwych warstw tylko na najwyższym poziomie, a także brak rozgrzewki i `all` zamiast `any`.

### F3.9N — naprawy embeddingów i warstw pomocniczych (`5431ac4`)

Wszystkie 69 przypadków z markerami F3.9 przechodzi (51 CPU i 18 GPU). W testach zdjęto tylko markery.
W `core/tensor/utils.py` zmieniono wyłącznie docstring `checkpoint`. Pozostało tam wcześniejsze F841 (`outN`).
Warstwy i testy zmienione w F3.9N są czyste w Ruff. Bez zmian w `amp/` (D-083).

- `CheckpointBlock` tworzy leniwe wagi w `no_grad()` przed zapisem stanu generatora i przywraca tryb każdej
  podwarstwy. W treningu BatchNorm aktualizuje statystyki przy forwardzie i ponownie przy rekalkulacji.
  Wagi ukryte w domknięciu trzeba utworzyć samodzielnie przed `checkpoint`.
- K-444 wymaga też zastosowania ustawień depthwise sprzed pierwszego forwardu, bo `initialize` tworzy już jego
  wagi. Potwierdza to wcześniejszy `test_transpose_parameter_settings`.
- Dodatkowe próby CPU potwierdziły zachowanie mieszanych trybów i statystyk BatchNorm w ewaluacji oraz
  odrzucanie niepełnych łatek przy drugim wywołaniu obu wariantów. Bez nowych K, Q i Z.

### F3.9 — testy embeddingów i warstw pomocniczych

108 nowych przypadków na CPU i GPU, 39 passed, 69 xfailed (strict). Bez zmian w bibliotece i istniejących testach.
W F3.9N uwzględnić także K-450–K-452 z nowych markerów. Bez nowych decyzji, pytań i propozycji Z.
W piaskownicy `pytest -m gpu` dało 4138 passed, 1 failed, 18 xfailed. Odczyt archiwum CIFAR-10 w profilu użytkownika
zwracał `PermissionError`. Poza piaskownicą sam test przykładu przeszedł z dokładnością 65,67% po jednej epoce.

| Grupa | passed | xfailed | Pierwsze przyczyny |
|---|---:|---:|---|
| Embedding, zakres, padding i dropout | 0 | 18 | K-294, K-098, K-450 |
| Pozycje | 8 | 3 | K-367 |
| Tokeny klasy i stan | 0 | 6 | K-295 |
| Ustawienia trzech embeddingów | 0 | 3 | K-294, K-366, K-295 |
| Łatki, Swin i ustawienia podwarstw | 11 | 8 | K-355, K-451, K-452 |
| Reshape i LeakyReLU | 4 | 8 | K-368 |
| Concat, LambdaLayer i DropPath | 9 | 0 | — |
| CheckpointBlock | 7 | 1 | K-419 na CPU |
| Transpose i pooling | 0 | 16 | K-444, K-445 |
| Hooki w autocast | 0 | 6 | K-449 |

- Po usunięciu K-294 na kopii wychodzą K-098, K-366 i K-450. Siatka indeksów pozwala też sprawdzić K-098 i ujemny indeks bez poprawek.
  Po poprawieniu wyłącznie `expand` w ClassEncoding widać utratę obu tokenów po wczytaniu stanu (K-304) i K-366.
- `ConvPatchEmbedding` z domyślnym `auto` przechodzi na obu urządzeniach (K-060). Wynik i gradienty łatek sprawdzono przez
  `F.conv2d`, a kolejność w Swin przez `unfold`, również po dopełnieniu nieparzystych wymiarów.
- K-419 potwierdzony dla pierwszego kroku na CPU. Maski odczytano z niezerowych aktywacji i wyników obu Dropout przed backward.
  PyTorch liczy pochodne dwóch map afinicznych z tymi maskami i tymi samymi wagami. GPU przechodzi. BatchNorm aktualizuje statystyki dwukrotnie.
- Na kopii poza repo po tymczasowym usunięciu przyczyn przeszło **108/108** z `--runxfail`, w tym sześć przypadków K-449.

**Kontrola czułości na kopii poza repo** wykryła 15/15 zmian, każdą osobno.

| Uszkodzenie | Test |
|---|---|
| Brak zerowania gradientu paddingu | `test_lookup` |
| Zamiana sin i cos oraz osobno brak czynnika 2 w wykładniku | `test_positions` |
| Zamiana osi H i W oraz osobno siatka zapamiętana z pierwszego obrazu | `test_patches` |
| Maska na element oraz osobno brak dzielenia przez keep_prob | `test_drop_path` |
| Tworzenie wag dopiero w checkpoint | `test_lazy_checkpoint[cpu]` |
| Kształt po initialize bez uwzględnienia kroku | `test_separable_initialize_shape` |
| Wartość w krotce w komunikacie MaxPool2D | `test_pool_message` |
| Pominięcie przeniesienia hooków kolejno w LayerNorm, GroupNorm, InstanceNorm, RMSNorm i BatchNorm | `test_autocast_input_hook`, `test_batchnorm_autocast_input_hook` |

### Przegląd F3.8a-C — F3.8a

Sprawdzono `e01c0fa` i `a5f624b`. Poprawki K-446 i K-448 są poprawne i usuwają przyczynę. W `autocast` warstwa rzutuje wejście na `backend.DTYPE`
i liczy statystyki oraz przekształcenie afiniczne w zagnieżdżonym `autocast(enabled=False)`, bez zmian w `amp/`. W N z testów usunięto wyłącznie markery `xfail`.
Wyrocznią jest `torch.nn` w float32 na tych samych danych zaokrąglonych do float16. Opis `a5f624b` poprawnie szacuje |dL/dv| ≈ √(512·10⁻⁵) / (2·(2·10⁻⁵)^1,5) ≈ 4·10⁵ > 65504.
Nowe K-449 (drobne), propozycja Z-082 (przyjęta, F3.9). Dopisano 10 przypadków (D-076).

- **Przemiatanie na GPU** (punkt 1). s ∈ {10⁻⁴, 3·10⁻⁴, 10⁻³, 3·10⁻³, 10⁻², 0,1, 1, 10, 100, 300, 1000} i n ∈ {8, 16, 64, 128, 512, 1024} wartości na statystykę.
  Siedem wariantów: LayerNorm, RMSNorm, GroupNorm, InstanceNorm 1D, BatchNorm1D i BatchNorm2D w treningu, BatchNorm1D w ewaluacji. Losowe W i b,
  wejście i gradient wyjścia zaokrąglone do float16. We wszystkich 462 konfiguracjach wynik, dx, dW, db i statystyki bieżące są skończone i zgodne
  z PyTorchem w float32: wynik do 2·10⁻⁵, dW i db do 10⁻⁴, dx (float16) do 2·10⁻³ maksimum modułu. Wynik ma typ float32, dx float16, W float32.
  Ten sam skrypt na `e01c0fa` daje 462 porażki (wynik float16, NaN w dx).
- **Trening z `autocast` i skalowaniem straty** (punkt 2). Dense(64) → LayerNorm → Dense(3) oraz Conv2D(6, 3) → BatchNorm2D → ReLU → Flatten → Dense(3),
  CrossEntropy i SGD, 15 kroków na GPU, wejście w skali s ∈ {10⁻³, 1, 300}. Żaden krok nie jest pomijany, skala rośnie z 1024 do 8192, a `scale_loss`
  po wyjściu z `autocast` zwraca S·loss. Strata maleje jak w float32 bez `autocast` (przy s = 10⁻³ i lr = 0,05 oba przebiegi oscylują tak samo).
  Na `e01c0fa` przy s = 10⁻³ pominięto 4 kroki (Dense) i 6 (Conv), przy s = 300 po jednym. LayerNorm w `checkpoint` pod `autocast` daje te same gradienty
  co bez `checkpoint`. Odtworzenie zwiększa `depth`, więc zagnieżdżone wyłączenie nie kończy skalowania.
- **Poza `autocast`** (punkt 3). Oba pliki testów z GPU i slow przechodzą (185 passed przed dopisaniem). Testy z F3.5, F3.8 i F3.8N-C są niezmienione
  (T dodało tylko `return` w `_check`). Pakiet z `e01c0fa` i obecny na 9 konfiguracjach: LayerNorm z `axis` równym -1, krotką i `None`, GroupNorm, InstanceNorm,
  RMSNorm, BatchNorm1D dla macierzy i sekwencji, BatchNorm2D. Trening i ewaluacja, CPU w float64 i float32, GPU w float32 z `set_mixed_precision` i bez.
  Wszystkie 1392 tablice (wynik, gradienty, W, b, statystyki) są identyczne bit w bit, typy też.
- **Hooki aktywacji** (K-449). Hook na wejściu LayerNorm bez `autocast` wywołuje się 3 razy (`mean`, `var`, `subtract`), w `autocast` przed naprawą też 3, po naprawie 0.
  `Z.astype` nie przenosi `_activation_hooks`, a `amp._cast_arg_to` je kopiuje. Hooki wag działają w obu trybach.
- **Drobne, bez K.** Komunikat K-448 podaje wewnętrzny kształt parametru i nie mówi, jak naprawić błąd (§6.2). Przy zmianie rangi GroupNorm i InstanceNorm
  zgłaszają „expected parameter shape (1, 4, 1, 1), got (1, 4, 1)”, choć liczba kanałów się zgadza. Lepiej „expected 4 channels, got 6” i osobny komunikat
  o randze, jak w BatchNorm. `test_autocast_range` w `test_normalization.py` porównuje wynik z tolerancją 5·10⁻³ z `_check`, choć wynik jest już w float32.
  Dokładność przekształcenia afinicznego sprawdza nowy `test_autocast_affine`.

**Kontrola czułości na kopii poza repo.** 25 uszkodzeń, każde osobno, oba pliki testów z GPU. Wszystkie z promptu T wykryto: epsilon w float16 (LayerNorm, 15 testów),
kwadrat w float16 (RMSNorm, 11), wynik rzutowany do float16 (GroupNorm, 2), statystyki BatchNorm w float16 (53), pominięcie rozmiaru 1 osobno w LayerNorm, RMSNorm,
GroupNorm i InstanceNorm (po 1). Z 17 własnych 9 wykryły dotychczasowe testy: brak zagnieżdżonego wyłączenia (LayerNorm 2, BatchNorm 3), brak rzutowania wejścia
(InstanceNorm 2), ewaluacja BatchNorm w float16 (1), `running_var` aktualizowane w float16 (25), średnia w float16 (14), wejście odcięte od grafu (3),
W i b w float16 także poza `autocast` (LayerNorm 12, BatchNorm 27). Osiem przeszło: W i b w float16 tylko w `autocast` (LayerNorm, GroupNorm, BatchNorm).
Testy mają W = 1 i b = 0, które float16 zapisuje dokładnie, albo tolerancję 5·10⁻³. Wyciek `amp.STATE.enabled = False` z warstwy (LayerNorm, GroupNorm, RMSNorm)
też przeszedł: zewnętrzny `autocast` przywraca stan dopiero na końcu bloku, więc następne warstwy liczyłyby w float32. Przeszła też kontrola tylko ostatniej osi
(LayerNorm z `axis=(2, 3)`, RMSNorm z `(4, 5)`): rozmiar 1 na wcześniejszej uczonej osi cicho się rozgłasza.

**Dopisane testy (D-076).** `test_normalization.py::test_autocast_affine` (4, GPU): losowe W i b, wynik oraz dW i db z tolerancją float32, `amp.STATE.enabled`
po warstwie i `scale_loss` po bloku. `test_batchnorm.py::test_autocast_affine` (2, GPU, trening i ewaluacja): BatchNorm2D z W i b z `_pair`.
`test_normalization.py::test_changed_leading_size` (4): zmiana rozmiaru wcześniejszej uczonej osi na 1 lub 6. Każde z ośmiu uszkodzeń wykrywa 1–2 z tych testów.

### F3.8a — naprawa normalizacji

Testy `e01c0fa`, naprawa w kolejnym commicie F3.8a. Wszystkie 19 nowych przypadków przechodzi.
D-083 wdrożona lokalnie w pięciu warstwach. Rzutowanie wejścia zachowuje ścieżkę gradientu, a zagnieżdżone
`autocast(enabled=False)` obejmuje także `to_compute()` i ewaluację BatchNorm. Po powrocie działa skalowanie straty.
Sonda GPU z wejściem float32, W = 1,00027 i b = 0,11115 (gdy występuje) dała identyczne wyniki z autocast i bez niego oraz poprawną skalę straty dla każdej warstwy.
Pełny GPU z osobnym `--basetemp` po 9 błędach dostępu do plików tymczasowych w pierwszym przebiegu.
Poza `autocast` obliczenia bez zmian. Kształty parametrów są sprawdzane przed rozgłaszaniem. Bez zmian API i poziomów.
K-447 (`load_state_dict`) pozostaje w F4. Bez nowych K, Q i Z.

### F3.8a — testy normalizacji

Oba pliki razem z GPU przed naprawą — 166 passed, 19 xfailed (strict). K-446 obejmuje 10 przypadków
`test_autocast_range` i `test_autocast_eval` (BatchNorm1D ze sprawdzeniem skalowania straty).
Po 512 wartości na statystykę, wejście i gradient wyjścia zaokrąglone do float16, wyrocznia torch.nn w float32.
Przy s = 10⁻³ gradienty są nieskończone lub NaN, przy s = 300 (RMSNorm 100) wyniki zerowe.
K-448 obejmuje 8 przypadków `test_changed_size` (4 → 1 lub 6). Zmiany N, T i rozmiarów przestrzennych nadal sprawdza `test_forward_backward`.

Kontrola czułości na kopii poza repo z tymczasową poprawką — 19/19 przeszło przed uszkodzeniami.
`test_autocast_range` wykrył osobno dodawanie epsilonu w float16 (LayerNorm), kwadrat w float16 (RMSNorm),
wynik w float16 (GroupNorm) i bufor running_var w float16 (BatchNorm1D).
`test_changed_size[instance-1]` wykrył pominięcie kontroli dla jednego kanału.

### Przegląd F3.8N-C — F3.8 i F3.8N

Sprawdzono `368f890`, `558fdab` i `553708c`. Poprawki K-293, K-363–K-365, K-438–K-441 i część K-366 są poprawne matematycznie i usuwają przyczyny.
W N z testów usunięto wyłącznie markery `xfail` (z uproszczeniem wpisów `pytest.param`). Wyrocznią są moduły `torch.nn` z jawnym epsilonem.
Opis `558fdab` wyjaśnia, że średnia i wariancja po T pokazują pozycji t przyszłe tokeny mimo maski przyczynowej. D-073 ma sha wdrożenia.
Nowe K-446 (poważne, `autocast`), K-447 i K-448 (drobne), propozycje Z-080 i Z-081. Dopisano 2 przypadki (D-076).

- **PyTorch, 600 losowych konfiguracji** (3 ziarna po 200, po 150 na klasę). LayerNorm z rangą 2–5, `axis` równym -1, krotką dodatnią i ujemną,
  `None` albo jedną osią środkową. GroupNorm i InstanceNorm 1D–3D z C = 1 i rozmiarami 1. RMSNorm z `normalize_shape` jako liczbą lub krotką.
  Każda konfiguracja ma trzy wywołania: pierwsze, drugie z innym N i T (albo rozmiarem przestrzennym) przy losowych W i b, trzecie ze stałym wejściem.
  Na CPU w float64 wynik i gradienty x, W, b są zgodne z tolerancją 10⁻¹⁰. Na GPU w float32 15 z 1800 wywołań różni się tylko w `dW`
  dla stałego wejścia i ε = 10⁻⁵, o 2·10⁻⁴–9·10⁻⁴. Średnia liczona jako suma/n różni się od stałej o 1 ulp, a 1/√ε wzmacnia to do ~10⁻⁵ w wyniku.
  PyTorch (Welford) daje dokładne 0. Na CPU w float32 jest tak samo, więc to szum zaokrągleń, bez K. Gdy na grupę przypada jedna wartość,
  PyTorch zgłasza błąd, a nasza warstwa zwraca `b`.
- **Małe i duże wartości w float16 (`autocast`).** Dla wejść N(0, s²) i gradientu wyjścia N(0, 1) gradient wejścia ma NaN, gdy σ² ≈ ε.
  LayerNorm z d = 8 przy s = 10⁻³ i 3·10⁻³, z d = 512 dla każdego s od 3·10⁻⁴ do 10⁻². To samo dotyczy GroupNorm, InstanceNorm, RMSNorm i BatchNorm1D
  w treningu. Wprzód s ≳ 300 daje same zera w LayerNorm, RMSNorm i BatchNorm1D, a RMSNorm psuje się już przy s = 100. Przyczyna: K-446.
  Testy F3.8 w `autocast` używają s = 1, więc tego nie widzą. Testu nie dopisano, bo pada na obecnym kodzie.
- **Pozycja t** (punkt 2). `test_default_position_independence` zmienia pozycje 0 i 2 i sprawdza dokładną równość w pozycji 1. Wystarcza.
- **Stan zapisany przed F3.8N** (stary pakiet z `git archive 558fdab^`). Waga LayerNorm (1, 3, 4) wczytana do `LayerNorm()` przed i po inicjalizacji daje
  `ValueError: could not broadcast input array from shape (3,4) into shape (4,)`. To błąd NumPy bez nazwy parametru. Dla T = 1 stan wczytuje się
  i daje ten sam wynik. W drugą stronę stan (d,) cicho rozgłasza się do wagi (T, d) z `axis=None` (K-447). BatchNorm2D z `momentum` i `epsilon` jako tablicami
  w stanie wczytuje się przed i po inicjalizacji. Oba zostają `float` z konstruktora, a ponowny zapis ich nie zawiera.
- **Odbiorcy `LayerNorm()`** (punkt 4). Wszystkie normalizują tokeny (B, L, C), więc `axis=-1` pasuje jak `nn.LayerNorm(dim)`. Oprócz sondy F3.8N
  sprawdzono `DINOHead` (waga (8,)). `Transformer` z `out_head`, BERT i `SwinTransformer` padają wcześniej z powodów spoza zakresu
  (K-232, `Embedding.initialize` w F3.9, inny podpis konstruktora). ConvNeXt wybiera jawnie `axis=(1,)`.
- **BatchNorm** (punkt 5). `Conv2D → BatchNorm2D → ReLU → Flatten → Dense → BatchNorm1D → ReLU → Dense` zbudowany na CPU w float64, potem `set_dtype("float32")`
  i `use_gpu()`. Przez 40 kroków SGD strata spada z 1,25 do 0,07. Wynik w ewaluacji oraz `running_var` są w float32 na GPU. Ten sam model po samym
  `set_dtype("float32")` na CPU: z 1,20 do 0,10. Testy BatchNorm z F3.5 i F3.5N-C przechodzą bez zmian, razem z GPU i slow (164 passed w obu plikach).
- **Drobne, bez K.** Nieaktualne komentarze `test_normalization.py:177` („K-363 masks K-293”) i `:223` („RMSNorm ignores epsilon”). Parametryzacja
  `:224–227` i `:235` jest po zdjęciu markerów równa `_SMALL`. Docstring `LayerNorm.initialize` mówi „for the full input shape”, a parametry mają
  kształt wybranych osi. `LayerNorm.initialize` przyjmuje kształt z osią partii, inne warstwy bez niej (opisane w docstringu). `output_shape` też ma N.
  Ponowne wywołanie z inną liczbą kanałów lub cech daje błąd rozgłaszania bez wyjaśnienia, a rozmiar 1 przechodzi bez błędu (K-448).

**Kontrola czułości na kopii poza repo.** 25 uszkodzeń, każde osobno, oba pliki testów z GPU. Wszystkie 9 z promptu T wykryto (od 2 do 13 testów):
wariancja nieobciążona, epsilon poza pierwiastkiem (InstanceNorm, RMSNorm), średnia także po partii, kanały z `input_shape[1]` (GroupNorm, InstanceNorm),
nowa waga w każdym forwardzie, wszystkie osie poza partią domyślnie, statystyki przy n = 0, brak kontroli rangi, `frozen` zatrzymujący statystyki.
Z 16 własnych 14 wykryły dotychczasowe testy: RMSNorm po wszystkich osiach, waga RMSNorm z `input_shape`, grupy przeplatane, brak kontroli podzielności,
brak `_apply_param_settings` (LayerNorm, RMSNorm), epsilon LayerNorm i momentum BatchNorm jako tablice backendu, InstanceNorm także po kanałach,
parametry LayerNorm bez osi jednostkowych, BatchNorm1D przyjmujący 4D, komunikat bez wartości, parametry `axis=None` bez osi T. Przeszły dwa, dopisano test:

| Uszkodzenie | Dopisany test |
|---|---|
| Jawne `axis=None` normalizuje tylko ostatnią oś | `test_explicit_axes[none]` |
| Ujemne osie w krotce nieprzeliczone (`axis=(-2, -1)` daje parametry (2, 4, 1, 1, 1, 1)) | `test_explicit_axes[negative-tuple]` |
| Import biblioteki | W F1.9 wszystkie 59 pakietów i podpakietów z listy `test_imports` przechodzi próbę z zablokowanymi zależnościami opcjonalnymi, niezatwierdzonymi i testowymi. |

### F3.8N — naprawa normalizacji (`558fdab`)

- W piaskownicy GPU dało 4112 passed i 1 failed (282 s). Odczyt archiwum CIFAR-10 zwracał `PermissionError`.
  Poza piaskownicą `pytest -m gpu tests/examples/test_cnn_cifar10.py` przeszedł (391 s, 65,08% po jednej epoce).
- Zdjęto oznaczenia xfail z 68 przypadków CPU i 9 GPU. W obu plikach normalizacji 163 passed bez slow,
  dodatkowo 1 passed w teście slow przeuczenia BatchNorm. Ruff nie zgłasza problemów w zmienionych plikach.
- D-073 i D-081 wdrożone. Dla `(N, T, d)` domyślne `LayerNorm()` ma `W` i `b` o kształcie `(d,)`.
  Jawne `axis=None` zachowuje normalizację po wszystkich osiach poza partią.
- Sonda CPU bez zmian w odbiorcach. `PatchEmbedding` i `ConvPatchEmbedding` dla obrazów 8×8 i łatek 2×2
  dały (2, 16, 8) z wagą (8,). `PatchMerging` normalizuje 4C z wagą (32,) przed redukcją do 2C.
  Normalizacje w `EncoderBlock` i `DecoderBlock` jawnie wybierają -1 i przyjęły T=3 oraz T=7.
  Obie głowice ViT przyjęły (2, 8) i zwróciły (2, 3). Sprawdzono same głowice i normalizacje bloków.
- Sonda CPU z n=0 dla BatchNorm1D–3D, także z pustą osią przestrzenną, potwierdziła pusty
  gradient wejścia, zerowe gradienty W i b oraz niezmienione statystyki. K-366 pozostaje w F3.9.
  Bez nowych K, Q i Z.

### F3.8 — testy normalizacji

Dodano 100 przypadków. CPU — 14 passed, 68 xfailed. GPU — 9 passed, 9 xfailed.
Oba pliki razem z wcześniejszymi testami bez slow — 86 passed, 77 xfailed, w tym GPU 19 passed, 9 xfailed.
Na kopii poza repo po tymczasowym usunięciu przyczyn z tabeli `--runxfail -m "not slow"` dało 163 passed.
`tests/nn/layers/__init__.py` rozróżnia przy zbieraniu testów dwa moduły `test_normalization.py` (drugi w `tests/ml/preprocessing`).

| Grupa nowych testów | passed | xfailed | Przyczyna pierwszej porażki |
|---|---:|---:|---|
| Forward, gradienty, drugie wywołanie, odtworzenie stanu, osie LayerNorm | 5 | 20 | K-365 (4), K-363 (6), K-293 (6), K-364 (4) |
| GroupNorm(C) i podzielność kanałów | 0 | 4 | K-363 zasłania K-293 przy porównaniu warstw |
| RMSNorm, trwałość wagi i epsilon | 0 | 3 | K-364 |
| Ustawienia parametrów | 0 | 4 | K-366 |
| Zmiana dtype i GPU z autocast w czterech klasach | 9 | 7 | K-438 (3), K-364 (4) |
| BatchNorm, zmiana dtype i urządzenia | 0 | 9 | K-438 |
| BatchNorm, pusta partia i walidacja | 0 | 30 | K-439 (2), K-440 (28) |
| BatchNorm, zamrożenie i eval | 9 | 0 | D-081 potwierdzone, K-441 dotyczy dokumentacji |

W F3.8N zachować dokładnie `(d,)` dla domyślnej wagi i biasu LayerNorm (D-073). W RMSNorm K-364 zasłania K-438.
W autocast wyrocznia CPU liczy w float32 na wejściu i gradiencie wyjścia zaokrąglonych do float16.
Tolerancje pozostały bez zmian. Bez nowych K, Q, decyzji ani propozycji Z.

Kontrola czułości na kopii po tymczasowych poprawkach, każda zmiana osobno, z wyłączonymi oznaczeniami xfail.

| Zmiana | Test, który ją wykrył |
|---|---|
| Wariancja razy 4/3 dla d=4, epsilon poza pierwiastkiem, średnia po partii (trzy próby) | `test_forward_backward[last]` |
| Kanały z `input_shape[1]` w GroupNorm i InstanceNorm (dwie próby) | `test_forward_backward[group-2d]`, `test_forward_backward[instance-2d]` |
| Nowa waga w każdym forwardzie RMSNorm | `test_rms_keeps_weight` |
| LayerNorm po wszystkich osiach poza partią | `test_default_position_independence` |
| BatchNorm aktualizuje statystyki przy n=0 | `test_empty_batch` (2) |
| Brak kontroli liczby wymiarów | `test_wrong_rank` (7) |
| Zamrożenie blokuje aktualizację statystyk w treningu | `test_frozen_running_statistics` (9) |

### Przegląd F3.7N-C — F3.7 i F3.7N

Sprawdzono `9346a87`, `68a9255` i `d3debb7`. Bez poważnych uwag do napraw, zakresu, API i opisów commitów. W N z testów usunięto wyłącznie markery `xfail`
i nieużywane już stałe z markerami. Zostały nieaktualne komentarze o zasłanianiu (`test_conv_transpose.py:105`, `:128`, `:141`, `:165`, `:215`, `:267`,
`:299`) i trzy puste linie po `_check`. Wyrocznią jest `F.conv_transpose1d/2d/3d`, a dla „same” wycinek wyniku z `output_padding`. Sprzężenie sprawdza
ConvND bez PyTorcha. Opis `68a9255` poprawnie wyprowadza n·s z odjęcia s − 1 od prawego obcięcia. Transpose i warstwa separowalna zostają na L4.
Nowe drobne K-444 i K-445, propozycja Z-079 (przyjęta, F3.9). Dopisano 24 przypadki (D-076).

- **PyTorch, 600 losowych konfiguracji** (3 ziarna po 200) na CPU w float64 i na GPU w float32. Wymiar 1–3, jądro 1–4, krok 1–3, dylatacja 1–2,
  grupy 1–3, partia 1–2, padding liczbowy albo „same” (178, w tym 75 z efektywnym jądrem mniejszym niż krok i 69 z nieparzystym d·(k − 1)).
  Wynik oraz gradienty wejścia, wag i biasu zgodne: na CPU z tolerancją 10⁻¹⁰, na GPU 10⁻⁴. Dla „same” wyrocznią jest pełny wynik PyTorcha
  dopełniony zerami przed biasem i wycięty od d·(k − 1) // 2 na długości n·s. Wszystkie 600 konfiguracji spełnia też ⟨conv(x), y⟩ = ⟨x, convᵀ(y)⟩ z ConvND.
- **D-079.** Docstring `ConvTransposeND` podaje wzór na rozmiar i oba obcięcia „same” (prawe może być ujemne), podklasy do niego odsyłają.
- **Wariancja przy `w_init="auto"`** (Conv2DTranspose 64 → 64, jądro 3, wejście N(0, 1)). Przy kroku 1 Var(z) ≈ 1,0 dla `linear` (Xavier)
  i ≈ 2,0 dla `relu` (He, E[y²] ≈ 1,0), także przy `groups=4`. Przy kroku 2 każda pozycja wyjścia zbiera k²/s² składników, więc wariancja spada
  4 razy (0,25 i 0,50). Domyślna inicjalizacja PyTorcha zachowuje się tak samo (0,31 → 0,08). To wynik konwencji fan_in = C_in/G·∏k
  opisanej w docstringu. Sam docstring nie mówi o czynniku 1/∏s. Bez K.
- **Walidacja.** Sonda sześciu konwolucji z 22 błędnymi wartościami skalarnymi i 5 krotkami (`kernel_size`, `strides`, `dilation`, `padding`, `filters`,
  `groups`, w tym `bool`) dała `ValueError` z nazwą i wartością. `np.int64` we wszystkich argumentach daje skalary `int` i poprawny forward.
  Cztery operacje kolumnowe odrzucają `groups=True` i przyjmują `np.int32`/`np.int64`. Warstwa separowalna sprawdza argumenty dopiero
  przy pierwszym forwardzie (K-444). Komunikaty poolingu pokazują wartość opakowaną w krotkę (K-445).
- **Warstwa separowalna, 72 wywołania.** `bias` tak i nie, `norm_layer` None, ReLU i BatchNorm2D, padding 0, 1 i „same”, cztery kolejne rozmiary
  wejścia. Po każdym forwardzie `output_shape` jest krotką równą kształtowi wyniku bez partii. Po samym `initialize()` zostaje (filters, None, None),
  choć `Conv2DTranspose` w tej samej sytuacji podaje pełny kształt (K-444).
- `pytest` w zakresie (`test_conv_transpose.py`, `test_conv.py`, `test_pooling.py`, `test_ops_c.py`): 1204 passed. Z GPU i slow: 49 passed.

**Kontrola czułości na kopii poza repo.** 38 uszkodzeń, każde osobno, cztery pliki testów z GPU. Wszystkie 14 z promptu T wykryto
(od 1 do 14 testów): rozmiar bez dylatacji, bias jako dylatacja w 2D i 3D, zamienione osie in/out, padding odjęty raz, odwrócone grupy,
wycinek „same” przesunięty o 1, krok 0 i ułamkowe jądro, `bool` w `filters` obu rodzin i w `_normalize_groups`, `bool` jako okno i padding poolingu,
odrzucone `np.int64` w poolingu. Z 24 własnych 19 wykryły dotychczasowe testy: fan liczony dla wszystkich grup, prawe obcięcie „same” bez s − 1
i obcięte do zera, `output_shape` warstwy separowalnej tylko po pierwszym wywołaniu i z wymiarem partii, rozmiar zapamiętany z pierwszego wejścia,
brak kontroli dylatacji i ujemnego paddingu, padding zawsze jako krotka, etap depthwise z `groups=1`, brak górnej granicy paddingu poolingu,
okno 0, pominięty bias, `auto` zawsze jako Xavier, zamienione lewe i prawe pole w `_window_padding`, pominięte ustawienia parametrów,
bias pointwise mimo `bias=False`, pominięty `norm2`. Przeszło pięć, dopisano testy:

| Uszkodzenie | Dopisany test |
|---|---|
| Brak kontroli liczby kanałów przy ponownym wywołaniu (5 kanałów przy 2 grupach gubi ostatni) | `test_transpose_rejects_changed_channel_count` (3 klasy) |
| Brak kontroli liczby osi wejścia | `test_transpose_rejects_wrong_rank` (3 klasy) |
| Pusty wynik (rozmiar 0) przyjęty bez błędu | `test_transpose_rejects_empty_output` (rozmiar 0 i −1, PyTorch też zgłasza błąd) |
| `Conv3DTranspose` obcina ułamkowe jądro przed klasą bazową | `test_transpose_invalid_options_1d_3d` (16 przypadków, skalar w 1D, ostatnia oś krotki w 3D) |
| `Conv1DTranspose` podnosi skalarną dylatację do 1 | ten sam test |

### F3.7N — naprawa konwolucji transponowanych i walidacji (`68a9255`)

- W pełnym przebiegu GPU piaskownica zablokowała odczyt archiwum CIFAR-10 w profilu użytkownika.
  Poza piaskownicą `pytest -m gpu tests/examples/test_cnn_cifar10.py` dało 64,63% po jednej epoce przy progu 35%.
  Łącznie przeszło 4095 przypadków GPU. Użyto osobnego `CUPY_CACHE_DIR` i `OMP_NUM_THREADS=1`.
- Wszystkie przypadki F3.7 przechodzą bez markerów xfail (109 CPU i 14 GPU wcześniej oznaczonych).
  Sprawdzono wartości i gradienty względem PyTorcha, sprzężenie z ConvND, skalę wag grup,
  odtworzenie stanu przed pierwszym wywołaniem, ustawienia parametrów i zmianę rozmiaru bez ponownego losowania.
- Dodatkowa sonda CPU dla `same` z jądrem (1, 4), krokiem (3, 2) i dylatacją (1, 2)
  potwierdziła równoczesne dopełnienie i obcięcie na różnych osiach, wynik z niezerowym biasem
  i gradient biasu 36 dla każdej mapy 6×6. Obie warstwy poolingu zachowują skalary typu `int` po podaniu `np.int64`.
- D-061 i D-079 wdrożone w Transpose. Zmiana podpisów w D-082. W K-013 pozostaje tylko `grad` (K-014).
  F3.9 sprawdza K-060 i K-355 w embeddingach, F3.15 K-060 i K-265 w warstwach rekurencyjnych.
  Bez nowych K, Q i Z. Wynik Ruff w każdym zmienionym pliku identyczny jak przed naprawą.

### F3.7 — testy konwolucji transponowanych

Nowe testy CPU dały 1 passed (niepodzielna liczba kanałów wejścia), 0 failed i 109 xfailed.
Pierwsze blokady to K-203 (38), K-360 (18), K-060 (8), K-169 (4), K-432 (13), K-433 (16) i K-435 (12).
Na GPU 14 xfailed (K-203, K-360, K-433). Wszystkie markery są ścisłe. Bez zmian w bibliotece, decyzjach i pytaniach.

- Na kopii poza repo po przesunięciu konstruktora klasy bazowej K-161 daje 4 zamiast 6 dla n=4, k=3, d=2, p=1, s=1.
  K-418 daje 7 zamiast 8 dla n=4, k=3, s=2 i „same”. Forward zatrzymuje brak operacji (K-013),
  a po zmianie nazw i argumentów przypisanie tensora do tablicy NumPy (K-162).
- Po tymczasowych poprawkach sprawdzono skalę według fan jednej grupy (K-265), zmianę rozmiaru (K-355),
  stan, ustawienia parametrów, forward i gradienty z PyTorchem oraz sprzężenie bez PyTorcha.
  W drugim etapie separowalnym zwykłe 1×1 jest równoważne transponowanemu po zamianie osi kanałów.
  Pozostało nieaktualne `output_shape` (K-443, Z-078). Po jego uzupełnieniu na kopii 124 passed
  z `--runxfail` (110 CPU, 14 GPU, osobny katalog `CUPY_CACHE_DIR`).
- Kontrola czułości na tej samej kopii, każda zmiana osobno, 13/13 wykrytych.
  Pominięcie dylatacji wykrył `test_transpose_dilated_shape`, bias w miejscu dylatacji `test_transpose_bias_argument`.
  Zamianę osi in/out, odjęcie paddingu raz i odwrócenie grup wag wykrył `test_transpose_matches_torch`,
  przesunięcie wycinka o 1 wykrył `test_transpose_same`. Dopuszczenie kroku 0 i obcięcie jądra (2, 1.5)
  wykrył `test_transpose_invalid_spatial_options`. Przyjęcie bool w filters w każdym z dwóch plików wykryły
  `test_conv_bool_channels` i `test_transpose_bool_channels`, w `_normalize_groups` wykrył je `test_patch_bool_groups`.
  Okno bool i odrzucenie np.int64 w MaxPool2D wykryły `test_pool_bool_options` i `test_pool_numpy_options`.

### F3.6 — CNN na CIFAR-10 (M2)

GTX 1060 6 GB, seed 42, partia 128, 8 epok po 391 kroków. Urządzenie i float32 ustawione przed budową modelu (K-438).
Średnia i odchylenie standardowe każdego kanału pochodzą z 50 000 obrazów treningowych. Ocena po treningu obejmuje wszystkie 10 000 obrazów testowych.
Sześć konwolucji 3×3 (32, 48, 64, 96, 128, 128 filtrów) z BatchNorm2D i ReLU, MaxPool2D po warstwach 1, 3 i 4, GlobalAveragePool2D i Dense(10).
Adam z początkowym LR 0,002 i CosineAnnealing. Oba warianty przekroczyły 70% w pierwszej próbie.

| Komenda | Test accuracy | Test loss | Pierwsza epoka | Średnia epok 2–8 | VRAM przed startem → szczyt |
|---|---|---|---|---|---|
| `python examples/02_cnn_cifar10.py --device gpu` | 82,39% | 0,576294 | 362,5 s | 342,664 s | 592 → 2357 MiB |
| `python examples/02_cnn_cifar10.py --device gpu --amp` | 81,91% | 0,570795 | 358,8 s | 357,036 s | 594 → 2031 MiB |

- Skala AMP na koniec kolejnych epok wynosiła 32768, 65536, 32768, 32768, 65536, 32768, 65536, 32768.
- `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500` mierzy zajętość całej karty co 0,5 s, łącznie z pulpitem.
- `python examples/02_cnn_cifar10.py --device cpu --epochs 1 --batch-size 8` przerwano zgodnie z zakresem po pierwszej partii (loss 2,5936).
- `python -m pytest -q -s -m "slow and network and gpu" tests/examples/test_cnn_cifar10.py` — 1 passed, 0 failed, 0 xfailed (365,80 s). Jedna epoka bez AMP dała 64,30% na zbiorze testowym przy progu 35%. Ostrzeżenia dotyczą wykrywania ścieżki CUDA i braku dostępu do zapisu cache pytest.
- MD5 pobranego archiwum zgodne z oczekiwanym. Osobny problem przy uszkodzonym cache opisuje K-442 (Z-077).
- Ruff bez uwag w nowych plikach. W `lunarlearn tests` nadal 69 wcześniejszych problemów.

#### Powtórka na RTX 4090

Zadanie S, 2026-12-17. RTX 4090, RunPod, pod `j3c526au4kieo1`, EU-RO-1, Network Volume `77rwos9kxi`.
Seed 42, partia 128, 8 epok, 10 000 obrazów testowych. Oba warianty potwierdzają M2. **F3.14 pkt 1 może odwołać się
do tego pomiaru zamiast powtarzać M2.** Kolejka bez zmian, następne zadanie to F3.13.

| Karta | Kod | Wariant | Test accuracy | Test loss | Epoka 1 | Średnia 2–8 | VRAM przed → szczyt (MiB) | Skala AMP na koniec epok 1–8 |
|---|---|---|---|---|---|---|---|---|
| GTX 1060 | `fb6ee9b` | bez AMP | 82,39% | 0,576294 | 362,5 s | 342,664 s | 592 → 2357 | — |
| GTX 1060 | `fb6ee9b` | AMP | 81,91% | 0,570795 | 358,8 s | 357,036 s | 594 → 2031 | 32768, 65536, 32768, 32768, 65536, 32768, 65536, 32768 |
| RTX 4090, RunPod | `b1a9a7e (clean)` | bez AMP | 81,98% | 0,576944 | 14,1 s | 12,501 s | 1 → 2413 | — |
| RTX 4090, RunPod | `b1a9a7e (clean)` | AMP | 81,93% | 0,566157 | 15,5 s | 13,264 s | 1 → 1824 | 65536 we wszystkich 8 epokach |

Przebiegi na RTX 4090, RunPod (`b1a9a7e (clean)` według obu logów), kolejno, oba `exit 0`:

- 21:43:15–21:45:08 UTC, `F3.6-4090-noamp`, `python examples/02_cnn_cifar10.py --device gpu`.
- 21:45:39–21:47:37 UTC, `F3.6-4090-amp`, `python examples/02_cnn_cifar10.py --device gpu --amp`.

Poniższy szablon PowerShell pokazuje pierwszy przebieg. W drugim zmieniono nazwę zadania i dodano `--amp` po `--device gpu`.
Pierwsza próbka i maksimum z `/workspace/runs/<nazwa>/vram.txt` obejmują całą kartę, jak w F3.6.

```powershell
python scripts/remote_gpu.py start F3.6-4090-noamp -- bash -c '
date -u
ls -la /workspace/cache/datasets
stdbuf -oL nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > ../vram.txt &
monitor=$!
sleep 1
export PYTHONUNBUFFERED=1
python examples/02_cnn_cifar10.py --device gpu
rc=$?
kill $monitor
wait $monitor
head -1 ../vram.txt
sort -nr ../vram.txt | head -1
date -u
exit $rc'
```

Archiwum i rozpakowany CIFAR-10 były już w `/workspace/cache/datasets/cifar10` od 15:11 UTC.
Pierwszy przebieg nie wymagał pobrania. Wczytanie i normalizacja poprzedzają pomiar epok.
Epoka 1 obejmuje rozgrzewkę i ewentualną kompilację brakujących kerneli CuPy na wolumenie (Z-093).
Log nie rozdziela tych kosztów.

**Porównanie średnich z epok 2–8.** Czas GTX 1060 podzielony przez czas RTX 4090 daje **27,41× bez AMP**
i **26,92× z AMP**. Różnice accuracy (RTX minus GTX) to −0,41 i +0,02 pkt proc. Zysk z AMP (czas bez AMP / czas z AMP)
wynosi **0,960× na GTX 1060** i **0,942× na RTX 4090**. Epoki wydłużyły się odpowiednio o 4,2% i 6,1%,
a szczyt zajętości karty spadł o 326 i 589 MiB. Porównanie obejmuje różne wersje kodu i różne hosty.

**Kontrola na GTX 1060 (`b1a9a7e (clean)`).** Lokalnie wykonano po jednej epoce:

| Komenda | Epoka 1 | Zmiana względem GTX 1060 (`fb6ee9b`) | Test accuracy | Test loss | Skala AMP |
|---|---|---|---|---|---|
| `python examples/02_cnn_cifar10.py --device gpu --epochs 1` | 396,3 s | +33,8 s (+9,3%) | 65,42% | 0,988202 | — |
| `python examples/02_cnn_cifar10.py --device gpu --epochs 1 --amp` | 391,5 s | +32,7 s (+9,1%) | 65,18% | 0,979201 | 65536 |

Na tym samym kodzie (`b1a9a7e (clean)`) pierwsza epoka na RTX 4090, RunPod była 28,11× szybsza niż na GTX 1060
bez AMP i 25,26× z AMP. Jedna próba obejmuje rozgrzewkę. Nie pozwala przypisać całej zmiany czasu na GTX 1060
zmianom w kodzie ani wyodrębnić wpływu samego BatchNorm.

**AMP na RTX 4090, RunPod (`b1a9a7e (clean)`).** Po rozgrzewce krok trwał średnio 32,0 ms bez AMP
i 33,9 ms z AMP (391 kroków). Epoki 2–8 trwały 12,1–13,0 s oraz 12,9–13,4 s. Log odnotował obniżenie
skali w trakcie treningu mimo tej samej wartości na końcu każdej epoki. Nie zawiera czasów poszczególnych kerneli
ani liczników Tensor Cores. Z odczytu kodu wynikają trzy możliwe źródła kosztu (Z-095):

- `nn/layers/conv_nd.py:191–195` rozkłada konwolucję na `im2col` i `matmul`. Poza mnożeniem macierzy
  trzeba zbudować okna, a w backwardzie utworzyć indeksy i zsumować nakładające się gradienty
  (`core/tensor/utils.py:931–964`). FP16 nie zmniejsza rozmiaru indeksów.
- Każdy z sześciu BatchNorm po F3.8N wyłącza autocast i normalizuje w float32 (`nn/layers/batchnorm.py:144–171`).
- AMP sprawdza skończoność każdego gradientu w warunku Pythona, co wymaga synchronizacji z GPU,
  a potem dzieli gradienty przez skalę (`amp/loss_scaler.py:93–112`).

**Weryfikacja lokalna.** Pierwszy `pytest` zgłosił 64 błędy uprawnień. Z osobnym `--basetemp` uzyskano
5897 passed, 0 failed, 0 xfailed, 7 ostrzeżeń (119,45 s). `ruff check lunarlearn tests` wykazał 67 wcześniejszych problemów.

### Przegląd F3.5N-C — F3.5 i F3.5N

Sprawdzono `bf1bb61`, `933afd6` i `64f9ee6`. Bez poważnych uwag do napraw, zakresu, API i opisów commitów. Porównanie AST potwierdziło, że w N z testów
usunięto wyłącznie markery `xfail`. Zostały dwa nieaktualne komentarze o zasłanianiu (`test_batchnorm.py:86`, `:194`). Wyrocznią jest niezależny
`torch.nn.BatchNorm1d/2d/3d` z momentum 1 − momentum, a tolerancje zależą od typu. Opis `933afd6` poprawnie wyjaśnia wariancję obciążoną w forwardzie
i czynnik n/(n−1) w wartościach bieżących. BatchNorm1D–3D zostają na L4. Nowe K-438–K-441 i propozycja Z-076 (przyjęta, D-081). Dopisano 6 przypadków (D-076).

- **50 kroków z PyTorchem.** Cztery sieci zakończone ReLU i `Dense(3)`: `Dense → BatchNorm1D` dla (N, C), `Conv1D → BatchNorm1D`, `Conv2D → BatchNorm2D`
  i `Conv3D → BatchNorm3D`. Domyślne `momentum` i `epsilon`, partie 3–8 o zmiennej skali, SGD i Adam. Strata `CrossEntropy(eps=0)`, bo domyślne
  `eps=1e-8` zmienia ją o ok. 10⁻⁸ (archiwum F2). Wagi, wartości bieżące i wynik w ewaluacji zgodne z PyTorchem float64: na CPU względnie do 1,7·10⁻¹⁵,
  na GPU w float32 do 1,2·10⁻⁶. Wyjątek to Adam z biasem warstwy przed BatchNorm: 6·10⁻⁹ na CPU i do 50% w `running_mean` na GPU.
  Gradient tego biasu jest matematycznie zerowy, więc Adam normalizuje szum zaokrągleń. Sam PyTorch w float32 i float64 różni się w tym wariancie o 10%.
  Bez tego biasu Adam zgadza się jak SGD.
- **Małe N i wariancja 0.** N = 2 dla macierzy (n = 2) i N = 1 dla (1, C, 2), (1, C, 1, 2) i (1, C, 1, 1, 2): trzy kroki i ewaluacja zgodne z PyTorchem
  na CPU i GPU. Kanały stałe (7,25, 1000,3, −0,1 i cała macierz) dają skończone i zgodne wyniki, gradienty i statystyki. Dla 1000,3 w float64 różnica
  1,5·10⁻¹⁰ to zaokrąglenie średniej pomnożone przez 1/√ε. Pusta partia (n = 0) wpisuje NaN do statystyk (K-439).
- **`frozen`.** `layer.frozen`, `set_param(..., frozen=True)` i `Module.freeze()` blokują zmianę `W` i `b`. Wartości bieżące nadal zmieniają się
  w treningu, jak w PyTorchu przy `requires_grad=False`. Żaden docstring tego nie opisuje (K-441).
- **Jeden stan w dwóch modelach.** Stan wczytany do dwóch zainicjalizowanych i dwóch leniwych warstw na CPU i GPU. Żadne dwie tablice statystyk
  nie dzielą pamięci, także ze źródłem i ze stanem. Trening jednej warstwy nie zmienia pozostałych ani zapisanego stanu.
- **Akumulacja w `Trainer`.** `Dense → BatchNorm1D → ReLU → Dense`, 7 partii po 3, akumulacja 1, 2 i 3 z krótką ostatnią grupą, 2 epoki z walidacją.
  BatchNorm w treningu wywołano 14 razy, tyle samo, ile wynosi `num_batches_tracked` w PyTorchu. Wartości bieżące zmieniają się więc raz na mikro-partię,
  a walidacja ich nie zmienia. Statystyki i wagi zgodne do 8,9·10⁻¹⁶ na CPU i 1,7·10⁻⁶ na GPU. Z AMP różnica do 10⁻² pochodzi z zaokrąglenia
  wyniku `Dense` do float16. Pod `autocast` statystyki mają precyzję float32 (5·10⁻⁸ względem dokładnych statystyk wejścia float16).
- Warstwa utworzona na CPU pada po `use_gpu()` z `TypeError`, a utworzona w float64 po `set_dtype("float32")` daje wynik float64 (K-438).
  Wejście o złej liczbie wymiarów przechodzi bez błędu (K-440).

**Kontrola czułości na kopii poza repo.** 23 uszkodzenia, każde osobno, `test_batchnorm.py` z GPU i slow. Wszystkie 8 z promptu T wykryto:
wariancja obciążona w stanie i nieobciążona w forwardzie, odwrócone momentum, aktualizacja w ewaluacji, odłączona średnia i osobno wariancja,
redukcja tylko po osi partii i tylko po osiach przestrzennych. Z 15 własnych 11 wykryły dotychczasowe testy: ε poza pierwiastkiem,
statystyki partii w ewaluacji, n/(n−1) z liczby próbek, utrata aktualizacji przez kopię, `output_shape` bez kanałów, `zero_init` i ε = 10⁻³
w podklasie, ewaluacja bez ε, pominięte ustawienia parametrów, statystyki w pamięci hosta i `running_var` z E[x²]. Przeszły cztery,
dla trzech dopisano testy:

| Uszkodzenie | Dopisany test |
|---|---|
| `W` i `b` bez dopasowania kształtu, gdy jedna `BatchNorm1D` dostaje na zmianę (N, C) i (N, C, L) | `test_matrix_and_sequence_share_one_layer` (2 przypadki, jedna instancja PyTorcha, trening i ewaluacja) |
| Statystyki bez dopasowania kształtu w tej samej sytuacji | ten sam test |
| Kontrola n = 1 dopiero po aktualizacji `running_mean` | `test_rejected_batch_keeps_statistics` (4 przypadki, statystyki po odrzuconej partii jak w PyTorchu) |

Bez testu zostało zatrzymanie wartości bieżących przez `frozen`. Według D-081 ma działać jak w PyTorchu, test dopisze F3.8.
Po dopisaniu testów każde z 22 wykrytych uszkodzeń daje od 1 do 38 porażek.

### F3.5N — naprawa BatchNorm

`933afd6` zamyka K-292, K-361, K-362 i K-437. BatchNorm1D–3D przechodzą z L0 na L4.
Porównanie AST potwierdziło, że w testach usunięto wyłącznie markery 25 przypadków xfail. Bez nowych K, decyzji, pytań i propozycji Z.

- 47 szybkich testów, 10 GPU i 1 slow potwierdziły wyniki i gradienty względem PyTorcha, statystyki po pięciu partiach,
  odtworzenie stanu, transfer CPU ↔ GPU, autocast i przeuczenie jednej partii. Po zatrzymaniu pierwszej próby na GPU
  zestaw BatchNorm i pełne GPU uruchomiono z osobnym `CUPY_CACHE_DIR` i `OMP_NUM_THREADS=1`.
- Dodatkowa próba na CPU sprawdziła jedną instancję BatchNorm1D dla (N, C) i (N, C, L) w obu kolejnościach w treningu
  i ewaluacji. Wyniki, gradienty i statystyki zgodne z PyTorchem w tolerancjach projektu dla float64 i float32.
  W float32 różnica gradientu wejścia dla (1, 4, 3) wyniosła do 3,29e-5 i wystąpiła także bez zmiany liczby wymiarów.
- Dla wszystkich czterech kształtów odrzucenie partii z n = 1 zachowuje obie statystyki. Ewaluacja przyjmuje takie wejście.

### F3.5 — testy BatchNorm

W `tests/nn/layers/test_batchnorm.py` z GPU i slow **33 passed, 0 failed, 25 xfailed** (strict).
Pierwsze przyczyny to K-292 (8), K-361 (4), K-362 (10) i K-437 (3). Bez zmian biblioteki, poziomów, decyzji, pytań i propozycji Z.
Nowy K-437 dotyczy walidacji już przewidzianej w F3.5N.

| Grupa | passed / xfailed | K |
|---|---|---|
| Trening, zmiana rozmiarów, train → eval → train, odtworzenie stanu | 9 / 3 | K-292 |
| Statystyki po pięciu partiach | 3 / 5 | K-292, K-362 |
| `output_shape`, `summary()` | 3 / 5 | K-361, K-292 |
| Domyślne ustawienia i `zero_init` | 1 / 7 | K-362 |
| Ustawienia parametrów i walidacja | 7 / 4 | K-292, K-437 |
| GPU float32, transfer, autocast | 9 / 1 | K-292 |
| Przeuczenie partii | 1 / 0 | — |

Wyrocznią jest CPU PyTorch z momentum równym 1 − momentum LunarLearn. W ewaluacji PyTorch dostaje kopię tych samych statystyk,
żeby K-362 nie zasłaniał gradientów. Dla macierzy K-292 zasłania K-362 i K-437. Na kopii poza repo po tymczasowym
uwzględnieniu wszystkich czterech K przeszło 58/58 testów BatchNorm z `--runxfail`, w tym GPU i slow.

Kontrola czułości na tej kopii (każda zmiana osobno, CPU, `--runxfail`)

- Wariancja obciążona w stanie → `test_running_statistics` dla `running_var` (4).
- Wariancja nieobciążona w forwardzie → `test_training` (4).
- Odwrócone momentum → `test_running_statistics` dla `running_mean` (4).
- Zmiana średniej w ewaluacji → `test_train_eval_train` (4).
- Odłączenie średniej przy centrowaniu i osobno wariancji w mianowniku → `test_training` (po 4, gradient wejścia).
- Redukcja tylko po osi partii → `test_training` (3, dla macierzy ta oś jest poprawna).

### Przegląd F3.4-C — F3.4

Sprawdzono `45c26d4` i `83379c2`. Bez poważnych uwag do napraw, zakresu, API i opisu commitów. W N usunięto z testów wyłącznie markery `xfail`
i komentarze o kolejności zasłaniania. Przykład `[1,2,3,4,10,20,30,40]` w opisie naprawy poprawnie pokazuje mieszanie kanałów
(stare `reshape(4, 2)` i maksimum po osi 0 dają 30 zamiast 4). Wyrocznie są niezależne (`F.max_pool2d`, `F.avg_pool2d` z `count_include_pad=True`,
`F.adaptive_avg_pool2d`, `F.pad` z −∞ dla „same”). Tolerancje zależą od typu. Pooling zostaje na L4. Nowe drobne K-435 i K-436, propozycja Z-075.
Dopisano 6 przypadków (D-076). W K-291, K-356–K-358 i K-434 wpisano commit `83379c2` zamiast „F3.4”.

- **PyTorch, 300 losowych konfiguracji** na CPU w float64 i 300 na GPU w float32. Okno i krok 1–5, padding 0–⌊k/2⌋ albo `same` (106),
  110 z parzystym oknem, 276 z H ≠ W (1–13), partia 1–3, kanały 1–4, unikatowe wartości. Wynik i gradient wejścia obu warstw:
  na CPU największy błąd bezwzględny 2,7·10⁻¹⁵, na GPU 1,3·10⁻⁵ przy wartościach do ok. 80 (względnie ok. 10⁻⁷).
- **Remisy.** `MaxPool2D` dzieli gradient okna po równo między równe maksima, co mówi docstring klasy i `ops.max`. PyTorch wysyła cały gradient
  do jednego maksimum, a suma jest ta sama. Dla stałej mapy 4×4 i okna 2 z krokiem 2 każda komórka dostaje 0,25, a w PyTorchu 1 trafia do pierwszej.
  Żaden test tego nie sprawdzał, bo `_check` używa unikatowych wartości. Dopisano test z wyrocznią liczoną ręcznie.
- **float16 w `autocast` na GPU.** Dla wejścia float16 i float32, paddingu 1 i „same” oraz straty skalowanej przez `scale_loss` gradient nie ma NaN
  ani inf. Wynik ma typ float16, a gradient typ wejścia. Dla gradientu z góry 60000 w float16 gradient zawiera inf, ale bez NaN, bo `_extreme_reduction`
  wybiera zera przez `where`. Komórki −∞ nigdy nie remisują z prawdziwym maksimum, bo ⌊k/2⌋ i „same” gwarantują w każdym oknie co najmniej jedną komórkę wejścia.
- **Dwa poolingi w sieci.** `Conv2D(4, 3, padding=1)` → `MaxPool2D(2, 2)` → `Conv2D(5, 3)` → `AveragePool2D(3, 2, "same")` lub `MaxPool2D(3, 2, "same")`
  → `GlobalAveragePool2D` → `Dense(3)`, wejście 3×2×11×9. Wynik oraz gradienty wejścia, wag i biasu obu konwolucji zgodne z PyTorchem:
  względnie do 3,5·10⁻¹⁶ na CPU i 1,7·10⁻⁷ na GPU. Ta sama warstwa „same” dla dwóch rozmiarów w jednym grafie daje gradienty identyczne z PyTorchem.
- Okno większe od wejścia daje czytelny `ValueError` z `im2col`. Wejście 3D daje mało czytelne „not enough values to unpack” (bez K, jak w konwolucjach).

**Kontrola czułości na kopii poza repo.** 17 uszkodzeń, każde osobno, 58 szybkich przypadków `test_pooling.py` (CPU i GPU).
Wszystkie 8 z promptu T wykryto (7–22 porażki): dawny `reshape` w maksimum i średniej, zamiana H z W w obu, zera w maksimum,
średnia bez dopełnionych pól, zapamiętany rozmiar w obu. Z 9 własnych wykryto 8: partia jako najwolniejsza oś wyniku, pominięty krok w średniej,
padding tylko wzdłuż H, dodatkowa komórka „same” po lewej, granica paddingu `< ⌊k/2⌋` i `≤ k`, wynik maksimum rzutowany na float64,
`GlobalAveragePool2D` bez odświeżania kształtu. Przeszło jedno, dopisano test:

| Uszkodzenie | Dopisany test |
|---|---|
| Cały gradient remisu trafia do pierwszego maksimum (`argmax` + `gather`), wbrew docstringowi | `test_max_pool_ties_share_gradient` (okno 2/krok 2, 3/1 i 3/2 z paddingiem 1, CPU i GPU). Wariant z paddingiem wykrywa też zera zamiast −∞ i padding tylko wzdłuż H |

### F3.4 — pooling

Testy `45c26d4`, naprawa `83379c2`.
W obu warstwach lokalnych `_window_geometry` oblicza rozmiar i dopełnienie osobno dla każdej osi przy każdym wywołaniu.
Redukcja po osi 1 w `(C, k², H_out·W_out·N)` zachowuje kanały. Maksimum używa −∞, a średnia uwzględnia dopełnione zera.
`GlobalAveragePool2D` odświeża kształt i liczbę kanałów. Bez zmian publicznego API, bez nowych Q i Z.

Po naprawie 59/59 z GPU i slow, w tym porównania z PyTorchem dla wartości i gradientu wejścia,
`MaxPool2D` w GPU float16 z `autocast` oraz przeuczenie partii przez dwie konwolucje, maksimum, średnią globalną i Dense.
Dodatkowo poza pytest po 100 porównań z PyTorchem na CPU i GPU (seed 42, okno i krok 1–5, padding liczbowy i „same”).

#### Stan przed naprawą

`test_pooling.py` z GPU i slow przed naprawą — 12 passed, 47 xfailed, 0 failed. Szybki pytest 4950 passed, 26 xfailed, 0 failed. Ruff 69 jak przed F3.4.
K-291 zasłania K-357 w 12 porównaniach okien maksimum, K-358 na brzegach i K-356 przy „same”.
Średnia globalna i jej gradient są poprawne, ale po zmianie liczby kanałów pozostaje stare `output_shape` (K-355).
Osobny K-434 dotyczy braku górnej granicy paddingu. Na kopii poza repo po tymczasowych poprawkach przeszło 59/59.

Kontrola czułości na tej kopii, każde uszkodzenie osobno na CPU:
- `test_pool_windows` wykrył dawny reshape maksimum (k=2, s=1) i zamianę H z W w średniej (k=s=2).
- `test_pool_negative_border` wykrył zera zamiast −∞ w maksimum i dzielenie przez liczbę pól bez dopełnienia w średniej.
- `test_pool_reuses_layer` wykrył użycie rozmiaru z pierwszego wywołania średniej.

### Przegląd F3.3N-C — F3.3 i F3.3N

Sprawdzono `d20282e`, `43794ed` i `299903f`. Bez poważnych uwag do napraw, zakresu, API i opisów commitów.
W N usunięto z testów wyłącznie markery `xfail` (94 przypadki) i komentarze o kolejności zasłaniania.
Wyrocznie są niezależne (`torch.nn.functional.conv1d/2d/3d`, `F.pad`, wzory fan), tolerancje zależą od typu.
Wyprowadzenie ⌈n/s⌉ i uzasadnienie fan_in w opisie `43794ed` są poprawne. `Conv1D`–`Conv3D` zostają na L4.
Nowy drobny K-433 i propozycja Z-074. Dopisano 10 przypadków (D-076).

- **PyTorch, 200 losowych konfiguracji** na CPU w float64 i na GPU w float32. Wymiar 1–3, jądro 1–5 na osi (112 z parzystym),
  krok i dylatacja 1–3, padding 0, liczba, krotka i `same` (62), grupy 1–4 (155 z grupami, w tym 72 depthwise).
  Rozmiary 1–24, niekwadratowe, partia 1–3, z biasem i bez. Forward i gradienty wejścia, wag i biasu bez różnic:
  największy błąd względny 2,4·10⁻¹⁵ na CPU i 7,1·10⁻⁷ na GPU.
- **Dwa rozmiary w jednym grafie.** Ta sama warstwa z 2 grupami dla dwóch rozmiarów i partii w 1D–3D, z paddingiem liczbowym,
  krotką i `same`. Suma ważona obu wyników, jeden `backward`. Gradienty wag, biasu i obu wejść zgodne z PyTorchem
  (względnie 1·10⁻¹³ na CPU, 2,6·10⁻⁵ na GPU). Zgodność wynika z konstrukcji: padding zależy tylko od k, d i `padding`,
  a kształty zapamiętują operacje grafu. `checkpoint(layer, x)` daje te same gradienty co zwykły przebieg.
- **Wariancja w głębokiej sieci.** 20 warstw `Conv2D(64, 3, padding="same")` z `auto`, wejście 64×64, pomiar w środku poza zasięgiem brzegów,
  4 ziarna. Średni współczynnik E[y²] na warstwę: ReLU 0,985 dla `groups=1` i 1,035 dla `groups=8`, liniowa 1,000 i 0,993.
  Przy fan_in bez dzielenia przez grupy wyniósłby ok. 1/8. Rozrzut po 20 warstwach między ziarnami jest większy dla 8 grup
  (fan_in 72 zamiast 576), czego należy się spodziewać przy iloczynie losowych wzmocnień. `tanh` z Xavierem maleje tak samo dla obu.
- **`core/tensor/utils.py`.** Porównanie AST: zmieniono tylko `_to_tuple`, dodano `_window_padding` i `_window_geometry`.
  Stary i nowy `_to_tuple` bez `minimum` dają ten sam wynik albo wyjątek tego samego typu dla 60 wejść. Zmienił się tylko tekst
  komunikatu, na którym nic nie polega. Wyniki i gradienty `im2col` (1D–3D, grupy, krok, dylatacja), `AveragePool2D` i `GlobalAveragePool2D`
  są identyczne bitowo przed i po F3.3N. `MaxPool2D` i konwolucje transponowane zgłaszają te same wyjątki co przed zmianą (znane K na F3.4 i F3.7).
  Pliki poolingu i `conv_transpose_nd.py` nie zmieniły się.
- Drobne: `filters=True` i `groups=True` dają 1, a `_to_tuple` odrzuca `bool` (K-433). `test_conv_reuses_weights_across_shapes` sprawdza
  tylko forward. Gradienty przy zmianie rozmiaru potwierdził skrypt i nie znaleziono uszkodzenia, które ta luka by przepuściła.

**Kontrola czułości na kopii poza repo.** 23 uszkodzenia, każde osobno, 97 przypadków `test_conv.py` z GPU i slow.
Wszystkie 9 z promptu T wykryto (od 3 do 51 porażek). Z 14 własnych 10 wykryto: przeplecione kanały grup, pominięte `to_compute()`,
zignorowana aktywacja wywoływalna, partia jako najwolniejsza oś kolumn, bias pierwszej grupy dla wszystkich, `padding` zawsze jako krotka,
zignorowane `bias=False`, obcięcie ułamków przed kontrolą, symetryczny padding `same` i `None` zamiast aktywacji przy `auto`.
Rzutowanie wag na float64 nie zmienia zachowania, bo `Parameter` rzutuje na `backend.DTYPE`. Trzy przeszły, dopisano testy:

| Uszkodzenie | Dopisany test |
|---|---|
| Brak kontroli liczby kanałów po inicjalizacji. Przy 2 grupach 5 kanałów daje 2 na grupę, więc piąty kanał był po cichu pomijany | `test_conv_rejects_changed_channel_count` (1D–3D) |
| Jedno losowanie wag powielone we wszystkich grupach (skala nadal zgodna ze wzorem) | `test_conv_groups_draw_independent_weights` (`auto`, `he`, `xavier`) |
| `_to_tuple` przyjmuje `bool` jako 0 lub 1 | `test_conv_rejects_bool_spatial_options` |

### F3.3N — naprawa konwolucji 1D, 2D i 3D

`43794ed` zamyka K-299 i K-359 oraz naprawia K-060, K-162, K-169, K-203, K-265, K-355, K-356 i K-432 w `conv_nd.py`.
`Conv1D`–`Conv3D` przechodzą z L0 na L4. Bez zmian publicznych podpisów, nowych K, decyzji, pytań i propozycji Z.

- W `tests/nn/layers/test_conv.py` **97 passed** (84 szybkie, 12 GPU i 1 slow). Zniknęły wszystkie 94 przypadki `xfail`.
  Porównanie AST po pominięciu markerów potwierdziło identyczność pozostałego kodu testów.
  Po zatrzymaniu pierwszej próby na GPU pełne przebiegi wykonano z osobnym `CUPY_CACHE_DIR` w katalogu tymczasowym i `OMP_NUM_THREADS=1`.
- Wyniki i gradienty wejścia, wag oraz biasu zgodne z PyTorchem na CPU w float64 i na GPU w float32.
  Sieć z `Conv2D` po 60 krokach SGD osiągnęła 100% trafności i stratę poniżej 0,05 na jednej partii.
  Na GPU w `autocast` wynik i kopie obliczeniowe były w float16, parametry i ich gradienty w float32.
- Dodatkowo poza zestawem testów sprawdzono 3200 kombinacji długości, jądra, dylatacji i kroku dla D-071.
  W 1D–3D sprawdzono też własny inicjalizator dla trzech grup, `gain`, zmianę liczby kanałów i 60 błędnych argumentów.
- F3.4 może wywołać `_window_geometry((H, W), pool_size, strides, padding)` z `core/tensor/utils.py`.
  Zwraca pary dopełnień dla osi przestrzennych oraz krotkę rozmiarów wyjścia.
  W F3.7 `_window_padding` dla krotek jądra i dylatacji daje lewą granicę obcięcia dla D-079.
  Prawą trzeba wyznaczyć z docelowej długości n·s. Walidację przed konwersją włącza `_to_tuple` z `name` i `minimum`.

### F3.3 — testy konwolucji 1D, 2D i 3D

W `tests/nn/layers/test_conv.py` 97 przypadków z GPU i slow, 3 passed, 0 failed, 94 xfailed (strict).
Przechodzą błędne nazwy aktywacji i inicjalizacji oraz odrzucenie niepodzielnej liczby kanałów wejścia.
Pierwsze przyczyny to K-203 (55), K-169 (11), K-060 (10), K-359 (2) i nowy K-432 (16).
Naprawy wykonano w F3.3N. Na etapie T bez zmian poziomów, decyzji i pytań. Propozycja Z-073 dla F3.7 przyjęta.

Na kopii poza repo potwierdzono kolejno K-060 → K-203 → K-299 → K-162.
Po tymczasowej poprawce tych czterech błędów 36 passed i 61 failed z `--runxfail`.
Pozostały K-169 (11), K-356 (17), K-355 (3), K-359 (2), K-265 (12) i K-432 (16).
Po tymczasowym uwzględnieniu również tych wymagań **97 passed** z `--runxfail`, w tym 12 GPU i 1 slow.

- Forward i gradienty wejścia, wag oraz biasu porównano z `torch.nn.functional.conv1d/2d/3d` na CPU dla tych samych danych i wag.
  LunarLearn liczy na CPU w float64 i na GPU w float32. Dla D-071 użyto `F.pad` i konwolucji bez paddingu, dla kroku 1 dodatkowo natywnego „same”.
- Sprawdzono zmianę rozmiaru i partii, `output_shape`, pierwszy forward po wczytaniu stanu, `set_param`, aktywacje, opcje i inicjalizację.
  Dla Xaviera zarówno fan_in, jak i fan_out dotyczą jednej grupy. Najmniejsza próba ma 30 720 wag.
- Na kopii sieć `Conv2D → ReLU → Flatten → Dense` po 60 krokach SGD osiągnęła 100% trafności i stratę poniżej 0,05 na jednej partii.
  Na GPU w `autocast` wynik i kopie obliczeniowe były w float16, parametry i ich gradienty w float32.

**Kontrola czułości.** Każde uszkodzenie osobno na poprawionej kopii, 84 szybkie przypadki z `--runxfail`.

| Zmiana | Porażki | Przykład testu |
|---|---:|---|
| Odwrócona kolejność osi przestrzennych jądra | 32 | `test_conv_matches_torch[cpu-2d-rectangular]` |
| Dodatkowo odbicie wag wzdłuż osi przestrzennych | 43 | `test_conv_matches_torch[cpu-1d-valid]` |
| Rozmiar bez dylatacji | 14 | `test_conv_matches_torch[cpu-1d-groups]` |
| Nadmiarowa komórka paddingu po lewej | 10 | `test_conv_same[Conv1D-4-1-1]` |
| ⌊n/s⌋ zamiast ⌈n/s⌉ | 13 | `test_conv_same[Conv1D-3-1-2]` |
| Odwrotna kolejność grup w wyniku | 6 | `test_conv_matches_torch[cpu-2d-groups]` |
| fan_in z pełną liczbą kanałów | 6 | `test_conv_initialization` dla 4 grup |
| Gradient biasu tylko z pierwszego położenia w każdej próbce | 36 | `test_conv_matches_torch[cpu-1d-valid]` |
| Rozmiar zapamiętany z pierwszego wejścia | 3 | `test_conv_reuses_weights_across_shapes` |

### Przegląd F3.2aN-C — F3.2a i F3.2aN

Sprawdzono `3b2f787`, `cc5130d`, `879e767`, `018babb` i `f58818c`. Bez uwag do napraw, zakresu, API i opisów commitów.
W N usunięto z testów wyłącznie 13 markerów `xfail`. Wyrocznie są niezależne, tolerancje zgodne z typami, dla ekstremów porównania dokładne.
Poziomy L4 bez zmian. Bez nowych K, decyzji, pytań i propozycji Z.

- **Graf.** 1500 losowych segmentów CPU i 600 GPU z `no_grad`, `enabled_grad`, `detach`, zagnieżdżeniami, broadcastingiem i domknięciami.
  Wyniki, gradienty i możliwość osobnego `backward` na każdym z czterech grafów zewnętrznych zgodne z `torch.utils.checkpoint(use_reentrant=False)`.
  Na `fea6f38` różnice w 100 z pierwszych 200 prób CPU.
- **Wyjątki.** Po 360 przerwanych rekalkulacji na urządzenie, w tym 60 wewnątrz rekalkulacji zagnieżdżonych, także z `retain_graph=True`.
  Przy wyłączonym `gc` po obsłudze wyjątku nie pozostał żaden z 27 088 tensorów obserwowanych przez słabe referencje.
  Wróciły tryb gradientów, ustawienia backendu, `autocast` i ziarno. Dalsze losowania NumPy i CuPy zgodne z kontrolą.
  W 120 próbach GPU zastosowano oczekujące ziarno, więc flaga oczekiwania zgasła zgodnie z K-424.
- **K-428–K-430.** W podwójnym `checkpoint` hook zespolony na parametrze, jego kopii i wyniku pośrednim odrzucony przed zapisem gradientu parametru,
  z AMP i bez niego. Po 1200 losowych redukcji na urządzenie w float16 i float32 z NaN, ±∞, remisami i różnymi osiami, bez różnic.
  Wyrocznie to `torch.max/min(dim)` dla pojedynczego ekstremum, `torch.amax/amin` dla remisów bez NaN ze skończonym gradientem i wzór g/k dla pozostałych remisów.
  Odtworzenie K-350 na GPU z własnym ziarnem 350 i skalą 65 536 dało te same decyzje co `GradScaler` (219 kroków przyjętych, 181 odrzuconych).
  W 62 przyjętych krokach nieskończony gradient trafił na nieaktywną gałąź ReLU.
- **K-195 i czas kroku.** Na CPU i GPU przy 20 mnożeniach tablicy 1 MB w pierwszym przebiegu po każdym kroku żył tylko ostatni wynik
  (słabe referencje do tensorów i tablic, `gc` wyłączony). Graf z jawnego `enabled_grad` w tym przebiegu nadal czeka na `gc` (K-421).
  Dwa pomiary na wersję w kolejności przed–po–po–przed, po rozgrzewce, względem `fea6f38`. Mediana czasu kroku SGD dla czterech
  `CheckpointBlock` po cztery `Dense(32, activation="relu")`, partia 32, wyniosła 11,76 → 11,71 ms na CPU i 49,80 → 42,56 ms na GPU.
  Dla list 2 mln elementów na CPU mediany w ms wyniosły 127 → 113 (int → int64), 129 → 116 (int → float32),
  713 → 637 (float → int64) i 151 → 128 (float → float32). Brak oznak spowolnienia. Duży rozrzut pierwszego pomiaru
  wersji sprzed zmian nie pozwala wnioskować o przyspieszeniu.

**Kontrola czułości na kopii poza repo.** Wykryto wszystkie 24 uszkodzenia. Wszystkie 13 z promptu T wykryły te same testy co w tabeli F3.2a.
Pozostałe 11 przeszło po 384 dotychczasowe testy CPU z `tests/core/tensor`. Dopisano 12 przypadków na CPU i 12 na GPU (D-076).

| Uszkodzenie | Dopisany test |
|---|---|
| Z-072 (1–3) — pominięcie rodzica z grafem, brak zapisu w `enabled_grad` lub osobny `checkpoint` w pierwszym przebiegu | `test_checkpoint_enabled_grad_dependencies` |
| Z-072 (4) — brak śledzenia wewnętrznego forwardu podczas rekalkulacji | `test_checkpoint_releases_nested_enabled_graph` |
| Z-072 (5) — mocne referencje do wyników | `test_checkpoint_releases_no_grad_temporaries_immediately` |
| Z-072 (6) — kontrola tylko ostatniego hooka lub dodatkowy wariant z kontrolą tylko pierwszego | `test_gradient_hook_rejects_complex_before_next_hook` |
| Z-072 (7) — odrzucenie listy zespolonej dla bool | `test_complex_list_to_bool` |
| Pominięcie typów bez znaku | `test_complex_unsigned_sequence` |
| Przypisanie gradientu NaN również pozycjom ±∞ | `test_nan_and_infinite_extrema` |
| Sprzątanie tylko węzłów osiągalnych z wyniku | `test_checkpoint_releases_unused_replay_branch` |

### F3.2aN — naprawa granic grafu i sprzątania w `checkpoint`

`cc5130d` zamyka K-423 i K-425, a `879e767` K-428–K-431. W testach usunięto wyłącznie 13 markerów `xfail` (118 przypadków CPU i GPU).
Poziomy L4 bez zmian, bez nowych K, decyzji i pytań. Propozycja Z-072 przyjęta.

- **K-423.** Tryb gradientów pamięta teraz, czy autograd wyłączył `checkpoint`, czy użytkownik (`_grad_mode` i `_CHECKPOINT_NO_GRAD` w `backend.py`).
  Zagnieżdżony `no_grad()` nie zostawiał innego śladu, więc zmiana w `backend.py` była potrzebna. `is_grad_enabled()` w pierwszym przebiegu nadal zwraca `False`.
- **Druga strona K-423.** Graf zbudowany w segmencie w `enabled_grad()` nie zapisywał zależności. Operacja za tym blokiem gubiła gradient po cichu
  (`h = v * 2`, w `enabled_grad()` `r = h * y`, wynik `r * 3`: gradienty `None` zamiast 144 i 54) albo `checkpoint` zgłaszał różne wejścia. Naprawione razem z K-423.
- **K-425.** Rekalkulacja śledzi swoje tensory słabymi referencjami od pierwszego i zwalnia je w `finally`, także gałęzie, które nie trafiły do wyniku segmentu.
  Obejmuje to pierwszy przebieg segmentu zagnieżdżonego. Pierwszy przebieg zewnętrznego segmentu niczego nie śledzi (K-195).
- **K-430.** Odrzucane są też listy ze skalarami i tablicami zespolonymi NumPy. To ostrzej niż w PyTorchu, który dla typów zmiennoprzecinkowych tylko ostrzega.
  Typ bool przyjmuje takie listy jak dotąd i jak PyTorch. Samodzielna tablica lub skalar NumPy nadal tylko ostrzega.

Próby poza zestawem testów:

| Próba | Przed naprawą | Po naprawie |
|---|---|---|
| Losowe segmenty z `no_grad`, `enabled_grad`, `detach`, zagnieżdżonym `checkpoint` i wejściem z domknięcia, względem PyTorcha bez `checkpoint`. Porównano wynik, gradienty i to, które grafy zewnętrzne są zwolnione | CPU: 149 z 400 błędnych | 0 różnic: 3000 na CPU, 400 na GPU |
| Te same programy z wyjątkiem w losowym miejscu rekalkulacji, `gc` wyłączony. Liczono żywe tensory | CPU: wyciek w 104 z 213 przerwanych | 0 wycieków |
| `max` i `min` z NaN, ±∞ i remisami, float16 i float32, gradient skończony lub nieskończony | CPU: 1109 z 2000 błędnych | 0 różnic: 2000 na CPU, 400 na GPU |
| Krok 4 × `CheckpointBlock` z czterema `Dense(32)`, najlepszy z 3 przebiegów | 8,5 ms | 8,4 ms |
| Tensor z listy 2 mln elementów (cztery połączenia typów) | 137–807 ms | 140–853 ms, w granicach szumu |

Osobno 1000 z tych programów na CPU porównano z `torch.utils.checkpoint` (`use_reentrant=False`), także bez różnic.

### F3.2a — testy granic grafu, zwalniania pamięci i typów

Dodano 160 przypadków w czterech plikach `tests/core/tensor/`. Na `fea6f38` bez markerów przeszły 42, a 118 odtworzyło pięć znanych problemów.
Tylko te 118 przypadków ma ścisły `xfail`. K-431 dotyczy docstringu w F3.2aN. Poziomy L4 bez zmian, bez nowych K, decyzji, pytań i propozycji Z.

| Grupa | CPU | GPU | Problem |
|---|---|---|---|
| `no_grad()` użytkownika, dwie drogi z u, `Parameter`, `enabled_grad()`, zagnieżdżenie i odcięcie całego segmentu | 1 passed, 5 xfailed | 1 passed, 5 xfailed | K-423 |
| Wyjątek hooka aktywacji lub segmentu, zmiana kształtu albo wejść, także w zagnieżdżeniu | 8 passed, 8 xfailed | 8 passed, 8 xfailed | K-425 |
| Hook gradientu na liściu, węźle pośrednim, parametrze i wewnątrz segmentu | 8 passed, 4 xfailed | 8 passed, 4 xfailed | K-428 |
| `max` i `min` z NaN, float16 i float32, gradient skończony lub nieskończony, remisy | 36 xfailed | 36 xfailed | K-429 |
| Sekwencje zespolone, rzutowanie tablicy NumPy i promocja w `x * [1j, 2]` | 7 passed, 12 xfailed | 1 passed | K-430 |

- K-423. PyTorch z `use_reentrant=False` daje `y.grad = 18`, `x.grad = None` i po osobnym przejściu przez u daje `x.grad = 6`.
  LunarLearn zwalnia u mimo braku gradientu. Gdy u jest użyte także poza `no_grad()`, gradient z aktywnej drogi i rodzice wyniku są poprawne.
- K-425. Po odłączeniu śladu wyjątku i usunięciu `excinfo` przy wyłączonym GC nadal żyją wyniki rekalkulacji.
  Tryb gradientów, stan `autocast`, kolejne losowania NumPy i CuPy oraz niezależna strata są poprawne.
  Osobne przypadki z `retain_graph=True` potwierdzają zgodność po ponowieniu z PyTorchem. Wejście segmentu jest wynikiem `x * x`,
  a dodatkowe wejście przy błędzie walidacji należy do drugiej straty. Dzięki temu testy wykrywają zwolnienie obu zewnętrznych grafów.
- K-428. PyTorch odrzuca zmianę typu przez hook. W LunarLearn hooki zwracające `None` lub tablicę rzeczywistą działają we wszystkich czterech miejscach.
- K-429. Dla jednego NaN wyrocznią jest `torch.max/min(dim)`, po spłaszczeniu dla `axis=None`. Dla k remisujących NaN każda pozycja dostaje g/k.
- K-430. PyTorch potwierdza `TypeError` przy jawnym typie rzeczywistym lub całkowitym. Bez `dtype` obowiązuje rzeczywisty typ domyślny LunarLearn.

**Kontrola czułości na kopii poza repo.** Z próbnymi poprawkami `--runxfail` dało 160 passed na CPU i GPU.
Następnie na CPU wprowadzono osobno 13 uszkodzeń. Testy wykryły wszystkie.

| Uszkodzenie | Testy, które je wykryły (liczba porażek) |
|---|---|
| Odcięcie zależności tylko w pierwszym przebiegu, tylko w rekalkulacji albo pominięcie wejścia także na aktywnej drodze | `test_checkpoint_user_no_grad` (4, 5, 1) |
| Brak sprzątania po wyjątku w `fn` albo przy walidacji wyniku | `test_checkpoint_recomputation_failure` (4, 4) |
| Sprzątanie przez wejścia segmentu aż po graf zewnętrzny | `test_checkpoint_recomputation_failure` (10, w tym 8 z ponowieniem) |
| Sprawdzanie typu wyniku hooka tylko na liściach albo tylko poza segmentem | `test_gradient_hook_result` (2, 1) |
| Rozpoznanie NaN tylko w `max` albo tylko w `min` | `test_nan_extrema_gradient` (po 16) i `test_nan_extrema_ties` (po 2) |
| Pełny gradient dla każdego NaN przy remisie | `test_nan_extrema_ties` (4) |
| Odrzucenie liczb zespolonych tylko przy typie całkowitym albo tylko w płaskich sekwencjach | `test_complex_sequence_constructor` (9, 4) |

### Przegląd F3.2N-C — F3.2 i F3.2N

Sprawdzono `dfb0791`, `f5166ef` i `7bb54f2`. Naprawy dziesięciu K są poprawne i usuwają przyczyny. Wyrocznie testów są niezależne, a diff testów
w N to wyłącznie 15 markerów `xfail`. Zakres i opisy commitów są zgodne z promptami. Przegląd dodał 61 przypadków (41 CPU, 20 GPU).
Poziomy modułów bez zmian. Nowe problemy K-428–K-431 opisuje §6, propozycję Z-071 §8.

- **Gradient zespolony.** Na CPU i GPU sprawdzono 55 dróg. `astype`, `to`, `concatenate`, `Parameter.data = ...`, `load_state_dict`, AMP i `checkpoint`
  kończą się błędem. Pozostaje hook gradientu (K-428).
- **±∞ w `relu`, `max`, `min`.** Po 1500 losowych prób na urządzenie w float16 i float32 dokładnie zgodnych z PyTorchem. W powtórzonej próbie K-350 (400 sieci z AMP, GPU)
  decyzje o odrzuceniu kroku są identyczne. Wejście z NaN daje jednak w `max` i `min` gradient 0 (K-429).
- **`power`.** 195 porównań na urządzenie, w tym podstawa 0, −0, ∞ i NaN. Jedyna różnica: dla −0 i stałego wykładnika ±0,5 PyTorch liczy przez `sqrt` i daje przeciwny znak
  nieskończoności. LunarLearn trzyma się reguły IEEE dla `pow`.
- **Czas tworzenia z list**, 2 mln elementów: listy liczb całkowitych bez zmian (ok. 112 ms). Listy liczb zmiennoprzecinkowych z typem całkowitym 115 → 612 ms,
  bo przechodzą przez tablicę obiektów. Przypadek rzadki, bez K.
- **`checkpoint`.** 3000 losowych programów na CPU i 2000 na GPU, w tym 2247 z wyjątkiem przy rekalkulacji: zagnieżdżenie do trzech poziomów, `gpu_scope`, `precision_scope`, `autocast`,
  `use_cpu`, `use_gpu`, `set_seed` i dropout w segmencie, przed nim i przed `backward`. Wyniki, gradienty, dalsze losowania i ustawienia są identyczne jak bez `checkpoint`.
  Na kodzie sprzed naprawy ta sama próba wykrywa różnice w 131 z 300 programów. Segment CPU nie tworzy kontekstu CUDA (`cuCtxGetCurrent` zwraca 3).
- **Literały zespolone.** 414 porównań typów i wartości na urządzenie, także dla zwykłych liczb, bez różnic. W 10 z nich PyTorch nie obsługuje działania (odejmowanie bool, porządek liczb zespolonych).
  `Tensor(1+2j, dtype="float64")` nadal zgłasza `TypeError`.

**Kontrola czułości na kopii poza repo**, 53 uszkodzenia. Wszystkie warianty z promptu T wykryły dotychczasowe testy. 32 przeszły niezauważone:
23 wykrywają nowe testy, a 9 nie zmienia zachowania (np. kolejność rejestratorów losowań, bo `checkpoint` wewnątrz forwardu innego `checkpoint` działa w `no_grad()`).

| Uszkodzenia niewykryte przez dotychczasowe testy | Dopisany test |
|---|---|
| Brak kontroli w `Parameter.data`, `Parameter.grad` i przy wczytywaniu wag lub gradientu | `test_parameter_rejects_complex_update` |
| Brak kontroli w `Tensor.load_state_dict` | `test_tracked_tensor_rejects_complex_state` |
| Pominięty gradient początkowy, pominięte liście albo graf urwany na zespolonym `astype` lub `to` | `test_backward_rejects_every_complex_path` |
| Kontrola dopiero przy odwiedzeniu węzła | `test_rejected_complex_pass_changes_no_gradient` |
| Zawsze complex64, zawsze complex128, pominięty `backend.DTYPE` albo typ tensora | `test_complex_literal_dtype_matches_torch` |
| Sprawdzane tylko maksimum listy, pominięte krotki, skalary NumPy w liście mieszanej | `test_integer_sequence_overflow` |
| Pusta lista, utrata precyzji int64 przez float64 | `test_integer_sequence_matches_torch` |
| `0 ** −1` lub `log(0)` liczone mimo wyzerowania wyniku | `test_power_at_zero_matches_torch_without_warnings` |
| Brak zera dla wykładnika 0 przy nieskończonym gradiencie | `test_power_zero_exponent_stops_infinite_gradient` |
| `slice` z pojedynczym indeksem GPU poza krotką | `test_slice_host_array_with_single_gpu_index` |
| Rejestrator losowań aktywny po wyjściu z segmentu | `test_checkpoint_stops_recording_after_forward` |

### F3.2N — naprawa przypadków brzegowych rdzenia

`f5166ef` zamyka K-099, K-109, K-220, K-221, K-313, K-350, K-420, K-422, K-424 i K-427. W testach usunięto wyłącznie 15 markerów
`xfail` (48 przypadków CPU i 15 GPU). Poziomy rdzenia pozostają L4. Wdrożono D-060, bez nowych decyzji, pytań, K lub Z.

- **Autograd.** Jawne ustawienie `requires_grad` przechodzi przez setter. Wyniki operacji w 48 miejscach dziedziczą flagę po rodzicach w `_record_backward`.
  Wspólna kontrola w `_backpropagate` obejmuje też graf z rekalkulacji. Dla x > 0 strata `abs(x * 1j)` wymaga sprzężenia pochodnej
  mnożenia przez i, bo i · (−i) = 1. Bez sprzężenia wychodziło i · i = −1.
- **Próby poza zestawem testów, CPU i GPU.** Z PyTorchem zgodziło się 120 porównań typów i wartości działań z `1j` (dla float16 wyrocznia
  w float32) oraz 120 losowych prób gradientów z ±∞ dla `relu`, `max` i `min` w float16 i float32. Sprawdzono potęgi przy zerze, odrzucanie
  zespolonych danych parametru i gradientu ze stanu oraz ścieżki przez `astype`, `to`, `concatenate` i `checkpoint`.
- **Losowania.** W 36 porównaniach z przebiegiem bez `checkpoint` wyniki, gradienty po dwóch przebiegach i dalsze losowania NumPy i CuPy
  były identyczne. Warianty obejmowały zagnieżdżenie, zmianę urządzenia i ziarna w segmencie oraz ziarno oczekujące lub już użyte przed `backward`.
  Osobna próba potwierdziła, że pusty zapis po wcześniejszym użyciu GPU pozostawia nowe ziarno w oczekiwaniu przy rekalkulacji CPU.
- K-423 i K-425 pozostają dla F3.2a i F3.2aN. K-419 i K-421 mają osobne zadania.

### F3.2 — testy przypadków brzegowych rdzenia

Dodano 77 przypadków w czterech istniejących plikach `tests/core/tensor/`. Bez zmian kodu biblioteki, poziomów L4, decyzji i pytań.
Na `dea099e` 14 nowych przypadków przechodzi, 63 mają ścisły `xfail`. Wszystkie dziewięć K z promptu potwierdzone. Nowy K-427 opisuje błąd przed K-109.

| Grupa | CPU | GPU | Problem |
|---|---|---|---|
| D-060, trzy sposoby włączenia gradientu, `Parameter`, wynik i węzeł pośredni, sześć operacji bez gradientu | 6 passed, 8 xfailed | — | K-109 |
| `ops.abs(x * 1j).sum().backward()` z literałem Pythona | 1 xfailed | — | K-427, potem K-109 |
| Zakresy skalarów i list, jawne rzutowanie tablic NumPy | 3 passed, 6 xfailed | — | K-220 |
| `slice` tablicy hosta z indeksem GPU w krotce (Tensor i CuPy) | — | 2 xfailed | K-221 |
| `visualize` ze wspólnym podgrafem w UTF-8, cp1250 i cp1252 | 1 passed, 2 xfailed | — | K-099 |
| Stałe potęgi, przybliżony GELU, gradient po wykładniku z broadcastingiem | 1 passed, 3 xfailed | — | K-313 |
| `relu`, `max`, `min` z ±∞ w float16 i float32 oraz remisy ze skończonym gradientem | 2 passed, 18 xfailed | — | K-350 |
| `checkpoint` i zmiany precyzji, AMP lub urządzenia w obie strony, także przy wyjątku | 8 xfailed | 4 xfailed | K-420 |
| Pierwsze użycie GPU w segmencie i kontrola dostępu do CUDA na CPU | 1 passed | 3 xfailed | K-422 |
| Ziarno zmieniane w segmencie i przed `backward`, także przy wyjątku | 2 xfailed | 6 xfailed | K-424 |

- Dla `uint8` PyTorch 2.15.0+cpu zgłasza `RuntimeError` przy 300, ale dla `-1`, `np.int64(-1)` i `[-1]` zwraca 255.
  Testy wymagają `OverflowError` według promptu i kontraktu skalarów Pythona z K-213. Dla tablic, także 0D, wyrocznią jest `astype`.
- K-350 bez remisów sprawdza `torch.max/min(dim=...)`, dla wszystkich osi po spłaszczeniu. Tylko skończone remisy używają `torch.amax/amin`.
- K-420 porównuje wynik i gradient dokładnie z PyTorchem. Dla AMP na CPU test podstawia dostępność GPU i stosuje jawne rzuty w wyroczni.
  K-422 i K-424 porównują losowania z przebiegiem bez `checkpoint`. Dla jedynek i mnożnika r pochodna sumy x·r jest równa wynikowi w przód.
  Po `set_seed(968)` rekalkulacja zostawia 71, także po wyjątku. Generator NumPy wraca na miejsce, ale CuPy może dostać złe ziarno albo zacząć od początku.

**Kontrola czułości poza repo.** Na kopii z próbnymi poprawkami `--runxfail` dało 77 passed na CPU i GPU.
W kopii zapis CuPy zaczynał się przy zastosowaniu oczekującego ziarna. Próby dotyczą wyłącznie badanych ścieżek.

| Uszkodzenie na kopii | Testy, które je wykryły (liczba porażek) |
|---|---|
| Kontrola zespolonych tylko w konstruktorze | `test_complex_tensor_rejects_grad_tracking` (2), `test_backward_rejects_complex_path` (2), `test_complex_scalar_in_real_loss` (1) |
| Brak promocji literału `1j` | `test_complex_scalar_in_real_loss` (1) |
| Kontrola zakresu tylko dla skalarów | `test_integer_constructor_overflow` (3), `test_uint8_rejects_negative_input` (1) |
| Wypisywanie `↳` w każdym kodowaniu | `test_visualize_shared_subgraph` (2) |
| Pominięcie urządzenia indeksu | `test_slice_host_array_with_gpu_index` (2) |
| Przywrócenie `log(x)` dla stałego wykładnika albo wyzerowanie gradientu po zmiennym | `test_negative_base_with_constant_exponent` (3), `test_broadcast_exponent_gradient` (1) |
| Mnożenie przez maskę osobno w `relu`, `max`, `min` | `test_infinite_upstream_gradient` (odpowiednio 2, 8, 8) |
| Pełny gradient dla każdego remisu | `test_finite_gradient_shared_between_tied_extrema` (2) |
| Odtworzone tylko urządzenie, pominięta tylko flaga `MIXED_PRECISION`, potem osobno brak powrotu do stanu sprzed rekalkulacji | `test_checkpoint_backend_scope` (8, 4, 12) |
| Zapis CuPy przy oczekującym ziarnie tylko dla jawnych argumentów GPU albo dodatkowe losowanie CuPy po odtworzeniu | `test_checkpoint_first_gpu_use` (3, 3) |
| Stosowanie ziarna GPU na wejściu do każdego segmentu | `test_checkpoint_cpu_keeps_gpu_seed_pending` (1) |
| Przywrócone tylko `SEED`, tylko `_CUPY_SEED_PENDING`, oba tylko po sukcesie albo dodatkowe losowanie NumPy | `test_checkpoint_segment_seed` (2, 8, 4, 8) |

### Przegląd F3.1N-C — F3.1 i F3.1N

Sprawdzono `f323e7f`, `3930b3f` i `353d800`. Opisy wyjaśniają cykl, koszt pamięci GPU i pochodną mnożenia przez losowy współczynnik.
Wyrocznie są niezależne (PyTorch, jawne rzuty dla AMP, maski z osobnego przebiegu generatora). Tolerancje z helpera wystarczają do porównań z PyTorchem,
losowania i gradienty AMP są sprawdzane dokładnie. W N usunięto 9 markerów i dodano `retain_graph=True` w jednym teście GPU (D-080).
Zmiany API odpowiadają promptom. Przegląd dodał 12 przypadków według D-076. Poziomy modułów bez zmian. Nowe problemy K-422–K-426 opisuje §6.

- CPU i GPU, po 120 losowych grafów z każdym z dwóch trybów (jeden przebieg lub dwa z zachowaniem grafu po pierwszym), razem 480.
  Rozgałęzienia, broadcasting, wspólne podgrafy, hooki, `detach`, `no_grad` i `stop_gradient` dały gradienty jak w PyTorchu.
  Przy wyłączonym `gc` wygasły wszystkie 23 032 obserwowane słabe referencje. Źródło użyte tylko przez `detach` nadal czeka na `gc` (K-421).
- Wyjątek hooka gradientu zwalnia graf. Gradienty wpisane wcześniej do innych liści pozostają jak w PyTorchu.
  Po błędzie hooka aktywacji przy rekalkulacji pozostaje cykl (K-425). W obu próbach wróciły ustawienia AMP, tryb gradientów i stan RNG.
- Zagnieżdżenie, dwa segmenty szeregowo lub równolegle oraz przełączenie `autocast` w segmencie z dropoutem dały takie same wyniki,
  gradienty i kolejne losowania jak bez `checkpoint` na obu urządzeniach, także przy powtórzeniu `backward`. Wyjątki dla ziaren opisują K-422 i K-424.
- Akumulacja w `Trainer` przeszła testy z PyTorchem. Na CPU i GPU `LinearRegression` odtworzył prostą, a wagi `LogisticRegression` po 8 krokach
  dla zwykłych danych zgadzają się z PyTorchem. Wyjątek od wniosku F3.1N o świeżym grafie w każdej iteracji opisuje K-426.
  `LRFinder` wykonał 5 kroków przed K-352. Konstruktor GAN blokuje K-231. Po podstawieniu w procesie czterech funkcji strat z `MODES`
  po 3 kroki `GAN.step` na tryb z dwoma krokami D, bez AMP, EMA i kary gradientowej, przeszły na CPU i GPU.
- MNIST GPU, 5 epok, partia 128, średnia po rozgrzewce w dwóch uruchomieniach 8,057 s i 5,931 s wobec 6,757 s w F2.9.
  W obu accuracy 97,90% jak w F2.9. Rozrzut nie pozwala potwierdzić zmiany szybkości.

**Kontrola czułości na kopii poza repo.** Każdy z sześciu wariantów z promptu T wykryły dotychczasowe testy.
Zwolnienie tylko `_prev` lub tylko `_backward` wykryły `test_backward_releases_intermediates`, `test_backward_releases_dense_activations` i
`test_retain_graph_accumulates_until_release`, pierwszy wariant też `test_backward_gpu_memory_plateaus` (6 i 5 porażek).
Ignorowanie `retain_graph` wykryły test akumulacji i `test_checkpoint_joins_gradient_contributions_before_hooks` (7),
brak błędu przy powtórzeniu — test akumulacji i `test_backward_rejects_released_graph` (4).
Brak przywrócenia RNG wykrył `test_checkpoint_preserves_rng` (3), utratę typu `test_checkpoint_replays_autocast` (2).
Pominięcie sprzątania prywatnego grafu wykrył `test_backward_releases_dense_activations` (1).

| Uszkodzenia niewykryte przez pierwotne 76 przypadków | Dopisany test |
|---|---|
| Sprawdzanie zwolnienia dopiero przy odwiedzeniu węzła | `test_released_branch_rejects_pass_before_hooks_or_gradients` |
| Sprzątanie tylko po sukcesie, osobno w grafie głównym i prywatnym | `test_gradient_hook_failure_releases_graph` |
| Brak zagnieżdżenia przy rekalkulacji, także przy pominięciu obu zmian licznika głębokości | `test_checkpoint_inner_autocast_preserves_loss_scaling` |
| Utrata ziarna ustawionego na CPU przed rekalkulacją GPU | `test_checkpoint_preserves_seed_set_on_cpu_before_backward` |
| Użycie pierwszego losowania bez pomijania inicjalizacji wag | `test_checkpoint_lazy_dense_replays_dropout_after_initialization` |
| Brak zapisu wewnętrznych losowań lub zużycie listy losowań w pierwszym przebiegu | `test_checkpoint_replays_two_dropout_masks_on_each_pass` |
| Pominięcie tasowania w miejscu | `test_checkpoint_replays_in_place_shuffle` |

### F3.1N — naprawa zwalniania grafu i checkpointingu

`3930b3f` zamyka K-106, K-253 i K-354. Usunięto 9 markerów xfail (32 przypadki na CPU i GPU). Za zgodą właściciela zmieniono jeden test (D-080).
Poziom rdzenia pozostaje L4.

| Pamięć GPU w użyciu, wyłączony `gc` | Przed | Po |
|---|---|---|
| 5 warstw `Dense` (4 × 1024), partia 512, float32, krok 1 → 10 | 90,3 → 595,6 MiB | stałe 50,2 MiB |
| To samo w `CheckpointBlock` | 74,2 → 579,8 MiB | stałe 34,1 MiB |
| `Trainer` z Adamem, krok 1 → 8 | 0,5 → 30,8 MiB | 3,1 MiB od drugiego kroku |

- **Podwójne przejścia.** `nn/gans`, `lr_finder`, `ml`, `train` i `examples` zawsze wołają `backward` na świeżym grafie, więc te pliki się nie zmieniły.
  Uruchomiono na CPU i GPU `LogisticRegression`, `Trainer` oraz `GAN.step` bez AMP z czterema funkcjami strat podanymi wprost, bo `GANLoss` nie powstaje (K-231). `LRFinder` przechodzi całą pętlę i pada dopiero na K-352.
- **Stan generatora CuPy (Z-064).** cuRAND nie udostępnia stanu. Para (ziarno, przesunięcie) też nie wystarcza: losowania float64 i normalne przesuwają
  4096 podciągów nierówno (po `rand(10)` skok o 8192 wypada na pozycji 4095). Na czas segmentu generator zastępuje pośrednik, który zapisuje wylosowane wartości
  w pamięci hosta i je powtarza. Koszt to 8 B na element maski dropout i ok. 95 ms na segment z maską o 8,4 mln elementów (GTX 1060).
- **Próby poza repo** (CPU i GPU): 300 losowych grafów zgodnych z PyTorchem, z `retain_graph` i bez, po których wszystkie wyniki pośrednie znikają bez `gc`.
  Zagnieżdżone i sąsiednie segmenty z dropoutem dają te same gradienty i ten sam stan generatorów co bez `checkpoint`. Wyjątek w hooku zwalnia graf
  i przywraca generatory oraz `autocast`. Powtórzono losowania 45 funkcji `cupy.random`, w tym `shuffle`. `checkpoint` na CPU nie uruchamia CUDA.
- **MNIST** (`examples/01_mlp_mnist.py`, 3 epoki), czas epoki przed → po: GPU 5,91 → 5,78 s, CPU 3,30 → 3,49 s. Accuracy bez zmian (97,20% i 97,28%).
- **Koszt na CPU.** Krok MLP (784 → 256 → 10, partia 128) trwa 3,0–4,0 ms zamiast 2,8 ms. Samo zwalnianie to ok. 0,16 ms. Resztę traci forward, którego kod się nie zmienił:
  tablice zwalniane od razu wracają do Windows, więc liczba błędów stron na krok rośnie z 380 do 570–870. Na GPU działa pula CuPy i różnicy nie widać.
- **Bez testów w repo, do rozważenia w F3.1N-C:** odrzucony przebieg nie zmienia gradientów ani nie woła hooków; wyjątek w hooku zwalnia graf;
  rekalkulacja nie zmienia `amp.STATE.active`; ziarno ustawione na CPU między forwardem i `backward` nie ginie; leniwe wagi w segmencie na GPU.

### F3.1 — testy zwalniania grafu i checkpointingu

Dodano 28 przypadków. Pięć istniejących wariantów testu hooków zachowuje graf przy pierwszym przebiegu.
W dwóch plikach łącznie 44 passed i 32 ścisłe xfail (stan przed F3.1N). Poziom rdzenia pozostaje L4. Bez nowych K, decyzji i pytań.

| Grupa | CPU | GPU | Problem |
|---|---|---|---|
| `weakref` bez GC, ponowne przejście, wspólne straty, `retain_graph`, liść i pięć wariantów hooków | 1 passed (liść), 13 xfailed | 1 xfailed (pula CuPy) | K-354 |
| `Dropout`, `ops.dropout`, `xp.random`, jawne `preserve_rng_state=True/False` | 5 xfailed | 5 xfailed | K-106 |
| `autocast` tylko w przód lub tylko wstecz, jawny typ i zagnieżdżone wyłączenie | 4 xfailed | 4 xfailed | K-253 |

- K-354. Dwie warstwy Dense na GPU, wyłączony GC, pula CuPy po kroku 3 i 20 wynosiła odpowiednio 23 040 i 127 488 B.
  Samo sprzątanie w `Tensor.backward` pozostawia cykle w grafie budowanym przez `checkpoint`. Rekalkulacja woła
  `_backpropagate` bezpośrednio. Trzeba zwolnić też ten graf, zatrzymując się na wejściach segmentu.
- Wyrocznią jest PyTorch z `use_reentrant=False`. Mnożniki losowe odtwarza niezależnie ten sam backend z ustalonym ziarnem.
  Dla AMP na CPU test podstawia dostępność GPU, żeby uruchomić politykę rzutowania na NumPy. Na GPU używa rzeczywistej dostępności.
- Kopia poza repo z próbnymi poprawkami, oba pliki z CPU i GPU oraz `--runxfail` — 76 passed.
  Na CPU próba przywracała stan NumPy. Dla CuPy w próbie zapisano i powtórzono próbki `random_sample` użyte przez segment.
  To sprawdza asercje testów. Ogólne odtwarzanie stanu na GPU pozostaje do rozwiązania w F3.1N.

| Uszkodzenie na kopii | Testy, które je wykryły |
|---|---|
| Zwolnienie tylko `_prev` albo tylko `_backward` (dwie próby) | `test_backward_releases_intermediates` i `test_backward_releases_dense_activations` (po 4 porażki) |
| Ignorowanie `retain_graph=True` | `test_retain_graph_accumulates_until_release` i `test_checkpoint_joins_gradient_contributions_before_hooks` (7) |
| Cichy powrót ze zwolnionego grafu | `test_backward_rejects_released_graph` i `test_retain_graph_accumulates_until_release` (4) |
| Odtworzenie RNG bez przywrócenia stanu sprzed rekalkulacji | `test_checkpoint_preserves_rng` (3 na CPU, różne losowania po `backward`) |
| Odtworzenie tylko `enabled` | `test_checkpoint_replays_autocast` (wariant `override` na CPU i GPU) |
| Zwolnienie tylko grafu zewnętrznego | `test_backward_releases_dense_activations[checkpoint-block]` (1) |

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
| M2 | Mała CNN na CIFAR-10 ≥ 70% test accuracy (GPU) | ✓ F3.6, 8 epok, bez AMP / z AMP. GTX 1060 (`fb6ee9b`) 82,39% / 81,91%. RTX 4090, RunPod (`b1a9a7e (clean)`) 81,98% / 81,93%. Potwierdzony w F3.27 (RTX 4090, RunPod, `a82dff3 (clean)`): 82,42% / 81,77% |
| M3 | Mały GPT na poziomie znaków generuje sensowny tekst (np. Tiny Shakespeare) | ✓ F3.13, Tiny Shakespeare, strata 1,517552 bez AMP i 1,527485 z AMP (RTX 4090, RunPod, `15eaec5 + uncommitted changes`, zacommitowane jako `7dd7901`). Potwierdzony w F3.14, próbki uznane za sensowne (D-093). Potwierdzony w F3.27 (RTX 4090, RunPod, `a82dff3 (clean)`): 1,522509 / 1,516683 |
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
| Backend CPU/GPU, config | `core/backend/` | Rdzeń | L4 | L4 | Pomocniki, konteksty, CLI, stan generatorów i wycofanie zmian po błędach sprawdzone na CPU/GPU. Po `use_gpu()` predykcja, gradient i krok SGD w float32 zgadzają się z CPU. Wynik CPU potwierdzony w PyTorchu. Strażnik K-004 przechodzi. F3.2N potwierdziło obsługę oczekującego ziarna w `checkpoint` na CPU i GPU. |
| Tensor, Parameter, autograd | `core/tensor/tensor.py`, `parameter.py`, `utils.py` | Rdzeń | L4 | L4 | Gradienty, hooki, kopie, maski i promocja typów sprawdzone na CPU. Transfery z gradientem i `checkpoint` zgodne z PyTorchem, także na CuPy. Sprawdzono wczytywanie danych i gradientów między urządzeniami oraz narzędzia konwolucji i interpolacji grupy C. F1.7dN potwierdza zwalnianie wyników pośrednich w `checkpoint` (K-195). Sprawdzono rzeczywisty brak pamięci w puli CuPy i ponowienia po `MemoryError` (K-194). F3.1N potwierdziło zwalnianie grafu po `backward` oraz odtwarzanie losowań i `autocast` w `checkpoint` na CPU i GPU. F3.2N zamknęło K-099, K-109, K-220, K-221, K-420, K-422, K-424 i K-427. F3.2aN zamknęło K-423, K-425, K-428, K-430 i K-431. F3.9N zamknęło K-419. F3.14b zamknęło K-421 w rdzeniu (D-091). F3.26N zamknęło K-015. `Parameter.to_compute` normalizuje wagę przed rzutowaniem w `autocast`. F2.7N potwierdziło D-062 (K-252). |
| Operacje (114 funkcji) | `core/tensor/ops.py` | Rdzeń | L4 | L4 | Grupy A–D przechodzą przypadki z rejestru na CPU i GPU, w tym hooki, krańce sigmoidu i zakres etykiet. Grupa C obejmuje ścieżki awaryjnego przetwarzania kolumn z F1.7c, a grupa A granice `clip` z F1.7e. Grupa B przechodzi przypadki brzegowe `logsumexp`, powtórzonych zapisów `scatter` i gradientów `concatenate(axis=None)`. Testy A–D działają po przełączeniu w jednym procesie. 469 przypadków float32 sprawdza urządzenie wyników i gradientów przy przeciwnym ustawieniu backendu. F3.2N zamknęło K-109, K-221, K-313 i K-350, a F3.2aN K-429. F3.14b potwierdziło zwalnianie grafu bez `backward` dla wszystkich 89 operacji z gradientem. |
| Mixed precision | `amp/` | Rdzeń | L4 | L4 | D-058 wdrożona. Redukcje i straty zachowują typ mastera. Potwierdzono gradienty na CPU i GPU, na CPU również wspólną skalę dwóch modeli względem `torch.amp.GradScaler`. F1.10b pokrywa akumulację, przerwanie iteracji, zwalnianie modeli oraz stan skalera. F2.7N potwierdziło integrację z `Trainer`, w tym odskalowanie przed clippingiem i aktualizację skali po odrzuceniu kroku. |
| Module, kontenery, Stateful | `nn/*.py`, `nn/layers/base_layer.py`, `core/stateful.py` | Rdzeń | L4 | L2 | Zgodność forwardu i gradientów `Sequential` z PyTorchem. F2.1N potwierdziło przejście po drzewie, unikatowe parametry, inspekcję, niezależne kopie stanu i wczytanie leniwych wag przed pierwszym forwardem. Sprawdzono wczytanie stanu CPU ↔ GPU i zachowanie cykli oraz współdzielenia przez `Stateful.to`. F2.1a pokrywa kopie zwykłych tablic, ponowny zapis stanu odłożonego, tryby po `summary`, liczniki i krotki. F2.1aN potwierdza gradienty po `summary`, inspekcję dzieci warstw, `SharedBlock` dla zwykłego `Module`, przejście po zagnieżdżonych sekwencjach i walidację ich długości przy wczytywaniu stanu. F2.5N potwierdziło czyszczenie gradientu przez `Module.zero_grad` (K-095). Otwarte K-304 (F7), K-302, K-305, K-328, K-447, K-471 i K-592 (F4.1, D-123). |
| Aktywacje, inicjalizacje | `nn/activations/`, `nn/initializations/` | Rdzeń | L4 | L4 | F2.2N potwierdziło wartości i gradienty aktywacji oraz rozkłady i ortogonalność wag na CPU i w przypadkach GPU z F2.2. F2.2a sprawdza flagę `uniform`, losowość `Orthogonal` i domyślny bias. F2.2aN potwierdziło pojedyncze wywołanie hooków na wyniku końcowym, zachowanie float32 przy skalowaniu wag i działanie `leaky_relu` na CPU przy aktywnym GPU. F3.3N potwierdziło inicjalizację `Conv1D`–`Conv3D`, F3.7N konwolucji transponowanych. F3.9 i F3.15 potwierdziły obsługę auto w embeddingach i ConvLSTM. F3.15N potwierdziło fan wejść komórek RNN, LSTM i GRU. F3.2N potwierdziło gradient przybliżonego GELU po naprawie `power` (K-313). |
| Warstwy | `nn/layers/` | Rdzeń | L4 | L5 (`Conv2D`, `BatchNorm2D`, `ReLU`, `MaxPool2D`, `GlobalAveragePool2D`, `Dense` w przykładzie F3.6 oraz `Embedding` i `LayerNorm` w F3.13), L4 (pozostałe podstawowe, `Conv1D`–`Conv3D`, `Conv1DTranspose`–`Conv3DTranspose`, `DepthwiseSeparableConv2DTranspose`, pooling, BatchNorm1D–3D, GroupNorm, InstanceNorm i RMSNorm, PositionalEncoding, ClassEncoding, PatchEmbedding, ConvPatchEmbedding, PatchMerging, CheckpointBlock, ConvLSTMCell, ConvLSTM, RNNCell, LSTMCell, GRUCell, RNN, LSTM, GRU i SpectralNorm), L2 (Reshape, LeakyReLU, Concat, LambdaLayer, DropPath), L0 (pozostałe) | F3.22a potwierdziło oznaczenia wektorów LayerNorm i RMSNorm (D-114). F2.3N potwierdziło na CPU i GPU wartości oraz gradienty `Dense`, `Dropout`, `Flatten`, `Activation`, `ReLU` i `Identity` w przypadkach opisanych w docs/archive/F2.md. `Dense` z `tanh`, `he` i bez biasu przechodzi wznowienie treningu z Adamem i krok SGD po zmianie urządzenia. Przegląd F2.3N-C potwierdził te wyniki. F2.3a potwierdziło inicjalizację `auto`, skalę i normalizację przy transpozycji wag, metadane kształtu oraz `Dense` i `Dropout` na GPU w `autocast`. F2.3aN zamknęło K-325–K-327. Nadmiarowy klucz odłożonego stanu opisuje K-328. F3.3N potwierdziło wyniki i gradienty `Conv1D`–`Conv3D` na CPU i GPU, a dla `Conv2D` również trening na jednej partii i `autocast`. F3.4 potwierdziło wyniki i gradienty trzech warstw poolingu na CPU i GPU. F3.5N potwierdziło BatchNorm1D–3D na CPU i GPU, w tym statystyki bieżące i gradienty. Przegląd F3.5N-C potwierdził 50 kroków treningu zgodnych z PyTorchem i akumulację w `Trainer`. F3.7N potwierdziło wyniki i gradienty Transpose oraz warstwy separowalnej na CPU i GPU. F3.8N potwierdziło wartości i gradienty czterech normalizacji na CPU i GPU, w tym autocast, oraz poprawki BatchNorm (K-438–K-441). Przegląd F3.8N-C potwierdził 600 losowych konfiguracji z PyTorchem i trening BatchNorm po zmianie urządzenia i typu. F3.8a potwierdziło na GPU poprawność normalizacji przy małych i dużych wariancjach w `autocast` oraz na CPU kontrolę rozmiarów cech i kanałów (K-446, K-448). Przegląd F3.8a-C potwierdził na GPU 462 konfiguracje skali i liczby wartości oraz trening z `autocast` bez pomijanych kroków. F3.9 potwierdziło dodatkowo CheckpointBlock z gotowymi wagami na CPU i GPU. F3.9N potwierdziło też pierwszy krok z leniwymi wagami oraz embeddingi. F3.11N sprawdziło gradient paddingu przy wiązaniu wag na CPU i GPU. F3.14a potwierdziło rozgrzewkę kontenerów, kontrakt Reshape i walidację PatchMerging. Przegląd F3.14a-C znalazł regresję rozgrzewki dla bloku z samą leniwą MHA (K-473, naprawione w F3.14d). F3.15N potwierdziło wyniki i gradienty warstw rekurencyjnych, w tym w autocast na GPU, oraz trening LSTM i GRU na CPU. Przegląd F3.15N-C potwierdził 20 kroków i 20 kroków Adama wobec torch na CPU i GPU. F3.15a zamknęło K-477–K-479 (stan poza checkpointem, kontrola kształtu i jedna kopia wag na sekwencję w RNN, LSTM i GRU). Przegląd F3.15a-C potwierdził spadek pamięci grafu LSTM 256 → 256 z 2,38 do 0,31 MB na krok i zgodność z torch po 20 krokach Adama na CPU i GPU. F3.26N sprawdza parę (h, c) i kształty obu stanów LSTM (K-480). Wrapper SpectralNorm wywołuje Dense i Conv2D raz, także przy leniwej inicjalizacji. Wynik, gradienty i pięć kroków SGD zgodne z torch na CPU i GPU, także w `autocast` na GPU (K-400, D-007). F3.26a potwierdza inicjalizację wrappera także w CheckpointBlock, zgodność z `set_param` oraz komunikaty o błędnym stanie LSTM. Większość dziś nie powstaje lub nie przechodzi forwardu, a wartości po odsłonięciu opisuje „Punkt kontrolny F2.9”. Notatka z F1.11, że `AveragePool2D` działa, dotyczyła tylko kształtu. Wartości naprawiono w F3.4 (K-357). `conv2d.py` i `conv2d_transpose.py` usunięto zgodnie z D-006. |
| Funkcje strat | `nn/loss/` | Rdzeń | L4 | L2 poza `YOLOLoss` (L0) | F2.4–F2.4N potwierdziły wartości i gradienty `CrossEntropy`, `MeanSquaredError` i obu strat binarnych na CPU, w tym dla predykcji `(N, 1)` i celów `(N,)` w obu stratach binarnych. Zaktualizowano docstringi czterech klas. `YOLOLoss` zależy od `train/models/detection/utils.py` (F7). F3.16 potwierdziło pozostałe straty i eksport `IoU`. Przegląd F3.16-C potwierdził losowe wejścia względem torch na CPU (float64) i GTX 1060 (float16 w `autocast`), także skrajne logity. F3.25 potwierdza wartości domyślne i dopuszczalne zera. F3.25N zamyka K-482 według D-100. |
| Optymalizatory (23) | `nn/optim/optimizers/` | Rdzeń | L4 | L4 | F3.22a zamyka K-543–K-545 (D-114 i D-115). Przegląd F3.22a-C potwierdził Ranger21 i Muona na parametrach `LayerNorm` i `RMSNorm` oraz Shampoo z osiami długości 1 przez 50 losowych kroków względem wektorów torch i niezależnego Shampoo, na CPU i GTX 1060. Przegląd F3.22N-C potwierdził AdaFactor, Sophię, Shampoo i Muona przez 50 losowych kroków względem torch.optim i niezależnych wzorów oraz Ranger21 na 27 biasach i skalach względem kodu autorów na wektorach, na CPU i GTX 1060 (przed naprawą K-543 i K-544). F3.22N potwierdziło cztery ostatnie klasy i obsługę wektorów D-111 w Ranger21 i Muonie. F3.21a potwierdziło jednostki wag i zamianę EMA po zero_grad. Przegląd F3.21a-C potwierdził jednostki Ranger21 przez 50 losowych kroków względem kodu autorów w układzie torch na CPU i GTX 1060. Przegląd F3.21N-C potwierdził siedem klas F3.21 oraz AdaBound i LAMB przez 50 losowych kroków względem kodu autorów na CPU i GTX 1060. F3.21N potwierdziło 6 kroków CPU i 5 GPU dla siedmiu klas oraz poprawki D-108 i D-109. F3.20N potwierdziło osiem klas względem wyroczni przez 6 kroków CPU i 5 GPU, w tym zanik, delegowanie i pomijanie gradientów na CPU. F2.5–F2.5N potwierdziły pięć kroków `SGD`, `SGDMomentum`, `Adam` i `AdamW` względem PyTorcha na CPU i GPU, priorytet ustawień, kolejność zaniku oraz korekcję momentów po opóźnionym gradiencie. `Adam` przechodzi też test kontynuacji treningu po przeniesieniu stanu na GPU. Przegląd F2.5N-C potwierdził te wyniki przez 50 losowych kroków. F2.5a potwierdziło zanik `AdamW` na CPU i GPU oraz zanik po zmianie efektywnego kroku na CPU. F2.5aN potwierdziło zachowanie ustawień warstwy przy delegowaniu w czterech podstawowych klasach (K-332) i zgłaszanie braku licznika w stanie `Adam` i `AdamW` (K-334). F3.22N zamyka K-271, K-288 i K-332 dla wszystkich klas. Zapis i odczyt stanu to K-272 (F4.3, D-123). |
| Schedulery (22), LR finder | `nn/optim/schedulers/`, `lr_finder/` | Zostaje | L2 | L2 | F3.24a potwierdza D-118, wznowienie obu celów i obsługę pierwszego NaN, przegląd F3.24a-C także LR w `Trainer` dla W 0–3 z ReduceLROnPlateau, AdaS i CosineAnnealing, przerwanie wyjątkiem i stary zapis bez `best`. F3.23N i F3.24N potwierdzają wzory i wznowienie, w tym zagnieżdżony harmonogram i metryki NumPy. LRFinder ma testy siatki, EMA, progów, przywracania stanu oraz AMP na GPU. Ogólny zapis stanu optymalizatorów (K-272) pozostaje w F4. |
| Regularyzatory | `nn/regularizers/` | Zostaje | L2 | L2 dla kar wag i InformationBottleneck | F3.25–F3.25N potwierdzają wartości i gradienty kar wag i KL, MaxNorm po kroku, kompozycje i stan SharpnessAware. F3.25a potwierdza jednostki Dense i Conv na CPU, zmianę CPU → GPU oraz wywołania na modelu w autocast (K-567–K-569, D-120). Przegląd F3.25a-C potwierdził kary i MaxNorm na `Conv1D`–`Conv3D`, transponowanych i `Dense` (groups 1, 2, 4) z torch na CPU i GTX 1060 oraz trening 10 kroków z Conv2D. F3.25b potwierdza zmianę dtype, KL z wyjść float16, jednostkę wektora i bezpośrednie loss w autocast (D-121). Zapis składowych kar złożonych wymaga osobnego zadania (K-574). Jacobian, HessianTrace i różniczkowanie SharpnessAware zamrożone (D-008). K-574 w F4.2. K-398 w F4.9 (D-127), `Contractive` do F8. |
| Reparametryzacje wag | `nn/normalization/` | Zostaje | L2 | L4 | F3.26N (`9c27d51`). WeightNorm i SpectralNorm zgodne z PyTorchem dla obu układów Dense i grupowego Conv2D. Pięć kroków SGD na CPU i GPU, także `autocast` na GPU. Gradient W/σ potwierdzony różnicami centralnymi, σ splotu przez SVD. Sprawdzono stan i gradienty między urządzeniami. Przegląd F3.26N-C: 20 kroków SGD na losowych `Dense` i `Conv1D`–`Conv3D` z grupami, z zanikiem i dwoma forwardami w grafie, zgodne z torch na CPU i GTX 1060 w układzie kontraktu. F3.26a (D-122) potwierdza jednostki Dense i splotów 1D–3D w obu kierunkach z 1 i 2 grupami oraz grupowego Conv2D w float32 na GPU. |
| ResBlocki | `nn/resblocks/` | Zostaje | L3 | L2/L4, Basic także L3 | F3.17N (`5257bef`), sześć bloków zgodnych z PyTorchem na CPU i GPU, dwa Basic przeuczają partię na CPU. Przegląd F3.17N-C potwierdził 10 kroków SGD w treningu i ewaluacji (CPU, GTX 1060), liczbę parametrów Basic i Bottleneck względem torchvision (bez biasów konwolucji) i wczytanie stanu w `Sequential`. F3.17a zamknęło K-484–K-489 (D-101), sprawdzono też liczby parametrów dziewięciu bloków i obu ResNetów. Przegląd F3.17a-C: 10 kroków SGD w treningu i ewaluacji (CPU, GTX 1060), całe ResNet-18, ResNet-50 i ResNeXt-50 32×4d z bloków zgodne z torchvision. Otwarte drobne K-494. |
| Inception, DeepSupervision | `nn/inception/`, `nn/deepsupervision/` | Zostaje | L3 | L2/L4, V1 i DeepSupervision także L3 | F3.18N. Forward i gradienty jak w torch na CPU i GPU, przeuczenie partii na CPU. F3.18a (D-102) potwierdza gradienty z expand, stan, liczbę parametrów i typ straty po zmianie urządzenia. |
| Transformer, attention | `nn/transformer/` | Zostaje | L3 | L5 (`Transformer` w trybie decoder-only, F3.13), L4 (kernele F3.10 i `MultiHeadAttention`), L4 (FeedForward, EncoderBlock, DecoderBlock, maski sekwencji i pozostałe tryby Transformer), L4 (ViT, SwinBlock, SwinTransformer i WindowAttention), L0 (pozostałe) | F3.10N potwierdziło działanie na CPU i GPU, w tym GQA, cache i tryby pozycji. Przegląd F3.10N-C potwierdził 700 losowych konfiguracji MHA z referencją torch (CPU, GPU, `autocast`), 3600 kroków dekodowania z cache i brak przecieku przyszłości także w float16. F3.11N potwierdziło trzy warianty modelu z PyTorchem i dekoder GPU w `autocast`. F3.14a zamknęło K-465, K-467 i K-468. Przegląd F3.14a-C potwierdził to w 1500 konfiguracjach kernela i 500 MHA w `autocast` na GTX 1060 oraz w 60 konfiguracjach trybu relative z cache i uwagą krzyżową na CPU i GPU. F3.14d potwierdziło zakres tabel i odtworzenie stanu w trybie relative (D-095). F3.19 potwierdziło indeks pozycji względnych. F3.19N potwierdziło ViT i Swin z PyTorchem na CPU i GPU, w tym gradienty, wczytanie stanu i autocast. Przegląd F3.19N-C potwierdził Swin z oknem 4 i dwoma etapami wobec niezależnej referencji (także H ≠ W) i maskę w 256 przypadkach. F3.19a potwierdziło regułę przesunięcia na siatkach 4×4 i 4×8, walidację siatek, rozmiary ViT zależne od trybu pozycji i skalę odchyleń względnych (D-105). Pozostaje brak `__init__.py` w `transformer/utils/`. |
| GAN | `nn/gans/` | Zostaje | L3 | L2 (`GANLoss`), L0 (GAN) | `sample_noise` używa aktualnego typu wag przy włączonym i wyłączonym AMP (L1 dla tego pomocnika). K-255 dotyczy kar gradientowych, K-256 zwracanych strat (F7). F3.16 potwierdziło cztery tryby D i G. |
| Trainer | `train/trainer.py` | Rdzeń | L3 | L3 | F3.18N potwierdziło wspólne kroki SGD i harmonogramy głowic na CPU. F3.13 potwierdziło trening GPT i walidację po spłaszczeniu osi partii i czasu. F2.7N potwierdziło zgodność z PyTorchem, historię, akumulację, obsługę NaN/inf i walidację. Model przeucza jedną partię na CPU i na GPU z AMP i bez AMP. F2.8 potwierdziło zbieżność na pełnym MNIST we wszystkich trzech wariantach (M1). F2.8a potwierdziło ponowienie po przerwaniu na CPU i GPU z AMP oraz odrzucanie pustych epok. F3.6 potwierdziło zbieżność CNN na CIFAR-10 na GPU z AMP i bez AMP. F3.24N potwierdza D-075 z akumulacją, odrzucaniem i wznowieniem treningu, przegląd F3.24N-C także losowe konfiguracje, AMP z odrzuceniami i przerwanie wyjątkiem. F3.24a potwierdza LR i wagi z rozgrzewką i metryką w dwóch kolejnych train(). Otwarte K-286 (callbacki, F4.4, D-124). Zapis i wznowienie: F4.3. Metryki w `Trainer`: F4.7. |
| Callbacki, metryki, grad processor, scheduler manager, freeze manager | `train/callbacks/`, `metrics/`, `gradient_processor/`, `scheduler_manager/`, `freezemanager/`, `utils/` | Zostaje | L2 | L2 częściowo | F3.24N potwierdza obsługę step, batch i metryk przez SchedulerManager (L2). F2.6b rozszerza testy GradientProcessor i accuracy (K-341–K-345). F2.6aN potwierdza GradientProcessor, rejestrację i wywołania SchedulerManager na atrapach oraz accuracy. Pozostałe L0. Sonda F3.27: callbacki K-286 i K-589 (F4.4), metryki K-023 i K-581–K-587, K-593 (F4.5, F4.6), FreezeManager K-590 i K-591 (F4.8). |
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
| Klasyczne ML | `ml/` (10 podpakietów) | Zostaje | L2 | L0 | `Normalizer` zgodny ze scikit-learn dla `l1`, `l2` i `max`. Akumulacja wierszy z powtórzonymi indeksami sprawdzona na CPU i GPU. Otwarte w F5: K-224 i K-426 (powtórne użycie grafu cech przez `LogisticRegression.fit`). |
| Tokenizery | `tokenizer/` | Zostaje | L2 | L2 | Scalenia BPE i prawdopodobieństwa Unigram potwierdzone obliczeniami ręcznymi. Sprawdzono segmentację, zapis i odczyt, oba silniki regex oraz białe znaki w cyklu encode/decode (F3.12). |
| Logi, serializacja, pasek postępu | `utils/` | Zostaje | L2 | L2 częściowo | F2.6aN potwierdza History (CSV i JSON na CPU i GPU) oraz bar dla znanej i nieznanej długości. Serializacja konfiguracji L1, otwarte K-234 i K-588 (F4.2). |
| Kwantyzacja | `quantization/` | **Zamrożony** | — | L0 | D-009, K-021, K-198, K-475 |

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
| D-065 | 2026-12-13 | **Cykle w `state_dict()`** (K-302, Z-052). Odwołanie do modułu, który jest właśnie zapisywany (np. `child.parent`), jest pomijane zamiast kończyć się `RecursionError`. Nic nie przepada, bo stan tego modułu jest już w wyniku, a `load_state_dict` zostawia brakujący atrybut bez zmian. Moduł współdzielony bez cyklu nadal zapisuje się pod każdą ścieżką. To świadoma różnica: PyTorch zgłasza tu `RecursionError`. Tak samo cykle obsługują już `parameters()`, `repr` i `Stateful.to()`. Wdrożenie: F4. |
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
| D-123 | 2026-12-20 | **Zapis i odczyt stanu** (odpowiedź na Q-39, punkt kontrolny F3, K-272, K-447, K-471, K-592). (1) `Module.load_state_dict(state, strict=True)`: brakujące i nadmiarowe klucze parametrów, buforów, pól ustawień i wpisów kontenerów dają `KeyError` z pełnymi ścieżkami wszystkich różnic, jak `strict=True` w PyTorchu. Brak pola ustawień (`training`, `lr_scale`, `frozen` i inne z `_state_fields`) zostawia wartość bieżącą bez błędu. `strict=False` wczytuje część wspólną. Oba tryby zwracają `(missing_keys, unexpected_keys)` ze ścieżkami z kropkami. Niezgodny kształt zawsze daje `ValueError` z nazwą parametru i oboma kształtami, także dla stanu odłożonego do leniwej inicjalizacji (sprawdzany przy niej). Kontrola całego stanu poprzedza zapis, więc błąd nie zmienia modelu. `_type` innej klasy to błąd. Moduł współdzielony zapisuje się pod każdą ścieżką (D-065), a różne kopie przy odczycie dają `ValueError` z obiema ścieżkami. (2) Plik: jeden `.npz` bez pickle (odczyt z `allow_pickle=False`). Tablice leżą pod ścieżkami z kropkami, a struktura i skalary jako JSON w tym samym pliku. Tablice są zapisywane z CPU z zachowaniem typu (także zespolonego), a odczyt przenosi je na urządzenie obiektu docelowego. Odrzucony wariant: pickle jak `torch.save` (wykonuje kod przy odczycie, a `Tensor` z lambdą się nie pikluje). (3) Stan optymalizatora ma klucze z `named_parameters()` modelu, więc wczytuje się do nowego modelu i nowego optymalizatora. Sygnatury zapisu i odczytu, `Trainer.state_dict` i sposób przekazania nazw do optymalizatora ustala etap P zadania F4.3. Wdrożenie: F4.1–F4.3. |
| D-124 | 2026-12-20 | **Protokół callbacków** (odpowiedź na Q-40, K-286, K-589). Klasa bazowa `Callback` (`train/callbacks/callback.py`) ma puste metody `on_train_start`, `on_epoch_start`, `on_batch_start`, `on_batch_end`, `on_epoch_end` i `on_train_end` o sygnaturze hooków `(trainer, **logs)`. `Trainer` woła hooki z `register_hook` i callbacki w tych samych miejscach, z tymi samymi argumentami, najpierw hooki. Zdarzenia `on_train_start` i `on_train_end` dostają też hooki. `on_epoch_end` dostaje rekord epoki z historii (`epoch`, `loss`, `acc`, `val_loss`, `val_acc`, `lr` i inne), a `on_batch_end` `epoch`, `batch`, `loss` i `acc`. Zatrzymanie: callback ustawia `trainer.stop_training = True`, a `Trainer` sprawdza flagę po `on_epoch_end` i kończy `train()` jak po ostatniej epoce (z `on_train_end`). `train()` zeruje flagę na starcie. `EarlyStopping`: poprawa to wynik lepszy od najlepszego o więcej niż `min_delta`, zatrzymanie po `patience` epokach bez poprawy (jak w Keras). Najlepszy stan to kopia `model.state_dict()` w pamięci, a `restore_best_weights=True` wczytuje ją w `on_train_end`, także bez zatrzymania. Brak metryki daje ostrzeżenie i brak zatrzymania. `ModelCheckpoint` zapisuje funkcją z F4.3: przy `save_best_only=True` tylko przy poprawie, inaczej co `period` epok. Brak metryki przy `save_best_only` daje ostrzeżenie i brak zapisu. `gradient_check(model, X, y, loss_fn, epsilon=1e-5, tolerance=1e-7, num_checks=10)` sprawdza losowe elementy parametrów z `named_parameters()` różnicami centralnymi na wagach głównych, zwraca `True` albo `False` i przywraca wagi, gradienty i tryb modelu. Odrzucony wariant: konwencja Keras (`on_epoch_begin(epoch, logs)`, `self.model`) obok hooków. To zmiana publicznego API klas, które dziś nie działają z `Trainer`. Wdrożenie: F4.4. |
| D-125 | 2026-12-20 | **Kontrakt metryk** (odpowiedź na Q-41, K-581–K-584). `BaseMetric.__init__` woła `reset()`. `update(preds, targets)` zbiera statystyki wystarczające (liczniki TP, FP i FN na klasę, sumy błędów i liczbę próbek, a dla metryk rankingowych wyniki i etykiety), więc `value()` po wielu `update()` równa się metryce na połączonych danych, jak `sklearn.metrics` na całości, a nie średniej partii. `compute` i `__call__` liczą jedną partię bez zmiany stanu. Wejścia: `Tensor` albo tablica NumPy lub CuPy, CPU i GPU (`backend.get_array_module`). Klasyfikacja: etykiety całkowite `(N,)`, wyniki lub prawdopodobieństwa `(N, C)` przez argmax, binarne `(N,)` i `(N, 1)` z progiem `threshold`, multilabel `(N, C)` z celami `(N, C)` (jak dziś). Liczba klas wynika z szerokości wyników albo z największej etykiety we wszystkich partiach. Wyniki to liczby Pythona, a wartości klas to `numpy.ndarray` na CPU. Krotka `(micro, macro, weighted, per_class)` zostaje, a każda wartość odpowiada `average` = micro, macro, weighted i None w sklearn (F1 macro to średnia F1 klas). Dzielenie przez zero daje 0,0 bez ostrzeżenia (`zero_division=0`). Metryki tekstowe przyjmują tokeny dowolnego typu hashowalnego oraz tablice i `Tensor` liczb całkowitych. Wdrożenie: F4.5–F4.7. |
| D-126 | 2026-12-20 | **Zamrażanie** (odpowiedź na Q-42, K-590, K-591, backlog „`requires_grad=False` vs pomijanie w optymalizatorze”). Jedynym mechanizmem zamrażania jest `frozen` (D-081): optymalizator i zanik wag pomijają parametr, a gradient może się liczyć. `zero_grad` optymalizatora i `Module` czyści gradient każdego parametru, także zamrożonego i z `requires_grad=False`, więc po odmrożeniu krok nie używa gradientu z okresu zamrożenia. `Parameter.requires_grad` to właściwość czytająca i ustawiająca `master.requires_grad` (jedno źródło prawdy, jak w PyTorchu). Format stanu się nie zmienia. `FreezeManager` ustawia `frozen` jak `Module.freeze()` i nie zmienia `requires_grad`. `freeze_until=k` zamraża w epokach < k i odmraża od k, `unfreeze_at=k` odmraża od k, `freeze_from=k` zamraża od k. `FreezeManager` dziedziczy po `Callback` (D-124) i stosuje polityki w `on_epoch_start` według numeru epoki. Odrzucony wariant: zamrażanie przez `requires_grad=False` (szybsze, bo nie liczy gradientu wag) to optymalizacja do F8. Wdrożenie: F4.8. |
| D-127 | 2026-12-20 | **Regularyzatory aktywacji** (odpowiedź na Q-43, K-398, D-077). Warstwa ma atrybut `activity_regularizer` (domyślnie `None`), oddzielny od kary wag `regularizer`. Gdy jest ustawiony, a warstwa działa w trybie treningu z włączonym gradientem, kara powstaje w jednym miejscu wywołania warstwy, zaraz po forwardzie, z jej wyjścia i trafia na listę kar oczekujących. Wyjście nie jest przechowywane (K-354, K-421). `Module` zbiera i czyści te kary, a `Trainer` dodaje ich sumę do straty przed `backward` na ścieżce globalnego regularyzatora (AMP, akumulacja). W `no_grad()`, w trybie ewaluacji i w `evaluate` kara nie powstaje. `Activity`, `Noise` i `ActivationHook` dostają wyjście warstwy zamiast czytać `layer.A`. `Noise` w trybie `consistency` liczy λ·mean((f(x + σε) − f(x))²) drugim forwardem warstwy, bo dziś kara nie zależy od wag. `FisherLogit` działa na wyjściu warstwy, do której go przypięto (prawdopodobieństwa). `Contractive` wymaga jakobianu wyjścia względem wejścia, więc zostaje zamrożony z D-008 do F8 (z K-014) i w treningu zgłasza `NotImplementedError`. Wdrożenie: F4.9. |
| D-128 | 2026-12-20 | **GitHub Actions w F9** (odpowiedź na Q-44). CI z szybkimi testami CPU przechodzi do F9, przed publikacją. Push wykonuje właściciel, agent nie pushuje. F4 jest bez CI. |
| D-129 | 2026-12-20 | **Zasady planu po F3** (punkt kontrolny F3). (1) Wspólny kontrakt dla całej rodziny klas (format wejścia, układ jednostek wagi, format stanu) ustala punkt kontrolny albo decyzja właściciela jako D przed zadaniem T, a nie kolejne przeglądy. W F3 kontrakt `unit_axes` (D-110, D-111, D-114, D-120, D-122) dał pięć zadań „a”. (2) T+N stosujemy przy poprawkach do ok. 6 K z gotową wyrocznią. Przegląd C po T+N poza rdzeniem jest opcjonalny. (3) D-076 zostaje bez zmian. (4) Merge `rework` → `main` proponuje punkt kontrolny każdej fazy, a agent wykonuje go tylko na polecenie właściciela (D-078). Zapisane w PLAN.md §2 i §3. |

### 4.2. Otwarte pytania do właściciela

Brak.

Rozstrzygnięte: Q-1 → D-007 · Q-2 → D-013 · Q-3 → D-014 · Q-4 → D-015 · Q-5 → D-059 · Q-6 → D-028 · Q-7 → D-031 · Q-8 → D-060 · Q-9 → D-038 · Q-10 → D-041 · Q-11 → D-056 · Q-12 → D-058 ·
Q-13 → D-070 · Q-14 → D-071 · Q-15 → D-072 · Q-16 → D-073 · Q-17 → D-074 · Q-18 → D-075 · Q-19 → D-076 · Q-20 → D-079 · Q-21 → D-085 · Q-22 → D-086 · Q-23 → D-101 · Q-24 → D-102 · Q-25 → D-105 · Q-26 → D-105 · Q-27 → D-108 · Q-28 → D-109 · Q-29 → D-110 · Q-30 → D-111 · Q-31 → D-112 · Q-32 → D-114 · Q-33 → D-116 · Q-34 → D-117 · Q-35 → D-118 · Q-36 → D-120 · Q-37 → D-121 · Q-38 → D-122 · Q-39 → D-123 · Q-40 → D-124 · Q-41 → D-125 ·
Q-42 → D-126 · Q-43 → D-127 · Q-44 → D-128.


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
    out = Tensor(data, dtype=data.dtype, device=a.device)
    ```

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

Zamknięte wpisy: F0–F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`.

Format: `K-xxx` — `plik:linia` — objaw — (podejrzana) przyczyna. Jeden wpis na **jedną przyczynę**, nie na test.
Status: `otwarte` / `naprawione (commit)` / `zamrożone`. Nowe wpisy dodawaj na końcu z kolejnym numerem.
Ścieżki względem `lunarlearn/`.

| ID | Status | Miejsce | Opis |
|---|---|---|---|
| K-013 | zamknięte (F3.27) | różne | `expand_dims` dodano w `319330e`, a `elu` i `stop_gradient` w `172044c` (D-043). F1.9 usunęło pliki z D-006 i ich odwołania do brakujących operacji. F3.7N (`68a9255`) używa `im2col_transpose_flat` i `col2im_transpose_gather` z argumentami `s` i `X_shape`. Pozostaje tylko `grad` (`nn/regularizers/jacobian.py:62`), czyli K-014 (zamrożone, F8), więc punkt kontrolny F3 zamknął ten wpis. |
| K-014 | zamrożone | `nn/regularizers/jacobian.py:62`, `nn/regularizers/hessian_trace.py:67` | Autograd nie wspiera pochodnych 2. rzędu (`ops.grad`, `backend.BACKWARD_CREATE_GRAPH`). D-008. |
| K-015 | naprawione (F3.26N, `9c27d51`) | `nn/normalization/spectralnorm.py:59–63` | F3.26. Po odczycie `self.u.data` zamiast tensora (K-097) NumPy 2.5.5 odrzuca `float` z macierzy (1, 1). Wyjęcie liczby odłącza σ, a nowy Tensor z tablicy W/σ zrywa cały graf. Autograd nie obsługuje `skip_grad`. D-077 wymaga W/σ w grafie i stałych u, v. Po odłączeniu tylko σ ginie składnik −⟨G, W/σ⟩·uvᵀ/σ (na kopii błąd gradientu do 0,1753 dla 2×3). F3.26N. |
| K-021 | zamrożone | `quantization/quantized_model.py:8`, `quantization/quantization.py:24` | `super.__init__()` zamiast `super().__init__()`; niezdefiniowane `model`; `Tensor._activation_hooks` jako globalny hook. |
| K-023 | otwarte | `train/metrics/utils.py:337`, `:489` | Niezdefiniowane `ops`, `box_iou`. Sonda F3.27: `InceptionScoreSplit` kończy się `NameError`. Zadanie: F4.6. |
| K-026 | otwarte | `examples/train_clip.py:45,55`, `examples/train_dino.py` | Niezdefiniowane nazwy (`optimizer`; `ops`, `DINO`, `VisionTransformer`, `AdamW`, `multi_crop_loader`). Naprawa w F7. |
| K-030 | częściowo naprawione (`d8ff62e`) | `train/models/detection/__init__.py`, `train/models/vision/__init__.py`, `data/synthetic/train_test_split_interactions.py` | Wyeksportowano FasterRCNN z publicznymi komponentami, GoogLeNet i rodzinę Swin (D-015). Decyzja o eksporcie `train_test_split_interactions.py`: zadanie F6. |
| K-035 | częściowo naprawione (`a3632fd`) | `train/models/vision/swin.py:12-13,24-25` | F3.19N usunęło współdzielenie list depths i num_heads w `nn/transformer/swin_transformer.py`. Zoo nadal ma listy jako domyślne argumenty, ale przekazuje je do `SwinTransformer`, który je kopiuje. Przegląd F3.19N-C: zmiana `Swin().swin.depths` nie zmienia następnej instancji. W F7 zostaje tylko zamiana na krotki (styl, D-106). |
| K-046 | naprawione (F3.12, commit po `3f8e398`) | `tokenizer/unigram.py` | `decode()` przez `.strip()` gubiło skrajne białe znaki. Teraz usuwa jeden początkowy znacznik `▁` dodany przez `_normalize_text`, po czym odtwarza spacje z pozostałych znaczników. |
| K-059 | otwarte częściowo | `data/datasets/datasets.py:1086,1436`, `data/augmentation/utils.py:272` | Wczytywanie plików MAT używa SciPy, a synonimy wymagają NLTK i WordNet. Importy są leniwe. Zależności trafią do extra `data` (D-059). Zadanie: F6. Naprawy K-155, K-157 i K-158 w `e17ea43` usunęły zależność interpolacji od SciPy. |
| K-060 | zamknięte (potwierdzone F3.15) | `nn/layers/conv_nd.py:70–72`, `nn/layers/conv_transpose_nd.py:37` | F2.2N (`07f318c`) przekazuje `activation` do `get_initialization`. F2.3N (`f71e81f`) używa tego resolvera do walidacji `Dense`, więc domyślne `w_init='auto'` działa. F3.3N (`43794ed`) stosuje tę samą walidację w `Conv1D`–`Conv3D`. F3.7N (`68a9255`) waliduje `auto` przez ten sam resolver w `Transpose`. F3.9N (`5431ac4`) potwierdziło domyślne `auto` w `ConvPatchEmbedding` bez zmiany inicjalizatora. F3.15 potwierdza domyślne auto w ConvLSTMCell i ConvLSTM na CPU i GPU bez dalszych zmian w kodzie. |
| K-061 | naprawione F3.15N (`6f5fbd4`) | `nn/layers/rnn.py:30`, `nn/layers/lstm.py:28`, `nn/layers/gru.py:46` | RNN, LSTM i GRU przekazywały opcje biasu do RecurrentBase, co kończyło konstrukcję błędem TypeError. Teraz przekazują je do własnych komórek. |
| K-097 | naprawione (F3.26N, `9c27d51`) | `nn/normalization/weightnorm.py:10,22–32`, `spectralnorm.py:48–54` | F3.26. `Tensor` nie ma `copy`. Po zmianie na `param.data.copy()` konstruktor przechodzi także przez `ops.norm` (dawne K-090 już nie blokuje). Wczytanie gradientu g bez kopii i transferu współdzieli go między modelami. SpectralNorm miesza tablicę z tensorem u w `W_mat.T @ u` i kończy się TypeError. Dalej K-015 i K-576. F3.26N. |
| K-098 | naprawione (`5431ac4`) | `nn/layers/embedding.py:22` | Hook zeruje wiersz paddingu na kopii gradientu NumPy lub CuPy. |
| K-099 | naprawione (`f5166ef`) | `core/tensor/tensor.py:503,529` (`visualize`) | Znak `↳` w trybie tekstowym rzuca `UnicodeEncodeError`, gdy wyjście używa kodowania Windows (cp1250, cp1252), np. po przekierowaniu do pliku. F3.2 potwierdza oba kodowania przy ponownej wizycie we wspólnym węźle. UTF-8 działa. Drzewo używa `->`, gdy strumień nie obsługuje znaku `↳`. |
| K-106 | naprawione (`3930b3f`) | `core/tensor/utils.py:181,207,223` | Rekalkulacja nie odtwarza stanu RNG z forward. Dla `z * Tensor(np.random.random(3))` gradient powinien równać się mnożnikowi z forward, a dostaje świeże losowanie. Dotyczy m.in. bloków z dropout. `preserve_rng_state` trafia dziś do funkcji segmentu jako zwykły argument. Naprawa: stan NumPy jest odtwarzany, a losowania CuPy zapisywane i powtarzane (Z-064). Ograniczenia opisują K-419, K-422 i K-424. |
| K-109 | naprawione (`f5166ef`) | `core/tensor/tensor.py:54–68,494,705`, `parameter.py:19`, `ops.py:764` (`_exp_impl`, `_log_impl`, `_sqrt_impl`, `_tanh_impl`, `_multiply_impl` i inne) | Backward liczb zespolonych nie stosuje sprzężenia z konwencji PyTorcha (`grad * conj(f'(z))`). Dla `z=0.3+0.7j` oraz upstream 1 `exp` daje `1.0324+0.8696j`, a PyTorch `1.0324-0.8696j`. W przeglądzie F1.4N-C to samo wyszło dla `log`, `sqrt`, `tanh` i `multiply` (z `w=-0.4+0.2j` daje `-0.4+0.2j`, PyTorch `-0.4-0.2j`). To konwencja całego autogradu, nie jednej operacji. Według D-060 ma zgłaszać czytelny błąd. W chwili sondy F2.9 D-060 czekało na wdrożenie. F3.2 potwierdza gradient −1 zamiast 1 dla `ops.abs(x * Tensor(1j, dtype="complex128"))` przy x > 0. Literał `1j` bez opakowania zatrzymuje K-427. `Parameter` rzutuje dane zespolone na rzeczywisty typ wag przed kontrolą gradientu. Setter odrzuca włączenie gradientu dla typu zespolonego, a `Parameter` sprawdza dane przed rzutowaniem. Wynik operacji może być zespolony. `_backpropagate` odrzuca taką ścieżkę przed uruchomieniem hooków danego grafu. |
| K-161 | naprawione (`68a9255`) | `nn/layers/conv_transpose_nd.py:119` | Rozmiar wyjścia pomijał dylatację. Efektywne jądro ma długość d·(k−1)+1, więc n=4, k=3, d=2, p=1, s=1 daje 6 zamiast 4. |
| K-162 | naprawione (`68a9255`) | `nn/layers/conv_nd.py:202–204`, `nn/layers/conv_transpose_nd.py:143,175` | Zapis tensora grupy do wycinka tablicy zgłaszał wyjątek, a zapis danych gubiłby graf. Po ConvND w F3.3N także Transpose łączy grupy przez `ops.concatenate` po osi kanałów. |
| K-169 | naprawione (`68a9255`) | `nn/layers/conv_nd.py:79–88`, `nn/layers/conv_transpose_nd.py:41` | Po operacjach kolumnowych (D-042) i ConvND (F3.3N) również Transpose używa wspólnych `_to_tuple` i `_normalize_groups`. Skalary NumPy działają także w krotkach przestrzennych. |
| K-198 | zamrożone | `quantization/utils.py:112` (`quantize_4bit`) | `fake_quantize_4bit` z włączonym gradientem trafia na `ops.argmin(diffs, dim=1)` i zgłasza `TypeError`, ponieważ `argmin` przyjmuje `axis`. Potwierdzone przed i po F1.7dN. W `no_grad()` `fake_quantize_4bit` zwraca wejście bezpośrednio, więc ręczne `_prev` z tej funkcji nie uczestniczy w forwardzie `checkpoint`. |
| K-203 | naprawione (`68a9255`) | `nn/layers/conv_nd.py:76`, `nn/layers/conv_transpose_nd.py:61` | `BaseLayer.__init__` zerował opcje warstwy. Transpose, tak jak ConvND po F3.3N, ustawia je po `super().__init__()`. |
| K-205 | naprawione (`d2d3bfc`) | `nn/transformer/attention/causal_scaled_dot_product_attention.py` | `ops.ones((T, S))` dostaje kształt jako jeden argument. |
| K-220 | naprawione (`f5166ef`) | `core/tensor/tensor.py:63–67` | `Tensor(np.int64(300), dtype="uint8")` daje 44, a `Tensor([300], dtype="uint8")` daje `[44]`. PyTorch w obu przypadkach zgłasza `RuntimeError`. To nie regresja, tak samo było przed F1.8. K-213 objęło tylko skalary Pythona, a plan zostawił listy bez zmian. NumPy zawija skalar `np.int64` przy tworzeniu tablicy, a listy przy `astype`. Jawne rzutowanie istniejącej tablicy ma zachować zawijanie. Wyjątek od zgodności z PyTorchem dla −1 opisuje §1. Skalary NumPy i granice zakresu list przechodzą przez kontrolę skalarów Pythona. Dla tablic, również 0D, pozostało `astype`. |
| K-221 | naprawione (`f5166ef`) | `core/tensor/ops.py:2104` (`_slice_impl`) | Przy backendzie CPU `ops.slice(tablica_numpy, (indeks_na_gpu,))` zgłasza błąd D6, choć dane hosta powinny przejść na urządzenie tensora (D6 planu F1.8), jak w `add` i `gather`. `ensure_tensor(a)` nie uwzględnia urządzenia indeksów. Komunikat jest czytelny, a przypadek rzadki. `_operand_device` uwzględnia źródło i indeksy przed utworzeniem tensora z danych hosta. |
| K-222 | naprawione (`8187149`) | `nn/optim/optimizers/adafactor.py:31` | `AdaFactor` z domyślnym `relative_step=True` czyta nieistniejące `self.learning_rate0` i w pierwszym kroku zgłasza `AttributeError`. Z `relative_step=False` krok się wykonuje. Potwierdzone na CPU na `a127852`. Zadanie: F3.22. |
| K-224 | otwarte | `ml/cluster/kmeans.py:77` | CuPy nie obsługuje `random.choice(n, p=probs)` bez `size`, więc `KMeans` i `MiniBatchKMeans` zgłaszają na GPU `NotImplementedError`. Sprawdzona poprawka: `int(xp.random.choice(n_samples, size=1, p=probs)[0])`, która na CPU daje te same losowania. → F5. |
| K-225 | otwarte | `data/synthetic/utils.py:208,246`, `data/synthetic/make_shapes_detection_occluded.py:108-109` | `xp.clip` dostaje liczbę `float`, co w CuPy daje `AttributeError: 'float' object has no attribute 'clip'`. Na GPU nie działają `make_shapes_detection`, `make_shapes_detection_occluded`, `make_shapes_segmentation` i `make_bouncing_shapes_tracking`. W `utils.py` wystarczy przyciąć gotową tablicę ramki (sprawdzone), a w `occluded` użyć `min` i `max` na liczbach (niesprawdzone). → F6. |
| K-226 | naprawione (`5f403fc`) | `nn/optim/schedulers/warm_restarts_cosine_annealing.py:8` | `super().__init(...)` zamiast `super().__init__(...)`, więc utworzenie `WarmRestartsCosineAnnealing` zgłasza `AttributeError`. Zadanie: F3.23. |
| K-227 | otwarte | `data/synthetic/make_regression.py:39` | `_get_rng(xp, random_state)` przekazuje dwa argumenty do funkcji jednoargumentowej. `make_regression()` zgłasza `TypeError`. → F6. |
| K-228 | otwarte | `data/synthetic/utils.py:187` (`_triangle_mask`), wywołania w `make_shapes.py:108,131`, `make_bouncing_shapes.py:86`, `make_shapes_caption.py:67`, `make_attribute_binding.py:66` | Wywołania nie pasują do `_triangle_mask(yy, xx, cy, cx, size, theta, dtype)`, które zwraca parę (maska, wierzchołki). `make_shapes` pomija `dtype`, a `make_bouncing_shapes` podaje `r` (`TypeError`). `make_shapes_caption` i `make_attribute_binding` z kształtem `triangle` używają całej pary jako maski (`IndexError`). → F6. |
| K-229 | otwarte | `data/synthetic/make_sparse_classification.py:83` | `inf_sorted[pos]` jest liczone przed odrzuceniem `pos == n_informative`, więc na CPU `make_sparse_classification()` zgłasza `IndexError: index 50 is out of bounds`. Na GPU błąd się nie pojawia, bo CuPy nie zgłasza indeksów spoza zakresu. → F6. |
| K-231 | naprawione (F3.16, `73cf3c0`) | `nn/loss/loss.py:100–130` (`Focal`) | `Focal()` zgłasza `TypeError`, bo `__init__` woła `super().__init__(trainable=False)`, a `BaseLoss` nie ma konstruktora. Potwierdzone na CPU. Docstring obiecuje prawdopodobieństwa po softmax oraz indeksy klas lub one-hot, a `ops.focal` przyjmuje logity i etykiety z [0, 1] dla każdego elementu. Ten sam `TypeError` z konstruktora daje `GANLoss()` (`nn/gans/ganloss.py:14`), więc `GAN` nie da się utworzyć. Zadanie: F3.16. |
| K-232 | naprawione (`6fa6b57`) | `nn/transformer/transformer.py` | Konstruktor przekazuje do bloku argument `use_cross_attn`. |
| K-233 | otwarte | `train/models/vision/resnet.py:17–26,31` | `ResNet` ustawia `self.groups` po wywołaniach `_make_layer`, które już odczytują to pole. `ResNet18(stem=False)` kończy się `AttributeError` na CPU. Zadanie: F7. |
| K-234 | otwarte | `utils/serialization.py:22,29` | `serialize_value` pozostawia elementy zespolone zwrócone przez NumPy, których `json.dumps` nie obsługuje. Na CPU `json.dumps(serialize_value(np.array([1 + 2j])))` zwraca `TypeError`. Stara funkcja z `core/engine/engine.py` zachowywała się tak samo. Zadanie: F4.2 (D-123). |
| K-253 | naprawione (`3930b3f`) | `core/tensor/utils.py:221–223` | `checkpoint` nie odtwarza ustawień `autocast` przy ponownym liczeniu segmentu. Mnożenie liczone w przód w float16 powtarza się w float32, więc gradient odpowiada innym wartościom pośrednim. F3.1 potwierdza też odwrotny kierunek na CPU i GPU. Naprawa: rekalkulacja używa `enabled` i `compute_dtype` z forwardu. |
| K-254 | naprawione (`a55123f`) | `nn/optim/lr_finder/lr_finder.py:80–84` | `LRFinder.find` skaluje stratę przed `_check_loss`. Gdy odrzuci inf i przerwie pętlę przed krokiem, pozostaje aktywne skalowanie (regresja z `267fb8a`, na `c558c05` strata wraca bez zmian). Przy S = 16 następne `scale_loss` po `autocast(enabled=False)` zwróciło 48 dla straty 3. Sprawdzić stratę przed skalowaniem. F3.24N (Z-050). |
| K-255 | otwarte | `nn/gans/utils.py:81–87,95–99` | `r1_penalty` i `standard_penalty` liczą normę gradientu wejścia po skalowaniu pomocniczej straty bez dzielenia przez S. Na GPU dla D(x) = −x, x o kształcie (2, 1) i γ = 2 kara R1 wyniosła 1 bez AMP i 256 przy S = 16 (czynnik S²). Zadanie: F7 (Z-050). |
| K-256 | otwarte | `nn/gans/gan.py:80,94,102` | `GAN.step` zwraca `d_loss` i `g_loss` po `scale_loss`, czyli pomnożone przez S, np. 1328 przy S = 1024. Zapamiętać wartości przed skalowaniem. Błąd sprzed F1.10. Zadanie: F7. |
| K-265 | naprawione F3.15N (`6f5fbd4`) | `nn/initializations/initializations.py:6`, `nn/layers/conv_nd.py:125–142`, `nn/layers/conv_transpose_nd.py:89`, `nn/layers/rnncell.py:50`, `nn/layers/grucell.py:49`, `nn/layers/lstmcell.py:52` | F2.2N (`07f318c`) liczy fan z układu `(out, in, *kernel)` według D-061. `Dense(400)` dla 100 wejść dostaje odchylenie He 0,141 zamiast 0,071. W sondzie dla sieci 784 → 256 → 10 zamiana wejść z wyjściami zwiększała stratę startową z ok. 3,2 do 20,3. F3.3N (`43794ed`) przekazuje do inicjalizacji `(out, in, *k)` jednej grupy. Poprzednio oś grup psuła obie wartości fan, np. dla `Conv` 3 → 64 z jądrem 3×3 odchylenie He wynosiło 0,12 zamiast 0,21. F3.7N (`68a9255`) inicjalizuje każdą grupę `Transpose` jako `(out, in, *k)` i zapisuje `(G, in, out, *k)`. Do F3.15N pozostawały macierze wejściowe `(n_in, hs)` komórek RNN, GRU i LSTM. Dla RNN 32 → 256 odchylenie He wynosi 0,35 zamiast 1,00. Xavier w RNN jest symetryczny, więc domyślne `tanh` nie ucierpiało (przegląd F2.2N-C). F3.15N transponuje macierze wejściowe po inicjalizacji (D-061). |
| K-269 | otwarte częściowo | `nn/transformer/transformer.py`, `train/models/nlp/bert.py:48,66–67` | F2.3N (`f71e81f`) poprawiło układ wag Dense. F3.11N (`6fa6b57`) wiąże W (vocab, d) z projekcją Transformera po utworzeniu biasu i kształtów. W F7 pozostaje BERT. Powinien liczyć A @ W.T z tym samym parametrem embeddingu w układzie domyślnym. Wstawienie W przed inicjalizacją pomija bias i kształty. |
| K-270 | naprawione (`3682ee5`) | `nn/optim/optimizers/adan.py:45–50`, `qhadamw.py:42–46`, `ranger21.py:87–95` | `AdamW` włącza zanik od `c9b0d81`, `RMSProp` i `RAdamW` od `db7e63d` (K-297). Od F3.21N Adan, QHAdamW i Ranger21 włączają flagę w konstruktorze i stosują wyłącznie `_apply_weight_decay` przed krokiem. Własny zanik pomija wyłącznik i ustawienia warstwy, a przy włączonej fladze działa podwójnie (waga 2, lr=0,1, wd=0,5, gradient 0 daje 1,805 zamiast 1,9). |
| K-271 | naprawione (`8187149`) | Wywołania `_apply_weight_decay` w `nn/optim/optimizers/` | Zanik po aktualizacji dodaje składnik lr²·wd·u względem zaniku starych wag. `SGD`, `SGDMomentum`, `Adam` i `AdamW` wykonują poprawną kolejność od `c9b0d81`. Osiem klas F3.20 od `db7e63d`. Siedem klas F3.21 od `3682ee5`. Od F3.22N także AdaFactor, Muon, Shampoo i Sophia. |
| K-272 | częściowo naprawione (`a55123f`, LRFinder) | `nn/optim/optimizers/base_optimizer.py:15–52` | `state_dict()` kopiuje głęboko słownik, którego kluczami są obiekty `Parameter`. Po wczytaniu klucze to inne obiekty, więc stan traci powiązanie z parametrami, w tym momenty i liczniki aktualizacji. Klucze powinny być nazwami parametrów. Przegląd F3.21N-C: także wczytanie do tej samej instancji gubi stan. W `Ranger` i `Ranger21` wolne wagi Lookahead, EMA i liczniki startują od nowa (po 4 krokach z k=3 różnica 0,16 względem przebiegu bez przerwy). `AdaBound.initial_lr` nie trafia do stanu (jak `base_lrs` u autorów). F3.24N kopiuje model i optymalizator razem na czas próby. Ogólny zapis i odczyt pozostają w F4. Sonda F3.27: Adam wznowiony ze `state_dict` różni się od przebiegu bez przerwy o 0,092 (CPU) i 0,078 (GPU), SGD dokładnie. Zadanie: F4.3 ([PLAN], D-123). |
| K-286 | otwarte | `train/trainer.py:222–223,265–266`, `train/callbacks/` | `Trainer` woła `on_batch_end` i `on_epoch_end` z innymi argumentami, niż przyjmują `EarlyStopping` i `ModelCheckpoint`, które nie mają też `on_batch_end`. `stop_training` nikt nie czyta. Zadanie: F4.4 (D-124). |
| K-288 | naprawione (`8187149`) | Korekcja momentów w `nn/optim/optimizers/` | Wspólny licznik błędnie koryguje momenty parametrów, które pomijają kroki. Adam i AdamW używają liczby aktualizacji parametru od `c9b0d81`. AdaBound, LAMB, Nadam, RAdam i RAdamW od `db7e63d`. Adan, AdaNorm, QHAdam(W), Ranger i Ranger21 od `3682ee5`. F3.22N używa lokalnego kroku w AdaFactor i Shampoo (pierwiastki i korekcja Adama). Muon i Sophia nie korygują obciążenia. |
| K-291 | naprawione (`83379c2`) | `nn/layers/maxpool2d.py:92–100` | Brak wywołania `initialize` zostawiał `n_H` i `n_W` równe None i powodował `TypeError`. Forward inicjalizuje teraz rozmiar. |
| K-292 | naprawione (`933afd6`) | `nn/layers/batchnorm.py` | Osie redukcji i kształty parametrów wynikają z wymiarów wejścia. BatchNorm1D obsługuje (N, C) i (N, C, L), również w tej samej instancji. |
| K-293 | naprawione (`558fdab`) | `nn/layers/instancenorm.py` | InstanceNorm pobiera C z `input_shape[0]` bez wymiaru partii. |
| K-294 | naprawione (`5431ac4`) | `nn/layers/embedding.py:20–26` | Tabela zależy tylko od rozmiaru słownika i szerokości. Indeksy mogą mieć dowolny kształt, padding_idx domyślnie None. |
| K-295 | naprawione (`5431ac4`) | `nn/layers/class_encoding.py:28` | ClassEncoding rozwija oba tokeny do (N, 1, D) jednym argumentem expand. |
| K-296 | naprawione F3.15N (`6f5fbd4`) | `nn/layers/rnncell.py:75`, `lstmcell.py:109`, `grucell.py:98` | Samodzielny forward kończył się AttributeError przy braku wag. Komórki inicjalizują je przy pierwszym użyciu. |
| K-297 | naprawione (`db7e63d`) | `nn/optim/optimizers/radamw.py` (koniec pliku) | `step` urywa się po policzeniu `v_hat`, więc `RAdamW` nigdy nie zmienia wag. Tak samo było w `pre-rework`. Zadanie: F3.20. |
| K-298 | naprawione (F3.25N, `452c213`) | `nn/regularizers/l2.py:21`, `maxnorm.py:25`, `information_bottleneck.py:22` | Operatory arytmetyczne na Parameter zgłaszają TypeError. F3.25 potwierdza L2, ElasticNet, MaxNorm.project i oba argumenty InformationBottleneck. |
| K-299 | naprawione (`43794ed`) | `nn/layers/conv_nd.py:202` | `Z.transpose(perm)` przekazywało krotkę do metody oczekującej osobnych osi (`TypeError`). `ops.transpose(Z, perm)` przenosi oś partii na początek po odtworzeniu układu kolumn w 1D, 2D i 3D. |
| K-302 | otwarte | `nn/module.py:9–14,103–107` | `state_dict()` dla pary modułów, w której dziecko ma atrybut wskazujący na rodzica, kończy się `RecursionError`. Potwierdzone przed i po F2.1N. Przejście do zapisu nie pamięta odwiedzonych modułów. Zadanie: F4.1, zachowanie według D-065. |
| K-304 | otwarte częściowo | `train/models/vision/regnet.py:52` | F3.9N (`5431ac4`) przywraca odłożony stan ClassEncoding. F3.17N (`5257bef`) stosuje odłożony stan zaraz po utworzeniu skrótu we wszystkich sześciu blokach. Pozostaje RegNetBlock (F7). |
| K-305 | otwarte | `nn/layers/base_layer.py:120–127` | Warstwa z jednym Parameter z `__init__` i drugim tworzonym leniwie uchodzi za zainicjalizowaną, więc `load_state_dict` po cichu odrzuca stan drugiego. W repo nie ma dziś takiej klasy. Zadanie: F4.1 (D-123), razem z K-592. |
| K-313 | naprawione (`f5166ef`) | `core/tensor/ops.py:886–894`, `nn/activations/activations.py:231` | Dla ujemnego wejścia `x ** 3` wylicza pochodną po stałym wykładniku przez `log(x)`. Przy domyślnym NumPy daje ostrzeżenie znane z K-111, a w `np.errstate(invalid="raise")` przerywa backward, np. `gelu(Tensor([-3.0, 0.4], requires_grad=True)).sum().backward()` na CPU. Potwierdzone w F2.2N. Pochodna po stałym wykładniku jest pomijana, więc ujemna podstawa z całkowitym wykładnikiem nie trafia do `log`. |
| K-328 | otwarte | `nn/layers/base_layer.py:107,129–130` | `BaseLayer` odkłada nadmiarowe klucze wczytane do warstwy bez parametrów. Po wczytaniu starego stanu `Dropout` ponowny zapis przed `initialize()` zachowuje odłożony klucz `keep_prob`. Próba z wartością 0,8 w stanie i 0,5 w konstruktorze potwierdziła ustawienie 0,5 oraz zniknięcie odłożonego klucza po `initialize()`. Zadanie: F4.1 (D-123, nadmiarowy klucz). |
| K-332 | naprawione (`8187149`) | `nn/optim/optimizers/` | `custom_optim.step([param])` gubi warstwę, więc delegowany optymalizator ignoruje jej `decay_exempt`, `weight_decay`, `weight_decay_scale`, `lr_scale` i `base_lr`. `frozen` jest sprawdzane wcześniej przez `_iter_params`. Przed naprawą warstwa z `decay_exempt=True` i własnym `AdamW(0.1, weight_decay=0.5)` zmieniała wagę 2,0 na 1,9 przy zerowym gradiencie. F2.5aN (`c104ef7`) przekazuje `{"param": param, "layer": layer}` w `SGD`, `SGDMomentum`, `Adam` i `AdamW`. F3.20N (`db7e63d`) przekazuje go w kolejnych ośmiu klasach. F3.21N (`3682ee5`) w siedmiu następnych. Od F3.22N we wszystkich klasach. |
| K-333 | naprawione (`3682ee5`) | `nn/optim/optimizers/ranger.py:56`, `ranger21.py:92` | `data = state["slow"].copy()` zmienia tylko zmienną lokalną, więc Lookahead nigdy nie zapisuje wolnych wag do parametru. Po synchronizacji w 6. kroku (waga 2,0, gradient 1, `lr=0.1`) `Ranger` ma wagę 1,596 przy wolnej wadze 1,798. Potrzebny zapis w miejscu `data[...] = state["slow"]`. Zadanie: F3.21. |
| K-350 | naprawione (`f5166ef`) | `core/tensor/ops.py:3184` (`_relu_impl`), `ops.py:1393` (`_extreme_reduction`: `max`, `min`) | Pochodna mnoży gradient przez maskę, więc inf · 0 = NaN w pozycjach, które nie biorą udziału w wyniku. `torch.relu`, `torch.max(x, dim)` i `torch.min(x, dim)` dają tam 0. `torch.amax` i `torch.amin` dają NaN, więc nie są tu wyrocznią (F2.9). Przy AMP i skali bliskiej przepełnieniu float16 `Trainer` odrzuca przez to kroki przyjmowane przez `GradScaler`, np. 19 z 400 losowych gradientów sieci Dense(relu) → Dense. Skala potem spada, więc trening trwa dalej. `clip`, `maximum`, `minimum`, `where` i `relu6` są poprawne. Sprawdzona próba dla ReLU: `xp.where(data > 0, grad_out, 0)` z zachowaniem typu. `xp.where` wybiera zero w nieaktywnych pozycjach. Remisy nadal dzielą gradient po równo. |
| K-351 | naprawione (F3.17N, `5257bef`) | `nn/resblocks/preact_resblock.py:44`, `resnext_block.py:58`, `seres_block.py:60`, `core/tensor/utils.py:1715` (`RecurrentDropout`) | Wybierają float16 według samej flagi `MIXED_PRECISION`, także bez aktywnego `autocast`, wbrew D-062. `RecurrentDropout` potwierdzony: maska i współczynnik są w float16, więc 1/0,9 wynosi 1,1113. F3.17 potwierdza wynik float16 w PreAct, ResNeXt i SE przy nieaktywnym autocast. F3.15N (`6f5fbd4`) naprawiło `RecurrentDropout` (D-097). F3.17N usuwa ręczne rzutowanie w trzech blokach. |
| K-352 | naprawione (`a55123f`) | `nn/optim/lr_finder/lr_finder.py:73,97` | `find()` ustawia `learning_rate` jako `float`, a `load_state_dict` czyta z niego `.dtype`, więc każde wywołanie kończy się `AttributeError` i nie przywraca ustawień optymalizatora. Przypisywać tablicę w `backend.DTYPE`. Naprawiono razem z K-254. |
| K-354 | naprawione (`3930b3f`) | `core/tensor/tensor.py:623–655`, `core/tensor/utils.py:234` | Domknięcie `_backward` trzyma wynik operacji, a wynik trzyma domknięcie, więc cały graf zostaje w pamięci do odśmiecania. Na GPU pamięć małej CNN z partią 16 rosła ze 137 do 627 MiB w 6 krokach, a z partią 128 zajęła ok. 5,8 GB i trening stanął. Próba: po `_backpropagate(grad)` wyzerować `_prev` i `_backward` tensorów niebędących liśćmi, z 1047 testów padło 5 świadomych podwójnych przebiegów (D-070). F3.1 potwierdza wyciek także w osobnym grafie rekalkulacji. Naprawa zwalnia oba grafy po propagacji. Ograniczenia opisują K-421, K-423 i K-425. |
| K-355 | naprawione (`5431ac4`) | `nn/layers/conv_nd.py:98–103,163–169`, `conv_transpose_nd.py:110–122`, `maxpool2d.py:53–63`, `averagepool2d.py:60–75`, `patch_embedding.py:17–27` | Rozmiar wyjścia zapamiętany przy inicjalizacji przestaje pasować do kolejnego wejścia. F3.3N (`43794ed`) przelicza `output_shape` i padding dla bieżącego wejścia bez ponownego losowania wag. F3.4 przelicza kształty także w obu poolingach lokalnych i w `global_averagepool2d.py:44`, gdzie po zmianie liczby kanałów pozostawał stary kształt. F3.7N (`68a9255`) przelicza rozmiar `Transpose` przy każdym wywołaniu. F3.9N przelicza siatkę PatchEmbedding dla każdego obrazu. |
| K-356 | naprawione (`83379c2`) | `core/tensor/utils.py:477–501`, `nn/layers/maxpool2d.py:57–63`, `averagepool2d.py:69–75` | `same` przy kroku > 1 próbowało zachować rozmiar, a symetryczny padding gubił pozycję przy parzystym efektywnym jądrze. F3.3N (`43794ed`) wprowadziło podział `d·(k−1)` i rozmiar ⌈n/s⌉ na każdej osi w `Conv1D`–`Conv3D` (D-071). F3.4 stosuje `_window_geometry` także w obu poolingach bez nadpisywania `self.padding`. |
| K-357 | naprawione (`83379c2`) | `nn/layers/maxpool2d.py`, `averagepool2d.py` | Kolumny z `im2col` mają układ `(C·k·k, pozycje·N)`, a warstwy robiły `reshape(k·k, C, -1)`. Wynik mieszał wartości różnych kanałów. Poprawnie `reshape(C, k·k, -1)` i redukcja po osi 1. |
| K-358 | naprawione (`83379c2`) | `nn/layers/maxpool2d.py` | Dopełnienie zerami dawało 0 na ujemnym brzegu. Zastąpiono je przez −∞ w typie wejścia. |
| K-359 | naprawione (`43794ed`) | `nn/layers/conv_nd.py:70–74,132–135,205–206` | Sprawdzanie kluczy rejestru wykluczało `None` i funkcje. `Conv1D`–`Conv3D` używają `get_activation` jak `Dense`, z wyborem Xaviera dla `auto` przy `None` i własnej funkcji. |
| K-360 | naprawione (`68a9255`) | `nn/layers/conv_transpose_nd.py:186–203` | Podklasy przekazywały `bias` w miejsce dylatacji. Przyjmują `dilation=1` przed `bias=True` i przekazują wszystkie argumenty po nazwie. |
| K-361 | naprawione (`933afd6`) | `nn/layers/batchnorm.py` | `output_shape = input_shape` zachowuje kanały także dla macierzy. |
| K-362 | naprawione (`933afd6`) | `nn/layers/batchnorm.py`, `batchnorm1d.py`, `batchnorm2d.py`, `batchnorm3d.py` | Forward dzieli sumę kwadratów odchyleń przez n, a aktualizacja `running_var` przez n−1. Zgodnie z D-073 domyślne `epsilon=1e-5`. Podklasy przekazują `zero_init=False` lub wartość podaną przez użytkownika. |
| K-363 | naprawione (`558fdab`) | `nn/layers/groupnorm.py` | GroupNorm pobiera C z `input_shape[0]` bez wymiaru partii i sprawdza podzielność C przez liczbę grup. |
| K-364 | naprawione (`558fdab`) | `nn/layers/rmsnorm.py` | RMSNorm inicjalizuje tylko przy `W is None`. Liczy średnią kwadratów po końcowych osiach określonych przez `normalize_shape` i dodaje epsilon pod pierwiastkiem. |
| K-365 | naprawione (`558fdab`) | `nn/layers/layernorm.py` | Domyślne `axis=-1` rozdziela pozycje sekwencji. Kształt parametrów wynika z wybranych osi (D-073). |
| K-366 | naprawione (`5431ac4`) | `nn/layers/layernorm.py`, `groupnorm.py`, `instancenorm.py`, `rmsnorm.py`, `embedding.py`, `positional_encoding.py`, `class_encoding.py` | F3.8N (`558fdab`) wywołuje `_apply_param_settings` po utworzeniu parametrów czterech normalizacji. F3.9N stosuje ustawienia także w Embedding, PositionalEncoding i ClassEncoding. |
| K-367 | naprawione (`5431ac4`) | `nn/layers/positional_encoding.py:12–14` | Nieznany tryb zgłasza listę możliwości. Przekroczenie tabeli podaje długość i max_len. |
| K-368 | naprawione (`5431ac4`) | `nn/layers/reshape.py:13`, `leaky_relu.py:16` | Reshape liczy iloczyn wymiarów próbki, LeakyReLU zachowuje kształt dowolnej rangi. |
| K-369 | naprawione F3.15N (`6f5fbd4`) | `nn/layers/recurrent_base.py:74,90–110` | Pętla przekazywała tylko h. Obsługuje teraz initial_state i return_state, w tym parę (h, c) oraz jej reset dla LSTM. Konwencja wywołania w §1. |
| K-370 | naprawione F3.15N (`6f5fbd4`) | `nn/layers/recurrent_base.py:98,113`, `convlstm.py:99,119` | Pola x_cache i h_cache trzymały graf i trafiały do state_dict. Warstwy zbierają wyjścia lokalnie tylko dla return_sequences. |
| K-371 | naprawione F3.15N (`6f5fbd4`) | `core/tensor/utils.py:1712–1728` (`RecurrentDropout`) | Nieprawidłowe keep_prob przechodziło bez błędu. Wartości spoza (0, 1] zgłaszają ValueError. |
| K-372 | naprawione F3.15N (`6f5fbd4`) | `nn/layers/lstmcell.py:123`, `grucell.py:112` | LSTMCell i GRUCell ignorowały activation. Stosują ją do kandydata, a wyjście LSTM zachowuje tanh(c). |
| K-373 | naprawione (F3.16, `73cf3c0`) | `nn/loss/loss.py`, `nn/loss/__init__.py` | Docstringi nie opisują tego, co liczy kod (MAE z indeksami klas, KL z epsilonem, Triplet ze znormalizowanym kwadratem odległości), Dice, BCEDice i IoU nie mają docstringów, a `IoU` nie jest eksportowane. Zadanie: F3.16. |
| K-374 | naprawione (`3682ee5`) | `nn/optim/optimizers/adan.py` | W pierwszym kroku różnica gradientów równa się całemu gradientowi zamiast 0, a drugi moment liczy się z g² zamiast (g + β2·Δg)² (β2 jako współczynnik zachowania). Zadanie: F3.21. |
| K-375 | naprawione (`3682ee5`) | `nn/optim/optimizers/qhadam.py`, `qhadamw.py` | Brak korekty obciążenia momentów. Dla ν1 = ν2 = 1 wynik różni się od `Adam`. Zadanie: F3.21. |
| K-376 | naprawione (`db7e63d`) | `nn/optim/optimizers/nadam.py` | Liczy uproszczoną wersję bez harmonogramu momentum, inną niż `torch.optim.NAdam`. Zadanie: F3.20. |
| K-377 | naprawione (`db7e63d`) | `nn/optim/optimizers/adabound.py` | Korekta obciążenia i obcinanie kroku są w innej kolejności niż w oficjalnej implementacji. Zadanie: F3.20. |
| K-378 | naprawione (`3682ee5`) | `nn/optim/optimizers/lion.py` | Do stanu trafia β2·(β1·m + (1 − β1)·g) zamiast β2·m + (1 − β2)·g. Zadanie: F3.21. |
| K-379 | naprawione (`8187149`) | `nn/optim/optimizers/sophia.py` | Obcina hesjan (`min(h, ρ)`) zamiast kroku, więc krok dla małego h jest nieograniczony, a dla dużego h za duży. Zadanie: F3.22. |
| K-380 | naprawione (`8187149`) | `nn/optim/optimizers/muon.py` | To wariant Adama z dzieleniem przez drugi moment. Nie ma ortogonalizacji, która definiuje Muon. Napisać od nowa (D-072). Zadanie: F3.22. |
| K-381 | naprawione (`8187149`) | `nn/optim/optimizers/adafactor.py` | Stałe β2 zamiast zależnego od kroku i brak obcinania aktualizacji według RMS. Widoczne po K-222. Zadanie: F3.22. |
| K-382 | naprawione (`8187149`) | `nn/optim/optimizers/shampoo.py` | Wykładnik −1/2 zamiast −1/(2k) (dla macierzy −1/4) i średnia krocząca zamiast sumy macierzy gradientów. Zadanie: F3.22. |
| K-383 | naprawione (`3682ee5`) | `nn/optim/optimizers/ranger.py`, `ranger21.py` | Próg rektyfikacji ρ_t > 4 zamiast ρ_t > 5 jak w PyTorchu. RAdam i RAdamW naprawione w `db7e63d`. Pozostałe dwie klasy w F3.21. |
| K-384 | naprawione (`e4bce68`) | `train/scheduler_manager/scheduler_manager.py:63–73`, `nn/optim/schedulers/` | F3.23N zachowuje `mode` do wyboru kroku lub epoki, a `cycle_mode` i `metric_mode` przechowują argumenty konstruktorów. F3.24N dodaje obsługę `step` obok `batch` i przekazywanie straty do ReduceLROnPlateau i AdaS (D-075). |
| K-385 | naprawione (`e4bce68`) | `train/trainer.py:169` | `Trainer` podaje indeks partii w epoce, więc po naprawie K-384 `OneCycleLR` zaczynałby od nowa co epokę. |
| K-386 | naprawione (`5f403fc`), potwierdzone F3.24 i F3.24N | `train/trainer.py:161`, `nn/optim/schedulers/` | F3.23N zapewnia dodatnią rozgrzewkę od indeksu 0 i usuwa dzielenie przez zero w Noam. F3.24 potwierdza numerację od 0 i zmianę wag w pierwszej epoce z LinearWarmup (D-075). |
| K-387 | naprawione (`5f403fc`) | `nn/optim/schedulers/exponential_warmup.py`, `slanted_triangular_lr.py`, `flat_annealing.py`, `warm_cosine_annealing.py` | Po `max_epochs` postęp przekracza 1. Dwa pierwsze dają wtedy ujemny LR, a dwa następne znowu go zwiększają. F3.23 potwierdza też wzrost po końcu w `onecycle_lr.py:52,63–64` (test_one_cycle_tail). Zadanie: F3.23N. |
| K-388 | naprawione (`5f403fc`) | `nn/optim/schedulers/tanh_decay.py` | Na końcu harmonogramu LR ma 50% wartości bazowej zamiast `min_value`. Zadanie: F3.23. |
| K-389 | naprawione (`5f403fc`) | `nn/optim/schedulers/noam_warm_cosine.py` | Po rozgrzewce cosinus mnoży wartość, która dalej rośnie z numerem kroku, więc LR najpierw rośnie powyżej szczytu. Zadanie: F3.23. |
| K-390 | naprawione (`5f403fc`) | `nn/optim/schedulers/onecycle_lr.py` | W drugiej fazie momentum spada, zamiast wracać do maksimum. Scheduler szuka atrybutu `momentum`, a optymalizatory mają `beta` lub `beta1`. Zadanie: F3.23. |
| K-391 | naprawione (`5f403fc`) | `nn/optim/schedulers/adas.py` | Gorsza strata przed wyczerpaniem `patience` zgłasza `UnboundLocalError`. Zmiany liczą się zawsze od wartości początkowej, więc nie kumulują się. Zadanie: F3.23. |
| K-392 | naprawione (`5f403fc`) | `nn/optim/schedulers/reduce_lr_on_plateau.py` | `cooldown` trwa o jedną epokę krócej niż w PyTorchu. Zadanie: F3.23. |
| K-393 | naprawione (`5f403fc`) | `nn/optim/schedulers/gradual_warmup.py` | Przy domyślnym `multiplier=1` LR jest stały, choć docstring obiecuje rozgrzewkę do wartości bazowej. Zadanie: F3.23. |
| K-394 | naprawione (`a55123f`) | `nn/optim/lr_finder/lr_finder.py` | Model bez utworzonych wag nie odzyskuje stanu po `find()`, bo zapisany stan jest pusty. Zmieniony zostaje też `learning_rate`. |
| K-395 | naprawione (F3.25N, `452c213`) | `nn/regularizers/maxnorm.py:25–28`, `train/trainer.py:113–116` | Trainer nie wywołuje project po kroku. Po obejściu K-298 project zwraca nowy tensor i nie zmienia wag. |
| K-396 | naprawione (F3.25N, `452c213`) | `nn/regularizers/group_lasso.py:11–16` | Kopia GradientHook wymaga func zamiast obliczać karę grupową. F3.25 potwierdza TypeError dla lam. |
| K-397 | naprawione (F3.25N, `452c213`) | `nn/regularizers/fisher_logit_trace.py:19`, `sharpness_aware.py:26` | Brak super().__init__(), state_dict SharpnessAware zgłasza AttributeError dla combine_mode. F3.25N tylko inicjalizacja, pochodna kary wymaga drugiego rzędu (D-008). |
| K-398 | otwarte | `nn/regularizers/activity.py`, `noise.py`, `contractive.py`, `activation_hook.py`, `fisher_logit_trace.py` | Czytają `layer.A`, którego żadna warstwa nie ustawia, więc kara jest zawsze równa 0, bez ostrzeżenia. Sonda F3.27: `Activity` zwraca 0. Tryb `consistency` w `Noise` liczy λ·mean(szum²), więc nawet przy ustawionym `A` kara nie zależy od wag. `Contractive` wymaga jakobianu (D-008). Zadanie: F4.9 (D-127), `Contractive` do F8. |
| K-399 | naprawione (F3.26N, `9c27d51`) | `nn/normalization/weightnorm.py:10–12,34–48` | F3.26. Redukcja po `dim` zamiast po pozostałych osiach daje g (1, 4) zamiast (3, 1) dla Dense. Dodatkowy parametr v pozostaje bez gradientu. Kierunkiem jest W z dotychczasowym `unit_axes`, g ma mieć `()` (D-111). F3.26N. |
| K-400 | naprawione (F3.26N, `9c27d51`) | `nn/normalization/spectralnorm.py:26–31`, `nn/layers/spectralnorm.py:18–43` | F3.26. Ignorowanie dim=1 daje u długości G zamiast out dla splotu oraz in zamiast out dla transponowanego Dense. Wrapper wykonuje osobną iterację na niewłaściwych osiach. Dla Dense(64) licznik już w pierwszym wywołaniu wynosi 2, a `W.to_compute()` w warstwie nadpisuje podmienione compute. Dla Conv2D błąd wymiarów. F3.26N, D-007. |
| K-401 | naprawione (F3.17N, `5257bef`) | `nn/resblocks/bottleneck_resblock.py:7–9`, `base_resblock.py:11,23–27` | F3.17 koryguje diagnozę. Wynik ma poprawne `filters × expansion` kanałów dla 2 i 4, bo `expanded` obliczono przed `super()`. Tylko atrybut `expansion` wraca do 1. Ponadto wszystkie bloki pomijają `norm_layer` w wywołaniu bazowym i budują samą konwolucję 1×1 bez BatchNorm ani GroupNorm. F3.17N przekazuje fabrykę normy do bazy i ustawia domyślne expansion na poziomie klasy. |
| K-402 | naprawione (F3.18N, `12d8cb3`) | `nn/inception/inception_v2_block.py`, `inception_resnet_block.py`, `inception_resnext_block.py` | Konstruktory rozpakowują gałęzie i ustawiają atrybuty po inicjalizacji bazy. |
| K-403 | naprawione (F3.18N, `12d8cb3`) | `nn/deepsupervision/auxiliary_classifier.py`, `deepsupervision.py` | Obie klasy dziedziczą po Module. global_weight mnoży sumę strat. Trainer obejmuje głowice wspólnym drzewem parametrów i włącza tryb treningu. |
| K-404 | naprawione (`6fa6b57`) | `nn/transformer/decoder_block.py` | W obu wariantach normalizacji o uwadze krzyżowej decyduje `use_cross_attn`. |
| K-405 | naprawione (`d2d3bfc`) | `nn/transformer/attention/causal_scaled_dot_product_attention.py` | `merge_masks` łączy trójkąt `(T, S)` przesunięty o długość prefiksu z maską użytkownika bez dodawania osi. |
| K-406 | naprawione (`d2d3bfc`) | `nn/transformer/utils/positional_encoding.py` (`get_alibi_bias`) | ALiBi ma kształt `(1, H, T, S)` i nachylenia 2^(−8i/n) od i=1. Dodatkowe głowice biorą nieparzyste wykładniki dla 2n. Pozycje Q uwzględniają cache. |
| K-407 | naprawione (`d2d3bfc`) | `nn/transformer/attention/scaled_dot_product_attention.py` | Wspólna ścieżka w `ScaledDotProductAttention` indeksuje `rel_bias.to_compute()` różnicą i−j. Wkłady gradientu tych samych różnic sumują się. Oba rodzaje odchyleń trafiają do wyników przed softmaxem. |
| K-408 | naprawione (`d2d3bfc`) | `nn/transformer/attention/linear_attention.py` | Suma φ(K) po czasie po transpozycji ma kształt `(B, H, d, 1)`. Iloczyn z φ(Q) daje osobny mianownik dla każdego zapytania. |
| K-409 | naprawione (`d2d3bfc`) | `nn/transformer/utils/positional_encoding.py` (`apply_rope`) | Obrót sąsiednich par cech i `ops.stack` zachowują graf. Pozycje Q zaczynają się po prefiksie, całe K od zera. |
| K-410 | naprawione (`d2d3bfc`) | `nn/transformer/multihead_attention.py` | `d_kv = d_k`. Cache zawiera K i V przed powieleniem i obrotem, z `n_kv_heads` głowicami. |
| K-411 | naprawione (`6fa6b57`) | `nn/transformer/decoder_block.py` | Osobne wpisy cache dla uwagi własnej i krzyżowej zapobiegają mieszaniu kluczy celu i źródła. |
| K-412 | naprawione (`6fa6b57`) | `nn/transformer/transformer.py` | Wynikiem są logity bez dodatkowego softmaxu przed CrossEntropy (D-074). |
| K-413 | naprawione (`6fa6b57`) | `nn/transformer/transformer.py`, `utils/masks.py` | Enkoder i uwaga krzyżowa maskują klucze źródła. Dekoder łączy padding celu z przyczynowością. Przy braku indeksu paddingu nie ma maski paddingu także na GPU. |
| K-414 | naprawione (`6fa6b57`) | `nn/transformer/transformer.py` | `encoder` zwraca krotkę tylko na żądanie map uwagi. |
| K-415 | naprawione (`a3632fd`) | `nn/transformer/vit.py:76` | ModuleList przekazuje krotkę z EncoderBlock do kolejnego bloku. W obu wariantach współdzielenia wag brakuje rozpakowania po każdym bloku. Zadanie F3.19N. |
| K-416 | naprawione (`a3632fd`) | `nn/transformer/swin_transformer.py:30` | Konstruktor przekazuje embed_dim do ConvPatchEmbedding zamiast emb_dim. Pozostałe przyczyny z dawnego zbiorczego K-416 mają osobne wpisy K-515–K-520. F3.19 odsłoniło też K-505–K-513 i K-521. Zadanie F3.19N. |
| K-417 | otwarte | `train/models/nlp/gpt2.py` | `pad_idx` podawane pozycyjnie trafia do `tgt`, `generate` jest zawsze generatorem, a `concatenate(dim=)` zgłasza `TypeError`. Zadanie: F7. |
| K-418 | naprawione (`68a9255`) | `nn/layers/conv_transpose_nd.py:103–104` | Symetryczne obcięcie dla „same” dawało np. 7 zamiast 8 przy n=4, k=3, s=2. Teraz lewy brzeg wyznacza `_window_padding`, a prawy jest mniejszy o s−1 od prawego paddingu ConvND. Ujemny oznacza zera przed biasem (D-079). |
| K-419 | naprawione (`5431ac4`) | `core/tensor/utils.py` (`checkpoint`), `nn/layers/checkpoint_block.py` | Losowanie wag przed checkpoint zapobiega przesunięciu masek dropout przy rekalkulacji pierwszego kroku. |
| K-420 | naprawione (`f5166ef`) | `core/tensor/utils.py:374,393` (`checkpoint`) | Rekalkulacja nie odtwarza ustawień backendu z forwardu: urządzenia, `DTYPE` i `MIXED_PRECISION`. Gdy forward był w `with gpu_scope():`, a `backward` poza nim, segment tworzący tablicę przez `backend.xp` zgłasza błąd mieszania urządzeń. Gdy forward był w `with mixed_precision(), autocast():`, mnożenie powtarza się w float32 zamiast float16. Gdy był w `precision_scope("float64")`, stała 0,1 utworzona w segmencie powtarza się w float32 i gradient wynosi 0,100000001. Istniało przed F3.1N. Rekalkulacja odtwarza sześć pól z `_BackendScope` bez wywoływania przełączników urządzeń. W `finally` przywraca ustawienia wywołującego. |
| K-421 | naprawione w rdzeniu (F3.14b) | `core/tensor/tensor.py` (`_parent_grads`), `core/tensor/ops.py`, `core/tensor/utils.py` (`checkpoint`) | Graf bez `backward` czekał na `gc`, bo cykl `out` ↔ `_backward` przerywał dopiero `backward`. Na GPU dwie warstwy `Dense(1024)` z partią 512 przy wyłączonym `gc` zajmowały dodatkowe 28 MiB na wywołanie, także dla `model(x).detach()`. Tak `GAN.step` tworzy próbki dla dyskryminatora. W `no_grad()` graf nie powstaje. Tak samo czekał graf zbudowany w `enabled_grad()` w pierwszym przebiegu `checkpoint` (sprawdzone w F3.2aN, także przed naprawą). Pomiar F3.14 (RTX 4090, RunPod): krok `Trainer` w M2 i M3 bez przyrostu, forward + strata poza `no_grad()` 0,46–1,30 GiB na partię, przy włączonym `gc` szczyt +9,2–22,2 GiB w 40 partiach. Od F3.14b reguły wsteczne dostają gradient jako argument (D-091). `GAN.step` i `nn/gans/utils.py:76` (`detach` w karze gradientowej): F7. |
| K-422 | naprawione (`f5166ef`) | `core/tensor/utils.py:236–242,375`, `core/tensor/ops.py:3924–3926` | `checkpoint` pomija zapis losowań CuPy przy oczekującym ziarnie i tensorze GPU z domknięcia. Dla 50 jedynek na GPU z gradientem, po `use_cpu()` i `set_seed(333)`, `checkpoint(lambda: ops.dropout(x, keep_prob=0.5))` daje ten sam wynik co bez opakowania, lecz po `out.sum().backward()` 31 z 50 wartości `x.grad` różni się od `out.data`. Kolejne losowania GPU też się różnią. Sprawdzane są tylko jawne argumenty. Przy oczekującym ziarnie `_apply_pending_seed` włącza zapis przy pierwszym użyciu GPU, również z domknięcia, transferu i `gpu_scope`. Gdy generator jest już aktywny, zapis obejmuje też bezpośrednie losowania od początku segmentu. |
| K-423 | naprawione (`cc5130d`) | `core/tensor/tensor.py:27–40`, `core/tensor/utils.py:344–374,421–422,440–449` | Wewnętrzny `no_grad()` w segmencie nie odcina zależności zapisanych przez `_record_checkpoint_inputs`. Dla `u=x*x`, x=3, y=4, segment oblicza `c=2*u` w `no_grad()` i zwraca `c*y` poza nim. Po `backward` x nie ma gradientu, lecz graf u został zwolniony. Osobne `u.sum().backward()` zgłasza błąd na CPU i GPU. W PyTorchu (`use_reentrant=False`) i na `f323e7f` daje 6. Rozróżniać wyłączenie gradientów przez checkpoint i przez użytkownika podczas zbierania zależności (Z-068). Tryb gradientów rozróżnia wyłączenie przez `checkpoint` i przez użytkownika. Zapis wejść obejmuje też grafy z `enabled_grad()` w segmencie. |
| K-424 | naprawione (`f5166ef`) | `core/tensor/utils.py:251–274`, `core/backend/backend.py:319–325` | Rekalkulacja przywraca stan NumPy, lecz pozostawia zmiany `SEED` i `_CUPY_SEED_PENDING` dokonane przez segment. Na CPU segment wywołuje `set_seed(71)` i dropout. Po `set_seed(968)` między forwardem i `backward` pierwsze przełączenie na GPU używa 71 zamiast 968. Sprawdzono dalsze losowania z i bez checkpointu. Po ewentualnym zastosowaniu ziarna do globalnego generatora GPU rekalkulacja zachowuje `SEED` i `_CUPY_SEED_PENDING` i odtwarza oba w `finally`, także po wyjątku. |
| K-425 | naprawione (`cc5130d`) | `core/tensor/utils.py:440–455` | Sprzątanie prywatnego grafu zaczyna się dopiero po rekalkulacji i sprawdzeniu jej wyniku. Na CPU i GPU przy wyłączonym `gc` słaba referencja do iloczynu w segmencie pozostaje żywa po wyjątku hooka aktywacji rzucanym tylko przy włączonym autogradzie. Tak samo przy zmianie kształtu z (1,) na () podczas rekalkulacji. Objąć sprzątaniem tworzenie i walidację, śledzić lokalne węzły również przed powstaniem `re_out`. Zachować grafy zewnętrzne (Z-068). Rekalkulacja śledzi swoje tensory słabymi referencjami i zwalnia je w `finally`. |
| K-426 | otwarte | `ml/linear/logistic_regression.py:29–32,49–58` | Regresja po `3930b3f`. Dla X = [−2, −1, 1, 2] z `requires_grad=True`, etykiet [0, 0, 1, 1] i `max_iter=2` druga iteracja `fit` wpada na zwolniony graf `reshape` utworzony przed pętlą. Tak samo dla macierzy cech będącej wynikiem operacji z gradientem. CPU i GPU, bez AMP, na `f323e7f` oba przypadki kończą trening. Traktować cechy jako stałe dane estymatora i odłączyć je przed zmianą kształtu (Z-069). Zadanie: F5. |
| K-427 | naprawione (`f5166ef`) | `core/tensor/utils.py:52–64`, `tensor.py:65,179` | Dla rzeczywistego x wyrażenie `x * 1j` zgłasza `TypeError` już w przód. `_operand_dtype` rozpoznaje wyższy rodzaj `c`, ale wybiera rzeczywisty `backend.DTYPE`. PyTorch daje wynik zespolony. Wymagana promocja przy typie wywnioskowanym z `like`, bez zmiany błędu przy jawnym rzutowaniu na float (K-213). Po promocji pozostaje K-109. W F3.2 ścisły xfail, Z-070. Literał zespolony dostaje complex64 dla float16/32 i complex128 dla float64. Przy typie całkowitym lub bool decyduje `backend.DTYPE`. Jawny typ rzeczywisty nadal powoduje `TypeError` dla `1+2j`. |
| K-428 | naprawione (`879e767`) | `core/tensor/tensor.py:786–796` (`_backpropagate`) | Hook gradientu może zwrócić tablicę zespoloną, a kontrola K-109 obejmuje tylko gradient początkowy i dane tensorów. Dla x = [0,5, 2] i `(x * 2).sum()` hook `lambda g: g * 1j` na x zostawia po cichu `x.grad = [2j, 2j]`. Na wyniku pośrednim `x * 2` daje `x.grad = [0, 0]`, bo rzutowanie odrzuca część urojoną (`ComplexWarning`). CPU i GPU. PyTorch zgłasza `RuntimeError` o zmianie typu przez hook. Naprawa: sprawdzić typ wyniku hooka w pętli hooków. Wynik każdego hooka jest sprawdzany w pętli i zespolony zgłasza `RuntimeError`. |
| K-429 | naprawione (`879e767`) | `core/tensor/ops.py:1396–1401` (`_extreme_reduction`: `max`, `min`) | Regresja po `f5166ef`. Dla x = [NaN, 1, 2] wynik to NaN, ale gradient wynosi [0, 0, 0]. Przed naprawą K-350 był to NaN w całym wycinku. `torch.max(x, dim)` daje [1, 0, 0], a `torch.amax` NaN. Przyczyna: `NaN == NaN` to fałsz, więc żadna pozycja nie jest ekstremum, a `where` wybiera same zera. NaN znika z gradientu i może ominąć kontrolę kroku w AMP. CPU i GPU. Próba na kopii: `tied = (a.data == extrema) \| (xp.isnan(a.data) & xp.isnan(extrema))` daje wynik jak `torch.max`, a `tests/core` przechodzi na CPU. Pozycja NaN jest ekstremum, gdy wynik wycinka jest NaN. |
| K-430 | naprawione (`879e767`) | `core/tensor/tensor.py:12–24,87–90` | `Tensor([1+2j], dtype="float32")` i `Tensor([1+2j], dtype="int64")` dają 1 tylko z `ComplexWarning`. Tak samo bez `dtype`, bo domyślny typ jest rzeczywisty. Skalar `1+2j` zgłasza `TypeError` (K-213), PyTorch robi to także dla list. Błąd sprzed F3.2. Tablice i skalary NumPy PyTorch rzutuje na float z ostrzeżeniem, więc tu bez zmian. Konstruktor zgłasza `TypeError` dla list i krotek zespolonych przy typie całkowitym lub zmiennoprzecinkowym. |
| K-431 | naprawione (`879e767`) | `core/tensor/tensor.py:758–765`, `core/tensor/utils.py` (`checkpoint`) | Gdy zespolony jest tylko wynik pośredni wewnątrz segmentu, błąd pojawia się dopiero przy rekalkulacji. Dla `checkpoint(lambda v: ops.abs(v * 1j), x).sum() + (w * w).sum()` w zależności od kolejności składników `w.grad` zostaje wpisany przed `RuntimeError`. Bez `checkpoint` odrzucony przebieg nie zmienia gradientów. Gradient x nie powstaje w żadnym wariancie. Opisane w docstringu `checkpoint`, bez śledzenia typów w forwardzie. |
| K-432 | naprawione (`68a9255`) | `core/tensor/utils.py:460–474`, `nn/layers/conv_nd.py:79–86`, `nn/layers/conv_transpose_nd.py:31–52` | `_to_tuple` z F3.3N sprawdza również w Transpose całkowitość i minimum przed konwersją. Ułamki nie są obcinane, a wyjątek podaje nazwę i wartość. |
| K-433 | naprawione (`68a9255`) | `nn/layers/conv_nd.py:67,88`, `core/tensor/utils.py:1430` (`_normalize_groups`), `nn/layers/conv_transpose_nd.py:29–32` | `bool` jako podklasa `int` przechodził w `filters` i `groups`. Obie rodziny konwolucji i cztery operacje kolumnowe odrzucają teraz wartości logiczne, zachowując `np.int64`. |
| K-434 | naprawione (`83379c2`) | `nn/layers/maxpool2d.py:41–44`, `averagepool2d.py:48–52` | Oba konstruktory sprawdzały tylko dolną granicę paddingu. Teraz dla p > ⌊k/2⌋ zgłaszają ValueError. |
| K-435 | naprawione (`68a9255`) | `nn/layers/maxpool2d.py:24–29`, `averagepool2d.py:26–39` | MaxPool2D i AveragePool2D walidują skalary przez `_to_tuple`. Odrzucają `bool`, przyjmują `np.int64` i zachowują granicę ⌊k/2⌋ oraz „same”. |
| K-436 | naprawione (`68a9255`) | `nn/layers/maxpool2d.py:7–22`, `averagepool2d.py:7–22`, `global_averagepool2d.py:6–24` | Docstringi trzech klas poolingu opisują wzory, kształty i atrybuty w NumPy-style. MaxPool2D dzieli gradient między remisy, PyTorch wybiera jedno maksimum. |
| K-437 | naprawione (`933afd6`) | `nn/layers/batchnorm.py` | Trening dla jednej wartości na kanał zgłasza `ValueError` przed aktualizacją statystyk. Ewaluacja nadal obsługuje taki przypadek. |
| K-438 | naprawione (`558fdab`) | `nn/layers/batchnorm.py` | BatchNorm przechowuje momentum i epsilon jako float, podobnie epsilon w GroupNorm, InstanceNorm, LayerNorm i RMSNorm. Zmiana urządzenia lub dtype przed inicjalizacją nie pozostawia tablic z poprzedniego backendu. |
| K-439 | naprawione (`558fdab`) | `nn/layers/batchnorm.py` | Dla n=0 BatchNorm pomija redukcje i aktualizacje statystyk, zachowując ścieżki gradientów przez W i b. |
| K-440 | naprawione (`558fdab`) | `nn/layers/batchnorm.py` | BatchNorm sprawdza rangę przed inicjalizacją według ndim (dla 1D dopuszcza 2 lub 3), przyjmuje rzeczywiste skalary NumPy i podaje błędną wartość w komunikacie. |
| K-441 | naprawione (`558fdab`) | `nn/layers/batchnorm.py`, `batchnorm1d.py`–`batchnorm3d.py` | Docstringi BatchNorm i podklas opisują statystyki jako bufory, wpływ frozen i eval() (D-081) oraz przeliczenie momentum na konwencję PyTorcha. |
| K-442 | otwarte | `data/datasets/datasets.py:1301–1304`, `:1379–1381`, `data/datasets/utils.py:43–50` | Przy niezgodnym MD5 `load_cifar10` wywołuje `_download(url, tgz)` bez `expected_md5`. Pomocnik uznaje każdy niepusty plik za poprawny i nie sprawdza też nowego pobrania. Sonda F3.6 na tymczasowym pliku z treścią `b'bad'` potwierdziła powrót bez próby pobrania. Ten sam wzorzec ma `load_cifar100` (`datasets.py:1379–1381`). Przekazać oczekiwane MD5 do pomocnika (F6, Z-077). |
| K-443 | naprawione (`68a9255`) | `nn/layers/depthwise_separable_conv2d_transpose.py:76,78–99` | Po inicjalizacji pozostawało (filters, None, None). Warstwa separowalna zapisuje po każdym etapie pointwise kształt bez partii, także po zmianie rozmiaru wejścia. Kształt po samym `initialize()` poprawiono w K-444. |
| K-444 | naprawione (`5431ac4`) | `nn/layers/depthwise_separable_conv2d_transpose.py:43–67`, `:112` | Konstruktor sprawdza parametry przestrzenne i filters. Inicjalizacja depthwise wyznacza kształt przed forwardem. |
| K-445 | naprawione (`5431ac4`) | `nn/layers/maxpool2d.py:44–47`, `averagepool2d.py:43–46` | Wspólna walidacja skalarów obu poolingów pokazuje oryginalną wartość i opcję same dla paddingu. |
| K-446 | naprawione (F3.8a po `e01c0fa`) | `nn/layers/layernorm.py`, `groupnorm.py`, `instancenorm.py`, `rmsnorm.py`, `batchnorm.py` | Powrót do float16 przy dodawaniu epsilonu powodował przepełnienie gradientu dla małych wariancji i zerowanie wyniku dla dużych. RMSNorm przepełniał także kwadrat wejścia. Obliczenia w backend.DTYPE według D-083. |
| K-447 | otwarte | `core/tensor/parameter.py:98`, `core/tensor/tensor.py:205` | Przegląd F3.8N-C. `load_state_dict` przypisuje dane przez `data[...] = …`, więc zapisany kształt rozgłasza się do bieżącego. Stan `LayerNorm()` z wagą (4,) wczytany do `LayerNorm(axis=None)` z wagą (3, 4) daje 3 kopie wiersza bez błędu. Bias `Dense` z kształtu (1,) wypełnia wszystkie 3 elementy. Niezgodny kształt daje `ValueError` NumPy bez nazwy parametru, np. stara waga LayerNorm (1, 3, 4) przy nowej (4,). `master_grad` jest kopiowany bez kontroli kształtu. PyTorch zgłasza „size mismatch for weight” z oboma kształtami. Zadanie: F4.1 (D-123, Z-081). |
| K-448 | naprawione (F3.8a po `e01c0fa`) | `nn/layers/layernorm.py`, `groupnorm.py`, `instancenorm.py`, `rmsnorm.py` | Zmiana liczby cech lub kanałów, także na 1, daje ValueError z nazwą warstwy i oboma kształtami przed rozgłaszaniem. |
| K-449 | naprawione (`5431ac4`) | `nn/layers/layernorm.py:85`, `groupnorm.py:83`, `instancenorm.py:78`, `rmsnorm.py:70`, `batchnorm.py:146` | Pięć normalizacji kopiuje listę hooków na rzutowane wejście w autocast. |
| K-450 | naprawione (`5431ac4`) | `nn/layers/embedding.py:29` | Embedding odrzuca indeksy spoza [0, vocab_size) przed indeksowaniem CPU i GPU. |
| K-451 | naprawione (`5431ac4`) | `nn/layers/patch_embedding.py:19,26` | PatchEmbedding sprawdza podzielność H i W przy każdym wywołaniu i zgłasza ValueError. |
| K-452 | naprawione (`5431ac4`) | `nn/layers/conv_patch_embedding.py:16–17` | ConvPatchEmbedding odrzuca niepełne łatki przed konwolucją. |
| K-453 | naprawione (`6fa6b57`) | `nn/layers/embedding.py` | Hook na wyniku wyszukiwania zeruje tylko wkład pozycji paddingu. Projekcja nadal uczy ten wiersz (Z-083). |
| K-454 | naprawione (`6fa6b57`) | `nn/layers/embedding.py` | Konstruktor sprawdza dodatnie całkowite wymiary i indeks w [−V, V), odrzuca bool i normalizuje ujemny indeks (Z-083). |
| K-455 | naprawione (F3.14a, commit po `43e7779`) | `nn/layers/checkpoint_block.py` | Od F3.14d blok sprawdza potrzebę rozgrzewki tylko raz (K-473). Kontenery bez wag nie wymuszają jej w kolejnych krokach. |
| K-456 | naprawione (F3.14a, commit po `43e7779`) | `nn/layers/reshape.py` | Cel obejmuje partię. Dla (-1, *stałe) z niepustym ogonem output_shape to ogon, w innych przypadkach None (D-092). |
| K-457 | naprawione (F3.14a, commit po `43e7779`) | `nn/layers/patch_merging.py` | ValueError przed reshape zawiera L, H i W i działa też przy python -O. |
| K-458 | naprawione (`d2d3bfc`) | `nn/transformer/attention/scaled_dot_product_attention.py` | Zasłonięte logity dostają −∞. W pełni zasłonięte wiersze mają skończone logity przed softmaxem, zerowe wagi po nim i zerowy wkład do gradientu. |
| K-459 | naprawione (`d2d3bfc`) | `nn/transformer/attention/local_attention.py` | Maska rozgłaszana do `(B, H, T, S)` przed wycięciem okna. Odchylenia są wycinane w dwóch ostatnich osiach. |
| K-460 | naprawione (`d2d3bfc`) | `nn/transformer/attention/local_attention.py` | Prawa granica okna zależy od S. Przy T > S okno całkowicie poza kluczami daje zerową sumę. |
| K-461 | naprawione (`d2d3bfc`) | `nn/transformer/multihead_attention.py`, `attention/scaled_dot_product_attention.py` | Inicjalizatory projekcji i `rel_bias` stosują `_apply_param_settings()` po utworzeniu parametrów. |
| K-462 | naprawione (`d2d3bfc`) | `nn/transformer/utils/positional_encoding.py` | `get_relative_position_index` transponuje osie tablicy do `(1, 2, 0)`. Samo `WindowAttention` pozostaje w F3.19. |
| K-463 | naprawione (`d2d3bfc`) | `nn/transformer/attention/scaled_dot_product_attention.py` | Po utworzeniu `rel_bias` kernel ma `trainable=True`, więc `parameters()` i `zero_grad()` uwzględniają wagę. |
| K-464 | naprawione (`d2d3bfc`) | `nn/transformer/attention/scaled_dot_product_attention.py` | Wspólna skala `d ** -0.5` jest skalarem Pythona. Wagi uwagi i wynik na GPU zachowują float32 bez AMP. |
| K-465 | naprawione (F3.14a, commit po `43e7779`) | `nn/transformer/attention/linear_attention.py` | Gdy mianownik jest zerem, bezpieczny dzielnik 1 i wybór zera odcinają gradient bez przepełnienia float16. Dla niezerowych mianowników zachowano +1e-6, także dla mapy identity. |
| K-466 | naprawione (`6fa6b57`) | `nn/transformer/multihead_attention.py` | MHA z kontekstem pomija rotary, ALiBi i relative, a cache przechowuje K i V źródła raz (D-085). |
| K-467 | naprawione (F3.14a, commit po `43e7779`) | `nn/transformer/attention/linear_attention.py` | Maska kluczy rozgłaszana do (B, S) albo (B, 1, 1, S) trafia na oś S kluczy. Zależność od głowy lub zapytania daje ValueError z kształtem. |
| K-468 | naprawione (F3.14a, commit po `43e7779`) | `nn/transformer/attention/scaled_dot_product_attention.py`, `nn/transformer/multihead_attention.py` | D-086. Przycięcie i − j do ±c sumuje gradienty w skrajnych komórkach. MHA przyjmuje max_len=None na końcu sygnatury i respektuje szerokość zapisanej tabeli. |
| K-469 | naprawione (`6fa6b57`) | `nn/transformer/transformer.py` | Przy dekodowaniu z cache pozycje learnable i sinusoidal oraz maska przyczynowa uwzględniają długość prefiksu. |
| K-470 | otwarte | `train/models/nlp/gpt2.py:71`, `train/models/nlp/llama.py:63`, `train/models/nlp/t5.py:56-61` | Przegląd F3.11N-C. `generate` podaje w każdym kroku całą sekwencję razem z cache. `Transformer.forward` traktuje wejście jako nowe tokeny po prefiksie z cache, więc prefiks się dubluje, pozycje przesuwają, a po kilku krokach przekroczony jest `max_len`. Błąd był też przed F3.11N (cache doklejał całą sekwencję). `T5.generate` rozpakowuje dwie wartości z `Transformer.decoder`, który zwraca trzy, i traktuje stany ukryte jako logity. Poprawka: przy cache podawać tylko nowe tokeny, w T5 dodać projekcję. Zadanie: F7, razem z K-417. |
| K-471 | otwarte | `nn/transformer/transformer.py:220-223`, `nn/layers/base_layer.py:116-135` | Przegląd F3.11N-C. Stan `Transformer` zapisuje wspólną W pod `enc_embedding`, `dec_embedding` i `linear` (zgodnie z F4/D-065: moduł współdzielony pod każdą ścieżką). Gdy kopie się różnią, świeży model bierze W z `enc_embedding`, a zainicjalizowany z `linear`, bo wczytuje kolejno do tego samego parametru. Sprawdzone: stan z `linear.W + 1` daje różne modele zależnie od tego, czy model był już uruchomiony. Dotyczy tylko niespójnego stanu, np. ręcznie zmienionego. Zadanie: F4.1 (D-123: różne kopie dają `ValueError` z obiema ścieżkami). |
| K-472 | naprawione (F3.14c) | `scripts/remote_gpu.py` (`ssh_command`) | Klient SSH z Gita odrzucał cudzysłowy w `UserKnownHostsFile` dla ścieżki bez spacji (kod 255). Skrypt poprzedza spacje znakiem `\` i pomija cudzysłowy. Test regresji w `tests/scripts/test_remote_gpu.py`, wyniki w §1. |
| K-473 | naprawione (F3.14d, commit po `d1f4ec8`) | `nn/layers/checkpoint_block.py` | Warunek z K-455 pomijał leniwe wagi MHA, bo ma ona podwarstwę. Inicjalizacja przesuwała losowania dropoutu. Blok sprawdza także warstwy z dziećmi, tylko przy pierwszym forwardzie. |
| K-474 | naprawione (F3.14d, commit po `d1f4ec8`) | `nn/transformer/multihead_attention.py` | Konstruktor odrzuca błędne max_len z podaniem wartości. Akceptuje None i dodatnie liczby całkowite, także NumPy, wyklucza bool. |
| K-475 | zamrożone | `quantization/utils.py:187–191` (`fake_quantize_4bit`) | K-198 zasłania osobny błąd reguły STE. Reguła zwraca gradient, ale nie dopisuje go do gradientu wejścia. Przed F3.14b silnik wywołałby ją bez wymaganego argumentu. Po F3.14b dostaje argument, ale `_parent_grads` odczytuje wkłady z rodziców. W izolacji oryginalna reguła na krawędzi z jednym rodzicem przy gradiencie 1 pozostawia `x.grad` równe `None` zamiast 1. Do uwzględnienia po odmrożeniu (D-009). |
| K-476 | naprawione (F3.14d, commit po `d1f4ec8`) | `nn/transformer/encoder_block.py:22`, `decoder_block.py:52`, `transformer.py:71–112` przed zmianą | D-095. Bloki przyjmują teraz max_len i przekazują je do uwagi własnej. Przy pierwszej długości 3 i max_len=8 tabela ma szerokość 15 zamiast 5. |
| K-477 | naprawione (F3.15a, `94f9eaa`) | `nn/layers/base_layer.py:99–114`, `nn/layers/recurrent_base.py:125–127`, `nn/layers/convlstm.py:126–129` | Przegląd F3.15N-C. W trybie stateful `h_state` (oraz `c_state` w ConvLSTM, para (h, c) w LSTM) to Tensor, więc `_named_state_items` zapisuje go w `state_dict()`, wbrew pkt 5 promptu F3.15 (stan nie należy do stanu warstwy, jak w Keras i PyTorch). Skutki: świeża warstwa nie ma własnych parametrów, więc wczytany stan trafia do `_pending_state` i nigdy nie jest użyty, a potem wraca w kolejnym `state_dict()`. Wczytanie do używanej warstwy z inną partią kończy się `ValueError: could not broadcast` (np. stan (2, 4) do (5, 4)). Poprawka: warstwy rekurencyjne pomijają `h_state` i `c_state` przy zapisie i odczycie. Zadanie: F3.15a (D-098). |
| K-478 | naprawione (F3.15a, `94f9eaa`) | `nn/layers/recurrent_base.py:100–104`, `nn/layers/convlstm.py:95–97` | Przegląd F3.15N-C. Tryb stateful i jawny `initial_state` nie sprawdzają kształtu stanu. Zapisany stan partii 1 przy partii 3 cicho rozgłasza stan próbki 0 na wszystkie próbki (RNN, LSTM, GRU), a 2 → 3 kończy się błędem rozgłaszania NumPy bez wskazówki. ConvLSTM przy zmianie partii albo H, W zgłasza błąd `concatenate`. Poprawka: `ValueError` z oboma kształtami i wskazaniem `reset_state()`, jak w Keras. Zadanie: F3.15a (D-098). |
| K-479 | naprawione (F3.15a, `94f9eaa`) | `nn/layers/rnncell.py:84–88`, `lstmcell.py:122–127`, `grucell.py:110–115`, `convlstm_cell.py:58`, `core/tensor/parameter.py:183` | Przegląd F3.15N-C. Komórki wołają `to_compute()` w każdym kroku czasu, a poza `autocast` robi ono `master.clone()` (w `autocast` `astype`). Graf sekwencji trzyma więc T kopii wszystkich wag: LSTM 256 → 256, N = 8, GTX 1060 float32: 2,26 MB na krok przy 2,01 MB wag i ok. 0,09 MB bramek i stanów (przy T = 100 228 MB zamiast ok. 10 MB). Wynik i gradienty są poprawne, a pamięć wraca po `backward` lub `del`. Poprawka: kopie wag raz na sekwencję w `RecurrentBase` (komórka przyjmuje gotowe wagi). ConvLSTM zostaje, bo wagi to 0,3% pamięci kroku (D-098). Test: liczba wywołań `to_compute` w jednym forwardzie równa liczbie parametrów (dziś T × liczba parametrów). Zadanie: F3.15a (D-098). |
| K-480 | naprawione (F3.26N, `9c27d51`) | `nn/layers/recurrent_base.py:25–29,132–140` | F3.15a-C, potwierdzone F3.26. LSTM rozpakowuje pojedynczy tensor (2, 4) jako dwa wiersze. Dla N=3 oraz krotek długości 1 i 3 zgłasza błąd rozpakowania. W parze o złym kształcie podaje oba kształty bez nazwy h albo c. D-099 wymaga ValueError z informacją o parze (h, c) albo nazwą błędnego elementu. F3.26N. |
| K-481 | naprawione (F3.16, `73cf3c0`) | `nn/gans/ganloss.py:24` | F3.16, za K-231. W autocast na GTX 1060 (`7338cdc + uncommitted changes`, kopia z poprawionymi konstruktorami i eksportem) strata D we wszystkich czterech trybach wraca w float16. Suma lub różnica redukcji float32 ponownie trafia do float16, podobnie negacja średniej dla G w hinge. Cała funkcja celu powinna działać w precyzji redukcji. |
| K-482 | naprawione (F3.25N, `452c213`) | `nn/loss/loss.py:177,204,233,258,285,354` (`Dice`, `Focal`, `Huber`, `IoU`, `KLDivergence`, `Triplet`), `nn/loss/loss.py:105` (`CosineSimilarity`) | Przegląd F3.16-C. Konstruktory strat nie sprawdzają argumentów. Na CPU: `Huber(delta=-1)` daje ujemną stratę (−2,5), a `Huber(delta=0)` zero i zerowy gradient bez ostrzeżenia. `Focal(gamma=-0.5)` daje NaN w wartości i gradiencie dla pewnej, poprawnej predykcji (bce = 0, 0 ** −0,5 = inf). `Dice(smooth=0)` z pustą maską i zerową predykcją daje NaN (0/0), a `KLDivergence(eps=0.6)` odwraca przedział obcięcia [eps, 1 − eps]. D-100 rozstrzyga zakresy. F3.25 potwierdza brak 26 walidacji i opisu NaN w Dice (`loss.py:167–175`). |
| K-483 | naprawione (F3.17N, `5257bef`) | `nn/resblocks/bottleneck_resblock.py:13,15` | F3.17 wymaga oryginalnego ResNet v1. Przy stride 2 kod próbkuje w 3×3 jak [TorchVision v1.5](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html), a v1 już w pierwszej 1×1. Kształt jest identyczny, lecz 3×3 widzi innych sąsiadów. Bez normy różnica jest widoczna na CPU i GPU, z normą najpierw K-401. F3.17N przenosi stride do pierwszej 1×1. D-101 wraca do v1.5 (K-489, F3.17a). |
| K-484 | naprawione (F3.17a, D-101) | `nn/resblocks/base_resblock.py:42–46`, `preact_resblock.py:34–39` | Przegląd F3.17N-C. Projekcja w `PreActResBlock` dostaje surowe x i ma BN po konwolucji 1×1 (BN dodało F3.17N wg K-401). Publikacja v2 (He i in. 2016, dodatek: „when pre-activation is used, these projection shortcuts are also with pre-activation”; §4: „the inputs to all weight layers have been normalized”) i implementacje referencyjne rzutują relu(bn1(x)) samą konwolucją 1×1. Wynik i parametry różnią się od v2 (+2·C w projekcji). Wyrocznia F3.17 powiela formę biblioteki. Poprawka po decyzji: PreAct liczy `relu(norm1(x))` przed skrótem i podaje to projekcji bez normy, a skrót tożsamościowy dostaje x. |
| K-485 | naprawione (F3.17a, D-101) | `nn/resblocks/wide_resblock.py:5–46` | Przegląd F3.17N-C. `WideResBlock` to poszerzony Basic z post-activation i BN w projekcji. Blok WRN (Zagoruyko i Komodakis 2016, kod referencyjny `block` w `pytorch/resnet.py`) jest pre-activation: BN-ReLU-conv dwa razy, projekcja 1×1 bez BN na relu(bn0(x)), bez końcowej aktywacji, opcjonalny dropout między konwolucjami. Docstring zapowiada blok „used in WideResNet architectures”. Prompt F3.17 wymagał wyroczni według publikacji, a test powiela formę biblioteki (zapisane w STATUS F3.17). WRN-28-10 `conv2[0]`: 256 960 parametrów bez biasów wobec 256 352. |
| K-486 | naprawione (F3.17a, D-101) | `nn/resblocks/base_resblock.py:43`, `basic_resblock.py:22,24`, `bottleneck_resblock.py:28,30,32`, `preact_resblock.py:25,27`, `resnext_block.py:27,29,31`, `seres_block.py:24,26`, `wide_resblock.py:28,30` | Przegląd F3.17N-C. Konwolucje bezpośrednio przed normą mają bias. Przy BN w treningu gradient biasu wynosi analitycznie 0 (średnia partii go odejmuje), a w ewaluacji pochłania go `running_mean`, więc to zbędne parametry, na które działa tylko weight decay. ResNet-18 z bloków ma o 4 736, a ResNet-50 o 26 496 parametrów więcej niż torchvision (`bias=False`), co psuje test liczby parametrów w F7 i wczytanie wag torchvision 1:1. W PreAct bias `conv1` przed `norm2` też jest zbędny, a `conv2` przed sumą nie. Poprawka (D-101): `bias=norm_layer is None` we wszystkich konwolucjach bloków i projekcji, jak w implementacjach referencyjnych. |
| K-487 | naprawione (F3.17a, D-101) | `nn/resblocks/resnext_block.py:23,25` | Przegląd F3.17N-C. Domyślne `bottleneck_ratio=4` daje szerokość wewnętrzną `filters // 4`. ResNeXt-50 32×4d (Xie i in. 2017, tabela 1; torchvision) ma `filters // 2` w każdym etapie, a `bottleneck_ratio=2` odtwarza torchvision co do parametru (25 028 904). Przy domyślnych argumentach `ResNeXtBlock(64)` daje 16 kanałów przy 32 grupach i zgłasza błąd dopiero w pierwszym forwardzie. Zmiana domyślnej wartości to zmiana API: D-101 ustala `bottleneck_ratio=2`. |
| K-488 | naprawione (F3.17a, D-101) | `nn/resblocks/base_resblock.py:24–33,42`, `seres_block.py:31`, `resnext_block.py:25,29` | Przegląd F3.17N-C. Konstruktory bloków nie sprawdzają argumentów (AGENTS.md §6.1). `SEResBlock(8)` (domyślne `reduction=16`) kończy się w `Dense` błędem „nodes must be a positive integer, got 0” bez wskazania `reduction`. Podzielność szerokości przez `groups` w ResNeXt sprawdza dopiero `Conv2D` w pierwszym forwardzie. Przy `use_shortcut=False` blok i tak buduje projekcję, a jej 4 parametry nie dostają gradientu (SGD je pomija). Poprawka: `ValueError` w `__init__` (`filters`, `strides`, `reduction`, `groups`) i brak projekcji, gdy skrót jest wyłączony. |
| K-489 | naprawione (F3.17a, D-101) | `nn/resblocks/bottleneck_resblock.py:28,30` | Przegląd F3.17N-C, decyzja D-101. F3.17N (K-483) przeniosło stride do pierwszej 1×1 (ResNet v1). D-101 wybiera v1.5 ze stride w 3×3, jak torchvision, z którego pochodzą publiczne wagi. Liczba parametrów bez zmian, a 3×3 widzi innych sąsiadów. Test `test_residual` i `test_no_norm` oczekują dziś v1. Poprawka: stride w `conv2`, docstring „ResNet v1.5 (torchvision)”. |
| K-490 | otwarte | `train/models/vision/resnet.py:12–15,21–23` | Przegląd F3.17a-C. Łodyga i głowa `ResNet` podają moduły do `ModuleList` pozycyjnie, a `ModuleList.__init__(modules=None)` (`nn/container.py:10`) przyjmuje jedną listę. `ResNet18()`, `ResNet50()` i `ResNeXt50()` z domyślnym `stem=True` kończą się `TypeError: ModuleList.__init__() takes from 1 to 2 positional arguments but 5 were given` (CPU, `cc58ac4`), zanim dojdą do K-233. Poprawka: `Sequential(...)` albo `ModuleList([...])`. Zadanie: F7. |
| K-491 | otwarte | `train/models/vision/resnet.py:38–43` | Przegląd F3.17a-C. `_zero_init_residual` wywołuje `m.norm2.zero_init()`, a `zero_init` w BatchNorm to flaga konstruktora (`nn/layers/batchnorm.py:74`), więc konstruktor kończy się `TypeError: 'bool' object is not callable`. Ponadto `hasattr(m, "norm2")` jest prawdziwe także dla Bottleneck i ResNeXt (mają `norm2`), więc gałąź `norm3` nigdy się nie wykona. Torchvision zeruje ostatnią normę gałęzi (`bn2` w Basic, `bn3` w Bottleneck) i tylko przy `zero_init_residual=True` (domyślnie False). Bez normy (`norm2 is None`) wywołanie też padnie. Zadanie: F7 (decyzja o domyślnym zerowaniu przy teście L1). |
| K-492 | otwarte | `train/models/vision/resnet.py:12` | Przegląd F3.17a-C. Konwolucja 7×7 łodygi ma bias przed BN, wbrew D-101 (K-486) i torchvision (`bias=False`). Po obejściu K-233, K-490 i K-491 w sondzie: ResNet-18 11 689 576 i ResNet-50 25 557 096 parametrów, o 64 więcej niż torchvision (11 689 512, 25 557 032). Bloki i głowa są zgodne. Poprawka: `Conv2D(64, 7, strides=2, padding=3, bias=False)`. Zadanie: F7. |
| K-493 | otwarte | `train/models/vision/resnet.py:18–21,30–35,74` | Przegląd F3.17a-C, skutek D-101 (c). `ResNeXt50` buduje etapy z `filters` 64, 128, 256, 512 jak dla Basic/Bottleneck, a w `ResNeXtBlock` `filters` to liczba kanałów wyjściowych. Przy nowym domyślnym `bottleneck_ratio=2` powstają szerokości 32, 64, 128, 256 w 32 grupach (32×1d … 32×8d) i wyjście 512 kanałów: 1 971 400 parametrów zamiast 25 028 904 (sonda po obejściu K-233, K-490, K-491). Przed D-101 (ratio 4) model padał w pierwszym forwardzie (16 kanałów na 32 grupy), teraz działa po cichu ze złą architekturą. Poprawka: etapy ResNeXt z `filters` 256·2^i (`ResNeXtBlock(256)` to pierwszy etap ResNeXt-50 32×4d, docstring bloku). Bloki złożone tak w sondzie dają dokładnie 25 028 904. Zadanie: F7. |
| K-494 | otwarte | `nn/resblocks/base_resblock.py:28–31` | Przegląd F3.17a-C, drobne. `_positive_int` sprawdza `isinstance(value, int)`, więc odrzuca liczby całkowite NumPy: `BasicResBlock(np.int64(8))` → `ValueError: filters must be a positive integer, got np.int64(8)`, a `Conv2D(np.int64(8), 3)` i `Dense(np.int64(8))` działają (`numbers.Integral`, `nn/layers/conv_nd.py:67`, `dense.py:62`). Odstępstwo od stylu rodziny (AGENTS.md §6.1). Poprawka: `isinstance(value, Integral)` przy zachowanym wykluczeniu `bool`, test z `np.int64`. Zadanie: F7, razem z K-490–K-493 (Z-101). |
| K-495 | naprawione (F3.18N, `12d8cb3`) | `nn/inception/inception_v2_block.py:27–56`, `inception_resnet_block.py:27–45`, `inception_resnext_block.py:26–36` | Każde wywołanie _make_conv_layers dostaje norm_layer i activation z konstruktora. |
| K-496 | naprawione (F3.18N, `12d8cb3`) | `nn/inception/inception_resnet_block.py:54`, `inception_resnext_block.py:44` | Skrót to x przy zgodnych kanałach lub projekcja 1×1 przy różnych. Skala mnoży tylko połączone gałęzie. F3.18a zastępuje ten kontrakt przez D-102 (K-499). |
| K-497 | naprawione (F3.18N, `12d8cb3`) | `train/trainer.py:40–47,161,169`, `train/scheduler_manager/scheduler_manager.py:29–32` | Trainer rejestruje harmonogramy głowic i global_scheduler na początku train przez SchedulerManager.register. |
| K-498 | naprawione (F3.18a, D-102) | `nn/inception/inception_v1_block.py:6`, `inception_v2_block.py:6–17`, `inception_resnet_block.py:7–19`, `inception_resnext_block.py:7–19`, `inception.py:7–11` | Przegląd F3.18N-C, drobne (AGENTS.md §6.2). `InceptionV1Block` nie ma docstringu. Docstringi pozostałych bloków nie podają publikacji ani odstępstw: domyślny BatchNorm w V1 (GoogLeNet go nie ma), V2 z parami 1×3/3×1 i 1×5/5×1 zamiast modułu z rys. 6 „Rethinking” (n = 7, podwójna gałąź) i z max pool zamiast avg, Inception-ResNet z gałęzią 5×5 i bez liniowej 1×1 (K-499), InceptionResNeXt jako własne połączenie bez publikacji. Domyślne `cardinality=32` wymaga szerokości 3×3 podzielnych przez 32, czego docstring nie mówi. Format to proza, a nie NumPy-style (`Parameters`, `Attributes`) jak w `nn/layers/dense.py`. Zadanie F3.18a (D-102 d). |
| K-499 | naprawione (F3.18a, D-102) | `nn/inception/inception.py:43–62`, `inception_resnet_block.py:34–55`, `inception_resnext_block.py:33–46` | Przegląd F3.18N-C. Inception-ResNet-A (Szegedy i in. 2017, rys. 10 i 16) kończy gałąź residualną liniową konwolucją 1×1 bez aktywacji, która dopasowuje kanały do wejścia, a skrót jest tożsamościowy. Tu każda gałąź kończy się BN + ReLU, a `_ResidualInception` dodaje `scale·cat(gałęzie)` wprost. Residuum jest więc nieujemne (przy `activation="relu"`) i blok może tylko zwiększać aktywacje: `relu(x + 0,1·r)`, r ≥ 0. Projekcja skrótu (kontrakt F3.18, K-496) powstaje leniwie w pierwszym forwardzie, więc przed nim `set_param`, `freeze` i `count_parameters` jej nie widzą. Ten sam schemat w InceptionResNeXt. D-102 (a), zadanie F3.18a. |
| K-500 | naprawione (F3.18a, D-102) | `nn/inception/inception_v1_block.py:16`, `inception_v2_block.py:36–66`, `inception_resnet_block.py:37–55`, `inception_resnext_block.py:36–46` | Przegląd F3.18N-C. Konwolucje gałęzi przed `BatchNorm2D` mają bias: V1 domyślnie `bias=True`, a V2, Inception-ResNet i InceptionResNeXt nie mają tej opcji. Centrowanie BN znosi bias, więc to zbędne parametry z zerowym gradientem (jak K-486 w ResBlockach, D-101). torchvision (`BasicConv2d`) używa `bias=False`. D-102 (b), zadanie F3.18a. |
| K-501 | naprawione (F3.18a, D-102) | `nn/deepsupervision/auxiliary_classifier.py:23,49` | Przegląd F3.18N-C, drobne, kod sprzed F3.18N. `self.weight = xp.array(weight, dtype=backend.DTYPE)` utrwala urządzenie i typ z chwili konstrukcji. Głowica zbudowana na CPU w float64, użyta po `use_gpu()` i `set_dtype("float32")`, daje stratę w float64 (sonda: `cupy.ndarray float64`), bo `loss *= weight` promuje typ. `DeepSupervision.global_weight` jest liczbą Pythona i `FixedStep` działa na nim tak samo, więc wystarczy `float(weight)`. D-102 (c), zadanie F3.18a. |
| K-502 | otwarte | `train/models/vision/googlenet.py:15,49–68` | Przegląd F3.18a-C. `ConvBlock` ma domyślne `bias=True` i nie wiąże go z `norm_layer`, więc konwolucje łodygi `conv1`, `conv2a` i `conv2b` mają 320 biasów przed BN (64 + 64 + 192), wbrew D-102 (b) i torchvision (`BasicConv2d`, `bias=False`). Jak K-492 w ResNecie. Po D-102 bloki Inception nie mają już biasów przy normie, więc to jedyne zbędne biasy modelu. Poprawka: `bias=None` w `ConvBlock` oznaczające `norm_layer is None`, jak `InceptionV1Block`. Zadanie: F7, zadanie N dla GoogLeNet (Z-104). |
| K-503 | otwarte | `train/models/vision/googlenet.py:71–146` | Przegląd F3.18a-C. Liczba parametrów różni się od torchvision 0.20.1: z BatchNorm2D 7 006 152 wobec 6 624 904 (`aux_logits=False`), bez normy 6 998 552. Różnicę 381 248 wyjaśniają K-502 (320) i gałąź „5×5”: zoo buduje 5×5 jak GoogLeNet (Szegedy i in. 2015, tab. 1), a torchvision 3×3 („known bug”, zachowany dla zgodności wag), 595 200 − 214 272 = 380 928 wag w dziewięciu blokach. Wagi torchvision nie dadzą się więc wczytać do `InceptionV1Block`. Inne różnice bez wpływu na liczbę parametrów, ważne przy wczytaniu wag: BN `eps=1e-3` (tu 1e-5), max pool z `ceil_mode=True` bez paddingu (tu `padding=1`, inne okna przy tym samym kształcie), ostatni pool 2×2 (tu 3×3), domyślne głowice pomocnicze (13 004 888 parametrów), dropout 0,2 (tu `keep_prob=0.6` jak w publikacji), `transform_input`. Właściciel wybrał wariant torchvision (D-103): jądro 3×3 przez `kernel_5x5` w `InceptionV1Block`, `ceil_mode` w poolingu, 6 624 904 parametrów. Zadanie: F7, zadanie N dla GoogLeNet (Z-104). |
| K-504 | otwarte | `nn/inception/inception_v2_block.py:6–13` | Przegląd F3.18a-C, drobne (AGENTS.md §6.2). Docstring `InceptionV2Block` mówi „Pooling defaults to max pooling”, ale nie podaje, że to odstępstwo: Inception-v3 i torchvision (`InceptionA`–`InceptionE`) używają w gałęzi pool average pooling (K-498, D-102 d). Poprawka: jedno zdanie w docstringu. Zadanie: F7, zadanie N dla GoogLeNet razem z K-502 i K-503 (Z-104). |
| K-505 | naprawione (`a3632fd`) | `nn/transformer/swin_block.py:21,27` | Pomocniki podziału i składania nie przyjmują self i nie są statyczne. Wywołanie przez blok dodaje argument i kończy się TypeError. F3.19N. |
| K-506 | naprawione (`a3632fd`) | `nn/transformer/utils/masks.py:46,59` | Maska przypisuje identyfikatory regionów przez indeksowanie Tensor, który nie obsługuje zapisu. Na kopii zapis do tablicy bez grafu. F3.19N. |
| K-507 | naprawione (`a3632fd`) | `nn/transformer/attention/window_attention.py:40,52` | Dla tensora 4D transpose wymaga pełnej permutacji. Zamiany dwóch osi jak w torch dają błąd liczby osi przy K i przy scalaniu głów. F3.19N. |
| K-508 | naprawione (`a3632fd`) | `nn/transformer/attention/window_attention.py:48` | Maska ma jedno okno na pozycję w obrazie. Dodawanie po wstawieniu osi głów daje (6,1,4,4) wobec (12,2,4,4) dla dwóch obrazów. Rozdzielić osie obrazów i okien przed dodaniem. F3.19N. |
| K-509 | naprawione (`a3632fd`) | `nn/transformer/attention/window_attention.py:22–27` | initialize pomija _apply_param_settings(). relative_bias_table ignoruje frozen, decay_exempt i lr_scale. F3.19N. |
| K-510 | naprawione (`a3632fd`) | `nn/transformer/swin_transformer.py:42–43,57–60` | initialize dostaje (B,L,C) po projekcji. Odczytuje C jako bok obrazu i zakłada kwadrat. Dla boku 16, łatki 2 i C=8 wylicza 4×4 zamiast 8×8. F3.19N. |
| K-511 | naprawione (`a3632fd`) | `nn/transformer/swin_transformer.py:73–74` | Końcowa redukcja zakłada mapę 4D. transpose(1,2) nie permutuje trzech osi, a po poprawieniu permutacji GlobalAveragePool2D nadal nie obsługuje sekwencji 3D. Potrzebna średnia po tokenach. F3.19N. |
| K-512 | naprawione (`a3632fd`) | `nn/transformer/swin_transformer.py:34,72` | Przy norm_layer=None model przechowuje None, potem wywołuje je jak warstwę. Test sprawdza średnią bez końcowej normy. F3.19N. |
| K-513 | naprawione (`a3632fd`) | `nn/transformer/swin_transformer.py:46–50` | Własna klasa norm_layer trafia tylko do ostatniej normy. Bloki ignorują ją mimo argumentu norm_layer w SwinBlock. F3.19N. |
| K-514 | naprawione (`a3632fd`) | `nn/layers/positional_encoding.py:47–49,63–66,75` | Na GTX 1060 (77a1d4e + uncommitted changes, kopia po K-415) sinusoidy z arange są float64. Dodanie ich do float32 promuje wyjście ViT do float64. Na kopii rzutowanie sinusoid na typ wejścia przywróciło float32. Wdrożono w F3.19N (D-104, Z-105). |
| K-515 | naprawione (`a3632fd`) | `nn/transformer/swin_transformer.py:49–50` | Przesunięcie zależy od numeru etapu zamiast od numeru bloku w etapie. Dla depths=[2,1], M=2 wychodzi [[0,0],[1]] zamiast [[0,1],[0]]. F3.19N. |
| K-516 | naprawione (`a3632fd`) | `nn/transformer/swin_transformer.py:27,46–50 i swin_block.py:19` | mlp_ratio jest zapisane, ale MLP zawsze ma 4C. Dla 1,5 i C=8,16 szerokości mają wynosić 12,24. F3.19N. |
| K-517 | naprawione (`a3632fd`) | `nn/transformer/swin_block.py:24,30 i utils/masks.py:29` | Podział i odtwarzanie okien używają nieistniejącego Tensor.permute. Potrzebna permutacja (0,1,3,2,4,5). F3.19N. |
| K-518 | naprawione (`a3632fd`) | `nn/transformer/swin_block.py:37` | Wynik reshape jest porzucony, więc podział dostaje (B,L,C) zamiast (B,H,W,C). F3.19N. |
| K-519 | naprawione (`a3632fd`) | `nn/transformer/swin_block.py:40,54` | Oba wywołania ops.roll używają shifts zamiast shift. Pierwsze zatrzymuje każdy blok przesunięty. F3.19N. |
| K-520 | naprawione (`a3632fd`) | `nn/transformer/utils/masks.py:67 i attention/window_attention.py:48` | Tensor nie ma unsqueeze. Potrzebne osie jednostkowe dla różnic identyfikatorów i rozgłaszania maski. F3.19N. |
| K-521 | naprawione (`a3632fd`) | `nn/transformer/swin_transformer.py:59–64` | Siatkę wyznacza tylko pierwsza inicjalizacja. Po zmianie obrazu z 16×16 na 8×16 trzeba zaktualizować H i W bez ponownego tworzenia wag. F3.19N. |
| K-522 | naprawione (`d8d314d`) | `nn/transformer/swin_transformer.py:79`, `nn/transformer/swin_block.py:51–53` | Blok przesunięty przesuwa okna także wtedy, gdy krótszy bok siatki etapu równa się oknu. Oryginalny kod Swin (microsoft/Swin-Transformer, `SwinTransformerBlock`) ustawia wtedy `shift_size = 0`, a torchvision zeruje przesunięcie osobno dla każdej osi, na której okno pokrywa siatkę. Przy oknie równym siatce przesunięcie z maską tylko odcina część par tokenów, a oryginał liczy pełną uwagę. Przegląd F3.19N-C (CPU float64, GTX 1060 float32, `811561d (clean)`): obraz 16×16 i 16×32, łatka 2, okno 4, siatki etapu 2 4×4 i 4×8. Wynik różni się od referencji o 0,22 i 0,29, gradienty też. Przy wyłączonej regule różnica wynosi 1e-15. Dotyczy Swin-T przy 224×224: etap 4 ma siatkę 7×7 i okno 7, przesunięcia `[0, 3]` zamiast `[0, 0]`. Zadanie F3.19a (D-105). |
| K-523 | naprawione (`d8d314d`) | `nn/transformer/swin_block.py:49,58`, `nn/transformer/utils/masks.py:102` | Siatka mniejsza od okna albo bok niepodzielny przez okno kończy się surowym błędem NumPy, np. `cannot reshape array of size 64 into shape (1,0,4,0,4,16)` dla siatki 2×2 i okna 4, albo `(1,1,4,1,4,8)` dla 6×6. Docstring `SwinTransformer` wymaga całych okien, ale błąd nie podaje etapu, siatki ani okna. Oryginał przy siatce nie większej od okna zmniejsza okno do siatki (Q-26). Potrzebny czytelny `ValueError` w `SwinBlock.forward`. Zadanie F3.19a (D-105). |
| K-524 | naprawione (`d8d314d`) | `nn/transformer/vit.py:56–61,106–108`, `nn/layers/positional_encoding.py:59–60,71` | ViT przyjmuje obraz o innym rozmiarze niż `img_size`. Mniejszy albo prostokątny obraz dostaje bez ostrzeżenia pierwsze pozycje jednowymiarowej tabeli, więc położenia 2D się nie zgadzają. Dla `img_size=6` i obrazu 4×4 łatka (1, 0) dostaje pozycję łatki (0, 2) z siatki 3×3. Publikacja ViT (§3.2, „Fine-tuning and higher resolution”) interpoluje tabelę w 2D. Większy obraz zgłasza `Sequence length 17 exceeds max_len=10`, bez rozmiaru obrazu i `img_size`. `test_vit` (bok 4 przy `img_size=6`) utrwala obcinanie tabeli. Zmiana kontraktu wymaga decyzji (Q-25) i zmiany testu w zadaniu T. Zadanie F3.19a (D-105). |
| K-525 | otwarte (F7) | `nn/layers/conv_patch_embedding.py:29`, `nn/layers/patch_embedding.py:31` | Projekcja łatek nie ma biasu. W ViT (Dosovitskiy i in.) i w oryginalnym Swin projekcja łatek ma bias. `SwinTiny(4)` ma 28 288 258 parametrów, a oryginał 28 288 354 (różnica 96 = bias przy C=96). Liczby z referencji torch z przeglądu F3.19N-C zgodne z torchvision: Swin-T 28 288 354, Swin-S 49 606 258, Swin-B 87 768 224. Bez tego test liczby parametrów L1 w F7 się nie zgodzi. Zadanie F7 (D-106). |
| K-526 | naprawione (`d8d314d`) | `nn/transformer/attention/window_attention.py:180` | `relative_bias_table` startuje z N(0, 1). Oryginalny Swin używa `trunc_normal_(std=0.02)`. Odchylenia rzędu 1 przy logitach uwagi rzędu 1 na starcie silnie faworyzują wybrane przesunięcia. Wartości i gradienty nie są błędne, ale inicjalizacja odbiega od publikacji. Zadanie F3.19a (D-105). |
| K-527 | otwarte (drobne, F7) | `train/models/vision/swin.py:40,51,62` | `SwinTiny`, `SwinSmall` i `SwinBase` wymagają pozycyjnego `patch_size` bez wartości domyślnej, więc `SwinTiny()` zgłasza `TypeError`, choć wszystkie warianty publikacji mają łatkę 4. Klasy zoo nie mają docstringów. Zadanie F7 (D-106). |
| K-528 | otwarte (drobne, F7) | `nn/transformer/swin_block.py:63–65` (błąd), `swin_transformer.py:103–125` (miejsce kontroli) | Błąd siatki niepasującej do okna podaje siatkę i okno, ale nie etap, rozmiar obrazu ani warunek. Obraz 8×8 przy łatce 2, oknie 4 i dwóch etapach daje `Cannot tile grid 2x2 with window_size=4. Choose an image size that fits whole windows at every stage.`, a Swin-T przy 192×192 `Cannot tile grid 48x48 with window_size=7…`. Prompt F3.19a chciał w radzie rozmiaru obrazu, przy którym każdy etap ma całe okna. `SwinBlock` nie zna łatki ani liczby etapów. `SwinTransformer` może sprawdzić obraz przed łatkami: każdy bok musi być wielokrotnością `patch_size·window_size·2^(etapy−1)` (16 w teście, 224 dla Swin-T), i podać najbliższe poprawne rozmiary. Wartości i gradienty poprawne. Przegląd F3.19a-C. Zadanie N dla Swin w F7, z zakresem rozszerzonym o `swin_transformer.py` (Z-108, D-107). |
| K-529 | naprawione (`db7e63d`) | `nn/optim/optimizers/lamb.py:39` | LAMB zmniejsza krok przez dodatkowe ε w mianowniku ilorazu norm. TensorFlow Addons stosuje ‖θ‖/‖u‖ przy obu normach dodatnich i 1 w przeciwnym przypadku. ε należy tylko do mianownika kierunku u. Rozbieżność od pierwszego kroku przy ε=0,03. F3.20N. |
| K-530 | naprawione (`db7e63d`) | `nn/optim/optimizers/radam.py:42–43` | RAdam po rektyfikacji dzieli przez √(v/(1−β₂ᵗ)) + ε. PyTorch mnoży przez √(1−β₂ᵗ)/(√v + ε). Pięć zerowych gradientów i szósty niezerowy przy β₂=0,9 i ε=0,03 izolują błąd od K-383. Ten sam wzór PyTorcha obowiązuje przy dokończeniu RAdamW (K-297). F3.20N. |
| K-531 | naprawione (`3682ee5`) | `nn/optim/optimizers/adabound.py:85–86` | Granice AdaBound liczone ze stałego `final_lr` nie idą za zmianą `learning_rate` (scheduler ustawia ją przez `set_new_value`). Kod autorów (Luolc/AdaBound) liczy `final_lr · lr / base_lr`, gdzie `base_lr` to lr grupy z konstruktora. Sonda F3.20N-C: lr 0,1 → 0,01 po 10 krokach, `gamma`=0,5, różnica z kodem autorów 0,015 w pierwszym kroku po zmianie i 0,30 po dziesięciu. Przy stałym lr wyniki są zgodne. Poprawka: skalować `final_lr` przez bieżące `learning_rate` optymalizatora podzielone przez lr z konstruktora. `lr_scale` i `base_lr` warstwy nie zmieniają granic, tak jak osobna grupa u autorów, gdzie `base_lr` równa się lr grupy. Zadanie: F3.21 i F3.21N (D-108). |
| K-532 | naprawione (`3682ee5`) | `nn/optim/optimizers/lamb.py:64–67` | `LAMB` odejmuje lr·wd·θ osobno (D-063), a publikacja (alg. 2) i TFA dodają wd·θ do u przed ilorazem norm, więc zanik jest skalowany przez ‖θ‖/‖u + wd·θ‖. Siła zaniku różni się o czynnik rzędu ilorazu norm. Kontrakt D-108. Testy F3.20 (`test_adaptive_decay_uses_old_weights[LAMB]`, `test_adaptive_frozen_steps_leave_no_state[*-LAMB]`) od F3.21 sprawdzają D-108. Naprawa w F3.21N. |
| K-533 | naprawione (`3682ee5`) | `nn/optim/optimizers/adanorm.py:34–46` | Dzielenie g przez RMS albo EMA RMS zmienia też duże gradienty. AdamNorm (alg. 2) śledzi e = γ·e + (1−γ)·‖g‖₂ i tylko gdy 0 < ‖g‖₂ < e podnosi normę do e w pierwszym momencie. Drugi używa g². Dla norm 1 i 0,01 oraz γ=0,5 druga skorygowana norma to 0,255. F3.21N, D-109. |
| K-534 | naprawione (`3682ee5`) | `nn/optim/optimizers/ranger.py:48–49`, `ranger21.py:74–82` | Po rektyfikacji ε dodawany po korekcie v. Jak w RAdam (D-072), czynnik to √(1−β₂ᵗ)/(√v + ε). Próbka z ε=0,03 po pięciu zerowych gradientach oddziela to od K-383 i K-333. F3.21N. |
| K-535 | naprawione (`3682ee5`) | `nn/optim/optimizers/ranger21.py:75–82` | Przy use_radam=True przed rektyfikacją r=1 nadal dzieli m̂ przez √v̂ + ε. RAdam używa samego m̂. Widoczne od kroku 1 z wyłączonymi norm loss i zanikiem. F3.21N. |
| K-536 | naprawione (`3682ee5`) | `nn/optim/optimizers/ranger21.py:83–86` | Dzielenie kroku przez globalną normę wag nie realizuje norm loss (§2.5). Kod autorów mnoży wagi jednostki przez 1 − lr·2λ·(1 − 1/(‖w‖ + ε)), λ=1e−4. Przy g=0 i wd=0 obecna waga się nie zmienia nawet dla normy różnej od 1. F3.21N. |
| K-537 | naprawione (`3682ee5`) | `nn/optim/optimizers/ranger21.py:5–25,52–95` | Z lektury i porównania z publikacją. Brak opisu wariantu. Klasa udostępnia Adam/RAdam, zwykłe obcinanie i EMA, nie realizuje pełnego Ranger21 (m.in. PNM, AGC, stabilizowany zanik i harmonogram). Testy obejmują składniki dostępne w API. Zamyka ją docstring opisujący podzbiór (D-109). F3.21N. |
| K-538 | naprawione (F3.21a, drugi commit) | `nn/optim/optimizers/ranger21.py:156`, `base_optimizer.py:63` | `swap_weights_with_ema` używa `_iter_params`, więc po `zero_grad` pomija wagi z istniejącą EMA. Sonda F3.21N na CPU po dwóch krokach i wyczyszczeniu gradientu pozostawia 1,9 zamiast 1,925. K-095 dotyczył settera i pozostaje zamknięty. Zadanie: F3.21a (D-110). |
| K-539 | naprawione (F3.21a, drugi commit) | `nn/optim/optimizers/ranger21.py:66–69,134–139` | Centralizacja gradientu (osie 1…n−1) i norm loss (oś 1) w `Ranger21` wyznaczają „jednostkę” z samego kształtu. Dla `Dense` (out, in) to neuron, jak w kodzie autorów. Wagi `ConvND` mają kształt (G, Cout_g, Cin_g, *k): przy G=1 GC odejmuje jedną średnią z całego tensora (przegląd F3.21N-C: po GC średnie czterech filtrów od −1,67 do 1,36 zamiast 0), a norm loss liczy normę po filtrach wyjściowych dla każdej pozycji wejścia. `unit_norm` autorów dla 4D redukuje osie 1–3 (sonda: różnica 3–7e-5 po 50 krokach na tensorze 4D). `Dense(transpose_weight=True)` ma układ (in, out). Testy i `RangerReference` używają tylko 1D i 2D. Zadanie: F3.21a (D-110). |
| K-540 | naprawione (F3.21a, drugi commit) | `nn/optim/optimizers/adanorm.py:5–26`, `ranger21.py:6–38`, `adan.py:6–22` | Z lektury i sondy przeglądu F3.21N-C. Docstringi nie wymieniają odstępstw od kodu autorów, choć go cytują. AdamNorm (`CIFAR10/AdamNorm.py`) dodaje ε do v w miejscu w każdym kroku (`exp_avg_var.add_(eps)`, podłoga ok. ε/(1−β₂), w sondzie 0,15–0,24 różnicy względnej), ma stałe γ=0,95 i domyślnie sprzężony zanik L2. Ranger21 nie mówi, że rdzeń RAdam, EMA wag i zwykłe obcinanie są dodatkami spoza Ranger21, a pomija u autorów domyślne softplus mianownika i normalizację gradientu, globalny licznik Lookahead i `lookahead_mergetime=5`. Adan realizuje wariant `no_prox=True` (autorzy domyślnie dzielą przez 1 + lr·wd po kroku) i liczy korektę z licznika parametru zamiast `group['step']`. Wzory zgodne z D-063, D-072 i D-109, brakuje tylko opisu. Zadanie: F3.21a (D-110). |
| K-541 | naprawione (`8187149`) | `nn/optim/optimizers/base_optimizer.py:59–63`, `ranger21.py:19–23`, kształty w `nn/layers/conv_nd.py:143`, `conv_transpose_nd.py:159`, `dense.py:122`, `rnncell.py:69–70`, `grucell.py:98`, `lstmcell.py:106`, `batchnorm.py:107–108`, `groupnorm.py:51–52`, `instancenorm.py:43–44` | Przegląd F3.21a-C, sonda CPU. `_unit_reduce_axes` traktuje jak wektor tylko parametry o ndim ≤ 1, a biasy i skale normalizacji mają w bibliotece co najmniej 2 osie. Kod autorów Ranger21 dostaje je w torch jako wektory (out,) albo (C,): GC pomija, norm loss liczy jedną normę. Bias splotu i splotu transponowanego (F, 1): GC odejmuje średnią po osi długości 1, więc gradient wynosi dokładnie 0 i przy domyślnym `use_gc=True` bias się nie uczy (Conv2D, 3 kroki: pierwszy moment 0, zmiana wag 0). Norm loss ciągnie wtedy każdy element osobno do |b| = 1. Bias `Dense` i komórek rekurencyjnych (1, out) oraz skale Batch/Group/InstanceNorm (1, C, …) i (1, C): GC odejmuje średnią po neuronach albo kanałach (gradient [1, 2, 3, 4] → [−1,5; −0,5; 0,5; 1,5]), norm loss zgodny z autorami. Tak samo liczyło `ranger21.py` sprzed F3.21a, więc to nie regresja. Docstring Ranger21 („Scalars and vectors skip centering”) sugeruje inne zachowanie. F3.22 użyje pomocnika w Muon, gdzie bias (1, out) byłby macierzą 1×out. Kontrakt D-111. Zadanie: F3.22 i F3.22N. |
| K-542 | naprawione (`8187149`) | `nn/optim/optimizers/adafactor.py:50` | Zerowy pierwszy gradient macierzy daje R=C=0, więc R⊗C/mean(R) liczy 0/0. Przy relative_step=False wszystkie wagi 2×2 stają się NaN zamiast pozostać bez zmian. ε dodane po pierwiastku nie usuwa NaN. Przy relative_step=True zasłonięte przez K-222. Test `test_adafactor_zero_matrix`, F3.22N. |
| K-543 | naprawione (`19efb10`) | `nn/layers/layernorm.py:30–34, 53–54`, użycie w `train/models/vision/convnext.py:27, 77, 115, 151` | Przegląd F3.22N-C, sonda CPU. `LayerNorm` z osią, która nie obejmuje ostatniej osi wejścia, tworzy W i b z osiami długości 1 do rozgłaszania: `axis=1` na (N, C, H, W) daje (C, 1, 1), na (N, T, d) daje (T, 1), a `axis=(1, 2)` na (N, C, H, W) daje (C, H, 1). Parametry są nieoznaczone (D-111 nie obejmuje LayerNorm), więc `_unit_reduce_axes` zwraca osie 1…n−1. Dla (C, 1, 1) i (T, 1) GC w `Ranger21` odejmuje średnią po osiach długości 1 i gradient wynosi dokładnie 0. Przy domyślnym `use_gc=True` skala i przesunięcie się nie uczą (gradient 1, krok, wagi bez zmian), jak bias splotu w K-541, a norm loss ciągnie każdy element osobno do \|w\| = 1. `Muon` traktuje (C, 1, 1) jak macierz (C, 1): Newton–Schulz normalizuje gradient do wektora jednostkowego, a lr rośnie o √C (C=3: krok 0,116 zamiast 0,064 dla SGD). ConvNeXt używa `LayerNorm(axis=(1,))` w czterech miejscach. W torch te parametry byłyby wektorami (C,). `RMSNorm` ma kształt `normalize_shape` bez osi jednostkowych. Kontrakt D-114, zadanie F3.22a. |
| K-544 | naprawione (`19efb10`) | `nn/optim/optimizers/shampoo.py:51, 70–77` | Przegląd F3.22N-C, sonda CPU. Shampoo przyjmuje k = ndim przechowywanego tensora i warunkuje każdą oś, także osie długości 1: G=1 w `ConvND`, oś 1 biasu (F, 1), (1, out) biasu `Dense` i komórek rekurencyjnych, skale (1, C, 1, 1) BatchNorm, GroupNorm i InstanceNorm. Oś długości 1 wnosi tylko skalar, ale pozostałe osie dostają wykładnik −1/(2k) zamiast −1/(2k′) dla k′ osi rzeczywistych. Cos kierunku kroku względem Shampoo na tensorze torch (publikacja, alg. 2 dla rzędu k′) po 6 krokach z graftem SGD i ε=1e-4: wagi `Conv2D` G=1 (1, 4, 3, 2, 2) 0,9996, bias `Conv2D` (4, 1) 0,95, skala BatchNorm2D (1, 4, 1, 1) 0,84. Zgodne z docstringiem („along each of its k axes”), a D-111 (`unit_axes == ()`) Shampoo nie obejmuje. Kontrakt D-114, zadanie F3.22a. |
| K-545 | naprawione (`19efb10`) | `nn/optim/optimizers/adafactor.py:24,66` | Z-117, D-115. Strażnik 0.999 nie odróżnia jawnego limitu od domyślnego harmonogramu. W kroku 10000 przy v=4 i g=1 jawne 0.999 ma dać v=3,997, a bez limitu v≈3,998107. |
| K-546 | otwarte (F7, Z-118) | `train/models/vision/convnext.py:43–44` | Przegląd F3.22a-C, sonda CPU. LayerScale `gamma` w `ConvNeXtBlock` ma kształt (1, C, 1, 1) i nie ma oznaczenia (`unit_axes is None`), więc `_unit_reduce_axes` zwraca osie (1, 2, 3). GC w `Ranger21` odejmuje średnią gradientu po kanałach: przy stałym gradiencie `gamma` się nie zmienia (sonda: gradient 1, krok 0). `Muon` traktuje ją jak macierz (1, C) i normalizuje kierunek: gradient [1, 2, 3, 4] przy lr 0,1 daje krok [0,013; 0,025; 0,038; 0,051] zamiast [0,1; 0,2; 0,3; 0,4] dla SGD. W ConvNeXt autorów `gamma` ma kształt (C,), czyli jest wektorem. Ten sam objaw co K-541 i K-543. Poprawka: `self.gamma.unit_axes = ()` (D-111). Z-118. |
| K-547 | naprawione (`5f403fc`) | `nn/optim/schedulers/warm_restarts_cosine_annealing.py:24` | K-226 zasłania zerową amplitudę. Po poprawce samego konstruktora min−min daje stałe 0,02 już od kroku 0 zamiast maksimum 0,5 i restartów z PyTorcha. Potrzebne max−min. Oba warianty test_sequence i test_resume_other_attribute mają marker pierwszej przyczyny K-226. Zadanie F3.23N. |
| K-548 | naprawione (`5f403fc`) | `nn/optim/schedulers/onecycle_lr.py:52–65,74–80` | Dla 10 kroków i pct_start=0,4 pierwszy odcinek jest liniowy i kończy się w kroku 4, a w PyTorchu domyślnie cosinusowy z końcem w 3 (pct_start·total_steps−1). LR w kroku 3 wynosi 0,325 zamiast 0,4. Minimum wypada w 10 zamiast 9. Te same granice dotyczą momentum (także K-390), po końcu obowiązuje K-387. Zadanie F3.23N. |
| K-549 | naprawione (`e4bce68`) | `nn/optim/schedulers/gradual_warmup.py:17–38`, `base_scheduler.py:24–38` | Przegląd F3.23N-C, sonda CPU. `GradualWarmup.state_dict()` nie zawiera stanu `after_scheduler` (bazowy `state_dict` pomija obiekty). Nowy `after_scheduler` zbudowany przy wznowieniu na odtworzonym celu bierze bieżącą, już zmniejszoną wartość jako `initial_value`. W=3, `CosineAnnealing(max_epochs=6, min_value=0.01)`, bazowa 0,2, wznowienie w epoce 5: 0,1430 zamiast 0,1525, dalej 0,0986 zamiast 0,105. Tak samo przy wspólnym i osobnym celu, z mnożnikiem 1 i 3. Poprawka: `state_dict` i `load_state_dict` z zagnieżdżonym stanem `after_scheduler`. |
| K-550 | naprawione (`e4bce68`) | `nn/optim/schedulers/gradual_warmup.py:35–38` | Przegląd F3.23N-C, sonda CPU. Przy `multiplier` > 1 i `after_scheduler` na tym samym celu (zwykłe użycie: oba sterują `optimizer.learning_rate`) `after_scheduler` startuje od własnej `initial_value`, czyli wartości bazowej, a nie od szczytu rozgrzewki. Mnożnik 3, bazowa 0,2: 0,333, 0,467, 0,6, potem 0,2. `GradualWarmupScheduler` (ildoonet), wzór tej klasy, ustawia przy przekazaniu `after_scheduler.base_lrs` na bazową razy mnożnik. `test_gradual_handoff` używa osobnego celu z wartością BASE·multiplier, więc tego nie widzi. Docstring nie mówi, od jakiej wartości startuje `after_scheduler`. |
| K-551 | naprawione (`e4bce68`) | `nn/optim/schedulers/gradual_warmup.py:37` | Przegląd F3.23N-C, sonda CPU. `GradualWarmup` woła `after_scheduler.step(epoch - warmup_epochs)`, a dla `ReduceLROnPlateau` i `AdaS` pierwszy argument to metryka albo strata. Numer epoki rośnie, więc w trybie min nigdy nie ma poprawy: przy `patience=0` LR spada o połowę co epokę (0,2, 0,1, 0,05, …), bez błędu. Poprawka: przekazać metrykę dalej albo odrzucić scheduler z metryką z czytelnym `ValueError`. Wiąże się ze znacznikiem klas potrzebujących metryki z F3.24N (K-384). |
| K-552 | naprawione (`e4bce68`) | `nn/optim/schedulers/onecycle_lr.py:49–54`, `optimizers/rmsprop.py:10,19` | Przegląd F3.23N-C, sonda CPU. `_set_momentum` (F3.23N, K-390) zapisuje pierwszy znaleziony atrybut z `momentum`, `beta` i `beta1`. W `RMSProp` `beta` to zanik średniej kwadratów gradientu, nie momentum: konstruktor `OneCycleLR` zmienia `beta=0.99` na 0,95, a potem wartość krąży w 0,85–0,95. PyTorch zmienia tylko `momentum` albo `betas[0]`, a `alpha` RMSprop zostaje. Pozostałe optymalizatory z `beta` (SGDMomentum, Shampoo) mają w nim momentum. |
| K-553 | naprawione (`e4bce68`) | `nn/optim/schedulers/base_scheduler.py:35` | Przegląd F3.23N-C, sonda CPU. `state_dict` zapisuje tylko `int`, `float`, `str`, `bool` i tablice. Skalar `np.float32` (np. średnia tablicy float32) nie jest ani `float`, ani tablicą, więc `ReduceLROnPlateau.best` i `AdaS.best_loss` znikają ze stanu. Po wznowieniu `best=None` (albo `inf`) i pierwsza metryka staje się nowym najlepszym wynikiem. Metryki 5, 4, 4,5, 4,5, 4,5, 4,5, patience 1, wznowienie po 3 krokach: cięcie w kroku 4 zamiast 3. Z `np.float64` (podklasa `float`) działa. |
| K-554 | naprawione (`e4bce68`) | `nn/optim/schedulers/base_scheduler.py:65–67` | Przegląd F3.23N-C, sonda CPU. `_decay_progress` dzieli przez `max(1, end - start)`, więc gdy rozgrzewka (część płaska, `cut_epoch`) jest równa całości albo dłuższa, postęp w indeksie `start` wynosi 0. LinearWarmup, ExponentialWarmup i WarmCosineAnnealing z W = T = 5, FlatAnnealing z `flat_fraction=1` i SlantedTriangularLR z `cut_frac=1` dają w indeksie 5 wartość bazową, a minimum dopiero od 6. Docstringi mówią „Final decay index” i „Value at and after max_epochs”. Przy W > T minimum przychodzi w W+1. NoamWarmCosine liczy zanik od t = i+1 i tego nie ma. Poprawka: postęp 1 dla `end <= start` albo `ValueError` dla W > T. |
| K-555 | naprawione (`e4bce68`) | `noam.py:26`, `noam_warm_cosine.py:33`, `warm_restarts_cosine_annealing.py:31–33`, `onecycle_lr.py:36`, `gradual_warmup.py:31` | Przegląd F3.23N-C, sonda CPU. Brak walidacji argumentów. `warmup_steps=0` w Noam i NoamWarmCosine: `ZeroDivisionError: 0.0 cannot be raised to a negative power`. `milestone <= 0` albo `multiplier` < 1 w WarmRestartsCosineAnnealing: nieskończona pętla `while t_curr >= T_i` (torch wymaga T_0 > 0 i T_mult ≥ 1). `pct_start` poza [0, 1] w OneCycleLR: przy 1,5 LR nie osiąga `max_value` (torch zgłasza `ValueError`). `multiplier` < 1 w GradualWarmup daje malejącą „rozgrzewkę” (ildoonet zgłasza `ValueError`). Poprawka: `ValueError` z wartością i zakresem, jak w warstwach. |
| K-556 | naprawione (`a55123f`) | `nn/optim/lr_finder/lr_finder.py:40–41,92` | F3.24. Historia przechowuje surową stratę. EMA ponownie koryguje już skorygowany wynik. Dla β=0,75 i strat 4,1,2,3 minimum znormalizowanej średniej wypada w indeksie 2, surowej w 1. Przechowywać akumulator przed korektą i zapisywać wynik po podzieleniu przez 1−β^(i+1). |
| K-557 | naprawione (`a55123f`) | `nn/optim/lr_finder/lr_finder.py:41–50` | F3.24. Próg nigdy nie przerywa dla dodatniej straty, bo po przypisaniu porównuje x > 1,5x. Minimum 0 powoduje ZeroDivisionError. Porównać wygładzoną stratę z progiem razy minimum, bez dzielenia. |
| K-558 | naprawione (`a55123f`) | `nn/optim/lr_finder/lr_finder.py:55–59,82–89` | F3.24. Sprawdzenie normy przed backward widzi wyzerowane gradienty. Przy stałej stracie i dziesięciokrotnym wzroście gradientu próg 3 nie przerywa. Sprawdzać po backward i odskalowaniu, przed aktualizacją wag. |
| K-559 | naprawione (`a55123f`) | `nn/optim/lr_finder/lr_finder.py:26–27,65,96–97` | F3.24. Migawka powstaje w konstruktorze. Zmiana wag i LR przed find() jest tracona. Zapisywać stan na wejściu do każdego wyszukiwania. |
| K-560 | naprawione (F3.24a) | `nn/optim/schedulers/gradual_warmup.py:29–31,53`, `train/scheduler_manager/scheduler_manager.py:65–68` | Przegląd F3.24N-C, sonda CPU (`447882c`). `GradualWarmup` z `after_scheduler`, który ma `requires_metric` (ReduceLROnPlateau, AdaS), dostaje w `Trainer` tylko `step(metric)` po epoce, a nie numer epoki na jej początku. Indeks epoki liczy wywołania od −1, więc wartość dla epoki i ustawia się po epoce i i działa w epoce i+1. W=2, bazowa 0,125, mnożnik 1: LR użyty w epokach 0–4 to 0,125, 0,0625, 0,125, … zamiast 0,0625, 0,125, … Epoka 0 trenuje z pełnym LR, bez rozgrzewki, a szczyt i przekazanie wypadają epokę za późno. Z `CosineAnnealing` jako `after_scheduler` i bez niego czas jest poprawny. Testy wołają `step(loss)` wprost i tego nie widzą. Warianty: Q-35. |
| K-561 | naprawione (F3.24a) | `nn/optim/schedulers/reduce_lr_on_plateau.py:29,36–38`, `train/trainer.py:245` | Przegląd F3.24N-C, sonda CPU (`447882c`). `ReduceLROnPlateau` zapisuje pierwszą metrykę jako `best`. Gdy jest NaN, żadne porównanie nie daje poprawy i LR spada co `patience`+1 epok mimo malejącej straty: metryki NaN, 1,0, 0,9, 0,8, 0,7, 0,6 przy `patience=1` dają 0,1, 0,1, 0,05, 0,05, 0,025, 0,025, torch 0,1 wszędzie. Od F3.24N `Trainer` bez walidacji podaje średnią stratę partii, a partia z NaN odrzucona przez `nan_inf_policy="skip"` daje NaN tej średniej (sonda w `Trainer`: pierwsza metryka NaN, potem 1,0961, 1,0214, …). Torch zaczyna od `best = inf` (tryb min) albo `-inf` (max), więc NaN liczy się jako zła epoka. Poprawka: `best` startuje od ±inf zależnie od `metric_mode`, a pierwsze wywołanie przechodzi zwykłą ścieżką. AdaS (`best_loss = inf`) nie ma tego problemu. |
| K-562 | naprawione (F3.24a) | `nn/optim/schedulers/onecycle_lr.py:38–42` | Z-122. Konstruktor sprawdzał tylko pct_start i przyjmował total_steps 0 oraz −1, choć cykl wymaga przynajmniej jednego kroku. |
| K-563 | naprawione (F3.24a) | `nn/optim/schedulers/gradual_warmup.py:22–25` | Z-122. Brak kontroli długości rozgrzewki pozwalał podać warmup_epochs=−1 i przesuwał indeks zagnieżdżonego schedulera. |
| K-564 | naprawione (F3.25N, `452c213`) | `nn/regularizers/information_bottleneck.py:21`, `base_regularizer.py:59` | Model z mu i logvar zgłasza TypeError. Odziedziczone wywołanie przekazuje do loss pojedynczy parametr zamiast pary. Dalej K-298. |
| K-565 | naprawione (F3.25N, `452c213`) | `nn/regularizers/base_regularizer.py:55–59` | Filtr sprawdza tylko requires_grad. Globalna L1 dolicza bias Dense (dla [2,2] o 0,68 przy λ=0,17) i macierz decay_exempt. |
| K-566 | naprawione (F3.25N, `452c213`) | `nn/regularizers/composite.py:40–49` | Każdy składnik osobno wywołuje się na modelu. Lokalna kara warstwy lub parametru nalicza się dwukrotnie dla dwóch składników, a combine_mode kompozytu jest ignorowany. |
| K-567 | naprawione (F3.25a, `2e4e80d` + commit naprawy) | `nn/regularizers/group_lasso.py:22`, `orthogonal.py:20`, `nuclearnorm.py:21`, `spectralnorm.py:22`, `maxnorm.py:19`; układ wag `nn/layers/conv_nd.py:52,141–142`, `conv_transpose_nd.py:157–158` | Przegląd F3.25N-C, sonda CPU (`c95d691`). Wagi `Conv*D` mają kształt (G, F/G, C/G, *k), a transponowane (G, C/G, F/G, *k), więc przy groups = 1 oś 0 ma długość 1. GroupLasso, Orthogonal, NuclearNorm i SpectralNorm robią `reshape(shape[0], -1)` i dostają jeden wiersz z całą wagą. Dla `Conv2D(4, 3)` na dwóch kanałach: GroupLasso 1,415 zamiast 1,375 po filtrach (λ√N‖W‖_F, bez rzadkości grup, wbrew D-119), NuclearNorm 0,167 zamiast 0,321 (NuclearNorm i SpectralNorm dają wtedy λ‖W‖_F), Orthogonal 7,42 zamiast 1,50. Orthogonal buduje przy tym macierz N×N dla N = F·C·k², np. ok. 10,9 GB w float64 dla `Conv2D` 64→64 3×3. Domyślny `MaxNorm(axis=0)` liczy normę po osi grup, czyli moduł każdego elementu, i przycina pojedyncze wagi (85% elementów przy wagach ×50). Test F3.25 sprawdzał 4D na gołym `Parameter` w układzie torch. Jednostkę wyznacza `param.unit_axes` (D-110), jak `BaseOptimizer._unit_reduce_axes`. F3.25a (Z-124, D-120). |
| K-568 | naprawione (F3.25a, `2e4e80d` + commit naprawy) | `nn/regularizers/maxnorm.py:22,35` | Przegląd F3.25N-C, sonda GTX 1060 (`c95d691`). `MaxNorm` zapisuje `max_norm` w konstruktorze jako tablicę `backend.xp`. Utworzony przed `use_gpu` i użyty na wagach CuPy zgłasza w `project` `TypeError: Unsupported type <class 'numpy.ndarray'>` (porównanie `norms > self.max_norm`). Pozostałe kary (L1, L2, ElasticNet, Orthogonal, NuclearNorm, SpectralNorm, GroupLasso) w tej samej sytuacji działają, bo przechodzą przez `ops`. F3.25a (Z-124). |
| K-569 | naprawione (F3.25a, `2e4e80d` + commit naprawy) | `nn/regularizers/base_regularizer.py:84–85`, `l1.py:22`, `l2.py:22` (wszystkie kary przez `Parameter.to_compute`, `core/tensor/parameter.py:186`) | Przegląd F3.25N-C, sonda GTX 1060 (`c95d691`). Kara wywołana wewnątrz `autocast` dostaje kopię wag w float16, a λ jako tablica float32 0-d nie podnosi typu wyniku. Wynik i lokalne gradienty są w float16. Dla wag ~0,05 (16, 8) błąd względny wartości i gradientu wynosi do 1,4e-3 przy λ = 1e-4, 0,3–12% przy λ = 1e-6 oraz 100% (zero) przy λ = 1e-8, dla L1, L2, ElasticNet, GroupLasso, Orthogonal i NuclearNorm. Torch w `autocast` liczy karę na wagach float32 (wynik float32). `Trainer` dodaje karę poza `autocast`, więc tego problemu nie ma. Dotyczy własnych pętli. F3.25a (Z-124). |
| K-570 | naprawione (F3.25b) | `nn/regularizers/l1.py:18`, `l2.py:18`, `orthogonal.py:21`, `nuclearnorm.py:20`, `spectralnorm.py:20` | Przegląd F3.25a-C, sonda GTX 1060 (`2d6ff44`). Konstruktory zapisują λ jako `xp.array(lam, dtype=backend.DTYPE)`. Kara utworzona w float64 i użyta po `use_gpu` i `set_dtype("float32")` daje poprawną wartość i gradient float32, ale wartość float64 (L1, L2, ElasticNet, Orthogonal, NuclearNorm, SpectralNorm i kompozyt z nimi). Całkowita strata w przebiegu float32 albo AMP staje się wtedy float64. GroupLasso, MaxNorm i InformationBottleneck trzymają liczbę Pythona i zwracają float32. Poprawka: `self.lam = float(lam)` jak w GroupLasso (stan backendu w miejscu użycia, AGENTS.md §6). Test: kara utworzona przed `set_dtype("float32")` i `use_gpu` zwraca float32. F3.25b (Z-125). |
| K-571 | naprawione (F3.25b) | `nn/regularizers/information_bottleneck.py:28–42` | Przegląd F3.25a-C, sonda GTX 1060 (`2d6ff44` i `2e4e80d`, wynik ten sam). `mu` i `logvar` z forwardu w `autocast` (np. wyjście `Dense`) są float16, a KL liczy się na nich w float16, w `autocast` (rzutowanie wyłączone od K-569) i poza nim (`Trainer`). Błąd względny wartości i gradientu wag kodera: λ = 1e-4 8e-4, λ = 1e-8 100% (zero). Torch w `autocast` CUDA liczy `pow`, `exp` i `sum` w float32. Poprawka: w `_model_loss` rzutować `mu` i `logvar` na `backend.DTYPE` (`astype` zachowuje graf). Test: koder `Dense` w `autocast`, λ = 1e-8, wartość i gradient w jednostkach λ jak w torch float64. F3.25b (Z-125). |
| K-572 | naprawione (F3.25b) | `nn/regularizers/maxnorm.py:16–21` | Przegląd F3.25a-C, lektura i sonda CPU (`2d6ff44`). Docstring „Unmarked weights keep axis 0” sugeruje redukcję po osi 0 jak dawne `axis=0`. W rzeczywistości oś 0 to jednostka, a redukcja idzie po pozostałych osiach: dla gołego `Parameter` (a, b) domyślnie oś 1, a dla 1D każdy element osobno ([3, 4] → [2, 2] przy progu 2). Poprawka docstringu: oś 0 to jednostka, `axis=0` przywraca poprzednie zachowanie. Według D-121 wektor bez oznaczenia to jedna jednostka. F3.25b (Z-125, D-121). |
| K-573 | naprawione (F3.25b) | `nn/regularizers/base_regularizer.py:137–143`, `l1.py:20–22`, `l2.py:20–22` (każda metoda `loss`) | Przegląd F3.25a-C, sonda GTX 1060 (`2d6ff44`). `loss(param)` wywołane wprost w `autocast` liczy karę na kopii wag float16. Wynik float16, błąd względny wartości i gradientu: λ = 1e-4 do 3e-3, λ = 1e-6 do 34% (SpectralNorm), λ = 1e-8 100% (zero), dla L1, L2, ElasticNet, GroupLasso, Orthogonal, NuclearNorm, SpectralNorm i kompozytu. Wywołanie na modelu liczy w float32 od K-569. Docstringi bazy i klas z F3.25a opisują ograniczenie, L1, L2 i ElasticNet nie. Poprawka w jednym miejscu (`__init_subclass__` w `BaseRegularizer`). F3.25b (Z-125, D-121). |
| K-574 | otwarte | `nn/regularizers/base_regularizer.py:63–75` | F3.25b, sonda CPU. `state_dict` zapisuje bezpośrednie skalary i tablice. Dla ElasticNet i L1 + (L2 + GroupLasso) zwraca jedynie `combine_mode`. Po wczytaniu stanu z λ = 0,17 i 0,34 do kar z 0,01 i 0,02 pozostają współczynniki docelowe. Poszczególne składowe zachowują λ przy osobnym zapisie. Problem niezależny od dtype K-570. Z-126 przyjęta. Zadanie: F4.2. |
| K-575 | naprawione (F3.26N, `9c27d51`) | `nn/normalization/spectralnorm.py:39–42` | F3.26, GTX 1060, `e573852 + uncommitted changes`. `load_state_dict` kopiuje u przez xp bieżącego backendu. Przy odczycie stanu GPU na CPU NumPy odrzuca niejawną konwersję tablicy CuPy. Transfer `.to()` w obie strony działa. Przy odczycie użyć urządzenia docelowego u. F3.26N (Z-127 przyjęta). |
| K-576 | naprawione (F3.26N, `9c27d51`) | `nn/normalization/spectralnorm.py:50–57`, `nn/layers/base_layer.py:177–191` | F3.26. Po odsłonięciu mnożenia przez `self.u.data` pojedynczy forward po `Dense.eval()` zmienia u z [0.6, 0, 0.8] o maks. 0,5103 jeszcze przed błędem konwersji σ. Zapis u jest bezwarunkowy. Normalizacja podpięta przez set_param nie zna trybu warstwy. Dotyczy też wywołania eval z aktywnym grafem. Z-127 przyjęta: F3.26N, z minimalną zmianą w `_apply_param_settings`. |
| K-577 | naprawione (F3.26N, `9c27d51`) | `nn/normalization/weightnorm.py:10–12` | F3.26. Po obejściu K-097 ustawienia W z `set_param` (frozen=True, decay_exempt=True, lr_scale=0.25) nie trafiają do tworzonego g (False, False, 1.0), także po usunięciu osobnego v na kopii. Zamrożenie kierunku nadal pozwala zmieniać skalę. F3.26N (Z-127 przyjęta). |

| K-578 | naprawione (F3.26a, commit naprawy po `f995548`) | `nn/normalization/spectralnorm.py:11,25–28`, `weightnorm.py:11,21–29` | Przegląd F3.26N-C, sonda CPU (`cea3c78`). Waga `ConvND` ma kształt (G, out, in, *k) także przy groups = 1. Domyślne `dim=0` z `set_param("W", normalization=SpectralNorm)` daje więc dla `Conv2D(4, (3, 3))` u długości 1 i σ = ‖W‖_F (1,917 zamiast największej wartości osobliwej 1,307). `WeightNorm` daje jedną skalę na cały splot (1, 1, 1, 1, 1) zamiast jednej na filtr. Docstring „Use 1 for grouped convolutions” sugeruje, że problem dotyczy tylko grup. Przy `dim=1` i groups = 2 filtr o w każdej grupie dzieli jedną skalę g i jeden wiersz macierzy (out, G·in·k). Natywny torch `Conv2d(groups=2)` ma g (4, 1, 1, 1) wobec (1, 2, 1, 1, 1) i σ 1,602 wobec 1,728. Regularyzator `SpectralNorm` dzieli tę samą wagę na (G·out, reszta) według `unit_axes` (D-120). Kontrakt F3.26 pkt 3 („(out, reszta)”) wybrał wariant obecny, więc to decyzja projektowa (Q-38 → D-122). Splot transponowany jest zgodny z torch (`dim=1` na (C_in, C_out/G, k)). Zadanie F3.26a. |
| K-579 | naprawione (F3.26a, commit naprawy po `f995548`) | `nn/layers/spectralnorm.py:38–41`, wywołanie w `nn/layers/checkpoint_block.py:34–37` | Przegląd F3.26N-C, sonda CPU. Wrapper zmienia znaczenie `initialize`: przyjmuje `Parameter` wagi, a nie kształt wejścia bez osi próbek jak `BaseLayer.initialize`. `SpectralNorm(Dense(3)).initialize((4,))` i `CheckpointBlock(SpectralNorm(Dense(3))).initialize((4,))` zgłaszają `AttributeError: 'tuple' object has no attribute 'shape'`. Po forwardzie wrapper ma też `output_shape = None`, choć warstwa ma swój. Leniwy forward działa. Poprawka: `initialize(input_shape)` deleguje do `self.layer.initialize(input_shape)`, a `set_param` podpina normalizację. Podpięcie do gotowej W przenieść do metody prywatnej, a `output_shape` brać z warstwy. Zadanie F3.26a. |
| K-580 | naprawione (F3.26a, commit naprawy po `f995548`) | `nn/layers/recurrent_base.py:135–136` | Przegląd F3.26N-C. Komunikat `LSTM initial_state must be a pair (h, c) of hidden and cell states` nie podaje, co przyszło, na przykład `got Tensor of shape (2, 4)` albo `got tuple of length 3` (AGENTS.md §6.2). Test F3.26 sprawdza tylko „LSTM” i „(h, c)”, więc dopisanie otrzymanej wartości go nie zmieni. Zadanie F3.26a. |
| K-581 | otwarte | `train/metrics/basemetric.py:7–8,17–48`, `train/metrics/mse.py:10` | Punkt kontrolny F3, sonda CPU i GTX 1060. `BaseMetric.__init__` nie woła `reset()`, więc `update` przed `reset` kończy się `AttributeError`. `update` sumuje wyniki partii, a `value()` dzieli przez liczbę partii, więc przy partiach różnej wielkości wynik różni się od metryki na wszystkich próbkach (MSE 0,06815 wobec 0,05992 w sklearn). `MSE` zwraca `Tensor` zamiast liczby. Zadanie: F4.5 (D-125). |
| K-582 | otwarte | `train/metrics/accuracy.py:50`, `train/metrics/utils.py:29,67,104,141` | Sonda F3.27. `xp.max(preds.max(), targets.max())` traktuje drugi argument jako oś, więc Accuracy, Precision, Recall i F1 dla etykiet wieloklasowych `(N,)` dają `AxisError` na CPU i `TypeError` na GPU. Liczba klas to większa z dwóch liczb + 1. Zadanie: F4.5. |
| K-583 | otwarte | `train/metrics/utils.py:11–13`, `train/metrics/auroc.py:16–22`, `train/metrics/auprc.py:22` | Sonda F3.27. Dla wyników `(N, C)` pomocniki zakładają cele `(N, C)` (`C = targets.shape[1]`), więc prawdopodobieństwa wieloklasowe z etykietami `(N,)` dają `IndexError`. AUROC i AUPRC tak samo dla `(N, 1)` i `(N, C)` z etykietami `(N,)`. Zadanie: F4.5 (D-125). |
| K-584 | otwarte | `train/metrics/f1_score.py:19–20` | Sonda F3.27. F1 macro i weighted są liczone jako F1 z uśrednionych P i R, a nie jako średnia F1 klas. Multilabel: różnica ze sklearn 0,0019 (macro) i 0,0020 (weighted), wartości klas zgodne. Zadanie: F4.5. |
| K-585 | otwarte | `train/metrics/perplexity.py:33` | Sonda F3.27. `ops.arange` daje indeksy float, więc wybór logitu celu kończy się `IndexError` (`core/tensor/ops.py:2115`). Zadanie: F4.6. |
| K-586 | otwarte | `train/metrics/utils.py:206–211` | Sonda F3.27. `_count_ngrams` rzutuje tokeny na `int`, więc BLEU i CorpusBLEU padają dla `Tensor` i dla tokenów `str` (przykład z docstringu CorpusBLEU, `int('the')`). Na listach liczb wynik zgadza się ze wzorem (0,537285). Zadanie: F4.6. |
| K-587 | otwarte | `train/metrics/utils.py:275–289`, `train/metrics/fid.py` | Sonda F3.27. `_matrix_sqrt` symetryzuje niesymetryczny iloczyn Σ1·Σ2 i dodaje eps do wartości własnych, więc FID wynosi 3,381483 wobec 3,369237 ze `scipy.linalg.sqrtm`. Zadanie: F4.6. |
| K-588 | otwarte | `utils/loggers/history.py:107` | Sonda F3.27. `to_csv` bierze kolumny z pierwszego rekordu, więc rekord z nowym kluczem (np. `val_loss` od epoki 2, `scale` z AMP) kończy się błędem `csv.DictWriter`. Zadanie: F4.2. |
| K-589 | otwarte | `train/callbacks/gradient_check.py:19–47` | Sonda F3.27. `gradient_check` używa starego API (`model.forward(X, y)`, `model.backward()`, `model.layers`, `layer.dW`), więc z obecnym `Module` kończy się `AttributeError`. Zadanie: F4.4 (D-124). |
| K-590 | otwarte | `train/freezemanager/freezemanager.py:56–84` | Sonda F3.27. `freeze_until=k` zamraża w epokach < k, ale od epoki k nic nie odmraża, bo odmrożenie obsługuje tylko gałąź `unfreeze_at`. Parametr zostaje zamrożony do końca. `step(epoch=None)` porównuje `None` z liczbą. `Trainer` nie woła FreezeManagera. Zadanie: F4.8 (D-126). |
| K-591 | otwarte | `core/tensor/parameter.py:39`, `nn/optim/optimizers/base_optimizer.py:165–174`, `train/freezemanager/freezemanager.py:47` | Sonda F3.27. `Parameter.requires_grad` to zwykły atrybut, który nie dociera do `master`, a `zero_grad` pomija parametry z `requires_grad=False`. FreezeManager ustawia oba, więc gradient zamrożonych wag nadal powstaje i się kumuluje (norma 2,38 po dwóch partiach wobec 1,22 po jednej, na GPU 1,10 wobec 0,557), a pierwszy krok po odmrożeniu go używa. Zadanie: F4.8 (D-126). |
| K-592 | otwarte | `nn/layers/base_layer.py:116–135`, `nn/module.py:134`, `nn/container.py:21,94` | Sonda F3.27. `load_state_dict` po cichu przyjmuje brakujące klucze (stan `Dense` bez `b`, `Sequential` bez warstwy 2) i nadmiarowe (warstwa `3` w stanie modelu z trzema warstwami) i zwraca `None`. Zadanie: F4.1 (D-123). |
| K-593 | otwarte | `train/metrics/mean_average_precision.py:61` | Sonda F3.27. `update` zwiększa `self.count`, którego nikt nie ustawia, więc kończy się `AttributeError`. Zadanie: F4.6. |

Dodatkowo ruff zgłasza 13× F841 (nieużywane zmienne, stan F3.27) — część może ukrywać błędy (np. policzona wartość, której potem nie użyto). Przejrzeć przy testach danego modułu.

---

## 7. Backlog nowych funkcji (z `TODO.txt`)

Realizowane w F8 (chyba że punkt kontrolny przesunie je wcześniej):
`ops.expand_dims` (K-013, wcześniej — F1) · zapis/odczyt modelu (F4) ·
metryki w trainerze/bar/callbackach (F4) · FreezeManager w trainerze (F4) · `requires_grad=False` vs pomijanie
w optymalizatorze dla zamrożonych parametrów (F4) · optymalizacja `zero_grad()` · compute hooks · GradientChecker
(K-018) · DropConnect · Inception Score · Crop2D · CNN-LSTM 1/2/3D ·
Bidirectional RNN · zmiana `epsilon` → `eps` (zmiana API!) · łańcuchy Markowa i HMM (forward-backward, Viterbi,
Baum-Welch) · remapowanie etykiet w ML · własne kernele CUDA (D-026) · pochodne 2. rzędu (K-014) ·
kwantyzacja (odmrożenie).

---

## 8. Propozycje zmian planu (`Z-xxx`)

Zamknięte wpisy: F0–F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`.
Ostatni numer: Z-130.

Agent dopisuje tu każdą sugestię zmiany planu z raportu (AGENTS.md §7), zamiast zostawiać ją tylko
w rozmowie, która zniknie po zamknięciu czatu. **Agent nie zmienia sam `docs/PLAN.md`** (poza zadaniem R
lub gdy prompt wprost każe). Otwarte propozycje rozpatruje punkt kontrolny R albo właściciel wcześniej —
propozycje oznaczone **pilne** (dotyczą następnego zadania) właściciel rozstrzyga przed kolejnym zadaniem.

Statusy: `otwarta` · `pilna` · `przyjęta → <co zmieniono w PLAN.md / AGENTS.md>` · `odrzucona — <powód>`.

| ID | Data | Zgłosił (zadanie, agent) | Propozycja i uzasadnienie | Status |
|---|---|---|---|---|
| Z-063 | 2026-12-14 | F2.9, Claude Code | Przenieść zamknięte wpisy F2 (weryfikacje, przeglądy, naprawione K) i prompty F2 do `docs/archive/F2.md`, tak jak zrobiono z F0–F1. STATUS.md ma ponad 1200 linii i agent czyta go na starcie każdego zadania. | przyjęta → `docs/archive/F2.md` |
| Z-064 | 2026-12-14 | F3.1, Codex | Skorygować wskazówkę F3.1N o gotowych pomocnikach stanu RNG w `core/backend`. Są tam funkcje ustawiania ziarna, brakuje zapisu i odtwarzania stanu CuPy. W CuPy 14.2.0 `get_random_state()` zwraca ten sam zmienny obiekt bez `get_state()`. Próba `get_random_state()` → losowanie → `set_random_state()` z tym obiektem nie powtórzyła losowania. W F3.1N sprawdzić odtwarzanie po wcześniejszych losowaniach oraz zachowanie losowań między forwardem i `backward`. | wdrożona w F3.1N (`3930b3f`): losowania CuPy są zapisywane w pamięci hosta i powtarzane, bo stanu cuRAND nie da się odczytać |
| Z-065 | 2026-12-14 | F3.1N, Claude Code | Dopisać K-420 do F3.2 i F3.2N, bo to przypadek brzegowy rdzenia: test z `gpu_scope`, `precision_scope` i `mixed_precision` wokół forwardu oraz `backward` poza nimi. Zakres F3.2N trzeba wtedy rozszerzyć o `core/tensor/utils.py`. Dopisać K-419 do F3.9 i F3.9N, gdzie punkt 7 testuje `CheckpointBlock` z `Dropout`. Bez tego test z leniwymi wagami padnie na CPU w pierwszym kroku. | przyjęta → K-420 w F3.2, F3.2N i F3.2N-C, K-419 w F3.9, F3.9N i F3.9N-C (tabela F3 i prompty w PLAN.md) |
| Z-066 | 2026-12-14 | F3.1N, Claude Code | K-421: w `GAN.step` liczyć próbki dla dyskryminatora w `no_grad()` zamiast `detach()` (mała zmiana, przy testach GAN w F7). Usunięcie samego cyklu wymagałoby, żeby reguły w `ops.py` dostawały gradient jako argument zamiast czytać `out.grad`. To zmiana mechaniczna w całym `ops.py`, do decyzji w F3.14. | przyjęta → `GAN.step` w szkicu F7, cykl usunięty w F3.14b (D-091) |
| Z-067 | 2026-12-14 | F3.1N-C, Codex | Rozszerzyć F3.2 i F3.2N o K-422 i K-424 przy pracy nad K-420. Sprawdzić pierwsze użycie GPU z domknięcia po ustawieniu ziarna na CPU oraz ziarno zmieniane wewnątrz segmentu. Uwzględnić obsługę oczekującego ziarna w `core/backend/backend.py`. | przyjęta → K-422 i K-424 w F3.2, F3.2N i F3.2N-C (tabela F3 i prompty w PLAN.md) |
| Z-068 | 2026-12-14 | F3.1N-C, Codex | Przed F3.9 dodać osobną parę T/N dla K-423 i K-425. Sprawdzić granice grafu przy wewnętrznym `no_grad()` i zwalnianie częściowego grafu przy wyjątku w trakcie rekalkulacji. | przyjęta → nowe F3.2a, F3.2aN i F3.2aN-C zaraz po F3.2 (tabela F3 i prompty w PLAN.md) |
| Z-069 | 2026-12-14 | F3.1N-C, Codex | W F5 przy `ml/linear` uwzględnić K-426. Sprawdzić dwie iteracje regresji logistycznej dla wektora wymagającego gradientu i macierzy obliczonej z innego tensora, także na GPU. | przyjęta → szkic F5 w PLAN.md |
| Z-070 | 2026-12-14 | F3.2, Codex | Dopisać K-427 do F3.2N i przeglądu F3.2N-C oraz rozszerzyć zakres `utils.py` o `_operand_dtype`. Bez promocji literału zespolonego przykład z `x * 1j` w punkcie 1 kończy się przed `backward`. | przyjęta → K-427 w F3.2N i F3.2N-C, `_operand_dtype` w zakresie F3.2N (tabela F3 i prompty w PLAN.md) |
| Z-071 | 2026-12-14 | F3.2N-C, Claude Code | Dopisać K-428, K-429, K-430 i K-431 do F3.2a i F3.2aN. Trzy dotyczą `tensor.py` i `utils.py`, które to zadanie i tak zmienia. Dla K-429 (regresja po F3.2N) zakres trzeba rozszerzyć o `_extreme_reduction` w `ops.py`. Testy: hook zwracający tablicę zespoloną na liściu i wyniku pośrednim, `max` i `min` z NaN względem `torch.max/min(dim)`, listy liczb zespolonych z typem rzeczywistym i całkowitym. | przyjęta → K-428–K-431 w F3.2a, F3.2aN i F3.2aN-C, `_extreme_reduction` w zakresie F3.2aN (tabela F3 i prompty w PLAN.md) |
| Z-072 | 2026-12-14 | F3.2aN, Claude Code | W F3.2aN-C dopisać testy (D-076) dla siedmiu uszkodzeń, które na kopii poza repo przeszły `tests/core/tensor` niezauważone: (1) `_record_checkpoint_inputs` pomija rodziców z grafem z `enabled_grad()`; (2) nie zapisuje wejść w `enabled_grad()`; (3) `checkpoint` zagnieżdżony w `enabled_grad()` w pierwszym przebiegu nie jest liczony wprost; (4) zakres pierwszego przebiegu segmentu zagnieżdżonego nie dopisuje tensorów do zewnętrznej rekalkulacji; (5) rekalkulacja trzyma mocne referencje; (6) sprawdzany jest tylko wynik ostatniego hooka; (7) lista zespolona odrzucana także dla bool. Programy do (1)–(3): `h = v * 2`, w `enabled_grad()` `r = h * y`, wynik `r * 3`; w `enabled_grad()` `h = v * 2`, wynik `h * y`; w `enabled_grad()` `checkpoint(lambda a: a * a, v * 2)`, wynik razy y. Wyrocznia: PyTorch. | przyjęta → punkt 5 promptu F3.2aN-C w PLAN.md, wykonano w przeglądzie |
| Z-073 | 2026-12-15 | F3.3, Codex | Rozszerzyć punkt 4 F3.7 i zakres F3.7N o walidację z K-432. `Conv2DTranspose` przyjmuje te same niepoprawne kroki i jądra co `Conv2D`. Sprawdzić też `dilation` po odsłonięciu przez K-360 oraz treść `ValueError`. | przyjęta → K-432 w F3.7, F3.7N i F3.7N-C (tabela F3 i prompty w PLAN.md) |
| Z-074 | 2026-12-15 | F3.3N-C, Claude Code | Dopisać K-433 do F3.7 i F3.7N razem z K-432 (Z-073): odrzucać `bool` w `filters` i `groups` w `Conv1D`–`Conv3D` i w `Transpose`, tak jak `_to_tuple` w argumentach przestrzennych. Zmiana `_normalize_groups` dotyczy też operacji kolumnowych, więc test powinien objąć `ops.im2col(..., groups=True)`. Drobne, nie blokuje F3.4. | przyjęta → K-433 w F3.7, F3.7N i F3.7N-C, `conv_nd.py` i `_normalize_groups` w zakresie F3.7N (tabela F3 i prompty w PLAN.md) |
| Z-075 | 2026-12-15 | F3.4-C, Claude Code | Dopisać K-435 i K-436 do F3.7 i F3.7N, gdzie i tak powstają testy walidacji przez `_to_tuple` (K-432, K-433). Zakres F3.7N trzeba wtedy rozszerzyć o trzy pliki poolingu. Test: `bool` i `np.int64` jako okno, krok i padding oraz wartość w treści `ValueError`. Docstringi w NumPy-style jak w `conv_nd.py`, ze wzorem i uwagą o remisach. Druga możliwość to krótkie N zaraz po F3.5. Drobne, nie blokuje F3.5. | przyjęta → K-435 w F3.7, F3.7N i F3.7N-C, K-436 w F3.7N i F3.7N-C, pliki poolingu w zakresie F3.7N (tabela F3 i prompty w PLAN.md) |
| Z-076 | 2026-12-15 | F3.5N-C, Claude Code | (1) Do promptu F3.6 dopisać: wybierz urządzenie przed budową modelu, jak w `01_mlp_mnist.py`, bo BatchNorm2D utworzony na CPU pada po `use_gpu()` (K-438). (2) Dopisać K-438–K-441 do F3.8 i F3.8N, które i tak testują normalizacje z tym samym `epsilon` jako tablicą, i rozszerzyć zakres F3.8N o `batchnorm.py` i `batchnorm1d/2d/3d.py`. Testy: warstwa utworzona na CPU z forwardem po `use_gpu()` w treningu i ewaluacji, warstwa utworzona w float64 po `set_dtype("float32")`, pusta partia z wyrocznią PyTorch, `ValueError` dla złej liczby wymiarów z wartością w treści. (3) Domyślnie docstring opisuje zachowanie PyTorcha dla `frozen` (K-441). Jeśli właściciel woli zamrażanie statystyk razem z wagami, jak `trainable=False` w Kerasie, potrzebna decyzja przed F3.8N. | przyjęta → K-438–K-441 w F3.8, F3.8N i F3.8N-C, pliki BatchNorm w zakresie F3.8N, zdanie o urządzeniu w F3.6 (tabela F3 i prompty w PLAN.md). `frozen` jak w PyTorchu (D-081) |
| Z-077 | 2026-12-15 | F3.6, Codex | W F6 objąć K-442 testami lokalnymi CIFAR-10 dla uszkodzonego cache i niepoprawnej sumy pobranego pliku przed rozpakowaniem. | przyjęta → K-442 w szkicu F6 (PLAN.md), razem z tym samym wzorcem w `load_cifar100` |
| Z-078 | 2026-12-15 | F3.7, Codex | Dopisać K-443 do F3.7N i F3.7N-C. Plik warstwy separowalnej jest już w zakresie. Po usunięciu K-203 i K-060 testy sprawdzają też `output_shape` po pierwszym i kolejnych wywołaniach. | przyjęta → K-443 w F3.7, F3.7N i F3.7N-C (tabela F3 i prompty w PLAN.md) |
| Z-079 | 2026-12-15 | F3.7N-C, Claude Code | Dopisać K-444 i K-445 do F3.9 i F3.9N, które też poprawiają `output_shape` i walidację warstw pomocniczych (K-355). Zakres F3.9N trzeba rozszerzyć o `depthwise_separable_conv2d_transpose.py`, `maxpool2d.py` i `averagepool2d.py`. Testy: `output_shape` warstwy separowalnej po samym `initialize` równy kształtowi z pierwszego forwardu, `ValueError` w konstruktorze dla `filters=True` i `strides=0`, a w poolingu komunikat z wartością bez opakowania (np. „got True”) i wzmianką o „same” dla `padding="valid"`. Druga możliwość to punkt kontrolny F3.27. Drobne, nie blokuje F3.8. | przyjęta → K-444 i K-445 w F3.9, F3.9N i F3.9N-C, trzy pliki w zakresie F3.9N (tabela F3 i prompty w PLAN.md) |
| Z-080 | 2026-12-15 | F3.8N-C, Claude Code | Przed F3.11 i F3.13 (M3 z `--amp`) dodać zadanie T+N „normalizacje w `autocast`” dla K-446 i K-448. Zakres: pięć plików normalizacji z F3.8N, testy w `test_normalization.py` i `test_batchnorm.py`. Decyzja właściciela: (a) każda normalizacja liczy statystyki, `+ epsilon` i odwrotność pierwiastka w `backend.DTYPE`, np. rzutuje wejście pod `_suspend_casting()` i zwraca wynik w tym typie, jak `layer_norm` w PyTorchu, albo (b) `dispatch_amp` nie obniża typu argumentu float32 w `add`, gdy drugi to skalar Pythona. (b) zmienia `amp`, więc dotyczy całego rdzenia i wymaga przeglądu xhigh. Testy: s ∈ {10⁻³, 300} i d = 512 w `autocast` z wyrocznią PyTorch w float32, skończony gradient, a dla K-448 `ValueError` po zmianie liczby kanałów lub cech, także na 1. | przyjęta, wariant (a) (D-083) → F3.8a i F3.8a-C po F3.8N-C (tabela F3, zależności i prompty w PLAN.md) |
| Z-081 | 2026-12-15 | F3.8N-C, Claude Code | Dopisać K-447 do szkicu F4, do punktu „niezgodne kształty w `load_state_dict` → czytelny błąd”. Kontrola powinna objąć `Parameter.load_state_dict` i `Tensor.load_state_dict` (dane i gradient) oraz stan odłożony do pierwszego forwardu. Test: stara waga LayerNorm (1, 3, 4) przy nowej (4,) i stan (4,) przy wadze (3, 4) dają `ValueError` z nazwą parametru i oboma kształtami. | przyjęta → K-447 w szkicu F4 (PLAN.md); F3.27: F4.1 i F4.1N |
| Z-082 | 2026-12-15 | F3.8a-C, Claude Code | Dopisać K-449 do F3.9 i F3.9N, jak Z-079 dla K-444 i K-445. Test T z markerem `gpu` w `test_normalization.py` i `test_batchnorm.py`: hook aktywacji na wejściu każdej z pięciu normalizacji w `autocast` wywołuje się dla tych samych operacji co bez `autocast` (LayerNorm: `mean`, `var`, `subtract`). Poprawka N: w `forward` pięciu klas przenieść `_activation_hooks` na wynik `Z.astype(...)`, jak `amp._cast_arg_to`. Zakres F3.9N trzeba rozszerzyć o pięć plików normalizacji. Alternatywa: osobne małe T+N przed F3.11. | przyjęta → K-449 w tabeli F3 i promptach F3.9, F3.9N i F3.9N-C, zakres F3.9N rozszerzony o pięć plików normalizacji (PLAN.md) |
| Z-083 | 2026-12-15 | F3.9N-C, Claude Code | Dopisać K-453 i K-454 do F3.11 i F3.11N i rozszerzyć zakres F3.11N o `nn/layers/embedding.py`. F3.11 pkt 8 wymaga, by gradient wspólnej wagi był sumą udziałów embeddingu i projekcji jak w torch, a obecny hook paddingu zeruje udział projekcji w wierszu paddingu. Test T: `Transformer` (lub sam `Embedding` z `ops.matmul(h, W.T)`) z `padding_idx`, gradient wiersza paddingu porównany z `nn.Embedding(padding_idx)` z wiązaniem wag; `padding_idx=True` i `padding_idx=V` → `ValueError` w konstruktorze. Alternatywa: osobne małe T+N przed F3.11. | przyjęta → K-453 i K-454 w tabeli F3 i promptach F3.11, F3.11N i F3.11N-C, zakres F3.11N rozszerzony o `nn/layers/embedding.py` (PLAN.md) |
| Z-084 | 2026-12-15 | F3.9N-C, Claude Code | K-455, K-456 i K-457 (drobne, warstwy pomocnicze) zebrać w jedno małe T+N po M3, np. przy punkcie kontrolnym F3.14. Test K-455: licznik wywołań forwardu bloku z `ModuleList` bez wag w drugim kroku równy 1. K-456: `output_shape` po `initialize` równy kształtowi wyniku bez partii dla celu z osią partii, oraz decyzja, czy `Reshape` ma obejmować oś partii. K-457: `ValueError` z L, H i W. | przyjęta → nowe zadanie F3.14a (T+N, bez przeglądu C) po F3.14 w tabeli F3 i §6 (PLAN.md) |
| Z-085 | 2026-12-15 | F3.10N-C, Claude Code | Przed F3.11 rozstrzygnąć Q-21, dopisać K-466 do F3.11, F3.11N i F3.11N-C i rozszerzyć zakres F3.11N o `nn/transformer/multihead_attention.py`. Bez tego zgodność token po tokenie z pkt 3 F3.11 (K-411) da się uzyskać tylko dla `pos_mode` none, sinusoidal i learnable. Test T: `DecoderBlock` (albo sama MHA z `context`) przy rotary, alibi i relative, kontekst innej długości niż cel, wynik token po tokenie równy pełnemu forwardowi. Przy wariancie (a) także test, że wynik uwagi krzyżowej nie zależy od przesunięcia pozycji zapytań. | przyjęta, wariant (a) (D-085) → K-466 w tabeli F3 i promptach F3.11, F3.11N i F3.11N-C, `multihead_attention.py` w zakresie F3.11N (PLAN.md) |
| Z-086 | 2026-12-15 | F3.10N-C, Claude Code | Dopisać K-465 i K-467 do F3.14a (T+N) i rozszerzyć jej zakres o `nn/transformer/attention/linear_attention.py`. Testy: na GPU w `autocast` jedna w pełni zasłonięta próbka oraz `feature_map="relu"` przy φ(q) = 0 dają skończone gradienty, a zasłonięta próbka wynik i gradient zero. `MultiHeadAttention(attention=LinearAttention)` z maską z `make_pad_mask` daje ten sam wynik co z maską (B, S). Nie blokuje F3.11–F3.13, bo `Transformer` i bloki domyślnie używają `ScaledDotProductAttention`. | przyjęta → K-465 i K-467, a także K-468 (D-086) w tabeli F3 i prompcie F3.14a, trzy pliki uwagi i trzy pliki testów w zakresie F3.14a, nowy zalecany przegląd F3.14a-C (PLAN.md) |
| Z-087 | 2026-12-16 | F3.11N-C, Claude Code | W punkcie kontrolnym F3.14 dopisać K-470 do szkicu F7 obok K-417 (generowanie GPT2, LLaMA i T5 ma przy cache podawać tylko nowe tokeny, T5 potrzebuje projekcji) i K-471 do szkicu F4 (zapis i odczyt, niespójne kopie wspólnej wagi). Nie blokuje F3.12 ani F3.13, bo przykład F3.13 pisze generowanie sam, a docstring `Transformer.forward` opisuje kontrakt cache. | przyjęta → K-470 w szkicu F7 obok K-417, K-471 w szkicu F4 (zapis i odczyt) (PLAN.md, F3.14); F3.27: F4.1 i F4.1N |
| Z-088 | 2026-12-16 | zdalne GPU (D-088), Claude Code | Zabezpieczenie przed podem zostawionym na noc, gdy sesja agenta przerwie się w trakcie. Pod mógłby sam zatrzymać się po N minutach bez działających zadań z `runs/` i bez sesji SSH. Wymaga sprawdzenia, czy w kontenerze RunPod działa `runpodctl stop pod $RUNPOD_POD_ID` bez dodatkowego klucza. To osobne zadanie S, do decyzji w F3.14 po pierwszych raportach z okresem pracy poda. | nieaktualna (D-090): pod zatrzymuje właściciel |
| Z-089 | 2026-12-17 | weryfikacja zdalnego GPU, Claude Code | **pilna** (F3.13 to pierwsze zadanie z podem). Przed F3.13 dopisać do AGENTS.md §4.1, że w Claude Code `scripts/remote_gpu.py` uruchamia się w narzędziu PowerShell, bo w Git Bash pada z powodu K-472. Później małe zadanie S naprawi K-472 w skrypcie: ścieżka `known_hosts` bez cudzysłowów i test parsowania opcji prawdziwym `ssh -G`. | zrealizowana (F3.14c, D-096) |
| Z-090 | 2026-12-17 | weryfikacja zdalnego GPU, Claude Code | Alternatywa dla Z-088 bez `runpodctl`: `pod-action` z `start` przyjmuje `body.stopAt` (ISO 8601), a RunPod sam zatrzymuje pod o tej godzinie. AGENTS.md §4.1 mogłoby nakazać start ze `stopAt` = teraz + przewidywany czas przebiegów + zapas (np. 1 h), z przedłużaniem przy dłuższej pracy. Nie sprawdzono w praktyce, bo start się nie udał (Z-091). Do decyzji razem z Z-088. | przyjęta (D-089) → start ze `stopAt` w AGENTS.md §4.1 i `docs/REMOTE_GPU.md` §8; pierwszy udany start ma sprawdzić pole `stopAt` w `get-pod` i zapisać wynik tutaj; nieaktualna od D-090 (agent nie włącza poda, `stopAt` nie sprawdzone) |
| Z-091 | 2026-12-17 | weryfikacja zdalnego GPU, Claude Code | Pod z dyskiem wolumenu jest przypięty do hosta. Po zatrzymaniu o 01:47 UTC start dwa razy zwrócił 400 „not enough free GPUs on the host machine”, bo karty zajął ktoś inny. Każde zadanie z podem może więc utknąć na starcie. Do decyzji właściciela: Network Volume w tym samym data center (US-TX-3) i nowy pod tworzony przez właściciela, gdy host jest zajęty (`docs/REMOTE_GPU.md` §5 pkt 3). Druga możliwość: zgoda, by agent po nieudanym starcie zostawiał pod włączony między zadaniami jednej sesji. | przyjęta, wariant: pod włączony między przebiegami jednej sesji (D-089) → AGENTS.md §4.1 „Wyłączanie poda”; bez Network Volume |
| Z-092 | 2026-12-17 | ponowna weryfikacja zdalnego GPU, Claude Code | **pilna** (F3.13 to pierwsze zadanie z podem). Network Volume nie zwalnia poda z przypięcia do hosta. Nowy pod `a73neha00eocfh` (EU-RO-1, wolumen `77rwos9kxi`) agent zatrzymał o 15:16:40 UTC, a start ze `stopAt` 6 s później zwrócił 400 „not enough free GPUs on the host machine”. Wolumen tylko skraca odtworzenie: nowy pod na tym samym wolumenie ma od razu środowisko, bez `setup` (~12 min). Do decyzji właściciela: (a) przed każdym zadaniem z podem właściciel włącza poda sam albo, gdy start się nie uda, tworzy nowy na `77rwos9kxi` i zapisuje `pod --id`, a AGENTS.md §4.1 opisuje ten krok; (b) dopisać do §4.1, że przy błędzie 400 agent zgłasza właścicielowi ID wolumenu i data center zamiast samej porażki. | przyjęta (D-090), wariant: właściciel tworzy nowy pod przed każdym zadaniem i sam go zatrzymuje, agent nie włącza ani nie zatrzymuje poda → AGENTS.md §4.1, `docs/REMOTE_GPU.md` §5, PLAN.md F3.13 i F3.14 |
| Z-093 | 2026-12-17 | ponowna weryfikacja zdalnego GPU, Claude Code | `pytest -m gpu` na podzie z Network Volume trwał 1747 s, a na poprzednim podzie z dyskiem wolumenu 518 s (ta sama karta i liczba testów). Prawdopodobna przyczyna to wolny sieciowy system plików `/workspace` (MooseFS), na którym leżą conda, `CUPY_CACHE_DIR` i kopia repo. Nie sprawdzono tego pomiarem. Propozycja: małe zadanie S, które zmierzy jeden plik testów GPU z `CUPY_CACHE_DIR` na `/workspace` i na dysku kontenera, a przy potwierdzeniu przeniesie cache (lub kopię roboczą) na dysk kontenera w `scripts/remote_gpu_setup.sh`. Wpływa na czasy w F3.13 i każde porównanie czasów między podami. | zrealizowana (zadanie S, 2026-12-17): różnicę tłumaczy kompilacja kerneli CuPy, którą NVRTC spowalnia 6× czytaniem nagłówków z `site-packages` na MooseFS, a nie położenie `CUPY_CACHE_DIR` ani repo; z ciepłym cache na wolumenie zestaw GPU trwa 104 s, setup bez zmian (pomiar w „Środowisko zdalnego GPU”, wpis „Z-093 — pomiar”) → Z-094 |
| Z-094 | 2026-12-17 | zadanie S Z-093, Claude Code | Zimna kompilacja kerneli na podzie z Network Volume trwa 0,53 s na kernel, bo NVRTC czyta nagłówki z `site-packages` na MooseFS. Kopia `cupy`, `cupy_backends` i `nvidia` (2,1 GB, 23 s) na dysk kontenera daje 0,085 s na kernel i skraca zimny przebieg `tests/core/test_ops_a.py -m gpu` ze 143 s do 38 s (−73%). Zysk jest tylko przy pustym albo nieaktualnym cache (nowe kernele, nowy wolumen, aktualizacja CuPy przez `setup`), bo cache na wolumenie przeżywa poda, a ciepły zestaw GPU trwa 104 s. Propozycja do decyzji: (a) nic nie zmieniać, bo zwykle cache jest ciepły; (b) osobne zadanie S, w którym `remote_gpu.py` lub `remote_gpu_setup.sh` raz na poda kopiuje te pakiety na dysk kontenera i ustawia `PYTHONPATH`, tylko gdy sesja spodziewa się wielu nowych kerneli. Polecam (a). | odrzucona — wariant (a): cache kerneli na wolumenie jest ciepły, `pytest -m gpu` na podzie trwał w F3.14 107 s; wrócić, jeśli zimne przebiegi staną się częste (F3.14) |
| Z-095 | 2026-12-17 | zadanie S, powtórka F3.6 | Na RTX 4090, RunPod (`b1a9a7e (clean)`) AMP wydłuża średnią epok 2–8 z 12,501 do 13,264 s mimo spadku szczytu VRAM o 589 MiB. Proponuję osobny pomiar S po rozgrzewce. Porównać w obu wariantach czas mnożeń macierzy, im2col/col2im, BatchNorm i konwersji typów oraz synchronizacji przy kontroli gradientów. Sprawdzić wykorzystanie Tensor Cores, zanim wybierzemy optymalizację. | przyjęta ze zmianą → zadanie S w szkicu F4 (pod RTX 4090, przed kernelami F8): profil AMP dla M2 i M3, bo w F3.13 AMP wydłużył też krok GPT o 48% na RTX 4090 i 28% na GTX 1060 (F3.14); F3.27: zadanie F4.10 (S, pod RTX 4090) |
| Z-096 | 2026-12-18 | F3.14a-C, Claude Code | Małe zadanie T+N po F3.14c (np. F3.14d, Codex · medium) dla K-473 i K-474. Zakres naprawy: `nn/layers/checkpoint_block.py` i `nn/transformer/multihead_attention.py`. Testy: `test_utility_layers.py` (owijka MHA z dropoutem, pierwszy krok) i `test_multihead_attention.py` (`max_len` 0, −1, 2,5 → `ValueError`). Do decyzji właściciela przy okazji: czy `Transformer`, `EncoderBlock` i `DecoderBlock` mają przekazywać `max_len` do MHA w trybie relative. Dziś zakres tabeli ustala tam pierwsze wywołanie, a D-086 tego nie wymaga. Nie blokuje F3.14b ani F3.14c. | przyjęta (D-095) → zadanie F3.14d (T+N, Codex · medium) po F3.14c w tabeli F3 i §6 (PLAN.md); przekazanie `max_len` z `Transformer` do MHA także w F3.14d (polecenie właściciela) |
| Z-097 | 2026-12-18 | F3.15N-C, Claude Code | Małe zadanie T+N po F3.16 (np. F3.15a, Codex · high, C: Claude Code · high) dla K-477, K-478 i K-479. Zakres: `recurrent_base.py`, `convlstm.py`, `rnncell.py`, `lstmcell.py`, `grucell.py`, `convlstm_cell.py`, testy w `test_recurrent.py` i `test_convlstm.py`. Testy: po forwardzie stateful `state_dict()` bez `h_state` i `c_state`, a wczytanie do używanej warstwy z inną partią działa i nie zmienia jej stanu; stan partii 1 przy partii 3 i 2 → 3 (także jawny `initial_state` i H, W w ConvLSTM) → `ValueError`; jedno `to_compute` na parametr w forwardzie sekwencji. Przy okazji docstringi: GRU (dwa biasy na bramkę, nazwy parametrów, różnica wobec PyTorcha), RNNCell (dwa biasy), docstring klasy `ConvLSTMCell` i wzór z kolejnością i,f,o,g w `ConvLSTM`. Do decyzji właściciela: czy przy K-478 zamiast błędu zerować stan przy zmianie partii. Polecam błąd, bo ciche zerowanie ukrywa pomyłkę. Nie blokuje F3.16. | zrealizowana, wariant z błędem (D-098) → zadanie F3.15a (T+N, Codex · high, C: Claude Code · high) przed F3.16 w tabeli F3 i §6 (PLAN.md, na polecenie właściciela); ConvLSTM bez zmiany kopii wag |
| Z-098 | 2026-12-18 | F3.15a-C, Claude Code | K-480 (drobne, komunikat przy pojedynczym tensorze w `initial_state` LSTM) dołączyć do najbliższego małego T+N z warstwami rekurencyjnymi albo do F3.26. Przy okazji komunikat kształtu w LSTM może wskazywać, czy chodzi o h, czy o c. Nie blokuje F3.16. | przyjęta (D-099) → K-480 w F3.26 (pkt 8), F3.26N i F3.26N-C, zakres F3.26N z `nn/layers/recurrent_base.py` (PLAN.md, na polecenie właściciela) |
| Z-099 | 2026-12-19 | F3.16-C, Claude Code | K-482 (walidacja argumentów konstruktorów strat, drobne) dołączyć do małego zadania T+N w F3 (np. obok F3.25, bo `nn/loss/loss.py` nie należy do żadnego innego zadania F3) albo do F4. Zmiana jest mała, testy to `pytest.raises(ValueError)` dla każdej granicy. Nie blokuje F3.17. | przyjęta (D-100) → K-482 w F3.25 (pkt 8), F3.25N i F3.25N-C, zakres F3.25N z konstruktorami i docstringami w `nn/loss/loss.py` (PLAN.md, na polecenie właściciela) |
| Z-100 | 2026-12-19 | F3.17N-C, Claude Code | Małe zadanie T+N po rozstrzygnięciu Q-23, przed F7 (np. F3.17a, Codex · high, C: Claude Code · high) dla K-484–K-488. Zakres: `nn/resblocks/` i `tests/nn/resblocks/test_resblocks.py`. Testy: wyrocznia PreAct i Wide według publikacji, liczba parametrów bloków wobec torchvision i publikacji (ResNet-18, ResNet-50, ResNeXt-50 32×4d, WRN-28-10), `pytest.raises(ValueError)` dla argumentów konstruktorów i brak parametrów projekcji przy `use_shortcut=False`. Sondy SGD, liczby parametrów i `Sequential` z przeglądu nadają się na testy. Nie blokuje F3.18. | zrealizowana (D-101) → F3.17a (T+N, K-484–K-489) po F3.17N-C, a przed F3.18 w tabeli F3 i §6, z przeglądem F3.17a-C (PLAN.md, na polecenie właściciela) |
| Z-101 | 2026-12-19 | F3.17a-C, Claude Code | W F7 przed testem L1 ResNetu jedno zadanie N dla `train/models/vision/resnet.py`: K-233, K-490, K-491, K-492 i K-493 (pięć błędów jednego pliku, trzy z nich blokują konstruktor po kolei). Test: konstrukcja i forward `ResNet18`, `ResNet50`, `ResNeXt50`, liczba parametrów 11 689 512, 25 557 032 i 25 028 904 (torchvision) oraz szerokości etapów ResNeXt. K-494 (drobne) dołączyć do tego zadania albo do najbliższego N w `nn/resblocks/`. Nie blokuje F3.18. | przyjęta → zadanie N dla ResNetu z K-233, K-490–K-494 w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-102 | 2026-12-19 | F3.18, Codex | W F3.18N wymienić wprost K-495–K-497. Markery wskazują wyłącznie pierwsze błędy K-402 i K-403. W zakresie Trainera uwzględnić rejestrację obu harmonogramów po przypisaniu deep_supervision, bez zmiany SchedulerManager. | przyjęta → K-495–K-497 w tabeli F3, F3.18N (zakres z rejestracją harmonogramów w `train/trainer.py`, bez `train/scheduler_manager/`) i F3.18N-C pkt 5 (PLAN.md, na polecenie właściciela) |
| Z-103 | 2026-12-19 | F3.18N-C, Claude Code | Po rozstrzygnięciu Q-24, przed W3 (`residual-inception.gradient-norms`) i przed testem L1 GoogLeNet w F7: małe zadanie T+N (np. F3.18a, Codex · high, C: Claude Code · high) dla K-498–K-501. Zakres: `nn/inception/`, `nn/deepsupervision/auxiliary_classifier.py` i testy z `tests/nn/inception/` oraz `tests/nn/deepsupervision/`. Testy: wyrocznia Inception-ResNet według wybranego wariantu Q-24, brak biasu przy normie, liczba parametrów bloku 3a GoogLeNet (64, 96, 128, 16, 32, 32) wobec wzoru, typ straty głowicy po zmianie `set_dtype`. Nie blokuje F3.19. | zrealizowana (D-102) → F3.18a (T+N, K-498–K-501) po F3.18N-C, a przed F3.19 w tabeli F3 i §6, z przeglądem F3.18a-C (PLAN.md, na polecenie właściciela) |
| Z-104 | 2026-12-19 | F3.18a-C, Claude Code | W F7 przed testem L1 GoogLeNet jedno zadanie N dla `train/models/vision/googlenet.py`, jak Z-101 dla ResNetu: K-502 (bias łodygi przy BN) i decyzja z K-503, czy model ma odpowiadać publikacji (gałąź 5×5, 7 005 832 parametrów z BN bez biasów łodygi, 1000 klas, bez głowic pomocniczych) czy torchvision (3×3, `eps=1e-3`, pooling z `ceil_mode`, 6 624 904, wczytanie wag). Przy okazji K-504 (zdanie w docstringu V2). Test: konstrukcja, forward, liczba parametrów wzorem. Nie blokuje F3.19 ani W3. | przyjęta, wariant torchvision (D-103) → zadanie N dla GoogLeNet z K-502–K-504 w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-105 | 2026-12-19 | F3.19, Codex | Rozszerzyć F3.19N o `nn/layers/positional_encoding.py` dla K-514. Po naprawie K-415 wariant sinusoidalny ViT na GPU zwraca float64. Rzutowanie gotowych sinusoid na typ wejścia przed dodaniem wystarczyło na kopii. Wymienić też K-505–K-521 w F3.19N i przeglądzie, bo markery wskazują tylko pierwszą przyczynę. | rozszerzenie zakresu zrealizowane w F3.19N (D-104), przegląd obejmuje K-505–K-521 zgodnie z §1 |
| Z-106 | 2026-12-19 | F3.19N-C, Claude Code | Po rozstrzygnięciu Q-25 i Q-26: małe zadanie T+N (np. F3.19a, Codex · high, C: Claude Code · high) dla K-522, K-523, K-524 i K-526. Zakres: `nn/transformer/swin_block.py`, `swin_transformer.py`, `vit.py`, `attention/window_attention.py`, w razie potrzeby `nn/layers/positional_encoding.py`, oraz testy `test_swin.py` i `test_vit.py`. Testy: Swin z oknem 4 na obrazach 16×16 i 16×32 (siatki etapu 2 4×4 i 4×8) wobec referencji z regułą wybraną w Q-26, przesunięcia etapu 4 dla Swin-T przy 224 (`[0, 0]`), `ValueError` z siatką i oknem dla siatki 6×6 przy oknie 4, ViT według Q-25, odchylenie standardowe tabeli odchyleń około 0,02. Referencja z przeglądu (`_window_block` w `test_swin.py`) przyjmuje dowolne okno. Nie blokuje F3.20. | przyjęta (D-105) → zadanie F3.19a (T+N, K-522–K-524, K-526) po F3.19N-C, a przed F3.20 w tabeli F3 i §6, z przeglądem F3.19a-C (PLAN.md, na polecenie właściciela) |
| Z-107 | 2026-12-19 | F3.19N-C, Claude Code | W F7 przed testem L1 Swin jedno zadanie N dla `train/models/vision/swin.py`, jak Z-101 i Z-104: K-525 (bias projekcji łatek, do decyzji: argument `bias` w `ConvPatchEmbedding` i `PatchEmbedding` albo bias na stałe), K-527 (domyślne `patch_size=4`, docstringi), krotki zamiast list (K-035). Test: konstrukcja i forward `SwinTiny` na 224×224 (2,5 s na CPU w float32), liczba parametrów 28 288 354, 49 606 258 i 87 768 224 (torchvision). Dopiero po K-522, bo etap 4 Swin-T ma siatkę równą oknu. | przyjęta (D-106) → zadanie N dla `train/models/vision/swin.py` z K-035, K-525 i K-527 w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-108 | 2026-12-19 | F3.19a-C, Claude Code | K-528 (komunikat Swin bez rozmiaru obrazu) dołączyć do zadania N Swin w F7 (D-106) z rozszerzeniem zakresu o `nn/transformer/swin_transformer.py`: kontrola rozmiaru obrazu w `SwinTransformer.forward` przed łatkami, z etapem, siatką i warunkiem wielokrotności `patch_size·window_size·2^(etapy−1)`. Błąd w `SwinBlock` zostaje dla bezpośredniego użycia bloku. Alternatywa: zamknąć K-528 jako akceptowane. | przyjęta (D-107) → K-528 w zadaniu N dla Swin w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-109 | 2026-12-19 | F3.20N-C, Claude Code | Rozszerzyć F3.21 i F3.21N o K-531 (granice AdaBound za schedulerem) i, po decyzji Q-27, o zanik `LAMB`. Zakres F3.21 dostaje `adabound.py` (i `lamb.py` przy Q-27 (b)) oraz `tests/helpers/optimizers.py`. Test T: zmiana `learning_rate` w połowie przebiegu, porównanie z przepisanym kodem autorów, który liczy `final_lr · lr / base_lr`. Przy Q-27 (b): wyrocznia TFA z wd·θ w u przed ilorazem norm, z `decay_exempt` i współczynnikiem warstwy. Kontrola czułości: granice bez skalowania, skalowanie przez lr z `lr_scale` warstwy, zanik LAMB poza ilorazem. Alternatywnie osobne małe T+N (F3.20a) przed F3.21. | przyjęta → K-531 i K-532 w F3.21, F3.21N i F3.21N-C w PLAN.md (D-108) |
| Z-110 | 2026-12-19 | F3.21, Codex | Przed F3.21N rozstrzygnąć Q-28. W F3.21N opisać warianty AdaNorm i Ranger21 oraz granice zgodności z publikacjami. Pełny Ranger21 w razie potrzeby wydzielić do osobnego zadania. | przyjęta (D-109) → K-533–K-537 i warianty AdaNorm i Ranger21 w tabeli F3, F3.21N i F3.21N-C pkt 5 (PLAN.md, na polecenie właściciela). Pełny Ranger21 poza planem |
| Z-111 | 2026-12-19 | F3.21N, Codex | Osobne T+N dla K-538. Sprawdzić zamianę EMA po `zero_grad()` i powrót do wag treningowych dla parametru oraz deskryptora warstwy. Oddzielić wybór wag do zamiany od wymagania gradientu w `step`. | przyjęta (w ramach Z-112, D-110) → K-538 w F3.21a (PLAN.md) |
| Z-112 | 2026-12-19 | F3.21N-C, Claude Code | Rozstrzygnąć Q-29 przed F3.22, bo Muon i Shampoo też potrzebują widoku wag splotu jako macierzy (jednostka × reszta), a `torch.optim.Muon` przyjmuje tylko 2D. Potem małe T+N razem z K-538 (Z-111): K-539 (jednostka w GC i norm loss `Ranger21` dla `ConvND` i `transpose_weight`, test na wagach 5D i transponowanych) i K-540 (docstringi AdaNorm, Ranger21 i Adan z odstępstwami od kodu autorów). Alternatywnie K-539 w F3.22N, jeśli Q-29 da wspólny pomocnik dla Muon i Shampoo. | przyjęta (D-110) → nowe zadanie F3.21a z przeglądem F3.21a-C przed F3.22, D-110 w promptach F3.22 i F3.22N-C (PLAN.md, na polecenie właściciela) |
| Z-113 | 2026-12-19 | F3.21a-C, Claude Code | **Pilna.** Przed F3.22 rozstrzygnąć Q-30. Potem małe T+N (np. F3.21b, Codex · high, C: Claude Code · high) dla K-541: Ranger21 z biasami `Conv2D`, `Conv2DTranspose`, `Dense` i komórek rekurencyjnych oraz skalami BatchNorm i GroupNorm względem kodu autorów na wektorze (GC pominięte, jedna norma), naprawa według Q-30 i docstring Ranger21 (także drobna uwaga o filtrach `Conv1D`). Kontrola czułości: GC biasu splotu zerujący gradient, centrowanie biasu `Dense`. Alternatywnie dołączyć K-541 do F3.22 i F3.22N, bo Muon potrzebuje tej samej reguły. Do promptu F3.22 przy Muon dopisać widok jednostka × reszta dla każdego oznaczonego parametru, także 2D: transponowany `Dense`, komórki rekurencyjne i MHA mają jednostkę na osi 1, a `torch.optim.Muon` skaluje lr przez √max(1, A/B) z kształtu macierzy (`_adjust_lr`, torch 2.15). | przyjęta (D-111), na polecenie właściciela bez osobnego zadania → K-541 i D-111 w tabeli F3, F3.22, F3.22N i F3.22N-C (PLAN.md) |
| Z-114 | 2026-12-19 | F3.21a-C, Claude Code | Do F3.26 (`WeightNorm`) dopisać D-110: `v` przejmuje `unit_axes` owijanej wagi, a `g` ma oznaczenie zgodne z osiami normy. Test: Ranger21 na `Dense(transpose_weight=True)` i `Conv2D` z `WeightNorm` liczy GC `v` po filtrach. | przyjęta (D-111) → F3.26 pkt 1 i F3.26N (PLAN.md, na polecenie właściciela) |
| Z-115 | 2026-12-19 | F3.22, Codex | **Pilna.** Przed F3.22N rozstrzygnąć Q-31 i doprecyzować w kontrakcie Muona krok wektorowy dla 1D i (). K-542 obejmuje istniejący zakres naprawy xfaili. | przyjęta (D-112) → F3.22N (PLAN.md, na polecenie właściciela) |
| Z-116 | 2026-12-19 | F3.22N-C, Claude Code | Po decyzji Q-32 małe T+N (np. F3.22a, Codex · high, C: Claude Code · high) dla K-543 i K-544. Testy: Ranger21 i Muon na `LayerNorm(axis=1)` z wejściem 3D i 4D (układ ConvNeXt) względem wektora torch, Shampoo na biasach, skalach i wagach `Conv2D` G=1 względem Shampoo na tensorze torch, oznaczenia w `test_unit_axes.py`. Nie blokuje F3.23. | przyjęta (D-114) → F3.22a (PLAN.md, na polecenie właściciela) |
| Z-117 | 2026-12-19 | F3.22N-C, Claude Code | AdaFactor: zamiast strażnika `self.beta2 != 0.999` (D-113) domyślne `beta2=None` jako brak ograniczenia harmonogramu, do tego test jawnego ograniczenia (dziś niewykryte w kontroli czułości). Zmiana publicznego API, więc za zgodą właściciela, np. razem z Z-116. | przyjęta (D-115) → F3.22a (PLAN.md, na polecenie właściciela) |
| Z-118 | 2026-12-20 | F3.22a-C, Claude Code | K-546 dopisać do zadania ConvNeXt w F7 (przed testem L1) albo do najbliższego T+N, które zmienia `train/models/vision/convnext.py`. Test: `gamma` ma `unit_axes == ()`, Ranger21 z `use_gc=True` zmienia ją przy stałym gradiencie, a Muon daje krok `torch.optim.SGD` na wektorze (C,). | przyjęta → zadanie T+N dla ConvNeXt z K-546 w szkicu F7 (PLAN.md, na polecenie właściciela) |
| Z-119 | 2026-12-20 | F3.23N-C, Claude Code | **Pilna.** Przed F3.24 rozstrzygnąć Q-33. Potem małe T+N w `nn/optim/schedulers/` (np. F3.23a, Codex · high, C: Claude Code · high) dla K-549–K-553. Testy: wznowienie `GradualWarmup` z `after_scheduler` w fazie po rozgrzewce przy wspólnym i osobnym celu, start `after_scheduler` przy mnożniku 3 i wspólnym celu, `after_scheduler=ReduceLROnPlateau` (metryka przekazana dalej albo `ValueError`), `OneCycleLR` nie zmienia `RMSProp.beta`, wznowienie ReduceLROnPlateau i AdaS z metryką `np.float32`. Pilna, bo F3.24N ma dodać znacznik klas potrzebujących metryki (K-384), a `GradualWarmup` z takim `after_scheduler` też go potrzebuje. Wariant: dopisać te K do F3.24 i F3.24N i rozszerzyć zakres zmian F3.24N o `gradual_warmup.py`, `onecycle_lr.py` i `base_scheduler.py`. | przyjęta (D-116) → K-549–K-553 w F3.24 i F3.24N, zakres F3.24N rozszerzony o `nn/optim/schedulers/` (PLAN.md, na polecenie właściciela). Zrealizowana w F3.24N. |
| Z-120 | 2026-12-20 | F3.23N-C, Claude Code | K-554 (zanik przy rozgrzewce równej całości) i K-555 (walidacja argumentów, w tym nieskończona pętla WarmRestarts dla `milestone=0`) dołączyć do zadania z Z-119, jeśli powstanie, albo do punktu kontrolnego F3. Testy: minimum w indeksie `max_epochs` dla W = T i `ValueError` dla W > T, `ValueError` dla `warmup_steps=0`, `milestone <= 0`, `multiplier` < 1 i `pct_start` poza [0, 1]. | przyjęta → K-554 i K-555 w F3.24 i F3.24N (PLAN.md, na polecenie właściciela). Zrealizowana w F3.24N. |
| Z-121 | 2026-12-20 | F3.24, Codex | **Pilna.** Przed F3.24N rozstrzygnąć Q-34 i dopuścić osobną aktualizację oczekiwania dla batch w teście F2.6a na 0–5, bez zmiany asercji epok. Obecne wymaganie resetu po epoce wyklucza D-075 dla aliasu batch. | przyjęta (D-117) → zgoda na zmianę testu w promptach F3.24N i F3.24N-C (PLAN.md, na polecenie właściciela). Zrealizowana w F3.24N. |
| Z-122 | 2026-12-20 | F3.24N-C, Claude Code | **Pilna.** Przed F3.25 rozstrzygnąć Q-35 i dodać małe zadanie N (np. F3.24a, Codex · high, C: Claude Code · high) dla K-560 i K-561 w `gradual_warmup.py`, `reduce_lr_on_plateau.py` i ewentualnie `scheduler_manager.py`. Test K-560: `Trainer` z `GradualWarmup(W=2, after_scheduler=ReduceLROnPlateau)` i niezależna pętla w torch, LR w epoce 0 równy bazowej/W. Test K-561: pierwsza metryka NaN, sekwencja jak `torch.optim.lr_scheduler.ReduceLROnPlateau`. Przy wariancie (a) zgoda na zmianę oczekiwań w `test_gradual_plateau_metrics` i `test_gradual_metric_resume_from_peak` (jak D-117). Pilna, bo K-560 psuje rozgrzewkę w każdym treningu z `GradualWarmup` i schedulerem z metryką. Przy okazji można dodać walidację `total_steps` ≥ 1 w OneCycleLR i `warmup_epochs` ≥ 0 w GradualWarmup (drobne z przeglądu F3.24N-C). | zrealizowana w F3.24a (D-118, K-560–K-563), przegląd F3.24a-C w PLAN.md. |
| Z-123 | 2026-12-20 | F3.25, Codex | **Pilna.** W F3.25N uwzględnić K-564–K-566 z xfail, rozliczać lokalne kary raz dla całej kompozycji i pozostawić różniczkowanie SharpnessAware zamrożone (D-008). | zrealizowana w F3.25N (`452c213`) → K-564–K-566 w tabeli F3, F3.25N i F3.25N-C (pkt 5) w PLAN.md, na polecenie właściciela. |
| Z-124 | 2026-12-20 | F3.25N-C, Claude Code | **Pilna.** Przed F3.26 rozstrzygnąć Q-36 i dodać małe zadanie T+N (np. F3.25a, Codex · high, C: Claude Code · high) dla K-567–K-569 w `nn/regularizers/` (group_lasso, orthogonal, nuclearnorm, spectralnorm, maxnorm, base_regularizer, composite, information_bottleneck). Rekomendacja dla K-567: jednostki z `param.unit_axes` jak w `BaseOptimizer._unit_reduce_axes` (D-110). Osie jednostki trafiają na początek i wagę spłaszcza się do (jednostki, −1). Nieoznaczone wagi zostają przy osi 0. K-568: porównanie z liczbą albo z tablicą na urządzeniu wag. K-569: kara liczona na wagach głównych także w `autocast`, np. `amp._suspend_casting()` w `__call__` i `loss`. Testy: `Conv1D`, `Conv2D` i `Conv3D` z groups 1 i 2 oraz `Conv2DTranspose` względem wzoru po filtrach w torch, MaxNorm na warstwie `Conv2D` i `Dense` według Q-36, MaxNorm utworzony przed `use_gpu`, kara w `autocast` przy λ = 1e-8 (wartość i gradient w tolerancji float32). | przyjęta (Q-36 (a), D-120) → F3.25a (T+N) i F3.25a-C w tabeli F3 i §6 PLAN.md, zależność F3.25 → F3.25a |
| Z-125 | 2026-12-20 | F3.25a-C, Claude Code | Małe T+N w `nn/regularizers/` (np. F3.25b, Codex · medium, C opcjonalny) po decyzji o Q-37, albo dołączenie do punktu kontrolnego F3.27: K-570 (λ jako liczba Pythona w L1, L2, Orthogonal, NuclearNorm, SpectralNorm), K-571 (KL na statystykach w dtype wag głównych) i K-572 (docstring i ewentualnie jednostka 1D według Q-37). Opcjonalnie `loss(param)` wprost w `autocast` w jednym miejscu (`__init_subclass__` w `BaseRegularizer`), z docstringami L1, L2 i ElasticNet. Nie blokuje F3.26. | przyjęta (Q-37 (a), D-121) → F3.25b (T+N, K-570–K-573) i opcjonalny F3.25b-C w tabeli F3 i §6 PLAN.md, zależność F3.25a → F3.25b |
| Z-126 | 2026-12-20 | F3.25b, Codex | Przy zapisie stanu w F4 ustalić format zagnieżdżonych kar (K-574). Przetestować odtworzenie λ i wyniku ElasticNet oraz kompozytu o tych samych składowych z innymi wartościami początkowymi i zgodność z płaskimi stanami. | przyjęta → K-574 w szkicu F4 (zapis i odczyt) i w liście K promptu F3.27 w PLAN.md; F3.27: F4.2 (T+N) |
| Z-127 | 2026-12-20 | F3.26, Codex | **Pilna.** W F3.26N uwzględnić K-575–K-577, w tym K-576 i K-577 zasłonięte przez K-097. Dopuścić minimalną zmianę w `nn/layers/base_layer.py` przy podpinaniu normalizacji przez `set_param`, żeby SpectralNorm mógł odczytać bieżący tryb warstwy również bez wrappera. Sama flaga autograd nie rozróżnia treningu i ewaluacji. | zrealizowana w F3.26N (`9c27d51`) → K-575–K-577 w tabeli F3, F3.26N (zakres z `nn/layers/base_layer.py`) i F3.26N-C (pkt 6) w PLAN.md |
| Z-128 | 2026-12-20 | F3.26N, Codex | Przy kolejnej zmianie rdzenia usunąć nieużywaną inicjalizację `self.skip_grad = False` w `core/tensor/tensor.py:182`. Po K-015 w plikach Python zostało tylko to przypisanie. D-077 wyklucza implementację flagi. | przyjęta → szkic F4 w §4 (pierwsze zadanie F4 zmieniające `core/tensor/tensor.py`) i prompt F3.27 w PLAN.md, na polecenie właściciela; F3.27: prompt F4.1N |
| Z-129 | 2026-12-20 | Przegląd F3.26N-C, Claude Code | **Pilna.** Przed F3.27 dodać małe T+N F3.26a (Codex · high, C opcjonalny) w `nn/normalization/`, `nn/layers/spectralnorm.py` i `nn/layers/recurrent_base.py` po decyzji w Q-38. K-578: domyślna jednostka wagi według decyzji, testy torch dla `Conv1D`–`Conv3D` i transponowanych z groups 1 i 2 przez `set_param` bez `dim`, docstringi. K-579: `initialize(input_shape)` wrappera i `CheckpointBlock.initialize`. K-580: komunikat o parze LSTM. Przy okazji T posprzątać nieaktualne komentarze xfail w testach F3.26. Można też dołączyć to do F3.27, ale dziś domyślne użycie na splocie daje po cichu zły wynik. | przyjęta → F3.26a (T+N) z opcjonalnym F3.26a-C przed F3.27 w tabeli F3 i §6 PLAN.md, D-122 |
| Z-130 | 2026-12-20 | F3.27, Claude Code | Po merge po F3 przenieść zamknięte wpisy F3 z STATUS.md (ok. 3000 z 3800 linii: weryfikacje, przeglądy, naprawione K, rozpatrzone Z) i prompty F3 z PLAN.md §6 (ok. 2500 linii) do `docs/archive/F3.md`, jak Z-063 dla F2. Agent czyta STATUS.md na starcie każdego zadania. Zadanie S (Codex · medium) przed F4.1 albo przy pierwszej przerwie. | przyjęta → F4.0 (S) przed F4.1 w PLAN.md |
