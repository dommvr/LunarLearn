# STATUS — stan projektu LunarLearn

> Żywy dokument. **Agent czyta go na początku każdego zadania i aktualizuje na końcu** (AGENTS.md §7).
> Właściciel dopisuje tu decyzje. Szczegółowy plan i prompty: `docs/PLAN.md`.

Ostatnia aktualizacja 2027-01-01 — punkt kontrolny F8 (F8.15). Faza F8 zakończona, F9 rozpisana.

---

## 1. Gdzie jesteśmy

| | |
|---|---|
| Gałąź robocza | `rework`. F1.8 scalone z `rework-F1.8` w `e8eaf85`. |
| Punkt powrotu | tag `pre-rework` = commit `d381ff3`, stan `main` sprzed prac. Od F2.9 `main` zawiera `rework` (D-078). Po M3 scalono ponownie na polecenie właściciela: `8a5f45a` (2026-12-18, stan `8f27b83`). Po F3: `f2c9647` (2026-12-20, stan `84ab48d`). Po F4 i F5.2a: `ee7ed12` (2026-12-24, stan `6f0d489`), bez konfliktów. Po F5: `a1a0fe3` (2026-12-25, stan `66ac073`), bez konfliktów. Po F6 i F7.0a: `5a23668` (2026-12-26, stan `501308d`), bez konfliktów, wypchnięte razem z `rework` na polecenie właściciela. Po F7: `c68fdde` (2026-12-28, stan `764bb0b`), wypchnięte. Po F8: `af32766` (2027-01-01, stan `63209c8`), bez konfliktów, wypchnięte razem z `rework` na polecenie właściciela. |
| Bieżąca faza | **F9 — nowe warstwy, ML i narzędzia** (F0 zakończona w F0.4, F1 w F1.11 z M0, F2 w F2.9 z M1, F3 w F3.27 z M2 i M3, F4 w F4.11, F5 w F5.10 z M4, F6 w F6.9, F7 w F7.18, F8 w F8.15) |
| Następne zadanie | **F9.0** (S, Codex · medium): archiwum F8, `benchmark.py` (K-1012) i niestabilne testy narzędzi (K-984, K-1020). Prompt w PLAN.md §6, „Faza F9”. Pod RTX 4090 ma w F9 tylko F9.13. |
| Zdalne GPU | RTX 4090 na RunPod przez `scripts/remote_gpu.py`. **Pod tworzy przed zadaniem i zatrzymuje po nim właściciel (D-090).** Agent go nie włącza ani nie zatrzymuje, a przez MCP tylko odczytuje stan i adres (AGENTS.md §4.1). **Zweryfikowane 2026-12-17** (Claude Code) na podzie `a73neha00eocfh` z Network Volume `77rwos9kxi` (EU-RO-1): środowisko zainstalowane na wolumenie (nowy pod nie potrzebuje `setup`), `pytest -m gpu` 4196 passed (1747 s przy pustym cache kerneli; 104 s z cache kerneli na wolumenie, Z-093 zrealizowana), `pytest` 5897 passed, `start`/`status`/`log`/`stop` działają. Skrypt działa w PowerShellu i Git Bash (D-096). F3.27 (2026-12-20, Claude Code): pod `p4rmp0q6ggjqmq` na tym samym wolumenie, `pytest -m gpu` 4521 passed (185,83 s), treningi M2 i M3 przez `start`. F4.10 (2026-12-22, Claude Code): pod `ebr0g4wk4on3kc` na tym samym wolumenie, `nsys` 2026.1 dostępny, CPU poda ma limit 13,6 CPU przy 32 widocznych (Z-163). F4.10a i F4.10b (2026-12-23, Claude Code): ten sam pod. Od F4.10b skrypt sam ogranicza wątki BLAS (na tym podzie do 13). F4.10e (2026-12-23, Claude Code): nowy pod `5zgp8epy64hiki` na tym samym wolumenie. F4.10g (2026-12-24, Claude Code): nowy pod `lpnbteyf51jz3g` na tym samym wolumenie. F7.18 (2026-12-28, Claude Code): pod `at5qi4reg1v37a` na tym samym wolumenie, host AMD EPYC 7352 (2,3 GHz, `nproc` 13), więc kroki zależne od hosta 2,2–2,5× wolniejsze niż na wcześniejszych podach z Ryzen 9 7950X (Z-294). F8.14 (2027-01-01, Claude Code): pod `ntgxnqechpog0s` na tym samym wolumenie, host AMD Ryzen 9 7950X (`nproc` 13), dane TinyStories w `$MYML_DATA/tiny_stories`, wyniki w `/workspace/results/f814-tiny-stories`. F8.15 (2027-01-01, Claude Code): pod `zuztp3g0c7b3x7` na tym samym wolumenie, host AMD Ryzen 9 7950X, `nproc` 6. Codex: konfiguracja z `docs/REMOTE_GPU.md` §4.2 wykonana, Codex pracuje na podzie (F3.13, potwierdził właściciel 2026-12-18). Zob. „Środowisko zdalnego GPU (D-087, D-088)”. |
| Testy | **Ostatni check.py full: F8.15** `54f8b9d (clean)`, i5-4460, GTX 1060. CPU 23 287, wolne CPU 160, GPU bez `slow` 14 067 passed, 0 failed/skipped/xfailed. Ruff 6 w `lunarlearn` i `tests`, 0 w `scripts`. 479 s. Zestaw CPU: mediana 114,60 s. Ostatnie pełne `pytest -m gpu` na RTX 4090: F8.15, `54f8b9d (clean)`, 14 089 passed. |

### Punkt kontrolny F8 (F8.15, 2027-01-01)

Claude Code. Kod `54f8b9d (clean)`, bez zmian w bibliotece i testach. i5-4460 i GTX 1060 oraz RTX 4090, RunPod, pod `zuztp3g0c7b3x7` (EU-RO-1, wolumen `77rwos9kxi`, host AMD Ryzen 9 7950X, `nproc` 6). Skrypty poza repo, kopia na podzie w `/workspace/tmp/f815/`.
Najpierw pomiar zestawu CPU na wolnym komputerze, potem reszta. Właściciel przyjął propozycję (D-300).

**Zestaw CPU** (i5-4460, wolny komputer). `pytest -n 4 --dist loadfile`: 126,66 / 114,60 / 110,13 s, mediana **114,60 s** (limit 120 s, D-230, w F7.18 122,85 s). Zwykły `pytest` 252,38 s. Każdy przebieg 23 287 passed, 14 275 deselected.
Szybkie testy według obszarów: core 9129, nn 4748, data 3056, train 2604, ml 2536, tokenizer 801, scripts 130, amp 64, pozostałe mniej. Najdłuższe: setup `test_imports` 9,11 s (koszt importu), `test_loss_scaler::test_dynamic_scale…` 4,04 s.

**Pełna kontrola** `check.py full`: CPU 23 287, wolne CPU 160, GPU bez `slow` 14 067 passed, 0 failed/skipped/xfailed, 479 s. **`pytest -m gpu` na RTX 4090** (14:06:22–14:07:53 UTC, cztery części obok siebie): core 9817, ml 925, nn i amp 1283, reszta 2064, razem **14 089 passed, 0 failed**.
Ruff: `lunarlearn` i `tests` 6 (3 F841, 2 B007, 1 F401; w F7.18 11), `scripts` 0.

**Kamienie milowe** (RTX 4090, 14:16:49–14:22:11 UTC).

| Przebieg | Z kernelami | Bez kerneli | Próg |
|---|---|---|---|
| M2 bez AMP | 82,23%, epoka 3,120 s | 82,05%, 3,636 s | ≥ 70% |
| M2 z AMP | 82,17%, 3,780 s | 82,31%, 4,283 s | ≥ 70% |
| M3 bez AMP | 1,512080, 12,94 ms/krok, 0,808 GiB | 1,523988, 18,76 ms, 1,230 GiB | ≤ 1,9 |
| M3 z AMP | 1,519802, 15,99 ms, 0,594 GiB | 1,520537, 22,96 ms, 0,891 GiB | ≤ 1,9 |

**Czas kroku wobec F7.18** (RTX 4090, ten sam pod, 14:09:49–14:16 UTC, ms). Inny procesor hosta niż w F7.18, więc bazę powtórzono na kodzie `64f0c3d` (Z-294). M2 i M3 w trzech seriach (mediana), modele obrazowe w dwóch (obie wartości, bez AMP / z AMP).

| Model | Kod F7.18 | Obecny bez kerneli | Obecny z kernelami |
|---|---|---|---|
| M2 bez AMP / z AMP | 8,95 / 10,48 | 8,89 / 10,37 | **7,33 / 8,78** |
| M3 bez AMP / z AMP | 18,57 / 21,86 | 18,31 / 21,71 | **12,07 / 15,24** |
| ConvNeXt-T, partia 8 | 84,77 / 86,07 · 85,44 / 87,32 | 81,24 / 83,80 · 81,65 / 84,52 | **57,63 / 58,86 · 56,47 / 59,24** |
| MobileNetV2, partia 16 | 65,52 / 73,81 · 64,43 / 71,80 | 67,76 / 74,21 · 64,74 / 72,41 | **53,81 / 62,46 · 55,70 / 61,73** |
| ResNeXt-50, partia 16 | 94,17 / 91,08 · 93,43 / 86,91 | 91,61 / 86,37 · 90,40 / 85,69 | **81,24 / 75,23 · 80,54 / 75,71** |
| ResNet-18, partia 32 | 50,40 / 48,30 · 50,61 / 49,12 | 50,54 / 48,30 · 50,48 / — | **46,21 / 44,05** (pierwsza seria) |

**L3 na nowych ziarnach.** ResNet-18 na CIFAR-10, ziarno 45, 15 epok z AMP (14:23–14:29 UTC): **91,87%** (próg 88%), bez `autocast` przy ewaluacji 91,86%. Faster R-CNN, ziarna 2026 i 45, RTX 4090 i CPU poda: mAP@0.5 **1,0000** w czterech przebiegach (próg 0,9). TinyStories według D-297.

**Pochodne 2. rzędu.** Losowe grafy wobec `torch.autograd.grad(create_graph=True)`, float64, rzędy 1–3: CPU 300 grafów, 46 z 46 operacji z zakresu F8.10, największa różnica względna 2,5e-14. GTX 1060 60 grafów, 45 operacji, 4,5e-15. Zero niezgodności. `NotImplementedError` w regularyzatorach i GAN został tylko w klasie bazowej.

**K-1012, przyczyna.** Po ok. 6–7 s ciągłej pracy sterownik GTX 1060 (560.94) schodzi z P2 (1556 MHz, pamięć 3802 MHz) do P5 (759 i 810 MHz), przy 50–53°C i ok. 24 W. Krok M3 rośnie z ok. 80 do ok. 267 ms, także gdy M3 działa sam (250 kroków, spadek po ok. 6,5 s). Nowy proces zaczyna znów w P2. To nie skutek kolejności M2 i M3 ani pamięci (pula 939 MiB).
Na RTX 4090 nie występuje: M3 po M2 w jednym procesie 12,06 ms z kernelami i 18,47 ms bez. Każdy czas z GTX 1060 zebrany po ponad ok. 6 s ciągłej pracy jest więc niepewny. Poprawka `benchmark.py` → F9.0, reguła w AGENTS.md §4.2. Właściciel może też ustawić w panelu NVIDIA tryb „Preferuj maksymalną wydajność” (niesprawdzone).

**Skaler AMP (Z-327).** GAN na mieszaninie 8 gaussów, GTX 1060, 600 wywołań `step`, kara R1, skala od 1024.

| Strata | Wzrost co | Pominięte kroki D / G z 600 | Skala na końcu |
|---|---|---|---|
| Wasserstein, ziarno 0 | 5 (dziś) | 195 / 0 | między 32 768 a 65 536 |
| Wasserstein, ziarno 0 | 100 | 4 / 2 | |
| Wasserstein, ziarna 0–6 | 2000 | 0 / 0 | 1024 |
| Wasserstein, ziarna 1–6 | 5 | 194–195 / 0–1 | 32 768 |
| vanilla, ziarna 1–6 | 5 | 0 / 0–1 | 65 536 |

- M2 i M3 z AMP (RTX 4090, kilka zadań naraz, więc bez czasów): wzrost co 5 / 100 / 2000 daje M2 82,17% / 82,39% / 82,39% i M3 1,521298 / 1,517227 / 1,523435. Pominięty najwyżej 1 krok z 3128.
- Jakość Wassersteina jest niestabilna także w float32 (udział próbek przy skupiskach 0,005–0,907 zależnie od ziarna), więc nie świadczy o AMP. `d_loss` bez `inf` (K-1040 potwierdzone).
- Decyzja właściciela: domyślnie co 100 (D-300 pkt 8, F9.2).

**DDPM (K-999, Z-302).** Energia EMA minus energia bieżących wag na wspólnych próbach szumu, model z `test_eight_gaussians`. Ujemna wartość oznacza, że EMA jest lepsza.

| Ziarno | GPU float32, 16 prób: średnia ± odchylenie, wygrane EMA | CPU float64, 8 prób |
|---|---|---|
| 42 (test) | −0,0501 ± 0,0174, 16/16 | −0,1083 ± 0,0258, 8/8 |
| 7 | −0,0750 ± 0,0252, 16/16 | −0,0232 ± 0,0232, 7/8 |
| 123 | −0,0214 ± 0,0184, 14/16 | −0,0543 ± 0,0208, 8/8 |
| 2026 | −0,0204 ± 0,0127, 15/16 | −0,0892 ± 0,0139, 8/8 |
| 2027 | −0,0646 ± 0,0186, 16/16 | −0,0367 ± 0,0178, 8/8 |
| 2028 | −0,1001 ± 0,0212, 16/16 | nie mierzono |
| 2029 | −0,0081 ± 0,0306, 8/16 | −0,0347 ± 0,0171, 8/8 |
| 2030 | −0,0615 ± 0,0170, 16/16 | nie mierzono |

EMA jest średnio lepsza na każdym ziarnie, a pojedyncza przegrana to szum próbkowania. Test liczy na CPU w float64 z ziarnem 42, gdzie zapas to ok. 4 odchylenia. Warunek `averaged <= current` zostaje, K-999 zamknięte.

**Sonda F9** (skrypty poza repo). Gotowe wagi wobec torch, CPU, float32: ResNet-18 największa różnica logitów 3,3e-6 i te same top-5, GPT-2 small 1,2e-4, `generate` pisze poprawny angielski tekst. Modele nie wymagają zmian, a BERT wymagałby (segment embeddings, GELU z erf, eps 1e-12, WordPiece).
Prototypy na CPU w float64: `DropConnect`, VAE i `Crop2D` zgodne z torch i NumPy do 1e-14, HMM z wyliczeniem wszystkich ścieżek, CRC32C z wektorami RFC 3720. Mapowanie nazw i sumy plików są w opisie F9.10 i F9.11 w PLAN.md §4. `tensorboard` pociąga 8 pakietów (m.in. `grpcio` i `protobuf`), jeszcze go nie zainstalowano.

**K, Z i decyzje z promptu.** Wszystkie wymienione K i nowe K z F8 są zamknięte. Otwarte zostają K-885 i K-886 (serwery zewnętrzne), K-984, K-1012 i K-1020 (F9.0) oraz K-1041 (świadome ograniczenie).
D-008 (F8.10), D-009 (F8.13, D-294), D-026 (F8.7), D-136 pkt 1 (F8.9), D-176 (F8.2), D-246 (F8.3) i D-249 są wdrożone i opisane. Nowych K nie ma.

**Kryterium fazy F8:** spełnione w całości.

**Ocena F8.**
- **Przeglądy w [PLAN] się opłaciły.** F8.10 dostało po przeglądach dwie dodatkowe sesje (3a, 3b) i kroki 4a, 8a i 12e (K-1014–K-1027). F8.7 miało przegląd po sesjach i dwa razy poprawki z niego (K-1003, K-1013). Effort xhigh i przegląd po każdej sesji zostają.
- **Seria F8.11b–e** to cztery małe zadania z przypadków, których prompt nie wymienił: połączeń kar z `Trainer`, AMP i stanem. Nowa zasada w PLAN.md §2: prompt funkcji połączonej z `Trainer` zawiera listę kombinacji do sprawdzenia.
- **Pominięte opcjonalne przeglądy C:** F8.4a, F8.5, F8.9a i F8.11. Kontrole F8.15 nie znalazły błędów w tych obszarach, więc bez nadrabiania.
- **Agenci** (stopki commitów). Codex: F8.1–F8.6, F8.7 (poza wynikami sesji 5), F8.7a, F8.8, F8.9, F8.9a, większość F8.10, F8.11b, F8.12, F8.12b, F8.13 i F8.13N. Claude Code: F8.11, F8.11c–e, F8.13a, F8.14, F8.14a, część F8.10 i przeglądy. Tę część F8.10 przejrzał Codex (`4dae977`). Reguła „inny agent niż autor” zachowana w zadaniach z przeglądem.
- F8 trwało od 2026-12-28 do 2027-01-01. Od merge `c68fdde` jest 213 commitów, 146 plików. Merge `rework` → `main` po F8 wykonany na polecenie właściciela (`af32766`).

**Tor W i strona.** W1–W8 dalej czekają, a `examples/website/` nie istnieje. Ze strony gotowe jest tylko Home z sesji T1. W1 czeka na T4, W2 na T1 i T7, W3 na T1–T3, W4 na T5 i T7, W5 na T1 i T6, W6 i W7 na T8, W8 na T7 (próbki TinyStories też na T2).

**Pod.** Przebiegi 14:03:15–14:29:19 UTC, na koniec stan `RUNNING` (MCP, 14:29 UTC), bez działających zadań. Poda nie zatrzymywano (D-090), właściciel dostał informację, że może go wyłączyć.

### F8.14a — `ModelEMA` z LLaMA na GPU i szybsze kodowanie BPE (2027-01-01)

Claude Code. Testy `e77bcd7`, naprawa K-1052 `e4d27b5`, test pierwszego wywołania `5ca984f`, Z-332 `bb938dd`. i5-4460, GTX 1060, bez poda.

- **Naprawa K-1052.** Pierwsze wywołanie złączonego SwiGLU w `FeedForward.forward` przechodzi przez `self.activation._run_with_pending_state`, czyli tę samą obsługę co `BaseLayer.__call__`. Nie użyto sugerowanego `initialize` z kształtem: na zwykłej ścieżce `Activation.forward` nie woła `initialize` i `output_shape` zostaje `None`, więc stan na GPU różniłby się od CPU. `compare.py` (`e77bcd7` wobec naprawy, CPU i GTX 1060): forward i gradienty bitowo równe, czas bez wyraźnej zmiany.
- **Testy K-1052.** Nowy `tests/nn/transformer/test_feedforward.py` porównuje stan wszystkich warstw `FeedForward` i LLaMA z CPU (ścieżka zwykła, złączona, AMP). `test_model_ema.py::test_fused_swiglu`: dwa kroki AdamW w pętli ręcznej i epoka `Trainer` z walidacją, z AMP i bez, wobec wzoru i przebiegu CPU w float64. Licznik wywołań potwierdza złączony kernel. Tolerancja średniej wobec CPU to 1e-6, a z AMP 1e-3. AdamW ma w teście `epsilon=0.1`, bo pierwszy krok wzmacnia błąd gradientu do lr/ε razy.
- **Z-332.** `BPETokenizer` trzyma ID kawałków między wywołaniami `encode` i `encode_batch`. Kluczem jest kawałek po `lowercase` i wzorcu. `train` i `load` czyszczą pamięć, `save` jej nie zapisuje. Limity: 65 536 kawałków po najwyżej 32 znaki. Limit długości jest potrzebny, bo bez wzorca kawałkiem jest cały tekst. Pozostałe kawałki są pamiętane tylko w jednym wywołaniu, jak dotąd. Ręczna zmiana `merges` lub `special_tokens` po pierwszym `encode` nie odświeża zapamiętanych ID (opisane w docstringu).
- **Pamięć przy limicie** (`tracemalloc`): 11 MB dla słów po 4–12 liter, 84 MB w najgorszym przypadku (32 znaki po 4 bajty, bez scaleń). Po 1000 dalszych tekstach bez wzrostu. Cały plik `valid` (27 630 historii) zajmuje 13 108 kawałków i koduje się w 6,1 s.
- **Kontrola czułości** (`mutate.py`). K-1052: wykryte brak oznaczenia, błędny kształt i wyłączona złączona ścieżka. Zamianę bramki i wartości tylko w pierwszym wywołaniu wykrył dopiero test z `5ca984f`. BPE: wykryte 11 z 11, w tym brak czyszczenia w `train` i `load`, limit ignorowany i przesunięty o jeden, limit długości, klucz bez wielkości liter, pominięta normalizacja i pamięć w `save`. Uszkodzenie modelu przy nieudanym `load` wykryła dopiero dopisana asercja.

**Kodowanie BPE** (`compare.py`, `e4d27b5` wobec kodu z `bb938dd`, CPU i5-4460, po 6 procesów, mediany w ms, dwa przebiegi). Historie z `valid`, słownik 4096, wzorzec `gpt2`, pamięć czyszczona przed każdym pomiarem. Wyniki bitowo równe.

| Przypadek | Przebieg 1 | Przebieg 2 |
|---|---|---|
| 3000 historii po jednej | 3495 → 828,5 (−76,3%, `clear`) | 3476 → 769,7 (−77,9%, `clear`) |
| 300 historii po jednej | 333,8 → 103,9 (−68,9%, `clear`) | 336,8 → 98,9 (−70,6%, `clear`) |
| 300 historii jako jeden tekst | 98,52 → 98,67 (+0,1%) | 95,28 → 94,22 (−1,1%) |
| jedna historia, pusta pamięć | 0,962 → 0,991 (+3,0%) | 0,917 → 0,955 (+4,2%) |

Ostatni wiersz nie jest `clear`. To najwyżej 0,04 ms na pierwszy tekst. Nowych K i Z nie ma.

### F8.14 — przykład TinyStories (2027-01-01)

Claude Code. Testy loadera `6cdba13`, loader `3e7d666`, test przykładu `fbb40a8`, przykład `aad26bd`, poprawka wypisywania `5bd5c60`. Pod `ntgxnqechpog0s` (RTX 4090, RunPod, EU-RO-1, wolumen `77rwos9kxi`), host **AMD Ryzen 9 7950X**, `nproc` 13. Próg L3 spełniony według oceny właściciela (D-297).

- **Loader `load_tiny_stories`** (`data/datasets/datasets.py`, eksport w `__init__.py` i `_DATASETS`). `split` `train`/`valid`, `max_stories`, okna jak `load_tiny_shakespeare`, `return_text` zwraca listę historii. Plik jest czytany porcjami po 1 mln znaków, ściśle jako UTF-8, i dzielony na `<|endoftext|>`, także w środku linii. Czytanie kończy się po `max_stories`: 100 000 historii to 2,2 s, a wszystkie 8,2 s na podzie. Z tokenizerem każda historia kończy się `<eos>`. Bez tokenizera ID 0 oznacza koniec historii. Pobieranie jest zawsze pełne, bo sprawdza MD5.
- **Sumy (D-204).** Plik treningowy pobrany w całości na podzie (2027-01-01 04:27 UTC, 2 227 753 162 B): MD5 `f14749c06624ab6311c8e50ca80f4043`, SHA-256 `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443`, zgodne z oid LFS na Hugging Face. Plik walidacyjny ma sumy z F7.10. Historie niepuste policzone `str.split` na pełnych plikach: train 2 717 495, valid 27 630. Pierwsza historia `valid` zaczyna się w środku zdania, tak jest w oryginale.
- **Testy.** `test_loaders.py`: miniatura w `CASES`, `DIGESTS` i `LARGE` oraz 3 testy dla podziału, `max_stories` (bajt `\xff` za limitem daje błąd tylko przy odczycie) i `<eos>` z prawdziwym `BPETokenizer`. `test_network.py`: pełny plik walidacyjny (liczba, początki i koniec historii z `str.split` na podzie) i nagłówek pliku treningowego. Sieć: 2 passed lokalnie. `tests/examples/test_tiny_stories.py` (`slow`, ok. 30 s, bez sieci) uruchamia przykład w podprocesie na 300 historiach zapisanych w teście: GPT-2 2×64, strata poniżej ln 300 − 2, zapis tokenizera, wag i cache tokenów, ponowne użycie cache.
- **Tokenizer** (pod, `BPETokenizer(get_regex("gpt2"), lowercase=False)`, `mode="heap"`). Trening: 8,2 MB (10 000 historii) 0,7 s, a 20,2 MB 1,5 s, dla słownika 2048 i 4096. Kodowanie 16 mln znaków: historiami po jednej 5,4–5,6 s, jednym wywołaniem na złączonym tekście 1,2–1,3 s. `encode` używa pamięci podręcznej kawałków tylko w jednym wywołaniu (Z-332). Znaków na token: 3,66 przy 2048 i 3,95 przy 4096. Wybrano 4096, trening na pierwszych 20 000 historiach trwa 1,3 s. Kodowanie całego pliku treningowego (2 717 495 historii, 2 184 987 346 znaków) to 552 916 410 tokenów w 763,5 s, a walidacyjnego 5 582 566 tokenów w 7,8 s. Tokeny trafiają do cache jako `uint16`, bo lista Pythona zajęłaby ok. 20 GB.
- **Wybór modelu** (pod, AMP, AdamW, losowe tokeny, słownik 4096, kontekst 256, batch 64, ms/krok w stanie ustalonym). LLaMA (bez EMA, K-1052): d256×6 6,45 M 47,4 · d288×6 8,34 M 46,2 · d384×6 13,77 M 55,2 · d384×8 17,31 M 74,4 · d512×8 29,5 M 193,9 przy batchu 128. GPT2 (z EMA): d288×6 7,25 M 50,0 · d384×6 12,32 M 58,6 · d384×8 15,87 M 79,4. Batch 128 daje tyle samo tokenów na sekundę. Wybrano **GPT2 d384×6, 6 głów, 12 318 720 parametrów, `keep_prob=1.0`**: LLaMA z `ModelEMA` pada na GPU (K-1052), a plan dopuszcza oba modele. 24 000 kroków × 64 × 256 = 393 mln tokenów, ok. 0,71 epoki.
- **Przykład `examples/04_tiny_stories.py`.** Argumenty `--device`, `--steps` (24 000), `--batch-size` (64), `--amp`, `--prompt` (domyślnie 10 pierwszych promptów z `Evaluation prompts.yaml`, wpisanych w skrypt), `--max-stories`, `--vocab-size` (4096), `--d-model` (384), `--n-layers` (6), `--data-home`, `--no-download`, `--out-dir`. AdamW (lr 1e-3, β2 0,95, wd 0,1), `WarmCosineAnnealing` po krokach (rozgrzewka min(1000, kroki/10), spadek do 1e-4), AMP, `ModelEMA(decay = 1 − 10/kroki)` (0,999583). Trening idzie w dwóch wywołaniach `train`, żeby podać stratę po 1/10 przebiegu. Próbki z `generate(do_sample=True, top_p=0.9, temperature=0.8, eos_id=<eos>)` do `<eos>` albo końca kontekstu, ziarno 42. `sys.stdout.reconfigure(errors="replace")`, bo na Windows w potoku cp1250 próbka słabego modelu kończyła się `UnicodeEncodeError` (pierwszy przebieg `affected`).
- **Trening L3** (zadanie `F8.14-train`, kod `aad26bd (clean)`; późniejszy `5bd5c60` zmienia tylko wypisywanie). Przebieg 04:51:47 – ok. 05:30 UTC: kodowanie 12,7 min, trening **23,75 min, 59,38 ms/krok**. Strata walidacji (cały plik `valid`, float32): po 2400 krokach 1,8461 (wagi treningowe), po 24 000 krokach 1,3444 (wagi treningowe) i **1,3328 (wagi EMA, perplexity 3,79)**. llama2.c 15M ma 1,072 przy słowniku 32 000, więc straty nie porównuje się wprost. Wyniki na podzie: `/workspace/results/f814-tiny-stories` (`model.npz` z wagami EMA, `tokenizer.json`, cache tokenów 1,1 GB). Przeniesione z `/workspace/runs`, bo `remote_gpu.py status` pokazywał katalogi `--out-dir` jako zabite zadania.
- **Próbki** (prompty 1–10 z `Evaluation prompts.yaml`, po ⟶ tekst modelu, „ / ” to nowy akapit). Właściciel uznał próg (co najmniej 8 z 10 spójnych) za spełniony. Wstępna ocena agenta: spójne 2, 3, 5, 7, 9 i 10, z drobnymi lukami 1 i 6, słabsze 4 (słowo „punate”) i 8 (krótka, niegramatyczny morał).

1. „…She was so weak she could ⟶ not walk anymore. / Lucy was sad, but she understood why her friend was so weak. She went back to her home and thought about what she had done. When Lucy returned to her house, she saw that the star had changed her feast and had hurt herself. Lucy was so sad that she had not been able to make it better, but she was very thankful to the star. / From that day on, Lucy never forgot how much she loved the star, and she never forgot how much she loved it. She learned that sometimes, even if we want something different, we must always think about it.”
2. „…tried to open it, when suddenly ⟶ she saw something inside. It was a small puppy! The girl was very happy and hugged the puppy. / The girl and the puppy became best friends. Every day, they would go on adventures together and explore the world around them. The girl and the puppy were so happy together.  / The girl was so glad that she was able to help the puppy and keep it company. And the puppy was always happy to have a new friend.”
3. „…out. The hamster immediately realized that ⟶ he needed to find a way to help the mouse. / So, the hamster asked the mouse to come and help him. Together, they both managed to climb over the log. The mouse was very thankful to the hamster for helping him. / The hamster and the mouse were very happy and became best friends. They spent many days together in the forest and the hamster was always there to help. / The end.”
4. „…he remembered his mum's words " ⟶punate, we should go home now and find something else to eat." / Jack felt sad that he hadn't been able to ride the bike, but he knew that he shouldn't have gone to the park without getting too wet. He promised himself that he would never forget his mum's words, but he was happy to have found something to eat.”
5. „…toys. Alice said, "Why don't we ⟶ go on an adventure?" / Ben smiled and said, "Yes, let's go on an adventure!" / So, they went off on an adventure. Alice felt excited and excited. She followed Ben everywhere. They went to the park and played tag. Ben even found a cool pond and asked Alice if she wanted to go swimming in it. / Alice was so happy and said, "Yes, I want to go swimming in the cool water!" / So, off they went! Alice had a wonderful time on her adventure and soon forgot all about the boring pond. She laughed and played in the water until it was time for bed.”
6. „…He said, "I'm sorry, Alice, but ⟶ it's not fair to take any of your plans. That's not fair." Alice looked down at her friend and said, "No, I won't. I want to keep playing!" / Ben sighed and said, "Okay, Alice, you can keep playing and having fun. But remember to mind your plans and not leave your plans alone." Alice smiled and agreed. She quickly went outside and played with her friends. / The moral of the story is that it's important to respect other people's belongings and not take their time. It's important to take care of our plans and not take them away.”
7. „…She said, "Ben, why are you ⟶ sitting in the living room?" / Ben looked up and said, "I'm sorry, I didn't mean to make you sad." / Alice smiled and said, "That's okay, Ben. We can still have fun together. We can play games and have fun!" / Ben smiled and said, "Yes, that sounds like fun!" / They hugged each other and hugged. Then they decided to play something else. They took off their shoes and socks and went to the living room. / They played on the couch, and then they pretended they were having a tea party. They had a great time and made up their own games. They were very happy.”
8. „…She said, "Ben, why are you ⟶ so frustrated?" / Ben replied, "I'm so frustrated that I don't know what to do." / Moral of the story: Respect to use a hand and think before you act. It's always better to use your imagination and think before you act.”
9. „…hard that his mother told him ⟶ to stay inside. But the boy was stubborn and didn't listen.  / He went to the garden to find something to do. He saw a bottle of lotion and he thought it looked fun. He put some lotion on his hands and started to drink it. But then he saw something strange. The lotion was spoiled and smelled bad. He knew he had to go back home and get a new lotion.  / So the boy went back inside and found a new lotion. He put it on and felt much better. He learned that it is important to listen to his mother and not be stubborn.”
10. „…the guitar from a distance and ⟶ decided to follow it.  / The bunny hopped and hopped until he came to a big field. The bunny was very curious and wanted to explore. So, he hopped and hopped around, exploring all the wonderful things.  / Soon, the bunny came to a clearing and decided to come back home. He looked around and saw a big bear. The bear was growling and it looked very angry.  / The bunny hopped back, but the bear was still growling. The bunny was scared and wanted to run away, but he was too scared. Then, he heard the bear's voice. The bear saw the bunny and started to laugh. He said, "Do not be scared, bunny. I'm just playing the guitar. It's so much fun!" / The bunny was so happy and he smiled. He was glad he could follow the bear and make him happy. They became the best of friends.”

JSON slotu `transformer.story-samples` tworzy W8, nie to zadanie. Optymalizacji według §6.1a nie było: jedyne wąskie miejsce to kodowanie BPE poza zakresem (Z-332). Nowe: K-1052, D-297, Z-331, Z-332.

### F8.13a — kwantyzacja w `checkpoint` (2027-01-01)

Claude Code. Testy `403d3f9`, naprawa `9fa8cb2`, i5-4460, GTX 1060, bez poda. K-1051 zamknięte.

- **Naprawa.** `core/tensor/parameter.py` ma prywatną zmienną kontekstową `_compute_transform` z przekształceniem kopii obliczeniowej (domyślnie brak). `Parameter.to_compute` stosuje je na końcu, po normalizacji wag i rzutowaniu AMP. `quantization_autocast` ustawia je przez `_transform_compute`, a `checkpoint` zapisuje w forwardzie i odtwarza tylko na czas powtórzenia, także po wyjątku. Rozmiar bloku jest częścią przekształcenia. Zastępuje to podmianę metody klasy z F8.13N. Rdzeń nie importuje `quantization/`, publiczne API bez zmian.
- **Docstringi.** `checkpoint` wymienia kwantyzację wśród odtwarzanych ustawień, a `fake_quantize_8bit` opisuje NaN (sprawdzone z torch: −1 dla s = 0,1 i z = 10).
- **Testy.** Nowy `tests/quantization/test_checkpoint.py`, 13 przypadków CPU i 13 GPU, float64, wobec tego samego modelu bez `checkpoint`. Przed naprawą po 9 padało na CPU i GPU z K-1051. Po 4 dotyczące przywrócenia ustawienia po backward i wyjątku przechodziły już wcześniej.
- **Kontrola czułości** (`mutate.py`, CPU). Nowy plik wykrył 7 z 8 uszkodzeń: brak odtworzenia, ustawienie z chwili backward, brak przywrócenia (po każdym kontekście, tylko po powtórzeniu, tylko po wyjątku) i zgubiony rozmiar bloku (wszędzie, tylko w powtórzeniu). Ósme, `enabled=False` pozostawiające zewnętrzny kontekst, psuje też wyrocznię. Wykrywa je dotychczasowy `test_nested_scopes`.

**Koszt bez kwantyzacji** (`compare.py`, `403d3f9` wobec drzewa z naprawą, po 8 procesów, mediany w ms, dwa przebiegi). Wyniki bitowo równe, zmiana najwyżej +2,4%.

| Przypadek | CPU, przebieg 1 | CPU, przebieg 2 | GTX 1060, przebieg 1 | GTX 1060, przebieg 2 |
|---|---|---|---|---|
| 200 × `to_compute`, waga 4×4 | 1,004 → 1,015 (+1,2%) | 1,000 → 1,007 (+0,7%) | 8,331 → 8,422 (+1,1%) | 8,951 → 8,714 (−2,6%) |
| 200 × `to_compute`, waga 256×256 | 4,384 → 4,489 (+2,4%) | 4,424 → 4,473 (+1,1%) | 8,671 → 8,567 (−1,2%) | 8,751 → 8,668 (−1,0%) |
| Forward i backward z `checkpoint` | 1,373 → 1,367 (−0,4%) | 1,383 → 1,389 (+0,4%) | 1,221 → 1,239 (+1,5%) | 1,248 → 1,264 (+1,3%) |

Osobnych optymalizacji nie było. Bez nowych K, Q i Z.

### Przegląd F8.13-C (2027-01-01)

Claude Code. Zakres: `a1802b4`, `ac0847c`, `540bbd7` (Codex). i5-4460, GTX 1060, bez poda. **Jedna uwaga poważna (K-1051, Z-330), dwie drobne.** Naprawy 12 K są poprawne i usuwają przyczyny. Diff testów w F8.13N to zdjęte markery i import z D-295. Opisy commitów zgodne z kodem. Biblioteka i dotychczasowe testy bez zmian.

**Poważne, K-1051.** Model z `checkpoint` lub `CheckpointBlock` w `QuantizedModel` dostaje po cichu błędne gradienty. Forward i strata są poprawne, ale backward po wyjściu z kontekstu powtarza segment z pełnymi wagami. Błąd względny (maksimum na tablicę wag) 6–28% na CPU i GPU. To zwykłe użycie, bo `QuantizedModel.forward` zawsze zamyka kontekst przed backward.

**Drobne, bez K.**
- `fake_quantize_8bit` zostawia NaN, a torch zwraca dolną granicę zakresu (sonda: −1 dla s = 0,1 i z = 10). Docstring o tym nie mówi. NaN jest tu lepszy, bo nie ukrywa błędu.
- Tensor całkowitoliczbowy w `fake_quantize_8bit` jest obcinany bez błędu ([1, 2] przy s = 0,3 daje [0, 2] zamiast [0,9, 2,1]). Docstring wymaga typu zmiennoprzecinkowego.

**Losowe tensory wobec torch**, biblioteka z `540bbd7`, skale 10⁻³–10², z od 0 do 255, 0–4 wymiary, wartości także poza zakresem.

| Sprawdzenie | CPU | GTX 1060 |
|---|---|---|
| Afiniczne 8 bitów, float32 i float16 z dala od remisów, 200 tensorów na typ | 0 różnic wartości i gradientu | 0 różnic |
| Remisy x/s = k + 0,5 | różnice o 1 kod, w osobnej serii 1500 tensorów na typ tylko przy remisie | różnice o 1 kod |
| NF4 wobec wzoru, bloki 1–1000, float64 i float32 | maks. 4,0e−8 | maks. 4,0e−8 |
| FP8, wszystkie 31 744 nieujemne skończone wartości half wobec torch | 0 różnic | 0 różnic |
| Druga pochodna obu STE wobec torch | 6,3e−8 | 4,9e−8 |

Przy remisach wynik zależy od zaokrąglenia: torch mnoży przez odwrotność skali w float32, LunarLearn dzieli, jak we wzorze. Dla NF4 w half trzy wartości na GPU wybrały sąsiedni poziom niż wzór w float64. Kody CPU i GPU dla 600 innych tensorów half są identyczne.
Zgodne także: LoRA (baza i czynniki kwantyzowane), AMP, zagnieżdżone konteksty i cztery wątki naraz. Przy normalizacji wag sprawdzono tylko, że gradienty docierają do wszystkich wag.

**Trening MLP** 2-32-32-1 (1185 wag), y = sin(2x₁)·x₂, 256 punktów, SGD 0,1, 300 kroków, float32, trzy ziarna na CPU i trzy na GPU. Strata maleje w każdym przebiegu. Dane dla slotu `quantization.error`, zakres z sześciu przebiegów:

| Wagi | Strata końcowa | RMSE wag po treningu | Rozmiar |
|---|---|---|---|
| float32 | 0,086–0,206 | 0 | 4740 B |
| 8 bitów, skala z min i max tablicy | 0,097–0,146 | 0,0014–0,0018 | 1215 B |
| NF4, blok 64 | 0,120–0,161 | 0,0206–0,0217 | 614 B |

Dla 8 bitów wzór √(s²/12) daje to samo RMSE z dokładnością do 3,3%. Każda wartość zgadza się ze wzorem kwantyzacji do 1,3e−7 (8 bitów) i 3,0e−8 (NF4). Rozmiar 8 bitów liczy bajt na wagę oraz skalę i punkt zerowy (5 B) na tablicę. Na GPU ziarno nie ustalało inicjalizacji, więc trybów nie należy tam porównywać między sobą.

**Dopisane testy.** `mutate.py --gpu` na starych testach wykrył 9 z 23 uszkodzeń. Nowe testy wykrywają pozostałe 14 (`mutate.py`, CPU, 14/14).

| Uszkodzenia, wcześniej niewykryte | Nowy test |
|---|---|
| Reguły STE dla `create_graph=True` (8 bitów bez maski, NF4 podwojony) | `test_utils.py::test_second_order_ste` |
| Brak walidacji skali, punktu zerowego i rozmiaru bloku | `test_affine_rejects_invalid_arguments`, `test_rejects_invalid_block_size` |
| Rozmiar bloku kontekstu, `enabled=False` wewnątrz kontekstu, za wczesne przywrócenie metody | `test_quantization.py::test_nested_scopes` |
| Hook widzi kwantyzację albo nie działa | `test_activation_hook_sees_only_layer_operation` |
| `bits=8` przyjęte po cichu | `test_unsupported_bits` |
| Wagi bez kwantyzacji w `no_grad` i po zamrożeniu, pominięty rozmiar bloku modelu | `test_quantized_model.py::test_constant_weights_are_quantized` |

`test_affine_random_float32` dodaje porównanie z torch w float32. Testu K-1051 nie ma w repo, bo pada na obecnym kodzie.

**Weryfikacja.** `check.py full` przeszedł, liczby w wierszu „Testy”.

**Optymalizacje.** Autor nie podał pomiaru, a wersja sprzed naprawy nie działała, więc `compare.py` nie ma z czym porównać. NF4 dla 4 mln wag zajmuje pojedynczo ok. 0,35 s na CPU i 9 ms na GTX 1060 (i5-4460). Kod nie ma pętli po blokach. Łatwego zysku nie znalazłem.

### F8.13N — naprawa kwantyzacji (2027-01-01)

Codex, `ac0847c`. Zamknięto K-021, K-198, K-475 i K-1042–K-1050. W testach zdjęto markery i za zgodą właściciela usunięto jeden zbędny import pytest. Bez zmian asercji.

- NF4 wybiera bliższy z dwóch sąsiednich poziomów przed zaokrągleniem skali. Przy remisie wybiera niższy indeks. Operacje tablicowe zastępują pętle i kopie na hosta bez macierzy N × 16. Skale E4M3FN mają typ uint8, krok podnormalny 2⁻⁹ i nasycenie skończonych wartości przy ±448.
- STE przez `ops._unary_op` dopisuje wkład do gradientu wejścia. Dla NF4 przepuszcza go w całości, dla `utils.fake_quantize_8bit` tylko przy kodzie z [0, 255] przed przycięciem. Funkcja pomocnicza NF4 zachowuje obejście dla stałych i no_grad.
- QuantizedModel i kontekst symulują NF4 przy każdym `Parameter.to_compute()`, również w inferencji. Rdzeń nie ma globalnego hooka dla wag, więc kontekst tymczasowo podmienia metodę klasy, z ustawieniem lokalnym dla kontekstu i przywróceniem po wyjątku. Bez kwantyzacji aktywacji i bez cache wag. Dla 8 bitów skala i punkt zerowy są jawne w osobnej funkcji.

**Kontrole** na `a1802b4 + uncommitted changes`, i5-4460, GTX 1060. Oba `quick tests/quantization --gpu` (przed i po wyłączeniu hooków aktywacji na czas kwantyzacji kopii) dały po 22 CPU i 18 GPU passed. Następnie `affected` zebrał wszystkie testy i wybrał 39/226 plików (wyniki wyżej). Wszystkie trzy kontrole zwróciły kod 1 wyłącznie przez F401 po zdjęciu markerów. Po usunięciu importu tylko w test_quantized_model.py powtórzono dla niego `quick --gpu` (D-197), kod 0. We wszystkich przebiegach 0 failed/skipped/xfailed. Dodatkowa sonda CPU potwierdziła 256 dekodowań i 1008 kodowań FP8 z torch, 20 kombinacji długości i rozmiaru bloku NF4 ze wzorem i zagnieżdżanie kontekstów.

### F8.13 — testy kwantyzacji (2027-01-01)

Codex, `cf5bff7 + uncommitted changes`, i5-4460, GTX 1060. Odmrożenie D-294. Zmiany tylko w `tests/quantization/` i STATUS.md. Moduł pozostaje na L0 do naprawy. Wszystkie porażki mają ścisły `xfail`.

| Grupa | passed | xfailed | K |
|---|---:|---:|---|
| Afiniczna kwantyzacja 8-bitowa i STE | 0 | 4 | K-1042 |
| Pakowanie i rozpakowanie | 4 | 2 | K-1043 |
| FP8 E4M3FN | 2 | 4 | K-1044–K-1046 |
| NF4, dekwantyzacja i STE | 4 | 7 | K-198, K-475, K-1046 |
| QuantizedModel, stan, SGD | 0 | 9 | K-021, K-1047–K-1050 |
| Kontekst QAT | 2 | 2 | K-021 |

**Kontrakt testów dla F8.13N.** W repo brakuje afinicznej fake quantization. Testy przyjmują `quantization.utils.fake_quantize_8bit(tensor, scale, zero_point)`. Dla dodatniej skali s i z = round(zero_point) kod q = round(x/s) + z, wynik s · (clip(q, 0, 255) − z). STE przepuszcza gradient dla 0 ≤ q ≤ 255 przed przycięciem. Porównanie z PyTorch po zaokrągleniu z. Skale NF4 koduje osobna funkcja FP8. Wyrocznia NF4 wybiera najbliższy poziom symetrycznej tablicy projektu przed zaokrągleniem skali, a do odtworzenia wartości zaokrągla skalę przez `torch.float8_e4m3fn`.

W treningu model ma używać wag NF4 w forwardzie i aktualizować pełne wagi przez SGD. Po wczytaniu stanu lub kroku SGD kolejny forward musi uwzględnić nowe wagi. K-021 zasłania K-1047–K-1050. Po samej poprawce `super()` sonda nadal zgłasza TypeError w linii 12. K-198 zasłania K-475 i konwersję skal. Test gradientu sprawdza sumę wkładów z dwóch ścieżek. Kontekst QAT sprawdzony dla 4 bitów przy wyjściu przez wyjątek oraz z `enabled=False`.

**Kontrola czułości.** `mutate.py --gpu --patch` poza repo po tymczasowych poprawkach, z `--runxfail` na kopii bazowej 22 CPU i 18 GPU passed, 0 failed/skipped/xfailed. Wykryte 5/5 na CPU. `test_affine_8bit_values_and_ste` wykrył zaokrąglenie zamiast przycięcia, STE przepuszczający gradient poza zakresem i brak zaokrąglenia punktu zerowego. `test_quantize_4bit` wykrył argmin po osi 0 zamiast 1, `test_4bit_ste_accumulates` wyzerowany gradient. Poprawki służyły tylko do kontroli testów.

**Weryfikacja.** `check.py quick tests/quantization --gpu` na kodzie repo dał CPU 8 passed i 14 xfailed, GPU 4 passed i 14 xfailed, 0 failed/skipped. Ruff 7 bez wzrostu.
Kontrola `affected` wybrała wszystkie 226 plików ze względu na nowy conftest.py (wyniki w wierszu „Testy”). Po doprecyzowaniu samych numerów K w markerach `test_quantized_model.py` powtórzono `quick --gpu` dla tego pliku (D-197). CPU 5 xfailed, GPU 4 xfailed, 0 passed/failed/skipped, Ruff bez wzrostu.

### Przegląd F8.10-C, sesja 4 i całe zadanie (2027-01-01)

Claude Code. Zakres: `7eb2315`, `1146a15`, `63c9370` (Codex) i kryterium ukończenia planu. Sesję 3 pisał Claude Code, a sprawdził Codex (`4dae977`). Intel Core i5-4460, GTX 1060, bez poda. **Bez uwag poważnych. Jedna drobna (K-1041, Z-329 przyjęta, D-293).** Kryterium z §1 planu jest spełnione, K-1027 pozostaje zamknięte. Biblioteka i dotychczasowe testy bez zmian.

**Losowe grafy**, float64, 47 wzorców operacji z zakresu (też normalizacje, GELU i swish), segmenty zagnieżdżone do 3 poziomów, `63c9370 (clean)`.

| Seria | Grafy CPU | Grafy GTX 1060 | Segment wobec przebiegu bez segmentu | Wobec torch |
|---|---:|---:|---|---|
| Bez zmian `requires_grad`, do trzeciego rzędu | 60 | 10 | 0 niezgodnych, maks. 5,0e−15 | 0 niezgodnych, maks. 3,6e−12 |
| Zamrażanie i odmrażanie | 195 | 14 | 0 niezgodnych, maks. 1,6e−15 | różnice opisane niżej |
| To samo z nieliniowymi hookami | 90 | 10 | 0 niezgodnych, ta sama liczba wywołań hooków | jak wyżej |

- Na GTX 1060 kernele włączone i wyłączone dają ten sam wynik (maks. 8,4e−16). H·v wobec różnic centralnych (krok 1e−5, 70 grafów): maks. 5,0e−8.
- Po zmianie `requires_grad` torch i LunarLearn różnią się też bez segmentu, bo ich pochodne mają inną budowę. Próba 70 grafów, 636 tablic, porównanie z pochodną bez zamrażania: w 12 pełny jest tylko LunarLearn, w 1 tylko torch (K-1041), w 8 żaden.
- Przypadki brzegowe kroku 12e zgodne z przebiegiem bez segmentu: wynik będący zamrożonym wejściem, wszystkie wejścia zamrożone, hook na samym wejściu, `inv` za zamrożonym wejściem, zwolnienie powtórzenia bez GC. Zmiana `Parameter.frozen` po forwardzie i wejście śledzone dopiero po forwardzie nadal dają `RuntimeError`.
- Dziesięć operacji spoza zakresu (osiem z listy D8, `unary_op`, `elementwise_op`) zgłasza `NotImplementedError` z nazwą w `grad` i `backward`, w segmencie i poza nim.

**Zakres, testy i opisy.** Krok 12e zmienia tylko `utils.py`, krok 13 tylko testy. Oczekiwane wartości pochodzą z torch, wzoru albo przebiegu bez segmentu. Opisy commitów i §7 planu są zgodne z kodem.

**Dopisane testy.** `mutate.py --gpu` wykrył 15 z 19 uszkodzeń, w tym 5/5 w obsłudze segmentu. Trzy kolejne wykrywają nowe testy:

| Uszkodzenie, wcześniej niewykryte | Nowy test |
|---|---|
| Reguła sigmoidu `y(1 − y)`, która gubi ogon | `test_second_order_edges.py::test_sigmoid_tail` |
| Powtórzenie swish w float16 (1000 · 100 przekracza zakres) | `test_second_order_fusions.py::test_half_gate_keeps_large_products[swish]` |
| Powtórzenie SwiGLU w float16 | `…[swiglu]` |

Czwarte, powtórzenie fuzji bez `autocast` z forwardu, zostaje niewykryte. Z analizy kodu: silnik i tak wyłącza wtedy rzutowanie, więc obliczenie idzie w typie źródła, a różnicą są zaokrąglenia. Testy AMP przechodzą w swoich tolerancjach.

**Zwykły krok.** `compare.py`, `63c9370`, M1–M3 quick z benchmarku `1bfc102` (forward, strata, backward i krok SGD, bez Adama), 8 procesów na wersję, dwie serie, zmiana mediany w procentach. Gwiazdka oznacza `clear`. **Brak potwierdzonego przekroczenia 3%, także łącznie, więc małe przyrosty się nie sumują.**

| Baza, urządzenie, kernele | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|
| `1bfc102`, CPU | +0,6 / +3,0 | −2,5\* / −3,2 | −6,8\* / −7,9\* | −16,6\* / −16,9\* |
| `1bfc102`, GTX 1060, wyłączone | −0,9 / −1,5 | −3,1 / +0,4 | −3,9\* / +4,1 | −5,7\* / −1,6 |
| `1bfc102`, GTX 1060, włączone | −0,2 / +7,3 | +1,9 / +4,3 | −14,9\* / −21,1\* | −1,8 / +8,7 |
| `4f27175`, CPU | −5,0 / −8,3 | −0,9 / +4,5 | +0,4 / −10,8\* | +1,2 / −2,3 |
| `4f27175`, GTX 1060, włączone | +0,4 / −3,2 | −2,6 / +2,8 | −5,3 / +6,6 | +0,2 / +6,5 |

- Druga seria ma wyraźnie większy rozrzut (M1 na CPU dla `4f27175`: 5,1 → 8,0 ms), więc komputer był wtedy obciążony. Żaden wzrost nie jest `clear`.
- Bitowo: CPU identyczne z `1bfc102` i `4f27175`. GTX 1060: M1 i M2 identyczne, M3 identyczne z `4f27175` oraz z `1bfc102` bez kerneli (różne tokeny, bo przy powtórzonych atomowe dodawanie nie jest powtarzalne). Z kernelami wobec `1bfc102` znana różnica z F8.7, 448 z 2080 logitów, maks. 4,77e−7.

**Kroki odłożone (D-275).** Brak. `F8.10-kandydat-krok-4` (`e1f14b7`) to wdrożona już kopia, nic od niej nie zależy.

### F8.10 E, sesja 4, kroki 12e, 13 i 14 (2027-01-01)

**Brak kroków odłożonych. Koszt łączny względem `1bfc102` bez potwierdzonej regresji ponad 3% (D-275).** Codex, `rework`, Intel Core i5-4460, GTX 1060, bez poda. Plan zrealizowany. Krok 12e w `7eb2315`, krok 13 w `1146a15`. Krok 14 zamyka plan. Bez zmian publicznego API i poziomów modułów. Brak nowych K, Z i Q.

**Pomiar D-275.** `compare.py`, dwie serie po 8 procesów na wersję, przypadki quick z benchmarku w `1bfc102`, w M3 różne indeksy tokenów. Zmiana mediany w procentach. Gwiazdka oznacza `clear`. Przyrost kroku 12e dla `4f27175 + uncommitted changes` względem `4f27175`. Krok 13 dodał wyłącznie testy i dokumentację. Koszt łączny dla `1146a15 (clean)` względem `1bfc102`.

| Baza i urządzenie | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|
| `4f27175`, CPU | −0,7 / −4,1 | +1,8 / −0,0 | +0,3 / +0,0 | +1,7\* / −0,5 |
| `4f27175`, GTX 1060 | +1,9 / +1,3 | −1,8 / −2,1 | −0,9 / −0,6 | +0,8 / +0,6 |
| `1bfc102`, CPU | +3,9 / −3,1 | −0,4 / −8,0\* | −4,5 / −8,5\* | −9,3\* / −15,9\* |
| `1bfc102`, GTX 1060 bez kerneli | +2,3 / +0,3 | +0,7 / +2,3 | −7,6\* / −2,9 | −5,2 / −7,2 |
| `1bfc102`, GTX 1060 z kernelami | −8,9\* / −3,4 | −4,9 / −2,6 | −26,1\* / −20,1\* | −4,5 / −0,9 |

Logity, straty, gradienty i wagi identyczne bitowo z `4f27175` na obu urządzeniach oraz z `1bfc102` na CPU i GTX 1060 bez kerneli. Z kernelami wobec `1bfc102` obie serie zwracają kod 1 tylko przez M3. Różni się 508 z 2080 logitów, maksymalnie 9,54e−7, jak po fuzjach F8.7 w sesji 3b. To porównanie obejmuje też przyspieszenie po F8.7. M1 na CPU w obu seriach `NOT CLEAR`.

**Krok 12e (K-1027).** Segment odtwarza ścieżki z pierwszego forwardu. Przy x = 2, w = 3, y = x²w² po odmrożeniu w pochodna dx daje gradient 24, a dx² + y daje 1752. Hook na h = w² dla dx + y dostaje raz 8 i po podniesieniu do kwadratu daje dw = 384. Porównanie ze wzorem i zwykłym grafem obejmuje oba API, segmenty zagnieżdżone i karę aktywacji. Zmiana `Parameter.frozen` w obu kierunkach między forwardem i powtórzeniem nadal daje `RuntimeError` przy `to_compute()`.

- Próba pamięci bez GC, CPU i GTX 1060, float64, `4f27175 + uncommitted changes` (tylko nowe testy) i `4f27175 + uncommitted changes` (poprawka). Łańcuch 10 kolejnych kwadratów wagi 128×128, wynik mnożony przez x. Liczba żywych tablic kwadratów na końcu powtórzonego forwardu bez zamrażania 10 → 10, po zamrożeniu w między przebiegami 1 → 10 (+1152 KiB). Po zwykłym backwardzie zawsze 0.
- Przed poprawką po 15 porażek na CPU i GPU. Po poprawce `quick` dla replay, checkpoint i zwalniania grafu 198 CPU i 94 GPU passed. `mutate.py --gpu` wykrył 3/3 uszkodzenia. Brak włączenia `requires_grad` wykrył `test_unfreeze_with_live_derivative`, brak przywrócenia po sukcesie `test_unfreeze_path_through_derivative`, po wyjątku `test_restore_frozen_inputs_after_replay`.

**Krok 13 (D-278).** Wszystkie pięć fuzji ma już wspólną regułę `_composite_rule` z F8.7. Weryfikacja bez zmian biblioteki i dotychczasowych testów. `quick` 1 CPU i 234 GPU passed na `7eb2315 + uncommitted changes`. Zestaw obejmuje obie wersje GELU (także |x| od 40 do 10 000 w float16), Swish, SwiGLU, rotary i wagi uwagi.

- `test_masked_score_derivatives` sprawdza pierwszą pochodną i H·v po rozgłoszeniu masek, w tym wiersz bez kluczy, z kernelami i bez oraz z torch (float32, float64, AMP). Hook aktywacji raz na forward, hook gradientu raz na przebieg.
- `test_rotary_swiglu_block_hvp` sprawdza H·v dla wejścia i wszystkich wag `EncoderBlock` w float64 z torch. Test wymaga obecności trzech węzłów połączonych w grafie i sprawdza też wariant bez kerneli.
- Strażnik AST wymaga `rules=` poza siedmioma wyjątkami D8, a dla `_record_fusion` sprawdza przypisanie wspólnej reguły. Pomija `quantization/`.
- `mutate.py --gpu` wykrył 5/5 uszkodzeń. `test_record_backward_requires_rules` wykrył brak reguły matmul i brak wspólnej reguły fuzji. `test_masked_score_derivatives` wykrył brak maski w powtórzeniu. `test_rotary_swiglu_block_hvp` wykrył przesunięcie rotary o jedną pozycję i odłączenie wartości w SwiGLU.

**Kontrole pełne** na i5-4460 i GTX 1060. W obu 0 failed/skipped/xfailed i 7 dotychczasowych uwag Ruff.

| Krok i wersja | CPU | Wolne CPU | GPU bez `slow` | Czas |
|---|---|---|---|---|
| 12e, `4f27175 + uncommitted changes` → `7eb2315` | 23 194 | 159 | 14 008 | 475 s |
| 14, `1146a15 (clean)` | 23 195 | 159 | 14 012 | 560 s |

Dodatkowo na `7eb2315 + uncommitted changes` (testy z `1146a15`) 6 wolnych GPU passed, 0 failed/skipped/xfailed w 37,21 s. Zakres obejmował rdzeń, AMP, warstwy, aktywacje, transformer, testy modeli drugiego rzędu i przykład kerneli, bez sieci.

### Przegląd F8.7-C, sesja 6 (kroki 16a–18) i całe zadanie (2027-01-01)

Claude Code. Zakres: `e1c6cbd`, `759649c`, `4c14cda` (autor Codex) oraz kryterium ukończenia planu. Intel Core i5-4460 i GTX 1060, bez poda. **Bez uwag poważnych i drobnych do kodu biblioteki, bez nowych K i Z.** Jedyne braki dotyczyły testów i są uzupełnione.

**Fuzja attention**
- **Wobec wersji podstawowej i torch (float64).** 3000 losowych wywołań z backwardem, kernel użyty w 2679. Kształty z pustymi osiami, dziesięć rodzajów masek (także puste wiersze, liczby całkowite, NumPy i maska z większą partią niż wyniki), trzy układy pamięci, remisy, NaN, ±inf i wartości do 65504 albo 1e6, float16, float32, float64 i AMP.
  Wzorce wartości nieskończonych identyczne. W float32 i float64 największy błąd taki sam jak wersji podstawowej. W float16 i AMP fuzja myli się najwyżej o 0,25 eps, wersja podstawowa do 510 eps.
- **Typ wag.** Ten sam co bez kerneli, także z dropoutem i w `LocalAttention`. Prywatne `_scores` bez maski w AMP zwraca float16 zamiast float32, ale `dropout` w `_attend` i tak rzutuje wagi do float16.
- **Pochodne 1.–3. rzędu** w float64: największy błąd względny wobec torch 6e-15 (60 losowych przypadków). W AMP gradient z `create_graph=True` ma ten sam błąd co zwykły.
- **Pamięć grafu** dla 16×4×128×128 w float32 z maską: 20,0 → 4,0 MB, szczyt 24,1 → 12,1 MB.
- **Kompilacja.** Po pierwszych kształtach (z osią o rozmiarze 1 i bez niej) kolejne długości sekwencji nie kompilują nic nowego.

**Krok 16a.** K-1019 naprawione zgodnie z D-279. Powrót obliczeń w float16 osobno w GELU, Swish i SwiGLU oraz trzymanie rzutowanego wejścia wykrywają testy autora.

**Przełącznik.** Wyłączony daje bitowo wyniki i gradienty z `5684988` dla czterech klas attention × trzy tryby pozycji × cztery maski, CPU i GPU, na GPU także AMP i float16. Import, forward i backward bez CuPy działają, a import i `use_gpu()` nie budują żadnego kernela.

**Czułość.** 26 uszkodzeń. Z 25 pierwszych testy autora wykryły 17. Dwa są równoważne: dropout na pustej tablicy oraz stałe float16 w fuzji, bo skala float32 i tak wymusza float32. Pozostałe sześć i 26., mocniejsze uszkodzenie (logity rzutowane do float16) wykrywają nowe testy w `tests/core/backend/test_kernels.py` (8 przypadków GPU):

| Uszkodzenie, wcześniej niewykryte | Nowy test |
|---|---|
| Fabryka bez `cache` | `test_attention_fusions_are_built_once` |
| Backward z wag zaokrąglonych do float16, softmax w float16 | `test_attention_half_scores_keep_full_precision` |
| Brak `unbroadcast` przy masce z większą partią | `test_attention_mask_larger_than_batch` |
| float64 liczone w float32 | `test_attention_double_precision` |
| Brak maski w iloczynie g·p albo w wyniku backwardu | `test_attention_ignores_gradients_of_masked_keys` |

**Zakres i pomiary autora.** Zmiany mieszczą się w planie i D-279, odstępstwa są w §7, publiczne API bez zmian, opisy commitów poprawne. Procenty w tabelach sesji 6 przeliczone i zgodne, off i on z tej samej karty i hosta, suma SHA-256 lokalnego JSON dla W8 zgodna. Logów z poda nie sprawdzano.
Oba kierunki attention spełniają D9. `compare.py e1c6cbd 759649c`, GTX 1060, jedna seria po 4 procesy, cała warstwa attention 64×4×128×32 z maską, float32, forward i backward: 8,441 → 5,536 ms (−34,4%, `clear`), różnice najwyżej 2,4e-7. Łatwego zysku w zakresie nie znaleziono.

**A/B na GTX 1060**, i5-4460, `4c14cda (clean)`, 00:35–00:40 UTC. Pięć par osobnych procesów off → on, każdy model i tryb AMP osobno. Q1/mediana/Q3 z median procesów w ms. Przedziały rozłączne i żaden krok nie zwolnił, więc bez drugiej serii.

| Krok | off | on | Zmiana |
|---|---|---|---|
| M2 | 71,61/71,63/71,75 | 63,02/63,96/64,86 | −10,7% |
| M2 AMP | 82,71/82,79/83,68 | 75,07/75,41/75,48 | −8,9% |
| M3 | 118,34/118,50/118,80 | 75,45/75,73/76,31 | −36,1% |
| M3 AMP | 141,60/141,90/142,56 | 97,47/97,53/98,35 | −31,3% |

**Kryterium ukończenia spełnione.** Kernele i fuzje mają testy wobec wersji podstawowej i torch oraz zapisany zysk. Zgodność bitową z `5684988` przy wyłączonym przełączniku sprawdziły przeglądy kolejnych sesji. M2 i M3 są w progach (wyniki autora z RTX 4090) i szybsze niż w bazie. Import bez CuPy działa, przykład i JSON dla W8 są gotowe. K-1012 zostaje w F8.15.

**Testy.** `check.py full --sequential`, `4c14cda + uncommitted changes` (tylko nowe testy). CPU 23 179, wolne CPU 159, GPU 13 993 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 633 s.

### F8.7 E, sesja 6 — odtwarzanie aktywacji i fuzja attention (2027-01-01)

**Krok 16a, `e1c6cbd` (D-279, Z-317).** Zamknięte K-1019. GELU zapamiętuje typ obliczeń bez zatrzymywania kopii wejścia. Swish i SwiGLU przy obliczeniach half odtwarzają wzór w float32 na potrzeby `create_graph=True`. Zwykły backward i rotary bez zmian. Nowe testy przed poprawką wykazały dodatkowe 8 MiB w GELU oraz przekroczenie tolerancji float32 przez gradienty Swish i SwiGLU. Po zmianie oba warianty GELU, Swish i SwiGLU spełniają tolerancję. Dla Swish i SwiGLU błąd L2 drugiej pochodnej wobec torch float64 nie wzrósł względem wersji podstawowej ani w AMP, ani przy wejściu float16 poza AMP.

**Weryfikacja lokalna** na Intel Core i5-4460, GTX 1060. Baza `714dfa4 (clean)`, quick 636 CPU, 6 wolnych CPU i 361 GPU passed. Krok 16a `714dfa4 + uncommitted changes`, quick 636 CPU, 6 wolnych CPU i 370 GPU passed. Krok 17 `e1c6cbd + uncommitted changes`, quick backend, AMP, transformer i drugie pochodne modeli 550 CPU, 6 wolnych CPU i 505 GPU passed. W każdym końcowym quick 0 failed/skipped/xfailed, Ruff 7 bez wzrostu. `compare.py 5684988` dla obu kroków, cztery procesy na wersję. Przy wyłączonych kernelach na CPU i GTX 1060 (AMP) wyniki i gradienty GELU, Swish, FeedForward z bramką SwiGLU oraz attention z maską przyczynową zgodne bitowo.

**Krok 17.** Jeden węzeł `attention_scores` od QKᵀ do wag przed dropoutem. Maksimum i sumy po kluczach liczy CuPy, a `cupy.fuse` łączy operacje między redukcjami. Wiersze bez kluczy dopuszczonych przez maskę mają zerowe wagi i gradienty. Dla float16 obliczenia oraz zapisane prawdopodobieństwa są w float32. Kopia maski chroni backward i odtworzenie wzoru po zmianie maski. Przy biasie ALiBi lub relative, pustych danych i nadpisaniu `_attend` lub `_softmax` działa wersja podstawowa. Bez zmian publicznego API.

Testy porównują wyniki, wagi i gradienty z torch i wersją podstawową dla masek przyczynowych, kluczy i bez maski, w float64, float32, float16 i AMP. Osobno remisy przy ±1000 oraz druga pochodna z maską zmienioną po forwardzie. W pierwszej próbie klucz ±1000 wzmacniał błąd zaokrąglenia w dQ innych wierszy w samej wersji podstawowej. Test tworzy teraz skrajny wiersz przez Q i sprawdza też bezpośrednio gradient po iloczynie QKᵀ. W nowym teście przełącznika wyzerowano gradient między próbami off i on.

**Czułość**, `mutate.py --gpu`, i5-4460, GTX 1060, `e1c6cbd + uncommitted changes`. 6/6 detected. `test_gelu_amp_graph_releases_input_cast` wykrył przechowanie tensora w domknięciu. `test_amp_replay_matches_backward` wykrył brak `_suspend_casting` osobno dla Swish i SwiGLU. `test_attention_scores[float64-causal]` wykrył brak skali, pominięcie maski przed maksimum oraz dodanie iloczynu skalarnego zamiast odjęcia w projekcji.

**A/B D9** na wolnej RTX 4090, RunPod `uctv742pqwh2lz`, AMD Ryzen 9 7950X, `nproc 13`, CuPy 14.3.0, `e1c6cbd + uncommitted changes` z logów `F8.7-s6scores` i `F8.7-s6models`. Dwie serie po pięć par osobnych procesów off → on, pięć rozgrzewek. Q1/mediana/Q3 z median procesów w ms, w nawiasie skrócenie. Skrypt `/workspace/tmp/f87/s6ab.py` używa `scripts/benchmark.py`, 60 powtórzeń operacji na 64×4×128×128 z maską przyczynową M3 i skalą 1/√32. 2026-12-31 23:50:52–23:52:58 UTC, Nsight bez AMP po 30 iteracjach wraz z utworzeniem gradientu, 26 → 11 uruchomień i 0,3456 → 0,1583 ms na iterację. Oba kierunki przekraczają 20% w obu seriach przy rozłącznych kwartylach.

| Attention | Seria 1 | Seria 2 |
|---|---|---|
| Forward | 0,2397/0,2402/0,2407 → 0,1055/0,1072/0,1076 (55,37%) | 0,2393/0,2399/0,2399 → 0,1057/0,1057/0,1061 (55,94%) |
| Backward | 0,2045/0,2047/0,2051 → 0,0804/0,0805/0,0811 (60,67%) | 0,2045/0,2047/0,2048 → 0,0807/0,0807/0,0807 (60,58%) |
| Forward AMP | 0,2843/0,2857/0,2859 → 0,1195/0,1203/0,1203 (57,89%) | 0,2848/0,2860/0,2864 → 0,1200/0,1202/0,1206 (57,97%) |
| Backward AMP | 0,2342/0,2344/0,2349 → 0,0807/0,0807/0,0808 (65,57%) | 0,2343/0,2344/0,2347 → 0,0804/0,0806/0,0809 (65,61%) |

Pełne kroki M2 i M3 na tej samej RTX 4090, Ryzen 9 7950X, `nproc 13`, `e1c6cbd + uncommitted changes`, 2026-12-31 23:55:58 – 2027-01-01 00:02:36 UTC. Po 30 kroków, osobne procesy dla każdego modelu i trybu. W obu seriach kwartyle rozłączne, wszystkie kroki krótsze. Oba kierunki fuzji zostają według D9. Porównanie całych modeli obejmuje wszystkie kernele.

| Krok | Seria 1 | Seria 2 |
|---|---|---|
| M3 | 17,8953/18,0072/18,021 → 11,8415/11,8526/11,9778 (34,18%) | 17,9166/18,0157/18,1634 → 11,805/11,867/11,8909 (34,13%) |
| M3 AMP | 21,3127/21,3477/21,523 → 14,8511/14,9023/14,9542 (30,19%) | 21,2607/21,4227/21,5675 → 14,7813/14,8558/15,1599 (30,65%) |
| M2 | 8,7838/8,8033/8,8093 → 7,1832/7,224/7,3097 (17,94%) | 8,7193/8,7842/8,8089 → 7,2362/7,2927/7,313 (16,98%) |
| M2 AMP | 10,181/10,1971/10,2168 → 8,5744/8,6489/8,6854 (15,18%) | 10,188/10,2512/10,2766 → 8,6153/8,6447/8,7064 (15,67%) |

**Krok 18. Wyniki końcowe F8.7.** Wszystkie pomiary w tabelach poniżej pochodzą z RTX 4090, RunPod, AMD Ryzen 9 7950X, `nproc 13`. Wartości w parach bez AMP / z AMP. Baza z sesji 1 to `992f326 (clean)` z logu `F8.7-base` na `grr20oa4bnr9yy`, biblioteka jak w `5684988`. W sesji 6 na `uctv742pqwh2lz` dla M2 i M3 podajemy pierwszą z dwóch serii `F8.7-s6models` powyżej, `e1c6cbd + uncommitted changes` (kod z `759649c`). M3L, modele obrazowe, Nsight i JSON z logu `F8.7-s6final`, `759649c (clean)`, 2027-01-01 00:04:40–00:08:44 UTC. Kolumna off pozwala oddzielić wpływ przełącznika od innych zmian od sesji 1, m.in. Z-278.

| Mediana kroku w ms | Baza sesji 1 | Sesja 6 off | Sesja 6 on |
|---|---:|---:|---:|
| M2 | 8,788 / 10,210 | 8,803 / 10,197 | 7,224 / 8,649 |
| M3 | 18,218 / 21,507 | 18,007 / 21,348 | 11,853 / 14,902 |
| M3L | 88,370 / 61,645 | 89,070 / 61,133 | 67,455 / 42,975 |
| ConvNeXt-T, 8 | 82,690 / 83,453 | 79,813 / 83,584 | 55,426 / 58,538 |
| MobileNetV2, 16 | 63,756 / 71,194 | 64,206 / 71,498 | 53,849 / 60,672 |
| ResNet-18, 32 | 50,172 / 48,342 | 50,292 / 48,104 | 45,901 / 43,461 |

Po 5 rozgrzewkach 30 kroków. Dla M3L mediana pięciu procesów na wariant, dla modeli obrazowych jeden proces na wariant, `vision.py` z sesji 1. MobileNetV2 z AMP zgłosił 7 przepełnień skalera zarówno off, jak i on, tyle samo co w bazie. Pozostałe modele obrazowe 0. Nsight Systems, uruchomienia i suma czasu kerneli na krok w ms z 30 kroków.

| Model | Baza sesji 1 | Sesja 6 off | Sesja 6 on |
|---|---|---|---|
| M2, liczba | 928 / 1055 | 928 / 1055 | 599 / 726 |
| M2, ms | 4,482 / 4,551 | 4,411 / 4,561 | 4,170 / 4,236 |
| M3, liczba | 2061 / 2378 | 2061 / 2378 | 973 / 1278 |
| M3, ms | 7,980 / 7,213 | 8,010 / 7,228 | 5,330 / 4,558 |

**W8, `cuda-kernels.timings`.** Pełny JSON z `examples/gpu_kernels.py` na RTX 4090, Ryzen 9 7950X, `nproc 13`, `759649c (clean)`, 20 powtórzeń. Na wolumenie `/workspace/tmp/f87/s6final/timings.json`, lokalnie `.remote_gpu/F8.7-s6timings.json` poza Gitem. SHA-256 obu kopii `0bd693473f4213166b5095ab1625185a76a13e7b3fe5dddc7e895f0e935fc81c`. 165 unikalnych wpisów od 1024 do 10 240 000 elementów, 155 dodatnich median i 10 wartości null (fuse dla im2col i jego backwardu). Dla 10 240 000 elementów GELU forward CuPy → fuse → kernel 0,80351 → 0,06809 → 0,06536 ms, Adam 1,10260 → 0,45863 → 0,30847 ms.

**Końcowa weryfikacja D-259** na `759649c (clean)`. Lokalnie Intel Core i5-4460, `python scripts/check.py quick tests --slow -n 4`, 23 179 szybkich i 159 wolnych CPU passed, 0 failed/skipped/xfailed, 315 s. Ruff 7 bez wzrostu. Równolegle na RTX 4090, RunPod `uctv742pqwh2lz`, AMD Ryzen 9 7950X, `nproc 13`, log `F8.7-s6verify`, 2027-01-01. Domyślne przykłady z `--device gpu`, kernele on.

| Przebieg | UTC | Wynik |
|---|---|---|
| M2 | 00:09:29–00:10:11 | accuracy 82,23%, średnio 2,992 s/epokę po rozgrzewce |
| M2 AMP | 00:10:11–00:10:46 | accuracy 82,17%, średnio 3,526 s/epokę |
| M3 | 00:10:46–00:11:19 | strata walidacyjna 1,516659, średnio 12,27 ms/krok po rozgrzewce |
| M3 AMP | 00:11:19–00:11:57 | strata walidacyjna 1,523063, średnio 15,37 ms/krok |
| `pytest -m gpu -q` | 00:11:57–00:17:56 | 14 007 passed, 0 failed/skipped/xfailed, 23 360 deselected, 159 ostrzeżeń, 350,88 s |

Progi M2 ≥70% i M3 ≤1,9 spełnione w obu trybach. Wszystkie cztery zadania na podzie zakończone kodem 0, pod RUNNING pozostawiony właścicielowi (D-090). Plan zrealizowany, krok 16 zastąpiony przez 18 zgodnie z krokiem 13. Bez nowych K, Z lub Q. Pełne testy GPU i A/B na GTX 1060 oraz lokalny `check.py full --sequential` czekają na F8.7-C (D-259).

### F8.12b — R1 z każdą stratą i skalowanie kar w AMP (2027-01-01)

Wykonane bez osobnego przeglądu (D-292). Testy `bc3f2ec`, naprawa w kolejnym commicie. K-1040 zamknięte. Przy skalowaniu różniczkujemy S razy średnią ocen, więc do pojedynczej oceny trafia S/N. Po `amp.unscale` mnożymy przez N w precyzji głównej. Dla N = 1 nadal S/N = S. Pomiar pomijanych kroków pozostaje w F8.15. Bez zmian w `amp/`, `core/`, `requires_grad` i `frozen` (D-284).

Konstruktor i `step` sprawdzają te same ustawienia. Tylko włączone WGAN-GP wymaga Wasserstein. Trzy kroki R1 wobec torch dla czterech strat na CPU float64 i dla vanilla z AMP. Przy S = 65536 i N = 8 obie kary dają skończone `d_loss` i gradienty wag D zgodne z torch (liniowy D bez biasu).

**Weryfikacja** na i5-4460 i GTX 1060. `quick tests/nn/gans --gpu` przed naprawą (`4c95da0 + uncommitted changes`) CPU 117 passed i 9 xfailed, GPU 33 passed i 3 xfailed. Po naprawie (`bc3f2ec + uncommitted changes`) CPU 126 i GPU 36 passed, 0 failed/skipped/xfailed. Sonda MLP z tanh, N = 7, porównanie z `4c95da0` bitowo zgodne 5/5 dla `_input_gradient` w treningu bez skalowania i pod `no_grad` na CPU i GPU, także pomiar z AMP na GPU.

**Czułość** na `bc3f2ec + uncommitted changes`, `mutate.py --gpu` wykrył 5/5. Brak mnożenia przez N i różniczkowanie sumy wykrył `test_r1_steps[vanilla-True]`, pominięcie R1 poza Wasserstein wykrył `test_r1_steps[vanilla-False]`. Dopuszczenie standard z vanilla wykrył `test_non_wasserstein_penalty[vanilla]`, brak walidacji w kroku wykrył `test_penalty_enabled_later[gamma_gp]`.

### Przegląd F8.12-C (2027-01-01)

Claude Code, `7132829` i `74bc2cd` (Codex), i5-4460 i GTX 1060, bez poda. **Bez uwag poważnych i średnich. Jedna drobna usterka (K-1040)**, propozycje Z-327 i Z-328. Biblioteka i dotychczasowe testy bez zmian.

**Poprawność.** Wzory WGAN-GP i R1, droga do wag D i usuwanie S przed normą są poprawne. Diff testów w commicie naprawy to tylko usunięte markery xfail, a oczekiwane wartości pochodzą z torch. Opisy commitów i D-291 zgadzają się z kodem. Autor nie dodał optymalizacji, a łatwego zysku w zakresie nie znaleziono.

**Straty i kary wobec pętli torch.** Cztery straty × (bez kary, R1, WGAN-GP) × MLP i sieć splotowa z BatchNorm × CPU, GTX 1060 i AMP (S od 16), cztery kroki po dwie aktualizacje D. Dla strat innych niż `wasserstein` sonda omijała kontrolę z D-291. Największa różnica wag: CPU float64 2,2e−16, GPU float32 1,9e−7. AMP z tanh 3,0e−4. AMP z LeakyReLU do 1,1e−2, ale bez kary też do 9,9e−3, więc nie jest to skutek kary.

**Wznowienie.** Cztery straty × dwie kary, BatchNorm, Dropout i SpectralNorm w G i D, Adam, stan G, D, obu optymalizatorów, `G_ema` i skalera przez pliki, sześć kroków po wznowieniu. Bitowo jak bez przerwy w 8 z 8 przypadków na CPU i 8 z 8 na GTX 1060 z AMP. Po kroku pominiętym przez AMP zapisany gradient zawiera NaN, a wagi są skończone. Porównanie stanów musi więc traktować NaN jako równe.

**Pamięć.** `gc` wyłączony, te same przypadki: liczba tensorów i zajęta pamięć GPU stałe od kroku do kroku.

**D-284.** Kod i testy kar nie zmieniają `requires_grad` ani `frozen` po forwardzie. Pomocnicza pochodna używa nowego liścia. Nic nie odłożono, F8.12a nie jest potrzebne. Operacja bez reguły drugiego rzędu daje `NotImplementedError` z jej nazwą, a wagi D zostają bez zmian.

**L3.** Próg R1 autor sprawdził na ziarnie 0. Ziarna 1 i 2 (CPU, ok. 19 s) dają 8/8 skupisk oraz 97,4% i 94,4% w promieniu 4σ, więc próg ma zapas.

**Kontrola czułości.** `mutate.py --gpu`, `74bc2cd + uncommitted changes` (nowy plik testów). Dotychczasowe szybkie testy wykryły 4/4 uszkodzeń z promptu i 3 z 11 własnych (R1 bez 1/2, kary aktywacji z pomocniczego forwardu, brak kontroli opcji w `step`). Pozostałych 8 wykrywa dopiero `tests/nn/gans/test_penalized_training.py`:

| Uszkodzenie, wcześniej niewykryte | Nowy test |
|---|---|
| Forward kary w trybie eval | `test_batchnorm_discriminator` |
| Brak 1e−12 pod pierwiastkiem (NaN przy zerowym gradiencie) | `test_flat_discriminator` |
| Dodawanie kary albo jej wzór w float16, `enable_amp` pominięte lub zawsze False, `gamma_gp` pominięte | `test_step_precision` (GPU) |
| Cicha stała kara zamiast błędu | `test_missing_second_derivative` |

**Testy.** `check.py full` na `74bc2cd + uncommitted changes` (nowe testy, biblioteka bez zmian), i5-4460 i GTX 1060. CPU 23 177, wolne CPU 159, GPU 13 957 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 452 s.

### F8.12 — kary WGAN-GP i R1 (2026-12-31)

T+N, Codex, baza `cc35fcd`, testy `7132829`, naprawa w commicie z tym wpisem. Intel Core i5-4460, GTX 1060, bez poda.

- **K-894 i K-255** (historia w archiwum F7). Koniec blokady z D-204. `autograd.grad` różniczkuje sumę ocen D względem osobnego liścia, bez zapisu do gradientów wag i bez kar aktywacji z pomocniczego forwardu. W treningu `create_graph=True` zachowuje drogę do wag D, a `amp.unscale` usuwa S przed normą. Pomiar w `no_grad()` omija skalowanie i drugą pochodną. Dodawanie kary do straty D odbywa się w precyzji głównej.
- **D-284**. Porównanie z torch obejmuje `checkpoint` warstwy ukrytej bez zmiany `requires_grad` ani `frozen` przy żywej pochodnej. Nic nie odłożono. K-1027 pozostaje w F8.10, krok 12e.
- **Testy**. Przed naprawą `check.py quick tests/nn/gans --gpu --slow` na `cc35fcd + uncommitted changes` dało CPU 104 passed i 16 xfailed, wolne CPU 1 i 1, GPU 21 i 8 (K-894). Po naprawie na `7132829 + uncommitted changes` szybkie CPU 120, GPU 29 passed. Bez porażek i pominięć. `check.py affected --base cc35fcd` na `7132829 + uncommitted changes` (i5-4460, GTX 1060), 42/220 plików, CPU 2436, wolne CPU 73, GPU 771 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 188 s.
- **Wyrocznia**. Wartości i gradienty wag obu kar bezpośrednio i przez `gradient_penalty` wobec torch na CPU float64, GPU float32 i AMP z S = 16. Cztery kroki SGD po dwie aktualizacje D i jednej G dla każdej kary na CPU. L3 z R1 (γ = 0,1, 1300 kroków, ziarno 0) zachowuje progi 7/8 skupisk i 70% w promieniu 4σ. Sonda przed wdrożeniem dała 8/8 i 91,9%. Wstępna konfiguracja WGAN-GP (γ = 2, 1200 kroków, dwa kroki D) dała 8/8 i 33,7%, więc L3 sprawdza R1.
- **Czułość**. `mutate.py --gpu`, `7132829 + uncommitted changes`, 4/4 detected. `test_weight_gradient[cpu-standard-False]` wykrył odłączenie gradientu od wag D i jedno ε na partię. `test_weight_gradient[amp-standard-False]` wykrył normę przed odskalowaniem, a `test_penalized_steps[r1]` użycie próbek fałszywych zamiast rzeczywistych.

### F8.11e — statystyki kar poza stanem modelu (2026-12-31)

Claude Code, i5-4460 i GTX 1060, bez poda. Baza `23c4b23`. Commity `417327c` (testy) → `986235e` (naprawa). Podpisy publiczne bez zmian. Format stanu zmienia się tylko o brak czterech nazw (D-290).

**K-1039.** `nn/module.py` ma krotkę `_FORWARD_NAMES` i funkcję `_is_forward_value(name, value)`. Zapis pomija wartości forward w `Module` i `BaseLayer` (`_named_state_items`). Odczyt pomija je w `_StateLoad.module`, wspólnym dla wszystkich modułów, więc działa też w podklasach z własnym `_plan_load`. Atrybut `None` nadal przyjmuje zapisaną tablicę, np. bufor tworzony w pierwszym forward.

**Kopie pod `no_grad`** (`core/tensor/tensor.py`, `Tensor._copy`). Reguła zakłada, że `grad_fn` zostaje pod `no_grad`, a `clone()` i `astype()` go gubiły. Statystyka `to_mu(x).clone()` z ewaluacji trafiała więc dalej do stanu. Teraz kopia wyniku operacji zachowuje `grad_fn`, a kopia liścia pozostaje liściem, więc stała po `astype` nadal jest stanem. To jedyna zmiana w `core/`. Dotyczy samej nazwy operacji, wartości i gradienty są bez zmian.

**Granica reguły.** `ops.zeros`, `ops.ones` i `ops.random_normal` też ustawiają `grad_fn`. Stała utworzona nimi w `__init__` pod `mu`, `logvar` lub `last_output` nie trafia do stanu, a utworzona przez `Tensor(...)` trafia. Opisuje to docstring `Module.state_dict`.

**Testy.** `test_module_state.py`: `Module` i `BaseLayer`, atrybut zadeklarowany i nie, zapis po forward, `backward` i `no_grad`, z `CheckpointBlock` i bez, model nowy i używany, stare wpisy ze słownika i NPZ w obu trybach `strict`, odłożony odczyt leniwej warstwy, stałe pod czterema nazwami, średnia krocząca `center`. `test_latent_regularizer.py`: wznowienie `Trainer` z NPZ bitowo równe ciągłemu treningowi, `EarlyStopping` i `ModelEMA`, wszystko bez deklaracji `None`.

`compare.py` nie uruchomiono (prompt): kod kroku treningu bez zmian.

**Kontrola czułości.** `mutate.py` na CPU, 15 z 15 uszkodzeń detected, wszystkie w `test_module_state.py`.

| Uszkodzenie | Test |
|---|---|
| Reguła oparta na `requires_grad`, brak pomijania przy zapisie w `Module` i w `BaseLayer`, pominięty każdy wynik operacji niezależnie od nazwy, `None` nie jest wartością forward, `last_input` wymaga `grad_fn` | `test_forward_statistics_are_not_state` |
| Brak pomijania przy odczycie, zapisane `None` niepomijane | `test_statistics_of_older_files_are_skipped` |
| `Parameter` pominięty (dwa warianty), stałe `last_output` traktowane jak wejście | `test_constants_under_statistic_names_are_state` |
| Pominięty każdy zapisany wpis, także waga i tablica | `test_unknown_weight_under_statistic_name_is_unexpected` |
| Atrybut `None` odrzuca tablicę | `test_array_loads_into_declared_statistic_name` |
| Kopia bez `grad_fn` pod `no_grad` | `test_copied_forward_statistics_are_not_state` |
| Kopia liścia z `grad_fn` | `test_copied_constant_is_state` |

### F8.11d — kary lokalne obok samego InformationBottleneck (2026-12-31)

Claude Code, i5-4460 i GTX 1060, bez poda. Baza `2b462b0`. Commity `840c347` (testy) → `ec72bca` (naprawa). Podpisy publiczne i format stanu bez zmian.

**K-1038.** `Trainer.train` liczy samo globalne `InformationBottleneck` i jego podklasy przez istniejące `_with_local_penalties`, czyli jak sumę z jednym składnikiem. `trainer.regularizer` pozostaje karą użytkownika. Bezpośrednie wywołanie zwraca tylko KL, a kontrola ról i `ValueError` bez `mu` lub `logvar` są bez zmian. Podklasa, która nadpisuje samo `__call__`, jest w `Trainer` liczona przez `_model_loss`, tak jak w sumie. `MaxNorm` na warstwie działał po kroku już wcześniej, raz.

**Testy.** Nowy `tests/train/test_latent_regularizer.py`: wagi po 3 krokach SGD wobec pętli torch (enkoder `mu` i `logvar`, 16 przypadków CPU float64 i jeden AMP na GTX 1060), zamrożona warstwa, `MaxNorm`, stan i wznowienie z NPZ, bezpośrednie wywołanie, brak statystyk.

**Zgodność bitowa z `2b462b0`.** Sonda CPU, 59 z 59 wyników (wagi i historia) bez różnic: treningi w float64 i float32 bez kary, z karami wag, karami partii, sumami, zwykłą funkcją, samym `InformationBottleneck` bez kar lokalnych (oba `combine_mode`), z Dropout i akumulacją, oraz M1–M3 w rozmiarze quick. `compare.py` nie uruchomiono: krok z inną karą ma tylko jeden dodatkowy `isinstance`, a krok bez kary nic nowego.

**Kontrola czułości.** `mutate.py` na CPU, 9 z 9 uszkodzeń detected.

| Uszkodzenie | Test |
|---|---|
| Kara lokalna pominięta, kara lokalna dwa razy, KL dwa razy, `combine_mode` zgubiony, KL wyłączone przez karę lokalną, podklasa pominięta, opakowanie zapisane jako `trainer.regularizer`, kary lokalne w bezpośrednim wywołaniu | `test_training_matches_torch` |
| `MaxNorm` dwa razy | `test_layer_maxnorm_projects_once_per_step` |

**Nowe K-1039** (poza zakresem, Z-326): `mu` i `logvar` z ostatniego forward trafiają do stanu modelu i mogą zablokować jego wczytanie.

### F8.11c — kary lokalne obok kary partii i role kar (2026-12-31)

Claude Code, i5-4460 i GTX 1060, bez poda. Baza `8914f7b`. Dwie pary commitów: `46288f6` → `786787c` (K-1035) i `b3567ca` → `53791df` (K-1036, K-1037). Podpisy publiczne i format stanu bez zmian.

**K-1035.** `Trainer` liczy samą karę partii jak sumę z jednym składnikiem. Prywatne `_with_local_penalties` tworzy `CompositeRegularizer` na jedno wywołanie, z `combine_mode` tej kary, a `trainer.regularizer` pozostaje karą użytkownika. Własna klasa z `needs_batch`, która nie dziedziczy po `BaseRegularizer`, też uruchamia kary lokalne i rzutowanie `MaxNorm`.

**K-1036, K-1037.** `_check_penalty_roles(model, global_penalty=None)` sprawdza każdy moduł, każdy parametr (także warstw z `trainable=False`) i każdy składnik sumy, a w karze globalnej kary aktywacji, także podane pojedynczo. Granica bez zmian (D-136): kara z `set_param` leniwej warstwy przy iteratorze jednorazowym nie jest widoczna na starcie. Opisuje to docstring `Trainer.train`. Błąd wejścia podaje klasę kary, która wymaga śledzonego X, także własnej.

**Testy.** `test_second_order_regularizers.py` §9 (wagi po 3 krokach SGD wobec pętli torch, 12 przypadków CPU i jeden AMP na GTX 1060, wywołania bezpośrednie), `test_batch_regularizers.py` (liczba wywołań, zamrożona warstwa, `MaxNorm`, stan i wznowienie z NPZ), nowy `tests/train/test_penalty_roles.py` (6 klas kar × 6 miejsc × pojedynczo i w sumie × 3 kary globalne, poprawne użycia, X jako krotka, lista i słownik).

**Zgodność bitowa z `8914f7b`.** Sonda CPU, 43 z 43 wyników (wagi i historia) bez różnic: 40 treningów w float64 i float32 bez kary, z karami wag, sumami, zwykłą funkcją i samą karą partii bez kar lokalnych, z Dropout i akumulacją, oraz M1–M3 w rozmiarze quick. `compare.py` nie uruchomiono: przy braku kary i przy zwykłej funkcji krok optymalizatora ma tylko jeden dodatkowy `getattr`, a z karą wag nic nowego.

**Kontrola czułości.** `mutate.py` na CPU, 16 z 16 uszkodzeń detected. Jedno z nich było za pierwszym razem źle zapisane (nie zmieniało zachowania, bo rzutowanie wykonywała druga gałąź) i po poprawieniu zapisu zostało wykryte.

| Uszkodzenie | Test |
|---|---|
| Kara lokalna pominięta, `combine_mode` zgubiony, kara partii wyłączona przez karę lokalną | `test_local_penalties_next_to_one_batch_penalty` |
| Kara lokalna liczona dwa razy | `test_batch_regularizer_sgd` |
| `MaxNorm` dwa razy, wcale, wcale przy karze bez `BaseRegularizer` | `test_layer_maxnorm_projects_once_per_step` |
| Opakowanie zapisane jako `trainer.regularizer` | `test_resume_one_batch_penalty_with_local_penalties` |
| Kara aktywacji w sumie nieodrzucona, tylko właściciele wag, pominięte parametry warstw z `trainable=False`, `InformationBottleneck` pominięty, kontrola po `on_train_start` | `test_misplaced_penalty_is_an_error_before_training` |
| Kara globalna niesprawdzana | `test_global_output_penalty_is_an_error_before_training` |
| Krotka X bez czytelnego błędu, X sprawdzane dopiero po leniwej inicjalizacji | `test_input_penalty_rejects_several_inputs` |

### Przegląd F8.11b-C (2026-12-31)

Claude Code, `21c227c..67c310a` (cztery commity Codexa), i5-4460 i GTX 1060, bez poda. **Bez uwag poważnych. Jedna uwaga średnia (K-1035) i dwie drobne (K-1036, K-1037)**, propozycja Z-324. Biblioteka i dotychczasowe testy bez zmian.

**Poprawność.** Wzory λ‖g‖² i 2λHg, wybór wag, jeden forward i użycie tej samej straty są poprawne. Oczekiwane wartości w testach pochodzą z torch albo ze wzoru, a diff testów w obu naprawach to tylko usunięte markery xfail. Dawne hooki z F8.11 dają te same wagi (Jacobian bitowo, HessianTrace do 2,2e−16). Wagi współdzielone liczą się w ‖g‖² raz. Opisy commitów i D-287 zgadzają się z kodem.

**Role kar.** Sonda CPU: 18 klas kar (SharpnessAware w obu trybach) w 13 miejscach (globalnie, w sumie, na warstwie, na warstwie bez wag, na kontenerze, na parametrze, jako `activity_regularizer`).

- Jacobian, HessianTrace i SharpnessAware działają globalnie i w sumie, a w każdym innym miejscu zgłaszają TypeError z nazwą. `SharpnessAware(detach=True)`, czyli ustawienie domyślne, nie zmienia wag zgodnie z docstringiem.
- Ciche pominięcia: K-1035 i K-1036. Kara wag na warstwie bez żadnej kary globalnej też nic nie robi, ale to udokumentowana zasada (docstring `BaseLayer`, D-136).

**Zgodność bitowa z `21c227c`.** 140 treningów na CPU i 140 na GTX 1060 z AMP, 0 różnic w wagach i historii. Bez kary, 9 kar wag i sum, tryb additive, zwykła funkcja, z karą warstwy i aktywacji, warstwy leniwe, Dropout, BatchNorm, CheckpointBlock, akumulacja 2 z niepełną grupą. Wznowienie z NPZ równe ciągłemu treningowi w 44 z 44 przypadków na każdym urządzeniu.

**Pamięć.** 76 scenariuszy na CPU i 76 na GTX 1060 z AMP, `gc` wyłączony, z CheckpointBlock i bez. Wyjątek w `batch_loss`, w środku pochodnej, w karze aktywacji, po `backward` i w `on_batch_end`. Po treningu nie zostaje żaden dodatkowy Tensor, gradienty są wyzerowane. Przy `on_batch_end` kary drugiego rzędu trzymają tyle tensorów co L2, a Jacobian o jeden więcej (kopia X).

**AMP.** Wartości kar zgodne z float32 do 1e−3, dla HessianTrace i SharpnessAware także przy 2^20 próbek. HessianTrace w `Trainer` liczy pochodne przez forward w float16, a dawny hook liczył je w float32, więc przy dużym λ skala AMP częściej się zmniejsza. 24 kroki, skala początkowa 1024: λ ≤ 0,01 bez pominiętych kroków, λ = 0,1 jeden, λ = 1 cztery (hook zero). Trening trwa dalej, więc nie jest to błąd.

**Kontrola czułości.** `mutate.py --gpu` na `67c310a (clean)`: 6/6 uszkodzeń z promptu detected. Z 13 własnych O5, O8, O9 i O10 wykryły dotychczasowe testy, a O11 (śledzenie X z loadera) za pierwszym razem było źle zapisane i po poprawce też jest wykrywane przez dotychczasowy test. Pozostałych 8 wykrywają dopiero testy dopisane w `tests/train/test_batch_regularizers.py`:

| Uszkodzenie, wcześniej niewykryte | Nowy test |
|---|---|
| Kara partii na warstwie bez wag, na kontenerze albo na parametrze pomijana | `test_batch_penalty_outside_weighted_layers_is_an_error` |
| Suma gubi `combine_mode` albo liczy kary warstw raz na składnik | `test_local_penalties_count_once_next_to_a_batch_penalty` |
| KL gubione obok kary partii | `test_information_bottleneck_counts_next_to_a_batch_penalty` |
| Strata główna liczona drugi raz | `test_batch_penalty_reuses_forward_and_main_loss` |
| Dtype wejścia niesprawdzany przed leniwą inicjalizacją | `test_jacobian_rejects_integer_input_before_lazy_initialization` |
| `Trainer` trzyma X i wyjście po kroku | `test_batch_graph_is_released_without_gc` |

Autor nie dodał optymalizacji, więc czasu M1–M3 nie mierzono ponownie. Łatwego zysku w zakresie nie znaleziono.

### F8.11b — kary bieżącej partii w Trainer (2026-12-31)

Codex, i5-4460 i GTX 1060, bez poda. Baza `21c227c`. D-287 opisuje podpis i zakres straty. D-284 zachowane, także przy `CheckpointBlock`. Żadna kara nie zmienia flag istniejącego tensora.

**Z-322** (testy `9e6389a`, naprawa `f009648`, K-1033, K-1034). Na bazie 17 porażek CPU i 4 GPU. Po oznaczeniu xfail na `21c227c + uncommitted changes` 577 passed i 17 xfailed CPU, 217 passed i 4 xfailed GPU. Po naprawie `quick --gpu` na `9e6389a + uncommitted changes` 594 CPU i 221 GPU passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. Wynik ten sam przed i po dodaniu ponownego użycia straty głównej i kontroli ról warstw bez parametrów.

- `test_batch_regularizer_sgd`, `test_batch_regularizer_amp` w `test_second_order_regularizers.py` porównują wagi po 3 krokach SGD z pętlą torch, MLP i Conv2D, CPU float64 i AMP (S = 1024). Wariant z akumulacją 2+2+1, L2, karą aktywacji na CheckpointBlock i deep_supervision uwzględnia każdy składnik raz.
- `test_batch_regularizers.py` sprawdza własność X, jeden forward, wejście int64, niewłaściwą rolę, zwykłą funkcję, stan i kontynuację z NPZ od granicy epok. Zachowane testy bezpośrednich wywołań i dawnych hooków F8.11.
- `mutate.py --gpu` na `9e6389a + uncommitted changes`, 4/4 detected. Poprzednią partię wykrył `test_trainer_matches_torch[jacobian-mlp]` (zwolniony graf), nieśledzone X wykrył `test_batch_regularizer_sgd[False-jacobian-mlp]`, brak drugiego składnika i podwójną karę przy akumulacji wykrył `test_batch_regularizer_sgd[True-jacobian-mlp]` (wagi).

**Z-323** (testy `9616219`, K-1032). Przed poprawką 12 porażek CPU i 8 GPU. Po oznaczeniu xfail na `f009648 + uncommitted changes` 480 passed i 12 xfailed CPU, 185 passed i 8 xfailed GPU. Po naprawie `quick --gpu` na `9616219 + uncommitted changes` 492 CPU i 193 GPU passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu.

- W `Trainer` obie wersje liczą λ‖g‖² dla g = ∂L/∂θ bieżącej partii. `detach=False` daje 2λHg, `detach=True` daje samą wartość bez gradientu. Historia treningu jak dotychczas pomija kary. Bezpośrednie `SharpnessAware()(model)` liczy wartość z zapisanych gradientów bez grafu. Zbiór wag do różniczkowania wspólny z HessianTrace. Bez zmian konstruktorów.
- `test_sharpness_batch_gradient` porównuje wartość i pochodną z `torch.autograd.grad(create_graph=True)` przy wypełnionych buforach gradientów. `test_sharpness_excludes_frozen_master` sprawdza zamrożenie parametru, warstwy i wyłączenie śledzenia. `test_sharpness_trainer` i `test_sharpness_trainer_amp` porównują wartości z pięciu partii i wagi po SGD, także z akumulacją, L2, CheckpointBlock i S = 16 oraz 32768.

- `mutate.py --gpu` na `9616219 + uncommitted changes`, 6/6 detected. `test_sharpness_batch_gradient[cpu-False-False]` wykrył odłączone g przy detach=False i odczyt starych gradientów. Włączenie zamrożonej wagi lub warstwy we wspólnym wyborze parametrów wykryły `test_hessian_trace_skips_frozen_master` i `test_hessian_trace_skips_frozen_weights[layer]`. Dwie mutacje tylko w SharpnessAware wykrył `test_sharpness_excludes_frozen_master[parameter/layer]` (26,4 zamiast 14,4 i 12,8).
- Dodatkowe wolne GPU z zakresu na `9616219 + uncommitted changes`, GTX 1060, i5-4460, 2 passed w 6,76 s (Trainer z AMP i bez). Ostrzeżenia CuPy o CUDA_PATH oraz pytest o braku zapisu w .pytest_cache.

**Trening bez kar.** `scripts/compare.py`, `21c227c` → `9616219 + uncommitted changes`, i5-4460 i GTX 1060. Modele quick z `scripts/benchmark.py`, float32 bez AMP, ziarno 997, 8 procesów na wersję w każdej serii. Mediana w ms za budowę modelu i 3 kroki Trainer z Adamem, dane gotowe na urządzeniu. Wszystkie różnice czasu NOT CLEAR.

| Urządzenie i seria | M1 przed → po | M2 przed → po | M3 przed → po |
|---|---|---|---|
| CPU 1 | 33,29 → 33,36 | 46,92 → 47,03 | 28,34 → 28,67 |
| CPU 2 | 28,81 → 29,62 | 42,10 → 42,91 | 25,91 → 25,86 |
| GTX 1060 1 | 30,14 → 28,66 | 150,1 → 158,4 | 96,28 → 95,14 |
| GTX 1060 2 | 26,16 → 25,73 | 135,7 → 136,9 | 86,05 → 86,55 |

Obie serie dały bitowo identyczne logity, straty, gradienty i końcowe wagi M1–M3 na CPU oraz M1 i M2 na GPU. M3 na GPU nie powtarza się także na bazie (kod 1 obu porównań). W drugiej serii dodatkowy wydruk `compare.difference` pokazał pierwszą różnicę w gradiencie embeddingu z pierwszego kroku (1040 elementów). Między powtórzeniami bazy 3 różnice do 7,45e−9, po zmianach 13 do 1,49e−8, między wersjami 4 do 7,45e−9. Zgodne z wcześniejszymi obserwacjami F8.10-C dla atomowego dodawania. Nie wprowadzano osobnej optymalizacji. Kopię danych wejściowych tworzy tylko ścieżka Jacobian.

### F8.11 — Jacobian, HessianTrace i Contractive (2026-12-31)

Claude Code, Opus 5.6, na polecenie właściciela (PLAN.md przewidywał Codexa, więc przegląd F8.11-C powinien zrobić inny agent). Commity `8cd6177` (testy), `b4ca1de` (naprawa), `b899895` (dopisany test). i5-4460 i GTX 1060, bez poda. Zmienione tylko trzy pliki z zakresu i testy regularyzatorów.

**Zamknięte:** K-014, K-644, K-1028–K-1031. Moduły nie są już zamrożone. Decyzje o zachowaniu kar: D-285.

**Ograniczenie D-284 (K-1027).** Nic nie zostało odłożone. Żadna z kar nie zmienia `requires_grad` ani `frozen` istniejącego tensora. `Contractive` dla nieśledzonego wejścia tworzy nową kopię przed własnym forwardem. Testy ustawiają flagi przed forwardem. **F8.11a nie jest potrzebne.**

| Grupa testów (`test_second_order_regularizers.py`) | Wyrocznia | K |
|---|---|---|
| `Jacobian`: MLP i splot, wyjście (N, C, H, W), `num_samples`, błędy użycia | `functional.jacobian` | K-014, K-1029, K-1030 |
| `HessianTrace`: MLP i splot przy stałym ziarnie, wartość i gradient | `functional.hvp` | K-1028 |
| Estymator, 256 próbek, wobec dokładnego śladu, tolerancja 4σ z σ² = 2Σ_{i≠j}H_ij²/m | `functional.hessian` | K-1028 |
| `HessianTrace`: diagonalny i zerowy Hessian, `frozen`, kary aktywacji, stan | wzór, `functional.hvp` | K-1028, K-1031 |
| `Contractive`: wejście śledzone i surowe, gradient do wcześniejszej warstwy, RNN z `initial_state` | `functional.jacobian`, wzór Rifai i in. | K-014, K-644 |
| Kara na `CheckpointBlock` i wokół niego | przebieg bez `checkpoint` | K-014 |
| `Trainer`, 3 kroki SGD: MLP i splot na CPU, MLP z AMP na GTX 1060 (S = 16 i 32768) | pętla torch w float64 | K-014 |

CPU w float64, `gpu` w float32. Bez naprawy padało 62 z 64 przypadków CPU i wszystkie 32 GPU.

**Czułość, `mutate.py --gpu`, 17/17 `detected`.** Cztery z promptu: kara bez gradientu po wagach (`Jacobian` i `HessianTrace` osobno), ślad bez dzielenia przez liczbę próbek, jakobian względem złego wejścia (`Jacobian` i `Contractive` osobno), `Contractive` z dawnym podpisem.
Pozostałe: 2gᵀHv zamiast vᵀHv, drugi forward bez argumentów, drugi forward zawsze, śledzenie tensora użytkownika, podwójne kary dzieci (`Contractive`) i modelu (`HessianTrace`), zamrożony parametr i zamrożona warstwa w śladzie, brak średniej po partii, brak skali D/k, kwadrat w float16.
Pierwszy przebieg dał 16/17. Zamrożony parametr wykrywa dopiero test z `b899895`.

**Sonda poza repo** (CPU, float64). Gradient `HessianTrace` wobec różnic skończonych: MLP z GELU i LayerNorm 0,4121229 i 0,4121229, splot ze Swish i MaxPool −22,682507 i −22,682507. Kara aktywacji dziecka w `checkpoint` nie psuje `HessianTrace`. Przepisy z docstringów działają z `Trainer`, także zapis i odczyt stanu.

**Znane ograniczenia, opisane w docstringach:**
- `Contractive` na warstwie wewnątrz segmentu `checkpoint` daje `RuntimeError` „Compute the gradient outside checkpoint” (K-1026, D-282). Karę trzeba ustawić na `CheckpointBlock`. To granica silnika niezależna od K-1027.
- BatchNorm w trybie treningu miesza próbki, więc `Jacobian` i `Contractive` dają złą wartość (tuż za BatchNorm zero). Zalecane LayerNorm albo GroupNorm.
- W F8.11 `Jacobian` i `HessianTrace` w `Trainer` wymagały hooka `on_batch_start` (Z-322). Od F8.11b hook jest opcjonalny (D-287).

**Wydajność (§6.1a).** Bez osobnego commita i pomiaru: stary kod nigdy nie działał, więc nie ma punktu odniesienia. Koszt to jeden przebieg z grafem na element wyjścia (`Jacobian`, `Contractive`) i dwa na próbkę (`HessianTrace`, gradient straty wspólny dla próbek).

### Przegląd F8.10-C, sesja 3b (2026-12-31)

Claude Code, `792d76d..25c5717`, krok 12d Codexa (jeden commit). Intel Core i5-4460, GTX 1060, bez poda. **Jedna uwaga średnia (K-1027, istniała przed sesją 3a), bez uwag poważnych.** Propozycja Z-321 (przyjęta, D-283). K-1025 i K-1026 pozostają zamknięte. Biblioteka i dotychczasowe testy bez zmian.

**K-1027.** Krok 12d naprawia przebieg przez `y`. Pochodna `dx` zbudowana przy zamrożonym w nadal należy do powtórzenia, w którym w² jest stałą. Po odmrożeniu `dx.backward()` po cichu nie daje gradientu w. Szczegóły w §6.

**Losowe grafy ze zmianami `requires_grad` w obie strony** (float64, segmenty zagnieżdżone do 3 poziomów, wejście przechwycone, 5 przebiegów na graf: gradient z grafem i bez, `backward`, drugi rząd). Porównanie z LunarLearn bez segmentu i torch bez segmentu. Torch z `use_reentrant=False` zgłasza po takiej zmianie `CheckpointError`, więc nie może być tu wyrocznią.

| Seria | Grafy | Porównane tablice | Niezgodne wobec przebiegu bez segmentu |
|---|---:|---:|---|
| CPU, zamrażanie i odmrażanie | 412 | 9 648 | 59, wszystkie K-1027 |
| GTX 1060, zamrażanie i odmrażanie | 150 | 3 452 | 34, wszystkie K-1027 |
| CPU, samo zamrożenie, nieliniowe hooki, wartości do 1e6 | 345 | 8 812 | 0 |

- Bez ograniczenia wartości jeden z 284 grafów z hookami różnił się o 0,21. To zaokrąglenia przy wartościach rzędu 1e39: ta sama struktura przy danych 6× mniejszych daje najwyżej 1,3e−9. Dwie tablice na GTX 1060 różniły się od torch, ale nie od przebiegu bez segmentu.
- Segment nie woła hooka na gałęzi, która prowadzi tylko do zamrożonego wejścia (0 wywołań zamiast 1). Gradienty są równe. To różnica w liczbie wywołań, nie błąd.
- Regresja 12a–12c: 20 grafów z hookami na CPU i 10 na GTX 1060. Dwie niezgodności na CPU dotyczą jednego grafu wobec torch (maks. 7,4e−7, różni się już sam forward). H·v przez zagnieżdżone segmenty wobec różnic skończonych: maks. błąd względny 4,7e−7. `inv` w segmencie daje `NotImplementedError` z nazwą.

**Zakres, testy i opisy.** Zmiany mieszczą się w plikach z planu. Oczekiwane wartości pochodzą z przebiegu bez segmentu albo ze wzoru. Diff testów to same dodane przypadki. Opis commita i zapis w §7 są poprawne, ograniczenie hooka po odmrożeniu jest w docstringu.

**Dopisany test** `test_toggle_inputs_between_differentiable_passes` (2 przypadki na urządzenie, wartości ze wzoru, obie strony zmiany). `mutate.py` wykrył 12 z 14 uszkodzeń, po dopisaniu testu także dwa pozostałe:

| Uszkodzenie, wcześniej niewykryte | Nowy przypadek |
|---|---|
| Przebieg z `create_graph=True` po odmrożeniu używa starego powtórzenia | `[False]` i `[True]` |
| Zagnieżdżony segment nie sprawdza zbioru wejść | `[True]` (nieaktualne tylko powtórzenie wewnętrzne) |

**Zwykły krok.** `compare.py`, `25c5717 (clean)`, quick M1–M3 z benchmarku `1bfc102`, 8 procesów na wersję, dwie serie, zmiana mediany w procentach. Gwiazdka oznacza `clear`. **Nie ma potwierdzonego przekroczenia 3%, także łącznie wobec `1bfc102`.**

| Baza, urządzenie, kernele | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|
| `792d76d`, CPU | +19,7 / −8,8 | +0,3 / +0,1 | +0,3 / −0,8 | −0,3 / −0,0 |
| `792d76d`, GTX 1060, włączone | −1,1 / −0,8 | +0,5 / −0,2 | −2,7 / −1,8 | +3,6 / +2,8 |
| `1bfc102`, CPU | +1,3 / −3,3 | −4,0\* / −2,3\* | −6,3\* / −5,9\* | −12,9\* / −12,8\* |
| `1bfc102`, GTX 1060, wyłączone | −6,4\* / −0,8 | −4,3 / −0,0 | −0,8 / −2,2 | −3,2 / −0,8 |

- M1 na CPU ma dwa typowe czasy procesu (jak w przeglądzie sesji 3a). Najszybsze procesy wobec `792d76d` różnią się o −0,4% i +0,5%.
- Zgodność bitowa z trzech kroków treningu, 246 tablic. CPU: identyczne z `1bfc102` i `792d76d`. GTX 1060: M1 i M2 identyczne. W M3 bez kerneli i wobec `792d76d` różni się tylko gradient embeddingu i jego następstwa (do 3e−8), tak samo jak między dwoma procesami jednej wersji. Z kernelami wobec `1bfc102` dochodzi znana różnica po fuzjach F8.7.

**Kroki odłożone (D-275).** Brak. `F8.10-kandydat-krok-4` (`e1f14b7`) istnieje, to wdrożona już kopia z sesji 1. Kryterium ukończenia całego zadania ocenia się po sesji 4.

### F8.10 E, sesja 3b, krok 12d (2026-12-31)

**Brak kroków odłożonych (D-275).** Codex, `rework`, `792d76d + uncommitted changes`, Intel Core i5-4460 i GTX 1060, bez poda. Plan w realizacji.

- K-1025. Powtórzenie pamięta zbiór wejść wymagających gradientu. Po odmrożeniu wejścia spoza tego zbioru segment powtarza obliczenia. Dla y = x²w² przy x = 2 i w = 3 oba API dają ∂y/∂w = 24. Porównanie z przebiegiem bez segmentu obejmuje też karę aktywacji i zagnieżdżenie. Po zamrożeniu hook na wspólnym węźle nadal dostaje sumę 18.
- K-1026. Wspólna kontrola w `_retain_graph` odrzuca `create_graph=True` wewnątrz segmentu już przy wywołaniu gradientu. Przy `False` dla x³ + stop_grad(3x²) wynik wynosi 20, gradient 12 przy x = 2.
- Przed poprawką 9 porażek na urządzenie. Po poprawce `quick` dla replay, checkpoint i zwalniania grafu 181 CPU i 77 GPU passed. `mutate.py --gpu` wykrył 3/3 uszkodzenia na CPU. Pominięcie kontroli wejść wykrył `test_unfreeze_with_live_derivative`, wymóg równości zbiorów `test_freeze_keeps_one_hook_sum` (dwa wywołania z 2 i 16), brak błędu `test_gradient_inside_segment`.

**Pomiary D-275.** `compare.py`, quick z benchmarku w `1bfc102`, dwie serie po 8 procesów na wersję. Zmiana mediany w procentach, gwiazdka oznacza `clear`.

| Baza, urządzenie | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|
| `792d76d`, CPU | +2,2 / -6,1 | +0,2 / -0,9 | +1,0 / -0,4 | +0,2 / +0,3 |
| `792d76d`, GTX 1060 | -1,5 / +1,1 | +1,1 / +2,4 | -2,6 / +0,0 | +0,2 / +0,5 |
| `1bfc102`, CPU | +5,9 / -9,1\* | -2,8\* / -4,2\* | -6,0\* / -7,5\* | -13,7\* / -15,1\* |
| `1bfc102`, GTX 1060 bez kerneli | -6,1\* / -5,0\* | -0,1 / -3,0\* | +1,1 / -2,0 | -3,9\* / +0,2 |
| `1bfc102`, GTX 1060 z kernelami | -1,2 / -0,4 | -3,0 / -3,5 | -19,2\* / -16,1\* | -0,3 / -6,5\* |

Nie ma potwierdzonego przekroczenia 3%. Logity, straty, gradienty i wagi identyczne bitowo z `792d76d`. Wobec `1bfc102` zgodność bitowa na CPU i GTX 1060 bez kerneli. Z kernelami w obu seriach tylko M3 ma znaną różnicę po fuzjach F8.7 (508/2080 logitów, maks. 9,54e−7, tak samo jak w sesji 3a).

### Przegląd F8.10-C, sesja 3a (2026-12-31)

Claude Code, `ff905c8..ae323af`, kroki 12a–12c Codexa (`a6e15b2`, `22ffb8a`, `ae323af`). Intel Core i5-4460, GTX 1060, bez poda. **Jedna uwaga poważna (K-1025, regresja z kroku 12b), jedna drobna (K-1026).** Propozycja Z-320 (przyjęta, D-282). K-1021–K-1024 pozostają zamknięte. Biblioteka i dotychczasowe testy bez zmian.

**Losowe grafy z nieliniowymi hookami w `checkpoint`** (float64, zagnieżdżenie do 3 poziomów, wejścia przechwycone, hooki g²/(g²+1), 1,5g i tanh, dwie żywe pochodne, przebieg z grafem i bez, końcowy `backward`, czyli trzeci rząd). Porównanie z torch `use_reentrant=False`, torch bez segmentu i LunarLearn bez segmentu, łącznie z liczbą wywołań hooków.

| Seria | Grafy z segmentem | Niezgodne | Maks. błąd względny |
|---|---:|---:|---|
| CPU, z hookami | 39 | 0 | 1,2e−13 |
| GTX 1060, z hookami | 17 | 0 | 3,5e−13 |
| CPU, bez hooków, także sigmoid, softmax i elu | 72 | 0 | 1,8e−14 |

- H·v przez zagnieżdżone segmenty wobec różnic skończonych (krok 1e−5, 16 ziaren): maks. błąd względny 8,7e−7.
- **Ograniczenie, nie błąd.** Nieliniowy hook na wyniku `sigmoid` daje inną drugą pochodną niż w torch, także bez segmentu. Reguła `g*y*sigmoid(-a)` z planu prowadzi część drogi bezpośrednio do wejścia, a torch całą przez wynik. Bez hooka wyniki są równe. Z hookami g·g wartości rosną lawinowo i wzmacniają zaokrąglenia, dlatego seria używa hooków ograniczonych.
- `inv` w zagnieżdżonym segmencie z `create_graph=True` daje `NotImplementedError` z nazwą operacji.

**Zakres, testy i opisy.** Zmiany mieszczą się w plikach z planu, odstępstwa są w §7. Bez nowego publicznego API. Testy porównują z torch albo przebiegiem bez segmentu, istniejących nie zmieniono. Opisy commitów są poprawne. Krok 12b wymagał, by zmiana zamrożenia między przebiegami działała jak dotąd. Test sprawdza tylko zamrożenie, a odmrożenie zawodzi (K-1025).

**Dopisane testy** w `tests/core/tensor/test_second_order_replay.py` (5 przypadków na urządzenie). `mutate.py --gpu` wykrył 15 z 21 uszkodzeń, po dopisaniu testów pozostałe 6, razem 21/21.

| Uszkodzenie, wcześniej niewykryte | Nowy test |
|---|---|
| Druga pochodna nie utrzymuje współdzielonego powtórzenia | `test_later_derivative_owns_the_replay[reused]` |
| Pochodna wyższego rzędu nie przejmuje powtórzenia | `…[higher]` |
| `grad_tensor` nie utrzymuje powtórzenia | `…[stored]` |
| Referencje nieprzekazywane przez wejście pośrednie segmentu | `…[reused]` |
| Powtórzenie zapisane na ziarnie użytkownika zamiast na własnym węźle | `test_seed_does_not_own_the_replay` |
| Zwolnione wyjście trzyma wejście segmentu | `test_released_output_frees_the_segment_input` |

**Zwykły krok.** `compare.py`, wersja `ae323af (clean)`, quick M1–M3 z benchmarku `1bfc102`, 8 procesów na wersję, dwie serie, zmiana mediany w procentach. Gwiazdka oznacza `clear`. **Żaden model nie przekracza 3% w sposób potwierdzony, także łącznie wobec `1bfc102`.**

| Baza, urządzenie, kernele | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|
| `1bfc102`, CPU | −3,0 / −14,8 | −3,7\* / −2,9\* | −7,4\* / −6,6\* | −14,0\* / −12,3\* |
| `1bfc102`, GTX 1060, wyłączone | +0,1 / +0,2 | −1,0 / −3,7\* | +1,0 / −3,3 | −8,1\* / −4,0 |
| `1bfc102`, GTX 1060, włączone | −2,8 / −1,3 | −1,7 / +1,6 | −14,9\* / −20,2\* | −1,1 / −2,1 |
| `ff905c8`, CPU | +21,3 / +6,0 | +0,2 / +0,2 | +0,2 / +0,4 | +0,3 / −0,2 |
| `ff905c8`, GTX 1060, włączone | +2,0 / +0,2 | +0,7 / +1,7 | +4,1 / +0,4 | +0,4 / −0,2 |

- M1 na CPU ma w obu wersjach dwa typowe czasy procesu, ok. 6,2 i 7,3 ms, więc mediana skacze. Serie samego M1 po 20 procesów: wobec `ff905c8` +15,1% i −0,7% (najszybszy proces +1,9% i −0,4%), wobec `1bfc102` −7,8%. Wszystkie `NOT CLEAR`.
- Zgodność bitowa z trzech kroków treningu. CPU: wszystkie 246 tablic identyczne z `1bfc102` i `ff905c8`. GTX 1060: M1 i M2 identyczne. M3 bez kerneli różni się od `1bfc102` tylko gradientem embeddingu i jego następstwami. Ten gradient nie powtarza się też między dwoma procesami tej samej wersji, w `1bfc102` również (atomowe dodawanie). Z kernelami dochodzi znana różnica po fuzjach F8.7.
- Kosztu kary z `checkpoint` nie mierzyłem ponownie.

**Kroki odłożone (D-275).** Brak, tabela w §7 planu jest pusta i nic od nich nie zależy. `F8.10-kandydat-krok-4` (`e1f14b7`) to kopia z sesji 1, już wdrożona w `ae32889`. Nie ma czego przywracać ani odrzucać. Kryterium ukończenia całego zadania ocenia się po sesji 4 (kroki 13–14).

### F8.10 E, sesja 3a, kroki 12a–12c (2026-12-31)

**Brak kroków odłożonych (D-275).** Codex, gałąź `rework`, od `ff905c8`, Intel Core i5-4460 i GTX 1060, bez poda. Plan w realizacji. F8.11 i F8.12 mogą się zacząć. Sesja 4 F8.10 dopiero po sesji 6 F8.7.

**Poprawki po przeglądzie sesji 3 (D-281).**

- 12a (`a6e15b2`, K-1023, K-1024). Każde wyjście i kara mają własne zależności. `autograd.grad` wykrywa nieużywane wejście przed hookami. Oba tryby pomijają hooki poza wybranymi drogami, także w zagnieżdżonym segmencie. Przed poprawką 6 porażek na urządzenie.
- 12b (`22ffb8a`, K-1021). Żywe pochodne współdzielą powtórzenie dzięki słabej referencji w segmencie. Kolejne przebiegi odwiedzają jego węzły w zewnętrznym porządku topologicznym. Hook g → g² otrzymuje raz 192 lub 208, a drugie pochodne wynoszą 73760 i 86568. Zgodność z torch (`use_reentrant=False`) i bez segmentu do trzeciego rzędu, także z dropoutem, karą aktywacji i zagnieżdżeniem. Przed poprawką 7 porażek na urządzenie. Testy przy wyłączonym GC sprawdzają odpięcie po ostatnim przebiegu, usunięcie gradientu i niezależną gałąź.
- 12c (K-1022). `amp.unscale` zapamiętuje skończoność na urządzeniu, a skaler sprawdza flagę razem z gradientami wag. Przepełnienie blokuje wszystkie pozostałe kroki, również po wcześniejszym `unscale_grads`. W reprodukcji z zamrożonym W i skończonym gradientem b krok pominięty, S 65536 → 32768, kolejny poprawny krok zmienia b o −0,05.

**Przyrosty względem poprzedniego commita.** `compare.py HEAD`, dwie serie po 8 procesów na wersję, przypadki quick z benchmarku w `1bfc102`, zmiana mediany w procentach. Każdy pomiar porównuje podany commit z jego wersją `+ uncommitted changes` danego kroku. Gwiazdka oznacza `clear`. Wszystkie logity, straty, gradienty i wagi identyczne bitowo.

| Krok, baza | Urządzenie | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|
| 12a, `ff905c8` | CPU | +0,1 / +8,2 | 0 / +0,2 | 0 / −0,8 | −0,4 / +0,3 |
| | GTX 1060 | −1,9 / −1,0 | +0,6 / −1,6 | +0,9 / −3,7 | +1,1 / −1,6 |
| 12b, `a6e15b2` | CPU | +0,6 / +3,5 | −0,3 / +1,4 | −0,6 / −0,2 | +0,7\* / +1,1 |
| | GTX 1060 | −2,8 / −9,1\* | +0,5 / −0,6 | +0,5 / +1,0 | −1,8 / −0,3 |
| 12c, `22ffb8a` | CPU | +2,6 / −0,4 | −1,2 / +0,9\* | 0 / +1,3\* | −1,2 / +1,3 |
| | GTX 1060 | −0,5 / −6,1 | −0,4 / +0,9 | −0,7 / −4,5 | +0,3 / +0,2 |

**Koszt łączny wobec `1bfc102`**, pierwszy commit F8.10 `0eac368`, wersja końcowa sesji 3a `22ffb8a + uncommitted changes` (12c). Mediany w ms, po 8 procesów na wersję. Gwiazdka oznacza `clear`.

| Urządzenie, kernele | Seria | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|
| CPU | 1 | 6,287 → 6,880 (+9,4%)\* | 8,017 → 7,713 (−3,8%)\* | 4,668 → 4,348 (−6,9%)\* | 3,803 → 3,257 (−14,3%)\* |
| CPU | 2 | 6,441 → 6,468 (+0,4%) | 8,123 → 7,743 (−4,7%)\* | 4,696 → 4,355 (−7,3%)\* | 3,814 → 3,261 (−14,5%)\* |
| GTX 1060, wyłączone | 1 | 6,361 → 6,424 (+1,0%) | 43,12 → 42,23 (−2,1%) | 29,41 → 28,53 (−3,0%)\* | 16,79 → 16,18 (−3,7%)\* |
| GTX 1060, wyłączone | 2 | 6,314 → 6,382 (+1,1%) | 42,65 → 42,30 (−0,8%) | 29,20 → 28,15 (−3,6%)\* | 16,44 → 16,00 (−2,7%)\* |
| GTX 1060, włączone | 1 | 4,803 → 4,716 (−1,8%) | 32,28 → 31,20 (−3,3%) | 23,02 → 19,31 (−16,1%)\* | 16,61 → 16,28 (−2,0%) |
| GTX 1060, włączone | 2 | 4,782 → 4,721 (−1,3%) | 31,22 → 31,81 (+1,9%) | 23,45 → 18,85 (−19,6%)\* | 17,23 → 16,10 (−6,6%)\* |

- Dwie dodatkowe serie samego M1 na CPU po 20 procesów na wersję dały 6,344 → 6,510 (+2,6%) i 6,800 → 6,443 (−5,2%), obie `NOT CLEAR`. Brak potwierdzonego przekroczenia 3%.
- CPU i GTX 1060 bez kerneli zgodne bitowo we wszystkich przypadkach. Z kernelami tylko M3 różni się od `1bfc102` (508/2080 logitów, maksymalnie 9,54e−7 w obu seriach), dokładnie jak w przeglądzie sesji 3 po fuzjach F8.7. W obrębie sesji 3a również M3 z kernelami pozostał zgodny bitowo.
- **Koszt kary z `checkpoint`.** Krok 12 podawał 95,98 ms na CPU i 29,26 ms na GTX 1060. Nie znalazłem oryginalnego skryptu pomiaru. Obie wersje zmierzyłem tą samą sondą według opisu kroku 12. Conv2D(3, 3, strides=2, leaky_relu) → LayerNorm → Dense(1), segment obejmuje całą sieć, wejście (32, 3, 48, 48), float32, ziarno 42, jeden wątek BLAS. Mediana 15 powtórzeń po 4 rozgrzewkach, od forwardu do końca backwardu dla mean(y²) z karą mean(‖∂sum(y)/∂x‖²) lub bez niej. `ff905c8 (clean)` → `22ffb8a + uncommitted changes`. Z karą CPU 37,77 → 29,74 ms, GPU 21,26 → 17,83 ms. Bez kary CPU 14,33 → 14,04 ms, GPU 8,82 → 8,53 ms. Pomiar opisowy w jednym procesie na wersję.

**Czułość**, `mutate.py --gpu`, `22ffb8a + uncommitted changes`. Siedem wymaganych uszkodzeń i jeden dodatkowy wariant, wszystkie `detected` na CPU.

| Uszkodzenie | Test |
|---|---|
| Wspólne zależności zamiast osobnych | `test_select_output_and_penalty_paths` |
| Dodatkowy wariant z pobraniem wspólnych zależności przed ustawieniem rodziców (pusta lista) | `test_checkpoint_preserves_differentiable_penalty_seed` |
| Brak filtra w tablicowym powtórzeniu | `test_skip_unrequested_branch_hook` |
| Osobne powtórzenie przy drugim przebiegu tablicowym lub brak współdzielenia między pochodnymi | `test_shared_replay_before_nonlinear_hook` |
| Mocna referencja w segmencie | `test_shared_replay_lifetime` |
| Pominięcie flagi w `unscale` | `test_penalty_blocks_only_pending_models` |
| Brak czyszczenia flagi w `update_scale` | `test_penalty_overflow_survives_accumulation` |

**Pełne kontrole** przed każdym commitem, `check.py full` na i5-4460 i GTX 1060. Bez porażek, pominięć ani xfail. Ruff 9 bez wzrostu. Dodatkowo po 12c `slow and gpu` z rdzenia, AMP, warstw i Trainer, 7 passed w 28,82 s. W 12c przed poprawką nowe testy dały 6 porażek CPU i 8 GPU. Test liczby odczytów potwierdził jeden transfer dla trzech `unscale` i kontroli gradientu b.

| Krok | Wersja | CPU | Wolne CPU | GPU bez `slow` |
|---|---|---:|---:|---:|
| 12a | `ff905c8 + uncommitted changes` | 22 471 | 158 | 13 863 |
| 12b | `a6e15b2 + uncommitted changes` | 22 480 | 158 | 13 872 |
| 12c | `22ffb8a + uncommitted changes` | 22 487 | 158 | 13 881 |

### Przegląd F8.10-C, sesja 3 (2026-12-31)

Codex, `9ea8868..16480d7`, kroki 8a, 9–12 Claude Code (`d3824a2`, `314815b`, `d907069`, `ed9f7dc`, `16480d7`). Intel Core i5-4460, GTX 1060, bez poda. **Brak kroków odłożonych i łącznej regresji ponad 3%.** Gałąź `F8.10-kandydat-krok-4` to kopia z sesji 1. Tabela D-275 jest pusta, brak gałęzi odłożonych i zależności od nich. Plan w realizacji, kroki 13–14 po sesji 6 F8.7.

**Uwagi do poprawy.** K-1021 i K-1022 wpływają na wynik treningu. K-1023 i K-1024 dotyczą kontraktu `autograd.grad` wewnątrz `checkpoint`. Reprodukcje w §6, propozycje Z-318 i Z-319 w §8 (przyjęte, D-281). Bez zmian biblioteki i dotychczasowych testów. K-1017 i K-1018 pozostają zamknięte. K-014 obejmuje jeszcze F8.11.

**Poprawność na `16480d7 (clean)`.** Na każdym urządzeniu 32 losowe grafy float64 (ziarna 4512–4543), macierze 3×3, siedem losowych operacji z połączeniami między gałęziami, w tym mnożenie macierzowe, sigmoid, tanh, softmax i funkcje trygonometryczne. Segment `checkpoint` z ELU, następnie focal z γ ∈ {0,5, 1,5, 2} i średnia kwadratów. Maksymalny błąd bezwzględny H·v wobec niezależnego grafu torch bez segmentu 1,11e−16, wobec centralnej różnicy zwykłych gradientów 9,21e−11 (krok 1e−5). Dla trzeciego rzędu na pierwszym grafie odpowiednio 1,74e−18 i 5,32e−12. `inv` w segmencie i poza nim daje `NotImplementedError` z nazwą i wskazaniem `create_graph=False`.

**Zakres i testy.** Zmiany pomocników w `ops.py` i `tensor.py` z kroku 10 i pozostałe odstępstwa opisane w §7 planu, publiczne API w D-280. Opisy commitów wyjaśniają wzory. Deklaracje o przepełnieniu i wyborze ścieżek wymagają ograniczeń z §6. Testy porównują z torch, wzorem w ogonie focal i przebiegiem bez segmentu. Tolerancję float16 uzasadniają zaokrąglenia i kontrola w float32. Nie zmieniono istniejących asercji. Brak oczywistego lokalnego przyspieszenia zwykłego kroku. Poziomy modułów bez zmian.

**Zwykły krok wobec `1bfc102`.** `scripts/compare.py`, wersja końcowa `16480d7 (clean)`, przypadki quick z benchmarku z bazy, po 8 procesów na wersję. Mediany w ms, gwiazdka oznacza `clear`.

| Urządzenie, kernele | Seria | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|
| CPU | 1 | 6,675 → 6,789 (+1,7%) | 8,087 → 7,747 (−4,2%)\* | 4,655 → 4,386 (−5,8%)\* | 3,837 → 3,279 (−14,6%)\* |
| CPU | 2 | 6,499 → 6,479 (−0,3%) | 8,041 → 7,746 (−3,7%)\* | 4,711 → 4,309 (−8,5%)\* | 3,822 → 3,288 (−14,0%)\* |
| GTX 1060, wyłączone | 1 | 6,432 → 6,280 (−2,4%) | 42,68 → 41,88 (−1,9%) | 28,99 → 29,09 (+0,3%) | 16,64 → 16,11 (−3,2%) |
| GTX 1060, wyłączone | 2 | 6,394 → 6,269 (−2,0%) | 42,42 → 41,91 (−1,2%) | 28,30 → 28,69 (+1,4%) | 16,54 → 15,81 (−4,5%)\* |
| GTX 1060, włączone | 1 | 4,800 → 4,865 (+1,4%) | 31,54 → 31,04 (−1,6%)\* | 23,65 → 18,83 (−20,4%)\* | 16,44 → 15,91 (−3,2%)\* |
| GTX 1060, włączone | 2 | 4,725 → 4,846 (+2,6%) | 31,82 → 31,16 (−2,1%) | 23,01 → 19,60 (−14,8%)\* | 16,85 → 15,98 (−5,1%)\* |

Logity, strata, gradienty i wagi identyczne bitowo na CPU i GPU bez kerneli. Z kernelami tylko M3 różni się od `1bfc102` (508/2080 logitów, maks. 9,54e−7, obie serie). To znana różnica po fuzjach F8.7. Dodatkowe porównanie GPU z kernelami `9ea8868` → `16480d7` dało zgodność bitową wszystkich przypadków, M1 +1,4%, M2 +1,1%, M3 +0,4%, mnożenia −0,4%, wszystkie `NOT CLEAR`.

**Czułość.** `mutate.py --gpu` na `16480d7 (clean)` wykrył 10/11. Po dodaniu `tests/core/tensor/test_second_order_replay.py` (`16480d7 + uncommitted changes`) powtórzono przeoczone uszkodzenie i dodano jeszcze jedno. Łącznie 12 różnych uszkodzeń `detected`.

| Uszkodzenie | Test, który je wykrył |
|---|---|
| Rzutowanie AMP w regułach, brak dzielenia przez S | `test_rules_do_not_cast_under_autocast`, `test_unscale_divides_in_master_precision` |
| Przedwczesne zwolnienie grafu, brak filtra wejść | `test_penalty`, `test_unsupported_operation` |
| Wyłączone hooki aktywacji lub nieodtworzone ustawienia AMP w powtórzeniu | `test_replay_runs_hooks_once`, `test_checkpoint_replays_autocast` |
| Odłączony argument hooka, pominięte maskowanie w Embedding | `test_hook_result_is_differentiated`, `test_embedding_padding` |
| Zła redukcja w ELU, współczynnik 1/6 zamiast 1/12 w focal | `test_elu_array_alpha_broadcasts_input`, `test_focal_series_meets_the_quotient` |
| Brak zwolnienia po wyjątku w powtórzeniu z grafem, gdy funkcja zachowała wynik pośredni | nowy `test_failed_differentiable_replay_releases_intermediates` |
| Odłączenie gradientu przychodzącego do kary aktywacji | nowy `test_checkpoint_preserves_differentiable_penalty_seed` |

### F8.10 E, sesja 3, kroki 8a, 9–12 (2026-12-31)

**Nic nie odłożono (D-275).** Claude Code na polecenie właściciela, więc przegląd F8.10-C tej sesji powinien zrobić inny agent. Intel Core i5-4460 i GTX 1060, bez poda. Plan w realizacji, zostaje sesja 4 (kroki 13–14) po sesji 6 F8.7. **F8.11 i F8.12 mogą się zacząć.**

**Koszt łączny wobec `1bfc102`.** `compare.py`, 8 procesów na wersję, `ed9f7dc + uncommitted changes` (docstringi i test), mediany w ms, gwiazdka oznacza `clear`. Żaden wzrost nie jest `clear`, a M2 i M3 na CPU są szybsze w obu seriach.

| Urządzenie, kernele | Seria | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|
| CPU | 1 | 7,755 → 7,961 (+2,7%) | 9,169 → 8,769 (−4,4%)\* | 5,453 → 5,022 (−7,9%)\* | 4,459 → 3,888 (−12,8%)\* |
| CPU | 2 | 7,474 → 7,601 (+1,7%) | 9,124 → 8,771 (−3,9%)\* | 5,398 → 5,029 (−6,8%)\* | 4,315 → 3,703 (−14,2%)\* |
| GTX 1060, wyłączone | 1 | 8,109 → 7,285 (−10,2%) | 52,34 → 49,86 (−4,7%)\* | 34,18 → 32,41 (−5,2%) | 20,58 → 18,51 (−10,0%)\* |
| GTX 1060, wyłączone | 2 | 7,718 → 7,341 (−4,9%) | 52,03 → 50,55 (−2,9%) | 34,00 → 33,82 (−0,5%) | 19,51 → 19,04 (−2,4%)\* |
| GTX 1060, włączone | 1 | 5,738 → 5,723 (−0,3%) | 37,84 → 37,14 (−1,9%) | 27,61 → 22,54 (−18,4%)\* | 19,22 → 18,85 (−1,9%) |
| GTX 1060, włączone | 2 | 5,794 → 5,656 (−2,4%) | 38,62 → 38,11 (−1,3%) | 27,54 → 22,05 (−19,9%)\* | 19,68 → 18,65 (−5,2%)\* |

- **Bitowo zgodne** z `1bfc102` są wszystkie przypadki na CPU i na GPU z wyłączonymi kernelami: logity, strata, gradienty i wagi po kroku. Z włączonymi kernelami różni się tylko M3 (najwyżej 9,54e-07). To skutek fuzji z sesji 4 F8.7, które powstały po `1bfc102` i dają też większość zysku M3.
- **Dla „Końcowe porównanie F8.7”:** pierwszy commit F8.10 to `0eac368`, ostatni ze zmianą obliczeń `ed9f7dc`. Commit kroku 12 zmienia docstringi, jeden test i dokumenty. Samemu F8.10 najbliższe są wiersze „CPU” i „wyłączone”. Między `1bfc102` a `ed9f7dc` leżą też commity F8.7.
- **Plik przypadków.** `scripts/benchmark.py` od sesji 4 F8.7 importuje `_swiglu` i nie działa na `1bfc102`. Definicje M1–M3 (te same) wzięto z `git show 1bfc102:scripts/benchmark.py` zapisanego poza repo. Krok 14 potrzebuje tego samego.

**Koszt kary** `mean(||g||²)` na sieci z kroku 8 (Conv2D ze stride 2 → leaky ReLU → LayerNorm → Dense), wejście (32, 3, 48, 48), float32, 15 powtórzeń w jednym procesie, mediana. Szczyt pamięci liczy tylko tablice przydzielone w kroku.

| Urządzenie | `checkpoint` | Zwykły krok | Krok z karą | Czas | Pamięć |
|---|---|---|---|---|---|
| CPU | nie | 22,96 ms, 17,4 MB | 67,30 ms, 46,8 MB | 2,9× | 2,7× |
| CPU | tak | 34,27 ms, 19,6 MB | 95,98 ms, 57,3 MB | 2,8× | 2,9× |
| GTX 1060 | nie | 6,50 ms, 16,3 MB | 20,02 ms, 45,6 MB | 3,1× | 2,8× |
| GTX 1060 | tak | 10,96 ms, 18,4 MB | 29,26 ms, 56,2 MB | 2,7× | 3,1× |

`checkpoint` nie zmniejsza pamięci kary. Gradient z grafem czyta wartości z powtórzonego segmentu, więc muszą one przetrwać do końcowego backwardu. Docstring `checkpoint` to opisuje.

**Co doszło**
- **Krok 8a** (`d3824a2`). K-1017 i K-1018 naprawione. Na starym kodzie padały 23 z nowych testów.
- **Krok 9** (`314815b`). `amp.unscale(grad)` dzieli gradient przez skalę S wewnątrz straty. Bez niego kara, kwadratowa w gradiencie, rosłaby jak S². Gradienty wag są te same dla S = 1, 1024 i 65536.
- **Krok 10** (`d907069`). Gradienty segmentów `checkpoint` można różniczkować, także zagnieżdżonych, z dropoutem, hookami, karami aktywacji i `autocast`. Sonda na EncoderBlock i Conv → BatchNorm → MaxPool → Conv, iloczyn Hessianu z wektorem wobec modelu bez `checkpoint`, float64, CPU i GTX 1060: błąd względny poniżej 1e-15.
- **Krok 11** (`ed9f7dc`). Hook gradientu dostaje `Tensor` z grafem, a wynik hooka wchodzi do grafu. Zmiana kodu tylko w `Embedding.mask_padding`. Testy obejmują też zamrożone warstwy i akumulację.
- **Krok 12.** Docstringi `autograd.grad`, `backward` i `register_grad_hook` z wzorem, przykładem WGAN-GP i opisem pamięci. Konwencja reguł w §5.

**Pełne kontrole** `check.py full` przed każdym commitem, 0 failed/skipped/xfailed, Ruff 9 bez wzrostu.

| Krok | Wersja | CPU | Wolne CPU | GPU bez `slow` |
|---|---|---:|---:|---:|
| 8a | `9ea8868 + uncommitted changes` | 22 427 | 158 | 13 813 |
| 9 | `d3824a2 + uncommitted changes` | 22 432 | 158 | 13 823 |
| 10 | `314815b + uncommitted changes` | 22 448 | 158 | 13 840 |
| 11 | `d907069 + uncommitted changes` | 22 459 | 158 | 13 851 |
| 12 | `ed9f7dc + uncommitted changes` | 22 461 | 158 | 13 853 |

Po kontroli kroku 8a doszedł jeszcze test `test_focal_derivatives_of_huge_logits`. Jego plik osobno: 37 CPU i 37 GPU passed. Wolne GPU z zakresu (rdzeń, AMP, warstwy, `Trainer`), GTX 1060, `ed9f7dc + uncommitted changes`: 7 passed w 34 s.

**Czułość.** `mutate.py --gpu`, 23 uszkodzenia kroków 8a–11, wszystkie `detected`. Przy jednym (`release_graph` nigdy nie zwalnia powtórzenia) pierwsze wykrycie było przypadkowe, bo padł niezwiązany test środowiska (K-1020). Brakowało testu, także przed F8.10: wynik pośredni zapamiętany przez `fn` trzymałby cały powtórzony graf. Dodano `test_kept_side_result_does_not_hold_the_replay`, który to wykrywa.

| Uszkodzenia | Plik testów |
|---|---|
| `autocast` włączony w regułach, `unscale` bez 1/S i dwa inne w `amp.py` | `tests/amp/test_second_order_amp.py` |
| `release_graph` zawsze i nigdy, hooki wyłączone w powtórzeniu, przebieg wewnętrzny bez `create_graph`, wszystkie drogi segmentu, zła granica, brak filtra w `_gradient_root` | `tests/core/tensor/test_second_order_checkpoint.py` |
| `autocast` nieodtworzony w powtórzeniu | `tests/core/tensor/test_utils.py` |
| Hook na kopii bez grafu, odłączony wynik hooka, brak kontroli typu, `padding_idx` bez maski, zamrożona waga z grafem | `tests/core/test_second_order_hooks.py` |
| `elu` i `focal`: kształt (2), dzielenie dla małego bce, współczynnik szeregu, szereg dla dużego bce, potęga w zerze | `tests/core/test_second_order_edges.py` |

**Koszt kroków wobec poprzedniego commita**, ten sam protokół. Wszystkie wyniki bitowo zgodne. Żaden model nie przekroczył 3% z `clear` w obu seriach.

| Krok | Urządzenie | Seria | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|---|
| 8a | CPU | 1 | 7,254 → 7,011 (−3,4%) | 8,161 → 8,306 (+1,8%) | 4,605 → 4,668 (+1,4%) | 3,469 → 3,569 (+2,9%) |
| 8a | GTX 1060 | 1 | 5,22 → 5,151 (−1,3%) | 35,47 → 36,27 (+2,3%) | 21,19 → 21,23 (+0,2%) | 18,1 → 18,09 (−0,1%) |
| 8a | CPU | 2 | 8,453 → 7,833 (−7,3%) | 8,899 → 8,905 (+0,1%) | 5,007 → 4,848 (−3,2%) | 3,974 → 4,112 (+3,5%) |
| 8a | GTX 1060 | 2 | 5,492 → 5,547 (+1,0%) | 36,51 → 36,59 (+0,2%) | 21,99 → 21,62 (−1,6%) | 18,59 → 19,25 (+3,5%) |
| 9 | CPU | 1 | 6,982 → 6,969 (−0,2%) | 8,294 → 8,348 (+0,6%) | 4,735 → 4,712 (−0,5%) | 3,501 → 3,572 (+2,0%)\* |
| 9 | GTX 1060 | 1 | 5,45 → 5,309 (−2,6%) | 34,93 → 35,46 (+1,5%) | 21,37 → 21,35 (−0,1%) | 17,54 → 17,55 (+0,1%) |
| 9 | CPU | 2 | 7,381 → 7,033 (−4,7%) | 8,434 → 8,314 (−1,4%) | 4,749 → 4,741 (−0,2%) | 3,663 → 3,719 (+1,5%) |
| 9 | GTX 1060 | 2 | 5,152 → 5,422 (+5,2%)\* | 35,15 → 35,04 (−0,3%) | 21,43 → 20,82 (−2,8%) | 17,66 → 17,55 (−0,7%) |
| 10 | CPU | 1 | 6,933 → 7,072 (+2,0%) | 8,506 → 8,333 (−2,0%) | 4,754 → 4,73 (−0,5%) | 3,542 → 3,473 (−1,9%) |
| 10 | GTX 1060 | 1 | 5,312 → 5,412 (+1,9%) | 34,79 → 34,92 (+0,4%) | 20,7 → 21,54 (+4,0%) | 17,83 → 17,59 (−1,4%) |
| 10 | CPU | 2 | 7,14 → 6,962 (−2,5%) | 8,455 → 8,339 (−1,4%)\* | 4,752 → 4,743 (−0,2%) | 3,63 → 3,565 (−1,8%) |
| 10 | GTX 1060 | 2 | 5,328 → 5,278 (−0,9%) | 34,71 → 35,94 (+3,6%)\* | 21,03 → 20,86 (−0,8%) | 17,97 → 17,16 (−4,5%) |
| 11 | CPU | 1 | 7,17 → 6,68 (−6,8%)\* | 8,389 → 8,266 (−1,5%) | 4,728 → 4,693 (−0,7%) | 3,618 → 3,491 (−3,5%)\* |
| 11 | GTX 1060 | 1 | 5,263 → 5,16 (−2,0%) | 36,03 → 35,48 (−1,5%) | 22,18 → 21,89 (−1,3%) | 17,44 → 17,81 (+2,1%) |
| 11 | CPU | 2 | 7,412 → 6,948 (−6,3%) | 8,55 → 8,269 (−3,3%)\* | 4,758 → 4,716 (−0,9%) | 3,583 → 3,559 (−0,7%) |
| 11 | GTX 1060 | 2 | 5,256 → 5,462 (+3,9%) | 34,52 → 35,7 (+3,4%) | 21,44 → 20,26 (−5,5%)\* | 17,82 → 17,45 (−2,0%) |

### Przegląd F8.7-C, sesje 4 (kroki 9a–13) i 5 (kroki 14–15) (2026-12-31)

Claude Code. Zakres: `e53e637`, `d7d9b8a`, `a1449f9`, `7c6c718`, `6f21a30`, `5eaf0eb`, `9b531c0`, `0a1fe01`, `117f2a0`. Intel Core i5-4460 i GTX 1060, bez poda. Poważnych uwag brak.
Kod i testy pisał Codex. `117f2a0` (same wyniki sesji 5 w STATUS.md) ma stopkę Claude, więc ten opis nie przeszedł kontroli przez innego agenta. Sprawdzono jego tabele i JSON przykładu, a logów z poda nie.

**Sesja 4, epsilon i fuzje**
- **Fuzje wobec wersji podstawowej i torch (float64).** 3000 losowych wywołań z backwardem, 0–4 osie, także puste, float16, float32, float64 i AMP, cztery układy pamięci, NaN, ±inf, ±65504 i wartości do 1e18. Żadna skończona wartość wersji podstawowej nie zmieniła się w NaN ani inf, typy i kształty te same.
  4 różnice ponad tolerancję, tylko rotary w float32 przy wejściu rzędu 3e4, gdzie składniki się znoszą. Obie wersje mają tam błąd tego samego rzędu wobec torch. W float16 i AMP największy błąd fuzji nie przekracza błędu wersji podstawowej.
- **Pochodne wyższych rzędów (D-278).** 200 losowych złożeń czterech operacji z fuzji i mnożeń macierzy, float64, do trzeciego rzędu. Największy błąd względny wobec torch 2e-12. Rekalkulacja w `checkpoint` zgodna bitowo, bez AMP i z AMP.
- **K-1013** naprawione zgodnie z D-272, zwykły backward nie czyta epsilon na hoście.
- **K-1019 (drobne).** GELU w AMP trzyma w grafie zbędną kopię wejścia w float16. Propozycja Z-317.
- **Czułość.** 30 uszkodzeń, testy autora wykryły 18. Niewykryte: tablice kątów rotary w float16, SwiGLU bez sprawdzenia kształtów albo typu drugiego argumentu, gradient zapisany w zamrożonym wejściu SwiGLU (dwa uszkodzenia), cztery fabryki bez `cache`, epsilon bez kopii w `create_graph=True`.
  Dwa ostatnie dotyczą `_composite_rule`. Brak `_replay_backend` nie zmienia wyników. Brak `_replay_autocast` w AMP daje mniejszy błąd dla Swish i SwiGLU, dlatego bez testu, zob. Z-317.

**Sesja 5, softmax i przykład**
- **Odrzucenie softmaksu** zgodne z D9: na kształcie M3 oba kierunki poniżej 20%. Biblioteka bez zmian.
- **Przykład.** Pełny przebieg na GTX 1060 potwierdza zgodność wszystkich wersji. Liczby z opisu zgadzają się z zapisanym JSON (165 wpisów, 10 wartości null). Na tej karcie własny kernel softmaksu w przód i im2col są dla 10 240 000 elementów wolniejsze od zwykłego CuPy, co też pasuje do ich odrzucenia.

**Wspólne**
- **Przełącznik.** Wyłączony daje bitowo wyniki i gradienty z `5684988`: GELU, Swish, rotary, FeedForward z SwiGLU i GELU, LayerNorm i RMSNorm, 80 przypadków na CPU i 112 na GPU. Import, forward i backward bez CuPy działają. Import i `use_gpu()` nie budują żadnego kernela, a nowy kształt o tej samej liczbie osi nie wymaga kompilacji.
- **Zakres i pomiary autora.** Zmiany mieszczą się w planie i D-278, odstępstwa są w §7, publiczne API bez zmian, opisy commitów poprawne. Przeliczono 100 par median z tabel, procenty i oznaczenia nakładania się kwartyli się zgadzają. Off i on pochodzą z tej samej karty i hosta.
- **Kryterium ukończenia.** Sesja 6 jest niewykonana, więc końcowa tabela i JSON dla W8 czekają na krok 18.
- **Dopisane testy** (`tests/core/backend/test_kernels.py`, 10 przypadków GPU): `test_fusions_are_built_once`, `test_rotary_half_uses_full_precision_angles`, `test_swiglu_unequal_operands`, `test_layernorm_array_epsilon_is_copied`. Wykrywają 10 z 12 brakujących uszkodzeń, wszystkie poza dwoma opisanymi wyżej.

**A/B na GTX 1060**, i5-4460, `117f2a0 (clean)`, 04:04–04:10 UTC. Pięć par osobnych procesów off → on, każdy model i tryb AMP osobno. Q1/mediana/Q3 z median procesów w ms. Przedziały rozłączne i żaden krok nie zwolnił, więc bez drugiej serii.

| Krok | off | on | Zmiana |
|---|---|---|---|
| M2 | 70,29/70,34/70,51 | 63,35/63,47/64,17 | −9,8% |
| M2 AMP | 84,79/86,00/86,52 | 79,32/79,49/79,50 | −7,6% |
| M3 | 124,61/126,59/127,01 | 92,27/92,91/93,51 | −26,6% |
| M3 AMP | 148,80/148,83/148,98 | 117,46/117,55/117,57 | −21,0% |

`compare.py 83a1b83 117f2a0`, GTX 1060, jedna seria po 4 procesy, float32, forward i backward, wszystkie `clear`: rotary 64×4×128×32 2,347 → 0,372 ms (−84%), GELU 64×128×512 9,122 → 0,964 ms (−89%), Swish 64×128×512 5,055 → 0,943 ms (−81%), cała warstwa FeedForward z SwiGLU 64×128×128 → 512 11,87 → 6,98 ms (−41%). Wyniki różnią się najwyżej o 4,8e-7.

### F8.7 E, sesja 5 — softmax i przykład GPU (2026-12-31)

**Krok 14. Oba kierunki softmaksu zostają w przykładzie.** Na wejściu M3 zysk nie osiągnął 20% w żadnym kierunku. Dodatkowo dla 1024×1024 forward zwalniał, z AMP o 12,20% i 9,93% przy rozłącznych kwartylach. Według D9 najpierw odrzucamy oba kierunki, potem mierzymy całe kroki modeli. Brak zmian w bibliotece i API.

**A/B kandydata** na wolnej RTX 4090, RunPod `au69fqegb04d24`, AMD Ryzen 9 7950X, `nproc 13`, CuPy 14.3.0, `5eaf0eb + uncommitted changes` z logu `F8.7-s5soft`, 03:34:52–03:36:45 UTC. Dwie serie po 5 par procesów off → on, `benchmark.py`, 5 rozgrzewek i 60 powtórzeń. Q1/mediana/Q3 z median procesów w ms i procent skrócenia. Gwiazdka oznacza nakładanie się kwartyli. 0 bez AMP, 1 z AMP, f forward, b backward. Nsight dla 64×4×128×128 bez AMP, 30 iteracji z utworzeniem gradientu, 11 → 7 uruchomień na iterację, suma czasu kerneli 0,1760 → 0,1438 ms. Kopia kandydata na wolumenie w `/workspace/runs/F8.7-s5soft/src`.

| Kształt i tryb | Seria 1 | Seria 2 |
|---|---|---|
| 64x4x128x128-0f | 0.1019/0.1021/0.1021 → 0.0838/0.0842/0.085 (17.53%) | 0.1036/0.1042/0.1059 → 0.0845/0.085/0.085 (18.43%) |
| 64x4x128x128-0b | 0.0958/0.096/0.0961 → 0.0908/0.091/0.0914 (5.21%) | 0.0976/0.0981/0.1004 → 0.0914/0.0921/0.0923 (6.12%) |
| 1024x1024-0f | 0.0501/0.0511/0.0535 → 0.0558/0.0563/0.0577 (-10.18%) | 0.0516/0.0525/0.0569 → 0.0558/0.0572/0.0589 (-8.95%, *) |
| 1024x1024-0b | 0.0506/0.051/0.0516 → 0.0433/0.0433/0.0443 (15.1%) | 0.0514/0.0522/0.0586 → 0.0433/0.0445/0.0453 (14.75%) |
| 65536x64-0f | 0.1042/0.1045/0.1046 → 0.0829/0.0843/0.085 (19.33%) | 0.1043/0.106/0.1066 → 0.0844/0.0845/0.0849 (20.28%) |
| 65536x64-0b | 0.0973/0.098/0.0987 → 0.0884/0.0885/0.0886 (9.69%) | 0.0977/0.1001/0.1004 → 0.0893/0.0895/0.0902 (10.59%) |
| 128x10-0f | 0.048/0.0506/0.0507 → 0.0462/0.0471/0.0488 (6.92%, *) | 0.0486/0.0494/0.0527 → 0.0482/0.0489/0.0492 (1.01%, *) |
| 128x10-0b | 0.048/0.0499/0.0503 → 0.0404/0.0408/0.0428 (18.24%) | 0.0485/0.0508/0.0508 → 0.0416/0.0427/0.0429 (15.94%) |
| 64x4x128x128-1f | 0.1045/0.1065/0.1074 → 0.0859/0.0873/0.0881 (18.03%) | 0.1047/0.1057/0.1058 → 0.0864/0.0871/0.0896 (17.6%) |
| 64x4x128x128-1b | 0.0952/0.0968/0.0988 → 0.0892/0.0908/0.0921 (6.2%) | 0.0969/0.097/0.0971 → 0.0905/0.0914/0.0926 (5.77%) |
| 1024x1024-1f | 0.0528/0.0533/0.0543 → 0.0592/0.0598/0.0605 (-12.2%) | 0.0534/0.0544/0.0544 → 0.059/0.0598/0.0607 (-9.93%) |
| 1024x1024-1b | 0.0492/0.0502/0.052 → 0.043/0.0433/0.0454 (13.75%) | 0.0506/0.0516/0.0536 → 0.0425/0.0437/0.0457 (15.31%) |
| 65536x64-1f | 0.1059/0.1067/0.1069 → 0.0861/0.0873/0.0888 (18.18%) | 0.106/0.107/0.1082 → 0.0863/0.0874/0.0942 (18.32%) |
| 65536x64-1b | 0.0967/0.0977/0.0983 → 0.0884/0.0891/0.0913 (8.8%) | 0.0977/0.0988/0.0996 → 0.089/0.0894/0.0965 (9.51%) |
| 128x10-1f | 0.0502/0.0507/0.0522 → 0.0502/0.0546/0.0605 (-7.69%, *) | 0.0518/0.0521/0.0523 → 0.0513/0.0545/0.056 (-4.61%, *) |
| 128x10-1b | 0.0476/0.0477/0.0489 → 0.0408/0.0448/0.0499 (6.08%, *) | 0.0487/0.0488/0.0492 → 0.0422/0.0449/0.0452 (7.99%) |

**Weryfikacja kandydata** na i5-4460 i GTX 1060, `5eaf0eb + uncommitted changes`. Przed implementacją 203 passed i 1 oczekiwana porażka licznika fabryk GPU. Potem quick backend, ops B i D, drugie pochodne, benchmark, 4414 CPU, 4 wolne CPU i 4795 GPU passed, 0 failed/skipped/xfailed. Wobec torch i ścieżki podstawowej sprawdzono osie −1, 0, krotkę i None, ±1000, remisy, −∞, hook, float64/32/16 i AMP. Przełącznik zapamiętany z forwardu. `compare.py 5684988` CPU i GPU, 4 procesy na wersję, wartości i gradienty bitowo zgodne przy wyłączonych kernelach dla attention, klasyfikacji, krotki i wszystkich osi. Następnie `mutate.py --gpu`, 5/5 detected. W `test_kernels.py` test `test_softmax_values_and_gradients[-1-float64]` wykrył brak przesunięcia w sumie, brak dzielenia, brak p w iloczynie skalarnym i błędny znak projekcji. `test_softmax_switch` wykrył ponowne sprawdzenie flagi w backwardzie. Próby i rozszerzenie rozmiarów benchmarku wycofane razem z odrzuconą implementacją.

**Profil M3 z kandydatem** na RTX 4090, Ryzen 9 7950X, `nproc 13`, 03:46:48–03:47:14 UTC, kopia `F8.7-s5soft`, `5eaf0eb + uncommitted changes` z logu i JSON. W czterech osobnych procesach `benchmark.py --profile m3` zliczył po 8 wywołań softmaksu na krok. Czas hosta tej kategorii off → on w ms na krok wyniósł 0,499 → 0,406 bez AMP oraz 0,574 → 0,311 z AMP. Profil obejmuje wszystkie kernele pod przełącznikiem. O samym softmaksie decyduje osobny pomiar operacji powyżej.

**A/B po odrzuceniu kandydata** na wolnej RTX 4090, RunPod `au69fqegb04d24`, AMD Ryzen 9 7950X, `nproc 13`, `5eaf0eb (clean)`, `F8.7-s5models`, 03:40:04–03:46:35 UTC (M3 do 03:43:32, następnie M2). Biblioteka identyczna z końcową. Każdy model i tryb w osobnych procesach, po 5 par off → on w każdej serii. Q1/mediana/Q3 w ms, s oznacza pełny krok. Kwartyle rozłączne, wszystkie kroki szybsze, próg stopu 3% zachowany.

| Model i tryb | Seria 1 | Seria 2 |
|---|---|---|
| m3-0s | 19.0783/20.1281/22.6765 → 12.8155/12.8886/13.2466 (35.97%) | 18.3927/18.6514/21.1235 → 12.8858/13.1413/13.27 (29.54%) |
| m3-1s | 21.6966/25.0742/27.9028 → 16.2246/17.9714/21.6106 (28.33%) | 22.0684/27.086/27.7154 → 16.216/16.5807/16.7153 (38.78%) |
| m2-0s | 8.9145/8.9513/8.9666 → 7.2942/7.3673/7.3787 (17.7%) | 8.8716/8.9895/8.9962 → 7.3208/7.3555/7.3563 (18.18%) |
| m2-1s | 10.4059/13.4965/13.9198 → 9.1526/10.0528/10.3921 (25.52%) | 13.0075/13.0463/13.7043 → 11.0873/11.338/11.9188 (13.09%) |

**Krok 15.** `examples/gpu_kernels.py` porównuje zwykłe CuPy, `cupy.fuse` oraz własny kernel. Dla GELU wersja biblioteczna to fuzja. Dla LayerNorm, Adama i col2im skrypt wywołuje kernele biblioteki. Mierzy gradient wejścia, a u Adama krok z przywracaniem wag i obu momentów poza pomiarem. Dla im2col i jego backwardu kolumna fuzji ma `null`. W wersji szybkiej 66 wpisów, w pełnej 165. Bez zmian poziomów biblioteki.

**Weryfikacja lokalna** na i5-4460, GTX 1060, `9b531c0 + uncommitted changes`. Test braku GPU najpierw wykrył brak skryptu. Pierwsze quick po implementacji dało 94 CPU i 215 GPU passed oraz 1 failed CPU, bo pusta zmienna środowiskowa w Windows nie ukryła urządzenia. Sonda potwierdziła `gpu_available() == False` z `CUDA_VISIBLE_DEVICES=-1`. Końcowe quick (backend, przykład i benchmark) 94 CPU, 4 wolne CPU, 215 GPU passed. Dodatkowo wolny test GPU przykładu w podprocesie 1 passed. Ruff 9 bez wzrostu, oba nowe pliki czyste. Osobny test porównuje trzy wersje softmaksu z torch w float32 i float64. Na kopiach przykładu poza repo sprawdzenie zgodności odrzuciło zmianę znaku gradientu ReLU, znaku projekcji softmaksu i β₂ Adama z 0,999 na 0,990 (`mutate.py` przyjmuje tylko pliki z `lunarlearn/` i `scripts/`).

**Pełny przykład** `F8.7-s5example`, 03:47:50–03:48:09 UTC na RTX 4090, Ryzen 9 7950X, `nproc 13`, `9b531c0 + uncommitted changes` (kod z `0a1fe01`). 20 powtórzeń, 1024–10 240 000 elementów, zgodność wszystkich wyników. Zweryfikowany JSON `/workspace/tmp/f87/s5timings.json` i kopia lokalna `.remote_gpu/F8.7-s5timings.json` poza Gitem, 165 unikalnych wpisów, 155 dodatnich median i 10 wartości null. Przykładowe mediany w ms dla 10 240 000 elementów, w kolejności CuPy → fuse → kernel. ReLU forward 0,08576 → 0,06800 → 0,08360, GELU forward 0,81160 → 0,06781 → 0,06538, Adam 1,10376 → 0,46361 → 0,31393. Czasy tablic w przykładzie nie zastępują D9 dla operacji na tensorach.

**Weryfikacja końcowa D-259**. `0a1fe01 (clean)`. Intel Core i5-4460, `check.py quick tests --slow -n 4`, 22 402 szybkie i 158 wolnych CPU passed, 0 failed/skipped/xfailed, 320 s. Ruff 9 bez wzrostu. Równolegle RunPod `au69fqegb04d24`, `F8.7-s5verify`, RTX 4090, Ryzen 9 7950X, `nproc 13`, domyślne przykłady z `--device gpu`, kernele on.

| Przebieg | UTC | Wynik |
|---|---|---|
| M2 | 03:49:19–03:50:04 | accuracy 82,23% |
| M2 AMP | 03:50:04–03:50:46 | accuracy 82,17% |
| M3 | 03:50:46–03:51:24 | strata walidacyjna 1,516758 |
| M3 AMP | 03:51:24–03:52:11 | strata walidacyjna 1,520102 |
| `pytest -m gpu -q` | 03:52:11–03:57:11 | 13 800 passed, 22 582 deselected, 158 ostrzeżeń, 293,18 s |

Progi M2 ≥70% i M3 ≤1,9 spełnione w obydwu trybach. Bez nowych K, Z i Q. Pełne testy GPU i A/B na GTX 1060 oraz lokalny `check.py full --sequential` czekają na F8.7-C (D-259). Krok 16 pominięty, bo sesja 6 zostaje (krok 13). Końcowa tabela i JSON dla W8 w kroku 18. Wszystkie zadania zakończone, pod RUNNING pozostawiony właścicielowi (D-090).

### F8.7 E, sesja 4 — fuzje GPU (2026-12-31)

Plan w realizacji. Właściciel potwierdził sesję 4 oraz D-278 po dwóch sesjach F8.10. Bez zmian publicznego API. W przypadku `create_graph=True` wspólny pomocnik odtwarza wersję podstawową na tensorach i zatrzymuje propagację przed hookami rodziców. Dla GELU w float16 pomocnik powtarza obliczenia w float32, bo dla |x| ≥ 256 czynnik x² przechodził przez float16 i dawał NaN w drugiej pochodnej. Zwykły backward korzysta z fuzji wybranej przez forward. Rotary i SwiGLU przekazują hookom wynik całej fuzji raz na każdy odrębny tensor.

- **9a** `e53e637`, K-1013 i Z-313. Przed poprawką 2 porażki dla tablic CuPy. Teraz oba kierunki idą wersją podstawową. Skalar NumPy nadal uruchamia cztery kernele. Kopia epsilon na urządzeniu usuwa synchronizację w zwykłym forwardzie.
- **10** `d7d9b8a`. Rotary zapisuje pary do widoków jednej nowej tablicy. Backward odwraca znak sinusa. Przy pierwszym quick 3 błędy testu drugich pochodnych. Wspólną regułę trzeba zapisać dla całego węzła, bo fabryka przekazana w `rules` zwraca osobne funkcje dla każdego wejścia.
- **11** `a1449f9`. GELU dokładne i przybliżone. Przed poprawką gradient float32 w AMP zaokrąglał się przez half. Teraz obliczany dla rodzica w oryginalnym typie. Testy osobno sprawdzają maskę NaN i wartości skończone.
- **12** `7c6c718` i `6f21a30`. Wspólna funkcja tworzy fuzje Swish i SwiGLU. Bramkowanie tylko dla wbudowanej aktywacji Swish bez regularyzatora. Osobne testy podklasy, innej funkcji, kary aktywacji, powtórzonego argumentu i gradientów wag.

**Pod i metodologia**. Wszystkie poniższe pomiary zdalne na wolnej RTX 4090, RunPod `au69fqegb04d24`, AMD Ryzen 9 7950X, `nproc 13`, CuPy 14.3.0. W każdym porównaniu od nowa zmierzono wersję z wyłączonymi kernelami na tym samym hoście. Czasy UTC, 2026-12-31. Pliki poza repo w `/workspace/tmp/f87/`. Wersje według `remote_gpu.py log`.

| Zadanie F8.7-… | UTC | Kod | Zakres |
|---|---|---|---|
| s4rot | 02:29:46–02:29:54 | `e53e637 (clean)` | D3 rotary |
| s4rope | 02:32:08–02:32:21 | `e53e637 + uncommitted changes` | Pominięty wynik. Pomocniczy skrypt nie przekazał pola gpu_median_ms do podsumowania. |
| s4rope2 | 02:35:39–02:37:22 | `e53e637 + uncommitted changes` | A/B rotary i Nsight |
| s4gp | 02:38:22–02:38:38 | `e53e637 + uncommitted changes` | D3 GELU |
| s4gelu | 02:42:47–02:44:39 | `d7d9b8a + uncommitted changes` | A/B GELU i Nsight |
| s4sp | 02:47:27–02:47:42 | `a1449f9 + uncommitted changes` | D3 Swish i SwiGLU |
| s4sw | 02:48:31–02:50:12 | `a1449f9 + uncommitted changes` | Swish przed współdzieleniem wzoru z SwiGLU, Nsight 16 → 4 uruchomienia, 0,360 → 0,071 ms |
| s4glu | 02:54:34–02:56:22 | `7c6c718 + uncommitted changes` | Ostateczny wspólny wzór Swish i SwiGLU, Nsight dla SwiGLU |
| s4models | 03:00:46–03:10:54 | `7c6c718 + uncommitted changes` | M3 do 03:04:11, mały LLaMA do 03:07:38, następnie M2 |
| s4profile | 03:11:39–03:12:52 | `6f21a30 + uncommitted changes` | M3, profile i Nsight |

**D3.** Dwie serie po 5 par median z 30 wywołań po rozgrzewce w jednym procesie na wariant aktywacji. Mediany ms, `cupy.fuse` → `ElementwiseKernel`. Rotary 64×4×128×32 (ten sam kernel dla odwrotności), pozostałe 64×128×512. Różnice mniejsze od 20%, więc wszędzie zostaje `cupy.fuse`. Stałe liczone przed wywołaniem, w half obliczenia w float32.

| Sonda | float32 forward | float32 backward | float16 forward | float16 backward |
|---|---|---|---|---|
| s4rot | 0.0194 → 0.0186 oraz 0.0191 → 0.0184 | jw. | 0.0181 → 0.0175 oraz 0.0180 → 0.0173 | jw. |
| s4gp tanh | 0.0233 → 0.0234 oraz 0.0252 → 0.0239 | 0.0261 → 0.0232 oraz 0.0258 → 0.0236 | 0.0234 → 0.023 oraz 0.0236 → 0.023 | 0.0236 → 0.0236 oraz 0.0238 → 0.0234 |
| s4gp erf | 0.0233 → 0.0233 oraz 0.0235 → 0.0233 | 0.0242 → 0.0241 oraz 0.0243 → 0.0237 | 0.0242 → 0.0239 oraz 0.0254 → 0.0243 | 0.0237 → 0.0232 oraz 0.0235 → 0.023 |
| s4sp Swish | 0.0236 → 0.0231 oraz 0.0245 → 0.0232 | 0.024 → 0.0235 oraz 0.0239 → 0.0233 | 0.0249 → 0.0242 oraz 0.0238 → 0.0231 | 0.0257 → 0.025 oraz 0.0238 → 0.0236 |
| s4sp SwiGLU | 0.0235 → 0.023 oraz 0.0234 → 0.0231 | 0.0254 → 0.0248 oraz 0.0253 → 0.0248 | 0.0238 → 0.0232 oraz 0.0236 → 0.0233 | 0.025 → 0.0245 oraz 0.0248 → 0.0244 |

**D9.** Dwie serie po pięć par procesów off → on na RTX 4090, Ryzen 9 7950X, `nproc 13`, wersje z tabeli powyżej. Q1/mediana/Q3 z median procesów w ms i procent skrócenia. Sufiks 0 bez AMP, 1 z AMP, f forward, b backward, s pełny krok. Dla każdej operacji 60 powtórzeń po 5 rozgrzewkach. We wszystkich wariantach obu kierunków kwartyle rozłączne i czas krótszy o co najmniej 59%. Wszystkie fuzje spełniają próg operacji. Po połączeniu kodu Swish i SwiGLU powtórzono pomiar obu, tabela zawiera nowszy wynik.

| Operacja i rozmiar | Seria 1 | Seria 2 |
|---|---|---|
| rotary m3 64x4x128x32-0f | 0.1981/0.2027/0.2032 → 0.0337/0.036/0.0363 (82.24%) | 0.1987/0.1998/0.2027 → 0.0348/0.0354/0.0356 (82.28%) |
| rotary m3 64x4x128x32-0b | 0.1731/0.1734/0.1808 → 0.0403/0.0439/0.0443 (74.68%) | 0.1745/0.1765/0.1835 → 0.0413/0.0416/0.0426 (76.43%) |
| rotary m3 64x4x128x32-1f | 0.2774/0.2803/0.2807 → 0.0466/0.0508/0.0514 (81.88%) | 0.2817/0.2898/0.2989 → 0.0463/0.0488/0.0515 (83.16%) |
| rotary m3 64x4x128x32-1b | 0.2042/0.2046/0.2047 → 0.0523/0.0548/0.0572 (73.22%) | 0.2084/0.2101/0.2127 → 0.0526/0.0535/0.0549 (74.54%) |
| GELU m3_ffn 64x128x512-0f | 0.2193/0.2254/0.2256 → 0.0309/0.031/0.0312 (86.25%) | 0.2245/0.2245/0.2265 → 0.031/0.0312/0.0313 (86.1%) |
| GELU m3_ffn 64x128x512-0b | 0.503/0.5035/0.5042 → 0.0513/0.0514/0.0515 (89.79%) | 0.4996/0.5033/0.5033 → 0.0514/0.0515/0.0516 (89.77%) |
| GELU exact 64x128x512-0f | 0.1566/0.1567/0.1586 → 0.0309/0.031/0.0314 (80.22%) | 0.1597/0.1605/0.1613 → 0.031/0.0312/0.0313 (80.56%) |
| GELU exact 64x128x512-0b | 0.3412/0.3413/0.3417 → 0.0507/0.0507/0.0508 (85.15%) | 0.3406/0.3408/0.3427 → 0.051/0.0512/0.0512 (84.98%) |
| GELU 1024x1024-0f | 0.1674/0.1688/0.1697 → 0.0192/0.0194/0.02 (88.51%) | 0.1638/0.1658/0.1722 → 0.019/0.019/0.0193 (88.54%) |
| GELU 1024x1024-0b | 0.1706/0.1759/0.1777 → 0.0277/0.0278/0.0286 (84.2%) | 0.1724/0.1727/0.1728 → 0.028/0.0286/0.0287 (83.44%) |
| GELU m3_ffn 64x128x512-1f | 0.285/0.2878/0.2941 → 0.0534/0.0536/0.0546 (81.38%) | 0.2681/0.2779/0.2852 → 0.0528/0.0529/0.0532 (80.96%) |
| GELU m3_ffn 64x128x512-1b | 0.4671/0.4686/0.4696 → 0.0514/0.0527/0.0528 (88.75%) | 0.4401/0.4647/0.4659 → 0.0513/0.0514/0.0518 (88.94%) |
| GELU exact 64x128x512-1f | 0.1971/0.208/0.2269 → 0.0529/0.0535/0.0546 (74.28%) | 0.1865/0.1903/0.1928 → 0.0526/0.0526/0.0531 (72.36%) |
| GELU exact 64x128x512-1b | 0.3702/0.371/0.3757 → 0.0512/0.0517/0.0531 (86.06%) | 0.3498/0.3687/0.3692 → 0.0511/0.0516/0.0518 (86.0%) |
| GELU 1024x1024-1f | 0.2421/0.2432/0.2489 → 0.032/0.0351/0.0355 (85.57%) | 0.2288/0.2309/0.2361 → 0.0306/0.0314/0.0317 (86.4%) |
| GELU 1024x1024-1b | 0.2095/0.2155/0.2187 → 0.0286/0.0321/0.0331 (85.1%) | 0.2044/0.2046/0.2048 → 0.0283/0.0285/0.0287 (86.07%) |
| Swish ffn 64x128x512-0f | 0.1814/0.1832/0.1833 → 0.0307/0.0314/0.0335 (82.86%) | 0.1824/0.1825/0.1837 → 0.0312/0.0313/0.0315 (82.85%) |
| Swish ffn 64x128x512-0b | 0.2029/0.2039/0.2039 → 0.0513/0.0516/0.0549 (74.69%) | 0.2028/0.2037/0.2048 → 0.052/0.0522/0.0523 (74.37%) |
| Swish ffn 64x128x512-1f | 0.2235/0.2242/0.2246 → 0.0533/0.0537/0.0587 (76.05%) | 0.2209/0.2223/0.2235 → 0.0539/0.0541/0.0543 (75.66%) |
| Swish ffn 64x128x512-1b | 0.2202/0.2208/0.2217 → 0.0515/0.0521/0.0543 (76.4%) | 0.2186/0.2191/0.2206 → 0.0527/0.0532/0.0533 (75.72%) |
| SwiGLU llama 64x128x512-0f | 0.2202/0.2208/0.222 → 0.0706/0.0712/0.0747 (67.75%) | 0.2172/0.2174/0.2179 → 0.0718/0.0723/0.0725 (66.74%) |
| SwiGLU llama 64x128x512-0b | 0.3224/0.3231/0.3245 → 0.1291/0.1305/0.1319 (59.61%) | 0.3207/0.3209/0.321 → 0.1295/0.1302/0.1316 (59.43%) |
| SwiGLU llama 64x128x512-1f | 0.27/0.2714/0.2751 → 0.0964/0.0977/0.0979 (64.0%) | 0.2672/0.2683/0.2684 → 0.0962/0.0963/0.0974 (64.11%) |
| SwiGLU llama 64x128x512-1b | 0.296/0.297/0.297 → 0.0925/0.0936/0.0943 (68.48%) | 0.294/0.2953/0.2954 → 0.0931/0.0933/0.094 (68.41%) |

Nsight Systems w tych samych zadaniach, bez AMP, forward + backward wraz z utworzeniem gradientu. Rotary 33 → 4 uruchomienia kerneli na powtórzenie i suma czasów 0,108 → 0,021 ms. SwiGLU 20 → 5 i 0,510 → 0,188 ms. Dla GELU ślad objął trzy przypadki razem z rozgrzewką dwóch kolejnych. Na cały ślad 3282 → 402 uruchomienia i 40,550 → 5,345 ms, bez przeliczenia na pojedynczą operację.

**D9, całe modele**. RTX 4090, Ryzen 9 7950X, `nproc 13`, `7c6c718 + uncommitted changes` (`s4models`, kod biblioteki jak w `6f21a30`). Po 30 kroków po 5 rozgrzewkach. Osobne procesy na model i tryb AMP, wszystkie kernele off → on, dwie serie po 5 par. Wielkości M2 i M3 z benchmarku. LLaMA d=128, 4 warstwy, 4 głowy Q i KV, FFN 512, kontekst 128, partia 64, słownik 65 jak w M3. Każda seria ma rozłączne kwartyle. Przy dużym rozrzucie między seriami porównujemy tylko wewnątrz serii. M2 i M3 w obu trybach szybsze, próg spowolnienia 3% nie został przekroczony. Tabela obejmuje też kernele poprzednich sesji.

| Krok | Seria 1 | Seria 2 |
|---|---|---|
| m3-0s | 18.4016/18.4608/18.4725 → 12.9249/13.1161/13.1825 (28.95%) | 22.3666/23.8237/24.4799 → 15.0616/15.5662/16.9265 (34.66%) |
| m3-1s | 22.0821/28.3813/28.661 → 16.1319/16.4623/18.2771 (42.0%) | 21.8272/22.1037/22.2825 → 16.1025/16.2299/16.2655 (26.57%) |
| llama-0s | 17.2671/17.3979/17.5579 → 12.6629/12.7474/12.9816 (26.73%) | 17.3821/22.0656/22.7482 → 12.9865/15.415/15.937 (30.14%) |
| llama-1s | 25.9828/25.9971/26.4414 → 19.5311/20.4265/20.4361 (21.43%) | 25.8018/26.5222/26.8704 → 19.5512/19.9253/21.3477 (24.87%) |
| m2-0s | 11.8428/11.9572/12.0783 → 9.2996/9.9703/9.9915 (16.62%) | 10.6269/11.0399/11.3776 → 8.3848/8.4274/8.7483 (23.66%) |
| m2-1s | 12.9716/13.1429/13.2059 → 10.3275/11.0311/11.3142 (16.07%) | 10.4623/10.4692/10.7121 → 8.7999/8.8059/9.8533 (15.89%) |

**Krok 13, sesja 6 zostaje w planie.** `--profile m3`, po 30 kroków, RTX 4090, Ryzen 9 7950X, `nproc 13`, `6f21a30 + uncommitted changes` (`s4profile`). Profil podaje rozłączne czasy hosta. Z `_attend` wyłączone są m.in. oba mnożenia macierzy i softmax, który ma własną kategorię. Udział to suma średnich czasów kategorii attention scores i softmax podzielona przez medianę kroku w tym samym profilu. Decyzja dla kerneli on bez Nsight. Bez AMP (1,043 + 0,341) / 13,7869 = **10,04%**, tuż nad progiem 10%. Z AMP 8,48%. Dodatkowy ślad Nsight z NVTX potwierdza kierunek (10,32% i 8,50%). Kolumny czasowe w ms na krok.

| AMP | Kernele | attention scores | softmax | Krok | Udział | Nsight, uruchomienia | Nsight, suma czasów kerneli |
|---|---|---:|---:|---:|---:|---:|---:|
| off | off | 1,189 | 0,387 | 21,2360 | 7,42% | 2061 | 8,021 |
| off | on | 1,043 | 0,341 | 13,7869 | 10,04% | 1033 | 6,139 |
| on | off | 1,184 | 0,371 | 23,6276 | 6,58% | 2378 | 7,220 |
| on | on | 1,157 | 0,337 | 17,6207 | 8,48% | 1350 | 5,493 |

**Weryfikacja lokalna**. Intel Core i5-4460, GTX 1060. Wersje jak w tabeli, `+ uncommitted changes` przed każdym commitem. Quick 9a na backendzie i warstwach, potem dla każdej fuzji ścieżki z planu oraz `tests/scripts/test_benchmark.py` i `tests/nn/test_second_order_models.py`. Wszystkie końcowe kontrole 0 failed/skipped/xfailed, Ruff 9 bez wzrostu.

| Krok | Baza | CPU | Wolne CPU | GPU |
|---|---|---:|---:|---:|
| 9a, przed i po dodaniu kontroli synchronizacji | `83a1b83` | 1323 | 14 | 540 |
| 10 | `e53e637` | 1503 | 43 | 591 |
| 11 | `d7d9b8a` | 1503 | 43 | 609 |
| 12 Swish | `a1449f9` | 1503 | 43 | 617 |
| 12 SwiGLU, przed i po wzmocnieniu testu half | `7c6c718` | 1503 | 43 | 633 |
| 13 profil | `6f21a30` | 1504 | 43 | 633 |

`compare.py 5684988 --device gpu`, przełącznik wyłączony, cztery procesy na wersję. Wyniki i gradienty bitowo zgodne dla LayerNorm i rotary na `e53e637`, obu GELU na `d7d9b8a`, Swish na `a1449f9`, Swish i FeedForward z bramką (w tym gradienty trzech wag) na `7c6c718`, zawsze z niezacommitowanymi zmianami.

`mutate.py --gpu`, `7c6c718 + uncommitted changes`, 7/7 detected przed dodatkowym testem pustych sekwencji. W `test_kernels.py` usunięcie warunku na tablicę epsilon wykrył `test_layernorm_epsilon_dispatch[float32]`. `test_fusion_values_and_gradients` w float64 wykrył znak sinusa, 0,04715 zamiast 0,044715, brak drugiego składnika pochodnej osobno GELU i Swish oraz zamianę ga z gb. Pominięcie warunku na regularyzator wykrył `test_swiglu_layer_selection[regularizer]`.

Poza repo na GTX 1060, i5-4460, `7c6c718 + uncommitted changes`, 10/10 iloczynów hesjanu i wektora zgodnych z PyTorchem. EncoderBlock z rotary i SwiGLU, float64, wejście i wszystkie wagi, ziarna 0–4, kernele off i on. W testach half błąd L2 wobec torch float64 nie większy od błędu wersji podstawowej na wspólnych skończonych pozycjach. Tam, gdzie wersja podstawowa przepełnia pośrednie wartości, wymagana zgodność z zaokrąglonym wynikiem torch.

**Weryfikacja końcowa D-259**. `6f21a30 + uncommitted changes` (profil i jego test). Intel Core i5-4460, `check.py quick tests --slow -n 4`, 22 402 szybkie i 157 wolnych CPU passed, 0 failed/skipped/xfailed, 400 s. Ruff 9 bez wzrostu. Równolegle RunPod `au69fqegb04d24`, `F8.7-s4verify`, RTX 4090, Ryzen 9 7950X, `nproc 13`, `6f21a30 + uncommitted changes`, domyślne przykłady z `--device gpu`, kernele on.

| Przebieg | UTC | Wynik |
|---|---|---|
| M2 | 03:15:44–03:16:34 | accuracy 82,23% |
| M2 AMP | 03:16:34–03:17:19 | accuracy 82,17% |
| M3 | 03:17:19–03:17:59 | strata walidacyjna 1,515304 |
| M3 AMP | 03:17:59–03:18:43 | strata walidacyjna 1,523535 |
| `pytest -m gpu -q` | 03:18:43–03:23:41 | 13 797 passed, 22 581 deselected, 158 ostrzeżeń, 291,09 s |

Progi M2 ≥70% i M3 ≤1,9 spełnione w obydwu trybach. GPU 0 failed/skipped/xfailed. Bez nowych K, Z i Q. Poziomy modułów bez zmian. Pełne testy GPU i A/B na GTX 1060 oraz lokalny `check.py full --sequential` czekają na F8.7-C (D-259). Sesja 5 obejmie kroki 14–15. Sesja 6 obejmie kroki 17–18. Wszystkie zadania zakończone, pod RUNNING pozostawiony właścicielowi (D-090).

### Przegląd F8.10-C, sesja 2, kroki 4a, 4b i 4–8 (2026-12-31)

Claude Code, zakres `5d65cb4..fd96f7b` (autor Codex), Intel Core i5-4460 i GTX 1060, bez poda. **Reguły są poprawne matematycznie, a zwykły backward bitowo bez zmian. Dwa nowe błędy: K-1017 (zły kształt gradientu `elu`) i K-1018 (NaN w drugiej pochodnej `focal`). Propozycja Z-316.**

- **Losowe grafy** z aktywacji, splotu, `upsample`, attention, normalizacji i strat, float64, do trzeciego rzędu wobec torch: 1198 na CPU i 180 na GTX 1060 (z kernelami i bez nich), bez rozbieżności. Różnice skończone na jednym grafie, CPU i GPU.
- **Wszystkie przypadki rejestru** z zakresu, 369 na CPU i 369 na GTX 1060. Różnice wobec torch tylko w `norm` rzędu 3 i −1 (planowany błąd), w `power` i `norm` w zerze (torch daje NaN) oraz w `elu` w zerze: druga pochodna to alpha (gałąź x ≤ 0), a torch daje 0. To umowa w punkcie załamania, pierwsza pochodna jest zgodna.
- **Skrajne logity**, float32, od −130 do 130. Wszystkie aktywacje oraz BCE, cross-entropy, softmax, log-softmax, Dice, Huber i KL mają skończone obie pochodne na CPU i GPU. Wyjątek to `focal` (K-1018).
- **Brak reguły** daje `NotImplementedError` z nazwą także dla `checkpoint` (sesja 3) i `backward(create_graph=True)`. Po takim błędzie `.grad` liści policzonych wcześniej jest już zmieniony, jak przy każdym błędzie w trakcie backwardu.
- **Kroki odłożone.** Brak, tabela w §7 planu jest pusta i zgodna z historią. `F8.10-kandydat-krok-4` (`e1f14b7`) to kopia kandydata, którego treść weszła w `ae32889`. Nic od niej nie zależy.
- **Zakres.** Zgodny z planem, odstępstwa są w §7. Istniejące asercje bez zmian: w testach usunięto tylko `PENDING`, a tabelę rozszerzono o grupę D. Opisy commitów poprawne.
- **Czułość.** 31 uszkodzeń na testach autora i nowym pliku losowych sieci: 19 `detected`. Z 12 pozostałych jedno było równoważne (`groups` w `col2im_transpose` nie zmienia wyniku), zastąpiły je dwa inne. Nowy plik `tests/core/test_second_order_edges.py` wykrywa 13/13: ogon `log_sigmoid`, `elu` w zerze, `focal` bez osłony zera i bez `expm1`, rozmiar docelowy `upsample` (dwa), dylatację `col2im`, padding i dylatację splotu transponowanego, `grad_tensor` po wczytaniu stanu (`Tensor` i `Parameter`), zespolone ziarno i typ ziarna.
- **Nowe testy:** `tests/nn/test_second_order_random.py` (7 na urządzenie) i `tests/core/test_second_order_edges.py` (10 na urządzenie).

**Koszt łączny wobec `1bfc102`**, `compare.py 1bfc102 HEAD` (`fd96f7b`), przypadki autora, mediany w ms, gwiazdka oznacza `clear`. Wyniki bitowo zgodne we wszystkich seriach. 8 procesów na wersję, a w wierszach „tylko M1” 20.

| Sprzęt | Seria | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|
| CPU | 1 | 6,407 → 6,708 (+4,7%) | 7,924 → 7,594 (−4,2%)\* | 4,641 → 4,334 (−6,6%)\* | 3,792 → 3,151 (−16,9%)\* |
| CPU | 2, zakłócona | 14,22 → 6,909 | 8,635 → 7,944 (−8,0%) | 5,088 → 4,534 (−10,9%) | 3,886 → 3,383 (−12,9%)\* |
| GTX 1060 | 1 | 5,244 → 5,342 (+1,9%) | 34,14 → 33,82 (−0,9%) | 24,58 → 24,23 (−1,4%) | 17,49 → 17,27 (−1,3%) |
| GTX 1060 | 2 | 5,168 → 5,120 (−0,9%) | 35,00 → 33,28 (−4,9%) | 26,36 → 24,01 (−8,9%) | 19,23 → 17,11 (−11,0%)\* |
| CPU, tylko M1 | 1 | 7,776 → 7,563 (−2,7%) | | | |
| CPU, tylko M1 | 2 | 8,186 → 8,068 (−1,4%) | | | |

**Wniosek.** Koszt łączny mieści się w 3%, a małe przyrosty kroków 4b–8 się nie sumują. Nierozstrzygnięte +2,7% i +9,1% dla M1 na CPU z sesji 2 to rozrzut między procesami. Druga seria CPU miała szerokie kwartyle, więc o M2 i M3 na CPU świadczy pierwsza seria razem z dwiema zgodnymi seriami autora.

### F8.10 E, sesja 2, kroki 4a, 4b, 4–8 (2026-12-30)

**Nic nie odłożono (D-275).** Lokalna gałąź `F8.10-kandydat-krok-4` (`e1f14b7`) zachowuje pięć plików z sesji 1. Krok 4 wrócił przez `cherry-pick --no-commit`. Konflikt w `test_autograd.py` dotyczył położenia dwóch nowych testów, oba zostały. Plan w realizacji, następny przegląd F8.10-C całej sesji 2. Sesji 3 nie rozpoczęto.

- **K-1014 naprawione** w `cfbcc39`. Zwykły forward nie tworzy pary funkcji L i Lᵀ. Reguła buduje ją dopiero w przebiegu z grafem. Przy jednym lub dwóch różnych operandach `_prev` korzysta z istniejącej krotki. Wspólna funkcja dla liści, pętla bez generatora i pominięcie budowy listy bez hooków zmniejszają liczbę obiektów na węzeł. Bez zmiany reguł tablicowych ani konfiguracji GC. Osobna sonda M3, i5-4460, `5d65cb4` → `5d65cb4 + uncommitted changes`, dwie serie `compare.py`, ms. Z GC 5,177 → 4,617 i 5,182 → 4,678. Bez GC 4,985 → 4,593 i 5,083 → 4,603. Wszystkie cztery różnice `clear`. Ograniczenie pracy GC wyjaśnia tylko część zysku.
- **K-1015 i K-1016 naprawione** w `1f2b64b`. Trzeci rząd przez `cumsum` działa po zamrożeniu wejścia. Reguła przywraca flagę i gradient po użyciu. `grad_outputs=1.0` daje `TypeError` z nazwą typu i dozwolonymi wartościami.
- **API** w `ae32889`. `Tensor.backward(grad=None, retain_graph=None, create_graph=False)` domyślnie zachowuje graf przy `create_graph=True`. Jawne `retain_graph=False` w tym trybie daje `ValueError`. Tablica `.grad` pozostaje dla optymalizatora. `Tensor.grad_tensor` i `Parameter.grad_tensor` sumują przebiegi z grafem. Czyści je `zero_grad()`, wczytanie gradientu albo zwykły backward dopisujący do tego gradientu. Bez zmian formatu stanu. Testy obejmują SGD, GradientProcessor, oba grafy bez GC, tablice przechwytywane przez reguły i wejście pośrednie na GPU.
- **Operacje** w `1417006`, `9d5c2b4` i `1fc64cc`. Rejestr z pustym `PENDING`, wyjątki według D8 planu. Porównania z torch i różnicami skończonymi obejmują m.in. epsilon i remisy w log-softmaxie, ogony przy ±40, wygładzanie etykiet, sploty grupowe i okna. Test pamięci trafił na puste komórki domknięcia NLL dla wariantu bez maski. Jawne `None` dla maski i licznika wystarczyło, bez zmian asercji. Pięć normalizacji, w tym BatchNorm w treningu i ewaluacji, oraz parametryzacje wagi przez SpectralNorm i WeightNorm. Na GPU także ścieżki z kernelami i bez nich.
- **Modele** w `tests/nn/test_second_order_models.py`. HVP po wejściu i wszystkich parametrach dla MLP z GELU i softplus, Conv2D ze stride 2 → leaky ReLU → LayerNorm → Dense oraz EncoderBlock z dwiema głowami attention. Dla MLP i CNN również gradienty kar średniej z (‖g‖−1)² i ‖g‖² po wszystkich parametrach. Wyniki zgodne z torch na CPU i GTX 1060. K-014 pozostaje otwarte do dalszych sesji i F8.11. Bez nowych K, Q ani Z.

**Pełne kontrole** na Intel Core i5-4460 i GTX 1060, bez poda. Wersja przy każdej kontroli to baza z tabeli + uncommitted changes. Liczby passed, po 0 failed/skipped/xfailed. Ruff 9 bez wzrostu.

| Krok | Baza | Commit po kontroli | CPU | Wolne CPU | GPU bez slow |
|---|---|---|---:|---:|---:|
| Kopia kandydata | `5d65cb4` | `e1f14b7` | 22 204 | 157 | 13 565 |
| 4a | `5d65cb4` | `cfbcc39` | 22 195 | 157 | 13 558 |
| 4b | `cfbcc39` | `1f2b64b` | 22 197 | 157 | 13 560 |
| 4 | `1f2b64b` | `ae32889` | 22 206 | 157 | 13 567 |
| 5 | `ae32889` | `1417006` | 22 325 | 157 | 13 653 |
| 6 | `1417006` | `9d5c2b4` | 22 363 | 157 | 13 684 |
| 7 | `9d5c2b4` | `1fc64cc` | 22 379 | 157 | 13 700 |
| 8 | `1fc64cc` | `6e86681` | 22 384 | 157 | 13 705 |

Dodatkowo na GTX 1060, `1fc64cc + uncommitted changes`, wolny `test_gpu_gradient_finite_differences` 1 passed. Przy tym bezpośrednim wywołaniu pytest ostrzegł o niewykrytej ścieżce CUDA i odmowie zapisu pamięci podręcznej pytest. Obliczenia na CuPy zakończyły się poprawnie.

**Czułość kroków 4 i 8** na CPU, `1fc64cc + uncommitted changes`. Pierwszy przebieg `mutate.py` wykrył 11/12 uszkodzeń. Niezmieniona kopia miała 10 247 passed. Zmiana kształtu z (G, R/G, P) na (R, P) w regule `im2col` mogła zniknąć przy następnym reshape. Dodano sprawdzenie gradientu po ziarnie bezpośrednio wobec `torch.nn.functional.unfold`. Po ponowieniu tej mutacji łącznie 12/12 `detected`.

| Uszkodzenie | Test wykrywający |
|---|---|
| Odłączenie wyniku tanh | `test_gradient_of_gradient[cpu-float32-tanh-matrix]` |
| Pominięcie `_sum_to` | `test_gradient_of_gradient[cpu-float32-multiply-broadcast]` |
| `needed` tylko od liści | `test_only_intermediate_input[cpu]` |
| Powtórzenie hooków aktywacji | `test_repeated_parent_third_order_and_hooks[cpu]` |
| Pozostawienie `_tensor_rules` po odłączeniu | `test_release_both_graphs[cpu]` |
| Zamiana mapy liniowej i sprzężonej | `test_gradient_of_gradient[cpu-float32-sum-default]` |
| Brak projekcji na `x_hat` | `test_normalization[cpu-layer-float32]` |
| Odłączenie `x_hat` | `test_normalization[cpu-layer-float32]` |
| Maska ReLU z `>=` | `test_relu_zero_and_log_softmax_ties[cpu]` |
| Zła oś softmaxu | `test_gradient_of_gradient[cpu-float32-softmax-first-axis]` |
| Pominięcie `split_groups` | `test_grouped_window_seed_gradient[cpu]` |
| Pominięcie poprawki epsilon | `test_gradient_of_gradient[cpu-float32-log_softmax-epsilon]` |

**Pomiary** na Intel Core i5-4460 i GTX 1060. `compare.py` z `E:\Temp\f810_compare.py`, protokół z sesji 1, po 8 procesów na wersję. W każdym wierszu mediany w ms, gwiazdka oznacza `clear`, pozostałe `NOT CLEAR`. Logity, straty, gradienty, wagi po kroku i łańcuch mnożeń bitowo zgodne w obu seriach. Baza i wersja robocza jak w tabeli kontroli. Wiersze „łącznie” porównują z `1bfc102`, bez wpływu na ocenę przyrostu. Przed zapisem kopii kandydata także dwie serie wobec `5d65cb4`, żadnego przekroczenia 3% dla modeli.

| Krok | Urządzenie | Seria | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|---|
| 4a | CPU | 1 | 7,039 → 6,776 (-3,7%) | 8,73 → 8,146 (-6,7%)\* | 5,236 → 4,609 (-12,0%)\* | 4,049 → 3,44 (-15,0%)\* |
| 4a | GTX 1060 | 1 | 5,196 → 5,176 (-0,4%) | 34,97 → 33,41 (-4,5%)\* | 25,51 → 24,42 (-4,3%)\* | 17,55 → 17,23 (-1,8%) |
| 4a | CPU | 2 | 7,118 → 6,828 (-4,1%) | 8,736 → 7,978 (-8,7%)\* | 5,314 → 4,619 (-13,1%)\* | 4,148 → 3,457 (-16,7%)\* |
| 4a | GTX 1060 | 2 | 5,169 → 5,219 (+1,0%) | 33,65 → 33,43 (-0,6%) | 24,88 → 25,31 (+1,7%) | 17,99 → 16,54 (-8,0%)\* |
| 4a łącznie | CPU | 1 | 7,089 → 6,817 (-3,8%) | 8,413 → 8,167 (-2,9%) | 4,981 → 4,609 (-7,5%)\* | 4,044 → 3,429 (-15,2%)\* |
| 4a łącznie | GTX 1060 | 1 | 5,213 → 4,876 (-6,5%)\* | 35,01 → 34,24 (-2,2%) | 24,21 → 24,81 (+2,5%) | 17,09 → 17,18 (+0,5%) |
| 4a łącznie | CPU | 2 | 7,163 → 6,56 (-8,4%) | 8,528 → 8,198 (-3,9%)\* | 4,941 → 4,609 (-6,7%)\* | 4,084 → 3,457 (-15,3%)\* |
| 4a łącznie | GTX 1060 | 2 | 5,183 → 5,219 (+0,7%) | 34,1 → 33,4 (-2,0%) | 25,02 → 23,24 (-7,1%) | 17,57 → 17,14 (-2,5%) |
| 4b | CPU | 1 | 7,012 → 7,215 (+2,9%) | 8,268 → 8,256 (-0,1%) | 4,579 → 4,679 (+2,2%) | 3,47 → 3,431 (-1,1%) |
| 4b | GTX 1060 | 1 | 4,989 → 5,231 (+4,8%) | 33,99 → 33,91 (-0,2%) | 23,57 → 24,07 (+2,1%) | 17,36 → 16,81 (-3,2%) |
| 4b | CPU | 2 | 7,245 → 7,03 (-3,0%) | 8,229 → 8,182 (-0,6%) | 4,667 → 4,619 (-1,0%) | 3,478 → 3,558 (+2,3%)\* |
| 4b | GTX 1060 | 2 | 5,301 → 5,274 (-0,5%) | 34,43 → 33,97 (-1,3%) | 24,1 → 24,25 (+0,6%) | 16,95 → 17,19 (+1,4%) |
| 4 | CPU | 1 | 6,641 → 7,266 (+9,4%) | 8,357 → 8,255 (-1,2%) | 4,756 → 4,707 (-1,0%) | 3,512 → 3,538 (+0,8%) |
| 4 | GTX 1060 | 1 | 5,198 → 5,08 (-2,3%) | 33,53 → 32,93 (-1,8%) | 23,93 → 23,63 (-1,2%) | 16,78 → 16,83 (+0,3%) |
| 4 | CPU | 2 | 7,12 → 7,086 (-0,5%) | 8,27 → 8,301 (+0,4%) | 4,616 → 4,604 (-0,3%) | 3,343 → 3,499 (+4,7%) |
| 4 | GTX 1060 | 2 | 5,266 → 5,116 (-2,9%)\* | 34,03 → 33,5 (-1,6%) | 24,28 → 24,83 (+2,3%) | 16,8 → 16,92 (+0,7%) |
| 5 | CPU | 1 | 7,107 → 6,744 (-5,1%) | 8,376 → 8,304 (-0,9%) | 4,634 → 4,656 (+0,5%) | 3,445 → 3,47 (+0,7%) |
| 5 | GTX 1060 | 1 | 5,35 → 5,306 (-0,8%) | 33,88 → 35,16 (+3,8%)\* | 24,45 → 24,59 (+0,6%) | 18,16 → 18,21 (+0,3%) |
| 5 | CPU | 2 | 6,987 → 6,656 (-4,7%) | 8,359 → 8,238 (-1,4%) | 4,638 → 4,638 (+0,0%) | 3,438 → 3,397 (-1,2%) |
| 5 | GTX 1060 | 2 | 5,312 → 5,188 (-2,3%) | 34,64 → 34,34 (-0,9%) | 24,48 → 24,78 (+1,2%) | 17,1 → 17,54 (+2,5%) |
| 6 | CPU | 1 | 6,763 → 7,019 (+3,8%) | 8,133 → 8,38 (+3,0%) | 4,69 → 4,644 (-1,0%) | 3,551 → 3,491 (-1,7%) |
| 6 | GTX 1060 | 1 | 5,206 → 5,197 (-0,2%) | 33,78 → 35,25 (+4,3%)\* | 25,32 → 24,52 (-3,2%) | 17,29 → 17,07 (-1,3%) |
| 6 | CPU | 2 | 6,893 → 6,851 (-0,6%) | 8,365 → 8,348 (-0,2%) | 4,668 → 4,637 (-0,7%) | 3,53 → 3,473 (-1,6%)\* |
| 6 | GTX 1060 | 2 | 5,2 → 5,218 (+0,3%) | 34,15 → 34,32 (+0,5%) | 24,09 → 25,37 (+5,3%)\* | 17,29 → 17,4 (+0,6%) |
| 7 | CPU | 1 | 7,33 → 6,703 (-8,6%)\* | 8,213 → 8,338 (+1,5%) | 4,621 → 4,676 (+1,2%) | 3,453 → 3,482 (+0,8%) |
| 7 | GTX 1060 | 1 | 5,195 → 5,43 (+4,5%) | 34,73 → 34,77 (+0,1%) | 24,35 → 24,66 (+1,3%) | 17,36 → 17,22 (-0,8%) |
| 7 | CPU | 2 | 6,673 → 6,807 (+2,0%) | 8,286 → 8,248 (-0,5%) | 4,668 → 4,681 (+0,3%) | 3,463 → 3,47 (+0,2%) |
| 7 | GTX 1060 | 2 | 5,171 → 5,424 (+4,9%) | 33,95 → 34,28 (+1,0%) | 24,49 → 25,15 (+2,7%)\* | 17,65 → 17,05 (-3,4%) |
| 8 łącznie | CPU | 1 | 6,948 → 7,133 (+2,7%) | 8,653 → 8,181 (-5,5%)\* | 5,08 → 4,753 (-6,4%)\* | 4,175 → 3,501 (-16,2%)\* |
| 8 łącznie | GTX 1060 | 1 | 5,185 → 5,149 (-0,7%) | 34,81 → 33,82 (-2,8%) | 25,27 → 23,8 (-5,8%) | 18,02 → 17,47 (-3,1%) |
| 8 łącznie | CPU | 2 | 6,694 → 7,304 (+9,1%) | 8,684 → 8,308 (-4,3%)\* | 4,997 → 4,594 (-8,1%)\* | 4,038 → 3,483 (-13,7%)\* |
| 8 łącznie | GTX 1060 | 2 | 5,291 → 5,288 (-0,0%) | 35,22 → 34,49 (-2,0%) | 25,49 → 24,26 (-4,8%) | 17,7 → 17,16 (-3,0%) |

**Wniosek.** Nie ma dwóch zgodnych przekroczeń 3% oznaczonych `clear` dla tego samego modelu i urządzenia. Łącznie M3 i M2 na CPU są szybsze w obu seriach. Dla M1 na CPU +2,7% i +9,1% pozostają nierozstrzygnięte. Kwartyle w ms [6,757, 7,320] → [6,967, 7,354] i [6,572, 7,400] → [6,955, 7,629]. Na GPU wszystkie końcowe porównania są `NOT CLEAR`. W kroku 7 obie mediany M1 na GPU wzrosły o ponad 3%, obie `NOT CLEAR`. W krokach 5 i 6 pojedyncze przekroczenia `clear` nie powtórzyły się w drugiej serii dla danego modelu.

### F8.10 E, sesja 1, stop w kroku 4 (2026-12-30)

**K-1014, Z-314, Q-60.** Plan `docs/plans/F8.10.md` wstrzymany zgodnie z §5. Na CPU dwie zgodne serie M3 przekroczyły 3%. Kandydat kroku 4 pozostaje w drzewie roboczym w pięciu plikach. Commit zatrzymania obejmuje tylko plan i STATUS.md. Nie zaczęto sesji 2.

- Krok 1 (`0eac368`) udostępnia `from lunarlearn.core import autograd` i `autograd.grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=False)`. Jedno przejście dla kilku wyjść, krotka wyników bez zmiany `.grad`, także dla parametrów i wejść pośrednich. Sprawdza zwolnienie grafu przed wyborem ścieżek. Zwykły gradient przechodzi przez checkpoint.
- Krok 2 (`43a1074`) buduje graf gradientu dla operacji elementarnych, kopii, zmian typu i urządzenia. Reguły liczą na tensorach z wyłączonymi hookami aktywacji i rzutowaniem AMP. Brak reguły na wybranej ścieżce daje `NotImplementedError`. Profiler benchmarku przekazuje nowy argument `rules=`.
- Krok 3 (`70e4585`) obejmuje redukcje, normy, macierze i zmiany układu. Dla y = Lx kolejne przebiegi stosują na przemian Lᵀ i L. Testy po rejestrze sprawdzają gradient po operandach i ziarnie wobec torch oraz różnic skończonych.
- **Krok 4 niezacommitowany** (`70e4585 + uncommitted changes`). `backward(grad=None, retain_graph=None, create_graph=False)` zachowuje tablicowe `.grad`. Przy `create_graph=True` sumuje gradienty z grafem w `.grad_tensor`. Czyści je `zero_grad()` lub zwykły backward dopisujący do tego gradientu. `retain_graph=None` dziedziczy `create_graph`, jawne False przy tworzeniu grafu daje ValueError. Testy obejmują HVP na MLP z tanh i MSE, GradientProcessor, SGD i pamięć bez GC. Reguła tanh wyprzedza krok 5 ze względu na wymagania kroku 4. K-014 pozostaje otwarte do dalszych sesji i F8.11. Poziomy modułów bez zmian.

**Kontrole lokalne** na Intel Core i5-4460 i GTX 1060, bez poda. Wszystkie trzy pełne kontrole obejmują `pytest -m "gpu and not slow"`. W tabeli liczby passed, po 0 failed/skipped/xfailed. Ruff 9 bez wzrostu.

| Krok | Wersja przy `check.py full` | CPU | Wolne CPU | GPU |
|---|---|---:|---:|---:|
| 1 | `e5ad1dd + uncommitted changes` | 21 926 | 157 | 13 367 |
| 2 | `0eac368 + uncommitted changes` | 22 017 | 157 | 13 431 |
| 3 | `43a1074 + uncommitted changes` | 22 175 | 157 | 13 538 |

Przed zmianami `check.py quick tests/core --gpu` na `e5ad1dd (clean)` dał 8556 CPU i 9276 GPU. W kroku 1 po poprawce rozpoznawania zwolnionego grafu 8569 CPU i 9280 GPU. W kroku 2 próba `quick --slow` na nowych plikach i profilerze miała 111 CPU i 69 GPU, brak wybranych wolnych CPU w tych plikach. Pełny przebieg obejmował wszystkie wolne CPU.

Kandydat kroku 4, GTX 1060, `70e4585 + uncommitted changes`. `quick` obu nowych plików 270 CPU i 181 GPU. `pytest -m "gpu and slow" tests/core tests/train/test_trainer.py::test_overfit_one_batch` dał 3 passed (tabela różnic skończonych float64, trening z AMP i bez). Po tych przebiegach doszedł jeden test parametryzowany CPU/GPU, sprawdzony na CPU w `mutate.py`. Brak pełnego przebiegu dla kroku 4 z powodu stopu.

**Czułość** na kopiach poza repo, CPU. Pierwsza seria 5/6. Test z wejściem pośrednim i wcześniejszym liściem nie wykrywał pominięcia wejścia pośredniego w `needed`, bo liść sam wyznaczał tę ścieżkę. Po dodaniu testu z samym wejściem pośrednim ponowiono tę mutację, 1/1. Łącznie 6/6 `detected`, niezmieniona kopia `tests/core` 8827 passed.

| Uszkodzenie | Test wykrywający |
|---|---|
| Odłączenie wyniku tanh | `test_gradient_of_gradient[cpu-float32-tanh-matrix]` |
| Pominięcie `_sum_to` | `test_gradient_of_gradient[cpu-float32-multiply-broadcast]` |
| `needed` tylko od wejść będących liśćmi | `test_only_intermediate_input[cpu]` |
| Powtórzenie hooków aktywacji | `test_repeated_parent_third_order_and_hooks[cpu]` |
| Pozostawienie reguł w `_unlink` | `test_release_both_graphs[cpu]` |
| Zamiana mapy liniowej z jej sprzężeniem | `test_gradient_of_gradient[cpu-float32-sum-default]` |

**Pomiary** na i5-4460 i GTX 1060. `python scripts/compare.py 1bfc102 E:\Temp\f810_compare.py --device cpu --device gpu`, dwie serie po 8 procesów na wersję. Wersje robocze kroku 2 i 4 odpowiednio `0eac368 + uncommitted changes` i `70e4585 + uncommitted changes`. Wszystkie logity, straty, gradienty i wagi po aktualizacji oraz wyniki łańcucha zgodne bitowo na obu urządzeniach. Mediany w ms przed → po. Gwiazdka oznacza `clear`, pozostałe `NOT CLEAR`.

| Krok | Sprzęt | Seria | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|---|
| 2 | CPU | 1 | 6,790 → 7,054 | 8,652 → 8,765 | 5,070 → 5,138 | 4,191 → 3,991 |
| 2 | CPU | 2 | 7,161 → 7,404 | 8,836 → 8,895 | 5,090 → 5,209 | 4,153 → 4,184 |
| 2 | GTX 1060 | 1 | 5,489 → 5,373 | 34,95 → 36,31 | 25,75 → 25,75 | 18,55 → 18,46 |
| 2 | GTX 1060 | 2 | 5,659 → 5,470 | 35,71 → 35,38 | 26,13 → 25,25\* | 18,68 → 18,30 |
| 4 | CPU | 1 | 6,951 → 6,898 | 8,629 → 8,769 | **4,991 → 5,195 (+4,1%)**\* | 4,013 → 4,099 |
| 4 | CPU | 2 | 6,876 → 6,755 | 8,667 → 8,729 | **5,001 → 5,250 (+5,0%)**\* | 4,072 → 4,115 |
| 4 | GTX 1060 | 1 | 5,398 → 5,258 | 35,08 → 34,45 | 25,37 → 25,26 | 18,29 → 18,23 |
| 4 | GTX 1060 | 2 | 5,330 → 5,087\* | 34,61 → 35,69 | 25,61 → 25,60 | 18,10 → 17,87 |

Protokół do powtórzenia w rewizji P. Kolejność M1, M2, M3, łańcuch. Float32, bez AMP, `scripts.benchmark.MODELS`, kształty `quick`, `model.train()`, po jednej partii z `data(sizes, 1, "text")`, wejście M3 nadpisane różnymi tokenami 0–31 (2×16). Jeden forward do inicjalizacji, kopia wag. Każdy pomiar od przywrócenia wag, wyczyszczenia stanu Adama i wyzerowania `opt.t`, potem forward, `zero_grad`, CrossEntropy, backward, step. Łańcuch ma dwa liście 4×4 z wartościami 1,001 i 0,999, 100 mnożeń przez drugi liść, sumę i backward. Próbę wstępną bez odtwarzania wag odrzucono, bo kolejne wywołania tego samego modelu dawały różne wyniki. Po kroku 2 nie było dwóch zgodnych przekroczeń `clear`. W kroku 4 oba przekroczenia M3 na CPU spełniają §5. Przyczyna nierozstrzygnięta.

### Przegląd F8.10-C, sesja 1, kroki 1–3 (2026-12-30)

Claude Code, zakres `0eac368`, `43a1074`, `70e4585` (autor Codex). Intel Core i5-4460 i GTX 1060, bez poda. Kroku 4 nie przeglądano jako gotowego, bo nie ma commita. **Matematyka reguł jest poprawna. Jedna poważna uwaga dotyczy czasu (K-1014), dwie drobne błędów na brzegu (K-1015, K-1016).**

- **K-1014 powstaje w kroku 3, nie w kroku 4.** Zacommitowany `70e4585` przekracza próg 3% z §5 planu: M3 na CPU +9,4% i +8,4%, dwa razy `clear`. Krok 3 zapisano bez pomiaru. Tabela niżej.
- **Losowe grafy.** 600 na CPU i 50 na GTX 1060, float64, 50 operacji i złożeń (na GPU 49), po 4–8 kroków z broadcastem. Pierwszy i drugi rząd oraz (co trzeci graf) trzeci wobec torch: błąd względny najwyżej 2e-14. HVP wobec różnic skończonych gradientu: najwyżej 6e-6. Zero niezgodności.
- **Wszystkie przypadki rejestru** z zakresu (245 na CPU i tyle samo na GPU, tabela autora bierze zwykle po jednym na operację). Niezgodne tylko trzy rodzaje, wszystkie wyjaśnione: `norm` rzędu 3 i ujemnego (planowany błąd), `norm` z epsilon dla wiersza zer i `power` w zerze, gdzie torch daje NaN, a biblioteka granicę.
- **Zwykły backward** bitowo równy `1bfc102` na CPU i GTX 1060 (M1, M2, M3, 100 mnożeń, dwie serie).
- **Brak reguły** (relu, `checkpoint`, własny `unary_op`, `norm` rzędu 3) daje `NotImplementedError` z nazwą, tylko na drodze do wejścia. Bez cichego zera.
- **Pamięć bez `gc`.** Po backwardzie z karą i po porzuceniu grafu gradientu znikają wszystkie węzły pośrednie.
- **Zakres.** Zgodny z planem. Zmiana w `scripts/benchmark.py` i wcześniejsza obsługa hooków są w §7. Istniejące testy bez zmian. Opisy commitów poprawne.
- **Dla F8.12.** `norm(eps=0)` w wierszu samych zer ma drugą pochodną policzoną jak dla r = 1 (torch: NaN). Domyślne `eps=1e-8` nie ma tego problemu.
- **Czułość.** 39 uszkodzeń na testach autora: 26 detected. Z 13 pozostałych 10 wykrywa nowy plik `tests/core/test_second_order_graphs.py`, 2 (`needed` bez wejść pośrednich, `_unlink` bez reguł) testy kandydata kroku 4 (sprawdzone na drzewie roboczym), a brak `_suspend_casting()` w regułach czeka na testy AMP z kroku 9.

`compare.py 1bfc102 ...`, i5-4460, po 8 procesów na wersję, przypadki autora. Mediany w ms, gwiazdka oznacza `clear`. Maszyna była ok. 9% wolniejsza niż w pomiarach autora, więc porównuj tylko w obrębie wiersza.

| Wersja | Sprzęt | Seria | M1 | M2 | M3 | 100 mnożeń |
|---|---|---|---|---|---|---|
| `70e4585` | CPU | 1 | 7,669 → 8,019 | 9,401 → 9,704 | **5,451 → 5,962 (+9,4%)**\* | 4,497 → 4,436 |
| `70e4585` | CPU | 2 | 8,376 → 7,904 | 9,340 → 9,685 | **5,466 → 5,928 (+8,4%)**\* | 4,523 → 4,608\* |
| `70e4585` | GTX 1060 | 1 | 5,706 → 5,795 | 37,90 → 36,79 | 26,78 → 27,21 | 19,04 → 19,34 |
| `70e4585` | GTX 1060 | 2 | 5,674 → 5,708 | 37,26 → 36,61 | 27,11 → 26,49 | 18,63 → 19,31 |
| prototyp | CPU | 1 | 7,843 → 7,230\* | 9,104 → 9,391 | **5,411 → 5,798 (+7,2%)**\* | 4,437 → 4,618 |
| prototyp | CPU | 2 | 7,440 → 7,370 | 9,181 → 9,216 | **5,366 → 5,694 (+6,1%)**\* | 4,458 → 4,405 |

Prototyp (poza repo, testy drugiego rzędu przechodzą): `_linear_rule` zwraca jedną funkcję, a `adjoint` i regułę tworzy dopiero przebieg z `create_graph=True`. **To za mało**, bo na każdy węzeł zostają jeszcze `forward`, funkcja opóźniająca i krotka reguł.

Podział M3 na CPU, jedna seria, wszystkie różnice `NOT CLEAR`, więc to tylko wskazówka: krok 2 wobec `1bfc102` forward ze stratą +2,5%, z backwardem −0,5%. Krok 3 wobec kroku 2 forward ze stratą 3,134 → 3,287 ms (+0,15 ms), z backwardem 4,818 → 5,073 ms (+0,26 ms), a z wyłączonym `gc` +0,09 ms. Część kosztu może więc pochodzić z częstszych przebiegów `gc` przy większej liczbie obiektów.

### Przegląd F8.7-C, sesje 2 (kroki 5–6) i 3 (kroki 7–9) (2026-12-30)

Claude Code, D-271. Zakres: `da8db22`, `79ef0e0`, `b800969`, `360c9a3`, `530f2a9`, `ac0e801`, autor Codex. Intel Core i5-4460 i GTX 1060, bez poda. Poważnych uwag brak.

**Sesja 2, normalizacja**
- **Kernel wobec wersji podstawowej.** 6000 losowych wywołań `_affine_normalize` z backwardem: 1–4 osie, także puste, float16, float32 i float64, różne osie i układy pamięci, NaN, ±inf, wartości bardzo duże i małe, stałe grupy. Kernel użyty w 2388. Wersja podstawowa poza zakresem kernela bitowo ta sama, wzorce wartości nieskończonych identyczne.
  28 różnic ponad tolerancję, tylko w gradiencie wejścia float32. Największa w każdej grupie przypadków wystąpiła przy epsilon 1e-12 i niemal stałych albo bardzo małych danych. Tam wobec wzoru w float64 obie wersje mają błąd tego samego rzędu.
- **Decyzje D-270, Z-311 i K-1011** wdrożone zgodnie z planem. BatchNorm, krotki osi, puste tablice i grupy z jedną wartością idą wersją podstawową w obu kierunkach, a backward używa wyboru z forwardu.
- **K-1013 (drobne).** `epsilon` warstwy podmieniony na tablicę CuPy zgłasza błąd z kernelem, a bez niego działa. Ten sam wzorzec co K-1003. Propozycja Z-313.
- **Czułość.** 14 uszkodzeń, testy autora wykryły 11. Niewykryte: brak sprawdzenia typu parametrów, błędna zwracana wariancja, fabryka bez `cache`.

**Sesja 3, okna i grupy**
- **col2im wobec wersji podstawowej.** 4000 losowych przypadków, jądra 1–7, kroki 1–5, dylatacje 1–3, float16, float32 i float64, puste osie, NaN, ±inf i przepełnienie float16. Kernel użyty w 3809. Wszystko bitowo zgodne, także komunikaty błędów. Splot transponowany i grupowy z AMP i bez też bitowo zgodne.
- **Z-278.** Test autora wykrywa dodatkową kopię kolumn. Odrzucenie im2col zgodne z D9, źródło kandydata jest w §7 planu.
- **Czułość.** 16 uszkodzeń, testy autora wykryły 12. Niewykryte: dylatacja kolumn wzięta z wierszy, brak sprawdzenia liczby kolumn (kernel czytałby wtedy poza tablicą), fabryka bez `cache`. Czwarte, pominięcie `dispatch_amp` w splocie grupowym, jest równoważne, bo wejście z `ops.pad` ma już float16.

**Wspólne**
- **Przełącznik.** Wyłączony daje bitowo wyniki i gradienty z `5684988` (11 warstw, float32 bez AMP i z AMP, float64, CPU i GPU). Import, forward i backward bez CuPy działają. Import i `use_gpu()` nie budują żadnego kernela.
- **Zakres i pomiary autora.** Zmiany mieszczą się w planie, odstępstwa są w §7, publiczne API bez zmian, opisy commitów poprawne. W każdej tabeli off i on pochodzą z tej samej karty i hosta. Nie znaleziono łatwego zysku w zakresie.
- **Dopisane testy** (`tests/core/backend/test_kernels.py`, 11 przypadków GPU): `test_kernels_are_built_once`, `test_normalization_mixed_dtypes_use_reference_path`, `test_normalization_returns_population_statistics`, `test_fold_uses_each_axis_setting`, `test_fold_rejects_a_wrong_column_count`. Wykrywają wszystkie sześć nierównoważnych uszkodzeń.

**A/B na GTX 1060**, i5-4460, `ac0e801 + uncommitted changes` (tylko testy), 03:30–03:36 UTC. Pięć par osobnych procesów off → on, każdy model i tryb AMP osobno. Q1/mediana/Q3 z median procesów w ms. Przedziały rozłączne i żaden krok nie zwolnił, więc bez drugiej serii.

| Krok | off | on | Zmiana |
|---|---|---|---|
| M2 | 84,47/85,27/85,85 | 74,80/75,24/76,74 | −11,8% |
| M2 AMP | 96,51/98,63/98,82 | 88,40/90,67/92,55 | −8,1% |
| M3 | 143,26/146,34/151,79 | 117,77/118,04/119,95 | −19,3% |
| M3 AMP | 177,42/178,90/182,21 | 146,66/151,78/151,97 | −15,2% |

Czasy off są wyższe niż w przeglądzie kroku 4a (M2 68,50, M3 118,25 ms). To nie regresja biblioteki: naprzemienny pomiar `82ea9b4` i `ac0e801` bez AMP (4 procesy na wersję, 20 kroków) daje off M2 80,34 i 80,34, M3 139,09 i 140,14 ms.
Z kernelami M2 72,32 → 73,73 ms (+1,9%, zakresy procesów się nakładają), M3 117,35 → 115,95 ms (−1,2%). **Na GTX 1060 sesje 2 i 3 nie dają więc mierzalnego zysku całego kroku**, widoczny zysk pochodzi z Adama. O pozostawieniu kerneli decyduje RTX 4090 (D9), a próg 3% nie jest przekroczony.

`compare.py 82ea9b4 HEAD`, GTX 1060, jedna seria po 5 procesów: LayerNorm 64×128×128 z backwardem 1,906 → 1,239 ms (−35,0%, `clear`). Depthwise 7×7 8×96×28×28 z backwardem 16,18 → 13,69 ms, col2im 128×32 jądro 3 1,215 → 1,242 ms i 8×96 jądro 7 3,527 → 3,120 ms, wszystkie trzy NOT CLEAR. Splot i col2im bitowo równe.

### F8.7 E, sesja 3 — kroki 7–9 (2026-12-30)

**Krok 7, Z-278** (`360c9a3`). Grupy są widokiem świeżych kolumn wewnątrz węzła im2col. Backward przywraca dwa wymiary, profiler nadal obejmuje `_im2col_impl`. Bez zmian API i polityki AMP. Tabela `test_conv_matches_torch` już sprawdza wyniki oraz gradienty dla G = 1, 2 i C w 1D–3D.

GTX 1060, Intel Core i5-4460, `ed7d616` → `ed7d616 + uncommitted changes`. Depthwise 4×96×28×28, 7×7, padding 3, float32. Osobna pula CuPy od wejścia w forward, szczyt z `MemoryHook.malloc_postprocess`. Po forwardzie 125 849 088 → 66 842 112 B, szczyt razem z backwardem 189 630 976 → 130 624 000 B. Różnica to dokładnie jedna macierz kolumn (59 006 976 B). Nowy test nie przechodził przed poprawką. Quick ConvND 106 CPU + 1 slow + 22 GPU passed. `compare.py HEAD` CPU i GPU oraz `compare.py 5684988` GPU z wyłączonymi kernelami, bitowo równe wyniki i gradienty wejścia, wag oraz biasu w 1D, 2D i 3D.

**Wszystkie poniższe A/B** na wolnej RTX 4090, RunPod `viswpdg8g4zf9r`, AMD Ryzen 9 9950X, `nproc 13`, CuPy 14.3.0. Dwie serie po pięć par procesów off → on. Tabele zawierają Q1/medianę/Q3 w ms z median procesów i procent skrócenia. Sufiks 0 oznacza bez AMP, 1 z AMP, f forward, b backward, s krok. Dane w `/workspace/tmp/f87/` w katalogach o nazwach zadań bez prefiksu F8.7-.

`F8.7-split3b`, 02:35:23–02:37:00 UTC, `ed7d616 + uncommitted changes`. W pomiarze off skrypt odtwarza poprzedni Tensor.reshape po im2col, on używa D12. Sama zmiana D12 działa niezależnie od flagi. Depthwise 8×96×28×28, jądra 3 i 7. Pierwszą próbę split3 (02:33:58–02:34:08 UTC) przerwał odczyt nieobecnej sekcji models w JSON samych operacji.

| Przypadek | Seria 1 | Seria 2 |
|---|---|---|
| depth3-0f | 0.1988/0.1988/0.1997 → 0.1885/0.1889/0.1929 (4.98%) | 0.1988/0.2006/0.2012 → 0.1892/0.19/0.1942 (5.28%) |
| depth3-0b | 0.1877/0.1879/0.1879 → 0.1854/0.1866/0.1882 (0.69%) | 0.1878/0.1885/0.1906 → 0.1845/0.1846/0.1913 (2.07%) |
| depth7-0f | 0.6718/0.6736/0.6757 → 0.4084/0.4126/0.4164 (38.75%) | 0.6711/0.6737/0.6738 → 0.412/0.4127/0.4176 (38.74%) |
| depth7-0b | 0.5539/0.5551/0.5554 → 0.5579/0.559/0.5599 (-0.7%) | 0.5546/0.5554/0.5568 → 0.5566/0.5568/0.5572 (-0.25%) |
| depth3-1f | 0.215/0.2155/0.2161 → 0.2083/0.2084/0.2109 (3.29%) | 0.2159/0.2162/0.2164 → 0.2088/0.211/0.2121 (2.41%) |
| depth3-1b | 0.2084/0.2087/0.2089 → 0.2025/0.2043/0.2062 (2.11%) | 0.2076/0.2081/0.2083 → 0.205/0.2056/0.2074 (1.2%) |
| depth7-1f | 0.5217/0.5248/0.5256 → 0.3914/0.3923/0.3923 (25.25%) | 0.523/0.5237/0.5237 → 0.3937/0.3942/0.3975 (24.73%) |
| depth7-1b | 0.4238/0.4262/0.4267 → 0.4196/0.4239/0.4247 (0.54%) | 0.4215/0.4237/0.4242 → 0.421/0.4222/0.4268 (0.35%) |

**Krok 8, D9**. `F8.7-windows3`, 02:39:30–02:41:08 UTC, `360c9a3 + uncommitted changes` z oboma kandydatami. Do `--ops conv2d_im2col` dołączono bezpośrednio `ops.im2col` i jego backward (col2im). Nazwa winCkKhH opisuje kanały, jądro i bok po paddingu. Pierwsze trzy przypadki to M2, N=128, ostatnie dwa depthwise, N=8. **col2im** skraca czas o ponad 20% na każdym kształcie w obu seriach, kwartyle rozłączne. **im2col** nie osiąga progu na większości kształtów i wydłuża czas dla drugiego splotu M2. Zostają wycinki, źródło kandydata w planie §7 dla kroku 15.

| Przypadek | Seria 1 | Seria 2 |
|---|---|---|
| win3k3h34-0f | 0.0677/0.0677/0.0682 → 0.0631/0.0632/0.0633 (6.65%) | 0.0674/0.0678/0.0679 → 0.063/0.0631/0.0632 (6.93%) |
| win3k3h34-0b | 0.0829/0.0832/0.084 → 0.0427/0.0428/0.0428 (48.56%) | 0.0829/0.0851/0.0853 → 0.0428/0.0429/0.0429 (49.59%) |
| win32k3h18-0f | 0.1303/0.1305/0.1314 → 0.1377/0.1381/0.1382 (-5.82%) | 0.1307/0.1309/0.131 → 0.1376/0.1378/0.1379 (-5.27%) |
| win32k3h18-0b | 0.1008/0.1026/0.1029 → 0.0768/0.0769/0.0773 (25.05%) | 0.1023/0.1033/0.1034 → 0.0769/0.077/0.0772 (25.46%) |
| win96k3h6-0f | 0.0614/0.0614/0.062 → 0.0401/0.0403/0.0404 (34.36%) | 0.0606/0.0615/0.0619 → 0.0402/0.0402/0.0403 (34.63%) |
| win96k3h6-0b | 0.0797/0.0802/0.0802 → 0.0393/0.0396/0.0398 (50.62%) | 0.0806/0.0807/0.0811 → 0.0397/0.0397/0.0398 (50.81%) |
| win96k3h30-0f | 0.0628/0.0628/0.0632 → 0.0501/0.0506/0.0506 (19.43%) | 0.0627/0.0631/0.0631 → 0.0504/0.0506/0.0507 (19.81%) |
| win96k3h30-0b | 0.0821/0.0827/0.083 → 0.0481/0.0487/0.0489 (41.11%) | 0.083/0.0843/0.0844 → 0.0488/0.0489/0.049 (41.99%) |
| win96k7h34-0f | 0.2469/0.2474/0.2482 → 0.2005/0.2006/0.2007 (18.92%) | 0.2469/0.2474/0.2479 → 0.1999/0.2007/0.2008 (18.88%) |
| win96k7h34-0b | 0.3106/0.3106/0.3115 → 0.209/0.2093/0.2098 (32.61%) | 0.3091/0.3098/0.3119 → 0.2091/0.2093/0.2096 (32.44%) |
| win3k3h34-1f | 0.0734/0.0734/0.0738 → 0.0691/0.0692/0.0693 (5.72%) | 0.0735/0.0736/0.0737 → 0.069/0.069/0.0691 (6.25%) |
| win3k3h34-1b | 0.0881/0.0885/0.0889 → 0.0469/0.047/0.0474 (46.89%) | 0.0875/0.0889/0.0891 → 0.0467/0.0471/0.0473 (47.02%) |
| win32k3h18-1f | 0.1286/0.1286/0.1286 → 0.1297/0.1299/0.13 (-1.01%) | 0.1284/0.1286/0.129 → 0.1296/0.1298/0.1298 (-0.93%) |
| win32k3h18-1b | 0.1075/0.1087/0.1091 → 0.0842/0.0843/0.0843 (22.45%) | 0.1073/0.1076/0.1094 → 0.084/0.084/0.0842 (21.93%) |
| win96k3h6-1f | 0.0686/0.0697/0.0702 → 0.0475/0.0476/0.0478 (31.71%) | 0.0685/0.0686/0.0692 → 0.0475/0.0477/0.0478 (30.47%) |
| win96k3h6-1b | 0.0861/0.0867/0.0871 → 0.0434/0.0437/0.0439 (49.6%) | 0.0862/0.0864/0.0865 → 0.0436/0.0436/0.0437 (49.54%) |
| win96k3h30-1f | 0.071/0.0712/0.0714 → 0.0583/0.0584/0.0587 (17.98%) | 0.0704/0.071/0.0716 → 0.0585/0.0586/0.0589 (17.46%) |
| win96k3h30-1b | 0.0901/0.0906/0.0909 → 0.0532/0.0533/0.0535 (41.17%) | 0.0893/0.09/0.0906 → 0.0535/0.0535/0.0536 (40.56%) |
| win96k7h34-1f | 0.2524/0.2524/0.2524 → 0.2003/0.201/0.2017 (20.36%) | 0.2509/0.252/0.2522 → 0.2007/0.2012/0.2018 (20.16%) |
| win96k7h34-1b | 0.3061/0.3063/0.3079 → 0.1291/0.1299/0.1299 (57.59%) | 0.3014/0.3029/0.3031 → 0.1296/0.1299/0.1302 (57.11%) |

**Ostateczny zestaw** (`530f2a9`). RTX 4090, Ryzen 9 9950X, `nproc 13`, `360c9a3 + uncommitted changes`, `F8.7-fold3` 02:43:16–03:02:45 UTC. Każdy model i tryb AMP w osobnym procesie (K-1012). Modele obrazowe 224×224, partie ResNet-18 32, MobileNetV2 16 i ConvNeXt-T 8. Wiersze win mierzą sam backward im2col, pozostałe pełny krok ze wszystkimi kernelami off → on. Żaden M2 ani M3 nie zwolnił. Na całych splotach `--ops conv2d_im2col` zysk jest mniejszy niż na samym składaniu okien, bo pozostają mnożenie macierzy i zmiany układu danych.

| Przypadek | Seria 1 | Seria 2 |
|---|---|---|
| win3k3h34-0b | 0.0821/0.084/0.0842 → 0.0433/0.0434/0.0436 (48.33%) | 0.084/0.0846/0.0851 → 0.0431/0.0432/0.0432 (48.94%) |
| win32k3h18-0b | 0.1028/0.103/0.1031 → 0.0772/0.0777/0.0777 (24.56%) | 0.101/0.1027/0.1028 → 0.0774/0.0775/0.0775 (24.54%) |
| win96k3h6-0b | 0.0808/0.0808/0.0814 → 0.0402/0.0402/0.0403 (50.25%) | 0.0799/0.08/0.0822 → 0.0403/0.0403/0.0403 (49.62%) |
| win96k3h30-0b | 0.0825/0.0826/0.0835 → 0.049/0.0496/0.0498 (39.95%) | 0.0832/0.0833/0.0846 → 0.0492/0.0493/0.0494 (40.82%) |
| win96k7h34-0b | 0.3097/0.3104/0.3109 → 0.21/0.2103/0.2107 (32.25%) | 0.3095/0.3098/0.3111 → 0.2099/0.2099/0.2101 (32.25%) |
| win3k3h34-1b | 0.0885/0.0885/0.0889 → 0.0472/0.0473/0.0478 (46.55%) | 0.0879/0.088/0.0882 → 0.0474/0.0475/0.0477 (46.02%) |
| win32k3h18-1b | 0.109/0.1096/0.1097 → 0.0846/0.0848/0.0851 (22.63%) | 0.1078/0.1093/0.1099 → 0.0846/0.0847/0.0848 (22.51%) |
| win96k3h6-1b | 0.087/0.0872/0.0876 → 0.0442/0.0444/0.0446 (49.08%) | 0.0873/0.0874/0.0877 → 0.0441/0.0444/0.0445 (49.2%) |
| win96k3h30-1b | 0.0897/0.0899/0.0901 → 0.0542/0.0542/0.0545 (39.71%) | 0.0887/0.0887/0.0894 → 0.054/0.054/0.0542 (39.12%) |
| win96k7h34-1b | 0.3051/0.306/0.3079 → 0.1302/0.1305/0.1305 (57.35%) | 0.3038/0.3042/0.3054 → 0.1302/0.1303/0.1303 (57.17%) |
| m2-0s | 6.889/6.897/6.9311 → 5.7598/5.7811/5.8082 (16.18%) | 6.873/6.8816/6.9095 → 5.7673/5.7789/5.7802 (16.02%) |
| m2-1s | 7.6986/7.7008/7.7075 → 6.5618/6.5629/6.5905 (14.78%) | 7.7076/7.7223/7.7241 → 6.5885/6.5955/6.598 (14.59%) |
| m3-0s | 12.9928/13.034/13.0386 → 10.3497/10.3749/10.4041 (20.4%) | 13.0279/13.0557/13.1252 → 10.3378/10.3807/10.4226 (20.49%) |
| m3-1s | 15.3837/15.4651/15.6052 → 12.7683/12.7873/12.8619 (17.32%) | 15.4463/15.4589/15.5137 → 12.7839/12.8602/12.862 (16.81%) |
| ResNet18-0s | 48.4292/48.4428/48.4618 → 44.916/44.9192/44.9262 (7.27%) | 48.4103/48.4337/48.439 → 44.9107/44.9309/44.9311 (7.23%) |
| ResNet18-1s | 44.907/44.9324/44.9713 → 41.2752/41.3274/41.3313 (8.02%) | 44.8914/44.908/44.9619 → 41.2891/41.2929/41.2983 (8.05%) |
| MobileNetV2-0s | 52.2606/52.4/52.4586 → 44.0772/44.1055/44.2355 (15.83%) | 52.2678/52.4173/52.5188 → 44.0153/44.1412/44.1505 (15.79%) |
| MobileNetV2-1s | 55.7001/55.7007/55.7601 → 47.4513/47.5285/47.5595 (14.67%) | 55.7977/55.8351/55.8852 → 47.456/47.4983/47.5912 (14.93%) |
| ConvNeXtTiny-0s | 70.0929/70.0979/70.0999 → 59.9626/59.9733/59.9776 (14.44%) | 70.1821/70.1968/70.3121 → 59.9767/60.03/60.0553 (14.48%) |
| ConvNeXtTiny-1s | 65.1604/65.1893/65.1927 → 53.6514/53.6572/53.706 (17.69%) | 65.0241/65.0961/65.1497 → 53.7544/53.833/54.2184 (17.3%) |

Profil M2 `F8.7-fold3prof` po A/B, 03:02:58–03:03:40 UTC. RTX 4090, Ryzen 9 9950X, `nproc 13`, `360c9a3 + uncommitted changes`. Nsight Systems i `--profile m2 --nvtx`, po 30 kroków. Bez AMP off → on na krok 928 → 599 uruchomień, suma czasów kerneli 4,333 → 4,000 ms, kategoria im2col/col2im na hoście 1,154 → 0,834 ms. Z AMP 1055 → 726, 4,276 → 4,091 ms i 1,180 → 0,824 ms.

**Weryfikacja lokalna**, GTX 1060, Intel Core i5-4460, `360c9a3 + uncommitted changes`. Pierwszy quick samego pliku GPU miał 120 passed i pusty wybór CPU (kod 1). Quick `tests/core tests/nn/layers --gpu --slow` z oboma kandydatami 9777 + 16 CPU, 9626 GPU. Po odrzuceniu im2col i dodaniu testu kolejności akumulacji 9777 + 16 CPU, 9628 GPU, 0 failed/skipped/xfailed. Ruff 9 bez zmian. `compare.py 5684988 --device gpu` z wyłączonymi kernelami, bitowo równe okna z dylatacją i sploty 1D–3D z gradientami. `mutate.py --gpu` wykrył 6/6. `test_window_grid[2-float16]` wykrył zamianę kroków osi, dopuszczenie w = OW (z zawinięciem dla bezpieczeństwa odczytu), pominięcie dylatacji, zaokrąglanie sumy po każdym dodaniu do float16 i przesunięcie indeksu próbki. `test_depthwise_graph_keeps_one_column_buffer` wykrył dodatkową kopię w grafie.

**Krok 9, D-259**. `530f2a9 (clean)`. Lokalnie Intel Core i5-4460, `check.py quick tests --slow -n 4`, 21 913 szybkich i 157 wolnych CPU passed, 422 s. Ruff 9 bez zmian. RunPod `viswpdg8g4zf9r`, RTX 4090, Ryzen 9 9950X, `nproc 13`, `F8.7-s3verify`, domyślne przykłady z `--device gpu`, kernele włączone.

| Przebieg | UTC | Wynik |
|---|---|---|
| M2 | 03:04:32–03:05:01 | accuracy 82,23%, strata 0,564343 |
| M2 z AMP | 03:05:01–03:05:27 | accuracy 82,17%, strata 0,579756 |
| M3 | 03:05:27–03:05:54 | strata walidacyjna 1,523123 |
| M3 z AMP | 03:05:54–03:06:26 | strata walidacyjna 1,533733 |
| `pytest -m gpu -q` | 03:06:26–03:09:44 | 13 372 passed, 22 092 deselected, 71 ostrzeżeń, 192,27 s |

Progi M2 ≥70% i M3 ≤1,9 spełnione w obu trybach. CPU i GPU 0 failed/skipped/xfailed. Bez nowych K, Z i Q, poziomy modułów bez zmian. Wszystkie zadania zakończone, pod RUNNING pozostawiony właścicielowi (D-090). Pełne testy GPU i A/B na GTX 1060 oraz lokalny `check.py full --sequential` czekają na F8.7-C (D-259, D-271). Plan w realizacji, następna sesja E to 4, kroki 10–13.

### F8.7 E, sesja 2 — krok 6 (2026-12-30)

Codex. Krok 5 w `79ef0e0`. Na tym samym kodzie `79ef0e0 (clean)` lokalnie i na podzie wykonano podział D-259. Intel Core i5-4460, `check.py quick tests --slow -n 4`, 21 913 szybkich i 157 wolnych CPU passed, 0 failed/skipped/xfailed, 356 s. Ruff 9 bez zmian.

RunPod `viswpdg8g4zf9r`, RTX 4090, Ryzen 9 9950X, `nproc 13`, `F8.7-s2verify`. Domyślne argumenty przykładów z `--device gpu`, kernele włączone.

| Przebieg | UTC | Wynik |
|---|---|---|
| M2, 8 epok | 02:16:57–02:17:26 | accuracy 82,23%, strata 0,564343 |
| M2 z AMP | 02:17:26–02:17:53 | accuracy 82,17%, strata 0,579756 |
| M3, 2000 kroków | 02:17:53–02:18:22 | strata walidacyjna 1,514775 |
| M3 z AMP | 02:18:22–02:18:54 | strata walidacyjna 1,525476 |
| `pytest -m gpu -q` | 02:18:54–02:22:36 | 13 349 passed, 0 failed/skipped/xfailed, 22 092 deselected, 71 ostrzeżeń, 213,91 s |

Progi M2 ≥70% i M3 ≤1,9 spełnione w obu trybach. Wszystkie trzy zadania sesji zakończone kodem 0. Pod pozostawiony właścicielowi (D-090). Bez nowych K, Z i Q. Pełna kontrola lokalna `check.py full --sequential` z testami GPU oraz A/B na GTX 1060 czekają na F8.7-C. Plan w realizacji, sesja 3 nierozpoczęta.

### F8.7 E, sesja 2 po rewizji — krok 5 (2026-12-30)

Codex, rewizja `da8db22`, D-270. Wybór w forwardzie obejmuje tylko niepuste wejścia ze statystykami liczonymi po ostatniej osi podanej jako liczba i rozmiarem grupy >1. Backward korzysta z zapisanego wyboru także po zmianie przełącznika. Wariancja pochodzi z sumy kwadratów odchyleń od średniej. Wstecz jedna redukcja zespolona sumuje g oraz g·x_hat. BatchNorm w obu trybach korzysta z wersji podstawowej. Publiczne API bez zmian.

- GTX 1060, i5-4460, `da8db22 + uncommitted changes`. Przed zmianą 9 czerwonych przypadków GPU, w tym 4 z niezerowym gradientem grup jednostkowych. Po zmianie `quick` backend, warstwy i bloki rezydualne 1534 CPU, 16 wolnych CPU i 505 GPU passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. Przy wyłączonych kernelach `compare.py 5684988` potwierdził bitowo wyjścia i gradienty wejścia, W i b dla LayerNorm 16×128×128 oraz BatchNorm2D 32×48×16×16.
- `mutate.py --gpu` wykrył 6/6. `test_affine_normalization[last-shape0-float32]` wykrył dzielnik n−1, zamianę części zespolonych, brak projekcji i epsilon poza pierwiastkiem. Wariant `tuple-shape1-float32` wykrył usunięcie ograniczenia osi. `test_normalization_switch[singleton]` wykrył brak ograniczenia rozmiaru grupy. Losowy test `test_singleton_input_gradient` wymaga dokładnego zera w float32 i float64.

**A/B** na wolnej RTX 4090, RunPod `viswpdg8g4zf9r`, AMD Ryzen 9 9950X, `nproc 13`, CuPy 14.3.0, `da8db22 + uncommitted changes`. `F8.7-norm2` 02:01:43–02:14:21 UTC. Nowa baza off na tym samym hoście. Dwie serie po pięć par procesów off → on, każdy model i tryb AMP osobno (K-1012). Wariant skryptu `/workspace/tmp/f87/norm-ab.py`, dane w `norm2/`. ResNet-18 z partią 32 na 224×224. Q1/mediana/Q3 w ms z median procesów. F oznacza forward, B backward.

| Pomiar | 1 off | 1 on | 2 off | 2 on | Skrócenie (%) |
|---|---|---|---|---|---|
| 64x128x128 F | 0,0882/0,0883/0,0887 | 0,0614/0,0614/0,0616 | 0,0883/0,089/0,0899 | 0,0616/0,0621/0,0626 | 30,46 / 30,22 |
| 64x128x128 B | 0,1078/0,1095/0,1097 | 0,0813/0,0814/0,0816 | 0,11/0,1101/0,1107 | 0,0821/0,0823/0,0826 | 25,66 / 25,25 |
| 8192x512 F | 0,1516/0,1522/0,1525 | 0,0871/0,0871/0,0887 | 0,1512/0,1516/0,1526 | 0,0879/0,0881/0,0884 | 42,77 / 41,89 |
| 8192x512 B | 0,3063/0,3071/0,3076 | 0,2402/0,2402/0,2402 | 0,3048/0,3049/0,3065 | 0,2398/0,24/0,2402 | 21,78 / 21,29 |
| 64x128x128 AMP F | 0,0947/0,0954/0,0966 | 0,07/0,0701/0,0704 | 0,0947/0,0951/0,096 | 0,0703/0,0706/0,071 | 26,52 / 25,76 |
| 64x128x128 AMP B | 0,1109/0,1111/0,1114 | 0,0843/0,0844/0,0852 | 0,1095/0,1097/0,1114 | 0,0846/0,0849/0,0853 | 24,03 / 22,61 |
| 8192x512 AMP F | 0,1513/0,1522/0,1523 | 0,0905/0,0906/0,0909 | 0,1517/0,1519/0,1521 | 0,0907/0,0916/0,0918 | 40,47 / 39,70 |
| 8192x512 AMP B | 0,306/0,3069/0,3072 | 0,2395/0,24/0,2402 | 0,3056/0,306/0,3075 | 0,2398/0,2399/0,2402 | 21,80 / 21,60 |
| M2 | 6,8722/6,8993/6,9037 | 5,8775/5,8965/5,9565 | 6,889/6,9198/6,9247 | 5,9051/5,9164/5,9237 | 14,53 / 14,50 |
| M2 AMP | 7,7213/7,7219/7,7621 | 6,7084/6,7097/6,7202 | 7,6974/7,7636/7,7707 | 6,797/6,8064/6,8354 | 13,11 / 12,33 |
| M3 | 13,0552/13,0648/13,0779 | 10,3883/10,4142/10,4673 | 13,0502/13,0757/13,0919 | 10,3359/10,467/10,4803 | 20,29 / 19,95 |
| M3 AMP | 15,4139/15,5608/15,6103 | 12,7868/12,8049/12,9138 | 15,4447/15,5491/15,5492 | 12,7316/12,782/12,8233 | 17,71 / 17,80 |
| ResNet-18 | 48,4903/48,5489/48,5602 | 45,5079/45,5157/45,533 | 48,4388/48,4816/48,4876 | 45,5482/45,5559/45,5643 | 6,25 / 6,03 |
| ResNet-18 AMP | 44,9522/45,0274/45,0461 | 41,9374/41,9825/42,044 | 44,9478/44,9535/44,9636 | 41,9767/41,9775/41,9915 | 6,76 / 6,62 |

**D9**. Zostają oba kierunki. Średnie skrócenie dla dwóch kształtów bez AMP w kolejnych seriach wynosi 36,62% i 36,06% dla forward oraz 23,72% i 23,27% dla backward. Przedziały kwartylowe rozłączne, wszystkie kształty z AMP i bez szybsze. Ostateczny zestaw obejmuje też Adama. Krok M2 i M3 jest szybszy w obu trybach, co zamyka K-1011. Z-310 i Z-311 wdrożone.

**Profil M3**, RTX 4090, Ryzen 9 9950X, `nproc 13`, `da8db22 + uncommitted changes`, `F8.7-norm2prof` w kolejce od 02:07:17, pomiar 02:15:18–02:16:03 UTC po zakończeniu A/B. `--profile m3 --nvtx`, Nsight Systems, 30 kroków, osobne procesy. Off → on na krok.

| Tryb | Uruchomienia kerneli | Suma czasów kerneli (ms) | Normalizacja na hoście (ms) |
|---|---|---|---|
| Bez AMP | 2061 → 1233 | 7,524 → 6,482 | 1,612 → 1,067 |
| AMP | 2378 → 1550 | 6,683 → 5,857 | 1,680 → 1,124 |

### F8.7 E, sesja 2 — skala Adama i normalizacje (2026-12-30)

Codex, D-258 i D-259. RunPod `tw5ipdf7uufelw`, RTX 4090, AMD Ryzen 9 7950X, `nproc 6`, CuPy 14.3.0. Wszystkie godziny UTC. Przed pomiarami karta wolna. W tabelach A/B dwie serie po pięć par osobnych procesów off → on na tym hoście, Q1 / mediana / Q3 z median procesów w ms. AMP oznacza trening mieszany.

**Krok 4a**, commit `2437751`, pomiary i kontrole `9359015 + uncommitted changes`. K-1003 naprawione, Z-304 wdrożona. Dla skal liczbowych wspólna stopa `lr * lr_scale` w kernelu dla decay i aktualizacji. Dla skali tablicowej stopę liczy `_get_lr`. Tablicowe beta lub epsilon pozostają na ścieżce podstawowej.

RTX 4090, Ryzen 9 7950X, `nproc 6`, `F8.7-scale` 00:42:28–00:45:47, wszystkie przedziały rozłączne.

| Krok | 1 off | 1 on | 2 off | 2 on |
|---|---|---|---|---|
| Adam 1×1M | 0,0798/0,0798/0,0799 | 0,0213/0,0213/0,0214 | 0,0799/0,0802/0,0805 | 0,0214/0,0242/0,0261 |
| Adam 50×16k | 2,954/2,989/3,003 | 0,437/0,443/0,445 | 2,974/2,988/3,002 | 0,440/0,441/0,443 |
| Adam 200×4k | 11,836/11,848/12,127 | 1,729/1,749/1,765 | 11,866/11,943/11,995 | 1,735/1,741/1,763 |
| M2 | 9,214/9,231/9,401 | 7,984/8,093/8,119 | 9,245/9,295/9,339 | 7,932/7,940/8,006 |
| M2 AMP | 10,750/10,996/11,091 | 9,560/9,632/9,685 | 10,689/10,738/10,876 | 9,445/9,484/9,512 |
| M3 | 19,032/19,152/19,266 | 16,343/16,468/16,475 | 19,122/19,242/19,546 | 16,347/16,700/16,755 |
| M3 AMP | 22,676/22,801/23,029 | 19,874/19,893/20,030 | 22,616/22,618/23,212 | 19,784/19,785/19,893 |

GTX 1060, Intel Core i5-4460, `9359015 + uncommitted changes`. `quick` backend i optymalizatory 1156 CPU, 7 wolnych CPU, 314 GPU passed. `compare.py HEAD` Adam 50×16k, float32, po 5 procesów, z kopią i zerowaniem stanu pierwszego parametru do sprawdzenia wyniku. Wagi i momenty bitowo zgodne, także `off` wobec `5684988` dla obu skal.

| Skala | 1 przed → po (ms) | 2 przed → po (ms) | D-195 |
|---|---|---|---|
| 0,5 | 4,957 → 2,534 | 4,967 → 2,588 | clear −48,9% i −47,9% |
| 1 | 2,411 → 2,699 | 2,528 → 2,616 | NOT CLEAR +11,9% i +3,5%, najszybsze procesy +1,4% i +2,4% |

Dla skali 1 brak rozstrzygnięcia, przedziały kwartylowe nakładają się. Próg stopu z D-259 dotyczy RTX 4090. `mutate.py --gpu` wykrył 4/4. Brak skali w decay i podwójną skalę wykrył `test_adam_five_steps` (AdamW i Adam), skalę warstwy zamiast skali parametru `test_adam_layer_settings`, pominięcie testu tablicowego epsilon `test_adam_array_hyperparameter`.

**Profil Adama** na RTX 4090, Ryzen 9 7950X, `nproc 6`, `9359015 + uncommitted changes`, `F8.7-scaleprof` 00:48:54–00:50:33, `--profile` i Nsight Systems, po 30 kroków. W każdym wierszu off → on.

| Model | Uruchomienia na krok | Suma czasów kerneli (ms) | Optymalizator na hoście (ms) |
|---|---|---|---|
| M2 | 928 → 648 | 4,475 → 4,179 | 2,031 → 0,292 |
| M2 AMP | 1055 → 775 | 4,541 → 4,238 | 2,019 → 0,285 |
| M3 | 2061 → 1361 | 7,987 → 7,216 | 4,782 → 0,581 |
| M3 AMP | 2378 → 1678 | 7,213 → 6,421 | 4,711 → 0,603 |

**Krok 5, kandydat**, `2437751 + uncommitted changes`. Średnia z CuPy, jedna redukcja dla wariancji i odwrotności odchylenia, jedna operacja dla wyniku i x_hat. Wstecz suma zespolona łączy dwie średnie. CuPy zwraca tylko pierwszy wynik redukcji, dlatego oba bufory są jawne. W eval gradient wejścia korzysta z podanych statystyk. RMSNorm bez zmian.

- Intel Core i5-4460, GTX 1060, `2437751 + uncommitted changes`. `quick` backend, warstwy i bloki rezydualne 1534 CPU, 16 wolnych CPU, 493 GPU passed. Ruff 9 bez zmian. `compare.py 5684988` z wyłączonymi kernelami, LayerNorm 16×128×128 i BatchNorm2D 32×48×16×16, wyniki i gradienty wejścia, W i b bitowo zgodne.
- GPU, `mutate.py` 4/4 detected przez `test_affine_normalization[last-shape0-float32]`. Dzielnik n−1, zamiana części rzeczywistej i urojonej, pominięcie projekcji, epsilon poza pierwiastkiem.
- RTX 4090, Ryzen 9 7950X, `nproc 6`, `2437751 + uncommitted changes`, `F8.7-norm` 00:53:31–00:59:25. Skrypt poza repo `/workspace/tmp/f87/norm-ab.py` rozszerza listę `--ops layernorm` w pamięci o pięć różnych kształtów BatchNorm2D z M2 (partia 128, odpowiednio 32², 16², 16², 8², 4², numer oznacza kanały). ResNet-18 z partią 32 na 224×224 jak w sesji 1. F = forward, B = backward, wartości ujemne w ostatniej kolumnie oznaczają spowolnienie.

| Pomiar | 1 off | 1 on | 2 off | 2 on | Skrócenie (%) |
|---|---|---|---|---|---|
| M2 | 9,1483/9,1889/9,1952 | 13,0954/13,1656/13,1711 | 9,2971/9,3953/9,652 | 13,1098/13,1353/13,6297 | -43,28 / -39,81 |
| M2 AMP | 10,6932/10,7214/10,7952 | 14,1369/14,1615/14,3416 | 10,7156/10,7618/10,7981 | 14,1314/14,1658/14,2926 | -32,09 / -31,63 |
| M3 | 19,3302/20,219/20,6177 | 15,6115/15,9331/16,0145 | 19,2161/19,2518/19,418 | 15,7202/15,7504/15,7525 | 21,2 / 18,19 |
| M3 AMP | 22,7251/22,7356/23,0198 | 19,4385/19,5949/19,6956 | 22,6126/22,6881/23,1511 | 19,2239/19,2609/19,3272 | 13,81 / 15,11 |
| ResNet-18 | 50,1521/50,2782/50,3004 | 83,5419/83,8562/83,9639 | 50,24/50,2649/50,2883 | 83,645/83,6513/83,6832 | -66,78 / -66,42 |
| ResNet-18 AMP | 48,1959/48,2757/48,3251 | 81,2241/81,2365/81,5064 | 48,2773/48,39/48,5412 | 81,0387/81,0445/81,1336 | -68,28 / -67,48 |
| M3 64x128x128 F | 0,1379/0,1383/0,1388 | 0,1095/0,1101/0,1103 | 0,1389/0,1397/0,1398 | 0,1076/0,1089/0,1095 | 20,39 / 22,05 |
| M3 64x128x128 B | 0,173/0,1735/0,1739 | 0,1341/0,1343/0,1347 | 0,1738/0,1742/0,1756 | 0,1317/0,1323/0,1331 | 22,59 / 24,05 |
| 8192x512 F | 0,1669/0,1675/0,1691 | 0,1183/0,119/0,12 | 0,1699/0,1705/0,1711 | 0,1178/0,1179/0,1204 | 28,96 / 30,85 |
| 8192x512 B | 0,2933/0,2938/0,2938 | 0,2384/0,2391/0,2401 | 0,294/0,2942/0,2945 | 0,238/0,2381/0,2382 | 18,62 / 19,07 |
| BN32 F | 0,2716/0,2718/0,2718 | 1,7218/1,7238/1,726 | 0,271/0,2721/0,273 | 1,7165/1,7234/1,7255 | -534,22 / -533,37 |
| BN32 B | 0,2553/0,2553/0,2557 | 3,171/3,1725/3,1829 | 0,255/0,2556/0,2557 | 3,1689/3,1712/3,1731 | -1142,66 / -1140,69 |
| BN48 F | 0,176/0,1765/0,1767 | 0,5569/0,5591/0,56 | 0,1747/0,1762/0,1773 | 0,5554/0,5567/0,561 | -216,77 / -215,95 |
| BN48 B | 0,1902/0,1908/0,1911 | 0,8461/0,8471/0,8493 | 0,1891/0,1907/0,1927 | 0,8459/0,846/0,8463 | -343,97 / -343,63 |
| BN64 F | 0,1742/0,1751/0,1769 | 0,5012/0,5018/0,5019 | 0,1771/0,1779/0,1787 | 0,4989/0,4994/0,502 | -186,58 / -180,72 |
| BN64 B | 0,1899/0,1903/0,1907 | 0,8491/0,8496/0,8511 | 0,1916/0,1923/0,1934 | 0,8488/0,8491/0,8497 | -346,45 / -341,55 |
| BN96 F | 0,1743/0,1763/0,1768 | 0,2153/0,2158/0,2175 | 0,1777/0,1778/0,184 | 0,2157/0,2158/0,2159 | -22,4 / -21,37 |
| BN96 B | 0,1873/0,189/0,1898 | 0,2588/0,2589/0,2591 | 0,1918/0,1929/0,194 | 0,2581/0,2583/0,2588 | -36,98 / -33,9 |
| BN128 F | 0,1739/0,1748/0,1762 | 0,1499/0,1507/0,1516 | 0,1752/0,1754/0,1781 | 0,1491/0,1502/0,1507 | 13,79 / 14,37 |
| BN128 B | 0,1866/0,1867/0,1876 | 0,1597/0,1616/0,1627 | 0,1881/0,1883/0,1898 | 0,1584/0,1588/0,1609 | 13,44 / 15,67 |
| M3 64x128x128 AMP F | 0,1487/0,1493/0,1494 | 0,121/0,121/0,1216 | 0,15/0,1506/0,1517 | 0,119/0,1196/0,121 | 18,96 / 20,58 |
| M3 64x128x128 AMP B | 0,1745/0,1763/0,1763 | 0,1368/0,137/0,138 | 0,1771/0,1776/0,1786 | 0,1355/0,1359/0,1371 | 22,29 / 23,48 |
| 8192x512 AMP F | 0,1739/0,175/0,176 | 0,1305/0,1322/0,1329 | 0,1801/0,1803/0,1829 | 0,1302/0,1303/0,1327 | 24,46 / 27,73 |
| 8192x512 AMP B | 0,2953/0,2955/0,2957 | 0,2391/0,2396/0,2396 | 0,2953/0,2957/0,2983 | 0,2392/0,2393/0,2394 | 18,92 / 19,07 |
| BN32 AMP F | 0,247/0,2473/0,2479 | 1,6963/1,6993/1,7011 | 0,2474/0,2477/0,248 | 1,6948/1,696/1,6964 | -587,14 / -584,7 |
| BN32 AMP B | 0,2571/0,2571/0,2573 | 3,1717/3,1719/3,1745 | 0,2571/0,2572/0,2574 | 3,1712/3,1718/3,1724 | -1133,72 / -1133,2 |
| BN48 AMP F | 0,1879/0,1883/0,1886 | 0,5682/0,5696/0,5727 | 0,1877/0,1896/0,1933 | 0,5687/0,5706/0,5731 | -202,5 / -200,95 |
| BN48 AMP B | 0,1943/0,1954/0,1975 | 0,8473/0,8475/0,8491 | 0,1958/0,1974/0,1981 | 0,8473/0,8482/0,8493 | -333,73 / -329,69 |
| BN64 AMP F | 0,1886/0,1888/0,1897 | 0,5106/0,5118/0,5139 | 0,1894/0,1904/0,1923 | 0,5105/0,5106/0,5124 | -171,08 / -168,17 |
| BN64 AMP B | 0,1933/0,1945/0,1947 | 0,8509/0,8526/0,8534 | 0,1951/0,1962/0,1967 | 0,8501/0,8507/0,8515 | -338,35 / -333,59 |
| BN96 AMP F | 0,189/0,1891/0,1893 | 0,2274/0,2281/0,2296 | 0,1888/0,1893/0,1934 | 0,2286/0,229/0,2302 | -20,62 / -20,97 |
| BN96 AMP B | 0,1941/0,1943/0,1949 | 0,2594/0,2597/0,2603 | 0,1951/0,1954/0,2011 | 0,2599/0,26/0,2601 | -33,66 / -33,06 |
| BN128 AMP F | 0,187/0,1874/0,1886 | 0,1624/0,1632/0,1635 | 0,1863/0,188/0,1934 | 0,1601/0,162/0,1632 | 12,91 / 13,83 |
| BN128 AMP B | 0,1921/0,1924/0,194 | 0,1653/0,1659/0,1663 | 0,1911/0,193/0,1956 | 0,1621/0,1633/0,1649 | 13,77 / 15,39 |

**Punkt stopu §5** (K-1011, Z-310). Cały krok M2 na RTX 4090 zwolnił o 43,28% i 39,81% bez AMP oraz 32,09% i 31,63% z AMP. Obie serie mają rozłączne kwartyle. Sam BatchNorm nie spełnia D9 w żadnym kierunku. Największa różnica przypada na 128×32×32×32. M3 przyspieszył, ale nie rozstrzyga to o pozostawieniu LayerNorm. Dla 8192×512 backward zyskuje poniżej 20%, dla kształtu z M3 ponad 20%. W rewizji warto jawnie ustalić sposób liczenia mediany po kształtach.

Stan przed rewizją D-270. Krok 5 pozostaje **niezacommitowany** w `lunarlearn/core/backend/kernels.py`, `lunarlearn/nn/layers/_normalization.py` i `tests/core/backend/test_kernels.py`. Drzewo robocze zawiera wolniejszy wariant. Krok 6 nie rozpoczął się. Po rewizji i ostatecznej decyzji D9 pozostają profil normalizacji, treningi M2/M3 w obu trybach, komplet GPU na podzie i komplet CPU lokalnie. Pełne testy GPU i A/B na GTX 1060 czekają na F8.7-C (D-259). Poziomy modułów i publiczne API bez zmian. Wszystkie trzy zadania sesji zakończone kodem 0, pod RUNNING pozostawiony właścicielowi (D-090).

### Przegląd F8.7-C, sesja 2, krok 4a (2026-12-30)

Claude Code. Zakres: `2437751` (krok 4a) i zapis zatrzymania `5821c26`, autor Codex. i5-4460 i GTX 1060, bez poda. Kroki 5 i 6 nie są odhaczone, więc nie podlegają odbiorowi. Weryfikacja na czystym klonie `82ea9b4` poza repo, bo drzewo robocze zawiera kandydata kroku 5. Poważnych uwag brak.

- **Kernel wobec wersji podstawowej.** 5283 losowe kroki Adama i AdamW: 0–4 osie (także puste), układ C, Fortran, z krokiem i odwrócony, float32 i float64, gradient float16 i innego typu, NaN, ±inf i wartości skrajne, 7 postaci LR i 9 postaci `lr_scale` na parametrze i warstwie. Kernel użyty w 4408 przypadkach. Wzorce NaN i inf identyczne, gradient nietknięty.
  Pięć różnic do 6e-8 tylko przy wagach float64 i LR w float32: wersja podstawowa zaokrągla `lr * lr_scale` do float32, kernel liczy dokładniej. Niektóre postacie (np. tablica 0-D NumPy jako LR albo skala) zgłaszają błąd w obu wersjach.
- **Przełącznik.** `compare.py 5684988 82ea9b4` z wyłączonymi kernelami, Adam i AdamW, float32 i float64, skala 0,5 i 1, CPU i GPU, bitowo równe. Import i krok Adama bez CuPy działają. Kernel nie kompiluje się przy imporcie ani w `use_gpu()`.
- **K-1003** naprawione u przyczyny, warunek zgodny z D5. Zakres zgodny z planem, odstępstwo dla skali 1 jest w jego §7, opis commita poprawny, publiczne API bez zmian. Pomiary kroku 4a na podzie: ta sama karta i ten sam host.
- **Krok 4a, GTX 1060**, `compare.py 9359015 82ea9b4`, Adam 50×16k, dwie serie po 6 procesów, wyniki bitowo równe. Skala 0,5: 4,105 → 2,227 i 4,113 → 2,169 ms (−45,8% i −47,3%, oba `clear`). Skala 1: 2,148 → 2,222 ms (+3,5%, `clear`) i 2,116 → 2,187 ms (+3,4%, NOT CLEAR).
  Według D-195 spowolnienie dla skali 1 nie jest potwierdzone, ale cztery serie (dwie autora) mają ten sam znak. To ok. 0,07 ms na 50 parametrów, przy kroku M3 ok. 100 ms bez znaczenia.
- **Kontrola czułości** (`mutate.py --gpu`): 4 uszkodzenia z planu i 10 własnych, testy autora wykryły 13. Niewykryte: tablicowa `lr_scale` sprawdzana tylko na parametrze, nie na warstwie. Dopisany `test_adam_layer_array_rate_scale` (wartość z wzoru) je wykrywa.

**A/B na GTX 1060**, Intel Core i5-4460, `82ea9b4` i nowy test. Pięć par osobnych procesów off → on, Q1 / mediana / Q3 z median procesów w ms. Wszystkie przedziały rozłączne, więc drugiej pełnej serii nie było.

| Krok | off | on | Zmiana |
|---|---|---|---|
| M2 | 68,24/68,50/68,84 | 60,87/60,90/61,13 | −11,1% |
| M2 AMP | 80,21/80,92/81,04 | 72,28/72,36/72,51 | −10,6% |
| M3 po M2 w tym samym procesie | 352,89/353,03/353,66 | 335,07/335,25/335,56 | −5,0% |
| M3 AMP po M2 w tym samym procesie | 441,47/441,48/443,33 | 422,73/422,79/423,12 | −4,2% |
| M3, osobny proces | 117,58/118,25/118,56 | 99,65/99,68/100,83 | −15,7% |
| M3 AMP, osobny proces | 140,48/141,19/141,73 | 123,22/123,66/123,77 | −12,4% |

Do oceny M3 służą wiersze z osobnym procesem (dodatkowe 5 par). M3 liczony po M2 jest ok. 3× wolniejszy z kernelami i bez (K-1012). To nie regresja biblioteki: sam M3 trwa 107–108 ms na `fbdf374` i 108 ms na `82ea9b4`.

**Kandydat kroku 5 (informacyjnie, kod niezacommitowany).** Ok. 14 300 losowych przypadków `_affine_normalize`, forward i backward, float16, float32 i float64, dowolne osie, puste, NaN i inf. Wartości nieskończone w tych samych miejscach. Różnice ponad tolerancję tylko w gradiencie wejścia float32. W przebiegu, który zapisywał rozmiar grupy (5711 przypadków), wszystkie dotyczyły grup z jedną wartością: dokładny gradient i wersja podstawowa dają 0, kernel do 7,9e-5. Zob. Z-311. Wydajności nie mierzono, bo stop z K-1011 obowiązuje.

### F8.9 — kary aktywacji w `checkpoint` i tryb RPN (2026-12-29–30)

Codex, CPU Intel Core i5-4460, GPU GTX 1060, bez poda. Poziomy modułów i publiczne podpisy bez zmian. Bez nowych K, Q i Z.

- **K-1007 i K-1008** (D-266, Z-308). Testy `ed38e9f`, poprawki `4f352f6`. Trening z RPN w eval zgłasza `ValueError` przed obliczeniem cech, dla partii z jednym i dwoma obrazami. Po `model.eval()` ramki, klasy i wyniki jak wcześniej. RPN w eval nadal ignoruje cele (D-265). Usunięto komentarz o niezweryfikowanym treningu i podano domyślny limit 1000 propozycji po NMS wobec 2000 w publikacji.
- **D-136 pkt 1, wariant (b)** (Z-157, wcześniejsze obejście K-637). Testy `226852c`, wdrożenie w commicie z wpisem. Przy pierwszym przejściu `BaseLayer` oblicza kary wewnątrz zapisu RNG. Po udanym przejściu `checkpoint` odkłada na listę warstwy jeden skalar na wywołanie. Wyjście i kary wskazują wspólny węzeł z zewnętrznymi wejściami. Rekalkulacja odtwarza kary w tej samej kolejności, bez powtórnego wpisu na listę. Podczas drugiego przebiegu `Noise(consistency)` zbieranie kar potomków nadal jest wyłączone (pkt 6). Docstring `CheckpointBlock` uaktualniony za zgodą właściciela, logika bloku bez zmian.
- **Dla F8.10.** Prywatny `_CheckpointOutput._parent_grads` przekazuje do wspólnego węzła listę par (indeks wyjścia, gradient). W `Tensor._backpropagate` operator `+` łączy te listy. Jeden korzeń na odtworzonym grafie rozdziela dL/dy i dL/dpᵢ. Wspólny parametr dostaje sumę wkładów przed hookiem. Wagi kar, skala AMP i dzielnik akumulacji wynikają z rzeczywistej straty. Nieużywane wyniki nie wnoszą gradientu. Ścieżka bez kar nadal używa bezpośrednio `re_out._backpropagate`.
- **Testy.** Wyrocznie to przebieg bez `checkpoint`, wzór i pętla SGD w PyTorch. CPU float64, GPU float64 i float32, AMP ze skalą 16. Testy obejmują `Activity`, oba tryby `Noise`, `ActivationHook`, `FisherLogit`, kilka kar, zagnieżdżenie, leniwą inicjalizację, `retain_graph`, losowania i zwalnianie aktywacji. Sonda CPU z odrzuconym wyjściem wewnętrznego segmentu ujawniła w pierwszej wersji różnicę zbiorów wejść. Po uwzględnieniu rodziców wspólnego węzła w pierwszym przejściu gradienty jak wprost, także w sondzie z czterema wywołaniami wspólnej warstwy i dwiema propagacjami wstecz.
- **Przebiegi** `check.py quick --gpu`. Detektor (`c49768d + uncommitted changes`) CPU 104 passed i 2 failed z K-1007, potem 2 xfailed, GPU 21 passed. Po poprawce (`ed38e9f + uncommitted changes`) CPU 106, GPU 21 passed. Dwa pliki kar (`4f352f6 + uncommitted changes`) CPU 222 passed i 31 failed, GPU 54 i 9, wszystkie z odroczenia D-136, potem tyle samo xfailed. Po wdrożeniu (`226852c + uncommitted changes`) CPU 253, GPU 63 passed. Po poprawce z sondy całe `tests/nn/regularizers` i `tests/core/tensor` CPU 1377, GPU 802 passed. Oba komplety w wierszu „Testy” i wcześniejszych wynikach.

**Kontrola czułości** `mutate.py --gpu`, 5/5 detected. Detektor na `ed38e9f + uncommitted changes`, kary na `226852c + uncommitted changes`.

| Uszkodzenie | Pierwszy test |
|---|---|
| Usunięcie walidacji trybu RPN | `test_training_requires_rpn_train_mode[1]` |
| Drugi wpis kary z rekalkulacji | `test_penalty_inside_checkpoint[block-l1]` |
| Pominięcie gradientu kary | `test_penalty_inside_checkpoint[block-l1]` |
| Zdjęcie skali AMP z gradientu kary | `test_penalty_inside_checkpoint_gpu[True-additive]` |
| Ponowny wkład kary zewnętrznej przy zagnieżdżonym wyjściu | `test_checkpoint_multiple_penalties[cpu-True]` |

**Zgodność bitowa** `compare.py`, `c49768d` → `226852c + uncommitted changes`, ziarno 997, modele `quick` z `scripts/benchmark.py`, po 4 procesy na wersję. Porównano logity, stratę, gradienty parametrów i wagi po kroku Adama. Wszystkie wyniki zgodne bitowo, wszystkie różnice czasu `NOT CLEAR`. Mediany w ms z utworzeniem modelu i danych, host Intel Core i5-4460. Bez osobnej optymalizacji.

| Przypadek | CPU przed → po | GTX 1060 przed → po |
|---|---|---|
| M1, `checkpoint` bez kary | 15,93 → 15,76 | 10,03 → 10,13 |
| M1, `Activity` bez `checkpoint` | 15,26 → 14,72 | 8,794 → 8,663 |
| M1 | 14,58 → 14,59 | — |
| M2 | 10,23 → 10,23 | — |
| M3 | 6,358 → 6,437 | — |

### F8.9a — przypadki brzegowe checkpoint (2026-12-30)

**K-1009** (D-267). Testy `fa3e8da`, naprawa `a034617`. Przy wyniku innym niż pojedynczy Tensor sprawdzamy argumenty, zebrane kary i zależności tensorów w kontenerach. Także wewnętrzny segment zgłasza TypeError w forwardzie. Jawne no_grad() omija kontrolę. Bez zmiany podpisu ani obsługi wielu wyjść.
- `quick` obu plików, CPU float64 i GTX 1060. Przed naprawą (`1dc579a + uncommitted changes`) 261/69 passed i po 9 xfailed. Po (`fa3e8da + uncommitted changes`) 270/78 passed, bez porażek i xfail.
- `mutate.py --gpu`, 4/4 detected na CPU. Sam warunek na argumentach i pominięcie wag wykrył `test_checkpoint_rejects_recurrent_state` (RNN bez kary), pominięcie kar `test_checkpoint_rejects_penalty_alone`, tylko pierwszy poziom wyniku `test_checkpoint_block_rejects_nested_result`.

**K-1010** (D-267). Testy `aa22d66`, naprawa w commicie z wpisem. W segmencie `BaseLayer.__call__` zapisuje liczbę rzeczywistą jako stały skalar Tensor na urządzeniu wyjścia. Dla innych typów poza Tensor zgłasza TypeError z nazwą klasy warstwy. Poza segmentem zostaje oryginalny obiekt kary. Zaktualizowano Raises w `checkpoint`. Poziomy modułów bez zmian, brak nowych K, Q i Z.
- `quick` obu plików, CPU float64 i GTX 1060. Przed naprawą (`a034617 + uncommitted changes`) 270/78 passed i po 10 xfailed. Po (`aa22d66 + uncommitted changes`) 280/88 passed, bez porażek i xfail.
- `mutate.py --gpu`, 3/3 detected na CPU. `test_checkpoint_numeric_hook[cpu-single-0.0]` wykrył pominięcie kary, dwukrotne dodanie i włączenie stałej do grafu przez dodanie zera zależnego od wyjścia.

**Zgodność bitowa**. `compare.py`, `1dc579a` → `aa22d66 + uncommitted changes`, ziarno 997, modele quick z benchmark.py. Logity, kary, strata, gradienty i wagi po kroku Adama zgodne bitowo we wszystkich 9 porównaniach. Mediany w ms z budową modelu i danych, po 4 procesy na wersję, Intel Core i5-4460. Jedna seria, bez wniosków o przyspieszeniu i bez osobnej optymalizacji.

| Przypadek | CPU przed → po | GTX 1060 przed → po |
|---|---|---|
| M1, checkpoint bez kary | 17,47 → 17,67 | 10,16 → 10,20 |
| M1, checkpoint z Activity l2 | 18,14 → 17,64 | 12,99 → 13,37 |
| M1, zagnieżdżony checkpoint z Activity l2 | 20,35 → 19,97 | 15,90 → 15,02 |
| M1 | 16,39 → 16,50 | — |
| M2 | 11,71 → 11,46 | — |
| M3 | 7,287 → 7,052 | — |

### Przegląd F8.9-C

Claude Code, 2026-12-30, zakres `ed38e9f`–`84092a2` (4 commity Codexa, bez stopki). Intel Core i5-4460 i GTX 1060, bez poda. **Gradienty i wartości kar są poprawne.** Jedna uwaga średnia (K-1009) i jedna drobna (K-1010), obie dotyczą przypadków spoza testów autora.

- **Każda kara w segmencie.** `Activity` (l1, l2), `Noise` (oba tryby), `ActivationHook` i `FisherLogit` (mean, sum) wobec przebiegu bez `checkpoint`, float64, CPU i GTX 1060, tolerancja względna 1e-10. Osiem układów: Dense (także z wejściem bez gradientu), Conv2D, RNN, Dropout, BatchNorm1D, kara na bloku i w środku, wspólna warstwa wołana cztery razy przez granicę zagnieżdżenia. Kary miały różne wagi w stracie. Wszystko zgodne. `Contractive` dalej zgłasza `NotImplementedError` i nie zostawia kary.
- **`Trainer`, `LRFinder`, `GAN.step`.** Te same kary, float32, na GTX 1060 z AMP. Historia i wagi jak bez `checkpoint` (różnica najwyżej 8e-9). Karę w historii zapisuje tylko `LRFinder`, raz. `Trainer` i `GAN.step` podają stratę bez kary (kontrakt sprzed F8.9), a raz policzoną karę potwierdzają wagi.
- **Szum na GPU w `Trainer`.** Z leniwym `CheckpointBlock` losowania różnią się od przebiegu bez niego, bo wstępna inicjalizacja nadaje CuPy nowe ziarno (D-140). Forward i rekalkulacja mają ten sam szum. Po wcześniejszej inicjalizacji różnica wag wynosi 0. To nie jest błąd.
- **Pamięć** (tabela). Segment z karą trzyma po forwardzie tyle co bez kary.
- **RPN, zakres, opisy.** Poprawka K-1007 działa przed policzeniem cech. Diff testów w obu naprawach to tylko usunięte markery xfail. Publiczne podpisy bez zmian, opisy commitów poprawne. Osobnych optymalizacji nie było, pomiaru zgodności bitowej autora nie powtarzano.
- **Czułość.** `mutate.py`, 16 uszkodzeń na testach autora: 9 detected, w tym wszystkie z promptu. Pozostałych 7 i 2 dodatkowe wykrywają nowe testy (9/9).

Pamięć w MiB, osiem warstw Dense(64) w jednym segmencie, partia 4096, float64. CPU przez tracemalloc, GPU przez zajętość puli CuPy.

| Kara | Po forwardzie, `checkpoint`, CPU / GPU | Po forwardzie, bez, CPU / GPU | Szczyt backward CPU, `checkpoint` / bez |
|---|---|---|---|
| brak | 2,29 / 2,00 | 80,6 / 80,3 | 88,8 / 86,8 |
| `Activity` l2 | 2,30 / 2,00 | 96,6 / 96,3 | 120,7 / 116,6 |
| `Noise` additive | 2,30 / 2,00 | 128,6 / 128,3 | 152,7 / 148,6 |
| `Noise` consistency | 2,31 / 2,00 | 223,2 / 222,8 | 249,5 / 247,4 |
| `ActivationHook` | 2,30 / 2,00 | 112,6 / 112,3 | 136,7 / 132,6 |
| `FisherLogit` | 2,31 / 2,00 | 112,9 / 112,5 | 137,0 / 134,9 |

Na GPU losowania `Noise` zostają dodatkowo w pamięci hosta do backward, jak maski dropout (opisane w docstringu `checkpoint`).

| Dopisany test | Wykrywane uszkodzenia |
|---|---|
| `test_utils.py::test_checkpoint_discarded_nested_output` | wejścia odrzuconego wyniku wewnętrznego segmentu pominięte, zależności kar pominięte |
| `test_utils.py::test_checkpoint_constant_results_with_penalty` | stała kara albo wynik bool włączone do grafu, wejścia dopisane przy stałej karze |
| `test_utils.py::test_checkpoint_rejects_changed_penalties` | brak kontroli, czy rekalkulacja odtworzyła te same kary |
| `test_activity_regularizers.py::test_later_penalty_on_an_earlier_layer` | kara dodana po forwardzie wzięta za karę innej warstwy |
| `test_lr_finder.py::test_checkpointed_penalty_in_history` | kara w historii dwa razy |
| `test_activity_penalties.py::test_checkpointed_penalties` | rekalkulacja D liczy karę wstrzymaną w aktualizacji G |

### F8.8 — trening Faster R-CNN (2026-12-29)

API przyjęte przez właściciela (D-265). Testy `1e4418f`, implementacja w commicie z wpisem. Eksporty bez zmian. Bez nowych K, Q i Z.

- Dopasowanie i losowanie bez zwracania na CPU z ziarnem NumPy. RPN pomija kotwice wystające poza obraz. Najlepsze dodatnie IoU dla każdego GT (w tym remisy) i IoU ≥ 0,7 dają pozytywy, pozostałe IoU < 0,3 dają tło. Głowica dodaje GT do przyciętych propozycji po NMS, próg 0,5. Brak dodatku epsilon w IoU dla poprawnych ramek zachowuje równość na progach. Niedobór pozytywów uzupełnia tło.
- Cztery straty mają wagę 1. BCE z logitów RPN, CE głowicy, Smooth L1 z β = 1/9 w obu etapach. Suma regresji tylko dla pozytywów podzielona przez liczbę wszystkich próbek danego etapu w partii. Kodowanie bez wag według F7.14. Indeksowanie Tensor zachowuje gradient do właściwej klasy. Głowica przekazuje gradient przez RoIAlign do wspólnych cech, selekcja pozostaje poza grafem. Zerowe straty przy pustych próbkach zachowują graf.
- `check.py quick tests/train/models/test_faster_rcnn.py --gpu --slow`, Intel Core i5-4460 i GTX 1060. Przed implementacją (`5a6b2c1 + uncommitted changes`) CPU 73 passed / 23 failed, GPU 19 / 2, wolne CPU 0 / 1. Po implementacji (`1e4418f + uncommitted changes`, także sondy i czułość poniżej) CPU 96, GPU 21, wolne CPU 1 passed. Po dodaniu kontroli limitu przed pulą i braku kotwic oraz wspólnej ścieżki pustej puli CPU 98, GPU 21, wolne CPU 1 passed. Oba przebiegi po implementacji bez failed/skipped/xfailed. Ruff 11 → 9.
- **L3** na i5-4460, float64, prosta pętla z Adamem, 160 kroków na 9 obrazach 16×16 z jednym obiektem z `make_shapes_detection`, etykiety +1. Mały backbone, głowica 48, pula 3×3. mAP@0,5 na zbiorze treningowym dla ziaren danych 17, 18, 19 odpowiednio 1,000 / 1,000 / 1,000 (3,67 / 3,91 / 3,81 s, ziarno modelu 997). Próg 0,90 dla ziarna 17. To próba zapamiętania danych. Nie mierzono generalizacji.

**Pamięć** w MiB ponad stan z zainicjalizowanymi wagami i wejściem, przód i wstecz w float32, mapa 1×256×32×32 odpowiada obrazowi 512×512 z krokiem 16, pula 7×7, 2×2 próbki, głowica 1024, 21 klas. Średnia wyjść jako skalar do backward. CPU przez tracemalloc, GPU przez szczyt użycia puli CuPy przy alokacjach. Dla 1000 ramek samo RoIAlign na GTX 1060 w F7.15N-C zajmowało 2872 MiB.

| Urządzenie | Ramki | RoIAlign | RoIAlign z głowicą |
|---|---:|---:|---:|
| i5-4460 | 128 | 396,0 | 587,2 |
| GTX 1060 | 128 | 395,9 | 533,7 |
| GTX 1060 | 1000 | 2858,5 | 3100,9 |

**Kontrola czułości** `mutate.py --gpu`, 5/5 detected.

| Uszkodzenie | Pierwszy test |
|---|---|
| Pozytywy do pełnego rozmiaru próbki | `test_sampling_limits[shape0-256-128]` |
| Zamiana osi przesunięć i logarytmów boków | `test_training_iou_and_offsets` |
| Regresja także dla tła | `test_sampled_losses_vs_torch[True]` |
| Brak przycinania propozycji | `test_rpn_clips_to_each_image` |
| Gradient przez oceny RPN w środkach wybranych ramek przy niezmienionym wyniku w przód | `test_head_gradient_stops_at_selection` |

### Przegląd F8.8-C

Claude Code, 2026-12-29, zakres `1e4418f`–`9316ae3` (2 commity Codexa, bez stopki). i5-4460 (float64) i GTX 1060 (float32), bez poda. **Poważnych uwag brak.** Matematyka strat, dobór próbek i gradienty są poprawne. Dwie drobne uwagi: K-1007 i K-1008.

- **Dobór próbek.** 300 losowych układów na CPU i 300 na GTX 1060 (0–5 obiektów, nakładanie, remisy, kotwice poza obrazem) wobec reguły zapisanej osobno w pętli Pythona: 0 różnic w etykietach i 0 w celach regresji, dla RPN i głowicy.
- **Przypadki brzegowe.** Bez obiektów, jeden obiekt, trzy zagnieżdżone (dwa identyczne), ramki na krawędziach i na cały obraz, ramka o boku 1e-3 i 1e-6 px, 256 obiektów, partia mieszana z różnymi rozmiarami, obraz 1×1. Na obu urządzeniach straty i gradienty wszystkich parametrów są skończone.
- **Trening L3 na innych ziarnach.** Pętla z testu, ziarna (dane, model) = (101, 1), (102, 2), (103, 3): mAP@0,5 = 1,000 na CPU i na GTX 1060. 9 obrazów 32×32 z 0–3 obiektami, 300 kroków, ziarna (104, 4): też 1,000 na obu. To dalej zapamiętywanie danych treningowych.
- **Urządzenia (D-203).** Dopasowanie dostaje i zwraca tablice hosta, także przy celach na GPU. Po treningu wykrycia są na urządzeniu wejścia, również gdy aktywny backend zmieniono na CPU przy wagach i obrazach na GPU. Pod `autocast` cztery straty są w float32.
- **Pamięć.** Własny pomiar na GTX 1060 dla 128 ramek: 395,9 i 533,7 MiB, tyle samo co w tabeli F8.8. CPU i 1000 ramek nie powtarzano.
- **Zakres i opis.** Zmiany tylko w plikach z promptu, usunięte trzy testy odroczenia zgodnie z D-265. API zapisane w D-265. Opisy commitów poprawne. Osobnych optymalizacji autor nie robił i nie znaleziono łatwego zysku.
- **Czułość.** `mutate.py`, 25 uszkodzeń (5 z promptu i 20 własnych). Testy autora wykryły 13, w tym wszystkie 5 z promptu. Z pozostałych 12 nowe testy wykrywają 11. Dwunaste (cele sprawdzane wobec rozmiaru partii) jest równoważne, bo RPN sprawdza je ponownie z rozmiarem obrazu.

| Dopisany test (`test_faster_rcnn.py`) | Wykrywane uszkodzenia |
|---|---|
| `test_rpn_losses_over_images` | wiersze RPN zawsze z pierwszego obrazu, kotwice dopasowane w rozmiarze pierwszego obrazu |
| `test_head_losses_over_images` | ramki albo etykiety przypisane do innego obrazu, zamienione nazwy strat głowicy |
| `test_background_fills_the_sample` (2) | brak uzupełnienia niedoboru pozytywów tłem |
| `test_overlapping_objects` | pierwszy zamiast najlepiej dopasowanego obiektu, najlepsza kotwica tylko dla ostatniego obiektu, IoU 0,3–0,5 pomijane w głowicy zamiast tła |
| `test_training_image_sizes` | brak kontroli `image_shapes`, etykieta równa `num_classes` |

### F8.7a — wybór testów i przyjęcie reguły (2026-12-29)

`python scripts/check.py affected --base <commit>` porównuje drzewo robocze z ostatnim commitem sprzed zadania. `--list` wypisuje wybór, `--sequential` rozdziela przebiegi. Analiza AST w `scripts/affected.py` obejmuje bibliotekę, pomocniki i testy, skrypty oraz przykłady. Zmiana wspólnego kodu, narzędzi, konfiguracji, usunięcie, przeniesienie, nieznany plik lub import i wybór ponad połowy plików oznaczają komplet. Przy wyborze częściowym skrypt najpierw zbiera wszystkie testy. Ruff, blokady, kontrola zmian w trakcie przebiegu i kody wyjścia są wspólne z dotychczasowymi trybami. Pustą grupę markerów w wyborze skrypt zgłasza, pominięte testy GPU nadal dają kod 3.

**Kompletność.** Intel Core i5-4460, GTX 1060, `dc0041f + uncommitted changes`. Tymczasowa wtyczka pytest poza repo, Python 3.12, `sys.monitoring.PY_START` od setup do teardown, bez `<module>`. Szybkie CPU 21 781 (157,77 s), wolne CPU 153 (235,25 s), GPU bez slow 13 242 (358,63 s), wszystkie passed. Mapa powstała przed dodaniem `test_affected.py`, na 200 plikach z wykonanymi testami. 332 moduły biblioteki, **3406/3406 par moduł–plik testów** w wyborze po zmianie pojedynczego modułu. Początkowo brakowało 22 par przez importy w skrypcie wywoływanym przez testy. Graf obejmuje teraz także skrypty i przykłady. Podprocesy są poza mapą. Po zmianie reguły dla `tests/scripts/` ponowne porównanie z zapisaną mapą nadal daje 3406/3406. Grupa „zawsze” zmalała z 38 do 34 plików. Pliki z `tests/scripts/` wybiera graf importów lub zmiana samego testu. Dotyczy to też `test_benchmark.py`, który przez `scripts/benchmark.py` korzysta z biblioteki. Zmiana w `scripts/` nadal wymusza komplet w trybie `affected`. Mapa potwierdza wykonane ścieżki, nie gwarantuje pokrycia przyszłych importów dynamicznych.

**Kontrola czułości.** `mutate.py` przyjmuje też pliki Pythona w `scripts/`. Pierwszy przebieg bazowy ujawnił, że dwa testy skryptów wymagają HEAD. Dla mutacji skryptów kopia tymczasowa dostaje własne repo Git. Po poprawce 41 i 101 passed w obu grupach bazowych, 6/6 detected w `tests/scripts/test_affected.py`. Pominięcie importu w funkcji wykrył `test_imports[function]`, zależności pośredniej `[star]`, rozwinięcia eksportu `[alias]`, brak kompletu dla nieznanego importu `test_unknown_import_or_syntax`, pominięcie nieśledzonego pliku `test_base_includes_committed_staged_unstaged_and_new`, brak reguły usunięcia `test_removed_or_moved[False]`. `check.py quick tests/scripts --slow` dało 101 szybkich i 14 wolnych passed, Ruff 11 bez zmian. Po dodaniu wyjątku dla testów skryptów wykryto 7/7 uszkodzeń (42 i 102 passed w grupach bazowych). Przywrócenie bezwarunkowego wyboru testów skryptów z podprocesami wykrył `test_script_subprocesses_do_not_force_unrelated_tests`.

**Zysk.** Intel Core i5-4460, GTX 1060, `dc0041f + uncommitted changes`. Skrypt poza repo odtworzył listy ścieżek z `git diff --no-renames` od rodzica pierwszego do ostatniego commita w tabeli i zastosował je do grafu po zmianie reguły dla testów skryptów (commit `a01d200`, analiza na `5a58677 + uncommitted changes`). Tabelę przeliczono z zapisanych czasów, bez ponawiania pełnego przebiegu. Czasy przed i po to sumy czasów przypadków JUnit w plikach z jednego `check.py full --sequential`, razem z setup i teardown. Czasy czterech procesów CPU sumują się, więc te liczby mierzą pracę testów. Czas rzeczywisty z uruchomieniem procesów, zebraniem i Ruffem podano osobno. Przed zmianą reguły dla testów skryptów dwa przebiegi `affected --sequential` korzystały z bieżącego kodu i historycznej listy zmian zamiast różnicy od dawnego commita aż do dziś.

| Zadanie | Commity | Zakres | Pliki z 204 | Przed (s) | Po (s) | Spadek |
|---|---|---|---:|---:|---:|---:|
| F6.2 | `f338d25–05fb491` | tokenizery | 39 | 1364,6 | 368,2 | 73,0% |
| F6.7a | `48bd21c–f678ab3` | generatory danych | 43 | 1364,6 | 499,7 | 63,4% |
| F7.1 | `3a52251–bfef749` | komplet, Trainer | 204 | 1364,6 | 1364,6 | 0,0% |
| F7.11 | `76ca88b–a8d08b6` | segmentacja i inicjalizator pakietu testów | 61 | 1364,6 | 698,5 | 48,8% |
| F7.12 | `5185e2b–14f94f4` | DDPM | 35 | 1364,6 | 389,6 | 71,4% |
| F7.12a | `cf117bb–76f3fec` | kroki DDPM | 35 | 1364,6 | 389,6 | 71,4% |
| F7.13a | `c2cd2e1–d04de76` | GAN | 41 | 1364,6 | 416,8 | 69,5% |
| F7.14 | `a4ffbf6–c922ecd` | komplet, plik BaseLoss | 204 | 1364,6 | 1364,6 | 0,0% |
| F7.14a | `4983e5d–6126fbc` | komplet, plik BaseLoss | 204 | 1364,6 | 1364,6 | 0,0% |
| F7.15a | `e6fd11a–9ecfe14` | Faster R-CNN i funkcje detekcji | 81 | 1364,6 | 697,6 | 48,9% |
| F7.16a | `fee580a–c70fdfe` | komplet, większość plików | 204 | 1364,6 | 1364,6 | 0,0% |
| F8.2 | `2bbb360–8af1cde` | komplet, recurrent_base.py | 204 | 1364,6 | 1364,6 | 0,0% |
| F8.5 | `ff35b2d–4eb5965` | komplet, ml/base.py | 204 | 1364,6 | 1364,6 | 0,0% |
| F8.6 | `4efc02a–5684988` | loadery tekstu | 37 | 1364,6 | 364,9 | 73,3% |

- F6.2 trwało 290 s (−59,1% wobec 709 s). CPU 3067, wolne CPU 84, GPU 741 passed.
- F7.11 trwało 417 s (−41,2%). CPU 3510, wolne CPU 123, GPU 993 passed. Pierwsza próba 430 s, 122 wolne CPU passed i 1 failed (K-984). Po zmianie zachowywania logów powtórzono kontrolę skryptów i F7.11. Oba pomiary zakończone sukcesem miały 0 failed/skipped/xfailed i Ruff 11 bez zmian.

**Punkt stopu D-260.** Spośród 14 zadań tylko F7.1 zmieniało `core/`, `amp/` lub `Trainer`. W pierwotnym pomiarze dla pozostałych 13 mediana spadła z 1364,6 do 851,9 s, czyli **o 37,6%**. Wliczono zmiany wspólnych klas bazowych, bo też występują poza rdzeniem. Cztery takie zadania i jedno z większością plików wymusiły komplet. Po zmianie reguły dla testów skryptów mediana tych samych 13 zadań wynosi **697,6 s (spadek o 48,9%)**. Koszt plików z grupy „zawsze” spadł z 520,5 do 364,1 s. To szacunki z sum czasów JUnit. Rzeczywiste czasy F6.2 i F7.11 powyżej dotyczą wcześniejszego wyboru. Właściciel przyjął regułę mimo nieosiągnięcia progu 50% (D-263). Z-305 odłożona.

### Z-306 — poprawki `check.py affected` (2026-12-29)

Claude Code, po przeglądzie F8.7a-C. Zmienione tylko `scripts/`, `tests/scripts/` i dokumenty.

- **K-1004.** Pusta różnica kończy się kodem 2 z podpowiedzią, także z `--list`. `test_affected_runs` dostał realną zmianę w dwóch przypadkach, w których wcześniej różnica była pusta (`empty markers`, `broken collection`). Oczekiwane wyniki bez zmian.
- **K-1005.** Nazwy `lunarlearn.*` w tekstach i łańcuchach atrybutów są krawędziami grafu. `pkgutil`, `os.system`, `popen`, `exec`, `eval` i `rglob` w testach oznaczają grupę „zawsze”, tak samo wywołanie funkcji biblioteki, która przez inne funkcje modułów dochodzi do `import_module`. Nazwa w `__init__.py` zaimportowana i nadpisana wiąże z całym plikiem. Rejestracja przy imporcie (`TABLE[...] = `, `register(...)`, `@register`) i `__subclasses__` w bibliotece dają komplet z powodem. Dziś takich miejsc nie ma.
  **Zostaje:** `import lunarlearn.pkg as p` i `p.moduł`, gdy `__init__.py` tego modułu nie importuje.
- **K-1006.** Ruff w `affected` porównuje z `--base`.
- **Sprawdzenie.** Liczba wybranych plików dla każdego modułu biblioteki i lista „zawsze” (34) są takie same jak przed zmianą. 16 przypadków nowych i zmienionych testów pada na skryptach z `a607771`, a przechodzi po poprawce.

### Przegląd F8.7a-C

Claude Code, 2026-12-29, zakres `5a58677`–`0200015` (3 commity Codexa, bez stopki). i5-4460 i GTX 1060. **Wybór nie pominął żadnego testu.** Dwie uwagi do poprawienia przed F8.8 (K-1004, K-1005), reszta drobna.

- **Pominięte testy.** Kopia poza repo, `0200015`, w każdym module `raise` na początku jednej funkcji, potem komplet testów CPU (szybkie i wolne, 4 procesy, ok. 4,5 min na moduł; plik kończył się na pierwszej porażce). Wszystkie pliki z porażką były w `affected --base HEAD --list`:

| Moduł i funkcja | Pliki z porażką | Wybrane z 204 | Pominięte |
|---|---:|---:|---:|
| `ml/tree/utils.py`, `_TreeNode.__init__` | 10 | 40 | 0 |
| `nn/transformer/utils/masks.py`, `_causal_mask` | 19 | 61 | 0 |
| `data/dataloader/collate.py`, `_stack_field` | 3 | 53 | 0 |
| `nn/optim/schedulers/linear_warmup.py`, `LinearWarmup.step` | 4 | 38 | 0 |
| `tokenizer/utils.py`, `compile_pattern` | 7 | 40 | 0 |
| `utils/state_file.py`, `save` | 15 | 50 | 0 |
| `train/models/detection/utils.py`, `box_iou_xyxy` | 2 | 81 | 0 |
| `nn/optim/optimizers/adam.py`, `Adam.step` | 31 | 72 | 0 |

  Obejmuje to też testy z podprocesami, których nie widziała mapa autora. Dodatkowo każda z 972 nazw `lunarlearn.*` w plikach testów (także w tekstach) prowadzi do modułu, którego zmiana wybiera ten plik. Mapy 3406 par nie powtarzano.
- **Przypadki spoza listy.** Dobrze: nowy eksport w `__init__.py`, `TYPE_CHECKING`, `getattr(pakiet, nazwa)`, przypisanie i `import *` w `__init__.py`, zmiana tylko w teście, zmiana pliku danych obok testu (komplet), inny katalog roboczy. Nieistniejące, puste i niebędące commitem `--base` oraz jego brak dają kod 2. Źle: `--base` równe HEAD (K-1004), rejestry i nazwy w tekście (K-1005).
- **Dopisane testy** (`tests/scripts/test_affected.py`, 13 przypadków, istniejące bez zmian). Z 22 własnych uszkodzeń dotychczasowe szybkie testy wykryły 6. Z pozostałych 16 nowe wykrywają 15: brak `loss.py`, `callback.py`, `basemetric.py`, `datasets.py` i `*_base.py` na liście wspólnych plików (5), zmiana przykładu bez kompletu, przykłady poza grafem, niejednoznaczna nazwa modułu, `__init__.py` eksportujący z innego pakietu, zacommitowane przeniesienie złożone w jeden wpis,
  komplet uruchomiony po ścieżkach, brak blokady `check full`, pominięta grupa wolnych CPU, pominięta grupa GPU, pusta grupa w komplecie uznana za sukces. Szesnaste (zignorowany błąd zebrania testów) wykrywa wolny test autora `test_affected_runs[broken collection]`, sprawdzone ręcznie, bo `mutate.py` uruchamia tylko szybkie testy.
- **Reguły.** AGENTS.md, szablony §5.1–§5.4 i §5.8, wstęp „Faza F8” i D-263 mówią to samo, a D-197, D-202 i D-259 pasują do nich jako wyjątki. Dwie drobne nieścisłości: D-195 pkt 1 dalej każe kończyć zadanie przez `check.py full`, a D-263 nie zapisuje, że go zmienia. Opis F8.7a w PLAN.md §4 wymienia testy z `subprocess` wśród uruchamianych zawsze, a od `a01d200` testy z `tests/scripts/` są wyjątkiem.
- **Kod 0 i pominięte testy.** Pominięte testy GPU dają kod 3, nieudane zebranie kod 1. Pominięty test CPU (np. brak pakietu) daje kod 0 z wypisaną listą, tak samo jak przed F8.7a, choć opis kodów mówi „every requested test ran”.
- **K-984.** Przebieg bez uszkodzeń zachował log porażki. Przyczyną nie jest limit czasu (wpis K uzupełniony).

### Przegląd F8.7-C, sesja 1

Claude Code, 2026-12-29, zakres `54e832d`–`47e7092` (4 commity Codexa, bez stopki). i5-4460 i GTX 1060. Pod `grr20oa4bnr9yy` ma stan `EXITED`, więc bez poda (D-090). Poważnych uwag brak. Kernel Adama i przełącznik są poprawne i zgodne z planem.

- **Kernel wobec wersji podstawowej.** Ok. 800 losowych przypadków w dwóch procesach: 0–4 osie (także puste), układ C, Fortran, z krokiem i odwrócony, float32 i float64, gradient float16 i innego typu, 6 postaci LR, ustawienia parametru i warstwy, licznik do 10^6, wartości skrajne (NaN, ±inf, subnormalne, bliskie końca zakresu).
  Wzorce NaN i inf identyczne, gradient nietknięty, dane zmienione w miejscu, inny typ gradientu zawsze idzie wersją podstawową. Sześć różnic ponad 1e-4 w float32 dotyczy wartości bliskich zera (znoszenie się cyfr). Wobec torch w float64 (40 konfiguracji AdamW, 20 kroków) średni błąd kernela 1,248e-7, a wersji podstawowej 1,249e-7.
- **Przełącznik.** `compare.py 5684988` z wyłączonymi kernelami: Adam i AdamW, z decay i bez, sześć kształtów, float32 i float64, CPU i GTX 1060, bitowo równe. Kroków M1–M3 tu nie powtarzano. Import bez CuPy działa, kernel powstaje dopiero przy pierwszym kroku. W krokach M1–M3 (rozmiary `quick`), bez AMP i z AMP, każdy parametr spełnia warunek kernela (cztery tablice float32).
- **Pomiary.** Liczby w tabelach sesji 1 są spójne: 14 uruchomień mniej na parametr, 75–86% i 10,8–16,7% zgadzają się z medianami, ta sama karta i ten sam host przed i po. Własny pomiar `compare.py 5fb772f fbdf374`, GTX 1060, i5-4460, jedna seria po 5 procesów, wszystkie `clear`:
  Adam 50×16k 17,88 → 2,098 ms, AdamW 50×16k 24,51 → 2,213 ms, Adam 1×1M 0,938 → 0,256 ms, Adam 50×16k z `lr_scale=0.5` 19,12 → 4,121 ms. Na CPU przy tych rozmiarach od −1,3% do +1,8%. Przy tablicach po kilka elementów sprawdzenie warunku kosztuje na CPU ok. 2–4 µs na parametr (+4–9%), bez znaczenia dla treningu.
- **K-1003 (drobne).** `beta1`, `beta2` albo `epsilon` ustawione po utworzeniu optymalizatora jako tablica CuPy innego typu niż wagi dają `TypeError` z kernelem, a w wersji podstawowej działają. D5 planu wymaga cichego powrotu.
- **Łatwy zysk.** `lr_scale` różne od 1 podwaja czas kroku z kernelem (4,12 wobec 2,10 ms), bo `_get_lr` mnoży tablicę LR osobnym uruchomieniem na każdy parametr. Propozycja razem z K-1003: Z-304.
- **Zakres.** Zmiany mieszczą się w planie, odstępstwa są w jego §7. Nowe nazwy publiczne to tylko dwie z D-257. Opisy commitów poprawne. Istniejące testy zmienione tylko przez listy stanu z D4.
- **Kontrola czułości** (`mutate.py --gpu`, 25 uszkodzeń: 5 z planu i 20 własnych, a `--kernels` w benchmarku osobno na kopii). Testy autora wykryły wszystkie 5 z planu, 13 własnych i benchmark. Niewykryte: pominięte `lr_scale` warstwy, `base_lr` warstwy, `base_lr` parametru przy skali 1, decay warstwy, LR z hosta zaokrąglone do float32, fabryka bez `cache`, tablicowa skala decay w kernelu. Z nowymi testami wszystkie `detected`.
- **Dopisane testy** (`tests/core/backend/test_kernels.py`, 21 przypadków GPU): `test_adam_layer_settings` (torch), `test_adam_extreme_gradients_and_views` (torch i wersja podstawowa), `test_adam_host_rate_keeps_double_precision`, `test_adam_kernel_is_built_once`, `test_adam_array_decay_scale_uses_reference_path`.

### F8.7 E, sesja 1 — weryfikacja końcowa (2026-12-29)

Kroki 1–4 zakończone. Punkt odniesienia `54e832d`, przełącznik `5fb772f`, Adam i AdamW `fbdf374`. Przebiegi `F8.7-verify`, RTX 4090, RunPod `grr20oa4bnr9yy`, AMD Ryzen 9 7950X, `nproc 13`, `fbdf374 (clean)` z logu. Czasy UTC. Przykłady z domyślnymi parametrami i `--device gpu`.

| Przebieg | Od–do | Wynik |
|---|---|---|
| M2, 8 epok | 17:07:39–17:08:23 | accuracy 82,23%, strata 0,564343 |
| M2 z AMP | 17:08:23–17:08:57 | accuracy 82,17%, strata 0,579756 |
| M3, 2000 kroków | 17:08:57–17:09:36 | strata walidacyjna 1,529850 |
| M3 z AMP | 17:09:36–17:10:22 | strata walidacyjna 1,519762 |
| `pytest -m gpu -q` | 17:10:22–17:15:10 | 13 241 passed, 21 956 deselected, 67 ostrzeżeń, 279,87 s |

Progi 70% i 1,9 spełnione w obu trybach. CuPy 14.3.0 ostrzega, że `cupyx.allow_synchronize(False)` wykrywa tylko część synchronizacji i ma zostać usunięte. W ścieżce kernela tablica LR z GPU trafia bezpośrednio do argumentu typu L. Po sesji brak działających zadań, pod RUNNING pozostawiony właścicielowi (D-090).

### F8.7 E, sesja 1 — Adam i AdamW

`5fb772f + uncommitted changes` na obu kartach. Dwie serie A/B, w każdej pięć par procesów na przemian `--kernels off` i `on`, `--models m2 m3 --amp both --ops adam`, domyślne rozgrzewki i powtórzenia. W komórkach Q1 / mediana / Q3 z pięciu median procesów, w ms. Nazwa AMP oznacza trening mieszany.

**RTX 4090, RunPod, AMD Ryzen 9 7950X, nproc 13**, `F8.7-adam`, 16:35:26–16:38:57 UTC, wersja z logu jak wyżej. Wszystkie przedziały rozłączne.

| Krok | 1 off | 1 on | 2 off | 2 on |
|---|---|---|---|---|
| Adam 1×1M | 0,0790/0,0790/0,0793 | 0,0197/0,0197/0,0198 | 0,0796/0,0797/0,0798 | 0,0198/0,0198/0,0199 |
| Adam 50×16k | 2,849/2,854/2,854 | 0,395/0,398/0,398 | 2,832/2,837/2,859 | 0,396/0,399/0,404 |
| Adam 200×4k | 11,309/11,399/11,429 | 1,548/1,562/1,569 | 11,335/11,342/11,549 | 1,568/1,569/1,575 |
| M2 | 8,788/8,829/8,890 | 7,578/7,587/7,617 | 8,794/8,805/8,816 | 7,654/7,660/7,663 |
| M2 AMP | 10,268/10,355/10,368 | 9,020/9,022/9,042 | 10,287/10,292/10,321 | 9,123/9,180/9,183 |
| M3 | 18,366/18,420/18,471 | 15,334/15,338/15,412 | 18,310/18,353/18,389 | 15,469/15,473/15,542 |
| M3 AMP | 21,721/21,748/21,890 | 18,686/18,711/18,725 | 21,662/21,734/21,787 | 18,694/18,866/18,894 |

Profil po zmianie, na tej samej RTX 4090 i hoście, bez AMP / z AMP. M2 na krok 648 / 775 uruchomień, suma 4,170 / 4,249 ms, Adam na hoście 0,222 / 0,222 ms. M3 odpowiednio 1361 / 1678, 7,225 / 6,476 ms i 0,429 / 0,430 ms. Spadek o 14 uruchomień na parametr (20 w M2, 50 w M3). Pliki w `/workspace/tmp/f87/adam/`, skrypt A/B w `/workspace/tmp/f87/ab.py` (argument to nowy katalog wyników).

**GTX 1060, Intel Core i5-4460**, `5fb772f + uncommitted changes`.

| Krok | 1 off | 1 on | 2 off | 2 on |
|---|---|---|---|---|
| Adam 1×1M | 1,260/1,265/4,364 | 0,315/0,315/0,324 | 1,202/1,213/1,214 | 0,315/0,323/0,334 |
| Adam 50×16k | 18,90/19,36/21,50 | 2,00/2,04/2,55 | 18,69/18,77/19,24 | 2,07/2,11/2,13 |
| Adam 200×4k | 77,40/83,24/83,70 | 8,42/8,49/8,92 | 76,96/77,01/77,13 | 8,70/8,86/9,02 |
| M2 | 75,57/76,12/80,64 | 63,40/66,85/67,90 | 72,69/72,73/77,86 | 63,51/64,88/70,94 |
| M2 AMP | 86,97/87,35/95,03 | 75,86/83,87/84,10 | 85,17/88,40/88,84 | 75,77/76,16/81,10 |
| M3 | 130,04/134,48/136,57 | 109,77/112,97/465,69 | 125,10/127,61/142,41 | 104,90/105,43/111,14 |
| M3 AMP | 154,97/405,19/526,54 | 131,17/139,55/148,78 | 148,80/149,53/149,64 | 129,73/130,63/137,48 |

W pierwszej serii M3 bez AMP przedziały nachodzą na siebie. Dodatkowe 5 par dla samego M3 dało 122,89/123,32/124,86 → 104,45/104,74/105,00 ms bez AMP oraz 475,65/485,95/486,41 → 454,82/456,28/459,36 ms z AMP. Na GTX 1060 czasy M3 z AMP mocno się wahają między seriami, więc porównujemy wyłącznie w obrębie serii.

**D9 spełnione.** Kernel zostaje. Na RTX 4090 Adam krócej o 75–86%, kroki modeli o 10,8–16,7%. Na GTX 1060 żadna mediana nie wzrosła. Przy domyślnej skali globalnej stopy uczenia pomijamy mnożenie przez 1 na GPU. Dla pozostałych ustawień działa `_get_lr`. Przy tablicowym decay, różnych typach albo bez obsługi kerneli zostaje dotychczasowe `step`.
`quick tests/core/backend tests/nn/optim --gpu --slow` 1155 CPU, 7 wolnych CPU i 286 GPU, 0 failed/skipped/xfailed. Ruff 11 bez zmian. `compare.py 5684988` ponownie bitowo zgodny przy wyłączonych kernelach (jak w kroku 2).
`mutate.py --gpu` wykrył 5/5. `test_adam_five_steps[shape0-float32-Adam]` wykrył zamianę β₁ z β₂, epsilon pod pierwiastkiem, brak c1 i zapis do kopii. Wariant AdamW wykrył decay po aktualizacji.

### F8.7 E, sesja 1 — przełącznik

`54e832d + uncommitted changes`, GTX 1060, Intel Core i5-4460. `quick` 191 CPU i 26 GPU. `compare.py 5684988` z wyłączonymi kernelami, 4 procesy na wersję, bitowo zgodne Adam i AdamW na CPU i GPU oraz kroki M1–M3 na CPU (małe kształty benchmarku, logity, strata i wagi).
Pierwsze `full` równolegle wyczerpało pamięć (CPU 21 712 passed, 10 failed i 59 errors w NumPy i OpenBLAS, wolne CPU 153 i GPU 13 195 passed). Bez zmiany kodu `full --sequential` 21 781 CPU, 153 wolne CPU i 13 195 GPU passed, 0 failed/skipped/xfailed. Ruff 11 bez zmian.

### F8.7 E, sesja 1 — punkt odniesienia (2026-12-29)

RTX 4090, RunPod `grr20oa4bnr9yy`, AMD Ryzen 9 7950X, `nproc 13`, CuPy 14.3.0, `992f326 (clean)` z logu `F8.7-base` (biblioteka jak w `5684988`). 16:06:13–16:09:41 UTC, karta wolna przed pomiarami.
Wszystkie pary poniżej bez AMP / z AMP. Mediana kroku w ms z 30 powtórzeń po 5 rozgrzewkach. M2–M3L to mediana z pięciu osobnych procesów. Profile hosta i ślady Nsight z osobnych przebiegów, suma czasów kerneli i liczba uruchomień z `CUPTI_ACTIVITY_KIND_KERNEL` podzielone przez 30.

| Model | Krok | Adam na hoście (ms) | Uruchomienia na krok | Kernele (ms/krok) |
|---|---:|---:|---:|---:|
| M2 | 8,788 / 10,210 | 1,418 / 1,416 | 928 / 1055 | 4,482 / 4,551 |
| M3 | 18,218 / 21,507 | 3,237 / 3,248 | 2061 / 2378 | 7,980 / 7,213 |
| M3L | 88,370 / 61,645 | — | — | — |
| ConvNeXt-T, 8 | 82,690 / 83,453 | — | — | — |
| MobileNetV2, 16 | 63,756 / 71,194 | — | — | — |
| ResNet-18, 32 | 50,172 / 48,342 | — | — | — |

Na wolumenie `/workspace/tmp/f87/vision.py` (z katalogu repo `PYTHONPATH=$PWD python /workspace/tmp/f87/vision.py`, opcja `--off`) używa `benchmark.time_training`, danych syntetycznych 224×224, 1000 klas i Adama 0,001. Jeden proces. MobileNetV2 z AMP zgłosił 7 przepełnień skalera, pozostałe modele obrazowe 0.
W `/workspace/tmp/f87/base/` są pliki JSON i ślady. Pierwszy proces Nsight zakończył się kodem 143 po zapisie M2 bez AMP, pozostałe z `--capture-range-end=stop`.
Z `--suite ops` (ms, 20 powtórzeń) Adam dla 1×1M, 50×16k i 200×4k odpowiednio 0,0831, 2,7532 i 11,0743. Wybrane pary forward + backward z `ops.json` w ms:

| Operacja | Bez AMP | Z AMP |
|---|---|---|
| Conv2D M2 conv2 | 0,3110 + 0,2341 | 0,3016 + 0,2259 |
| LayerNorm M3 | 0,1310 + 0,1657 | 0,1381 + 0,1689 |
| GELU M3 FFN | 0,2190 + 0,4957 | 0,2802 + 0,4655 |
| Softmax M3 | 0,1005 + 0,0947 | 0,1027 + 0,0944 |

### F8.6 — 20 Newsgroups i IMDB (2026-12-29)

Codex, K-913, Z-253, D-205. Testy `4efc02a`, naprawa w kolejnym commicie F8.6. Istniejący katalog podziału w `raw` lub `aclImdb` ma pierwszeństwo, działa też bez archiwum. Loader go nie usuwa ani nie tworzy. Dla brakujących podziałów wystarczy zweryfikowane tar.gz. Jeden przebieg po archiwum, potem sortowanie nazw plików w klasie. IMDB pomija `unsup`, dla `all` zachowuje train przed test. Podpis `TwentyNewsgroupsDataset(root_dir, …)` bez zmian. Z katalogu nadal czyta pliki na żądanie. Dla archiwum trzyma wybrane teksty w pamięci, w `samples` są wtedy teksty z etykietami zamiast ścieżek z etykietami.

Pierwsze wywołanie domyślne (train), Windows, i5-4460, E:, Python 3.12. Po jednym pomiarze z pobranym archiwum w nowym katalogu, z kontrolą MD5, bez czasu sieci. Podczas pomiarów starego kodu trwała też praca nad testami. SHA-256 z reprezentacji wszystkich par (tekst, etykieta) zgodne przed i po dla obu zbiorów. Pamięć to suma `sys.getsizeof` tekstów po dekodowaniu, bez kontenerów i buforów.

| Zbiór | Przed (`4eb5965`) | Po (`4efc02a + uncommitted changes`) | MiB train / test |
|---|---:|---:|---:|
| 20 Newsgroups | 143,77 s | 1,51 s | 21,48 / 13,46 |
| IMDB | 444,23 s | 6,21 s | 32,65 / 31,91 |

Przed zmianą IMDB sonda pełnego odczytu obu podziałów z tar.gz zajęła 7,21 s, więc zysk uzasadniał tę samą zmianę. Test `network` 20 Newsgroups z pełnym pobraniem i porównaniem 11 314 + 7532 tekstów z archiwum przeszedł. Moduł L2 bez zmiany. `check.py quick tests/data/datasets --gpu`, i5-4460 i GTX 1060, przed (`4eb5965 + uncommitted changes`) CPU 164 passed i 4 xfailed K-913, po (`4efc02a + uncommitted changes`) 168 passed, GPU po 92 passed, Ruff po 11.

`mutate.py` 9/9 detected. Dla każdego zbioru `test_text_file_order[…-directory]` wykrył kolejność z listdir oraz pominięcie starego cache, a `[…-archive]` brak sortowania plików archiwum. Pominięcie części testowej wykryły `test_text_options[cpu]` (20 Newsgroups) i `test_loader[cpu-imdb_reviews]`. Etykiety według kolejności klas w tar wykrył `test_loader[cpu-20newsgroups]`. Bez nowych K i Z.

### F8.5 — optymalizacje poza rdzeniem

`scripts/compare.py`, float32, i5-4460 i GTX 1060, po dwa przebiegi po 5 procesów na wersję. Poniżej mediany w ms przed → po. Z-180, Z-211 i pierwsza wersja Z-218 mierzone względem `f7f87ad` na `f7f87ad + uncommitted changes` w niezależnych ścieżkach kodu.

- Z-180. Wycofano `xp.where` na GPU dla 200 parametrów po 4096 elementów mimo bitowej zgodności kroku (dwie niezależne kopie stanu, także zerowe wagi i gradient), bo LAMB na GTX 1060 170,6 → 141,4 i 173,2 → 142,3 (−17,1/−17,9%), AdaNorm 155,3 → 137,1 i 160,1 → 141,3 (−11,7/−11,7%) dały `clear` poniżej 20%, a na CPU odpowiednio 10,94 → 10,86 i 11,10 → 10,89 oraz 11,20 → 11,31 i 11,05 → 11,27.

- Z-211. Wycofano dodatkowy wiersz wag w limicie bloku mimo bitowo zgodnych cech, progów i ważności w `DecisionTreeRegressor.fit(max_depth=3)` z wagami, bo dla 300×10 i 4000×32 na GTX 1060 uzyskano odpowiednio 28,57 → 27,87 i 28,63 → 27,29 oraz 30,60 → 29,10 i 30,07 → 30,48 (tylko mały przypadek dwa razy `clear`, −2,4/−4,7%), na CPU 2,091 → 2,081 i 2,102 → 2,083 oraz 32,92 → 33,17 i 33,13 → 32,52.

- Z-218. `KMeans.fit` 2000×20, k=50, n_init=1, max_iter=20. Wersja pośrednia `fae69ca` na GTX 1060 100,4 → 62,83 i 101,1 → 63,91, CPU 27,89 → 28,15 i 28,07 → 28,17. Sonda `cupyx.allow_synchronize(False)` wykryła odczyt hosta wewnątrz CuPy randint przy pierwszym centrum. Po zmianie na jeden wektor losowań jednostajnych sonda przeszła dla próbek identycznych i różnych. Następne centra wybiera `searchsorted` na sumie skumulowanej float64, przy sumie zero rozkład jest jednostajny.
- Z-218 po poprawce, `f7f87ad` → `fae69ca + uncommitted changes`, te same rozmiary. CPU 27,85 → 28,23 i 28,57 → 28,64 (rozrzut, centra i etykiety bitowo zgodne). GTX 1060 103,0 → 63,82 i 100,8 → 64,83 (−38,0/−35,7%, oba `clear`). Na GPU inne losowanie przy tym samym ziarnie (D-171), powtarzalne, 1932/2000 etykiet innych niż przed zmianą.
- `check.py quick --gpu` na `f7f87ad + uncommitted changes` po wycofaniu Z-180 i Z-211 (optymalizatory, drzewa, ensemble, KMeans). CPU 1324, GTX 1060 345 passed, 0 failed/skipped/xfailed. Ruff 11 bez zmian.

- Z-227. `DBSCAN.fit`, `f7f87ad` → `fae69ca + uncommitted changes`. Normy wierszy C liczone raz na przejście po blokach. Obiekt wierszy z normami zachowuje dwuargumentowe wywołanie w DBSCAN (bezpośrednie przekazanie trzeciego argumentu nie działało z dwiema funkcjami zastępczymi w czterech testach CPU). Wspólna funkcja w `ml/base.py` przyjmuje opcjonalne `C_sq`. Etykiety i indeksy punktów rdzeniowych bitowo zgodne. D-177 dopuszcza zysk poniżej 20%.

| Dane | i5-4460, ms | GTX 1060, ms |
|---|---|---|
| 1600×2 | 43,18 → 41,47 i 41,87 → 40,44 | 20,27 → 20,46 i 20,57 → 20,59 |
| 1600×100 | 41,97 → 35,14 i 40,50 → 35,00 (−16,3/−13,6%, oba `clear`) | 13,15 → 13,70 i 13,02 → 13,11 (+4,1% tylko raz `clear`) |

- `check.py quick --gpu` po poprawkach, `fae69ca + uncommitted changes` (cluster, neighbors, segmentacja). CPU 215, GTX 1060 80 passed, 0 failed/skipped/xfailed. Ruff 11 bez zmian.

- Z-299. `DeepLabV3Plus(depth=2, filters=4, num_classes=3)`, eval, 2×3×32×32, `fae69ca` → `fae69ca + uncommitted changes`. Oddzielny backward na zachowanym grafie, z zerowaniem gradientów. Wyjście i gradienty bitowo zgodne dla skończonych danych. Sonda CPU i GTX 1060 na tej wersji, piksele [[1, 2], [3, inf]]. Interpolacja 2×2 → 2×2 dawała cztery NaN, teraz wynik to wejście i gradient jedynek pozostaje bez zmian. D-250 znosi próg 20%.

| Przebieg | i5-4460, ms | GTX 1060, ms |
|---|---|---|
| forward | 11,90 → 11,93 i 11,78 → 11,47 | 28,25 → 26,37 i 27,62 → 26,91 (oba `clear`) |
| backward | 9,850 → 9,579 i 9,781 → 9,591 (oba `clear`) | 30,31 → 29,25 i 30,45 → 29,97 |

Poziomy weryfikacji bez zmian. Bez zmian testów, nowych K i propozycji Z.

### F8.4a — skrajne dane i typ obliczeń AMP

Codex, 2026-12-29, i5-4460 i GTX 1060, bez poda (D-249). Z-301 i Z-303 zrealizowane. Bez zmian publicznego API.

| Problem | Testy → naprawa | Nowe testy CPU / GPU na `20804b1 (clean)` |
|---|---|---|
| DBSCAN (K-1000) | `8684426` → `9867fa6` | 4 / 4. DBSCAN mierzy odchylenia na połówkach wartości. Gdy g ≥ 1, zaokrągla w jednostce g. Przy g < 1 pomija skalowanie średnich, dla których odstęp między kolejnymi liczbami już wynosi co najmniej g. Etykiety, rdzenie i próbki zgodne ze scikit-learn w float64, także na siatce. |
| MinMaxScaler (K-1001) | `51ce564` → `9cf1bc8` | 2 / 2. MinMaxScaler dla 8e37 zgodny na obu urządzeniach, dla 1e38 zgodny na CPU. Na GPU zerowa skala dodatniej rozpiętości daje ValueError przed zmianą modelu. Osobna kontrola zera kosztuje jeden dodatkowy odczyt na fit. |
| Regresja (K-766) | `33ae994` → `eb75fb6` | 11 / 11. Jeden dzielnik dla całego drzewa, bo wagi są mniejsze od 1. Powrót do jednostek y obejmuje wartości węzłów i wykładnik ważności cech. Las ogranicza sumę na podstawie największego modułu y. Boosting skaluje średnią początkową. Wyniki wobec scikit-learn w float64, bootstrap według D-256. |
| AMP (K-1002) | `0cfe0c1` → `20804b1` | 0 / 1. Osobny stan AMP dziedziczy typ obliczeń i zaczyna od skali początkowej. Iloczyn macierzy w float32 w obu przebiegach, identyczne W i b, otwarty krok zachowany. |

**Kontrola czułości** (`mutate.py --gpu`, `20804b1 (clean)`, CPU i GTX 1060). Bez uszkodzeń w tests/ml 2533 CPU i 925 GPU passed. Wszystkie 8 uszkodzeń `detected` w podanych plikach.

| Uszkodzenie | Test |
|---|---|
| Bez skalowania zwykłych oraz osobno ważonych średnich drzewa | `test_large_target_means`, ends0 z weighted=False i True |
| Bez skalowania sumy w lesie | `test_large_bootstrap_targets`, signs0 |
| Bez skalowania średniej początkowej boostingu | `test_large_initial_mean`, sign=1 |
| DBSCAN mnoży zaokrągloną średnią przez g | `test_extreme_coordinates`, rounded |
| DBSCAN odejmuje X − mean bez zapasu | `test_extreme_coordinates`, outlier |
| Bez kontroli zera w scale_ | `test_minmax_subnormal_reciprocal`, GPU |
| Bez przeniesienia compute_dtype | `test_pending_step_keeps_autocast_dtype`, GPU |

**Pomiar** (`compare.py`, `b382551 (clean)` → `20804b1 (clean)`, dwie serie po 5 procesów na wersję). Mediany w ms, i5-4460 i GTX 1060. Float32, X 512×8 z rozkładu normalnego, y = x₀ + x₁x₂, drzewo głębokości 4, las i boosting po 3 drzewa głębokości 2, predykcja lasu na 16 384 wierszach. DBSCAN eps=2. Wszystkie wyniki bitowo równe na każdym urządzeniu, w tym struktury, wartości węzłów i ważności cech. W drugiej serii dodatkowo zgodne drzewo z wagami abs(y) (głębokość 2) i jego predykcje.

| Operacja | CPU I | CPU II | GTX 1060 I | GTX 1060 II |
|---|---|---|---|---|
| DBSCAN fit | 5,300 → 5,515 | 5,545 → 4,973 | 17,45 → 17,09 | 16,69 → 17,02 |
| Drzewo fit | 4,803 → 4,706 | 4,599 → 4,673 | 65,58 → 65,89 | 64,77 → 66,55 |
| Las fit | 4,212 → 4,250 | 4,047 → 4,187 | 58,67 → 62,78 | 58,90 → 60,39 |
| Las predict | 2,687 → 2,785 | 2,662 → 2,666 | 2,862 → 2,814 | 2,828 → 2,802 |
| Boosting fit i predict | 4,945 → 5,030 | 5,085 → 4,846 | 57,50 → 58,48 | 57,04 → 58,82 |
| MinMaxScaler fit i transform | 0,1431 → 0,1540 | 0,1413 → 0,1547 | 1,675 → 1,945 | 1,700 → 2,057 |

Tylko MinMaxScaler ma zgodne `clear` w obu seriach (CPU +7,6% i +9,5%, GPU +16,1% i +21,0%). To koszt odrzucania zerowej skali. DBSCAN na CPU ma przeciwne znaki. Pozostałe pomiary nie dają dwóch zgodnych `clear`. Bez osobnej optymalizacji.

Poprawiono też zakres ziaren w komentarzu DDPM i podział wiersza w docstringu FreezeManager.

### F8.4 — gradienty, historia, detekcja, DDPM i skrajne dane

Poziomy w §3 i publiczne API bez zmian. Testy i naprawy w oddzielnych commitach. K-998 obejmuje wyłącznie docstringi. Wszystkie podane tu pomiary GPU wykonano na GTX 1060 z i5-4460.

| Zakres | Testy → naprawa | Wynik kontroli po naprawie, CPU / GPU | Co sprawdzono |
|---|---|---|---|
| F8.4 K-997, K-998 | `9d4275f` → `90e5bae`, dokumentacja `544dc57` | 109 / 7 | D-252 i D-253. `gradient_check` pomija `Parameter.frozen`, a sam znacznik warstwy nadal pozwala wykryć odłączoną wagę. |
| F8.4 K-994 | `c9662be` → `0ed5222` | 61 / 29 | Kopia LR na urządzeniu przed hookiem. Po trzech zmianach w miejscu historia ma 0,1, 0,05, 0,025. Pełna kontrola przed commitem poniżej. |
| F8.4 K-995 | `3cea709` → `6155f5c` | 76 / 19 | D-203. Detekcja korzysta z ramek na hoście przy wyborze i dekodowaniu, dlatego akceptujemy też NumPy. Obie ścieżki przenoszą odłączone współrzędne na urządzenie cech. Tablice już na miejscu pozostają bez kopii. Sprawdzone wartości, gradient cech i wynik detektora. |
| F8.4 Z-295 | `2e59b01` → `890310a` | 59 / 43 i 2 wolne CPU | Średnia ze 128 par, pozostałe warunki bez zmian (D-249). |
| F8.4 K-766 | `d079345` → `0a1fc2f` | 344 / 192, po zmianie Imputera 214 / 161 w dwóch plikach | Dzielnik kolumny 1 albo potęga dwójki większa niż 2n. Zachowany drugi przebieg D-154. Kontrola stanu przed przypisaniem. Wzorzec sklearn w float64 po zaokrągleniu wejść do float32. D-254. |
| F8.4 K-767 | `920b5a6` → `1e5d55a` | 40 / 5 | Dwa czyste liście dają reszty (1−lr)ᵐ y. Dla lr=1000 przepełnienie w kroku 13. Dodatkowy odczyt tylko przy błędzie drzewa i raz po pętli. |
| F8.4 K-769 | `4f87aed` → `7adf2b6` | 429 / 252 | Po zapełnieniu pamięci NaN obie precyzje dawały NaN w `_matrix_sqrt`. Wspólne `utils/linalg.py` wybiera moduł tablicy. Publiczny FID przenosi momenty na CPU, więc test wywołuje też sam pierwiastek dla macierzy CuPy przy aktywnym CPU. |
| F8.4 K-778 | `aba182e` → `1ec7ce7` | 24 / 17 i 2 wolne CPU | Po wyjątku `update_scale()` zwalnia model, ponowny fit działa. Gdy użytkownik ma otwarty krok, fit używa osobnego stanu AMP i w finally przywraca poprzedni. Wcześniej także udany fit kończył cudzy krok. |

Wersje kontroli częściowych to odpowiednie commity testów + uncommitted changes. Pełna kontrola przed naprawą K-994 na `c9662be + uncommitted changes` trwała 435 s. Przeszło 21 719 CPU, 153 wolne CPU i 13 135 GPU, 0 failed/skipped/xfailed. Ruff 11 bez zmian.

#### DDPM, Z-295

Skrypt poza repo na `0ed5222 + uncommitted changes` (zmiany w testach detekcji). CPU float64, GTX 1060 float32. W każdym treningu 2000 kroków, próbki po 512 punktów. Porównanie sparowane na jednym modelu. Pierwszych 5 par daje starą bazę, wszystkie 128 nową. Generator NumPy danych jest niezależny od próbkowania modelu (seed 123), więc te same próbki EMA służą obu porównaniom. Baza identyczna dla obu urządzeń. Rozstęp między ziarnami spadł z 0,039858 do 0,003615, około 11 razy.

| Ziarno | Baza CPU i GPU przed | Po | EMA CPU przed | Po | EMA GPU przed | Po |
|---|---:|---:|---:|---:|---:|---:|
| 2026 | 0,057055 | 0,078292 | 0,091392 | 0,091392 | 0,127775 | 0,127775 |
| 2027 | 0,079751 | 0,081660 | 0,088880 | 0,088880 | 0,109951 | 0,109951 |
| 2028 | 0,089328 | 0,080317 | 0,080058 | 0,080058 | 0,083677 | 0,083677 |
| 2029 | 0,080861 | 0,078421 | 0,110313 | 0,110313 | 0,121608 | 0,121608 |
| 2030 | 0,062951 | 0,081270 | 0,092295 | 0,092295 | 0,116442 | 0,116442 |
| 42 | 0,096913 | 0,081906 | 0,080230 | 0,080230 | 0,099978 | 0,099978 |
| 7 | 0,065758 | 0,079377 | 0,084778 | 0,084778 | 0,094649 | 0,094649 |
| 123 | 0,078368 | 0,079009 | 0,097933 | 0,097933 | 0,099649 | 0,099649 |

Próg 2·baza spełniało 15/16 prób, po zmianie 16/16. Oba progi skupisk spełnia 16/16. K-999 dotyczy osobnego warunku EMA ≤ energia bieżąca. Test L3 pozostaje na ziarnie 42.

#### Zgodność i czas

`compare.py`, mediana 5 procesów w ms, i5-4460 i GTX 1060, float32. Stan sprzed zadania `aebaf7d` (clean) wobec `d079345 + uncommitted changes` dla fit oraz `aba182e + uncommitted changes` dla M1–M3. W każdym wierszu wyniki bitowo równe na obu urządzeniach. Gwiazdka oznacza `NOT CLEAR`. To pomiary kosztu napraw, bez osobnej optymalizacji.

| Przypadek | CPU przed → po | GPU przed → po |
|---|---:|---:|
| LinearRegression | 0,9464 → 1,040 | 3,378 → 3,848 |
| KMeans | 2,245 → 2,247 * | 9,713 → 10,46 |
| PCA | 6,235 → 6,172 * | 5,874 → 6,302 * |
| GaussianNB | 0,9415 → 1,053 | 3,754 → 4,166 |
| StandardScaler | 0,7472 → 0,8588 | 1,669 → 2,368 |
| Imputer | 1,083 → 1,474 | 24,24 → 24,76 * |
| MinMaxScaler | 0,2333 → 0,2523 | 0,7662 → 1,224 |
| KNNClassifier | 0,3911 → 0,5342 | 1,652 → 2,294 |
| M1 | 2,679 → 2,565 | 4,411 → 4,405 * |
| M2 | 29,49 → 31,86 | 29,15 → 28,28 * |
| M3 | 40,34 → 37,87 * | 78,45 → 78,28 * |

- Fit na 2048×32, trzy grupy, KMeans z jednym startem i do 4 iteracji, PCA z 6 składowymi. Dodatkowe redukcje i kontrola skończoności kosztują czas, zwłaszcza w krótkich fit. Pierwsza wersja Imputera liczyła skalę w pętli (1,722 i 37,68 ms). Wersja końcowa liczy wszystkie skale przed pętlą.
- M1–M3 według przykładów 01–03 w eval, wyjście, entropia krzyżowa i gradienty wag. Wejścia 8×1×28×28, 3×3×32×32, 2×16 tokenów ze słownika 65. Jedna seria nie rozstrzyga o zmianie szybkości (D-195).

#### Kontrola czułości

11/11 `detected`. `mutate.py --gpu` na `aba182e + uncommitted changes`, wybór nowych testów przez `-k`. Dla Z-295 na `d079345 + uncommitted changes` skrypt poza repo przekazał obiekt Fault do tego samego mechanizmu `mutate.py`, bo parser TOML przyjmuje wyłącznie ścieżki biblioteki.

| Uszkodzenie | Test, który je wykrył |
|---|---|
| Sprawdzanie zamrożonych wag, pomijanie każdego braku gradientu, pomijanie wag warstwy z `layer.frozen` (3) | `test_gradient_check_freezing` (module, module, layer) |
| Historia przechowuje referencję | `test_history_snapshots_learning_rate` |
| Konwersja tylko w RoIAlign | `test_proposal_device[True-numpy]` |
| Jedna para w bazie | `test_energy_baseline` |
| Średnia bez skalowania | `test_large_representable_mean[StandardScaler-cpu]` |
| Komunikat bez learning_rate | `test_divergent_residuals[13-cpu]` |
| _eigh wybiera backend.xp | `test_fid_zero_covariance_after_nan[float32]` |
| Brak update_scale po wyjątku, zakończenie kroku użytkownika (2) | `test_interrupted_amp_fit` (False, True) |

### Przegląd F8.4-C

Claude Code, 2026-12-29, zakres `9d4275f`–`5c38dd4` (18 commitów Codexa, bez stopki). i5-4460 i GTX 1060, bez poda (D-249). Naprawy K-994, K-995, K-997, K-998, K-767 i K-769 są poprawne i usuwają przyczynę. K-766 i K-778 mają luki opisane niżej. Diff testów w commitach napraw to usunięte markery xfail i zmiany zatwierdzone przez właściciela (D-249, D-254).

- **K-1000 (poważne).** `DBSCAN` w float32 bez wyjątku daje złe etykiety dla cech blisko końca zakresu. Stała kolumna 3e38 obok kolumny o rozpiętości 3e38 albo jedna próbka −2e38 przy reszcie ok. 2e38: zgodność ze scikit-learn (ARI) 0 zamiast 1, CPU i GTX 1060. Przed F8.4 psuło się już od ok. 1e37, więc zakres błędu zmalał, ale nie zniknął.
- **K-1001 (poważne).** `MinMaxScaler` na GPU dla rozpiętości cechy od ok. 8,5e37 ma `scale_ = 0`, a `transform` zwraca stałą. Bez wyjątku. Istniało przed F8.4, test K-766 kończy się na 3e37. Na CPU wynik poprawny.
- **K-1002 (drobne, skutek `1ec7ce7`).** `LogisticRegression.fit` wywołany przy otwartym kroku AMP użytkownika gubi typ z `autocast(dtype=…)`.
- **Historia LR.** 30 konfiguracji 22 klas schedulerów przez `Trainer`, przebieg ciągły, kontynuacja i wznowienie ze stanu: wartości jak z PyTorcha albo wzoru (CPU float64 rtol 1e-12, GTX 1060 float32 rtol 2e-6). Zmiana w miejscu w hooku `on_epoch_start`, `on_batch_end`, `on_validation_end` i `on_epoch_end` też, a zapisany wcześniej stan się nie zmienia. `LRFinder` między epokami i w hooku nie rusza LR ani historii. Schedulery metryczne (`ReduceLROnPlateau`, `AdaS`) działają przed wpisem, więc rekord epoki ma już LR następnej epoki. Tak było przed F8.4, docstring o tym nie mówi.
- **Warunek energii DDPM.** Osiem ziaren z tabeli F8.4, CPU i GTX 1060, próg 0,157–0,163. Predyktor zerowy: energia 3,63–3,65. Najlepszy predyktor liniowy (rozkład normalny o wariancji danych): 0,26–0,30. Oba odrzucone na każdym ziarnie, także przez warunki skupisk. Pierścień bez skupisk (0,095–0,125) przechodzi przez energię i odrzucają go tylko warunki skupisk, więc trzeba zachować oba. Próbka bez jednego z ośmiu skupisk (0,149–0,220) na ziarnie 2030 mieści się w progu. Dla ziarna testu (42) nowy próg 0,163 ją odrzuca, a stary 0,194 przepuszczał.
- **Cechy 1e30–3,4e38 w float32** wobec scikit-learn w float64, 17 estymatorów, CPU i GTX 1060. `_column_mean`: błąd do 3e-8 największej wartości, także dla n od 1 do 65 537. StandardScaler, Imputer i KNN zgodne w całym zakresie (KNNRegressor dla 1500 próbek różni się do 1e-2 przez remisy zaokrągleń, tak samo dla cech rzędu 1). MinMaxScaler zgodny na CPU, z `ValueError` dla rozpiętości ponad 3,4e38. Modele liniowe, PCA, IncrementalPCA, LDA, GaussianNB, KMeans, MiniBatchKMeans i GaussianMixture zgłaszają `ValueError` z `_check_finite_state`, bo kwadraty cech nie mieszczą się w float32 (D-174). Bez wyjątku mylą się tylko przypadki K-1000 i K-1001.
- **`gradient_check`.** GPT-2 z LoRA, BitFit, adapterem i promptem, MLP z LoRA i BitFit, Dense i Conv2D z `WeightNorm` (zamrożony kierunek, uczone g): `True` dla poprawnego modelu, `False` dla gradientu ×1,01, z odwróconym znakiem i odłączonego, dla każdej uczonej wagi. Wyjątek to bias klucza `bk`: wektor dodany do wszystkich kluczy przesuwa tak samo wszystkie wyniki zapytania, więc jego gradient to dokładnie 0 i skalowanie go nie zmienia.
- **Kontrola czułości** (`mutate.py --gpu`, 28 uszkodzeń: 10 z promptu i 18 własnych, a jedenaste z promptu, bazę DDPM z jednej pary, sprawdzono osobno na kopii). Testy autora wykryły wszystkie 11 z promptu i 10 własnych. Niewykryte: ujemne kolumny w `_mean_scale`, stały dzielnik 128, dzielnik 2n+1, komunikat o `learning_rate` przy każdym błędzie drzewa, LR sprzed schedulera metrycznego, LR z pierwszej epoki, `except Exception` zamiast `BaseException`, pominięcie g i wag o nazwach z `.norm`. Z nowymi testami wszystkie `detected`.
- **Dopisane testy:** `test_history_follows_the_scheduler`, `test_gradient_check_covers_every_trained_weight`, `test_means_at_the_end_of_the_range`, `test_ctrl_c_during_an_amp_step`, `test_invalid_tree_option_is_not_divergence`.
- **Pomiar** (`compare.py aebaf7d 5c38dd4`, jedna seria po 5 procesów, fit na 2048×32, CPU / GTX 1060). Wyniki bitowo równe, wszystkie różnice `clear`: StandardScaler +14% / +41%, MinMaxScaler +5% / +54%, Imputer +34% / +3%, KNNClassifier +36% / +40%, GaussianNB +11% / +17%, LinearRegression +19% / +26%. Potwierdza tabelę F8.4. To najwyżej 0,4 ms na CPU i 0,9 ms na GPU na `fit`, koszt poprawności. Łatwego zysku w zakresie nie znaleziono.
- **Drobne, bez K.** (1) Komentarz w `tests/train/models/test_ddpm.py:350` ma „2026?2030” zamiast myślnika. (2) Docstring `FreezeManager` ma jedną niezawiniętą, bardzo długą linię. (3) Osobny stan AMP w `LogisticRegression.fit` zaczyna od początkowej skali, a nie od skali użytkownika, więc przy dużych gradientach pierwsze kroki mogą zostać pominięte.

### Przegląd F8.3-C

Claude Code, 2026-12-29, zakres `48af41e`–`7976b82` (4 commity Codexa, bez stopki). i5-4460 i GTX 1060, bez poda (D-249). Naprawa K-996 jest poprawna i usuwa przyczynę. Jedna poważna uwaga: skutek uboczny w `gradient_check` (K-997). Diff testów w commicie naprawy to wyłącznie usunięte markery xfail. Dwie zmiany istniejących testów w `48af41e` zgadzają się z D-252.

- **K-997 (poważne).** `gradient_check` zwraca `False` dla poprawnego modelu z zamrożoną wagą. `train/callbacks/gradient_check.py:54` pomija tylko parametry z `requires_grad=False`, a linia 68 traktuje brak gradientu jak 0 i porównuje go z niezerową różnicą skończoną. `Sequential(Dense(5, tanh), Dense(2))` z zamrożoną pierwszą warstwą: `True` na `48af41e`, `False` na `7976b82`. Żaden test tego nie sprawdzał. Propozycja Z-300.
- **Zoo (D-203).** 31 konfiguracji: małe wersje wszystkich rodzin zoo, z głowicami RPN i Fast R-CNN osobno. Trzy podzbiory uczone (ostatnia warstwa, tylko pierwsza waga, losowe ok. 30%), dwa kroki SGD, `48af41e` wobec `7976b82`. CPU float64: straty, gradienty uczonych wag i wszystkie wagi bitowo równe. GTX 1060 float32: różnice tej samej wielkości co między dwoma przebiegami tej samej wersji. Żadna zamrożona waga nie dostała gradientu, na `48af41e` było ich łącznie ok. 8,9 tys. na urządzenie.
- **Krok wobec torch z `requires_grad_(False)`.** Pełny ResNet-18 (64×64, 3 kroki Adama, BatchNorm w trybie train) i GPT-2 z LoRA (3 bloki, 5 kroków Adama): wyjścia, gradienty, wagi i obecność `grad` zgodne na CPU (rtol 1e-8) i GTX 1060 (rtol 2e-3).
- **Losowe sekwencje.** 180 na CPU i 24 na GTX 1060, po 8 kroków: `Module.freeze`/`unfreeze`, `FreezeManager` i `frozen` na parametrze, z LoRA lub bez, SGD i Adam, akumulacja, `checkpoint`, oba `zero_grad`, AMP float16 i float32. Wagi po każdym kroku jak w pętli torch: błąd do 2e-16 w float64, 2e-7 przy obliczeniach float32, 1,1e-3 przy float16.
- **D-126.** `requires_grad` i układ `state_dict` bez zmian. `ModelEMA` i LoRA, BitFit, adapter, prompt na MLP, GPT-2, BERT i ViT (4 kroki Adama): wagi, średnie, flagi i stan bitowo równe z `48af41e` na CPU. `Trainer` działa także przy całkowicie zamrożonym modelu.
- **Kontrola czułości** (`mutate.py`, 8 uszkodzeń z promptu i 30 własnych). Testy autora wykryły 22. Nie wykryły powrotu do `master` w BatchNorm, GroupNorm, InstanceNorm, RMSNorm, pozycjach, tokenie klasy, projekcjach, biasach i tabelach pozycji atencji, ConvNeXt, CLIP oraz w `LoRAParameter.forward`, a także pominięcia typu z `autocast(dtype=…)` i utraty hooków aktywacji. Jedno uszkodzenie (stary gradient po odmrożeniu) było źle sformułowane i zostało poprawione. Z nowymi testami wszystkie 16 pozostałych `detected`.
- **Dopisane testy:** `tests/train/models/test_frozen_weights.py` (18 rodzin warstw i 4 metody finetuningu, CPU i GPU), `test_frozen_copy_follows_autocast`, `test_frozen_copy_keeps_activation_hooks`, `test_random_freeze_sequence` (torch, także AMP i `checkpoint`).
- **Drobne.** (1) Zmiana `frozen` między forwardem a backwardem segmentu z `checkpoint` daje teraz `RuntimeError` „used different differentiable inputs”, a wcześniej działała. Tak samo zachowuje się torch z `use_reentrant=False` (`CheckpointError`), więc bez K. (2) Docstringi `Module.freeze` i `FreezeManager` nie mówią, że gradient nie jest liczony (K-998). (3) `SharpnessAware` nie liczy już gradientów zamrożonych wag, zgodnie ze swoim docstringiem.
- **Pomiar** (`compare.py 48af41e f2893d3`, jedna seria po 8 procesów, forward, strata i backward bez optymalizatora, ResNet-18 w eval): GPT-2 z LoRA 112,7 → 94,74 ms (−16,0%) na CPU i 89,9 → 72,49 ms (−19,4%) na GTX 1060, ResNet-18 151 → 63,09 ms (−58,2%) i 82,78 → 45,82 ms (−44,6%). Wszystkie `clear`, wyniki bitowo równe. Potwierdza tabelę F8.3. Dalszego łatwego zysku w zakresie brak.

### F8.3 — gradienty zamrożonych wag

**Przegląd przed testami (D-246, D-252).** Dense, Conv i ConvTranspose, RNN/LSTM/GRU w obu kierunkach, Embedding, kodowania, projekcje i biasy uwagi oraz Batch/Layer/Group/Instance/RMSNorm czytają wagi przez `to_compute()`. Także ConvNeXt, DINO, CLIP i prompt. Normalizacje na tablicach dostają już kopie. `WeightNorm` używa `master` do inicjalizacji g, `SpectralNorm` do przygotowania bufora u. W forwardzie obie dostają kopię z `Parameter`, g ma własne `to_compute()`. Dense z dropoutem LoRA i MultiHeadAttention wołają `LoRAParameter.forward`. Tam i w `LoRAParameter.to_compute` W, A i B przechodzą osobno przez `to_compute()`. Nie trzeba zmieniać warstw ani autogradu.

**Testy przed naprawą.** Na `41f67de + uncommitted changes` 12 przypadków CPU i 10 na GTX 1060 odtwarza K-996. Wszystkie porażki dotyczą śledzenia lub policzonego gradientu zamrożonej wagi. Gradienty wejścia, A, B i uczonego g zgadzają się z wyroczniami. Właściciel zaakceptował przesunięcie zamrożenia po backward w `test_parameter_state_roundtrip_over_existing_parameter` i oczekiwanie braku gradientów W i g w `test_frozen_weight_keeps_scale`. Zachowano `test_amp_frozen_nan_still_unscales_all` (jawne W.master) i `test_first_update_excludes_frozen_gradients` (backward stałej jest pusty). Nowy test sprawdza oba warianty zero_grad z gradientem z mastera przed odmrożeniem.

Kontrola sześciu plików przed naprawą (`check.py quick --gpu --slow`, ten sam kod i urządzenia). CPU 555 passed i 12 xfailed, wolne CPU 7 passed, GPU 61 passed i 10 xfailed. Wyłącznie ścisłe xfail K-996. Ruff 11 bez zmian.

**Naprawa K-996.** `Parameter._compute_copy()` sprawdza flagę przy każdym użyciu. Dla zamrożonej wagi tworzy niezależną kopię bez historii. W autocast rzutuje od razu z tablicy, żeby uniknąć drugiej kopii. Przy normalizacji odłącza wagę przed wywołaniem normalizacji. Dzięki temu uczone g i aktualizacja u nadal działają. Bez zmian `requires_grad`, formatu stanu, sygnatur i poziomów modułów. Nie znaleziono kolejnej lokalnej optymalizacji uzasadniającej osobny commit.

**Weryfikacja po naprawie** (`48af41e + uncommitted changes`, i5-4460, GTX 1060). `check.py quick --gpu --slow` dla sześciu plików dał 567 CPU, 7 wolnych CPU i 71 GPU passed. Na kopii bez uszkodzeń w całym zakresie F8.3 13 368 szybkich CPU i 10 276 GPU passed. Bez porażek, pominięć i xfail.

**Kontrola czułości** (`mutate.py --gpu`, ta sama wersja i urządzenia). Wszystkie 9 uszkodzeń dało `detected` na CPU.

| Uszkodzenie | Pierwszy test, który je wykrył |
|---|---|
| Odczyt frozen tylko przy konstrukcji lub pozostawienie mastera w grafie (2) | `test_frozen_copy_per_forward` |
| Pozostawienie mastera w grafie w autocast | `test_frozen_dense_unscales_only_existing_gradients` |
| Odłączenie aktywacji za LoRA przed zamrożonym Dense | `test_lora_before_frozen_block` |
| Dwa obiekty z niezależnym frozen dla wspólnej wagi embeddingu i głowicy | `test_tied_freeze_through_either_owner` |
| Pominięcie zamrożonych wag przez zero_grad modułu lub optymalizatora (2), dodanie starego gradientu po odmrożeniu (1) | `test_thaw_after_existing_frozen_gradient` |
| Odłączenie uczonego g razem z kierunkiem | `test_frozen_direction_trainable_scale` |

**Czas kroku w ms** (`compare.py 48af41e` → `48af41e + uncommitted changes` = kod `f2893d3`, i5-4460 także jako host GTX 1060). Dwie serie po 8 procesów na wersję i urządzenie, `--min-ms 50`. Mediany przed → po. Float32, ziarno 42, train, stała syntetyczna partia, zero_grad, forward, CrossEntropy, backward i Adam. Dwa identycznie zainicjalizowane modele na zmianę, żeby porównać dwa niezależne pierwsze kroki. Logity, strata, gradienty i wartości uczonych parametrów po pierwszym kroku bitowo identyczne na każdym urządzeniu między wersjami, także M1–M3. Bez pełnych treningów.

| Model | CPU 1 | CPU 2 | GTX 1060 1 | GTX 1060 2 |
|---|---|---|---|---|
| GPT-2 z LoRA | 101,9 → 83,18 (−18,3%) | 106,3 → 86,78 (−18,3%) | 93,37 → 77,06 (−17,5%) | 91,11 → 76,91 (−15,6%) |
| ResNet-18 z uczoną głowicą | 135,0 → 57,10 (−57,7%) | 140,7 → 58,22 (−58,6%) | 91,59 → 51,03 (−44,3%) | 91,42 → 50,74 (−44,5%) |
| M2 | 39,19 → 40,46 (+3,2%) | 39,47 → 40,49 (+2,6%) | 40,82 → 41,10 (+0,7%) | 41,00 → 41,40 (+1,0%) |
| M3 | 43,49 → 42,36 (−2,6%) | 43,66 → 43,27 (−0,9%) | 97,81 → 98,01 (+0,2%) | 99,38 → 100,5 (+1,1%) |
| M1 | 4,314 → 4,114 | 4,308 → 4,201 | 6,258 → 6,201 | 6,214 → 6,535 |

- Modele z F7.16N (Adam 0,001). GPT-2, 3 bloki, d=128, 4 głowy, V=512, 8×32, keep_prob=1, LoRA r=4 i α=8 na Q/K/V/O (12 288 uczonych liczb). ResNet-18, 4×3×32×32, 10 klas, 5130 uczonych liczb. Oba przyspieszenia `clear` w obu seriach. Dla GPT-2 na GPU zysk nieco niższy niż w szacunku F7.16N.
- Architektury z przykładów 01–03. M1 8×1×28×28, M2 4×3×32×32, M3 2×24 różne tokeny z 65. Wszystkie wyniki czasu M2 i M3 `NOT CLEAR`. Ponieważ pierwsza mediana M2 na CPU przekroczyła +3%, dodatkowa seria M2 na CPU po 20 procesów na wersję, `--min-ms 180`, dała 40,84 → 40,57 ms (−0,7%, `NOT CLEAR`). Brak potwierdzonej regresji. M1 na GPU +5,2% `clear` tylko w drugiej serii, w pierwszej −0,9% `NOT CLEAR` (D-195).

**Z-298** (D-250, osobny commit). W docstringu `ops.upsample` dopisano różnicę w trybie nearest. Potwierdzone lokalnie na CPU dla 14 → 46 przy i=23. Dokładne floor(23·14/46) daje 7, a `torch.nn.functional.interpolate` wybiera 6. Bez zmian implementacji i testów. Brak nowych Z i pytań do właściciela.

### Przegląd F8.2-C

Claude Code, 2026-12-29, zakres `2bbb360`–`8af1cde` (2 commity Codexa, bez stopki). GTX 1060 na i5-4460, bez poda (D-249). Poważnych uwag brak. Implementacja zgodna z D-251, opisy commitów poprawne, API rozszerzone tylko o `bidirectional` i `cell_reverse` (wpis D-251).

- **Losowe konfiguracje wobec torch.** 300 na CPU float64 (rtol 1e-9) i 150 na GTX 1060 float32 (rtol 2e-4): RNN (tanh i relu), LSTM, GRU, T od 1 do 7, B od 1 do 3, `return_sequences`, jawny stan początkowy albo zera, `bias`, tryb train i eval przy `recurrent_keep_prob=1`, losowe wagi straty na wyjściu i stanach końcowych. Wyrocznia: `torch.nn.RNN`/`LSTM` z `bidirectional=True` oraz osobna rekurencja z równań (dla GRU reset-before z gęstą Uh). Wyjścia, stany końcowe i gradienty wejścia, stanów i wszystkich wag obu kierunków zgodne, 0 rozbieżności.
- **Sequential i checkpoint.** `Sequential` z dwiema warstwami dwukierunkowymi RNN i LSTM zgodny z torch `num_layers=2, bidirectional=True` (wynik i gradienty, CPU i GPU). `Sequential(LSTM bi, GRU bi, Dense)` przez `checkpoint` i `CheckpointBlock` daje ten sam wynik i gradienty co bez nich, także przy `recurrent_keep_prob=0.6` w trybie train.
- **Stan sprzed F8.2.** RNN (relu, bez biasu), LSTM (`forget_bias=0.5`), GRU stateful z dropoutem i `Sequential(LSTM, GRU, Dense)` zapisane kodem `45f24d8` wczytują się przy HEAD przez `load_state_dict` (strict) z wynikiem `([], [])`, a wyjścia są bitowo równe.
- **Kontrola czułości.** 5 uszkodzeń z promptu F8.2 i 11 własnych. Bez nowego testu 13/16 `detected`. Nie wykryto kierunku wstecznego bez `activation` (RNN, GRU) i bez `forget_bias` (LSTM): wyrocznie czytają wartości wag z komórek, a testy używają tylko domyślnych opcji. Dopisany `test_reverse_cell_options` (RNN relu i GRU sigmoid wobec rekurencji torch z aktywacją z argumentów konstruktora, LSTM: bf + ubf = `forget_bias` po inicjalizacji). Po nim 16/16 `detected`. Pozostałe własne: wspólna maska dropoutu, stany końcowe w kolejności wstecz–przód, pamięć c wstecz z kierunku przód, brak inicjalizacji `cell_reverse`, niepodwojone `output_shape`, akceptacja `stateful`, utrata przenoszenia stanu jednokierunkowego, pominięty krok wstecz.
- **Drobne.** (1) `test_bidirectional_gradients` wiąże `bias` z jawnym stanem (`bias = explicit`), więc bias=True z zerowym stanem i bias=False z jawnym nie występują. Sonda losowa pokryła je bez rozbieżności. Na polecenie właściciela dopisany `test_bias_independent_of_initial_state` (RNN, LSTM, GRU, wynik, stany i gradienty wobec torch). Wykrywa dwa uszkodzenia, których wcześniejsze testy nie widziały: jawny stan pomijany bez biasu i wejście kierunku wstecznego odcięte od grafu przy biasie bez jawnego stanu. (2) `RecurrentBase` sprawdza tylko typ i `hidden_size` komórki `cell_reverse`, nie pozostałe opcje. Kierunki mogą się różnić matematycznie bez błędu, a podklasy tworzą obie komórki z tych samych argumentów, więc bez K.
- **Optymalizacje.** Kierunki liczą się po kolei, każda komórka przygotowuje wagi raz na sekwencję. Łatwego zysku w zakresie brak (połączenie kierunków w jedno mnożenie zmieniłoby strukturę komórek), bez Z.

### F8.2 — dwukierunkowe RNN, LSTM i GRU

TDD na i5-4460 i GTX 1060. Na `45f24d8 + uncommitted changes` 23 szybkie CPU, 1 wolny CPU i 17 GPU failed z powodu braku `bidirectional`. Testy w `2bbb360`. Na `2bbb360 + uncommitted changes` końcowe `check.py quick` dla test_recurrent i test_bidirectional dało 144 szybkie CPU, 3 wolne CPU i 44 GPU passed. Przykłady w docstringach przeszły doctest.

- Jedna pętla w `_unroll` obsługuje oba porządki indeksów. Dla pełnej sekwencji odwracamy listę wyników przed stack, bez kopii odwróconego wejścia. Każda komórka przygotowuje wagi raz na sekwencję.
- CPU float64 i GTX 1060 float32, w tym LSTM z AMP. Porównanie z torch obejmuje wyjścia, stany końcowe i gradienty wejścia, stanów początkowych i wag. GRU z diagonalną Uh pozwala użyć torch.nn.GRU po zanegowaniu logitów z i przeniesieniu obu biasów kandydata przed reset po stronie wejścia. W tym porównaniu sprawdzamy tylko przekątną gradientu Uh. Osobna rekurencja reset-before w torch sprawdza gęstą Uh i wszystkie pozostałe parametry. Testy obejmują też niezależne maski, odczyt NPZ do leniwej warstwy i tryby strict.
- `test_train_first_symbol` z Trainer i Adamem, CPU, 20 epok. Obie macierze Whh zamrożone na zerze, więc tylko wsteczny stan końcowy widzi pierwszy symbol. Ziarna wag 17, 23 i 41 dały po 64/64 na osobnym zbiorze (dane z ziarnem 42). Próg 95%, w teście ziarno 17.
- `mutate.py` wykrył 5/5 uszkodzeń na CPU. `test_bidirectional_gradients[True-True-RNN-False-cpu]` wykrył brak przywrócenia kolejności, zamianę połówek, wspólne wagi i wyzerowanie wstecznego stanu początkowego. `[True-False-RNN-False-cpu]` wykrył pobranie stanu wstecznego z pozycji T−1 zamiast 0 przy `return_sequences=False`.

### Przegląd F8.1-C

Claude Code, 2026-12-28, zakres `abec570`–`0c8d817` (9 commitów Codexa, bez stopki). GTX 1060 na i5-4460, bez poda (D-249). Poważnych uwag brak. Naprawy usuwają przyczyny, diff testów w commitach naprawy jest pusty, zakres zgodny z promptem.

- **`upsample` z `size` wobec `F.interpolate`.** 1617 losowych przypadków (n, m od 1 do 9 na obu osiach, `nearest` i `bilinear` z oboma `align_corners`, wynik i gradient, float64, rtol = atol = 1e-12) na CPU i GTX 1060: 0 różnic. Pod AMP na GTX 1060 549 przypadków: wynik float16, gradient float32, 0 różnic ponad tolerancję float16.
- **`nearest` dla większych osi.** Kod liczy dokładne floor(i·n/m) zgodnie z kontraktem z §4. PyTorch mnoży i przez n/m w float32 i dla 193 z 16 641 par n, m ≤ 129 wybiera inny piksel, najmniejsza para 14 → 46. Docstring tego nie mówi (Z-298).
- **`load_state_dict`.** 1500 losowych przypadków `Tensor` i `Parameter` (float16, float32, float64, complex64, complex128, int32, int64, uint8, bool, cel i źródła na CPU albo GPU, bezpośrednio, `strict=True` i `strict=False` przez Module): 824 dozwolonych rzutowań daje wartości `src.astype(dst)` na urządzeniu celu i niezależną kopię gradientu, 676 niedozwolonych zgłasza `ValueError` bez zmiany danych, gradientu i sąsiedniego parametru.
- **DeepLab.** Przy `depth=2` w `DeepLabV3Plus` `_resize` dostaje ten sam rozmiar i liczy teraz pełną interpolację zamiast zwrócić wejście. Wartości bez zmian, ale nieskończoność w sąsiednim pikselu daje NaN (0·inf), a forward i backward robią zbędną pracę (Z-299).
- **Kontrola czułości z promptu.** Uszkodzenie „wynik w float32” (`return wide / count` w `_divide_mean_grad`) jest w tej postaci równoważne: silnik backward rzutuje gradient każdego rodzica na jego typ (`core/tensor/tensor.py:920`), więc żaden test go nie zobaczy. To nie luka testów. Pozostałe 15 uszkodzeń z promptu `detected`.

**Pomiary** (`compare.py 764bb0b 0c8d817`, i5-4460 i GTX 1060, 8 procesów na wersję, dwie serie na urządzenie). Wyniki i gradienty bitowo zgodne. Przypadki: `mean(axis=0)` z backward na 66 000 × 4, 256 konstrukcji `Tensor` z tablicy hosta 1024 elementów, `upsample` ze `scale_factor` z backward (nearest i pół piksela 4 × 8 × 32 × 32 razy 2, rogi 4 × 8 × 11 × 11 razy 3). Mediany w ms, seria 1 / seria 2.

| Przypadek | CPU float32 | CPU float64 | GPU float32 | GPU float64 |
|---|---|---|---|---|
| mean | 1,679 → 1,669 / 1,682 → 1,640 | 2,251 → 2,224 / 2,197 → 2,215 | 0,911 → 0,912 / 0,921 → 0,916 | 1,710 → 1,719 / 1,710 → 1,724 |
| Tensor ×256 | 1,446 → 1,249 / 1,494 → 1,249 | 2,378 → 2,099 / 2,436 → 2,193 | 32,74 → 31,12 / 31,85 → 31,76 | 31,51 → 32,29 / 32,18 → 31,46 |
| nearest ×2 | 2,416 → 2,415 / 2,445 → 2,446 | 2,419 → 2,500 / 2,365 → 2,418 | 0,393 → 0,399 / 0,410 → 0,400 | 0,398 → 0,402 / 0,402 → 0,409 |
| bilinear pół piksela ×2 | 8,281 → 8,385 / 8,157 → 8,279 | 11,48 → 11,47 / 11,26 → 11,51 | 2,642 → 2,725 / 2,649 → 2,617 | 2,612 → 2,716 / 2,721 → 2,641 |
| bilinear rogi ×3 | 1,856 → 1,855 / 1,853 → 1,844 | 2,721 → 2,758 / 2,660 → 2,672 | 2,350 → 2,431 / 2,390 → 2,407 | 2,279 → 2,316 / 2,314 → 2,311 |

`clear` w obu seriach tylko `Tensor` na CPU: −13,6% / −16,4% (float32) i −11,7% / −10,0% (float64), mniej niż −22–25% autora, który mierzył inny przypadek. Jedyne spowolnienie `clear`, GPU rogi float32 +3,4% w serii 1, w serii 2 wyniosło +0,7% w rozrzucie. Brak spowolnienia potwierdzonego dwa razy. Łatwego zysku w zakresie nie znalazłem.

**Dopisane testy** (`F8.1-C`, przechodzą na `0c8d817`). `mutate.py --gpu`: 27 uszkodzeń (16 z promptu, 11 własnych), 21 `detected` na dotychczasowych testach. Niewykryte poza równoważnym z promptu wykrywają nowe testy:

| Uszkodzenie | Nowy test |
|---|---|
| `dtype` jako napis (`">f4"`) bez zamiany kolejności bajtów | `test_tensor_foreign_byte_order_string` (tablica, lista, skalar) |
| Zespolony `Tensor` przyjmuje `requires_grad=True` ze stanu | `test_complex_tensor_rejects_tracking_state` |
| Odrzucenie dozwolonego rzutowania między rodzajami (int → float) | `test_same_kind_casts_are_loaded` (także float64 → float16, bool → int32, float32 → complex64, complex128 → complex64) |
| Backward `nearest` z `size` sumuje w float16 | `test_nearest_half_gradient_sums_in_master_dtype` (4096 powtórzeń, float16 staje na 2048) |
| Brak kontroli pustych osi przy `size` | `test_resize_rejects_empty_spatial_axes` |

Wykryte już przez dotychczasowe testy własne uszkodzenia: gradient na urządzeniu źródła, `Parameter` bez kontroli gradientu, zamienione długości osi w backward biliniowym, backward `nearest` z rozmiarem z listy wywołującego, DeepLab z `align_corners=False`, domyślny mnożnik 3. Nowe K: brak. Nowe Z: Z-298, Z-299.

### F8.1 — gradienty, kolejność bajtów, stan i interpolacja

Codex, 2026-12-28. Cztery pary T+N na `rework`. Poziomy rdzenia pozostają L4. GTX 1060 na i5-4460, bez poda zgodnie z D-249. W kolumnie „Baza pomiaru” podano SHA dla `quick`, `mutate.py` i `full`. Do każdego SHA dochodzą zmiany robocze (`+ uncommitted changes`).

| Zakres | Baza pomiaru | Quick po zmianie CPU / GPU | Full CPU / wolne CPU / GPU bez slow | Czas full |
|---|---|---|---|---|
| Redukcje (K-764) | `abec570` | 121 / 123 | 21 540 / 152 / 12 975 | 413 s |
| Kolejność bajtów (K-852) | `c9ad89f` | 469 / 108 | 21 555 / 152 / 12 990 | 391 s |
| Stan (K-928 i K-929) | `29e0210` | 200 / 69 | 21 585 / 152 / 13 020 | 385 s |
| Interpolacja (Z-281) | `d96df66` | 1698 / 1675 | 21 619 / 152 / 13 056 | 384 s |
| DeepLab | `aaf9189` | 33 (+4 wolne) / 6 | 21 619 / 152 / 13 056 | 391 s |

Po zmianach wszędzie 0 failed, skipped i xfailed. Ruff 11 bez zmian w bibliotece i testach, 0 w skryptach. Przed poprawkami na każdym urządzeniu odpowiednio 5, 12 i 26 xfaili. Dla nowego argumentu `size` najpierw czerwony commit testów (34 CPU i 36 GPU, wyłącznie brak argumentu).

- K-764, `77c1a22`. Poza autocast oba dzielenia gradientu float16 używają typu głównego z `_scatter_sum_dtype` (domyślnie float32), po czym wracają do float16. Dla 66 000 pozycji wzory potwierdzają wynik i gradient mean, MSE, BCE, CE i NLL.
- K-852, `759f0ea`. Konstruktor ustawia natywny porządek bajtów typu docelowego. Tablica źródłowa pozostaje bez zmian. Testy obejmują `>f4`, `>i8`, `>c8`, próbki i partie z trzech zbiorów. Pierwszy wariant z ponownym parsowaniem dtype kosztował ok. 7% na CPU, więc konstruktor rozpoznaje tablice przed sprawdzaniem skalarów i list.
- K-928 i K-929, `0908c2b`. Wspólna kontrola kształtu i `same_kind` przed zapisem, także przez zagnieżdżony Module z `strict=False`. Gradient jest kopią w typie i na urządzeniu celu. PyTorch pomija gradienty w state_dict, więc w teście wczytuje drugą tablicę jako bufor.
- Z-281, `aaf9189` (D-231). `ops.upsample` przyjmuje parę dodatnich liczb całkowitych w `size`. Bez rozmiaru i mnożnika nadal powiększa 2×. Porównanie z `interpolate` obejmuje oba tryby, oba ustawienia rogów, zmniejszanie i osie długości 1. Dla 2 × 3 → 5 × 2 także różnice skończone. Na GPU także autocast. DeepLab wywołuje tę operację raz na zmianę rozmiaru, testy segmentacji bez zmian.

**Kontrola czułości** (`mutate.py --gpu`, wszystkie 16 wykryte na CPU jako `detected`).

| Uszkodzenie | Test, który je wykrył |
|---|---|
| Dzielnik w float16, wynik w float32, poprawione tylko mean | `test_large_half_mean` (mean, mean, cross_entropy) |
| Zamiana tylko na GPU, nadpisanie bajtów źródła, pominięcie DictDataset | `test_tensor_foreign_byte_order` (pierwsze dwa), `test_foreign_byte_order_in_loader` |
| Widok gradientu, typ gradientu ze źródła | `test_load_state_arrays` (float32 → float32 i float64 → float32) |
| Rzutowanie unsafe, zapis przed błędem w strict=False | `test_invalid_cast_is_atomic` (direct i partial) |
| Dzielenie przez m − 1 dla m = 1, pominięcie −0,5, zaokrąglanie nearest, nadpisywanie powtórzeń | `test_resize_matches_torch` |
| Przyjęcie obu argumentów, przyjęcie True | `test_size_excludes_scale_factor`, `test_invalid_size` |

**Pomiary** (`compare.py`, i5-4460 i GTX 1060, 8 procesów na wersję, mediany w ms przed → po, osobno float32 i float64). Wartości i gradienty bitowo zgodne. Dla mean i NLL wejście 66 000 × 4. Dla Tensor 256 konstrukcji z 1024 elementów. Dla upsample 4 × 8 obrazów, nearest i pół piksela 32 × 32 razy 2, rogi 11 × 11 razy 3, gradient wyjścia równy 1.

| Przypadek | CPU float32 | CPU float64 | GPU float32 | GPU float64 |
|---|---|---|---|---|
| mean | 0,471 → 0,491 | 0,846 → 0,838 | 0,297 → 0,293 | 0,283 → 0,283 |
| NLL | 2,681 → 2,686 | 4,485 → 4,506 | 1,375 → 1,337 | 1,285 → 1,318 |
| Tensor, klasa typu | 1,310 → 1,016 | 1,373 → 1,077 | 9,200 → 8,724 | 9,172 → 8,777 |
| Tensor, dtype tablicy | 1,296 → 0,985 | 1,362 → 1,060 | 9,413 → 8,688 | 9,432 → 8,980 |
| nearest | 2,363 → 2,369 | 2,387 → 2,402 | 0,351 → 0,349 | 0,349 → 0,352 |
| bilinear, pół piksela | 8,247 → 8,333 | 11,35 → 11,51 | 2,643 → 2,656 | 2,656 → 2,697 |
| bilinear, rogi | 1,845 → 1,860 | 2,519 → 2,440 | 2,385 → 2,380 | 2,250 → 2,313 |

Dla Tensor tabela podaje drugą serię. Obie wykazały skrócenie czasu na CPU o 22–25% (`clear`), bez spowolnienia GPU. Dla mean i NLL wszystkie różnice czasu w rozrzucie. Dla upsample tabela podaje pierwszą serię. Żadne spowolnienie nie było `clear` dwa razy. W pierwszej serii `clear` dla float64 na CPU z półpikselem (+1,4%) i na GPU z rogami (+2,8%), w drugiej odpowiednio +0,6% i −0,8% w rozrzucie. W drugiej `clear` tylko na CPU dla float32 z półpikselem (+2,2%) i z rogami (+1,4%), w pierwszej +1,0% i +0,8% w rozrzucie.

**M1–M3 na CPU.** `compare.py 764bb0b` wobec `aaf9189 + uncommitted changes`, po 4 procesy na wersję. Logity, strata i gradienty wag bitowo zgodne przy ziarnie 42. Po jednym forward i backward w float32 na syntetycznej partii dla architektur z przykładów 01–03 (8 obrazów 28 × 28, 1 obraz RGB 32 × 32, 1 sekwencja 8 tokenów z 65 znaków). Bez pełnego treningu. Brak nowych K, Z i pytań do właściciela.

### F8.0 — archiwum F7

- `660e960` przenosi 128 zamkniętych K, 47 Z, weryfikacje i prompty do `docs/archive/F7.md`. Kontrola przeniesionych linii, bloków kodu, nagłówków i `context.py plan:F8.1 --refs` przeszła.
- Z-296, i5-4460. `pytest --durations=0 -p no:randomly` w jednym procesie 21 543 passed (288,05 s). Pierwszy import w setup `test_imports` 10,95 s, pierwszy optymalizator PyTorcha w `test_loss_scaler` 5,79 s. Przy czterech procesach pierwszy SGD 6,54 s. Bez markera dla kosztu importów. Przypadki hook, thaw i checkpoint z F7.18 w jednym procesie trwały 0,01 / 0,04 / 0,01 s.
- Po uwzględnieniu profilu czterech procesów i pierwszej próby w piaskownicy (dwa błędy odczytu Git, powtórzono jako właściciel) 10 przypadków CPU dostało `slow`. W tym `test_optional_imports` (1,70 s), regresja lasu (1,40 s na czterech procesach) i kontrola Ruff (2,16 s w piaskownicy). `test_import_has_no_stdout[None]` zostaje jako jedyny szybki wariant.
- `pytest -n 4 --dist loadfile` przed zmianą 139,87 / 147,21 / 143,00 s (mediana **143,00 s**), po zmianie 104,33 / 110,69 / 126,65 s (**110,69 s**, D-230). Duży rozrzut, same markery nie tłumaczą całej różnicy. Przed i po 21 685 testów CPU (21 543 + 142 → 21 533 + 152).
- i5-4460 i GTX 1060, `660e960 + uncommitted changes`. `quick --slow --gpu` 416 / 28 / 140 passed, `full` 21 533 / 152 / 12 970 passed (CPU / wolne CPU / GPU bez slow, 485 s łącznie). Raporty XML obu wolnych zestawów zawierają wszystkie 10 przypadków. 0 failed/skipped/xfailed. Ruff 11 bez zmian, skrypty 0.
- Z-294. `remote_gpu.py check` podaje model CPU i `nproc`. Lokalne testy Bash bez SSH obejmują też brak obu danych (`unknown`, kod 0). `cfa5578 + uncommitted changes`, `check.py quick tests/scripts --slow` 58 + 11 passed, 0 failed/skipped/xfailed, Ruff bez zmian (D-202).

### Punkt kontrolny F7 (F7.18, 2026-12-28)

Kod `64f0c3d (clean)`, bez zmian w bibliotece i testach. Od `a990acd` zmienił się tylko PLAN.md, więc `check.py full` z F7.17 (na `705ad70 + uncommitted changes`, zacommitowane jako `a990acd`) obowiązuje i nie był powtarzany.
RTX 4090, RunPod, pod `at5qi4reg1v37a` (EU-RO-1, wolumen `77rwos9kxi`, host AMD EPYC 7352, 2,3 GHz, `nproc` 13), i5-4460. Skrypty poza repo, kopia na podzie w `/workspace/tmp/f718/`.
Kolejność według polecenia właściciela: najpierw pomiar zestawu CPU na wolnym komputerze, potem przebiegi na podzie. Właściciel przyjął wszystkie rekomendacje (D-249).

**Zestaw CPU** (i5-4460, wolny komputer). Mediana przekracza limit 120 s (D-230).

| Przebieg | Czas | Wynik |
|---|---|---|
| `pytest -n 4 --dist loadfile`, trzy przebiegi | 124,54 / 122,85 / 118,98 s, mediana **122,85 s** | 21 543 passed |
| ten sam przebieg z sondą bezczynności (wtyczka poza repo) | 114,89 s | 21 543 passed |
| zwykły `pytest` | 267,83 s | 21 543 passed, 13 156 deselected |
| `pytest --collect-only` | 13,60 s (16,4 s z uruchomieniem) | |

- **Sonda bezczynności.** Procesy zaczynają pierwszy test po 18,4–18,9 s. Na końcu stoją 5,6, 3,9, 3,2 i 4,7 s, a pracują po 85,6–88,9 s. Suma czasów testów to 351,3 s (tylko diagnostycznie). Obciążenie jest równe, więc podział `test_config`, `test_generate` i `test_ops_b` nic nie da.
- **Najwolniejsze pliki:** `test_config` 19,3 s, `test_ops_b` 16,8 s, `test_optimizers` 14,1 s, `test_imports` 13,6 s, `test_ops_c` 13,3 s, `test_generate` 12,4 s.
- **Najdłuższe testy:** `test_gradient_hook_result[cpu-none-checkpoint]` 4,58 s, `test_thaw_matches_torch[False-cpu-SGD]` 4,44 s, `test_checkpoint_statistics[True]` 4,11 s, `test_loaders::test_optional_imports` 3,51 s. Setup `test_imports` (13,43 s) i pierwszy przypadek optymalizatorów `[sgd]` (6,36 s) to koszt pierwszego importu, nie testu.
  Ok. 15 testów trwa ponad 1,5 s, razem ok. 10 s na wyniku. Marker `slow` dla nich: Z-296, F8.0.
- Szybkie testy według obszarów: core 8440, nn 4349, data 3036, ml 2496, train 2172, tokenizer 774, pozostałe mniej.

**Testy GPU na RTX 4090** (02:21–ok. 02:26 UTC, cztery części obok siebie, `pillow` i `pytest-xdist` obecne, `setup` niepotrzebny; brak tylko `nltk` z extra `data`).

| Część | Wynik | Czas |
|---|---|---|
| `tests/core` | 9025 passed | 203,6 s |
| `tests/ml` | 875 passed (K-939 nie występuje) | 104,8 s |
| `tests/nn` i `tests/amp` | 1128 passed | 92,2 s |
| reszta | 1962 passed | 158,1 s |
| **razem** | **12 990 passed, 0 failed** | |

**Kamienie milowe** (RTX 4090, RunPod, `64f0c3d (clean)`, wolna karta, 02:26:34–02:34:07 UTC).

| Przebieg | Wynik | Próg | F7.10 |
|---|---|---|---|
| M2 bez AMP | 82,05%, epoka 8,9 s, 22,6 ms/krok | ≥ 70% | 82,23%, 4,06 s |
| M2 z AMP | 82,31%, epoka 10,5 s, 26,9 ms/krok | ≥ 70% | 81,91%, 4,74 s |
| M3 bez AMP | 1,518622, 51,60 ms/krok, 1,230 GiB | ≤ 1,9 | 1,518413, 20,58 ms |
| M3 z AMP | 1,526753, 63,64 ms/krok, 0,891 GiB | ≤ 1,9 | 1,522031, 24,32 ms |

**Wolniejsze kroki to procesor hosta, nie regresja.** Ten pod ma AMD EPYC 7352, a pody z F4.10–F7.10 Ryzen 9 7950X, więc kroki zależne od hosta trwają 2,2–2,5× dłużej (Z-294). Porównanie A/B na tym podzie (02:37:18–02:41:35 UTC), kod F7.10 (`996545c`, kopia `/workspace/runs/F7.10-m2m3/src`) wobec obecnego:
- M3, 300 kroków, bez AMP / z AMP: dawny 52,16 / 58,12 ms (strata 1,802879 / 1,797940), obecny 52,90 / 48,85 ms (1,801189 / 1,806759). Dwa przebiegi tego samego kodu różnią się stratą, więc trening na GPU nie jest bitowo powtarzalny.
- M2, 2 epoki, bez AMP / z AMP: dawny 28,4 / 25,8 ms/krok, 74,06%, obecny 23,0 / 25,2 ms/krok, 71,42%. Zaokrąglenia zmieniły się po F7.10, testy przechodzą.

**Konwolucje grupowe po F7.10a** (RTX 4090, 224×224, 02:43:08–02:44:03 UTC). Krok bez AMP / z AMP i udział im2col z col2im w kroku (synchronizacja wokół wywołań).

| Model | Krok | Udział im2col i col2im |
|---|---|---|
| ConvNeXt-T, partia 8 | 205,19 / 216,12 ms (przed F7.10a 7338 ms) | depthwise 7×7 16,8% |
| MobileNetV2, partia 16 | 149,09 / 171,14 ms | 3×3 7,4%, 1×1 4,3% |
| ResNeXt-50, partia 16 | 163,24 / 181,84 ms | ok. 11% |
| ResNet-18, partia 32 | 67,94 / 76,57 ms | 3×3 16,9%, łodyga 7×7 1,2% |

Zakres kerneli CUDA (Z-184) rozstrzygnięty na tej podstawie: krok Adama, LayerNorm i BatchNorm, im2col i col2im dla 3×3 i depthwise razem z Z-278, przykłady ReLU, GELU i softmax. Łodyga 7×7 bez kernela (F8.7, D-249).

**L3 na nowych ziarnach** (RTX 4090, `64f0c3d (clean)`, przebiegi w oknie 02:20:32–03:08:51 UTC).

| Model | Ziarno | Wynik | Próg |
|---|---|---|---|
| ResNet-18 z AMP, 2 epoki rozgrzewki, potem cosine, 15 epok (02:46:36–02:55:01) | 44 | **91,78%** (bez `autocast` przy ewaluacji 91,79%), 479,5 s, 11 137 290 parametrów | ≥ 88% |
| GPT-2 bez `ModelEMA` | 7 | **1,543392**, 130,3 s | ≤ 1,60 |
| GPT-2 z `ModelEMA` | 7 | wagi bieżące 1,543362, 0,99 **1,533923**, 0,995 1,534022, 0,999 1,666919 | ≤ 1,60 |
| U-Net (`tests` z innym ziarnem) | 2026 | IoU **1,0000** | ≥ 0,80 |
| GAN, mieszanina 8 gaussów | 2026 | **8/8** skupisk, 89,94% w promieniu 4σ | ≥ 7, ≥ 70% |
| LoRA wobec pełnego finetuningu | 2026 | stosunek **0,9960**, uczy się 98 z 1122 liczb, zamrożone wagi bez zmian | ≥ 0,95 |
| DDPM 2D, GPU float32 | 2027, 2028, 2029, 2030, 42, 7, 123 | wszystkie warunki spełnione | testu L3 |
| DDPM 2D, GPU float32 i float64 | 2026 | **energia EMA 0,1311 i 0,1318 (float32, dwa przebiegi), 0,1308 (float64) przy progu 2·0,0571 = 0,1141**. Skupiska i przerwy spełnione | testu L3 |
| DDPM 2D, CPU float64 | 2026, 42 | wszystkie warunki spełnione (2026: energia 0,0914) | testu L3 |

- GPT-2: model nie ma nieużywanych leniwych warstw (K-938 naprawione), `generate` z cache i bez cache daje te same tokeny.
- DDPM: ziarno 2026 nie przechodzi na GPU tylko warunku energii, bo strumień RNG CuPy daje wyjątkowo niską linię bazową z pięciu par po 512 punktów. Na CPU to samo ziarno przechodzi. Propozycja: Z-295 (F8.4).
- W historii ResNet-18 z rozgrzewką kolumna `lr` ma same 0,0, także w F7.10. Przyczyna to K-994, a nie trening.

**Sonda D-203** (skrypt `/workspace/tmp/f718/probe.py`, CPU 02:49:32–02:52:17 UTC i GPU). 115 publicznych nazw z `lunarlearn.train.models`, `lunarlearn.train.finetuning` i `lunarlearn.nn.gans`, w tym 70 modeli zoo. Kolumny: konstrukcja, forward, gradienty, krok, zapis i odczyt, liczba parametrów. Wszystko przechodzi na CPU i GPU poza K-995.
- Liczby parametrów z głowicą 10 klas zgodne z torchvision i timm: ResNet-18 11 181 642, ResNet-34 21 289 802, ResNet-50 23 528 522, ResNeXt-50 23 000 394, GoogLeNet 5 610 154, MobileNetV2 2 236 682, EfficientNet-B0 4 020 358, ConvNeXt-T 27 827 818, Swin-T 27 527 044, DeiT-Ti 5 526 346, ViT-B/16 85 806 346, RegNetY-16GF 80 595 390, GPT2Small 124 439 808.
  AlexNet (oryginalny wariant z grupami) i VGG (liczba zależna od rozmiaru wejścia) różnią się celowo, co opisują docstringi. Duże warianty (LLaMA do 65B, T5 do 11B, GPT2XL i inne) sprawdzone tylko przez konstrukcję konfiguracji.
- `generate` w GPT-2, LLaMA i T5: tokeny int64 bez grafu gradientu, z cache i bez cache te same, `stream` działa, tryb `train`/`eval` przywrócony. Wrappery finetuningu na modelu leniwym zgłaszają `RuntimeError`.
- `GAN.step` działa dla czterech strat, z AMP, a wznowienie (G, D, oba optymalizatory, `G_ema`) daje bitowo ten sam krok. Kary drugiego rzędu zgłaszają `NotImplementedError`, a `FasterRCNN(targets=…)` też (trening w F8.8).
- Uwagi bez błędu: wagi A w LoRA i `down` w adapterach mają zerowy gradient przed pierwszym krokiem, bo B i `up` startują od zera. W ConvNeXt-T 1 waga `dw_norm.W` na CPU i 5 na GPU nie zmienia się po kroku SGD, co wynika z zaokrąglenia float32 przy skali warstwy 1e-6.
- Pierwsze wersje sondy i skryptu L3 dawały fałszywe alarmy na GPU: `np.asarray(Parameter)` tworzy tablicę obiektów, bo `Parameter` nie dziedziczy po `Tensor`, a `.data` tablicy CuPy to wskaźnik pamięci. Wyniki powyżej pochodzą z poprawionej wersji.

**Nowe K:** K-994 (historia LR w `Trainer` przez referencję) i K-995 (`RoIAlign` na GPU z ramkami NumPy). Oba → F8.4.

**K i decyzje z promptu.** K-026, K-035, K-233, K-255, K-256, K-269, K-304, K-417, K-470, K-490–K-494, K-502–K-504, K-525, K-527, K-528, K-546, K-648, K-694–K-696, K-887–K-912, K-914–K-927 i K-930–K-993 są zamknięte.
Otwarte zostają K-913, K-928 i K-929 (F8.6 i F8.1) oraz K-984 (niestabilny test `mutate.py`, do obserwacji). Pozostałe otwarte K (K-014, K-021, K-198, K-475, K-644, K-764, K-766, K-767, K-769, K-778, K-852) mają zadania w F8, a K-885 i K-886 dotyczą zewnętrznych serwerów.
D-103 (F7.6), D-106 i D-107 (F7.8), D-152 (F7.1), część F7 z D-176 (F7.2, F7.3), D-203 i D-204 są wdrożone. Wyjątek to D-204 pkt 6, czyli limit 120 s zestawu CPU (Z-296, F8.0).

**Kryterium fazy F7.** Spełnione poza czasem zestawu CPU: wszystkie publiczne nazwy spełniają D-203 na CPU i GPU, liczby parametrów zgadzają się z torchvision albo docstringiem, ResNet, mały GPT-2, U-Net, DDPM, GAN i LoRA mają L3 (DDPM poza jednym ziarnem na GPU, Z-295).

**Ruff:** `lunarlearn` 11 (4 F841, 3 B007, 1 B904, 1 F821, 1 F401, 1 B905; w F6.9 27), `tests` 0, `scripts` 0.

**Ocena F7.**
- **D-203 zadziałał.** Po F7.10 powstało 7 zadań „a” (F7.12a, F7.13a, F7.13b, F7.13c, F7.14a, F7.15a, F7.16a). Sześć wynikło z przeglądów C, które znalazły prawdziwe przypadki brzegowe, a żadne nie poprawiało kontraktu modeli.
- **Krótki punkt kontrolny F7.10 się opłacił.** Dał F7.10a–d, a F7.10a skróciło krok ConvNeXt-T 35×.
- **Pominięte opcjonalne przeglądy C:** F7.0a, F7.5, F7.6, F7.7, F7.8, F7.10a, F7.11 i F7.17. Sonda nie znalazła błędów w tych obszarach.
- **Agenci.** Według stopek commitów Claude Code zrobił F7.10a–c, F7.13N, F7.13a–c, przeglądy C i dokumenty, a Codex F7.10d, F7.11, F7.12, F7.12a, F7.13, F7.14, F7.14a, F7.15, F7.15N, F7.15a, F7.16, F7.16N, F7.16a i F7.17.
  **Naruszenie reguły:** F7.13N i przegląd F7.13N-C zrobił ten sam agent (Claude Code). Wstęp „Faza F8” w PLAN.md przypomina tę regułę.
- Od ostatniego merge `5a23668` jest 137 commitów. Merge `rework` → `main` po F7 zaproponowany po commicie „plan: checkpoint F7” (D-249).

**Pod.** Przebiegi 02:20:32–03:08:51 UTC, na koniec stan `RUNNING` (MCP), bez działających zadań. Poda nie zatrzymywano (D-090).

### Punkt kontrolny F7.10 (w środku F7, 2026-12-27)

Kod `996545c (clean)`, bez zmian w bibliotece i testach. RTX 4090, RunPod, pod `g1x3x9qmjw8ezr` (EU-RO-1, wolumen `77rwos9kxi`), GTX 1060 i i5-4460. Skrypty poza repo, kopia w `/workspace/tmp/f710/`.

**Kamienie milowe i L3** (RTX 4090, RunPod, `996545c (clean)`, czasy UTC). M2 i M3 liczyły się po kolei na wolnej karcie, pozostałe obok siebie, więc ich czasów nie porównywać.

| Przebieg | Wynik | Próg | F3.27 | Od–do |
|---|---|---|---|---|
| M2 bez AMP | 82,23%, epoka 4,06 s | ≥ 70% | 82,42%, 12,37 s | 04:09:57–04:10:51 |
| M2 z AMP | 81,91%, epoka 4,74 s | ≥ 70% | 81,77%, 14,17 s | 04:10:51–04:11:34 |
| M3 bez AMP | 1,518413, 20,58 ms/krok, 1,230 GiB | ≤ 1,9 | 1,522509, 32,16 ms | 04:11:34–04:12:23 |
| M3 z AMP | 1,522031, 24,32 ms/krok, 0,891 GiB | ≤ 1,9 | 1,516683, 50,48 ms | 04:12:23–04:13:19 |
| ResNet-18 z AMP, cosine od lr 1,0 | **88,66%** (ziarno 42), **90,19%** (ziarno 43) | ≥ 88% | | 04:22:36–04:28:01, 04:34:02–04:41:09 |
| ResNet-18 z AMP, 2 epoki rozgrzewki, potem cosine | **91,86%** (ziarno 42) | ≥ 88% | | 04:33:29–04:40:29 |
| GPT-2 bez `ModelEMA` | **1,551661** | ≤ 1,60 | | 04:23:04–04:25:04 |
| GPT-2 z `ModelEMA` | wagi bieżące 1,560895, średnia 0,99 **1,550382**, 0,995 1,550616, 0,999 **1,690021** | ≤ 1,60 | | 04:23:33–04:25:35 |

- **ResNet-18** (`stem=False`, 11 137 290 parametrów): 15 epok, partia 128, `SGDMomentum(1.0, beta=0.9)` (lr 1,0 odpowiada 0,1 w torch, bo v = 0,9v + 0,1g), `weight_decay` 5e-4, odbicie i przesunięcie do 4 pikseli.
  Bez rozgrzewki strata skacze w pierwszych krokach, ale PyTorch (CPU, te same dane i lr) robi to samo: strata 6,0 w kroku 5 z wagami domyślnymi torch i 9,4 z wagami LunarLearn.
  Biblioteka liczy poprawnie: cały ResNet-18 z tymi samymi wagami i partiami, float64, 6 kroków SGD z momentum, największa różnica wag wobec torch 1,5e-12 (z `CrossEntropy(eps=1e-300)`; domyślne `eps=1e-8` zmienia stratę o 4e-8).
- **GPT-2** (d_model 128, 4 warstwy, 4 głowy, kontekst 128, 818 048 parametrów, `keep_prob=1.0`): 2000 kroków przez `Trainer`, dane i harmonogram z przykładu 03, partia 64, ostatni 1% kroków bez zmian lr. Od M3 różnią go wyuczone pozycje zamiast rotary, normy przed gałęzią i biasy.
  `ModelEMA` nie działa z `GPT2` bez obejścia (K-938): skrypt usunął z modelu 13 leniwych warstw, których model nigdy nie używa. Domyślne 0,999 po 2000 kroków zawiera jeszcze 0,999^2000 = 13,5% wag początkowych, stąd 1,69 (Z-274).
  `generate` z `top_p=0.9`: 600 znaków z temperaturą 0,8 i 1,0, w kawałkach do `max_len`. Z cache i bez cache te same tokeny. Próbki mają postacie, wersy i układ dialogu, ale zdania bez sensu. To oczekiwane przy tej skali, a przykład ze spójnym tekstem jest w szkicu F8 (D-227).

**Z-170, im2col i col2im** (RTX 4090, partia 32 i obrazy 224×224, ConvNeXt-T partia 8). Krok bez pomiarów / czas w im2col i col2im z synchronizacją wokół każdego wywołania i udział w kroku bez pomiarów.

| Model | AMP | Krok | Łodyga 7×7 (im2col) | im2col + col2im 3×3 | im2col + col2im 1×1 | Depthwise 7×7 |
|---|---|---|---|---|---|---|
| ResNet-18 | nie / tak | 52,5 / 45,9 ms | 0,7% / 0,7% | 16,9% / 16,4% | 0,7% / 0,8% | |
| ResNet-50 | nie / tak | 168,8 / 135,4 ms | 0,2% / 0,2% | 5,4% / 5,6% | 7,6% / 8,5% | |
| GoogLeNet | nie / tak | 109,2 / 107,3 ms | 0,4% / 0,3% | 12,3% / 10,5% | 4,4% / 4,5% | |
| ConvNeXt-T | nie | **7338 ms** | | | 0,1% | **61,9%** (6624 + 6624 wywołań) |

Łodyga 7×7 nie wymaga zadania: jej im2col to 0,43 ms, a jedna kopia z widoku krokowego 0,45 ms. Problemem jest **pętla Pythona po grupach w `ConvND.forward`**, czyli osobne im2col i mnożenie dla każdego kanału.
Prototyp poza repo z jednym im2col i jednym mnożeniem wsadowym (6 konfiguracji w float64, wynik i gradienty zgodne do 1,1e-14), krok treningu bez AMP: ConvNeXt-T 224, partia 8: **7570 → 90 ms (84×)**, MobileNetV2 224, partia 16: **3214 → 72 ms (45×)**,
ResNeXt-50 224, partia 16: 259 → 99 ms (2,6×). Na i5-4460 (64×64, partia 4, orientacyjnie, obok działał inny skrypt) ConvNeXt-T 8,9 → 1,8 s, MobileNetV2 4,8 → 0,35 s. Zob. Z-272.

**Z-176, normalizacje** (RTX 4090, ta sama metoda). `scripts/benchmark.py --profile` obsługuje tylko M2 i M3 i nie zna `RMSNorm`, więc pomiar zrobił własny skrypt na jego modułach.

| LLaMA | AMP | Krok | `RMSNorm` (forward + backward) | Udział w kroku |
|---|---|---|---|---|
| d 128, 4 warstwy, kontekst 128, partia 64 | nie / tak | 20,5 / 24,5 ms | 3,97 / 3,27 ms | 19% / 13% |
| d 512, 4 warstwy, kontekst 256, partia 64 | nie / tak | 102,2 / 75,1 ms | 8,24 / 7,93 ms | 8% / 11% |

Forward i backward jednej warstwy, prototyp jednego węzła: `RMSNorm` (64, 128, 128) 0,39 → 0,20 ms, (64, 256, 512) 1,03 → 0,70 ms. Przez `_affine_normalize`: `GroupNorm` (128, 128, 32, 32) 4,15 → 2,90 ms i (64, 256, 16, 16) 0,88 → 0,43 ms,
`InstanceNorm` 3,70 → 2,90 i 0,80 → 0,43 ms, gradienty zgodne do 1e-6. Udział przekracza próg ok. 10%, więc zadanie jest zasadne (Z-273).

**Ocena F7.0–F7.9.**
- **Przebieg.** 15 zadań i 5 przeglądów C między 19:47 a 04:58. Dodatkowe zadania w środku fazy: F7.2a, F7.3a i F7.5a, a po F7.9N jeszcze trzy małe, połączone później w F7.10a i F7.10b (D-226).
- **D-203 pomógł.** Żadne zadanie „a” nie poprawia kontraktu modeli zoo. F7.2a, F7.3a i F7.5a wynikły z `Trainer`, numeryki `cupy.fuse` i ogólnego odczytu stanu, a trzy małe po F7.9N z wydajności oraz przypadków brzegowych wczytywania i typów.
  Kontrakt nie przewidział jednego: „model leniwy przed forwardem → `RuntimeError`” zakłada, że forward tworzy wszystkie warstwy, a w `Transformer` z jednym stosem tak nie jest (K-938).
- **K.** Przed F7.10 doszło 27 (K-911–K-937), z tego 18 naprawionych. W F7.10 dwa: K-938 i K-939.
- **Przeglądy C.** Każdy z pięciu znalazł prawdziwe błędy, w tym błędną średnią `ModelEMA` na GPU (K-918). Pominięto pięć opcjonalnych. Porównanie całego ResNet-18 z torch zastępuje część F7.5-C.
- **Agenci.** Plan przewidywał Codexa dla wszystkich zadań poza C, a według stopek commitów 8 z 15 zadań zrobił Claude Code (F7.0, F7.0a, F7.1, F7.5, F7.5a, F7.6, F7.9, F7.9N). Jedyny przegląd zrobiony przez tego samego agenta co zmiany to F7.1-C.
  Efforty bez zmian: żadne zadanie nie wymagało diagnozy ani powtórki. Zasada o innym agencie w C zostaje.
- **Czas zestawu CPU: 138,6 s**, limit 120 s (F6.9 122 s, F7.0 114 s). Suma czasu testów to 490 s procesora, z tego `tests/train/models` 52 s. 28 testów trwa ponad 2 s i razem zajmują 116 s, choć takie powinny mieć `slow` (AGENTS.md §5 pkt 6). Zob. Z-275.

**Testy GPU na RTX 4090.** Części: `core` 9025 passed (184 s), `ml` 872 passed i 1 failed (195 s), `nn` i `amp` 1085 passed (56 s), reszta 1766 passed i 7 skipped (82 s). Kernele były częściowo zimne, a obok działały treningi.
Jedyny błąd to K-939, powtarzalny 3 na 3. 7 pominiętych i 89 nieuruchomionych testów wymagało `pillow`, które doszło do extra `dev` po poprzednim `setup`. Po akceptacji Z-276 `setup` (04:55:16–04:56:08) zainstalował `pillow` 13.0.0, `pytest-xdist` 3.9.0 i `execnet` 2.1.2, bez zmiany wersji CuPy i torch.
Potem na `99ebb9c (clean)`: `test_loaders.py` 89 passed (24 s), `test_base.py` z augmentacji i `test_datasets.py` 73 passed, 0 skipped (14 s), w tym wszystkie 7 wcześniej pominiętych. Razem 12 844 passed i 1 failed.

**Pod.** Przebiegi 04:09:57–04:42:42 UTC, `setup` i brakujące testy 04:55:16–04:57:44 UTC, na koniec `RUNNING`, bez działających zadań. Zadanie `F7.10-profile3` zatrzymane przez agenta po pomiarze ConvNeXt bez AMP. `F7.10-profile`, `F7.10-profile2` i `F7.10-gpu-rest` przerwał błąd skryptu pomiarowego albo brak `pillow`, a następne przebiegi je zastąpiły.
Katalog `/workspace/runs` zajmuje 17 GB.

### Punkt kontrolny F6 (F6.9, 2026-12-26)

Claude Code, `50ae617 (clean)`, i5-4460 i GTX 1060. Kod biblioteki i testy bez zmian. Pod `lpnbteyf51jz3g` był zatrzymany (`EXITED`), więc M2, M3 i pełne `pytest -m gpu` nieuruchomione. Trafiają do F7.10.

**Wynik.** Kryterium fazy F6 spełnione poza dwoma zbiorami: 20 Newsgroups nie pobiera się przez zły MD5 (K-887, regresja z F6.8N, naprawa w F7.0a), a MovieLens zatrzymuje certyfikat serwera (K-886). K z listy w prompcie F6.9 są zamknięte, a decyzje wdrożone i opisane.
M1 potwierdzony: CPU 97,66%, GTX 1060 97,98% (próg 97%).

| Testy | F6.9 | F5.10 |
|---|---|---|
| Szybkie CPU (`check.py full --sequential`) | 20 180 passed, 122 s (limit 120 s) | 16 143 passed |
| Wolne CPU | 88 passed, 102 s | |
| GPU bez `slow` | 12 673 passed, 252 s (zawyżone, obok działały sondy) | |
| Zwykły `pytest` | 20 180 passed, 226 s | |
| Ruff `lunarlearn` | 27 (7 B905, 6 F841, 5 F401, 4 B006, 3 B007, 1 B904, 1 F821), `scripts` 0 | 33 |

Wszędzie 0 failed, skipped i xfailed. Szybkie testy CPU na obszar: core 8442, nn 3982, data 2999, ml 2493, train 1206, tokenizer 774, amp 53, utils 50 i pozostałe. Z ok. 280 s czasu procesora `tests/scripts` zajmuje 29 s, a chroni tylko skrypty, stąd F7.0 (Z-252).

**Sonda F6** (skrypty poza repo, CPU float64 i float32, GTX 1060 float32, wynik wobec wyroczni albo własności):

| Obszar | Sprawdzono | Wynik |
|---|---|---|
| `data/augmentation` | 75 nazw | OK, największa różnica 5e-15 (float64) i 3,3e-6 (float32) |
| `data/dataloader` | 41 nazw | OK |
| `data/synthetic` | 35 nazw | OK, CPU i GPU bitowo te same, powtarzalne, globalny generator nietknięty |
| `tokenizer` | 5 nazw | OK |
| `data/datasets` | 25 loaderów | 17 na pełnych danych OK (Iris różni się w dwóch znanych wierszach wersji UCI), 6 dużych tylko na miniaturach, K-886 i K-887 |

Sumy MD5 potwierdzone pełnym pobraniem: zbiory z tabeli na pełnych danych oraz IMDB, SVHN test i adnotacje Pets. **Niepotwierdzone w F6.9:** CIFAR-100, SVHN train i extra, STL-10, zdjęcia Pets, VOC (wynik w sekcji F7.0a (docs/archive/F7.md)).

**Czas wobec F5.10** (ms, CPU / GTX 1060, te same skrypty; Z-191):

| Przypadek | F5.10 | F6.9 |
|---|---|---|
| `DataLoader`, epoka 20 000×3×32×32, partia 128 | 251 / 255 | 100 / 188 |
| to samo z normalizacją | 489 / 327 | 315 / 217 |
| `RandomAffine`, obraz 3×32×32 | 0,5 / 7,0 | 0,34 / 2,2 |
| `ColorJitter` | 0,15 / 2,7 | 0,011 / 0,046 |
| `GaussianBlur` | 0,9 / 11 | 0,17 / 1,2 |
| `ElasticTransform` | 2,0 / 24 | 0,71 / 4,9 |
| `make_shapes_shortcut` (100) | 37 / 1355 | 37 / 39 |
| `make_copy_task` (500) | 11 / 666 | 0,44 / 0,8 |
| `make_bars_stripes` (200) | 31 / 715 | 29 / 29 |

**Od danych do modelu** (oba urządzenia liczyły jednocześnie, więc czasy są przybliżone). 1200 zdjęć PNG z dysku (CIFAR-10, 4 klasy), odbicie, `RandomAffine`, `ColorJitter`, normalizacja, mixup, mała CNN, 6 epok: test accuracy CPU 0,698 (4,2–6,6 s na epokę), GPU 0,625 (ok. 3,5 s).
Tekst, BPE (400 tokenów), `PackedSequenceDataset(64)`, `GPT2` (d_model 64, 2 warstwy), 5 epok: strata walidacji CPU 6,54 → 3,76 (ok. 7,3 s), GPU 6,40 → 3,78 (ok. 2,5 s).

**Proces.** Zadania „a” w F6 były cztery (F6.1a, F6.6a, F6.6b, F6.7a), tyle co w F5, a w F4 było ich 19. D-173 pomógł: dodatkowe zadania wynikały z przypadków brzegowych, a nie ze zmian kontraktu. Pominięte opcjonalne przeglądy: F6.3-C, F6.6-C, F6.6a-C, F6.6b-C i F6.8N-C.
Sonda nie znalazła błędów w pierwszych czterech, a F6.8N-C mógł wykryć K-887, bo prompt kazał pobrać zbiory od zera. Stąd reguła o sumach i adresach w AGENTS.md §6 (D-204).

**Sonda F7.** Każdy model zoo, GAN, DDPM, finetuning i detekcja: konstrukcja, forward, backward, krok, zapis i odczyt na CPU i GTX 1060, zasłonięte błędy na kopii pakietu z tymczasowymi poprawkami. Wynik to K-887–K-910 (§6) i starsze K z F7.
- Bez poprawek tworzą się i uczą: MobileNetV2, EfficientNet, ConvNeXt, DeiT, Swin (z podaną łatką), AlexNet, VGG, GoogLeNet, ViT-B/16, GPT-2 (bez `generate`), YOLOv3 (forward), `ConvLSTMClassifier`, `GAN.step` z własnymi modelami, LoRA bez dropoutu.
- Nie tworzą się albo padają w pierwszym forwardzie: ResNet, ResNeXt, RegNet, LLaMA, BERT (z głową MLM), T5, U-Net, DeepLabV3+, DDPM, DINO, CLIPLoss, `Generator`, Faster R-CNN, adaptery i prompty. Po tymczasowych poprawkach ResNet, LLaMA, BERT, T5, U-Net i DeepLab trenują na CPU i GPU.
- Zapis po dwóch krokach i odczyt do nowego modelu przed pierwszym forwardem daje bitowo ten sam wynik we wszystkich 14 sprawdzonych modelach.
- Liczba parametrów zgodna: MobileNetV2 (1,0 i 0,5), AlexNet (oryginał z grupami), VGG-11. Pozostałe różnice wyjaśniają K-492, K-493, K-503, K-525 i K-906–K-908.

**Detekcja (Z-191)**, float32, mediana, CPU / GTX 1060, dziś → jedno przeniesienie na host (ten sam wynik, także przy remisach): NMS 200 ramek 7,6 / 219 → 4,5 / 5,0 ms, 2000 ramek 93 / 1706 → 56 / 55 ms, `build_targets_per_scale` 8×12 ramek 7,1 / 188 → 5,8 / 17 ms.

**Dalej.** F7 rozpisana na F7.0–F7.18 (PLAN.md §4 i §6), kontrakt D-203, odpowiedzi właściciela D-204. Następny merge `rework` → `main` proponowany po F7.0a, na osobne polecenie właściciela (D-078). Od ostatniego (`a1a0fe3`) jest 116 commitów.
Dla strony czekają W1–W6: W4 na sesje T5 i T7, W5 na T1 i T6, W6 (`data.samples`) na T8.

### Punkt kontrolny F5 (F5.10)

Commity: `d779e38` (testy K-733–K-736), `77b051f` (naprawa), `19fa08a` (`n_epochs=30`, Z-219). Sonda na `19fa08a (clean)`, skrypty poza repo.

**Sprostowanie do opisu `77b051f`:** numery są tam źle przypisane. Prawidłowo: K-733 to granica wariancji w PCA i LDA, K-734 osobliwa kowariancja w LDA, K-735 średnia w IncrementalPCA, K-736 ujemne wariancje w IncrementalPCA. Kod i linia „Fixes” są poprawne.

- **Naprawa `decomp`** wobec scikit-learn. PCA `whiten` na iris × 1e-7: błąd 3,2 → 4e-15 (float64), do 4e-6 (float32). Rzut LDA na iris × 1e-7: 9,7 → 2e-14, w float32 ok. 1e-5. LDA z cechą powtórzoną, stałą albo zależną: `LinAlgError`, NaN albo błąd do 1,0 → 1e-14 (float32 do 1e-5).
  breast_cancer na GTX 1060: błąd rzutu 2,7e4 → 5e-4. IncrementalPCA (12 tys. próbek, partie po 4, float32): błąd średniej 2,3e-2 → 3,6e-4, wariancji 6,7e-3 → 1,2e-6. Kontrola czułości: 15 z 16 uszkodzeń wykrytych, szesnaste (`abs` zamiast obcięcia do 0) zmienia tylko zaokrąglenia.
- **Koszt naprawy** (float32, 2000 × 20, mediana, ms, `d779e38` → `19fa08a`): IncrementalPCA w 20 partiach CPU 4,8 → 5,0, GTX 1060 47 → 49. `fit` LDA i IncrementalPCA bez zmian ponad szum. `transform` PCA z `whiten` CPU 0,21 → 0,24, GTX 1060 0,54 → 0,71.
- **Uwaga, nie błąd:** cecha stała wewnątrz klas, ale różna między nimi, zostawia w float32 szum jako wariancję, więc LDA daje ogromne wagi. scikit-learn w float32 robi to samo.
- **Domyślne epoki:** nowy test pada przy 10 epokach (RMSE 1,92 i 1,89 wobec progu 1,16). Na 20 ziarnach błąd względem średniej: 10 epok 0,94–1,14, 20 epok 0,34–0,86, 30 epok 0,10–0,38.

**Kryterium M4 spełnione.** Każdy publiczny estymator na CPU (float64, float32) i GTX 1060 (float32) wobec scikit-learn 1.10.0, `recommender` wobec własnej pętli SGD. Największa różnica:

| Klasy | CPU float64 | CPU float32 | GTX 1060 |
|---|---|---|---|
| LinearRegression, Ridge | 4e-11 | 5e-5 | 5e-5 |
| Lasso, ElasticNet | 1e-9 | 6e-7 | 6e-7 |
| LogisticRegression (2 i 3 klasy) | 2e-7 | 4e-6 | 4e-6 |
| LinearSVC, LinearSVR: cel ponad optimum | 0,28%, 0,002% | tak samo | tak samo |
| GaussianNB, MultinomialNB, BernoulliNB | 2e-10 | 4e-6 | 2e-6 |
| KNNClassifier, KNNRegressor | 0 | 6e-8 | 6e-8 |
| Drzewa, AdaBoostClassifier, las bez losowości (klasyfikacja) | 1e-16 | 3e-8 | 3e-8 |
| GradientBoostingRegressor, las bez losowości (regresja), na zbiorze treningowym | 4e-16 | — | 8e-7 |
| Lasy i AdaBoostRegressor z losowaniem: średni wynik, 12 ziaren scikit-learn, naszych 6 (CPU) i 3 (GPU) | do 0,016 | do 0,010 | do 0,071 |
| KMeans, GaussianMixture | 1e-14 | 3e-7 | 3e-7 |
| MiniBatchKMeans: inertia ponad KMeans | 0,07% | 0,07% | 0,03% |
| PCA (też `whiten`), LDA, IncrementalPCA (wobec PCA całości) | 1e-14 | 4e-7 | 6e-6 |
| Dziesięć klas `preprocessing` | 1e-15 | 2e-7 | 2e-7 |
| MatrixFactorization, BiasedMF | 4e-16 | 2e-7 | 2e-7 |

- **Większe różnice to remisy.** GradientBoostingClassifier różni się o 0,17 już w pierwszym drzewie: reszty mają tam dwie wartości, a oba podziały (cecha 1 u nas, 3 w scikit-learn) mają ten sam zysk 0,680555555555555. GradientBoostingRegressor i las regresji różnią się tylko na nowych danych, tak samo jak dwa przebiegi scikit-learn z innym `random_state`.
- **Listy z promptu.** Wszystkie wymienione K są zamknięte (K-725 akceptowane), a wymienione D zapisane w §4. K-694–K-696 czekają na F7 (D-152), F6 nie zmienia `Trainer`.
- **K-719, cechy × 1e20 w float32.** `fit` kończy się bez wyjątku z nieskończonym stanem w: LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression, GaussianNB, PCA, a na GTX 1060 także IncrementalPCA i LDA (na CPU `LinAlgError`). KMeans, MiniBatchKMeans i GaussianMixture dają niejasny `ValueError: probabilities contain NaN`.
  Rozbieżny trening na zwykłych danych: LogisticRegression (lr = 1e3, cechy rzędu 100), LinearSVC i LinearSVR (lr > 2/reg), MatrixFactorization (lr = 0,1; jedna partia 2000 ocen; oceny rzędu 300), BiasedMF (lr = 0,5; oceny rzędu 300). Na GPU nie ma nawet ostrzeżenia. Pozostałe klasy kończą ze skończonym stanem. Propozycja: Z-220.
- **D-147.** Osobne commity przyspieszeń: F5.3N, F5.5N (2), F5.6N, F5.7N, F5.8N (2), F5.9. Typowy zysk na CPU 1,3–6 razy (`predict` drzewa do 17), na GTX 1060 zwykle 3–25 razy (PolynomialFeatures 167). Żadne K z F5 nie wynika z przyspieszenia. Koszt: `fit` zespołów na GTX 1060 +5–9%, węzeł drzewa z wagami +33% (to koszt D-163, nie przyspieszeń). Reguła zostaje.
- **Zadania „a”.** F4 miała ich 19, F5 cztery (F5.1a, F5.1b, F5.2a, F5.4a), z tego w `ml/` jedno. Kontrakt D-139 pomógł. Część poprawek po przeglądach weszła jednak osobnymi commitami do następnych zadań (F5.4, F5.6N, F5.7, F5.10).
- **Przeglądy C** w `ml/` znalazły m.in. K-703, K-707, K-717, K-727, K-734 i K-735, czyli po cichu złe wyniki. Zalecane przeglądy były więc potrzebne. Opcjonalnych F5.7N-C i F5.9-C nie było, a sonda nie znalazła w tych rodzinach nowych błędów.
- **Merge** `rework` → `main` po F5.2a był (`ee7ed12`, stan `6f0d489`). Od tego czasu na `rework` jest 72 commitów (do `19fa08a`).
- **Testy.** `core` 8202, `nn` 3914, `ml` 2145, `train` 1157, `tokenizer` 433, `data` 51. Najdłuższe: import pakietu 9 s, sekwencja skalera 4,7 s, determinizm akumulacji 3,4 s. Pojedynczo żaden nie decyduje o czasie, rośnie liczba testów.

**Sonda `data/` i `tokenizer/`** (te same warianty). Błędy: K-737–K-760, a przy pisaniu promptów doszły K-761 i K-762. Zgodne:
- `_grid_sample_chw` wobec torch `grid_sample` 2e-15, `resize_chw` wobec `interpolate(align_corners=True)` 2e-16, KFold wobec scikit-learn, cykl encode/decode BPE (bajty i znaki, oba tryby), `load_wine` i `load_breast_cancer_wisconsin` wobec scikit-learn co do wartości. Iris różni się w znanych dwóch wierszach UCI.
- 34 generatory: 29 działa na CPU, 26 na GTX 1060, wszystkie działające są powtarzalne i nie ruszają globalnego RNG. Próbne poprawki K-225 i K-227–K-229 na kopii działają na CPU i GTX 1060, a `make_regression` odtwarza współczynniki do 1e-6.
- Nie pobierano dużych zbiorów (20newsgroups, IMDB, CIFAR-100, SVHN, STL-10, Goodbooks, Pets, VOC, Fashion-MNIST, AG News). MovieLens: na tym komputerze certyfikat serwera jest odrzucany (niezaufany urząd), więc nie wiadomo, czy loader działa.

**Pomiary dla F6 (Z-191)**, mediana, każde urządzenie osobno, i5-4460 i GTX 1060:

| Operacja | CPU | GTX 1060 |
|---|---|---|
| Epoka `DataLoader`, 20 tys. × 3×32×32, partia 128: teraz / cała partia jednym indeksowaniem | 251 / 102 ms | 255 / 194 ms |
| To samo z `normalize` | 489 / 333 ms | 327 / 248 ms |
| `RandomAffine`, `ColorJitter`, `GaussianBlur`, `ElasticTransform` na obraz 3×32×32 | 0,5; 0,15; 0,9; 2,0 ms | 7,0; 2,7; 11; 24 ms |
| Jeden odczyt `float(xp.random.uniform())` | 3 µs | 207 µs |
| `make_shapes_shortcut` (100), `make_copy_task` (500), `make_bars_stripes` (200) | 37, 11, 31 ms | 1355, 666, 715 ms |

Augmentacja pojedynczych obrazów i generatory są więc na GPU 10–60 razy wolniejsze niż na CPU.

### Punkt kontrolny F4 (F4.11)

Stan na `5ed66e7 (clean)`. Kodu ani testów nie zmieniono. Właściciel przyjął propozycję ze wszystkimi rekomendacjami (D-139–D-141).

- **Kryterium F4 spełnione.** Przykład 02 z `ModelCheckpoint`, `EarlyStopping`, makro-F1 i CosineAnnealing, 2 epoki. Proces zabity po epoce 1, wznowienie z pliku w nowym procesie z innym ziarnem.
  GTX 1060, pełny CIFAR-10: wagi po epoce 1 i 2 oraz historia bitowo identyczne z przebiegiem bez przerwy, `val_acc` 0,7526, `val_loss` 0,714689. CPU, 640 obrazów: wagi po obu epokach także bitowo identyczne.
  Stan callbacków nie jest w pliku (D-124), więc `EarlyStopping` po wznowieniu liczy od nowa. W próbie na CPU przywrócił przez to inne wagi końcowe niż w przebiegu bez przerwy.
  Pułapka: numer epoki w zdarzeniach callbacków liczy się od 0, a w historii od 1.
- **K i D z promptu F4.11.** Wszystkie wymienione K zamknięte, wszystkie wymienione D wdrożone i opisane. Otwarte: K-647, K-653, K-654, K-655 (F5.1 i F5.2; K-653–K-655 naprawione w F5.1).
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
| M2 | Mała CNN na CIFAR-10 ≥ 70% test accuracy (GPU) | ✓ F3.6 (docs/archive/F3.md), 8 epok, bez AMP / z AMP. GTX 1060 (`fb6ee9b`) 82,39% / 81,91%. RTX 4090, RunPod (`b1a9a7e (clean)`) 81,98% / 81,93%. Potwierdzony w F3.27 (RTX 4090, RunPod, `a82dff3 (clean)`): 82,42% / 81,77%. F7.10 (RTX 4090, RunPod, `996545c (clean)`): 82,23% / 81,91%. F7.18 (RTX 4090, RunPod, `64f0c3d (clean)`, host AMD EPYC 7352): 82,05% / 82,31%. F8.15 (RTX 4090, RunPod, `54f8b9d (clean)`, Ryzen 9 7950X, z kernelami): 82,23% / 82,17% |
| M3 | Mały GPT na poziomie znaków generuje sensowny tekst (np. Tiny Shakespeare) | ✓ F3.13 (docs/archive/F3.md), Tiny Shakespeare, strata 1,517552 bez AMP i 1,527485 z AMP (RTX 4090, RunPod, `15eaec5 + uncommitted changes`, zacommitowane jako `7dd7901`). Potwierdzony w F3.14, próbki uznane za sensowne (D-093). Potwierdzony w F3.27 (RTX 4090, RunPod, `a82dff3 (clean)`): 1,522509 / 1,516683. F7.10 (RTX 4090, RunPod, `996545c (clean)`): 1,518413 / 1,522031. F7.18 (RTX 4090, RunPod, `64f0c3d (clean)`, host AMD EPYC 7352): 1,518622 / 1,526753. F8.15 (RTX 4090, RunPod, `54f8b9d (clean)`, Ryzen 9 7950X, z kernelami): 1,512080 / 1,519802 |
| M4 | Wszystkie estymatory `ml` zgodne ze scikit-learn | ✓ 2026-12-25 (F5.10, `19fa08a`), CPU i GTX 1060 |
| M5 | Portfolio-ready: README, przykłady, benchmarki, `rework` zmergowany do `main` | ✗ |

### Wcześniejsze wyniki testów

Przeniesione z wiersza „Testy” (D-202), od najnowszego. Do odczytu tylko przy porównaniach.

- **F8.14a** `check.py affected --base 79cf479`, `5ca984f + uncommitted changes` (kod i testy jak w `bb938dd`), i5-4460, GTX 1060. Wybrane 71 z 230 plików: CPU 4764, wolne CPU 90, GPU bez `slow` 1368 passed, 0 failed/skipped/xfailed. Ruff 6 bez wzrostu. 237 s. **Ostatni check.py full: F8.13a** `403d3f9 + uncommitted changes` (kod i testy jak w `9fa8cb2`), i5-4460, GTX 1060. CPU 23 250, wolne CPU 159, GPU bez `slow` 14 053 passed, 0 failed/skipped/xfailed. Ruff 6 bez wzrostu. 453 s. Ostatnie pełne `pytest -m gpu` na RTX 4090: F8.7 E6, `759649c (clean)`, 14 007 passed.
- **F8.14** `check.py affected --base 53532b7`, `5bd5c60 (clean)`, i5-4460, GTX 1060. Wybór przeszedł sam na komplet (nieznany plik `examples/04_tiny_stories.py`): CPU 23 258, wolne CPU 160, GPU bez `slow` 14 056 passed, 0 failed/skipped/xfailed. Ruff 6 bez wzrostu. 678 s.
- **F8.14, pierwszy przebieg** `check.py affected --base 53532b7`, `aad26bd (clean)`, i5-4460, GTX 1060. Komplet: 1 failed (`test_tiny_stories_example_offline`, `UnicodeEncodeError` cp1250 przy wypisywaniu próbki, naprawione w `5bd5c60`), 159 passed w wolnych CPU. 577 s.
- **F8.13-C** `check.py full` `540bbd7 + uncommitted changes` (tylko nowe testy), i5-4460, GTX 1060. CPU 23 237, wolne CPU 159, GPU bez `slow` 14 040 passed, 0 failed/skipped/xfailed. Ruff 6 bez wzrostu. 443 s.
- **F8.13N** `check.py affected --base a1802b4`, `a1802b4 + uncommitted changes`, i5-4460, GTX 1060. CPU 2339, wolne CPU 71, GPU bez `slow` 760 passed, 0 failed/skipped/xfailed. 188 s. Kod 1 tylko przez F401. Po usunięciu importu D-197, quick CPU 5 i GPU 4 passed, Ruff 6 bez wzrostu.
- **F8.13** `check.py affected --base cf5bff7` wybrał komplet, `cf5bff7 + uncommitted changes`, i5-4460, GTX 1060. CPU 23 205 passed i 14 xfailed, wolne CPU 159 passed, GPU bez `slow` 14 020 passed i 14 xfailed, 0 failed/skipped. Ruff 7 bez wzrostu. 836 s.

- **F8.10-C**, `check.py full`, `63c9370 + uncommitted changes` (tylko nowe testy), i5-4460, GTX 1060. CPU 23 197, wolne CPU 159, GPU bez `slow` 14 016 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 918 s.

- **F8.10 E4, krok 14**, `check.py full`, `1146a15 (clean)`, i5-4460 i GTX 1060. CPU 23 195, wolne CPU 159, GPU 14 012 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 560 s.
- **F8.10 E4, krok 12e**, `check.py full`, `4f27175 + uncommitted changes` (`7eb2315`), i5-4460 i GTX 1060. CPU 23 194, wolne CPU 159, GPU 14 008 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 475 s.
- **F8.7-C**, `check.py full --sequential`, `4c14cda + uncommitted changes` (tylko nowe testy), i5-4460, GTX 1060. CPU 23 179, wolne CPU 159, GPU bez `slow` 13 993 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 633 s.

- **F8.7 E6**, `759649c (clean)`, `check.py quick tests --slow -n 4` (i5-4460) CPU 23 179, wolne CPU 159, `pytest -m gpu` (RTX 4090, Ryzen 9 7950X, `nproc 13`) 14 007 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. **Przedostatni check.py full** F8.12-C (`74bc2cd + uncommitted changes`, i5-4460, GTX 1060), CPU 23 177, wolne CPU 159, GPU 13 957 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu.
- **F8.12b**, `check.py affected --base 4c95da0` na `bc3f2ec + uncommitted changes` (i5-4460, GTX 1060), 43/221 plików. CPU 2442, wolne CPU 73, GPU 778 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 190 s.

- **F8.12-C, ostatni check.py full** `check.py full` na `74bc2cd + uncommitted changes` (nowe testy, biblioteka bez zmian), i5-4460 i GTX 1060. CPU 23 177, wolne CPU 159, GPU 13 957 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 452 s.
- F8.12, `check.py affected --base cc35fcd` na `7132829 + uncommitted changes` (i5-4460, GTX 1060), 42/220 plików, CPU 2436, wolne CPU 73, GPU 771 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 188 s.
- F8.11e, `check.py full` na `417327c + uncommitted changes` (commit `986235e`), i5-4460 i GTX 1060. CPU 23 169, wolne CPU 158, GPU 13 945 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 465 s.
- F8.11d, `check.py full` na `840c347 + uncommitted changes` (commit `ec72bca`), i5-4460 i GTX 1060. CPU 22 954, wolne CPU 158, GPU 13 945 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 443 s.
- F8.11c, `check.py full` na `b3567ca + uncommitted changes` (commit `53791df`), i5-4460 i GTX 1060. CPU 22 931, wolne CPU 158, GPU 13 944 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 475 s.
- F8.11c K-1035, `check.py full` na `46288f6 + uncommitted changes` (commit `786787c`), i5-4460 i GTX 1060. CPU 22 655, wolne CPU 158, GPU 13 944 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 504 s.
- F8.11b-C, `check.py full` na `67c310a + uncommitted changes` (tylko nowe testy w `test_batch_regularizers.py`), i5-4460 i GTX 1060. CPU 22 624, wolne CPU 158, GPU 13 943 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 543 s.
- F8.11b, `check.py affected --base 21c227c` na `9616219 + uncommitted changes`, komplet 218/218 plików (wspólny base_regularizer.py), i5-4460 i GTX 1060. CPU 22 599, wolne CPU 158, GPU 13 943 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 412 s.
- F8.11b Z-322, `check.py full` na `9e6389a + uncommitted changes` (commit `f009648`), i5-4460 i GTX 1060. CPU 22 587, wolne CPU 158, GPU 13 935 passed, 0 failed/skipped/xfailed. Ruff 7 bez wzrostu. 517 s.
- **Ostatnie zadanie** F8.11, `check.py affected --base 1b72327` na `8cd6177 + uncommitted changes` (kod i testy z `b4ca1de` i `b899895`), i5-4460 i GTX 1060. Wybrane 40 z 217 plików: CPU 2798, wolne CPU 71, GPU 927 passed, 0 failed/skipped/xfailed. Ruff 7, o 2 mniej. 202 s. **Ostatni komplet** F8.10-C po sesji 3b, `check.py full` na `25c5717 + uncommitted changes` (nowy test w `test_second_order_replay.py`), i5-4460 i GTX 1060. CPU 22 505, wolne CPU 158, GPU 13 899 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 414 s. Dodatkowo wolne GPU (rdzeń, AMP, warstwy, Trainer) 7 passed w 31,68 s.

- F8.10 E po sesji 3b, `check.py full` na `792d76d + uncommitted changes` (krok 12d), i5-4460 i GTX 1060. CPU 22 503, wolne CPU 158, GPU 13 897 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 417 s. Dodatkowo wolne GPU 5 passed w 27,74 s (rdzeń, AMP, warstwy) i 2 passed w 7,53 s (Trainer).
- F8.10-C po sesji 3a, `check.py full` na `ae323af + uncommitted changes` (nowe testy w `test_second_order_replay.py`), i5-4460 i GTX 1060. CPU 22 492, wolne CPU 158, GPU 13 886 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 414 s. Dodatkowo wolne GPU z zakresu 7 passed w 33,20 s.

- F8.10 E po sesji 3a, `check.py full` na `22ffb8a + uncommitted changes` (krok 12c), i5-4460 i GTX 1060. CPU 22 487, wolne CPU 158, GPU 13 881 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 415 s. Dodatkowo wolne GPU z zakresu 7 passed w 28,82 s.
- F8.10-C po sesji 3, `check.py full` na `16480d7 + uncommitted changes` (nowy plik testów), i5-4460 i GTX 1060. CPU 22 463, wolne CPU 158, GPU 13 855 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 424 s. Dodatkowo wolne GPU z zakresu 7 passed w 30,78 s.

- F8.10 E po sesji 3, `check.py full` na `ed9f7dc + uncommitted changes` (treść `16480d7` bez dokumentów), i5-4460 i GTX 1060. CPU 22 461, wolne CPU 158, GPU 13 853 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 523 s. Dodatkowo wolne GPU z zakresu 7 passed.
- **F8.7-C po sesji 5**, `check.py full --sequential` na `117f2a0 + uncommitted changes` (tylko nowe testy), i5-4460 i GTX 1060. CPU 22 402, wolne CPU 158, GPU 13 788 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 804 s. Dodatkowo wolne GPU z zakresu 2 passed.
- **F8.7 E, sesja 5** (D-259), `0a1fe01 (clean)`. CPU 22 402, wolne CPU 158, pełny GPU 13 800 passed (RTX 4090, RunPod), 0 failed/skipped/xfailed. Ruff 9 bez wzrostu.
- **F8.7 E, sesja 4** (D-259), `6f21a30 + uncommitted changes`. CPU 22 402, wolne CPU 157, pełny GPU 13 797 passed (RTX 4090, RunPod), 0 failed/skipped/xfailed. Ruff 9 bez wzrostu.
- **Ostatni komplet** F8.10-C, sesja 2, `check.py full` na `fd96f7b + uncommitted changes` (tylko nowe testy), i5-4460 i GTX 1060. CPU 22 401, wolne CPU 157, GPU 13 722 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 509 s. Dodatkowo wolne GPU 1 passed (różnice skończone).

- F8.10 E, sesja 2, krok 8 (`6e86681`), `check.py full` na `1fc64cc + uncommitted changes`, i5-4460 i GTX 1060. CPU 22 384, wolne CPU 157, GPU 13 705 passed, 0 failed/skipped/xfailed. Ruff 9 bez wzrostu. 423 s. Dodatkowo wolne GPU 1 passed (różnice skończone).
- F8.10-C, `check.py full` na czystej kopii `d519e98 + uncommitted changes` (tylko nowe testy, bez kandydata kroku 4), i5-4460 i GTX 1060. CPU 22 195, wolne CPU 157, GPU 13 558 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 511 s. **Krok 4** (`70e4585 + uncommitted changes`) tylko kontrole częściowe, w tym 3 wolne GPU passed.

- F8.10 E krok 3 (`70e4585`), `check.py full` na `43a1074 + uncommitted changes`, i5-4460 i GTX 1060. CPU 22 175, wolne CPU 157, GPU 13 538 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian.
- **Ostatni komplet**: F8.7-C po sesji 3, `check.py full --sequential`, `ac0e801 + uncommitted changes` (tylko nowe testy), Intel Core i5-4460 i GTX 1060. CPU 21 913, wolne CPU 157, GPU 13 363 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 670 s.
- **F8.7 E, sesja 3**, `530f2a9 (clean)`, D-259. CPU 21 913, wolne CPU 157, RTX 4090 13 372 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian.
- **F8.7 E, sesja 2**, `79ef0e0 (clean)`, D-259. CPU 21 913, wolne CPU 157, RTX 4090 13 349 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian.
- F8.7-C kroku 4a, `check.py full --sequential` na czystym klonie `82ea9b4 + uncommitted changes` (tylko nowy test, bez kandydata kroku 5), Intel Core i5-4460 i GTX 1060. CPU 21 913, wolne CPU 157, GPU 13 284 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 631 s.
- F8.7 E, sesja 2, krok 5 przed stopem, `2437751 + uncommitted changes`, `quick`, Intel Core i5-4460 i GTX 1060. CPU 1534, wolne CPU 16, GPU 493 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian.
- F8.9a K-1010, `9359015` (`aa22d66 + uncommitted changes`), `check.py full`, Intel Core i5-4460 i GTX 1060. CPU 21 913, wolne CPU 157, GPU 13 276 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 511 s.
- F8.9a K-1009, `a034617` (`fa3e8da + uncommitted changes`), `check.py full`, Intel Core i5-4460 i GTX 1060. CPU 21 903, wolne CPU 157, GPU 13 266 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 510 s.
- F8.9-C, `0a24398` (`84092a2 + uncommitted changes`), `check.py full`, Intel Core i5-4460 i GTX 1060. CPU 21 890, wolne CPU 157, GPU 13 253 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 434 s.
- F8.9, kary aktywacji, `84092a2` (`226852c + uncommitted changes`), `check.py full`, Intel Core i5-4460 i GTX 1060. CPU 21 884, wolne CPU 157, GPU 13 251 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 407 s.
- F8.9, Faster R-CNN, `4f352f6` (`ed38e9f + uncommitted changes`), `check.py full`, Intel Core i5-4460 i GTX 1060. CPU 21 880, wolne CPU 157, GPU 13 244 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 446 s.
- F8.8-C, `7cee2c4` (`9316ae3 + uncommitted changes`, tylko nowe testy i dokumenty), `check.py full`, Intel Core i5-4460 i GTX 1060. CPU 21 878, wolne CPU 157, GPU 13 244 passed, 0 failed/skipped/xfailed. Ruff 9 bez zmian. 414 s, CPU równolegle z GPU.

- F8.8, `9316ae3` (`1e4418f + uncommitted changes`), `check.py affected --base 5a6b2c1`, 81/204 plików, Intel Core i5-4460 i GTX 1060. CPU 6911, wolne CPU 94, GPU 3175 passed, 0 failed/skipped/xfailed. Ruff 9 (−2). 281 s.
- F8.7a-C, `check.py full`, commit `a607771` (przebieg na `0200015 + uncommitted changes`, tylko nowe testy i dokumenty), Intel Core i5-4460 i GTX 1060. CPU 21 836, wolne CPU 156, GPU 13 242 passed, 0 failed/skipped/xfailed. Ruff 11 bez zmian. 452 s, CPU równolegle z GPU.
- Z-306, `5a6b2c1` (przebieg na `a607771 + uncommitted changes`), `check.py quick tests/scripts --slow` (D-202). CPU 129, wolne CPU 14 passed, 0 failed/skipped/xfailed. Ruff 11 bez zmian.
- F8.7a, `a01d200` (przebieg na `5a58677 + uncommitted changes`). `check.py quick tests/scripts --slow` (D-202). CPU 102, wolne CPU 14 passed, 0 failed/skipped/xfailed. Ruff 11 bez zmian.
- F8.7a, `5a58677`. `check.py full --sequential` na Intel Core i5-4460 i GTX 1060, `dc0041f + uncommitted changes`. CPU 21 822, wolne CPU 156, GPU 13 242 passed, 0 failed/skipped/xfailed. Ruff 11 bez zmian. 709 s.

- F8.7-C po sesji 1. `check.py full --sequential`, Intel Core i5-4460 i GTX 1060, `47e7092 + uncommitted changes` (tylko nowe testy). CPU 21 781, wolne CPU 153, GPU 13 242 passed, 0 failed/skipped/xfailed. Ruff 11 bez zmian. 639 s. Bez poda (`EXITED`).
- F8.7 E, sesja 1. `check.py full --sequential`, Intel Core i5-4460 i GTX 1060, `5fb772f + uncommitted changes`. CPU 21 781, wolne CPU 153, GPU 13 221 passed. Ruff 11 bez zmian. 585 s. RTX 4090, RunPod, AMD Ryzen 9 7950X, `nproc 13`, `fbdf374 (clean)`, pełne GPU 13 241 passed. W obu 0 failed/skipped/xfailed.
- F8.6, `check.py full` na i5-4460 i GTX 1060, `4efc02a + uncommitted changes`. CPU 21 776, wolne CPU 153, GPU 13 193 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 392 s.
- F8.5, `check.py full` na i5-4460 i GTX 1060, `b1c28dd + uncommitted changes` (DeepLab). CPU 21 772, wolne CPU 153, GPU 13 193 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 405 s.
- F8.4a, `check.py full` na i5-4460 i GTX 1060, `20804b1 + uncommitted changes` (komentarz DDPM i docstring FreezeManager). CPU 21 772, wolne CPU 153, GPU 13 193 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 516 s.
- F8.4-C, `check.py full` na i5-4460 i GTX 1060, `5c38dd4 + uncommitted changes` (nowe testy przeglądu). CPU 21 755, wolne CPU 153, GPU 13 175 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 495 s.
- F8.4, `check.py full` na i5-4460 i GTX 1060, `aba182e + uncommitted changes` (kod `1ec7ce7`). CPU 21 740, wolne CPU 153, GPU 13 171 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 471 s. Dodatkowo 2 wolne GPU z zakresu passed (11,18 s).
- F8.3-C, `check.py full` na i5-4460 i GTX 1060, `7976b82 + uncommitted changes` (nowe testy przeglądu). CPU 21 715, wolne CPU 153, GPU 13 135 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 474 s.
- F8.3 po Z-298, `check.py full` na i5-4460 i GTX 1060, `f2893d3 + uncommitted changes` (tylko docstring i STATUS.md). CPU 21 684, wolne CPU 153, GPU 13 105 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 404 s. Wcześniej na tej wersji `check.py quick --gpu` dla upsample dał 84 CPU i 86 GPU passed.
- F8.3, `check.py full` na i5-4460 i GTX 1060, `48af41e + uncommitted changes`. CPU 21 684, wolne CPU 153, GPU 13 105 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 447 s. Ponadto 16 wolnych GPU z zakresu F8.3 passed (16,38 s).
- F8.2-C, `check.py full` na i5-4460 i GTX 1060, `8af1cde + uncommitted changes` (nowy test przeglądu). CPU 21 663, wolne CPU 153, GPU 13 090 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 396 s. Potem zmienił się tylko `test_bidirectional.py` (D-197): `check.py quick` z `--gpu --slow` na `3e2abf0 + uncommitted changes`, CPU 33, GPU 17, wolne CPU 1 passed.
- F8.2, `check.py full` na i5-4460 i GTX 1060, `2bbb360 + uncommitted changes`. CPU 21 660, wolne CPU 153, GPU 13 090 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 395 s.
- F8.1-C, `check.py full` na i5-4460 i GTX 1060, `0c8d817 + uncommitted changes` (nowe testy przeglądu). CPU 21 636, wolne CPU 152, GPU 13 073 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian. 480 s.
- F8.1, `check.py full` na i5-4460 i GTX 1060, `aaf9189 + uncommitted changes`. CPU 21 619, wolne CPU 152, GPU 13 056 passed. 0 failed/skipped/xfailed. Ruff 11 bez zmian.
- F8.0, `check.py full` na i5-4460 i GTX 1060, `660e960 + uncommitted changes`. CPU 21 533, wolne CPU 152, GPU 12 970 passed. Mediana CPU 110,69 s. Po zmianie skryptu 58 szybkich i 11 wolnych testów skryptów passed.

- F7.17, i5-4460 i GTX 1060, `705ad70 + uncommitted changes`. `check.py full` 432 s. CPU 21 543 passed (160 s równolegle z GPU), wolne CPU 142 passed (219 s), GPU bez slow 12 970 passed (427 s). Wszędzie 0 failed/skipped/xfailed. Ruff 11 w lunarlearn i tests (spadek o 4), 0 w scripts. Ostatnie pełne `pytest -m gpu` na RTX 4090 w F7.10, ponowienie po K-939 w F7.18.
- F6.9, i5-4460 i GTX 1060, `50ae617 (clean)`. `check.py full --sequential`: CPU 20 180 passed (122 s, 3 procesy), wolne CPU 88 passed (102 s), GPU bez slow 12 673 passed (252 s). Zwykły `pytest` 20 180 passed (226 s). Wszędzie 0 failed/skipped/xfailed. Ruff 27 w lunarlearn, 0 w scripts. Pełne `pytest -m gpu` nieuruchomione od F5.1 (zadania bez poda, zaplanowane w F7.10).
- F6.8N, i5-4460 i GTX 1060, `f7e377b + uncommitted changes`. `check.py full` raz, 302 s. CPU 20 179 passed (140 s, 3 procesy), wolne CPU 88 passed (120 s), GPU bez slow 12 673 passed (298 s). Wszędzie 0 failed/skipped/xfailed. Ruff 27 w lunarlearn i tests (było 28), 0 w scripts. Sieć 22 passed. Pełne `pytest -m gpu` nieuruchomione od F5.1 (zadania bez poda).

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
| Backend CPU/GPU, config | `core/backend/` | Rdzeń | L4 | L4 | F8.7 E6 potwierdza L4 fuzji attention i odtwarzania aktywacji half, K-1019 zamknięte. F8.7 E5 dodaje `examples/gpu_kernels.py`, oba kierunki softmaksu tylko w przykładzie (D9). F8.7 E4 potwierdza fuzje rotary, GELU, Swish i SwiGLU oraz reguły drugiego rzędu (D-278). K-1013 zamknięte. F8.7 E2 potwierdza L4 kerneli normalizacji na ostatniej osi. F8.7 E1 potwierdza przełącznik kerneli, odtworzenie w checkpoint i import bez CuPy. Pomocniki, konteksty, CLI, stan generatorów i wycofanie zmian po błędach sprawdzone na CPU/GPU. Po `use_gpu()` predykcja, gradient i krok SGD w float32 zgadzają się z CPU. Wynik CPU potwierdzony w PyTorchu. Strażnik K-004 przechodzi. F3.2N potwierdziło obsługę oczekującego ziarna w `checkpoint` na CPU i GPU. F4.3a potwierdza zgodność pierwszej permutacji i szumu po odczycie stanu z CPU z CuPy (K-605). |
| Tensor, Parameter, autograd | `core/autograd.py`, `core/tensor/tensor.py`, `parameter.py`, `utils.py` | Rdzeń | L4 | L4 | F8.10 E kroki 1–3 dodają `autograd.grad` z opcją `create_graph`. Sesja 2 dodaje `backward(create_graph=True)` i `grad_tensor` (`ae32889`), naprawia K-1014–K-1016. Sesja 3 potwierdza grafy gradientu z AMP, `checkpoint`, hookami i zamrożonymi wagami. Sesja 3a naprawia filtrowanie dróg i sumowanie przed hookami w segmencie (K-1021, K-1023, K-1024). Sesja 3b naprawia odmrożenie wejścia i zgłasza błąd przy liczeniu gradientu z grafem wewnątrz segmentu (K-1025, K-1026). Sesja 4 odtwarza pełny graf po zamrożeniu wejść (K-1027) i potwierdza drugie pochodne fuzji z F8.7. F4.1N sprawdza kształty danych i gradientów przed zapisem (K-447). Gradienty, hooki, kopie, maski i promocja typów sprawdzone na CPU. Transfery z gradientem i `checkpoint` zgodne z PyTorchem, także na CuPy. Sprawdzono wczytywanie danych i gradientów między urządzeniami oraz narzędzia konwolucji i interpolacji grupy C. F1.7dN potwierdza zwalnianie wyników pośrednich w `checkpoint` (K-195). Sprawdzono rzeczywisty brak pamięci w puli CuPy i ponowienia po `MemoryError` (K-194). F3.1N potwierdziło zwalnianie grafu po `backward` oraz odtwarzanie losowań i `autocast` w `checkpoint` na CPU i GPU. F3.2N zamknęło K-099, K-109, K-220, K-221, K-420, K-422, K-424 i K-427. F3.2aN zamknęło K-423, K-425, K-428, K-430 i K-431. F3.9N zamknęło K-419. F3.14b zamknęło K-421 w rdzeniu (D-091). F3.26N zamknęło K-015. `Parameter.to_compute` normalizuje wagę przed rzutowaniem w `autocast`. F2.7N potwierdziło D-062 (K-252). F4.8N potwierdza wspólne `requires_grad` parametru i mastera (K-591). F5.1a i F5.2 potwierdzają zgodność metod `Tensor` z `ops`, w tym `reshape`, `transpose`, `all` i `any`. F8.1 potwierdza natywną kolejność bajtów i wczytywanie danych i gradientów zgodne z D-216. F8.3 potwierdza L4 dla zamrażania przez `Parameter.frozen`, także w AMP i checkpoint (D-252). F8.9 łączy gradienty wyjścia i kar aktywacji w jednej rekalkulacji na segment. |
| Operacje (116 funkcji) | `core/tensor/ops.py` | Rdzeń | L4 | L4 | F8.10 E2 obejmuje pochodne drugiego rzędu według D8 planu, także dla aktywacji, strat, okien i upsamplingu. E3 zamyka K-1017 i K-1018. Grupy A–D przechodzą przypadki z rejestru na CPU i GPU, w tym hooki, krańce sigmoidu i zakres etykiet. Grupa C obejmuje ścieżki awaryjnego przetwarzania kolumn z F1.7c, a grupa A granice `clip` z F1.7e. Grupa B przechodzi przypadki brzegowe `logsumexp`, powtórzonych zapisów `scatter` i gradientów `concatenate(axis=None)`. Testy A–D działają po przełączeniu w jednym procesie. 469 przypadków float32 sprawdza urządzenie wyników i gradientów przy przeciwnym ustawieniu backendu. F3.2N zamknęło K-109, K-221, K-313 i K-350, a F3.2aN K-429. F3.14b potwierdziło zwalnianie grafu bez `backward` dla wszystkich 89 operacji z gradientem. F5.1–F5.2 potwierdzają typy osi, liczb powtórzeń, szerokości i współczynników oraz ich zmianę przed `backward` na CPU i GTX 1060. F6.0a: `sin` i `cos` w rejestrze (91 operacji z gradientem), `ignore_index` i `label_smoothing` w `nll_loss` i `cross_entropy` zgodne z torch na CPU i GTX 1060. F8.1 obejmuje duże redukcje float16 poza autocast i docelowy rozmiar w upsample (D-231). |
| Mixed precision | `amp/` | Rdzeń | L4 | L4 | F8.10 E3 dodaje `amp.unscale` do kar gradientowych (D-280). Sesja 3a obejmuje przepełnienie w karze przy skończonych gradientach parametrów (K-1022). D-058 wdrożona. Redukcje i straty zachowują typ mastera. Potwierdzono gradienty na CPU i GPU, na CPU również wspólną skalę dwóch modeli względem `torch.amp.GradScaler`. F1.10b pokrywa akumulację, przerwanie iteracji, zwalnianie modeli oraz stan skalera. F2.7N potwierdziło integrację z `Trainer`, w tym odskalowanie przed clippingiem i aktualizację skali po odrzuceniu kroku. F4.10c: kontrola skończoności z jednym odczytem na urządzenie, trening małych M1–M3 zgodny z `torch.autocast` i `GradScaler` (GPU). |
| Module, kontenery, Stateful | `nn/*.py`, `nn/layers/base_layer.py`, `core/stateful.py` | Rdzeń | L4 | L4 | Zgodność forwardu i gradientów `Sequential` z PyTorchem. F2.1N potwierdziło przejście po drzewie, unikatowe parametry, inspekcję, niezależne kopie stanu i wczytanie leniwych wag przed pierwszym forwardem. Sprawdzono wczytanie stanu CPU ↔ GPU i zachowanie cykli oraz współdzielenia przez `Stateful.to`. F2.1a pokrywa kopie zwykłych tablic, ponowny zapis stanu odłożonego, tryby po `summary`, liczniki i krotki. F2.1aN potwierdza gradienty po `summary`, inspekcję dzieci warstw, `SharedBlock` dla zwykłego `Module`, przejście po zagnieżdżonych sekwencjach i walidację ich długości przy wczytywaniu stanu. F2.5N potwierdziło czyszczenie gradientu przez `Module.zero_grad` (K-095). F4.1N potwierdziło ścisły i częściowy odczyt, cykle, stan odłożony oraz wspólne wagi (D-065, D-123). Pierwszy forward pięciu modeli po przeniesieniu stanu CPU ↔ GTX 1060 zgadza się z modelem źródłowym. F4.1a zamyka K-594 dla warstw po pierwszym wywołaniu. F4.4b potwierdza odtworzenie ustawień kontenerów i zgodność ze starszymi stanami (K-608). F7.13c: jedno przejście `_TreeWalk` dla modułów i wag, zgodne ze starym kodem na losowych grafach. Otwarte K-304 (RegNetBlock, F7). |
| Aktywacje, inicjalizacje | `nn/activations/`, `nn/initializations/` | Rdzeń | L4 | L4 | F2.2N potwierdziło wartości i gradienty aktywacji oraz rozkłady i ortogonalność wag na CPU i w przypadkach GPU z F2.2. F2.2a sprawdza flagę `uniform`, losowość `Orthogonal` i domyślny bias. F2.2aN potwierdziło pojedyncze wywołanie hooków na wyniku końcowym, zachowanie float32 przy skalowaniu wag i działanie `leaky_relu` na CPU przy aktywnym GPU. F3.3N potwierdziło inicjalizację `Conv1D`–`Conv3D`, F3.7N konwolucji transponowanych. F3.9 i F3.15 potwierdziły obsługę auto w embeddingach i ConvLSTM. F3.15N potwierdziło fan wejść komórek RNN, LSTM i GRU. F3.2N potwierdziło gradient przybliżonego GELU po naprawie `power` (K-313). |
| Warstwy | `nn/layers/` | Rdzeń | L4 | L5 (`Conv2D`, `BatchNorm2D`, `ReLU`, `MaxPool2D`, `GlobalAveragePool2D`, `Dense` w przykładzie F3.6 oraz `Embedding` i `LayerNorm` w F3.13), L4 (pozostałe podstawowe, `Conv1D`–`Conv3D`, `Conv1DTranspose`–`Conv3DTranspose`, `DepthwiseSeparableConv2DTranspose`, pooling, BatchNorm1D–3D, GroupNorm, InstanceNorm i RMSNorm, PositionalEncoding, ClassEncoding, PatchEmbedding, ConvPatchEmbedding, PatchMerging, CheckpointBlock, ConvLSTMCell, ConvLSTM, RNNCell, LSTMCell, GRUCell, RNN, LSTM, GRU i SpectralNorm), L2 (Reshape, LeakyReLU, Concat, LambdaLayer, DropPath), L0 (pozostałe) | F8.10 E2 sprawdza drugie pochodne splotów, poolingu i normalizacji, a E3 `Embedding` z `padding_idx` i `CheckpointBlock`. F8.7 E2 potwierdza L5 LayerNorm w M3 oraz BatchNorm2D w M2, także z AMP. F3.22a potwierdziło oznaczenia wektorów LayerNorm i RMSNorm (D-114). F2.3N potwierdziło na CPU i GPU wartości oraz gradienty `Dense`, `Dropout`, `Flatten`, `Activation`, `ReLU` i `Identity` w przypadkach opisanych w docs/archive/F2.md. `Dense` z `tanh`, `he` i bez biasu przechodzi wznowienie treningu z Adamem i krok SGD po zmianie urządzenia. Przegląd F2.3N-C potwierdził te wyniki. F2.3a potwierdziło inicjalizację `auto`, skalę i normalizację przy transpozycji wag, metadane kształtu oraz `Dense` i `Dropout` na GPU w `autocast`. F2.3aN zamknęło K-325–K-327. F4.1N odrzuca nadmiarowe `keep_prob` przy ścisłym odczycie i pomija je przy częściowym (K-328). F3.3N potwierdziło wyniki i gradienty `Conv1D`–`Conv3D` na CPU i GPU, a dla `Conv2D` również trening na jednej partii i `autocast`. F3.4 potwierdziło wyniki i gradienty trzech warstw poolingu na CPU i GPU. F3.5N potwierdziło BatchNorm1D–3D na CPU i GPU, w tym statystyki bieżące i gradienty. Przegląd F3.5N-C potwierdził 50 kroków treningu zgodnych z PyTorchem i akumulację w `Trainer`. F3.7N potwierdziło wyniki i gradienty Transpose oraz warstwy separowalnej na CPU i GPU. F3.8N potwierdziło wartości i gradienty czterech normalizacji na CPU i GPU, w tym autocast, oraz poprawki BatchNorm (K-438–K-441). Przegląd F3.8N-C potwierdził 600 losowych konfiguracji z PyTorchem i trening BatchNorm po zmianie urządzenia i typu. F3.8a potwierdziło na GPU poprawność normalizacji przy małych i dużych wariancjach w `autocast` oraz na CPU kontrolę rozmiarów cech i kanałów (K-446, K-448). Przegląd F3.8a-C potwierdził na GPU 462 konfiguracje skali i liczby wartości oraz trening z `autocast` bez pomijanych kroków. F3.9 potwierdziło dodatkowo CheckpointBlock z gotowymi wagami na CPU i GPU. F3.9N potwierdziło też pierwszy krok z leniwymi wagami oraz embeddingi. F3.11N sprawdziło gradient paddingu przy wiązaniu wag na CPU i GPU. F3.14a potwierdziło rozgrzewkę kontenerów, kontrakt Reshape i walidację PatchMerging. Przegląd F3.14a-C znalazł regresję rozgrzewki dla bloku z samą leniwą MHA (K-473, naprawione w F3.14d). F3.15N potwierdziło wyniki i gradienty warstw rekurencyjnych, w tym w autocast na GPU, oraz trening LSTM i GRU na CPU. Przegląd F3.15N-C potwierdził 20 kroków i 20 kroków Adama wobec torch na CPU i GPU. F3.15a zamknęło K-477–K-479 (stan poza checkpointem, kontrola kształtu i jedna kopia wag na sekwencję w RNN, LSTM i GRU). Przegląd F3.15a-C potwierdził spadek pamięci grafu LSTM 256 → 256 z 2,38 do 0,31 MB na krok i zgodność z torch po 20 krokach Adama na CPU i GPU. F3.26N sprawdza parę (h, c) i kształty obu stanów LSTM (K-480). Wrapper SpectralNorm wywołuje Dense i Conv2D raz, także przy leniwej inicjalizacji. Wynik, gradienty i pięć kroków SGD zgodne z torch na CPU i GPU, także w `autocast` na GPU (K-400, D-007). F3.26a potwierdza inicjalizację wrappera także w CheckpointBlock, zgodność z `set_param` oraz komunikaty o błędnym stanie LSTM. Większość dziś nie powstaje lub nie przechodzi forwardu, a wartości po odsłonięciu opisuje „Punkt kontrolny F2.9”. Notatka z F1.11, że `AveragePool2D` działa, dotyczyła tylko kształtu. Wartości naprawiono w F3.4 (K-357). `conv2d.py` i `conv2d_transpose.py` usunięto zgodnie z D-006. F6.0a: `MaxPool1D` i `AveragePool1D` zgodne z torch na CPU i GTX 1060. F7.6: także `ceil_mode` w poolingu 1D i 2D. F7.4 potwierdziło L4 obu projekcji łatek z biasem, z normą i bez niej. F7.10a: konwolucje grupowe bez pętli po grupach, `RMSNorm`, `GroupNorm` i `InstanceNorm` jako jedna normalizacja, zgodne z torch. F8.2 potwierdza L4 również dla dwukierunkowych RNN, LSTM i GRU (D-251). |
| Funkcje strat | `nn/loss/` | Rdzeń | L4 | L2 | F2.4–F2.4N potwierdziły wartości i gradienty `CrossEntropy`, `MeanSquaredError` i obu strat binarnych na CPU, w tym dla predykcji `(N, 1)` i celów `(N,)` w obu stratach binarnych. Zaktualizowano docstringi czterech klas. `YOLOLoss` zależy od `train/models/detection/utils.py` (F7). F3.16 potwierdziło pozostałe straty i eksport `IoU`. Przegląd F3.16-C potwierdził losowe wejścia względem torch na CPU (float64) i GTX 1060 (float16 w `autocast`), także skrajne logity. F3.25 potwierdza wartości domyślne i dopuszczalne zera. F3.25N zamyka K-482 według D-100. F6.0a: `ignore_index` i `label_smoothing` w `CrossEntropy`. F6.6a: `CrossEntropy` przyjmuje też prawdopodobieństwa klas, zgodnie z torch na CPU i GTX 1060. F7.14 zamyka K-891, YOLOLoss L2. F7.14a potwierdza AMP i gradienty skrajnych ramek. F7.2a potwierdza walidację i zamianę `ignore_index` na `int` w konstruktorze `CrossEntropy`. |
| Optymalizatory (23) | `nn/optim/optimizers/` | Rdzeń | L4 | L4 | F8.7 E2 potwierdza L4 kerneli normalizacji na ostatniej osi. F8.7 E1 potwierdza wspólny kernel Adam i AdamW na GPU względem CuPy i torch w float32 i float64, także po wczytaniu stanu. F3.22a zamyka K-543–K-545 (D-114 i D-115). Przegląd F3.22a-C potwierdził Ranger21 i Muona na parametrach `LayerNorm` i `RMSNorm` oraz Shampoo z osiami długości 1 przez 50 losowych kroków względem wektorów torch i niezależnego Shampoo, na CPU i GTX 1060. Przegląd F3.22N-C potwierdził AdaFactor, Sophię, Shampoo i Muona przez 50 losowych kroków względem torch.optim i niezależnych wzorów oraz Ranger21 na 27 biasach i skalach względem kodu autorów na wektorach, na CPU i GTX 1060 (przed naprawą K-543 i K-544). F3.22N potwierdziło cztery ostatnie klasy i obsługę wektorów D-111 w Ranger21 i Muonie. F3.21a potwierdziło jednostki wag i zamianę EMA po zero_grad. Przegląd F3.21a-C potwierdził jednostki Ranger21 przez 50 losowych kroków względem kodu autorów w układzie torch na CPU i GTX 1060. Przegląd F3.21N-C potwierdził siedem klas F3.21 oraz AdaBound i LAMB przez 50 losowych kroków względem kodu autorów na CPU i GTX 1060. F3.21N potwierdziło 6 kroków CPU i 5 GPU dla siedmiu klas oraz poprawki D-108 i D-109. F3.20N potwierdziło osiem klas względem wyroczni przez 6 kroków CPU i 5 GPU, w tym zanik, delegowanie i pomijanie gradientów na CPU. F2.5–F2.5N potwierdziły pięć kroków `SGD`, `SGDMomentum`, `Adam` i `AdamW` względem PyTorcha na CPU i GPU, priorytet ustawień, kolejność zaniku oraz korekcję momentów po opóźnionym gradiencie. `Adam` przechodzi też test kontynuacji treningu po przeniesieniu stanu na GPU. Przegląd F2.5N-C potwierdził te wyniki przez 50 losowych kroków. F2.5a potwierdziło zanik `AdamW` na CPU i GPU oraz zanik po zmianie efektywnego kroku na CPU. F2.5aN potwierdziło zachowanie ustawień warstwy przy delegowaniu w czterech podstawowych klasach (K-332) i zgłaszanie braku licznika w stanie `Adam` i `AdamW` (K-334). F3.22N zamyka K-271, K-288 i K-332 dla wszystkich klas. F4.3-E, sesja 1 potwierdza wznowienie wszystkich 23 klas po nazwach na CPU i GPU (K-272, D-123). Sesja 2 potwierdza odczyt stanu przypiętego i współdzielonego Adama. L4 potwierdzone także dla odczytu stanu Adama przez plik trenera w obu kierunkach CPU ↔ GPU. |
| Schedulery (22), LR finder | `nn/optim/schedulers/`, `lr_finder/` | Zostaje | L2 | L2, L4 dla transferu CosineAnnealing i AdaS | F3.24a potwierdza D-118, wznowienie obu celów i obsługę pierwszego NaN, przegląd F3.24a-C także LR w `Trainer` dla W 0–3 z ReduceLROnPlateau, AdaS i CosineAnnealing, przerwanie wyjątkiem i stary zapis bez `best`. F3.23N i F3.24N potwierdzają wzory i wznowienie, w tym zagnieżdżony harmonogram i metryki NumPy. LRFinder ma testy siatki, EMA, progów, przywracania stanu oraz AMP na GPU. F4.3-E, sesja 2 potwierdza kontrolę stanu i wznowienie 22 klas oraz transfer CosineAnnealing między CPU i GPU (K-595, K-599). F4.3 krok 8a zachowuje skalary Pythona (K-600, D-130). |
| Regularyzatory | `nn/regularizers/` | Zostaje | L2 | L2 dla kar wag i InformationBottleneck | F3.25–F3.25N potwierdzają wartości i gradienty kar wag i KL, MaxNorm po kroku, kompozycje i stan SharpnessAware. F3.25a potwierdza jednostki Dense i Conv na CPU, zmianę CPU → GPU oraz wywołania na modelu w autocast (K-567–K-569, D-120). Przegląd F3.25a-C potwierdził kary i MaxNorm na `Conv1D`–`Conv3D`, transponowanych i `Dense` (groups 1, 2, 4) z torch na CPU i GTX 1060 oraz trening 10 kroków z Conv2D. F3.25b potwierdza zmianę dtype, KL z wyjść float16, jednostkę wektora i bezpośrednie loss w autocast (D-121). F4.2 potwierdza odtworzenie λ, wartości i gradientów kar złożonych oraz kontrolę struktury przed zapisem. `SharpnessAware` L4 w `Trainer` (K-1032, F8.11b). Wartość i gradient zgodne z torch, także wagi po SGD z akumulacją i AMP. Jacobian, HessianTrace i Contractive w osobnym wierszu niżej. F4.9N zamyka K-398 (D-127, D-135): `Activity` jako `activity_regularizer` L4 (wagi po krokach SGD w `Trainer` jak w torch na CPU w float64, z akumulacją, i na GTX 1060 z AMP), `Noise`, `ActivationHook` i `FisherLogit` L2 (CPU). F4.9N-C potwierdza kary wewnątrz Sequential, SharedBlock i SpectralNorm oraz na wyjściu CheckpointBlock. F4.9a, F4.9b i F4.9c zamykają K-637–K-643 (D-136). `Noise` w trybie `consistency` powtarza wywołanie z pozostałymi argumentami bez ponownych kar potomków. F7.8 potwierdziło z torch globalne L1 i L2 dla attention i ViT z biasami (K-922). F7.13b (D-236): kary aktywacji liczone w precyzji głównej pod `autocast`, gradienty przy S = 65536 zgodne z przebiegiem bez AMP na GTX 1060 dla `Activity`, `Noise`, `FisherLogit` i `ActivationHook`. F8.9 potwierdza kary wewnątrz `checkpoint` i `CheckpointBlock`, również z AMP i przy akumulacji gradientów. |
| Reparametryzacje wag | `nn/normalization/` | Zostaje | L2 | L4 | F3.26N (`9c27d51`). WeightNorm i SpectralNorm zgodne z PyTorchem dla obu układów Dense i grupowego Conv2D. Pięć kroków SGD na CPU i GPU, także `autocast` na GPU. Gradient W/σ potwierdzony różnicami centralnymi, σ splotu przez SVD. Sprawdzono stan i gradienty między urządzeniami. Przegląd F3.26N-C: 20 kroków SGD na losowych `Dense` i `Conv1D`–`Conv3D` z grupami, z zanikiem i dwoma forwardami w grafie, zgodne z torch na CPU i GTX 1060 w układzie kontraktu. F3.26a (D-122) potwierdza jednostki Dense i splotów 1D–3D w obu kierunkach z 1 i 2 grupami oraz grupowego Conv2D w float32 na GPU. |
| ResBlocki | `nn/resblocks/` | Zostaje | L3 | L2/L4, Basic także L3 | F3.17N (`5257bef`), sześć bloków zgodnych z PyTorchem na CPU i GPU, dwa Basic przeuczają partię na CPU. Przegląd F3.17N-C potwierdził 10 kroków SGD w treningu i ewaluacji (CPU, GTX 1060), liczbę parametrów Basic i Bottleneck względem torchvision (bez biasów konwolucji) i wczytanie stanu w `Sequential`. F3.17a zamknęło K-484–K-489 (D-101), sprawdzono też liczby parametrów dziewięciu bloków i obu ResNetów. Przegląd F3.17a-C: 10 kroków SGD w treningu i ewaluacji (CPU, GTX 1060), całe ResNet-18, ResNet-50 i ResNeXt-50 32×4d z bloków zgodne z torchvision. F7.5: konstruktory przyjmują liczby całkowite NumPy (K-494). |
| Inception, DeepSupervision | `nn/inception/`, `nn/deepsupervision/` | Zostaje | L3 | L2/L4, V1 i DeepSupervision także L3 | F3.18N. Forward i gradienty jak w torch na CPU i GPU, przeuczenie partii na CPU. F3.18a (D-102) potwierdza gradienty z expand, stan, liczbę parametrów i typ straty po zmianie urządzenia. F7.2 potwierdza wznowienie z funkcją i metodą (D-206). F7.6: `kernel_5x5` w V1. |
| Transformer, attention | `nn/transformer/` | Zostaje | L3 | L5 (`Transformer` w trybie decoder-only, F3.13), L4 (kernele F3.10 i `MultiHeadAttention`), L4 (FeedForward, EncoderBlock, DecoderBlock, maski sekwencji i pozostałe tryby Transformer), L4 (ViT, SwinBlock, SwinTransformer i WindowAttention), L0 (pozostałe) | F8.7 E6 potwierdza L4 fuzji skalowania, maski i softmaksu na GPU oraz L5 dekodera M3 bez AMP i z AMP. F3.10N potwierdziło działanie na CPU i GPU, w tym GQA, cache i tryby pozycji. Przegląd F3.10N-C potwierdził 700 losowych konfiguracji MHA z referencją torch (CPU, GPU, `autocast`), 3600 kroków dekodowania z cache i brak przecieku przyszłości także w float16. F3.11N potwierdziło trzy warianty modelu z PyTorchem i dekoder GPU w `autocast`. F3.14a zamknęło K-465, K-467 i K-468. Przegląd F3.14a-C potwierdził to w 1500 konfiguracjach kernela i 500 MHA w `autocast` na GTX 1060 oraz w 60 konfiguracjach trybu relative z cache i uwagą krzyżową na CPU i GPU. F3.14d potwierdziło zakres tabel i odtworzenie stanu w trybie relative (D-095). F3.19 potwierdziło indeks pozycji względnych. F3.19N potwierdziło ViT i Swin z PyTorchem na CPU i GPU, w tym gradienty, wczytanie stanu i autocast. Przegląd F3.19N-C potwierdził Swin z oknem 4 i dwoma etapami wobec niezależnej referencji (także H ≠ W) i maskę w 256 przypadkach. F3.19a potwierdziło regułę przesunięcia na siatkach 4×4 i 4×8, walidację siatek, rozmiary ViT zależne od trybu pozycji i skalę odchyleń względnych (D-105). Pozostaje brak `__init__.py` w `transformer/utils/`. F7.4 potwierdziło na CPU i GTX 1060 biasy uwagi, RMSNorm, SwiGLU, opcje projekcji, cache i maskę z bufora. Poziomy bez zmian (D-212). Przegląd F7.4-C potwierdził 300 losowych konfiguracji z referencją torch na CPU i GTX 1060. F7.8 zamknęło K-528 i K-924, otwarte K-926. F7.10a: krok dekodowania bez maski przyczynowej i pełnej tablicy pozycji, wyniki bitowo bez zmian. F8.14a: złączony SwiGLU kończy inicjalizację aktywacji jak na CPU (K-1052, GTX 1060). |
| GAN | `nn/gans/` | Zostaje | L3 | L2 (straty, szum, SGD CPU, AMP, DCGAN, EMA, pomiar kar), L3 (MLP z SpectralNorm) | F7.13 i F7.13N (`ac94941`). Przegląd F7.13N-C potwierdził warstwy DCGAN wobec torch, tryby warstw i bitowe wznowienie (CPU, GTX 1060 z AMP). Trzy ziarna powyżej progów L3 (sonda F7.13). F8.12 (D-291) dodaje L2 dla gradientów WGAN-GP i R1 oraz kroków Wasserstein, L3 dla R1. Przegląd F8.12-C potwierdził cztery straty z każdą karą wobec torch i bitowe wznowienie (CPU, GTX 1060 z AMP), K-1040 naprawione w F8.12b (D-292). L2 dla R1 ze wszystkimi stratami i obu kar przy S = 65536. F7.13a (`d04de76`): kary aktywacji w kroku wobec torch (CPU) i z AMP (GTX 1060), `distribution` i `truncation` w `generate`. F7.18 (RTX 4090, `64f0c3d`): ziarno 2026 8/8 skupisk, 89,9% w promieniu 4σ; sonda D-203 na CPU i GPU bez błędów, wznowienie bitowe. |
| Trainer | `train/trainer.py` | Rdzeń | L3 | L4 | F3.18N potwierdziło wspólne kroki SGD i harmonogramy głowic na CPU. F3.13 potwierdziło trening GPT i walidację po spłaszczeniu osi partii i czasu. F2.7N potwierdziło zgodność z PyTorchem, historię, akumulację, obsługę NaN/inf i walidację. Model przeucza jedną partię na CPU i na GPU z AMP i bez AMP. F2.8 potwierdziło zbieżność na pełnym MNIST we wszystkich trzech wariantach (M1). F2.8a potwierdziło ponowienie po przerwaniu na CPU i GPU z AMP oraz odrzucanie pustych epok. F3.6 potwierdziło zbieżność CNN na CIFAR-10 na GPU z AMP i bez AMP. F3.24N potwierdza D-075 z akumulacją, odrzucaniem i wznowieniem treningu, przegląd F3.24N-C także losowe konfiguracje, AMP z odrzuceniami i przerwanie wyjątkiem. F3.24a potwierdza LR i wagi z rozgrzewką i metryką w dwóch kolejnych train(). F4.4N potwierdza kolejność hooków i callbacków oraz zatrzymanie po epoce (D-124). F4.3 potwierdza wznowienie między epokami na CPU, GTX 1060 (w tym AMP), CPU ↔ GPU i w nowym procesie CPU. F4.7 potwierdza metryki w historii, pasku, evaluate i callbackach, także z AMP (D-133). Poziom bez zmian. F4.3a potwierdza bitowo zgodne wznowienia CPU → GPU z tasowaniem i szumem gradientu. F4.7a potwierdza wyniki całego zbioru w historii i evaluate na CPU. F5.2 potwierdza osobne losowanie wag leniwych warstw (D-140) i schedulery przypisane lub zastąpione po utworzeniu `Trainer`, także po wznowieniu. F5.2a potwierdza schedulery przypisane, zastąpione i usunięte w trakcie `train()` oraz schedulery warstw i parametrów głowic (D-151). F7.1 potwierdza stałą kolejność schedulerów, ręczną rejestrację i głowicę jako funkcję (D-152, K-694–K-696). F7.2 potwierdza ważenie pozycjami i osie klas na CPU i GPU, także z AMP (D-208). F8.11b (D-287) potwierdza kary bieżącej partii przy akumulacji, AMP, deep_supervision i wznowieniu z NPZ. |
| Callbacki, metryki, grad processor, scheduler manager, freeze manager | `train/callbacks/`, `metrics/`, `gradient_processor/`, `scheduler_manager/`, `freezemanager/`, `utils/` | Zostaje | L2 | L2 częściowo | F3.24N potwierdza obsługę step, batch i metryk przez SchedulerManager (L2). F2.6b rozszerza testy GradientProcessor i accuracy (K-341–K-345). F2.6aN potwierdza GradientProcessor, rejestrację i wywołania SchedulerManager na atrapach oraz accuracy. Callbacki L2 po F4.4N (D-124), w tym gradient_check na Dense i Conv2D w float64 oraz Dropout na GPU. Przegląd F4.4N-C (docs/archive/F4.md) potwierdza losowe sekwencje metryk, także z AMP i odrzuconymi krokami. F4.4a potwierdza D-132 na CPU (NaN, nieskończoności, małe gradienty i skala straty), poziom L2 bez zmian. Po F4.5N klasyfikacja i regresja L4 (11 metryk, D-125). Po F4.6N IoU, Dice i BoxIoU L4. BLEU, CorpusBLEU, ROUGE-L, Perplexity, SSIM, FID i oba Inception Score L2. Po F4.6a mAP L4 dla Tensor i tablic NumPy/CuPy, CorpusBLEU L2 z regułą krótszej referencji. Przegląd F4.6N-C (docs/archive/F4.md) potwierdza te poziomy losowymi sondami na CPU i GTX 1060. F4.7 wykryło ograniczenia update/value części metryk F4.6 (K-629 i K-630). F4.7a zamyka oba problemy, InceptionScore L4, pozostałe poziomy bez zmian. F4.7b potwierdza SSIM L2 i mAP L4 także przy innym aktywnym backendzie. Po F4.7c InceptionScoreSplit L4 (K-633, D-125), także dla partii z różnych urządzeń. FreezeManager L4 po F4.8N i F4.8a (D-134). Zamrażanie i odmrażanie przez callback zgodne z PyTorchem na CPU i GTX 1060 dla SGD, SGDMomentum, Adam i AdamW (D-126). F5.2: GradientProcessor działa z parametrami na CPU i GPU naraz (K-647, GTX 1060). F6.0a: `ConfusionMatrix` zgodna ze scikit-learn. F7.1: SchedulerManager zapamiętuje ręczne rejestracje i pomija głowice bez `modules()`. F7.2 potwierdza F1 po usunięciu paddingu i ponowną rejestrację schedulerów (D-207). F7.2a potwierdza IoU i Dice po spłaszczeniu pikseli przez `Trainer`. F7.3a potwierdza ModelEMA L2 na CPU i GTX 1060 po naprawie K-918–K-921. Zdarzenia walidacji L2 na CPU i GTX 1060 (D-210). F8.14a potwierdza ModelEMA z LLaMA na GTX 1060, z AMP i bez. |
| Finetuning (LoRA, adaptery…) | `train/finetuning/` | Zostaje | L3 | L3 | F7.16N (`2e267e2`). F7.16a: macierze W i generowanie z promptem. LoRA L3 na CPU, zgodność z PyTorch, transfer stanu na GPU. BitFit, adaptery i prompty sprawdzone w treningu i odczycie stanu, bez osobnej próby zbieżności L3. F7.18 (RTX 4090, `64f0c3d`): LoRA na ziarnie 2026 0,996 wyniku pełnego finetuningu, zamrożone wagi bez zmian; wrappery na modelu leniwym zgłaszają `RuntimeError`. |
| Zoo: vision | `train/models/vision/` | Zostaje | L1 (ResNet: L3) | L3 i L4 (ResNet: ResNet-18 88,7–91,9% na CIFAR-10), L4 bez L3 (ResNeXt, RegNetY, GoogLeNet), L2 (SEBlock, MBConv i ConvNeXtBlock, małe ViT i DeiT, głowica i strata DINO), L1 z porównaniem CPU↔GPU (DINO, EfficientNet, ConvNeXt, MobileNetV2, VGG, AlexNet i Swin), L0 (pozostałe) | `pretrained=True` zgłasza błąd zgodnie z D-010. F7.5: małe ResNety i RegNetY zgodne z torch przez 3 kroki SGD, CPU↔GPU, liczby parametrów jak w torchvision. Treningu do progu (L3) nie sprawdzono. F7.6: GoogLeNet zgodny z torch przez 3 kroki SGD, 6 624 904 parametrów. F7.7 potwierdziło liczby parametrów, gradienty i kroki SGD, zapis po dwóch krokach oraz wynik po wczytaniu. Porównanie z torch obejmuje trzy bloki. K-060 zamknięte dla inicjalizatorów. F7.8 potwierdziło liczby parametrów, kontrakt wyników i zapis stanu trzech rodzin transformerów wizyjnych. F7.17 zamyka K-905. DINO z małym ViT przechodzi zapis i porównanie CPU↔GPU, bez próby zbieżności. F7.10: cały ResNet-18 zgodny z torch przez 6 kroków SGD z momentum (1,5e-12). Modele z konwolucją grupową bardzo wolne (Z-272). F7.18 (RTX 4090, `64f0c3d`): ResNet-18 91,78% na ziarnie 44; sonda D-203 na CPU i GPU bez błędów, liczby parametrów zgodne z torchvision i timm. |
| Zoo: nlp | `train/models/nlp/` | Zostaje | L1 (GPT-2 mały: L3) | L4 (GPT-2, LLaMA i BERT: zgodne z torch przez 5 kroków Adama i CPU↔GPU, `generate`: zgodne z pętlą pełnych forwardów i CPU↔GPU), L1 (T5: bez porównania z torch, CPU↔GPU zgodne), trening L3 małego GPT-2 na zadaniu kopiowania i na Tiny Shakespeare (strata walidacji 1,55) | `pretrained=True` zgłasza błąd zgodnie z D-010. F7.9N: liczby parametrów GPT-2 i LLaMA-7B jak w publikacji, BERT bez embeddingu segmentów. T5 ma opisane odstępstwa (Z-268). F7.10: trening GPT-2 na tekście na RTX 4090, F7.10b: `ModelEMA` działa bez obejścia, wspólna waga BERT sprawdzana przy odczycie stanu, `generate` przyjmuje liczby całkowite NumPy. F7.18 (RTX 4090, `64f0c3d`): GPT-2 na ziarnie 7 1,543392, z `ModelEMA` 0,99 1,533923; `generate` z cache i bez cache te same tokeny. |
| Zoo: segmentation | `train/models/segmentation/` | Zostaje | L1 (U-Net: L3) | U-Net L3, DeepLabV3+ L2, DeepLabV3 L1 | F7.11. U-Net i DeepLabV3+ zgodne z torch na CPU (wynik i gradienty), zgodność CPU↔GTX 1060 i wznowienie po dwóch krokach na obu urządzeniach. U-Net przekracza 0,80 mIoU na nowych figurach. DeepLabV3 sprawdzony dla różnych rozmiarów wejścia. F7.18 (RTX 4090, `64f0c3d`): U-Net na ziarnie 2026 IoU 1,000. |
| Zoo: detection | `train/models/detection/` | Zostaje | L1 | YOLOv3 L2, mały detektor L3, Faster R-CNN L3 (mały backbone), RoIAlign i głowice L2 | F7.14a potwierdza cele z DataLoader, NMS i L3 po zmianie straty. F7.14 potwierdza IoU, NMS, cele i dekodowanie na CPU i GPU, YOLOv3 na trzech skalach i trening małej sieci. `FasterRCNN` i publiczne komponenty eksportowane od F1.1 (D-015). F7.15 potwierdza głowice L2. F7.15N potwierdza inferencję na CPU i GPU, kolejność kotwic RPN i gradient RoIAlign. F7.15a potwierdza zgodność z kotwicami, AMP i filtrowanie pustych ramek (D-242). F7.18: sonda D-203 bez błędów poza K-995 (`RoIAlign` na GPU z ramkami NumPy, F8.4). F8.8 potwierdza cztery straty, gradienty, AMP i trening na kształtach. F8.9 sprawdza tryb RPN przed wywołaniem backbone (D-266). |
| Zoo: diffusion, hybrid | `train/models/diffusion/`, `hybrid/` | Zostaje | L1 (DDPM toy: L3) | DDPM 2D L3 (osiem skupisk potwierdzone w F7.12a), UNetEpsPredictor L1, CLIP i ConvLSTMClassifier L3, CLIPLoss L2, pozostałe L0 | F7.17 potwierdza dopasowanie 8 par w obu kierunkach, klasyfikację kolejności klatek i zgodność CPU↔GPU po odczycie wag. F7.12 potwierdza rozkład normalny, trening z EMA i zgodność U-Net CPU↔GPU. F7.18 (RTX 4090, `64f0c3d`): DDPM przechodzi na 7 z 8 nowych ziaren na GPU i na 2 z 2 na CPU; ziarno 2026 na GPU nie spełnia tylko warunku energii (Z-295, F8.4). |
| Skrypty treningowe | `examples/train_yolo.py`, `examples/train_clip.py`, `examples/train_dino.py` | Zostaje | — | — | Przeniesione zgodnie z D-011. K-026 zamknięte (F7.17). |
| DataLoader, splity, collate | `data/dataloader/` | Rdzeń | L3 | L2 częściowo | Podziały i `compute_channel_mean_std` L2, także na GTX 1060: zgodne ze scikit-learn i NumPy w float64 (F6.3). F2.6N potwierdziło partie, typy, shuffle, normalizację, drop_last i domyślny collate. F6.4: wszystkie zbiory i `collate_*` mają testy na CPU i GTX 1060. F6.4N: wszystkie te testy przechodzą na CPU i GTX 1060, partie z tablic bitowo zgodne z poprzednimi, co potwierdził przegląd F6.4N-C. F6.6b: K-810–K-815 naprawione, cała partia naraz także z `PairedDataset` i z kolumn `DictDataset`, bitowo jak przedtem. F8.1 zamyka K-852 dla próbek i partii ArrayDataset, PairedDataset i DictDataset. |
| Pobieranie zbiorów | `data/datasets/` | Zostaje | L2 | L4 | F6.8N, 25 loaderów na lokalnych plikach na CPU i GTX 1060. Sieć 22 passed, w tym 12 krótkich odczytów dużych plików. Ograniczenia źródeł w K-885 i K-886. F7.0a: 20 Newsgroups pobiera się i zgadza z archiwum, sumy wszystkich plików mają test i źródło (tabela w sekcji F7.0a (docs/archive/F7.md)). F8.14: nowy `load_tiny_stories` (26 loaderów), sumy obu plików z pełnego pobrania, sieć 2 passed. |
| Augmentacje | `data/augmentation/` | Zostaje | L2 | L4 | Całość zgodna z PyTorchem, NumPy, scikit-learn i wzorami, te same wartości na CPU i GTX 1060 przy tym samym ziarnie: obrazy, mixup i cutmix (F6.5, F6.5N), szeregi, tabele i tekst (F6.6). Etykiety z mixup i cutmix przyjmuje `CrossEntropy` (F6.6a). F6.8 sprawdza WordNet z atrapą NLTK, F6.8N naprawia komunikaty K-059. |
| Generatory syntetyczne | `data/synthetic/` | Zostaje | L2 | L4 | Etykiety, maski, ramki, cele sekwencji i odpowiedzi zgodne z definicjami, rozkłady ze scikit-learn, te same wartości na CPU i GTX 1060 przy tym samym ziarnie (F6.7, F6.7N). F6.7a zamknęło K-866–K-871 z przeglądu F6.7N-C. Z-248 przyspieszyło generowanie plam bez zmiany wyników. F6.8N zamknęło K-873–K-875. |
| Klasyczne ML | `ml/` (10 podpakietów) | Zostaje | L2 | L2, wyniki także na GTX 1060 | F5.10: wszystkie klasy zgodne ze scikit-learn, otwarte tylko K-719 (naprawione w F6.1).  `Normalizer` zgodny ze scikit-learn dla `l1`, `l2` i `max`. Akumulacja wierszy z powtórzonymi indeksami sprawdzona na CPU i GPU. F5.3: `preprocessing` zgodny ze scikit-learn w zwykłych przypadkach (L2, wartości także na GTX 1060), kontrakt D-139 w rejestrze testów. F5.3N: `ml/base.py` i `preprocessing` spełniają kontrakt na CPU i GTX 1060, bez xfaili. Pozostałe rodziny: tylko sonda F4.11 („Punkt kontrolny F4” w §1). F5.4N: `linear` zgodne ze scikit-learn (L2, kontrakt i wyniki także na GTX 1060), `ml/base.py` i `preprocessing` bez otwartych K. F5.5N: `tree` zgodne ze scikit-learn (L2, kontrakt i wyniki także na GTX 1060), z `sample_weight` i `max_features`. F5.6: `ensemble` ma testy wobec scikit-learn, predykcje GradientBoostingRegressor są z nim zgodne, a naprawy wszystkich sześciu klas (w tym kontrakt) robi F5.6N. F5.6N: `ensemble` zgodne ze scikit-learn (L2, kontrakt i wyniki także na GTX 1060). Otwarte w F5: K-658, K-659 i K-702 (`recommender`), K-674, K-705 (identyfikatory), K-709, K-719. F5.4a: `eps` i `tol` w `linear` nie zależą od jednostek danych, a kolumny liniowo zależne nie dają NaN. F5.5: `tree` bez wag i `max_features` zgodne ze scikit-learn na danych bez remisów (CPU i GTX 1060); otwarte K-664, K-665, K-720, K-721 i kontrakt. F5.7: `svm` zgodne ze scikit-learn w zwykłych przypadkach, `naive_bayes` i `neighbors` w float64 poza K-670 i K-712, kontrakt w rejestrze z xfailami do F5.7N. F5.7N: `svm`, `naive_bayes` i `neighbors` zgodne ze scikit-learn (L2, kontrakt i wyniki także na GTX 1060), bez xfaili w `tests/ml`. F5.8: `cluster` i `decomp` mają testy wobec scikit-learn (CPU i GTX 1060) z xfailami do F5.8N, nowe K-730–K-732. F5.8N: `cluster` i `decomp` zgodne ze scikit-learn (L2, kontrakt i wyniki także na GTX 1060), bez xfaili. F5.8N-C: przegląd bez poważnych uwag. Otwarte: K-733–K-736. F5.9: `recommender` zgodny z pętlą SGD w NumPy (L2, kontrakt i kroki także na GTX 1060). Wszystkie rodziny spełniają kontrakt D-139. F6.0a: `feature_importances_` i `DBSCAN` zgodne ze scikit-learn na CPU i GTX 1060. F6.1: `fit` z NaN albo inf w modelu zgłasza `ValueError` i zachowuje poprzedni model. F6.1a: poprawne wyniki KNN, LinearRegression, Ridge (`alpha=0`) i MultinomialNB dla skrajnych cech w float32, `ValueError` zamiast cichych złych wag w LinearSVC i w LogisticRegression pod AMP. F8.4 naprawia K-766 w skalowaniu, imputacji i KNN oraz K-767 i K-778. F8.4a zamyka K-766 dla y w regresji, K-1000 w DBSCAN, K-1001 w MinMaxScaler i K-1002 w LogisticRegression. Poziom L2 bez zmian. |
| Tokenizery | `tokenizer/` | Zostaje | L2 | L2 | F6.6b: K-780–K-784 naprawione, kodowanie BPE bez wzorca ok. 18 razy szybsze przy 100 tys. znaków, z tymi samymi numerami. Krok E i log-wiarygodność Unigram zgodne z wyliczeniem wszystkich segmentacji w ułamkach, `merges` i `encode` BPE zgodne z prostą pętlą na kawałkach (F6.2). Sprawdzono też zapis i odczyt, stare pliki, oba silniki regex oraz białe znaki w cyklu encode/decode (F3.12). F8.14a: `BPETokenizer` pamięta kawałki między wywołaniami, historie po jednej ok. 4 razy szybciej, te same ID. |
| Logi, serializacja, pasek postępu | `utils/` | Zostaje | L2 | L2 częściowo | F2.6aN potwierdza History (CSV i JSON na CPU i GPU) oraz bar dla znanej i nieznanej długości. F4.2 potwierdza odczyt History i wykresy z atrapą, GradsLogger oraz zespolone wartości JSON na CPU i GTX 1060 (`4edbf71 + uncommitted changes`). Serializacja obiektów L1. Plik stanu NPZ L4 (F4.3-E, sesja 3, CPU i GTX 1060, `51dfa93 + uncommitted changes`). |
| Kwantyzacja | `quantization/` | Zostaje | L2 | L2 | F8.13N (`ac0847c`), CPU i GTX 1060. NF4 i FP8, afiniczne 8 bitów, STE, stan modelu i krok SGD. F8.13-C: zgodne z torch na losowych danych, F8.13a (`9fa8cb2`): `checkpoint` odtwarza kwantyzację z forwardu. |
| Regularyzatory drugiego rzędu | `nn/regularizers/jacobian.py`, `hessian_trace.py`, `contractive.py` | Zostaje | L2 | L4 | F8.11 (`b4ca1de`), odmrożone (D-285). Wartości i gradienty zgodne z `torch.autograd.functional` na CPU i GTX 1060, `Trainer` zgodny z pętlą torch, także z AMP. K-014, K-644 i K-1028–K-1031 zamknięte. F8.11b (D-287) potwierdza Jacobian i HessianTrace w Trainer bez hooków, także w sumie kar. F8.11c potwierdza z torch kary L2 warstw i parametrów obok samej kary partii, w obu `combine_mode`, z akumulacją i AMP. |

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
| D-134 | 2026-12-22 | **Uzupełnienie D-126** (Z-155, K-634–K-636, przegląd F4.8N-C). Właściciel przyjął Z-155 z wariantami (a). (1) **Leniwe warstwy.** Gdy model ma niezainicjalizowane warstwy, `Trainer.train` przed `on_train_start` zapisuje stan RNG, pobiera pierwszą partię z osobnego `iter(train_loader)` i wykonuje forward w `no_grad()` w trybie eval, jak `LRFinder._initialize`. Potem przywraca tryby modułów i stan RNG, więc kolejność partii jest taka jak dla modelu zainicjalizowanego jawnie przy tym samym stanie RNG, a BatchNorm nie zmienia statystyk. Model zainicjalizowany, także po wznowieniu, nie jest podglądany. Iterator jednorazowy (`iter(loader) is loader`) też nie, i zostaje przy inicjalizacji w pierwszym forwardzie (docstring `train`). FreezeManager działa więc od epoki 0, a cele-parametry istnieją przed pierwszym `on_epoch_start`. (2) **Przetwarzanie gradientów widzi tylko parametry, które optymalizator zaktualizuje**, jak torch przy `requires_grad=False`. `GradientProcessor.process` (NaN/Inf, centralizacja, `clip_norm`, `clip_norm_per_layer`, `clip_value`, szum, statystyki), decyzja o kroku w skalerze AMP i `LRFinder._check_grad` pomijają parametry z `frozen` na parametrze albo warstwie, z tym samym filtrem co `BaseOptimizer._iter_params`. Gradient zamrożonego parametru zostaje nietknięty do `zero_grad`. Odskalowanie AMP dzieli dalej wszystkie gradienty. (3) **Granice w jednej polityce.** Każdy argument `add` to granica: `freeze_until=k` zamraża od początku i odmraża od k, `unfreeze_at=k` odmraża od k, `freeze_from=k` zamraża od k. W epoce e działa granica z największym k ≤ e. Przed pierwszą granicą polityka z `freeze_until` zamraża, a inne nie zmieniają stanu. Kolejność kilku polityk bez zmian (D-126). Sprzeczne granice dają `ValueError` w `add`: `unfreeze_at` albo `freeze_from` mniejsze od `freeze_until` oraz zamrożenie i odmrożenie od tej samej epoki (`freeze_from` równe `unfreeze_at` albo `freeze_until`). `freeze_until=k` z `unfreeze_at=k` jest dozwolone. (4) **Walidacja.** `add` wymaga co najmniej jednej epoki. Epoka to liczba całkowita ≥ 0 (także `numpy.integer`, bez `bool`). Inny typ daje `TypeError`, a wartość ujemna `ValueError`. Zmiana publicznego zachowania `Trainer.train` i `FreezeManager.add`. Właściciel zatwierdził wyjątek Q-47 (Z-156). Test Dropout po walidacji jawnie inicjalizuje obie warstwy przed obserwacją, zachowując wszystkie asercje. Wdrożone w F4.8a (testy `5665738`, naprawa w kolejnym commicie). Trainer rozpoznaje oczekujące warstwy przez `_awaiting_initialization()` i przywraca tryby oraz RNG w `finally` (CuPy według D-123 pkt D13). Przy iteratorze jednorazowym cele callbacków wymagające wag trzeba zainicjalizować jawnie. Wspólny filtr `amp.loss_scaler._parameters_with_grad` obsługuje GradientProcessor, LRFinder i skaler. Na bezpiecznym kroku AMP odskalowuje wszystkie gradienty, także zamrożone. FreezeManager sprawdza granice w add i zapisuje je malejąco. Sygnatury bez zmian. **Uzupełnienie wdrożone w F5.2 (`67b956e`):** wagi z podglądu powstają z ziarna pochodnego (D-140), a stan RNG jest przywracany jak dotąd. |
| D-135 | 2026-12-22 | **Uzupełnienie D-127: kary oczekujące** (pytania w sesji F4.9, odpowiedź właściciela). (1) Forward w trybie treningu z gradientem bez `backward` (np. jawna inicjalizacja przed `train`) zostawia karę oczekującą, a z nią graf wyjścia warstwy. `Trainer` przed forwardem każdej partii odrzuca kary oczekujące z wcześniejszych forwardów, więc nie trafiają do straty pierwszej partii i znikają najpóźniej w niej. W `no_grad()`, w trybie eval i w `evaluate` kary ani grafu nie ma wcale. (2) Lista kar i metoda zbierająca w `Module` nie mają ustalonej nazwy. Testy F4.9 sprawdzają tylko zachowanie (wagi jak torch, `weakref` przy wyłączonym `gc`). Nazwę wybiera agent F4.9N i dopisuje ją do D-127 przy wdrożeniu. Wdrożenie: F4.9N. **Wdrożone w F4.9N:** `Module.pop_activity_penalties()` i lista warstwy `_activity_penalties` (D-127). |
| D-136 | 2026-12-22 | **Uzupełnienie D-127: kary aktywacji w ścieżkach pomocniczych** (Z-157–Z-159, K-637–K-643, przegląd F4.9N-C). Właściciel przyjął Z-157 z wariantem (a) oraz Z-158 i Z-159. (1) **`checkpoint` do F8.9.** Warstwa z `activity_regularizer` w trybie treningu w przebiegu `checkpoint` bez gradientu (`backend._CHECKPOINT_NO_GRAD`) zgłasza w `BaseLayer.__call__` `NotImplementedError` przed swoim forwardem: kara wewnątrz segmentu jest nieobsługiwana do F8 (D-008), obejście to kara na samym `CheckpointBlock` albo blok bez `checkpoint`. W rekalkulacji kara nie powstaje. Jawne `no_grad()` użytkownika, tryb eval i rozgrzewka `CheckpointBlock` działają jak dotąd. Pełna obsługa (wariant (b): rekalkulacja dodaje gradient kary do gradientu segmentu) w F8 razem z D-008. **Od F8.9 obowiązuje wariant (b)** opisany w §1. Forward przekazuje do straty jeden skalar na wywołanie, a rekalkulacja dodaje jego gradient do gradientu wyjścia. Punkt 6 nadal obowiązuje. (2) **`LRFinder`.** `_sweep` przed forwardem odrzuca kary oczekujące kopii modelu, po stracie dodaje sumę kar partii przed `_check_loss` i `scale_loss`, jak `Trainer`, a przy przerwaniu i wyjątku odrzuca kary. Historia `loss` przeglądu zawiera więc karę. (3) **`ModuleList`** korzysta z `BaseLayer.__call__` (bez własnego `__call__`) i zapisuje regularyzatory warstwy ze stanem (`regularizer`, `activity_regularizer`) jak `BaseLayer`. Stan bez tych kluczy wczytuje się jak dotąd (D-123). (4) **`FisherLogit`** tworzy jedynkę na urządzeniu i w dtype wyjścia. (5) **Rola kary.** Kara aktywacji jako `regularizer` warstwy albo parametru daje `TypeError` (komunikat z D-127) na starcie `Trainer.train`, po inicjalizacji leniwych warstw (D-134), a przed `on_train_start`, także bez globalnej kary wag. Wspólny pomocnik w `base_regularizer.py`. (6) **Drugi forward `Noise`** (`consistency`) działa z gradientem, ale na jego czas `BaseLayer.__call__` nie zbiera kar (zmienna kontekstu przywracana w `finally`), więc kary potomków liczą się raz, z pierwszego przebiegu. Inne efekty uboczne drugiego przebiegu (BatchNorm, iteracja potęgowa) bez zmian. (7) **Pozostałe argumenty.** `BaseLayer.__call__` przekazuje do `activity_loss(output, inputs, layer, *args, **kwargs)` pozostałe argumenty wywołania tylko wtedy, gdy są, a `Noise` powtarza z nimi drugi forward. Gdy wywołania nie da się powtórzyć, zgłasza błąd z nazwą warstwy i podpowiedzią trybu `additive`: `TypeError` dla wyjścia innego niż `Tensor`, `ValueError` dla innego kształtu wyjścia drugiego przebiegu. Rozszerzenie podpisu `activity_loss` to zmiana publicznego API, a podklasy z podpisem trzech argumentów działają dalej na warstwach wywołanych bez dodatkowych argumentów. Wdrożenie: F4.9a (pkt 1–2), F4.9b (pkt 3–5), F4.9c (pkt 6–7). **Wdrożone w F4.9a (pkt 1–2):** `BaseLayer.__call__` zgłasza `NotImplementedError` (klasa warstwy, F8, obejście) przed forwardem warstwy z `activity_regularizer` w trybie treningu, gdy `backend._CHECKPOINT_NO_GRAD` i nie trwa rekalkulacja. Prywatny pomocnik `_recomputing_checkpoint()` w `base_layer.py` wyłącza karę w rekalkulacji, także w forwardzie `checkpoint` zagnieżdżonego w rekalkulacji (dzieli z nią `_CheckpointScope._tensors`). `LRFinder._sweep` odrzuca kary kopii przed forwardem, dodaje sumę kar przed `_check_loss` i `amp.scale_loss`, a w `finally` odrzuca kary przerwanego kroku. Kary oryginału zostają bez zmian. Opisane w docstringach `BaseLayer`, `CheckpointBlock`, `checkpoint` i `LRFinder.find`. Podpisy publiczne bez zmian. **Wdrożone w F4.9b (pkt 3–5):** `ModuleList` bez własnego `__call__`, więc jego `activity_regularizer` liczy karę z wyjścia listy w `BaseLayer.__call__`, a dodatkowe argumenty trafiają do każdego dziecka jak dotąd. Stan listy zawiera `regularizer` i `activity_regularizer` różne od None. Brak tych kluczy w stanie (stan sprzed D-136) zostawia bieżące kary bez błędu także przy `strict=True`. `FisherLogit` liczy `1.0 - output` na urządzeniu i w dtype wyjścia. Prywatny pomocnik `_check_penalty_roles(model)` w `base_regularizer.py` przechodzi `named_parameters(with_layer=True)` i zgłasza `TypeError` (komunikat `_misuse_message()` i ścieżka parametru). `Trainer.train` woła go po inicjalizacji leniwych warstw, a przed `on_train_start`, także bez globalnej kary. Kontrola nie obejmuje warstw bez parametrów, leniwych warstw przy iteratorze jednorazowym ani kar wewnątrz `CompositeRegularizer`. Opisane w docstringach `ModuleList`, `FisherLogit.activity_loss` i `Trainer.train`. Podpisy publiczne bez zmian. **Wdrożone w F4.9c (pkt 6–7):** prywatna zmienna kontekstu `_collecting_penalties` i menedżer `_activity_penalties_paused()` w `base_layer.py` (przywracanie w `finally`, lokalnie dla wątku). `BaseLayer.__call__` nie zbiera kar w tym zasięgu i woła `activity_loss(out, x, self, *args, **kwargs)`, co bez dodatkowych argumentów jest dotychczasowym wywołaniem. Zmiana publicznego API: podpis `activity_loss(output, inputs, layer, *args, **kwargs)` w `BaseRegularizer`, `ActivityRegularizer`, `Activity`, `ActivationHook`, `FisherLogit` i `Noise` (opisany w docstringu `ActivityRegularizer`). `Noise` (`consistency`) woła `layer.forward(x + ε, *args, **kwargs)` z gradientem w tym zasięgu. `TypeError`, gdy wyjście pierwszego albo drugiego przebiegu nie jest `Tensor` (pierwsze sprawdzane przed drugim forwardem), `ValueError` przy innym kształcie. Komunikat podaje klasę warstwy i `Noise(mode='additive')`. Zamrożony `Contractive` zachowuje podpis trzech argumentów (K-644). |
| D-137 | 2026-12-23 | **Kolejność optymalizacji F8 i sumy z rozproszeniem w float16** (Z-162, K-645, K-646, pomiar F4.10). Właściciel przyjął Z-162. (1) **K-645 przed F8, w zadaniu F4.10a (T+N, przed F4.11).** Każda suma z rozproszeniem (`xp.add.at`, `_scatter_add_flat`) do bufora float16 (`backend.C_DTYPE`) liczy w typie mastera (`backend.DTYPE`) i rzutuje wynik raz, na końcu, na dtype bufora. Dotyczy backwardu `slice` z tablicą indeksów (`Embedding` pod AMP), `gather`, `pad`, `repeat`, col2im (1D–3D i transpozycje) i `_linear_resize`. Bufory float32 i float64, polityka AMP (`FP16_SAFE`), dtype gradientów i publiczne API bez zmian. Powody: dokładność (w float16 2048 + 1 = 2048) i szybkość (operacje atomowe float16 na tych samych adresach, 11,15 wobec 0,052 ms dla backwardu `Embedding` M3). (2) **Kolejność w F8** (szkic F8 w PLAN.md): K-646 (jedna kontrola skończoności gradientów na urządzeniu) → im2col/col2im (buforowane indeksy, `col2im` bez `add.at` po elementach) → Adam łączony → LayerNorm/BatchNorm łączone → attention (rotary, maska, reshape) → rzutowania AMP raz na krok → GELU na CPU bez `x ** 3` → D-126 na końcu. Każdy krok mierzy `scripts/benchmark.py` przed i po. [PLAN] kerneli CUDA (D-026) wybiera operacje według tego pomiaru. **Wdrożenie pkt 1 (F4.10a, K-645):** pomocnik `_scatter_sum_dtype` w `core/tensor/utils.py`. `pad` rzutuje raz po wszystkich osiach, bilinearny `upsample` raz na oś. RTX 4090: backward `Embedding` z AMP 10,87 → 0,073 ms, krok M3 z AMP 47,64 → 34,42 ms, bez AMP bez zmian. |
| D-138 | 2026-12-23 | **Optymalizacje z pomiaru F4.10 jeszcze w F4** (polecenie właściciela: prompty do zmian przyspieszających AMP i pracę bez AMP, zebrane w kilka zadań). Zmienia miejsce z D-137 pkt 2: pozycje 1–7 wykonują F4.10b–F4.10e po F4.10a, a przed F4.11. W F8 zostają D-126 i [PLAN] kerneli CUDA (D-026), z wyborem operacji według pomiaru po F4.10e. (1) **F4.10b** (S+N): wątki BLAS na podzie według limitu cgroup w preludium `remote_gpu.py` (Z-163), sześcian w `power` mnożeniem tablic przy tym samym dtype obliczeń pod AMP, bufor kątów rotary i maski przyczynowej z kluczem obejmującym dtype i urządzenie. (2) **F4.10c** (T+N): K-646, czyli jeden odczyt na host na kontrolę zamiast odczytu na parametr; pomiar łańcucha rzutowań AMP i usunięcie tych, które nie zmieniają dtype obliczeń żadnego op-u; docstringi o tym, kiedy AMP daje zysk; model `m3l` w benchmarku. (3) **F4.10d** (T+N): im2col i col2im 1D–3D, grupowane i transponowane, jako pętla po przesunięciach jądra (wycinki z krokiem), bez tablic indeksów i `add.at`. (4) **F4.10e** (T+N): Adam w miejscu z korekcją obciążenia jako liczbą Pythona, LayerNorm i BatchNorm z jednym węzłem autogradu i analitycznym backwardem. **Zasady wspólne** (PLAN.md §6, „Optymalizacje F4.10b–F4.10e”, dziś docs/archive/F4.md): wyniki i publiczne API bez zmian; bez własnych kerneli (`ElementwiseKernel`, `RawKernel`, `cupy.fuse`); testy ochronne z wyrocznią przed zmianą, jeden punkt = jeden commit; pomiar `scripts/benchmark.py` przed i po. Stop, gdy któryś model jest wolniejszy o ponad 3% albo zmiana wymaga innego dtype obliczeń pod AMP. Zmiana polityki AMP (`FP16_SAFE`, `FP32_FORCE`) pozostaje decyzją właściciela (Z z pomiarem). **Wdrożenie pkt 1 (F4.10b):** wątki BLAS w preludium `remote_gpu.py`; skrót dla wykładnika 2 i 3 w `power` tylko na CPU, bo na GPU odczyt wykładnika synchronizuje hosta; `lru_cache` dla kątów rotary (16) i maski (4), a wynik `make_causal_mask` jest wspólny i w NumPy tylko do odczytu. Krok M3 na CPU poda 4951 → 631 ms, na RTX 4090 29,78 → 29,11 ms bez AMP i 34,35 → 33,92 ms z AMP. **Wdrożenie pkt 2 (F4.10c):** `_all_finite` i `_read_scalars` czytają wyniki wszystkich parametrów jednym odczytem na urządzenie; kontrola skalera (przed `unscale`) i `GradientProcessor` (po nim) zostają osobne. Kopie GPU→host w kroku M3 z 104/154 na 6/7 (bez AMP / z AMP), krok 29,34 → 28,22 i 33,86 → 32,43 ms. Rzutowania AMP bez zmian: każda waga jest rzutowana raz na forward (wspólna tablica GPT dwa razy), a współdzielenie powtórzonych rzutowań daje poniżej 1%. Polityka AMP bez zmian. `m3l` z AMP jest 1,36× szybszy (125,1 → 92,0 ms). **Uzupełnienie (Z-166, przyjęta 2026-12-23):** zadanie **F4.10c2** przed F4.10d usuwa kopie tablic bez zmiany typu w `ops.py` i przy tworzeniu wyników operacji oraz liczenie w float64 w backwardzie `log_softmax` i `max`/`min`. Publiczny `Tensor(data)` i `detach()` nadal kopiują. Operacje zwracające widok (`reshape`, `transpose`, `slice` i podobne) też zostają przy kopii, a zysk z jej pominięcia ma być zmierzony i zapisany jako Z. **Wdrożenie (F4.10c2):** `astype(..., copy=False)` dla wejść, `Tensor._from_result` dla nowych tablic i `_count_ties` w typie gradientu. Wyniki na CPU identyczne co do bitu. RTX 4090, bez AMP / z AMP: M3 27,87 → 23,76 i 32,02 → 27,55 ms, m3l 125,03 → 93,75 i 92,19 → 67,93 ms. Kopię zachowują też `einsum`, `im2col_transpose_flat` i `svd`. Zmierzony wariant bez kopii widoków: Z-168. **Decyzja (Z-168, 2026-12-23):** operacje zwracające widok (`reshape`, `transpose`, `slice` i podobne) nadal kopiują, więc tensory nie współdzielą pamięci. Zysk 1–5% czasu i 14% puli w m3l nie uzasadnia współdzielenia bez kontroli wersji tablic. Do tematu wrócić, gdy zabraknie VRAM, i wtedy z kontrolą wersji (wariant b). **Wdrożenie pkt 3 (F4.10d):** jeden wycinek z krokiem na przesunięcie jądra w im2col, col2im i transpozycjach 1D–3D, bez tablic indeksów i `add.at`. Wyniki na CPU identyczne co do bitu. RTX 4090, bez AMP / z AMP: M2 27,82 → 13,87 i 29,52 → 15,66 ms, CPU poda 1103 → 656 ms. Duże jądra na małych obrazach są na GPU wolniejsze (Z-170). **Uzupełnienie (Z-170–Z-172, przyjęte 2026-12-23):** zadanie **F4.10d2** przed F4.10e kopiuje na CPU tablice po `transpose` blokami po 8 próbek i usuwa nieużywane `_scatter_add_flat`. Ponawianie im2col partiami zostaje jako zabezpieczenie. Duże jądra czekają na kernele CUDA w F8. **Wdrożenie (F4.10d2):** bloki po 8 próbek w backwardzie `reshape` (`_pack_sample_last`), krok M2 na CPU poda 623 → 497 ms, GPU bez zmian. Forward `transpose` bez zmian, bo zachowuje układ źródła, a wariant z układem C daje poniżej progu 5% (Z-174, odrzucona). **Uzupełnienie (Z-173, przyjęta 2026-12-23):** zadanie **F4.10f** po F4.10e, a przed F4.11: im2col i col2im przestawiają oś próbek raz na wywołanie, a nie w każdym przesunięciu jądra. **Wdrożenie pkt 4 (F4.10e):** Adam zmienia `m` i `v` w miejscu, a korekcje, bety i epsilon są liczbami Pythona. LayerNorm i BatchNorm to jeden węzeł autogradu (prywatne `_affine_normalize`), więc hook na wejściu warstwy działa raz, na jej wyniku. `slice`, `where`, `clip` i `repeat` kopiują tablice użytkownika, gdy wynik śledzi gradient (K-649, koszt ok. 1,3% kroku M3). RTX 4090, bez AMP / z AMP: M2 13,59 → 10,25 i 15,36 → 12,02 ms, M3 23,54 → 19,70 i 27,40 → 23,62 ms. **Uzupełnienie (Z-175–Z-177, przyjęte 2026-12-23):** zadanie **F4.10g** po F4.10f, a przed F4.11, przenosi wzorzec Adama na 13 optymalizatorów i naprawia K-650. GroupNorm, InstanceNorm i RMSNorm jako jeden węzeł czekają w F7 na mierzony model, który ich używa. **Uzupełnienie (Z-178, przyjęta 2026-12-23):** F4.10g naprawia też K-651 (kopia tensora indeksu i etykiet w `gather`, `scatter` i `nll_loss`, gdy wynik śledzi gradient). **Wdrożenie (F4.10f):** im2col wycina okna z jednej kopii (C, …, N), a col2im i transpozycje sumują w takim buforze i przestawiają oś próbek raz, po pętli. Krok M2 na CPU poda 485 → 295 ms, na RTX 4090 bez zmian (10,16 → 10,21 ms, z AMP 11,94 → 11,93 ms). **Uzupełnienie (Z-179, przyjęta 2026-12-23):** F4.10g opisuje też w docstringu `_col2im_batched` pamięć col2im po F4.10f (ok. 2× obraz), bez zmiany działania kodu. **Wdrożenie (F4.10g):** 13 optymalizatorów zmienia bufory w miejscu, a hiperparametry i korekcje są liczbami Pythona (`rho_t` w float64, K-652). Krok dla 200 parametrów po 4k na RTX 4090 krótszy o 13–65% (AdamW 27,5 → 15,7 ms, RAdamW 43,5 → 15,3 ms). Operacje kopiują listy i tablice argumentów (K-650), a wartości tensora indeksu tylko dla backwardu (K-651). M2 i M3 bez zmian w granicach rozrzutu. Odczyty norm w LAMB i AdaNorm zostają (Z-180). **Uzupełnienie (Z-180, przyjęta 2026-12-24):** te odczyty usuwa F8, jeśli pomiar pokaże zysk. |
| D-139 | 2026-12-24 | **Kontrakt `lunarlearn.ml`** (punkt kontrolny F4, Q-48–Q-50, K-658–K-674). (1) **Wejście.** `Tensor`, tablica NumPy albo CuPy lub lista. X (n, d), a (n,) działa jak (n, 1). y (n,) albo (n, 1). ValueError dla y (n, k > 1), różnej liczby próbek, pustych danych, złej liczby cech w `predict` i `transform` oraz NaN i inf (NaN przyjmuje tylko `Imputer`). RuntimeError przed `fit` oraz dla `Tensor` albo tablicy CuPy na innym urządzeniu niż aktywny backend. Sprawdzenia i `_encode_labels` są raz, w `ml/base.py`. Dane są stałymi estymatora: `fit` odłącza je od grafu i nie zmienia, a wynik to `Tensor` bez grafu. (2) **Etykiety.** Klasy to dowolne liczby całkowite, `classes_` jest posortowane, a predykcje mają typ etykiet (całkowite float → int64, ułamkowe → ValueError). Numery klastrów i kody `LabelEncoder` są int64. (3) **`score`** zwraca `float`: accuracy albo R². `fit_predict(X, y=None)` ignoruje y. (4) **Definicje i nazwy atrybutów jak w scikit-learn.** Lasso i ElasticNet: cel z 1/(2n). LogisticRegression: średnia entropia + ‖W‖²/(2nC), a dla dwóch klas ‖W‖²/(nC), bo softmax z dwiema kolumnami liczy połowę kary modelu binarnego; nowy argument `tol` i atrybut `n_iter_`. GaussianNB: `eps` mnoży największą wariancję cech, jak `var_smoothing`. LDA: kowariancja / n, `n_components_` ≤ min(K − 1, d). PCA: znak według `svd_flip`. StandardScaler: skala 1 dla stałej kolumny. Zbyt duże `n_neighbors` i `n_components`: ValueError. (5) **Drzewa i zespoły.** Podział o zerowym zysku jest dozwolony. Drzewa dostają `fit(..., sample_weight=None)` i `max_features=None` losowane na podział. RandomForestRegressor ma domyślnie `max_features=1.0`. AdaBoostClassifier to SAMME na wagach, bez losowania, ze stopem przy 1 − 1/K. AdaBoostRegressor to AdaBoost.R2 z ważoną medianą. GradientBoostingClassifier ma liście z krokiem Newtona. (6) **Rekomendacje:** SGD na mini-partiach, nowy argument `batch_size=64`. (7) **Dokładność w float32** daje centrowanie danych, nie wymuszony float64. (8) **Modele losowe** używają `set_seed`, a testy porównują jakość z tolerancją. Zmienia to wyniki przy tych samych `alpha`, `C` i `eps`. Typ kontenera atrybutów (Tensor w `linear`, tablica w pozostałych) zostaje. Wdrożenie: F5.3–F5.9. Publiczne API po F5.3N: `Imputer` i `LabelEncoder` mają `fit_transform`, `Normalizer` i `Binarizer` atrybut `n_features_`, `MaxAbsScaler` atrybut `scale_` (dzielnik, jak w scikit-learn). `Normalizer` czyta (n,) jako n wierszy, a nie jeden, a `Binarizer` zwraca wtedy (n, 1). Po F5.4N (`ca65aef`): `alpha` w Lasso i ElasticNet oraz `C` w LogisticRegression mają skalę scikit-learn, więc te same wartości dają inne wyniki niż wcześniej (dawne C odpowiada dziś c·C/(2n)). LogisticRegression ma nowy argument `tol=1e-6` (na końcu listy) oraz atrybuty `classes_`, `coef_` (K, d), `intercept_` (K,), `n_iter_`, `lr` i `optim`, a dla dwóch klas `coef_` ma dwa wiersze. Po F5.4a (`bf0a1d9`): `eps` w `fit` czterech regresji i `tol` w Lasso i ElasticNet są względne wobec skali danych, a domyślne `tol` tych dwóch klas to 1e-5 zamiast 1e-4 (D-158, D-159). Po F5.5N (`e3e716b`): oba drzewa mają `max_features=None` (na końcu listy argumentów), `fit(X, y, sample_weight=None)` i atrybut `n_features_`, a predykcje klasyfikatora mają typ etykiet. Po F5.6N (`031c499`): lasy nie mają atrybutu `features_`, bo każdy podział losuje własne cechy, a RandomForestRegressor ma domyślnie `max_features=1.0`. `estimators_` zespołów przed `fit` to None, a klasami drzew w zespołach klasyfikujących są kody 0, …, K − 1. Predykcje klasyfikatorów mają typ etykiet. AdaBoostClassifier daje ValueError, gdy już pierwsze drzewo nie jest lepsze od zgadywania. `max_features` będące liczbą całkowitą poniżej 1 daje ValueError. Po F5.7N (`fdbf758`): `eps` w GaussianNB jest względne i nie zmienia P(k), a `alpha` w BernoulliNB i MultinomialNB ma dolną granicę 1e-10 (ujemne daje ValueError). W KNN `X_train` to dane minus nowy atrybut `mean_`, `y_train` klasyfikatora ma typ int64, a zbyt duże `n_neighbors` daje ValueError już w `fit`. Predykcje klasyfikatorów mają typ etykiet. Po F5.8N (`01a9454`): KMeans i MiniBatchKMeans mają atrybut `mean_`, a `tol` jest względne. Numery klastrów mają typ int64. Zbyt duże `n_components` w PCA, IncrementalPCA i LDA daje ValueError zamiast przycięcia (w IncrementalPCA granicą jest liczba cech), a pusta partia w `partial_fit` też. `coef_` i `intercept_` LDA różnią się od dawnych o stałą wspólną dla klas. Po F5.9 (`adc9476`): MatrixFactorization i BiasedMF mają `batch_size=64` (na końcu listy argumentów) oraz atrybuty `n_users_` i `n_items_`, a `n_users` i `n_items` z konstruktora się nie zmieniają. Drugi `fit` zaczyna od nowych czynników. X (n,) i błędne identyfikatory dają ValueError. Wyniki przy tych samych argumentach są inne niż wcześniej, bo epoka ma wiele kroków. |
| D-140 | 2026-12-24 | **Losowanie wag leniwych warstw** (Q-51, K-656, uzupełnienie D-134 pkt 1). Właściciel przyjął wariant (a). `Trainer` po pobraniu partii podglądu losuje z bieżącego strumienia ziarno pochodne, tworzy z niego wagi i przywraca stan RNG jak dotąd. Kolejność partii zostaje jak w modelu zainicjalizowanym, a wagi nie powtarzają liczb używanych potem przez głowice pomocnicze, `Dropout` i tasowanie. Wagi przy danym ziarnie będą inne niż dziś. `test_overfit_batch` zależy od ziarna, więc F5.2 może zmienić jego przygotowanie, ale nie próg 0,15. Odrzucony wariant (b): cofnięcie RNG przed utworzeniem wag, bo zmienia kolejność partii i łamie `test_preview_preserves_shuffle`. Wdrożenie: F5.2. **Wdrożone w F5.2 (testy `af1d751`, naprawa `67b956e`):** ziarno losuje aktywny backend po pobraniu partii podglądu, a wagi tworzy `backend.set_seed(ziarno)`. To samo `set_seed()` daje te same wagi, inne niż przed zmianą. `test_overfit_batch` ma szersze warstwy, LR 0,5 i 400 kroków, a próg 0,15 został. Za zgodą właściciela zmieniony też test kar z F4.9a (sekcja F5.2 w §1, dziś docs/archive/F5.md). Ograniczenie na CPU: K-689. |
| D-141 | 2026-12-24 | **Zasady procesu po F4** (punkt kontrolny F4, Q-52, Q-53, Z-185–Z-187). (1) Wolne testy CPU (`pytest -m "slow and not gpu and not network"`, ok. 2 min) uruchamia każde zadanie N i T+N, które zmienia rdzeń albo `Trainer`, i każdy przegląd C. (2) `pytest-xdist` wchodzi do zależności `dev` (F5.0), a limit 2 min domyślnego zestawu zostaje. (3) Kontrakt z D-129 rozstrzyga też urządzenie danych i wyniku, `NaN` i inf, leniwe warstwy i brak `fit`, zapis stanu, agregację partii i typ wyniku. (4) Przegląd C po T+N w rdzeniu i `Trainer` jest zalecany, nie opcjonalny. (5) Zaległe przeglądy F4 pominięte, bo kod z F4.10d przepisało potem F4.10f, sprawdzone w F4.10f-C, a pozostałe były opcjonalne. Wyjątek: F4.8a-C razem z F5.2-C. (6) Merge `rework` → `main` po F5.2 i F5.2-C, na osobne polecenie właściciela (D-078). `main` ma treść `84ab48d`, więc konfliktów nie będzie. |
| D-142 | 2026-12-24 | **Typy osi redukcji i przesunięć `roll`** (kontrakt z promptu F5.1, K-654, K-655, K-675). Lista, krotka i jednowymiarowa tablica liczb całkowitych (NumPy, CuPy) działają tak samo na CPU i GPU. Nazwy i sygnatury bez zmian. Zmiany zachowania: redukcje na CPU przyjmują listę i tablicę, a `roll` odrzuca w forwardzie ułamek, napis i maskę (`TypeError`), które wcześniej po cichu obcinał albo zgłaszał dopiero w `backward`. `argmax`, `argmin` i `cumsum` dalej przyjmują jedną oś. |
| D-143 | 2026-12-24 | **`Tensor.var` i typy osi w pozostałych operacjach** (Z-188, kontrakt F5.1a). (1) `Tensor.var` traci argument `eps`: `ops.var` go nie ma, a metoda nigdy nie działała, więc niczyj kod się nie zmieni. (2) `softmax`, `log_softmax`, `renorm`, `flip` i `squeeze` przyjmują te same typy osi co redukcje (D-142) na CPU i GPU. (3) `argmax` i `argmin` przyjmują jedną oś albo None, a krotka daje `TypeError` także na GPU, gdzie dotąd działała. **Wdrożenie (F5.1a):** zmiana publicznego API: `Tensor.var(axis=None, keepdims=False)`, więc `x.var(eps=...)` zgłasza `TypeError`, a wariancja jest populacyjna, jak `ops.var` i `torch.var(correction=0)`. `Tensor.std` bez zmian. `x.transpose()` bez argumentów odwraca kolejność osi (K-678). |
| D-144 | 2026-12-24 | **Argumenty `Tensor.reshape`, `Tensor.all` i `Tensor.any`** (Z-189, K-679, K-680). (1) `x.reshape(...)` przyjmuje jeden kształt albo osobne liczby całkowite, także NumPy, i daje to samo co `ops.reshape` z krotką. (2) `all` i `any` przyjmują te same typy osi co redukcje (D-142) na CPU i GPU. Sygnatury bez zmian. Wdrożenie: F5.2, osobny commit z testami. **Wdrożone w F5.2 (`106d56d`).** |
| D-145 | 2026-12-24 | **Pojedyncza oś, `True` i `False` jako oś, ułamkowe `repeats`** (Z-190, K-681–K-683, uzupełnia D-142 i D-143). (1) `True` i `False` jako oś albo przesunięcie, także w liście i krotce, dają `TypeError`. (2) `stack`, `sort`, `gather`, `tril` (`k`), `concatenate`, `repeat`, `flatten` i `split` przyjmują jako oś jedną liczbę całkowitą, także NumPy i tablicę 0-d, tak samo na CPU i GPU, i zamieniają ją na liczbę Pythona w forwardzie. Pozostałe typy dają `TypeError`, a `None` działa tam, gdzie działało. (3) Ułamkowe i logiczne `repeats` dają `TypeError`. Zmiana zachowania: takie wywołania działały dotąd po cichu na części urządzeń. Nazwy i sygnatury bez zmian. **Wdrożenie (F5.1b):** `_integer` zamienia i sprawdza pojedynczą oś, wspólnie z `argmax`, `argmin` i `scatter`, a `_check_integers` sprawdza `repeats`. `None` działa w `concatenate`, `repeat`, `gather`, `scatter` i `sort`. `TypeError` dają teraz także napis w `repeats` (`"2"` działało jak 2) i `k=1.0` w `tril`. |
| D-146 | 2026-12-24 | **`Tensor.transpose` z krotką albo listą** (właściciel przyjął Q-54 (a) z rekomendacją, przegląd F5.1-C). `x.transpose((1, 0))` i `x.transpose([1, 0])` działają jak `x.transpose(1, 0)`, tak jak `x.reshape` przyjmuje kształt w obu postaciach. `x.transpose()` dalej odwraca kolejność osi (K-678). To rozszerzenie publicznego API: takie wywołanie zgłaszało dotąd `TypeError`. Wdrożenie: F5.2, commit 3 razem z D-144. **Wdrożone w F5.2 (`106d56d`).** Działa też jedna liczba dla tensora 1-D i `range`, jak w `ops.transpose`. |
| D-147 | 2026-12-24 | **Optymalizacja przy okazji zadania** (polecenie właściciela, AGENTS.md §6.1a). Zadania N, T+N, F i E przyspieszają też kod ze swojego zakresu, jeśli nie wymaga to dużych zmian. Najpierw poprawność i zielone testy, potem osobny commit z pomiarem na CPU i GPU. Zmiana zostaje przy zysku od ok. 20% na jednym urządzeniu i bez spowolnienia ponad 3% na drugim. Publiczne API i testy bez zmian, kod co najmniej tak samo czytelny. Większe pomysły, własne kernele, zmiana wyników przy tym samym ziarnie oraz `core/`, `amp/` i `Trainer` bez wskazania w prompcie idą do `Z-xxx`. Miejsca w `ml/` z próby pomiarowej są w promptach F5.3N–F5.9. |
| D-148 | 2026-12-24 | **Typy argumentów `expand_dims`, `unsqueeze` i `split`** (Z-192, K-684, K-685, uzupełnia D-145). (1) `expand_dims` i `unsqueeze` przyjmują te same typy osi co redukcje (D-142), tak samo na CPU i GPU. `True`, `False`, ułamek i napis dają `TypeError`. (2) `sections` w `split` to liczby całkowite: ułamek, `True`, `False` i napis dają `TypeError`, a typy, które działały, zostają. Zmiana zachowania: takie wywołania działały dotąd po cichu. Nazwy i sygnatury bez zmian. Wdrożenie: F5.2, commit 3 razem z D-144 i D-146. **Wdrożone w F5.2 (`106d56d`).** |
| D-149 | 2026-12-24 | **Liczby i tablice 0-d czytane w backwardzie, `True` w `tile`, `pad`, `transpose` i `upsample`** (Z-193, K-686–K-688, uzupełnia D-145). (1) `ord` w `norm`, `p` w `renorm`, `epsilon` w `log_softmax`, `alpha` w `elu` i `gamma` w `focal`: tablica 0-d jest zamieniana na liczbę Pythona w forwardzie, tak samo na CPU i GPU. `alpha` i `gamma` jako tablice z wymiarami działają dalej. (2) Zmiana tablic 0-d w `repeats` i w granicach wycinka przed `backward` nie zmienia gradientu. (3) `True` i `False` jako `reps`, `pad_width` i `axes`, także jako element listy i tablica bool, dają `TypeError` w forwardzie, a `True` jako `scale_factor` `ValueError`, jak inne złe skale. Typy, które działały, zostają. Zmiana zachowania: takie wywołania działały dotąd po cichu na części urządzeń. Nazwy i sygnatury bez zmian. Wdrożenie: F5.2, commit 4. **Wdrożone w F5.2 (commit 4):** `_own_coefficient`, `_integer_tuple`, `_check_widths` i zamiana granic w `_slice_index`. `TypeError` w forwardzie dają teraz także ułamek i napis w `tile`, `pad` i `transpose`. Liczba NumPy float64 jako współczynnik nie podnosi już wyniku float32 do float64. Granica wycinka jako tablica musi być jedną liczbą całkowitą, a granice Pythona i NumPy zostały bez zmian (K-690). |
| D-150 | 2026-12-24 | **Wagi kolejnych leniwych modeli i ułamkowe granice wycinka** (Z-194, Z-195, K-689, K-690). Właściciel przyjął obie rekomendacje. (1) Na CPU dwa leniwe modele trenowane po kolei bez żadnego losowania mają te same wagi. To zachowanie zostaje, bo wynika z przywracania stanu RNG (D-134, D-140), a naprawa zmieniłaby kolejność partii. Obejście to `set_seed()` przed następnym modelem, opisane w docstringu `Trainer.train`. Odrzucony wariant: licznik modeli w ziarnie pochodnym. (2) Ułamkowa granica wycinka (`x[1.7:]`, także `np.float64`) ma dawać `TypeError` także na GPU, jak na CPU. Granice całkowite i `None` bez zmian. Wdrożenie pkt 2: pierwsze zadanie, które zmienia `core/tensor/ops.py`, najpóźniej F8. Od 2026-12-24: F5.2a (D-151). **Pkt 2 wdrożony w F5.2a:** `_slice_bound` w `core/tensor/ops.py`. Koszt wycinka nie wzrósł. |
| D-151 | 2026-12-24 | **Schedulery przypisane w trakcie `train()`, głowice, `epsilon` i granice wycinka** (Z-196, K-690–K-693, przegląd F5.2-C). Właściciel przyjął Z-196 zgodnie z rekomendacją. (1) `Trainer` synchronizuje schedulery także w każdej epoce po hookach `on_epoch_start`: scheduler przypisany w `on_train_start` albo `on_epoch_start` działa od tej epoki, a przypisany później od następnej. Zapis stanu nie zmienia przebiegu treningu. (2) Schedulery warstw i parametrów wewnątrz głowic DeepSupervision działają jak w głównym modelu. (3) `epsilon` w `log_softmax` jako tablica z wymiarami jest kopiowany, gdy powstaje gradient, a przyjmowane typy zostają. (4) Ułamkowe granice wycinka (D-150 pkt 2) i `np.True_` dają `TypeError` także na GPU, a `True` Pythona działa jak dotąd. Zmiana zachowania w pkt 1, 2 i 4, nazwy i sygnatury bez zmian. Wdrożenie: F5.2a przed F5.3. Merge `rework` → `main` (D-141) nie musi na nie czekać. **Wdrożone w F5.2a (testy `33d0e21`, naprawa w następnym commicie `F5.2a:`):** `_sync_schedulers()` w każdej epoce, schedulery warstw i parametrów głowic w `auto_register_deep_supervision`, kopia `epsilon` w `_log_softmax_impl` i `_slice_bound`. Zachowanie opisują docstringi `Trainer.train`, `state_dict`, `log_softmax`, `cross_entropy` i `slice`. |
| D-152 | 2026-12-24 | **Schedulery w `Trainer`: kolejność, ręczna rejestracja i głowica bez `modules()`** (Z-197, K-694–K-696, przegląd F5.2a-C). Właściciel przyjął Z-197 zgodnie z rekomendacją. (1) Kolejność schedulerów po synchronizacji zależy tylko od właścicieli, a ręcznie zarejestrowane idą po nich, więc zapis stanu nie zmienia LR także przy dwóch schedulerach jednego atrybutu. (2) `scheduler_manager.register(s)` zapamiętuje rejestrację także wtedy, gdy `s` ma już właściciela. (3) Głowica, która nie jest modułem, np. funkcja, jest pomijana przy zbieraniu schedulerów, zamiast dawać `AttributeError`. Nazwy i sygnatury bez zmian. Wdrożenie: pierwsze zadanie F7 (T+N), przed treningiem modeli przez `Trainer`, albo wcześniejsze zadanie, które zmienia `trainer.py` lub `scheduler_manager.py`. Nie blokuje F5.3 ani merge. **Wdrożone w F7.1** (testy `3a52251`, naprawa w następnym commicie `F7.1:`). |
| D-153 | 2026-12-24 | **Uzupełnienie kontraktu `ml`: `preprocessing` i średnie w float32** (Q-55, Z-198, K-697–K-700, F5.3). Właściciel przyjął wszystkie rekomendacje. (1) `Normalizer` i `Binarizer` zgłaszają `RuntimeError` przed `fit`, jak pozostałe klasy, choć scikit-learn pozwala na samo `transform`. `fit` zapamiętuje liczbę cech. Odrzucony wariant: wyjątek dla tych dwóch klas. (2) `LabelEncoder` odrzuca ułamkowe etykiety z `ValueError`, jak klasyfikatory (D-139 pkt 2), choć scikit-learn je koduje. (3) `LabelEncoder` dostaje `fit_transform` przez `TransformMixin`. (4) Średnie kolumn w `ml/` liczy jedna prywatna funkcja z `ml/base.py`: m0 + (X − m0).mean(axis=0) (K-700, uściślenie D-139 pkt 7). Pkt 1 i 2 zmieniają zachowanie, pkt 3 dodaje metodę. Wdrożone w F5.3N (`c5abca1`), a pkt 4 w `cluster` i `decomp` w F5.8 i F5.8N. |
| D-154 | 2026-12-24 | **Średnia kolumn i urządzenie modelu w `ml`** (Z-199, Z-200, K-701, K-702, po F5.3N). (1) `_column_mean` liczy oba kroki na kopii `X.T`, więc NumPy sumuje parami i błąd nie rośnie z liczbą próbek. Zmienia to wykonanie D-153 pkt 4, wzór m0 + mean(X − m0) zostaje. Z-199 (b) zakładała jeden krok. Pomiar po przyjęciu pokazał, że stała kolumna myli się wtedy do 84 jednostek ostatniego miejsca (GTX 1060, 2 mln próbek), a z drugim krokiem błąd nie przekracza 0,5. Koszt: na CPU 200 tys. × 20 wolniej (17 → 32 ms), w pozostałych dużych przypadkach szybciej. (2) Uzupełnienie D-139 pkt 1: `predict` i `transform` modelu dopasowanego na innym urządzeniu niż aktywny backend dają `RuntimeError` z podpowiedzią. Model nie jest przenoszony po cichu. Klasy bez tablic w stanie (`Normalizer`, `Binarizer`, `PolynomialFeatures`) działają na obu urządzeniach. Wdrożenie: F5.4 i F5.4N. **Wdrożone w F5.4N (`2264cc7`).** |
| D-155 | 2026-12-24 | **Poprawki `ml/base.py` i `preprocessing` po przeglądzie F5.3N-C** (Z-201, Z-203, K-703–K-708, K-711). (1) `RobustScaler` liczy kwantyle z jednego sortowania, bo `cupy.percentile` z dwoma kwantylami czyta poza tablicą przy jednej cesze. Pomiar po przyjęciu: kwantyle zaokrąglone do float32 psują IQR przy dużym przesunięciu, więc licz je z różnic wobec mediany. (2) `StandardScaler` liczy wariancję na kopii `X.T`, po podzieleniu przez największy moduł kolumny. Z-201 podawała `_column_mean(centered ** 2)`, ale to na CPU 2,5 raza wolniej. Przyjęta wersja: 60 → 79 ms dla 200 tys. × 20 na CPU, na GTX 1060 szybciej. (3) `score` i `fit_predict` nie zmieniają typu X. (4) Zmiana publicznego API: `fit_transform(X, y=None, **fit_params)`. (5) K-708 rozwiązuje docstring: kategorie ułamkowe w `OneHotEncoder` wymagają tego samego typu w `fit` i `transform`. Porównywanie w float32 mogłoby po cichu skleić kategorie, a dziś jest jawny błąd. (6) `check_gpu_input_containers` porównuje z wynikiem na GPU (F5.6). Wdrożenie: F5.4, F5.4N i F5.6. **Wdrożone w F5.4N (`d8c0036`)**, poza pkt 6 (F5.6). |
| D-156 | 2026-12-24 | **Uzupełnienie kontraktu D-139** (Z-202, K-705, K-709, K-710, K-712). (1) `fit` zawsze zaczyna od nowa, także w `recommender`, a kontynuuje tylko `partial_fit`. Argumenty konstruktora się nie zmieniają: wywnioskowane liczby użytkowników i przedmiotów trafiają do `n_users_` i `n_items_`. (2) Model nie dzieli pamięci z danymi użytkownika. (3) `partial_fit`: liczbę cech ustala pierwsza partia, pusta partia daje ValueError, a `IncrementalPCA` po jednej próbce mówi o zbyt małej liczbie próbek. (4) Identyfikatory w `recommender` są sprawdzane i zamieniane na int64 bez przejścia przez typ backendu, a X (n,) daje ValueError. (5) Jedna klasa w y: ValueError w `linear`, `svm`, boostingu i LDA, a drzewa, lasy, naiwny Bayes i KNN ją przyjmują. (6) `sample_weight`: (n,), skończone, nieujemne, suma > 0. (7) Niedopasowany model ma w sprawdzanym atrybucie None, także `estimators_` lasów. (8) `LogisticRegression.fit` działa w `no_grad()` użytkownika, a `MultinomialNB` odrzuca ujemne cechy. Zmienia to zachowanie drugiego `fit` w `recommender` i `LogisticRegression` dla jednej klasy. Wdrożenie: F5.4–F5.9. F5.4N (`ca65aef`): pkt 5 i 8 w LogisticRegression. F5.7N (`fdbf758`): pkt 2 w KNN, pkt 5 w `svm`, `naive_bayes` i `neighbors`, pkt 8 w MultinomialNB. F5.9 (`adc9476`): pkt 1 i 4 w `recommender`. |
| D-157 | 2026-12-24 | **Centrowanie w LinearRegression i Ridge, optymalizator w LogisticRegression** (Z-204, K-713, K-714, po F5.4). (1) Z biasem obie klasy centrują X i y, jak Lasso i ElasticNet, a bias liczą na końcu. Wdraża to D-139 pkt 7. (2) Bez biasu zostają równania normalne, a ograniczenie float32 dla mocno przesuniętych cech opisuje docstring. Odrzucony wariant: `lstsq`, dokładniejsze, ale mniej czytelne. (3) Każdy `LogisticRegression.fit` tworzy nowy optymalizator. Skutek: zmiany wprowadzone w `model.optimizer` po utworzeniu obiektu (np. scheduler) nie wpływają na `fit`. Wdrożenie: F5.4N. **Wdrożone w F5.4N (`ca65aef`).** |
| D-158 | 2026-12-24 | **`eps` w `linear` względne wobec skali cechy, brakujące testy F5.4N** (Z-205, K-715, K-716, po F5.4N). (1) LinearRegression i Ridge dodają do przekątnej XᵀX max(alpha, δ·(XᵀX)_jj), δ = max(eps, 10·eps_typu), a dla zerowej kolumny δ. Lasso i ElasticNet mnożą ‖x_j‖² przez (1 + eps). (2) Zmiana względem Z-205 po sprawdzeniu na kopii: maksimum zamiast sumy, bo suma psuła Ridge z `alpha=1e-3`, i dolna granica z precyzji typu, bo samo `eps` ginie w zaokrągleniu dla kolumn liniowo zależnych (K-716). (3) Argument `eps` i jego wartość domyślna zostają, zmienia się znaczenie z bezwzględnego na względne. (4) F5.4N-C dopisuje testy K-714 i `tol` po kroku odrzuconym przez AMP oraz, wyjątkowo, poprawia tekst dwóch docstringów w istniejących testach. Wdrożenie: F5.4a (T+N, bez osobnego C) i F5.4N-C. **Wdrożone w F5.4N-C (`8a56a4f`, pkt 4) i F5.4a (`bf0a1d9`, pkt 1–3).** Dla zerowej kolumny kara to max(alpha, δ). |
| D-159 | 2026-12-24 | **`tol` w Lasso i ElasticNet niezależne od jednostek, strata LogisticRegression pod AMP** (Z-206, K-717–K-719, po F5.4N-C). (1) Pętla współrzędnych kończy się, gdy max_j abs(Δw_j)·‖x_j‖ ≤ tol·‖y‖ (dane po centrowaniu). Zmienia to znaczenie publicznego argumentu z bezwzględnego na względne. (2) Domyślne `tol` zmienia się z 1e-4 na 1e-5. Pomiar po przyjęciu (40 zbiorów, jednostki 1e-4–1e4): największy błąd predykcji 2,5e-4 odchylenia y, a przy 1e-4 2e-3. (3) LogisticRegression dodaje entropię i karę poza `autocast`, w float32. Lista `FP16_SAFE` w `amp/` się nie zmienia. (4) K-719 (wagi NaN bez wyjątku): wspólną regułę dla `ml/` proponuje F5.10. Wdrożenie: F5.4a (pkt 1–3). **Wdrożone w F5.4a (`bf0a1d9`).** |
| D-160 | 2026-12-24 | **Budowa drzew: próg, głębokość, czysty węzeł i `max_features`** (Z-207, K-720, K-721, po F5.5). Właściciel przyjął Z-207 zgodnie z rekomendacją. (1) Gdy środek między sąsiednimi wartościami zaokrągla się do większej z nich, progiem jest mniejsza. (2) Drzewo powstaje bez rekurencji, więc głębokość nie ma limitu Pythona. (3) Czysty węzeł to węzeł z równymi wartościami y, a nie z wariancją bliską 0. (4) Uzupełnienie D-139 pkt 5: gdy żadna z m wylosowanych cech nie daje dozwolonego podziału, drzewo szuka dalej wśród pozostałych, aż go znajdzie. scikit-learn robi tak dla cech stałych w węźle. Wdrożenie: F5.5N, test pkt 4 w F5.5N-C. |
| D-161 | 2026-12-24 | **Jednostka y w `DecisionTreeRegressor`** (Z-208, K-722, po F5.5N). Właściciel przyjął Z-208 zgodnie z rekomendacją. Wycentrowane cele węzła są dzielone przez potęgę dwójki bliską największej wartości bezwzględnej, więc w float32 podziały nie zależą od jednostki y. Wartości węzłów zostają w jednostce y. Wdrożenie: test w F5.6, naprawa w F5.6N. Sprawdzone na kopii: pełne drzewa (10 zbiorów, z wagami i bez) są identyczne dla y razy od 2^-100 do 2^100 na CPU i GTX 1060, a testy drzew przechodzą (166 na CPU, 34 na GTX 1060). Koszt w `fit` nie wyszedł ponad rozrzut pomiaru, więc zmierzy go F5.6N. |
| D-162 | 2026-12-25 | **Argumenty drzew, remisy i kopia głębokiego drzewa** (Z-209, K-723–K-725, po F5.5N-C). Właściciel przyjął Z-209 zgodnie z rekomendacją. (1) Nieudany `fit` drzewa nie zmienia modelu: wagi i `max_features` są sprawdzane przed przypisaniem atrybutów. (2) `max_features` przyjmuje też liczby NumPy, a liczba całkowita poniżej 1 daje ValueError (dotąd po cichu znaczyła 1). Dotyczy to też lasów, bo używają tej samej funkcji. (3) Remis w drzewie to równe wyniki po zaokrągleniu, więc drzewa w float32 i float64 mogą się w remisie różnić. Opisze to docstring. (4) `copy.deepcopy` i `pickle` bardzo głębokiego drzewa (od głębokości między 100 a 200 dla `deepcopy`) mogą dać RecursionError. To akceptowane ograniczenie. Wdrożenie: testy w F5.6, naprawa w F5.6N. |
| D-163 | 2026-12-25 | **Bootstrap w lasach, słabe drzewo w AdaBoostRegressor i `predict_proba` w AdaBoostClassifier** (Z-210, K-726, po F5.6). Właściciel przyjął Z-210 zgodnie z rekomendacją. (1) AdaBoostRegressor nie dodaje drzewa ze średnią stratą ≥ 0,5 i kończy trening, a jedyne drzewo zostawia z wagą 1. (2) Las podaje drzewu całe dane i liczby powtórzeń z próby bootstrap jako `sample_weight`, jak scikit-learn. `min_samples_split` i `min_samples_leaf` liczą więc różne próbki, a każde drzewo zna wszystkie klasy. (3) `AdaBoostClassifier.predict_proba` to softmax sum wag drzew głosujących na klasę, wzór z Zhu i in. (2009). To świadoma różnica wobec scikit-learn i wyjątek od D-139 pkt 4: predykcje są te same. Wdrożenie: F5.6N, test liczenia różnych próbek w F5.6N-C. |
| D-164 | 2026-12-25 | **Drzewa z wagami na GPU** (Z-211, po F5.6N). Właściciel przyjął Z-211 zgodnie z rekomendacją. Przyspieszenie szukania podziału z `sample_weight` trafia do szkicu F8 i zostaje tylko wtedy, gdy pomiar spełni progi z AGENTS.md §6.1a. Do tego czasu wolniejszy `fit` lasów na GPU (ok. 1/3 na małych danych) jest akceptowany. |
| D-165 | 2026-12-25 | **Klasa 1 w GradientBoostingClassifier i stop SAMME w float32** (Z-212, K-727, K-728, po F5.6N-C). Właściciel przyjął Z-212 zgodnie z rekomendacją. (1) Residuum i krzywizna są liczone z sigmoid(F) i sigmoid(−F), bez różnicy 1 − p. (2) Zapas w warunku stopu AdaBoostClassifier to max(`eps`, 4·eps typu); znaczenie argumentu `eps` się nie zmienia. (3) Zmiana względem Z-212 po sprawdzeniu na kopii: K-727 testuje zamiana klas na wskazanych danych, a nie pętla w float64, bo ta na zwykłych danych testowych nie wykrywa błędu. Wdrożenie: testy w F5.7, naprawa w F5.7N jako osobny commit. **Wdrożone w F5.7N (`4445b03`).** |
| D-166 | 2026-12-25 | **Wygładzanie w BernoulliNB i `eps` w GaussianNB** (Z-213, K-729, K-670, po F5.7). Właściciel przyjął Z-213 zgodnie z rekomendacją. (1) BernoulliNB liczy log(1 − p) z liczby zer, bez różnicy 1 − p, a `alpha` ma dolną granicę 1e-10, jak MultinomialNB i scikit-learn z `force_alpha=False`. p nie jest już obcinane do [`eps`, 1 − `eps`], a argument `eps` zostaje. (2) `eps` w GaussianNB zmienia tylko wariancje, a nie P(k). (3) Przy `binarize=None` cechy spoza [0, 1] dają ValueError w `fit` i predykcji, bo bez obcinania p wychodziłby NaN. Test dopisuje F5.7N, jako wyjątek od zasady, że N nie rusza testów. (4) Właściciel nie planuje przeglądu F5.7N-C. Zmienia to wyniki dla `alpha` bliskiego 0 i dla dużego `eps`. Wdrożenie: F5.7N, pozostałe testy są w F5.7. **Wdrożone w F5.7N (`fdbf758`).** |
| D-167 | 2026-12-25 | **GaussianNB z wariancją 0** (Z-214, po F5.7N). Właściciel przyjął Z-214 zgodnie z rekomendacją: zostaje zachowanie scikit-learn. Gdy żadna cecha się nie zmienia (np. jedna próbka) albo `eps=0` i cecha jest stała w klasie, prawdopodobieństwa są NaN, a `fit` nie zgłasza błędu. Opisuje to docstring GaussianNB. Kod i testy bez zmian. To akceptowany wyjątek przy regule dla NaN bez wyjątku (K-719), którą zaproponuje F5.10. |
| D-168 | 2026-12-25 | **`tol` w KMeans, `reg_covar` w GaussianMixture i LDA w float32** (Z-215, K-730–K-732, K-700, po F5.8). Właściciel przyjął Z-215 w całości. (1) KMeans i MiniBatchKMeans kończą, gdy przesunięcie centrów ≤ `tol`·√(średnia wariancja cech). Ta sama wartość `tol` daje więc inny moment zatrzymania niż dotąd. Odrzucony wariant: definicja scikit-learn (suma kwadratów przesunięć ≤ `tol`·średnia wariancja), łagodniejsza i niesprawdzona. (2) `reg_covar` jest dodawane tylko w kroku M. (3) LDA liczy wyniki klas z danych i średnich wyśrodkowanych. (4) GaussianMixture centruje X raz w `fit`. Pkt 1 i 2 zmieniają wyniki. Wdrożenie: F5.8N, testy są w F5.8. **Wdrożone w F5.8N (`01a9454`).** |
| D-169 | 2026-12-25 | **Granica wariancji w PCA i LDA** (Z-216, K-733, po F5.8N). Właściciel przyjął Z-216 zgodnie z rekomendacją. (1) Dolna granica w `whiten` i w LDA jest względna wobec największej wariancji, więc wynik nie zależy od jednostki danych. Dane stałe dają po `whiten` dalej 0. (2) `reg_cov` w LDA zostaje bezwzględne, jak `reg_covar` w GaussianMixture i scikit-learn, i opisuje to docstring. (3) Zapasowa ścieżka GaussianMixture dostaje test (F5.8N-C albo F5.10). Wdrożenie: na początku F5.10, w osobnych commitach T i N przed sondą, jako wyjątek od zasady, że R nie zmienia kodu. **Wdrożone w F5.10** (`77b051f`). |
| D-170 | 2026-12-25 | **LDA z osobliwą kowariancją i IncrementalPCA w float32** (Z-217, K-734–K-736, po F5.8N-C). Właściciel przyjął Z-217 zgodnie z rekomendacją. (1) LDA pomija kierunki bez wariancji wewnątrz klas, jak scikit-learn z `solver="svd"`. Zastępuje to w LDA dolną granicę z D-169 pkt 1, która dla PCA zostaje. Koszt: przy `reg_cov=0` różnica między klasami leżąca tylko w takim kierunku przepada, tak samo jak w scikit-learn. **Uściślenie po przyjęciu:** próg jest liczony po przeskalowaniu cech przez odchylenie wewnątrz klas. Bez tego, czyli w wersji z Z-217, LDA w float32 traci prawdziwe cechy o małej wariancji (wine, breast_cancer). (2) IncrementalPCA liczy średnią względem średniej pierwszej partii. (3) `explained_variance_` w IncrementalPCA jest ≥ 0. (4) Docstringi KMeans i MiniBatchKMeans opisują puste klastry i przycięcie `batch_size`. Wdrożenie: na początku F5.10, razem z K-733. **Wdrożone w F5.10** (`77b051f`). |
| D-171 | 2026-12-25 | **Losowanie k-means++ bez odczytu hosta** (Z-218, po F5.8N-C). Właściciel przyjął Z-218 zgodnie z rekomendacją. Zmiana trafia do szkicu F8 i zostaje tylko wtedy, gdy pomiar spełni progi z AGENTS.md §6.1a. Na GPU ten sam seed da wtedy inne centra początkowe, co jest zaakceptowane. |
| D-172 | 2026-12-25 | **Domyślna liczba epok w `recommender`** (Z-219, po F5.9). Właściciel przyjął Z-219 zgodnie z rekomendacją. MatrixFactorization i BiasedMF mają domyślnie `n_epochs=30` zamiast 10, bo po 10 epokach model jest niedouczony, a dla 1000 ocen nie lepszy od przewidywania średniej. `init_std=0.01` zostaje. Skutek: przy domyślnych argumentach wyniki są inne, a `fit` trwa trzy razy dłużej. Wdrożenie: F5.10, osobny commit przed sondą. **Wdrożone w F5.10** (`19fa08a`). |
| D-173 | 2026-12-25 | **Kontrakt `lunarlearn.data` i `lunarlearn.tokenizer`** (punkt kontrolny F5, Z-221, K-737–K-762). (1) **Urządzenie.** Zbiory, indeksy podziałów (int64) i próbki są w NumPy, a `DataLoader` przenosi gotową partię na aktywne urządzenie. Transformacja zwraca wynik na urządzeniu wejścia. (2) **Losowość.** Augmentacje, generatory i podziały losują na CPU w NumPy, więc to samo ziarno daje te same dane na CPU i GPU. `random_state` tworzy lokalny generator i nie zmienia globalnego. Kolejność próbek w `DataLoader` zostaje z generatora backendu, bo zależą od niej wyniki M1–M3. Skutek: inne wyniki na GPU, a w podziałach także na CPU, przy tym samym ziarnie. (3) **Typy.** Transformacja obrazu dzieli uint8 przez 255 i zwraca zawsze typ backendu, także bez wylosowanej zmiany. Inne typy całkowite dają ValueError. `DataLoader` sam nie skaluje uint8. Tokeny i etykiety są int64. (4) **NaN i inf** przechodzą przez transformacje, a statystyki, SMOTE i podział warstwowy zgłaszają ValueError. (5) **Podziały** jak w scikit-learn: rozmiary, liczności klas, `shuffle=False` z testem na końcu, błąd dla klasy z jedną próbką. (6) **Wejście.** Różne długości dają ValueError w konstruktorze, a dane użytkownika nie są zmieniane. (7) **Partie.** Collate zachowuje kolejność kluczy i typ namedtuple, a `drop_last=False` obejmuje koniec danych. (8) **Tokenizery.** Zapis i odczyt dają te same wyniki, użycie przed treningiem to RuntimeError, a trening nic nie drukuje (`verbose=False`). (9) **Mixup i cutmix.** Etykiety całkowite dają ValueError, chyba że podano `num_classes`. Pobrany plik musi być niepusty i mieć znane MD5, a błąd nie psuje cache. Martwe adresy zbiorów są naprawiane, loaderów się nie usuwa. (10) **BPE z `regex_pattern`** scala tylko wewnątrz kawałków, jak GPT-2, a `characters` startuje od znaków. Tokenizery ze wzorcem trzeba wytrenować od nowa. `train_test_split_interactions` jest eksportowane. Zmiany publicznego API dopisuje się tutaj. **F6.2 (`05fb491`):** punkty 8 i 10 wdrożone. Nowy argument `UnigramTokenizer.train(..., verbose=False)`. Wyjątki: `type` spoza listy → ValueError (było `AssertionError`), nieznany znak bez tokenów specjalnych → ValueError, `encode` przed treningiem albo `load` → RuntimeError. **F6.5N (`72164d4`):** punkty 1–4 i 9 wdrożone dla obrazów. Nowy argument `num_classes=None` w `mixup_batch` i `cutmix_batch`. **F6.6 (`b10021e`):** punkty 1–4 i 9 wdrożone dla szeregów, tabel i tekstu. Nowy argument `num_classes=None` w `timeseries_mixup_batch` i `tabular_mixup_batch`. `GaussianJitter` wymaga `feature_std`, a `QuantizationNoise` `step` albo `feature_std` (ValueError). **F6.7N (`1f715c0`):** punkty 2 i 10 wdrożone w `data.synthetic`: generatory liczą w NumPy, a `train_test_split_interactions` jest w `__all__` i ma rozmiary jak pozostałe podziały. |
| D-174 | 2026-12-25 | **Nieskończony stan modelu po `fit` w `ml`** (Z-220, K-719, kończy D-159). `fit` i `partial_fit`, które kończą się NaN albo inf w stanie modelu, zgłaszają ValueError z nazwą klasy i atrybutu oraz radą (przeskaluj dane, zmniejsz `lr`, użyj float64). Poprzedni model zostaje. Jedna wspólna kontrola w `ml/base.py` i jeden odczyt hosta na `fit`. Wyjątek: GaussianNB z wariancją 0 (D-167). Wdrożenie: F6.1. **Wdrożone w F6.1 (`f23304c`).** |
| D-175 | 2026-12-25 | **Proces po F5** (punkt kontrolny F5, Z-222, Z-223). Limit 2 min dotyczy `pytest -n 4 --dist loadfile` (96 s), a nie zwykłego `pytest` (182 s). Archiwum F5 powstaje w F6.0. Reguła D-147 i zasady przydziału agentów zostają bez zmian. Merge `rework` → `main` po punkcie kontrolnym F5, lokalnie, bez wypychania: wykonany (`a1a0fe3`). |
| D-176 | 2026-12-25 | **Uzupełnienie zakończonych segmentów** (polecenie właściciela po przeglądzie braków w F1–F5). (1) Do F6.0a (wdrożone, `648fb56`–`c145797`): `ignore_index` i `label_smoothing` w `CrossEntropy`, `feature_importances_` w drzewach i zespołach, metryka `ConfusionMatrix`, `ops.sin` i `ops.cos`, `DBSCAN`, `MaxPool1D` i `AveragePool1D`. (2) `ignore_index` ma domyślnie None zamiast −100 z torch, żeby etykieta −100 bez tej opcji dalej była błędem (K-192). (3) Do F7: EMA wag modelu jako callback i padding w stracie epoki oraz dokładności w `Trainer`. (4) Do F8, na początek: dwukierunkowe RNN. (5) Rozważone i odrzucone: SVM z jądrem, `Pipeline` i `GridSearchCV`, t-SNE, klasteryzacja hierarchiczna, ExtraTrees, Bagging, Voting, pooling 3D oraz kolejne optymalizatory, schedulery i regularyzatory. |
| D-177 | 2026-12-25 | **Propozycje z przeglądu F6.0a-C** (Z-225–Z-227, przyjęte przez właściciela zgodnie z rekomendacjami). (1) K-763, ważności cech drzewa regresji w float32, naprawia F6.1 w osobnej parze commitów. (2) K-764, zerowy gradient w float16 poza `autocast`, to małe T+N w F8, przed optymalizacjami `core/`. (3) `DBSCAN` z normą C liczoną raz: szkic F8 obok Z-211 i Z-218, także tam, gdzie zysk jest mniejszy niż próg 20% z D-147. |
| D-178 | 2026-12-25 | **Skrajne dane po F6.1** (Z-228, przyjęte przez właściciela). K-766 (skalery, Imputer i KNN blisko końca zakresu float32), K-767 (komunikat GradientBoostingRegressor) i K-769 (FID na GPU dla zerowej kowariancji) naprawia jedno małe zadanie T+N w F8. |
| D-179 | 2026-12-25 | **Poprawki `ml` po F6.1-C** (Z-229, przyjęte przez właściciela w pełnym zakresie). K-770–K-777 naprawia nowe zadanie T+N F6.1a, przed F6.2. K-766, K-767 i K-769 zostają w F8 (D-178). |
| D-180 | 2026-12-25 | **Przerwany krok AMP w LogisticRegression** (Z-230, przyjęte przez właściciela). K-778 naprawia w F8 to samo małe zadanie T+N, co K-766, K-767 i K-769 (D-178). |
| D-181 | 2026-12-25 | **Tokeny specjalne w Unigram** (Z-231, przyjęte przez właściciela). K-780 naprawia F6.6 jako osobna para commitów. Przy `add_special_tokens=True` napisy `<pad>`, `<unk>`, `<bos>` i `<eos>` nigdy nie są zwykłymi kawałkami, także gdy występują w korpusie, więc taki tekst dzieli się na inne kawałki i wraca z `decode`. Przy `add_special_tokens=False` są zwykłym tekstem, a `add_bos` i `add_eos` nic nie dodają. |
| D-182 | 2026-12-25 | **Poprawki `tokenizer` po F6.2-C** (Z-232 i Z-233, przyjęte przez właściciela). F6.6 po K-780 naprawia K-781–K-784 jako drugą parę commitów i przyspiesza kodowanie BPE osobnym commitem, bez zmiany numerów tokenów. Wzorzec `code` zachowuje litery spoza ASCII, Unigram trenowany na napisie obcina ze zdań tylko spacje, własny wzorzec może mieć grupy, a `save` niewytrenowanego modelu daje RuntimeError w obu klasach. |
| D-183 | 2026-12-25 | **Partie z próbek `Tensor` i statystyki próbek CuPy** (Z-234 i Z-235, przyjęte przez właściciela zgodnie z rekomendacją). (1) Domyślny collate składa próbki `Tensor` o równych kształtach w jeden `Tensor`, a przy różnych zostawia listę. `normalize=True` normalizuje wtedy każdy element listy. K-787 trafia do F6.4 i F6.4N. Zmienia to wynik `DataLoader` dla zbiorów z `to_tensor=True`: partia to `Tensor`, a nie lista. Funkcje `collate_*` bez zmian. (2) `compute_channel_mean_std` dalej liczy sumy próbki CuPy na GPU, choć dla małych obrazów kopia na host byłaby szybsza, bo zbiory trzymają dane w NumPy. |
| D-184 | 2026-12-25 | **Zachowania zbiorów i collate, których nie rozstrzygał D-173** (Z-236, przyjęte przez właściciela zgodnie z rekomendacją). (1) `size` w `ImageDataset` i `CSVImageDataset` to (H, W), jak w reszcie biblioteki. Zmienia to wynik dla niekwadratowych rozmiarów. (2) `CSVTextDataset` czyta pliki tylko z `text_root`, a brakujący plik daje FileNotFoundError. (3) Próbki o różnej liczbie pól, także listy różnej długości w polu, dają w domyślnym collate ValueError. (4) `JSONLTextDataset` z tokenizerem i wierszem bez `text_key` daje ValueError. (5) Z `drop_last=False` `TextFileDataset` kończy się krótszym oknem, a `PackedSequenceDataset` cofa ostatni blok, żeby miał pełny rozmiar. (6) Folder bez próbek to błąd. K-788–K-809 trafiają do F6.4N, a naprawa ma dwa commity: zbiory oraz collate z `DataLoader`. **F6.4N (`9ce2b40`, `c51b6c7`):** wszystkie sześć punktów wdrożonych. Skutki uboczne napraw wymienia sekcja F6.4N (docs/archive/F6.md). |
| D-185 | 2026-12-25 | **Napisy NumPy w `DictDataset`** (Z-237, przyjęte przez właściciela). K-810 naprawia F6.6 jako osobna para commitów. Kolumna napisów podana jako tablica NumPy daje w próbce napis, a w partii listę napisów, tak jak kolumna podana jako lista. Liczby bez zmian. |
| D-186 | 2026-12-25 | **Zasady strony edukacyjnej** (uwagi właściciela do makiet `autograd`, uzupełnia D-048). (1) Strona pokazuje, jak od podstaw działa biblioteka deep learningu, a nie jak powstawała ta biblioteka: bez naprawionych błędów, porównań „przed i po”, planów i kamieni milowych. (2) Strona i specyfikacje nie podają ID commitów. Pole `source.commit` w plikach slotów (W1–W9) zostaje, ale strona go nie wyświetla. (3) Nie ma plakietek stanu biblioteki. Brak funkcji albo weryfikacji podstrona mówi w pierwszym akapicie. (4) Treść ma pierwszeństwo przed efektem, a jakość przed ilością. Zbędne napisy usuwamy. (5) Wersje EN i PL zmieniają się razem i podają te same fakty. Uwagi do makiet i przyjęte propozycje P1–P6: `docs/website/design-notes.md`. |
| D-187 | 2026-12-25 | **Poprawki `data/dataloader` po F6.4N-C** (Z-238 i Z-239, przyjęte przez właściciela). (1) F6.6 naprawia K-811–K-815 w jednej parze commitów z K-810. Z `normalize=True` lista z własnego `collate_fn` to osobne obrazy tylko wtedy, gdy liczba elementów i ich osi zgadza się z próbkami, a w przeciwnym razie to lista pól. Kilka gotowych partii jako wejście daje ValueError. (2) Osobny commit „speed up” cofa spowolnienie zwykłej ścieżki z F6.4N i pobiera całą partię naraz także z `DictDataset` z kolumn i `PairedDataset`. Partie bez zmian. |
| D-188 | 2026-12-25 | **Zachowania augmentacji obrazów, których nie rozstrzygał D-173** (Z-240, przyjęte przez właściciela zgodnie z rekomendacją). (1) `scale` większe od 1 powiększa w `RandomZoom` i `RandomAffine`, jak w torchvision. Zmienia to wynik dla niesymetrycznych zakresów. (2) Siatka `GridMask` jest okresowa na całym obrazie, razem z pasami uciętymi przez brzeg, więc usuwa więcej pikseli niż dotąd. (3) `FakeJPEGArtifacts` zaokrągla różnicę od średniej bloku, więc `block` ma widoczny efekt. (4) `Normalize` z liczbą średnich albo odchyleń inną niż 1 i niż liczba kanałów daje ValueError. (5) `Posterize(bits < 1)` i `GaussianBlur` z dolnym końcem `sigma` ≤ 0, także `sigma=(0, 1)`, dają ValueError w konstruktorze. Naprawia F6.5N razem z pozostałymi K z F6.5. |
| D-189 | 2026-12-26 | **Poprawki augmentacji obrazów po przeglądzie i miękkie etykiety** (Z-241 i Z-242, przyjęte przez właściciela zgodnie z rekomendacją). (1) `HistogramEqualize` wraca do pętli po kanałach, bo liczy się czas CPU, a strata na GPU jest przyjęta. (2) Nieznane `mode` i `padding` dają ValueError. (3) Okres `GridMask` to najwyżej krótszy bok obrazu. (4) `RandomErasing` i `Cutout` losują logarytm `aspect` i powtarzają losowanie do 10 razy, aż prostokąt się zmieści. (5) Mnożnik kontrastu i nasycenia w `ColorJitter` nie schodzi poniżej 0. Punkty 3–5 zmieniają wyniki przy tym samym ziarnie. Naprawia F6.6. (6) `CrossEntropy` i `ops.cross_entropy` przyjmują prawdopodobieństwa klas w kształcie logitów, jak w torch, bez zmiany podpisów. Robi to nowe F6.6a. |
| D-190 | 2026-12-26 | **Podział F6.6 na dwa zadania** (polecenie właściciela). F6.6: augmentacja szeregów, tabel i tekstu oraz K-829–K-833. Nowe F6.6b: `tokenizer` (K-780–K-784, szybsze BPE) i `data/dataloader` (K-810–K-815, szybsza zwykła ścieżka). Zmienia numer zadania w D-181, D-182, D-185 i D-187, a ich treść zostaje. F6.6b nie zależy od F6.6 i F6.6a. |
| D-191 | 2026-12-26 | **Skrypty i tempo pracy agentów** (właściciel przyjął wszystkie rekomendacje). (1) `scripts/check.py`, `mutate.py`, `context.py` i `compare.py`, wspólne dla Claude Code i Codexa, opis w AGENTS.md §4.2. (2) `check.py full` uruchamia testy CPU i GPU obok siebie, GPU w jednym procesie. Limit 2 min z D-175 mierzy się w trybie `--sequential`. (3) Pełny pakiet przed każdym commitem, który zmienia kod, testy lub skrypty. Commit samych dokumentów korzysta z ostatniego przebiegu. (4) Zwykłe polecenia `pytest` i `ruff` pozostają poprawne. |
| D-192 | 2026-12-26 | **Skrypty w szablonach i ponowny pomiar K-829** (Z-243, przyjęte przez właściciela zgodnie z rekomendacją). (1) Szablony PLAN.md §5 i wstęp fazy F6 używają `context.py`, `check.py full`, `mutate.py` i `compare.py`. Zakres kontroli się nie zmniejsza. (2) W pomiarach z D-147 liczy się tylko różnica oznaczona `clear`, bo wynik z jednego procesu na wersję myli. (3) Zmienia D-189 pkt 1: F6.6 mierzy `HistogramEqualize` ponownie i wraca do pętli po kanałach tylko przy spowolnieniu na CPU ponad 3%, potwierdzonym na zdjęciach w dwóch przebiegach. Inaczej K-829 zamyka się bez zmiany kodu. |
| D-193 | 2026-12-26 | **Zachowania augmentacji szeregów, tabel i tekstu, których nie rozstrzygał D-173** (Z-244, przyjęte przez właściciela). (1) W SMOTE, Borderline-SMOTE i ADASYN klasa z jedną próbką zostaje bez zmian, a klasa, której nie ma w `y`, daje ValueError. (2) `RandomDeletion` i `WordDropout` zostawiają co najmniej jedno słowo. (3) Jednowymiarowa tabela daje ValueError. (4) `simple_word_tokenize` zwraca też białe znaki. Pozostałe zmiany opisuje sekcja „F6.6” (docs/archive/F6.md). (5) `_linspace` i `_is_xp_array` z `data/augmentation/utils.py` usuwa F6.6a. (6) Nieużywany argument `eps` w `GaussianJitter` zostaje w podpisie, bo to publiczne API (AGENTS.md §6). |
| D-194 | 2026-12-26 | **Obca kolejność bajtów w `Tensor`** (Z-245, przyjęte przez właściciela). K-852 naprawia małe zadanie T+N z F8, które zmienia rdzeń dla K-764, w osobnej parze commitów. Jeśli wcześniej inne zadanie T+N albo N zmieni `core/tensor/tensor.py`, K-852 trafia do niego. |
| D-195 | 2026-12-26 | *(pkt 1 zmieniony przez D-263: zadanie kończy `check.py affected`)* **Pełna kontrola raz na zadanie** (właściciel przyjął rekomendację po F6.6–F6.6b, zmienia D-191 pkt 3 i D-192 pkt 2). Reguła z D-191 wydłużyła zadania: F6.6b miało 8 pełnych kontroli po ok. 5,5 min i ok. 34 min bezczynnego czekania (F6.6: 5 i 23 min, F6.6a: 2 i 14 min). (1) `check.py full` raz, na końcu zadania. Przed commitem pośrednim `check.py quick` z `--gpu` dla zmienianych modułów. (2) Zmiana w `core/`, `amp/` lub `Trainer`: pełna kontrola przed każdym commitem z kodem biblioteki. (3) Przyjęty koszt: błąd w innym module może wyjść dopiero na końcu, a commit pośredni może go zawierać. (4) `compare.py` ma limit 5 min, pokazuje wyniki na bieżąco i nie startuje obok `check.py`, `mutate.py` ani drugiego pomiaru (one też nie startują obok niego). (5) `clear` wymaga też zgodnego kierunku najszybszych procesów, a decyzja o kodzie dwóch zgodnych przebiegów. Pojedynczy pomiar K-829 z D-191 miał `clear` z przeciwnym znakiem, a F6.6 potwierdziło spowolnienie. |
| D-196 | 2026-12-26 | **Naprawa generatorów danych syntetycznych** (Z-246, przyjęte przez właściciela zgodnie z rekomendacją). (1) K-853–K-865 naprawia F6.7N. (2) Naprawy mogą zmienić wyniki CPU przy tym samym ziarnie, a listę podaje prompt F6.7N (docs/archive/F6.md). Reszta wyników CPU zostaje. (3) K-864: `d` i `ad` w `make_bars_stripes` zamieniają się wzorami, więc nazwa oznacza kierunek pasa, jak w `h` i `v`. (4) Czarny pas w `lowfreq` i `blobs`, wspólny środek tłoku w `make_shapes_detection_occluded` i zasłonięty kształt w `make_shapes_caption` zostają i są opisane w docstringach, bo naprawa zmieniłaby losowania. |
| D-197 | 2026-12-26 | **Krótsza kontrola czułości i koniec zadania** (właściciel przyjął rekomendację po F6.7, uzupełnia D-195). F6.7 trwało 48,5 min z jedną pełną kontrolą, ale 20,5 min zajęło 166 uszkodzeń, bo każde uruchamiało cały katalog testów, a ok. 25 min agent czekał bezczynnie. (1) `mutate.py`: pole `tests` przy uszkodzeniu to pierwszy przebieg, a domyślne `tests` z góry listy uruchamiają się dla niewykrytych, więc kontrola jest tak samo ścisła. Wcześniej pole przy uszkodzeniu zastępowało domyślne. (2) `check.py full` i `mutate.py` nie działają jednocześnie. `check.py quick` może działać obok `mutate.py`. (3) `check.py quick` sprawdza też ruffa. (4) Gdy po pełnej kontroli zmieniły się tylko pliki `test_*.py`, wystarczą testy tych plików na CPU i GPU (oraz ich `slow`) i ruff. Pomiar (12 uszkodzeń z F6.7, i5-4460, `393970c + uncommitted changes`, po jednym przebiegu): 128 → 106 s, wykryte te same 12. Po odjęciu przygotowania ok. 100 → 73 s, więc przy 166 uszkodzeniach zysk to szacunkowo 5 min. |
| D-198 | 2026-12-26 | **Po przeglądzie F6.7N-C** właściciel przyjął Z-247–Z-249. Najpierw F6.7S (S, K-872), potem F6.7a (T+N, K-866–K-871 i pomiary Z-248), następnie F6.8. W F6.7a zachować D-196. Przy niemożliwej geometrii, duplikatach nazw, niecałkowitym max_count, ujemnych liczbach cech lub niedodatnim σ przewidziano ValueError. Dla channels=1 opisać ograniczenie. Zmiany losowań ograniczyć do przypadków wymagających naprawy. Wynik pomiarów ocenić według AGENTS.md §6.1a. F6.9 sprawdza zamknięcie K-866–K-872. **Wykonanie** w F6.7S i F6.7a opisane w sekcjach tych zadań (docs/archive/F6.md). Zmiany w macierzach rzadkich wycofane po pomiarze. |
| D-199 | 2026-12-26 | **Po przeglądzie F6.7a-C** właściciel przyjął Z-250 w rekomendowanym wariancie (a) i dopisał ją do F6.8N. K-873: `radius_range` sprawdzany przed losowaniem, komunikat podaje największy dozwolony promień, a scalenie, którego wynik się nie mieści, jest pomijane jak zwykłe zderzenie. Skutek: `frame_size=32` z domyślnymi promieniami zawsze daje ValueError. K-874: trójkąt o równych wierzchołkach ma pustą maskę. K-875: `make_shapes_caption` ponawia puste maski jak w K-867. F6.8N może w tej części dodać testy w osobnym commicie. D-196 zostaje. |
| D-238 | 2026-12-27 | **Czekanie na procesy w Codexie, cache CuPy i nazwy testów** (właściciel przyjął rekomendację po analizie logów). (1) F7.11 zużyło 41% limitu 5h Codexa: 157 wywołań modelu, z czego ok. 95 to krótkie `wait` i podgląd procesów (ok. 60% tokenów wejściowych). Codex nie dostaje powiadomień o końcu procesu, więc AGENTS.md §4.2 każe mu czekać jednym długim wywołaniem. (2) Testy GPU zawieszały się w sandboksie Codexa, bo `~/.cupy` jest tam tylko do odczytu, a `tempfile` na Windows po `PermissionError` próbuje kolejnych nazw praktycznie bez końca. `check.py` i `mutate.py` ustawiają teraz `CUPY_CACHE_DIR` na `<temp>/lunarlearn-tools/cupy_cache` (`devtools.with_kernel_cache`), a ustawiona wcześniej zmienna ma pierwszeństwo. `compare.py` bez zmian. (3) §5 pkt 7: przed utworzeniem pliku testów sprawdzić, czy nazwa się nie powtarza. Testy: `check.py quick tests/scripts --slow` 57 i 10 passed, `test_segmentation.py` modeli z `--gpu` 33 CPU i 6 GPU passed (GTX 1060), `a17f7bc + uncommitted changes`. Nowy test wykrywa cofnięcie zmiany w każdym z obu skryptów. Przebiegu w samym sandboksie Codexa jeszcze nie było. |
| D-239 | 2026-12-27 | **Cele i głowice YOLOv3** (F7.14, D-203). Przy kolizji ostatnia ramka zastępuje także klasę, aby cel pozostał one-hot. Przy równych ocenach NMS pierwszeństwo ma większy indeks. Przed predykcją 1×1 wraca splot 3×3 z normalizacją, zgodnie z liczbą parametrów COCO z promptu. Zmienia to kształty wag głowic, podpisy i kształty wyjść pozostają te same. |
| D-249 | 2026-12-28 | **Punkt kontrolny F7 i plan F8** (F7.18, Q-58, właściciel przyjął wszystkie rekomendacje). (1) Faza F8 „Rdzeń, wydajność i pochodne 2. rzędu”: zadania F8.0–F8.15 według tabeli w PLAN.md §4, prompty w §6. Funkcje z backlogu, które nie wymagają zmian w rdzeniu, przechodzą do nowej fazy szkicowej F9 „Nowe warstwy i ML”, a portfolio do F10 razem z M5 i W9 (Z-297). Żadnej funkcji z backlogu nie skreślono. (2) Pod RTX 4090 w F8 tylko dla F8.7 E, F8.14 i F8.15. (3) Z-295: zmiana istniejącego testu L3 DDPM (linia bazowa energii z większej próby) w F8.4. Z-296: marker `slow` dla testów ponad ok. 1,5 s w F8.0, zamiast podziału plików albo podniesienia limitu. (4) Z-278 w zmienionej formie w [PLAN] kerneli F8.7, Z-294 w F8.0. (5) Zakres kerneli CUDA (Z-184): krok Adama i AdamW, LayerNorm i BatchNorm, im2col i col2im dla 3×3 i depthwise, ReLU, GELU i softmax jako przykłady. Łodyga 7×7 bez kernela. (6) Faster R-CNN (F8.8) i kary aktywacji w `checkpoint` (F8.9) nie czekają na pochodne 2. rzędu. Regularyzatory (F8.11), kary GAN (F8.12) i kwantyzacja (F8.13) idą po F8.10. (7) Merge `rework` → `main` po F7 proponowany po commicie „plan: checkpoint F7”. Agent wykonuje go tylko na polecenie właściciela (D-078). |
| D-300 | 2027-01-01 | **Punkt kontrolny F8 i plan F9** (właściciel przyjął całość). 1. Gotowe wagi: GPT-2 small i ResNet-18, bez BERT. 2. `pretrained=True` działa w modelach z wagami, w pozostałych zostaje `NotImplementedError` z listą obsługiwanych (zmienia D-010). 3. T5 według publikacji (Z-268) nie wchodzi do planu. 4. `epsilon` → `eps` w całej bibliotece, bez starej nazwy (F9.1). 5. `tensorboard` jako zależność wyłącznie testowa w extra `dev`. 6. Interpretowalność w `lunarlearn/train/interpret/`. 7. `Module.register_forward_hook` w F9.5 zamiast „compute hooks”, hooki backward zostają w V2. 8. `DynamicLossScaler` podwaja domyślnie skalę co 100 kroków (F9.2). 9. Pod RTX 4090 w F9 tylko dla F9.13. 10. Warunek `averaged <= current` w teście DDPM zostaje, K-999 zamknięte. 11. `autograd.gradcheck` zamiast klasy `GradientChecker`, `zero_grad()` skreślone z backlogu. 12. Nowe zasady: lista kombinacji z `Trainer` w promptach (PLAN.md §2), pomiar na GTX 1060 w krótkich procesach (AGENTS.md §4.2). Merge `rework` → `main` po F8 wykonany na osobne polecenie (`af32766`). |
| D-299 | 2027-01-01 | Właściciel przeniósł Z-332 (wspólna pamięć podręczna kawałków w `BPETokenizer`) ze szkicu F9 do F8.14a, jako drugą część zadania po naprawie K-1052, osobnym commitem z pomiarem według D-147. |
| D-298 | 2027-01-01 | **Propozycje po F8.14** (właściciel przyjął obie). Z-331: K-1052 naprawia krótkie zadanie F8.14a (T+N, Codex · high, bez poda) przed F8.15, bez osobnego przeglądu. Naprawa w `FeedForward`, bez zmiany `ModelEMA`. F8.15 sprawdza zamknięcie K-1052. Z-332: szybsze kodowanie wielu tekstów w `BPETokenizer` trafia do szkicu F9. |
| D-297 | 2027-01-01 | **Próg L3 TinyStories** (F8.14, właściciel). Przed treningiem właściciel przyjął projekt API i próg: 10 próbek (10 pierwszych promptów z `Evaluation prompts.yaml`, po jednej, ziarno 42, top-p), z których co najmniej 8 uznaje za spójne, oraz końcowa strata walidacji niższa niż po 1/10 treningu. Po treningu (strata 1,3328 wobec 1,8461) uznał próg za spełniony. |
| D-296 | 2027-01-01 | **Po przeglądzie F8.13-C** właściciel przyjął Z-330. K-1051 naprawia krótkie zadanie F8.13a (T+N, Codex · high) przed F8.15, bez osobnego przeglądu. `checkpoint` zapamiętuje kwantyzację z forwardu i odtwarza ją w powtórzeniu, a rdzeń nie importuje `quantization/`. |
| D-294 | 2027-01-01 | Właściciel odmroził `quantization/` w F8.13 (koniec D-009). Testy w F8.13, naprawy w F8.13N. |
| D-295 | 2027-01-01 | F8.13N. Właściciel zezwolił po zdjęciu markerów na usunięcie nieużywanego importu pytest w `tests/quantization/test_quantized_model.py` (F401). |
| D-293 | 2027-01-01 | **Po przeglądzie F8.10-C sesji 4** właściciel przyjął Z-329. Kod bez zmian. Docstring `autograd.grad` ostrzega, żeby nie zmieniać `requires_grad` między forwardem a przebiegiem z `create_graph=True` (K-1041). |
| D-292 | 2027-01-01 | **Po przeglądzie F8.12-C** właściciel przyjął Z-327 i Z-328. Realizuje je jedno krótkie zadanie F8.12b (T+N, Codex · high) przed F8.15, bez osobnego przeglądu. (1) K-1040: kara w AMP skaluje średnią ocen zamiast sumy. (2) R1 działa z każdą stratą, a WGAN-GP dalej wymaga `wasserstein`, co zmienia D-291. Zgoda na zmianę `test_non_wasserstein_penalty` i `test_penalty_enabled_later`. (3) F8.15 mierzy, ile kroków pomija skaler AMP przy wzroście co 5 kroków. |
| D-291 | 2026-12-31 | **F8.12**. Dodatnie `gamma_gp` wymaga `loss="wasserstein"`. Dla innych strat konstruktor i `step` zgłaszają `ValueError`, żeby użytkownik wiedział o niezgodności także po zmianie atrybutu. Domyślne 0 pozostaje. `d_loss` zawiera karę gradientu, pomija kary aktywacji jak w F7.13a. |
| D-290 | 2026-12-31 | **Po F8.11d** właściciel przyjął Z-326 i polecił zamknąć temat jednym zadaniem, bez kolejnych Z i zadań. K-1039 naprawia F8.11e (T+N, Codex · high) przed F8.15, bez osobnego przeglądu. Regułę z Z-326 (pomijać tensory z grafem) agent zawęził przy pisaniu planu, bo po `no_grad` `mu` nie ma grafu, a pomijanie każdego wyniku operacji zgubiłoby `DINO.center`. Stan pomija tylko `mu`, `logvar`, `last_input` i `last_output`, gdy trzymają wynik forward. Przyjęte ograniczenia: tensor z forward pod inną nazwą zostaje buforem, a stały `Tensor` pod jedną z tych nazw musi mieć zgodny kształt. Błędy kar znalezione w F8.11e naprawia to samo zadanie. |
| D-289 | 2026-12-31 | **Po F8.11c** właściciel przyjął Z-325. K-1038 naprawia krótkie zadanie F8.11d (T+N, Codex · high) przed F8.15, bez osobnego przeglądu. `Trainer` liczy samo globalne `InformationBottleneck` jak sumę z jednym składnikiem, razem z karami warstw i parametrów, a bezpośrednie wywołanie zwraca tylko KL. Zmienia to trening tylko tam, gdzie takie kary były dotąd pomijane. |
| D-288 | 2026-12-31 | **Po F8.11b-C** właściciel przyjął Z-324. K-1035–K-1037 naprawia jedno krótkie zadanie F8.11c (T+N, Codex · high) przed F8.15, bez osobnego przeglądu. W K-1035 wariant z liczeniem kar: `Trainer` liczy kary warstw i parametrów także przy samej karze partii, tak jak suma. Zmienia to trening tylko tam, gdzie takie kary były dotąd pomijane. |
| D-287 | 2026-12-31 | **Partia w regularyzatorze** (F8.11b, Z-322). `needs_batch = True` wybiera `reg.batch_loss(model, X, y, preds, loss_fn)` zamiast `reg(model)`. `preds` to główne wyjście, a `loss_fn(preds, y)` zwraca już obliczoną stratę główną z jej grafem i rzutowaniami AMP. Dla innych argumentów wywołuje oryginalną funkcję. Kary, głowice pomocnicze, skala AMP i dzielnik akumulacji nie wchodzą do tej straty. `needs_input_grad = True` w Jacobian oznacza nowy śledzony Tensor z kopii zmiennoprzecinkowego X przed forwardem, także dla już śledzonego wejścia. Suma dziedziczy wymagania składników. Kary partii liczy raz na partię poza pętlą po wagach. Bez partii w sumie lub jako kara lokalna zgłaszają TypeError. Bezpośrednie wywołania i hooki F8.11 zachowane. Uzupełnia D-285 pkt 3. |
| D-286 | 2026-12-31 | **Po F8.11** właściciel przyjął Z-322 i Z-323. Robi je jedno nowe zadanie F8.11b (T+N, Codex · high) z przeglądem, przed F8.15. `Trainer` podaje partię tylko karom, które jej wymagają, a `SharpnessAware(detach=False)` dostaje gradient po wagach (K-1032). Do tego czasu obowiązują hooki z docstringów. |
| D-285 | 2026-12-31 | **Zachowanie kar drugiego rzędu** (F8.11, zapis realizacji, do wiadomości właściciela). Podpisy konstruktorów bez zmian. (1) `Contractive` to λ·średnia po próbkach z ‖∂A_n/∂x_n‖_F², jak `Jacobian`. Rifai i in. sumują po próbkach błąd rekonstrukcji i karę, a tu oba są średnimi. Wejście śledzone korzysta z grafu wyjścia, nieśledzone powtarza `layer.forward` z tymi samymi argumentami. (2) `HessianTrace` liczy dokładne vᵀHv. Argument `epsilon` zostaje dla zgodności, ale nic nie zmienia. Zamrożone wagi są stałymi. (3) `Jacobian` bez pary `last_input` i `last_output` albo bez gradientu wejścia zgłasza `ValueError` zamiast zwracać 0. `Jacobian` i `HessianTrace` jako kara wag, w sumie kar albo przez `loss(param)` zgłaszają `TypeError`. (4) `num_samples=k` mnoży sumę przez D/k, więc wartość oczekiwana równa się pełnej karze. (5) Niedodatnie `num_samples` i `probes` dają `ValueError`. |
| D-284 | 2026-12-31 | **F8.11 i F8.12 a K-1027** (polecenie właściciela). Nie zmieniają `requires_grad` ani `frozen`, gdy żyje pochodna z `checkpoint`. Część, która tego wymaga, odkładają do krótkich zadań F8.11a i F8.12a po sesji 4 F8.10, a resztę kończą. Do tego czasu odłożony przypadek daje czytelny błąd. Gdy nic nie odłożono, F8.11a i F8.12a nie ma. |
| D-283 | 2026-12-31 | **Po przeglądzie F8.10-C sesji 3b** właściciel przyjął Z-321. K-1027 naprawia krok 12e na początku sesji 4 planu F8.10: segment jest powtarzany w całości, także przy zamrożonych wejściach. F8.11 i F8.12 na to nie czekają. |
| D-282 | 2026-12-31 | **Po przeglądzie F8.10-C sesji 3a** właściciel przyjął Z-320. K-1025 i K-1026 naprawia nowa sesja 3b planu F8.10 (krok 12d), bez poda, przed F8.11 i F8.12. K-1025: segment jest powtarzany, gdy odmrożono wejście, którego żywe powtórzenie nie obejmuje. K-1026: czytelny błąd i docstring, bez obsługi gradientu z grafem wewnątrz segmentu. |
| D-281 | 2026-12-31 | **Po przeglądzie F8.10-C sesji 3** właściciel przyjął Z-318 i Z-319. K-1021–K-1024 naprawia nowa sesja 3a planu F8.10, bez poda, przed F8.11 i F8.12: krok 12a (K-1023, K-1024), 12b (K-1021) i 12c (K-1022). Uszczegółowienie przy zapisie do planu: (1) współdzielenie powtórzenia obejmuje wszystkie żywe pochodne segmentu, bo ograniczone do jednej dalej daje zły wynik (sonda w kroku 12b); (2) przepełnienie w `amp.unscale` blokuje krok każdego modelu, który nie zrobił go jeszcze przed `update_scale()`, bo funkcja nie zna modelu. |
| D-280 | 2026-12-31 | **API pochodnych wyższych rzędów po sesji 3 F8.10** (zapis realizacji D3, D4, D9 i D10 planu, bez zmian decyzji). (1) `autograd.grad(outputs, inputs, grad_outputs, retain_graph, create_graph, allow_unused)` zwraca gradienty bez zapisu w wagach i jest zalecane do kar. (2) `Tensor.backward(create_graph=True)` zapisuje tablicę w `.grad` i gradient z grafem w `.grad_tensor`. (3) Nowe `amp.unscale(grad)`, dostępne jako `lunarlearn.amp.unscale`: dzieli gradient przez bieżącą skalę wewnątrz grafu. Bez skalowania straty zwraca ten sam obiekt. (4) Hook gradientu dostaje w przebiegu z grafem `Tensor` i musi zwrócić `Tensor` albo `None`, tablica to `TypeError`. (5) `checkpoint` działa z `create_graph=True`, ale nie oszczędza wtedy pamięci. (6) Sesja 3a (D-281). Żywe pochodne segmentu współdzielą powtórzenie, a hook działa raz na sumie wkładów. NaN lub nieskończoność w `amp.unscale` blokuje wszystkie pozostałe kroki do `update_scale()`, które obniża skalę raz. Przepełnienie gradientów parametrów nadal blokuje tylko ich model. (7) Sesja 3b (D-282). Gradient z `create_graph=True` trzeba liczyć poza segmentem. (8) Sesja 4 (D-283) zastępuje mechanizm ponawiania po odmrożeniu z sesji 3b. Segment odtwarza wszystkie ścieżki z forwardu i przywraca bieżące `requires_grad` przed propagacją. Hook dostaje jedną sumę również po odmrożeniu. |
| D-279 | 2026-12-31 | **Po przeglądzie F8.7-C sesji 4 i 5** właściciel przyjął Z-317 w całości. Sesja 6 F8.7 zaczyna się od kroku 16a w `docs/plans/F8.7.md`, osobny commit: GELU nie trzyma w grafie kopii wejścia w float16 (K-1019), a Swish i SwiGLU przy `create_graph=True` powtarzają obliczenia w float32, jak GELU. Uzupełnia D-278, reszta kontraktu bez zmian. |
| D-278 | 2026-12-31 | **F8.7, sesja 4, uzupełnienie D7** (decyzja właściciela). Wszystkie fuzje tej sesji od razu dostają `ops._composite_rule` z D12 planu F8.10. Istniejący test `test_mlp[gpu-gelu]` z F8.10 wymaga drugich pochodnych. `create_graph=True` odtwarza `_<nazwa>_composite` z rodziców z ustawieniami forwardu i wyłączonymi kernelami. Wewnętrzny backward zatrzymuje się na rodzicach, więc hooki obsługuje raz zewnętrzny przebieg. W kroku 13 F8.10 sprawdzić istniejące reguły i uwzględnić `_record_fusion` w teście statycznym. |
| D-277 | 2026-12-31 | **Test połączenia po `[POD]`** (polecenie właściciela, zmienia D-261). Po zapisaniu ID i adresu agent zawsze uruchamia `remote_gpu.py check --wait 60` i podaje właścicielowi, czy połączenie jest, czy go nie ma. Dotyczy to także wiadomości z samą linią `[POD]`. Zasada: AGENTS.md §4.1. |
| D-276 | 2026-12-31 | **Po przeglądzie F8.10-C sesji 2** właściciel przyjął Z-316. K-1017 (`elu`, `focal`: kształt gradientu przy tablicowym współczynniku) i K-1018 (`focal`: NaN w drugiej pochodnej) naprawia mały osobny commit z testami na początku sesji 3 F8.10, krok 8a planu, przed krokiem 9. |
| D-275 | 2026-12-30 | **F8.10, jedna sesja zamiast trzech etapów** (polecenie właściciela, zmienia D-273 i D-274). (1) Rewizja K-1014 (krok 4a), K-1015 i K-1016 (4b) oraz krok 4 wchodzą do sesji 2 razem z krokami 5–8. Codex wybiera poprawkę sam, w granicach D1–D6. (2) Jeden przegląd F8.10-C obejmuje całość. (3) Przekroczenie 3% nie zatrzymuje sesji: krok trafia na lokalną gałąź i do tabeli w §7 planu, a o powrocie decyduje właściciel. O odrzuceniu decyduje przyrost wobec ostatniego przyjętego commita, koszt łączny wobec `1bfc102` jest raportowany i pozostaje kryterium ukończenia. Błędy poprawności dalej zatrzymują pracę. Wdrożenie w sesji 2 bez odłożonych kroków. API `backward` i `grad_tensor` według D4–D5 planu w `ae32889`, opis w §1. |
| D-274 | 2026-12-30 | **Po przeglądzie F8.10-C kroków 1–3** właściciel przyjął Z-315. (1) Poprawka K-1014 ma zmniejszyć liczbę obiektów na węzeł w zwykłym forwardzie, a nie tylko odroczyć `_linear_rule`. (2) Pomiar M1–M3 przed commitem każdego kroku F8.10, który dodaje lub zmienia reguły w `ops.py`. (3) K-1015 i K-1016 z testami w kroku 4. |
| D-273 | 2026-12-30 | **F8.10, rewizja sesji 1**. Właściciel przyjął Z-314 i rozstrzygnął Q-60 na rzecz wariantu A. Obowiązują D1–D6 planu i próg 3%. W rewizji P rozdzielić koszty M3 po krokach 2–4 i ustalić źródło regresji K-1014. Po rewizji wznowić krok 4. |
| D-272 | 2026-12-30 | **Po przeglądzie F8.7-C sesji 2 i 3** właściciel przyjął Z-313. Sesja 4 F8.7 zaczyna się od kroku 9a w `docs/plans/F8.7.md`, osobny commit: `epsilon` jako tablica idzie wersją podstawową normalizacji (K-1013), a kernel `lunar_col2im` dostaje nazwę `lunarlearn_col2im`. |
| D-271 | 2026-12-30 | **Wspólny przegląd F8.7-C po sesji 3** (polecenie właściciela). Obejmuje też kroki 5 i 6 sesji 2 (`da8db22`, `79ef0e0`, `b800969`), bez osobnego przeglądu przed sesją 3. Do tego czasu pełna kontrola i A/B na GTX 1060 dla kroku 5 pozostają niewykonane (D-259). |
| D-270 | 2026-12-30 | **F8.7, rewizja kroku 5** (właściciel, Z-310 i Z-311). W normalizacji wymagane są statystyki z wejścia, niepusta tablica, redukcja tylko po ostatniej osi i więcej niż jedna wartość w grupie. Decydują oś i kształt. BatchNorm w train i eval, krotki osi, axis=None dla wielu osi, podane statystyki, grupy jednostkowe i puste tablice korzystają z wersji podstawowej w obu kierunkach. Dla LayerNorm osobno forward i backward. W każdej z dwóch serii średnia arytmetyczna skróceń 100·(1 − mediana on / mediana off) dla 64×128×128 i 8192×512 bez AMP musi wynosić ≥20%. Przedziały Q1–Q3 muszą być rozłączne, a żaden kształt bez AMP ani z AMP nie może zwolnić o ponad 3%. Najpierw odrzucamy niespełniające D9 kierunki, potem sprawdzamy próg 3% całego kroku M2 i M3 na ostatecznym zestawie. Samo odrzucenie nie zatrzymuje prac. |
| D-269 | 2026-12-30 | **Po przeglądzie F8.7-C kroku 4a** właściciel przyjął Z-311 i Z-312. (1) Krok 5 planu F8.7: grupa z jedną wartością idzie wersją podstawową, z testem na losowych wartościach. (2) A/B w F8.7-C: każdy model i tryb AMP w osobnym procesie. Przyczynę K-1012 bada F8.15. |
| D-268 | 2026-12-30 | **F8.7, sesja 2 po zatrzymaniu kroku 5** (Z-310 przyjęta, Q-59 rozstrzygnięte). Wariant A z §7 planu. Zachować podstawowy BatchNorm w obu kierunkach, ograniczyć kandydata do redukcji po ostatniej osi i powtórzyć A/B na RTX 4090. W rewizji P określić sposób agregacji zysków po kształtach LayerNorm dla każdego kierunku oraz moment kontroli progu 3% względem odrzucania kandydatów. K-1011 pozostaje otwarte do weryfikacji w E. |
| D-267 | 2026-12-30 | **Przypadki brzegowe `checkpoint`** (właściciel przyjął Z-309 z poleceniem dopisania do planu; osobne zadanie F8.9a i warianty wybrał Claude Code). K-1009: `TypeError`, gdy wynik segmentu nie jest `Tensor`, a zależy od tensorów z gradientem albo zebrano karę. Bez obsługi wielu wyjść. K-1010: liczba zwrócona przez `ActivationHook` w segmencie to stała kara, jak bez `checkpoint`, a inny typ daje `TypeError` z nazwą warstwy. F8.9a przed F8.10 E. Etap P zadania F8.10 na nie nie czeka. |
| D-266 | 2026-12-29 | **Drobne poprawki Faster R-CNN w F8.9** (właściciel przyjął Z-308 z poleceniem dopisania do istniejącego zadania; F8.9 i wariant wybrał Claude Code). K-1007: czytelny `ValueError`, gdy model jest w `train()`, a jego RPN w `eval()`. Kontrakt D-265 bez zmian. K-1008: komentarz i docstring. Wdrożone w F8.9, testy `ed38e9f`, poprawki `4f352f6`. |
| D-265 | 2026-12-29 | **Trening Faster R-CNN** (F8.8, API zaakceptowane przez właściciela wraz z zastąpieniem trzech testów odroczenia z F7). `model(images, image_shapes=None, targets=None)` domyślnie przyjmuje pełne H i W. W train wymagane słowniki boxes (M,4) xyxy i labels (M,) z klasami 1…K−1, także M=0. Wynik to loss_objectness, loss_rpn_box_reg, loss_classifier i loss_box_reg. Eval ignoruje cele i zwraca wykrycia. RPN bez celów zwraca propozycje, z celami w treningu także słownik strat. Limity na obraz 256/128 pozytywnych w RPN i 128/32 pozytywne przed RoIAlign. Szczegóły w §1 F8.8. |
| D-264 | 2026-12-29 | **Domknięcie `check.py affected`** (właściciel przyjął Z-306, razem ze zmianą istniejącego testu). Brak różnicy wobec `--base` to kod 2. Ruff porównuje z `--base`. Małe zadania weryfikować krótko, bez serii pełnych zestawów testów (polecenie właściciela). |
| D-263 | 2026-12-29 | **Przyjęcie reguły F8.7a mimo wyniku poniżej progu D-260** (decyzja właściciela). Mediana oszczędności wyniosła 37,6% przy progu 50%. Właściciel akceptuje ten wynik, bo w najgorszym razie skrypt wybiera komplet. Definicja „poza rdzeniem” pozostaje bez zmian. Wyłączamy tylko zadania zmieniające `core/`, `amp/` lub `Trainer`. Po zmianie wyboru testów skryptów oszczędność oszacowano na 48,9%. W N, T, T+N, F i S końcową kontrolą jest `check.py affected --base <ostatni commit przed zadaniem>` raz na ostatecznym kodzie, bez ręcznego zawężania. `full` obowiązuje w C, R, przed merge do `main`, przed każdym commitem z kodem w rdzeniu lub `Trainer` oraz po awarii `affected`. Zachowujemy D-197, D-202 i D-259. W §1 podajemy osobno wynik i commit ostatniego kompletu. F8.7a-C obowiązkowe przed F8.8. Z-305 odłożona. |
| D-262 | 2026-12-29 | **Nowe funkcje w F9 i lista V2** (polecenie właściciela). (1) Szkic F9 „Nowe warstwy, ML i narzędzia” obejmuje dodatkowo: interpretowalność (mapy istotności, Integrated Gradients, Grad-CAM), VAE, wczytywanie gotowych wag (własny czytnik `safetensors`, zmienia D-010 dla wybranych modeli) i zapis dla TensorBoard z własnym formatem plików zdarzeń, bez pakietu `tensorboard` w bibliotece. Łańcuchy Markowa i HMM były już w F9. (2) Rozpisuje je F8.15, a wcześniej ustala z właścicielem listę modeli z wagami, los `pretrained`, T5 według publikacji (Z-268) i zależności wyłącznie testowe. (3) Na wersję 2, po F10, bez zadań i planów: RL i algorytmy genetyczne jako nowe pakiety obok `nn` i `ml`, profilowanie i debugowanie, trening rozproszony (PLAN.md §4, „V2”). (4) Zadania F8 bez zmian zakresu. |
| D-261 | 2026-12-29 | **Wiadomość `[POD]`** (polecenie właściciela, uzupełnia D-090). Na linię `[POD]: <ID>, ssh root@<IP> -p <PORT> -i <klucz>` agent zmienia `HostName` i `Port` bloku `lunarlearn-gpu` w `~/.ssh/config` i zapisuje ID oraz adres przez `remote_gpu.py pod`. `IdentityFile` zostaje `runpod_lunarlearn`, a ścieżka po `-i` jest pomijana. Pod nadal tworzy i zatrzymuje właściciel. Zasada: AGENTS.md §4.1. |
| D-260 | 2026-12-29 | **Krótsza kontrola końcowa** (polecenie właściciela, nowe zadanie F8.7a przed F8.8). (1) `check.py affected --base <commit>` ma uruchamiać testy zależne od zmiany, a komplet przy zmianie `core/`, `amp/`, `Trainer` i wspólnych klas oraz w razie wątpliwości. (2) `check.py full` zostaje w przeglądach C, punktach kontrolnych R i przed merge do `main`. (3) Do wykonania F8.7a obowiązują dotychczasowe reguły (D-195, D-197, D-202), a w F8.7 podział z D-259. (4) Przyjęty koszt: błąd pominięty przez wybór wychodzi dopiero w przeglądzie albo punkcie kontrolnym. |
| D-259 | 2026-12-29 | **Podział weryfikacji w F8.7** (decyzja właściciela, od sesji 2). (1) Sesja E: `check.py quick` przed commitem, A/B, treningi i pełne `pytest -m gpu` na podzie, a wszystkie testy CPU lokalnie, równolegle z końcowym przebiegiem na podzie. Bez `check.py full` i A/B na GTX 1060. (2) F8.7-C: `check.py full --sequential` i jedna seria A/B na GTX 1060. (3) Skutek: błąd albo spowolnienie widoczne tylko na GTX 1060 wychodzi dopiero w przeglądzie i wymaga osobnej poprawki. O zostawieniu kernela dalej decyduje RTX 4090 (D9 planu). Treść w promptach w PLAN.md §6. |
| D-258 | 2026-12-29 | **Poprawki kernela Adama przed sesją 2 F8.7** (Z-304, właściciel przyjął). Nowy krok 4a w `docs/plans/F8.7.md`, osobny commit. (1) Skala LR jako argument kernela zamiast osobnego mnożenia na GPU. (2) K-1003: tablicowe `beta1`, `beta2` albo `epsilon` idą wersją podstawową. |
| D-257 | 2026-12-29 | **Plan F8.7 i szerszy zakres** (właściciel zaakceptował plan `docs/plans/F8.7.md`, baza `5684988`, uzupełnia D-249 pkt 5). (1) Do zakresu doszły fuzje operacji: rotary, GELU, Swish i SwiGLU, a skalowanie, maska i softmax w attention warunkowo (sesja 6, gdy zajmują co najmniej 10% kroku M3). GELU nie jest już przykładem dydaktycznym. (2) Nowe publiczne nazwy w `lunarlearn.core`: `set_custom_kernels` i `custom_kernels`. CPU zawsze liczy wersją podstawową. (3) Nowe nazwy `gelu`, `swish`, `swiglu` i `rotary` w `FP16_SAFE`, istniejące wpisy polityki AMP bez zmian. (4) Kernel zostaje przy zysku co najmniej 20% na RTX 4090 w dwóch zgodnych pomiarach, gdy M2 i M3 nie zwalniają o ponad 3%. (5) Sesje 1–5 i warunkowa 6, po każdej przegląd F8.7-C. |
| D-256 | 2026-12-29 | **Losowanie bootstrapu w teście K-766.** Właściciel zatwierdził `random_state=0` w drzewie scikit-learn w commicie naprawy. Bez tego wyrocznia przesuwa stan NumPy z pozycji 64 na 65 i drugie drzewo dostaje inną próbę (próg 32 zamiast 33). Po zmianie wszystkie pięć drzew ma zgodne predykcje. Asercje bez zmian. |
| D-255 | 2026-12-29 | **Propozycje po F8.4 i F8.4-C** (Z-301, Z-302, Z-303, właściciel przyjął). (1) Z-301 i Z-303: nowe zadanie F8.4a (T+N) przed F8.5, zakres K-766 dla celów y, K-1000, K-1001 i K-1002. Dla K-1001 wybrany `ValueError` zamiast dzielenia w `transform`, bo wyniki na zwykłych danych mają zostać bitowo bez zmian. (2) Z-302: porównanie EMA z bieżącymi wagami DDPM (K-999) w F8.15, asercje testu bez zmian do decyzji właściciela. |
| D-254 | 2026-12-29 | **K-766, testy GaussianNB i PCA.** Właściciel zatwierdził zmianę dwóch asercji po naprawie średniej. Dla danych z testów sklearn w float64 daje średnie od 2,81 do 3,25·10³⁸, a wariancje od 7·10⁷² do 2,12·10⁷⁴. Komunikat ma wskazywać dokładnie `var_` w GaussianNB oraz `explained_variance_` w PCA. LDA i IncrementalPCA bez zmiany asercji. |
| D-253 | 2026-12-29 | **`gradient_check` z zamrożonymi wagami** (Z-300, właściciel przyjął). K-997 i K-998 wchodzą do F8.4 jako pierwsze. `gradient_check` pomija parametry z `frozen`, tak jak z `requires_grad=False`, bo po D-252 ich gradient nie jest liczony. K-998 to tylko docstringi. Dopisane do PLAN.md §4 i §6 na polecenie właściciela. |
| D-252 | 2026-12-29 | **Zakres F8.3** (właściciel, uzupełnienie D-126, D-134 i D-246). Tylko `Parameter.frozen` odłącza wagę w `to_compute()`. Ustawiają ją m.in. `Module.freeze()` i `FreezeManager`. Samo `layer.frozen` pozostaje filtrem aktualizacji i przetwarzania gradientów. Jawne użycie `master` (również przez `ensure_tensor(param)`) zachowuje śledzenie. AMP odskalowuje wszystkie istniejące gradienty. Uzgodnione zmiany dwóch istniejących testów opisuje §1. |
| D-251 | 2026-12-28 | **Dwukierunkowość w F8.2** (API zaakceptowane przez właściciela). RNN, LSTM i GRU przyjmują na końcu `bidirectional=False`. Przy True osobne `cell` i `cell_reverse`, stany (2, B, H) w kolejności przód, wstecz, w LSTM para (h, c). Wyjście ma 2H cech, dla wyniku końcowego łączymy przód z T−1 i wstecz z 0. `stateful=True` z dwoma kierunkami daje ValueError, bo kolejne partie nie dostarczają przyszłego kontekstu. Jawny stan i niezależne maski recurrent_keep_prob działają. Zachowane reset-before w GRU, ścieżki stanu jednokierunkowego i eksporty. Bez masek paddingu, długości i zmian ConvLSTM. |
| D-250 | 2026-12-28 | **Propozycje z przeglądu F8.1-C** (Z-298, Z-299, przyjęte przez właściciela). (1) Z-298: docstring `ops.upsample` opisuje różnicę z `F.interpolate` dla `nearest` (dokładne floor(i·n/m) wobec float32 w PyTorchu), osobny commit w F8.3 bez zmian kodu. (2) Z-299: `_resize` w DeepLab zwraca wejście przy tym samym rozmiarze, osobny commit w F8.5, bez progu 20% z D-147, bo usuwa też NaN z 0·inf. Dopisane do PLAN.md §4 i §6 na polecenie właściciela. |
| D-248 | 2026-12-28 | **F7.17, DINO i CLIP** (D-203, D-219, D-220). DINO zachowuje `temperature` ucznia (0,1) i parę list logitów. Nowe argumenty nazwane to `img_size`, `patch_size` oraz `teacher_temperature` (0,04). `forward` w treningu aktualizuje środek raz z surowych logitów nauczyciela obu widoków globalnych. Po kroku optymalizatora wywołać tylko `update_teacher()`. Funkcja `train.models.vision.dino.dino_loss` przyjmuje wynik przez `*model(views)`. Dla różnych siatek łatek wybrałem pozycje obrotowe (RoPE) w trybie multi-crop (parzysta szerokość głowy), bo ViT ma stałą tablicę pozycji absolutnych. Domyślna głowica ma stałą skalę 1 na prototyp, przy `norm_last=False` uczy skal. Starszy stan DINO ma inną strukturę trzonu i głowicy. CLIP ogranicza logarytm skali przed exp. W CLIPLoss `eps=0` daje standardową entropię krzyżową. |
| D-247 | 2026-12-28 | **Finetuning po F7.16N-C** (Z-292 i Z-293, właściciel przyjął rekomendacje). (1) Nowe zadanie F7.16a (T+N) przed F7.17 naprawia K-982 i K-983. `apply_lora` pomija dopasowane parametry, które nie są macierzą 2D, a model po `add_prompt` dostaje `generate`. `_MaskedPrompt` poza wrapperem zgłasza RuntimeError zamiast cicho pomijać prompt. (2) Docstringi metod opisują zamrożoną głowicę zadania (BitFit, Houlsby i VPT ją uczą), LayerNorm u Houlsby'ego, pozycję 0 w BERT po `add_prompt` i odmrażanie wag bazowych przez `FreezeManager`. (3) Z-293, wariant 1: role czynników LoRA zostają jak w F7.16N (w układzie (wejście, wyjście) zerowy czynnik po stronie wejścia), a docstring `LoRAParameter` je opisuje. Inicjalizacja i wyniki przy tym samym ziarnie bez zmian. Uzupełnienie agenta przy wpisywaniu do planu, właściciel może je zmienić przed F7.16a: `generate` korzysta z `_check_ids` i `_generate`, limit `max_len` obejmuje miejsca promptu, a zmiana poza `train/finetuning/` jest punktem stopu. |
| D-246 | 2026-12-28 | **Pomijanie gradientu zamrożonych wag w F8** (Z-291, właściciel przyjął rekomendację). Zadanie T+N w rdzeniu w szkicu F8, po małym T+N dla rdzenia. Zamrożona waga nie wchodzi do grafu, więc jej gradient się nie liczy. Kontrakt D-126 zostaje: `frozen` jedynym mechanizmem, `requires_grad` bez zmian, ten sam format stanu, `zero_grad` czyści wszystkie gradienty. Gradient wejścia i wcześniejszych uczonych parametrów bez zmian. Uzupełnienie agenta przy wpisywaniu do planu, właściciel może je zmienić przed F8: kierunek przez `Parameter.to_compute()`, a przy zmianach w wielu rodzinach warstw albo w autogradzie zadanie staje się [PLAN]. Testy wymagające gradientu zamrożonej wagi (np. `LossScaler`) zmienia się dopiero po decyzji właściciela. |
| D-245 | 2026-12-28 | **Realizacja D-204, D-243 i D-244 w F7.16N** (`2e267e2`). Usunięte puste eksporty `Head` i `add_head`. W GPT-2 i BERT należy użyć modułu zwróconego przez `add_prompt`, aby maski obejmowały prefiks jeszcze przed wywołaniem embeddingu. W ViT wektory wstawiane po pozycjach za CLS i ewentualnym tokenem destylacji. API i stan Dense bez zmian. |
| D-244 | 2026-12-28 | **Dropout LoRA w `Dense`** (Z-290, właściciel przyjął). F7.16N może zmienić `forward` w `nn/layers/dense.py`, ale tylko dla K-980. Przy aktywnym dropoucie LoRA warstwa przekazuje wejście do gałęzi BA, jak `MultiHeadAttention`. Bez niego zostaje ścieżka z `to_compute()`, a API i stan `Dense` się nie zmieniają. Uzupełnienie agenta przy wpisywaniu do planu, właściciel może je zmienić przed F7.16N: LoRA z `keep_prob < 1` na warstwie z `weight_norm=True` daje `ValueError`, bo norma obejmuje sumę W + (α/r)·BA i osobnej gałęzi nie ma. |
| D-243 | 2026-12-28 | **Interpretacja F7.16 w testach (Codex).** `PromptEmbedding` i `add_prompt` nie mają docstringów. Zgodnie z [Lester i in. 2021, §2](https://arxiv.org/pdf/2104.08691) wspólne P ma kształt (m, d), każdy wiersz dostaje [P, X], a gradient P sumuje się po partii. Pełny wynik (N, m + T, V) to wybór z promptu zadania, zgodny z konkatenacją w kodzie. Prefiks jest widoczny jako niepaddingowe tokeny na pozycjach 0…m−1, wejście przesunięte o m, maska przyczynowa GPT-2 obejmuje całość. Wyrocznia dla GPT-2 i BERT używa dwóch rzeczywistych wierszy tabeli jako P i porównuje z dopisaniem ich ID przed wejściem z paddingiem. MLP ma embedding tokenów. ViT zachowuje klasyfikację (N, K) i CLS na początku, test wymaga wpływu promptu przez uczenie, bez narzucania sposobu rozszerzenia pozycji obrazu. Adapter zachowuje istniejącą równoległą gałąź od x i skrót z wynikiem warstwy. |
| D-242 | 2026-12-27 | **Położenie próbek i ramki w Faster R-CNN** (Z-289, właściciel przyjął w całości). Nowe zadanie F7.15a (T+N) przed F7.16. (1) Środek komórki i leży w (i + 0,5)·krok także w `RoIAlign`, więc położenie próbki to ramka·skala − 0,5 (`aligned=True` w torchvision). Zastępuje konwencję całkowitych środków z F7.15. (2) RPN i etap końcowy odrzucają ramki o zerowym boku także przy `min_box_size=0`. (3) Położenia próbek liczone w precyzji głównej. (4) Ramki przycinane do W i H, jak w YOLO. (5) Docstringi mówią, że trening nie jest zaimplementowany. Zgoda na zmianę oczekiwanych wartości tylko w testach wymienionych w prompcie F7.15a. Wdrożone w F7.15a. |
| D-241 | 2026-12-27 | **Faster R-CNN w F7.15N** (D-203, D-204 i prompt właściciela). RPN zwraca listę tablic propozycji bez atrapy straty. RPN i detektor odrzucają `targets` do F8. `RoIAlign` przyjmuje dodatkowy argument `sampling_ratio=1` zgodnie z F7.15. Dla wartości r uśrednia r×r próbek na kubełek i powiela skrajny piksel poza mapą. Dekoder ogranicza wzrost boków przed exp jak w F7.14a. |
| D-240 | 2026-12-27 | **`YOLOLoss` w AMP i skrajne ramki** (Z-288, właściciel przyjął w całości). Nowe zadanie F7.14a (T+N) przed F7.15. (1) Strata liczy się w precyzji głównej z wyłączonym `autocast`. (2) Logarytm rozmiaru ramki ograniczony z góry do log(1000/16). (3) Strata z ramek nieprzyciętych, przycinanie tylko w `yolo_decode`. Zgoda na inną wartość straty dla ramek wychodzących poza obraz. (4) `build_targets_per_scale` przyjmuje też `Tensor`, a docstring `YOLOLoss` opisuje własną pętlę. `Trainer` bez zmian. (5) NaN w wynikach NMS daje `ValueError`, co rozszerza D-203 pkt 7. Wdrożone w F7.14a. |
| D-237 | 2026-12-27 | **Szybsze `named_parameters()`** (Z-287, właściciel przyjął). Nowe zadanie F7.13c (T+N) po F7.13b, konieczne przed F7.16, które mierzy krok z zamrożonym trzonem. Zmiana zostaje tylko przy zysku co najmniej 20% na samym `parameters()`, bez pamięci podręcznej drzewa i zmiany API. Liczba przejść na partię (3 w `Trainer`) poza zakresem. **Wdrożone w F7.13c** (`c17a62a`), `parameters()` krótsze o 55–60%. |
| D-236 | 2026-12-27 | **Kary aktywacji w AMP i koszt przechodzenia modułów** (Z-286, właściciel przyjął). Nowe zadanie F7.13b (T+N) po F7.13a, konieczne przed F7.18. (1) K-955: kary aktywacji liczone w precyzji głównej. Samo wyłączenie `autocast` nie wystarczy, bo wyjście float16 trzeba najpierw rzutować, a drugi forward `Noise` zostaje w `autocast`. Funkcja `ActivationHook` dostaje wyjście w precyzji głównej i działa bez `autocast`. (2) `Module.named_modules()` przyspieszyć tylko, gdy pomiar da co najmniej 20%, bez pamięci podręcznej drzewa. **Wdrożone w F7.13b** (`df8547a`, `a78ce07`), przejście drzewa krótsze o ok. 60%. |
| D-235 | 2026-12-27 | **Pomiar kary, krok w `no_grad()` i wznowienie `GAN`** (Z-285, właściciel przyjął). F7.13a obejmuje też K-953 i K-954. (1) Pomiar kary nie dokłada kar aktywacji. (2) `GAN.step` w `no_grad()` daje `RuntimeError`, a `standard` bez `fake` `ValueError`. (3) Docstringi mówią, że wartość kary dodana do straty nie uczy D, i pokazują zapis i odczyt całego przebiegu. (4) Bez `GAN.state_dict()`, czyli bez nowego API. |
| D-234 | 2026-12-27 | **Kary aktywacji i `truncation` w GAN** (Z-284, właściciel przyjął). Nowe zadanie F7.13a (T+N) po F7.13N-C, konieczne przed F7.18. (1) `GAN.step` dodaje do straty kary `activity_regularizer` uczonej sieci, a kary drugiej odrzuca, jak `Trainer` (D-135). Zwracane straty są bez kar. (2) `generate` dostaje na końcu podpisu `distribution="normal"`, a dla `truncation` < 1 używa `truncated_normal`. Zgoda na inne próbki przy tym samym ziarnie, tylko dla `truncation` < 1. |
| D-233 | 2026-12-27 | **Domyślne `gamma_gp` w `GAN` zmienione z 10,0 na 0,0** (zmiana API, wykonanie D-204 pkt 3 w F7.13N). Przy stratach innych niż wasserstein kara była po cichu pomijana, więc aktualizacje bez podanego `gamma_gp` są takie same jak przedtem. Przy wasserstein się zmieniają, bo stara kara psuła krok D (K-894, sekcja F7.13N). Dodatnie `gamma_gp` daje `NotImplementedError` przy każdej stracie, z radą użycia `SpectralNorm`, do F8. `G_ema` jest teraz obiektem `ModelEMA` zamiast kopii modułu, a przed pierwszym krokiem None. Nieznany tryb kary daje `ValueError` zamiast kary 0. |
| D-232 | 2026-12-27 | **Test skupisk i zakres t w DDPM** (Z-282 i Z-283, właściciel przyjął obie). Nowe zadanie F7.12a (T+N) przed F7.13, konieczne przed F7.18 i W7. (1) Zgoda na zmianę istniejącego `test_eight_gaussians` i `_TimeMLP`: mocniejszy model, kryteria odległości i kąta od środków, wartość odniesienia z kilku par. (2) `ValueError` dla t poza [0, T) i dla ułamkowego t w publicznych metodach `DiffusionSchedule`. `sample` i `DDPM.forward` pomijają tę kontrolę, bo na GPU to odczyt hosta. Sam dopisek w docstringu odrzucony. (3) `DiffusionSchedule` i `UNetEpsPredictor` eksportowane z `train/models/diffusion`. |
| D-231 | 2026-12-27 | **Docelowy rozmiar w `ops.upsample`** (Z-281, właściciel przyjął). Opcjonalne `size=(H, W)` dla obu trybów, z testami wobec `torch.nn.functional.interpolate`. Uzupełnia D-039: `scale_factor` nadal musi być dodatnią liczbą całkowitą. `size` razem ze `scale_factor` daje `ValueError`, dlatego domyślne `scale_factor` zmieni się z 2 na `None` (bez obu argumentów dalej 2). Wykonanie w szkicu F8, w małym T+N dla rdzenia obok K-764, K-852, K-928 i K-929. Potem `deeplab.py` zastępuje lokalną interpolację jednym wywołaniem. F7 bez zmian. Wdrożone w F8.1 (`aaf9189` i osobny commit dla DeepLab), także dla listy dwóch liczb całkowitych. |
| D-230 | 2026-12-27 | **Stały limit szybkiego zestawu CPU** (Z-280, właściciel przyjął rekomendację). 120 s dla mediany trzech osobnych przebiegów `pytest -n 4 --dist loadfile` na i5-4460, bez innych obciążeń. Pierwszy przebieg w limicie wystarcza, po przekroczeniu dwa kolejne i mediana. Zastępuje limit 150 s z D-229 i pojedynczy przebieg z D-175. Suma czasów testów służy tylko do diagnozy. Podział długich plików odłożony: ocenia go F7.18, jeśli mediana przekroczy limit, po pomiarze bezczynności procesów. Doprecyzowanie właściciela z tego samego dnia: limit mierzą tylko punkty kontrolne i zadania dotyczące czasu testów, bo osobne przebiegi dodałyby każdemu zadaniu 2–6 min. Pozostałe zadania pilnują tylko ok. 3 s na nowe testy i markera `slow` powyżej ok. 2 s. |
| D-229 | 2026-12-27 | **Czas zestawu CPU** (Z-279, właściciel przyjął). Nowe zadanie F7.10d (S): kolekcja bez wykluczonych testów GPU i start bez `torch._dynamo`. Limit z D-175 wynosi do końca tego zadania 150 s zamiast 120 s, potem właściciel ustali stały na podstawie pomiarów. |
| D-228 | 2026-12-27 | **Stare stany po usunięciu nieużywanych warstw** (F7.10b, właściciel przyjął wariant 1). Stan zapisany przed F7.10b zawiera ustawienia warstw, których model nie używał. `Transformer._plan_load` i `DecoderBlock._plan_load` pomijają taki wpis, gdy atrybut to `None`, a wpis nie ma wag. Wpis z wagami jest zgłaszany jako nieoczekiwany klucz, także w BERT i przed pierwszym forwardem. Ogólny odczyt w `module.py` i `base_layer.py` bez zmian. Odrzucone: odczyt starych stanów tylko przez `strict=False` i osobna funkcja konwertująca. |
| D-227 | 2026-12-27 | **Przykład TinyStories** (Z-277, polecenie właściciela). Do szkicu F8 w PLAN.md dochodzi zadanie F: `examples/04_tiny_stories.py`, loader `load_tiny_stories` (TinyStoriesV2 GPT-4 z Hugging Face) i tokenizacja `BPETokenizer` z wzorcem `gpt2`, trening na podzie RTX 4090 najwyżej ok. 30 min. Próg L3 (ocena próbek) ustala właściciel przed treningiem. Rozpisuje je F7.18. Na stronie: próbki na podstronie `transformer` obok próbek M3, slot `transformer.story-samples` eksportowany w W8. |
| D-226 | 2026-12-27 | **Propozycje po F7.10.** Właściciel przyjął Z-272–Z-276 i polecił połączyć sześć małych zadań w większe. Numery F7.10a–F7.10c mają od teraz inny zakres niż w D-224 i D-225: **F7.10a** (N) to wszystkie optymalizacje (dawne F7.10a, Z-272, Z-273), **F7.10b** (T+N) poprawność modeli językowych (dawne F7.10b i F7.10c oraz K-938), **F7.10c** (T+N) K-939 i czas zestawu CPU (Z-275). Każda część ma osobny commit. Z-276: `setup` wolno uruchomić także wtedy, gdy na podzie brakuje pakietu z `pyproject.toml` (AGENTS.md §4.1). Z-170 i Z-176 rozstrzygnięte pomiarami z F7.10. |
| D-225 | 2026-12-27 | **Propozycje po F7.9N-C.** Właściciel przyjął Z-269–Z-271. Z-271 uzupełnia pomiary F7.10a o koszt kopiowania prefiksu w GPT-2 i LLaMA. Z-269 trafia do F7.10b (T+N, wspólna waga BERT, K-935), Z-270 do F7.10c (T+N, walidacja `generate`, K-936 i K-937). F7.10 pozostaje następne. |
| D-224 | 2026-12-27 | **Propozycje po F7.9N** (Z-267, Z-268). Właściciel przyjął rekomendacje. (1) Z-267: nowe małe zadanie F7.10a (N) po F7.10, szybszy krok dekodowania w `Transformer`, wyniki bitowo bez zmian. (2) Z-268: T5 zostaje z odstępstwami opisanymi w docstringu, dopóki nie będą potrzebne gotowe wagi. Zakres zapisany w szkicu F8, bez zadania. |
| D-223 | 2026-12-27 | **Zmiana API modeli językowych** (F7.9N, realizacja D-203 i D-221). (1) `GPT2`, `LLaMA` i `T5` zwracają same logity, a krotkę `(logits, attn, cache)` tylko przy `return_attn=True` albo `use_cache=True`. `BERT` zwraca słownik, logity jednej głowy albo stany ukryte, a z `return_attn=True` krotkę `(wynik, attn, None)`. (2) W `GPT2` i `LLaMA` `return_attn`, `cache` i `use_cache` podaje się tylko po nazwie, bo klasy miały różną kolejność argumentów (wybór agenta). (3) `generate` ma wspólny podpis, domyślnie zachłanny (dawniej top-p 0,9), a `decoder_start_id` w T5 jest na końcu. (4) T + nowe > `max_len` to `ValueError`. (5) Uwaga krzyżowa obok kernela przyczynowego używa zwykłego (K-926), więc starsze zapisy takich modeli się nie wczytają. |
| D-222 | 2026-12-27 | **`BERT` według publikacji** (Q-57, właściciel przyjął rekomendację). Norma po sumie embeddingów i po każdej gałęzi, bez dodatkowej normy końcowej, attention z biasami, tanh w poolerze (Devlin i in. 2019). Brak embeddingu segmentów zostaje i opisuje go docstring. Testy F7.9 już tego wymagają. Realizacja: F7.9N (K-933). |
| D-221 | 2026-12-27 | **Doprecyzowanie `generate` w testach F7.9** (wybory agenta w ramach D-203, właściciel może je zmienić przed F7.9N). (1) Kolejność: temperatura, top-k, normalizacja, top-p. (2) Losuje globalny generator `np.random`, który ustawia `set_seed`, w kolejności kroków, więc pętla wywołań po jednym tokenie daje te same tokeny. (3) Między tokenami strumienia gradienty pozostają włączone dla kodu, który go odbiera. (4) Limit: T + nowe ≤ `max_len` działa, T + nowe ≥ `max_len` + 2 daje `ValueError`. Przypadku `max_len` + 1 testy nie rozstrzygają, bo ostatni token nie wchodzi do modelu. (5) Po `eos` we wszystkich wierszach wynik jest krótszy niż T + `max_new_tokens`. (6) `Embedding` przyjmuje tablicę numerów całkowitych (K-910). |
| D-220 | 2026-12-27 | **Enkoder obrazu w przykładzie CLIP.** Właściciel przyjął Z-265. W F7.17 przy przebudowie `examples/train_clip.py` (K-026) naprawić K-931 i sprawdzić, że dla dwóch obrazów enkoder zwraca oba wektory cech w kolejności wejścia. |
| D-219 | 2026-12-27 | **F7.8, wykonanie D-106, D-107, D-203, D-204 i D-213.** Zoo `VIT_B16` i `DeiT` domyślnie używają biasów attention i łatek, GELU, normy przed gałęzią, bez normy łatek. Bez destylacji zwracają tensor. Z destylacją w treningu zwracają parę, w ewaluacji średnią. `DeiTBase` zachowuje domyślne `distillation=True`. Tylko przy dwóch głowicach zoo podmienia pierwszą warstwę `dist_head` na normę z `cls_head`. Ścieżki stanu zachowane, zestaw parametrów zmieniony przez nowe opcje projekcji i norm. Dwa różne zestawy starych wag norm końcowych nie są równoważne jednej wspólnej normie. `VisionTransformer` nadal zwraca parę. Warianty DeiT przekazują dalsze opcje przez `**kwargs`. Swin w zoo ma bias łatek, warianty domyślnie łatkę 4. Bazowy `SwinTransformer` nadal domyślnie bez biasu łatek. |
| D-218 | 2026-12-27 | **F7.7, wykonanie D-111 i D-203.** `MobileNetV2` zachowuje domyślnie 80% cech, jawne `dropout_keep` nadal oznacza odsetek zachowywany. Wewnętrzny `efficientnet.SEBlock` ma opcjonalny argument nazwany `reduction_channels` (domyślnie szerokość bramki). `MBConv` podaje szerokość sprzed ekspansji. `gamma` ConvNeXt jest wektorem dla optymalizatorów, bez zmiany formatu LayerScale. Nowe kształty SE lub zestawy biasów mogą uniemożliwić ścisły odczyt starych wag EfficientNet, ConvNeXt oraz AlexNet z `use_norm=True`. Błędne konfiguracje etapów, mnożniki szerokości i głębokości, stride bloku i prawdopodobieństwa przeżycia dają `ValueError`. W tych pięciu plikach nie było list jako wartości domyślnych, `depths` i `dims` ConvNeXt były już krotkami. |
| D-217 | 2026-12-27 | **API F7.6** (w ramach D-103). (1) `ceil_mode=False` jest ostatnim argumentem `MaxPool1D`, `MaxPool2D`, `AveragePool1D` i `AveragePool2D`, jak w PyTorch. Przyjmuje tylko `True` i `False`, inne wartości oraz połączenie z `padding="same"` dają `ValueError`. (2) `InceptionV1Block` ma argument wyłącznie słownikowy `kernel_5x5=5`. (3) `GoogLeNet` zmienia wartości domyślne: `norm_layer` to `BatchNorm2D` z `epsilon=1e-3`, a `keep_prob=0.8`. Jawne `norm_layer=BatchNorm2D` daje więc `epsilon=1e-5`. (4) Stan zapisany ze starym GoogLeNet nie pasuje do nowego modelu (inne jądra, brak biasu łodygi). |
| D-216 | 2026-12-27 | **Typ wczytanych gradientów i danych `Tensor`** (Z-264, K-928, K-929, po F7.5a). Właściciel przyjął propozycję zgodnie z rekomendacją. Reguła D-215 (typ i urządzenie celu, tylko „same_kind”, `ValueError` przed zapisem) obejmie też gradienty w `Parameter` i `Tensor` oraz dane `Tensor`. Wdrożenie: małe T+N dla rdzenia w F8, obok K-764 i K-852, albo wcześniejsze T+N lub N, które zmieni `core/tensor/tensor.py`. |
| D-215 | 2026-12-27 | **Typ wczytanych buforów** (Z-263, K-927, po F7.5). Właściciel przyjął propozycję. (1) `Module.load_state_dict` rzutuje wczytaną tablicę na typ istniejącego bufora, jak PyTorch i jak dziś dla parametrów. (2) Rzutowanie tylko „same_kind”, w przeciwnym razie `ValueError` przed zapisem. PyTorch po cichu obcina wartości, a ten wariant wybrał agent, bo zespolone wagi już dziś dają `ValueError`. Właściciel może to zmienić przed F7.5a. (3) CuPy nie ma argumentu `casting` w `astype`, więc sprawdza to `np.can_cast`. (4) Z testów zoo znika `_single_precision`. Wdrożenie: F7.5a przed F7.6. |
| D-214 | 2026-12-27 | **API ResNetu i RegNetu** (F7.5, w ramach D-203). Zmiany publiczne: (1) `ResNet` ma na końcu podpisu `zero_init_residual=False` i `width=64`, a cztery warianty `zero_init_residual=False`. `width` to liczba kanałów łodygi i szerokość bazowa, potrzebna małym modelom w testach. Dla `ResNeXtBlock` etapy dostają `filters` = 4·`width`·2^i, bo ten blok liczy kanały wyjściowe. (2) Nowa klasa `RegNet(depths, widths, group_width, n_classes, pretrained)`, eksportowana jak `ResNet`. `RegNetY16GF` ją konfiguruje, podpis bez zmian. (3) Pomocnicze `RegNetBlock` (teraz na `BaseResBlock`) i `SEBlock` w `regnet.py` mają inne argumenty, nie są eksportowane. (4) Zerowa skala: norma `norm3`, a gdy jej nie ma `norm2`, powstaje już w konstruktorze ze znaną liczbą kanałów i dostaje W = 0. Dlatego jej `repr` pokazuje mapę 1×1. (5) `zero_init_residual=True` z blokiem pre-activation daje `ValueError`: zera za ostatnią normą wchodzą do ReLU i konwolucji, więc gałąź nie dostałaby gradientu. (6) `groups` z innym blokiem niż `ResNeXtBlock` daje `ValueError`. |
| D-213 | 2026-12-27 | **Propozycje po F7.4-C** (Z-260–Z-262, K-922–K-926). Właściciel przyjął rekomendacje. (1) K-922 i K-924 naprawia F7.8. (2) K-923 i K-925 obejmują F7.16 i F7.16N. (3) K-926 i szybsze dekodowanie kernelem przyczynowym obejmują F7.9 i F7.9N. (4) K-926: `DecoderBlock` z kernelem przyczynowym używa w uwadze krzyżowej zwykłego `ScaledDotProductAttention`. Z-262 zostawiała ten wybór otwarty. Z dwóch wariantów agent wybrał ten, bo źródło jest znane w całości, a `ValueError` zabroniłby poprawnej konfiguracji. Właściciel może to zmienić przed F7.9. |
| D-212 | 2026-12-27 | **Opcje Transformera** (F7.4, D-204). Nowe argumenty są wyłącznie słownikowe. Domyślne `bias=False` dla uwagi i łatek, `patch_bias=False` w ViT i Swin, `patch_norm=True` w ViT. Bloki i wyjście obsługują klasę `RMSNorm`. `FeedForward` zachowuje `activation`, a podane `ff_activation` ma pierwszeństwo. Wariant `swiglu` ma trzy macierze bez biasów. Przy połączeniu z `use_output_head=True` pojedyncza dodatkowa Dense używa swish (wybór implementacyjny). Sama norma końcowa (`final_norm`, domyślnie False) wyklucza `use_output_head=True`. `output_bias=True` i `tie_weights=True` dotyczą projekcji słownika. Embeddingi zawsze współdzielą wagi. Z-165 wchodzi zgodnie z poleceniem niezależnie od wyniku pomiaru. |
| D-211 | 2026-12-27 | **Naprawa `ModelEMA`** (Z-258, Z-259, K-918–K-921, po F7.3-C). Właściciel przyjął obie propozycje. (1) `1 - decay` liczy Python i trafia do kernela jako osobny argument. (2) `u` ze `SpectralNorm` jest buforem średniej. (3) Częściowo leniwy model dalej daje `RuntimeError` (D-203 pkt 4), ale komunikat podaje ścieżkę warstwy. Z dwóch wariantów w Z-258 agent wybrał ten, bo pominięcie warstwy dałoby po cichu niepełną średnią. (4) `to()` wewnątrz `average_weights` jest niedozwolone, mówi o tym docstring. (5) Aktualizacja w miejscu na CPU w osobnym commicie, jeśli `compare.py` potwierdzi zysk. Wdrożenie: F7.3a przed F7.4. |
| D-210 | 2026-12-26 | **Walidacja i EMA** (F7.3, rozszerzenie D-124, polecenie właściciela). W `train()` z walidacją zdarzenia `on_validation_start` i `on_validation_end` dostają `epoch` od zera. Starsze callbacki mogą pominąć te metody. Wszystkie procedury końcowe wykonują się także po błędzie, w kolejności z D-124. Samodzielne `evaluate()` nie wywołuje zdarzeń. `ModelEMA` domyślnie używa średnich w walidacji i przywraca wagi treningowe przed `on_epoch_end`. Stan EMA jest osobny, format stanu trenera bez zmian. |
| D-209 | 2026-12-26 | **Metryki masek i `ignore_index` straty** (Z-256, Z-257, K-916, K-917, po F7.2-C). Właściciel przyjął obie propozycje. (1) `IoU` i `DiceCoefficient` przyjmują też piksele jako wiersze (M, C) z etykietami (M,), bo tak podaje je `Trainer` od F7.2. (2) `CrossEntropy` zamienia `ignore_index` na `int` przy tworzeniu, więc strata i `Trainer` widzą tę samą liczbę, a zły typ daje `TypeError` od razu. (3) Reguła z D-208 zostaje: całkowite `axis` i `ignore_index` własnej straty są ustawieniami. Wdrożenie: F7.2a przed F7.3. |
| D-208 | 2026-12-26 | **Średnie epoki w F7.2** (uzgodnione z właścicielem, rozszerzenie zakresu o `utils/bar/bar.py`). Bez `ignore_index` trening zachowuje średnią z partii, a evaluate waży próbkami. Przy całkowitym `ignore_index` liczą się pozycje o innej etykiecie. Pasek przyjmuje opcjonalne `weight=1`. Pusta maska w całej epoce daje NaN dla straty i dokładności. Akumulacja nadal uśrednia gradienty partii. `accuracy` przyjmuje `axis=1, ignore_index=None`. Trainer czyta całkowite ustawienia z loss_fn, dla pozostałych zachowuje domyślne. |
| D-207 | 2026-12-26 | **Scheduler usunięty z listy traci ręczną rejestrację od razu** (Z-255, K-915, po F7.1-C). Właściciel przyjął Z-255. Gdy scheduler usunięty z `scheduler_manager.schedulers` wraca na listę, liczy się jak nowy: `register()` stawia go na końcu ręcznych, a `auto_register_all()` nie czyni go ręcznym. LR nie zależy wtedy od zapisu stanu między usunięciem a dodaniem. Kolejność z D-152, nazwy i format stanu bez zmian. Wdrożenie: osobny commit w F7.2, razem z poprawką docstringów `SchedulerManager` i `Trainer.train`. |
| D-206 | 2026-12-26 | **Głowica-funkcja poza zapisywanym stanem** (Z-254, K-914, po F7.1). Właściciel przyjął Z-254. `AuxiliaryClassifier` pomija w stanie głowicę bez `modules()`, tak jak `loss_fn`, a użytkownik podaje ją ponownie przy wznowieniu. Wtedy `lunarlearn.save()` i `ModelCheckpoint` działają, a wczytanie nie podmienia funkcji. Stan głowic będących modułami bez zmian. Wdrożenie: osobny commit w F7.2. |
| D-205 | 2026-12-26 | **Po F7.0a** właściciel przyjął Z-253: w F8 małe T+N, w którym `load_20newsgroups` czyta teksty z archiwum bez rozpakowywania. Obejmuje zmianę formatu cache, pomiar IMDB i K-913. Polecił też merge `rework` → `main` i push (D-078, D-204 pkt 9). |
| D-204 | 2026-12-26 | **Odpowiedzi i zasady po F6** (punkt kontrolny F6, Q-56, właściciel przyjął wszystkie rekomendacje). (1) Modele językowe zwracają same logity, a krotkę tylko przy `use_cache` albo `return_attn`. (2) `MultiHeadAttention` i klasy, które jej używają, dostają `bias=False`: M3 bez zmian, a ViT, DeiT, BERT i GPT-2 używają True. (3) Kary WGAN-GP i R1 dają `NotImplementedError` do F8 (D-008, K-894), a GAN trenuje ze `SpectralNorm`. Domyślne `gamma_gp` to 0. (4) Faster R-CNN w F7 ma działającą inferencję i `RoIAlign` z gradientem, a trening trafia do F8. (5) Puste `Head` i `add_head` są usuwane. (6) Limit 2 min zestawu CPU zostaje, a długie testy z `tests/scripts` dostają `slow` (F7.0, Z-252). (7) Pod RTX 4090 tylko w F7.10 (ResNet-18, GPT-2, zaległe M2 i M3, pełne `pytest -m gpu`) i F7.18. (8) F7 ma krótki punkt kontrolny w środku fazy (F7.10). (9) Merge proponowany po F7.0a, na osobne polecenie. (10) AGENTS.md §6: suma kontrolna i adres wpisane do kodu są sprawdzone pełnym pobraniem albo oznaczone w STATUS.md jako niesprawdzone (K-887). |
| D-203 | 2026-12-26 | **Kontrakt zoo modeli, `generate`, zamrażania i strat** (punkt kontrolny F6, przyjęte przez właściciela według D-129 i D-141). (1) **Wynik** modelu to surowe logity bez końcowej aktywacji. Segmentacja zwraca (N, K, H, W) w rozmiarze wejścia. (2) **Liczba parametrów** według torchvision albo publikacji, konwolucja przed normą bez biasu, projekcja łatek z biasem, a odstępstwa w docstringu. (3) **Konstruktory:** wartości domyślne z publikacji, `ValueError` zamiast `assert`, bez zmiennych wartości domyślnych, `pretrained=True` dalej zgłasza błąd (D-010). (4) **Modele leniwe:** EMA, DINO, LoRA i BitFit na modelu bez wag dają `RuntimeError` z radą, żeby wykonać jeden forward. Stan wczytuje się do nowego modelu przed pierwszym forwardem. (5) **Zamrażanie** tylko przez `frozen` (D-081, D-126). (6) **`generate`** ma jeden podpis we wszystkich modelach: tokeny int64 (N, T + nowe), z cache tylko nowe tokeny na wejściu, bez grafu gradientu, z powrotem trybu `train`/`eval`, zatrzymaniem na `eos`, kontrolą `max_len`, `temperature`, `top_k` i `top_p`. Losuje na hoście w NumPy, więc CPU i GPU dają te same tokeny, a `stream=True` zwraca generator. (7) **Straty i narzędzia:** strata to skalar, `GAN.step` zwraca liczby bez skali AMP, NMS i cele detekcji liczone są na hoście, a wynik wraca na urządzenie wejścia. NaN w ramkach daje `ValueError`. |
| D-202 | 2026-12-26 | **Mniej zbędnej pracy wokół testów** (właściciel przyjął rekomendację po F6.7S–F6.8N, uzupełnia D-195 i D-197). (1) Zadanie, które zmienia tylko `scripts/`, `tests/scripts/` i dokumenty, kończy `check.py quick tests/scripts --slow` zamiast pełnej kontroli. W F6.7S pełna kontrola zajęła 5,5 z 9 min, a skryptów używają tylko testy z `tests/scripts`. (2) `check.py` podaje na początku ścieżkę Pythona i katalog logów, a odmowa startu nie zostawia pustego katalogu. (3) `mutate.py` i pełna kontrola działają w tle, a agent pracuje dalej. (4) Wiersz „Testy” w §1 zawiera tylko ostatni wynik, starsze są na końcu §1. |
| D-201 | 2026-12-26 | **Wyjątki testowe F6.8N zatwierdzone przez właściciela.** Miniatury offline korzystają z lokalnego podstawienia pobierania w całym test_loaders.py (inne MD5 niż oryginały). Testy integralności zachowują asercje. W test_coincident_centers_direction jawne radius_range=(2,2) zgodne z atrapą przy klatce 17. Test K-874 wymusza trójkąty i crowd_radius=0 w detekcji z zasłonięciem, bo ponowienie może dać prawidłowy pojedynczy piksel na brzegu. Odrzucamy zerowe pole, także przy dwóch równych wierzchołkach. Dodatkowy test chroni prawidłowy trójkąt o małym niezerowym polu. |
| D-200 | 2026-12-26 | **Po F6.8** właściciel przyjął Z-251. W F6.8N komunikaty ImportError w `ImageDataset` i `CSVImageDataset` mają podawać zarówno `pip install pillow`, jak i `pip install "lunarlearn[data]"` (K-059). Pets i VOC pozostają niezależne od Pillow. |

### 4.2. Otwarte pytania do właściciela

Brak.

Rozstrzygnięte: Q-1 → D-007 · Q-2 → D-013 · Q-3 → D-014 · Q-4 → D-015 · Q-5 → D-059 · Q-6 → D-028 · Q-7 → D-031 · Q-8 → D-060 · Q-9 → D-038 · Q-10 → D-041 · Q-11 → D-056 · Q-12 → D-058 ·
Q-13 → D-070 · Q-14 → D-071 · Q-15 → D-072 · Q-16 → D-073 · Q-17 → D-074 · Q-18 → D-075 · Q-19 → D-076 · Q-20 → D-079 · Q-21 → D-085 · Q-22 → D-086 · Q-23 → D-101 · Q-24 → D-102 · Q-25 → D-105 · Q-26 → D-105 · Q-27 → D-108 · Q-28 → D-109 · Q-29 → D-110 · Q-30 → D-111 · Q-31 → D-112 · Q-32 → D-114 · Q-33 → D-116 · Q-34 → D-117 · Q-35 → D-118 · Q-36 → D-120 · Q-37 → D-121 · Q-38 → D-122 · Q-39 → D-123 · Q-40 → D-124 · Q-41 → D-125 ·
Q-42 → D-126 · Q-43 → D-127 · Q-44 → D-128 · Q-45 → D-123 (Z-131) · Q-46 → D-131 (Z-138) · Q-47 → D-134 (Z-156) ·
Q-48 (definicje `ml`), Q-49 (`sample_weight` i `max_features` drzew), Q-50 (`batch_size` rekomendacji) → D-139 · Q-51 (K-656) → D-140 · Q-52 (`pytest-xdist`), Q-53 (termin merge) → D-141 · Q-54 (`x.transpose` z krotką) → D-146 · Q-55 (`Normalizer`, `Binarizer` i `LabelEncoder` wobec D-139) → D-153 · Q-56 (siedem pytań przed F7) → D-204 · Q-57 (architektura `BERT`) → D-222 · Q-58 (plan F8, pod w F8, Z-294–Z-297) → D-249 · Q-59 (F8.7, wariant A) → D-268 · Q-60 (F8.10, wariant A) → D-273.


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
    `SubsetDataset` z `data.dataloader.datasets`. `YOLOLoss.forward` importuje `_decode_logits`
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
- **Wspólne funkcje `ml/base.py` (F5.3N, D-139).** Zwracają surowe tablice bez grafu, które mogą dzielić pamięć z danymi użytkownika, więc do nich nie pisz.
  - `fit`: `X = _check_X(X)`, a z celem `X, y = _check_X_y(X, y)` (y w typie backendu). Klasyfikator: `_check_X_y(X, y, labels=True)`, potem `classes_, codes = _encode_labels(y)`. Predykcja w typie etykiet: `labels = self.classes_[codes]` i `Tensor(labels, dtype=labels.dtype)`.
  - `predict` i `transform`: `_check_fitted(self, self.atrybut_z_fit)`, potem `_check_X(X, self.n_features_)`. Podaj atrybut, który jest tablicą, `Tensor` albo `Parameter`: tylko wtedy `_check_fitted` wykryje model na innym urządzeniu (K-702). Atrybuty przypisuj na końcu `fit`, żeby nieudany `fit` nie zostawił modelu w połowie.
  - Jedno wywołanie `_check_X` albo `_check_X_y` to jeden odczyt hosta. Nie sprawdzaj tych samych danych drugi raz, np. w każdym drzewie zespołu. Średnie kolumn licz przez `_column_mean` (K-700). Inne długie sumy po próbkach w float32 licz na kopii `X.T` po osi 1, bo NumPy sumuje parami tylko wzdłuż ciągłej osi (K-704).
  - `_check_same_length(n, wartości, nazwa)` ma nazwę argumentu do komunikatu, np. „sample_weight” (F5.5). `_whole_numbers` odrzuca też etykiety float o module od 2^63.
  - Świeżo policzony wynik zwracaj przez `Tensor._from_result(wynik)`, a widok albo dane wejściowe przez `Tensor(...)`, które kopiuje.
  - Dane, które model przechowuje (np. sąsiedzi w KNN), skopiuj w `fit`. Drugi `fit` ma dać to samo co nowy obiekt (D-156). Sprawdzają to `check_model_owns_data` i `check_refit`.
  - Kwadraty odległości licz przez `_squared_distances(X, C)` (F5.7N, K-671). Przedtem odejmij od X i C ten sam wektor, zwykle `_column_mean` danych uczących. Gdy kwadraty mogą wyjść poza zakres typu, pomnóż dane przez `_power_of_two(-wykładnik)` z `ml/base.py` (F6.1a): nie zmienia to zaokrągleń, a jest szybsze niż `ldexp` na macierzy. Kolejność sąsiadów i centrów wyznaczaj z kwadratów, bez pierwiastka.
  - Na końcu `fit` sprawdź nowy stan przez `_check_finite_state(self, coef_=w, ...)`, zanim przypiszesz atrybuty (F6.1, D-174). Podawaj surowe tablice z nazwami atrybutów, najważniejszy pierwszy. Jeśli dalsze kroki zgłoszą własny błąd dla inf (`eigh`, `svd`, losowanie z prawdopodobieństwami), sprawdź dane przed nimi.
    Nowy estymator dopisz do tabeli w `tests/ml/test_nonfinite_state.py` albo do `WITHOUT_CHECK` z powodem. Test kompletności tego pilnuje. Rozkład własny w `ml/decomp` licz przez `_eigh`, a nie `xp.linalg.eigh` (K-768).
- **Kontrakt `ml` (F5.3, D-139).** Nową rodzinę dopisz do `REGISTRY` w `tests/ml/contract_checks.py`: klasa jako ścieżka pod `lunarlearn.ml`, zadanie, X, y, argumenty i `methods`. Uruchomi ją `tests/ml/test_base.py`.
  Znany błąd wpisz w pole `xfail` (`{"check_score": "K-658"}`, zawsze `strict`), a sprawdzenie bez sensu dla klasy w `skip` z powodem w komentarzu. W zadaniu N usunięcie wpisu z `xfail` jest usunięciem markera.
  Dane podaj bez remisów i stałych kolumn. Sprawdzenie `vector_X` uczy klasę na samej pierwszej kolumnie. Nowe sprawdzenie dopisz też do `tests/ml/test_contract_checks.py` razem z uszkodzoną klasą.
- **Ważności cech w drzewach (F6.0a).** `_summarize` zwraca trzecią wartość, a `_impurity_decrease` liczy z niej zysk węzła i wykładnik e jednostki 4^e. Tej wartości nie odczytuj na host osobno, trafia do wspólnego odczytu przy wyborze podziału.
  `_raw_importances` są w jednostce 4^`_importance_exponent` drzewa. GradientBoosting dodaje surowe ważności drzew po wyrównaniu tej jednostki, a lasy i AdaBoost uśredniają ważności znormalizowane.
- **Losowość w `data/dataloader` (F6.3, D-173).** Generator podziału bierz z `_random_generator(random_state)` w `utils.py`: lokalny `RandomState` dla liczby, globalny generator NumPy dla `None`. Permutuj `np.arange(n, dtype=np.int64)`, bo `permutation(n)` daje na Windows int32.
  Przypadek nowego zbioru dopisz do `CASES` w `test_datasets.py`, a funkcji `collate_*` do `COLLATE` w `test_collate.py`. Fixture `device` uruchamia go na CPU (float64) i GPU (float32), a `assert_tree` z `checks.py` porównuje strukturę, typy, wartości i urządzenie (F6.4).
- **Zbiory i collate (F6.4N).** Długości wejść sprawdzaj w konstruktorze przez `_check_equal_lengths({nazwa: długość})`, indeks przez `_sample_index`, etykiety one-hot twórz przez `_one_hot`, a sekwencje odtwarzaj przez `_rebuild_sequence`, które zachowuje namedtuple (wszystko w `utils.py`).
  W nowej funkcji `collate_*` składaj pole przez `_stack_field`, a klucze bierz z `_union_keys`. Nie łap wyjątków ze `stack`.
  Zbiór, który umie zwrócić całą partię naraz, ma prywatne `_get_batch(indices)`. Wynik musi być taki sam jak z domyślnego collate i mieć własną pamięć, bo `DataLoader` nie kopiuje go do `Tensor`. Zwróć `None`, gdy podklasa zmienia `__getitem__`.
- **Testy transformacji obrazu (F6.5).** Nową transformację dopisz do `CASES` w `tests/data/augmentation/test_image.py`: argumenty, które zmieniają obraz, i argumenty, które ją wyłączają. Test kompletności tego pilnuje. Transformację bez losowania dopisz też do `FIXED`.
  Fixture `draws` ustawia każde losowanie z `np.random` (`uniform`, `rand`, `random`, `randint`) na wybrany ułamek zakresu, więc oczekiwany obraz wynika z argumentów. Wywołuj je przez `np.random.…`, a nie przez nazwę zaimportowaną z `numpy.random`. `coordinates` z `checks.py` to obraz własnych współrzędnych, a `_marked` partia, która pokazuje udział każdej próbki w mieszance.
- **Testy transformacji szeregów, wierszy, tokenów i tekstu (F6.6).** Nową transformację dopisz do `CASES` albo `TEXT_CASES` w `tests/data/augmentation/test_contract.py`, a inną publiczną funkcję do `OTHERS`. Test kompletności tego pilnuje. Statystyki podane w konstruktorze trzymaj w NumPy, bo urządzenie może się zmienić przed wywołaniem.
- `tests/data`, `tests/data/dataloader`, `tests/data/augmentation` i `tests/train/models` są pakietami (`__init__.py`). Nowy plik testów o nazwie, która już gdzieś jest, musi leżeć w pakiecie, bo inaczej pytest przerywa zbieranie.
- **Metryka, która nie jest liczbą (F6.0a).** Ustaw w klasie `_is_loggable = False`, wtedy `train.metrics.Metric` ją odrzuci.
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
    Op-y proste nie wywołują hooków `condition` w `where` ani `sorted_sequence` w `searchsorted`.
    `gather` i `scatter` wywołują hooki `index`, a wszystkie straty, od F5.1 także `nll_loss`, hooki `target`. Porównania, operacje logiczne i `*_like` nie wywołują hooków.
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
- **Reguła drugiego rzędu dla nowej operacji (F8.10).** Reguła tablicowa `_backward(grad_out)` zostaje bez zmian i liczy zwykły backward. Obok niej podaj w `_record_backward(out, _backward, a, b, rules=…)` reguły na `Tensor`.
  Silnik używa ich tylko z `create_graph=True`. Operacja bez reguły zgłasza wtedy `NotImplementedError` z nazwą `grad_fn`.
  - `rules` to krotka z jedną funkcją `rule(g, y)` na każdy argument, także powtórzony. `g` to gradient wyjścia, `y` to wyjście, a wynik to gradient argumentu jako `Tensor`, policzony operacjami `ops`.
    Gdy reguła potrzebuje argumentów, podaj fabrykę, którą silnik wywoła dopiero w przebiegu z grafem: `rules=lambda a, b: (lambda g, y: _sum_to(g * b, a.shape), lambda g, y: _sum_to(g * a, b.shape))`.
  - Gdy argumenty podlegają broadcastingowi, reguła kończy się `_sum_to(wkład, a.shape)`. Dotyczy to też tablicowych współczynników (K-1017).
  - Operacja liniowa jednego argumentu (redukcja, okno, zmiana kształtu) używa `_linear_rule(g, y, forward)`: backward to Lᵀ, a pochodna gradientu po g to znów L.
  - Węzeł połączony podpinaj przez `_record_fusion(out, _backward, composite, *rodzice)`. `composite` to wersja z prostych operacji, odtwarzana tylko z `create_graph=True` (D-278).
  - Nie przechwytuj `out` ani tablic, których nie trzyma już reguła tablicowa. Wyjście przychodzi jako `y`. Funkcje pomocnicze twórz dopiero w regule, bo koszt w forwardzie płaci każdy trening (K-1014).
  - Sprawdź końce zakresu: pochodna ilorazu dzieli przez kwadrat mianownika, więc zawodzi wcześniej niż sam iloraz (K-1018). W `where` nieużywana gałąź też dostaje gradient, więc jej operandy zastąp stałymi, inaczej powstaje 0 · inf.
  - Testy: `tests/core/test_second_order.py` bierze operacje z `ops_registry.py` i sprawdza je wobec torch i różnic skończonych. Operacja bez reguły musi być na liście `UNSUPPORTED`. Punkty nieróżniczkowalne i krańce dopisz do `test_second_order_edges.py`.
  - Reguły działają bez hooków aktywacji i bez rzutowania AMP. Rekalkulacja w `checkpoint` włącza oba z powrotem.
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
    Osie redukcji oraz `softmax`, `log_softmax` i `renorm` zamieniaj przez `_reduction_axis`, a przesunięcia i osie w `roll`, `flip` i `squeeze` przez `_integers` (F5.1, F5.1a). Jedną oś albo przesunięcie zamieniaj przez `_integer` na początku forwardu, a typ liczb, których nie zamieniasz, sprawdź przez `_check_integers` (F5.1b). Te funkcje odrzucają `True` i `False`, a zamieniające zwracają liczby Pythona, których użytkownik nie zmieni. Liczby powtórzeń i osie jako krotkę zamieniaj przez `_integer_tuple`, a zagnieżdżone szerokości sprawdź przez `_check_widths` (F5.2). Współczynnik, który może być ułamkiem (`ord`, `epsilon`, `alpha`), zamieniaj przez `_own_coefficient` (F5.2, K-686), a jeśli backward czyta go ponownie, podaj też `_tracks_grad(...)`, żeby skopiować tablicę z wymiarami (K-691).
    Inne listy albo tablice szerokości i kształtów kopiuj przez `_own_sequence` (K-650), a indeks lub etykiety, które mogą być tensorem, bierz z `_index_tensor(index, source, tracked)` (K-651).
  - **Optymalizatory (F4.10e, F4.10g).** Bufory stanu zmieniaj w miejscu, a hiperparametry i korekcje trzymaj jako liczby Pythona. Nie zmieniaj w miejscu tablicy gradientu ani nie zapisuj jej w stanie.
  - **Gradienty wielu parametrów (F5.2).** W kodzie treningu bierz moduł z każdego gradientu (`backend.get_array_module(p.grad)`), a nie `backend.xp`, bo model może mieć parametry na CPU i GPU (K-647).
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

Zamknięte wpisy: F0–F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`, F3 w `docs/archive/F3.md`, F4 w `docs/archive/F4.md`, F5 w `docs/archive/F5.md`, F6 w `docs/archive/F6.md`, F7 w `docs/archive/F7.md`.

Format: `K-xxx` — `plik:linia` — objaw — (podejrzana) przyczyna. Jeden wpis na **jedną przyczynę**, nie na test.
Status: `otwarte` / `naprawione (commit)` / `zamrożone`. Nowe wpisy dodawaj na końcu z kolejnym numerem.
Ścieżki względem `lunarlearn/`.

| ID | Status | Miejsce | Opis |
|---|---|---|---|
| K-014 | naprawione w F8.11 (`b4ca1de`) | `nn/regularizers/jacobian.py:62`, `nn/regularizers/hessian_trace.py:67` | Silnik gotowy po F8.10 E3: `autograd.grad` i `backward(create_graph=True)`, także z AMP, `checkpoint` i hookami. Pozostała zmiana starych wywołań w regularyzatorach w F8.11 (`ops.grad`, `backend.BACKWARD_CREATE_GRAPH`). D-008. |
| K-021 | naprawione w F8.13N (`ac0847c`) | `quantization/quantized_model.py:8`, `quantization/quantization.py:24` | `super.__init__()` zamiast `super().__init__()`; niezdefiniowane `model`; `Tensor._activation_hooks` jako globalny hook. |
| K-198 | naprawione w F8.13N (`ac0847c`) | `quantization/utils.py:116` (`quantize_4bit`) | `fake_quantize_4bit` z włączonym gradientem trafia na `ops.argmin(diffs, dim=1)` i zgłasza `TypeError`, ponieważ `argmin` przyjmuje `axis`. Potwierdzone przed i po F1.7dN. W `no_grad()` `fake_quantize_4bit` zwraca wejście bezpośrednio, więc ręczne `_prev` z tej funkcji nie uczestniczy w forwardzie `checkpoint`. |
| K-475 | naprawione w F8.13N (`ac0847c`) | `quantization/utils.py:187–191` (`fake_quantize_4bit`) | K-198 zasłania osobny błąd reguły STE. Reguła zwraca gradient, ale nie dopisuje go do gradientu wejścia. Przed F3.14b silnik wywołałby ją bez wymaganego argumentu. Po F3.14b dostaje argument, ale `_parent_grads` odczytuje wkłady z rodziców. W izolacji oryginalna reguła na krawędzi z jednym rodzicem przy gradiencie 1 pozostawia `x.grad` równe `None` zamiast 1. Do uwzględnienia po odmrożeniu (D-009). |
| K-644 | naprawione w F8.11 (`b4ca1de`) | `nn/regularizers/contractive.py:24` | F4.9c, CPU. Od D-136 pkt 7 `BaseLayer.__call__` przekazuje do `activity_loss` pozostałe argumenty wywołania. Zamrożony `Contractive` (D-008) ma podpis `activity_loss(output, inputs, layer)`, więc na warstwie wywołanej z dodatkowymi argumentami (np. `RNN(2)(x, initial_state=h0)`) zgłasza `TypeError: ... unexpected keyword argument 'initial_state'` zamiast `NotImplementedError` o pochodnych drugiego rzędu. Trening przerywa się w obu przypadkach, różni się tylko komunikat. Bez argumentów działa jak dotąd. Z-161 (przyjęta, wariant (b)): naprawa przy odmrożeniu `Contractive` w F8 (D-008). |
| K-764 | naprawione w F8.1, `77c1a22` (D-177) | `core/tensor/ops.py:1649` (`mean`), `ops.py:3996` (`nll_loss`) | F6.0a-C, CPU i GTX 1060, błąd sprzed F6.0a. Wejście float16 z ponad 65 504 elementami poza `autocast`: gradient jest po cichu równy 0, bo dzielnik (liczba elementów) staje się inf w float16. To samo dają `mean_squared_error`, `binary_cross_entropy` i `cross_entropy`. Wartość straty jest poprawna. W `autocast` te operacje liczą w float32 i gradient jest poprawny, podobnie z `ignore_index`. |
| K-766 | naprawione w F8.4, `0a1fc2f` (cechy X), oraz w F8.4a, `eb75fb6` (y), zob. też K-1000 i K-1001 | `ml/base.py` (`_column_mean`), `preprocessing/scaling.py`, `imputer.py`, `neighbors/base_kneightbors.py` | F6.1, CPU i GTX 1060. Dla cech bliskich końca zakresu float32 (największa 3e37, 60 próbek) suma kolumny jest nieskończona, choć średnia mieści się w zakresie. StandardScaler (`mean_`, `scale_`), Imputer (`statistics_`) i KNN (`mean_`, dane) kończą wtedy `fit` z inf albo NaN bez wyjątku, a MinMaxScaler ma nieskończone `data_range_` od ok. 3e38. Dla cech do 1e36 stan jest skończony. F6.1-C: ta sama przyczyna dotyczy y w drzewach i lasach regresji (y do 2,7e37, 60 próbek): wartość korzenia to NaN, a `RandomForestRegressor.predict` zwraca inf albo NaN dla 2/3 próbek, bo suma po drzewach wychodzi poza zakres. |
| K-767 | naprawione w F8.4, `1e5d55a` | `ml/ensemble/gradient_boosting_regressor.py` (`fit`) | F6.1, CPU i GTX 1060. Rozbieżny trening (np. `learning_rate=1e3`, float32) kończy się `ValueError: y contains NaN, infinity…` z kontroli wejścia kolejnego drzewa. Komunikat obwinia y użytkownika, a winne są reszty i `learning_rate`. Poprzedni model zostaje. `GradientBoostingClassifier` nie ma tego problemu (`learning_rate` od 1e3 do 1e38, CPU i GTX 1060). |
| K-769 | naprawione w F8.4, `7adf2b6` | `train/metrics/utils.py:332` (`_matrix_sqrt`) | F6.1, GTX 1060. Ta sama przyczyna co w K-768, w FID: dla zerowej kowariancji (wszystkie aktywacje jednakowe) po wcześniejszym obliczeniu z NaN pierwiastek macierzy zawiera NaN (39 z 40 prób na sztucznie zapełnionej pamięci). CPU jest poprawne. Shampoo nie ma tego problemu, bo dodaje do macierzy `epsilon` na przekątnej. |
| K-778 | naprawione w F8.4, `1ec7ce7` | `ml/linear/logistic_regression.py` (`_train`), `amp/amp.py` (`unscale_grads`) | F6.1a, GTX 1060, tylko z włączonym mixed precision, starsze niż F6.1a. Wyjątek w środku kroku, np. z `optimizer.step`, omija `amp.update_scale()`, więc `STATE.loss_scaled` zostaje True, a model zostaje w `STATE.unscaled`. Poprzedni model wraca (K-777), ale następny `fit` tego samego obiektu zgłasza `RuntimeError: Gradients for this model were already unscaled`. Nowy obiekt trenuje bez błędu. Wyjątek z konstruktora optymalizatora nie ma tego skutku. |
| K-852 | naprawione w F8.1, `759f0ea` (D-194) | `core/tensor/tensor.py:189` (`Tensor.__init__`) | F6.6b, starsze niż F6.6b. Na GPU próbka zbioru z `to_tensor=True` z danych w obcej kolejności bajtów (np. `>f4` z pliku) daje `ValueError: Unsupported dtype >f4 with big-endian byte-order`. Na CPU i z `to_tensor=False` ten sam zbiór działa, bo domyślny collate zmienia kolejność bajtów przed kopią na GPU. Przyczyna: zbiory wołają `Tensor(x, dtype=x.dtype)`, a `values.astype(">f4")` nie działa w CuPy. `to_device` i `Tensor(x)` bez `dtype` działają. Na CPU taki `Tensor` zostaje w `>f4`. Obejście: `x.astype(x.dtype.newbyteorder("="))`. |
| K-885 | otwarte, źródło zewnętrzne | `data/datasets/datasets.py:202` | 2026-12-26. Titanic, api.openml.org/data/download/16826755/phpMYEkMl i alternatywne adresy OpenML zwracały HTTP 502 w kolejnych próbach. Loader działa przez kopię scikit-learn o zgodnym MD5. |
| K-886 | otwarte, źródło zewnętrzne | `data/datasets/datasets.py:1114,1134` | 2026-12-26. MovieLens 100k i 1m na files.grouplens.org nie przechodzą weryfikacji TLS (unable to get local issuer certificate). Powtórzone dla 100k także poza środowiskiem conda. Loader podaje URL i błąd TLS, działa z poprawnym archiwum w cache. Nie wyłączać weryfikacji certyfikatów. |
| K-913 | naprawione w F8.6 (D-205), commit po `4efc02a` | `data/datasets/datasets.py:660` (`TwentyNewsgroupsDataset`), `:839` (`load_imdb_reviews`) | F7.0a, z lektury kodu. Pliki w klasie idą w kolejności `os.listdir`: na NTFS według nazwy, na ext4 dowolnie. Etykiety są poprawne, ale kolejność próbek i wynik `shuffle` z tym samym ziarnem mogą się różnić między Windows a podem z Linuksem. Naprawa: `sorted(os.listdir(…))` w obu miejscach. Poza zakresem F7.0a. |
| K-928 | naprawione w F8.1, `0908c2b` (D-216) | `core/tensor/parameter.py:174`, `core/tensor/tensor.py:270` | F7.5a, wcześniejszy błąd, drobne. Wczytany gradient zachowuje typ ze stanu: `Dense` w float32 po wczytaniu stanu z float64 ma `W` w float32, a `W.grad` w float64 (sonda na CPU). Zwykła pętla czyści gradient przed następnym backward, więc dotyczy to tylko kroku na wczytanym gradiencie. |
| K-929 | naprawione w F8.1, `0908c2b` (D-216) | `core/tensor/tensor.py:264` (`Tensor._apply_state_dict`) | F7.5a, wcześniejszy błąd, drobne. Bufor typu `Tensor` bez śledzenia gradientu przyjmuje stratne rzutowanie, które D-215 odrzuca dla tablic: 1,7 wczytane do int64 daje po cichu 1, a część urojona znika z ostrzeżeniem NumPy (sonda na CPU). W bibliotece takim buforem jest `u` w `SpectralNorm`, zawsze rzeczywiste. |
| K-984 | otwarte → F9.0 (Z-307) | `tests/scripts/test_dev_tools.py:304–326` | F7.16N-C. `test_mutate_runs_the_default_tests_for_what_the_first_tests_miss` padł raz w `check.py full` (wolne CPU równolegle z GPU): wydruk `mutate.py` bez „detected: 2”, dalsza część obcięta w asercji. Osobno przechodzi 3 razy na 3, w `check.py quick tests/scripts --slow` też. Prawdopodobnie limit czasu kopii pod obciążeniem. Przy następnym wystąpieniu zachować pełny wydruk (katalog `mutate-…` z logu) i sprawdzić wyniki `TIMEOUT`. F8.7a. Druga porażka przy wyborze F7.11, tym razem bez równoległego GPU. Wydruk obcięty, katalog tymczasowy był już usunięty. Brak dowodu na timeout. Od tej pory `check.py` zachowuje katalog po porażce. Powtórka z `-o verbosity_assertions=2` i pełna kontrola przeszły. **F8.7a-C, trzecia porażka, z zachowanym logiem:** to nie limit czasu. Na kopii bez uszkodzeń 3 testy przeszły, ale pytest skończył się kodem 120: `OSError: [Errno 9] Bad file descriptor` w `os.dup2` przy zamykaniu przechwytywania wyjścia (`_pytest/capture.py:532`), więc `mutate.py` zwrócił 2. Wyjście procesu było już zamknięte. `mutate.py` startuje wtedy kilka procesów naraz z wątków. Podejrzenie, niesprawdzone: dziedziczenie uchwytów Windows między nimi. |
| K-994 | naprawione w F8.4, `0ed5222` | `train/trainer.py:603`, `utils/loggers/history.py:69` (`add`) | F7.18. Historia `Trainer` zapisuje `lr=self.optimizer.learning_rate`, czyli tablicę 0-wymiarową, przez referencję, a `add` dopisuje słownik bez kopii. Zmiana w miejscu, np. `opt.learning_rate *= 0.5` w hooku, przepisuje wszystkie wcześniejsze wpisy: odtworzone [0,0125, 0,0125, 0,0125] zamiast [0,1, 0,05, 0,025]. Stąd `lr: 0.0` w historii ResNet-18 z rozgrzewką w F7.10 i F7.18. Schedulery (`setattr`) i skala AMP (liczba) tego problemu nie mają. |
| K-995 | naprawione w F8.4, `6155f5c` | `train/models/detection/faster_rcnn.py:145` (`RoIAlign`) | F7.18, sonda D-203. `RoIAlign` na GPU z ramkami podanymi jako tablica NumPy zgłasza `TypeError` z wnętrza CuPy zamiast przenieść ramki na urządzenie wejścia albo zgłosić czytelny błąd. Ramki CuPy i `Tensor` działają. Reszta detekcji liczy cele na hoście i oddaje wynik na urządzeniu wejścia (D-203). |
| K-996 | naprawione w F8.3, `f2893d3` (D-252) | `core/tensor/parameter.py:248–283` | `to_compute()` klonuje lub rzutuje master z historią także dla `frozen=True`. W efekcie backward liczy gradient zamrożonej wagi i przechodzi przez zamrożony trzon nawet przy stałym wejściu (Z-291, D-246). |
| K-997 | naprawione w F8.4, `90e5bae` | `train/callbacks/gradient_check.py:54,68` | F8.3-C, skutek F8.3 (`f2893d3`). `gradient_check` zwraca `False` dla poprawnego modelu z zamrożoną wagą: pomija tylko `requires_grad=False`, a brak gradientu traktuje jak 0. Przed F8.3 zwracał `True`. |
| K-998 | naprawione w F8.4, `544dc57` | `nn/module.py:561`, `train/freezemanager/freezemanager.py:9` | F8.3-C, drobne. Docstringi `Module.freeze` i `FreezeManager` mówią o niezmienionym śledzeniu gradientu. Po F8.3 bez zmian jest tylko flaga `requires_grad`, a gradient zamrożonych wag nie jest liczony. |
| K-999 | zamknięte (F8.15, D-300), szum próbkowania, nie błąd | `tests/train/models/test_ddpm.py:401` | F8.4, GTX 1060, `0ed5222 + uncommitted changes`, float32, ziarno 7. Energia EMA 0,094649 przekroczyła energię bieżących wag 0,092541. Obie poniżej obu progów bazowych. Dotyczy osobnego porównania na skończonych próbkach, nie przesądza o błędzie EMA. W teście z ziarnem 42 spełnione wszystkie warunki. |
| K-1000 | naprawione w F8.4a, `9867fa6` | `ml/cluster/dbscan.py:173–177` (`_center_and_scale`) | F8.4-C, CPU i GTX 1060, float32. Cechy blisko końca zakresu dają bez wyjątku złe etykiety. Średnia zaokrąglona do wielokrotności potęgi dwójki może wyjść poza zakres: 3e38 / 2^127 = 1,76 zaokrągla się do 2, a 2·2^127 to inf. Druga droga: `X - mean` przepełnia się dla próbki daleko od średniej (−2e38 przy reszcie ok. 2e38), a `frexp(inf)` daje wykładnik 0. |
| K-1001 | naprawione w F8.4a, `9cf1bc8` | `ml/preprocessing/scaling.py:264` (`MinMaxScaler.fit`) | F8.4-C, GTX 1060, float32, starsze niż F8.4. Dla rozpiętości cechy od ok. 8,5e37 `1 / data_range` jest liczbą subnormalną (poniżej 1,18e-38), a GPU zeruje takie liczby. `scale_ = 0`, `transform` zwraca stałą, bez wyjątku, bo 0 jest skończone. CPU poprawne. |
| K-1002 | naprawione w F8.4a, `20804b1` | `ml/linear/logistic_regression.py:139–141` (`fit`) | F8.4-C, GTX 1060, skutek `1ec7ce7`. Przy otwartym kroku AMP użytkownika nowy `_AmpState` nie przejmuje `compute_dtype`, więc `fit` w `autocast(dtype=float32)` liczy w float16. Bez otwartego kroku liczy w float32. |
| K-1003 | naprawione w F8.7, krok 4a, `2437751` (Z-304, D-258) | `core/backend/kernels.py:37–39`, `nn/optim/optimizers/adam.py:29` | F8.7-C, GTX 1060, skutek `fbdf374`, drobne. `optimizer.beta1`, `beta2` albo `epsilon` podmienione na tablicę CuPy innego typu niż wagi: `TypeError: Type is mismatched. b1 float64 float32 T`. Parametry kernela mają typ `T`, a `usable` sprawdza tylko wagi, gradient i momenty. Wersja podstawowa działa. Konstruktor i schedulery ustawiają liczby Pythona, więc dotyczy tylko ręcznego przypisania. |
| K-1004 | naprawione w Z-306 (commit z tym wpisem) | `scripts/check.py` (`selection`), `scripts/affected.py` (`select`) | F8.7a-C. `check.py affected --base HEAD` po commicie, gdy nie ma żadnej różnicy, uruchamia tylko 34 pliki „zawsze” i kończy się `PASSED` z kodem 0, bez ostrzeżenia. Agent, który poda HEAD zamiast commita sprzed zadania, dostaje pozornie poprawną kontrolę końcową. Utrwala to `test_affected_runs[empty markers]` (czyste repo, `--base HEAD`, oczekiwane OK), więc naprawa wymaga zmiany tego testu. |
| K-1005 | naprawione w Z-306 (commit z tym wpisem) | `scripts/affected.py` (`Imports.__init__`, `Graph.connect`) | F8.7a-C, sztuczne repo. Wybór bez ostrzeżenia pomija test, który dociera do modułu przez: rejestr wypełniany przy imporcie sąsiedniego modułu (także `__subclasses__`), `import lunarlearn` albo `import lunarlearn.pkg` i atrybut modułu, którego `__init__.py` nie importuje, nazwę w tekście (`importorskip`, `monkeypatch.setattr`), `pkgutil`, `os.system`, `exec`, czytanie plików źródłowych (`rglob`), publiczną funkcję biblioteki, która dopiero w środku woła funkcję z `import_module`, oraz nazwę w `__init__.py` jednocześnie zaimportowaną i nadpisaną. D-260 wymaga w takich razach kompletu albo grupy „zawsze”. **Dziś żaden test w repo z tego powodu nie wypada.** Testy skanujące pliki leżą wprost w `tests/`, więc działają zawsze. |
| K-1006 | naprawione w Z-306 (commit z tym wpisem) | `scripts/check.py` (`Check.ruff`) | F8.7a-C, drobne. Ruff w `affected` porównuje z HEAD, nie z `--base`. Problem z commita pośredniego daje „0 more than HEAD” i kod 0 (sprawdzone na kopii z zacommitowanym F401). |
| K-1007 | naprawione (F8.9, `4f352f6`) | `train/models/detection/faster_rcnn.py:118,400` | F8.8-C, CPU i GTX 1060, drobne. `model.train()` i `model.rpn.eval()` (np. RPN wyłączone przy dotrenowaniu głowicy): RPN zwraca wtedy samą listę propozycji, a `FasterRCNN.forward` rozpakowuje parę. Objaw: `ValueError: not enough values to unpack` dla jednego obrazu, a dla dwóch mylący błąd `np.concatenate` o liczbie wymiarów. Zamrażanie przez `frozen` (D-203) nie zmienia trybu, więc go to nie dotyczy. Teraz przed liczeniem cech `ValueError` wskazuje `model.rpn.train()` i `frozen`. |
| K-1008 | naprawione (F8.9, `4f352f6`) | `train/models/detection/utils.py:408`, `faster_rcnn.py` (docstring `FasterRCNN`) | F8.8-C, tekst. Komentarz „proposal matching and RCNN losses below are unverified training code” jest nieaktualny od F8.8. Docstring nie mówi, że trening używa 1000 propozycji po NMS, a publikacja 2000. Komentarz usunięto, docstring uzupełniono. |
| K-1009 | naprawione w F8.9a `a034617` (Z-309, D-267) | `core/tensor/utils.py:484–487` (`checkpoint`) | F8.9-C, CPU i GTX 1060, średnie. Segment zwraca krotkę, a żadne wejście nie wymaga gradientu, np. `checkpoint(rnn, x, return_state=True)` na danych (RNN, LSTM, GRU). Objaw: wynik ma `requires_grad=False`, więc wagi segmentu nie dostają gradientu, a kara aktywacji nie trafia na listę. Bez błędu. Przyczyna: `TypeError` zależy tylko od argumentów, a nie od wag i zebranych kar. Brak gradientu wag istniał przed F8.9, ale warstwa z karą zgłaszała wtedy `NotImplementedError`. |
| K-1010 | naprawione w F8.9a (commit z wpisem) (Z-309, D-267) | `core/tensor/utils.py:361` (`_checkpoint_forward`) | F8.9-C, CPU i GTX 1060, drobne. Funkcja `ActivationHook` zwraca liczbę zamiast `Tensor` (np. `0.0`, gdy nie ma czego karać): w segmencie `AttributeError: 'float' object has no attribute 'requires_grad'`, bez `checkpoint` działa. Docstring wymaga `Tensor`, więc wystarczy czytelny błąd albo zamiana liczby na stały `Tensor`. |
| K-1011 | naprawione w F8.7 E, krok 5 (D-270), M2 krótszy o 12,33–14,53% | `nn/layers/_normalization.py:50,68`, `core/backend/kernels.py:84,110` | Redukcje BatchNorm po osiach (0, 2, 3) w wariancie z kernelami wydłużają krok M2 o 31,6–43,3% na RTX 4090. Dwie zgodne serie, oba tryby AMP, tabela w §1. Stop według §5 planu i D-259. Z-310. |
| K-1012 | otwarte → F9.0, przyczyna znana (F8.15): spadek zegarów GTX 1060 po ok. 6 s | `scripts/benchmark.py`, `--models m2 m3` | F8.7-C, GTX 1060, i5-4460. M3 liczony po M2 w tym samym procesie trwa ok. 353 ms (AMP 441 ms), a w osobnym 118 ms (AMP 141 ms), bez kerneli. Z kernelami tak samo. Sam M3 ma podobny czas na `fbdf374` i `82ea9b4`, więc to nie nowa regresja. Przyczyna niezbadana. Zaniża to względny zysk M3 na tej karcie. Na RTX 4090 nie sprawdzano. Z-312. |
| K-1013 | naprawione, F8.7 krok 9a, `e53e637` | `nn/layers/_normalization.py:55`, `core/backend/kernels.py:88` | F8.7-C, GTX 1060, skutek `79ef0e0`. `layer.epsilon` podmieniony na tablicę CuPy: dla float64 przy wagach float32 `TypeError: Type is mismatched. eps`, dla float32 błąd kompilacji kernela (`identifier "eps" is undefined`). `usable` nie sprawdza `epsilon`, a D5 wymaga cichego powrotu. Wersja podstawowa działa. Konstruktor zamienia `epsilon` na `float`, więc dotyczy tylko ręcznego przypisania. Z-313. |
| K-1014 | naprawione (`cfbcc39`) | `core/tensor/ops.py:282,312`, `core/tensor/tensor.py:1089` przed poprawką | Przed naprawą M3 na i5-4460 wobec `1bfc102` zwolnił o 4,1% i 5,0% w kandydacie kroku 4 oraz o 9,4% i 8,4% w kroku 3 (`70e4585`). Samo odroczenie `_linear_rule` zostawiło +7,2% i +6,1%. Krok 4a ograniczył także liczbę obiektów na węzeł. Po sesji 2 M3 na CPU −6,4% i −8,1%, oba `clear`. Pomiary w §1, Z-314 i Z-315. |
| K-1015 | naprawione (`1f2b64b`) | `core/tensor/ops.py:317` (`_linear_rule`) | F8.10-C. Trzeci rząd przez operację liniową po ustawieniu `x.requires_grad = False` między przebiegami: `AttributeError: 'NoneType' object has no attribute 'data'`, a wynik powinien istnieć. Przyczyna: `adjoint` woła regułę tablicową, która sprawdza bieżące `requires_grad` rodzica i nic nie dopisuje. Wartości nigdy nie są po cichu złe. Z-315. |
| K-1016 | naprawione (`1f2b64b`) | `core/autograd.py:32` (`_seed`) | F8.10-C. `grad_outputs=1.0` (liczba Pythona) daje `AttributeError: 'float' object has no attribute 'shape'` zamiast czytelnego błędu. Kontrakt dopuszcza tablicę albo `Tensor`. Z-315. |
| K-1017 | naprawione (F8.10 krok 8a, D-276) | `core/tensor/ops.py:3950` (reguła w `_elu_impl`) | F8.10-C, CPU i GTX 1060, skutek `1417006`. Tablicowe `alpha`, które rozszerza wejście: `a` (2, 1) i `alpha` (1, 3). Z `create_graph=True` gradient ma kształt (2, 3) zamiast (2, 1), także w `.grad` po `backward`. Bez błędu, a optymalizator dostaje zły gradient. Bez `create_graph` wynik jest poprawny. Przyczyna: reguła tablicowa w `_unary_op` sumuje osie przez `unbroadcast`, a reguła na `Tensor` nie. Reguła `focal` z tablicowym `gamma` ma ten sam brak, ale osie sumuje dopiero następny węzeł, więc gradient wejścia jest poprawny. `alpha` skalarne bez zmian. |
| K-1018 | naprawione (F8.10 krok 8a, D-276) | `core/tensor/ops.py:4637` (reguła w `_focal_impl`) | F8.10-C. Druga pochodna `focal` to NaN dla pewnych, poprawnych predykcji, także przy domyślnym `gamma=2`. Float32: logity 52–103 na CPU i 44–87 na GTX 1060. Float64: 373–744. Dla `gamma` < 1 także powyżej. Pierwsza pochodna jest skończona. Granica to 0, a jeden taki element psuje cały gradient wag. Przyczyna: `ratio = bce / q` ma pochodną z q² w mianowniku, a q² schodzi do zera wcześniej niż q. Osłona działa tylko dla q == 0. Dla `gamma` < 1 dochodzi nieskończona pochodna q^gamma w zerze. Torch na tym samym wzorze też daje NaN dla części tych logitów. |
| K-1019 | naprawione, F8.7 krok 16a (D-279) | `nn/activations/activations.py` (`_gelu_impl`) | F8.7-C, GTX 1060, skutek `a1449f9`. W AMP domknięcie `replay` trzymało tensor po rzutowaniu. Dla 64×128×512 graf zajmował 16 MiB przy wyniku 8 MiB. Teraz pamięta tylko flagę typu. Test w osobnej puli CuPy potwierdza zużycie poniżej 12 MiB. Z-317. |
| K-1020 | otwarte → F9.0 (Z-307) | `tests/core/backend/test_config.py:501` | F8.10 E3, GTX 1060. `test_cupy_without_a_visible_device[gpu]` padł raz w kopii `mutate.py --gpu` z uszkodzeniem w `checkpoint`, którego ten test nie używa. Proces potomny zakończył się błędem, a w asercji było widać tylko ostrzeżenie CuPy o ścieżce CUDA. Pełnego wydruku brak, bo `mutate.py` usunął kopię. Osobno i w pięciu pełnych kontrolach tej sesji przechodzi. Może mieć wspólną przyczynę z K-984 (Z-307), bez dowodu. Skutek: w `mutate.py` taki błąd wygląda jak wykrycie, więc sprawdzaj, który test padł. |
| K-1021 | naprawione (F8.10 krok 12b, D-281) | `core/tensor/utils.py:550,580,598` | F8.10-C E3, CPU i GTX 1060, float64, `16480d7 (clean)`. Dla x=1 segment liczy h=x², rejestruje na h hook g→g² i zwraca y=h². Dla L=y² pierwszy gradient wynosi 32. Gradient tego wyniku po x z hookiem nadal podpiętym wynosi 73760 w PyTorch (także `checkpoint(use_reentrant=False)`) i LunarLearn bez segmentu, a 40992 w LunarLearn z segmentem. Jedna ścieżka drugiego przebiegu korzysta z zachowanego h, druga ponownie wywołuje segment przez y. Hook dostaje 64 i 128 osobno, więc zamiast 32+2·192² wychodzi 32+2·(64²+128²). To samo dotyczy dwóch pochodnych w jednej funkcji: dla d(y²)/dx + dy/dx druga pochodna wynosi 86568 bez segmentu i w torch, a 41512 z segmentem (CPU, `4dae977`). Z-318. |
| K-1022 | naprawione (F8.10 krok 12c, D-281) | `amp/amp.py:215,234,262,291` | F8.10-C E3, GTX 1060, `16480d7 (clean)`. AMP, S=65536, `x=[[0.1]]`, Dense(1) z W=4 zamrożonym i trenowanym b=0. L=Dense(tanh(x)).sum()/2. Gradient S·L po x z grafem i kara mean(unscale(g)²) dają inf. Po `scale_loss(L + kara).backward()` gradient b jest skończony (32768), bo kara nie zależy od b. Wbrew docstringowi `step_if_ready` wykonuje SGD(0,1), b zmienia się na −0,05, a `update_scale` zostawia 65536. Skaler sprawdza tylko końcowe gradienty trenowanych parametrów. Z-319. |
| K-1023 | naprawione (F8.10 krok 12a, D-281) | `core/tensor/utils.py:374,534,539,599`, `core/tensor/tensor.py:1128` | F8.10-C E3, CPU i GTX 1060, `16480d7 (clean)`. Segment wywołuje Dense(1, bias=False) z Activity L2 na x=2, odrzuca jego wyjście i zwraca y=x². Waga W wpływa tylko na karę. `grad(y, (x, W))` zwraca (4, None) mimo domyślnego `allow_unused=False` i wywołuje hook na y. Oba tryby `create_graph`. Wspólny węzeł ma sumę zależności wszystkich wyjść. Informacja, które wejścia należą do y, ginie przed walidacją. Z-318. |
| K-1024 | naprawione (F8.10 krok 12a, D-281) | `core/tensor/utils.py:594`, `core/tensor/tensor.py:974` | F8.10-C E3, CPU i GTX 1060, `16480d7 (clean)`. Segment zwraca x²+h, h=w² ma hook gradientu zapisujący wywołanie. `grad(y, x)` uruchamia ten hook raz, chociaż h nie leży na wybranej drodze. Bez segmentu i z segmentem przy `create_graph=True` zero wywołań. Tablicowy przebieg wywołuje `_replay(grad_out)` bez `needed`, więc filtruje dopiero po wewnętrznych hookach. Z-318. |
| K-1025 | naprawione w F8.10 krok 12d (D-282) | `core/tensor/utils.py:383,387` (`_live_replay`, `_prev`) | F8.10-C E3a, CPU i GTX 1060, float64, `ae323af (clean)`, skutek `22ffb8a` (w `ff905c8` poprawnie). Odmrożenie wejścia przy żywej pochodnej segmentu po cichu gubi jego gradient. x=2, w=3, segment liczy h=w² i y=x²h. `w.requires_grad=False`, `dx=grad(y, x, create_graph=True)`, `w.requires_grad=True`, `y.backward(retain_graph=True)`: `w.grad` to `None`, a bez segmentu 24. `autograd.grad(y, w)` zgłasza „An input was not used”. Przyczyna: powtórzenie wykonane przy zamrożonym w traktuje h jako stałą, a segment używa go dalej, dopóki żyje `dx`. Nie dotyczy `Parameter.frozen`, bo ta zmiana między forwardem a powtórzeniem daje `RuntimeError` (znane, F8.3-C). Z-320. |
| K-1026 | naprawione w F8.10 krok 12d (D-282) | `core/tensor/utils.py:628`, `core/tensor/tensor.py:125` (`_external_inputs`) | F8.10-C E3a, CPU, istniało przed sesją 3a. Gradient z grafem liczony wewnątrz segmentu: pod `enabled_grad()` y=checkpoint(b³, a), g=grad(y, a, create_graph=True), segment zwraca y+g. Forward działa, a backward zgłasza mylące „used different differentiable inputs”. Bez segmentu i w torch (`use_reentrant=False`) wynik to 20, a gradient 24. Węzły wewnętrznego powtórzenia należą do innego zakresu, więc `_external_inputs` uznaje je za wejścia z zewnątrz. Z `create_graph=False` działa. Z-320. |
| K-1027 | naprawione w F8.10 krok 12e (`7eb2315`, D-283) | `core/tensor/utils.py:637` (`boundary` w `_replay`), `:383` (`_live_replay`) | F8.10-C E3b, CPU i GTX 1060, float64, `25c5717 (clean)`, tak samo w `ff905c8`. Pochodna segmentu zbudowana przy zamrożonym wejściu po cichu gubi jego gradient po odmrożeniu. x=2, w=3, segment liczy h=w² i y=x²h. `w.requires_grad=False`, `dx=grad(y, x, create_graph=True)`, `w.requires_grad=True`, `dx.backward()`: `w.grad` to `None`, a bez segmentu i w torch 24 (4xw). Dla straty dx²+y wynik to 24 zamiast 1752. Przyczyna: powtórzenie przy zamrożonym w liczy h jako stałą, a zwykły graf powstał przed zamrożeniem i zna drogę h → w. Gdy operacja używa w bezpośrednio (y=x²w), wyniki są równe. Nie dotyczy wejścia zamrożonego już w forwardzie. |
| K-1028 | naprawione w F8.11 (`b4ca1de`) | `nn/regularizers/hessian_trace.py:42–81,124` | F8.11, CPU i GTX 1060. `HessianTrace` nie liczy śladu. (‖g(θ+εv)‖² − ‖g(θ−εv)‖²)/2ε to pochodna ‖g‖² wzdłuż v, czyli 2gᵀHv. Jej wartość oczekiwana to 0, a nie tr H. Estymator Hutchinsona to vᵀHv. Dziś błąd zasłania wcześniejszy `AttributeError`: `Parameter` nie ma `dtype` (linia 38), więc klasa nigdy nie działała. |
| K-1029 | naprawione w F8.11 (`b4ca1de`) | `nn/regularizers/jacobian.py:30,43–50`, `hessian_trace.py` (odziedziczone `loss`) | F8.11, CPU. Ciche zero zamiast kary, jak w K-398. `Jacobian` zwraca 0, gdy model nie ma `last_input` i `last_output` albo wejście nie wymaga gradientu, a żadna klasa w bibliotece tych pól nie ustawia. `Jacobian` i `HessianTrace` w sumie kar (`L2() + Jacobian()`) albo jako `layer.regularizer` też dają 0, bo `loss(param)` zwraca zero. |
| K-1030 | naprawione w F8.11 (`b4ca1de`) | `nn/regularizers/jacobian.py:53–66` | F8.11, CPU i GTX 1060, z odczytu kodu i testu na prototypie. Z `num_samples=k` suma po k z D wyjść nie jest mnożona przez D/k, więc kara ma wartość oczekiwaną k/D wzoru z docstringu. Wyjście inne niż (N, D), np. (N, C, H, W), daje `ValueError` przy rozpakowaniu kształtu. `num_samples=0` nie jest odrzucane. |
| K-1031 | naprawione w F8.11 (`b4ca1de`) | `nn/regularizers/hessian_trace.py:26–31,38,48` | F8.11, CPU. Dodatkowy forward `HessianTrace` zbierałby kary aktywacji drugi raz w tym samym kroku. Ślad obejmowałby parametry z `frozen`. Konstruktor nie woła `super().__init__()`, więc stan nie ma `combine_mode`. `probes=0` nie jest odrzucane. |
| K-1032 | naprawione w F8.11b (D-286) | `nn/regularizers/sharpness_aware.py:33–60`, `train/trainer.py:542` | Sonda przy przyjęciu Z-323, CPU, float64, `447f0db (clean)`. `SharpnessAware` w `Trainer` nie zmienia wag. Kara powstaje przed `backward`, gdy `p.grad` to `None`, więc wynosi 0. Przy akumulacji 2 partii druga daje stałą z gradientu poprzedniej partii (23,3 i 76,5 dla lam = 100). W obu przypadkach wagi po epoce są bitowo takie jak z lam = 0, także z `detach=False`, bo `.grad` to tablica bez grafu. F8.11b potwierdza też, że w sumie i w warstwie odziedziczone `loss(param)` daje zero. |
| K-1033 | naprawione w F8.11b (`f009648`, Z-322) | `train/trainer.py:542`, `nn/regularizers/composite.py:30–47` | `Trainer` podaje tylko model, więc bez hooków `Jacobian` nie dostaje śledzonego wejścia i predykcji, a `HessianTrace` partii i straty. Suma woła `loss(param)` także dla tych kar. CPU i GTX 1060, testy F8.11b. |
| K-1034 | naprawione w F8.11b (`f009648`, Z-322, K-1029) | `nn/regularizers/base_regularizer.py:326–345` | Bez globalnej kary `Trainer` pomija lokalną karę wymagającą partii, także w sumie. Sprawdzanie ról odrzuca tylko kary aktywacji. CPU, `test_batch_penalty_as_local_regularizer_is_an_error`. |
| K-1035 | naprawione w F8.11c (`786787c`, D-288) | `train/trainer.py:579–582`, `nn/regularizers/composite.py:50–62` | F8.11b-C, CPU, `67c310a (clean)`. Sama kara partii jako globalna (`Jacobian`, `HessianTrace`, `SharpnessAware`) po cichu pomija kary z `layer.regularizer` i `param.regularizer`. Wagi po treningu z `layer.regularizer = L2(0.1)` są bitowo takie jak bez niej. Suma dwóch kar partii, np. `Jacobian() + SharpnessAware()`, te same kary liczy, bo `CompositeRegularizer.batch_loss` przechodzi po wagach. `MaxNorm` na warstwie działa po kroku także przy samej karze partii (`_project_model`), więc zachowanie zależy od rodzaju kary. Docstring opisuje to tylko dla `Jacobian` (`combine_mode`). Przed F8.11b te klasy też pomijały kary warstw. |
| K-1036 | naprawione w F8.11c (`53791df`, D-288) | `nn/regularizers/base_regularizer.py:361–370` | F8.11b-C, CPU, `67c310a (clean)`, pozostałość K-643 (D-136 pkt 5). Kara aktywacji (`Activity`, `Noise`, `FisherLogit`, `Contractive`, `ActivationHook`) w złym miejscu nadal przechodzi po cichu: w sumie `layer.regularizer = L2() + Activity()` bez kary globalnej oraz jako `regularizer` warstwy bez wag i kontenera. `_check_penalty_roles` sprawdza ją przez `isinstance` tylko u właścicieli wag, a kary partii sprawdza już we wszystkich modułach i w sumach. |
| K-1037 | naprawione w F8.11c (`53791df`, D-288) | `train/trainer.py:31–33`, `nn/regularizers/information_bottleneck.py:46` | F8.11b-C, CPU, `67c310a (clean)`. Dwa nieczytelne błędy. `Jacobian` z partią, w której X jest krotką, zgłasza `AttributeError: 'tuple' object has no attribute 'dtype'`. Bez kary taki model się uczy, choć docstring `Trainer` opisuje jeden tensor. `InformationBottleneck` jako `layer.regularizer` obok globalnego L2 zgłasza `TypeError: loss() missing 1 required positional argument`. |
| K-1038 | naprawione w F8.11d (`ec72bca`, D-289) | `nn/regularizers/information_bottleneck.py` (`_model_loss`) | F8.11c, CPU, `46288f6 + uncommitted changes`. Ten sam wzorzec co K-1035, dla kary utajonej. Samo globalne `InformationBottleneck` po cichu pomija kary z `layer.regularizer` i `param.regularizer`, bo jego `_model_loss` zwraca tylko KL. Sonda: mu = logvar = 0, L2(1.0) na `Dense(2)`, `InformationBottleneck(1.0)(net)` daje 0,0, a `CompositeRegularizer([InformationBottleneck(1.0)])(net)` 0,697. Poza zakresem F8.11c, którego prompt zostawia globalne działanie tej kary bez zmian. |
| K-1039 | naprawione w F8.11e (`986235e`, D-290) | `nn/module.py` (`_named_state_items`, `_StateLoad`) | F8.11d, CPU, `2b462b0 + uncommitted changes`, drobne. Tensor przypisany w `forward` jako atrybut modelu, np. `self.mu` i `self.logvar`, których wymaga `InformationBottleneck`, trafia do `state_dict` jak bufor. Sonda z `self.mu = Dense(2)(x)`: wczytanie do nowego modelu przed pierwszym forward daje `KeyError: Unexpected keys: ['mu']`, a do modelu po partii innego rozmiaru `ValueError: Cannot load 'mu.data': expected shape (2, 2), got (1, 2)`. Obejście dla pierwszego przypadku: `self.mu = self.logvar = None` w `__init__`. PyTorch nie zapisuje zwykłych tensorów. |
| K-1040 | naprawione w F8.12b (D-292, po `bc3f2ec`) | `nn/gans/utils.py:92–95` (`_input_gradient`) | F8.12-C, GTX 1060, biblioteka z `74bc2cd`, drobne. Z AMP i domyślnym skalerem `GAN.step` zwraca `d_loss = inf`, choć strata jest skończona: Wasserstein, MLP, N = 64, 35 ze 120 kroków dla R1 i tyle samo dla WGAN-GP, bez kary 0. Przyczyna: kara skaluje sumę ocen, więc ziarno pochodnej w float16 to S, a nie S/N jak w średniej stracie, i przy S = 65536 zawsze się przepełnia. Trening nie psuje się: krok jest pomijany, S maleje, wagi są skończone, a liczba wykonanych kroków D (85/120) jest taka sama bez kary. Docstring `step` nie wspomina o `inf`. |
| K-1041 | świadome ograniczenie, opisane w docstringu `autograd.grad` (D-293) | `nn/layers/_normalization.py:8` (`_normalization_rules`), `core/tensor/ops.py:309` (`_composite_rule`) | F8.10-C, CPU i GTX 1060, `63c9370`, drobne. Liść z podany wprost do RMSNorm lub LayerNorm i zamrożony tylko na czas pierwszej pochodnej po wagach: `z.requires_grad=False`, `g=grad(y, W, create_graph=True)`, `z.requires_grad=True`. Wynik g nie zna drogi do z, więc strata g²+y po cichu dostaje tylko część gradientu z. Przyczyna: reguła liczy statystyki od nowa, gdy z jest stałą, a ta sama normalizacja złożona z operacji elementarnych pamięta je z forwardu. Torch: `F.layer_norm` ma to samo ograniczenie, `F.rms_norm` nie. Gdy z jest wynikiem operacji, gradient jest poprawny. Tak samo zachowuje się prywatne `_swiglu` z kernelem przy bramce będącej liściem, ale `FeedForward` nigdy jej tak nie podaje. |
| K-1042 | naprawione w F8.13N (`ac0847c`) | `quantization/utils.py:166` | Jest tylko fake quantization NF4. Brakuje 8-bitowej funkcji afinicznej ze skalą, punktem zerowym i maską STE. Kontrakt testów w §1 F8.13. |
| K-1043 | naprawione w F8.13N (`ac0847c`) | `quantization/utils.py:23` | Dopełnienie przez append z zerem Pythona promuje nieparzyste indeksy do int64. Dla [15, 2, 7] bajty 242 i 112 zajmują 16 bajtów zamiast 2 na CPU i GPU. |
| K-1044 | naprawione w F8.13N (`ac0847c`) | `quantization/utils.py:68` | Tensor(q_data) bez dtype przepisuje bajty FP8 do domyślnego typu zmiennoprzecinkowego. Skale tracą format uint8. |
| K-1045 | naprawione w F8.13N (`ac0847c`) | `quantization/utils.py:50–64` | Dla liczb subnormalnych E4M3FN kod zeruje wartości poniżej jednego kroku i przesuwa mantysę w złą stronę. Dla 0,75 · 2⁻⁹ najbliższy kod to 1, dla 3 · 2⁻⁹ to 3. |
| K-1046 | naprawione w F8.13N (`ac0847c`) | `quantization/utils.py:66,87` | CuPy nie kompiluje funkcji skalarnych przekazanych do vectorize. Kodowanie zatrzymuje się na abs, dekodowanie bajtów uint8 na int(b). Blokuje obie ścieżki NF4 na GPU. |
| K-1047 | naprawione w F8.13N (`ac0847c`) | `quantization/quantized_model.py:12` | Łańcuch przypisań próbuje zapisać element typu dict. Po poprawce super() konstruktor zgłasza TypeError nawet z quantize=False. |
| K-1048 | naprawione w F8.13N (`ac0847c`) | `quantization/quantized_model.py:24–25,34–36` | Niespójny zapis i odczyt wag. quantize_4bit zwraca trójkę z kształtem, zapis oczekuje pary, odczyt trójki i wywołuje nieistniejące name_parameters. |
| K-1049 | naprawione w F8.13N (`ac0847c`) | `quantization/quantized_model.py:19–21` | Kluczem cache jest tylko nazwa. Po load_state_dict lub kroku SGD model pomija ponowną kwantyzację zmienionych danych. |
| K-1050 | naprawione w F8.13N (`ac0847c`) | `quantization/quantized_model.py:33–36` | Nadpisanie param.master wynikiem dekwantyzacji pod no_grad odcina gradient i usuwa pełne wagi potrzebne do kroku SGD. |
| K-1051 | naprawione w F8.13a (`9fa8cb2`) | `quantization/quantization.py:18–27`, `core/tensor/utils.py:577–578` (`checkpoint`) | F8.13-C, CPU i GTX 1060, `540bbd7 (clean)`. `checkpoint` odtwarza przy backward ustawienia backendu i AMP, ale nie kontekst kwantyzacji. `QuantizedModel(CheckpointBlock(net))` liczy forward z NF4, a powtórzenie z pełnymi wagami. Strata jest ta sama, gradienty różnią się o 6–28% bez błędu ani ostrzeżenia. Odwrotnie tak samo: zwykły forward i backward wewnątrz `quantization_autocast` kwantyzuje powtórzenie. Backward wewnątrz tego samego kontekstu daje poprawny wynik (obejście). Propozycja Z-330. |
| K-1052 | naprawione w F8.14a (`e4d27b5`) | `nn/transformer/feedforward.py:80–84`, `train/callbacks/model_ema.py:34–38` | `ModelEMA` z `LLaMA` (każdy `FeedForward` ze `swiglu`) na GPU zgłasza przy pierwszym `update` `RuntimeError: ModelEMA found an uninitialized layer at ...feedforward.activation`. Potwierdzone w F8.14 na RTX 4090 (`Trainer`, AMP) i na GTX 1060 po jednym forwardzie, także bez AMP. Na CPU działa. | Złączony SwiGLU z F8.7 (`_swiglu`) liczy aktywację sam i nigdy nie wywołuje `self.activation`, więc warstwa `Activation` zostaje `_awaiting_initialization()`, a `ModelEMA._arrays` odrzuca model z niezainicjowaną warstwą. Warstwa nie ma parametrów. Propozycja: Z-331. F8.14 użyło GPT2. |

Dodatkowo ruff zgłasza 13× F841 (nieużywane zmienne, stan F3.27) — część może ukrywać błędy (np. policzona wartość, której potem nie użyto). Przejrzeć przy testach danego modułu.

---

## 7. Backlog nowych funkcji (z `TODO.txt`)

Przydział po F7.18 (D-249, Z-297):
- **F8:** Bidirectional RNN (F8.2, D-176) · pomijanie gradientu zamrożonych parametrów (F8.3, D-246) · własne kernele CUDA (F8.7, D-026) · pochodne 2. rzędu (F8.10, K-014) · kwantyzacja, odmrożenie (F8.13).
- **F9 (rozpisana w F8.15, D-300):** `autograd.gradcheck` zamiast `GradientChecker` (F9.2) · DropConnect i Crop2D (F9.3) · ConvLSTM 1D i 3D (F9.4) · hook po forward zamiast compute hooks (F9.5) · interpretowalność (F9.6) · łańcuchy Markowa i HMM (F9.7, F9.8) · VAE (F9.9) · gotowe wagi ResNet-18 i GPT-2 (F9.10, F9.11) · zapis dla TensorBoard (F9.12) · `epsilon` → `eps` (F9.1).
- **V2 (po F10, bez zadań, D-262):** reinforcement learning i algorytmy genetyczne jako nowe pakiety obok `nn` i `ml` · profilowanie i debugowanie, w tym hooki backward na `Module` · trening rozproszony (DDP).
- **Skreślone:** optymalizacja `zero_grad()`, bo `Tensor.zero_grad` już ustawia `None` (D-300).
- **Zrobione wcześniej:** `ops.expand_dims` (K-013, F1) · zapis/odczyt modelu (F4) · FreezeManager w trainerze (F4) · Inception Score (`train/metrics/inception_score.py`) · remapowanie etykiet w ML (`_encode_labels`) · CNN-LSTM 2D (`ConvLSTM`, `ConvLSTMClassifier`, F7.17).

---

## 8. Propozycje zmian planu (`Z-xxx`)

Zamknięte wpisy: F0–F1 w `docs/archive/F0-F1.md`, F2 w `docs/archive/F2.md`, F3 w `docs/archive/F3.md`, F4 w `docs/archive/F4.md`, F5 w `docs/archive/F5.md`, F6 w `docs/archive/F6.md`, F7 w `docs/archive/F7.md`.
Ostatni numer: Z-333.

Agent dopisuje tu każdą sugestię zmiany planu z raportu (AGENTS.md §7), zamiast zostawiać ją tylko
w rozmowie, która zniknie po zamknięciu czatu. **Agent nie zmienia sam `docs/PLAN.md`** (poza zadaniem R
lub gdy prompt wprost każe). Otwarte propozycje rozpatruje punkt kontrolny R albo właściciel wcześniej —
propozycje oznaczone **pilne** (dotyczą następnego zadania) właściciel rozstrzyga przed kolejnym zadaniem.

Statusy: `otwarta` · `pilna` · `przyjęta → <co zmieniono w PLAN.md / AGENTS.md>` · `odrzucona — <powód>`.

| ID | Data | Zgłosił (zadanie, agent) | Propozycja i uzasadnienie | Status |
|---|---|---|---|---|
| Z-157 | 2026-12-22 | F4.9N, Claude Code | W przeglądzie F4.9N-C (pkt 1 i 3 promptu, docs/archive/F4.md) rozstrzygnąć K-637 i K-638, potem krótkie T+N. K-638: `LRFinder._sweep` odrzuca kary przed forwardem i dodaje ich sumę do straty przed `scale_loss`, jak `Trainer` (jedna linia w każdym miejscu). K-637, warianty: (a) `BaseLayer` zgłasza `NotImplementedError`, gdy kara aktywacji miałaby powstać w przebiegu `checkpoint` bez gradientu (`backend._CHECKPOINT_NO_GRAD`), i pomija rekalkulację; (b) pełna obsługa: rekalkulacja dodaje karę do gradientu zamiast do listy, co wymaga zmiany `checkpoint` (decyzja architektoniczna). Rekomendacja (a) teraz, (b) w F8 razem z D-008. F4.9N-C potwierdza oba błędy i rekomenduje (a) w T+N przed F4.11. Zachować działanie kary na samym bloku, w eval i w jawnym no_grad. W LRFinder dodać sumę przed `_check_loss` i skalowaniem, sprawdzić też przerwanie przeglądu. | przyjęta, wariant (a) (właściciel, 2026-12-22) → D-136 pkt 1–2; PLAN.md: zadanie F4.9a (T+N, K-637, K-638) z opcjonalnym przeglądem F4.9a-C, tabela F4, zależności, lista K i D w F4.11, wariant (b) w szkicu F8 z D-008, zrealizowana w F4.9a; F7.18: wariant (b) → F8.9, zrealizowany |
| Z-161 | 2026-12-22 | F4.9c, Claude Code | K-644: dopisać `*args, **kwargs` do `Contractive.activity_loss` (jedna linia, moduł zamrożony do F8, D-008), żeby na warstwach z dodatkowymi argumentami zgłaszał swój `NotImplementedError`. Warianty: (a) wyjątek od zamrożenia w małym zadaniu N przed F4.11 albo przy punkcie kontrolnym, (b) zostawić do F8, gdzie `Contractive` i tak dostanie nową implementację. Rekomendacja (b), chyba że F4.11 i tak dotyka zamrożonych modułów. | przyjęta, wariant (b) (właściciel, 2026-12-22): `Contractive` zostaje zamrożony, K-644 naprawić przy odmrożeniu w F8; PLAN.md: K-644 w szkicu F8; F7.18: F8.11 |
| Z-162 | 2026-12-22 | F4.10, Claude Code | Dla F4.11 (punkt „kolejność optymalizacji w F8”). Kolejność optymalizacji dla F8 według zmierzonego udziału czasu (RTX 4090, kroki M2 30,6 ms i M3 30,3 ms bez AMP). (1) K-645: sumy z rozproszeniem pod AMP w typie mastera; M3 z AMP −13 ms (47 → ok. 34 ms). Mała zmiana w `ops`/`amp`, nie kernel, więc proponuję T+N przed F8 (np. F4.12 albo pierwsze zadanie F8), bo AMP dziś spowalnia trening. (2) K-646: jedna kontrola skończoności na urządzeniu zamiast 2–3 synchronizacji na parametr; M3 101–151 → 1–2 kopie na krok. (3) im2col/col2im: indeksy buforowane dla (kształt, kernel, krok, dylatacja), a `col2im` jako suma po kH·kW przesunięciach zamiast `add.at` po indeksach każdego elementu (albo kernel CUDA z D-026); M2: 14,9 z 20 ms kerneli, w tym 12,5 ms arytmetyki indeksów, i 5,2 ms hosta. (4) Adam łączony (jeden `ElementwiseKernel` na parametr albo wiele tensorów naraz): dziś 21 kerneli i ok. 88 µs na parametr, M3 4,8 ms hosta, M2 2,1 ms. (5) LayerNorm/BatchNorm łączone (`ReductionKernel`): M3 5,7 ms hosta i 536 kerneli, M2 5,8 ms i 516. (6) Attention: rotary, maska przyczynowa i reshape z buforowaniem (M3 6,9 ms hosta, 612 kerneli). (7) Rzutowania AMP: wagi w float16 raz na krok zamiast przy każdym użyciu (M3 980 `astype`/`to_compute` na krok). (8) CPU: GELU bez `x ** 3` (forward 9× dłuższy od backwardu). (9) D-126 (pomijanie gradientu zamrożonych wag): M1–M3 nie mają zamrożonych parametrów, więc na końcu, tylko dla fine-tuningu. Pomiar po każdym kroku: `scripts/benchmark.py` (te same kształty, `--profile`, `nsys`). | przyjęta → D-137; PLAN.md: zadanie F4.10a (T+N, K-645) z F4.10a-C przed F4.11 w tabeli F4 i §6, kolejność pkt 2–9 w szkicu F8, uwaga z pomiaru w [PLAN] kerneli CUDA, F4.11 z K-645 i D-137 |
| Z-170 | 2026-12-23 | F4.10d, Claude Code | im2col i col2im uruchamiają na GPU jeden kernel na przesunięcie jądra (ok. 7 µs hosta), więc duże jądra na małych obrazach są wolniejsze niż przed F4.10d (jądro 11 na 1×3×32×32: im2col 0,184 → 0,840 ms). im2col można zrobić jedną kopią z widoku krokowego (`sliding_window_view`, potem `transpose` i `ascontiguousarray`). Zmierzone na RTX 4090, wycinki / jeden widok: jądro 11 na 1×3×32×32 0,833 / 0,072 ms, jądro 7 na 32×16×32×32 0,318 / 0,175 ms, ale kształty M2 z jądrem 3 są wolniejsze: 0,130 / 0,191, 0,069 / 0,120, 0,067 / 0,093 ms. col2im tak się nie da, bo okna się nakładają. Proponuję wrócić do tego przy [PLAN] kerneli CUDA w F8 (jeden kernel na całe im2col i col2im) albo gdy zoo modeli (F7) użyje jąder od ok. 7×7. | przyjęta (właściciel, 2026-12-23) → szkic F8 w PLAN.md ([PLAN] kerneli CUDA) i uwaga w szkicu F7; F6.9: F7.10 (pomiar); F7.10: zmierzone, łodyga 7×7 poniżej 1% kroku, zostaje tylko dla [PLAN] kerneli CUDA w F8, a konwolucje grupowe obejmuje Z-272; F7.18: F8.7 (D-249). W F8.7 wdrożono col2im, im2col pozostał w przykładzie według D9. |
| Z-180 | 2026-12-24 | F4.10g, Claude Code | Odczyty hosta z warunków na normach w `LAMB` (`w_norm > 0 and u_norm > 0`) i `AdaNorm` (`0 < norm < ema_norm`), osobno dla każdego parametru. Na RTX 4090 przy 200 parametrach to ok. 6,6 z 26 ms i 6,5 z 24 ms, czyli ok. 27% kroku. Można policzyć współczynnik na urządzeniu (`xp.where`) bez odczytu. Zysk będzie mniejszy niż 27%, bo dochodzi kilka małych kerneli. W modelach M1–M3 żaden z tych optymalizatorów nie jest używany. Rekomendacja: odłożyć do F8, razem z innymi optymalizacjami GPU. | przyjęta zgodnie z rekomendacją (właściciel, 2026-12-24) → szkic F8 w PLAN.md; F7.18: F8.5. F8.5: wycofana po pomiarze |
| Z-184 | 2026-12-24 | F4.11, Claude Code | Dalsze optymalizacje GPU po pomiarze F4.11. [PLAN] kerneli CUDA zaczyna od kroku Adama jako jednego kernela (optymalizator to ok. 14% kroku M2 i 16% M3), potem LayerNorm i BatchNorm, a im2col i col2im tylko dla dużych jąder. ReLU i softmax jako przykłady dydaktyczne. D-126 najpierw zmierzyć w F7 przy finetuningu, bo M1–M3 nie mają zamrożonych wag. | przyjęta (właściciel, 2026-12-24, F4.11) → szkice F7 i F8; F6.9: F7.16N (pomiar D-126) i F8; F7.18: zakres rozstrzygnięty → F8.7 (D-249). Zrealizowana w F8.7, końcowa tabela w §1, sesja 6. |
| Z-211 | 2026-12-25 | F5.6N, Claude Code | Drzewo z `sample_weight` jest na GTX 1060 o ok. 1/3 wolniejsze na węzeł niż bez wag (300×10, 1,93 → 2,67 ms), bo liczy sumy wag dla każdej cechy. Dotyczy lasów i AdaBoostClassifier. Do sprawdzenia: dołączyć wagi jako dodatkowy wiersz celów, żeby jedno sortowanie i jedna suma skumulowana liczyły S i W razem. Niesprawdzone. Rekomendacja: dopisać do szkicu F8 razem z innymi optymalizacjami. Niepilna. | przyjęta zgodnie z rekomendacją (właściciel, 2026-12-25) → szkic F8 (D-164); F7.18: F8.5. F8.5: wycofana po pomiarze |
| Z-218 | 2026-12-25 | F5.8N-C, Claude Code | k-means++ na GPU czyta hosta dwa razy na centrum. Losowanie przez sumę skumulowaną (`cumsum` i `searchsorted`) nie czyta go wcale: `fit` dla k = 50, 20 kroków, GTX 1060 115 → 82 ms, CPU bez zmian (30–32 → 28 ms). Na CPU daje te same losowania (332 przypadki z tymi samymi etykietami), ale na GPU inne przy tym samym ziarnie, więc zgodnie z AGENTS.md §6.1a wymaga decyzji. Rekomendacja: dopisać do szkicu F8 obok Z-211. Niepilna. | przyjęta zgodnie z rekomendacją (właściciel, 2026-12-25) → szkic F8 (D-171); F7.18: F8.5. F8.5: wdrożona |
| Z-226 | 2026-12-25 | F6.0a-C, Claude Code | K-764: dzielić gradient przez liczbę elementów w float32, gdy wejście jest w float16 (`mean` i `nll_loss`). To zmiana w `core/`, a biblioteka używa float16 tylko w `autocast`, gdzie wynik jest poprawny. Rekomendacja: małe N w F8, przed optymalizacjami `core/`. Niepilna. | przyjęta (właściciel, 2026-12-25, D-177) → szkic F8, wdrożona w F8.1 |
| Z-227 | 2026-12-25 | F6.0a-C, Claude Code | `DBSCAN` liczy (C²).sum od nowa w każdym bloku, choć C się nie zmienia. Policzone raz i podane do `_squared_distances` (nowy argument opcjonalny w `ml/base.py`) skraca `fit` na CPU: 8000×2 873 → 787 ms, 8000×20 629 → 537 ms, 4000×100 437 → 289 ms. GTX 1060 bez zmian, etykiety w tych trzech próbach te same. Próg 20% z D-147 przekracza tylko przy wielu cechach. Rekomendacja: szkic F8, obok Z-211 i Z-218. Niepilna. | przyjęta (właściciel, 2026-12-25, D-177) → szkic F8; F7.18: F8.5. F8.5: wdrożona zgodnie z D-177 |
| Z-228 | 2026-12-25 | F6.1, Claude Code | Małe zadanie T+N dla K-766, K-767 i K-769. K-766: `_column_mean` liczyć tak, żeby suma nie wychodziła poza zakres, a w StandardScaler, Imputer, MinMaxScaler i KNN użyć `_check_finite_state`. K-767: GradientBoosting sprawdza reszty i wskazuje `learning_rate`. K-769: przenieść `_eigh` z `ml/decomp/utils.py` do miejsca wspólnego i użyć w FID. Wszystkie trzy dotyczą skrajnych danych. Rekomendacja: jedno małe zadanie po F6 albo szkic F8. Niepilna. | przyjęta (właściciel, 2026-12-25, D-178) → szkic F8, znane w F6.1-C; F7.18: F8.4. Wdrożone w zakresie F8.4 (§1) |
| Z-230 | 2026-12-25 | F6.1a, Claude Code | **K-778:** w `except` w `LogisticRegression.fit` zakończyć przerwany krok przez `amp.update_scale()`, jak zaleca docstring tej funkcji, i dodać test z optymalizatorem, który zgłasza wyjątek w `step` pod AMP. Trzeba sprawdzić, czy nie zamyka to kroku AMP użytkownika, w którym wywołano `fit`. Rekomendacja: dołączyć do małego zadania `ml` z D-178 w F8. Niepilna. | przyjęta (właściciel, 2026-12-25, D-180) → szkic F8; F7.18: F8.4. Wdrożone w zakresie F8.4 (§1) |
| Z-245 | 2026-12-26 | F6.6b, Claude Code | Niepilna. **K-852:** w `Tensor` zamieniać obcą kolejność bajtów w `dtype` na natywną. Dotyczy rdzenia, więc poza zakresem F6.6b. Rekomendacja: dołączyć do najbliższego zadania N, które i tak zmienia rdzeń, albo zostawić, bo komunikat jest jasny, a obejście to jedna linia. | przyjęta (właściciel, 2026-12-26, D-194) → szkic F8, razem z K-764, wdrożona w F8.1 |
| Z-253 | 2026-12-26 | F7.0a, Claude Code | Niepilna. `load_20newsgroups` mógłby czytać teksty prosto z archiwum zamiast rozpakowywać 18 846 plików: dekompresja trwa 1,3 s, a pierwsze wywołanie z rozpakowaniem ok. 130 s. To samo może dotyczyć IMDB (50 000 plików), czego nie zmierzono. Zmienia format cache i `TwentyNewsgroupsDataset`, które czyta pliki z katalogu, więc wymaga decyzji. Przy okazji K-913 (stała kolejność plików). Rekomendacja: małe T+N w F8. | przyjęta (właściciel, 2026-12-26, D-205) → szkic F8; F7.18: F8.6, wykonana dla obu loaderów |
| Z-264 | 2026-12-27 | F7.5a, Claude Code | Niepilna, nie blokuje F7.6. **K-928 i K-929:** w `Parameter` i `Tensor` rzutować wczytany gradient na typ wagi i odrzucać stratne rzutowanie danych tą samą regułą „same_kind” co bufory. Zmiana w `core/`, niesprawdzona. Rekomendacja: dołączyć do najbliższego N w rdzeniu (szkic F8, obok K-764 i K-852). | przyjęta (właściciel, 2026-12-27, D-216) → szkic F8, razem z K-764 i K-852, wdrożona w F8.1 |
| Z-268 | 2026-12-27 | F7.9N, Claude Code | Niepilna. **T5 według publikacji:** względne pozycje w kubełkach, ReLU, RMSNorm, norma końcowa obu stosów, głowa bez dodatkowej Dense i `d_kv` niezależne od d_model (T5-3B i 11B). Dziś są to opisane odstępstwa. Wymaga zmian w `MultiHeadAttention`. Rekomendacja: zostawić, dopóki nie będą potrzebne gotowe wagi T5. | odrzucona (właściciel, 2027-01-01, D-300 pkt 3) — bez gotowych wag T5 zmiana `MultiHeadAttention` nic nie daje |
| Z-277 | 2026-12-27 | F7.10, Claude Code | **Przykład, który pisze spójne zdania.** Próbki GPT-2 z F7.10 mają poprawne słowa i układ dialogu, ale zdania bez sensu, co przy 0,8 mln parametrów, znakach i Tiny Shakespeare jest oczekiwane. TinyStories z tokenami BPE i modelem kilku milionów parametrów daje według publikacji spójne historie. | przyjęta (właściciel, 2026-12-27, D-227) → szkic F8; F7.18: F8.14 |
| Z-278 | 2026-12-27 | F7.10a, Claude Code | Niepilna. **Pamięć konwolucji grupowych.** Po F7.10a `reshape` w `ConvND.forward` kopiuje kolumny im2col, a graf trzyma obie kopie. Pojedyncza warstwa depthwise 7×7 potrzebuje 190 MB zamiast 76 MB, choć całe modele (ConvNeXt-T, MobileNetV2, ResNeXt-50) zużywają mniej niż przedtem. Jeden węzeł łączący im2col z podziałem na grupy usunąłby kopię i trochę czasu. Rekomendacja: zrobić, gdy zabraknie pamięci przy obrazach 224×224, inaczej zostawić prostszy kod. | wdrożona w F8.7 E, krok 7, `360c9a3` (D-249) |
| Z-281 | 2026-12-27 | F7.11, Codex | **Docelowy rozmiar w `ops.upsample`.** Dziś jeden całkowity mnożnik obu osi nie wystarcza do powiększenia np. 3×4 → 7×9. Proponuję opcjonalne `size=(H, W)` z testami wyniku i gradientów wobec `torch.nn.functional.interpolate` na CPU i GPU, także dla wymiaru 1. Wtedy `segmentation/deeplab.py` może zastąpić lokalną interpolację po osiach jednym wywołaniem. | przyjęta (właściciel, 2026-12-27, D-231) → szkic F8 (małe T+N dla rdzenia), wdrożona w F8.1 |
| Z-291 | 2026-12-28 | F7.16N, Codex | Niepilna. Włączyć do F8 pomijanie gradientów zamrożonych wag przy zachowaniu D-126. Pomiar w §1 pokazuje skrócenie kroku GPT-2 z LoRA o 18–22% i ResNet-18 z uczoną głowicą o 44–59%. Sprawdzić gradienty wejścia i wcześniejszych warstw, aliasy oraz odmrażanie. | przyjęta (właściciel, 2026-12-28) → szkic F8 (D-246); F7.18: F8.3. Wdrożone w F8.3 (D-252). |
| Z-294 | 2026-12-28 | F7.18, Claude Code | Niepilna. **Procesor hosta poda w wynikach.** Pod z F7.18 ma AMD EPYC 7352 (2,3 GHz), a wcześniejsze Ryzen 9 7950X, więc kroki zależne od hosta (M3, M2) trwają 2,2–2,5× dłużej przy tej samej karcie. A/B na jednym podzie wykluczyło regresję. `remote_gpu.py check` ma wypisywać model procesora i `nproc`, a STATUS.md podawać je przy każdym czasie z GPU. | przyjęta (właściciel, 2026-12-28, D-249) → wdrożona w F8.0 |
| Z-295 | 2026-12-28 | F7.18, Claude Code | Niepilna. **Linia bazowa energii w teście L3 DDPM.** `test_eight_gaussians` liczy linię bazową z pięciu par po 512 punktów. Na GPU ziarno 2026 daje wyjątkowo niską linię bazową i energia EMA 0,131 przekracza próg 0,114, choć skupiska są poprawne, a 9 innych przebiegów przechodzi. Uśrednić linię bazową po większej próbie. To zmiana istniejącego testu. | przyjęta (właściciel, 2026-12-28, D-249) → F8.4. Wdrożone w zakresie F8.4 (§1) |
| Z-296 | 2026-12-28 | F7.18, Claude Code | Niepilna. **Marker `slow` zamiast podziału plików.** Mediana zestawu CPU 122,85 s przy limicie 120 s. Sonda bezczynności pokazała 3,2–5,6 s bezczynności każdego procesu na końcu, więc podział długich plików nic nie da. Ok. 15 testów trwa ponad 1,5 s, razem ok. 10 s na wyniku. Oznaczyć je `slow`, zostawiając w szybkim zestawie co najmniej jeden przypadek każdego testu. | przyjęta (właściciel, 2026-12-28, D-249) → wdrożona w F8.0 |
| Z-298 | 2026-12-28 | F8.1-C, Claude Code | Niepilna. **Docstring `nearest` w `ops.upsample`.** Dodać zdanie, że indeks floor(i·n/m) jest liczony dokładnie, a `F.interpolate` liczy go w float32 i dla niektórych par różni się o jeden piksel (pierwsza para 14 → 46). Bez zmiany kodu. Do najbliższego zadania, które zmienia `core/tensor/ops.py` (F8.3). | przyjęta (właściciel, 2026-12-28, D-250) → wdrożona w F8.3 |
| Z-299 | 2026-12-28 | F8.1-C, Claude Code | Niepilna. **`_resize` w DeepLab bez interpolacji przy tym samym rozmiarze.** `deeplab.py:16` woła `ops.upsample` także, gdy rozmiar się nie zmienia (`DeepLabV3Plus` z `depth=2`). Wrócić do `return x` w tym przypadku: mniej pracy i brak NaN z 0·inf. Do F8.5 (optymalizacje poza rdzeniem). | przyjęta (właściciel, 2026-12-28, D-250) → F8.5. F8.5: wdrożona zgodnie z D-250 |
| Z-300 | 2026-12-29 | F8.3-C, Claude Code | **pilna** (dotyczy F8.4). **`gradient_check` z zamrożonymi wagami.** Dodać K-997 i K-998 do F8.4. Naprawa K-997: pomijać też `param.frozen`, tak jak parametry z `requires_grad=False`. Test: model z zamrożoną warstwą daje `True`, a błędny gradient uczonej warstwy dalej `False`. K-998 to dwa docstringi. | przyjęta (właściciel, 2026-12-29, D-253) → F8.4. Wdrożone w zakresie F8.4 (§1) |
| Z-301 | 2026-12-29 | F8.4, Codex | **Skrajne cele regresji z K-766.** Osobne T+N dla `ml/tree/decision_tree_regressor.py:70–77` i `ml/ensemble/random_forest_regressor.py:144–147`. Sprawdzić sumy ważone oraz średnią predykcji drzew wobec float64. PLAN F8.4 obejmował cechy X. | zrealizowana w F8.4a (D-255) |
| Z-302 | 2026-12-29 | F8.4, Codex | **K-999.** Przy kolejnym badaniu DDPM porównać EMA z bieżącymi wagami na kilku wspólnych próbach szumu, żeby ocenić rozrzut różnicy. Zachować obecne asercje do decyzji właściciela. | zrealizowana w F8.15: EMA średnio lepsza na 8 z 8 ziaren, warunek testu zostaje (D-300) |
| Z-303 | 2026-12-29 | F8.4-C, Claude Code | **K-1000, K-1001 i K-1002** jako jedno małe T+N, najlepiej razem z Z-301. K-1000: liczyć w `_center_and_scale` od razu w jednostce g (`ldexp(X, -e) - rint(ldexp(mean, -e))`), z zapasem na odejmowanie i kontrolą skończoności. K-1001: w `transform` dzielić przez `data_range_` albo zgłosić `ValueError`, gdy `scale_` wychodzi 0. K-1002: przepisać `compute_dtype` do nowego stanu. Przy okazji dwie poprawki tekstu z „Przegląd F8.4-C”. Nie dotyczy F8.5. | zrealizowana w F8.4a (D-255) |
| Z-304 | 2026-12-29 | F8.7-C, Claude Code | **Dwie małe poprawki kernela Adama** jako krótki pierwszy krok sesji 2, osobny commit. (1) Skala LR jako osobny argument kernela (`lr * lr_scale` w środku), bez mnożenia na GPU w `_get_lr`: przy `lr_scale` różnym od 1 krok 50×16k na GTX 1060 trwa 4,12 zamiast 2,10 ms. Dotyczy np. mniejszego LR dla niższych warstw. (2) K-1003: `float(...)` dla `beta1`, `beta2` i `epsilon` albo wersja podstawowa, gdy są tablicami. | przyjęta (właściciel, 2026-12-29, D-258) → wdrożona w F8.7, krok 4a, `2437751` |
| Z-305 | 2026-12-29 | F8.7a, Codex | **Zmniejszyć koszt stały przed ponowną oceną D-260.** Zmierzyć osobno koszt startu podprocesów w testach importów i narzędzi. Sprawdzić grupowanie prób o identycznym środowisku z zachowaniem izolacji, wszystkich asercji i wykrywania mutacji. Powtórzyć mapę i pomiar na tych samych 14 zadaniach. | odrzucona (właściciel, 2027-01-01, D-300) — zestaw CPU mieści się w limicie (114,60 s) |
| Z-306 | 2026-12-29 | F8.7a-C, Claude Code | **pilna** (przed F8.8, pierwszym zadaniem z `affected`). **Domknąć ciche przypadki `check.py affected`**, jedno małe S (tylko `scripts/` i `tests/scripts/`, D-202). (1) K-1004: brak różnicy wobec `--base` to kod 2 z podpowiedzią, żeby podać commit sprzed zadania; za zgodą właściciela zmienić `test_affected_runs[empty markers]`. (2) K-1005: teksty zaczynające się od `lunarlearn.` i łańcuchy atrybutów traktować jak importy, `pkgutil`, `os.system`, `exec` i `rglob` jak ładowanie dynamiczne, a import nazwy z pakietu wiązać też z modułami, które jego `__init__.py` importuje dla rejestru. Po zmianie sprawdzić, czy wybór nie urósł. (3) K-1006: Ruff wobec `--base`. (4) Dopisać w D-195 „zmienione przez D-263” i wyjątek `tests/scripts/` w opisie F8.7a w PLAN.md §4. | przyjęta (właściciel, 2026-12-29, D-264) → zrobione |
| Z-307 | 2026-12-29 | F8.7a-C, Claude Code | **K-984 z nowym dowodem.** W osobnym małym S odtworzyć kod 120 (wiele równoległych startów `run_logged` z wątków) i dopiero po potwierdzeniu przyczyny poprawić `scripts/devtools.py`, np. blokadą wokół `Popen`. Nie zwiększać limitów czasu, bo to nie one zawodzą. | przyjęta (właściciel, 2027-01-01, D-300) → F9.0, commit 3 |
| Z-308 | 2026-12-29 | F8.8-C, Claude Code | **K-1007 i K-1008** jako dopisek do najbliższego zadania w `train/models/` albo jedno małe T+N. K-1007: gdy `rpn.training` różni się od `model.training`, zgłosić czytelny `ValueError` albo liczyć straty RPN według trybu całego modelu. K-1008: usunąć komentarz i dopisać odstępstwo do docstringu. Nie blokuje F8.9. | przyjęta (właściciel, 2026-12-29, D-266) → F8.9, zrealizowana (`4f352f6`) |
| Z-309 | 2026-12-30 | F8.9-C, Claude Code | **K-1009 i K-1010** jako jedno małe T+N w `core/tensor/utils.py`, najlepiej przed F8.10 E, które zmienia ten sam kod. K-1009: `TypeError` dla wyniku innego niż `Tensor`, także gdy zebrano kary albo tensory w wyniku zależą od wag. K-1010: kara niebędąca `Tensor` jako stały `Tensor` w `BaseLayer.__call__` albo `TypeError` z nazwą warstwy. Nie blokuje F8.10 P. | przyjęta (właściciel, 2026-12-30, D-267), zrealizowana w F8.9a |
| Z-310 | 2026-12-30 | F8.7 E, Codex | **pilna** (K-1011). W rewizji P ograniczyć kandydata do redukcji po ostatniej osi, zachować podstawowy BatchNorm w obu kierunkach i powtórzyć A/B. Doprecyzować agregację zysków D9 po kształtach LayerNorm i moment sprawdzania progu stopu dla całego kroku względem odrzucania kandydatów. | wdrożona w F8.7, krok 5 (D-268, Q-59, D-270) |
| Z-311 | 2026-12-30 | F8.7-C, Claude Code | **pilna** (rewizja F8.7 P, krok 5). Gradient wejścia w kandydacie `_normalize_grad_kernel` dla grupy z jedną wartością wynosi do 7,9e-5 zamiast 0 w float32, czyli ponad tolerancję planu (atol 1e-5). Prawdopodobna przyczyna (niesprawdzona): kompilator łączy `grad * scale - avg` w FMA, a resztę zaokrąglenia mnoży `inv_std` ≈ 316. Dla `n == 1` użyć wersji podstawowej i dopisać test z losowymi wartościami dla takiej grupy. Obecny przypadek `singleton` tego nie wykrył. | wdrożona w F8.7, krok 5 (D-269, D-270) |
| Z-312 | 2026-12-30 | F8.7-C, Claude Code | **K-1012.** W A/B na GTX 1060 uruchamiać każdy model i tryb AMP w osobnym procesie (zapis w prompcie F8.7-C). Przyczynę zbadać w osobnym małym S albo w F8.15. | przyjęta (D-269), przyczyna ustalona w F8.15 → poprawka `benchmark.py` w F9.0 (D-300) |
| Z-313 | 2026-12-30 | F8.7-C, Claude Code | **K-1013 na początku sesji 4 F8.7**, mały osobny commit. Gdy `epsilon` jest tablicą, `_affine_normalize` wybiera wersję podstawową, jak Adam po K-1003. Test GPU dla float32 i float64 wobec wersji podstawowej. Przy okazji ujednolicić nazwę kernela `lunar_col2im` z pozostałymi (`lunarlearn_…`). | przyjęta (właściciel, 2026-12-30, D-272) → wdrożona w F8.7, krok 9a, `e53e637` |
| Z-314 | 2026-12-30 | F8.10 E, Codex | **K-1014, rewizja P przed wznowieniem kroku 4**. Osobno zmierzyć M3 po krokach 2, 3 i 4 oraz podzielić czas na forward i backward. Sprawdzić odroczenie tworzenia domknięć operacji liniowych do przebiegu z grafem. Zachować limit 3%, powtórzyć pomiary wobec `1bfc102`. Warianty w §7 planu, Q-60. | przyjęta (D-273), zrealizowana w F8.10 E2 według D-275 |
| Z-315 | 2026-12-30 | F8.10-C, Claude Code | **pilna** (rewizja F8.10 P i krok 4). (1) W rewizji nie opierać poprawki K-1014 tylko na odroczeniu `_linear_rule`, bo prototyp dalej przekracza 3%. Zmniejszyć liczbę obiektów na węzeł w zwykłym forwardzie i zmierzyć też wpływ `gc`. (2) Mierzyć przed commitem każdy krok, który dodaje reguły w `ops.py`, nie tylko koniec sesji. (3) K-1015 i K-1016 z testami w kroku 4. | przyjęta (D-274), zrealizowana w F8.10 E2 według D-275 |
| Z-316 | 2026-12-31 | F8.10-C, Claude Code | **pilna** (sesja 3 F8.10). K-1017 i K-1018 jako mały osobny commit z testami na początku sesji 3, przed krokiem 9. (1) `elu` i `focal`: `_sum_to(..., a.shape)` w regule na `Tensor`, jak w regułach dwuargumentowych. (2) `focal`: dla małego bce użyć szeregu bce/q = 1 + bce/2 + … zamiast dzielenia, a dla q == 0 podstawić stałą przed potęgą. Test skończoności dla logitów do ±130 w float32 i ±800 w float64, CPU i `gpu`. | przyjęta (D-276), krok 8a w planie F8.10 |
| Z-317 | 2026-12-31 | F8.7-C, Claude Code | **K-1019 na początku sesji 6 F8.7**, mały osobny commit. (1) W `_gelu_impl` zapisać przed domknięciem `half = x.dtype.name == "float16"` i nie trzymać `x`. Na kopii poza repo graf zmalał z 16 do 8 MB. (2) Opcjonalnie: w `create_graph=True` powtarzać Swish i SwiGLU w float32, jak GELU. W AMP błąd drugiej pochodnej wobec torch maleje ok. 2× (Swish 0,042 → 0,023, SwiGLU 1,48 → 0,73, największy z 20 losowych prób). Dziś jest nie gorszy niż bez kerneli i zgodny z D-278, więc to ulepszenie, nie naprawa. | wdrożona w F8.7, krok 16a, `e1c6cbd` (D-279) |
| Z-318 | 2026-12-31 | F8.10-C, Codex | **K-1021, K-1023 i K-1024.** Dodać do F8.10 przed użyciem w F8.11 osobny krok z testami `checkpoint`. Łączyć wkłady z obu dróg na tym samym węźle przed nieliniowym hookiem, np. przez współdzielenie powtórzenia ograniczone do grafu danej pochodnej. Sprawdzić czas życia bez GC i niezależność kolejnych przebiegów. Zachować zależności osobno dla wyjścia i kar na potrzeby walidacji przed hookami. Przekazywać wybór wejść także do tablicowego powtórzenia w `autograd.grad`. | przyjęta (właściciel, 2026-12-31, D-281) → zrealizowana w F8.10 E3a, kroki 12a i 12b |
| Z-319 | 2026-12-31 | F8.10-C, Codex | **K-1022.** Przed integracją kar z AMP w F8.11–F8.12 uzupełnić krok 9 F8.10. Zapamiętać nieskończoność lub NaN w `unscale(g)` do kontroli przed krokiem, pominąć aktualizację i obniżyć S raz w `update_scale`. Określić zakres przy wspólnej skali kilku modeli. Testować zamrożone W z trenowanym b, następny poprawny krok i czyszczenie stanu. | przyjęta (właściciel, 2026-12-31, D-281) → zrealizowana w F8.10 E3a, krok 12c |
| Z-320 | 2026-12-31 | F8.10-C, Claude Code | **zrealizowana** (przed F8.11 i F8.12). **K-1025 i K-1026**, mały krok 12d w planie F8.10 (T+N, bez poda). (1) K-1025: `_Replay` pamięta wejścia, które wymagały gradientu przy powtórzeniu. Jeśli segment ma teraz inne takie wejście, `_live_replay` zwraca `None` i segment jest powtarzany. Prototyp poza repo daje poprawne 24, a 170 testów CPU z `test_second_order_replay.py`, `test_second_order_checkpoint.py` i `test_graph_release.py` przechodzi. W tym rzadkim przypadku hook znów dostaje wkłady z obu dróg osobno, co trzeba opisać w docstringu. Test: odmrożenie przez `backward` i `autograd.grad`, z karą aktywacji i bez. (2) K-1026: rekomendacja to czytelny błąd i zdanie w docstringu `checkpoint`, bo F8.11 i F8.12 nie liczą gradientu wewnątrz segmentu. Pełna obsługa wymaga śledzenia zagnieżdżonych zakresów. | przyjęta (właściciel, 2026-12-31, D-282) → plan F8.10, krok 12d |
| Z-321 | 2026-12-31 | F8.10-C, Claude Code | **K-1027**, mały krok T+N (`core/tensor/utils.py`), najlepiej na początku sesji 4 F8.10, a wcześniej, jeśli F8.11 lub F8.12 zmienia `requires_grad` przy żywej pochodnej. Rekomendacja: na czas powtórzonego forwardu przywrócić `requires_grad=True` wejściom, które wymagały gradientu w pierwszym forwardzie, a potem (także po wyjątku) odtworzyć ich stan. Powtórzenie jest wtedy pełne, więc znika kontrola `boundary` z kroku 12d i ograniczenie, że po odmrożeniu hook dostaje dwa wkłady osobno. Prototyp poza repo: przykład z K-1027 daje 24 i 1752, 340 losowych grafów na CPU bez różnic wobec przebiegu bez segmentu, 181 testów CPU `checkpoint` przechodzi. Do sprawdzenia: GPU, `Parameter.frozen` zmienione po forwardzie (dziś `RuntimeError`), pamięć powtórzenia przy zamrożonych wagach, czas M1–M3. Alternatywa: tylko zdanie w docstringu `checkpoint`. | przyjęta (właściciel, 2026-12-31, D-283) → zrealizowana w F8.10, krok 12e (`7eb2315`) |
| Z-322 | 2026-12-31 | F8.11, Claude Code | **`Trainer` przekazuje partię karze.** `Jacobian` potrzebuje wejścia i wyjścia modelu, a `HessianTrace` funkcji straty i partii. `Trainer` woła tylko `regularizer(model)`, więc użytkownik musi dodać hook `on_batch_start`. Para `last_input` i `last_output` trafia wtedy do `state_dict` modelu, a funkcji opakowującej `HessianTrace` nie da się zapisać z `Trainer`. Propozycja: małe T+N, w którym `Trainer` podaje karze (X, y, preds, loss_fn), gdy ona tego wymaga. Wariant (b): zostawić hooki, opisane w docstringach. Rekomendacja: (b) do F8.15, bo zmiana dotyczy rdzenia, a obejście działa. | przyjęta (właściciel, 2026-12-31, D-286) → zrealizowana w F8.11b (D-287) |
| Z-323 | 2026-12-31 | F8.11, Claude Code | **`SharpnessAware` z `detach=False`.** Docstring mówi, że iloczyn Hessianu z wektorem jest nieobsługiwany. Od F8.10 silnik go liczy, a kara dalej jest stałą i nie zmienia wag. Propozycja: przy F8.15 poprawić docstring albo dodać małe zadanie, w którym `detach=False` różniczkuje ‖g‖². | przyjęta (właściciel, 2026-12-31, D-286), w wariancie z zadaniem → zrealizowana w F8.11b z K-1032 |
| Z-324 | 2026-12-31 | F8.11b-C, Claude Code | **K-1035, K-1036 i K-1037** jako jedno krótkie T+N przed F8.15. K-1035: `Trainer` liczy kary warstw i parametrów także przy samej karze partii, tak jak suma (np. przez `CompositeRegularizer([reg])`). Wariant (b): zostawić i opisać w docstringach wszystkich trzech kar. K-1036: sprawdzać kary aktywacji we wszystkich modułach i w składnikach sumy, tak jak kary partii. K-1037: `TypeError` z nazwą kary, typem wejścia i podpowiedzią. Rekomendacja: wariant z liczeniem kar, bo inaczej wynik zależy od liczby składników sumy. Zmienia on trening tylko tam, gdzie kara warstwy była dotąd pomijana. | przyjęta (właściciel, 2026-12-31, D-288), wariant z liczeniem kar → zrealizowana w F8.11c (`786787c`, `53791df`) |
| Z-325 | 2026-12-31 | F8.11c, Claude Code | **K-1038**, małe T+N, najlepiej przed F8.15. Rekomendacja: `Trainer` liczy samo globalne `InformationBottleneck` jak sumę z jednym składnikiem, przez istniejące `_with_local_penalties`, a bezpośrednie wywołanie dalej zwraca tylko KL. Zmienia to trening tylko tam, gdzie kara lokalna była dotąd pomijana. Wariant (b): zostawić i opisać w docstringu, z obejściem przez sumę. | przyjęta (właściciel, 2026-12-31, D-289), wariant z liczeniem kar → F8.11d, wykonane |
| Z-326 | 2026-12-31 | F8.11d, Claude Code | **K-1039**, niepilna. Rekomendacja: tensory z grafem (nie liście), przypisane w `forward`, pomijać w `state_dict`, a stare pliki z takim wpisem wczytywać dalej. Zmienia to format stanu (D-123), więc osobne T+N. Wariant (b): opisać `self.mu = self.logvar = None` w docstringu `InformationBottleneck` i zostawić ograniczenie rozmiaru partii. | przyjęta (właściciel, 2026-12-31, D-290), z węższą regułą → F8.11e, wykonane |
| Z-327 | 2027-01-01 | F8.12-C, Claude Code | **K-1040**, niepilna, małe T+N w `nn/gans/utils.py`. Rekomendacja: różniczkować `scale_loss(suma/N)` i po `unscale` pomnożyć przez N. Prototyp: `inf` 0/120 zamiast 35/120, tyle samo kroków D. Wariant (b): opisać `inf` przy pominiętym kroku w docstringu. Osobno, także bez kary: skaler (wzrost co 5 dobrych kroków) pomija w tym przykładzie 35 ze 120 kroków D, bo S wraca do 65536. Można rozważyć rzadszy wzrost w F8.15. | przyjęta (właściciel, 2027-01-01, D-292) → F8.12b wykonane, wzrost skali co 100 kroków → F9.2 (D-300) |
| Z-328 | 2027-01-01 | F8.12-C, Claude Code | **R1 z każdą stratą**, niepilna. D-291 wymaga `wasserstein` dla obu kar, a Mescheder i in. (2018) badają R1 ze stratą `vanilla`. Sonda F8.12-C potwierdza zgodność wszystkich czterech strat z torch. Propozycja: zostawić ograniczenie tylko dla `standard` albo znieść je całkiem. Wymaga zmiany `test_non_wasserstein_penalty` i `test_penalty_enabled_later`, więc decyzji właściciela. | przyjęta (właściciel, 2027-01-01, D-292) → F8.12b wykonane, ograniczenie zostaje tylko dla `standard` |
| Z-329 | 2027-01-01 | F8.10-C, Claude Code | **K-1041**, niepilna. Rekomendacja: nie zmieniać kodu, tylko dopisać w docstringu `autograd.grad`, że `requires_grad` wejść nie należy zmieniać między forwardem a pochodną z grafem, przy okazji innego zadania. Biblioteka tego nie robi (D-284), a torch ma podobne ograniczenie. Wariant (b): na czas reguły włączać śledzenie rodziców, jak krok 12e w `checkpoint`. To małe T+N, ale zmienia rdzeń i budowę grafu drugiego rzędu. | przyjęta (właściciel, 2027-01-01, D-293) → docstring dopisany od razu |
| Z-330 | 2027-01-01 | F8.13-C, Claude Code | **K-1051**, małe T+N przed F8.15, niepilna (F8.14 nie używa kwantyzacji). Rekomendacja: `checkpoint` zapamiętuje ustawienie kwantyzacji z forwardu i odtwarza je w powtórzeniu, tak jak `autocast`. Prototyp, który ponownie otwiera kontekst wokół `fn`, daje błąd 0 na CPU i GPU. Zmienia `core/tensor/utils.py`, więc wymaga `check.py full`. Rdzeń nie powinien importować `quantization/`, więc ustawienie trzeba umieścić w rdzeniu. Wariant (b): opisać ograniczenie w docstringach `QuantizedModel` i `checkpoint`. W tym samym zadaniu dopisać w docstringu `fake_quantize_8bit` zachowanie dla NaN. | przyjęta (właściciel, 2027-01-01, D-296) → F8.13a, wykonane (`9fa8cb2`) |
| Z-331 | 2027-01-01 | F8.14, Claude Code | **K-1052**, małe T+N, niepilna (F8.15 nie potrzebuje LLaMA z EMA). Rekomendacja: złączona ścieżka w `FeedForward.forward` oznacza `self.activation` jako zainicjowaną (np. `initialize` z kształtem wejścia przy pierwszym wywołaniu), bez zmiany `ModelEMA`. Wariant: `ModelEMA` pomija niezainicjowane warstwy bez parametrów i stanu. Test: `ModelEMA.update` po jednym kroku LLaMA na GPU i porównanie średniej z CPU. Po naprawie przykład TinyStories może użyć LLaMA (46 ms/krok dla 8,3 M wobec 50 ms GPT2 7,3 M). | przyjęta (właściciel, 2027-01-01, D-298) → F8.14a, wykonane (`e4d27b5`), bez `initialize`, bo na CPU `output_shape` zostaje `None` |
| Z-332 | 2027-01-01 | F8.14, Claude Code | **Szybsze kodowanie wielu krótkich tekstów w `BPETokenizer`**, niepilna. `encode` zapamiętuje zakodowane kawałki tylko w jednym wywołaniu, więc kodowanie historii po jednej jest ok. 4× wolniejsze (16 mln znaków: 5,4 s wobec 1,3 s jednym wywołaniem). Cały TinyStories to 763,5 s. Propozycja: pamięć podręczna kawałków w instancji, czyszczona przy `train` i `load`, z limitem rozmiaru, albo `encode_batch` ze wspólną pamięcią. Wyrocznia: te same ID co dziś. Zadanie F9 albo N tokenizera. | przyjęta (właściciel, 2027-01-01, D-298, D-299) → F8.14a, wykonane (`bb938dd`) |
| Z-333 | 2027-01-01 | F8.15, Claude Code | Niepilna, tylko dokument. `docs/website/README.md` (linie 61, 130, 132, 287, 310, 371 i 374) odsyła do F9 jako fazy publikacji, a po zmianie numeracji jest nią F10. Poprawić przy najbliższej sesji strony. | otwarta |
