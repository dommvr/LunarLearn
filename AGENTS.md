# AGENTS.md — instrukcje dla agentów kodujących (Codex, Claude Code)

Ten plik czytają wszyscy agenci pracujący w tym repo. `CLAUDE.md` tylko go importuje.
Jeśli coś tu jest sprzeczne z poleceniem właściciela w bieżącej sesji — wygrywa polecenie właściciela.

## 1. Czym jest projekt

**LunarLearn** to biblioteka deep learningu i klasycznego ML napisana od zera w Pythonie na NumPy (CPU)
i CuPy (GPU), z API w stylu PyTorcha. Cel jest **edukacyjny i portfolio**: biblioteka ma realnie działać
(dać się wytrenować użyteczny model na CPU i GPU), ale ważniejsze od wydajności są:

1. **Poprawność** — każdy wynik i gradient zweryfikowany testem.
2. **Czytelność** — kod będzie później pokazywany na stronie edukacyjnej, która tłumaczy, jak działa
   biblioteka DL. Wybieraj prostą, jasną implementację zamiast sprytnej mikrooptymalizacji.

To nie jest zamiennik PyTorcha. Nie dodawaj funkcji „na zapas”.

## 2. Stan projektu — przeczytaj przed każdym zadaniem

- **`docs/STATUS.md`** — aktualny stan każdego modułu, decyzje właściciela, lista znanych problemów (`K-xxx`).
  To jest pamięć projektu między sesjami. **Czytaj go na starcie, aktualizuj na końcu każdego zadania.**
- **`docs/PLAN.md`** — fazy, zadania i prompty. Wykonuj tylko zadanie, które dostałeś.
- **`docs/plans/<ID>.md`** — zaakceptowane plany zadań [PLAN], przekazywane między agentami (sekcja 8).
  Format i cykl życia: `docs/plans/README.md`.
- **`docs/archive/F0-F1.md`**, **`docs/archive/F2.md`**, **`docs/archive/F3.md`**, **`docs/archive/F4.md`**, **`docs/archive/F5.md`**, **`docs/archive/F6.md`** i **`docs/archive/F7.md`** — zamknięte wpisy z F0–F7: weryfikacje, naprawione K, rozpatrzone Z i stare prompty.
  Nie czytaj ich na starcie. Wyszukaj w nich konkretny numer, gdy prompt albo wpis do niego odsyła.
- **`docs/REMOTE_GPU.md`** — zdalne GPU (RTX 4090 na RunPod): kroki właściciela i działanie `scripts/remote_gpu.py`.
  Zasady dla agenta są w §4.1.
- **`docs/arch/00-inventory.md`** — mapa architektury (API, graf importów, cykle). Wygenerowana statycznie
  na commicie `681c9c4`; dobra jako mapa, ale **nie wykrywa błędów runtime** i może być nieaktualna.

Rdzeń (`core/`, operacje, autograd, `amp/`) jest zweryfikowany na CPU i GPU (M0, faza F1). Poziom pozostałych modułów podaje
STATUS.md §3. Kod na poziomie L0 traktuj jako *niezweryfikowany*: wygląda sensownie, ale nikt nie sprawdził wyników.
Nie zakładaj, że coś działa, dopóki test tego nie pokaże.

## 3. Gałęzie i commity

- Pracujemy na gałęzi **`rework`**. **Nigdy nie commituj na `main`.** Tag `pre-rework` = stan sprzed prac.
  Merge `rework` → `main` tylko na wyraźne polecenie właściciela (D-078).
- Jedno zadanie z PLAN.md = jeden (czasem kilka) commit. Nie mieszaj tematów w jednym commicie.
- Wiadomość commita po angielsku (jak reszta historii), format:
  ```
  <ID zadania>: <krótki opis>

  <Co było nie tak / czego brakowało i dlaczego — 2–6 zdań, łącznie z matematyką, jeśli dotyczy.>
  <Co zostało zmienione.>
  Fixes: K-012, K-015      (jeśli dotyczy)
  ```
  Treść „dlaczego” jest ważna — posłuży jako materiał edukacyjny.
- Nie pushuj, nie twórz PR-ów, nie zmieniaj historii (`rebase`, `reset --hard`, `push --force`)
  bez wyraźnej prośby właściciela.

## 4. Środowisko i komendy

System: Windows 10, środowisko conda **`lunarlearn`** z Pythonem 3.12. Przy pierwszej instalacji
zainstaluj PyTorch z indeksu CPU przed instalacją `.[dev]`.

```bash
conda create -n lunarlearn python=3.12 -y
conda activate lunarlearn
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"                                   # instalacja w trybie edytowalnym
pytest                                                     # szybkie testy (domyślnie bez slow/gpu/network)
pytest -n 4 --dist loadfile                                # to samo w 4 procesach (pytest-xdist), ok. 1,5 min zamiast 3
pytest -m "gpu and not slow"                               # testy GPU lokalnie (CuPy + karta NVIDIA); pełne -m gpu na podzie (§4.1)
pytest -m slow                                             # testy zbieżności / treningu
pytest tests/core/test_ops_c.py -k matmul -x               # wąsko, podczas pracy
ruff check lunarlearn tests                                # lint
```

W środowisku z bibliotekami CUDA 12 pakiet CuPy można doinstalować
poleceniem `pip install -e ".[gpu]"`. Polecenie użyte na stanowisku oraz wynik weryfikacji GPU są w
`docs/STATUS.md`.

Pełny szybki przebieg na CPU uruchamiaj przez `pytest -n 4 --dist loadfile` (F5.0). Zwykły `pytest` daje ten sam wynik i wystarcza, gdy brakuje pakietu
`pytest-xdist` (np. na podzie do następnego `setup`). Testów `gpu` nie zrównoleglaj przez `-n` bez pomiaru: procesy dzielą jedną kartę z 6 GB pamięci.

Jeśli `pytest` zgłasza `PermissionError` dla katalogu `pytest-of-<użytkownik>` (np. w sandboksie Claude Code),
uruchom go z `--basetemp=<katalog tymczasowy sesji>`; nie zmieniaj z tego powodu testów ani konfiguracji.

### 4.1. Zdalne GPU — RTX 4090 na RunPod (D-087, D-088, D-090)

Lokalna karta to GTX 1060 (Pascal, bez Tensor Cores). Cięższe przebiegi idą na pod RunPod z RTX 4090.
Agent pracuje lokalnie, a pod służy tylko do uruchamiania komend. `scripts/remote_gpu.py` kopiuje drzewo robocze,
razem z niezacommitowanymi zmianami, i uruchamia komendę przez SSH. Git, commity i STATUS.md zostają lokalnie.
**Pod tworzy, zatrzymuje i usuwa tylko właściciel (D-090).** Przed zadaniem z podem właściciel tworzy nowy pod na Network Volume
ze środowiskiem i zapisuje jego ID i adres albo podaje je agentowi w wiadomości `[POD]` (niżej). Agent nie włącza i nie zatrzymuje poda. Serwer MCP RunPod (`runpod`) służy mu
tylko do odczytu stanu i adresu poda. Kroki właściciela i szczegóły: `docs/REMOTE_GPU.md`.
Nazwy narzędzi MCP sprawdzone przy konfiguracji zapisuje STATUS.md („Środowisko zdalnego GPU”).
Claude Code może uruchamiać `scripts/remote_gpu.py` zarówno w PowerShellu, jak i w Git Bash (D-096). W Git Bash poprzedź komendę `MSYS_NO_PATHCONV=1`, gdy jej argument zawiera
ścieżkę `/workspace/...`, a wywołanie w pętli `while read` zakończ `< /dev/null`, bo SSH czyta wejście pętli.

```bash
python scripts/remote_gpu.py pod                          # ID poda i zapisany adres SSH
python scripts/remote_gpu.py pod --address 203.0.113.7 22114   # adres z MCP: publiczne IP i port zmapowany na 22/tcp
python scripts/remote_gpu.py check --wait 300             # czeka na SSH; połączenie, GPU, CPU hosta, nproc, wersje, działające zadania
python scripts/remote_gpu.py run -- pytest -m gpu -q      # sync + komenda; wynik na bieżąco, kod wyjścia jak zdalnie
python scripts/remote_gpu.py start F3.13-amp -- python examples/03_char_gpt.py --device gpu --amp
python scripts/remote_gpu.py status                       # zadania w tle i ich stan
python scripts/remote_gpu.py log F3.13-amp --tail 60      # wersja kodu i koniec logu
python scripts/remote_gpu.py stop F3.13-amp
```

- **Kiedy.** Gdy prompt tego wymaga (w PLAN.md linia „Agent · effort” ma dopisek „pod RTX 4090”). Także przy treningu
  i testach zbieżności na GPU (`slow` z `gpu`, przykłady z `--device gpu`), pomiarach AMP i wydajności oraz gdy przebieg
  na GTX 1060 trwałby ponad ~10 min. Lokalnie uruchamiaj `pytest -m "gpu and not slow"` (ok. 2 min). Pełne `pytest -m gpu`,
  z testami treningowymi `slow`, idzie na pod (ok. 2 min wobec ok. 11 min na GTX 1060, D-094). Bez poda uruchom lokalnie
  tylko testy `slow` z `gpu` z zakresu zadania. Na podzie uruchom pełne `pytest -m gpu` zawsze, gdy zadanie ma pod, oraz gdy
  dotyczy AMP, `autocast` albo numeryki GPU.
- **Długie komendy.** Wszystko, co trwa ponad ~5 min, uruchamiaj przez `start`. Takie zadanie przeżywa rozłączenie SSH
  i nie blokuje narzędzia. Nazwa ma postać `<ID zadania>-<wariant>`, np. `F3.13-noamp`, i nie może się powtórzyć.
  `status` i `log` sprawdzaj co kilka minut, nie w ciasnej pętli.
- **Zapis wyników.** Przy każdym wyniku z GPU w STATUS.md podaj urządzenie (`RTX 4090, RunPod` albo `GTX 1060`)
  i wersję kodu z `log` (`<sha> (clean)` albo `<sha> + uncommitted changes`). Przy każdym czasie z GPU podaj model procesora hosta, a na podzie także `nproc` z `check`.
  Czasy z różnych kart zapisuj osobno, z oznaczeniem karty.
- **Wiadomość `[POD]` od właściciela (D-261, D-277).** Właściciel podaje nowy pod jedną linią, samą albo razem z promptem zadania:
  `[POD]: <ID>, ssh root@<IP> -p <PORT> -i <klucz>`. Zanim zaczniesz cokolwiek innego, zapisz podane wartości:
  1. W `$HOME/.ssh/config`, w bloku `Host lunarlearn-gpu`, zmień tylko `HostName` na `<IP>` i `Port` na `<PORT>`. Resztę bloku i pliku zostaw.
     `IdentityFile` pozostaje `~/.ssh/runpod_lunarlearn`: ścieżkę po `-i` pomiń, bo to domyślny tekst z konsoli RunPod. Gdy pliku albo bloku brakuje, utwórz go
     według `docs/REMOTE_GPU.md` §2.
  2. Uruchom kolejno:
     `python scripts/remote_gpu.py pod --id <ID>`, `python scripts/remote_gpu.py pod --address <IP> <PORT>` i `python scripts/remote_gpu.py pod`.
     Sprawdź, że ostatnia komenda wypisuje podane ID i adres.
  3. Sprawdź połączenie: `python scripts/remote_gpu.py check --wait 60` (zwykle poniżej minuty). Robisz to zawsze, także gdy wiadomość zawiera samą linię `[POD]`.
  4. Podaj właścicielowi zapisane ID i adres oraz wynik testu, w osobnym wierszu:
     - kod 0: `Połączenie: JEST`, z nazwą GPU, procesorem hosta i `nproc`;
     - kod 3: `Połączenie: JEST, ale brakuje środowiska na podzie`;
     - kod 255: `Połączenie: BRAK`, z komunikatem błędu SSH. Dalej postępuj według punktu „Brak połączenia”;
     - inny kod: podaj go razem z komunikatem i nie pisz, że pod jest gotowy.
  5. Wykonaj resztę wiadomości. Gdy zawiera samą linię `[POD]`, zakończ: bez `setup`, testów, zmian w repo i commita.

  Gdy w linii brakuje ID, IP albo portu, albo adres to proxy `ssh.runpod.io`, niczego nie zapisuj i poproś o poprawną linię. Gdy nie możesz zapisać `~/.ssh/config`
  (np. w sandboksie), wykonaj pkt 2 i zgłoś to: skrypt korzysta z adresu z `pod --address`, nie z `HostName` i `Port` w configu.
- **Przed przebiegami.** Działasz tylko na podzie o ID z `python scripts/remote_gpu.py pod`. Bez zapisanego ID
  nie szukaj innego poda, tylko zgłoś to właścicielowi.
  1. Odczytaj przez MCP (`get-pod`) stan poda i jego adres: publiczne IP i port publiczny zmapowany na `22/tcp`.
  2. Jeśli pod ma stan `RUNNING`, a adres różni się od zapisanego, zapisz go przez `python scripts/remote_gpu.py pod --address IP PORT`.
     Potem uruchom `check --wait 300`.
  3. Jeśli pod nie działa (`EXITED`, brak poda, błąd), **nie włączaj go**. Zrób resztę zadania lokalnie, jeśli prompt na to pozwala,
     zapisz w STATUS.md brakujące przebiegi i zgłoś właścicielowi, że potrzebny jest nowy pod (D-090).
- **Nie zatrzymuj poda (D-090).** Pod zostaje włączony także po ostatnim przebiegu. Zatrzymuje go albo usuwa właściciel po raporcie.
- **Granice MCP.** Wolno tylko odczytywać (pody, katalog GPU, ceny, rozliczenia). Nie wolno: włączać, zatrzymywać, restartować,
  tworzyć, usuwać ani kończyć (terminate) podów, zmieniać konfiguracji poda (GPU, obraz, dyski, porty, zmienne)
  ani ruszać wolumenów, szablonów, endpointów serverless, sekretów, rejestrów i ustawień konta. Jeśli potrzebujesz
  czegoś spoza tej listy, przerwij i zapytaj właściciela. Gdy MCP nie działa (brak serwera albo autoryzacji), nie obchodź
  tego, np. przez REST API z `curl` albo `runpodctl`. Jeśli pod działa i SSH przechodzi, pracuj dalej. W przeciwnym razie
  zrób resztę lokalnie i zgłoś problem.
- **Brak połączenia.** Kod 255 z `check` oznacza brak połączenia. Najpierw odczytaj adres przez MCP i w razie potrzeby
  zapisz go przez `pod --address`. Jeśli kod dalej wynosi 255, nie zmieniaj `~/.ssh/config` (wyjątek: wiadomość `[POD]`) i niczego nie instaluj ręcznie.
  Zrób resztę zadania lokalnie, jeśli prompt na to pozwala, zapisz w STATUS.md brakujące przebiegi i zgłoś to właścicielowi.
  Kod 3 oznacza brak środowiska na podzie: wolno wtedy uruchomić `setup`. Wolno też, gdy na podzie brakuje pakietu z `pyproject.toml` (D-226).
- **Środowisko poda.** Nie instaluj pakietów poza `setup` i nie przenoś na pod kluczy ani haseł. Zmiana środowiska poda
  to zmiana `scripts/remote_gpu_setup.sh` w osobnym zadaniu S, za zgodą właściciela.
- **Jeden agent naraz.** `sync` podmienia kopię repo na podzie. Zadania w tle działają z własnej kopii
  (`/workspace/runs/<nazwa>/src`), więc późniejszy `sync` ich nie zmienia.
- **Koniec zadania.** `status` nie pokazuje działających zadań tej sesji (niepotrzebne zatrzymaj przez `stop`). Poda nie zatrzymuj.
  W raporcie podaj czasy przebiegów na podzie (od–do, UTC), zadania w tle, które celowo zostawiłeś, i stan poda z MCP,
  żeby właściciel wiedział, że może go zatrzymać.
- Na podzie wyrocznia PyTorch też jest w wersji CPU, a TF32 jest wyłączone (`CUPY_TF32=0`). Wyniki float32 mieszczą się więc
  w tych samych tolerancjach. `--basetemp` nie jest tam potrzebne.

### 4.2. Skrypty i tempo pracy (D-191)

Skrypty działają z każdym Pythonem 3.11+ i same znajdują środowisko `lunarlearn`. Opcje i format plików: `--help`.

- `python scripts/check.py quick <testy zmienianych modułów> --gpu` w trakcie pracy, przed commitem pośrednim i przed kontrolą końcową. Sprawdza też ruffa.
  Opcja `--slow` dodaje wolne testy CPU z tych ścieżek. Pierwsze wiersze wyniku podają ścieżkę Pythona ze środowiska `lunarlearn` i katalog logów, więc nie szukaj ich osobno.
- W zadaniach N, T, T+N, F i S uruchom **raz na ostatecznym kodzie**, przed ostatnim commitem z kodem lub testami,
  `python scripts/check.py affected --base <ostatni commit przed zadaniem>` (D-263). Zachowaj tę samą bazę po commitach pośrednich. Brak różnicy wobec bazy to kod 2.
  Skrypt zbiera wszystkie testy, uruchamia wybrane szybkie i wolne CPU, GPU bez `slow` oraz Ruff. Sam przechodzi na komplet. Nie zawężaj wyboru ręcznie.
  Gdy wybór zawiedzie lub budzi wątpliwości, uruchom `python scripts/check.py full` i zgłoś problem. Kod 3 oznacza niewykonane testy GPU i nie jest sukcesem.
- `python scripts/check.py full` obowiązuje w przeglądach C, punktach kontrolnych R, przed merge do `main` i przed każdym commitem z kodem
  w `core/`, `amp/` lub `Trainer`. Pełna kontrola na ostatecznym kodzie zastępuje `affected`. W F8.7 obowiązuje podział z D-259.
- Gdy kontrola końcowa wykryje błąd z wcześniejszego commita, napraw go w nowym commicie i powtórz kontrolę. Jeśli po kontroli zmieniły się tylko
  pliki `test_*.py`, wystarczy `check.py quick <te pliki> --gpu`, z `--slow`, jeśli mają wolne testy (D-197). Zmiana w `conftest.py`,
  pomocnikach testów, `lunarlearn/`, `scripts/` lub `pyproject.toml` wymaga ponowienia właściwej kontroli. W STATUS.md podaj wynik obu przebiegów.
  Gdy całe zadanie zmienia tylko `scripts/`, `tests/scripts/` i dokumenty, wystarczy `python scripts/check.py quick tests/scripts --slow` (D-202).
- `python scripts/mutate.py uszkodzenia.toml` do kontroli czułości (§5 pkt 10). Wykryciem jest tylko wynik `detected`.
  Przy każdym uszkodzeniu wpisz w `tests` plik testów, który powinien je wykryć, a na górze listy cały katalog. Katalog uruchomi się wtedy tylko dla uszkodzeń, których ten plik nie wykrył (D-197).
  Uruchom w tle i w tym czasie pracuj dalej, np. nad wpisem do STATUS.md albo sondami poza repo. To samo dotyczy kontroli końcowej.
  `mutate.py` blokuje `check.py affected` i `check.py full` oraz odwrotnie (kod 2). Najpierw dokończ kontrolę czułości i poprawki testów, potem uruchom kontrolę końcową.
- `python scripts/context.py status:1/intro plan:F7.1 plan:5.1 --refs` albo `K-829..K-834` wypisuje całe sekcje i wpisy zamiast szukania numerów linii.
- `python scripts/compare.py HEAD przypadki.py [--device gpu]` mierzy czas i zgodność bitową (§6.1a), najwyżej 5 min. Uruchom w tle, z przypadkami po 1–50 ms. Nic innego nie może wtedy działać.
- **Pomiar na GTX 1060 (K-1012, D-300).** Po ok. 6 s ciągłej pracy sterownik obniża zegary karty (1556 → 759 MHz) i krok trwa ok. 3× dłużej. Mierz w osobnych procesach krótszych niż ok. 5 s pracy GPU, każdy model i tryb AMP osobno.
  Czasu z dłuższego przebiegu (trening, test `slow`) nie porównuj z innym. Na RTX 4090 tego nie ma.
- Z dużych dokumentów czytaj wskazane fragmenty, ale zmienianą funkcję i jej wywołania w całości.
- Niezależne odczyty i wyszukiwania wysyłaj równolegle. Claude Code: na przebieg w tle czekaj na powiadomienie, nie w pętli `sleep`.
- **Codex: czekanie na procesy (D-238).** Nie dostajesz powiadomienia o końcu procesu, a każde sprawdzenie wysyła cały kontekst od nowa. Najpierw zrób całą pracę, która nie zależy od wyniku.
  Potem czekaj jednym długim wywołaniem: `wait` z `yield_time_ms` od 120000 do 300000 albo puste `write_stdin` z `yield_time_ms` 300000. Oba wracają wcześniej, gdy proces się skończy.
  Nie sprawdzaj postępu krótkimi `wait` ani przez `Get-Process`, `nvidia-smi` i podgląd logów. Przyczyny szukaj dopiero, gdy proces wyraźnie przekroczy swój typowy czas.
- Testy GPU uruchamiaj przez `check.py` i `mutate.py`: ustawiają `CUPY_CACHE_DIR` na zapisywalny katalog `<temp>/lunarlearn-tools/cupy_cache`. W sandboksie Codexa domyślny `~/.cupy` jest tylko do odczytu
  i CuPy zawiesza się przy zapisie pierwszego nowego kernela. Przy bezpośrednim `pytest`, sondzie albo `compare.py --device gpu` ustaw tę zmienną sam.
- Nie powtarzaj testów, jeśli od ostatniego przebiegu nie zmienił się kod, testy ani skrypty. Commit samych dokumentów korzysta z ostatniego przebiegu.
- Gdy zawiedzie `affected`, uruchom `full`. Przy awarii pozostałych skryptów lub wątpliwym wyniku użyj zwykłego polecenia (np. `pytest`) i zgłoś problem w raporcie.

## 5. Zasady testowania (najważniejsza sekcja)

1. **Nie zmieniaj testów po to, żeby przeszły.** Nie luzuj tolerancji, nie dodawaj `skip`/`xfail`,
   nie usuwaj asercji. Jeśli uważasz, że test jest błędny: przerwij, wyjaśnij dlaczego (z dowodem,
   np. wzorem lub wynikiem PyTorcha) i poczekaj na decyzję właściciela.
2. Wyjątek: w zadaniach typu **T (pisanie testów)** tworzysz i poprawiasz testy, ale **nie ruszasz kodu
   biblioteki**. W zadaniach typu **N (naprawa)** ruszasz kod biblioteki, ale **nie ruszasz testów**.
3. Testy porównują z **wyrocznią** (biblioteką referencyjną), nie z tym, „co aktualnie zwraca kod”:
   - gradient numeryczny (różnice skończone) w **float64** — `tests/helpers` (`check_grad`);
   - **PyTorch (CPU)** dla operacji, warstw, funkcji strat, optymalizatorów, schedulerów (`assert_close_torch`);
   - **scikit-learn** dla `lunarlearn.ml`;
   - wartości wyliczone ręcznie / wzory z publikacji, gdy nie ma odpowiednika;
   - testy właściwości: kształty, determinizm przy stałym seedzie, niezmienniki.
   Nigdy nie wpisuj do testu „oczekiwanej” wartości skopiowanej z wyjścia testowanego kodu.
4. `torch`, `sklearn` i `tensorboard` (od F9.12, D-300) są **wyłącznie zależnościami testowymi** — nigdy nie importuj ich w `lunarlearn/`.
5. Małe kształty, stały seed, CPU i float64 domyślnie (fixtures w `tests/conftest.py`). Mixed precision
   testujemy tylko w testach `amp`.
6. Markery pytest: `slow` (> ~2 s, trening/zbieżność), `gpu` (wymaga CuPy), `network` (pobiera dane).
   Limit 120 s dotyczy mediany trzech osobnych przebiegów `pytest -n 4 --dist loadfile` na i5-4460, bez innych obciążeń (D-230). Gdy pierwszy przebieg mieści się w limicie, wystarczy.
   Gdy go przekracza, powtórz jeszcze dwa razy i oceń medianę. Czas CPU z `check.py full` bez `--sequential` jest zawyżony przez testy GPU i nie służy do tej oceny.
   Limit mierzą tylko punkty kontrolne (R) i zadania dotyczące czasu testów. Pozostałe zadania i przeglądy C nie uruchamiają w tym celu osobnych przebiegów. Zwykły `pytest` trwa ok. 3 min i nie ma limitu.
7. Struktura `tests/` odzwierciedla pakiet: `lunarlearn/nn/layers/dense.py` → `tests/nn/layers/test_dense.py`.
   Dla dużych rodzin (110 operacji, optymalizatory, schedulery) używaj testów tabelarycznych
   (`pytest.mark.parametrize` po rejestrze specyfikacji).
   Przed utworzeniem pliku testów sprawdź, czy ta nazwa już istnieje (`rg --files tests -g test_nazwa.py`). Jeśli tak, katalog nowego pliku musi mieć `__init__.py`.
   Inaczej pytest zgłosi `import file mismatch`, ale dopiero w pełnej kontroli (D-238).
8. Test, który nie przechodzi z powodu znanego, jeszcze nienaprawionego problemu, oznacz
   `@pytest.mark.xfail(strict=True, reason="K-0xx")` **tylko w zadaniu typu T** i dopisz problem do STATUS.md.
   `strict=True` sprawia, że po naprawie test „zaświeci się” i trzeba będzie usunąć xfail.
   **Jedyna dozwolona zmiana testów w zadaniu typu N:** usunięcie markera `xfail` z problemem `K-xxx`,
   który właśnie naprawiłeś.
9. **Zakres zadania N** = K z markerów `xfail` w testach z zakresu zadania **+** K wymienione wprost
   w tabeli i prompcie tego zadania w `docs/PLAN.md`. Inne otwarte K (także te, których dotyczy przyjęta
   propozycja `Z-xxx` w STATUS.md §8, dopóki jej numery K nie trafiły do PLAN.md) agent N tylko odnotowuje.
   K bez markera `xfail` (np. docstring) zweryfikuj sposobem opisanym we wpisie K albo w prompcie.
10. **Kontrola czułości (zadania T).** Test, który przechodzi na zepsutym kodzie, niczego nie chroni. Na kopii pakietu poza repo
    zepsuj kilka kluczowych linii i sprawdź, że testy padają. W raporcie podaj listę zmian i testów, które je wykryły.
11. **Przegląd C dopisuje brakujące testy** (D-076). Agent przeglądu może dodać test, który przechodzi na obecnym kodzie i pada na uszkodzeniu,
    którego dotychczasowe testy nie wykrywały. Robi to w osobnym commicie `<ID>-C: …`, razem z wpisem w STATUS.md. Nie zmienia kodu biblioteki
    ani istniejących testów. Test, który pada na obecnym kodzie, to nowy błąd: zapisz K i propozycję Z, a testu nie commituj.

## 6. Zasady pisania kodu

- **Zakres zadania.** Zmieniaj tylko to, czego dotyczy zadanie. Błędy znalezione poza zakresem **zapisz**
  w STATUS.md (sekcja „Znane problemy”, nowy `K-xxx` z `plik:linia`), nie naprawiaj ich „przy okazji”.
- **Moduły zamrożone** (lista w STATUS.md) — nie modyfikuj, chyba że zadanie mówi inaczej.
- **Nie usuwaj kodu**, chyba że zadanie lub decyzja w STATUS.md na to pozwala.
- **Backend CPU/GPU (F1.8, D1–D3).** Operacje w `core/tensor/ops.py` wybierają `xp = _array_module(a, b)`
  po `ensure_tensor` i przekazują urządzenie wejścia do wyniku. Dla tablic używaj
  `backend.get_array_module(*arrays)`. W funkcjach tworzących i pozostałym kodzie pobieraj
  `xp = backend.xp` lokalnie. Czytaj `backend.DTYPE`, `backend.C_DTYPE` i flagi w miejscu użycia.
  Domyślny `dtype=None` rozstrzygaj w ciele funkcji. Nie kopiuj stanu przy imporcie, również w klasach,
  dekoratorach i argumentach domyślnych. Pilnuje tego `tests/test_backend_guard.py` (K-004).
  Przykłady i wyjątki opisuje `docs/STATUS.md` §5.
- **Importy.** Absolutne (`from lunarlearn.nn.layers.dense import Dense`) lub względne z kropką.
  Wewnątrz pakietu importuj z modułu definiującego, nie z `__init__.py` własnego pakietu (to źródło cykli).
- **Zależności runtime:** tylko `numpy`, `pyyaml`; opcjonalnie `cupy`, `regex`, `matplotlib`, `graphviz`,
  a dla zbiorów danych `pillow`, `scipy`, `nltk` (extra `data`, D-059).
  Nie dodawaj innych bez zgody właściciela. Zależności opcjonalne importuj leniwie (wewnątrz funkcji
  albo `try/except ImportError` z czytelnym błędem przy użyciu) — biblioteka musi się importować bez nich.
- **Sumy kontrolne i adresy plików** (D-204). Sumę albo adres wpisywane do kodu sprawdź pełnym pobraniem i policz sumę z pobranego pliku. Nie przepisuj ich z pamięci ani z innego projektu
  bez sprawdzenia. Jeśli plik jest za duży, zapisz w STATUS.md, że suma jest niesprawdzona, i podaj jej źródło (K-887: zła suma zablokowała działający loader).
- **Ruff.** Nie zwiększaj liczby problemów `ruff check` w plikach, które zmieniasz; nowe pliki mają być
  czyste. Istniejących problemów poza zakresem nie poprawiaj masowo (np. `--fix`) — część (F841, F821)
  może wskazywać błędy, które mają ujawnić testy; podejrzane miejsca zapisz jako K.
  W plikach zmienianych w zadaniu N usuń przy okazji B904 (`raise … from exc`), B905 (świadomy wybór `strict=`)
  i F401 poza `__init__.py` (Z-005). Innych reguł to nie dotyczy.
- **Publiczne API** (nazwy klas/funkcji/argumentów eksportowanych w `__init__.py`): zachowuj. Jeśli zmiana
  jest konieczna — zapisz ją w STATUS.md w „Dzienniku decyzji” i zgłoś w raporcie.
- Ignoruj plik `lunarlearn/tekst.txt` (śmieci właściciela) — nie czytaj, nie edytuj, nie usuwaj.

### 6.1. Spójność ze stylem istniejącego kodu (D-016)

Projekt ma gotowy szkielet. **Rozbudowuj go i naprawiaj w miejscu — nie wymyślaj od nowa.**

- Zanim napiszesz lub naprawisz klasę, przeczytaj 1–2 sąsiednie pliki z tej samej rodziny (inna warstwa,
  inny optymalizator, inny scheduler, inny estymator `ml`) i naśladuj je:
  - strukturę klasy i klasę bazową (np. warstwy: `BaseLayer`, walidacja argumentów w `__init__` z czytelnym
    `ValueError`, leniwe `initialize(input_shape)`, `forward`; optymalizatory: `BaseOptimizer`;
    estymatory: `Estimator` + mixiny z `ml/base.py`);
  - nazewnictwo argumentów i atrybutów (`nodes`, `w_init`, `keep_prob`, `W`, `b`, `fit`/`predict`/`transform`…);
  - sposób eksportu (import w `__init__.py` + wpis w `__all__`);
  - użycie `ops` / `Tensor` / `Parameter` zamiast surowych tablic tam, gdzie robi tak reszta rodziny.
- Naprawa ma być minimalna i celowana: zachowaj istniejącą strukturę, nazwy i podpisy funkcji.
  Nie przepisuj pliku od zera, nie zmieniaj formatowania niezwiązanego z poprawką.
- **Zmiana stylu lub struktury jest dozwolona**, gdy wyraźnie upraszcza kod, poprawia logikę/poprawność
  albo wydajność. Wtedy: uzasadnij ją w opisie commita. Jeśli taka zmiana objęłaby wiele plików
  (np. całą rodzinę klas) — nie rób jej sam, tylko opisz w raporcie jako propozycję osobnego zadania.
- Nowa funkcja (typ F) też powstaje na istniejącym szkielecie: najpierw sprawdź, czy w repo nie ma już
  częściowej implementacji, klasy bazowej albo pomocnika, który można wykorzystać.

### 6.1a. Optymalizacja przy okazji zadania (D-147)

W zadaniach N, T+N, F i E przyspiesz też kod, którego dotyczy zadanie, jeśli nie wymaga to dużych zmian. Najpierw poprawność, potem szybkość.

- **Czego szukać:** pętli Pythona po cechach, próbkach, klasach lub klastrach, odczytów hosta w pętli (`float(...)`, `int(...)`, `if` na tablicy GPU),
  wycinania maską tam, gdzie wystarczy mnożenie przez maskę, wartości liczonych od nowa w każdym obrocie i zbędnych kopii (`Tensor(arr)` kopiuje).
- **Osobny commit** po naprawie i zielonych testach: `<ID>: speed up …`. Wyjątek: fragment, który naprawa i tak pisze od nowa, od razu napisz w szybszej postaci.
- **Granice.** Zmiana jest lokalna, nie rusza publicznego API ani testów, a kod zostaje co najmniej tak samo czytelny. Komentarz wyjaśnia matematykę
  i to, dlaczego tak jest szybciej. Zachowaj wybór przy remisach, kolejność losowań i przypadki brzegowe. Różnice zaokrągleń są dozwolone
  w tolerancji testów. Sprawdź też pamięć: jedna duża operacja nie może tworzyć tablicy, która nie zmieści się przy realnych danych.
- **Pomiar** przed i po, na CPU i GPU, przez `scripts/compare.py` (wiele procesów na wersję, bo jeden myli, D-192). Liczy się tylko różnica oznaczona `clear` w dwóch zgodnych przebiegach (D-195). Zmiana zostaje, gdy na CPU albo GPU
  skraca czas o co najmniej ok. 20%, a na drugim urządzeniu nie wydłuża go o ponad 3%. Tabelę przed/po z urządzeniem i wersją kodu zapisz w STATUS.md. Bez zysku cofnij zmianę i zapisz to jednym zdaniem.
- **Zapisz jako `Z-xxx`, zamiast robić:** zmianę wielu plików lub struktury klas, własne kernele (F8), zmianę wyników przy tym samym ziarnie
  oraz optymalizacje w `core/`, `amp/` i `Trainer`, których prompt nie wymienia (od nich zależy cała biblioteka, a zmierzyło je F4.10).
- Prompt może wskazać konkretne miejsca. Nie jest to lista zamknięta, ale nie szukaj optymalizacji w kodzie poza zakresem zadania.

### 6.2. Komentarze, docstringi i komunikaty — po angielsku (D-017)

Wszystko, co trafia do kodu, jest **po angielsku**: docstringi, komentarze, komunikaty błędów i ostrzeżeń,
`print`. (Dokumenty w `docs/` — STATUS, PLAN — zostają po polsku.)

- **Docstringi = dokumentacja dla użytkownika** (widoczna w `help()`, podpowiedziach IDE, a później na stronie).
  Każda publiczna klasa, metoda i funkcja ją ma. Zawartość: co robi (1–2 zdania), argumenty z typami
  i wartościami domyślnymi, kształty wejścia/wyjścia, co zwraca, jakie wyjątki rzuca, wzór matematyczny
  dla operacji, warstw i strat; krótki przykład użycia, gdy pomaga.
  Format: taki jak w danej rodzinie plików — warstwy używają NumPy-style (`Parameters` / `Attributes` /
  `Methods`, np. `nn/layers/dense.py`), operacje i `Tensor` — `Args:` / `Returns:` (np. `core/tensor/ops.py`).
  Nie przerabiaj masowo istniejących docstringów na inny format.
- **Komentarze ułatwiające przeglądanie kodu** (kod będzie czytany na stronie edukacyjnej):
  - nagłówki sekcji w dłuższych plikach, jak w `core/tensor/tensor.py` (`# ====…` + nazwa sekcji);
  - przy nieoczywistych krokach — *dlaczego* i matematyka (np. `# d(a*b)/da = b, so grad_a = grad_out * b`);
  - kształty po nietrywialnych reshape/transpose (np. `# (N, C, H, W) -> (N, H*W, C)`);
  - bez komentarzy powtarzających kod (`# add a and b`).
- **Komunikaty dla użytkownika** (wyjątki, ostrzeżenia): co jest nie tak, jaka była wartość i jak to naprawić,
  np. `ValueError(f"keep_prob must be in the range (0, 1], got {keep_prob}")`.
- Napotkane polskie komentarze w kodzie, którego dotyczy zadanie, przetłumacz; poza zakresem zadania — zostaw.

## 7. Koniec zadania — obowiązkowy raport

Zanim skończysz:
1. W N, T, T+N, F i S uruchom raz na ostatecznym kodzie `python scripts/check.py affected --base <ostatni commit przed zadaniem>` bez ręcznego zawężania (§4.2, D-197 i D-202).
   Skrypt sam wybiera komplet w razie potrzeby. W C, R, przed merge do `main`, przed każdym commitem z kodem w `core/`, `amp/` lub `Trainer` oraz przy awarii `affected`
   uruchom `python scripts/check.py full` (obejmuje wszystkie wolne CPU, D-141). W F8.7 stosuj D-259.
   Podaj liczby passed/failed/xfailed. W wierszu „Testy” w STATUS.md zachowaj osobno wynik i commit ostatniego `check.py full`.
2. Zaktualizuj `docs/STATUS.md`: §1 (następne zadanie; w wierszu „Testy” zastąp stary wynik nowym, a stary przenieś do „Wcześniejsze wyniki testów” na końcu §1), poziomy modułów, zamknięte/nowe `K-xxx`,
   dziennik decyzji, pytania do właściciela (§4.2, `Q-xxx`) oraz **sugestie zmian planu (§8, `Z-xxx`)**,
   np. „zadanie F3.2 jest za duże — podzielić na…”, „wzorzec błędu X powtarza się w 20 plikach — warto zrobić
   jedno zadanie mechaniczne”. Sugestię, która dotyczy następnego zadania, oznacz statusem `pilna`.
   Nie zmieniaj sam `docs/PLAN.md` (wyjątek: zadanie R albo prompt, który wprost to zleca).
   Zasada: następny agent nie zobaczy Twojego raportu — wszystko, co ma przetrwać, musi być w STATUS.md,
   w opisie commita albo w `docs/plans/`.
3. Zacommituj (sekcja 3).
4. W odpowiedzi do właściciela napisz krótko:
   - co zrobiłeś i co zostało niezrobione,
   - wynik testów,
   - nowe problemy znalezione po drodze (numery `K-xxx`),
   - sugestie zmian planu — numery `Z-xxx` z jednym zdaniem każda, **pilne na początku listy**.

Jeśli utkniesz (ten sam test nie przechodzi po 2–3 podejściach, albo naprawa wymaga zmiany architektury):
**przerwij i zgłoś**, zamiast obchodzić problem.

W etapie E (sekcja 8) raport zawiera dodatkowo: które kroki planu zrobione, status planu i co jest
następną sesją planu.

## 8. Zadania [PLAN] — plan zapisany w pliku, realizacja w osobnej sesji

Zadania architektoniczne (oznaczone w `docs/PLAN.md` jako **[PLAN]**) mają dwa etapy, zwykle wykonywane
przez różnych agentów (D-018). Rozmowa nie przechodzi między sesjami — **przechodzi plik
`docs/plans/<ID>.md`** (format, szablon i statusy: `docs/plans/README.md`).

- **Etap P — planowanie.** Nie zmieniasz kodu ani testów. Badasz kod (komendy tylko do odczytu),
  przedstawiasz plan i czekasz na akceptację właściciela. Po akceptacji zapisujesz plan do
  `docs/plans/<ID>.md` (status `zaakceptowany`) i commitujesz **tylko** ten plik (`plan: <ID> implementation plan`).
  **Nie implementujesz**, nawet jeśli narzędzie po akceptacji pozwala edytować pliki — chyba że właściciel
  wprost poleci realizację w tej samej sesji. Plan musi być samowystarczalny: wykona go agent,
  który nie zna Twojej rozmowy.
- **Etap E — realizacja.** Plan jest zaakceptowany i **wiążący** — nie projektuj od nowa, decyzje z planu
  traktuj jak decyzje właściciela. Wykonujesz tylko wskazaną sesję planu, kroki po kolei; po każdym kroku
  weryfikacja z planu, odhaczenie `[x]` w pliku planu i commit (plik planu w tym samym commicie).
  Drobne odstępstwa, które nie zmieniają decyzji, zapisujesz w §7 planu. Przy punkcie stopu, błędzie
  w planie albo 2–3 nieudanych podejściach: przerywasz, opisujesz sytuację i warianty w §7 planu,
  ustawiasz status `wstrzymany`, commitujesz plan + STATUS.md i zgłaszasz. Plan poprawia etap P (rewizja).
- **Brak zaakceptowanego planu.** Jeśli dostałeś zadanie [PLAN], a `docs/plans/<ID>.md` ze statusem
  `zaakceptowany` (lub `w realizacji`) nie istnieje — wykonujesz etap P, nigdy od razu implementacji.
