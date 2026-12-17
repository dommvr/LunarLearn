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
- **`docs/archive/F0-F1.md`** i **`docs/archive/F2.md`** — zamknięte wpisy z F0–F2: weryfikacje, naprawione K, rozpatrzone Z i stare prompty.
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
pytest -m gpu                                              # testy GPU (wymagają CuPy + karty NVIDIA)
pytest -m slow                                             # testy zbieżności / treningu
pytest tests/core/test_ops_c.py -k matmul -x               # wąsko, podczas pracy
ruff check lunarlearn tests                                # lint
```

W środowisku z bibliotekami CUDA 12 pakiet CuPy można doinstalować
poleceniem `pip install -e ".[gpu]"`. Polecenie użyte na stanowisku oraz wynik weryfikacji GPU są w
`docs/STATUS.md`.

Jeśli `pytest` zgłasza `PermissionError` dla katalogu `pytest-of-<użytkownik>` (np. w sandboksie Claude Code),
uruchom go z `--basetemp=<katalog tymczasowy sesji>`; nie zmieniaj z tego powodu testów ani konfiguracji.

### 4.1. Zdalne GPU — RTX 4090 na RunPod (D-087, D-088, D-089)

Lokalna karta to GTX 1060 (Pascal, bez Tensor Cores). Cięższe przebiegi idą na pod RunPod z RTX 4090.
Agent pracuje lokalnie, a pod służy tylko do uruchamiania komend. `scripts/remote_gpu.py` kopiuje drzewo robocze,
razem z niezacommitowanymi zmianami, i uruchamia komendę przez SSH. Git, commity i STATUS.md zostają lokalnie.
Pod włącza i wyłącza agent przez serwer MCP RunPod (`runpod`). Kroki właściciela i szczegóły: `docs/REMOTE_GPU.md`.
Nazwy narzędzi MCP sprawdzone przy konfiguracji zapisuje STATUS.md („Środowisko zdalnego GPU”).
**Claude Code uruchamia `scripts/remote_gpu.py` w narzędziu PowerShell, nie Bash.** W Git Bash skrypt trafia na `ssh` z Gita,
który odrzuca jego opcje, więc każde połączenie kończy się kodem 255 (K-472).

```bash
python scripts/remote_gpu.py pod                          # ID poda i zapisany adres SSH
python scripts/remote_gpu.py pod --address 203.0.113.7 22114   # adres po starcie: publiczne IP i port zmapowany na 22/tcp
python scripts/remote_gpu.py check --wait 300             # po starcie czeka na SSH; połączenie, GPU, wersje, działające zadania
python scripts/remote_gpu.py run -- pytest -m gpu -q      # sync + komenda; wynik na bieżąco, kod wyjścia jak zdalnie
python scripts/remote_gpu.py start F3.13-amp -- python examples/03_char_gpt.py --device gpu --amp
python scripts/remote_gpu.py status                       # zadania w tle i ich stan
python scripts/remote_gpu.py log F3.13-amp --tail 60      # wersja kodu i koniec logu
python scripts/remote_gpu.py stop F3.13-amp
```

- **Kiedy.** Gdy prompt tego wymaga (w PLAN.md linia „Agent · effort” ma dopisek „pod RTX 4090”). Także przy treningu
  i testach zbieżności na GPU (`slow` z `gpu`, przykłady z `--device gpu`), pomiarach AMP i wydajności oraz gdy przebieg
  na GTX 1060 trwałby ponad ~10 min. Szybkie `pytest -m gpu` dalej uruchamiaj lokalnie. Na podzie uruchom je dodatkowo,
  gdy zadanie dotyczy AMP, `autocast` albo numeryki GPU.
- **Długie komendy.** Wszystko, co trwa ponad ~5 min, uruchamiaj przez `start`. Takie zadanie przeżywa rozłączenie SSH
  i nie blokuje narzędzia. Nazwa ma postać `<ID zadania>-<wariant>`, np. `F3.13-noamp`, i nie może się powtórzyć.
  `status` i `log` sprawdzaj co kilka minut, nie w ciasnej pętli.
- **Zapis wyników.** Przy każdym wyniku z GPU w STATUS.md podaj urządzenie (`RTX 4090, RunPod` albo `GTX 1060`)
  i wersję kodu z `log` (`<sha> (clean)` albo `<sha> + uncommitted changes`). Czasy z różnych kart zapisuj osobno, z oznaczeniem karty.
- **Włączanie poda (MCP).** Działasz tylko na podzie o ID z `python scripts/remote_gpu.py pod`. Bez zapisanego ID
  nie szukaj innego poda, tylko zgłoś to właścicielowi. Poda włączaj dopiero wtedy, gdy kod jest gotowy do uruchomienia.
  1. Odczytaj przez MCP stan poda. Zapamiętaj, czy już działał. Jeśli jest zatrzymany, włącz go narzędziem start
     z automatycznym zatrzymaniem `stopAt` (UTC, ISO 8601). Ustaw je na teraz + łączny przewidywany czas wszystkich
     przebiegów sesji + co najmniej 1 h zapasu (D-089). Agent nie przedłuży `stopAt` (zmiana poda jest zablokowana). Jeśli przed
     długim `start` zostaje do `stopAt` mniej niż przewidywany czas przebiegu + 30 min, poczekaj z nim do końca sesji
     i zgłoś to właścicielowi. Nie zatrzymuj poda tylko po to, żeby ustawić nowe `stopAt`.
  2. Poczekaj, aż MCP pokaże stan „running”. Odczytaj publiczne IP i port publiczny zmapowany na `22/tcp`.
  3. Zapisz adres przez `python scripts/remote_gpu.py pod --address IP PORT`, nawet jeśli się nie zmienił, bo komenda
     odświeża też klucz hosta (wznowiony pod ma nowy). Potem uruchom `check --wait 300`.
  Jeśli start nie przydzieli GPU (maszyna zajęta) albo pod nie osiągnie stanu „running” w ~10 min, zatrzymaj go. Nie twórz
  nowego poda. Zrób resztę zadania lokalnie, jeśli prompt na to pozwala, i zgłoś problem.
- **Wyłączanie poda (MCP).** W trakcie sesji pod zostaje włączony między przebiegami, także podczas dłuższej pracy nad kodem.
  Zatrzymany pod jest przypięty do hosta, a ponowny start może nie dostać GPU (D-089). Zatrzymaj go, gdy skończysz ostatni
  przebieg sesji, a `status` nie pokazuje działających zadań. Użyj narzędzia stop (nigdy terminate) i sprawdź przez MCP,
  że jest zatrzymany. Wyjątek: jeśli pod działał już przed Twoim startem, zostaw go włączonego i napisz to w raporcie.
- **Granice MCP.** Wolno: odczyt (pody, katalog GPU, ceny, rozliczenia) oraz start i stop poda z `pod`. Nie wolno:
  tworzyć, usuwać ani kończyć (terminate) podów, zmieniać konfiguracji poda (GPU, obraz, dyski, porty, zmienne)
  ani ruszać wolumenów, szablonów, endpointów serverless, sekretów, rejestrów i ustawień konta. Jeśli potrzebujesz
  czegoś spoza tej listy, przerwij i zapytaj właściciela. Gdy MCP nie działa (brak serwera albo autoryzacji), nie obchodź
  tego, np. przez REST API z `curl` albo `runpodctl`. Jeśli pod działa i SSH przechodzi, pracuj dalej. W przeciwnym razie
  zrób resztę lokalnie i zgłoś problem.
- **Brak połączenia.** Kod 255 z `check` oznacza brak połączenia. Najpierw odczytaj adres przez MCP i w razie potrzeby
  zapisz go przez `pod --address`. Jeśli kod dalej wynosi 255, nie zmieniaj `~/.ssh/config` i niczego nie instaluj ręcznie.
  Zrób resztę zadania lokalnie, jeśli prompt na to pozwala, zapisz w STATUS.md brakujące przebiegi i zgłoś to właścicielowi.
  Kod 3 oznacza brak środowiska na podzie: wolno wtedy uruchomić `setup`.
- **Środowisko poda.** Nie instaluj pakietów poza `setup` i nie przenoś na pod kluczy ani haseł. Zmiana środowiska poda
  to zmiana `scripts/remote_gpu_setup.sh` w osobnym zadaniu S, za zgodą właściciela.
- **Jeden agent naraz.** `sync` podmienia kopię repo na podzie. Zadania w tle działają z własnej kopii
  (`/workspace/runs/<nazwa>/src`), więc późniejszy `sync` ich nie zmienia.
- **Koniec zadania.** `status` nie pokazuje działających zadań tej sesji (niepotrzebne zatrzymaj przez `stop`), a pod
  jest zatrzymany zgodnie z punktem „Wyłączanie poda”. W raporcie podaj, kiedy pod był włączony (od–do, UTC),
  ustawione `stopAt` i stan poda na koniec zadania.
- Na podzie wyrocznia PyTorch też jest w wersji CPU, a TF32 jest wyłączone (`CUPY_TF32=0`). Wyniki float32 mieszczą się więc
  w tych samych tolerancjach. `--basetemp` nie jest tam potrzebne.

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
4. `torch` i `sklearn` są **wyłącznie zależnościami testowymi** — nigdy nie importuj ich w `lunarlearn/`.
5. Małe kształty, stały seed, CPU i float64 domyślnie (fixtures w `tests/conftest.py`). Mixed precision
   testujemy tylko w testach `amp`.
6. Markery pytest: `slow` (> ~2 s, trening/zbieżność), `gpu` (wymaga CuPy), `network` (pobiera dane).
   Domyślny `pytest` ma działać w < 2 min.
7. Struktura `tests/` odzwierciedla pakiet: `lunarlearn/nn/layers/dense.py` → `tests/nn/layers/test_dense.py`.
   Dla dużych rodzin (110 operacji, optymalizatory, schedulery) używaj testów tabelarycznych
   (`pytest.mark.parametrize` po rejestrze specyfikacji).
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
1. Uruchom szybkie testy (`pytest`) i `ruff check`. Podaj wynik (liczby passed/failed/xfailed).
2. Zaktualizuj `docs/STATUS.md`: §1 (następne zadanie), poziomy modułów, zamknięte/nowe `K-xxx`,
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
