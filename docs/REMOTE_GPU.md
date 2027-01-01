# Zdalne GPU — RTX 4090 na RunPod (D-087, D-088, D-090)

Lokalna karta GTX 1060 (Pascal, sm_61) nie ma Tensor Cores. AMP nic na niej nie przyspiesza:
w F3.6 epoka CIFAR-10 trwała 357 s z AMP i 343 s bez niego. Dłuższe treningi trwają tam dziesiątki minut.
Do takich przebiegów służy pod RunPod z RTX 4090 (Ada, sm_89).

**Model pracy: agent lokalnie, pod jako runner.** Claude Code i Codex pracują w repo na Windowsie.
Skrypt `scripts/remote_gpu.py` kopiuje drzewo robocze na pod, razem z niezacommitowanymi zmianami,
i uruchamia tam komendy przez SSH. Git, commity i STATUS.md zostają lokalnie.

**Tworzenie i zatrzymywanie poda: właściciel, ręcznie (D-090, zmienia D-088 i D-089).** Zatrzymanego poda nie da się
ponownie uruchomić, bo jest przypięty do hosta, a karty tego hosta szybko zajmuje ktoś inny. Dzieje się tak także z Network Volume.
Dlatego przed każdym zadaniem z dopiskiem „pod RTX 4090” właściciel tworzy nowy pod na Network Volume
ze środowiskiem (§5). Pod zatrzymuje albo usuwa sam, po raporcie agenta. Agent nie włącza ani nie zatrzymuje poda.
Przez hostowany serwer MCP RunPod (`https://mcp.runpod.io/`) tylko odczytuje stan i adres poda. Na podzie nie ma żadnych kluczy API.

Zasady dla agentów: AGENTS.md §4.1. Ten plik opisuje kroki właściciela i działanie skryptu.

---

## 1. Jednorazowo: konto, klucz SSH i pod (właściciel)

1. **Konto RunPod** i doładowanie salda. RunPod rozlicza z przedpłaconego salda. Wyłącz automatyczne doładowanie,
   a saldo stanie się górnym limitem kosztów, także gdy pod zostanie włączony na noc.
2. **Osobny klucz SSH bez hasła**, tylko dla poda. Agent łączy się w trybie `BatchMode`, więc nie wpisze hasła.
   W PowerShellu:
   ```powershell
   ssh-keygen -t ed25519 -f $HOME\.ssh\runpod_lunarlearn -N '""' -C lunarlearn-runpod
   Get-Content $HOME\.ssh\runpod_lunarlearn.pub
   ```
   Wypisany klucz publiczny wklej w RunPod: *Settings → SSH Public Keys*. Klucz trafia do podów tworzonych później.
3. **Pod:** *Pods → Deploy*.
   - GPU: **RTX 4090**, 1 sztuka. Secure Cloud jest droższy i stabilniejszy, Community Cloud tańszy.
   - Nazwa poda: `lunarlearn-gpu` (ułatwia rozpoznanie; agent i tak działa po ID).
   - Template: **RunPod PyTorch** (dowolna wersja 2.x). Potrzebny jest tylko serwer SSH i otwarty port TCP 22,
     bo środowisko instaluje `setup` niezależnie od obrazu.
   - Jeśli kreator ma filtr wersji CUDA, wybierz **≥ 12.6** (sterownik zgodny z CuPy ze `setup`).
   - **Network Volume** podpięty jako `/workspace` (D-090). Obecny wolumen: `77rwos9kxi` w **EU-RO-1**, ze środowiskiem
     zainstalowanym 2026-12-17. Pod musi powstać w tym samym data center co wolumen. Środowisko, zbiory danych i logi zadań
     w tle przetrwają usunięcie poda, więc nowy pod nie potrzebuje `setup`. Nie używaj zwykłego Volume disk, bo znika z podem.
   - Container disk zostaw domyślny. Jest czyszczony przy każdym zatrzymaniu, dlatego `setup` niczego na nim nie trzyma.
   - Pod musi mieć **publiczne IP z wystawionym portem TCP** (w Connect widać „SSH over exposed TCP”).
     Proxy `ssh.runpod.io` nie wystarczy, bo nie przenosi danych przez stdin, a `sync` z tego korzysta.
4. Po starcie: *Connect → SSH over exposed TCP*. Zapisz IP i port, np. `ssh root@203.0.113.7 -p 22114 -i ...`.
   ID poda widać w nazwie i adresie strony poda. W repo zapisz oba
   (plik `.remote_gpu/state.json`, ignorowany przez git):
   ```powershell
   python scripts/remote_gpu.py pod --id <ID poda>
   python scripts/remote_gpu.py pod --address 203.0.113.7 22114
   ```
   Agent może działać tylko na podzie o tym ID. Przy każdym nowym podzie zapisz jego ID i adres tak samo (§5).

## 2. Jednorazowo: `~/.ssh/config` (właściciel)

Plik `C:\Users\<użytkownik>\.ssh\config` (utwórz, jeśli go nie ma). Alias `lunarlearn-gpu` jest wartością domyślną skryptu.
Daje użytkownika i klucz. Adres z `pod --address` nadpisuje `HostName` i `Port`, a skrypt sam podaje
plik `known_hosts` (`.remote_gpu/known_hosts`), więc w configu wystarczy:

```
Host lunarlearn-gpu
    HostName 203.0.113.7
    Port 22114
    User root
    IdentityFile ~/.ssh/runpod_lunarlearn
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 4
```

`HostName` i `Port` służą tylko Tobie do ręcznego `ssh lunarlearn-gpu` i mogą się zdezaktualizować.
Bieżący adres pokazuje `python scripts/remote_gpu.py pod`.
Sprawdź połączenie: `python scripts/remote_gpu.py check`. Kod 3 i komunikat o braku `lunarlearn-env.sh` są tu w porządku,
bo środowisko zainstaluje prompt z §4.1.

## 3. Jednorazowo: serwer MCP RunPod w obu agentach (właściciel)

Dodajemy sam serwer MCP, bez pluginu `runpod-plugins-official`. Plugin dokłada skille, które aktualizują się same
i podpowiadają działania sprzeczne z AGENTS.md §4.1 (np. tworzenie podów). Logowanie OAuth („Sign in with Runpod”)
nie zostawia klucza API na dysku. Serwer działa z uprawnieniami konta, więc ograniczenia ustawiają prompty z §4.

- **Claude Code** — w terminalu, w katalogu repo:
  ```powershell
  claude mcp add --transport http runpod https://mcp.runpod.io/
  ```
  Bez `--scope` serwer jest dostępny tylko w tym projekcie. Potem w Claude Code: `/mcp` → `runpod` → zaloguj się
  w przeglądarce.
- **Codex**:
  ```powershell
  codex mcp add runpod --url https://mcp.runpod.io/
  codex mcp login runpod
  ```
  Jeśli Twoja wersja nie ma `codex mcp login`, sprawdź `codex mcp --help`. W ostateczności użyj klucza API
  w zmiennej środowiskowej zamiast w pliku konfiguracji.

Polecenia mogą się różnić między wersjami. Jeśli któreś nie działa, sprawdź `--help` albo dokumentację RunPod MCP.

## 4. Jednorazowo: konfiguracja agentów (prompty)

Najpierw Claude Code (instaluje środowisko na podzie i zapisuje weryfikację w STATUS.md), potem Codex.
Wcześniej wykonaj §1–§3 i utwórz pod według §5 pkt 1. Agent go nie włącza ani nie zatrzymuje (D-090).
Prompt §4.1 jest potrzebny tylko przy nowym, pustym Network Volume. Wolumen `77rwos9kxi` ma już środowisko.

### 4.1. Claude Code — uprawnienia, MCP, instalacja środowiska na podzie, weryfikacja

**Agent · effort:** Claude Code · medium

```text
Zadanie S (setup, poza kolejką PLAN.md): uruchomienie zdalnego GPU (D-087, D-088). Przeczytaj docs/REMOTE_GPU.md, AGENTS.md §4.1
i scripts/remote_gpu.py. Nie zmieniaj kodu w lunarlearn/, testów ani skryptów w scripts/.

1. Uprawnienia w .claude/settings.local.json (plik lokalny, ignorowany przez git). Zachowaj istniejące reguły.
   a) Bez pytania: `python scripts/remote_gpu.py` z dowolnymi argumentami, w narzędziach Bash i PowerShell. Nie dodawaj szerszych
      reguł (całe `ssh` albo `python`). Jeśli piaskownica blokuje sieć albo ssh, dodaj wyjątek tylko dla tej komendy.
   b) Wypisz wszystkie narzędzia serwera MCP `runpod`. Bez pytania (allow): narzędzia tylko do odczytu.
      Zablokuj (deny) każde narzędzie, które włącza, zatrzymuje, tworzy, usuwa, kończy (terminate) albo zmienia pody, wolumeny, szablony,
      endpointy, sekrety, rejestry, klastry i ustawienia konta (D-090). Narzędzie do uruchamiania komend w podzie (np. `exec-pod`) też zablokuj,
      bo komendy idą przez skrypt. Narzędzia niejasne zostaw z pytaniem (bez reguły).
   Jeśli serwer `runpod` nie jest dostępny albo nie jest zalogowany, przerwij i zgłoś to (krok właściciela, docs/REMOTE_GPU.md §3).
2. `python scripts/remote_gpu.py pod`. Bez ID poda przerwij i zgłoś.
3. Sprawdź poda wg AGENTS.md §4.1 („Przed przebiegami”): stan i adres przez MCP, `check --wait 300`.
   Kod 3 oznacza brak środowiska: `python scripts/remote_gpu.py setup`. Instalacja trwa kilka minut, więc uruchom ją w tle narzędzia
   i poczekaj. Potem ponownie `check`. Jeśli `setup` albo skrypt zawiedzie, nie poprawiaj go: opisz błąd z pełnym komunikatem
   i przerwij.
4. `python scripts/remote_gpu.py run -- pytest -m gpu -q` i `python scripts/remote_gpu.py run -- pytest -q`. Porównaj z ostatnimi
   wynikami w STATUS.md §1. Nie naprawiaj porażek, których nie ma lokalnie. Zapisz je jako K: test, plik:linia, różnica wartości i tolerancja.
   Mogą wynikać z innej numeryki fp16 na Tensor Cores albo być prawdziwymi błędami.
5. Tryb w tle: `start S-remote-smoke -- python -c "import cupy; print(cupy.cuda.runtime.getDeviceProperties(0)['name'])"`, potem `status`
   i `log S-remote-smoke`. Sprawdź `stop` na zadaniu `start S-remote-stop -- sleep 600`: po `stop` `status` ma pokazać `stopped`,
   a `ps` w `run --no-sync -- ps aux` nie może pokazywać procesu `sleep 600`.
6. Nie zatrzymuj poda (D-090). Sprawdź, że `status` nie pokazuje działających zadań.
7. STATUS.md, sekcja „Środowisko zdalnego GPU (D-087)”: GPU, sterownik, CUDA, Python, CuPy, PyTorch, ID wolumenu i data center, wyniki
   i czasy obu zestawów, data, wynik pkt 5. Dopisz dokładne nazwy narzędzi MCP do odczytu stanu i adresu poda, a także pola odpowiedzi
   z IP i portem zmapowanym na 22/tcp. Wymień narzędzia zablokowane. W §1 zmień wiersz „Zdalne GPU”
   na zweryfikowane. Dopisz nowe K i Z, jeśli są.
8. Commit samego docs/STATUS.md: "infra: Verify the remote GPU pod and RunPod MCP" (AGENTS.md §3). Nie commituj .claude/settings.local.json.
Raport: zmienione reguły uprawnień, wyniki testów, czas przebiegów na podzie (od–do, UTC) i stan poda na koniec, nowe K i Z.
```

### 4.2. Codex — uprawnienia, MCP i połączenie z podem

**Agent · effort:** Codex · medium

```text
Zadanie S (konfiguracja lokalna, bez zmian w repo): przygotuj swoje środowisko do pracy ze zdalnym GPU (D-087, D-088).
Przeczytaj AGENTS.md §4.1, docs/REMOTE_GPU.md i w docs/STATUS.md sekcję „Środowisko zdalnego GPU (D-087)”, gdzie są nazwy narzędzi MCP.
Nie zmieniaj plików repozytorium i nie commituj.

1. Sprawdź swoją konfigurację: ~/.codex/config.toml oraz reguły komend (np. ~/.codex/rules/), jeśli Twoja wersja ich używa.
   Ustal tryb piaskownicy, politykę zatwierdzeń, dostęp do sieci i stan serwera MCP `runpod` (zalogowany?).
2. Komenda `python scripts/remote_gpu.py <podkomenda> ...` uruchamiana w tym repo ma łączyć się przez ssh bez ręcznego zatwierdzania
   każdego wywołania. Wybierz najwęższą zmianę, jaką obsługuje Twoja wersja: najlepiej regułę dla prefiksu tej komendy. Dopiero gdy jej
   nie ma, włącz dostęp do sieci w trybie workspace-write (`[sandbox_workspace_write] network_access = true`). Nie wyłączaj całej
   piaskownicy i nie zezwalaj na dowolne `ssh` albo `python`.
3. Serwer MCP `runpod`: jeśli Twoja wersja obsługuje listę dozwolonych narzędzi serwera (np. `enabled_tools`), zostaw tylko narzędzia
   do odczytu (D-090: agent nie włącza ani nie zatrzymuje poda). W przeciwnym razie zablokuj narzędzia włączające, zatrzymujące,
   tworzące, usuwające, kończące i zmieniające zasoby, w tym `pod-action`, oraz `exec-pod` (np. `disabled_tools`). Gdy żadna z tych opcji nie istnieje, napisz to w raporcie: wtedy granice wyznacza tylko AGENTS.md §4.1.
   Przed zapisem zmian z pkt 2 i 3 pokaż je i poczekaj na moją zgodę.
4. Sprawdź połączenie z podem, który utworzyłem: `python scripts/remote_gpu.py pod`, stan i adres poda przez MCP wg AGENTS.md §4.1,
   `check --wait 300`, `status`. Nie włączaj ani nie zatrzymuj poda (D-090). Kod 255 po odświeżeniu adresu: opisz komunikat ssh i przerwij.
   Kod 3: zgłoś to i nie uruchamiaj `setup` (robi to zadanie z docs/REMOTE_GPU.md §4.1). Jeśli zmiana konfiguracji zadziała dopiero
   po restarcie, napisz mi to, a po restarcie powtórzę pkt 4.
Raport: zmienione pliki konfiguracji (ścieżka i różnica), wynik `check`, stan poda na koniec.
```

## 5. Na co dzień (właściciel)

Prompty, które potrzebują poda, mają w linii „Agent · effort” dopisek **pod RTX 4090** (PLAN.md).
Pod tworzysz i zatrzymujesz sam (D-090). Agent go nie włącza ani nie zatrzymuje.

1. **Nowy pod przed zadaniem.** *Pods → Deploy* w data center wolumenu (EU-RO-1), z Network Volume `77rwos9kxi` jako `/workspace`.
   Pozostałe ustawienia jak w §1 pkt 3. Stary, zatrzymany pod zwykle nie wystartuje, bo jest przypięty do zajętego hosta,
   więc go nie wznawiaj. Usuń go (*Terminate*), żeby nie płacić za jego dysk kontenera. Wolumen zostaje.
2. **Zapisz ID i adres** nowego poda (*Connect → SSH over exposed TCP*). Najprościej wklej agentowi jedną linię, samą albo przed promptem zadania:
   ```
   [POD]: <ID poda>, ssh root@<IP> -p <PORT> -i ~/.ssh/id_ed25519
   ```
   Agent poprawi `HostName` i `Port` w `~/.ssh/config` oraz zapisze ID i adres skryptem (AGENTS.md §4.1, D-261). Ścieżkę po `-i` pomija, bo klucz podaje config.
   Potem uruchomi `check` i napisze `Połączenie: JEST` albo `Połączenie: BRAK` (D-277).
   Ręcznie zrobisz to samo tak:
   ```powershell
   python scripts/remote_gpu.py pod --id <ID poda>
   python scripts/remote_gpu.py pod --address <IP> <PORT>
   python scripts/remote_gpu.py check
   ```
   Opcjonalnie popraw `HostName` i `Port` w `~/.ssh/config` (§2). Skrypt ich nie potrzebuje, bo adres z `pod --address` ma pierwszeństwo.
3. Wklej prompt zadania.
4. **Po raporcie** sprawdź, czy `status` nie pokazuje działających zadań, i zatrzymaj albo usuń pod w konsoli RunPod.
   Włączony pod kosztuje każdą godzinę, także gdy agent już skończył.

## 6. Jak działa skrypt

| Komenda | Co robi |
|---|---|
| `pod [--id ID] [--address IP PORT]` | Pokazuje albo zapisuje ID poda i bieżący adres SSH w `.remote_gpu/state.json`. Nowy adres czyści `.remote_gpu/known_hosts` |
| `check [--wait SEC]` | Połączenie, GPU i sterownik, model procesora hosta i `nproc`, wersje Pythona, CuPy i PyTorcha, test mnożenia fp16, wolne miejsce, działające zadania. `--wait` ponawia połączenie co 10 s |
| `setup` | `sync`, potem `scripts/remote_gpu_setup.sh` na podzie. Można powtarzać, bo pomija zrobione kroki i aktualizuje pakiety |
| `sync` | Kasuje kopię `/workspace/LunarLearn` i wgrywa pliki z `git ls-files --cached --others --exclude-standard`. Pomija `lunarlearn/tekst.txt` |
| `run -- CMD` | `sync` i komenda w kopii. Wyjście na bieżąco, kod wyjścia jak zdalnie. `--no-sync` pomija sync |
| `start NAZWA -- CMD` | `sync`, kopia do `/workspace/runs/NAZWA/src`, komenda w tle przez `setsid nohup`. Przeżywa rozłączenie SSH |
| `status` | Zadania w tle: `running`, `exit N`, `stopped` albo `killed` (proces zniknął bez kodu wyjścia, np. po zatrzymaniu poda) |
| `log NAZWA [--tail N]` | Wersja kodu (`<sha> (clean)` albo `<sha> + uncommitted changes`) i koniec `log.txt` |
| `stop NAZWA` | Zatrzymuje całą grupę procesów zadania |

**Klucz hosta.** Po zatrzymaniu RunPod czyści dysk kontenera, więc wznowiony pod może mieć nowy adres i nowy klucz hosta SSH.
Dlatego `pod --address` czyści `.remote_gpu/known_hosts`, a pierwsze połączenie po starcie przyjmuje klucz, który pod wtedy przedstawi
(trust on first use, `StrictHostKeyChecking=accept-new`). Zmiana klucza bez nowego startu nadal przerywa połączenie.

Układ na podzie (wszystko na trwałym dysku `/workspace`):

```
/workspace/miniforge3/          conda z envem lunarlearn (Python 3.12)
/workspace/lunarlearn-env.sh    PATH, MYML_DATA, CUPY_CACHE_DIR, PIP_CACHE_DIR, CUPY_TF32=0, PYTHONUNBUFFERED=1
/workspace/LunarLearn/          kopia drzewa roboczego (podmieniana przy każdym sync), instalacja editable
/workspace/runs/<nazwa>/        src/, log.txt, command.txt, source.txt, started, pid, exit_code
/workspace/cache/datasets/      zbiory danych (MYML_DATA), pobierane raz
```

Środowisko instaluje się tak samo jak lokalnie (AGENTS.md §4): najpierw PyTorch CPU (tylko wyrocznia w testach),
potem `cupy-cuda12x[ctk]` z `cuda-toolkit[nvjitlink]==12.6.2` (biblioteki CUDA z pip, obraz nie potrzebuje toolkitu),
na końcu `pip install -e ".[dev]"`. CuPy domyślnie nie używa TF32. Plik środowiska ustawia to jawnie, żeby wyniki float32
mieściły się w tych samych tolerancjach co na GTX 1060.

Przy każdym czasie z GPU zapisz w STATUS.md model procesora hosta, a dla poda także wynik `nproc`.
Obie wartości podaje `check` w sekcji `Host CPU`. Gdy którejś brakuje, skrypt wypisuje `unknown` i kontynuuje.
Na tej samej karcie czas kroku może się różnić ponad dwukrotnie zależnie od procesora (F7.18).

**Wątki BLAS na CPU poda (Z-163).** Kontener widzi wszystkie CPU hosta (np. 32), a limit cgroup daje mu czas mniejszej liczby (np. 13,6).
Bez ograniczenia OpenBLAS uruchamia 32 wątki, które czekają na siebie nawzajem. Przed każdą komendą `check`, `run` i `start` skrypt ustawia więc
`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` i `MKL_NUM_THREADS` na limit z cgroup zaokrąglony w dół, co najmniej 1
(v2: `/sys/fs/cgroup/cpu.max`, v1: `cpu/cpu.cfs_quota_us` i `cpu/cpu.cfs_period_us`). Bez limitu nic nie zmienia, a zmiennej już ustawionej
(np. w `lunarlearn-env.sh`) nie nadpisuje. Inną liczbę dla jednej komendy ustawia `run -- env OPENBLAS_NUM_THREADS=4 python ...`.

Zmienne środowiskowe skryptu: `LUNAR_GPU_HOST` (alias SSH, domyślnie `lunarlearn-gpu`), `LUNAR_GPU_ROOT`
(domyślnie `/workspace`) i `LUNAR_GPU_SSH` (klient SSH, służy też do testowania skryptu bez poda).

## 7. Problemy

| Objaw | Przyczyna i rozwiązanie |
|---|---|
| `check` kończy się kodem 255, `Connection refused` albo `timed out` | Pod zatrzymany albo zapisany adres jest nieaktualny. Agent odczytuje stan i adres przez MCP i zapisuje adres przez `pod --address`. Zatrzymanego poda nie włącza, tylko zgłasza to właścicielowi (D-090) |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | Pod wystartował ponownie, a adres nie został zapisany. Uruchom `pod --address` z bieżącym adresem |
| `Permission denied (publickey)` | Klucz dodany w RunPod po utworzeniu poda. Utwórz pod od nowa albo dopisz klucz do `/root/.ssh/authorized_keys` |
| `check` kończy się kodem 3, brak `lunarlearn-env.sh` | Nowy pod albo nowy wolumen. `python scripts/remote_gpu.py setup` |
| `ModuleNotFoundError` albo testy pominięte z powodu brakującego pakietu | Pakiet doszedł do `pyproject.toml` po ostatnim `setup`. Uruchom `python scripts/remote_gpu.py setup`, gdy nie działają zadania w tle (D-226) |
| Start poda: 400 „not enough free GPUs on the host machine” | Zatrzymany pod jest przypięty do hosta, a jego karty zajął ktoś inny. Tak jest też z Network Volume (Z-092). Utwórz nowy pod na tym samym wolumenie (§5) i zapisz jego ID i adres |
| Agent nie widzi narzędzi `runpod` | Serwer niedodany albo wylogowany. Powtórz §3 (`/mcp` w Claude Code, `codex mcp login runpod`) |
| Zadanie w stanie `killed` | Pod zatrzymano w trakcie albo proces padł bez kodu wyjścia. Przeczytaj `log` |
| `$'\r': command not found` | Skrypt `.sh` z końcami linii CRLF. `.gitattributes` wymusza LF, więc po `git checkout` problem nie powinien wrócić |

## 8. Koszty

Płatna jest każda godzina działania poda, także gdy GPU stoi. Zatrzymany pod płaci tylko za dysk kontenera, a Network Volume
jest płatny osobno, za każdy GB miesięcznie. Ceny sprawdzaj w RunPod; 4090 kosztuje kilkadziesiąt centów za godzinę,
a Community Cloud jest tańszy od Secure.
Pod tworzysz tuż przed zadaniem i zatrzymujesz albo usuwasz zaraz po raporcie (D-090). Agent go nie zatrzymuje. W raporcie podaje
czasy swoich przebiegów i to, czy zostawił działające zadania w tle. Przy tworzeniu poda możesz w konsoli ustawić automatyczne
zatrzymanie, jeśli kreator to oferuje. Saldo bez automatycznego doładowania ogranicza najgorszy przypadek.
