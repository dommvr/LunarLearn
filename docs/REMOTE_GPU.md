# Zdalne GPU — RTX 4090 na RunPod (D-087)

Lokalna karta GTX 1060 (Pascal, sm_61) nie ma Tensor Cores. AMP nic na niej nie przyspiesza:
w F3.6 epoka CIFAR-10 trwała 357 s z AMP i 343 s bez niego. Dłuższe treningi trwają tam dziesiątki minut.
Do takich przebiegów służy pod RunPod z RTX 4090 (Ada, sm_89).

**Model pracy: agent lokalnie, pod jako runner.** Claude Code i Codex pracują w repo na Windowsie.
Skrypt `scripts/remote_gpu.py` kopiuje drzewo robocze na pod, razem z niezacommitowanymi zmianami,
i uruchamia tam komendę przez SSH. Git, commity i STATUS.md zostają lokalnie. GPU nie jest opłacane,
kiedy agent myśli, bo pod można trzymać zatrzymany poza zadaniami, które go potrzebują.
Agent nie potrzebuje na podzie kluczy API.

Zasady dla agentów: AGENTS.md §4.1. Ten plik opisuje kroki właściciela i działanie skryptu.

---

## 1. Jednorazowo: konto, klucz SSH i pod (właściciel)

1. **Konto RunPod** i doładowanie salda. RunPod rozlicza z przedpłaconego salda, więc wyłączone
   automatyczne doładowanie ogranicza ryzyko kosztów.
2. **Osobny klucz SSH bez hasła**, tylko dla poda. Agent łączy się w trybie `BatchMode`, więc nie wpisze hasła.
   W PowerShellu:
   ```powershell
   ssh-keygen -t ed25519 -f $HOME\.ssh\runpod_lunarlearn -N '""' -C lunarlearn-runpod
   Get-Content $HOME\.ssh\runpod_lunarlearn.pub
   ```
   Wypisany klucz publiczny wklej w RunPod: *Settings → SSH Public Keys*. Klucz trafia do podów tworzonych później.
3. **Pod:** *Pods → Deploy*.
   - GPU: **RTX 4090**, 1 sztuka. Secure Cloud jest droższy i stabilniejszy, Community Cloud tańszy.
   - Template: **RunPod PyTorch** (dowolna wersja 2.x). Potrzebny jest tylko serwer SSH i otwarty port TCP 22,
     bo środowisko instaluje `setup` niezależnie od obrazu.
   - Jeśli kreator ma filtr wersji CUDA, wybierz **≥ 12.6** (sterownik zgodny z CuPy ze `setup`).
   - **Volume disk** (montowany w `/workspace`): ok. **30 GB**. Środowisko zajmuje kilka GB, a zbiory danych i logi
     resztę. Ten dysk przetrwa zatrzymanie poda, ale znika razem z usuniętym podem (*Terminate*).
     Jeśli zamierzasz często usuwać pody, utwórz zamiast tego **Network Volume** i podepnij go jako `/workspace`.
   - Container disk zostaw domyślny. Jest czyszczony przy każdym zatrzymaniu, dlatego `setup` niczego na nim nie trzyma.
   - Pod musi mieć **publiczne IP z wystawionym portem TCP** (w Connect widać „SSH over exposed TCP”).
     Proxy `ssh.runpod.io` nie wystarczy, bo nie przenosi danych przez stdin, a `sync` z tego korzysta.
4. Po starcie: *Connect → SSH over exposed TCP*. Zapisz IP i port, np. `ssh root@203.0.113.7 -p 22114 -i ...`.

## 2. Jednorazowo: `~/.ssh/config` (właściciel)

Plik `C:\Users\<użytkownik>\.ssh\config` (utwórz, jeśli go nie ma). Alias `lunarlearn-gpu` jest wartością domyślną skryptu:

```
Host lunarlearn-gpu
    HostName 203.0.113.7
    Port 22114
    User root
    IdentityFile ~/.ssh/runpod_lunarlearn
    IdentitiesOnly yes
    StrictHostKeyChecking accept-new
    UserKnownHostsFile ~/.ssh/known_hosts_lunarlearn_gpu
    ServerAliveInterval 30
    ServerAliveCountMax 4
```

`HostName` i `Port` wpisz z kroku 1.4. `accept-new` przyjmuje klucz hosta przy pierwszym połączeniu bez pytania,
a osobny plik `known_hosts` łatwo usunąć po utworzeniu nowego poda (§6).
Sprawdź połączenie: `ssh lunarlearn-gpu nvidia-smi`. Powinna pojawić się karta RTX 4090.

## 3. Jednorazowo: konfiguracja agentów (prompty)

Najpierw Claude Code (instaluje środowisko na podzie i zapisuje weryfikację w STATUS.md), potem Codex.
Pod musi działać, a `ssh lunarlearn-gpu nvidia-smi` musi przechodzić.

### 3.1. Claude Code — uprawnienia, instalacja środowiska na podzie, weryfikacja

**Agent · effort:** Claude Code · medium

```text
Zadanie S (setup, poza kolejką PLAN.md): uruchomienie zdalnego GPU (D-087). Przeczytaj docs/REMOTE_GPU.md, AGENTS.md §4.1
i scripts/remote_gpu.py. Nie zmieniaj kodu w lunarlearn/, testów ani skryptów w scripts/.

1. Uprawnienia: w .claude/settings.local.json (plik lokalny, ignorowany przez git) dopisz reguły, które pozwalają bez pytania
   uruchamiać `python scripts/remote_gpu.py` z dowolnymi argumentami, w narzędziach Bash i PowerShell. Zachowaj istniejące reguły.
   Nie dodawaj szerszych reguł (całe `ssh` albo `python`). Jeśli piaskownica blokuje sieć albo ssh, dodaj wyjątek tylko dla tej komendy.
2. `python scripts/remote_gpu.py check`. Kod 255 oznacza brak połączenia: przerwij i opisz komunikat ssh, nie zmieniaj ~/.ssh/config
   (to krok właściciela). Kod 3 oznacza brak środowiska: przejdź do pkt 3.
3. `python scripts/remote_gpu.py setup`. Instalacja trwa kilka minut, więc uruchom ją w tle narzędzia i poczekaj na koniec.
   Potem ponownie `check`. Jeśli `setup` albo skrypt zawiedzie, nie poprawiaj go: przerwij i opisz błąd z pełnym komunikatem.
4. `python scripts/remote_gpu.py run -- pytest -m gpu -q` i `python scripts/remote_gpu.py run -- pytest -q`. Porównaj z ostatnimi
   wynikami w STATUS.md §1. Nie naprawiaj porażek, których nie ma lokalnie. Zapisz je jako K: test, plik:linia, różnica wartości i tolerancja.
   Mogą wynikać z innej numeryki fp16 na Tensor Cores albo być prawdziwymi błędami.
5. Sprawdź tryb w tle: `start S-remote-smoke -- python -c "import cupy; print(cupy.cuda.runtime.getDeviceProperties(0)['name'])"`,
   potem `status` i `log S-remote-smoke`.
6. STATUS.md: uzupełnij sekcję „Środowisko zdalnego GPU (D-087)”: GPU, sterownik, CUDA, Python, CuPy, PyTorch, wyniki i czasy obu
   zestawów, data. W §1 zmień wiersz „Zdalne GPU” na zweryfikowane. Dopisz nowe K i Z, jeśli są.
7. Commit samego docs/STATUS.md: "infra: Verify the remote GPU pod" (AGENTS.md §3). Nie commituj .claude/settings.local.json.
Raport: zmienione reguły uprawnień, wyniki testów, nowe K i Z, przypomnienie, że pod można zatrzymać.
```

### 3.2. Codex — uprawnienia i test połączenia

**Agent · effort:** Codex · medium

```text
Zadanie S (konfiguracja lokalna, bez zmian w repo): przygotuj swoje środowisko do pracy ze zdalnym GPU (D-087).
Przeczytaj AGENTS.md §4.1 i docs/REMOTE_GPU.md. Nie zmieniaj plików repozytorium i nie commituj.

1. Sprawdź swoją konfigurację: ~/.codex/config.toml oraz reguły komend (np. ~/.codex/rules/), jeśli Twoja wersja ich używa.
   Ustal tryb piaskownicy, politykę zatwierdzeń i dostęp do sieci.
2. Komenda `python scripts/remote_gpu.py <podkomenda> ...` uruchamiana w tym repo ma łączyć się przez ssh z hostem `lunarlearn-gpu`
   bez ręcznego zatwierdzania każdego wywołania. Wybierz najwęższą zmianę, jaką obsługuje Twoja wersja: najlepiej regułę dla prefiksu
   tej komendy. Dopiero gdy jej nie ma, włącz dostęp do sieci w trybie workspace-write (`[sandbox_workspace_write] network_access = true`).
   Nie wyłączaj całej piaskownicy i nie zezwalaj na dowolne `ssh` albo `python`. Przed zapisem pokaż planowaną zmianę i poczekaj na moją zgodę.
3. Uruchom `python scripts/remote_gpu.py check` i `python scripts/remote_gpu.py status`. Kod 255: opisz komunikat ssh, nie zmieniaj
   ~/.ssh/config. Kod 3: środowisko na podzie nie istnieje; zgłoś to i nie uruchamiaj `setup` (robi to zadanie z docs/REMOTE_GPU.md §3.1).
   Jeśli zmiana konfiguracji zadziała dopiero po restarcie, napisz mi to, a po restarcie powtórzę pkt 3.
Raport: zmienione pliki konfiguracji (ścieżka i różnica) oraz wynik `check`.
```

## 4. Każda sesja z podem (właściciel)

Prompty, które potrzebują poda, mają w linii „Agent · effort” dopisek **pod RTX 4090** (PLAN.md).

1. Przed wklejeniem promptu: RunPod → pod → *Start*. Poczekaj na stan *Running*.
2. Po wznowieniu RunPod zwykle daje **nowe IP i port**. Sprawdź *Connect* i w razie potrzeby popraw `HostName`/`Port`
   w `~/.ssh/config`. Szybki test: `python scripts/remote_gpu.py check`.
3. Wklej prompt zadania.
4. Po raporcie agenta: `python scripts/remote_gpu.py status` nie powinien pokazywać działających zadań.
   Potem *Stop* poda. Zatrzymany pod nie płaci za GPU, tylko za dysk.

## 5. Jak działa skrypt

| Komenda | Co robi |
|---|---|
| `check` | Połączenie, GPU i sterownik, wersje Pythona, CuPy i PyTorcha, test mnożenia fp16, wolne miejsce, działające zadania |
| `setup` | `sync`, potem `scripts/remote_gpu_setup.sh` na podzie. Można powtarzać, bo pomija zrobione kroki i aktualizuje pakiety |
| `sync` | Kasuje kopię `/workspace/LunarLearn` i wgrywa pliki z `git ls-files --cached --others --exclude-standard`. Pomija `lunarlearn/tekst.txt` |
| `run -- CMD` | `sync` i komenda w kopii. Wyjście na bieżąco, kod wyjścia jak zdalnie. `--no-sync` pomija sync |
| `start NAZWA -- CMD` | `sync`, kopia do `/workspace/runs/NAZWA/src`, komenda w tle przez `setsid nohup`. Przeżywa rozłączenie SSH |
| `status` | Zadania w tle: `running`, `exit N`, `stopped` albo `killed` (proces zniknął bez kodu wyjścia, np. po restarcie poda) |
| `log NAZWA [--tail N]` | Wersja kodu (`<sha> (clean)` albo `<sha> + uncommitted changes`) i koniec `log.txt` |
| `stop NAZWA` | Zatrzymuje całą grupę procesów zadania |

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

Zmienne środowiskowe skryptu: `LUNAR_GPU_HOST` (alias SSH, domyślnie `lunarlearn-gpu`), `LUNAR_GPU_ROOT`
(domyślnie `/workspace`) i `LUNAR_GPU_SSH` (klient SSH, służy też do testowania skryptu bez poda).

## 6. Problemy

| Objaw | Przyczyna i rozwiązanie |
|---|---|
| `check` kończy się kodem 255, `Connection refused` albo `timed out` | Pod zatrzymany albo zmieniły się IP i port. Sprawdź *Connect* i popraw `~/.ssh/config` |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | Nowy pod pod starym adresem. Usuń `~/.ssh/known_hosts_lunarlearn_gpu` |
| `Permission denied (publickey)` | Klucz dodany w RunPod po utworzeniu poda. Utwórz pod od nowa albo dopisz klucz do `/root/.ssh/authorized_keys` |
| `check` kończy się kodem 3, brak `lunarlearn-env.sh` | Nowy pod albo nowy wolumen. `python scripts/remote_gpu.py setup` |
| Po *Start* pod nie ma GPU | Maszyna jest zajęta przez innego użytkownika. Poczekaj albo utwórz pod w innym miejscu (z Network Volume dane zostają) |
| Zadanie w stanie `killed` | Pod zatrzymano w trakcie albo proces padł bez kodu wyjścia. Przeczytaj `log` |
| `$'\r': command not found` | Skrypt `.sh` z końcami linii CRLF. `.gitattributes` wymusza LF, więc po `git checkout` problem nie powinien wrócić |

## 7. Koszty

Płatna jest każda godzina działania poda, także gdy GPU stoi. Zatrzymany pod płaci tylko za dysk.
Ceny sprawdzaj w RunPod; 4090 kosztuje kilkadziesiąt centów za godzinę, a Community Cloud jest tańszy od Secure.
Agent kończy zadanie bez działających zadań w tle i przypomina o zatrzymaniu poda (AGENTS.md §4.1).
Pod zatrzymuje właściciel.
