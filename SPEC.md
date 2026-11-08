# GA Rocket Lab — Specificație de implementare

> Document pentru implementare (se dă direct unui model de cod).
> Limba documentului: română. **Codul, comentariile, numele din cod și tot textul din interfață: engleză.**
> Când ceva nu e acoperit aici, alege varianta cea mai simplă care respectă §0 și notează decizia în `DECISIONS.md`.

---

## 0. Context, scop, decizii fixate

- Materie: **Sisteme Evolutive (ES)**, anul 1, semestrul 1. Tema echipei: **Genetic Algorithms**.
- Fiecare echipă prezintă o metaeuristică și o aplicație care o folosește. Echipa anterioară (Hybrid GA + SA pentru TSP) a pus ștacheta: **comparații corecte, la buget egal, pe 30 de rulări, cu teste statistice.**
- Proiectul: **aplicație desktop, o singură fereastră principală**, în care un **algoritm genetic scris de noi** antrenează **o rețea neuronală scrisă de noi** să aterizeze o rachetă în **Gymnasium LunarLander-v3**. Se vede **toată populația simultan**, pe același teren.
- Mesajul prezentării: *„Ce decizii de design ale unui GA contează, și cât?”*, pe o problemă fără gradient și fără etichete (neuroevoluție).

### 0.1 Decizii luate cu echipa (nu se renegociază)

| Subiect | Decizie |
|---|---|
| Termen | **3 zile** de implementare (plan în §13). |
| Demo la prezentare | **Campion pre-antrenat** în *Champion mode* (§8) + o antrenare scurtă live la 4×/16×. |
| Ecran țintă | Laptop + proiector **1920×1080**; trebuie să meargă și la 1280×720 (panoul din stânga e scrollabil). |
| Livrare | **git** + rulare din sursă cu **uv**. Fără executabil. |
| Probleme în UI | **Doar LunarLander.** CartPole și Rastrigin există doar în teste și CLI. |
| Urmărirea antrenării | Doar **butoane de viteză**: 1× / 4× / 16× / Turbo. |
| Modificări în timpul rulării | **Parameter control:** pe **pauză** se pot schimba operatorii GA; restul e blocat; fiecare schimbare e marcată pe grafic și salvată (§3.10). |
| Temă | **Dark** (tokens în §6.2). |
| Panou setări | **Grupuri pliabile + comutator Basic/Advanced.** |
| Replay | **În același SimView**, cu banner și „Exit replay”. |
| Comparație rulări | Tab **„Runs”** lângă grafice, cu suprapunerea curbelor (§7). |
| Mod Experiment | **Fereastră separată**, cu tab-urile Setup / Progress / Results (§9). |
| Salvare | **Automată**: fiecare rulare în `runs/`; ultima configurație se restaurează la pornire (§10). |
| Champion mode | Teren nou la fiecare episod + contor; vreme schimbabilă; mulțime de indivizi din generația 0; mai mulți campioni simultan (§8). |
| Network view | **Da**, tab lângă grafice (§6.9). |

### 0.2 Non-scopuri
- Nu web, nu server, nu executabil.
- **Nu biblioteci de GA / evolutive** (DEAP, PyGAD, neat-python, evotorch…). Tot GA-ul e scris de noi.
- Nu PyTorch / TensorFlow; rețeaua e în NumPy.
- Nu NEAT, nu RL (PPO/DQN). Doar ca „future work” în README.
- Nu se desenează CartPole sau Rastrigin în UI.

---

## 1. Stack, proiect, rulare

| Componentă | Pachet | Versiune |
|---|---|---|
| Limbaj | Python | 3.13 (`.python-version`) |
| Manager | **uv** | ultima |
| Simulator | `gymnasium[box2d]` | ==1.4.0 (aduce `Box2D` 2.3.10, wheel gata compilat pe Windows; fără swig) |
| UI | `PySide6-Essentials` | ==6.12.0 |
| Grafice | `pyqtgraph` | ==0.14.0 |
| Calcul / statistică | `numpy` ≥ 2.0, `scipy` ≥ 1.13 | |
| Teste (dev) | `pytest` ≥ 8 | |

`pyproject.toml` (fragment):
```toml
[project]
name = "ga-rocket-lab"
version = "0.1.0"
requires-python = ">=3.13,<3.14"
dependencies = [
  "gymnasium[box2d]==1.4.0",
  "PySide6-Essentials==6.12.0",
  "pyqtgraph==0.14.0",
  "numpy>=2.0",
  "scipy>=1.13",
]
[dependency-groups]
dev = ["pytest>=8"]
[project.scripts]
ga-rocket-lab = "ga_rocket_lab.__main__:main"
```

Comenzi (se scriu și în README):
```
uv sync
uv run ga-rocket-lab
uv run python -m ga_rocket_lab.cli train presets/default.json
uv run python -m ga_rocket_lab.cli experiment presets/rq2_selection.json --workers 8
uv run python -m ga_rocket_lab.cli champion runs/<run_folder> --out champions/my_champ.json
uv run pytest
```

Git: `git init` în `GA-Rocket-Lab/`. `.gitignore`: `.venv/`, `__pycache__/`, `runs/`, `experiments_out/`, `*.pyc`. **Se commit-uiesc** `champions/`, `presets/`, `results/` (rezultatele alese pentru prezentare). Câte un commit la finalul fiecărui milestone.

---

## 2. Arhitectură

**Nucleul GA nu știe nimic de Qt sau Gymnasium.** UI-ul doar configurează, pornește și afișează.

```
GA-Rocket-Lab/
├─ SPEC.md  README.md  DECISIONS.md  pyproject.toml  .python-version  .gitignore
├─ presets/                 # configurații și experimente JSON (§11)
├─ champions/               # campioni pre-antrenați (§8.1), încărcați automat
├─ results/                 # rezultate de experimente copiate pentru prezentare
├─ scripts/spike_lander.py
├─ ga_rocket_lab/
│  ├─ __main__.py           # main(): pornește UI
│  ├─ cli.py                # train / experiment / champion / evaluate
│  ├─ config.py             # dataclass-uri, JSON, validare, chei „tweakable”
│  ├─ paths.py              # runs/, champions/, experiments_out/, settings
│  ├─ ga/
│  │  ├─ engine.py          # bucla, statistici, hall of fame, parameter control
│  │  ├─ selection.py  crossover.py  mutation.py
│  │  ├─ baselines.py       # random search, hill climbing (1+1)
│  │  ├─ diversity.py
│  │  └─ history.py         # GenerationStats, ConfigChange, RunHistory, (de)serializare
│  ├─ nn/mlp.py
│  ├─ problems/
│  │  ├─ base.py            # Protocol Problem, EvalResult
│  │  ├─ gym_control.py     # bază comună Gymnasium + MLP
│  │  ├─ lunar_lander.py    # + snapshot-uri pentru desen
│  │  ├─ cartpole.py        # headless (teste, CLI)
│  │  └─ rastrigin.py       # headless (teste, CLI)
│  ├─ sim/
│  │  ├─ population_runner.py
│  │  └─ snapshot.py
│  ├─ champion.py           # format fișier campion, încărcare/salvare
│  ├─ experiments/  runner.py  stats.py  report.py
│  └─ ui/
│     ├─ theme.py           # palette dark + tokens (§6.2)
│     ├─ main_window.py     # state machine (§6.3), meniuri, shortcuts
│     ├─ control_panel.py   # Train panel (§6.5)
│     ├─ champion_panel.py  # Champion panel (§8.3)
│     ├─ sim_view.py
│     ├─ stats_bar.py
│     ├─ charts.py
│     ├─ runs_tab.py
│     ├─ network_view.py
│     ├─ experiment_window.py
│     └─ worker.py          # QThread pentru antrenare / replay / champion
└─ tests/
```

### 2.1 Interfața `Problem`

```python
class Problem(Protocol):
    name: str
    n_genes: int
    solved_threshold: float | None            # 200 LunarLander, 475 CartPole, None Rastrigin
    def init_population(self, size: int, rng: np.random.Generator) -> np.ndarray: ...   # (size, n_genes)
    def evaluate(self, genomes: np.ndarray, episode_seeds: list[int],
                 on_step: Callable[[Snapshot], None] | None = None,
                 should_stop: Callable[[], bool] | None = None) -> EvalResult: ...
    def gene_groups(self) -> list[np.ndarray] | None: ...
```
- `EvalResult`: `fitness (P,)` = media recompensei pe episoade; `episodes`, `env_steps`; `outcomes (P,)` pentru episodul 1: `landed | crashed | out_of_bounds | timeout`.
- `on_step` e apelat doar când se desenează. `should_stop` se verifică după fiecare pas.
- **Fitness-ul se maximizează** peste tot (Rastrigin întoarce `-f(x)`).

### 2.2 Reprezentare și determinism
- Populația: `np.ndarray (P, n_genes)` `float64`. Fără clase `Individual`.
- Toată aleatorietatea vine dintr-un `np.random.Generator(PCG64(seed))`. Interzis `random` sau `np.random.*` global.
- Aceeași config + același seed + **fără tweak-uri** ⇒ istoric identic (test).
- Seed-uri derivate: `episode_seed(run_seed, gen, k) = hash determinist` (de ex. `np.random.SeedSequence([run_seed, gen, k]).generate_state(1)[0]`), în intervalul `[0, 999_999]`. Seed-urile de validare: `1_000_000 + i`. Cele finale: `1_100_000 + i`. Cele din Champion mode: `2_000_000 + i`.

---

## 3. Algoritmul genetic (`ga/`)

### 3.1 Bucla unei generații (generational + elitism)
```
pop = problem.init_population(P)
for gen in range(G):
    apply pending ConfigChange (dacă există, §3.10)
    seeds = [episode_seed(seed, gen, k) for k in range(K)]      # sau fixe, §3.6
    res   = problem.evaluate(pop, seeds, on_step, should_stop)
    stats = compute stats; hall_of_fame.append(pop[argmax(res.fitness)].copy())
    if gen % val_every == 0 or ultima generație: val = evaluate(best, val_seeds)
    emit generation_done(stats)
    if termination(): break
    elite = pop[top E]                                           # copiate neschimbate
    parents = select(pop, fit, n = 2·ceil((P-E)/2))               # vectorizat
    children = crossover pe perechi (cu prob. rate), apoi mutate
    pop = vstack(elite, children[:P-E])
final_score = evaluate(individul cu cea mai bună validare, 100 final_seeds)
```
- Elitele sunt individuali deja evaluați, dar **se reevaluează** în generația următoare pe seed-urile noi (fitness-ul depinde de teren).
- Indicii elitelor se păstrează pentru desen: în SimView, elitele generației curente sunt primii E indivizi.

### 3.2 Selecție
| Cheie | Nume UI | Definiție | Parametri (implicit) |
|---|---|---|---|
| `roulette` | Roulette wheel | Probabilitate ∝ `f − min(f) + ε`, `ε = 1e-9 + 1e-3·(max − min)` | — |
| `rank` | Linear rank | Rang `r ∈ [0, P−1]` crescător; `p(r) = (2−s)/P + 2r(s−1)/(P(P−1))` | `s` ∈ [1, 2] (1.7) |
| `tournament` | Tournament | `k` aleși uniform, cu repetiție; câștigă cel mai bun | `k` ∈ [2, 10] (3) |
| `truncation` | Truncation | Uniform din primii `⌈τ·P⌉` | `τ` ∈ [0.1, 0.9] (0.3) |
| `random` | Random (no pressure) | Uniform | — |

### 3.3 Crossover (vectori reali; doi părinți ⇒ doi copii)
| Cheie | Nume UI | Definiție | Parametri (implicit) |
|---|---|---|---|
| `none` | None (mutation only) | Copii identice ale părinților | — |
| `one_point` | One-point | Tăietură în `[1, n−1]` | — |
| `two_point` | Two-point | Două tăieturi distincte; se schimbă segmentul dintre ele | — |
| `uniform` | Uniform | Swap per genă cu prob. `p_swap` | `p_swap` (0.5) |
| `arithmetic` | Arithmetic | `c1 = a·p1 + (1−a)·p2`, `c2 = (1−a)·p1 + a·p2`, `a ~ U(0, 1)` per pereche | — |
| `blx` | BLX-α | Per genă `U(min − αd, max + αd)`, `d = |p1 − p2|` | `α` ∈ [0, 1] (0.5) |
| `sbx` | SBX | Simulated Binary Crossover (Deb & Agrawal), per genă cu prob. 0.5 | `η` ∈ [1, 30] (15) |
| `neuron` | Neuron-wise | Pe `gene_groups()`: fiecare neuron (ponderile de intrare + bias) vine întreg de la p1 sau p2 (prob. 0.5); c2 e complementul | — |

`rate` ∈ [0, 1] (0.8): probabilitatea ca o pereche să facă crossover; altfel copiii sunt copii ale părinților.

### 3.4 Mutație
| Cheie | Nume UI | Definiție | Parametri (implicit) |
|---|---|---|---|
| `gaussian` | Gaussian | Per genă, cu prob. `p_m`: `x += N(0, σ_g)` | `p_m` ∈ [0, 1] (0.05), `σ` ∈ [0.001, 2] (0.2) |
| `uniform_reset` | Uniform reset | Per genă, cu prob. `p_m`: `x = U(−r, r)`, `r = 3·init_scale` | `p_m` (0.05) |
| `none` | None | — | — |

Programul pentru σ: `constant` / `linear` (de la σ la `σ_min` până la `max_generations`) / `exponential` (`σ_g = max(σ_min, σ·γ^g)`); `σ_min` (0.01), `γ` (0.99). Opțional `clip` la `[−w_max, w_max]` (off, 5).

### 3.5 Terminare
`max_generations` (obligatoriu); `target_fitness` (opțional, se compară cu **validarea**); `stagnation_generations` (opțional, fără îmbunătățirea best-ever). Plus butonul Stop.

### 3.6 Seed-uri și validare
- **Toți indivizii dintr-o generație sunt evaluați pe aceleași seed-uri** (teren, împingere inițială, vânt identice).
- `episodes_per_eval` K ∈ [1, 10] (1). `seed_policy`: `per_generation` (implicit) sau `fixed` (aceleași K seed-uri `episode_seed(seed, 0, k)` mereu).
- Validare: la `val_every` (5) generații și la ultima, best-of-gen pe `val_episodes` (20) seed-uri de validare.
- Scor final: individul cu cea mai bună validare, pe `final_episodes` (100) seed-uri finale. **Solved** = scor final ≥ `solved_threshold`.

### 3.7 Baseline-uri
- `random_search`: la fiecare generație, P genomuri noi `init_population`; „best ever” = cel mai bun văzut.
- `hill_climbing`: (1+1); mutație Gaussian (`p_m`, `σ` și programul σ din config); înlocuire dacă copilul e ≥ părintele. O generație = P iterații (buget egal); statisticile generației se calculează pe cele P evaluări. Părintele se reevaluează pe seed-urile fiecărei generații.
- Pentru baseline-uri, secțiunile Selection, Crossover și Elitism sunt dezactivate în UI.

### 3.8 Diversitate
`mean_gene_std` (la fiecare generație) și `mean_pairwise_distance` (eșantion de ≤ 200 de perechi). La hill climbing: NaN.

### 3.9 Istoric
- `GenerationStats`: `gen, best, mean, median, worst, std, best_ever, val_score|NaN, diversity_std, diversity_dist, evals_total, env_steps_total, landed, crashed, out_of_bounds, timeout, sigma, wall_time_s`.
- `ConfigChange`: `gen` (prima generație afectată), `changes: dict[dotted_key, (old, new)]`.
- `RunHistory`: `config` (inițială), `changes`, `stats`, `hall_of_fame (G, n_genes)`, `final_score`, `solved`, `status` (`finished | stopped | error`), `name`, `created_at`.

### 3.10 Parameter control (schimbări pe pauză)
- Chei **tweakable** (definite într-o singură listă în `config.py`): `selection.*`, `crossover.*`, `mutation.*`, `elitism` (≤ P/2), `max_generations` (≥ generația curentă + 1), `target_fitness`, `stagnation_generations`.
- Chei **blocate** după Start: `problem.*`, `algorithm`, `seed`, `population_size`, `network.*`, `evaluation.*`.
- Când utilizatorul apasă Resume după ce a schimbat ceva: se calculează diff-ul, se creează un `ConfigChange(gen = următoarea generație)` aplicat la începutul generației respective.
- Pe grafice apare o **linie verticală punctată** la acea generație, cu eticheta schimbării (de ex. `σ 0.2→0.05`). Rularea apare în tab-ul Runs cu marcajul ⚠ *tweaked*.
- Experimentele nu au tweak-uri.

---

## 4. Rețeaua neuronală (`nn/mlp.py`)
- `layers = [8, *hidden, 4]`, implicit `hidden = [16]` ⇒ **212 gene**. `hidden`: 1–3 straturi, 1–64 neuroni fiecare.
- Activare ascunsă: `tanh` (implicit) / `relu`. Ieșire: `argmax` peste 4 valori ⇒ acțiunea `0 noop, 1 left engine, 2 main engine, 3 right engine`. Modul continuu nu e expus în UI (doar în config/CLI; opțional).
- Layout gene: pentru fiecare strat, `W (in, out)` aplatizată row-major, apoi `b (out,)`.
- Forward vectorizat: `W (P, in, out)`; `h = act(einsum('pi,pio->po', x, W) + b)`.
- `forward(..., return_activations=True)` întoarce și activările fiecărui strat (pentru Network view).
- `gene_groups()`: pentru neuronul `j` dintr-un strat: indicii coloanei `W[:, j]` + `b[j]`.
- Inițializare `N(0, init_scale)`, `init_scale` ∈ [0.01, 3] (0.5).

---

## 5. Simularea (`sim/`, `problems/lunar_lander.py`)

### 5.1 Medii
- P medii `gym.make("LunarLander-v3", continuous=False, gravity, enable_wind, wind_power, turbulence_power)` create o dată și refolosite cu `reset(seed=s)`; se recreează doar la schimbarea lui P.
- Lumi Box2D separate ⇒ rachetele nu se ciocnesc. Limita de 1000 de pași vine din `gym.make`.
- Mediu (blocat după Start): `gravity` ∈ (−12, 0) (−10), `enable_wind` (off), `wind_power` ∈ [0, 20] (15), `turbulence_power` ∈ [0, 2] (1.5).
- **Vremea se poate schimba doar între episoade:** se setează `env.unwrapped.gravity / enable_wind / wind_power / turbulence_power` **înainte** de `reset()` (gravitația lumii și modelul de vânt sunt create în `reset`). M0 verifică asta.

### 5.2 Lockstep
```
obs = stack(env[i].reset(seed)[0]); active = ones(P, bool); total = zeros(P)
while active.any():
    act = mlp.forward(genomes[active], obs[active])
    for i in active_idx: obs[i], r, term, trunc, _ = env[i].step(act_i); total[i] += r; ...
    outcome: term & r == 100 → landed (lander.awake False); term & lander a ieșit (|x| ≥ 1) → out_of_bounds;
             alt term → crashed; trunc → timeout
    if on_step: on_step(snapshot)
    if should_stop(): break
```
(Dacă recompensa ultimului pas nu e exact ±100 din cauza componentei de shaping, se folosește `env.unwrapped.game_over`, `not lander.awake` și `abs(state[0]) >= 1` pentru clasificare.)

### 5.3 Snapshot
- Per individ: `x, y, angle` (lander), `legs[2]: x, y, angle, contact`, `action`, `state` (`flying | landed | crashed | out_of_bounds | timeout`), `step_of_end`.
- Per episod (o singură dată): teren = primele două puncte din fiecare poligon din `env.unwrapped.sky_polys`, `helipad_x1, helipad_x2, helipad_y`.
- Constante: lume `W = 600/30 = 20`, `H = 400/30 ≈ 13.333`; `LANDER_POLY` și `LEG_W, LEG_H, LEG_DOWN, LEG_AWAY` din modulul `gymnasium.envs.box2d.lunar_lander`, împărțite la `SCALE = 30`.
- Snapshot-urile conțin **doar array-uri NumPy copiate**, niciodată obiecte Box2D.

### 5.4 Performanță
- Țintă: P = 50, K = 1, Turbo ⇒ o generație în ≤ ~3 s. Se măsoară în M0/M2 și se notează în README.
- Experimente: o rulare pe proces (`ProcessPoolExecutor`).

---

## 6. Interfața — fereastra principală

### 6.1 Dimensiuni și fonturi
- Pornește **maximizată**; dimensiune implicită 1600×900; minimă **1280×720**.
- Font: implicit de sistem (Segoe UI), **10 pt**; stats bar: valori 14 pt bold, etichete 9 pt; overlay-ul din SimView: 12 pt monospace (Consolas).
- Stil Qt: `Fusion` + `QPalette` dark (§6.2). Fără stylesheet-uri mari; doar unde e nevoie (butoane de viteză, banner).

### 6.2 Tokens de culoare (dark)
| Token | Valoare | Folosire |
|---|---|---|
| `bg` | `#14161A` | fundal fereastră, SimView |
| `panel` | `#1C1F24` | panouri |
| `surface` | `#23272E` | câmpuri, tabele |
| `border` | `#2F343C` | separatoare |
| `text` | `#E6E8EB` | text |
| `muted` | `#9AA3AD` | etichete secundare |
| `accent` | `#FF8C1A` | cel mai bun individ, butonul primar, curba best |
| `elite` | `#5AB0FF` | elite, curba mean |
| `ok` | `#3DDC84` | aterizat, validare, prag solved |
| `bad` | `#FF5A5A` | prăbușit, erori |
| `warn` | `#FFD84D` | stegulețe, best-ever, marcaj tweak |
| `crowd` | `#FFFFFF` @ 35% | restul populației |
| `terrain` | `#3A3F47` fill / `#6B7380` contur | teren |

Culori pentru campioni / rulări suprapuse (în ordine): `#FF8C1A, #5AB0FF, #3DDC84, #C77DFF, #FFD84D, #FF5A9E`.

### 6.3 Moduri și stări (state machine)

Fereastra are **două moduri**, comutate dintr-un control segmentat deasupra SimView: **`Train` | `Champion`**.

Stări în modul Train:

| Stare | Intră din | Ce se vede |
|---|---|---|
| `Idle` | pornire, Reset | SimView: terenul primului episod + populația gen 0 nemișcată la start, overlay „Press Start (Space)”. Grafice goale. Toate setările editabile. |
| `Running` | Start, Resume | Simulare activă. Setările blocate (doar viteza și filtrul de afișare se pot schimba). |
| `Paused` | Pause, Next gen terminat | Simularea oprită pe pasul curent. Setările **tweakable** sunt editabile (evidențiate cu un contur `warn` când sunt modificate și neaplicate). Replay disponibil. |
| `Finishing` | Stop, terminare naturală | Overlay „Evaluating final score… (100 episodes)” + bară de progres; toate butoanele dezactivate, cu excepția Cancel (care sare peste scorul final). |
| `Finished` | după Finishing | Ultimul cadru rămâne pe ecran; overlay cu rezultatul (`Final score 231.4 — SOLVED ✓`). Rularea e salvată în `runs/` și apare în Runs. Replay disponibil. |
| `Replay` | Replay din Paused/Finished | §6.8 |

Tranziții prin butoane (bara de transport):

| Buton | Shortcut | Activ în | Efect |
|---|---|---|---|
| **Start** | `Space` | Idle | validează config ⇒ Running |
| **Pause / Resume** | `Space` | Running / Paused | comută; la Resume se aplică tweak-urile (§3.10) |
| **Next gen** | `N` | Paused | rulează exact o generație (la viteza curentă), apoi Paused |
| **Stop** | `Ctrl+.` | Running, Paused | ⇒ Finishing ⇒ Finished (status `stopped` dacă nu a ajuns la `max_generations`) |
| **Reset** | `Ctrl+R` | Paused, Finished | din Paused: confirmare „Stop and save this run?” ⇒ Stop + salvare ⇒ Idle; din Finished ⇒ Idle direct |
| Viteză 1× / 4× / 16× / Turbo | `1` `2` `3` `4` | oricând în Train | §6.7 |
| **Replay best** | `R` | Paused, Finished | §6.8 |

- Comutarea pe **Champion** e permisă doar în Idle, Paused sau Finished (în Running butonul e dezactivat, cu tooltip „Pause training first”). Antrenarea rămâne pe pauză și se reia exact de unde a rămas la întoarcerea în Train.
- Închiderea ferestrei în Running/Paused: dialog „A run is in progress. Stop and save it before closing?” [Stop & save] [Discard] [Cancel]. Dacă fereastra Experiment rulează: „Cancel the experiment?”.

### 6.4 Layout

```
┌────────────────────────────────────────────────────────────────────────────────┐
│ File  Run  View  Experiment  Help                                              │
├──────────────────────────┬─────────────────────────────────────────────────────┤
│ SETTINGS   [Advanced ☐]  │  [ Train | Champion ]            Show: All Elites Best│
│ ▾ Problem                │ ┌─────────────────────────────────────────────────┐ │
│ ▾ Population             │ │ Gen 37  Step 412   Flying 12  Landed 31  Crash 7 │ │
│ ▾ Selection              │ │                                                 │ │
│ ▾ Crossover              │ │        SimView (toată populația)                │ │
│ ▾ Mutation               │ │                                                 │ │
│ ▸ Elitism & stopping     │ │   ╱╲___╱‾‾╲___|▔▔▔▔▔|___╱╲____                  │ │
│ ▸ Evaluation   (Adv.)    │ └─────────────────────────────────────────────────┘ │
│ ▸ Network                │  BEST 214.6 │ MEAN 88.2 │ BEST EVER 231.0 │ VAL 205.3│
│ ▸ Environment            │  EVALS 1 850 │ TIME 01:42 │ σ 0.20                  │
│                          ├─────────────────────────────────────────────────────┤
│                          │ [Fitness] [Diversity] [Network] [Runs]              │
│                          │                                                     │
│ (scroll)                 │            tab-ul activ                             │
├──────────────────────────┴─────────────────────────────────────────────────────┤
│ ▶ Start  ⏸ Pause  ⏭ Next gen  ⏹ Stop  ⟲ Reset │ 1× 4× 16× Turbo │ Replay gen [37▾] 🎬 │
│ status bar: „Running — generation 37/200 — 2.4 s/gen”                          │
└────────────────────────────────────────────────────────────────────────────────┘
```
- `QSplitter` orizontal: panoul din stânga are implicit 340 px (minim 300), cu scroll vertical.
- `QSplitter` vertical în dreapta: SimView (implicit ~60% din înălțime) / stats bar (fix) / tab-urile de jos (~40%).
- La 1280×720 tab-urile de jos pot fi micșorate până la 180 px; SimView minim 360 px înălțime.
- Meniuri:
  - **File**: Load config… (`Ctrl+O`), Save config as… (`Ctrl+S`), Open runs folder, Exit;
  - **Run**: aceleași acțiuni ca bara de transport;
  - **View**: Show trails of best (checkbox), Show sensor values on best (checkbox, opțional), Reset layout;
  - **Experiment**: Open experiment window… (`Ctrl+E`), Open past experiment…;
  - **Help**: Shortcuts, About.

### 6.5 Panoul de setări (Train)
Grupuri pliabile (`QToolButton` cu săgeată + `QWidget` conținut). **Advanced** ascunde rândurile marcate „Adv”. Starea de pliere și Advanced se rețin între sesiuni. Fiecare rând are tooltip (o propoziție, în engleză).

| Grup | Câmp | Widget | Interval | Implicit | Adv | Tweak |
|---|---|---|---|---|---|---|
| Problem | Algorithm | combo | Genetic Algorithm / Hill Climbing (1+1) / Random Search | GA | | ✗ |
| | Seed | spin + 🎲 (seed aleator) | 0 – 2 147 483 647 | 42 | | ✗ |
| | Run name | line edit | — | gol ⇒ nume automat (§7) | | ✗ |
| Population | Population size | spin | 4 – 500 | 50 | | ✗ |
| | Max generations | spin | 1 – 5000 | 200 | | ✓ |
| Selection | Method | combo | §3.2 | Tournament | | ✓ |
| | k / s / τ | spin (doar cel relevant e vizibil) | §3.2 | 3 / 1.7 / 0.3 | | ✓ |
| Crossover | Method | combo | §3.3 | Uniform | | ✓ |
| | Rate | double spin, pas 0.05 | 0 – 1 | 0.8 | | ✓ |
| | p_swap / α / η | după metodă | §3.3 | 0.5 / 0.5 / 15 | | ✓ |
| Mutation | Method | combo | §3.4 | Gaussian | | ✓ |
| | Rate p_m | double spin, pas 0.01 | 0 – 1 | 0.05 | | ✓ |
| | σ | double spin, pas 0.01 | 0.001 – 2 | 0.2 | | ✓ |
| | σ schedule | combo | Constant / Linear / Exponential | Constant | Adv | ✓ |
| | σ_min, γ | double spin | §3.4 | 0.01, 0.99 | Adv | ✓ |
| | Clip genes, w_max | checkbox + spin | — | off, 5 | Adv | ✓ |
| Elitism & stopping | Elites | spin | 0 – ⌊P/2⌋ | 2 | | ✓ |
| | Target fitness | checkbox + double spin | — | off, 200 | | ✓ |
| | Stagnation stop | checkbox + spin | 5 – 1000 | off, 50 | Adv | ✓ |
| Evaluation | Episodes per eval | spin | 1 – 10 | 1 | Adv | ✗ |
| | Seed policy | combo | Per generation / Fixed | Per generation | Adv | ✗ |
| | Validate every / episodes | spin / spin | 1 – 100 / 1 – 100 | 5 / 20 | Adv | ✗ |
| | Final episodes | spin | 10 – 500 | 100 | Adv | ✗ |
| Network | Hidden layers | line edit, validat (`16` sau `16,8`) | 1–3 × 1–64 | `16` | | ✗ |
| | Activation | combo | tanh / relu | tanh | | ✗ |
| | Init scale | double spin | 0.01 – 3 | 0.5 | Adv | ✗ |
| | Genes | label read-only | calculat live | 212 | | — |
| Environment | Gravity | slider + double spin | −11.99 … −0.01 | −10 | | ✗ |
| | Wind | checkbox | — | off | | ✗ |
| | Wind power / Turbulence | double spin (active doar cu Wind) | 0–20 / 0–2 | 15 / 1.5 | | ✗ |

- În partea de jos a panoului: **[Restore defaults]** și **[Load preset ▾]** (listă cu fișierele din `presets/`, doar cele de tip config).
- Câmpurile invalide: contur `bad` + mesaj sub câmp; Start e dezactivat cât timp există erori.
- La schimbarea Algorithm pe baseline: grupurile Selection, Crossover și Elitism devin dezactivate (gri), cu nota „Not used by Hill Climbing”.

### 6.6 SimView
- `QWidget` cu `paintEvent` + `QPainter` (antialiasing). Scalare uniformă a lumii 20 × 13.333, centrată, cu benzi `bg` pe laterale.
- **Ordinea desenului:** fundal → teren (fill + contur) → platformă (linie între `helipad_x1..x2` la `helipad_y`, două stegulețe `warn`) → mulțimea (`crowd`) → elite (`elite`) → cel mai bun (`accent`, desenat ultimul) → overlay.
- Rachetă: poligonul `LANDER_POLY` transformat (translație + rotație) + două picioare dreptunghiulare. Flacăra: triunghi `accent → warn` sub motorul principal când acțiunea e 2; triunghiuri mici laterale pentru 1 / 3. Lungimea flăcării are un jitter de ±20% între cadre.
- Stări: `landed` ⇒ contur `ok` gros, racheta rămâne; `crashed / out_of_bounds` ⇒ culoare `bad`, apoi fade-out în 0.5 s (timp real); `timeout` ⇒ gri.
- **„Best” în Train** = cel mai bun individ din generația **precedentă** (care e o elită, deci indexul 0 al generației curente). La generația 0, la `Elites = 0` și la baseline-uri, nu se evidențiază nimeni; la Hill Climbing, părintele curent e desenat `accent`.
- Filtru Show: `All` / `Elites` (elite + best) / `Best`.
- Overlay sus-stânga: `Gen 37/200  Step 412/1000  Flying 12  Landed 31  Crashed 7`. Sus-dreapta: viteza curentă (`4×`) și, în Turbo, un text mare centrat „TURBO — rendering paused” peste ultimul cadru, întunecat 50%.
- View → Show trails of best: polilinia traiectoriei celui mai bun individ (ultimii 300 de pași), `accent` la 50%.

### 6.7 Viteză
- 1× = 50 de pași de simulare / s (timp real). 4× = 200, 16× = 800 de pași / s; desenarea e limitată la 60 FPS (se trimite doar ultimul snapshot dintre două cadre).
- Dacă simularea nu poate ține ritmul cerut, rulează cât poate de repede (fără erori); status bar-ul arată viteza reală (`effective 11.2×`).
- Turbo: `on_step = None`; graficele și stats bar-ul se actualizează la fiecare generație; overlay „TURBO”. La ieșirea din Turbo, desenarea reîncepe de la **următoarea generație** (sau de la pasul curent, dacă e mai simplu de implementat; se notează în DECISIONS).
- Viteza se poate schimba oricând în Train, inclusiv în Replay (fără Turbo în Replay).

### 6.8 Replay
- Activ în Paused / Finished. Spinbox-ul „Replay gen” are domeniul `0 … ultima generație evaluată`, implicit ultima. Checkbox lângă el: „on validation seed” (off ⇒ seed-ul episodului 1 din generația aleasă).
- Apăsare Replay (`R`) ⇒ stare `Replay`: SimView arată **doar** acel individ (`accent`) pe terenul respectiv; banner sus, pe toată lățimea, fundal `warn` 20%: `REPLAY — best of generation 37 — score 214.6   [Replay again] [Exit replay (Esc)]`.
- La finalul episodului: rămâne ultimul cadru și bannerul afișează și scorul obținut. Exit ⇒ înapoi la starea anterioară (Paused / Finished), cu SimView exact cum era.
- Network view (dacă tab-ul e deschis) arată rețeaua individului din replay, cu activări live.

### 6.9 Tab-urile de jos
**Fitness** (pyqtgraph): axa X = generația. Curbe: best (`accent`, 2 px), mean (`elite`, 2 px), worst (`muted`, 1 px), best ever (`warn`, punctat), validare (markere `ok` + linie subțire). Linie orizontală punctată `ok` la 200 cu eticheta „solved”. Linii verticale `warn` punctate la ConfigChange, cu etichetă scurtă. Legendă sus-stânga. Hover ⇒ tooltip cu valorile generației. Click dreapta ⇒ export PNG (din pyqtgraph). Dacă în Runs sunt bifate rulări, curbele lor de **best ever** apar în culorile din §6.2, punctate, cu numele lor în legendă.

**Diversity**: combo `Gene std` / `Pairwise distance`; axa Y secundară opțională cu σ curent (checkbox „Show σ”).

**Network**: rețeaua celui mai bun individ curent (în Train: best-ul generației precedente; în Replay / Champion: individul afișat; la mai mulți campioni, un combo pentru alegere).
- Straturile sunt coloane, de la stânga la dreapta; neuronii sunt cercuri de 14 px.
- Etichete la intrări: `x, y, vx, vy, angle, ang. vel, leg L, leg R`; la ieșiri: `noop, left, main, right`.
- Muchiile: culoare după semn (pozitiv `accent`, negativ `elite`), grosime și opacitate ∝ |w| / max|w|.
- Când se desenează la 1×/4× (nu Turbo): neuronii colorați după activare (−1 `elite` … 0 `surface` … +1 `accent`), iar ieșirea aleasă are inel `ok`. În Turbo: doar ponderile.
- Textul de sub rețea: `212 parameters — this is the whole "AI"`.

**Runs**: §7.

### 6.10 Stats bar
Rând fix sub SimView, 7 celule: `BEST` (generația curentă), `MEAN`, `BEST EVER`, `VAL` (ultima validare), `EVALS` (episoade totale), `TIME` (mm:ss), `σ` (curent). Valorile ≥ 200 sunt colorate `ok`. În Champion mode, stats bar-ul arată per campion `Landed x/y`, `Mean score` (§8.3).

---

## 7. Tab-ul Runs
- Tabel (`QTableView` + model), un rând per rulare din `runs/` (încărcate la pornire, sortate descrescător după dată), plus rularea curentă (rând cu marcaj ● „live”).
- Coloane: `☐` (overlay pe grafic, maximum 6 bifate), `Name`, `Date`, `Algorithm`, `Selection`, `Crossover`, `Mutation` (`gauss p=0.05 σ=0.2`), `Pop`, `Elites`, `Gens`, `Best ever`, `Final score`, `Solved` (✓/✗), `Time`, `⚠` (tweaked), `Status`.
- Numele automat: `{alg}-{sel}-{cx}-{mut}-s{seed}`, de exemplu `ga-tour3-uniform-gauss0.2-s42`; dacă există deja, se adaugă `-2`, `-3`…
- Meniu contextual pe rând: **Rename**, **Load config into panel** (doar în Idle), **Save champion…** (§8.1), **Show changes** (dacă e tweaked), **Open folder**, **Delete…** (confirmare; șterge folderul).
- Dublu click pe rând ⇒ bifează sau debifează overlay-ul.

---

## 8. Champion mode

### 8.1 Fișierul campion (`champion.py`)
```json
{
  "format": "ga-rocket-lab/champion@1",
  "name": "Tournament k=3, 300 gens",
  "network": {"hidden": [16], "activation": "tanh"},
  "genome": [0.12, -0.53, "... n_genes valori"],
  "trained_on": {"gravity": -10.0, "enable_wind": false, "wind_power": 15.0, "turbulence_power": 1.5},
  "source": {"run": "runs/20261109-142233_ga-tour3-uniform-gauss0.2-s42", "generation": 287,
             "val_score": 241.2, "final_score": 236.8},
  "created_at": "2026-11-09T14:51:02"
}
```
- Se creează din Runs → *Save champion…* (individul cu cea mai bună validare; dialog cu numele), din meniul Champion → *Add best of current run*, sau din CLI (`cli champion`).
- La pornire se încarcă automat toate fișierele din `champions/`. Fișierele invalide ⇒ avertisment în status bar, fără crash.
- Campionii pot avea arhitecturi diferite; fiecare are propriul forward.

### 8.2 Comportament
- Fiecare campion bifat zboară în **propriul mediu**, toți pe **același seed** ⇒ același teren și aceeași vreme.
- **New terrain every episode** (implicit on): când toți (campioni + mulțime) au terminat episodul, se așteaptă 1 s (timp real) cu rezultatul pe ecran, apoi seed nou (`2_000_000 + contor`). Off ⇒ se repetă același seed.
- **Crowd from generation 0** (checkbox, implicit on) + count (0 – 100, implicit 49): genomuri aleatoare `init_population` cu arhitectura primului campion bifat, generate o dată (seed fix 0) și refolosite la fiecare episod; desenate `crowd`.
- **Weather** (gravity, wind, wind power, turbulence): se modifică oricând, dar se aplică de la **episodul următor** (§5.1). Cât timp o schimbare e în așteptare, deasupra panoului apare nota `warn`: „Applies on next episode”. Buton **[Apply now]**: încheie episodul curent și pornește unul nou cu vremea nouă.
- Vitezele 1× / 4× / 16× funcționează și aici; Turbo e dezactivat. Space = pauză / continuare.
- Contoarele se resetează cu butonul **[Reset counters]** și la orice schimbare de vreme (contoarele sunt per „condiții meteo”).

### 8.3 Champion panel (înlocuiește panoul de setări în modul Champion)
```
CHAMPIONS
┌──────────────────────────────────────────┐
│ ☑ ■ Tournament k=3, 300 gens   val 241.2 │
│ ☑ ■ Roulette, 300 gens         val 188.5 │
│ ☐ ■ No crossover               val 203.0 │
└──────────────────────────────────────────┘
[Add from file…] [Add best of current run] [Remove] [Save as…]

EPISODES
☑ New terrain every episode        Episode #14
☑ Crowd from generation 0   [49]
[Reset counters]

WEATHER                      (Applies on next episode)
Gravity     [-10.0 ]  ═════●══
☐ Wind      power [15.0]  turbulence [1.5]
[Apply now]

RESULTS (this weather)
Champion                 Landed   Mean score
■ Tournament k=3         13/14     228.4
■ Roulette               9/14      171.0
```
- Pătratul colorat = culoarea campionului în SimView (paleta din §6.2). Dublu click pe nume ⇒ redenumire. „Remove” scoate campionul din listă, fără să șteargă fișierul.
- Maximum 6 campioni bifați simultan.

---

## 9. Fereastra Experiment

Fereastră separată, non-modală, `Ctrl+E`, dimensiune implicită 1200×800. Fereastra principală rămâne utilizabilă; o antrenare interactivă și un experiment pot rula simultan (procese diferite).

### 9.1 Tab Setup
- **Name** (line edit), **Base config**: [Use current panel config] / [Load config…]; un rezumat read-only al config-ului de bază.
- **Variants** — tabel: `Name | Overrides` (de exemplu `selection.method=roulette; elitism=0`). Butoane:
  - [Add current panel config as variant]: calculează automat diff-ul față de bază;
  - [Sweep…]: dialog cu un combo pentru cheie (doar chei numerice sau enum din config), un câmp de valori separate prin virgulă și preview-ul variantelor generate;
  - [Edit] (editare text pe overrides, validată), [Remove], [Duplicate].
- **Runs per variant** (implicit 30), **Budget mode**: `Episodes` (implicit) / `Generations`, **Budget** (implicit `P × G` din bază, de exemplu `50 × 100 = 5000` episoade), **Workers** (implicit `cpu_count − 1`).
- Estimare afișată: `90 runs · ~5000 episodes each · est. 18 min` (din măsurătoarea de performanță din M2, salvată în settings).
- [Load experiment preset…], [Save experiment preset…], **[Run ▶]**.

### 9.2 Tab Progress
- Bară totală (`57 / 90 runs`), ETA, câte o bară pe variantă, log text (start/stop rulări, erori). **[Cancel]** ⇒ oprește procesele; rezultatele parțiale rămân pe disc și pot fi analizate (cu nota „partial”).

### 9.3 Tab Results
- **Summary table**: Variant, Runs, Mean ± std (scor final), Median, Min, Max, Success rate, Mean episodes to solve (doar rulările reușite), Mean time.
- **Boxplot**: scorul final pe variante, în culorile variantelor, cu linia de 200.
- **Convergence**: best-so-far mediu vs. **episoade** (axa X), cu bandă IQR.
- **Pairwise tests**: tabel Mann–Whitney U (bilateral, corecție Holm): `A | B | U | p (Holm) | effect (Cliff's δ) | verdict`; celulele semnificative (p < 0.05) colorate `ok`. Deasupra: rezultatul Kruskal–Wallis.
- Butoane: [Open output folder], [Copy summary as Markdown].
- Toate fișierele se salvează automat în `experiments_out/<YYYYMMDD-HHMMSS>_<name>/`: `experiment.json`, `runs/<variant>/<seed>/stats.csv`, `summary.csv`, `pairwise_tests.csv`, `summary.md`, `boxplot.png`, `convergence.png`.
- *Experiment → Open past experiment…* deschide un folder existent direct în Results.

---

## 10. Persistență
- `runs/<YYYYMMDD-HHMMSS>_<name>/`: `config.json`, `changes.json`, `stats.csv`, `hall_of_fame.npy`, `summary.json` (final_score, solved, status, best_ever, time, name), `best.json` (individul cu cea mai bună validare, în formatul campion).
- Rularea se salvează și la Stop, și când apare o eroare (`status`); `stats.csv` se scrie incremental, după fiecare generație.
- Setările aplicației (`QSettings("GA Rocket Lab", "GA Rocket Lab")`): ultima config din panou, geometria ferestrei și a splitter-elor, grupurile pliate, Advanced, viteza, tab-ul activ, campionii bifați, vremea din Champion mode.
- La pornire: dacă ultima config nu se poate încărca (versiune diferită), se folosesc valorile implicite + mesaj în status bar.

---

## 11. Preset-uri (`presets/`)
- `default.json`: config-ul implicit din §6.5.
- `demo_fast.json`: valori alese în M2 pentru o convergență vizibilă în **2–3 minute la 4×** (pentru demo-ul live).
- `rastrigin.json`, `cartpole.json`: pentru CLI și teste.
- Experimente (comparații la **buget egal de episoade**):

| Fișier | Întrebare | Variante |
|---|---|---|
| `rq1_baselines.json` | E GA-ul mai bun decât căutarea oarbă? | GA vs Hill Climbing vs Random Search |
| `rq2_selection.json` | Ce selecție merge cel mai bine? | Roulette, Rank s=1.7, Tournament k=2, k=5, Truncation 0.3 |
| `rq3_crossover.json` | Ajută crossover-ul la rețele neuronale? | None, Uniform, One-point, BLX-0.5, Neuron-wise |
| `rq4_mutation.json` | Cât de mare trebuie să fie mutația? | σ ∈ {0.05, 0.1, 0.2, 0.5} + σ exponential decay |
| `rq5_elitism.json` | Contează elitismul? | E ∈ {0, 1, 2, 5} |
| `rq6_generalization.json` | Învață sau memorează terenul? | Seed policy Fixed vs Per generation (comparate pe scorul final) |
| `rqfast_rastrigin.json` | Același RQ2/RQ3 pe Rastrigin (rapid, CLI) | — |

Format experiment:
```json
{"name": "rq2_selection", "base_config": "presets/default.json",
 "runs": 30, "budget_mode": "episodes", "budget": 5000,
 "variants": [{"name": "Roulette", "overrides": {"selection.method": "roulette"}},
              {"name": "Tournament k=5", "overrides": {"selection.method": "tournament", "selection.k": 5}}]}
```

---

## 12. Config JSON (format complet)
```json
{
  "version": 1,
  "name": "",
  "problem": {"name": "lunar_lander", "gravity": -10.0, "enable_wind": false,
              "wind_power": 15.0, "turbulence_power": 1.5},
  "algorithm": "ga",
  "seed": 42,
  "population_size": 50,
  "max_generations": 200,
  "target_fitness": null,
  "stagnation_generations": null,
  "selection": {"method": "tournament", "k": 3, "s": 1.7, "tau": 0.3},
  "crossover": {"method": "uniform", "rate": 0.8, "p_swap": 0.5, "alpha": 0.5, "eta": 15},
  "mutation": {"method": "gaussian", "rate": 0.05, "sigma": 0.2,
               "schedule": "constant", "sigma_min": 0.01, "gamma": 0.99, "clip": null},
  "elitism": 2,
  "evaluation": {"episodes_per_eval": 1, "seed_policy": "per_generation",
                 "val_every": 5, "val_episodes": 20, "final_episodes": 100},
  "network": {"hidden": [16], "activation": "tanh", "init_scale": 0.5}
}
```
- `config.py`: dataclass-uri înghețate; `from_dict` (cheile lipsă iau valorile implicite), `to_dict`, `with_overrides({"a.b": v})`, `diff(other) -> dict`, `validate() -> list[str]` (mesaje în engleză, folosite și de UI).
- Toți parametrii unei metode se păstrează în config, chiar dacă metoda curentă nu îi folosește (UI-ul doar îi ascunde).

---

## 13. Milestone-uri, plan pe 3 zile, criterii de acceptare

Ordinea e obligatorie. La finalul fiecărui milestone: teste verzi, commit, câteva rânduri în `DECISIONS.md` despre ce s-a decis pe parcurs.

### Ziua 1
**M0 — Setup și spike**
- `uv init` / `pyproject.toml`, git, structura, README minim.
- `scripts/spike_lander.py`: 50 de medii, același seed, 100 de pași cu acțiuni aleatoare. Afișează pentru 3 medii `lander.position/angle`, `legs[i].ground_contact`, `helipad_x1/x2/y` și `len(sky_polys)`; verifică că terenul e identic pe același seed; verifică schimbarea `gravity` / `enable_wind` înainte de `reset()` fără erori; măsoară pașii pe secundă.
- ✅ Rulează pe Windows / Python 3.13 cu `uv run`. Diferențele față de §5 se notează și se adaptează doar `lunar_lander.py`.

**M1 — Nucleul GA + Rastrigin + teste**
- `config.py`, `ga/*`, `problems/rastrigin.py`, `cli train`.
- Teste: forma și tipul datelor la toți operatorii; `none` crossover ⇒ copii identice; `neuron` crossover păstrează grupurile întregi; best-ever monoton; elitele trec neschimbate; Tournament k=5 alege în medie mai bine decât Random (10 000 de extrageri); roulette cu fitness negativ; determinism; `ConfigChange` se aplică la generația corectă; GA pe Rastrigin 10-D ajunge la best > −5 în 300 de generații.
- ✅ `uv run pytest` verde.

**M2 — Rețea + LunarLander/CartPole headless + campion**
- `nn/mlp.py`, `sim/*`, `problems/gym_control.py`, `lunar_lander.py`, `cartpole.py`, validare, scor final, salvare `runs/`, `champion.py`, `cli champion`.
- Teste: `n_genes` pentru mai multe arhitecturi; forward-ul vectorizat = forward-ul naiv per individ; `gene_groups` consistent cu layout-ul; un fișier campion salvat și reîncărcat dă aceleași acțiuni.
- ✅ CartPole: validare 475 în ≤ 50 de generații pentru seed-urile 0–4 (majoritatea).
- ✅ LunarLander: se lansează din CLI o antrenare lungă (de exemplu P = 100, 300–500 de generații, în fundal, peste noapte dacă e nevoie). **Țintă: scor final ≥ 200.** Se salvează cel puțin un campion în `champions/` și se notează în README setările și scorul obținut. Dacă 200 nu se atinge, se încearcă K = 3 episoade / σ mai mic / populație mai mare și se documentează.
- ✅ Se alege `presets/demo_fast.json` și se notează timpul pe generație.

### Ziua 2
**M3 — Fereastra principală, antrenare Turbo**
- `theme.py`, `main_window.py` (state machine §6.3, meniuri, shortcuts), `control_panel.py` (tot §6.5, cu Advanced, tooltips, validare, tweak pe pauză), `stats_bar.py`, `charts.py` (Fitness + Diversity, cu marcaje ConfigChange), `worker.py`, persistența din §10.
- ✅ O antrenare în Turbo pornește, se pune pe pauză, se modifică σ, se reia ⇒ marcajul apare pe grafic; Stop ⇒ scorul final ⇒ rularea apare în `runs/`; UI-ul nu îngheață; la repornire se restaurează config-ul.

**M4 — SimView, viteze, Replay, Runs**
- `sim_view.py` (tot §6.6), vitezele §6.7, Replay §6.8, `runs_tab.py` §7 cu overlay pe grafic.
- ✅ La 1× se văd 50 de rachete pe același teren, cu elitele și best-ul evidențiate; comutarea 1× ↔ Turbo funcționează; Replay și Exit replay readuc exact starea; două rulări bifate în Runs apar suprapuse pe graficul Fitness.

**M5 — Champion mode + Network view**
- `champion_panel.py` §8, `network_view.py` §6.9.
- ✅ Campionul din `champions/` aterizează în bucla cu terenuri noi, cu contorul `Landed x/y`; vântul se aplică la episodul următor sau cu [Apply now]; mulțimea din generația 0 se vede în spate; doi campioni zboară simultan, în culori diferite; Network view arată activările live.

### Ziua 3
**M6 — Fereastra Experiment + CLI experiment + rezultate**
- `experiments/*`, `experiment_window.py` §9, preset-urile §11.
- Teste: Holm pe un exemplu cunoscut; sumar corect pe date sintetice; bugetul în episoade respectat (± o generație).
- ✅ `rqfast_rastrigin` din CLI produce toate fișierele; din UI, un experiment mic (3 variante × 5 rulări, buget mic) rulează cu progres, Cancel funcționează, Results arată tabelul, boxplot-ul, convergența și testele.
- ✅ Se lansează **RQ1–RQ6 pe LunarLander din CLI** (durează; pornite cât mai devreme, cu `--workers` maxim) și rezultatele alese se copiază în `results/`.

**M7 — Finisare**
- README complet: instalare, rulare, explicația fiecărui operator, rezultatele RQ (tabelele din `summary.md`), capturi de ecran, scurt ghid pentru demo (ce butoane se apasă, în ce ordine).
- Verificare la 1920×1080 și 1280×720: nimic tăiat, nimic suprapus.
- Help → Shortcuts listează toate scurtăturile.

---

## 14. Convenții de cod
- Type hints peste tot; `dataclass`-uri pentru config, statistici și snapshot-uri.
- `ga/` și `nn/` **nu importă** Qt sau Gymnasium. `problems/` nu importă Qt.
- Operatorii sunt înregistrați în dicționare (`SELECTION`, `CROSSOVER`, `MUTATION`) care conțin și numele din UI, parametrii și tooltip-ul. Panoul se construiește din aceste dicționare, nu cu liste duplicate.
- Worker-ul comunică doar prin semnale Qt (`frame`, `generation_done`, `state_changed`, `run_finished`, `progress`, `error`). Comenzile ajung la worker prin flag-uri thread-safe sau printr-o coadă.
- Erorile din worker ⇒ `QMessageBox` + rularea salvată cu `status = error`; aplicația nu se închide.
- `logging` la nivel INFO în consolă, plus `app.log` în folderul de setări.

## 15. Referințe
- X. Yu, M. Gen — *Introduction to Evolutionary Algorithms*, Springer, 2010 (în `Proiect/Books/`).
- Gymnasium LunarLander: https://gymnasium.farama.org/environments/box2d/lunar_lander/
- A. E. Eiben, R. Hinterding, Z. Michalewicz — *Parameter control in evolutionary algorithms* (IEEE TEC, 1999).
- Deb & Agrawal — SBX (1995); Eshelman & Schaffer — BLX-α (1993).
- Stanley & Miikkulainen — NEAT (2002); Such et al. — *Deep Neuroevolution* (2017); Salimans et al. — *Evolution Strategies as a Scalable Alternative to RL* (2017).
- *(Detaliile bibliografice se verifică înainte de citare.)*
