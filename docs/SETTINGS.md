# GA Rocket Lab — ghid complet al setărilor

Acest document explică **ce face exactly fiecare setare** din aplicație: ce se întâmplă mecanic în cod, ce valori sunt permise, care e valoarea implicită, ce se întâmplă dacă o crești sau o scazi și care sunt capcanele. Numele setărilor sunt cele din interfață (în engleză), urmate de cheia din `config.py`. Sursa de adevăr este codul (`config.py`, `ui/control_panel.py`, `ga/`, `nn/`, `problems/`), nu specificația.

Ordinea secțiunilor urmează grupurile din sertarul **Settings**.

## Cuprins

1. [Context: ce evoluează algoritmul](#1-context-ce-evoluează-algoritmul)
2. [Ce se poate schimba în timpul unei rulări (Pause)](#2-ce-se-poate-schimba-în-timpul-unei-rulări-pause)
3. [Run](#3-run)
4. [Selection](#4-selection)
5. [Crossover](#5-crossover)
6. [Mutation](#6-mutation)
7. [Elitism (și criteriile de oprire)](#7-elitism-și-criteriile-de-oprire)
8. [Network](#8-network)
9. [Environment](#9-environment)
10. [Evaluation (inclusiv nota despre fitness-ul cu platformă, eliminat)](#10-evaluation)
11. [Champion mode — Weather](#11-champion-mode--weather)
12. [Fereastra Experiment](#12-fereastra-experiment)
13. [Setări recomandate](#13-setări-recomandate)

---

## 1. Context: ce evoluează algoritmul

- Un **individ** = un vector de **212 gene** (greutăți și bias-uri) ale unui MLP `[8, 16, 4]`: 8 intrări (x, y, vx, vy, unghi, viteză unghiulară, contact picior stâng/drept), 16 neuroni ascunși, 4 ieșiri (noop, left, main, right). Acțiunea aleasă = `argmax` pe cele 4 ieșiri.
- Ordinea genelor în vector: `W1` (8×16 = 128), `b1` (16), `W2` (16×4 = 64), `b2` (4) → 212.
- **Fitness** = recompensa totală a episodului din Gymnasium *LunarLander-v3* (se consideră „rezolvat" la ≥ 200).
- O **generație**: se evaluează toți indivizii → se aleg părinți (*selection*) → se încrucișează (*crossover*) → se mută (*mutation*) → cei mai buni `elitism` indivizi trec neschimbați → noua populație. Se produc `population_size − elitism` copii.
- **Buget** (cost) = `population_size × generații × episodes_per_eval` episoade simulate.
- Toți indivizii unei generații zboară **pe același teren** (aceeași „seed" de mediu) — așa comparația între ei e corectă (common random numbers).

---

## 2. Ce se poate schimba în timpul unei rulări (Pause)

Cheile modificabile când rularea e în pauză sunt definite în `config.py` (`TWEAKABLE_PREFIXES`/`TWEAKABLE_KEYS`):

| Modificabil în pauză | Blocat după Start |
|---|---|
| `selection.*`, `crossover.*`, `mutation.*` (inclusiv `schedule`, `sigma_min`, `gamma`, `clip`), `restart.*`, `elitism`, `max_generations`, `target_fitness`, `stagnation_generations` | `algorithm`, `population_size`, `seed`, `name`, tot grupul **Network**, tot grupul **Environment**, tot grupul **Evaluation**, tot grupul **Islands** |

- Schimbările făcute în pauză se aplică **de la începutul generației următoare** (apar evidențiate, cu valoarea veche tăiată; bara de jos arată „N changes apply when you resume", butonul **Discard** le anulează).
- În timpul rulării efective (Running) toate câmpurile sunt doar de citit.
- Pentru algoritmii de bază (Hill Climbing, Random Search) câmpurile Selection / Crossover / Elitism sunt dezactivate („Not used by this algorithm").
- Atenție: schedule-ul `linear` depinde de `max_generations`; dacă îl schimbi în pauză, σ „sare" la valoarea corespunzătoare noului orizont.

---

## 3. Run

| UI | Cheie | Interval | Implicit | Modificabil în pauză |
|---|---|---|---|---|
| **Algorithm** | `algorithm` | `ga` / `hill_climbing` / `random_search` | Genetic Algorithm | nu |
| **Population** | `population_size` | 4 – 500 | 50 | nu |
| **… gens** (lângă Population) | `max_generations` | 1 – 5000 | 200 | **da** |
| **Seed** | `seed` | 0 – 2 147 483 647 | 42 | nu |
| **Run name** *(Advanced)* | `name` | text liber | gol = nume automat | nu |

**Algorithm.** Cele trei metode folosesc același evaluator și aceeași contabilitate a bugetului (P evaluări / generație), deci comparația e echitabilă:
- *Genetic Algorithm* — algoritmul nostru (selecție + crossover + mutație + elitism).
- *Hill Climbing (1+1)* — în cod e un **(1+λ) cu λ = P−1**: generația conține părintele curent (indexul 0, re-evaluat pe același teren) plus P−1 copii mutați gaussian din el; părintele e înlocuit de cel mai bun dacă e **cel puțin la fel de bun**. Folosește doar setările de **Mutation** (rate, σ, schedule, clip). Nu folosește selection/crossover/elitism.
- *Random Search* — în fiecare generație populația e generată de la zero din `N(0, init_scale²)`; nu există memorie între generații. E linia de bază „fără învățare".

**Population.** Mai mulți indivizi = explorare mai bună pe generație, dar mai puține generații la buget egal (buget = P × generații). `elitism` e limitat la P/2.

**max_generations.** Oprește rularea după atâtea generații. Intră în schedule-ul `linear` al lui σ.

**Seed.** Aceeași configurație + același seed reproduc exact aceeași rulare: seed-ul pornește generatorul de numere aleatoare (PCG64) pentru populația inițială, selecție, crossover și mutație și determină terenurile de antrenare (vezi [Terrain policy](#10-evaluation)). Click dreapta → *Randomize*. Un singur seed nu spune nimic despre calitatea unei setări — de aceea există fereastra Experiment cu 30 de rulări.

---

## 4. Selection

Alege **părinții** din populația curentă (se trag `2 · ⌈(P−elitism)/2⌉` părinți, cu repetiție). Presiunea de selecție mare → convergență rapidă, dar pierdere de diversitate; presiune mică → progres lent.

| UI | Cheie | Interval | Implicit |
|---|---|---|---|
| **Method** | `selection.method` | roulette / rank / tournament / truncation / random | `tournament` |
| **Tournament size** | `selection.k` | 2 – 10 (întreg) | 3 |
| **Pressure** | `selection.s` | 1.0 – 2.0 | 1.7 |
| **Top share** | `selection.tau` | 0.1 – 0.9 | 0.3 |

Toate sunt modificabile în pauză. Câmpurile de parametru apar doar pentru metoda lor.

- **Tournament** — pentru fiecare părinte se trag `k` indivizi la întâmplare (cu repetiție) și câștigă cel cu fitness maxim. `k` mare = presiune mare (k=2 e blând, k=10 foarte agresiv). Nu depinde de scara fitness-ului, doar de ordine.
- **Linear rank** — indivizii sunt sortați; cel mai slab are rangul `r = 0`, cel mai bun `r = P−1`. Probabilitatea de a fi ales:
  `p(r) = (2 − s)/P + 2·r·(s − 1) / (P·(P − 1))`.
  `s = 1` → uniform (fără presiune); `s = 2` → cel mai slab are probabilitate 0, cel mai bun `2/P`. Insensibil la „outlieri" de fitness.
- **Roulette wheel** — probabilitate proporțională cu `f − f_min + ε` (ε mic, deci cel mai slab are probabilitate aproape 0). *Capcană:* depinde de scara fitness-ului; cu un singur individ excepțional el domină.
- **Truncation** — doar cei mai buni `⌈τ·P⌉` indivizi se pot reproduce, aleși uniform între ei. τ mic = presiune mare.
- **Random (no pressure)** — părinți uniformi; **control** care arată ce face doar mutația/crossover-ul fără selecție. Nu se folosește pentru rulări „serioase".

---

## 5. Crossover

Combină doi părinți în doi copii. **Rate** = probabilitatea ca o *pereche* de părinți să fie încrucișată; altfel copiii sunt copii identice ale părinților.

| UI | Cheie | Interval | Implicit |
|---|---|---|---|
| **Method** | `crossover.method` | none / one_point / two_point / uniform / arithmetic / blx / sbx / neuron | `uniform` |
| **Rate** | `crossover.rate` | 0 – 1 | 0.8 (ascuns la `none`) |
| **Swap chance** | `crossover.p_swap` | 0 – 1 | 0.5 (doar `uniform`) |
| **Spread α** | `crossover.alpha` | 0 – 1 | 0.5 (doar `blx`) |
| **Sharpness η** | `crossover.eta` | 1 – 30 | 15 (doar `sbx`) |

Toate modificabile în pauză. Notații: `p1, p2` = părinții, gena `i` ia valori `p1ᵢ`, `p2ᵢ`.

- **None (mutation only)** — copiii = părinții. Vezi nota despre [GA fără crossover](#nota-ga-fără-crossover-este-o-ablație).
- **One-point** — se alege un punct de tăiere în vectorul plat de 212 gene; cozile se schimbă între părinți. Pozițiile apropiate sunt gene din aceleași matrice (aceleași legături).
- **Two-point** — se schimbă segmentul dintre două puncte de tăiere distincte.
- **Uniform** — fiecare genă se schimbă între părinți cu probabilitatea `p_swap` (0.5 = fiecare copil ia ~jumătate din fiecare părinte). Combină la nivel de genă individuală, deci rupe grupurile de greutăți care lucrau împreună.
- **Arithmetic** — un singur `a ~ U(0,1)` per pereche: `c1 = a·p1 + (1−a)·p2`, `c2 = (1−a)·p1 + a·p2`. Copiii stau pe segmentul dintre părinți (nu ies din el) → tinde să micșoreze diversitatea.
- **BLX-α** — pentru fiecare genă: `d = |p1ᵢ − p2ᵢ|`, iar gena copilului e eșantionată uniform din `[min − α·d, max + α·d]`. Cei doi copii sunt eșantionați independent. `α = 0` → doar în interiorul intervalului (ca aritmetic, dar per genă); `α` mare → explorare dincolo de părinți. Dacă părinții au gena identică, copilul o păstrează (`d = 0`) — mutația introduce noutatea.
- **SBX (η)** — Simulated Binary Crossover: `β = (2u)^{1/(η+1)}` dacă `u ≤ 0.5`, altfel `β = (1/(2(1−u)))^{1/(η+1)}`; `c1 = ½[(1+β)·p1 + (1−β)·p2]`, `c2 = ½[(1−β)·p1 + (1+β)·p2]`. Se aplică fiecărei gene cu probabilitatea 0.5. `η` mare → copii foarte aproape de părinți; `η` mic → copii mai împrăștiați.
- **Neuron-wise** — fără parametri. Genele sunt grupate pe **neuron** (greutățile care intră în neuron + bias-ul lui: 16 + 4 = 20 grupuri); fiecare grup se schimbă între părinți cu probabilitate 0.5, ca un întreg. Un neuron ascuns e un „detector de trăsături"; mutarea lui întreagă îl păstrează funcțional.

**Capcane:** rata 1.0 elimină copiile fidele; rata 0 = `none`. Operatorii „interpolatori" (arithmetic, BLX cu α mic, SBX cu η mare) scad diversitatea — combină-i cu mutație suficient de puternică.

### De ce crossover-ul pe greutăți de rețea e greu

Aceeași funcție poate fi reprezentată de rețele diferite prin **permutarea neuronilor ascunși** (și schimbarea corespunzătoare a greutăților de ieșire): problema *competing conventions* / a permutărilor. Doi părinți buni pot „numi" neuronii în ordine diferită; un crossover la nivel de genă amestecă greutăți din convenții diferite și produce adesea un copil mai slab decât ambii părinți. Crossover-ul **neuron-wise** reduce problema schimbând neuroni întregi (incoming weights + bias), nu gene izolate; BLX evită parțial problema pentru că produce copii „în jurul" părinților.

### Nota: GA fără crossover este o ablație

Cu `crossover.method = none` algoritmul devine **doar mutație + selecție + elitism**, adică apropiat de *Evolutionary Programming* / o strategie evolutivă (μ+λ). Nu este algoritmul principal, ci o **ablație** (experiment de control) care arată cât aduce recombinarea.

---

## 6. Mutation

Se aplică **copiilor** după crossover (elitele nu se mută).

| UI | Cheie | Interval | Implicit | Vizibil |
|---|---|---|---|---|
| **Method** | `mutation.method` | gaussian / uniform_reset / none | `gaussian` | mereu |
| **Rate** | `mutation.rate` | 0 – 1 | 0.05 | nu la `none` |
| **Strength σ** | `mutation.sigma` | 0.001 – 2.0 | 0.2 | doar `gaussian` |
| **σ schedule** *(Adv.)* | `mutation.schedule` | constant / linear / exponential / self_adaptive / one_fifth | `constant` | Advanced |
| **σ min** *(Adv.)* | `mutation.sigma_min` | 0.0005 – 2.0 (și ≤ σ) | 0.01 | Advanced, nu la `constant` |
| **Decay γ** *(Adv.)* | `mutation.gamma` | 0.5 – 1.0 | 0.99 | doar `exponential` |
| **σ max** *(Adv.)* | `mutation.sigma_max` | σ_min – 5.0 (și ≥ σ) | 1.0 | `self_adaptive`, `one_fifth` |
| **Learning rate τ** *(Adv.)* | `mutation.tau` | 0 – 2 (0 = automat) | 0 → 1/√n | doar `self_adaptive` |
| **Adapt every** *(Adv.)* | `mutation.adapt_every` | 1 – 100 | 5 | doar `one_fifth` |
| **Factor c** *(Adv.)* | `mutation.c` | 0.5 – 0.99 | 0.85 | doar `one_fifth` |
| **Clip genes** *(Adv.)* | `mutation.clip` (`w_max`) | 0.1 – 100, sau Off (`None`) | Off | Advanced |

Toate modificabile în pauză.

- **Gaussian** — fiecare genă, independent, cu probabilitatea `rate` primește `+ N(0, σ²)`. Numărul mediu de gene mutate pe copil = `rate × 212` (la 0.05 ≈ 10,6 gene). `rate` mare = copilul se depărtează mult de părinte (explorare); `σ` mare = pași mari.
- **Uniform reset** — fiecare genă, cu probabilitatea `rate`, este înlocuită cu o valoare nouă `U(−3·init_scale, 3·init_scale)`. σ nu se folosește. Mutație „distructivă": pierde informația genei respective.
- **None** — fără mutație. Fără crossover, populația nu mai poate crea variație.
- **σ schedule** (doar la `gaussian`, `gen` = indexul generației):
  - `constant`: `σ(gen) = σ`.
  - `linear`: `σ(gen) = σ + (σ_min − σ) · min(1, gen / max_generations)` — scade liniar până la `σ_min` la final.
  - `exponential`: `σ(gen) = max(σ_min, σ · γ^gen)` — `γ` e factorul de scădere per generație. La γ = 0.99 σ se înjumătățește la ~70 de generații; la γ = 0.985 și 400 de generații ajunge la `σ_min`.
  - `σ min` contează la toate schedule-urile în afară de `constant`; `Decay γ` doar la `exponential`. *Capcană:* o scădere rapidă face populația să „înghețe" înainte să fi găsit o strategie bună (exact ce arată experimentul RQ4).
  - `self_adaptive` — **auto-adaptare σ** (strategii evolutive, Schwefel; Beyer & Schwefel 2002, *Evolution strategies – A comprehensive introduction*). Fiecare individ `i` poartă propriul `σ_i`, stocat **lângă genom** (nu printre cele 212 de gene; formatul rețelei/campionului nu se schimbă). Inițial `σ_i = σ`. La reproducere: `σ' = σ_părinte · exp(τ · N(0,1))`, cu `τ = 1/√n` (n = numărul de gene, 212 → τ ≈ 0,069; `τ = 0` în config = automat), apoi `σ'` se limitează la `[σ_min, σ_max]` și genele copilului se mută cu `σ'`. La crossover `σ_părinte` = **media** `σ` ai celor doi părinți (fără crossover, copilul moștenește `σ` al părintelui său). **Elitele își păstrează `σ`**. Istoricul salvează `σ` mediu pe generație (curba din graficul Diversity) plus minim/maxim (`sigma_lo`, `sigma_hi`).
  - `one_fifth` — **regula 1/5 a succesului** (Rechenberg, 1973, *Evolutionsstrategie*), `σ` global. Succes = un copil mai bun decât cel mai bun dintre părinții săi (fitness-ul părinților e cel din generația anterioară; cu mai multe terenuri comparația rămâne zgomotoasă, dar e imparțială). La fiecare `adapt_every` generații se calculează rata de succes din toți copiii fereastrei: dacă `> 0,2` → `σ ← σ / c` (pași mai mari, mutația merge bine), altfel `σ ← σ · c`, cu `c = 0.85`, limitat la `[σ_min, σ_max]`. `σ` din setări e valoarea inițială.
  - Ambele funcționează doar la `gaussian` și la algoritmul GA (Hill Climbing folosește `σ` constant); pot fi schimbate și în pauză.
  - **De ce a mers prost decăderea exponențială în RQ4** (88 față de 236 la σ = 0.5 constant): programul `σ(gen)` e „orb" — scade după un calendar fix, indiferent de progres, și după ~150 de generații pașii sunt prea mici ca populația să mai găsească o strategie de aterizare; explorarea se termină prea devreme. La **auto-adaptare** evoluția însăși alege `σ`: indivizii buni sunt cei ale căror `σ` produc copii buni, deci `σ` bun se răspândește odată cu genomul și crește din nou dacă pașii mari sunt utili. La **1/5** `σ` urmărește progresul real (scade doar când copiii nu mai reușesc). Comparația este experimentul **RQ8** (`presets/rq8_adaptive_sigma.json`).
- **Clip genes** — după mutație (indiferent de metodă) fiecare genă se limitează la `[−w_max, w_max]`. Previne greutăți uriașe care saturează `tanh`; `Off` = fără limită. Valori mici (< 1) pot strangula rețeaua.

**Regula generală:** `σ` și `rate` mari = explorare (risc de a strica soluțiile bune); mici = exploatare fină (risc de blocare într-un optim local). Hill Climbing folosește aceste setări la fel.

---

## 7. Elitism (și criteriile de oprire)

| UI | Cheie | Interval | Implicit | Vizibil |
|---|---|---|---|---|
| **Elites** | `elitism` | 0 – ⌊P/2⌋ | 2 | mereu |
| **Target fitness** *(Adv.)* | `target_fitness` | Off sau −1000…1000 | Off | Advanced |
| **Stagnation stop** *(Adv.)* | `stagnation_generations` | Off sau 5 – 1000 | Off | Advanced |
| **Restart on stagnation** *(Adv.)* | `restart.enabled` | on / off | off | Advanced |
| **Patience** *(Adv.)* | `restart.patience` | 5 – 1000 | 30 | cu restart pornit |
| **Keep best** *(Adv.)* | `restart.keep` | 1 – ⌊P/2⌋ | 2 | cu restart pornit |
| **Cool-down** *(Adv.)* | `restart.min_gap` | Off sau 1 – 1000 | Off (= patience) | cu restart pornit |

Toate modificabile în pauză.

- **Elites** — cei mai buni `N` indivizi ai generației sunt copiați **neschimbați** în generația următoare (ocupă primele `N` locuri); restul `P − N` sunt copii produși prin selecție/crossover/mutație. `0` → o soluție bună se poate pierde; valori mari → diversitate mică. Fitness-ul elitelor se **recalculează** în fiecare generație pe terenul nou (cu *Terrain policy = New each generation* un elitist poate „pierde" locul din cauza terenului, nu din cauza lui).
- **Target fitness** — se oprește când scorul de **validare** atinge valoarea (verificat doar în generațiile cu validare). În experimente e dezactivat (toate variantele primesc același buget).
- **Stagnation stop** — se oprește dacă cel mai bun fitness de antrenare (best-ever) nu s-a îmbunătățit de `N` generații. Cu terenuri noi în fiecare generație acest „best" e zgomotos; folosește valori mari.

### Restart on stagnation (restart parțial)

**Ce face.** Dacă scorul de **validare** cel mai bun *de la ultimul restart* nu s-a îmbunătățit de `patience` generații, algoritmul păstrează cei mai buni `keep` indivizi (cel puțin elitele; ordonați după fitness-ul generației, cu prioritate pentru cei care aterizează pe platformă când „solved" cere asta), iar **restul populației este re-inițializat** din aceeași distribuție ca la început (`network.init_scale`). La restart, σ-ul adaptiv se resetează: indivizii noi primesc `mutation.sigma` (self-adaptive), iar σ-ul global al regulii 1/5 revine la valoarea inițială. Generația cu populația re-semănată apare în istoric (`restart = 1` în `stats.csv`, `restarts` în `summary.json`) și ca linie verticală discretă în graficele Progress și Diversity. Campionul (cel mai bun individ validat al rulării) este ținut separat și **nu se pierde niciodată**.

**Dacă validarea e prea rară** (`val_every ≥ patience`), progresul se măsoară pe cel mai bun fitness de antrenare. După un restart contorul pornește de la zero; `min_gap` (implicit = `patience`) este perioada minimă între două restarturi. Funcționează doar pentru GA (nu pentru Hill Climbing / Random Search). Setarea e **separată** de *Stagnation stop*, care **oprește** rularea; dacă `stagnation_generations ≤ patience`, rularea se oprește înainte să apuce să repornească.

**De ce.** În RQ1–RQ4, 10–47 % dintre rulări eșuează: populația converge spre un optim local (rachete care plutesc sau se prăbușesc, scor < 0) și rămâne blocată până la sfârșitul bugetului. Un restart parțial transformă o rulare blocată într-o nouă încercare, fără a pierde cel mai bun individ.

**Compromis.** Dacă `patience` e prea mic, se irosește buget: o populație care progresează lent este distrusă înainte să dea roade, iar indivizii noi (inițializare aleatoare, scor în jur de −300) au nevoie de zeci de generații ca să ajungă din urmă. Dacă e prea mare, un run blocat consumă bugetul înainte de restart. Din acest motiv experimentul `rq9_restart` compară fără restart, `patience = 20` și `patience = 40`.

**Legătură cu literatura.** Este o variantă simplă a strategiilor de restart: IPOP-CMA-ES repornește algoritmul când detectează stagnarea (și mărește populația la fiecare restart), iar CHC al lui Eshelman folosește „cataclysmic mutation": când populația converge, păstrează cel mai bun individ și restul îl reface prin mutații puternice. Aici păstrăm `keep` indivizi și refacem restul din distribuția inițială, fără a mări populația.

### Islands (modelul insulelor)

Grup **Advanced**, restrâns implicit, **blocat după Start** (structural). Doar pentru GA.

| UI | Cheie | Interval | Implicit | Vizibil |
|---|---|---|---|---|
| **Islands** | `islands.count` | 1 – 8 | 1 (= populație obișnuită) | Advanced |
| **Migrate every** | `islands.migration_interval` | 1 – 100000 generații | 20 | cu ≥ 2 insule |
| **Migrants** | `islands.migrants` | 1 – ⌊(insula cea mai mică)/2⌋ | 2 | cu ≥ 2 insule |
| **Topology** | `islands.topology` | `ring` / `random` | `ring` | cu ≥ 2 insule |
| — | `islands.migrant_policy` | `best_replace_worst` (singura variantă) | `best_replace_worst` | doar în JSON |

**Ce face.** Populația totală `population_size` este împărțită în `count` sub-populații (insule) care evoluează **separat**: selecția, crossover-ul, mutația (inclusiv σ-ul adaptiv: σ per individ la self-adaptive, un σ global **pentru fiecare insulă** la regula 1/5), elitismul și restartul (dacă e pornit) acționează numai în interiorul insulei. Împărțirea e cât mai egală: dacă `P` nu se împarte exact, primele `P mod count` insule primesc câte un individ în plus (ex. `P = 50`, 4 insule → 13, 13, 12, 12). Fiecare insulă trebuie să aibă cel puțin 4 indivizi. **Elitismul e per insulă**: `elitism = 2` cu 4 insule păstrează 8 elitiști în total. Restartul unei insule se decide pe cel mai bun fitness de antrenare al *acelei insule* (validarea se face doar pe individul cel mai bun global), iar restartul unei insule nu le atinge pe celelalte.

Din `migration_interval` în `migration_interval` generații are loc o **migrare**: fiecare insulă își trimite copii ale celor mai buni `migrants` indivizi către o insulă vecină, unde îi **înlocuiesc pe cei mai slabi** `migrants` indivizi (migranții își păstrează fitness-ul și σ-ul; sursa nu pierde nimic). Topologii: **ring** (insula `i` → `i+1`, ciclic) și **random** (un ciclu aleatoriu nou la fiecare migrare; fiecare insulă primește exact de la o insulă). Migrarea are loc înainte de reproducerea generației cu indexul multiplu de `interval`, deci migranții pot deveni imediat părinți sau elitiști.

**Buget și vizualizare.** Toate insulele sunt simulate **împreună**, în aceeași generație și pe **aceleași terenuri** (numere aleatoare comune), deci comparația între insule e corectă, iar numărul de episoade pe generație este cel al unei populații de mărime `P` (cu `Re-evaluate elites` oprit, se scad elitiștii *tuturor* insulelor). Cu `count = 1` comportamentul este identic bit cu bit cu cel de dinainte. În scenă, cu 2+ insule rachetele (mulțimea și elitiștii) sunt colorate discret în funcție de insulă (paletă mută `theme.ISLANDS`); în graficul Progress apar linii subțiri cu cel mai bun fitness al fiecărei insule, iar legenda spune „N islands". Campionul este **global**: cel mai bun individ validat din toate insulele, cu aceeași regulă care ține cont de aterizarea pe platformă. În `stats.csv`: `migration` (1 la generațiile evaluate imediat după o migrare), `isl_best` și `isl_mean` (valori separate prin `;`, câte una per insulă); `summary.json` are `islands` și `migrations`. Rulările vechi (fără aceste coloane) se încarcă normal.

**De ce.** O populație unică converge repede spre primul optim local găsit, iar în RQ1–RQ4 rezultatul depinde mult de seed. Insulele izolează mai multe „încercări" independente în aceeași rulare: fiecare explorează alt bazin de atracție, deci **diversitatea globală rămâne mare mai mult timp**, iar probabilitatea ca *toate* insulele să se blocheze într-un optim prost este mai mică decât probabilitatea ca una singură să se blocheze (mai puțină dependență de seed). Migrarea rară răspândește soluțiile bune fără să uniformizeze populațiile.

**Efectul intervalului de migrare.** Interval **foarte mic** (la fiecare 1–2 generații) → insulele se amestecă constant, iar sistemul se comportă ca o singură populație mare (cu elitism în plus), pierzând avantajul diversității. Interval **foarte mare / niciodată** → `count` rulări independente cu populația `P/count` fiecare: diversitate maximă, dar fără ca vreo insulă să profite de progresul alteia, iar populațiile mici converg mai greu. Valorile intermediare (ex. 10–20 generații) sunt compromisul clasic; de aceea `rq10_islands` compară 1 insulă, 4 insule cu interval 20, 4 insule cu interval 5 și 4 insule fără migrare (interval 100000), toate cu aceeași populație totală și același buget de episoade.

**Compromis.** Insulele mici (`P/count` mic) au presiune de selecție și diversitate internă mai slabe și sunt mai afectate de zgomotul evaluării; de aceea nu merită mai multe insule decât permite populația (≥ 10–12 indivizi/insulă este rezonabil).

**Literatura.** Modelul insulelor (GA paralel cu granulație grosieră) este descris de Whitley, Rana și Heckendorn, *The Island Model Genetic Algorithm: On Separability, Population Size and Convergence* (Journal of Computing and Information Technology, 1999), și în lucrările timpurii ale lui Whitley și Starkweather (Genitor II, 1990); sinteza clasică este Cantú-Paz, *A Survey of Parallel Genetic Algorithms* (Calculateurs Parallèles, 10(2), 1998), care discută topologiile, rata și intervalul de migrare, politica de selecție a migranților și efectul asupra calității soluției.

---

## 8. Network

Grup restrâns implicit. **Blocat după Start** (schimbă dimensiunea genomului).

| UI | Cheie | Interval | Implicit |
|---|---|---|---|
| **Hidden layers** | `network.hidden` | 1–3 straturi, 1–64 neuroni fiecare, ex. `16` sau `16,8` | `16` → rețea `[8,16,4]` |
| **Activation** | `network.activation` | tanh / relu | `tanh` |
| **Init scale** *(Adv.)* | `network.init_scale` | 0.01 – 3.0 | 0.5 |
| **Genes** (doar afișare) | — | — | 212 |

- **Hidden layers** — numărul de gene = `Σ (n_in·n_out + n_out)` pentru fiecare strat, deci `[8,16,4]` = `8·16+16 + 16·4+4 = 212`; `[8,16,8,4]` = 128+16 + 128+8 + 32+4 = 316. Rețea mai mare = comportamente mai expresive, dar spațiu de căutare mai mare și evaluare mai lentă. Stratul de ieșire e liniar (`argmax`). În RQ12 (secțiunea 13), 8–32 de neuroni într-un singur strat sunt echivalenți, iar 2 straturi ascunse sunt mai slabe la același buget; recomandat `16`.
- **Activation** — funcția aplicată doar straturilor ascunse. `tanh` (netedă, în [−1, 1]) merge bine cu greutăți mici; `relu` (`max(0, z)`) poate avea neuroni „morți" (mereu 0) și e mai sensibilă la scară.
- **Init scale** — greutățile și bias-urile inițiale (și ale rulărilor Random Search) se trag din `N(0, init_scale²)`. Prea mic → toți indivizii arată la fel (diversitate mică); prea mare → `tanh` saturat. Același număr stabilește și intervalul lui *Uniform reset* (±3·init_scale).

---

## 9. Environment

Grup restrâns implicit; **blocat după Start**. Modifică fizica LunarLander. (În Champion mode meteo se poate schimba live — vezi [secțiunea 11](#11-champion-mode--weather).)

| UI | Cheie | Interval | Implicit |
|---|---|---|---|
| **Gravity** | `problem.gravity` | −11.99 … −0.01 | −10.0 |
| **Wind** | `problem.enable_wind` | On / Off | Off |
| **Wind power** | `problem.wind_power` | 0 – 20 | 15.0 (vizibil doar cu Wind) |
| **Turbulence** | `problem.turbulence_power` | 0 – 2 | 1.5 (vizibil doar cu Wind) |

- **Gravity** — accelerația gravitațională (negativă). Mai aproape de 0 → aterizare mai ușoară (cădere lentă); mai mică (−11.99) → mai mult de frânat.
- **Wind / Wind power / Turbulence** — dacă vântul e activ, o forță laterală (până la *Wind power*) și un cuplu de rotație (până la *Turbulence*) acționează în timpul zborului. Fără bifa Wind cele două valori sunt ignorate. Vântul face fiecare teren „mai greu" și coboară scorul mediu.
- **Capcană:** o rețea antrenată fără vânt nu e obligată să fie robustă la vânt; testează-o în Champion mode.

---

## 10. Evaluation

Grup restrâns, vizibil doar cu **Advanced** și doar în modul de editare. **Blocat după Start.**

| UI | Cheie | Interval | Implicit |
|---|---|---|---|
| **Terrains per evaluation** | `evaluation.episodes_per_eval` | 1 – 10 | 1 |
| **Re-evaluate elites** | `evaluation.reevaluate_elites` | On / Off | On |
| **Terrain policy** | `evaluation.seed_policy` | New each generation (`per_generation`) / Fixed (`fixed`) | `per_generation` |
| **Validate every** | `evaluation.val_every` | 1 – 100 | 5 |
| **Validation terrains** | `evaluation.val_episodes` | 1 – 100 | 20 |
| **Final terrains** | `evaluation.final_episodes` | 10 – 500 | 100 |
| **Solved needs pad** | `evaluation.require_on_pad` | On / Off | On |
| **Min on pad** | `evaluation.min_on_pad_rate` | 0 – 1 | 0.9 |
| **Max episode time** | `evaluation.max_steps` | 200 – 1000 (pas 50) | 1000 |
| **CPU workers** | `evaluation.workers` | Auto (0) / 1 – N nuclee | Auto |

- **Terrains per evaluation** — câte terenuri (episoade) se joacă pentru un individ; fitness = media returnurilor pe ele. **Toți indivizii unei generații zboară exact aceleași terenuri** (*common random numbers*: seed-urile depind doar de `(seed_run, generație, k)`), deci diferențele dintre ei nu vin din „norocul" terenului. Cost: ×E episoade pe generație (buget = P × gens × E); în Experiment cu `budget_mode = episodes`, numărul de generații se micșorează corespunzător, deci comparațiile la buget egal rămân corecte. În modul vizual se văd toate cele E terenuri, unul după altul (episodul curent apare în scena); Turbo și Experiment rulează aceleași E terenuri fără desen.
  - **De ce contează zgomotul (*winner's curse*).** Cu un singur teren, cel mai bun individ al generației este adesea cel mai *norocos*, nu cel mai bun: scorul lui pe acel teren depășește cu mult scorul real. Exemplu observat: cel mai bun episod de antrenare ≈ 384, dar scorul final al aceluiași individ pe 100 de terenuri noi ≈ 159. Selecția pe astfel de scoruri propagă noroc, nu calitate; media pe E terenuri reduce abaterea standard a zgomotului cu ≈ √E.
- **Re-evaluate elites** — doar la algoritmul GA, când Elites > 0.
  - **On** (implicit, comportamentul istoric): elitele trecute în generația următoare sunt simulate din nou pe terenurile *noii* generații, deci fitness-ul lor e comparabil cu al copiilor și un scor norocos dintr-o generație veche nu mai e „moștenit". Costă P × E episoade pe generație (elitele incluse).
  - **Off**: elitele își păstrează fitness-ul din generația în care au fost evaluate și **nu mai sunt simulate** (se economisesc `Elites × E` episoade pe generație; contorul de episoade numără doar ce s-a simulat cu adevărat). Dezavantaj: un scor norocos rămâne neschimbat și poate domina selecția mult timp. În modul vizual elitele nu mai apar (se văd doar copiii).
  - Blocat după Start.
- **Terrain policy** (*seed policy*, *common random numbers*):
  - `per_generation` — seed-ul terenului depinde de `(seed_run, generație, k)`; toți indivizii unei generații zboară pe același teren, dar generația următoare are teren nou. Forțează **generalizare**: nu poți „memora" un singur teren. Dezavantaj: fitness-ul variază și din cauza terenului.
  - `fixed` — aceleași terenuri în toate generațiile. Fitness stabil, dar rețeaua poate **memora** terenul (scor bun la antrenare, slab pe terenuri noi).
- **Validate every / Validation terrains** — la fiecare `N` generații (și în ultima) cel mai bun individ al generației se rejoacă pe `M` terenuri **fixe** de validare (seed-uri 1 000 000 …), diferite de cele de antrenare. Se păstrează individul cu cel mai bun scor de validare din toată rularea (nu neapărat cel din ultima generație). Validare frecventă/mare = alegere mai fiabilă, dar mai scump. Seed-urile de validare sunt mereu aceleași, deci un mic bias de selecție e posibil — de aceea există scorul final.
- **Final terrains** — scorul raportat: individul cel mai bine validat joacă `final_episodes` terenuri **noi** (seed-uri 1 100 000 …, nefolosite niciodată la antrenare/validare). *Solved* = scor mediu ≥ 200 **și** (cu *Solved needs pad* pornit) cel puțin *Min on pad* din aceste terenuri se termină cu aterizare pe platformă. Scorul e numărul care se compară între variante.
- **Solved needs pad / Min on pad** — criteriu de **succes**, nu de antrenare (fitness-ul rămâne recompensa standard). Cu opțiunea pornită, o rulare e „rezolvată" doar dacă ≥ 90% din cele 100 de terenuri finale se termină cu **ambele picioare pe platformă**; altfel cardul de rezultat spune „Not solved — only N% on pad". Se aplică la scorul final (`h.solved`), la „Solved at generation N" / „Landed reliably" (validarea calculează și rata pe platformă pe cele M terenuri) și la rata de succes din Experiment. **Abatere de la definiția standard Gymnasium** (doar scor mediu ≥ 200): oprește-l (*Solved needs pad* = Off) pentru comparabilitate cu literatura. `target_fitness` rămâne un prag simplu pe scorul de validare. Rezultatele vechi din `experiments_out/` nu sunt recalculate. Doar LunarLander; blocat după Start.
  - **Alegerea campionului.** Cu *Solved needs pad* pornit, criteriul de pe platformă ghidează și **ce individ rămâne campion** al rulării (cel „mai bine validat" care primește scorul final), nu doar eticheta *solved*. La fiecare validare, un candidat cu rata pe platformă ≥ *Min on pad* îl bate întotdeauna pe unul sub prag, chiar dacă acela are scor mai mare; între candidați din aceeași clasă câștigă scorul mediu de validare mai mare. Până apare un candidat care trece pragul, alegerea e ca înainte (doar scorul); după aceea unul care nu trece nu mai poate înlocui campionul. Cu opțiunea oprită, campionul e ales doar după scor. **Evoluția nu se schimbă**: selecția, fitness-ul și reproducerea rămân identice; contează doar care individ este păstrat ca rezultat. Rata de pe platformă a campionului se vede în cardul de scor, la *Validation* (ex. „241.3 · 95% pad"), și se salvează în `summary.json` (`best_val_on_pad`) și în `stats.csv` (`champ_val_on_pad`).

- **Max episode time** (`max_steps`) — numărul maxim de pași ai unui episod LunarLander (50 pași = 1 s; UI: „600 steps · 12 s"). Se aplică **tuturor** episoadelor: antrenare, validare, scor final, Replay și Champion mode. Un episod tăiat de limită se termină cu rezultat **TIMEOUT** și își păstrează recompensa acumulată. Implicit 1000 = limita standard Gymnasium. O limită mai mică **accelerează antrenarea** (rachetele care plutesc nu mai țin generația pe loc până la 1000 de pași) și **penalizează implicit plutirea**; dar sub ~400 de pași aterizările lente și atente nu mai au timp să se termine, iar rețelele învață să se grăbească. Schimbă comparabilitatea cu benchmark-ul standard (scorurile de la 1000 și de la, de exemplu, 600 de pași nu sunt direct comparabile). Blocat după Start; în Champion mode există același control în cardul **Weather** (**Max time**), cu efect la următoarea aterizare.

- **CPU workers** (`workers`) — câte nuclee de procesor simulează populația în **Turbo** și în antrenarea fără interfață (`python -m ga_rocket_lab.cli train …`). **Auto** (0) = numărul de nuclee − 1 (minim 1); **1** = un singur nucleu, calea serială clasică. Blocat după Start.
  - **De ce nu GPU?** Timpul unei generații este dominat de fizica **Box2D** din LunarLander, care rulează doar pe CPU și este inerent secvențială (pas cu pas, cu ramificații). Rețeaua are doar 212 de parametri (`[8,16,4]`): un forward pe GPU ar costa mai puțin decât transferul datelor CPU↔GPU la **fiecare pas** de simulare, deci GPU-ul ar încetini, nu ar accelera. Singura resursă de paralelism utilă este numărul de nuclee: indivizii și episoadele sunt independente.
  - **Ce fac workerii.** Aplicația pornește o singură dată un grup de procese (metoda *spawn*, compatibilă cu Windows), care rămâne pornit între generații. În fiecare generație cele `P × E` episoade (populație × terenuri) se împart în blocuri; fiecare proces își are propriile medii Box2D, primește genomurile (în `float64`, exact ca în calea serială), terenurile (seed-urile) și setările vremii, și întoarce recompensa, rezultatul (aterizat / prăbușit / …), „pe platformă" și numărul de pași. Rezultatele se reasamblează în ordine fixă. Se paralelizează și validarea și scorul final (≥ 32 de terenuri).
  - **Rezultate identice.** Aceleași seed-uri, același forward al rețelei, aceeași ordine de însumare: fitness-ul, rezultatele și istoricul rulării sunt **identice bit cu bit** cu cele din calea serială, pentru orice număr de workeri. Se schimbă doar viteza (testat în `tests/test_parallel.py`).
  - **Accelerare așteptată.** Aproape liniară cu numărul de nuclee fizice pentru populații de ordinul sutelor (P = 100, E ≥ 1); sub ~20 de indivizi costul comunicării între procese domină. Prima generație include pornirea proceselor (câteva secunde pe Windows).
  - **Când nu se folosește.** Vitezele desenate (1×, 4×, 16×) simulează într-un singur proces, în pași sincronizați, pentru că interfața are nevoie de cadre; la trecerea Turbo ↔ viteză desenată (și înapoi) generația următoare folosește calea potrivită. În **experimente** fiecare rulare folosește un singur worker (rulările sunt deja împărțite pe nuclee, altfel ar fi supraîncărcare).

### Încercat și eliminat: fitness cu bonus pentru platformă

Am testat un fitness de antrenare cu bonus/penalizare pentru aterizarea pe platformă / lângă ea. Scor final pe 100 de terenuri noi (între paranteze: rata de aterizări pe platformă):

| Ponderi (bonus/penalizare) | Seed 1 | Seed 2 |
|---|---|---|
| ±50 | 0.7 (on pad 18%) | 41.0 (on pad 9%) |
| +20/−20 | 250.6 (86%) | 13.8 (eșuat) |
| +20/0 | −11.8 (eșuat) | 262.3 (90%) |
| +10/0 | 23.3 (eșuat) | 260.1 (88%) |
| Control (standard) | 267.8 (95%) | — |

Rezultatele au depins de seed și nicio setare nu a bătut în mod fiabil recompensa standard, care **penalizează deja distanța față de platformă**; campionul existent aterizează pe platformă în **95 din 100** de terenuri. Opțiunea a fost eliminată (rămâne contorul **On pad**); configurațiile vechi cu cheile `problem.pad_*` se încarcă în continuare (cheile sunt ignorate).

---

## 11. Champion mode — Weather

În Champion mode aplicația rulează campionii salvați (max. 6), fiecare în mediul lui, **toți pe același teren** (seed-uri de la 2 000 000), plus opțional o mulțime de rachete aleatoare. Panoul **Weather** se poate schimba în timp ce campionii zboară.

| UI | Interval | Implicit | Ce face |
|---|---|---|---|
| **Gravity** (slider + valoare) | −11.99 … −0.01 | −10.0 | Ca `problem.gravity` |
| **Wind** | On / Off | Off | Activează vânt + turbulență |
| **Wind power** | 0 – 20 | 15.0 | Forță laterală maximă |
| **Turbulence** | 0 – 2 | 1.5 | Cuplu de rotație maxim |
| **Max time** | 200 – 1000 pași (pas 50) | 1000 | Ca `evaluation.max_steps`; se aplică la următoarea aterizare |
| **New terrain** | On / Off | On | On = teren aleator nou la fiecare aterizare; Off = același teren se repetă |
| **Random crowd** | On / Off | On | 49 de rachete neantrenate (rețele aleatoare, `init_scale` 0.5) zboară alături, pentru contrast |

- Schimbările de meteo se aplică **la următoarea aterizare**; butonul **Apply now** încheie zborul curent și repornește imediat cu noul meteo.
- Contoarele **Landed** / **On pad** (rachete aterizate / aterizate cu ambele picioare pe platformă) se pot reseta cu **Reset counts**.
- Util pentru prezentare: crește vântul sau schimbă gravitația ca să arăți robustețea (sau lipsa ei) a unui campion antrenat într-un mediu calm.

---

## 12. Fereastra Experiment

Rulează fiecare **variantă** de `Runs per variant` ori, cu aceeași configurație de bază și **buget egal**, apoi compară statistic.

| UI | Interval | Implicit | Ce face |
|---|---|---|---|
| **Base settings** | config JSON / setările curente | — | Configurația comună; fiecare variantă modifică câteva chei din ea |
| **Variants** | listă (nume + suprascrieri `cheie=valoare`) | — | Fiecare variantă = un set de suprascrieri, ex. `mutation.sigma=0.5`. Nume unice; se pot edita, duplica, șterge |
| **Runs per variant** | 1 – 200 | 30 | Numărul de rulări independente pe variantă; seed-urile sunt 1000, 1001, … (aceleași pentru toate variantele) |
| **Budget in** | Episodes / Generations | Episodes | Cum se măsoară bugetul |
| **Episodes** / **Generations** | 1 – 5 000 000 | pop × gens din bază | Bugetul efectiv |
| **Workers** | 1 – 128 | nr. procesoare − 1 | Procese paralele (o rulare = un proces) |

- **Budget = Episodes** — fiecare variantă primește același număr de episoade; numărul de generații = `⌈buget / (population_size × episodes_per_eval)⌉`. E modul corect când variantele schimbă populația sau `episodes_per_eval`. Presetele RQ4–RQ6 folosesc 20 000 de episoade (RQ4: 400 de generații la P = 50).
- **Budget = Generations** — același număr de generații pentru toate; bugetul real diferă dacă variantele schimbă populația.
- Pentru fiecare rulare, `target_fitness` și `stagnation_generations` sunt dezactivate (nu se oprește mai devreme), iar seed-ul e cel al rulării.
- **Statistici** raportate: medie ± std, mediană, rata de succes (≥ 200 pe 100 de terenuri), episoade până la rezolvare, **Kruskal–Wallis** peste toate variantele, apoi teste pereche **Mann–Whitney U** bilaterale cu corecție **Holm**, și mărimea efectului **Cliff's δ**. „Fără diferență semnificativă" înseamnă p(Holm) ≥ 0.05, nu că variantele sunt egale — cu 30 de rulări putem detecta doar diferențe medii/mari.
- Variantele din același `group` se compară doar între ele.

---

## 13. Setări recomandate

Rezultatele din `experiments_out/*/summary.md` (30 de rulări / variantă, buget 20 000 de episoade, scor = media pe 100 de terenuri noi). Atenție: începând cu RQ7 „rezolvat" înseamnă **scor ≥ 200 și ≥ 90 % aterizări pe platformă**, deci ratele de succes din RQ7–RQ11 sunt mai mici decât cele din RQ1–RQ6 (criteriul vechi: doar scor ≥ 200). „Pe platformă" = procentul mediu de aterizări exact pe pad.

### Noul `presets/default.json` (confirmat în RQ11)

`tournament k = 5` + `BLX-α` (α = 0.5, rate 0.8) + mutație gaussiană `rate = 0.05`, σ₀ = 0.5 **auto-adaptiv** (`self_adaptive`, σ ∈ [0.02, 1.0]), `elitism = 2`, populație 50. Vechea configurație (uniform, k = 3, σ = 0.2 constant) e păstrată în `presets/legacy_default.json`.

### Experimente cu un singur factor (RQ1–RQ6, criteriul vechi de succes)

| Întrebare | Rezultat | Concluzie |
|---|---|---|
| **RQ1** Baselines | GA 157 (53 %) ≫ Hill Climbing −15 (0 %) ≈ Random Search −65 (0 %); GA e semnificativ mai bun decât ambele (Cliff's δ +0.74 / +0.95) | Folosim GA |
| **RQ2** Selection | Tournament **k = 5**: 205 (**77 %**); k = 2: 193 (70 %); truncation 0.3: 175 (63 %); roulette: 147 (50 %); rank s = 1.7: 114 (40 %). Semnificativ: tournament k = 5 și k = 2 bat rank | `tournament`, **k = 5** |
| **RQ3** Crossover | **BLX-0.5**: 236 (**90 %**, std 42 — cea mai mică varianță); neuron-wise 213 (77 %); one-point 196 (80 %); none 177 (60 %); uniform 157 (53 %). Doar BLX-0.5 e semnificativ mai bun decât `none` (p = 0.029) | `blx`, **α = 0.5** |
| **RQ4** Mutation | **σ = 0.5**: 236 (**90 %**); σ = 0.2: 157 (53 %); σ = 0.1: 124 (43 %); σ = 0.05: 55 (17 %); decădere exponențială (0.3, γ = 0.985, σ_min = 0.02): 88 (20 %). σ = 0.5 bate semnificativ toate celelalte; decăderea e mai slabă decât σ = 0.2 | `gaussian`, **σ = 0.5 constant** |
| **RQ5** Elitism | 0: 192 (67 %); 1: 213 (80 %); 2: 157 (53 %); 5: 215 (80 %). Nicio diferență semnificativă (Holm p ≥ 0.08) | Efect mic; rămâne 2 |
| **RQ6** Generalizare | seed per generație: 157 (53 %) ≫ seed-uri fixe −87 (0 %); δ = +0.87 | `per_generation` obligatoriu |

### RQ11 — confirmare (combinația câștigătorilor) ← **a produs noul default**

| Variantă | Medie ± sd | Mediană | Succes | Pe platformă |
|---|---|---|---|---|
| Default (vechi) | 155.6 ± 116.1 | 211.2 | 13 % | 50 % |
| Recommended σ0.5 | 238.8 ± 40.7 | 248.8 | 20 % | 77 % |
| Recommended σ0.8 | 242.2 ± 26.3 | 251.9 | 27 % | 79 % |
| **Recommended + self-adaptive (σ₀=0.5)** | **246.9 ± 20.3** | 247.7 | **37 %** | **82 %** |

Mann–Whitney/Holm: toate cele trei variante recomandate bat Default (p = 0.009 / 0.010 / 0.004; Cliff's δ = −0.47 / −0.46 / −0.51, deci mediu–mare); între ele nu există diferențe semnificative (p = 1). **Concluzie:** câștigătorii individuali se combină bine (media +83…+91, varianța de 3–6× mai mică). Alegem varianta auto-adaptivă (cea mai bună medie, rată de succes și aterizare pe pad, cea mai mică varianță), deși avantajul față de σ constant nu e semnificativ statistic.

### RQ7 — zgomotul evaluării (mai multe terenuri, elite reținute)

| Variantă | Medie ± sd | Mediană | Succes | Pe platformă |
|---|---|---|---|---|
| 1 teren | 155.6 ± 116.1 | 211.2 | 13 % | 50 % |
| 3 terenuri | 150.3 ± 129.3 | 227.3 | 30 % | 52 % |
| 1 teren, elite reținute | −37.6 ± 90.1 | −70.1 | 0 % | 8 % |
| 3 terenuri, elite reținute | 28.0 ± 123.4 | −29.1 | 3 % | 21 % |

1 vs 3 terenuri: p = 0.64 (fără diferență). Elitele reținute (fără re-evaluare) sunt **mult mai rele** (δ = +0.80 și +0.57 în favoarea re-evaluării, p < 0.001): scorul „norocos" al unui elit pe un teren vechi îl menține artificial în populație. **Concluzie:** nu schimbăm nimic; `reevaluate_elites = true` rămâne obligatoriu; 3 terenuri costă 3× mai mult per evaluare fără câștig semnificativ la buget egal.

### RQ8 — pas de mutație adaptiv (pornind de la default vechi + σ = 0.5)

| Variantă | Medie ± sd | Mediană | Succes | Pe platformă |
|---|---|---|---|---|
| σ = 0.5 constant | 235.8 ± 71.8 | 257.9 | 30 % | 77 % |
| σ descrescător exp. | 87.7 ± 119.5 | 126.3 | 0 % | 27 % |
| Self-adaptive (σ₀=0.5) | 224.3 ± 86.6 | 250.9 | 23 % | 74 % |
| Regula 1/5 (σ₀=0.5) | 242.6 ± 21.5 | 244.0 | 33 % | 79 % |

Constant, self-adaptive și 1/5 sunt statistic echivalente (p ≥ 0.39), toate bat net decăderea exponențială (δ ≈ −0.8…−0.9). **Concluzie:** adaptarea nu bate un σ bine ales, dar reduce varianța (regula 1/5: sd 21 vs 72) și nu mai cere reglaj; în RQ11 varianta self-adaptive a fost cea mai stabilă în combinația completă. Regula 1/5 e o alternativă la fel de bună.

### RQ9 — restart la stagnare

| Variantă | Medie ± sd | Mediană | Succes | Pe platformă |
|---|---|---|---|---|
| Fără restart | 155.6 ± 116.1 | 211.2 | 13 % | 50 % |
| Restart, răbdare 20 | 201.6 ± 87.2 | 229.3 | 3 % | 61 % |
| Restart, răbdare 40 | 225.3 ± 61.3 | 247.0 | 20 % | 70 % |

Kruskal–Wallis p = 0.063; nicio pereche semnificativă (cel mai bun: răbdare 40, p = 0.071, δ = −0.34). **Concluzie:** tendință pozitivă, dar nesemnificativă pe baza vechiului default; nu e activat implicit (de testat peste noul default).

### RQ10 — modelul cu insule

| Variantă | Medie ± sd | Mediană | Succes | Pe platformă |
|---|---|---|---|---|
| 1 insulă | 155.6 ± 116.1 | 211.2 | 13 % | 50 % |
| 4 insule inel, migrare la 20 | 225.1 ± 45.4 | 233.2 | 20 % | 68 % |
| 4 insule inel, migrare la 5 | 247.2 ± 17.7 | 248.3 | 20 % | 79 % |
| 4 insule fără migrare | 179.5 ± 51.0 | 182.2 | 10 % | 38 % |

4 insule cu migrare la 5 generații bat o singură populație (p = 0.003, δ = −0.51) și bat clar varianta fără migrare (δ = +0.81); migrarea la 20 e între ele. **Concluzie:** insulele cu migrare frecventă ajută și reduc mult varianța (sd 18 vs 116), dar **nu au fost testate împreună cu noul default** — recomandat ca opțiune (`islands.count = 4`, `ring`, `migration_interval = 5`), neactivat implicit.

### RQ12 — arhitectura rețelei (pe noul default)

Toate variantele folosesc noul default (turneu k = 5, BLX-0.5, σ auto-adaptiv pornind de la 0.5), cu același buget și aceleași seed-uri; se schimbă doar `network.hidden`.

| Rețea | Gene | Medie ± sd | Mediană | Min | Succes | Episoade până la rezolvare | Pe platformă |
|---|---|---|---|---|---|---|---|
| [8, 8, 4] | 108 | 244.2 ± 35.8 | 254.5 | 94.1 | 23 % | 10 407 | 81 % |
| **[8, 16, 4]** (default) | **212** | **246.9 ± 20.3** | 247.7 | **197.5** | **37 %** | **10 075** | **82 %** |
| [8, 32, 4] | 420 | 242.1 ± 18.6 | 245.1 | 176.7 | 23 % | 12 800 | 79 % |
| [8, 16, 8, 4] | 316 | 217.6 ± 55.8 | 237.2 | 0.0 | 7 % | 14 050 | 70 % |
| [8, 16, 16, 4] | 484 | 220.4 ± 37.6 | 219.6 | 127.7 | 17 % | 16 250 | 71 % |

Kruskal–Wallis p = 0.0004. Un singur strat ascuns (8, 16 sau 32 de neuroni) dă rezultate statistic echivalente (p ≥ 0.26). Două straturi ascunse sunt mai slabe: [8,16,16,4] pierde la [8,16,4] (p = 0.034, δ = +0.43), iar ambele variante cu 2 straturi pierd la [8,8,4] (p ≤ 0.025, δ ≈ +0.45…+0.49); [8,16,8,4] vs [8,16,4] e la limită (p = 0.056). Rulările cu 2 straturi au nevoie și de mai multe episoade până la rezolvare (14–16 k vs 10 k).

**Concluzie:** păstrăm `[8,16,4]`. LunarLander are doar 8 intrări, deci un strat ascuns ajunge; la neuroevoluție fiecare pondere e o genă, iar straturile în plus măresc spațiul de căutare mai repede decât îmbunătățesc politica. Regula practică: pornește cu un strat, crește numărul de neuroni doar dacă rezultatele sunt slabe peste tot (underfitting) și alege cea mai mică rețea care atinge performanța maximă. Rezultatele sunt pentru bugetul de 20 000 de episoade; cu buget mult mai mare, rețelele mari ar putea recupera diferența (netestat).

### Ce rămâne de făcut / interpretare

- Rata de succes pe 30 de rulări are incertitudine mare (±10–15 puncte procentuale); criteriul „≥ 90 % pe pad" e sever, de aceea cifrele sunt mici; mediile și „pe platformă" sunt mai informative.
- Combinația noului default cu insule (RQ10), regula 1/5 (RQ8) sau restart (RQ9) nu a fost măsurată; fiecare a ajutat doar față de vechiul default.
- Decăderea exponențială a lui σ este în continuare slabă; nu o recomandăm.

### Campion cu noul default

`champions/ga-new-default-p100-s2026.json` (noul default, P = 100, 400 generații, seed 2026), evaluat pe 100 de terenuri noi: **medie 254.2 ± 93.8, 93 % aterizări, 82 % pe platformă** (3 prăbușiri, 1 ieșire din cadru, 3 timeout). Pentru comparație, campionul `ga-tour5-blx-gauss0.8-s1899366873` (vechi): 159.4, 66 % / 28 % pe platformă.
