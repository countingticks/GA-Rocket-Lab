# GA Rocket Lab — UI redesign spec (minimal)

> For the implementer. The visual target is **`docs/ui-redesign/preview.html`**. Open it in a browser; the pills at the top switch between 11 screens. Match it closely. Where this text and the preview disagree, **this text wins**.
> This document **replaces** SPEC.md §6.1, §6.2, §6.4, §6.5 (presentation only), §6.9 (presentation), §6.10, and the placement of §7 Runs. Behaviour **does not change** unless stated here: the state machine (§6.3), speeds, replay, parameter control, champion logic and experiments stay as they are.
> UI text stays in English. Keep all existing tests green and add the new ones from §10.

---

## 0. Direction and hard rules

**Reference feel:** the OpenAI and Claude websites/apps. That means neutral grey dark surfaces (no brown or warm tint), lots of empty space, rounded pill buttons, soft cards, sentence-case plain-language labels and almost no chrome. The rocket scene is the hero; the only other things on screen are the score and one chart.

Hard rules:
1. **Minimal.** If a piece of information is not needed to understand what is happening right now, it is not on screen. It goes in a tooltip, a menu, or a detail view.
2. **No icons.** No `QIcon` on buttons, menus, tabs or list items. No emoji or glyphs (▶ ⏸ ⏹ ⟲ 🎬 🎲 ⚠ ✓ ✗). Buttons are text-only.
   Allowed non-text marks: the combo-box caret, checkbox ticks, toggle switches, and colour dots for champions / compared runs / experiment variants.
3. **The primary button is a light pill** (INK background, dark text), not orange. The one accent colour (`FLARE`) means only these things:
   - the best individual in the scene and the best curve;
   - pending (changed, not yet applied) values;
   - the best variant in experiment results.
4. **Plain-language labels.** `Best score`, `Average`, `This generation`, `Tournament size`, `Strength σ`, `Landed reliably`, `Not solved`, `Is the difference real?`. Technical names (k, p_m, Cliff's δ, …) go in tooltips.
5. **One stylesheet.** All styling lives in `ga_rocket_lab/ui/style.qss`, templated from tokens in `theme.py` and applied once. No `setStyleSheet` calls scattered in widgets. Variants use `setObjectName` or a dynamic property (`variant="primary"`, then unpolish/polish).
6. Every interactive widget has **hover, pressed, focus (visible ring) and disabled** states.
7. Numbers that change at runtime use the **mono font with tabular figures**.

---

## 1. What goes away (compared to the current app)

| Remove | Where it goes instead |
|---|---|
| Menu bar (File / Run / View / Experiment / Help) | A text button `Menu` next to the app name opens one `QMenu` with the same items as submenus. Shortcuts keep working. |
| Status bar and the header status text (`Running · 0.5 s / generation`) | Nothing. The primary button label (Pause / Resume / New run) and the scene HUD show the state. Errors appear as a toast (§5.6). |
| Bottom transport bar | Header, right side (§3). |
| Replay row (`Replay gen [65] [on validation seed] [Replay]`) | **Click on the Progress chart** = replay that generation. Plus the `R` key (replays the last generation) and Menu → Run → Replay generation… (a small dialog with the spin box and the validation-terrain checkbox). The hint `Click the chart to replay that generation` sits under the chart. |
| Population strip (it was in the previous preview) | Not implemented. |
| Left settings panel | A **Settings drawer** that opens on demand (§4). |
| Stats bar with 7 boxes | Score card (§5.2). |
| `Show: All / Elites / Best` filter in the scene | Menu → View → Show all / Elites only / Best only. |
| `worst` and `best ever` curves, validation dots | Off by default; Menu → View → Chart details turns them on. |
| Dice button, Run name field, Restore defaults button | Seed field right-click → Randomize; Run name under Advanced; Restore defaults inside the Presets menu. |
| Runs tab in the bottom area | A **Runs page** (§7). |

Bugs to fix at the same time:
- Runs from killed processes stay `running` forever. On startup, any run whose status is `running` and that is not this app's live run must be shown as `Interrupted`.
- `docs/screenshots/06_*` and `07_*` show Train mode, not Champion mode. Regenerate all screenshots (§10).

---

## 2. Tokens (`theme.py`)

Replace every existing colour constant.

```python
# surfaces — pure neutral greys (no hue, no warm/brown tint), only lightness moves
BG        = "#171717"   # window
SURFACE   = "#212121"   # cards, drawer, menus, tooltips
SURFACE_2 = "#2C2C2C"   # selected pill, hovered list row
FIELD     = "#141414"   # inputs, pill tracks, progress tracks (inset = darker)
SCENE     = "#0F0F0F"   # sim viewport
LINE      = rgba(255,255,255,0.07)
LINE_2    = rgba(255,255,255,0.12)
HOVER     = rgba(255,255,255,0.05)
FOCUS     = rgba(245,245,245,0.45)   # 2 px focus ring (neutral, not orange)

# text
INK   = "#F5F5F5"; INK_2 = "#B4B4B4"; INK_3 = "#8E8E8E"; INK_4 = "#5E5E5E"

# meaning
FLARE = "#E58B4E"   # the one accent (rule 3)
GOOD  = "#7DBE96"   # landed, solved, significant
BAD   = "#D9776B"   # crashed, delete

# world
GROUND = "#262626"; GROUND_EDGE = "#444444"

# champions / compared runs / experiment variants only, in this order
SERIES = ["#E58B4E", "#8FB3D9", "#8CC7A6", "#C2A8E0", "#D9C77F", "#D99BB8"]
```
Delete `ELITE`, `WARN`, `OK`, `BAD` (old), `ACCENT`, `PANEL`, `SURFACE` (old), `BORDER`.

**Fonts:** bundle **Geist** (400, 500, 600) and **Geist Mono** (400, 500) in `ga_rocket_lab/ui/fonts/`. They are OFL-licensed; take the TTFs from the official `vercel/geist-font` GitHub release and include `OFL.txt`. Load them with `QFontDatabase.addApplicationFont`. If loading fails, fall back to `Segoe UI` / `Consolas`, log a warning and keep going. Use **pixel sizes**.

| Role | Font | px | Weight | Colour |
|---|---|---|---|---|
| Score (hero) | Mono | 52 | 500, −4% tracking | INK |
| Result / replay score | Mono | 28 | 500 | INK or GOOD |
| Stat value | Mono | 16 | 500 | INK (current) / INK_2 (others) |
| Titles (drawer, cards, Runs) | Sans | 15 | 500 | INK |
| Body, table cells | Sans | 14 / 13 | 400 | INK / INK_2 |
| Buttons, fields, labels | Sans | 13 | 500 (buttons) / 400 | INK / INK_2 |
| Captions, hints, axis ticks | Sans / Mono | 12 / 11 | 400 | INK_3 / INK_4 |

**Shape and spacing:** 4 px grid. Window gutter 20. Gap between cards 16. Cards: radius 16, padding 20–24, `SURFACE`, no border. Buttons and pills: fully rounded. Fields: radius 10, height 34. Header 56.

---

## 3. Window layout

```
┌ header 56 ─────────────────────────────────────────────────────────────────────────────┐
│ GA Rocket Lab  Menu         ( Train | Champion | Runs )        Settings (1×|4×|16×|Turbo) Next  Stop  [ Pause ] │
├────────────────────────────────────────────────────────────┬────────────────────────────┤
│ ┌ scene card (flex) ───────────────────────────────────┐   │ ┌ score card ────────────┐ │
│ │ Generation 66 of 200                                 │   │ │ Best score             │ │
│ │                                                      │   │ │ 270.5                  │ │
│ │                 rockets + terrain                    │   │ │ Landed reliably · …    │ │
│ │                                                      │   │ │ ━━━━━━━━━━━━━━━┃━━     │ │
│ │                                                      │   │ │ 6 stats                │ │
│ │                                                      │   │ └────────────────────────┘ │
│ │                                                      │   │ ┌ chart card ────────────┐ │
│ │                                                      │   │ │ (Progress|Diversity|Network) │
│ └──────────────────────────────────────────────────────┘   │ │ chart                  │ │
│                                                            │ └────────────────────────┘ │
└────────────────────────────────────────────────────────────┴────────────────────────────┘
```
- The header is a 3-zone grid: left = app name (14/600) + `Menu` (13, INK_3, ghost button); centre = mode pills `Train | Champion | Runs`, always centred; right = the actions for the current mode.
- Body: 20 px gutter on left, right and bottom. Two columns: the scene card (flex) and a **400 px side column** (min 360) with the score card on top and the chart card filling the rest. No splitters.
- Minimum window 1280×720. At that size the side column is 360, the score card hides its 6-stat grid (it reappears from 820 px window height up), and the chart keeps at least 200 px.

**Header actions per mode:**
- Train: `Settings` (ghost), speed pills `1× 4× 16× Turbo` (small), `Next` (ghost; enabled only when Paused), `Stop` (outline), primary pill = `Start` / `Pause` / `Resume` / `New run`, depending on the state.
- Champion: `New terrain` (ghost; = the old "Apply now"), speed pills `1× 4× 16×`, primary `Pause` / `Resume`.
- Runs: `Open folder` (ghost).
- Mode switching rules from SPEC §6.3 apply: the Champion and Runs pills are disabled while Running, with the tooltip `Pause training first`.

---

## 4. Settings drawer
- Opens with the `Settings` button or `Ctrl+,`. Closes with `Close`, Esc, or a click on the scrim. It is a 360 px panel floating over the left of the body: inset 12 px from the left, top and bottom, `SURFACE`, radius 16, 1 px LINE, soft shadow `0 24 48 rgba(0,0,0,.35)`. The rest of the window gets a 45% dark scrim. Slide-in 200 ms ease-out (transform/opacity only).
- **In Idle it is open by default**, and it closes automatically on Start. It can be opened in any state.
- Header: `Settings` (15/500) + ghost `Close`. Footer (1 px LINE on top):
  - Idle: an `Advanced` toggle on the left and a ghost `Presets` button on the right. Presets opens a menu with the preset files, `Restore defaults`, `Save current as…` and `Load from file…`.
  - Paused with changes: `2 changes apply when you resume` (12, FLARE) + ghost `Discard`.
- Body: groups separated by 1 px LINE, no boxes. A group title is 13/500 INK, with optional meta text on the right (12, INK_4). A collapsed group is a single line: the title in INK_2 and a mono summary on the right (`8 · 16 · 4`, `Calm`, `Wind 15.0`).
  - Rows use a 2-column grid: **label 120 px** (13, INK_2) and the field filling the rest. Fields: `FIELD` background, 1 px LINE, radius 10, height 34, numbers right-aligned in mono. Spin boxes have **no arrow buttons**: edit by typing, arrow keys, or the wheel while focused. Combo boxes show a small chevron caret. Two values can share a row (`Population` → `50` | `200 gens`).
  - Group order: **Run** (Algorithm, Population + generations, Seed) → **Selection** → **Crossover** → **Mutation** → **Elitism** → **Network** (collapsed) → **Environment** (collapsed) → **Evaluation** (collapsed, Advanced only). Advanced also shows Run name, σ schedule, σ_min, γ, Clip genes, Target fitness, Stagnation stop, Init scale.
- **Running:** the drawer can be opened, but every field is shown as read-only text (no field background or border, INK_2, left-aligned). The meta text of each group reads `Locked while training`.
- **Paused:** the drawer shows only Selection, Crossover, Mutation and Elitism as editable, with `Editable while paused` as the meta of the first group. Locked groups are folded into one collapsed line, `Run, network, environment · locked while training`. A changed field gets a FLARE border at 55% with a 6% FLARE tint, and the old value is shown struck through inside the field on the left (mono 12, INK_4). **Resume in the header is the only primary action; it applies the changes.**
- Validation errors: the field border turns BAD, a 12 px BAD message appears under the row, and the primary `Start` is disabled with a tooltip naming the problem.

---

## 5. Train mode

### 5.1 Scene card
- `SCENE` background, radius 16 (clip the painter to the rounded rect). The world is scaled uniformly to fit and **anchored to the bottom**; extra space becomes sky. The ground extends to the card edges left and right (extend the first and last terrain points horizontally).
- Ground: `GROUND` fill, 1 px `GROUND_EDGE` contour. Pad: 2 px INK line with round caps. Flags: thin INK_3 pole, small INK_2 pennant.
- Landers (translucent fill + outline, legs as lines):
  - crowd: INK at 26% (stroke) / 7% (fill);
  - elites: INK 75% / 16%;
  - best: FLARE / FLARE 30%, drawn last;
  - landed: GOOD / 14%; crashed and out of bounds: BAD 50%, no fill, fading out over 500 ms; timeout: INK 12%.
  - Engine flame: a FLARE triangle at 90% opacity (45% on crowd landers), with ±20% length jitter.
- **HUD:** only `Generation 66 of 200`, top-left, 20/16 px inset, mono 13; the numbers are INK, the words INK_3.
- **Turbo:** the last frame stays, under a `SCENE` 78% veil, with centred text `Turbo` (16/500) and `Drawing is paused. Charts keep updating.` (13, INK_3).
- **Run finished:** a floating card 24 px above the bottom, centred. It is `SURFACE_2` at 94% with blur, radius 20, padding 20/28, and contains:
  - `Final score` (12, INK_3) above a mono 28 value (GOOD if solved);
  - `Result`: `Solved at generation 142` or `Not solved` or `Stopped at generation 77`, with `Averaged over 100 new terrains` (12, INK_4) under it;
  - buttons `Save as champion` (outline) and primary `New run`.
  The HUD is hidden while the card is shown. Esc dismisses the card; Menu → View → Show last result brings it back.
- **Replay:** a floating pill 16 px from the top, centred (`SURFACE_2` 92%, radius 999): `Replaying the best of generation 65 · score 231.4` + small outline `Replay again` + small primary `Done` (Esc). The HUD is hidden. The trail is a dashed FLARE 35% line. The side column shows that individual's numbers and network.

### 5.2 Score card
- Padding 24.
- `Best score` (13, INK_3), then the hero value (mono 52) — this is the best-ever fitness.
- Subline (13): `Landed reliably · validated 241.2` (`Landed reliably` in GOOD) when the last validation is ≥ 200; otherwise `Not landing reliably yet` (INK_3).
- **Track:** 6 px FIELD bar with radius 3, from −300 to +300, filled up to the best score (INK_2, or GOOD once the validation is ≥ 200). A 2×16 px INK_3 tick marks 200, with the label `200 = solved` (mono 12, INK_4) centred under it.
- **Stats:** a 3×2 grid, label 12 INK_3, value mono 16:
  - `This generation` (INK);
  - `Average`, `Validation` (INK_2);
  - `Generation` `66 / 200` (`66` in INK, `/ 200` in INK_4);
  - `Episodes`, `Elapsed` (`0:44`) (INK_2).
- Tooltips on each stat explain it in one sentence.

### 5.3 Chart card
- At the top, small pills `Progress | Diversity | Network`.
- **Progress** (pyqtgraph, themed): transparent background, no frame, no axis titles.
  - Only three horizontal grid lines (−200, 0 at 8% white, 200), tick labels mono 11 INK_4; the X axis shows only `0` and the current generation.
  - Series: Best = FLARE 1.75 px with a 3.5 px dot on the last point; Average = INK_4 1.5 px.
  - Solve line: GOOD at 50%, dashed (2/5), unlabelled; the legend explains it.
  - Legend row above the plot (12, INK_3): `Best`, `Average`, `Solved`.
  - Parameter-control changes: a vertical INK_4 dashed line + mono 11 INK_3 label `σ 0.20 → 0.05`.
  - Y range auto-fits Best/Average with 8% padding and is at least [−300, 330].
  - Hover shows a crosshair and a small SURFACE_2 tooltip: `Generation 37 · best 214.6 · average 88.2`.
  - Click (Paused/Finished) = replay that generation. Under the chart: `Click the chart to replay that generation` (12, INK_4). While Running, the click does nothing and the hint is hidden.
- **Diversity:** the same style, one INK_2 line (gene std). σ appears only if Menu → View → Chart details is on.
- **Network:** inputs `x, y, vx, vy, angle, spin, leg L, leg R`; outputs `idle, left, main, right`.
  - Edges: positive weights FLARE, negative INK_2, opacity ∝ |w|², hidden below 0.05.
  - Nodes: filled by activation; the chosen action has a 2 px INK ring and an INK label.
  - Instead of the legend, one line: `8 inputs → 16 → 4 actions · 212 weights found by the GA` (built from the real architecture).

### 5.4 Keyboard
Unchanged: Space (primary), N (next), R (replay last generation), Esc (close drawer / exit replay / dismiss card), 1–4 (speed), Ctrl+R (reset), Ctrl+E (experiment). New: `Ctrl+,` opens Settings.

### 5.5 Disabled and empty states
- Idle: the scene shows generation 0 standing on the pad area and the HUD reads `Ready · 50 rockets`. The score card shows `—` and `Press Start to train`. The chart shows `No data yet` (13, INK_4), centred.
- Disabled buttons: text INK_4, border LINE; the primary becomes SURFACE_2 with INK_4 text.

### 5.6 Toasts
Errors and confirmations (`Saved as champion`, `Run saved`) appear as a small `SURFACE_2` pill, bottom-centre of the window, for 4 s (BAD text for errors). There is no status bar.

---

## 6. Champion mode
- The scene card is the same. The gen-0 crowd is drawn at 45% of the Train crowd opacity, and champions are drawn in their SERIES colours. HUD: `Landing 14 · wind 18.0` (or `· calm`).
- Side column, two cards:
  1. **Champions:** the title `Champions` with `Landed` right-aligned (both 13, INK_3). Each 40 px row (radius 10, HOVER on hover, SURFACE_2 when selected) has a checkbox, a 10 px colour dot, the name (13) and `13 / 14` (mono, `/ 14` in INK_4) right-aligned, or `off` when unchecked. Right-click a row for `Rename`, `Save as…` and `Remove from list`. Under the list: small outline `Add` (a menu with `From file…` and `Current best`) and a ghost `Reset counts`.
  2. **Weather:** the title `Weather`. Rows: Gravity (slider with a 4 px rail, 16 px INK knob, and a mono field beside it), `Wind` toggle, `Wind power`, `Turbulence`, `New terrain` toggle, `Random crowd` toggle. Pending values use the changed-field style from §4. At the bottom: `Applies on the next landing` (12, FLARE) + small outline `Apply now`.
- No network or results table in this mode. The landed counts live in the champions list; the mean score is in the row tooltip.

---

## 7. Runs page
- Body: a table card (flex) + the 400 px side column.
- Table card header: `Runs` (15/500), the hint `Tick up to six to compare` (13, INK_3), and a pill search field (260 px, `Search runs`) on the right.
- **Columns (7):**
  - checkbox, filled with the run's SERIES colour when ticked;
  - `Run` (name, INK);
  - `Started` (`Nov 8, 14:01`);
  - `Setup` (`Tournament · uniform · σ 0.20`);
  - `Generations`;
  - `Final score` (mono, GOOD if solved);
  - `Result`: `Solved` GOOD, `Not solved`, `Stopped`, `Interrupted`, `Error` BAD, `Training` FLARE. If the run was tweaked, append ` · changed` and colour it FLARE.
- Header row 40 px (12, INK_3, no background); body rows 48 px with a 1 px LINE on top; the selected row is HOVER with radius 10. Click a header to sort.
- Side column:
  1. A detail card: the run name (13, INK_3), the final score (mono 52), a subline (`Solved at generation 142 · 8 min 25 s`), then small buttons `Use these settings`, `Save as champion`, and a danger ghost `Delete` (right-aligned; asks for confirmation).
  2. A chart card: `Best score over time` (13, INK_3), a legend with the ticked runs, and their curves in SERIES colours.

---

## 8. Experiment window
- Same tokens, header style and cards. Header: `Experiment` + the question as subtitle (13, INK_3; `Which selection works best?`, taken from the preset's new `question` field, falling back to the name). Centre: pills `Setup | Progress | Results`. Right: `150 runs · 1 h 12 min` (13, INK_3) and a ghost `Copy table` (copies the Markdown summary).
- **Results:**
  - A full-width table card with columns `Variant` (dot + name; the best variant by median gets a FLARE dot, the others INK_4), `Average ± sd`, `Median`, `Solved` (`24 of 30`).
  - Under it, two cards side by side:
    - `Final scores`, with the caption `30 runs per variant. The dashed line is the solve threshold.` It holds the boxplot: boxes with radius 6, 14% fill, median 2 px, the best variant in FLARE, the others INK_3.
    - `Is the difference real?`, with the caption `Mann–Whitney U with Holm correction. Kruskal–Wallis p < 0.001.` It holds a table `Comparison | p | Verdict`, where p is GOOD when < 0.05 and the verdict is plain text (`Tournament 5 better`, `No real difference`).
  - A ghost `Details` button reveals Min/Max/Cliff's δ and the convergence chart. All of them stay in the exported files.
- **Setup / Progress:** same row-grid form style as the drawer. Progress bars are 6 px FIELD tracks (INK_2 fill, GOOD when done). The log is mono 12 INK_2 in a FIELD card.

---

## 9. Motion
- Drawer slides in/out in 200 ms with ease-out (transform/opacity only). Result card, replay pill and toasts fade in over 150 ms.
- Crashed landers fade out over 500 ms (unchanged). Nothing else animates.

---

## 10. Acceptance
1. `rg -n "setIcon|QIcon|setStyleSheet" ga_rocket_lab/ui` finds only the single stylesheet application in `theme.py`. No ▶⏸⏹⟲🎬🎲⚠✓✗ characters in `ga_rocket_lab/ui`.
2. Update `scripts/make_screenshots.py` so that each file shows what its name says:
   `01_idle_settings`, `02_running`, `03_paused_changes`, `04_turbo`, `05_finished`, `06_replay`, `07_network`, `08_champion`, `09_runs`, `10_experiment_results`.
   Compare each one with the matching preview screen and fix differences in layout, colour, type and spacing.
3. At 1920×1080 and 1280×720 nothing is clipped or overlapping. Long names in tables are elided, with the full name in a tooltip.
4. All shortcuts in §5.4 work, and focus rings are visible when tabbing.
5. New offscreen tests:
   - the drawer opens in Idle and closes on Start;
   - locked fields are read-only but not disabled (the text stays readable);
   - clicking the Progress chart while Paused starts a replay of that generation;
   - interrupted runs are detected on startup;
   - the Progress Y range is not driven by `worst`;
   - no `QIcon` is set on any `QAbstractButton` in the main window or the experiment window.
6. `uv run pytest` passes. Commit as `UI redesign`. Update the README screenshots.
