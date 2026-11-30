# XMage spike: MagicLP-5 against XMage's AI through mage-bench

The spike seats `magiclp-5.bin`, unchanged, in [XMage](https://github.com/magefree/mage). It plays against XMage's own AI (`COMPUTER_MAD`) using the match harness from [mage-bench](https://github.com/GregorStocks/mage-bench) (MIT). It tried two ways of seating the net:

1. **Bridge pilot (m1).** A Python client replaces mage-bench's sleepwalker. It reads prompts through mage-bench's MCP bridge, the route mage-bench built for LLM players.
2. **Java player (j1).** A new XMage player type, "Computer - magiclp", runs inside the server. It asks a Python decision server for the net's choice on priority, attacks, blocks and mulligans, and lets the mad AI make every other choice. This is the same split the phase spike used.

Both played the same 50 deck-swapped pairs: same decks, same order, seed 1. A headless runner then played the Java player on those pairs without mage-bench: once at the same skill (h1), and once against a stronger AI (h2).

## Results

| run | MagicLP plays through | games | score | median last turn |
|---|---|---|---|---|
| m1 | bridge pilot | 100 | 0.480 ± 0.049 | 9 |
| j1 | Java player | 100 | **0.610 ± 0.050** | 8 |
| h1 | Java player, headless, AI skill 1 | 100 | **0.690 ± 0.045** | 17* |
| h2 | Java player, headless, AI skill 6 | 100 | **0.630 ± 0.045** | 18* |

\* XMage's own turn counter, which counts both players' turns. mage-bench's counts each player's turns.

- **The Java player beats XMage's AI.** Each pair plays both decks on both sides, so the AI against itself would score about 0.50. At 0.610, MagicLP's choices on the prompts it answers beat the AI's own choices on those prompts, by about 2.2 standard errors.
- **The Java player beats the bridge pilot.** Paired game by game, 29 games were won only in j1 and 16 only in m1, a difference of +0.13 ± 0.07.
  - The bridge offers fewer and coarser choices. A spell is cast first and its targets come in later prompts, and some modes and targets can't be expressed at all.
  - After every attack or block declaration, the bridge sends a confirm prompt. The pilot passed through it about nine times before the game moved on, which happened 2.8 times per game.
  - The Java player builds its options from XMage's `getPlayableOptions`, so each mode and target set is one row the net can score.
- **The Java run was clean.** It fell back to the AI zero times and had no decision-server errors. The net made 5,827 decisions, about 57 per game:

  | decision | count |
  |---|---|
  | priority | 4,519 |
  | attack | 877 |
  | block | 321 |
  | mulligan | 110 |

  Among the priority picks there were 2,414 passes, 1,050 casts, 685 land plays and 370 activations.
- **The bridge run was clean too.** It made 97 logged games with 3 rejected actions and no decision errors. Per game: 43.9 priority, 12.5 attack and 3.7 block decisions.
- **The headless runner agrees with mage-bench.**
  - h1 plays j1's games again, with the same player type, decks and skill. It scores 0.690 against j1's 0.610.
  - Paired game by game, 28 games were won only in h1 and 20 only in j1, a difference of +0.08 ± 0.07, which is within noise.
  - Games are not seeded, so the same pairing often goes differently: the two runs agree on 52 of 100 games.
  - Taken together, j1 and h1 give MagicLP 0.65 against the skill-1 AI over 200 games.
- **A stronger AI does not change the picture.** At skill 6 the AI searches action chains 6 deep instead of 4, with 18 s per decision instead of 3. Its games took three times as long, a mean of 30 s against 9 s. MagicLP still scored 0.630 ± 0.045, 2.9 standard errors above an even match.
  - Against h1, 17 games were won only at skill 6 and 23 only at skill 1, a difference of −0.06 ± 0.07, within noise.
  - Both runs cap the search at 5,000 nodes per decision, at every skill. The mad AI that makes MagicLP's other choices also ran at skill 6.
- **Speed.** j1 took 69 minutes for 100 games at 2 games at a time on a 6-core laptop under WSL. m1 took 144 minutes, including six games replayed after a server misconfiguration. Headless, at 2 games at a time on the same laptop, h1 took 8.4 minutes and h2 36 minutes.

### What this does not show

- **The opponent is XMage's AI.** m1 and j1 play it at skill 1, the level mage-bench's puppeteer seats it at; h2 raises it to skill 6. Skill raises search depth and think time, but not the 5,000-node cap. MagicLP's own mad AI runs at the same skill as its opponent.
- **j1 is a hybrid.** The score belongs to the net plus the mad AI's choices for targets of triggers, payments and choices made during resolution.
- **The net may read XMage's cards imperfectly.** The net reads cards through FRA's 307-row vocabulary and XMage's card text. Where XMage's rules differ from DeckLogic's for a card, the net may misjudge it. One loss in the test pair came from Ajani Unrelenting's −2 used with no creatures out.
- **XMage cannot build 7 of the 64 held-out decks.** Five need Null Summoner and two Seasoned Cryomancer, so the match draws from the other 57.

## Setup

- **The XMage tree, `~/xmage-up`.** It is mage-bench cbc30e40 with XMage master b99df1f6 merged in. mage-bench's server, common, client and bridge modules are kept, and upstream supplies the rules, sets and AI, which bring in FRA. On top of the merge are the four commits in `ml/xmage_spike/xmage/` (apply with `git am`):
  1. **Build fixes:** version 1.4.63, upstream's `RateCard` and `LimitedDeckBuilder`, and the `DraftSession` API.
  2. **Pilot hooks:** board facts and stack kinds in the bridge state, and a `MAGICLP_PILOT` client switch.
  3. **The player type:** `MagicLPPlayer.java`, the `COMPUTER_MAGICLP` PlayerType, its `config.xml` line, and an `ai` field for mage-bench's cpu players.
  4. **The headless runner:** `HeadlessMatch.java` in `Mage.Server`.

  Build with `mvn install` in `Mage` and in `Mage.Server.Plugins/Mage.Player.AI.MAD`. Don't run it while a match is going: live servers load these jars from `~/.m2`.
- **Inputs.** `make_inputs.py` writes these from the FRA pack, `heldout-64.json` and XMage's set files:
  - the card vocabulary;
  - the static card facts the bridge doesn't report;
  - the decks as `.dck` files.

  `runs/xmage/pilot.json` names the weights, vocab, static facts and log directory.
- **Match.**

  ```
  python3 ml/xmage_spike/run_match.py --out runs/xmage/j1 --player java --pairs 50 --parallel 2
  python3 ml/xmage_spike/run_match.py --out runs/xmage/j1 --summary
  ```

- **Headless match.**

  ```
  python3 ml/xmage_spike/run_match.py --out runs/xmage/h2 --player headless --pairs 50 --parallel 2 --skill 6 --timeout 2400
  ```

  - `HeadlessMatch.java`, in `Mage.Server` under `mage.server.headless`, loads the card database and plays the schedule inside its JVM. It needs no server, clients or observer.
  - `run_match.py` compiles it with `javac` against Mage.Server's runtime classpath, which it caches in `target/headless.cp`. It then starts one JVM per parallel game and the decision server.
  - One JVM per game, because XMage's AI keeps its search node count in a static field, so games in one JVM would cut each other's search short.
  - A game XMage ends on a critical error, with a "technical winner", is recorded with no result.
  - MagicLP chooses who starts in the even game of each pair, the AI in the odd game.

- **No display needed.** mage-bench's observer, the client that seats the AI players and records the game log, is a Swing app. When no `DISPLAY` is set, mage-bench wraps it in `xvfb-run`, so a Linux CI runner works if it has xvfb, JDK 21, Maven and Python with numpy. The headless runner needs no xvfb.

  The java mode starts `decide_server.py` on port 17300. The pilot mode runs `pilot.py` through `MAGICLP_PILOT`. `encode.py` and `mlpnet.py` are a numpy port of MagicLP's encoder v3 and the MLPW3 forward pass.

## Next

- **A stronger opponent still.** XMage's AI gains little from skill alone. Raising its 5,000-node cap is the next lever, or Forge's AI through a similar runner.
- **More decisions for the net.** Hand it triggers and targets of triggered abilities, which the mad AI makes in j1.
