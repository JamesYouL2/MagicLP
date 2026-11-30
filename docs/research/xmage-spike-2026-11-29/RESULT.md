# XMage spike: MagicLP-5 against XMage's AI through mage-bench

The spike seats `magiclp-5.bin`, unchanged, in [XMage](https://github.com/magefree/mage). It plays against XMage's own AI (`COMPUTER_MAD`) using the match harness from [mage-bench](https://github.com/GregorStocks/mage-bench) (MIT). It tried two ways of seating the net:

1. **Bridge pilot (m1).** A Python client replaces mage-bench's sleepwalker. It reads prompts through mage-bench's MCP bridge, the route mage-bench built for LLM players.
2. **Java player (j1).** A new XMage player type, "Computer - magiclp", runs inside the server. It asks a Python decision server for the net's choice on priority, attacks, blocks and mulligans, and lets the mad AI make every other choice. This is the same split the phase spike used.

Both played the same 50 deck-swapped pairs: same decks, same order, seed 1.

## Results

| run | MagicLP plays through | games | score | median last turn |
|---|---|---|---|---|
| m1 | bridge pilot | 100 | 0.480 ± 0.049 | 9 |
| j1 | Java player | 100 | **0.610 ± 0.050** | 8 |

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
- **Speed.** j1 took 69 minutes for 100 games at 2 games at a time on a 6-core laptop under WSL. m1 took 144 minutes, including six games replayed after a server misconfiguration.

### What this does not show

- **The opponent is weak.** Puppeteer seats every AI at skill 1, the shallowest search, on both sides. That includes the mad AI that makes MagicLP's other choices in j1.
- **j1 is a hybrid.** The score belongs to the net plus the mad AI's choices for targets of triggers, payments and choices made during resolution.
- **The net may read XMage's cards imperfectly.** The net reads cards through FRA's 307-row vocabulary and XMage's card text. Where XMage's rules differ from DeckLogic's for a card, the net may misjudge it. One loss in the test pair came from Ajani Unrelenting's −2 used with no creatures out.
- **XMage cannot build 7 of the 64 held-out decks.** Five need Null Summoner and two Seasoned Cryomancer, so the match draws from the other 57.

## Setup

- **The XMage tree, `~/xmage-up`.** It is mage-bench cbc30e40 with XMage master b99df1f6 merged in. mage-bench's server, common, client and bridge modules are kept, and upstream supplies the rules, sets and AI, which bring in FRA. On top of the merge are the three commits in `ml/xmage_spike/xmage/` (apply with `git am`):
  1. **Build fixes:** version 1.4.63, upstream's `RateCard` and `LimitedDeckBuilder`, and the `DraftSession` API.
  2. **Pilot hooks:** board facts and stack kinds in the bridge state, and a `MAGICLP_PILOT` client switch.
  3. **The player type:** `MagicLPPlayer.java`, the `COMPUTER_MAGICLP` PlayerType, its `config.xml` line, and an `ai` field for mage-bench's cpu players.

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

- **No display needed.** mage-bench's observer, the client that seats the AI players and records the game log, is a Swing app. When no `DISPLAY` is set, mage-bench wraps it in `xvfb-run`, so a Linux CI runner works if it has xvfb, JDK 21, Maven and Python with numpy.

  The java mode starts `decide_server.py` on port 17300. The pilot mode runs `pilot.py` through `MAGICLP_PILOT`. `encode.py` and `mlpnet.py` are a numpy port of MagicLP's encoder v3 and the MLPW3 forward pass.

## Next

- **A stronger opponent.** Play XMage's AI at a higher skill (4–6) in a run j2. Puppeteer joins its AIs at skill 1, so this needs a change there, and games will be slower.
- **More decisions for the net.** Hand it triggers and targets of triggered abilities, which the mad AI makes in j1.
