package forge.magiclp;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import forge.LobbyPlayer;
import forge.ai.AiController;
import forge.ai.AiPlayDecision;
import forge.ai.PlayerControllerAi;
import forge.ai.simulation.GameSimulator;
import forge.ai.simulation.HiddenInfoShuffler;
import forge.ai.simulation.SpellAbilityPicker;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.card.CounterType;
import forge.game.combat.AttackingBand;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.keyword.Keyword;
import forge.game.keyword.KeywordInterface;
import forge.game.phase.PhaseHandler;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.spellability.TargetRestrictions;
import forge.game.zone.ZoneType;
import forge.util.MyRandom;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.lang.reflect.Method;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.*;

/**
 * MagicLP's network in a Forge seat: priority plays (with single targets), attacks, blocks and mulligans come
 * from a MagicLP decision server; everything else (payment, modes, X, multi-target choices, triggers, cards to
 * bottom) is Forge's AI. The protocol is MagicLP's XMage one (ml/xmage_spike/decide_server.py): one JSON line per
 * question, {"game", "me", "question", "rows", "state", ...} -> {"pick": k}. If the server can't be reached, or the
 * net's choice can't be carried out, the decision falls back to the AI.
 * <p>
 * The state has the shape MagicLPPlayer (the XMage seat) sends: XMage step names, card and player names, permanents
 * with keyword lines in "rules". Card ids are Forge's numbers as strings, stack items "sa" plus the spell's id.
 */
public class PlayerControllerMagicLP extends PlayerControllerAi {

    private static final Gson GSON = new Gson();
    private static final int Q_MULLIGAN = 2, Q_PRIORITY = 4, Q_ATTACK = 5, Q_BLOCK = 7;
    private static final int CAST_CAP = 2, ACT_CAP = 3, STEP_ACT_CAP = 20, OPTIONS_CAP = 32;

    private static final ThreadLocal<Conn> CONN = new ThreadLocal<>();

    /**
     * Search at the net's own main-phase plays, as msearch does in MagicLP's simulator: -Dmagiclp.search=K:W:Z:G[:oracle].
     * When the net's top play has probability below G, its top K plays are each tried in the same W worlds (copies of
     * the game with the hidden cards re-dealt by Forge's HiddenInfoShuffler, or left as they are with "oracle"): the
     * play is made, Forge's heuristics play on for both players through the opponent's next turn to its second main
     * phase, and the net's value head scores the result. The best play replaces the net's only if its paired lead is
     * positive and at least Z standard errors.
     * <p>
     * Flags after the numbers: "oracle"; "combat" searches the net's attack and block declarations too, and
     * "combat-only" only those. There a candidate is a whole declaration: the net's, and, at the step of it where the
     * net was least sure (if below G), each other choice there with the rest declared by the net. Attacks are played on
     * like a main-phase play; a block plays on through the next turn (the net's own) to its second main phase.
     */
    private static final int[] SEARCH = parseSearch(System.getProperty("magiclp.search"));
    private static final List<String> SEARCH_FLAGS = SEARCH == null ? List.of()
            : Arrays.asList(System.getProperty("magiclp.search").split(":")).subList(4, System.getProperty("magiclp.search").split(":").length);
    private static final boolean SEARCH_ORACLE = SEARCH_FLAGS.contains("oracle");
    private static final boolean SEARCH_MAIN = SEARCH != null && !SEARCH_FLAGS.contains("combat-only");
    private static final boolean SEARCH_COMBAT = SEARCH_FLAGS.contains("combat") || SEARCH_FLAGS.contains("combat-only");
    private static final double SEARCH_GATE = SEARCH == null ? 0 : SEARCH[3] / 100.0;
    private static final int PLAYOUT_PLAYS = 6;

    private static int[] parseSearch(String spec) {
        if (spec == null || spec.isEmpty() || spec.equals("off")) {
            return null;
        }
        String[] f = spec.split(":");
        return new int[]{Integer.parseInt(f[0]), Integer.parseInt(f[1]), (int) Math.round(Double.parseDouble(f[2]) * 100),
                (int) Math.round(Double.parseDouble(f[3]) * 100)};
    }
    private static final Method CAN_PLAY_AND_PAY_FOR;

    static {
        Method m = null;
        try {
            m = AiController.class.getDeclaredMethod("canPlayAndPayFor", SpellAbility.class);
            m.setAccessible(true);
        } catch (ReflectiveOperationException e) {
            System.err.println("MagicLP: no AiController.canPlayAndPayFor: " + e);
        }
        CAN_PLAY_AND_PAY_FOR = m;
        Method b = null;
        try {
            b = PhaseHandler.class.getDeclaredMethod("declareBlockersTurnBasedAction");
            b.setAccessible(true);
        } catch (ReflectiveOperationException e) {
            System.err.println("MagicLP: no PhaseHandler.declareBlockersTurnBasedAction: " + e);
        }
        DECLARE_BLOCKERS = b;
    }

    /** The declare blockers step's turn-based action, run again in a rollout's copy (Forge has no block override). */
    private static final Method DECLARE_BLOCKERS;

    /** Counts per game, read by the runner. */
    public final Map<String, Integer> stats = new TreeMap<>();

    private final String gameKey;
    private int capTurn = -1;
    private final Map<String, Integer> actCount = new HashMap<>();
    private String stepKey = "";
    private int stepActs = 0;

    public PlayerControllerMagicLP(Game game, Player p, LobbyPlayer lp, String gameKey) {
        super(game, p, lp);
        this.gameKey = gameKey;
    }

    private boolean real() {
        return !getGame().isSimulationCopy() && !"off".equals(System.getProperty("magiclp.net"));
    }

    private void count(String k) {
        stats.merge(k, 1, Integer::sum);
    }

    // --- priority ---------------------------------------------------------------------

    private static final class Option {
        final SpellAbility sa;
        final SpellAbility targeting; // the ability in the chain that gets the explicit target, or null
        final GameEntity target;
        final String key;

        Option(SpellAbility sa, SpellAbility targeting, GameEntity target, String key) {
            this.sa = sa;
            this.targeting = targeting;
            this.target = target;
            this.key = key;
        }
    }

    /** Equip (or any attach ability) onto the permanent its host is already attached to does nothing. */
    private static boolean noopAttach(final SpellAbility sa, final Card host, final GameEntity t) {
        return (sa.isEquip() || sa.getApi() == forge.game.ability.ApiType.Attach) && host.isAttachedToEntity(t);
    }

    @Override
    public List<SpellAbility> chooseSpellAbilityToPlay() {
        if (!real()) {
            return super.chooseSpellAbilityToPlay();
        }
        final Game game = getGame();
        final PhaseHandler ph = game.getPhaseHandler();
        final int turn = ph.getTurn();
        if (turn != capTurn) {
            capTurn = turn;
            actCount.clear();
        }
        final String sk = turn + "|" + ph.getPhase();
        if (!sk.equals(stepKey)) {
            stepKey = sk;
            stepActs = 0;
        }
        if (stepActs >= STEP_ACT_CAP) {
            return null;
        }

        List<SpellAbility> candidates;
        try {
            candidates = new SpellAbilityPicker(player).getCandidateSpellsAndAbilities();
        } catch (RuntimeException e) {
            count("candidates_error");
            return super.chooseSpellAbilityToPlay();
        }
        final List<Object> rows = new ArrayList<>();
        final List<Option> back = new ArrayList<>();
        rows.add(Collections.singletonList("pass"));
        back.add(null);
        final Map<Integer, Integer> perSource = new HashMap<>();
        for (SpellAbility sa : candidates) {
            final Card host = sa.getHostCard();
            if (host == null || sa.isManaAbility()) {
                continue;
            }
            final String kind = sa.isLandAbility() ? "land" : sa.isSpell() ? "cast" : "activate";
            int k = 0;
            if (kind.equals("activate")) {
                k = perSource.merge(host.getId(), 1, Integer::sum) - 1;
            }
            final String key = host.getId() + "|" + kind + "|" + k;
            if (actCount.getOrDefault(key, 0) >= (kind.equals("activate") ? ACT_CAP : CAST_CAP)) {
                continue;
            }
            final String src = String.valueOf(host.getId());
            if (kind.equals("land")) {
                rows.add(Arrays.asList("land", src));
                back.add(new Option(sa, null, null, key));
                continue;
            }
            final SpellAbility targeting = singleTargeting(sa);
            List<GameEntity> targets = Collections.emptyList();
            if (targeting != null) {
                try {
                    targeting.resetTargets();
                    targets = targeting.getTargetRestrictions().getAllCandidates(targeting);
                } catch (RuntimeException e) {
                    targets = Collections.emptyList();
                }
            }
            if (targets.isEmpty()) {
                rows.add(row(kind, src, k, Collections.emptyList()));
                back.add(new Option(sa, null, null, key));
                continue;
            }
            if (targets.size() > OPTIONS_CAP) {
                targets = targets.subList(0, OPTIONS_CAP);
            }
            for (GameEntity t : targets) {
                if (noopAttach(sa, host, t)) {
                    count("noop_attach");
                    continue;
                }
                rows.add(row(kind, src, k, Collections.singletonList(targetRow(t))));
                back.add(new Option(sa, targeting, t, key));
            }
        }
        if (rows.size() == 1) {
            return null;
        }
        int pick = ask(Q_PRIORITY, rows, null, null);
        if (pick < 0) {
            count("fallback_priority");
            return super.chooseSpellAbilityToPlay();
        }
        if (SEARCH_MAIN && lastReply != null && lastReply.has("logits") && ph.isPlayerTurn(player)
                && ph.getPhase().isMain() && game.getStack().isEmpty()) {
            pick = search(pick, back, lastReply.getAsJsonArray("logits"), Objects.hash(turn, ph.getPhase(), stepActs, player.getId(), rows.size()));
        }
        final Option o = back.get(pick);
        if (o == null) {
            count("pass");
            return null;
        }
        final SpellAbility sa = o.sa;
        if (!sa.isLandAbility()) {
            if (o.targeting != null) {
                o.targeting.resetTargets();
                o.targeting.getTargets().add(o.target);
                count("explicit_target");
            } else if (needsAiSetup(sa)) {
                // modes, X, several targets: set up the way the AI does before it plays something
                AiPlayDecision d = aiSetup(sa);
                count(d == AiPlayDecision.WillPlay ? "ai_setup" : "ai_setup_" + d);
                if (!targetsValid(sa)) {
                    count("fallback_setup");
                    for (SpellAbility a = sa; a != null; a = a.getSubAbility()) {
                        a.resetTargets();
                    }
                    return super.chooseSpellAbilityToPlay();
                }
            }
        }
        actCount.merge(o.key, 1, Integer::sum);
        stepActs++;
        count(sa.isLandAbility() ? "land" : sa.isSpell() ? "cast" : "activate");
        return Collections.singletonList(sa);
    }

    private static List<Object> row(String kind, String src, int k, List<Object> targets) {
        List<Object> r = new ArrayList<>();
        r.add(kind);
        r.add(src);
        if (kind.equals("activate")) {
            r.add(k);
        }
        r.add(targets);
        return r;
    }

    private Object targetRow(GameObject t) {
        if (t instanceof Player) {
            return Collections.singletonList(t.equals(player) ? "me" : "opp");
        }
        if (t instanceof Card) {
            return Arrays.asList("obj", String.valueOf(((Card) t).getId()));
        }
        if (t instanceof SpellAbility) {
            return Arrays.asList("obj", "sa" + ((SpellAbility) t).getRootAbility().getId());
        }
        return Arrays.asList("obj", String.valueOf(t));
    }

    /**
     * The one ability in the chain that targets, if the net can choose its target: exactly one target, from players or
     * cards (not spells), and no X or modes to settle first. Otherwise null.
     */
    private static SpellAbility singleTargeting(SpellAbility sa) {
        if (sa.getApi() == forge.game.ability.ApiType.Charm || sa.getRootAbility().costHasManaX()) {
            return null;
        }
        SpellAbility found = null;
        for (SpellAbility a = sa; a != null; a = a.getSubAbility()) {
            if (!a.usesTargeting()) {
                continue;
            }
            if (found != null) {
                return null;
            }
            found = a;
        }
        if (found == null) {
            return null;
        }
        TargetRestrictions tgt = found.getTargetRestrictions();
        if (tgt == null || tgt.getZone().contains(ZoneType.Stack) || found.isDividedAsYouChoose()) {
            return null;
        }
        try {
            if (tgt.getMaxTargets(found.getHostCard(), found) != 1) {
                return null;
            }
        } catch (RuntimeException e) {
            return null;
        }
        return found;
    }

    private static boolean needsAiSetup(SpellAbility sa) {
        if (sa.getApi() == forge.game.ability.ApiType.Charm || sa.getRootAbility().costHasManaX()) {
            return true;
        }
        for (SpellAbility a = sa; a != null; a = a.getSubAbility()) {
            if (a.usesTargeting()) {
                return true;
            }
        }
        return false;
    }

    private AiPlayDecision aiSetup(SpellAbility sa) {
        if (CAN_PLAY_AND_PAY_FOR == null) {
            return getAi().canPlaySa(sa);
        }
        try {
            return (AiPlayDecision) CAN_PLAY_AND_PAY_FOR.invoke(getAi(), sa);
        } catch (ReflectiveOperationException e) {
            return getAi().canPlaySa(sa);
        }
    }

    private static boolean targetsValid(SpellAbility sa) {
        if (sa.getApi() == forge.game.ability.ApiType.Charm) {
            return true; // the modes and their targets are chosen when it is cast
        }
        for (SpellAbility a = sa; a != null; a = a.getSubAbility()) {
            if (a.usesTargeting() && !a.isTargetNumberValid()) {
                return false;
            }
        }
        return true;
    }

    // --- combat -----------------------------------------------------------------------

    @Override
    public void declareAttackers(Player attacker, Combat combat) {
        if (!real()) {
            super.declareAttackers(attacker, combat);
            return;
        }
        GameEntity defender = null;
        for (GameEntity d : combat.getDefenders()) {
            if (d instanceof Player && ((Player) d).isOpponentOf(player)) {
                defender = d;
                break;
            }
        }
        if (defender == null) {
            super.declareAttackers(attacker, combat);
            return;
        }
        final Map<String, Card> cands = new LinkedHashMap<>();
        for (Card c : attacker.getCreaturesInPlay()) {
            if (CombatUtil.canAttack(c, defender)) {
                cands.put(String.valueOf(c.getId()), c);
            }
        }
        if (cands.isEmpty()) {
            return;
        }
        final List<Step> steps = new ArrayList<>();
        List<String> chosen = netAttack(cands, Collections.emptyList(), steps);
        if (chosen == null) {
            count("fallback_attack");
            super.declareAttackers(attacker, combat);
            return;
        }
        if (SEARCH_COMBAT && attacker == player) {
            chosen = searchAttack(cands, defender, chosen, steps);
        }
        for (String id : chosen) {
            combat.addAttacker(cands.get(id), defender);
        }
        if (!chosen.isEmpty() && !CombatUtil.validateAttackers(combat)) {
            count("illegal_attack");
            for (String id : chosen) {
                combat.removeFromCombat(cands.get(id));
            }
            super.declareAttackers(attacker, combat);
            return;
        }
        count("attack_decl");
        stats.merge("attackers", chosen.size(), Integer::sum);
    }

    @Override
    public void declareBlockers(Player defender, Combat combat) {
        if (!real()) {
            super.declareBlockers(defender, combat);
            return;
        }
        final List<Card> attackers = new ArrayList<>();
        for (Card a : combat.getAttackers()) {
            GameEntity d = combat.getDefenderByAttacker(a);
            if (d == defender || (d instanceof Card && ((Card) d).getController() == defender)) {
                attackers.add(a);
            }
        }
        final List<Card> blockers = new ArrayList<>();
        for (Card b : defender.getCreaturesInPlay()) {
            if (CombatUtil.canBlock(b, combat)) {
                blockers.add(b);
            }
        }
        if (attackers.isEmpty() || blockers.isEmpty()) {
            return;
        }
        final List<Step> steps = new ArrayList<>();
        List<Card[]> pairs = netBlocks(combat, attackers, blockers, Collections.emptyList(), steps);
        if (pairs == null) {
            count("fallback_block");
            super.declareBlockers(defender, combat);
            return;
        }
        if (SEARCH_COMBAT && defender == player) {
            pairs = searchBlocks(combat, attackers, blockers, pairs, steps);
        }
        final String blockError = pairs.isEmpty() ? null : CombatUtil.validateBlocks(combat, defender);
        if (blockError != null) {
            count("illegal_block");
            System.err.println("MagicLP: illegal block (" + blockError + "), the AI blocks instead");
            for (Card[] p : pairs) {
                combat.undoBlockingAssignment(p[0]);
            }
            super.declareBlockers(defender, combat);
            return;
        }
        count("block_decl");
        stats.merge("blocks", pairs.size(), Integer::sum);
    }

    /** One step of a declaration the net makes a choice at a time: each row's meaning (null: done), the net's probabilities (null if not sent), its pick. */
    private static final class Step {
        final List<Object> back;
        final double[] p;
        final int pick;

        Step(List<Object> back, double[] p, int pick) {
            this.back = back;
            this.p = p;
            this.pick = pick;
        }
    }

    /** The softmax of the last reply's logits over n rows, or null. */
    private double[] lastProbs(final int n) {
        if (lastReply == null || !lastReply.has("logits") || lastReply.getAsJsonArray("logits").size() != n) {
            return null;
        }
        final com.google.gson.JsonArray lg = lastReply.getAsJsonArray("logits");
        final double[] p = new double[n];
        double mx = Double.NEGATIVE_INFINITY, z = 0;
        for (int i = 0; i < n; i++) {
            p[i] = lg.get(i).getAsDouble();
            mx = Math.max(mx, p[i]);
        }
        for (int i = 0; i < n; i++) {
            p[i] = Math.exp(p[i] - mx);
            z += p[i];
        }
        for (int i = 0; i < n; i++) {
            p[i] /= z;
        }
        return p;
    }

    /** The step of a declaration where the net was least sure, if below the gate; else -1. */
    private static int leastSure(final List<Step> steps) {
        int at = -1;
        double low = SEARCH_GATE;
        for (int i = 0; i < steps.size(); i++) {
            final Step s = steps.get(i);
            if (s.p != null && s.p[s.pick] < low) {
                low = s.p[s.pick];
                at = i;
            }
        }
        return at;
    }

    /** The other choices at a step, most likely first. */
    private static List<Object> alternatives(final Step s) {
        final Integer[] order = new Integer[s.p.length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Double.compare(s.p[b], s.p[a]));
        final List<Object> out = new ArrayList<>();
        for (int i : order) {
            if (i != s.pick) {
                out.add(s.back.get(i));
            }
        }
        return out;
    }

    /** The net's attack, a creature at a time, after the ones in start; null if the server fails before any is chosen. */
    private List<String> netAttack(final Map<String, Card> cands, final List<String> start, final List<Step> steps) {
        final List<String> chosen = new ArrayList<>(start);
        while (true) {
            final List<Object> rows = new ArrayList<>();
            final List<Object> back = new ArrayList<>();
            for (String id : cands.keySet()) {
                if (!chosen.contains(id)) {
                    rows.add(Arrays.asList("attack", id));
                    back.add(id);
                }
            }
            if (rows.isEmpty()) {
                break;
            }
            rows.add(Collections.singletonList("done_attack"));
            back.add(null);
            final int pick = ask(Q_ATTACK, rows, chosen, null);
            if (pick < 0) {
                return chosen.isEmpty() ? null : chosen;
            }
            if (steps != null) {
                steps.add(new Step(back, lastProbs(rows.size()), pick));
            }
            if (back.get(pick) == null) {
                break;
            }
            chosen.add((String) back.get(pick));
        }
        return chosen;
    }

    /**
     * The net's blocks, a pair {blocker, attacker} at a time, after the ones in start; null if the server fails before
     * any is chosen (combat then holds none of them). The blocks returned are left assigned in combat.
     */
    private List<Card[]> netBlocks(final Combat combat, final List<Card> attackers, final List<Card> blockers,
                                   final List<Card[]> start, final List<Step> steps) {
        final List<Card[]> pairs = new ArrayList<>();
        for (Card[] p : start) {
            combat.addBlocker(p[1], p[0]);
            pairs.add(p);
        }
        while (true) {
            final Set<Card> used = new HashSet<>();
            for (Card[] p : pairs) {
                used.add(p[0]);
            }
            final List<Object> rows = new ArrayList<>();
            final List<Object> back = new ArrayList<>();
            for (Card b : blockers) {
                if (used.contains(b)) {
                    continue;
                }
                for (Card a : attackers) {
                    if (CombatUtil.canBlock(a, b, combat)) {
                        rows.add(Arrays.asList("block", String.valueOf(b.getId()), String.valueOf(a.getId())));
                        back.add(new Card[]{b, a});
                    }
                }
            }
            if (rows.isEmpty()) {
                break;
            }
            rows.add(Collections.singletonList("done_block"));
            back.add(null);
            final List<String[]> pending = new ArrayList<>();
            for (Card[] p : pairs) {
                pending.add(new String[]{String.valueOf(p[0].getId()), String.valueOf(p[1].getId())});
            }
            final int pick = ask(Q_BLOCK, rows, null, pending);
            if (pick < 0) {
                if (pairs.isEmpty()) {
                    return null;
                }
                break;
            }
            if (steps != null) {
                steps.add(new Step(back, lastProbs(rows.size()), pick));
            }
            final Card[] p = (Card[]) back.get(pick);
            if (p == null) {
                break;
            }
            combat.addBlocker(p[1], p[0]);
            pairs.add(p);
        }
        return pairs;
    }

    private static void undoBlocks(final Combat combat, final List<Card[]> pairs) {
        for (Card[] p : pairs) {
            combat.undoBlockingAssignment(p[0]);
        }
    }

    private static String blockKey(final List<Card[]> pairs) {
        final List<String> ids = new ArrayList<>();
        for (Card[] p : pairs) {
            ids.add(p[0].getId() + ">" + p[1].getId());
        }
        Collections.sort(ids);
        return String.join(",", ids);
    }

    /** The attack to declare: the net's, or another declaration the rollouts clearly prefer (see SEARCH). */
    private List<String> searchAttack(final Map<String, Card> cands, final GameEntity defender, final List<String> chosen,
                                      final List<Step> steps) {
        final int at = leastSure(steps);
        if (at < 0) {
            return chosen;
        }
        final List<String> prefix = chosen.subList(0, at); // the steps before it each added an attacker
        final List<List<String>> decl = new ArrayList<>();
        final Set<Set<String>> seen = new HashSet<>();
        decl.add(chosen);
        seen.add(new HashSet<>(chosen));
        for (Object alt : alternatives(steps.get(at))) {
            if (decl.size() >= SEARCH[0]) {
                break;
            }
            final List<String> start = new ArrayList<>(prefix);
            List<String> d = start;
            if (alt != null) {
                start.add((String) alt);
                d = netAttack(cands, start, null);
            }
            if (d != null && seen.add(new HashSet<>(d))) {
                decl.add(d);
            }
        }
        if (decl.size() < 2) {
            return chosen;
        }
        count("search_attack");
        final PhaseHandler ph = getGame().getPhaseHandler();
        final int best = combatSearch(decl.size(), Objects.hash(ph.getTurn(), player.getId(), "attack", chosen.size(), at), c -> (sim, me) -> {
            final Game g = sim.getSimulatedGameState();
            final PhaseHandler sph = g.getPhaseHandler();
            final Combat sc = sph.getCombat();
            if (sc == null || !sph.is(PhaseType.COMBAT_DECLARE_ATTACKERS) || !(me.getController() instanceof PlayerControllerAi pc)) {
                return false;
            }
            final Map<Card, GameEntity> mapped = new LinkedHashMap<>();
            final GameEntity d = sim.getGameCopier().find(defender);
            for (String id : decl.get(c)) {
                final Card m = sim.getGameCopier().find(cands.get(id));
                if (m == null || d == null) {
                    return false;
                }
                mapped.put(m, d);
            }
            sc.clearAttackers();
            pc.getAi().setAttackOverride(mapped);
            sph.devDeclareAttackers();
            return true;
        });
        if (best == 0) {
            return chosen;
        }
        count("search_attack_switched");
        return decl.get(best);
    }

    /** The blocks to declare (left assigned in combat): the net's, or others the rollouts clearly prefer. */
    private List<Card[]> searchBlocks(final Combat combat, final List<Card> attackers, final List<Card> blockers,
                                      final List<Card[]> pairs, final List<Step> steps) {
        final int at = leastSure(steps);
        if (at < 0 || DECLARE_BLOCKERS == null) {
            return pairs;
        }
        undoBlocks(combat, pairs);
        final List<Card[]> prefix = pairs.subList(0, at);
        final List<List<Card[]>> decl = new ArrayList<>();
        final Set<String> seen = new HashSet<>();
        decl.add(pairs);
        seen.add(blockKey(pairs));
        for (Object alt : alternatives(steps.get(at))) {
            if (decl.size() >= SEARCH[0]) {
                break;
            }
            final List<Card[]> start = new ArrayList<>(prefix);
            List<Card[]> d = start;
            if (alt != null) {
                start.add((Card[]) alt);
                d = netBlocks(combat, attackers, blockers, start, null);
                if (d != null) {
                    undoBlocks(combat, d);
                }
            }
            if (d != null && seen.add(blockKey(d))) {
                decl.add(d);
            }
        }
        int best = 0;
        if (decl.size() >= 2) {
            count("search_block");
            final PhaseHandler ph = getGame().getPhaseHandler();
            best = combatSearch(decl.size(), Objects.hash(ph.getTurn(), player.getId(), "block", pairs.size(), at), c -> (sim, me) -> {
                final Game g = sim.getSimulatedGameState();
                final PhaseHandler sph = g.getPhaseHandler();
                if (sph.getCombat() == null || !sph.is(PhaseType.COMBAT_DECLARE_BLOCKERS)) {
                    return false;
                }
                final List<Card[]> mapped = new ArrayList<>();
                for (Card[] p : decl.get(c)) {
                    final Card b = sim.getGameCopier().find(p[0]), a = sim.getGameCopier().find(p[1]);
                    if (a == null || b == null) {
                        return false;
                    }
                    mapped.add(new Card[]{b, a});
                }
                final RuntimeException[] thrown = new RuntimeException[1];
                me.runWithController(() -> {
                    try {
                        DECLARE_BLOCKERS.invoke(sph);
                    } catch (ReflectiveOperationException e) {
                        thrown[0] = new IllegalStateException(e.getCause() != null ? e.getCause() : e);
                    }
                }, new PlayerControllerAi(g, me, me.getLobbyPlayer()) {
                    @Override
                    public void declareBlockers(Player def, Combat sc) {
                        for (Card[] p : mapped) {
                            if (CombatUtil.canBlock(p[1], p[0], sc)) {
                                sc.addBlocker(p[1], p[0]);
                            }
                        }
                    }
                });
                if (thrown[0] != null) {
                    throw thrown[0];
                }
                return true;
            });
            if (best != 0) {
                count("search_block_switched");
            }
        }
        final List<Card[]> out = decl.get(best);
        for (Card[] p : out) {
            combat.addBlocker(p[1], p[0]);
        }
        return out;
    }

    /** How a rollout declares candidate c in the copy: false if it cannot. */
    private interface Declare {
        boolean apply(GameSimulator sim, Player simMe);
    }

    /** n whole declarations, each declared in the same W worlds and played on: the index the rollouts pick (0 = the net's). */
    private int combatSearch(final int n, final int salt, final java.util.function.IntFunction<Declare> declare) {
        final long t0 = System.nanoTime();
        final int worlds = SEARCH[1];
        final double[][] v = new double[n][worlds];
        for (int w = 0; w < worlds; w++) {
            final long seed = (salt * 0x9E3779B97F4A7C15L) ^ (w * 0xBF58476D1CE4E5B9L) ^ 0x4D41474943L;
            for (int c = 0; c < n; c++) {
                final Double r = rolloutWith(seed, declare.apply(c));
                count("search_rollouts");
                if (r == null) {
                    count("search_failed");
                    count("search_failed_" + failWhy);
                    v[c][w] = Double.NaN;
                } else {
                    v[c][w] = r;
                }
            }
        }
        stats.merge("search_ms", (int) ((System.nanoTime() - t0) / 1_000_000), Integer::sum);
        return bestLead(v, worlds);
    }

    /** The candidate whose paired lead over candidate 0 is positive, at least Z standard errors and the largest; else 0. */
    private static int bestLead(final double[][] v, final int worlds) {
        int best = 0;
        double bestLead = 0;
        for (int c = 1; c < v.length; c++) {
            int m = 0;
            double sum = 0, sq = 0;
            for (int w = 0; w < worlds; w++) {
                if (Double.isNaN(v[0][w]) || Double.isNaN(v[c][w])) {
                    continue;
                }
                final double d = v[c][w] - v[0][w];
                m++;
                sum += d;
                sq += d * d;
            }
            if (m < Math.max(2, worlds / 2)) {
                continue;
            }
            final double mean = sum / m;
            final double se = m > 1 ? Math.sqrt(Math.max(0, (sq - m * mean * mean) / (m - 1)) / m) : 0;
            if (mean > 0 && mean >= SEARCH[2] / 100.0 * se && mean > bestLead) {
                best = c;
                bestLead = mean;
            }
        }
        return best;
    }

    // --- mulligan ---------------------------------------------------------------------

    @Override
    public boolean mulliganKeepHand(Player firstPlayer, int cardsToReturn) {
        if (!real()) {
            return super.mulliganKeepHand(firstPlayer, cardsToReturn);
        }
        List<Object> rows = Arrays.asList(Collections.singletonList("keep"), Collections.singletonList("mulligan"));
        int pick = ask(Q_MULLIGAN, rows, null, null);
        if (pick < 0) {
            count("fallback_mulligan");
            return super.mulliganKeepHand(firstPlayer, cardsToReturn);
        }
        count(pick == 0 ? "keep" : "mulligan");
        return pick == 0;
    }

    // --- the decision server ----------------------------------------------------------

    private JsonObject lastReply;

    private int search(final int pick, final List<Option> back, final com.google.gson.JsonArray logitsJson, final int salt) {
        final int n = logitsJson.size();
        if (n != back.size() || n < 2) {
            return pick;
        }
        final double[] lg = new double[n];
        double mx = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            lg[i] = logitsJson.get(i).getAsDouble();
            mx = Math.max(mx, lg[i]);
        }
        double z = 0;
        for (double v : lg) {
            z += Math.exp(v - mx);
        }
        if (Math.exp(lg[pick] - mx) / z >= SEARCH_GATE) {
            return pick;
        }
        final Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Double.compare(lg[b], lg[a]));
        final int k = Math.min(SEARCH[0], n), worlds = SEARCH[1];
        final List<Integer> cands = new ArrayList<>();
        cands.add(pick);
        for (int i = 0; i < n && cands.size() < k; i++) {
            if (order[i] != pick) {
                cands.add(order[i]);
            }
        }
        final long t0 = System.nanoTime();
        count("search");
        final double[][] v = new double[cands.size()][worlds];
        for (int w = 0; w < worlds; w++) {
            final long seed = (salt * 0x9E3779B97F4A7C15L) ^ (w * 0xBF58476D1CE4E5B9L) ^ 0x4D41474943L;
            for (int c = 0; c < cands.size(); c++) {
                final Double r = rollout(back.get(cands.get(c)), seed);
                count("search_rollouts");
                if (r == null) {
                    count("search_failed");
                    count("search_failed_" + failWhy);
                    v[c][w] = Double.NaN;
                } else {
                    v[c][w] = r;
                }
            }
        }
        final int best = bestLead(v, worlds);
        stats.merge("search_ms", (int) ((System.nanoTime() - t0) / 1_000_000), Integer::sum);
        for (int c : cands) {
            final Option o = back.get(c);
            if (o != null && !o.sa.isLandAbility()) {
                for (SpellAbility a = o.sa; a != null; a = a.getSubAbility()) {
                    a.resetTargets();
                }
            }
        }
        if (best == 0) {
            return pick;
        }
        count("search_switched");
        return cands.get(best);
    }

    /** Why the last rollout returned null: apply, value, or the exception's class and top frame. */
    private String failWhy = "";
    private static final java.util.concurrent.atomic.AtomicInteger TRACES = new java.util.concurrent.atomic.AtomicInteger();

    /** One rollout of option o (null: pass) in the world of this seed; the net's value for this seat, or null. */
    private Double rollout(final Option o, final long seed) {
        return rolloutWith(seed, (sim, me) -> {
            if (o == null) {
                return true;
            }
            if (o.targeting != null) {
                o.targeting.resetTargets();
                o.targeting.getTargets().add(o.target);
            } else if (!o.sa.isLandAbility() && needsAiSetup(o.sa)) {
                // as the real play does after the pick: modes, X, several targets the AI's way
                aiSetup(o.sa);
                if (!targetsValid(o.sa)) {
                    failWhy = "setup";
                    return false;
                }
            }
            if (!sim.applySpellAbility(simAbility(sim, o.sa, me), true)) {
                failWhy = "apply";
                return false;
            }
            playOut(sim.getSimulatedGameState(), me);
            return true;
        });
    }

    /**
     * One rollout in the world of this seed: a copy of the game (hidden cards re-dealt unless oracle), the decision made
     * in it by declare, then Forge's heuristics play on for both players: the turn player to its second main phase, and
     * the next turn to its second main phase too. The net's value for this seat at the end, or null.
     */
    private Double rolloutWith(final long seed, final Declare declare) {
        final Random saved = MyRandom.getRandom();
        try {
            MyRandom.setRandom(new Random(seed));
            final Game game = getGame();
            final GameSimulator sim = GameSimulator.forRollout(game, player, false);
            final Game g = sim.getSimulatedGameState();
            final Player me = sim.getSimulatedAiPlayer();
            g.AI_TIMEOUT = Math.min(g.AI_TIMEOUT, 2);
            if (!SEARCH_ORACLE) {
                HiddenInfoShuffler.shuffle(g, sim.getGameCopier(), player, new Random(seed ^ 0x5DEECE66DL));
            }
            final Player opp = me.getWeakestOpponent();
            final PhaseHandler ph = g.getPhaseHandler();
            failWhy = "declare";
            if (!declare.apply(sim, me)) {
                return null;
            }
            final Player turn = ph.isPlayerTurn(me) || opp == null ? me : opp, other = turn == me ? opp : me;
            if (!g.isGameOver() && ph.getPhase().isBefore(PhaseType.MAIN2)) {
                ph.devAdvanceToPhase(PhaseType.MAIN2, () -> GameSimulator.resolveStack(g, other));
                playOut(g, turn);
            }
            if (!g.isGameOver() && other != null
                    && ph.devAdvanceThroughTurnEnd(PhaseType.MAIN1, () -> GameSimulator.resolveStack(g, other))
                    && !g.isGameOver() && ph.isPlayerTurn(other)) {
                playOut(g, other);
                if (!g.isGameOver() && ph.getPhase().isBefore(PhaseType.MAIN2)) {
                    ph.devAdvanceToPhase(PhaseType.MAIN2, () -> GameSimulator.resolveStack(g, turn));
                    playOut(g, other);
                }
            }
            if (g.isGameOver() || !me.isInGame()) {
                return me.hasWon() ? 1.0 : 0.0;
            }
            final Double val = value(g, me);
            if (val == null) {
                failWhy = "value";
            }
            return val;
        } catch (RuntimeException | StackOverflowError e) {
            final StackTraceElement[] st = e.getStackTrace();
            failWhy = e.getClass().getSimpleName() + (st.length > 0 ? "@" + st[0].getClassName().replaceAll(".*\\.", "") + "." + st[0].getMethodName() : "");
            if (TRACES.incrementAndGet() <= 8) {
                System.err.println("MagicLP: rollout failed (" + failWhy + ")");
                e.printStackTrace();
            }
            return null;
        } finally {
            MyRandom.setRandom(saved);
        }
    }

    /**
     * The ability to hand GameSimulator.applySpellAbility for sa. Usually sa itself: the simulator finds its twin in
     * the copy by description (equal, or the copy's a prefix of sa's). A Prepare copy's twin carries a longer
     * description (" by Heartwood Crafter (14)"), which that misses; then the twin, with sa's targets moved over, is
     * passed instead (the simulator takes an ability of the copy as it is).
     */
    private SpellAbility simAbility(final GameSimulator sim, final SpellAbility sa, final Player simMe) {
        if (sa.isLandAbility()) {
            return sa;
        }
        final Card host = sim.getGameCopier().find(sa.getHostCard());
        if (host == null) {
            return sa;
        }
        final String desc = sa.getDescription();
        final List<SpellAbility> cands = host.getAllPossibleAbilities(simMe, true);
        for (SpellAbility c : cands) {
            if (desc.startsWith(c.getDescription())) {
                return sa;
            }
        }
        for (SpellAbility c : cands) {
            if (!desc.isEmpty() && c.getDescription().startsWith(desc)) {
                for (SpellAbility a = sa, b = c; a != null && b != null; a = a.getSubAbility(), b = b.getSubAbility()) {
                    if (!a.usesTargeting()) {
                        continue;
                    }
                    b.resetTargets();
                    for (GameObject t : a.getTargets()) {
                        final GameObject m = sim.getGameCopier().find(t);
                        if (m != null) {
                            b.getTargets().add(m);
                        }
                    }
                }
                count("search_remap");
                return c;
            }
        }
        return sa;
    }

    /** Forge's heuristics play on for p in the copy, as FlatMonteCarloPicker's playOut does. */
    private static void playOut(final Game g, final Player p) {
        if (!(p.getController() instanceof PlayerControllerAi pc)) {
            return;
        }
        for (int i = 0; i < PLAYOUT_PLAYS && !g.isGameOver(); i++) {
            final List<SpellAbility> next = pc.chooseSpellAbilityToPlay();
            if (next == null || next.isEmpty()) {
                return;
            }
            pc.playChosenSpellAbility(next.get(0));
            GameSimulator.resolveStack(g, p.getWeakestOpponent());
        }
    }

    /** The net's value for seat me in game g (a copy), from the decision server; null if it can't be had. */
    private Double value(final Game g, final Player me) {
        Map<String, Object> req = new LinkedHashMap<>();
        req.put("value_only", true);
        req.put("game", gameKey);
        req.put("me", me.getName());
        req.put("question", Q_PRIORITY);
        req.put("land_drops", me.getLandsPlayedThisTurn());
        req.put("state", buildState(g, me));
        try {
            Conn c = CONN.get();
            if (c == null) {
                c = new Conn();
                CONN.set(c);
            }
            JsonObject obj = GSON.fromJson(c.call(GSON.toJson(req)), JsonObject.class);
            return obj.has("value") ? obj.get("value").getAsDouble() : null;
        } catch (Exception e) {
            Conn c = CONN.get();
            if (c != null) {
                c.close();
            }
            CONN.remove();
            return null;
        }
    }

    private int ask(int question, List<Object> rows, List<String> pendingAttacks, List<String[]> pendingBlocks) {
        lastReply = null;
        Map<String, Object> req = new LinkedHashMap<>();
        req.put("game", gameKey);
        req.put("me", player.getName());
        req.put("question", question);
        req.put("rows", rows);
        req.put("land_drops", player.getLandsPlayedThisTurn());
        if (pendingAttacks != null) {
            req.put("pending_attacks", pendingAttacks);
        }
        if (pendingBlocks != null) {
            List<Object> pb = new ArrayList<>();
            for (String[] p : pendingBlocks) {
                pb.add(Arrays.asList(p[0], p[1]));
            }
            req.put("pending_blocks", pb);
        }
        final String line;
        try {
            req.put("state", buildState(getGame(), player));
            line = GSON.toJson(req);
            String dump = System.getProperty("magiclp.dump");
            if (dump != null) {
                try (java.io.FileWriter w = new java.io.FileWriter(dump, true)) {
                    w.write(line + "\n");
                } catch (IOException ignored) {
                }
            }
        } catch (RuntimeException e) {
            count("state_error");
            System.err.println("MagicLP: state failed: " + e);
            return -1;
        }
        for (int attempt = 0; attempt < 2; attempt++) {
            try {
                Conn c = CONN.get();
                if (c == null) {
                    c = new Conn();
                    CONN.set(c);
                }
                JsonObject obj = GSON.fromJson(c.call(line), JsonObject.class);
                int pick = obj.get("pick").getAsInt();
                if (pick < 0 || pick >= rows.size()) {
                    count("bad_pick");
                    return -1;
                }
                count("net_" + question);
                lastReply = obj;
                return pick;
            } catch (Exception e) {
                Conn c = CONN.get();
                if (c != null) {
                    c.close();
                }
                CONN.remove();
                count("server_error");
            }
        }
        return -1;
    }

    private static final class Conn {
        private final Socket socket;
        private final BufferedReader in;
        private final PrintWriter out;

        Conn() throws IOException {
            String addr = System.getenv().getOrDefault("MAGICLP_DECIDE", "127.0.0.1:17300");
            int colon = addr.lastIndexOf(':');
            socket = new Socket();
            socket.connect(new InetSocketAddress(addr.substring(0, colon), Integer.parseInt(addr.substring(colon + 1))), 5000);
            socket.setSoTimeout(60000);
            in = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8));
            out = new PrintWriter(new OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8), false);
        }

        String call(String line) throws IOException {
            out.print(line);
            out.print('\n');
            out.flush();
            String reply = in.readLine();
            if (reply == null) {
                throw new IOException("decision server closed the connection");
            }
            return reply;
        }

        void close() {
            try {
                socket.close();
            } catch (IOException ignored) {
            }
        }
    }

    // --- state, in the shape MagicLPPlayer (XMage) sends ------------------------------

    static String stepName(PhaseType p) {
        if (p == null) {
            return null;
        }
        switch (p) {
            case MAIN1: return "PRECOMBAT_MAIN";
            case COMBAT_BEGIN: return "BEGIN_COMBAT";
            case COMBAT_DECLARE_ATTACKERS: return "DECLARE_ATTACKERS";
            case COMBAT_DECLARE_BLOCKERS: return "DECLARE_BLOCKERS";
            case COMBAT_FIRST_STRIKE_DAMAGE: return "FIRST_COMBAT_DAMAGE";
            case COMBAT_DAMAGE: return "COMBAT_DAMAGE";
            case COMBAT_END: return "END_COMBAT";
            case MAIN2: return "POSTCOMBAT_MAIN";
            case END_OF_TURN: return "END_TURN";
            default: return p.name(); // UNTAP, UPKEEP, DRAW, CLEANUP
        }
    }

    private Map<String, Object> buildState(final Game game, final Player player) {
        final PhaseHandler ph = game.getPhaseHandler();
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("turn", ph.getTurn());
        s.put("step", stepName(ph.getPhase()));
        s.put("active_player", ph.getPlayerTurn() != null ? ph.getPlayerTurn().getName() : null);

        List<Object> players = new ArrayList<>();
        for (Player p : game.getPlayers()) {
            boolean me = p.equals(player);
            Map<String, Object> pi = new LinkedHashMap<>();
            pi.put("name", p.getName());
            pi.put("is_you", me);
            pi.put("life", p.getLife());
            pi.put("hand_size", p.getCardsIn(ZoneType.Hand).size());
            pi.put("library_size", p.getCardsIn(ZoneType.Library).size());
            if (me) {
                List<Object> hand = new ArrayList<>();
                for (Card c : p.getCardsIn(ZoneType.Hand)) {
                    hand.add(card(c));
                }
                pi.put("hand", hand);
            }
            List<Object> bf = new ArrayList<>();
            for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
                bf.add(permanent(c));
            }
            pi.put("battlefield", bf);
            List<Object> gy = new ArrayList<>();
            for (Card c : p.getCardsIn(ZoneType.Graveyard)) {
                gy.add(card(c));
            }
            pi.put("graveyard", gy);
            List<Object> ex = new ArrayList<>();
            for (Card c : p.getCardsIn(ZoneType.Exile)) {
                Map<String, Object> ci = card(c);
                if (c.isFaceDown()) {
                    ci.put("face_down", true);
                }
                ex.add(ci);
            }
            pi.put("exile", ex);
            players.add(pi);
        }
        s.put("players", players);

        List<Object> stack = new ArrayList<>();
        for (SpellAbilityStackInstance si : game.getStack()) {
            Map<String, Object> m = new LinkedHashMap<>();
            SpellAbility sa = si.getSpellAbility();
            Card src = si.getSourceCard();
            m.put("id", "sa" + (sa != null ? sa.getRootAbility().getId() : si.getId()));
            m.put("name", src != null ? vocabName(src) : "");
            if (si.isSpell()) {
                m.put("kind", "spell");
            } else {
                m.put("kind", si.isTrigger() ? "triggered" : "activated");
                if (src != null) {
                    m.put("source_card", vocabName(src));
                }
            }
            if (si.getActivatingPlayer() != null) {
                m.put("owner", si.getActivatingPlayer().getName());
            }
            List<Object> targets = new ArrayList<>();
            for (SpellAbility a = sa; a != null; a = a.getSubAbility()) {
                if (!a.usesTargeting()) {
                    continue;
                }
                for (GameObject t : a.getTargets()) {
                    Map<String, Object> ti = new LinkedHashMap<>();
                    if (t instanceof Player) {
                        ti.put("id", "p" + ((Player) t).getId());
                        ti.put("name", ((Player) t).getName());
                    } else if (t instanceof Card) {
                        ti.put("id", String.valueOf(((Card) t).getId()));
                        ti.put("name", vocabName((Card) t));
                    } else if (t instanceof SpellAbility) {
                        SpellAbility ts = (SpellAbility) t;
                        ti.put("id", "sa" + ts.getRootAbility().getId());
                        ti.put("name", ts.getHostCard() != null ? vocabName(ts.getHostCard()) : "");
                    } else {
                        continue;
                    }
                    targets.add(ti);
                }
            }
            m.put("targets", targets);
            stack.add(m);
        }
        s.put("stack", stack);

        List<Object> combat = new ArrayList<>();
        Combat c = game.getCombat();
        if (c != null) {
            for (AttackingBand band : c.getAttackingBands()) {
                Map<String, Object> gi = new LinkedHashMap<>();
                List<Object> as = new ArrayList<>();
                for (Card a : band.getAttackers()) {
                    as.add(Collections.singletonMap("id", String.valueOf(a.getId())));
                }
                List<Object> bs = new ArrayList<>();
                for (Card b : c.getBlockers(band)) {
                    bs.add(Collections.singletonMap("id", String.valueOf(b.getId())));
                }
                gi.put("attackers", as);
                gi.put("blockers", bs);
                gi.put("blocked", Boolean.TRUE.equals(band.isBlocked()));
                GameEntity d = c.getDefenderByAttacker(band);
                gi.put("defending", d instanceof Player ? ((Player) d).getName()
                        : d instanceof Card ? ((Card) d).getName() + "#" + ((Card) d).getId() : null);
                combat.add(gi);
            }
        }
        s.put("combat", combat);
        return s;
    }

    /**
     * The name MagicLP's vocabulary knows: two-part cards (Prepare, adventures, split cards) by both faces,
     * "Heartwood Crafter // Soul Tether", whichever face Forge shows. Tokens and face-down cards keep their own name.
     */
    static String vocabName(Card c) {
        if (c.isToken() || c.isFaceDown()) {
            return c.getName();
        }
        forge.card.CardRules r = c.getRules();
        if (r != null && r.getOtherPart() != null && r.getMainPart() != null) {
            return r.getMainPart().getName() + " // " + r.getOtherPart().getName();
        }
        return c.getName();
    }

    private static Map<String, Object> card(Card c) {
        Map<String, Object> ci = new LinkedHashMap<>();
        ci.put("id", String.valueOf(c.getId()));
        ci.put("name", vocabName(c));
        return ci;
    }

    private static Map<String, Object> permanent(Card c) {
        Map<String, Object> pi = new LinkedHashMap<>();
        pi.put("id", String.valueOf(c.getId()));
        pi.put("name", vocabName(c));
        pi.put("tapped", c.isTapped());
        pi.put("mv", c.getCMC());
        boolean creature = c.isCreature();
        pi.put("is_land", c.isLand());
        pi.put("is_creature", creature);
        if (c.getDamage() > 0) {
            pi.put("damage", c.getDamage());
        }
        if (c.isAttachedToEntity()) {
            pi.put("attached", true);
        }
        if (creature) {
            pi.put("power", c.getNetPower());
            pi.put("toughness", c.getNetToughness());
            pi.put("summoning_sick", c.isSick());
        }
        if (c.isPlaneswalker()) {
            pi.put("loyalty", c.getCurrentLoyalty());
        }
        if (!c.getCounters().isEmpty()) {
            Map<String, Integer> cm = new LinkedHashMap<>();
            for (CounterType t : c.getCounters().elementSet()) {
                cm.put(t.getName().toLowerCase(Locale.ROOT), c.getCounters().count(t));
            }
            pi.put("counters", cm);
        }
        if (c.isToken()) {
            pi.put("token", true);
        }
        List<String> rules = new ArrayList<>();
        for (KeywordInterface ki : c.getKeywords()) {
            Keyword k = ki.getKeyword();
            if (k == null) {
                continue;
            }
            if (k == Keyword.LANDWALK) {
                String[] parts = ki.getOriginal().split(":");
                if (parts.length > 1) {
                    rules.add(parts[1] + "walk");
                }
                continue;
            }
            if (!k.toString().isEmpty()) {
                rules.add(k.toString());
            }
        }
        pi.put("rules", rules);
        return pi;
    }
}
