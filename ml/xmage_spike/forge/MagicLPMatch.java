package forge.magiclp;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import forge.LobbyPlayer;
import forge.deck.Deck;
import forge.deck.io.DeckSerializer;
import forge.game.Game;
import forge.game.GameEndReason;
import forge.game.GameRules;
import forge.game.GameType;
import forge.game.Match;
import forge.game.player.Player;
import forge.game.player.RegisteredPlayer;
import forge.gui.GuiBase;
import forge.model.FModel;
import forge.player.GamePlayerUtil;
import forge.util.MyRandom;
import forge.view.TimeLimitedCodeBlock;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.lang.management.ManagementFactory;
import java.util.*;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * Plays MagicLP (PlayerControllerMagicLP) against Forge's AI, headless, one game after another.
 *
 *   java -cp magiclp-classes:forge-gui-desktop-...-jar-with-dependencies.jar forge.magiclp.MagicLPMatch \
 *       --schedule games.jsonl --out results.jsonl --decks DIR [--mc off|on|max] [--timeout S] [--seed N] [--profile P]
 *
 * Run it in forge-gui (Forge finds its res folder there). Each schedule line is
 * {"i": n, "magiclp_deck": "label", "ai_deck": "label"}; each result line adds the winner, turns, who started,
 * the time and MagicLP's decision counts. -Dmagiclp.net=off makes MagicLP's seat play as Forge's AI (the baseline).
 */
public class MagicLPMatch {
    private static final Gson GSON = new Gson();

    public static void main(String[] args) throws Exception {
        Map<String, String> a = new HashMap<>();
        for (int i = 0; i + 1 < args.length; i += 2) {
            a.put(args[i].replaceFirst("^--", ""), args[i + 1]);
        }
        String mc = a.getOrDefault("mc", "off");
        int timeout = Integer.parseInt(a.getOrDefault("timeout", "1800"));
        long seed = Long.parseLong(a.getOrDefault("seed", "1"));
        String profile = a.getOrDefault("profile", "Default");
        File decks = new File(a.get("decks"));

        GuiBase.setInterface(new forge.GuiDesktop());
        FModel.initialize(null, null);
        String pid = String.valueOf(ManagementFactory.getRuntimeMXBean().getPid());

        List<JsonObject> schedule = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(a.get("schedule")))) {
            for (String line; (line = r.readLine()) != null; ) {
                if (!line.isBlank()) {
                    schedule.add(GSON.fromJson(line, JsonObject.class));
                }
            }
        }
        try (PrintWriter out = new PrintWriter(new FileWriter(a.get("out"), true))) {
            for (JsonObject g : schedule) {
                Map<String, Object> row = play(g, decks, mc, timeout, seed, profile, pid);
                out.println(GSON.toJson(row));
                out.flush();
                System.out.println("MAGICLP-RESULT " + GSON.toJson(row));
                System.out.flush();
            }
        }
        System.exit(0);
    }

    private static Map<String, Object> play(JsonObject g, File decks, String mc, int timeout, long seed, String profile, String pid) {
        int i = g.get("i").getAsInt();
        String mlLabel = g.get("magiclp_deck").getAsString();
        String aiLabel = g.get("ai_deck").getAsString();
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("i", i);
        row.put("magiclp_deck", mlLabel);
        row.put("ai_deck", aiLabel);
        row.put("mc", mc);
        row.put("profile", profile);
        row.put("net", !"off".equals(System.getProperty("magiclp.net")));

        Deck mlDeck = DeckSerializer.fromFile(new File(decks, mlLabel + ".dck"));
        Deck aiDeck = DeckSerializer.fromFile(new File(decks, aiLabel + ".dck"));
        GameRules rules = new GameRules(GameType.Constructed);
        rules.setAppliedVariants(EnumSet.of(GameType.Constructed));
        rules.setGamesPerMatch(1);
        rules.setSimTimeout(timeout);

        LobbyPlayerMagicLP ml = new LobbyPlayerMagicLP("MagicLP", "g" + i + "-" + pid + "-" + System.nanoTime());
        ml.setAiProfile(profile);
        LobbyPlayer ai = GamePlayerUtil.createAiPlayer("Forge", 1, profile);
        RegisteredPlayer rml = new RegisteredPlayer(mlDeck);
        rml.setPlayer(ml);
        RegisteredPlayer rai = new RegisteredPlayer(aiDeck);
        rai.setPlayer(ai);
        List<RegisteredPlayer> pp = i % 2 == 0 ? Arrays.asList(rml, rai) : Arrays.asList(rai, rml);

        MyRandom.setRandom(new Random(seed * 1_000_003L + i));
        Match match = new Match(rules, pp, "MagicLP");
        Game game = match.createGame();
        game.setNoGUIUser();
        game.AI_FLAT_MONTE_CARLO = !"off".equals(mc);
        game.AI_FLAT_MONTE_CARLO_MAX = "max".equals(mc);
        long t0 = System.currentTimeMillis();
        String error = null;
        try {
            TimeLimitedCodeBlock.runWithTimeout(() -> match.startGame(game), timeout, TimeUnit.SECONDS);
        } catch (TimeoutException e) {
            error = "timeout";
        } catch (Exception | StackOverflowError e) {
            error = e.toString();
            e.printStackTrace();
        } finally {
            if (!game.isGameOver()) {
                game.setGameOver(GameEndReason.Draw);
            }
        }
        row.put("ms", System.currentTimeMillis() - t0);
        row.put("turns", game.getPhaseHandler().getTurn());
        row.put("starter", game.getStartingPlayer() != null ? game.getStartingPlayer().getName() : null);
        String winner = null;
        if (error == null && game.getOutcome() != null && !game.getOutcome().isDraw()
                && game.getOutcome().getWinningLobbyPlayer() != null) {
            winner = game.getOutcome().getWinningLobbyPlayer().getName();
        } else if (error == null && game.getOutcome() != null && game.getOutcome().isDraw()) {
            winner = "draw";
        }
        row.put("winner", winner);
        row.put("magiclp_won", winner == null ? null : winner.equals("MagicLP"));
        if (error != null) {
            row.put("error", error);
        }
        for (Player p : game.getRegisteredPlayers()) {
            if (p.getController() instanceof PlayerControllerMagicLP) {
                row.put("stats", ((PlayerControllerMagicLP) p.getController()).stats);
            }
        }
        return row;
    }
}
