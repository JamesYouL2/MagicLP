package forge.magiclp;

import forge.ai.LobbyPlayerAi;
import forge.game.Game;
import forge.game.player.Player;
import forge.game.player.PlayerController;

/** A Forge AI seat whose priority plays, attacks, blocks and mulligans come from MagicLP (PlayerControllerMagicLP). */
public class LobbyPlayerMagicLP extends LobbyPlayerAi {
    private final String gameKey;

    public LobbyPlayerMagicLP(String name, String gameKey) {
        super(name, null);
        this.gameKey = gameKey;
    }

    @Override
    public PlayerController createMindSlaveController(Player master, Player slave) {
        return new PlayerControllerMagicLP(slave.getGame(), slave, this, gameKey);
    }

    @Override
    public Player createIngamePlayer(Game game, final int id) {
        Player p = new Player(getName(), game, id);
        p.setFirstController(new PlayerControllerMagicLP(game, p, this, gameKey));
        return p;
    }
}
