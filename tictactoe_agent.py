"""
Intelligent Tic-Tac-Toe Game Agent
----------------------------------
Techniques: game-tree search (DFS), minimax + alpha-beta pruning, heuristic evaluation.

Features:
    * Board size from 3x3 up to 6x6, with a selectable win length (3 up to the board size)
    * Night mode & Unfair mode (toggles in the GUI)
    * "Coach" chatbot that praises good moves and gently warns about bad ones
    * Floating arcade-style end-of-game overlays with animated confetti on win
    * Synthesized retro sound effects (button clicks, victory jingle, fail tuba)
"""
import io                                                       # io for the in-memory byte buffer (sounds live in ram, no files)
import math                                                     # math for sine waves, infinity and exponentials
import random                                                   # random for tie-breaks and confetti stuff
import struct                                                   # struct to pack numbers into raw audio bytes
import sys                                                      # sys so we can peek at command line arguments
import threading                                                # threading so sounds don't freeze the game
import time                                                     # time for measuring how long the AI thinks
import wave                                                     # wave for building real WAV audio data

try:                                                            # trying to load the windows-only sound module
    import winsound                                             # winsound plays sounds on windows
except ImportError:                                             # not on windows? we gud
    winsound = None                                             # no sound for you then, suffer

EMPTY = " "                                                     # an empty cell is just a space
WIN = 100_000                                                   # terminal score (bigger than any heuristic)

MIN_SIZE, MAX_SIZE = 3, 6                                       # smallest and biggest boards allowed
# Full-depth search is only possible on 3x3, so bigger boards use a depth limit
# plus the heuristic. These caps keep the AI responsive in pure Python.
MAX_DEPTH = {3: 9, 4: 6, 5: 5, 6: 4}                            # the deepest the slider can go per board size
DEFAULT_DEPTH = {3: 9, 4: 4, 5: 3, 6: 3}                        # the depth the AI starts with per board size
COACH_DEPTH = DEFAULT_DEPTH                                     # how deeply the coach analyses your moves

# Sound effects (synthesized in-memory WAVs via winsound on Windows)

def _synth_wav(notes, sample_rate=22050):                       # building a tiny synthesizer from scratch, as one must do for a good project
    """Synthesize a sequence of (freq_hz, duration_sec, wave_type) into WAV bytes."""
    buf = io.BytesIO()                                          # an empty in-memory "file" to write the audio into
    with wave.open(buf, "wb") as wf:                            # open that fake file as a WAV writer
        wf.setnchannels(1)                                      # mono sound, one speaker is enough
        wf.setsampwidth(2)                                      # 2 bytes per sample (16-bit audio)
        wf.setframerate(sample_rate)                            # samples per second
        frames = bytearray()                                    # the pile of raw audio bytes
        for freq, dur, wtype in notes:                          # going through the notes one by one
            n_samples = int(sample_rate * dur)                  # how many samples this note needs
            for i in range(n_samples):                          # making every single sample
                t = i / sample_rate                             # the time (in seconds) of this sample
                # Smooth attack/decay envelope
                env = min(1.0, i / (sample_rate * 0.01 + 1)) * math.exp(-3.0 * t / max(dur, 0.01))  # fade in quick, fade out slow, no clicks
                if freq <= 0:                                   # we rest
                    val = 0.0                                   # silence (the awkward pause)
                else:                                           # otherwise make an actual sound
                    phase = 2.0 * math.pi * freq * t            # where we are along the wave
                    if wtype == "square":                       # square wave = retro arcade vibes
                        val = 1.0 if math.sin(phase) >= 0 else -1.0     # flip between +1 and -1
                    elif wtype == "saw":                        # saw wave = jagged sounds
                        val = 2.0 * ((freq * t) % 1.0) - 1.0    # ramp up then snap back down
                    else:                                       # anything else is a smooth sine
                        val = math.sin(phase)                   # the smooth, u but the other way around thing
                sample = max(-32767, min(32767, int(val * env * 11000)))    # scale the volume and clamp so it doesn't overflow
                frames.extend(struct.pack("<h", sample))        # pack the number into 2 bytes and add it to the pile
        wf.writeframes(bytes(frames))                           # dump all the audio bytes into the WAV
    return buf.getvalue()                                       # hand back the finished WAV bytes


_SOUNDS = {}                                                    # cache for sounds so we only synthesize them once


def _get_sounds():                                              # lazy loader for the sounds
    if not _SOUNDS and winsound is not None:                    # only build them if we haven't and we can play them
        _SOUNDS["click"] = _synth_wav([(780, 0.045, "sine")])   # a tiny blip for button clicks
        # Upbeat victory fanfare inspired by Plants vs Zombies Victory Jingle (cuz apparently i don't know how to make that work)
        _SOUNDS["win"] = _synth_wav([                           # jingle jingle
            (523.25, 0.11, "square"),                           # note 1 (C)
            (659.25, 0.11, "square"),                           # note 2 (E)
            (783.99, 0.11, "square"),                           # note 3 (G)
            (1046.50, 0.22, "square"),                          # note 4 (high C, longer)
            (783.99, 0.11, "square"),                           # note 5 (back down to G)
            (1046.50, 0.42, "square"),                          # note 6 (high C again, the big finish)
        ])                                                      # jingle done
        # the sound of despair and loss
        _SOUNDS["lose"] = _synth_wav([                          # the sound of disappointment
            (293.66, 0.26, "saw"),                              # exams core
            (277.18, 0.26, "saw"),                              # also projects core
            (261.63, 0.26, "saw"),                              # also viva core
            (246.94, 0.72, "saw"),                              # yeah you get the gist
        ])                                                      # sad horn done
    return _SOUNDS                                              # give back the sound dictionary


def play_sound(kind):                                           # the "make noise now" button
    if winsound is None:                                        # no winsound means no noise
        return                                                  # so quietly leave
    wav = _get_sounds().get(kind)                               # grab the sound that was asked for
    if wav:                                                     # only play it if it actually exists
        threading.Thread(                                       # play it on a side thread so the game doesn't hiccup
            target=winsound.PlaySound,                          # the thing the thread will run
            args=(wav, winsound.SND_MEMORY),                    # play from memory, not from a file
            daemon=True,                                        # daemon so it dies with the program
        ).start()                                               # and off it goes



# Game rules for an N x N board

class Rules:                                                    # the rulebook for one board size
    """Pre-computes winning lines for an n x n board.
    Win length k defaults to 3 on 3x3 and 4 on bigger boards, but can be 3..n."""

    def __init__(self, n=3, k=None):                            # building the rulebook
        self.n = n                                              # board side length
        self.k = k or (3 if n == 3 else 4)                      # how many in a row to win (default 3 or 4)
        self.cells = n * n                                      # total number of cells

        self.lines = []                                         # every possible winning line goes here
        for r in range(n):                                      # every row as a starting point
            for c in range(n):                                  # every column as a starting point
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):    # right, down, diagonal down-right, diagonal down-left
                    er, ec = r + dr * (self.k - 1), c + dc * (self.k - 1)   # where the line would end
                    if 0 <= er < n and 0 <= ec < n:             # only keep it if the end stays on the board
                        self.lines.append(tuple((r + dr * t) * n + (c + dc * t)     # turn every step into a cell number
                                                for t in range(self.k)))            # for each of the k steps in the line

        self.through = [[] for _ in range(self.cells)]          # lines passing through a cell
        for line in self.lines:                                 # going through every line
            for i in line:                                      # and every cell in it
                self.through[i].append(line)                    # tell that cell "hey,let me win man"

        mid = (n - 1) / 2                                       # centre-first move ordering
        self.order = sorted(range(self.cells),                  # sorting all cells
                            key=lambda i: abs(i // n - mid) + abs(i % n - mid))     # by distance from the centre (aka the bestest spot)

        self.near = []                                          # 8-neighbourhood of each cell
        for i in range(self.cells):                             # for every cell
            r, c = divmod(i, n)                                 # work out its row and column
            self.near.append([rr * n + cc                       # collect the neighbours' cell numbers
                              for rr in range(max(0, r - 1), min(n, r + 2))     # rows around it (not off the board)
                              for cc in range(max(0, c - 1), min(n, c + 2))     # columns around it (not off the board)
                              if (rr, cc) != (r, c)])           # but not the cell itself (it's not its own neighbour unfortunately)


_RULES_CACHE = {}                                               # cache so we don't rebuild rulebooks again and again


def default_k(n):                                               # the default win length for a board size
    return 3 if n == 3 else 4                                   # 3 on the small board, 4 otherwise


def get_rules(n, k=None):                                       # get (or build) the rulebook
    key = (n, k or default_k(n))                                # the cache key is size + win length
    if key not in _RULES_CACHE:                                 # never built this one before?
        _RULES_CACHE[key] = Rules(*key)                         # build it and stash it
    return _RULES_CACHE[key]                                    # hand it over gimme that


# Game logic
def winning_line(board, rules):                                 # finds a finished line (if any)
    """The first complete line found (tuple of cell indices), or None."""
    for line in rules.lines:                                    # checking every possible line
        a = board[line[0]]                                      # what's in the first cell of the line
        if a != EMPTY and all(board[i] == a for i in line):     # not empty and everything in the line matches?
            return line                                         # that's a win, here's the line
    return None                                                 # nobody has won (yet)


def winner(board, rules):                                       # are ya winnin son
    line = winning_line(board, rules)                           # look for a finished line
    return board[line[0]] if line else None                     # the mark on that line, or nobody


def wins_at(board, cell, rules):                                # did the latest move win the game
    """Did the mark just placed at `cell` complete a line? (checks only lines through it)"""
    p = board[cell]                                             # the mark that was just placed
    for line in rules.through[cell]:                            # only the lines through that cell matter
        if all(board[i] == p for i in line):                    # whole line is that mark?
            return True                                         # then that move won
    return False                                                # nope, game goes on


def empty_cells(board):                                         # lists the free cells
    return [i for i, v in enumerate(board) if v == EMPTY]       # every index whose value is empty


def other(p):                                                   # flips X to O and O to X
    return "O" if p == "X" else "X"                             # the opponent's mark


def winning_cells(board, mark, rules):                          # cells where a mark wins right away
    """Empty cells where `mark` would win immediately."""
    cells = []                                                  # the list of winning spots
    for c in empty_cells(board):                                # try every empty cell
        board[c] = mark                                         # pretend we play there
        if wins_at(board, c, rules):                            # would that win?
            cells.append(c)                                     # yes, remember it
        board[c] = EMPTY                                        # undo the pretending
    return cells                                                # here are all the winning spots


def candidate_moves(board, rules):                              # which moves are worth thinking about
    """Moves worth searching. On 3x3 that is every empty cell. On bigger boards we only
    look next to existing marks (far-away moves are almost never useful), which keeps
    the branching factor manageable. Centre-first ordering helps alpha-beta prune."""
    empties = [i for i in rules.order if board[i] == EMPTY]     # empty cells, centre first
    if rules.n == 3:                                            # tiny board?
        return empties                                          # then every empty cell is fair game
    near = set()                                                # cells next to existing marks
    for i, v in enumerate(board):                               # going through the board
        if v != EMPTY:                                          # found a mark
            near.update(rules.near[i])                          # add all its neighbours
    cand = [i for i in empties if i in near]                    # empty AND close to the action
    return cand or empties[:1]                                  # fall back to one empty cell if nothing is close


# Heuristic evaluation (used when the depth limit cuts the search short)
def heuristic(board, me, rules):                                # the AI's "gut feeling" about a board
    """Score every line that is still winnable by only one side.
    1 mark = 1 point, 2 marks = 10 points, 3 marks = 100 ... Positive favours `me`."""
    score = 0                                                   # starting from neutral
    for line in rules.lines:                                    # judging every line
        mine = theirs = 0                                       # counters for my marks and their marks
        for i in line:                                          # looking at each cell in the line
            v = board[i]                                        # what's in the cell
            if v == me:                                         # mine!
                mine += 1                                       # count it
            elif v != EMPTY:                                    # theirs 
                theirs += 1                                     # count it too (wish we didn't have to)
        if mine and theirs:                                     # both of us are in this line
            continue                      # dead line, nobody can win it
        if mine:                                                # only my marks here
            score += 10 ** (mine - 1)                           # more marks = way more points
        elif theirs:                                            # only their marks here
            score -= 10 ** (theirs - 1)                         # more marks = way more danger
    return score                                                # the final gut feeling


# Game-tree search: recursive DFS minimax with optional alpha-beta pruning
def search(board, player, me, depth, alpha, beta, prune, stats, rules, last):     # the big brain function (minimax)
    """`last` is the cell that was just played (by the opponent of `player`)."""
    stats["nodes"] += 1                                         # one more node explored
    if wins_at(board, last, rules):                             # did the last move end the game?
        return (WIN + depth) if board[last] == me else -(WIN + depth)   # sooner = better
    moves = candidate_moves(board, rules)                       # moves worth trying from here
    if not moves:                                               # nothing left to play
        return 0                          # draw
    if depth == 0:                                              # out of thinking budget
        return heuristic(board, me, rules)    # cut-off -> estimate

    maximizing = (player == me)                                 # my turn = maximise, their turn = minimise
    best = -math.inf if maximizing else math.inf                # start with the worst possible best
    for m in moves:                                             # trying every move
        board[m] = player                                       # play it
        val = search(board, other(player), me, depth - 1, alpha, beta, prune, stats, rules, m)  # see how it turns out (recursion, did you mean recurs-)
        board[m] = EMPTY                                        # take it back
        if maximizing:                                          # my turn
            best = max(best, val)                               # keep the highest score
            alpha = max(alpha, best)                            # update my guaranteed minimum
        else:                                                   # their turn
            best = min(best, val)                               # keep the lowest score
            beta = min(beta, best)                              # update their guaranteed maximum
        if prune and beta <= alpha:                             # alpha-beta says we can stop
            break                         # remaining siblings cannot matter
    return best                                                 # the best score found here


def score_moves(board, mark, depth, prune, rules, roots=None, stats=None):     # scores every first move
    """Minimax value of each root move from `mark`'s point of view."""
    if stats is None:                                           # nobody gave us a counter
        stats = {"nodes": 0}                                    # make our own
    if roots is None:                                           # nobody gave us moves to try (we make our own- nah)
        roots = [i for i in rules.order if board[i] == EMPTY]   # try every empty cell, centre first
    values = {}                                                 # move -> score
    for m in roots:                                             # for every first move
        board[m] = mark                                         # play it
        values[m] = search(board, other(mark), mark, depth - 1,     # score it by searching deeper
                           -math.inf, math.inf, prune, stats, rules, m)     # starting with a fully open alpha-beta window
        board[m] = EMPTY                                        # undo it
    return values                                               # all the scores


class Agent:                                                    # the AI player itself
    """On 3x3, depth=9 plays perfectly; smaller depths (or bigger boards) rely on the heuristic."""

    def __init__(self, mark, depth=9, prune=True, rules=None):  # setting the agent up
        self.mark, self.depth, self.prune = mark, depth, prune  # its mark, how deep it thinks, and if it prunes
        self.rules = rules or get_rules(3)                      # the rulebook (3x3 by default)
        self.last_nodes = 0                                     # nodes explored on the latest move
        self.total_nodes = 0                                    # nodes explored overall

    def choose(self, board):                                    # pick a move
        stats = {"nodes": 0}                                    # fresh node counter
        values = score_moves(board, self.mark, self.depth, self.prune, self.rules,      # score all the candidate moves
                             roots=candidate_moves(board, self.rules), stats=stats)     # but only the ones worth scoring
        best = max(values.values())                             # the highest score available
        best_moves = [m for m, v in values.items() if v == best]    # every move that ties for best
        self.last_nodes = stats["nodes"]                        # remember this move's node count
        self.total_nodes += stats["nodes"]                      # add it to the running total
        return random.choice(best_moves)  # random tie-break -> varied games


# Coach chatbot:ha, lonely
WIN_MSGS = ["That's the winning move - congratulations, you beat me!",     # what the coach says when you win
            "Brilliant finish! You won fair and square."]       # another winning line
BLOCK_MSGS = ["Nice block! You spotted the threat.",            # when you block my win
              "Great defence - you stopped a winning move.",    # another blocking line
              "Sharp eyes! That block was necessary."]          # one more blocking line
FORK_MSGS = ["A double threat! Excellent - that is very hard to stop.",     # when you make two threats at once
             "Wow, a fork! Really clever play."]                # another fork line
THREAT_MSGS = ["Good move - you're one step from winning, so I have to respond.",   # when you threaten to win (cuz you'll never actually win)
               "Ooh, that puts me under pressure. I like it!"]  # another threat line
BEST_MSGS = ["Excellent move - that's exactly what I'd play.",  # when you play the best move
             "Great choice! That's the best move here.",        # another best-move line
             "Spot on! You're reading the board well.",         # another best-move line
             "Very strong play."]                               # another best-move line
FORCED_MSGS = ["Superb! That gives you a forced win.",          # when you set up an unstoppable win
               "That move is deadly - I can't stop it!"]        # another forced-win line
GOOD_MSGS = ["Solid move.",                                     # when the move is fine
             "Good move - keeps you in the game.",              # another fine line
             "Decent choice, nothing wrong with that."]         # another fine line
WEAK_MSGS = ["Hmm, there was a stronger option. Look for threats to make or block.",    # when a better move existed (ineptitude incarnate ahh)
             "Not bad, but I would have played elsewhere. Try to build a line or stop mine."]   # another weak-move line
MISSED_WIN_MSGS = ["You could have won right there - always check for a line you can complete!"]   # when you skipped a free win
MISSED_FORCED_MSGS = ["You had a forced win available - look again next time!"]     # when you skipped a forced win
BLUNDER_MSGS = ["Careful - that gives the opponent a forced win!",  # when you hand me the win
                "Uh oh, that opens the door for me. Check my threats before moving."]   # another blunder line
DOOMED_MSGS = ["Tough position, but keep fighting - I might slip!"]     # when you're losing no matter what (idiot)
LAST_MSGS = ["Only one square was left - no choice there!"]     # when there was only one move


class Coach:                                                    # the friend you wish you had
    """Rule-based commentator. It re-uses the minimax search to judge the human's move:
    it scores every legal move and compares the one you chose with the best one."""

    name = "Coach"                                              # the name shown in the chat

    def review(self, before, move, human, rules):               # judging your move (yes, we all do)
        """Returns (tag, text). tag is 'good' (praise), 'warn' or 'plain'."""
        opp = other(human)                                      # the opponent's mark
        after = before[:]                                       # copy the board (so we don't mess up the real one)
        after[move] = human                                     # play your move on the copy

        if wins_at(after, move, rules):                         # are ya winnin son?
            return "good", random.choice(WIN_MSGS)              

        empties = empty_cells(before)                           # free cells before your move
        if len(empties) == 1:                                   # only one choice existed
            return "plain", random.choice(LAST_MSGS)            # not much to judge here

        if winning_cells(before, human, rules):                 # you had a win available...
            return "warn", random.choice(MISSED_WIN_MSGS)       # ...and didn't take it (give up)
        if move in winning_cells(before, opp, rules):           # you took the spot I needed to win
            return "good", random.choice(BLOCK_MSGS)            # nice block

        threats = winning_cells(after, human, rules)            # spots where you now threaten to win
        if len(threats) >= 2:                                   # two or more threats at once
            return "good", random.choice(FORK_MSGS)             # that's a fork, nice

        values = score_moves(before, human, COACH_DEPTH[rules.n], True, rules)  # score every move you could have played
        v, best = values[move], max(values.values())            # your move's score vs the best score

        if v >= WIN // 2:                                       # your move leads to a forced win
            return "good", random.choice(FORCED_MSGS)           # deadly, nice
        if v <= -WIN // 2:                                      # your move leads to a forced loss
            if best > -WIN // 2:                                # but a better move existed
                return "warn", random.choice(BLUNDER_MSGS)      # that was a blunder
            return "plain", random.choice(DOOMED_MSGS)          # you were doomed anyway
        if best >= WIN // 2:                                    # a forced win existed but you missed it (USE YOUR EYESS)
            return "warn", random.choice(MISSED_FORCED_MSGS)    # next time, friend

        if v == best and best == min(values.values()):          # every move scored the same
            tier = "good"                 # every move is equal -> just say it's solid (no compliments exist for thee)
        elif v == best:                                         # you played the best move
            tier = "best"                                       # gold star
        elif best - v <= 10:                                    # you were close to the best
            tier = "good"                                       # still fine
        else:                                                   # you were far from the best
            return "warn", random.choice(WEAK_MSGS)             # gentle nudge

        if len(threats) == 1:                                   # you made exactly one threat
            return "good", random.choice(THREAT_MSGS)           # pressure!
        return "good", random.choice(BEST_MSGS if tier == "best" else GOOD_MSGS)    # praise matching the move's tier


# Evaluation of the agent's effectiveness
def random_player(mark):                                        # the chaos opponent
    return lambda board: random.choice(empty_cells(board))      # plays any free cell, no thoughts


def play_game(first, second, rules=None):                       # plays one full game
    """first plays X, second plays O. Each is a callable(board) -> move index."""
    rules = rules or get_rules(3)                               # 3x3 unless told otherwise
    board = [EMPTY] * rules.cells                               # a fresh empty board
    players = [("X", first), ("O", second)]                     # who plays which mark
    turn = 0                                                    # turn counter
    while True:                                                 # play until someone wins or it's a draw
        mark, fn = players[turn % 2]                            # whose turn is it
        board[fn(board)] = mark                                 # they pick a move and we place it
        w = winner(board, rules)                                # did anyone win
        if w:                                                   # yes
            return w                                            # report the winner
        if not empty_cells(board):                              # board is full
            return "draw"                                       # nobody wins, nobody cries
        turn += 1                                               # next player's turn


def match(make_agent, make_opponent, games=300, rules=None):    # plays lots of games and tallies them
    """Agent plays half the games as X and half as O. Returns (W, D, L, avg_nodes)."""
    rules = rules or get_rules(3)                               # 3x3 unless told otherwise
    w = d = l = 0                                               # wins, draws, losses
    nodes = 0                                                   # total nodes explored
    for g in range(games):                                      # play every game
        agent_mark = "X" if g % 2 == 0 else "O"                 # swap sides every game, fairness
        agent = make_agent(agent_mark)                          # build a fresh agent
        opp = make_opponent(other(agent_mark))                  # build the opponent
        fa = agent.choose                                       # the agent's move function
        fo = opp.choose if hasattr(opp, "choose") else opp      # the opponent's move function (agent or plain function)
        result = (play_game(fa, fo, rules) if agent_mark == "X"     # agent is X? agent goes first
                  else play_game(fo, fa, rules))                # otherwise opponent goes first
        nodes += agent.total_nodes                              # add the agent's nodes to the pile
        if result == "draw":                                    # draw
            d += 1                                              # count it
        elif result == agent_mark:                              # agent won
            w += 1                                              # count it
        else:                                                   # agent lost
            l += 1                                              # count it (ouch)
    return w, d, l, nodes / games                               # the scoreboard plus average nodes per game


def run_evaluation():                                           # the "is our AI actually any good" test
    random.seed(42)                                             # fixed seed so results repeat
    r3 = get_rules(3)                                           # the 3x3 rulebook
    print("=" * 62)                                             # decorative line
    print("1) Cost of searching the full tree from an empty 3x3 board")     # test 1 title
    print("=" * 62)                                             # decorative line
    for prune in (False, True):                                 # once without pruning, once with
        a = Agent("X", depth=9, prune=prune, rules=r3)          # a full-depth agent
        a.choose([EMPTY] * 9)                                   # make it think about an empty board
        print(f"  {'alpha-beta' if prune else 'plain minimax':14s}: "      # label the result
              f"{a.last_nodes:>8,} nodes explored")             # and show the node count

    print()                                                     # blank line for breathing room
    print("=" * 62)                                             # decorative line
    print("2) Agent vs random opponent (300 games, agent plays X and O)")   # test 2 title
    print("=" * 62)                                             # decorative line
    print(f"  {'depth':>5} | {'win':>4} {'draw':>5} {'loss':>5} | avg nodes/game")     # table header
    for depth in (1, 2, 3, 4, 9):                               # trying different thinking depths
        w, d, l, n = match(lambda m: Agent(m, depth, True, r3), random_player, 300, r3)     # 300 games vs the chaos player
        print(f"  {depth:>5} | {w:>4} {d:>5} {l:>5} | {n:>12,.0f}")  # one table row

    print()                                                     # blank line again
    print("=" * 62)                                             # decorative line
    print("3) Perfect agent vs perfect agent (should always draw)")     # test 3 title
    print("=" * 62)                                             # decorative line
    results = {"X": 0, "O": 0, "draw": 0}                       # the tally
    for _ in range(50):                                         # 50 perfect games
        results[play_game(Agent("X", rules=r3).choose, Agent("O", rules=r3).choose, r3)] += 1   # two perfect agents duke it out
    print(f"  X wins: {results['X']}, O wins: {results['O']}, draws: {results['draw']}")        # the tally (draws only, hopefully)

    print()                                                     # blank line again
    print("=" * 62)                                             # decorative line
    print("4) Larger boards: default-depth agent vs random (20 games each)")     # test 4 title
    print("=" * 62)                                             # decorative line
    print(f"  {'board':>5} {'win-len':>7} {'depth':>5} | {'win':>4} {'draw':>5} {'loss':>5} | avg nodes/game")   # table header
    for n in (4, 5, 6):                                         # each bigger board
        rules = get_rules(n)                                    # its rulebook
        dp = DEFAULT_DEPTH[n]                                   # its default depth
        w, d, l, nd = match(lambda m: Agent(m, dp, True, rules), random_player, 20, rules)  # 20 games each (big boards are slow)
        print(f"  {n}x{n:<3} {rules.k:>7} {dp:>5} | {w:>4} {d:>5} {l:>5} | {nd:>12,.0f}")    # one table row


# GUI
THEMES = {                                                      # colour palettes for each mode
    "light": dict(                                              # the normal theme
        bg="#f4f6fb", fg="#1f2430", sub="#5c6478",              # background, main text, quiet text
        cell="#ffffff", cell_active="#e8ecf7",                  # cell colours (normal and hovered)
        btn="#5c7cfa", btn_fg="#ffffff", btn_active="#4263eb", shadow="#bac8ff",    # button colours and its shadow
        x="#1971c2", o="#e03131", win="#8ce99a",                # X colour, O colour, winning highlight
        chat_bg="#ffffff", chat_fg="#1f2430", good="#2b8a3e", warn="#e67700",      # chat colours and praise/warning colours
        font="Comic Sans MS",                                   # yes, comic sans, our goat
    ),                                                          # light theme done
    "night": dict(                                              # the dark theme
        bg="#1a1b26", fg="#e6e9ef", sub="#9aa5ce",              # background, main text, quiet text
        cell="#24283b", cell_active="#343b58",                  # cell colours (normal and hovered)
        btn="#7aa2f7", btn_fg="#1a1b26", btn_active="#5a85e6", shadow="#0f1017",    # button colours and its shadow
        x="#7dcfff", o="#f7768e", win="#2b6cb0",                # X colour, O colour, winning highlight
        chat_bg="#16161e", chat_fg="#c0caf5", good="#9ece6a", warn="#e0af68",      # chat colours and praise/warning colours
        font="Comic Sans MS",                                   # comic sans after dark
    ),                                                          # night theme done
    "unfair": dict(                                             # the evil theme (try me)
        bg="#140407", fg="#ff2a4b", sub="#ff7b00",              # blood red background and angry text
        cell="#22080d", cell_active="#3d0c16",                  # cell colours (normal and hovered)
        btn="#d90429", btn_fg="#ffffff", btn_active="#ef233c", shadow="#59000f",    # button colours and its shadow
        x="#ffbe0b", o="#ff0054", win="#7209b7",                # X colour, O colour, winning highlight
        chat_bg="#0c0204", chat_fg="#ffccd5", good="#ff9e00", warn="#ff0054",      # chat colours and praise/warning colours
        font="Segoe UI",                                        # serious font for serious cheating
    ),                                                          # unfair theme done
}                                                               # all themes ready
CELL_PX = {3: 100, 4: 86, 5: 74, 6: 66}                         # cell size in pixels per board size
CELL_FONT = {3: 36, 4: 30, 5: 26, 6: 22}                        # mark font size per board size


def run_gui():                                                  # the whole window lives in here
    import tkinter as tk                                        # tkinter for the window (imported here so --eval works without it)

    root = tk.Tk()                                              # the main window
    root.title("Tic-Tac-Toe AI")                                # the window's title
    root.resizable(False, False)                                # no resizing, the layout would cry

    board = [EMPTY] * 9                                         # the board starts 3x3 and empty
    state = {                                                   # all the changing game info in one place
        "over": False, "busy": False, "job": None,              # game over?, waiting on the AI?, scheduled AI job
        "human": "X", "agent": "O", "rules": get_rules(3), "win_line": (),  # marks, rulebook, winning cells
        "overlay": None, "confetti_job": None,                  # the end banner and the confetti timer
    }                                                           # state ready
    coach = Coach()                                             # hire the coach

    size_var = tk.IntVar(value=3)                               # selected board size
    k_var = tk.IntVar(value=3)                                  # selected win length
    depth_var = tk.IntVar(value=DEFAULT_DEPTH[3])               # selected AI depth
    prune_var = tk.BooleanVar(value=True)                       # alpha-beta on or off
    night_var = tk.BooleanVar(value=False)                      # night mode on or off
    unfair_var = tk.BooleanVar(value=False)                     # unfair mode on or off
    status = tk.StringVar()                                     # the big status text
    info = tk.StringVar(value="Nodes explored by AI: -")        # the nodes explored text
    rule_info = tk.StringVar()                                  # the "get N in a row" text

    pixel = tk.PhotoImage(width=1, height=1)                    # a 1px image so buttons can be sized in pixels
    buttons = []                                                # the board's cell buttons
    themed = []                                                 # every widget that needs re-colouring

    def reg(widget, role):                                      # registers a widget for theming
        themed.append((widget, role))                           # remember the widget and its role
        return widget                                           # hand it straight back

    def th():                                                   # which theme is active
        if unfair_var.get():                                    # unfair mode wins over everything
            return THEMES["unfair"]                             # evil palette
        return THEMES["night" if night_var.get() else "light"]  # otherwise night or light

    # ---------------- layout ----------------
    top = reg(tk.Frame(root), "frame")                          # the top row container
    top.pack(fill="x", padx=14, pady=(10, 2))                   # put it on screen
    reg(tk.Label(top, text="Board:", font=("Comic Sans MS", 11, "bold")), "label").pack(side="left")    # the "Board:" label
    for n in range(MIN_SIZE, MAX_SIZE + 1):                     # one radio button per board size
        reg(tk.Radiobutton(top, text=f"{n}x{n}", variable=size_var, value=n,    # radio button for this size
                           font=("Comic Sans MS", 10, "bold"),  # its font
                           command=lambda: [play_sound("click"), set_size(size_var.get())]), "check").pack(side="left", padx=2)
