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
import io
import math
import random
import struct
import sys
import threading
import time
import wave

try:
    import winsound
except ImportError:
    winsound = None

EMPTY = " "
WIN = 100_000                                   # terminal score (bigger than any heuristic)

MIN_SIZE, MAX_SIZE = 3, 6
# Full-depth search is only possible on 3x3, so bigger boards use a depth limit
# plus the heuristic. These caps keep the AI responsive in pure Python.
MAX_DEPTH = {3: 9, 4: 6, 5: 5, 6: 4}
DEFAULT_DEPTH = {3: 9, 4: 4, 5: 3, 6: 3}
COACH_DEPTH = DEFAULT_DEPTH                     # how deeply the coach analyses your moves


# --------------------------------------------------------------------------
# Sound effects (synthesized in-memory WAVs via winsound on Windows)
# --------------------------------------------------------------------------
def _synth_wav(notes, sample_rate=22050):
    """Synthesize a sequence of (freq_hz, duration_sec, wave_type) into WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for freq, dur, wtype in notes:
            n_samples = int(sample_rate * dur)
            for i in range(n_samples):
                t = i / sample_rate
                # Smooth attack/decay envelope
                env = min(1.0, i / (sample_rate * 0.01 + 1)) * math.exp(-3.0 * t / max(dur, 0.01))
                if freq <= 0:
                    val = 0.0
                else:
                    phase = 2.0 * math.pi * freq * t
                    if wtype == "square":
                        val = 1.0 if math.sin(phase) >= 0 else -1.0
                    elif wtype == "saw":
                        val = 2.0 * ((freq * t) % 1.0) - 1.0
                    else:
                        val = math.sin(phase)
                sample = max(-32767, min(32767, int(val * env * 11000)))
                frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


_SOUNDS = {}


def _get_sounds():
    if not _SOUNDS and winsound is not None:
        _SOUNDS["click"] = _synth_wav([(780, 0.045, "sine")])
        # Upbeat victory fanfare inspired by Plants vs Zombies Victory Jingle
        _SOUNDS["win"] = _synth_wav([
            (523.25, 0.11, "square"),
            (659.25, 0.11, "square"),
            (783.99, 0.11, "square"),
            (1046.50, 0.22, "square"),
            (783.99, 0.11, "square"),
            (1046.50, 0.42, "square"),
        ])
        # Descending fail tuba horn ("wah-wah-wah-waaaah")
        _SOUNDS["lose"] = _synth_wav([
            (293.66, 0.26, "saw"),
            (277.18, 0.26, "saw"),
            (261.63, 0.26, "saw"),
            (246.94, 0.72, "saw"),
        ])
    return _SOUNDS


def play_sound(kind):
    if winsound is None:
        return
    wav = _get_sounds().get(kind)
    if wav:
        threading.Thread(
            target=winsound.PlaySound,
            args=(wav, winsound.SND_MEMORY),
            daemon=True,
        ).start()


# --------------------------------------------------------------------------
# Game rules for an N x N board
# --------------------------------------------------------------------------
class Rules:
    """Pre-computes winning lines for an n x n board.
    Win length k defaults to 3 on 3x3 and 4 on bigger boards, but can be 3..n."""

    def __init__(self, n=3, k=None):
        self.n = n
        self.k = k or (3 if n == 3 else 4)
        self.cells = n * n

        self.lines = []
        for r in range(n):
            for c in range(n):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    er, ec = r + dr * (self.k - 1), c + dc * (self.k - 1)
                    if 0 <= er < n and 0 <= ec < n:
                        self.lines.append(tuple((r + dr * t) * n + (c + dc * t)
                                                for t in range(self.k)))

        self.through = [[] for _ in range(self.cells)]      # lines passing through a cell
        for line in self.lines:
            for i in line:
                self.through[i].append(line)

        mid = (n - 1) / 2                                    # centre-first move ordering
        self.order = sorted(range(self.cells),
                            key=lambda i: abs(i // n - mid) + abs(i % n - mid))

        self.near = []                                       # 8-neighbourhood of each cell
        for i in range(self.cells):
            r, c = divmod(i, n)
            self.near.append([rr * n + cc
                              for rr in range(max(0, r - 1), min(n, r + 2))
                              for cc in range(max(0, c - 1), min(n, c + 2))
                              if (rr, cc) != (r, c)])


_RULES_CACHE = {}


def default_k(n):
    return 3 if n == 3 else 4


def get_rules(n, k=None):
    key = (n, k or default_k(n))
    if key not in _RULES_CACHE:
        _RULES_CACHE[key] = Rules(*key)
    return _RULES_CACHE[key]


# --------------------------------------------------------------------------
# Game logic
# --------------------------------------------------------------------------
def winning_line(board, rules):
    """The first complete line found (tuple of cell indices), or None."""
    for line in rules.lines:
        a = board[line[0]]
        if a != EMPTY and all(board[i] == a for i in line):
            return line
    return None


def winner(board, rules):
    line = winning_line(board, rules)
    return board[line[0]] if line else None


def wins_at(board, cell, rules):
    """Did the mark just placed at `cell` complete a line? (checks only lines through it)"""
    p = board[cell]
    for line in rules.through[cell]:
        if all(board[i] == p for i in line):
            return True
    return False


def empty_cells(board):
    return [i for i, v in enumerate(board) if v == EMPTY]


def other(p):
    return "O" if p == "X" else "X"


def winning_cells(board, mark, rules):
    """Empty cells where `mark` would win immediately."""
    cells = []
    for c in empty_cells(board):
        board[c] = mark
        if wins_at(board, c, rules):
            cells.append(c)
        board[c] = EMPTY
    return cells


def candidate_moves(board, rules):
    """Moves worth searching. On 3x3 that is every empty cell. On bigger boards we only
    look next to existing marks (far-away moves are almost never useful), which keeps
    the branching factor manageable. Centre-first ordering helps alpha-beta prune."""
    empties = [i for i in rules.order if board[i] == EMPTY]
    if rules.n == 3:
        return empties
    near = set()
    for i, v in enumerate(board):
        if v != EMPTY:
            near.update(rules.near[i])
    cand = [i for i in empties if i in near]
    return cand or empties[:1]


# --------------------------------------------------------------------------
# Heuristic evaluation (used when the depth limit cuts the search short)
# --------------------------------------------------------------------------
def heuristic(board, me, rules):
    """Score every line that is still winnable by only one side.
    1 mark = 1 point, 2 marks = 10 points, 3 marks = 100 ... Positive favours `me`."""
    score = 0
    for line in rules.lines:
        mine = theirs = 0
        for i in line:
            v = board[i]
            if v == me:
                mine += 1
            elif v != EMPTY:
                theirs += 1
        if mine and theirs:
            continue                      # dead line, nobody can win it
        if mine:
            score += 10 ** (mine - 1)
        elif theirs:
            score -= 10 ** (theirs - 1)
    return score


# --------------------------------------------------------------------------
# Game-tree search: recursive DFS minimax with optional alpha-beta pruning
# --------------------------------------------------------------------------
def search(board, player, me, depth, alpha, beta, prune, stats, rules, last):
    """`last` is the cell that was just played (by the opponent of `player`)."""
    stats["nodes"] += 1
    if wins_at(board, last, rules):
        return (WIN + depth) if board[last] == me else -(WIN + depth)   # sooner = better
    moves = candidate_moves(board, rules)
    if not moves:
        return 0                          # draw
    if depth == 0:
        return heuristic(board, me, rules)    # cut-off -> estimate

    maximizing = (player == me)
    best = -math.inf if maximizing else math.inf
    for m in moves:
        board[m] = player
        val = search(board, other(player), me, depth - 1, alpha, beta, prune, stats, rules, m)
        board[m] = EMPTY
        if maximizing:
            best = max(best, val)
            alpha = max(alpha, best)
        else:
            best = min(best, val)
            beta = min(beta, best)
        if prune and beta <= alpha:
            break                         # remaining siblings cannot matter
    return best


def score_moves(board, mark, depth, prune, rules, roots=None, stats=None):
    """Minimax value of each root move from `mark`'s point of view."""
    if stats is None:
        stats = {"nodes": 0}
    if roots is None:
        roots = [i for i in rules.order if board[i] == EMPTY]
    values = {}
    for m in roots:
        board[m] = mark
        values[m] = search(board, other(mark), mark, depth - 1,
                           -math.inf, math.inf, prune, stats, rules, m)
        board[m] = EMPTY
    return values


class Agent:
    """On 3x3, depth=9 plays perfectly; smaller depths (or bigger boards) rely on the heuristic."""

    def __init__(self, mark, depth=9, prune=True, rules=None):
        self.mark, self.depth, self.prune = mark, depth, prune
        self.rules = rules or get_rules(3)
        self.last_nodes = 0
        self.total_nodes = 0

    def choose(self, board):
        stats = {"nodes": 0}
        values = score_moves(board, self.mark, self.depth, self.prune, self.rules,
                             roots=candidate_moves(board, self.rules), stats=stats)
        best = max(values.values())
        best_moves = [m for m, v in values.items() if v == best]
        self.last_nodes = stats["nodes"]
        self.total_nodes += stats["nodes"]
        return random.choice(best_moves)  # random tie-break -> varied games


# --------------------------------------------------------------------------
# Coach chatbot: comments on the human's move
# --------------------------------------------------------------------------
WIN_MSGS = ["That's the winning move - congratulations, you beat me!",
            "Brilliant finish! You won fair and square."]
BLOCK_MSGS = ["Nice block! You spotted the threat.",
              "Great defence - you stopped a winning move.",
              "Sharp eyes! That block was necessary."]
FORK_MSGS = ["A double threat! Excellent - that is very hard to stop.",
             "Wow, a fork! Really clever play."]
THREAT_MSGS = ["Good move - you're one step from winning, so I have to respond.",
               "Ooh, that puts me under pressure. I like it!"]
BEST_MSGS = ["Excellent move - that's exactly what I'd play.",
             "Great choice! That's the best move here.",
             "Spot on! You're reading the board well.",
             "Very strong play."]
FORCED_MSGS = ["Superb! That gives you a forced win.",
               "That move is deadly - I can't stop it!"]
GOOD_MSGS = ["Solid move.",
             "Good move - keeps you in the game.",
             "Decent choice, nothing wrong with that."]
WEAK_MSGS = ["Hmm, there was a stronger option. Look for threats to make or block.",
             "Not bad, but I would have played elsewhere. Try to build a line or stop mine."]
MISSED_WIN_MSGS = ["You could have won right there - always check for a line you can complete!"]
MISSED_FORCED_MSGS = ["You had a forced win available - look again next time!"]
BLUNDER_MSGS = ["Careful - that gives the opponent a forced win!",
                "Uh oh, that opens the door for me. Check my threats before moving."]
DOOMED_MSGS = ["Tough position, but keep fighting - I might slip!"]
LAST_MSGS = ["Only one square was left - no choice there!"]


class Coach:
    """Rule-based commentator. It re-uses the minimax search to judge the human's move:
    it scores every legal move and compares the one you chose with the best one."""

    name = "Coach"

    def review(self, before, move, human, rules):
        """Returns (tag, text). tag is 'good' (praise), 'warn' or 'plain'."""
        opp = other(human)
        after = before[:]
        after[move] = human

        if wins_at(after, move, rules):
            return "good", random.choice(WIN_MSGS)

        empties = empty_cells(before)
        if len(empties) == 1:
            return "plain", random.choice(LAST_MSGS)

        if winning_cells(before, human, rules):
            return "warn", random.choice(MISSED_WIN_MSGS)
        if move in winning_cells(before, opp, rules):
            return "good", random.choice(BLOCK_MSGS)

        threats = winning_cells(after, human, rules)
        if len(threats) >= 2:
            return "good", random.choice(FORK_MSGS)

        values = score_moves(before, human, COACH_DEPTH[rules.n], True, rules)
        v, best = values[move], max(values.values())

        if v >= WIN // 2:
            return "good", random.choice(FORCED_MSGS)
        if v <= -WIN // 2:
            if best > -WIN // 2:
                return "warn", random.choice(BLUNDER_MSGS)
            return "plain", random.choice(DOOMED_MSGS)
        if best >= WIN // 2:
            return "warn", random.choice(MISSED_FORCED_MSGS)

        if v == best and best == min(values.values()):
            tier = "good"                 # every move is equal -> just say it's solid
        elif v == best:
            tier = "best"
        elif best - v <= 10:
            tier = "good"
        else:
            return "warn", random.choice(WEAK_MSGS)

        if len(threats) == 1:
            return "good", random.choice(THREAT_MSGS)
        return "good", random.choice(BEST_MSGS if tier == "best" else GOOD_MSGS)


# --------------------------------------------------------------------------
# Evaluation of the agent's effectiveness
# --------------------------------------------------------------------------
def random_player(mark):
    return lambda board: random.choice(empty_cells(board))


def play_game(first, second, rules=None):
    """first plays X, second plays O. Each is a callable(board) -> move index."""
    rules = rules or get_rules(3)
    board = [EMPTY] * rules.cells
    players = [("X", first), ("O", second)]
    turn = 0
    while True:
        mark, fn = players[turn % 2]
        board[fn(board)] = mark
        w = winner(board, rules)
        if w:
            return w
        if not empty_cells(board):
            return "draw"
        turn += 1


def match(make_agent, make_opponent, games=300, rules=None):
    """Agent plays half the games as X and half as O. Returns (W, D, L, avg_nodes)."""
    rules = rules or get_rules(3)
    w = d = l = 0
    nodes = 0
    for g in range(games):
        agent_mark = "X" if g % 2 == 0 else "O"
        agent = make_agent(agent_mark)
        opp = make_opponent(other(agent_mark))
        fa = agent.choose
        fo = opp.choose if hasattr(opp, "choose") else opp
        result = (play_game(fa, fo, rules) if agent_mark == "X"
                  else play_game(fo, fa, rules))
        nodes += agent.total_nodes
        if result == "draw":
            d += 1
        elif result == agent_mark:
            w += 1
        else:
            l += 1
    return w, d, l, nodes / games


def run_evaluation():
    random.seed(42)
    r3 = get_rules(3)
    print("=" * 62)
    print("1) Cost of searching the full tree from an empty 3x3 board")
    print("=" * 62)
    for prune in (False, True):
        a = Agent("X", depth=9, prune=prune, rules=r3)
        a.choose([EMPTY] * 9)
        print(f"  {'alpha-beta' if prune else 'plain minimax':14s}: "
              f"{a.last_nodes:>8,} nodes explored")

    print()
    print("=" * 62)
    print("2) Agent vs random opponent (300 games, agent plays X and O)")
    print("=" * 62)
    print(f"  {'depth':>5} | {'win':>4} {'draw':>5} {'loss':>5} | avg nodes/game")
    for depth in (1, 2, 3, 4, 9):
        w, d, l, n = match(lambda m: Agent(m, depth, True, r3), random_player, 300, r3)
        print(f"  {depth:>5} | {w:>4} {d:>5} {l:>5} | {n:>12,.0f}")

    print()
    print("=" * 62)
    print("3) Perfect agent vs perfect agent (should always draw)")
    print("=" * 62)
    results = {"X": 0, "O": 0, "draw": 0}
    for _ in range(50):
        results[play_game(Agent("X", rules=r3).choose, Agent("O", rules=r3).choose, r3)] += 1
    print(f"  X wins: {results['X']}, O wins: {results['O']}, draws: {results['draw']}")

    print()
    print("=" * 62)
    print("4) Larger boards: default-depth agent vs random (20 games each)")
    print("=" * 62)
    print(f"  {'board':>5} {'win-len':>7} {'depth':>5} | {'win':>4} {'draw':>5} {'loss':>5} | avg nodes/game")
    for n in (4, 5, 6):
        rules = get_rules(n)
        dp = DEFAULT_DEPTH[n]
        w, d, l, nd = match(lambda m: Agent(m, dp, True, rules), random_player, 20, rules)
        print(f"  {n}x{n:<3} {rules.k:>7} {dp:>5} | {w:>4} {d:>5} {l:>5} | {nd:>12,.0f}")


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
THEMES = {
    "light": dict(
        bg="#f4f6fb", fg="#1f2430", sub="#5c6478",
        cell="#ffffff", cell_active="#e8ecf7",
        btn="#5c7cfa", btn_fg="#ffffff", btn_active="#4263eb", shadow="#bac8ff",
        x="#1971c2", o="#e03131", win="#8ce99a",
        chat_bg="#ffffff", chat_fg="#1f2430", good="#2b8a3e", warn="#e67700",
        font="Comic Sans MS",
    ),
    "night": dict(
        bg="#1a1b26", fg="#e6e9ef", sub="#9aa5ce",
        cell="#24283b", cell_active="#343b58",
        btn="#7aa2f7", btn_fg="#1a1b26", btn_active="#5a85e6", shadow="#0f1017",
        x="#7dcfff", o="#f7768e", win="#2b6cb0",
        chat_bg="#16161e", chat_fg="#c0caf5", good="#9ece6a", warn="#e0af68",
        font="Comic Sans MS",
    ),
    "unfair": dict(
        bg="#140407", fg="#ff2a4b", sub="#ff7b00",
        cell="#22080d", cell_active="#3d0c16",
        btn="#d90429", btn_fg="#ffffff", btn_active="#ef233c", shadow="#59000f",
        x="#ffbe0b", o="#ff0054", win="#7209b7",
        chat_bg="#0c0204", chat_fg="#ffccd5", good="#ff9e00", warn="#ff0054",
        font="Segoe UI",
    ),
}
CELL_PX = {3: 100, 4: 86, 5: 74, 6: 66}
CELL_FONT = {3: 36, 4: 30, 5: 26, 6: 22}


def run_gui():
    import tkinter as tk

    root = tk.Tk()
    root.title("Tic-Tac-Toe AI")
    root.resizable(False, False)

    board = [EMPTY] * 9
    state = {
        "over": False, "busy": False, "job": None,
        "human": "X", "agent": "O", "rules": get_rules(3), "win_line": (),
        "overlay": None, "confetti_job": None,
    }
    coach = Coach()

    size_var = tk.IntVar(value=3)
    k_var = tk.IntVar(value=3)
    depth_var = tk.IntVar(value=DEFAULT_DEPTH[3])
    prune_var = tk.BooleanVar(value=True)
    night_var = tk.BooleanVar(value=False)
    unfair_var = tk.BooleanVar(value=False)
    status = tk.StringVar()
    info = tk.StringVar(value="Nodes explored by AI: -")
    rule_info = tk.StringVar()

    pixel = tk.PhotoImage(width=1, height=1)
    buttons = []
    themed = []

    def reg(widget, role):
        themed.append((widget, role))
        return widget

    def th():
        if unfair_var.get():
            return THEMES["unfair"]
        return THEMES["night" if night_var.get() else "light"]

    # ---------------- layout ----------------
    top = reg(tk.Frame(root), "frame")
    top.pack(fill="x", padx=14, pady=(10, 2))
    reg(tk.Label(top, text="Board:", font=("Comic Sans MS", 11, "bold")), "label").pack(side="left")
    for n in range(MIN_SIZE, MAX_SIZE + 1):
        reg(tk.Radiobutton(top, text=f"{n}x{n}", variable=size_var, value=n,
                           font=("Comic Sans MS", 10, "bold"),
                           command=lambda: [play_sound("click"), set_size(size_var.get())]), "check").pack(side="left", padx=2)
    reg(tk.Checkbutton(top, text="Night mode", variable=night_var,
                       font=("Comic Sans MS", 10, "bold"),
                       command=lambda: [play_sound("click"), apply_theme()]), "check").pack(side="right")
    reg(tk.Checkbutton(top, text="Unfair mode", variable=unfair_var,
                       font=("Comic Sans MS", 10, "bold"),
                       command=lambda: [play_sound("click"), apply_theme()]), "check").pack(side="right", padx=(0, 8))

    top2 = reg(tk.Frame(root), "frame")
    top2.pack(fill="x", padx=14, pady=(0, 4))
    reg(tk.Label(top2, text="In a row to win:", font=("Comic Sans MS", 11, "bold")), "label").pack(side="left")
    k_buttons = []
    for kk in range(3, MAX_SIZE + 1):
        rb = reg(tk.Radiobutton(top2, text=str(kk), variable=k_var, value=kk,
                                font=("Comic Sans MS", 10, "bold"),
                                command=lambda: [play_sound("click"), set_size(size_var.get(), k_var.get())]), "check")
        rb.pack(side="left", padx=2)
        k_buttons.append((kk, rb))

    body = reg(tk.Frame(root), "frame")
    body.pack(padx=14, pady=8)
    left = reg(tk.Frame(body), "frame")
    left.pack(side="left", anchor="n")
    right = reg(tk.Frame(body), "frame")
    right.pack(side="left", anchor="n", padx=(16, 0))

    grid = reg(tk.Frame(left), "frame")
    grid.pack(padx=6, pady=6)

    reg(tk.Label(left, textvariable=status, font=("Comic Sans MS", 15, "bold")), "title").pack(pady=(4, 0))
    reg(tk.Label(left, textvariable=rule_info, font=("Comic Sans MS", 11)), "sub").pack()
    reg(tk.Label(left, textvariable=info, font=("Comic Sans MS", 10)), "sub").pack()

    ctrl = reg(tk.Frame(left), "frame")
    ctrl.pack(pady=8)
    reg(tk.Label(ctrl, text="AI depth:", font=("Comic Sans MS", 11, "bold")), "label").grid(row=0, column=0)
    depth_scale = reg(tk.Scale(ctrl, from_=1, to=MAX_DEPTH[3], orient="horizontal",
                               variable=depth_var, length=130, font=("Comic Sans MS", 9)), "scale")
    depth_scale.grid(row=0, column=1, padx=4)
    prune_chk = reg(tk.Checkbutton(ctrl, text="Alpha-beta", variable=prune_var,
                                   font=("Comic Sans MS", 10, "bold"),
                                   command=lambda: play_sound("click")), "check")
    prune_chk.grid(row=0, column=2, padx=6)

    # New-game buttons with drop shadows
    btns = reg(tk.Frame(left), "frame")
    btns.pack(pady=(2, 6))

    def make_shadow_button(parent, text, cmd):
        shadow = reg(tk.Frame(parent), "shadow")
        shadow.pack(side="left", padx=8, pady=4)
        btn = reg(tk.Button(
            shadow, text=text, command=lambda: [play_sound("click"), cmd()],
            font=("Comic Sans MS", 11, "bold"), relief="flat", bd=0,
            padx=14, pady=7, cursor="hand2",
        ), "button")
        btn.pack(padx=(0, 4), pady=(0, 4))
        return btn

    make_shadow_button(btns, "New game (I go first)", lambda: new_game(True))
    make_shadow_button(btns, "New game (AI first)", lambda: new_game(False))

    reg(tk.Label(right, text="Coach chat", font=("Comic Sans MS", 13, "bold")), "title").pack(anchor="w", pady=(0, 4))
    chat_box = reg(tk.Frame(right), "frame")
    chat_box.pack()
    chat = reg(tk.Text(chat_box, width=34, height=20, wrap="word", state="disabled",
                       font=("Comic Sans MS", 10), padx=8, pady=8, relief="flat", bd=1,
                       highlightthickness=1), "text")
    scroll = tk.Scrollbar(chat_box, command=chat.yview)
    chat.config(yscrollcommand=scroll.set)
    chat.pack(side="left")
    scroll.pack(side="left", fill="y")

    # ---------------- helpers ----------------
    def clear_overlay():
        if state["confetti_job"] is not None:
            root.after_cancel(state["confetti_job"])
            state["confetti_job"] = None
        if state["overlay"] is not None:
            state["overlay"].destroy()
            state["overlay"] = None

    def show_end_overlay(outcome):
        """Float a scaled, justified arcade-style banner in the middle of the board
        (partially covering it) with animated confetti on win."""
        clear_overlay()
        n = state["rules"].n
        board_px = n * CELL_PX[n]
        w = max(270, int(board_px * 0.94))
        h = max(140, int(board_px * 0.54))

        bg_col = "#1a0b2e" if outcome == "lose" else ("#2b1200" if outcome == "win" else "#102027")
        border_col = "#ff1744" if outcome == "lose" else ("#ffb300" if outcome == "win" else "#4dd0e1")

        canvas = tk.Canvas(grid, width=w, height=h, bg=bg_col,
                           highlightthickness=3, highlightbackground=border_col)
        canvas.place(relx=0.5, rely=0.5, anchor="center")
        state["overlay"] = canvas

        font_family = "Segoe UI" if unfair_var.get() else "Comic Sans MS"

        def fit_font(text, max_h_ratio, max_w_ratio=0.86):
            # Start from the height-based size, then shrink until the text, measured
            # in real pixels (plus its outline), fits inside the box with a margin.
            import tkinter.font as tkfont
            size = max(11, int(h * max_h_ratio))
            avail = w * max_w_ratio - 8
            while size > 11:
                f = tkfont.Font(root=root, family=font_family, size=size, weight="bold")
                if f.measure(text) <= avail:
                    break
                size -= 1
            return size

        def draw_outlined_text(cx, cy, text, fsize, fg, outline):
            for dx, dy in ((-2, -2), (2, -2), (-2, 2), (2, 2), (0, -2), (0, 2), (-2, 0), (2, 0)):
                canvas.create_text(cx + dx, cy + dy, text=text,
                                   font=(font_family, fsize, "bold"), fill=outline, justify="center")
            canvas.create_text(cx, cy, text=text,
                               font=(font_family, fsize, "bold"), fill=fg, justify="center")

        if outcome == "win":
            main_size = fit_font("YOU WIN!", 0.32)
            draw_outlined_text(w // 2, h // 2, "YOU WIN!", main_size, "#ffd54f", "#3e1f00")

            # Animated confetti particles over the banner
            colors = ["#ff595e", "#ffca3a", "#8ac926", "#1982c4", "#6a4c93", "#ffffff"]
            particles = []
            for _ in range(42):
                px = random.randint(6, w - 10)
                py = random.randint(0, h)
                sz = random.randint(5, 9)
                vx = random.uniform(-1.5, 1.5)
                vy = random.uniform(2.0, 4.5)
                col = random.choice(colors)
                item = canvas.create_rectangle(px, py, px + sz, py + sz, fill=col, outline="")
                particles.append([item, px, py, sz, vx, vy])

            def animate_confetti():
                if state["overlay"] is not canvas:
                    return
                for p in particles:
                    p[1] += p[4]
                    p[2] += p[5]
                    if p[2] > h + 8:
                        p[1] = random.randint(6, w - 10)
                        p[2] = -8
                    canvas.coords(p[0], p[1], p[2], p[1] + p[3], p[2] + p[3])
                state["confetti_job"] = root.after(35, animate_confetti)

            animate_confetti()
        elif outcome == "lose":
            main_size = fit_font("YOU LOSE!", 0.27)
            sub_size = fit_font("better luck next time!", 0.12, 0.88)
            draw_outlined_text(w // 2, int(h * 0.36), "YOU LOSE!", main_size, "#ffffff", "#7b1fa2")
            draw_outlined_text(w // 2, int(h * 0.76), "better luck next time!", sub_size, "#ff8a80", "#311b92")
        else:
            main_size = fit_font("IT'S A DRAW!", 0.28)
            draw_outlined_text(w // 2, h // 2, "IT'S A DRAW!", main_size, "#80deea", "#00363a")

    def say(text, tag="plain"):
        chat.config(state="normal")
        chat.insert("end", f"{coach.name}: ", "name")
        chat.insert("end", text + "\n\n", tag)
        chat.see("end")
        chat.config(state="disabled")

    def refresh():
        t = th()
        for i, b in enumerate(buttons):
            v = board[i]
            b.config(text=v, bg=t["win"] if i in state["win_line"] else t["cell"],
                     activebackground=t["cell_active"],
                     fg={"X": t["x"], "O": t["o"]}.get(v, t["fg"]),
                     highlightbackground=t["bg"])

    def apply_theme():
        t = th()
        f = t["font"]
        root.config(bg=t["bg"])
        for w, role in themed:
            if role == "frame":
                w.config(bg=t["bg"])
            elif role == "shadow":
                w.config(bg=t["shadow"])
            elif role == "label":
                w.config(bg=t["bg"], fg=t["fg"], font=(f, 11, "bold"))
            elif role == "title":
                w.config(bg=t["bg"], fg=t["fg"], font=(f, 14, "bold"))
            elif role == "sub":
                w.config(bg=t["bg"], fg=t["sub"], font=(f, 10))
            elif role == "button":
                w.config(bg=t["btn"], fg=t["btn_fg"], activebackground=t["btn_active"],
                         activeforeground=t["btn_fg"], highlightbackground=t["bg"],
                         font=(f, 11, "bold"))
            elif role == "check":
                w.config(bg=t["bg"], fg=t["fg"], activebackground=t["bg"],
                         activeforeground=t["fg"], selectcolor=t["cell"],
                         disabledforeground=t["sub"], highlightbackground=t["bg"],
                         font=(f, 10, "bold"))
            elif role == "scale":
                w.config(bg=t["bg"], fg=t["fg"], troughcolor=t["cell"],
                         activebackground=t["btn"], highlightbackground=t["bg"],
                         font=(f, 9))
            elif role == "text":
                w.config(bg=t["chat_bg"], fg=t["chat_fg"], insertbackground=t["fg"],
                         highlightbackground=t["bg"], highlightcolor=t["bg"],
                         font=(f, 10))
                w.tag_config("name", foreground=t["sub"], font=(f, 10, "bold"))
                w.tag_config("plain", foreground=t["chat_fg"])
                w.tag_config("good", foreground=t["good"])
                w.tag_config("warn", foreground=t["warn"])
        refresh()

    def build_grid():
        clear_overlay()
        for w in grid.winfo_children():
            w.destroy()
        buttons.clear()
        n = state["rules"].n
        f = th()["font"]
        for i in range(n * n):
            b = tk.Button(grid, image=pixel, text=EMPTY, compound="center",
                          width=CELL_PX[n], height=CELL_PX[n],
                          font=(f, CELL_FONT[n], "bold"),
                          relief="raised", bd=2, cursor="hand2",
                          command=lambda i=i: click(i))
            b.grid(row=i // n, column=i % n, padx=1, pady=1)
            buttons.append(b)

    def expand_board_unfair():
        """Unfair mode: expand board from n to n+1 while keeping win length k unchanged."""
        old_rules = state["rules"]
        old_n, k = old_rules.n, old_rules.k
        if old_n >= MAX_SIZE:
            return False
        new_n = old_n + 1
        new_board = [EMPTY] * (new_n * new_n)
        for r in range(old_n):
            for c in range(old_n):
                new_board[r * new_n + c] = board[r * old_n + c]
        state["rules"] = get_rules(new_n, k)
        size_var.set(new_n)
        k_var.set(k)
        for kk, rb in k_buttons:
            rb.config(state="normal" if kk <= new_n else "disabled")
        board[:] = new_board
        build_grid()
        depth_scale.config(to=MAX_DEPTH[new_n])
        depth_var.set(DEFAULT_DEPTH[new_n])
        prune_var.set(True)
        prune_chk.config(state="disabled")
        rule_info.set(f"{new_n}x{new_n} board - get {k} in a row to win")
        refresh()
        say(f"UNFAIR MODE! Board expanded to {new_n}x{new_n} (still {k} in a row)!", "warn")
        return True

    def finish():
        line = winning_line(board, state["rules"])
        w = board[line[0]] if line else None
        if w:
            state["win_line"] = line
            refresh()
            if w == state["human"]:
                status.set("You win!")
                play_sound("win")
                show_end_overlay("win")
            else:
                status.set("AI wins!")
                play_sound("lose")
                show_end_overlay("lose")
                say("Good game! I got that one - want a rematch?")
        elif not empty_cells(board):
            status.set("Draw!")
            show_end_overlay("draw")
            say("A draw - well played! Try a different board size or a higher AI depth.")
        else:
            return False
        state["over"] = True
        state["busy"] = False
        return True

    def ai_move():
        state["job"] = None
        if state["over"]:
            return
        rules = state["rules"]
        # Unfair mode: if AI is losing (human has immediate threats), expand the board
        if unfair_var.get() and rules.n < MAX_SIZE:
            if winning_cells(board, state["human"], rules):
                expand_board_unfair()
                rules = state["rules"]

        agent = Agent(state["agent"], depth_var.get(), prune_var.get(), rules)
        t0 = time.perf_counter()
        board[agent.choose(board)] = state["agent"]
        info.set(f"Nodes explored by AI: {agent.last_nodes:,}  ({time.perf_counter() - t0:.2f}s)")
        refresh()
        state["busy"] = False
        if not finish():
            status.set(f"Your move (you are {state['human']})")
            if winning_cells(board, state["agent"], rules):
                say("Careful - the AI is threatening to win on its next move!", "warn")

    def click(i):
        if state["over"] or state["busy"] or board[i] != EMPTY:
            return
        play_sound("click")
        rules, human = state["rules"], state["human"]
        before = board[:]
        board[i] = human
        state["busy"] = True
        refresh()
        root.update_idletasks()
        tag, text = coach.review(before, i, human, rules)
        say(text, tag)
        if not finish():
            status.set("AI thinking...")
            state["job"] = root.after(250, ai_move)

    def new_game(human_first=True):
        if state["job"] is not None:
            root.after_cancel(state["job"])
            state["job"] = None
        clear_overlay()
        rules = state["rules"]
        board[:] = [EMPTY] * rules.cells
        state["over"] = False
        state["human"] = "X" if human_first else "O"
        state["agent"] = other(state["human"])
        state["busy"] = not human_first
        state["win_line"] = ()
        rule_info.set(f"{rules.n}x{rules.n} board - get {rules.k} in a row to win")
        info.set("Nodes explored by AI: -")
        refresh()
        if human_first:
            status.set("Your move (you are X)")
            say(f"New {rules.n}x{rules.n} game. You are X and move first - good luck!")
        else:
            status.set("AI thinking...")
            say(f"New {rules.n}x{rules.n} game. The AI opens; you are O.")
            state["job"] = root.after(250, ai_move)

    def set_size(n, k=None):
        state["rules"] = get_rules(n, k)
        k_var.set(state["rules"].k)
        for kk, rb in k_buttons:
            rb.config(state="normal" if kk <= n else "disabled")
        board[:] = [EMPTY] * (n * n)
        build_grid()
        depth_scale.config(to=MAX_DEPTH[n])
        depth_var.set(DEFAULT_DEPTH[n])
        if n == 3:
            prune_chk.config(state="normal")
        else:                                  # plain minimax is far too slow on big boards
            prune_var.set(True)
            prune_chk.config(state="disabled")
        new_game(True)

    # ---------------- start ----------------
    build_grid()
    apply_theme()
    say("Hi, I'm your Coach! I'll cheer when you play well and warn you when you slip.", "good")
    new_game(True)
    root.mainloop()


if __name__ == "__main__":
    if "--eval" in sys.argv:
        run_evaluation()
    else:
        run_gui()
