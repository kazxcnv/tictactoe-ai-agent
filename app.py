"""
Streamlit web version of the Intelligent Tic-Tac-Toe Game Agent.

The game engine (rules, minimax + alpha-beta search, heuristic, Coach chatbot)
is imported unchanged from tictactoe_agent.py. This file only provides the web
interface, so the same AI that runs in the Jupyter/Tkinter version runs online.

Run locally:   streamlit run app.py
"""
import html
import time

import streamlit as st

from tictactoe_agent import (
    CELL_FONT, CELL_PX, DEFAULT_DEPTH, EMPTY, MAX_DEPTH, MAX_SIZE, MIN_SIZE, THEMES,
    Agent, Coach, default_k, empty_cells, get_rules, other, winning_cells, winning_line,
)

st.set_page_config(page_title="Tic-Tac-Toe AI", page_icon="\u274c", layout="wide")

ss = st.session_state
coach = Coach()


# --------------------------------------------------------------------------
# Game state helpers (mirror the behaviour of the desktop GUI)
# --------------------------------------------------------------------------
def say(text, tag="plain"):
    ss.chat.append((tag, text))


def new_game(human_first=True):
    rules = get_rules(ss.n, ss.k)
    ss.board = [EMPTY] * rules.cells
    ss.over = False
    ss.outcome = None
    ss.win_line = ()
    ss.human = "X" if human_first else "O"
    ss.agent = other(ss.human)
    ss.info = "Nodes explored by AI: -"
    if human_first:
        say(f"New {rules.n}x{rules.n} game. You are X and move first - good luck!")
    else:
        say(f"New {rules.n}x{rules.n} game. The AI opens; you are O.")
        ai_move()


def set_size(n, k=None):
    rules = get_rules(n, k)
    ss.n, ss.k = rules.n, rules.k
    ss.size_sel, ss.k_sel = rules.n, rules.k
    new_game(True)


def on_size_change():
    set_size(ss.size_sel)


def on_k_change():
    set_size(ss.n, ss.k_sel)


def expand_board_unfair():
    """Unfair mode: expand the board from n to n+1 while keeping the win length k."""
    old_n, k = ss.n, ss.k
    if old_n >= MAX_SIZE:
        return False
    new_n = old_n + 1
    new_board = [EMPTY] * (new_n * new_n)
    for r in range(old_n):
        for c in range(old_n):
            new_board[r * new_n + c] = ss.board[r * old_n + c]
    ss.n = new_n
    ss.size_sel, ss.k_sel = new_n, k
    ss.board = new_board
    ss.win_line = ()
    say(f"UNFAIR MODE! Board expanded to {new_n}x{new_n} (still {k} in a row)!", "warn")
    return True


def finish():
    rules = get_rules(ss.n, ss.k)
    line = winning_line(ss.board, rules)
    w = ss.board[line[0]] if line else None
    if w:
        ss.win_line = line
        if w == ss.human:
            ss.outcome = "win"
            ss.celebrate = True
        else:
            ss.outcome = "lose"
            say("Good game! I got that one - want a rematch?")
    elif not empty_cells(ss.board):
        ss.outcome = "draw"
        say("A draw - well played! Try a different board size or a higher AI depth.")
    else:
        return False
    ss.over = True
    return True


def ai_move():
    rules = get_rules(ss.n, ss.k)
    # Unfair mode: if the AI is losing (human has an immediate threat), expand the board
    if ss.unfair and rules.n < MAX_SIZE and winning_cells(ss.board, ss.human, rules):
        expand_board_unfair()
        rules = get_rules(ss.n, ss.k)

    depth = ss.get(f"depth_{rules.n}", DEFAULT_DEPTH[rules.n])
    prune = True if rules.n > 3 else ss.get(f"prune_{rules.n}", True)
    agent = Agent(ss.agent, depth, prune, rules)
    t0 = time.perf_counter()
    ss.board[agent.choose(ss.board)] = ss.agent
    ss.info = f"Nodes explored by AI: {agent.last_nodes:,}  ({time.perf_counter() - t0:.2f}s)"
    if not finish():
        if winning_cells(ss.board, ss.agent, rules):
            say("Careful - the AI is threatening to win on its next move!", "warn")


def on_cell_click(i):
    if ss.over or ss.board[i] != EMPTY:
        return
    rules = get_rules(ss.n, ss.k)
    before = ss.board[:]
    ss.board[i] = ss.human
    tag, text = coach.review(before, i, ss.human, rules)
    say(text, tag)
    if not finish():
        ai_move()


def init_state():
    if "board" in ss:
        return
    ss.update(
        n=3, k=3, size_sel=3, k_sel=3, night=False, unfair=False,
        board=[EMPTY] * 9, human="X", agent="O", over=False, outcome=None,
        win_line=(), chat=[], info="Nodes explored by AI: -", celebrate=False,
    )
    say("Hi, I'm your Coach! I'll cheer when you play well and warn you when you slip.", "good")
    new_game(True)


# --------------------------------------------------------------------------
# Look and feel (same palettes as the desktop GUI)
# --------------------------------------------------------------------------
CSS = """
<style>
.stApp, [data-testid="stSidebar"], [data-testid="stHeader"] { background: @BG@ !important; }
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp li,
[data-testid="stSidebar"] *, [data-testid="stMarkdownContainer"] * {
    color: @FG@; font-family: @FONT@;
}
.stApp .sub { color: @SUB@ !important; text-align: center; margin: 0; }
.stApp .status { text-align: center; font-size: 1.6rem; font-weight: 800; margin: 6px 0 0 0; }

/* generic buttons (New game ...) */
.stApp .stButton button { background: @BTN@; border: none; border-radius: 10px;
    font-weight: 700; box-shadow: 3px 3px 0 @SHADOW@; }
.stApp .stButton button, .stApp .stButton button p { color: @BTNFG@ !important; }
.stApp .stButton button:hover:not(:disabled) { background: @BTNACT@; }

/* the board */
.st-key-board { max-width: @BOARDW@px; }
.st-key-board [data-testid="stHorizontalBlock"] { gap: 4px !important; flex-wrap: nowrap !important; }
.st-key-board [data-testid="stColumn"], .st-key-board [data-testid="column"] {
    min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }
.st-key-board [data-testid="stElementContainer"], .st-key-board .stButton { width: 100% !important; }
.st-key-board .stButton button { width: 100% !important; height: @CELLPX@px; background: @CELL@;
    border: 1px solid @SUB@; border-radius: 6px; box-shadow: none; padding: 0; }
.st-key-board .stButton button:hover:not(:disabled) { background: @CELLACT@; }
.st-key-board .stButton button:disabled { opacity: 1 !important; }
.st-key-board .stButton button p { font-size: @FS@px !important; font-weight: 800; line-height: 1; }
/* placed cells are disabled buttons: keep the cell colour instead of Streamlit's grey */
.stApp .st-key-board .stButton button:disabled { background: @CELL@ !important; opacity: 1 !important; }
/* X / O colours (selectors are more specific than the generic button text rule above) */
.stApp .st-key-board [class*="st-key-cx_"] button p, .stApp .st-key-board [class*="st-key-cwx_"] button p,
.stApp .st-key-board [class*="st-key-cx_"] button:disabled p, .stApp .st-key-board [class*="st-key-cwx_"] button:disabled p { color: @X@ !important; }
.stApp .st-key-board [class*="st-key-co_"] button p, .stApp .st-key-board [class*="st-key-cwo_"] button p,
.stApp .st-key-board [class*="st-key-co_"] button:disabled p, .stApp .st-key-board [class*="st-key-cwo_"] button:disabled p { color: @O@ !important; }
/* winning line highlight */
.stApp .st-key-board [class*="st-key-cwx_"] button, .stApp .st-key-board [class*="st-key-cwo_"] button,
.stApp .st-key-board [class*="st-key-cwx_"] button:disabled, .stApp .st-key-board [class*="st-key-cwo_"] button:disabled { background: @WIN@ !important; }

/* coach chat */
.st-key-chat { background: @CHATBG@; border-radius: 8px; }
.chatmsg { margin: 0 0 12px 0; }
.chatmsg .who { font-weight: 800; color: @SUB@ !important; }

/* end-of-game banner */
.banner { text-align: center; padding: 14px 10px; border-radius: 12px; margin-bottom: 10px; }
.banner .big { font-size: clamp(30px, 6vw, 56px); font-weight: 900; line-height: 1.15; letter-spacing: 1px; }
.banner .small { font-size: clamp(14px, 2.4vw, 22px); font-weight: 700; }
.stApp .banner.b-win .big { color: #ffd54f !important; }
.stApp .banner.b-lose .big { color: #ffffff !important; }
.stApp .banner.b-draw .big { color: #80deea !important; }
.stApp .banner .small { color: #ff8a80 !important; }

/* unselected radios / unchecked boxes: use the theme's cell colour, not Streamlit's dark base */
.stApp [data-testid="stCheckbox"] label:not([data-selected="true"]) > div:first-of-type {
    background: @CELL@ !important; border: 1px solid @SUB@ !important; }
.stApp [data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child {
    background: @CELL@ !important; border: 1px solid @SUB@ !important; }
.stApp [data-testid="stTooltipIcon"] * { color: @SUB@ !important; }
[data-testid="stTooltipIcon"] svg { color: @SUB@ !important; fill: @SUB@ !important; }

/* tooltip popups (the ? icons): they open in a layer outside .stApp, so Streamlit's own
   light/dark colours could clash with the app's day/night colours. Force both to the app theme. */
[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] > div,
[data-baseweb="tooltip"], [data-baseweb="tooltip"] > div,
[role="tooltip"], [role="tooltip"] > div {
    background: @CELL@ !important; background-color: @CELL@ !important;
    color: @FG@ !important; border-radius: 8px; }
[data-testid="stTooltipContent"], [role="tooltip"] { border: 1px solid @SUB@ !important; }
[data-testid="stTooltipContent"] *, [data-baseweb="tooltip"] *, [role="tooltip"] * {
    color: @FG@ !important; background: transparent !important; font-family: @FONT@; }
</style>
"""

BANNERS = {
    #          big text        small text               bg         border     text       outline
    "win":  ("YOU WIN!",      "",                      "#2b1200", "#ffb300", "#ffd54f", "#3e1f00"),
    "lose": ("YOU LOSE!",     "better luck next time!", "#1a0b2e", "#ff1744", "#ffffff", "#7b1fa2"),
    "draw": ("IT'S A DRAW!",  "",                      "#102027", "#4dd0e1", "#80deea", "#00363a"),
}


def current_theme():
    if ss.unfair:
        return THEMES["unfair"], '"Segoe UI", "Helvetica Neue", Arial, sans-serif'
    comic = '"Comic Sans MS", "Comic Neue", "Chalkboard SE", cursive'
    return THEMES["night" if ss.night else "light"], comic


def inject_css(t, font):
    n = ss.n
    tokens = {
        "@BG@": t["bg"], "@FG@": t["fg"], "@SUB@": t["sub"], "@FONT@": font,
        "@BTN@": t["btn"], "@BTNFG@": t["btn_fg"], "@BTNACT@": t["btn_active"],
        "@SHADOW@": t["shadow"], "@CELL@": t["cell"], "@CELLACT@": t["cell_active"],
        "@X@": t["x"], "@O@": t["o"], "@WIN@": t["win"], "@CHATBG@": t["chat_bg"],
        "@CELLPX@": str(CELL_PX[n]), "@FS@": str(int(CELL_FONT[n] * 1.45)),
        "@BOARDW@": str(n * (CELL_PX[n] + 8)),
    }
    css = CSS
    for k, v in tokens.items():
        css = css.replace(k, v)
    st.markdown(css, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
init_state()
theme, font = current_theme()
inject_css(theme, font)
n = ss.n

# ---- sidebar: settings -----------------------------------------------------
with st.sidebar:
    st.header("Settings")
    st.radio("Board size", list(range(MIN_SIZE, MAX_SIZE + 1)), key="size_sel", horizontal=True,
             format_func=lambda v: f"{v}x{v}", on_change=on_size_change)
    st.radio("In a row to win", list(range(3, n + 1)), key="k_sel", horizontal=True,
             on_change=on_k_change)
    st.slider("AI depth", 1, MAX_DEPTH[n], DEFAULT_DEPTH[n], key=f"depth_{n}")
    st.checkbox("Alpha-beta pruning", value=True, disabled=(n > 3), key=f"prune_{n}",
                help="Always on for boards bigger than 3x3 (plain minimax is far too slow).")
    st.checkbox("Night mode", key="night")
    st.checkbox("Unfair mode", key="unfair",
                help="If you threaten to win, the AI expands the board (up to 6x6).")
    st.button("New game (I go first)", on_click=new_game, args=(True,))
    st.button("New game (AI first)", on_click=new_game, args=(False,))

st.title("Tic-Tac-Toe AI")
left, right = st.columns([3, 2], gap="large")

# ---- left: banner, status, board ---------------------------------------------
with left:
    if ss.outcome:
        big, small, bg, border, fg, outline = BANNERS[ss.outcome]
        shadow = f"2px 2px 0 {outline}, -2px -2px 0 {outline}, 2px -2px 0 {outline}, -2px 2px 0 {outline}"
        st.markdown(
            f'<div class="banner b-{ss.outcome}" style="background:{bg};border:3px solid {border};">'
            f'<div class="big" style="text-shadow:{shadow};">{big}</div>'
            + (f'<div class="small">{small}</div>' if small else "")
            + "</div>", unsafe_allow_html=True)

    status = {"win": "You win!", "lose": "AI wins!", "draw": "Draw!"}.get(
        ss.outcome, f"Your move (you are {ss.human})")
    rules = get_rules(ss.n, ss.k)
    st.markdown(
        f'<p class="status">{status}</p>'
        f'<p class="sub">{rules.n}x{rules.n} board - get {rules.k} in a row to win</p>'
        f'<p class="sub">{ss.info}</p>', unsafe_allow_html=True)

    with st.container(key="board"):
        for r in range(n):
            cols = st.columns(n)
            for c in range(n):
                i = r * n + c
                v = ss.board[i]
                kind = ("w" if i in ss.win_line else "") + {"X": "x", "O": "o"}.get(v, "e")
                cols[c].button(v if v != EMPTY else "\u00a0", key=f"c{kind}_{i}",
                               disabled=(ss.over or v != EMPTY),
                               on_click=on_cell_click, args=(i,))

# ---- right: coach chat -------------------------------------------------------
with right:
    st.subheader("Coach chat")
    with st.container(height=480, key="chat"):
        colour = {"good": theme["good"], "warn": theme["warn"], "plain": theme["chat_fg"]}
        for tag, text in reversed(ss.chat):          # newest message on top
            st.markdown(
                f'<p class="chatmsg"><span class="who">Coach:</span> '
                f'<span style="color:{colour[tag]} !important;">{html.escape(text)}</span></p>',
                unsafe_allow_html=True)

if ss.celebrate:
    ss.celebrate = False
    st.balloons()
