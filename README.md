# Intelligent Tic-Tac-Toe Game Agent

An AI game agent for Tic-Tac-Toe on boards from 3x3 up to 6x6 (win length 3 up to the board size).

**Techniques:** game-tree search (DFS), minimax with alpha-beta pruning, heuristic evaluation.

**Features:** Coach chatbot that praises good moves and warns about bad ones, Night mode,
Unfair mode (the AI expands the board when you threaten to win), adjustable AI depth,
and an evaluation script comparing the agent against random play.

## Live demo
(https://tictactoe-ai-agent.streamlit.app/)

## Project files
| File | Purpose |
|------|---------|
| `tictactoe_agent.py` | Game engine (rules, minimax + alpha-beta, heuristic, Coach) and the desktop (Tkinter) GUI |
| `app.py` | Streamlit web interface (uses the same engine) - this is what is deployed online |
| `tictactoe_project.ipynb` | Jupyter Notebook that runs the game and the evaluation |
| `requirements.txt` | Python dependencies for the web app |

## Run it yourself
Web version:
```
pip install -r requirements.txt
streamlit run app.py
```
Desktop version (Tkinter window) or evaluation:
```
python tictactoe_agent.py
python tictactoe_agent.py --eval
```
In Jupyter: open `tictactoe_project.ipynb` and run the cells.

## Group members
- Sheza Shaheen 
- Aliza Tariq
- Aisha Kazmi
