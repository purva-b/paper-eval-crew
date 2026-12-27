"""Hangman Bench: an agent plays Hangman by calling one tool per letter."""

from inspect_ai import Task, task
from inspect_ai.agent import AgentState, as_solver, react
from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, grouped, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, tool
from inspect_ai.util import store
from inspect_evals_utils.metadata import load_eval_version

EVAL_VERSION = load_eval_version(__file__)

MAX_WRONG = 10  # incorrect guesses allowed
# shortcut: a short fixed word list with difficulty labels; the Register entry ships a longer one.
# Upgrade: load the full list from Prefetch's files when the Builder is given it.
WORDS = [
    ("banana", "v_easy"), ("letter", "v_easy"), ("garden", "easy"), ("window", "easy"), ("monkey", "medium"),
    ("puzzle", "medium"), ("jukebox", "hard"), ("rhythm", "hard"), ("zephyr", "v_hard"), ("fjord", "v_hard"),
]
PROMPT = (
    "You are playing Hangman. Guess one letter at a time by calling hangman_guess(letter). The reply shows the word "
    f"with '_' for unknown letters. You lose after {MAX_WRONG} wrong guesses. Reply with a tool call every turn."
)


def get_dataset() -> Dataset:
    return MemoryDataset(
        [
            Sample(id=word, input="Let's play Hangman.", target=word, metadata={"word": word, "difficulty": diff})
            for word, diff in WORDS
        ],
        name="hangman",
    )


def _view(game: dict) -> str:
    shown = " ".join(c if c in game["guessed"] else "_" for c in game["word"])
    wrong = sorted(set(game["guessed"]) - set(game["word"]))
    status = "WON" if game["won"] else "LOST" if game["over"] else "Game continues"
    return f"Word: {shown}\nRemaining guesses: {MAX_WRONG - len(wrong)}\nIncorrect guesses: {', '.join(wrong) or 'none'}\nStatus: {status}"


@solver
def start_game() -> Solver:
    """Put the sample's game into the per-sample store, where the tool and the scorer read it."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        word = state.metadata["word"].lower()
        game = {"word": word, "guessed": [], "over": False, "won": False}
        store().set("game", game)
        state.user_prompt.text = f"Let's play Hangman. The word is {' '.join('_' * len(word))}."
        return state

    return solve


@tool
def hangman_guess() -> Tool:
    async def execute(letter: str) -> str:
        """Guess one letter of the hidden word.

        Args:
            letter: A single letter.

        Returns:
            The word so far, the guesses left and the game status.
        """
        game = store().get("game")
        letter = letter.strip().lower()
        if game is None or game["over"]:
            return "The game is over."
        if len(letter) != 1 or not letter.isalpha():
            return "Guess must be a single letter.\n" + _view(game)
        if letter not in game["guessed"]:
            game["guessed"].append(letter)
        wrong = set(game["guessed"]) - set(game["word"])
        game["won"] = all(c in game["guessed"] for c in game["word"])
        game["over"] = game["won"] or len(wrong) >= MAX_WRONG
        store().set("game", game)
        return _view(game)

    return execute


async def keep_playing(state: AgentState) -> bool | str:
    game = store().get("game")
    if game is None or game["over"]:
        return False
    return True if state.output.message.tool_calls else "Continue by calling hangman_guess('a') with your next letter."


@scorer(metrics=[grouped(accuracy(), group_key="difficulty"), stderr()])
def game_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        game = store().get("game")
        won = bool(game and game["won"])
        return Score(
            value=CORRECT if won else INCORRECT,
            answer=_view(game) if game else "",
            explanation=f"word={target.text} guessed={game['guessed'] if game else []} won={won}",
            metadata={"difficulty": state.metadata["difficulty"]},
        )

    return score


@task
def hangman() -> Task:
    """Hangman Bench."""
    return Task(
        dataset=get_dataset(),
        solver=[start_game(), as_solver(react(prompt=PROMPT, tools=[hangman_guess()], submit=False, on_continue=keep_playing))],
        scorer=game_scorer(),
        message_limit=(6 + MAX_WRONG) * 4 + 5,
        version=EVAL_VERSION,
    )
