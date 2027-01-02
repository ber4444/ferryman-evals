"""
Build a chess test set from real Lichess positions, with answers from Stockfish.

This makes a draft for a person to review. Nothing should be scored against it
in public until someone has checked it and run the `freeze` step.

    # 1. The first 16 MiB of one month of rated games. Lichess publishes them as CC0.
    curl -r 0-16777215 -o games.pgn.zst \\
      https://database.lichess.org/standard/lichess_db_standard_rated_2026-12.pgn.zst

    # 2. Sample positions and compute answers. Needs `stockfish` and `zstd`.
    python pipeline/curate_chess.py draft --games games.pgn.zst

    # 3. Read chess_curated.draft.md, then freeze, naming any question to leave out.
    python pipeline/curate_chess.py freeze --reject lichess_move_1a2b3c4d5e

The draft is the same every time for the same games file, seed, engine and
depth. The script refuses a different games file or engine version, because
either would quietly give a different set.

How questions are chosen:

  * One position per game, so no two questions come from the same game.
  * Equal numbers from each game phase, rating band and kind of position.
  * Only questions with one clear answer. For "find the best move", the second
    best move must be at least an inaccuracy by Lichess's own definition. For
    "who is winning", the score must sit well inside one of the five bands. In
    both, a shallower look by the engine must already agree.

No player names or game links are kept: the set tests models, not people.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import chess
import chess.engine
import chess.pgn

GAMES_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-12.pgn.zst"
GAMES_SHA256 = "6dbfd6920faae5627ad24a61f4a14caa73485ed8ea9b25efb7b3153ed5e6a5ef"
ENGINE_NAME = "Stockfish 19"
DEPTH = 20
# The answer must already hold this many plies earlier in the same search.
STABLE_FROM_DEPTH = DEPTH - 4
QUICK_DEPTH = 10  # only to skip positions that are not worth a full analysis
HASH_MB = 64
SEED = 20261201

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "eval_harness" / "golden"
DRAFT_PATH = GOLDEN_DIR / "chess_curated.draft.json"
FROZEN_PATH = GOLDEN_DIR / "chess_curated.json"

PHASES = ("opening", "middlegame", "endgame")
RATING_BANDS = ("under-1200", "1200-1599", "1600-1999", "2000-plus")
MOVE_TYPES = ("tactical", "quiet")
EVAL_BANDS = (-400, -200, 0, 200, 400)
BAND_NAMES = {-400: "losing", -200: "worse", 0: "equal", 200: "better", 400: "winning"}
MOVES_PER_CELL = 5  # 3 phases x 4 ratings x 2 types x 5 = 120
EVALS_PER_CELL = 2  # 3 phases x 4 ratings x 5 bands x 2 = 120

# The same wording as the ChessQA questions, which the skill's prompt expects.
MOVE_QUESTION = "Find the best move for the side to move."
EVAL_QUESTION = "Estimate the Stockfish evaluation (centipawns, White's perspective)."

MAX_RATING_GAP = 200
MIN_LEGAL_MOVES = 5
FIRST_PLY = 8  # earlier positions are mostly the same few openings

# Lichess's own thresholds, on a winning-chances scale from -1 to 1:
# https://github.com/lichess-org/lila/blob/master/modules/tree/src/main/Advice.scala
INACCURACY, MISTAKE, BLUNDER = 0.1, 0.2, 0.3


@dataclass(frozen=True)
class Position:
    """One position from a real game, and the move that was played there."""

    fen: str
    played: str
    rating: int
    phase: str

    @property
    def rating_band(self) -> str:
        return rating_band(self.rating)


@dataclass(frozen=True)
class Line:
    """One move the engine considered, scored for the side to move."""

    move: str
    chances: float
    cp: int | None  # None when the engine sees a forced mate
    text: str


@dataclass(frozen=True)
class Analysis:
    best: Line
    second: Line
    earlier_best: str
    earlier_cp: int | None


# --- describing a position --------------------------------------------------


def rating_band(rating: int) -> str:
    return RATING_BANDS[sum(rating >= floor for floor in (1200, 1600, 2000))]


def phase(board: chess.Board) -> str:
    """Endgame: at most six pieces besides kings and pawns, as Lichess counts it.
    Opening: the first ten moves, as the harness's own move tags count it."""
    pieces = chess.popcount(board.occupied & ~board.pawns & ~board.kings)
    if pieces <= 6:
        return "endgame"
    return "opening" if board.fullmove_number <= 10 else "middlegame"


def move_type(fen: str, uci: str) -> str:
    """Tactical: the move captures, gives check or promotes."""
    board, move = chess.Board(fen), chess.Move.from_uci(uci)
    forcing = board.is_capture(move) or board.gives_check(move) or move.promotion
    return "tactical" if forcing else "quiet"


def winning_chances(cp: int) -> float:
    """Lichess's conversion of centipawns to a -1..1 scale."""
    capped = max(-1000, min(1000, cp))
    return 2 / (1 + math.exp(-0.00368208 * capped)) - 1


def move_quality(loss: float) -> str:
    """Lichess defines no level between "best" and "inaccuracy"; "good" is ours."""
    for floor, name in ((BLUNDER, "blunder"), (MISTAKE, "mistake"), (INACCURACY, "inaccuracy")):
        if loss >= floor:
            return name
    return "good"


def eval_band(white_cp: int) -> int | None:
    """The band a score clearly belongs to, or None if it is near a border."""
    if 350 <= abs(white_cp) <= 1000:
        return 400 if white_cp > 0 else -400
    return next((b for b in (-200, 0, 200) if abs(white_cp - b) <= 50), None)


def nearest_band(white_cp: int) -> int:
    return min(EVAL_BANDS, key=lambda band: abs(white_cp - band))


# --- which questions a position can be used for -----------------------------


def clear_best_move(a: Analysis) -> bool:
    return a.best.chances - a.second.chances >= INACCURACY and a.earlier_best == a.best.move


def clear_band(fen: str, a: Analysis) -> int | None:
    if a.best.cp is None or a.earlier_cp is None:
        return None
    sign = 1 if chess.Board(fen).turn == chess.WHITE else -1
    band = eval_band(sign * a.best.cp)
    return band if band is not None and nearest_band(sign * a.earlier_cp) == band else None


# --- reading games ----------------------------------------------------------


def read_games(path: Path) -> Iterator[str]:
    """Games from a .pgn.zst that may be cut off part way, without the last one."""
    done = subprocess.run(["zstd", "-dcq", str(path)], capture_output=True, check=False)
    games = done.stdout.decode("utf-8", errors="replace").split("\n\n[Event ")
    if len(games) < 2:
        raise SystemExit(f"no games in {path}: {done.stderr.decode().strip()}")
    yield games[0]
    yield from ("[Event " + g for g in games[1:-1])


_HEADER = re.compile(r'^\[(\w+) "([^"]*)"\]', re.MULTILINE)


def usable_rating(headers: dict[str, str]) -> int | None:
    """The players' average rating, or None for a game to skip."""
    try:
        white, black = int(headers["WhiteElo"]), int(headers["BlackElo"])
    except (KeyError, ValueError):
        return None
    bot = "BOT" in (headers.get("WhiteTitle"), headers.get("BlackTitle"))
    too_fast = "UltraBullet" in headers.get("Event", "")
    if bot or too_fast or "FEN" in headers or abs(white - black) > MAX_RATING_GAP:
        return None
    return (white + black) // 2


def pick_position(game_text: str, rng: random.Random) -> Position | None:
    """One position from a game: first a phase, then a position in that phase.
    Without the first step nearly all would be middlegames."""
    rating = usable_rating(dict(_HEADER.findall(game_text)))
    if rating is None:
        return None
    game = chess.pgn.read_game(io.StringIO(game_text))
    if game is None or game.errors:
        return None
    by_phase: dict[str, list[tuple[str, str]]] = {}
    board = game.board()
    for ply, move in enumerate(game.mainline_moves()):
        if ply >= FIRST_PLY and board.legal_moves.count() >= MIN_LEGAL_MOVES:
            by_phase.setdefault(phase(board), []).append((board.fen(), move.uci()))
        board.push(move)
    if not by_phase:
        return None
    name = rng.choice(sorted(by_phase))
    fen, played = rng.choice(by_phase[name])
    return Position(fen, played, rating, name)


def sample_positions(games: Iterable[str], seed: int, per_cell: int) -> list[Position]:
    """Up to per_cell positions for each phase and rating band, in a seeded order."""
    rng = random.Random(seed)
    order = list(games)
    rng.shuffle(order)
    wanted = len(PHASES) * len(RATING_BANDS) * per_cell
    counts: Counter = Counter()
    seen: set[str] = set()
    picked: list[Position] = []
    for text in order:
        p = pick_position(text, rng)
        if p is None or counts[p.phase, p.rating_band] >= per_cell:
            continue
        # The same position can come up in many games. Ignore the move counters.
        key = " ".join(p.fen.split()[:4])
        if key in seen:
            continue
        seen.add(key)
        counts[p.phase, p.rating_band] += 1
        picked.append(p)
        if len(picked) == wanted:
            break
    return picked


# --- the engine -------------------------------------------------------------


def _line(info: dict, mover: chess.Color) -> Line:
    score = info["score"].pov(mover)
    cp = score.score()
    if cp is None:
        chances = 1.0 if score > chess.engine.Cp(0) else -1.0
        text = f"mate in {score.mate()}"
    else:
        chances = winning_chances(cp)
        text = f"{cp / 100:+.2f}"
    return Line(info["pv"][0].uci(), chances, cp, text)


class Engine:
    """Stockfish on one thread with a cleared memory for each position, so an
    answer depends on the position alone and not on what was asked before."""

    def __init__(self, path: str) -> None:
        self._engine = chess.engine.SimpleEngine.popen_uci(path)
        name = self._engine.id.get("name", "")
        if name != ENGINE_NAME:
            self._engine.quit()
            raise SystemExit(f"this set is pinned to {ENGINE_NAME}, but {path} is {name!r}")
        self._engine.configure({"Threads": 1, "Hash": HASH_MB})

    def analyse(self, fen: str, depth: int = DEPTH) -> Analysis:
        board = chess.Board(fen)
        earlier: dict = {}
        with self._engine.analysis(board, chess.engine.Limit(depth=depth), multipv=2, game=object()) as search:
            for info in search:
                settled = "score" in info and "pv" in info and not {"lowerbound", "upperbound"} & info.keys()
                if settled and info.get("multipv") == 1 and info.get("depth") == STABLE_FROM_DEPTH:
                    earlier = dict(info)
            best, second = (_line(i, board.turn) for i in search.multipv)
        then = _line(earlier, board.turn) if earlier else None
        return Analysis(best, second, then.move if then else "", then.cp if then else None)

    def chances_after(self, fen: str, uci: str) -> float:
        """How good one given move is, for the side making it."""
        board = chess.Board(fen)
        info = self._engine.analyse(
            board, chess.engine.Limit(depth=DEPTH), root_moves=[chess.Move.from_uci(uci)], game=object()
        )
        return _line(info, board.turn).chances

    def close(self) -> None:
        self._engine.quit()


def map_engines(engines: list[Engine], work: Callable, items: list) -> list:
    """work(engine, item) for every item, in order, one thread per engine."""

    def share(k: int) -> list:
        return [work(engines[k], item) for item in items[k :: len(engines)]]

    with ThreadPoolExecutor(len(engines)) as pool:
        shares = list(pool.map(share, range(len(engines))))
    return [shares[i % len(engines)][i // len(engines)] for i in range(len(items))]


# --- choosing questions -----------------------------------------------------


Cell = tuple[str, str, str, str]  # phase, rating band, "move" or "eval", kind of position
Chosen = tuple[Position, Analysis, str, str]


def cells_for(p: Position, a: Analysis) -> list[Cell]:
    """The cells this position could fill, given a full analysis."""
    cells = []
    if clear_best_move(a):
        cells.append((p.phase, p.rating_band, "move", move_type(p.fen, a.best.move)))
    band = clear_band(p.fen, a)
    if band is not None:
        cells.append((p.phase, p.rating_band, "eval", BAND_NAMES[band]))
    return cells


def likely_cells(p: Position, quick: Analysis) -> list[Cell]:
    """The same from a quick look, with looser limits. It only decides which
    positions are worth a full analysis, never an answer."""
    cells = []
    if quick.best.chances - quick.second.chances >= INACCURACY / 2:
        cells.append((p.phase, p.rating_band, "move", move_type(p.fen, quick.best.move)))
    if quick.best.cp is not None:
        sign = 1 if chess.Board(p.fen).turn == chess.WHITE else -1
        cells.append((p.phase, p.rating_band, "eval", BAND_NAMES[nearest_band(sign * quick.best.cp)]))
    return cells


def cell_size(cell: Cell) -> int:
    return MOVES_PER_CELL if cell[2] == "move" else EVALS_PER_CELL


def emptiest(cells: list[Cell], filled: Counter, limit: int = 1) -> Cell | None:
    """The cell with the most room, or None if all are full."""
    open_cells = [c for c in cells if filled[c] < limit * cell_size(c)]
    return min(open_cells, key=lambda c: filled[c] / cell_size(c), default=None)


def choose(
    positions: list[Position],
    quick: list[Analysis],
    analyse_all: Callable[[list[Position]], list[Analysis]],
) -> list[Chosen]:
    """Fill every cell, in sampling order, using each position for one question.

    Works in rounds and stops when the cells are full, because a full analysis
    is slow and most positions are not needed."""
    filled: Counter = Counter()
    chosen: list[Chosen] = []
    waiting = [(p, likely_cells(p, q)) for p, q in zip(positions, quick)]
    while True:
        planned, batch, later = Counter(filled), [], []
        for p, cells in waiting:
            cells = [c for c in cells if filled[c] < cell_size(c)]
            # Twice as many as needed, because about half turn out unclear.
            target = emptiest(cells, planned, limit=2)
            if target:
                planned[target] += 1
                batch.append(p)
            elif cells:
                later.append((p, cells))
        if not batch:
            return chosen
        for p, a in zip(batch, analyse_all(batch)):
            cell = emptiest(cells_for(p, a), filled)
            if cell:
                filled[cell] += 1
                chosen.append((p, a, cell[2], cell[3]))
        waiting = later
        print(f"  analysed {len(batch)}, {len(chosen)} questions so far", flush=True)


def shortfalls(chosen: list[Chosen]) -> list[str]:
    """Cells that could not be filled, so an uneven set is never a surprise."""
    filled = Counter((p.phase, p.rating_band, q, kind) for p, _, q, kind in chosen)
    wanted = [("move", kind, MOVES_PER_CELL) for kind in MOVE_TYPES]
    wanted += [("eval", kind, EVALS_PER_CELL) for kind in BAND_NAMES.values()]
    return [
        f"{ph} / {rb} / {q} / {kind}: {filled[ph, rb, q, kind]} of {size}"
        for ph in PHASES
        for rb in RATING_BANDS
        for q, kind, size in wanted
        if filled[ph, rb, q, kind] < size
    ]


def to_case(p: Position, a: Analysis, question: str, kind: str, loss: float) -> dict:
    """The shape of chess_golden.json, plus what a reviewer needs."""
    digest = hashlib.sha256(p.fen.encode()).hexdigest()[:10]
    is_move = question == "move"
    case = {
        "id": f"lichess_{question}_{digest}",
        "input": {"fen": p.fen, "question": MOVE_QUESTION if is_move else EVAL_QUESTION},
        "correctAnswer": a.best.move,
        "answerType": "single",
        "taskCategory": "Best Move" if is_move else "Position Judgment",
        "taskType": f"lichess_{question}_{kind}",
        "answerFormat": "uci" if is_move else "centipawn-band",
        "rating": p.rating,
        "phase": p.phase,
        "ratingBand": p.rating_band,
        "positionType": kind,
        "engine": {
            "best": a.best.move,
            "score": a.best.text,
            "secondBest": a.second.move,
            "secondScore": a.second.text,
        },
        "played": {"move": p.played, "quality": "best" if p.played == a.best.move else move_quality(loss)},
        "provenance": {
            "source": "Lichess rated games, 2026-12",
            "license": "CC0-1.0",
            "url": GAMES_URL,
            "answers": f"{ENGINE_NAME}, depth {DEPTH}",
            "frozen": None,
        },
    }
    if not is_move:
        band = clear_band(p.fen, a)
        case |= {"correctAnswer": str(band), "evalBand": kind, "options": [str(b) for b in EVAL_BANDS]}
    return case


# --- the review sheet -------------------------------------------------------


def review_sheet(cases: list[dict]) -> str:
    lines = [
        f"# Review: {len(cases)} chess questions",
        "",
        "Open each position, and reject any where the answer looks wrong, unclear or pointless.",
        "Scores are in pawns, for the side to move. `Played` is the move from the real game.",
        "",
        "Then run `python pipeline/curate_chess.py freeze --reject ID ID ...`",
    ]
    for question, title in (("uci", "Best move"), ("centipawn-band", "Who is winning")):
        rows = [c for c in cases if c["answerFormat"] == question]
        lines += ["", f"## {title} ({len(rows)})", ""]
        lines += ["| ID | Board | Phase | Rating | Kind | Answer | Best | Second best | Played |", "|" + "---|" * 9]
        for c in rows:
            e, fen = c["engine"], c["input"]["fen"]
            link = "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")
            lines.append(
                f"| `{c['id']}` | [open]({link}) | {c['phase']} | {c['rating']} | {c['positionType']} "
                f"| **{c['correctAnswer']}** | {e['best']} ({e['score']}) | {e['secondBest']} ({e['secondScore']}) "
                f"| {c['played']['move']} ({c['played']['quality']}) |"
            )
    return "\n".join(lines) + "\n"


# --- commands ---------------------------------------------------------------


def draft(args: argparse.Namespace) -> int:
    found = hashlib.sha256(args.games.read_bytes()).hexdigest()
    if found != GAMES_SHA256:
        raise SystemExit(f"{args.games} is not the pinned games file (sha256 {found})")
    positions = sample_positions(read_games(args.games), args.seed, args.per_cell)
    print(f"Sampled {len(positions)} positions. Analysing at depth {DEPTH}...", flush=True)
    engines = [Engine(args.engine) for _ in range(args.jobs)]
    try:
        quick = map_engines(engines, lambda e, p: e.analyse(p.fen, QUICK_DEPTH), positions)
        chosen = choose(positions, quick, lambda ps: map_engines(engines, lambda e, p: e.analyse(p.fen), ps))

        def loss(engine: Engine, item: Chosen) -> float:
            p, a, _, _ = item
            return 0.0 if p.played == a.best.move else a.best.chances - engine.chances_after(p.fen, p.played)

        losses = map_engines(engines, loss, chosen)
    finally:
        for engine in engines:
            engine.close()
    cases = sorted((to_case(*c, lost) for c, lost in zip(chosen, losses)), key=lambda c: c["id"])
    args.out.write_text(json.dumps(cases, indent=2) + "\n")
    sheet = args.out.with_suffix(".md")
    sheet.write_text(review_sheet(cases))
    print(f"Wrote {len(cases)} questions to {args.out}\nReview sheet: {sheet}")
    for line in shortfalls(chosen):
        print(f"  not filled: {line}")
    return 0


def freeze(args: argparse.Namespace) -> int:
    cases = json.loads(args.draft.read_text())
    unknown = set(args.reject) - {c["id"] for c in cases}
    if unknown:
        raise SystemExit(f"not in the draft: {', '.join(sorted(unknown))}")
    if args.out.exists():
        raise SystemExit(f"{args.out} is already frozen. Changing it would invalidate scores made with it")
    kept = [c for c in cases if c["id"] not in args.reject]
    for c in kept:
        c["provenance"]["frozen"] = args.date
    args.out.write_text(json.dumps(kept, indent=2) + "\n")
    print(f"Froze {len(kept)} questions ({len(cases) - len(kept)} rejected) in {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a chess test set from Lichess games.")
    commands = parser.add_subparsers(dest="command", required=True)
    d = commands.add_parser("draft", help="sample positions and compute answers")
    d.add_argument("--games", type=Path, required=True, help="the pinned .pgn.zst file")
    d.add_argument("--seed", type=int, default=SEED)
    d.add_argument("--per-cell", type=int, default=150, help="positions to sample per phase and rating band")
    d.add_argument("--jobs", type=int, default=4, help="engines to run at once; does not change the result")
    d.add_argument("--engine", default="stockfish")
    d.add_argument("--out", type=Path, default=DRAFT_PATH)
    d.set_defaults(run=draft)
    f = commands.add_parser("freeze", help="after a person has reviewed the draft")
    f.add_argument("--draft", type=Path, default=DRAFT_PATH)
    f.add_argument("--reject", nargs="*", default=[], metavar="ID")
    f.add_argument("--date", default=datetime.date.today().isoformat())
    f.add_argument("--out", type=Path, default=FROZEN_PATH)
    f.set_defaults(run=freeze)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
