"""
Tests for pipeline/curate_chess.py. No engine and no download: analyses are
made by hand, so CI can run these without Stockfish.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

pytest.importorskip("chess")

import chess  # noqa: E402

from eval_harness import chess_scorers, run_scorecard  # noqa: E402
from pipeline import curate_chess as cc  # noqa: E402

START = chess.STARTING_FEN
BLACK_TO_MOVE = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def _line(move: str, cp: int | None) -> cc.Line:
    chances = cc.winning_chances(cp) if cp is not None else 1.0
    return cc.Line(move, chances, cp, str(cp))


def _analysis(best=300, second=0, move="e2e4", earlier_best=None, earlier_cp=None) -> cc.Analysis:
    return cc.Analysis(
        _line(move, best), _line("a2a3", second), earlier_best or move, best if earlier_cp is None else earlier_cp
    )


def _position(fen=START, played="e2e4", rating=1500, phase="opening") -> cc.Position:
    return cc.Position(fen, played, rating, phase)


def _game(moves: str, white="1500", black="1510", event="Rated Blitz game", extra="") -> str:
    return f'[Event "{event}"]\n[White "someone"]\n[WhiteElo "{white}"]\n[BlackElo "{black}"]\n{extra}\n{moves} *'


_MOVES = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6"


# --- describing a position ---


@pytest.mark.parametrize(
    "rating, band", [(1199, "under-1200"), (1200, "1200-1599"), (1999, "1600-1999"), (2000, "2000-plus")]
)
def test_rating_band_edges(rating, band):
    assert cc.rating_band(rating) == band


def test_phase():
    assert cc.phase(chess.Board()) == "opening"
    assert cc.phase(chess.Board(START.replace("0 1", "0 11"))) == "middlegame"
    # Few pieces is an endgame, however early it comes.
    assert cc.phase(chess.Board("4k3/pppp4/8/8/8/8/PPPP4/R3K3 w - - 0 9")) == "endgame"


def test_move_type():
    assert cc.move_type(START, "e2e4") == "quiet"
    assert cc.move_type("4k3/8/8/8/8/8/8/R3K3 w - - 0 40", "a1a8") == "tactical"  # check
    assert cc.move_type("7k/P7/8/8/8/8/8/K7 w - - 0 40", "a7a8n") == "tactical"  # promotion


@pytest.mark.parametrize("loss, name", [(0.09, "good"), (0.1, "inaccuracy"), (0.2, "mistake"), (0.3, "blunder")])
def test_move_quality_uses_lichess_thresholds(loss, name):
    assert cc.move_quality(loss) == name


@pytest.mark.parametrize(
    "cp, band", [(0, 0), (50, 0), (51, None), (-150, -200), (300, None), (350, 400), (-900, -400), (1001, None)]
)
def test_eval_band_leaves_out_scores_near_a_border(cp, band):
    assert cc.eval_band(cp) == band


# --- clear answers only ---


def test_best_move_needs_a_clear_margin_and_agreement():
    assert cc.clear_best_move(_analysis(best=300, second=0))
    assert not cc.clear_best_move(_analysis(best=30, second=20))
    assert not cc.clear_best_move(_analysis(best=300, second=0, earlier_best="d2d4"))


def test_band_is_from_whites_side():
    assert cc.clear_band(START, _analysis(best=200)) == 200
    assert cc.clear_band(BLACK_TO_MOVE, _analysis(best=200, move="e7e5")) == -200


def test_band_needs_agreement_and_no_forced_mate():
    assert cc.clear_band(START, _analysis(best=200, earlier_cp=20)) is None
    assert cc.clear_band(START, _analysis(best=None, earlier_cp=500)) is None


# --- sampling ---


def test_skips_unsuitable_games():
    for game in (
        _game(_MOVES, white="?"),
        _game(_MOVES, white="2000"),  # far apart
        _game(_MOVES, event="Rated UltraBullet game"),
        _game(_MOVES, extra='[BlackTitle "BOT"]\n'),
        _game("1. e4 e5"),  # too short
    ):
        assert cc.pick_position(game, random.Random(0)) is None


def test_played_move_is_legal_in_the_position():
    p = cc.pick_position(_game(_MOVES), random.Random(0))
    assert chess.Move.from_uci(p.played) in chess.Board(p.fen).legal_moves
    assert p.rating == 1505


def test_sampling_repeats_for_a_seed_and_drops_duplicates():
    games = [_game(_MOVES)] * 30
    first = cc.sample_positions(games, 7, 50)
    assert first == cc.sample_positions(games, 7, 50)
    boards = [" ".join(p.fen.split()[:4]) for p in first]
    assert len(boards) == len(set(boards)) > 1


def test_choose_fills_cells_and_stops_early():
    positions = [_position(fen=START.replace("0 1", f"0 {n}")) for n in range(1, 101)]
    full = []

    def analyse_all(batch):
        full.extend(batch)
        return [_analysis(best=300, second=0) for _ in batch]  # a clear move, no clear band

    # A forced mate in the quick look can't suggest a "who is winning" question.
    chosen = cc.choose(positions, [_analysis(best=None, second=0, earlier_cp=0)] * 100, analyse_all)
    assert [(q, kind) for _, _, q, kind in chosen] == [("move", "quiet")] * cc.MOVES_PER_CELL
    assert [c[0] for c in chosen] == positions[: cc.MOVES_PER_CELL]
    assert len(full) < 20
    assert any("middlegame" in line for line in cc.shortfalls(chosen))


def test_map_engines_keeps_order():
    assert cc.map_engines(["a", "b", "c"], lambda e, x: x * 10, list(range(8))) == [x * 10 for x in range(8)]


# --- the finished question ---


def test_cases_work_with_the_existing_checks():
    move = cc.to_case(_position(), _analysis(), "move", "quiet", 0.0)
    band = cc.to_case(_position(), _analysis(best=200), "eval", "better", 0.0)
    passed = {s.key: s.passed for s in chess_scorers.score_for_case("FINAL ANSWER: e2e4", move)}
    assert passed["exactMove"]
    assert {s.key: s.passed for s in chess_scorers.score_for_case("FINAL ANSWER: 200", band)}["evalBand"]
    assert "someone" not in json.dumps([move, band])


def _draft(tmp_path) -> tuple[Path, list[dict]]:
    cases = [cc.to_case(_position(), _analysis(), "move", "quiet", 0.0)]
    cases.append(cc.to_case(_position(BLACK_TO_MOVE), _analysis(best=200, move="e7e5"), "eval", "worse", 0.0))
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(cases))
    return path, cases


def test_freeze_dates_the_set_and_never_overwrites(tmp_path):
    path, cases = _draft(tmp_path)
    out = tmp_path / "frozen.json"
    args = ["freeze", "--draft", str(path), "--out", str(out), "--date", "2027-01-05"]
    with pytest.raises(SystemExit, match="not in the draft"):
        cc.main([*args, "--reject", "typo"])
    assert cc.main([*args, "--reject", cases[0]["id"]]) == 0
    kept = json.loads(out.read_text())
    assert [c["id"] for c in kept] == [cases[1]["id"]]
    assert kept[0]["provenance"]["frozen"] == "2027-01-05"
    with pytest.raises(SystemExit, match="already frozen"):
        cc.main(args)


def test_scorecard_shows_source_and_marks_a_draft(tmp_path):
    _, cases = _draft(tmp_path)
    assert "DRAFT" in run_scorecard._render_markdown([], use_judge=False, golden=cases)
    for c in cases:
        c["provenance"]["frozen"] = "2027-01-05"
    md = run_scorecard._render_markdown([], use_judge=False, golden=cases)
    assert "Questions: 2 from Lichess rated games, 2026-12; answers from Stockfish 19, depth 20" in md
    assert "frozen 2027-01-05" in md and "DRAFT" not in md


def test_review_sheet_links_every_question(tmp_path):
    _, cases = _draft(tmp_path)
    sheet = cc.review_sheet(cases)
    assert all(c["id"] in sheet for c in cases)
    assert sheet.count("https://lichess.org/analysis/standard/") == len(cases)


def test_wrong_games_file_is_refused(tmp_path):
    games = tmp_path / "games.pgn.zst"
    games.write_bytes(b"other")
    with pytest.raises(SystemExit, match="not the pinned games file"):
        cc.main(["draft", "--games", str(games)])
