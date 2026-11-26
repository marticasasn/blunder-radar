import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import parse_timecontrol, classify_speed, win_chance, is_blunder
from parse_game import process_game


def test_timecontrol():
    assert parse_timecontrol("180+2") == (180, 2)
    assert parse_timecontrol("-") is None and parse_timecontrol("?") is None and parse_timecontrol(None) is None


def test_speed():
    assert classify_speed(15, 0) == "ultrabullet"
    assert classify_speed(60, 0) == "bullet" and classify_speed(179, 0) == "bullet"
    assert classify_speed(180, 0) == "blitz" and classify_speed(300, 3) == "blitz" and classify_speed(479, 0) == "blitz"
    assert classify_speed(600, 0) == "rapid" and classify_speed(480, 0) == "rapid"
    assert classify_speed(900, 10) == "rapid" and classify_speed(1800, 0) == "classical"


def test_win_chance():
    assert abs(win_chance(0) - 0.5) < 1e-9
    assert abs(win_chance(100) - 0.5912) < 1e-3
    assert win_chance(5000) == win_chance(1000)
    assert abs(win_chance(300) + win_chance(-300) - 1) < 1e-9


def test_blunder():
    assert is_blunder(0.2) == 1 and is_blunder(0.1999) == 0 and is_blunder(-0.3) == 0


def test_process_game():
    mt = ("1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e5 { [%eval 0.2] [%clk 0:03:00] } "
          "2. Qh5 { [%eval -4.0] [%clk 0:02:58] } 2... Nc6 { [%eval -4.0] [%clk 0:02:58] } 1-0")
    g = dict(game_id="x", utc_datetime="2025-09-01 00:00:00", white_elo=1500, black_elo=1400,
             time_control="180+0", movetext=mt)
    rows, ucis, sk = process_game(g)
    assert ucis == ["e2e4", "e7e5", "d1h5", "b8c6"] and sk == 0
    assert rows["target_blunder"] == [0, 0, 1, 0]
    assert rows["clock_start"][0] == 180 and rows["eval_start"][0] == 0.0
    assert rows["side"] == ["white", "black", "white", "black"]
    assert rows["opponent_clock"][1] == 180 and rows["opponent_clock"][2] == 180
