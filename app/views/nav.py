"""Page registry (filled by streamlit_app.py) and cross-page jumps."""
import streamlit as st

PAGES: dict = {}
DEMO = "__demo__"   # value of the Game replay selector that means "the demo game"


def open_in_replay(ply: int, game_choice: str = DEMO, game_id: str | None = None):
    """Open Game replay on a given ply. game_choice is the selector value (DEMO or a game id); game_id the real id."""
    st.session_state.game_id = game_choice
    st.session_state._ply_game = game_id or game_choice
    st.session_state.ply = int(ply)
    st.session_state.pop("speed_filter", None)   # back to the widget default ("All"), so the demo game is listed
    st.switch_page(PAGES["replay"])
