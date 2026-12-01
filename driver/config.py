"""CONFIG: every knob of the driver in one place.

Change a value, run the driver again, see what happens. That is the whole game.

    from driver import CONFIG, drive_session
    my = dict(CONFIG, model="ollama:llama3.1:8b", line=0.7)     # a copy with two changes
    session = drive_session(track, my)
"""

CONFIG = {
    "name": "My Driver",              # shown on your result card

    # --- BRAIN: who thinks -------------------------------------------------------------
    "model": "fake",                  # "fake" = built-in rule, no model needed
                                      # "ollama:llama3.1:8b"          a model on your laptop
                                      # "minimax:MiniMax-M3"          needs a key in .env
                                      # "anthropic:claude-haiku-5-5"  needs a key in .env
    "temperature": 0.2,               # 0 = always the same answer, 1 = creative (local models only)
    "thinking": False,                # True = the model reasons before it answers (slower)
    "persona": "You are a calm, careful race engineer.",    # the first line of the brain's instructions

    # --- HANDS: how the car is driven (code, no model) ---------------------------------
    "start_speed": 0.80,              # corner speed on the first lap (1.00 = the grip limit of each bend)
    "line": 0.5,                      # 0 = middle of the road ... 1 = use all of the road
    "lookahead": 0.8,                 # seconds ahead the hands aim at (small = precise, big = smooth)

    # --- MEMORY: what the driver remembers ---------------------------------------------
    "memory_laps": 3,                 # how many older laps the brain is shown (0 = no memory at all)

    # --- AWARENESS: does the driver understand its situation? --------------------------
    "awareness": True,                # True = tell the brain what the facts mean (laps left, limits, trend)

    # --- GUARD: code has the last word -------------------------------------------------
    "max_step": 0.10,                 # biggest change per corner per lap the brain is allowed to make

    # --- SESSION -----------------------------------------------------------------------
    "laps": 8,                        # laps per session; the best clean one counts

    # --- only for the tick driver (the model drives every tick) ------------------------
    "think_every": 1,                 # ask the model every N ticks (1 tick = 0.25 s); hold the answer in between
    "tick_memory": 2,                 # how many of its own last decisions the model is shown
    "real_time": False,               # True = the car keeps moving while the model thinks
}
