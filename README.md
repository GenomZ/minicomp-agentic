# Agentic Grand Prix

A 1.5-day practical: students experiment with an **agentic racing driver** and the fastest clean lap wins.

The driver is a loop of six small parts. Only one of them calls a language model:

```
HANDS -> SENSES -> MEMORY -> AWARENESS -> BRAIN -> GUARD -> (next lap)
code     code      code      code         model    code
```

Students mostly change knobs in one dictionary (`CONFIG`) and swap models. Those who want more can open the six short files in `driver/`.

## Setup (once)

Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab                       # or open this folder in VS Code
```

Everything runs **without any model** (`model="fake"`, a built-in rule). To use real models:

| model name | needs |
|---|---|
| `"ollama:llama3.1:8b"` | [Ollama](https://ollama.com) and `ollama pull llama3.1:8b`. On a laptop without a graphics card take a small model, for example `ollama pull qwen3:4b`. |
| `"lmstudio:<model>"` | LM Studio with its local server started |
| `"minimax:MiniMax-M3"` | `MINIMAX_API_KEY` in the file `.env` |
| `"anthropic:claude-haiku-5-5"` | `ANTHROPIC_API_KEY` in the file `.env` |

Keys: copy `.env.example` to `.env` and paste the key. `.env` is git-ignored.

## The lesson

| | notebook | time | what happens |
|---|---|---|---|
| Day 1 | [slides/index.html](slides/index.html) | 30 min | the idea, the six parts, the rules |
| | [01_meet_the_car.ipynb](01_meet_the_car.ipynb) | 45 min | track, senses, a reflex driver. No AI. |
| | [02_inside_the_driver.ipynb](02_inside_the_driver.ipynb) | 90 min | every part run by hand, then the loop |
| | [03_connect_a_model.ipynb](03_connect_a_model.ipynb) | 60 min | a real model as the brain; model against model |
| | [04_experiments.ipynb](04_experiments.ipynb) | 90 min | one knob at a time; first result card |
| Day 2 | [05_every_tick.ipynb](05_every_tick.ipynb) | 40 min | the model at the wheel, every tick: what changes? |
| | [slides/race_guide.html](slides/race_guide.html) | 20 min | the race guide: seven steps to the card, then going deeper |
| | [06_race_day.ipynb](06_race_day.ipynb) | 2 h | tune, race on `grand_prix`, post the card |

Each notebook is: a short text, a cell to run, and a line **You should see**.

**Slides:** open `slides/index.html` in a browser (works offline). Arrow keys move, `N` shows speaker notes, `F` is full screen. Several slides are interactive (sliders, clickable parts).

**Race guide:** `slides/race_guide.html` (same keys) is the students' step-by-step guide for the competition: the rules, seven steps in notebook 6 from the first run to the result card, how to test an idea, and a second half on going deeper with small edits to the files in `driver/`. Every number and code change in it was measured with the course code.

**Background deck:** `slides/agents.html` (about 25 min, same keys) explains the idea behind the course: what an agent is, how it differs from a normal application, whether it needs an LLM, a reminder of tools and MCP, and where the Grand Prix driver fits.

## The competition

- Track `grand_prix`, lap driver, at most 8 laps per session, as many sessions as you like.
- The result is the best **clean** lap of one session.
- `show.card(session)` saves a PNG in `results/`. Students post it in Slack.
- Bonus: fastest clean lap of the tick driver (the model steers).

To surprise the class with a new track on race morning, add one list of points to `LAYOUTS` in `racekit/track.py` and look at it with `show.track(get_track("your_name"))`.

## Two drivers, same parts

| | `drive_session(track, config)` | `drive_lap_every_tick(track, config)` |
|---|---|---|
| the model decides | a speed for each corner | throttle and steering, now |
| how often | once per lap (7 calls per session) | every tick (about 150 calls per lap) |
| who drives | code (`hands.py`) | the model |
| good for | students, laptops, local models | showing the difference with a fast cloud model |

## What is where

```
driver/            the agentic driver: read this
  config.py        CONFIG: every knob, with a comment
  hands.py         drive the car (racing line, speed plan, steering)
  senses.py        a lap -> facts per corner; a moment -> facts about the road ahead
  memory.py        remember laps
  awareness.py     write the situation as text for the brain
  brain.py         the model call, the instructions for the model, the fake brain
  guard.py         check what the model answered
  lap_driver.py    the loop, once per lap
  tick_driver.py   the loop, every tick
racekit/           the world: do not change during the competition
  track.py         tracks (LAYOUTS: add your own)
  sim.py           the car physics and the lap clock
  show.py          pictures, replay animation, result card
  llm.py           one function to ask any model
slides/index.html  the deck
slides/agents.html the background deck: what is an agent?
slides/race_guide.html the race guide: what to do for the competition, step by step
results/           result cards land here
```

## The knobs

| knob | part | meaning |
|---|---|---|
| `model` | brain | which model thinks (`"fake"` = built-in rule) |
| `temperature` | brain | 0 = steady, 1 = random (local models only) |
| `thinking` | brain | let the model reason first (slower; only some models) |
| `persona` | brain | first line of the model's instructions |
| `start_speed` | hands | corner speed on lap 1 (1.00 = grip limit) |
| `line` | hands | 0 = middle of the road, 1 = use all of it |
| `lookahead` | hands | seconds ahead the hands aim at |
| `memory_laps` | memory | older laps shown to the brain (0 = none) |
| `awareness` | awareness | explain the facts to the brain, or give the raw table only |
| `max_step` | guard | biggest change per corner per lap |
| `laps` | session | laps per session (rules: at most 8) |
| `think_every`, `tick_memory`, `real_time` | tick driver | how often the model is asked, how much it remembers, whether the car waits for it |

## Notes for the instructor

- **Timing with local models:** one session is 7 model answers. On a laptop graphics card `llama3.1:8b` needs about 10 s per answer, so a session takes one to two minutes. Without a graphics card use a 3 to 4 billion parameter model or the MiniMax key.
- **The fake brain is a real opponent.** It reaches about 31.3 s on `school`. Small local models are often no better. That is a finding, not a bug: let students discover it and then improve memory, awareness or the instructions.
- **Models are random.** The same config can give different sessions. Encourage two runs before a conclusion.
- **The tick driver with a real model** needs at least 86 calls for one lap of `oval`, about 150 on `school`, about 210 on `grand_prix`, and more when the model drives badly. In our test `llama3.1:8b` on a laptop graphics card took 112 calls and almost 4 minutes for one oval lap of 47 s with 4 crashes; the lap driver does 18 s on the same track. Use a fast cloud model and the oval for the live demo.
- **If a model is unreachable** the driver prints a warning and the fake brain decides, so no notebook stops in class.
