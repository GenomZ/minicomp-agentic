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
| | [01_meet_the_car.ipynb](01_meet_the_car.ipynb) | 45 min | track, senses, a reflex driver. No AI. Ends with a look-up page on the simulator's physics. |
| | [02_inside_the_driver.ipynb](02_inside_the_driver.ipynb) | 90 min | every part run by hand, then the loop |
| | [03_connect_a_model.ipynb](03_connect_a_model.ipynb) | 60 min | a real model as the brain; model against model |
| | [04_experiments.ipynb](04_experiments.ipynb) | 90 min | one knob at a time; first result card |
| Day 2 | [05_every_tick.ipynb](05_every_tick.ipynb) | 40 min | the model at the wheel, every tick: what changes? |
| | [slides/race_guide.html](slides/race_guide.html) | 20 min | the race guide: seven steps to the card, then going deeper |
| | [06_race_day.ipynb](06_race_day.ipynb) | 2 h | tune, race on `grand_prix`, post the card |

Each notebook is: a short text, a cell to run, and a line **You should see**.

## The reference notebooks

Three more notebooks for students who want to go further. They are not lessons: they are books of experiments to pick from, during the race or after it.

| notebook | what is in it | new code |
|---|---|---|
| [07_experiment_book.ipynb](07_experiment_book.ipynb) | knobs in combination, model against model, complete drivers with a story. Only `CONFIG` and model names. | none |
| [08_new_senses.ipynb](08_new_senses.ipynb) | new facts from the same lap (how long at the limit, how far off the line, which corner caused a crash), and four ways to use a fact | `lab/senses_plus.py`, `lab/views.py`, `lab/guards.py` |
| [09_how_and_when.ipynb](09_how_and_when.ipynb) | other ways to decide (one corner at a time, two calls in a row, a committee, a menu, a rule written by the model) and other moments to decide (only when needed, between two corners, at every tick) | `lab/brains.py`, `lab/clocks.py`, `lab/midlap.py`, `lab/tick_plus.py` |

Every experiment is marked **(code)** or **(model)**. The (code) ones use the rule brain, take seconds, and their "You should see" numbers were measured. **The (model) experiments were never run with a model**: they were checked with a stand-in that returns canned answers, so the code works, but there are no results and the prompts are a first draft. Finding the results is the students' job.

## A driver that learns (reinforcement learning)

| notebook | what is in it | new code |
|---|---|---|
| [10_reinforcement_learning.ipynb](10_reinforcement_learning.ipynb) | a third kind of driver at the wheel: no rule, no model, a table that learns by trial and error (Q-learning). Situation, action, reward, table; practice with exam laps drawn on the track; the learned table as a picture; against the rule; a new track; the knobs. About 45 min, no model needed. | `rl/learner.py`, `rl/pictures.py` |

The learner is a normal driver function (`run_lap(track, learner.drive)`), so `show.lap`, `show.replay`, `show.compare` and `show.card` work as everywhere. Every "You should see" number in it was measured; with the same knobs the numbers repeat exactly, because the `seed` fixes the dice.

## Numbers in, numbers out (how a model reads the car)

| | what is in it | new code |
|---|---|---|
| [slides/numbers.html](slides/numbers.html) | about 25 min, same keys: how numbers become text and tokens, how the model writes its answer one piece at a time, temperature, the model as a function, how to write numbers for a model, the way back through the guard, distance sensors, and numbers that leak from the prompt into the answer | |
| [11_numbers_in_numbers_out.ipynb](11_numbers_in_numbers_out.ipynb) | one decision of the tick driver, followed from the simulator to the model and back: the pieces (tokens) the model reads, the chances behind every digit it writes, the same question ten times, one number swept, four ways to write the same moment, messy answers through the guard. About 45 min. | `cockpit/probe.py`, `cockpit/pictures.py` |
| [12_eyes_on_the_road.ipynb](12_eyes_on_the_road.ipynb) | a car with five distance sensors (metres of road before the edge), a rule that drives with nothing else, a quiz of eight moments for the model, with and without awareness, and a lap with the model at the wheel. About 45 min. | `cockpit/eyes.py`, `cockpit/pictures.py` |

Notebook 12 has its own knobs in `EYES_CONFIG` (`cockpit/eyes.py`): `sensors` (where the distance sensors look), `reach`, `safe_factor` (the rule of thumb: safe speed in m/s = factor × metres of road straight ahead), `awareness`, `example` (the example answer in the instructions; its numbers leak into the answers), `think_every`. The rule alone, with `model = "fake"`, drives the oval in 23.70 s. Around `safe_factor` 1.5 it is about as fast as it gets while staying clean on all three tracks (`school` 34.58 s, `grand_prix` 50.75 s); from 2.5 it crashes on `school` and `grand_prix`.

Every model number in the deck and in the "You should see" lines was measured with `llama3.1:8b` on a laptop graphics card (RTX 3070), in two or three runs each. Models are random, so students will see other numbers; the patterns are the point. Both notebooks also run from top to bottom with `MODEL = "fake"`: the model steps then show the rule, and steps 3 and 4 of notebook 11 print a one-line message. Steps 3 and 4 of notebook 11 read the model's token probabilities, which only local models (`ollama:`, `lmstudio:`) and `openai:` send; with a cloud model those two steps print a message and the rest works.

## A plan for every tick (a network trained through the simulator)

| notebook | what is in it | new code |
|---|---|---|
| [13_a_plan_for_every_tick.ipynb](13_a_plan_for_every_tick.ipynb) | a lap as a matrix (11 rows, one column per tick), a CNN encoder-decoder that writes a change to a lap for every tick (throttle, and where on the road to be), a copy of the simulator in PyTorch (the twin) whose lap time is the loss, and the exam in the real simulator. Also: why a plan with its eyes closed (throttle and steering) learns almost nothing, and a track where it does not work yet. About 60 min, most of it training. | `planner/` |

Needs PyTorch, which is not in `requirements.txt` (a big download for two notebooks): `pip install torch`, the processor build is enough. Measured on `oval` (300 steps, seed 1): the exam mean goes from 20.08 s before training to 19.20 s; all 8 plans are clean and 0.10 to 1.67 s faster than the lap they were shown. With `plan="pedals"` (no follower) only 20.05 to 20.02 s. On `school` training does not work yet: the kept network is the one from before training. Training takes 5 to 7 minutes of processor time on the oval, 8 to 12 on school.

| notebook | what is in it | new code |
|---|---|---|
| [14_cnn_against_transformer.ipynb](14_cnn_against_transformer.ipynb) | the same matrix, plan, twin and exam, with a vision transformer instead of the CNN: the matrix cut into patches of 8 ticks, attention (which part of the lap every patch looks at), a contest of the two networks on the same start laps, and three seeds each. About 45 min, most of it training. | `planner/vit.py` |

Measured on `oval` (300 steps, seeds 1, 2, 3; the networks have 27,434 and 29,072 weights): the best exam of the CNN is 19.20 / 19.38 / 19.34 s, of the transformer 18.64 / 18.50 / 18.81 s. The transformer wins about 1.4 to 1.9 s per start lap against about 0.8 s, but its training is jumpier: 8 of its 36 exams had a crash, 2 of the CNN's. Neither works on `school`, and neither drives a track it was not trained on.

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
lab/               reference experiments (notebooks 7 to 9): one short file per part
  open_driver.py   drive(): the lap loop with every part swappable
  senses_plus.py   more facts from a lap
  views.py         other texts for the brain
  clocks.py        when is the brain asked?
  brains.py        other ways to decide
  guards.py        other guards
  midlap.py        decisions between two corners
  tick_plus.py     the tick driver with swappable parts
  bench.py         the lab bench: runs, grids, a table, a log file
rl/                the driver that learns (notebook 10)
  learner.py       RL_CONFIG, situation, actions, reward, the table, practice
  pictures.py      exam laps on the track, the learning curve, the table as a picture
cockpit/           numbers in, numbers out (notebooks 11 and 12)
  probe.py         one decision, looked at from inside: pieces, choices, sweeps, writers, the way back
  eyes.py          EYES_CONFIG, distance sensors, the rule, the quiz, a lap with the model at the wheel
  pictures.py      the pictures of notebooks 11 and 12
planner/           a plan for every tick, learned from the lap time (notebooks 13 and 14)
  matrix.py        one lap as a matrix: rows = what the driver feels and does, columns = ticks
  follower.py      steers the car to the line of the plan
  twin.py          the simulator again, in PyTorch: the lap time gets a gradient
  net.py           the encoder and the decoder: convolutions (a CNN)
  vit.py           the encoder and the decoder: a vision transformer (notebook 14)
  train.py         CNN_CONFIG, the start laps, the training, the exam in the real simulator
  pictures.py      the pictures of notebook 13
racekit/           the world: do not change during the competition
  track.py         tracks (LAYOUTS: add your own)
  sim.py           the car physics and the lap clock
  show.py          pictures, replay animation, result card
  llm.py           one function to ask any model
slides/index.html  the deck
slides/agents.html the background deck: what is an agent?
slides/race_guide.html the race guide: what to do for the competition, step by step
slides/numbers.html the deck for notebooks 11 and 12: how a model reads numbers and answers with numbers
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
- **The reference notebooks and the race.** The rules say "the lap driver, any change to the files in `driver/`". `lab.drive` is another function, so decide before the race whether it may enter, and tell the class. Nothing in `lab/` changes `driver/`: with no part swapped, `lab.drive` gives exactly the laps of `drive_session`.
- **The lab bench keeps a log.** Every run of `Bench` is appended to `results/experiments.csv` (git-ignored), so a restarted notebook loses nothing. Delete the file to start fresh.
- **Time for the (model) experiments.** A cell can hold many sessions: the model league in notebook 9 is about 250 model calls. Let students pick two or three experiments, not run a notebook from top to bottom.
- **The learning driver (notebook 10) and the race.** It needs hundreds of practice laps, and the race rules allow 8 laps per session, so it cannot enter the main race. If you want it in, make it a separate class. Measured with 300 practice laps: `oval` 20.48 s, `school` 33.80 s, `grand_prix` 51.32 s (the rule at the wheel: 21.50, 36.63, 52.05 s; the lap driver: 18.35, 31.28, 44.47 s). Practice takes about 40 s of processor time on `oval` and about 2.5 minutes on `school`; `grand_prix` is longer. The notebook trains on `oval` and once on `school`.
