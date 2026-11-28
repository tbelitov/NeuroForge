# NeuroForge

A neural network framework written from scratch in C++17 (no dependencies), with a tic-tac-toe
agent ("Jeff") trained by self-play reinforcement learning.

## Requirements

- A C++17 compiler (GCC, Clang, or MSVC)
- No external libraries

## Building

NeuroForge has three modes: train, play, and reset. The active mode is selected at compile time
in `mode.h` by uncommenting exactly one line:

    #define NRF_TRAIN        // train Jeff by self-play and evaluate him
    #define NRF_PLAY         // play against Jeff
    #define NRF_LOBOTOMIZE   // wipe Jeff's brain back to random weights

If none is selected the build defaults to `NRF_PLAY`. Selecting more than one is a compile error.

Then compile all sources in the project folder, for example:

    g++ -std=c++17 -O2 rl.cpp game.cpp hard_reset.cpp -o neuroforge

Only the selected mode's `main()` is compiled; the other source files are skipped automatically.
In Visual Studio, add the files to a project (C++17, Release) and build as usual.

## Running

Run from the project folder: brains are read from and written to `./mem/jeff.nrf` relative to
the working directory. A trained brain is included, so play mode works immediately.

    ./neuroforge

## Files

| File | Purpose |
|---|---|
| `neuroforge.h` | the framework: MLP, forward pass, backpropagation (`rewire`), save/load |
| `tictactoe.h` | game rules, win detection, perfect-play minimax (used for training and evaluation) |
| `rl.cpp` | self-play training and evaluation (`NRF_TRAIN`) |
| `game.cpp` | console game against Jeff (`NRF_PLAY`) |
| `hard_reset.cpp` | brain reset (`NRF_LOBOTOMIZE`) |
| `global_config.h` | layer sizes |
| `mode.h` | mode selection and compile-time guard |

## How Jeff learns

One network plays both seats. Each move it sees the board from the mover's point of view
(own = +1, opponent = -1). `output[a]` is Q(state, a), the value of playing square `a`,
in [-1, 1] (tanh): +1 win, 0 draw, -1 loss.

Negamax Q-learning: the last move's target is the game result; every earlier move's target is
`-gamma * (best Q the opponent has in the resulting position)`. A move that hands the opponent a
win is pushed towards -gamma, so blocking gets a direct learning signal.

Exploration: epsilon-greedy with decay, random tie-breaking, and 30% of games with one seat
played by a perfect minimax player.

## Evaluation

During training Jeff is periodically played against a random opponent and a perfect minimax
opponent, in both seats, and the best checkpoint is saved.