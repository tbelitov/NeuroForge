#include "mode.h"
#include "global_config.h"

#ifdef NRF_TRAIN

#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include "neuroforge.h"
#include "tictactoe.h"

namespace hp {
	constexpr int   episodes = 300000;
	constexpr float gamma = 0.95f;

	constexpr float lr_start = 0.05f;
	constexpr float lr_end = 0.005f;

	constexpr float eps_start = 0.50f;
	constexpr float eps_end = 0.05f;

	constexpr float minimax_fraction = 0.30f;

	constexpr int   eval_every = 20000;
	constexpr int   eval_games = 200; // per seat
}

struct record { int win = 0, draw = 0, loss = 0; };
enum class opponent { random, minimax };

// jeff plays greedily (no exploration) against a fixed opponent
// jeff_mark = +1 means jeff moves first, -1 means he moves second
static record evaluate(const nrf::network& jeff, opponent opp, float jeff_mark, int games,
	std::default_random_engine& rng) {
	record rec;

	for (int g = 0; g < games; g++) {
		float board[9] = {};
		float mover = 1.00f; // +1 always moves first

		while (true) {
			int action;
			if (mover == jeff_mark) {
				std::vector<float> state(9);
				for (int i = 0; i < 9; i++) state[i] = board[i] * jeff_mark;
				auto out = jeff.result(state).second;
				action = ttt::pick_greedy(out, state.data(), rng);
			}
			else {
				action = (opp == opponent::random) ? ttt::pick_random(board, rng)
					: ttt::pick_minimax(board, mover, rng);
			}

			board[action] = mover;

			const float w = ttt::winner(board);
			if (w != 0.00f) { (w == jeff_mark) ? rec.win++ : rec.loss++; break; }
			if (ttt::full(board)) { rec.draw++; break; }
			mover = -mover;
		}
	}
	return rec;
}

int main() {
	nrf::network jeff(config::input, config::hidden, config::output);
	std::default_random_engine rng{ std::random_device{}() };
	std::uniform_real_distribution<float> uni(0.00f, 1.00f);

	struct step {
		std::vector<float> state; // board from the mover's point of view
		int action;
	};

	int best_losses = 1 << 30;

	for (int episode = 0; episode < hp::episodes; episode++) {
		const float t = float(episode) / float(hp::episodes);
		const float epsilon = hp::eps_start + (hp::eps_end - hp::eps_start) * t;
		const float lr = hp::lr_start + (hp::lr_end - hp::lr_start) * t;

		// ---- play one game ----
		float board[9] = {};
		float mover = 1.00f;
		std::vector<step> steps;
		bool decisive = false; // true if the last move won, false if the game was a draw
		const bool vs_minimax = uni(rng) < hp::minimax_fraction;
		const float minimax_mark = (uni(rng) < 0.50f) ? 1.00f : -1.00f;

		for (int turn = 0; turn < 9; turn++) {
			std::vector<float> state(9);
			for (int i = 0; i < 9; i++) state[i] = board[i] * mover;

			int action;
			if (vs_minimax && mover == minimax_mark) {
				action = ttt::pick_minimax(board, mover, rng);
			}
			else if (uni(rng) < epsilon) {
				action = ttt::pick_random(state.data(), rng);
			}
			else {
				auto out = jeff.result(state).second;
				action = ttt::pick_greedy(out, state.data(), rng);
			}

			board[action] = mover;
			steps.push_back({ state, action });

			if (ttt::winner(board) != 0.00f) { decisive = true; break; }
			mover = -mover;
		}

		// learn from it, last move first so the terminal signal spreads backwards
		for (int k = int(steps.size()) - 1; k >= 0; k--) {
			float target;

			if (k == int(steps.size()) - 1) {
				target = decisive ? 1.00f : 0.00f;
			}
			else {
				// the opponent's position after my move = the state stored for their move
				const auto& next = steps[k + 1].state;
				auto next_out = jeff.result(next).second;

				float best = -1e9f;
				for (int a = 0; a < 9; a++) if (next[a] == 0.00f) best = std::max(best, next_out[a]);

				target = -hp::gamma * best;
			}

			auto [hidden, outputs] = jeff.result(steps[k].state);
			jeff.rewire(steps[k].state, hidden, outputs, steps[k].action, target, lr);
		}

		// periodic evaluation, only overwrite the saved brain if it got no worse
		if ((episode + 1) % hp::eval_every == 0) {
			record mm1 = evaluate(jeff, opponent::minimax, 1.00f, hp::eval_games, rng);
			record mm2 = evaluate(jeff, opponent::minimax, -1.00f, hp::eval_games, rng);
			record rn1 = evaluate(jeff, opponent::random, 1.00f, hp::eval_games, rng);
			record rn2 = evaluate(jeff, opponent::random, -1.00f, hp::eval_games, rng);

			const int losses = mm1.loss + mm2.loss + rn1.loss + rn2.loss;

			std::cout << "episode " << (episode + 1) << "  eps " << epsilon << "  lr " << lr << "\n"
				<< "  vs minimax  first W/D/L " << mm1.win << "/" << mm1.draw << "/" << mm1.loss
				<< "   second W/D/L " << mm2.win << "/" << mm2.draw << "/" << mm2.loss << "\n"
				<< "  vs random   first W/D/L " << rn1.win << "/" << rn1.draw << "/" << rn1.loss
				<< "   second W/D/L " << rn2.win << "/" << rn2.draw << "/" << rn2.loss << "\n";

			if (losses <= best_losses) {
				best_losses = losses;
				jeff.save();
				std::cout << "  saved (total losses " << losses << ")\n";
			}
		}
	}

	std::cout << "done. best brain is in mem/ (fewest total losses: " << best_losses << ")\n";
}

#endif
