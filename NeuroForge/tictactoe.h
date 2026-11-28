#pragma once
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

/*
	Board convention everywhere: 9 floats, 0 = empty.
	Training and play both show the network the board FROM THE MOVER'S POINT OF VIEW:
	own pieces = +1, opponent pieces = -1. That's what lets one brain play either side.
*/
namespace ttt {

	inline constexpr int lines[8][3] = {
		{0,1,2}, {3,4,5}, {6,7,8},
		{0,3,6}, {1,4,7}, {2,5,8},
		{0,4,8}, {2,4,6}
	};

	// +1 / -1 = that mark has three in a row, 0 = nobody (yet)
	inline float winner(const float* b) {
		for (const auto& l : lines) {
			if (b[l[0]] != 0.00f && b[l[0]] == b[l[1]] && b[l[0]] == b[l[2]]) return b[l[0]];
		}
		return 0.00f;
	}

	inline bool full(const float* b) {
		for (int i = 0; i < 9; i++) if (b[i] == 0.00f) return false;
		return true;
	}

	inline int pick_random(const float* b, std::default_random_engine& rng) {
		std::vector<int> legal;
		for (int i = 0; i < 9; i++) if (b[i] == 0.00f) legal.push_back(i);
		return legal[std::uniform_int_distribution<int>(0, int(legal.size()) - 1)(rng)];
	}

	// best legal square by network output, exact ties broken randomly
	// (this is what stops him always picking the same one of four identical corners)
	inline int pick_greedy(const std::vector<float>& out, const float* b, std::default_random_engine& rng) {
		const float eps = 1e-6f;
		float best = -1e9f;
		std::vector<int> cands;
		for (int i = 0; i < 9; i++) {
			if (b[i] != 0.00f) continue;
			if (out[i] > best + eps) { best = out[i]; cands.assign(1, i); }
			else if (out[i] >= best - eps) cands.push_back(i);
		}
		return cands[std::uniform_int_distribution<int>(0, int(cands.size()) - 1)(rng)];
	}

	// perfect play. b holds absolute marks, `player` (+1/-1) is to move.
	// returns +1 if player wins with best play, 0 draw, -1 loss
	inline int solve(float* b, float player) {
		const float w = winner(b);
		if (w != 0.00f) return (w == player) ? 1 : -1;
		if (full(b)) return 0;

		int best = -2;
		for (int i = 0; i < 9; i++) {
			if (b[i] != 0.00f) continue;
			b[i] = player;
			best = std::max(best, -solve(b, -player));
			b[i] = 0.00f;
			if (best == 1) break;
		}
		return best;
	}

	// a random one of the perfect moves (so evaluation games aren't all identical)
	inline int pick_minimax(float* b, float player, std::default_random_engine& rng) {
		bool empty = true;
		for (int i = 0; i < 9; i++) if (b[i] != 0.00f) empty = false;
		if (empty) return pick_random(b, rng); // every opening draws, skip the slow search

		int best = -2;
		std::vector<int> cands;
		for (int i = 0; i < 9; i++) {
			if (b[i] != 0.00f) continue;
			b[i] = player;
			const int v = -solve(b, -player);
			b[i] = 0.00f;
			if (v > best) { best = v; cands.assign(1, i); }
			else if (v == best) cands.push_back(i);
		}
		return cands[std::uniform_int_distribution<int>(0, int(cands.size()) - 1)(rng)];
	}
}
