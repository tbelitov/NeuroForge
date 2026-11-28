#include "mode.h"
#include "global_config.h"

#ifdef NRF_PLAY

#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <random>
#include "neuroforge.h"
#include "tictactoe.h"

/*
	Board holds +1 for jeff (O) and -1 for the player (X)
	Jeff is always +1, so the board is already from his point of view
*/

namespace {

	void clear_screen() { //console reset
		std::cout << "\033[2J\033[1;1H";
		std::cout.flush();
	}

	void heading(bool jeff_first) {
		if (jeff_first) std::cout << "JEFF (O) VS PLAYER (X)\nJEFF IS FIRST!\n";
		else            std::cout << "PLAYER (X) VS JEFF (O)\nPLAYER IS FIRST!\n";
	}

	void grid(const float* b) {
		for (int r = 0; r < 3; r++) {
			std::cout << "|";
			for (int c = 0; c < 3; c++) {
				const float v = b[r * 3 + c];
				std::cout << (v == 0.00f ? 'e' : (v > 0.00f ? 'O' : 'X')) << "|";
			}
			std::cout << "\n";
		}
	}

	void redraw(const float* b, bool jeff_first) {
		clear_screen();
		heading(jeff_first);
		grid(b);
	}

	// asks for row col (0-2 each) until the move is legal. returns -1 if input ended or player typed q
	int ask_move(const float* b) {
		std::string line;
		while (true) {
			std::cout << "Your move (row col, 0-2, q to quit): " << std::flush;
			if (!std::getline(std::cin, line) || line == "q" || line == "Q") return -1;

			std::stringstream ss(line);
			int row, col;
			if (!(ss >> row >> col)) { std::cout << "Type two numbers, like: 1 1\n"; continue; }
			if (row < 0 || row > 2 || col < 0 || col > 2) { std::cout << "Numbers must be between 0 and 2.\n"; continue; }
			if (b[row * 3 + col] != 0.00f) { std::cout << "That square is taken.\n"; continue; }

			return row * 3 + col;
		}
	}
}

int main() {
	nrf::network jeff(config::input, config::hidden, config::output);
	std::default_random_engine rng{ std::random_device{}() };

	float board[9] = {};
	const bool jeff_first = std::uniform_int_distribution<int>(0, 1)(rng) == 0;

	for (int turn = 0; turn < 9; turn++) {
		redraw(board, jeff_first);

		const bool jeff_turn = ((turn % 2 == 0) == jeff_first);

		if (jeff_turn) {
			std::vector<float> state(board, board + 9);
			auto out = jeff.result(state).second;
			const int action = ttt::pick_greedy(out, board, rng);
			board[action] = 1.00f;
		}
		else {
			const int action = ask_move(board);
			if (action < 0) { std::cout << "Bye.\n"; return 0; }
			board[action] = -1.00f;
		}

		const float w = ttt::winner(board);
		if (w != 0.00f || ttt::full(board)) {
			redraw(board, jeff_first);
			if (w > 0.00f)      std::cout << "JEFF WINS!\n";
			else if (w < 0.00f) std::cout << "PLAYER WINS!\n";
			else                std::cout << "IT'S A DRAW!\n";
			return 0;
		}
	}
}

#endif
