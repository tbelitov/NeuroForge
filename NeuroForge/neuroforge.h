#pragma once
#include <vector>
#include <random>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <cmath>
#include <utility>
#include <stdexcept>

namespace nrf {

	struct math {
		inline static float sigmoid(float x) {
			return 1.00f / (1.00f + std::exp(-x));
		}
	};

	/*
		One hidden layer MLP.
			hidden  = sigmoid(w_ih * input  + b_h)
			outputs = tanh   (w_ho * hidden + b_o)      -> every output lives in [-1, 1]

		Brains are stored by name in ./mem/<name>.nrf (relative to the working directory).
	*/
	class network {
	private:
		std::string name;

		struct dimensions {
			int inputs;
			int hidden;
			int outputs;
		} d;

		struct weights {
			std::vector<std::vector<float>> w_ih;
			std::vector<std::vector<float>> w_ho;
		} w;

		struct bias {
			std::vector<float> b_h;
			std::vector<float> b_o;
		} b;

		math m;

		std::default_random_engine generate{ std::random_device{}() };
		std::uniform_real_distribution<float> unit{ -1.00f, 1.00f };

		std::filesystem::path path() const {
			return std::filesystem::current_path() / "mem" / (name + ".nrf");
		}

		inline void random();
		inline bool load();

	public:
		network(int i, int h, int o, const std::string& brain_name = "jeff")
			: name(brain_name), d{ i, h, o } {

			w.w_ih.assign(d.hidden, std::vector<float>(d.inputs));
			w.w_ho.assign(d.outputs, std::vector<float>(d.hidden));
			b.b_h.assign(d.hidden, 0.00f);
			b.b_o.assign(d.outputs, 0.00f);

			if (!load()) {
				std::cout << "[nrf] no usable brain at " << path().string()
					<< " -> created a fresh random one\n";
				random();
				save();
			}
		}

		inline void save() const;
		inline void lobotomize();

		inline std::pair<std::vector<float>, std::vector<float>> result(const std::vector<float>& inputs) const;

		// One backprop step that only touches the output for `action`, pulling it towards `target`.
		// `inputs`, `hidden`, `outputs` must come from result() on the same inputs.
		// Does NOT write to disk, call save() yourself.
		inline void rewire(
			const std::vector<float>& inputs,
			const std::vector<float>& hidden,
			const std::vector<float>& outputs,
			int action, float target, float lr);
	};

	// Xavier-style init: weights scaled by layer size, biases start at zero
	inline void network::random() {
		const float lim_ih = std::sqrt(6.00f / float(d.inputs + d.hidden));
		const float lim_ho = std::sqrt(6.00f / float(d.hidden + d.outputs));

		for (int i = 0; i < d.hidden; i++) {
			for (int j = 0; j < d.inputs; j++) w.w_ih[i][j] = unit(generate) * lim_ih;
			b.b_h[i] = 0.00f;
		}

		for (int i = 0; i < d.outputs; i++) {
			for (int j = 0; j < d.hidden; j++) w.w_ho[i][j] = unit(generate) * lim_ho;
			b.b_o[i] = 0.00f;
		}
	}

	inline void network::save() const {
		std::error_code ec;
		std::filesystem::create_directories(path().parent_path(), ec);

		// write to a temp file first so a crash mid-write can't corrupt the brain
		std::filesystem::path tmp = path();
		tmp += ".tmp";

		{
			std::ofstream file(tmp);
			if (!file.is_open()) {
				std::cout << "[nrf] could not write " << tmp.string() << "\n";
				return;
			}

			file << std::setprecision(9);
			file << "nrf2\n";

			file << "dimensions\n";
			file << d.inputs << " " << d.hidden << " " << d.outputs << "\n";

			file << "weights_ih\n";
			for (const auto& row : w.w_ih) {
				for (float val : row) file << val << " ";
				file << "\n";
			}

			file << "weights_ho\n";
			for (const auto& row : w.w_ho) {
				for (float val : row) file << val << " ";
				file << "\n";
			}

			file << "bias_h\n";
			for (float val : b.b_h) file << val << " ";
			file << "\n";

			file << "bias_o\n";
			for (float val : b.b_o) file << val << " ";
			file << "\n";
		}

		std::filesystem::rename(tmp, path(), ec);
		if (ec) std::cout << "[nrf] could not replace " << path().string() << ": " << ec.message() << "\n";
	}

	// Returns false (and leaves the network untouched) if the file is missing, from an
	// older format, a different size than config, or truncated.
	inline bool network::load() {
		std::ifstream file(path());
		if (!file.is_open()) return false;

		std::string tag, label;
		file >> tag;
		if (tag != "nrf2") {
			std::cout << "[nrf] " << path().string() << " is an old/unknown format, ignoring it\n";
			return false;
		}

		int i = 0, h = 0, o = 0;
		file >> label >> i >> h >> o;
		if (!file || i != d.inputs || h != d.hidden || o != d.outputs) {
			std::cout << "[nrf] " << path().string() << " has different layer sizes than the config, ignoring it\n";
			return false;
		}

		weights tw;
		bias tb;
		tw.w_ih.assign(d.hidden, std::vector<float>(d.inputs));
		tw.w_ho.assign(d.outputs, std::vector<float>(d.hidden));
		tb.b_h.assign(d.hidden, 0.00f);
		tb.b_o.assign(d.outputs, 0.00f);

		file >> label;
		for (auto& row : tw.w_ih) for (float& val : row) file >> val;
		file >> label;
		for (auto& row : tw.w_ho) for (float& val : row) file >> val;
		file >> label;
		for (float& val : tb.b_h) file >> val;
		file >> label;
		for (float& val : tb.b_o) file >> val;

		if (!file) {
			std::cout << "[nrf] " << path().string() << " is truncated/corrupt, ignoring it\n";
			return false;
		}

		w = std::move(tw);
		b = std::move(tb);
		return true;
	}

	inline void network::lobotomize() {
		random();
		save();
	}

	inline std::pair<std::vector<float>, std::vector<float>> network::result(const std::vector<float>& inputs) const {
		if (int(inputs.size()) != d.inputs) throw std::invalid_argument("nrf::network::result: wrong input size");

		std::vector<float> hidden(d.hidden);

		for (int i = 0; i < d.hidden; i++) {
			float sum = b.b_h[i];
			for (int j = 0; j < d.inputs; j++) sum += inputs[j] * w.w_ih[i][j];
			hidden[i] = m.sigmoid(sum);
		}

		std::vector<float> outputs(d.outputs);

		for (int i = 0; i < d.outputs; i++) {
			float sum = b.b_o[i];
			for (int j = 0; j < d.hidden; j++) sum += hidden[j] * w.w_ho[i][j];
			outputs[i] = std::tanh(sum);
		}

		return std::make_pair(hidden, outputs);
	}

	inline void network::rewire(
		const std::vector<float>& inputs,
		const std::vector<float>& hidden,
		const std::vector<float>& outputs,
		int action, float target, float lr) {

		// only the chosen output has an error, every other output is left alone
		// tanh'(x) = 1 - tanh(x)^2
		const float output_delta = (target - outputs[action]) * (1.00f - outputs[action] * outputs[action]);

		// push the error back through the OLD w_ho before touching it
		std::vector<float> hidden_delta(d.hidden);
		for (int i = 0; i < d.hidden; i++) {
			const float hidden_error = output_delta * w.w_ho[action][i];
			hidden_delta[i] = hidden_error * hidden[i] * (1.00f - hidden[i]);
		}

		for (int j = 0; j < d.hidden; j++) w.w_ho[action][j] += lr * output_delta * hidden[j];
		b.b_o[action] += lr * output_delta;

		for (int i = 0; i < d.hidden; i++) {
			for (int j = 0; j < d.inputs; j++) w.w_ih[i][j] += lr * hidden_delta[i] * inputs[j];
			b.b_h[i] += lr * hidden_delta[i];
		}
	}
}
