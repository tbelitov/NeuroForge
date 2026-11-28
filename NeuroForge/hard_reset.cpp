#include "mode.h"
#include "global_config.h"

#ifdef NRF_LOBOTOMIZE

#include <iostream>
#include "neuroforge.h"

int main() {
	nrf::network jeff(config::input, config::hidden, config::output);
	jeff.lobotomize();
	std::cout << "Jeff has been lobotomized (mem/jeff.nrf is now random weights).\n";
}

#endif
