#pragma once

/*
	Exactly one mode is active per build:
		NRF_LOBOTOMIZE  wipes Jeff's brain (mem/jeff.nrf) back to random weights
		NRF_TRAIN       trains Jeff by self-play, evaluates him, saves the best brain
		NRF_PLAY        lets you play against Jeff (needs a trained brain in mem/)

	To pick a mode, uncomment ONE of the lines below.

	If you define nothing, the build defaults to NRF_PLAY.
*/

//#define NRF_LOBOTOMIZE
//#define NRF_TRAIN
//#define NRF_PLAY

#if !defined(NRF_LOBOTOMIZE) && !defined(NRF_TRAIN) && !defined(NRF_PLAY)
	#define NRF_PLAY
#endif

#if (defined(NRF_LOBOTOMIZE) + defined(NRF_TRAIN) + defined(NRF_PLAY)) != 1
	#error "Define exactly one of NRF_LOBOTOMIZE, NRF_TRAIN, NRF_PLAY"
#endif
