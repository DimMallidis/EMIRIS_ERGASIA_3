#pragma once

#include "verify_config.hpp" // PrepareConfig

// runs verify prepare, which fills the cache folder for every later verify run
// writes images.tsv, local.f32, vocab.f32 and bovw.f32, then runs neural.py dino which writes dino.f32
// old outputs are deleted once the inputs are checked, so files of two different runs cannot be mixed
// prints the time of every stage at the end
// throws error if an input or neural.py is missing or if a stage fails
void prepareCache(const PrepareConfig& config);
