# Rivulet
Rivulet is an inference engine built for machines that shouldn't be able to run modern large models, but can. Instead of loading a whole model into memory, Rivulet streams it through your hardware one layer at a time, optimizing for the fastest possible layer loading. Your RAM is spent on what matters: a large context window.

Runs on 4GB RAM and 4GB VRAM (or less)
Layer-by-layer weight streaming instead of full-model residency
Large context kept in system RAM
Built for big MoE and dense models alike
