"""Module 1 Part 2: conditional WaveGAN (WGAN-GP) for minority-class waveform synthesis.

Sub-modules
-----------
utils      config loading, seeding, device, hashing
splits     official / strict patient-wise protocols + patient-wise validation split
analysis   class-imbalance analysis (aggregate statistics only)
dataset    memory-mapped waveform Dataset + class-balanced DataLoader, leakage guards
models     conditional generator, conditional projection critic
losses     WGAN-GP critic / generator losses and gradient penalty
train      configurable, resumable training loop
memprobe   measure peak GPU memory for one training iteration
synthetic  synthetic-sample manifest schema and provenance
generate   write synthetic waveforms + manifest from a checkpoint

All GAN training uses training-split data only; see ``dataset.assert_training_only``.
"""
