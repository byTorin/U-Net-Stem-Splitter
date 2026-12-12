# **Introduction**

This is a Stem Splitter, using U-Net Convolution Neural Network architecture.

The model is given a mixed audio file, and predicts the separated outputs for Drums, Bass, Vocals, and Accompaniment.

# **Dataset**

Dataset can be found here: https://sigsep.github.io/datasets/musdb.html

# **Implementation & Architecture**

Audio tracks (Native Instruments Stem Format .mp4) are converted to spectrogram using Short-Time Fourier Transform. Spectrograms are split up into 4 second chunks.

The U-Net Model:
- 4 Encoders
- 4 Decoders

Convolution Block:
- Conv2d (time, frequency)
- GroupNorm
- ReLU activation
- Conv2d
- GroupNorm
- ReLU activation

Dimensions [channels, frequency bins, time samples]
- Input [4, 1025, 344]
- Bottleneck [256 x 64 x 21]
- Output [16, 1025, 344]

# **Results**

The drum target sounds decent, but the bass is empty and vocals are distorted.
Improvements can be made by using separate loss functions for each target, to allow the model to update weights based on the loss of the targets themselves rather than the loss of the whole input file.
Training can be improved, I trained over 50 epochs and continued seeing improvement.
The musdb18-hq dataset would provide higher quality uncompressed training data, but I lack the computational power and data storage.
