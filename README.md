# Image Super-Resolution via Iterative Refinement

[Paper](https://arxiv.org/pdf/2104.07636.pdf ) |  [Project](https://iterative-refinement.github.io/ )

## Brief

This is an adaptation of the github repo for the SR3 method: [https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement](https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement) for use in super-resolution of remote sensing data. For details in how to use this repo, follow the instructions on THAT repository. Here, we have made several adaptations to improve on the existing code-base:

- Super-resolution training in the wavelet-domain based on [DIWA](https://github.com/Brian-Moser/diwa), based on [this paper](https://arxiv.org/abs/2304.01994) for faster convergence and more detail in high frequencies. The new models and functions are implemented under the wave_modules directory, and need to be imported from there, if they need to be used.
- adaptive instance normalisation of output images with respect to the low-resolution input image
- mixed precision training and checkpointing for faster training and inference
- additional learning-rate schedulers
- updated dataloader for small image patches

## Disclaimer

The repo is still under development. Feel free to post issues, if you want to recommend improvements or have further questions.
