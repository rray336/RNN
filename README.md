# Minimal Character-level RNN Project

This project implements a minimal character-level Recurrent Neural Network (RNN) for text modeling and generation, based on the work of Andrej Karpathy and extended by Robert Munafo.

## Main Features

- **Training**: The RNN is trained on a text file (such as `input.txt`), learning character-level patterns.
- **Checkpointing**: Model weights and training state are periodically saved to a checkpoint file (e.g., `dat-input.npz`), allowing training to resume from the last saved state.
- **Sampling**: The trained model can generate novel text samples, which are saved to output files (e.g., `out-input.txt` and `smp-input.txt`).
- **Customization**: Parameters such as hidden size and sequence length can be set via command-line arguments.
- **Documentation**: The project includes a `README.txt` with usage instructions and background information.

## Usage

- Run `min-char-rnn-ckpt.py` to train the RNN on your chosen text file.
- Use the generated checkpoint files to resume training or to sample new text.

## Viewing Output in a Browser

You can view the generated output files in your web browser using the included minimal Flask web app:

1. Make sure Flask is installed:
   ```sh
   pip install flask
   ```
2. Run the web app:
   ```sh
   python view_output.py
   ```
3. Open your browser and go to [http://127.0.0.1:5000/](http://127.0.0.1:5000/)

This will show a list of available output files. Click any file to view its contents in the browser.

## Requirements

- Python 2.7
- NumPy

## Purpose

This project is intended for experimentation with basic RNNs for text generation at the character level.
