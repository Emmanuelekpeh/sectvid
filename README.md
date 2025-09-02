# AI Mushroom Body Video Generator

This project is an implementation of a small-scale video generation model inspired by the architecture of the insect brain's mushroom body. It leverages sparse coding, neuromodulation, and plasticity to learn and generate simple video sequences.

## Core Concepts

- **Kenyon Cells (KC):** A layer that creates a sparse, high-dimensional representation of multi-modal inputs through coincidence detection.
- **Mushroom Body Output Neurons (MBON):** A decision-making layer that integrates signals from the KC layer. Its weights are plastic.
- **Plasticity:** The model features both fast (ephemeral) and slow (structural) weight changes.
- **Dream/Replay:** An offline process to reinforce learned patterns and explore new ones.

## How to Run

1.  Install dependencies: `pip install -r requirements.txt`
2.  Run the main script: `python main.py`
