# Sunlight - Your AI Friend
Sunlight is your AI Friend that learns from you while playing games.

## 📁 Project Structure

```
SUNLIGHT/
│
├── .vscode/
│   └── settings.json          # VS Code workspace settings
│
├── bc_dataset/
│   ├── episode_0000.npz       # Recorded gameplay episodes
│   ├── episode_0001.npz
│   ├── episode_0002.npz
│   ├── episode_0003.npz
│   ├── episode_0004.npz
│   └── episode_0005.npz
│
├── scripts/
│   └── setup_project.bat      # Project setup script
│
├── .gitignore                 # Files excluded from Git
├── bc_model.pt                # Trained behavioural cloning model
├── play_bc_minecraft.py       # Runs the model in Minecraft
├── record_demos.py            # Records gameplay demonstrations
├── train_bc.py                # Trains the model using recorded data
└── README.md                  # Project documentation
```

## 📂 Main Components
- bc_dataset/ – Stores recorded gameplay episodes used for training.
- scripts/ – Contains scripts for setting up the project.
- bc_model.pt – Stores the trained AI model.
- record_demos.py – Used to collect gameplay demonstrations.
- train_bc.py – Handles training the AI using the collected demonstrations.
- play_bc_minecraft.py – Runs the trained AI model in Minecraft.

## 🚀 Getting Started
1. Run scripts/setup_project.bat to set up the project.
2. Use record_demos.py to collect gameplay demonstrations.
3. Run train_bc.py to train the model.
4. Run play_bc_minecraft.py to test the trained model in Minecraft.

## 🎯 Goal
The goal of Sunlight is to create an AI companion that learns from your gameplay, gradually understanding how you play and becoming your own AI friend.