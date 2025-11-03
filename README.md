# Machine-learning-hackathon
# Hackman: A Hybrid HMM + DQN Hangman Agent

This project is a submission for the *UE23CS352A: Machine Learning Hackathon* from the Department of Computer Science Engineering at PES University.

The challenge, "Hackman," required us to build an intelligent Hangman assistant. The goal was not just to win, but to do so with maximum efficiency by minimizing wrong and repeated guesses.

To solve this, we implemented the mandated hybrid system:
1.  *Part 1: A Hidden Markov Model (HMM)* to act as a probabilistic "intuition".
2.  *Part 2: A Reinforcement Learning (RL) Agent* to act as the "brain" or decision-maker.

## Our Approach

### Part 1: The "Intuition" - Hidden Markov Model (HMM)
The HMM's purpose is to analyze the current game state (e.g., _ P P _ E) and provide a probability distribution over the remaining letters.

* *Corpus:* The HMM was trained exclusively on the provided corpus.txt file, containing 50,000 words.
* *Design (Handling HMM Complexity):* To handle words of different lengths, we trained *separate HMMs for each word length*.
* *Implementation:* For each word length (e.g., all 5-letter words), we calculated:
    * **Prior Probabilities (pi):** The probability of each letter being the first letter.
    * **Transition Probabilities (A):** The probability of one letter following another (a bigram model).
    * **End Probabilities (E):** The probability of each letter being the last letter.
* *Output:* This HMM provides a probability vector that serves as a crucial feature for our RL agent. If an HMM for a specific length is unavailable (due to insufficient samples), the system intelligently falls back to using global unigram (letter frequency) probabilities.

### Part 2: The "Brain" - Deep Q-Network (DQN) Agent
The "brain" is a Reinforcement Learning agent that takes the HMM's probabilities and other game data to select the optimal letter to guess. We chose a *Deep Q-Network (DQN)*, as our state representation is too complex for a simple Q-table.

* **Environment (HangmanEnv):** We built a custom Python class to simulate the Hangman game. It manages the secret word, lives, and guessed letters, and provides rewards to the agent.
* *State Representation:* The agent's state is a *109-dimension vector* containing:
    1.  *Guessed Letters:* A 26-dim binary vector.
    2.  *HMM Probabilities:* The 26-dim probability vector from our HMM.
    3.  *Unigram Probabilities:* A 26-dim vector of global letter frequencies (used as a fallback).
    4.  *Lives Left:* A 1-dim normalized value (e.g., 6/6 = 1.0).
    5.  *Masked Word:* A 30-dim binary vector representing the word's structure (0 for _, 1 for a revealed letter).
* *Actions:* The agent can choose any of the 26 letters. Our act function intelligently masks invalid actions (letters already guessed) so the agent only chooses from valid moves.
* *Reward Function:* This was critical. We designed our rewards to directly mirror the hackathon's scoring formula to guide the agent toward the optimal strategy:
    * *Win Game:* +20,000 (High terminal reward)
    * *Lose Game:* -20,000 (High terminal penalty)
    * *Wrong Guess:* -5 (Directly matches the score penalty)
    * *Repeated Guess:* -2 (Directly matches the score penalty)
    * *Correct Guess:* +1 (A small positive signal for making progress)

## Training and Evaluation

1.  *Training:* The DQN agent was trained by playing *50,000 episodes* (games) against itself using words from corpus.txt. It used an *epsilon-greedy* strategy, starting with 100% exploration (random guesses) and decaying to 0.1% exploration, allowing it to exploit its learned Q-value function.

2.  *Evaluation:* The final trained model (hangman_trained_dqn.pth) was evaluated by playing *2,000 games* against the provided test.txt file, as specified in the rules.

3.  *Final Score:* The agent's performance was calculated using the official hackathon formula:

    Final Score = (Success Rate * 2000) - (Total Wrong Guesses * 5) - (Total Repeated Guesses * 2)

## How to Run
1.  Ensure you have the required libraries: numpy, torch, pandas, and matplotlib.
2.  Place the corpus.txt and test.txt files in the paths specified by the CORPUS_FILE and TEST_FILE variables.
3.  Execute the Python script.

The script will automatically:
* Load the corpus and train all HMMs.
* Initialize the DQNAgent and HangmanEnv.
* Run the complete 50,000-episode training loop (this may take some time).
* Save the trained model weights to hangman_trained_dqn.pth.
* Load the new model and run the 2,000-game evaluation.
* Print the *Final Score* and all contributing metrics (Success Rate, Wrong Guesses, Repeated Guesses).
* Display a plot of the agent's reward over time.
