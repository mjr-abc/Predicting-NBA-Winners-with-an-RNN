# Predicting NBA Winners with an RNN

APS360 (University of Toronto, Fall 2026) course project by Malte Jessen-Richardsen.

The goal is to predict the winner of NBA regular-season games before tip-off. Each team is
represented by a sequence of its last *m* games: its offense, the defense it played and its
rest days. A shared-weight LSTM encodes both teams' sequences, and a bilinear layer compares
the home team's offense with the away team's defense, and the reverse.

# Current Status

This repository reflects the current status at the **progress report** (November 2026): data processing,
two logistic-regression baselines, and a first version of the primary model (shared LSTM with a
bilinear matchup layer). The code will be updated for the final report.