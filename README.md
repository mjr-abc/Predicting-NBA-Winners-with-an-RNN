# Predicting NBA Winners with an RNN
 
Can a neural network predict NBA games better than simple team ratings? My model reads the last 10 games
of both teams and predicts, before tip-off, the probability that the home team wins.
 
Malte Jessen-Richardsen, course project for APS360 (Deep Learning), University of Toronto, Fall 2026
 
## What I found
 
1. The neural network predicts slightly better than a logistic regression on averaged recent games
   (log-loss 0.6126 vs. 0.6150, a small but significant difference).
2. The order of the games hardly matters. The same network trained on averages is almost as good (0.6131).
3. Home teams have won less often since 2020. Correcting for this helped more than replacing the simplest
   model with the neural network.
 
## Model
 
![Overview of the model](reports/figures/model_overview.png)
 
Each game is described by 16 values, such as shooting, rebounds, turnovers and rest days. An LSTM
summarizes the offense and defense of each team, and a bilinear layer compares them with each other.
 
## Data
 
The data are ESPN box scores, split by season. Every prediction uses only earlier games, and the models
were frozen before the final test (tag `frozen-models`).
 
| Data       | Seasons                  | Games  | Used for                     |
|------------|--------------------------|--------|------------------------------|
| Training   | 2000/01 to 2015/16       | 16,753 | training the models          |
| Validation | 2016/17 to 2018/19       | 3,221  | choosing the settings        |
| Re-fit     | 2021/22                  | 1,073  | adjusting the home advantage |
| Test       | 2022/23 to 2025/26       | 4,300  | final results                |
| New games  | 2026/27 until 5 December | 173    | extra test on unseen games   |
 
The seasons 2019/20 and 2020/21 are left out because of COVID-19.
 
## Results
 
A lower log-loss is better. The 173 new games are too few to tell the models apart.
 
| Model                                   | Test log-loss | Test accuracy | New log-loss | New accuracy |
|-----------------------------------------|---------------|---------------|--------------|--------------|
| Home team (same chance in every game)   | 0.6881        | 55.1%         | 0.6943       | 51.4%        |
| (1) Net ratings and rest days           | 0.6156        | 65.5%         | 0.6588       | 65.3%        |
| (2) Averages of recent games            | 0.6150        | 65.3%         | 0.6607       | 65.3%        |
| (3) LSTM                                | 0.6134        | 65.5%         | 0.6570       | 65.9%        |
| (4) LSTM + bilinear layer (main model)  | **0.6126**    | 65.2%         | **0.6560**   | 65.3%        |
 
The main limitation is that the model does not know about injuries or rested players.
 
## How to run it
 
```
pip install -r requirements.txt
python src/download_data.py
python src/build_games.py
python src/build_sequences.py
python src/evaluate.py test        # or: new
python src/control_average.py      # check on the order of the games
```
 