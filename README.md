# Stock Prediction

Stock price prediction using LSTM neural networks with TensorFlow/Keras. Fetches historical data from Yahoo Finance and trains bidirectional or unidirectional LSTM models to forecast future stock prices.

## Structure

| Folder/File | Description |
|---|---|
| `v1/` | Main prediction pipeline with LSTM model |
| `v1/s_predict_1.py` | Core LSTM-based stock predictor |
| `v1/yahoo_data.py` | Yahoo Finance data utility |

## Requirements

```
tensorflow
scikit-learn
yahoo-fin
numpy
pandas
matplotlib
```

```bash
pip install tensorflow scikit-learn yahoo-fin numpy pandas matplotlib
```

## Usage

```bash
cd v1
python s_predict_1.py
```

### Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `N_STEPS` | 50 | Sequence length (window size) |
| `LOOKUP_STEP` | 15 | Days ahead to predict |
| `EPOCHS` | 500 | Training epochs |
| `BATCH_SIZE` | 64 | Batch size |
| `UNITS` | 256 | LSTM neurons per layer |
| `N_LAYERS` | 2 | Number of LSTM layers |
| `DROPOUT` | 0.4 | Dropout rate |
| `BIDIRECTIONAL` | False | Use bidirectional LSTM |
| `ticker` | `UNP` | Stock ticker symbol |

Parameters can be modified directly in `s_predict_1.py`.

## Output

- **Model weights** saved to `results/`
- **TensorBoard logs** saved to `logs/`
- **CSV results** saved to `csv-results/`

View training progress with TensorBoard:
```bash
tensorboard --logdir="logs"
```

## Metrics

The model reports:
- Predicted future price
- Loss (Huber loss)
- Mean Absolute Error
- Accuracy score (% of profitable trades)
- Total buy/sell profit
- Profit per trade
