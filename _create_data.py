import numpy as np
import pandas as pd



def get_length(data: list[int] | pd.Series) -> None:
    if isinstance(data, list):
        data = pd.Series(data)
    print(data.describe(percentiles = np.arange(0.9, 1., 0.01)))