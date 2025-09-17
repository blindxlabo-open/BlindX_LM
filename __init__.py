from argparse import ArgumentParser
import glob
import numpy as np
import os
import pandas as pd
import pickle
import random
from time import perf_counter
import torch
from tqdm import tqdm
from unicodedata import east_asian_width


def get_print_length(s: str):
    assert s is not None
    return sum(2 if east_asian_width(char) in 'FWA' else 1 for char in s)


def str_with_space(strs: list,
                   right: bool = False):
    assert strs is not None and all(isinstance(s, str) for s in strs)
    counts = [get_print_length(s) for s in strs]
    ret, max_count = [], max(counts)
    for s, count in zip(strs, counts):
        ret.append(' ' * (max_count - count) + s if right else s + ' ' * (max_count - count))
    return ret, counts, max_count