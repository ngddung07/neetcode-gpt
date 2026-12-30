import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class NLPPreprocessing:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        N = len(positive)
        pos_arr = []
        neg_arr = []
        unique_words = set()
        for i in range(N):
            # 1. Convert each string array to an array of arrays
            pos_str_to_arr = positive[i].split(" ")
            pos_arr.append(pos_str_to_arr)
            neg_str_to_arr = negative[i].split(" ")
            neg_arr.append(neg_str_to_arr)
            # 2. Build vocabulary: collect all unique words,
            for word in pos_str_to_arr:
                unique_words.add(word)
            for word in neg_str_to_arr:
                unique_words.add(word) 
        # sort them,        
        sorted_words = sorted(list(unique_words))
        # assign integer IDs starting at 1.
        words_ID = {word: idx + 1.0 for idx, word in enumerate(sorted_words)} 
        # 3. Encode each sentence by replacing words with their IDs
        for i in range(N):
            pos_arr[i] = torch.tensor([words_ID[word] for word in pos_arr[i]])
            neg_arr[i] = torch.tensor([words_ID[word] for word in neg_arr[i]])
        # 4. Merge two arrays
        # 5. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        output = nn.utils.rnn.pad_sequence(pos_arr + neg_arr, batch_first=True)
        return output
