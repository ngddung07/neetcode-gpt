from typing import List, Dict

class TokenizerUtils:
    def tokenize_numbers(self, numbers: List[int], vocab: Dict[str, int]) -> List[List[str]]:
        # Tokenize each number using greedy left-to-right longest match.
        # Return a list of token lists showing how each number gets split.
        output = []
        for num in numbers:
            str_num = str(num)
            n = len(str_num)
            idx = 0
            token = []
            while idx < n:
                end = n
                while end > idx + 1 and str_num[idx:end] not in vocab:
                    end -= 1
                token.append(str_num[idx:end])
                idx = end
            output.append(token)
        return output


    def count_tokens(self, text: str, vocab: Dict[str, int]) -> int:
        # Count how many tokens the text uses with greedy tokenization.
        # Use greedy left-to-right longest match.
        n = len(text)
        idx = 0
        count = 0
        while idx < n:
            end = n
            while end > idx + 1 and text[idx:end] not in vocab:
                end -= 1
            idx = end
            count += 1
        return count


    def fertility_score(self, text: str, vocab: Dict[str, int]) -> float:
        # Compute tokens-per-word ratio (fertility).
        # Higher = more expensive and less efficient.
        # Round to 4 decimal places.
        return round(self.count_tokens(text, vocab) / len(text.split(" ")), 4)
