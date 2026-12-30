from typing import List


class Tokenizer:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # 1. Split corpus into a list of individual characters
        # 2. For each merge step:
        #    a. Count frequency of all adjacent token pairs
        #    b. Find the most frequent pair (break ties lexicographically)
        #    c. Merge all non-overlapping occurrences left to right
        #    d. Record the merge as [token_a, token_b]
        # 3. Return the list of merges performed
        N = len(corpus)
        # hashmap of {start: end} indices representing current characters
        char_idx = {i:i+1 for i in range(N)}
        output = []
        for i in range(num_merges):
            # hashmap of key as tuple of adjacent characters, value as array of (start, end) tuples
            adj_freq = {}
            start, mid = 0, char_idx[0]
            curr_str = corpus[start:mid]
            while mid < N:
                end = char_idx[mid]
                nxt_str = corpus[mid:end]
                if (curr_str, nxt_str) not in adj_freq:
                    adj_freq[(curr_str, nxt_str)] = []
                adj_freq[(curr_str, nxt_str)].append((start, end))
                start, mid = mid, end
                curr_str = nxt_str
            if adj_freq:
                max_key, max_arr = min(adj_freq.items(), key = lambda item: (-len(item[1]), item[0]))
                output.append(list(max_key))
                for period in max_arr:
                    char_idx[period[0]] = period[1]
        return output



