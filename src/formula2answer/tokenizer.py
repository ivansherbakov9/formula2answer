import re
import math
from typing import List, Tuple


class Tokenizer:
    """
    Tokenizer for the Formula2Answer model.
    Splits text tokens and decomposes numbers into (mantissa, exponent) format.
    """

    text_sym = list("$⚑*x⚐=(/)N") # N - for nums
    exp_sym = [f"E_{i}" for i in range(-9, 10)] # E_-9 ... E_9

    PAD_ID = 0
    PAD_TOKEN = "$"
    EOS_ID = 1
    EOS_TOKEN = "⚑"
    NUM_ID = 9
    NUM_TOKEN = "N"

    def __init__(self):
        self.tids2tok = {i: self.text_sym[i] for i in range(len(self.text_sym))}
        self.ttok2ids = {self.text_sym[i]: i for i in range(len(self.text_sym))}

        self.eids2tok = {i: self.exp_sym[i] for i in range(len(self.exp_sym))}
        self.etok2ids = {self.exp_sym[i]: i for i in range(len(self.exp_sym))}

        self.PAD_ID = self.ttok2ids[self.PAD_TOKEN]
        self.EOS_ID = self.ttok2ids[self.EOS_TOKEN]
        self.NUM_ID = self.ttok2ids[self.NUM_TOKEN]

    def compose(self, mant: float, exp_str: str) -> str:
        if exp_str == '$':
            return '$'

        exp = int(exp_str.split('_')[-1])

        num = mant * 10**exp

        return f"{num:.3f}".rstrip('0').rstrip('.')

    def decompose(self, num: float) -> Tuple[float, str]:
        if num == 0:
            return 0.0, 'E_0'

        exp = math.floor(math.log10(abs(num))) + 1

        mant = round(num/10**exp, 3)

        if abs(mant) >= 1:
            mant /= 10
            exp += 1

        return mant, f'E_{max(-9, min(exp, 9))}'

    def encode(self, text: str) -> Tuple[List[int], List[int], List[float], List[int]]:
        ids = []
        isn = [] # 0 - text, 1 - num
        mants = []
        exps = []

        for s in text.split():
            if re.fullmatch(r'[\-+]?\d+(?:\.\d+)?', s):
                m, e = self.decompose(float(s))
                ids.append(self.NUM_ID)
                isn.append(1)
                mants.append(m)
                exps.append(self.etok2ids.get(e, self.PAD_ID))
            else:
                ids.append(self.ttok2ids.get(s, self.PAD_ID))
                isn.append(0)
                mants.append(0.0)
                exps.append(-100)

        return ids, isn, mants, exps

    def decode(self,
               ids: List[int],
               isn: List[int],
               mants: List[float],
               exps: List[int]) -> str:
        tokens = []

        for i in range(len(ids)):
            if isn[i]:
                str_n = self.compose(mants[i],
                                     self.eids2tok.get(exps[i],
                                     self.PAD_TOKEN))
                tokens.append(
                    str_n if str_n[0] == '-' or str_n == '$' else "+"+str_n)
            else:
                tokens.append(self.tids2tok.get(ids[i], self.PAD_TOKEN))

        return " ".join(tokens)