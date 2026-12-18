"""Tokenizer and packed inputs for the published BankShot scorer."""
import json
import unicodedata

import numpy as np


def normalized_words(value):
    # Basic WordPiece normalization for the frozen English replay.
    word=[]
    for code in unicodedata.normalize("NFD",value.lower()):
        category=unicodedata.category(code)
        if category=="Mn":
            continue
        if code.isspace() or category.startswith("Z"):
            word.append(" ")
        elif category in ("Cc","Cf"):
            continue
        elif 0x21<=ord(code)<=0x2f or 0x3a<=ord(code)<=0x40 or 0x5b<=ord(code)<=0x60 or 0x7b<=ord(code)<=0x7e or category.startswith("P"):
            word.append(" "+code+" ")
        else:
            word.append(code)
    return "".join(word).split()


class InputTokens:
    def __init__(self, root):
        self.words=json.loads((root / "wordpiece-vocab.json").read_text(encoding="utf-8"))
        self.vectors=np.load(root / "token-table.npy",allow_pickle=False).astype(np.float32)

    def split(self,piece):
        out=[]
        begin=0
        while begin<len(piece):
            end=len(piece)
            while end>begin:
                token=piece[begin:end]
                if begin:
                    token="##"+token
                if token in self.words:
                    out.append(self.words[token])
                    break
                end-=1
            if end==begin:
                return [self.words["[UNK]"]]
            begin=end
        return out

    def features(self,text):
        tokens=[p for term in normalized_words(text) for p in self.split(term)][:46]
        joined=[self.words["[CLS]"]]+tokens+[self.words["[SEP]"]]
        count=len(joined)
        field=np.zeros((1,64,1,48),dtype=np.float32)
        field[0,:,0,:count]=self.vectors[joined].T
        mask=np.zeros((1,1,1,48),dtype=np.float32)
        mask[..., :count]=1.
        return {"token_vectors":field,"token_mask":mask}
