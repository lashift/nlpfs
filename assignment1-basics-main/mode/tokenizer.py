import json
from struct import pack
import regex as re
from typing import Iterable,Iterator


class tokenizer:
    def __init__(self,vocab:dict[int,bytes],merges:list[tuple[bytes,bytes]],sepcial_token:list[str]|None=None):
        self.vocab=vocab
        self.merges=merges
        self.special_token=sepcial_token or []
        if self.special_token:
            self.special_token.sort(key=len,reverse=True)
        self.bytes2token={}
        for key,value in self.vocab.items():
            self.bytes2token[value]=key
        self.word2token={}
        self.merges_dict={k:v for v,k in enumerate(self.merges)}
        pass

    @classmethod
    def from_files(cls,vocab_filepath:str,merges_filepath:str,special_token:list[str]|None=None):
        with open(vocab_filepath,'r',encoding='utf-8') as f:
            vocab=json.load(f)
        with open(merges_filepath,'r',encoding='utf-8') as f:
            merge=json.load(f)
        original_vocab={}
        for key,value in vocab.items():
            original_vocab[int(key)]=bytes.fromhex(value)
        original_merge=[]
        for it in merge:
            original_merge.append((bytes.fromhex(it[0]),bytes.fromhex(it[1])))

        return cls(original_vocab,original_merge,special_token)

    def encode_pretoken(self,word:str)->list[int]:
        word_int=list(word.encode('utf-8'))
        word_byte=[]
        for it in word_int:
            word_byte.append(self.bytes2token[bytes([it])])
        if word in self.word2token:
            return self.word2token[word]

        # for pair in self.merges:
        #     skip=0
        #     new_word=[]
        #     for i in range(len(word_byte)-1):
        #         if skip==1:
        #             skip=0
        #             continue
        #         if (self.vocab[word_byte[i]],self.vocab[word_byte[i+1]])==pair:
        #             skip=1
        #             new_word.append(self.bytes2token[pair[0]+pair[1]])
        #             continue
        #         new_word.append(word_byte[i])
        #     if skip==0 and len(word):
        #         new_word.append(word_byte[-1])
        #     word_byte=new_word[:]
        pair_now=None
        index_now=len(self.vocab)
        for i in range(len(word_byte)-1):
            if (self.vocab[word_byte[i]],self.vocab[word_byte[i+1]]) in self.merges_dict:
                if self.merges_dict[(self.vocab[word_byte[i]],self.vocab[word_byte[i+1]])]<index_now:
                    index_now=self.merges_dict[(self.vocab[word_byte[i]],self.vocab[word_byte[i+1]])]
                    pair_now=(self.vocab[word_byte[i]],self.vocab[word_byte[i+1]])

        while pair_now:
            skip=0
            new_word=[]
            for i in range(len(word_byte)-1):
                if skip==1:
                    skip=0
                    continue
                if (self.vocab[word_byte[i]],self.vocab[word_byte[i+1]])==pair_now:
                    skip=1
                    new_word.append(self.bytes2token[pair_now[0]+pair_now[1]])
                    continue
                new_word.append(word_byte[i])
            if skip==0 and len(word):
                new_word.append(word_byte[-1])
            word_byte=new_word[:]

            pair_now=None
            index_now=len(self.vocab)
            for i in range(len(word_byte)-1):
                if (self.vocab[word_byte[i]],self.vocab[word_byte[i+1]]) in self.merges_dict:
                    if self.merges_dict[(self.vocab[word_byte[i]],self.vocab[word_byte[i+1]])]<index_now:
                        index_now=self.merges_dict[(self.vocab[word_byte[i]],self.vocab[word_byte[i+1]])]
                        pair_now=(self.vocab[word_byte[i]],self.vocab[word_byte[i+1]])


        self.word2token[word]=word_byte
        return word_byte
    

    def encode(self,text:str)->list[int]:
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        # lines=part.split(special_token)
        # pattern="|".join(map(re.escape,special_token))
        pattern = f"({'|'.join(map(re.escape, self.special_token))})"
        lines=re.split(pattern,text) if self.special_token else [text]
        # line_parts=[re.findall(PAT,line) for line in lines]
        result=[]
        for it in lines:
            if it in self.special_token:
                result.append(self.bytes2token[it.encode('utf-8')])
            else:
                it_part=re.findall(PAT,it)
                for word in it_part:
                    result.extend(self.encode_pretoken(word))
        return result

    def encode_iterable(self,iterable:Iterable[str])->Iterator[int]:
        for s in iterable:
            token_ids=self.encode(s)
            for token in token_ids:
                yield token

    def decode(self,ids:list[int])->str:
        str_byte=b""
        for id in ids:
            str_byte+=self.vocab[id]
        return str_byte.decode('utf-8',errors='replace')


