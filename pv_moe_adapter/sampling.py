"""Group shuffling used for the main comparison."""
import numpy as np


class GroupSampler:
    def __init__(self,count,seed):
        self.count=int(count);self.seed=int(seed);self.epoch=0;self.cursor=0
        self.order=np.random.default_rng(seed).permutation(count).tolist()

    def next(self,count):
        result=[]
        while len(result)<count:
            if self.cursor==self.count:
                self.epoch+=1;self.cursor=0
                self.order=np.random.default_rng(self.seed+self.epoch).permutation(self.count).tolist()
            take=min(count-len(result),self.count-self.cursor)
            result.extend(self.order[self.cursor:self.cursor+take]);self.cursor+=take
        return result

    def state_dict(self):
        return dict(count=self.count,seed=self.seed,epoch=self.epoch,cursor=self.cursor,order=self.order.copy())

    def load_state_dict(self,state):
        if state['count']!=self.count or state['seed']!=self.seed:
            raise ValueError('sampler dataset/seed differs from checkpoint')
        self.epoch=int(state['epoch']);self.cursor=int(state['cursor']);self.order=list(state['order'])
