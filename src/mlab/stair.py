import math, random
import numpy as np

# staircase class
class Stair:
    
    def __init__(self, up=1, down=3, step=None, levels=None, initlevel=None):
        # - can specify staircase using either (step, initlevel) or (levels, initlevel)
        # - could add option to specify minimum and maximum stimulus level

        self.countLimits = [up, down]
        self.count = [0, 0]

        if levels:
            self.levels = levels
            if initlevel:
                self.levelk = np.argmin(np.abs(np.array(self.levels)-initlevel))
            else:
                self.levelk = round(len(levels)/2)
            self.initlevel = None
            self.step = None
        else:
            self.step = step if step else 1.2
            self.initlevel = initlevel if initlevel else 1.0
            self.levelk = 0
            self.levels = None

    def stim(self):
        return self.levels[self.levelk] if self.levels else self.initlevel*(self.step**self.levelk)
    
    def response(self, correct):
        
        self.count[correct] += 1
        
        if self.count[0] >= self.countLimits[0]:
            self.levelk += 1
            if self.levels:
                self.levelk = min(self.levelk, len(self.levels)-1)
            self.count = [0, 0]
            
        elif self.count[1] >= self.countLimits[1]:
            self.levelk -= 1
            if self.levels:
                self.levelk = max(self.levelk, 0)
            self.count = [0, 0]
    
    def __repr__(self):
        if self.levels:
            return f'Stair(countlimits={self.countLimits}, count={self.count}, levels={self.levels}, levelk={self.levelk})'
        else:
            return f'Stair(countlimits={self.countLimits}, count={self.count}, initlevel={self.initlevel}, step={self.step}, levelk={self.levelk})'

# staircase holder class
class StairHolder:
    
    def __init__(self):
        self.stairlist = []
        self.stairk = None
    
    def add(self, stair):
        self.stairlist.append(stair)
    
    def stim(self):
        self.stairk = random.randint(0,len(self.stairlist)-1)
        return self.stairlist[self.stairk].stim()
    
    def response(self, correct):
        self.stairlist[self.stairk].response(correct)
    
    def __repr__(self):
        s = f'StairHandler(stairk={self.stairk})\n'
        for x in self.stairlist:
            s += f'  {x}\n'
        return s
