import math
import scipy.stats
import torch

class FilteredNoise:

    def __init__(self, filtertype='white', filtered_sd=None, white_sd=None, freq=None, width=None, grey=True, size=(1,256,256), float64=False, device='cpu'):

        if size[1] != size[2]:
            raise ValueError('size must be square')

        self.filtertype = filtertype
        self.filtered_sd = filtered_sd
        self.white_sd = white_sd if not filtered_sd else None
        self.freq = None if filtertype == 'white' else freq
        self.width = width if filtertype == 'bandpass' else None
        self.grey = grey if size[0]>1 else True
        self.size = size
        self.float64 = float64
        self.device = device
        self.create_fmat()

    def create_fmat(self):
    
        if self.filtertype == 'white':
            self.fmat = None
            return

        ivec = torch.arange(self.size[1], device=self.device) - math.floor(self.size[1]/2)
        jvec = torch.arange(self.size[2], device=self.device) - math.floor(self.size[2]/2)
    
        imat, jmat = torch.meshgrid(ivec, jvec, indexing='ij')
        if self.float64:
            imat = imat.to(torch.float64)
            jmat = jmat.to(torch.float64)
        freqmat = torch.sqrt(imat**2 + jmat**2)
        npixel = torch.prod(torch.tensor(self.size[1:] if self.grey else self.size))

        if self.filtertype == 'bandpass':
            self.fmat = torch.zeros(size=freqmat.size(), device=self.device)
            if self.float64:
                self.fmat = self.fmat.to(torch.float64)
            k = 2 ** (self.width/2)
            self.fmat[(freqmat >= self.freq/k) & (freqmat <= self.freq*k)] = 1

        elif self.filtertype == 'lowpass' or self.filtertype == 'highpass':
            self.fmat = torch.ones(size=freqmat.size(), device=self.device)
            if self.float64:
                self.fmat = self.fmat.to(torch.float64)
            if self.filtertype == 'lowpass':
                self.fmat[freqmat > self.freq] = 0
            else:
                self.fmat[freqmat <= self.freq] = 0

        else:
            raise ValueError('invalid noise type')
    
        if self.filtered_sd:
            # definitely check this; revised for non-square image
            self.fmat *= torch.sqrt(npixel/torch.sum(self.fmat**2))

        self.fmat = torch.fft.fftshift(self.fmat) # or ifftshift?

    def sample_channel(self):
        sd = self.filtered_sd if self.filtered_sd else self.white_sd
        if self.float64:
            wnoise = torch.normal(mean=0.0, std=sd, size=self.size[1:], device=self.device, dtype=torch.float64)
        else:
            wnoise = torch.normal(mean=0.0, std=sd, size=self.size[1:], device=self.device)

        if self.filtertype == 'white':
            return wnoise
        wnoise_ft = torch.fft.fft2(wnoise)
        fnoise_ft = wnoise_ft * self.fmat
        return torch.real(torch.fft.ifft2(fnoise_ft))

    def sample_image(self):
        if self.grey:
            return self.sample_channel().repeat((self.size[0],1,1))
        else:
            channels = [self.sample_channel() for _ in range(self.size[0])]
            return torch.stack(channels, dim=0)

    def sample_batch(self, batchsize):
        batch = [self.sample_image() for _ in range(batchsize)]
        return torch.stack(batch, dim=0)

