import numpy as np

class FilteredNoise:

    def __init__(self, filtertype='white', white_sd=None, cutoff=None, shape=(256,256)):

        if shape[0] != shape[1]:
            raise ValueError('shape must be square')

        self.filtertype = filtertype
        self.white_sd = white_sd
        self.cutoff = None if filtertype == 'white' else cutoff
        self.shape = shape
        self.fmat = None
        self.create_fmat()

    def create_fmat(self):
    
        if self.filtertype == 'white':
            self.fmat = None
            return

        ivec = np.arange(self.shape[0]) - np.floor(self.shape[0]/2)
        jvec = np.arange(self.shape[1]) - np.floor(self.shape[1]/2)
        imat, jmat = np.meshgrid(ivec, jvec, indexing='ij')
        freqmat = np.sqrt(imat**2 + jmat**2)

        # if self.filtertype == 'bandpass':
        #     self.fmat = np.zeros(shape=freqmat.shape)
        #     k = 2 ** (self.width/2)
        #     self.fmat[(freqmat >= self.freq/k) & (freqmat <= self.freq*k)] = 1

        if self.filtertype == 'lowpass' or self.filtertype == 'highpass':
            self.fmat = np.ones(shape=freqmat.shape)
            if self.filtertype == 'lowpass':
                self.fmat[freqmat > self.cutoff] = 0
            else:
                self.fmat[freqmat <= self.cutoff] = 0

        else:
            raise ValueError('invalid noise type')
    
        self.fmat = np.fft.fftshift(self.fmat) # or ifftshift?

    def sample(self):
        wnoise = np.random.normal(loc=0.0, scale=self.white_sd, size=self.shape)
        if self.filtertype == 'white':
            return wnoise
        wnoise_ft = np.fft.fft2(wnoise)
        fnoise_ft = wnoise_ft * self.fmat
        return np.real(np.fft.ifft2(fnoise_ft))
