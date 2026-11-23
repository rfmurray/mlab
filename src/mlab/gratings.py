import math

_numpy = False

def gabor(wavelength=28, frequency=None, orientation=0, phase=0, sigma=None, fwhm=1, amplitude=1, size=256):

    if not wavelength:
        wavelength = float(size)/float(frequency)

    if not sigma:
        sigma = fwhm/math.sqrt(8*math.log(2))  # check this

    if _numpy:
        if (not ('arange' in locals())) or (not arange.__module__ == 'numpy'):
            from numpy import arange, meshgrid, cos, sin, exp, pi, isinf
    else:
        if (not ('arange' in locals())) or (not arange.__module__ == 'torch'):
            import torch
            from torch import arange, cos, sin, exp, pi, isinf
            orientation = torch.tensor(orientation)
            def meshgrid(x, y): return torch.meshgrid(x, y, indexing='xy')

    xy = arange(-math.floor(size/2), math.floor(size/2)+(size%2))
    x, y = meshgrid(xy, -xy)

    xx = cos(orientation) * x - sin(orientation) * y
    im = amplitude * sin((2*pi*xx/wavelength) + phase)

    if sigma and not isinf(sigma):
        im *= exp(-0.5*(x**2 + y**2)/(sigma**2))

    return im

